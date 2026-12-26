"""MaleCNS v1.0 dataset discovery, public GCS downloader, and 3-preset compiler.

Discovers local `data/malecns_v1/` (or `FLYNET_DATA_DIR`), optionally downloads
the official Janelia MaleCNS v1.0 feather tables from Google Cloud Storage, and
compiles fast binary `.npz` simulation tables + JSON organ atlases for all three
FlyNet presets:
  - `"full_malecns"` : All 164,587 traced neurons (incl. 4,109 R1-R8 + 89,384 EM optic lobe)
  - `"fast_75k"`     : ~71,094 non-optic intact CNS neurons (all 9,200 VPNs + central brain + VNC)
  - `"lite_6k"`      : ~6,200 real EM-extracted subcircuit preserving every sensory, RL, MB, CX, DN & 6-leg VNC port

CLI usage:
    python -m flynet.data.loader --download
    python -m flynet.data.loader --build-presets
    flynet-setup --download --preset lite_6k
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import sparse

from flynet.types import PresetName

# Official Janelia MaleCNS v1.0 public Google Cloud Storage URLs
MALECNS_GCS_BASE: Final[str] = (
    "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome"
)
MALECNS_FILES: Final[dict[str, str]] = {
    "annotations": "body-annotations-male-cns-v1.0-minconf-0.5.feather",
    "neurotransmitters": "body-neurotransmitters-male-cns-v1.0.feather",
    "weights": "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather",
}
MALECNS_URLS: Final[dict[str, str]] = {
    fname: f"{MALECNS_GCS_BASE}/{fname}" for fname in MALECNS_FILES.values()
}

CACHE_SCHEMA_VERSION: Final[int] = 1
VALID_PRESETS: Final[tuple[PresetName, ...]] = ("full_malecns", "fast_75k", "lite_6k")

LEG_NAMES_6: Final[tuple[str, ...]] = ("T1_L", "T2_L", "T1_R", "T2_R", "T3_L", "T3_R")
MN_POOL_NAMES: Final[tuple[str, ...]] = (
    "Tr_dep", "Tr_lev", "Ti_flex", "Ti_ext", "Ta_dep", "Ta_lev", "LTM",
)
SENSORY_CHANNELS_10: Final[tuple[str, ...]] = (
    "claw_flex",   # 0: SNpp50 flexion-tuned FeCO Claw
    "claw_ext",    # 1: SNpp51 extension-tuned FeCO Claw
    "hook_flex",   # 2: SNpp41 flexion-velocity FeCO Hook
    "hook_ext",    # 3: SNpp39 extension-velocity FeCO Hook
    "club",        # 4: SNpp40/43/47/56-60 + SApp23 vibration Club
    "hp_cx",       # 5: SNpp45 coxal Hair Plate
    "hp_tr",       # 6: SNpp52 trochanteral Hair Plate
    "cs_load",     # 7: SNpp53 + leg Campaniform Sensilla
    "tactile_ta",  # 8: SNta* tarsal/leg tactile bristles
    "bristle",     # 9: auxiliary leg proprioceptor / bristle baseline
)

# Canonical Aso et al. (2014) MBON approach vs avoidance functional groups
MBON_APPROACH_TYPES: Final[frozenset[str]] = frozenset({
    "MBON11", "MBON12", "MBON13", "MBON14", "MBON15", "MBON15-like",
    "MBON18", "MBON19", "MBON20", "MBON23", "MBON31", "MBON32", "MBON35",
})
MBON_AVOID_TYPES: Final[frozenset[str]] = frozenset({
    "MBON01", "MBON02", "MBON03", "MBON04", "MBON05", "MBON06", "MBON07",
    "MBON21", "MBON24", "MBON25", "MBON25-like", "MBON26", "MBON27",
    "MBON29", "MBON30", "MBON34",
})


# ---------------------------------------------------------------------------
# Data Directory Discovery & Public GCS Downloader
# ---------------------------------------------------------------------------
def _repo_default_data_dir() -> Path:
    """Return `<repo_root>/data/malecns_v1` relative to this source file."""
    return Path(__file__).resolve().parents[3] / "data" / "malecns_v1"


def resolve_data_dir(data_dir: Path | str | None = None) -> Path:
    """Discover the MaleCNS v1.0 dataset directory.

    Search order:
      1. Explicit `data_dir` argument (accepting either parent `data/` or `malecns_v1/`).
      2. `FLYNET_DATA_DIR` environment variable.
      3. Repository-local `<repo>/data/malecns_v1`.
      4. User home cache `~/.flynet/data/malecns_v1`.
    """
    candidates: list[Path] = []
    if data_dir is not None:
        p = Path(data_dir).expanduser()
        candidates.extend([p, p / "malecns_v1"])
    env_dir = os.environ.get("FLYNET_DATA_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser()
        candidates.extend([p, p / "malecns_v1"])
    candidates.append(_repo_default_data_dir())
    candidates.append(Path.home() / ".flynet" / "data" / "malecns_v1")

    req_name = MALECNS_FILES["annotations"]
    for cand in candidates:
        if (cand / req_name).exists():
            return cand

    # Return highest-priority target path even if not yet downloaded
    if data_dir is not None:
        return Path(data_dir).expanduser()
    if env_dir:
        return Path(env_dir).expanduser()
    return _repo_default_data_dir()


def has_malecns_feathers(data_dir: Path | str | None = None) -> bool:
    """Return True if all 3 MaleCNS v1.0 feather files exist in `data_dir`."""
    d = resolve_data_dir(data_dir)
    return all((d / fname).exists() for fname in MALECNS_FILES.values())


def download_malecns_v1(
    target_dir: Path | str | None = None,
    *,
    force: bool = False,
    quiet: bool = False,
) -> Path:
    """Download the 3 official Janelia MaleCNS v1.0 feather files from public GCS."""
    dest = resolve_data_dir(target_dir)
    dest.mkdir(parents=True, exist_ok=True)

    for fname, url in MALECNS_URLS.items():
        out_path = dest / fname
        if out_path.exists() and not force:
            if not quiet:
                size_mb = out_path.stat().st_size / (1024 * 1024)
                print(f"[flynet.data] Exists ({size_mb:.1f} MB): {out_path}")
            continue

        tmp_path = dest / f"{fname}.part"
        if not quiet:
            print(f"[flynet.data] Downloading {fname} from Janelia GCS...")
        req = urllib.request.Request(url, headers={"User-Agent": "FlyNet/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as f:
            total = int(resp.headers.get("Content-Length", "0") or "0")
            done = 0
            last_pct = -10
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if not quiet and total > 0:
                    pct = int(100 * done / total)
                    if pct >= last_pct + 10:
                        last_pct = pct
                        print(f"  ... {pct:3d}% ({done / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
        tmp_path.replace(out_path)
        if not quiet:
            print(f"[flynet.data] Saved {out_path}")
    return dest


# ---------------------------------------------------------------------------
# Biological Helpers: Charge-Matched Conductance, NT Repair, MN/SN Taxonomy
# ---------------------------------------------------------------------------
def _discrete_charge_dg(
    w_syn_mv: float,
    drive_mv: float,
    tau_c_ms: float,
    tau_ref_ms: float = 5.0,
    dt_ms: float = 1.0,
) -> float:
    """Discrete 1 ms charge-conserving conductance step dg_c (dimensionless per g_L)."""
    s_ref = 1.0 / (1.0 - math.exp(-dt_ms / tau_ref_ms))
    s_c = 1.0 / (1.0 - math.exp(-dt_ms / tau_c_ms))
    return (w_syn_mv / abs(drive_mv)) * (s_ref / s_c)


def _classify_leg_mn_pool(type_str: str, manc_str: str) -> str:
    s = f"{type_str or ''} {manc_str or ''}".lower()
    if "ltm" in s or "pretarsal" in s or "claw" in s or "long tendon" in s:
        return "LTM"
    if "ti extensor" in s or "tibia extensor" in s or "seti" in s or "feti" in s:
        return "Ti_ext"
    if "ti flexor" in s or "tibia flexor" in s or "ti depressor" in s:
        return "Ti_flex"
    if "ta depressor" in s or "tarsal depressor" in s or "ta flexor" in s:
        return "Ta_dep"
    if "ta levator" in s or "tarsal levator" in s or "ta extensor" in s:
        return "Ta_lev"
    if (
        "tr extensor" in s
        or "tr depressor" in s
        or "sternotrochanter" in s
        or "tergotrochanter" in s
        or "tergotr." in s
        or "ttm" in s
    ):
        return "Tr_dep"
    if (
        "tr flexor" in s
        or "tr levator" in s
        or "trochanter flexor" in s
        or "trochanter levator" in s
        or "acc. tr flexor" in s
    ):
        return "Tr_lev"
    if "fe reductor" in s or "femur" in s or "femoral" in s:
        return "Fe_red"
    if any(k in s for k in ("sternal", "pleural", "tergopleural", "coxa", "promotor", "remotor", "adductor", "rotator")):
        return "Cx"
    return "Other"


def _mn_leg_label(subclass: str, neuromere: str, side: str, type_str: str) -> str:
    t = (type_str or "").lower()
    if "ttm" in t:
        seg = "T2"
    elif subclass == "fl" or neuromere == "T1":
        seg = "T1"
    elif subclass == "ml" or neuromere == "T2":
        seg = "T2"
    elif subclass == "hl" or neuromere == "T3":
        seg = "T3"
    else:
        return "Other"
    if side not in ("L", "R"):
        return "Other"
    return f"{seg}_{side}"


def _sn_leg_label(entry_nerve: str, side: str) -> str:
    en = entry_nerve or ""
    if side not in ("L", "R"):
        return "Other"
    if any(k in en for k in ("ProLN", "DProN", "ProAN", "ProCN")):
        return f"T1_{side}"
    if any(k in en for k in ("MesoLN", "MesoAN", "PDMN")):
        return f"T2_{side}"
    if any(k in en for k in ("MetaLN", "MetaAN")):
        return f"T3_{side}"
    return "Other"


def _repair_neurotransmitters(df: pd.DataFrame) -> dict[str, Any]:
    """Apply biological neurotransmitter & co-transmission sign repair across MaleCNS v1.0.

    nt_code:
      0 = none / pure monoamine / T1 glial-like / peripheral VNC MN
      1 = ACh (nAChR, +1)
      2 = GABA (Rdl, -1)
      3 = GluCla (-1)
      4 = Histamine (Ort/HisCl1, -1 -> routed to Cl- channel)
      5 = Dual R8 (50% Ort Histamine -1 + 50% nAChR +1; Xiao et al., Nature 2023)
      6 = Dual Mi9 (50% Rdl GABA -1 + 50% GluCla -1)
    """
    n = len(df)
    sc = df["superclass"].fillna("").values
    tp = df["type"].fillna("").values
    fw = df["flywireType"].fillna("").values
    cls = df["class"].fillna("").values
    sub = df["subclass"].fillna("").values
    gt = df["ground_truth"].fillna("").str.lower().values
    cnt = df["consensus_nt"].fillna("").str.lower().values
    pnt = df["predicted_nt"].fillna("").str.lower().values

    raw_nt = np.where(gt != "", gt, np.where((cnt != "") & (cnt != "unclear"), cnt, pnt))

    nt_code = np.zeros(n, dtype=np.int8)
    nt_code[raw_nt == "acetylcholine"] = 1
    nt_code[raw_nt == "gaba"] = 2
    nt_code[raw_nt == "glutamate"] = 3
    nt_code[raw_nt == "histamine"] = 4

    # Track monoaminergic populations separately (0 fast-NT -> wireless GPCR)
    is_mono = np.zeros(n, dtype=np.uint8)
    is_dan = np.array([t.startswith(("PAM", "PPL1", "PPL2")) for t in tp], dtype=bool)
    is_exr2_da = np.array(
        [t.startswith(("ExR2", "PPM1205", "SMP181")) or f.startswith(("ExR2", "PPM1205", "SMP181")) for t, f in zip(tp, fw)],
        dtype=bool,
    )
    is_oa_named = np.array([t.startswith("OA-") or f.startswith("OA-") for t, f in zip(tp, fw)], dtype=bool)
    is_5ht_named = np.array(
        [t.startswith(("CSD", "ExR3", "5-HT")) or f.startswith(("CSD", "ExR3", "5-HT")) for t, f in zip(tp, fw)],
        dtype=bool,
    )
    is_mono[(raw_nt == "dopamine") | is_dan | is_exr2_da] |= 1
    is_mono[(raw_nt == "octopamine") | is_oa_named] |= 2
    is_mono[(raw_nt == "serotonin") | is_5ht_named] |= 4

    # 1. Pure monoaminergic cells get 0 fast-NT (except Mi15 ACh+DA and DPM graded GABA+5HT)
    is_mi15 = tp == "Mi15"
    is_dpm = tp == "DPM"
    pure_mono = (is_mono != 0) & (~is_mi15) & (~is_dpm)
    n_mono_zeroed = int(np.sum(pure_mono & (nt_code != 0)))
    nt_code[pure_mono] = 0
    nt_code[is_dpm] = 2  # DPM releases graded GABA + 5-HT/amnesiac

    # 2. T1 optic cells: histamine-uptake glial-like -> 0 fast-NT
    is_t1 = tp == "T1"
    n_t1_zeroed = int(np.sum(is_t1 & (nt_code != 0)))
    nt_code[is_t1] = 0

    # 3. Histaminergic photoreceptors: R1-R6, R7*, DRA (R7d/R8d), HBeyelet, ocellar
    is_r16 = np.array([t.startswith(("R1-R6", "R1-6")) for t in tp], dtype=bool)
    is_r7 = np.array([t.startswith("R7") and not t.startswith("R7R8") for t in tp], dtype=bool)
    is_r8 = np.array([t.startswith("R8") for t in tp], dtype=bool)
    is_r78_unc = tp == "R7R8_unclear"
    is_hb = tp == "HBeyelet"
    is_dra = np.array([t in ("R7d", "R8d") or "DRA" in str(sb) for t, sb in zip(tp, sub)], dtype=bool)

    photo_his = is_r16 | is_r7 | is_r78_unc | is_hb | is_dra
    n_his_repaired = int(np.sum(photo_his & (nt_code != 4)))
    nt_code[photo_his] = 4

    # R8 (non-DRA): dual Ort histamine (-1) + nAChR (+1)
    r8_dual = is_r8 & (~is_dra)
    nt_code[r8_dual] = 5

    # 4. ChAT+ (+1 nAChR) on all primary non-photoreceptor sensory afferents + DNp01 Giant Fibers
    is_any_photo = photo_his | r8_dual
    is_primary_sens = np.isin(sc, ["cb_sensory", "vnc_sensory", "sensory_ascending", "ENS"]) & (~is_any_photo)
    is_jo = np.array([t.startswith("JO") or f.startswith("JO") for t, f in zip(tp, fw)], dtype=bool)
    is_orn = np.array([t.startswith("ORN") or "olfact" in str(c).lower() for t, c in zip(tp, cls)], dtype=bool)
    is_gf = tp == "DNp01"
    chat_force = is_primary_sens | is_jo | is_orn | is_gf
    n_chat_repaired = int(np.sum(chat_force & (nt_code != 1)))
    nt_code[chat_force] = 1

    # 5. Central GluCla (-1) on Lai, L1; dual GABA+GluCla on Mi9
    is_lai = tp == "Lai"
    is_l1 = tp == "L1"
    is_mi9 = tp == "Mi9"
    n_glu_repaired = int(np.sum((is_lai | is_l1) & (nt_code != 3)))
    nt_code[is_lai | is_l1] = 3
    nt_code[is_mi9] = 6

    # 6. All Kenyon Cells strictly cholinergic (+1)
    is_kc = np.array([t.startswith("KC") for t in tp], dtype=bool)
    nt_code[is_kc] = 1

    # 7. Peripheral VNC motor neurons: zero central inhibitory output (NMJ is excitatory iGluR)
    is_vnc_mn = sc == "vnc_motor"
    n_mn_zeroed = int(np.sum(is_vnc_mn & (nt_code != 0)))
    nt_code[is_vnc_mn] = 0
    is_cb_mn_glu = (sc == "cb_motor") & (nt_code == 3)
    nt_code[is_cb_mn_glu] = 1

    nt_sign = np.zeros(n, dtype=np.float32)
    nt_sign[nt_code == 1] = 1.0
    nt_sign[np.isin(nt_code, [2, 3, 4, 6])] = -1.0
    nt_sign[nt_code == 5] = 0.0

    stats = {
        "n_ach": int(np.sum(nt_code == 1)),
        "n_gaba": int(np.sum(nt_code == 2)),
        "n_glucl": int(np.sum(nt_code == 3)),
        "n_hiscl": int(np.sum(nt_code == 4)),
        "n_r8_dual_his_ach": int(np.sum(nt_code == 5)),
        "n_mi9_dual_gaba_glu": int(np.sum(nt_code == 6)),
        "n_zero_fast_nt": int(np.sum(nt_code == 0)),
        "n_chat_sensory_repaired": n_chat_repaired,
        "n_his_photo_repaired": n_his_repaired,
        "n_glu_lai_l1_repaired": n_glu_repaired,
        "n_t1_zeroed": n_t1_zeroed,
        "n_monoamine_zeroed": n_mono_zeroed,
        "n_vnc_mn_central_zeroed": n_mn_zeroed,
    }
    return {"nt_code": nt_code, "nt_sign": nt_sign, "is_monoamine": is_mono, "stats": stats}


def _compute_retinotopy_coordinates(
    df: pd.DataFrame,
    pre_all_i: np.ndarray,
    post_all_i: np.ndarray,
    wt_all: np.ndarray,
    pos_um: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract & propagate `(hex1, hex2, pr_subtype)` for all R1-R8 and VPN neurons.

    Uses Janelia's native `assignedOlHex1` / `assignedOlHex2` annotations on the
    23,720 columnar optic-lobe cells (`L1-L5`, `Mi1/4/9`, `Tm1/2/4/9/20`, `C2/3`, `T1`),
    propagating same-side synapse-weighted centroids onto all `ol_sensory` (`R1-R8`, `DRA`)
    and `visual_projection` (`VPN`) cells (1-hop, then 2-hop, then same-side 3D soma fallback).
    """
    n = len(df)
    sc = df["superclass"].fillna("").values
    tp = df["type"].fillna("").values
    side = df["side"].values

    hex1 = df["assignedOlHex1"].to_numpy(dtype=np.float32, na_value=np.nan)
    hex2 = df["assignedOlHex2"].to_numpy(dtype=np.float32, na_value=np.nan)
    has_hex = np.isfinite(hex1) & np.isfinite(hex2)

    # Undirected optic connectivity restricted to same side to prevent L/R blending
    same_side = side[pre_all_i] == side[post_all_i]
    u_s = pre_all_i[same_side]
    v_s = post_all_i[same_side]
    w_s = wt_all[same_side]
    W_sym = sparse.csr_matrix((w_s, (u_s, v_s)), shape=(n, n)) + sparse.csr_matrix(
        (w_s, (v_s, u_s)), shape=(n, n)
    )

    # Two rounds of synapse-weighted propagation cover ~99% of R1-R8 & VPNs
    for _ in range(2):
        known_f = has_hex.astype(np.float32)
        h1_z = np.where(has_hex, hex1, 0.0).astype(np.float32)
        h2_z = np.where(has_hex, hex2, 0.0).astype(np.float32)
        den = W_sym @ known_f
        upd = (~has_hex) & (den > 0.0) & np.isin(sc, ["ol_sensory", "ol_intrinsic", "visual_projection", "visual_centrifugal"])
        if np.any(upd):
            hex1[upd] = (W_sym @ h1_z)[upd] / den[upd]
            hex2[upd] = (W_sym @ h2_z)[upd] / den[upd]
            has_hex[upd] = True

    # Fallback for any remaining R1-R8 or VPN lacking optic hex neighbors:
    # linear projection from same-side 3D soma coordinates onto valid [1..36, 1..39] hex range
    target_mask = np.isin(sc, ["ol_sensory", "visual_projection"])
    for sd in ("L", "R", "U"):
        ref_m = has_hex & (side == sd)
        miss_m = target_mask & (~has_hex) & (side == sd)
        if not np.any(miss_m):
            continue
        if np.sum(ref_m) >= 10:
            # Fit linear map pos_um -> (hex1, hex2) using same-side annotated cells
            X_ref = np.column_stack([pos_um[ref_m], np.ones(int(ref_m.sum()), dtype=np.float32)])
            coef1, _, _, _ = np.linalg.lstsq(X_ref, hex1[ref_m], rcond=None)
            coef2, _, _, _ = np.linalg.lstsq(X_ref, hex2[ref_m], rcond=None)
            X_mis = np.column_stack([pos_um[miss_m], np.ones(int(miss_m.sum()), dtype=np.float32)])
            hex1[miss_m] = np.clip(X_mis @ coef1, 1.0, 36.0)
            hex2[miss_m] = np.clip(X_mis @ coef2, 1.0, 39.0)
        else:
            hex1[miss_m] = 18.0
            hex2[miss_m] = 20.0
        has_hex[miss_m] = True

    # Classify photoreceptor / visual subtype label
    pr_subtype = np.full(n, "", dtype="U16")
    for i in range(n):
        t = str(tp[i])
        if sc[i] == "ol_sensory":
            if t in ("R7d", "R8d"):
                pr_subtype[i] = "DRA"
            elif t.startswith(("R1-R6", "R1-6")):
                pr_subtype[i] = "R1-R6"
            elif t.startswith("R7") and not t.startswith("R7R8"):
                pr_subtype[i] = "R7"
            elif t.startswith("R8"):
                pr_subtype[i] = "R8"
            elif t == "HBeyelet":
                pr_subtype[i] = "HBeyelet"
            else:
                pr_subtype[i] = "R7R8"
        elif sc[i] == "visual_projection":
            pr_subtype[i] = t[:16] if t else "VPN"

    return hex1.astype(np.float32), hex2.astype(np.float32), pr_subtype


def _classify_leg_mn_and_sn(
    df: pd.DataFrame,
    in_syn_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classify all 6-leg MNs (with Azevedo Henneman size coordinate) & 10-ch leg SNs."""
    n = len(df)
    sc = df["superclass"].fillna("").values
    tp = df["type"].fillna("").values
    mt = df["mancType"].fillna("").values
    sub = df["subclass"].fillna("").values
    side = df["side"].values
    en = df["entryNerve"].fillna("").values
    nm = df["somaNeuromere"].fillna("").values

    mn_leg_id = np.full(n, -1, dtype=np.int8)
    mn_pool_id = np.full(n, -1, dtype=np.int8)
    mn_tier_id = np.full(n, -1, dtype=np.int8)
    mn_size_s = np.full(n, -1.0, dtype=np.float32)

    pool_to_code = {p: i for i, p in enumerate(MN_POOL_NAMES)}
    pool_to_code.update({"Cx": 7, "Fe_red": 8, "Other": 9})
    leg_to_code = {lg: i for i, lg in enumerate(LEG_NAMES_6)}

    leg_mn_mask = (sc == "vnc_motor") & (np.isin(sub, ["fl", "ml", "hl"]) | (tp == "TTMn") | (tp == "STTMm"))
    pool_buckets: dict[tuple[int, int], list[int]] = {}
    for idx in np.where(leg_mn_mask)[0]:
        lg = _mn_leg_label(sub[idx], nm[idx], side[idx], tp[idx])
        if lg not in leg_to_code:
            continue
        pl = _classify_leg_mn_pool(tp[idx], mt[idx])
        li = leg_to_code[lg]
        pi = pool_to_code[pl]
        mn_leg_id[idx] = li
        mn_pool_id[idx] = pi
        pool_buckets.setdefault((li, pi), []).append(int(idx))

    ti_ext_code = pool_to_code["Ti_ext"]
    for (li, pi), idxs in pool_buckets.items():
        idxs_arr = np.array(idxs, dtype=np.int32)
        u_vals = np.maximum(in_syn_all[idxs_arr].astype(np.float64), 1.0)
        order = np.argsort(u_vals)
        idxs_sorted = idxs_arr[order]
        u_sorted = u_vals[order]
        m_cnt = len(idxs_sorted)
        if pi == ti_ext_code:
            for rank, idx in enumerate(idxs_sorted):
                mn_size_s[idx] = 0.0 if rank == 0 else 1.0
                mn_tier_id[idx] = 0 if rank == 0 else 2
        else:
            log_u = np.log(u_sorted)
            span = float(log_u[-1] - log_u[0])
            for rank, idx in enumerate(idxs_sorted):
                s_val = float((log_u[rank] - log_u[0]) / span) if span > 1e-6 else (rank / max(1, m_cnt - 1))
                mn_size_s[idx] = s_val
                frac = rank / max(1, m_cnt - 1) if m_cnt > 1 else 0.0
                if m_cnt <= 2:
                    tier = 0 if rank == 0 else 2
                elif frac < 0.50:
                    tier = 0
                elif frac < 0.80:
                    tier = 1
                else:
                    tier = 2
                mn_tier_id[idx] = tier

    sn_leg_id = np.full(n, -1, dtype=np.int8)
    sn_chan_id = np.full(n, -1, dtype=np.int8)
    vsn_mask = np.isin(sc, ["vnc_sensory", "sensory_ascending"])
    for idx in np.where(vsn_mask)[0]:
        lg = _sn_leg_label(en[idx], side[idx])
        if lg not in leg_to_code:
            continue
        t = str(tp[idx])
        m = str(mt[idx])
        sb = str(sub[idx] or "").lower()
        ch = -1
        if t.startswith("SNpp50") or m.startswith("SNpp50"):
            ch = 0
        elif t.startswith("SNpp51") or m.startswith("SNpp51"):
            ch = 1
        elif t.startswith("SNpp41") or m.startswith("SNpp41"):
            ch = 2
        elif t.startswith("SNpp39") or m.startswith("SNpp39"):
            ch = 3
        elif t.startswith(("SNpp40", "SNpp43", "SNpp47", "SNpp56", "SNpp57", "SNpp58", "SNpp59", "SNpp60", "SApp23")) or m.startswith("SApp23"):
            ch = 4
        elif t.startswith("SNpp45") or m.startswith("SNpp45"):
            ch = 5
        elif t.startswith("SNpp52") or m.startswith("SNpp52"):
            ch = 6
        elif t.startswith("SNpp53") or m.startswith("SNpp53") or "campaniform" in sb:
            ch = 7
        elif t.startswith("SNta") or m.startswith("SNta") or "mechanosensory bristle" in sb:
            ch = 8
        elif "leg" in sb or "hair plate" in sb or "chordotonal" in sb:
            ch = 9
        if ch >= 0:
            sn_leg_id[idx] = leg_to_code[lg]
            sn_chan_id[idx] = ch

    return mn_leg_id, mn_pool_id, mn_tier_id, mn_size_s, sn_leg_id, sn_chan_id


# ---------------------------------------------------------------------------
# Subset Selection for `full_malecns`, `fast_75k`, and `lite_6k`
# ---------------------------------------------------------------------------
def _select_preset_indices(
    preset: PresetName,
    df: pd.DataFrame,
    pre_all_i: np.ndarray,
    post_all_i: np.ndarray,
    wt_all: np.ndarray,
    in_syn_all: np.ndarray,
    out_syn_all: np.ndarray,
    mn_leg_id: np.ndarray,
    sn_leg_id: np.ndarray,
    sn_chan_id: np.ndarray,
    hex1: np.ndarray,
    hex2: np.ndarray,
) -> np.ndarray:
    """Return sorted global indices `[0..164586]` belonging to `preset`."""
    n = len(df)
    sc = df["superclass"].fillna("").values
    tp = df["type"].fillna("").values
    fw = df["flywireType"].fillna("").values
    mt = df["mancType"].fillna("").values
    cls = df["class"].fillna("").values
    sub = df["subclass"].fillna("").values
    side = df["side"].values
    syn_col = df["synonyms"].fillna("").values
    rec_col = df["receptorType"].fillna("").values

    if preset == "full_malecns":
        return np.arange(n, dtype=np.int32)

    if preset == "fast_75k":
        keep = ~np.isin(sc, ["ol_intrinsic", "ol_sensory"])
        return np.where(keep)[0].astype(np.int32)

    if preset != "lite_6k":
        raise ValueError(f"Unknown preset: {preset!r}. Expected one of {VALID_PRESETS}")

    # --- `lite_6k`: Real EM-extracted ~6,000-neuron functional subcircuit ---
    keep = np.zeros(n, dtype=bool)
    tot_syn = in_syn_all + out_syn_all

    def _add_top(mask: np.ndarray, limit: int, score: np.ndarray | None = None, balance_lr: bool = True) -> None:
        idxs = np.where(mask)[0]
        if len(idxs) <= limit:
            keep[idxs] = True
            return
        sc_v = tot_syn if score is None else score
        if balance_lr:
            half = limit // 2
            for sd, k_sd in (("L", half), ("R", limit - half)):
                s_idx = idxs[side[idxs] == sd]
                if len(s_idx) <= k_sd:
                    keep[s_idx] = True
                else:
                    top = s_idx[np.argsort(-sc_v[s_idx])[:k_sd]]
                    keep[top] = True
            # Fill any remaining quota from unselected
            rem = limit - int(keep[idxs].sum())
            if rem > 0:
                unsel = idxs[~keep[idxs]]
                if len(unsel) > 0:
                    keep[unsel[np.argsort(-sc_v[unsel])[:rem]]] = True
        else:
            keep[idxs[np.argsort(-sc_v[idxs])[:limit]]] = True

    # Build >=5 synapse sparse graph for pathway-aware selection
    m5 = wt_all >= 5
    W5_fwd = sparse.csr_matrix((wt_all[m5], (post_all_i[m5], pre_all_i[m5])), shape=(n, n))
    W5_bwd = sparse.csr_matrix((wt_all[m5], (pre_all_i[m5], post_all_i[m5])), shape=(n, n))

    # 1. Retinotopic Visual Projection Neurons (~480 VPNs + LPTCs across both eyes)
    is_vpn = sc == "visual_projection"
    is_lptc = np.array([t.startswith(("VS", "HS", "H1", "H2", "LPT")) for t in tp], dtype=bool)
    keep[is_lptc] = True
    for key_vpn, cap in (("LC4", 120), ("LPLC2", 80), ("LPLC1", 50), ("LLPC1", 40), ("LC10", 80), ("MeTu", 80)):
        _add_top(is_vpn & np.array([t.startswith(key_vpn) for t in tp]), cap)
    # Spatially tile additional VPNs across the hex1 x hex2 visual field for both eyes
    vpn_rem = np.where(is_vpn & (~keep) & np.isfinite(hex1) & np.isfinite(hex2))[0]
    if len(vpn_rem) > 0:
        for sd in ("L", "R"):
            cand = vpn_rem[side[vpn_rem] == sd]
            if len(cand) == 0:
                continue
            bx = np.clip(((hex1[cand] - 1.0) / 36.0 * 6).astype(int), 0, 5)
            by = np.clip(((hex2[cand] - 1.0) / 39.0 * 6).astype(int), 0, 5)
            for cell_id in np.unique(bx * 6 + by):
                c_sub = cand[(bx * 6 + by) == cell_id]
                best = c_sub[np.argsort(-tot_syn[c_sub])[:2]]
                keep[best] = True

    # 2. Dorsal Ocelli (all OCG + DNp28)
    keep[np.array([t.startswith("OCG") for t in tp])] = True
    keep[(tp == "DNp28") | (fw == "DNp28")] = True

    # 3. Audition, Wind & Courtship (JO-A/B, JO-C/E, aPN1, AMMC-A1, pC1, pIP10)
    is_jo_ab = np.array([t.startswith(("JO-A", "JO-B")) or f.startswith(("JO-A", "JO-B")) for t, f in zip(tp, fw)])
    is_jo_ce = np.array([t.startswith(("JO-C", "JO-D", "JO-E", "JO-F")) or f.startswith(("JO-C", "JO-D", "JO-E", "JO-F")) for t, f in zip(tp, fw)])
    keep[is_jo_ab] = True
    _add_top(is_jo_ce, 80)
    t_comb = df["type"].fillna("") + "|" + df["flywireType"].fillna("") + "|" + df["synonyms"].fillna("")
    keep[t_comb.str.contains("CB1078|CB1542|aPN1|SAD051|SAD052|SAD057|AMMC-A1|pIP10", case=False).values] = True
    keep[t_comb.str.contains(r"(?:^|\|)pC1", case=False, regex=True).values] = True

    # 4. Olfaction: representative ORNs across ALL 53 glomeruli + top ALPNs
    is_orn = np.array([t.startswith("ORN") for t in tp])
    for glom_t in np.unique(tp[is_orn]):
        _add_top(tp == glom_t, 6)  # ~300 ORNs covering 100% of glomeruli bilaterally
    orn_vec = np.zeros(n, dtype=np.float32)
    orn_vec[keep & is_orn] = 1.0
    alpn_mask = (sc == "cb_intrinsic") & (df["class"].fillna("").str.contains("ALPN|olfact", case=False).values)
    alpn_score = W5_fwd @ orn_vec
    _add_top(alpn_mask, 360, score=alpn_score)

    # 5. Thermo/Hygro (ALL VP1-VP5 TRN/HRN)
    is_vp = np.array([t.startswith(("TRN_VP", "HRN_VP")) for t in tp])
    keep[is_vp] = True

    # 6. Gustatory GRNs (sweet LB1, water LB3, bitter LB2/LB4/dorsal_tpGRN) + LgAG + ENS + nociceptors + SEZ relays
    is_grn_sweet = np.array([t.startswith("LB1") for t in tp])
    is_grn_water = np.array([t.startswith("LB3") for t in tp])
    is_grn_bitter = np.array([t.startswith(("LB2", "LB4", "dorsal_tpGRN")) for t in tp])
    is_noci = (
        np.array([t.startswith("TRN_VP") for t in tp])
        | np.isin(rec_col, ["putative_ppk23", "putative_ppk25"])
    )
    is_lgag = np.array([t.startswith("LgAG") for t in tp])
    is_ens = (sc == "ENS") | np.array([t.startswith("ENS") for t in tp])
    keep[is_grn_sweet | is_grn_water | is_grn_bitter | is_ens] = True
    _add_top(is_lgag, 32)
    _add_top(is_noci, 50)

    # 7. Mushroom Body: ALL 97 MBONs, ALL 340 DANs, APL_L/R, DPM_L/R, + ~900 stratified KCs
    is_kc = np.array([t.startswith("KC") for t in tp])
    is_mbon = np.array([t.startswith("MBON") for t in tp])
    is_dan = np.array([t.startswith(("PAM", "PPL1", "PPL2")) for t in tp])
    keep[is_mbon | is_dan | (tp == "APL") | (tp == "DPM")] = True

    # Score KCs by total synapses onto MBONs so KC->MBON connectivity is maximally preserved
    mbon_vec = is_mbon.astype(np.float32)
    kc_score = (W5_bwd @ mbon_vec) + 0.25 * (W5_fwd @ (keep & alpn_mask).astype(np.float32))
    kc_quotas = [
        (tp == "KCg-m", 280),
        (tp == "KCg-d", 60),
        (np.array([t.startswith(("KCa'b'", "KCapbp")) for t in tp]), 220),
        (np.array([t.startswith("KCab") and t != "KCab-p" for t in tp]), 280),
        (tp == "KCab-p", 60),
    ]
    for q_mask, q_cap in kc_quotas:
        _add_top(q_mask, q_cap, score=kc_score)

    # Top SEZ -> PAM/PPL1 and SEZ -> MN9 interneurons (2-hop natural RL + PER pathways!)
    grn_all_vec = (keep & (is_grn_sweet | is_grn_water | is_grn_bitter | is_noci | is_lgag)).astype(np.float32)
    dan_mn9_vec = (is_dan | (tp == "MN9")).astype(np.float32)
    sez_in_score = (W5_fwd @ grn_all_vec) * (W5_bwd @ dan_mn9_vec)
    sez_mask = (sc == "cb_intrinsic") & (~keep) & (sez_in_score > 0)
    _add_top(sez_mask, 160, score=sez_in_score)
    # Also add strong 1-hop GRN -> GNG/SEZ interneurons
    gng_mask = (sc == "cb_intrinsic") & (~keep) & ((W5_fwd @ grn_all_vec) > 0)
    _add_top(gng_mask, 80, score=(W5_fwd @ grn_all_vec))

    # 8. Complete Central Complex Compass-Steering Ring (EPG, Delta7, PEN, PFL1-3, TuBu, ER, LAL)
    keep[np.array([t.startswith(("EPG", "Delta7", "PEN", "PFL1", "PFL2", "PFL3")) for t in tp])] = True
    _add_top(np.array([t.startswith("TuBu") for t in tp]), 48)
    _add_top(np.array([len(t) >= 3 and t[:2] == "ER" and t[2].isdigit() for t in tp]), 64)
    lal_mask = (sc == "cb_intrinsic") & np.array([t.startswith("LAL") for t in tp])
    _add_top(lal_mask, 120)

    # 9. Functional Descending Neurons (DNs) + Head MNs (MN9 PER + top head MNs)
    key_dn_types = (
        "DNp01", "DNp09", "DNa01", "DNa02", "DNa03", "DNb01", "DNb02", "MDN",
        "DNp36", "DNg97", "DNg62", "DNge078", "DNg11", "DNg13", "DNg14", "DNg93",
        "pIP10", "DNp02", "DNp03", "DNp06", "DNp07", "DNp10", "DNp42", "DNp43",
        "DNge048", "DNge061", "DNge073", "DNge148", "DNpe016",
    )
    is_dn = sc == "descending_neuron"
    keep[is_dn & (np.isin(tp, key_dn_types) | np.isin(fw, key_dn_types))] = True
    keep[is_dn & np.array([t.startswith("DNg02") for t in tp])] = True  # wing steering DNs
    _add_top(is_dn & np.array([t.startswith("DNg12") for t in tp]), 12)
    # Add top additional DNs connected to VNC + MBON/LAL/VPN
    _add_top(is_dn & (~keep), 120, score=out_syn_all)
    # Bridge interneurons connecting MBON/VPN/LAL -> kept DNs
    dn_kept_vec = (keep & is_dn).astype(np.float32)
    src_brain_vec = (keep & (is_mbon | is_vpn | lal_mask)).astype(np.float32)
    bridge_score = (W5_fwd @ src_brain_vec) * (W5_bwd @ dn_kept_vec)
    _add_top((sc == "cb_intrinsic") & (~keep) & (bridge_score > 0), 180, score=bridge_score)

    # Head motor neurons (MN9 PER + top cb_motor)
    keep[tp == "MN9"] = True
    _add_top(sc == "cb_motor", 24)

    # 10. Complete 6-Leg VNC Motor Units (ALL 387 leg MNs + TTMn/PSI/GFC/b1) + Top VNC Premotor + 10-ch SNs + Key ANs
    keep[mn_leg_id >= 0] = True
    keep[np.isin(tp, ["TTMn", "STTMm", "PSI", "b1 MN"]) | (mt == "EN18B007")] = True
    keep[np.array([t.startswith(("GFC1", "GFC2", "GFC3", "GFC4")) for t in tp])] = True

    # IN19A/09A presynaptic GABA interneurons
    is_in19_09 = np.array([t.startswith(("IN19A", "IN09A")) or m.startswith(("IN19A", "IN09A")) for t, m in zip(tp, mt)])
    _add_top(is_in19_09, 80)

    # Top VNC premotor interneurons connecting kept DNs -> 6-leg MNs
    leg_mn_vec = (mn_leg_id >= 0).astype(np.float32)
    vnc_in_mask = (sc == "vnc_intrinsic") & (~keep)
    vnc_premotor_score = 3.0 * (W5_bwd @ leg_mn_vec) + (W5_fwd @ dn_kept_vec)
    _add_top(vnc_in_mask, 950, score=vnc_premotor_score)

    # 10-channel leg SNs across all 6 legs (guaranteeing every present (leg, channel) slot!)
    for li in range(6):
        for ch in range(10):
            slot_m = (sn_leg_id == li) & (sn_chan_id == ch)
            if np.any(slot_m):
                _add_top(slot_m, 7, balance_lr=False)

    # Key Ascending Neurons (ANs) connecting VNC -> Brain/LAL/SEZ/DAN
    an_mask = (sc == "ascending_neuron") & (~keep)
    an_score = (W5_bwd @ (is_dan | lal_mask | is_dn).astype(np.float32)) + 0.1 * tot_syn
    _add_top(an_mask, 180, score=an_score)

    # Monoaminergic wireless GPCR drivers (OA-VUMa1, OA-AL2/ASM, CSD, ExR2, ExR3)
    gpcr_src = np.array([
        t.startswith(("OA-VUMa1", "OA-AL2", "OA-ASM", "CSD", "ExR2", "ExR3", "PPM1205", "SMP181"))
        or f.startswith(("OA-VUMa1", "CSD", "ExR2", "ExR3", "PPM1205", "SMP181"))
        for t, f in zip(tp, fw)
    ])
    keep[gpcr_src] = True

    return np.where(keep)[0].astype(np.int32)


# ---------------------------------------------------------------------------
# Preset Table Compiler & Cache Loader
# ---------------------------------------------------------------------------
def preset_cache_paths(preset: PresetName, data_dir: Path | str | None = None) -> tuple[Path, Path]:
    d = resolve_data_dir(data_dir)
    return (
        d / f"flynet_preset_{preset}.npz",
        d / f"flynet_preset_{preset}_atlas.json",
    )


def _load_raw_malecns(data_dir: Path) -> dict[str, Any]:
    """Load the 3 MaleCNS v1.0 feather files and compute full-connectome shared properties."""
    import pyarrow.feather as pf

    ann_p = data_dir / MALECNS_FILES["annotations"]
    nt_p = data_dir / MALECNS_FILES["neurotransmitters"]
    w_p = data_dir / MALECNS_FILES["weights"]
    for p in (ann_p, nt_p, w_p):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing MaleCNS v1.0 file: {p}\n"
                f"Run `python -m flynet.data.loader --download` or set FLYNET_DATA_DIR."
            )

    ann = pf.read_feather(str(ann_p))
    nt = pf.read_feather(str(nt_p))
    w_all = pf.read_feather(str(w_p))

    u_bodies = np.union1d(w_all["body_pre"].values, w_all["body_post"].values)
    df = ann[ann["bodyId"].isin(u_bodies)].copy().sort_values("bodyId").reset_index(drop=True)
    df = df.merge(
        nt[["body", "predicted_nt", "predicted_nt_confidence", "ground_truth", "consensus_nt"]],
        left_on="bodyId",
        right_on="body",
        how="left",
    )
    df["side"] = df["somaSide"].fillna(df["rootSide"]).fillna("U")
    n = len(df)
    body_ids = df["bodyId"].values.astype(np.int64)
    bid_to_idx = pd.Series(np.arange(n, dtype=np.int32), index=body_ids)

    pre_all_i = bid_to_idx.loc[w_all["body_pre"].values].values.astype(np.int32)
    post_all_i = bid_to_idx.loc[w_all["body_post"].values].values.astype(np.int32)
    wt_all = w_all["weight"].values.astype(np.float32)

    in_syn_all = np.bincount(post_all_i, weights=wt_all, minlength=n).astype(np.float32)
    out_syn_all = np.bincount(pre_all_i, weights=wt_all, minlength=n).astype(np.float32)
    tot_syn_all = in_syn_all + out_syn_all

    # 3D coordinates (8 nm isotropic MaleCNS voxels -> um)
    pos_um = np.full((n, 3), np.nan, dtype=np.float32)
    has_pos = np.zeros(n, dtype=bool)
    for col in ("somaLocation", "tosomaLocation"):
        vals = df[col].values
        for i in range(n):
            if (not has_pos[i]) and vals[i] is not None:
                v = vals[i]
                if len(v) == 3:
                    pos_um[i, 0] = float(v[0]) * 0.008
                    pos_um[i, 1] = float(v[1]) * 0.008
                    pos_um[i, 2] = float(v[2]) * 0.008
                    has_pos[i] = True
    missing = np.where(~has_pos)[0]
    if len(missing) > 0:
        W_sym = sparse.csr_matrix((wt_all, (pre_all_i, post_all_i)), shape=(n, n)) + sparse.csr_matrix(
            (wt_all, (post_all_i, pre_all_i)), shape=(n, n)
        )
        known_f = has_pos.astype(np.float32)
        pos_zero = np.where(has_pos[:, None], pos_um, 0.0).astype(np.float32)
        num = W_sym @ pos_zero
        den = W_sym @ known_f
        ok = (~has_pos) & (den > 0.0)
        pos_um[ok] = num[ok] / den[ok, None]
        has_pos[ok] = True
        if not np.all(has_pos):
            pos_um[~has_pos] = np.nanmedian(pos_um, axis=0)

    nt_res = _repair_neurotransmitters(df)
    hex1, hex2, pr_subtype = _compute_retinotopy_coordinates(df, pre_all_i, post_all_i, wt_all, pos_um)
    mn_leg_id, mn_pool_id, mn_tier_id, mn_size_s, sn_leg_id, sn_chan_id = _classify_leg_mn_and_sn(df, in_syn_all)

    return {
        "df": df,
        "body_ids": body_ids,
        "pre_all_i": pre_all_i,
        "post_all_i": post_all_i,
        "wt_all": wt_all,
        "in_syn_all": in_syn_all,
        "out_syn_all": out_syn_all,
        "tot_syn_all": tot_syn_all,
        "pos_um": pos_um,
        "nt_code": nt_res["nt_code"],
        "nt_sign": nt_res["nt_sign"],
        "is_monoamine": nt_res["is_monoamine"],
        "nt_stats": nt_res["stats"],
        "hex1": hex1,
        "hex2": hex2,
        "pr_subtype": pr_subtype,
        "mn_leg_id": mn_leg_id,
        "mn_pool_id": mn_pool_id,
        "mn_tier_id": mn_tier_id,
        "mn_size_s": mn_size_s,
        "sn_leg_id": sn_leg_id,
        "sn_chan_id": sn_chan_id,
    }


def _compile_single_preset(
    preset: PresetName,
    raw: dict[str, Any],
    cache_npz: Path,
    atlas_json: Path,
    min_syn: int = 5,
    n_delay_bins: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile one preset (`full_malecns`, `fast_75k`, or `lite_6k`) from shared raw MaleCNS data."""
    from flynet.core.flycellatlas_biophysics import (
        ENGINE_BIOPHYSICS_DEFAULTS,
        FAMILY_NAMES,
        STP_PRESYN_TABLE,
        assign_flycellatlas_families,
        build_biophysical_vectors,
    )

    t0 = time.perf_counter()
    df_full: pd.DataFrame = raw["df"]
    n_full = len(df_full)
    p = ENGINE_BIOPHYSICS_DEFAULTS

    keep_g = _select_preset_indices(
        preset=preset,
        df=df_full,
        pre_all_i=raw["pre_all_i"],
        post_all_i=raw["post_all_i"],
        wt_all=raw["wt_all"],
        in_syn_all=raw["in_syn_all"],
        out_syn_all=raw["out_syn_all"],
        mn_leg_id=raw["mn_leg_id"],
        sn_leg_id=raw["sn_leg_id"],
        sn_chan_id=raw["sn_chan_id"],
        hex1=raw["hex1"],
        hex2=raw["hex2"],
    )
    n = len(keep_g)
    g2l = np.full(n_full, -1, dtype=np.int32)
    g2l[keep_g] = np.arange(n, dtype=np.int32)

    df = df_full.iloc[keep_g].reset_index(drop=True)
    body_ids = raw["body_ids"][keep_g]
    pos_um = raw["pos_um"][keep_g]
    nt_code = raw["nt_code"][keep_g]
    nt_sign = raw["nt_sign"][keep_g]
    is_mono = raw["is_monoamine"][keep_g]
    hex1 = raw["hex1"][keep_g]
    hex2 = raw["hex2"][keep_g]
    pr_subtype = raw["pr_subtype"][keep_g]
    mn_leg_id = raw["mn_leg_id"][keep_g]
    mn_pool_id = raw["mn_pool_id"][keep_g]
    mn_tier_id = raw["mn_tier_id"][keep_g]
    mn_size_s = raw["mn_size_s"][keep_g]
    sn_leg_id = raw["sn_leg_id"][keep_g]
    sn_chan_id = raw["sn_chan_id"][keep_g]

    sc = df["superclass"].fillna("").values.astype("U32")
    tp = df["type"].fillna("").values.astype("U48")
    fw = df["flywireType"].fillna("").values.astype("U48")
    mt = df["mancType"].fillna("").values.astype("U48")
    side = df["side"].fillna("U").values.astype("U4")
    inst = df["instance"].fillna("").values.astype("U48")
    syns = df["synonyms"].fillna("").values.astype("U64")
    cls_str = df["class"].fillna("").values.astype("U32")
    sub_str = df["subclass"].fillna("").values.astype("U32")
    rec_str = df["receptorType"].fillna("").values.astype("U32")

    # Remap all >=1 edges within this preset
    pre_loc_all = g2l[raw["pre_all_i"]]
    post_loc_all = g2l[raw["post_all_i"]]
    edge_in = (pre_loc_all >= 0) & (post_loc_all >= 0)
    pre_a = pre_loc_all[edge_in]
    post_a = post_loc_all[edge_in]
    wt_a = raw["wt_all"][edge_in]

    in_syn_local = np.bincount(post_a, weights=wt_a, minlength=n).astype(np.float32)
    out_syn_local = np.bincount(pre_a, weights=wt_a, minlength=n).astype(np.float32)
    tot_syn_for_morph = raw["tot_syn_all"][keep_g]

    # 1. 24-Family FlyCellAtlas Biophysical Parameters
    ti_ext_code = MN_POOL_NAMES.index("Ti_ext")
    fam_id, is_seti = assign_flycellatlas_families(
        superclasses=sc,
        cell_types=tp,
        nt_sign=nt_sign,
        mn_leg_id=mn_leg_id,
        mn_pool_id=mn_pool_id,
        mn_tier_id=mn_tier_id,
        ti_ext_pool_code=ti_ext_code,
    )
    bio = build_biophysical_vectors(
        family_id=fam_id,
        cell_types=tp,
        tot_syn_all=tot_syn_for_morph,
        mn_leg_id=mn_leg_id,
        mn_size_s=mn_size_s,
        is_seti=is_seti,
    )

    # 2. Presynaptic O(N) Tsodyks-Markram STP vectors
    u_stp_0 = np.full(n, STP_PRESYN_TABLE["DEFAULT"][0], dtype=np.float32)
    tau_rec_stp = np.full(n, STP_PRESYN_TABLE["DEFAULT"][1], dtype=np.float32)
    tau_fac_stp = np.full(n, STP_PRESYN_TABLE["DEFAULT"][2], dtype=np.float32)

    def _set_stp(mask: np.ndarray, key: str) -> None:
        u0, tr, tf = STP_PRESYN_TABLE[key]
        u_stp_0[mask] = u0
        tau_rec_stp[mask] = tr
        tau_fac_stp[mask] = tf

    _set_stp(np.isin(sc, ["cb_sensory", "ol_sensory", "vnc_sensory", "sensory_ascending"]), "SENSORY")
    _set_stp(np.array([t.startswith("ORN") for t in tp]), "ORN")
    _set_stp(np.isin(fam_id, [6, 12]), "PN_VPN")
    _set_stp(fam_id == 8, "KC")
    _set_stp(np.isin(fam_id, [9, 16]), "MBON_DN")

    # 3. Canonical Organ & Group Index Arrays
    atlas_arrays: dict[str, np.ndarray] = {}
    organs_meta: dict[str, dict[str, int]] = {}

    def reg(name: str, mask: np.ndarray) -> np.ndarray:
        idx = np.where(mask)[0].astype(np.int32)
        idx_l = idx[side[idx] == "L"]
        idx_r = idx[side[idx] == "R"]
        atlas_arrays[f"idx_{name}"] = idx
        atlas_arrays[f"idx_{name}_L"] = idx_l
        atlas_arrays[f"idx_{name}_R"] = idx_r
        organs_meta[name] = {"total": int(len(idx)), "L": int(len(idx_l)), "R": int(len(idx_r))}
        return idx

    is_kc = np.array([t.startswith("KC") for t in tp])
    is_mbon = np.array([t.startswith("MBON") for t in tp])
    is_dan = np.array([t.startswith(("PAM", "PPL1", "PPL2")) for t in tp])
    is_dn = sc == "descending_neuron"

    reg("R1_R6", np.array([t.startswith(("R1-R6", "R1-6")) for t in tp]))
    reg("R7", np.array([t.startswith("R7") and not t.startswith("R7R8") for t in tp]))
    reg("R8", np.array([t.startswith("R8") for t in tp]))
    reg("DRA", np.isin(tp, ["R7d", "R8d"]))
    reg("ol_sensory", sc == "ol_sensory")
    reg("VPN", sc == "visual_projection")
    reg("LPTC", np.array([t.startswith(("VS", "HS", "H1", "H2", "LPT")) for t in tp]))
    reg("OCG", np.array([t.startswith("OCG") for t in tp]))
    reg("JO_A", np.array([t.startswith("JO-A") or f.startswith("JO-A") for t, f in zip(tp, fw)]))
    reg("JO_B", np.array([t.startswith("JO-B") or f.startswith("JO-B") for t, f in zip(tp, fw)]))
    reg("JO_CE", np.array([t.startswith(("JO-C", "JO-D", "JO-E", "JO-F")) or f.startswith(("JO-C", "JO-D", "JO-E", "JO-F")) for t, f in zip(tp, fw)]))
    reg("ORN", np.array([t.startswith("ORN") for t in tp]))
    reg("VP", np.array([t.startswith(("TRN_VP", "HRN_VP")) for t in tp]))
    reg("GRN_sweet", np.array([t.startswith("LB1") for t in tp]))
    reg("GRN_water", np.array([t.startswith("LB3") for t in tp]))
    reg("GRN_bitter", np.array([t.startswith(("LB2", "LB4", "dorsal_tpGRN")) for t in tp]))
    reg("nociceptor", np.array([t.startswith("TRN_VP") for t in tp]) | np.isin(rec_str, ["putative_ppk23", "putative_ppk25"]))
    reg("LgAG", np.array([t.startswith("LgAG") for t in tp]))
    reg("ENS", (sc == "ENS") | np.array([t.startswith("ENS") for t in tp]))
    reg("SEZ", (sc == "cb_intrinsic") & np.array([t.startswith(("GNG", "PRW", "SAD")) for t in tp]))
    reg("KC", is_kc)
    reg("MBON", is_mbon)
    reg("MBON_approach", is_mbon & np.isin(tp, list(MBON_APPROACH_TYPES)))
    reg("MBON_avoid", is_mbon & np.isin(tp, list(MBON_AVOID_TYPES)))
    reg("DAN", is_dan)
    reg("PAM", np.array([t.startswith("PAM") for t in tp]))
    reg("PPL1", np.array([t.startswith("PPL1") for t in tp]))
    reg("PPL2", np.array([t.startswith("PPL2") for t in tp]))
    reg("APL", tp == "APL")
    reg("DPM", tp == "DPM")
    reg("EPG", np.array([t.startswith("EPG") for t in tp]))
    reg("Delta7", tp == "Delta7")
    reg("PEN", np.array([t.startswith("PEN") for t in tp]))
    reg("PFL", np.isin(tp, ["PFL1", "PFL2", "PFL3"]))
    reg("DN", is_dn)
    reg("AN", sc == "ascending_neuron")
    reg("DN_forward", is_dn & (np.isin(tp, ["DNp36", "DNg97", "DNa02", "DNb01", "DNa03"]) | np.isin(fw, ["DNp36", "DNg97", "DNa02", "DNb01"])))
    reg("DN_turn_L", is_dn & (side == "L") & np.isin(tp, ["DNa02", "DNa01", "DNb01", "DNb02", "DNg97"]))
    reg("DN_turn_R", is_dn & (side == "R") & np.isin(tp, ["DNa02", "DNa01", "DNb01", "DNb02", "DNg97"]))
    reg("DN_escape", is_dn & np.isin(tp, ["DNp01", "DNp02", "DNp03", "DNp06"]))
    reg("DN_halt", is_dn & np.isin(tp, ["DNp09", "DNg93", "MDN"]))
    reg("DN_groom", is_dn & (np.isin(tp, ["DNg62", "DNge078", "DNg11"]) | np.array([t.startswith("DNg12") for t in tp])))
    reg("DN_wing_L", is_dn & (side == "L") & (np.array([t.startswith("DNg02") for t in tp]) | np.isin(tp, ["pIP10", "DNp07", "DNp10"])))
    reg("DN_wing_R", is_dn & (side == "R") & (np.array([t.startswith("DNg02") for t in tp]) | np.isin(tp, ["pIP10", "DNp07", "DNp10"])))
    reg("MN_PER", tp == "MN9")
    reg("MN_6leg", mn_leg_id >= 0)
    reg("SN_10ch", sn_leg_id >= 0)
    reg("DNp01_GF", tp == "DNp01")
    reg("TTMn", tp == "TTMn")
    reg("PSI", (tp == "PSI") | (mt == "EN18B007"))
    reg("GFC1_4", np.array([t.startswith(("GFC1", "GFC2", "GFC3", "GFC4")) for t in tp]))
    reg("AMMC_A1", np.array(["AMMC-A1" in str(t) or "AMMC-A1" in str(f) or "AMMC-A1" in str(s) for t, f, s in zip(tp, fw, syns)]))
    reg("IN19A_09A", np.array([t.startswith(("IN19A", "IN09A")) or m.startswith(("IN19A", "IN09A")) for t, m in zip(tp, mt)]))

    # 4. Unified (3N, D*N) 3-NT x D-Delay CSR Matrix
    m_filt = wt_a >= float(min_syn)
    pre_f = pre_a[m_filt]
    post_f = post_a[m_filt]
    wt_f = wt_a[m_filt]

    # Route ALL fast KC <-> KC edges to slow mAChR-B GIRK + Inx5/6 electrical gap junctions
    kk_mask = is_kc[pre_f] & is_kc[post_f]
    kk_pre_g = pre_f[kk_mask]
    kk_post_g = post_f[kk_mask]
    kk_wt = wt_f[kk_mask]

    keep_e = (~kk_mask) & (nt_code[pre_f] != 0)
    pre_k = pre_f[keep_e]
    post_k = post_f[keep_e]
    wt_k = wt_f[keep_e]
    nc_k = nt_code[pre_k]

    # 3D continuous axonal conduction delay (1..D ms)
    diff_um = pos_um[pre_k] - pos_um[post_k]
    dist_um = np.sqrt(np.sum(diff_um * diff_um, axis=1))
    v_um_ms = np.full(len(pre_k), 240.0, dtype=np.float32)
    gf_idxs = atlas_arrays["idx_DNp01_GF"]
    if len(gf_idxs) > 0:
        v_um_ms[np.isin(pre_k, gf_idxs)] = 2000.0
    delay_ms_float = 0.6 + (1.25 * dist_um) / v_um_ms
    delay_bin = np.clip(np.rint(delay_ms_float).astype(np.int32), 1, int(n_delay_bins)) - 1

    # Discrete charge-conserving conductance gains (nS / g_eff)
    dg_ach = _discrete_charge_dg(p["w_syn_mv"], p["e_ach_mv"] - (-52.0), p["tau_ach_ms"], p["tau_ref_shiu_ms"])
    dg_gaba = _discrete_charge_dg(p["w_syn_mv"], p["e_gaba_mv"] - (-52.0), p["tau_gaba_ms"], p["tau_ref_shiu_ms"])
    dg_glucl = _discrete_charge_dg(p["w_syn_mv"], p["e_glucl_mv"] - (-52.0), p["tau_glucl_ms"], p["tau_ref_shiu_ms"])

    # Postsynaptic scaling (use local in-degree for lite_6k VNC so subcircuit gain stays balanced!)
    in_syn_ref = in_syn_local if preset == "lite_6k" else raw["in_syn_all"][keep_g]
    is_vnc_post = np.isin(sc[post_k], ["vnc_intrinsic", "vnc_motor", "ascending_neuron", "vnc_sensory", "vnc_efferent"])
    is_vnc_mn_post = sc[post_k] == "vnc_motor"
    u_post = in_syn_ref[post_k] + float(p["vnc_u0_syn"])

    g_eff_ds = bio["g_eff_ds"]
    post_scale = g_eff_ds[post_k].copy()
    vnc_in_m = is_vnc_post & (~is_vnc_mn_post)
    post_scale[vnc_in_m] = g_eff_ds[post_k[vnc_in_m]] * (
        (600.0 ** float(p["vnc_in_gamma"])) / (u_post[vnc_in_m] ** float(p["vnc_in_gamma"]))
    )
    post_scale[is_vnc_mn_post] = (
        g_eff_ds[post_k[is_vnc_mn_post]]
        * ((1200.0 ** float(p["vnc_mn_gamma"])) / (u_post[is_vnc_mn_post] ** float(p["vnc_mn_gamma"])))
        * 1.35
    )

    is_dn_pre = sc[pre_k] == "descending_neuron"
    is_sn_pre = np.isin(sc[pre_k], ["vnc_sensory", "sensory_ascending"])

    vnc_exc_mult = np.ones(len(pre_k), dtype=np.float32)
    vnc_exc_mult[vnc_in_m] = float(p["vnc_in_exc_gain"])
    vnc_exc_mult[is_vnc_mn_post] = float(p["vnc_mn_exc_gain"])
    vnc_exc_mult = np.where(is_vnc_post & is_dn_pre, vnc_exc_mult * float(p["vnc_dn_boost"]), vnc_exc_mult)
    vnc_exc_mult = np.where(is_vnc_post & is_sn_pre, vnc_exc_mult * float(p["vnc_sn_gain"]), vnc_exc_mult)
    vnc_inh_mult = np.where(is_vnc_post, float(p["vnc_inh_gain"]), 1.0).astype(np.float32)

    s_ach = bio["scale_nachr"][post_k]
    s_gaba = bio["scale_rdl_ort"][post_k]
    s_glucl = bio["scale_glucl"][post_k]

    rows_l, cols_l, vals_l = [], [], []

    # 1) Pure ACh (nc == 1) -> row block 0
    m1 = nc_k == 1
    if np.any(m1):
        rows_l.append(post_k[m1])
        cols_l.append(delay_bin[m1] * n + pre_k[m1])
        vals_l.append(wt_k[m1] * float(dg_ach) * post_scale[m1] * s_ach[m1] * vnc_exc_mult[m1])

    # 2) Pure GABA (nc == 2) & Histamine Ort (nc == 4) -> row block 1
    m24 = (nc_k == 2) | (nc_k == 4)
    if np.any(m24):
        rows_l.append(n + post_k[m24])
        cols_l.append(delay_bin[m24] * n + pre_k[m24])
        vals_l.append(wt_k[m24] * float(dg_gaba) * post_scale[m24] * s_gaba[m24] * vnc_inh_mult[m24])

    # 3) Pure GluCla (nc == 3) -> row block 2
    m3 = nc_k == 3
    if np.any(m3):
        rows_l.append(2 * n + post_k[m3])
        cols_l.append(delay_bin[m3] * n + pre_k[m3])
        vals_l.append(wt_k[m3] * float(dg_glucl) * post_scale[m3] * s_glucl[m3] * vnc_inh_mult[m3])

    # 4) Dual R8 (nc == 5): 50% nAChR (row 0) + 50% Ort HisCl1 (row 1)
    m5 = nc_k == 5
    if np.any(m5):
        rows_l.append(post_k[m5])
        cols_l.append(delay_bin[m5] * n + pre_k[m5])
        vals_l.append(0.5 * wt_k[m5] * float(dg_ach) * post_scale[m5] * s_ach[m5])
        rows_l.append(n + post_k[m5])
        cols_l.append(delay_bin[m5] * n + pre_k[m5])
        vals_l.append(0.5 * wt_k[m5] * float(dg_gaba) * post_scale[m5] * s_gaba[m5])

    # 5) Dual Mi9 (nc == 6): 50% Rdl GABA (row 1) + 50% GluCla (row 2)
    m6 = nc_k == 6
    if np.any(m6):
        rows_l.append(n + post_k[m6])
        cols_l.append(delay_bin[m6] * n + pre_k[m6])
        vals_l.append(0.5 * wt_k[m6] * float(dg_gaba) * post_scale[m6] * s_gaba[m6])
        rows_l.append(2 * n + post_k[m6])
        cols_l.append(delay_bin[m6] * n + pre_k[m6])
        vals_l.append(0.5 * wt_k[m6] * float(dg_glucl) * post_scale[m6] * s_glucl[m6])

    all_rows = np.concatenate(rows_l).astype(np.int32)
    all_cols = np.concatenate(cols_l).astype(np.int32)
    all_vals = np.concatenate(vals_l).astype(np.float32)

    W_tri = sparse.csr_matrix((all_vals, (all_rows, all_cols)), shape=(3 * n, int(n_delay_bins) * n))
    W_tri.sort_indices()
    W_tri.sum_duplicates()

    # Exact ON-pathway resting balance for L1 tonic GluCla disinhibition (full_malecns):
    # Compute exact steady-state g_glucl received from resting L1 cells and add matching
    # tonic excitatory conductance on ON-pathway targets (Mi1, Tm3, L5) so darkness stays
    # strictly at V_d == E_L while light-evoked L1 hyperpolarization cleanly disinhibits ON!
    g_tonic = bio["g_tonic"].copy()
    is_l1_tonic = bio["is_l1_tonic"].astype(bool)
    if np.any(is_l1_tonic):
        r_l1_rest = np.zeros(n, dtype=np.float32)
        sig_l1 = 1.0 / (1.0 + np.exp(-(bio["e_l"][is_l1_tonic] - bio["grade_v_half"][is_l1_tonic]) / np.maximum(bio["grade_k_slope"][is_l1_tonic], 1e-3)))
        r_l1_rest[is_l1_tonic] = bio["grade_gain"][is_l1_tonic] * sig_l1
        sp_rest_stack = np.tile(r_l1_rest, int(n_delay_bins))
        tri_rest = W_tri @ sp_rest_stack
        q_glucl = math.exp(-1.0 / float(p["tau_glucl_ms"]))
        g_glucl_rest = tri_rest[2 * n :] / (1.0 - q_glucl)
        on_targets = np.isin(tp, ["Mi1", "Tm3", "L5"]) & (g_glucl_rest > 0.0)
        if np.any(on_targets):
            e_l_t = bio["e_l"][on_targets]
            # Exact equilibrium at V_d = E_L: g_tonic * (E_ACh - E_L) == g_glucl_rest * (E_L - E_GluCl)
            bal = g_glucl_rest[on_targets] * (e_l_t - float(p["e_glucl_mv"])) / np.maximum(float(p["e_ach_mv"]) - e_l_t, 1.0)
            g_tonic[on_targets] += np.minimum(bal, 2.5 * bio["g_ld"][on_targets])

    # 5. Mushroom Body Plasticity Sub-Tables (Exact CSR indices + DAN/KC/MBON connectome)
    kc_loc_arr = atlas_arrays["idx_KC"]
    mbon_loc_arr = atlas_arrays["idx_MBON"]
    dan_loc_arr = atlas_arrays["idx_DAN"]
    n_kc = len(kc_loc_arr)
    n_mbon = len(mbon_loc_arr)
    n_dan = len(dan_loc_arr)

    g_to_kc = np.full(n, -1, dtype=np.int32)
    g_to_kc[kc_loc_arr] = np.arange(n_kc, dtype=np.int32)
    g_to_mbon = np.full(n, -1, dtype=np.int32)
    g_to_mbon[mbon_loc_arr] = np.arange(n_mbon, dtype=np.int32)
    g_to_dan = np.full(n, -1, dtype=np.int32)
    g_to_dan[dan_loc_arr] = np.arange(n_dan, dtype=np.int32)

    # Locate exact CSR value positions of all KC -> MBON cholinergic plastic edges
    km_csr_pos, km_kc_i, km_mbon_i, km_syn = [], [], [], []
    # Also compute exact raw synapse count lookup for KC->MBON pairs
    km_raw_m = is_kc[pre_f] & is_mbon[post_f]
    km_syn_map: dict[tuple[int, int], float] = {}
    for pr, po, ww in zip(pre_f[km_raw_m], post_f[km_raw_m], wt_f[km_raw_m]):
        km_syn_map[(int(pr), int(po))] = km_syn_map.get((int(pr), int(po)), 0.0) + float(ww)

    for mb_i, mb_g in enumerate(mbon_loc_arr):
        s_p = int(W_tri.indptr[mb_g])
        e_p = int(W_tri.indptr[mb_g + 1])
        for pos in range(s_p, e_p):
            pre_orig = int(W_tri.indices[pos]) % n
            kc_i = int(g_to_kc[pre_orig])
            if kc_i >= 0:
                km_csr_pos.append(pos)
                km_kc_i.append(kc_i)
                km_mbon_i.append(mb_i)
                km_syn.append(km_syn_map.get((pre_orig, int(mb_g)), 5.0))

    # Sparse KC <-> KC mAChR-B CSR
    W_machrb = sparse.csr_matrix(
        (kk_wt * float(p["machrb_gk_per_syn"]), (g_to_kc[kk_post_g], g_to_kc[kk_pre_g])),
        shape=(n_kc, n_kc),
        dtype=np.float32,
    )
    W_machrb.sort_indices()
    W_machrb.sum_duplicates()

    # Exact connectome W_{DAN -> MBON} (with >=1 syn fallback for MBONs with 0 >=5 syn DAN inputs!)
    dm5 = is_dan[pre_f] & is_mbon[post_f]
    W_dm = sparse.csr_matrix(
        (wt_f[dm5], (g_to_mbon[post_f[dm5]], g_to_dan[pre_f[dm5]])),
        shape=(n_mbon, n_dan),
        dtype=np.float32,
    )
    row_sums = np.asarray(W_dm.sum(axis=1)).ravel()
    uncovered = np.where(row_sums <= 0.0)[0]
    if len(uncovered) > 0:
        unc_set = set(int(mbon_loc_arr[u]) for u in uncovered)
        dm1 = is_dan[pre_a] & np.isin(post_a, list(unc_set))
        if np.any(dm1):
            W_dm_fb = sparse.csr_matrix(
                (wt_a[dm1], (g_to_mbon[post_a[dm1]], g_to_dan[pre_a[dm1]])),
                shape=(n_mbon, n_dan),
                dtype=np.float32,
            )
            W_dm = (W_dm + W_dm_fb).tocsr()
    # Row-normalize W_dm so each MBON compartment integrates normalized DAN release
    row_sums = np.asarray(W_dm.sum(axis=1)).ravel()
    inv_rs = np.where(row_sums > 0.0, 1.0 / np.maximum(row_sums, 1e-6), 0.0).astype(np.float32)
    W_dm = (sparse.diags(inv_rs) @ W_dm).tocsr()
    W_dm.sort_indices()

    # Exact connectome W_{DAN -> KC} (axo-axonic spillover, normalized per KC)
    dk5 = is_dan[pre_f] & is_kc[post_f]
    W_dk = sparse.csr_matrix(
        (wt_f[dk5], (g_to_kc[post_f[dk5]], g_to_dan[pre_f[dk5]])),
        shape=(n_kc, n_dan),
        dtype=np.float32,
    )
    dk_rs = np.asarray(W_dk.sum(axis=1)).ravel()
    inv_dk = np.where(dk_rs > 0.0, 1.0 / np.maximum(dk_rs, 1e-6), 0.0).astype(np.float32)
    W_dk = (sparse.diags(inv_dk) @ W_dk).tocsr()
    W_dk.sort_indices()

    # Exact connectome W_{DAN <-> DAN} (Dop2R lateral inhibition)
    dd5 = is_dan[pre_f] & is_dan[post_f] & (pre_f != post_f)
    W_dd = sparse.csr_matrix(
        (wt_f[dd5], (g_to_dan[post_f[dd5]], g_to_dan[pre_f[dd5]])),
        shape=(n_dan, n_dan),
        dtype=np.float32,
    )
    W_dd.sort_indices()
    W_dd.sum_duplicates()

    # 6. Pan-CNS Electrical Gap-Junction Laplacian (Ohmic d/s + Rectifying ShakB)
    gap_d_u, gap_d_v, gap_d_g = [], [], []
    gap_s_u, gap_s_v, gap_s_g = [], [], []
    rect_u, rect_v, rect_gmin, rect_gmax, rect_is_d = [], [], [], [], []

    def _add_ohmic(u_arr: np.ndarray, v_arr: np.ndarray, g_arr: np.ndarray, comp: str) -> None:
        if len(u_arr) == 0:
            return
        lu, lv, lg = (gap_d_u, gap_d_v, gap_d_g) if comp == "d" else (gap_s_u, gap_s_v, gap_s_g)
        lu.extend([u_arr.astype(np.int32), v_arr.astype(np.int32)])
        lv.extend([v_arr.astype(np.int32), u_arr.astype(np.int32)])
        lg.extend([g_arr.astype(np.float32), g_arr.astype(np.float32)])

    def _add_rect(u_a: np.ndarray, v_a: np.ndarray, gmn: float, gmx: float, is_d: int) -> None:
        if len(u_a) == 0:
            return
        rect_u.append(u_a.astype(np.int32))
        rect_v.append(v_a.astype(np.int32))
        rect_gmin.append(np.full(len(u_a), gmn, dtype=np.float32))
        rect_gmax.append(np.full(len(u_a), gmx, dtype=np.float32))
        rect_is_d.append(np.full(len(u_a), is_d, dtype=np.int8))

    # APL <-> DPM (Inx6/Inx7 ohmic)
    for sd in ("L", "R"):
        a_s = atlas_arrays[f"idx_APL_{sd}"]
        d_s = atlas_arrays[f"idx_DPM_{sd}"]
        if len(a_s) and len(d_s):
            _add_ohmic(a_s[:1], d_s[:1], np.array([0.040], dtype=np.float32), "s")

    # KC <-> KC (Inx5/Inx6 ohmic)
    if len(kk_pre_g) > 0:
        u_kk = np.minimum(kk_pre_g, kk_post_g)
        v_kk = np.maximum(kk_pre_g, kk_post_g)
        k_kk = u_kk != v_kk
        if np.any(k_kk):
            pairs_kk = np.unique(np.stack([u_kk[k_kk], v_kk[k_kk]], axis=1), axis=0)
            deg_kk = np.bincount(np.concatenate([pairs_kk[:, 0], pairs_kk[:, 1]]), minlength=n)
            g_kk = 0.012 / np.sqrt(np.maximum(deg_kk[pairs_kk[:, 0]], deg_kk[pairs_kk[:, 1]]).astype(np.float32) + 1.0)
            _add_ohmic(pairs_kk[:, 0], pairs_kk[:, 1], g_kk, "s")

    # LPTC ohmic
    lptc_set = np.zeros(n, dtype=bool)
    lptc_set[atlas_arrays["idx_LPTC"]] = True
    m_lptc = lptc_set[pre_f] & lptc_set[post_f] & (pre_f < post_f)
    if np.any(m_lptc):
        _add_ohmic(pre_f[m_lptc], post_f[m_lptc], np.full(int(m_lptc.sum()), 0.18, dtype=np.float32), "s")

    # Bilateral same-type DN <-> DN
    m_dndn = is_dn[pre_f] & is_dn[post_f] & (pre_f < post_f) & (tp[pre_f] == tp[post_f]) & (tp[pre_f] != "")
    if np.any(m_dndn):
        _add_ohmic(pre_f[m_dndn], post_f[m_dndn], np.full(int(m_dndn.sum()), 0.05, dtype=np.float32), "s")

    # Synergistic same-leg same-pool MN <-> MN
    is_leg_mn = mn_leg_id >= 0
    m_mnmn = is_leg_mn[pre_f] & is_leg_mn[post_f] & (pre_f < post_f) & (mn_leg_id[pre_f] == mn_leg_id[post_f]) & (mn_pool_id[pre_f] == mn_pool_id[post_f])
    if np.any(m_mnmn):
        _add_ohmic(pre_f[m_mnmn], post_f[m_mnmn], np.full(int(m_mnmn.sum()), 0.06, dtype=np.float32), "s")

    # Giant Fiber circuit (rectifying ShakB(N+16)/(L) + ohmic GFC)
    if len(gf_idxs) == 2:
        _add_ohmic(gf_idxs[:1], gf_idxs[1:2], np.array([0.40], dtype=np.float32), "s")
    gf_bool = np.zeros(n, dtype=bool)
    gf_bool[gf_idxs] = True
    joa_lc4 = np.zeros(n, dtype=bool)
    joa_lc4[atlas_arrays["idx_JO_A"]] = True
    joa_lc4[(tp == "LC4") | (tp == "LPLC2")] = True
    m_to_gf = joa_lc4[pre_a] & gf_bool[post_a] & (wt_a >= 2)
    if np.any(m_to_gf):
        pairs = np.unique(np.stack([pre_a[m_to_gf], post_a[m_to_gf]], axis=1), axis=0)
        _add_rect(pairs[:, 0], pairs[:, 1], 0.015, 0.12, 1)

    for sd in ("L", "R"):
        ja_s = atlas_arrays[f"idx_JO_A_{sd}"]
        am_s = atlas_arrays[f"idx_AMMC_A1_{sd}"]
        if len(ja_s) and len(am_s):
            _add_rect(np.repeat(ja_s, len(am_s)), np.tile(am_s, len(ja_s)), 0.010, 0.06, 1)
        gf_s = atlas_arrays[f"idx_DNp01_GF_{sd}"]
        if len(gf_s) == 0:
            continue
        t_s = atlas_arrays[f"idx_TTMn_{sd}"]
        p_s = atlas_arrays[f"idx_PSI_{sd}"]
        g_s = atlas_arrays[f"idx_GFC1_4_{sd}"]
        if len(t_s):
            _add_rect(np.repeat(gf_s, len(t_s)), np.tile(t_s, len(gf_s)), 0.30, 2.50, 0)
        if len(p_s):
            _add_rect(np.repeat(gf_s, len(p_s)), np.tile(p_s, len(gf_s)), 0.20, 1.50, 0)
        if len(g_s):
            _add_ohmic(np.repeat(gf_s, len(g_s)), np.tile(g_s, len(gf_s)), np.full(len(g_s) * len(gf_s), 0.25, dtype=np.float32), "s")

    def _build_sym_gap_csr(u_l, v_l, g_l):
        if not u_l:
            return sparse.csr_matrix((n, n), dtype=np.float32), np.zeros(n, dtype=np.float32)
        G = sparse.csr_matrix((np.concatenate(g_l), (np.concatenate(u_l), np.concatenate(v_l))), shape=(n, n), dtype=np.float32)
        G.sum_duplicates()
        G = (0.5 * (G + G.T)).tocsr()
        G.sort_indices()
        return G, np.asarray(G.sum(axis=1)).ravel().astype(np.float32)

    G_gap_d, ggap_d_sum = _build_sym_gap_csr(gap_d_u, gap_d_v, gap_d_g)
    G_gap_s, ggap_s_sum = _build_sym_gap_csr(gap_s_u, gap_s_v, gap_s_g)
    rect_u_a = np.concatenate(rect_u) if rect_u else np.zeros(0, dtype=np.int32)
    rect_v_a = np.concatenate(rect_v) if rect_v else np.zeros(0, dtype=np.int32)
    rect_gmin_a = np.concatenate(rect_gmin) if rect_gmin else np.zeros(0, dtype=np.float32)
    rect_gmax_a = np.concatenate(rect_gmax) if rect_gmax else np.zeros(0, dtype=np.float32)
    rect_is_d_a = np.concatenate(rect_is_d) if rect_is_d else np.zeros(0, dtype=np.int8)

    # 7. Wireless Monoaminergic GPCR Sources & Targets
    def _gpcr_targets(src_mask: np.ndarray, max_targets: int = 4000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src_idx = np.where(src_mask)[0].astype(np.int32)
        if len(src_idx) == 0:
            return src_idx, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        src_set = np.zeros(n, dtype=bool)
        src_set[src_idx] = True
        m_e = src_set[pre_a] & (wt_a >= 3)
        if not np.any(m_e):
            return src_idx, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        tgt_syn = np.bincount(post_a[m_e], weights=wt_a[m_e], minlength=n)
        nz = np.where(tgt_syn > 0)[0]
        if len(nz) > max_targets:
            nz = nz[np.argpartition(tgt_syn[nz], -max_targets)[-max_targets:]]
        nz = np.sort(nz).astype(np.int32)
        w_norm = (tgt_syn[nz] / (float(np.max(tgt_syn[nz])) + 1e-6)).astype(np.float32)
        return src_idx, nz, w_norm

    m_oa_vuma1 = np.array([t.startswith("OA-VUMa1") or f.startswith("OA-VUMa1") for t, f in zip(tp, fw)])
    m_oa_optic = np.array([t.startswith(("OA-AL2", "OA-ASM", "OA-VUMa")) for t in tp]) & (~m_oa_vuma1)
    m_csd = (tp == "CSD") | (fw == "CSD")
    m_exr3 = np.array([t.startswith("ExR3") or f.startswith("ExR3") for t, f in zip(tp, fw)])
    m_da_cx = np.array([t.startswith(("ExR2", "PPM1205", "SMP181")) or f.startswith(("ExR2", "PPM1205", "SMP181")) for t, f in zip(tp, fw)])
    m_da_ppl2 = np.array([t.startswith("PPL2") for t in tp])

    oa_vuma1_src, oa_vuma1_tgt, oa_vuma1_w = _gpcr_targets(m_oa_vuma1)
    oa_optic_src, oa_optic_tgt, oa_optic_w = _gpcr_targets(m_oa_optic)
    s5ht_al_src, s5ht_al_tgt, s5ht_al_w = _gpcr_targets(m_csd)
    s5ht_cx_src, s5ht_cx_tgt, s5ht_cx_w = _gpcr_targets(m_exr3)
    da_cx_src, da_cx_tgt, da_cx_w = _gpcr_targets(m_da_cx)
    da_ppl2_src, da_ppl2_tgt, da_ppl2_w = _gpcr_targets(m_da_ppl2)

    # Pack fast .npz cache
    tables: dict[str, Any] = {
        "schema_version": np.array([CACHE_SCHEMA_VERSION], dtype=np.int32),
        "n_neurons": np.array([n], dtype=np.int32),
        "n_delay_bins": np.array([int(n_delay_bins)], dtype=np.int32),
        "min_syn": np.array([int(min_syn)], dtype=np.int32),
        "body_ids": body_ids,
        "cell_types": tp,
        "superclasses": sc,
        "sides": side,
        "instances": inst,
        "flywire_types": fw,
        "manc_types": mt,
        "synonyms": syns,
        "pos_um": pos_um,
        "hex1": hex1,
        "hex2": hex2,
        "pr_subtype": pr_subtype,
        "in_syn": in_syn_local,
        "out_syn": out_syn_local,
        "nt_code": nt_code,
        "nt_sign": nt_sign,
        "is_monoamine": is_mono,
        "mn_leg_id": mn_leg_id,
        "mn_pool_id": mn_pool_id,
        "mn_tier_id": mn_tier_id,
        "mn_size_s": mn_size_s,
        "sn_leg_id": sn_leg_id,
        "sn_chan_id": sn_chan_id,
        # 24-family FlyCellAtlas biophysics
        "family_id": bio["family_id"],
        "c_d": bio["c_d"], "c_s": bio["c_s"],
        "g_ld": bio["g_ld"], "g_ls": bio["g_ls"], "g_c": bio["g_c"],
        "e_l": bio["e_l"], "v_th": bio["v_th"], "v_rst": bio["v_rst"], "t_ref": bio["t_ref"],
        "gbar_a": bio["gbar_a"], "dg_bk": bio["dg_bk"], "dg_dsk": bio["dg_dsk"], "dg_kcnq": bio["dg_kcnq"],
        "is_spiking": bio["is_spiking"], "is_graded": bio["is_graded"],
        "grade_v_half": bio["grade_v_half"], "grade_k_slope": bio["grade_k_slope"],
        "grade_gain": bio["grade_gain"], "grade_r_rest": bio["grade_r_rest"],
        "g_tonic": g_tonic,
        "u_stp_0": u_stp_0, "tau_rec_stp": tau_rec_stp, "tau_fac_stp": tau_fac_stp,
        # Unified (3N, D*N) 3-NT x D-delay CSR
        "w_tri_indptr": W_tri.indptr.astype(np.int32),
        "w_tri_indices": W_tri.indices.astype(np.int32),
        "w_tri_data": W_tri.data.astype(np.float32),
        # Mushroom Body 5-zone plasticity connectivity
        "km_csr_pos": np.array(km_csr_pos, dtype=np.int32),
        "km_kc_i": np.array(km_kc_i, dtype=np.int32),
        "km_mbon_i": np.array(km_mbon_i, dtype=np.int32),
        "km_syn": np.array(km_syn, dtype=np.float32),
        "w_machrb_indptr": W_machrb.indptr.astype(np.int32),
        "w_machrb_indices": W_machrb.indices.astype(np.int32),
        "w_machrb_data": W_machrb.data.astype(np.float32),
        "w_dm_indptr": W_dm.indptr.astype(np.int32),
        "w_dm_indices": W_dm.indices.astype(np.int32),
        "w_dm_data": W_dm.data.astype(np.float32),
        "w_dk_indptr": W_dk.indptr.astype(np.int32),
        "w_dk_indices": W_dk.indices.astype(np.int32),
        "w_dk_data": W_dk.data.astype(np.float32),
        "w_dd_indptr": W_dd.indptr.astype(np.int32),
        "w_dd_indices": W_dd.indices.astype(np.int32),
        "w_dd_data": W_dd.data.astype(np.float32),
        # Electrical gap junctions
        "gap_d_indptr": G_gap_d.indptr.astype(np.int32),
        "gap_d_indices": G_gap_d.indices.astype(np.int32),
        "gap_d_data": G_gap_d.data.astype(np.float32),
        "gap_d_sum": ggap_d_sum,
        "gap_s_indptr": G_gap_s.indptr.astype(np.int32),
        "gap_s_indices": G_gap_s.indices.astype(np.int32),
        "gap_s_data": G_gap_s.data.astype(np.float32),
        "gap_s_sum": ggap_s_sum,
        "rect_u": rect_u_a, "rect_v": rect_v_a,
        "rect_gmin": rect_gmin_a, "rect_gmax": rect_gmax_a, "rect_is_d": rect_is_d_a,
        # Wireless GPCR pools
        "oa_vuma1_src": oa_vuma1_src, "oa_vuma1_tgt": oa_vuma1_tgt, "oa_vuma1_w": oa_vuma1_w,
        "oa_optic_src": oa_optic_src, "oa_optic_tgt": oa_optic_tgt, "oa_optic_w": oa_optic_w,
        "s5ht_al_src": s5ht_al_src, "s5ht_al_tgt": s5ht_al_tgt, "s5ht_al_w": s5ht_al_w,
        "s5ht_cx_src": s5ht_cx_src, "s5ht_cx_tgt": s5ht_cx_tgt, "s5ht_cx_w": s5ht_cx_w,
        "da_cx_src": da_cx_src, "da_cx_tgt": da_cx_tgt, "da_cx_w": da_cx_w,
        "da_ppl2_src": da_ppl2_src, "da_ppl2_tgt": da_ppl2_tgt, "da_ppl2_w": da_ppl2_w,
    }
    tables.update(atlas_arrays)

    fam_counts = {FAMILY_NAMES[fid]: int(np.sum(bio["family_id"] == fid)) for fid in range(len(FAMILY_NAMES))}
    atlas: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "preset": preset,
        "specimen": "Janelia MaleCNS v1.0 (male-cns:v1.0)",
        "num_neurons": int(n),
        "w_tri_shape": [3 * n, int(n_delay_bins) * n],
        "w_tri_nnz": int(W_tri.nnz),
        "km_plastic_edges": int(len(km_csr_pos)),
        "w_machrb_nnz": int(W_machrb.nnz),
        "w_dan_mbon_nnz": int(W_dm.nnz),
        "w_dan_kc_nnz": int(W_dk.nnz),
        "w_dan_dan_nnz": int(W_dd.nnz),
        "n_graded_neurons": int(np.sum(bio["is_graded"] > 0.5)),
        "n_spiking_neurons": int(np.sum(bio["is_spiking"] > 0.5)),
        "gap_junctions": {
            "ohmic_dendrite_nnz": int(G_gap_d.nnz),
            "ohmic_siz_nnz": int(G_gap_s.nnz),
            "rectifying_shakb_edges": int(len(rect_u_a)),
        },
        "organs": organs_meta,
        "flycellatlas_family_counts": fam_counts,
        "nt_repair_stats_full_cns": raw["nt_stats"],
        "build_seconds": round(time.perf_counter() - t0, 2),
    }

    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(cache_npz), **tables)
    with open(atlas_json, "w", encoding="utf-8") as f:
        json.dump(atlas, f, indent=2)
    return tables, atlas


def load_preset_tables(
    preset: PresetName = "fast_75k",
    *,
    data_dir: Path | str | None = None,
    min_syn: int = 5,
    n_delay_bins: int = 5,
    force_rebuild: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load (or compile & cache) fast `.npz` tables and atlas JSON for `preset`."""
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Expected one of {VALID_PRESETS}")

    d = resolve_data_dir(data_dir)
    cache_npz, atlas_json = preset_cache_paths(preset, d)

    if (not force_rebuild) and cache_npz.exists() and atlas_json.exists():
        npz = np.load(str(cache_npz), allow_pickle=False)
        tables = {k: npz[k] for k in npz.files}
        if (
            int(tables.get("schema_version", np.array([0]))[0]) == CACHE_SCHEMA_VERSION
            and int(tables.get("n_delay_bins", np.array([0]))[0]) == int(n_delay_bins)
            and int(tables.get("min_syn", np.array([0]))[0]) == int(min_syn)
        ):
            with open(atlas_json, "r", encoding="utf-8") as f:
                atlas = json.load(f)
            return tables, atlas

    raw = _load_raw_malecns(d)
    return _compile_single_preset(
        preset=preset,
        raw=raw,
        cache_npz=cache_npz,
        atlas_json=atlas_json,
        min_syn=min_syn,
        n_delay_bins=n_delay_bins,
    )


def build_all_presets(
    data_dir: Path | str | None = None,
    *,
    presets: tuple[PresetName, ...] = VALID_PRESETS,
    min_syn: int = 5,
    n_delay_bins: int = 5,
    force_rebuild: bool = False,
    quiet: bool = False,
) -> dict[str, dict[str, Any]]:
    """Compile and cache all requested presets from a single raw MaleCNS load."""
    d = resolve_data_dir(data_dir)
    to_build: list[PresetName] = []
    atlases: dict[str, dict[str, Any]] = {}

    for p in presets:
        npz_p, json_p = preset_cache_paths(p, d)
        if (not force_rebuild) and npz_p.exists() and json_p.exists():
            with open(json_p, "r", encoding="utf-8") as f:
                a = json.load(f)
            if int(a.get("schema_version", 0)) == CACHE_SCHEMA_VERSION:
                atlases[p] = a
                if not quiet:
                    print(f"[flynet.data] Cached preset '{p}': {a['num_neurons']:,} neurons, {a['w_tri_nnz']:,} CSR edges")
                continue
        to_build.append(p)

    if to_build:
        if not quiet:
            print(f"[flynet.data] Loading raw MaleCNS v1.0 feathers from {d} ...")
        raw = _load_raw_malecns(d)
        for p in to_build:
            npz_p, json_p = preset_cache_paths(p, d)
            _, a = _compile_single_preset(
                preset=p, raw=raw, cache_npz=npz_p, atlas_json=json_p,
                min_syn=min_syn, n_delay_bins=n_delay_bins,
            )
            atlases[p] = a
            if not quiet:
                print(
                    f"[flynet.data] Built preset '{p}' in {a['build_seconds']:.2f}s: "
                    f"{a['num_neurons']:,} neurons ({a['n_graded_neurons']:,} graded, {a['n_spiking_neurons']:,} spiking), "
                    f"{a['w_tri_nnz']:,} CSR edges, {a['km_plastic_edges']:,} KC->MBON edges"
                )
    return atlases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flynet-setup",
        description="Download Janelia MaleCNS v1.0 connectome tables and compile FlyNet presets.",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Target data directory (default: data/malecns_v1 or $FLYNET_DATA_DIR)")
    parser.add_argument("--download", action="store_true", help="Download official MaleCNS v1.0 feathers from Janelia public GCS")
    parser.add_argument("--build-presets", action="store_true", help="Compile all three presets (full_malecns, fast_75k, lite_6k)")
    parser.add_argument("--preset", type=str, choices=list(VALID_PRESETS), default=None, help="Compile a single named preset")
    parser.add_argument("--force", action="store_true", help="Force re-download or rebuild even if cached")
    args = parser.parse_args(argv)

    if not (args.download or args.build_presets or args.preset):
        parser.print_help()
        return 0

    if args.download:
        download_malecns_v1(args.data_dir, force=args.force)

    if args.build_presets:
        build_all_presets(args.data_dir, presets=VALID_PRESETS, force_rebuild=args.force)
    elif args.preset:
        build_all_presets(args.data_dir, presets=(args.preset,), force_rebuild=args.force)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
