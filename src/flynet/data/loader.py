"""MaleCNS v1.0 dataset discovery, public GCS downloader, and 3-preset compiler (v2.0).

Discovers local `data/malecns_v1/` (or `FLYNET_DATA_DIR`), optionally downloads
the official Janelia MaleCNS v1.0 feather tables from Google Cloud Storage, and
compiles fast binary `.npz` simulation tables + JSON organ atlases for all three
FlyNet presets:
  - `"full_malecns"` : All 164,587 traced neurons (incl. 4,109 R1-R8 + 89,384 EM optic lobe)
  - `"fast_75k"`     : 71,094 non-optic intact CNS neurons (all VPNs + central brain + VNC)
  - `"lite_6k"`      : ~6,900 real EM-extracted subcircuit preserving every sensory, RL, MB,
                       Fan-Shaped Body (FC2/hDeltaB/PFN), neuroendocrine, DN & 14-pool VNC port
"""
from __future__ import annotations

import argparse
import json
import math
import os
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
MALECNS_OPTIONAL_FILES: Final[dict[str, str]] = {
    "stats": "body-stats-male-cns-v1.0-minconf-0.5.feather",
}
MALECNS_URLS: Final[dict[str, str]] = {
    fname: f"{MALECNS_GCS_BASE}/{fname}"
    for fname in (*MALECNS_FILES.values(), *MALECNS_OPTIONAL_FILES.values())
}

CACHE_SCHEMA_VERSION: Final[int] = 3
VALID_PRESETS: Final[tuple[PresetName, ...]] = ("full_malecns", "fast_75k", "lite_6k")

LEG_NAMES_6: Final[tuple[str, ...]] = ("T1_L", "T2_L", "T1_R", "T2_R", "T3_L", "T3_R")
MN_POOL_NAMES: Final[tuple[str, ...]] = (
    "Tr_dep",        # 0: Sternotrochanter + Tr extensor (walking stance depressor)
    "Tr_lev",        # 1: Tr flexor + Acc. tr flexor (swing levator)
    "Ti_flex",       # 2: Ti flexor + Acc. ti flexor
    "Ti_ext",        # 3: Ti extensor (SETi slow + FETi fast)
    "Ta_dep",        # 4: Tarsus depressor (incl. T2/T3 MNml/MNhl serial homologs)
    "Ta_lev",        # 5: Tarsus levator (incl. T2/T3 MNml81/83, MNhl65 serial homologs)
    "LTM",           # 6: Long tendon muscle (ltm1-tibia + ltm2-femur retractor unguis)
    "ThC_prom",      # 7: Tergopleural / Pleural promotor (anterior coxa protraction)
    "ThC_rem",       # 8: Pleural remotor / abductor (posterior coxa retraction + abduction)
    "ThC_add",       # 9: Sternal adductor (medial coxa adduction)
    "ThC_rot_ant",   # 10: Sternal anterior rotator (coxa pronation)
    "ThC_rot_post",  # 11: Sternal posterior rotator (coxa supination)
    "Fe_red",        # 12: Femur reductor (CTr/TrFe oblique roll)
    "TTM_jump",      # 13: Giant-Fiber mesothoracic Tergotrochanteral takeoff jump muscle (TTMn/STTMm)
)
SENSORY_CHANNELS_10: Final[tuple[str, ...]] = (
    "claw_flex",   # 0: SNpp50 flexion-tuned FeCO Claw
    "claw_ext",    # 1: SNpp51 extension-tuned FeCO Claw
    "hook_flex",   # 2: SNpp41 flexion-velocity FeCO Hook
    "hook_ext",    # 3: SNpp39 extension-velocity FeCO Hook
    "club",        # 4: SNpp40/43/47/56-60 + SApp09/10/22/23 vibration Club
    "hp_cx",       # 5: SNpp45 coxal Hair Plate (incl. VProN/VMeN/VMtN)
    "hp_tr",       # 6: SNpp52 trochanteral Hair Plate
    "cs_load",     # 7: SNpp42/44/46/48/49/53/55/61/62 leg Campaniform Sensilla
    "tactile_ta",  # 8: SNta* tarsal/leg tactile bristles
    "bristle",     # 9: auxiliary leg proprioceptor / bristle baseline
)

# Verified MANC / BANC v888 serial homolog mapping for T2 (MNml*) & T3 (MNhl*) leg MNs
_MANC_SERIAL_LEG_MN_MAP: Final[dict[str, str]] = {
    "MNml76": "Ta_dep",
    "MNml77": "Ta_dep",
    "MNml78": "Ta_dep",
    "MNml79": "Ta_dep",
    "MNml80": "Ta_dep",
    "MNml81": "Ta_lev",
    "MNml82": "Ti_flex",
    "MNml83": "Ta_lev",
    "MNml29": "ThC_rem",
    "MNhl29": "ThC_rem",
    "MNhl59": "Ta_dep",
    "MNhl60": "LTM",
    "MNhl62": "ThC_add",
    "MNhl64": "Ta_dep",
    "MNhl65": "Ta_lev",
    "MNhl01": "Tr_dep",
    "MNhl02": "Tr_dep",
}

# Canonical Aso et al. (2014) MBON approach vs avoidance functional groups (MBON06 beta1>alpha is GAD1+ approach!)
MBON_APPROACH_TYPES: Final[frozenset[str]] = frozenset({
    "MBON06", "MBON11", "MBON12", "MBON13", "MBON14", "MBON15", "MBON15-like",
    "MBON18", "MBON19", "MBON20", "MBON23", "MBON31", "MBON32", "MBON35",
})
MBON_AVOID_TYPES: Final[frozenset[str]] = frozenset({
    "MBON01", "MBON02", "MBON03", "MBON04", "MBON05", "MBON07",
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
    """Discover the MaleCNS v1.0 dataset directory."""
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
        req = urllib.request.Request(url, headers={"User-Agent": "FlyNet/2.0"})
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
    """Classify all 14 anatomical leg MN pools including T2/T3 MANC serial codes & TTM_jump."""
    for tok in (type_str or "", manc_str or ""):
        t_clean = tok.strip()
        if t_clean in _MANC_SERIAL_LEG_MN_MAP:
            return _MANC_SERIAL_LEG_MN_MAP[t_clean]

    s = f"{type_str or ''} {manc_str or ''}".lower()
    if "ttmn" in s or "sttmm" in s or s.strip() == "ttm":
        return "TTM_jump"
    if "ltm" in s or "pretarsal" in s or "claw" in s or "long tendon" in s:
        return "LTM"
    if "ti extensor" in s or "tibia extensor" in s or "seti" in s or "feti" in s:
        return "Ti_ext"
    if "ti flexor" in s or "tibia flexor" in s or "ti depressor" in s or "acc. ti flexor" in s:
        return "Ti_flex"
    if "ta depressor" in s or "tarsal depressor" in s or "ta flexor" in s:
        return "Ta_dep"
    if "ta levator" in s or "tarsal levator" in s or "ta extensor" in s:
        return "Ta_lev"
    if "fe reductor" in s or "femur reductor" in s:
        return "Fe_red"
    if "promotor" in s:
        return "ThC_prom"
    if "remotor" in s or "abductor" in s:
        return "ThC_rem"
    if "adductor" in s:
        return "ThC_add"
    if "anterior rotator" in s:
        return "ThC_rot_ant"
    if "posterior rotator" in s or "rotator" in s:
        return "ThC_rot_post"
    if (
        "tr extensor" in s
        or "tr depressor" in s
        or "sternotrochanter" in s
        or "tergotrochanter" in s
        or "tergotr." in s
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
    if any(k in s for k in ("sternal", "pleural", "tergopleural", "coxa")):
        return "ThC_prom"
    return "Other"


def _mn_leg_label(subclass: str, neuromere: str, side: str, type_str: str) -> str:
    t = (type_str or "").lower()
    if "ttmn" in t or "sttmm" in t:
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


def _sn_leg_label(entry_nerve: str, side: str, neuromere: str = "", z_um: float = float("nan")) -> str:
    """Resolve leg neuromere + side across all dorsal/ventral leg nerves (incl. VProN/VMeN/VMtN)."""
    en = entry_nerve or ""
    if side not in ("L", "R"):
        return "Other"
    if any(k in en for k in ("ProLN", "VProN", "DProN", "ProAN", "ProCN")):
        return f"T1_{side}"
    if any(k in en for k in ("MesoLN", "VMeN", "MesoAN", "PDMN")):
        return f"T2_{side}"
    if any(k in en for k in ("MetaLN", "VMtN", "MetaAN", "DMetaN")):
        return f"T3_{side}"
    nm = (neuromere or "").upper()
    if "T1" in nm:
        return f"T1_{side}"
    if "T2" in nm:
        return f"T2_{side}"
    if "T3" in nm:
        return f"T3_{side}"
    if math.isfinite(z_um):
        if z_um < 690.0:
            return f"T1_{side}"
        if z_um < 880.0:
            return f"T2_{side}"
        return f"T3_{side}"
    return "Other"


def _resolve_sides(
    df: pd.DataFrame,
    pre_all_i: np.ndarray,
    post_all_i: np.ndarray,
    wt_all: np.ndarray,
    pos_um: np.ndarray,
) -> np.ndarray:
    """Normalize `somaSide`/`rootSide`, preserving `'M'` midline and resolving `'unknown'`/`'U'` (409 ORNs!)."""
    raw_s = df["somaSide"].fillna(df["rootSide"]).fillna("U").astype(str).str.strip().values
    side = np.full(len(df), "U", dtype="U4")
    for i, s in enumerate(raw_s):
        su = s.upper()
        if su in ("L", "LEFT"):
            side[i] = "L"
        elif su in ("R", "RIGHT"):
            side[i] = "R"
        elif su in ("M", "MIDLINE", "C"):
            side[i] = "M"
        else:
            side[i] = "U"

    unk = np.where(side == "U")[0]
    if len(unk) > 0:
        n = len(df)
        is_l = (side == "L").astype(np.float32)
        is_r = (side == "R").astype(np.float32)
        W_sym = sparse.csr_matrix((wt_all, (pre_all_i, post_all_i)), shape=(n, n)) + sparse.csr_matrix(
            (wt_all, (post_all_i, pre_all_i)), shape=(n, n)
        )
        w_l = (W_sym @ is_l)[unk]
        w_r = (W_sym @ is_r)[unk]
        # Calibrate X-coordinate midline polarity from known L/R populations
        med_l = float(np.nanmedian(pos_um[side == "L", 0])) if np.any(side == "L") else 200.0
        med_r = float(np.nanmedian(pos_um[side == "R", 0])) if np.any(side == "R") else 300.0
        mid_x = 0.5 * (med_l + med_r)
        l_is_smaller_x = med_l < med_r

        for k, idx in enumerate(unk):
            if w_l[k] > w_r[k] * 1.05:
                side[idx] = "L"
            elif w_r[k] > w_l[k] * 1.05:
                side[idx] = "R"
            elif math.isfinite(float(pos_um[idx, 0])):
                is_small = float(pos_um[idx, 0]) < mid_x
                side[idx] = ("L" if is_small else "R") if l_is_smaller_x else ("R" if is_small else "L")
    return side


def _repair_neurotransmitters(df: pd.DataFrame) -> dict[str, Any]:
    """Apply biological neurotransmitter, hemilineage imputation & target-segregated co-transmission repair.

    nt_code:
      0 = none / pure volume-only monoamine / peripheral VNC MN
      1 = ACh (nAChR, +1)
      2 = GABA (Rdl, -1; target-split Grd/Lcch3 +1 on L1/L2)
      3 = Glutamate (target-split excitatory DKaiR1D/Clumsy/GluRIA/B/Nmdar +1 vs GluCla -1)
      4 = Histamine (fast Ort / HisCl1, -1)
      5 = Dual R8 (Xiao et al. 2023 Nature: 100% Ort/HisCl1 -1 on visual targets; 100% nAChR +1 on aMe/clock)
      7 = Dual HBeyelet (Schlichting et al. 2016: 100% nAChR +1 on s-LNv/LNd/aMe; 100% HisCl1 -1 on l-LNv)
      8 = Co-transmitting Monoamine + ACh (0.35x fast nAChR + monoamine GPCR; Takemura 2017; Croset 2018)
      9 = Co-transmitting Monoamine + Glu (0.35x fast Glu + monoamine GPCR; Croset 2018)
    """
    n = len(df)
    sc = df["superclass"].fillna("").values
    sub = df["subclass"].fillna("").values
    tp = df["type"].fillna("").values
    fw = df["flywireType"].fillna("").values
    cls = df["class"].fillna("").values
    sub = df["subclass"].fillna("").values
    ito_hl = df["itoleeHl"].fillna("").values if "itoleeHl" in df.columns else np.full(n, "")
    tru_hl = df["trumanHl"].fillna("").values if "trumanHl" in df.columns else np.full(n, "")
    gt = df["ground_truth"].fillna("").str.lower().values
    cnt = df["consensus_nt"].fillna("").str.lower().values
    pnt = df["predicted_nt"].fillna("").str.lower().values
    ct_pnt = (
        df["celltype_predicted_nt"].fillna("").str.lower().values
        if "celltype_predicted_nt" in df.columns
        else np.full(n, "")
    )

    raw_nt = np.where(
        gt != "",
        gt,
        np.where(
            (cnt != "") & (cnt != "unclear"),
            cnt,
            np.where((pnt != "") & (pnt != "unclear"), pnt, ct_pnt),
        ),
    )

    nt_code = np.zeros(n, dtype=np.int8)
    nt_code[raw_nt == "acetylcholine"] = 1
    nt_code[raw_nt == "gaba"] = 2
    nt_code[raw_nt == "glutamate"] = 3
    nt_code[raw_nt == "histamine"] = 4

    # Eckstein et al. (2024 Cell): Within-cell-type fast-NT consensus across L/R homologs (>98% accuracy)
    n_ct_imputed = 0
    for ut in np.unique(tp):
        if not ut or ut in ("TBD", "unclear"):
            continue
        m_ut = tp == ut
        known_ut = nt_code[m_ut & np.isin(nt_code, [1, 2, 3])]
        if len(known_ut) >= 2:
            vals_u, counts_u = np.unique(known_ut, return_counts=True)
            best_u = int(np.argmax(counts_u))
            if counts_u[best_u] / float(len(known_ut)) >= 0.65:
                miss_u = m_ut & ((nt_code == 0) | (nt_code != int(vals_u[best_u]))) & np.isin(gt, [""])
                # Only overwrite split homolog predictions when consensus >= 0.75, always fill missing (nt_code == 0)
                if counts_u[best_u] / float(len(known_ut)) < 0.75:
                    miss_u = miss_u & (nt_code == 0)
                n_ct_imputed += int(np.sum(miss_u & (nt_code == 0)))
                nt_code[miss_u] = int(vals_u[best_u])

    # Eckstein et al. (2024 Cell): Hemilineage fast-NT conservation for remaining unclear/NaN bodies
    hl_key = np.where(ito_hl != "", ito_hl, tru_hl)
    n_hl_imputed = 0
    for hl in np.unique(hl_key):
        if not hl or hl == "TBD":
            continue
        m_hl = hl_key == hl
        known = nt_code[m_hl & np.isin(nt_code, [1, 2, 3])]
        if len(known) >= 6:
            vals, counts = np.unique(known, return_counts=True)
            best_idx = int(np.argmax(counts))
            if counts[best_idx] / float(len(known)) >= 0.65:
                miss = m_hl & (nt_code == 0) & np.isin(raw_nt, ["", "unclear"])
                n_hl_imputed += int(np.sum(miss))
                nt_code[miss] = int(vals[best_idx])

    # Track monoaminergic populations (bitmask: 1=DA, 2=OA, 4=5-HT, 8=Tyramine)
    is_mono = np.zeros(n, dtype=np.uint8)
    is_dpm = tp == "DPM"
    is_apl = tp == "APL"
    is_dan = np.array([t.startswith(("PAM", "PPL1", "PPL2", "PPM12")) for t in tp], dtype=bool)
    is_fb_dan = np.isin(tp, ["FB4L", "FB4M", "FB1C", "FB2A", "PPM1201", "PPM1202", "PPM1203"])
    is_exr2_da = np.array(
        [t.startswith(("ExR2", "PPM1205", "SMP181")) or f.startswith(("ExR2", "PPM1205", "SMP181")) for t, f in zip(tp, fw)],
        dtype=bool,
    )
    is_oa_named = np.array(
        [t.startswith(("OA-", "EN00B", "mesVUM")) or f.startswith("OA-") for t, f in zip(tp, fw)],
        dtype=bool,
    )
    is_5ht_named = (
        np.array([t.startswith(("CSD", "ExR3", "5-HT")) or f.startswith(("CSD", "ExR3", "5-HT")) for t, f in zip(tp, fw)], dtype=bool)
        | is_dpm
    )
    is_tyr_named = (raw_nt == "tyramine") | np.array([t.startswith(("Tyr", "TYR", "Tdc2")) for t in tp], dtype=bool)

    # Protect CX columnar/ring cholinergic neurons mispredicted as monoaminergic (Hulse et al. 2021)
    is_cx_chat = np.array([t.startswith(("PFR_a", "PFR_b", "PFGs", "EL")) for t in tp], dtype=bool)

    # Lee et al. (2011) & Haynes et al. (2015): DPM releases 5-HT + GABA + Amnesiac (NOT dopamine!)
    # Wu et al. (2013): Adult APL co-releases GABA + octopamine!
    is_mono[((raw_nt == "dopamine") | is_dan | is_fb_dan | is_exr2_da) & (~is_cx_chat) & (~is_dpm)] |= 1
    is_mono[((raw_nt == "octopamine") | is_oa_named | is_apl) & (~is_cx_chat)] |= 2
    is_mono[((raw_nt == "serotonin") | is_5ht_named) & (~is_cx_chat)] |= 4
    is_mono[is_tyr_named & (~is_cx_chat)] |= 8

    nt_code[is_cx_chat] = 1

    # Grounded fast co-transmission on dual-transmitting monoaminergic neurons:
    #   - Sherer et al. (2020 PLOS Genet): Tdc2+ OA/EN00B neurons co-express dVGlut (OA + Glu, nt_code=9)
    #   - Croset et al. (2018 eLife) & Lacin et al. (2019 eLife): PAM01/02/04/06/08/10/11/15 co-transmit VGlut (DA + Glu, nt_code=9)
    #   - PAM12 (PAM-gamma3) & PPL103 (PPL1-gamma2alpha'1) co-transmit Gad1 GABA (DA + GABA, nt_code=10)
    #   - PAM05 (PAM-beta'2p) & CSD co-transmit ChAT ACh (Mono + ACh, nt_code=8)
    #   - Aso et al. (2019 eLife): PPL101 (PPL1-gamma1pedc) & PPL105 co-transmit slow Nitric Oxide (Nos+, nt_code=0 fast)
    is_mi15 = tp == "Mi15"
    mono_mask = (is_mono != 0) & (~is_mi15) & (~is_dpm) & (~is_apl)
    is_oa_all = ((is_mono & 2) != 0) & (~is_apl)
    is_pam_vglut = np.array(
        [t.startswith(("PAM01", "PAM02", "PAM04", "PAM06", "PAM08", "PAM10", "PAM11", "PAM15")) for t in tp],
        dtype=bool,
    )
    is_dan_gaba = np.array([t.startswith(("PAM12", "PPL103")) for t in tp], dtype=bool)
    is_mono_chat = np.array([t.startswith(("PAM05", "CSD")) for t in tp], dtype=bool)
    is_ppl1_nos_only = np.array([t.startswith(("PPL101", "PPL105")) for t in tp], dtype=bool)

    co_gaba = mono_mask & (~is_ppl1_nos_only) & (is_dan_gaba | ((pnt == "gaba") & (~is_pam_vglut) & (~is_mono_chat) & (~is_oa_all)))
    co_glu = mono_mask & (~is_ppl1_nos_only) & (~co_gaba) & (is_oa_all | is_pam_vglut | ((pnt == "glutamate") & (~is_mono_chat)))
    co_ach = mono_mask & (~is_ppl1_nos_only) & (~co_gaba) & (~co_glu) & (is_mono_chat | (pnt == "acetylcholine"))
    pure_mono = mono_mask & (~co_ach) & (~co_glu) & (~co_gaba)
    n_mono_zeroed = int(np.sum(pure_mono & (nt_code != 0)))
    nt_code[pure_mono] = 0
    nt_code[co_ach] = 8
    nt_code[co_glu] = 9
    nt_code[co_gaba] = 10
    nt_code[is_mi15] = 1
    nt_code[is_dpm] = 2  # DPM releases graded GABA + 5-HT/amnesiac
    nt_code[is_apl] = 2  # APL releases graded GABA + octopamine

    # T1 optic cells: histamine-uptake glial-like -> 0 fast-NT
    is_t1 = tp == "T1"
    n_t1_zeroed = int(np.sum(is_t1 & (nt_code != 0)))
    nt_code[is_t1] = 0

    # Photoreceptors & HBeyelet (target-segregated co-transmission!)
    is_r16 = np.array([t.startswith(("R1-R6", "R1-6")) for t in tp], dtype=bool)
    is_r7 = np.array([t.startswith("R7") and not t.startswith("R7R8") for t in tp], dtype=bool)
    is_r8 = np.array([t.startswith("R8") for t in tp], dtype=bool)
    is_r78_unc = tp == "R7R8_unclear"
    is_hb = tp == "HBeyelet"
    is_dra = np.array([t in ("R7d", "R8d") or "DRA" in str(sb) for t, sb in zip(tp, sub)], dtype=bool)

    photo_his = is_r16 | is_r7 | is_r78_unc | is_dra
    n_his_repaired = int(np.sum(photo_his & (nt_code != 4)))
    nt_code[photo_his] = 4

    r8_dual = is_r8 & (~is_dra)
    nt_code[r8_dual] = 5
    nt_code[is_hb] = 7

    # ChAT+ (+1 nAChR) on primary non-photoreceptor sensory afferents + DNp01 Giant Fibers
    is_any_photo = photo_his | r8_dual | is_hb
    is_primary_sens = np.isin(sc, ["cb_sensory", "vnc_sensory", "sensory_ascending", "ENS"]) & (~is_any_photo)
    is_jo = np.array([t.startswith("JO") or f.startswith("JO") for t, f in zip(tp, fw)], dtype=bool)
    is_orn = np.array([t.startswith("ORN") or "olfact" in str(c).lower() for t, c in zip(tp, cls)], dtype=bool)
    is_gf = tp == "DNp01"
    chat_force = is_primary_sens | is_jo | is_orn | is_gf
    n_chat_repaired = int(np.sum(chat_force & (nt_code != 1)))
    nt_code[chat_force] = 1

    # Pure glutamatergic L1, Lai, Mi9 (Groschner et al. 2022 Nature: Mi9 is pure GluCla!) & Dm8/Dm9 (target-decoded Glu!)
    is_glu_optic = np.isin(tp, ["Lai", "L1", "Mi9", "Dm9"]) | np.array([t.startswith("Dm8") for t in tp])
    n_glu_repaired = int(np.sum(is_glu_optic & (nt_code != 3)))
    nt_code[is_glu_optic] = 3

    # All Kenyon Cells strictly cholinergic (+1)
    is_kc = np.array([t.startswith("KC") for t in tp], dtype=bool)
    nt_code[is_kc] = 1

    # Peripheral VNC motor neurons act via peripheral NMJ (keep cb_motor true NT!)
    is_vnc_mn = sc == "vnc_motor"
    n_mn_zeroed = int(np.sum(is_vnc_mn & (nt_code != 0)))
    nt_code[is_vnc_mn] = 0

    nt_sign = np.zeros(n, dtype=np.float32)
    nt_sign[np.isin(nt_code, [1, 7, 8])] = 1.0
    nt_sign[np.isin(nt_code, [2, 3, 4, 10])] = -1.0
    nt_sign[np.isin(nt_code, [5, 9])] = 0.0

    is_glu_pre = np.isin(nt_code, [3, 9]).astype(np.uint8)

    stats = {
        "n_ach": int(np.sum(nt_code == 1)),
        "n_gaba": int(np.sum(nt_code == 2)),
        "n_glu": int(np.sum(nt_code == 3)),
        "n_hiscl": int(np.sum(nt_code == 4)),
        "n_r8_segregated": int(np.sum(nt_code == 5)),
        "n_hbeyelet_segregated": int(np.sum(nt_code == 7)),
        "n_mono_cotrans_ach": int(np.sum(nt_code == 8)),
        "n_mono_cotrans_glu": int(np.sum(nt_code == 9)),
        "n_mono_cotrans_gaba": int(np.sum(nt_code == 10)),
        "n_zero_fast_nt": int(np.sum(nt_code == 0)),
        "n_celltype_consensus_imputed": n_ct_imputed,
        "n_hemilineage_imputed": n_hl_imputed,
        "n_chat_sensory_repaired": n_chat_repaired,
        "n_his_photo_repaired": n_his_repaired,
        "n_glu_optic_repaired": n_glu_repaired,
        "n_t1_zeroed": n_t1_zeroed,
        "n_monoamine_zeroed": n_mono_zeroed,
        "n_vnc_mn_central_zeroed": n_mn_zeroed,
    }
    return {
        "nt_code": nt_code,
        "nt_sign": nt_sign,
        "is_monoamine": is_mono,
        "is_glu_pre": is_glu_pre,
        "stats": stats,
    }


def _compute_retinotopy_coordinates(
    df: pd.DataFrame,
    pre_all_i: np.ndarray,
    post_all_i: np.ndarray,
    wt_all: np.ndarray,
    pos_um: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract & propagate `(hex1, hex2, pr_subtype)` preserving R7p/R7y, R8p/R8y, R7d/R8d, HBeyelet."""
    n = len(df)
    sc = df["superclass"].fillna("").values
    sub = df["subclass"].fillna("").values
    tp = df["type"].fillna("").values
    side = df["side"].values

    hex1 = df["assignedOlHex1"].to_numpy(dtype=np.float32, na_value=np.nan)
    hex2 = df["assignedOlHex2"].to_numpy(dtype=np.float32, na_value=np.nan)
    has_hex = np.isfinite(hex1) & np.isfinite(hex2)

    same_side = side[pre_all_i] == side[post_all_i]
    u_s = pre_all_i[same_side]
    v_s = post_all_i[same_side]
    w_s = wt_all[same_side]
    W_sym = sparse.csr_matrix((w_s, (u_s, v_s)), shape=(n, n)) + sparse.csr_matrix(
        (w_s, (v_s, u_s)), shape=(n, n)
    )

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

    target_mask = np.isin(sc, ["ol_sensory", "visual_projection"])
    for sd in ("L", "R", "M", "U"):
        ref_m = has_hex & (side == sd)
        miss_m = target_mask & (~has_hex) & (side == sd)
        if not np.any(miss_m):
            continue
        if np.sum(ref_m) >= 10:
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

    # Preserve granular pale/yellow/DRA photoreceptor subtypes (Wernet 2006; Hardcastle 2021)
    pr_subtype = np.full(n, "", dtype="U16")
    for i in range(n):
        t = str(tp[i])
        if sc[i] == "ol_sensory":
            if t == "R7d":
                pr_subtype[i] = "R7d"
            elif t == "R8d":
                pr_subtype[i] = "R8d"
            elif t.startswith("R7p"):
                pr_subtype[i] = "R7p"
            elif t.startswith("R7y"):
                pr_subtype[i] = "R7y"
            elif t.startswith("R8p"):
                pr_subtype[i] = "R8p"
            elif t.startswith("R8y"):
                pr_subtype[i] = "R8y"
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
    pos_um: np.ndarray,
    pre_all_i: np.ndarray,
    post_all_i: np.ndarray,
    wt_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classify all 14-pool 6-leg MNs (incl. Cx, Fe_red, MNml/MNhl, TTM_jump) & 10-ch leg SNs (incl. VProN, SApp, T1 ProLN)."""
    n = len(df)
    sc = df["superclass"].fillna("").values
    sub = df["subclass"].fillna("").values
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
    leg_to_code = {lg: i for i, lg in enumerate(LEG_NAMES_6)}

    leg_mn_mask = (sc == "vnc_motor") & (np.isin(sub, ["fl", "ml", "hl"]) | np.isin(tp, ["TTMn", "STTMm"]))
    pool_buckets: dict[tuple[int, int], list[int]] = {}
    for idx in np.where(leg_mn_mask)[0]:
        lg = _mn_leg_label(sub[idx], nm[idx], side[idx], tp[idx])
        if lg not in leg_to_code:
            continue
        pl = _classify_leg_mn_pool(tp[idx], mt[idx])
        if pl not in pool_to_code:
            continue
        li = leg_to_code[lg]
        pi = pool_to_code[pl]
        mn_leg_id[idx] = li
        mn_pool_id[idx] = pi
        pool_buckets.setdefault((li, pi), []).append(int(idx))

    ti_ext_code = pool_to_code["Ti_ext"]
    ttm_code = pool_to_code["TTM_jump"]
    for (li, pi), idxs in pool_buckets.items():
        idxs_arr = np.array(idxs, dtype=np.int32)
        u_vals = np.maximum(in_syn_all[idxs_arr].astype(np.float64), 1.0)
        order = np.argsort(u_vals)
        idxs_sorted = idxs_arr[order]
        u_sorted = u_vals[order]
        m_cnt = len(idxs_sorted)
        if pi == ttm_code:
            for idx in idxs_sorted:
                mn_size_s[idx] = 1.0
                mn_tier_id[idx] = 2
        elif pi == ti_ext_code:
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
    rec_str = df["receptorType"].fillna("").values
    is_gust_leg = np.array([str(t).startswith(("LgLG", "LgAG", "WG")) for t in tp]) | np.isin(
        rec_str, ["putative_ppk23", "putative_ppk25"]
    )

    # Connectivity-based resistance-reflex scorer for untyped T1 ProLN FeCO fragments (Marin et al. 2024)
    ti_ext_vec = (mn_pool_id == ti_ext_code).astype(np.float32)
    ti_flx_vec = (mn_pool_id == pool_to_code["Ti_flex"]).astype(np.float32)
    in19_vec = np.array([str(t).startswith(("IN19A", "IN09A")) or str(m).startswith(("IN19A", "IN09A")) for t, m in zip(tp, mt)], dtype=np.float32)
    W_all = sparse.csr_matrix((wt_all, (pre_all_i, post_all_i)), shape=(n, n))
    # Direct + 2-hop premotor preference onto Ti_ext (claw_flex resistance reflex) vs Ti_flex (claw_ext)
    W_pre_ext = ti_ext_vec + 0.08 * (W_all @ ti_ext_vec)
    W_pre_flx = ti_flx_vec + 0.08 * (W_all @ ti_flx_vec)
    score_claw_flex = W_all @ W_pre_ext
    score_claw_ext = W_all @ W_pre_flx
    score_hook = W_all @ in19_vec

    cs_prefixes = ("SNpp53", "SNpp42", "SNpp44", "SNpp46", "SNpp48", "SNpp49", "SNpp55", "SNpp61", "SNpp62")
    club_prefixes = ("SNpp40", "SNpp43", "SNpp47", "SNpp56", "SNpp57", "SNpp58", "SNpp59", "SNpp60", "SApp09", "SApp10", "SApp22", "SApp23")

    for idx in np.where(vsn_mask & (~is_gust_leg))[0]:
        t = str(tp[idx])
        m = str(mt[idx])
        sb = str(sub[idx] or "").lower()
        is_sapp_club = t.startswith(club_prefixes) or m.startswith(club_prefixes) or ("SApp" in t and ("09" in t or "10" in t or "22" in t or "23" in t))
        lg = _sn_leg_label(en[idx], side[idx], nm[idx], float(pos_um[idx, 2]) if is_sapp_club else float("nan"))
        if lg not in leg_to_code:
            continue
        ch = -1
        if t.startswith("SNpp50") or m.startswith("SNpp50"):
            ch = 0
        elif t.startswith("SNpp51") or m.startswith("SNpp51"):
            ch = 1
        elif t.startswith("SNpp41") or m.startswith("SNpp41"):
            ch = 2
        elif t.startswith("SNpp39") or m.startswith("SNpp39"):
            ch = 3
        elif is_sapp_club:
            ch = 4
        elif t.startswith("SNpp45") or m.startswith("SNpp45"):
            ch = 5
        elif t.startswith("SNpp52") or m.startswith("SNpp52"):
            ch = 6
        elif t.startswith(cs_prefixes) or m.startswith(cs_prefixes) or "campaniform" in sb:
            ch = 7
        elif t.startswith("SNta") or m.startswith("SNta") or "mechanosensory bristle" in sb:
            ch = 8
        elif "chordotonal" in sb or ("ProLN" in str(en[idx]) and not t.startswith("SNta")):
            sf = float(score_claw_flex[idx])
            se = float(score_claw_ext[idx])
            sh = float(score_hook[idx])
            if sf > max(se * 1.15, 2.0):
                ch = 0  # Recovers missing T1_R claw_flex!
            elif se > max(sf * 1.15, 2.0):
                ch = 1
            elif sh > 4.0:
                ch = 2
            else:
                ch = 4
        elif "leg" in sb or "hair plate" in sb:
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
    sub = df["subclass"].fillna("").values
    tp = df["type"].fillna("").values
    fw = df["flywireType"].fillna("").values
    mt = df["mancType"].fillna("").values
    side = df["side"].values
    rec_col = df["receptorType"].fillna("").values

    if preset == "full_malecns":
        return np.arange(n, dtype=np.int32)

    if preset == "fast_75k":
        keep = ~np.isin(sc, ["ol_intrinsic", "ol_sensory"])
        return np.where(keep)[0].astype(np.int32)

    if preset != "lite_6k":
        raise ValueError(f"Unknown preset: {preset!r}. Expected one of {VALID_PRESETS}")

    # --- `lite_6k` v2.0: Functionally complete EM subcircuit (~6,950 neurons) ---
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
            rem = limit - int(keep[idxs].sum())
            if rem > 0:
                unsel = idxs[~keep[idxs]]
                if len(unsel) > 0:
                    keep[unsel[np.argsort(-sc_v[unsel])[:rem]]] = True
        else:
            keep[idxs[np.argsort(-sc_v[idxs])[:limit]]] = True

    m5 = wt_all >= 5
    W5_fwd = sparse.csr_matrix((wt_all[m5], (post_all_i[m5], pre_all_i[m5])), shape=(n, n))
    W5_bwd = sparse.csr_matrix((wt_all[m5], (pre_all_i[m5], post_all_i[m5])), shape=(n, n))

    # 1. Retinotopic Visual Projection Neurons + LPTCs + PS/OLVC Efference-Copy Relays
    is_vpn = (sc == "visual_projection") & (~np.array([t.startswith("OCG") for t in tp]))
    is_lptc = np.array([t.startswith(("VS", "HS", "H1", "H2", "LPT")) for t in tp], dtype=bool)
    keep[is_lptc] = True
    for key_vpn, cap in (("LC4", 110), ("LPLC2", 80), ("LPLC1", 40), ("LC11", 40), ("LC10", 80), ("MeTu", 80)):
        _add_top(is_vpn & np.array([t.startswith(key_vpn) for t in tp]), cap)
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
                keep[c_sub[np.argsort(-tot_syn[c_sub])[:2]]] = True
    _add_top(np.isin(tp, ["PS324", "PS072", "PS078", "PS331", "OLVC3", "OLVC7"]), 24)

    # 2. Dorsal Ocelli (all OCG + DNp28 + DNp20/22)
    keep[np.array([t.startswith("OCG") for t in tp])] = True
    keep[np.isin(tp, ["DNp28", "DNp20", "DNp22"]) | np.isin(fw, ["DNp28", "DNp20", "DNp22"])] = True

    # 3. Audition, Gravity, Grooming & Courtship (JO-A..F, aPN1, pC1, pCd, pIP10, vPR6)
    is_jo_ab = np.array([t.startswith(("JO-A", "JO-B")) or f.startswith(("JO-A", "JO-B")) for t, f in zip(tp, fw)])
    keep[is_jo_ab] = True
    for jo_p, cap in (("JO-C", 36), ("JO-D", 8), ("JO-E", 48), ("JO-F", 24)):
        _add_top(np.array([t.startswith(jo_p) or f.startswith(jo_p) for t, f in zip(tp, fw)]), cap)
    t_comb = df["type"].fillna("") + "|" + df["flywireType"].fillna("") + "|" + df["synonyms"].fillna("")
    keep[t_comb.str.contains("CB1078|CB1542|aPN1|SAD051|SAD052|SAD057|AMMC-A1|pIP10|vPR6|aSP22", case=False).values] = True
    keep[t_comb.str.contains(r"(?:^|\|)pC1", case=False, regex=True).values] = True
    _add_top(t_comb.str.contains("pCd|SCL002m|SMP726m|SMP721m", case=False).values, 28)

    # 4. Olfaction: representative ORNs across ALL 53 glomeruli + top ALPNs & ALLNs
    is_orn = np.array([t.startswith("ORN") for t in tp])
    for glom_t in np.unique(tp[is_orn]):
        _add_top(tp == glom_t, 6)
    orn_vec = (keep & is_orn).astype(np.float32)
    alpn_mask = (sc == "cb_intrinsic") & (df["class"].fillna("").str.contains("ALPN|olfact", case=False).values)
    _add_top(alpn_mask, 340, score=(W5_fwd @ orn_vec))
    alln_mask = (sc == "cb_intrinsic") & (df["class"].fillna("").str.contains("ALLN", case=False).values | np.array([t.startswith(("lLN", "vLN")) for t in tp]))
    _add_top(alln_mask, 60, score=(W5_fwd @ orn_vec))

    # 5. Thermo/Hygro (ALL 7 VP1d/VP1l/VP1m/VP2/VP3a/b/VP4/VP5 subtypes)
    keep[np.array([t.startswith(("TRN_VP", "HRN_VP")) for t in tp])] = True

    # 6. 5-Organ Somatotopic Gustation, Pheromones, Cibarial Pump & Neuroendocrine Hubs
    is_grn_sweet = np.array([t.startswith("LB1") for t in tp])
    is_grn_water = np.array([t.startswith("LB3") for t in tp])
    is_grn_bitter = np.array([t.startswith("LB2") for t in tp])
    is_grn_yeast_salt = np.array([t.startswith(("LB4", "claw_tpGRN", "dorsal_tpGRN")) for t in tp])
    is_phg = np.array([t.startswith(("PhG", "aPhM")) for t in tp])
    is_lgag = np.array([t.startswith("LgAG") for t in tp])
    is_lglg = np.array([t.startswith("LgLG") and r not in ("putative_ppk23", "putative_ppk25") for t, r in zip(tp, rec_col)])
    is_pher = np.isin(rec_col, ["putative_ppk23", "putative_ppk25"])
    is_ens = (sc == "ENS") | np.array([t.startswith("ENS") for t in tp])

    keep[is_grn_sweet | is_grn_water | is_grn_bitter | is_ens] = True
    keep[np.array([t.startswith(("BM_Taste", "TPMN", "GNG656")) for t in tp])] = True
    _add_top(np.array([t.startswith("WG") for t in tp]), 24)
    _add_top(is_grn_yeast_salt, 36)
    _add_top(is_phg, 28)
    _add_top(is_lgag, 32)
    _add_top(is_lglg, 36)
    _add_top(is_pher, 40)

    # All core neuroendocrine, clock, osmosensory & protein-hunger hubs (+~145 authentic cells!)
    keep[np.isin(sc, ["cb_endocrine", "vnc_endocrine"])] = True
    keep[np.isin(tp, ["ISN", "PPM1201", "PPM1202", "PPM1203", "DSKMP3", "DSKMP1", "MN9", "MN11D", "MN11V", "MN12D", "MN12V", "s-LNv", "l-LNv"])] = True
    keep[np.array([t.startswith(("DN1p", "DN1a", "LNd")) for t in tp])] = True

    # 7. Mushroom Body + Recurrent MBON -> FBN -> DAN Prediction-Error Convergence Loops
    is_kc = np.array([t.startswith("KC") for t in tp])
    is_mbon = np.array([t.startswith("MBON") for t in tp])
    is_dan = np.array([t.startswith(("PAM", "PPL1", "PPL2")) for t in tp])
    keep[is_mbon | is_dan | (tp == "APL") | (tp == "DPM")] = True

    mbon_vec = is_mbon.astype(np.float32)
    dan_vec = is_dan.astype(np.float32)
    kc_score = (W5_bwd @ mbon_vec) + 0.25 * (W5_fwd @ (keep & alpn_mask).astype(np.float32))
    for q_mask, q_cap in (
        (tp == "KCg-m", 270),
        (tp == "KCg-d", 60),
        (np.array([t.startswith(("KCa'b'", "KCapbp")) for t in tp]), 210),
        (np.array([t.startswith("KCab") and t != "KCab-p" for t in tp]), 270),
        (tp == "KCab-p", 60),
    ):
        _add_top(q_mask, q_cap, score=kc_score)

    # 2-hop MBON -> FBN (SMP/CRE) -> DAN Rescorla-Wagner RPE interneurons (Eschbach et al. 2020)
    fbn_score = (W5_fwd @ mbon_vec) * (W5_bwd @ dan_vec)
    _add_top((sc == "cb_intrinsic") & (~keep) & (fbn_score > 0), 140, score=fbn_score)

    grn_all_vec = (keep & (is_grn_sweet | is_grn_water | is_grn_bitter | is_grn_yeast_salt | is_phg | is_lgag)).astype(np.float32)
    dan_mn_vec = (is_dan | np.isin(tp, ["MN9", "MN11D", "MN11V", "MN12D"])).astype(np.float32)
    sez_in_score = (W5_fwd @ grn_all_vec) * (W5_bwd @ dan_mn_vec)
    _add_top((sc == "cb_intrinsic") & (~keep) & (sez_in_score > 0), 140, score=sez_in_score)
    _add_top((sc == "cb_intrinsic") & (~keep) & ((W5_fwd @ grn_all_vec) > 0), 60, score=(W5_fwd @ grn_all_vec))

    # 8. Complete Central Complex: EB Compass + Fan-Shaped Body Goal/Vector Memory (FC2, hDeltaB, PFNd/v, FB_DAN, FB_tang)
    keep[np.array([t.startswith(("EPG", "Delta7", "PEN", "PFL1", "PFL2", "PFL3", "FC2", "hDeltaB", "PFNd", "PFNv", "PFNa")) for t in tp])] = True
    keep[np.isin(tp, ["FB4L", "FB4M", "FB1C", "FB2A"])] = True
    _add_top(np.array([t.startswith(("hDelta", "vDelta")) and not t.startswith("hDeltaB") for t in tp]), 48)
    _add_top(np.array([t.startswith(("PFNp", "PFNm")) for t in tp]), 40)
    _add_top(np.array([t.startswith("FB") and len(t) >= 3 and t[2].isdigit() for t in tp]), 64)
    _add_top(np.array([t.startswith("TuBu") for t in tp]), 48)
    _add_top(np.array([len(t) >= 3 and t[:2] == "ER" and t[2].isdigit() for t in tp]), 64)
    lal_mask = (sc == "cb_intrinsic") & np.array([t.startswith("LAL") for t in tp])
    _add_top(lal_mask, 110)

    # 9. Functional Descending Neurons + Head MNs
    key_dn_types = (
        "DNp01", "DNp09", "DNa01", "DNa02", "DNa03", "DNb01", "DNb02", "MDN",
        "DNp36", "DNg97", "DNg62", "DNge078", "DNg11", "DNg13", "DNg14", "DNg93",
        "pIP10", "DNp02", "DNp03", "DNp06", "DNp07", "DNp10", "DNp42", "DNp43",
        "DNge048", "DNge061", "DNge073", "DNge148", "DNpe016", "BDN2", "oDN1", "aDN1", "aDN2",
    )
    is_dn = sc == "descending_neuron"
    keep[is_dn & (np.isin(tp, key_dn_types) | np.isin(fw, key_dn_types))] = True
    keep[is_dn & np.array([t.startswith("DNg02") for t in tp])] = True
    _add_top(is_dn & np.array([t.startswith("DNg12") for t in tp]), 12)
    _add_top(is_dn & (~keep), 110, score=out_syn_all)
    dn_kept_vec = (keep & is_dn).astype(np.float32)
    src_brain_vec = (keep & (is_mbon | is_vpn | lal_mask)).astype(np.float32)
    bridge_score = (W5_fwd @ src_brain_vec) * (W5_bwd @ dn_kept_vec)
    _add_top((sc == "cb_intrinsic") & (~keep) & (bridge_score > 0), 160, score=bridge_score)
    _add_top(sc == "cb_motor", 28)

    # 10. All 14-Pool Leg MNs + Wing Power/Steering MNs + Haltere/Neck/Spiracle MNs + VNC EN00B OA Efferents
    keep[mn_leg_id >= 0] = True
    is_wing_haltere_neck_mn = (sc == "vnc_motor") & np.isin(sub, ["wm", "hm", "nm"])
    keep[is_wing_haltere_neck_mn] = True
    keep[np.isin(tp, ["TTMn", "STTMm", "PSI"]) | (mt == "EN18B007")] = True
    keep[np.array([t.startswith(("GFC1", "GFC2", "GFC3", "GFC4", "EN00B", "mesVUM")) for t in tp])] = True
    _add_top((sc == "vnc_motor") & (sub == "ad"), 24)

    is_in19_09 = np.array([t.startswith(("IN19A", "IN09A")) or m.startswith(("IN19A", "IN09A")) for t, m in zip(tp, mt)])
    _add_top(is_in19_09, 72)

    leg_mn_vec = (mn_leg_id >= 0).astype(np.float32)
    vnc_in_mask = (sc == "vnc_intrinsic") & (~keep)
    vnc_premotor_score = 3.0 * (W5_bwd @ leg_mn_vec) + (W5_fwd @ dn_kept_vec)
    _add_top(vnc_in_mask, 850, score=vnc_premotor_score)

    for li in range(6):
        for ch in range(10):
            slot_m = (sn_leg_id == li) & (sn_chan_id == ch)
            if np.any(slot_m):
                _add_top(slot_m, 7, balance_lr=False)
    # Wing & haltere campaniform sensilla afferents
    _add_top(np.array([t.startswith(("SNpp16", "SNpp19", "SNpp20", "SNpp28", "SNpp30", "SNpp31", "SApp13", "SApp14")) for t in tp]), 40)

    an_mask = (sc == "ascending_neuron") & (~keep)
    an_score = (W5_bwd @ (is_dan | lal_mask | is_dn).astype(np.float32)) + 0.1 * tot_syn
    _add_top(an_mask, 160, score=an_score)

    gpcr_src = np.array([
        t.startswith(("OA-VUMa", "OA-AL2", "OA-ASM", "CSD", "ExR2", "ExR3", "PPM12", "SMP181"))
        or f.startswith(("OA-VUMa", "CSD", "ExR2", "ExR3", "PPM12", "SMP181"))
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
    nt_cols = ["body", "predicted_nt", "predicted_nt_confidence", "ground_truth", "consensus_nt"]
    if "celltype_predicted_nt" in nt.columns:
        nt_cols.append("celltype_predicted_nt")
    df = df.merge(
        nt[nt_cols],
        left_on="bodyId",
        right_on="body",
        how="left",
    )
    n = len(df)
    body_ids = df["bodyId"].values.astype(np.int64)
    bid_to_idx = pd.Series(np.arange(n, dtype=np.int32), index=body_ids)

    pre_all_i = bid_to_idx.loc[w_all["body_pre"].values].values.astype(np.int32)
    post_all_i = bid_to_idx.loc[w_all["body_post"].values].values.astype(np.int32)
    wt_all = w_all["weight"].values.astype(np.float32)

    in_syn_all = np.bincount(post_all_i, weights=wt_all, minlength=n).astype(np.float32)
    out_syn_all = np.bincount(pre_all_i, weights=wt_all, minlength=n).astype(np.float32)

    # Load authentic presynaptic T-bar counts (`pre`) from `body-stats` when available (Scheffer et al. 2020)
    stats_p = data_dir / MALECNS_OPTIONAL_FILES["stats"]
    if stats_p.exists():
        st_df = pf.read_feather(str(stats_p))
        id_col = "bodyId" if "bodyId" in st_df.columns else "body"
        pre_col = "pre" if "pre" in st_df.columns else ("tbars" if "tbars" in st_df.columns else "")
        if id_col in st_df.columns and pre_col:
            st_map = pd.Series(st_df[pre_col].values, index=st_df[id_col].values)
            st_vals = st_map.reindex(body_ids).to_numpy(dtype=np.float32, na_value=np.nan)
            n_tbars_all = np.where(np.isfinite(st_vals), st_vals, out_syn_all / 6.92).astype(np.float32)
            n_tbars_all = np.maximum(n_tbars_all, np.where(out_syn_all > 0.0, 1.0, 0.0)).astype(np.float32)
        else:
            n_tbars_all = (out_syn_all / 6.92).astype(np.float32)
    else:
        n_tbars_all = (out_syn_all / 6.92).astype(np.float32)

    # Weight presynaptic T-bars by ~6.0x single-PSD twig area to conserve axonal bouton membrane surface area
    tot_syn_all = in_syn_all + 6.0 * n_tbars_all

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

    # Resolve sides ('L', 'R', 'M', recovering all 409 'unknown' ORNs!)
    df["side"] = _resolve_sides(df, pre_all_i, post_all_i, wt_all, pos_um)

    nt_res = _repair_neurotransmitters(df)
    hex1, hex2, pr_subtype = _compute_retinotopy_coordinates(df, pre_all_i, post_all_i, wt_all, pos_um)
    mn_leg_id, mn_pool_id, mn_tier_id, mn_size_s, sn_leg_id, sn_chan_id = _classify_leg_mn_and_sn(
        df, in_syn_all, pos_um, pre_all_i, post_all_i, wt_all
    )

    return {
        "df": df,
        "body_ids": body_ids,
        "pre_all_i": pre_all_i,
        "post_all_i": post_all_i,
        "wt_all": wt_all,
        "in_syn_all": in_syn_all,
        "out_syn_all": out_syn_all,
        "n_tbars_all": n_tbars_all,
        "tot_syn_all": tot_syn_all,
        "pos_um": pos_um,
        "nt_code": nt_res["nt_code"],
        "nt_sign": nt_res["nt_sign"],
        "is_monoamine": nt_res["is_monoamine"],
        "is_glu_pre": nt_res["is_glu_pre"],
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
    n_delay_bins: int = 8,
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
    is_glu_pre = raw["is_glu_pre"][keep_g]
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

    # 1. 24-Family FlyCellAtlas & TAPIN-seq Biophysical Parameters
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
        superclasses=sc,
    )
    cls_arr = df["class"].fillna("").values.astype("U32")
    # Liu & Wilson (2013 PNAS): ALL antennal-lobe PNs and LNs receive glutamate 100% via inhibitory GluCla!
    bio["f_eglu"][(cls_arr == "ALPN") | (cls_arr == "ALLN")] = 0.0

    # 2. Presynaptic O(N) Tsodyks-Markram STP vectors (spiking + graded RRP!)
    u_stp_0 = np.full(n, STP_PRESYN_TABLE["DEFAULT"][0], dtype=np.float32)
    tau_rec_stp = np.full(n, STP_PRESYN_TABLE["DEFAULT"][1], dtype=np.float32)
    tau_fac_stp = np.full(n, STP_PRESYN_TABLE["DEFAULT"][2], dtype=np.float32)

    def _set_stp(mask: np.ndarray, key: str) -> None:
        u0, tr, tf = STP_PRESYN_TABLE[key]
        u_stp_0[mask] = u0
        tau_rec_stp[mask] = tr
        tau_fac_stp[mask] = tf

    _set_stp(bio["is_graded"] > 0.5, "GRADED")
    _set_stp(np.isin(sc, ["cb_sensory", "vnc_sensory", "sensory_ascending"]), "SENSORY")
    _set_stp(np.array([t.startswith("ORN") for t in tp]), "ORN")
    _set_stp(fam_id == 6, "VPN")
    _set_stp(cls_arr == "ALPN", "ALPN")
    _set_stp(cls_arr == "ALLN", "ALLN")
    _set_stp(fam_id == 8, "KC")
    _set_stp(np.isin(fam_id, [9, 16]), "MBON_DN")
    _set_stp(fam_id == 22, "VNC_PREMOTOR")
    _set_stp(tp == "DNp01", "GF_DNP01")
    _set_stp((tp == "PSI") | (mt == "EN18B007"), "PSI_LABILE")

    # 3. Canonical Organ & Group Index Arrays
    atlas_arrays: dict[str, np.ndarray] = {}
    organs_meta: dict[str, dict[str, int]] = {}

    def reg(name: str, mask: np.ndarray) -> np.ndarray:
        idx = np.where(mask)[0].astype(np.int32)
        idx_l = idx[side[idx] == "L"]
        idx_r = idx[side[idx] == "R"]
        idx_m = idx[side[idx] == "M"]
        atlas_arrays[f"idx_{name}"] = idx
        atlas_arrays[f"idx_{name}_L"] = idx_l
        atlas_arrays[f"idx_{name}_R"] = idx_r
        if len(idx_m) > 0:
            atlas_arrays[f"idx_{name}_M"] = idx_m
        organs_meta[name] = {
            "total": int(len(idx)),
            "L": int(len(idx_l)),
            "R": int(len(idx_r)),
            "M": int(len(idx_m)),
        }
        return idx

    is_kc = np.array([t.startswith("KC") for t in tp])
    is_mbon = np.array([t.startswith("MBON") for t in tp])
    is_dan = np.array([t.startswith(("PAM", "PPL1", "PPL2")) for t in tp])
    is_dn = sc == "descending_neuron"

    reg("R1_R6", np.array([t.startswith(("R1-R6", "R1-6")) for t in tp]))
    reg("R7", np.array([t.startswith("R7") and not t.startswith("R7R8") for t in tp]))
    reg("R8", np.array([t.startswith("R8") for t in tp]))
    reg("DRA", np.isin(tp, ["R7d", "R8d"]))
    reg("HBeyelet", tp == "HBeyelet")
    reg("ol_sensory", sc == "ol_sensory")
    # Exclude dorsal ocelli (OCG*) from compound-eye VPN index!
    reg("VPN", (sc == "visual_projection") & (~np.array([t.startswith("OCG") for t in tp])))
    reg("LPTC", np.array([t.startswith(("VS", "HS", "H1", "H2", "LPT")) for t in tp]))
    reg("OCG", np.array([t.startswith("OCG") for t in tp]))
    reg("JO_A", np.array([t.startswith("JO-A") or f.startswith("JO-A") for t, f in zip(tp, fw)]))
    reg("JO_B", np.array([t.startswith("JO-B") or f.startswith("JO-B") for t, f in zip(tp, fw)]))
    reg("JO_C", np.array([t.startswith("JO-C") or f.startswith("JO-C") for t, f in zip(tp, fw)]))
    reg("JO_D", np.array([t.startswith("JO-D") or f.startswith("JO-D") for t, f in zip(tp, fw)]))
    reg("JO_E", np.array([t.startswith("JO-E") or f.startswith("JO-E") for t, f in zip(tp, fw)]))
    reg("JO_F", np.array([t.startswith("JO-F") or f.startswith("JO-F") for t, f in zip(tp, fw)]))
    reg("JO_CE", np.array([t.startswith(("JO-C", "JO-D", "JO-E", "JO-F")) or f.startswith(("JO-C", "JO-D", "JO-E", "JO-F")) for t, f in zip(tp, fw)]))
    reg("ORN", np.array([t.startswith("ORN") for t in tp]))
    reg("VP", np.array([t.startswith(("TRN_VP", "HRN_VP")) for t in tp]))

    # Clean modality-accurate gustatory, contact-pheromone & nociceptive bindings (Tastekin et al. 2026 Cell)
    reg("GRN_sweet", np.array([t.startswith("LB1") for t in tp]))
    reg("GRN_water", np.array([t.startswith("LB3") for t in tp]))
    reg("GRN_bitter", np.array([t.startswith("LB2") for t in tp]))
    reg("GRN_yeast_salt", np.array([t.startswith(("LB4", "claw_tpGRN", "dorsal_tpGRN")) for t in tp]))
    reg("PhG", np.array([t.startswith(("PhG", "aPhM")) for t in tp]))
    reg("LgAG", np.array([t.startswith("LgAG") for t in tp]))
    reg("LgLG", np.array([t.startswith("LgLG") and r not in ("putative_ppk23", "putative_ppk25") for t, r in zip(tp, rec_str)]))
    reg("WG", np.array([t.startswith("WG") for t in tp]))
    reg("pheromone_F", rec_str == "putative_ppk25")
    reg("pheromone_M", rec_str == "putative_ppk23")
    # True somatic/thermal nociceptive afferents (strictly excluding ppk23/25 pheromones & TRN_VP cold!)
    reg("nociceptor", np.array([t.startswith(("SNxx", "SAxx", "C4da", "mdIV")) or ("nocicept" in str(s).lower()) for t, s in zip(tp, syns)]))
    reg("ENS", (sc == "ENS") | np.array([t.startswith("ENS") for t in tp]))
    reg("SEZ", (sc == "cb_intrinsic") & np.array([t.startswith(("GNG", "PRW", "SAD")) for t in tp]))
    reg("MN_CIB", np.isin(tp, ["MN11D", "MN11V", "MN12D", "MN12V"]))
    reg("DH44", tp == "DH44")
    reg("ISN", tp == "ISN")
    reg("PPM1201", tp == "PPM1201")
    reg("EN00B_OA", np.array([t.startswith(("EN00B", "mesVUM", "EA00B")) for t in tp]))

    reg("KC", is_kc)
    reg("MBON", is_mbon)
    reg("MBON_approach", is_mbon & np.isin(tp, list(MBON_APPROACH_TYPES)))
    reg("MBON_avoid", is_mbon & np.isin(tp, list(MBON_AVOID_TYPES)))
    reg("DAN", is_dan)
    reg("PAM", np.array([t.startswith("PAM") for t in tp]))
    reg("PPL1", np.array([t.startswith("PPL1") for t in tp]))
    reg("PPL2", np.array([t.startswith("PPL2") for t in tp]))
    reg("FB_DAN", np.isin(tp, ["FB4L", "FB4M", "FB1C", "FB2A", "PPM1201", "PPM1202", "PPM1203"]))
    reg("APL", tp == "APL")
    reg("DPM", tp == "DPM")
    reg("EPG", np.array([t.startswith("EPG") for t in tp]))
    reg("Delta7", tp == "Delta7")
    reg("PEN", np.array([t.startswith("PEN") for t in tp]))
    reg("PFL", np.isin(tp, ["PFL1", "PFL2", "PFL3"]))
    reg("PFL2", tp == "PFL2")
    reg("FC2", np.array([t.startswith("FC2") for t in tp]))
    reg("hDeltaB", np.array([t.startswith("hDeltaB") for t in tp]))
    reg("PFNd", np.array([t.startswith("PFNd") for t in tp]))
    reg("PFNv", np.array([t.startswith("PFNv") for t in tp]))

    reg("DN", is_dn)
    reg("AN", sc == "ascending_neuron")
    # Remove DNg02 flight throttle AND DNa02/DNa03 turning/PFL2 anti-goal DNs from pure walking DN_forward (Westeinde et al. 2024 Nature)!
    reg("DN_forward", is_dn & (np.isin(tp, ["DNp36", "DNg97", "DNb01", "BDN2", "oDN1", "DNg14"]) | np.isin(fw, ["DNp36", "DNg97", "DNb01"])))
    reg("DNa03", is_dn & (tp == "DNa03"))
    reg("pIP10", tp == "pIP10")
    reg("DN_turn_L", is_dn & (side == "L") & np.isin(tp, ["DNa02", "DNa01", "DNb01", "DNb02", "DNg97"]))
    reg("DN_turn_R", is_dn & (side == "R") & np.isin(tp, ["DNa02", "DNa01", "DNb01", "DNb02", "DNg97"]))
    reg("DN_escape", is_dn & np.isin(tp, ["DNp01", "DNp02", "DNp03", "DNp06"]))
    reg("DN_halt", is_dn & np.isin(tp, ["DNp09", "DNg93", "MDN"]))
    reg("DN_groom", is_dn & (np.isin(tp, ["DNg62", "DNge078", "DNg11", "aDN1", "aDN2"]) | np.array([t.startswith("DNg12") for t in tp])))
    reg("DN_wing_L", is_dn & (side == "L") & (np.array([t.startswith("DNg02") for t in tp]) | np.isin(tp, ["pIP10", "DNp07", "DNp10"])))
    reg("DN_wing_R", is_dn & (side == "R") & (np.array([t.startswith("DNg02") for t in tp]) | np.isin(tp, ["pIP10", "DNp07", "DNp10"])))
    reg("MN_PER", tp == "MN9")
    reg("MN_6leg", mn_leg_id >= 0)
    reg("SN_10ch", sn_leg_id >= 0)
    reg("DNp01_GF", tp == "DNp01")
    reg("TTMn", tp == "TTMn")
    reg("PSI", (tp == "PSI") | (mt == "EN18B007"))
    reg("DLMn", np.array([t.startswith("DLMn") for t in tp]))
    reg("GFC1_4", np.array([t.startswith(("GFC1", "GFC2", "GFC3", "GFC4")) for t in tp]))
    reg("AMMC_A1", np.array(["AMMC-A1" in str(t) or "AMMC-A1" in str(f) or "AMMC-A1" in str(s) for t, f, s in zip(tp, fw, syns)]))
    reg("IN19A_09A", np.array([t.startswith(("IN19A", "IN09A")) or m.startswith(("IN19A", "IN09A")) for t, m in zip(tp, mt)]))

    # 4. Unified (3N, D*N) 3-Channel x D-Delay CSR Matrix
    # Preserve >=2 weak edges on photoreceptor/ocellar/HBeyelet/PSI->DLMn pathways where nerve exit truncation reduced counts
    psi_idxs = atlas_arrays["idx_PSI"]
    dlmn_idxs = atlas_arrays["idx_DLMn"]
    is_psi_vec = np.zeros(n, dtype=bool)
    is_psi_vec[psi_idxs] = True
    is_dlmn_vec = np.zeros(n, dtype=bool)
    is_dlmn_vec[dlmn_idxs] = True
    is_low_thresh_pre = (
        (sc[pre_a] == "ol_sensory")
        | np.array([str(tp[i]).startswith("OCG") for i in pre_a])
        | (is_psi_vec[pre_a] & is_dlmn_vec[post_a])
    )
    eff_min_syn = np.where(is_low_thresh_pre, min(1.0, float(min_syn)), float(min_syn))
    # Filter EM merge autapses except biological R8 HisCl1 autocrine feedback (Xiao et al. 2023)
    not_autapse = (pre_a != post_a) | (nt_code[pre_a] == 5)
    m_filt = (wt_a >= eff_min_syn) & not_autapse
    pre_f = pre_a[m_filt]
    post_f = post_a[m_filt]
    wt_f = wt_a[m_filt]

    kk_mask = is_kc[pre_f] & is_kc[post_f] & (pre_f != post_f)
    kk_pre_g = pre_f[kk_mask]
    kk_post_g = post_f[kk_mask]
    kk_wt = wt_f[kk_mask]

    # Retain 25% fast nicotinic KC <-> KC component alongside axonal W_machrb (Barnstedt et al. 2016)
    # and 30% chemical component on krasavietz eLN (lLN1_a/bc, lLN12A) alongside ShakB.neural gap junctions (Yaksi & Wilson 2010)
    is_eln = np.isin(tp, ["lLN1_a", "lLN1_bc", "lLN12A"])
    keep_e = nt_code[pre_f] != 0
    pre_k = pre_f[keep_e]
    post_k = post_f[keep_e]
    wt_k_raw = np.where(
        kk_mask[keep_e],
        0.25 * wt_f[keep_e],
        np.where(is_eln[pre_k], 0.30 * wt_f[keep_e], wt_f[keep_e]),
    ).astype(np.float32)
    # Polyadic T-bar shared-cleft quantal factor (Scheffer et al. 2020 median = 6.92 PSDs/T-bar) + multi-PSD receptor saturation
    n_tbars_loc = raw["n_tbars_all"][keep_g]
    fanout_pre = np.clip(raw["out_syn_all"][keep_g] / np.maximum(n_tbars_loc, 1.0), 2.0, 14.0)
    q_poly_pre = np.clip((6.92 / fanout_pre) ** 0.22, 0.80, 1.28).astype(np.float32)
    wt_k = ((wt_k_raw / ((1.0 + wt_k_raw / 180.0) ** 0.18)) * q_poly_pre[pre_k]).astype(np.float32)
    nc_k = nt_code[pre_k]

    # 3D continuous axonal conduction delay (1..D ms, default 8 ms spanning Brain <-> Abdominal VNC)
    diff_um = pos_um[pre_k] - pos_um[post_k]
    dist_um = np.sqrt(np.sum(diff_um * diff_um, axis=1))
    v_um_ms = np.full(len(pre_k), 220.0, dtype=np.float32)
    gf_idxs = atlas_arrays["idx_DNp01_GF"]
    if len(gf_idxs) > 0:
        v_um_ms[np.isin(pre_k, gf_idxs)] = 2000.0
    if len(psi_idxs) > 0:
        # King & Wyman (1980) & Tanouye & Wyman (1980): fast large-caliber PSI -> DLMn relay (~0.6 ms -> 1 ms bin)
        v_um_ms[np.isin(pre_k, psi_idxs)] = 1500.0
    delay_ms_float = 0.6 + (1.25 * dist_um) / v_um_ms
    delay_bin = np.clip(np.rint(delay_ms_float).astype(np.int32), 1, int(n_delay_bins)) - 1

    # Discrete charge-conserving conductance gains (nS / g_eff)
    dg_ach = _discrete_charge_dg(p["w_syn_mv"], p["e_ach_mv"] - (-55.0), p["tau_ach_ms"], p["tau_ref_shiu_ms"])
    dg_gaba_vec = np.array(
        [_discrete_charge_dg(p["w_syn_mv"], p["e_gaba_mv"] - (-55.0), float(tg), p["tau_ref_shiu_ms"]) for tg in bio["tau_gaba_vec"]],
        dtype=np.float32,
    )
    dg_glucl = _discrete_charge_dg(p["w_syn_mv"], p["e_glucl_mv"] - (-55.0), p["tau_glucl_ms"], p["tau_ref_shiu_ms"])

    # Per-neuron input-conductance conservation for pruned weak edges (1 <= w < min_syn)
    in_syn_kept = np.bincount(post_k, weights=wt_k, minlength=n).astype(np.float32)
    kappa_cons = np.clip(in_syn_local / np.maximum(in_syn_kept, 1.0), 1.0, 2.15).astype(np.float32)

    is_vnc_post = np.isin(sc[post_k], ["vnc_intrinsic", "vnc_motor", "ascending_neuron", "vnc_sensory", "vnc_efferent"])
    is_vnc_mn_post = sc[post_k] == "vnc_motor"
    # Normalize VNC against KEPT input degree (fixes Gap 1.4 dividing w>=5 by w>=1!)
    u_post = in_syn_kept[post_k] + float(p["vnc_u0_syn"])

    g_eff_ds = bio["g_eff_ds"]
    post_scale = (g_eff_ds[post_k] * kappa_cons[post_k]).astype(np.float32)
    vnc_in_m = is_vnc_post & (~is_vnc_mn_post)
    post_scale[vnc_in_m] = g_eff_ds[post_k[vnc_in_m]] * (
        (520.0 ** float(p["vnc_in_gamma"])) / (u_post[vnc_in_m] ** float(p["vnc_in_gamma"]))
    )
    post_scale[is_vnc_mn_post] = (
        g_eff_ds[post_k[is_vnc_mn_post]]
        * ((1050.0 ** float(p["vnc_mn_gamma"])) / (u_post[is_vnc_mn_post] ** float(p["vnc_mn_gamma"])))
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
    dg_gaba_post = dg_gaba_vec[post_k]
    f_eglu_post = bio["f_eglu"][post_k]

    # Exact bilateral EM nerve-root truncation compensation on JO-B -> aPN1 (18.9:1 L:R -> 1.00:1!)
    is_job = np.zeros(n, dtype=bool)
    is_job[atlas_arrays["idx_JO_B"]] = True
    is_apn1 = np.array(["CB1078" in str(t) or "aPN1" in str(t) or "aPN1" in str(s) for t, s in zip(tp, syns)])
    m_job_apn1 = is_job[pre_k] & is_apn1[post_k]
    if np.any(m_job_apn1):
        eff_w = wt_k * post_scale * s_ach
        g_l = float(np.sum(eff_w[m_job_apn1 & (side[post_k] == "L")]))
        g_r = float(np.sum(eff_w[m_job_apn1 & (side[post_k] == "R")]))
        if g_l > 0.0 and g_r > 0.0:
            target_g = max(g_l, g_r)
            wt_k[m_job_apn1 & (side[post_k] == "L")] *= min(30.0, target_g / g_l)
            wt_k[m_job_apn1 & (side[post_k] == "R")] *= min(30.0, target_g / g_r)

    # Peripheral PDMN nerve-exit truncation compensation on PSI -> all 5 DLMn a..f axons (King & Wyman 1980; Cheong 2024):
    # PSI forms ~500 cholinergic axo-axonic contacts onto all 5 DLMn axons inside the peripheral PDMN nerve outside the VNC EM volume!
    m_psi_dlm = is_psi_vec[pre_k] & is_dlmn_vec[post_k]
    if np.any(m_psi_dlm):
        unit_psi_g = np.maximum(float(dg_ach) * post_scale[m_psi_dlm] * s_ach[m_psi_dlm] * vnc_exc_mult[m_psi_dlm], 1e-6)
        wt_k[m_psi_dlm] = np.maximum(wt_k[m_psi_dlm], 32.0 / unit_psi_g)

    rows_l, cols_l, vals_l = [], [], []
    col_k = delay_bin * n + pre_k

    # Reconstruct peripheral PDMN PSI -> DLMn contacts for DLMn axons truncated upstream of the PDMN nerve anastomosis
    for sd in ("L", "R"):
        p_sd = atlas_arrays.get(f"idx_PSI_{sd}", np.zeros(0, dtype=np.int32))
        d_sd = atlas_arrays.get(f"idx_DLMn_{sd}", np.zeros(0, dtype=np.int32))
        if len(p_sd) > 0 and len(d_sd) > 0:
            uu_p = np.repeat(p_sd[:1], len(d_sd)).astype(np.int32)
            vv_d = d_sd.astype(np.int32)
            rows_l.append(vv_d)
            cols_l.append(uu_p)  # delay_bin == 0 (1.0 ms fast peripheral relay)
            vals_l.append(np.full(len(vv_d), 32.0, dtype=np.float32))

    # 1) Pure ACh (nc == 1) & Co-transmitting Monoamine+ACh (nc == 8, 0.35x) -> row block 0
    m18 = (nc_k == 1) | (nc_k == 8)
    if np.any(m18):
        co_s = np.where(nc_k[m18] == 8, 0.35, 1.0).astype(np.float32)
        rows_l.append(post_k[m18])
        cols_l.append(col_k[m18])
        vals_l.append(co_s * wt_k[m18] * float(dg_ach) * post_scale[m18] * s_ach[m18] * vnc_exc_mult[m18])

    # 2) GABA (nc == 2) & Co-transmitting Monoamine+GABA (nc == 10, 0.30x): Grd/Lcch3 cationic excitation on L1/L2 vs Rdl Cl- inhibition!
    m2 = (nc_k == 2) | (nc_k == 10)
    if np.any(m2):
        co_gaba_s = np.where(nc_k[m2] == 10, 0.30, 1.0).astype(np.float32)
        is_c23_to_l12 = (nc_k[m2] == 2) & np.isin(tp[pre_k[m2]], ["C2", "C3"]) & np.isin(tp[post_k[m2]], ["L1", "L2"])
        f_grd = np.where(is_c23_to_l12, 0.75, 0.0).astype(np.float32)
        if np.any(f_grd > 0.0):
            mg_e = np.where(m2)[0][f_grd > 0.0]
            rows_l.append(post_k[mg_e])
            cols_l.append(col_k[mg_e])
            vals_l.append(0.75 * wt_k[mg_e] * float(dg_ach) * post_scale[mg_e] * s_ach[mg_e])
        f_rdl = 1.0 - f_grd
        rows_l.append(n + post_k[m2])
        cols_l.append(col_k[m2])
        vals_l.append(co_gaba_s * f_rdl * wt_k[m2] * dg_gaba_post[m2] * post_scale[m2] * s_gaba[m2] * vnc_inh_mult[m2])

    # 3) Histamine Ort/HisCl1 (nc == 4) -> row block 1 (with 1.6 ms fast Ort decay on Ort targets!)
    m4 = nc_k == 4
    if np.any(m4):
        rows_l.append(n + post_k[m4])
        cols_l.append(col_k[m4])
        vals_l.append(wt_k[m4] * dg_gaba_post[m4] * post_scale[m4] * s_gaba[m4])

    # 4) Target-Defined Dual-Sign Glutamate (nc == 3 or co-transmitting nc == 9):
    #    - Dm9 -> R7/R8 is 100% tonic EXCITATORY feedback (Heath et al. 2020 Curr Biol)!
    #    - Dm8 -> Tm5c is 92% DKaiR1D/Clumsy EXCITATORY (Karuppudurai et al. 2014 Neuron)!
    #    - GluRIA/B+ central/premotor targets split (f_eglu -> row 0 cation, 1 - f_eglu -> row 2 GluCla)!
    m39 = (nc_k == 3) | (nc_k == 9)
    if np.any(m39):
        idx39 = np.where(m39)[0]
        co_g = np.where(nc_k[idx39] == 9, 0.35, 1.0).astype(np.float32)
        is_dm9_to_r78 = (tp[pre_k[idx39]] == "Dm9") & (sc[post_k[idx39]] == "ol_sensory")
        fe = np.where(is_dm9_to_r78, 1.0, f_eglu_post[idx39]).astype(np.float32)
        # Do not route excitatory Glu on pure GluCla inhibitors (L1, Mi9, Lai, Delta7, ALLN vLNs, glutamatergic MBONs; Liu & Wilson 2013; Aso 2014)
        is_strict_inh_pre = (
            np.isin(tp[pre_k[idx39]], ["L1", "Mi9", "Lai", "Delta7"])
            | (cls_arr[pre_k[idx39]] == "ALLN")
            | is_mbon[pre_k[idx39]]
        )
        fe = np.where(is_strict_inh_pre, 0.0, fe)

        m_ge = fe > 1e-3
        if np.any(m_ge):
            ie = idx39[m_ge]
            rows_l.append(post_k[ie])
            cols_l.append(col_k[ie])
            vals_l.append(co_g[m_ge] * fe[m_ge] * wt_k[ie] * float(dg_ach) * post_scale[ie] * s_ach[ie] * vnc_exc_mult[ie])

        fi = 1.0 - fe
        m_gi = fi > 1e-3
        if np.any(m_gi):
            ii = idx39[m_gi]
            rows_l.append(2 * n + post_k[ii])
            cols_l.append(col_k[ii])
            vals_l.append(co_g[m_gi] * fi[m_gi] * wt_k[ii] * float(dg_glucl) * post_scale[ii] * s_glucl[ii] * vnc_inh_mult[ii])

    # 5) Target-Segregated R8 Co-Transmission (nc == 5; Xiao et al. 2023 Nature):
    #    100% nAChR (+1) onto circadian/accessory-medulla (aMe*, AMA*, s-LNv, l-LNv, LNd, DN1*);
    #    100% Ort/HisCl1 (-1) onto all visual motion/color neurons (R7, Dm9, Tm5c, Tm20, Mi4, L1..5)!
    m5_r8 = nc_k == 5
    if np.any(m5_r8):
        i5 = np.where(m5_r8)[0]
        is_circ_post = np.array([
            str(tp[p]).startswith(("aMe", "AMA", "s-LNv", "l-LNv", "LNd", "LPN", "DN1", "DN2", "DN3", "MeVP"))
            for p in post_k[i5]
        ], dtype=bool)
        ic_exc = i5[is_circ_post]
        ic_inh = i5[~is_circ_post]
        if len(ic_exc) > 0:
            rows_l.append(post_k[ic_exc])
            cols_l.append(col_k[ic_exc])
            vals_l.append(wt_k[ic_exc] * float(dg_ach) * post_scale[ic_exc] * s_ach[ic_exc])
        if len(ic_inh) > 0:
            rows_l.append(n + post_k[ic_inh])
            cols_l.append(col_k[ic_inh])
            vals_l.append(wt_k[ic_inh] * dg_gaba_post[ic_inh] * post_scale[ic_inh] * s_gaba[ic_inh])

    # 6) Target-Segregated HBeyelet Co-Transmission (nc == 7; Schlichting et al. 2016 J Neurosci):
    #    100% HisCl1 (-1) onto l-LNv; 100% nAChR (+1) onto s-LNv, LNd, aMe, DN1 morning pacemakers!
    m7_hb = nc_k == 7
    if np.any(m7_hb):
        i7 = np.where(m7_hb)[0]
        is_llnv = np.array([str(tp[p]).startswith("l-LNv") for p in post_k[i7]], dtype=bool)
        ih_inh = i7[is_llnv]
        ih_exc = i7[~is_llnv]
        if len(ih_exc) > 0:
            rows_l.append(post_k[ih_exc])
            cols_l.append(col_k[ih_exc])
            vals_l.append(wt_k[ih_exc] * float(dg_ach) * post_scale[ih_exc] * s_ach[ih_exc])
        if len(ih_inh) > 0:
            rows_l.append(n + post_k[ih_inh])
            cols_l.append(col_k[ih_inh])
            vals_l.append(wt_k[ih_inh] * dg_gaba_post[ih_inh] * post_scale[ih_inh] * s_gaba[ih_inh])

    all_rows = np.concatenate(rows_l).astype(np.int32)
    all_cols = np.concatenate(cols_l).astype(np.int32)
    all_vals = np.concatenate(vals_l).astype(np.float32)

    W_tri = sparse.csr_matrix((all_vals, (all_rows, all_cols)), shape=(3 * n, int(n_delay_bins) * n))
    W_tri.sort_indices()
    W_tri.sum_duplicates()

    # Multi-layer background adapted equilibrium for ALL graded optic cells (full_malecns Gap 3.1):
    # Equilibrate L1/L2/L3/Mi1/Tm3/L5/Mi9/Dm9/MeTu at background adapted R1-R6 histamine release (I_bg ~ 0.18)
    # so L1/L2/L3 hyperpolarize on light increments AND depolarize strongly on light decrements (OFF -> T5)!
    g_tonic = bio["g_tonic"].copy()
    is_graded_b = bio["is_graded"] > 0.5
    if preset == "full_malecns" and np.any(is_graded_b):
        # Resting dark equilibrium: balance tonic L1/Mi9/Dm9 release so dark V_d == E_L, AND add intrinsic
        # lamina/Dm9 depolarizing cation leak (`L2, L3, Dm9, MeTu`) balanced against background photoreceptor Ort!
        is_tonic_op = bio["is_tonic_optic"].astype(bool) & (fam_id != 0)
        # Boost intrinsic E_L / tonic cation bias on L2, L3, Mi9, Dm9, MeTu so dark -> OFF depolarizes!
        off_lam_dm = np.isin(tp, ["L1", "L2", "L3", "Mi9", "Dm9"]) | np.array([t.startswith("MeTu") for t in tp])
        g_tonic[off_lam_dm] += 0.22 * bio["g_ld"][off_lam_dm]

        r_bg = np.zeros(n, dtype=np.float32)
        sig_op = 1.0 / (
            1.0 + np.exp(-(bio["e_l"][is_tonic_op] - bio["grade_v_half"][is_tonic_op]) / np.maximum(bio["grade_k_slope"][is_tonic_op], 1e-3))
        )
        r_bg[is_tonic_op] = bio["grade_gain"][is_tonic_op] * sig_op
        sp_rest_stack = np.tile(r_bg, int(n_delay_bins))
        tri_rest = W_tri @ sp_rest_stack
        q_glucl = math.exp(-1.0 / float(p["tau_glucl_ms"]))
        g_glucl_rest = tri_rest[2 * n :] / (1.0 - q_glucl)
        on_targets = np.isin(tp, ["Mi1", "Tm3", "L5"]) & (g_glucl_rest > 0.0)
        if np.any(on_targets):
            e_l_t = bio["e_l"][on_targets]
            bal = g_glucl_rest[on_targets] * (e_l_t - float(p["e_glucl_mv"])) / np.maximum(float(p["e_ach_mv"]) - e_l_t, 1.0)
            g_tonic[on_targets] += np.minimum(bal, 2.5 * bio["g_ld"][on_targets])

    # 5. Mushroom Body Plasticity Sub-Tables (incl. W_kd KC->DAN axo-axonic matrix!)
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

    km_csr_pos, km_kc_i, km_mbon_i, km_syn = [], [], [], []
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

    W_machrb = sparse.csr_matrix(
        (kk_wt * float(p["machrb_gk_per_syn"]), (g_to_kc[kk_post_g], g_to_kc[kk_pre_g])),
        shape=(n_kc, n_kc),
        dtype=np.float32,
    )
    W_machrb.sort_indices()
    W_machrb.sum_duplicates()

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
    row_sums = np.asarray(W_dm.sum(axis=1)).ravel()
    inv_rs = np.where(row_sums > 0.0, 1.0 / np.maximum(row_sums, 1e-6), 0.0).astype(np.float32)
    W_dm = (sparse.diags(inv_rs) @ W_dm).tocsr()
    W_dm.sort_indices()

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

    # Exact connectome W_{KC -> DAN} cholinergic axo-axonic presynaptic release gate (Cervantes-Sandoval 2017)
    kd5 = is_kc[pre_f] & is_dan[post_f]
    W_kd = sparse.csr_matrix(
        (wt_f[kd5], (g_to_dan[post_f[kd5]], g_to_kc[pre_f[kd5]])),
        shape=(n_dan, n_kc),
        dtype=np.float32,
    )
    kd_rs = np.asarray(W_kd.sum(axis=1)).ravel()
    inv_kd = np.where(kd_rs > 0.0, 1.0 / np.maximum(kd_rs, 1e-6), 0.0).astype(np.float32)
    W_kd = (sparse.diags(inv_kd) @ W_kd).tocsr()
    W_kd.sort_indices()

    dd5 = is_dan[pre_f] & is_dan[post_f] & (pre_f != post_f)
    W_dd = sparse.csr_matrix(
        (wt_f[dd5], (g_to_dan[post_f[dd5]], g_to_dan[pre_f[dd5]])),
        shape=(n_dan, n_dan),
        dtype=np.float32,
    )
    W_dd.sort_indices()
    W_dd.sum_duplicates()

    # 6. Pan-CNS Electrical Gap-Junction Laplacian (Dendritic G_gap_d vs Axonal/SIZ G_gap_s + Rectifying ShakB)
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

    # Heterotypic Inx6(DPM) -> Inx7(APL) lobar rectifying gap junctions (Wu et al. 2011 Curr Biol; 1,878/1,611 EM contacts!)
    for sd in ("L", "R"):
        a_s = atlas_arrays[f"idx_APL_{sd}"]
        d_s = atlas_arrays[f"idx_DPM_{sd}"]
        if len(a_s) and len(d_s):
            _add_rect(d_s[:1], a_s[:1], 0.30, 1.15, 1)

    # Sister ePN <-> ePN intraglomerular dendritic ShakB gap junctions (Kazama & Wilson 2009 Nat Neurosci: ~409 pairs)
    is_ug_epn = (cls_arr == "ALPN") & (nt_code == 1) & np.array(
        [("_adPN" in str(t) or "_lPN" in str(t) or "_lvPN" in str(t)) and not str(t).startswith("M_") for t in tp]
    )
    for sd in ("L", "R"):
        epn_sd = np.where(is_ug_epn & (side == sd))[0]
        for ut in np.unique(tp[epn_sd]):
            grp = epn_sd[tp[epn_sd] == ut]
            k_sis = len(grp)
            if k_sis >= 2:
                ii_s, jj_s = np.triu_indices(k_sis, k=1)
                g_pair = np.full(len(ii_s), 0.085 / float(k_sis - 1), dtype=np.float32)
                _add_ohmic(grp[ii_s], grp[jj_s], g_pair, "d")

    # krasavietz eLN (lLN1_a, lLN1_bc, lLN12A) <-> ALPN & ALLN ShakB.neural lateral excitation (Yaksi & Wilson 2010 Neuron)
    is_al_partner = (cls_arr == "ALPN") | (cls_arr == "ALLN")
    m_eln_gap = (
        ((is_eln[pre_a] & is_al_partner[post_a]) | (is_al_partner[pre_a] & is_eln[post_a]))
        & (wt_a >= 3)
        & (pre_a != post_a)
    )
    if np.any(m_eln_gap):
        u_eg = np.minimum(pre_a[m_eln_gap], post_a[m_eln_gap])
        v_eg = np.maximum(pre_a[m_eln_gap], post_a[m_eln_gap])
        G_eln_tmp = sparse.coo_matrix((wt_a[m_eln_gap], (u_eg, v_eg)), shape=(n, n)).tocsr()
        G_eln_tmp.sum_duplicates()
        coo_eg = G_eln_tmp.tocoo()
        _add_ohmic(coo_eg.row, coo_eg.col, np.clip(0.0040 * coo_eg.data, 0.012, 0.12).astype(np.float32), "d")

    # LPTC <-> LPTC dendritic ShakB coupling (Joesch et al. 2008 -> G_gap_d!)
    lptc_set = np.zeros(n, dtype=bool)
    lptc_set[atlas_arrays["idx_LPTC"]] = True
    m_lptc = lptc_set[pre_f] & lptc_set[post_f] & (pre_f < post_f)
    if np.any(m_lptc):
        _add_ohmic(pre_f[m_lptc], post_f[m_lptc], np.full(int(m_lptc.sum()), 0.22, dtype=np.float32), "d")

    # Dorsal Ocelli OCG01 <-> DNp20 (DNOVS1) / DNp22 (DNOVS2) / DNp28 / VS ShakB gap junctions (Haag 2007; Suver 2016)
    for sd in ("L", "R"):
        ocg_s = np.where(np.array([t.startswith("OCG01") for t in tp]) & (side == sd))[0]
        tgt_s = np.where(
            (np.isin(tp, ["DNp20", "DNp22", "DNp28"]) | np.array([t.startswith("VS") for t in tp]))
            & (side == sd)
        )[0]
        if len(ocg_s) > 0 and len(tgt_s) > 0:
            uu = np.repeat(ocg_s, len(tgt_s))
            vv = np.tile(tgt_s, len(ocg_s))
            _add_ohmic(uu, vv, np.full(len(uu), 0.25 / max(1, len(ocg_s)), dtype=np.float32), "d")

    # Bilateral same-type DN <-> DN & synergistic same-leg same-pool MN <-> MN
    m_dndn = is_dn[pre_f] & is_dn[post_f] & (pre_f < post_f) & (tp[pre_f] == tp[post_f]) & (tp[pre_f] != "")
    if np.any(m_dndn):
        _add_ohmic(pre_f[m_dndn], post_f[m_dndn], np.full(int(m_dndn.sum()), 0.06, dtype=np.float32), "d")

    is_leg_mn = mn_leg_id >= 0
    m_mnmn = is_leg_mn[pre_f] & is_leg_mn[post_f] & (pre_f < post_f) & (mn_leg_id[pre_f] == mn_leg_id[post_f]) & (mn_pool_id[pre_f] == mn_pool_id[post_f])
    if np.any(m_mnmn):
        _add_ohmic(pre_f[m_mnmn], post_f[m_mnmn], np.full(int(m_mnmn.sum()), 0.06, dtype=np.float32), "d")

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
            _add_rect(np.repeat(gf_s, len(t_s)), np.tile(t_s, len(gf_s)), 0.30, 8.50, 0)
        if len(p_s):
            _add_rect(np.repeat(gf_s, len(p_s)), np.tile(p_s, len(gf_s)), 0.20, 4.20, 0)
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

    # 7. Wireless Monoaminergic GPCR Sources & Targets (incl. FB_DAN & Tyramine!)
    def _gpcr_targets(src_mask: np.ndarray, max_targets: int = 4000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src_idx = np.where(src_mask)[0].astype(np.int32)
        if len(src_idx) == 0:
            return src_idx, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        src_set = np.zeros(n, dtype=bool)
        src_set[src_idx] = True
        m_e = src_set[pre_a] & (wt_a >= 2)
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
    m_da_fb = np.isin(tp, ["FB4L", "FB4M", "FB1C", "FB2A", "PPM1201", "PPM1202", "PPM1203"])
    m_da_ppl2 = np.array([t.startswith("PPL2") for t in tp])
    m_tyr = (is_mono & 8) != 0

    oa_vuma1_src, oa_vuma1_tgt, oa_vuma1_w = _gpcr_targets(m_oa_vuma1)
    oa_optic_src, oa_optic_tgt, oa_optic_w = _gpcr_targets(m_oa_optic)
    s5ht_al_src, s5ht_al_tgt, s5ht_al_w = _gpcr_targets(m_csd)
    s5ht_cx_src, s5ht_cx_tgt, s5ht_cx_w = _gpcr_targets(m_exr3)
    da_cx_src, da_cx_tgt, da_cx_w = _gpcr_targets(m_da_cx)
    da_fb_src, da_fb_tgt, da_fb_w = _gpcr_targets(m_da_fb)
    da_ppl2_src, da_ppl2_tgt, da_ppl2_w = _gpcr_targets(m_da_ppl2)
    tyr_src, tyr_tgt, tyr_w = _gpcr_targets(m_tyr)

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
        "is_glu_pre": is_glu_pre,
        "mn_leg_id": mn_leg_id,
        "mn_pool_id": mn_pool_id,
        "mn_tier_id": mn_tier_id,
        "mn_size_s": mn_size_s,
        "sn_leg_id": sn_leg_id,
        "sn_chan_id": sn_chan_id,
        # v2.0 3-compartment unipolar + active FlyCellAtlas/TAPIN-seq biophysics
        "family_id": bio["family_id"],
        "c_d": bio["c_d"], "c_s": bio["c_s"], "c_soma": bio["c_soma"],
        "g_ld": bio["g_ld"], "g_ls": bio["g_ls"], "g_lsoma": bio["g_lsoma"],
        "g_c": bio["g_c"], "g_cbf": bio["g_cbf"],
        "e_l": bio["e_l"], "v_th": bio["v_th"], "v_rst": bio["v_rst"], "t_ref": bio["t_ref"],
        "gbar_a": bio["gbar_a"], "gbar_shab": bio["gbar_shab"],
        "gbar_nap": bio["gbar_nap"], "gbar_cat": bio["gbar_cat"],
        "gbar_cal": bio["gbar_cal"], "gbar_ih": bio["gbar_ih"],
        "gbar_shaker": bio["gbar_shaker"], "gbar_kna": bio["gbar_kna"],
        "homeo_target_hz": bio["homeo_target_hz"],
        "ipump_max": bio["ipump_max"],
        "dg_bk": bio["dg_bk"], "dg_dsk": bio["dg_dsk"], "dg_kcnq": bio["dg_kcnq"],
        "alpha_gabab": bio["alpha_gabab"], "alpha_mglura": bio["alpha_mglura"],
        "alpha_machra": bio["alpha_machra"], "f_eglu": bio["f_eglu"], "alpha_nmda": bio["alpha_nmda"],
        "tau_gaba_vec": bio["tau_gaba_vec"],
        "is_primary_sensory": bio["is_primary_sensory"],
        "is_spiking": bio["is_spiking"], "is_graded": bio["is_graded"],
        "grade_v_half": bio["grade_v_half"], "grade_k_slope": bio["grade_k_slope"],
        "grade_gain": bio["grade_gain"], "grade_r_rest": bio["grade_r_rest"],
        "g_tonic": g_tonic,
        "u_stp_0": u_stp_0, "tau_rec_stp": tau_rec_stp, "tau_fac_stp": tau_fac_stp,
        # Unified (3N, D*N) CSR
        "w_tri_indptr": W_tri.indptr.astype(np.int32),
        "w_tri_indices": W_tri.indices.astype(np.int32),
        "w_tri_data": W_tri.data.astype(np.float32),
        # Mushroom Body 5-zone plasticity connectivity (incl. W_kd KC->DAN!)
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
        "w_kd_indptr": W_kd.indptr.astype(np.int32),
        "w_kd_indices": W_kd.indices.astype(np.int32),
        "w_kd_data": W_kd.data.astype(np.float32),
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
        "da_fb_src": da_fb_src, "da_fb_tgt": da_fb_tgt, "da_fb_w": da_fb_w,
        "da_ppl2_src": da_ppl2_src, "da_ppl2_tgt": da_ppl2_tgt, "da_ppl2_w": da_ppl2_w,
        "tyr_src": tyr_src, "tyr_tgt": tyr_tgt, "tyr_w": tyr_w,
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
        "w_kc_dan_nnz": int(W_kd.nnz),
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
    n_delay_bins: int = 8,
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
    n_delay_bins: int = 8,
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
        description="Download Janelia MaleCNS v1.0 connectome tables and compile FlyNet v2.0 presets.",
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
