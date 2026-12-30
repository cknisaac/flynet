"""MaleCNS v1.0 dataset discovery, public GCS downloader, and 3-preset compiler (v1.5).

Discovers local `data/malecns_v1/` (or `FLYNET_DATA_DIR`), optionally downloads
the official Janelia MaleCNS v1.0 feather tables from Google Cloud Storage, and
compiles fast binary `.npz` simulation tables + JSON organ atlases for all three
FlyNet presets:
  - `"full_malecns"` : All 164,587 traced neurons (incl. 4,109 R1-R8 + 89,384 EM optic lobe)
  - `"fast_75k"`     : 71,094 non-optic intact CNS neurons (all VPNs + central brain + VNC)
  - `"lite_6k"`      : 9,075-neuron real EM-extracted subcircuit preserving every sensory, RL, MB,
                       Fan-Shaped Body (FC2/hDeltaB/PFN), neuroendocrine, DN & 14-pool VNC port
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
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

CACHE_SCHEMA_VERSION: Final[int] = 5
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
    "club",        # 4: SNpp40/43/47/56-60 + SApp23 leg vibration Club (SApp09/22 DMetaN haltere & SApp10 ADMN wing excluded)
    "hp_cx",       # 5: SNpp45 coxal Hair Plate (incl. VProN/VMeN/VMtN)
    "hp_tr",       # 6: SNpp52 trochanteral Hair Plate
    "cs_load",     # 7: SNpp53/55 leg Campaniform Sensilla (SNpp61/62 ADMN wing excluded; SNpp42/44/46/48/49 moved to FeCO)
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

# Canonical Aso et al. (2014) MBON approach vs avoidance functional groups:
#   - MBON06 (beta1>alpha) is VGlut+ avoidance (NOT GAD1+!)
#   - MBON09 (gamma3beta'1) is GABAergic #1 KCg-d target approach
MBON_APPROACH_TYPES: Final[frozenset[str]] = frozenset({
    "MBON09", "MBON11", "MBON12", "MBON13", "MBON14", "MBON15", "MBON15-like",
    "MBON18", "MBON19", "MBON20", "MBON23", "MBON31", "MBON32", "MBON35",
})
MBON_AVOID_TYPES: Final[frozenset[str]] = frozenset({
    "MBON01", "MBON02", "MBON03", "MBON04", "MBON05", "MBON06", "MBON07",
    "MBON21", "MBON24", "MBON25", "MBON25-like", "MBON26", "MBON27",
    "MBON29", "MBON30", "MBON34",
})

# Verified MaleCNS v1.0 Lateral Horn valence & MB-LH convergence cell types (Dolan 2018/2019; Frechter 2019)
LHON_APPROACH_TYPES: Final[frozenset[str]] = frozenset({
    "LHPD2a1", "LHPD2b1", "LHAD1b2", "LHAD1b2_d", "LHAD1b5",
    "LHPV5a1", "LHPV5d1", "LHPV10b1", "LHAV4a1_b", "LHPD4d1", "LHAV6a3",
})
LHON_AVOID_TYPES: Final[frozenset[str]] = frozenset({
    "LHAV4d1", "LHPV4b3", "LHPV4b2", "LHAD1f2", "LHAV2d1", "LHPV6c1", "LHPV2c1_a",
    "LHAV7a7", "LHAV7a5", "LHPV6k2", "LHAV2g1", "LHAD1a2", "LHAV4i1", "LHAV1a1",
})
LH_MB_CONV_TYPES: Final[frozenset[str]] = frozenset({
    "CRE011", "CRE042", "SMP177", "AVLP749m", "LHCENT3",
    "LHCENT4", "SIP087", "LHPD4c1", "LHPV10d1", "LHPV5e1",
})

# Complete 6-type MaleCNS v1.0 auditory aPN1 population
APN1_TYPES: Final[frozenset[str]] = frozenset({
    "CB1078", "CB1542", "SAD051_a", "SAD051_b", "SAD052", "SAD057",
})

# Canonical Ellipsoid Body 16-wedge PB-glomerulus ring order (Hulse et al., eLife 2021)
_EPG_WEDGE_ORDER: Final[dict[str, int]] = {
    "L1": 0,  "R8": 1,  "L2": 2,  "R7": 3,
    "L3": 4,  "R6": 5,  "L4": 6,  "R5": 7,
    "L5": 8,  "R4": 9,  "L6": 10, "R3": 11,
    "L7": 12, "R2": 13, "L8": 14, "R1": 15,
    "L9": 14, "R9": 1,  # EPGt boundary tiles
}
_EPG_GLOM_RE: Final[re.Pattern[str]] = re.compile(r"_([LR][1-9])\b")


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
    """Resolve leg neuromere + side across all dorsal/ventral leg nerves (excluding ADMN wing & DMetaN haltere)."""
    en = entry_nerve or ""
    if side not in ("L", "R"):
        return "Other"
    if "DMetaN" in en or "ADMN" in en:
        return "Other"
    if any(k in en for k in ("ProLN", "VProN", "DProN", "ProAN", "ProCN")):
        return f"T1_{side}"
    if any(k in en for k in ("MesoLN", "VMeN", "MesoAN", "PDMN")):
        return f"T2_{side}"
    if any(k in en for k in ("MetaLN", "VMtN", "MetaAN")):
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


def _repair_neurotransmitters(
    df: pd.DataFrame,
    pre_all_i: np.ndarray | None = None,
    post_all_i: np.ndarray | None = None,
    wt_all: np.ndarray | None = None,
) -> dict[str, Any]:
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
    # Canonicalize leading zeros (e.g. '09A' -> '9A') so hemilineages like IN09A005 impute cleanly.
    hl_key_raw = np.where(ito_hl != "", ito_hl, tru_hl)
    hl_key = np.array([re.sub(r"^0+", "", str(h).strip()) for h in hl_key_raw], dtype="U32")
    hl_imputed_mask = np.zeros(n, dtype=bool)
    n_hl_imputed = 0
    is_named_mono_pre = np.array(
        [
            t.startswith(("PAM", "PPL1", "PPL2", "PPM12", "OA-", "EN00B", "mesVUM", "CSD", "ExR2", "ExR3", "5-HT", "Tyr", "TYR", "Tdc2", "SMP181"))
            or t in ("DPM", "APL")
            for t in tp
        ],
        dtype=bool,
    )
    for hl in np.unique(hl_key):
        if not hl or hl == "TBD":
            continue
        m_hl = hl_key == hl
        known = nt_code[m_hl & np.isin(nt_code, [1, 2, 3])]
        if len(known) >= 6:
            vals, counts = np.unique(known, return_counts=True)
            best_idx = int(np.argmax(counts))
            frac_best = counts[best_idx] / float(len(known))
            if frac_best >= 0.65:
                unc_cnt = np.isin(cnt, ["", "unclear"]) & (gt == "")
                miss = m_hl & (nt_code == 0) & np.isin(raw_nt, ["", "unclear"])
                if frac_best >= 0.85:
                    # Also rescue unclear-consensus cells whose predicted_nt was noisy monoamine (e.g. 5x IN09A005)
                    miss = miss | (m_hl & (nt_code == 0) & unc_cnt & (~is_named_mono_pre))
                n_hl_imputed += int(np.sum(miss))
                hl_imputed_mask[miss] = True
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
    is_mono[((raw_nt == "dopamine") | is_dan | is_fb_dan | is_exr2_da) & (~is_cx_chat) & (~is_dpm) & (~hl_imputed_mask)] |= 1
    is_mono[((raw_nt == "octopamine") | is_oa_named | is_apl) & (~is_cx_chat) & (~hl_imputed_mask)] |= 2
    is_mono[((raw_nt == "serotonin") | is_5ht_named) & (~is_cx_chat) & (~hl_imputed_mask)] |= 4
    is_mono[is_tyr_named & (~is_cx_chat) & (~hl_imputed_mask)] |= 8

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
    # Disambiguate R7R8_unclear by postsynaptic EM target weight: Dm8* -> R7, Tm20/Tm5c/Mi* -> R8.
    is_r16 = np.array([t.startswith(("R1-R6", "R1-6")) for t in tp], dtype=bool)
    is_r7 = np.array([t.startswith("R7") and not t.startswith("R7R8") for t in tp], dtype=bool)
    is_r8 = np.array([t.startswith("R8") for t in tp], dtype=bool)
    is_r78_unc = tp == "R7R8_unclear"
    r78_as_r7 = np.zeros(n, dtype=bool)
    r78_as_r8 = np.zeros(n, dtype=bool)
    if np.any(is_r78_unc) and pre_all_i is not None and post_all_i is not None and wt_all is not None:
        m_dm8_t = np.array([str(t).startswith("Dm8") for t in tp], dtype=bool)
        m_r8_t = (np.isin(tp, ["Tm20", "Tm5c"])) | np.array([str(t).startswith("Mi") for t in tp], dtype=bool)
        m_unc_e = is_r78_unc[pre_all_i]
        w_to_r7 = np.bincount(pre_all_i[m_unc_e & m_dm8_t[post_all_i]], weights=wt_all[m_unc_e & m_dm8_t[post_all_i]], minlength=n)
        w_to_r8 = np.bincount(pre_all_i[m_unc_e & m_r8_t[post_all_i]], weights=wt_all[m_unc_e & m_r8_t[post_all_i]], minlength=n)
        r78_as_r8 = is_r78_unc & (w_to_r8 > w_to_r7) & (w_to_r8 > 0.0)
        r78_as_r7 = is_r78_unc & (~r78_as_r8) & (w_to_r7 > 0.0)
    is_hb = tp == "HBeyelet"
    is_dra = np.array([t in ("R7d", "R8d") or "DRA" in str(sb) for t, sb in zip(tp, sub)], dtype=bool)

    photo_his = is_r16 | is_r7 | (is_r78_unc & (~r78_as_r8)) | is_dra
    n_his_repaired = int(np.sum(photo_his & (nt_code != 4)))
    nt_code[photo_his] = 4

    r8_dual = (is_r8 | r78_as_r8) & (~is_dra)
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
        "r78_as_r7": r78_as_r7,
        "r78_as_r8": r78_as_r8,
        "stats": stats,
    }


def _compute_retinotopy_coordinates(
    df: pd.DataFrame,
    pre_all_i: np.ndarray,
    post_all_i: np.ndarray,
    wt_all: np.ndarray,
    pos_um: np.ndarray,
    r78_as_r7: np.ndarray | None = None,
    r78_as_r8: np.ndarray | None = None,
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
            elif r78_as_r8 is not None and bool(r78_as_r8[i]):
                pr_subtype[i] = "R8"
            elif r78_as_r7 is not None and bool(r78_as_r7[i]):
                pr_subtype[i] = "R7"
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
    ti_flex_code = pool_to_code["Ti_flex"]
    ttm_code = pool_to_code["TTM_jump"]

    def _assign_pool_sizes(idxs_sub: np.ndarray) -> None:
        m_cnt = len(idxs_sub)
        if m_cnt == 0:
            return
        u_vals = np.maximum(in_syn_all[idxs_sub].astype(np.float64), 1.0)
        order = np.argsort(u_vals)
        idxs_sorted = idxs_sub[order]
        u_sorted = u_vals[order]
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

    for (li, pi), idxs in pool_buckets.items():
        idxs_arr = np.array(idxs, dtype=np.int32)
        if pi == ttm_code:
            for idx in idxs_arr:
                mn_size_s[idx] = 1.0
                mn_tier_id[idx] = 2
        elif pi == ti_ext_code:
            u_vals = np.maximum(in_syn_all[idxs_arr].astype(np.float64), 1.0)
            idxs_sorted = idxs_arr[np.argsort(u_vals)]
            for rank, idx in enumerate(idxs_sorted):
                mn_size_s[idx] = 0.0 if rank == 0 else 1.0
                mn_tier_id[idx] = 0 if rank == 0 else 2
        elif pi == ti_flex_code:
            # Separate Acc. ti flexor MN from true Ti flexor MN before computing per-pool mn_size_s
            # so genuine slow Ti flexor MNs sit cleanly at s in [0, 0.25].
            is_acc = np.array(
                [("acc. ti" in str(tp[i]).lower()) or ("acc. ti" in str(mt[i]).lower()) for i in idxs_arr],
                dtype=bool,
            )
            _assign_pool_sizes(idxs_arr[~is_acc])
            _assign_pool_sizes(idxs_arr[is_acc])
        else:
            _assign_pool_sizes(idxs_arr)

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

    # Reclassify SNpp42/44/46/48/49 as chordotonal/FeCO; exclude wing SNpp61/62 & SApp10 (ADMN) and haltere SApp09/22 (DMetaN).
    cs_prefixes = ("SNpp53", "SNpp55")
    feco_reclass_prefixes = ("SNpp42", "SNpp44", "SNpp46", "SNpp48", "SNpp49")
    club_prefixes = ("SNpp40", "SNpp43", "SNpp47", "SNpp56", "SNpp57", "SNpp58", "SNpp59", "SNpp60", "SApp23")

    for idx in np.where(vsn_mask & (~is_gust_leg))[0]:
        en_i = str(en[idx] or "")
        if "DMetaN" in en_i or "ADMN" in en_i:
            continue
        t = str(tp[idx])
        m = str(mt[idx])
        sb = str(sub[idx] or "").lower()
        is_sapp_club = t.startswith(club_prefixes) or m.startswith(club_prefixes) or ("SApp23" in t)
        lg = _sn_leg_label(en_i, side[idx], nm[idx], float(pos_um[idx, 2]) if is_sapp_club else float("nan"))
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
        elif t.startswith(feco_reclass_prefixes) or m.startswith(feco_reclass_prefixes):
            sf = float(score_claw_flex[idx])
            se = float(score_claw_ext[idx])
            sh = float(score_hook[idx])
            if sf > max(se * 1.15, 2.0):
                ch = 0
            elif se > max(sf * 1.15, 2.0):
                ch = 1
            elif sh > 4.0:
                ch = 2
            else:
                ch = 4
        elif t.startswith(cs_prefixes) or m.startswith(cs_prefixes) or "campaniform" in sb:
            ch = 7
        elif t.startswith("SNta") or m.startswith("SNta") or "mechanosensory bristle" in sb:
            ch = 8
        elif "chordotonal" in sb or ("ProLN" in en_i and not t.startswith("SNta")):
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
    soma_neuromere: np.ndarray | None = None,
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
    en_col = df["entryNerve"].fillna("").values
    syn_col = df["synonyms"].fillna("").values
    if soma_neuromere is None:
        soma_neuromere = np.full(n, -1, dtype=np.int8)

    if preset == "full_malecns":
        return np.arange(n, dtype=np.int32)

    if preset == "fast_75k":
        # Rescue H1 (2), l-LNv (8), and HBeyelet (7) alongside all non-optic neurons!
        keep = (~np.isin(sc, ["ol_intrinsic", "ol_sensory"])) | np.isin(tp, ["H1", "l-LNv", "HBeyelet"])
        return np.where(keep)[0].astype(np.int32)

    if preset != "lite_6k":
        raise ValueError(f"Unknown preset: {preset!r}. Expected one of {VALID_PRESETS}")

    # --- `lite_6k` v1.6 (SCHEMA v5): Functionally complete bilateral EM subcircuit ---
    keep = np.zeros(n, dtype=bool)
    tot_syn = in_syn_all + out_syn_all

    def _add_top(mask: np.ndarray, limit: int, score: np.ndarray | None = None, balance_lr: bool = True) -> None:
        idxs = np.where(mask)[0]
        if len(idxs) == 0 or limit <= 0:
            return
        if len(idxs) <= limit:
            keep[idxs] = True
            return
        sc_v = tot_syn if score is None else score
        if balance_lr:
            # Per-cell-type bilateral L/R pairing so no unilateral DNs or LAL homologs are stranded at cutoffs!
            tp_sub = tp[idxs]
            type_groups: dict[str, tuple[list[int], list[int], list[int]]] = {}
            for pos_k, idx in enumerate(idxs):
                t_key = str(tp_sub[pos_k]) or f"__id_{int(idx)}"
                if t_key not in type_groups:
                    type_groups[t_key] = ([], [], [])
                sd_i = side[idx]
                if sd_i == "L":
                    type_groups[t_key][0].append(int(idx))
                elif sd_i == "R":
                    type_groups[t_key][1].append(int(idx))
                else:
                    type_groups[t_key][2].append(int(idx))

            paired_items: list[tuple[float, list[int]]] = []
            for ls, rs, ms in type_groups.values():
                ls.sort(key=lambda x: -float(sc_v[x]))
                rs.sort(key=lambda x: -float(sc_v[x]))
                ms.sort(key=lambda x: -float(sc_v[x]))
                n_pair = min(len(ls), len(rs))
                for pk in range(n_pair):
                    s_pair = 0.5 * (float(sc_v[ls[pk]]) + float(sc_v[rs[pk]]))
                    paired_items.append((s_pair, [ls[pk], rs[pk]]))
                for u_i in ls[n_pair:]:
                    paired_items.append((float(sc_v[u_i]), [u_i]))
                for u_i in rs[n_pair:]:
                    paired_items.append((float(sc_v[u_i]), [u_i]))
                for m_i in ms:
                    paired_items.append((float(sc_v[m_i]), [m_i]))

            paired_items.sort(key=lambda item: -item[0])
            selected = int(keep[idxs].sum())
            for _, grp in paired_items:
                if selected >= limit:
                    break
                if selected + len(grp) <= limit:
                    for gi in grp:
                        if not keep[gi]:
                            keep[gi] = True
                            selected += 1
                elif len(grp) == 2 and selected + 1 == limit:
                    # Prefer keeping the pair intact if already near limit vs single stranding
                    continue
        else:
            keep[idxs[np.argsort(-sc_v[idxs])[:limit]]] = True

    m5 = wt_all >= 5
    W5_fwd = sparse.csr_matrix((wt_all[m5], (post_all_i[m5], pre_all_i[m5])), shape=(n, n))
    W5_bwd = sparse.csr_matrix((wt_all[m5], (pre_all_i[m5], post_all_i[m5])), shape=(n, n))
    m2 = wt_all >= 2
    W2_fwd = sparse.csr_matrix((wt_all[m2], (post_all_i[m2], pre_all_i[m2])), shape=(n, n))
    W2_bwd = sparse.csr_matrix((wt_all[m2], (pre_all_i[m2], post_all_i[m2])), shape=(n, n))

    # 1. Retinotopic Visual Projection Neurons + LPTCs (incl. DCH/VCH/V1) + Visual Calyx + PS/OLVC Relays
    is_vpn = (sc == "visual_projection") & (~np.array([t.startswith("OCG") for t in tp]))
    is_lptc = np.array([t.startswith(("VS", "HS", "H1", "H2", "LPT")) for t in tp], dtype=bool) | np.isin(
        tp, ["DCH", "VCH", "V1"]
    )
    keep[is_lptc] = True
    # Stratified LC, LPLC & MeTu1-4 parallel visual stream quotas
    for key_vpn, cap, exact in (
        ("LC4", 110, True),
        ("LPLC2", 80, True),
        ("LPLC1", 40, True),
        ("LPLC4", 20, True),
        ("LC11", 40, True),
        ("LC6", 32, True),
        ("LC16", 32, True),
        ("LC9", 24, True),
        ("LC31a", 16, True),
        ("LC31b", 8, True),
        ("LC15", 32, True),
        ("LC18", 36, True),
        ("LC12", 36, True),
        ("LC10a", 40, True),
        ("LC10b", 16, True),
        ("LC10c-1", 16, True),
        ("LC10c-2", 16, True),
        ("LC10d", 28, True),
        ("LC10e", 16, True),
        ("MeTu1", 24, True),
        ("MeTu2a", 20, True),
        ("MeTu2b", 12, True),
        ("MeTu3a", 16, True),
        ("MeTu3b", 16, True),
        ("MeTu3c", 24, True),
        ("MeTu4a", 16, True),
        ("MeTu4b", 12, True),
        ("MeTu4c", 12, True),
        ("MeTu4d", 12, True),
        ("MeTu4e", 12, True),
        ("MeTu4f", 12, True),
    ):
        v_mask = is_vpn & ((tp == key_vpn) if exact else np.array([t.startswith(key_vpn) for t in tp]))
        _add_top(v_mask, cap)
    # Visual accessory-calyx VPNs, LVINs & 2-hop upstream VPNs -> KCg-d / KCab-p / KCg-s1..4 multimodal context
    _vis_calyx_types = [
        "aMe12", "MeVP41", "LoVP42", "MeVP36", "aMe20", "aMe26", "LoVP65", "PLP095", "LHPV3c1",
        "LoVP71", "MeVP25", "LoVP107", "MeVP45", "LoVP51", "MeVPLo2",
        "SLP360_a", "SLP360_b", "SLP360_c", "SLP360_d", "CL258", "LoVP97", "AVLP043",
        "PLP145", "PLP120", "PVLP009", "PLP231",
        "MeVP38", "LoVP66", "LC40", "LC44", "LoVP10", "PLP131",
    ]
    is_vis_calyx = np.isin(tp, _vis_calyx_types)
    keep[is_vis_calyx] = True
    # Defensive relays CB4163 & AVLP531
    keep[np.isin(tp, ["CB4163", "AVLP531"])] = True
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
    # Defensive LC6G (PVLP008_*) glomerulus & looming/freeze 2-hop relays (Morimoto 2020; Zacarias 2018)
    _add_top(np.array([t.startswith("PVLP008") for t in tp]), 28)
    keep[np.isin(tp, ["PVLP150", "PVLP151", "AVLP396"])] = True
    _add_top(tp == "AVLP176_d", 5)

    # 2. Dorsal Ocelli (all OCG + DNp28 + DNp20/22)
    keep[np.array([t.startswith("OCG") for t in tp])] = True
    keep[np.isin(tp, ["DNp28", "DNp20", "DNp22"]) | np.isin(fw, ["DNp28", "DNp20", "DNp22"])] = True

    # 3. Audition, Gravity, Grooming & Social/Courtship (JO-A..F, aPN1, vPN1, aIP-c, aLN(m), pC1, pC2l, pCd, dPR1, TN1, aIPg)
    is_jo_ab = np.array([t.startswith(("JO-A", "JO-B")) or f.startswith(("JO-A", "JO-B")) for t, f in zip(tp, fw)])
    keep[is_jo_ab] = True
    for jo_p, cap in (("JO-C", 36), ("JO-D", 8), ("JO-E", 48), ("JO-F", 24)):
        _add_top(np.array([t.startswith(jo_p) or f.startswith(jo_p) for t, f in zip(tp, fw)]), cap)
    t_comb = df["type"].fillna("") + "|" + df["flywireType"].fillna("") + "|" + df["synonyms"].fillna("")
    keep[t_comb.str.contains("CB1078|CB1542|aPN1|SAD051|SAD052|SAD057|AMMC-A1|pIP10|vPR6|aSP22", case=False).values] = True
    # Auditory 35 ms IPI relay & shaping circuits: vPN1 (AVLP761-763m), aIP-c (AVLP720-722m), aLN(m) (WED187-191), GNG636, SAD021, WED118, CB0956
    keep[
        np.isin(
            tp,
            [
                "AVLP761m", "AVLP762m", "AVLP763m",
                "AVLP720m", "AVLP721m", "AVLP722m",
                "WED187", "WED188", "WED189", "WED190", "WED191",
                "GNG636", "WED118", "CB0956",
            ],
        )
        | np.array([t.startswith("SAD021") for t in tp])
    ] = True
    _add_top(t_comb.str.contains("pC2l", case=False).values, 20)
    keep[t_comb.str.contains(r"(?:^|\|)pC1", case=False, regex=True).values] = True
    _add_top(t_comb.str.contains("pCd|SCL002m|SMP726m|SMP721m", case=False).values, 28)
    # Social & song motor-patterning circuits (dPR1, TN1, aIPg)
    keep[t_comb.str.contains("dPR1", case=False).values | (tp == "IN08B001")] = True
    keep[np.isin(tp, ["DNpe034", "oviIN"])] = True
    _add_top(np.array([t.startswith("TN1") for t in tp]), 24)
    _add_top(np.array([t.startswith("aIPg") for t in tp]), 28)

    # 4. Olfaction: retain ALL MaleCNS ORNs across all 53 glomeruli for authentic convergence + top ALPNs & ALLNs
    is_orn = np.array([t.startswith("ORN") for t in tp])
    keep[is_orn] = True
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
    is_pher_f = rec_col == "putative_ppk25"
    is_pher_m = rec_col == "putative_ppk23"
    is_noci_all = np.array(
        [t.startswith(("SNxx", "SAxx", "C4da", "mdIV")) or ("nocicept" in str(s).lower()) for t, s in zip(tp, syn_col)],
        dtype=bool,
    )
    is_ens = (sc == "ENS") | np.array([t.startswith("ENS") for t in tp])

    keep[is_grn_sweet | is_grn_water | is_grn_bitter | is_ens] = True
    keep[np.array([t.startswith(("BM_Taste", "TPMN", "GNG656")) for t in tp])] = True
    _add_top(np.array([t.startswith("WG") for t in tp]), 24)
    _add_top(is_grn_yeast_salt, 36)
    _add_top(is_phg, 28)
    _add_top(is_lgag, 32)
    _add_top(is_lglg, 36)
    # Separate pheromone_F (ppk25) and pheromone_M (ppk23) quotas + somatic nociceptors
    _add_top(is_pher_f, 24)
    _add_top(is_pher_m, 24)
    _add_top(is_noci_all, 28)

    # All core neuroendocrine, clock, osmosensory & protein-hunger hubs (+~145 authentic cells!)
    keep[np.isin(sc, ["cb_endocrine", "vnc_endocrine"])] = True
    keep[np.isin(tp, ["ISN", "PPM1201", "PPM1202", "PPM1203", "DSKMP3", "DSKMP1", "MN9", "MN11D", "MN11V", "MN12D", "MN12V", "MN6", "MN7", "MN8", "s-LNv", "l-LNv", "5thsLNv_LNd6"])] = True
    keep[np.array([t.startswith(("DN1p", "DN1a", "LNd")) for t in tp])] = True
    # Complete SEZ feeding command, IN1 sucrose integrator, PER triad, cibarial CPG & 20-cell Hugin cluster
    keep[
        np.isin(
            tp,
            [
                "GNG588", "GNG406", "GNG108", "GNG120", "DNge080",
                "SMP741", "DNg26", "GNG656", "Hugin-RG",
                "GNG334", "GNG019", "GNG099", "GNG001", "GNG040",
                "PRW046", "PRW049", "GNG174",
            ],
        )
    ] = True

    # 7. Mushroom Body + Recurrent MBON -> FBN -> DAN Prediction-Error Convergence Loops
    is_kc = np.array([t.startswith("KC") for t in tp])
    is_mbon = np.array([t.startswith("MBON") for t in tp])
    is_dan = np.array([t.startswith(("PAM", "PPL1", "PPL2")) for t in tp])
    keep[is_mbon | is_dan | (tp == "APL") | (tp == "DPM")] = True

    mbon_vec = is_mbon.astype(np.float32)
    dan_vec = is_dan.astype(np.float32)
    vis_calyx_vec = is_vis_calyx.astype(np.float32)
    # Score olfactory KCs by MBON + ALPN; score visual KCs by visual VPN+LVIN inputs (NOT olfactory ALPNs!)
    kc_score_olf = (W5_bwd @ mbon_vec) + 0.25 * (W5_fwd @ (keep & alpn_mask).astype(np.float32))
    kc_score_vis = (W5_bwd @ mbon_vec) + 0.50 * (W2_fwd @ vis_calyx_vec)
    # Keep 100% of visual KCs (KCg-d, KCab-p, and all 8 KCg-s1..4)
    keep[np.isin(tp, ["KCg-d", "KCab-p", "KCg-s1", "KCg-s2", "KCg-s3", "KCg-s4"])] = True
    _add_top(tp == "KCg-d", 250, score=kc_score_vis)
    _add_top(tp == "KCab-p", 200, score=kc_score_vis)
    # Separate subtype quotas for KCa'b'-ap1/ap2/m and KCab-c/m/s
    for q_mask, q_cap in (
        (tp == "KCg-m", 270),
        (tp == "KCa'b'-ap1", 70),
        (tp == "KCa'b'-ap2", 70),
        (tp == "KCa'b'-m", 70),
        (tp == "KCab-c", 90),
        (tp == "KCab-m", 90),
        (tp == "KCab-s", 90),
    ):
        _add_top(q_mask, q_cap, score=kc_score_olf)

    # 2-hop MBON -> FBN (SMP/CRE) -> DAN Rescorla-Wagner RPE & SOC interneurons (top 70 bilateral cell types!)
    _fbn_explicit = [
        "CRE055", "SMP568_b", "CRE052", "CRE042", "SMP353",
        "SMP354", "CRE011", "SMP108", "CRE027", "LHCENT3", "AVLP749m",
    ]
    keep[np.isin(tp, _fbn_explicit)] = True
    keep[np.isin(tp, list(LH_MB_CONV_TYPES))] = True
    for lh_t in sorted(LHON_APPROACH_TYPES):
        _add_top(tp == lh_t, 6)
    for lh_t in sorted(LHON_AVOID_TYPES):
        _add_top(tp == lh_t, 6)
    fbn_score = (W5_fwd @ mbon_vec) * (W5_bwd @ dan_vec)
    fbn_cand = np.where((sc == "cb_intrinsic") & (fbn_score > 0))[0]
    if len(fbn_cand) > 0:
        type_fbn: dict[str, float] = {}
        for idx_fb in fbn_cand:
            t_fb = str(tp[idx_fb])
            if t_fb:
                type_fbn[t_fb] = type_fbn.get(t_fb, 0.0) + float(fbn_score[idx_fb])
        top_fbn_types = [t_k for t_k, _ in sorted(type_fbn.items(), key=lambda kv: -kv[1])[:70]]
        keep[np.isin(tp, top_fbn_types) & (sc == "cb_intrinsic")] = True
    _add_top((sc == "cb_intrinsic") & (~keep) & (fbn_score > 0), 40, score=fbn_score)

    # GRN / Noci / DH44 -> SEZ -> DAN relay paths (explicitly restoring DH44 -> PAM11!)
    is_dh44 = tp == "DH44"
    is_pam11 = np.array([t.startswith("PAM11") for t in tp], dtype=bool)
    dh44_pam11_relay = (sc == "cb_intrinsic") & ((W2_fwd @ is_dh44.astype(np.float32)) > 0) & ((W2_bwd @ is_pam11.astype(np.float32)) > 0)
    keep[dh44_pam11_relay] = True
    grn_all_vec = (keep & (is_grn_sweet | is_grn_water | is_grn_bitter | is_grn_yeast_salt | is_phg | is_lgag | is_noci_all | is_dh44)).astype(np.float32)
    dan_mn_vec = (is_dan | np.isin(tp, ["MN9", "MN11D", "MN11V", "MN12D"])).astype(np.float32)
    sez_in_score = (W5_fwd @ grn_all_vec) * (W5_bwd @ dan_mn_vec)
    _add_top((sc == "cb_intrinsic") & (~keep) & (sez_in_score > 0), 140, score=sez_in_score)
    _add_top((sc == "cb_intrinsic") & (~keep) & ((W5_fwd @ grn_all_vec) > 0), 60, score=(W5_fwd @ grn_all_vec))

    # 8. Complete Central Complex: EB Compass + Multi-Cue Rings (ER1..6, TuBu01..10, PEG) + FB Goal/Wind/Vector Memory (FC2, hDeltaB/C/J, PFNd/v/a, LNOa/1/2)
    keep[np.array([t.startswith(("EPG", "Delta7", "PEN", "PEG", "PFL1", "PFL2", "PFL3", "FC2", "hDeltaB", "hDeltaC", "PFNd", "PFNv", "PFNa")) for t in tp])] = True
    keep[np.isin(tp, ["FB4L", "FB4M", "FB1C", "FB2A", "LNOa", "LNO1", "LNO2", "ER4m", "ER4d", "ER6"])] = True
    keep[np.array([t.startswith("ER1_") for t in tp])] = True
    _add_top(tp == "hDeltaJ", 18)
    _add_top(np.array([t.startswith(("hDelta", "vDelta")) and not t.startswith(("hDeltaB", "hDeltaC", "hDeltaJ")) for t in tp]), 36)
    _add_top(np.array([t.startswith(("PFNp", "PFNm")) for t in tp]), 40)
    _add_top(np.array([t.startswith("FB") and len(t) >= 3 and t[2].isdigit() for t in tp]), 64)
    # Slow-wave sleep core: Helicon (ExR1) & primary dFB -> ExR1 sleep-gating partners (Donlea 2018; Raccuglia 2019)
    keep[np.isin(tp, ["ExR1", "FB8B", "FB7B", "FB7J", "FB7K"])] = True
    # Stratified TuBu01..10 (>=10 per subtype) & ER2/ER3*/ER5 parallel AOTU->EB rings
    for tb_i in range(1, 11):
        _add_top(tp == f"TuBu{tb_i:02d}", 10)
    for er_p, er_cap in (
        ("ER2_", 28),
        ("ER3a", 10),
        ("ER3d", 10),
        ("ER3m", 10),
        ("ER3p", 10),
        ("ER3w", 16),
        ("ER5", 21),
    ):
        _add_top(np.array([t.startswith(er_p) for t in tp]), er_cap)
    lal_mask = (sc == "cb_intrinsic") & np.array([t.startswith("LAL") for t in tp])
    _add_top(lal_mask, 110)

    # 9. Functional Descending Neurons + Head MNs
    key_dn_types = (
        "DNp01", "DNp09", "DNa01", "DNa02", "DNa03", "DNb01", "DNb02", "DNb03", "DNb08", "MDN",
        "DNp36", "DNg97", "DNg100", "DNg60", "DNg62", "DNge046", "DNge078", "DNg11", "DNg13", "DNg14",
        "DNg93", "DNg108", "DNg74_a", "DNg74_b", "DNg26",
        "pIP10", "DNp02", "DNp03", "DNp04", "DNp06", "DNp07", "DNp10", "DNp11", "DNp15",
        "DNp42", "DNp43", "DNge048", "DNge061", "DNge073", "DNge080", "DNge148", "DNpe016", "DNpe034",
        "DNge012", "DNge039", "DNge036", "DNpe025", "DNg54", "DNge028", "DNg12_e", "DNg101",
        "DNge051", "DNge076", "DNge011", "DNge035",
        "BDN2", "oDN1", "aDN1", "aDN2",
    )
    is_dn = sc == "descending_neuron"
    keep[is_dn & (np.isin(tp, key_dn_types) | np.isin(fw, key_dn_types))] = True
    keep[is_dn & np.array([t.startswith("DNg02") for t in tp])] = True
    _add_top(is_dn & np.array([t.startswith("DNg12") for t in tp]), 12)
    _add_top(is_dn & (~keep), 110, score=out_syn_all)
    # Brain Walk-OFF halting (Foxglove) & top GABAergic DN-DN lateral mutual-inhibition hubs (Sapkal 2024; Braun 2024)
    keep[
        np.isin(tp, ["GNG458", "CB0890", "GNG150", "GNG127", "GNG013", "GNG114", "GNG031", "GNG003"])
        | (fw == "CB0890")
    ] = True
    dn_kept_vec = (keep & is_dn).astype(np.float32)
    src_brain_vec = (keep & (is_mbon | is_vpn | lal_mask)).astype(np.float32)
    bridge_score = (W5_fwd @ src_brain_vec) * (W5_bwd @ dn_kept_vec)
    _add_top((sc == "cb_intrinsic") & (~keep) & (bridge_score > 0), 160, score=bridge_score)
    _add_top(sc == "cb_motor", 28)
    # Complete 44-cell Neck MN (subclass == 'nm', incl. CvN & GNG*) and 13-cell Antennal MN (subclass == 'am') pools
    keep[(sub == "nm") | (sub == "am")] = True

    # 10. All 14-Pool Leg MNs + Wing Power/Steering MNs + Haltere/Neck/Spiracle MNs + VNC EN00B OA Efferents
    keep[mn_leg_id >= 0] = True
    is_wing_haltere_neck_mn = (sc == "vnc_motor") & np.isin(sub, ["wm", "hm", "nm"])
    keep[is_wing_haltere_neck_mn] = True
    keep[np.isin(tp, ["TTMn", "STTMm", "PSI"]) | (mt == "EN18B007")] = True
    keep[np.array([t.startswith(("GFC1", "GFC2", "GFC3", "GFC4", "EN00B", "mesVUM")) for t in tp])] = True
    _add_top((sc == "vnc_motor") & (sub == "ad"), 24)

    # Per-neuromere (T1/T2/T3 x L/R) quotas across ALL 15 premotor hemilineages (total vnc_intrinsic ~2,800).
    # Rank IN09A/IN19A by bidirectional FeCO synapse weight W(FeCO->IN) + W(IN->FeCO) so IN09A->Hook & IN19A->Claw survive!
    feco_vec = np.isin(sn_chan_id, [0, 1, 2, 3]).astype(np.float32)
    W1_fwd = sparse.csr_matrix((wt_all, (post_all_i, pre_all_i)), shape=(n, n))
    W1_bwd = sparse.csr_matrix((wt_all, (pre_all_i, post_all_i)), shape=(n, n))
    feco_bidir_score = (W1_fwd @ feco_vec) + (W1_bwd @ feco_vec)

    leg_mn_vec = (mn_leg_id >= 0).astype(np.float32)
    vnc_premotor_score = 3.0 * (W5_bwd @ leg_mn_vec) + (W5_fwd @ dn_kept_vec)
    premotor_hls = (
        "IN03A", "IN04B", "IN06B", "IN07B", "IN08A", "IN09A", "IN12B",
        "IN13A", "IN13B", "IN14A", "IN16B", "IN19A", "IN19B", "IN20A.22A", "IN21A",
    )
    for hl_pref in premotor_hls:
        hl_m = (sc == "vnc_intrinsic") & np.array([t.startswith(hl_pref) or m.startswith(hl_pref) for t, m in zip(tp, mt)], dtype=bool)
        is_feco_hl = hl_pref in ("IN09A", "IN19A")
        hl_score = feco_bidir_score if is_feco_hl else vnc_premotor_score
        k_bucket = 18 if is_feco_hl else 16
        for nm_code in (0, 1, 2):
            for sd_c in ("L", "R"):
                bm = hl_m & (soma_neuromere == nm_code) & (side == sd_c)
                if np.any(bm):
                    _add_top(bm, k_bucket, score=hl_score, balance_lr=False)
        # Also retain top FeCO-linked cells regardless of neuromere label (for unmapped IN09A/IN19A)
        if is_feco_hl:
            _add_top(hl_m & (~keep) & (feco_bidir_score > 0), 24, score=feco_bidir_score)

    vnc_in_budget = 2800
    vnc_in_cur = int((keep & (sc == "vnc_intrinsic")).sum())
    if vnc_in_cur < vnc_in_budget:
        vnc_in_mask = (sc == "vnc_intrinsic") & (~keep)
        _add_top(vnc_in_mask, vnc_in_budget - vnc_in_cur, score=vnc_premotor_score)

    # Filter DMetaN/ADMN BEFORE applying 7-cell leg SN slot caps
    not_wing_halt_nerve = np.array([("DMetaN" not in str(e)) and ("ADMN" not in str(e)) for e in en_col], dtype=bool)
    for li in range(6):
        for ch in range(10):
            slot_m = (sn_leg_id == li) & (sn_chan_id == ch) & not_wing_halt_nerve
            if np.any(slot_m):
                _add_top(slot_m, 7, balance_lr=False)
    # Non-leg proprioceptive afferents split by nerve root: neck (PrN), wing CS (ADMN), haltere CS (DMetaN)
    _add_top(np.array([t.startswith(("SNpp19", "SNcv")) for t in tp]), 8)
    _add_top(np.array([t.startswith(("SNpp04", "SNpp05", "SNpp16", "SNpp28", "SNpp30", "SNpp31", "SNpp32", "SNpp33", "SNpp36", "SNpp37", "SNpp38", "SApp04", "SApp10", "SApp13", "SApp14", "SApp19", "SApp20", "SApp21")) for t in tp]), 20)
    _add_top(np.array([t.startswith(("SNpp20", "SNpp21", "SNpp24", "SNpp34", "SNpp35", "SApp01", "SApp06,SApp15", "SApp07", "SApp08", "SApp09", "SApp22")) for t in tp]), 20)

    an_mask = (sc == "ascending_neuron") & (~keep)
    an_score = (W5_bwd @ (is_dan | lal_mask | is_dn).astype(np.float32)) + 0.1 * tot_syn
    _add_top(an_mask, 160, score=an_score)
    # Focal ascending behavioral-state broadcast hubs (Brake, flight, locomotion, reafference, grooming, escape)
    keep[
        np.isin(
            tp,
            [
                "AN19A018", "AN19B019", "AN08B026", "AN06B009", "AN17A076", "AN19B001",
                "AN07B004", "AN19B017", "AN05B101", "AN05B103",
            ],
        )
    ] = True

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

    # Load authentic presynaptic T-bar (`pre`), postsynaptic PSD (`post`), and polyadic fanout (`downstream / pre`)
    # from `body-stats` using 4-column projection (~30x faster than full-table read; Scheffer et al. 2020)
    stats_p = data_dir / MALECNS_OPTIONAL_FILES["stats"]
    if stats_p.exists():
        try:
            st_df = pf.read_feather(str(stats_p), columns=["body", "pre", "post", "downstream"])
        except Exception:
            st_df = pf.read_feather(str(stats_p))
        id_col = "bodyId" if "bodyId" in st_df.columns else "body"
        pre_col = "pre" if "pre" in st_df.columns else ("tbars" if "tbars" in st_df.columns else "")
        if id_col in st_df.columns and pre_col:
            st_sub = st_df[st_df[id_col].isin(body_ids)].set_index(id_col).reindex(body_ids)
            pre_raw = st_sub[pre_col].to_numpy(dtype=np.float32, na_value=np.nan)
            n_tbars_all = np.where(np.isfinite(pre_raw), pre_raw, out_syn_all / 6.9105).astype(np.float32)
            n_tbars_all = np.maximum(n_tbars_all, np.where(out_syn_all > 0.0, 1.0, 0.0)).astype(np.float32)
            if "post" in st_sub.columns:
                post_raw = st_sub["post"].to_numpy(dtype=np.float32, na_value=np.nan)
                n_post_psd_all = np.where(np.isfinite(post_raw), np.maximum(post_raw, 0.0), in_syn_all).astype(np.float32)
            else:
                n_post_psd_all = in_syn_all.copy()
            if "downstream" in st_sub.columns:
                down_raw = st_sub["downstream"].to_numpy(dtype=np.float32, na_value=np.nan)
                poly_raw = np.where(
                    np.isfinite(down_raw) & np.isfinite(pre_raw) & (pre_raw > 0.0),
                    down_raw / np.maximum(pre_raw, 1.0),
                    6.9105,
                )
                poly_fanout_all = np.clip(poly_raw, 1.0, 14.0).astype(np.float32)
            else:
                poly_fanout_all = np.full(n, 6.9105, dtype=np.float32)
        else:
            n_tbars_all = np.where(out_syn_all > 0.0, np.maximum(out_syn_all / 6.9105, 1.0), 0.0).astype(np.float32)
            n_post_psd_all = in_syn_all.copy()
            poly_fanout_all = np.full(n, 6.9105, dtype=np.float32)
    else:
        n_tbars_all = np.where(out_syn_all > 0.0, np.maximum(out_syn_all / 6.9105, 1.0), 0.0).astype(np.float32)
        n_post_psd_all = in_syn_all.copy()
        poly_fanout_all = np.full(n, 6.9105, dtype=np.float32)

    # Effective per-target active-zone cluster count M_eff = M_i * min(1, f_i / D_eff)
    sum_w2_out = np.bincount(pre_all_i, weights=(wt_all.astype(np.float64) ** 2), minlength=n)
    d_eff_out = np.where(
        sum_w2_out > 0.0,
        (out_syn_all.astype(np.float64) ** 2) / np.maximum(sum_w2_out, 1e-6),
        1.0,
    ).astype(np.float32)
    m_eff_tbar_all = np.where(
        n_tbars_all > 0.0,
        np.clip(
            n_tbars_all * np.minimum(1.0, poly_fanout_all / np.maximum(d_eff_out, 1.0)),
            1.0,
            np.maximum(n_tbars_all, 1.0),
        ),
        0.0,
    ).astype(np.float32)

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

    nt_res = _repair_neurotransmitters(df, pre_all_i, post_all_i, wt_all)
    hex1, hex2, pr_subtype = _compute_retinotopy_coordinates(
        df, pre_all_i, post_all_i, wt_all, pos_um, nt_res["r78_as_r7"], nt_res["r78_as_r8"]
    )
    mn_leg_id, mn_pool_id, mn_tier_id, mn_size_s, sn_leg_id, sn_chan_id = _classify_leg_mn_and_sn(
        df, in_syn_all, pos_um, pre_all_i, post_all_i, wt_all
    )

    # Export compact soma_neuromere int8 code: 0=T1, 1=T2, 2=T3, -1=other/abdominal/brain
    raw_nm = df["somaNeuromere"].fillna("").astype(str).str.strip().str.upper().values
    soma_neuromere = np.full(n, -1, dtype=np.int8)
    soma_neuromere[raw_nm == "T1"] = 0
    soma_neuromere[raw_nm == "T2"] = 1
    soma_neuromere[raw_nm == "T3"] = 2

    # Compute order-independent VS/VSm anatomical azimuthal centroid from incoming T4c/T4d/T5c/T5d contacts
    tp_full = df["type"].fillna("").values
    vs_t45_hex1 = np.full(n, np.nan, dtype=np.float32)
    vs_t45_hex2 = np.full(n, np.nan, dtype=np.float32)
    is_vs_vsm_full = np.isin(tp_full, ["VS", "VSm"])
    is_t45cd_full = np.isin(tp_full, ["T4c", "T4d", "T5c", "T5d"]) & np.isfinite(hex1) & np.isfinite(hex2)
    m_t45_vs = is_t45cd_full[pre_all_i] & is_vs_vsm_full[post_all_i]
    if np.any(m_t45_vs):
        p_t = pre_all_i[m_t45_vs]
        q_t = post_all_i[m_t45_vs]
        w_t = wt_all[m_t45_vs]
        w_den = np.bincount(q_t, weights=w_t, minlength=n)
        h1_num = np.bincount(q_t, weights=w_t * hex1[p_t], minlength=n)
        h2_num = np.bincount(q_t, weights=w_t * hex2[p_t], minlength=n)
        ok_vs = is_vs_vsm_full & (w_den > 0.0)
        vs_t45_hex1[ok_vs] = (h1_num[ok_vs] / w_den[ok_vs]).astype(np.float32)
        vs_t45_hex2[ok_vs] = (h2_num[ok_vs] / w_den[ok_vs]).astype(np.float32)

    # Whole-CNS incoming receptor-channel synapse fractions for authentic O(N) spontaneous mini rates
    nc_pre_full = nt_res["nt_code"][pre_all_i]
    m_in_ach = np.isin(nc_pre_full, [1, 7, 8])
    m_in_gaba = np.isin(nc_pre_full, [2, 10])
    m_in_glu = np.isin(nc_pre_full, [3, 9])
    m_in_ort = np.isin(nc_pre_full, [4, 5])
    w_in_ach_f = np.bincount(post_all_i[m_in_ach], weights=wt_all[m_in_ach], minlength=n).astype(np.float32)
    w_in_gaba_f = np.bincount(post_all_i[m_in_gaba], weights=wt_all[m_in_gaba], minlength=n).astype(np.float32)
    w_in_glu_f = np.bincount(post_all_i[m_in_glu], weights=wt_all[m_in_glu], minlength=n).astype(np.float32)
    w_in_ort_f = np.bincount(post_all_i[m_in_ort], weights=wt_all[m_in_ort], minlength=n).astype(np.float32)
    w_in_sum_f = w_in_ach_f + w_in_gaba_f + w_in_glu_f + w_in_ort_f
    f_in_ach_all = np.where(w_in_sum_f > 0.0, w_in_ach_f / np.maximum(w_in_sum_f, 1e-6), 0.65).astype(np.float32)
    f_in_gaba_all = np.where(w_in_sum_f > 0.0, w_in_gaba_f / np.maximum(w_in_sum_f, 1e-6), 0.25).astype(np.float32)
    f_in_glucl_all = np.where(w_in_sum_f > 0.0, w_in_glu_f / np.maximum(w_in_sum_f, 1e-6), 0.10).astype(np.float32)

    return {
        "df": df,
        "body_ids": body_ids,
        "pre_all_i": pre_all_i,
        "post_all_i": post_all_i,
        "wt_all": wt_all,
        "in_syn_all": in_syn_all,
        "out_syn_all": out_syn_all,
        "n_tbars_all": n_tbars_all,
        "n_post_psd_all": n_post_psd_all,
        "poly_fanout_all": poly_fanout_all,
        "m_eff_tbar_all": m_eff_tbar_all,
        "in_syn_ach_all": w_in_ach_f,
        "f_in_ach_all": f_in_ach_all,
        "f_in_gaba_all": f_in_gaba_all,
        "f_in_glucl_all": f_in_glucl_all,
        "tot_syn_all": tot_syn_all,
        "pos_um": pos_um,
        "soma_neuromere": soma_neuromere,
        "nt_code": nt_res["nt_code"],
        "nt_sign": nt_res["nt_sign"],
        "is_monoamine": nt_res["is_monoamine"],
        "is_glu_pre": nt_res["is_glu_pre"],
        "r78_as_r7": nt_res["r78_as_r7"],
        "r78_as_r8": nt_res["r78_as_r8"],
        "nt_stats": nt_res["stats"],
        "hex1": hex1,
        "hex2": hex2,
        "vs_t45_hex1": vs_t45_hex1,
        "vs_t45_hex2": vs_t45_hex2,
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
    weak_edge_rescue: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile one preset (`full_malecns`, `fast_75k`, or `lite_6k`) from shared raw MaleCNS data."""
    from flynet.core.flycellatlas_biophysics import (
        CX_COMPASS_PREFIXES,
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
        soma_neuromere=raw["soma_neuromere"],
    )
    n = len(keep_g)
    g2l = np.full(n_full, -1, dtype=np.int32)
    g2l[keep_g] = np.arange(n, dtype=np.int32)

    df = df_full.iloc[keep_g].reset_index(drop=True)
    body_ids = raw["body_ids"][keep_g]
    pos_um = raw["pos_um"][keep_g]
    soma_neuromere = raw["soma_neuromere"][keep_g]
    in_syn_ach_loc = raw["in_syn_ach_all"][keep_g]
    nt_code = raw["nt_code"][keep_g]
    nt_sign = raw["nt_sign"][keep_g]
    is_mono = raw["is_monoamine"][keep_g]
    is_glu_pre = raw["is_glu_pre"][keep_g]
    r78_as_r7 = raw["r78_as_r7"][keep_g]
    r78_as_r8 = raw["r78_as_r8"][keep_g]
    hex1 = raw["hex1"][keep_g]
    hex2 = raw["hex2"][keep_g]
    vs_t45_hex1 = raw["vs_t45_hex1"][keep_g]
    vs_t45_hex2 = raw["vs_t45_hex2"][keep_g]
    pr_subtype = raw["pr_subtype"][keep_g]
    mn_leg_id = raw["mn_leg_id"][keep_g]
    mn_pool_id = raw["mn_pool_id"][keep_g]
    mn_tier_id = raw["mn_tier_id"][keep_g]
    mn_size_s = raw["mn_size_s"][keep_g]
    sn_leg_id = raw["sn_leg_id"][keep_g]
    sn_chan_id = raw["sn_chan_id"][keep_g]

    sc = df["superclass"].fillna("").values.astype("U32")
    sub = df["subclass"].fillna("").values.astype("U32")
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
    _set_stp(np.array([t.startswith("JO-B") or f.startswith("JO-B") for t, f in zip(tp, fw)]), "JO_B")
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
    reg("R7", np.array([t.startswith("R7") and not t.startswith("R7R8") for t in tp]) | r78_as_r7)
    reg("R8", np.array([t.startswith("R8") for t in tp]) | r78_as_r8)
    reg("DRA", np.isin(tp, ["R7d", "R8d"]))
    reg("HBeyelet", tp == "HBeyelet")
    reg("ol_sensory", sc == "ol_sensory")
    # Exclude dorsal ocelli (OCG*) from compound-eye VPN index!
    reg("VPN", (sc == "visual_projection") & (~np.array([t.startswith("OCG") for t in tp])))
    reg("LPTC", np.array([t.startswith(("VS", "HS", "H1", "H2", "LPT")) for t in tp]) | np.isin(tp, ["DCH", "VCH", "V1"]))
    reg("LC6", tp == "LC6")
    reg("LC16", tp == "LC16")
    reg("LC15", tp == "LC15")
    reg("LC18", tp == "LC18")
    reg("LC12", tp == "LC12")
    reg("LC10a", tp == "LC10a")
    reg("LC10b", tp == "LC10b")
    reg("LC10c", np.array([t.startswith("LC10c") for t in tp]))
    reg("LC10d", tp == "LC10d")
    reg("MeTu1", np.array([t.startswith("MeTu1") for t in tp]))
    reg("MeTu2", np.array([t.startswith("MeTu2") for t in tp]))
    reg("MeTu3", np.array([t.startswith("MeTu3") for t in tp]))
    reg("MeTu4", np.array([t.startswith("MeTu4") for t in tp]))
    reg("TuBu", np.array([t.startswith("TuBu") for t in tp]))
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
    reg("LHON_approach", np.isin(tp, list(LHON_APPROACH_TYPES)))
    reg("LHON_avoid", np.isin(tp, list(LHON_AVOID_TYPES)))
    reg("LH_MB_conv", np.isin(tp, list(LH_MB_CONV_TYPES)))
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
    # Remove DNg02 flight throttle, DNa02/DNa03 turning/PFL2 anti-goal, and DNb01 posterior-grooming DNs from pure walking DN_forward;
    # include DNg100 (BDN2) and DNb08 forward-walking command DNs (Westeinde et al. 2024; Pugliese et al. 2026)
    reg(
        "DN_forward",
        is_dn & (
            np.isin(tp, ["DNp36", "DNg97", "DNg100", "BDN2", "DNb08", "oDN1", "DNg14"])
            | np.isin(fw, ["DNp36", "DNg97", "DNg100", "BDN2", "DNb08"])
        ),
    )
    reg("DNa03", is_dn & (tp == "DNa03"))
    reg("pIP10", tp == "pIP10")
    reg("DN_turn_L", is_dn & (side == "L") & np.isin(tp, ["DNa02", "DNa01", "DNb01", "DNb02", "DNg97"]))
    reg("DN_turn_R", is_dn & (side == "R") & np.isin(tp, ["DNa02", "DNa01", "DNb01", "DNb02", "DNg97"]))
    reg("DN_escape", is_dn & np.isin(tp, ["DNp01", "DNp02", "DNp03", "DNp06"]))
    reg(
        "DN_halt",
        (is_dn & np.isin(tp, ["DNg93", "DNg60", "MDN", "DNp42", "DNpe016"]))
        | (tp == "GNG458")
        | (fw == "CB0890"),
    )
    reg("DN_freeze", is_dn & (tp == "DNp09"))
    reg("DN_groom", is_dn & (np.isin(tp, ["DNg62", "DNge078", "DNg11", "aDN1", "aDN2"]) | np.array([t.startswith("DNg12") for t in tp])))
    reg("DN_wing_L", is_dn & (side == "L") & (np.array([t.startswith("DNg02") for t in tp]) | np.isin(tp, ["pIP10", "DNp07", "DNp10"])))
    reg("DN_wing_R", is_dn & (side == "R") & (np.array([t.startswith("DNg02") for t in tp]) | np.isin(tp, ["pIP10", "DNp07", "DNp10"])))
    # Sleep, chromatic/defensive choice, DN-DN/AN broadcast, SEZ feeding CPG, gaze/antenna & dimorphic ensembles
    reg("ExR1", tp == "ExR1")
    reg("ER5", tp == "ER5")
    reg("dFB_ExR1_pre", np.isin(tp, ["FB8B", "FB7B", "FB7J", "FB7K"]) | np.array([t.startswith("FB6A") for t in tp]))
    reg("LC6G", np.array([t.startswith("PVLP008") for t in tp]))
    reg("LC9", tp == "LC9")
    reg("LC31", np.isin(tp, ["LC31a", "LC31b"]))
    reg("DNp02_04_11", is_dn & np.isin(tp, ["DNp02", "DNp04", "DNp11", "DNp06"]))
    reg("DN_Foxglove", (tp == "GNG458") | (tp == "CB0890") | (fw == "CB0890"))
    reg("DN_Bluebell", is_dn & (tp == "DNg60"))
    reg("AN_Brake", tp == "AN19A018")
    reg("DNge046", is_dn & (tp == "DNge046"))
    reg("AN_flight", tp == "AN19B019")
    reg("AN_loco", tp == "AN08B026")
    reg("AN_reaff", tp == "AN06B009")
    reg("AN_groom", tp == "AN17A076")
    reg("SEZ_Fdg", tp == "GNG588")
    reg("SEZ_IN1", tp == "GNG406")
    reg("Hugin_all", np.isin(tp, ["Hugin-RG", "SMP741", "DNg26", "GNG656"]))
    reg("SEZ_cibarial_cpg", np.isin(tp, ["GNG334", "GNG019", "GNG099", "GNG001"]))
    reg("MN11", np.isin(tp, ["MN11D", "MN11V"]))
    reg("MN12", np.isin(tp, ["MN12D", "MN12V"]))
    reg("Neck_MN_all", sub == "nm")
    reg("Neck_MN", sub == "nm")
    reg("DN_gaze", is_dn & np.isin(tp, ["DNp15", "DNb03", "DNp20", "DNp22", "DNp28"]))
    reg("aMN", sub == "am")
    reg("oviDN", is_dn & (tp == "DNpe034"))
    reg("oviIN", tp == "oviIN")
    reg("pC1_dimorphic", np.isin(tp, ["pC1x_a", "pC1x_b", "pC1x_c", "pC1x_d", "pC1_13a"]))
    reg("aIPg_shared", np.array([t.startswith("aIPg") and not t.startswith("aIPg_m") for t in tp]))
    reg("MN_PER", tp == "MN9")
    reg("MN_6leg", mn_leg_id >= 0)
    reg("SN_10ch", sn_leg_id >= 0)
    reg("DNp01_GF", tp == "DNp01")
    reg("TTMn", tp == "TTMn")
    reg("PSI", (tp == "PSI") | (mt == "EN18B007"))
    reg("DLMn", np.array([t.startswith("DLMn") for t in tp]))
    reg("DVMn", np.array([t.startswith("DVMn") for t in tp]))
    reg("GFC1_4", np.array([t.startswith(("GFC1", "GFC2", "GFC3", "GFC4")) for t in tp]))
    reg("AMMC_A1", np.array(["AMMC-A1" in str(t) or "AMMC-A1" in str(f) or "AMMC-A1" in str(s) for t, f, s in zip(tp, fw, syns)]))
    reg("IN19A_09A", np.array([t.startswith(("IN19A", "IN09A")) or m.startswith(("IN19A", "IN09A")) for t, m in zip(tp, mt)]))

    # 4. Unified (3N, D*N) 3-Channel x D-Delay CSR Matrix + Companion 1.6 ms Ort Histamine CSR (SCHEMA v4)
    psi_idxs = atlas_arrays["idx_PSI"]
    dlmn_idxs = atlas_arrays["idx_DLMn"]
    is_psi_vec = np.zeros(n, dtype=bool)
    is_psi_vec[psi_idxs] = True
    is_dlmn_vec = np.zeros(n, dtype=bool)
    is_dlmn_vec[dlmn_idxs] = True
    is_ocg_vec = np.zeros(n, dtype=bool)
    is_ocg_vec[atlas_arrays["idx_OCG"]] = True
    is_job = np.zeros(n, dtype=bool)
    is_job[atlas_arrays["idx_JO_B"]] = True
    is_apn1 = np.isin(tp, list(APN1_TYPES)) | np.array(
        ["aPN1" in str(t) or "aPN1" in str(s) for t, s in zip(tp, syns)], dtype=bool
    )

    # Selective 3-tier P5+ weak-edge rescue policy:
    #   Tier 0 (w >= 1): ol_sensory, OCG*, PSI -> DLMn, JO-B -> aPN1 (nerve-truncated pathways)
    #   Tier 1 (w >= 2): both endpoints in HUB_CORE | LH, OR KC -> MBON, OR KC -> DAN
    #   Tier 2 (w >= 3): either endpoint in HUB_CORE | LH
    #   Bulk rest:       w >= min_syn (5)
    is_cx_hub = (sc == "cb_intrinsic") & np.array([t.startswith(CX_COMPASS_PREFIXES) for t in tp], dtype=bool)
    is_mb_hub = is_mbon | is_dan | np.array([t.startswith("PPM12") for t in tp], dtype=bool) | (tp == "APL") | (tp == "DPM")
    is_lptc_hub = np.zeros(n, dtype=bool)
    is_lptc_hub[atlas_arrays["idx_LPTC"]] = True
    is_clock_hub = np.array(
        [t.startswith(("s-LNv", "l-LNv", "LNd", "DN1", "DN2", "DN3", "LPN", "aMe", "AMA", "5th")) for t in tp],
        dtype=bool,
    )
    is_endo_hub = np.isin(sc, ["cb_endocrine", "vnc_endocrine"])
    is_lh_hub = np.array(
        ["LH" in str(c) or str(t).startswith(("LHAD", "LHAV", "LHPD", "LHPV", "LHMB", "LHCENT")) for t, c in zip(tp, cls_arr)],
        dtype=bool,
    )
    # Focal AN, sleep, feeding/halting & LC6G hubs (rescued cleanly without bloating full_malecns w_tri_nnz)
    is_focal_hub = (
        np.isin(
            tp,
            [
                "AN19B019", "AN08B026", "AN06B009", "AN17A076", "AN19A018", "AN19B001",
                "ExR1", "GNG588", "GNG458", "CB0890", "DNg60", "DNge046",
            ],
        )
        | (fw == "CB0890")
        | np.array([t.startswith("PVLP008") for t in tp], dtype=bool)
    )
    is_hub_lh = (
        is_cx_hub
        | is_mb_hub
        | is_dn
        | (sc == "vnc_motor")
        | (sc == "cb_motor")
        | is_lptc_hub
        | is_clock_hub
        | is_endo_hub
        | is_ocg_vec
        | is_lh_hub
        | is_focal_hub
    )

    tier0_m = (
        (sc[pre_a] == "ol_sensory")
        | is_ocg_vec[pre_a]
        | (is_psi_vec[pre_a] & is_dlmn_vec[post_a])
        | (is_job[pre_a] & is_apn1[post_a])
    )
    base_min_f = float(min_syn)
    if weak_edge_rescue:
        is_calyx_vis_pre = (sc == "visual_projection") | is_lptc_hub | np.isin(
            tp,
            [
                "aMe12", "MeVP41", "LoVP42", "MeVP36", "aMe20", "aMe26", "LoVP65", "PLP095", "LHPV3c1",
                "LoVP71", "MeVP25", "LoVP107", "MeVP45", "LoVP51", "MeVPLo2",
                "SLP360_a", "SLP360_b", "SLP360_c", "SLP360_d", "CL258", "LoVP97", "AVLP043",
                "PLP145", "PLP120", "PVLP009", "PLP231",
                "MeVP38", "LoVP66", "LC40", "LC44", "LoVP10", "PLP131",
            ],
        )
        is_alpn_pre = cls_arr == "ALPN"
        tier1_m = (
            (is_hub_lh[pre_a] & is_hub_lh[post_a])
            | (is_kc[pre_a] & is_mbon[post_a])
            | (is_kc[pre_a] & is_dan[post_a])
            | ((is_calyx_vis_pre[pre_a] | is_alpn_pre[pre_a]) & is_kc[post_a])
        )
        tier2_m = is_hub_lh[pre_a] | is_hub_lh[post_a]
        eff_min_syn = np.where(
            tier0_m,
            min(1.0, base_min_f),
            np.where(tier1_m, min(2.0, base_min_f), np.where(tier2_m, min(3.0, base_min_f), base_min_f)),
        )
    else:
        eff_min_syn = np.where(tier0_m, min(1.0, base_min_f), base_min_f)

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

    # Authentic body-stats polyadic ultrastructure (median 6.8987 PSDs/T-bar; fixes v1.2 +20% weight bias!)
    n_tbars_loc = raw["n_tbars_all"][keep_g]
    n_post_psd_loc = raw["n_post_psd_all"][keep_g]
    poly_fanout_loc = raw["poly_fanout_all"][keep_g]
    m_eff_tbar_loc = raw["m_eff_tbar_all"][keep_g]
    q_poly_pre = np.clip((6.9105 / np.maximum(poly_fanout_loc, 1.0)) ** 0.22, 0.80, 1.28).astype(np.float32)

    # Retain 25% fast nicotinic KC <-> KC component alongside axonal W_machrb (Barnstedt et al. 2016)
    # and 30% chemical component on krasavietz eLN (lLN1_a/bc, lLN12A) alongside ShakB.neural gap junctions (Yaksi & Wilson 2010)
    is_eln = np.isin(tp, ["lLN1_a", "lLN1_bc", "lLN12A"])

    # Exact per-cell / per-NT missing conductance conservation computed on the SAME effective-weight basis
    m_valid_all = not_autapse & (nt_code[pre_a] != 0)
    pre_v = pre_a[m_valid_all]
    post_v = post_a[m_valid_all]
    wt_v = wt_a[m_valid_all]
    kept_v = m_filt[m_valid_all]
    kk_v = is_kc[pre_v] & is_kc[post_v] & (pre_v != post_v)
    wt_v_raw = np.where(kk_v, 0.25 * wt_v, np.where(is_eln[pre_v], 0.30 * wt_v, wt_v)).astype(np.float32)
    wt_v_eff = ((wt_v_raw / ((1.0 + wt_v_raw / 180.0) ** 0.18)) * q_poly_pre[pre_v]).astype(np.float32)
    nc_v = nt_code[pre_v]

    n_valid = len(pre_v)
    we_v = np.zeros(n_valid, dtype=np.float32)
    wg_v = np.zeros(n_valid, dtype=np.float32)
    wl_v = np.zeros(n_valid, dtype=np.float32)
    wo_v = np.zeros(n_valid, dtype=np.float32)

    # Channel share partitioning matching exact target-segregated neurotransmitter polarities
    m1_v = nc_v == 1
    we_v[m1_v] = wt_v_eff[m1_v]
    m8_v = nc_v == 8
    we_v[m8_v] = 0.35 * wt_v_eff[m8_v]

    m2_v = (nc_v == 2) | (nc_v == 10)
    if np.any(m2_v):
        i2 = np.where(m2_v)[0]
        co_gaba_v = np.where(nc_v[i2] == 10, 0.30, 1.0).astype(np.float32)
        is_c23_l12_v = (nc_v[i2] == 2) & np.isin(tp[pre_v[i2]], ["C2", "C3"]) & np.isin(tp[post_v[i2]], ["L1", "L2"])
        f_grd_v = np.where(is_c23_l12_v, 0.75, 0.0).astype(np.float32)
        we_v[i2] = f_grd_v * wt_v_eff[i2]
        wg_v[i2] = co_gaba_v * (1.0 - f_grd_v) * wt_v_eff[i2]

    # Photoreceptor histamine Ort (1.6 ms) is strictly ol_sensory (R1-R6, R7, R7d/R8d);
    # central/ascending histaminergic neurons (MtAHN, MsAHN, GNG043, IN27X004) act via slow 7.5 ms HisCl1!
    is_ol_sens_pre_v = sc[pre_v] == "ol_sensory"
    m4_ort_v = (nc_v == 4) & is_ol_sens_pre_v
    m4_hiscl_v = (nc_v == 4) & (~is_ol_sens_pre_v)
    wo_v[m4_ort_v] = wt_v_eff[m4_ort_v]
    wg_v[m4_hiscl_v] = wt_v_eff[m4_hiscl_v]

    m39_v = (nc_v == 3) | (nc_v == 9)
    if np.any(m39_v):
        i39 = np.where(m39_v)[0]
        co_glu_v = np.where(nc_v[i39] == 9, 0.35, 1.0).astype(np.float32)
        is_dm8_n = np.array([t.startswith("Dm8") for t in tp], dtype=bool)
        # Flip default so ALL central & VNC glutamatergic edges route 100% to Block 2 (GluCla, -74 mV)
        # EXCEPT explicit excitatory kainate whitelist: Dm9 -> ol_sensory (R7/R8) and Dm8* -> exact Tm5c ONLY!
        is_dm9_r78_v = (tp[pre_v[i39]] == "Dm9") & (sc[post_v[i39]] == "ol_sensory")
        is_dm8_tm5c_v = is_dm8_n[pre_v[i39]] & (tp[post_v[i39]] == "Tm5c")
        fe_v = np.where(is_dm9_r78_v | is_dm8_tm5c_v, 1.0, 0.0).astype(np.float32)
        we_v[i39] = co_glu_v * fe_v * wt_v_eff[i39]
        wl_v[i39] = co_glu_v * (1.0 - fe_v) * wt_v_eff[i39]

    m5_v = nc_v == 5
    if np.any(m5_v):
        i5 = np.where(m5_v)[0]
        is_circ_v = np.array(
            [str(tp[pt]).startswith(("aMe", "AMA", "s-LNv", "l-LNv", "LNd", "LPN", "DN1", "DN2", "DN3", "MeVP")) for pt in post_v[i5]],
            dtype=bool,
        )
        we_v[i5[is_circ_v]] = wt_v_eff[i5[is_circ_v]]
        wo_v[i5[~is_circ_v]] = wt_v_eff[i5[~is_circ_v]]

    m7_v = nc_v == 7
    if np.any(m7_v):
        i7 = np.where(m7_v)[0]
        is_llnv_v = np.array([str(tp[pt]).startswith("l-LNv") for pt in post_v[i7]], dtype=bool)
        wg_v[i7[is_llnv_v]] = wt_v_eff[i7[is_llnv_v]]
        we_v[i7[~is_llnv_v]] = wt_v_eff[i7[~is_llnv_v]]

    w_all_exc = np.bincount(post_v, weights=we_v, minlength=n).astype(np.float32)
    w_all_gaba = np.bincount(post_v, weights=wg_v, minlength=n).astype(np.float32)
    w_all_glucl = np.bincount(post_v, weights=wl_v, minlength=n).astype(np.float32)
    w_all_ort = np.bincount(post_v, weights=wo_v, minlength=n).astype(np.float32)

    w_kept_exc = np.bincount(post_v[kept_v], weights=we_v[kept_v], minlength=n).astype(np.float32)
    w_kept_gaba = np.bincount(post_v[kept_v], weights=wg_v[kept_v], minlength=n).astype(np.float32)
    w_kept_glucl = np.bincount(post_v[kept_v], weights=wl_v[kept_v], minlength=n).astype(np.float32)
    w_kept_ort = np.bincount(post_v[kept_v], weights=wo_v[kept_v], minlength=n).astype(np.float32)

    kappa_cons_exc = np.where(w_kept_exc > 1e-6, np.clip(w_all_exc / np.maximum(w_kept_exc, 1e-6), 1.0, 2.50), 1.0).astype(np.float32)
    kappa_cons_gaba = np.where(w_kept_gaba > 1e-6, np.clip(w_all_gaba / np.maximum(w_kept_gaba, 1e-6), 1.0, 2.50), 1.0).astype(np.float32)
    kappa_cons_glucl = np.where(w_kept_glucl > 1e-6, np.clip(w_all_glucl / np.maximum(w_kept_glucl, 1e-6), 1.0, 2.50), 1.0).astype(np.float32)
    kappa_cons_ort = np.where(w_kept_ort > 1e-6, np.clip(w_all_ort / np.maximum(w_kept_ort, 1e-6), 1.0, 2.50), 1.0).astype(np.float32)

    # Per-neuron VNC degree normalization with unit-mean E/I-preserving ratio (leaves VNC drive calibrated!)
    is_vnc_n = np.isin(sc, ["vnc_intrinsic", "vnc_motor", "ascending_neuron", "vnc_sensory", "vnc_efferent"])
    is_vnc_mn_n = sc == "vnc_motor"
    vnc_in_n = is_vnc_n & (~is_vnc_mn_n)

    w_all_tot = w_all_exc + w_all_gaba + w_all_glucl + w_all_ort
    w_kept_tot = w_kept_exc + w_kept_gaba + w_kept_glucl + w_kept_ort
    kappa_bar = np.where(w_kept_tot > 1e-6, np.clip(w_all_tot / np.maximum(w_kept_tot, 1e-6), 1.0, 2.50), 1.0).astype(np.float32)

    u_post_n = w_kept_tot + float(p["vnc_u0_syn"])
    vnc_base = np.ones(n, dtype=np.float32)
    vnc_base[vnc_in_n] = (520.0 ** float(p["vnc_in_gamma"])) / (u_post_n[vnc_in_n] ** float(p["vnc_in_gamma"]))
    vnc_base[is_vnc_mn_n] = ((1050.0 ** float(p["vnc_mn_gamma"])) / (u_post_n[is_vnc_mn_n] ** float(p["vnc_mn_gamma"]))) * 1.35

    eff_mult_exc = np.where(is_vnc_n, np.clip(kappa_cons_exc / np.maximum(kappa_bar, 1e-6), 0.70, 1.50), kappa_cons_exc).astype(np.float32)
    eff_mult_gaba = np.where(is_vnc_n, np.clip(kappa_cons_gaba / np.maximum(kappa_bar, 1e-6), 0.70, 1.50), kappa_cons_gaba).astype(np.float32)
    eff_mult_glucl = np.where(is_vnc_n, np.clip(kappa_cons_glucl / np.maximum(kappa_bar, 1e-6), 0.70, 1.50), kappa_cons_glucl).astype(np.float32)
    eff_mult_ort = np.where(is_vnc_n, np.clip(kappa_cons_ort / np.maximum(kappa_bar, 1e-6), 0.70, 1.50), kappa_cons_ort).astype(np.float32)

    # Measure E/I log-ratio MAE on ACh vs GABA/Ort across neurons with >=20 kept ACh & >=20 kept GABA/Ort
    w_all_gh = w_all_gaba + w_all_ort
    w_kept_gh_raw = w_kept_gaba + w_kept_ort
    w_kept_exc_eff = w_kept_exc * eff_mult_exc
    w_kept_gh_eff = w_kept_gaba * eff_mult_gaba + w_kept_ort * eff_mult_ort
    ei_eval_m = (w_kept_exc >= 20.0) & (w_kept_gh_raw >= 20.0) & (w_kept_exc_eff > 0.0) & (w_kept_gh_eff > 0.0)
    if np.any(ei_eval_m):
        ei_raw = w_all_exc[ei_eval_m] / w_all_gh[ei_eval_m]
        ei_kept = w_kept_exc_eff[ei_eval_m] / w_kept_gh_eff[ei_eval_m]
        ei_conservation_log_mae = float(np.mean(np.abs(np.log(ei_kept / ei_raw))))
    else:
        ei_conservation_log_mae = 0.0

    g_eff_ds = bio["g_eff_ds"]
    post_scale_base = np.where(is_vnc_n, g_eff_ds * vnc_base, g_eff_ds).astype(np.float32)
    post_scale_exc_n = (post_scale_base * eff_mult_exc).astype(np.float32)
    post_scale_gaba_n = (post_scale_base * eff_mult_gaba).astype(np.float32)
    post_scale_glucl_n = (post_scale_base * eff_mult_glucl).astype(np.float32)
    post_scale_ort_n = (post_scale_base * eff_mult_ort).astype(np.float32)

    # Kept fast-NT edges
    pre_k = pre_v[kept_v]
    post_k = post_v[kept_v]
    we_k = we_v[kept_v].copy()
    wg_k = wg_v[kept_v]
    wl_k = wl_v[kept_v]
    wo_k = wo_v[kept_v]
    nc_k = nc_v[kept_v]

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
    dg_gaba = _discrete_charge_dg(p["w_syn_mv"], p["e_gaba_mv"] - (-55.0), p["tau_gaba_ms"], p["tau_ref_shiu_ms"])
    dg_glucl = _discrete_charge_dg(p["w_syn_mv"], p["e_glucl_mv"] - (-55.0), p["tau_glucl_ms"], p["tau_ref_shiu_ms"])

    # Precompute O(N) spontaneous postsynaptic mini rates (events / 1 ms) and single-vesicle quantal steps (nS)
    # Single-vesicle deconvolution factor (1 / u_0_default ~ 5.5) maps mean Shiu weight (p_r * q) -> unitary mEPSP/mIPSP
    f_in_ach_loc = raw["f_in_ach_all"][keep_g]
    f_in_gaba_loc = raw["f_in_gaba_all"][keep_g]
    f_in_glucl_loc = raw["f_in_glucl_all"][keep_g]
    mini_rate_ach_ms = (0.004 * n_post_psd_loc * f_in_ach_loc * 1e-3).astype(np.float32)
    mini_rate_gaba_ms = (0.008 * n_post_psd_loc * f_in_gaba_loc * 1e-3).astype(np.float32)
    mini_rate_glucl_ms = (0.004 * n_post_psd_loc * f_in_glucl_loc * 1e-3).astype(np.float32)
    q_mini_deconv = 5.5
    q_mini_ach = (q_mini_deconv * float(dg_ach) * g_eff_ds * bio["scale_nachr"]).astype(np.float32)
    q_mini_gaba = (q_mini_deconv * float(dg_gaba) * g_eff_ds * bio["scale_rdl_ort"]).astype(np.float32)
    q_mini_glucl = (q_mini_deconv * float(dg_glucl) * g_eff_ds * bio["scale_glucl"]).astype(np.float32)

    is_vnc_post = is_vnc_n[post_k]
    is_vnc_mn_post = is_vnc_mn_n[post_k]
    vnc_in_m = vnc_in_n[post_k]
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

    # Exact bilateral EM antennal-nerve truncation compensation across all 6 MaleCNS aPN1 types (~3.2 nS symmetric per cell)
    m_job_apn1 = is_job[pre_k] & is_apn1[post_k] & (we_k > 0.0)
    target_apn1_dg_ns = 3.2
    rows_l, cols_l, vals_l = [], [], []
    col_k = delay_bin * n + pre_k
    apn1_idxs = np.where(is_apn1)[0]
    if len(apn1_idxs) > 0 and len(atlas_arrays["idx_JO_B"]) > 0:
        unit_job_g = (float(dg_ach) * post_scale_exc_n[post_k] * s_ach * vnc_exc_mult).astype(np.float32)
        wt_k_raw_kept = wt_v_raw[kept_v]
        for ap_idx in apn1_idxs:
            m_cell = m_job_apn1 & (post_k == ap_idx)
            raw_sum_cell = float(np.sum(wt_k_raw_kept[m_cell])) if np.any(m_cell) else 0.0
            g_cur = float(np.sum(we_k[m_cell] * unit_job_g[m_cell])) if np.any(m_cell) else 0.0
            if raw_sum_cell >= 4.0 and g_cur > 1e-6:
                scale_cell = min(80.0, target_apn1_dg_ns / g_cur)
                we_k[m_cell] *= float(scale_cell)
            else:
                # Reconstruct severely truncated ipsilateral JO-B -> aPN1 contacts (3.2 nS total)
                rem_g = max(0.0, target_apn1_dg_ns - g_cur)
                sd_cell = str(side[ap_idx])
                jb_sd = atlas_arrays.get(f"idx_JO_B_{sd_cell}", atlas_arrays["idx_JO_B"])
                if len(jb_sd) == 0:
                    jb_sd = atlas_arrays["idx_JO_B"]
                if len(jb_sd) > 0 and rem_g > 1e-6:
                    rows_l.append(np.full(len(jb_sd), int(ap_idx), dtype=np.int32))
                    cols_l.append(jb_sd.astype(np.int32))  # delay_bin == 0
                    vals_l.append(np.full(len(jb_sd), rem_g / float(len(jb_sd)), dtype=np.float32))

    # Peripheral PDMN nerve-exit truncation compensation on PSI -> DLMn axons (King & Wyman 1980; Cheong 2024):
    # Scale existing EM contacts to 32.0 nS WITHOUT double-adding duplicates! Only fill genuinely missing DLMn targets
    # using biological polarity: DLMn c-f <- contralateral PSI, DLMn a,b <- ipsilateral PSI.
    m_psi_dlm = is_psi_vec[pre_k] & is_dlmn_vec[post_k]
    dlmn_with_psi: set[int] = set()
    if np.any(m_psi_dlm):
        psi_posts = post_k[m_psi_dlm]
        unit_psi_g = np.maximum(
            float(dg_ach) * post_scale_exc_n[psi_posts] * s_ach[m_psi_dlm] * vnc_exc_mult[m_psi_dlm], 1e-6
        )
        # Scale total PSI -> DLMn conductance to 32.0 nS PER POSTSYNAPTIC DLMn (not per edge!).
        uniq_d, inv_d, cnt_d = np.unique(psi_posts, return_inverse=True, return_counts=True)
        we_k[m_psi_dlm] = (32.0 / cnt_d[inv_d].astype(np.float32)) / unit_psi_g
        for d_i in uniq_d.tolist():
            dlmn_with_psi.add(int(d_i))

    # Reconstruct ONLY DLMn axons completely lacking any incoming PSI edge (zero double-addition!)
    for d_i in dlmn_idxs.tolist():
        if int(d_i) in dlmn_with_psi:
            continue
        d_sd = str(side[d_i])
        if d_sd not in ("L", "R"):
            continue
        want_sd = d_sd if ("a, b" in str(tp[d_i]) or "a,b" in str(tp[d_i])) else ("R" if d_sd == "L" else "L")
        p_sd = atlas_arrays.get(f"idx_PSI_{want_sd}", np.zeros(0, dtype=np.int32))
        if len(p_sd) == 0:
            p_sd = psi_idxs
        if len(p_sd) > 0:
            rows_l.append(np.array([int(d_i)], dtype=np.int32))
            cols_l.append(np.array([int(p_sd[0])], dtype=np.int32))  # delay_bin == 0 (1.0 ms fast peripheral relay)
            vals_l.append(np.array([32.0], dtype=np.float32))

    # Block 0: Excitatory (nAChR, Grd/Lcch3, excitatory iGluR, R8 circadian ACh, HBeyelet circadian ACh)
    m_exc = we_k > 1e-6
    if np.any(m_exc):
        rows_l.append(post_k[m_exc])
        cols_l.append(col_k[m_exc])
        vals_l.append(we_k[m_exc] * float(dg_ach) * post_scale_exc_n[post_k[m_exc]] * s_ach[m_exc] * vnc_exc_mult[m_exc])

    # Block 1a: Pure 7.5 ms Rdl GABA_A & slow HisCl1 (HBeyelet -> l-LNv)
    m_gaba = wg_k > 1e-6
    if np.any(m_gaba):
        rows_l.append(n + post_k[m_gaba])
        cols_l.append(col_k[m_gaba])
        vals_l.append(wg_k[m_gaba] * float(dg_gaba) * post_scale_gaba_n[post_k[m_gaba]] * s_gaba[m_gaba] * vnc_inh_mult[m_gaba])

    # Block 1b + Companion W_ort (N, D*N): Exact 1.6 ms Ort histamine edges (nc == 4 & nc == 5 visual non-circadian)
    # Stored at dg_gaba gain in BOTH W_tri Block 1 (100% v1.2 backward compat!) AND W_ort (decoupled at runtime via ort_charge_ratio)
    m_ort = wo_k > 1e-6
    if np.any(m_ort):
        ort_rows = post_k[m_ort].astype(np.int32)
        ort_cols = col_k[m_ort].astype(np.int32)
        ort_vals = (wo_k[m_ort] * float(dg_gaba) * post_scale_ort_n[post_k[m_ort]] * s_gaba[m_ort]).astype(np.float32)
        rows_l.append(n + ort_rows)
        cols_l.append(ort_cols)
        vals_l.append(ort_vals)
        W_ort = sparse.csr_matrix((ort_vals, (ort_rows, ort_cols)), shape=(n, int(n_delay_bins) * n), dtype=np.float32)
        W_ort.sort_indices()
        W_ort.sum_duplicates()
    else:
        W_ort = sparse.csr_matrix((n, int(n_delay_bins) * n), dtype=np.float32)

    # Block 2: Inhibitory 12.0 ms GluCla
    m_glucl = wl_k > 1e-6
    if np.any(m_glucl):
        rows_l.append(2 * n + post_k[m_glucl])
        cols_l.append(col_k[m_glucl])
        vals_l.append(wl_k[m_glucl] * float(dg_glucl) * post_scale_glucl_n[post_k[m_glucl]] * s_glucl[m_glucl] * vnc_inh_mult[m_glucl])

    all_rows = np.concatenate(rows_l).astype(np.int32)
    all_cols = np.concatenate(cols_l).astype(np.int32)
    all_vals = np.concatenate(vals_l).astype(np.float32)

    W_tri = sparse.csr_matrix((all_vals, (all_rows, all_cols)), shape=(3 * n, int(n_delay_bins) * n))
    W_tri.sort_indices()
    W_tri.sum_duplicates()

    # nAChR-gated tonic premotor cholinergic synaptic background onto slow Ti_flex & slow Ti_ext MNs
    # (Azevedo 2020 eLife: slow Ti_flex ~20-30 Hz resting tone, slow Ti_ext ~5-12 Hz, inter/fast 0 Hz;
    #  scaled by per-MN g_tot and incoming cholinergic EM weight, multiplied by pharm_nachr_avail at runtime
    #  so 100% nAChR blockade collapses resting firing to 0 Hz!)
    g_tonic_ach = np.zeros(n, dtype=np.float32)
    ti_flex_code = MN_POOL_NAMES.index("Ti_flex")
    g_tot_bio = bio["g_ld"] + bio["g_ls"] + bio["g_lsoma"]
    is_acc_ti_flex = np.array(
        [("acc. ti" in str(t).lower()) or ("acc. ti" in str(m).lower()) for t, m in zip(tp, mt)],
        dtype=bool,
    )
    for pool_code, base_g_ns in ((ti_flex_code, 0.88), (ti_ext_code, 0.32)):
        m_slow_pool = (mn_leg_id >= 0) & (mn_pool_id == pool_code) & (mn_tier_id == 0) & (~is_acc_ti_flex)
        if np.any(m_slow_pool):
            ach_w = np.maximum(in_syn_ach_loc[m_slow_pool].astype(np.float32), 1.0)
            ach_ref = float(np.median(ach_w))
            scale_w = np.clip((ach_w / max(ach_ref, 1.0)) ** 0.15, 0.85, 1.20).astype(np.float32)
            g_rel = (g_tot_bio[m_slow_pool] / 1.412).astype(np.float32)
            g_tonic_ach[m_slow_pool] = base_g_ns * g_rel * scale_w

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

    # Keep un-normalized Dop2R DAN <-> DAN autoreceptor brake calibrated to strong w >= min_syn contacts
    dd5 = is_dan[pre_f] & is_dan[post_f] & (pre_f != post_f) & (wt_f >= float(min_syn))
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

    # Helper: order-independent canonical undirected edge pairs (u < v, unique, zero self-loops)
    def _canonical_undir_pairs(u_raw: np.ndarray, v_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(u_raw) == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
        ok = u_raw != v_raw
        if not np.any(ok):
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
        uu = np.minimum(u_raw[ok], v_raw[ok]).astype(np.int32)
        vv = np.maximum(u_raw[ok], v_raw[ok]).astype(np.int32)
        pairs_u = np.unique(np.stack([uu, vv], axis=1), axis=0)
        return pairs_u[:, 0], pairs_u[:, 1]

    # Heterotypic Inx6(DPM) <-> Inx7(APL) symmetric ohmic contact-verified coupling (Wu et al. 2011; 1,878/1,611 EM contacts!)
    is_dpm_n = tp == "DPM"
    is_apl_n = tp == "APL"
    m_dpm_apl = (
        ((is_dpm_n[pre_a] & is_apl_n[post_a]) | (is_apl_n[pre_a] & is_dpm_n[post_a]))
        & (side[pre_a] == side[post_a])
        & (wt_a >= 50.0)
    )
    if np.any(m_dpm_apl):
        u_da, v_da = _canonical_undir_pairs(pre_a[m_dpm_apl], post_a[m_dpm_apl])
        _add_ohmic(u_da, v_da, np.full(len(u_da), 0.65, dtype=np.float32), "d")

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

    # Expanded ShakB Gap-Junction Atlas:
    # 1) LPTC VS 9-cell azimuth chain + VSm (Haag & Borst 2004/2005; Cuntz 2007; Ammer 2022)
    #    Ordered by actual anatomical azimuthal centroid from incoming T4c/T4d/T5c/T5d (hex2; r=-0.90..-0.97 with Y),
    #    falling back to 3D arbor Y centroid if OL absent (NEVER raw NaN->999 hex1/bodyId order!).
    #    VS/VSm <-> V1 wired strictly from verified EM contact pairs (wt >= 5).
    explicit_lptc_pairs: set[tuple[int, int]] = set()
    lptc_chain_pairs = 0
    vs_ordered_by_side: dict[str, np.ndarray] = {}
    for sd in ("L", "R"):
        vs_sd = np.where((tp == "VS") & (side == sd))[0]
        if len(vs_sd) > 0:
            az_vals = np.where(
                np.isfinite(vs_t45_hex2[vs_sd]),
                vs_t45_hex2[vs_sd],
                np.where(np.isfinite(pos_um[vs_sd, 1]), -pos_um[vs_sd, 1], np.arange(len(vs_sd), dtype=np.float32)),
            )
            vs_ord = vs_sd[np.argsort(az_vals, kind="stable")]
            vs_ordered_by_side[sd] = vs_ord
            if len(vs_ord) >= 2:
                u_vs = vs_ord[:-1]
                v_vs = vs_ord[1:]
                # Dendritic (0.45 nS) + axonal/SIZ (0.20 nS) nearest-neighbor VS chain coupling -> CC ~ 0.15-0.22
                _add_ohmic(u_vs, v_vs, np.full(len(u_vs), 0.45, dtype=np.float32), "d")
                _add_ohmic(u_vs, v_vs, np.full(len(u_vs), 0.20, dtype=np.float32), "s")
                for a_i, b_i in zip(u_vs.tolist(), v_vs.tolist()):
                    explicit_lptc_pairs.add((min(a_i, b_i), max(a_i, b_i)))
                lptc_chain_pairs += len(u_vs)
            # Connect VSm cells to nearest-azimuth VS neighbor (guarded against NaN!)
            vsm_sd = np.where((tp == "VSm") & (side == sd))[0]
            if len(vsm_sd) > 0:
                u_m, v_m = [], []
                has_t45_vs = np.isfinite(vs_t45_hex1[vs_ord]) & np.isfinite(vs_t45_hex2[vs_ord])
                for vm in vsm_sd:
                    if np.isfinite(vs_t45_hex1[vm]) and np.isfinite(vs_t45_hex2[vm]) and np.any(has_t45_vs):
                        cand_vs = vs_ord[has_t45_vs]
                        dists = np.hypot(vs_t45_hex1[cand_vs] - vs_t45_hex1[vm], vs_t45_hex2[cand_vs] - vs_t45_hex2[vm])
                        nearest = int(cand_vs[int(np.argmin(dists))])
                    elif np.isfinite(pos_um[vm, 1]) and np.isfinite(pos_um[vm, 2]):
                        has_pos_vs = np.isfinite(pos_um[vs_ord, 1]) & np.isfinite(pos_um[vs_ord, 2])
                        if not np.any(has_pos_vs):
                            continue
                        cand_vs = vs_ord[has_pos_vs]
                        dists = np.hypot(pos_um[cand_vs, 1] - pos_um[vm, 1], pos_um[cand_vs, 2] - pos_um[vm, 2])
                        nearest = int(cand_vs[int(np.argmin(dists))])
                    else:
                        continue
                    u_m.append(int(vm))
                    v_m.append(nearest)
                    explicit_lptc_pairs.add((min(int(vm), nearest), max(int(vm), nearest)))
                if u_m:
                    _add_ohmic(np.array(u_m, dtype=np.int32), np.array(v_m, dtype=np.int32), np.full(len(u_m), 0.45, dtype=np.float32), "d")
                    _add_ohmic(np.array(u_m, dtype=np.int32), np.array(v_m, dtype=np.int32), np.full(len(u_m), 0.20, dtype=np.float32), "s")
                    lptc_chain_pairs += len(u_m)

        # HS <-> HS (0.22 nS), HSN/HSE <-> DCH/VCH (0.35 nS)
        hsn_sd = np.where((tp == "HSN") & (side == sd))[0]
        hse_sd = np.where((tp == "HSE") & (side == sd))[0]
        hss_sd = np.where((tp == "HSS") & (side == sd))[0]
        dch_sd = np.where((tp == "DCH") & (side == sd))[0]
        vch_sd = np.where((tp == "VCH") & (side == sd))[0]
        for grp_a, grp_b, g_val in (
            (hsn_sd, hse_sd, 0.22),
            (hse_sd, hss_sd, 0.22),
            (hsn_sd, dch_sd, 0.35),
            (hsn_sd, vch_sd, 0.35),
            (hse_sd, dch_sd, 0.35),
            (hse_sd, vch_sd, 0.35),
        ):
            if len(grp_a) > 0 and len(grp_b) > 0:
                uu = np.repeat(grp_a, len(grp_b)).astype(np.int32)
                vv = np.tile(grp_b, len(grp_a)).astype(np.int32)
                _add_ohmic(uu, vv, np.full(len(uu), g_val, dtype=np.float32), "d")
                for a_i, b_i in zip(uu.tolist(), vv.tolist()):
                    explicit_lptc_pairs.add((min(a_i, b_i), max(a_i, b_i)))
                lptc_chain_pairs += len(uu)
        # Contralateral H2 <-> HSE coupling (Farrow et al. 2005)
        contra = "R" if sd == "L" else "L"
        h2_sd = np.where((tp == "H2") & (side == sd))[0]
        hse_c = np.where((tp == "HSE") & (side == contra))[0]
        if len(h2_sd) > 0 and len(hse_c) > 0:
            uu = np.repeat(h2_sd, len(hse_c)).astype(np.int32)
            vv = np.tile(hse_c, len(h2_sd)).astype(np.int32)
            _add_ohmic(uu, vv, np.full(len(uu), 0.18, dtype=np.float32), "d")
            for a_i, b_i in zip(uu.tolist(), vv.tolist()):
                explicit_lptc_pairs.add((min(a_i, b_i), max(a_i, b_i)))
            lptc_chain_pairs += len(uu)

    # Wire VS/VSm <-> V1 strictly from verified EM VS/VSm <-> V1 contact pairs (wt >= 5, NOT vs_ord[:3]!)
    is_vs_vsm_n = np.isin(tp, ["VS", "VSm"])
    is_v1_n = tp == "V1"
    m_vs_v1 = (
        ((is_vs_vsm_n[pre_a] & is_v1_n[post_a]) | (is_v1_n[pre_a] & is_vs_vsm_n[post_a]))
        & (wt_a >= 5.0)
    )
    if np.any(m_vs_v1):
        u_v1, v_v1 = _canonical_undir_pairs(pre_a[m_vs_v1], post_a[m_vs_v1])
        keep_v1 = np.array([(int(a_i), int(b_i)) not in explicit_lptc_pairs for a_i, b_i in zip(u_v1, v_v1)], dtype=bool)
        if np.any(keep_v1):
            u_v1, v_v1 = u_v1[keep_v1], v_v1[keep_v1]
            _add_ohmic(u_v1, v_v1, np.full(len(u_v1), 0.25, dtype=np.float32), "d")
            for a_i, b_i in zip(u_v1.tolist(), v_v1.tolist()):
                explicit_lptc_pairs.add((int(a_i), int(b_i)))
            lptc_chain_pairs += len(u_v1)

    # Keep existing chemical-gated LPTC <-> LPTC pairs order-independently (canonicalized u < v, zero pre_f < post_f drops!)
    lptc_set = np.zeros(n, dtype=bool)
    lptc_set[atlas_arrays["idx_LPTC"]] = True
    m_lptc = lptc_set[pre_f] & lptc_set[post_f] & (pre_f != post_f)
    if np.any(m_lptc):
        pu_l, pv_l = _canonical_undir_pairs(pre_f[m_lptc], post_f[m_lptc])
        keep_cl = np.array([(int(a_i), int(b_i)) not in explicit_lptc_pairs for a_i, b_i in zip(pu_l, pv_l)], dtype=bool)
        if np.any(keep_cl):
            _add_ohmic(pu_l[keep_cl], pv_l[keep_cl], np.full(int(keep_cl.sum()), 0.15, dtype=np.float32), "d")

    # 2) T4/T5 Motion Columns (full_malecns): same-column (0.045 nS) + contact-verified w>=5 nearest-hex same-subtype (0.030 nS)
    t45_col_pairs = 0
    t45_subtypes = ("T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d")
    is_t45_sub = np.isin(tp, list(t45_subtypes))
    if np.any(is_t45_sub):
        same_col_set: set[tuple[int, int]] = set()
        t45_sc_u, t45_sc_v = [], []
        for sd in ("L", "R"):
            for subt in t45_subtypes:
                ii_t = np.where((tp == subt) & (side == sd) & np.isfinite(hex1) & np.isfinite(hex2))[0]
                if len(ii_t) < 2:
                    continue
                keys_t = np.rint(hex1[ii_t]).astype(np.int64) * 100 + np.rint(hex2[ii_t]).astype(np.int64)
                order_t = np.argsort(keys_t)
                ii_s = ii_t[order_t]
                ks_s = keys_t[order_t]
                splits = np.flatnonzero(np.diff(ks_s)) + 1
                for grp in np.split(ii_s, splits):
                    if len(grp) >= 2:
                        ia, ib = np.triu_indices(len(grp), k=1)
                        ua, vb = grp[ia], grp[ib]
                        t45_sc_u.append(ua)
                        t45_sc_v.append(vb)
                        for a_i, b_i in zip(ua.tolist(), vb.tolist()):
                            same_col_set.add((min(a_i, b_i), max(a_i, b_i)))
        if t45_sc_u:
            u_sc = np.concatenate(t45_sc_u).astype(np.int32)
            v_sc = np.concatenate(t45_sc_v).astype(np.int32)
            _add_ohmic(u_sc, v_sc, np.full(len(u_sc), 0.045, dtype=np.float32), "d")
            t45_col_pairs += len(u_sc)

        m_t45_c = (
            is_t45_sub[pre_f]
            & is_t45_sub[post_f]
            & (tp[pre_f] == tp[post_f])
            & (side[pre_f] == side[post_f])
            & (pre_f != post_f)
            & (wt_f >= 5.0)
        )
        if np.any(m_t45_c):
            pt_u = pre_f[m_t45_c]
            pt_v = post_f[m_t45_c]
            dh_t = np.hypot(hex1[pt_u] - hex1[pt_v], hex2[pt_u] - hex2[pt_v])
            near_t = dh_t <= 1.5
            if np.any(near_t):
                uu_n = np.minimum(pt_u[near_t], pt_v[near_t])
                vv_n = np.maximum(pt_u[near_t], pt_v[near_t])
                pairs_n = np.unique(np.stack([uu_n, vv_n], axis=1), axis=0)
                if same_col_set:
                    not_sc = np.array([(int(a_i), int(b_i)) not in same_col_set for a_i, b_i in pairs_n], dtype=bool)
                    pairs_n = pairs_n[not_sc]
                if len(pairs_n) > 0:
                    _add_ohmic(pairs_n[:, 0], pairs_n[:, 1], np.full(len(pairs_n), 0.030, dtype=np.float32), "d")
                    t45_col_pairs += len(pairs_n)

    # 3) Unverified EPG/ER gap junctions removed (no EM/electrophysiological evidence in adult Drosophila CX)
    cx_ring_pairs = 0

    # Dorsal Ocelli OCG01 <-> DNp20 (DNOVS1) / DNp22 (DNOVS2) ShakB gap junctions:
    # Gated strictly on actual MaleCNS EM contact pairs across BOTH hemispheres (preserving contralateral
    # OCG01b/d -> contra DNp20/22; removing fabricated DNp28 and non-contacted VS/VSm!).
    is_ocg01_n = np.array([t.startswith("OCG01") for t in tp], dtype=bool)
    is_dnovs_n = np.isin(tp, ["DNp20", "DNp22"])
    m_ocg_dn = (
        ((is_ocg01_n[pre_a] & is_dnovs_n[post_a]) | (is_dnovs_n[pre_a] & is_ocg01_n[post_a]))
        & (wt_a >= 5.0)
    )
    if np.any(m_ocg_dn):
        u_od, v_od = _canonical_undir_pairs(pre_a[m_ocg_dn], post_a[m_ocg_dn])
        _add_ohmic(u_od, v_od, np.full(len(u_od), 0.12, dtype=np.float32), "d")

    # Bilateral same-type DN <-> DN (order-independent canonicalized, strictly contralateral side[pre] != side[post]!)
    m_dndn = (
        is_dn[pre_f]
        & is_dn[post_f]
        & (pre_f != post_f)
        & (side[pre_f] != side[post_f])
        & (tp[pre_f] == tp[post_f])
        & (tp[pre_f] != "")
    )
    if np.any(m_dndn):
        u_dd, v_dd = _canonical_undir_pairs(pre_f[m_dndn], post_f[m_dndn])
        _add_ohmic(u_dd, v_dd, np.full(len(u_dd), 0.06, dtype=np.float32), "d")

    # 4) Fabricated 1,296 all-to-all intra-pool VNC Leg MN gap junctions removed
    vnc_leg_mn_pairs = 0

    # 5) VNC Asynchronous Flight DLMn (MN1-5) & DVMn weak ShakB desynchronizing gap junctions (0.045 nS, CC < 0.05; Hürkey et al. Nature 2023)
    #    DLMn coupled at "s" (SIZ) for AHP splay desynchronization!
    vnc_dlmn_pairs = 0
    vnc_dvmn_pairs = 0
    for sd in ("L", "R"):
        dlm_sd = atlas_arrays.get(f"idx_DLMn_{sd}", np.zeros(0, dtype=np.int32))
        if len(dlm_sd) >= 2:
            ia, ib = np.triu_indices(len(dlm_sd), k=1)
            _add_ohmic(dlm_sd[ia], dlm_sd[ib], np.full(len(ia), 0.045, dtype=np.float32), "s")
            vnc_dlmn_pairs += len(ia)
        dvm_sd = atlas_arrays.get(f"idx_DVMn_{sd}", np.zeros(0, dtype=np.int32))
        if len(dvm_sd) >= 2:
            ia, ib = np.triu_indices(len(dvm_sd), k=1)
            _add_ohmic(dvm_sd[ia], dvm_sd[ib], np.full(len(ia), 0.045, dtype=np.float32), "d")
            vnc_dvmn_pairs += len(ia)

    # Giant Fiber circuit (rectifying ShakB(N+16)/(L) + contact-verified ohmic GFC; direct GF-GF 0.40 nS removed!)
    gf_bool = np.zeros(n, dtype=bool)
    gf_bool[gf_idxs] = True
    # Keep JO-A -> GF only (LC4 and LPLC2 removed from rectifying gap junctions!)
    joa_bool = np.zeros(n, dtype=bool)
    joa_bool[atlas_arrays["idx_JO_A"]] = True
    m_to_gf = joa_bool[pre_a] & gf_bool[post_a] & (wt_a >= 2.0)
    if np.any(m_to_gf):
        pairs = np.unique(np.stack([pre_a[m_to_gf], post_a[m_to_gf]], axis=1), axis=0)
        _add_rect(pairs[:, 0], pairs[:, 1], 0.015, 0.12, 1)

    # JO-A <-> AMMC_A1 strictly from contact-verified EM pairs (wt >= 2, canonicalized)
    ammc_bool = np.zeros(n, dtype=bool)
    ammc_bool[atlas_arrays["idx_AMMC_A1"]] = True
    m_joa_ammc = (
        ((joa_bool[pre_a] & ammc_bool[post_a]) | (ammc_bool[pre_a] & joa_bool[post_a]))
        & (wt_a >= 2.0)
    )
    if np.any(m_joa_ammc):
        pairs_ja = np.unique(
            np.stack(
                [
                    np.where(joa_bool[pre_a[m_joa_ammc]], pre_a[m_joa_ammc], post_a[m_joa_ammc]),
                    np.where(joa_bool[pre_a[m_joa_ammc]], post_a[m_joa_ammc], pre_a[m_joa_ammc]),
                ],
                axis=1,
            ),
            axis=0,
        )
        _add_rect(pairs_ja[:, 0], pairs_ja[:, 1], 0.010, 0.06, 1)

    # GFC <-> GF strictly from contact-verified EM pairs (wt >= 5, removes zero-contact GFC1!)
    gfc_bool = np.zeros(n, dtype=bool)
    gfc_bool[atlas_arrays["idx_GFC1_4"]] = True
    m_gfc_gf = (
        ((gf_bool[pre_a] & gfc_bool[post_a]) | (gfc_bool[pre_a] & gf_bool[post_a]))
        & (wt_a >= 5.0)
    )
    if np.any(m_gfc_gf):
        u_gg, v_gg = _canonical_undir_pairs(pre_a[m_gfc_gf], post_a[m_gfc_gf])
        _add_ohmic(u_gg, v_gg, np.full(len(u_gg), 0.25, dtype=np.float32), "s")

    for sd in ("L", "R"):
        gf_s = atlas_arrays[f"idx_DNp01_GF_{sd}"]
        if len(gf_s) == 0:
            continue
        t_s = atlas_arrays[f"idx_TTMn_{sd}"]
        p_s = atlas_arrays[f"idx_PSI_{sd}"]
        if len(t_s):
            _add_rect(np.repeat(gf_s, len(t_s)), np.tile(t_s, len(gf_s)), 0.30, 8.50, 0)
        if len(p_s):
            _add_rect(np.repeat(gf_s, len(p_s)), np.tile(p_s, len(gf_s)), 0.20, 4.20, 0)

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
        # Robust 99th-percentile scaling prevents single hyper-innervated hubs (e.g. ExR1) from compressing GPCR weights
        scale_ref = float(np.percentile(tgt_syn[nz], 99.0)) if len(nz) >= 20 else float(np.max(tgt_syn[nz]))
        w_norm = np.clip(tgt_syn[nz] / (max(scale_ref, 1.0) + 1e-6), 0.0, 1.0).astype(np.float32)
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
        "weak_edge_rescue": np.array([1 if weak_edge_rescue else 0], dtype=np.uint8),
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
        "soma_neuromere": soma_neuromere,
        "hex1": hex1,
        "hex2": hex2,
        "pr_subtype": pr_subtype,
        "in_syn": in_syn_local,
        "in_syn_ach": in_syn_ach_loc,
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
        # v1.3.0 (SCHEMA v4) Para splice isoforms, fast/slow nAChR kinetics, polyadic ultrastructure, minis & per-NT conservation
        "f_ach_slow": bio["f_ach_slow"], "ca_frac_ach": bio["ca_frac_ach"],
        "para_isoform_id": bio["para_isoform_id"],
        "para_dv_m_mv": bio["para_dv_m_mv"], "para_dv_h_mv": bio["para_dv_h_mv"],
        "para_tau_scale": bio["para_tau_scale"], "para_exon_l_frac": bio["para_exon_l_frac"],
        "para_f_nar": bio["para_f_nar"],
        "n_tbars": n_tbars_loc.astype(np.float32),
        "n_post_psd": n_post_psd_loc.astype(np.float32),
        "poly_fanout": poly_fanout_loc.astype(np.float32),
        "m_eff_tbar": m_eff_tbar_loc.astype(np.float32),
        "mini_rate_ach_ms": mini_rate_ach_ms,
        "mini_rate_gaba_ms": mini_rate_gaba_ms,
        "mini_rate_glucl_ms": mini_rate_glucl_ms,
        "q_mini_ach": q_mini_ach,
        "q_mini_gaba": q_mini_gaba,
        "q_mini_glucl": q_mini_glucl,
        "kappa_cons_exc": kappa_cons_exc,
        "kappa_cons_gaba": kappa_cons_gaba,
        "kappa_cons_glucl": kappa_cons_glucl,
        "tau_gaba_vec": bio["tau_gaba_vec"],
        "is_primary_sensory": bio["is_primary_sensory"],
        "is_spiking": bio["is_spiking"], "is_graded": bio["is_graded"],
        "grade_v_half": bio["grade_v_half"], "grade_k_slope": bio["grade_k_slope"],
        "grade_gain": bio["grade_gain"], "grade_r_rest": bio["grade_r_rest"],
        "g_tonic": g_tonic,
        "g_tonic_ach": g_tonic_ach,
        "u_stp_0": u_stp_0, "tau_rec_stp": tau_rec_stp, "tau_fac_stp": tau_fac_stp,
        # Unified (3N, D*N) CSR + Companion 1.6 ms Ort histamine (N, D*N) CSR
        "w_tri_indptr": W_tri.indptr.astype(np.int32),
        "w_tri_indices": W_tri.indices.astype(np.int32),
        "w_tri_data": W_tri.data.astype(np.float32),
        "w_ort_indptr": W_ort.indptr.astype(np.int32),
        "w_ort_indices": W_ort.indices.astype(np.int32),
        "w_ort_data": W_ort.data.astype(np.float32),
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
    valid_tbar_m = n_tbars_loc > 0.0
    median_poly_fanout = float(np.median(poly_fanout_loc[valid_tbar_m])) if np.any(valid_tbar_m) else 6.9105
    atlas: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "weak_edge_rescue_policy": "P5+" if weak_edge_rescue else "none",
        "preset": preset,
        "specimen": "Janelia MaleCNS v1.0 (male-cns:v1.0)",
        "num_neurons": int(n),
        "w_tri_shape": [3 * n, int(n_delay_bins) * n],
        "w_tri_nnz": int(W_tri.nnz),
        "w_ort_nnz": int(W_ort.nnz),
        "median_poly_fanout": round(median_poly_fanout, 4),
        "ei_conservation_log_mae": round(ei_conservation_log_mae, 5),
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
            "lptc_chain_pairs": int(lptc_chain_pairs),
            "t45_col_pairs": int(t45_col_pairs),
            "cx_ring_pairs": int(cx_ring_pairs),
            "vnc_leg_mn_pairs": int(vnc_leg_mn_pairs),
            "vnc_dlmn_pairs": int(vnc_dlmn_pairs),
            "vnc_dvmn_pairs": int(vnc_dvmn_pairs),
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
    weak_edge_rescue: bool = True,
    force_rebuild: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load (or compile & cache) fast `.npz` tables and atlas JSON for `preset`."""
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Expected one of {VALID_PRESETS}")

    d = resolve_data_dir(data_dir)
    cache_npz, atlas_json = preset_cache_paths(preset, d)

    if (not force_rebuild) and cache_npz.exists() and atlas_json.exists():
        with np.load(str(cache_npz), allow_pickle=False) as npz:
            tables = {k: npz[k] for k in npz.files}
        if (
            int(tables.get("schema_version", np.array([0]))[0]) == CACHE_SCHEMA_VERSION
            and int(tables.get("n_delay_bins", np.array([0]))[0]) == int(n_delay_bins)
            and int(tables.get("min_syn", np.array([0]))[0]) == int(min_syn)
            and int(tables.get("weak_edge_rescue", np.array([2]))[0]) == (1 if weak_edge_rescue else 0)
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
        weak_edge_rescue=weak_edge_rescue,
    )


def build_all_presets(
    data_dir: Path | str | None = None,
    *,
    presets: tuple[PresetName, ...] = VALID_PRESETS,
    min_syn: int = 5,
    n_delay_bins: int = 8,
    weak_edge_rescue: bool = True,
    force_rebuild: bool = False,
    quiet: bool = False,
) -> dict[str, dict[str, Any]]:
    """Compile and cache all requested presets from a single raw MaleCNS load."""
    d = resolve_data_dir(data_dir)
    to_build: list[PresetName] = []
    atlases: dict[str, dict[str, Any]] = {}
    want_policy = "P5+" if weak_edge_rescue else "none"

    for p in presets:
        npz_p, json_p = preset_cache_paths(p, d)
        if (not force_rebuild) and npz_p.exists() and json_p.exists():
            with open(json_p, "r", encoding="utf-8") as f:
                a = json.load(f)
            if (
                int(a.get("schema_version", 0)) == CACHE_SCHEMA_VERSION
                and a.get("weak_edge_rescue_policy", "") == want_policy
            ):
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
                min_syn=min_syn, n_delay_bins=n_delay_bins, weak_edge_rescue=weak_edge_rescue,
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
        description="Download Janelia MaleCNS v1.0 connectome tables and compile FlyNet v1.5 presets.",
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
