"""Janelia MaleCNS v1.0 3D SWC Hub Skeleton & Whole-CNS ROI Multi-Branch Dendrite Compiler.

Downloads and compiles real 3D biophysical hierarchical 2-level (`B = 8`) multi-branch
dendritic geometry across all 164,587 traced neurons of the Janelia MaleCNS v1.0 connectome:

  A. Whole-CNS body synaptic/arbor statistics (`body-stats-male-cns-v1.0-minconf-0.5.feather`)
     combined with all 25.56M directed EM synaptic edges (`connectome-weights`) to
     parameterize neuropil-stratified 2-level (`4P + 4D` default; optional `2P + 6D`)
     dendritic arbors for all non-SWC neurons.
  B. Real 3D `.swc` micron-scale skeletons from Janelia DVID public GCS exports for
     all 2,998 major CNS integrator hubs on disk (union of hub selection + `swc_hubs/*.swc`):
       - All 1,314 Descending Neurons (`superclass == "descending_neuron"`)
       - All 97 Mushroom Body Output Neurons (`MBON*`)
       - All 387 6-leg Motor Neurons (`mn_leg_id >= 0`) + `MN9` + `TTMn`
       - Central Complex & steering hubs (`EPG`, `Delta7`, `PEN`, `PFL1/2/3`,
         `ER*`, `ExR*`, top 250 `LAL*`, `pC1*`, `pIP10`, `aPN1`)
       - Representative ~300 `VPN` & `T4/T5` visual motion neurons
  C. Strahler-order subtree decomposition, MaleCNS 32-voxel twig quantization correction
     (`0.256 -> 0.16 um`), passive soma-bulb downweighting without clipping thick `DNp01`
     trunks, and un-overdivided 2-level Rall cylindrical cable reduction
     (`R_i = 150 Ohm*cm`, `R_m = 20 kOhm*cm^2`, `C_m = 1.0 uF/cm^2`, `8 nm -> um`)
     producing compact compressed Schema v2 `.npz` caches for all 3 FlyNet presets:
       - `data/malecns_v1/flynet_3d_dendrites_lite_6k.npz`
       - `data/malecns_v1/flynet_3d_dendrites_fast_75k.npz`
       - `data/malecns_v1/flynet_3d_dendrites_full_malecns.npz`

Canonical `B = 8` Hierarchical `4P + 4D` Tree (`branch_parent_id = [-1,-1,-1,-1, 0,1,2,3]`):
  - Level 1 Proximal Shafts (`b = 0..3`, attached to primary neurite trunk `V_d`):
      0 = Visual_Prox, 1 = MB_AL_CX_Prox, 2 = Aud_SEZ_LAL_Prox, 3 = VNC_AN_Prox
  - Level 2 Distal Tufts (`b = 4..7`, child `p + 4` attached to proximal parent `p`):
      4 = Visual_Dist, 5 = MB_AL_CX_Dist, 6 = Aud_SEZ_LAL_Dist, 7 = VNC_AN_Dist
  - Presynaptic canonical pathway assignment (`pre_branch_id` / `pre_to_branch_id` in `0..3`):
      0 = Visual, 1 = MB/AL/CX, 2 = Aud/SEZ/LAL, 3 = VNC/AN

CLI usage:
    python -m flynet.data.dendrite_builder --all
    python -m flynet.data.dendrite_builder --download-stats --download-swc --build
    python -m flynet.data.dendrite_builder --build --topology 4p4d
"""
from __future__ import annotations

import argparse
import concurrent.futures
import heapq
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from flynet.data.loader import (
    MALECNS_FILES,
    VALID_PRESETS,
    preset_cache_paths,
    resolve_data_dir,
)
from flynet.types import PresetName

# ---------------------------------------------------------------------------
# Public Janelia MaleCNS v1.0 GCS Endpoints & Biophysical Cable Constants
# ---------------------------------------------------------------------------
BODY_STATS_FILENAME: Final[str] = "body-stats-male-cns-v1.0-minconf-0.5.feather"
BODY_STATS_URL: Final[str] = (
    "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/"
    f"flat-connectome/{BODY_STATS_FILENAME}"
)
SWC_URL_TEMPLATE: Final[str] = (
    "https://storage.googleapis.com/flyem-male-cns/v1.0/database/dvid-exports/"
    "api/node/:v1.0/segmentation_skeletons/key/{body_id}_swc"
)

DENDRITE_CACHE_SCHEMA_VERSION: Final[int] = 2
NUM_PATHWAYS: Final[int] = 4
NUM_BRANCHES: Final[int] = 8
DEFAULT_TOPOLOGY: Final[str] = "4p4d"
VALID_TOPOLOGIES: Final[tuple[str, ...]] = ("4p4d", "2p6d")

BRANCH_PARENT_ID_4P4D: Final[tuple[int, ...]] = (-1, -1, -1, -1, 0, 1, 2, 3)
BRANCH_PARENT_ID_2P6D: Final[tuple[int, ...]] = (-1, -1, 0, 0, 0, 1, 1, 1)

PATHWAY_NAMES: Final[tuple[str, ...]] = (
    "Visual_OL_AOTU_SLP",          # 0
    "Memory_Olfactory_MB_AL_LH",   # 1
    "Auditory_Mech_AMMC_WED_SEZ",  # 2
    "Ascending_Proprio_VNC_AN",    # 3
)

BRANCH_NAMES_4P4D: Final[tuple[str, ...]] = (
    "Visual_Prox",       # 0 (P0 -> Trunk)
    "MB_AL_CX_Prox",     # 1 (P1 -> Trunk)
    "Aud_SEZ_LAL_Prox",  # 2 (P2 -> Trunk)
    "VNC_AN_Prox",       # 3 (P3 -> Trunk)
    "Visual_Dist",       # 4 (D0 -> P0)
    "MB_AL_CX_Dist",     # 5 (D1 -> P1)
    "Aud_SEZ_LAL_Dist",  # 6 (D2 -> P2)
    "VNC_AN_Dist",       # 7 (D3 -> P3)
)

BRANCH_NAMES_2P6D: Final[tuple[str, ...]] = (
    "Sensory_MB_Prox",     # 0 (P0 -> Trunk)
    "Motor_VNC_SEZ_Prox",  # 1 (P1 -> Trunk)
    "Visual_Dist_A",       # 2 (D0 -> P0)
    "MB_AL_CX_Dist_B",     # 3 (D1 -> P0)
    "Sensory_Dist_C",      # 4 (D2 -> P0)
    "Aud_SEZ_LAL_Dist_A",  # 5 (D3 -> P1)
    "VNC_AN_Dist_B",       # 6 (D4 -> P1)
    "Motor_Dist_C",        # 7 (D5 -> P1)
)

BRANCH_NAMES: Final[tuple[str, ...]] = BRANCH_NAMES_4P4D

# MaleCNS v1.0 isotropic 8 nm voxels -> micrometers (um)
VOXEL_TO_UM: Final[float] = 0.008

# Cytoplasmic axial resistivity R_i = 150 Ohm*cm = 1.5e-3 GOhm*um
R_I_OHM_CM: Final[float] = 150.0
R_I_GOHM_UM: Final[float] = R_I_OHM_CM * 1e-5  # 150 * 1e4 Ohm*um * 1e-9 GOhm/Ohm = 1.5e-3 GOhm*um

# Specific membrane resistivity R_m = 20 kOhm*cm^2 = 2.0e3 GOhm*um^2
R_M_KOHM_CM2: Final[float] = 20.0
R_M_GOHM_UM2: Final[float] = R_M_KOHM_CM2 * 1e2

# Specific membrane capacitance C_m = 1.0 uF/cm^2 = 0.01 pF/um^2
C_M_UF_PER_CM2: Final[float] = 1.0
C_M_PF_PER_UM2: Final[float] = C_M_UF_PER_CM2 * 0.01

# MaleCNS 32-voxel quantization artifact correction (32 * 0.008 = 0.256 um -> 0.16 um true twig radius)
MALECNS_QUANT_RADIUS_UM: Final[float] = 0.256
MALECNS_QUANT_TOL_UM: Final[float] = 0.015
TERMINAL_TWIG_RADIUS_UM: Final[float] = 0.16
SOMA_BULB_RADIUS_UM: Final[float] = 1.85

# Radial proximal (0..35%) vs distal (35..100%) capacitance partition & impedance tapering
PROXIMAL_AREA_FRAC: Final[float] = 0.35
DISTAL_AREA_FRAC: Final[float] = 0.65
DIST_PARALLEL_DIVISOR: Final[float] = 1.25
DIST_FALLBACK_TAPER_RATIO: Final[float] = 0.42

# Physical bounds for parsed cylindrical SWC segments & reduced branch parameters
MIN_RADIUS_UM: Final[float] = 0.08
MAX_RADIUS_UM: Final[float] = 10.0
MIN_BRANCH_CAP_FRAC: Final[float] = 0.025
MIN_BRANCH_CAP_FRAC_4B: Final[float] = 0.06
MIN_G_AX_PROX_NS: Final[float] = 0.25
MAX_G_AX_PROX_NS: Final[float] = 12.0
MIN_G_AX_DIST_NS: Final[float] = 0.12
MAX_G_AX_DIST_NS: Final[float] = 5.5
MIN_G_AX_NS: Final[float] = 0.12
MAX_G_AX_NS: Final[float] = 12.0


def branch_parent_id_for_topology(topology: str = DEFAULT_TOPOLOGY) -> np.ndarray:
    """Return `int8 (8,)` parent-index map (`-1` attaches to primary trunk `V_d`)."""
    topo = str(topology).lower()
    if topo == "4p4d":
        return np.asarray(BRANCH_PARENT_ID_4P4D, dtype=np.int8)
    if topo == "2p6d":
        return np.asarray(BRANCH_PARENT_ID_2P6D, dtype=np.int8)
    raise ValueError(f"Unsupported dendrite topology '{topology}'; expected one of {VALID_TOPOLOGIES}")


def branch_names_for_topology(topology: str = DEFAULT_TOPOLOGY) -> tuple[str, ...]:
    """Return canonical compartment names for `topology` (`4p4d` or `2p6d`)."""
    topo = str(topology).lower()
    if topo == "4p4d":
        return BRANCH_NAMES_4P4D
    if topo == "2p6d":
        return BRANCH_NAMES_2P6D
    raise ValueError(f"Unsupported dendrite topology '{topology}'; expected one of {VALID_TOPOLOGIES}")


def _normalize_cap_frac_with_floor(
    arr: np.ndarray,
    min_frac: float = MIN_BRANCH_CAP_FRAC,
) -> np.ndarray:
    """Normalize positive branch capacitance weights along the last axis so every entry
    satisfies `f >= min_frac` and every row sums exactly to `1.0` (waterfilling projection).
    """
    x = np.asarray(arr, dtype=np.float64)
    was_1d = x.ndim == 1
    if was_1d:
        x = x[None, :]
    n_rows, n_cols = x.shape
    eff_floor = min(float(min_frac), 0.99 / max(1, n_cols))

    # Replace any non-finite or negative entries with uniform mass
    x = np.where(np.isfinite(x) & (x > 0.0), x, 0.0)
    row_sums = np.sum(x, axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 1e-12
    if np.any(zero_rows):
        x[zero_rows] = 1.0
        row_sums = np.sum(x, axis=1, keepdims=True)
    f = x / row_sums

    # Exact simplex projection with lower bound `eff_floor`: converges in <= n_cols steps
    pinned = np.zeros_like(f, dtype=bool)
    for _ in range(n_cols):
        below = (~pinned) & (f < eff_floor)
        if not np.any(below):
            break
        pinned |= below
        f[pinned] = eff_floor
        n_pin = np.sum(pinned, axis=1, keepdims=True)
        rem_mass = np.maximum(1.0 - n_pin * eff_floor, 0.0)
        free_sum = np.sum(np.where(pinned, 0.0, f), axis=1, keepdims=True)
        free_ok = (~pinned) & (free_sum > 1e-12)
        f = np.where(free_ok, f * (rem_mass / np.where(free_sum > 1e-12, free_sum, 1.0)), f)

    # Final exact row renormalization
    f = np.maximum(f, eff_floor)
    f = f / np.sum(f, axis=1, keepdims=True)
    return f[0] if was_1d else f


def discover_available_swc_paths(
    swc_dir: Path,
    full_body_ids: np.ndarray,
    hub_bids: np.ndarray | None = None,
) -> list[tuple[int, Path]]:
    """Return sorted `(body_id, path)` pairs for EVERY valid `.swc` skeleton on disk.

    Fixes the v1.2 dropped-21-SWC bug by globbing ALL `swc_dir.glob("*.swc")`, unioning
    their integer stems with `hub_bids`, and intersecting with `full_body_ids` so all
    `2,998 / 2,998` real skeletons are parsed and cached.
    """
    valid_bids = set(int(b) for b in full_body_ids)
    discovered: dict[int, Path] = {}

    if swc_dir.exists():
        for p in swc_dir.glob("*.swc"):
            try:
                bid = int(p.stem)
            except ValueError:
                continue
            if bid in valid_bids and p.is_file() and p.stat().st_size > 32:
                discovered[bid] = p

    if hub_bids is not None:
        for raw_bid in hub_bids:
            bid = int(raw_bid)
            if bid in discovered or bid not in valid_bids:
                continue
            p = swc_dir / f"{bid}.swc"
            if p.is_file() and p.stat().st_size > 32:
                discovered[bid] = p

    return [(bid, discovered[bid]) for bid in sorted(discovered)]


def dendrite_cache_path(preset: PresetName, data_dir: Path | str | None = None) -> Path:
    """Return path to compiled 3D dendritic cable cache `.npz` for `preset`."""
    d = resolve_data_dir(data_dir)
    return d / f"flynet_3d_dendrites_{preset}.npz"


# ---------------------------------------------------------------------------
# A. Streamed Resumable Downloader for Whole-CNS `body-stats` Feather
# ---------------------------------------------------------------------------
def download_body_stats(
    data_dir: Path | str | None = None,
    *,
    force: bool = False,
    quiet: bool = False,
    chunk_bytes: int = 4 << 20,
) -> Path:
    """Download `body-stats-male-cns-v1.0-minconf-0.5.feather` with resume & skip."""
    dest_dir = resolve_data_dir(data_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / BODY_STATS_FILENAME

    if out_path.exists() and not force and out_path.stat().st_size > 100_000_000:
        if not quiet:
            mb = out_path.stat().st_size / (1024 * 1024)
            print(f"[flynet.dendrites] body-stats exists ({mb:.1f} MB): {out_path}")
        return out_path

    part_path = dest_dir / f"{BODY_STATS_FILENAME}.part"
    existing_bytes = part_path.stat().st_size if (part_path.exists() and not force) else 0

    headers = {"User-Agent": "FlyNet/1.0"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"
        if not quiet:
            print(
                f"[flynet.dendrites] Resuming {BODY_STATS_FILENAME} from "
                f"{existing_bytes / (1024 * 1024):.1f} MB..."
            )
    elif not quiet:
        print(f"[flynet.dendrites] Downloading {BODY_STATS_FILENAME} from Janelia GCS...")

    req = urllib.request.Request(BODY_STATS_URL, headers=headers)
    t0 = time.perf_counter()
    try:
        resp = urllib.request.urlopen(req, timeout=180)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing_bytes > 0:
            part_path.replace(out_path)
            return out_path
        raise

    with resp:
        is_partial = getattr(resp, "status", 200) == 206
        content_len = int(resp.headers.get("Content-Length", "0") or "0")
        total = (existing_bytes + content_len) if is_partial else content_len
        mode = "ab" if is_partial else "wb"
        done = existing_bytes if is_partial else 0
        last_pct = int(100 * done / total) - 10 if total > 0 else -10

        with open(part_path, mode) as f:
            while True:
                chunk = resp.read(chunk_bytes)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if not quiet and total > 0:
                    pct = int(100 * done / total)
                    if pct >= last_pct + 10:
                        last_pct = pct
                        dt = max(1e-3, time.perf_counter() - t0)
                        rate = ((done - (existing_bytes if is_partial else 0)) / (1024 * 1024)) / dt
                        print(
                            f"  ... {pct:3d}% ({done / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB, "
                            f"{rate:.1f} MB/s)",
                            flush=True,
                        )

    part_path.replace(out_path)
    if not quiet:
        dt = time.perf_counter() - t0
        print(f"[flynet.dendrites] Saved {out_path} in {dt:.1f}s")
    return out_path


# ---------------------------------------------------------------------------
# B. Major Integrator Hub Selection & 32-Thread `.swc` Skeleton Downloader
# ---------------------------------------------------------------------------
def select_swc_hub_body_ids(
    full_tables: dict[str, np.ndarray],
    lite_body_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Select the ~2,900-3,000 major CNS integrator hubs for real 3D `.swc` download.

    Includes:
      - All 1,314 Descending Neurons (`superclass == "descending_neuron"`)
      - All 97 Mushroom Body Output Neurons (`MBON*`)
      - All 387 6-Leg Motor Neurons (`mn_leg_id >= 0`) + `MN9` + `TTMn`
      - Central Complex & steering hubs (`EPG`, `Delta7`, `PEN`, `PFL1/2/3`,
        `ER*`, `ExR*`, top 250 `LAL*`, `pC1*`, `pIP10`, `aPN1`)
      - Representative ~300 `VPN` (prioritizing `lite_6k` VPNs) & `T4/T5` motion neurons
    """
    body_ids = full_tables["body_ids"].astype(np.int64)
    sc = full_tables["superclasses"].astype(str)
    tp = full_tables["cell_types"].astype(str)
    fw = full_tables["flywire_types"].astype(str)
    sides = full_tables["sides"].astype(str)
    mn_leg = full_tables["mn_leg_id"]
    tot_syn = (full_tables["in_syn"].astype(np.float64) + full_tables["out_syn"].astype(np.float64))
    n = len(body_ids)

    lite_set = set(int(b) for b in lite_body_ids) if lite_body_ids is not None else set()
    in_lite = np.array([int(b) in lite_set for b in body_ids], dtype=bool)

    m_dn = sc == "descending_neuron"
    m_mbon = np.array([t.startswith("MBON") for t in tp], dtype=bool)
    m_mn6 = mn_leg >= 0
    m_mn_extra = (tp == "MN9") | (tp == "TTMn") | (tp == "STTMm")
    m_cx_steer = np.array(
        [
            t.startswith(("EPG", "Delta7", "PEN", "PFL1", "PFL2", "PFL3", "ExR", "pC1"))
            or (len(t) >= 3 and t[:2] == "ER" and t[2].isdigit())
            or t in ("pIP10", "aPN1")
            or f.startswith("pC1")
            or f in ("pIP10", "aPN1")
            for t, f in zip(tp, fw)
        ],
        dtype=bool,
    )

    # Top 250 LAL* neurons (prioritizing those present in lite_6k, then by total synapses)
    m_lal_all = np.array([t.startswith("LAL") for t in tp], dtype=bool)
    lal_idx = np.where(m_lal_all)[0]
    lal_score = tot_syn[lal_idx] + np.where(in_lite[lal_idx], 1e9, 0.0)
    top_lal = lal_idx[np.argsort(-lal_score)[: min(250, len(lal_idx))]]
    m_lal = np.zeros(n, dtype=bool)
    m_lal[top_lal] = True

    # Representative ~220 VPNs (key motion/looming/object VPNs, prioritizing lite_6k)
    m_vpn_all = sc == "visual_projection"
    vpn_idx = np.where(m_vpn_all)[0]
    key_vpn_pref = ("LC4", "LPLC2", "LPLC1", "LLPC1", "LC10", "MeTu", "VS", "HS", "H1", "H2", "LPT")
    is_key_vpn = np.array([tp[i].startswith(key_vpn_pref) for i in vpn_idx], dtype=bool)
    vpn_score = (
        tot_syn[vpn_idx]
        + np.where(in_lite[vpn_idx], 1e8, 0.0)
        + np.where(is_key_vpn, 5e7, 0.0)
    )
    top_vpn = vpn_idx[np.argsort(-vpn_score)[: min(220, len(vpn_idx))]]
    m_vpn = np.zeros(n, dtype=bool)
    m_vpn[top_vpn] = True

    # Representative ~80 T4/T5 motion detectors stratified across T4a-d / T5a-d and L/R
    m_t45 = np.zeros(n, dtype=bool)
    t45_subtypes = ("T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d")
    for st in t45_subtypes:
        for sd in ("L", "R"):
            cand = np.where((tp == st) & (sides == sd))[0]
            if len(cand) > 0:
                best = cand[np.argsort(-tot_syn[cand])[: min(5, len(cand))]]
                m_t45[best] = True

    keep = m_dn | m_mbon | m_mn6 | m_mn_extra | m_cx_steer | m_lal | m_vpn | m_t45
    selected_bids = np.sort(body_ids[keep])

    counts = {
        "DN": int(m_dn.sum()),
        "MBON": int(m_mbon.sum()),
        "MN_6leg": int(m_mn6.sum()),
        "MN9_TTMn": int(m_mn_extra.sum()),
        "CX_steering_pC1_aPN1": int(m_cx_steer.sum()),
        "LAL_top250": int(m_lal.sum()),
        "VPN_rep": int(m_vpn.sum()),
        "T4_T5_rep": int(m_t45.sum()),
        "total_unique_hubs": int(len(selected_bids)),
    }
    return selected_bids, counts


def download_swc_hubs(
    body_ids: np.ndarray,
    data_dir: Path | str | None = None,
    *,
    max_workers: int = 32,
    force: bool = False,
    quiet: bool = False,
) -> dict[str, int]:
    """Download real 3D `.swc` hub skeletons from Janelia DVID GCS via 32 threads."""
    dest_dir = resolve_data_dir(data_dir) / "swc_hubs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    missing_log_path = dest_dir / "_missing_404.json"

    known_missing: set[int] = set()
    if (not force) and missing_log_path.exists():
        try:
            known_missing = set(int(x) for x in json.loads(missing_log_path.read_text(encoding="utf-8")))
        except Exception:
            known_missing = set()

    to_fetch: list[int] = []
    n_existing = 0
    n_skipped_404 = 0
    for bid in body_ids:
        b = int(bid)
        p = dest_dir / f"{b}.swc"
        if (not force) and p.exists() and p.stat().st_size > 32:
            n_existing += 1
        elif (not force) and b in known_missing:
            n_skipped_404 += 1
        else:
            to_fetch.append(b)

    if not quiet:
        print(
            f"[flynet.dendrites] SWC hubs: {len(body_ids)} targeted "
            f"({n_existing} cached, {n_skipped_404} known-404, {len(to_fetch)} to download)"
        )

    if not to_fetch:
        return {
            "targeted": int(len(body_ids)),
            "cached": n_existing,
            "downloaded": 0,
            "missing_404": n_skipped_404,
            "errors": 0,
        }

    def _fetch_one(bid: int) -> tuple[int, str]:
        url = SWC_URL_TEMPLATE.format(body_id=bid)
        out_p = dest_dir / f"{bid}.swc"
        last_err = ""
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "FlyNet/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw = resp.read()
                if len(raw) < 20:
                    return bid, "empty"
                tmp_p = dest_dir / f"{bid}.swc.part"
                tmp_p.write_bytes(raw)
                tmp_p.replace(out_p)
                return bid, "ok"
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return bid, "404"
                last_err = f"http_{exc.code}"
                time.sleep(0.25 * (attempt + 1))
            except Exception as exc:
                last_err = type(exc).__name__
                time.sleep(0.25 * (attempt + 1))
        return bid, f"err:{last_err}"

    t0 = time.perf_counter()
    n_ok = 0
    n_404 = 0
    n_err = 0
    new_missing: list[int] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, bid) for bid in to_fetch]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            bid, status = fut.result()
            if status == "ok":
                n_ok += 1
            elif status in ("404", "empty"):
                n_404 += 1
                new_missing.append(bid)
            else:
                n_err += 1
            if (not quiet) and (idx % 500 == 0 or idx == len(to_fetch)):
                dt = max(1e-3, time.perf_counter() - t0)
                print(
                    f"  ... SWC {idx}/{len(to_fetch)} "
                    f"(ok={n_ok}, 404={n_404}, err={n_err}, {idx / dt:.1f} files/s)",
                    flush=True,
                )

    if new_missing:
        known_missing.update(new_missing)
        missing_log_path.write_text(json.dumps(sorted(known_missing)), encoding="utf-8")

    return {
        "targeted": int(len(body_ids)),
        "cached": n_existing,
        "downloaded": n_ok,
        "missing_404": n_skipped_404 + n_404,
        "errors": n_err,
    }


# ---------------------------------------------------------------------------
# C. Real 3D `.swc` Strahler Decomposition & Rall Equivalent Cable Reduction
# ---------------------------------------------------------------------------
def parse_swc_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Parse a `.swc` skeleton into `(xyz_um (M,3), radius_um (M,), parent_idx (M,))`.

    Handles MaleCNS DVID `8 nm` voxel coordinates (`* 0.008 -> um`) with automatic
    scale detection if coordinates are already in micrometers.
    """
    node_ids: list[int] = []
    coords: list[tuple[float, float, float]] = []
    radii: list[float] = []
    parents: list[int] = []

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    for line in text.splitlines():
        s = line.strip()
        if not s or s[0] == "#":
            continue
        parts = s.split()
        if len(parts) < 7:
            continue
        try:
            nid = int(parts[0])
            x = float(parts[2])
            y = float(parts[3])
            z = float(parts[4])
            r = float(parts[5])
            pid = int(parts[6])
        except ValueError:
            continue
        node_ids.append(nid)
        coords.append((x, y, z))
        radii.append(r)
        parents.append(pid)

    m = len(node_ids)
    if m < 4:
        return None

    xyz = np.asarray(coords, dtype=np.float64)
    rad = np.asarray(radii, dtype=np.float64)
    # MaleCNS DVID skeletons are in 8 nm isotropic voxels (span ~ 5,000 - 80,000 voxels -> 40 - 640 um)
    span_max = float(np.max(xyz.max(axis=0) - xyz.min(axis=0)))
    coord_max = float(np.max(np.abs(xyz)))
    scale = VOXEL_TO_UM if (span_max > 1500.0 or coord_max > 2500.0) else 1.0
    xyz_um = xyz * scale
    rad_um = np.clip(rad * scale, MIN_RADIUS_UM, MAX_RADIUS_UM)

    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    par_idx = np.array([id_to_idx.get(pid, -1) for pid in parents], dtype=np.int32)
    # Break any accidental self-loops
    self_loop = par_idx == np.arange(m, dtype=np.int32)
    par_idx[self_loop] = -1

    return xyz_um, rad_um, par_idx


def _compute_swc_cable_geometry(
    xyz_um: np.ndarray,
    rad_um: np.ndarray,
    par_idx: np.ndarray,
) -> dict[str, Any] | None:
    """Compute Strahler order first, then de-quantized cylindrical cable geometry and
    axial path resistances (`R_i = 150 Ohm*cm`, `R_m = 20 kOhm*cm^2`, `C_m = 1.0 uF/cm^2`).

    Applies:
      - MaleCNS 32-voxel quantization floor correction (`|r_bar - 0.256| < 0.015 um`
        on fine twigs `strahler == 1` and non-trunk branches `strahler < max_strahler`
        -> `r_eff = 0.16 um`).
      - Passive unipolar soma-bulb downweighting (`r_bar > 1.85 um` AND
        `(strahler <= 2 or root_terminal)`) without clipping thick `DNp01` / `LPTC`
        proximal dendritic trunks.
    """
    m = len(par_idx)
    par_arr = par_idx.copy()

    # 1. Build children adjacency list & roots
    children: list[list[int]] = [[] for _ in range(m)]
    roots: list[int] = []
    for i in range(m):
        p = int(par_arr[i])
        if p >= 0:
            children[p].append(i)
        else:
            roots.append(i)
    if not roots:
        roots = [0]
        par_arr[0] = -1

    # 2. Top-down DFS traversal for topological order, component IDs, and root-terminal depth
    order_top: list[int] = []
    visited = np.zeros(m, dtype=bool)
    comp_id = np.full(m, -1, dtype=np.int32)
    hops_from_root = np.zeros(m, dtype=np.int32)
    dist_from_root_um = np.zeros(m, dtype=np.float64)

    for c_idx, rt in enumerate(roots):
        stack = [rt]
        visited[rt] = True
        comp_id[rt] = c_idx
        while stack:
            u = stack.pop()
            order_top.append(u)
            hu = int(hops_from_root[u])
            du = float(dist_from_root_um[u])
            for ch in children[u]:
                if not visited[ch]:
                    visited[ch] = True
                    comp_id[ch] = c_idx
                    hops_from_root[ch] = hu + 1
                    d_vec = xyz_um[ch] - xyz_um[u]
                    dist_from_root_um[ch] = du + float(math.sqrt(float(np.dot(d_vec, d_vec))))
                    stack.append(ch)

    # Break any unreachable cyclic nodes (rare corrupted SWCs) and rebuild children without cycle links
    if len(order_top) < m:
        for i in range(m):
            if not visited[i]:
                visited[i] = True
                par_arr[i] = -1
                roots.append(i)
                order_top.append(i)
        children = [[] for _ in range(m)]
        for i in range(m):
            p_i = int(par_arr[i])
            if p_i >= 0:
                children[p_i].append(i)

    # 3. Compute topological Strahler order FIRST (bottom-up)
    strahler = np.ones(m, dtype=np.int16)
    for u in reversed(order_top):
        chs = children[u]
        if not chs:
            continue
        max_s = 0
        cnt_max = 0
        for ch in chs:
            sc_ch = int(strahler[ch])
            if sc_ch > max_s:
                max_s = sc_ch
                cnt_max = 1
            elif sc_ch == max_s:
                cnt_max += 1
        strahler[u] = max_s + 1 if cnt_max >= 2 else max_s

    max_strahler = int(np.max(strahler))

    # 4. Cylindrical segment geometry with Strahler-1 / fine-twig quantization correction & soma-bulb fix
    seg_len = np.zeros(m, dtype=np.float64)
    seg_area = np.zeros(m, dtype=np.float64)
    seg_rax = np.zeros(m, dtype=np.float64)
    is_soma_bulb = np.zeros(m, dtype=bool)

    valid = par_arr >= 0
    if np.any(valid):
        p_v = par_arr[valid]
        diff = xyz_um[valid] - xyz_um[p_v]
        L = np.sqrt(np.sum(diff * diff, axis=1))
        r_bar = 0.5 * (rad_um[valid] + rad_um[p_v])

        # MaleCNS 32-voxel quantization floor correction (`0.256 -> 0.16 um`) on terminal twigs
        # (`strahler == 1`) and fine non-trunk twigs (`strahler < max_strahler`), preserving
        # primary trunks (`strahler == max_strahler`) and all thicker segments (`r_bar >= 0.271 um`).
        quant_mask = np.abs(r_bar - MALECNS_QUANT_RADIUS_UM) < MALECNS_QUANT_TOL_UM
        fine_twig = (strahler[valid] == 1) | (strahler[valid] < max(2, max_strahler))
        r_eff = np.where(fine_twig & quant_mask, TERMINAL_TWIG_RADIUS_UM, r_bar)

        # Downweight passive unipolar soma bulbs (modeled by c_soma/g_cbf) without clipping
        # thick DNp01 / LPTC proximal trunks (`strahler >= 3` well away from the root bulb).
        root_terminal = (hops_from_root[valid] <= 16) & (dist_from_root_um[valid] <= 30.0)
        soma_bulb = (r_bar > SOMA_BULB_RADIUS_UM) & ((strahler[valid] <= 2) | root_terminal)
        is_soma_bulb[valid] = soma_bulb

        seg_len[valid] = L
        seg_area[valid] = np.where(soma_bulb, 0.05, 1.0) * (2.0 * math.pi * r_eff * L)
        # Axial resistance R_ax = R_i * L / (pi * r_eff^2) [GOhm]
        seg_rax[valid] = (R_I_GOHM_UM * L) / (math.pi * r_eff * r_eff)

    # Tiny epsilon weight on root nodes (passive soma sphere is modeled separately by c_soma)
    for rt in roots:
        r_rt = min(float(rad_um[rt]), 0.75)
        seg_area[rt] = max(seg_area[rt], 4.0 * math.pi * r_rt * r_rt)

    total_area = float(np.sum(seg_area))
    total_len = float(np.sum(seg_len))
    if total_area <= 1e-6:
        return None

    # 5. Cumulative electrotonic path resistance from root (top-down) & subtree area (bottom-up)
    r_path_root = np.zeros(m, dtype=np.float64)
    for u in order_top:
        ru = r_path_root[u]
        for ch in children[u]:
            r_path_root[ch] = ru + seg_rax[ch]

    sub_area = seg_area.copy()
    for u in reversed(order_top):
        a_sum = seg_area[u]
        for ch in children[u]:
            a_sum += sub_area[ch]
        sub_area[u] = a_sum

    # 6. Exact shortest axial resistance from every node to the primary neurite trunk backbone
    #    (`strahler >= max_strahler - 1`, excluding soma bulbs), eliminating passive CBF offset.
    trunk_mask = (strahler >= max(1, max_strahler - 1)) & (~is_soma_bulb)
    if not np.any(trunk_mask):
        trunk_mask = strahler >= max(1, max_strahler - 1)
    trunk_nodes = np.where(trunk_mask)[0]
    r_trunk_anchor = float(np.median(r_path_root[trunk_nodes])) if len(trunk_nodes) > 0 else 0.0

    adj: list[list[tuple[int, float]]] = [[] for _ in range(m)]
    for i in range(m):
        p = int(par_arr[i])
        if p >= 0:
            w_r = float(seg_rax[i])
            adj[i].append((p, w_r))
            adj[p].append((i, w_r))

    dist_to_trunk = np.full(m, np.inf, dtype=np.float64)
    pq: list[tuple[float, int]] = []
    for u in trunk_nodes:
        ui = int(u)
        dist_to_trunk[ui] = 0.0
        pq.append((0.0, ui))
    heapq.heapify(pq)
    while pq:
        du, u = heapq.heappop(pq)
        if du > dist_to_trunk[u]:
            continue
        for v, w_r in adj[u]:
            nd = du + w_r
            if nd < dist_to_trunk[v]:
                dist_to_trunk[v] = nd
                heapq.heappush(pq, (nd, v))
    dist_to_trunk[~np.isfinite(dist_to_trunk)] = 0.0

    return {
        "par_idx": par_arr,
        "children": children,
        "roots": roots,
        "order_top": order_top,
        "strahler": strahler,
        "max_strahler": max_strahler,
        "seg_len": seg_len,
        "seg_area": seg_area,
        "seg_rax": seg_rax,
        "r_path_root": r_path_root,
        "sub_area": sub_area,
        "dist_to_trunk": dist_to_trunk,
        "r_trunk_anchor": r_trunk_anchor,
        "total_len": total_len,
        "total_area": total_area,
    }


def _partition_clusters_balanced(
    clusters: list[tuple[int, np.ndarray]],
    target_k: int,
    *,
    m: int,
    children: list[list[int]],
    par_idx: np.ndarray,
    order_top: list[int],
    seg_area: np.ndarray,
    xyz_um: np.ndarray,
) -> list[tuple[int, np.ndarray]]:
    """Merge or iteratively bisect tree node clusters into exactly `target_k` balanced subtrees."""
    out = list(clusters)

    # Merge smallest disconnected clusters into spatially nearest larger cluster if > target_k
    while len(out) > target_k:
        out.sort(key=lambda c: float(np.sum(seg_area[c[1]])))
        _, small_nds = out.pop(0)
        small_c = np.average(xyz_um[small_nds], axis=0, weights=np.maximum(seg_area[small_nds], 1e-6))
        best_j = 0
        best_d = float("inf")
        for j, (_, nds_j) in enumerate(out):
            cj = np.average(xyz_um[nds_j], axis=0, weights=np.maximum(seg_area[nds_j], 1e-6))
            d = float(np.linalg.norm(small_c - cj))
            if d < best_d:
                best_d = d
                best_j = j
        rt_j, nds_j = out[best_j]
        out[best_j] = (rt_j, np.concatenate([nds_j, small_nds]))

    # Iteratively split largest cluster at its best balanced bifurcation (with PCA fallback)
    split_guard = 0
    while len(out) < target_k and split_guard < max(12, 4 * target_k):
        split_guard += 1
        cand_idx = max(
            range(len(out)),
            key=lambda j: float(np.sum(seg_area[out[j][1]])) if len(out[j][1]) >= 4 else -1.0,
        )
        rt_c, nds_c = out[cand_idx]
        if len(nds_c) < 4:
            break

        c_total_a = float(np.sum(seg_area[nds_c]))
        in_c = np.zeros(m, dtype=bool)
        in_c[nds_c] = True
        local_sub_a = np.zeros(m, dtype=np.float64)
        for u in reversed(order_top):
            if not in_c[u]:
                continue
            a_loc = seg_area[u]
            for ch in children[u]:
                if in_c[ch]:
                    a_loc += local_sub_a[ch]
            local_sub_a[u] = a_loc

        best_cut_node = -1
        best_balance = 0.0
        for u in nds_c:
            u_i = int(u)
            if u_i == rt_c:
                continue
            a_u = float(local_sub_a[u_i])
            bal = min(a_u, c_total_a - a_u)
            p_u = int(par_idx[u_i])
            n_sib = sum(1 for ch in children[p_u] if in_c[ch]) if p_u >= 0 else 1
            score = bal * (1.15 if n_sib >= 2 else 0.90)
            if score > best_balance and bal >= 0.04 * c_total_a:
                best_balance = score
                best_cut_node = u_i

        if best_cut_node < 0:
            pts = xyz_um[nds_c]
            ctr = pts.mean(axis=0)
            cov = np.cov((pts - ctr).T) if len(pts) > 2 else np.eye(3)
            _, eigvecs = np.linalg.eigh(cov)
            proj = (pts - ctr) @ eigvecs[:, -1]
            med = float(np.median(proj))
            left = nds_c[proj <= med]
            right = nds_c[proj > med]
            if len(left) == 0 or len(right) == 0:
                half = len(nds_c) // 2
                left, right = nds_c[:half], nds_c[half:]
            out[cand_idx] = (int(left[0]), left)
            out.append((int(right[0]), right))
        else:
            sub_list: list[int] = []
            st = [best_cut_node]
            while st:
                cur = st.pop()
                sub_list.append(cur)
                for ch in children[cur]:
                    if in_c[ch]:
                        st.append(ch)
            sub_arr = np.asarray(sub_list, dtype=np.int32)
            sub_mask = np.zeros(m, dtype=bool)
            sub_mask[sub_arr] = True
            rem_arr = nds_c[~sub_mask[nds_c]]
            if len(rem_arr) == 0 or len(sub_arr) == 0:
                break
            out[cand_idx] = (rt_c, rem_arr)
            out.append((best_cut_node, sub_arr))

    # Guarantee exact `target_k` clusters even for tiny/degenerate skeletons
    while len(out) < target_k:
        cand_idx = max(range(len(out)), key=lambda j: len(out[j][1]))
        rt_c, nds_c = out[cand_idx]
        if len(nds_c) >= 2:
            half = len(nds_c) // 2
            out[cand_idx] = (rt_c, nds_c[:half])
            out.append((int(nds_c[half]), nds_c[half:]))
        else:
            out.append((rt_c, nds_c.copy()))

    return out[:target_k]


def _align_primary_order(
    primary_centroids: np.ndarray,
    pathway_centroid_4: np.ndarray,
    pathway_syn_4: np.ndarray | None = None,
) -> np.ndarray:
    """Compute optimal Hungarian column permutation aligning `K_p` SWC primary subtrees
    to canonical EM pathway centroids (`K_p = 4` for `4p4d`, `K_p = 2` for `2p6d`).
    """
    k_p = len(primary_centroids)
    if pathway_syn_4 is None:
        w_syn4 = np.ones(NUM_PATHWAYS, dtype=np.float64)
    else:
        w_syn4 = np.maximum(np.asarray(pathway_syn_4, dtype=np.float64), 1.0)

    if k_p == NUM_PATHWAYS:
        target_c = np.asarray(pathway_centroid_4, dtype=np.float64)
        w_target = w_syn4
    elif k_p == 2:
        c4 = np.asarray(pathway_centroid_4, dtype=np.float64)
        w0 = w_syn4[0] + w_syn4[1]
        w1 = w_syn4[2] + w_syn4[3]
        c0 = (w_syn4[0] * c4[0] + w_syn4[1] * c4[1]) / max(w0, 1e-6)
        c1 = (w_syn4[2] * c4[2] + w_syn4[3] * c4[3]) / max(w1, 1e-6)
        target_c = np.stack([c0, c1], axis=0)
        w_target = np.array([w0, w1], dtype=np.float64)
    else:
        return np.arange(k_p, dtype=np.int64)

    w_norm = w_target / max(float(np.sum(w_target)), 1e-6)
    cost = np.zeros((k_p, k_p), dtype=np.float64)
    for b in range(k_p):
        for k in range(k_p):
            d = float(np.linalg.norm(target_c[b] - primary_centroids[k]))
            cost[b, k] = d * (0.35 + 1.65 * w_norm[b])
    _, col_ind = linear_sum_assignment(cost)
    return col_ind.astype(np.int64)


def reduce_swc_to_2level_branches(
    path: Path,
    *,
    topology: str = DEFAULT_TOPOLOGY,
    pathway_syn_4: np.ndarray | None = None,
    pathway_centroid_4: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Reduce a real 3D `.swc` skeleton to a hierarchical 2-level `B = 8` Rall cable tree.

    Supports:
      - `topology="4p4d"` (default): 4 proximal pathway shafts (`b=0..3`, parent `-1`)
        + 4 distal pathway tufts (`b=4..7`, parent `b - 4`),
        `branch_parent_id = [-1, -1, -1, -1, 0, 1, 2, 3]`.
      - `topology="2p6d"`: 2 proximal macro-shafts (`b=0..1`, parent `-1`)
        + 6 distal sub-tufts (`b=2..4 -> P0`, `b=5..7 -> P1`),
        `branch_parent_id = [-1, -1, 0, 0, 0, 1, 1, 1]`.

    Algorithm:
      - Computes Strahler order first, corrects MaleCNS 32-voxel quantization floor
        (`0.256 -> 0.16 um`), and downweights passive soma bulbs (`r > 1.85 um`) without
        clipping thick `DNp01`/`LPTC` proximal trunks.
      - Step A: Balanced area/bifurcation cut into `K_p` primary subtrees, optionally
        Hungarian-aligned (`linear_sum_assignment`) to canonical EM pathway centroids.
      - Step B: Within each primary subtree `p`, sorts nodes by electrotonic path
        resistance `dR_path(u) = |R_root(u) - R_root(root_p)|` and splits at the
        area-weighted 35th percentile into proximal shaft `P_p` (`0..35%`) and
        distal tuft `D_p` (`35..100%`; split into 3 sub-tufts for `2p6d`).
      - Step C: Un-overdivided Rall axial conductances:
          `R_eff_prox = max(R_to_trunk_p + R_bar_Pp, 1 / 12.0)` -> `g_ax_prox = 1 / R_eff_prox`
          `R_eff_dist = max((R_bar_Dp - R_bar_Pp) / 1.25, 1 / 5.5)` -> `g_ax_dist = 1 / R_eff_dist`
    """
    topo = str(topology).lower()
    if topo not in VALID_TOPOLOGIES:
        raise ValueError(f"Unsupported topology '{topology}'; expected one of {VALID_TOPOLOGIES}")
    parent_id = branch_parent_id_for_topology(topo)
    k_primary = 4 if topo == "4p4d" else 2
    dist_per_primary = 1 if topo == "4p4d" else 3

    parsed = parse_swc_file(path)
    if parsed is None:
        return None
    xyz_um, rad_um, par_in = parsed
    geom = _compute_swc_cable_geometry(xyz_um, rad_um, par_in)
    if geom is None:
        return None

    m = len(par_in)
    par_idx = geom["par_idx"]
    children = geom["children"]
    roots = geom["roots"]
    order_top = geom["order_top"]
    seg_area = geom["seg_area"]
    r_path_root = geom["r_path_root"]
    sub_area = geom["sub_area"]
    dist_to_trunk = geom["dist_to_trunk"]

    def _subtree_nodes(root_u: int) -> list[int]:
        out_n: list[int] = []
        seen: set[int] = set()
        st = [root_u]
        while st:
            cur = st.pop()
            if cur in seen:
                continue
            seen.add(cur)
            out_n.append(cur)
            st.extend(children[cur])
        return out_n

    # Step A: Balanced area/bifurcation partition into `K_p` primary subtrees
    init_clusters: list[tuple[int, np.ndarray]] = []
    for rt in sorted(roots, key=lambda r: -float(sub_area[r])):
        nds = np.asarray(_subtree_nodes(rt), dtype=np.int32)
        if len(nds) > 0:
            init_clusters.append((rt, nds))

    prim_clusters = _partition_clusters_balanced(
        init_clusters,
        k_primary,
        m=m,
        children=children,
        par_idx=par_idx,
        order_top=order_top,
        seg_area=seg_area,
        xyz_um=xyz_um,
    )

    primary_centroids = np.zeros((k_primary, 3), dtype=np.float64)
    for p_idx, (_, nds_p) in enumerate(prim_clusters):
        w_p = np.maximum(seg_area[nds_p], 1e-6)
        primary_centroids[p_idx] = np.average(xyz_um[nds_p], axis=0, weights=w_p)

    # Hungarian alignment to canonical EM pathway centroids when supplied
    if pathway_centroid_4 is not None:
        col_ind = _align_primary_order(primary_centroids, pathway_centroid_4, pathway_syn_4)
        prim_clusters = [prim_clusters[int(c)] for c in col_ind]
        primary_centroids = primary_centroids[col_ind]

    # Step B & Step C: Radial 35%/65% proximal-distal split + un-overdivided Rall conductances
    cap_raw = np.zeros(NUM_BRANCHES, dtype=np.float64)
    g_ax_nS = np.zeros(NUM_BRANCHES, dtype=np.float64)
    centroids_um = np.zeros((NUM_BRANCHES, 3), dtype=np.float64)

    for p_idx, (rt_p, nds_p) in enumerate(prim_clusters):
        w_p = np.maximum(seg_area[nds_p], 1e-6)
        # Anchor each primary subtree at its trunk-entry node (for clusters cut off the trunk,
        # entry_u == rt_p; for the root cluster, this excludes the passive cell-body fiber stalk).
        entry_u = int(nds_p[int(np.argmin(dist_to_trunk[nds_p]))])
        r_attach = float(r_path_root[entry_u])
        r_to_trunk_p = float(dist_to_trunk[entry_u])

        dr_path = np.abs(r_path_root[nds_p] - r_attach)
        ord_i = np.argsort(dr_path, kind="mergesort")
        nds_s = nds_p[ord_i]
        dr_s = dr_path[ord_i]
        w_s = w_p[ord_i]

        if len(nds_s) >= 2:
            cum_w = np.cumsum(w_s) / float(np.sum(w_s))
            split_i = int(np.searchsorted(cum_w, PROXIMAL_AREA_FRAC, side="right"))
            split_i = max(1, min(split_i, len(nds_s) - 1))
            prox_nds = nds_s[:split_i]
            prox_dr = dr_s[:split_i]
            prox_w = w_s[:split_i]
            dist_nds = nds_s[split_i:]
            dist_dr = dr_s[split_i:]
            dist_w = w_s[split_i:]
            cap_prox = float(np.sum(prox_w))
        else:
            prox_nds = nds_s
            prox_dr = dr_s
            prox_w = w_s
            dist_nds = nds_s
            dist_dr = dr_s
            dist_w = w_s
            cap_prox = PROXIMAL_AREA_FRAC * float(np.sum(w_s))

        r_bar_pp = float(np.average(prox_dr, weights=prox_w))
        r_eff_prox = max(r_to_trunk_p + r_bar_pp, 1.0 / MAX_G_AX_PROX_NS)
        cap_raw[p_idx] = cap_prox
        g_ax_nS[p_idx] = float(np.clip(1.0 / r_eff_prox, MIN_G_AX_PROX_NS, MAX_G_AX_PROX_NS))
        centroids_um[p_idx] = np.average(xyz_um[prox_nds], axis=0, weights=prox_w)

        if dist_per_primary == 1:
            d_slot = p_idx + 4
            r_bar_dp = float(np.average(dist_dr, weights=dist_w))
            r_eff_dist = max(max(r_bar_dp - r_bar_pp, 0.0) / DIST_PARALLEL_DIVISOR, 1.0 / MAX_G_AX_DIST_NS)
            cap_raw[d_slot] = float(np.sum(dist_w)) if len(nds_s) >= 2 else DISTAL_AREA_FRAC * float(np.sum(w_s))
            g_ax_nS[d_slot] = float(np.clip(1.0 / r_eff_dist, MIN_G_AX_DIST_NS, MAX_G_AX_DIST_NS))
            centroids_um[d_slot] = np.average(xyz_um[dist_nds], axis=0, weights=dist_w)
        else:
            # 2P + 6D: partition distal tuft `dist_nds` into 3 distal sub-tufts under parent `p_idx`
            dist_sub = _partition_clusters_balanced(
                [(int(dist_nds[0]), dist_nds)],
                dist_per_primary,
                m=m,
                children=children,
                par_idx=par_idx,
                order_top=order_top,
                seg_area=seg_area,
                xyz_um=xyz_um,
            )
            for k_sub, (_, sub_nds) in enumerate(dist_sub):
                d_slot = k_primary + p_idx * dist_per_primary + k_sub
                w_sub = np.maximum(seg_area[sub_nds], 1e-6)
                dr_sub = np.abs(r_path_root[sub_nds] - r_attach)
                r_bar_dp = float(np.average(dr_sub, weights=w_sub))
                r_eff_dist = max(max(r_bar_dp - r_bar_pp, 0.0) / DIST_PARALLEL_DIVISOR, 1.0 / MAX_G_AX_DIST_NS)
                cap_raw[d_slot] = float(np.sum(w_sub)) if len(nds_s) >= 2 else (DISTAL_AREA_FRAC / dist_per_primary) * float(np.sum(w_s))
                g_ax_nS[d_slot] = float(np.clip(1.0 / r_eff_dist, MIN_G_AX_DIST_NS, MAX_G_AX_DIST_NS))
                centroids_um[d_slot] = np.average(xyz_um[sub_nds], axis=0, weights=w_sub)

    f_c = _normalize_cap_frac_with_floor(cap_raw, min_frac=MIN_BRANCH_CAP_FRAC)

    return {
        "cap_frac": f_c.astype(np.float32),
        "g_ax_nS": g_ax_nS.astype(np.float32),
        "centroid_um": centroids_um.astype(np.float32),
        "primary_centroid_um": primary_centroids.astype(np.float32),
        "branch_parent_id": parent_id,
        "topology": topo,
        "n_branches": NUM_BRANCHES,
        "n_primary_branches": k_primary,
        "total_len_um": float(geom["total_len"]),
        "total_area_um2": float(geom["total_area"]),
        "max_strahler": int(min(255, int(geom["max_strahler"]))),
    }


def reduce_swc_to_4_branches(path: Path) -> dict[str, Any] | None:
    """Backward-compatible wrapper reducing a 3D `.swc` skeleton to `B = 4` Rall branches.

    Applies v1.3 Strahler-1 quantization correction & soma-bulb handling, then collapses
    each of the 4 canonical `(P_p, D_p)` branch pairs into a single equivalent branch.
    """
    res8 = reduce_swc_to_2level_branches(path, topology="4p4d")
    if res8 is None:
        return None
    cap8 = res8["cap_frac"].astype(np.float64)
    g8 = res8["g_ax_nS"].astype(np.float64)
    c8 = res8["centroid_um"].astype(np.float64)

    cap4 = _normalize_cap_frac_with_floor(cap8[:4] + cap8[4:], min_frac=MIN_BRANCH_CAP_FRAC_4B)
    # Effective series-parallel equivalent conductance from trunk to combined (P_p, D_p) arbor
    g_series = (g8[:4] * g8[4:]) / np.maximum(g8[:4] + g8[4:], 1e-6)
    g4 = np.clip(0.35 * g8[:4] + 0.65 * g_series, MIN_G_AX_NS, MAX_G_AX_NS)
    w_p = cap8[:4, None]
    w_d = cap8[4:, None]
    cent4 = (w_p * c8[:4] + w_d * c8[4:]) / np.maximum(w_p + w_d, 1e-9)

    return {
        "cap_frac": cap4.astype(np.float32),
        "g_ax_nS": g4.astype(np.float32),
        "centroid_um": cent4.astype(np.float32),
        "total_len_um": float(res8["total_len_um"]),
        "total_area_um2": float(res8["total_area_um2"]),
        "max_strahler": int(res8["max_strahler"]),
    }


def reduce_swc_to_rall_branches(
    path: Path,
    num_branches: int = NUM_BRANCHES,
    *,
    topology: str = DEFAULT_TOPOLOGY,
) -> dict[str, Any] | None:
    """Reduce a real 3D `.swc` skeleton to Rall equivalent dendritic branches.

    Dispatches to `reduce_swc_to_2level_branches` for `num_branches == 8` (v1.3 default)
    and `reduce_swc_to_4_branches` for `num_branches == 4` (v1.2 backward compatibility).
    """
    if num_branches == 8:
        return reduce_swc_to_2level_branches(path, topology=topology)
    if num_branches == 4:
        return reduce_swc_to_4_branches(path)

    parsed = parse_swc_file(path)
    if parsed is None:
        return None
    xyz_um, rad_um, par_in = parsed
    geom = _compute_swc_cable_geometry(xyz_um, rad_um, par_in)
    if geom is None:
        return None

    m = len(par_in)
    children = geom["children"]
    roots = geom["roots"]
    seg_area = geom["seg_area"]
    r_path_root = geom["r_path_root"]
    sub_area = geom["sub_area"]
    dist_to_trunk = geom["dist_to_trunk"]

    def _subtree_nodes(root_u: int) -> list[int]:
        out_n: list[int] = []
        seen: set[int] = set()
        st = [root_u]
        while st:
            cur = st.pop()
            if cur in seen:
                continue
            seen.add(cur)
            out_n.append(cur)
            st.extend(children[cur])
        return out_n

    init_clusters = [
        (rt, np.asarray(_subtree_nodes(rt), dtype=np.int32))
        for rt in sorted(roots, key=lambda r: -float(sub_area[r]))
    ]
    clusters = _partition_clusters_balanced(
        [c for c in init_clusters if len(c[1]) > 0],
        int(num_branches),
        m=m,
        children=children,
        par_idx=geom["par_idx"],
        order_top=geom["order_top"],
        seg_area=seg_area,
        xyz_um=xyz_um,
    )

    cap_raw = np.zeros(num_branches, dtype=np.float64)
    g_ax_nS = np.zeros(num_branches, dtype=np.float64)
    centroids_um = np.zeros((num_branches, 3), dtype=np.float64)
    for b, (_, nds_b) in enumerate(clusters):
        w_a = np.maximum(seg_area[nds_b], 1e-6)
        cap_raw[b] = float(np.sum(w_a))
        centroids_um[b] = np.average(xyz_um[nds_b], axis=0, weights=w_a)
        entry_u = int(nds_b[int(np.argmin(dist_to_trunk[nds_b]))])
        dr_int = np.abs(r_path_root[nds_b] - r_path_root[entry_u])
        r_eff = max(float(dist_to_trunk[entry_u]) + float(np.average(dr_int, weights=w_a)), 1.0 / MAX_G_AX_NS)
        g_ax_nS[b] = float(np.clip(1.0 / r_eff, MIN_G_AX_NS, MAX_G_AX_NS))

    f_c = _normalize_cap_frac_with_floor(cap_raw, min_frac=MIN_BRANCH_CAP_FRAC)
    return {
        "cap_frac": f_c.astype(np.float32),
        "g_ax_nS": g_ax_nS.astype(np.float32),
        "centroid_um": centroids_um.astype(np.float32),
        "total_len_um": float(geom["total_len"]),
        "total_area_um2": float(geom["total_area"]),
        "max_strahler": int(min(255, int(geom["max_strahler"]))),
    }


# ---------------------------------------------------------------------------
# D. Deterministic Presynaptic Pathway Branch Assignment (`0..3`)
# ---------------------------------------------------------------------------
def assign_presynaptic_branch_ids(
    superclasses: np.ndarray,
    cell_types: np.ndarray,
    flywire_types: np.ndarray,
    pos_um: np.ndarray,
) -> np.ndarray:
    """Assign every neuron a deterministic presynaptic pathway `branch_id` in `0..3`.

      0 = Visual (`OL / AOTU / SLP / VPN / T4-T5 / OCG / TuBu / MeTu`)
      1 = Memory, Olfactory & CX (`MB / AL / LH / CX / KC / MBON / DAN / ORN / ALPN`)
      2 = Auditory, Mechanosensory, Gustatory & SEZ (`AMMC / WED / SEZ / JO / GRN / LAL / pC1`)
      3 = Ascending, Proprioceptive & VNC (`VNC / AN / Leg SN / VNC IN / DN`)
    """
    n = len(superclasses)
    branch_id = np.full(n, 2, dtype=np.uint8)  # Default central protocerebrum / SEZ -> 2

    vis_prefixes = (
        "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8",
        "L1", "L2", "L3", "L4", "L5",
        "Mi", "Tm", "T4", "T5", "C2", "C3", "Am", "Lawf", "Lai", "Dm",
        "LC", "LPLC", "LLPC", "LT", "Li", "LPi", "VS", "HS", "H1", "H2",
        "LPT", "OCG", "MeTu", "TuBu", "AOTU", "SLP",
    )
    mb_al_cx_prefixes = (
        "KC", "MBON", "PAM", "PPL1", "PPL2", "APL", "DPM", "MB-", "MB_",
        "ORN", "ALPN", "ALLN", "adPN", "lPN", "vPN", "mPN", "mALT", "vLN", "lLN", "AL-", "AL_",
        "LH", "SIP", "SMP", "CRE",
        "EPG", "Delta7", "PEN", "PEG", "PFL", "PFN", "PFR", "PFG",
        "ER", "ExR", "FB", "FC", "FR", "FS", "EL", "hDelta", "vDelta",
    )
    aud_sez_prefixes = (
        "JO", "aPN1", "AMMC", "WED", "SAD", "GNG", "SEZ", "GRN",
        "LB1", "LB2", "LB3", "LB4", "dorsal_tpGRN", "TRN_VP", "HRN_VP",
        "LgAG", "ENS", "LAL", "pC1", "pIP10", "CB1078", "CB1542", "MN9",
    )
    vnc_an_prefixes = (
        "AN", "SN", "IN", "DN", "MN", "TTMn", "STTMm", "PSI", "GFC",
    )

    for i in range(n):
        sc = str(superclasses[i])
        tp = str(cell_types[i])
        fw = str(flywire_types[i])

        # 3. Ascending / VNC / Descending / Proprioceptive
        if sc in ("vnc_sensory", "vnc_intrinsic", "vnc_motor", "ascending_neuron", "sensory_ascending", "descending_neuron"):
            branch_id[i] = 3
            continue

        # 0. Visual optic lobe & visual projection/centrifugal
        if sc in ("ol_sensory", "ol_intrinsic", "visual_projection", "visual_centrifugal"):
            branch_id[i] = 0
            continue

        # 1. Olfactory / Memory / Central Complex (check before generic cb_sensory / cb_intrinsic)
        if tp.startswith(mb_al_cx_prefixes) or fw.startswith(mb_al_cx_prefixes):
            branch_id[i] = 1
            continue

        # 0. Central-brain visual relays (AOTU, TuBu, SLP visual)
        if tp.startswith(vis_prefixes) or fw.startswith(vis_prefixes):
            branch_id[i] = 0
            continue

        # 2. Auditory / Gustatory / Mechanosensory / SEZ / LAL
        if sc in ("cb_sensory", "cb_motor", "ENS") or tp.startswith(aud_sez_prefixes) or fw.startswith(aud_sez_prefixes):
            branch_id[i] = 2
            continue

        # 3. Named AN/VNC-related types
        if tp.startswith(vnc_an_prefixes):
            branch_id[i] = 3
            continue

        # Remaining generic `cb_intrinsic` cells: deterministic anatomical partition by 3D soma region
        # Dorsal/superior central brain (low y/z) -> 1 (MB/LH/SMP), lateral -> 0 (visual/VLP), ventral -> 2 (SEZ/WED)
        x_u, y_u, z_u = float(pos_um[i, 0]), float(pos_um[i, 1]), float(pos_um[i, 2])
        if z_u > 320.0:
            branch_id[i] = 3
        elif y_u < 170.0:
            branch_id[i] = 1
        elif abs(x_u - 250.0) > 135.0:
            branch_id[i] = 0
        else:
            branch_id[i] = 2

    return branch_id


# ---------------------------------------------------------------------------
# E. Whole-CNS Compilation Across All 164,587 Neurons & All 3 Presets
# ---------------------------------------------------------------------------
def _load_body_stats_aligned(
    data_dir: Path,
    full_body_ids: np.ndarray,
    quiet: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load `post`, `pre`, `synweight` from `body-stats-male-cns-v1.0-minconf-0.5.feather`
    aligned to `full_body_ids` (`164,587` traced neurons).
    """
    import pyarrow.feather as pf

    stats_path = data_dir / BODY_STATS_FILENAME
    n = len(full_body_ids)
    post_arr = np.zeros(n, dtype=np.float32)
    pre_arr = np.zeros(n, dtype=np.float32)
    synw_arr = np.zeros(n, dtype=np.float32)

    if not stats_path.exists():
        if not quiet:
            print(f"[flynet.dendrites] WARNING: {stats_path} missing; falling back to preset synapse sums.")
        return post_arr, pre_arr, synw_arr

    t0 = time.perf_counter()
    # Read only the 4 compact numeric columns needed (avoids loading string columns for 88M rows!)
    tbl = pf.read_table(str(stats_path), columns=["body", "pre", "post", "synweight"])
    b_col = tbl["body"].to_numpy(zero_copy_only=False)
    pre_col = tbl["pre"].to_numpy(zero_copy_only=False)
    post_col = tbl["post"].to_numpy(zero_copy_only=False)
    sw_col = tbl["synweight"].to_numpy(zero_copy_only=False)

    # Vectorized membership filter against the 164,587 traced bodyIds
    # `full_body_ids` is sorted ascending; use searchsorted!
    pos = np.searchsorted(full_body_ids, b_col)
    in_bounds = pos < n
    pos_safe = np.where(in_bounds, pos, 0)
    matched = in_bounds & (full_body_ids[pos_safe] == b_col)
    m_idx = pos_safe[matched]

    post_arr[m_idx] = post_col[matched].astype(np.float32)
    pre_arr[m_idx] = pre_col[matched].astype(np.float32)
    synw_arr[m_idx] = sw_col[matched].astype(np.float32)

    if not quiet:
        n_matched = int(np.sum(matched))
        print(
            f"[flynet.dendrites] Aligned body-stats ({len(b_col):,} rows -> "
            f"{n_matched:,}/{n:,} traced neurons) in {time.perf_counter() - t0:.2f}s"
        )
    return post_arr, pre_arr, synw_arr


def _compute_whole_cns_pathway_arbors(
    data_dir: Path,
    full_body_ids: np.ndarray,
    pre_branch_id: np.ndarray,
    pos_um: np.ndarray,
    quiet: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate all 25.56M real EM synapses into per-neuron 4-pathway arbor distributions.

    Returns:
      - `syn_in_branch`: `(N, 4)` float32 incoming EM synapse counts per pathway branch
      - `centroid_in_branch`: `(N, 4, 3)` float32 synapse-weighted 3D input centroids (`um`)
      - `dist_in_branch`: `(N, 4)` float32 synapse-weighted 3D soma-to-input distances (`um`)
    """
    import pyarrow.feather as pf

    n = len(full_body_ids)
    w_path = data_dir / MALECNS_FILES["weights"]
    t0 = time.perf_counter()

    tbl = pf.read_table(str(w_path), columns=["body_pre", "body_post", "weight"])
    b_pre = tbl["body_pre"].to_numpy(zero_copy_only=False)
    b_post = tbl["body_post"].to_numpy(zero_copy_only=False)
    wt = tbl["weight"].to_numpy(zero_copy_only=False).astype(np.float64)

    # Map bodyId -> sorted index [0..N-1] via vectorized searchsorted
    i_pre = np.searchsorted(full_body_ids, b_pre)
    i_post = np.searchsorted(full_body_ids, b_post)
    ok = (
        (i_pre < n)
        & (i_post < n)
        & (full_body_ids[np.minimum(i_pre, n - 1)] == b_pre)
        & (full_body_ids[np.minimum(i_post, n - 1)] == b_post)
    )
    i_pre = i_pre[ok].astype(np.int32)
    i_post = i_post[ok].astype(np.int32)
    wt = wt[ok]

    edge_b = pre_branch_id[i_pre].astype(np.int32)
    # 3D soma-to-presynaptic distance (um) for electrotonic path-length scaling
    diff = pos_um[i_pre] - pos_um[i_post]
    edge_dist = np.sqrt(np.sum(diff * diff, axis=1, dtype=np.float64))

    syn_in = np.zeros((n, NUM_PATHWAYS), dtype=np.float64)
    cent_in = np.zeros((n, NUM_PATHWAYS, 3), dtype=np.float64)
    dist_in = np.zeros((n, NUM_PATHWAYS), dtype=np.float64)

    for b in range(NUM_PATHWAYS):
        mb = edge_b == b
        if not np.any(mb):
            continue
        p_b = i_post[mb]
        u_b = i_pre[mb]
        w_b = wt[mb]
        syn_in[:, b] = np.bincount(p_b, weights=w_b, minlength=n)
        dist_in[:, b] = np.bincount(p_b, weights=w_b * edge_dist[mb], minlength=n)
        for ax in range(3):
            cent_in[:, b, ax] = np.bincount(p_b, weights=w_b * pos_um[u_b, ax], minlength=n)

    # Normalize weighted centroids & distances; fallback to soma pos + anatomical branch offset
    branch_offsets_um = np.array(
        [
            [-18.0, 0.0, -8.0],   # 0: Visual (lateral/anterior)
            [0.0, -18.0, -6.0],   # 1: Memory/Olfactory/CX (dorsal)
            [0.0, 18.0, 6.0],     # 2: Auditory/SEZ (ventral)
            [0.0, 6.0, 22.0],     # 3: Ascending/VNC (posterior/caudal)
        ],
        dtype=np.float64,
    )
    has_syn = syn_in > 0.0
    for b in range(NUM_PATHWAYS):
        m_b = has_syn[:, b]
        cent_in[m_b, b, :] /= syn_in[m_b, b, None]
        dist_in[m_b, b] /= syn_in[m_b, b]
        cent_in[~m_b, b, :] = pos_um[~m_b, :] + branch_offsets_um[b]
        dist_in[~m_b, b] = 45.0  # Default compact local arbor path length (um)

    if not quiet:
        print(
            f"[flynet.dendrites] Aggregated {len(wt):,} EM synapses across 4 pathway arbors "
            f"for {n:,} neurons in {time.perf_counter() - t0:.2f}s"
        )
    return syn_in.astype(np.float32), cent_in.astype(np.float32), dist_in.astype(np.float32)


def _align_swc_branches_to_pathways(
    swc_res: dict[str, Any],
    syn_in_4: np.ndarray,
    cent_in_4: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match extracted SWC branches (`B=8` 2-level or legacy `B=4`) to canonical pathway
    slots via optimal Hungarian centroid assignment, preserving parent-child pairing.
    """
    n_b = len(swc_res["cap_frac"])
    if n_b == NUM_PATHWAYS:
        swc_c = swc_res["centroid_um"].astype(np.float64)
        col_ind = _align_primary_order(swc_c, cent_in_4, syn_in_4)
        return (
            swc_res["cap_frac"][col_ind].copy(),
            swc_res["g_ax_nS"][col_ind].copy(),
            swc_res["centroid_um"][col_ind].copy(),
        )

    topo = str(swc_res.get("topology", DEFAULT_TOPOLOGY)).lower()
    if "primary_centroid_um" in swc_res:
        prim_c = swc_res["primary_centroid_um"].astype(np.float64)
    elif topo == "4p4d":
        prim_c = swc_res["centroid_um"][4:8].astype(np.float64)
    else:
        prim_c = swc_res["centroid_um"][:2].astype(np.float64)

    col_ind = _align_primary_order(prim_c, cent_in_4, syn_in_4)
    if topo == "4p4d":
        perm = np.concatenate([col_ind, col_ind + 4])
    elif topo == "2p6d":
        c0, c1 = int(col_ind[0]), int(col_ind[1])
        perm = np.array(
            [c0, c1, 2 + 3 * c0, 3 + 3 * c0, 4 + 3 * c0, 2 + 3 * c1, 3 + 3 * c1, 4 + 3 * c1],
            dtype=np.int64,
        )
    else:
        perm = np.arange(n_b, dtype=np.int64)

    return (
        swc_res["cap_frac"][perm].copy(),
        swc_res["g_ax_nS"][perm].copy(),
        swc_res["centroid_um"][perm].copy(),
    )


def _build_non_swc_fallback_2level(
    *,
    syn_in_full: np.ndarray,
    cent_in_full: np.ndarray,
    dist_in_full: np.ndarray,
    pos_um: np.ndarray,
    post_cnt_full: np.ndarray,
    g_ld_full: np.ndarray,
    swc_med_g_prox: float,
    topology: str = DEFAULT_TOPOLOGY,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute neuropil-stratified 8-branch fallback tables for non-SWC neurons.

    Splits each of the 4 canonical pathway capacitance fractions `f_C_path` into proximal
    `0.35 * f_C_path` (`b = 0..3`) and distal `0.65 * f_C_path` (`b = 4..7`), floored at
    `0.025` and renormalized to `1.0`. Calibrates `g_ax_prox` to the real SWC median
    (`~8.5 nS` scaled by arbor size, soma-to-pre distance, and `g_ld`) and `g_ax_dist`
    to match the `~2.2-2.4x` proximal-to-distal impedance tapering of real SWCs.
    """
    topo = str(topology).lower()
    branch_syn_sum = np.maximum(np.sum(syn_in_full, axis=1, keepdims=True), 1.0)
    branch_syn_frac_full = (syn_in_full / branch_syn_sum).astype(np.float32)

    cap_raw_4 = syn_in_full.astype(np.float64) + 0.12 * branch_syn_sum.astype(np.float64)
    f_c_path = cap_raw_4 / np.maximum(np.sum(cap_raw_4, axis=1, keepdims=True), 1e-6)

    g_ld_64 = g_ld_full.astype(np.float64)
    arbor_size_scale = np.clip((np.log1p(post_cnt_full.astype(np.float64)) / math.log1p(600.0)) ** 0.55, 0.55, 2.2)
    dist_clipped = np.clip(dist_in_full.astype(np.float64), 12.0, 260.0)
    g_ld_scale = np.clip(g_ld_64[:, None] / 0.65, 0.55, 2.5)

    g_ax_prox_4 = np.clip(
        float(swc_med_g_prox)
        * arbor_size_scale[:, None]
        * (50.0 / dist_clipped) ** 0.55
        * g_ld_scale,
        MIN_G_AX_PROX_NS,
        MAX_G_AX_PROX_NS,
    )
    g_ax_dist_4 = np.clip(
        DIST_FALLBACK_TAPER_RATIO * g_ax_prox_4 * (50.0 / dist_clipped) ** 0.25,
        MIN_G_AX_DIST_NS,
        MAX_G_AX_DIST_NS,
    )

    pos_64 = pos_um.astype(np.float64)
    cent_64 = cent_in_full.astype(np.float64)
    cent_prox_4 = 0.65 * pos_64[:, None, :] + 0.35 * cent_64

    if topo == "4p4d":
        cap_8 = np.concatenate(
            [PROXIMAL_AREA_FRAC * f_c_path, DISTAL_AREA_FRAC * f_c_path],
            axis=1,
        )
        cap_frac_full = _normalize_cap_frac_with_floor(cap_8, min_frac=MIN_BRANCH_CAP_FRAC).astype(np.float32)
        g_ax_full = np.concatenate([g_ax_prox_4, g_ax_dist_4], axis=1).astype(np.float32)
        centroid_full = np.concatenate([cent_prox_4, cent_64], axis=1).astype(np.float32)
    elif topo == "2p6d":
        # Group pathways (0, 1) -> P0 and (2, 3) -> P1 with 3 distal tufts per primary shaft
        f0 = f_c_path[:, 0] + f_c_path[:, 1]
        f1 = f_c_path[:, 2] + f_c_path[:, 3]
        cap_8 = np.stack(
            [
                PROXIMAL_AREA_FRAC * f0,
                PROXIMAL_AREA_FRAC * f1,
                DISTAL_AREA_FRAC * (0.40 * f_c_path[:, 0] + 0.10 * f0),
                DISTAL_AREA_FRAC * (0.40 * f_c_path[:, 1] + 0.10 * f0),
                DISTAL_AREA_FRAC * (0.40 * f0),
                DISTAL_AREA_FRAC * (0.40 * f_c_path[:, 2] + 0.10 * f1),
                DISTAL_AREA_FRAC * (0.40 * f_c_path[:, 3] + 0.10 * f1),
                DISTAL_AREA_FRAC * (0.40 * f1),
            ],
            axis=1,
        )
        cap_frac_full = _normalize_cap_frac_with_floor(cap_8, min_frac=MIN_BRANCH_CAP_FRAC).astype(np.float32)
        gp0 = 0.5 * (g_ax_prox_4[:, 0] + g_ax_prox_4[:, 1])
        gp1 = 0.5 * (g_ax_prox_4[:, 2] + g_ax_prox_4[:, 3])
        gd0 = 0.5 * (g_ax_dist_4[:, 0] + g_ax_dist_4[:, 1])
        gd1 = 0.5 * (g_ax_dist_4[:, 2] + g_ax_dist_4[:, 3])
        g_ax_full = np.stack(
            [gp0, gp1, g_ax_dist_4[:, 0], g_ax_dist_4[:, 1], gd0, g_ax_dist_4[:, 2], g_ax_dist_4[:, 3], gd1],
            axis=1,
        ).astype(np.float32)
        cp0 = 0.5 * (cent_prox_4[:, 0] + cent_prox_4[:, 1])
        cp1 = 0.5 * (cent_prox_4[:, 2] + cent_prox_4[:, 3])
        cd0 = 0.5 * (cent_64[:, 0] + cent_64[:, 1])
        cd1 = 0.5 * (cent_64[:, 2] + cent_64[:, 3])
        centroid_full = np.stack(
            [cp0, cp1, cent_64[:, 0], cent_64[:, 1], cd0, cent_64[:, 2], cent_64[:, 3], cd1],
            axis=1,
        ).astype(np.float32)
    else:
        raise ValueError(f"Unsupported topology '{topology}'; expected one of {VALID_TOPOLOGIES}")

    return cap_frac_full, g_ax_full, centroid_full, branch_syn_frac_full


def build_dendrite_caches(
    data_dir: Path | str | None = None,
    *,
    presets: tuple[PresetName, ...] = VALID_PRESETS,
    topology: str = DEFAULT_TOPOLOGY,
    download_stats: bool = True,
    download_swc: bool = True,
    max_workers: int = 32,
    force_download: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """Download real MaleCNS geometry and compile Schema v2 8-branch caches for all presets."""
    topo = str(topology).lower()
    if topo not in VALID_TOPOLOGIES:
        raise ValueError(f"Unsupported topology '{topology}'; expected one of {VALID_TOPOLOGIES}")
    parent_id_arr = branch_parent_id_for_topology(topo)
    branch_names_arr = np.asarray(branch_names_for_topology(topo), dtype="<U32")
    pathway_names_arr = np.asarray(PATHWAY_NAMES, dtype="<U32")
    n_primary = 4 if topo == "4p4d" else 2

    t_all = time.perf_counter()
    d = resolve_data_dir(data_dir)
    d.mkdir(parents=True, exist_ok=True)

    # 1. Ensure `body-stats-male-cns-v1.0-minconf-0.5.feather` is available
    if download_stats:
        download_body_stats(d, force=force_download, quiet=quiet)

    # 2. Load `full_malecns` preset metadata (all 164,587 traced neurons)
    full_npz_p, _ = preset_cache_paths("full_malecns", d)
    if not full_npz_p.exists():
        raise FileNotFoundError(
            f"Missing compiled full_malecns preset cache: {full_npz_p}. "
            "Run `python -m flynet.data.loader --build-presets` first."
        )
    full_npz = np.load(str(full_npz_p), allow_pickle=False)
    full_tables = {
        k: full_npz[k]
        for k in (
            "body_ids", "superclasses", "cell_types", "flywire_types",
            "sides", "mn_leg_id", "in_syn", "out_syn", "pos_um", "g_ld", "c_d",
        )
    }
    full_body_ids = full_tables["body_ids"].astype(np.int64)
    n_full = len(full_body_ids)

    lite_npz_p, _ = preset_cache_paths("lite_6k", d)
    lite_bids = (
        np.load(str(lite_npz_p), allow_pickle=False)["body_ids"].astype(np.int64)
        if lite_npz_p.exists()
        else None
    )

    # 3. Select & download real 3D `.swc` skeletons for major integrator hubs
    hub_bids, hub_counts = select_swc_hub_body_ids(full_tables, lite_body_ids=lite_bids)
    swc_dl_stats = {"targeted": int(len(hub_bids)), "cached": 0, "downloaded": 0, "missing_404": 0, "errors": 0}
    if download_swc:
        swc_dl_stats = download_swc_hubs(
            hub_bids,
            d,
            max_workers=max_workers,
            force=force_download,
            quiet=quiet,
        )

    # 4. Deterministic presynaptic pathway assignment (0..3) across all 164,587 neurons
    pre_branch_full = assign_presynaptic_branch_ids(
        superclasses=full_tables["superclasses"],
        cell_types=full_tables["cell_types"],
        flywire_types=full_tables["flywire_types"],
        pos_um=full_tables["pos_um"],
    )

    # 5. Align `body-stats` (`post`, `pre`, `synweight`) + aggregate all 25.56M EM synapses into 4 arbors
    post_cnt_full, pre_cnt_full, synw_full = _load_body_stats_aligned(d, full_body_ids, quiet=quiet)
    miss_stats = post_cnt_full <= 0.0
    post_cnt_full[miss_stats] = np.maximum(full_tables["in_syn"][miss_stats], 1.0)
    pre_cnt_full[miss_stats] = np.maximum(full_tables["out_syn"][miss_stats], 0.0)

    syn_in_full, cent_in_full, dist_in_full = _compute_whole_cns_pathway_arbors(
        d, full_body_ids, pre_branch_full, full_tables["pos_um"], quiet=quiet
    )

    # 6. Glob ALL `swc_hubs/*.swc` unioned with `hub_bids` intersected with `full_body_ids` (2,998/2,998!)
    swc_dir = d / "swc_hubs"
    swc_paths = discover_available_swc_paths(swc_dir, full_body_ids, hub_bids=hub_bids)
    t_parse = time.perf_counter()
    parsed_swc: dict[int, dict[str, Any]] = {}

    def _parse_job(item: tuple[int, Path]) -> tuple[int, dict[str, Any] | None]:
        bid, p = item
        return bid, reduce_swc_to_2level_branches(p, topology=topo)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, max_workers)) as pool:
        for bid, res in pool.map(_parse_job, swc_paths):
            if res is not None:
                parsed_swc[bid] = res

    if not quiet:
        print(
            f"[flynet.dendrites] Parsed {len(parsed_swc):,}/{len(swc_paths):,} real 3D .swc hub skeletons "
            f"({topo}, B={NUM_BRANCHES}) in {time.perf_counter() - t_parse:.2f}s"
        )

    # 7. Calibrate neuropil-stratified 8-branch fallback for non-SWC neurons using real SWC medians
    if parsed_swc:
        swc_gp_vals = np.concatenate([r["g_ax_nS"][:n_primary] for r in parsed_swc.values()])
        swc_gd_vals = np.concatenate([r["g_ax_nS"][n_primary:] for r in parsed_swc.values()])
        swc_med_g_prox = float(np.median(swc_gp_vals))
        swc_med_g_dist = float(np.median(swc_gd_vals))
        swc_med_g_ax = float(np.median(np.concatenate([swc_gp_vals, swc_gd_vals])))
    else:
        swc_med_g_prox = 8.50
        swc_med_g_dist = 3.80
        swc_med_g_ax = 5.50

    cap_frac_full, g_ax_full, centroid_full, branch_syn_frac_full = _build_non_swc_fallback_2level(
        syn_in_full=syn_in_full,
        cent_in_full=cent_in_full,
        dist_in_full=dist_in_full,
        pos_um=full_tables["pos_um"],
        post_cnt_full=post_cnt_full,
        g_ld_full=full_tables["g_ld"],
        swc_med_g_prox=swc_med_g_prox,
        topology=topo,
    )

    has_swc_full = np.zeros(n_full, dtype=np.uint8)
    has_roi_full = (np.sum(syn_in_full > 0.0, axis=1) > 0).astype(np.uint8)
    has_roi_full[post_cnt_full > 0.0] = 1
    swc_len_full = np.zeros(n_full, dtype=np.float32)
    swc_area_full = np.zeros(n_full, dtype=np.float32)
    swc_strahler_full = np.zeros(n_full, dtype=np.uint8)

    # Overlay exact real 3D `.swc` 2-level Rall cable parameters onto all parsed hub neurons!
    bid_to_full_idx = {int(b): i for i, b in enumerate(full_body_ids)}
    for bid, res in parsed_swc.items():
        idx = bid_to_full_idx.get(bid, -1)
        if idx < 0:
            continue
        c_f, g_ax, cent = _align_swc_branches_to_pathways(
            res, syn_in_full[idx], cent_in_full[idx]
        )
        cap_frac_full[idx] = c_f
        g_ax_full[idx] = g_ax
        centroid_full[idx] = cent
        has_swc_full[idx] = 1
        swc_len_full[idx] = float(res["total_len_um"])
        swc_area_full[idx] = float(res["total_area_um2"])
        swc_strahler_full[idx] = int(res["max_strahler"])

    # 8. Slice & save compact compressed Schema v2 `.npz` caches for every requested preset
    preset_reports: dict[str, Any] = {}
    for preset in presets:
        p_npz, _ = preset_cache_paths(preset, d)
        if not p_npz.exists():
            if not quiet:
                print(f"[flynet.dendrites] Skipping missing preset {preset}: {p_npz}")
            continue
        p_bids = np.load(str(p_npz), allow_pickle=False)["body_ids"].astype(np.int64)
        p_idx = np.array([bid_to_full_idx[int(b)] for b in p_bids], dtype=np.int32)

        out_p = dendrite_cache_path(preset, d)
        pre_b_p = pre_branch_full[p_idx]
        np.savez_compressed(
            str(out_p),
            schema_version=np.array([DENDRITE_CACHE_SCHEMA_VERSION], dtype=np.int32),
            n_neurons=np.array([len(p_bids)], dtype=np.int32),
            n_branches=np.array([NUM_BRANCHES], dtype=np.int32),
            n_primary_branches=np.array([n_primary], dtype=np.int32),
            topology=np.array([topo], dtype="<U8"),
            branch_parent_id=parent_id_arr,
            branch_names=branch_names_arr,
            pathway_names=pathway_names_arr,
            body_ids=p_bids,
            pre_branch_id=pre_b_p,
            pre_to_branch_id=pre_b_p,
            branch_cap_frac=cap_frac_full[p_idx],
            branch_g_ax_nS=g_ax_full[p_idx],
            branch_centroid_um=centroid_full[p_idx],
            branch_syn_frac=branch_syn_frac_full[p_idx],
            has_swc=has_swc_full[p_idx],
            has_roi_arbors=has_roi_full[p_idx],
            swc_total_len_um=swc_len_full[p_idx],
            swc_total_area_um2=swc_area_full[p_idx],
            swc_max_strahler=swc_strahler_full[p_idx],
            body_post_count=post_cnt_full[p_idx],
            body_pre_count=pre_cnt_full[p_idx],
        )
        size_mb = out_p.stat().st_size / (1024 * 1024)
        n_swc_p = int(has_swc_full[p_idx].sum())
        n_roi_p = int(has_roi_full[p_idx].sum())
        g_p = g_ax_full[p_idx]
        mean_gp = float(g_p[:, :n_primary].mean())
        mean_gd = float(g_p[:, n_primary:].mean())
        preset_reports[preset] = {
            "path": str(out_p),
            "size_mb": round(size_mb, 3),
            "topology": topo,
            "n_branches": NUM_BRANCHES,
            "n_neurons": int(len(p_bids)),
            "n_swc_hubs": n_swc_p,
            "n_roi_branched": n_roi_p,
            "mean_g_ax_prox_nS": round(mean_gp, 4),
            "mean_g_ax_dist_nS": round(mean_gd, 4),
            "mean_g_ax_nS": round(float(g_p.mean()), 4),
        }
        if not quiet:
            print(
                f"[flynet.dendrites] Saved {out_p.name} ({size_mb:.2f} MB, v{DENDRITE_CACHE_SCHEMA_VERSION} {topo}): "
                f"{len(p_bids):,} neurons, {n_swc_p:,} real .swc hubs, "
                f"{n_roi_p:,} ROI-branched, mean g_prox={mean_gp:.2f} / g_dist={mean_gd:.2f} nS"
            )

    summary = {
        "schema_version": DENDRITE_CACHE_SCHEMA_VERSION,
        "topology": topo,
        "n_branches": NUM_BRANCHES,
        "hub_selection_counts": hub_counts,
        "swc_download_stats": swc_dl_stats,
        "n_swc_discovered_total": int(len(swc_paths)),
        "n_swc_parsed_total": int(len(parsed_swc)),
        "swc_median_g_ax_prox_nS": round(swc_med_g_prox, 4),
        "swc_median_g_ax_dist_nS": round(swc_med_g_dist, 4),
        "swc_median_g_ax_nS": round(swc_med_g_ax, 4),
        "presets": preset_reports,
        "total_seconds": round(time.perf_counter() - t_all, 2),
    }
    return summary


def _upgrade_v1_dendrite_tables(
    tables: dict[str, np.ndarray],
    *,
    topology: str = DEFAULT_TOPOLOGY,
) -> dict[str, np.ndarray]:
    """Upgrade a legacy `schema_version == 1` (`B = 4`) dendrite table dict on the fly
    into a valid `schema_version == 2` (`B = 8`) hierarchical 2-level table dict.

    Splits each `B = 4` branch `35% / 65%` into proximal/distal compartments with
    `g_dist = 0.42 * g_prox` and `branch_parent_id = [-1, -1, -1, -1, 0, 1, 2, 3]`
    (or `[-1, -1, 0, 0, 0, 1, 1, 1]` when `topology="2p6d"`).
    """
    topo = str(topology).lower()
    if topo not in VALID_TOPOLOGIES:
        raise ValueError(f"Unsupported topology '{topology}'; expected one of {VALID_TOPOLOGIES}")

    out = dict(tables)
    cap_4 = np.asarray(tables["branch_cap_frac"], dtype=np.float64)
    g_4 = np.asarray(tables["branch_g_ax_nS"], dtype=np.float64)
    cent_4 = np.asarray(tables["branch_centroid_um"], dtype=np.float64)

    if cap_4.ndim == 2 and cap_4.shape[1] == NUM_PATHWAYS:
        g_prox_4 = np.clip(g_4, MIN_G_AX_PROX_NS, MAX_G_AX_PROX_NS)
        g_dist_4 = np.clip(DIST_FALLBACK_TAPER_RATIO * g_prox_4, MIN_G_AX_DIST_NS, MAX_G_AX_DIST_NS)
        trunk_est = np.mean(cent_4, axis=1, keepdims=True)
        cent_prox_4 = 0.65 * trunk_est + 0.35 * cent_4

        if topo == "4p4d":
            cap_8 = np.concatenate(
                [PROXIMAL_AREA_FRAC * cap_4, DISTAL_AREA_FRAC * cap_4],
                axis=1,
            )
            g_8 = np.concatenate([g_prox_4, g_dist_4], axis=1)
            cent_8 = np.concatenate([cent_prox_4, cent_4], axis=1)
        else:
            f0 = cap_4[:, 0] + cap_4[:, 1]
            f1 = cap_4[:, 2] + cap_4[:, 3]
            cap_8 = np.stack(
                [
                    PROXIMAL_AREA_FRAC * f0,
                    PROXIMAL_AREA_FRAC * f1,
                    DISTAL_AREA_FRAC * (0.40 * cap_4[:, 0] + 0.10 * f0),
                    DISTAL_AREA_FRAC * (0.40 * cap_4[:, 1] + 0.10 * f0),
                    DISTAL_AREA_FRAC * (0.40 * f0),
                    DISTAL_AREA_FRAC * (0.40 * cap_4[:, 2] + 0.10 * f1),
                    DISTAL_AREA_FRAC * (0.40 * cap_4[:, 3] + 0.10 * f1),
                    DISTAL_AREA_FRAC * (0.40 * f1),
                ],
                axis=1,
            )
            gp0 = 0.5 * (g_prox_4[:, 0] + g_prox_4[:, 1])
            gp1 = 0.5 * (g_prox_4[:, 2] + g_prox_4[:, 3])
            gd0 = 0.5 * (g_dist_4[:, 0] + g_dist_4[:, 1])
            gd1 = 0.5 * (g_dist_4[:, 2] + g_dist_4[:, 3])
            g_8 = np.stack(
                [gp0, gp1, g_dist_4[:, 0], g_dist_4[:, 1], gd0, g_dist_4[:, 2], g_dist_4[:, 3], gd1],
                axis=1,
            )
            cp0 = 0.5 * (cent_prox_4[:, 0] + cent_prox_4[:, 1])
            cp1 = 0.5 * (cent_prox_4[:, 2] + cent_prox_4[:, 3])
            cd0 = 0.5 * (cent_4[:, 0] + cent_4[:, 1])
            cd1 = 0.5 * (cent_4[:, 2] + cent_4[:, 3])
            cent_8 = np.stack(
                [cp0, cp1, cent_4[:, 0], cent_4[:, 1], cd0, cent_4[:, 2], cent_4[:, 3], cd1],
                axis=1,
            )

        out["branch_cap_frac"] = _normalize_cap_frac_with_floor(cap_8, min_frac=MIN_BRANCH_CAP_FRAC).astype(np.float32)
        out["branch_g_ax_nS"] = g_8.astype(np.float32)
        out["branch_centroid_um"] = cent_8.astype(np.float32)

    n_primary = 4 if topo == "4p4d" else 2
    out["schema_version"] = np.array([DENDRITE_CACHE_SCHEMA_VERSION], dtype=np.int32)
    out["n_branches"] = np.array([NUM_BRANCHES], dtype=np.int32)
    out["n_primary_branches"] = np.array([n_primary], dtype=np.int32)
    out["topology"] = np.array([topo], dtype="<U8")
    out["branch_parent_id"] = branch_parent_id_for_topology(topo)
    out["branch_names"] = np.asarray(branch_names_for_topology(topo), dtype="<U32")
    out["pathway_names"] = np.asarray(PATHWAY_NAMES, dtype="<U32")
    if "pre_to_branch_id" not in out and "pre_branch_id" in out:
        out["pre_to_branch_id"] = out["pre_branch_id"].astype(np.uint8, copy=False)
    return out


def _raw_dendrite_build_inputs_available(data_dir: Path) -> bool:
    """Return True if raw `full_malecns` preset + `connectome-weights` exist for cache rebuild."""
    full_npz_p, _ = preset_cache_paths("full_malecns", data_dir)
    w_path = data_dir / MALECNS_FILES["weights"]
    return full_npz_p.exists() and w_path.exists()


def load_dendrite_tables(
    preset: PresetName,
    data_dir: Path | str | None = None,
    *,
    auto_build: bool = False,
    force_rebuild: bool = False,
    topology: str = DEFAULT_TOPOLOGY,
) -> dict[str, np.ndarray]:
    """Load compiled `flynet_3d_dendrites_<preset>.npz` tables for `MultiBranchDendriticTree`.

    - Rebuilds on disk when `force_rebuild=True` or when `auto_build=True` and the cache
      is missing or has `schema_version < 2` (when raw MaleCNS inputs are present).
    - Cleanly auto-upgrades any legacy `schema_version == 1` (`B = 4`) cache on the fly
      into `schema_version == 2` (`B = 8`) when loaded without rebuilding.
    """
    d = resolve_data_dir(data_dir)
    p = dendrite_cache_path(preset, d)

    if force_rebuild:
        build_dendrite_caches(
            data_dir=d,
            presets=(preset,),
            topology=topology,
            download_stats=False,
            download_swc=False,
            quiet=True,
        )
    elif not p.exists():
        if auto_build:
            build_dendrite_caches(
                data_dir=d,
                presets=(preset,),
                topology=topology,
                download_stats=False,
                download_swc=False,
                quiet=True,
            )
        if not p.exists():
            raise FileNotFoundError(
                f"Missing compiled 3D dendrite cache: {p}\n"
                "Run `python -m flynet.data.dendrite_builder --all` to download and build."
            )

    with np.load(str(p), allow_pickle=False) as npz:
        tables = {k: npz[k] for k in npz.files}

    ver = int(tables["schema_version"][0]) if "schema_version" in tables else 1
    loaded_topo = str(tables["topology"][0]).lower() if "topology" in tables else str(topology).lower()
    want_topo = str(topology).lower()
    topo_mismatch = (ver >= DENDRITE_CACHE_SCHEMA_VERSION) and (loaded_topo != want_topo)
    if ver < DENDRITE_CACHE_SCHEMA_VERSION or topo_mismatch:
        if auto_build and _raw_dendrite_build_inputs_available(d):
            build_dendrite_caches(
                data_dir=d,
                presets=(preset,),
                topology=topology,
                download_stats=False,
                download_swc=False,
                quiet=True,
            )
            with np.load(str(p), allow_pickle=False) as npz:
                tables = {k: npz[k] for k in npz.files}
        elif topo_mismatch:
            raise ValueError(
                f"Dendrite cache topology mismatch for preset {preset!r}: cache has {loaded_topo!r}, requested {want_topo!r}"
            )
        else:
            tables = _upgrade_v1_dendrite_tables(tables, topology=topology)

    # Ensure Schema v2 metadata keys are always populated
    if "branch_parent_id" not in tables:
        tables["branch_parent_id"] = branch_parent_id_for_topology(topology)
    if "pre_to_branch_id" not in tables and "pre_branch_id" in tables:
        tables["pre_to_branch_id"] = tables["pre_branch_id"].astype(np.uint8, copy=False)
    if "pathway_names" not in tables:
        tables["pathway_names"] = np.asarray(PATHWAY_NAMES, dtype="<U32")
    if "branch_names" not in tables:
        topo_loaded = str(tables["topology"][0]) if "topology" in tables else topology
        tables["branch_names"] = np.asarray(branch_names_for_topology(topo_loaded), dtype="<U32")
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flynet-dendrites",
        description="Download Janelia MaleCNS v1.0 3D .swc hub skeletons + body-stats and compile Schema v2 8-branch dendrite caches.",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Target MaleCNS data directory")
    parser.add_argument("--all", action="store_true", help="Download body-stats + SWC hubs and compile all 3 presets")
    parser.add_argument("--download-stats", action="store_true", help="Download body-stats feather")
    parser.add_argument("--download-swc", action="store_true", help="Download ~3,000 real .swc hub skeletons")
    parser.add_argument("--build", action="store_true", help="Compile flynet_3d_dendrites_<preset>.npz caches")
    parser.add_argument("--preset", type=str, choices=list(VALID_PRESETS), default=None, help="Compile a single preset")
    parser.add_argument(
        "--topology",
        type=str,
        choices=list(VALID_TOPOLOGIES),
        default=DEFAULT_TOPOLOGY,
        help="Hierarchical 2-level branch topology: 4p4d (default) or 2p6d",
    )
    parser.add_argument("--workers", type=int, default=32, help="Download worker threads (default: 32)")
    parser.add_argument("--force", action="store_true", help="Force re-download of cached files")
    args = parser.parse_args(argv)

    if not (args.all or args.download_stats or args.download_swc or args.build or args.preset):
        args.all = True

    presets = (args.preset,) if args.preset else VALID_PRESETS
    summary = build_dendrite_caches(
        data_dir=args.data_dir,
        presets=presets,
        topology=args.topology,
        download_stats=(args.all or args.download_stats),
        download_swc=(args.all or args.download_swc),
        max_workers=args.workers,
        force_download=args.force,
        quiet=False,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
