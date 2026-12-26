"""Janelia MaleCNS v1.0 3D SWC Hub Skeleton & Whole-CNS ROI Multi-Branch Dendrite Compiler.

Downloads and compiles real 3D biophysical multi-branch dendritic geometry across
all 164,587 traced neurons of the Janelia MaleCNS v1.0 connectome:

  A. Whole-CNS body synaptic/arbor statistics (`body-stats-male-cns-v1.0-minconf-0.5.feather`)
     combined with all 25.56M directed EM synaptic edges (`connectome-weights`) to
     parameterize `B = 4` anatomical pathway dendritic arbors for every neuron.
  B. Real 3D `.swc` micron-scale skeletons from Janelia DVID public GCS exports for
     the ~2,900+ major CNS integrator hubs:
       - All 1,314 Descending Neurons (`superclass == "descending_neuron"`)
       - All 97 Mushroom Body Output Neurons (`MBON*`)
       - All 387 6-leg Motor Neurons (`mn_leg_id >= 0`) + `MN9` + `TTMn`
       - Central Complex & steering hubs (`EPG`, `Delta7`, `PEN`, `PFL1/2/3`,
         `ER*`, `ExR*`, top 250 `LAL*`, `pC1*`, `pIP10`, `aPN1`)
       - Representative ~300 `VPN` & `T4/T5` visual motion neurons
  C. Strahler-order subtree decomposition & Rall equivalent cylindrical cable reduction
     (`R_i = 150 Ohm*cm`, `C_m = 1.0 uF/cm^2`, `8 nm -> um` exact voxel scaling)
     producing compact compressed `.npz` caches for all 3 FlyNet presets:
       - `data/malecns_v1/flynet_3d_dendrites_lite_6k.npz`
       - `data/malecns_v1/flynet_3d_dendrites_fast_75k.npz`
       - `data/malecns_v1/flynet_3d_dendrites_full_malecns.npz`

Canonical `B = 4` Segregated Pathway Branch Mapping (`pre_branch_id` in `0..3`):
  - Branch 0: Visual (`OL / AOTU / SLP / LO / ME / LA / VPN / T4-T5 / OCG`)
  - Branch 1: Memory, Olfactory & Compass (`MB / AL / LH / CX / KC / MBON / ORN / ALPN`)
  - Branch 2: Auditory, Mechanosensory, Gustatory & SEZ (`AMMC / WED / SEZ / JO / GRN / LAL`)
  - Branch 3: Ascending, Proprioceptive & VNC (`VNC / AN / Leg SN / VNC IN / DN`)

CLI usage:
    python -m flynet.data.dendrite_builder --all
    python -m flynet.data.dendrite_builder --download-stats --download-swc --build
"""
from __future__ import annotations

import argparse
import concurrent.futures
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

DENDRITE_CACHE_SCHEMA_VERSION: Final[int] = 1
NUM_BRANCHES: Final[int] = 4

BRANCH_NAMES: Final[tuple[str, ...]] = (
    "Visual_OL_AOTU_SLP",          # 0
    "Memory_Olfactory_MB_AL_LH",   # 1
    "Auditory_Mech_AMMC_WED_SEZ",  # 2
    "Ascending_Proprio_VNC_AN",    # 3
)

# MaleCNS v1.0 isotropic 8 nm voxels -> micrometers (um)
VOXEL_TO_UM: Final[float] = 0.008

# Cytoplasmic axial resistivity R_i = 150 Ohm*cm = 1.5e-3 GOhm*um
R_I_OHM_CM: Final[float] = 150.0
R_I_GOHM_UM: Final[float] = R_I_OHM_CM * 1e-5  # 150 * 1e4 Ohm*um * 1e-9 GOhm/Ohm = 1.5e-3 GOhm*um

# Specific membrane capacitance C_m = 1.0 uF/cm^2 = 0.01 pF/um^2
C_M_UF_PER_CM2: Final[float] = 1.0
C_M_PF_PER_UM2: Final[float] = C_M_UF_PER_CM2 * 0.01

# Physical bounds for parsed cylindrical SWC segments & reduced branch parameters
MIN_RADIUS_UM: Final[float] = 0.08
MAX_RADIUS_UM: Final[float] = 10.0
MIN_BRANCH_CAP_FRAC: Final[float] = 0.06
MIN_G_AX_NS: Final[float] = 0.12
MAX_G_AX_NS: Final[float] = 12.0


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


def reduce_swc_to_rall_branches(
    path: Path,
    num_branches: int = NUM_BRANCHES,
) -> dict[str, Any] | None:
    """Reduce a real 3D `.swc` skeleton to `B = 4` Rall equivalent dendritic branches.

    Computes exact cylindrical segment geometry (`R_i = 150 Ohm*cm`, `C_m = 1.0 uF/cm^2`),
    topological Strahler orders, recursive primary-subtree partitioning off the trunk,
    per-branch capacitance fractions `f_C`, electrotonic axial coupling conductances
    `g_ax_nS`, and area-weighted 3D centroids `(x, y, z)` in `um`.
    """
    parsed = parse_swc_file(path)
    if parsed is None:
        return None

    xyz_um, rad_um, par_idx = parsed
    m = len(par_idx)

    # Build children adjacency list
    children: list[list[int]] = [[] for _ in range(m)]
    roots: list[int] = []
    for i in range(m):
        p = int(par_idx[i])
        if p >= 0:
            children[p].append(i)
        else:
            roots.append(i)
    if not roots:
        roots = [0]
        par_idx[0] = -1

    # Cylindrical segment length, surface area, and axial resistance (GOhm)
    seg_len = np.zeros(m, dtype=np.float64)
    seg_area = np.zeros(m, dtype=np.float64)
    seg_rax = np.zeros(m, dtype=np.float64)

    valid = par_idx >= 0
    if np.any(valid):
        p_v = par_idx[valid]
        diff = xyz_um[valid] - xyz_um[p_v]
        L = np.sqrt(np.sum(diff * diff, axis=1))
        r_bar = 0.5 * (rad_um[valid] + rad_um[p_v])
        seg_len[valid] = L
        # Exclude passive unipolar soma-bulb spheres (r > 1.85 um; modeled explicitly by c_soma/g_cbf!)
        soma_bulb = r_bar > 1.85
        seg_area[valid] = np.where(soma_bulb, 0.05, 1.0) * (2.0 * math.pi * r_bar * L)
        # R_ax = R_i * L / (pi * r^2) [GOhm]
        seg_rax[valid] = (R_I_GOHM_UM * L) / (math.pi * r_bar * r_bar)

    # Tiny epsilon weight on root nodes (passive soma sphere is modeled by c_soma, not dendritic branches)
    for rt in roots:
        r_rt = min(float(rad_um[rt]), 0.75)
        seg_area[rt] = max(seg_area[rt], 4.0 * math.pi * r_rt * r_rt)

    # Topological post-order traversal across all connected components
    order_top: list[int] = []
    visited = np.zeros(m, dtype=bool)
    comp_id = np.full(m, -1, dtype=np.int32)
    r_path_root = np.zeros(m, dtype=np.float64)

    for c_idx, rt in enumerate(roots):
        stack = [rt]
        visited[rt] = True
        comp_id[rt] = c_idx
        while stack:
            u = stack.pop()
            order_top.append(u)
            ru = r_path_root[u]
            for ch in children[u]:
                if not visited[ch]:
                    visited[ch] = True
                    comp_id[ch] = c_idx
                    r_path_root[ch] = ru + seg_rax[ch]
                    stack.append(ch)

    # Handle any unreachable cyclic nodes (rare corrupted SWCs)
    if len(order_top) < m:
        for i in range(m):
            if not visited[i]:
                visited[i] = True
                par_idx[i] = -1
                order_top.append(i)

    # Bottom-up Strahler order & cumulative subtree surface area
    strahler = np.ones(m, dtype=np.int16)
    sub_area = seg_area.copy()
    for u in reversed(order_top):
        chs = children[u]
        if not chs:
            continue
        max_s = 0
        cnt_max = 0
        a_sum = seg_area[u]
        for ch in chs:
            a_sum += sub_area[ch]
            sc_ch = int(strahler[ch])
            if sc_ch > max_s:
                max_s = sc_ch
                cnt_max = 1
            elif sc_ch == max_s:
                cnt_max += 1
        sub_area[u] = a_sum
        strahler[u] = max_s + 1 if cnt_max >= 2 else max_s

    total_area = float(np.sum(seg_area))
    total_len = float(np.sum(seg_len))
    max_strahler = int(np.max(strahler))
    if total_area <= 1e-6:
        return None

    # Identify primary tree root (largest-area connected component)
    best_root = max(roots, key=lambda r: float(sub_area[r]))

    # Partition tree into `B` major primary dendritic subtrees by iteratively splitting
    # the highest-area cluster at its primary bifurcation node (highest min-child area).
    # Track branch membership via node sets.
    def _subtree_nodes(root_u: int) -> list[int]:
        out: list[int] = []
        st = [root_u]
        while st:
            cur = st.pop()
            out.append(cur)
            st.extend(children[cur])
        return out

    # Start with each connected component as a cluster (dominant component first)
    clusters: list[tuple[int, np.ndarray]] = []
    for rt in sorted(roots, key=lambda r: -float(sub_area[r])):
        nds = np.asarray(_subtree_nodes(rt), dtype=np.int32)
        if len(nds) > 0:
            clusters.append((rt, nds))

    # Keep top `num_branches` components if > num_branches disconnected components exist
    while len(clusters) > num_branches:
        # Merge smallest cluster into the spatially nearest larger cluster
        clusters.sort(key=lambda c: float(np.sum(seg_area[c[1]])))
        small_rt, small_nds = clusters.pop(0)
        small_c = np.average(xyz_um[small_nds], axis=0, weights=np.maximum(seg_area[small_nds], 1e-6))
        best_j = 0
        best_d = float("inf")
        for j, (_, nds_j) in enumerate(clusters):
            cj = np.average(xyz_um[nds_j], axis=0, weights=np.maximum(seg_area[nds_j], 1e-6))
            d = float(np.linalg.norm(small_c - cj))
            if d < best_d:
                best_d = d
                best_j = j
        rt_j, nds_j = clusters[best_j]
        clusters[best_j] = (rt_j, np.concatenate([nds_j, small_nds]))

    # Iteratively split largest cluster at its best primary dendritic bifurcation
    split_guard = 0
    while len(clusters) < num_branches and split_guard < 12:
        split_guard += 1
        # Pick largest cluster with >= 4 nodes
        cand_idx = max(
            range(len(clusters)),
            key=lambda j: float(np.sum(seg_area[clusters[j][1]])) if len(clusters[j][1]) >= 4 else -1.0,
        )
        rt_c, nds_c = clusters[cand_idx]
        if len(nds_c) < 4:
            break

        c_total_a = float(np.sum(seg_area[nds_c]))
        # Exact bottom-up area within this cluster
        best_cut_node = -1
        best_balance = 0.0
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

        for u in nds_c:
            u_i = int(u)
            if u_i == rt_c:
                continue
            a_u = float(local_sub_a[u_i])
            bal = min(a_u, c_total_a - a_u)
            # Small preference for true bifurcation daughters (Strahler primary branches)
            p_u = int(par_idx[u_i])
            n_sib = sum(1 for ch in children[p_u] if in_c[ch]) if p_u >= 0 else 1
            score = bal * (1.15 if n_sib >= 2 else 0.90)
            if score > best_balance and bal >= 0.04 * c_total_a:
                best_balance = score
                best_cut_node = u_i

        if best_cut_node < 0:
            # Spatial PCA bisection fallback if skeleton is an unbranched neurite
            pts = xyz_um[nds_c]
            ctr = pts.mean(axis=0)
            cov = np.cov((pts - ctr).T) if len(pts) > 2 else np.eye(3)
            eigvals, eigvecs = np.linalg.eigh(cov)
            proj = (pts - ctr) @ eigvecs[:, -1]
            med = float(np.median(proj))
            left = nds_c[proj <= med]
            right = nds_c[proj > med]
            if len(left) == 0 or len(right) == 0:
                half = len(nds_c) // 2
                left, right = nds_c[:half], nds_c[half:]
            clusters[cand_idx] = (int(left[0]), left)
            clusters.append((int(right[0]), right))
        else:
            # Extract `best_cut_node` subtree restricted to `in_c`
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
            clusters[cand_idx] = (rt_c, rem_arr)
            clusters.append((best_cut_node, sub_arr))

    # Ensure exact `num_branches` clusters (pad by splitting largest if needed)
    while len(clusters) < num_branches:
        cand_idx = max(range(len(clusters)), key=lambda j: len(clusters[j][1]))
        rt_c, nds_c = clusters[cand_idx]
        if len(nds_c) >= 2:
            half = len(nds_c) // 2
            clusters[cand_idx] = (rt_c, nds_c[:half])
            clusters.append((int(nds_c[half]), nds_c[half:]))
        else:
            clusters.append((rt_c, nds_c.copy()))

    # Compute trunk anchor resistance (median R_path of highest-Strahler primary trunk)
    trunk_mask = strahler >= max(1, max_strahler - 1)
    r_trunk_anchor = float(np.median(r_path_root[trunk_mask])) if np.any(trunk_mask) else 0.0

    cap_raw = np.zeros(num_branches, dtype=np.float64)
    g_ax_nS = np.zeros(num_branches, dtype=np.float64)
    centroids_um = np.zeros((num_branches, 3), dtype=np.float64)

    for b, (rt_b, nds_b) in enumerate(clusters[:num_branches]):
        w_a = np.maximum(seg_area[nds_b], 1e-6)
        a_b = float(np.sum(w_a))
        cap_raw[b] = a_b
        centroids_um[b] = np.average(xyz_um[nds_b], axis=0, weights=w_a)

        # Electrotonic axial resistance from branch trunk attachment (and trunk anchor)
        # to area-weighted synaptic arbor of branch b (in GOhm -> g_ax = 1 / R_eff in nS!)
        r_attach = float(r_path_root[rt_b])
        dr_internal = np.abs(r_path_root[nds_b] - r_attach)
        r_branch_int = float(np.average(dr_internal, weights=w_a))
        r_to_trunk = abs(r_attach - r_trunk_anchor)
        # Rall parallel equivalent reduction: parallel daughter branches reduce effective
        # series resistance compared to a single unbranched wire by ~sqrt(n_tips) / Strahler factor
        branch_strahler = float(np.max(strahler[nds_b])) if len(nds_b) > 0 else 1.0
        parallel_factor = max(1.0, 0.75 * branch_strahler)
        r_eff_gohm = (r_to_trunk + 0.55 * r_branch_int) / parallel_factor
        # Floor effective resistance using physical 10 um primary neurite neck (r = 0.5 um -> 0.019 GOhm)
        r_eff_gohm = max(r_eff_gohm, 1.0 / MAX_G_AX_NS)
        g_ax_nS[b] = float(np.clip(1.0 / r_eff_gohm, MIN_G_AX_NS, MAX_G_AX_NS))

    # Normalize capacitance fractions with smooth floor so every branch is well-conditioned
    f_c = cap_raw / max(float(np.sum(cap_raw)), 1e-9)
    f_c = np.maximum(f_c, MIN_BRANCH_CAP_FRAC)
    f_c = f_c / float(np.sum(f_c))

    return {
        "cap_frac": f_c.astype(np.float32),
        "g_ax_nS": g_ax_nS.astype(np.float32),
        "centroid_um": centroids_um.astype(np.float32),
        "total_len_um": float(total_len),
        "total_area_um2": float(total_area),
        "max_strahler": int(min(255, max_strahler)),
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

    syn_in = np.zeros((n, NUM_BRANCHES), dtype=np.float64)
    cent_in = np.zeros((n, NUM_BRANCHES, 3), dtype=np.float64)
    dist_in = np.zeros((n, NUM_BRANCHES), dtype=np.float64)

    for b in range(NUM_BRANCHES):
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
    for b in range(NUM_BRANCHES):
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
    """Match the 4 extracted SWC primary subtrees to canonical pathway slots `0..3`
    via optimal Hungarian 4x4 assignment on 3D centroid distance.
    """
    swc_c = swc_res["centroid_um"].astype(np.float64)  # (4, 3)
    # Cost matrix: distance from pathway b input centroid to SWC subtree k centroid
    cost = np.zeros((NUM_BRANCHES, NUM_BRANCHES), dtype=np.float64)
    w_syn = np.maximum(syn_in_4.astype(np.float64), 1.0)
    w_norm = w_syn / float(np.sum(w_syn))
    for b in range(NUM_BRANCHES):
        for k in range(NUM_BRANCHES):
            d = float(np.linalg.norm(cent_in_4[b] - swc_c[k]))
            # Weight distance by pathway synaptic prominence so dominant pathways lock onto nearest subtree
            cost[b, k] = d * (0.35 + 1.65 * w_norm[b])

    _, col_ind = linear_sum_assignment(cost)
    cap_f = swc_res["cap_frac"][col_ind].copy()
    g_ax = swc_res["g_ax_nS"][col_ind].copy()
    cent = swc_res["centroid_um"][col_ind].copy()
    return cap_f, g_ax, cent


def build_dendrite_caches(
    data_dir: Path | str | None = None,
    *,
    presets: tuple[PresetName, ...] = VALID_PRESETS,
    download_stats: bool = True,
    download_swc: bool = True,
    max_workers: int = 32,
    force_download: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """Download real MaleCNS geometry and compile 3D multi-branch caches for all presets."""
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

    # 3. Select & download real 3D `.swc` skeletons for ~2,900+ major integrator hubs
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

    # 4. Deterministic presynaptic pathway branch assignment (0..3) across all 164,587 neurons
    pre_branch_full = assign_presynaptic_branch_ids(
        superclasses=full_tables["superclasses"],
        cell_types=full_tables["cell_types"],
        flywire_types=full_tables["flywire_types"],
        pos_um=full_tables["pos_um"],
    )

    # 5. Align `body-stats` (`post`, `pre`, `synweight`) + aggregate all 25.56M EM synapses into 4 arbors
    post_cnt_full, pre_cnt_full, synw_full = _load_body_stats_aligned(d, full_body_ids, quiet=quiet)
    # Fill any unmatched cells with preset synapse sums
    miss_stats = post_cnt_full <= 0.0
    post_cnt_full[miss_stats] = np.maximum(full_tables["in_syn"][miss_stats], 1.0)
    pre_cnt_full[miss_stats] = np.maximum(full_tables["out_syn"][miss_stats], 0.0)

    syn_in_full, cent_in_full, dist_in_full = _compute_whole_cns_pathway_arbors(
        d, full_body_ids, pre_branch_full, full_tables["pos_um"], quiet=quiet
    )

    # 6. Parse all downloaded `.swc` skeletons in parallel via ThreadPoolExecutor (numpy releases GIL)
    swc_dir = d / "swc_hubs"
    swc_paths = [(int(bid), swc_dir / f"{int(bid)}.swc") for bid in hub_bids if (swc_dir / f"{int(bid)}.swc").exists()]
    t_parse = time.perf_counter()
    parsed_swc: dict[int, dict[str, Any]] = {}

    def _parse_job(item: tuple[int, Path]) -> tuple[int, dict[str, Any] | None]:
        bid, p = item
        return bid, reduce_swc_to_rall_branches(p, num_branches=NUM_BRANCHES)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, max_workers)) as pool:
        for bid, res in pool.map(_parse_job, swc_paths):
            if res is not None:
                parsed_swc[bid] = res

    if not quiet:
        print(
            f"[flynet.dendrites] Parsed {len(parsed_swc):,}/{len(swc_paths):,} real 3D .swc hub skeletons "
            f"in {time.perf_counter() - t_parse:.2f}s"
        )

    # 7. Calibrate ROI-based Rall cable parameterization for non-SWC neurons using real SWC median
    if parsed_swc:
        swc_g_vals = np.concatenate([r["g_ax_nS"] for r in parsed_swc.values()])
        swc_med_g_ax = float(np.median(swc_g_vals))
    else:
        swc_med_g_ax = 1.80

    # Initialize whole-CNS arrays from `body-stats` + 4-pathway EM arbor distributions
    branch_syn_sum = np.maximum(np.sum(syn_in_full, axis=1, keepdims=True), 1.0)
    branch_syn_frac_full = (syn_in_full / branch_syn_sum).astype(np.float32)

    # Capacitance fraction f_{C,b}: weighted blend of EM pathway input distribution + smooth baseline
    cap_raw = syn_in_full + 0.12 * branch_syn_sum
    cap_frac_full = (cap_raw / np.maximum(np.sum(cap_raw, axis=1, keepdims=True), 1e-6)).astype(np.float32)
    cap_frac_full = np.maximum(cap_frac_full, MIN_BRANCH_CAP_FRAC)
    cap_frac_full /= np.sum(cap_frac_full, axis=1, keepdims=True)

    # Electrotonic axial coupling conductance g_{ax,b} (nS) for non-SWC neurons:
    # Scales with arbor conductance (post PSD count & FlyCellAtlas g_ld) and inversely with
    # 3D electrotonic path distance `dist_in_full` (longer distal arbors -> tighter isolation!).
    g_ld_full = full_tables["g_ld"].astype(np.float32)
    arbor_size_scale = np.clip((np.log1p(post_cnt_full) / math.log1p(600.0)) ** 0.55, 0.55, 2.2)
    dist_clipped = np.clip(dist_in_full, 12.0, 260.0)
    # Reference 50 um branch length gives ~swc_med_g_ax * arbor_scale
    g_ax_full = (
        swc_med_g_ax
        * arbor_size_scale[:, None]
        * (50.0 / dist_clipped) ** 0.65
        * (0.65 + 0.70 * cap_frac_full * NUM_BRANCHES / 2.0)
    )
    # Anchor mildly to FlyCellAtlas dendritic leak scale so small KCs & giant DNs stay in physical RC range
    g_ax_full = np.clip(g_ax_full * np.clip(g_ld_full[:, None] / 0.65, 0.55, 2.5), MIN_G_AX_NS, MAX_G_AX_NS).astype(np.float32)

    centroid_full = cent_in_full.astype(np.float32)
    has_swc_full = np.zeros(n_full, dtype=np.uint8)
    has_roi_full = (np.sum(syn_in_full > 0.0, axis=1) > 0).astype(np.uint8)
    # Every neuron with body-stats PSDs also counts as ROI-branched
    has_roi_full[post_cnt_full > 0.0] = 1
    swc_len_full = np.zeros(n_full, dtype=np.float32)
    swc_area_full = np.zeros(n_full, dtype=np.float32)
    swc_strahler_full = np.zeros(n_full, dtype=np.uint8)

    # Overlay exact real 3D `.swc` Rall equivalent cable parameters onto all parsed hub neurons!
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

    # 8. Slice & save compact compressed `.npz` caches for every requested preset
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
        np.savez_compressed(
            str(out_p),
            schema_version=np.array([DENDRITE_CACHE_SCHEMA_VERSION], dtype=np.int32),
            n_neurons=np.array([len(p_bids)], dtype=np.int32),
            n_branches=np.array([NUM_BRANCHES], dtype=np.int32),
            body_ids=p_bids,
            pre_branch_id=pre_branch_full[p_idx],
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
        mean_g_p = float(g_ax_full[p_idx].mean())
        preset_reports[preset] = {
            "path": str(out_p),
            "size_mb": round(size_mb, 3),
            "n_neurons": int(len(p_bids)),
            "n_swc_hubs": n_swc_p,
            "n_roi_branched": n_roi_p,
            "mean_g_ax_nS": round(mean_g_p, 4),
        }
        if not quiet:
            print(
                f"[flynet.dendrites] Saved {out_p.name} ({size_mb:.2f} MB): "
                f"{len(p_bids):,} neurons, {n_swc_p:,} real .swc hubs, "
                f"{n_roi_p:,} ROI-branched, mean g_ax={mean_g_p:.3f} nS"
            )

    summary = {
        "hub_selection_counts": hub_counts,
        "swc_download_stats": swc_dl_stats,
        "n_swc_parsed_total": int(len(parsed_swc)),
        "swc_median_g_ax_nS": round(swc_med_g_ax, 4),
        "presets": preset_reports,
        "total_seconds": round(time.perf_counter() - t_all, 2),
    }
    return summary


def load_dendrite_tables(
    preset: PresetName,
    data_dir: Path | str | None = None,
    *,
    auto_build: bool = False,
) -> dict[str, np.ndarray]:
    """Load compiled `flynet_3d_dendrites_<preset>.npz` tables for `MultiBranchDendriticTree`."""
    p = dendrite_cache_path(preset, data_dir)
    if not p.exists():
        if auto_build:
            build_dendrite_caches(
                data_dir=data_dir,
                presets=(preset,),
                download_stats=False,
                download_swc=False,
                quiet=True,
            )
        if not p.exists():
            raise FileNotFoundError(
                f"Missing compiled 3D dendrite cache: {p}\n"
                "Run `python -m flynet.data.dendrite_builder --all` to download and build."
            )
    npz = np.load(str(p), allow_pickle=False)
    return {k: npz[k] for k in npz.files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flynet-dendrites",
        description="Download Janelia MaleCNS v1.0 3D .swc hub skeletons + body-stats and compile multi-branch dendrite caches.",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Target MaleCNS data directory")
    parser.add_argument("--all", action="store_true", help="Download body-stats + SWC hubs and compile all 3 presets")
    parser.add_argument("--download-stats", action="store_true", help="Download body-stats feather")
    parser.add_argument("--download-swc", action="store_true", help="Download ~3,000 real .swc hub skeletons")
    parser.add_argument("--build", action="store_true", help="Compile flynet_3d_dendrites_<preset>.npz caches")
    parser.add_argument("--preset", type=str, choices=list(VALID_PRESETS), default=None, help="Compile a single preset")
    parser.add_argument("--workers", type=int, default=32, help="Download worker threads (default: 32)")
    parser.add_argument("--force", action="store_true", help="Force re-download of cached files")
    args = parser.parse_args(argv)

    if not (args.all or args.download_stats or args.download_swc or args.build or args.preset):
        args.all = True

    presets = (args.preset,) if args.preset else VALID_PRESETS
    summary = build_dendrite_caches(
        data_dir=args.data_dir,
        presets=presets,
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
