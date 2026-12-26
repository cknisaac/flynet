"""Biophysical compound-eye vision and dorsal ocelli sensory input ports for FlyNet.

Implements:
  1. `CompoundEyeVisionPort`:
     - Accepts grayscale `(H, W)`, RGB `(H, W, 3)` (`uint8` `[0..255]` or `float32` `[0..1]`)
       of ANY resolution, OR a direct `(2, 721)` / `(2, 721, 3)` bilateral hexagonal ommatidial array.
     - Supports three physical viewing geometries (`vision_arena`):
         * `"panoramic_240"` — cylindrical panoramic arena with configurable horizontal FOV
           (default 240 deg) and ~15 deg frontal binocular overlap.
         * `"flat_screen"` — rectilinear perspective pinhole projection onto a flat display.
         * `"spherical_360"` — full 360 deg equirectangular spherical visual field (~330 deg
           combined binocular Drosophila coverage with rear blind sector).
     - Ommatidial Gaussian optical PSF (`Delta_rho = 5.2 deg` FWHM), 6-ommatidia Kirschfeld
       neural superposition (`R1-R6`), optional 2D mirror-symmetric PIP2 photomechanical
       rhabdomere microsaccades, and 30,000-microvillus stochastic `TRP/TRPL + Shaker/Shab`
       phototransduction with Ca2+/CaM Weber adaptation (~9-10x dynamic range).
     - Dual biological routing by `engine.preset`:
         * `"full_malecns"` (when native `R1-R8` retinotopy is present): drives MaleCNS v1.0's
           actual EM `R1-R8` photoreceptors (`R1-R6` luminance superposition, `R7` UV/blue from
           RGB `B`, `R8` green/pale-yellow from RGB `G`) via depolarizing `TRP/TRPL` `g_exc_nS`.
         * `"fast_75k"` / `"lite_6k"` (or fallback): runs fast 1 ms causal ON (`L1 -> Mi1/Tm3 -> T4a-d`)
           and OFF (`L2/L3 -> Tm1/2/4/9 -> T5a-d`) asymmetric 3-arm Reichardt/Hassenstein
           conductance filters across the 2x721 hex lattice and projects retinotopically onto
           `engine.get_retinotopy("VPN")` (`LC4`/`LPLC` looming, `LC10` small-object tracking,
           `T4`/`T5`/`LPTC` directional optic flow, `MeTu` skylight/compass).
  2. `DorsalOcelliPort`:
     - Samples dorsal sky irradiance `(3,)` `[L, C, R]` (or extracts it automatically from the
       dorsal top strip of the `vision` frame) through ultra-fast Weber-adapted phototransduction
       (`tau_1 = 2 ms`, `tau_2 = 10 ms`) into histaminergic OFF-flicker / horizon-roll modulation
       onto `"OCG"` giant ocellar neurons.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F

from flynet.types import VisionArenaMode

# ---------------------------------------------------------------------------
# Canonical 721-Column Hexagonal Ommatidial Lattice (Extent = 15)
# ---------------------------------------------------------------------------

FLYVIS_UV: tuple[tuple[int, int], ...] = tuple(
    (u, v)
    for u in range(-15, 16)
    for v in range(max(-15, -15 - u), min(15, 15 - u) + 1)
)
N_HEX_COLS: int = len(FLYVIS_UV)  # 721
assert N_HEX_COLS == 721

_FLYVIS_UV_ARR = np.asarray(FLYVIS_UV, dtype=np.float64)
_FLYVIS_UV_LOOKUP = {pt: i for i, pt in enumerate(FLYVIS_UV)}

# Regular-hex Euclidean coordinates (interommatidial spacing Delta_phi = 4.8 deg = 1.0 unit):
#   x_euc = v * sqrt(3)/2  (+medial/frontal, -lateral/peripheral)
#   y_euc = -(u + 0.5*v)   (+dorsal/up,      -ventral/down)
_HEX_X_EUC = (_FLYVIS_UV_ARR[:, 1] * (math.sqrt(3.0) * 0.5)).astype(np.float32)
_HEX_Y_EUC = (-(_FLYVIS_UV_ARR[:, 0] + 0.5 * _FLYVIS_UV_ARR[:, 1])).astype(np.float32)
_HEX_X_REL = (_HEX_X_EUC / float(np.max(np.abs(_HEX_X_EUC)))).astype(np.float32)  # [-1, +1]
_HEX_Y_REL = (_HEX_Y_EUC / float(np.max(np.abs(_HEX_Y_EUC)))).astype(np.float32)  # [-1, +1]

# 24 columnar graded COBA cell types for fast_75k / lite_6k optic lobe front-end
COLUMNAR_TYPES: tuple[str, ...] = (
    "L1", "L2", "L3", "L5", "Lai", "C2", "C3",
    "Mi1", "Tm3", "Mi4", "Mi9", "Tm1", "Tm2", "Tm4", "Tm9", "CT1",
    "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d",
)
COL_IDX: dict[str, int] = {name: i for i, name in enumerate(COLUMNAR_TYPES)}

# 14 optic feature channels projected retinotopically onto VPNs
# [0:Mi1, 1:Tm3, 2:Tm1, 3:Tm2, 4:L3, 5:T2, 6:T4a, 7:T4b, 8:T4c, 9:T4d, 10:T5a, 11:T5b, 12:T5c, 13:T5d]
N_OPTIC_CHANNELS: int = 14
OPTIC_CHANNEL_TYPES_14: tuple[str, ...] = (
    "Mi1", "Tm3", "Tm1", "Tm2", "L3", "T2",
    "T4a", "T4b", "T4c", "T4d",
    "T5a", "T5b", "T5c", "T5d",
)
_EM_VPN_MAP_MEM_CACHE: dict[str, dict[str, Any]] = {}


def _map_pq_to_hex_index(p: int, q: int) -> int:
    """Isomorphic MaleCNS/FlyWire `(p, q)` -> 721-column hex index `(u, v) = (-q, q - p)`."""
    exact = _FLYVIS_UV_LOOKUP.get((-q, q - p))
    if exact is not None:
        return int(exact)
    xc = float(q - p) * (math.sqrt(3.0) * 0.5)
    yc = 0.5 * float(p + q)
    d2 = (_HEX_X_EUC - xc) ** 2 + (_HEX_Y_EUC - yc) ** 2
    return int(np.argmin(d2))


def _load_or_build_malecns_em_vpn_14ch(data_dir: Path | None = None) -> dict[str, Any] | None:
    """Build or load exact MaleCNS v1.0 EM `assignedOlHex1/2 -> ol_intrinsic -> VPN` receptive fields."""
    base_dir = (
        Path(data_dir)
        if data_dir is not None
        else (Path(__file__).resolve().parents[3] / "data" / "malecns_v1")
    )
    if (base_dir / "malecns_v1").is_dir():
        base_dir = base_dir / "malecns_v1"
    key = str(base_dir.resolve())
    if key in _EM_VPN_MAP_MEM_CACHE:
        return _EM_VPN_MAP_MEM_CACHE[key]

    cache_npz = base_dir / "flynet_malecns_em_vpn_14ch.npz"
    ann_f = base_dir / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    wt_f = base_dir / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"
    nt_f = base_dir / "body-neurotransmitters-male-cns-v1.0.feather"

    if not cache_npz.is_file():
        if not (ann_f.is_file() and wt_f.is_file() and nt_f.is_file()):
            return None
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.feather as pf

        ann = pf.read_table(
            ann_f,
            columns=[
                "bodyId", "type", "flywireType", "superclass",
                "somaSide", "rootSide", "assignedOlHex1", "assignedOlHex2",
            ],
        ).to_pandas()
        nt_tbl = pf.read_table(nt_f, columns=["body", "consensus_nt", "predicted_nt", "ground_truth"])
        nt_b = nt_tbl["body"].to_numpy(zero_copy_only=False).astype(np.int64)
        nt_gt = nt_tbl["ground_truth"].to_pandas().fillna("").str.lower().to_numpy()
        nt_cn = nt_tbl["consensus_nt"].to_pandas().fillna("").str.lower().to_numpy()
        nt_pr = nt_tbl["predicted_nt"].to_pandas().fillna("").str.lower().to_numpy()
        nt_eff = np.where(nt_gt != "", nt_gt, np.where((nt_cn != "") & (nt_cn != "unclear"), nt_cn, nt_pr))
        nt_sign_map = {
            int(b): (-1.0 if ("gaba" in s or "glutamate" in s or "histamine" in s) else 1.0)
            for b, s in zip(nt_b.tolist(), nt_eff.tolist())
        }

        bids_all = ann["bodyId"].to_numpy(dtype=np.int64)
        sc_all = ann["superclass"].fillna("").astype(str).to_numpy()
        tp_all = ann["type"].fillna("").astype(str).to_numpy()
        fw_all = ann["flywireType"].fillna("").astype(str).to_numpy()
        sd_all = np.where(
            ann["somaSide"].fillna(ann["rootSide"]).fillna("L").astype(str).to_numpy() == "R", 1, 0
        ).astype(np.int8)
        h1_all = ann["assignedOlHex1"].to_numpy(dtype=np.float64)
        h2_all = ann["assignedOlHex2"].to_numpy(dtype=np.float64)

        opt_rows = np.flatnonzero((sc_all == "ol_intrinsic") | (sc_all == "ol_sensory"))
        vpn_rows = np.flatnonzero(sc_all == "visual_projection")
        opt_bids = bids_all[opt_rows]
        vpn_bids = bids_all[vpn_rows]
        vpn_sides = sd_all[vpn_rows]
        n_opt = len(opt_rows)
        n_vpn_all = len(vpn_rows)

        ord_opt = np.argsort(opt_bids)
        s_opt = opt_bids[ord_opt]
        ord_vpn = np.argsort(vpn_bids)
        s_vpn = vpn_bids[ord_vpn]

        def _ms(arr: np.ndarray, sk: np.ndarray, oi: np.ndarray) -> np.ndarray:
            idx = np.minimum(np.searchsorted(sk, arr), len(sk) - 1)
            ok = sk[idx] == arr
            out = np.full(len(arr), -1, dtype=np.int32)
            out[ok] = oi[idx[ok]].astype(np.int32)
            return out

        wt = pf.read_table(wt_f, columns=["body_pre", "body_post", "weight"])
        wt = wt.filter(pc.greater_equal(wt["weight"], 3))
        opt_pa = pa.array(opt_bids, type=pa.int64())
        vpn_pa = pa.array(vpn_bids, type=pa.int64())

        oo = wt.filter(pc.and_(pc.is_in(wt["body_pre"], value_set=opt_pa), pc.is_in(wt["body_post"], value_set=opt_pa)))
        vo = wt.filter(pc.and_(pc.is_in(wt["body_pre"], value_set=opt_pa), pc.is_in(wt["body_post"], value_set=vpn_pa)))

        oo_pre = _ms(oo["body_pre"].to_numpy(zero_copy_only=False).astype(np.int64), s_opt, ord_opt)
        oo_post = _ms(oo["body_post"].to_numpy(zero_copy_only=False).astype(np.int64), s_opt, ord_opt)
        oo_w = oo["weight"].to_numpy(zero_copy_only=False).astype(np.float32)
        ok_oo = (oo_pre >= 0) & (oo_post >= 0)
        oo_pre, oo_post, oo_w = oo_pre[ok_oo], oo_post[ok_oo], oo_w[ok_oo]

        opt_tp = tp_all[opt_rows]
        opt_fw = fw_all[opt_rows]
        opt_sd = sd_all[opt_rows]
        opt_sign = np.array([nt_sign_map.get(int(b), 1.0) for b in opt_bids], dtype=np.float32)
        for i in range(n_opt):
            t_nm = opt_tp[i]
            if t_nm in ("L1", "Mi9", "Lai", "Mi4", "C2", "C3", "CT1"):
                opt_sign[i] = -1.0
            elif t_nm in (
                "L2", "L3", "L5", "Mi1", "Tm1", "Tm2", "Tm3", "Tm4", "Tm9", "T2", "TmY3",
                "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d",
            ):
                opt_sign[i] = 1.0

        W_oo_abs = sparse.csr_matrix((oo_w, (oo_post, oo_pre)), shape=(n_opt, n_opt), dtype=np.float32)
        W_oo_signed = sparse.csr_matrix((oo_w * opt_sign[oo_pre], (oo_post, oo_pre)), shape=(n_opt, n_opt), dtype=np.float32)
        deg = np.asarray(W_oo_abs.sum(axis=1)).ravel()
        inv_d = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
        P_oo_abs = (sparse.diags(inv_d) @ W_oo_abs).tocsr()
        P_oo_signed = (sparse.diags(inv_d) @ W_oo_signed).tocsr()

        rc, cc_, dc = [], [], []
        has_col = np.zeros(n_opt, dtype=bool)
        h1_o = h1_all[opt_rows]
        h2_o = h2_all[opt_rows]
        for i in range(n_opt):
            if not (math.isnan(h1_o[i]) or math.isnan(h2_o[i])):
                h_idx = _map_pq_to_hex_index(int(round(h1_o[i] - 19.0)), int(round(h2_o[i] - 20.0)))
                rc.append(i)
                cc_.append(int(opt_sd[i]) * N_HEX_COLS + h_idx)
                dc.append(1.0)
                has_col[i] = True
        C0 = sparse.csr_matrix(
            (np.asarray(dc, dtype=np.float32), (np.asarray(rc, dtype=np.int32), np.asarray(cc_, dtype=np.int32))),
            shape=(n_opt, 2 * N_HEX_COLS),
        )
        C1 = sparse.diags((~has_col).astype(np.float32)) @ (P_oo_abs @ C0)
        C2 = sparse.diags(((~has_col) & (np.asarray(C1.sum(axis=1)).ravel() <= 0)).astype(np.float32)) @ (P_oo_abs @ C1)
        C_opt = (C0 + C1 + C2).tocsr()

        vo_pre = _ms(vo["body_pre"].to_numpy(zero_copy_only=False).astype(np.int64), s_opt, ord_opt)
        vo_post = _ms(vo["body_post"].to_numpy(zero_copy_only=False).astype(np.int64), s_vpn, ord_vpn)
        vo_w = vo["weight"].to_numpy(zero_copy_only=False).astype(np.float32)
        ok_vo = (vo_pre >= 0) & (vo_post >= 0)
        vo_pre, vo_post, vo_w = vo_pre[ok_vo], vo_post[ok_vo], vo_w[ok_vo]

        W_vo_abs = sparse.csr_matrix((vo_w, (vo_post, vo_pre)), shape=(n_vpn_all, n_opt), dtype=np.float32)
        W_vo_signed = sparse.csr_matrix((vo_w * opt_sign[vo_pre], (vo_post, vo_pre)), shape=(n_vpn_all, n_opt), dtype=np.float32)

        P_raw = (W_vo_abs @ C_opt).tocsr().tocoo()
        same = vpn_sides[P_raw.row] == (P_raw.col >= N_HEX_COLS).astype(np.int8)
        P_hemi = sparse.csr_matrix(
            (P_raw.data[same], (P_raw.row[same], P_raw.col[same])),
            shape=(n_vpn_all, 2 * N_HEX_COLS),
        )
        rsum = np.asarray(P_hemi.sum(axis=1)).ravel()
        P_l1 = (sparse.diags(np.where(rsum > 0, 1.0 / np.maximum(rsum, 1e-8), 0.0)) @ P_hemi).tocsr().astype(np.float32)

        M0 = np.zeros((n_opt, N_OPTIC_CHANNELS), dtype=np.float32)
        for k, cn in enumerate(OPTIC_CHANNEL_TYPES_14):
            M0[(opt_tp == cn) | (opt_fw == cn), k] = 1.0
        unmod = (M0.sum(axis=1) == 0).astype(np.float32)[:, None]
        M1 = (P_oo_signed @ M0) * unmod
        M2 = (P_oo_signed @ M1) * unmod
        M3 = (P_oo_signed @ M2) * unmod
        E_vpn = (W_vo_signed @ (M0 + 0.70 * M1 + 0.45 * M2 + 0.25 * M3)).astype(np.float32)
        opt_mag = np.abs(E_vpn).sum(axis=1)
        abs_sum = np.maximum(opt_mag[:, None], 1e-6)
        strength = np.where(
            opt_mag[:, None] > 1e-4, np.clip(np.log1p(abs_sum) / math.log1p(50.0), 0.45, 2.20), 0.0
        ).astype(np.float32)
        E_norm = (E_vpn / abs_sum) * strength
        W_opt_pos = np.maximum(E_norm, 0.0).astype(np.float32)
        W_opt_neg = np.maximum(-E_norm, 0.0).astype(np.float32)
        has_em = (rsum > 0) & (opt_mag > 1e-4)

        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_npz,
            vpn_body_ids=vpn_bids,
            has_em=has_em,
            P_data=P_l1.data,
            P_indices=P_l1.indices,
            P_indptr=P_l1.indptr,
            P_shape=np.asarray(P_l1.shape, dtype=np.int64),
            W_opt_pos=W_opt_pos,
            W_opt_neg=W_opt_neg,
        )

    z = np.load(cache_npz, allow_pickle=False)
    P_l1 = sparse.csr_matrix(
        (z["P_data"], z["P_indices"], z["P_indptr"]),
        shape=tuple(int(x) for x in z["P_shape"]),
    )
    # Electrotonic dendritic arbor integration (`eff_cols^0.35`, clipped to [1, 4])
    p_sq = np.asarray(P_l1.multiply(P_l1).sum(axis=1)).ravel()
    arbor_boost = np.clip(
        (np.where(p_sq > 1e-12, 1.0 / np.maximum(p_sq, 1e-12), 1.0) / 16.0) ** 0.35,
        1.0,
        4.0,
    ).astype(np.float32)
    P_col = (sparse.diags(arbor_boost) @ P_l1).tocsr().astype(np.float32)
    vpn_bids = z["vpn_body_ids"].astype(np.int64)
    out_dict = {
        "bid_to_row": {int(b): idx for idx, b in enumerate(vpn_bids.tolist())},
        "has_em": z["has_em"].astype(bool),
        "P_col": P_col,
        "W_opt_pos": z["W_opt_pos"].astype(np.float32),
        "W_opt_neg": z["W_opt_neg"].astype(np.float32),
    }
    _EM_VPN_MAP_MEM_CACHE[key] = out_dict
    return out_dict


def _sig(v: torch.Tensor, v_half: float, k: float) -> torch.Tensor:
    return torch.sigmoid((v - v_half) / k)


def _exp_euler_v(
    v: torch.Tensor,
    g_l: float,
    e_l: float,
    g_exc: torch.Tensor | float,
    g_inh: torch.Tensor | float,
    c_m: float,
    dt: float,
    e_exc: float = 0.0,
    e_inh: float = -75.0,
) -> torch.Tensor:
    """Unconditionally stable exponential-Euler conductance-based membrane update."""
    g_tot = g_l + g_exc + g_inh
    v_inf = (g_l * e_l + g_exc * e_exc + g_inh * e_inh) / g_tot
    return v_inf + (v - v_inf) * torch.exp(-(g_tot / c_m) * dt)


def _build_sampling_grid(
    vision_arena: VisionArenaMode,
    fov_deg: float,
) -> np.ndarray:
    """Build bilateral `(2, 721, 2)` normalized `(x_img, y_img)` sampling coordinates in `[-1, 1]`.

    Convention:
      - `x_img = -1` left image border, `+1` right image border.
      - `y_img = -1` top (dorsal) border, `+1` bottom (ventral) border.
      - `_HEX_X_REL = +1` medial/frontal, `-1` lateral/peripheral.
      - `_HEX_Y_REL = +1` dorsal, `-1` ventral.
    """
    overlap_deg = 15.0  # Biological Drosophila frontal binocular overlap

    if vision_arena == "spherical_360":
        # Full 360 deg equirectangular panorama; Drosophila ~330 deg binocular FOV
        # Left eye: az in [-165 deg, +15 deg]; Right eye: az in [-15 deg, +165 deg]
        az_l = -75.0 + 90.0 * _HEX_X_REL
        az_r = +75.0 - 90.0 * _HEX_X_REL
        el = 72.0 * _HEX_Y_REL
        x_l = np.clip(az_l / 180.0, -0.995, 0.995)
        x_r = np.clip(az_r / 180.0, -0.995, 0.995)
        y_img = np.clip(-el / 90.0, -0.995, 0.995)
    elif vision_arena == "flat_screen":
        # Rectilinear perspective projection onto a flat monitor in front of the fly.
        # Clamp horizontal flat-screen FOV to <= 140 deg so tan(hfov/2) stays well-conditioned.
        hfov = float(np.clip(fov_deg if fov_deg <= 150.0 else 110.0, 30.0, 140.0))
        vfov = float(np.clip(hfov * 0.72, 24.0, 115.0))
        half_h_rad = math.radians(0.5 * hfov)
        half_v_rad = math.radians(0.5 * vfov)
        ov_rad = math.radians(min(overlap_deg, 0.25 * hfov))

        # Map eye lattice onto viewing angles covering the screen with binocular overlap
        c_ang = 0.5 * (-half_h_rad + ov_rad)
        s_ang = 0.5 * (half_h_rad + ov_rad)
        az_l_rad = c_ang + s_ang * _HEX_X_REL
        az_r_rad = -c_ang - s_ang * _HEX_X_REL
        el_rad = (0.94 * half_v_rad) * _HEX_Y_REL

        tan_h = math.tan(half_h_rad)
        tan_v = math.tan(half_v_rad)
        x_l = np.clip(np.tan(az_l_rad) / tan_h, -0.985, 0.985)
        x_r = np.clip(np.tan(az_r_rad) / tan_h, -0.985, 0.985)
        # Mild perspective vertical foreshortening on a flat display
        y_l = np.clip(-np.tan(el_rad) / (np.maximum(np.cos(az_l_rad), 0.35) * tan_v), -0.985, 0.985)
        y_r = np.clip(-np.tan(el_rad) / (np.maximum(np.cos(az_r_rad), 0.35) * tan_v), -0.985, 0.985)
        grid = np.zeros((2, N_HEX_COLS, 2), dtype=np.float32)
        grid[0, :, 0] = x_l
        grid[0, :, 1] = y_l
        grid[1, :, 0] = x_r
        grid[1, :, 1] = y_r
        return grid
    else:
        # Default: "panoramic_240" cylindrical panoramic arena
        hfov = float(np.clip(fov_deg, 60.0, 360.0))
        half_h = 0.5 * hfov
        ov = min(overlap_deg, 0.25 * half_h)
        # Left eye spans [-0.96 * half_h, +ov]; Right eye mirrors [-ov, +0.96 * half_h]
        az_min = -0.96 * half_h
        az_l = 0.5 * (az_min + ov) + 0.5 * (ov - az_min) * _HEX_X_REL
        az_r = -az_l
        x_l = np.clip(az_l / half_h, -0.985, 0.985)
        x_r = np.clip(az_r / half_h, -0.985, 0.985)
        y_img = np.clip(-0.92 * _HEX_Y_REL, -0.985, 0.985)

    grid = np.zeros((2, N_HEX_COLS, 2), dtype=np.float32)
    grid[0, :, 0] = x_l
    grid[0, :, 1] = y_img
    grid[1, :, 0] = x_r
    grid[1, :, 1] = y_img
    return grid


def _build_hex_kernels() -> dict[str, np.ndarray]:
    """Precompute 721-column hex surround kernels and 4-cardinal T4/T5 gather tables."""
    dx = _HEX_X_EUC[:, None] - _HEX_X_EUC[None, :]
    dy = _HEX_Y_EUC[:, None] - _HEX_Y_EUC[None, :]
    dist2 = dx * dx + dy * dy

    def _gauss(sigma: float, exclude_center: bool = False) -> np.ndarray:
        k = np.exp(-0.5 * dist2 / (sigma * sigma)).astype(np.float32)
        if exclude_center:
            np.fill_diagonal(k, 0.0)
        k /= np.maximum(k.sum(axis=1, keepdims=True), 1e-8)
        return k

    cardinal_specs = {
        "a": (((0, 1), (-1, 1)), ((0, -1), (1, -1))),   # F->B (medial -> lateral)
        "b": (((0, -1), (1, -1)), ((0, 1), (-1, 1))),   # B->F (lateral -> medial)
        "c": (((1, 0),), ((-1, 0),)),                    # Upward
        "d": (((-1, 0),), ((1, 0),)),                    # Downward
    }
    trail_idx = np.zeros((4, N_HEX_COLS, 2), dtype=np.int64)
    trail_wt = np.zeros((4, N_HEX_COLS, 2), dtype=np.float32)
    lead_idx = np.zeros((4, N_HEX_COLS, 2), dtype=np.int64)
    lead_wt = np.zeros((4, N_HEX_COLS, 2), dtype=np.float32)
    valid_dir_mask = np.zeros((4, N_HEX_COLS), dtype=np.float32)

    for d_i, dname in enumerate(("a", "b", "c", "d")):
        t_offs, l_offs = cardinal_specs[dname]
        for i, (ui, vi) in enumerate(FLYVIS_UV):
            tn = [_FLYVIS_UV_LOOKUP[(ui + du, vi + dv)] for du, dv in t_offs if (ui + du, vi + dv) in _FLYVIS_UV_LOOKUP]
            ln = [_FLYVIS_UV_LOOKUP[(ui + du, vi + dv)] for du, dv in l_offs if (ui + du, vi + dv) in _FLYVIS_UV_LOOKUP]
            if tn:
                for slot, j in enumerate(tn):
                    trail_idx[d_i, i, slot] = j
                    trail_wt[d_i, i, slot] = 1.0 / len(tn)
            else:
                trail_idx[d_i, i, 0] = i
                trail_wt[d_i, i, 0] = 1.0
            if ln:
                for slot, j in enumerate(ln):
                    lead_idx[d_i, i, slot] = j
                    lead_wt[d_i, i, slot] = 1.0 / len(ln)
            else:
                lead_idx[d_i, i, 0] = i
                lead_wt[d_i, i, 0] = 1.0
            if tn and ln:
                valid_dir_mask[d_i, i] = 1.0

    angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    r_jit = 0.0024  # ~0.3 deg optical axis micro-offset of R1-R6 rhabdomeres
    superpos_offsets = np.stack([r_jit * np.cos(angles), r_jit * np.sin(angles)], axis=1).astype(np.float32)

    return {
        "W_lai": _gauss(2.5, exclude_center=True),
        "W_lawf": _gauss(3.8, exclude_center=False),
        "W_dm4": _gauss(3.2, exclude_center=False),
        "W_pm08": _gauss(3.0, exclude_center=False),
        "trail_idx": trail_idx,
        "trail_wt": trail_wt,
        "lead_idx": lead_idx,
        "lead_wt": lead_wt,
        "valid_dir_mask": valid_dir_mask,
        "superpos_offsets": superpos_offsets,
    }


def _map_retinotopy_to_hex_xy(
    hex1: np.ndarray,
    hex2: np.ndarray,
    sides: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize arbitrary `(hex1, hex2)` optic column coords to `(-1..1, -1..1)` + side_id `(0=L, 1=R)`."""
    n = len(hex1)
    h1 = np.asarray(hex1, dtype=np.float64)
    h2 = np.asarray(hex2, dtype=np.float64)
    side_id = np.array([1 if str(s).lower().startswith("r") else 0 for s in sides], dtype=np.int64)

    # Convert axial hex coordinates to Cartesian; handle NaN/inf robustly
    finite = np.isfinite(h1) & np.isfinite(h2)
    hx = np.where(finite, h1 - h2, 0.0)
    hy = np.where(finite, 0.5 * (h1 + h2), 0.0)

    x_norm = np.zeros(n, dtype=np.float32)
    y_norm = np.zeros(n, dtype=np.float32)
    for s_val in (0, 1):
        m = (side_id == s_val) & finite
        if not np.any(m):
            continue
        xs = hx[m]
        ys = hy[m]
        cx = float(np.median(xs))
        cy = float(np.median(ys))
        sx = max(float(np.max(np.abs(xs - cx))), 1.0)
        sy = max(float(np.max(np.abs(ys - cy))), 1.0)
        x_norm[m] = np.clip((xs - cx) / sx, -1.0, 1.0).astype(np.float32)
        y_norm[m] = np.clip((ys - cy) / sy, -1.0, 1.0).astype(np.float32)

    return side_id, x_norm, y_norm


@dataclass
class VisionConfig:
    """Biophysical configuration for `CompoundEyeVisionPort`."""

    dt_ms: float = 1.0
    vision_arena: VisionArenaMode = "panoramic_240"
    fov_deg: float = 240.0
    psf_fwhm_deg: float = 5.2
    delta_phi_deg: float = 4.8
    enable_superposition: bool = True
    enable_microsaccades: bool = True
    stochastic_photons: bool = True

    # PIP2 photomechanical microsaccades (Juusola et al. 2017)
    micro_x_max_um: float = 1.8
    micro_tau_rise_ms: float = 6.0
    micro_tau_relax_ms: float = 25.0
    micro_um_to_norm: float = 0.0065

    # 30,000-microvillus TRP/TRPL + Shaker/Shab phototransduction (Hardie & Juusola 2015)
    n_microvilli: float = 30000.0
    phi_dark_hz: float = 2.0
    phi_max_hz: float = 5.0e5
    tau_lat_dark_ms: float = 16.0
    alpha_ca_lat: float = 0.90
    tau_bump_ms: float = 6.0
    tau_ref_ms: float = 80.0
    tau_ca_ms: float = 45.0
    g_qb_ns: float = 0.042
    k_ca_half: float = 0.65
    gamma_ca: float = 0.00024
    cm_photo_pf: float = 20.0
    g_leak_photo_ns: float = 1.0
    e_leak_photo_mv: float = -60.0
    e_trp_mv: float = 10.0
    e_k_photo_mv: float = -85.0
    g_shab_max_ns: float = 6.0
    g_shaker_max_ns: float = 4.5

    # Conductance scaling onto engine neurons (in nS)
    r18_g_exc_gain_ns: float = 1.35     # TRP/TRPL conductance gain onto MaleCNS R1-R8 photoreceptors
    vpn_g_exc_gain_ns: float = 4.8      # Optic lobe -> VPN excitatory conductance gain (nS)
    vpn_g_inh_gain_ns: float = 4.2      # Optic lobe -> VPN inhibitory conductance gain (nS)
    vpn_deadband: float = 0.012
    e_exc_mv: float = 0.0
    e_cl_mv: float = -75.0


class CompoundEyeVisionPort:
    """Biophysical compound-eye visual front-end with dual `full_malecns` / `VPN` routing."""

    def __init__(
        self,
        *,
        vision_arena: VisionArenaMode = "panoramic_240",
        fov_deg: float = 240.0,
        device: str | torch.device = "cpu",
        cfg: VisionConfig | None = None,
        seed: int = 42,
    ) -> None:
        if cfg is not None:
            self.cfg = cfg
        else:
            self.cfg = VisionConfig(vision_arena=vision_arena, fov_deg=float(fov_deg))
        self.device = torch.device(device)
        self.seed = int(seed)
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(self.seed + 101)

        # Geometry & hex lattice tensors
        geom = _build_hex_kernels()
        self.W_lai = torch.as_tensor(geom["W_lai"], dtype=torch.float32, device=self.device)
        self.W_lawf = torch.as_tensor(geom["W_lawf"], dtype=torch.float32, device=self.device)
        self.W_dm4 = torch.as_tensor(geom["W_dm4"], dtype=torch.float32, device=self.device)
        self.W_pm08 = torch.as_tensor(geom["W_pm08"], dtype=torch.float32, device=self.device)
        self.trail_idx = torch.as_tensor(geom["trail_idx"], dtype=torch.long, device=self.device)
        self.trail_wt = torch.as_tensor(geom["trail_wt"], dtype=torch.float32, device=self.device)
        self.lead_idx = torch.as_tensor(geom["lead_idx"], dtype=torch.long, device=self.device)
        self.lead_wt = torch.as_tensor(geom["lead_wt"], dtype=torch.float32, device=self.device)
        self.valid_dir_mask = torch.as_tensor(geom["valid_dir_mask"], dtype=torch.float32, device=self.device)
        self.superpos_offsets = torch.as_tensor(geom["superpos_offsets"], dtype=torch.float32, device=self.device)

        self.base_grid = torch.as_tensor(
            _build_sampling_grid(self.cfg.vision_arena, self.cfg.fov_deg),
            dtype=torch.float32,
            device=self.device,
        )
        # Mirror-symmetric 2D microsaccade unit vectors (L ventro-posterior, R mirror)
        self.micro_dir = torch.tensor([[-0.6, 0.8], [0.6, 0.8]], dtype=torch.float32, device=self.device)

        self._psf_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._engine_cache_id: int | None = None
        self._routing_mode: str = "vpn"
        self._r18_cache: dict[str, Any] | None = None
        self._vpn_cache: dict[str, Any] | None = None

        self._alloc_states()
        self._calibrate_dark_equilibrium()
        self.reset()

    def _alloc_states(self) -> None:
        dev = self.device
        # Microsaccades (2, 721)
        self.pip2_adapt = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.x_micro = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)

        # R1-R6 6-ommatidia superposition photoreceptors (2, 721, 6)
        sh6 = (2, N_HEX_COLS, 6)
        self.q1 = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.q2 = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.q3 = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.n_ref = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.c_ca = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.v_r = torch.full(sh6, -60.0, dtype=torch.float32, device=dev)
        self.n_shab = torch.full(sh6, 0.04, dtype=torch.float32, device=dev)
        self.m_shaker = torch.full(sh6, 0.05, dtype=torch.float32, device=dev)
        self.h_shaker = torch.full(sh6, 0.70, dtype=torch.float32, device=dev)
        self.last_g_trp_r16 = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)

        # R7 (UV/blue) & R8 (green/pale-yellow) chromatic microvillar Weber states (2, 721, 2)
        sh2 = (2, N_HEX_COLS, 2)
        self.q1_c = torch.zeros(sh2, dtype=torch.float32, device=dev)
        self.q2_c = torch.zeros(sh2, dtype=torch.float32, device=dev)
        self.q3_c = torch.zeros(sh2, dtype=torch.float32, device=dev)
        self.n_ref_c = torch.zeros(sh2, dtype=torch.float32, device=dev)
        self.c_ca_c = torch.zeros(sh2, dtype=torch.float32, device=dev)
        self.v_r_c = torch.full(sh2, -60.0, dtype=torch.float32, device=dev)
        self.last_g_trp_r7 = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.last_g_trp_r8 = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)

        # Graded COBA optic lobe (used for fast_75k / lite_6k VPN projection)
        self.v_col = torch.full((2, len(COLUMNAR_TYPES), N_HEX_COLS), -60.0, dtype=torch.float32, device=dev)
        self.v_ct1_lo1 = torch.full((2, N_HEX_COLS), -65.0, dtype=torch.float32, device=dev)
        self.v_lawf1 = torch.full((2, N_HEX_COLS), -60.0, dtype=torch.float32, device=dev)
        self.v_lawf2 = torch.full((2, N_HEX_COLS), -60.0, dtype=torch.float32, device=dev)
        self.v_dm4 = torch.full((2, N_HEX_COLS), -65.0, dtype=torch.float32, device=dev)
        self.v_pm08_on = torch.full((2, N_HEX_COLS), -65.0, dtype=torch.float32, device=dev)
        self.v_pm08_off = torch.full((2, N_HEX_COLS), -65.0, dtype=torch.float32, device=dev)
        self.v_t2 = torch.full((2, N_HEX_COLS), -65.0, dtype=torch.float32, device=dev)

        self.g_trp_dark_eq = torch.tensor(0.0, dtype=torch.float32, device=dev)
        self.r_out_eq = torch.zeros((N_OPTIC_CHANNELS,), dtype=torch.float32, device=dev)
        self._dark_snapshot: dict[str, torch.Tensor] = {}

    def _calibrate_dark_equilibrium(self, settle_ms: int = 350) -> None:
        zeros6 = torch.zeros((2, N_HEX_COLS, 6), dtype=torch.float32, device=self.device)
        zeros2 = torch.zeros((2, N_HEX_COLS, 2), dtype=torch.float32, device=self.device)
        r_out = torch.zeros((2, N_HEX_COLS, N_OPTIC_CHANNELS), dtype=torch.float32, device=self.device)
        for _ in range(settle_ms):
            r_hist = self._step_photoreceptors_1ms(zeros6, zeros2, stochastic=False)
            r_out = self._step_optic_lobe_1ms(r_hist)
        self.g_trp_dark_eq.copy_(self.last_g_trp_r16.mean())
        self.r_out_eq.copy_(r_out.mean(dim=(0, 1)))
        snap_names = (
            "pip2_adapt", "x_micro",
            "q1", "q2", "q3", "n_ref", "c_ca", "v_r", "n_shab", "m_shaker", "h_shaker",
            "last_g_trp_r16", "q1_c", "q2_c", "q3_c", "n_ref_c", "c_ca_c", "v_r_c",
            "last_g_trp_r7", "last_g_trp_r8",
            "v_col", "v_ct1_lo1", "v_lawf1", "v_lawf2", "v_dm4", "v_pm08_on", "v_pm08_off", "v_t2",
        )
        self._dark_snapshot = {k: getattr(self, k).clone() for k in snap_names}

    def reset(self) -> None:
        """Reset retinal, photoreceptor, and optic-lobe states to dark equilibrium."""
        for k, snap in self._dark_snapshot.items():
            getattr(self, k).copy_(snap)
        self._gen.manual_seed(self.seed + 101)

    def _get_psf_kernels(self, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (h, w)
        if key not in self._psf_cache:
            spacing_px = 0.0187 * float(min(h, w))
            sigma_px = max(0.65, (self.cfg.psf_fwhm_deg / 2.35482) / self.cfg.delta_phi_deg * spacing_px)
            radius = max(1, min(16, int(math.ceil(3.0 * sigma_px))))
            xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=self.device)
            k1d = torch.exp(-0.5 * (xs / sigma_px) ** 2)
            k1d = k1d / k1d.sum()
            self._psf_cache[key] = (k1d.view(1, 1, 1, -1), k1d.view(1, 1, -1, 1))
        return self._psf_cache[key]

    @torch.no_grad()
    def _parse_and_sample_vision(
        self,
        vision: np.ndarray | torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert ANY image or `(2, 721)` hex array into `(lum6, chroma2)`.

        Returns:
          - `lum6`: `(2, 721, 6)` R1-R6 neural-superposition luminance in `[0, 1]`.
          - `chroma2`: `(2, 721, 2)` `[R7_blue_uv, R8_green]` intensities in `[0, 1]`.
        """
        if vision is None:
            return (
                torch.zeros((2, N_HEX_COLS, 6), dtype=torch.float32, device=self.device),
                torch.zeros((2, N_HEX_COLS, 2), dtype=torch.float32, device=self.device),
            )

        if isinstance(vision, torch.Tensor):
            t = vision.detach()
            if not t.is_floating_point():
                t = t.to(dtype=torch.float32) / 255.0
            else:
                t = t.to(dtype=torch.float32)
            t = t.to(device=self.device).clamp(0.0, 1.0)
        else:
            arr = np.asarray(vision)
            if np.issubdtype(arr.dtype, np.integer):
                arr_f = arr.astype(np.float32) / 255.0
            else:
                arr_f = arr.astype(np.float32)
            t = torch.as_tensor(np.clip(arr_f, 0.0, 1.0), dtype=torch.float32, device=self.device)

        # Case 1: Direct bilateral hexagonal ommatidial input (2, 721) or (2, 721, 3)
        if t.ndim == 2 and t.shape == (2, N_HEX_COLS):
            lum6 = t.unsqueeze(-1).expand(2, N_HEX_COLS, 6).contiguous()
            chroma2 = torch.stack([t, t], dim=-1)
            return lum6, chroma2
        if t.ndim == 3 and t.shape[:2] == (2, N_HEX_COLS) and t.shape[2] >= 3:
            r_ch, g_ch, b_ch = t[:, :, 0], t[:, :, 1], t[:, :, 2]
            lum = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch).clamp(0.0, 1.0)
            lum6 = lum.unsqueeze(-1).expand(2, N_HEX_COLS, 6).contiguous()
            chroma2 = torch.stack([b_ch, g_ch], dim=-1)
            return lum6, chroma2

        # Case 2: Arbitrary resolution 2D grayscale (H, W) or RGB/RGBA (H, W, C) image
        if t.ndim == 2:
            # Grayscale (H, W) -> 3 channels [Y, B=Y, G=Y]
            img_3 = t.unsqueeze(0).unsqueeze(0).expand(1, 3, t.shape[0], t.shape[1]).contiguous()
        elif t.ndim == 3:
            if t.shape[2] in (1, 3, 4):
                # HWC layout
                if t.shape[2] == 1:
                    y = t[:, :, 0]
                    img_3 = torch.stack([y, y, y], dim=0).unsqueeze(0)
                else:
                    r_ch, g_ch, b_ch = t[:, :, 0], t[:, :, 1], t[:, :, 2]
                    y = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch).clamp(0.0, 1.0)
                    img_3 = torch.stack([y, b_ch, g_ch], dim=0).unsqueeze(0)
            elif t.shape[0] in (1, 3, 4):
                # CHW layout
                if t.shape[0] == 1:
                    y = t[0]
                    img_3 = torch.stack([y, y, y], dim=0).unsqueeze(0)
                else:
                    r_ch, g_ch, b_ch = t[0], t[1], t[2]
                    y = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch).clamp(0.0, 1.0)
                    img_3 = torch.stack([y, b_ch, g_ch], dim=0).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported 3D vision shape {tuple(t.shape)}")
        else:
            raise ValueError(f"Expected (H, W), (H, W, 3), or (2, 721) vision input, got shape {tuple(t.shape)}")

        # Apply isotropic ommatidial Gaussian PSF across all 3 channels [Y, B, G] simultaneously
        _, _, h, w = img_3.shape
        kx, ky = self._get_psf_kernels(h, w)
        kx3 = kx.expand(3, 1, 1, -1)
        ky3 = ky.expand(3, 1, -1, 1)
        rx = kx.shape[-1] // 2
        ry = ky.shape[-2] // 2
        blurred = F.pad(img_3, (rx, rx, 0, 0), mode="replicate")
        blurred = F.conv2d(blurred, kx3, groups=3)
        blurred = F.pad(blurred, (0, 0, ry, ry), mode="replicate")
        blurred = F.conv2d(blurred, ky3, groups=3)  # (1, 3, H, W)

        # Mirror-symmetric PIP2 microsaccade shift
        if self.cfg.enable_microsaccades:
            shift = (self.x_micro * self.cfg.micro_um_to_norm).unsqueeze(-1) * self.micro_dir.unsqueeze(1)
            centers = self.base_grid + shift
        else:
            centers = self.base_grid

        # 6-ommatidia neural superposition sampling for R1-R6 luminance
        if self.cfg.enable_superposition:
            grid6 = centers.unsqueeze(2) + self.superpos_offsets.view(1, 1, 6, 2)
        else:
            grid6 = centers.unsqueeze(2).expand(2, N_HEX_COLS, 6, 2)

        samp_y = F.grid_sample(
            blurred[:, 0:1],
            grid6.reshape(1, 2 * N_HEX_COLS, 6, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).reshape(2, N_HEX_COLS, 6)

        # Central rhabdomere R7 (B) & R8 (G) sampling at cartridge centers
        samp_bg = F.grid_sample(
            blurred[:, 1:3],
            centers.reshape(1, 2, N_HEX_COLS, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )  # (1, 2, 2, 721)
        chroma2 = samp_bg.squeeze(0).permute(1, 2, 0).contiguous()  # (2, 721, 2) -> [R7_B, R8_G]
        return samp_y, chroma2

    @torch.no_grad()
    def _step_photoreceptors_1ms(
        self,
        lum6: torch.Tensor,
        chroma2: torch.Tensor,
        *,
        stochastic: bool,
    ) -> torch.Tensor:
        """30,000-microvillus stochastic TRP/TRPL + Shaker/Shab phototransduction (R1-R6 + R7/R8)."""
        cfg = self.cfg
        dt = cfg.dt_ms

        # Update PIP2 photomechanical microsaccades from cartridge luminance
        lum_cart = lum6.mean(dim=-1)
        tau_pip2 = 40.0 / (1.0 + 2.0 * lum_cart)
        self.pip2_adapt.add_((lum_cart - self.pip2_adapt) * (1.0 - torch.exp(-dt / tau_pip2)))
        u_pip2 = torch.clamp(lum_cart - self.pip2_adapt, min=0.0)
        x_tgt = cfg.micro_x_max_um * (u_pip2 / (u_pip2 + 0.15))
        tau_m_vec = torch.where(x_tgt > self.x_micro, cfg.micro_tau_rise_ms, cfg.micro_tau_relax_ms)
        self.x_micro.add_((x_tgt - self.x_micro) * (1.0 - torch.exp(-dt / tau_m_vec)))

        # --- R1-R6 (6-ommatidia neural superposition) ---
        lam_ms = (cfg.phi_dark_hz + cfg.phi_max_hz * lum6) * (dt * 1e-3)
        n_ready = torch.clamp(cfg.n_microvilli - self.q1 - self.q2 - self.q3 - self.n_ref, min=0.0, max=cfg.n_microvilli)
        mean_abs = lam_ms * (n_ready / cfg.n_microvilli)
        if stochastic:
            k_abs = torch.poisson(torch.clamp(mean_abs, min=0.0), generator=self._gen)
        else:
            k_abs = mean_abs
        k_abs = torch.minimum(k_abs, n_ready)

        tau_lat = torch.clamp(cfg.tau_lat_dark_ms / (1.0 + cfg.alpha_ca_lat * self.c_ca), min=6.5, max=cfg.tau_lat_dark_ms)
        p_lat = 1.0 - torch.exp(-3.0 * dt / tau_lat)
        p_bump = 1.0 - math.exp(-dt / cfg.tau_bump_ms)
        tau_ref = cfg.tau_ref_ms / (1.0 + 0.35 * self.c_ca)
        p_ref = 1.0 - torch.exp(-dt / tau_ref)

        f12 = self.q1 * p_lat
        f23 = self.q2 * p_lat
        f3r = self.q3 * p_bump
        fr0 = self.n_ref * p_ref
        self.q1.add_(k_abs - f12)
        self.q2.add_(f12 - f23)
        self.q3.add_(f23 - f3r)
        self.n_ref.add_(f3r - fr0)

        g_trp = cfg.g_qb_ns * self.q3 / (1.0 + (self.c_ca / cfg.k_ca_half) ** 2)
        ca_in = cfg.gamma_ca * g_trp * torch.clamp(cfg.e_trp_mv - self.v_r, min=0.0)
        self.c_ca.mul_(math.exp(-dt / cfg.tau_ca_ms)).add_(ca_in * dt)

        # Shaker (I_A) & Shab (I_Ks) voltage-dependent K+ compression
        n_inf = _sig(self.v_r, -32.0, 8.0)
        m_inf = _sig(self.v_r, -40.0, 7.0)
        h_inf = torch.sigmoid(-(self.v_r + 55.0) / 6.0)
        self.n_shab.add_((n_inf - self.n_shab) * (1.0 - math.exp(-dt / 15.0)))
        self.m_shaker.add_((m_inf - self.m_shaker) * (1.0 - math.exp(-dt / 2.0)))
        self.h_shaker.add_((h_inf - self.h_shaker) * (1.0 - math.exp(-dt / 20.0)))

        g_k = cfg.g_shab_max_ns * (self.n_shab * self.n_shab) + cfg.g_shaker_max_ns * (self.m_shaker ** 3) * self.h_shaker
        g_tot = cfg.g_leak_photo_ns + g_trp + g_k
        v_inf = (cfg.g_leak_photo_ns * cfg.e_leak_photo_mv + g_trp * cfg.e_trp_mv + g_k * cfg.e_k_photo_mv) / g_tot
        self.v_r.copy_(v_inf + (self.v_r - v_inf) * torch.exp(-(g_tot / cfg.cm_photo_pf) * dt))

        if cfg.enable_superposition:
            self.last_g_trp_r16.copy_(g_trp.mean(dim=-1))
            r_hist_cart = _sig(self.v_r, -45.0, 7.0).mean(dim=-1)
        else:
            self.last_g_trp_r16.copy_(g_trp[:, :, 0])
            r_hist_cart = _sig(self.v_r[:, :, 0], -45.0, 7.0)

        # --- R7 (UV/blue) & R8 (green/pale-yellow) central photoreceptors ---
        n_micro_c = 0.5 * cfg.n_microvilli
        lam_c = (cfg.phi_dark_hz + cfg.phi_max_hz * chroma2) * (dt * 1e-3)
        n_ready_c = torch.clamp(n_micro_c - self.q1_c - self.q2_c - self.q3_c - self.n_ref_c, min=0.0, max=n_micro_c)
        mean_abs_c = lam_c * (n_ready_c / n_micro_c)
        k_abs_c = torch.poisson(torch.clamp(mean_abs_c, min=0.0), generator=self._gen) if stochastic else mean_abs_c
        k_abs_c = torch.minimum(k_abs_c, n_ready_c)

        tau_lat_c = torch.clamp(cfg.tau_lat_dark_ms / (1.0 + cfg.alpha_ca_lat * self.c_ca_c), min=6.5, max=cfg.tau_lat_dark_ms)
        p_lat_c = 1.0 - torch.exp(-3.0 * dt / tau_lat_c)
        p_ref_c = 1.0 - torch.exp(-dt / (cfg.tau_ref_ms / (1.0 + 0.35 * self.c_ca_c)))

        c12 = self.q1_c * p_lat_c
        c23 = self.q2_c * p_lat_c
        c3r = self.q3_c * p_bump
        cr0 = self.n_ref_c * p_ref_c
        self.q1_c.add_(k_abs_c - c12)
        self.q2_c.add_(c12 - c23)
        self.q3_c.add_(c23 - c3r)
        self.n_ref_c.add_(c3r - cr0)

        g_trp_c = cfg.g_qb_ns * self.q3_c / (1.0 + (self.c_ca_c / cfg.k_ca_half) ** 2)
        ca_in_c = cfg.gamma_ca * g_trp_c * torch.clamp(cfg.e_trp_mv - self.v_r_c, min=0.0)
        self.c_ca_c.mul_(math.exp(-dt / cfg.tau_ca_ms)).add_(ca_in_c * dt)
        # Shab-like K+ compression keeps R7/R8 membrane within physiological dynamic range
        g_k_c = 2.5 * _sig(self.v_r_c, -35.0, 8.0)
        g_tot_c = cfg.g_leak_photo_ns + g_trp_c + g_k_c
        v_inf_c = (
            cfg.g_leak_photo_ns * cfg.e_leak_photo_mv
            + g_trp_c * cfg.e_trp_mv
            + g_k_c * cfg.e_k_photo_mv
        ) / g_tot_c
        self.v_r_c.copy_(v_inf_c + (self.v_r_c - v_inf_c) * torch.exp(-(g_tot_c / cfg.cm_photo_pf) * dt))

        self.last_g_trp_r7.copy_(g_trp_c[:, :, 0])
        self.last_g_trp_r8.copy_(g_trp_c[:, :, 1])
        return r_hist_cart

    @torch.no_grad()
    def _step_optic_lobe_1ms(self, r_hist: torch.Tensor) -> torch.Tensor:
        """Fast 1 ms causal ON (L1->Mi1/Tm3->T4a-d) & OFF (L2/L3->Tm1/2/4/9->T5a-d) COBA filters."""
        dt = self.cfg.dt_ms
        e_exc = self.cfg.e_exc_mv
        e_cl = self.cfg.e_cl_mv
        idx = COL_IDX

        v_l1 = self.v_col[:, idx["L1"]]
        v_l2 = self.v_col[:, idx["L2"]]
        v_l3 = self.v_col[:, idx["L3"]]
        v_l5 = self.v_col[:, idx["L5"]]
        v_lai = self.v_col[:, idx["Lai"]]
        v_c2 = self.v_col[:, idx["C2"]]
        v_c3 = self.v_col[:, idx["C3"]]
        v_mi1 = self.v_col[:, idx["Mi1"]]
        v_tm3 = self.v_col[:, idx["Tm3"]]
        v_mi4 = self.v_col[:, idx["Mi4"]]
        v_mi9 = self.v_col[:, idx["Mi9"]]
        v_tm1 = self.v_col[:, idx["Tm1"]]
        v_tm2 = self.v_col[:, idx["Tm2"]]
        v_tm4 = self.v_col[:, idx["Tm4"]]
        v_tm9 = self.v_col[:, idx["Tm9"]]
        v_ct1_m10 = self.v_col[:, idx["CT1"]]

        r_l1 = _sig(v_l1, -46.0, 4.0)
        r_l2 = _sig(v_l2, -46.0, 4.0)
        r_l3 = _sig(v_l3, -48.0, 4.0)
        r_l5 = _sig(v_l5, -54.0, 4.5)
        r_lai = _sig(v_lai, -46.0, 4.5)
        r_c2 = _sig(v_c2, -52.0, 4.5)
        r_c3 = _sig(v_c3, -52.0, 4.5)
        r_lawf1 = _sig(self.v_lawf1, -52.0, 5.0)
        r_lawf2 = _sig(self.v_lawf2, -52.0, 5.0)
        r_mi1 = _sig(v_mi1, -54.0, 4.5)
        r_tm3 = _sig(v_tm3, -54.0, 4.5)
        r_mi4 = _sig(v_mi4, -54.0, 4.5)
        r_mi9 = _sig(v_mi9, -46.0, 4.5)
        r_tm1 = _sig(v_tm1, -55.0, 4.5)
        r_tm2 = _sig(v_tm2, -55.0, 4.5)
        r_tm4 = _sig(v_tm4, -55.0, 4.5)
        r_tm9 = _sig(v_tm9, -46.0, 4.5)
        r_ct1_on = _sig(v_ct1_m10, -54.0, 4.5)
        r_ct1_off = _sig(self.v_ct1_lo1, -55.0, 4.5)
        r_dm4 = _sig(self.v_dm4, -56.0, 4.5)
        r_pm08_on = _sig(self.v_pm08_on, -56.0, 4.5)
        r_pm08_off = _sig(self.v_pm08_off, -56.0, 4.5)

        r_lai_surr = r_lai @ self.W_lai.t()
        wf_lawf_out = torch.cat([r_l1, r_lawf1, r_lawf2], dim=0) @ self.W_lawf.t()
        r_l1_wf, r_lawf1_wf, r_lawf2_wf = wf_lawf_out[0:2], wf_lawf_out[2:4], wf_lawf_out[4:6]
        r_dm4_wf = r_dm4 @ self.W_dm4.t()
        wf_pm_out = torch.cat([r_pm08_on, r_pm08_off], dim=0) @ self.W_pm08.t()
        r_pm08_on_wf, r_pm08_off_wf = wf_pm_out[0:2], wf_pm_out[2:4]

        # Lamina
        v_lai_new = _exp_euler_v(v_lai, 1.0, -24.0, 0.0, 3.6 * r_hist, 4.5, dt, e_exc, e_cl)
        v_lawf1_new = _exp_euler_v(self.v_lawf1, 1.0, -34.0, 0.0, 3.2 * r_l1_wf, 65.0, dt, e_exc, e_cl)
        v_lawf2_new = _exp_euler_v(self.v_lawf2, 1.0, -36.0, 0.0, 3.0 * r_l1_wf, 28.0, dt, e_exc, e_cl)
        v_c2_new = _exp_euler_v(v_c2, 1.0, -35.0, 0.0, 3.8 * r_l1, 22.0, dt, e_exc, e_cl)
        v_c3_new = _exp_euler_v(v_c3, 1.0, -36.0, 0.0, 3.8 * r_l1, 34.0, dt, e_exc, e_cl)

        g_exc_lawf = 1.60 * r_lawf1_wf + 0.45 * r_lawf2_wf
        v_l1_new = _exp_euler_v(v_l1, 1.0, -16.0, g_exc_lawf, 3.60 * r_hist + 3.55 * r_lai_surr + 0.35 * r_c2, 7.0, dt, e_exc, e_cl)
        v_l2_new = _exp_euler_v(v_l2, 1.0, -15.0, 1.15 * g_exc_lawf, 3.60 * r_hist + 3.55 * r_lai_surr + 0.65 * r_c3 + 0.30 * r_c2, 7.5, dt, e_exc, e_cl)
        v_l3_new = _exp_euler_v(v_l3, 1.0, -18.0, 1.55 * r_lawf1_wf, 3.60 * r_hist + 3.50 * r_lai_surr, 16.0, dt, e_exc, e_cl)
        v_l5_new = _exp_euler_v(v_l5, 1.0, -36.0, 0.0, 4.2 * r_l1 + 1.5 * r_c2, 10.0, dt, e_exc, e_cl)

        # Medulla lateral & columnar ON/OFF pathways
        v_dm4_new = _exp_euler_v(self.v_dm4, 1.0, -66.0, 2.4 * r_l5 + 1.4 * r_mi1, 0.0, 12.0, dt, e_exc, e_cl)
        v_pm08_on_new = _exp_euler_v(self.v_pm08_on, 1.0, -36.0, 0.0, 4.2 * r_l1, 7.5, dt, e_exc, e_cl)
        v_pm08_off_new = _exp_euler_v(self.v_pm08_off, 1.0, -68.0, 3.2 * r_l2, 0.95, 7.5, dt, e_exc, e_cl)

        v_mi1_new = _exp_euler_v(v_mi1, 1.0, -35.0, 1.8 * r_l5, 4.4 * r_l1 + 1.2 * r_c2 + 3.2 * r_pm08_on_wf, 10.0, dt, e_exc, e_cl)
        v_tm3_new = _exp_euler_v(v_tm3, 1.0, -35.0, 1.5 * r_l5, 4.2 * r_l1 + 1.0 * r_c2 + 3.0 * r_pm08_on_wf, 8.0, dt, e_exc, e_cl)
        v_mi4_new = _exp_euler_v(v_mi4, 1.0, -50.0, 2.6 * r_l5 + 1.2 * r_mi1, 2.6 * r_mi9 + 2.8 * r_dm4_wf, 42.0, dt, e_exc, e_cl)
        v_mi9_new = _exp_euler_v(v_mi9, 1.0, -66.0, 3.2 * r_l3, 3.4 * r_mi4 + 0.9 * r_c3, 48.0, dt, e_exc, e_cl)

        g_exc_off = 3.2 * r_l2
        g_inh_off = 1.9 + 1.4 * r_c3 + 3.2 * r_pm08_off_wf
        v_tm1_new = _exp_euler_v(v_tm1, 1.0, -68.0, g_exc_off, g_inh_off, 15.0, dt, e_exc, e_cl)
        v_tm2_new = _exp_euler_v(v_tm2, 1.0, -68.0, 1.05 * g_exc_off, 0.98 * g_inh_off, 10.0, dt, e_exc, e_cl)
        v_tm4_new = _exp_euler_v(v_tm4, 1.0, -68.0, g_exc_off, g_inh_off, 13.0, dt, e_exc, e_cl)
        v_tm9_new = _exp_euler_v(v_tm9, 1.0, -66.0, 3.0 * r_l3, 2.8 * r_mi4 + 1.2 * r_ct1_off, 48.0, dt, e_exc, e_cl)
        v_ct1_m10_new = _exp_euler_v(v_ct1_m10, 1.0, -66.0, 2.8 * r_mi1 + 2.0 * r_tm3, 0.0, 18.0, dt, e_exc, e_cl)
        v_ct1_lo1_new = _exp_euler_v(self.v_ct1_lo1, 1.0, -66.0, 3.2 * r_tm1 + 2.6 * r_tm2 + 0.35 * r_tm9, 0.45, 15.0, dt, e_exc, e_cl)
        v_t2_new = _exp_euler_v(self.v_t2, 1.0, -66.0, 1.8 * r_tm2 + 1.6 * r_l5 + 1.2 * r_tm3 + 1.2 * r_mi1, 1.6 * r_pm08_on_wf + 1.6 * r_pm08_off_wf, 12.0, dt, e_exc, e_cl)

        # Asymmetric 3-arm Reichardt/Hassenstein conductance motion detectors T4a-d (ON) & T5a-d (OFF)
        g_central_t4 = (2.7 * r_mi1 + 2.0 * r_tm3).unsqueeze(1)
        g_central_t5 = (1.35 * r_tm1 + 1.35 * r_tm2 + 1.2 * r_tm4).unsqueeze(1)
        mi9_trail = (r_mi9[:, self.trail_idx] * self.trail_wt.unsqueeze(0)).sum(dim=-1)
        tm9_trail = (r_tm9[:, self.trail_idx] * self.trail_wt.unsqueeze(0)).sum(dim=-1)
        mi4_lead = (r_mi4[:, self.lead_idx] * self.lead_wt.unsqueeze(0)).sum(dim=-1)
        ct1_on_lead = (r_ct1_on[:, self.lead_idx] * self.lead_wt.unsqueeze(0)).sum(dim=-1)
        ct1_off_lead = (r_ct1_off[:, self.lead_idx] * self.lead_wt.unsqueeze(0)).sum(dim=-1)
        vmask = self.valid_dir_mask.unsqueeze(0)

        t4_sl = slice(idx["T4a"], idx["T4d"] + 1)
        t5_sl = slice(idx["T5a"], idx["T5d"] + 1)
        v_t4_new = _exp_euler_v(self.v_col[:, t4_sl], 1.0, -68.0, g_central_t4 * vmask, 8.5 * mi9_trail + 9.0 * mi4_lead + 9.0 * ct1_on_lead, 9.0, dt, e_exc, e_cl)
        v_t5_new = _exp_euler_v(self.v_col[:, t5_sl], 1.0, -70.0, (2.2 * tm9_trail + g_central_t5) * vmask, 3.2 + 14.0 * ct1_off_lead, 9.0, dt, e_exc, e_cl)

        self.v_col[:, idx["L1"]] = v_l1_new
        self.v_col[:, idx["L2"]] = v_l2_new
        self.v_col[:, idx["L3"]] = v_l3_new
        self.v_col[:, idx["L5"]] = v_l5_new
        self.v_col[:, idx["Lai"]] = v_lai_new
        self.v_col[:, idx["C2"]] = v_c2_new
        self.v_col[:, idx["C3"]] = v_c3_new
        self.v_col[:, idx["Mi1"]] = v_mi1_new
        self.v_col[:, idx["Tm3"]] = v_tm3_new
        self.v_col[:, idx["Mi4"]] = v_mi4_new
        self.v_col[:, idx["Mi9"]] = v_mi9_new
        self.v_col[:, idx["Tm1"]] = v_tm1_new
        self.v_col[:, idx["Tm2"]] = v_tm2_new
        self.v_col[:, idx["Tm4"]] = v_tm4_new
        self.v_col[:, idx["Tm9"]] = v_tm9_new
        self.v_col[:, idx["CT1"]] = v_ct1_m10_new
        self.v_col[:, t4_sl] = v_t4_new
        self.v_col[:, t5_sl] = v_t5_new
        self.v_ct1_lo1.copy_(v_ct1_lo1_new)
        self.v_lawf1.copy_(v_lawf1_new)
        self.v_lawf2.copy_(v_lawf2_new)
        self.v_dm4.copy_(v_dm4_new)
        self.v_pm08_on.copy_(v_pm08_on_new)
        self.v_pm08_off.copy_(v_pm08_off_new)
        self.v_t2.copy_(v_t2_new)

        return torch.stack([
            _sig(v_mi1_new, -54.0, 4.5),
            _sig(v_tm3_new, -54.0, 4.5),
            _sig(v_tm1_new, -55.0, 4.5),
            _sig(v_tm2_new, -55.0, 4.5),
            _sig(v_l3_new, -48.0, 4.0),
            _sig(v_t2_new, -55.0, 4.5),
            _sig(v_t4_new[:, 0], -49.0, 2.8),
            _sig(v_t4_new[:, 1], -49.0, 2.8),
            _sig(v_t4_new[:, 2], -49.0, 2.8),
            _sig(v_t4_new[:, 3], -49.0, 2.8),
            _sig(v_t5_new[:, 0], -46.0, 2.6),
            _sig(v_t5_new[:, 1], -46.0, 2.6),
            _sig(v_t5_new[:, 2], -46.0, 2.6),
            _sig(v_t5_new[:, 3], -46.0, 2.6),
        ], dim=-1)  # (2, 721, 14)

    def _ensure_engine_bindings(self, engine: Any) -> None:
        eid = id(engine)
        if self._engine_cache_id == eid:
            return
        self._engine_cache_id = eid
        self._r18_cache = None
        self._vpn_cache = None

        preset = str(getattr(engine, "preset", "fast_75k"))
        if preset == "full_malecns" and hasattr(engine, "get_retinotopy"):
            ret = engine.get_retinotopy(group="R1-R8")
            indices = np.asarray(ret.get("indices", []), dtype=np.int64)
            if len(indices) > 0:
                self._build_r18_binding(ret, indices)
                self._routing_mode = "r18"
                return

        if hasattr(engine, "get_retinotopy"):
            ret = engine.get_retinotopy(group="VPN")
            indices = np.asarray(ret.get("indices", []), dtype=np.int64)
            if len(indices) > 0:
                self._build_vpn_binding(ret, indices, engine=engine)
                self._routing_mode = "vpn"
                return

        # Last-resort fallback via resolve_indices("VPN")
        vpn_idx = np.asarray(engine.resolve_indices("VPN"), dtype=np.int64)
        if len(vpn_idx) > 0:
            n = len(vpn_idx)
            fake_ret = {
                "indices": vpn_idx,
                "hex1": np.linspace(-10, 10, n),
                "hex2": np.zeros(n),
                "side": ["left" if i < n // 2 else "right" for i in range(n)],
                "subtype": ["VPN"] * n,
            }
            self._build_vpn_binding(fake_ret, vpn_idx)
        self._routing_mode = "vpn"

    def _build_r18_binding(self, ret: dict[str, Any], indices: np.ndarray) -> None:
        side_id, x_norm, y_norm = _map_retinotopy_to_hex_xy(
            ret.get("hex1", np.zeros(len(indices))),
            ret.get("hex2", np.zeros(len(indices))),
            ret.get("side", ["left"] * len(indices)),
        )
        # Nearest canonical hex column per photoreceptor
        d2 = (x_norm[:, None] - _HEX_X_REL[None, :]) ** 2 + (y_norm[:, None] - _HEX_Y_REL[None, :]) ** 2
        col_idx = np.argmin(d2, axis=1).astype(np.int64)
        flat_col = side_id * N_HEX_COLS + col_idx  # in [0, 1442)

        subtypes = [str(s).upper() for s in ret.get("subtype", ["R1"] * len(indices))]
        # Channel code: 0 = R1-R6 luminance, 1 = R7 UV/blue, 2 = R8 green/pale-yellow
        ch_code = np.zeros(len(indices), dtype=np.int64)
        for i, st in enumerate(subtypes):
            if st.startswith("R7"):
                ch_code[i] = 1
            elif st.startswith("R8"):
                ch_code[i] = 2

        self._r18_cache = {
            "indices": indices,
            "flat_col": torch.as_tensor(flat_col, dtype=torch.long, device=self.device),
            "is_r16": torch.as_tensor(ch_code == 0, dtype=torch.bool, device=self.device),
            "is_r7": torch.as_tensor(ch_code == 1, dtype=torch.bool, device=self.device),
            "is_r8": torch.as_tensor(ch_code == 2, dtype=torch.bool, device=self.device),
        }

    def _build_vpn_binding(self, ret: dict[str, Any], indices: np.ndarray, engine: Any = None) -> None:
        n_vpn = len(indices)
        side_id, x_norm, y_norm = _map_retinotopy_to_hex_xy(
            ret.get("hex1", np.zeros(n_vpn)),
            ret.get("hex2", np.zeros(n_vpn)),
            ret.get("side", ["left"] * n_vpn),
        )
        subtypes = [str(s) for s in ret.get("subtype", ["VPN"] * n_vpn)]

        # Build retinotopic pooling matrix P (N_VPN, 1442) and subtype-specific feature weights (N_VPN, 14)
        P = np.zeros((n_vpn, 2 * N_HEX_COLS), dtype=np.float32)
        W_pos = np.zeros((n_vpn, N_OPTIC_CHANNELS), dtype=np.float32)
        W_neg = np.zeros((n_vpn, N_OPTIC_CHANNELS), dtype=np.float32)
        chroma_w = np.zeros((n_vpn, 2), dtype=np.float32)  # [R7_blue, R8_green] for MeTu compass/color

        for i in range(n_vpn):
            st = subtypes[i].upper()
            # Receptive-field radius on normalized hex disc [-1, 1]
            if any(k in st for k in ("HS", "VS", "LPTC", "H1", "H2", "CH")):
                sigma = 0.55  # Wide-field optic flow tangential cells
            elif any(k in st for k in ("LC4", "LPLC")):
                sigma = 0.38  # Broad looming/expansion receptive field
            elif "LC10" in st:
                sigma = 0.16  # Sharp small-object tracking field
            elif any(k in st for k in ("METU", "TUBU")):
                sigma = 0.22  # Retinotopic sky/compass/sun azimuth field
            else:
                sigma = 0.25

            d2 = (_HEX_X_REL - x_norm[i]) ** 2 + (_HEX_Y_REL - y_norm[i]) ** 2
            w_spatial = np.exp(-0.5 * d2 / (sigma * sigma)).astype(np.float32)
            w_spatial /= max(float(w_spatial.sum()), 1e-8)
            s_off = int(side_id[i]) * N_HEX_COLS
            P[i, s_off : s_off + N_HEX_COLS] = w_spatial

            # Channel mapping: [0:Mi1, 1:Tm3, 2:Tm1, 3:Tm2, 4:L3, 5:T2, 6:T4a, 7:T4b, 8:T4c, 9:T4d, 10:T5a, 11:T5b, 12:T5c, 13:T5d]
            if "LC4" in st or "LPLC" in st:
                # Looming & fast dark/bright edge expansion
                W_pos[i, [0, 1, 2, 3, 5]] = [0.22, 0.20, 0.30, 0.32, 0.38]
                W_pos[i, [6, 7, 8, 9, 10, 11, 12, 13]] = 0.16
            elif "LC10" in st:
                # Small-object tracking: local contrast + horizontal motion
                W_pos[i, [0, 1, 2, 3, 5]] = [0.35, 0.30, 0.35, 0.35, 0.25]
                W_pos[i, [6, 7, 10, 11]] = 0.25
            elif any(k in st for k in ("HS", "H1", "H2", "LPC1", "LLPC1", "T4A", "T5A")):
                # Horizontal front-to-back optic flow (opponent B->F inhibition)
                W_pos[i, [6, 10]] = [0.90, 0.90]
                W_neg[i, [7, 11]] = [0.75, 0.75]
            elif any(k in st for k in ("LLPC2", "T4B", "T5B")):
                # Horizontal back-to-front optic flow
                W_pos[i, [7, 11]] = [0.90, 0.90]
                W_neg[i, [6, 10]] = [0.75, 0.75]
            elif any(k in st for k in ("VS", "LLPC3", "T4D", "T5D")):
                # Vertical downward optic flow (opponent upward inhibition)
                W_pos[i, [9, 13]] = [0.90, 0.90]
                W_neg[i, [8, 12]] = [0.75, 0.75]
            elif any(k in st for k in ("T4C", "T5C")):
                # Vertical upward optic flow
                W_pos[i, [8, 12]] = [0.90, 0.90]
                W_neg[i, [9, 13]] = [0.75, 0.75]
            elif "LPTC" in st or "T4" in st or "T5" in st:
                # General directional optic flow
                W_pos[i, [6, 9, 10, 13]] = 0.45
                W_neg[i, [7, 8, 11, 12]] = 0.35
            elif any(k in st for k in ("METU", "TUBU")):
                # Skylight / compass / celestial UV-green contrast
                W_pos[i, [0, 1, 4]] = [0.45, 0.40, 0.35]
                chroma_w[i, 0] = 0.38   # UV/Blue (R7) skylight cue
                chroma_w[i, 1] = 0.18   # Green (R8) ground/horizon cue
            else:
                # General visual projection neuron (balanced ON/OFF contrast + motion)
                W_pos[i, [0, 1, 2, 3, 5]] = [0.28, 0.25, 0.28, 0.28, 0.22]
                W_pos[i, [6, 7, 8, 9, 10, 11, 12, 13]] = 0.08

        # Upgrade to exact MaleCNS v1.0 EM `assignedOlHex1/2 -> ol_intrinsic -> VPN` receptive fields!
        bids = ret.get("body_ids")
        if bids is None and engine is not None and hasattr(engine, "body_ids"):
            bids = engine.body_ids[indices]
        if bids is not None:
            em_map = _load_or_build_malecns_em_vpn_14ch()
            if em_map is not None:
                bid_to_row = em_map["bid_to_row"]
                has_em = em_map["has_em"]
                P_em = em_map["P_col"]
                Wp_em = em_map["W_opt_pos"]
                Wn_em = em_map["W_opt_neg"]
                matched_local = []
                matched_em = []
                for i, b in enumerate(np.asarray(bids, dtype=np.int64).tolist()):
                    r_em = bid_to_row.get(int(b), -1)
                    if r_em >= 0 and has_em[r_em]:
                        matched_local.append(i)
                        matched_em.append(r_em)
                if matched_local:
                    ml = np.asarray(matched_local, dtype=np.int64)
                    me = np.asarray(matched_em, dtype=np.int64)
                    P[ml] = P_em[me].toarray()
                    W_pos[ml] = Wp_em[me]
                    W_neg[ml] = Wn_em[me]

        self._vpn_cache = {
            "indices": indices,
            "P": torch.as_tensor(P, dtype=torch.float32, device=self.device),
            "W_pos": torch.as_tensor(W_pos, dtype=torch.float32, device=self.device),
            "W_neg": torch.as_tensor(W_neg, dtype=torch.float32, device=self.device),
            "chroma_w": torch.as_tensor(chroma_w, dtype=torch.float32, device=self.device),
        }

    @torch.no_grad()
    def step_1ms(
        self,
        engine: Any,
        vision: np.ndarray | torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Advance compound eye by `1 ms` and inject physiological conductances into `engine`."""
        self._ensure_engine_bindings(engine)
        lum6, chroma2 = self._parse_and_sample_vision(vision)
        r_hist = self._step_photoreceptors_1ms(lum6, chroma2, stochastic=self.cfg.stochastic_photons)

        if self._routing_mode == "r18" and self._r18_cache is not None:
            cache = self._r18_cache
            g_r16 = torch.clamp(self.last_g_trp_r16 - self.g_trp_dark_eq, min=0.0).reshape(-1)
            g_r7 = torch.clamp(self.last_g_trp_r7 - self.g_trp_dark_eq, min=0.0).reshape(-1)
            g_r8 = torch.clamp(self.last_g_trp_r8 - self.g_trp_dark_eq, min=0.0).reshape(-1)

            fcol = cache["flat_col"]
            g_exc = torch.zeros_like(fcol, dtype=torch.float32)
            g_exc = torch.where(cache["is_r16"], g_r16[fcol], g_exc)
            g_exc = torch.where(cache["is_r7"], g_r7[fcol], g_exc)
            g_exc = torch.where(cache["is_r8"], g_r8[fcol], g_exc)
            g_exc = torch.clamp(g_exc * self.cfg.r18_g_exc_gain_ns, 0.0, 25.0)

            g_exc_np = g_exc.detach().cpu().numpy()
            engine.add_external_conductance(cache["indices"], g_exc_nS=g_exc_np, g_inh_nS=None)
            return {
                "routing_mode": "full_malecns_r18",
                "n_targets": int(len(cache["indices"])),
                "mean_g_exc_nS": float(g_exc_np.mean()) if len(g_exc_np) else 0.0,
                "max_g_exc_nS": float(g_exc_np.max()) if len(g_exc_np) else 0.0,
                "mean_g_inh_nS": 0.0,
                "mean_v_photo_mv": float(self.v_r.mean().item()),
                "mean_microsaccade_um": float(self.x_micro.mean().item()),
            }

        # Fast causal ON/OFF Reichardt optic lobe -> retinotopic VPN projection
        r_out = self._step_optic_lobe_1ms(r_hist)
        if self._vpn_cache is None or len(self._vpn_cache["indices"]) == 0:
            return {
                "routing_mode": "vpn",
                "n_targets": 0,
                "mean_g_exc_nS": 0.0,
                "max_g_exc_nS": 0.0,
                "mean_g_inh_nS": 0.0,
                "mean_v_photo_mv": float(self.v_r.mean().item()),
                "mean_microsaccade_um": float(self.x_micro.mean().item()),
            }

        cache = self._vpn_cache
        delta_r = (r_out - self.r_out_eq.view(1, 1, -1)).reshape(2 * N_HEX_COLS, N_OPTIC_CHANNELS)
        dr_pool = cache["P"] @ delta_r

        db = self.cfg.vpn_deadband
        dr_pos = F.relu(dr_pool - db)
        dr_neg = F.relu(-dr_pool - db)

        # Optional UV/Blue & Green chromatic skylight boost onto MeTu compass VPNs
        chroma_flat = torch.stack([
            torch.clamp(self.last_g_trp_r7 - self.g_trp_dark_eq, min=0.0),
            torch.clamp(self.last_g_trp_r8 - self.g_trp_dark_eq, min=0.0),
        ], dim=-1).reshape(2 * N_HEX_COLS, 2)
        chroma_pool = torch.tanh((cache["P"] @ chroma_flat) * 0.45)
        g_chroma = (cache["chroma_w"] * chroma_pool).sum(dim=1)

        vpn_ge = self.cfg.vpn_g_exc_gain_ns * (
            (cache["W_pos"] * dr_pos).sum(dim=1) + (cache["W_neg"] * dr_neg).sum(dim=1) + g_chroma
        )
        vpn_gi = self.cfg.vpn_g_inh_gain_ns * (
            (cache["W_neg"] * dr_pos).sum(dim=1) + (cache["W_pos"] * dr_neg).sum(dim=1)
        )
        vpn_ge = torch.clamp(vpn_ge, 0.0, 25.0)
        vpn_gi = torch.clamp(vpn_gi, 0.0, 25.0)

        ge_np = vpn_ge.detach().cpu().numpy()
        gi_np = vpn_gi.detach().cpu().numpy()
        engine.add_external_conductance(cache["indices"], g_exc_nS=ge_np, g_inh_nS=gi_np)
        return {
            "routing_mode": "optic_lobe_vpn",
            "n_targets": int(len(cache["indices"])),
            "mean_g_exc_nS": float(ge_np.mean()),
            "max_g_exc_nS": float(ge_np.max()),
            "mean_g_inh_nS": float(gi_np.mean()),
            "mean_v_photo_mv": float(self.v_r.mean().item()),
            "mean_microsaccade_um": float(self.x_micro.mean().item()),
        }


# ---------------------------------------------------------------------------
# Dorsal Ocelli Port (3 Dorsal Ocelli [L, C, R] -> Fast OFF-Flicker & Roll)
# ---------------------------------------------------------------------------

@dataclass
class OcelliConfig:
    """Biophysical parameters for fast 3-ocellus dorsal skylight & roll phototransduction."""

    tau_1_ms: float = 2.0      # Ultra-fast phototransduction rise (>80 Hz flicker fusion)
    tau_2_ms: float = 10.0     # Fast phasic differentiation
    tau_ad_ms: float = 150.0   # Weber light adaptation
    i_amb: float = 0.08
    i_0: float = 0.12
    i_half: float = 0.35
    g_inh_tonic_max_ns: float = 5.5   # Light-evoked Ort histaminergic Cl- conductance onto OCG
    g_exc_off_rebound_ns: float = 4.2 # Fast OFF-flicker disinhibitory rebound drive
    g_roll_gain_ns: float = 3.0       # Left-vs-right horizon roll opponent modulation


class DorsalOcelliPort:
    """3-ocellus (`[Left, Center, Right]`) dorsal skylight & horizon-roll sensory port onto `OCG`."""

    def __init__(self, cfg: OcelliConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else OcelliConfig()
        self._rf_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._engine_cache_id: int | None = None
        self._ocg_left = np.zeros(0, dtype=np.int64)
        self._ocg_right = np.zeros(0, dtype=np.int64)
        self._ocg_all = np.zeros(0, dtype=np.int64)
        self.reset()

    def reset(self, initial_lum: tuple[float, float, float] = (0.35, 0.35, 0.35)) -> None:
        p = self.cfg
        init_i = np.asarray(initial_lum, dtype=np.float64)
        self.i_bar = init_i.copy()
        c0 = (init_i + p.i_amb) / (self.i_bar + p.i_0)
        self.u_fast = c0.copy()
        self.r_slow = c0.copy()
        self.last_lum_lcr = init_i.copy()

    def _get_dorsal_rf(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (h, w)
        if key not in self._rf_cache:
            yy = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
            xx = np.linspace(0.0, 1.0, w, dtype=np.float64)[None, :]
            # Broad underfocused dorsal sky strip (upper ~35% of visual field)
            w_l = np.exp(-0.5 * (((xx - 0.22) / 0.20) ** 2 + ((yy - 0.16) / 0.16) ** 2))
            w_c = np.exp(-0.5 * (((xx - 0.50) / 0.20) ** 2 + ((yy - 0.14) / 0.15) ** 2))
            w_r = np.exp(-0.5 * (((xx - 0.78) / 0.20) ** 2 + ((yy - 0.16) / 0.16) ** 2))
            w_l /= max(float(w_l.sum()), 1e-12)
            w_c /= max(float(w_c.sum()), 1e-12)
            w_r /= max(float(w_r.sum()), 1e-12)
            self._rf_cache[key] = (w_l, w_c, w_r)
        return self._rf_cache[key]

    def extract_dorsal_irradiance(
        self,
        ocelli: np.ndarray | Sequence[float] | None = None,
        vision: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Extract `(3,)` `[L, C, R]` dorsal sky irradiance in `[0, 1]`."""
        if ocelli is not None:
            arr = np.asarray(ocelli, dtype=np.float64).reshape(-1)
            if arr.size != 3:
                raise ValueError(f"Expected (3,) [L, C, R] ocelli irradiance, got shape {np.asarray(ocelli).shape}")
            return np.clip(arr, 0.0, 1.0)

        if vision is not None:
            if isinstance(vision, torch.Tensor):
                im = vision.detach().cpu().numpy()
            else:
                im = np.asarray(vision)
            if np.issubdtype(im.dtype, np.integer):
                im = im.astype(np.float64) / 255.0
            else:
                im = im.astype(np.float64)
            im = np.clip(im, 0.0, 1.0)

            if im.ndim == 2 and im.shape == (2, N_HEX_COLS):
                dorsal = _HEX_Y_REL > 0.45
                medial = _HEX_X_REL > 0.35
                i_l = float(im[0, dorsal].mean())
                i_r = float(im[1, dorsal].mean())
                i_c = 0.5 * (float(im[0, dorsal & medial].mean()) + float(im[1, dorsal & medial].mean()))
                return np.array([i_l, i_c, i_r], dtype=np.float64)

            if im.ndim == 3:
                if im.shape[2] in (1, 3, 4):
                    im = im[:, :, :3].mean(axis=2)
                elif im.shape[0] in (1, 3, 4):
                    im = im[:3].mean(axis=0)
                else:
                    im = im.mean(axis=-1)
            if im.ndim == 2 and min(im.shape) >= 2:
                w_l, w_c, w_r = self._get_dorsal_rf(im.shape[0], im.shape[1])
                return np.array([
                    float((im * w_l).sum()),
                    float((im * w_c).sum()),
                    float((im * w_r).sum()),
                ], dtype=np.float64)

        return np.array([0.35, 0.35, 0.35], dtype=np.float64)

    def _ensure_engine_bindings(self, engine: Any) -> None:
        eid = id(engine)
        if self._engine_cache_id == eid:
            return
        self._engine_cache_id = eid
        self._ocg_left = np.asarray(engine.resolve_indices("OCG", side="left"), dtype=np.int64)
        self._ocg_right = np.asarray(engine.resolve_indices("OCG", side="right"), dtype=np.int64)
        self._ocg_all = np.asarray(engine.resolve_indices("OCG"), dtype=np.int64)

    def step_1ms(
        self,
        engine: Any,
        *,
        ocelli: np.ndarray | Sequence[float] | None = None,
        vision: np.ndarray | torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Advance dorsal ocelli by `1 ms` and modulate `"OCG"` via histaminergic OFF-flicker & roll."""
        self._ensure_engine_bindings(engine)
        p = self.cfg
        i_o = self.extract_dorsal_irradiance(ocelli=ocelli, vision=vision)
        self.last_lum_lcr = i_o

        a_ad = -math.expm1(-1.0 / p.tau_ad_ms)
        a_1 = -math.expm1(-1.0 / p.tau_1_ms)
        a_2 = -math.expm1(-1.0 / p.tau_2_ms)

        self.i_bar += a_ad * (i_o - self.i_bar)
        c_o = (i_o + p.i_amb) / (self.i_bar + p.i_0)
        self.u_fast += a_1 * (c_o - self.u_fast)
        self.r_slow += a_2 * (self.u_fast - self.r_slow)

        # Phasic transient (positive = brightening -> histamine surge; negative = dimming -> OFF rebound!)
        # Deadband 0.08 prevents slow Weber light-adaptation decay from triggering false OFF-rebound.
        phasic = self.u_fast - self.r_slow
        tonic_hist = i_o / (i_o + p.i_half)
        g_inh_3 = np.clip(p.g_inh_tonic_max_ns * (0.25 + 0.75 * tonic_hist + 1.5 * np.maximum(0.0, phasic)), 0.0, 12.0)
        g_off_3 = np.clip(p.g_exc_off_rebound_ns * np.maximum(0.0, -phasic - 0.08) * 2.0, 0.0, 10.0)

        # Horizon roll cue: brighter left sky vs right sky (+ = rolled right, - = rolled left)
        roll_lr = float(i_o[0] - i_o[2])

        n_targets = 0
        mean_ge = 0.0
        mean_gi = 0.0

        if len(self._ocg_left) > 0 or len(self._ocg_right) > 0:
            if len(self._ocg_left) > 0:
                ge_l = float(g_off_3[0] + 0.5 * g_off_3[1] + p.g_roll_gain_ns * max(0.0, -roll_lr))
                gi_l = float(g_inh_3[0] + 0.3 * g_inh_3[1] + p.g_roll_gain_ns * max(0.0, roll_lr))
                engine.add_external_conductance(self._ocg_left, g_exc_nS=ge_l, g_inh_nS=gi_l)
                n_targets += len(self._ocg_left)
                mean_ge += ge_l * len(self._ocg_left)
                mean_gi += gi_l * len(self._ocg_left)
            if len(self._ocg_right) > 0:
                ge_r = float(g_off_3[2] + 0.5 * g_off_3[1] + p.g_roll_gain_ns * max(0.0, roll_lr))
                gi_r = float(g_inh_3[2] + 0.3 * g_inh_3[1] + p.g_roll_gain_ns * max(0.0, -roll_lr))
                engine.add_external_conductance(self._ocg_right, g_exc_nS=ge_r, g_inh_nS=gi_r)
                n_targets += len(self._ocg_right)
                mean_ge += ge_r * len(self._ocg_right)
                mean_gi += gi_r * len(self._ocg_right)
            if n_targets > 0:
                mean_ge /= n_targets
                mean_gi /= n_targets
        elif len(self._ocg_all) > 0:
            ge_m = float(g_off_3.mean())
            gi_m = float(g_inh_3.mean())
            engine.add_external_conductance(self._ocg_all, g_exc_nS=ge_m, g_inh_nS=gi_m)
            n_targets = len(self._ocg_all)
            mean_ge, mean_gi = ge_m, gi_m

        return {
            "lum_lcr": i_o.astype(np.float32),
            "phasic_lcr": phasic.astype(np.float32),
            "roll_lr": roll_lr,
            "n_targets": n_targets,
            "mean_g_exc_nS": mean_ge,
            "mean_g_inh_nS": mean_gi,
        }
