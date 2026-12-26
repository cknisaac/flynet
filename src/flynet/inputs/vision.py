"""Biophysical compound-eye, color/polarization, native 92.4k optic-lobe, and dorsal ocelli sensory ports for FlyNet (v2.0).

Implements:
  1. `CompoundEyeVisionPort` (v2.0):
     - Accepts grayscale `(H, W)`, RGB `(H, W, 3)`, RGB+UV `(H, W, 4)` (`uint8` or `float32`),
       OR direct `(2, 721)` / `(2, 721, 3)` / `(2, 721, 4)` bilateral hexagonal ommatidial arrays.
     - *In vivo* *Drosophila* `Rh1-Rh6` spectral sensitivity curves (Sharkey et al. *Sci. Rep.* 2020),
       `70:30` yellow/pale stochastic `spineless` ommatidial mosaic (`R7p: Rh3, R8p: Rh5`;
       `R7y: Rh4, R8y: Rh6`; Wernet et al. *Nature* 2006), and dorsal-third `Rh3+Rh4` co-expression
       (Mazzoni et al. *PLoS Biol.* 2008).
     - Dorsal Rim Area (`DRA`) untwisted orthogonal `Rh3` Malus's-law skylight linear polarization
       analyzer (`R7d <-> R8d -> Dm-DRA1/2 -> MeTu -> TuBu -> ER4m -> EPG`; Hardcastle et al. *eLife* 2021).
     - Intra-ommatidial `R7 <-> R8` `HisCl1` & multi-columnar `Dm9` color-opponent circuitry
       (Schnaitmann et al. *Cell* 2018; Heath et al. *Curr. Biol.* 2020).
     - Kirschfeld asymmetric 6-ommatidia neural superposition trapezoid (mirror-flipped across the
       dorsal-ventral equator) + retinotopic `PLCb`-driven photomechanical microsaccades
       (Juusola et al. *eLife* 2017; Kemppainen et al. *Curr. Biol.* 2022).
     - Dual v2.0 routing:
         * `"full_malecns"`: Couples `Shaker/Shab`-compressed `TRP/TRPL + K+` conductances directly
           onto MaleCNS v1.0's `R1-R6`, `R7p`, `R7y`, `R8p`, `R8y`, `R7d`, `R8d`, and `HBeyelet`
           cells (keeping `V_photo` in `[-60, -25] mV` without saturation), PLUS hybrid direct
           `Ort` histamine + adapted OFF rebound onto the `~70%` peripheral lamina `L1/L2/L3`
           cartridges whose `R1-R6` somata were truncated at the FIB-SEM boundary — reviving full
           100%-FOV ON and OFF graded transmission across all `92,399` native optic-lobe cells!
         * `"fast_75k"` / `"lite_6k"`: Runs Groschner et al. (*Nature* 2022) shunting-`GluCla` vs
           hyperpolarizing-`Rdl` `T4/T5` multiplication, locomotor `oa_optic_gain` temporal/gain
           acceleration (Chiappe et al. 2010), nonlinear $L_3$ subunit pooling + wide-field `Li`
           surround veto for true small-object selectivity on `LC10`/`LC11` (`0` spikes to
           wide-field flash; Keleş & Frye 2017; Ribeiro et al. 2018), `LPLC2` radial looming
           coincidence, `LPi` null-direction opponency on `HS/VS`, opponent color/polarization
           projection onto `MeTu`, and `Rh6` circadian photic drive onto `s-LNv` (`+`) / `l-LNv` (`-`).
  2. `DorsalOcelliPort` (v2.0):
     - Samples dorsal sky irradiance weighted by ocellar `Rh2` violet-blue (`420 nm`) sensitivity
       (Pollock & Benzer *Nature* 1988; Sharkey et al. 2020) and drives ultra-fast `< 5 ms`
       horizon-roll & OFF-flicker conductances directly onto lateralized `OCG01/02` (coupled via
       `ShakB` gap junctions to `DNp20/DNp22/VS`) AND `DNp28` (`oDN1`; Suver et al. 2016).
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

# Tangential Dorsal Rim Area (DRA) untwisted Rh3 microvillar analyzer angle psi_DRA(c) (Hardcastle et al. 2021)
_DRA_PSI_RAD = (np.arctan2(_HEX_Y_REL, _HEX_X_REL) + 0.5 * math.pi).astype(np.float32)
_IS_DRA_COL = (_HEX_Y_REL > 0.65).astype(np.float32)
_IS_DORSAL_THIRD = (_HEX_Y_REL > 0.33).astype(np.float32)

COLUMNAR_TYPES: tuple[str, ...] = (
    "L1", "L2", "L3", "L5", "Lai", "C2", "C3",
    "Mi1", "Tm3", "Mi4", "Mi9", "Tm1", "Tm2", "Tm4", "Tm9", "CT1",
    "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d",
)
COL_IDX: dict[str, int] = {name: i for i, name in enumerate(COLUMNAR_TYPES)}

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
        "P_l1": P_l1,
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
    g_shunt: torch.Tensor | float = 0.0,
    e_shunt: float = -68.0,
) -> torch.Tensor:
    """Unconditionally stable exponential-Euler conductance update supporting distinct shunting GluCla vs Rdl."""
    g_tot = g_l + g_exc + g_inh + g_shunt
    v_inf = (g_l * e_l + g_exc * e_exc + g_inh * e_inh + g_shunt * e_shunt) / g_tot
    return v_inf + (v - v_inf) * torch.exp(-(g_tot / c_m) * dt)


def _build_sampling_grid(
    vision_arena: VisionArenaMode,
    fov_deg: float,
) -> np.ndarray:
    """Build bilateral `(2, 721, 2)` normalized `(x_img, y_img)` sampling coordinates in `[-1, 1]`."""
    overlap_deg = 15.0

    if vision_arena == "spherical_360":
        az_l = -75.0 + 90.0 * _HEX_X_REL
        az_r = +75.0 - 90.0 * _HEX_X_REL
        el = 72.0 * _HEX_Y_REL
        x_l = np.clip(az_l / 180.0, -0.995, 0.995)
        x_r = np.clip(az_r / 180.0, -0.995, 0.995)
        y_img = np.clip(-el / 90.0, -0.995, 0.995)
    elif vision_arena == "flat_screen":
        hfov = float(np.clip(fov_deg if fov_deg <= 150.0 else 110.0, 30.0, 140.0))
        vfov = float(np.clip(hfov * 0.72, 24.0, 115.0))
        half_h_rad = math.radians(0.5 * hfov)
        half_v_rad = math.radians(0.5 * vfov)
        ov_rad = math.radians(min(overlap_deg, 0.25 * hfov))

        c_ang = 0.5 * (-half_h_rad + ov_rad)
        s_ang = 0.5 * (half_h_rad + ov_rad)
        az_l_rad = c_ang + s_ang * _HEX_X_REL
        az_r_rad = -c_ang - s_ang * _HEX_X_REL
        el_rad = (0.94 * half_v_rad) * _HEX_Y_REL

        tan_h = math.tan(half_h_rad)
        tan_v = math.tan(half_v_rad)
        x_l = np.clip(np.tan(az_l_rad) / tan_h, -0.985, 0.985)
        x_r = np.clip(np.tan(az_r_rad) / tan_h, -0.985, 0.985)
        y_l = np.clip(-np.tan(el_rad) / (np.maximum(np.cos(az_l_rad), 0.35) * tan_v), -0.985, 0.985)
        y_r = np.clip(-np.tan(el_rad) / (np.maximum(np.cos(az_r_rad), 0.35) * tan_v), -0.985, 0.985)
        grid = np.zeros((2, N_HEX_COLS, 2), dtype=np.float32)
        grid[0, :, 0] = x_l
        grid[0, :, 1] = y_l
        grid[1, :, 0] = x_r
        grid[1, :, 1] = y_r
        return grid
    else:
        hfov = float(np.clip(fov_deg, 60.0, 360.0))
        half_h = 0.5 * hfov
        ov = min(overlap_deg, 0.25 * half_h)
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
    """Precompute 721-column hex surround kernels, 4-cardinal T4/T5 tables, Kirschfeld trapezoid & microsaccade field."""
    dx = _HEX_X_EUC[:, None] - _HEX_X_EUC[None, :]
    dy = _HEX_Y_EUC[:, None] - _HEX_Y_EUC[None, :]
    dist2 = dx * dx + dy * dy

    def _annulus_li(sigma: float = 4.8, inner_r: float = 1.85) -> np.ndarray:
        k = np.exp(-0.5 * dist2 / (sigma * sigma)).astype(np.float32)
        k[dist2 < (inner_r * inner_r)] = 0.0
        k /= np.maximum(k.sum(axis=1, keepdims=True), 1e-8)
        return k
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

    # Kirschfeld / Braitenberg asymmetric 6-neighbor ommatidium trapezoid (mirror-flipped at equator y_rel < 0!)
    dorsal_trap = ((0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1), (-2, 1))
    ventral_trap = ((0, 1), (1, 0), (1, -1), (0, -1), (-1, 1), (2, -1))
    superpos_parent = np.zeros((N_HEX_COLS, 6), dtype=np.int64)
    for i, (ui, vi) in enumerate(FLYVIS_UV):
        trap = dorsal_trap if _HEX_Y_REL[i] >= 0.0 else ventral_trap
        for k_r, (du, dv) in enumerate(trap):
            superpos_parent[i, k_r] = _FLYVIS_UV_LOOKUP.get((ui + du, vi + dv), i)

    angles = np.array([0.15, 1.10, 2.05, 3.18, 4.15, 5.28], dtype=np.float64)
    r_jit = 0.0024
    superpos_offsets = np.stack([r_jit * np.cos(angles), r_jit * np.sin(angles)], axis=1).astype(np.float32)

    # Retinotopic microsaccade orientation vector field across the curved eye (Kemppainen et al. 2022)
    micro_field = np.zeros((2, N_HEX_COLS, 2), dtype=np.float32)
    eq_sign = np.where(_HEX_Y_REL >= 0.0, 1.0, 0.75).astype(np.float32)
    vx_l = -0.62 - 0.18 * _HEX_X_REL
    vy = 0.76 * eq_sign - 0.15 * _HEX_Y_REL
    norm_l = np.maximum(np.hypot(vx_l, vy), 1e-6)
    micro_field[0, :, 0] = vx_l / norm_l
    micro_field[0, :, 1] = vy / norm_l
    micro_field[1, :, 0] = -vx_l / norm_l
    micro_field[1, :, 1] = vy / norm_l

    # Discrete 1st-ring hexagonal spatial gradient operators (G_hex_x, G_hex_y) for direct (2, 721) hex inputs
    g_hex_x = np.zeros((N_HEX_COLS, N_HEX_COLS), dtype=np.float32)
    g_hex_y = np.zeros((N_HEX_COLS, N_HEX_COLS), dtype=np.float32)
    hex_nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
    for i, (ui, vi) in enumerate(FLYVIS_UV):
        xi, yi = float(_HEX_X_EUC[i]), float(_HEX_Y_EUC[i])
        n_js = [_FLYVIS_UV_LOOKUP[(ui + du, vi + dv)] for du, dv in hex_nbrs if (ui + du, vi + dv) in _FLYVIS_UV_LOOKUP]
        if n_js:
            inv_n = 1.0 / float(len(n_js))
            for j in n_js:
                dx_ij = float(_HEX_X_EUC[j]) - xi
                dy_ij = float(_HEX_Y_EUC[j]) - yi
                d2_ij = max(dx_ij * dx_ij + dy_ij * dy_ij, 1e-6)
                g_hex_x[i, j] += 2.0 * inv_n * (dx_ij / d2_ij)
                g_hex_x[i, i] -= 2.0 * inv_n * (dx_ij / d2_ij)
                g_hex_y[i, j] += 2.0 * inv_n * (dy_ij / d2_ij)
                g_hex_y[i, i] -= 2.0 * inv_n * (dy_ij / d2_ij)

    return {
        "W_lai": _gauss(2.5, exclude_center=True),
        "W_lawf": _gauss(3.8, exclude_center=False),
        "W_dm4": _gauss(3.2, exclude_center=False),
        "W_pm08": _gauss(3.0, exclude_center=False),
        "W_dm9": _gauss(2.2, exclude_center=False),
        "W_li": _annulus_li(4.8, inner_r=1.85),
        "trail_idx": trail_idx,
        "trail_wt": trail_wt,
        "lead_idx": lead_idx,
        "lead_wt": lead_wt,
        "valid_dir_mask": valid_dir_mask,
        "superpos_parent": superpos_parent,
        "superpos_offsets": superpos_offsets,
        "micro_field": micro_field,
        "G_hex_x": g_hex_x,
        "G_hex_y": g_hex_y,
    }


def _map_retinotopy_to_hex_xy(
    hex1: np.ndarray,
    hex2: np.ndarray,
    sides: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize `(hex1, hex2)` optic column coords to `(-1..1, -1..1)` + side_id `(0=L, 1=R)`.

    Fixes front-to-back mirror inversion (`hx = h2 - h1`, matching `_map_pq_to_hex_index` where
    `xc = (q - p) * sqrt(3)/2 = (hex2 - hex1 - 1) * sqrt(3)/2` -> `+1` frontal/anterior!).
    """
    n = len(hex1)
    h1 = np.asarray(hex1, dtype=np.float64)
    h2 = np.asarray(hex2, dtype=np.float64)
    side_id = np.array([1 if str(s).lower().startswith("r") else 0 for s in sides], dtype=np.int64)

    finite = np.isfinite(h1) & np.isfinite(h2)
    hx = np.where(finite, h2 - h1, 0.0)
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
    """Biophysical configuration for `CompoundEyeVisionPort` (v2.0)."""

    dt_ms: float = 1.0
    vision_arena: VisionArenaMode = "panoramic_240"
    fov_deg: float = 240.0
    psf_fwhm_deg: float = 5.2
    delta_phi_deg: float = 4.8
    enable_superposition: bool = True
    enable_microsaccades: bool = True
    stochastic_photons: bool = True
    yellow_ommatidia_fraction: float = 0.70  # Spineless 70% yellow (Rh4/Rh6) : 30% pale (Rh3/Rh5)

    # PLCb/PIP2 photomechanical microsaccades (Hardie & Franze 2012; Juusola et al. 2017)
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
    r18_g_scale: float = 0.14            # Compensates 1/(1-q_ach) so bright R1-R8 stays Shab-compressed in [-35, -24] mV!
    orphan_lamina_ort_ns: float = 3.2    # Hybrid Ort Cl- histamine drive onto peripheral orphan L1/L2/L3 columns
    orphan_lamina_off_ns: float = 2.8    # Adapted OFF-disinhibition rebound onto orphan L2/L3 columns
    vpn_g_exc_gain_ns: float = 4.8
    vpn_g_inh_gain_ns: float = 4.4
    small_obj_gain_ns: float = 19.5      # Peak-normalized L4 subunit gain onto LC10 / LC11 (Keles 2020; Tanaka & Clark 2020)
    widefield_li_veto_ns: float = 16.0   # Wide-field Lobula Intrinsic (Li) GABAergic/GluCla veto onto LC10 / LC11
    vpn_deadband: float = 0.012
    e_exc_mv: float = 0.0
    e_cl_mv: float = -75.0


class CompoundEyeVisionPort:
    """Biophysical compound-eye visual front-end with `Rh1-Rh6` color, `DRA` polarization, and dual routing."""

    def __init__(
        self,
        *,
        vision_arena: VisionArenaMode = "panoramic_240",
        fov_deg: float = 240.0,
        device: str | torch.device = "cpu",
        cfg: VisionConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg if cfg is not None else VisionConfig(vision_arena=vision_arena, fov_deg=float(fov_deg))
        self.device = torch.device(device)
        self.seed = int(seed)
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(self.seed + 101)

        geom = _build_hex_kernels()
        dev = self.device
        self.W_lai = torch.as_tensor(geom["W_lai"], dtype=torch.float32, device=dev)
        self.W_lawf = torch.as_tensor(geom["W_lawf"], dtype=torch.float32, device=dev)
        self.W_dm4 = torch.as_tensor(geom["W_dm4"], dtype=torch.float32, device=dev)
        self.W_pm08 = torch.as_tensor(geom["W_pm08"], dtype=torch.float32, device=dev)
        self.W_dm9 = torch.as_tensor(geom["W_dm9"], dtype=torch.float32, device=dev)
        self.W_li = torch.as_tensor(geom["W_li"], dtype=torch.float32, device=dev)
        self.trail_idx = torch.as_tensor(geom["trail_idx"], dtype=torch.long, device=dev)
        self.trail_wt = torch.as_tensor(geom["trail_wt"], dtype=torch.float32, device=dev)
        self.lead_idx = torch.as_tensor(geom["lead_idx"], dtype=torch.long, device=dev)
        self.lead_wt = torch.as_tensor(geom["lead_wt"], dtype=torch.float32, device=dev)
        self.valid_dir_mask = torch.as_tensor(geom["valid_dir_mask"], dtype=torch.float32, device=dev)
        self.superpos_parent = torch.as_tensor(geom["superpos_parent"], dtype=torch.long, device=dev)
        self.superpos_offsets = torch.as_tensor(geom["superpos_offsets"], dtype=torch.float32, device=dev)
        self.micro_dir_field = torch.as_tensor(geom["micro_field"], dtype=torch.float32, device=dev)
        self.G_hex_x = torch.as_tensor(geom["G_hex_x"], dtype=torch.float32, device=dev)
        self.G_hex_y = torch.as_tensor(geom["G_hex_y"], dtype=torch.float32, device=dev)

        self.dra_psi_rad = torch.as_tensor(_DRA_PSI_RAD, dtype=torch.float32, device=dev).unsqueeze(0)  # (1, 721)
        self.is_dra_col = torch.as_tensor(_IS_DRA_COL, dtype=torch.float32, device=dev).unsqueeze(0)
        self.is_dorsal_third = torch.as_tensor(_IS_DORSAL_THIRD, dtype=torch.float32, device=dev).unsqueeze(0)

        # Deterministic seeded 70% yellow (Rh4/Rh6) : 30% pale (Rh3/Rh5) spineless mosaic (Wernet et al. 2006)
        rng_ss = np.random.default_rng(self.seed + 7030)
        is_y_np = (rng_ss.random((2, N_HEX_COLS)) < float(self.cfg.yellow_ommatidia_fraction)).astype(np.bool_)
        self.is_yellow_col = torch.as_tensor(is_y_np, dtype=torch.bool, device=dev)

        self.base_grid = torch.as_tensor(
            _build_sampling_grid(self.cfg.vision_arena, self.cfg.fov_deg),
            dtype=torch.float32,
            device=dev,
        )

        self._psf_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._engine_cache_id: int | None = None
        self._routing_mode: str = "vpn"
        self._r18_cache: dict[str, Any] | None = None
        self._vpn_cache: dict[str, Any] | None = None
        self._lptc_ec_idx: torch.Tensor = torch.zeros(0, dtype=torch.long, device=dev)
        self._lptc_ec_pvec: torch.Tensor = torch.zeros((0, 3), dtype=torch.float32, device=dev)

        self._alloc_states()
        self._calibrate_dark_equilibrium()
        self.reset()

    def _alloc_states(self) -> None:
        dev = self.device
        self.pip2_adapt = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.p_pip2 = torch.ones((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.a_mech = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.t_pupil = torch.ones((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.x_micro = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.u_lo_lp = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.u_lo_surr_lp = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.last_tau_bump_ms: float = 8.5

        # R1-R6 6-ommatidia superposition photoreceptors (2, 721, 6)
        sh6 = (2, N_HEX_COLS, 6)
        self.q1 = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.q2 = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.q3 = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.n_ref = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.c_ca = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.a_inac = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self.v_r = torch.full(sh6, -60.0, dtype=torch.float32, device=dev)
        self.n_shab = torch.full(sh6, 0.04, dtype=torch.float32, device=dev)
        self.m_shaker = torch.full(sh6, 0.05, dtype=torch.float32, device=dev)
        self.h_shaker = torch.full(sh6, 0.70, dtype=torch.float32, device=dev)
        self.last_g_trp_r16 = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.last_g_k_r16 = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.r_hist_adapt = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)

        # 6 inner chromatic/polarization channels per column:
        # [0: Rh3 (R7p), 1: Rh4 (R7y), 2: Rh5 (R8p), 3: Rh6 (R8y/HB), 4: R7d_DRA, 5: R8d_DRA]
        shc = (2, N_HEX_COLS, 6)
        self.q1_c = torch.zeros(shc, dtype=torch.float32, device=dev)
        self.q2_c = torch.zeros(shc, dtype=torch.float32, device=dev)
        self.q3_c = torch.zeros(shc, dtype=torch.float32, device=dev)
        self.n_ref_c = torch.zeros(shc, dtype=torch.float32, device=dev)
        self.c_ca_c = torch.zeros(shc, dtype=torch.float32, device=dev)
        self.a_inac_c = torch.zeros(shc, dtype=torch.float32, device=dev)
        self.v_r_c = torch.full(shc, -60.0, dtype=torch.float32, device=dev)
        self.last_g_trp_c6 = torch.zeros(shc, dtype=torch.float32, device=dev)
        self.last_g_k_c6 = torch.zeros(shc, dtype=torch.float32, device=dev)
        # Mosaic-selected R7 & R8 TRP views (backward-compatible attributes)
        self.last_g_trp_r7 = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.last_g_trp_r8 = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)

        # Multi-columnar Dm9 horizontal color-opponent interneuron & sustained Rh6 HBeyelet state
        self.v_dm9 = torch.full((2, N_HEX_COLS), -50.0, dtype=torch.float32, device=dev)
        self.hb_irrad_lp = torch.zeros(2, dtype=torch.float32, device=dev)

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
        r_out = torch.zeros((2, N_HEX_COLS, N_OPTIC_CHANNELS), dtype=torch.float32, device=self.device)
        for _ in range(settle_ms):
            r_hist = self._step_photoreceptors_1ms(zeros6, zeros6, stochastic=False)
            r_out = self._step_optic_lobe_1ms(r_hist, oa_gain=1.0)
        self.g_trp_dark_eq.copy_(self.last_g_trp_r16.mean())
        self.r_out_eq.copy_(r_out.mean(dim=(0, 1)))
        snap_names = (
            "pip2_adapt", "p_pip2", "a_mech", "t_pupil", "x_micro", "u_lo_lp", "u_lo_surr_lp",
            "q1", "q2", "q3", "n_ref", "c_ca", "a_inac", "v_r", "n_shab", "m_shaker", "h_shaker",
            "last_g_trp_r16", "last_g_k_r16", "r_hist_adapt",
            "q1_c", "q2_c", "q3_c", "n_ref_c", "c_ca_c", "a_inac_c", "v_r_c",
            "last_g_trp_c6", "last_g_k_c6", "last_g_trp_r7", "last_g_trp_r8",
            "v_dm9", "hb_irrad_lp",
            "v_col", "v_ct1_lo1", "v_lawf1", "v_lawf2", "v_dm4", "v_pm08_on", "v_pm08_off", "v_t2",
        )
        self._dark_snapshot = {k: getattr(self, k).clone() for k in snap_names}

    def reset(self) -> None:
        """Reset retinal, photoreceptor, color-opponent, and optic-lobe states to dark equilibrium."""
        for k, snap in self._dark_snapshot.items():
            getattr(self, k).copy_(snap)
        self.last_tau_bump_ms = 8.5
        self._gen.manual_seed(self.seed + 101)

    def _get_psf_kernels(self, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (h, w)
        if key not in self._psf_cache:
            spacing_px = 0.0187 * float(min(h, w))
            sigma_wide = max(0.65, (self.cfg.psf_fwhm_deg / 2.35482) / self.cfg.delta_phi_deg * spacing_px)
            sigma_narrow = max(0.45, (3.7 / 2.35482) / self.cfg.delta_phi_deg * spacing_px)
            radius = max(1, min(16, int(math.ceil(3.0 * sigma_wide))))
            xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=self.device)
            kw = torch.exp(-0.5 * (xs / sigma_wide) ** 2)
            kw = kw / kw.sum()
            kn = torch.exp(-0.5 * (xs / sigma_narrow) ** 2)
            kn = kn / kn.sum()
            self._psf_cache[key] = (
                kw.view(1, 1, 1, -1),
                kw.view(1, 1, -1, 1),
                kn.view(1, 1, 1, -1),
                kn.view(1, 1, -1, 1),
            )
        return self._psf_cache[key]

    @torch.no_grad()
    def _rgb_uv_to_opsins(
        self,
        r_ch: torch.Tensor,
        g_ch: torch.Tensor,
        b_ch: torch.Tensor,
        uv_ch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sharkey et al. (*Sci. Rep.* 2020) *in vivo* red-eyed *Drosophila* `Rh1, Rh3, Rh4, Rh5, Rh6` spectral templates (HDR-preserving)."""
        rh1 = (0.24 * uv_ch + 0.34 * b_ch + 0.40 * g_ch + 0.02 * r_ch).clamp(0.0, 100.0)
        rh3 = (0.90 * uv_ch + 0.10 * b_ch).clamp(0.0, 100.0)
        rh4 = (0.72 * uv_ch + 0.26 * b_ch + 0.02 * g_ch).clamp(0.0, 100.0)
        rh5 = (0.12 * uv_ch + 0.76 * b_ch + 0.12 * g_ch).clamp(0.0, 100.0)
        rh6 = (0.08 * b_ch + 0.56 * g_ch + 0.36 * r_ch).clamp(0.0, 100.0)
        return rh1, rh3, rh4, rh5, rh6

    @torch.no_grad()
    def _apply_dra_polarization(
        self,
        rh3_col: torch.Tensor,
        rh4_col: torch.Tensor,
        rh5_col: torch.Tensor,
        rh6_col: torch.Tensor,
        sky_pol_angle_rad: float | np.ndarray | None,
        sky_pol_degree: float,
    ) -> torch.Tensor:
        """Assemble `(2, 721, 6)` `[Rh3, Rh4_dorsal_coexp, Rh5, Rh6, R7d_DRA, R8d_DRA]` with Malus's-law E-vector opponency."""
        # Dorsal-third R7y co-expresses Rh3 + Rh4 (Mazzoni et al. 2008 PLoS Biol)
        rh4_eff = torch.clamp(rh4_col * (1.0 - 0.30 * self.is_dorsal_third) + 0.30 * self.is_dorsal_third * rh3_col, 0.0, 100.0)

        d_pol = float(max(0.0, min(1.0, sky_pol_degree)))
        if d_pol > 1e-4 and sky_pol_angle_rad is not None:
            if isinstance(sky_pol_angle_rad, (int, float)):
                chi = torch.full_like(self.dra_psi_rad, float(sky_pol_angle_rad))
            else:
                chi_arr = np.asarray(sky_pol_angle_rad, dtype=np.float32)
                chi = torch.as_tensor(chi_arr, dtype=torch.float32, device=self.device)
                if chi.ndim == 0:
                    chi = chi.view(1, 1)
                elif chi.shape == (N_HEX_COLS,):
                    chi = chi.unsqueeze(0)
            # PS = 7.0 -> modulation depth (PS - 1) / (PS + 1) = 0.75 across orthogonal untwisted R7d / R8d
            mod = 0.75 * d_pol * torch.cos(2.0 * (chi - self.dra_psi_rad))
            # If sky_pol_degree > 0 even without explicit RGB frame (e.g. pure polarization cue), provide base UV sky 0.35
            uv_dra = torch.where(rh3_col > 1e-4, rh3_col, torch.full_like(rh3_col, 0.35 * d_pol))
            r7d = torch.clamp(uv_dra * (1.0 + mod), 0.0, 100.0)
            r8d = torch.clamp(uv_dra * (1.0 - mod), 0.0, 100.0)
        else:
            r7d = rh3_col
            r8d = rh3_col

        return torch.stack([rh3_col, rh4_eff, rh5_col, rh6_col, r7d, r8d], dim=-1)

    @torch.no_grad()
    def _parse_and_sample_vision(
        self,
        vision: np.ndarray | torch.Tensor | None,
        sky_pol_angle_rad: float | np.ndarray | None = None,
        sky_pol_degree: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert ANY image or `(2, 721)` hex array into `(lum6, chroma6)`."""
        dev = self.device
        if vision is None:
            z1 = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
            c6 = self._apply_dra_polarization(z1, z1, z1, z1, sky_pol_angle_rad, sky_pol_degree)
            return torch.zeros((2, N_HEX_COLS, 6), dtype=torch.float32, device=dev), c6

        is_float_input = False
        if isinstance(vision, torch.Tensor):
            t = vision.detach()
            is_float_input = t.is_floating_point()
            t = (t.to(dtype=torch.float32) / 255.0) if not is_float_input else t.to(dtype=torch.float32)
            t = torch.nan_to_num(t.to(device=dev), nan=0.0, posinf=100.0, neginf=0.0).clamp(0.0, 100.0 if is_float_input else 1.0)
        else:
            arr = np.asarray(vision)
            is_float_input = not np.issubdtype(arr.dtype, np.integer)
            arr_f = (arr.astype(np.float32) / 255.0) if not is_float_input else arr.astype(np.float32)
            arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=100.0, neginf=0.0)
            t = torch.as_tensor(np.clip(arr_f, 0.0, 100.0 if is_float_input else 1.0), dtype=torch.float32, device=dev)

        def _shift_hex_2d(field_2d: torch.Tensor) -> torch.Tensor:
            if not self.cfg.enable_microsaccades:
                return field_2d
            # Discrete hexagonal optical-axis shift (~0.32 interommatidial units per um rhabdomere contraction)
            d_hex = (0.32 * self.x_micro / max(self.cfg.micro_x_max_um, 1e-4)).unsqueeze(-1) * self.micro_dir_field
            gx = field_2d @ self.G_hex_x.t()
            gy = field_2d @ self.G_hex_y.t()
            return torch.clamp(field_2d + d_hex[:, :, 0] * gx - d_hex[:, :, 1] * gy, 0.0, 100.0)

        # Case 1: Direct bilateral hexagonal ommatidial input (2, 721) or (2, 721, 3/4)
        if t.ndim == 2 and t.shape == (2, N_HEX_COLS):
            t_sh = _shift_hex_2d(t)
            if self.cfg.enable_superposition:
                lum6 = (0.55 * t_sh.unsqueeze(-1) + 0.45 * t_sh[:, self.superpos_parent]).contiguous()
            else:
                lum6 = t_sh.unsqueeze(-1).expand(2, N_HEX_COLS, 6).contiguous()
            c6 = self._apply_dra_polarization(t_sh, t_sh, t_sh, t_sh, sky_pol_angle_rad, sky_pol_degree)
            return lum6, c6
        if t.ndim == 3 and t.shape[:2] == (2, N_HEX_COLS) and t.shape[2] >= 3:
            r_ch, g_ch, b_ch = t[:, :, 0], t[:, :, 1], t[:, :, 2]
            uv_ch = t[:, :, 3] if (t.shape[2] == 4 and is_float_input) else (0.85 * b_ch)
            rh1, rh3, rh4, rh5, rh6 = self._rgb_uv_to_opsins(r_ch, g_ch, b_ch, uv_ch)
            rh1_s, rh3_s, rh4_s, rh5_s, rh6_s = (
                _shift_hex_2d(rh1), _shift_hex_2d(rh3), _shift_hex_2d(rh4), _shift_hex_2d(rh5), _shift_hex_2d(rh6)
            )
            if self.cfg.enable_superposition:
                lum6 = (0.55 * rh1_s.unsqueeze(-1) + 0.45 * rh1_s[:, self.superpos_parent]).contiguous()
            else:
                lum6 = rh1_s.unsqueeze(-1).expand(2, N_HEX_COLS, 6).contiguous()
            c6 = self._apply_dra_polarization(rh3_s, rh4_s, rh5_s, rh6_s, sky_pol_angle_rad, sky_pol_degree)
            return lum6, c6

        # Case 2: Arbitrary resolution 2D grayscale (H, W) or RGB/RGBUV (H, W, C)
        if t.ndim == 2:
            img_5 = t.unsqueeze(0).unsqueeze(0).expand(1, 5, t.shape[0], t.shape[1]).contiguous()
        elif t.ndim == 3:
            if t.shape[2] in (1, 3, 4):
                if t.shape[2] == 1:
                    y = t[:, :, 0]
                    img_5 = y.unsqueeze(0).unsqueeze(0).expand(1, 5, y.shape[0], y.shape[1]).contiguous()
                else:
                    r_ch, g_ch, b_ch = t[:, :, 0], t[:, :, 1], t[:, :, 2]
                    uv_ch = t[:, :, 3] if (t.shape[2] == 4 and is_float_input) else (0.85 * b_ch)
                    rh1, rh3, rh4, rh5, rh6 = self._rgb_uv_to_opsins(r_ch, g_ch, b_ch, uv_ch)
                    img_5 = torch.stack([rh1, rh3, rh4, rh5, rh6], dim=0).unsqueeze(0)
            elif t.shape[0] in (1, 3, 4):
                if t.shape[0] == 1:
                    y = t[0]
                    img_5 = y.unsqueeze(0).unsqueeze(0).expand(1, 5, y.shape[0], y.shape[1]).contiguous()
                else:
                    r_ch, g_ch, b_ch = t[0], t[1], t[2]
                    uv_ch = t[3] if (t.shape[0] == 4 and is_float_input) else (0.85 * b_ch)
                    rh1, rh3, rh4, rh5, rh6 = self._rgb_uv_to_opsins(r_ch, g_ch, b_ch, uv_ch)
                    img_5 = torch.stack([rh1, rh3, rh4, rh5, rh6], dim=0).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported 3D vision shape {tuple(t.shape)}")
        else:
            raise ValueError(f"Expected (H, W), (H, W, 3), (H, W, 4), or (2, 721) vision input, got {tuple(t.shape)}")

        _, _, h, w = img_5.shape
        kx, ky, kxn, kyn = self._get_psf_kernels(h, w)
        kx5 = kx.expand(5, 1, 1, -1)
        ky5 = ky.expand(5, 1, -1, 1)
        rx = kx.shape[-1] // 2
        ry = ky.shape[-2] // 2
        blurred_w = F.pad(img_5, (rx, rx, 0, 0), mode="replicate")
        blurred_w = F.conv2d(blurred_w, kx5, groups=5)
        blurred_w = F.pad(blurred_w, (0, 0, ry, ry), mode="replicate")
        blurred_w = F.conv2d(blurred_w, ky5, groups=5)  # (1, 5, H, W) wide 5.2 deg PSF

        # Axial rhabdomere contraction narrows acceptance angle Delta_rho (5.2 -> 3.7 deg; Juusola et al. 2017)!
        eta_sharp = float(0.45 * (self.x_micro.mean().item() / max(self.cfg.micro_x_max_um, 1e-4))) if self.cfg.enable_microsaccades else 0.0
        if eta_sharp > 0.01:
            blurred_n = F.pad(img_5, (rx, rx, 0, 0), mode="replicate")
            blurred_n = F.conv2d(blurred_n, kxn.expand(5, 1, 1, -1), groups=5)
            blurred_n = F.pad(blurred_n, (0, 0, ry, ry), mode="replicate")
            blurred_n = F.conv2d(blurred_n, kyn.expand(5, 1, -1, 1), groups=5)
            blurred = (1.0 - eta_sharp) * blurred_w + eta_sharp * blurred_n
        else:
            blurred = blurred_w

        # Retinotopic PLCb microsaccades: each R1-R6 receptor experiences its parent ommatidium's shift!
        if self.cfg.enable_microsaccades:
            shift_col = (self.x_micro * self.cfg.micro_um_to_norm).unsqueeze(-1) * self.micro_dir_field  # (2, 721, 2)
            centers = self.base_grid + shift_col
            if self.cfg.enable_superposition:
                parent_shifts = shift_col[:, self.superpos_parent]  # (2, 721, 6, 2)
                grid6 = self.base_grid.unsqueeze(2) + parent_shifts + self.superpos_offsets.view(1, 1, 6, 2)
            else:
                grid6 = centers.unsqueeze(2).expand(2, N_HEX_COLS, 6, 2)
        else:
            centers = self.base_grid
            if self.cfg.enable_superposition:
                grid6 = centers.unsqueeze(2) + self.superpos_offsets.view(1, 1, 6, 2)
            else:
                grid6 = centers.unsqueeze(2).expand(2, N_HEX_COLS, 6, 2)

        samp_rh1 = F.grid_sample(
            blurred[:, 0:1],
            grid6.reshape(1, 2 * N_HEX_COLS, 6, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).reshape(2, N_HEX_COLS, 6)

        samp_c4 = F.grid_sample(
            blurred[:, 1:5],
            centers.reshape(1, 2, N_HEX_COLS, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(0).permute(1, 2, 0).contiguous()  # (2, 721, 4) -> [Rh3, Rh4, Rh5, Rh6]

        c6 = self._apply_dra_polarization(
            samp_c4[:, :, 0], samp_c4[:, :, 1], samp_c4[:, :, 2], samp_c4[:, :, 3],
            sky_pol_angle_rad, sky_pol_degree,
        )
        return samp_rh1, c6

    @torch.no_grad()
    def _step_photoreceptors_1ms(
        self,
        lum6: torch.Tensor,
        chroma6: torch.Tensor,
        *,
        stochastic: bool,
    ) -> torch.Tensor:
        """30,000-microvillus TRP/TRPL + Shaker/Shab phototransduction + Dm9/HisCl1 color opponency."""
        cfg = self.cfg
        dt = cfg.dt_ms

        # --- R1-R6 (6-ommatidia Kirschfeld superposition + HDR longitudinal pupil + Ca2+/inaC Weber-Fechner) ---
        c_ca_mean = self.c_ca.mean(dim=-1)
        t_pup_inf = 0.10 + 0.90 / (1.0 + (c_ca_mean / 2.8) ** 1.5)
        self.t_pupil.add_((t_pup_inf - self.t_pupil) * (1.0 - math.exp(-dt / 1200.0)))

        lam_ms = (cfg.phi_dark_hz + self.t_pupil.unsqueeze(-1) * cfg.phi_max_hz * lum6) * (dt * 1e-3)
        n_ready = torch.clamp(cfg.n_microvilli - self.q1 - self.q2 - self.q3 - self.n_ref, min=0.0, max=cfg.n_microvilli)
        mean_abs = lam_ms * (n_ready / cfg.n_microvilli)
        k_abs = torch.poisson(torch.clamp(mean_abs, min=0.0), generator=self._gen) if stochastic else mean_abs
        k_abs = torch.minimum(k_abs, n_ready)

        self.a_inac.add_((self.c_ca - self.a_inac) * (1.0 - math.exp(-dt / 380.0)))
        tau_lat = torch.clamp(cfg.tau_lat_dark_ms / (1.0 + cfg.alpha_ca_lat * self.c_ca), min=5.0, max=cfg.tau_lat_dark_ms)
        p_lat = 1.0 - torch.exp(-3.0 * dt / tau_lat)
        # Ca2+ + inaC (eye-PKC) shortens quantum-bump duration ~5x (8.5 -> 1.7 ms) & NINAC speeds refractory recovery ~10x!
        tau_bump = torch.clamp(8.5 / (1.0 + 1.1 * self.c_ca + 0.7 * self.a_inac), min=1.7, max=8.5)
        self.last_tau_bump_ms = float(tau_bump.mean().item())
        p_bump = 1.0 - torch.exp(-dt / tau_bump)
        tau_ref = torch.clamp(85.0 / (1.0 + 1.8 * self.c_ca + 1.4 * self.a_inac), min=8.5, max=85.0)
        p_ref = 1.0 - torch.exp(-dt / tau_ref)

        f12 = self.q1 * p_lat
        f23 = self.q2 * p_lat
        f3r = self.q3 * p_bump
        fr0 = self.n_ref * p_ref
        self.q1.add_(k_abs - f12)
        self.q2.add_(f12 - f23)
        self.q3.add_(f23 - f3r)
        self.n_ref.add_(f3r - fr0)

        # True PIP2 depletion-resynthesis mass balance (Hardie & Franze 2012; Juusola et al. 2017):
        # Captures tonic vergence, fast ON contraction, active OFF resynthesis sweep, and micro-tremor refresh!
        plcb_flux = (f12.mean(dim=-1) / (cfg.n_microvilli * 0.012)).clamp(0.0, 4.0)
        tau_rdgb = 260.0 / (1.0 + 0.8 * c_ca_mean)
        dp_pip2 = (-0.018 * plcb_flux * self.p_pip2 + (1.0 - self.p_pip2) / tau_rdgb) * dt
        self.p_pip2.add_(dp_pip2).clamp_(0.05, 1.0)
        dep_pip2 = 1.0 - self.p_pip2
        self.pip2_adapt.add_((plcb_flux - self.pip2_adapt) * (1.0 - torch.exp(-dt / (40.0 / (1.0 + 2.0 * plcb_flux)))))
        self.a_mech.add_((dep_pip2 - self.a_mech) * (1.0 - math.exp(-dt / 95.0)))
        if stochastic:
            tremor = 0.035 * torch.randn(self.p_pip2.shape, dtype=torch.float32, device=self.device, generator=self._gen)
        else:
            tremor = torch.zeros_like(self.p_pip2)
        u_mech = torch.clamp(0.22 * dep_pip2 + 1.6 * torch.abs(dep_pip2 - self.a_mech) + tremor, 0.0, 2.0)
        x_tgt = cfg.micro_x_max_um * (u_mech / (u_mech + 0.14))
        tau_m_vec = torch.where(x_tgt > self.x_micro, cfg.micro_tau_rise_ms, cfg.micro_tau_relax_ms)
        self.x_micro.add_((x_tgt - self.x_micro) * (1.0 - torch.exp(-dt / tau_m_vec)))

        g_trp = cfg.g_qb_ns * self.q3 / ((1.0 + (self.c_ca / cfg.k_ca_half) ** 1.5) * (1.0 + self.a_inac / 1.6))
        ca_in = cfg.gamma_ca * g_trp * torch.clamp(cfg.e_trp_mv - self.v_r, min=0.0)
        self.c_ca.mul_(math.exp(-dt / cfg.tau_ca_ms)).add_(ca_in * dt)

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
            self.last_g_k_r16.copy_(g_k.mean(dim=-1))
            r_hist_cart = _sig(self.v_r, -45.0, 7.0).mean(dim=-1)
        else:
            self.last_g_trp_r16.copy_(g_trp[:, :, 0])
            self.last_g_k_r16.copy_(g_k[:, :, 0])
            r_hist_cart = _sig(self.v_r[:, :, 0], -45.0, 7.0)

        # Running 60 ms adapted histamine baseline for orphan lamina OFF disinhibition rebound
        self.r_hist_adapt.add_((r_hist_cart - self.r_hist_adapt) * (1.0 - math.exp(-dt / 60.0)))

        # --- R7p (Rh3), R7y (Rh4), R8p (Rh5), R8y (Rh6), R7d (DRA), R8d (DRA) ---
        n_micro_c = 0.5 * cfg.n_microvilli
        lam_c = (cfg.phi_dark_hz + self.t_pupil.unsqueeze(-1) * cfg.phi_max_hz * chroma6) * (dt * 1e-3)
        n_ready_c = torch.clamp(n_micro_c - self.q1_c - self.q2_c - self.q3_c - self.n_ref_c, min=0.0, max=n_micro_c)
        mean_abs_c = lam_c * (n_ready_c / n_micro_c)
        k_abs_c = torch.poisson(torch.clamp(mean_abs_c, min=0.0), generator=self._gen) if stochastic else mean_abs_c
        k_abs_c = torch.minimum(k_abs_c, n_ready_c)

        self.a_inac_c.add_((self.c_ca_c - self.a_inac_c) * (1.0 - math.exp(-dt / 380.0)))
        tau_lat_c = torch.clamp(cfg.tau_lat_dark_ms / (1.0 + cfg.alpha_ca_lat * self.c_ca_c), min=5.0, max=cfg.tau_lat_dark_ms)
        p_lat_c = 1.0 - torch.exp(-3.0 * dt / tau_lat_c)
        tau_bump_c = torch.clamp(8.5 / (1.0 + 1.1 * self.c_ca_c + 0.7 * self.a_inac_c), min=1.7, max=8.5)
        p_bump_c = 1.0 - torch.exp(-dt / tau_bump_c)
        p_ref_c = 1.0 - torch.exp(-dt / torch.clamp(85.0 / (1.0 + 1.8 * self.c_ca_c + 1.4 * self.a_inac_c), min=8.5, max=85.0))

        c12 = self.q1_c * p_lat_c
        c23 = self.q2_c * p_lat_c
        c3r = self.q3_c * p_bump_c
        cr0 = self.n_ref_c * p_ref_c
        self.q1_c.add_(k_abs_c - c12)
        self.q2_c.add_(c12 - c23)
        self.q3_c.add_(c23 - c3r)
        self.n_ref_c.add_(c3r - cr0)

        g_trp_c = cfg.g_qb_ns * self.q3_c / ((1.0 + (self.c_ca_c / cfg.k_ca_half) ** 1.5) * (1.0 + self.a_inac_c / 1.6))
        ca_in_c = cfg.gamma_ca * g_trp_c * torch.clamp(cfg.e_trp_mv - self.v_r_c, min=0.0)
        self.c_ca_c.mul_(math.exp(-dt / cfg.tau_ca_ms)).add_(ca_in_c * dt)
        g_k_c = 3.2 * _sig(self.v_r_c, -35.0, 8.0)

        # Intra-column HisCl1 mutual inhibition (R7p<->R8p, R7y<->R8y, R7d<->R8d; Schnaitmann 2018)
        # + Multi-columnar Dm9 tonic excitatory feedback (Heath et al. 2020)
        r_c6_prev = _sig(self.v_r_c, -45.0, 6.0)
        r_r7_m = torch.where(self.is_yellow_col, r_c6_prev[:, :, 1], r_c6_prev[:, :, 0])
        r_r8_m = torch.where(self.is_yellow_col, r_c6_prev[:, :, 3], r_c6_prev[:, :, 2])
        r_r78_broad = (0.5 * (r_r7_m + r_r8_m)) @ self.W_dm9.t()
        self.v_dm9.copy_(_exp_euler_v(self.v_dm9, 1.0, -38.0, 0.0, 3.4 * r_r78_broad, 12.0, dt, 0.0, -72.0))
        r_dm9 = _sig(self.v_dm9, -48.0, 4.5).unsqueeze(-1)  # Tonic excitatory feedback when surround is dark!

        g_his_opp = 1.6 * torch.stack(
            [
                r_c6_prev[:, :, 2],  # R8p -| R7p
                r_c6_prev[:, :, 3],  # R8y -| R7y
                r_c6_prev[:, :, 0],  # R7p -| R8p
                r_c6_prev[:, :, 1],  # R7y -| R8y
                r_c6_prev[:, :, 5],  # R8d -| R7d
                r_c6_prev[:, :, 4],  # R7d -| R8d
            ],
            dim=-1,
        )
        g_exc_c = g_trp_c + 0.55 * r_dm9
        g_tot_c = cfg.g_leak_photo_ns + g_exc_c + g_k_c + g_his_opp
        v_inf_c = (
            cfg.g_leak_photo_ns * cfg.e_leak_photo_mv
            + g_trp_c * cfg.e_trp_mv
            + g_k_c * cfg.e_k_photo_mv
            + g_his_opp * (-72.0)
        ) / g_tot_c
        self.v_r_c.copy_(v_inf_c + (self.v_r_c - v_inf_c) * torch.exp(-(g_tot_c / cfg.cm_photo_pf) * dt))

        self.last_g_trp_c6.copy_(g_trp_c)
        self.last_g_k_c6.copy_(g_k_c)
        self.last_g_trp_r7.copy_(torch.where(self.is_yellow_col, g_trp_c[:, :, 1], g_trp_c[:, :, 0]))
        self.last_g_trp_r8.copy_(torch.where(self.is_yellow_col, g_trp_c[:, :, 3], g_trp_c[:, :, 2]))

        # Non-adapting posterior-ventral Rh6 irradiance for HBeyelet circadian entrainment (tau = 180 ms)
        pv_mask = ((_HEX_X_REL < -0.15) & (_HEX_Y_REL < 0.15))
        if bool(np.any(pv_mask)):
            pv_t = torch.as_tensor(pv_mask, dtype=torch.bool, device=self.device)
            rh6_pv = chroma6[:, pv_t, 3].mean(dim=1)
        else:
            rh6_pv = chroma6[:, :, 3].mean(dim=1)
        self.hb_irrad_lp.add_((rh6_pv - self.hb_irrad_lp) * (1.0 - math.exp(-dt / 180.0)))

        return r_hist_cart

    @torch.no_grad()
    def _step_optic_lobe_1ms(self, r_hist: torch.Tensor, oa_gain: float = 1.0) -> torch.Tensor:
        """Fast 1 ms ON/OFF COBA optic lobe with Groschner 2022 T4 shunting-GluCla multiplication & OA speed scaling."""
        dt = self.cfg.dt_ms
        e_exc = self.cfg.e_exc_mv
        e_cl = self.cfg.e_cl_mv
        idx = COL_IDX
        # Octopamine locomotor state speeds delayed medulla arms Mi4/Mi9/Tm9 (Chiappe 2010; Strother 2018)
        cm_delay_scale = 1.0 / max(0.75, min(2.2, float(oa_gain)))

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

        v_dm4_new = _exp_euler_v(self.v_dm4, 1.0, -66.0, 2.4 * r_l5 + 1.4 * r_mi1, 0.0, 12.0, dt, e_exc, e_cl)
        v_pm08_on_new = _exp_euler_v(self.v_pm08_on, 1.0, -36.0, 0.0, 4.2 * r_l1, 7.5, dt, e_exc, e_cl)
        v_pm08_off_new = _exp_euler_v(self.v_pm08_off, 1.0, -68.0, 3.2 * r_l2, 0.95, 7.5, dt, e_exc, e_cl)

        v_mi1_new = _exp_euler_v(v_mi1, 1.0, -35.0, 1.8 * r_l5, 4.4 * r_l1 + 1.2 * r_c2 + 3.2 * r_pm08_on_wf, 10.0, dt, e_exc, e_cl)
        v_tm3_new = _exp_euler_v(v_tm3, 1.0, -35.0, 1.5 * r_l5, 4.2 * r_l1 + 1.0 * r_c2 + 3.0 * r_pm08_on_wf, 8.0, dt, e_exc, e_cl)
        v_mi4_new = _exp_euler_v(v_mi4, 1.0, -50.0, 2.6 * r_l5 + 1.2 * r_mi1, 2.6 * r_mi9 + 2.8 * r_dm4_wf, 42.0 * cm_delay_scale, dt, e_exc, e_cl)
        v_mi9_new = _exp_euler_v(v_mi9, 1.0, -66.0, 3.2 * r_l3, 3.4 * r_mi4 + 0.9 * r_c3, 48.0 * cm_delay_scale, dt, e_exc, e_cl)

        g_exc_off = 3.2 * r_l2
        g_inh_off = 1.9 + 1.4 * r_c3 + 3.2 * r_pm08_off_wf
        v_tm1_new = _exp_euler_v(v_tm1, 1.0, -68.0, g_exc_off, g_inh_off, 15.0, dt, e_exc, e_cl)
        v_tm2_new = _exp_euler_v(v_tm2, 1.0, -68.0, 1.05 * g_exc_off, 0.98 * g_inh_off, 10.0, dt, e_exc, e_cl)
        v_tm4_new = _exp_euler_v(v_tm4, 1.0, -68.0, g_exc_off, g_inh_off, 13.0, dt, e_exc, e_cl)
        v_tm9_new = _exp_euler_v(v_tm9, 1.0, -66.0, 3.0 * r_l3, 2.8 * r_mi4 + 1.2 * r_ct1_off, 48.0 * cm_delay_scale, dt, e_exc, e_cl)
        v_ct1_m10_new = _exp_euler_v(v_ct1_m10, 1.0, -66.0, 2.8 * r_mi1 + 2.0 * r_tm3, 0.0, 44.0 * cm_delay_scale, dt, e_exc, e_cl)
        v_ct1_lo1_new = _exp_euler_v(self.v_ct1_lo1, 1.0, -66.0, 3.2 * r_tm1 + 2.6 * r_tm2 + 0.35 * r_tm9, 0.45, 46.0 * cm_delay_scale, dt, e_exc, e_cl)
        v_t2_new = _exp_euler_v(self.v_t2, 1.0, -66.0, 1.8 * r_tm2 + 1.6 * r_l5 + 1.2 * r_tm3 + 1.2 * r_mi1, 1.6 * r_pm08_on_wf + 1.6 * r_pm08_off_wf, 12.0, dt, e_exc, e_cl)

        # Groschner et al. (Nature 2022) T4 3-Zone & Gruntman/Shinomiya (2019) T5 Tm9-coincidence multiplication:
        #   - Distal Mi9 GluCla shunts at E_GluCl == E_L (-68.0 mV, pure divisive R_in control!)
        #   - Proximal Mi4 + C3 + delayed ~45 ms CT1 Rdl hyperpolarizes at E_Rdl (-75.0 mV, null-direction veto!)
        g_central_t4 = (2.7 * r_mi1 + 2.0 * r_tm3).unsqueeze(1)
        g_central_t5 = (1.35 * r_tm1 + 1.35 * r_tm2 + 1.2 * r_tm4).unsqueeze(1)
        mi9_trail = (r_mi9[:, self.trail_idx] * self.trail_wt.unsqueeze(0)).sum(dim=-1)
        tm9_trail = (r_tm9[:, self.trail_idx] * self.trail_wt.unsqueeze(0)).sum(dim=-1)
        mi4_lead = (r_mi4[:, self.lead_idx] * self.lead_wt.unsqueeze(0)).sum(dim=-1)
        c3_lead = (r_c3[:, self.lead_idx] * self.lead_wt.unsqueeze(0)).sum(dim=-1)
        ct1_on_lead = (r_ct1_on[:, self.lead_idx] * self.lead_wt.unsqueeze(0)).sum(dim=-1)
        ct1_off_lead = (r_ct1_off[:, self.lead_idx] * self.lead_wt.unsqueeze(0)).sum(dim=-1)
        vmask = self.valid_dir_mask.unsqueeze(0)

        t4_sl = slice(idx["T4a"], idx["T4d"] + 1)
        t5_sl = slice(idx["T5a"], idx["T5d"] + 1)
        v_t4_new = _exp_euler_v(
            self.v_col[:, t4_sl], 1.0, -68.0,
            g_central_t4 * vmask,
            8.0 * mi4_lead + 7.5 * ct1_on_lead + 3.5 * c3_lead,
            9.0, dt, e_exc, e_cl,
            g_shunt=8.5 * mi9_trail, e_shunt=-68.0,
        )
        v_t5_new = _exp_euler_v(
            self.v_col[:, t5_sl], 1.0, -70.0,
            (g_central_t5 * (1.15 + 2.65 * tm9_trail) + 0.45 * tm9_trail) * vmask,
            14.5 * ct1_off_lead,
            9.0, dt, e_exc, e_cl,
            g_shunt=(1.6 + 1.2 * r_pm08_off_wf).unsqueeze(1), e_shunt=-70.0,
        )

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
        ], dim=-1)

    def _ensure_engine_bindings(self, engine: Any) -> None:
        eid = id(engine)
        if self._engine_cache_id == eid:
            return
        self._engine_cache_id = eid
        self._r18_cache = None
        self._vpn_cache = None
        self._build_lptc_efference_binding(engine)

        preset = str(getattr(engine, "preset", "fast_75k"))
        if preset == "full_malecns" and hasattr(engine, "get_retinotopy"):
            ret = engine.get_retinotopy(group="R1-R8")
            indices = np.asarray(ret.get("indices", []), dtype=np.int64)
            if len(indices) > 0:
                self._build_r18_binding(ret, indices, engine=engine)
                self._routing_mode = "r18"
                return

        if hasattr(engine, "get_retinotopy"):
            ret = engine.get_retinotopy(group="VPN")
            indices = np.asarray(ret.get("indices", []), dtype=np.int64)
            if len(indices) > 0:
                self._build_vpn_binding(ret, indices, engine=engine)
                self._routing_mode = "vpn"
                return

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
            self._build_vpn_binding(fake_ret, vpn_idx, engine=engine)
        self._routing_mode = "vpn"

    def _build_lptc_efference_binding(self, engine: Any) -> None:
        """Bind 3D body-rotation sensitivity unit vectors p_i for Kim, Fenk, Lyu & Maimon (Cell 2017) LPTC efference copy."""
        lptc_idx = np.asarray(engine.resolve_indices("LPTC"), dtype=np.int64)
        if len(lptc_idx) == 0:
            parts = [np.asarray(engine.resolve_indices(q), dtype=np.int64) for q in ("HS", "VS", "H1", "H2")]
            lptc_idx = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
        if len(lptc_idx) == 0:
            self._lptc_ec_idx = torch.zeros(0, dtype=torch.long, device=self.device)
            self._lptc_ec_pvec = torch.zeros((0, 3), dtype=torch.float32, device=self.device)
            return
        cts = getattr(engine, "cell_types", [""] * (int(lptc_idx.max()) + 1))
        sds = getattr(engine, "sides", ["L"] * (int(lptc_idx.max()) + 1))
        pvecs = np.zeros((len(lptc_idx), 3), dtype=np.float32)
        for k, g in enumerate(lptc_idx.tolist()):
            ct = str(cts[int(g)]).upper()
            is_r = str(sds[int(g)]).upper().startswith("R")
            s_sign = 1.0 if is_r else -1.0
            if any(tag in ct for tag in ("HS", "H1", "H2", "CH")):
                # HS (F->B preferred): Right HS excited by CCW left yaw (+Omega_z); H2 (B->F) inverted!
                b2f = -1.0 if "H2" in ct else 1.0
                pvecs[k, 2] = s_sign * b2f
            elif "VS" in ct:
                # Krapp & Hengstenberg (Nature 1996): VS1..VS10 span anterior pitch to lateral roll [-75, +105] deg
                digits = "".join(ch for ch in ct if ch.isdigit())
                vs_num = min(10, max(1, int(digits))) if digits else 5
                theta_vs = math.radians(-75.0 + 20.0 * (vs_num - 1))
                pvecs[k, 0] = s_sign * math.cos(theta_vs)  # Roll (+X)
                pvecs[k, 1] = math.sin(theta_vs)           # Pitch (+Y)
            else:
                pvecs[k, 2] = s_sign * 0.85
                pvecs[k, 0] = s_sign * 0.52
        self._lptc_ec_idx = torch.as_tensor(lptc_idx, dtype=torch.long, device=self.device)
        self._lptc_ec_pvec = torch.as_tensor(pvecs, dtype=torch.float32, device=self.device)

    def _inject_lptc_saccade_efference_copy(
        self,
        engine: Any,
        saccade_omega_ec_rad_s: Sequence[float] | None,
    ) -> float:
        if saccade_omega_ec_rad_s is None or self._lptc_ec_idx.numel() == 0:
            return 0.0
        om = np.asarray(saccade_omega_ec_rad_s, dtype=np.float32).reshape(-1)
        if om.size < 3 or float(np.linalg.norm(om[:3])) <= 1e-4:
            return 0.0
        om_t = torch.as_tensor(om[:3], dtype=torch.float32, device=self.device)
        # Signed predictive cancellation: hyperpolarize LPTCs whose preferred self-motion optic flow matches
        # intended voluntary saccade (+c_ec), and depolarize antipodal LPTCs (-c_ec) while sparing orthogonal axes!
        c_ec = torch.mv(self._lptc_ec_pvec, om_t)
        g_inh_ec = torch.clamp(0.34 * F.relu(c_ec), 0.0, 12.0)
        g_exc_ec = torch.clamp(0.26 * F.relu(-c_ec), 0.0, 10.0)
        engine.add_external_conductance(self._lptc_ec_idx, g_exc_nS=g_exc_ec, g_inh_nS=g_inh_ec)
        return float(g_inh_ec.max().item())

    def _build_r18_binding(self, ret: dict[str, Any], indices: np.ndarray, engine: Any = None) -> None:
        """Bind native MaleCNS R1-R6, R7p/y, R8p/y, R7d/R8d, HBeyelet, AND hybrid peripheral orphan L1/L2/L3!"""
        side_id, x_norm, y_norm = _map_retinotopy_to_hex_xy(
            ret.get("hex1", np.zeros(len(indices))),
            ret.get("hex2", np.zeros(len(indices))),
            ret.get("side", ["left"] * len(indices)),
        )
        d2 = (x_norm[:, None] - _HEX_X_REL[None, :]) ** 2 + (y_norm[:, None] - _HEX_Y_REL[None, :]) ** 2
        col_idx = np.argmin(d2, axis=1).astype(np.int64)
        flat_col = side_id * N_HEX_COLS + col_idx  # in [0, 1442)

        subtypes = [str(s) for s in ret.get("subtype", ["R1-R6"] * len(indices))]
        is_y_flat = self.is_yellow_col.detach().cpu().numpy().reshape(-1)
        # Receptor type codes:
        # 0: R1-R6, 1: R7p (Rh3), 2: R7y (Rh4), 3: R8p (Rh5), 4: R8y (Rh6), 5: R7d (DRA), 6: R8d (DRA), 7: HBeyelet
        ch_code = np.zeros(len(indices), dtype=np.int64)
        for i, st in enumerate(subtypes):
            s_up = st.upper()
            fc = int(flat_col[i])
            if "HBEYELET" in s_up:
                ch_code[i] = 7
            elif s_up == "R7D":
                ch_code[i] = 5
            elif s_up == "R8D":
                ch_code[i] = 6
            elif s_up == "R7P":
                ch_code[i] = 1
            elif s_up == "R7Y":
                ch_code[i] = 2
            elif s_up.startswith("R7"):
                ch_code[i] = 2 if is_y_flat[fc] else 1
            elif s_up == "R8P":
                ch_code[i] = 3
            elif s_up == "R8Y":
                ch_code[i] = 4
            elif s_up.startswith("R8"):
                ch_code[i] = 4 if is_y_flat[fc] else 3
            else:
                ch_code[i] = 0

        # Identify peripheral lamina L1, L2, L3, Lai, Am cartridges lacking traced R1-R6 inputs in MaleCNS FIB-SEM!
        orphan_lam_idx = np.zeros(0, dtype=np.int64)
        orphan_lam_fcol = np.zeros(0, dtype=np.int64)
        orphan_is_l23 = np.zeros(0, dtype=bool)
        if engine is not None and hasattr(engine, "tables_np"):
            t = engine.tables_np
            n = int(engine.num_neurons)
            tp = t["cell_types"].astype(str)
            lam_cand = np.where(np.isin(tp, ["L1", "L2", "L3", "Lai", "Am"]))[0]
            if len(lam_cand) > 0:
                r16_set = set(int(x) for x in t.get("idx_R1_R6", np.zeros(0, dtype=np.int64)))
                indptr = t["w_tri_indptr"]
                cols = t["w_tri_indices"]
                vals = t["w_tri_data"]
                orphans: list[int] = []
                for li in lam_cand:
                    row_ort = n + int(li)
                    r16_w = 0.0
                    for pos in range(int(indptr[row_ort]), int(indptr[row_ort + 1])):
                        if (int(cols[pos]) % n) in r16_set:
                            r16_w += float(vals[pos])
                    if r16_w < 0.08:
                        orphans.append(int(li))
                if orphans:
                    orphan_lam_idx = np.asarray(orphans, dtype=np.int64)
                    o_sid, o_x, o_y = _map_retinotopy_to_hex_xy(
                        t["hex1"][orphan_lam_idx],
                        t["hex2"][orphan_lam_idx],
                        t["sides"][orphan_lam_idx],
                    )
                    o_d2 = (o_x[:, None] - _HEX_X_REL[None, :]) ** 2 + (o_y[:, None] - _HEX_Y_REL[None, :]) ** 2
                    orphan_lam_fcol = o_sid * N_HEX_COLS + np.argmin(o_d2, axis=1).astype(np.int64)
                    orphan_is_l23 = np.isin(tp[orphan_lam_idx], ["L2", "L3"])

        self._r18_cache = {
            "indices": torch.as_tensor(indices, dtype=torch.long, device=self.device),
            "flat_col": torch.as_tensor(flat_col, dtype=torch.long, device=self.device),
            "side_id": torch.as_tensor(side_id, dtype=torch.long, device=self.device),
            "ch_code": torch.as_tensor(ch_code, dtype=torch.long, device=self.device),
            "orphan_lam_idx": torch.as_tensor(orphan_lam_idx, dtype=torch.long, device=self.device),
            "orphan_lam_fcol": torch.as_tensor(orphan_lam_fcol, dtype=torch.long, device=self.device),
            "orphan_is_l23": torch.as_tensor(orphan_is_l23, dtype=torch.bool, device=self.device),
        }

    def _build_vpn_binding(self, ret: dict[str, Any], indices: np.ndarray, engine: Any = None) -> None:
        n_vpn = len(indices)
        side_id, x_norm, y_norm = _map_retinotopy_to_hex_xy(
            ret.get("hex1", np.zeros(n_vpn)),
            ret.get("hex2", np.zeros(n_vpn)),
            ret.get("side", ["left"] * n_vpn),
        )
        subtypes = [str(s) for s in ret.get("subtype", ["VPN"] * n_vpn)]

        P = np.zeros((n_vpn, 2 * N_HEX_COLS), dtype=np.float32)
        P_l1_norm = np.zeros((n_vpn, 2 * N_HEX_COLS), dtype=np.float32)
        W_pos = np.zeros((n_vpn, N_OPTIC_CHANNELS), dtype=np.float32)
        W_neg = np.zeros((n_vpn, N_OPTIC_CHANNELS), dtype=np.float32)
        # Opponent color & polarization weights: [UV_vs_Green (R7-R8), Green_vs_UV (R8-R7), DRA_cos2, DRA_sin2]
        color_pol_w = np.zeros((n_vpn, 4), dtype=np.float32)

        is_small_obj = np.zeros(n_vpn, dtype=bool)
        is_lptc = np.zeros(n_vpn, dtype=bool)
        is_lplc2 = np.zeros(n_vpn, dtype=bool)
        is_lc4 = np.zeros(n_vpn, dtype=bool)

        for i in range(n_vpn):
            st = subtypes[i].upper()
            if any(k in st for k in ("HS", "VS", "LPTC", "H1", "H2", "CH")):
                sigma = 0.55
                is_lptc[i] = True
            elif "LPLC2" in st:
                sigma = 0.36
                is_lplc2[i] = True
            elif "LC4" in st and "LPLC" not in st:
                sigma = 0.34
                is_lc4[i] = True
            elif "LPLC" in st:
                sigma = 0.38
            elif any(k in st for k in ("LC10", "LC11", "LC18")):
                sigma = 0.14
                is_small_obj[i] = True
            elif any(k in st for k in ("METU", "TUBU")):
                sigma = 0.22
            else:
                sigma = 0.25

            d2 = (_HEX_X_REL - x_norm[i]) ** 2 + (_HEX_Y_REL - y_norm[i]) ** 2
            w_spatial = np.exp(-0.5 * d2 / (sigma * sigma)).astype(np.float32)
            w_spatial /= max(float(w_spatial.sum()), 1e-8)
            s_off = int(side_id[i]) * N_HEX_COLS
            P[i, s_off : s_off + N_HEX_COLS] = w_spatial
            P_l1_norm[i, s_off : s_off + N_HEX_COLS] = w_spatial

            if is_lplc2[i] or is_lc4[i]:
                # Driven by dedicated 4-arm quadrant radial motion opponency (LPLC2) or d(theta)/dt OFF-velocity (LC4)!
                W_pos[i, :] = 0.0
                W_neg[i, :] = 0.0
            elif "LPLC" in st:
                W_pos[i, [0, 1, 2, 3, 5]] = [0.22, 0.20, 0.30, 0.32, 0.38]
                W_pos[i, [6, 7, 8, 9, 10, 11, 12, 13]] = 0.18
            elif is_small_obj[i]:
                # Driven by dedicated nonlinear L3-pooled small-object channel + Li wide-field surround veto!
                W_pos[i, :] = 0.0
                W_neg[i, :] = 0.0
            elif any(k in st for k in ("HS", "H1", "LPC1", "LLPC1", "T4A", "T5A")):
                W_pos[i, [6, 10]] = [0.95, 0.95]
                W_neg[i, [7, 11]] = [0.80, 0.80]
            elif any(k in st for k in ("H2", "LLPC2", "T4B", "T5B")):
                W_pos[i, [7, 11]] = [0.95, 0.95]
                W_neg[i, [6, 10]] = [0.80, 0.80]
            elif any(k in st for k in ("VS", "LLPC3", "T4D", "T5D")):
                W_pos[i, [9, 13]] = [0.95, 0.95]
                W_neg[i, [8, 12]] = [0.80, 0.80]
            elif any(k in st for k in ("T4C", "T5C")):
                W_pos[i, [8, 12]] = [0.95, 0.95]
                W_neg[i, [9, 13]] = [0.80, 0.80]
            elif "LPTC" in st or "T4" in st or "T5" in st:
                W_pos[i, [6, 9, 10, 13]] = 0.50
                W_neg[i, [7, 8, 11, 12]] = 0.42
            elif any(k in st for k in ("METU", "TUBU")):
                W_pos[i, [0, 1, 4]] = [0.22, 0.20, 0.25]
                # True celestial UV - Green color opponency + polarotopic DRA azimuth tuning!
                color_pol_w[i, 0] = 0.75   # UV - Green (sky)
                color_pol_w[i, 1] = -0.35  # inhibited by green ground
                psi_pref = math.atan2(float(y_norm[i]), float(x_norm[i])) + 0.5 * math.pi
                color_pol_w[i, 2] = 0.85 * math.cos(2.0 * psi_pref)
                color_pol_w[i, 3] = 0.85 * math.sin(2.0 * psi_pref)
            else:
                W_pos[i, [0, 1, 2, 3, 5]] = [0.28, 0.25, 0.28, 0.28, 0.22]
                W_pos[i, [6, 7, 8, 9, 10, 11, 12, 13]] = 0.08

        # Overlay MaleCNS EM receptive fields ONLY on non-small-object VPNs, preserving LPi opponency on LPTCs!
        bids = ret.get("body_ids")
        if bids is None and engine is not None and hasattr(engine, "body_ids"):
            bids = engine.body_ids[indices]
        if bids is not None:
            em_map = _load_or_build_malecns_em_vpn_14ch()
            if em_map is not None:
                bid_to_row = em_map["bid_to_row"]
                has_em = em_map["has_em"]
                P_em = em_map["P_col"]
                P_l1_em = em_map["P_l1"]
                Wp_em = em_map["W_opt_pos"]
                Wn_em = em_map["W_opt_neg"]
                for i, b in enumerate(np.asarray(bids, dtype=np.int64).tolist()):
                    r_em = bid_to_row.get(int(b), -1)
                    if r_em >= 0 and has_em[r_em]:
                        P_l1_norm[i] = P_l1_em[r_em].toarray().ravel()
                        if not is_small_obj[i]:
                            P[i] = P_em[r_em].toarray().ravel()
                            if is_lplc2[i] or is_lc4[i]:
                                W_pos[i, :] = 0.0
                                W_neg[i, :] = 0.0
                            elif not is_lptc[i]:
                                W_pos[i] = Wp_em[r_em]
                                W_neg[i] = Wn_em[r_em]
                            else:
                                # Keep LPi null-direction opponency (>= 75% of preferred) on HS/VS!
                                W_pos[i] = np.maximum(W_pos[i], Wp_em[r_em])
                                W_neg[i] = np.maximum(W_neg[i], Wn_em[r_em])

        # Klapoetke et al. (Nature 2017) & Ache et al. (Curr. Biol. 2019):
        # Precompute 4 outward-offset radial cross-arm spatial kernels + outer-size surround for LPLC2,
        # and narrow center vs wide lobula Li surround for lobula-only LC4 angular-velocity cells!
        lplc2_rows = np.flatnonzero(is_lplc2).astype(np.int64)
        n_lplc2 = len(lplc2_rows)
        P_arms_lplc2 = np.zeros((4, n_lplc2, 2 * N_HEX_COLS), dtype=np.float32)
        P_outer_lplc2 = np.zeros((n_lplc2, 2 * N_HEX_COLS), dtype=np.float32)
        delta_arm = 0.22
        sigma_arm = 0.20
        arm_offsets = ((-delta_arm, 0.0), (+delta_arm, 0.0), (0.0, +delta_arm), (0.0, -delta_arm))
        for k_lp, r_i in enumerate(lplc2_rows.tolist()):
            s_off = int(side_id[r_i]) * N_HEX_COLS
            # Estimate true RF center from EM P_l1_norm when available
            w_em_col = P_l1_norm[r_i, s_off : s_off + N_HEX_COLS]
            if float(w_em_col.sum()) > 1e-5:
                cx_i = float((w_em_col * _HEX_X_REL).sum() / w_em_col.sum())
                cy_i = float((w_em_col * _HEX_Y_REL).sum() / w_em_col.sum())
            else:
                cx_i, cy_i = float(x_norm[r_i]), float(y_norm[r_i])
            cx_i = float(np.clip(cx_i, -0.68, 0.68))
            cy_i = float(np.clip(cy_i, -0.68, 0.68))
            half_masks = (
                _HEX_X_REL < cx_i,
                _HEX_X_REL > cx_i,
                _HEX_Y_REL > cy_i,
                _HEX_Y_REL < cy_i,
            )
            for a_k, ((ox, oy), hmask) in enumerate(zip(arm_offsets, half_masks)):
                da2 = (_HEX_X_REL - (cx_i + ox)) ** 2 + (_HEX_Y_REL - (cy_i + oy)) ** 2
                wa = np.exp(-0.5 * da2 / (sigma_arm * sigma_arm)).astype(np.float32) * hmask.astype(np.float32)
                s_wa = float(wa.sum())
                if s_wa > 1e-8:
                    P_arms_lplc2[a_k, k_lp, s_off : s_off + N_HEX_COLS] = wa / s_wa
            d_rad = np.sqrt((_HEX_X_REL - cx_i) ** 2 + (_HEX_Y_REL - cy_i) ** 2)
            wo = (np.exp(-0.5 * (d_rad / 0.72) ** 2) * (d_rad > 0.42)).astype(np.float32)
            s_wo = float(wo.sum())
            if s_wo > 1e-8:
                P_outer_lplc2[k_lp, s_off : s_off + N_HEX_COLS] = wo / s_wo

        lc4_rows = np.flatnonzero(is_lc4).astype(np.int64)
        n_lc4 = len(lc4_rows)
        P_lc4 = np.zeros((n_lc4, 2 * N_HEX_COLS), dtype=np.float32)
        P_lc4_wide = np.zeros((n_lc4, 2 * N_HEX_COLS), dtype=np.float32)
        for k_lc, r_i in enumerate(lc4_rows.tolist()):
            s_off = int(side_id[r_i]) * N_HEX_COLS
            P_lc4[k_lc] = P_l1_norm[r_i]
            w_em_col = P_l1_norm[r_i, s_off : s_off + N_HEX_COLS]
            cx_i = float((w_em_col * _HEX_X_REL).sum() / max(float(w_em_col.sum()), 1e-6))
            cy_i = float((w_em_col * _HEX_Y_REL).sum() / max(float(w_em_col.sum()), 1e-6))
            dw2 = (_HEX_X_REL - cx_i) ** 2 + (_HEX_Y_REL - cy_i) ** 2
            ww = np.exp(-0.5 * dw2 / (0.72 * 0.72)).astype(np.float32)
            P_lc4_wide[k_lc, s_off : s_off + N_HEX_COLS] = ww / max(float(ww.sum()), 1e-8)

        # Circadian s-LNv (+) & l-LNv (-) photic bindings for fast_75k / lite_6k (where HBeyelet is pruned)
        slnv_idx = np.asarray(engine.resolve_indices("s-LNv"), dtype=np.int64) if engine is not None else np.zeros(0, dtype=np.int64)
        llnv_idx = np.asarray(engine.resolve_indices("l-LNv"), dtype=np.int64) if engine is not None else np.zeros(0, dtype=np.int64)

        # Peak-normalized dendritic subunit matrix `P_sub` (peak column = 1.0) so 1-2 ommatidium hot-spots aren't diluted!
        p_row_max = np.maximum(P_l1_norm.max(axis=1, keepdims=True), 1e-6)
        P_sub = (P_l1_norm / p_row_max).astype(np.float32)

        self._vpn_cache = {
            "indices": torch.as_tensor(indices, dtype=torch.long, device=self.device),
            "P": torch.as_tensor(P, dtype=torch.float32, device=self.device),
            "P_l1": torch.as_tensor(P_l1_norm, dtype=torch.float32, device=self.device),
            "P_sub": torch.as_tensor(P_sub, dtype=torch.float32, device=self.device),
            "W_pos": torch.as_tensor(W_pos, dtype=torch.float32, device=self.device),
            "W_neg": torch.as_tensor(W_neg, dtype=torch.float32, device=self.device),
            "color_pol_w": torch.as_tensor(color_pol_w, dtype=torch.float32, device=self.device),
            "is_small_obj": torch.as_tensor(is_small_obj, dtype=torch.bool, device=self.device),
            "is_lptc": torch.as_tensor(is_lptc, dtype=torch.bool, device=self.device),
            "is_lplc2": torch.as_tensor(is_lplc2, dtype=torch.bool, device=self.device),
            "is_lc4": torch.as_tensor(is_lc4, dtype=torch.bool, device=self.device),
            "lplc2_rows": torch.as_tensor(lplc2_rows, dtype=torch.long, device=self.device),
            "P_arms_lplc2": torch.as_tensor(P_arms_lplc2, dtype=torch.float32, device=self.device),
            "P_outer_lplc2": torch.as_tensor(P_outer_lplc2, dtype=torch.float32, device=self.device),
            "lc4_rows": torch.as_tensor(lc4_rows, dtype=torch.long, device=self.device),
            "P_lc4": torch.as_tensor(P_lc4, dtype=torch.float32, device=self.device),
            "P_lc4_wide": torch.as_tensor(P_lc4_wide, dtype=torch.float32, device=self.device),
            "slnv_idx": torch.as_tensor(slnv_idx, dtype=torch.long, device=self.device),
            "llnv_idx": torch.as_tensor(llnv_idx, dtype=torch.long, device=self.device),
        }

    @torch.no_grad()
    def step_1ms(
        self,
        engine: Any,
        vision: np.ndarray | torch.Tensor | None = None,
        *,
        sky_pol_angle_rad: float | np.ndarray | None = None,
        sky_pol_degree: float = 0.0,
        saccade_omega_ec_rad_s: Sequence[float] | None = None,
        sensory_gate: float = 1.0,
    ) -> dict[str, Any]:
        """Advance compound eye by `1 ms` and inject physiological conductances into `engine`."""
        self._ensure_engine_bindings(engine)
        oa_gain = float(engine.oa_optic_gain.item()) if hasattr(engine, "oa_optic_gain") else 1.0
        sg = max(0.15, min(1.0, float(sensory_gate)))
        ec_max_gi = self._inject_lptc_saccade_efference_copy(engine, saccade_omega_ec_rad_s)

        lum6, chroma6 = self._parse_and_sample_vision(
            vision,
            sky_pol_angle_rad=sky_pol_angle_rad,
            sky_pol_degree=sky_pol_degree,
        )
        r_hist = self._step_photoreceptors_1ms(lum6, chroma6, stochastic=self.cfg.stochastic_photons)

        # --- Route A: Native `full_malecns` R1-R8 + HBeyelet + Hybrid Orphan Peripheral Lamina ---
        if self._routing_mode == "r18" and self._r18_cache is not None:
            cache = self._r18_cache
            fcol = cache["flat_col"]
            ch = cache["ch_code"]
            sc = self.cfg.r18_g_scale

            g_trp_16 = torch.clamp(self.last_g_trp_r16 - self.g_trp_dark_eq, min=0.0).reshape(-1)
            g_k_16 = self.last_g_k_r16.reshape(-1)
            g_trp_c6 = torch.clamp(self.last_g_trp_c6 - self.g_trp_dark_eq, min=0.0).reshape(2 * N_HEX_COLS, 6)
            g_k_c6 = self.last_g_k_c6.reshape(2 * N_HEX_COLS, 6)

            g_exc = torch.where(ch == 0, g_trp_16[fcol], torch.zeros_like(fcol, dtype=torch.float32))
            g_k_out = torch.where(ch == 0, g_k_16[fcol], torch.zeros_like(fcol, dtype=torch.float32))
            for code_i in range(1, 7):
                m_c = ch == code_i
                g_exc = torch.where(m_c, g_trp_c6[fcol, code_i - 1], g_exc)
                g_k_out = torch.where(m_c, g_k_c6[fcol, code_i - 1], g_k_out)

            g_exc = torch.clamp(g_exc * sc * sg, 0.0, 4.5)
            # HBeyelet sustained Rh6 circadian drive (unattenuated by photoreceptor Shaker/Shab)
            m_hb = ch == 7
            if bool(m_hb.any().item()):
                hb_g = 1.85 * self.hb_irrad_lp.index_select(0, cache["side_id"])
                g_exc = torch.where(m_hb, hb_g, g_exc)
            g_k_out = torch.clamp(g_k_out * (2.6 * sc), 0.0, 8.5)
            engine.add_external_conductance(cache["indices"], g_exc_nS=g_exc, g_k_nS=g_k_out)

            # Hybrid direct Ort Cl- histamine + adapted OFF rebound on peripheral orphan L1/L2/L3 cartridges!
            mean_gi = 0.0
            o_idx = cache["orphan_lam_idx"]
            if o_idx.numel() > 0:
                o_fcol = cache["orphan_lam_fcol"]
                rh_flat = r_hist.reshape(-1).index_select(0, o_fcol)
                rh_ad_flat = self.r_hist_adapt.reshape(-1).index_select(0, o_fcol)
                o_gi = torch.clamp(self.cfg.orphan_lamina_ort_ns * rh_flat, 0.0, 12.0)
                # OFF light decrement withdraws tonic histamine -> depolarizing rebound on L2 & L3!
                off_drop = torch.clamp(rh_ad_flat - rh_flat, min=0.0)
                o_ge = torch.where(
                    cache["orphan_is_l23"],
                    torch.clamp(self.cfg.orphan_lamina_off_ns * (3.5 * off_drop + 0.12), 0.0, 10.0),
                    torch.clamp(0.45 * off_drop, 0.0, 3.0),
                )
                engine.add_external_conductance(o_idx, g_exc_nS=o_ge, g_inh_nS=o_gi)
                mean_gi = float(o_gi.mean().item())

            return {
                "routing_mode": "full_malecns_r18_hybrid",
                "n_targets": int(cache["indices"].numel()),
                "n_orphan_lamina_rescued": int(o_idx.numel()),
                "mean_g_exc_nS": float(g_exc.mean().item()) if g_exc.numel() else 0.0,
                "max_g_exc_nS": float(g_exc.max().item()) if g_exc.numel() else 0.0,
                "mean_g_inh_nS": mean_gi,
                "mean_v_photo_mv": float(self.v_r.mean().item()),
                "mean_microsaccade_um": float(self.x_micro.mean().item()),
                "lptc_efference_copy_max_gi_nS": ec_max_gi,
            }

        # --- Route B: Fast Causal Optic Lobe + Small-Object L3/Li + Color/DRA -> VPN Projection ---
        r_out = self._step_optic_lobe_1ms(r_hist, oa_gain=oa_gain)
        if self._vpn_cache is None or self._vpn_cache["indices"].numel() == 0:
            return {
                "routing_mode": "vpn",
                "n_targets": 0,
                "mean_g_exc_nS": 0.0,
                "max_g_exc_nS": 0.0,
                "mean_g_inh_nS": 0.0,
                "mean_v_photo_mv": float(self.v_r.mean().item()),
                "mean_microsaccade_um": float(self.x_micro.mean().item()),
                "lptc_efference_copy_max_gi_nS": ec_max_gi,
            }

        cache = self._vpn_cache
        delta_r = r_out - self.r_out_eq.view(1, 1, -1)  # (2, 721, 14)
        db = self.cfg.vpn_deadband
        # Fix Dale's-law double-negative bug: ONLY suprathreshold positive feature activation drives synapses!
        dr_pos_col = F.relu(delta_r - db).reshape(2 * N_HEX_COLS, N_OPTIC_CHANNELS)
        dr_pool = cache["P"] @ dr_pos_col

        # 1. Size-tuned small-object subunit channel + wide-field Li lateral surround veto (LC10 / LC11!)
        r_on_off_sub = F.relu(delta_r[:, :, 0:4] - db).max(dim=-1).values
        r_t2_pos = F.relu(delta_r[:, :, 5] - db)
        r_mot_pos = 0.5 * (F.relu(delta_r[:, :, 6:10] - db).max(dim=-1).values + F.relu(delta_r[:, :, 10:14] - db).max(dim=-1).values)
        r_local_sub = r_t2_pos + 0.65 * r_on_off_sub + 0.85 * r_mot_pos  # (2, 721)
        r_li_surr = r_local_sub @ self.W_li.t()                          # Annular 20-70 deg Lobula Intrinsic (Li) surround
        r_small_col = F.relu(r_local_sub - 1.65 * r_li_surr).reshape(2 * N_HEX_COLS, 1)
        # Peak-normalized L4 dendritic hot-spot subunit pooling (Keles et al. 2020; Tanaka & Clark 2020)
        obj_l4_pool = torch.pow(torch.clamp(cache["P_sub"] @ (r_small_col ** 4), min=0.0) + 1e-16, 0.25).squeeze(1) - 1e-4
        obj_l3_pool = F.relu(obj_l4_pool)
        li_veto_pool = (cache["P_l1"] @ r_li_surr.reshape(2 * N_HEX_COLS, 1)).squeeze(1)

        # 2. True Opponent Color (`R7 - R8`, `R8 - R7`) & Polarotopic `DRA` (`R7d - R8d`) features for MeTu!
        r_c6 = _sig(self.v_r_c, -45.0, 6.0)
        r7_act = torch.where(self.is_yellow_col, r_c6[:, :, 1], r_c6[:, :, 0])
        r8_act = torch.where(self.is_yellow_col, r_c6[:, :, 3], r_c6[:, :, 2])
        uv_minus_green = F.relu(r7_act - r8_act)
        green_minus_uv = F.relu(r8_act - r7_act)
        dra_diff = (r_c6[:, :, 4] - r_c6[:, :, 5]) * self.is_dra_col
        dra_c2 = dra_diff * torch.cos(2.0 * self.dra_psi_rad)
        dra_s2 = dra_diff * torch.sin(2.0 * self.dra_psi_rad)
        cp_feats = torch.stack([uv_minus_green, green_minus_uv, dra_c2, dra_s2], dim=-1).reshape(2 * N_HEX_COLS, 4)
        cp_pool = cache["P_l1"] @ cp_feats
        g_cp_signed = (cache["color_pol_w"] * cp_pool).sum(dim=1)

        # 3. Assemble per-VPN excitatory & inhibitory conductances
        lptc_mult = torch.where(cache["is_lptc"], torch.full_like(obj_l3_pool, oa_gain), torch.ones_like(obj_l3_pool))
        vpn_ge = self.cfg.vpn_g_exc_gain_ns * lptc_mult * (
            (cache["W_pos"] * dr_pool).sum(dim=1) + F.relu(g_cp_signed)
        )
        vpn_gi = self.cfg.vpn_g_inh_gain_ns * (
            (cache["W_neg"] * dr_pool).sum(dim=1) + F.relu(-g_cp_signed)
        )

        # 4. Klapoetke et al. (Nature 2017) 4-Arm Quadrant-Offset LPLC2 Radial Motion Opponency + Gaussian Angular Size!
        #    Outward centrifugal motion (a=-x, b=+x, c=+y, d=-y) minus 1.15x inward centripetal LPi inhibition on each arm:
        #    Expanding looming drives all 4 arms -> strong AND burst; contracting/receding & 1-D gratings -> 0!
        if cache["lplc2_rows"].numel() > 0:
            m4_col = dr_pos_col[:, 6:10] + dr_pos_col[:, 10:14]  # (2*721, 4): [a, b, c, d]
            p_arms = cache["P_arms_lplc2"]                       # (4, n_lplc2, 2*721)
            opp_idx = (1, 0, 3, 2)
            arm_out_list = []
            arm_in_sum = torch.zeros_like(cache["lplc2_rows"], dtype=torch.float32)
            for a_k in range(4):
                out_m = torch.mv(p_arms[a_k], m4_col[:, a_k])
                in_m = torch.mv(p_arms[a_k], m4_col[:, opp_idx[a_k]])
                arm_out_list.append(F.relu(out_m - 1.15 * in_m))
                arm_in_sum = arm_in_sum + in_m
            prod4 = arm_out_list[0] * arm_out_list[1] * arm_out_list[2] * arm_out_list[3]
            coinc_rad = F.relu(torch.pow(prod4 + 1e-16, 0.25) - 1e-4)
            r_off_flat = (0.5 * dr_pos_col[:, 2] + 0.5 * dr_pos_col[:, 3] + 0.4 * dr_pos_col[:, 4])
            s_outer = torch.mv(cache["P_outer_lplc2"], r_off_flat)
            size_env = torch.exp(-(s_outer * s_outer) / (2.0 * 0.28 * 0.28))
            ge_lplc2 = torch.clamp(145.0 * coinc_rad * size_env, 0.0, 24.0)
            gi_lplc2 = 4.5 * (0.25 * arm_in_sum) + 6.5 * s_outer
            vpn_ge.index_copy_(0, cache["lplc2_rows"], ge_lplc2)
            vpn_gi.index_copy_(0, cache["lplc2_rows"], gi_lplc2)

        # 5. Ache et al. (Curr. Biol. 2019) Lobula-Only LC4 Differentiating Angular-Velocity d(theta)/dt Encoding!
        dr_pos_3d = dr_pos_col.view(2, N_HEX_COLS, N_OPTIC_CHANNELS)
        u_lo = 0.45 * dr_pos_3d[:, :, 3] + 0.35 * dr_pos_3d[:, :, 4] + 0.40 * dr_pos_3d[:, :, 5]
        du_lo_pos = F.relu(u_lo - self.u_lo_lp).reshape(2 * N_HEX_COLS)
        self.u_lo_lp.add_((u_lo - self.u_lo_lp) * (1.0 - math.exp(-self.cfg.dt_ms / 22.0)))
        self.u_lo_surr_lp.add_((u_lo - self.u_lo_surr_lp) * (1.0 - math.exp(-self.cfg.dt_ms / 65.0)))
        if cache["lc4_rows"].numel() > 0:
            ge_lc4 = 42.0 * torch.mv(cache["P_lc4"], du_lo_pos)
            gi_lc4 = 10.5 * torch.mv(cache["P_lc4_wide"], self.u_lo_surr_lp.reshape(2 * N_HEX_COLS))
            vpn_ge.index_copy_(0, cache["lc4_rows"], ge_lc4)
            vpn_gi.index_copy_(0, cache["lc4_rows"], gi_lc4)

        # Small-object LC10 / LC11 override: driven exclusively by L3 small-object pool & Li wide-field veto!
        vpn_ge = torch.where(cache["is_small_obj"], self.cfg.small_obj_gain_ns * obj_l3_pool, vpn_ge)
        vpn_gi = torch.where(cache["is_small_obj"], self.cfg.widefield_li_veto_ns * li_veto_pool, vpn_gi)

        vpn_ge = torch.clamp(vpn_ge * sg, 0.0, 25.0)
        vpn_gi = torch.clamp(vpn_gi, 0.0, 25.0)
        engine.add_external_conductance(cache["indices"], g_exc_nS=vpn_ge, g_inh_nS=vpn_gi)

        # Photic HBeyelet surrogate onto s-LNv (+) and l-LNv (-) circadian pacemakers
        hb_mean = float(self.hb_irrad_lp.mean().item())
        if hb_mean > 1e-3:
            if cache["slnv_idx"].numel() > 0:
                engine.add_external_conductance(cache["slnv_idx"], g_exc_nS=min(4.0, 2.4 * hb_mean))
            if cache["llnv_idx"].numel() > 0:
                engine.add_external_conductance(cache["llnv_idx"], g_inh_nS=min(4.0, 2.2 * hb_mean))

        return {
            "routing_mode": "optic_lobe_vpn_v2",
            "n_targets": int(cache["indices"].numel()),
            "mean_g_exc_nS": float(vpn_ge.mean().item()),
            "max_g_exc_nS": float(vpn_ge.max().item()),
            "mean_g_inh_nS": float(vpn_gi.mean().item()),
            "mean_v_photo_mv": float(self.v_r.mean().item()),
            "mean_microsaccade_um": float(self.x_micro.mean().item()),
            "oa_optic_gain": oa_gain,
            "lptc_efference_copy_max_gi_nS": ec_max_gi,
        }


# ---------------------------------------------------------------------------
# Dorsal Ocelli Port (3 Dorsal Ocelli [L, C, R] -> Rh2 Violet-Blue + OCG & DNp28)
# ---------------------------------------------------------------------------

@dataclass
class OcelliConfig:
    """Biophysical parameters for fast 3-ocellus `Rh2` (`420 nm`) dorsal skylight & roll phototransduction."""

    tau_1_ms: float = 2.0
    tau_2_ms: float = 10.0
    tau_ad_ms: float = 150.0
    i_amb: float = 0.08
    i_0: float = 0.12
    i_half: float = 0.35
    g_inh_tonic_max_ns: float = 5.5
    g_exc_off_rebound_ns: float = 4.5
    g_roll_gain_ns: float = 3.6


class DorsalOcelliPort:
    """3-ocellus (`[Left, Center, Right]`) `Rh2`-weighted dorsal skylight & roll port onto `OCG` & `DNp28`."""

    def __init__(self, cfg: OcelliConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else OcelliConfig()
        self._rf_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._engine_cache_id: int | None = None
        self._ocg_left = np.zeros(0, dtype=np.int64)
        self._ocg_right = np.zeros(0, dtype=np.int64)
        self._ocg_all = np.zeros(0, dtype=np.int64)
        self._dnp28_left = np.zeros(0, dtype=np.int64)
        self._dnp28_right = np.zeros(0, dtype=np.int64)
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
            w_l = np.exp(-0.5 * (((xx - 0.22) / 0.20) ** 2 + ((yy - 0.13) / 0.15) ** 2))
            w_c = np.exp(-0.5 * (((xx - 0.50) / 0.20) ** 2 + ((yy - 0.24) / 0.15) ** 2))
            w_r = np.exp(-0.5 * (((xx - 0.78) / 0.20) ** 2 + ((yy - 0.13) / 0.15) ** 2))
            w_l /= max(float(w_l.sum()), 1e-12)
            w_c /= max(float(w_c.sum()), 1e-12)
            w_r /= max(float(w_r.sum()), 1e-12)
            self._rf_cache[key] = (w_l, w_c, w_r)
        return self._rf_cache[key]

    def extract_dorsal_irradiance(
        self,
        ocelli: np.ndarray | Sequence[float] | None = None,
        vision: np.ndarray | torch.Tensor | None = None,
        body_pose: Any | None = None,
    ) -> np.ndarray:
        """Extract `(3,)` `[L, C, R]` `Rh2 + UV` (`360/420 nm`) dorsal sky irradiance in `[0, 1]`."""
        if ocelli is not None:
            arr = np.asarray(ocelli, dtype=np.float64).reshape(-1)
            if arr.size != 3:
                raise ValueError(f"Expected (3,) [L, C, R] ocelli irradiance, got shape {np.asarray(ocelli).shape}")
            return np.clip(arr, 0.0, 1.0)

        if vision is not None:
            im = vision.detach().cpu().numpy() if isinstance(vision, torch.Tensor) else np.asarray(vision)
            im = (im.astype(np.float64) / 255.0) if np.issubdtype(im.dtype, np.integer) else im.astype(np.float64)
            im = np.clip(im, 0.0, 1.0)

            if im.ndim == 2 and im.shape == (2, N_HEX_COLS):
                dorsal = _HEX_Y_REL > 0.45
                ant_med = (_HEX_Y_REL > 0.25) & (_HEX_X_REL > 0.35)
                i_l = float(im[0, dorsal].mean())
                i_r = float(im[1, dorsal].mean())
                i_c = 0.5 * (float(im[0, ant_med].mean()) + float(im[1, ant_med].mean()))
                return np.array([i_l, i_c, i_r], dtype=np.float64)

            if im.ndim == 3:
                # Dual-peak ocellar Rh2 (420 nm violet-blue) + UV-sensitizing (360 nm) template (Hu 1978; Pollock & Benzer 1988)
                if im.shape[2] == 4:
                    im = 0.02 * im[:, :, 0] + 0.16 * im[:, :, 1] + 0.48 * im[:, :, 2] + 0.34 * im[:, :, 3]
                elif im.shape[2] == 3:
                    im = 0.02 * im[:, :, 0] + 0.18 * im[:, :, 1] + 0.80 * im[:, :, 2]
                elif im.shape[2] == 1:
                    im = im[:, :, 0]
                elif im.shape[0] == 4:
                    im = 0.02 * im[0] + 0.16 * im[1] + 0.48 * im[2] + 0.34 * im[3]
                elif im.shape[0] == 3:
                    im = 0.02 * im[0] + 0.18 * im[1] + 0.80 * im[2]
                elif im.shape[0] == 1:
                    im = im[0]
                else:
                    im = im.mean(axis=-1)
            if im.ndim == 2 and min(im.shape) >= 2:
                w_l, w_c, w_r = self._get_dorsal_rf(im.shape[0], im.shape[1])
                return np.array([
                    float((im * w_l).sum()),
                    float((im * w_c).sum()),
                    float((im * w_r).sum()),
                ], dtype=np.float64)

        if body_pose and isinstance(body_pose, dict) and "head_angles_rad" in body_pose:
            ha = np.asarray(body_pose["head_angles_rad"], dtype=np.float64).reshape(-1)
            if ha.size >= 3:
                pitch_r, roll_r = float(ha[1]), float(ha[2])
                i_l = float(np.clip(0.35 - 0.28 * math.sin(roll_r) + 0.10 * math.sin(pitch_r), 0.0, 1.0))
                i_r = float(np.clip(0.35 + 0.28 * math.sin(roll_r) + 0.10 * math.sin(pitch_r), 0.0, 1.0))
                i_c = float(np.clip(0.35 - 0.28 * math.sin(pitch_r), 0.0, 1.0))
                return np.array([i_l, i_c, i_r], dtype=np.float64)

        return np.array([0.35, 0.35, 0.35], dtype=np.float64)

    def _ensure_engine_bindings(self, engine: Any) -> None:
        eid = id(engine)
        if self._engine_cache_id == eid:
            return
        self._engine_cache_id = eid
        self._ocg_left = np.asarray(engine.resolve_indices("OCG", side="left"), dtype=np.int64)
        self._ocg_right = np.asarray(engine.resolve_indices("OCG", side="right"), dtype=np.int64)
        self._ocg_all = np.asarray(engine.resolve_indices("OCG"), dtype=np.int64)
        self._dnp28_left = np.asarray(engine.resolve_indices("DNp28", side="left"), dtype=np.int64)
        self._dnp28_right = np.asarray(engine.resolve_indices("DNp28", side="right"), dtype=np.int64)

    def step_1ms(
        self,
        engine: Any,
        *,
        ocelli: np.ndarray | Sequence[float] | None = None,
        vision: np.ndarray | torch.Tensor | None = None,
        body_pose: Any | None = None,
    ) -> dict[str, Any]:
        """Advance dorsal ocelli by `1 ms` and modulate `"OCG"` (histaminergic) & `"DNp28"` (sign-inverted roll/pitch)."""
        self._ensure_engine_bindings(engine)
        p = self.cfg
        i_o = self.extract_dorsal_irradiance(ocelli=ocelli, vision=vision, body_pose=body_pose)
        self.last_lum_lcr = i_o

        a_ad = -math.expm1(-1.0 / p.tau_ad_ms)
        a_1 = -math.expm1(-1.0 / p.tau_1_ms)
        a_2 = -math.expm1(-1.0 / p.tau_2_ms)

        self.i_bar += a_ad * (i_o - self.i_bar)
        c_o = (i_o + p.i_amb) / (self.i_bar + p.i_0)
        self.u_fast += a_1 * (c_o - self.u_fast)
        self.r_slow += a_2 * (self.u_fast - self.r_slow)

        phasic = self.u_fast - self.r_slow
        tonic_hist = i_o / (i_o + p.i_half)
        g_inh_3 = np.clip(p.g_inh_tonic_max_ns * (0.25 + 0.75 * tonic_hist + 1.5 * np.maximum(0.0, phasic)), 0.0, 12.0)
        g_off_3 = np.clip(p.g_exc_off_rebound_ns * np.maximum(0.0, -phasic - 0.06) * 2.2, 0.0, 10.0)

        roll_lr = float(i_o[0] - i_o[2])
        pitch_fb = float(i_o[1] - 0.5 * (i_o[0] + i_o[2]))
        pitch_down_exc = p.g_roll_gain_ns * max(0.0, -pitch_fb)

        n_targets = 0
        mean_ge = 0.0
        mean_gi = 0.0

        ge_l = float(g_off_3[0] + 0.5 * g_off_3[1] + p.g_roll_gain_ns * max(0.0, -roll_lr) + 0.5 * pitch_down_exc)
        gi_l = float(g_inh_3[0] + 0.3 * g_inh_3[1] + p.g_roll_gain_ns * max(0.0, roll_lr))
        ge_r = float(g_off_3[2] + 0.5 * g_off_3[1] + p.g_roll_gain_ns * max(0.0, roll_lr) + 0.5 * pitch_down_exc)
        gi_r = float(g_inh_3[2] + 0.3 * g_inh_3[1] + p.g_roll_gain_ns * max(0.0, -roll_lr))

        has_ocg = (len(self._ocg_left) + len(self._ocg_right) + len(self._ocg_all)) > 0
        if len(self._ocg_left) > 0:
            engine.add_external_conductance(self._ocg_left, g_exc_nS=ge_l, g_inh_nS=gi_l)
            n_targets += len(self._ocg_left)
            mean_ge += ge_l * len(self._ocg_left)
            mean_gi += gi_l * len(self._ocg_left)
        if len(self._ocg_right) > 0:
            engine.add_external_conductance(self._ocg_right, g_exc_nS=ge_r, g_inh_nS=gi_r)
            n_targets += len(self._ocg_right)
            mean_ge += ge_r * len(self._ocg_right)
            mean_gi += gi_r * len(self._ocg_right)

        # Second-order DNp28 (oDN1) receives sign-inverted excitatory/gap-junctional OCG L-neuron output
        # (never raw photoreceptor histaminergic g_inh when OCG is present; Parsons et al. 2006; Suver et al. 2016)!
        dnp_gi_l = 0.0 if has_ocg else (0.85 * gi_l)
        dnp_gi_r = 0.0 if has_ocg else (0.85 * gi_r)
        if len(self._dnp28_left) > 0:
            engine.add_external_conductance(self._dnp28_left, g_exc_nS=0.65 * ge_l, g_inh_nS=dnp_gi_l if dnp_gi_l > 0 else None)
            n_targets += len(self._dnp28_left)
            mean_ge += (0.65 * ge_l) * len(self._dnp28_left)
            mean_gi += dnp_gi_l * len(self._dnp28_left)
        if len(self._dnp28_right) > 0:
            engine.add_external_conductance(self._dnp28_right, g_exc_nS=0.65 * ge_r, g_inh_nS=dnp_gi_r if dnp_gi_r > 0 else None)
            n_targets += len(self._dnp28_right)
            mean_ge += (0.65 * ge_r) * len(self._dnp28_right)
            mean_gi += dnp_gi_r * len(self._dnp28_right)

        if n_targets > 0:
            mean_ge /= n_targets
            mean_gi /= n_targets
        elif len(self._ocg_all) > 0:
            ge_m = float(g_off_3.mean() + 0.5 * pitch_down_exc)
            gi_m = float(g_inh_3.mean())
            engine.add_external_conductance(self._ocg_all, g_exc_nS=ge_m, g_inh_nS=gi_m)
            n_targets = len(self._ocg_all)
            mean_ge, mean_gi = ge_m, gi_m

        return {
            "lum_lcr": i_o.astype(np.float32),
            "phasic_lcr": phasic.astype(np.float32),
            "roll_lr": roll_lr,
            "pitch_fb": pitch_fb,
            "n_targets": n_targets,
            "mean_g_exc_nS": mean_ge,
            "mean_g_inh_nS": mean_gi,
        }
