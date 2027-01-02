"""Biophysical compound-eye, color/polarization, native 92.4k optic-lobe, and dorsal ocelli sensory ports for FlyNet (v2.0).

Implements:
  1. `CompoundEyeVisionPort` (v2.0):
     - Accepts grayscale `(H, W)`, RGB `(H, W, 3)` (`uint8` or `float32`), `float32` RGB+UV `(H, W, 4)`
       (`uint8` `(H, W, 4)` RGBA ignores alpha channel 3), OR direct `(2, 721)` / `(2, 721, 3)` / `(2, 721, 4)`
       bilateral hexagonal ommatidial arrays.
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
           projection onto `MeTu`, and `Rh6` circadian photic drive onto rescued `HBeyelet` (or `s-LNv` `+` fallback).
  2. `DorsalOcelliPort` (v2.0):
     - Samples dorsal sky irradiance weighted by ocellar `Rh2` violet-blue (`420 nm`) sensitivity
       (Pollock & Benzer *Nature* 1988; Sharkey et al. 2020) and drives ultra-fast `< 5 ms`
       horizon-roll & OFF-flicker conductances directly onto lateralized `OCG01/02` (coupled via
       `ShakB` gap junctions to `DNp20/DNp22/VS`) AND `DNp28` (`oDN1`; Suver et al. 2016).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence
import warnings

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
# Restricted to the true 1-2 outermost dorsal-margin rows (r_hex >= 14, y_rel > 0.65 -> 38 cols/eye,
# matching MaleCNS R7d=41/eye, R8d=38/eye instead of 66+ cols/eye wide dorsal cap).
_HEX_R_HEX = np.maximum.reduce([
    np.abs(_FLYVIS_UV_ARR[:, 0]),
    np.abs(_FLYVIS_UV_ARR[:, 1]),
    np.abs(_FLYVIS_UV_ARR[:, 0] + _FLYVIS_UV_ARR[:, 1]),
]).astype(np.float32)
_DRA_PSI_RAD = (np.arctan2(_HEX_Y_REL, _HEX_X_REL) + 0.5 * math.pi).astype(np.float32)
_IS_DRA_COL = ((_HEX_R_HEX >= 14.0) & (_HEX_Y_REL > 0.65)).astype(np.float32)
_IS_DORSAL_THIRD = (_HEX_Y_REL > 0.33).astype(np.float32)

_LC4_RE = re.compile(r"^LC4(?![0-9])", re.IGNORECASE)
_LC6_RE = re.compile(r"^LC6(?![0-9])", re.IGNORECASE)
_LC9_RE = re.compile(r"^LC9(?![0-9])", re.IGNORECASE)
_LC16_RE = re.compile(r"^LC16(?![0-9])", re.IGNORECASE)
_LC15_RE = re.compile(r"^LC15(?![0-9])", re.IGNORECASE)
_LC18_RE = re.compile(r"^LC18(?![0-9])", re.IGNORECASE)
_LC11_RE = re.compile(r"^LC11(?![0-9])", re.IGNORECASE)
_LC12_RE = re.compile(r"^LC12(?![0-9])", re.IGNORECASE)
_LC31_RE = re.compile(r"^LC31", re.IGNORECASE)
_LC10A_RE = re.compile(r"^LC10A\b|^LC10A[_-]", re.IGNORECASE)
_LC10B_RE = re.compile(r"^LC10B\b|^LC10B[_-]", re.IGNORECASE)
_LC10C_RE = re.compile(r"^LC10C", re.IGNORECASE)
_LC10D_RE = re.compile(r"^LC10D\b|^LC10D[_-]", re.IGNORECASE)
_LC10E_RE = re.compile(r"^LC10E\b|^LC10E[_-]", re.IGNORECASE)
_LC10_GENERIC_RE = re.compile(r"^LC10(?![0-9A-E])", re.IGNORECASE)
_METU1_RE = re.compile(r"^METU1", re.IGNORECASE)
_METU2_RE = re.compile(r"^METU2", re.IGNORECASE)
_METU3A_RE = re.compile(r"^METU3A", re.IGNORECASE)
_METU3_RE = re.compile(r"^METU3", re.IGNORECASE)
_METU4_RE = re.compile(r"^METU4", re.IGNORECASE)
_TUBU_DRA_RE = re.compile(r"^TUBU0?(?:1|6|7)\b", re.IGNORECASE)
_CALYX_UV_VPN_PREFIXES: tuple[str, ...] = ("AME12", "AME20", "MEVP41")
_CALYX_GRN_VPN_PREFIXES: tuple[str, ...] = ("AME26", "LOVP42", "MEVP36", "LOVP65")
_CALYX_ALL_VPN_NAMES: tuple[str, ...] = (
    "aMe12", "aMe26", "MeVP41", "LoVP42", "MeVP36", "aMe20", "LoVP65",
)

COLUMNAR_TYPES: tuple[str, ...] = (
    "L1", "L2", "L3", "L5", "Lai", "C2", "C3",
    "Mi1", "Tm3", "Mi4", "Mi9", "Tm1", "Tm2", "Tm4", "Tm9", "CT1",
    "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d",
)
COL_IDX: dict[str, int] = {name: i for i, name in enumerate(COLUMNAR_TYPES)}

N_OPTIC_CHANNELS: int = 14
N_OPTIC_CHANNELS_BASE: int = 14
OPTIC_CHANNEL_TYPES_14: tuple[str, ...] = (
    "Mi1", "Tm3", "Tm1", "Tm2", "L3", "T2",
    "T4a", "T4b", "T4c", "T4d",
    "T5a", "T5b", "T5c", "T5d",
)
OPTIC_CHROMATIC_DRA_TYPES: tuple[str, ...] = (
    "Dm8a", "Dm8b", "Dm9", "Tm5a", "Tm5b", "Tm5c", "Tm20",
    "Dm-DRA1", "Dm-DRA2",
    "R7p", "R7y", "R7d", "R8p", "R8y", "R8d",
)
OPTIC_CHANNEL_TYPES_29: tuple[str, ...] = OPTIC_CHANNEL_TYPES_14 + OPTIC_CHROMATIC_DRA_TYPES
N_OPTIC_CHROMATIC_DRA_CHANNELS: int = len(OPTIC_CHROMATIC_DRA_TYPES)  # 15
N_OPTIC_CHANNELS_EM: int = len(OPTIC_CHANNEL_TYPES_29)                 # 29
_EM_VPN_CACHE_SCHEMA_VERSION: int = 3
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
    from flynet.data.loader import resolve_data_dir

    base_dir = resolve_data_dir(data_dir)
    if (base_dir / "malecns_v1").is_dir():
        base_dir = base_dir / "malecns_v1"
    key = str(base_dir.resolve())
    if key in _EM_VPN_MAP_MEM_CACHE:
        return _EM_VPN_MAP_MEM_CACHE[key]

    cache_npz = base_dir / "flynet_malecns_em_vpn_29ch_v2.npz"
    ann_f = base_dir / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    wt_f = base_dir / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"
    nt_f = base_dir / "body-neurotransmitters-male-cns-v1.0.feather"

    z = None
    if cache_npz.is_file():
        z_cand = np.load(cache_npz, allow_pickle=False)
        sv = int(np.asarray(z_cand["schema_version"]).reshape(-1)[0]) if "schema_version" in z_cand else 0
        bino = int(np.asarray(z_cand["allow_binocular"]).reshape(-1)[0]) if "allow_binocular" in z_cand else 0
        wp_shape = tuple(z_cand["W_opt_pos"].shape) if "W_opt_pos" in z_cand else ()
        if sv == _EM_VPN_CACHE_SCHEMA_VERSION and bino == 1 and len(wp_shape) == 2 and wp_shape[1] == N_OPTIC_CHANNELS_EM:
            z = z_cand
        else:
            z_cand.close()

    if z is None:
        if not (ann_f.is_file() and wt_f.is_file() and nt_f.is_file()):
            warnings.warn(
                f"MaleCNS EM VPN cache ({cache_npz.name}) and raw feather tables were not found in {base_dir}; "
                "falling back to 14-channel synthetic Gaussian VPN receptive fields.",
                RuntimeWarning,
                stacklevel=2,
            )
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
        opt_sc = sc_all[opt_rows]
        vpn_tp = tp_all[vpn_rows]
        opt_sign = np.array([nt_sign_map.get(int(b), 1.0) for b in opt_bids], dtype=np.float32)
        for i in range(n_opt):
            t_nm = opt_tp[i]
            if t_nm in (
                "L1", "Mi9", "Lai", "Mi4", "C2", "C3", "CT1",
                "Dm8a", "Dm8b", "Dm9", "Dm-DRA1", "Dm-DRA2",
                "R7p", "R7y", "R7d", "R8p", "R8y", "R8d",
            ):
                opt_sign[i] = -1.0
            elif t_nm in (
                "L2", "L3", "L5", "Mi1", "Tm1", "Tm2", "Tm3", "Tm4", "Tm9", "T2", "TmY3",
                "Tm5a", "Tm5b", "Tm5c", "Tm20",
                "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d",
            ):
                opt_sign[i] = 1.0

        # Edge-specific target-segregated signs unified with loader.py:2089-2106:
        #   - Dm8a/Dm8b -> Tm5c is excitatory (Clumsy/DKaiR1D; Karuppudurai 2014)
        #   - Dm9 -> ol_sensory (R7/R8) is excitatory feedback (Heath 2020)
        #   - Dm9 -> aMe12 and other non-sensory medulla/VPN targets remain GluCla inhibitory (-1.0)
        oo_pre_tp = opt_tp[oo_pre]
        oo_edge_sign = opt_sign[oo_pre].copy()
        is_dm8_tm5c_oo = ((oo_pre_tp == "Dm8a") | (oo_pre_tp == "Dm8b")) & (opt_tp[oo_post] == "Tm5c")
        is_dm9_sens_oo = (oo_pre_tp == "Dm9") & (opt_sc[oo_post] == "ol_sensory")
        oo_edge_sign[is_dm8_tm5c_oo | is_dm9_sens_oo] = 1.0

        W_oo_abs = sparse.csr_matrix((oo_w, (oo_post, oo_pre)), shape=(n_opt, n_opt), dtype=np.float32)
        W_oo_signed = sparse.csr_matrix((oo_w * oo_edge_sign, (oo_post, oo_pre)), shape=(n_opt, n_opt), dtype=np.float32)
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

        # Edge-specific R8 -> circadian/aMe12 cholinergic excitation (Xiao et al. Nature 2023; loader.py:2101-2105)
        # while Dm9 -> aMe12 stays GluCla inhibitory (-1.0) to preserve accessory-calyx disinhibition.
        _circ_prefixes = ("aMe", "AMA", "s-LNv", "l-LNv", "LNd", "LPN", "DN1", "DN2", "DN3", "MeVP")
        is_circ_vpn = np.array([str(tp_s).startswith(_circ_prefixes) for tp_s in vpn_tp], dtype=bool)
        vo_edge_sign = opt_sign[vo_pre].copy()
        is_r8_circ_vo = np.isin(opt_tp[vo_pre], ["R8p", "R8y", "R8d"]) & is_circ_vpn[vo_post]
        vo_edge_sign[is_r8_circ_vo] = 1.0

        W_vo_abs = sparse.csr_matrix((vo_w, (vo_post, vo_pre)), shape=(n_vpn_all, n_opt), dtype=np.float32)
        W_vo_signed = sparse.csr_matrix((vo_w * vo_edge_sign, (vo_post, vo_pre)), shape=(n_vpn_all, n_opt), dtype=np.float32)

        # Preserve full binocular / interhemispheric VPN receptive fields (do not drop contralateral columns)
        P_raw = (W_vo_abs @ C_opt).tocsr()
        rsum = np.asarray(P_raw.sum(axis=1)).ravel()
        P_l1 = (sparse.diags(np.where(rsum > 0, 1.0 / np.maximum(rsum, 1e-8), 0.0)) @ P_raw).tocsr().astype(np.float32)

        M0 = np.zeros((n_opt, N_OPTIC_CHANNELS_EM), dtype=np.float32)
        for k, cn in enumerate(OPTIC_CHANNEL_TYPES_29):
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

        try:
            cache_npz.parent.mkdir(parents=True, exist_ok=True)
            tmp_npz = cache_npz.with_name(f".{cache_npz.stem}.{os.getpid()}.tmp.npz")
            np.savez_compressed(
                tmp_npz,
                schema_version=np.array([_EM_VPN_CACHE_SCHEMA_VERSION], dtype=np.int32),
                allow_binocular=np.array([1], dtype=np.int8),
                channel_types=np.asarray(OPTIC_CHANNEL_TYPES_29, dtype="U16"),
                vpn_body_ids=vpn_bids,
                has_em=has_em,
                P_data=P_l1.data,
                P_indices=P_l1.indices,
                P_indptr=P_l1.indptr,
                P_shape=np.asarray(P_l1.shape, dtype=np.int64),
                W_opt_pos=W_opt_pos,
                W_opt_neg=W_opt_neg,
            )
            os.replace(tmp_npz, cache_npz)
        except OSError:
            pass
        z = {
            "vpn_body_ids": vpn_bids,
            "has_em": has_em,
            "P_data": P_l1.data,
            "P_indices": P_l1.indices,
            "P_indptr": P_l1.indptr,
            "P_shape": np.asarray(P_l1.shape, dtype=np.int64),
            "W_opt_pos": W_opt_pos,
            "W_opt_neg": W_opt_neg,
        }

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
        "schema_version": _EM_VPN_CACHE_SCHEMA_VERSION,
        "n_channels": int(z["W_opt_pos"].shape[1]),
    }
    z.close()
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


def _compute_love_spot_geometry(
    *,
    delta_phi_deg: float = 4.6,
    enable_male_love_spot: bool = False,
    love_spot_delta_phi_deg: float = 3.2,
    psf_fwhm_deg: float = 5.2,
    love_spot_psf_fwhm_deg: float = 3.9,
    facet_diam_eq_um: float = 16.0,
    facet_diam_love_um: float = 19.0,
) -> dict[str, np.ndarray]:
    """Compute smooth diffeomorphic male dorsal-frontal acute-zone warp, facet optics, and hex PSF matrix."""
    x0 = 0.52
    y0 = 0.32
    sx = 0.42
    sy = 0.40
    d_eq = max(float(facet_diam_eq_um), 1.0)
    d_love = max(float(facet_diam_love_um), d_eq)
    dp_eq = max(float(delta_phi_deg), 1.0)
    dp_love = float(np.clip(love_spot_delta_phi_deg, 1.0, dp_eq))

    if enable_male_love_spot:
        w_love = np.exp(
            -0.5 * (((_HEX_X_REL - x0) / sx) ** 2 + ((_HEX_Y_REL - y0) / sy) ** 2)
        ).astype(np.float32)
        # Slightly broader diffeomorphic radial warp envelope so the entire dorsal-frontal acute zone
        # (_HEX_X_REL > 0.3, _HEX_Y_REL > 0.15) compresses cleanly to ~3.15-3.55 deg with 0 folded triangles
        w_warp = np.exp(
            -0.5 * (((_HEX_X_REL - x0) / 0.60) ** 2 + ((_HEX_Y_REL - y0) / 0.58) ** 2)
        ).astype(np.float32)
        beta = float(np.clip((1.0 - dp_love / dp_eq) * 1.08, 0.0, 0.55))
        x_raw = (x0 + (1.0 - beta * w_warp) * (_HEX_X_REL - x0)).astype(np.float32)
        y_raw = (y0 + (1.0 - beta * w_warp) * (_HEX_Y_REL - y0)).astype(np.float32)
        x_rel_w = (x_raw / max(float(np.max(np.abs(x_raw))), 1e-6)).astype(np.float32)
        y_rel_w = (y_raw / max(float(np.max(np.abs(y_raw))), 1e-6)).astype(np.float32)
    else:
        w_love = np.zeros(N_HEX_COLS, dtype=np.float32)
        x_rel_w = _HEX_X_REL.copy()
        y_rel_w = _HEX_Y_REL.copy()

    facet_diam_um = (d_eq + (d_love - d_eq) * w_love).astype(np.float32)
    facet_photon_gain = ((facet_diam_um / d_eq) ** 2).astype(np.float32)

    # Local corneal PSF matrix W_psf_hex (721, 721) in warped eye angular degrees (narrower in love spot)
    max_x_euc = float(np.max(np.abs(_HEX_X_EUC)))
    max_y_euc = float(np.max(np.abs(_HEX_Y_EUC)))
    x_ang = (x_rel_w * max_x_euc * dp_eq).astype(np.float64)
    y_ang = (y_rel_w * max_y_euc * dp_eq).astype(np.float64)
    dx_a = x_ang[:, None] - x_ang[None, :]
    dy_a = y_ang[:, None] - y_ang[None, :]
    dist_ang2 = dx_a * dx_a + dy_a * dy_a
    rho_c = (float(psf_fwhm_deg) + (float(love_spot_psf_fwhm_deg) - float(psf_fwhm_deg)) * w_love).astype(np.float64)
    sigma_ang = np.maximum(rho_c / 2.35482, 0.5)[:, None]
    w_psf = np.exp(-0.5 * dist_ang2 / (sigma_ang * sigma_ang)).astype(np.float32)
    w_psf /= np.maximum(w_psf.sum(axis=1, keepdims=True), 1e-8)

    return {
        "x_rel_w": x_rel_w,
        "y_rel_w": y_rel_w,
        "love_spot_weight": w_love,
        "facet_diam_um": facet_diam_um,
        "facet_photon_gain": facet_photon_gain,
        "W_psf_hex": w_psf,
    }


def _quat_to_rotmat_np(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Convert `(w, x, y, z)` unit quaternion to `3x3` float64 rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    if q.size != 4:
        return np.eye(3, dtype=np.float64)
    nrm = float(np.linalg.norm(q))
    if nrm < 1e-12 or not np.isfinite(nrm):
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / nrm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _euler_ypr_to_rotmat_np(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Intrinsic Z (yaw) -> Y (pitch) -> X (roll) head/neck rotation matrix."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def _resolve_head_world_rotmat(
    *,
    head_angles_rad: Sequence[float] | None = None,
    body_pose: Mapping[str, Any] | None = None,
    R_head_world: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | None:
    """Resolve world-frame `3x3` head rotation matrix, returning `None` when identity (exact `0.0` drift)."""
    if R_head_world is not None:
        rm = (
            R_head_world.detach().cpu().numpy().astype(np.float64)
            if isinstance(R_head_world, torch.Tensor)
            else np.asarray(R_head_world, dtype=np.float64)
        )
        if rm.shape != (3, 3) or not np.all(np.isfinite(rm)):
            return None
        if float(np.max(np.abs(rm - np.eye(3, dtype=np.float64)))) < 1e-6:
            return None
        return rm

    r_mat: np.ndarray | None = None
    if body_pose and isinstance(body_pose, Mapping):
        if "thorax_quat" in body_pose and body_pose["thorax_quat"] is not None:
            r_mat = _quat_to_rotmat_np(body_pose["thorax_quat"])
        elif "quat" in body_pose and body_pose["quat"] is not None:
            r_mat = _quat_to_rotmat_np(body_pose["quat"])

    ha_src = head_angles_rad
    if ha_src is None and body_pose and isinstance(body_pose, Mapping) and "head_angles_rad" in body_pose:
        ha_src = body_pose["head_angles_rad"]

    if ha_src is not None:
        ha = np.asarray(ha_src, dtype=np.float64).reshape(-1)
        if ha.size >= 3 and np.all(np.isfinite(ha[:3])):
            if max(abs(float(ha[0])), abs(float(ha[1])), abs(float(ha[2]))) > 1e-6:
                r_neck = _euler_ypr_to_rotmat_np(float(ha[0]), float(ha[1]), float(ha[2]))
                r_mat = r_neck if r_mat is None else (r_mat @ r_neck)

    if r_mat is None:
        return None
    if float(np.max(np.abs(r_mat - np.eye(3, dtype=np.float64)))) < 1e-6:
        return None
    return r_mat


def _build_sampling_grid(
    vision_arena: VisionArenaMode,
    fov_deg: float,
    *,
    x_rel: np.ndarray | None = None,
    y_rel: np.ndarray | None = None,
) -> np.ndarray:
    """Build bilateral `(2, 721, 2)` normalized `(x_img, y_img)` sampling coordinates in `[-1, 1]`."""
    overlap_deg = 15.0
    xr_use = _HEX_X_REL if x_rel is None else np.asarray(x_rel, dtype=np.float32)
    yr_use = _HEX_Y_REL if y_rel is None else np.asarray(y_rel, dtype=np.float32)

    if vision_arena == "spherical_360":
        az_l = -75.0 + 90.0 * xr_use
        az_r = +75.0 - 90.0 * xr_use
        el = 72.0 * yr_use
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
        az_l_rad = c_ang + s_ang * xr_use
        az_r_rad = -c_ang - s_ang * xr_use
        el_rad = (0.94 * half_v_rad) * yr_use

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
        az_l = 0.5 * (az_min + ov) + 0.5 * (ov - az_min) * xr_use
        az_r = -az_l
        x_l = np.clip(az_l / half_h, -0.985, 0.985)
        x_r = np.clip(az_r / half_h, -0.985, 0.985)
        y_img = np.clip(-0.92 * yr_use, -0.985, 0.985)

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

    # Vertically elongated strip (LC15) & horizontal flank inhibition annulus (Städele et al. 2020)
    w_vbar = np.exp(-0.5 * ((dx / 0.9) ** 2 + (dy / 3.8) ** 2)).astype(np.float32)
    w_vbar /= np.maximum(w_vbar.sum(axis=1, keepdims=True), 1e-8)
    abs_dx = np.abs(dx)
    abs_dy = np.abs(dy)
    w_hbar_flank = (
        ((abs_dx >= 1.6) & (abs_dx <= 5.0) & (abs_dy < 3.5)).astype(np.float32)
        * np.exp(-0.5 * ((dx / 3.2) ** 2 + (dy / 2.8) ** 2)).astype(np.float32)
    )
    w_hbar_flank /= np.maximum(w_hbar_flank.sum(axis=1, keepdims=True), 1e-8)

    # Oriented vertical & horizontal flanking Li surround kernels for LC11 (~8-12 deg bandpass; Keleş & Frye 2017)
    w_li_lc11_v = (
        ((abs_dx <= 1.6) & (abs_dy >= 0.85) & (abs_dy <= 6.0)).astype(np.float32)
        * np.exp(-0.5 * ((dx / 1.2) ** 2 + (dy / 3.0) ** 2)).astype(np.float32)
    )
    w_li_lc11_v /= np.maximum(w_li_lc11_v.sum(axis=1, keepdims=True), 1e-8)
    w_li_lc11_h = (
        ((abs_dy <= 1.6) & (abs_dx >= 0.85) & (abs_dx <= 6.0)).astype(np.float32)
        * np.exp(-0.5 * ((dy / 1.2) ** 2 + (dx / 3.0) ** 2)).astype(np.float32)
    )
    w_li_lc11_h /= np.maximum(w_li_lc11_h.sum(axis=1, keepdims=True), 1e-8)

    return {
        "W_lai": _gauss(2.5, exclude_center=True),
        "W_lawf": _gauss(3.8, exclude_center=False),
        "W_dm4": _gauss(3.2, exclude_center=False),
        "W_pm08": _gauss(3.0, exclude_center=False),
        "W_dm8": _gauss(1.5, exclude_center=False),
        "W_dm9": _gauss(2.2, exclude_center=False),
        "W_li": _annulus_li(4.8, inner_r=1.85),
        "W_li_tight": _annulus_li(2.4, inner_r=0.50),
        "W_li_med": _annulus_li(5.2, inner_r=2.2),
        "W_li_large": _annulus_li(6.0, inner_r=3.0),
        "W_li_lc11_v": w_li_lc11_v,
        "W_li_lc11_h": w_li_lc11_h,
        "W_vbar": w_vbar,
        "W_hbar_flank": w_hbar_flank,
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
    sex: str = "male"
    vision_arena: VisionArenaMode = "panoramic_240"
    fov_deg: float = 240.0
    psf_fwhm_deg: float = 5.2
    delta_phi_deg: float = 4.6
    # Adult D. melanogaster lacks the Musca/Calliphora 3.2 deg / 19 um dorsal-frontal love spot;
    # keep toggle for explicit comparative ablations only.
    enable_male_love_spot: bool = False
    love_spot_delta_phi_deg: float = 3.2
    love_spot_psf_fwhm_deg: float = 3.9
    facet_diam_eq_um: float = 16.0
    facet_diam_love_um: float = 19.0
    enable_superposition: bool = True
    enable_microsaccades: bool = True
    enable_dm9_color_constancy: bool = True
    enable_diagnostic_saccade_ec: bool = False
    synthesize_uv_from_blue: bool = False
    eye_pigment: Literal["wild_type_red", "white"] = "wild_type_red"  # Sharkey et al. (Sci. Rep. 2020)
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
    tau_bump_ms: float = 8.5
    tau_ref_ms: float = 85.0
    tau_ca_ms: float = 45.0
    g_qb_ns: float = 0.042
    k_ca_half: float = 0.65
    gamma_ca: float = 0.00024
    cm_photo_pf: float = 53.5  # Adult D. melanogaster R1-R6 (Hardie 1991; Niven 2003; Song 2012)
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
    use_cuda_graph: bool = True

    def __post_init__(self) -> None:
        self.sex = str(self.sex).strip().lower()
        if self.sex not in ("male", "female"):
            raise ValueError(f"VisionConfig.sex must be 'male' or 'female', got {self.sex!r}")
        if self.sex == "female":
            self.enable_male_love_spot = False
        self.eye_pigment = str(self.eye_pigment).strip().lower()
        if self.eye_pigment not in ("wild_type_red", "white"):
            raise ValueError(
                f"VisionConfig.eye_pigment must be 'wild_type_red' or 'white', got {self.eye_pigment!r}"
            )


class CompoundEyeVisionPort:
    """Biophysical compound-eye visual front-end with `Rh1-Rh6` color, `DRA` polarization, and dual routing."""

    def __init__(
        self,
        *,
        vision_arena: VisionArenaMode = "panoramic_240",
        fov_deg: float = 240.0,
        enable_male_love_spot: bool | None = None,
        enable_diagnostic_saccade_ec: bool | None = None,
        sex: str = "male",
        device: str | torch.device = "cpu",
        cfg: VisionConfig | None = None,
        seed: int = 42,
    ) -> None:
        if cfg is not None:
            self.cfg = cfg
            if enable_diagnostic_saccade_ec is not None:
                self.cfg.enable_diagnostic_saccade_ec = bool(enable_diagnostic_saccade_ec)
        else:
            sex_norm = str(sex).strip().lower()
            ls_flag = False if enable_male_love_spot is None else bool(enable_male_love_spot)
            self.cfg = VisionConfig(
                vision_arena=vision_arena,
                fov_deg=float(fov_deg),
                sex=sex_norm,
                enable_male_love_spot=ls_flag,
                enable_diagnostic_saccade_ec=(
                    False if enable_diagnostic_saccade_ec is None else bool(enable_diagnostic_saccade_ec)
                ),
            )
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
        self.W_dm8 = torch.as_tensor(geom["W_dm8"], dtype=torch.float32, device=dev)
        self.W_dm9 = torch.as_tensor(geom["W_dm9"], dtype=torch.float32, device=dev)
        self.W_li = torch.as_tensor(geom["W_li"], dtype=torch.float32, device=dev)
        self.W_li_tight = torch.as_tensor(geom["W_li_tight"], dtype=torch.float32, device=dev)
        self.W_li_med = torch.as_tensor(geom["W_li_med"], dtype=torch.float32, device=dev)
        self.W_li_large = torch.as_tensor(geom["W_li_large"], dtype=torch.float32, device=dev)
        self.W_li_lc11_v = torch.as_tensor(geom["W_li_lc11_v"], dtype=torch.float32, device=dev)
        self.W_li_lc11_h = torch.as_tensor(geom["W_li_lc11_h"], dtype=torch.float32, device=dev)
        self._W_li_lc11_vh_t = torch.cat([self.W_li_lc11_v.t(), self.W_li_lc11_h.t()], dim=1).contiguous()
        self.W_vbar = torch.as_tensor(geom["W_vbar"], dtype=torch.float32, device=dev)
        self.W_hbar_flank = torch.as_tensor(geom["W_hbar_flank"], dtype=torch.float32, device=dev)
        self._lpi_opp_idx = torch.tensor([1, 0, 3, 2], dtype=torch.long, device=dev)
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

        # Male dorsal-frontal acute zone ("love spot") warp, facet lens aperture gain & corneal hex PSF
        ls_geom = _compute_love_spot_geometry(
            delta_phi_deg=self.cfg.delta_phi_deg,
            enable_male_love_spot=self.cfg.enable_male_love_spot,
            love_spot_delta_phi_deg=self.cfg.love_spot_delta_phi_deg,
            psf_fwhm_deg=self.cfg.psf_fwhm_deg,
            love_spot_psf_fwhm_deg=self.cfg.love_spot_psf_fwhm_deg,
            facet_diam_eq_um=self.cfg.facet_diam_eq_um,
            facet_diam_love_um=self.cfg.facet_diam_love_um,
        )
        self._hex_x_rel_warped = ls_geom["x_rel_w"]
        self._hex_y_rel_warped = ls_geom["y_rel_w"]
        self.love_spot_weight = torch.as_tensor(ls_geom["love_spot_weight"], dtype=torch.float32, device=dev).unsqueeze(0)
        self.facet_diam_um = torch.as_tensor(ls_geom["facet_diam_um"], dtype=torch.float32, device=dev).unsqueeze(0)
        self.facet_photon_gain = torch.as_tensor(ls_geom["facet_photon_gain"], dtype=torch.float32, device=dev).unsqueeze(0)
        self.W_psf_hex = torch.as_tensor(ls_geom["W_psf_hex"], dtype=torch.float32, device=dev)

        self.dra_psi_rad = torch.as_tensor(_DRA_PSI_RAD, dtype=torch.float32, device=dev).unsqueeze(0)  # (1, 721)
        self.is_dra_col = torch.as_tensor(_IS_DRA_COL, dtype=torch.float32, device=dev).unsqueeze(0)
        self.is_dorsal_third = torch.as_tensor(_IS_DORSAL_THIRD, dtype=torch.float32, device=dev).unsqueeze(0)
        pv_mask_np = (_HEX_X_REL < -0.15) & (_HEX_Y_REL < 0.15)
        self._pv_mask_t = (
            torch.as_tensor(pv_mask_np, dtype=torch.bool, device=dev)
            if bool(np.any(pv_mask_np))
            else None
        )
        self._pv_idx_t = (
            torch.as_tensor(np.flatnonzero(pv_mask_np).astype(np.int64), dtype=torch.long, device=dev)
            if bool(np.any(pv_mask_np))
            else None
        )
        self._zero_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._one_t = torch.ones((), dtype=torch.float32, device=dev)

        # Deterministic seeded 70% yellow (Rh4/Rh6) : 30% pale (Rh3/Rh5) spineless mosaic (Wernet et al. 2006)
        rng_ss = np.random.default_rng(self.seed + 7030)
        is_y_np = (rng_ss.random((2, N_HEX_COLS)) < float(self.cfg.yellow_ommatidia_fraction)).astype(np.bool_)
        self.is_yellow_col = torch.as_tensor(is_y_np, dtype=torch.bool, device=dev)
        pale_m_t = (~self.is_yellow_col).to(dtype=torch.float32)
        self._pale_dm8_norm = torch.clamp(pale_m_t @ self.W_dm8.t(), min=1e-4)

        base_grid_np = _build_sampling_grid(
            self.cfg.vision_arena,
            self.cfg.fov_deg,
            x_rel=self._hex_x_rel_warped,
            y_rel=self._hex_y_rel_warped,
        )
        self.base_grid = torch.as_tensor(base_grid_np, dtype=torch.float32, device=dev)

        # Precompute 3D head-frame unit viewing rays (2, 721, 3) (+X forward, +Y left, +Z up) for 3D gaze rotation
        # and dorsal 15-60 deg skylight UV/Green spectral-gradient least-squares dipole weights
        self._init_ray_and_skylight_geometry(base_grid_np)

        self._psf_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._engine_cache_id: int | None = None
        self._routing_mode: str = "vpn"
        self._r18_cache: dict[str, Any] | None = None
        self._vpn_cache: dict[str, Any] | None = None
        self._lptc_ec_idx: torch.Tensor = torch.zeros(0, dtype=torch.long, device=dev)
        self._lptc_ec_pvec: torch.Tensor = torch.zeros((0, 3), dtype=torch.float32, device=dev)
        self._lptc_ec_gld: torch.Tensor = torch.zeros(0, dtype=torch.float32, device=dev)

        self._alloc_states()
        self._calibrate_dark_equilibrium()
        self.reset()

    def _init_ray_and_skylight_geometry(self, base_grid_np: np.ndarray) -> None:
        """Precompute 3D head-frame viewing rays and unbiased dorsal 15-60 deg UV/Green skylight dipole basis."""
        dev = self.device
        gx = base_grid_np[:, :, 0].astype(np.float64)
        gy = base_grid_np[:, :, 1].astype(np.float64)

        if self.cfg.vision_arena == "spherical_360":
            az = gx * math.pi
            el = -gy * (0.5 * math.pi)
            rays = np.stack([np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), np.sin(el)], axis=-1)
            self._ray_proj_params = (math.pi, 0.5 * math.pi, 0.995)
        elif self.cfg.vision_arena == "flat_screen":
            hfov, vfov = self._arena_fov_deg()
            tan_h = math.tan(math.radians(0.5 * hfov))
            tan_v = math.tan(math.radians(0.5 * vfov))
            vx = np.ones_like(gx)
            vy = -gx * tan_h
            vz = -gy * tan_v
            inv_n = 1.0 / np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
            rays = np.stack([vx * inv_n, vy * inv_n, vz * inv_n], axis=-1)
            az = np.arctan2(-rays[:, :, 1], rays[:, :, 0])
            el = np.arcsin(np.clip(rays[:, :, 2], -1.0, 1.0))
            self._ray_proj_params = (tan_h, tan_v, 0.985)
        else:
            hfov, vfov = self._arena_fov_deg()
            half_h_rad = math.radians(0.5 * hfov)
            half_v_rad = math.radians(0.5 * vfov)
            az = gx * half_h_rad
            el = -gy * half_v_rad
            rays = np.stack([np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), np.sin(el)], axis=-1)
            self._ray_proj_params = (half_h_rad, half_v_rad, 0.985)

        self._base_rays_head = torch.as_tensor(rays, dtype=torch.float32, device=dev)  # (2, 721, 3)
        self._ommatidia_az_rad_np = az.astype(np.float32)
        self._ommatidia_el_rad_np = el.astype(np.float32)

        # Unbiased 3-column [1, cos(az), sin(az)] least-squares dual basis over dorsal 15-60 deg elevation sky band
        # Guarantees exact 0.0 gradient for uniform sky and 0-deg angular bias across rear blind spot / binocular overlap!
        el_deg = np.degrees(el)
        sky_mask = (el_deg > 15.0) & (el_deg < 60.0)
        sky_cos_w = np.zeros((2, N_HEX_COLS), dtype=np.float32)
        sky_sin_w = np.zeros((2, N_HEX_COLS), dtype=np.float32)
        flat_m = sky_mask.reshape(-1)
        if int(np.sum(flat_m)) >= 12:
            az_m = az.reshape(-1)[flat_m]
            x_des = np.stack([np.ones_like(az_m), np.cos(az_m), np.sin(az_m)], axis=1)  # (M, 3)
            pinv = np.linalg.pinv(x_des)  # (3, M)
            sky_cos_w.reshape(-1)[flat_m] = pinv[1].astype(np.float32)
            sky_sin_w.reshape(-1)[flat_m] = pinv[2].astype(np.float32)
        self._sky_grad_mask = torch.as_tensor(sky_mask.astype(np.float32), dtype=torch.float32, device=dev)
        self._sky_cos_w = torch.as_tensor(sky_cos_w, dtype=torch.float32, device=dev)
        self._sky_sin_w = torch.as_tensor(sky_sin_w, dtype=torch.float32, device=dev)

    def _rotate_sampling_grid(self, r_head_world: np.ndarray) -> torch.Tensor:
        """Rotate 3D head-frame ommatidial rays into world coordinates and project onto arena sampling grid."""
        r_t = torch.as_tensor(r_head_world.T, dtype=torch.float32, device=self.device)  # (3, 3)
        d_w = torch.matmul(self._base_rays_head, r_t)  # (2, 721, 3)
        p0, p1, lim = self._ray_proj_params
        if self.cfg.vision_arena == "flat_screen":
            dx_safe = torch.clamp(d_w[:, :, 0], min=0.15)
            x_img = torch.clamp((-d_w[:, :, 1] / dx_safe) / p0, -lim, lim)
            y_img = torch.clamp((-d_w[:, :, 2] / dx_safe) / p1, -lim, lim)
        else:
            az_w = torch.atan2(-d_w[:, :, 1], d_w[:, :, 0])
            el_w = torch.asin(torch.clamp(d_w[:, :, 2], -1.0, 1.0))
            x_img = torch.clamp(az_w / p0, -lim, lim)
            y_img = torch.clamp(-el_w / p1, -lim, lim)
        return torch.stack([x_img, y_img], dim=-1)

    def _alloc_states(self) -> None:
        dev = self.device
        self.pip2_adapt = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.p_pip2 = torch.ones((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.a_mech = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.t_pupil = torch.ones((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.x_micro = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.u_lo_lp = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.u_lo_surr_lp = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.u_off_fast = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.u_off_lp = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.u_off_slow = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.u_threat_lp = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.u_lc6_slow = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self._pc1_arousal_lp = torch.zeros((), dtype=torch.float32, device=dev)
        self._last_tau_bump_t = torch.tensor(float(self.cfg.tau_bump_ms), dtype=torch.float32, device=dev)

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
        self.r_c6_adapt = torch.zeros((2, N_HEX_COLS, 6), dtype=torch.float32, device=dev)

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

        # Receptor-level von Kries ambient illuminant adaptation (2, 4) [Rh3, Rh4, Rh5, Rh6], tau = 120 ms
        self.vk_adapt = torch.zeros((2, 4), dtype=torch.float32, device=dev)

        # Multi-columnar pale/yellow Dm9 horizontal color-constancy feedback, explicit medulla chromatic
        # neurons (Dm8a/b, Tm5a/b/c, Tm20), and sustained Rh6 HBeyelet circadian state
        self.v_dm9 = torch.full((2, N_HEX_COLS), -50.0, dtype=torch.float32, device=dev)
        self.v_dm9_p = torch.full((2, N_HEX_COLS), -50.0, dtype=torch.float32, device=dev)
        self.v_dm9_y = torch.full((2, N_HEX_COLS), -50.0, dtype=torch.float32, device=dev)
        self.v_dm8a = torch.full((2, N_HEX_COLS), -38.0, dtype=torch.float32, device=dev)
        self.v_dm8b = torch.full((2, N_HEX_COLS), -38.0, dtype=torch.float32, device=dev)
        self.v_l3_chr = torch.full((2, N_HEX_COLS), -26.0, dtype=torch.float32, device=dev)
        self.v_tm5a = torch.full((2, N_HEX_COLS), -30.0, dtype=torch.float32, device=dev)
        self.v_tm5b = torch.full((2, N_HEX_COLS), -30.0, dtype=torch.float32, device=dev)
        self.v_tm5c = torch.full((2, N_HEX_COLS), -30.0, dtype=torch.float32, device=dev)
        self.v_tm20 = torch.full((2, N_HEX_COLS), -30.0, dtype=torch.float32, device=dev)
        self.r_dm8a = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.r_dm8b = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.r_tm5a = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.r_tm5b = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.r_tm5c = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.r_tm20 = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self.opp_pale_eq = torch.tensor(0.0, dtype=torch.float32, device=dev)
        self.opp_yellow_eq = torch.tensor(0.0, dtype=torch.float32, device=dev)
        self._sky_grad_ux_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._sky_grad_uy_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._sky_grad_deg_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._sky_grad_ang_t = torch.zeros((), dtype=torch.float32, device=dev)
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
        # Explicit 4-layer graded COBA LPi (LPi1-2, LPi2-1, LPi3-4, LPi4-3; E_L=-54 mV, C_m=8 pF)
        self.v_lpi = torch.full((2, 4, N_HEX_COLS), -54.0, dtype=torch.float32, device=dev)

        self.g_trp_dark_eq = torch.tensor(0.0, dtype=torch.float32, device=dev)
        self.r_out_eq = torch.zeros((N_OPTIC_CHANNELS,), dtype=torch.float32, device=dev)
        self.r_cd_eq = torch.zeros((N_OPTIC_CHROMATIC_DRA_CHANNELS,), dtype=torch.float32, device=dev)
        self.r_lpi_eq = torch.zeros((4,), dtype=torch.float32, device=dev)
        self._r_lpi_eq_dark = torch.zeros((4,), dtype=torch.float32, device=dev)
        self._dark_snapshot: dict[str, torch.Tensor] = {}

        # Preallocated static input/parameter buffers for Win32-safe CUDAGraph replay
        self._cg_k_abs = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self._cg_tremor = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
        self._cg_k_abs_c = torch.zeros(shc, dtype=torch.float32, device=dev)
        self._cg_chroma6 = torch.zeros(shc, dtype=torch.float32, device=dev)
        self._cg_scalars = torch.zeros(10, dtype=torch.float32, device=dev)
        self._cg_r_adapt_uninit = torch.zeros((), dtype=torch.bool, device=dev)
        self._cg: Any = None
        self._cg_map: dict[bool, Any] = {}
        self._cg_failed: bool = False
        self._cg_cpu_scalars: torch.Tensor = torch.zeros(10, dtype=torch.float32, pin_memory=(dev.type == "cuda"))
        self._cg_pre: Any = None
        self._cg_pre_failed: bool = False
        self._cg_pre_shape: tuple[int, int, bool] | None = None
        self._cg_preblur_pair: torch.Tensor | None = None
        self._cg_mean_abs = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self._cg_n_ready = torch.zeros(sh6, dtype=torch.float32, device=dev)
        self._cg_mean_abs_c = torch.zeros(shc, dtype=torch.float32, device=dev)
        self._cg_n_ready_c = torch.zeros(shc, dtype=torch.float32, device=dev)
        self._cg_post_eng_id: int | None = None
        self._cg_post_ptrs: tuple[int, ...] = ()
        self._cg_post_sky_pol: bool = False

    @property
    def last_tau_bump_ms(self) -> float:
        return float(self._last_tau_bump_t.item())

    @last_tau_bump_ms.setter
    def last_tau_bump_ms(self, val: float) -> None:
        self._last_tau_bump_t.fill_(float(val))

    @property
    def sky_grad_degree(self) -> float:
        return float(self._sky_grad_deg_t.item())

    @property
    def sky_grad_angle_rad(self) -> float:
        return float(self._sky_grad_ang_t.item())

    @property
    def sky_uv_green_strength(self) -> float:
        return float(self._sky_grad_deg_t.item())

    @property
    def sky_uv_green_azimuth_rad(self) -> float:
        return float(self._sky_grad_ang_t.item())

    def _refresh_chromatic_views(self) -> None:
        """Recompute `(2, 721)` medulla chromatic graded readouts & dorsal 15-60 deg UV/Green skylight dipole."""
        self.r_dm8a.copy_(_sig(self.v_dm8a, -48.0, 8.0))
        self.r_dm8b.copy_(_sig(self.v_dm8b, -48.0, 8.0))
        self.r_tm5a.copy_(_sig(self.v_tm5a, -48.0, 7.0))
        self.r_tm5b.copy_(_sig(self.v_tm5b, -48.0, 7.0))
        self.r_tm5c.copy_(_sig(self.v_tm5c, -48.0, 7.0))
        self.r_tm20.copy_(_sig(self.v_tm20, -48.0, 7.0))

        opp_y = (self.r_tm5c - self.r_tm5a) - self.opp_yellow_eq
        ux = (opp_y * self._sky_cos_w).sum()
        uy = (opp_y * self._sky_sin_w).sum()
        mag = torch.hypot(ux, uy)
        self._sky_grad_ux_t.copy_(ux)
        self._sky_grad_uy_t.copy_(uy)
        self._sky_grad_deg_t.copy_(torch.clamp(mag / 0.25, 0.0, 1.0))
        self._sky_grad_ang_t.copy_(torch.atan2(uy, ux))

    def chromatic_hue_vector(self, roi_mask: np.ndarray | torch.Tensor | None = None) -> np.ndarray:
        """Return 2D color-opponent hue vector `[opp_pale_uv_blue, opp_yellow_uv_green]` from `Tm5a/b/c`/`Tm20`."""
        opp_p_raw = (self.r_tm20 - self.r_tm5b) - self.opp_pale_eq
        opp_y_raw = (self.r_tm5c - self.r_tm5a) - self.opp_yellow_eq
        pale_sel = ~self.is_yellow_col
        yellow_sel = self.is_yellow_col

        if roi_mask is not None:
            if isinstance(roi_mask, torch.Tensor):
                rm = roi_mask.to(device=self.device, dtype=torch.bool)
            else:
                rm = torch.as_tensor(np.asarray(roi_mask, dtype=bool), dtype=torch.bool, device=self.device)
            if rm.ndim == 1 and rm.shape[0] == N_HEX_COLS:
                rm = rm.unsqueeze(0).expand(2, N_HEX_COLS)
            elif rm.shape != (2, N_HEX_COLS):
                raise ValueError(f"Expected roi_mask of shape (721,) or (2, 721), got {tuple(rm.shape)}")
            pm = rm & pale_sel
            ym = rm & yellow_sel
            if int(pm.sum().item()) >= 2:
                v_p = float(opp_p_raw[pm].mean().item())
            else:
                m_p_f = pale_sel.to(dtype=torch.float32)
                opp_p_sm = ((opp_p_raw * m_p_f) @ self.W_dm8.t()) / self._pale_dm8_norm
                v_p = float(opp_p_sm[rm].mean().item()) if bool(rm.any().item()) else 0.0
            v_y = float(opp_y_raw[ym].mean().item()) if int(ym.sum().item()) >= 2 else (
                float(opp_y_raw[rm].mean().item()) if bool(rm.any().item()) else 0.0
            )
            return np.array([v_p, v_y], dtype=np.float64)

        v_p = float(opp_p_raw[pale_sel].mean().item()) if bool(pale_sel.any().item()) else float(opp_p_raw.mean().item())
        v_y = float(opp_y_raw[yellow_sel].mean().item()) if bool(yellow_sel.any().item()) else float(opp_y_raw.mean().item())
        return np.array([v_p, v_y], dtype=np.float64)

    def _calibrate_dark_equilibrium(self, settle_ms: int = 350) -> None:
        zeros6 = torch.zeros((2, N_HEX_COLS, 6), dtype=torch.float32, device=self.device)
        r_out = torch.zeros((2, N_HEX_COLS, N_OPTIC_CHANNELS), dtype=torch.float32, device=self.device)
        for _ in range(settle_ms):
            r_hist = self._step_photoreceptors_1ms(zeros6, zeros6, stochastic=False)
            r_out = self._step_optic_lobe_1ms(r_hist, oa_gain=1.0)
        self.g_trp_dark_eq.copy_(self.last_g_trp_r16.mean())
        self.r_out_eq.copy_(r_out.mean(dim=(0, 1)))
        # Settle explicit LPi graded states under calibrated r_out_eq so dark tonic leak is strictly 0.0
        self.v_lpi.fill_(-54.0)
        for _ in range(60):
            r_hist = self._step_photoreceptors_1ms(zeros6, zeros6, stochastic=False)
            r_out = self._step_optic_lobe_1ms(r_hist, oa_gain=1.0)
        self.g_trp_dark_eq.copy_(self.last_g_trp_r16.mean())
        self.r_out_eq.copy_(r_out.mean(dim=(0, 1)))
        self.r_lpi_eq.copy_(F.relu((self.v_lpi + 54.0) / 32.0).mean(dim=(0, 2)))
        self._r_lpi_eq_dark.copy_(self.r_lpi_eq)
        self.opp_pale_eq.copy_((self.r_tm20 - self.r_tm5b).mean())
        self.opp_yellow_eq.copy_((self.r_tm5c - self.r_tm5a).mean())
        self._refresh_chromatic_views()
        r_c6_eq = _sig(self.v_r_c, -45.0, 6.0)
        r_dm9_eq = torch.where(self.is_yellow_col, _sig(self.v_dm9_y, -48.0, 8.0), _sig(self.v_dm9_p, -48.0, 8.0))
        self.r_cd_eq.copy_(torch.stack([
            self.r_dm8a.mean(),
            self.r_dm8b.mean(),
            r_dm9_eq.mean(),
            self.r_tm5a.mean(),
            self.r_tm5b.mean(),
            self.r_tm5c.mean(),
            self.r_tm20.mean(),
            self._zero_t,  # Dm-DRA1 (dark/unpolarized = 0)
            self._zero_t,  # Dm-DRA2 (dark/unpolarized = 0)
            r_c6_eq[:, :, 0].mean(),
            r_c6_eq[:, :, 1].mean(),
            r_c6_eq[:, :, 4].mean(),
            r_c6_eq[:, :, 2].mean(),
            r_c6_eq[:, :, 3].mean(),
            r_c6_eq[:, :, 5].mean(),
        ]))
        self._state_tensor_names: tuple[str, ...] = (
            "pip2_adapt", "p_pip2", "a_mech", "t_pupil", "x_micro",
            "u_lo_lp", "u_lo_surr_lp", "u_off_fast", "u_off_lp", "u_off_slow",
            "u_threat_lp", "u_lc6_slow", "_pc1_arousal_lp",
            "q1", "q2", "q3", "n_ref", "c_ca", "a_inac", "v_r", "n_shab", "m_shaker", "h_shaker",
            "last_g_trp_r16", "last_g_k_r16", "r_hist_adapt", "r_c6_adapt",
            "q1_c", "q2_c", "q3_c", "n_ref_c", "c_ca_c", "a_inac_c", "v_r_c",
            "last_g_trp_c6", "last_g_k_c6", "last_g_trp_r7", "last_g_trp_r8",
            "vk_adapt",
            "v_dm9", "v_dm9_p", "v_dm9_y",
            "v_dm8a", "v_dm8b", "v_l3_chr", "v_tm5a", "v_tm5b", "v_tm5c", "v_tm20",
            "hb_irrad_lp",
            "v_col", "v_ct1_lo1", "v_lawf1", "v_lawf2", "v_dm4", "v_pm08_on", "v_pm08_off", "v_t2", "v_lpi",
        )
        self._dark_snapshot = {k: getattr(self, k).clone() for k in self._state_tensor_names}

    def reset(self) -> None:
        """Reset retinal, photoreceptor, color-opponent, and optic-lobe states to dark equilibrium."""
        for k, snap in self._dark_snapshot.items():
            getattr(self, k).copy_(snap)
        self.r_lpi_eq.copy_(self._r_lpi_eq_dark)
        self._refresh_chromatic_views()
        self._last_tau_bump_t.fill_(float(self.cfg.tau_bump_ms))
        self._gen.manual_seed(self.seed + 101)

    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        """Serialize all dynamic retinal, photoreceptor, optic-lobe, and RNG states (`allow_pickle=False`)."""
        out: dict[str, np.ndarray] = {}
        for k in self._state_tensor_names:
            out[k] = getattr(self, k).detach().cpu().numpy().copy()
        out["r_lpi_eq"] = self.r_lpi_eq.detach().cpu().numpy().astype(np.float32, copy=True)
        out["is_yellow_col"] = self.is_yellow_col.detach().cpu().numpy().astype(np.uint8, copy=True)
        out["enable_male_love_spot"] = np.array([1 if self.cfg.enable_male_love_spot else 0], dtype=np.int8)
        out["eye_pigment"] = np.array([1 if self.cfg.eye_pigment == "white" else 0], dtype=np.int8)
        out["opp_chroma_eq"] = np.array(
            [float(self.opp_pale_eq.item()), float(self.opp_yellow_eq.item())], dtype=np.float32
        )
        out["last_tau_bump_ms"] = np.array([float(self._last_tau_bump_t.item())], dtype=np.float32)
        out["rng_state"] = self._gen.get_state().cpu().numpy().astype(np.uint8, copy=True)
        return out

    def load_state_dict_numpy(self, d: Mapping[str, np.ndarray]) -> None:
        """Restore all dynamic retinal, photoreceptor, optic-lobe, and RNG states with exact `0.0` drift."""
        if "enable_male_love_spot" in d:
            saved_ls = bool(int(np.asarray(d["enable_male_love_spot"]).reshape(-1)[0]) != 0)
            if saved_ls != bool(self.cfg.enable_male_love_spot):
                raise ValueError(
                    f"Vision checkpoint enable_male_love_spot={saved_ls} mismatches active port ({self.cfg.enable_male_love_spot})"
                )
        if "eye_pigment" in d:
            new_pig = "white" if int(np.asarray(d["eye_pigment"]).reshape(-1)[0]) != 0 else "wild_type_red"
            if new_pig != self.cfg.eye_pigment:
                self._cg = None
            self.cfg.eye_pigment = new_pig
        for k in self._state_tensor_names:
            tgt = getattr(self, k)
            if k in d:
                arr = np.asarray(d[k], dtype=np.float32)
                tgt.copy_(torch.from_numpy(arr.copy()).to(device=self.device, dtype=tgt.dtype).reshape(tgt.shape))
            elif k in self._dark_snapshot:
                tgt.copy_(self._dark_snapshot[k])
        if "_pc1_arousal_lp" not in d:
            self._pc1_arousal_lp.zero_()
        if "r_lpi_eq" in d:
            rl_arr = np.asarray(d["r_lpi_eq"], dtype=np.float32).reshape(self.r_lpi_eq.shape)
            self.r_lpi_eq.copy_(torch.from_numpy(rl_arr.copy()).to(device=self.device, dtype=self.r_lpi_eq.dtype))
        else:
            self.r_lpi_eq.copy_(self._r_lpi_eq_dark)
        if "v_dm9" in d:
            if "v_dm9_p" not in d:
                self.v_dm9_p.copy_(self.v_dm9)
            if "v_dm9_y" not in d:
                self.v_dm9_y.copy_(self.v_dm9)
        if "is_yellow_col" in d:
            y_arr = np.asarray(d["is_yellow_col"], dtype=np.uint8).reshape(self.is_yellow_col.shape) != 0
            y_t = torch.from_numpy(y_arr.copy()).to(device=self.device, dtype=torch.bool)
            if not torch.equal(y_t, self.is_yellow_col):
                self._engine_cache_id = None
                self._r18_cache = None
                self._cg = None
            self.is_yellow_col.copy_(y_t)
            pale_m_t = (~self.is_yellow_col).to(dtype=torch.float32)
            self._pale_dm8_norm.copy_(torch.clamp(pale_m_t @ self.W_dm8.t(), min=1e-4))
        if "opp_chroma_eq" in d:
            eq_arr = np.asarray(d["opp_chroma_eq"], dtype=np.float32).reshape(-1)
            if eq_arr.size >= 2:
                self.opp_pale_eq.fill_(float(eq_arr[0]))
                self.opp_yellow_eq.fill_(float(eq_arr[1]))
        self._refresh_chromatic_views()
        if "last_tau_bump_ms" in d:
            self._last_tau_bump_t.fill_(float(np.asarray(d["last_tau_bump_ms"]).reshape(-1)[0]))
        else:
            self._last_tau_bump_t.fill_(float(self.cfg.tau_bump_ms))
        if "rng_state" in d:
            rng_arr = np.asarray(d["rng_state"], dtype=np.uint8).reshape(-1).copy()
            rng_t = torch.from_numpy(rng_arr)
            if rng_t.numel() == self._gen.get_state().numel():
                try:
                    self._gen.set_state(rng_t)
                except RuntimeError:
                    self._gen.manual_seed(int(self.seed))
            else:
                self._gen.manual_seed(int(self.seed))

    state_dict = state_dict_numpy
    load_state_dict = load_state_dict_numpy

    def _arena_fov_deg(self) -> tuple[float, float]:
        """Return exact horizontal and vertical angular extents `(hfov_deg, vfov_deg)` for current arena."""
        if self.cfg.vision_arena == "spherical_360":
            return 360.0, 180.0
        if self.cfg.vision_arena == "flat_screen":
            hfov = float(np.clip(self.cfg.fov_deg if self.cfg.fov_deg <= 150.0 else 110.0, 30.0, 140.0))
            vfov = float(np.clip(hfov * 0.72, 24.0, 115.0))
            return hfov, vfov
        hfov = float(np.clip(self.cfg.fov_deg, 60.0, 360.0))
        return hfov, 156.5

    def _get_psf_kernels(self, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return exact per-axis separable Gaussian corneal PSF kernels `(kx_eq, ky_eq, kx_acute, ky_acute)`."""
        key = (h, w)
        if key not in self._psf_cache:
            hfov_deg, vfov_deg = self._arena_fov_deg()
            deg_per_px_x = hfov_deg / max(float(w), 1.0)
            deg_per_px_y = vfov_deg / max(float(h), 1.0)

            def _make_1d(fwhm_deg: float, deg_per_px: float, min_sig: float) -> torch.Tensor:
                sigma_px = max(min_sig, (float(fwhm_deg) / 2.35482) / max(deg_per_px, 1e-6))
                rad = max(1, min(24, int(math.ceil(3.0 * sigma_px))))
                xs = torch.arange(-rad, rad + 1, dtype=torch.float32, device=self.device)
                k = torch.exp(-0.5 * (xs / sigma_px) ** 2)
                return k / k.sum()

            kx_eq = _make_1d(self.cfg.psf_fwhm_deg, deg_per_px_x, 0.35)
            ky_eq = _make_1d(self.cfg.psf_fwhm_deg, deg_per_px_y, 0.35)
            kx_ac = _make_1d(self.cfg.love_spot_psf_fwhm_deg, deg_per_px_x, 0.30)
            ky_ac = _make_1d(self.cfg.love_spot_psf_fwhm_deg, deg_per_px_y, 0.30)
            self._psf_cache[key] = (
                kx_eq.view(1, 1, 1, -1),
                ky_eq.view(1, 1, -1, 1),
                kx_ac.view(1, 1, 1, -1),
                ky_ac.view(1, 1, -1, 1),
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
        if self.cfg.eye_pigment == "white":
            # Isolated Rh6 / white-eyed w^1118 peaks ~508 nm with minimal >600 nm red tail
            rh6 = (0.10 * b_ch + 0.82 * g_ch + 0.08 * r_ch).clamp(0.0, 100.0)
        else:
            # Intact wild-type red-eyed D. melanogaster screening-pigment shift (Sharkey et al. 2020; sum == 1.00)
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

        raw_dpol = float(sky_pol_degree)
        d_pol = float(max(0.0, min(1.0, raw_dpol))) if math.isfinite(raw_dpol) else 0.0
        if d_pol > 1e-4 and sky_pol_angle_rad is not None:
            if isinstance(sky_pol_angle_rad, (int, float)):
                chi = torch.full_like(self.dra_psi_rad, float(sky_pol_angle_rad))
            elif isinstance(sky_pol_angle_rad, torch.Tensor):
                chi = sky_pol_angle_rad.detach().to(device=self.device, dtype=torch.float32)
                if chi.ndim == 0:
                    chi = chi.view(1, 1)
                elif chi.shape == (N_HEX_COLS,):
                    chi = chi.unsqueeze(0)
            else:
                chi_arr = np.asarray(sky_pol_angle_rad, dtype=np.float32)
                chi = torch.as_tensor(chi_arr, dtype=torch.float32, device=self.device)
                if chi.ndim == 0:
                    chi = chi.view(1, 1)
                elif chi.shape == (N_HEX_COLS,):
                    chi = chi.unsqueeze(0)
            # Zero-sync finite guard (no .all().item() D2H stall)
            valid_chi = torch.isfinite(chi)
            chi_clean = torch.nan_to_num(chi, nan=0.0, posinf=0.0, neginf=0.0)
            # PS = 7.0 -> modulation depth (PS - 1) / (PS + 1) = 0.75 across orthogonal untwisted R7d / R8d
            mod = 0.75 * d_pol * torch.cos(2.0 * (chi_clean - self.dra_psi_rad))
            # If sky_pol_degree > 0 even without explicit RGB frame (e.g. pure polarization cue), provide base UV sky 0.35
            uv_dra = torch.where(rh3_col > 1e-4, rh3_col, torch.full_like(rh3_col, 0.35 * d_pol))
            r7d = torch.where(valid_chi, torch.clamp(uv_dra * (1.0 + mod), 0.0, 100.0), rh3_col)
            r8d = torch.where(valid_chi, torch.clamp(uv_dra * (1.0 - mod), 0.0, 100.0), rh3_col)
        else:
            r7d = rh3_col
            r8d = rh3_col

        return torch.stack([rh3_col, rh4_eff, rh5_col, rh6_col, r7d, r8d], dim=-1)

    @torch.no_grad()
    def _vision_to_img5(self, vision: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, bool] | None:
        """Convert 2D/3D image `(H, W[, C])` into `(1, 5, H, W)` opsin maps; returns `None` for hex inputs."""
        dev = self.device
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

        if (t.ndim == 2 and t.shape == (2, N_HEX_COLS)) or (
            t.ndim == 3 and (t.shape == (2, N_HEX_COLS, 1) or (t.shape[:2] == (2, N_HEX_COLS) and t.shape[2] in (3, 4)))
        ):
            return None

        if t.ndim == 2:
            img_5 = t.unsqueeze(0).unsqueeze(0).expand(1, 5, t.shape[0], t.shape[1]).contiguous()
        elif t.ndim == 3:
            if t.shape[2] in (1, 3, 4):
                if t.shape[2] == 1:
                    y = t[:, :, 0]
                    img_5 = y.unsqueeze(0).unsqueeze(0).expand(1, 5, y.shape[0], y.shape[1]).contiguous()
                else:
                    r_ch, g_ch, b_ch = t[:, :, 0], t[:, :, 1], t[:, :, 2]
                    uv_ch = (
                        t[:, :, 3]
                        if (t.shape[2] == 4 and is_float_input)
                        else (0.85 * b_ch if self.cfg.synthesize_uv_from_blue else torch.zeros_like(b_ch))
                    )
                    rh1, rh3, rh4, rh5, rh6 = self._rgb_uv_to_opsins(r_ch, g_ch, b_ch, uv_ch)
                    img_5 = torch.stack([rh1, rh3, rh4, rh5, rh6], dim=0).unsqueeze(0)
            elif t.shape[0] in (1, 3, 4):
                if t.shape[0] == 1:
                    y = t[0]
                    img_5 = y.unsqueeze(0).unsqueeze(0).expand(1, 5, y.shape[0], y.shape[1]).contiguous()
                else:
                    r_ch, g_ch, b_ch = t[0], t[1], t[2]
                    uv_ch = (
                        t[3]
                        if (t.shape[0] == 4 and is_float_input)
                        else (0.85 * b_ch if self.cfg.synthesize_uv_from_blue else torch.zeros_like(b_ch))
                    )
                    rh1, rh3, rh4, rh5, rh6 = self._rgb_uv_to_opsins(r_ch, g_ch, b_ch, uv_ch)
                    img_5 = torch.stack([rh1, rh3, rh4, rh5, rh6], dim=0).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported 3D vision shape {tuple(t.shape)}")
        else:
            raise ValueError(f"Expected (H, W), (H, W, 3), (H, W, 4), or (2, 721) vision input, got {tuple(t.shape)}")
        return img_5, is_float_input

    @torch.no_grad()
    def preblur_image_frame(
        self,
        vision: np.ndarray | torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Pre-compute corneal PSF-blurred `(blurred_eq, blurred_ac)` opsin maps once per outer video frame.

        Returns `None` for `None` or direct `(2, 721)` hexagonal inputs so callers safely fall back.
        Live 1 ms photomechanical microsaccade sampling (`F.grid_sample`) still executes every 1 ms.
        """
        if vision is None:
            return None
        conv = self._vision_to_img5(vision)
        if conv is None:
            return None
        img_5, _ = conv
        _, _, h, w = img_5.shape
        kx_eq, ky_eq, kx_ac, ky_ac = self._get_psf_kernels(h, w)
        rx_eq = kx_eq.shape[-1] // 2
        ry_eq = ky_eq.shape[-2] // 2
        blurred_eq = F.pad(img_5, (rx_eq, rx_eq, 0, 0), mode="replicate")
        blurred_eq = F.conv2d(blurred_eq, kx_eq.expand(5, 1, 1, -1), groups=5)
        blurred_eq = F.pad(blurred_eq, (0, 0, ry_eq, ry_eq), mode="replicate")
        blurred_eq = F.conv2d(blurred_eq, ky_eq.expand(5, 1, -1, 1), groups=5)

        use_acute = bool(self.cfg.enable_male_love_spot or self.cfg.enable_microsaccades)
        blurred_ac: torch.Tensor | None = None
        if use_acute:
            rx_ac = kx_ac.shape[-1] // 2
            ry_ac = ky_ac.shape[-2] // 2
            blurred_ac = F.pad(img_5, (rx_ac, rx_ac, 0, 0), mode="replicate")
            blurred_ac = F.conv2d(blurred_ac, kx_ac.expand(5, 1, 1, -1), groups=5)
            blurred_ac = F.pad(blurred_ac, (0, 0, ry_ac, ry_ac), mode="replicate")
            blurred_ac = F.conv2d(blurred_ac, ky_ac.expand(5, 1, -1, 1), groups=5)
        if self.device.type == "cuda" and self.cfg.use_cuda_graph:
            pair = torch.cat([blurred_eq, blurred_ac], dim=1) if blurred_ac is not None else blurred_eq
            sh_key = (int(h), int(w), bool(use_acute))
            if self._cg_preblur_pair is None or self._cg_pre_shape != sh_key:
                self._cg_preblur_pair = pair.detach().clone().contiguous()
                self._cg_pre_shape = sh_key
                self._cg_pre = None
            else:
                self._cg_preblur_pair.copy_(pair)
            if blurred_ac is not None:
                return (self._cg_preblur_pair[:, 0:5], self._cg_preblur_pair[:, 5:10])
            return (self._cg_preblur_pair[:, 0:5], None)
        return (blurred_eq, blurred_ac)

    @torch.no_grad()
    def _parse_and_sample_vision(
        self,
        vision: np.ndarray | torch.Tensor | None,
        sky_pol_angle_rad: float | np.ndarray | None = None,
        sky_pol_degree: float = 0.0,
        *,
        head_angles_rad: Sequence[float] | None = None,
        body_pose: Mapping[str, Any] | None = None,
        R_head_world: np.ndarray | torch.Tensor | None = None,
        _preblurred: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert ANY image or `(2, 721)` hex array into `(lum6, chroma6)`."""
        dev = self.device
        if vision is None and _preblurred is None:
            z1 = torch.zeros((2, N_HEX_COLS), dtype=torch.float32, device=dev)
            c6 = self._apply_dra_polarization(z1, z1, z1, z1, sky_pol_angle_rad, sky_pol_degree)
            return torch.zeros((2, N_HEX_COLS, 6), dtype=torch.float32, device=dev), c6

        use_acute = bool(self.cfg.enable_male_love_spot or self.cfg.enable_microsaccades)
        if _preblurred is not None:
            blurred_eq, blurred_ac = _preblurred
        else:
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
                d_hex = (0.32 * self.x_micro / max(self.cfg.micro_x_max_um, 1e-4)).unsqueeze(-1) * self.micro_dir_field
                gx = field_2d @ self.G_hex_x.t()
                gy = field_2d @ self.G_hex_y.t()
                return torch.clamp(field_2d + d_hex[:, :, 0] * gx - d_hex[:, :, 1] * gy, 0.0, 100.0)

            # Case 1: Direct bilateral hexagonal ommatidial input (2, 721) or (2, 721, 3/4)
            if t.ndim == 3 and t.shape == (2, N_HEX_COLS, 1):
                t = t.squeeze(-1)
            if t.ndim == 2 and t.shape == (2, N_HEX_COLS):
                t_sh = _shift_hex_2d(t)
                t_opt = t_sh @ self.W_psf_hex.t()
                if self.cfg.enable_superposition:
                    lum6 = (t_opt.unsqueeze(-1) * self.facet_photon_gain[:, self.superpos_parent]).contiguous()
                else:
                    lum6 = (t_opt * self.facet_photon_gain).unsqueeze(-1).expand(2, N_HEX_COLS, 6).contiguous()
                c6 = self._apply_dra_polarization(t_opt, t_opt, t_opt, t_opt, sky_pol_angle_rad, sky_pol_degree)
                return lum6, c6
            if t.ndim == 3 and t.shape[:2] == (2, N_HEX_COLS) and t.shape[2] in (3, 4):
                r_ch, g_ch, b_ch = t[:, :, 0], t[:, :, 1], t[:, :, 2]
                uv_ch = (
                    t[:, :, 3]
                    if (t.shape[2] == 4 and is_float_input)
                    else (0.85 * b_ch if self.cfg.synthesize_uv_from_blue else torch.zeros_like(b_ch))
                )
                rh1, rh3, rh4, rh5, rh6 = self._rgb_uv_to_opsins(r_ch, g_ch, b_ch, uv_ch)
                rh1_s = _shift_hex_2d(rh1) @ self.W_psf_hex.t()
                rh3_s = _shift_hex_2d(rh3) @ self.W_psf_hex.t()
                rh4_s = _shift_hex_2d(rh4) @ self.W_psf_hex.t()
                rh5_s = _shift_hex_2d(rh5) @ self.W_psf_hex.t()
                rh6_s = _shift_hex_2d(rh6) @ self.W_psf_hex.t()
                if self.cfg.enable_superposition:
                    lum6 = (rh1_s.unsqueeze(-1) * self.facet_photon_gain[:, self.superpos_parent]).contiguous()
                else:
                    lum6 = (rh1_s * self.facet_photon_gain).unsqueeze(-1).expand(2, N_HEX_COLS, 6).contiguous()
                c6 = self._apply_dra_polarization(rh3_s, rh4_s, rh5_s, rh6_s, sky_pol_angle_rad, sky_pol_degree)
                return lum6, c6

            # Case 2: Arbitrary resolution 2D grayscale (H, W) or RGB/RGBUV (H, W, C)
            conv = self._vision_to_img5(vision)
            assert conv is not None
            img_5, _ = conv
            _, _, h, w = img_5.shape
            kx_eq, ky_eq, kx_ac, ky_ac = self._get_psf_kernels(h, w)
            rx_eq = kx_eq.shape[-1] // 2
            ry_eq = ky_eq.shape[-2] // 2
            blurred_eq = F.pad(img_5, (rx_eq, rx_eq, 0, 0), mode="replicate")
            blurred_eq = F.conv2d(blurred_eq, kx_eq.expand(5, 1, 1, -1), groups=5)
            blurred_eq = F.pad(blurred_eq, (0, 0, ry_eq, ry_eq), mode="replicate")
            blurred_eq = F.conv2d(blurred_eq, ky_eq.expand(5, 1, -1, 1), groups=5)

            blurred_ac = None
            if use_acute:
                rx_ac = kx_ac.shape[-1] // 2
                ry_ac = ky_ac.shape[-2] // 2
                blurred_ac = F.pad(img_5, (rx_ac, rx_ac, 0, 0), mode="replicate")
                blurred_ac = F.conv2d(blurred_ac, kx_ac.expand(5, 1, 1, -1), groups=5)
                blurred_ac = F.pad(blurred_ac, (0, 0, ry_ac, ry_ac), mode="replicate")
                blurred_ac = F.conv2d(blurred_ac, ky_ac.expand(5, 1, -1, 1), groups=5)

        # Optional 3D world-frame gaze ray rotation (exact identity short-circuit -> 0.0 drift when neutral!)
        r_hw = _resolve_head_world_rotmat(
            head_angles_rad=head_angles_rad,
            body_pose=body_pose,
            R_head_world=R_head_world,
        )
        eff_base_grid = self._rotate_sampling_grid(r_hw) if r_hw is not None else self.base_grid

        # Retinotopic PLCb microsaccades: each R1-R6 receptor experiences its parent ommatidium's shift!
        if self.cfg.enable_microsaccades:
            shift_col = (self.x_micro * self.cfg.micro_um_to_norm).unsqueeze(-1) * self.micro_dir_field  # (2, 721, 2)
            centers = eff_base_grid + shift_col
            if self.cfg.enable_superposition:
                parent_shifts = shift_col[:, self.superpos_parent]  # (2, 721, 6, 2)
                grid6 = eff_base_grid.unsqueeze(2) + parent_shifts + self.superpos_offsets.view(1, 1, 6, 2)
            else:
                grid6 = centers.unsqueeze(2).expand(2, N_HEX_COLS, 6, 2)
        else:
            centers = eff_base_grid
            if self.cfg.enable_superposition:
                grid6 = centers.unsqueeze(2) + self.superpos_offsets.view(1, 1, 6, 2)
            else:
                grid6 = centers.unsqueeze(2).expand(2, N_HEX_COLS, 6, 2)

        if use_acute:
            # Per-column sharpness weight combining male love-spot optics + axial rhabdomere contraction (zero CPU sync!)
            eta_micro = (
                0.45 * (self.x_micro / max(self.cfg.micro_x_max_um, 1e-4))
                if self.cfg.enable_microsaccades
                else self._zero_t
            )
            eta_col = torch.clamp(self.love_spot_weight + eta_micro, 0.0, 1.0).unsqueeze(-1)  # (2, 721, 1)

            rh1_pair = F.grid_sample(
                torch.cat([blurred_eq[:, 0:1], blurred_ac[:, 0:1]], dim=1),
                grid6.reshape(1, 2 * N_HEX_COLS, 6, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).reshape(2, 2, N_HEX_COLS, 6)
            samp_rh1 = (1.0 - eta_col) * rh1_pair[0] + eta_col * rh1_pair[1]

            c4_pair = F.grid_sample(
                torch.cat([blurred_eq[:, 1:5], blurred_ac[:, 1:5]], dim=1),
                centers.reshape(1, 2, N_HEX_COLS, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0).permute(1, 2, 0).contiguous()  # (2, 721, 8)
            samp_c4 = (1.0 - eta_col) * c4_pair[:, :, 0:4] + eta_col * c4_pair[:, :, 4:8]
        else:
            samp_rh1 = F.grid_sample(
                blurred_eq[:, 0:1],
                grid6.reshape(1, 2 * N_HEX_COLS, 6, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).reshape(2, N_HEX_COLS, 6)
            samp_c4 = F.grid_sample(
                blurred_eq[:, 1:5],
                centers.reshape(1, 2, N_HEX_COLS, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0).permute(1, 2, 0).contiguous()

        # Scale each R1-R6 receptor's photon catch by its parent ommatidium's facet aperture gain (D/D_eq)^2
        if self.cfg.enable_superposition:
            samp_rh1 = samp_rh1 * self.facet_photon_gain[:, self.superpos_parent]
        else:
            samp_rh1 = samp_rh1 * self.facet_photon_gain.unsqueeze(-1)

        c6 = self._apply_dra_polarization(
            samp_c4[:, :, 0], samp_c4[:, :, 1], samp_c4[:, :, 2], samp_c4[:, :, 3],
            sky_pol_angle_rad, sky_pol_degree,
        )
        return samp_rh1, c6

    @torch.no_grad()
    def _prepare_photoreceptor_absorptions_1ms(
        self,
        lum6: torch.Tensor,
        chroma6: torch.Tensor,
        *,
        stochastic: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance pupil + von Kries adaptation and draw stochastic photon/tremor samples eagerly.

        Kept outside `torch.cuda.CUDAGraph` so `self._gen` (explicit CUDA Generator) works identically
        in both eager and captured graph modes without triggering PyTorch's generator-capture restriction.
        """
        cfg = self.cfg
        dt = cfg.dt_ms

        # --- R1-R6 (pupil + stochastic quantum absorption) ---
        c_ca_mean = self.c_ca.mean(dim=-1)
        t_pup_inf = 0.10 + 0.90 / (1.0 + (c_ca_mean / 2.8) ** 1.5)
        self.t_pupil.add_((t_pup_inf - self.t_pupil) * (1.0 - math.exp(-dt / 1200.0)))

        t_pupil_r6 = self.t_pupil[:, self.superpos_parent] if cfg.enable_superposition else self.t_pupil.unsqueeze(-1)
        lam_ms = (cfg.phi_dark_hz + t_pupil_r6 * cfg.phi_max_hz * lum6) * (dt * 1e-3)
        n_ready = torch.clamp(cfg.n_microvilli - self.q1 - self.q2 - self.q3 - self.n_ref, min=0.0, max=cfg.n_microvilli)
        mean_abs = lam_ms * (n_ready / cfg.n_microvilli)
        k_abs = torch.poisson(torch.clamp(mean_abs, min=0.0), generator=self._gen) if stochastic else mean_abs
        k_abs = torch.minimum(k_abs, n_ready)

        if stochastic:
            tremor = 0.035 * torch.randn(self.p_pip2.shape, dtype=torch.float32, device=self.device, generator=self._gen)
        else:
            tremor = torch.zeros_like(self.p_pip2)

        # --- R7/R8/DRA (von Kries ambient illuminant normalization + stochastic absorption) ---
        i_amb_4 = chroma6[:, :, 0:4].mean(dim=1)  # (2, 4)
        self.vk_adapt.add_((i_amb_4 - self.vk_adapt) * (1.0 - math.exp(-dt / 120.0)))
        if cfg.enable_dm9_color_constancy:
            i_broad = self.vk_adapt.mean(dim=-1, keepdim=True)  # (2, 1)
            g_vk = torch.clamp((i_broad + 0.015) / (self.vk_adapt + 0.015), 0.12, 3.5)  # (2, 4)
            chroma_eff = torch.cat([chroma6[:, :, 0:4] * g_vk.unsqueeze(1), chroma6[:, :, 4:6]], dim=-1)
        else:
            chroma_eff = chroma6

        n_micro_c = 0.5 * cfg.n_microvilli
        lam_c = (cfg.phi_dark_hz + self.t_pupil.unsqueeze(-1) * cfg.phi_max_hz * chroma_eff) * (dt * 1e-3)
        n_ready_c = torch.clamp(n_micro_c - self.q1_c - self.q2_c - self.q3_c - self.n_ref_c, min=0.0, max=n_micro_c)
        mean_abs_c = lam_c * (n_ready_c / n_micro_c)
        k_abs_c = torch.poisson(torch.clamp(mean_abs_c, min=0.0), generator=self._gen) if stochastic else mean_abs_c
        k_abs_c = torch.minimum(k_abs_c, n_ready_c)
        return k_abs, tremor, k_abs_c

    @torch.no_grad()
    def _advance_photoreceptors_from_absorptions_1ms(
        self,
        k_abs: torch.Tensor,
        tremor: torch.Tensor,
        k_abs_c: torch.Tensor,
        chroma6: torch.Tensor,
    ) -> torch.Tensor:
        """Deterministic, zero-RNG, CUDA-Graph-safe photoreceptor & chromatic medulla cascade."""
        cfg = self.cfg
        dt = cfg.dt_ms
        c_ca_mean = self.c_ca.mean(dim=-1)

        self.a_inac.add_((self.c_ca - self.a_inac) * (1.0 - math.exp(-dt / 380.0)))
        tau_lat = torch.clamp(cfg.tau_lat_dark_ms / (1.0 + cfg.alpha_ca_lat * self.c_ca), min=5.0, max=cfg.tau_lat_dark_ms)
        p_lat = 1.0 - torch.exp(-3.0 * dt / tau_lat)
        tau_bump0 = max(1.0, float(cfg.tau_bump_ms))
        tau_ref0 = max(1.0, float(cfg.tau_ref_ms))
        tau_bump = torch.clamp(tau_bump0 / (1.0 + 1.1 * self.c_ca + 0.7 * self.a_inac), min=0.2 * tau_bump0, max=tau_bump0)
        self._last_tau_bump_t.copy_(tau_bump.mean())
        p_bump = 1.0 - torch.exp(-dt / tau_bump)
        tau_ref = torch.clamp(tau_ref0 / (1.0 + 1.8 * self.c_ca + 1.4 * self.a_inac), min=0.1 * tau_ref0, max=tau_ref0)
        p_ref = 1.0 - torch.exp(-dt / tau_ref)

        f12 = self.q1 * p_lat
        f23 = self.q2 * p_lat
        f3r = self.q3 * p_bump
        fr0 = self.n_ref * p_ref
        self.q1.add_(k_abs - f12)
        self.q2.add_(f12 - f23)
        self.q3.add_(f23 - f3r)
        self.n_ref.add_(f3r - fr0)

        plcb_flux = (f12.mean(dim=-1) / (cfg.n_microvilli * 0.012)).clamp(0.0, 4.0)
        tau_rdgb = 260.0 / (1.0 + 0.8 * c_ca_mean)
        dp_pip2 = (-0.018 * plcb_flux * self.p_pip2 + (1.0 - self.p_pip2) / tau_rdgb) * dt
        self.p_pip2.add_(dp_pip2).clamp_(0.05, 1.0)
        dep_pip2 = 1.0 - self.p_pip2
        self.pip2_adapt.add_((plcb_flux - self.pip2_adapt) * (1.0 - torch.exp(-dt / (40.0 / (1.0 + 2.0 * plcb_flux)))))
        self.a_mech.add_((dep_pip2 - self.a_mech) * (1.0 - math.exp(-dt / 95.0)))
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

        self.r_hist_adapt.add_((r_hist_cart - self.r_hist_adapt) * (1.0 - math.exp(-dt / 60.0)))

        self.a_inac_c.add_((self.c_ca_c - self.a_inac_c) * (1.0 - math.exp(-dt / 380.0)))
        c_ca_om = self.c_ca_c[:, :, 0:4].mean(dim=-1, keepdim=True).expand(-1, -1, 4)
        a_inac_om = self.a_inac_c[:, :, 0:4].mean(dim=-1, keepdim=True).expand(-1, -1, 4)
        c_ca_ad = torch.cat([c_ca_om, self.c_ca_c[:, :, 4:6]], dim=-1)
        a_inac_ad = torch.cat([a_inac_om, self.a_inac_c[:, :, 4:6]], dim=-1)
        tau_lat_c = torch.clamp(cfg.tau_lat_dark_ms / (1.0 + cfg.alpha_ca_lat * c_ca_ad), min=5.0, max=cfg.tau_lat_dark_ms)
        p_lat_c = 1.0 - torch.exp(-3.0 * dt / tau_lat_c)
        tau_bump0_c = max(1.0, float(cfg.tau_bump_ms))
        tau_ref0_c = max(1.0, float(cfg.tau_ref_ms))
        tau_bump_c = torch.clamp(tau_bump0_c / (1.0 + 1.1 * c_ca_ad + 0.7 * a_inac_ad), min=0.2 * tau_bump0_c, max=tau_bump0_c)
        p_bump_c = 1.0 - torch.exp(-dt / tau_bump_c)
        p_ref_c = 1.0 - torch.exp(-dt / torch.clamp(tau_ref0_c / (1.0 + 1.8 * c_ca_ad + 1.4 * a_inac_ad), min=0.1 * tau_ref0_c, max=tau_ref0_c))

        c12 = self.q1_c * p_lat_c
        c23 = self.q2_c * p_lat_c
        c3r = self.q3_c * p_bump_c
        cr0 = self.n_ref_c * p_ref_c
        self.q1_c.add_(k_abs_c - c12)
        self.q2_c.add_(c12 - c23)
        self.q3_c.add_(c23 - c3r)
        self.n_ref_c.add_(c3r - cr0)

        g_trp_c = cfg.g_qb_ns * self.q3_c / ((1.0 + (c_ca_ad / cfg.k_ca_half) ** 1.5) * (1.0 + a_inac_ad / 1.6))
        ca_in_c = cfg.gamma_ca * g_trp_c * torch.clamp(cfg.e_trp_mv - self.v_r_c, min=0.0)
        self.c_ca_c.mul_(math.exp(-dt / cfg.tau_ca_ms)).add_(ca_in_c * dt)
        g_k_c = 3.2 * _sig(self.v_r_c, -35.0, 8.0)

        # Intra-column HisCl1 mutual inhibition (R7p<->R8p, R7y<->R8y, R7d<->R8d; Schnaitmann 2018)
        # + Pale/yellow multi-columnar Dm9 excitatory iGluR surround feedback (Heath et al. 2020)
        r_c6_prev = _sig(self.v_r_c, -45.0, 6.0)
        r_r7p_p = r_c6_prev[:, :, 0]
        r_r7y_p = r_c6_prev[:, :, 1]
        r_r8p_p = r_c6_prev[:, :, 2]
        r_r8y_p = r_c6_prev[:, :, 3]
        r_surr_p = (0.45 * r_r7p_p + 0.55 * r_r8p_p) @ self.W_dm9.t()
        r_surr_y = (0.45 * r_r7y_p + 0.55 * r_r8y_p) @ self.W_dm9.t()
        self.v_dm9_p.copy_(_exp_euler_v(self.v_dm9_p, 1.0, -26.0, 0.0, 2.2 * r_surr_p, 12.0, dt, 0.0, -72.0))
        self.v_dm9_y.copy_(_exp_euler_v(self.v_dm9_y, 1.0, -26.0, 0.0, 2.2 * r_surr_y, 12.0, dt, 0.0, -72.0))
        self.v_dm9.copy_(torch.where(self.is_yellow_col, self.v_dm9_y, self.v_dm9_p))
        r_dm9_p = _sig(self.v_dm9_p, -48.0, 8.0)
        r_dm9_y = _sig(self.v_dm9_y, -48.0, 8.0)
        if cfg.enable_dm9_color_constancy:
            g_dm9_fb = 0.85 * torch.stack([r_dm9_p, r_dm9_y, r_dm9_p, r_dm9_y, r_dm9_p, r_dm9_p], dim=-1)
        else:
            g_dm9_fb = torch.zeros_like(g_trp_c)

        g_his_opp = torch.stack(
            [
                2.8 * r_r8p_p,              # R8p -| R7p (HisCl1 pale opponency)
                2.8 * r_r8y_p,              # R8y -| R7y (HisCl1 yellow opponency)
                2.8 * r_r7p_p,              # R7p -| R8p
                2.8 * r_r7y_p,              # R7y -| R8y
                1.6 * r_c6_prev[:, :, 5],   # R8d -| R7d (DRA)
                1.6 * r_c6_prev[:, :, 4],   # R7d -| R8d (DRA)
            ],
            dim=-1,
        )
        g_exc_c = g_trp_c + g_dm9_fb
        g_tot_c = cfg.g_leak_photo_ns + g_exc_c + g_k_c + g_his_opp
        v_inf_c = (
            cfg.g_leak_photo_ns * cfg.e_leak_photo_mv
            + g_trp_c * cfg.e_trp_mv
            + g_k_c * cfg.e_k_photo_mv
            + g_his_opp * (-72.0)
        ) / g_tot_c
        self.v_r_c.copy_(v_inf_c + (self.v_r_c - v_inf_c) * torch.exp(-(g_tot_c / cfg.cm_photo_pf) * dt))

        # Explicit medulla chromatic neurons (Dm8a/b, Tm5a/b/c, Tm20; Karuppudurai 2014; Kind 2021)
        r_c6_now = _sig(self.v_r_c, -45.0, 6.0)
        self.r_c6_adapt.add_((r_c6_now - self.r_c6_adapt) * (1.0 - math.exp(-dt / 60.0)))
        r7p_n = r_c6_now[:, :, 0]
        r7y_n = r_c6_now[:, :, 1]
        r8p_n = r_c6_now[:, :, 2]
        r8y_n = r_c6_now[:, :, 3]
        dm8_in = torch.cat([r7y_n, r7p_n], dim=0) @ self.W_dm8.t()
        self.v_dm8a.copy_(_exp_euler_v(self.v_dm8a, 1.0, -26.0, 0.0, 2.2 * dm8_in[0:2], 10.0, dt, 0.0, -72.0))
        self.v_dm8b.copy_(_exp_euler_v(self.v_dm8b, 1.0, -26.0, 0.0, 2.2 * dm8_in[2:4], 10.0, dt, 0.0, -72.0))
        r_dm8a_n = _sig(self.v_dm8a, -48.0, 8.0)
        r_dm8b_n = _sig(self.v_dm8b, -48.0, 8.0)
        r_dm9_m = torch.where(self.is_yellow_col, r_dm9_y, r_dm9_p)
        r8_m_n = torch.where(self.is_yellow_col, r8y_n, r8p_n)

        # Matched daylight operating points so neutral gray sits cleanly at ~0.40 on all 4 projection types (zero saturation!).
        # Dm8a/b -> Tm5c is excitatory (DKaiR1D kainate; Karuppudurai 2014), whereas Dm8a/b -> Tm5a/b is GluCla inhibitory
        # (Kind 2021; unified with loader.py:2093-2096) balanced by cholinergic L3 OFF-luminance drive (v_l3_chr).
        # r_dm9_p/y here denotes multi-columnar surround opponency calibrated for chromatic_hue_vector color constancy (Heath et al. 2020).
        self.v_l3_chr.copy_(_exp_euler_v(self.v_l3_chr, 1.0, -26.0, 0.0, 2.2 * r_hist_cart, 10.0, dt, 0.0, -72.0))
        r_l3_chr = _sig(self.v_l3_chr, -48.0, 8.0)
        self.v_tm5a.copy_(_exp_euler_v(self.v_tm5a, 1.0, -38.0, 0.70 * r_l3_chr + 0.75 * r_dm9_y, 2.6 * r7y_n + 0.25 * r_dm8a_n, 10.0, dt, 0.0, -72.0))
        self.v_tm5b.copy_(_exp_euler_v(self.v_tm5b, 1.0, -38.0, 0.70 * r_l3_chr + 0.75 * r_dm9_p, 2.6 * r7p_n + 0.25 * r_dm8b_n, 10.0, dt, 0.0, -72.0))
        self.v_tm5c.copy_(
            _exp_euler_v(
                self.v_tm5c, 1.0, -38.0,
                0.45 * 0.5 * (r_dm8a_n + r_dm8b_n) + 0.75 * r_dm9_y,
                2.6 * r8y_n, 10.0, dt, 0.0, -72.0,
            )
        )
        self.v_tm20.copy_(_exp_euler_v(self.v_tm20, 1.0, -38.0, 1.20 * r_dm9_m, 2.6 * r8_m_n, 10.0, dt, 0.0, -72.0))
        self._refresh_chromatic_views()

        self.last_g_trp_c6.copy_(g_trp_c)
        self.last_g_k_c6.copy_(g_k_c)
        self.last_g_trp_r7.copy_(torch.where(self.is_yellow_col, g_trp_c[:, :, 1], g_trp_c[:, :, 0]))
        self.last_g_trp_r8.copy_(torch.where(self.is_yellow_col, g_trp_c[:, :, 3], g_trp_c[:, :, 2]))

        # Non-adapting posterior-ventral Rh6 irradiance for HBeyelet circadian entrainment (tau = 180 ms)
        if self._pv_idx_t is not None:
            rh6_pv = chroma6[:, :, 3].index_select(1, self._pv_idx_t).mean(dim=1)
        else:
            rh6_pv = chroma6[:, :, 3].mean(dim=1)
        self.hb_irrad_lp.add_((rh6_pv - self.hb_irrad_lp) * (1.0 - math.exp(-dt / 180.0)))

        return r_hist_cart

    @torch.no_grad()
    def _step_photoreceptors_1ms(
        self,
        lum6: torch.Tensor,
        chroma6: torch.Tensor,
        *,
        stochastic: bool,
    ) -> torch.Tensor:
        """30,000-microvillus TRP/TRPL + Shaker/Shab phototransduction + Dm9/HisCl1 color opponency."""
        k_abs, tremor, k_abs_c = self._prepare_photoreceptor_absorptions_1ms(lum6, chroma6, stochastic=stochastic)
        return self._advance_photoreceptors_from_absorptions_1ms(k_abs, tremor, k_abs_c, chroma6)

    @torch.no_grad()
    def _step_optic_lobe_1ms(self, r_hist: torch.Tensor, oa_gain: float | torch.Tensor = 1.0) -> torch.Tensor:
        """Fast 1 ms ON/OFF COBA optic lobe with Groschner 2022 T4 shunting-GluCla multiplication & OA speed scaling."""
        dt = self.cfg.dt_ms
        e_exc = self.cfg.e_exc_mv
        e_cl = self.cfg.e_cl_mv
        idx = COL_IDX
        # Octopamine locomotor state speeds delayed medulla arms Mi4/Mi9/Tm9 (Chiappe 2010; Strother 2018)
        if isinstance(oa_gain, torch.Tensor):
            cm_delay_scale: float | torch.Tensor = 1.0 / torch.clamp(oa_gain, min=0.75, max=2.2)
        else:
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

        r_out = torch.stack([
            _sig(v_mi1_new, -54.0, 4.5),
            _sig(v_tm3_new, -54.0, 4.5),
            _sig(v_tm1_new, -55.0, 4.5),
            _sig(v_tm2_new, -55.0, 4.5),
            _sig(v_l3_new, -48.0, 4.0),
            _sig(v_t2_new, -55.0, 4.5),
            _sig(v_t4_new[:, 0], -61.0, 2.0),
            _sig(v_t4_new[:, 1], -61.0, 2.0),
            _sig(v_t4_new[:, 2], -61.0, 2.0),
            _sig(v_t4_new[:, 3], -61.0, 2.0),
            _sig(v_t5_new[:, 0], -46.0, 2.6),
            _sig(v_t5_new[:, 1], -46.0, 2.6),
            _sig(v_t5_new[:, 2], -46.0, 2.6),
            _sig(v_t5_new[:, 3], -46.0, 2.6),
        ], dim=-1)

        # Explicit 4-layer graded COBA LPi (LPi1-2, LPi2-1, LPi3-4, LPi4-3; Mauss 2015; Ammer 2023)
        r_t4_4 = r_out[:, :, 6:10].transpose(1, 2)
        r_t5_4 = r_out[:, :, 10:14].transpose(1, 2)
        db = self.cfg.vpn_deadband
        m_lpi = (
            F.relu(r_t4_4 - self.r_out_eq[6:10].view(1, 4, 1) - db)
            + F.relu(r_t5_4 - self.r_out_eq[10:14].view(1, 4, 1) - db)
        )
        self.v_lpi.copy_(_exp_euler_v(self.v_lpi, 1.0, -54.0, 1.60 * m_lpi, 0.0, 8.0, dt, e_exc, -74.0))
        return r_out

    def _ensure_engine_bindings(self, engine: Any) -> None:
        eid = id(engine)
        if self._engine_cache_id == eid:
            return
        self._engine_cache_id = eid
        self._r18_cache = None
        self._vpn_cache = None
        self._cg = None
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
            self._lptc_ec_gld = torch.zeros(0, dtype=torch.float32, device=self.device)
            return
        cts = getattr(engine, "cell_types", [""] * (int(lptc_idx.max()) + 1))
        sds = getattr(engine, "sides", ["L"] * (int(lptc_idx.max()) + 1))

        # Precompute retinotopic azimuth x_norm in [-1, +1] across digitless MaleCNS VS cells for anterior-pitch to roll gradient
        vs_x_norm_map: dict[int, float] = {}
        tbl = getattr(engine, "tables_np", None)
        if isinstance(tbl, Mapping) and ("hex1" in tbl) and ("hex2" in tbl):
            vs_ec_pos = [
                k for k, g in enumerate(lptc_idx.tolist())
                if "VS" in str(cts[int(g)]).upper() and not any(ch.isdigit() for ch in str(cts[int(g)]))
            ]
            if vs_ec_pos:
                vs_g = np.array([int(lptc_idx[k]) for k in vs_ec_pos], dtype=np.int64)
                h1_vs = np.asarray(tbl["hex1"][vs_g], dtype=np.float64)
                h2_vs = np.asarray(tbl["hex2"][vs_g], dtype=np.float64)
                fin_vs = np.isfinite(h1_vs) & np.isfinite(h2_vs)
                if np.any(fin_vs):
                    _, xn_vs, _ = _map_retinotopy_to_hex_xy(h1_vs, h2_vs, [sds[int(g)] for g in vs_g])
                    for k_loc, g_i in enumerate(vs_g.tolist()):
                        if fin_vs[k_loc]:
                            vs_x_norm_map[g_i] = float(xn_vs[k_loc])

        pvecs = np.zeros((len(lptc_idx), 3), dtype=np.float32)
        for k, g in enumerate(lptc_idx.tolist()):
            ct = str(cts[int(g)]).upper()
            is_r = str(sds[int(g)]).upper().startswith("R")
            s_sign = 1.0 if is_r else -1.0
            if ("LNV" not in ct) and any(tag in ct for tag in ("HS", "H1", "H2", "CH")):
                # HS (F->B preferred): Right HS excited by CCW left yaw (+Omega_z); H1/H2 (B->F) inverted!
                b2f = -1.0 if ("H1" in ct or "H2" in ct) else 1.0
                pvecs[k, 2] = s_sign * b2f
            elif "VS" in ct:
                # Krapp & Hengstenberg (Nature 1996): VS1..VS10 span anterior pitch to lateral roll [-75, +105] deg
                digits = "".join(ch for ch in ct if ch.isdigit())
                if digits:
                    vs_num = min(10, max(1, int(digits)))
                    theta_vs = math.radians(-75.0 + 20.0 * (vs_num - 1))
                elif int(g) in vs_x_norm_map:
                    theta_vs = math.radians(15.0 - 90.0 * vs_x_norm_map[int(g)])
                else:
                    theta_vs = math.radians(5.0)
                pvecs[k, 0] = s_sign * math.cos(theta_vs)  # Roll (+X)
                pvecs[k, 1] = math.sin(theta_vs)           # Pitch (+Y)
            else:
                pvecs[k, 2] = s_sign * 0.85
                pvecs[k, 0] = s_sign * 0.52
        self._lptc_ec_idx = torch.as_tensor(lptc_idx, dtype=torch.long, device=self.device)
        self._lptc_ec_pvec = torch.as_tensor(pvecs, dtype=torch.float32, device=self.device)
        if hasattr(engine, "g_ld") and isinstance(engine.g_ld, torch.Tensor):
            self._lptc_ec_gld = (
                engine.g_ld.reshape(-1).to(device=self.device, dtype=torch.float32).index_select(0, self._lptc_ec_idx)
            )
        else:
            self._lptc_ec_gld = torch.full((len(lptc_idx),), 1.70, dtype=torch.float32, device=self.device)

    def _inject_lptc_saccade_efference_copy(
        self,
        engine: Any,
        saccade_omega_ec_rad_s: Sequence[float] | None,
        oa_gain: float | torch.Tensor = 1.0,
    ) -> torch.Tensor:
        if (
            (not self.cfg.enable_diagnostic_saccade_ec)
            or saccade_omega_ec_rad_s is None
            or self._lptc_ec_idx.numel() == 0
        ):
            return self._zero_t
        om = np.asarray(saccade_omega_ec_rad_s, dtype=np.float32).reshape(-1)
        if om.size < 3 or not np.all(np.isfinite(om[:3])) or float(np.linalg.norm(om[:3])) <= 1e-4:
            return self._zero_t
        om_t = torch.as_tensor(om[:3], dtype=torch.float32, device=self.device)
        # Signed non-shunting gain-matched predictive cancellation (Kim, Fitzgerald & Maimon 2015; Kim et al. 2017):
        # dendritic current cancels visual reafference without crushing R_in so external +/-delta_omega perturbations pass!
        c_ec = torch.mv(self._lptc_ec_pvec, om_t)
        if isinstance(oa_gain, torch.Tensor):
            oa_eff: float | torch.Tensor = torch.clamp(oa_gain, min=0.75)
        else:
            oa_eff = max(0.75, float(oa_gain))
        u_ec = torch.tanh(c_ec / (2.8 * oa_eff))
        amp_pA = torch.where(u_ec >= 0.0, 52.0, 34.0)
        i_ec_pA = -(self._lptc_ec_gld / 1.70) * u_ec * amp_pA
        engine.add_external_current_pA(self._lptc_ec_idx, i_ec_pA, site="dend")
        g_inh_ec = torch.clamp(0.05 * F.relu(c_ec), 0.0, 1.2)
        engine.add_external_conductance(self._lptc_ec_idx, g_inh_nS=g_inh_ec)
        return g_inh_ec.max()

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

        # Identify peripheral lamina L1, L2, L3, Lai, Am cartridges (weighting supplemental Ort Cl- by
        # the fraction of missing R1-R6 terminals per cartridge, plus Lawf1/2 homeostatic cholinergic tone on L1)
        # AND chromatic medulla targets (Dm8a/b, Dm9, Tm5a/b/c/Y, Tm20) lacking full traced R7/R8 Ort edges!
        lam_idx = np.zeros(0, dtype=np.int64)
        lam_fcol = np.zeros(0, dtype=np.int64)
        lam_is_l1 = np.zeros(0, dtype=bool)
        lam_is_l23 = np.zeros(0, dtype=bool)
        lam_w_miss = np.zeros(0, dtype=np.float32)
        lam_lawf_base = np.zeros(0, dtype=np.float32)
        n_orphan_lam_strict = 0
        orphan_chr_idx = np.zeros(0, dtype=np.int64)
        orphan_chr_fcol = np.zeros(0, dtype=np.int64)
        orphan_chr_ch = np.zeros(0, dtype=np.int64)
        orphan_chr_is_glu = np.zeros(0, dtype=bool)
        orphan_chr_is_dm9 = np.zeros(0, dtype=bool)
        chr_w_miss = np.zeros(0, dtype=np.float32)
        n_orphan_chr_strict = 0
        if engine is not None and hasattr(engine, "tables_np"):
            t = engine.tables_np
            n = int(engine.num_neurons)
            tp = t["cell_types"].astype(str)
            sd = t["sides"].astype(str)
            lam_cand = np.where(np.isin(tp, ["L1", "L2", "L3", "Lai", "Am"]))[0]
            chr_types = ["Dm8a", "Dm8b", "Dm9", "Tm5a", "Tm5b", "Tm5c", "Tm5Y", "Tm20"]
            chr_cand = np.where(np.isin(tp, chr_types))[0]
            indptr = t["w_tri_indptr"]
            cols = t["w_tri_indices"]
            vals = t["w_tri_data"]
            if len(lam_cand) > 0:
                # Per-hemisphere proofread excitatory cascade density (Tm3/T2/LC4) sets homeostatic Lawf1/2->L1 tone
                # so asymmetric EM proofreading depth does not cause unilateral blank-frame disinhibition leak.
                cascade_ratios_l: list[float] = []
                cascade_ratios_r: list[float] = []
                for ref_ct in ("Tm3", "T2", "LC4"):
                    ids_l = np.where((tp == ref_ct) & (sd == "L"))[0]
                    ids_r = np.where((tp == ref_ct) & (sd == "R"))[0]
                    if len(ids_l) > 0 and len(ids_r) > 0:
                        wl = sum(float(vals[int(indptr[int(u)]):int(indptr[int(u) + 1])].sum()) for u in ids_l) / len(ids_l)
                        wr = sum(float(vals[int(indptr[int(u)]):int(indptr[int(u) + 1])].sum()) for u in ids_r) / len(ids_r)
                        wm = max(1e-6, 0.5 * (wl + wr))
                        cascade_ratios_l.append(wl / wm)
                        cascade_ratios_r.append(wr / wm)
                scale_l = float(np.mean(cascade_ratios_l)) ** 2.1 if cascade_ratios_l else 1.0
                scale_r = float(np.mean(cascade_ratios_r)) ** 2.1 if cascade_ratios_r else 1.0

                r16_set = set(int(x) for x in t.get("idx_R1_R6", np.zeros(0, dtype=np.int64)))
                r16_weights = np.zeros(len(lam_cand), dtype=np.float32)
                for k_i, li in enumerate(lam_cand):
                    row_ort = n + int(li)
                    r16_w = 0.0
                    for pos in range(int(indptr[row_ort]), int(indptr[row_ort + 1])):
                        if (int(cols[pos]) % n) in r16_set:
                            r16_w += float(vals[pos])
                    r16_weights[k_i] = r16_w
                    if r16_w < 0.08:
                        n_orphan_lam_strict += 1
                lam_idx = np.asarray(lam_cand, dtype=np.int64)
                o_sid, o_x, o_y = _map_retinotopy_to_hex_xy(
                    t["hex1"][lam_idx],
                    t["hex2"][lam_idx],
                    t["sides"][lam_idx],
                )
                o_d2 = (o_x[:, None] - _HEX_X_REL[None, :]) ** 2 + (o_y[:, None] - _HEX_Y_REL[None, :]) ** 2
                lam_fcol = o_sid * N_HEX_COLS + np.argmin(o_d2, axis=1).astype(np.int64)
                lam_is_l1 = tp[lam_idx] == "L1"
                lam_is_l23 = np.isin(tp[lam_idx], ["L2", "L3"])
                lam_w_miss = np.clip(1.0 - r16_weights / 1.8, 0.25, 1.0).astype(np.float32)
                lam_lawf_base = (0.275 * np.where(o_sid == 0, scale_l, scale_r)).astype(np.float32)
            if len(chr_cand) > 0:
                r78_parts = [
                    np.asarray(t.get("idx_R7", np.zeros(0, dtype=np.int64)), dtype=np.int64),
                    np.asarray(t.get("idx_R8", np.zeros(0, dtype=np.int64)), dtype=np.int64),
                ]
                r78_arr = np.unique(np.concatenate(r78_parts)) if r78_parts else np.zeros(0, dtype=np.int64)
                if len(r78_arr) == 0:
                    r78_arr = np.where(np.isin(tp, ["R7p", "R7y", "R7d", "R8p", "R8y", "R8d", "R7", "R8", "R7_unclear", "R8_unclear"]))[0]
                r78_set = set(int(x) for x in r78_arr.tolist())
                chr_orphans: list[int] = []
                chr_weights: list[float] = []
                for ci in chr_cand:
                    row_ort = n + int(ci)
                    r78_w = 0.0
                    for pos in range(int(indptr[row_ort]), int(indptr[row_ort + 1])):
                        if (int(cols[pos]) % n) in r78_set:
                            r78_w += float(vals[pos])
                    if r78_w < 0.25:
                        n_orphan_chr_strict += 1
                    chr_orphans.append(int(ci))
                    chr_weights.append(r78_w)
                if chr_orphans:
                    orphan_chr_idx = np.asarray(chr_orphans, dtype=np.int64)
                    chr_w_arr = np.asarray(chr_weights, dtype=np.float32)
                    chr_w_miss = np.clip(1.0 - chr_w_arr / 3.2, 0.25, 1.0).astype(np.float32)
                    c_sid, c_x, c_y = _map_retinotopy_to_hex_xy(
                        t["hex1"][orphan_chr_idx],
                        t["hex2"][orphan_chr_idx],
                        t["sides"][orphan_chr_idx],
                    )
                    c_d2 = (c_x[:, None] - _HEX_X_REL[None, :]) ** 2 + (c_y[:, None] - _HEX_Y_REL[None, :]) ** 2
                    orphan_chr_fcol = c_sid * N_HEX_COLS + np.argmin(c_d2, axis=1).astype(np.int64)
                    # Channel mapping: 0=R7p, 1=R7y, 2=R8p, 3=R8y, 4=pale(R7p+R8p)/2, 5=yellow(R7y+R8y)/2
                    chr_ch_list: list[int] = []
                    for ci_i, fc_i in zip(orphan_chr_idx.tolist(), orphan_chr_fcol.tolist()):
                        ct_nm = str(tp[ci_i])
                        is_y = bool(is_y_flat[fc_i])
                        if ct_nm in ("Dm8b", "Tm5b"):
                            chr_ch_list.append(0)
                        elif ct_nm in ("Dm8a", "Tm5a"):
                            chr_ch_list.append(1)
                        elif ct_nm == "Tm5c":
                            chr_ch_list.append(3)
                        elif ct_nm == "Tm20":
                            chr_ch_list.append(3 if is_y else 2)
                        else:  # Dm9, Tm5Y
                            chr_ch_list.append(5 if is_y else 4)
                    orphan_chr_ch = np.asarray(chr_ch_list, dtype=np.int64)
                    orphan_chr_is_glu = np.isin(tp[orphan_chr_idx], ["Dm8a", "Dm8b", "Dm9", "Tm5c"])
                    orphan_chr_is_dm9 = tp[orphan_chr_idx] == "Dm9"

        ch_code_t = torch.as_tensor(ch_code, dtype=torch.long, device=self.device)
        self._r18_cache = {
            "indices": torch.as_tensor(indices, dtype=torch.long, device=self.device),
            "flat_col": torch.as_tensor(flat_col, dtype=torch.long, device=self.device),
            "side_id": torch.as_tensor(side_id, dtype=torch.long, device=self.device),
            "ch_code": ch_code_t,
            "has_hb": bool(np.any(ch_code == 7)),
            "m_hb": (ch_code_t == 7),
            "orphan_lam_idx": torch.as_tensor(lam_idx, dtype=torch.long, device=self.device),
            "orphan_lam_fcol": torch.as_tensor(lam_fcol, dtype=torch.long, device=self.device),
            "orphan_is_l1": torch.as_tensor(lam_is_l1, dtype=torch.bool, device=self.device),
            "orphan_is_l23": torch.as_tensor(lam_is_l23, dtype=torch.bool, device=self.device),
            "lam_w_miss": torch.as_tensor(lam_w_miss, dtype=torch.float32, device=self.device),
            "lam_lawf_base": torch.as_tensor(lam_lawf_base, dtype=torch.float32, device=self.device),
            "n_orphan_lam_strict": int(n_orphan_lam_strict),
            "orphan_chr_idx": torch.as_tensor(orphan_chr_idx, dtype=torch.long, device=self.device),
            "orphan_chr_fcol": torch.as_tensor(orphan_chr_fcol, dtype=torch.long, device=self.device),
            "orphan_chr_ch": torch.as_tensor(orphan_chr_ch, dtype=torch.long, device=self.device),
            "orphan_chr_is_glu": torch.as_tensor(orphan_chr_is_glu, dtype=torch.bool, device=self.device),
            "orphan_chr_is_dm9": torch.as_tensor(orphan_chr_is_dm9, dtype=torch.bool, device=self.device),
            "chr_w_miss": torch.as_tensor(chr_w_miss, dtype=torch.float32, device=self.device),
            "n_orphan_chr_strict": int(n_orphan_chr_strict),
            "out_r18_ge": torch.zeros(len(indices), dtype=torch.float32, device=self.device),
            "out_r18_gk": torch.zeros(len(indices), dtype=torch.float32, device=self.device),
            "out_olam_ge": torch.zeros(len(lam_idx), dtype=torch.float32, device=self.device),
            "out_olam_gi": torch.zeros(len(lam_idx), dtype=torch.float32, device=self.device),
            "out_ochr_gi": torch.zeros(len(orphan_chr_idx), dtype=torch.float32, device=self.device),
        }

    def _build_vpn_binding(self, ret: dict[str, Any], indices: np.ndarray, engine: Any = None) -> None:
        n_vpn = len(indices)
        side_id, x_norm, y_norm = _map_retinotopy_to_hex_xy(
            ret.get("hex1", np.zeros(n_vpn)),
            ret.get("hex2", np.zeros(n_vpn)),
            ret.get("side", ["left"] * n_vpn),
        )
        raw_sub = [str(s) for s in ret.get("subtype", ["VPN"] * n_vpn)]
        eng_cts = getattr(engine, "cell_types", None) if engine is not None else None
        subtypes: list[str] = []
        for i in range(n_vpn):
            s_i = raw_sub[i]
            if (not s_i or s_i.upper() == "VPN") and eng_cts is not None and int(indices[i]) < len(eng_cts):
                cand = str(eng_cts[int(indices[i])])
                if cand:
                    s_i = cand
            subtypes.append(s_i)

        P = np.zeros((n_vpn, 2 * N_HEX_COLS), dtype=np.float32)
        P_l1_norm = np.zeros((n_vpn, 2 * N_HEX_COLS), dtype=np.float32)
        W_pos = np.zeros((n_vpn, N_OPTIC_CHANNELS), dtype=np.float32)
        W_neg = np.zeros((n_vpn, N_OPTIC_CHANNELS), dtype=np.float32)
        W_cd_pos = np.zeros((n_vpn, N_OPTIC_CHROMATIC_DRA_CHANNELS), dtype=np.float32)
        W_cd_neg = np.zeros((n_vpn, N_OPTIC_CHROMATIC_DRA_CHANNELS), dtype=np.float32)
        # Opponent color & polarization weights:
        # [0: pale_UV-Blue (Tm20-Tm5b), 1: pale_Blue-UV (Tm5b-Tm20),
        #  2: yellow_UV-Green (Tm5c-Tm5a), 3: yellow_Green-UV (Tm5a-Tm5c),
        #  4: DRA_cos2, 5: DRA_sin2]
        color_pol_w = np.zeros((n_vpn, 6), dtype=np.float32)

        is_lptc = np.zeros(n_vpn, dtype=bool)
        is_lplc2 = np.zeros(n_vpn, dtype=bool)
        is_lc4 = np.zeros(n_vpn, dtype=bool)
        is_lc6 = np.zeros(n_vpn, dtype=bool)
        is_lc9 = np.zeros(n_vpn, dtype=bool)
        is_lc16 = np.zeros(n_vpn, dtype=bool)
        is_lc15 = np.zeros(n_vpn, dtype=bool)
        is_lc18 = np.zeros(n_vpn, dtype=bool)
        is_lc11 = np.zeros(n_vpn, dtype=bool)
        is_lc12 = np.zeros(n_vpn, dtype=bool)
        is_lc31 = np.zeros(n_vpn, dtype=bool)
        is_lc10a = np.zeros(n_vpn, dtype=bool)
        is_lc10b = np.zeros(n_vpn, dtype=bool)
        is_lc10c = np.zeros(n_vpn, dtype=bool)
        is_lc10d = np.zeros(n_vpn, dtype=bool)
        is_lc10e = np.zeros(n_vpn, dtype=bool)
        is_metu_dra = np.zeros(n_vpn, dtype=bool)
        is_metu_chroma = np.zeros(n_vpn, dtype=bool)
        is_calyx_vpn = np.zeros(n_vpn, dtype=bool)

        for i in range(n_vpn):
            st = subtypes[i].upper()
            if ("LNV" not in st) and any(k in st for k in ("HS", "VS", "LPTC", "H1", "H2", "CH")):
                sigma = 0.55
                is_lptc[i] = True
            elif "LPLC2" in st:
                sigma = 0.36
                is_lplc2[i] = True
            elif _LC4_RE.match(st):
                sigma = 0.34
                is_lc4[i] = True
            elif _LC6_RE.match(st):
                sigma = 0.36
                is_lc6[i] = True
            elif _LC9_RE.match(st):
                sigma = 0.28
                is_lc9[i] = True
            elif _LC16_RE.match(st):
                sigma = 0.22
                is_lc16[i] = True
            elif _LC15_RE.match(st):
                sigma = 0.30
                is_lc15[i] = True
            elif _LC18_RE.match(st):
                sigma = 0.14
                is_lc18[i] = True
            elif _LC11_RE.match(st):
                sigma = 0.14
                is_lc11[i] = True
            elif _LC12_RE.match(st):
                sigma = 0.16
                is_lc12[i] = True
            elif _LC31_RE.match(st):
                sigma = 0.26
                is_lc31[i] = True
            elif _LC10A_RE.match(st) or _LC10_GENERIC_RE.match(st):
                sigma = 0.14
                is_lc10a[i] = True
            elif _LC10B_RE.match(st):
                sigma = 0.22
                is_lc10b[i] = True
            elif _LC10C_RE.match(st):
                sigma = 0.16
                is_lc10c[i] = True
            elif _LC10D_RE.match(st):
                sigma = 0.20
                is_lc10d[i] = True
            elif _LC10E_RE.match(st):
                sigma = 0.30
                is_lc10e[i] = True
            elif "LPLC" in st:
                sigma = 0.38
            elif any(k in st for k in ("METU", "TUBU")):
                sigma = 0.22
            elif st.startswith(_CALYX_UV_VPN_PREFIXES) or st.startswith(_CALYX_GRN_VPN_PREFIXES):
                sigma = 0.40
                is_calyx_vpn[i] = True
            else:
                sigma = 0.25

            d2 = (_HEX_X_REL - x_norm[i]) ** 2 + (_HEX_Y_REL - y_norm[i]) ** 2
            w_spatial = np.exp(-0.5 * d2 / (sigma * sigma)).astype(np.float32)
            w_spatial /= max(float(w_spatial.sum()), 1e-8)
            s_off = int(side_id[i]) * N_HEX_COLS
            P[i, s_off : s_off + N_HEX_COLS] = w_spatial
            P_l1_norm[i, s_off : s_off + N_HEX_COLS] = w_spatial

            is_ded_lc = bool(
                is_lplc2[i] or is_lc4[i] or is_lc6[i] or is_lc9[i] or is_lc16[i] or is_lc15[i]
                or is_lc18[i] or is_lc11[i] or is_lc12[i] or is_lc31[i]
                or is_lc10a[i] or is_lc10b[i] or is_lc10c[i] or is_lc10d[i] or is_lc10e[i]
            )
            if is_ded_lc:
                W_pos[i, :] = 0.0
                W_neg[i, :] = 0.0
            elif "LPLC" in st:
                W_pos[i, [0, 1, 2, 3, 5]] = [0.22, 0.20, 0.30, 0.32, 0.38]
                W_pos[i, [6, 7, 8, 9, 10, 11, 12, 13]] = 0.18
            elif ("LNV" not in st) and any(k in st for k in ("HS", "LPC1", "LLPC1", "T4A", "T5A")):
                W_pos[i, [6, 10]] = [1.0, 1.0]
                W_neg[i, [7, 11]] = [1.0, 1.0]
            elif any(k in st for k in ("H1", "H2", "LLPC2", "T4B", "T5B")):
                W_pos[i, [7, 11]] = [1.0, 1.0]
                W_neg[i, [6, 10]] = [1.0, 1.0]
            elif any(k in st for k in ("VS", "LLPC3", "T4D", "T5D")):
                W_pos[i, [9, 13]] = [1.0, 1.0]
                W_neg[i, [8, 12]] = [1.0, 1.0]
            elif any(k in st for k in ("T4C", "T5C")):
                W_pos[i, [8, 12]] = [1.0, 1.0]
                W_neg[i, [9, 13]] = [1.0, 1.0]
            elif "LPTC" in st or "T4" in st or "T5" in st:
                W_pos[i, [6, 9, 10, 13]] = 0.50
                W_neg[i, [7, 8, 11, 12]] = 0.50
            elif _METU1_RE.match(st):
                # Channel 1: MeTu1 -> TuBu08 -> ER4d (achromatic landmark / azimuth, zero DRA polarization!)
                W_pos[i, [0, 1, 3, 4]] = [0.30, 0.28, 0.25, 0.35]
            elif _METU2_RE.match(st):
                # Channel 2: MeTu2a/2b -> TuBu01/06 -> ER4m/ER5 (dedicated DRA skylight polarization!)
                is_metu_dra[i] = True
                W_pos[i, [0, 1, 4]] = [0.10, 0.10, 0.12]
                psi_pref = math.atan2(float(y_norm[i]), float(x_norm[i])) + 0.5 * math.pi
                color_pol_w[i, 0] = 0.10
                color_pol_w[i, 2] = 0.10
                color_pol_w[i, 4] = 1.35 * math.cos(2.0 * psi_pref)
                color_pol_w[i, 5] = 1.35 * math.sin(2.0 * psi_pref)
            elif _METU3A_RE.match(st):
                # Channel 3a: MeTu3a -> TuBu07 (dorsal UV + DRA skylight polarization!)
                is_metu_dra[i] = True
                W_pos[i, [0, 1, 4]] = [0.15, 0.14, 0.18]
                psi_pref = math.atan2(float(y_norm[i]), float(x_norm[i])) + 0.5 * math.pi
                color_pol_w[i, 0] = 0.35
                color_pol_w[i, 2] = 0.35
                color_pol_w[i, 3] = -0.25
                color_pol_w[i, 4] = 0.90 * math.cos(2.0 * psi_pref)
                color_pol_w[i, 5] = 0.90 * math.sin(2.0 * psi_pref)
            elif _METU3_RE.match(st):
                # Channel 3b/3c: MeTu3b/3c -> TuBu07/09/10 -> ER3w/ER2 (chromatic UV-Green sky, zero DRA pol!)
                is_metu_chroma[i] = True
                W_pos[i, [0, 1, 4]] = [0.16, 0.15, 0.18]
                color_pol_w[i, 0] = 0.35
                color_pol_w[i, 2] = 0.95
                color_pol_w[i, 3] = -0.60
            elif _METU4_RE.match(st):
                # Channel 4: MeTu4a-f -> TuBu02/03/04/05 -> ER3a/m/d/p (ventral/wide luminance + motion, zero DRA pol!)
                W_pos[i, [0, 1, 4]] = [0.26, 0.24, 0.28]
                W_pos[i, [6, 7, 8, 9, 10, 11, 12, 13]] = 0.14
                if "METU4D" in st or "METU4F" in st:
                    color_pol_w[i, 3] = 0.35
            elif "TUBU" in st:
                W_pos[i, [0, 1, 4]] = [0.20, 0.18, 0.22]
                if _TUBU_DRA_RE.match(st):
                    is_metu_dra[i] = True
                    psi_pref = math.atan2(float(y_norm[i]), float(x_norm[i])) + 0.5 * math.pi
                    color_pol_w[i, 0] = 0.12
                    color_pol_w[i, 2] = 0.13
                    color_pol_w[i, 4] = 1.15 * math.cos(2.0 * psi_pref)
                    color_pol_w[i, 5] = 1.15 * math.sin(2.0 * psi_pref)
                else:
                    color_pol_w[i, 0] = 0.15
                    color_pol_w[i, 2] = 0.35
                    color_pol_w[i, 3] = -0.20
            elif "METU" in st:
                # Unclassified generic MeTu fallback: achromatic + sky UV (zero DRA pol bleed!)
                W_pos[i, [0, 1, 4]] = [0.22, 0.20, 0.25]
                color_pol_w[i, 0] = 0.20
                color_pol_w[i, 2] = 0.40
                color_pol_w[i, 3] = -0.25
            elif is_calyx_vpn[i]:
                # Visual accessory calyx VPNs onto KCg-d / KCab-p (Vogt et al. eLife 2016: brightness + color opponency)
                W_pos[i, [0, 1, 2, 3, 4]] = [0.22, 0.20, 0.22, 0.22, 0.25]
                if st.startswith(_CALYX_UV_VPN_PREFIXES):
                    color_pol_w[i, 0] = 0.25
                    color_pol_w[i, 2] = 0.70
                    color_pol_w[i, 3] = -0.40
                else:
                    color_pol_w[i, 0] = -0.15
                    color_pol_w[i, 2] = -0.35
                    color_pol_w[i, 3] = 0.90
            else:
                W_pos[i, [0, 1, 2, 3, 5]] = [0.28, 0.25, 0.28, 0.28, 0.22]
                W_pos[i, [6, 7, 8, 9, 10, 11, 12, 13]] = 0.08

        is_dedicated_lc = (
            is_lplc2 | is_lc4 | is_lc6 | is_lc9 | is_lc16 | is_lc15 | is_lc18 | is_lc11 | is_lc12 | is_lc31
            | is_lc10a | is_lc10b | is_lc10c | is_lc10d | is_lc10e
        )
        # Preserve small-object compatibility mask alias
        is_small_obj = is_lc11 | is_lc10a | is_lc10b | is_lc10c | is_lc10d | is_lc10e

        # Overlay MaleCNS EM receptive fields onto P_l1_norm (all VPNs) & W_pos/W_neg (non-dedicated VPNs)
        bids = ret.get("body_ids")
        if bids is None and engine is not None and hasattr(engine, "body_ids"):
            bids = engine.body_ids[indices]
        if bids is not None:
            eng_data_dir = getattr(getattr(engine, "config", None), "data_dir", None)
            em_map = _load_or_build_malecns_em_vpn_14ch(data_dir=eng_data_dir)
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
                        if not is_dedicated_lc[i]:
                            P[i] = P_em[r_em].toarray().ravel()
                            if is_lptc[i]:
                                # Preserve clean cardinal T4/T5 & LPi opponent weights on HS/H1/H2/VS (no horizontal bleed onto VS)
                                pass
                            else:
                                Wp_row = Wp_em[r_em]
                                Wn_row = Wn_em[r_em]
                                W_pos[i] = Wp_row[:N_OPTIC_CHANNELS_BASE]
                                W_neg[i] = Wn_row[:N_OPTIC_CHANNELS_BASE]
                                if Wp_row.shape[0] >= N_OPTIC_CHANNELS_EM:
                                    Wp_cd = Wp_row[N_OPTIC_CHANNELS_BASE:N_OPTIC_CHANNELS_EM]
                                    Wn_cd = Wn_row[N_OPTIC_CHANNELS_BASE:N_OPTIC_CHANNELS_EM]
                                    W_cd_pos[i] = Wp_cd
                                    W_cd_neg[i] = Wn_cd
                                    if is_metu_dra[i] or is_metu_chroma[i] or is_calyx_vpn[i]:
                                        # Clear duplicate synthetic weights where EM chromatic/DRA edges supply them directly
                                        chr_mass = float(
                                            np.abs(Wp_cd[[0, 1, 2, 3, 4, 5, 6, 9, 10, 12, 13]]).sum()
                                            + np.abs(Wn_cd[[0, 1, 2, 3, 4, 5, 6, 9, 10, 12, 13]]).sum()
                                        )
                                        dra_mass = float(
                                            np.abs(Wp_cd[[7, 8, 11, 14]]).sum()
                                            + np.abs(Wn_cd[[7, 8, 11, 14]]).sum()
                                        )
                                        if chr_mass > 1e-4:
                                            color_pol_w[i, 0:4] = 0.0
                                        if dra_mass > 1e-4:
                                            color_pol_w[i, 4:6] = 0.0

        # Build dedicated Dm-DRA1 dorsal-rim projection matrix for DRA-pathway VPNs (MeTu2a/2b/3a -> TuBu01/06/07)
        # so MeTu2b cells whose medulla arbor sits slightly ventral to y=0.65 still receive pure is_dra_col signals!
        P_dra = P_l1_norm.copy()
        dra_col_mask = (_IS_DRA_COL > 0.5).astype(np.float32)
        for i in np.flatnonzero(is_metu_dra).tolist():
            s_off = int(side_id[i]) * N_HEX_COLS
            w_row = P_l1_norm[i, s_off : s_off + N_HEX_COLS]
            dra_mass = float((w_row * dra_col_mask).sum())
            if dra_mass < 0.25:
                cx_i = float((w_row * _HEX_X_REL).sum() / max(float(w_row.sum()), 1e-6)) if float(w_row.sum()) > 1e-5 else float(x_norm[i])
                d2_dra = (_HEX_X_REL - cx_i) ** 2 + (_HEX_Y_REL - 0.82) ** 2
                w_dra = np.exp(-0.5 * d2_dra / (0.28 * 0.28)).astype(np.float32) * dra_col_mask
                s_dra = float(w_dra.sum())
                if s_dra > 1e-8:
                    P_dra[i, :] = 0.0
                    P_dra[i, s_off : s_off + N_HEX_COLS] = w_dra / s_dra
            else:
                w_dra = w_row * dra_col_mask
                P_dra[i, :] = 0.0
                P_dra[i, s_off : s_off + N_HEX_COLS] = w_dra / max(dra_mass, 1e-8)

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

        # Circadian HBeyelet binding (preferred when rescued in full_malecns / fast_75k) + minimal
        # s-LNv-only dawn fallback when HBeyelet is absent (never inhibit l-LNv: l-LNv is light/CRY excited!)
        hb_idx = np.asarray(engine.resolve_indices("HBeyelet"), dtype=np.int64) if engine is not None else np.zeros(0, dtype=np.int64)
        hb_side = np.zeros(len(hb_idx), dtype=np.int64)
        if engine is not None and len(hb_idx) > 0:
            sds_hb = getattr(engine, "sides", None)
            hb_side = np.array(
                [1 if (sds_hb is not None and int(g) < len(sds_hb) and str(sds_hb[int(g)]).upper().startswith("R")) else 0 for g in hb_idx],
                dtype=np.int64,
            )
        slnv_idx = np.asarray(engine.resolve_indices("s-LNv"), dtype=np.int64) if engine is not None else np.zeros(0, dtype=np.int64)

        # Internal pC1 courtship arousal population for task-agnostic LC10a arousal gating (Hindmarsh Sten 2021)
        pc1_idx = np.asarray(engine.resolve_indices("pC1"), dtype=np.int64) if engine is not None else np.zeros(0, dtype=np.int64)

        # Optional direct DRA polarization fallback onto TuBu01 when MeTu2a/2b are sparse/pruned in minimal presets
        vpn_set = set(int(x) for x in indices.tolist())
        tubu01_fb_idx = np.zeros(0, dtype=np.int64)
        tubu01_fb_side = np.zeros(0, dtype=np.int64)
        tubu01_fb_c2 = np.zeros(0, dtype=np.float32)
        tubu01_fb_s2 = np.zeros(0, dtype=np.float32)
        if engine is not None and int(np.sum(is_metu_dra)) < 4:
            cand_tb = np.asarray(engine.resolve_indices("TuBu01"), dtype=np.int64)
            cand_tb = np.array([int(x) for x in cand_tb if int(x) not in vpn_set], dtype=np.int64)
            if len(cand_tb) > 0:
                tubu01_fb_idx = cand_tb
                sds_e = getattr(engine, "sides", None)
                tubu01_fb_side = np.array(
                    [1 if (sds_e is not None and int(g) < len(sds_e) and str(sds_e[int(g)]).upper().startswith("R")) else 0 for g in cand_tb],
                    dtype=np.int64,
                )
                phis = np.linspace(0.0, math.pi, len(cand_tb), endpoint=False, dtype=np.float32)
                tubu01_fb_c2 = np.cos(2.0 * phis).astype(np.float32)
                tubu01_fb_s2 = np.sin(2.0 * phis).astype(np.float32)

        # Visual accessory calyx VPNs outside idx_VPN (e.g. aMe12 / MeVP41); PLP095 is driven purely via VPN -> PLP095 CSR synapses.
        calyx_extra_list: list[int] = []
        calyx_extra_side_list: list[int] = []
        calyx_extra_uv_list: list[float] = []
        if engine is not None:
            sds_e = getattr(engine, "sides", None)
            seen_extra: set[int] = set()
            for cname in _CALYX_ALL_VPN_NAMES:
                c_idx = np.asarray(engine.resolve_indices(cname), dtype=np.int64)
                is_uv_pref = cname.upper().startswith(_CALYX_UV_VPN_PREFIXES)
                for g in c_idx.tolist():
                    gi = int(g)
                    if gi not in vpn_set and gi not in seen_extra:
                        seen_extra.add(gi)
                        calyx_extra_list.append(gi)
                        is_r = (sds_e is not None and gi < len(sds_e) and str(sds_e[gi]).upper().startswith("R"))
                        calyx_extra_side_list.append(1 if is_r else 0)
                        calyx_extra_uv_list.append(1.0 if is_uv_pref else -1.0)

        # Peak-normalized dendritic subunit matrix `P_sub` (peak column = 1.0) so 1-2 ommatidium hot-spots aren't diluted!
        p_row_max = np.maximum(P_l1_norm.max(axis=1, keepdims=True), 1e-6)
        P_sub = (P_l1_norm / p_row_max).astype(np.float32)

        dev = self.device
        P_l1_t = torch.as_tensor(P_l1_norm, dtype=torch.float32, device=dev)
        P_sub_t = torch.as_tensor(P_sub, dtype=torch.float32, device=dev)

        def _pack_rows(mask_np: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            rows_np = np.flatnonzero(mask_np).astype(np.int64)
            rows_t = torch.as_tensor(rows_np, dtype=torch.long, device=dev)
            if len(rows_np) == 0:
                z = torch.zeros((0, 2 * N_HEX_COLS), dtype=torch.float32, device=dev)
                return rows_t, z, z
            return rows_t, P_l1_t.index_select(0, rows_t), P_sub_t.index_select(0, rows_t)

        # Precompute preferred azimuthal tuning vectors (cos phi, sin phi) on chromatic MeTu3b/3c skylight compass cells
        metu_chroma_rows = np.flatnonzero(is_metu_chroma).astype(np.int64)
        metu_chroma_cos = np.zeros(len(metu_chroma_rows), dtype=np.float32)
        metu_chroma_sin = np.zeros(len(metu_chroma_rows), dtype=np.float32)
        az_flat = self._ommatidia_az_rad_np.reshape(-1)
        for k_mc, r_i in enumerate(metu_chroma_rows.tolist()):
            w_row = P_l1_norm[r_i]
            if float(w_row.sum()) > 1e-5:
                c_m = float((w_row * np.cos(az_flat)).sum())
                s_m = float((w_row * np.sin(az_flat)).sum())
                n_m = max(math.hypot(c_m, s_m), 1e-6)
                metu_chroma_cos[k_mc] = c_m / n_m
                metu_chroma_sin[k_mc] = s_m / n_m
            else:
                phi_fb = (0.5 * math.pi * (-1.0 if int(side_id[r_i]) == 0 else 1.0)) * (1.0 - 0.5 * float(x_norm[r_i]))
                metu_chroma_cos[k_mc] = math.cos(phi_fb)
                metu_chroma_sin[k_mc] = math.sin(phi_fb)

        lc6_rows, P_l1_lc6, _ = _pack_rows(is_lc6)
        lc9_rows, P_l1_lc9, _ = _pack_rows(is_lc9)
        lc16_rows, P_l1_lc16, _ = _pack_rows(is_lc16)
        lc15_rows, P_l1_lc15, P_sub_lc15 = _pack_rows(is_lc15)
        lc18_rows, P_l1_lc18, P_sub_lc18 = _pack_rows(is_lc18)
        lc11_rows, P_l1_lc11, P_sub_lc11 = _pack_rows(is_lc11)
        lc12_rows, P_l1_lc12, P_sub_lc12 = _pack_rows(is_lc12)
        lc31_rows, P_l1_lc31, _ = _pack_rows(is_lc31)
        lc10a_rows, P_l1_lc10a, P_sub_lc10a = _pack_rows(is_lc10a)
        lc10b_rows, P_l1_lc10b, P_sub_lc10b = _pack_rows(is_lc10b)
        lc10c_rows, P_l1_lc10c, P_sub_lc10c = _pack_rows(is_lc10c)
        lc10d_rows, P_l1_lc10d, P_sub_lc10d = _pack_rows(is_lc10d)
        lc10e_rows, P_l1_lc10e, P_sub_lc10e = _pack_rows(is_lc10e)

        # Compact LPTC matrices for 3-level LPi GluCla opponent filtering & optional binocular HS flow metrics
        # Use L1-normalized EM receptive fields (row sum == 1.0) so wide-field gratings do not overload [Cl-]_i
        lptc_rows_np = np.flatnonzero(is_lptc).astype(np.int64)
        W_lpi_all = (0.5 * (W_neg[:, 6:10] + W_neg[:, 10:14])).astype(np.float32)
        P_lptc_np = P_l1_norm[lptc_rows_np] if len(lptc_rows_np) > 0 else np.zeros((0, 2 * N_HEX_COLS), dtype=np.float32)
        W_pos_lptc_mot_np = (
            W_pos[lptc_rows_np, 6:14] if len(lptc_rows_np) > 0 else np.zeros((0, 8), dtype=np.float32)
        )
        W_lpi_lptc_np = (
            W_lpi_all[lptc_rows_np] if len(lptc_rows_np) > 0 else np.zeros((0, 4), dtype=np.float32)
        )
        hs_l_list = [int(indices[i]) for i in range(n_vpn) if subtypes[i].upper() in ("HSN", "HSE", "HSS") and int(side_id[i]) == 0]
        hs_r_list = [int(indices[i]) for i in range(n_vpn) if subtypes[i].upper() in ("HSN", "HSE", "HSS") and int(side_id[i]) == 1]
        hs_l_idx_t = torch.as_tensor(hs_l_list, dtype=torch.long, device=dev)
        hs_r_idx_t = torch.as_tensor(hs_r_list, dtype=torch.long, device=dev)
        if engine is not None and hasattr(engine, "e_l") and isinstance(engine.e_l, torch.Tensor):
            e_l_1d = engine.e_l.reshape(-1).to(device=dev, dtype=torch.float32)
            hs_l_el_t = e_l_1d.index_select(0, hs_l_idx_t) if hs_l_idx_t.numel() > 0 else torch.zeros(0, dtype=torch.float32, device=dev)
            hs_r_el_t = e_l_1d.index_select(0, hs_r_idx_t) if hs_r_idx_t.numel() > 0 else torch.zeros(0, dtype=torch.float32, device=dev)
        else:
            hs_l_el_t = torch.full((len(hs_l_list),), -55.0, dtype=torch.float32, device=dev)
            hs_r_el_t = torch.full((len(hs_r_list),), -55.0, dtype=torch.float32, device=dev)

        self._vpn_cache = {
            "indices": torch.as_tensor(indices, dtype=torch.long, device=dev),
            "P": torch.as_tensor(P, dtype=torch.float32, device=dev),
            "P_l1": P_l1_t,
            "P_dra": torch.as_tensor(P_dra, dtype=torch.float32, device=dev),
            "P_sub": P_sub_t,
            "W_pos": torch.as_tensor(W_pos, dtype=torch.float32, device=dev),
            "W_neg": torch.as_tensor(W_neg, dtype=torch.float32, device=dev),
            "W_cd_pos": torch.as_tensor(W_cd_pos, dtype=torch.float32, device=dev),
            "W_cd_neg": torch.as_tensor(W_cd_neg, dtype=torch.float32, device=dev),
            "lptc_rows": torch.as_tensor(lptc_rows_np, dtype=torch.long, device=dev),
            "P_lptc": torch.as_tensor(P_lptc_np, dtype=torch.float32, device=dev),
            "W_pos_lptc_mot": torch.as_tensor(W_pos_lptc_mot_np, dtype=torch.float32, device=dev),
            "W_lpi_lptc": torch.as_tensor(W_lpi_lptc_np, dtype=torch.float32, device=dev),
            "hs_l_idx": hs_l_idx_t,
            "hs_r_idx": hs_r_idx_t,
            "hs_l_el": hs_l_el_t,
            "hs_r_el": hs_r_el_t,
            "color_pol_w": torch.as_tensor(color_pol_w, dtype=torch.float32, device=dev),
            "metu_chroma_rows": torch.as_tensor(metu_chroma_rows, dtype=torch.long, device=dev),
            "metu_chroma_cos": torch.as_tensor(metu_chroma_cos, dtype=torch.float32, device=dev),
            "metu_chroma_sin": torch.as_tensor(metu_chroma_sin, dtype=torch.float32, device=dev),
            "is_small_obj": torch.as_tensor(is_small_obj, dtype=torch.bool, device=dev),
            "is_lptc": torch.as_tensor(is_lptc, dtype=torch.bool, device=dev),
            "is_lplc2": torch.as_tensor(is_lplc2, dtype=torch.bool, device=dev),
            "is_lc4": torch.as_tensor(is_lc4, dtype=torch.bool, device=dev),
            "is_calyx_vpn": torch.as_tensor(is_calyx_vpn, dtype=torch.bool, device=dev),
            "lplc2_rows": torch.as_tensor(lplc2_rows, dtype=torch.long, device=dev),
            "P_arms_lplc2": torch.as_tensor(P_arms_lplc2, dtype=torch.float32, device=dev),
            "P_outer_lplc2": torch.as_tensor(P_outer_lplc2, dtype=torch.float32, device=dev),
            "lc4_rows": torch.as_tensor(lc4_rows, dtype=torch.long, device=dev),
            "P_lc4": torch.as_tensor(P_lc4, dtype=torch.float32, device=dev),
            "P_lc4_wide": torch.as_tensor(P_lc4_wide, dtype=torch.float32, device=dev),
            "lc6_rows": lc6_rows, "P_l1_lc6": P_l1_lc6,
            "lc9_rows": lc9_rows, "P_l1_lc9": P_l1_lc9,
            "lc16_rows": lc16_rows, "P_l1_lc16": P_l1_lc16,
            "lc15_rows": lc15_rows, "P_l1_lc15": P_l1_lc15, "P_sub_lc15": P_sub_lc15,
            "lc18_rows": lc18_rows, "P_l1_lc18": P_l1_lc18, "P_sub_lc18": P_sub_lc18,
            "lc11_rows": lc11_rows, "P_l1_lc11": P_l1_lc11, "P_sub_lc11": P_sub_lc11,
            "P_veto_lc11": (0.55 * P_l1_lc11 + 0.45 * P_sub_lc11).contiguous(),
            "lc12_rows": lc12_rows, "P_l1_lc12": P_l1_lc12, "P_sub_lc12": P_sub_lc12,
            "lc31_rows": lc31_rows, "P_l1_lc31": P_l1_lc31,
            "lc10a_rows": lc10a_rows, "P_l1_lc10a": P_l1_lc10a, "P_sub_lc10a": P_sub_lc10a,
            "lc10b_rows": lc10b_rows, "P_l1_lc10b": P_l1_lc10b, "P_sub_lc10b": P_sub_lc10b,
            "lc10c_rows": lc10c_rows, "P_l1_lc10c": P_l1_lc10c, "P_sub_lc10c": P_sub_lc10c,
            "lc10d_rows": lc10d_rows, "P_l1_lc10d": P_l1_lc10d, "P_sub_lc10d": P_sub_lc10d,
            "lc10e_rows": lc10e_rows, "P_l1_lc10e": P_l1_lc10e, "P_sub_lc10e": P_sub_lc10e,
            "pc1_idx": torch.as_tensor(pc1_idx, dtype=torch.long, device=dev),
            "tubu01_fb_idx": torch.as_tensor(tubu01_fb_idx, dtype=torch.long, device=dev),
            "tubu01_fb_side": torch.as_tensor(tubu01_fb_side, dtype=torch.long, device=dev),
            "tubu01_fb_c2": torch.as_tensor(tubu01_fb_c2, dtype=torch.float32, device=dev),
            "tubu01_fb_s2": torch.as_tensor(tubu01_fb_s2, dtype=torch.float32, device=dev),
            "calyx_extra_idx": torch.as_tensor(calyx_extra_list, dtype=torch.long, device=dev),
            "calyx_extra_side": torch.as_tensor(calyx_extra_side_list, dtype=torch.long, device=dev),
            "calyx_extra_uv": torch.as_tensor(calyx_extra_uv_list, dtype=torch.float32, device=dev),
            "hb_idx": torch.as_tensor(hb_idx, dtype=torch.long, device=dev),
            "hb_side": torch.as_tensor(hb_side, dtype=torch.long, device=dev),
            "slnv_idx": torch.as_tensor(slnv_idx, dtype=torch.long, device=dev),
            "out_vpn_ge": torch.zeros(len(indices), dtype=torch.float32, device=dev),
            "out_vpn_gi": torch.zeros(len(indices), dtype=torch.float32, device=dev),
            "out_vpn_gglucl": torch.zeros(len(indices), dtype=torch.float32, device=dev),
            "out_tubu_ge": torch.zeros(len(tubu01_fb_idx), dtype=torch.float32, device=dev),
            "out_tubu_gi": torch.zeros(len(tubu01_fb_idx), dtype=torch.float32, device=dev),
            "out_calyx_ge": torch.zeros(len(calyx_extra_list), dtype=torch.float32, device=dev),
            "out_calyx_gi": torch.zeros(len(calyx_extra_list), dtype=torch.float32, device=dev),
            "out_hb_ge": torch.zeros(len(hb_idx), dtype=torch.float32, device=dev),
            "out_slnv_ge": torch.zeros(len(slnv_idx), dtype=torch.float32, device=dev),
        }

    @torch.no_grad()
    def _run_vision_cascade_core(self) -> None:
        """Deterministic, zero-RNG, CUDA-Graph-safe photoreceptor + optic-lobe + VPN conductance cascade.

        Reads live inputs exclusively from preallocated static buffers (`_cg_k_abs`, `_cg_tremor`,
        `_cg_k_abs_c`, `_cg_chroma6`, `_cg_scalars`) and writes conductances exclusively into
        static `out_*` buffers inside `_r18_cache` / `_vpn_cache`.
        """
        sg = self._cg_scalars[0]
        oa_gain_t = self._cg_scalars[1]
        p_glucl = self._cg_scalars[2]
        p_rdl = self._cg_scalars[3]
        pc1_has_sp = self._cg_scalars[5]
        pc1_hz = self._cg_scalars[6]
        p1_ext_max = self._cg_scalars[7]

        self._cg_r_adapt_uninit.copy_(self.r_hist_adapt.max() < 1e-7)
        r_hist = self._advance_photoreceptors_from_absorptions_1ms(
            self._cg_k_abs,
            self._cg_tremor,
            self._cg_k_abs_c,
            self._cg_chroma6,
        )

        # --- Route A: Native `full_malecns` R1-R8 + HBeyelet + Peripheral Lamina Cartridge Predictive Coding ---
        if self._routing_mode == "r18" and self._r18_cache is not None:
            cache = self._r18_cache
            fcol = cache["flat_col"]
            ch = cache["ch_code"]
            sc = self.cfg.r18_g_scale

            r_c6_now = _sig(self.v_r_c, -45.0, 6.0)
            r_adapt_uninit = self._cg_r_adapt_uninit
            self.r_hist_adapt.copy_(torch.where(r_adapt_uninit, r_hist, self.r_hist_adapt))
            self.r_c6_adapt.copy_(torch.where(r_adapt_uninit, r_c6_now, self.r_c6_adapt))

            r_surr = r_hist @ self.W_lai.t()
            dr_t = r_hist - self.r_hist_adapt
            dr_eye_pos = F.relu(dr_t.mean(dim=1, keepdim=True))
            dr_eye_neg = F.relu(-dr_t.mean(dim=1, keepdim=True))

            sp_on = F.relu(r_hist - r_surr - 0.036)
            sp_spot_off = F.relu(r_surr - 1.45 * r_hist - 0.060)
            tm_on = F.relu(dr_t - dr_eye_pos - 0.038)
            on_c = (1.65 * sp_on + 0.90 * tm_on).reshape(-1)

            tm_off = F.relu(-dr_t - dr_eye_neg - 0.032)
            sp_off = F.relu(r_surr - r_hist - 0.050)
            off_c = (2.85 * tm_off + 0.06 * sp_off).reshape(-1)

            c6_surr = torch.einsum("ecd,kc->ekd", r_c6_now, self.W_dm9)
            dc6_t = r_c6_now - self.r_c6_adapt
            dc6_eye_pos = F.relu(dc6_t.mean(dim=1, keepdim=True))
            dc6_eye_neg = F.relu(-dc6_t.mean(dim=1, keepdim=True))
            c6_on = (
                1.40 * F.relu(r_c6_now - c6_surr - 0.034)
                + 0.95 * F.relu(dc6_t - dc6_eye_pos - 0.036)
            ).reshape(2 * N_HEX_COLS, 6)

            g_k_16 = self.last_g_k_r16.reshape(-1)
            g_k_c6 = self.last_g_k_c6.reshape(2 * N_HEX_COLS, 6)
            g_exc = torch.where(ch == 0, 4.2 * on_c[fcol], torch.zeros_like(fcol, dtype=torch.float32))
            g_k_out = torch.where(ch == 0, g_k_16[fcol], torch.zeros_like(fcol, dtype=torch.float32))
            for code_i in range(1, 7):
                m_c = ch == code_i
                g_exc = torch.where(m_c, 24.0 * c6_on[fcol, code_i - 1], g_exc)
                g_k_out = torch.where(m_c, 0.20 * g_k_c6[fcol, code_i - 1], g_k_out)

            g_exc_cap = torch.where(ch == 0, torch.full_like(g_exc, 4.5), torch.full_like(g_exc, 18.0))
            g_exc = torch.minimum(torch.clamp(g_exc * sc * sg, min=0.0), g_exc_cap)
            if cache["has_hb"]:
                hb_g = 1.85 * self.hb_irrad_lp.index_select(0, cache["side_id"])
                g_exc = torch.where(cache["m_hb"], hb_g, g_exc)
            g_k_out = torch.clamp(g_k_out * (0.85 * sc), 0.0, 6.0)
            cache["out_r18_ge"].copy_(g_exc)
            cache["out_r18_gk"].copy_(g_k_out)

            o_idx = cache["orphan_lam_idx"]
            init_mult = torch.where(r_adapt_uninit, 3.8, 1.0)
            if o_idx.numel() > 0:
                o_fcol = cache["orphan_lam_fcol"]
                on_l = on_c.index_select(0, o_fcol)
                off_l = off_c.index_select(0, o_fcol)
                spot_off_l = sp_spot_off.reshape(-1).index_select(0, o_fcol)
                tm_on_l = tm_on.reshape(-1).index_select(0, o_fcol)
                w_miss = cache["lam_w_miss"]

                ge_l1 = (init_mult * 0.30 * cache["lam_lawf_base"]) * torch.clamp(1.0 - 8.5 * on_l, 0.0, 1.0)
                gi_l1 = (3.00 * self.cfg.orphan_lamina_ort_ns) * w_miss * on_l

                ge_l23 = 5.20 * off_l + 5.50 * spot_off_l
                gi_l23 = torch.clamp(
                    0.12 + 0.65 * w_miss * tm_on_l - 0.12 * torch.clamp(6.0 * (off_l + spot_off_l), 0.0, 1.0),
                    min=0.0,
                )

                is_l1 = cache["orphan_is_l1"]
                is_l23 = cache["orphan_is_l23"]
                o_ge = torch.where(is_l1, ge_l1, torch.where(is_l23, ge_l23, torch.zeros_like(on_l))) * sg
                o_gi = torch.clamp(torch.where(is_l1, gi_l1, gi_l23), 0.0, 12.0)
                cache["out_olam_ge"].copy_(o_ge)
                cache["out_olam_gi"].copy_(o_gi)

            oc_idx = cache["orphan_chr_idx"]
            if oc_idx.numel() > 0:
                c6_on_6 = torch.cat([
                    c6_on[:, 0:4],
                    (0.5 * (c6_on[:, 0] + c6_on[:, 2])).unsqueeze(-1),
                    (0.5 * (c6_on[:, 1] + c6_on[:, 3])).unsqueeze(-1),
                ], dim=-1)
                c6_off = (
                    0.95 * F.relu(-dc6_t - dc6_eye_neg - 0.034)
                    + 0.20 * F.relu(c6_surr - r_c6_now - 0.048)
                ).reshape(2 * N_HEX_COLS, 6)
                c6_off_6 = torch.cat([
                    c6_off[:, 0:4],
                    (0.5 * (c6_off[:, 0] + c6_off[:, 2])).unsqueeze(-1),
                    (0.5 * (c6_off[:, 1] + c6_off[:, 3])).unsqueeze(-1),
                ], dim=-1)
                oc_fcol = cache["orphan_chr_fcol"]
                oc_ch = cache["orphan_chr_ch"]
                oc_on = c6_on_6[oc_fcol, oc_ch]
                oc_off = c6_off_6[oc_fcol, oc_ch]
                w_miss_c = cache["chr_w_miss"]
                oc_gi = torch.where(
                    cache["orphan_chr_is_dm9"],
                    (0.22 + 40.0 * oc_on) * w_miss_c,
                    torch.where(
                        cache["orphan_chr_is_glu"],
                        5.00 * oc_on * w_miss_c,
                        w_miss_c * torch.clamp(init_mult * 0.28 - 0.26 * torch.clamp(6.0 * (oc_on + oc_off), 0.0, 1.0), min=0.0),
                    ),
                )
                cache["out_ochr_gi"].copy_(torch.clamp(oc_gi, 0.0, 12.0))
            return

        # --- Route B: Fast Causal Optic Lobe + Expanded LC / AOTU (MeTu1-4) / Calyx -> VPN Projection ---
        r_out = self._step_optic_lobe_1ms(r_hist, oa_gain=oa_gain_t)
        if self._vpn_cache is None or self._vpn_cache["indices"].numel() == 0:
            return

        cache = self._vpn_cache
        delta_r = r_out - self.r_out_eq.view(1, 1, -1)
        db = self.cfg.vpn_deadband
        dr_pos_col = F.relu(delta_r - db).reshape(2 * N_HEX_COLS, N_OPTIC_CHANNELS)
        dr_pos_3d = dr_pos_col.view(2, N_HEX_COLS, N_OPTIC_CHANNELS)
        dr_pool = cache["P"] @ dr_pos_col

        r_on_off_sub = F.relu(delta_r[:, :, 0:4] - db).max(dim=-1).values
        r_t2_pos = F.relu(delta_r[:, :, 5] - db)
        r_mot_pos = 0.5 * (
            F.relu(delta_r[:, :, 6:10] - db).max(dim=-1).values
            + F.relu(delta_r[:, :, 10:14] - db).max(dim=-1).values
        )
        r_local_sub = r_t2_pos + 0.65 * r_on_off_sub + 0.85 * r_mot_pos
        r_li_surr = r_local_sub @ self.W_li.t()
        r_small_2d = F.relu(r_local_sub - 1.65 * r_li_surr)
        r_wf_bg = r_local_sub.mean(dim=1, keepdim=True)

        r_c6 = _sig(self.v_r_c, -45.0, 6.0)
        r7_act = torch.where(self.is_yellow_col, r_c6[:, :, 1], r_c6[:, :, 0])
        r8_act = torch.where(self.is_yellow_col, r_c6[:, :, 3], r_c6[:, :, 2])
        m_p_f = (~self.is_yellow_col).to(dtype=torch.float32)
        opp_pale_raw = (self.r_tm20 - self.r_tm5b) - self.opp_pale_eq
        opp_pale_2d = ((opp_pale_raw * m_p_f) @ self.W_dm8.t()) / self._pale_dm8_norm
        opp_yellow_2d = (self.r_tm5c - self.r_tm5a) - self.opp_yellow_eq
        pale_uv_blue = F.relu(opp_pale_2d)
        pale_blue_uv = F.relu(-opp_pale_2d)
        uv_minus_green = F.relu(opp_yellow_2d)
        green_minus_uv = F.relu(-opp_yellow_2d)

        g_r7d = self.last_g_trp_c6[:, :, 4]
        g_r8d = self.last_g_trp_c6[:, :, 5]
        dra_pol_op = ((g_r7d - g_r8d) / (g_r7d + g_r8d + 0.15)) + 1.5 * (r_c6[:, :, 4] - r_c6[:, :, 5])
        dra_diff = (2.4 * dra_pol_op) * self.is_dra_col
        dra_c2 = dra_diff * torch.cos(2.0 * self.dra_psi_rad)
        dra_s2 = dra_diff * torch.sin(2.0 * self.dra_psi_rad)
        col_feats = torch.stack(
            [pale_uv_blue, pale_blue_uv, uv_minus_green, green_minus_uv], dim=-1
        ).reshape(2 * N_HEX_COLS, 4)
        dra_feats = torch.stack([dra_c2, dra_s2], dim=-1).reshape(2 * N_HEX_COLS, 2)
        col_pool = cache["P_l1"] @ col_feats
        dra_pool = cache["P_dra"] @ dra_feats
        cp_w = cache["color_pol_w"]
        g_cp_signed = (cp_w[:, 0:4] * col_pool).sum(dim=1) + (cp_w[:, 4:6] * dra_pool).sum(dim=1)

        if cache["metu_chroma_rows"].numel() > 0:
            sky_deg_t = self._sky_grad_deg_t
            sky_ang_t = self._sky_grad_ang_t
            sky_cos_t = torch.cos(sky_ang_t)
            sky_sin_t = torch.sin(sky_ang_t)
            sky_proj = 1.35 * sky_deg_t * (
                sky_cos_t * cache["metu_chroma_cos"] + sky_sin_t * cache["metu_chroma_sin"]
            )
            g_cp_signed = g_cp_signed.clone()
            g_cp_signed.index_add_(0, cache["metu_chroma_rows"], sky_proj)

        cd_now = torch.stack(
            [
                self.r_dm8a,
                self.r_dm8b,
                torch.where(self.is_yellow_col, _sig(self.v_dm9_y, -48.0, 8.0), _sig(self.v_dm9_p, -48.0, 8.0)),
                self.r_tm5a,
                self.r_tm5b,
                self.r_tm5c,
                self.r_tm20,
                F.relu(dra_pol_op) * self.is_dra_col,
                F.relu(-dra_pol_op) * self.is_dra_col,
                r_c6[:, :, 0],
                r_c6[:, :, 1],
                r_c6[:, :, 4] * self.is_dra_col,
                r_c6[:, :, 2],
                r_c6[:, :, 3],
                r_c6[:, :, 5] * self.is_dra_col,
            ],
            dim=-1,
        )
        cd_pos_col = F.relu(cd_now - self.r_cd_eq.view(1, 1, -1) - db).reshape(
            2 * N_HEX_COLS, N_OPTIC_CHROMATIC_DRA_CHANNELS
        )
        cd_drop_col = F.relu(self.r_cd_eq.view(1, 1, -1) - cd_now - db).reshape(
            2 * N_HEX_COLS, N_OPTIC_CHROMATIC_DRA_CHANNELS
        )
        cd_pool = cache["P"] @ cd_pos_col
        cd_drop_pool = cache["P"] @ cd_drop_col
        cd_drop_term = torch.where(
            cache["is_calyx_vpn"],
            (cache["W_cd_neg"] * cd_drop_pool).sum(dim=1),
            self._zero_t,
        )

        lptc_mult = torch.where(cache["is_lptc"], oa_gain_t, self._one_t)
        vpn_ge = self.cfg.vpn_g_exc_gain_ns * lptc_mult * (
            (cache["W_pos"] * dr_pool).sum(dim=1)
            + (cache["W_cd_pos"] * cd_pool).sum(dim=1)
            + cd_drop_term
            + F.relu(g_cp_signed)
        )
        vpn_gi = self.cfg.vpn_g_inh_gain_ns * (
            (cache["W_neg"] * dr_pool).sum(dim=1)
            + (cache["W_cd_neg"] * cd_pool).sum(dim=1)
            + F.relu(-g_cp_signed)
        )
        vpn_g_glucl = torch.zeros_like(vpn_gi)

        if cache["lptc_rows"].numel() > 0:
            r_lpi = F.relu((self.v_lpi + 54.0) / 32.0)
            dr_lpi = F.relu(r_lpi - self.r_lpi_eq.view(1, 4, 1))
            dr_lpi_opp = dr_lpi.index_select(1, self._lpi_opp_idx)
            dr_lpi_opp_t = dr_lpi_opp.transpose(1, 2)

            dr_t4_lptc = F.relu(dr_pos_3d[:, :, 6:10] - (1.60 * p_glucl) * dr_lpi_opp_t)
            dr_t5_lptc = F.relu(dr_pos_3d[:, :, 10:14] - (1.60 * p_glucl) * dr_lpi_opp_t)
            dr_lpi_net_t = F.relu(dr_lpi - (0.90 * p_glucl) * dr_lpi_opp).transpose(1, 2)
            lptc_in_col = torch.cat([dr_t4_lptc, dr_t5_lptc, dr_lpi_net_t], dim=-1).reshape(2 * N_HEX_COLS, 12)
            lptc_pool_12 = cache["P_lptc"] @ lptc_in_col
            ge_lptc = self.cfg.vpn_g_exc_gain_ns * oa_gain_t * (cache["W_pos_lptc_mot"] * lptc_pool_12[:, :8]).sum(dim=1)
            g_glucl_lptc = (4.8 * p_glucl) * (cache["W_lpi_lptc"] * lptc_pool_12[:, 8:12]).sum(dim=1)
            vpn_ge.index_copy_(0, cache["lptc_rows"], ge_lptc)
            vpn_gi.index_copy_(0, cache["lptc_rows"], torch.zeros_like(ge_lptc))
            vpn_g_glucl.index_copy_(0, cache["lptc_rows"], g_glucl_lptc)

        if cache["lplc2_rows"].numel() > 0:
            m4_col = dr_pos_col[:, 6:10] + dr_pos_col[:, 10:14]
            p_arms = cache["P_arms_lplc2"]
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

        u_lo = 0.45 * dr_pos_3d[:, :, 3] + 0.35 * dr_pos_3d[:, :, 4] + 0.40 * dr_pos_3d[:, :, 5]
        du_lo_pos = F.relu(u_lo - self.u_lo_lp).reshape(2 * N_HEX_COLS)
        self.u_lo_lp.add_((u_lo - self.u_lo_lp) * (1.0 - math.exp(-self.cfg.dt_ms / 22.0)))
        self.u_lo_surr_lp.add_((u_lo - self.u_lo_surr_lp) * (1.0 - math.exp(-self.cfg.dt_ms / 65.0)))
        if cache["lc4_rows"].numel() > 0:
            ge_lc4 = 42.0 * torch.mv(cache["P_lc4"], du_lo_pos)
            gi_lc4 = 10.5 * torch.mv(cache["P_lc4_wide"], self.u_lo_surr_lp.reshape(2 * N_HEX_COLS))
            vpn_ge.index_copy_(0, cache["lc4_rows"], ge_lc4)
            vpn_gi.index_copy_(0, cache["lc4_rows"], gi_lc4)

        u_off = 0.45 * dr_pos_3d[:, :, 2] + 0.45 * dr_pos_3d[:, :, 3] + 0.35 * dr_pos_3d[:, :, 4]
        d_exp_2d = F.relu(u_off - self.u_off_fast)
        d_rec_2d = F.relu(self.u_off_fast - u_off)
        wf_off_2d = u_off.mean(dim=1, keepdim=True)
        d_exp_flat = d_exp_2d.reshape(2 * N_HEX_COLS)
        d_rec_flat = d_rec_2d.reshape(2 * N_HEX_COLS)
        wf_off_flat = wf_off_2d.expand(2, N_HEX_COLS).reshape(2 * N_HEX_COLS)
        lc6_slow_in = F.relu(d_exp_2d - 1.80 * d_rec_2d) * (0.35 + 1.80 * self.u_off_lp) * torch.exp(-2.5 * wf_off_2d)
        self.u_lc6_slow.add_((lc6_slow_in - self.u_lc6_slow) * (1.0 - math.exp(-self.cfg.dt_ms / 65.0)))
        loom_threat_inst = (
            F.relu(d_exp_2d - 1.50 * d_rec_2d)
            * (0.30 + 2.20 * self.u_off_slow)
            * torch.exp(-3.0 * wf_off_2d)
        )
        self.u_threat_lp.mul_(math.exp(-self.cfg.dt_ms / 350.0)).add_(loom_threat_inst, alpha=0.065 * self.cfg.dt_ms)
        self.u_threat_lp.clamp_(0.0, 2.5)
        if cache["lc6_rows"].numel() > 0:
            p6 = cache["P_l1_lc6"]
            exp6 = torch.mv(p6, d_exp_flat)
            rec6 = torch.mv(p6, d_rec_flat)
            adark6 = torch.mv(p6, self.u_off_lp.reshape(2 * N_HEX_COLS))
            aslow6 = torch.mv(p6, self.u_lc6_slow.reshape(2 * N_HEX_COLS))
            wf6 = torch.mv(p6, wf_off_flat)
            ge_lc6 = (
                46.0 * F.relu(exp6 - 1.80 * rec6) * (0.35 + 1.8 * adark6)
                + 18.0 * aslow6 * F.relu(1.0 - 4.0 * rec6)
            ) * torch.exp(-2.5 * wf6)
            gi_lc6 = 9.0 * wf6 + 8.0 * rec6
            vpn_ge.index_copy_(0, cache["lc6_rows"], ge_lc6)
            vpn_gi.index_copy_(0, cache["lc6_rows"], gi_lc6)
        if cache["lc9_rows"].numel() > 0:
            p9 = cache["P_l1_lc9"]
            thr9 = torch.mv(p9, self.u_threat_lp.reshape(2 * N_HEX_COLS))
            off9 = torch.mv(p9, self.u_off_slow.reshape(2 * N_HEX_COLS))
            rec9 = torch.mv(p9, d_rec_flat)
            wf9 = torch.mv(p9, wf_off_flat)
            ge_lc9 = torch.clamp(
                38.0 * thr9 * (0.40 + 1.80 * thr9 + 0.80 * off9) * torch.exp(-2.8 * wf9),
                0.0,
                22.0,
            )
            gi_lc9 = 8.0 * wf9 + 7.5 * rec9
            vpn_ge.index_copy_(0, cache["lc9_rows"], ge_lc9)
            vpn_gi.index_copy_(0, cache["lc9_rows"], gi_lc9)
        if cache["lc31_rows"].numel() > 0:
            p31 = cache["P_l1_lc31"]
            thr31 = torch.mv(p31, self.u_threat_lp.reshape(2 * N_HEX_COLS))
            exp31 = torch.mv(p31, d_exp_flat)
            off31 = torch.mv(p31, self.u_off_slow.reshape(2 * N_HEX_COLS))
            rec31 = torch.mv(p31, d_rec_flat)
            wf31 = torch.mv(p31, wf_off_flat)
            ge_lc31 = torch.clamp(
                (38.0 * thr31 * (0.45 + 1.80 * thr31) + 28.0 * F.relu(exp31 - 1.60 * rec31) * off31)
                * torch.exp(-4.5 * wf31),
                0.0,
                22.0,
            )
            gi_lc31 = 9.5 * wf31 + 8.0 * rec31
            vpn_ge.index_copy_(0, cache["lc31_rows"], ge_lc31)
            vpn_gi.index_copy_(0, cache["lc31_rows"], gi_lc31)
        if cache["lc16_rows"].numel() > 0:
            p16 = cache["P_l1_lc16"]
            exp16 = torch.mv(p16, d_exp_flat)
            rec16 = torch.mv(p16, d_rec_flat)
            aslow16 = torch.mv(p16, self.u_off_slow.reshape(2 * N_HEX_COLS))
            wf16 = torch.mv(p16, wf_off_flat)
            ge_lc16 = 52.0 * F.relu(exp16 - 2.00 * rec16) * (0.25 + 2.2 * aslow16) * torch.exp(-2.5 * wf16)
            gi_lc16 = 10.0 * wf16 + 10.0 * rec16
            vpn_ge.index_copy_(0, cache["lc16_rows"], ge_lc16)
            vpn_gi.index_copy_(0, cache["lc16_rows"], gi_lc16)
        self.u_off_fast.add_((u_off - self.u_off_fast) * (1.0 - math.exp(-self.cfg.dt_ms / 16.0)))
        self.u_off_lp.add_((u_off - self.u_off_lp) * (1.0 - math.exp(-self.cfg.dt_ms / 45.0)))
        self.u_off_slow.add_((u_off - self.u_off_slow) * (1.0 - math.exp(-self.cfg.dt_ms / 80.0)))

        need_vbar = (cache["lc15_rows"].numel() > 0) or (cache["lc10d_rows"].numel() > 0)
        if need_vbar:
            r_v = r_local_sub @ self.W_vbar.t()
            r_flank = r_local_sub @ self.W_hbar_flank.t()
            r_vbar_raw = F.relu(r_v - 1.35 * r_flank - 1.2 * r_wf_bg)
            if cache["lc15_rows"].numel() > 0:
                r_v_ext = (r_local_sub > 0.08).to(dtype=torch.float32) @ self.W_vbar.t()
                r_lc15_col = (r_vbar_raw * torch.sigmoid((r_v_ext - 0.30) / 0.08)).reshape(2 * N_HEX_COLS, 1)
                pool_lc15 = F.relu(torch.pow(torch.clamp(cache["P_sub_lc15"] @ (r_lc15_col ** 4), min=0.0) + 1e-16, 0.25).squeeze(1) - 1e-4)
                ge_lc15 = 24.0 * oa_gain_t * pool_lc15
                gi_lc15 = 12.0 * torch.mv(cache["P_l1_lc15"], (r_flank + r_wf_bg).reshape(2 * N_HEX_COLS))
                vpn_ge.index_copy_(0, cache["lc15_rows"], ge_lc15)
                vpn_gi.index_copy_(0, cache["lc15_rows"], gi_lc15)

        if cache["lc18_rows"].numel() > 0:
            r_t2_sub = r_t2_pos + 0.45 * F.relu(delta_r[:, :, 2:4] - db).max(dim=-1).values
            r_lc18_surr_src = torch.maximum(r_t2_sub, 1.45 * torch.maximum(u_off, self.u_off_lp)) + 0.55 * r_mot_pos
            r_tight_surr = r_lc18_surr_src @ self.W_li_tight.t()
            r_med_surr_18 = r_lc18_surr_src @ self.W_li.t()
            r_lc18_col = F.relu(r_t2_sub - 2.35 * r_tight_surr - 2.20 * r_med_surr_18).reshape(2 * N_HEX_COLS, 1)
            obj_lc18 = F.relu(torch.pow(torch.clamp(cache["P_sub_lc18"] @ (r_lc18_col ** 4), min=0.0) + 1e-16, 0.25).squeeze(1) - 1e-4)
            ge_lc18 = 42.0 * obj_lc18
            gi_lc18 = 18.0 * torch.mv(cache["P_l1_lc18"], (r_tight_surr + r_med_surr_18).reshape(2 * N_HEX_COLS))
            vpn_ge.index_copy_(0, cache["lc18_rows"], ge_lc18)
            vpn_gi.index_copy_(0, cache["lc18_rows"], gi_lc18)

        if cache["lc11_rows"].numel() > 0:
            r_ctr_lc11 = r_t2_pos + 0.70 * u_off + 0.45 * r_mot_pos
            s_vh_lc11 = r_ctr_lc11 @ self._W_li_lc11_vh_t
            s_surr_lc11 = torch.maximum(s_vh_lc11[:, :N_HEX_COLS], s_vh_lc11[:, N_HEX_COLS:]) + 0.90 * r_li_surr + 2.40 * r_wf_bg
            r_lc11_col = F.relu(r_ctr_lc11 - (2.15 * p_rdl) * s_surr_lc11).reshape(2 * N_HEX_COLS, 1)
            obj_lc11 = F.relu(torch.pow(torch.clamp(cache["P_sub_lc11"] @ (r_lc11_col ** 4), min=0.0) + 1e-16, 0.25).squeeze(1) - 1e-4)
            veto_lc11 = torch.mv(cache["P_veto_lc11"], s_surr_lc11.reshape(2 * N_HEX_COLS))
            vpn_ge.index_copy_(0, cache["lc11_rows"], self.cfg.small_obj_gain_ns * obj_lc11)
            vpn_gi.index_copy_(0, cache["lc11_rows"], (1.6 * self.cfg.widefield_li_veto_ns * p_rdl) * veto_lc11)

        if cache["lc12_rows"].numel() > 0:
            r_on_off_sym = (
                0.5 * (dr_pos_3d[:, :, 0] + dr_pos_3d[:, :, 1])
                + 0.5 * (dr_pos_3d[:, :, 2] + dr_pos_3d[:, :, 3])
                + 0.5 * r_t2_pos
            )
            r_lc12_surr = r_on_off_sym @ self.W_li.t()
            r_lc12_col = F.relu(r_on_off_sym - 1.30 * r_lc12_surr).reshape(2 * N_HEX_COLS, 1)
            obj_lc12 = F.relu(torch.pow(torch.clamp(cache["P_sub_lc12"] @ (r_lc12_col ** 4), min=0.0) + 1e-16, 0.25).squeeze(1) - 1e-4)
            ge_lc12 = 18.0 * obj_lc12
            gi_lc12 = 14.0 * torch.mv(cache["P_l1_lc12"], r_lc12_surr.reshape(2 * N_HEX_COLS))
            vpn_ge.index_copy_(0, cache["lc12_rows"], ge_lc12)
            vpn_gi.index_copy_(0, cache["lc12_rows"], gi_lc12)

        if self.cfg.sex == "female":
            p1_state_t = self._zero_t
        else:
            q_pc1 = math.exp(-self.cfg.dt_ms / 45.0)
            pc1_next = self._pc1_arousal_lp * q_pc1 + pc1_hz * (1.0 - q_pc1)
            self._pc1_arousal_lp.copy_(torch.where(pc1_has_sp > 0.5, pc1_next, self._pc1_arousal_lp))
            p1_state_t = torch.maximum(torch.clamp(self._pc1_arousal_lp / 25.0, 0.0, 1.0), p1_ext_max)

        if cache["lc10a_rows"].numel() > 0:
            lc10a_arousal = 1.0 + 0.85 * p1_state_t
            r_prog = dr_pos_3d[:, :, 6] + dr_pos_3d[:, :, 10]
            r_lc10a_in = r_local_sub + 0.55 * r_prog
            r_li_med_10a = r_lc10a_in @ self.W_li_med.t()
            r_lc10a_col = F.relu(r_lc10a_in - 1.65 * r_li_med_10a).reshape(2 * N_HEX_COLS, 1)
            obj_lc10a = F.relu(torch.pow(torch.clamp(cache["P_sub_lc10a"] @ (r_lc10a_col ** 4), min=0.0) + 1e-16, 0.25).squeeze(1) - 1e-4)
            ge_lc10a = self.cfg.small_obj_gain_ns * lc10a_arousal * obj_lc10a
            gi_lc10a = self.cfg.widefield_li_veto_ns * torch.mv(cache["P_l1_lc10a"], r_li_med_10a.reshape(2 * N_HEX_COLS))
            vpn_ge.index_copy_(0, cache["lc10a_rows"], ge_lc10a)
            vpn_gi.index_copy_(0, cache["lc10a_rows"], gi_lc10a)

        need_large = (cache["lc10b_rows"].numel() > 0) or (cache["lc10d_rows"].numel() > 0)
        if need_large:
            r_li_large_sub = r_local_sub @ self.W_li_large.t()
            r_small_large = F.relu(r_local_sub - 1.55 * r_li_large_sub)
            if cache["lc10b_rows"].numel() > 0:
                r_lc10b_col = r_small_large.reshape(2 * N_HEX_COLS, 1)
                obj_lc10b = F.relu(torch.pow(torch.clamp(cache["P_sub_lc10b"] @ (r_lc10b_col ** 4), min=0.0) + 1e-16, 0.25).squeeze(1) - 1e-4)
                ge_lc10b = 0.90 * self.cfg.small_obj_gain_ns * obj_lc10b
                gi_lc10b = self.cfg.widefield_li_veto_ns * torch.mv(cache["P_l1_lc10b"], r_li_large_sub.reshape(2 * N_HEX_COLS))
                vpn_ge.index_copy_(0, cache["lc10b_rows"], ge_lc10b)
                vpn_gi.index_copy_(0, cache["lc10b_rows"], gi_lc10b)
            if cache["lc10d_rows"].numel() > 0:
                r_lc10d_col = (0.55 * r_vbar_raw + 0.45 * r_small_large).reshape(2 * N_HEX_COLS, 1)
                obj_lc10d = F.relu(torch.pow(torch.clamp(cache["P_sub_lc10d"] @ (r_lc10d_col ** 4), min=0.0) + 1e-16, 0.25).squeeze(1) - 1e-4)
                ge_lc10d = self.cfg.small_obj_gain_ns * obj_lc10d
                gi_lc10d = self.cfg.widefield_li_veto_ns * torch.mv(cache["P_l1_lc10d"], r_li_large_sub.reshape(2 * N_HEX_COLS))
                vpn_ge.index_copy_(0, cache["lc10d_rows"], ge_lc10d)
                vpn_gi.index_copy_(0, cache["lc10d_rows"], gi_lc10d)

        if cache["lc10c_rows"].numel() > 0:
            r_chroma_abs = torch.abs(r7_act - r8_act)
            r_lc10c_col = (
                0.55 * r_small_2d + 0.45 * r_chroma_abs * (r_small_2d > 0.01).to(dtype=torch.float32) * (0.35 + r_small_2d)
            ).reshape(2 * N_HEX_COLS, 1)
            obj_lc10c = F.relu(torch.pow(torch.clamp(cache["P_sub_lc10c"] @ (r_lc10c_col ** 4), min=0.0) + 1e-16, 0.25).squeeze(1) - 1e-4)
            ge_lc10c = self.cfg.small_obj_gain_ns * obj_lc10c
            gi_lc10c = self.cfg.widefield_li_veto_ns * torch.mv(cache["P_l1_lc10c"], r_li_surr.reshape(2 * N_HEX_COLS))
            vpn_ge.index_copy_(0, cache["lc10c_rows"], ge_lc10c)
            vpn_gi.index_copy_(0, cache["lc10c_rows"], gi_lc10c)

        if cache["lc10e_rows"].numel() > 0:
            r_lc10e_col = F.relu(r_local_sub - 1.50 * r_wf_bg).reshape(2 * N_HEX_COLS, 1)
            obj_lc10e = F.relu(torch.pow(torch.clamp(cache["P_sub_lc10e"] @ (r_lc10e_col ** 4), min=0.0) + 1e-16, 0.25).squeeze(1) - 1e-4)
            ge_lc10e = 0.85 * self.cfg.small_obj_gain_ns * obj_lc10e
            gi_lc10e = self.cfg.widefield_li_veto_ns * torch.mv(
                cache["P_l1_lc10e"], r_wf_bg.expand(2, N_HEX_COLS).reshape(2 * N_HEX_COLS)
            )
            vpn_ge.index_copy_(0, cache["lc10e_rows"], ge_lc10e)
            vpn_gi.index_copy_(0, cache["lc10e_rows"], gi_lc10e)

        cache["out_vpn_ge"].copy_(torch.clamp(vpn_ge * sg, 0.0, 25.0))
        cache["out_vpn_gi"].copy_(torch.clamp(vpn_gi, 0.0, 25.0))
        cache["out_vpn_gglucl"].copy_(torch.clamp(vpn_g_glucl, 0.0, 25.0))

        if cache["tubu01_fb_idx"].numel() > 0:
            dra_den = torch.clamp(self.is_dra_col.sum(dim=1), min=1.0)
            dra_c2_eye = dra_c2.sum(dim=1) / dra_den
            dra_s2_eye = dra_s2.sum(dim=1) / dra_den
            tb_side = cache["tubu01_fb_side"]
            tb_sig = 6.0 * (
                dra_c2_eye.index_select(0, tb_side) * cache["tubu01_fb_c2"]
                + dra_s2_eye.index_select(0, tb_side) * cache["tubu01_fb_s2"]
            )
            cache["out_tubu_ge"].copy_(torch.clamp(F.relu(tb_sig) * sg, 0.0, 12.0))
            cache["out_tubu_gi"].copy_(torch.clamp(F.relu(-tb_sig), 0.0, 10.0))

        if cache["calyx_extra_idx"].numel() > 0:
            lum_eye = (0.35 * dr_pos_3d[:, :, 0] + 0.35 * dr_pos_3d[:, :, 4] + 0.30 * dr_pos_3d[:, :, 3]).mean(dim=1)
            uvg_eye = (uv_minus_green - green_minus_uv).mean(dim=1)
            c_side = cache["calyx_extra_side"]
            c_drive = 1.6 * lum_eye.index_select(0, c_side) + 3.2 * cache["calyx_extra_uv"] * uvg_eye.index_select(0, c_side)
            cache["out_calyx_ge"].copy_(torch.clamp(F.relu(c_drive) * sg, 0.0, 12.0))
            cache["out_calyx_gi"].copy_(torch.clamp(F.relu(-c_drive), 0.0, 10.0))

        if cache["hb_idx"].numel() > 0:
            cache["out_hb_ge"].copy_(torch.clamp(1.85 * self.hb_irrad_lp.index_select(0, cache["hb_side"]) * sg, 0.0, 4.5))
        elif cache["slnv_idx"].numel() > 0:
            hb_mean_t = self.hb_irrad_lp.mean()
            cache["out_slnv_ge"].copy_(torch.clamp(1.2 * hb_mean_t * sg, 0.0, 2.5).expand(cache["slnv_idx"].numel()))

    @torch.no_grad()
    def _run_vision_pre_abs_core(self) -> None:
        """CUDA-Graph-safe pre-blur grid sampling + DRA + pupil/von-Kries deterministic pre-absorption step."""
        pair = self._cg_preblur_pair
        assert pair is not None
        use_acute = bool(self.cfg.enable_male_love_spot or self.cfg.enable_microsaccades)
        cfg = self.cfg
        dt = cfg.dt_ms

        if cfg.enable_microsaccades:
            shift_col = (self.x_micro * cfg.micro_um_to_norm).unsqueeze(-1) * self.micro_dir_field
            centers = self.base_grid + shift_col
            if cfg.enable_superposition:
                parent_shifts = shift_col[:, self.superpos_parent]
                grid6 = self.base_grid.unsqueeze(2) + parent_shifts + self.superpos_offsets.view(1, 1, 6, 2)
            else:
                grid6 = centers.unsqueeze(2).expand(2, N_HEX_COLS, 6, 2)
        else:
            centers = self.base_grid
            if cfg.enable_superposition:
                grid6 = centers.unsqueeze(2) + self.superpos_offsets.view(1, 1, 6, 2)
            else:
                grid6 = centers.unsqueeze(2).expand(2, N_HEX_COLS, 6, 2)

        if use_acute:
            eta_micro = (
                0.45 * (self.x_micro / max(cfg.micro_x_max_um, 1e-4))
                if cfg.enable_microsaccades
                else self._zero_t
            )
            eta_col = torch.clamp(self.love_spot_weight + eta_micro, 0.0, 1.0).unsqueeze(-1)
            rh1_pair = F.grid_sample(
                torch.cat([pair[:, 0:1], pair[:, 5:6]], dim=1),
                grid6.reshape(1, 2 * N_HEX_COLS, 6, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).reshape(2, 2, N_HEX_COLS, 6)
            samp_rh1 = (1.0 - eta_col) * rh1_pair[0] + eta_col * rh1_pair[1]
            c4_pair = F.grid_sample(
                torch.cat([pair[:, 1:5], pair[:, 6:10]], dim=1),
                centers.reshape(1, 2, N_HEX_COLS, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0).permute(1, 2, 0).contiguous()
            samp_c4 = (1.0 - eta_col) * c4_pair[:, :, 0:4] + eta_col * c4_pair[:, :, 4:8]
        else:
            samp_rh1 = F.grid_sample(
                pair[:, 0:1],
                grid6.reshape(1, 2 * N_HEX_COLS, 6, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).reshape(2, N_HEX_COLS, 6)
            samp_c4 = F.grid_sample(
                pair[:, 1:5],
                centers.reshape(1, 2, N_HEX_COLS, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0).permute(1, 2, 0).contiguous()

        if cfg.enable_superposition:
            lum6 = samp_rh1 * self.facet_photon_gain[:, self.superpos_parent]
        else:
            lum6 = samp_rh1 * self.facet_photon_gain.unsqueeze(-1)

        rh3_col, rh4_col, rh5_col, rh6_col = samp_c4[:, :, 0], samp_c4[:, :, 1], samp_c4[:, :, 2], samp_c4[:, :, 3]
        rh4_eff = torch.clamp(rh4_col * (1.0 - 0.30 * self.is_dorsal_third) + 0.30 * self.is_dorsal_third * rh3_col, 0.0, 100.0)
        d_pol_t = self._cg_scalars[8].clamp(0.0, 1.0)
        chi_t = self._cg_scalars[9]
        mod_t = 0.75 * d_pol_t * torch.cos(2.0 * (chi_t - self.dra_psi_rad))
        r7d = torch.clamp(rh3_col * (1.0 + mod_t), 0.0, 100.0)
        r8d = torch.clamp(rh3_col * (1.0 - mod_t), 0.0, 100.0)
        chroma6 = torch.stack([rh3_col, rh4_eff, rh5_col, rh6_col, r7d, r8d], dim=-1)
        self._cg_chroma6.copy_(chroma6)

        c_ca_mean = self.c_ca.mean(dim=-1)
        t_pup_inf = 0.10 + 0.90 / (1.0 + (c_ca_mean / 2.8) ** 1.5)
        self.t_pupil.add_((t_pup_inf - self.t_pupil) * (1.0 - math.exp(-dt / 1200.0)))
        t_pupil_r6 = self.t_pupil[:, self.superpos_parent] if cfg.enable_superposition else self.t_pupil.unsqueeze(-1)
        lam_ms = (cfg.phi_dark_hz + t_pupil_r6 * cfg.phi_max_hz * lum6) * (dt * 1e-3)
        n_ready = torch.clamp(cfg.n_microvilli - self.q1 - self.q2 - self.q3 - self.n_ref, min=0.0, max=cfg.n_microvilli)
        self._cg_n_ready.copy_(n_ready)
        self._cg_mean_abs.copy_(torch.clamp(lam_ms * (n_ready / cfg.n_microvilli), min=0.0))

        i_amb_4 = chroma6[:, :, 0:4].mean(dim=1)
        self.vk_adapt.add_((i_amb_4 - self.vk_adapt) * (1.0 - math.exp(-dt / 120.0)))
        if cfg.enable_dm9_color_constancy:
            i_broad = self.vk_adapt.mean(dim=-1, keepdim=True)
            g_vk = torch.clamp((i_broad + 0.015) / (self.vk_adapt + 0.015), 0.12, 3.5)
            chroma_eff = torch.cat([chroma6[:, :, 0:4] * g_vk.unsqueeze(1), chroma6[:, :, 4:6]], dim=-1)
        else:
            chroma_eff = chroma6
        n_micro_c = 0.5 * cfg.n_microvilli
        lam_c = (cfg.phi_dark_hz + self.t_pupil.unsqueeze(-1) * cfg.phi_max_hz * chroma_eff) * (dt * 1e-3)
        n_ready_c = torch.clamp(n_micro_c - self.q1_c - self.q2_c - self.q3_c - self.n_ref_c, min=0.0, max=n_micro_c)
        self._cg_n_ready_c.copy_(n_ready_c)
        self._cg_mean_abs_c.copy_(torch.clamp(lam_c * (n_ready_c / n_micro_c), min=0.0))

    def _capture_vision_pre_cuda_graph(self) -> bool:
        if self._cg_pre_failed or (not self.cfg.use_cuda_graph) or self.device.type != "cuda" or self._cg_preblur_pair is None:
            return False
        s_tpup = self.t_pupil.clone()
        s_vk = self.vk_adapt.clone()
        s_c6 = self._cg_chroma6.clone()
        s_ma = self._cg_mean_abs.clone()
        s_nr = self._cg_n_ready.clone()
        s_mac = self._cg_mean_abs_c.clone()
        s_nrc = self._cg_n_ready_c.clone()
        try:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run_vision_pre_abs_core()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._run_vision_pre_abs_core()
            self._cg_pre = g
            ok = True
        except RuntimeError:
            self._cg_pre = None
            self._cg_pre_failed = True
            ok = False
        finally:
            self.t_pupil.copy_(s_tpup)
            self.vk_adapt.copy_(s_vk)
            self._cg_chroma6.copy_(s_c6)
            self._cg_mean_abs.copy_(s_ma)
            self._cg_n_ready.copy_(s_nr)
            self._cg_mean_abs_c.copy_(s_mac)
            self._cg_n_ready_c.copy_(s_nrc)
        return ok

    def _capture_vision_cuda_graph(self, engine: Any | None = None, *, sky_pol_on: bool = False) -> bool:
        """Capture Win32-safe CUDA Graph on a dedicated warmup stream with exact zero side effects."""
        if self._cg_failed or (not self.cfg.use_cuda_graph) or self.device.type != "cuda":
            return False
        snaps = {k: getattr(self, k).clone() for k in self._state_tensor_names}
        snap_tau = self._last_tau_bump_t.clone()
        snap_k_abs = self._cg_k_abs.clone()
        snap_trem = self._cg_tremor.clone()
        snap_kc = self._cg_k_abs_c.clone()
        snap_c6 = self._cg_chroma6.clone()
        eng = engine
        can_fold_post = (
            eng is not None
            and hasattr(eng, "_ext_ge")
            and hasattr(eng, "_ext_gi")
            and hasattr(eng, "_ext_g_glucl")
            and (self._routing_mode != "r18" or hasattr(eng, "_gk_extra_ext"))
        )
        snap_ext = (
            eng._ext_ge.clone(),
            eng._ext_gi.clone(),
            eng._ext_g_glucl.clone(),
            eng._gk_extra_ext.clone() if (can_fold_post and hasattr(eng, "_gk_extra_ext")) else None,
        ) if can_fold_post else None
        try:
            def _run_body() -> None:
                self._run_vision_cascade_core()
                if can_fold_post and eng is not None:
                    self._inject_outputs_gpu_only(eng, sky_pol_on=sky_pol_on)

            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    _run_body()
            torch.cuda.current_stream(self.device).wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _run_body()
            self._cg = graph
            self._cg_map[bool(sky_pol_on)] = graph
            self._cg_post_eng_id = id(eng) if can_fold_post else None
            self._cg_post_sky_pol = bool(sky_pol_on)
            self._cg_post_ptrs = (
                int(eng._ext_ge.data_ptr()),
                int(eng._ext_gi.data_ptr()),
                int(eng._ext_g_glucl.data_ptr()),
            ) if can_fold_post else ()
            ok = True
        except RuntimeError:
            self._cg = None
            self._cg_map.clear()
            self._cg_post_eng_id = None
            self._cg_failed = True
            ok = False
        finally:
            for k, v in snaps.items():
                getattr(self, k).copy_(v)
            self._last_tau_bump_t.copy_(snap_tau)
            self._cg_k_abs.copy_(snap_k_abs)
            self._cg_tremor.copy_(snap_trem)
            self._cg_k_abs_c.copy_(snap_kc)
            self._cg_chroma6.copy_(snap_c6)
            if snap_ext is not None and eng is not None:
                eng._ext_ge.copy_(snap_ext[0])
                eng._ext_gi.copy_(snap_ext[1])
                eng._ext_g_glucl.copy_(snap_ext[2])
                if snap_ext[3] is not None and hasattr(eng, "_gk_extra_ext"):
                    eng._gk_extra_ext.copy_(snap_ext[3])
            self._refresh_chromatic_views()
        return ok

    @torch.no_grad()
    def _inject_outputs_gpu_only(self, engine: Any, *, sky_pol_on: bool = False) -> None:
        """Pure GPU tensor `index_add_` into `engine._ext_*` (zero Python flags; CUDA-Graph-safe)."""
        if self._routing_mode == "r18" and self._r18_cache is not None:
            cache = self._r18_cache
            idx_r = cache["indices"]
            if idx_r.numel() > 0:
                engine._ext_ge.index_add_(0, idx_r, cache["out_r18_ge"].unsqueeze(1))
                engine._gk_extra_ext.index_add_(0, idx_r, cache["out_r18_gk"].unsqueeze(1))
            o_idx = cache["orphan_lam_idx"]
            if o_idx.numel() > 0:
                engine._ext_ge.index_add_(0, o_idx, cache["out_olam_ge"].unsqueeze(1))
                engine._ext_gi.index_add_(0, o_idx, cache["out_olam_gi"].unsqueeze(1))
            oc_idx = cache["orphan_chr_idx"]
            if oc_idx.numel() > 0:
                engine._ext_gi.index_add_(0, oc_idx, cache["out_ochr_gi"].unsqueeze(1))
            return
        if self._vpn_cache is None or self._vpn_cache["indices"].numel() == 0:
            return
        cache = self._vpn_cache
        idx_v = cache["indices"]
        engine._ext_ge.index_add_(0, idx_v, cache["out_vpn_ge"].unsqueeze(1))
        engine._ext_gi.index_add_(0, idx_v, cache["out_vpn_gi"].unsqueeze(1))
        engine._ext_g_glucl.index_add_(0, idx_v, cache["out_vpn_gglucl"].unsqueeze(1))
        if cache["tubu01_fb_idx"].numel() > 0 and sky_pol_on:
            engine._ext_ge.index_add_(0, cache["tubu01_fb_idx"], cache["out_tubu_ge"].unsqueeze(1))
            engine._ext_gi.index_add_(0, cache["tubu01_fb_idx"], cache["out_tubu_gi"].unsqueeze(1))
        if cache["calyx_extra_idx"].numel() > 0:
            engine._ext_ge.index_add_(0, cache["calyx_extra_idx"], cache["out_calyx_ge"].unsqueeze(1))
            engine._ext_gi.index_add_(0, cache["calyx_extra_idx"], cache["out_calyx_gi"].unsqueeze(1))
        if cache["hb_idx"].numel() > 0:
            engine._ext_ge.index_add_(0, cache["hb_idx"], cache["out_hb_ge"].unsqueeze(1))
        elif cache["slnv_idx"].numel() > 0:
            engine._ext_ge.index_add_(0, cache["slnv_idx"], cache["out_slnv_ge"].unsqueeze(1))

    @torch.no_grad()
    def step_1ms(
        self,
        engine: Any,
        vision: np.ndarray | torch.Tensor | None = None,
        *,
        sky_pol_angle_rad: float | np.ndarray | None = None,
        sky_pol_degree: float = 0.0,
        saccade_omega_ec_rad_s: Sequence[float] | None = None,
        head_angles_rad: Sequence[float] | None = None,
        body_pose: Mapping[str, Any] | None = None,
        R_head_world: np.ndarray | torch.Tensor | None = None,
        sensory_gate: float = 1.0,
        p1_arousal: float | torch.Tensor | None = None,
        return_metrics: bool = True,
        _preblurred: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> dict[str, Any]:
        """Advance compound eye by `1 ms` and inject physiological conductances into `engine`."""
        self._ensure_engine_bindings(engine)
        if hasattr(engine, "oa_optic_gain"):
            raw_oa = engine.oa_optic_gain
            if isinstance(raw_oa, torch.Tensor):
                oa_gain_t = raw_oa.to(device=self.device, dtype=torch.float32).reshape(())
            else:
                oa_gain_t = torch.tensor(float(raw_oa), dtype=torch.float32, device=self.device)
        else:
            oa_gain_t = self._one_t
        sg = max(0.15, min(1.0, float(sensory_gate)))
        ec_max_gi_t = self._inject_lptc_saccade_efference_copy(engine, saccade_omega_ec_rad_s, oa_gain=oa_gain_t)

        p_glucl = float(getattr(engine, "pharm_glucl_avail", 1.0))
        p_rdl = float(getattr(engine, "pharm_rdl_avail", 1.0))
        sky_pol_on = bool(float(sky_pol_degree) > 0.05)
        chi_scalar = float(sky_pol_angle_rad) if isinstance(sky_pol_angle_rad, (int, float)) else 0.0
        dpol_scalar = float(max(0.0, min(1.0, float(sky_pol_degree)))) if math.isfinite(float(sky_pol_degree)) else 0.0

        self._cg_cpu_scalars[0] = sg
        self._cg_cpu_scalars[1] = 1.0
        self._cg_cpu_scalars[2] = p_glucl
        self._cg_cpu_scalars[3] = p_rdl
        self._cg_cpu_scalars[4] = 1.0 if sky_pol_on else 0.0
        self._cg_cpu_scalars[5] = 0.0
        self._cg_cpu_scalars[6] = 0.0
        self._cg_cpu_scalars[7] = 0.0
        self._cg_cpu_scalars[8] = dpol_scalar if (sky_pol_on and isinstance(sky_pol_angle_rad, (int, float))) else 0.0
        self._cg_cpu_scalars[9] = chi_scalar
        self._cg_scalars.copy_(self._cg_cpu_scalars, non_blocking=(self.device.type == "cuda"))

        can_pre_cg = (
            self.cfg.use_cuda_graph
            and self.device.type == "cuda"
            and (not self._cg_pre_failed)
            and _preblurred is not None
            and self._cg_preblur_pair is not None
            and R_head_world is None
            and head_angles_rad is None
            and (body_pose is None or body_pose.get("head_world_rotmat", None) is None)
            and (sky_pol_angle_rad is None or isinstance(sky_pol_angle_rad, (int, float)))
            and (not torch.cuda.is_current_stream_capturing())
        )
        if can_pre_cg:
            if self._cg_pre is None:
                self._capture_vision_pre_cuda_graph()
            if self._cg_pre is not None:
                self._cg_pre.replay()
                if self.cfg.stochastic_photons:
                    k_abs_raw = torch.poisson(self._cg_mean_abs, generator=self._gen)
                    torch.minimum(k_abs_raw, self._cg_n_ready, out=self._cg_k_abs)
                    torch.randn(self.p_pip2.shape, dtype=torch.float32, device=self.device, generator=self._gen, out=self._cg_tremor)
                    self._cg_tremor.mul_(0.035)
                    k_abs_c_raw = torch.poisson(self._cg_mean_abs_c, generator=self._gen)
                    torch.minimum(k_abs_c_raw, self._cg_n_ready_c, out=self._cg_k_abs_c)
                else:
                    self._cg_k_abs.copy_(self._cg_mean_abs)
                    self._cg_tremor.zero_()
                    self._cg_k_abs_c.copy_(self._cg_mean_abs_c)
            else:
                can_pre_cg = False
        if not can_pre_cg:
            lum6, chroma6 = self._parse_and_sample_vision(
                vision,
                sky_pol_angle_rad=sky_pol_angle_rad,
                sky_pol_degree=sky_pol_degree,
                head_angles_rad=head_angles_rad,
                body_pose=body_pose,
                R_head_world=R_head_world,
                _preblurred=_preblurred,
            )
            k_abs, tremor, k_abs_c = self._prepare_photoreceptor_absorptions_1ms(
                lum6, chroma6, stochastic=self.cfg.stochastic_photons
            )
            self._cg_k_abs.copy_(k_abs)
            self._cg_tremor.copy_(tremor)
            self._cg_k_abs_c.copy_(k_abs_c)
            self._cg_chroma6.copy_(chroma6)
        if isinstance(oa_gain_t, torch.Tensor):
            self._cg_scalars[1].copy_(oa_gain_t)

        if self._routing_mode == "vpn" and self._vpn_cache is not None and self.cfg.sex != "female":
            pc1_idx = self._vpn_cache["pc1_idx"]
            if pc1_idx.numel() > 0 and hasattr(engine, "last_spikes"):
                pc1_sp = engine.last_spikes
                if isinstance(pc1_sp, torch.Tensor):
                    pc1_hz_t = pc1_sp.to(device=self.device, dtype=torch.float32).index_select(0, pc1_idx).mean() * (1000.0 / self.cfg.dt_ms)
                else:
                    pc1_hz_t = torch.tensor(float(np.mean(np.asarray(pc1_sp)[pc1_idx.cpu().numpy()])) * (1000.0 / self.cfg.dt_ms), dtype=torch.float32, device=self.device)
                self._cg_scalars[5].fill_(1.0)
                self._cg_scalars[6].copy_(pc1_hz_t)
            p1_ext = self._zero_t
            if hasattr(engine, "p1_courtship_state"):
                raw_p1 = engine.p1_courtship_state
                p1_eng_t = (
                    raw_p1.to(device=self.device, dtype=torch.float32).reshape(())
                    if isinstance(raw_p1, torch.Tensor)
                    else torch.tensor(float(raw_p1), dtype=torch.float32, device=self.device)
                )
                p1_ext = torch.maximum(p1_ext, torch.clamp(p1_eng_t, 0.0, 1.0))
            if p1_arousal is not None:
                p1_arg_t = (
                    p1_arousal.to(device=self.device, dtype=torch.float32).reshape(())
                    if isinstance(p1_arousal, torch.Tensor)
                    else torch.tensor(float(p1_arousal), dtype=torch.float32, device=self.device)
                )
                p1_ext = torch.maximum(p1_ext, torch.clamp(p1_arg_t, 0.0, 1.0))
            self._cg_scalars[7].copy_(p1_ext)

        # Execute deterministic vision cascade (+ folded GPU post-inject) via Win32-safe CUDAGraph
        did_folded_post = False
        if self.cfg.use_cuda_graph and self.device.type == "cuda" and (not self._cg_failed):
            want_ptrs = (
                (int(engine._ext_ge.data_ptr()), int(engine._ext_gi.data_ptr()), int(engine._ext_g_glucl.data_ptr()))
                if (hasattr(engine, "_ext_ge") and hasattr(engine, "_ext_gi") and hasattr(engine, "_ext_g_glucl"))
                else ()
            )
            if (
                self._cg_map
                and (self._cg_post_eng_id != id(engine) or self._cg_post_ptrs != want_ptrs)
            ):
                self._cg_map.clear()
                self._cg = None
            g_vis = self._cg_map.get(bool(sky_pol_on))
            if g_vis is None:
                self._capture_vision_cuda_graph(engine, sky_pol_on=sky_pol_on)
                g_vis = self._cg_map.get(bool(sky_pol_on))
            if g_vis is not None:
                try:
                    g_vis.replay()
                    did_folded_post = (self._cg_post_eng_id == id(engine))
                except RuntimeError:
                    self._cg = None
                    self._cg_map.clear()
                    self._cg_post_eng_id = None
                    self._cg_failed = True
                    self._run_vision_cascade_core()
            else:
                self._run_vision_cascade_core()
        else:
            self._run_vision_cascade_core()

        # Update engine active flags (or inject eagerly if graph fell back)
        if self._routing_mode == "r18" and self._r18_cache is not None:
            cache = self._r18_cache
            g_exc = cache["out_r18_ge"]
            g_k_out = cache["out_r18_gk"]
            o_idx = cache["orphan_lam_idx"]
            o_gi = cache["out_olam_gi"]
            if did_folded_post:
                engine._has_ext_input = True
                engine._has_gk_ext = True
            else:
                engine.add_external_conductance(cache["indices"], g_exc_nS=g_exc, g_k_nS=g_k_out)
                if o_idx.numel() > 0:
                    engine.add_external_conductance(o_idx, g_exc_nS=cache["out_olam_ge"], g_inh_nS=o_gi)
                oc_idx = cache["orphan_chr_idx"]
                if oc_idx.numel() > 0:
                    engine.add_external_conductance(oc_idx, g_inh_nS=cache["out_ochr_gi"])
            if not return_metrics:
                return {}
            return {
                "routing_mode": "full_malecns_r18_hybrid",
                "n_targets": int(cache["indices"].numel()),
                "n_orphan_lamina_rescued": int(cache.get("n_orphan_lam_strict", o_idx.numel())),
                "n_orphan_chromatic_rescued": int(cache.get("n_orphan_chr_strict", oc_idx.numel())),
                "mean_g_exc_nS": float(g_exc.mean().item()) if g_exc.numel() else 0.0,
                "max_g_exc_nS": float(g_exc.max().item()) if g_exc.numel() else 0.0,
                "mean_g_inh_nS": float(o_gi.mean().item()) if o_idx.numel() > 0 else 0.0,
                "mean_v_photo_mv": float(self.v_r.mean().item()),
                "mean_microsaccade_um": float(self.x_micro.mean().item()),
                "lptc_efference_copy_max_gi_nS": float(ec_max_gi_t.item()),
            }

        if self._vpn_cache is None or self._vpn_cache["indices"].numel() == 0:
            if not return_metrics:
                return {}
            return {
                "routing_mode": "vpn",
                "n_targets": 0,
                "mean_g_exc_nS": 0.0,
                "max_g_exc_nS": 0.0,
                "mean_g_inh_nS": 0.0,
                "mean_v_photo_mv": float(self.v_r.mean().item()),
                "mean_microsaccade_um": float(self.x_micro.mean().item()),
                "lptc_efference_copy_max_gi_nS": float(ec_max_gi_t.item()),
            }

        cache = self._vpn_cache
        vpn_ge = cache["out_vpn_ge"]
        vpn_gi = cache["out_vpn_gi"]
        vpn_g_glucl = cache["out_vpn_gglucl"]
        if did_folded_post:
            engine._has_ext_input = True
        else:
            engine.add_external_conductance(cache["indices"], g_exc_nS=vpn_ge, g_inh_nS=vpn_gi, g_glucl_nS=vpn_g_glucl)
            if cache["tubu01_fb_idx"].numel() > 0 and sky_pol_on:
                engine.add_external_conductance(
                    cache["tubu01_fb_idx"],
                    g_exc_nS=cache["out_tubu_ge"],
                    g_inh_nS=cache["out_tubu_gi"],
                )
            if cache["calyx_extra_idx"].numel() > 0:
                engine.add_external_conductance(
                    cache["calyx_extra_idx"],
                    g_exc_nS=cache["out_calyx_ge"],
                    g_inh_nS=cache["out_calyx_gi"],
                )
            if cache["hb_idx"].numel() > 0:
                engine.add_external_conductance(cache["hb_idx"], g_exc_nS=cache["out_hb_ge"])
            elif cache["slnv_idx"].numel() > 0:
                engine.add_external_conductance(cache["slnv_idx"], g_exc_nS=cache["out_slnv_ge"])

        if not return_metrics:
            return {}
        hs_yaw_dv_mv = 0.0
        hs_thrust_dv_mv = 0.0
        if (
            hasattr(engine, "v_dend_mV")
            and isinstance(engine.v_dend_mV, torch.Tensor)
            and cache["hs_l_idx"].numel() > 0
            and cache["hs_r_idx"].numel() > 0
        ):
            vd_1d = engine.v_dend_mV.reshape(-1).to(device=self.device, dtype=torch.float32)
            dv_hs_l = float((vd_1d.index_select(0, cache["hs_l_idx"]) - cache["hs_l_el"]).mean().item())
            dv_hs_r = float((vd_1d.index_select(0, cache["hs_r_idx"]) - cache["hs_r_el"]).mean().item())
            hs_yaw_dv_mv = 0.5 * (dv_hs_r - dv_hs_l)
            hs_thrust_dv_mv = 0.5 * (dv_hs_r + dv_hs_l)
        return {
            "routing_mode": "optic_lobe_vpn_v2",
            "n_targets": int(cache["indices"].numel()),
            "mean_g_exc_nS": float(vpn_ge.mean().item()),
            "max_g_exc_nS": float(vpn_ge.max().item()),
            "mean_g_inh_nS": float(vpn_gi.mean().item()),
            "mean_v_photo_mv": float(self.v_r.mean().item()),
            "mean_microsaccade_um": float(self.x_micro.mean().item()),
            "oa_optic_gain": float(oa_gain_t.item()),
            "lptc_efference_copy_max_gi_nS": float(ec_max_gi_t.item()),
            "hs_yaw_dv_mv": hs_yaw_dv_mv,
            "hs_thrust_dv_mv": hs_thrust_dv_mv,
            "sky_grad_degree": float(self._sky_grad_deg_t.item()),
            "sky_grad_angle_rad": float(self._sky_grad_ang_t.item()),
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
        self._ocg_lr_idx_gpu: torch.Tensor | None = None
        self._ocg_lr_side_gpu: torch.Tensor | None = None
        self._ocg_all_gpu: torch.Tensor | None = None
        self._ocg_g2_cpu: torch.Tensor = torch.zeros(2, dtype=torch.float32)
        self.reset()

    def reset(self, initial_lum: tuple[float, float, float] = (0.35, 0.35, 0.35)) -> None:
        p = self.cfg
        init_i = np.asarray(initial_lum, dtype=np.float64)
        self.i_bar = init_i.copy()
        c0 = (init_i + p.i_amb) / (self.i_bar + p.i_0)
        self.u_fast = c0.copy()
        self.r_slow = c0.copy()
        self.last_lum_lcr = init_i.copy()

    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        """Serialize dorsal ocelli adaptation and luminance filter states (`allow_pickle=False`)."""
        return {
            "i_bar": np.asarray(self.i_bar, dtype=np.float64).copy(),
            "u_fast": np.asarray(self.u_fast, dtype=np.float64).copy(),
            "r_slow": np.asarray(self.r_slow, dtype=np.float64).copy(),
            "last_lum_lcr": np.asarray(self.last_lum_lcr, dtype=np.float64).copy(),
        }

    def load_state_dict_numpy(self, d: Mapping[str, np.ndarray]) -> None:
        """Restore dorsal ocelli states from pickle-free NumPy arrays with exact `0.0` drift."""
        if "i_bar" in d:
            self.i_bar = np.asarray(d["i_bar"], dtype=np.float64).reshape(3).copy()
        if "u_fast" in d:
            self.u_fast = np.asarray(d["u_fast"], dtype=np.float64).reshape(3).copy()
        if "r_slow" in d:
            self.r_slow = np.asarray(d["r_slow"], dtype=np.float64).reshape(3).copy()
        if "last_lum_lcr" in d:
            self.last_lum_lcr = np.asarray(d["last_lum_lcr"], dtype=np.float64).reshape(3).copy()

    state_dict = state_dict_numpy
    load_state_dict = load_state_dict_numpy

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
        R_head_world: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Extract `(3,)` `[L, C, R]` `Rh2 + UV` (`360/420 nm`) dorsal sky irradiance in `[0, 1]`."""
        if ocelli is not None:
            arr = np.asarray(ocelli, dtype=np.float64).reshape(-1)
            if arr.size != 3:
                raise ValueError(f"Expected (3,) [L, C, R] ocelli irradiance, got shape {np.asarray(ocelli).shape}")
            return np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

        if vision is not None:
            # Pure-GPU fast-path for CUDA image tensors (single 3-float sync instead of full-frame D2H copy!)
            if isinstance(vision, torch.Tensor) and vision.is_cuda:
                im_t = vision.detach()
                is_float_t = bool(im_t.is_floating_point())
                im_f = im_t.to(dtype=torch.float32) if is_float_t else (im_t.to(dtype=torch.float32) * (1.0 / 255.0))
                im_f = torch.nan_to_num(im_f, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
                if im_f.ndim == 3:
                    if im_f.shape[2] == 4:
                        im_f = (0.02 * im_f[:, :, 0] + 0.16 * im_f[:, :, 1] + 0.48 * im_f[:, :, 2] + 0.34 * im_f[:, :, 3]) if is_float_t else (0.02 * im_f[:, :, 0] + 0.18 * im_f[:, :, 1] + 0.80 * im_f[:, :, 2])
                    elif im_f.shape[2] == 3:
                        im_f = 0.02 * im_f[:, :, 0] + 0.18 * im_f[:, :, 1] + 0.80 * im_f[:, :, 2]
                    elif im_f.shape[2] == 1:
                        im_f = im_f[:, :, 0]
                    elif im_f.shape[0] == 4:
                        im_f = (0.02 * im_f[0] + 0.16 * im_f[1] + 0.48 * im_f[2] + 0.34 * im_f[3]) if is_float_t else (0.02 * im_f[0] + 0.18 * im_f[1] + 0.80 * im_f[2])
                    elif im_f.shape[0] == 3:
                        im_f = 0.02 * im_f[0] + 0.18 * im_f[1] + 0.80 * im_f[2]
                    elif im_f.shape[0] == 1:
                        im_f = im_f[0]
                    else:
                        im_f = im_f.mean(dim=-1)
                if im_f.ndim == 2 and min(im_f.shape) >= 2 and im_f.shape != (2, N_HEX_COLS):
                    h_i, w_i = int(im_f.shape[0]), int(im_f.shape[1])
                    if not hasattr(self, "_rf_gpu_cache"):
                        self._rf_gpu_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                    gk = (h_i, w_i, str(im_f.device))
                    rf_g = self._rf_gpu_cache.get(gk)
                    if rf_g is None:
                        w_l, w_c, w_r = self._get_dorsal_rf(h_i, w_i)
                        rf_g = (
                            torch.from_numpy(w_l.astype(np.float32, copy=False)).to(device=im_f.device),
                            torch.from_numpy(w_c.astype(np.float32, copy=False)).to(device=im_f.device),
                            torch.from_numpy(w_r.astype(np.float32, copy=False)).to(device=im_f.device),
                        )
                        self._rf_gpu_cache[gk] = rf_g
                    return torch.stack(((im_f * rf_g[0]).sum(), (im_f * rf_g[1]).sum(), (im_f * rf_g[2]).sum())).detach().cpu().numpy().astype(np.float64)

            im_raw = vision.detach().cpu().numpy() if isinstance(vision, torch.Tensor) else np.asarray(vision)
            is_float_input = bool(np.issubdtype(im_raw.dtype, np.floating))
            im = (im_raw.astype(np.float64) / 255.0) if np.issubdtype(im_raw.dtype, np.integer) else im_raw.astype(np.float64)
            im = np.clip(np.nan_to_num(im, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

            if im.ndim == 3:
                # Dual-peak ocellar Rh2 (420 nm violet-blue) + UV-sensitizing (360 nm) template (Hu 1978; Pollock & Benzer 1988).
                # Parity with CompoundEyeVisionPort: channel 3 is UV only for float RGB+UV inputs (uint8 RGBA alpha is ignored).
                if im.shape[2] == 4:
                    if is_float_input:
                        im = 0.02 * im[:, :, 0] + 0.16 * im[:, :, 1] + 0.48 * im[:, :, 2] + 0.34 * im[:, :, 3]
                    else:
                        im = 0.02 * im[:, :, 0] + 0.18 * im[:, :, 1] + 0.80 * im[:, :, 2]
                elif im.shape[2] == 3:
                    im = 0.02 * im[:, :, 0] + 0.18 * im[:, :, 1] + 0.80 * im[:, :, 2]
                elif im.shape[2] == 1:
                    im = im[:, :, 0]
                elif im.shape[0] == 4:
                    if is_float_input:
                        im = 0.02 * im[0] + 0.16 * im[1] + 0.48 * im[2] + 0.34 * im[3]
                    else:
                        im = 0.02 * im[0] + 0.18 * im[1] + 0.80 * im[2]
                elif im.shape[0] == 3:
                    im = 0.02 * im[0] + 0.18 * im[1] + 0.80 * im[2]
                elif im.shape[0] == 1:
                    im = im[0]
                else:
                    im = im.mean(axis=-1)

            if im.ndim == 2 and im.shape == (2, N_HEX_COLS):
                dorsal = _HEX_Y_REL > 0.45
                ant_med = (_HEX_Y_REL > 0.25) & (_HEX_X_REL > 0.35)
                i_l = float(im[0, dorsal].mean())
                i_r = float(im[1, dorsal].mean())
                i_c = 0.5 * (float(im[0, ant_med].mean()) + float(im[1, ant_med].mean()))
                return np.array([i_l, i_c, i_r], dtype=np.float64)

            if im.ndim == 2 and min(im.shape) >= 2:
                w_l, w_c, w_r = self._get_dorsal_rf(im.shape[0], im.shape[1])
                return np.array([
                    float((im * w_l).sum()),
                    float((im * w_c).sum()),
                    float((im * w_r).sum()),
                ], dtype=np.float64)

        r_hw_valid: np.ndarray | None = None
        if R_head_world is not None:
            r_raw = (
                R_head_world.detach().cpu().numpy().astype(np.float64)
                if isinstance(R_head_world, torch.Tensor)
                else np.asarray(R_head_world, dtype=np.float64)
            )
            if r_raw.size == 9 and np.all(np.isfinite(r_raw)):
                r_hw_valid = r_raw.reshape(3, 3)

        if r_hw_valid is not None or (
            body_pose
            and isinstance(body_pose, Mapping)
            and any(k in body_pose for k in ("thorax_quat", "quat", "head_angles_rad"))
        ):
            has_world_quat = bool(
                body_pose
                and isinstance(body_pose, Mapping)
                and (
                    ("thorax_quat" in body_pose and body_pose["thorax_quat"] is not None)
                    or ("quat" in body_pose and body_pose["quat"] is not None)
                )
            )
            if r_hw_valid is None and not has_world_quat:
                ha = np.asarray(body_pose["head_angles_rad"], dtype=np.float64).reshape(-1)
                if ha.size >= 3 and np.all(np.isfinite(ha[:3])):
                    pitch_r, roll_r = float(ha[1]), float(ha[2])
                    i_l = float(np.clip(0.35 - 0.28 * math.sin(roll_r) + 0.10 * math.sin(pitch_r), 0.0, 1.0))
                    i_r = float(np.clip(0.35 + 0.28 * math.sin(roll_r) + 0.10 * math.sin(pitch_r), 0.0, 1.0))
                    i_c = float(np.clip(0.35 - 0.28 * math.sin(pitch_r), 0.0, 1.0))
                    return np.array([i_l, i_c, i_r], dtype=np.float64)
            else:
                if r_hw_valid is not None:
                    r_hw = r_hw_valid
                else:
                    r_hw = (
                        _quat_to_rotmat_np(body_pose["thorax_quat"])
                        if ("thorax_quat" in body_pose and body_pose["thorax_quat"] is not None)
                        else _quat_to_rotmat_np(body_pose["quat"])
                    )
                    if "head_angles_rad" in body_pose and body_pose["head_angles_rad"] is not None:
                        ha = np.asarray(body_pose["head_angles_rad"], dtype=np.float64).reshape(-1)
                        if ha.size >= 3 and np.all(np.isfinite(ha[:3])):
                            r_hw = r_hw @ _euler_ypr_to_rotmat_np(float(ha[0]), float(ha[1]), float(ha[2]))
                if np.all(np.isfinite(r_hw)):
                    # World zenith [0, 0, 1] expressed in 3D head frame -> exact world-frame ocellar pitch & roll
                    z_head = r_hw[2, :]  # R_head_world^T @ [0, 0, 1]^T
                    pitch_w = math.asin(float(np.clip(-z_head[0], -1.0, 1.0)))
                    roll_w = math.atan2(float(z_head[1]), float(z_head[2]))
                    i_l = float(np.clip(0.35 - 0.28 * math.sin(roll_w) + 0.10 * math.sin(pitch_w), 0.0, 1.0))
                    i_r = float(np.clip(0.35 + 0.28 * math.sin(roll_w) + 0.10 * math.sin(pitch_w), 0.0, 1.0))
                    i_c = float(np.clip(0.35 - 0.28 * math.sin(pitch_w), 0.0, 1.0))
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
        self._ocg_lr_idx_gpu = None
        self._ocg_lr_side_gpu = None
        self._ocg_all_gpu = None
        ext_ge = getattr(engine, "_ext_ge", None)
        if isinstance(ext_ge, torch.Tensor) and ext_ge.device.type == "cuda":
            dev = ext_ge.device
            if self._ocg_left.size > 0 or self._ocg_right.size > 0:
                idx_both = np.concatenate([self._ocg_left, self._ocg_right])
                side_both = np.concatenate([
                    np.zeros(self._ocg_left.size, dtype=np.int64),
                    np.ones(self._ocg_right.size, dtype=np.int64),
                ])
                self._ocg_lr_idx_gpu = torch.as_tensor(idx_both, dtype=torch.long, device=dev)
                self._ocg_lr_side_gpu = torch.as_tensor(side_both, dtype=torch.long, device=dev)
                self._ocg_g4_cpu = torch.zeros(4, dtype=torch.float32, pin_memory=(dev.type == "cuda"))
                self._ocg_g4_gpu = torch.zeros(4, dtype=torch.float32, device=dev)
            if self._ocg_all.size > 0:
                self._ocg_all_gpu = torch.as_tensor(self._ocg_all, dtype=torch.long, device=dev)

    @torch.no_grad()
    def step_1ms(
        self,
        engine: Any,
        *,
        ocelli: np.ndarray | Sequence[float] | None = None,
        vision: np.ndarray | torch.Tensor | None = None,
        body_pose: Any | None = None,
        R_head_world: np.ndarray | torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Advance dorsal ocelli by `1 ms` and modulate `"OCG"` (histaminergic) & `"DNp28"` (sign-inverted roll/pitch)."""
        self._ensure_engine_bindings(engine)
        p = self.cfg
        i_o = self.extract_dorsal_irradiance(
            ocelli=ocelli, vision=vision, body_pose=body_pose, R_head_world=R_head_world
        )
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
        if self._ocg_lr_idx_gpu is not None and self._ocg_lr_side_gpu is not None:
            if hasattr(self, "_ocg_g4_gpu") and hasattr(self, "_ocg_g4_cpu"):
                g4 = self._ocg_g4_cpu
                g4[0] = ge_l
                g4[1] = ge_r
                g4[2] = gi_l
                g4[3] = gi_r
                self._ocg_g4_gpu.copy_(g4, non_blocking=(self._ocg_g4_gpu.device.type == "cuda"))
                ge_2 = self._ocg_g4_gpu[:2]
                gi_2 = self._ocg_g4_gpu[2:4]
            else:
                ge_2 = torch.tensor([ge_l, ge_r], dtype=torch.float32, device=self._ocg_lr_idx_gpu.device)
                gi_2 = torch.tensor([gi_l, gi_r], dtype=torch.float32, device=self._ocg_lr_idx_gpu.device)
            engine.add_external_conductance(
                self._ocg_lr_idx_gpu,
                g_exc_nS=ge_2.index_select(0, self._ocg_lr_side_gpu),
                g_inh_nS=gi_2.index_select(0, self._ocg_lr_side_gpu),
            )
            n_targets = int(self._ocg_lr_idx_gpu.numel())
            mean_ge = ge_l * len(self._ocg_left) + ge_r * len(self._ocg_right)
            mean_gi = gi_l * len(self._ocg_left) + gi_r * len(self._ocg_right)
        else:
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

        # Second-order DNp28 (oDN1) is driven strictly via OCG -> DNp28 synapses whenever OCG is present
        # (Suver et al. 2016); only use direct fallback in minimal presets lacking OCG interneurons.
        if not has_ocg:
            dnp_gi_l = 0.85 * gi_l
            dnp_gi_r = 0.85 * gi_r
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
