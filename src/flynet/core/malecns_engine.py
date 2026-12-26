"""Unified 1.0 ms CPU & CUDA MaleCNS v1.0 Whole-CNS Biophysical Engine.

Supports all three FlyNet presets (`"full_malecns"`, `"fast_75k"`, `"lite_6k"`)
compiled from the real Janelia MaleCNS v1.0 connectome (`164,587` traced neurons):
  - Single-SpMV `(3N, D*N)` 3-NT (`nAChR`, `Rdl GABA_A / Ort HisCl1`, `GluCla`) x
    3D distance-delay chemical synaptic propagation.
  - 24-family FlyCellAtlas two-compartment (`V_d`, `V_s`) unipolar COBA-2C neurons
    with Rush-Larsen `Shaker/Shal (Kv4)` I_A + split `BK (3ms) / dSK (25ms) / KCNQ (90ms)`.
  - Continuous non-spiking graded vesicular release on FlyCellAtlas `Para/DmNav`-low
    optic-lobe cells (`R1-R8`, `L1-L5`, `Mi/Tm`, `C/Am/Lawf`, `T4/T5`) and giant
    `APL` / `DPM` interneurons feeding directly into the exact same 3-NT CSR matrix.
  - Pan-CNS `ShakB/Innexin` ohmic & rectifying electrical gap-junction Laplacian.
  - Whole-MB `KC <-> KC` `mAChR-B` slow GIRK K+ inhibition.
  - Wireless `OA / 5-HT / DA` monoaminergic GPCR arousal modulation.
  - Uniform inhibitable Ornstein-Uhlenbeck (OU) miniature synaptic background noise.
"""
from __future__ import annotations

import math
import re
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from flynet.core.flycellatlas_biophysics import ENGINE_BIOPHYSICS_DEFAULTS
from flynet.data.loader import (
    LEG_NAMES_6,
    MN_POOL_NAMES,
    SENSORY_CHANNELS_10,
    load_preset_tables,
)
from flynet.types import FlyConfig, PresetName

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta state.*")


@torch.jit.script
def _fused_coba2c_soma_dend_step(
    v_d: torch.Tensor,
    v_s: torch.Tensor,
    m_a: torch.Tensor,
    h_a: torch.Tensor,
    g_bk: torch.Tensor,
    g_dsk: torch.Tensor,
    g_kcnq: torch.Tensor,
    ref: torch.Tensor,
    x_stp: torch.Tensor,
    u_stp: torch.Tensor,
    last_spikes_col: torch.Tensor,
    graded_release_col: torch.Tensor,
    g_ach: torch.Tensor,
    ge_bg: torch.Tensor,
    g_tonic: torch.Tensor,
    ge_mod: torch.Tensor,
    g_gaba: torch.Tensor,
    gi_bg: torch.Tensor,
    g_glucl: torch.Tensor,
    g_ld: torch.Tensor,
    g_ld_el: torch.Tensor,
    ggap_d_tot: torch.Tensor,
    igap_d: torch.Tensor,
    g_ls: torch.Tensor,
    g_ls_el: torch.Tensor,
    ggap_s_tot: torch.Tensor,
    igap_s: torch.Tensor,
    gk_extra: torch.Tensor,
    g_c: torch.Tensor,
    inv_cd: torch.Tensor,
    inv_cs: torch.Tensor,
    v_rst: torch.Tensor,
    v_th: torch.Tensor,
    t_ref: torch.Tensor,
    is_spiking_bool: torch.Tensor,
    is_graded_bool: torch.Tensor,
    dg_bk: torch.Tensor,
    dg_dsk: torch.Tensor,
    dg_kcnq: torch.Tensor,
    gbar_a: torch.Tensor,
    u_stp_0: torch.Tensor,
    inv_u_stp_0: torch.Tensor,
    has_fac_stp: torch.Tensor,
    grade_gain: torch.Tensor,
    grade_v_half: torch.Tensor,
    grade_inv_k: torch.Tensor,
    grade_r_rest: torch.Tensor,
    ext_i_d_pA: torch.Tensor,
    ext_i_s_pA: torch.Tensor,
    has_ext_input: bool,
    enable_stp: bool,
    q_bk: float,
    q_dsk: float,
    q_kcnq: float,
    shal_v_half_m: float,
    shal_inv_k_m: float,
    shal_v_half_h: float,
    shal_inv_k_h: float,
    q_ma: float,
    q_ha: float,
    e_gaba: float,
    e_glucl: float,
    e_k: float,
    q_rec_stp: torch.Tensor,
    q_fac_stp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TorchScript-fused 1.0 ms COBA-2C + Kv4 Shal + BK/dSK/KCNQ + STP + Graded Release kernel."""
    g_bk_d = g_bk * q_bk
    g_dsk_d = g_dsk * q_dsk
    g_kcnq_d = g_kcnq * q_kcnq

    m_inf = torch.sigmoid((v_s - shal_v_half_m) * shal_inv_k_m)
    h_inf = torch.sigmoid(-(v_s - shal_v_half_h) * shal_inv_k_h)
    m_a_n = (m_a - m_inf) * q_ma + m_inf
    h_a_n = (h_a - h_inf) * q_ha + h_inf
    g_a = gbar_a * (m_a_n * m_a_n * m_a_n) * h_a_n

    ge_tot = g_ach + ge_bg + g_tonic + ge_mod
    gi_tot = g_gaba + gi_bg
    g_d_sum = g_ld + ge_tot + gi_tot + g_glucl + ggap_d_tot + g_c
    i_d_rev = g_ld_el + gi_tot * e_gaba + g_glucl * e_glucl + igap_d

    gk_tot = g_a + g_bk_d + g_dsk_d + g_kcnq_d + gk_extra
    g_s_sum = g_ls + gk_tot + ggap_s_tot + g_c
    i_s_rev = g_ls_el + gk_tot * e_k + igap_s

    if has_ext_input:
        i_d_rev = i_d_rev + ext_i_d_pA
        i_s_rev = i_s_rev + ext_i_s_pA

    a11 = 1.0 + inv_cd * g_d_sum
    a12 = -inv_cd * g_c
    a21 = -inv_cs * g_c
    a22 = 1.0 + inv_cs * g_s_sum
    rhs_d = v_d + inv_cd * i_d_rev
    rhs_s = v_s + inv_cs * i_s_rev
    inv_det = 1.0 / (a11 * a22 - a12 * a21)

    vd_act = (a22 * rhs_d - a12 * rhs_s) * inv_det
    vs_act = (-a21 * rhs_d + a11 * rhs_s) * inv_det

    in_ref = ref > 0.0
    vd_ref = (rhs_d + inv_cd * g_c * v_rst) / a11
    v_d_n = torch.clamp(torch.where(in_ref, vd_ref, vd_act), -85.0, 20.0)
    v_s_pre = torch.clamp(torch.where(in_ref, v_rst, vs_act), -85.0, 20.0)
    ref_d = torch.clamp(ref - 1.0, min=0.0)

    sp = (~in_ref) & is_spiking_bool & (v_s_pre >= v_th)
    sp_f = sp.to(dtype=torch.float32)
    v_s_n = torch.where(sp, v_rst, v_s_pre)
    ref_n = torch.where(sp, t_ref, ref_d)

    g_bk_n = g_bk_d + sp_f * dg_bk
    g_dsk_n = g_dsk_d + sp_f * dg_dsk
    g_kcnq_n = g_kcnq_d + sp_f * dg_kcnq

    if enable_stp:
        x_d = (x_stp - 1.0) * q_rec_stp + 1.0
        u_d = (u_stp - u_stp_0) * q_fac_stp + u_stp_0
        u_plus = torch.where(has_fac_stp, u_d + u_stp_0 * (1.0 - u_d), u_stp_0)
        sp_eff = sp_f * (u_plus * x_d * inv_u_stp_0)
        u_stp_n = torch.where(sp, u_plus, u_d)
        x_stp_n = torch.where(sp, x_d * (1.0 - u_plus), x_d)
        u_stp.copy_(u_stp_n)
        x_stp.copy_(x_stp_n)
    else:
        sp_eff = sp_f

    r_grade = torch.where(
        is_graded_bool,
        grade_gain * torch.clamp(torch.sigmoid((v_d_n - grade_v_half) * grade_inv_k) - grade_r_rest, min=0.0),
        torch.zeros_like(v_d_n),
    )
    a_eff = torch.where(is_graded_bool, r_grade, sp_eff)

    v_d.copy_(v_d_n)
    v_s.copy_(v_s_n)
    m_a.copy_(m_a_n)
    h_a.copy_(h_a_n)
    g_bk.copy_(g_bk_n)
    g_dsk.copy_(g_dsk_n)
    g_kcnq.copy_(g_kcnq_n)
    ref.copy_(ref_n)
    last_spikes_col.copy_(sp_f)
    graded_release_col.copy_(r_grade)
    return sp, sp_f, a_eff

# Canonical Ellipsoid Body 16-wedge PB-glomerulus ring order (Hulse et al., eLife 2021)
_EPG_WEDGE_ORDER: dict[str, int] = {
    "L1": 0,  "R8": 1,  "L2": 2,  "R7": 3,
    "L3": 4,  "R6": 5,  "L4": 6,  "R5": 7,
    "L5": 8,  "R4": 9,  "L6": 10, "R3": 11,
    "L7": 12, "R2": 13, "L8": 14, "R1": 15,
    "L9": 14, "R9": 1,  # EPGt boundary tiles
}
_EPG_GLOM_RE = re.compile(r"_([LR][1-9])\b")

# Canonical group query aliases -> atlas `idx_<key>` names
_CANONICAL_GROUP_MAP: dict[str, str] = {
    "r1-r6": "R1_R6",
    "r1_r6": "R1_R6",
    "r7": "R7",
    "r8": "R8",
    "dra": "DRA",
    "r1-r8": "ol_sensory",
    "r1_r8": "ol_sensory",
    "ol_sensory": "ol_sensory",
    "photoreceptor": "ol_sensory",
    "photoreceptors": "ol_sensory",
    "vpn": "VPN",
    "visual_projection": "VPN",
    "lptc": "LPTC",
    "ocg": "OCG",
    "ocelli": "OCG",
    "jo-a": "JO_A",
    "jo_a": "JO_A",
    "jo-b": "JO_B",
    "jo_b": "JO_B",
    "jo-ce": "JO_CE",
    "jo_ce": "JO_CE",
    "jo-cdef": "JO_CE",
    "orn": "ORN",
    "vp": "VP",
    "vp1-5": "VP",
    "grn_sweet": "GRN_sweet",
    "grn_water": "GRN_water",
    "grn_bitter": "GRN_bitter",
    "nociceptor": "nociceptor",
    "nociceptors": "nociceptor",
    "lgag": "LgAG",
    "ens": "ENS",
    "sez": "SEZ",
    "kc": "KC",
    "mbon": "MBON",
    "mbon_approach": "MBON_approach",
    "mbon_avoid": "MBON_avoid",
    "dan": "DAN",
    "pam": "PAM",
    "ppl1": "PPL1",
    "ppl2": "PPL2",
    "apl": "APL",
    "dpm": "DPM",
    "epg": "EPG",
    "delta7": "Delta7",
    "pen": "PEN",
    "pfl": "PFL",
    "dn": "DN",
    "an": "AN",
    "dn_forward": "DN_forward",
    "dn_turn_l": "DN_turn_L",
    "dn_turn_r": "DN_turn_R",
    "dn_escape": "DN_escape",
    "dn_halt": "DN_halt",
    "dn_groom": "DN_groom",
    "dn_wing_l": "DN_wing_L",
    "dn_wing_r": "DN_wing_R",
    "mn_per": "MN_PER",
    "mn_6leg": "MN_6leg",
    "sn_10ch": "SN_10ch",
    "gf": "DNp01_GF",
    "dnp01_gf": "DNp01_GF",
    "ttmn": "TTMn",
    "psi": "PSI",
    "in19a_09a": "IN19A_09A",
}


class MaleCNSEngine:
    """Task-agnostic 1.0 ms biophysical whole-CNS engine for Janelia MaleCNS v1.0."""

    def __init__(
        self,
        preset: PresetName | None = None,
        device: str | torch.device | None = None,
        *,
        config: FlyConfig | None = None,
        data_dir: Path | str | None = None,
        min_syn: int = 5,
        n_delay_bins: int = 5,
        enable_stp: bool = True,
        enable_gap_junctions: bool | None = None,
        enable_machrb: bool = True,
        enable_neuromodulators: bool | None = None,
        enable_ou_noise: bool | None = None,
        ou_noise_scale: float | None = None,
        seed: int | None = None,
        force_rebuild: bool = False,
    ) -> None:
        cfg = config or FlyConfig()
        self.preset: PresetName = preset if preset is not None else cfg.preset
        dev_arg = device if device is not None else cfg.device
        if isinstance(dev_arg, str) and dev_arg.lower() == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(dev_arg)

        self.params = dict(ENGINE_BIOPHYSICS_DEFAULTS)
        self.dt_ms = float(self.params["dt_ms"])
        self.enable_stp = bool(enable_stp)
        self.enable_gap_junctions = bool(cfg.enable_gap_junctions if enable_gap_junctions is None else enable_gap_junctions)
        self.enable_machrb = bool(enable_machrb)
        self.enable_neuromodulators = bool(cfg.enable_neuromodulators if enable_neuromodulators is None else enable_neuromodulators)
        self.enable_ou_noise = bool(cfg.ambient_world_noise if enable_ou_noise is None else enable_ou_noise)
        self.ou_noise_scale = float(cfg.ou_noise_scale if ou_noise_scale is None else ou_noise_scale)
        self.seed = int(cfg.seed if seed is None else seed)
        self.gen = torch.Generator(device=self.device)

        use_data_dir = data_dir if data_dir is not None else cfg.data_dir
        t, atlas = load_preset_tables(
            preset=self.preset,
            data_dir=use_data_dir,
            min_syn=min_syn,
            n_delay_bins=n_delay_bins,
            force_rebuild=force_rebuild,
        )
        self.tables_np = t
        self.atlas: dict[str, Any] = atlas
        self.num_neurons: int = int(t["n_neurons"][0])
        self.n_neurons: int = self.num_neurons
        self.n_delay_bins: int = int(t["n_delay_bins"][0])

        # Public metadata arrays
        self.body_ids: np.ndarray = t["body_ids"].astype(np.int64, copy=False)
        self.cell_types: list[str] = [str(x) for x in t["cell_types"]]
        self.superclasses: list[str] = [str(x) for x in t["superclasses"]]
        self.sides: list[str] = [str(x) for x in t["sides"]]
        self._instances: list[str] = [str(x) for x in t["instances"]]
        self._flywire_types: list[str] = [str(x) for x in t["flywire_types"]]
        self._manc_types: list[str] = [str(x) for x in t["manc_types"]]
        self._synonyms: list[str] = [str(x) for x in t["synonyms"]]

        # Fast lookup indices for `resolve_indices(...)`
        self._bid_to_idx: dict[int, int] = {int(b): i for i, b in enumerate(self.body_ids)}
        self._type_to_idx: dict[str, list[int]] = {}
        self._type_lower_to_idx: dict[str, list[int]] = {}
        for i, (ct, fw, mt) in enumerate(zip(self.cell_types, self._flywire_types, self._manc_types)):
            for key in (ct, fw, mt):
                if key:
                    self._type_to_idx.setdefault(key, []).append(i)
                    self._type_lower_to_idx.setdefault(key.lower(), []).append(i)
        self._resolve_cache: dict[tuple[str, str | None], np.ndarray] = {}

        dev = self.device
        dt = self.dt_ms
        n = self.num_neurons
        d_bins = self.n_delay_bins

        # 1. Unified (3N, D*N) 3-NT x D-delay CSR
        self.w_tri_gpu = torch.sparse_csr_tensor(
            torch.from_numpy(t["w_tri_indptr"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["w_tri_indices"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["w_tri_data"]).to(device=dev, dtype=torch.float32),
            size=(3 * n, d_bins * n),
            device=dev,
        )
        self.km_csr_pos = torch.from_numpy(t["km_csr_pos"]).to(device=dev, dtype=torch.long)
        self.km_orig_w = (
            self.w_tri_gpu.values().index_select(0, self.km_csr_pos).clone()
            if self.km_csr_pos.numel() > 0
            else torch.zeros(0, dtype=torch.float32, device=dev)
        )

        # 2. KC mAChR-B slow GIRK K+ CSR
        self.kc_i = torch.from_numpy(t["idx_KC"]).to(device=dev, dtype=torch.long)
        self.n_kc = int(self.kc_i.numel())
        self.w_machrb_gpu = torch.sparse_csr_tensor(
            torch.from_numpy(t["w_machrb_indptr"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["w_machrb_indices"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["w_machrb_data"]).to(device=dev, dtype=torch.float32),
            size=(self.n_kc, self.n_kc),
            device=dev,
        )

        # 3. Pan-CNS ohmic + rectifying ShakB/Innexin gap junctions
        self.gap_d_csr = torch.sparse_csr_tensor(
            torch.from_numpy(t["gap_d_indptr"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["gap_d_indices"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["gap_d_data"]).to(device=dev, dtype=torch.float32),
            size=(n, n),
            device=dev,
        )
        self.gap_s_csr = torch.sparse_csr_tensor(
            torch.from_numpy(t["gap_s_indptr"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["gap_s_indices"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["gap_s_data"]).to(device=dev, dtype=torch.float32),
            size=(n, n),
            device=dev,
        )
        self.gap_d_sum_base = torch.from_numpy(t["gap_d_sum"]).to(device=dev, dtype=torch.float32).unsqueeze(1)
        self.gap_s_sum_base = torch.from_numpy(t["gap_s_sum"]).to(device=dev, dtype=torch.float32).unsqueeze(1)

        r_is_d = t["rect_is_d"].astype(bool)
        self.rect_d_u = torch.from_numpy(t["rect_u"][r_is_d]).to(device=dev, dtype=torch.long)
        self.rect_d_v = torch.from_numpy(t["rect_v"][r_is_d]).to(device=dev, dtype=torch.long)
        self.rect_d_gmin = torch.from_numpy(t["rect_gmin"][r_is_d]).to(device=dev, dtype=torch.float32)
        self.rect_d_gspan = torch.from_numpy(t["rect_gmax"][r_is_d] - t["rect_gmin"][r_is_d]).to(device=dev, dtype=torch.float32)

        self.rect_s_u = torch.from_numpy(t["rect_u"][~r_is_d]).to(device=dev, dtype=torch.long)
        self.rect_s_v = torch.from_numpy(t["rect_v"][~r_is_d]).to(device=dev, dtype=torch.long)
        self.rect_s_gmin = torch.from_numpy(t["rect_gmin"][~r_is_d]).to(device=dev, dtype=torch.float32)
        self.rect_s_gspan = torch.from_numpy(t["rect_gmax"][~r_is_d] - t["rect_gmin"][~r_is_d]).to(device=dev, dtype=torch.float32)

        # 4. Per-neuron 24-family FlyCellAtlas COBA-2C + graded release tensors (N, 1)
        def _col(name: str) -> torch.Tensor:
            return torch.from_numpy(t[name]).to(device=dev, dtype=torch.float32).unsqueeze(1)

        self.inv_cd = dt / _col("c_d")
        self.inv_cs = dt / _col("c_s")
        self.g_ld = _col("g_ld")
        self.g_ls = _col("g_ls")
        self.g_c = _col("g_c")
        self.e_l = _col("e_l")
        self.v_th = _col("v_th")
        self.v_rst = _col("v_rst")
        self.t_ref = _col("t_ref")
        self.gbar_a = _col("gbar_a")
        self.dg_bk = _col("dg_bk")
        self.dg_dsk = _col("dg_dsk")
        self.dg_kcnq = _col("dg_kcnq")
        self.is_spiking_bool = torch.from_numpy(t["is_spiking"] > 0.5).to(device=dev).unsqueeze(1)
        self.is_graded_bool = torch.from_numpy(t["is_graded"] > 0.5).to(device=dev).unsqueeze(1)
        self.grade_v_half = _col("grade_v_half")
        self.grade_inv_k = 1.0 / torch.clamp(_col("grade_k_slope"), min=0.1)
        self.grade_gain = _col("grade_gain")
        self.grade_r_rest = _col("grade_r_rest")
        self.g_tonic = _col("g_tonic")
        self.g_ld_el = self.g_ld * self.e_l
        self.g_ls_el = self.g_ls * self.e_l

        # 5. Exponential decay constants
        self.q_ach = math.exp(-dt / float(self.params["tau_ach_ms"]))
        self.q_gaba = math.exp(-dt / float(self.params["tau_gaba_ms"]))
        self.q_glucl = math.exp(-dt / float(self.params["tau_glucl_ms"]))
        self.q_ma = math.exp(-dt / float(self.params["tau_ma_ms"]))
        self.q_ha = math.exp(-dt / float(self.params["tau_ha_ms"]))
        self.q_bk = math.exp(-dt / float(self.params["tau_bk_ms"]))
        self.q_dsk = math.exp(-dt / float(self.params["tau_dsk_ms"]))
        self.q_kcnq = math.exp(-dt / float(self.params["tau_kcnq_ms"]))
        self.q_machrb = math.exp(-dt / float(self.params["tau_machrb_ms"]))
        self.q_epg_rate = math.exp(-dt / 25.0)

        self.e_gaba = float(self.params["e_gaba_mv"])
        self.e_glucl = float(self.params["e_glucl_mv"])
        self.e_k = float(self.params["e_k_mv"])
        self.shal_v_half_m = float(self.params["shal_v_half_m_mv"])
        self.shal_inv_k_m = 1.0 / float(self.params["shal_k_m_mv"])
        self.shal_v_half_h = float(self.params["shal_v_half_h_mv"])
        self.shal_inv_k_h = 1.0 / float(self.params["shal_k_h_mv"])
        self.rect_v_half = float(self.params["rect_v_half_mv"])
        self.rect_inv_k = 1.0 / float(self.params["rect_k_mv"])

        # 6. O(N) Presynaptic Tsodyks-Markram STP
        self.u_stp_0 = _col("u_stp_0")
        self.inv_u_stp_0 = 1.0 / torch.clamp(self.u_stp_0, min=1e-4)
        tau_rec = _col("tau_rec_stp")
        tau_fac = _col("tau_fac_stp")
        self.q_rec_stp = torch.exp(-dt / torch.clamp(tau_rec, min=1.0))
        self.has_fac_stp = tau_fac > 0.5
        self.q_fac_stp = torch.where(
            self.has_fac_stp, torch.exp(-dt / torch.clamp(tau_fac, min=1.0)), torch.zeros_like(tau_fac)
        )

        # 7. Wireless GPCR pools
        def _lidx(k: str) -> torch.Tensor:
            return torch.from_numpy(t[k]).to(device=dev, dtype=torch.long)

        def _fvec(k: str) -> torch.Tensor:
            return torch.from_numpy(t[k]).to(device=dev, dtype=torch.float32)

        self.oa_vuma1_src, self.oa_vuma1_tgt, self.oa_vuma1_w = _lidx("oa_vuma1_src"), _lidx("oa_vuma1_tgt"), _fvec("oa_vuma1_w")
        self.oa_optic_src, self.oa_optic_tgt, self.oa_optic_w = _lidx("oa_optic_src"), _lidx("oa_optic_tgt"), _fvec("oa_optic_w")
        self.s5ht_al_src, self.s5ht_al_tgt, self.s5ht_al_w = _lidx("s5ht_al_src"), _lidx("s5ht_al_tgt"), _fvec("s5ht_al_w")
        self.s5ht_cx_src, self.s5ht_cx_tgt, self.s5ht_cx_w = _lidx("s5ht_cx_src"), _lidx("s5ht_cx_tgt"), _fvec("s5ht_cx_w")
        self.da_cx_src, self.da_cx_tgt, self.da_cx_w = _lidx("da_cx_src"), _lidx("da_cx_tgt"), _fvec("da_cx_w")
        self.da_ppl2_src, self.da_ppl2_tgt, self.da_ppl2_w = _lidx("da_ppl2_src"), _lidx("da_ppl2_tgt"), _fvec("da_ppl2_w")

        self.q_oa_vuma1 = math.exp(-dt / float(self.params["tau_oa_vuma1_ms"]))
        self.q_oa_optic = math.exp(-dt / float(self.params["tau_oa_optic_ms"]))
        self.q_5ht_al = math.exp(-dt / float(self.params["tau_5ht_al_ms"]))
        self.q_5ht_cx = math.exp(-dt / float(self.params["tau_5ht_cx_ms"]))
        self.q_da_cx = math.exp(-dt / float(self.params["tau_da_cx_ms"]))
        self.q_da_ppl2 = math.exp(-dt / float(self.params["tau_da_ppl2_ms"]))

        # 8. Uniform inhibitable OU miniature synaptic conductance noise
        self.q_bg = math.exp(-dt / float(self.params["tau_bg_ms"]))
        ou_s = self.ou_noise_scale if self.enable_ou_noise else 0.0
        ou_diff = math.sqrt(max(0.0, 1.0 - self.q_bg * self.q_bg))
        self.ou_drift_e = self.g_ld * (float(self.params["ou_mu_e_rel"]) * (1.0 - self.q_bg) * ou_s)
        self.ou_std_e = self.g_ld * (float(self.params["ou_sigma_e_rel"]) * ou_diff * ou_s)
        self.ou_drift_i = self.g_ld * (float(self.params["ou_mu_i_rel"]) * (1.0 - self.q_bg) * ou_s)
        self.ou_std_i = self.g_ld * (float(self.params["ou_sigma_i_rel"]) * ou_diff * ou_s)

        # 9. Ellipsoid Body EPG compass wedge angles
        epg_idx_np = t["idx_EPG"].astype(np.int64)
        epg_angles = np.zeros(len(epg_idx_np), dtype=np.float32)
        for k, g_i in enumerate(epg_idx_np):
            m = _EPG_GLOM_RE.search(self._instances[int(g_i)])
            w_id = _EPG_WEDGE_ORDER.get(m.group(1), k % 16) if m else (k % 16)
            epg_angles[k] = float(-math.pi + (2.0 * math.pi * w_id) / 16.0)
        self._epg_idx_t = torch.from_numpy(epg_idx_np).to(device=dev, dtype=torch.long)
        self._epg_cos_t = torch.from_numpy(np.cos(epg_angles)).to(device=dev, dtype=torch.float32)
        self._epg_sin_t = torch.from_numpy(np.sin(epg_angles)).to(device=dev, dtype=torch.float32)

        # Landmark index tensors
        self.mbon_i = _lidx("idx_MBON")
        self.dan_i = _lidx("idx_DAN")
        self.apl_i = _lidx("idx_APL")
        self.dpm_i = _lidx("idx_DPM")
        self.dn_i = _lidx("idx_DN")

        # Pre-allocate all dynamic state & scratch buffers
        self._alloc_state_buffers()
        self.reset_state()

    def _alloc_state_buffers(self) -> None:
        n = self.num_neurons
        d_bins = self.n_delay_bins
        dev = self.device

        self._v_d = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self._v_s = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.v_dend_mV = self._v_d.squeeze(1)
        self.v_soma_mV = self._v_s.squeeze(1)

        self.m_a = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.h_a = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.g_bk = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_dsk = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_kcnq = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.ref = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self.g_ach = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_gaba = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_glucl = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self.ge_bg = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.gi_bg = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._xi_e = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self._xi_i = torch.empty((n, 1), dtype=torch.float32, device=dev)

        # External input staging buffers (cleared at end of each `step_1ms`)
        self._ext_ge = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_gi = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_i_d_pA = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_i_s_pA = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._has_ext_input = False

        self.sp_stack = torch.zeros((d_bins * n, 1), dtype=torch.float32, device=dev)
        self._last_spikes_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._graded_release_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.last_spikes = self._last_spikes_col.squeeze(1)
        self.graded_release = self._graded_release_col.squeeze(1)

        self.x_stp = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.u_stp = self.u_stp_0.clone()
        self.gk_machrb = torch.zeros((self.n_kc, 1), dtype=torch.float32, device=dev)
        self._epg_trace = torch.zeros(self._epg_idx_t.numel(), dtype=torch.float32, device=dev)

        # Scratch buffers
        self._ge_mod = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._gk_extra = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._igap_d = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._igap_s = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ggap_d_tot = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ggap_s_tot = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._sp_kc_col = torch.zeros((self.n_kc, 1), dtype=torch.float32, device=dev)

        # Wireless GPCR scalars
        self.c_oa_vuma1 = torch.zeros(1, dtype=torch.float32, device=dev)
        self.c_oa_optic = torch.zeros(1, dtype=torch.float32, device=dev)
        self.c_5ht_al = torch.zeros(1, dtype=torch.float32, device=dev)
        self.c_5ht_cx = torch.zeros(1, dtype=torch.float32, device=dev)
        self.c_da_cx = torch.zeros(1, dtype=torch.float32, device=dev)
        self.c_da_ppl2 = torch.zeros(1, dtype=torch.float32, device=dev)
        self.oa_optic_gain = torch.ones(1, dtype=torch.float32, device=dev)

        self.sp_cnt = torch.zeros((n, 1), dtype=torch.int32, device=dev)
        self.sim_time_ms: float = 0.0

    # -----------------------------------------------------------------------
    # Public Organ, Retinotopy, Glomerulus, Motor & Sensory Query API
    # -----------------------------------------------------------------------
    def _filter_side(self, idx: np.ndarray, side: str | None) -> np.ndarray:
        if side is None or len(idx) == 0:
            return idx
        s = side.strip().upper()
        if s in ("L", "LEFT"):
            s = "L"
        elif s in ("R", "RIGHT"):
            s = "R"
        else:
            return idx
        sides_arr = self.tables_np["sides"]
        return idx[sides_arr[idx] == s]

    def resolve_indices(
        self,
        query: int | np.integer | str | Sequence[int | np.integer | str],
        side: str | None = None,
    ) -> np.ndarray:
        """Resolve a bodyId, canonical group name, cell_type, prefix/substring, or sequence into local int64 indices."""
        if isinstance(query, (int, np.integer)):
            loc = self._bid_to_idx.get(int(query), -1)
            arr = np.array([loc], dtype=np.int64) if loc >= 0 else np.zeros(0, dtype=np.int64)
            return self._filter_side(arr, side)

        if isinstance(query, str):
            q_strip = query.strip()
            cache_key = (q_strip, side)
            if cache_key in self._resolve_cache:
                return self._resolve_cache[cache_key].copy()

            q_low = q_strip.lower()
            res: np.ndarray | None = None

            # 1. Canonical organ / functional group
            if q_low in _CANONICAL_GROUP_MAP:
                key = f"idx_{_CANONICAL_GROUP_MAP[q_low]}"
                if key in self.tables_np:
                    res = self.tables_np[key].astype(np.int64, copy=True)

            # 2. Direct `idx_<query>` key in tables
            if res is None and f"idx_{q_strip}" in self.tables_np:
                res = self.tables_np[f"idx_{q_strip}"].astype(np.int64, copy=True)

            # 3. Exact cell_type / flywireType / mancType match (case-sensitive then insensitive)
            if res is None and q_strip in self._type_to_idx:
                res = np.array(self._type_to_idx[q_strip], dtype=np.int64)
            if res is None and q_low in self._type_lower_to_idx:
                res = np.array(self._type_lower_to_idx[q_low], dtype=np.int64)

            # 4. Exact superclass match
            if res is None:
                sc_arr = self.tables_np["superclasses"]
                m_sc = np.where(sc_arr == q_strip)[0]
                if len(m_sc) > 0:
                    res = m_sc.astype(np.int64)

            # 5. Prefix match across cell_types / flywire_types / manc_types
            if res is None:
                pref = [
                    i for i, (ct, fw, mt) in enumerate(zip(self.cell_types, self._flywire_types, self._manc_types))
                    if ct.lower().startswith(q_low) or fw.lower().startswith(q_low) or mt.lower().startswith(q_low)
                ]
                if pref:
                    res = np.array(pref, dtype=np.int64)

            # 6. Substring match across cell_types / flywire_types / manc_types / synonyms
            if res is None:
                sub = [
                    i for i, (ct, fw, mt, sy) in enumerate(
                        zip(self.cell_types, self._flywire_types, self._manc_types, self._synonyms)
                    )
                    if q_low in ct.lower() or q_low in fw.lower() or q_low in mt.lower() or q_low in sy.lower()
                ]
                res = np.array(sub, dtype=np.int64)

            res = np.unique(self._filter_side(res, side))
            self._resolve_cache[cache_key] = res
            return res.copy()

        # Sequence / ndarray of mixed queries
        if isinstance(query, np.ndarray) and np.issubdtype(query.dtype, np.integer):
            # Treat small integers in [0, N) as direct local indices ONLY if none exceed N and
            # caller didn't pass MaleCNS bodyIds; wait: check if all values are valid bodyIds first!
            q_flat = query.ravel()
            if len(q_flat) == 0:
                return np.zeros(0, dtype=np.int64)
            mapped = [self._bid_to_idx[int(b)] for b in q_flat if int(b) in self._bid_to_idx]
            if len(mapped) == len(q_flat):
                return np.unique(self._filter_side(np.array(mapped, dtype=np.int64), side))
            # Otherwise fall through per-element resolution
            parts = [self.resolve_indices(int(x), side=side) for x in q_flat]
            return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)

        parts = [self.resolve_indices(item, side=side) for item in query]
        if not parts:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate(parts)).astype(np.int64)

    def get_retinotopy(self, group: str = "R1-R8") -> dict[str, np.ndarray]:
        """Return retinotopic hex coordinates & subtype/bodyId metadata for `group` (`'R1-R8'` or `'VPN'`)."""
        g = group.strip().lower()
        if g in ("r1-r8", "r1_r8", "ol_sensory", "photoreceptors", "photoreceptor"):
            idx = self.tables_np["idx_ol_sensory"].astype(np.int64)
        elif g in ("vpn", "visual_projection"):
            idx = self.tables_np["idx_VPN"].astype(np.int64)
        else:
            idx = self.resolve_indices(group)
        pr_sub = self.tables_np["pr_subtype"][idx]
        ct_sub = self.tables_np["cell_types"][idx]
        sub_out = np.where(pr_sub != "", pr_sub, ct_sub)
        return {
            "indices": idx,
            "body_ids": self.body_ids[idx].copy(),
            "hex1": self.tables_np["hex1"][idx].astype(np.float32, copy=True),
            "hex2": self.tables_np["hex2"][idx].astype(np.float32, copy=True),
            "side": self.tables_np["sides"][idx].copy(),
            "subtype": sub_out.copy(),
        }

    def get_orn_glomerulus_map(self) -> dict[str, np.ndarray]:
        """Return dict mapping each ORN glomerulus name (e.g. `'DA1'`, `'DM1'`) to local int64 indices."""
        orn_idx = self.tables_np["idx_ORN"].astype(np.int64)
        gmap: dict[str, list[int]] = {}
        for i in orn_idx:
            ct = self.cell_types[int(i)]
            gname = ct[4:] if ct.startswith("ORN_") else ct
            gmap.setdefault(gname, []).append(int(i))
        return {k: np.array(v, dtype=np.int64) for k, v in sorted(gmap.items())}

    def get_leg_mn_pools(self) -> dict[str, dict[str, dict[str, np.ndarray]]]:
        """Return nested dict `leg -> pool -> {'all', 'slow', 'intermediate', 'fast'}` of int64 indices."""
        mn_leg = self.tables_np["mn_leg_id"]
        mn_pool = self.tables_np["mn_pool_id"]
        mn_tier = self.tables_np["mn_tier_id"]
        out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        for li, lg in enumerate(LEG_NAMES_6):
            out[lg] = {}
            for pi, pl in enumerate(MN_POOL_NAMES):
                m = (mn_leg == li) & (mn_pool == pi)
                out[lg][pl] = {
                    "all": np.where(m)[0].astype(np.int64),
                    "slow": np.where(m & (mn_tier == 0))[0].astype(np.int64),
                    "intermediate": np.where(m & (mn_tier == 1))[0].astype(np.int64),
                    "fast": np.where(m & (mn_tier == 2))[0].astype(np.int64),
                }
        return out

    def get_leg_sn_channels(self) -> dict[str, dict[str, np.ndarray]]:
        """Return nested dict `leg -> channel_name -> int64 indices` across all 6 legs x 10 channels."""
        sn_leg = self.tables_np["sn_leg_id"]
        sn_ch = self.tables_np["sn_chan_id"]
        out: dict[str, dict[str, np.ndarray]] = {}
        for li, lg in enumerate(LEG_NAMES_6):
            out[lg] = {}
            for ci, ch in enumerate(SENSORY_CHANNELS_10):
                out[lg][ch] = np.where((sn_leg == li) & (sn_ch == ci))[0].astype(np.int64)
        return out

    # -----------------------------------------------------------------------
    # External Sensory / Optogenetic Input Staging API
    # -----------------------------------------------------------------------
    def _to_index_tensor(self, indices: Any) -> torch.Tensor:
        if isinstance(indices, torch.Tensor):
            return indices.to(device=self.device, dtype=torch.long).reshape(-1)
        if isinstance(indices, str):
            idx_np = self.resolve_indices(indices)
            return torch.from_numpy(idx_np).to(device=self.device, dtype=torch.long)
        if isinstance(indices, (int, np.integer)):
            return torch.tensor([int(indices)], dtype=torch.long, device=self.device)
        idx_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
        return torch.from_numpy(idx_arr).to(device=self.device, dtype=torch.long)

    def _to_val_tensor(self, val: Any, count: int) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            t = val.to(device=self.device, dtype=torch.float32).reshape(-1)
        else:
            t = torch.as_tensor(val, dtype=torch.float32, device=self.device).reshape(-1)
        if t.numel() == 1 and count > 1:
            t = t.expand(count)
        return t

    @torch.no_grad()
    def add_external_conductance(
        self,
        indices: Any,
        g_exc_nS: float | np.ndarray | torch.Tensor | None = None,
        g_inh_nS: float | np.ndarray | torch.Tensor | None = None,
    ) -> None:
        """Accumulate external excitatory/inhibitory dendritic conductance (nS) for the next 1 ms step."""
        idx_t = self._to_index_tensor(indices)
        k = int(idx_t.numel())
        if k == 0:
            return
        if g_exc_nS is not None:
            v = self._to_val_tensor(g_exc_nS, k).clamp_min(0.0).unsqueeze(1)
            self._ext_ge.index_add_(0, idx_t, v)
            self._has_ext_input = True
        if g_inh_nS is not None:
            v = self._to_val_tensor(g_inh_nS, k).clamp_min(0.0).unsqueeze(1)
            self._ext_gi.index_add_(0, idx_t, v)
            self._has_ext_input = True

    @torch.no_grad()
    def add_external_current_pA(
        self,
        indices: Any,
        current_pA: float | np.ndarray | torch.Tensor,
    ) -> None:
        """Accumulate external current injection (pA) for the next 1 ms step.

        Routes current to dendrite for graded non-spiking neurons (e.g. `R1-R8`, `APL`, `DPM`)
        and to SIZ/soma for spiking neurons.
        """
        idx_t = self._to_index_tensor(indices)
        k = int(idx_t.numel())
        if k == 0:
            return
        v = self._to_val_tensor(current_pA, k).unsqueeze(1)
        is_gr = self.is_graded_bool.index_select(0, idx_t)
        self._ext_i_d_pA.index_add_(0, idx_t, torch.where(is_gr, v, torch.zeros_like(v)))
        self._ext_i_s_pA.index_add_(0, idx_t, torch.where(is_gr, torch.zeros_like(v), v))
        self._has_ext_input = True

    @torch.no_grad()
    def apply_kc_mbon_multipliers(self, mult_e: torch.Tensor) -> None:
        """In-place update of all plastic `KC -> MBON` cholinergic CSR weights."""
        if self.km_csr_pos.numel() > 0:
            self.w_tri_gpu.values().index_copy_(0, self.km_csr_pos, self.km_orig_w * mult_e)

    # -----------------------------------------------------------------------
    # Core 1.0 ms Biophysical Stepper
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def reset_state(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.gen.manual_seed(self.seed)

        self._v_d.copy_(self.e_l)
        self._v_s.copy_(self.e_l)
        self.m_a.copy_(torch.sigmoid((self.e_l - self.shal_v_half_m) * self.shal_inv_k_m))
        self.h_a.copy_(torch.sigmoid(-(self.e_l - self.shal_v_half_h) * self.shal_inv_k_h))
        self.g_bk.zero_()
        self.g_dsk.zero_()
        self.g_kcnq.zero_()
        self.ref.zero_()
        self.g_ach.zero_()
        self.g_gaba.zero_()
        self.g_glucl.zero_()

        ou_s = self.ou_noise_scale if self.enable_ou_noise else 0.0
        self.ge_bg.copy_(self.g_ld * (float(self.params["ou_mu_e_rel"]) * ou_s))
        self.gi_bg.copy_(self.g_ld * (float(self.params["ou_mu_i_rel"]) * ou_s))

        self._ext_ge.zero_()
        self._ext_gi.zero_()
        self._ext_i_d_pA.zero_()
        self._ext_i_s_pA.zero_()
        self._has_ext_input = False

        # Pre-seed resting graded release (e.g. L1 tonic GluCla disinhibitor in full_malecns)
        r_init = torch.where(
            self.is_graded_bool,
            self.grade_gain * (torch.sigmoid((self._v_d - self.grade_v_half) * self.grade_inv_k) - self.grade_r_rest).clamp_min(0.0),
            torch.zeros_like(self._v_d),
        )
        self._graded_release_col.copy_(r_init)
        self._last_spikes_col.zero_()
        for b in range(self.n_delay_bins):
            self.sp_stack[b * self.num_neurons : (b + 1) * self.num_neurons].copy_(r_init)
        # Pre-equilibrate resting GluCla from tonic L1 so t=0 starts in exact steady-state
        if float(r_init.max().item()) > 0.0:
            tri0 = torch.sparse.mm(self.w_tri_gpu, self.sp_stack)
            n = self.num_neurons
            self.g_ach.copy_(tri0[:n] / max(1e-6, 1.0 - self.q_ach))
            self.g_gaba.copy_(tri0[n : 2 * n] / max(1e-6, 1.0 - self.q_gaba))
            self.g_glucl.copy_(tri0[2 * n :] / max(1e-6, 1.0 - self.q_glucl))

        self.x_stp.fill_(1.0)
        self.u_stp.copy_(self.u_stp_0)
        self.gk_machrb.zero_()
        self._epg_trace.zero_()

        self.c_oa_vuma1.zero_()
        self.c_oa_optic.zero_()
        self.c_5ht_al.zero_()
        self.c_5ht_cx.zero_()
        self.c_da_cx.zero_()
        self.c_da_ppl2.zero_()
        self.oa_optic_gain.fill_(1.0)

        self.sp_cnt.zero_()
        self.sim_time_ms = 0.0

    @torch.no_grad()
    def step_1ms(self, mb_plasticity: Any = None) -> torch.Tensor:
        """Advance the entire MaleCNS neural engine by 1.0 ms.

        Returns 1D float32 spike vector `(num_neurons,)` (`0.0` or `1.0`).
        Clears all external conductance/current staging buffers before returning.
        """
        n = self.num_neurons
        d_bins = self.n_delay_bins

        # 1. Single-SpMV 3-NT x D-delay chemical synaptic propagation (spiking + graded!)
        tri = torch.sparse.mm(self.w_tri_gpu, self.sp_stack)  # (3N, 1)
        self.g_ach.mul_(self.q_ach).add_(tri[:n])
        self.g_gaba.mul_(self.q_gaba).add_(tri[n : 2 * n])
        self.g_glucl.mul_(self.q_glucl).add_(tri[2 * n :])

        if self._has_ext_input:
            self.g_ach.add_(self._ext_ge)
            self.g_gaba.add_(self._ext_gi)

        # 2. Uniform inhibitable OU miniature synaptic conductance background
        if self.enable_ou_noise:
            self._xi_e.normal_(generator=self.gen)
            self._xi_i.normal_(generator=self.gen)
            self.ge_bg.mul_(self.q_bg).add_(self.ou_drift_e).addcmul_(self.ou_std_e, self._xi_e).clamp_(min=0.0)
            self.gi_bg.mul_(self.q_bg).add_(self.ou_drift_i).addcmul_(self.ou_std_i, self._xi_i).clamp_(min=0.0)

        # 3. Wireless monoaminergic GPCR slow modulation (OA / 5-HT / DA)
        self._ge_mod.zero_()
        self._gk_extra.zero_()
        if self.enable_neuromodulators:
            k_h = float(self.params["gpcr_k_half"])
            m_oa_v = self.c_oa_vuma1 / (k_h + self.c_oa_vuma1)
            m_oa_o = self.c_oa_optic / (k_h + self.c_oa_optic)
            m_5ht_al = self.c_5ht_al / (k_h + self.c_5ht_al)
            m_5ht_cx = self.c_5ht_cx / (k_h + self.c_5ht_cx)
            m_da_cx = self.c_da_cx / (k_h + self.c_da_cx)
            m_da_p2 = self.c_da_ppl2 / (k_h + self.c_da_ppl2)
            self.oa_optic_gain.copy_(1.0 + float(self.params["oa_optic_gain_alpha"]) * m_oa_o)

            if self.oa_vuma1_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.oa_vuma1_tgt, (0.040 * m_oa_v * self.oa_vuma1_w).unsqueeze(1))
            if self.oa_optic_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.oa_optic_tgt, (0.030 * m_oa_o * self.oa_optic_w).unsqueeze(1))
            if self.s5ht_al_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.s5ht_al_tgt, (0.025 * m_5ht_al * self.s5ht_al_w).unsqueeze(1))
            if self.s5ht_cx_tgt.numel() > 0:
                self._gk_extra.index_add_(0, self.s5ht_cx_tgt, (0.030 * m_5ht_cx * self.s5ht_cx_w).unsqueeze(1))
            if self.da_cx_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.da_cx_tgt, (0.030 * m_da_cx * self.da_cx_w).unsqueeze(1))
            if self.da_ppl2_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.da_ppl2_tgt, (0.020 * m_da_p2 * self.da_ppl2_w).unsqueeze(1))

        # 4. Whole-MB KC mAChR-B slow GIRK K+ inhibition
        if self.enable_machrb and self.n_kc > 0:
            self._gk_extra.index_add_(0, self.kc_i, self.gk_machrb)

        # 5. Pan-CNS Ohmic + Rectifying ShakB/Innexin Electrical Gap-Junction Laplacian
        self._igap_d.zero_()
        self._igap_s.zero_()
        self._ggap_d_tot.zero_()
        self._ggap_s_tot.zero_()
        if self.enable_gap_junctions:
            self._igap_d.copy_(torch.sparse.mm(self.gap_d_csr, self._v_d))
            self._igap_s.copy_(torch.sparse.mm(self.gap_s_csr, self._v_s))
            self._ggap_d_tot.copy_(self.gap_d_sum_base)
            self._ggap_s_tot.copy_(self.gap_s_sum_base)

            if self.rect_d_u.numel() > 0:
                vd_u = self.v_dend_mV.index_select(0, self.rect_d_u)
                vd_v = self.v_dend_mV.index_select(0, self.rect_d_v)
                g_r = self.rect_d_gmin + self.rect_d_gspan * torch.sigmoid((vd_u - vd_v - self.rect_v_half) * self.rect_inv_k)
                self._igap_d.squeeze(1).index_add_(0, self.rect_d_v, g_r * vd_u)
                self._igap_d.squeeze(1).index_add_(0, self.rect_d_u, g_r * vd_v)
                self._ggap_d_tot.squeeze(1).index_add_(0, self.rect_d_v, g_r)
                self._ggap_d_tot.squeeze(1).index_add_(0, self.rect_d_u, g_r)

            if self.rect_s_u.numel() > 0:
                vs_u = self.v_soma_mV.index_select(0, self.rect_s_u)
                vs_v = self.v_soma_mV.index_select(0, self.rect_s_v)
                g_r = self.rect_s_gmin + self.rect_s_gspan * torch.sigmoid((vs_u - vs_v - self.rect_v_half) * self.rect_inv_k)
                self._igap_s.squeeze(1).index_add_(0, self.rect_s_v, g_r * vs_u)
                self._igap_s.squeeze(1).index_add_(0, self.rect_s_u, g_r * vs_v)
                self._ggap_s_tot.squeeze(1).index_add_(0, self.rect_s_v, g_r)
                self._ggap_s_tot.squeeze(1).index_add_(0, self.rect_s_u, g_r)

        # 6-9. TorchScript-fused BK/dSK/KCNQ + Shal Kv4 + Coupled COBA-2C + Spikes + STP + Graded Release
        sp, sp_f, a_eff = _fused_coba2c_soma_dend_step(
            self._v_d,
            self._v_s,
            self.m_a,
            self.h_a,
            self.g_bk,
            self.g_dsk,
            self.g_kcnq,
            self.ref,
            self.x_stp,
            self.u_stp,
            self._last_spikes_col,
            self._graded_release_col,
            self.g_ach,
            self.ge_bg,
            self.g_tonic,
            self._ge_mod,
            self.g_gaba,
            self.gi_bg,
            self.g_glucl,
            self.g_ld,
            self.g_ld_el,
            self._ggap_d_tot,
            self._igap_d,
            self.g_ls,
            self.g_ls_el,
            self._ggap_s_tot,
            self._igap_s,
            self._gk_extra,
            self.g_c,
            self.inv_cd,
            self.inv_cs,
            self.v_rst,
            self.v_th,
            self.t_ref,
            self.is_spiking_bool,
            self.is_graded_bool,
            self.dg_bk,
            self.dg_dsk,
            self.dg_kcnq,
            self.gbar_a,
            self.u_stp_0,
            self.inv_u_stp_0,
            self.has_fac_stp,
            self.grade_gain,
            self.grade_v_half,
            self.grade_inv_k,
            self.grade_r_rest,
            self._ext_i_d_pA,
            self._ext_i_s_pA,
            self._has_ext_input,
            self.enable_stp,
            self.q_bk,
            self.q_dsk,
            self.q_kcnq,
            self.shal_v_half_m,
            self.shal_inv_k_m,
            self.shal_v_half_h,
            self.shal_inv_k_h,
            self.q_ma,
            self.q_ha,
            self.e_gaba,
            self.e_glucl,
            self.e_k,
            self.q_rec_stp,
            self.q_fac_stp,
        )

        # 10. Shift D-ms contiguous delay stack
        for b in range(d_bins - 1, 0, -1):
            self.sp_stack[b * n : (b + 1) * n].copy_(self.sp_stack[(b - 1) * n : b * n])
        self.sp_stack[:n].copy_(a_eff)

        # 11. Update KC mAChR-B slow GIRK K+ trace
        if self.enable_machrb and self.n_kc > 0:
            self._sp_kc_col.copy_(sp_f.index_select(0, self.kc_i))
            self.gk_machrb.mul_(self.q_machrb).add_(torch.sparse.mm(self.w_machrb_gpu, self._sp_kc_col))

        # 12. Update wireless GPCR pools from live spikes
        if self.enable_neuromodulators:
            sp_1d = self.last_spikes

            def _upd(c_t: torch.Tensor, q_c: float, src: torch.Tensor) -> None:
                c_t.mul_(q_c)
                if src.numel() > 0:
                    c_t.add_(sp_1d.index_select(0, src).mean(), alpha=0.05)

            _upd(self.c_oa_vuma1, self.q_oa_vuma1, self.oa_vuma1_src)
            _upd(self.c_oa_optic, self.q_oa_optic, self.oa_optic_src)
            _upd(self.c_5ht_al, self.q_5ht_al, self.s5ht_al_src)
            _upd(self.c_5ht_cx, self.q_5ht_cx, self.s5ht_cx_src)
            _upd(self.c_da_cx, self.q_da_cx, self.da_cx_src)
            _upd(self.c_da_ppl2, self.q_da_ppl2, self.da_ppl2_src)

        # 13. Update EPG compass smoothed firing trace & cumulative spike counts
        if self._epg_idx_t.numel() > 0:
            self._epg_trace.mul_(self.q_epg_rate).add_(self.last_spikes.index_select(0, self._epg_idx_t))
        self.sp_cnt.add_(sp.to(dtype=torch.int32))

        # 14. Clear external buffers for next step
        if self._has_ext_input:
            self._ext_ge.zero_()
            self._ext_gi.zero_()
            self._ext_i_d_pA.zero_()
            self._ext_i_s_pA.zero_()
            self._has_ext_input = False

        self.sim_time_ms += self.dt_ms

        # 15. Optional live 5-Zone Mushroom Body plasticity update
        if mb_plasticity is not None:
            mb_plasticity.step_1ms(self)

        return self.last_spikes

    @torch.no_grad()
    def compute_cx_compass(self) -> tuple[float, float]:
        """Compute circular population vector `(heading_rad, bump_strength)` across EPG wedges."""
        if self._epg_idx_t.numel() == 0:
            return 0.0, 0.0
        act = self._epg_trace
        total = float(act.sum().item())
        if total <= 1e-6:
            # Subthreshold fallback: depolarized EPG membrane bump relative to E_L
            v_epg = (self.v_dend_mV.index_select(0, self._epg_idx_t) - self.e_l.squeeze(1).index_select(0, self._epg_idx_t)).clamp_min(0.0)
            v_tot = float(v_epg.sum().item())
            if v_tot <= 1e-6:
                return 0.0, 0.0
            cx = float((v_epg * self._epg_cos_t).sum().item())
            cy = float((v_epg * self._epg_sin_t).sum().item())
            strength = math.hypot(cx, cy) / (v_tot + 1e-9)
            return math.atan2(cy, cx), float(min(1.0, strength))
        cx = float((act * self._epg_cos_t).sum().item())
        cy = float((act * self._epg_sin_t).sum().item())
        strength = math.hypot(cx, cy) / (total + 1e-9)
        return math.atan2(cy, cx), float(min(1.0, strength))

    # -----------------------------------------------------------------------
    # Zero-Drift Serialization
    # -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Serialize complete biophysical & RNG state for 0.0-drift checkpointing."""
        tensor_keys = (
            "_v_d", "_v_s", "m_a", "h_a", "g_bk", "g_dsk", "g_kcnq", "ref",
            "g_ach", "g_gaba", "g_glucl", "ge_bg", "gi_bg",
            "sp_stack", "_last_spikes_col", "_graded_release_col",
            "x_stp", "u_stp", "gk_machrb", "_epg_trace",
            "c_oa_vuma1", "c_oa_optic", "c_5ht_al", "c_5ht_cx", "c_da_cx", "c_da_ppl2",
            "oa_optic_gain", "sp_cnt",
        )
        return {
            "preset": self.preset,
            "num_neurons": self.num_neurons,
            "sim_time_ms": float(self.sim_time_ms),
            "seed": int(self.seed),
            "rng_state": self.gen.get_state().cpu().clone(),
            "tensors": {k: getattr(self, k).detach().cpu().clone() for k in tensor_keys},
            "w_tri_km_vals": (
                self.w_tri_gpu.values().index_select(0, self.km_csr_pos).detach().cpu().clone()
                if self.km_csr_pos.numel() > 0
                else torch.zeros(0, dtype=torch.float32)
            ),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete biophysical & RNG state with exact 0.0 reload drift."""
        if int(state["num_neurons"]) != self.num_neurons:
            raise ValueError(
                f"State neuron count mismatch: state has {state['num_neurons']}, engine has {self.num_neurons}"
            )
        for k, val in state["tensors"].items():
            getattr(self, k).copy_(val.to(device=self.device))
        if self.km_csr_pos.numel() > 0 and "w_tri_km_vals" in state:
            self.w_tri_gpu.values().index_copy_(0, self.km_csr_pos, state["w_tri_km_vals"].to(device=self.device))
        self.gen.set_state(state["rng_state"].detach().cpu().to(dtype=torch.uint8))
        self.sim_time_ms = float(state["sim_time_ms"])
        self.seed = int(state["seed"])
        self._ext_ge.zero_()
        self._ext_gi.zero_()
        self._ext_i_d_pA.zero_()
        self._ext_i_s_pA.zero_()
        self._has_ext_input = False
