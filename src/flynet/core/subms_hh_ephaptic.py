"""Sub-Millisecond (25 us) Unipolar Hodgkin-Huxley, `Para` Isoform, 2-Level Dendrite & Ephaptic Solver for FlyNet (v1.3).

Replaces 1.0 ms threshold-and-reset spiking on `MaleCNSEngine` with:
  1. Fused `@torch.jit.script` (Win32 5-flag guarded) 40-substep Rush-Larsen `Para` (`DmNav`)
     splice-isoform fast Na+ (`PARA_GF_FAST`, `PARA_SPARSE_KC`, `PARA_CANONICAL`, `PARA_TONIC_EXONL`,
     `PARA_BURST_CX`) + open-channel-block resurgent Na+ (`r_nar` / `I_NaR`) + `Shab/Shaw`
     delayed-rectifier K+ (`Kv`) action-potential waveform dynamics on the compact distal SIZ (`V_siz`).
  2. Full `25 us` parity with `MultiBranchDendriticTree` (`B = 8`, `4P+4D` & `2P+6D`, including
     exact `T4/T5` serial on-path shunting, branch `dNR1/dNR2` NMDA `B_Mg(V_b)` live bAP coincidence,
     branch `Dmca1D`+CDI, `Shal`, `dSK`, `Slowpoke` `BK`, `gk_dend_mod_b` Sandman/GABA_B/mAChR-B,
     `_ext_i_b_pA`, and zero-double-advance rollback/staging handshake).
  3. Substep-resolved rectifying `ShakB(N+16)/ShakB(L)` electrical transmission, trunk `h_cal` CDI,
     exact 40-substep time-integrated `[Ca2+]_b`, `[Ca2+]_i`, `[Na+]_i`, `[Cl-]_i` ion fluxes,
     non-double-counted `[K+]_o` Nernst `E_K` shift, direct ohmic optogenetics, and virtual pharmacology.
  4. Strictly `O(N)` biological ephaptic electric-field coupling across all 20 olfactory sensilla,
     optic-lobe lamina cartridges, and fasciculated white-matter axon bundles.
"""
from __future__ import annotations

import math
import sys
from typing import Any, Final

import numpy as np
import torch

if sys.platform == "win32":
    for _jit_attr, _jit_val in (
        ("_jit_set_profiling_executor", False),
        ("_jit_set_profiling_mode", False),
        ("_jit_set_texpr_fuser_enabled", False),
        ("_jit_override_can_fuse_on_gpu", False),
        ("_jit_override_can_fuse_on_cpu", False),
    ):
        _jit_fn = getattr(torch._C, _jit_attr, None)
        if callable(_jit_fn):
            try:
                _jit_fn(_jit_val)
            except Exception:
                pass

from flynet.core.malecns_engine import MaleCNSEngine

# Complete biologically grounded Drosophila co-housed olfactory sensilla (Couto 2005; Su 2012; Task 2022)
OLFACTORY_SENSILLA_MAP: Final[dict[str, tuple[str, ...]]] = {
    "ab1": ("DM1", "VA2", "V", "DL1"),
    "ab2": ("DM4", "DM5"),
    "ab3": ("DM2", "VM5d"),
    "ab4": ("DL5", "DA2"),
    "ab5": ("VA6", "DM3"),
    "ab6": ("VA5", "DC2"),
    "ab7": ("VM5v", "VC4"),
    "ab8": ("VM2", "VM3"),
    "ab9": ("VA3", "D"),
    "ab10": ("DL4", "DM6"),
    "at4": ("VA1v", "VA1d", "DL3"),
    "ai2": ("DC3", "DA3"),
    "ai3": ("DC1", "DA4m", "DA4l"),
    "ac1": ("VL2p", "VL1", "VM6v"),
    "ac2": ("DP1l", "VL1", "VC5"),
    "ac3": ("DL2d", "DL2v", "VC3"),
    "ac4": ("VL2a", "VL1", "VM4"),
    "pb1": ("VM7d", "VC2"),
    "pb2": ("VC1", "VA7l"),
    "pb3": ("VM7v", "VA4"),
}

_STRUCT_SENSILLUM: Final[int] = 0
_STRUCT_LAMINA_CARTRIDGE: Final[int] = 1
_STRUCT_AXON_BUNDLE: Final[int] = 2

SUBMS_HH_DEFAULTS: Final[dict[str, float]] = {
    "e_na_mv": 55.0,
    "e_k_mv": -80.0,
    "rho_na_ns_per_pf": 62.0,
    "rho_kv_ns_per_pf": 44.0,
    "na_v_half_m_mv": -29.8,
    "na_k_m_mv": 4.0,
    "na_tau_m_min_ms": 0.035,
    "na_tau_m_span_ms": 0.16,
    "na_tau_m_v_mv": -30.0,
    "na_tau_m_k_mv": 8.0,
    "na_v_half_h_mv": -39.5,
    "na_k_h_mv": 5.5,
    "na_tau_h_min_ms": 0.22,
    "na_tau_h_span_ms": 2.20,
    "na_tau_h_v_mv": -34.0,
    "na_tau_h_k_mv": 6.0,
    "kv_v_half_n_mv": -24.5,
    "kv_k_n_mv": 7.5,
    "kv_tau_n_min_ms": 0.20,
    "kv_tau_n_span_ms": 1.90,
    "kv_tau_n_v_mv": -22.0,
    "kv_tau_n_k_mv": 10.0,
    "kv_h_floor": 0.20,
    "kv_v_half_h_mv": -15.0,
    "kv_k_h_mv": 6.5,
    "kv_tau_h_min_ms": 0.45,
    "kv_tau_h_span_ms": 80.0,
    "kv_tau_h_v_mv": -15.0,
    "kv_tau_h_k_mv": 6.0,
    "ap_detect_v_mv": 0.0,
    "ap_halfwidth_v_mv": -25.0,
    "ap_hw_ref_ms": 0.48,
    "ap_ca_exp": 1.45,
    "ap_ca_min": 0.80,
    "ap_ca_max": 1.45,
    "sensillum_r_gohm": 0.22,
    "sensillum_tau_ms": 0.20,
    "sensillum_v_clip_mv": 20.0,
    "lamina_r_gohm": 0.09,
    "lamina_tau_ms": 0.25,
    "lamina_v_clip_mv": 12.0,
    "axon_r_gohm": 0.008,
    "axon_tau_ms": 0.10,
    "axon_v_clip_mv": 2.5,
}


def _subms_hh_tree_loop_impl(
    n_sub: int,
    dt_sub: float,
    dt_sub_kin: float,
    tree_active: bool,
    is_2p6d: bool,
    enable_nmda: bool,
    has_ort: bool,
    has_eph: bool,
    has_gap_d: bool,
    has_gap_s: bool,
    has_rect_d: bool,
    has_rect_s: bool,
    has_nmda_d: bool,
    has_ext_opto: bool,
    has_serial_t45: bool,
    # Engine live state tensors (mutated in-place!)
    v_d: torch.Tensor,
    v_s: torch.Tensor,
    v_soma: torch.Tensor,
    g_ach_f: torch.Tensor,
    g_ach_s: torch.Tensor,
    g_ach_ext: torch.Tensor,
    g_gaba: torch.Tensor,
    g_gaba_ext: torch.Tensor,
    g_glucl: torch.Tensor,
    g_glucl_ext: torch.Tensor,
    g_ort: torch.Tensor,
    g_nmda_d: torch.Tensor,
    nmda_unblock_d: torch.Tensor,
    g_bk: torch.Tensor,
    g_dsk: torch.Tensor,
    g_kcnq: torch.Tensor,
    m_a: torch.Tensor,
    h_a: torch.Tensor,
    m_shab: torch.Tensor,
    m_nap: torch.Tensor,
    m_cat: torch.Tensor,
    h_cat: torch.Tensor,
    m_cal: torch.Tensor,
    h_cal: torch.Tensor,
    r_ih: torch.Tensor,
    m_shk: torch.Tensor,
    h_shk: torch.Tensor,
    ca_i: torch.Tensor,
    na_i: torch.Tensor,
    # HH state tensors (mutated in-place!)
    m_na: torch.Tensor,
    h_na: torch.Tensor,
    r_nar: torch.Tensor,
    n_kv: torch.Tensor,
    h_kv: torch.Tensor,
    m_cal_ax: torch.Tensor,
    m_bk_hh: torch.Tensor,
    ap_above_dur_ms: torch.Tensor,
    ap_cur_peak_mV: torch.Tensor,
    ap_triggered: torch.Tensor,
    prev_vs_mV: torch.Tensor,
    last_ap_peak_col: torch.Tensor,
    last_ap_halfwidth_col: torch.Tensor,
    last_spike_offset_col: torch.Tensor,
    ap_ca_factor_col: torch.Tensor,
    sp_1ms_bool: torch.Tensor,
    # Preallocated per-step peak & flux output buffers (mutated in-place!)
    step_vs_peak_col: torch.Tensor,
    step_vd_peak_col: torch.Tensor,
    step_vb_peak: torch.Tensor,
    acc_i_ca_d: torch.Tensor,
    acc_i_nat_s: torch.Tensor,
    acc_i_nap_s: torch.Tensor,
    acc_i_cat_na_d: torch.Tensor,
    acc_i_cl_in: torch.Tensor,
    acc_i_ca_b: torch.Tensor,
    acc_i_nmda_b: torch.Tensor,
    # Per-step precomputed trunk/SIZ constants & inputs
    tri_ach_f_sub: torch.Tensor,
    tri_ach_s_sub: torch.Tensor,
    tri_gaba_sub: torch.Tensor,
    tri_glucl_sub: torch.Tensor,
    tri_ort_sub: torch.Tensor,
    tri_nmda_sub: torch.Tensor,
    g_d_const: torch.Tensor,
    i_d_const: torch.Tensor,
    g_s_const: torch.Tensor,
    i_s_const: torch.Tensor,
    i_soma_rhs_const: torch.Tensor,
    inv_denom_soma: torch.Tensor,
    beta_soma: torch.Tensor,
    g_cbf: torch.Tensor,
    inv_csoma_sub: torch.Tensor,
    inv_cd_sub: torch.Tensor,
    inv_cs_sub: torch.Tensor,
    a12: torch.Tensor,
    a21: torch.Tensor,
    a12_a21: torch.Tensor,
    e_gaba_i: torch.Tensor,
    e_glucl_i: torch.Tensor,
    e_k_vec: torch.Tensor,
    g_dsk_ca: torch.Tensor,
    gk_dend_mod: torch.Tensor,
    gk_extra: torch.Tensor,
    gi_bg_eff: torch.Tensor,
    ext_g_opto_cl: torch.Tensor,
    # Engine & HH per-neuron parameters
    sp_bool_mask: torch.Tensor,
    gbar_na: torch.Tensor,
    gbar_kv: torch.Tensor,
    v_shift: torch.Tensor,
    na_vh_m_vec: torch.Tensor,
    na_vh_h_vec: torch.Tensor,
    para_tau_scale: torch.Tensor,
    kv_tau_scale: torch.Tensor,
    para_f_nar: torch.Tensor,
    gbar_a: torch.Tensor,
    gbar_shab: torch.Tensor,
    gbar_nap: torch.Tensor,
    nap_v_half_vec: torch.Tensor,
    gbar_cat: torch.Tensor,
    gbar_cal: torch.Tensor,
    gbar_ih: torch.Tensor,
    gbar_shaker: torch.Tensor,
    gbar_kna: torch.Tensor,
    dg_bk: torch.Tensor,
    dg_dsk: torch.Tensor,
    dg_kcnq: torch.Tensor,
    ca_frac_ach: torch.Tensor,
    # Ohmic & rectifying gap junctions (all evaluated live inside the 25 us substep loop!)
    gap_d_row: torch.Tensor,
    gap_d_col: torch.Tensor,
    gap_d_val: torch.Tensor,
    gap_d_sum_base: torch.Tensor,
    gap_s_row: torch.Tensor,
    gap_s_col: torch.Tensor,
    gap_s_val: torch.Tensor,
    gap_s_sum_base: torch.Tensor,
    rect_d_u: torch.Tensor,
    rect_d_v: torch.Tensor,
    rect_d_gmin: torch.Tensor,
    rect_d_gspan: torch.Tensor,
    rect_s_u: torch.Tensor,
    rect_s_v: torch.Tensor,
    rect_s_gmin: torch.Tensor,
    rect_s_gspan: torch.Tensor,
    igap_d_sub: torch.Tensor,
    ggap_d_sub: torch.Tensor,
    igap_s_rect_sub: torch.Tensor,
    ggap_s_rect_sub: torch.Tensor,
    # Ephaptic tensors
    eph_neuron_idx: torch.Tensor,
    eph_fasc_idx: torch.Tensor,
    eph_emit_w: torch.Tensor,
    eph_is_sens: torch.Tensor,
    eph_is_lam: torch.Tensor,
    eph_is_dend_cleft: torch.Tensor,
    eph_is_axon: torch.Tensor,
    fasc_r_eff: torch.Tensor,
    fasc_v_clip: torch.Tensor,
    fasc_q_ext: torch.Tensor,
    eph_g_ld: torch.Tensor,
    eph_g_c: torch.Tensor,
    v_ext_fasc: torch.Tensor,
    i_fasc_buf: torch.Tensor,
    v_ext_col: torch.Tensor,
    i_eph_d_col: torch.Tensor,
    i_eph_s_col: torch.Tensor,
    ext_i_d_pA: torch.Tensor,
    ext_i_s_pA: torch.Tensor,
    has_ext_input: bool,
    # Branch tree live state & static params (tiny dummy tensors when tree_active == False)
    v_b: torch.Tensor,
    g_ach_f_b: torch.Tensor,
    g_ach_s_b: torch.Tensor,
    g_gaba_b: torch.Tensor,
    g_glucl_b: torch.Tensor,
    g_ort_b: torch.Tensor,
    g_nmda_b: torch.Tensor,
    m_cal_b: torch.Tensor,
    h_cal_b: torch.Tensor,
    ca_b: torch.Tensor,
    m_shal_b: torch.Tensor,
    h_shal_b: torch.Tensor,
    m_bk_b: torch.Tensor,
    alpha_b: torch.Tensor,
    beta_b: torch.Tensor,
    nmda_unblock_b: torch.Tensor,
    d_ach_f_b_sub: torch.Tensor,
    d_ach_s_b_sub: torch.Tensor,
    d_gaba_b_sub: torch.Tensor,
    d_glucl_b_sub: torch.Tensor,
    d_ort_b_sub: torch.Tensor,
    d_nmda_b_sub: torch.Tensor,
    ext_i_b: torch.Tensor,
    g_l_b: torch.Tensor,
    g_l_el_b: torch.Tensor,
    g_ax_b: torch.Tensor,
    inv_c_b_sub: torch.Tensor,
    g_nmda_cap_b: torch.Tensor,
    gbar_cal_b: torch.Tensor,
    gbar_shal_b: torch.Tensor,
    dg_dsk_b: torch.Tensor,
    dg_bk_b: torch.Tensor,
    cal_cdi_k_b: torch.Tensor,
    q_cal_cdi_b_1ms: torch.Tensor,
    kd_dsk_15_b: torch.Tensor,
    gk_dend_mod_b: torch.Tensor,
    t45_idx: torch.Tensor,
    # Substep decay tensors & scalars
    q_gaba_s: torch.Tensor,
    q_ach_f_s: float,
    q_ach_s_s: float,
    q_glucl_s: float,
    q_ort_s: float,
    q_nmda_s: float,
    q_nmda_s_d: float,
    g_nmda_cap_d: torch.Tensor,
    q_ma_s: float,
    q_ha_s: float,
    q_shab_s: float,
    q_nap_s: float,
    q_cat_m_s: float,
    q_cat_h_s: float,
    q_cal_s: float,
    q_cal_cdi_1ms: float,
    q_ih_s: float,
    q_bk_s: float,
    q_dsk_s: torch.Tensor,
    q_kcnq_s: torch.Tensor,
    q_shk_m_s: float,
    q_shk_h_s: float,
    q_cal_ax_s: float,
    q_bk_nano_s: float,
    q_bk_b_s: float,
    # Channel kinetics scalars
    trunk_scale: float,
    e_na: float,
    e_ca: float,
    e_h: float,
    na_inv_km: float,
    na_tm_min: float,
    na_tm_span: float,
    na_tm_v: float,
    na_tm_inv_k: float,
    na_inv_kh: float,
    na_th_min: float,
    na_th_span: float,
    na_th_v: float,
    na_th_inv_k: float,
    kv_vh_n: float,
    kv_inv_kn: float,
    kv_tn_min: float,
    kv_tn_span: float,
    kv_tn_v: float,
    kv_tn_inv_k: float,
    kv_h_floor: float,
    kv_h_span: float,
    kv_vh_h: float,
    kv_inv_kh: float,
    kv_th_min: float,
    kv_th_span: float,
    kv_th_v: float,
    kv_th_inv_k: float,
    shal_vh_m: float,
    shal_ik_m: float,
    shal_vh_h: float,
    shal_ik_h: float,
    shab_vh: float,
    shab_ik: float,
    nap_ik: float,
    cat_vh_m: float,
    cat_ik_m: float,
    cat_vh_h: float,
    cat_ik_h: float,
    cal_vh_d: float,
    cal_ik_d: float,
    cal_cdi_k_d: float,
    cal_vh_b: float,
    cal_ik_b: float,
    ih_vh_vec: torch.Tensor,
    ih_ik: float,
    shk_vh_m: float,
    shk_ik_m: float,
    shk_vh_h: float,
    shk_ik_h: float,
    shk_h_floor: float,
    na_i_rest: float,
    kna_nap_micro: float,
    kna_k3: float,
    ca_i_rest: float,
    f_ca_ach_fast: float,
    nmda_mg_coeff: float,
    mg_slope: float,
    nmda_ca_frac: float,
    rect_v_half: float,
    rect_inv_k: float,
    ap_det_v: float,
    ap_hw_v: float,
    inv_hw_ref: float,
    ap_ca_exp: float,
    ap_ca_min: float,
    ap_ca_max: float,
    v_min_b: float,
    v_max_b: float,
    pharm_para_avail: float,
    pharm_cav12_avail: float,
    pharm_cav3_avail: float,
) -> None:
    """Hoisted 40-substep (25 us) Unipolar 3-Comp HH (`Para` Isoforms + `I_NaR`) + 2-Level 8-Branch Schur + Ephaptic kernel."""
    acc_i_ca_d.zero_()
    acc_i_nat_s.zero_()
    acc_i_nap_s.zero_()
    acc_i_cat_na_d.zero_()
    acc_i_cl_in.zero_()
    step_vs_peak_col.copy_(v_s)
    step_vd_peak_col.copy_(v_d)

    # Hoist ALL 1-ms-constant quantities OUT of the 40-substep loop (exact math, saves ~40% of GPU/CPU ops!)
    zero_col = torch.zeros_like(v_d)
    na_ex_base = na_i - na_i_rest
    gbar_a_tr = trunk_scale * gbar_a
    gk_dend_mod_tr = trunk_scale * gk_dend_mod
    gbar_cat_eff = pharm_cav3_avail * gbar_cat
    gbar_nap_eff = pharm_para_avail * gbar_nap
    gbar_nar_eff = (0.95 * para_f_nar) * gbar_na
    dg_bk_nano_scale = 2.8 * dg_bk
    dg_bk_ap = 0.25 * dg_bk
    j_ca_ax_scale = (0.25 * pharm_cav12_avail) * gbar_cal

    # Trunk h_cal CDI exact 1-ms update (ca_i is constant over the 1-ms window!)
    hcl_d_inf = cal_cdi_k_d / (cal_cdi_k_d + torch.clamp(ca_i, min=0.0))
    h_cal.sub_(hcl_d_inf).mul_(q_cal_cdi_1ms).add_(hcl_d_inf)
    g_cal_d_max = (trunk_scale * pharm_cav12_avail) * gbar_cal * h_cal

    # Precompute 1-ms-constant branch terms when tree_active (using pre-folded gk_dend_mod_b = gk_mod + g_dsk_b!)
    g_cal_b_max = torch.zeros((1, 1), dtype=v_d.dtype, device=v_d.device)
    vh_bk_b = g_cal_b_max
    g_mem_const_b = g_cal_b_max
    i_rev_const_b = g_cal_b_max
    g_ax_p = g_cal_b_max
    g_ax_d = g_cal_b_max
    inv_c_p = g_cal_b_max
    inv_c_d = g_cal_b_max
    inv_c_g_ax_p = g_cal_b_max
    inv_c_g_ax_d = g_cal_b_max
    g02_t45 = torch.zeros((1,), dtype=v_d.dtype, device=v_d.device)
    g2t_t45 = g02_t45
    g1t_t45 = g02_t45
    g3t_t45 = g02_t45
    inv_c2_t45 = g02_t45
    inv_c2_g2t_t45 = g02_t45
    if tree_active:
        acc_i_ca_b.zero_()
        acc_i_nmda_b.zero_()
        step_vb_peak.copy_(v_b)

        g_cal_b_max = (pharm_cav12_avail * gbar_cal_b) * h_cal_b
        vh_bk_b = cal_cdi_k_b
        g_mem_const_b = g_l_b + gk_dend_mod_b
        i_rev_const_b = g_l_el_b + gk_dend_mod_b * e_k_vec + ext_i_b

        if not is_2p6d:
            g_ax_p = g_ax_b[:, :4]
            g_ax_d = g_ax_b[:, 4:]
            inv_c_p = inv_c_b_sub[:, :4]
            inv_c_d = inv_c_b_sub[:, 4:]
            inv_c_g_ax_p = inv_c_p * g_ax_p
            inv_c_g_ax_d = inv_c_d * g_ax_d
            if has_serial_t45:
                g_ax_t45 = g_ax_b.index_select(0, t45_idx)
                g02_t45 = g_ax_t45[:, 0]
                g1t_t45 = g_ax_t45[:, 1]
                g2t_t45 = g_ax_t45[:, 2]
                g3t_t45 = g_ax_t45[:, 3]
                inv_c2_t45 = inv_c_b_sub.index_select(0, t45_idx)[:, 2]
                inv_c2_g2t_t45 = inv_c2_t45 * g2t_t45
        else:
            g_ax_p = g_ax_b[:, :2]
            g_ax_d = g_ax_b[:, 2:]
            inv_c_p = inv_c_b_sub[:, :2]
            inv_c_d = inv_c_b_sub[:, 2:]
            inv_c_g_ax_p = inv_c_p * g_ax_p
            inv_c_g_ax_d = inv_c_d * g_ax_d

    # Hoist ephaptic zero-fallback when has_ext_input is False
    i_ext_d_m_const = torch.zeros((1,), dtype=v_d.dtype, device=v_d.device)
    i_ext_s_m_const = i_ext_d_m_const
    e_gaba_m = i_ext_d_m_const
    e_glucl_m = i_ext_d_m_const
    e_k_m = i_ext_d_m_const
    zero_eph_m = i_ext_d_m_const
    if has_eph:
        e_gaba_m = e_gaba_i.squeeze(1).index_select(0, eph_neuron_idx)
        e_glucl_m = e_glucl_i.squeeze(1).index_select(0, eph_neuron_idx)
        e_k_m = e_k_vec.squeeze(1).index_select(0, eph_neuron_idx)
        zero_eph_m = torch.zeros_like(e_k_m)
        if has_ext_input:
            i_ext_d_m_const = ext_i_d_pA.squeeze(1).index_select(0, eph_neuron_idx)
            i_ext_s_m_const = ext_i_s_pA.squeeze(1).index_select(0, eph_neuron_idx)
        else:
            i_ext_d_m_const = zero_eph_m
            i_ext_s_m_const = zero_eph_m

    g_d_const_tr = g_d_const
    i_d_const_tr = i_d_const

    for k in range(n_sub):
        # 1. Substep synaptic receptor decay + charge-matched increments
        if tree_active:
            g_ach_ext.mul_(q_ach_f_s).add_(tri_ach_f_sub)
            g_gaba_ext.mul_(q_gaba_s).add_(tri_gaba_sub)
            g_glucl_ext.mul_(q_glucl_s).add_(tri_glucl_sub)
            g_ach_d = g_ach_ext
            g_ach_f_d = g_ach_ext
            g_ach_s_d = zero_col
            g_gaba_d = g_gaba_ext
            g_glucl_d = g_glucl_ext
            g_ort_d = zero_col

            g_ach_f_b.mul_(q_ach_f_s).add_(d_ach_f_b_sub)
            g_ach_s_b.mul_(q_ach_s_s).add_(d_ach_s_b_sub)
            g_gaba_b.mul_(q_gaba_s).add_(d_gaba_b_sub)
            g_glucl_b.mul_(q_glucl_s).add_(d_glucl_b_sub)
            if has_ort:
                g_ort_b.mul_(q_ort_s).add_(d_ort_b_sub)
            if enable_nmda:
                g_nmda_b.mul_(q_nmda_s).add_(d_nmda_b_sub)
                torch.minimum(g_nmda_b, g_nmda_cap_b, out=g_nmda_b)
            else:
                g_nmda_b.zero_()
                nmda_unblock_b.zero_()
        else:
            g_ach_f.mul_(q_ach_f_s).add_(tri_ach_f_sub)
            g_ach_s.mul_(q_ach_s_s).add_(tri_ach_s_sub)
            g_gaba.mul_(q_gaba_s).add_(tri_gaba_sub)
            g_glucl.mul_(q_glucl_s).add_(tri_glucl_sub)
            if has_ort:
                g_ort.mul_(q_ort_s).add_(tri_ort_sub)
            if has_nmda_d:
                g_nmda_d.mul_(q_nmda_s_d).add_(tri_nmda_sub)
                torch.minimum(g_nmda_d, g_nmda_cap_d, out=g_nmda_d)
            else:
                g_nmda_d.zero_()
                nmda_unblock_d.zero_()
            g_ach_d = g_ach_f + g_ach_s
            g_ach_f_d = g_ach_f
            g_ach_s_d = g_ach_s
            g_gaba_d = g_gaba
            g_glucl_d = g_glucl
            g_ort_d = g_ort

        g_bk.mul_(q_bk_s)
        g_dsk.mul_(q_dsk_s)
        g_kcnq.mul_(q_kcnq_s)

        vs = v_s
        vd = v_d
        v_eff = vs - v_shift

        # 2. Substep-resolved dendritic & SIZ ohmic + rectifying ShakB gap junctions (all inside the 25 us loop!)
        if has_gap_d or has_rect_d:
            igap_d_sub.zero_()
            if has_gap_d:
                igap_d_sub.squeeze(1).index_add_(0, gap_d_row, gap_d_val * vd.squeeze(1).index_select(0, gap_d_col))
                ggap_d_sub.copy_(gap_d_sum_base)
            else:
                ggap_d_sub.zero_()
            if has_rect_d:
                vd_u = vd.squeeze(1).index_select(0, rect_d_u)
                vd_v = vd.squeeze(1).index_select(0, rect_d_v)
                g_rd = rect_d_gmin + rect_d_gspan * torch.sigmoid((vd_u - vd_v - rect_v_half) * rect_inv_k)
                igap_d_sub.squeeze(1).index_add_(0, rect_d_v, g_rd * vd_u)
                igap_d_sub.squeeze(1).index_add_(0, rect_d_u, g_rd * vd_v)
                ggap_d_sub.squeeze(1).index_add_(0, rect_d_v, g_rd)
                ggap_d_sub.squeeze(1).index_add_(0, rect_d_u, g_rd)

        if has_gap_s or has_rect_s:
            igap_s_rect_sub.zero_()
            if has_gap_s:
                igap_s_rect_sub.squeeze(1).index_add_(0, gap_s_row, gap_s_val * vs.squeeze(1).index_select(0, gap_s_col))
                ggap_s_rect_sub.copy_(gap_s_sum_base)
            else:
                ggap_s_rect_sub.zero_()
            if has_rect_s:
                vs_u = vs.squeeze(1).index_select(0, rect_s_u)
                vs_v = vs.squeeze(1).index_select(0, rect_s_v)
                g_r = rect_s_gmin + rect_s_gspan * torch.sigmoid((vs_u - vs_v - rect_v_half) * rect_inv_k)
                igap_s_rect_sub.squeeze(1).index_add_(0, rect_s_v, g_r * vs_u)
                igap_s_rect_sub.squeeze(1).index_add_(0, rect_s_u, g_r * vs_v)
                ggap_s_rect_sub.squeeze(1).index_add_(0, rect_s_v, g_r)
                ggap_s_rect_sub.squeeze(1).index_add_(0, rect_s_u, g_r)

        # 3. Fast SIZ Para splice-isoform (DmNav) + open-channel-block resurgent r_nar + Kv Rush-Larsen
        m_inf = torch.sigmoid((vs - na_vh_m_vec) * na_inv_km)
        tau_m = (na_tm_min + na_tm_span * torch.sigmoid(-(v_eff - na_tm_v) * na_tm_inv_k)) * para_tau_scale
        m_na.sub_(m_inf).mul_(torch.exp(-dt_sub_kin / tau_m)).add_(m_inf)

        h_inf = torch.sigmoid(-(vs - na_vh_h_vec) * na_inv_kh)
        tau_h = (na_th_min + na_th_span * torch.sigmoid(-(v_eff - na_th_v) * na_th_inv_k)) * para_tau_scale
        h_na.sub_(h_inf).mul_(torch.exp(-dt_sub_kin / tau_h)).add_(h_inf)

        r_inf = torch.sigmoid((vs + 12.0) * (1.0 / 6.0)) * (1.0 - h_na)
        tau_r = 0.22 + 3.0 * torch.sigmoid(-(vs + 22.0) * (1.0 / 6.0))
        r_nar.sub_(r_inf).mul_(torch.exp(-dt_sub_kin / tau_r)).add_(r_inf)

        n_inf = torch.sigmoid((v_eff - kv_vh_n) * kv_inv_kn)
        tau_n = (kv_tn_min + kv_tn_span * torch.sigmoid(-(v_eff - kv_tn_v) * kv_tn_inv_k)) * kv_tau_scale
        n_kv.sub_(n_inf).mul_(torch.exp(-dt_sub_kin / tau_n)).add_(n_inf)

        hkv_inf = kv_h_floor + kv_h_span * torch.sigmoid(-(v_eff - kv_vh_h) * kv_inv_kh)
        tau_hkv = kv_th_min + kv_th_span * torch.sigmoid(-(v_eff - kv_th_v) * kv_th_inv_k)
        h_kv.sub_(hkv_inf).mul_(torch.exp(-dt_sub_kin / tau_hkv)).add_(hkv_inf)

        # 4. Trunk & SIZ subthreshold channels
        ma_inf = torch.sigmoid((vd - shal_vh_m) * shal_ik_m)
        ha_inf = torch.sigmoid(-(vd - shal_vh_h) * shal_ik_h)
        m_a.sub_(ma_inf).mul_(q_ma_s).add_(ma_inf)
        h_a.sub_(ha_inf).mul_(q_ha_s).add_(ha_inf)

        ms_inf = torch.sigmoid((vd - shab_vh) * shab_ik)
        m_shab.sub_(ms_inf).mul_(q_shab_s).add_(ms_inf)

        mn_inf = torch.sigmoid((vs - nap_v_half_vec) * nap_ik)
        m_nap.sub_(mn_inf).mul_(q_nap_s).add_(mn_inf)

        mct_inf = torch.sigmoid((vd - cat_vh_m) * cat_ik_m)
        hct_inf = torch.sigmoid(-(vd - cat_vh_h) * cat_ik_h)
        m_cat.sub_(mct_inf).mul_(q_cat_m_s).add_(mct_inf)
        h_cat.sub_(hct_inf).mul_(q_cat_h_s).add_(hct_inf)

        mcl_inf = torch.sigmoid((vd - cal_vh_d) * cal_ik_d)
        m_cal.sub_(mcl_inf).mul_(q_cal_s).add_(mcl_inf)

        rh_inf = torch.sigmoid(-(vd - ih_vh_vec) * ih_ik)
        r_ih.sub_(rh_inf).mul_(q_ih_s).add_(rh_inf)

        # Axonal/SIZ Shaker (Kv1) + Dmca1D -> Slowpoke (BK) nanodomain fAHP + dSlo2 I_KNa
        mshk_inf = torch.sigmoid((vs - shk_vh_m) * shk_ik_m)
        hshk_inf = shk_h_floor + (1.0 - shk_h_floor) * torch.sigmoid(-(vs - shk_vh_h) * shk_ik_h)
        m_shk.sub_(mshk_inf).mul_(q_shk_m_s).add_(mshk_inf)
        h_shk.sub_(hshk_inf).mul_(q_shk_h_s).add_(hshk_inf)
        g_shaker = gbar_shaker * (m_shk * m_shk * m_shk) * h_shk

        mcal_ax_inf = torch.sigmoid((vs + 28.0) * (1.0 / 5.2))
        m_cal_ax.sub_(mcal_ax_inf).mul_(q_cal_ax_s).add_(mcal_ax_inf)
        j_ca_ax = j_ca_ax_scale * (m_cal_ax * m_cal_ax) * torch.clamp(e_ca - vs, min=0.0)
        vh_bk_ax = -12.0 - 24.0 * (j_ca_ax / (j_ca_ax + 3.5))
        mbk_ax_inf = torch.sigmoid((vs - vh_bk_ax) * (1.0 / 6.8))
        m_bk_hh.sub_(mbk_ax_inf).mul_(q_bk_nano_s).add_(mbk_ax_inf)
        g_bk_nano = dg_bk_nano_scale * m_bk_hh

        g_nap_cur = gbar_nap_eff * m_nap
        i_nap_sub = g_nap_cur * torch.clamp(e_na - vs, min=0.0)
        na_eff = torch.clamp(na_ex_base + kna_nap_micro * i_nap_sub, min=0.0)
        na_eff3 = na_eff * na_eff * na_eff
        g_kna = gbar_kna * (na_eff3 / (kna_k3 + na_eff3))

        g_nat = gbar_na * (m_na * m_na * m_na) * h_na
        g_nar_cur = gbar_nar_eff * r_nar * torch.sigmoid(-(vs + 38.0) * (1.0 / 5.0)) * torch.sigmoid((vs + 64.0) * (1.0 / 5.0))
        g_na = g_nat + g_nar_cur + g_nap_cur

        n2 = n_kv * n_kv
        g_kv = gbar_kv * (n2 * n2) * h_kv
        g_a = gbar_a_tr * (m_a * m_a * m_a) * h_a
        g_shab = gbar_shab * (m_shab * m_shab)
        g_cat = gbar_cat_eff * (m_cat * m_cat) * h_cat
        g_cal = g_cal_d_max * (m_cal * m_cal)
        g_ca_tot = g_cat + g_cal
        g_ih = gbar_ih * r_ih

        gk_d = g_a + g_shab + 0.30 * g_kna + gk_dend_mod_tr
        gk_s = g_kv + g_shaker + g_bk_nano + 0.70 * g_kna + g_bk + g_dsk + g_dsk_ca + g_kcnq + gk_extra

        # 5. Live 25 us 8-Branch Active Channels + Exact 2-Level Hines/Schur Elimination
        g_cal_b = g_cal_b_max
        g_nmda_eff_b = g_cal_b_max
        g_ach_b_tot = g_cal_b_max
        g_tr_sub = zero_col
        i_tr_sub = zero_col
        g_ach_tot_sub = g_ach_d
        g_gaba_tot_sub = g_gaba_d
        g_cl_tot_sub = g_glucl_d
        if tree_active:
            mcl_b_inf = torch.sigmoid((v_b - cal_vh_b) * cal_ik_b)
            m_cal_b.sub_(mcl_b_inf).mul_(q_cal_s).add_(mcl_b_inf)
            g_cal_b = g_cal_b_max * (m_cal_b * m_cal_b)

            ma_b_inf = torch.sigmoid((v_b - shal_vh_m) * shal_ik_m)
            ha_b_inf = torch.sigmoid(-(v_b - shal_vh_h) * shal_ik_h)
            m_shal_b.sub_(ma_b_inf).mul_(q_ma_s).add_(ma_b_inf)
            h_shal_b.sub_(ha_b_inf).mul_(q_ha_s).add_(ha_b_inf)
            g_shal_b = gbar_shal_b * (m_shal_b * m_shal_b * m_shal_b) * h_shal_b

            mbk_b_inf = torch.sigmoid((v_b - vh_bk_b) * 0.1)
            m_bk_b.sub_(mbk_b_inf).mul_(q_bk_b_s).add_(mbk_b_inf)
            g_bk_b = (0.45 * dg_bk_b) * m_bk_b

            gk_b_dyn = g_shal_b + g_bk_b
            g_ach_b_tot = g_ach_f_b + g_ach_s_b
            g_cl_b = g_glucl_b + g_ort_b if has_ort else g_glucl_b

            g_mem_b = g_mem_const_b + g_ach_b_tot
            g_mem_b.add_(g_gaba_b).add_(g_cl_b).add_(g_cal_b).add_(gk_b_dyn)
            if enable_nmda:
                b_mg = torch.reciprocal(1.0 + nmda_mg_coeff * torch.exp(torch.clamp(-mg_slope * v_b, -20.0, 20.0)))
                nmda_unblock_b.copy_(b_mg)
                g_nmda_eff_b = g_nmda_b * b_mg
                g_mem_b.add_(g_nmda_eff_b)

            i_rev_b = i_rev_const_b + g_gaba_b * e_gaba_i
            i_rev_b.addcmul_(g_cl_b, e_glucl_i).add_(g_cal_b, alpha=e_ca).addcmul_(gk_b_dyn, e_k_vec)

            if not is_2p6d:
                inv_den_d = torch.reciprocal(1.0 + inv_c_d * (g_mem_b[:, 4:] + g_ax_d))
                a_d = (v_b[:, 4:] + inv_c_d * i_rev_b[:, 4:]) * inv_den_d
                b_d = inv_c_g_ax_d * inv_den_d

                gm_p = g_mem_b[:, :4] + g_ax_d * (1.0 - b_d)
                ir_p = i_rev_b[:, :4] + g_ax_d * a_d
                inv_den_p = torch.reciprocal(1.0 + inv_c_p * (gm_p + g_ax_p))
                a_p = (v_b[:, :4] + inv_c_p * ir_p) * inv_den_p
                b_p = inv_c_g_ax_p * inv_den_p

                g_tr_sub = torch.sum(g_ax_p * (1.0 - b_p), dim=1, keepdim=True)
                i_tr_sub = torch.sum(g_ax_p * a_p, dim=1, keepdim=True)
                alpha_b[:, :4].copy_(a_p)
                alpha_b[:, 4:].copy_(a_d + b_d * a_p)
                beta_b[:, :4].copy_(b_p)
                beta_b[:, 4:].copy_(b_d * b_p)

                # Sparse exact T4/T5 serial chain D0(4)->P0(0)->P2(2)->Trunk (ONLY T4/T5 rows, 10x faster!)
                if has_serial_t45:
                    ap_s = a_p.index_select(0, t45_idx)
                    bp_s = b_p.index_select(0, t45_idx)
                    ad_s = a_d.index_select(0, t45_idx)
                    bd_s = b_d.index_select(0, t45_idx)
                    gm_2s = gm_p.index_select(0, t45_idx)[:, 2] + g02_t45 * (1.0 - bp_s[:, 0])
                    ir_2s = ir_p.index_select(0, t45_idx)[:, 2] + g02_t45 * ap_s[:, 0]
                    v2_s = v_b.index_select(0, t45_idx)[:, 2]
                    inv_den_2s = torch.reciprocal(1.0 + inv_c2_t45 * (gm_2s + g2t_t45))
                    a2_s = (v2_s + inv_c2_t45 * ir_2s) * inv_den_2s
                    b2_s = inv_c2_g2t_t45 * inv_den_2s

                    a0_t = ap_s[:, 0] + bp_s[:, 0] * a2_s
                    b0_t = bp_s[:, 0] * b2_s
                    a4_t = ad_s[:, 0] + bd_s[:, 0] * a0_t
                    b4_t = bd_s[:, 0] * b0_t
                    a6_t = ad_s[:, 2] + bd_s[:, 2] * a2_s
                    b6_t = bd_s[:, 2] * b2_s

                    alpha_b[:, 0].index_copy_(0, t45_idx, a0_t)
                    alpha_b[:, 2].index_copy_(0, t45_idx, a2_s)
                    alpha_b[:, 4].index_copy_(0, t45_idx, a4_t)
                    alpha_b[:, 6].index_copy_(0, t45_idx, a6_t)
                    beta_b[:, 0].index_copy_(0, t45_idx, b0_t)
                    beta_b[:, 2].index_copy_(0, t45_idx, b2_s)
                    beta_b[:, 4].index_copy_(0, t45_idx, b4_t)
                    beta_b[:, 6].index_copy_(0, t45_idx, b6_t)

                    g_tr_t45 = g1t_t45 * (1.0 - bp_s[:, 1]) + g2t_t45 * (1.0 - b2_s) + g3t_t45 * (1.0 - bp_s[:, 3])
                    i_tr_t45 = g1t_t45 * ap_s[:, 1] + g2t_t45 * a2_s + g3t_t45 * ap_s[:, 3]
                    g_tr_sub.squeeze(1).index_copy_(0, t45_idx, g_tr_t45)
                    i_tr_sub.squeeze(1).index_copy_(0, t45_idx, i_tr_t45)
            else:
                inv_den_d = torch.reciprocal(1.0 + inv_c_d * (g_mem_b[:, 2:] + g_ax_d))
                a_d = (v_b[:, 2:] + inv_c_d * i_rev_b[:, 2:]) * inv_den_d
                b_d = inv_c_g_ax_d * inv_den_d
                g_ch = (g_ax_d * (1.0 - b_d)).reshape(-1, 2, 3).sum(dim=2)
                i_ch = (g_ax_d * a_d).reshape(-1, 2, 3).sum(dim=2)

                gm_p = g_mem_b[:, :2] + g_ch
                ir_p = i_rev_b[:, :2] + i_ch
                inv_den_p = torch.reciprocal(1.0 + inv_c_p * (gm_p + g_ax_p))
                a_p = (v_b[:, :2] + inv_c_p * ir_p) * inv_den_p
                b_p = inv_c_g_ax_p * inv_den_p

                g_tr_sub = torch.sum(g_ax_p * (1.0 - b_p), dim=1, keepdim=True)
                i_tr_sub = torch.sum(g_ax_p * a_p, dim=1, keepdim=True)
                a_p_rep = torch.stack((a_p[:, 0], a_p[:, 0], a_p[:, 0], a_p[:, 1], a_p[:, 1], a_p[:, 1]), dim=1)
                b_p_rep = torch.stack((b_p[:, 0], b_p[:, 0], b_p[:, 0], b_p[:, 1], b_p[:, 1], b_p[:, 1]), dim=1)
                alpha_b[:, :2].copy_(a_p)
                alpha_b[:, 2:].copy_(a_d + b_d * a_p_rep)
                beta_b[:, :2].copy_(b_p)
                beta_b[:, 2:].copy_(b_d * b_p_rep)

            g_ach_tot_sub = g_ach_b_tot.sum(dim=1, keepdim=True) + g_ach_ext
            g_gaba_tot_sub = g_gaba_b.sum(dim=1, keepdim=True) + g_gaba_ext
            g_cl_tot_sub = g_cl_b.sum(dim=1, keepdim=True) + g_glucl_ext
        else:
            g_cl_tot_sub = g_glucl_d + g_ort_d if has_ort else g_glucl_d

        # 6. O(M <= N) Biological Ephaptic Extracellular Field Coupling
        if has_eph:
            vd_m = vd.squeeze(1).index_select(0, eph_neuron_idx)
            vs_m = vs.squeeze(1).index_select(0, eph_neuron_idx)
            g_ach_m = g_ach_tot_sub.squeeze(1).index_select(0, eph_neuron_idx)
            g_gaba_m = g_gaba_tot_sub.squeeze(1).index_select(0, eph_neuron_idx)
            g_glucl_m = g_cl_tot_sub.squeeze(1).index_select(0, eph_neuron_idx)
            g_na_m = g_na.squeeze(1).index_select(0, eph_neuron_idx)
            g_kv_m = g_kv.squeeze(1).index_select(0, eph_neuron_idx)

            i_sens_in = eph_emit_w * (
                g_ach_m * torch.clamp(-vd_m, min=0.0)
                + i_ext_d_m_const
                + i_ext_s_m_const
                + 0.10 * g_na_m * torch.clamp(e_na - vs_m, min=0.0)
                + g_gaba_m * (e_gaba_m - vd_m)
                + g_glucl_m * (e_glucl_m - vd_m)
            )
            i_lam_in = g_ach_m * (-vd_m) + i_ext_d_m_const + g_gaba_m * (e_gaba_m - vd_m) + g_glucl_m * (e_glucl_m - vd_m)
            i_axon_in = g_na_m * (e_na - vs_m) + g_kv_m * (e_k_m - vs_m)
            i_in_m = torch.where(eph_is_sens, i_sens_in, torch.where(eph_is_lam, i_lam_in, i_axon_in))

            i_fasc_buf.zero_()
            i_fasc_buf.index_add_(0, eph_fasc_idx, i_in_m)
            v_ext_tgt = torch.clamp(-fasc_r_eff * i_fasc_buf, -fasc_v_clip, fasc_v_clip)
            v_ext_fasc.sub_(v_ext_tgt).mul_(fasc_q_ext).add_(v_ext_tgt)

            v_ext_m = v_ext_fasc.index_select(0, eph_fasc_idx)
            v_ext_col.squeeze(1).index_copy_(0, eph_neuron_idx, v_ext_m)

            g_dend_eph = eph_g_ld + g_ach_m + g_gaba_m + g_glucl_m
            i_eph_d_m = torch.where(eph_is_dend_cleft, g_dend_eph * v_ext_m, zero_eph_m)
            i_eph_s_m = torch.where(eph_is_axon, -eph_g_c * v_ext_m, zero_eph_m)
            i_eph_d_col.squeeze(1).index_copy_(0, eph_neuron_idx, i_eph_d_m)
            i_eph_s_col.squeeze(1).index_copy_(0, eph_neuron_idx, i_eph_s_m)

        # 7. Exact Unipolar 3-Compartment Schur Backward-Euler Solve + Immediate Branch Back-Substitution
        alpha_soma = (v_soma + inv_csoma_sub * i_soma_rhs_const) * inv_denom_soma
        g_cl_d = g_glucl_d + g_ort_d if (has_ort and not tree_active) else g_glucl_d
        g_d_sum = g_d_const_tr + g_ach_d + g_gaba_d + g_cl_d + gk_d + g_ca_tot + g_ih
        i_d_rev = (
            i_d_const_tr
            + g_gaba_d * e_gaba_i
            + g_cl_d * e_glucl_i
            + gk_d * e_k_vec
            + g_ca_tot * e_ca
            + g_ih * e_h
            + g_cbf * alpha_soma
        )
        g_nmda_eff_d = zero_col
        if tree_active:
            g_d_sum = g_d_sum + g_tr_sub
            i_d_rev = i_d_rev + i_tr_sub
        elif has_nmda_d:
            b_mg_d = torch.reciprocal(1.0 + nmda_mg_coeff * torch.exp(torch.clamp(-mg_slope * vd, -20.0, 20.0)))
            nmda_unblock_d.copy_(b_mg_d)
            g_nmda_eff_d = g_nmda_d * b_mg_d
            g_d_sum = g_d_sum + g_nmda_eff_d

        if has_gap_d or has_rect_d:
            g_d_sum = g_d_sum + ggap_d_sub
            i_d_rev = i_d_rev + igap_d_sub

        g_s_sum = g_s_const + g_na + gk_s
        i_s_rev = i_s_const + g_na * e_na + gk_s * e_k_vec
        if has_gap_s or has_rect_s:
            g_s_sum = g_s_sum + ggap_s_rect_sub
            i_s_rev = i_s_rev + igap_s_rect_sub
        if has_eph:
            i_d_rev = i_d_rev + i_eph_d_col
            i_s_rev = i_s_rev + i_eph_s_col

        a11 = 1.0 + inv_cd_sub * g_d_sum
        a22 = 1.0 + inv_cs_sub * g_s_sum
        rhs_d = vd + inv_cd_sub * i_d_rev
        rhs_s = vs + inv_cs_sub * i_s_rev
        inv_det = torch.reciprocal(a11 * a22 - a12_a21)

        vd_new = torch.clamp((a22 * rhs_d - a12 * rhs_s) * inv_det, -90.0, 55.0)
        vs_new = torch.clamp((-a21 * rhs_d + a11 * rhs_s) * inv_det, -90.0, 55.0)
        vsoma_new = torch.clamp(alpha_soma + beta_soma * vd_new, -90.0, 35.0)

        prev_vs_mV.copy_(vs)
        v_d.copy_(vd_new)
        v_s.copy_(vs_new)
        v_soma.copy_(vsoma_new)
        torch.maximum(step_vs_peak_col, vs_new, out=step_vs_peak_col)
        torch.maximum(step_vd_peak_col, vd_new, out=step_vd_peak_col)

        if tree_active:
            v_b.copy_(torch.clamp(alpha_b + beta_b * vd_new, v_min_b, v_max_b))
            torch.maximum(step_vb_peak, v_b, out=step_vb_peak)
            v_b_neg = torch.clamp(-v_b, min=0.0)
            v_b_ca_df = torch.clamp(e_ca - v_b, min=0.0)
            acc_i_ca_b.addcmul_(g_cal_b, v_b_ca_df, value=dt_sub)
            acc_i_ca_b.addcmul_(f_ca_ach_fast * g_ach_f_b + ca_frac_ach * g_ach_s_b, v_b_neg, value=dt_sub)
            if enable_nmda:
                acc_i_nmda_b.addcmul_(g_nmda_eff_b, v_b_neg, value=dt_sub)
                acc_i_ca_b.addcmul_(g_nmda_eff_b, v_b_ca_df, value=dt_sub * (0.35 * nmda_ca_frac))

        # 8. Exact Substep-Integrated Ion Flux Accumulation (all 40 substeps!)
        vd_neg = torch.clamp(-vd_new, min=0.0)
        i_ca_ach_d = (f_ca_ach_fast * g_ach_f_d + ca_frac_ach * g_ach_s_d) * vd_neg
        i_ca_nmda_d = (0.35 * nmda_ca_frac) * g_nmda_eff_d * torch.clamp(e_ca - vd_new, min=0.0)
        acc_i_ca_d.add_(g_ca_tot * torch.clamp(e_ca - vd_new, min=0.0) + i_ca_ach_d + i_ca_nmda_d, alpha=dt_sub)
        vs_na_df = torch.clamp(e_na - vs_new, min=0.0)
        acc_i_nat_s.add_(g_nat * vs_na_df, alpha=dt_sub)
        acc_i_nap_s.add_((g_nap_cur + g_nar_cur) * vs_na_df, alpha=dt_sub)
        acc_i_cat_na_d.add_(0.55 * (g_ach_tot_sub + g_nmda_eff_d) * vd_neg, alpha=dt_sub)
        i_cl_sub = (
            (g_gaba_tot_sub + gi_bg_eff) * (vd_new - e_gaba_i)
            + g_cl_tot_sub * (vd_new - e_glucl_i)
        )
        if has_ext_opto:
            i_cl_sub = i_cl_sub + ext_g_opto_cl * (vd_new - e_gaba_i)
        acc_i_cl_in.add_(i_cl_sub, alpha=dt_sub)

        # 9. Action-Potential Crossing, Substep Timestamp & Half-Width Tracking
        above_hw = sp_bool_mask & (vs_new >= ap_hw_v)
        ap_above_dur_ms.copy_(torch.where(above_hw, ap_above_dur_ms + dt_sub, ap_above_dur_ms))
        ap_cur_peak_mV.copy_(torch.where(above_hw, torch.maximum(ap_cur_peak_mV, vs_new), ap_cur_peak_mV))

        new_ap = sp_bool_mask & (~ap_triggered) & (prev_vs_mV < ap_det_v) & (vs_new >= ap_det_v)
        if pharm_para_avail < 0.15:
            new_ap = torch.zeros_like(new_ap)
        ap_triggered.logical_or_(new_ap)
        first_in_ms = new_ap & (~sp_1ms_bool)
        t_sub_ms = float(k) * dt_sub
        last_spike_offset_col.masked_fill_(first_in_ms, t_sub_ms)
        sp_1ms_bool.logical_or_(new_ap)
        new_ap_f = new_ap.to(dtype=torch.float32)
        g_bk.addcmul_(new_ap_f, dg_bk_ap)
        g_dsk.addcmul_(new_ap_f, dg_dsk)
        g_kcnq.addcmul_(new_ap_f, dg_kcnq)

        cresting = ap_triggered & (vs_new < prev_vs_mV)
        last_ap_peak_col.copy_(torch.where(cresting, ap_cur_peak_mV, last_ap_peak_col))

        finished_ap = ap_triggered & (~above_hw)
        last_ap_peak_col.copy_(torch.where(finished_ap, ap_cur_peak_mV, last_ap_peak_col))
        last_ap_halfwidth_col.copy_(torch.where(finished_ap, ap_above_dur_ms, last_ap_halfwidth_col))
        ca_new = torch.clamp(torch.pow(torch.clamp(ap_above_dur_ms * inv_hw_ref, min=0.1), ap_ca_exp), ap_ca_min, ap_ca_max)
        ap_ca_factor_col.copy_(torch.where(finished_ap, ca_new, ap_ca_factor_col))
        ap_triggered.masked_fill_(finished_ap, False)

        reset_excursion = (~above_hw) & (~ap_triggered)
        ap_above_dur_ms.masked_fill_(reset_excursion, 0.0)
        ap_cur_peak_mV.copy_(torch.where(reset_excursion, vs_new, ap_cur_peak_mV))


_fused_subms_hh_tree_loop = torch.jit.script(_subms_hh_tree_loop_impl)


class SubMsHHEphapticSolver:
    """Sub-millisecond (25 us) Fused Unipolar 3-Comp HH (`Para` Isoforms) + 8-Branch Tree + `O(N)` Ephaptic Solver."""

    def __init__(
        self,
        engine: MaleCNSEngine,
        substeps: int = 40,
        enable_ephaptic: bool = True,
        **param_overrides: float,
    ) -> None:
        if int(substeps) < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}")

        self.engine: MaleCNSEngine = engine
        self.num_neurons: int = engine.num_neurons
        self.device: torch.device = engine.device
        self.substeps: int = int(substeps)
        self.dt_sub_ms: float = float(engine.dt_ms) / float(self.substeps)
        self.enable_ephaptic: bool = bool(enable_ephaptic)

        # Register onto engine so MultiBranchDendriticTree enables lazy zero-double-advance rollback buffers
        engine._hh_solver = self
        if engine._dendrite_tree is not None and hasattr(engine._dendrite_tree, "_ensure_substep_buffers"):
            engine._dendrite_tree._ensure_substep_buffers()

        self.params: dict[str, float] = dict(SUBMS_HH_DEFAULTS)
        for k, v in param_overrides.items():
            if k not in self.params:
                raise ValueError(f"Unknown SubMsHHEphapticSolver parameter: {k}")
            self.params[k] = float(v)

        p = self.params
        dt_sub = self.dt_sub_ms

        self.e_na: float = float(p["e_na_mv"])
        self.e_k: float = float(p["e_k_mv"])
        self.ap_detect_v_mv: float = float(p["ap_detect_v_mv"])
        self.ap_halfwidth_v_mv: float = float(p["ap_halfwidth_v_mv"])
        self.ap_hw_ref_ms: float = float(p["ap_hw_ref_ms"])
        self.ap_ca_exp: float = float(p["ap_ca_exp"])
        self.ap_ca_min: float = float(p["ap_ca_min"])
        self.ap_ca_max: float = float(p["ap_ca_max"])

        self.c_d: torch.Tensor = engine.c_d.clone()
        self.c_s: torch.Tensor = engine.c_s.clone()
        self.inv_cd_sub: torch.Tensor = engine.inv_cd / float(self.substeps)
        self.inv_cd_trunk_sub: torch.Tensor = engine.inv_cd_trunk / float(self.substeps)
        self.inv_cs_sub: torch.Tensor = engine.inv_cs / float(self.substeps)
        self.inv_csoma_sub: torch.Tensor = engine.inv_csoma / float(self.substeps)

        self.q_ach_sub: float = math.exp(-dt_sub / float(engine.params["tau_ach_ms"]))
        self.q_ach_fast_sub: float = math.exp(-dt_sub / float(engine.params.get("tau_ach_fast_ms", 2.0)))
        self.q_ach_slow_sub: float = math.exp(-dt_sub / float(engine.params.get("tau_ach_slow_ms", 8.5)))
        self.q_gaba_vec_sub: torch.Tensor = torch.exp(-dt_sub / engine.tau_gaba_vec)
        self.q_glucl_sub: float = math.exp(-dt_sub / float(engine.params["tau_glucl_ms"]))
        self.q_ort_sub: float = math.exp(-dt_sub / float(engine.params.get("tau_ort_ms", 1.6)))
        self.q_ma_sub: float = math.exp(-dt_sub / float(engine.params["tau_ma_ms"]))
        self.q_ha_sub: float = math.exp(-dt_sub / float(engine.params["tau_ha_ms"]))
        self.q_shab_sub: float = math.exp(-dt_sub / float(engine.params["tau_shab_ms"]))
        self.q_nap_sub: float = math.exp(-dt_sub / float(engine.params["tau_nap_ms"]))
        self.q_cat_m_sub: float = math.exp(-dt_sub / float(engine.params["tau_cat_m_ms"]))
        self.q_cat_h_sub: float = math.exp(-dt_sub / float(engine.params["tau_cat_h_ms"]))
        self.q_cal_sub: float = math.exp(-dt_sub / float(engine.params["tau_cal_ms"]))
        self.q_cal_cdi_sub: float = math.exp(-dt_sub / float(engine.params.get("tau_cal_cdi_ms", 260.0)))
        self.q_ih_sub: float = math.exp(-dt_sub / float(engine.params["tau_ih_ms"]))
        self.q_bk_sub: float = math.exp(-dt_sub / float(engine.params["tau_bk_ms"]))
        self.q_dsk_sub: float = math.exp(-dt_sub / float(engine.params["tau_dsk_ms"]))
        self.q_kcnq_sub: float = math.exp(-dt_sub / float(engine.params["tau_kcnq_ms"]))
        self.q_shk_m_sub: float = math.exp(-dt_sub / float(engine.params.get("tau_shk_m_ms", 0.45)))
        self.q_shk_h_sub: float = math.exp(-dt_sub / float(engine.params.get("tau_shk_h_ms", 4.5)))
        self.q_cal_ax_sub: float = math.exp(-dt_sub / 0.45)
        self.q_bk_nano_sub: float = math.exp(-dt_sub / 0.26)

        # Capacitance-matched Para (DmNav) splice isoforms & Kv maximal conductances on compact distal SIZ `c_s`!
        # PARA_GF_FAST (isoform 0: DNp01, TTMn, PSI, OCG) gets 1.35x gbar_na & gbar_kv density for sharp 0.25 ms APs!
        sp_mask_f = engine.is_spiking_bool.to(dtype=torch.float32)
        self._c_siz_eff: torch.Tensor = torch.maximum(self.c_s, 0.85 * engine._g_c_base)
        is_gf_fast = (engine.para_isoform_id == 0) & engine.is_spiking_bool
        gf_na_mult = torch.where(is_gf_fast, torch.full_like(self._c_siz_eff, 1.35), torch.ones_like(self._c_siz_eff))
        gf_kv_mult = torch.where(is_gf_fast, torch.full_like(self._c_siz_eff, 1.55), torch.ones_like(self._c_siz_eff))
        self._gbar_na_base: torch.Tensor = sp_mask_f * (float(p["rho_na_ns_per_pf"]) * self._c_siz_eff) * gf_na_mult
        self.gbar_na: torch.Tensor = self._gbar_na_base.clone()
        self.gbar_kv: torch.Tensor = sp_mask_f * (float(p["rho_kv_ns_per_pf"]) * self._c_siz_eff) * gf_kv_mult

        # Per-neuron Para splice-isoform kinetic vectors (O'Dowd 1995; Lin & Baines 2009/2012)
        self._para_dv_m_mv: torch.Tensor = engine.para_dv_m_mv
        self._para_dv_h_mv: torch.Tensor = engine.para_dv_h_mv
        self._na_tau_scale: torch.Tensor = engine.para_tau_scale
        is_tonic_exonl = (engine.para_isoform_id == 3) & engine.is_spiking_bool
        self._kv_tau_scale: torch.Tensor = torch.where(
            is_gf_fast,
            torch.full_like(self._c_siz_eff, 0.48),
            torch.where(is_tonic_exonl, torch.full_like(self._c_siz_eff, 1.18), torch.ones_like(self._c_siz_eff)),
        )
        self._para_f_nar: torch.Tensor = engine.para_f_nar
        self._v_shift: torch.Tensor = torch.zeros_like(engine.v_th)
        self._na_vh_m_vec: torch.Tensor = torch.zeros_like(engine.v_th)
        self._na_vh_h_vec: torch.Tensor = torch.zeros_like(engine.v_th)

        self._sim_time_ms: float = 0.0
        self._build_ephaptic_fascicles(engine)
        self._alloc_buffers()
        self.reset_state()

    def _build_ephaptic_fascicles(self, engine: MaleCNSEngine) -> None:
        n = engine.num_neurons
        t = engine.tables_np
        dev = self.device
        p = self.params

        fasc_id_np = np.full(n, -1, dtype=np.int64)
        fasc_names: list[str] = []
        fasc_struct_type: list[int] = []
        fasc_r_eff: list[float] = []
        fasc_tau_ms: list[float] = []
        fasc_v_clip: list[float] = []
        fasc_sizes: list[int] = []
        eph_emit_w_np = np.ones(n, dtype=np.float32)

        sensillum_names: list[str] = []
        axon_bundle_names: list[str] = []
        n_sensillum_neurons = 0
        n_lamina_cartridges = 0
        n_lamina_neurons = 0
        n_axon_neurons = 0

        def _add_fascicle(
            name: str,
            indices: list[int],
            struct_type: int,
            r_eff_gohm: float,
            tau_ms: float,
            v_clip_mv: float,
        ) -> bool:
            avail = [i for i in indices if fasc_id_np[i] < 0]
            if len(avail) < 2:
                return False
            fid = len(fasc_names)
            fasc_id_np[avail] = fid
            fasc_names.append(name)
            fasc_struct_type.append(struct_type)
            fasc_r_eff.append(float(r_eff_gohm))
            fasc_tau_ms.append(float(tau_ms))
            fasc_v_clip.append(float(v_clip_mv))
            fasc_sizes.append(len(avail))
            return True

        # --- Structure A: All 20 Co-housed Olfactory Sensilla partitioned into individual 2-4 neuron hairs (Zhang 2019) ---
        # Each individual hair holds at most 1 ORN per glomerulus class (never pooling ~30 hairs/antenna!).
        gmap = engine.get_orn_glomerulus_map()
        r_sens_base = float(p["sensillum_r_gohm"])
        tau_sens = float(p["sensillum_tau_ms"])
        clip_sens = float(p["sensillum_v_clip_mv"])

        for sens_name, glom_tuple in OLFACTORY_SENSILLA_MAP.items():
            k_classes = len(glom_tuple)
            for side_code in ("L", "R"):
                per_glom: list[tuple[int, list[int]]] = []
                for rank_idx, gname in enumerate(glom_tuple):
                    idx_arr = gmap.get(gname)
                    if idx_arr is None or len(idx_arr) == 0:
                        continue
                    sd_list = sorted(
                        (int(idx) for idx in idx_arr if engine.sides[int(idx)] == side_code and fasc_id_np[int(idx)] < 0),
                        key=lambda ii: int(engine.body_ids[ii]),
                    )
                    if sd_list:
                        per_glom.append((rank_idx, sd_list))
                if len(per_glom) < 2:
                    continue
                max_hairs = max(len(lst) for _, lst in per_glom)
                for hair_k in range(max_hairs):
                    members: list[int] = []
                    for rank_idx, sd_list in per_glom:
                        if hair_k < len(sd_list):
                            ii = sd_list[hair_k]
                            if fasc_id_np[ii] < 0:
                                w_morph = 1.38 if rank_idx == 0 else (0.82 if rank_idx == 1 else 0.65)
                                members.append(ii)
                                eph_emit_w_np[ii] = w_morph
                    if len(members) >= 2:
                        r_eff = r_sens_base * (float(k_classes) / float(len(members)))
                        fname = f"sensillum_{sens_name}_{side_code}_{hair_k}"
                        if _add_fascicle(fname, members, _STRUCT_SENSILLUM, r_eff, tau_sens, clip_sens):
                            sensillum_names.append(fname)
                            n_sensillum_neurons += fasc_sizes[-1]

        # --- Structure B: Optic-Lobe Lamina Cartridges (Weckstrom & Laughlin 2010) ---
        r_lam_base = float(p["lamina_r_gohm"])
        tau_lam = float(p["lamina_tau_ms"])
        clip_lam = float(p["lamina_v_clip_mv"])

        if "hex1" in t and "hex2" in t:
            hex1 = t["hex1"]
            hex2 = t["hex2"]
            r16_set = set(int(i) for i in t.get("idx_R1_R6", np.zeros(0, dtype=np.int64)))
            cart_groups: dict[tuple[str, int, int], list[int]] = {}
            for i in range(n):
                if fasc_id_np[i] >= 0:
                    continue
                is_r16 = i in r16_set
                is_l123 = (
                    engine.superclasses[i] == "ol_intrinsic"
                    and engine.cell_types[i] in ("L1", "L2", "L3")
                )
                if not (is_r16 or is_l123):
                    continue
                h1 = float(hex1[i])
                h2 = float(hex2[i])
                side_i = engine.sides[i]
                if side_i not in ("L", "R") or not (math.isfinite(h1) and math.isfinite(h2)):
                    continue
                key = (side_i, int(round(h1)), int(round(h2)))
                cart_groups.setdefault(key, []).append(i)

            for (side_code, h1_i, h2_i), members in sorted(cart_groups.items()):
                if len(members) < 2:
                    continue
                r_eff = r_lam_base * (9.0 / float(max(2, len(members))))
                fname = f"lamina_{side_code}_{h1_i}_{h2_i}"
                if _add_fascicle(fname, members, _STRUCT_LAMINA_CARTRIDGE, r_eff, tau_lam, clip_lam):
                    n_lamina_cartridges += 1
                    n_lamina_neurons += fasc_sizes[-1]

        # --- Structure C: Tightly Fasciculated White-Matter Axon Bundles (Anastassiou 2011) ---
        r_axon_base = float(p["axon_r_gohm"])
        tau_axon = float(p["axon_tau_ms"])
        clip_axon = float(p["axon_v_clip_mv"])

        kc_idx = t.get("idx_KC", np.zeros(0, dtype=np.int64))
        mb_bundles: dict[tuple[str, str], list[int]] = {}
        for idx in kc_idx:
            i = int(idx)
            side_i = engine.sides[i]
            if side_i not in ("L", "R"):
                continue
            ct = engine.cell_types[i]
            if ct.startswith("KCg"):
                bname = "KCg"
            elif ct.startswith("KCab-p"):
                bname = "KCab-p"
            elif ct.startswith("KCab"):
                bname = "KCab"
            elif ct.startswith(("KCa'b'", "KCapbp", "KCa`b`")):
                bname = "KCapbp"
            else:
                bname = "KC_other"
            mb_bundles.setdefault((bname, side_i), []).append(i)

        for (bname, side_code), members in sorted(mb_bundles.items()):
            if len(members) < 2:
                continue
            r_eff = r_axon_base / float(len(members))
            fname = f"mb_peduncle_{bname}_{side_code}"
            if _add_fascicle(fname, members, _STRUCT_AXON_BUNDLE, r_eff, tau_axon, clip_axon):
                axon_bundle_names.append(fname)
                n_axon_neurons += fasc_sizes[-1]

        dn_idx = t.get("idx_DN", np.zeros(0, dtype=np.int64))
        dn_esc_set = set(int(i) for i in t.get("idx_DN_escape", np.zeros(0, dtype=np.int64)))
        neck_bundles: dict[tuple[str, str], list[int]] = {}
        for idx in dn_idx:
            i = int(idx)
            side_i = engine.sides[i]
            if side_i not in ("L", "R"):
                continue
            ct = engine.cell_types[i]
            if i in dn_esc_set or ct.startswith("DNp"):
                tract = "cervical_gf_fast"
            elif ct.startswith(("DNa", "DNb", "DNd")):
                tract = "cervical_steering_fast"
            else:
                tract = "cervical_dn_main"
            neck_bundles.setdefault((tract, side_i), []).append(i)

        for (tract, side_code), members in sorted(neck_bundles.items()):
            if len(members) < 2:
                continue
            r_eff = r_axon_base / float(len(members))
            fname = f"neck_{tract}_{side_code}"
            if _add_fascicle(fname, members, _STRUCT_AXON_BUNDLE, r_eff, tau_axon, clip_axon):
                axon_bundle_names.append(fname)
                n_axon_neurons += fasc_sizes[-1]

        self.n_fascicles: int = len(fasc_names)
        self._fascicle_names: tuple[str, ...] = tuple(fasc_names)
        self._fascicle_struct_type_np: np.ndarray = np.array(fasc_struct_type, dtype=np.int64)
        self._fascicle_sizes_np: np.ndarray = np.array(fasc_sizes, dtype=np.int64)
        self._sensillum_names: tuple[str, ...] = tuple(sensillum_names)
        self._axon_bundle_names: tuple[str, ...] = tuple(axon_bundle_names)
        self._n_sensillum_neurons: int = n_sensillum_neurons
        self._n_lamina_cartridges: int = n_lamina_cartridges
        self._n_lamina_neurons: int = n_lamina_neurons
        self._n_axon_neurons: int = n_axon_neurons

        self.fascicle_id: torch.Tensor = torch.from_numpy(fasc_id_np).to(device=dev, dtype=torch.long)

        coupled_idx_np = np.where(fasc_id_np >= 0)[0].astype(np.int64)
        coupled_fid_np = fasc_id_np[coupled_idx_np].astype(np.int64)
        coupled_stype_np = (
            self._fascicle_struct_type_np[coupled_fid_np]
            if len(coupled_idx_np) > 0
            else np.zeros(0, dtype=np.int64)
        )

        self._eph_neuron_idx: torch.Tensor = torch.from_numpy(coupled_idx_np).to(device=dev, dtype=torch.long)
        self._eph_fasc_idx: torch.Tensor = torch.from_numpy(coupled_fid_np).to(device=dev, dtype=torch.long)
        self._eph_emit_w: torch.Tensor = torch.from_numpy(eph_emit_w_np[coupled_idx_np]).to(device=dev, dtype=torch.float32)
        self._eph_is_sens: torch.Tensor = torch.from_numpy(coupled_stype_np == _STRUCT_SENSILLUM).to(device=dev)
        self._eph_is_lam: torch.Tensor = torch.from_numpy(coupled_stype_np == _STRUCT_LAMINA_CARTRIDGE).to(device=dev)
        self._eph_is_dend_cleft: torch.Tensor = self._eph_is_sens | self._eph_is_lam
        self._eph_is_axon: torch.Tensor = torch.from_numpy(coupled_stype_np == _STRUCT_AXON_BUNDLE).to(device=dev)

        if self.n_fascicles > 0:
            self._fasc_r_eff: torch.Tensor = torch.tensor(fasc_r_eff, dtype=torch.float32, device=dev)
            self._fasc_v_clip: torch.Tensor = torch.tensor(fasc_v_clip, dtype=torch.float32, device=dev)
            q_ext_list = [math.exp(-self.dt_sub_ms / max(1e-4, tau)) for tau in fasc_tau_ms]
            self._fasc_q_ext: torch.Tensor = torch.tensor(q_ext_list, dtype=torch.float32, device=dev)
        else:
            self._fasc_r_eff = torch.zeros(0, dtype=torch.float32, device=dev)
            self._fasc_v_clip = torch.zeros(0, dtype=torch.float32, device=dev)
            self._fasc_q_ext = torch.zeros(0, dtype=torch.float32, device=dev)

        if self._eph_neuron_idx.numel() > 0:
            self._eph_g_ld: torch.Tensor = engine.g_ld.squeeze(1).index_select(0, self._eph_neuron_idx)
            self._eph_g_c: torch.Tensor = engine.g_c.squeeze(1).index_select(0, self._eph_neuron_idx).clone()
        else:
            self._eph_g_ld = torch.zeros(0, dtype=torch.float32, device=dev)
            self._eph_g_c = torch.zeros(0, dtype=torch.float32, device=dev)

    def _alloc_buffers(self) -> None:
        n = self.num_neurons
        dev = self.device

        self.m_na = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.h_na = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.r_nar = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.n_kv = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.h_kv = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.m_cal_ax = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.m_bk_hh = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self._ap_above_dur_ms = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ap_cur_peak_mV = torch.full((n, 1), -85.0, dtype=torch.float32, device=dev)
        self._ap_triggered = torch.zeros((n, 1), dtype=torch.bool, device=dev)
        self._prev_vs_mV = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self._last_ap_peak_col = torch.full((n, 1), -85.0, dtype=torch.float32, device=dev)
        self._last_ap_halfwidth_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._last_spike_offset_col = torch.full((n, 1), -1.0, dtype=torch.float32, device=dev)
        self._ap_ca_factor_col = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self._v_ext_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._step_vs_peak_col = torch.full((n, 1), -85.0, dtype=torch.float32, device=dev)
        self._step_vd_peak_col = torch.full((n, 1), -85.0, dtype=torch.float32, device=dev)

        self.last_ap_peak_mV: torch.Tensor = self._last_ap_peak_col.squeeze(1)
        self.last_ap_halfwidth_ms: torch.Tensor = self._last_ap_halfwidth_col.squeeze(1)
        self.ap_halfwidth_ms: torch.Tensor = self.last_ap_halfwidth_ms
        self.last_spike_offset_ms: torch.Tensor = self._last_spike_offset_col.squeeze(1)
        self.spike_substep_time_ms: torch.Tensor = self.last_spike_offset_ms
        self.ap_ca_factor: torch.Tensor = self._ap_ca_factor_col.squeeze(1)
        self.v_ext_mV: torch.Tensor = self._v_ext_col.squeeze(1)
        self.step_vs_peak_mV: torch.Tensor = self._step_vs_peak_col.squeeze(1)
        self.step_vd_peak_mV: torch.Tensor = self._step_vd_peak_col.squeeze(1)
        self.step_vb_peak_mV: torch.Tensor | None = None

        self._v_ext_fasc = torch.zeros(self.n_fascicles, dtype=torch.float32, device=dev)
        self._i_fasc_buf = torch.zeros(self.n_fascicles, dtype=torch.float32, device=dev)
        self._i_eph_d_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._i_eph_s_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self._sp_1ms_bool = torch.zeros((n, 1), dtype=torch.bool, device=dev)
        self._sp_1ms_f = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_ach_f_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_ach_s_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_gaba_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_glucl_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_ort_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_nmda_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._igap_d_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ggap_d_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._igap_s_rect_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ggap_s_rect_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        # Static preallocated per-step input & accumulator buffers (zero allocation + CUDAGraph address stability)
        self._cg_g_d_const = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_i_d_const = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_g_s_const = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_i_s_const = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_i_soma_rhs = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_inv_denom_soma = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_beta_soma = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_a12 = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_a21 = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_a12_a21 = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_e_gaba_i = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_e_glucl_i = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_e_k_vec = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_g_dsk_ca = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_gi_bg_eff = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_q_gaba_s = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_q_dsk_s = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_q_kcnq_s = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_acc_i_ca_d = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_acc_i_nat_s = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_acc_i_nap_s = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_acc_i_cat_na_d = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_acc_i_cl_in = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        # Lazy (N, B) static buffers allocated only when a MultiBranchDendriticTree is active
        self._cg_tree_b: int = 0
        self._cg_gk_dend_mod_b: torch.Tensor | None = None
        self._cg_vh_bk_b: torch.Tensor | None = None
        self._cg_inv_c_b_sub: torch.Tensor | None = None
        self._cg_q_cal_cdi_b_1ms: torch.Tensor | None = None
        self._cg_acc_i_ca_b: torch.Tensor | None = None
        self._cg_acc_i_nmda_b: torch.Tensor | None = None
        self._cg_step_vb_peak: torch.Tensor | None = None

        # Win32-safe CUDA Graph cache (replays all 40 substeps in 1 GPU launch -> ~10x speedup on CUDA!)
        self.use_cuda_graph: bool = self.device.type == "cuda"
        self._force_eager_loop: bool = False
        self._cg_graph: Any = None
        self._cg_key: tuple[Any, ...] | None = None

        # Tiny dummy tensors passed into TorchScript kernel when tree_active == False
        self._dummy_b_f = torch.zeros((1, 8), dtype=torch.float32, device=dev)
        self._dummy_b_1 = torch.zeros((1, 1), dtype=torch.float32, device=dev)
        self._dummy_b_long = torch.zeros((0,), dtype=torch.long, device=dev)

    def _ensure_tree_cg_buffers(self, tree: Any) -> None:
        b = int(tree.n_branches)
        if self._cg_tree_b == b and self._cg_acc_i_ca_b is not None:
            return
        n = self.num_neurons
        dev = self.device
        self._cg_gk_dend_mod_b = torch.zeros((n, b), dtype=torch.float32, device=dev)
        self._cg_vh_bk_b = torch.zeros((n, b), dtype=torch.float32, device=dev)
        self._cg_inv_c_b_sub = torch.zeros((n, b), dtype=torch.float32, device=dev)
        self._cg_q_cal_cdi_b_1ms = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._cg_acc_i_ca_b = torch.zeros((n, b), dtype=torch.float32, device=dev)
        self._cg_acc_i_nmda_b = torch.zeros((n, b), dtype=torch.float32, device=dev)
        self._cg_step_vb_peak = torch.full((n, b), -85.0, dtype=torch.float32, device=dev)
        self.step_vb_peak_mV = self._cg_step_vb_peak
        self._cg_tree_b = b

    def _refresh_para_isoform_vectors(self, eng: MaleCNSEngine) -> None:
        """Sync homeostatic `s_para`, operant `_op_vth_shift`, and TTX `pharm_para_avail` cleanly."""
        p = self.params
        op_sh = eng._op_vth_shift if hasattr(eng, "_op_vth_shift") else 0.0
        v_th_no_iso = eng._v_th_base - 4.2 * torch.log(torch.clamp(eng.s_para, 0.50, 2.00)) + op_sh
        self._v_shift.copy_(
            torch.where(eng.is_spiking_bool, (v_th_no_iso - (-45.0)).clamp(-8.0, 8.0), torch.zeros_like(v_th_no_iso))
        )
        self._na_vh_m_vec.copy_(float(p["na_v_half_m_mv"]) + self._para_dv_m_mv + self._v_shift)
        self._na_vh_h_vec.copy_(float(p["na_v_half_h_mv"]) + self._para_dv_h_mv + self._v_shift)
        cc = float(getattr(eng, "chill_coma_paralysis", 0.0))
        eff_para = float(eng.pharm_para_avail) * ((1.0 - 0.88 * cc) if cc > 0.05 else 1.0)
        self.gbar_na.copy_(self._gbar_na_base * eng.s_para * eff_para)

    def _compute_hh_steady_states(
        self, v_rest: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p = self.params
        v_eff = v_rest - self._v_shift
        m_inf = torch.sigmoid((v_rest - self._na_vh_m_vec) / float(p["na_k_m_mv"]))
        h_inf = torch.sigmoid(-(v_rest - self._na_vh_h_vec) / float(p["na_k_h_mv"]))
        n_inf = torch.sigmoid((v_eff - float(p["kv_v_half_n_mv"])) / float(p["kv_k_n_mv"]))
        h_kv_floor = float(p["kv_h_floor"])
        h_kv_inf = h_kv_floor + (1.0 - h_kv_floor) * torch.sigmoid(
            -(v_eff - float(p["kv_v_half_h_mv"])) / float(p["kv_k_h_mv"])
        )
        return m_inf, h_inf, n_inf, h_kv_inf

    @torch.no_grad()
    def reset_state(self) -> None:
        """Reset all HH gating variables, `r_nar`, AP telemetry, and ephaptic potentials to resting equilibrium."""
        self._refresh_para_isoform_vectors(self.engine)
        v_rest = self.engine._v_s
        m_inf, h_inf, n_inf, h_kv_inf = self._compute_hh_steady_states(v_rest)
        sp_m = self.engine.is_spiking_bool

        self.m_na.copy_(torch.where(sp_m, m_inf, torch.zeros_like(m_inf)))
        self.h_na.copy_(torch.where(sp_m, h_inf, torch.ones_like(h_inf)))
        self.r_nar.zero_()
        self.n_kv.copy_(torch.where(sp_m, n_inf, torch.zeros_like(n_inf)))
        self.h_kv.copy_(torch.where(sp_m, h_kv_inf, torch.ones_like(h_kv_inf)))
        self.m_cal_ax.copy_(torch.where(sp_m, torch.sigmoid((v_rest + 28.0) / 5.2), torch.zeros_like(v_rest)))
        self.m_bk_hh.copy_(torch.where(sp_m, torch.sigmoid((v_rest + 12.0) / 6.8), torch.zeros_like(v_rest)))

        self._ap_above_dur_ms.zero_()
        self._ap_cur_peak_mV.copy_(v_rest)
        self._ap_triggered.zero_()
        self._prev_vs_mV.copy_(v_rest)

        self._last_ap_peak_col.copy_(v_rest)
        self._step_vs_peak_col.copy_(v_rest)
        self._step_vd_peak_col.copy_(self.engine._v_d)
        self._last_ap_halfwidth_col.zero_()
        self._last_spike_offset_col.fill_(-1.0)
        self._ap_ca_factor_col.fill_(1.0)
        self._v_ext_col.zero_()
        self._v_ext_fasc.zero_()
        self._i_fasc_buf.zero_()
        self._i_eph_d_col.zero_()
        self._i_eph_s_col.zero_()
        self._sp_1ms_bool.zero_()
        self._sp_1ms_f.zero_()
        self._sim_time_ms = 0.0

    @torch.no_grad()
    def step_1ms_with_substeps(
        self,
        engine: MaleCNSEngine | None = None,
        mb_plasticity: Any = None,
    ) -> torch.Tensor:
        """Advance `MaleCNSEngine` (and attached 8-branch tree) by `1.0 ms` across `substeps` x `25 us`."""
        eng = self.engine if engine is None else engine
        if eng.num_neurons != self.num_neurons:
            raise ValueError(
                f"Engine neuron count mismatch: solver has {self.num_neurons}, engine has {eng.num_neurons}"
            )

        n = eng.num_neurons
        d_bins = eng.n_delay_bins
        p = self.params
        dt_sub = self.dt_sub_ms
        n_sub = self.substeps
        tree = eng._dendrite_tree
        tree_active = bool(eng._tree_active_this_step and (tree is not None))
        pharm_on = eng._is_pharm_active()
        q10 = float(getattr(eng, "q10_kin", 1.0))
        dt_sub_kin = dt_sub * q10

        # Substep exponential decays (Q10-scaled)
        if abs(q10 - 1.0) > 1e-3:
            q_ach_f_s = self.q_ach_fast_sub ** q10
            q_ach_s_s = self.q_ach_slow_sub ** q10
            q_gaba_s = self.q_gaba_vec_sub.pow(q10)
            q_glucl_s = self.q_glucl_sub ** q10
            q_ort_s = self.q_ort_sub ** q10
            q_ma_s = self.q_ma_sub ** q10
            q_ha_s = self.q_ha_sub ** q10
            q_shab_s = self.q_shab_sub ** q10
            q_nap_s = self.q_nap_sub ** q10
            q_cat_m_s = self.q_cat_m_sub ** q10
            q_cat_h_s = self.q_cat_h_sub ** q10
            q_cal_s = self.q_cal_sub ** q10
            q_cal_cdi_s = self.q_cal_cdi_sub ** q10
            q_ih_s = self.q_ih_sub ** q10
            q_bk_s = self.q_bk_sub ** q10
            if hasattr(eng, "_tau_dsk_vec"):
                torch.clamp_min(eng._tau_dsk_vec, 1.0, out=self._cg_q_dsk_s)
                self._cg_q_dsk_s.reciprocal_().mul_(-(self.dt_sub_ms * q10)).exp_()
            else:
                self._cg_q_dsk_s.fill_(self.q_dsk_sub ** q10)
            if hasattr(eng, "_tau_kcnq_vec"):
                torch.clamp_min(eng._tau_kcnq_vec, 1.0, out=self._cg_q_kcnq_s)
                self._cg_q_kcnq_s.reciprocal_().mul_(-(self.dt_sub_ms * q10)).exp_()
            else:
                self._cg_q_kcnq_s.fill_(self.q_kcnq_sub ** q10)
            q_shk_m_s = self.q_shk_m_sub ** q10
            q_shk_h_s = self.q_shk_h_sub ** q10
            q_cal_ax_s = self.q_cal_ax_sub ** q10
            q_bk_nano_s = self.q_bk_nano_sub ** q10
        else:
            q_ach_f_s = self.q_ach_fast_sub
            q_ach_s_s = self.q_ach_slow_sub
            q_gaba_s = self.q_gaba_vec_sub
            q_glucl_s = self.q_glucl_sub
            q_ort_s = self.q_ort_sub
            q_ma_s = self.q_ma_sub
            q_ha_s = self.q_ha_sub
            q_shab_s = self.q_shab_sub
            q_nap_s = self.q_nap_sub
            q_cat_m_s = self.q_cat_m_sub
            q_cat_h_s = self.q_cat_h_sub
            q_cal_s = self.q_cal_sub
            q_cal_cdi_s = self.q_cal_cdi_sub
            q_ih_s = self.q_ih_sub
            q_bk_s = self.q_bk_sub
            if hasattr(eng, "_tau_dsk_vec"):
                torch.clamp_min(eng._tau_dsk_vec, 1.0, out=self._cg_q_dsk_s)
                self._cg_q_dsk_s.reciprocal_().mul_(-self.dt_sub_ms).exp_()
            else:
                self._cg_q_dsk_s.fill_(self.q_dsk_sub)
            if hasattr(eng, "_tau_kcnq_vec"):
                torch.clamp_min(eng._tau_kcnq_vec, 1.0, out=self._cg_q_kcnq_s)
                self._cg_q_kcnq_s.reciprocal_().mul_(-self.dt_sub_ms).exp_()
            else:
                self._cg_q_kcnq_s.fill_(self.q_kcnq_sub)
            q_shk_m_s = self.q_shk_m_sub
            q_shk_h_s = self.q_shk_h_sub
            q_cal_ax_s = self.q_cal_ax_sub
            q_bk_nano_s = self.q_bk_nano_sub

        # Charge-matched 1 ms -> n_sub substep injection scales
        sc_ach_f = 1.0 if n_sub == 1 else (1.0 - q_ach_f_s) / max(1e-9, 1.0 - eng.q_ach_fast)
        sc_ach_s = 1.0 if n_sub == 1 else (1.0 - q_ach_s_s) / max(1e-9, 1.0 - eng.q_ach_slow)
        sc_gaba = (
            torch.ones_like(q_gaba_s)
            if n_sub == 1
            else (1.0 - q_gaba_s) / torch.clamp(1.0 - eng.q_gaba_vec, min=1e-9)
        )
        sc_glucl = 1.0 if n_sub == 1 else (1.0 - q_glucl_s) / max(1e-9, 1.0 - eng.q_glucl)
        sc_ort = 1.0 if n_sub == 1 else (1.0 - q_ort_s) / max(1e-9, 1.0 - eng.q_ort)

        # 1. Synaptic propagation (consuming tree rollback/staged SpMV with ZERO double-advance!)
        q_cal_cdi_1ms = float(eng.q_cal_cdi)
        if tree_active:
            assert tree is not None
            self._ensure_tree_cg_buffers(tree)
            assert self._cg_gk_dend_mod_b is not None
            assert self._cg_inv_c_b_sub is not None
            assert self._cg_q_cal_cdi_b_1ms is not None
            assert self._cg_acc_i_ca_b is not None
            assert self._cg_acc_i_nmda_b is not None
            assert self._cg_step_vb_peak is not None
            (
                d_ach_f_b_1ms,
                d_ach_s_b_1ms,
                d_gaba_b_1ms,
                d_glucl_b_1ms,
                d_ort_b_1ms,
                d_nmda_b_1ms,
                ext_i_b_staged,
            ) = tree._consume_for_substeps(eng)

            tp_d = tree.params
            q_nmda_1ms = math.exp(-(eng.dt_ms * q10) / float(tp_d["tau_nmda_ms"]))
            q_nmda_s = math.exp(-dt_sub_kin / float(tp_d["tau_nmda_ms"]))
            sc_nmda = 1.0 if n_sub == 1 else (1.0 - q_nmda_s) / max(1e-9, 1.0 - q_nmda_1ms)
            q_bk_b_s = math.exp(-dt_sub_kin / float(tp_d["tau_bk_branch_ms"]))
            self._cg_q_cal_cdi_b_1ms.copy_(torch.exp(-(eng.dt_ms * q10) / tree._tau_cal_cdi_vec))
            self._cg_inv_c_b_sub.copy_(dt_sub / tree.c_branch)
            q_cal_cdi_b_1ms = self._cg_q_cal_cdi_b_1ms
            inv_c_b_sub = self._cg_inv_c_b_sub

            # Scale static staged buffers IN-PLACE (zero extra VRAM + static CUDA Graph addresses!)
            d_ach_f_b_1ms.mul_(sc_ach_f)
            d_ach_s_b_1ms.mul_(sc_ach_s)
            d_gaba_b_1ms.mul_(sc_gaba)
            d_glucl_b_1ms.mul_(sc_glucl)
            if tree._has_ort_branch:
                d_ort_b_1ms.mul_(sc_ort)
            d_nmda_b_1ms.mul_(sc_nmda)
            d_ach_f_b_sub = d_ach_f_b_1ms
            d_ach_s_b_sub = d_ach_s_b_1ms
            d_gaba_b_sub = d_gaba_b_1ms
            d_glucl_b_sub = d_glucl_b_1ms
            d_ort_b_sub = d_ort_b_1ms if tree._has_ort_branch else tree._zeros_nb
            d_nmda_b_sub = d_nmda_b_1ms

            if eng._has_ext_input:
                self._tri_ach_f_sub.copy_(eng._ext_ge).mul_(eng.gamma_ach_fast * sc_ach_f)
                self._tri_gaba_sub.copy_(eng._ext_gi).mul_(sc_gaba)
                self._tri_glucl_sub.copy_(eng._ext_g_glucl).mul_(sc_glucl)
            else:
                self._tri_ach_f_sub.zero_()
                self._tri_gaba_sub.zero_()
                self._tri_glucl_sub.zero_()
            self._tri_ach_s_sub.zero_()
            self._tri_ort_sub.zero_()
            self._tri_nmda_sub.zero_()
            has_nmda_d = False
            q_nmda_s_d = 1.0

            tri_ach_meta, tri_gaba_meta, tri_glucl_meta = eng._tree_d_ach, eng._tree_d_gaba, eng._tree_d_glucl
            inv_cd_sub = self.inv_cd_trunk_sub
            g_ld_eff = eng.g_ld_trunk
            g_ld_el_eff = eng.g_ld_el_trunk
            has_ort = bool(tree._has_ort_branch)
            is_2p6d = bool(tree.is_2p6d)
            enable_nmda = bool(tree.enable_nmda and eng.enable_nmda)
            mg_coeff = float(tree.nmda_mg_coeff)
            mg_slope = float(tree.nmda_mg_zdelta) / max(15.0, float(eng.nernst_rtf))
            nmda_ca_frac = float(tree.nmda_ca_frac)
            cal_vh_b = float(tp_d["cal_v_half_mv"])
            cal_ik_b = 1.0 / float(tp_d["cal_k_mv"])
            v_min_b = float(tree.v_min_mv)
            v_max_b = float(tree.v_max_mv)
            t45_idx_t = getattr(tree, "_t45_idx", self._dummy_b_long)
            has_serial_t45 = (not is_2p6d) and (t45_idx_t.numel() > 0)
        else:
            tri = torch.sparse.mm(eng.w_tri_gpu, eng.sp_stack)
            tri_ach_raw, tri_gaba_raw, tri_glucl_raw = tri[:n], tri[n : 2 * n], tri[2 * n :]

            has_ort = bool(eng._has_ort_csr)
            if has_ort:
                tri_ort_raw = torch.sparse.mm(eng.w_ort_gpu, eng.sp_stack)
                tri_gaba_pure = torch.clamp(tri_gaba_raw - tri_ort_raw, min=0.0)
            else:
                tri_ort_raw = eng._zero_col
                tri_gaba_pure = tri_gaba_raw
            tri_ach_meta, tri_gaba_meta, tri_glucl_meta = tri_ach_raw, tri_gaba_pure, tri_glucl_raw

            if pharm_on:
                tri_ach_ion = tri_ach_raw * eng.pharm_nachr_avail if eng.pharm_nachr_avail < 1.0 else tri_ach_raw
                if eng.pharm_rdl_avail < 1.0:
                    if has_ort:
                        tri_gaba_ion = tri_gaba_pure * eng.pharm_rdl_avail
                    else:
                        m_gaba = torch.where(
                            eng.tau_gaba_vec < 3.0,
                            torch.ones_like(eng.tau_gaba_vec),
                            torch.full_like(eng.tau_gaba_vec, eng.pharm_rdl_avail),
                        )
                        tri_gaba_ion = tri_gaba_pure * m_gaba
                else:
                    tri_gaba_ion = tri_gaba_pure
                tri_glucl_ion = tri_glucl_raw * eng.pharm_glucl_avail if eng.pharm_glucl_avail < 1.0 else tri_glucl_raw
            else:
                tri_ach_ion = tri_ach_raw
                tri_gaba_ion = tri_gaba_pure
                tri_glucl_ion = tri_glucl_raw

            self._tri_ach_f_sub.copy_((eng.f_ach_fast * eng.gamma_ach_fast) * tri_ach_ion)
            self._tri_ach_s_sub.copy_((eng.f_ach_slow * eng.gamma_ach_slow) * tri_ach_ion)
            self._tri_gaba_sub.copy_(tri_gaba_ion)
            self._tri_glucl_sub.copy_(tri_glucl_ion)
            if has_ort:
                self._tri_ort_sub.copy_(tri_ort_raw * eng.ort_charge_ratio)
            else:
                self._tri_ort_sub.zero_()

            if eng._has_ext_input:
                self._tri_ach_f_sub.add_(eng._ext_ge, alpha=eng.gamma_ach_fast)
                self._tri_gaba_sub.add_(eng._ext_gi)
                self._tri_glucl_sub.add_(eng._ext_g_glucl)
            self._tri_ach_f_sub.mul_(sc_ach_f)
            self._tri_ach_s_sub.mul_(sc_ach_s)
            self._tri_gaba_sub.mul_(sc_gaba)
            self._tri_glucl_sub.mul_(sc_glucl)
            if has_ort:
                self._tri_ort_sub.mul_(sc_ort)

            tau_nmda_d_ms = float(eng.params.get("tau_nmda_ms", 35.0))
            q_nmda_1ms_d = math.exp(-(eng.dt_ms * q10) / tau_nmda_d_ms)
            q_nmda_s_d = math.exp(-dt_sub_kin / tau_nmda_d_ms)
            sc_nmda_d = 1.0 if n_sub == 1 else (1.0 - q_nmda_s_d) / max(1e-9, 1.0 - q_nmda_1ms_d)
            has_nmda_d = bool(eng.enable_nmda and getattr(eng, "_has_nmda_csr", False))
            if has_nmda_d:
                self._tri_nmda_sub.copy_(torch.sparse.mm(eng.w_nmda_gpu, eng.sp_stack)).mul_(sc_nmda_d)
            else:
                self._tri_nmda_sub.zero_()

            inv_cd_sub = self.inv_cd_sub
            g_ld_eff = eng.g_ld
            g_ld_el_eff = eng.g_ld_el
            is_2p6d = False
            enable_nmda = False
            has_serial_t45 = False
            t45_idx_t = self._dummy_b_long
            q_nmda_s = 1.0
            q_bk_b_s = 1.0
            q_cal_cdi_b_1ms = self._dummy_b_1
            inv_c_b_sub = self._dummy_b_f
            d_ach_f_b_sub = self._dummy_b_f
            d_ach_s_b_sub = self._dummy_b_f
            d_gaba_b_sub = self._dummy_b_f
            d_glucl_b_sub = self._dummy_b_f
            d_ort_b_sub = self._dummy_b_f
            d_nmda_b_sub = self._dummy_b_f
            ext_i_b_staged = self._dummy_b_f
            mg_coeff = float(getattr(eng, "nmda_mg_coeff", 1.12))
            mg_slope = float(getattr(eng, "nmda_mg_zdelta", 1.58)) / max(15.0, float(eng.nernst_rtf))
            nmda_ca_frac = float(getattr(eng, "nmda_ca_frac", 0.11))
            cal_vh_b = -24.0
            cal_ik_b = 1.0 / 3.5
            v_min_b = -85.0
            v_max_b = 20.0

        # Optional spontaneous minis (O(N) Poisson)
        if eng.enable_spontaneous_minis:
            eng._inject_spontaneous_minis(tree_active=tree_active, pharm_on=pharm_on)

        # 2. OU miniature synaptic conductance background
        if eng.enable_ou_noise:
            eng._xi_e.normal_(generator=eng.gen)
            eng._xi_i.normal_(generator=eng.gen)
            eng.ge_bg.mul_(eng.q_bg).add_(eng.ou_drift_e).addcmul_(eng.ou_std_e, eng._xi_e).clamp_(min=0.0)
            eng.gi_bg.mul_(eng.q_bg).add_(eng.ou_drift_i).addcmul_(eng.ou_std_i, eng._xi_i).clamp_(min=0.0)
        ge_bg_eff = eng.ge_bg * eng.pharm_nachr_avail if (pharm_on and eng.pharm_nachr_avail < 1.0) else eng.ge_bg
        gi_bg_eff = eng.gi_bg * eng.pharm_rdl_avail if (pharm_on and eng.pharm_rdl_avail < 1.0) else eng.gi_bg

        # 3-4. Slow metabotropic receptors (from pre-pharm raw NT!), signed GPCRs, mAChR-B & axo-axonic gates
        eng._prepare_modulators_and_metabotropic(tri_ach_meta, tri_gaba_meta, tri_glucl_meta)

        # 5. Dynamic Nernst Cl- & K+ reversals + Pump sAHP + Guarded [K+]_o leak (ZERO double-counting with Glia!)
        cl_ext = float(getattr(eng, "cl_ext_mM", eng.params.get("cl_ext_mM", 117.0)))
        e_glucl_i = -eng.nernst_rtf * torch.log(cl_ext / torch.clamp(eng.cl_i, 1.5, 45.0))
        e_gaba_i = -eng.nernst_rtf * torch.log(cl_ext / torch.clamp(eng.cl_i + 0.95, 2.0, 46.0))
        eng.e_gaba_vec.copy_(e_gaba_i)
        eng.e_glucl_vec.copy_(e_glucl_i)
        k_ext_clamped = torch.clamp(eng.k_ext_neuron_mM, 2.5, 45.0)
        de_k_vec = eng.nernst_rtf * torch.log(k_ext_clamped * (1.0 / 4.5))
        e_k_vec = self.e_k + de_k_vec

        na3 = eng.na_i * eng.na_i * eng.na_i
        i_pump_out = eng.ipump_max * torch.clamp(na3 / (na3 + eng.na_k3) - eng.na_phi_rest, min=0.0)
        ca_ex = torch.clamp(eng.ca_i - eng.ca_i_rest, min=0.0)
        g_dsk_ca = 0.35 * eng.dg_dsk * ((ca_ex * ca_ex) / (0.30 + ca_ex * ca_ex))

        # 6. Ohmic & rectifying gap junctions are solved live inside the 40-substep 25 us loop!
        has_gap_d = eng.enable_gap_junctions and (eng._gap_d_row.numel() > 0)
        has_gap_s = eng.enable_gap_junctions and (eng._gap_s_row.numel() > 0)
        has_rect_d = eng.enable_gap_junctions and (eng.rect_d_u.numel() > 0)
        has_rect_s = eng.enable_gap_junctions and (eng.rect_s_u.numel() > 0)

        # Refresh Para isoform vectors (Pumilio s_para + TTX pharm_para_avail) & ephaptic g_c (Cdk5 homeostasis!)
        self._refresh_para_isoform_vectors(eng)
        has_eph = self.enable_ephaptic and self.n_fascicles > 0 and self._eph_neuron_idx.numel() > 0
        if has_eph:
            self._eph_g_c.copy_(eng.g_c.squeeze(1).index_select(0, self._eph_neuron_idx))
        else:
            self._v_ext_fasc.zero_()
            self._v_ext_col.zero_()
            self._i_eph_d_col.zero_()
            self._i_eph_s_col.zero_()

        g_tonic_ach_eff = (
            eng.g_tonic_ach * eng.pharm_nachr_avail
            if (pharm_on and eng.pharm_nachr_avail < 1.0)
            else eng.g_tonic_ach
        )
        ge_base = ge_bg_eff + eng.g_tonic + g_tonic_ach_eff + eng._ge_mod
        g_d_const = g_ld_eff + ge_base + gi_bg_eff + eng.g_c
        i_d_const = g_ld_el_eff + gi_bg_eff * e_gaba_i - 0.40 * i_pump_out
        g_s_const = eng.g_ls + eng.g_c
        i_s_const = eng.g_ls_el - 0.60 * i_pump_out
        # Guard [K+]_o leak depolarization: ONLY add if GliaMetabolismSleepEngine did NOT already inject i_k_ext_pA!
        if not eng._glia_injected_ek_leak:
            i_d_const = i_d_const + 0.55 * g_ld_eff * de_k_vec
            i_s_const = i_s_const + 0.60 * eng.g_ls * de_k_vec

        i_soma_rhs_const = eng.g_lsoma_el
        if eng._has_ext_input:
            i_d_const = i_d_const + eng._ext_i_d_pA
            i_s_const = i_s_const + eng._ext_i_s_pA
            i_soma_rhs_const = i_soma_rhs_const + eng._ext_i_soma_pA
        if eng._has_ext_opto:
            g_d_const = g_d_const + eng._ext_g_opto
            i_d_const = i_d_const + eng._ext_i_opto_rev

        inv_denom_soma = 1.0 / (1.0 + self.inv_csoma_sub * (eng.g_lsoma + eng.g_cbf))
        beta_soma = (self.inv_csoma_sub * eng.g_cbf) * inv_denom_soma
        g_d_const = g_d_const + eng.g_cbf * (1.0 - beta_soma)

        self._sp_1ms_bool.zero_()
        self._last_spike_offset_col.fill_(-1.0)

        g_c = eng.g_c
        a12 = -inv_cd_sub * g_c
        a21 = -self.inv_cs_sub * g_c
        a12_a21 = a12 * a21
        trunk_scale = eng._tree_trunk_frac if tree_active else 1.0

        # Copy per-step inputs into static buffers for zero-allocation execution & CUDAGraph stability
        self._cg_g_d_const.copy_(g_d_const)
        self._cg_i_d_const.copy_(i_d_const)
        self._cg_g_s_const.copy_(g_s_const)
        self._cg_i_s_const.copy_(i_s_const)
        self._cg_i_soma_rhs.copy_(i_soma_rhs_const)
        self._cg_inv_denom_soma.copy_(inv_denom_soma)
        self._cg_beta_soma.copy_(beta_soma)
        self._cg_a12.copy_(a12)
        self._cg_a21.copy_(a21)
        self._cg_a12_a21.copy_(a12_a21)
        self._cg_e_gaba_i.copy_(e_gaba_i)
        self._cg_e_glucl_i.copy_(e_glucl_i)
        self._cg_e_k_vec.copy_(e_k_vec)
        self._cg_g_dsk_ca.copy_(g_dsk_ca)
        self._cg_gi_bg_eff.copy_(gi_bg_eff)
        self._cg_q_gaba_s.copy_(q_gaba_s)

        if tree_active:
            assert tree is not None
            assert self._cg_gk_dend_mod_b is not None
            assert self._cg_vh_bk_b is not None
            assert self._cg_acc_i_ca_b is not None
            assert self._cg_acc_i_nmda_b is not None
            assert self._cg_step_vb_peak is not None
            # Precompute 1-ms-constant branch CDI, dSK & BK V1/2 OUTSIDE CUDAGraph pool (-40 MB GPU pool VRAM!)
            ca_b_pos = torch.clamp(tree.ca_branch, min=0.0)
            hcl_b_inf = tree.cal_cdi_k_vec / (tree.cal_cdi_k_vec + ca_b_pos)
            tree.h_cal_branch.sub_(hcl_b_inf).mul_(q_cal_cdi_b_1ms).add_(hcl_b_inf)
            ca_b_ex = torch.clamp(tree.ca_branch - eng.ca_i_rest, min=0.0)
            ca_b_ex15 = ca_b_ex * torch.sqrt(ca_b_ex)
            g_dsk_b_1ms = 0.55 * tree.dg_dsk_branch * (ca_b_ex15 / (tree.kd_dsk_15_vec + ca_b_ex15))
            self._cg_gk_dend_mod_b.copy_(
                (float(tree.params["branch_cap_total_frac"]) * eng._gk_dend_mod) * tree.branch_cap_frac
            ).add_(g_dsk_b_1ms)
            self._cg_vh_bk_b.copy_(35.0 - 65.0 * (ca_b_pos / (ca_b_pos + 3.0)))
            gk_dend_mod_b = self._cg_gk_dend_mod_b
            step_vb_peak_t = self._cg_step_vb_peak
            acc_i_ca_b = self._cg_acc_i_ca_b
            acc_i_nmda_b = self._cg_acc_i_nmda_b
            v_b_t = tree.v_branch_mV
            g_ach_f_b_t = tree.g_ach_fast_branch
            g_ach_s_b_t = tree.g_ach_slow_branch
            g_gaba_b_t = tree.g_gaba_branch
            g_glucl_b_t = tree.g_glucl_branch
            g_ort_b_t = tree.g_ort_branch
            g_nmda_b_t = tree.g_nmda_branch
            m_cal_b_t = tree.m_cal_branch
            h_cal_b_t = tree.h_cal_branch
            ca_b_t = tree.ca_branch
            m_shal_b_t = tree.m_shal_branch
            h_shal_b_t = tree.h_shal_branch
            m_bk_b_t = tree.m_bk_branch
            alpha_b_t = tree._alpha_b
            beta_b_t = tree._beta_b
            nmda_unblock_t = tree.nmda_unblock
            g_l_b_t = tree.g_l_branch
            g_l_el_b_t = tree.g_l_el_branch
            g_ax_b_t = tree.branch_g_ax_nS
            g_nmda_cap_t = tree._g_nmda_cap
            gbar_cal_b_t = tree.gbar_cal_branch
            gbar_shal_b_t = tree.gbar_shal_branch
            dg_dsk_b_t = tree.dg_dsk_branch
            dg_bk_b_t = tree.dg_bk_branch
            cal_cdi_k_b_t = self._cg_vh_bk_b
            kd_dsk_15_b_t = tree.kd_dsk_15_vec
        else:
            gk_dend_mod_b = self._dummy_b_f
            step_vb_peak_t = self._dummy_b_f
            acc_i_ca_b = self._dummy_b_f
            acc_i_nmda_b = self._dummy_b_f
            v_b_t = self._dummy_b_f
            g_ach_f_b_t = self._dummy_b_f
            g_ach_s_b_t = self._dummy_b_f
            g_gaba_b_t = self._dummy_b_f
            g_glucl_b_t = self._dummy_b_f
            g_ort_b_t = self._dummy_b_f
            g_nmda_b_t = self._dummy_b_f
            m_cal_b_t = self._dummy_b_f
            h_cal_b_t = self._dummy_b_f
            ca_b_t = self._dummy_b_f
            m_shal_b_t = self._dummy_b_f
            h_shal_b_t = self._dummy_b_f
            m_bk_b_t = self._dummy_b_f
            alpha_b_t = self._dummy_b_f
            beta_b_t = self._dummy_b_f
            nmda_unblock_t = self._dummy_b_f
            g_l_b_t = self._dummy_b_f
            g_l_el_b_t = self._dummy_b_f
            g_ax_b_t = self._dummy_b_f
            g_nmda_cap_t = self._dummy_b_f
            gbar_cal_b_t = self._dummy_b_f
            gbar_shal_b_t = self._dummy_b_f
            dg_dsk_b_t = self._dummy_b_f
            dg_bk_b_t = self._dummy_b_f
            cal_cdi_k_b_t = self._dummy_b_1
            kd_dsk_15_b_t = self._dummy_b_1

        use_cg = bool(self.use_cuda_graph and self.device.type == "cuda" and n_sub >= 4)
        # Keep has_ext_input / has_ext_opto True inside CUDA Graph (buffers are 0 when idle -> zero re-capture!)
        cg_ext_in = True if use_cg else bool(eng._has_ext_input)
        cg_ext_opto = True if use_cg else bool(eng._has_ext_opto)

        loop_args = (
            n_sub,
            dt_sub,
            dt_sub_kin,
            tree_active,
            is_2p6d,
            enable_nmda,
            has_ort,
            has_eph,
            has_gap_d,
            has_gap_s,
            has_rect_d,
            has_rect_s,
            has_nmda_d,
            cg_ext_opto,
            has_serial_t45,
            eng._v_d,
            eng._v_s,
            eng._v_soma,
            eng.g_ach_fast,
            eng.g_ach_slow,
            eng.g_ach_ext,
            eng.g_gaba,
            eng.g_gaba_ext,
            eng.g_glucl,
            eng.g_glucl_ext,
            eng.g_ort,
            eng.g_nmda,
            eng.nmda_unblock,
            eng.g_bk,
            eng.g_dsk,
            eng.g_kcnq,
            eng.m_a,
            eng.h_a,
            eng.m_shab,
            eng.m_nap,
            eng.m_cat,
            eng.h_cat,
            eng.m_cal,
            eng.h_cal,
            eng.r_ih,
            eng.m_shk,
            eng.h_shk,
            eng.ca_i,
            eng.na_i,
            self.m_na,
            self.h_na,
            self.r_nar,
            self.n_kv,
            self.h_kv,
            self.m_cal_ax,
            self.m_bk_hh,
            self._ap_above_dur_ms,
            self._ap_cur_peak_mV,
            self._ap_triggered,
            self._prev_vs_mV,
            self._last_ap_peak_col,
            self._last_ap_halfwidth_col,
            self._last_spike_offset_col,
            self._ap_ca_factor_col,
            self._sp_1ms_bool,
            self._step_vs_peak_col,
            self._step_vd_peak_col,
            step_vb_peak_t,
            self._cg_acc_i_ca_d,
            self._cg_acc_i_nat_s,
            self._cg_acc_i_nap_s,
            self._cg_acc_i_cat_na_d,
            self._cg_acc_i_cl_in,
            acc_i_ca_b,
            acc_i_nmda_b,
            self._tri_ach_f_sub,
            self._tri_ach_s_sub,
            self._tri_gaba_sub,
            self._tri_glucl_sub,
            self._tri_ort_sub,
            self._tri_nmda_sub,
            self._cg_g_d_const,
            self._cg_i_d_const,
            self._cg_g_s_const,
            self._cg_i_s_const,
            self._cg_i_soma_rhs,
            self._cg_inv_denom_soma,
            self._cg_beta_soma,
            eng.g_cbf,
            self.inv_csoma_sub,
            inv_cd_sub,
            self.inv_cs_sub,
            self._cg_a12,
            self._cg_a21,
            self._cg_a12_a21,
            self._cg_e_gaba_i,
            self._cg_e_glucl_i,
            self._cg_e_k_vec,
            self._cg_g_dsk_ca,
            eng._gk_dend_mod,
            eng._gk_extra,
            self._cg_gi_bg_eff,
            eng._ext_g_opto_cl,
            eng.is_spiking_bool,
            self.gbar_na,
            self.gbar_kv,
            self._v_shift,
            self._na_vh_m_vec,
            self._na_vh_h_vec,
            self._na_tau_scale,
            self._kv_tau_scale,
            self._para_f_nar,
            eng.gbar_a,
            eng.gbar_shab,
            eng.gbar_nap,
            eng.nap_v_half_vec,
            eng.gbar_cat,
            eng.gbar_cal,
            eng.gbar_ih,
            eng.gbar_shaker,
            eng.gbar_kna,
            eng.dg_bk,
            eng.dg_dsk,
            eng.dg_kcnq,
            eng.ca_frac_ach,
            eng._gap_d_row,
            eng._gap_d_col,
            eng._gap_d_val,
            eng.gap_d_sum_base,
            eng._gap_s_row,
            eng._gap_s_col,
            eng._gap_s_val,
            eng.gap_s_sum_base,
            eng.rect_d_u,
            eng.rect_d_v,
            eng.rect_d_gmin,
            eng.rect_d_gspan,
            eng.rect_s_u,
            eng.rect_s_v,
            eng.rect_s_gmin,
            eng.rect_s_gspan,
            self._igap_d_sub,
            self._ggap_d_sub,
            self._igap_s_rect_sub,
            self._ggap_s_rect_sub,
            self._eph_neuron_idx,
            self._eph_fasc_idx,
            self._eph_emit_w,
            self._eph_is_sens,
            self._eph_is_lam,
            self._eph_is_dend_cleft,
            self._eph_is_axon,
            self._fasc_r_eff,
            self._fasc_v_clip,
            self._fasc_q_ext,
            self._eph_g_ld,
            self._eph_g_c,
            self._v_ext_fasc,
            self._i_fasc_buf,
            self._v_ext_col,
            self._i_eph_d_col,
            self._i_eph_s_col,
            eng._ext_i_d_pA,
            eng._ext_i_s_pA,
            cg_ext_in,
            v_b_t,
            g_ach_f_b_t,
            g_ach_s_b_t,
            g_gaba_b_t,
            g_glucl_b_t,
            g_ort_b_t,
            g_nmda_b_t,
            m_cal_b_t,
            h_cal_b_t,
            ca_b_t,
            m_shal_b_t,
            h_shal_b_t,
            m_bk_b_t,
            alpha_b_t,
            beta_b_t,
            nmda_unblock_t,
            d_ach_f_b_sub,
            d_ach_s_b_sub,
            d_gaba_b_sub,
            d_glucl_b_sub,
            d_ort_b_sub,
            d_nmda_b_sub,
            ext_i_b_staged,
            g_l_b_t,
            g_l_el_b_t,
            g_ax_b_t,
            inv_c_b_sub,
            g_nmda_cap_t,
            gbar_cal_b_t,
            gbar_shal_b_t,
            dg_dsk_b_t,
            dg_bk_b_t,
            cal_cdi_k_b_t,
            q_cal_cdi_b_1ms,
            kd_dsk_15_b_t,
            gk_dend_mod_b,
            t45_idx_t,
            self._cg_q_gaba_s,
            q_ach_f_s,
            q_ach_s_s,
            q_glucl_s,
            q_ort_s,
            q_nmda_s,
            q_nmda_s_d,
            eng._g_nmda_cap,
            q_ma_s,
            q_ha_s,
            q_shab_s,
            q_nap_s,
            q_cat_m_s,
            q_cat_h_s,
            q_cal_s,
            q_cal_cdi_1ms,
            q_ih_s,
            q_bk_s,
            self._cg_q_dsk_s,
            self._cg_q_kcnq_s,
            q_shk_m_s,
            q_shk_h_s,
            q_cal_ax_s,
            q_bk_nano_s,
            q_bk_b_s,
            trunk_scale,
            self.e_na,
            eng.e_ca,
            eng.e_h,
            1.0 / float(p["na_k_m_mv"]),
            float(p["na_tau_m_min_ms"]),
            float(p["na_tau_m_span_ms"]),
            float(p["na_tau_m_v_mv"]),
            1.0 / float(p["na_tau_m_k_mv"]),
            1.0 / float(p["na_k_h_mv"]),
            float(p["na_tau_h_min_ms"]),
            float(p["na_tau_h_span_ms"]),
            float(p["na_tau_h_v_mv"]),
            1.0 / float(p["na_tau_h_k_mv"]),
            float(p["kv_v_half_n_mv"]),
            1.0 / float(p["kv_k_n_mv"]),
            float(p["kv_tau_n_min_ms"]),
            float(p["kv_tau_n_span_ms"]),
            float(p["kv_tau_n_v_mv"]),
            1.0 / float(p["kv_tau_n_k_mv"]),
            float(p["kv_h_floor"]),
            1.0 - float(p["kv_h_floor"]),
            float(p["kv_v_half_h_mv"]),
            1.0 / float(p["kv_k_h_mv"]),
            float(p["kv_tau_h_min_ms"]),
            float(p["kv_tau_h_span_ms"]),
            float(p["kv_tau_h_v_mv"]),
            1.0 / float(p["kv_tau_h_k_mv"]),
            eng.shal_v_half_m,
            eng.shal_inv_k_m,
            eng.shal_v_half_h,
            eng.shal_inv_k_h,
            eng.shab_v_half,
            eng.shab_inv_k,
            eng.nap_inv_k,
            eng.cat_v_half_m,
            eng.cat_inv_k_m,
            eng.cat_v_half_h,
            eng.cat_inv_k_h,
            eng.cal_v_half,
            eng.cal_inv_k,
            eng.cal_cdi_k,
            cal_vh_b,
            cal_ik_b,
            eng.ih_v_half_vec,
            eng.ih_inv_k,
            eng.shk_v_half_m,
            eng.shk_inv_k_m,
            eng.shk_v_half_h,
            eng.shk_inv_k_h,
            eng.shk_h_floor,
            eng.na_i_rest,
            eng.kna_nap_micro,
            eng.kna_k3,
            eng.ca_i_rest,
            eng.f_ca_ach_fast,
            mg_coeff,
            mg_slope,
            nmda_ca_frac,
            eng.rect_v_half,
            eng.rect_inv_k,
            self.ap_detect_v_mv,
            self.ap_halfwidth_v_mv,
            1.0 / max(1e-4, self.ap_hw_ref_ms),
            self.ap_ca_exp,
            self.ap_ca_min,
            self.ap_ca_max,
            v_min_b,
            v_max_b,
            float(eng.pharm_para_avail) * ((1.0 - 0.88 * float(getattr(eng, "chill_coma_paralysis", 0.0))) if float(getattr(eng, "chill_coma_paralysis", 0.0)) > 0.05 else 1.0),
            float(eng.pharm_cav12_avail),
            float(eng.pharm_cav3_avail),
        )

        # 7. Execute 40-substep (25 us) HH + 2-level 8-branch Schur + Ephaptic loop:
        #    - CUDA: Win32-safe `torch.cuda.CUDAGraph` replay (1 GPU launch instead of ~15,000 -> ~10x speedup!)
        #    - CPU / fallback: hoisted `@torch.jit.script` `_fused_subms_hh_tree_loop`
        ran_cg = False
        if use_cg:
            cg_key = (
                tree_active,
                is_2p6d,
                enable_nmda,
                has_ort,
                has_eph,
                has_gap_d,
                has_gap_s,
                has_rect_d,
                has_rect_s,
                has_nmda_d,
                has_serial_t45,
                n_sub,
                round(q10, 4),
                round(float(eng.pharm_para_avail) * ((1.0 - 0.88 * float(getattr(eng, "chill_coma_paralysis", 0.0))) if float(getattr(eng, "chill_coma_paralysis", 0.0)) > 0.05 else 1.0), 5),
                round(float(eng.pharm_cav12_avail), 5),
                round(float(eng.pharm_cav3_avail), 5),
                round(cal_vh_b, 3),
                round(cal_ik_b, 5),
                round(mg_slope, 5),
                id(eng._v_d),
                id(eng._g_nmda_cap),
                id(v_b_t),
                id(d_ach_f_b_sub),
            )
            if self._cg_graph is None or self._cg_key != cg_key:
                self._cg_graph = None
                self._cg_key = None
                # Save mutable state before 1-call side-stream warmup so step 0 is 100% bit-exact!
                mut_tensors: list[torch.Tensor] = [
                    eng._v_d, eng._v_s, eng._v_soma, eng.g_ach_fast, eng.g_ach_slow, eng.g_ach_ext,
                    eng.g_gaba, eng.g_gaba_ext, eng.g_glucl, eng.g_glucl_ext, eng.g_ort, eng.g_nmda, eng.nmda_unblock,
                    eng.g_bk, eng.g_dsk, eng.g_kcnq, eng.m_a, eng.h_a, eng.m_shab, eng.m_nap,
                    eng.m_cat, eng.h_cat, eng.m_cal, eng.h_cal, eng.r_ih, eng.m_shk, eng.h_shk,
                    self.m_na, self.h_na, self.r_nar, self.n_kv, self.h_kv, self.m_cal_ax, self.m_bk_hh,
                    self._ap_above_dur_ms, self._ap_cur_peak_mV, self._ap_triggered, self._prev_vs_mV,
                    self._last_ap_peak_col, self._last_ap_halfwidth_col, self._last_spike_offset_col,
                    self._ap_ca_factor_col, self._sp_1ms_bool, self._v_ext_fasc, self._v_ext_col,
                    self._i_eph_d_col, self._i_eph_s_col,
                ]
                if tree_active:
                    mut_tensors.extend(
                        [
                            v_b_t, g_ach_f_b_t, g_ach_s_b_t, g_gaba_b_t, g_glucl_b_t, g_ort_b_t,
                            g_nmda_b_t, m_cal_b_t, h_cal_b_t, m_shal_b_t, h_shal_b_t, m_bk_b_t,
                            alpha_b_t, beta_b_t, nmda_unblock_t,
                        ]
                    )
                saved_cpu = [t.detach().cpu().clone() for t in mut_tensors]
                try:
                    s_cg = torch.cuda.Stream(device=self.device)
                    s_cg.wait_stream(torch.cuda.current_stream(device=self.device))
                    with torch.cuda.stream(s_cg):
                        _subms_hh_tree_loop_impl(*loop_args)
                    torch.cuda.current_stream(device=self.device).wait_stream(s_cg)
                    for t, src in zip(mut_tensors, saved_cpu):
                        t.copy_(src.to(device=self.device))
                    s_cg.wait_stream(torch.cuda.current_stream(device=self.device))
                    torch.cuda.empty_cache()
                    g_new = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_new, stream=s_cg):
                        _subms_hh_tree_loop_impl(*loop_args)
                    self._cg_graph = g_new
                    self._cg_key = cg_key
                    del saved_cpu
                    torch.cuda.empty_cache()
                except RuntimeError:
                    for t, src in zip(mut_tensors, saved_cpu):
                        t.copy_(src.to(device=self.device))
                    del saved_cpu
                    self._cg_graph = None
                    self._cg_key = None
                    self.use_cuda_graph = False
            if self._cg_graph is not None:
                self._cg_graph.replay()
                ran_cg = True

        if not ran_cg:
            if self._force_eager_loop:
                _subms_hh_tree_loop_impl(*loop_args)
            else:
                _fused_subms_hh_tree_loop(*loop_args)

        acc_i_ca_d = self._cg_acc_i_ca_d
        acc_i_nat_s = self._cg_acc_i_nat_s
        acc_i_nap_s = self._cg_acc_i_nap_s
        acc_i_cat_na_d = self._cg_acc_i_cat_na_d
        acc_i_cl_in = self._cg_acc_i_cl_in

        # Finalize branch microdomain [Ca2+]_b, telemetry & engine conductance sums
        if tree_active:
            assert tree is not None
            q_ca_b_1ms = torch.exp(-(eng.dt_ms * q10) / tree._tau_ca_branch_vec)
            tree.ca_branch.copy_(
                torch.clamp(
                    (tree.ca_branch - eng.ca_i_rest) * q_ca_b_1ms + eng.ca_i_rest + tree.gamma_ca_branch * acc_i_ca_b,
                    0.02,
                    25.0,
                )
            )
            tree.g_ach_branch.copy_(tree.g_ach_fast_branch + tree.g_ach_slow_branch)
            tree.i_nmda_tot_pA.copy_(acc_i_nmda_b.sum(dim=1, keepdim=True))
            tree.i_trunk_pA.copy_(torch.sum(tree._trunk_g_ax * (tree.v_branch_mV - eng._v_d), dim=1, keepdim=True))
            tree._sim_time_ms += tree.dt_ms

            eng._tree_i_nmda_pA.copy_(tree.i_nmda_tot_pA)
            eng._tree_ca_branch_mean.copy_(torch.sum(tree.branch_cap_frac * tree.ca_branch, dim=1, keepdim=True))
            eng.g_ach_fast.copy_(tree.g_ach_fast_branch.sum(dim=1, keepdim=True) + eng.g_ach_ext)
            eng.g_ach_slow.copy_(tree.g_ach_slow_branch.sum(dim=1, keepdim=True))
            eng.g_ach.copy_(eng.g_ach_fast + eng.g_ach_slow)
            eng.g_gaba.copy_(tree.g_gaba_branch.sum(dim=1, keepdim=True) + eng.g_gaba_ext)
            eng.g_glucl.copy_(tree.g_glucl_branch.sum(dim=1, keepdim=True) + eng.g_glucl_ext)
            if tree._has_ort_branch:
                eng.g_ort.copy_(tree.g_ort_branch.sum(dim=1, keepdim=True))
            eng._tree_active_this_step = False
        else:
            eng.g_ach.copy_(eng.g_ach_fast + eng.g_ach_slow)

        eng.ref.sub_(1.0).clamp_(min=0.0)

        sp = self._sp_1ms_bool & eng.is_spiking_bool
        self._sp_1ms_f.copy_(sp.to(dtype=torch.float32))
        eng._last_spikes_col.copy_(self._sp_1ms_f)

        # Update intracellular [Ca2+]_i, [Na+]_i, [Cl-]_i using EXACT 40-substep time-integrated fluxes!
        if tree_active:
            ca_diff = 0.15 * (eng._tree_ca_branch_mean - eng.ca_i)
            eng.ca_i.copy_(
                torch.clamp(
                    (eng.ca_i - eng.ca_i_rest) * eng.q_ca_i
                    + eng.ca_i_rest
                    + ca_diff
                    + 0.025 * acc_i_ca_d
                    + (0.35 * float(eng.pharm_cav12_avail)) * self._sp_1ms_f,
                    0.02,
                    25.0,
                )
            )
            i_nmda_for_na = eng._tree_i_nmda_pA
        else:
            eng.ca_i.copy_(
                torch.clamp(
                    (eng.ca_i - eng.ca_i_rest) * eng.q_ca_i
                    + eng.ca_i_rest
                    + 0.025 * acc_i_ca_d
                    + (0.35 * float(eng.pharm_cav12_avail)) * self._sp_1ms_f,
                    0.02,
                    25.0,
                )
            )
            i_nmda_for_na = eng._zero_col

        # AP-width-coupled [Na+]_i load from true 40-substep I_NaT charge + I_NaP + synaptic Na+
        nat_norm = torch.clamp(acc_i_nat_s / (150.0 * self._c_siz_eff), 0.0, 2.5)
        na_ap_load = eng.na_spike_load * (0.50 * self._sp_1ms_f + 0.50 * nat_norm)
        eng.na_i.copy_(
            torch.clamp(
                (eng.na_i - eng.na_i_rest) * eng.q_na_pump
                + eng.na_i_rest
                + na_ap_load
                + eng.na_influx_gain * (acc_i_nap_s + acc_i_cat_na_d + 0.55 * i_nmda_for_na),
                8.0,
                45.0,
            )
        )
        cl_eq = eng.cl_i_rest * torch.clamp(eng.k_ext_neuron_mM * (1.0 / 4.5), 0.75, 3.20)
        eng.cl_i.copy_(
            torch.clamp((eng.cl_i - cl_eq) * eng.q_kcc + cl_eq + 0.0008 * acc_i_cl_in / torch.clamp(eng.g_ld, min=0.1), 2.5, 32.0)
        )

        # 8. Presynaptic STP + Graded Ribbon RRP + Optional Quantal Noise + Ca-alpha1T Burst + Axo-Axonic Gate
        r_grade_raw = torch.where(
            eng.is_graded_bool,
            eng.grade_gain
            * (torch.sigmoid((eng._v_d - eng.grade_v_half) * eng.grade_inv_k) - eng.grade_r_rest).clamp_min(0.0),
            torch.zeros_like(eng._v_d),
        )
        if eng.enable_stp:
            eng.x_stp.sub_(1.0).mul_(eng.q_rec_stp).add_(1.0)
            eng.u_stp.sub_(eng.u_stp_0).mul_(eng.q_fac_stp).add_(eng.u_stp_0)
            xf_v = eng._stp_x_floor_vec if hasattr(eng, "_stp_x_floor_vec") else eng.stp_x_floor
            x_eff = xf_v + (1.0 - xf_v) * eng.x_stp
            p_rel_pre = eng.u_stp * x_eff
            sp_eff = self._sp_1ms_f * self._ap_ca_factor_col * (p_rel_pre * eng.inv_u_stp_0)
            u_plus = torch.where(
                eng.has_fac_stp,
                eng.u_stp + eng.u_stp_0 * (1.0 - eng.u_stp),
                eng.u_stp_0,
            )
            r_grade = r_grade_raw * (0.35 + 0.65 * eng.x_stp)
            x_graded = torch.clamp(eng.x_stp * (1.0 - eng.graded_rrp_beta * r_grade_raw), min=0.25, max=1.0)
            x_post_sp = eng.x_stp * (1.0 - eng.u_stp)
            eng.u_stp.copy_(torch.where(sp, u_plus, eng.u_stp))
            eng.x_stp.copy_(torch.where(sp, x_post_sp, torch.where(eng.is_graded_bool, x_graded, eng.x_stp)))
        else:
            p_rel_pre = eng.u_stp_0
            sp_eff = self._sp_1ms_f * self._ap_ca_factor_col
            r_grade = r_grade_raw

        g_cat_end = (float(eng.pharm_cav3_avail) * eng.gbar_cat) * (eng.m_cat * eng.m_cat) * eng.h_cat
        i_cat_pA = g_cat_end * torch.clamp(eng.e_ca - eng._v_d, min=0.0)
        cr_v = eng._cat_rel_gain_vec if hasattr(eng, "_cat_rel_gain_vec") else eng.cat_rel_gain
        r_cat_burst = cr_v * torch.clamp((i_cat_pA - 6.0) * 0.035, min=0.0, max=1.5)

        cc_rel = float(getattr(eng, "chill_coma_paralysis", 0.0))
        eff_ca_rel = float(eng.pharm_ca_rel_avail) * ((1.0 - 0.70 * cc_rel) if cc_rel > 0.05 else 1.0)
        if eng.enable_quantal_noise:
            a_eff, r_grade_q = eng._apply_quantal_release_noise(
                self._sp_1ms_f, p_rel_pre, r_grade, r_cat_burst, ap_ca_factor=self._ap_ca_factor_col
            )
            eng._graded_release_col.copy_((r_grade_q + r_cat_burst) * eng._axo_presyn_gate * eff_ca_rel)
        else:
            eng._graded_release_col.copy_((r_grade + r_cat_burst) * eng._axo_presyn_gate * eff_ca_rel)
            a_eff = (sp_eff + r_grade + r_cat_burst) * eng._axo_presyn_gate * eff_ca_rel

        # Fast 2-copy D-ms delay stack shift
        if d_bins > 1:
            eng._sp_stack_tmp.copy_(eng.sp_stack[:-n])
            eng.sp_stack[n:].copy_(eng._sp_stack_tmp)
        eng.sp_stack[:n].copy_(a_eff)

        if eng.enable_machrb and eng.n_kc > 0:
            eng._sp_kc_col.copy_(self._sp_1ms_f.index_select(0, eng.kc_i))
            if getattr(eng, "_has_ext_presyn_block", False):
                eng._sp_kc_col.mul_(eng._ext_presyn_avail.index_select(0, eng.kc_i))
            eng.gk_machrb.mul_(eng.q_machrb).add_(torch.sparse.mm(eng.w_machrb_gpu, eng._sp_kc_col))

        eng._update_dn_an_defensive_monitors()
        eng._update_wireless_gpcr_pools()

        if eng._epg_idx_t.numel() > 0:
            eng._epg_trace.mul_(eng.q_epg_rate).add_(eng.last_spikes.index_select(0, eng._epg_idx_t))
        eng.sp_cnt.add_(sp.to(dtype=torch.int32))
        if eng.enable_siz_homeostasis:
            eng._homeo_sp_acc.add_(self._sp_1ms_f)
            eng._homeo_step_mod += 1
            if eng._homeo_step_mod >= 50:
                eng._homeo_step_mod = 0
                eng.step_siz_homeostasis(0.050 * eng.dt_ms)

        if eng._has_ext_input:
            eng._ext_ge.zero_()
            eng._ext_gi.zero_()
            eng._ext_g_glucl.zero_()
            eng._ext_i_d_pA.zero_()
            eng._ext_i_s_pA.zero_()
            eng._ext_i_soma_pA.zero_()
            eng._has_ext_input = False
        if eng._has_ext_opto:
            eng._ext_g_opto.zero_()
            eng._ext_i_opto_rev.zero_()
            eng._ext_g_opto_cl.zero_()
            eng._has_ext_opto = False
        if getattr(eng, "_has_ext_presyn_block", False):
            eng._ext_presyn_avail.fill_(1.0)
            eng._has_ext_presyn_block = False
        if eng._has_gk_ext:
            eng._gk_extra_ext.zero_()
            eng._has_gk_ext = False
        eng._glia_injected_ek_leak = False

        eng.sim_time_ms += eng.dt_ms
        self._sim_time_ms += eng.dt_ms

        if mb_plasticity is not None:
            mb_plasticity.step_1ms(eng)

        return eng.last_spikes

    def fascicle_summary(self) -> dict[str, Any]:
        """Return structured summary of all O(N) biological ephaptic compartments."""
        if self.n_fascicles > 0:
            v_min = float(self._v_ext_fasc.min().item())
            v_max = float(self._v_ext_fasc.max().item())
            v_abs_max = float(self._v_ext_fasc.abs().max().item())
        else:
            v_min = 0.0
            v_max = 0.0
            v_abs_max = 0.0

        return {
            "enabled": bool(self.enable_ephaptic),
            "substeps": int(self.substeps),
            "dt_sub_ms": float(self.dt_sub_ms),
            "total_fascicles": int(self.n_fascicles),
            "total_coupled_neurons": int(self._eph_neuron_idx.numel()),
            "structures": {
                "olfactory_sensilla": {
                    "n_fascicles": len(self._sensillum_names),
                    "n_neurons": int(self._n_sensillum_neurons),
                    "names": list(self._sensillum_names),
                },
                "lamina_cartridges": {
                    "n_fascicles": int(self._n_lamina_cartridges),
                    "n_neurons": int(self._n_lamina_neurons),
                },
                "axon_bundles": {
                    "n_fascicles": len(self._axon_bundle_names),
                    "n_neurons": int(self._n_axon_neurons),
                    "names": list(self._axon_bundle_names),
                },
            },
            "v_ext_min_mV": v_min,
            "v_ext_max_mV": v_max,
            "v_ext_abs_max_mV": v_abs_max,
        }

    def state_dict(self) -> dict[str, Any]:
        """Serialize complete HH gating, `r_nar`, AP telemetry, ephaptic, and engine state (0.0 drift)."""
        tensor_keys = (
            "m_na",
            "h_na",
            "r_nar",
            "n_kv",
            "h_kv",
            "m_cal_ax",
            "m_bk_hh",
            "_ap_above_dur_ms",
            "_ap_cur_peak_mV",
            "_ap_triggered",
            "_prev_vs_mV",
            "_last_ap_peak_col",
            "_last_ap_halfwidth_col",
            "_last_spike_offset_col",
            "_ap_ca_factor_col",
            "_v_ext_col",
            "_v_ext_fasc",
        )
        tensors = {k: getattr(self, k).detach().cpu().clone() for k in tensor_keys}
        tensors["_sim_time_ms_t"] = torch.tensor([float(self._sim_time_ms)], dtype=torch.float64)
        return {
            "num_neurons": int(self.num_neurons),
            "substeps": int(self.substeps),
            "dt_sub_ms": float(self.dt_sub_ms),
            "enable_ephaptic": bool(self.enable_ephaptic),
            "n_fascicles": int(self.n_fascicles),
            "sim_time_ms": float(self._sim_time_ms),
            "tensors": tensors,
            "engine_state": self.engine.state_dict(),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete HH gating, `r_nar`, AP telemetry, ephaptic, and engine state with 0.0 drift."""
        if int(state["num_neurons"]) != self.num_neurons:
            raise ValueError(
                f"State neuron count mismatch: state has {state['num_neurons']}, solver has {self.num_neurons}"
            )
        if int(state["n_fascicles"]) != self.n_fascicles:
            raise ValueError(
                f"State fascicle count mismatch: state has {state['n_fascicles']}, solver has {self.n_fascicles}"
            )
        tensors = state["tensors"]
        for k, val in tensors.items():
            if k == "_sim_time_ms_t":
                continue
            if hasattr(self, k):
                getattr(self, k).copy_(val.to(device=self.device))
        if "r_nar" not in tensors:
            self.r_nar.zero_()
        if "_sim_time_ms_t" in tensors:
            self._sim_time_ms = float(tensors["_sim_time_ms_t"].reshape(-1)[0].item())
        else:
            self._sim_time_ms = float(state.get("sim_time_ms", 0.0))
        self.enable_ephaptic = bool(state["enable_ephaptic"])
        if "engine_state" in state and self.engine is not None:
            self.engine.load_state_dict(state["engine_state"])
        if self.engine is not None:
            self._refresh_para_isoform_vectors(self.engine)
            if self._eph_neuron_idx.numel() > 0:
                self._eph_g_c.copy_(self.engine.g_c.squeeze(1).index_select(0, self._eph_neuron_idx))
