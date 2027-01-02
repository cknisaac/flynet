"""Unified 1.0 ms CPU & CUDA MaleCNS v2.0 Whole-CNS Unipolar Biophysical Engine.

Supports all three FlyNet presets (`"full_malecns"`, `"fast_75k"`, `"lite_6k"`)
compiled from the real Janelia MaleCNS v1.0 connectome (`164,587` traced neurons):
  - Single-SpMV `(3N, D*N)` 3-channel (`nAChR/iGluR/Grd`, `Rdl GABA_A / Ort / HisCl1`,
    `GluCla`) x `8 ms` 3D distance-delay chemical synaptic propagation (automatically
    elided when `MultiBranchDendriticTree` is active via exact Schur-complement coupling).
  - Unipolar 3-Compartment T-Junction `(Passive Soma _v_soma <--g_cbf-- Primary Dendrite _v_d
    <--g_c--> Spiking Distal SIZ _v_s)` (Gouwens & Wilson *J. Neurosci.* 2009) with passive
    somatic attenuation and `+4..10 mV` backpropagating somatic spikelets.
  - FlyCellAtlas / TAPIN-seq active subthreshold & spike-shaping ion channels:
      * Somatodendritic `Shal` (`Kv4`) transient I_A & `Shab` (`Kv2`) delayed rectifier
      * Distal SIZ `Para` exon-L persistent sodium `I_NaP` (DAN & SETi pacemaking)
      * Low-threshold `Ca-alpha1T` (`Cav3` T-type) rebound & `PFNa` 180-deg vector-inversion
        `Ca2+` bursts (Ishida et al. *Cell* 2025)
      * High-voltage `Dmca1D/Cac` (`Cav1/2`) plateaus & `[Ca2+]_i`-gated `dSK` / `BK` / `KCNQ`
      * Hyperpolarization-activated `DmIh` (`HCN`) inward sag
      * Electrogenic `Atpalpha` `Na+/K+-ATPase` multi-second spike-counter sAHP (Pulver & Griffith 2010)
      * Dynamic intracellular `[Cl-]_i` & `[K+]_o`-coupled `kazachoc` (`KCC`) Nernst `E_GABA,i` / `E_GluCl,i`
  - Slow metabotropic `GABA_B-R1/R2` (Hill n=2 GIRK + presynaptic release gate), `DmGluRA`,
    signed `mAChR-A` (`Gq` excitation on AL iLNs; inhibitory adaptation on KCs), and axonal
    `KC <-> KC` `mAChR-B` lateral inhibition.
  - Presynaptic axo-axonic bouton shunting & `GABA_B` release gating on primary sensory
    terminals (`Dallmann et al. 2024`; `Olsen & Wilson 2008`) and continuous graded RRP
    adaptation on ribbon synapses (`Nikolaev et al. 2009`).
  - Pan-CNS `ShakB/Innexin` ohmic & rectifying electrical gap-junction Laplacian.
  - Signed `OA / 5-HT / DA / Tyramine` GPCR neuromodulation (including `ExR2 -> dFB`
    `Dop1R2 -> Sandman` K2P sleep silencing; Pimentel et al. *Nature* 2016).
"""
from __future__ import annotations

import math
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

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

from flynet.core.flycellatlas_biophysics import ENGINE_BIOPHYSICS_DEFAULTS, compute_dnr1_dnr2_mask
from flynet.core.individuality import (
    IndividualityConfig,
    IndividualityReport,
    apply_developmental_variability_tables,
)
from flynet.data.loader import (
    LEG_NAMES_6,
    MN_POOL_NAMES,
    SENSORY_CHANNELS_10,
    load_preset_tables,
)
from flynet.types import FlyConfig, PresetName

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta state.*")


@torch.jit.script
def _fused_unipolar_3comp_step(
    v_d: torch.Tensor,
    v_s: torch.Tensor,
    v_soma: torch.Tensor,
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
    g_nar: torch.Tensor,
    ca_i: torch.Tensor,
    na_i: torch.Tensor,
    cl_i: torch.Tensor,
    e_gaba_vec: torch.Tensor,
    e_glucl_vec: torch.Tensor,
    g_bk: torch.Tensor,
    g_dsk: torch.Tensor,
    g_kcnq: torch.Tensor,
    ref: torch.Tensor,
    x_stp: torch.Tensor,
    u_stp: torch.Tensor,
    last_spikes_col: torch.Tensor,
    graded_release_col: torch.Tensor,
    g_ach_d: torch.Tensor,
    g_ach_fast_d: torch.Tensor,
    g_ach_slow_d: torch.Tensor,
    ge_bg: torch.Tensor,
    g_tonic: torch.Tensor,
    ge_mod: torch.Tensor,
    g_gaba_d: torch.Tensor,
    gi_bg: torch.Tensor,
    g_glucl_d: torch.Tensor,
    g_ort_d: torch.Tensor,
    g_nmda_d: torch.Tensor,
    nmda_unblock_d: torch.Tensor,
    g_ach_tot: torch.Tensor,
    g_gaba_tot: torch.Tensor,
    g_glucl_tot: torch.Tensor,
    g_ort_tot: torch.Tensor,
    g_tree_eff: torch.Tensor,
    i_tree_rev: torch.Tensor,
    tree_i_nmda_pA: torch.Tensor,
    tree_ca_branch_mean: torch.Tensor,
    g_ld_eff: torch.Tensor,
    g_ld_el_eff: torch.Tensor,
    g_ld_full: torch.Tensor,
    ggap_d_tot: torch.Tensor,
    igap_d: torch.Tensor,
    g_ls: torch.Tensor,
    g_ls_el: torch.Tensor,
    ggap_s_tot: torch.Tensor,
    igap_s: torch.Tensor,
    g_lsoma: torch.Tensor,
    g_lsoma_el: torch.Tensor,
    g_cbf: torch.Tensor,
    inv_csoma: torch.Tensor,
    soma_spikelet: torch.Tensor,
    gk_dend_mod: torch.Tensor,
    gk_siz_mod: torch.Tensor,
    axo_presyn_gate: torch.Tensor,
    g_c: torch.Tensor,
    inv_cd_eff: torch.Tensor,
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
    gbar_shab: torch.Tensor,
    gbar_nap: torch.Tensor,
    nap_v_half_vec: torch.Tensor,
    dg_nar_1ms: torch.Tensor,
    gbar_cat: torch.Tensor,
    gbar_cal: torch.Tensor,
    gbar_ih: torch.Tensor,
    gbar_shaker: torch.Tensor,
    gbar_kna: torch.Tensor,
    ipump_max: torch.Tensor,
    k_ext_mM: torch.Tensor,
    ca_frac_ach: torch.Tensor,
    u_stp_0: torch.Tensor,
    inv_u_stp_0: torch.Tensor,
    has_fac_stp: torch.Tensor,
    grade_gain: torch.Tensor,
    grade_v_half: torch.Tensor,
    grade_inv_k: torch.Tensor,
    grade_r_rest: torch.Tensor,
    ext_i_d_pA: torch.Tensor,
    ext_i_s_pA: torch.Tensor,
    ext_i_soma_pA: torch.Tensor,
    ext_g_opto: torch.Tensor,
    ext_i_opto_rev: torch.Tensor,
    ext_g_opto_cl: torch.Tensor,
    has_ext_input: bool,
    has_ext_opto: bool,
    tree_active: bool,
    enable_stp: bool,
    q_bk: float,
    q_dsk: torch.Tensor,
    q_kcnq: torch.Tensor,
    shal_v_half_m: float,
    shal_inv_k_m: float,
    shal_v_half_h: float,
    shal_inv_k_h: float,
    q_ma: float,
    q_ha: float,
    shab_v_half: float,
    shab_inv_k: float,
    q_shab: float,
    nap_inv_k: float,
    q_nap: float,
    q_nar: float,
    cat_v_half_m: float,
    cat_inv_k_m: float,
    q_cat_m: float,
    cat_v_half_h: float,
    cat_inv_k_h: float,
    q_cat_h: float,
    cat_rel_gain: torch.Tensor,
    cal_v_half: float,
    cal_inv_k: float,
    q_cal: float,
    q_cal_cdi: float,
    cal_cdi_k: float,
    q_ca_i: float,
    ca_rest: float,
    f_ca_ach_fast: float,
    ih_v_half_vec: torch.Tensor,
    ih_inv_k: float,
    q_ih: float,
    shk_v_half_m: float,
    shk_inv_k_m: float,
    shk_v_half_h: float,
    shk_inv_k_h: float,
    shk_h_floor: float,
    q_shk_m: float,
    q_shk_h: float,
    kna_k3: float,
    kna_nap_micro: float,
    na_influx_gain: float,
    nmda_ca_frac: float,
    tree_trunk_frac: float,
    na_rest: float,
    na_k3: float,
    na_phi_rest: float,
    na_spike_load: float,
    q_na_pump: float,
    cl_rest: float,
    cl_ext: float,
    q_kcc: float,
    nmda_mg_coeff: float,
    nmda_mg_slope: float,
    enable_nmda: bool,
    nernst_rtf: float,
    e_na: float,
    e_ca: float,
    e_h: float,
    e_k: float,
    graded_rrp_beta: float,
    stp_x_floor: torch.Tensor,
    pharm_para_avail: float,
    pharm_cav12_avail: float,
    pharm_cav3_avail: float,
    pharm_ca_rel_avail: float,
    q_rec_stp: torch.Tensor,
    q_fac_stp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """TorchScript-fused 1.0 ms Unipolar 3-Compartment + Active Channels + Pump/KCC + STP/Graded kernel."""
    # 1. Dynamic Nernst Cl- & K+ reversals (Hekmat-Scafe et al. 2006 kazachoc KCC; glial [K+]_o Nernst shift)
    e_glucl_i = -nernst_rtf * torch.log(cl_ext / torch.clamp(cl_i, 1.5, 45.0))
    e_gaba_i = -nernst_rtf * torch.log(cl_ext / torch.clamp(cl_i + 0.95, 2.0, 46.0))
    e_gaba_vec.copy_(e_gaba_i)
    e_glucl_vec.copy_(e_glucl_i)
    k_ext_clamped = torch.clamp(k_ext_mM, 2.5, 45.0)
    e_k_vec = e_k + nernst_rtf * torch.log(k_ext_clamped * (1.0 / 4.5))

    # 2. Rush-Larsen somatodendritic & SIZ voltage-gated channels
    g_bk_d = g_bk * q_bk
    g_dsk_d = g_dsk * q_dsk
    g_kcnq_d = g_kcnq * q_kcnq

    # Somatodendritic Shal (Kv4) transient I_A (Diao et al. 2010; Pulver & Griffith 2010)
    # When MultiBranchDendriticTree is active, 85% of Shal & Dmca1D live on the branches and 15% on the trunk!
    trunk_scale = tree_trunk_frac if tree_active else 1.0
    m_inf = torch.sigmoid((v_d - shal_v_half_m) * shal_inv_k_m)
    h_inf = torch.sigmoid(-(v_d - shal_v_half_h) * shal_inv_k_h)
    m_a_n = (m_a - m_inf) * q_ma + m_inf
    h_a_n = (h_a - h_inf) * q_ha + h_inf
    g_a = (trunk_scale * gbar_a) * (m_a_n * m_a_n * m_a_n) * h_a_n

    # Graded / high-bandwidth Shab (Kv2) delayed rectifier (Vahasoyrinki et al. 2006)
    ms_inf = torch.sigmoid((v_d - shab_v_half) * shab_inv_k)
    m_shab_n = (m_shab - ms_inf) * q_shab + ms_inf
    g_shab = gbar_shab * (m_shab_n * m_shab_n)

    # Distal SIZ persistent Na+ I_NaP (Para exon-L; Lin et al. 2012) + 1 ms resurgent tail I_NaR
    mn_inf = torch.sigmoid((v_s - nap_v_half_vec) * nap_inv_k)
    m_nap_n = (m_nap - mn_inf) * q_nap + mn_inf
    g_nap = (pharm_para_avail * gbar_nap) * m_nap_n
    g_nar_d = (q_nar * pharm_para_avail) * g_nar

    # Distal SIZ / Axonal Shaker (Kv1) fast N-type ball-and-chain transient A-current (Ryglewski & Duch 2009; Gasque 2005)
    mshk_inf = torch.sigmoid((v_s - shk_v_half_m) * shk_inv_k_m)
    hshk_inf = shk_h_floor + (1.0 - shk_h_floor) * torch.sigmoid(-(v_s - shk_v_half_h) * shk_inv_k_h)
    m_shk_n = (m_shk - mshk_inf) * q_shk_m + mshk_inf
    h_shk_n = (h_shk - hshk_inf) * q_shk_h + hshk_inf
    g_shaker = gbar_shaker * (m_shk_n * m_shk_n * m_shk_n) * h_shk_n

    # Low-threshold Ca-alpha1T (Cav3) rebound / PFNa vector-inversion current (Ishida et al. 2025 Cell)
    mct_inf = torch.sigmoid((v_d - cat_v_half_m) * cat_inv_k_m)
    hct_inf = torch.sigmoid(-(v_d - cat_v_half_h) * cat_inv_k_h)
    m_cat_n = (m_cat - mct_inf) * q_cat_m + mct_inf
    h_cat_n = (h_cat - hct_inf) * q_cat_h + hct_inf
    g_cat = (pharm_cav3_avail * gbar_cat) * (m_cat_n * m_cat_n) * h_cat_n

    # High-voltage Dmca1D / Cacophony L/N-type Ca2+ plateau current + trunk CDI (Kadas et al. 2017)
    mcl_inf = torch.sigmoid((v_d - cal_v_half) * cal_inv_k)
    m_cal_n = (m_cal - mcl_inf) * q_cal + mcl_inf
    hcl_inf = cal_cdi_k / (cal_cdi_k + torch.clamp(ca_i, min=0.0))
    h_cal_n = (h_cal - hcl_inf) * q_cal_cdi + hcl_inf
    g_cal = (trunk_scale * pharm_cav12_avail * gbar_cal) * (m_cal_n * m_cal_n) * h_cal_n

    # Hyperpolarization-activated DmIh (HCN) sag current (native V_1/2 = -85 mV + cAMP/Gs shift; Gonzalo-Gomez 2012)
    rh_inf = torch.sigmoid(-(v_d - ih_v_half_vec) * ih_inv_k)
    r_ih_n = (r_ih - rh_inf) * q_ih + rh_inf
    g_ih = gbar_ih * r_ih_n

    # Intracellular [Ca2+]_i-gated dSK + dSlo2/Slack Na+-activated K+ (I_KNa) + Atpalpha Na+/K+-ATPase sAHP
    ca_ex = torch.clamp(ca_i - ca_rest, min=0.0)
    ca_ex2 = ca_ex * ca_ex
    g_dsk_ca = 0.35 * dg_dsk * (ca_ex2 / (0.30 + ca_ex2))

    i_nap_pre = g_nap * torch.clamp(e_na - v_s, min=0.0)
    na_eff = torch.clamp((na_i - na_rest) + kna_nap_micro * i_nap_pre, min=0.0)
    na_eff3 = na_eff * na_eff * na_eff
    g_kna = gbar_kna * (na_eff3 / (kna_k3 + na_eff3))

    na3 = na_i * na_i * na_i
    phi_na = na3 / (na3 + na_k3)
    i_pump_out = ipump_max * torch.clamp(phi_na - na_phi_rest, min=0.0)

    # 3. Exact implicit Schur elimination of Passive Unipolar Soma (_v_soma <--g_cbf-- _v_d)
    i_soma_rhs = g_lsoma_el
    if has_ext_input:
        i_soma_rhs = i_soma_rhs + ext_i_soma_pA
    denom_soma = 1.0 + inv_csoma * (g_lsoma + g_cbf)
    inv_denom_soma = 1.0 / denom_soma
    alpha_soma = (v_soma + inv_csoma * i_soma_rhs) * inv_denom_soma
    beta_soma = (inv_csoma * g_cbf) * inv_denom_soma
    g_soma_eff = g_cbf * (1.0 - beta_soma)
    i_soma_rev = g_cbf * alpha_soma

    # 4. Coupled 2x2 Semi-Implicit Backward-Euler Solve for Primary Dendrite (_v_d) & Compact SIZ (_v_s)
    ge_d = g_ach_d + ge_bg + g_tonic + ge_mod
    gi_d = g_gaba_d + gi_bg
    g_cl_fast_d = g_glucl_d + g_ort_d
    gk_d_mod_eff = (trunk_scale * gk_dend_mod) if tree_active else gk_dend_mod
    gk_d = g_a + g_shab + 0.30 * g_kna + gk_d_mod_eff
    g_ca_tot = g_cat + g_cal

    g_d_sum = g_ld_eff + ge_d + gi_d + g_cl_fast_d + gk_d + g_ca_tot + g_ih + ggap_d_tot + g_soma_eff + g_c
    i_d_rev = (
        g_ld_el_eff
        + gi_d * e_gaba_i
        + g_cl_fast_d * e_glucl_i
        + gk_d * e_k_vec
        + g_ca_tot * e_ca
        + g_ih * e_h
        + igap_d
        + i_soma_rev
        - 0.40 * i_pump_out
    )
    if tree_active:
        g_nmda_eff_d = torch.zeros_like(v_d)
        g_d_sum = g_d_sum + g_tree_eff
        i_d_rev = i_d_rev + i_tree_rev
    elif enable_nmda:
        b_mg_d = torch.reciprocal(1.0 + nmda_mg_coeff * torch.exp(torch.clamp(-nmda_mg_slope * v_d, -20.0, 20.0)))
        nmda_unblock_d.copy_(b_mg_d)
        g_nmda_eff_d = g_nmda_d * b_mg_d
        g_d_sum = g_d_sum + g_nmda_eff_d
    else:
        g_nmda_eff_d = torch.zeros_like(v_d)
        nmda_unblock_d.zero_()
    if has_ext_opto:
        g_d_sum = g_d_sum + ext_g_opto
        i_d_rev = i_d_rev + ext_i_opto_rev

    g_na_s = g_nap + g_nar_d
    gk_s = g_shaker + 0.70 * g_kna + g_bk_d + g_dsk_d + g_dsk_ca + g_kcnq_d + gk_siz_mod
    g_s_sum = g_ls + gk_s + g_na_s + ggap_s_tot + g_c
    i_s_rev = g_ls_el + gk_s * e_k_vec + g_na_s * e_na + igap_s - 0.60 * i_pump_out

    if has_ext_input:
        i_d_rev = i_d_rev + ext_i_d_pA
        i_s_rev = i_s_rev + ext_i_s_pA

    a11 = 1.0 + inv_cd_eff * g_d_sum
    a12 = -inv_cd_eff * g_c
    a21 = -inv_cs * g_c
    a22 = 1.0 + inv_cs * g_s_sum
    rhs_d = v_d + inv_cd_eff * i_d_rev
    rhs_s = v_s + inv_cs * i_s_rev
    inv_det = 1.0 / (a11 * a22 - a12 * a21)

    vd_act = (a22 * rhs_d - a12 * rhs_s) * inv_det
    vs_act = (-a21 * rhs_d + a11 * rhs_s) * inv_det

    in_ref = ref > 0.0
    vd_ref = (rhs_d + inv_cd_eff * g_c * v_rst) / a11
    v_d_n = torch.clamp(torch.where(in_ref, vd_ref, vd_act), -85.0, 20.0)
    v_s_pre = torch.clamp(torch.where(in_ref, v_rst, vs_act), -85.0, 20.0)
    ref_d = torch.clamp(ref - 1.0, min=0.0)

    if pharm_para_avail < 0.9999:
        v_th_eff = v_th - 4.8 * math.log(max(pharm_para_avail, 1e-4))
    else:
        v_th_eff = v_th
    sp = (~in_ref) & is_spiking_bool & (v_s_pre >= v_th_eff)
    if pharm_para_avail < 0.15:
        sp = torch.zeros_like(sp)
    sp_f = sp.to(dtype=torch.float32)
    v_s_n = torch.where(sp, v_rst, v_s_pre)
    ref_n = torch.where(sp, t_ref, ref_d)

    # Finalize passive cell body potential + attenuated backpropagating spikelet (Gouwens & Wilson 2009)
    v_soma_n = torch.clamp(alpha_soma + beta_soma * v_d_n + sp_f * soma_spikelet, -85.0, 20.0)

    # 5. Update intracellular [Ca2+]_i, [Na+]_i, [Cl-]_i & spike-triggered K+ / resurgent Na+ conductances
    g_bk_n = g_bk_d + sp_f * dg_bk
    g_dsk_n = g_dsk_d + sp_f * dg_dsk
    g_kcnq_n = g_kcnq_d + sp_f * dg_kcnq
    g_nar_n = g_nar_d + sp_f * (dg_nar_1ms * pharm_para_avail)

    i_ca_ach = (f_ca_ach_fast * g_ach_fast_d + ca_frac_ach * g_ach_slow_d) * torch.clamp(-v_d_n, min=0.0)
    if tree_active:
        i_nmda_eff = tree_i_nmda_pA
        # Branch Dmca1D, NMDA, and nAChR Ca2+ already integrated into tree.ca_branch; diffuse cleanly without double-counting!
        i_ca_pA = g_ca_tot * torch.clamp(e_ca - v_d_n, min=0.0) + i_ca_ach
        ca_diff = 0.15 * (tree_ca_branch_mean - ca_i)
        ca_i_n = torch.clamp(
            (ca_i - ca_rest) * q_ca_i + ca_rest + ca_diff + 0.025 * i_ca_pA + (0.35 * pharm_cav12_avail) * sp_f,
            0.02,
            25.0,
        )
    else:
        i_nmda_eff = g_nmda_eff_d * torch.clamp(-v_d_n, min=0.0)
        i_ca_nmda = (0.35 * nmda_ca_frac) * g_nmda_eff_d * torch.clamp(e_ca - v_d_n, min=0.0)
        i_ca_pA = g_ca_tot * torch.clamp(e_ca - v_d_n, min=0.0) + i_ca_ach + i_ca_nmda
        ca_i_n = torch.clamp(
            (ca_i - ca_rest) * q_ca_i + ca_rest + 0.025 * i_ca_pA + (0.35 * pharm_cav12_avail) * sp_f,
            0.02,
            25.0,
        )

    i_nap_pA = torch.where(in_ref, torch.zeros_like(v_s_pre), g_na_s * torch.clamp(e_na - v_s_pre, min=0.0))
    i_cat_na_pA = 0.55 * (g_ach_tot * torch.clamp(-v_d_n, min=0.0) + i_nmda_eff)
    na_i_n = torch.clamp(
        (na_i - na_rest) * q_na_pump + na_rest + na_spike_load * sp_f + na_influx_gain * (i_nap_pA + i_cat_na_pA),
        8.0,
        45.0,
    )
    cl_eq = cl_rest * torch.clamp(k_ext_mM * (1.0 / 4.5), 0.75, 3.20)
    i_cl_in = (
        (g_gaba_tot + gi_bg) * (v_d_n - e_gaba_i)
        + (g_glucl_tot + g_ort_tot) * (v_d_n - e_glucl_i)
    )
    if has_ext_opto:
        i_cl_in = i_cl_in + ext_g_opto_cl * (v_d_n - e_gaba_i)
    cl_i_n = torch.clamp((cl_i - cl_eq) * q_kcc + cl_eq + 0.0008 * i_cl_in / torch.clamp(g_ld_full, min=0.1), 2.5, 32.0)

    # 6. Presynaptic STP (spiking + continuous graded ribbon RRP) + Dual Release + Ca-alpha1T Burst + Axo-Axonic Gate
    r_grade_raw = torch.where(
        is_graded_bool,
        grade_gain * torch.clamp(torch.sigmoid((v_d_n - grade_v_half) * grade_inv_k) - grade_r_rest, min=0.0),
        torch.zeros_like(v_d_n),
    )

    if enable_stp:
        x_d = (x_stp - 1.0) * q_rec_stp + 1.0
        u_d = (u_stp - u_stp_0) * q_fac_stp + u_stp_0
        # Dual-pool active zone: Unc13A depleting phasic pool (x_d) + Unc13B sustained tonic reserve (stp_x_floor)
        x_eff = stp_x_floor + (1.0 - stp_x_floor) * x_d
        p_rel_pre = u_d * x_eff
        # Evaluate release using pre-jump u_d so isolated 1st spike from rest (u_d == u_stp_0, x_d == 1) emits 1.000x!
        sp_eff = sp_f * (p_rel_pre * inv_u_stp_0)
        u_plus = torch.where(has_fac_stp, u_d + u_stp_0 * (1.0 - u_d), u_stp_0)
        # Continuous ribbon-synapse RRP depletion on graded neurons (Nikolaev et al. 2009)
        r_grade = r_grade_raw * (0.35 + 0.65 * x_d)
        x_graded = torch.clamp(x_d * (1.0 - graded_rrp_beta * r_grade_raw), min=0.25, max=1.0)
        u_stp_n = torch.where(sp, u_plus, u_d)
        x_stp_n = torch.where(sp, x_d * (1.0 - u_d), torch.where(is_graded_bool, x_graded, x_d))
        u_stp.copy_(u_stp_n)
        x_stp.copy_(x_stp_n)
    else:
        p_rel_pre = u_stp_0
        sp_eff = sp_f
        r_grade = r_grade_raw

    # Low-threshold Ca-alpha1T burst transmission when deinactivated by hyperpolarization (Ishida et al. 2025 Cell)
    i_cat_pA = g_cat * torch.clamp(e_ca - v_d_n, min=0.0)
    r_cat_burst = cat_rel_gain * torch.clamp((i_cat_pA - 6.0) * 0.035, min=0.0, max=1.5)

    a_eff = (sp_eff + r_grade + r_cat_burst) * axo_presyn_gate * pharm_ca_rel_avail

    v_d.copy_(v_d_n)
    v_s.copy_(v_s_n)
    v_soma.copy_(v_soma_n)
    m_a.copy_(m_a_n)
    h_a.copy_(h_a_n)
    m_shab.copy_(m_shab_n)
    m_nap.copy_(m_nap_n)
    m_cat.copy_(m_cat_n)
    h_cat.copy_(h_cat_n)
    m_cal.copy_(m_cal_n)
    h_cal.copy_(h_cal_n)
    r_ih.copy_(r_ih_n)
    m_shk.copy_(m_shk_n)
    h_shk.copy_(h_shk_n)
    g_nar.copy_(g_nar_n)
    ca_i.copy_(ca_i_n)
    na_i.copy_(na_i_n)
    cl_i.copy_(cl_i_n)
    g_bk.copy_(g_bk_n)
    g_dsk.copy_(g_dsk_n)
    g_kcnq.copy_(g_kcnq_n)
    ref.copy_(ref_n)
    last_spikes_col.copy_(sp_f)
    graded_release_col.copy_((r_grade + r_cat_burst) * axo_presyn_gate * pharm_ca_rel_avail)
    return sp, sp_f, a_eff, v_d_n, p_rel_pre, r_grade, r_cat_burst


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
    "hbeyelet": "HBeyelet",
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
    "jo-c": "JO_C",
    "jo_c": "JO_C",
    "jo-d": "JO_D",
    "jo_d": "JO_D",
    "jo-e": "JO_E",
    "jo_e": "JO_E",
    "jo-f": "JO_F",
    "jo_f": "JO_F",
    "jo-ce": "JO_CE",
    "jo_ce": "JO_CE",
    "jo-cdef": "JO_CE",
    "orn": "ORN",
    "vp": "VP",
    "vp1-5": "VP",
    "grn_sweet": "GRN_sweet",
    "grn_water": "GRN_water",
    "grn_bitter": "GRN_bitter",
    "grn_yeast_salt": "GRN_yeast_salt",
    "phg": "PhG",
    "nociceptor": "nociceptor",
    "nociceptors": "nociceptor",
    "lgag": "LgAG",
    "lglg": "LgLG",
    "wg": "WG",
    "pheromone_f": "pheromone_F",
    "pheromone_m": "pheromone_M",
    "ens": "ENS",
    "sez": "SEZ",
    "mn_cib": "MN_CIB",
    "dh44": "DH44",
    "isn": "ISN",
    "ppm1201": "PPM1201",
    "en00b_oa": "EN00B_OA",
    "kc": "KC",
    "mbon": "MBON",
    "mbon_approach": "MBON_approach",
    "mbon_avoid": "MBON_avoid",
    "dan": "DAN",
    "pam": "PAM",
    "ppl1": "PPL1",
    "ppl2": "PPL2",
    "fb_dan": "FB_DAN",
    "apl": "APL",
    "dpm": "DPM",
    "epg": "EPG",
    "delta7": "Delta7",
    "pen": "PEN",
    "pfl": "PFL",
    "fc2": "FC2",
    "hdeltab": "hDeltaB",
    "pfnd": "PFNd",
    "pfnv": "PFNv",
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
    "dlmn": "DLMn",
    "dvmn": "DVMn",
    "dna03": "DNa03",
    "pfl2": "PFL2",
    "pip10": "pIP10",
    "in19a_09a": "IN19A_09A",
    "lhon_approach": "LHON_approach",
    "lhon_avoid": "LHON_avoid",
    "lh_mb_conv": "LH_MB_conv",
    "lc6": "LC6",
    "lc16": "LC16",
    "lc15": "LC15",
    "lc18": "LC18",
    "lc12": "LC12",
    "lc10a": "LC10a",
    "lc10b": "LC10b",
    "lc10c": "LC10c",
    "lc10d": "LC10d",
    "metu1": "MeTu1",
    "metu2": "MeTu2",
    "metu3": "MeTu3",
    "metu4": "MeTu4",
    "tubu": "TuBu",
    "ammc_a1": "AMMC_A1",
    "gfc1_4": "GFC1_4",
    "dn_freeze": "DN_freeze",
    "exr1": "ExR1",
    "helicon": "ExR1",
    "er5": "ER5",
    "r5": "ER5",
    "dfb_exr1_pre": "dFB_ExR1_pre",
    "lc6g": "LC6G",
    "lc9": "LC9",
    "lc31": "LC31",
    "dnp02_04_11": "DNp02_04_11",
    "dn_foxglove": "DN_Foxglove",
    "foxglove": "DN_Foxglove",
    "dn_bluebell": "DN_Bluebell",
    "bluebell": "DN_Bluebell",
    "an_brake": "AN_Brake",
    "brake": "AN_Brake",
    "dnge046": "DNge046",
    "an_flight": "AN_flight",
    "an_loco": "AN_loco",
    "an_walk": "AN_loco",
    "an_reaff": "AN_reaff",
    "an_groom": "AN_groom",
    "sez_fdg": "SEZ_Fdg",
    "fdg": "SEZ_Fdg",
    "sez_in1": "SEZ_IN1",
    "in1": "SEZ_IN1",
    "hugin_all": "Hugin_all",
    "hugin": "Hugin_all",
    "sez_cibarial_cpg": "SEZ_cibarial_cpg",
    "mn11": "MN11",
    "mn12": "MN12",
    "neck_mn_all": "Neck_MN_all",
    "neck_mn": "Neck_MN",
    "dn_gaze": "DN_gaze",
    "amn": "aMN",
    "ovidn": "oviDN",
    "oviin": "oviIN",
    "pc1_dimorphic": "pC1_dimorphic",
    "aipg_shared": "aIPg_shared",
}


class MaleCNSEngine:
    """Task-agnostic 1.0 ms unipolar 3-compartment biophysical whole-CNS engine for Janelia MaleCNS v1.0."""

    def __init__(
        self,
        preset: PresetName | None = None,
        device: str | torch.device | None = None,
        *,
        config: FlyConfig | None = None,
        data_dir: Path | str | None = None,
        min_syn: int = 5,
        n_delay_bins: int = 8,
        enable_stp: bool = True,
        enable_gap_junctions: bool | None = None,
        enable_machrb: bool = True,
        enable_neuromodulators: bool | None = None,
        enable_ou_noise: bool | None = None,
        ou_noise_scale: float | None = None,
        enable_siz_homeostasis: bool = True,
        enable_nmda: bool = True,
        enable_quantal_noise: bool | None = None,
        enable_spontaneous_minis: bool | None = None,
        quantal_tbar_mode: str | None = None,
        seed: int | None = None,
        individual_seed: int | None = None,
        individuality_config: IndividualityConfig | Mapping[str, Any] | None = None,
        enable_bilateral_em_completeness_scaling: bool | None = None,
        enable_intrinsic_cell_diversity: bool | None = None,
        force_rebuild: bool = False,
    ) -> None:
        cfg = config or FlyConfig()
        self.preset: PresetName = preset if preset is not None else cfg.preset
        dev_arg = device if device is not None else cfg.device
        if isinstance(dev_arg, str) and dev_arg.lower() == "auto":
            use_cuda = (self.preset != "lite_6k") and torch.cuda.is_available()
            self.device = torch.device("cuda" if use_cuda else "cpu")
        else:
            self.device = torch.device(dev_arg)

        self.params = dict(ENGINE_BIOPHYSICS_DEFAULTS)
        self.dt_ms = float(self.params["dt_ms"])
        self.enable_stp = bool(enable_stp)
        self.enable_gap_junctions = bool(cfg.enable_gap_junctions if enable_gap_junctions is None else enable_gap_junctions)
        self.enable_machrb = bool(enable_machrb)
        self.enable_neuromodulators = bool(cfg.enable_neuromodulators if enable_neuromodulators is None else enable_neuromodulators)
        self.enable_quantal_noise = bool(
            getattr(cfg, "enable_quantal_noise", False) if enable_quantal_noise is None else enable_quantal_noise
        )
        self.enable_spontaneous_minis = bool(
            getattr(cfg, "enable_spontaneous_minis", False)
            if enable_spontaneous_minis is None
            else enable_spontaneous_minis
        )
        q_mode_raw = (
            getattr(cfg, "quantal_tbar_mode", "whole_axon")
            if quantal_tbar_mode is None
            else str(quantal_tbar_mode)
        ).strip().lower()
        if q_mode_raw not in ("whole_axon", "edge_matched"):
            raise ValueError(f"Unsupported quantal_tbar_mode={q_mode_raw!r}; expected 'whole_axon' or 'edge_matched'")
        self.quantal_tbar_mode: str = q_mode_raw
        if enable_ou_noise is None:
            # When spontaneous minis are opted in without explicitly forcing OU noise, supersede OU background
            self.enable_ou_noise = False if self.enable_spontaneous_minis else bool(cfg.ambient_world_noise)
        else:
            self.enable_ou_noise = bool(enable_ou_noise)
        self.ou_noise_scale = float(cfg.ou_noise_scale if ou_noise_scale is None else ou_noise_scale)
        self.enable_siz_homeostasis = bool(enable_siz_homeostasis)
        self.enable_nmda = bool(enable_nmda)
        self.enable_bilateral_em_completeness_scaling = bool(
            getattr(cfg, "enable_bilateral_em_completeness_scaling", True)
            if enable_bilateral_em_completeness_scaling is None
            else enable_bilateral_em_completeness_scaling
        )
        self.enable_intrinsic_cell_diversity = bool(
            getattr(cfg, "enable_intrinsic_cell_diversity", True)
            if enable_intrinsic_cell_diversity is None
            else enable_intrinsic_cell_diversity
        )
        self._siz_frozen: bool = False
        self.seed = int(cfg.seed if seed is None else seed)
        self.gen = torch.Generator(device=self.device)

        # Attached MultiBranchDendriticTree & SubMsHHEphapticSolver references
        self._dendrite_tree: Any = None
        self._hh_solver: Any = None
        self._tree_trunk_frac: float = 0.15
        self._glia_injected_ek_leak: bool = False

        # Virtual pharmacology scalars (A7 zero-overhead fast path when _pharm_active == False)
        self.pharm_para_avail: float = 1.0
        self.pharm_rdl_avail: float = 1.0
        self.pharm_glucl_avail: float = 1.0
        self.pharm_cav12_avail: float = 1.0
        self.pharm_cav3_avail: float = 1.0
        self.pharm_ca_rel_avail: float = 1.0
        self.pharm_da_synth_scale: float = 1.0
        self.pharm_nachr_avail: float = 1.0
        self.pharm_oa_bath: float = 0.0
        self.pharm_5ht_bath: float = 0.0
        self._pharm_active: bool = False

        # Ectotherm chill-coma neuromuscular paralysis [0..1] & internal locomotor speed (mm/s) for DNp09 freezing gate
        self.chill_coma_paralysis: float = 0.0
        self._locomotor_speed_mm_s: float = 0.0
        self.dn_lat_inh_gain: float = 1.65

        use_data_dir = data_dir if data_dir is not None else cfg.data_dir
        t, atlas = load_preset_tables(
            preset=self.preset,
            data_dir=use_data_dir,
            min_syn=min_syn,
            n_delay_bins=n_delay_bins,
            force_rebuild=force_rebuild,
        )

        # Optional per-individual developmental variability (strictly zero-overhead & bit-identical when None)
        eff_ind_seed = getattr(cfg, "individual_seed", None) if individual_seed is None else individual_seed
        eff_ind_cfg_raw = (
            getattr(cfg, "individuality_config", None) if individuality_config is None else individuality_config
        )
        if eff_ind_seed is not None:
            ind_cfg = IndividualityConfig.from_mapping(eff_ind_cfg_raw)
            t, ind_report = apply_developmental_variability_tables(
                t,
                individual_seed=eff_ind_seed,
                config=ind_cfg,
            )
            self.individual_seed: int | None = int(eff_ind_seed)
            self.individuality_config: IndividualityConfig | None = ind_cfg
            self.individuality_report: IndividualityReport = ind_report
        else:
            self.individual_seed = None
            self.individuality_config = (
                IndividualityConfig.from_mapping(eff_ind_cfg_raw) if eff_ind_cfg_raw is not None else None
            )
            self.individuality_report = IndividualityReport(
                individual_seed=None,
                active=False,
                n_kc_claws_rewired=0,
                n_olf_kcs_rewired=0,
                delta_handedness=0.0,
                delta_dcn_asym=0.0,
                dcn_substrate="none",
                ei_log_mae=0.0,
                max_kc_degree_diff=0,
                max_kc_conductance_diff=0.0,
                n_synapses_perturbed=0,
                n_spiking_vth_jittered=0,
                v_th_jitter_std_mv=0.0,
                specimen_lr_centered=False,
                transform_ms=0.0,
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
            torch.from_numpy(t["w_tri_data"]).to(device=dev, dtype=torch.float32).clone(),
            size=(3 * n, d_bins * n),
            device=dev,
        )
        self.km_csr_pos = torch.from_numpy(t["km_csr_pos"]).to(device=dev, dtype=torch.long)
        self.km_orig_w = (
            self.w_tri_gpu.values().index_select(0, self.km_csr_pos).clone()
            if self.km_csr_pos.numel() > 0
            else torch.zeros(0, dtype=torch.float32, device=dev)
        )

        # 1b. Companion (N, D*N) 1.6 ms Ort histamine CSR (decouples Ort from 7.5 ms Rdl with 100% W_tri compat!)
        if "w_ort_indptr" in t and "w_ort_indices" in t and "w_ort_data" in t and len(t["w_ort_data"]) > 0:
            self.w_ort_gpu = torch.sparse_csr_tensor(
                torch.from_numpy(t["w_ort_indptr"]).to(device=dev, dtype=torch.int32),
                torch.from_numpy(t["w_ort_indices"]).to(device=dev, dtype=torch.int32),
                torch.from_numpy(t["w_ort_data"]).to(device=dev, dtype=torch.float32),
                size=(n, d_bins * n),
                device=dev,
            )
            self._has_ort_csr: bool = True
            ort_has_in_np = np.diff(t["w_ort_indptr"]) > 0
        else:
            self.w_ort_gpu = torch.sparse_csr_tensor(
                torch.zeros(n + 1, dtype=torch.int32, device=dev),
                torch.zeros(0, dtype=torch.int32, device=dev),
                torch.zeros(0, dtype=torch.float32, device=dev),
                size=(n, d_bins * n),
                device=dev,
            )
            self._has_ort_csr = False
            ort_has_in_np = np.zeros(n, dtype=bool)

        # 2. KC mAChR-B slow GIRK K+ & axonal release-gating CSR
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
        # Keep CSR tensors accessible for tests/inspection, AND compact COO arrays for 9.65x faster CUDA index_add_!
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
        gap_d_rows_np = np.repeat(np.arange(n, dtype=np.int64), np.diff(t["gap_d_indptr"]))
        self._gap_d_row = torch.from_numpy(gap_d_rows_np).to(device=dev, dtype=torch.long)
        self._gap_d_col = torch.from_numpy(t["gap_d_indices"].astype(np.int64, copy=False)).to(device=dev, dtype=torch.long)
        self._gap_d_val = torch.from_numpy(t["gap_d_data"].astype(np.float32, copy=False)).to(device=dev, dtype=torch.float32)

        gap_s_rows_np = np.repeat(np.arange(n, dtype=np.int64), np.diff(t["gap_s_indptr"]))
        self._gap_s_row = torch.from_numpy(gap_s_rows_np).to(device=dev, dtype=torch.long)
        self._gap_s_col = torch.from_numpy(t["gap_s_indices"].astype(np.int64, copy=False)).to(device=dev, dtype=torch.long)
        self._gap_s_val = torch.from_numpy(t["gap_s_data"].astype(np.float32, copy=False)).to(device=dev, dtype=torch.float32)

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

        # 4. Per-neuron 24-family FlyCellAtlas Unipolar 3-Compartment + Active Channels (N, 1)
        def _col(name: str, default: float = 0.0) -> torch.Tensor:
            if name in t:
                return torch.from_numpy(t[name]).to(device=dev, dtype=torch.float32).unsqueeze(1)
            return torch.full((n, 1), float(default), dtype=torch.float32, device=dev)

        self.c_d = _col("c_d", 8.0)
        self.c_s = _col("c_s", 1.2)
        self.c_soma = _col("c_soma", 5.0)
        self.inv_cd = dt / self.c_d
        self.inv_cd_trunk = dt / (self._tree_trunk_frac * self.c_d).clamp_min(0.15)
        self.inv_cs = dt / self.c_s
        self.inv_csoma = dt / self.c_soma.clamp_min(0.25)

        self.g_ld = _col("g_ld", 0.5)
        self.g_ld_trunk = self._tree_trunk_frac * self.g_ld
        self.g_ls = _col("g_ls", 0.1)
        self.g_lsoma = _col("g_lsoma", 0.2)
        self.g_c = _col("g_c", 1.2)
        self.g_cbf = _col("g_cbf", 0.3)
        self.e_l = _col("e_l", -58.0)
        self.v_th = _col("v_th", -45.0)
        self.v_rst = _col("v_rst", -61.0)
        self.t_ref = _col("t_ref", 2.0)

        self.gbar_a = _col("gbar_a", 0.5)
        self.gbar_shab = _col("gbar_shab", 0.0)
        self.gbar_nap = _col("gbar_nap", 0.0)
        self.gbar_cat = _col("gbar_cat", 0.0)
        self.gbar_cal = _col("gbar_cal", 0.05)
        self.gbar_ih = _col("gbar_ih", 0.05)
        pfna_idx = self.resolve_indices("PFNa")
        if len(pfna_idx) > 0:
            pf_t = torch.from_numpy(pfna_idx).to(device=dev, dtype=torch.long)
            self.gbar_cat.index_copy_(0, pf_t, torch.clamp(1.50 * self.g_ld.index_select(0, pf_t), 0.65, 1.15))
            self.gbar_ih.index_copy_(0, pf_t, torch.clamp(0.42 * self.g_ld.index_select(0, pf_t), 0.18, 0.35))
        self.gbar_shaker = _col("gbar_shaker", 0.35)
        self.gbar_kna = _col("gbar_kna", 0.25)
        self.homeo_target_hz = _col("homeo_target_hz", 5.0)
        self.ipump_max = _col("ipump_max", 2.5)
        self._v_th_base = self.v_th.clone()
        self._gbar_nap_base = self.gbar_nap.clone()
        self._gbar_shaker_base = self.gbar_shaker.clone()
        self._g_c_base = self.g_c.clone()
        self.dg_bk = _col("dg_bk", 0.05)
        self.dg_dsk = _col("dg_dsk", 0.05)
        self.dg_kcnq = _col("dg_kcnq", 0.15)

        self.alpha_gabab = _col("alpha_gabab", 0.25)
        self.alpha_mglura = _col("alpha_mglura", 0.15)
        self.alpha_machra = _col("alpha_machra", 0.0)
        self.f_eglu = _col("f_eglu", 0.0)
        self.alpha_nmda = _col("alpha_nmda", 0.18)
        dnr12_init_mask = compute_dnr1_dnr2_mask(
            self.cell_types,
            superclasses=self.superclasses,
            flywire_types=getattr(self, "flywire_types", None),
        )
        self.alpha_nmda.masked_fill_(~torch.from_numpy(dnr12_init_mask).to(device=dev).unsqueeze(1), 0.0)
        self.tau_gaba_vec = _col("tau_gaba_vec", float(self.params["tau_gaba_ms"])).clamp_min(0.5)
        self._is_ort_target = (
            torch.from_numpy(ort_has_in_np).to(device=dev).unsqueeze(1) | (self.tau_gaba_vec < 3.0)
        )
        # Fast vs slow nAChR subunit kinetics & Ca2+ permeability (SCHEMA v4)
        self.f_ach_slow = _col("f_ach_slow", 0.28).clamp(0.0, 1.0)
        self.f_ach_fast = 1.0 - self.f_ach_slow
        self.ca_frac_ach = _col("ca_frac_ach", 0.06).clamp(0.0, 0.25)
        self.f_ca_ach_fast = float(self.params.get("f_ca_ach_fast", 0.02))

        # SCHEMA v4 polyadic T-bar ultrastructure & spontaneous mini parameters
        self.n_tbars = _col("n_tbars", 100.0).clamp_min(1.0)
        self.n_post_psd = _col("n_post_psd", 300.0).clamp_min(0.0)
        self.poly_fanout = _col("poly_fanout", 6.91).clamp(1.0, 14.0)
        self.m_eff_tbar = _col("m_eff_tbar", 10.0).clamp_min(1.0)
        self.m_use_tbar = self.m_eff_tbar if self.quantal_tbar_mode == "edge_matched" else self.n_tbars
        self.inv_m_use = 1.0 / torch.clamp(self.m_use_tbar, min=1.0)
        self.mini_rate_ach_ms = _col("mini_rate_ach_ms", 0.0).clamp_min(0.0)
        self.mini_rate_gaba_ms = _col("mini_rate_gaba_ms", 0.0).clamp_min(0.0)
        self.mini_rate_glucl_ms = _col("mini_rate_glucl_ms", 0.0).clamp_min(0.0)
        self.q_mini_ach = _col("q_mini_ach", 0.0).clamp_min(0.0)
        self.q_mini_gaba = _col("q_mini_gaba", 0.0).clamp_min(0.0)
        self.q_mini_glucl = _col("q_mini_glucl", 0.0).clamp_min(0.0)

        # Para (DmNav) alternative splice-isoform parameters (Exons K/L & a/b/e/f/h/j)
        if "para_isoform_id" in t:
            self.para_isoform_id = torch.from_numpy(t["para_isoform_id"]).to(device=dev, dtype=torch.uint8).unsqueeze(1)
        else:
            self.para_isoform_id = torch.full((n, 1), 2, dtype=torch.uint8, device=dev)
        self.para_dv_m_mv = _col("para_dv_m_mv", 0.0)
        self.para_dv_h_mv = _col("para_dv_h_mv", 0.0)
        self.para_tau_scale = _col("para_tau_scale", 1.0).clamp(0.30, 2.50)
        self.para_exon_l_frac = _col("para_exon_l_frac", 1.0).clamp(0.0, 2.50)
        self.para_f_nar = _col("para_f_nar", 0.0).clamp(0.0, 0.10)
        self._s_exon_l_base = self.para_exon_l_frac.clone()
        self.dg_nar_1ms = 2.5 * self.para_f_nar * self.c_s

        # SCHEMA v5 soma_neuromere (int8: 0=T1, 1=T2, 2=T3, -1=other; defaults to -1 for v1.5 .npz backward compat)
        if "soma_neuromere" in t:
            self.soma_neuromere = torch.from_numpy(t["soma_neuromere"]).to(device=dev, dtype=torch.int8).unsqueeze(1)
        else:
            self.soma_neuromere = torch.full((n, 1), -1, dtype=torch.int8, device=dev)

        self.is_primary_sensory_f = _col("is_primary_sensory", 0.0)
        # Physiological presynaptic GABA shunting on FeCO Hook & Claw (Dallmann et al. Nature 2025)
        # so IN19A/IN09A -> FeCO EM synapses operate natively without CPU efference-shunt overrides.
        axo_base_np = np.full(n, float(self.params["axo_shunt_gamma"]), dtype=np.float32) * t["is_primary_sensory"].astype(np.float32)
        if "sn_chan_id" in t:
            snc = t["sn_chan_id"]
            axo_base_np[np.isin(snc, [2, 3])] = 2.40
            axo_base_np[np.isin(snc, [0, 1])] = 1.80
        self.axo_shunt_vec = torch.from_numpy(axo_base_np).to(device=dev, dtype=torch.float32).unsqueeze(1)

        self.is_spiking_bool = torch.from_numpy(t["is_spiking"] > 0.5).to(device=dev).unsqueeze(1)
        self.is_graded_bool = torch.from_numpy(t["is_graded"] > 0.5).to(device=dev).unsqueeze(1)
        self._auto_dend_mask = torch.where(
            self.is_graded_bool, torch.ones((n, 1), dtype=torch.float32, device=dev), torch.full((n, 1), 0.65, dtype=torch.float32, device=dev)
        )
        self._auto_siz_mask = torch.where(
            self.is_graded_bool, torch.zeros((n, 1), dtype=torch.float32, device=dev), torch.full((n, 1), 0.35, dtype=torch.float32, device=dev)
        )
        self.grade_v_half = _col("grade_v_half")
        self.grade_inv_k = 1.0 / torch.clamp(_col("grade_k_slope", 4.0), min=0.1)
        self.grade_gain = _col("grade_gain")
        self.grade_r_rest = _col("grade_r_rest")
        self.g_tonic = _col("g_tonic")
        # nAChR-gated tonic premotor cholinergic drive onto slow Ti_flex / Ti_ext MNs (defaults 0.0 for v1.5 .npz)
        self.g_tonic_ach = _col("g_tonic_ach", 0.0)

        # Trunk-mode dual-source NMDA CSR matching MultiBranchDendriticTree (Block 0 Tm5c + Block 2 authentic dNR1/dNR2)
        self.nmda_mg_coeff = float(self.params.get("nmda_mg_coeff", 1.12))
        self.nmda_mg_zdelta = float(self.params.get("nmda_mg_zdelta", 1.58))
        self.nmda_ca_frac = float(self.params.get("nmda_ca_frac", 0.11))
        self._rebuild_nmda_csr(t)

        self.g_ld_el = self.g_ld * self.e_l
        self.g_ld_el_trunk = self.g_ld_trunk * self.e_l
        self.g_ls_el = self.g_ls * self.e_l
        self.g_lsoma_el = self.g_lsoma * self.e_l
        # Attenuated backpropagating somatic spikelet (Gouwens & Wilson 2009: ~4..8 mV in passive soma)
        self.soma_spikelet = float(self.params["soma_spikelet_mv"]) * (
            self.g_cbf / (self.g_lsoma + self.g_cbf + 0.25)
        )

        # 5. Ectotherm Q10-scalable kinetic constants & reversal potentials
        self.body_temp_c: float = float(self.params.get("temp_ref_c", 23.0))
        self.q10_kin: float = 1.0
        self.e_na = float(self.params["e_na_mv"])
        self.e_ca = float(self.params["e_ca_mv"])
        self.e_h = float(self.params["e_h_mv"])
        self.e_gaba = float(self.params["e_gaba_mv"])
        self.e_glucl = float(self.params["e_glucl_mv"])
        self.e_k = float(self.params["e_k_mv"])
        self.nernst_rtf: float = 25.52

        self.shal_v_half_m = float(self.params["shal_v_half_m_mv"])
        self.shal_inv_k_m = 1.0 / float(self.params["shal_k_m_mv"])
        self.shal_v_half_h = float(self.params["shal_v_half_h_mv"])
        self.shal_inv_k_h = 1.0 / float(self.params["shal_k_h_mv"])
        self.shab_v_half = float(self.params["shab_v_half_mv"])
        self.shab_inv_k = 1.0 / float(self.params["shab_k_mv"])
        self.nap_v_half = float(self.params["nap_v_half_mv"])
        self.nap_v_half_vec = self.nap_v_half + self.para_dv_m_mv
        self.nap_inv_k = 1.0 / float(self.params["nap_k_mv"])
        self.cat_v_half_m = float(self.params["cat_v_half_m_mv"])
        self.cat_inv_k_m = 1.0 / float(self.params["cat_k_m_mv"])
        self.cat_v_half_h = float(self.params["cat_v_half_h_mv"])
        self.cat_inv_k_h = 1.0 / float(self.params["cat_k_h_mv"])
        self.cat_rel_gain = float(self.params["cat_rel_gain"])
        self._cat_rel_gain_vec = torch.full((n, 1), self.cat_rel_gain, dtype=torch.float32, device=dev)
        self.cal_v_half = float(self.params["cal_v_half_mv"])
        self.cal_inv_k = 1.0 / float(self.params["cal_k_mv"])
        self.cal_cdi_k = float(self.params.get("cal_cdi_k_uM", 1.8))
        self.ca_i_rest = float(self.params["ca_i_rest_uM"])
        self.ih_v_half = float(self.params["ih_v_half_mv"])
        self.ih_camp_shift_mv = float(self.params.get("ih_camp_shift_mv", 11.0))
        self.ih_v_half_vec = torch.full((n, 1), self.ih_v_half, dtype=torch.float32, device=dev)
        self.ih_inv_k = 1.0 / float(self.params["ih_k_mv"])
        self.shk_v_half_m = float(self.params.get("shaker_v_half_m_mv", -26.0))
        self.shk_inv_k_m = 1.0 / float(self.params.get("shaker_k_m_mv", 6.5))
        self.shk_v_half_h = float(self.params.get("shaker_v_half_h_mv", -47.0))
        self.shk_inv_k_h = 1.0 / float(self.params.get("shaker_k_h_mv", 5.5))
        self.shk_h_floor = float(self.params.get("shaker_h_floor", 0.08))
        kna_ec50 = float(self.params.get("kna_ec50_delta_mM", 15.0))
        self.kna_k3 = kna_ec50 * kna_ec50 * kna_ec50
        self.kna_nap_micro = float(self.params.get("kna_nap_micro_mM_per_pA", 0.14))
        self.na_influx_gain = float(self.params.get("na_influx_mM_per_pA_ms", 1.8e-5))

        self.na_i_rest = float(self.params["na_i_rest_mM"])
        na_kh = float(self.params["na_i_k_half_mM"])
        self.na_k3 = na_kh * na_kh * na_kh
        na_r3 = self.na_i_rest ** 3
        self.na_phi_rest = na_r3 / (na_r3 + self.na_k3)
        self.na_spike_load = float(self.params["na_spike_load_mM"])
        self.cl_i_rest = float(self.params["cl_i_rest_mM"])
        self.cl_ext_mM = float(self.params["cl_ext_mM"])
        self.axo_shunt_gamma = float(self.params["axo_shunt_gamma"])
        self.axo_gabab_beta = float(self.params["axo_gabab_beta"])
        self.graded_rrp_beta = float(self.params["graded_rrp_beta"])
        self.stp_x_floor = float(self.params.get("stp_x_floor", 0.22))
        self._stp_x_floor_vec = torch.full((n, 1), self.stp_x_floor, dtype=torch.float32, device=dev)
        self._tau_dsk_vec = torch.full((n, 1), float(self.params["tau_dsk_ms"]), dtype=torch.float32, device=dev)
        self._tau_kcnq_vec = torch.full((n, 1), float(self.params["tau_kcnq_ms"]), dtype=torch.float32, device=dev)
        self._q_dsk_vec = torch.full((n, 1), math.exp(-dt / float(self.params["tau_dsk_ms"])), dtype=torch.float32, device=dev)
        self._q_kcnq_vec = torch.full((n, 1), math.exp(-dt / float(self.params["tau_kcnq_ms"])), dtype=torch.float32, device=dev)
        self._cell_diversity_z = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._em_scale_vec = torch.ones((n, 1), dtype=torch.float32, device=dev)

        self.rect_v_half = float(self.params["rect_v_half_mv"])
        self.rect_inv_k = 1.0 / float(self.params["rect_k_mv"])

        # 6. O(N) Presynaptic Tsodyks-Markram STP
        self.u_stp_0 = _col("u_stp_0", 0.20)
        self.inv_u_stp_0 = 1.0 / torch.clamp(self.u_stp_0, min=1e-4)
        self._tau_rec_base = _col("tau_rec_stp", 150.0).clamp_min(1.0)
        self._tau_fac_base = _col("tau_fac_stp", 0.0)
        self.has_fac_stp = self._tau_fac_base > 0.5

        # v1.5.3+: Bilateral EM proofreading completeness scaling (T1_R deficit) & intrinsic motor-circuit diversity.
        # Pre-allocate kinetic decay tensors once so temperature/reset updates are strictly in-place (CUDAGraph-safe!).
        self.q_gaba_vec = torch.exp(-dt / self.tau_gaba_vec)
        self.q_rec_stp = torch.exp(-dt / self._tau_rec_base)
        self.q_fac_stp = torch.where(
            self.has_fac_stp,
            torch.exp(-dt / torch.clamp(self._tau_fac_base, min=1.0)),
            torch.zeros_like(self._tau_fac_base),
        )
        self._q_dn_lat_girk: float = math.exp(-self.dt_ms / 22.0)
        self._homeo_upper_only_mask: torch.Tensor = torch.from_numpy(
            np.isin(np.asarray(t.get("family_id", np.zeros(n, dtype=np.int32)), dtype=np.int32), [8, 15, 16, 17, 18, 19, 21])
        ).to(device=dev, dtype=torch.bool).unsqueeze(1)
        self._apply_bilateral_em_completeness_scaling(t)
        self._apply_intrinsic_cell_diversity(t)
        self._rebuild_nmda_csr(t)
        self._recompute_kinetic_decays()
        self._has_resting_graded: bool = False

        # 7. Wireless GPCR pools (incl. FB_DAN & Tyramine)
        def _lidx(k: str) -> torch.Tensor:
            if k in t:
                return torch.from_numpy(t[k]).to(device=dev, dtype=torch.long)
            return torch.zeros(0, dtype=torch.long, device=dev)

        def _fvec(k: str) -> torch.Tensor:
            if k in t:
                return torch.from_numpy(t[k]).to(device=dev, dtype=torch.float32)
            return torch.zeros(0, dtype=torch.float32, device=dev)

        self.oa_vuma1_src, self.oa_vuma1_tgt, self.oa_vuma1_w = _lidx("oa_vuma1_src"), _lidx("oa_vuma1_tgt"), _fvec("oa_vuma1_w")
        self.oa_optic_src, self.oa_optic_tgt, self.oa_optic_w = _lidx("oa_optic_src"), _lidx("oa_optic_tgt"), _fvec("oa_optic_w")
        self.s5ht_al_src, self.s5ht_al_tgt, self.s5ht_al_w = _lidx("s5ht_al_src"), _lidx("s5ht_al_tgt"), _fvec("s5ht_al_w")
        self.s5ht_cx_src, self.s5ht_cx_tgt, self.s5ht_cx_w = _lidx("s5ht_cx_src"), _lidx("s5ht_cx_tgt"), _fvec("s5ht_cx_w")
        self.da_cx_src, self.da_cx_tgt, self.da_cx_w = _lidx("da_cx_src"), _lidx("da_cx_tgt"), _fvec("da_cx_w")
        self.da_fb_src, self.da_fb_tgt, self.da_fb_w = _lidx("da_fb_src"), _lidx("da_fb_tgt"), _fvec("da_fb_w")
        self.da_ppl2_src, self.da_ppl2_tgt, self.da_ppl2_w = _lidx("da_ppl2_src"), _lidx("da_ppl2_tgt"), _fvec("da_ppl2_w")
        self.tyr_src, self.tyr_tgt, self.tyr_w = _lidx("tyr_src"), _lidx("tyr_tgt"), _fvec("tyr_w")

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

        # Brain-compartment DN-DN coordination, AN behavioral-state broadcast & defensive choice ensembles
        self._init_dn_an_defensive_circuits(t)

        self._alloc_state_buffers()
        self.reset_state()

    def _init_dn_an_defensive_circuits(self, t: dict[str, Any]) -> None:
        """Resolve DN-DN lateral shunting, AN behavioral-state broadcast, and defensive action ensembles."""
        dev = self.device
        n = self.num_neurons

        def _resolve_t(*queries: str) -> torch.Tensor:
            parts: list[np.ndarray] = []
            for q in queries:
                arr = self.resolve_indices(q)
                if len(arr) > 0:
                    parts.append(arr)
            if not parts:
                return torch.zeros(0, dtype=torch.long, device=dev)
            return torch.from_numpy(np.unique(np.concatenate(parts))).to(device=dev, dtype=torch.long)

        # 7-channel DN coordination clusters:
        # [BDN2, DNa02, MDN, DNp09_freeze, DNp01_GF, DNp02_04_11, Foxglove_Bluebell]
        bdn2_t = _resolve_t("DNg100", "BDN2")
        if bdn2_t.numel() == 0:
            bdn2_t = _resolve_t("DN_forward")
        dna02_t = _resolve_t("DNa02")
        mdn_t = _resolve_t("MDN")
        dnp09_t = _resolve_t("DN_freeze", "DNp09")
        gf_t = _resolve_t("DNp01_GF", "DNp01")
        long_esc_t = _resolve_t("DNp02_04_11", "DNp02", "DNp04", "DNp11", "DNp06")
        fg_bb_t = _resolve_t("DN_Foxglove", "DN_Bluebell", "GNG458", "CB0890", "DNg60")
        self._dn_coord_idx_list: tuple[torch.Tensor, ...] = (
            bdn2_t,
            dna02_t,
            mdn_t,
            dnp09_t,
            gf_t,
            long_esc_t,
            fg_bb_t,
        )
        self._dnp09_idx_t: torch.Tensor = dnp09_t
        self._gf_idx_t: torch.Tensor = gf_t
        self._lc6_long_idx_t: torch.Tensor = long_esc_t

        # 5-channel AN behavioral-state ensembles:
        # [AN_loco, AN_flight, AN_groom, AN_reaff, AN_Brake]
        an_loco_t = _resolve_t("AN_loco", "AN08B026")
        an_flight_t = _resolve_t("AN_flight", "AN19B019")
        an_groom_t = _resolve_t("AN_groom", "AN17A076")
        an_reaff_t = _resolve_t("AN_reaff", "AN06B009")
        an_brake_t = _resolve_t("AN_Brake", "AN19A018")
        self._an_state_idx_list: tuple[torch.Tensor, ...] = (
            an_loco_t,
            an_flight_t,
            an_groom_t,
            an_reaff_t,
            an_brake_t,
        )

        # Compact COO of authentic EM GABA/GluCl edges from brain Walk-OFF / DN-competition hubs
        # (Foxglove, Bluebell, DNge046, DNg108, GNG013) onto competing DNs (Braun & Ramdya 2024; Sapkal 2024)
        walkoff_np = np.unique(
            np.concatenate(
                [
                    arr
                    for arr in (
                        self.resolve_indices("DN_Foxglove"),
                        self.resolve_indices("DN_Bluebell"),
                        self.resolve_indices("GNG458"),
                        self.resolve_indices("DNg60"),
                        self.resolve_indices("DNge046"),
                        self.resolve_indices("DNg108"),
                        self.resolve_indices("GNG013"),
                    )
                    if len(arr) > 0
                ]
            )
            if True
            else [np.zeros(0, dtype=np.int64)]
        ) if any(
            len(self.resolve_indices(q)) > 0
            for q in ("DN_Foxglove", "DN_Bluebell", "GNG458", "DNg60", "DNge046", "DNg108", "GNG013")
        ) else np.zeros(0, dtype=np.int64)

        dn_np = np.asarray(t.get("idx_DN", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        if len(walkoff_np) > 0 and len(dn_np) > 0:
            wo_mask = np.zeros(n, dtype=bool)
            wo_mask[walkoff_np] = True
            indptr = np.asarray(t["w_tri_indptr"], dtype=np.int64)
            indices = np.asarray(t["w_tri_indices"], dtype=np.int64)
            data = np.asarray(t["w_tri_data"], dtype=np.float32)
            pre_l: list[np.ndarray] = []
            post_l: list[np.ndarray] = []
            w_l: list[np.ndarray] = []
            for blk in (1, 2):
                off = blk * n
                for post_i in dn_np:
                    if wo_mask[post_i]:
                        continue
                    s = int(indptr[off + post_i])
                    e = int(indptr[off + post_i + 1])
                    if e <= s:
                        continue
                    row_pre = indices[s:e] % n
                    hit = wo_mask[row_pre]
                    if np.any(hit):
                        pre_l.append(row_pre[hit].astype(np.int64))
                        post_l.append(np.full(int(np.sum(hit)), int(post_i), dtype=np.int64))
                        w_l.append(data[s:e][hit].astype(np.float32))
            if pre_l:
                all_pre = np.concatenate(pre_l)
                all_post = np.concatenate(post_l)
                all_w = np.concatenate(w_l)
                uniq_post, post_loc = np.unique(all_post, return_inverse=True)
                self._dn_lat_pre = torch.from_numpy(all_pre).to(device=dev, dtype=torch.long)
                self._dn_lat_post_loc = torch.from_numpy(post_loc.astype(np.int64)).to(device=dev, dtype=torch.long)
                self._dn_lat_tgt_global = torch.from_numpy(uniq_post.astype(np.int64)).to(device=dev, dtype=torch.long)
                self._dn_lat_w = torch.from_numpy(all_w).to(device=dev, dtype=torch.float32)
                self._dn_lat_gld_tgt = self.g_ld.squeeze(1).index_select(0, self._dn_lat_tgt_global).clone()
            else:
                self._dn_lat_pre = torch.zeros(0, dtype=torch.long, device=dev)
                self._dn_lat_post_loc = torch.zeros(0, dtype=torch.long, device=dev)
                self._dn_lat_tgt_global = torch.zeros(0, dtype=torch.long, device=dev)
                self._dn_lat_w = torch.zeros(0, dtype=torch.float32, device=dev)
                self._dn_lat_gld_tgt = torch.zeros(0, dtype=torch.float32, device=dev)
        else:
            self._dn_lat_pre = torch.zeros(0, dtype=torch.long, device=dev)
            self._dn_lat_post_loc = torch.zeros(0, dtype=torch.long, device=dev)
            self._dn_lat_tgt_global = torch.zeros(0, dtype=torch.long, device=dev)
            self._dn_lat_w = torch.zeros(0, dtype=torch.float32, device=dev)
            self._dn_lat_gld_tgt = torch.zeros(0, dtype=torch.float32, device=dev)

        # AN-recipient LAL / CX velocity-integration neurons for locomotor state broadcast
        lal_cx_np = np.array(
            [
                i
                for i, ct in enumerate(self.cell_types)
                if ct.startswith(("LAL", "LNO", "PFN", "PFL"))
            ],
            dtype=np.int64,
        )
        self._an_lal_cx_tgt: torch.Tensor = torch.from_numpy(lal_cx_np).to(device=dev, dtype=torch.long)

        # Exponential smoothing decays for DN/AN/defensive/lateral-shunt GPU traces
        self._q_dn_coord: float = math.exp(-self.dt_ms / 35.0)
        self._q_an_state: float = math.exp(-self.dt_ms / 45.0)
        self._q_def_state: float = math.exp(-self.dt_ms / 25.0)
        self._q_dn_lat_girk: float = math.exp(-self.dt_ms / 22.0)

    def _rebuild_nmda_csr(self, t: Mapping[str, Any]) -> None:
        """Build/refresh trunk-mode dual-source `w_nmda_gpu` CSR and `_g_nmda_cap` from table dict `t`."""
        n = self.num_neurons
        d_bins = self.n_delay_bins
        dev = self.device
        tau_nmda_ms = float(self.params.get("tau_nmda_ms", 35.0))
        tau_ach_ms = max(1e-6, float(self.params.get("tau_ach_ms", 2.5)))
        w_vals_live = (
            self.w_tri_gpu.values().detach().cpu().numpy().astype(np.float32, copy=False)
            if hasattr(self, "w_tri_gpu") and isinstance(self.w_tri_gpu, torch.Tensor)
            else np.asarray(t["w_tri_data"], dtype=np.float32)
        )
        cap_new = float(self.params.get("nmda_cap_rel", 2.2)) * (self.g_ld + self.g_c)
        if hasattr(self, "_g_nmda_cap") and self._g_nmda_cap.shape == cap_new.shape:
            self._g_nmda_cap.copy_(cap_new)
        else:
            self._g_nmda_cap = cap_new
        f_eglu_np = t.get("f_eglu", np.zeros(n, dtype=np.float32)).astype(np.float32)
        scale_glucl_np = t.get("scale_glucl", np.ones(n, dtype=np.float32)).astype(np.float32)
        alpha_nmda_raw = t.get("alpha_nmda", np.zeros(n, dtype=np.float32)).astype(np.float32)
        dnr12_mask = compute_dnr1_dnr2_mask(
            self.cell_types,
            superclasses=self.superclasses,
            flywire_types=getattr(self, "flywire_types", None),
        )
        alpha_nmda_np = np.where(dnr12_mask, alpha_nmda_raw, 0.0).astype(np.float32)
        if hasattr(self, "alpha_nmda") and self.alpha_nmda.shape == (n, 1):
            self.alpha_nmda.copy_(torch.from_numpy(alpha_nmda_np).to(device=dev, dtype=torch.float32).unsqueeze(1))
        is_glu_pre_np = t.get("is_glu_pre", (t["nt_code"] == 3).astype(np.uint8)).astype(bool)
        tau_ratio_nmda = tau_nmda_ms / tau_ach_ms
        nmda_r_parts: list[np.ndarray] = []
        nmda_c_parts: list[np.ndarray] = []
        nmda_v_parts: list[np.ndarray] = []
        # Source A: Block 0 excitatory glutamate (e.g. Dm8 -> Tm5c)
        indptr_b0 = t["w_tri_indptr"][: n + 1]
        nnz_b0 = int(indptr_b0[-1])
        if nnz_b0 > 0:
            b0_rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr_b0))
            b0_cols = t["w_tri_indices"][:nnz_b0].astype(np.int32)
            b0_vals = w_vals_live[:nnz_b0]
            b0_pre = b0_cols % n
            m_nmda_b0 = is_glu_pre_np[b0_pre] & (f_eglu_np[b0_rows] > 1e-3) & (alpha_nmda_np[b0_rows] > 1e-4)
            if np.any(m_nmda_b0):
                nr0 = b0_rows[m_nmda_b0]
                fe_p = np.maximum(f_eglu_np[nr0], 0.20)
                nmda_r_parts.append(nr0)
                nmda_c_parts.append(b0_cols[m_nmda_b0])
                nmda_v_parts.append((b0_vals[m_nmda_b0] * alpha_nmda_np[nr0] / (fe_p * tau_ratio_nmda)).astype(np.float32))
        # Source B: Block 2 central GluCla + dNR1/dNR2 co-expression (KC, DAN, associative CX, pC1, DN)
        # Keep Block 2 GluCla intact; do NOT inflate by 1/0.20 f_eglu floor.
        indptr_b2 = t["w_tri_indptr"][2 * n : 3 * n + 1]
        b2_off = int(indptr_b2[0])
        b2_end = int(indptr_b2[-1])
        if b2_end > b2_off:
            b2_rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr_b2))
            b2_cols = t["w_tri_indices"][b2_off:b2_end].astype(np.int32)
            b2_vals = w_vals_live[b2_off:b2_end]
            b2_pre = b2_cols % n
            m_nmda_b2 = is_glu_pre_np[b2_pre] & (f_eglu_np[b2_rows] <= 1e-3) & (alpha_nmda_np[b2_rows] > 1e-4)
            if np.any(m_nmda_b2):
                nr2 = b2_rows[m_nmda_b2]
                sg_p = np.maximum(scale_glucl_np[nr2], 0.50)
                nmda_r_parts.append(nr2)
                nmda_c_parts.append(b2_cols[m_nmda_b2])
                nmda_v_parts.append((b2_vals[m_nmda_b2] * alpha_nmda_np[nr2] / (sg_p * tau_ratio_nmda)).astype(np.float32))
        if nmda_r_parts:
            from scipy import sparse as _sp
            nr = np.concatenate(nmda_r_parts)
            nc_col = np.concatenate(nmda_c_parts)
            nv = np.concatenate(nmda_v_parts)
            w_nmda_csr = _sp.csr_matrix((nv, (nr, nc_col)), shape=(n, d_bins * n), dtype=np.float32)
            w_nmda_csr.sort_indices()
            w_nmda_csr.sum_duplicates()
            self.w_nmda_gpu = torch.sparse_csr_tensor(
                torch.from_numpy(w_nmda_csr.indptr.astype(np.int32)).to(device=dev, dtype=torch.int32),
                torch.from_numpy(w_nmda_csr.indices.astype(np.int32)).to(device=dev, dtype=torch.int32),
                torch.from_numpy(w_nmda_csr.data.astype(np.float32)).to(device=dev, dtype=torch.float32),
                size=(n, d_bins * n),
                device=dev,
            )
            self._has_nmda_csr = True
        else:
            self.w_nmda_gpu = torch.sparse_csr_tensor(
                torch.zeros(n + 1, dtype=torch.int32, device=dev),
                torch.zeros(0, dtype=torch.int32, device=dev),
                torch.zeros(0, dtype=torch.float32, device=dev),
                size=(n, d_bins * n),
                device=dev,
            )
            self._has_nmda_csr = False

    def _recompute_kinetic_decays(self) -> None:
        """Compute all exponential decay scalars/vectors scaled by ectotherm `q10_kin`."""
        dt_eff = self.dt_ms * self.q10_kin
        p = self.params
        self.q_ach = math.exp(-dt_eff / float(p["tau_ach_ms"]))
        self.q_ach_fast = math.exp(-dt_eff / float(p.get("tau_ach_fast_ms", 2.0)))
        self.q_ach_slow = math.exp(-dt_eff / float(p.get("tau_ach_slow_ms", 8.5)))
        self.gamma_ach_fast = (1.0 - self.q_ach_fast) / max(1e-9, 1.0 - self.q_ach)
        self.gamma_ach_slow = (1.0 - self.q_ach_slow) / max(1e-9, 1.0 - self.q_ach)
        self.gamma_fs = (1.0 - self.q_ach_slow) / max(1e-9, 1.0 - self.q_ach_fast)
        self.q_gaba = math.exp(-dt_eff / float(p["tau_gaba_ms"]))
        self.q_gaba_vec.copy_(torch.exp(-dt_eff / self.tau_gaba_vec))
        self.q_ort = math.exp(-dt_eff / float(p.get("tau_ort_ms", 1.6)))
        self.ort_charge_ratio = (1.0 - self.q_ort) / max(1e-9, 1.0 - self.q_gaba)
        self.q_glucl = math.exp(-dt_eff / float(p["tau_glucl_ms"]))
        self.q_nmda = math.exp(-dt_eff / float(p.get("tau_nmda_ms", 35.0)))

        self.q_ma = math.exp(-dt_eff / float(p["tau_ma_ms"]))
        self.q_ha = math.exp(-dt_eff / float(p["tau_ha_ms"]))
        self.q_shab = math.exp(-dt_eff / float(p["tau_shab_ms"]))
        self.q_nap = math.exp(-dt_eff / float(p["tau_nap_ms"]))
        self.q_nar = math.exp(-dt_eff / 1.8)
        self.q_cat_m = math.exp(-dt_eff / float(p["tau_cat_m_ms"]))
        self.q_cat_h = math.exp(-dt_eff / float(p["tau_cat_h_ms"]))
        self.q_cal = math.exp(-dt_eff / float(p["tau_cal_ms"]))
        self.q_cal_cdi = math.exp(-dt_eff / float(p.get("tau_cal_cdi_ms", 260.0)))
        self.q_ca_i = math.exp(-dt_eff / float(p["tau_ca_i_ms"]))
        self.q_ih = math.exp(-dt_eff / float(p["tau_ih_ms"]))
        self.q_shk_m = math.exp(-dt_eff / float(p.get("tau_shk_m_ms", 0.45)))
        self.q_shk_h = math.exp(-dt_eff / float(p.get("tau_shk_h_ms", 4.5)))
        self.q_bk = math.exp(-dt_eff / float(p["tau_bk_ms"]))
        self.q_dsk = math.exp(-dt_eff / float(p["tau_dsk_ms"]))
        self.q_kcnq = math.exp(-dt_eff / float(p["tau_kcnq_ms"]))
        self._q_dsk_vec.copy_(torch.exp(-dt_eff / self._tau_dsk_vec.clamp_min(1.0)))
        self._q_kcnq_vec.copy_(torch.exp(-dt_eff / self._tau_kcnq_vec.clamp_min(1.0)))

        # Atpalpha Na+/K+-ATPase has Q10 ~ 2.6 (steeper than passive ion channels; Robertson & Money 2012)
        q10_pump = 2.6 ** ((self.body_temp_c - float(p.get("temp_ref_c", 23.0))) / 10.0)
        self.q_na_pump = math.exp(-(self.dt_ms * q10_pump) / float(p["tau_na_pump_ms"]))
        self.q_kcc = math.exp(-(self.dt_ms * q10_pump) / float(p["tau_kcc_ms"]))

        self.q_gabab_on = math.exp(-dt_eff / float(p["tau_gabab_on_ms"]))
        self.q_gabab_off = math.exp(-dt_eff / float(p["tau_gabab_off_ms"]))
        self.q_mglura = math.exp(-dt_eff / float(p["tau_mglura_ms"]))
        self.q_machra = math.exp(-dt_eff / float(p["tau_machra_ms"]))
        self.q_machrb = math.exp(-dt_eff / float(p["tau_machrb_ms"]))
        self.q_epg_rate = math.exp(-self.dt_ms / 25.0)

        self.q_oa_vuma1 = math.exp(-dt_eff / float(p["tau_oa_vuma1_ms"]))
        self.q_oa_optic = math.exp(-dt_eff / float(p["tau_oa_optic_ms"]))
        self.q_5ht_al = math.exp(-dt_eff / float(p["tau_5ht_al_ms"]))
        self.q_5ht_cx = math.exp(-dt_eff / float(p["tau_5ht_cx_ms"]))
        self.q_da_cx = math.exp(-dt_eff / float(p["tau_da_cx_ms"]))
        self.q_da_fb = math.exp(-dt_eff / float(p.get("tau_da_fb_ms", 450.0)))
        self.q_da_ppl2 = math.exp(-dt_eff / float(p["tau_da_ppl2_ms"]))
        self.q_tyr = math.exp(-dt_eff / float(p.get("tau_tyr_ms", 400.0)))

        self.q_rec_stp.copy_(torch.exp(-dt_eff / self._tau_rec_base))
        self.q_fac_stp.copy_(
            torch.where(
                self.has_fac_stp,
                torch.exp(-dt_eff / torch.clamp(self._tau_fac_base, min=1.0)),
                torch.zeros_like(self._tau_fac_base),
            )
        )
        self._q_dn_lat_girk = math.exp(-dt_eff / 22.0)
        if hasattr(self, "ou_drift_e") and hasattr(self, "g_ld"):
            self.q_bg = math.exp(-dt_eff / float(p["tau_bg_ms"]))
            ou_s = self.ou_noise_scale if self.enable_ou_noise else 0.0
            ou_diff = math.sqrt(max(0.0, 1.0 - self.q_bg * self.q_bg))
            self.ou_drift_e.copy_(self.g_ld * (float(p["ou_mu_e_rel"]) * (1.0 - self.q_bg) * ou_s))
            self.ou_std_e.copy_(self.g_ld * (float(p["ou_sigma_e_rel"]) * ou_diff * ou_s))
            self.ou_drift_i.copy_(self.g_ld * (float(p["ou_mu_i_rel"]) * (1.0 - self.q_bg) * ou_s))
            self.ou_std_i.copy_(self.g_ld * (float(p["ou_sigma_i_rel"]) * ou_diff * ou_s))
        self.nernst_rtf = 25.52 * ((273.15 + self.body_temp_c) / 296.15)

    def set_body_temperature_c(
        self,
        temp_c: float,
        *,
        force: bool = False,
        hysteresis_c: float = 0.05,
    ) -> None:
        """Update ectotherm body temperature (`Q10 ~ 2.2` channel/synapse kinetics, `Q10 ~ 2.6` Na+/K+ pump)."""
        t_clamped = max(0.0, min(45.0, float(temp_c)))
        if (not force) and abs(t_clamped - self.body_temp_c) < float(hysteresis_c):
            return
        self.body_temp_c = t_clamped
        t_ref = float(self.params.get("temp_ref_c", 23.0))
        self.q10_kin = float(2.2 ** ((t_clamped - t_ref) / 10.0))
        self._recompute_kinetic_decays()
        if hasattr(self, "_cg_map"):
            self._cg_map.clear()

    def set_chill_coma_paralysis(self, level: float) -> None:
        """Set reversible chill-coma neuromuscular paralysis level in `[0.0, 1.0]` (`0.0` = normal)."""
        self.chill_coma_paralysis = max(0.0, min(1.0, float(level)))

    def set_locomotor_speed_mm_s(self, speed_mm_s: float) -> None:
        """Set internal locomotor walking speed (mm/s) gating `DNp09` freezing vs escape (Zacarias 2018)."""
        val = float(speed_mm_s)
        self._locomotor_speed_mm_s = max(0.0, val) if math.isfinite(val) else 0.0

    @property
    def locomotor_speed_mm_s(self) -> float:
        return float(self._locomotor_speed_mm_s)

    @property
    def defensive_choice(self) -> str:
        """Current defensive action-selection state: `'idle' | 'freeze' | 'long_takeoff' | 'short_takeoff'`."""
        gf_r, long_r, frz_r = self.defensive_state.detach().cpu().tolist()
        if max(gf_r, long_r, frz_r) < 5.0:
            return "idle"
        if gf_r >= 12.0 and gf_r >= 0.80 * long_r and gf_r >= 0.80 * frz_r:
            return "short_takeoff"
        if frz_r >= long_r and frz_r >= gf_r:
            return "freeze"
        if long_r >= gf_r:
            return "long_takeoff"
        return "short_takeoff"

    def _alloc_state_buffers(self) -> None:
        n = self.num_neurons
        d_bins = self.n_delay_bins
        dev = self.device

        self._v_d = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self._v_s = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self._v_soma = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.v_dend_mV = self._v_d.squeeze(1)
        self.v_siz_mV = self._v_s.squeeze(1)
        self.v_soma_mV = self._v_soma.squeeze(1)

        self.m_a = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.h_a = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.m_shab = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.m_nap = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.m_cat = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.h_cat = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.m_cal = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.h_cal = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.r_ih = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.m_shk = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.h_shk = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.g_nar = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self.ca_i = torch.full((n, 1), self.ca_i_rest, dtype=torch.float32, device=dev)
        self.na_i = torch.full((n, 1), self.na_i_rest, dtype=torch.float32, device=dev)
        self.cl_i = torch.full((n, 1), self.cl_i_rest, dtype=torch.float32, device=dev)
        self.k_ext_neuron_mM = torch.full((n, 1), 4.5, dtype=torch.float32, device=dev)
        self.e_gaba_vec = torch.full((n, 1), self.e_gaba, dtype=torch.float32, device=dev)
        self.e_glucl_vec = torch.full((n, 1), self.e_glucl, dtype=torch.float32, device=dev)

        self.g_bk = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_dsk = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_kcnq = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.ref = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self.g_ach = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_ach_fast = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_ach_slow = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_gaba = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_glucl = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_ort = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_nmda = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.nmda_unblock = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        # Trunk-only external conductance traces used when MultiBranchDendriticTree handles branch synapses
        self.g_ach_ext = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_gaba_ext = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_glucl_ext = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        # Slow metabotropic fast-NT receptor traces (GABA_B, DmGluRA, mAChR-A)
        self.r_gabab_on = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.r_gabab = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.r_mglura = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.r_machra = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self.ge_bg = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.gi_bg = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._xi_e = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self._xi_i = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self._z_q = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self._zeros_n = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._zero_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        # External input staging buffers (cleared at end of each `step_1ms`)
        self._ext_ge = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_gi = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_g_glucl = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_i_d_pA = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_i_s_pA = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_i_soma_pA = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._has_ext_input = False

        # Direct ohmic optogenetic conductance staging (zero synaptic lag, immune to mecamylamine/picrotoxin!)
        self._ext_g_opto = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_i_opto_rev = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_g_opto_cl = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._has_ext_opto = False
        # Presynaptic vesicular transmission block staging (Shibire shi^ts1; spares somatic/axonal APs)
        self._ext_presyn_avail = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self._has_ext_presyn_block = False

        # MultiBranchDendriticTree Schur-complement staging buffers
        self._tree_active_this_step = False
        self._tree_g_eff = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tree_i_rev = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tree_i_nmda_pA = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tree_ca_branch_mean = torch.full((n, 1), self.ca_i_rest, dtype=torch.float32, device=dev)
        self._tree_d_ach = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tree_d_gaba = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tree_d_glucl = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self.sp_stack = torch.zeros((d_bins * n, 1), dtype=torch.float32, device=dev)
        self._sp_stack_tmp = (
            torch.empty(((d_bins - 1) * n, 1), dtype=torch.float32, device=dev)
            if d_bins > 1
            else torch.empty((0, 1), dtype=torch.float32, device=dev)
        )
        self._last_spikes_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._graded_release_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.last_spikes = self._last_spikes_col.squeeze(1)
        self.graded_release = self._graded_release_col.squeeze(1)

        self.x_stp = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.u_stp = self.u_stp_0.clone()
        self.gk_machrb = torch.zeros((self.n_kc, 1), dtype=torch.float32, device=dev)
        self._epg_trace = torch.zeros(self._epg_idx_t.numel(), dtype=torch.float32, device=dev)

        # Scratch buffers (`_gk_extra` accepts external K+ modulations e.g. Dop2R/Sandman/K_ATP)
        self._ge_mod = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._gk_extra = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._gk_extra_ext = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._has_gk_ext = False
        self._gk_dend_mod = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._axo_presyn_gate = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self._feco_hook_efference_shunt = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        # Pumilio -> Para, Pasilla Exon-K/L splicing & Cdk5 distal SIZ g_c intrinsic homeostatic plasticity state
        self.r_homeo_hz = self.homeo_target_hz.clone()
        self.s_para = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.s_siz = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.s_exon_l = self._s_exon_l_base.clone()
        self._homeo_sp_acc = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._op_vth_shift = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._homeo_step_mod: int = 0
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
        self.c_da_fb = torch.zeros(1, dtype=torch.float32, device=dev)
        self.c_da_ppl2 = torch.zeros(1, dtype=torch.float32, device=dev)
        self.c_tyr = torch.zeros(1, dtype=torch.float32, device=dev)
        self.oa_optic_gain = torch.ones(1, dtype=torch.float32, device=dev)

        # GPU-resident DN coordination, AN state-broadcast, defensive choice & DN lateral shunting buffers
        self.dn_coord_rates = torch.zeros(7, dtype=torch.float32, device=dev)
        self.an_state_rates = torch.zeros(5, dtype=torch.float32, device=dev)
        self.an_broadcast_gains = torch.zeros(4, dtype=torch.float32, device=dev)
        self.defensive_state = torch.zeros(3, dtype=torch.float32, device=dev)
        self._dn_lat_girk = torch.zeros(int(self._dn_lat_tgt_global.numel()), dtype=torch.float32, device=dev)

        self.sp_cnt = torch.zeros((n, 1), dtype=torch.int32, device=dev)
        self.sim_time_ms: float = 0.0

        # Win32-safe CUDA Graph state (RNG drawn outside graph; dynamic drugs/bath modulators via GPU scalars)
        self.use_cuda_graph: bool = self.device.type == "cuda"
        self._cg_map: dict[tuple[bool, bool, bool], torch.cuda.CUDAGraph] = {}
        self._cg_failed: bool = False
        self._cg_scalars: torch.Tensor = torch.zeros(7, dtype=torch.float32, device=dev)
        self._cg_scalars_cpu: torch.Tensor = (
            torch.zeros(7, dtype=torch.float32, pin_memory=True)
            if dev.type == "cuda"
            else torch.zeros(7, dtype=torch.float32)
        )
        r_init_chk = torch.where(
            self.is_graded_bool,
            self.grade_gain * (torch.sigmoid((self.e_l - self.grade_v_half) * self.grade_inv_k) - self.grade_r_rest).clamp_min(0.0),
            torch.zeros_like(self.e_l),
        )
        self._has_resting_graded = bool(float(r_init_chk.max().item()) > 0.0)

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
        elif s in ("M", "MID", "MIDLINE"):
            s = "M"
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

            if q_low in _CANONICAL_GROUP_MAP:
                key = f"idx_{_CANONICAL_GROUP_MAP[q_low]}"
                if key in self.tables_np:
                    res = self.tables_np[key].astype(np.int64, copy=True)

            if res is None and f"idx_{q_strip}" in self.tables_np:
                res = self.tables_np[f"idx_{q_strip}"].astype(np.int64, copy=True)

            if res is None and q_strip in self._type_to_idx:
                res = np.array(self._type_to_idx[q_strip], dtype=np.int64)
            if res is None and q_low in self._type_lower_to_idx:
                res = np.array(self._type_lower_to_idx[q_low], dtype=np.int64)

            if res is None:
                sc_arr = self.tables_np["superclasses"]
                m_sc = np.where(sc_arr == q_strip)[0]
                if len(m_sc) > 0:
                    res = m_sc.astype(np.int64)

            if res is None:
                pref = [
                    i for i, (ct, fw, mt) in enumerate(zip(self.cell_types, self._flywire_types, self._manc_types))
                    if ct.lower().startswith(q_low) or fw.lower().startswith(q_low) or mt.lower().startswith(q_low)
                ]
                if pref:
                    res = np.array(pref, dtype=np.int64)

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

        if isinstance(query, np.ndarray) and np.issubdtype(query.dtype, np.integer):
            q_flat = query.ravel()
            if len(q_flat) == 0:
                return np.zeros(0, dtype=np.int64)
            mapped = [self._bid_to_idx[int(b)] for b in q_flat if int(b) in self._bid_to_idx]
            if len(mapped) == len(q_flat):
                return np.unique(self._filter_side(np.array(mapped, dtype=np.int64), side))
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
    # External Sensory / Optogenetic Input Staging & Plastic CSR Sync API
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
        g_k_nS: float | np.ndarray | torch.Tensor | None = None,
        g_glucl_nS: float | np.ndarray | torch.Tensor | None = None,
    ) -> None:
        """Accumulate external excitatory, Cl- inhibitory, GluCla, or K+ conductance (nS) for the next 1 ms step."""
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
        if g_glucl_nS is not None:
            v = self._to_val_tensor(g_glucl_nS, k).clamp_min(0.0).unsqueeze(1)
            self._ext_g_glucl.index_add_(0, idx_t, v)
            self._has_ext_input = True
        if g_k_nS is not None:
            v = self._to_val_tensor(g_k_nS, k).clamp_min(0.0).unsqueeze(1)
            self._gk_extra_ext.index_add_(0, idx_t, v)
            self._has_gk_ext = True

    @torch.no_grad()
    def add_external_ohmic_conductance(
        self,
        indices: Any,
        g_nS: float | np.ndarray | torch.Tensor,
        e_rev_mV: float | np.ndarray | torch.Tensor,
        *,
        is_cl: bool = False,
    ) -> None:
        """Stage direct ohmic conductance `g_nS` at reversal `e_rev_mV` (zero synaptic filter lag, drug-immune).

        Used by biophysical microbial opsins (`CsChrimson`, `ChR2`, `ReaChR`, `GtACR1`/`GtACR2`, `Kir2.1`)
        so opsin photocycle kinetics are neither smeared by synaptic decay nor blocked by `mecamylamine`/`picrotoxin`.
        """
        idx_t = self._to_index_tensor(indices)
        k = int(idx_t.numel())
        if k == 0:
            return
        g_t = self._to_val_tensor(g_nS, k).clamp_min(0.0).unsqueeze(1)
        if isinstance(e_rev_mV, torch.Tensor) and e_rev_mV.numel() == self.num_neurons and k != self.num_neurons:
            e_t = e_rev_mV.reshape(-1).to(device=self.device, dtype=torch.float32).index_select(0, idx_t).unsqueeze(1)
        else:
            e_t = self._to_val_tensor(e_rev_mV, k).unsqueeze(1)
        self._ext_g_opto.index_add_(0, idx_t, g_t)
        self._ext_i_opto_rev.index_add_(0, idx_t, g_t * e_t)
        if is_cl:
            self._ext_g_opto_cl.index_add_(0, idx_t, g_t)
        self._has_ext_opto = True

    @torch.no_grad()
    def add_external_presyn_block(
        self,
        indices: Any,
        block_frac: float | np.ndarray | torch.Tensor,
    ) -> None:
        """Stage presynaptic vesicular release blockade `block_frac in [0, 1]` (e.g. `shi^ts1` dynamin block).

        Leaves somatic/axonal spike initiation intact (`last_spikes` still fires) while gating
        outgoing chemical neurotransmitter release `a_eff` into `sp_stack[:n]`.
        """
        idx_t = self._to_index_tensor(indices)
        k = int(idx_t.numel())
        if k == 0:
            return
        avail = (1.0 - self._to_val_tensor(block_frac, k).clamp(0.0, 1.0)).unsqueeze(1)
        self._ext_presyn_avail.scatter_reduce_(0, idx_t.unsqueeze(1), avail, reduce="amin", include_self=True)
        self._has_ext_presyn_block = True

    def presyn_gated_spikes_1d(self) -> torch.Tensor:
        """Return 1D spikes attenuated by any staged presynaptic vesicular blockade (e.g. `shi^ts1`)."""
        if self._has_ext_presyn_block:
            return self.last_spikes * self._ext_presyn_avail.squeeze(1)
        return self.last_spikes

    @torch.no_grad()
    def add_global_current_pA(
        self,
        i_col: torch.Tensor,
        *,
        includes_ek_leak: bool = True,
    ) -> None:
        """Fast full-N mask-multiply current injection (eliminates 164k atomic `index_add_` from glia)."""
        col = i_col.to(device=self.device, dtype=torch.float32).reshape(self.num_neurons, 1)
        self._ext_i_d_pA.addcmul_(col, self._auto_dend_mask)
        self._ext_i_s_pA.addcmul_(col, self._auto_siz_mask)
        self._has_ext_input = True
        if includes_ek_leak:
            self._glia_injected_ek_leak = True

    @torch.no_grad()
    def add_external_current_pA(
        self,
        indices: Any,
        current_pA: float | np.ndarray | torch.Tensor,
        *,
        site: str = "auto",
    ) -> None:
        """Accumulate external current injection (pA) for the next 1 ms step.

        `site`:
          - `"soma"`: injects into passive cell body `_v_soma` (real patch-clamp pipette -> `g_cbf` -> `_v_d`)
          - `"dend"`: injects into primary dendritic trunk `_v_d`
          - `"siz"`: injects into compact distal Spike Initiation Zone `_v_s`
          - `"auto"` (default): dendrite for graded cells, dendritic/SIZ split for spiking cells
        """
        idx_t = self._to_index_tensor(indices)
        k = int(idx_t.numel())
        if k == 0:
            return
        v = self._to_val_tensor(current_pA, k).unsqueeze(1)
        st = site.strip().lower()
        if st == "soma":
            self._ext_i_soma_pA.index_add_(0, idx_t, v)
        elif st == "dend":
            self._ext_i_d_pA.index_add_(0, idx_t, v)
        elif st == "siz":
            self._ext_i_s_pA.index_add_(0, idx_t, v)
        else:
            if k == self.num_neurons:
                # Full-N auto injection from GliaMetabolismSleepEngine (fast path + marks [K+]_o leak applied!)
                self._ext_i_d_pA.addcmul_(v, self._auto_dend_mask)
                self._ext_i_s_pA.addcmul_(v, self._auto_siz_mask)
                self._glia_injected_ek_leak = True
            else:
                is_gr = self.is_graded_bool.index_select(0, idx_t)
                self._ext_i_d_pA.index_add_(0, idx_t, torch.where(is_gr, v, 0.65 * v))
                self._ext_i_s_pA.index_add_(0, idx_t, torch.where(is_gr, torch.zeros_like(v), 0.35 * v))
        self._has_ext_input = True

    @torch.no_grad()
    def update_w_tri_values(self, csr_pos: torch.Tensor, new_vals: torch.Tensor) -> None:
        """Update `w_tri_gpu` values in-place and synchronize attached `MultiBranchDendriticTree`."""
        if csr_pos.numel() == 0:
            return
        self.w_tri_gpu.values().index_copy_(0, csr_pos, new_vals)
        if self._dendrite_tree is not None:
            self._dendrite_tree.sync_plastic_weights(csr_pos, new_vals)

    @torch.no_grad()
    def apply_kc_mbon_multipliers(self, mult_e: torch.Tensor) -> None:
        """In-place update of all plastic `KC -> MBON` cholinergic CSR weights (+ 3D dendrite sync)."""
        if self.km_csr_pos.numel() > 0:
            self.update_w_tri_values(self.km_csr_pos, self.km_orig_w * mult_e)

    # -----------------------------------------------------------------------
    # Core 1.0 ms Unipolar 3-Compartment Biophysical Stepper
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def reset_state(
        self,
        seed: int | None = None,
        *,
        reseed_rng: bool = True,
        reset_homeostasis: bool = True,
    ) -> None:
        if seed is not None:
            self.seed = int(seed)
            self.gen.manual_seed(self.seed)
        elif reseed_rng:
            self.gen.manual_seed(self.seed)

        self._v_d.copy_(self.e_l)
        self._v_s.copy_(self.e_l)
        self._v_soma.copy_(self.e_l)

        self.m_a.copy_(torch.sigmoid((self.e_l - self.shal_v_half_m) * self.shal_inv_k_m))
        self.h_a.copy_(torch.sigmoid(-(self.e_l - self.shal_v_half_h) * self.shal_inv_k_h))
        self.m_shab.copy_(torch.sigmoid((self.e_l - self.shab_v_half) * self.shab_inv_k))
        self.m_nap.copy_(torch.sigmoid((self.e_l - self.nap_v_half_vec) * self.nap_inv_k))
        self.m_cat.copy_(torch.sigmoid((self.e_l - self.cat_v_half_m) * self.cat_inv_k_m))
        self.h_cat.copy_(torch.sigmoid(-(self.e_l - self.cat_v_half_h) * self.cat_inv_k_h))
        self.m_cal.copy_(torch.sigmoid((self.e_l - self.cal_v_half) * self.cal_inv_k))
        self.h_cal.fill_(self.cal_cdi_k / (self.cal_cdi_k + self.ca_i_rest))
        self.r_ih.copy_(torch.sigmoid(-(self.e_l - self.ih_v_half) * self.ih_inv_k))
        self.ih_v_half_vec.fill_(self.ih_v_half)
        self.m_shk.copy_(torch.sigmoid((self.e_l - self.shk_v_half_m) * self.shk_inv_k_m))
        self.h_shk.copy_(
            self.shk_h_floor + (1.0 - self.shk_h_floor) * torch.sigmoid(-(self.e_l - self.shk_v_half_h) * self.shk_inv_k_h)
        )
        self.g_nar.zero_()

        self.ca_i.fill_(self.ca_i_rest)
        self.na_i.fill_(self.na_i_rest)
        self.cl_i.fill_(self.cl_i_rest)
        self.k_ext_neuron_mM.fill_(4.5)
        self.e_gaba_vec.fill_(self.e_gaba)
        self.e_glucl_vec.fill_(self.e_glucl)

        self.g_bk.zero_()
        self.g_dsk.zero_()
        self.g_kcnq.zero_()
        self.ref.zero_()
        self.g_ach.zero_()
        self.g_ach_fast.zero_()
        self.g_ach_slow.zero_()
        self.g_gaba.zero_()
        self.g_glucl.zero_()
        self.g_ort.zero_()
        self.g_nmda.zero_()
        self.nmda_unblock.zero_()
        self.g_ach_ext.zero_()
        self.g_gaba_ext.zero_()
        self.g_glucl_ext.zero_()

        self.r_gabab_on.zero_()
        self.r_gabab.zero_()
        self.r_mglura.zero_()
        self.r_machra.zero_()

        ou_s = self.ou_noise_scale if self.enable_ou_noise else 0.0
        self.ge_bg.copy_(self.g_ld * (float(self.params["ou_mu_e_rel"]) * ou_s))
        self.gi_bg.copy_(self.g_ld * (float(self.params["ou_mu_i_rel"]) * ou_s))

        self._ext_ge.zero_()
        self._ext_gi.zero_()
        self._ext_g_glucl.zero_()
        self._ext_i_d_pA.zero_()
        self._ext_i_s_pA.zero_()
        self._ext_i_soma_pA.zero_()
        self._has_ext_input = False
        self._ext_g_opto.zero_()
        self._ext_i_opto_rev.zero_()
        self._ext_g_opto_cl.zero_()
        self._has_ext_opto = False
        if self._has_ext_presyn_block:
            self._ext_presyn_avail.fill_(1.0)
            self._has_ext_presyn_block = False
        self._ge_mod.zero_()
        self._gk_extra.zero_()
        self._gk_extra_ext.zero_()
        self._has_gk_ext = False
        self._gk_dend_mod.zero_()
        self._axo_presyn_gate.fill_(1.0)
        self._glia_injected_ek_leak = False

        self._tree_active_this_step = False
        self._tree_g_eff.zero_()
        self._tree_i_rev.zero_()
        self._tree_i_nmda_pA.zero_()
        self._tree_ca_branch_mean.fill_(self.ca_i_rest)
        self._tree_d_ach.zero_()
        self._tree_d_gaba.zero_()
        self._tree_d_glucl.zero_()
        self._feco_hook_efference_shunt.zero_()
        self._homeo_sp_acc.zero_()
        self._op_vth_shift.zero_()
        self._homeo_step_mod = 0
        if reset_homeostasis:
            self.r_homeo_hz.copy_(self.homeo_target_hz)
            self.s_para.fill_(1.0)
            self.s_siz.fill_(1.0)
            self.s_exon_l.copy_(self._s_exon_l_base)
        self._apply_siz_homeostasis_scales()

        # Pre-seed resting tonic graded release (L1/L2/L3/Mi9/Dm9 in full_malecns)
        r_init = torch.where(
            self.is_graded_bool,
            self.grade_gain * (torch.sigmoid((self._v_d - self.grade_v_half) * self.grade_inv_k) - self.grade_r_rest).clamp_min(0.0),
            torch.zeros_like(self._v_d),
        )
        self._graded_release_col.copy_(r_init)
        self._last_spikes_col.zero_()
        for b in range(self.n_delay_bins):
            self.sp_stack[b * self.num_neurons : (b + 1) * self.num_neurons].copy_(r_init)
        if self._has_resting_graded:
            tri0 = torch.sparse.mm(self.w_tri_gpu, self.sp_stack)
            n = self.num_neurons
            inv_1_q_ach = 1.0 / max(1e-6, 1.0 - self.q_ach)
            g_ach_ss = tri0[:n] * inv_1_q_ach
            self.g_ach_fast.copy_(g_ach_ss * self.f_ach_fast)
            self.g_ach_slow.copy_(g_ach_ss * self.f_ach_slow)
            self.g_ach.copy_(g_ach_ss)
            if self._has_ort_csr:
                tri_ort0 = torch.sparse.mm(self.w_ort_gpu, self.sp_stack)
                tri_gaba0 = torch.clamp(tri0[n : 2 * n] - tri_ort0, min=0.0)
                self.g_gaba.copy_(tri_gaba0 / torch.clamp(1.0 - self.q_gaba_vec, min=1e-6))
                self.g_ort.copy_((tri_ort0 * self.ort_charge_ratio) / max(1e-6, 1.0 - self.q_ort))
            else:
                self.g_gaba.copy_(tri0[n : 2 * n] / torch.clamp(1.0 - self.q_gaba_vec, min=1e-6))
                self.g_ort.zero_()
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
        self.c_da_fb.zero_()
        self.c_da_ppl2.zero_()
        self.c_tyr.zero_()
        self.oa_optic_gain.fill_(1.0)

        self.dn_coord_rates.zero_()
        self.an_state_rates.zero_()
        self.an_broadcast_gains.zero_()
        self.defensive_state.zero_()
        self._dn_lat_girk.zero_()
        self.chill_coma_paralysis = 0.0
        self._locomotor_speed_mm_s = 0.0
        self.set_body_temperature_c(float(self.params.get("temp_ref_c", 23.0)), force=False, hysteresis_c=1e-5)

        self.sp_cnt.zero_()
        self.sim_time_ms = 0.0

    def _prepare_modulators_and_metabotropic(
        self,
        tri_ach: torch.Tensor,
        tri_gaba: torch.Tensor,
        tri_glucl: torch.Tensor,
    ) -> None:
        """Update slow metabotropic receptors, wireless GPCRs, mAChR-B, and axo-axonic gates."""
        # 1. Slow metabotropic fast-NT receptors (GABA_B-R1/R2, DmGluRA, signed mAChR-A)
        norm_g = 1.0 / torch.clamp(self.g_ld, min=0.1)
        self.r_gabab_on.mul_(self.q_gabab_on).add_(tri_gaba * norm_g, alpha=0.18)
        self.r_gabab.mul_(self.q_gabab_off).add_(self.r_gabab_on, alpha=1.0 - self.q_gabab_off)
        self.r_mglura.mul_(self.q_mglura).add_(tri_glucl * norm_g, alpha=0.06)
        self.r_machra.mul_(self.q_machra).add_(tri_ach * norm_g, alpha=0.05)

        rgb2 = self.r_gabab * self.r_gabab
        gb_kh = float(self.params["gabab_k_half"])
        hill_gabab = rgb2 / (gb_kh * gb_kh + rgb2)
        hill_mglura = self.r_mglura / (0.35 + self.r_mglura)
        hill_machra = self.r_machra / (0.40 + self.r_machra)

        self._ge_mod.copy_(torch.clamp(self.alpha_machra, min=0.0) * 0.22 * self.g_ld * hill_machra)
        self._gk_dend_mod.copy_(
            self.alpha_gabab * 0.35 * self.g_ld * hill_gabab
            + self.alpha_mglura * 0.25 * self.g_ld * hill_mglura
            + torch.clamp(-self.alpha_machra, min=0.0) * 0.25 * self.g_ld * hill_machra
        )

        self._gk_extra.zero_()
        if self._has_gk_ext:
            self._gk_dend_mod.add_(self._gk_extra_ext, alpha=0.72)
            self._gk_extra.add_(self._gk_extra_ext, alpha=0.28)

        # 2. Signed monoaminergic GPCR modulation (OA / 5-HT / DA / Tyramine; plus exogenous bath OA / 5-HT)
        if self.enable_neuromodulators:
            k_h = float(self.params["gpcr_k_half"])
            c_oa_v = self.c_oa_vuma1 + self.pharm_oa_bath if self.pharm_oa_bath > 0.0 else self.c_oa_vuma1
            c_oa_o = self.c_oa_optic + self.pharm_oa_bath if self.pharm_oa_bath > 0.0 else self.c_oa_optic
            c_5ht_a = self.c_5ht_al + self.pharm_5ht_bath if self.pharm_5ht_bath > 0.0 else self.c_5ht_al
            c_5ht_c = self.c_5ht_cx + self.pharm_5ht_bath if self.pharm_5ht_bath > 0.0 else self.c_5ht_cx
            m_oa_v = c_oa_v / (k_h + c_oa_v)
            m_oa_o = c_oa_o / (k_h + c_oa_o)
            m_5ht_al = c_5ht_a / (k_h + c_5ht_a)
            m_5ht_cx = c_5ht_c / (k_h + c_5ht_c)
            m_da_cx = self.c_da_cx / (k_h + self.c_da_cx)
            m_da_fb = self.c_da_fb / (k_h + self.c_da_fb)
            m_da_p2 = self.c_da_ppl2 / (k_h + self.c_da_ppl2)
            m_tyr = self.c_tyr / (k_h + self.c_tyr)
            self.oa_optic_gain.copy_(1.0 + float(self.params["oa_optic_gain_alpha"]) * m_oa_o)

            if self.oa_vuma1_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.oa_vuma1_tgt, (0.040 * m_oa_v * self.oa_vuma1_w).unsqueeze(1))
            if self.oa_optic_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.oa_optic_tgt, (0.030 * m_oa_o * self.oa_optic_w).unsqueeze(1))
            if self.s5ht_al_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.s5ht_al_tgt, (0.025 * m_5ht_al * self.s5ht_al_w).unsqueeze(1))
            if self.s5ht_cx_tgt.numel() > 0:
                self._gk_extra.index_add_(0, self.s5ht_cx_tgt, (0.030 * m_5ht_cx * self.s5ht_cx_w).unsqueeze(1))
            # ExR2 / PPM1205 -> dFB Dop1R2 -> Sandman K2P leak K+ opening (INHIBITORY wake silencing! Pimentel 2016)
            if self.da_cx_tgt.numel() > 0:
                g_sand = (0.18 * m_da_cx * self.da_cx_w).unsqueeze(1)
                self._gk_dend_mod.index_add_(0, self.da_cx_tgt, 0.80 * g_sand)
                self._gk_extra.index_add_(0, self.da_cx_tgt, 0.20 * g_sand)
            if self.da_fb_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.da_fb_tgt, (0.025 * m_da_fb * self.da_fb_w).unsqueeze(1))
            if self.da_ppl2_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.da_ppl2_tgt, (0.020 * m_da_p2 * self.da_ppl2_w).unsqueeze(1))
            # Tyramine (TyrR / Oct-TyrR / TyrCl) inhibitory hyperpolarization (Roeder 2005)
            if self.tyr_tgt.numel() > 0:
                self._gk_extra.index_add_(0, self.tyr_tgt, (0.035 * m_tyr * self.tyr_w).unsqueeze(1))
            # cAMP/Gs neuromodulation rightward shift (+10..12 mV) of native DmIh (V_1/2 = -85 mV -> -74 mV)
            gs_shift = self.ih_camp_shift_mv * torch.clamp(0.60 * m_oa_v + 0.40 * m_oa_o + 0.40 * m_5ht_cx + 0.40 * m_da_fb, 0.0, 1.0)
            self.ih_v_half_vec.copy_(self.ih_v_half + gs_shift.expand_as(self.ih_v_half_vec))
        else:
            self.ih_v_half_vec.fill_(self.ih_v_half)

        # 3. Whole-MB KC <-> KC mAChR-B slow GIRK K+ + axonal presynaptic release gating (Manoim et al. 2022)
        if self.enable_machrb and self.n_kc > 0:
            self._gk_dend_mod.index_add_(0, self.kc_i, 0.55 * self.gk_machrb)
            self._gk_extra.index_add_(0, self.kc_i, 0.45 * self.gk_machrb)

        # 4. Presynaptic axo-axonic bouton shunting & GABA_B Cav2 release gating (Dallmann et al. Nature 2025; Olsen & Wilson 2008)
        #    Uses EM-connected GABA/GluCla synapses natively (no CPU _feco_hook_efference_shunt override).
        axo_ion_shunt = self.axo_shunt_vec * ((self.g_gaba + self.g_glucl) * norm_g)
        axo_gb_shunt = self.axo_gabab_beta * self.alpha_gabab * hill_gabab
        denom_axo = 1.0 + axo_ion_shunt + axo_gb_shunt
        if self.enable_machrb and self.n_kc > 0:
            kc_gld = self.g_ld.index_select(0, self.kc_i).clamp_min(0.05)
            denom_axo.index_add_(0, self.kc_i, 1.40 * (self.gk_machrb / kc_gld))
        self._axo_presyn_gate.copy_(torch.reciprocal(denom_axo))
        if self._has_ext_presyn_block:
            self._axo_presyn_gate.mul_(self._ext_presyn_avail)
        self._feco_hook_efference_shunt.zero_()

    @torch.no_grad()
    def _apply_siz_homeostasis_scales(self) -> None:
        self.v_th.copy_(
            self._v_th_base
            + 0.65 * self.para_dv_m_mv
            - 4.2 * torch.log(torch.clamp(self.s_para, 0.50, 2.00))
            + self._op_vth_shift
        )
        self.gbar_nap.copy_(self._gbar_nap_base * self.s_para * self.s_exon_l)
        self.gbar_shaker.copy_(self._gbar_shaker_base * torch.pow(torch.clamp(self.s_para, 0.50, 2.00), -0.35))
        self.g_c.copy_(self._g_c_base * self.s_siz)

    @torch.no_grad()
    def _apply_bilateral_em_completeness_scaling(self, t: Mapping[str, Any]) -> None:
        """Equalize severe unilateral EM-proofreading PSD truncation (e.g. T1_R) while conserving E/I ratio."""
        if not self.enable_bilateral_em_completeness_scaling:
            return
        if "mn_leg_id" not in t or "mn_pool_id" not in t or "mn_tier_id" not in t:
            return
        mn_leg = np.asarray(t["mn_leg_id"], dtype=np.int64)
        mn_pool = np.asarray(t["mn_pool_id"], dtype=np.int64)
        mn_tier = np.asarray(t["mn_tier_id"], dtype=np.int64)
        indptr = np.asarray(t["w_tri_indptr"], dtype=np.int64)
        data_np = np.asarray(t["w_tri_data"], dtype=np.float32)
        n = self.num_neurons
        if len(indptr) < 3 * n + 1:
            return

        mn_all = np.where(mn_leg >= 0)[0]
        if len(mn_all) == 0:
            return
        exc_sum = np.zeros(n, dtype=np.float32)
        for i in mn_all:
            s0, s1 = int(indptr[i]), int(indptr[i + 1])
            if s1 > s0:
                exc_sum[i] = float(np.maximum(data_np[s0:s1], 0.0).sum())

        scale_np = np.ones(n, dtype=np.float32)
        # Bilateral homologous leg pairs: (T1_L, T1_R), (T2_L, T2_R), (T3_L, T3_R)
        for l_id, r_id in ((0, 2), (1, 3), (4, 5)):
            pools_lr = np.unique(mn_pool[(mn_leg == l_id) | (mn_leg == r_id)])
            for p_id in pools_lr:
                for tr_id in (0, 1, 2):
                    idx_l = np.where((mn_leg == l_id) & (mn_pool == p_id) & (mn_tier == tr_id))[0]
                    idx_r = np.where((mn_leg == r_id) & (mn_pool == p_id) & (mn_tier == tr_id))[0]
                    if len(idx_l) == 0 or len(idx_r) == 0:
                        continue
                    med_l = float(np.median(exc_sum[idx_l]))
                    med_r = float(np.median(exc_sum[idx_r]))
                    g_max = max(med_l, med_r)
                    if g_max <= 1e-3:
                        continue
                    if med_l < 0.80 * g_max:
                        kappa = float(np.clip((g_max / max(med_l, 1e-3)) ** 0.65, 1.0, 1.80))
                        scale_np[idx_l] = kappa
                    elif med_r < 0.80 * g_max:
                        kappa = float(np.clip((g_max / max(med_r, 1e-3)) ** 0.65, 1.0, 1.80))
                        scale_np[idx_r] = kappa

        mod_mns = np.where(scale_np > 1.0001)[0]
        if len(mod_mns) > 0:
            w_vals = self.w_tri_gpu.values()
            # Scale ALL THREE NT blocks (exc, GABA, GluCl) identically per MN -> exact 0.000 E/I log-ratio!
            pos_chunks: list[np.ndarray] = []
            sc_chunks: list[np.ndarray] = []
            for i in mod_mns:
                sc_i = float(scale_np[i])
                for blk in (0, 1, 2):
                    r = blk * n + int(i)
                    s0, s1 = int(indptr[r]), int(indptr[r + 1])
                    if s1 > s0:
                        pos_chunks.append(np.arange(s0, s1, dtype=np.int64))
                        sc_chunks.append(np.full(s1 - s0, sc_i, dtype=np.float32))
            if pos_chunks:
                p_t = torch.from_numpy(np.concatenate(pos_chunks)).to(device=self.device, dtype=torch.long)
                s_t = torch.from_numpy(np.concatenate(sc_chunks)).to(device=self.device, dtype=torch.float32)
                w_vals.index_copy_(0, p_t, w_vals.index_select(0, p_t) * s_t)
            self._em_scale_vec.copy_(torch.from_numpy(scale_np).to(device=self.device, dtype=torch.float32).unsqueeze(1))

        # Equalize under-proofread slow Ti_flex g_tonic_ach (pool == 8, tier == 0) up to min(other_med, 1.15 * cur)
        g_ta = self.g_tonic_ach.detach().cpu().squeeze(1).numpy().copy()
        for l_id, r_id in ((0, 2), (1, 3), (4, 5)):
            idx_l = np.where((mn_leg == l_id) & (mn_pool == 8) & (mn_tier == 0))[0]
            idx_r = np.where((mn_leg == r_id) & (mn_pool == 8) & (mn_tier == 0))[0]
            if len(idx_l) == 0 or len(idx_r) == 0:
                continue
            ml = float(np.median(g_ta[idx_l]))
            mr = float(np.median(g_ta[idx_r]))
            if ml > mr * 1.05 and mr > 1e-4:
                g_ta[idx_r] = np.minimum(ml, 1.15 * g_ta[idx_r])
            elif mr > ml * 1.05 and ml > 1e-4:
                g_ta[idx_l] = np.minimum(mr, 1.15 * g_ta[idx_l])
        self.g_tonic_ach.copy_(torch.from_numpy(g_ta).to(device=self.device, dtype=torch.float32).unsqueeze(1))

    @torch.no_grad()
    def _apply_intrinsic_cell_diversity(self, t: Mapping[str, Any]) -> None:
        """Apply deterministic bodyId-seeded tonic-vs-phasic heterogeneity on motor/premotor/DN families.

        Strictly excludes ALPN (B1), KC/MBON/DAN, CX PFNa, Escape/GF/PSI/TTMn/DLMn (B7), sensory,
        and graded non-spiking neurons. Never mutates `tables_np`.
        """
        if not self.enable_intrinsic_cell_diversity or "family_id" not in t:
            return
        n = self.num_neurons
        fam = np.asarray(t["family_id"], dtype=np.int32)
        is_sp = np.asarray(t["is_spiking"], dtype=np.float32) > 0.5
        mn_tier = np.asarray(t.get("mn_tier_id", np.full(n, -1, dtype=np.int8)), dtype=np.int8)

        # Explicitly exclude Giant Fiber (DNp01), Escape/Flight family 21, and slow tonic leg MNs (family 20, B6a R_in)
        is_gf = np.array([ct == "DNp01" for ct in self.cell_types], dtype=bool)
        target_fams = np.isin(fam, [12, 13, 16, 18, 19, 22, 23]) & is_sp & (~is_gf)
        if not np.any(target_fams):
            return

        bids = np.asarray(self.body_ids, dtype=np.uint64)

        def _hash_u01(x: np.ndarray, salt: np.uint64) -> np.ndarray:
            h = x ^ salt
            h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = h ^ (h >> np.uint64(31))
            return ((h >> np.uint64(11)).astype(np.float64) / float(1 << 53)).astype(np.float32)

        with np.errstate(over="ignore"):
            z_all = (_hash_u01(bids, np.uint64(0x9E3779B97F4A7C15)) * 2.0 - 1.0).astype(np.float32)
            z_tau = (_hash_u01(bids, np.uint64(0xD1B54A32D192ED03)) * 2.0 - 1.0).astype(np.float32)
        z_eff = np.where(target_fams, z_all, 0.0).astype(np.float32)
        self._cell_diversity_z.copy_(torch.from_numpy(z_eff).to(device=self.device, dtype=torch.float32).unsqueeze(1))

        dev = self.device
        dt = self.dt_ms

        def _t1(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(arr).to(device=dev, dtype=torch.float32).unsqueeze(1)

        # 1. Decorrelate passive tau_m = c_d / g_ld on premotor / LAL / non-GF DN families (12, 13, 16, 22, 23)
        tau_decorr_m = np.isin(fam, [12, 13, 16, 22, 23]) & is_sp & (~is_gf)
        if np.any(tau_decorr_m):
            cd_scale = np.where(tau_decorr_m, np.exp(0.16 * z_tau), 1.0).astype(np.float32)
            self.c_d.mul_(_t1(cd_scale))
            self.inv_cd.copy_(dt / self.c_d.clamp_min(0.25))
            self.inv_cd_trunk.copy_(dt / (self._tree_trunk_frac * self.c_d).clamp_min(0.15))

        # 2. Tonic (z < 0) vs Phasic (z > 0) adaptation, PICs, slow ACh, & STP spectrum (12, 16 non-GF, 19, 22)
        spec_m = np.isin(fam, [12, 16, 19, 22]) & is_sp & (~is_gf)
        if np.any(spec_m):
            tonic_w = np.clip(-z_all, 0.0, 1.0)
            adapt_sc = np.where(spec_m, np.where(z_all < 0.0, 1.0 - 0.42 * tonic_w, 1.0 + 0.16 * z_all), 1.0).astype(np.float32)
            self.dg_dsk.mul_(_t1(adapt_sc))
            self.dg_kcnq.mul_(_t1(adapt_sc))

            tau_dsk_np = np.full(n, float(self.params["tau_dsk_ms"]), dtype=np.float32)
            tau_kcnq_np = np.full(n, float(self.params["tau_kcnq_ms"]), dtype=np.float32)
            tau_dsk_np[spec_m] = np.clip(tau_dsk_np[spec_m] * np.exp(0.28 * z_tau[spec_m]), 14.0, 48.0)
            tau_kcnq_np[spec_m] = np.clip(tau_kcnq_np[spec_m] * np.exp(0.28 * z_tau[spec_m]), 55.0, 165.0)
            self._tau_dsk_vec.copy_(_t1(tau_dsk_np))
            self._tau_kcnq_vec.copy_(_t1(tau_kcnq_np))

            nap_sc = np.where(spec_m, np.where(z_all < 0.0, 1.0 + 0.40 * tonic_w, 1.0 - 0.15 * z_all), 1.0).astype(np.float32)
            cal_sc = np.where(spec_m, np.where(z_all < 0.0, 1.0 + 0.32 * tonic_w, 1.0 - 0.12 * z_all), 1.0).astype(np.float32)
            mn_12 = np.isin(fam, [18, 19, 20]) & (mn_tier >= 1)
            nap_sc = np.where(mn_12, 1.0 + 0.10 * (nap_sc - 1.0), nap_sc).astype(np.float32)
            self.gbar_nap.mul_(_t1(nap_sc))
            self._gbar_nap_base.mul_(_t1(nap_sc))
            self.gbar_cal.mul_(_t1(cal_sc))

            fam22_t = (fam == 22) & is_sp & (z_all < 0.0)
            if np.any(fam22_t):
                fs_np = self.f_ach_slow.detach().cpu().squeeze(1).numpy().copy()
                fs_np[fam22_t] = np.clip(fs_np[fam22_t] + 0.17 * tonic_w[fam22_t], 0.0, 0.45)
                self.f_ach_slow.copy_(_t1(fs_np))
                self.f_ach_fast.copy_(1.0 - self.f_ach_slow)

            u0_np = self.u_stp_0.detach().cpu().squeeze(1).numpy().copy()
            tr_np = self._tau_rec_base.detach().cpu().squeeze(1).numpy().copy()
            xf_np = np.full(n, self.stp_x_floor, dtype=np.float32)
            u0_sc = np.where(z_all < 0.0, 1.0 - 0.32 * tonic_w, 1.0 + 0.25 * z_all)
            tr_sc = np.where(z_all < 0.0, 1.0 - 0.38 * tonic_w, 1.0 + 0.20 * z_all)
            xf_add = np.where(z_all < 0.0, 0.14 * tonic_w, -0.05 * z_all)
            u0_np[spec_m] = np.clip(u0_np[spec_m] * u0_sc[spec_m], 0.08, 0.45)
            tr_np[spec_m] = np.clip(tr_np[spec_m] * tr_sc[spec_m], 40.0, 220.0)
            xf_np[spec_m] = np.clip(xf_np[spec_m] + xf_add[spec_m], 0.15, 0.40)
            self.u_stp_0.copy_(_t1(u0_np))
            self.inv_u_stp_0.copy_(1.0 / torch.clamp(self.u_stp_0, min=1e-4))
            self._tau_rec_base.copy_(_t1(tr_np))
            self._stp_x_floor_vec.copy_(_t1(xf_np))

        # 3. Eliminate ~50-80 ms Ca-alpha1T post-inhibition rebound double-taps on motor/premotor/DN families
        #    (explicitly preserves fam 10 PFNa & all CX/MB/sensory neurons untouched!)
        rebound_damp_m = np.isin(fam, [16, 18, 19, 22, 23]) & is_sp & (~is_gf)
        if np.any(rebound_damp_m):
            cat_sc = np.where(rebound_damp_m, 0.35, 1.0).astype(np.float32)
            self.gbar_cat.mul_(_t1(cat_sc))
            cr_np = np.full(n, self.cat_rel_gain, dtype=np.float32)
            cr_np[rebound_damp_m] = 0.10
            self._cat_rel_gain_vec.copy_(_t1(cr_np))

        # 4. Mild tier-ordered v_th stagger on leg MNs (strictly preserves B6 S < I < F & P1.1 0.00 Hz rest!)
        vth_np = self._v_th_base.detach().cpu().squeeze(1).numpy().copy()
        el_np = self.e_l.detach().cpu().squeeze(1).numpy()
        mn_m = np.isin(fam, [18, 19]) & is_sp
        if np.any(mn_m):
            vth_np[mn_m] = vth_np[mn_m] + 0.22 * z_all[mn_m]
            m_s = mn_m & (mn_tier == 0)
            m_i = mn_m & (mn_tier == 1)
            m_f = mn_m & (mn_tier == 2)
            vth_np[m_s] = np.maximum(vth_np[m_s], el_np[m_s] + 6.0)
            vth_np[m_i] = np.maximum(vth_np[m_i], el_np[m_i] + 11.5)
            vth_np[m_f] = np.maximum(vth_np[m_f], el_np[m_f] + 14.5)
            self._v_th_base.copy_(_t1(vth_np))
            self.v_th.copy_(self._v_th_base + 0.65 * self.para_dv_m_mv)

    @torch.no_grad()
    def step_siz_homeostasis(self, dt_h_s: float = 0.050, inst_rate_hz: torch.Tensor | None = None) -> None:
        """Update Pumilio -> Para (`s_para`), Pasilla Exon-K/L (`s_exon_l`), & Cdk5 distal SIZ (`s_siz` -> `g_c`)."""
        if not self.enable_siz_homeostasis or self._siz_frozen or dt_h_s <= 0.0:
            return
        tau_h = max(0.05, float(self.params.get("tau_siz_homeo_s", 20.0)))
        q_h = math.exp(-dt_h_s / tau_h)
        r_cur = (self._homeo_sp_acc / max(1e-6, dt_h_s)) if inst_rate_hz is None else inst_rate_hz
        self.r_homeo_hz.mul_(q_h).add_(r_cur, alpha=1.0 - q_h)
        if inst_rate_hz is None:
            self._homeo_sp_acc.zero_()

        active_m = self.is_spiking_bool & (self.homeo_target_hz > 0.05)
        err = torch.clamp(
            (self.homeo_target_hz - self.r_homeo_hz) / torch.clamp(self.homeo_target_hz, min=1.5),
            -1.0,
            1.0,
        )
        err = torch.where(active_m & (err.abs() > 0.12), err, torch.zeros_like(err))
        # Upper-only deadband on phasic/sparse motor, DN, sensory & KC families (and any neuron with
        # active operant _op_vth_shift) so quiet circuits never upscale into runaway hyperexcitability
        # and Pumilio homeostasis never cancels operant FoxP/aPKC threshold plasticity!
        upper_only = self._homeo_upper_only_mask | (self._op_vth_shift.abs() > 1e-4)
        err = torch.where(upper_only, torch.minimum(err, torch.zeros_like(err)), err)
        k_pum = float(self.params.get("k_pumilio_s", 0.025))
        k_cdk5 = float(self.params.get("k_cdk5_s", 0.015))
        k_pasilla = float(self.params.get("k_pasilla_s", 0.012))
        self.s_para.add_(err, alpha=k_pum * dt_h_s).clamp_(0.65, 1.45)
        self.s_siz.add_(err, alpha=k_cdk5 * dt_h_s).clamp_(0.78, 1.28)
        has_exon_l = self._s_exon_l_base > 1e-4
        s_ex_new = torch.clamp(
            self.s_exon_l + (k_pasilla * dt_h_s) * err,
            0.55 * self._s_exon_l_base,
            1.60 * self._s_exon_l_base,
        )
        self.s_exon_l.copy_(torch.where(has_exon_l, s_ex_new, self._s_exon_l_base))
        self._apply_siz_homeostasis_scales()

    def _update_wireless_gpcr_pools(self) -> None:
        if not self.enable_neuromodulators:
            return
        sp_1d = self.presyn_gated_spikes_1d()
        da_scale = self.pharm_da_synth_scale

        def _upd(c_t: torch.Tensor, q_c: float, src: torch.Tensor, gain: float = 0.05) -> None:
            c_t.mul_(q_c)
            if src.numel() > 0:
                c_t.add_(sp_1d.index_select(0, src).mean(), alpha=gain)

        _upd(self.c_oa_vuma1, self.q_oa_vuma1, self.oa_vuma1_src)
        _upd(self.c_oa_optic, self.q_oa_optic, self.oa_optic_src)
        _upd(self.c_5ht_al, self.q_5ht_al, self.s5ht_al_src)
        _upd(self.c_5ht_cx, self.q_5ht_cx, self.s5ht_cx_src)
        _upd(self.c_da_cx, self.q_da_cx, self.da_cx_src, 0.05 * da_scale)
        _upd(self.c_da_fb, self.q_da_fb, self.da_fb_src, 0.05 * da_scale)
        _upd(self.c_da_ppl2, self.q_da_ppl2, self.da_ppl2_src, 0.05 * da_scale)
        _upd(self.c_tyr, self.q_tyr, self.tyr_src)

        # Locomotor/flight AN19B019 + AN08B026 behavioral-state broadcast into OA arousal pools (strictly 0.0 at rest)
        oa_an_boost = self.an_broadcast_gains[0]
        self.c_oa_vuma1.add_(oa_an_boost, alpha=0.025)
        self.c_oa_optic.add_(oa_an_boost, alpha=0.025)

    def _update_dn_an_defensive_monitors(self) -> None:
        """Zero-sync GPU update of DN coordination, AN behavioral-state broadcasts, defensive choice & DN shunting."""
        sp_1d = self.last_spikes
        rate_scale = 1000.0 / max(1e-6, self.dt_ms)

        # 1. 7-channel DN coordination rates (Hz)
        q_dn = self._q_dn_coord
        a_dn = (1.0 - q_dn) * rate_scale
        self.dn_coord_rates.mul_(q_dn)
        for slot_i, idx_t in enumerate(self._dn_coord_idx_list):
            if idx_t.numel() > 0:
                self.dn_coord_rates[slot_i].add_(sp_1d.index_select(0, idx_t).mean(), alpha=a_dn)

        # 2. 5-channel AN behavioral-state rates (Hz) & 4-channel broadcast gains [oa, cx, mb_dan, visual_reaff]
        q_an = self._q_an_state
        a_an = (1.0 - q_an) * rate_scale
        self.an_state_rates.mul_(q_an)
        for slot_i, idx_t in enumerate(self._an_state_idx_list):
            if idx_t.numel() > 0:
                self.an_state_rates[slot_i].add_(sp_1d.index_select(0, idx_t).mean(), alpha=a_an)

        r_loco = self.an_state_rates[0]
        r_flight = self.an_state_rates[1]
        r_reaff = self.an_state_rates[3]
        oa_num = r_loco + 1.2 * r_flight
        cx_num = r_loco + r_flight
        mb_num = r_loco + 0.8 * r_flight
        self.an_broadcast_gains[0] = torch.clamp(oa_num / (15.0 + oa_num), 0.0, 1.0)
        self.an_broadcast_gains[1] = torch.clamp(cx_num / (18.0 + cx_num), 0.0, 1.0)
        self.an_broadcast_gains[2] = torch.clamp(mb_num / (18.0 + mb_num), 0.0, 1.0)
        self.an_broadcast_gains[3] = torch.clamp(r_reaff / (15.0 + r_reaff), 0.0, 1.0)

        # 3. 3-channel defensive action-selection rates: [gf_short_rate, lc6_long_rate, dnp09_freeze_rate]
        q_def = self._q_def_state
        a_def = (1.0 - q_def) * rate_scale
        self.defensive_state.mul_(q_def)
        if self._gf_idx_t.numel() > 0:
            self.defensive_state[0].add_(sp_1d.index_select(0, self._gf_idx_t).mean(), alpha=a_def)
        if self._lc6_long_idx_t.numel() > 0:
            self.defensive_state[1].add_(sp_1d.index_select(0, self._lc6_long_idx_t).mean(), alpha=a_def)
        if self._dnp09_idx_t.numel() > 0:
            self.defensive_state[2].add_(sp_1d.index_select(0, self._dnp09_idx_t).mean(), alpha=a_def)

        # 4. Brain-compartment Walk-OFF / DN-competition proximal GABA_B shunting trace (authentic EM edges only)
        if self._dn_lat_pre.numel() > 0:
            self._dn_lat_girk.mul_(self._q_dn_lat_girk)
            pre_sp = sp_1d.index_select(0, self._dn_lat_pre)
            self._dn_lat_girk.index_add_(0, self._dn_lat_post_loc, pre_sp * self._dn_lat_w)

    def _is_pharm_active(self) -> bool:
        return bool(
            self._pharm_active
            or self.pharm_nachr_avail < 1.0
            or self.pharm_rdl_avail < 1.0
            or self.pharm_glucl_avail < 1.0
            or self.pharm_para_avail < 1.0
            or self.pharm_cav12_avail < 1.0
            or self.pharm_cav3_avail < 1.0
            or self.pharm_ca_rel_avail < 1.0
            or self.pharm_da_synth_scale < 1.0
            or self.pharm_oa_bath > 0.0
            or self.pharm_5ht_bath > 0.0
        )

    def _apply_quantal_release_noise(
        self,
        sp_f: torch.Tensor,
        p_rel_pre: torch.Tensor,
        r_grade_det: torch.Tensor,
        r_cat_burst: torch.Tensor,
        ap_ca_factor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-sync O(N) GPU polyadic Binomial evoked release + graded ribbon Poisson shot noise."""
        p_q = torch.clamp(p_rel_pre, 1e-4, 1.0 - 1e-4)
        m_use = self.m_use_tbar
        mu_q = m_use * p_q
        sigma_q = torch.sqrt(mu_q * (1.0 - p_q))
        self._z_q.normal_(generator=self.gen)
        k_norm = torch.clamp(torch.round(mu_q + sigma_q * self._z_q), self._zeros_n, m_use)
        small_mask = (sigma_q < 3.0) & (p_q < 0.35)
        # Unconditional masked Poisson on GPU (0.041 ms, ZERO host-device syncs!)
        k_pois = torch.minimum(
            torch.poisson(torch.where(small_mask, mu_q, self._zeros_n), generator=self.gen),
            m_use,
        )
        k_rel = torch.where(small_mask, k_pois, k_norm)
        sp_eff_q = sp_f * (k_rel * self.inv_m_use * self.inv_u_stp_0)
        if ap_ca_factor is not None:
            sp_eff_q = sp_eff_q * ap_ca_factor

        # Graded ribbon vesicle shot noise (mean M_i * r_grade * 0.12 vesicles/ms, unbiased!)
        mu_gr = torch.where(
            self.is_graded_bool,
            torch.clamp(self.n_tbars * r_grade_det * 0.12, min=0.0),
            self._zeros_n,
        )
        k_gr = torch.poisson(mu_gr, generator=self.gen)
        r_grade_q = torch.where(
            self.is_graded_bool,
            k_gr / torch.clamp(self.n_tbars * 0.12, min=1e-6),
            self._zeros_n,
        )
        a_eff_q = (sp_eff_q + r_grade_q + r_cat_burst) * self._axo_presyn_gate
        eff_ca_rel = self.pharm_ca_rel_avail * (
            (1.0 - 0.70 * self.chill_coma_paralysis) if self.chill_coma_paralysis > 0.05 else 1.0
        )
        if eff_ca_rel < 1.0:
            a_eff_q = a_eff_q * eff_ca_rel
        return a_eff_q, r_grade_q

    def _inject_spontaneous_minis(self, tree_active: bool, pharm_on: bool) -> None:
        """O(N) GPU Poisson spontaneous mEPSP/mIPSP injection into fast receptor traces."""
        n_me = torch.poisson(self.mini_rate_ach_ms, generator=self.gen)
        n_mg = torch.poisson(self.mini_rate_gaba_ms, generator=self.gen)
        n_ml = torch.poisson(self.mini_rate_glucl_ms, generator=self.gen)
        s_ach = self.pharm_nachr_avail if pharm_on else 1.0
        s_gaba = self.pharm_rdl_avail if pharm_on else 1.0
        s_glucl = self.pharm_glucl_avail if pharm_on else 1.0
        if tree_active:
            if s_ach == 1.0:
                self.g_ach_ext.addcmul_(n_me, self.q_mini_ach)
            else:
                self.g_ach_ext.addcmul_(n_me, self.q_mini_ach, value=s_ach)
            if s_gaba == 1.0:
                self.g_gaba_ext.addcmul_(n_mg, self.q_mini_gaba)
            else:
                self.g_gaba_ext.addcmul_(n_mg, self.q_mini_gaba, value=s_gaba)
            if s_glucl == 1.0:
                self.g_glucl_ext.addcmul_(n_ml, self.q_mini_glucl)
            else:
                self.g_glucl_ext.addcmul_(n_ml, self.q_mini_glucl, value=s_glucl)
        else:
            self.g_ach_fast.addcmul_(n_me, self.q_mini_ach, value=s_ach * self.gamma_ach_fast)
            if s_gaba == 1.0:
                self.g_gaba.addcmul_(n_mg, self.q_mini_gaba)
            else:
                self.g_gaba.addcmul_(n_mg, self.q_mini_gaba, value=s_gaba)
            if s_glucl == 1.0:
                self.g_glucl.addcmul_(n_ml, self.q_mini_glucl)
            else:
                self.g_glucl.addcmul_(n_ml, self.q_mini_glucl, value=s_glucl)
            self.g_ach.copy_(self.g_ach_fast + self.g_ach_slow)

    @torch.no_grad()
    def _prepare_modulators_and_metabotropic_cg(
        self,
        tri_ach: torch.Tensor,
        tri_gaba: torch.Tensor,
        tri_glucl: torch.Tensor,
        da_scale_t: torch.Tensor,
        oa_bath_t: torch.Tensor,
        ht_bath_t: torch.Tensor,
    ) -> None:
        """CUDA-Graph-safe slow metabotropic, wireless GPCR, mAChR-B & axo-axonic bouton gate update."""
        norm_g = 1.0 / torch.clamp(self.g_ld, min=0.1)
        self.r_gabab_on.mul_(self.q_gabab_on).add_(tri_gaba * norm_g, alpha=0.18)
        self.r_gabab.mul_(self.q_gabab_off).add_(self.r_gabab_on, alpha=1.0 - self.q_gabab_off)
        self.r_mglura.mul_(self.q_mglura).add_(tri_glucl * norm_g, alpha=0.06)
        self.r_machra.mul_(self.q_machra).add_(tri_ach * norm_g, alpha=0.05)

        rgb2 = self.r_gabab * self.r_gabab
        gb_kh = float(self.params["gabab_k_half"])
        hill_gabab = rgb2 / (gb_kh * gb_kh + rgb2)
        hill_mglura = self.r_mglura / (0.35 + self.r_mglura)
        hill_machra = self.r_machra / (0.40 + self.r_machra)

        self._ge_mod.copy_(torch.clamp(self.alpha_machra, min=0.0) * 0.22 * self.g_ld * hill_machra)
        self._gk_dend_mod.copy_(
            self.alpha_gabab * 0.35 * self.g_ld * hill_gabab
            + self.alpha_mglura * 0.25 * self.g_ld * hill_mglura
            + torch.clamp(-self.alpha_machra, min=0.0) * 0.25 * self.g_ld * hill_machra
        )

        self._gk_extra.zero_()
        self._gk_dend_mod.add_(self._gk_extra_ext, alpha=0.72)
        self._gk_extra.add_(self._gk_extra_ext, alpha=0.28)

        if self.enable_neuromodulators:
            k_h = float(self.params["gpcr_k_half"])
            c_oa_v = self.c_oa_vuma1 + oa_bath_t
            c_oa_o = self.c_oa_optic + oa_bath_t
            c_5ht_a = self.c_5ht_al + ht_bath_t
            c_5ht_c = self.c_5ht_cx + ht_bath_t
            m_oa_v = c_oa_v / (k_h + c_oa_v)
            m_oa_o = c_oa_o / (k_h + c_oa_o)
            m_5ht_al = c_5ht_a / (k_h + c_5ht_a)
            m_5ht_cx = c_5ht_c / (k_h + c_5ht_c)
            m_da_cx = self.c_da_cx / (k_h + self.c_da_cx)
            m_da_fb = self.c_da_fb / (k_h + self.c_da_fb)
            m_da_p2 = self.c_da_ppl2 / (k_h + self.c_da_ppl2)
            m_tyr = self.c_tyr / (k_h + self.c_tyr)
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
                g_sand = (0.18 * m_da_cx * self.da_cx_w).unsqueeze(1)
                self._gk_dend_mod.index_add_(0, self.da_cx_tgt, 0.80 * g_sand)
                self._gk_extra.index_add_(0, self.da_cx_tgt, 0.20 * g_sand)
            if self.da_fb_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.da_fb_tgt, (0.025 * m_da_fb * self.da_fb_w).unsqueeze(1))
            if self.da_ppl2_tgt.numel() > 0:
                self._ge_mod.index_add_(0, self.da_ppl2_tgt, (0.020 * m_da_p2 * self.da_ppl2_w).unsqueeze(1))
            if self.tyr_tgt.numel() > 0:
                self._gk_extra.index_add_(0, self.tyr_tgt, (0.035 * m_tyr * self.tyr_w).unsqueeze(1))
            gs_shift = self.ih_camp_shift_mv * torch.clamp(0.60 * m_oa_v + 0.40 * m_oa_o + 0.40 * m_5ht_cx + 0.40 * m_da_fb, 0.0, 1.0)
            self.ih_v_half_vec.copy_(self.ih_v_half + gs_shift.expand_as(self.ih_v_half_vec))
        else:
            self.ih_v_half_vec.fill_(self.ih_v_half)

        if self.enable_machrb and self.n_kc > 0:
            self._gk_dend_mod.index_add_(0, self.kc_i, 0.55 * self.gk_machrb)
            self._gk_extra.index_add_(0, self.kc_i, 0.45 * self.gk_machrb)

        axo_ion_shunt = self.axo_shunt_vec * ((self.g_gaba + self.g_glucl) * norm_g)
        axo_gb_shunt = self.axo_gabab_beta * self.alpha_gabab * hill_gabab
        denom_axo = 1.0 + axo_ion_shunt + axo_gb_shunt
        if self.enable_machrb and self.n_kc > 0:
            kc_gld = self.g_ld.index_select(0, self.kc_i).clamp_min(0.05)
            denom_axo.index_add_(0, self.kc_i, 1.40 * (self.gk_machrb / kc_gld))
        self._axo_presyn_gate.copy_(torch.reciprocal(denom_axo))
        self._axo_presyn_gate.mul_(self._ext_presyn_avail)
        self._feco_hook_efference_shunt.zero_()
        del da_scale_t

    @torch.no_grad()
    def _run_engine_1ms_core(self, tree_active: bool, has_opto: bool, has_presyn_block: bool) -> None:
        """Zero-sync, RNG-free 1 ms unipolar 3-comp engine step safe for `torch.cuda.CUDAGraph`."""
        n = self.num_neurons
        d_bins = self.n_delay_bins
        p_nachr_t = self._cg_scalars[0]
        p_rdl_t = self._cg_scalars[1]
        p_glucl_t = self._cg_scalars[2]
        da_scale_t = self._cg_scalars[3]
        oa_bath_t = self._cg_scalars[4]
        ht_bath_t = self._cg_scalars[5]

        if tree_active:
            self.g_ach_ext.mul_(self.q_ach).add_(self._ext_ge)
            self.g_gaba_ext.mul_(self.q_gaba_vec).add_(self._ext_gi)
            self.g_glucl_ext.mul_(self.q_glucl).add_(self._ext_g_glucl)
            g_ach_d = self.g_ach_ext
            g_ach_fast_d = self.g_ach_ext
            g_ach_slow_d = self._zero_col
            g_gaba_d = self.g_gaba_ext
            g_glucl_d = self.g_glucl_ext
            g_ort_d = self._zero_col

            tree = self._dendrite_tree
            self.g_ach_fast.copy_(tree.g_ach_fast_branch.sum(dim=1, keepdim=True) + self.g_ach_ext)
            self.g_ach_slow.copy_(tree.g_ach_slow_branch.sum(dim=1, keepdim=True))
            self.g_ach.copy_(self.g_ach_fast + self.g_ach_slow)
            self.g_gaba.copy_(tree.g_gaba_branch.sum(dim=1, keepdim=True) + self.g_gaba_ext)
            self.g_glucl.copy_(tree.g_glucl_branch.sum(dim=1, keepdim=True) + self.g_glucl_ext)
            if tree._has_ort_branch:
                self.g_ort.copy_(tree.g_ort_branch.sum(dim=1, keepdim=True))
            else:
                self.g_ort.zero_()
            tri_ach_meta, tri_gaba_meta, tri_glucl_meta = self._tree_d_ach, self._tree_d_gaba, self._tree_d_glucl
            inv_cd_eff = self.inv_cd_trunk
            g_ld_eff = self.g_ld_trunk
            g_ld_el_eff = self.g_ld_el_trunk
        else:
            tri = torch.sparse.mm(self.w_tri_gpu, self.sp_stack)
            tri_ach_raw = tri[:n]
            tri_gaba_raw = tri[n : 2 * n]
            tri_glucl_raw = tri[2 * n :]
            if self._has_ort_csr:
                tri_ort_raw = torch.sparse.mm(self.w_ort_gpu, self.sp_stack)
                tri_gaba_pure = torch.clamp(tri_gaba_raw - tri_ort_raw, min=0.0)
                tri_gaba_ion = tri_gaba_pure * p_rdl_t
            else:
                tri_ort_raw = self._zero_col
                tri_gaba_pure = tri_gaba_raw
                m_gaba = torch.where(self.tau_gaba_vec < 3.0, self._ext_presyn_avail.new_ones(()), p_rdl_t)
                tri_gaba_ion = tri_gaba_pure * m_gaba
            tri_ach_meta, tri_gaba_meta, tri_glucl_meta = tri_ach_raw, tri_gaba_pure, tri_glucl_raw
            if self.enable_nmda and self._has_nmda_csr:
                tri_nmda_raw = torch.sparse.mm(self.w_nmda_gpu, self.sp_stack)
                torch.minimum(self.g_nmda * self.q_nmda + tri_nmda_raw, self._g_nmda_cap, out=self.g_nmda)
            elif not self.enable_nmda:
                self.g_nmda.zero_()

            tri_ach_ion = tri_ach_raw * p_nachr_t
            tri_glucl_ion = tri_glucl_raw * p_glucl_t
            self.g_ach_fast.mul_(self.q_ach_fast).addcmul_(self.f_ach_fast, tri_ach_ion, value=self.gamma_ach_fast)
            self.g_ach_slow.mul_(self.q_ach_slow).addcmul_(self.f_ach_slow, tri_ach_ion, value=self.gamma_ach_slow)
            self.g_gaba.mul_(self.q_gaba_vec).add_(tri_gaba_ion)
            if self._has_ort_csr:
                self.g_ort.mul_(self.q_ort).add_(tri_ort_raw, alpha=self.ort_charge_ratio)
            self.g_glucl.mul_(self.q_glucl).add_(tri_glucl_ion)

            self.g_ach_fast.add_(self._ext_ge, alpha=self.gamma_ach_fast)
            self.g_gaba.add_(self._ext_gi)
            self.g_glucl.add_(self._ext_g_glucl)
            self.g_ach.copy_(self.g_ach_fast + self.g_ach_slow)

            g_ach_d = self.g_ach
            g_ach_fast_d = self.g_ach_fast
            g_ach_slow_d = self.g_ach_slow
            g_gaba_d = self.g_gaba
            g_glucl_d = self.g_glucl
            g_ort_d = self.g_ort
            inv_cd_eff = self.inv_cd
            g_ld_eff = self.g_ld
            g_ld_el_eff = self.g_ld_el

        if self.enable_ou_noise:
            self.ge_bg.mul_(self.q_bg).add_(self.ou_drift_e).addcmul_(self.ou_std_e, self._xi_e).clamp_(min=0.0)
            self.gi_bg.mul_(self.q_bg).add_(self.ou_drift_i).addcmul_(self.ou_std_i, self._xi_i).clamp_(min=0.0)
        ge_bg_eff = self.ge_bg * p_nachr_t
        gi_bg_eff = self.gi_bg * p_rdl_t

        self._prepare_modulators_and_metabotropic_cg(
            tri_ach_meta, tri_gaba_meta, tri_glucl_meta, da_scale_t, oa_bath_t, ht_bath_t
        )

        self._igap_d.zero_()
        self._igap_s.zero_()
        self._ggap_d_tot.zero_()
        self._ggap_s_tot.zero_()
        if self.enable_gap_junctions:
            if self._gap_d_row.numel() > 0:
                self._igap_d.squeeze(1).index_add_(
                    0, self._gap_d_row, self._gap_d_val * self.v_dend_mV.index_select(0, self._gap_d_col)
                )
            if self._gap_s_row.numel() > 0:
                self._igap_s.squeeze(1).index_add_(
                    0, self._gap_s_row, self._gap_s_val * self.v_siz_mV.index_select(0, self._gap_s_col)
                )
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
                v_ap_eff = float(self.params.get("ap_rect_eff_mv", 18.0))
                vs_u_raw = self.v_siz_mV.index_select(0, self.rect_s_u)
                sp_u = self.last_spikes.index_select(0, self.rect_s_u) > 0.5
                vs_u = torch.where(sp_u, torch.full_like(vs_u_raw, v_ap_eff), vs_u_raw)
                vs_v = self.v_siz_mV.index_select(0, self.rect_s_v)
                g_r = self.rect_s_gmin + self.rect_s_gspan * torch.sigmoid((vs_u - vs_v - self.rect_v_half) * self.rect_inv_k)
                self._igap_s.squeeze(1).index_add_(0, self.rect_s_v, g_r * vs_u)
                self._igap_s.squeeze(1).index_add_(0, self.rect_s_u, g_r * vs_v)
                self._ggap_s_tot.squeeze(1).index_add_(0, self.rect_s_v, g_r)
                self._ggap_s_tot.squeeze(1).index_add_(0, self.rect_s_u, g_r)

        g_tonic_eff = self.g_tonic + self.g_tonic_ach * p_nachr_t
        nmda_mg_slope = self.nmda_mg_zdelta / max(15.0, float(self.nernst_rtf))

        sp, sp_f, a_eff, v_d_n, _, _, _ = _fused_unipolar_3comp_step(
            self._v_d, self._v_s, self._v_soma,
            self.m_a, self.h_a, self.m_shab, self.m_nap,
            self.m_cat, self.h_cat, self.m_cal, self.h_cal,
            self.r_ih, self.m_shk, self.h_shk, self.g_nar,
            self.ca_i, self.na_i, self.cl_i,
            self.e_gaba_vec, self.e_glucl_vec,
            self.g_bk, self.g_dsk, self.g_kcnq,
            self.ref, self.x_stp, self.u_stp,
            self._last_spikes_col, self._graded_release_col,
            g_ach_d, g_ach_fast_d, g_ach_slow_d, ge_bg_eff, g_tonic_eff, self._ge_mod,
            g_gaba_d, gi_bg_eff, g_glucl_d, g_ort_d, self.g_nmda, self.nmda_unblock,
            self.g_ach, self.g_gaba, self.g_glucl, self.g_ort,
            self._tree_g_eff, self._tree_i_rev, self._tree_i_nmda_pA, self._tree_ca_branch_mean,
            g_ld_eff, g_ld_el_eff, self.g_ld, self._ggap_d_tot, self._igap_d,
            self.g_ls, self.g_ls_el, self._ggap_s_tot, self._igap_s,
            self.g_lsoma, self.g_lsoma_el, self.g_cbf, self.inv_csoma, self.soma_spikelet,
            self._gk_dend_mod, self._gk_extra, self._axo_presyn_gate,
            self.g_c, inv_cd_eff, self.inv_cs, self.v_rst, self.v_th, self.t_ref,
            self.is_spiking_bool, self.is_graded_bool,
            self.dg_bk, self.dg_dsk, self.dg_kcnq,
            self.gbar_a, self.gbar_shab, self.gbar_nap, self.nap_v_half_vec, self.dg_nar_1ms,
            self.gbar_cat, self.gbar_cal, self.gbar_ih, self.gbar_shaker, self.gbar_kna,
            self.ipump_max, self.k_ext_neuron_mM, self.ca_frac_ach,
            self.u_stp_0, self.inv_u_stp_0, self.has_fac_stp,
            self.grade_gain, self.grade_v_half, self.grade_inv_k, self.grade_r_rest,
            self._ext_i_d_pA, self._ext_i_s_pA, self._ext_i_soma_pA,
            self._ext_g_opto, self._ext_i_opto_rev, self._ext_g_opto_cl,
            True, has_opto, tree_active, self.enable_stp,
            self.q_bk, self._q_dsk_vec, self._q_kcnq_vec,
            self.shal_v_half_m, self.shal_inv_k_m, self.shal_v_half_h, self.shal_inv_k_h, self.q_ma, self.q_ha,
            self.shab_v_half, self.shab_inv_k, self.q_shab,
            self.nap_inv_k, self.q_nap, self.q_nar,
            self.cat_v_half_m, self.cat_inv_k_m, self.q_cat_m, self.cat_v_half_h, self.cat_inv_k_h, self.q_cat_h, self._cat_rel_gain_vec,
            self.cal_v_half, self.cal_inv_k, self.q_cal, self.q_cal_cdi, self.cal_cdi_k,
            self.q_ca_i, self.ca_i_rest, self.f_ca_ach_fast,
            self.ih_v_half_vec, self.ih_inv_k, self.q_ih,
            self.shk_v_half_m, self.shk_inv_k_m, self.shk_v_half_h, self.shk_inv_k_h, self.shk_h_floor, self.q_shk_m, self.q_shk_h,
            self.kna_k3, self.kna_nap_micro, self.na_influx_gain, self.nmda_ca_frac, self._tree_trunk_frac,
            self.na_i_rest, self.na_k3, self.na_phi_rest, self.na_spike_load, self.q_na_pump,
            self.cl_i_rest, self.cl_ext_mM, self.q_kcc,
            self.nmda_mg_coeff, nmda_mg_slope, self.enable_nmda,
            self.nernst_rtf, self.e_na, self.e_ca, self.e_h, self.e_k,
            self.graded_rrp_beta, self._stp_x_floor_vec,
            1.0, 1.0, 1.0, 1.0,
            self.q_rec_stp, self.q_fac_stp,
        )

        if tree_active:
            self._dendrite_tree.finalize_from_trunk(v_d_n)

        if d_bins > 1:
            self._sp_stack_tmp.copy_(self.sp_stack[:-n])
            self.sp_stack[n:].copy_(self._sp_stack_tmp)
        self.sp_stack[:n].copy_(a_eff)

        if self.enable_machrb and self.n_kc > 0:
            self._sp_kc_col.copy_(sp_f.index_select(0, self.kc_i))
            if has_presyn_block:
                self._sp_kc_col.mul_(self._ext_presyn_avail.index_select(0, self.kc_i))
            self.gk_machrb.mul_(self.q_machrb).add_(torch.sparse.mm(self.w_machrb_gpu, self._sp_kc_col))

        self._update_dn_an_defensive_monitors()
        if self.enable_neuromodulators:
            sp_1d = (self.last_spikes * self._ext_presyn_avail.squeeze(1)) if has_presyn_block else self.last_spikes
            for c_t, q_c, src, gain_v in (
                (self.c_oa_vuma1, self.q_oa_vuma1, self.oa_vuma1_src, 0.05),
                (self.c_oa_optic, self.q_oa_optic, self.oa_optic_src, 0.05),
                (self.c_5ht_al, self.q_5ht_al, self.s5ht_al_src, 0.05),
                (self.c_5ht_cx, self.q_5ht_cx, self.s5ht_cx_src, 0.05),
                (self.c_tyr, self.q_tyr, self.tyr_src, 0.05),
            ):
                c_t.mul_(q_c)
                if src.numel() > 0:
                    c_t.add_(sp_1d.index_select(0, src).mean(), alpha=gain_v)
            for c_t, q_c, src in (
                (self.c_da_cx, self.q_da_cx, self.da_cx_src),
                (self.c_da_fb, self.q_da_fb, self.da_fb_src),
                (self.c_da_ppl2, self.q_da_ppl2, self.da_ppl2_src),
            ):
                c_t.mul_(q_c)
                if src.numel() > 0:
                    c_t.add_(sp_1d.index_select(0, src).mean() * (0.05 * da_scale_t))
            oa_an_boost = self.an_broadcast_gains[0]
            self.c_oa_vuma1.add_(oa_an_boost, alpha=0.025)
            self.c_oa_optic.add_(oa_an_boost, alpha=0.025)

        if self._epg_idx_t.numel() > 0:
            self._epg_trace.mul_(self.q_epg_rate).add_(self.last_spikes.index_select(0, self._epg_idx_t))
        self.sp_cnt.add_(sp.to(dtype=torch.int32))
        if self.enable_siz_homeostasis:
            self._homeo_sp_acc.add_(sp_f)

        self._ext_ge.zero_()
        self._ext_gi.zero_()
        self._ext_g_glucl.zero_()
        self._ext_i_d_pA.zero_()
        self._ext_i_s_pA.zero_()
        self._ext_i_soma_pA.zero_()
        self._gk_extra_ext.zero_()
        if has_opto:
            self._ext_g_opto.zero_()
            self._ext_i_opto_rev.zero_()
            self._ext_g_opto_cl.zero_()
        if has_presyn_block:
            self._ext_presyn_avail.fill_(1.0)

    @torch.no_grad()
    def _capture_engine_cuda_graph(self, cg_key: tuple[bool, bool, bool]) -> bool:
        """Capture Win32-safe engine CUDA Graph on a dedicated warmup stream with exact zero side effects."""
        tree_active, has_opto, has_presyn_block = cg_key
        snap_keys = (
            "_v_d", "_v_s", "_v_soma", "m_a", "h_a", "m_shab", "m_nap",
            "m_cat", "h_cat", "m_cal", "h_cal", "r_ih", "m_shk", "h_shk", "g_nar",
            "ca_i", "na_i", "cl_i", "e_gaba_vec", "e_glucl_vec",
            "g_bk", "g_dsk", "g_kcnq", "ref", "x_stp", "u_stp",
            "_last_spikes_col", "_graded_release_col",
            "g_ach", "g_ach_fast", "g_ach_slow", "g_gaba", "g_glucl", "g_ort", "g_nmda", "nmda_unblock",
            "g_ach_ext", "g_gaba_ext", "g_glucl_ext",
            "r_gabab_on", "r_gabab", "r_mglura", "r_machra",
            "ge_bg", "gi_bg", "sp_stack", "gk_machrb", "_epg_trace",
            "_ge_mod", "_gk_extra", "_gk_dend_mod", "_axo_presyn_gate", "_feco_hook_efference_shunt",
            "c_oa_vuma1", "c_oa_optic", "c_5ht_al", "c_5ht_cx", "c_da_cx", "c_da_fb", "c_da_ppl2", "c_tyr",
            "oa_optic_gain", "dn_coord_rates", "an_state_rates", "an_broadcast_gains",
            "defensive_state", "_dn_lat_girk", "sp_cnt", "_homeo_sp_acc", "ih_v_half_vec",
            "_ext_ge", "_ext_gi", "_ext_g_glucl", "_ext_i_d_pA", "_ext_i_s_pA", "_ext_i_soma_pA", "_gk_extra_ext",
            "_ext_g_opto", "_ext_i_opto_rev", "_ext_g_opto_cl", "_ext_presyn_avail",
        )
        snaps = {k: getattr(self, k).clone() for k in snap_keys}
        snap_tree = (
            (self._dendrite_tree.v_branch_mV.clone(), self._dendrite_tree.i_trunk_pA.clone())
            if tree_active
            else None
        )
        try:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run_engine_1ms_core(tree_active, has_opto, has_presyn_block)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._run_engine_1ms_core(tree_active, has_opto, has_presyn_block)
            self._cg_map[cg_key] = graph
            ok = True
        except RuntimeError:
            self._cg_map.clear()
            self._cg_failed = True
            ok = False
        finally:
            for k, v in snaps.items():
                getattr(self, k).copy_(v)
            if snap_tree is not None:
                self._dendrite_tree.v_branch_mV.copy_(snap_tree[0])
                self._dendrite_tree.i_trunk_pA.copy_(snap_tree[1])
        return ok

    @torch.no_grad()
    def step_1ms(self, mb_plasticity: Any = None) -> torch.Tensor:
        """Advance the entire MaleCNS unipolar 3-compartment neural engine by 1.0 ms."""
        n = self.num_neurons
        d_bins = self.n_delay_bins
        tree_active = bool(self._tree_active_this_step and (self._dendrite_tree is not None))
        pharm_on = self._is_pharm_active()

        # Win32-safe CUDA Graph fast path (OU noise drawn outside graph; full drug/bath/modulator support)
        if (
            self.use_cuda_graph
            and (not self._cg_failed)
            and self.device.type == "cuda"
            and (not self.enable_spontaneous_minis)
            and (not self.enable_quantal_noise)
            and self.pharm_para_avail >= 1.0
            and self.pharm_cav12_avail >= 1.0
            and self.pharm_cav3_avail >= 1.0
            and self.pharm_ca_rel_avail >= 1.0
            and self.chill_coma_paralysis <= 0.05
            and (not torch.cuda.is_current_stream_capturing())
        ):
            if self.enable_ou_noise:
                self._xi_e.normal_(generator=self.gen)
                self._xi_i.normal_(generator=self.gen)
            sc = self._cg_scalars_cpu
            sc[0] = float(self.pharm_nachr_avail) if pharm_on else 1.0
            sc[1] = float(self.pharm_rdl_avail) if pharm_on else 1.0
            sc[2] = float(self.pharm_glucl_avail) if pharm_on else 1.0
            sc[3] = float(self.pharm_da_synth_scale) if pharm_on else 1.0
            sc[4] = float(self.pharm_oa_bath) if pharm_on else 0.0
            sc[5] = float(self.pharm_5ht_bath) if pharm_on else 0.0
            self._cg_scalars.copy_(sc, non_blocking=True)
            cg_key = (tree_active, bool(self._has_ext_opto), bool(self._has_ext_presyn_block))
            graph = self._cg_map.get(cg_key)
            if graph is None:
                if self._capture_engine_cuda_graph(cg_key):
                    graph = self._cg_map.get(cg_key)
            if graph is not None:
                try:
                    graph.replay()
                    if tree_active:
                        self._tree_active_this_step = False
                    if self.enable_siz_homeostasis:
                        self._homeo_step_mod += 1
                        if self._homeo_step_mod >= 50:
                            self._homeo_step_mod = 0
                            self.step_siz_homeostasis(0.050 * self.dt_ms)
                    self._has_ext_input = False
                    self._has_ext_opto = False
                    self._has_ext_presyn_block = False
                    self._has_gk_ext = False
                    self._glia_injected_ek_leak = False
                    self.sim_time_ms += self.dt_ms
                    if mb_plasticity is not None:
                        mb_plasticity.step_1ms(self)
                    return self.last_spikes
                except RuntimeError:
                    self._cg_map.clear()
                    self._cg_failed = True

        # 1. Chemical synaptic propagation (5-kinetics: nAChR_fast 2.0ms, nAChR_slow 8.5ms, Ort 1.6ms, Rdl 7.5ms, GluCla 12.0ms)
        if tree_active:
            self.g_ach_ext.mul_(self.q_ach)
            self.g_gaba_ext.mul_(self.q_gaba_vec)
            self.g_glucl_ext.mul_(self.q_glucl)
            if self._has_ext_input:
                self.g_ach_ext.add_(self._ext_ge)
                self.g_gaba_ext.add_(self._ext_gi)
                self.g_glucl_ext.add_(self._ext_g_glucl)
            if self.enable_spontaneous_minis:
                self._inject_spontaneous_minis(tree_active=True, pharm_on=pharm_on)
            g_ach_d = self.g_ach_ext
            g_ach_fast_d = self.g_ach_ext
            g_ach_slow_d = self._zero_col
            g_gaba_d = self.g_gaba_ext
            g_glucl_d = self.g_glucl_ext
            g_ort_d = self._zero_col

            tree = self._dendrite_tree
            self.g_ach_fast.copy_(tree.g_ach_fast_branch.sum(dim=1, keepdim=True) + self.g_ach_ext)
            self.g_ach_slow.copy_(tree.g_ach_slow_branch.sum(dim=1, keepdim=True))
            self.g_ach.copy_(self.g_ach_fast + self.g_ach_slow)
            self.g_gaba.copy_(tree.g_gaba_branch.sum(dim=1, keepdim=True) + self.g_gaba_ext)
            self.g_glucl.copy_(tree.g_glucl_branch.sum(dim=1, keepdim=True) + self.g_glucl_ext)
            if tree._has_ort_branch:
                self.g_ort.copy_(tree.g_ort_branch.sum(dim=1, keepdim=True))
            else:
                self.g_ort.zero_()
            tri_ach_meta, tri_gaba_meta, tri_glucl_meta = self._tree_d_ach, self._tree_d_gaba, self._tree_d_glucl
            inv_cd_eff = self.inv_cd_trunk
            g_ld_eff = self.g_ld_trunk
            g_ld_el_eff = self.g_ld_el_trunk
        else:
            tri = torch.sparse.mm(self.w_tri_gpu, self.sp_stack)
            tri_ach_raw = tri[:n]
            tri_gaba_raw = tri[n : 2 * n]
            tri_glucl_raw = tri[2 * n :]

            if self._has_ort_csr:
                tri_ort_raw = torch.sparse.mm(self.w_ort_gpu, self.sp_stack)
                tri_gaba_pure = torch.clamp(tri_gaba_raw - tri_ort_raw, min=0.0)
            else:
                tri_ort_raw = self._zero_col
                tri_gaba_pure = tri_gaba_raw

            # Pass pure GABA (post-Ort subtraction) to metabotropic GABA_B so Ort never cross-activates GABA_B!
            tri_ach_meta, tri_gaba_meta, tri_glucl_meta = tri_ach_raw, tri_gaba_pure, tri_glucl_raw

            if self.enable_nmda and self._has_nmda_csr:
                tri_nmda_raw = torch.sparse.mm(self.w_nmda_gpu, self.sp_stack)
                torch.minimum(self.g_nmda * self.q_nmda + tri_nmda_raw, self._g_nmda_cap, out=self.g_nmda)
            elif not self.enable_nmda:
                self.g_nmda.zero_()

            # Apply ionotropic pharmacology scaling cleanly (sparing Ort, GABA_B, mAChR-A, sensory _ext_ge & opsins!)
            if pharm_on:
                tri_ach_ion = tri_ach_raw * self.pharm_nachr_avail if self.pharm_nachr_avail < 1.0 else tri_ach_raw
                if self.pharm_rdl_avail < 1.0:
                    if self._has_ort_csr:
                        tri_gaba_ion = tri_gaba_pure * self.pharm_rdl_avail
                    else:
                        m_gaba = torch.where(
                            self.tau_gaba_vec < 3.0,
                            torch.ones_like(self.tau_gaba_vec),
                            torch.full_like(self.tau_gaba_vec, self.pharm_rdl_avail),
                        )
                        tri_gaba_ion = tri_gaba_pure * m_gaba
                else:
                    tri_gaba_ion = tri_gaba_pure
                tri_glucl_ion = tri_glucl_raw * self.pharm_glucl_avail if self.pharm_glucl_avail < 1.0 else tri_glucl_raw
            else:
                tri_ach_ion = tri_ach_raw
                tri_gaba_ion = tri_gaba_pure
                tri_glucl_ion = tri_glucl_raw

            # Charge-conserving fast (2.0 ms) / slow (8.5 ms) nAChR subunit split
            self.g_ach_fast.mul_(self.q_ach_fast).addcmul_(self.f_ach_fast, tri_ach_ion, value=self.gamma_ach_fast)
            self.g_ach_slow.mul_(self.q_ach_slow).addcmul_(self.f_ach_slow, tri_ach_ion, value=self.gamma_ach_slow)
            self.g_gaba.mul_(self.q_gaba_vec).add_(tri_gaba_ion)
            if self._has_ort_csr:
                self.g_ort.mul_(self.q_ort).add_(tri_ort_raw, alpha=self.ort_charge_ratio)
            self.g_glucl.mul_(self.q_glucl).add_(tri_glucl_ion)

            if self._has_ext_input:
                # External sensory/rig conductance (_ext_ge) uses fast cation channel kinetics with exact 100% v1.2 steady-state charge!
                self.g_ach_fast.add_(self._ext_ge, alpha=self.gamma_ach_fast)
                self.g_gaba.add_(self._ext_gi)
                self.g_glucl.add_(self._ext_g_glucl)
            self.g_ach.copy_(self.g_ach_fast + self.g_ach_slow)
            if self.enable_spontaneous_minis:
                self._inject_spontaneous_minis(tree_active=False, pharm_on=pharm_on)

            g_ach_d = self.g_ach
            g_ach_fast_d = self.g_ach_fast
            g_ach_slow_d = self.g_ach_slow
            g_gaba_d = self.g_gaba
            g_glucl_d = self.g_glucl
            g_ort_d = self.g_ort
            inv_cd_eff = self.inv_cd
            g_ld_eff = self.g_ld
            g_ld_el_eff = self.g_ld_el

        # 2. Uniform inhibitable OU miniature synaptic conductance background
        if self.enable_ou_noise:
            self._xi_e.normal_(generator=self.gen)
            self._xi_i.normal_(generator=self.gen)
            self.ge_bg.mul_(self.q_bg).add_(self.ou_drift_e).addcmul_(self.ou_std_e, self._xi_e).clamp_(min=0.0)
            self.gi_bg.mul_(self.q_bg).add_(self.ou_drift_i).addcmul_(self.ou_std_i, self._xi_i).clamp_(min=0.0)
        ge_bg_eff = self.ge_bg * self.pharm_nachr_avail if (pharm_on and self.pharm_nachr_avail < 1.0) else self.ge_bg
        gi_bg_eff = self.gi_bg * self.pharm_rdl_avail if (pharm_on and self.pharm_rdl_avail < 1.0) else self.gi_bg

        # 3-4. Slow metabotropic receptors (from pre-pharm raw NT!), signed GPCRs, mAChR-B & axo-axonic bouton gates
        self._prepare_modulators_and_metabotropic(tri_ach_meta, tri_gaba_meta, tri_glucl_meta)

        # 5. Pan-CNS Ohmic (fast COO index_add_, 9.65x faster on CUDA!) + Rectifying ShakB Electrical Gap-Junction Laplacian
        self._igap_d.zero_()
        self._igap_s.zero_()
        self._ggap_d_tot.zero_()
        self._ggap_s_tot.zero_()
        if self.enable_gap_junctions:
            if self._gap_d_row.numel() > 0:
                self._igap_d.squeeze(1).index_add_(
                    0, self._gap_d_row, self._gap_d_val * self.v_dend_mV.index_select(0, self._gap_d_col)
                )
            if self._gap_s_row.numel() > 0:
                self._igap_s.squeeze(1).index_add_(
                    0, self._gap_s_row, self._gap_s_val * self.v_siz_mV.index_select(0, self._gap_s_col)
                )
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
                # Compact edge-only gather (zero full-N allocation!): project +18 mV charge-matched axonal AP on spike
                v_ap_eff = float(self.params.get("ap_rect_eff_mv", 18.0))
                vs_u_raw = self.v_siz_mV.index_select(0, self.rect_s_u)
                sp_u = self.last_spikes.index_select(0, self.rect_s_u) > 0.5
                vs_u = torch.where(sp_u, torch.full_like(vs_u_raw, v_ap_eff), vs_u_raw)
                vs_v = self.v_siz_mV.index_select(0, self.rect_s_v)
                g_r = self.rect_s_gmin + self.rect_s_gspan * torch.sigmoid((vs_u - vs_v - self.rect_v_half) * self.rect_inv_k)
                self._igap_s.squeeze(1).index_add_(0, self.rect_s_v, g_r * vs_u)
                self._igap_s.squeeze(1).index_add_(0, self.rect_s_u, g_r * vs_v)
                self._ggap_s_tot.squeeze(1).index_add_(0, self.rect_s_v, g_r)
                self._ggap_s_tot.squeeze(1).index_add_(0, self.rect_s_u, g_r)

        # 6-9. TorchScript-fused Unipolar 3-Compartment + Active Channels + Pump/KCC + STP/Graded Release
        if self.chill_coma_paralysis > 0.05:
            eff_para_avail = self.pharm_para_avail * (1.0 - 0.88 * self.chill_coma_paralysis)
            eff_ca_rel_avail = self.pharm_ca_rel_avail * (1.0 - 0.70 * self.chill_coma_paralysis)
        else:
            eff_para_avail = self.pharm_para_avail
            eff_ca_rel_avail = self.pharm_ca_rel_avail

        g_tonic_eff = (
            self.g_tonic + self.g_tonic_ach * self.pharm_nachr_avail
            if (pharm_on and self.pharm_nachr_avail < 1.0)
            else self.g_tonic + self.g_tonic_ach
        )
        nmda_mg_slope = self.nmda_mg_zdelta / max(15.0, float(self.nernst_rtf))

        sp, sp_f, a_eff, v_d_n, p_rel_pre, r_grade_det, r_cat_burst = _fused_unipolar_3comp_step(
            self._v_d,
            self._v_s,
            self._v_soma,
            self.m_a,
            self.h_a,
            self.m_shab,
            self.m_nap,
            self.m_cat,
            self.h_cat,
            self.m_cal,
            self.h_cal,
            self.r_ih,
            self.m_shk,
            self.h_shk,
            self.g_nar,
            self.ca_i,
            self.na_i,
            self.cl_i,
            self.e_gaba_vec,
            self.e_glucl_vec,
            self.g_bk,
            self.g_dsk,
            self.g_kcnq,
            self.ref,
            self.x_stp,
            self.u_stp,
            self._last_spikes_col,
            self._graded_release_col,
            g_ach_d,
            g_ach_fast_d,
            g_ach_slow_d,
            ge_bg_eff,
            g_tonic_eff,
            self._ge_mod,
            g_gaba_d,
            gi_bg_eff,
            g_glucl_d,
            g_ort_d,
            self.g_nmda,
            self.nmda_unblock,
            self.g_ach,
            self.g_gaba,
            self.g_glucl,
            self.g_ort,
            self._tree_g_eff,
            self._tree_i_rev,
            self._tree_i_nmda_pA,
            self._tree_ca_branch_mean,
            g_ld_eff,
            g_ld_el_eff,
            self.g_ld,
            self._ggap_d_tot,
            self._igap_d,
            self.g_ls,
            self.g_ls_el,
            self._ggap_s_tot,
            self._igap_s,
            self.g_lsoma,
            self.g_lsoma_el,
            self.g_cbf,
            self.inv_csoma,
            self.soma_spikelet,
            self._gk_dend_mod,
            self._gk_extra,
            self._axo_presyn_gate,
            self.g_c,
            inv_cd_eff,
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
            self.gbar_shab,
            self.gbar_nap,
            self.nap_v_half_vec,
            self.dg_nar_1ms,
            self.gbar_cat,
            self.gbar_cal,
            self.gbar_ih,
            self.gbar_shaker,
            self.gbar_kna,
            self.ipump_max,
            self.k_ext_neuron_mM,
            self.ca_frac_ach,
            self.u_stp_0,
            self.inv_u_stp_0,
            self.has_fac_stp,
            self.grade_gain,
            self.grade_v_half,
            self.grade_inv_k,
            self.grade_r_rest,
            self._ext_i_d_pA,
            self._ext_i_s_pA,
            self._ext_i_soma_pA,
            self._ext_g_opto,
            self._ext_i_opto_rev,
            self._ext_g_opto_cl,
            self._has_ext_input,
            self._has_ext_opto,
            tree_active,
            self.enable_stp,
            self.q_bk,
            self._q_dsk_vec,
            self._q_kcnq_vec,
            self.shal_v_half_m,
            self.shal_inv_k_m,
            self.shal_v_half_h,
            self.shal_inv_k_h,
            self.q_ma,
            self.q_ha,
            self.shab_v_half,
            self.shab_inv_k,
            self.q_shab,
            self.nap_inv_k,
            self.q_nap,
            self.q_nar,
            self.cat_v_half_m,
            self.cat_inv_k_m,
            self.q_cat_m,
            self.cat_v_half_h,
            self.cat_inv_k_h,
            self.q_cat_h,
            self._cat_rel_gain_vec,
            self.cal_v_half,
            self.cal_inv_k,
            self.q_cal,
            self.q_cal_cdi,
            self.cal_cdi_k,
            self.q_ca_i,
            self.ca_i_rest,
            self.f_ca_ach_fast,
            self.ih_v_half_vec,
            self.ih_inv_k,
            self.q_ih,
            self.shk_v_half_m,
            self.shk_inv_k_m,
            self.shk_v_half_h,
            self.shk_inv_k_h,
            self.shk_h_floor,
            self.q_shk_m,
            self.q_shk_h,
            self.kna_k3,
            self.kna_nap_micro,
            self.na_influx_gain,
            self.nmda_ca_frac,
            self._tree_trunk_frac,
            self.na_i_rest,
            self.na_k3,
            self.na_phi_rest,
            self.na_spike_load,
            self.q_na_pump,
            self.cl_i_rest,
            self.cl_ext_mM,
            self.q_kcc,
            self.nmda_mg_coeff,
            nmda_mg_slope,
            self.enable_nmda,
            self.nernst_rtf,
            self.e_na,
            self.e_ca,
            self.e_h,
            self.e_k,
            self.graded_rrp_beta,
            self._stp_x_floor_vec,
            eff_para_avail,
            self.pharm_cav12_avail,
            self.pharm_cav3_avail,
            eff_ca_rel_avail,
            self.q_rec_stp,
            self.q_fac_stp,
        )

        # Optional O(N) polyadic Binomial evoked quantal release & ribbon shot noise (unbiased mean 1.0, 0 CUDA syncs!)
        if self.enable_quantal_noise:
            a_eff, r_grade_q = self._apply_quantal_release_noise(sp_f, p_rel_pre, r_grade_det, r_cat_burst)
            self._graded_release_col.copy_((r_grade_q + r_cat_burst) * self._axo_presyn_gate * eff_ca_rel_avail)

        # Back-substitute implicit Schur branch potentials `V_b^{n+1} = alpha_b + beta_b * V_dend^{n+1}`
        if tree_active:
            self._dendrite_tree.finalize_from_trunk(v_d_n)
            self._tree_active_this_step = False

        # 10. Fast 2-copy D-ms contiguous delay stack shift (2.75x faster than 7 slice copies on CUDA!)
        if d_bins > 1:
            self._sp_stack_tmp.copy_(self.sp_stack[:-n])
            self.sp_stack[n:].copy_(self._sp_stack_tmp)
        self.sp_stack[:n].copy_(a_eff)

        # 11. Update KC mAChR-B slow GIRK K+ trace
        if self.enable_machrb and self.n_kc > 0:
            self._sp_kc_col.copy_(sp_f.index_select(0, self.kc_i))
            if self._has_ext_presyn_block:
                self._sp_kc_col.mul_(self._ext_presyn_avail.index_select(0, self.kc_i))
            self.gk_machrb.mul_(self.q_machrb).add_(torch.sparse.mm(self.w_machrb_gpu, self._sp_kc_col))

        # 12. Update DN/AN/defensive zero-sync GPU monitors & wireless GPCR pools from live spikes
        self._update_dn_an_defensive_monitors()
        self._update_wireless_gpcr_pools()

        # 13. Update EPG compass smoothed firing trace & cumulative spike counts
        if self._epg_idx_t.numel() > 0:
            self._epg_trace.mul_(self.q_epg_rate).add_(self.last_spikes.index_select(0, self._epg_idx_t))
        self.sp_cnt.add_(sp.to(dtype=torch.int32))
        if self.enable_siz_homeostasis:
            self._homeo_sp_acc.add_(sp_f)
            self._homeo_step_mod += 1
            if self._homeo_step_mod >= 50:
                self._homeo_step_mod = 0
                self.step_siz_homeostasis(0.050 * self.dt_ms)

        # 14. Clear external staging buffers for next step
        if self._has_ext_input:
            self._ext_ge.zero_()
            self._ext_gi.zero_()
            self._ext_g_glucl.zero_()
            self._ext_i_d_pA.zero_()
            self._ext_i_s_pA.zero_()
            self._ext_i_soma_pA.zero_()
            self._has_ext_input = False
        if self._has_ext_opto:
            self._ext_g_opto.zero_()
            self._ext_i_opto_rev.zero_()
            self._ext_g_opto_cl.zero_()
            self._has_ext_opto = False
        if self._has_ext_presyn_block:
            self._ext_presyn_avail.fill_(1.0)
            self._has_ext_presyn_block = False
        if self._has_gk_ext:
            self._gk_extra_ext.zero_()
            self._has_gk_ext = False
        self._glia_injected_ek_leak = False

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
        """Serialize complete unipolar biophysical, staged external buffers & RNG state for 0.0-drift checkpointing."""
        tensor_keys = (
            "_v_d", "_v_s", "_v_soma",
            "m_a", "h_a", "m_shab", "m_nap", "m_cat", "h_cat", "m_cal", "h_cal", "r_ih", "m_shk", "h_shk", "g_nar",
            "ca_i", "na_i", "cl_i", "k_ext_neuron_mM", "e_gaba_vec", "e_glucl_vec",
            "g_bk", "g_dsk", "g_kcnq", "ref",
            "g_ach", "g_ach_fast", "g_ach_slow", "g_gaba", "g_glucl", "g_ort", "g_nmda", "nmda_unblock",
            "g_ach_ext", "g_gaba_ext", "g_glucl_ext",
            "r_gabab_on", "r_gabab", "r_mglura", "r_machra",
            "ge_bg", "gi_bg",
            "sp_stack", "_last_spikes_col", "_graded_release_col",
            "x_stp", "u_stp", "gk_machrb", "_epg_trace",
            "c_oa_vuma1", "c_oa_optic", "c_5ht_al", "c_5ht_cx",
            "c_da_cx", "c_da_fb", "c_da_ppl2", "c_tyr",
            "oa_optic_gain", "sp_cnt",
            "dn_coord_rates", "an_state_rates", "an_broadcast_gains", "defensive_state", "_dn_lat_girk",
            "r_homeo_hz", "s_para", "s_siz", "s_exon_l", "_homeo_sp_acc", "_op_vth_shift",
            "_ge_mod", "_gk_extra", "_gk_dend_mod", "_axo_presyn_gate", "_feco_hook_efference_shunt",
            "_tree_ca_branch_mean",
            # Staged post-engine external buffers (preserve MB/Pan/Body/Opto inputs across save/load!)
            "_ext_ge", "_ext_gi", "_ext_g_glucl",
            "_ext_i_d_pA", "_ext_i_s_pA", "_ext_i_soma_pA",
            "_ext_g_opto", "_ext_i_opto_rev", "_ext_g_opto_cl",
            "_ext_presyn_avail",
            "_gk_extra_ext",
        )
        tensors = {k: getattr(self, k).detach().cpu().clone() for k in tensor_keys}
        tensors["_ext_flags_t"] = torch.tensor(
            [
                1 if self._has_ext_input else 0,
                1 if self._has_gk_ext else 0,
                1 if self._has_ext_opto else 0,
                1 if self._glia_injected_ek_leak else 0,
                1 if self._has_ext_presyn_block else 0,
            ],
            dtype=torch.int8,
        )
        tensors["_homeo_step_mod_t"] = torch.tensor([int(self._homeo_step_mod)], dtype=torch.int64)
        tensors["_w4_scalars_t"] = torch.tensor(
            [float(self.chill_coma_paralysis), float(self._locomotor_speed_mm_s)],
            dtype=torch.float64,
        )
        tensors["_engine_v153_flags_t"] = torch.tensor(
            [
                1 if self.enable_bilateral_em_completeness_scaling else 0,
                1 if self.enable_intrinsic_cell_diversity else 0,
            ],
            dtype=torch.int8,
        )
        return {
            "preset": self.preset,
            "num_neurons": self.num_neurons,
            "sim_time_ms": float(self.sim_time_ms),
            "body_temp_c": float(self.body_temp_c),
            "chill_coma_paralysis": float(self.chill_coma_paralysis),
            "homeo_step_mod": int(self._homeo_step_mod),
            "seed": int(self.seed),
            "rng_state": self.gen.get_state().cpu().clone(),
            "tensors": tensors,
            "w_tri_km_vals": (
                self.w_tri_gpu.values().index_select(0, self.km_csr_pos).detach().cpu().clone()
                if self.km_csr_pos.numel() > 0
                else torch.zeros(0, dtype=torch.float32)
            ),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete biophysical, staged external & RNG state with exact 0.0 reload drift."""
        if int(state["num_neurons"]) != self.num_neurons:
            raise ValueError(
                f"State neuron count mismatch: state has {state['num_neurons']}, engine has {self.num_neurons}"
            )
        if "body_temp_c" in state:
            self.set_body_temperature_c(float(state["body_temp_c"]), force=True)

        tensors = state["tensors"]
        for k, val in tensors.items():
            if k in ("_ext_flags_t", "_homeo_step_mod_t", "_w4_scalars_t", "_engine_v153_flags_t"):
                continue
            if hasattr(self, k):
                dst_t = getattr(self, k)
                src_t = val.to(device=self.device)
                if dst_t.shape == src_t.shape:
                    dst_t.copy_(src_t)

        # Backward-compat fallbacks when loading legacy v1.2/v1.3 checkpoints
        if "g_ach_fast" not in tensors:
            self.g_ach_fast.copy_(self.g_ach * self.f_ach_fast)
            self.g_ach_slow.copy_(self.g_ach * self.f_ach_slow)
        if "g_ort" not in tensors:
            self.g_ort.zero_()
        if "g_nmda" not in tensors:
            self.g_nmda.zero_()
        if "g_glucl_ext" not in tensors:
            self.g_glucl_ext.zero_()
        if "h_cal" not in tensors:
            self.h_cal.copy_(self.cal_cdi_k / (self.cal_cdi_k + torch.clamp(self.ca_i, min=0.0)))
        if "g_nar" not in tensors:
            self.g_nar.zero_()
        if "s_exon_l" not in tensors:
            self.s_exon_l.copy_(self._s_exon_l_base)
        if "_tree_ca_branch_mean" not in tensors:
            self._tree_ca_branch_mean.copy_(self.ca_i)
        if "dn_coord_rates" not in tensors:
            self.dn_coord_rates.zero_()
        if "an_state_rates" not in tensors:
            self.an_state_rates.zero_()
        if "an_broadcast_gains" not in tensors:
            self.an_broadcast_gains.zero_()
        if "defensive_state" not in tensors:
            self.defensive_state.zero_()
        if "_dn_lat_girk" not in tensors:
            self._dn_lat_girk.zero_()
        if "_op_vth_shift" not in tensors:
            self._op_vth_shift.zero_()

        if "_w4_scalars_t" in tensors:
            w4s = tensors["_w4_scalars_t"].detach().cpu().reshape(-1).tolist()
            self.chill_coma_paralysis = float(w4s[0]) if len(w4s) > 0 else 0.0
            self._locomotor_speed_mm_s = float(w4s[1]) if len(w4s) > 1 else 0.0
        else:
            self.chill_coma_paralysis = float(state.get("chill_coma_paralysis", 0.0))
            self._locomotor_speed_mm_s = 0.0

        if "_homeo_step_mod_t" in tensors:
            self._homeo_step_mod = int(tensors["_homeo_step_mod_t"].reshape(-1)[0].item())
        else:
            self._homeo_step_mod = int(state.get("homeo_step_mod", 0))
        if "_engine_v153_flags_t" in tensors:
            ef = tensors["_engine_v153_flags_t"].reshape(-1).tolist()
            if len(ef) >= 2:
                self.enable_bilateral_em_completeness_scaling = bool(ef[0] != 0)
                self.enable_intrinsic_cell_diversity = bool(ef[1] != 0)
        self._apply_siz_homeostasis_scales()

        if self.km_csr_pos.numel() > 0 and "w_tri_km_vals" in state:
            km_v = state["w_tri_km_vals"]
            if km_v.numel() == self.km_csr_pos.numel():
                self.update_w_tri_values(self.km_csr_pos, km_v.to(device=self.device))

        rng_t = state["rng_state"].detach().cpu().to(dtype=torch.uint8).reshape(-1)
        if rng_t.numel() == self.gen.get_state().numel():
            try:
                self.gen.set_state(rng_t)
            except RuntimeError:
                self.gen.manual_seed(int(state["seed"]))
        else:
            self.gen.manual_seed(int(state["seed"]))
        self.sim_time_ms = float(state["sim_time_ms"])
        self.seed = int(state["seed"])

        # Restore staged external buffers when saved (v1.3 0.0-drift); only zero when loading legacy v1.2 checkpoints!
        if "_ext_flags_t" in tensors:
            fl = tensors["_ext_flags_t"].reshape(-1).tolist()
            self._has_ext_input = bool(fl[0] != 0) if len(fl) > 0 else False
            self._has_gk_ext = bool(fl[1] != 0) if len(fl) > 1 else False
            self._has_ext_opto = bool(fl[2] != 0) if len(fl) > 2 else False
            self._glia_injected_ek_leak = bool(fl[3] != 0) if len(fl) > 3 else False
            self._has_ext_presyn_block = bool(fl[4] != 0) if len(fl) > 4 else False
            if "_ext_presyn_avail" not in tensors or not self._has_ext_presyn_block:
                self._ext_presyn_avail.fill_(1.0)
        else:
            self._ext_ge.zero_()
            self._ext_gi.zero_()
            self._ext_g_glucl.zero_()
            self._ext_i_d_pA.zero_()
            self._ext_i_s_pA.zero_()
            self._ext_i_soma_pA.zero_()
            self._has_ext_input = False
            self._ext_g_opto.zero_()
            self._ext_i_opto_rev.zero_()
            self._ext_g_opto_cl.zero_()
            self._has_ext_opto = False
            self._ext_presyn_avail.fill_(1.0)
            self._has_ext_presyn_block = False
            self._gk_extra_ext.zero_()
            self._has_gk_ext = False
            self._glia_injected_ek_leak = False
        self._tree_active_this_step = False
