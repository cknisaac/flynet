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
from typing import Any, Sequence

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
    r_ih: torch.Tensor,
    m_shk: torch.Tensor,
    h_shk: torch.Tensor,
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
    ge_bg: torch.Tensor,
    g_tonic: torch.Tensor,
    ge_mod: torch.Tensor,
    g_gaba_d: torch.Tensor,
    gi_bg: torch.Tensor,
    g_glucl_d: torch.Tensor,
    g_ach_tot: torch.Tensor,
    g_gaba_tot: torch.Tensor,
    g_glucl_tot: torch.Tensor,
    g_tree_eff: torch.Tensor,
    i_tree_rev: torch.Tensor,
    tree_i_nmda_pA: torch.Tensor,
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
    gbar_cat: torch.Tensor,
    gbar_cal: torch.Tensor,
    gbar_ih: torch.Tensor,
    gbar_shaker: torch.Tensor,
    gbar_kna: torch.Tensor,
    ipump_max: torch.Tensor,
    k_ext_mM: torch.Tensor,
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
    has_ext_input: bool,
    tree_active: bool,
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
    shab_v_half: float,
    shab_inv_k: float,
    q_shab: float,
    nap_v_half: float,
    nap_inv_k: float,
    q_nap: float,
    cat_v_half_m: float,
    cat_inv_k_m: float,
    q_cat_m: float,
    cat_v_half_h: float,
    cat_inv_k_h: float,
    q_cat_h: float,
    cat_rel_gain: float,
    cal_v_half: float,
    cal_inv_k: float,
    q_cal: float,
    q_ca_i: float,
    ca_rest: float,
    ih_v_half: float,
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
    q_kcc: float,
    nernst_rtf: float,
    e_na: float,
    e_ca: float,
    e_h: float,
    e_k: float,
    graded_rrp_beta: float,
    q_rec_stp: torch.Tensor,
    q_fac_stp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """TorchScript-fused 1.0 ms Unipolar 3-Compartment + Active Channels + Pump/KCC + STP/Graded kernel."""
    # 1. Dynamic Nernst Cl- reversals (Hekmat-Scafe et al. 2006 kazachoc KCC)
    e_glucl_i = -nernst_rtf * torch.log(100.0 / torch.clamp(cl_i, 1.5, 45.0))
    e_gaba_i = -nernst_rtf * torch.log(100.0 / torch.clamp(cl_i + 0.95, 2.0, 46.0))
    e_gaba_vec.copy_(e_gaba_i)
    e_glucl_vec.copy_(e_glucl_i)

    # 2. Rush-Larsen somatodendritic & SIZ voltage-gated channels
    g_bk_d = g_bk * q_bk
    g_dsk_d = g_dsk * q_dsk
    g_kcnq_d = g_kcnq * q_kcnq

    # Somatodendritic Shal (Kv4) transient I_A (Diao et al. 2010; Pulver & Griffith 2010)
    # When MultiBranchDendriticTree is active, 85% of Shal & Dmca1D live on the 4 branches and 15% on the trunk!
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

    # Distal SIZ persistent Na+ I_NaP (Para exon-L; Lin et al. 2012)
    mn_inf = torch.sigmoid((v_s - nap_v_half) * nap_inv_k)
    m_nap_n = (m_nap - mn_inf) * q_nap + mn_inf
    g_nap = gbar_nap * m_nap_n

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
    g_cat = gbar_cat * (m_cat_n * m_cat_n) * h_cat_n

    # High-voltage Dmca1D / Cacophony L/N-type Ca2+ plateau current (Kadas et al. 2017)
    mcl_inf = torch.sigmoid((v_d - cal_v_half) * cal_inv_k)
    m_cal_n = (m_cal - mcl_inf) * q_cal + mcl_inf
    g_cal = (trunk_scale * gbar_cal) * (m_cal_n * m_cal_n)

    # Hyperpolarization-activated DmIh (HCN) sag current (Gonzalo-Gomez et al. 2012)
    rh_inf = torch.sigmoid(-(v_d - ih_v_half) * ih_inv_k)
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
    gk_d_mod_eff = (trunk_scale * gk_dend_mod) if tree_active else gk_dend_mod
    gk_d = g_a + g_shab + 0.30 * g_kna + gk_d_mod_eff
    g_ca_tot = g_cat + g_cal

    g_d_sum = g_ld_eff + ge_d + gi_d + g_glucl_d + gk_d + g_ca_tot + g_ih + ggap_d_tot + g_soma_eff + g_c
    i_d_rev = (
        g_ld_el_eff
        + gi_d * e_gaba_i
        + g_glucl_d * e_glucl_i
        + gk_d * e_k
        + g_ca_tot * e_ca
        + g_ih * e_h
        + igap_d
        + i_soma_rev
        - 0.40 * i_pump_out
    )
    if tree_active:
        g_d_sum = g_d_sum + g_tree_eff
        i_d_rev = i_d_rev + i_tree_rev

    gk_s = g_shaker + 0.70 * g_kna + g_bk_d + g_dsk_d + g_dsk_ca + g_kcnq_d + gk_siz_mod
    g_s_sum = g_ls + gk_s + g_nap + ggap_s_tot + g_c
    i_s_rev = g_ls_el + gk_s * e_k + g_nap * e_na + igap_s - 0.60 * i_pump_out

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

    sp = (~in_ref) & is_spiking_bool & (v_s_pre >= v_th)
    sp_f = sp.to(dtype=torch.float32)
    v_s_n = torch.where(sp, v_rst, v_s_pre)
    ref_n = torch.where(sp, t_ref, ref_d)

    # Finalize passive cell body potential + attenuated backpropagating spikelet (Gouwens & Wilson 2009)
    v_soma_n = torch.clamp(alpha_soma + beta_soma * v_d_n + sp_f * soma_spikelet, -85.0, 20.0)

    # 5. Update intracellular [Ca2+]_i, [Na+]_i, [Cl-]_i & spike-triggered K+ conductances
    g_bk_n = g_bk_d + sp_f * dg_bk
    g_dsk_n = g_dsk_d + sp_f * dg_dsk
    g_kcnq_n = g_kcnq_d + sp_f * dg_kcnq

    i_nmda_eff = tree_i_nmda_pA if tree_active else torch.zeros_like(v_d_n)
    i_ca_pA = g_ca_tot * torch.clamp(e_ca - v_d_n, min=0.0) + nmda_ca_frac * i_nmda_eff
    ca_i_n = torch.clamp((ca_i - ca_rest) * q_ca_i + ca_rest + 0.025 * i_ca_pA + 0.35 * sp_f, 0.02, 25.0)
    i_nap_pA = g_nap * torch.clamp(e_na - v_s_pre, min=0.0)
    i_cat_na_pA = 0.55 * (g_ach_tot * torch.clamp(-v_d_n, min=0.0) + i_nmda_eff)
    na_i_n = torch.clamp(
        (na_i - na_rest) * q_na_pump + na_rest + na_spike_load * sp_f + na_influx_gain * (i_nap_pA + i_cat_na_pA),
        8.0,
        45.0,
    )
    cl_eq = cl_rest * torch.clamp(k_ext_mM * (1.0 / 4.5), 0.75, 3.20)
    i_cl_in = (g_gaba_tot + gi_bg) * torch.clamp(v_d_n - e_gaba_i, min=0.0) + g_glucl_tot * torch.clamp(
        v_d_n - e_glucl_i, min=0.0
    )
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
        # Evaluate release using pre-jump u_d so isolated 1st spike from rest (u_d == u_stp_0, x_d == 1) emits 1.000x!
        sp_eff = sp_f * (u_d * x_d * inv_u_stp_0)
        u_plus = torch.where(has_fac_stp, u_d + u_stp_0 * (1.0 - u_d), u_stp_0)
        # Continuous ribbon-synapse RRP depletion on graded neurons (Nikolaev et al. 2009)
        r_grade = r_grade_raw * (0.35 + 0.65 * x_d)
        x_graded = torch.clamp(x_d * (1.0 - graded_rrp_beta * r_grade_raw), min=0.25, max=1.0)
        u_stp_n = torch.where(sp, u_plus, u_d)
        x_stp_n = torch.where(sp, x_d * (1.0 - u_d), torch.where(is_graded_bool, x_graded, x_d))
        u_stp.copy_(u_stp_n)
        x_stp.copy_(x_stp_n)
    else:
        sp_eff = sp_f
        r_grade = r_grade_raw

    # Low-threshold Ca-alpha1T burst transmission when deinactivated by hyperpolarization (Ishida et al. 2025 Cell)
    i_cat_pA = g_cat * torch.clamp(e_ca - v_d_n, min=0.0)
    r_cat_burst = cat_rel_gain * torch.clamp((i_cat_pA - 6.0) * 0.035, min=0.0, max=1.5)

    a_eff = (sp_eff + r_grade + r_cat_burst) * axo_presyn_gate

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
    r_ih.copy_(r_ih_n)
    m_shk.copy_(m_shk_n)
    h_shk.copy_(h_shk_n)
    ca_i.copy_(ca_i_n)
    na_i.copy_(na_i_n)
    cl_i.copy_(cl_i_n)
    g_bk.copy_(g_bk_n)
    g_dsk.copy_(g_dsk_n)
    g_kcnq.copy_(g_kcnq_n)
    ref.copy_(ref_n)
    last_spikes_col.copy_(sp_f)
    graded_release_col.copy_(r_grade + r_cat_burst)
    return sp, sp_f, a_eff, v_d_n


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
    "dna03": "DNa03",
    "pfl2": "PFL2",
    "pip10": "pIP10",
    "in19a_09a": "IN19A_09A",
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
        seed: int | None = None,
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
        self.enable_ou_noise = bool(cfg.ambient_world_noise if enable_ou_noise is None else enable_ou_noise)
        self.ou_noise_scale = float(cfg.ou_noise_scale if ou_noise_scale is None else ou_noise_scale)
        self.enable_siz_homeostasis = bool(enable_siz_homeostasis)
        self.seed = int(cfg.seed if seed is None else seed)
        self.gen = torch.Generator(device=self.device)

        # Attached MultiBranchDendriticTree reference (registered when enable_3d_dendrites=True)
        self._dendrite_tree: Any = None
        self._tree_trunk_frac: float = 0.15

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
        self.tau_gaba_vec = _col("tau_gaba_vec", float(self.params["tau_gaba_ms"])).clamp_min(0.5)
        self.is_primary_sensory_f = _col("is_primary_sensory", 0.0)
        # Subtype-specific axo-axonic bouton shunting (Dallmann et al. Nature 2025):
        # Movement-encoding FeCO Hook (sn_chan_id 2, 3) undergoes strong IN19A/09A reafference cancellation,
        # whereas position-encoding FeCO Claw (sn_chan_id 0, 1) is selectively spared!
        axo_base_np = np.full(n, float(self.params["axo_shunt_gamma"]), dtype=np.float32) * t["is_primary_sensory"].astype(np.float32)
        if "sn_chan_id" in t:
            snc = t["sn_chan_id"]
            axo_base_np[np.isin(snc, [2, 3])] = 2.40
            axo_base_np[np.isin(snc, [0, 1])] = 0.05
        self.axo_shunt_vec = torch.from_numpy(axo_base_np).to(device=dev, dtype=torch.float32).unsqueeze(1)

        self.is_spiking_bool = torch.from_numpy(t["is_spiking"] > 0.5).to(device=dev).unsqueeze(1)
        self.is_graded_bool = torch.from_numpy(t["is_graded"] > 0.5).to(device=dev).unsqueeze(1)
        self.grade_v_half = _col("grade_v_half")
        self.grade_inv_k = 1.0 / torch.clamp(_col("grade_k_slope", 4.0), min=0.1)
        self.grade_gain = _col("grade_gain")
        self.grade_r_rest = _col("grade_r_rest")
        self.g_tonic = _col("g_tonic")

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
        self.nap_inv_k = 1.0 / float(self.params["nap_k_mv"])
        self.cat_v_half_m = float(self.params["cat_v_half_m_mv"])
        self.cat_inv_k_m = 1.0 / float(self.params["cat_k_m_mv"])
        self.cat_v_half_h = float(self.params["cat_v_half_h_mv"])
        self.cat_inv_k_h = 1.0 / float(self.params["cat_k_h_mv"])
        self.cat_rel_gain = float(self.params["cat_rel_gain"])
        self.cal_v_half = float(self.params["cal_v_half_mv"])
        self.cal_inv_k = 1.0 / float(self.params["cal_k_mv"])
        self.ca_i_rest = float(self.params["ca_i_rest_uM"])
        self.ih_v_half = float(self.params["ih_v_half_mv"])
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
        self.nmda_ca_frac = 0.11

        self.na_i_rest = float(self.params["na_i_rest_mM"])
        na_kh = float(self.params["na_i_k_half_mM"])
        self.na_k3 = na_kh * na_kh * na_kh
        na_r3 = self.na_i_rest ** 3
        self.na_phi_rest = na_r3 / (na_r3 + self.na_k3)
        self.na_spike_load = float(self.params["na_spike_load_mM"])
        self.cl_i_rest = 5.54  # Exact -74.0 mV GluCla & -70.0 mV Rdl at 23 C
        self.axo_shunt_gamma = float(self.params["axo_shunt_gamma"])
        self.axo_gabab_beta = float(self.params["axo_gabab_beta"])
        self.graded_rrp_beta = float(self.params["graded_rrp_beta"])

        self.rect_v_half = float(self.params["rect_v_half_mv"])
        self.rect_inv_k = 1.0 / float(self.params["rect_k_mv"])

        # 6. O(N) Presynaptic Tsodyks-Markram STP
        self.u_stp_0 = _col("u_stp_0", 0.20)
        self.inv_u_stp_0 = 1.0 / torch.clamp(self.u_stp_0, min=1e-4)
        self._tau_rec_base = _col("tau_rec_stp", 150.0).clamp_min(1.0)
        self._tau_fac_base = _col("tau_fac_stp", 0.0)
        self.has_fac_stp = self._tau_fac_base > 0.5
        self._recompute_kinetic_decays()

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

        self._alloc_state_buffers()
        self.reset_state()

    def _recompute_kinetic_decays(self) -> None:
        """Compute all exponential decay scalars/vectors scaled by ectotherm `q10_kin`."""
        dt_eff = self.dt_ms * self.q10_kin
        p = self.params
        self.q_ach = math.exp(-dt_eff / float(p["tau_ach_ms"]))
        self.q_gaba = math.exp(-dt_eff / float(p["tau_gaba_ms"]))
        self.q_gaba_vec = torch.exp(-dt_eff / self.tau_gaba_vec)
        self.q_glucl = math.exp(-dt_eff / float(p["tau_glucl_ms"]))

        self.q_ma = math.exp(-dt_eff / float(p["tau_ma_ms"]))
        self.q_ha = math.exp(-dt_eff / float(p["tau_ha_ms"]))
        self.q_shab = math.exp(-dt_eff / float(p["tau_shab_ms"]))
        self.q_nap = math.exp(-dt_eff / float(p["tau_nap_ms"]))
        self.q_cat_m = math.exp(-dt_eff / float(p["tau_cat_m_ms"]))
        self.q_cat_h = math.exp(-dt_eff / float(p["tau_cat_h_ms"]))
        self.q_cal = math.exp(-dt_eff / float(p["tau_cal_ms"]))
        self.q_ca_i = math.exp(-dt_eff / float(p["tau_ca_i_ms"]))
        self.q_ih = math.exp(-dt_eff / float(p["tau_ih_ms"]))
        self.q_shk_m = math.exp(-dt_eff / float(p.get("tau_shk_m_ms", 0.45)))
        self.q_shk_h = math.exp(-dt_eff / float(p.get("tau_shk_h_ms", 4.5)))
        self.q_bk = math.exp(-dt_eff / float(p["tau_bk_ms"]))
        self.q_dsk = math.exp(-dt_eff / float(p["tau_dsk_ms"]))
        self.q_kcnq = math.exp(-dt_eff / float(p["tau_kcnq_ms"]))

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

        self.q_rec_stp = torch.exp(-dt_eff / self._tau_rec_base)
        self.q_fac_stp = torch.where(
            self.has_fac_stp,
            torch.exp(-dt_eff / torch.clamp(self._tau_fac_base, min=1.0)),
            torch.zeros_like(self._tau_fac_base),
        )
        self.nernst_rtf = 25.52 * ((273.15 + self.body_temp_c) / 296.15)

    def set_body_temperature_c(self, temp_c: float) -> None:
        """Update ectotherm body temperature (`Q10 ~ 2.2` channel/synapse kinetics, `Q10 ~ 2.6` Na+/K+ pump)."""
        t_clamped = max(4.0, min(43.0, float(temp_c)))
        if abs(t_clamped - self.body_temp_c) < 0.05:
            return
        self.body_temp_c = t_clamped
        t_ref = float(self.params.get("temp_ref_c", 23.0))
        self.q10_kin = float(2.2 ** ((t_clamped - t_ref) / 10.0))
        self._recompute_kinetic_decays()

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
        self.r_ih = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.m_shk = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self.h_shk = torch.empty((n, 1), dtype=torch.float32, device=dev)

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
        self.g_gaba = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_glucl = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        # Trunk-only external conductance traces used when MultiBranchDendriticTree handles branch synapses
        self.g_ach_ext = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.g_gaba_ext = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        # Slow metabotropic fast-NT receptor traces (GABA_B, DmGluRA, mAChR-A)
        self.r_gabab_on = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.r_gabab = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.r_mglura = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.r_machra = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self.ge_bg = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.gi_bg = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._xi_e = torch.empty((n, 1), dtype=torch.float32, device=dev)
        self._xi_i = torch.empty((n, 1), dtype=torch.float32, device=dev)

        # External input staging buffers (cleared at end of each `step_1ms`)
        self._ext_ge = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_gi = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_i_d_pA = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_i_s_pA = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ext_i_soma_pA = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._has_ext_input = False

        # MultiBranchDendriticTree Schur-complement staging buffers
        self._tree_active_this_step = False
        self._tree_g_eff = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tree_i_rev = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tree_i_nmda_pA = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tree_d_ach = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tree_d_gaba = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tree_d_glucl = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self.sp_stack = torch.zeros((d_bins * n, 1), dtype=torch.float32, device=dev)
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
        # Pumilio -> Para & Cdk5 distal SIZ g_c intrinsic homeostatic plasticity state
        self.r_homeo_hz = self.homeo_target_hz.clone()
        self.s_para = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.s_siz = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self._homeo_sp_acc = torch.zeros((n, 1), dtype=torch.float32, device=dev)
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
    ) -> None:
        """Accumulate external excitatory, Cl- inhibitory, or K+ conductance (nS) for the next 1 ms step."""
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
        if g_k_nS is not None:
            v = self._to_val_tensor(g_k_nS, k).clamp_min(0.0).unsqueeze(1)
            self._gk_extra_ext.index_add_(0, idx_t, v)
            self._has_gk_ext = True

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
    def reset_state(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.gen.manual_seed(self.seed)

        self._v_d.copy_(self.e_l)
        self._v_s.copy_(self.e_l)
        self._v_soma.copy_(self.e_l)

        self.m_a.copy_(torch.sigmoid((self.e_l - self.shal_v_half_m) * self.shal_inv_k_m))
        self.h_a.copy_(torch.sigmoid(-(self.e_l - self.shal_v_half_h) * self.shal_inv_k_h))
        self.m_shab.copy_(torch.sigmoid((self.e_l - self.shab_v_half) * self.shab_inv_k))
        self.m_nap.copy_(torch.sigmoid((self.e_l - self.nap_v_half) * self.nap_inv_k))
        self.m_cat.copy_(torch.sigmoid((self.e_l - self.cat_v_half_m) * self.cat_inv_k_m))
        self.h_cat.copy_(torch.sigmoid(-(self.e_l - self.cat_v_half_h) * self.cat_inv_k_h))
        self.m_cal.copy_(torch.sigmoid((self.e_l - self.cal_v_half) * self.cal_inv_k))
        self.r_ih.copy_(torch.sigmoid(-(self.e_l - self.ih_v_half) * self.ih_inv_k))
        self.m_shk.copy_(torch.sigmoid((self.e_l - self.shk_v_half_m) * self.shk_inv_k_m))
        self.h_shk.copy_(
            self.shk_h_floor + (1.0 - self.shk_h_floor) * torch.sigmoid(-(self.e_l - self.shk_v_half_h) * self.shk_inv_k_h)
        )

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
        self.g_gaba.zero_()
        self.g_glucl.zero_()
        self.g_ach_ext.zero_()
        self.g_gaba_ext.zero_()

        self.r_gabab_on.zero_()
        self.r_gabab.zero_()
        self.r_mglura.zero_()
        self.r_machra.zero_()

        ou_s = self.ou_noise_scale if self.enable_ou_noise else 0.0
        self.ge_bg.copy_(self.g_ld * (float(self.params["ou_mu_e_rel"]) * ou_s))
        self.gi_bg.copy_(self.g_ld * (float(self.params["ou_mu_i_rel"]) * ou_s))

        self._ext_ge.zero_()
        self._ext_gi.zero_()
        self._ext_i_d_pA.zero_()
        self._ext_i_s_pA.zero_()
        self._ext_i_soma_pA.zero_()
        self._has_ext_input = False
        self._gk_extra_ext.zero_()
        self._has_gk_ext = False

        self._tree_active_this_step = False
        self._tree_g_eff.zero_()
        self._tree_i_rev.zero_()
        self._tree_i_nmda_pA.zero_()
        self._tree_d_ach.zero_()
        self._tree_d_gaba.zero_()
        self._tree_d_glucl.zero_()
        self._feco_hook_efference_shunt.zero_()
        self.r_homeo_hz.copy_(self.homeo_target_hz)
        self.s_para.fill_(1.0)
        self.s_siz.fill_(1.0)
        self._homeo_sp_acc.zero_()
        self._homeo_step_mod = 0
        self.v_th.copy_(self._v_th_base)
        self.gbar_nap.copy_(self._gbar_nap_base)
        self.gbar_shaker.copy_(self._gbar_shaker_base)
        self.g_c.copy_(self._g_c_base)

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
        if float(r_init.max().item()) > 0.0:
            tri0 = torch.sparse.mm(self.w_tri_gpu, self.sp_stack)
            n = self.num_neurons
            self.g_ach.copy_(tri0[:n] / max(1e-6, 1.0 - self.q_ach))
            self.g_gaba.copy_(tri0[n : 2 * n] / torch.clamp(1.0 - self.q_gaba_vec, min=1e-6))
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
        hill_gabab = rgb2 / (0.12 + rgb2)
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

        # 2. Signed monoaminergic GPCR modulation (OA / 5-HT / DA / Tyramine)
        if self.enable_neuromodulators:
            k_h = float(self.params["gpcr_k_half"])
            m_oa_v = self.c_oa_vuma1 / (k_h + self.c_oa_vuma1)
            m_oa_o = self.c_oa_optic / (k_h + self.c_oa_optic)
            m_5ht_al = self.c_5ht_al / (k_h + self.c_5ht_al)
            m_5ht_cx = self.c_5ht_cx / (k_h + self.c_5ht_cx)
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

        # 3. Whole-MB KC <-> KC mAChR-B slow GIRK K+ + axonal presynaptic release gating (Manoim et al. 2022)
        if self.enable_machrb and self.n_kc > 0:
            self._gk_dend_mod.index_add_(0, self.kc_i, 0.55 * self.gk_machrb)
            self._gk_extra.index_add_(0, self.kc_i, 0.45 * self.gk_machrb)

        # 4. Presynaptic axo-axonic bouton shunting & GABA_B Cav2 release gating (Dallmann et al. Nature 2025; Olsen & Wilson 2008)
        axo_ion_shunt = self.axo_shunt_vec * ((self.g_gaba + self.g_glucl) * norm_g) + self._feco_hook_efference_shunt
        axo_gb_shunt = self.axo_gabab_beta * self.alpha_gabab * hill_gabab
        denom_axo = 1.0 + axo_ion_shunt + axo_gb_shunt
        if self.enable_machrb and self.n_kc > 0:
            kc_gld = self.g_ld.index_select(0, self.kc_i).clamp_min(0.05)
            denom_axo.index_add_(0, self.kc_i, 1.40 * (self.gk_machrb / kc_gld))
        self._axo_presyn_gate.copy_(torch.reciprocal(denom_axo))
        self._feco_hook_efference_shunt.zero_()

    @torch.no_grad()
    def _apply_siz_homeostasis_scales(self) -> None:
        self.v_th.copy_(self._v_th_base - 4.2 * torch.log(torch.clamp(self.s_para, 0.50, 2.00)))
        self.gbar_nap.copy_(self._gbar_nap_base * self.s_para)
        self.gbar_shaker.copy_(self._gbar_shaker_base * torch.pow(torch.clamp(self.s_para, 0.50, 2.00), -0.35))
        self.g_c.copy_(self._g_c_base * self.s_siz)

    @torch.no_grad()
    def step_siz_homeostasis(self, dt_h_s: float = 0.050, inst_rate_hz: torch.Tensor | None = None) -> None:
        """Update Pumilio -> Para (`s_para`) & Cdk5 distal SIZ (`s_siz` -> `g_c`) intrinsic firing-rate homeostasis."""
        if not self.enable_siz_homeostasis or dt_h_s <= 0.0:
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
        k_pum = float(self.params.get("k_pumilio_s", 0.025))
        k_cdk5 = float(self.params.get("k_cdk5_s", 0.015))
        self.s_para.add_(err, alpha=k_pum * dt_h_s).clamp_(0.65, 1.45)
        self.s_siz.add_(err, alpha=k_cdk5 * dt_h_s).clamp_(0.78, 1.28)
        self._apply_siz_homeostasis_scales()

    def _update_wireless_gpcr_pools(self) -> None:
        if not self.enable_neuromodulators:
            return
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
        _upd(self.c_da_fb, self.q_da_fb, self.da_fb_src)
        _upd(self.c_da_ppl2, self.q_da_ppl2, self.da_ppl2_src)
        _upd(self.c_tyr, self.q_tyr, self.tyr_src)

    @torch.no_grad()
    def step_1ms(self, mb_plasticity: Any = None) -> torch.Tensor:
        """Advance the entire MaleCNS unipolar 3-compartment neural engine by 1.0 ms."""
        n = self.num_neurons
        d_bins = self.n_delay_bins
        tree_active = bool(self._tree_active_this_step and (self._dendrite_tree is not None))

        # 1. Chemical synaptic propagation:
        #    When MultiBranchDendriticTree ran this step, branch SpMV already computed all connectome
        #    synapses via exact Schur-complement star-tree elimination (zero double-counting + saves 1 SpMV!).
        if tree_active:
            self.g_ach_ext.mul_(self.q_ach)
            self.g_gaba_ext.mul_(self.q_gaba_vec)
            if self._has_ext_input:
                self.g_ach_ext.add_(self._ext_ge)
                self.g_gaba_ext.add_(self._ext_gi)
            g_ach_d = self.g_ach_ext
            g_gaba_d = self.g_gaba_ext
            g_glucl_d = torch.zeros_like(self.g_glucl)

            self.g_ach.copy_(self._dendrite_tree.g_ach_branch.sum(dim=1, keepdim=True) + self.g_ach_ext)
            self.g_gaba.copy_(self._dendrite_tree.g_gaba_branch.sum(dim=1, keepdim=True) + self.g_gaba_ext)
            self.g_glucl.copy_(self._dendrite_tree.g_glucl_branch.sum(dim=1, keepdim=True))
            tri_ach, tri_gaba, tri_glucl = self._tree_d_ach, self._tree_d_gaba, self._tree_d_glucl
            inv_cd_eff = self.inv_cd_trunk
            g_ld_eff = self.g_ld_trunk
            g_ld_el_eff = self.g_ld_el_trunk
        else:
            tri = torch.sparse.mm(self.w_tri_gpu, self.sp_stack)
            tri_ach = tri[:n]
            tri_gaba = tri[n : 2 * n]
            tri_glucl = tri[2 * n :]
            self.g_ach.mul_(self.q_ach).add_(tri_ach)
            self.g_gaba.mul_(self.q_gaba_vec).add_(tri_gaba)
            self.g_glucl.mul_(self.q_glucl).add_(tri_glucl)
            if self._has_ext_input:
                self.g_ach.add_(self._ext_ge)
                self.g_gaba.add_(self._ext_gi)
            g_ach_d = self.g_ach
            g_gaba_d = self.g_gaba
            g_glucl_d = self.g_glucl
            inv_cd_eff = self.inv_cd
            g_ld_eff = self.g_ld
            g_ld_el_eff = self.g_ld_el

        # 2. Uniform inhibitable OU miniature synaptic conductance background
        if self.enable_ou_noise:
            self._xi_e.normal_(generator=self.gen)
            self._xi_i.normal_(generator=self.gen)
            self.ge_bg.mul_(self.q_bg).add_(self.ou_drift_e).addcmul_(self.ou_std_e, self._xi_e).clamp_(min=0.0)
            self.gi_bg.mul_(self.q_bg).add_(self.ou_drift_i).addcmul_(self.ou_std_i, self._xi_i).clamp_(min=0.0)

        # 3-4. Slow metabotropic receptors, signed GPCRs, mAChR-B & axo-axonic bouton gates
        self._prepare_modulators_and_metabotropic(tri_ach, tri_gaba, tri_glucl)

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
                # Operate on compact distal SIZ (`v_siz_mV`) and project 1-ms charge-matched axonal AP (+18 mV)
                # on the step immediately following a presynaptic SIZ spike (fixes post-reset -66 mV GF->PSI/TTMn!)
                v_ap_eff = float(self.params.get("ap_rect_eff_mv", 18.0))
                vs_src_all = torch.where(
                    self.last_spikes > 0.5,
                    torch.full_like(self.v_siz_mV, v_ap_eff),
                    self.v_siz_mV,
                )
                vs_u = vs_src_all.index_select(0, self.rect_s_u)
                vs_v = self.v_siz_mV.index_select(0, self.rect_s_v)
                g_r = self.rect_s_gmin + self.rect_s_gspan * torch.sigmoid((vs_u - vs_v - self.rect_v_half) * self.rect_inv_k)
                self._igap_s.squeeze(1).index_add_(0, self.rect_s_v, g_r * vs_u)
                self._igap_s.squeeze(1).index_add_(0, self.rect_s_u, g_r * vs_v)
                self._ggap_s_tot.squeeze(1).index_add_(0, self.rect_s_v, g_r)
                self._ggap_s_tot.squeeze(1).index_add_(0, self.rect_s_u, g_r)

        # 6-9. TorchScript-fused Unipolar 3-Compartment + Active Channels + Pump/KCC + STP/Graded Release
        sp, sp_f, a_eff, v_d_n = _fused_unipolar_3comp_step(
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
            self.r_ih,
            self.m_shk,
            self.h_shk,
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
            self.ge_bg,
            self.g_tonic,
            self._ge_mod,
            g_gaba_d,
            self.gi_bg,
            g_glucl_d,
            self.g_ach,
            self.g_gaba,
            self.g_glucl,
            self._tree_g_eff,
            self._tree_i_rev,
            self._tree_i_nmda_pA,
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
            self.gbar_cat,
            self.gbar_cal,
            self.gbar_ih,
            self.gbar_shaker,
            self.gbar_kna,
            self.ipump_max,
            self.k_ext_neuron_mM,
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
            self._has_ext_input,
            tree_active,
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
            self.shab_v_half,
            self.shab_inv_k,
            self.q_shab,
            self.nap_v_half,
            self.nap_inv_k,
            self.q_nap,
            self.cat_v_half_m,
            self.cat_inv_k_m,
            self.q_cat_m,
            self.cat_v_half_h,
            self.cat_inv_k_h,
            self.q_cat_h,
            self.cat_rel_gain,
            self.cal_v_half,
            self.cal_inv_k,
            self.q_cal,
            self.q_ca_i,
            self.ca_i_rest,
            self.ih_v_half,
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
            self.q_kcc,
            self.nernst_rtf,
            self.e_na,
            self.e_ca,
            self.e_h,
            self.e_k,
            self.graded_rrp_beta,
            self.q_rec_stp,
            self.q_fac_stp,
        )

        # Back-substitute implicit Schur branch potentials `V_b^{n+1} = alpha_b + beta_b * V_dend^{n+1}`
        if tree_active:
            self._dendrite_tree.finalize_from_trunk(v_d_n)
            self._tree_active_this_step = False

        # 10. Shift D-ms contiguous delay stack
        for b in range(d_bins - 1, 0, -1):
            self.sp_stack[b * n : (b + 1) * n].copy_(self.sp_stack[(b - 1) * n : b * n])
        self.sp_stack[:n].copy_(a_eff)

        # 11. Update KC mAChR-B slow GIRK K+ trace
        if self.enable_machrb and self.n_kc > 0:
            self._sp_kc_col.copy_(sp_f.index_select(0, self.kc_i))
            self.gk_machrb.mul_(self.q_machrb).add_(torch.sparse.mm(self.w_machrb_gpu, self._sp_kc_col))

        # 12. Update wireless GPCR pools from live spikes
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
            self._ext_i_d_pA.zero_()
            self._ext_i_s_pA.zero_()
            self._ext_i_soma_pA.zero_()
            self._has_ext_input = False
        if self._has_gk_ext:
            self._gk_extra_ext.zero_()
            self._has_gk_ext = False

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
        """Serialize complete unipolar biophysical & RNG state for 0.0-drift checkpointing."""
        tensor_keys = (
            "_v_d", "_v_s", "_v_soma",
            "m_a", "h_a", "m_shab", "m_nap", "m_cat", "h_cat", "m_cal", "r_ih", "m_shk", "h_shk",
            "ca_i", "na_i", "cl_i", "k_ext_neuron_mM", "e_gaba_vec", "e_glucl_vec",
            "g_bk", "g_dsk", "g_kcnq", "ref",
            "g_ach", "g_gaba", "g_glucl", "g_ach_ext", "g_gaba_ext",
            "r_gabab_on", "r_gabab", "r_mglura", "r_machra",
            "ge_bg", "gi_bg",
            "sp_stack", "_last_spikes_col", "_graded_release_col",
            "x_stp", "u_stp", "gk_machrb", "_epg_trace",
            "c_oa_vuma1", "c_oa_optic", "c_5ht_al", "c_5ht_cx",
            "c_da_cx", "c_da_fb", "c_da_ppl2", "c_tyr",
            "oa_optic_gain", "sp_cnt",
            "r_homeo_hz", "s_para", "s_siz", "_homeo_sp_acc",
            "_ge_mod", "_gk_extra", "_gk_dend_mod", "_axo_presyn_gate",
        )
        return {
            "preset": self.preset,
            "num_neurons": self.num_neurons,
            "sim_time_ms": float(self.sim_time_ms),
            "body_temp_c": float(self.body_temp_c),
            "homeo_step_mod": int(self._homeo_step_mod),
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
        if "body_temp_c" in state:
            self.set_body_temperature_c(float(state["body_temp_c"]))
        for k, val in state["tensors"].items():
            if hasattr(self, k):
                getattr(self, k).copy_(val.to(device=self.device))
        self._homeo_step_mod = int(state.get("homeo_step_mod", 0))
        self._apply_siz_homeostasis_scales()
        if self.km_csr_pos.numel() > 0 and "w_tri_km_vals" in state:
            self.update_w_tri_values(self.km_csr_pos, state["w_tri_km_vals"].to(device=self.device))
        self.gen.set_state(state["rng_state"].detach().cpu().to(dtype=torch.uint8))
        self.sim_time_ms = float(state["sim_time_ms"])
        self.seed = int(state["seed"])
        self._ext_ge.zero_()
        self._ext_gi.zero_()
        self._ext_i_d_pA.zero_()
        self._ext_i_s_pA.zero_()
        self._ext_i_soma_pA.zero_()
        self._has_ext_input = False
        self._gk_extra_ext.zero_()
        self._has_gk_ext = False
        self._tree_active_this_step = False
