"""5-Zone Subcellular Compartmental Mushroom Body Plasticity Engine (`MushroomBody5Zone` v2.0).

Implements literature-faithful adult *Drosophila* Mushroom Body learning & memory across all
MaleCNS v1.0 presets (`full_malecns`, `fast_75k`, `lite_6k`):
  1. **Strict 5-Zone Subcellular `c_da_kc` `(n_kc, 5)` & `kc_zone_ca` `(n_kc, 5)` Isolation**
     (Cohn et al., *Cell* 2015; Bilz et al., *Neuron* 2020):
       - Partitions `DAN -> KC` synapses by each DAN's anatomical axonal zone (`0..4`), eliminating
         cross-valence punishment-into-reward dopamine spillover along shared KC axons!
       - Zone-specific `kc_zone_ca` integrates proximal-to-distal cable attenuation, zone-local
         `APL` GABA shunting, `mAChR-B` lateral inhibition (Manoim et al. 2022), and zone-local
         `Dop1R1` vs `Dop2R` Cav2 modulation with 1D axial diffusion.
  2. **Closed-Loop `MBON -> FBN -> DAN` Rescorla-Wagner `RPE`, `DAN <-> DAN` `Dop2R` & `KC -> DAN`
     Axo-Axonic Bouton Gating** (Eschbach et al., *Nat. Neurosci.* 2020; Cervantes-Sandoval et al.,
     *eLife* 2017; Felsenberg et al., *Nature* 2017 / *Cell* 2018):
       - Wires `gk_dan_dop2r` live into `MaleCNSEngine` (`g_k_nS`) + presynaptic `Dop2R` release brake.
       - Compiles `W_kd` (`KC -> DAN` nicotinic axo-axonic synapses) to locally facilitate DA release
         onto odor-active KC boutons.
       - Learned `MBON` approach/avoidance imbalance feeds back onto `PAM` / `PPL1` excitability to
         encode signed prediction error (`RPE = US - V_hat`), supporting Kamin blocking and
         reward-omission parallel extinction!
  3. **Zone-Resolved `(2, 6)` `APL` with `DAN -> APL` `Dop2R` Conditioning Disinhibition**
     (Zhou et al., *PNAS* 2019; Amin et al., *eLife* 2020).
  4. **Activity-Gated `NO -> sGC -> cGMP` Presynaptic LTP + Unpaired `Dop1R2 -> Rac1` STM Forgetting**
     (Yamada, Davidson & Hige, *J. Physiol.* 2024; Shuai et al., *Cell* 2010; Berry et al., *Neuron* 2012):
       - `cGMP` slow LTP strictly requires simultaneous KC `r_cam_e` activity (never erases silent KCs!).
       - Unpaired `Dop1R2 (DAMB)` drives `Scribble -> Rac1 -> Cofilin` decay of labile STM synapses.
  5. **Spaced-vs-Massed `Csw/SHP2 -> pERK/MAPK -> CREB -> Orb2A` Spacing Gate vs. `Radish` `ARM`
     & `0.15 Hz` `MP1 (PPL101)` Oscillatory Switch** (Pagani et al., *Cell* 2009; Miyashita et al.,
     *Cell Rep.* 2018; Plaçais et al., *Nat. Neurosci.* 2012 / *Nat. Commun.* 2017; Jacob & Waddell 2020):
       - Continuous massed training suppresses `pERK` via `Csw` phosphatase reset, keeping `Orb2`
         strictly sub-threshold (`< 0.1404`, reversible monomer tag) and defaulting consolidation
         into protein-synthesis-independent **`Radish` `edge_arm` (`ARM`)** in `KCa'b'` / `KCab`.
       - Spaced training (`>= 4` trials separated by rest intervals) generates rhythmic post-trial
         `pERK` waves + `0.15 Hz` `MP1` oscillations that inhibit `ARM`, phosphorylate `CREB`,
         upregulate `Orb2A`, and nucleate bistable `Orb2` prion LTM (`-> 0.86`) exclusively in
         `KCab` LTM compartments!
"""
from __future__ import annotations

import math
import sys
from typing import Any, Final

import numpy as np
from scipy import sparse
import torch
from torch import nn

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


@torch.no_grad()
def _fused_mb_5zone_edge_cascade(
    kc_zone_cam: torch.Tensor,
    c_da_mbon: torch.Tensor,
    c_da_kc_5z: torch.Tensor,
    da_base_m_prev: torch.Tensor,
    da_base_k_5z_prev: torch.Tensor,
    dop2r_tonic_mbon: torch.Tensor,
    kc_gio_camp_factor: torch.Tensor,
    cgmp_mbon: torch.Tensor,
    recall_gate_mbon: torch.Tensor,
    dpm_5ht: torch.Tensor,
    dpm_amn: torch.Tensor,
    kc_orb2a_seed: torch.Tensor,
    mp1_osc_gate: torch.Tensor,
    mbon12_recon_lr: torch.Tensor,
    mvp2_shunt_mbon: torch.Tensor,
    edge_kc_zone_flat: torch.Tensor,
    edge_mbon: torch.Tensor,
    edge_kc: torch.Tensor,
    edge_side: torch.Tensor,
    edge_has_dan_zone: torch.Tensor,
    edge_is_ab: torch.Tensor,
    edge_is_apbp: torch.Tensor,
    edge_is_ltm: torch.Tensor,
    edge_k_nuc: torch.Tensor,
    edge_tau_cons: torch.Tensor,
    edge_beta: torch.Tensor,
    edge_d1des: torch.Tensor,
    edge_occ: torch.Tensor,
    edge_efwd: torch.Tensor,
    edge_camp: torch.Tensor,
    edge_gq: torch.Tensor,
    edge_ip3: torch.Tensor,
    edge_rac1: torch.Tensor,
    edge_lab: torch.Tensor,
    edge_arm: torch.Tensor,
    edge_w: torch.Tensor,
    edge_w_slow: torch.Tensor,
    edge_orb2: torch.Tensor,
    mult_buf: torch.Tensor,
    alpha_loc: float,
    k_dop2r_gi: float,
    ec50_d1_sq: float,
    ec50_d2: float,
    f_des: float,
    q_d1_des: float,
    kappa_occ: float,
    q_occ_on: float,
    q_occ_off: float,
    q_efwd: float,
    k_dunce: float,
    k_rut: float,
    k_amn_camp: float,
    q_camp: float,
    theta_pka: float,
    q_gq_up: float,
    q_gq_dn: float,
    q_ip3_up: float,
    q_ip3_dn: float,
    q_rac1: float,
    q_lab: float,
    w_init: float,
    w_max: float,
    w_min_soft: float,
    w_floor: float,
    k_ltd: float,
    k_ltp: float,
    k_er_ltp: float,
    k_cgmp_ltp: float,
    k_rac1_forget: float,
    k_lab_on: float,
    k_ubiq: float,
    atp_ltm_gate: float,
    replay_cons_boost: float,
    k_radish_arm: float,
    tau_arm_decay_s: float,
    k_homeo: float,
    k_floor: float,
    k_anc_0: float,
    k_anc_ltm: float,
    dpm_cons_leak: float,
    k_5ht: float,
    k_orb2_4: float,
    k_orb2_self: float,
    k_orb2_deg: float,
    orb2_cons_eps: float,
    dt: float,
) -> None:
    """Fused 33,496-synapse 5-zone Handler (2019) Dop1R1/Dop1R2-IP3R ER-Ca2+ relief LTP + Felsenberg (2018) reconsolidation + Orb2 cascade."""
    cam_flat = kc_zone_cam.reshape(-1)
    c_cam_e = cam_flat.index_select(0, edge_kc_zone_flat)
    r_cam_e = c_cam_e / (c_cam_e + 0.35)

    # 2.0 s forward Rutabaga Ca2+/CaM eligibility trace for forward CS -> US trace conditioning
    efwd_n = torch.where(
        r_cam_e > edge_efwd,
        r_cam_e,
        q_efwd * edge_efwd + (1.0 - q_efwd) * r_cam_e,
    )
    r_eff_e = torch.maximum(r_cam_e, 0.75 * efwd_n)

    # Zone-isolated axonal dopamine + matched bouton_gate baseline (ZERO spurious CS-alone LTD!)
    c_da_m_e = c_da_mbon.index_select(0, edge_mbon)
    c_da_k_e = c_da_kc_5z.reshape(-1).index_select(0, edge_kc_zone_flat)
    has_dan_mask = edge_has_dan_zone > 0.5
    c_da_raw = torch.where(has_dan_mask, (1.0 - alpha_loc) * c_da_m_e + alpha_loc * c_da_k_e, c_da_m_e)
    bouton_gate = 0.65 + 0.35 * r_cam_e
    c_da_e = c_da_raw * bouton_gate

    b_m_e = da_base_m_prev.index_select(0, edge_mbon)
    b_k_e = da_base_k_5z_prev.reshape(-1).index_select(0, edge_kc_zone_flat)
    da_base_raw = torch.where(has_dan_mask, (1.0 - alpha_loc) * b_m_e + alpha_loc * b_k_e, b_m_e)
    da_base_e = da_base_raw * bouton_gate

    dop2r_e = dop2r_tonic_mbon.index_select(0, edge_mbon)
    g_gi_e = kc_gio_camp_factor.index_select(0, edge_kc) / (1.0 + k_dop2r_gi * dop2r_e)
    cgmp_e = cgmp_mbon.index_select(0, edge_mbon)
    recall_gate_e = recall_gate_mbon.index_select(0, edge_mbon)

    c_sq = c_da_e * c_da_e
    g_d1 = c_sq / (c_sq + ec50_d1_sq)
    base_sq = da_base_e * da_base_e
    g_d1_base = base_sq / (base_sq + ec50_d1_sq)
    g_s_ph = torch.clamp(g_d1 - f_des * edge_d1des - (1.0 - f_des) * g_d1_base, min=0.0)
    d1des_n = edge_d1des * q_d1_des + g_d1 * (1.0 - q_d1_des)

    # Backward US -> CS Rutabaga occlusion (~4.5 s) blocks forward PKA LTD when US precedes CS!
    occ_tgt = torch.clamp(kappa_occ * g_s_ph * torch.clamp(1.0 - 1.5 * r_cam_e, min=0.0), max=1.0)
    occ_up = edge_occ + (1.0 - q_occ_on) * (occ_tgt - edge_occ)
    occ_dn = q_occ_off * edge_occ + (1.0 - q_occ_off) * occ_tgt
    occ_n = torch.where(occ_tgt > edge_occ, occ_up, occ_dn)

    amn_e = dpm_amn.index_select(0, edge_side)
    amn_lobe_gain = 0.35 + 0.65 * edge_is_ab + 1.15 * edge_is_apbp
    # Decouple DPM amnesiac MTM sustain from acute PKA LTD so odor-alone NEVER depresses KC -> MBON!
    ac_drive = (1.0 / k_dunce) * (
        k_rut * g_gi_e * torch.clamp(1.0 - occ_n, min=0.0) * r_eff_e * (0.65 + 0.35 * r_eff_e) * g_s_ph
    )
    camp_n = edge_camp * q_camp + ac_drive * (1.0 - q_camp)
    pka = torch.clamp(camp_n - theta_pka, min=0.0)

    # Handler et al. (Cell 2019) & Tanimoto et al. (Nature 2004) Backward Relief Learning:
    # Dop1R2 (DAMB) -> G_q -> PLCb -> IP3 (tau ~ 4.5 s) + delayed KC Ca2+ -> IP3R (Itpr) ER-Ca2+ store-release LTP!
    # Strictly gated by suprathreshold phasic US dopamine surprise prior to KC Ca2+ entry (ZERO CS-alone / pacemaker LTP!)
    g_d2 = c_da_raw / (c_da_raw + ec50_d2)
    g_d2_base = da_base_raw / (da_base_raw + ec50_d2)
    c_da_surp = torch.clamp(c_da_raw - da_base_raw - 0.15, min=0.0)
    d2_us = (c_da_surp * c_da_surp) / (c_da_surp * c_da_surp + 0.10 * 0.10)
    d2_us_silent = d2_us * torch.clamp(1.0 - 3.5 * r_cam_e, min=0.0)
    gq_n = torch.where(
        d2_us_silent > edge_gq,
        q_gq_up * edge_gq + (1.0 - q_gq_up) * d2_us_silent,
        q_gq_dn * edge_gq + (1.0 - q_gq_dn) * d2_us_silent,
    )
    gq_exc = gq_n

    ip3_src = d2_us_silent
    ip3_up = q_ip3_up * edge_ip3 + (1.0 - q_ip3_up) * ip3_src
    ip3_dn = q_ip3_dn * edge_ip3
    ip3_n = torch.where(ip3_src > edge_ip3, ip3_up, ip3_dn)

    ip3_hill = ip3_n / (ip3_n + 0.12)
    cam2 = c_cam_e * c_cam_e
    ca_er_rel = (
        (ip3_hill * ip3_hill)
        * (cam2 / (cam2 + 0.040))
        * (4.84 / (cam2 + 4.84))
        * torch.clamp(1.0 - 3.0 * g_s_ph, min=0.0)
    )

    # Unpaired Dop1R2 (DAMB) -> Scribble -> Rac1 -> Cofilin active STM forgetting (Shuai 2010; Berry 2012)
    unpaired_d2 = torch.clamp(g_d2 - 0.5 * g_d2_base, min=0.0) * torch.clamp(1.0 - 2.5 * r_cam_e, min=0.0)
    rac1_n = edge_rac1 * q_rac1 + unpaired_d2 * (1.0 - q_rac1)

    # Felsenberg et al. (Cell 2018) & Cervantes-Sandoval (2016) CS-only Reactivation Reconsolidation Labilization
    us_active = torch.clamp((c_da_raw - 0.16) * 4.5, 0.0, 1.0)
    mod_trace = torch.clamp(torch.abs(edge_w_slow - w_init) / (0.30 * w_max), 0.0, 1.0)
    pe_react = torch.clamp(1.0 - us_active, min=0.0) * r_cam_e * mod_trace
    lab_n = torch.clamp(
        edge_lab * q_lab + k_lab_on * pe_react * edge_orb2 * (1.0 - edge_lab) * dt,
        0.0,
        1.0,
    )

    w_soft = torch.clamp(edge_w - w_min_soft, min=0.0) / w_max
    w_head = torch.clamp(w_max - edge_w, min=0.0) / w_max
    w_head_er = torch.clamp(w_max - edge_w, min=0.0) / (w_max - w_init + 0.25 * w_max)
    orb_free = torch.clamp(1.0 - (edge_orb2 * (1.0 - 0.80 * lab_n)) / 0.80, 0.0, 1.0)
    arm_free = torch.clamp(1.0 - 0.85 * edge_arm, min=0.0)
    plast_gate = torch.maximum(orb_free, torch.maximum(us_active, torch.clamp(3.0 * ip3_n, 0.0, 1.0)))

    ltd = -k_ltd * pka * w_soft * plast_gate * dt
    ltp = (k_ltp * c_cam_e * gq_exc * w_head + k_er_ltp * ca_er_rel * w_head_er) * plast_gate * dt
    # Yamada, Davidson & Hige (J. Physiol. 2024): NO -> sGC -> cGMP slow presynaptic LTP STRICTLY requires KC activity!
    cgmp_ltp = k_cgmp_ltp * cgmp_e * r_cam_e * w_head * orb_free * dt
    # Labile STM active forgetting via DAMB -> Rac1 (spares ARM-stabilized & Orb2-locked synapses!)
    stm_mask = torch.clamp(1.0 - 0.75 * edge_is_ltm, min=0.25)
    rac1_forget = k_rac1_forget * stm_mask * rac1_n * torch.clamp(1.0 - r_cam_e, min=0.0) * ((w_init - edge_w) / w_max) * orb_free * arm_free * dt

    homeo = (k_homeo * orb_free * arm_free * (w_init - edge_w) + k_floor * torch.clamp(w_floor - edge_w, min=0.0)) * dt
    orb_lock = edge_orb2 * (1.0 - 0.80 * lab_n)
    k_anc = k_anc_0 + 0.012 * edge_arm + k_anc_ltm * orb_lock
    anchor = k_anc * (edge_w_slow - edge_w) * dt
    w_n = torch.clamp(edge_w + ltd + ltp + cgmp_ltp + rac1_forget + homeo + anchor, 0.0, w_max)

    ht_e = dpm_5ht.index_select(0, edge_side)
    dpm_sig = ht_e + 0.65 * amn_lobe_gain * amn_e + k_amn_camp * amn_e
    g_dpm = dpm_cons_leak + (1.0 - dpm_cons_leak) * (dpm_sig / (dpm_sig + k_5ht))
    replay_e = 1.0 + replay_cons_boost * r_cam_e * edge_is_ab
    g_cons = recall_gate_e * g_dpm * replay_e

    dev_w = torch.abs(w_n - w_init)
    dev_2 = dev_w * dev_w
    dev_4 = dev_2 * dev_2
    hill_orb = dev_4 / (dev_4 + k_orb2_4)

    # 1. Radish / Bruchpilot Anesthesia-Resistant Memory (ARM) in KCa'b' & KCab (massed training default)
    arm_capable = torch.clamp(edge_is_ab + edge_is_apbp, max=1.0)
    d_arm = (
        k_radish_arm * arm_capable * g_cons * hill_orb * (1.0 - mp1_osc_gate) * (1.0 - edge_arm)
        - (edge_arm / tau_arm_decay_s)
        - 0.35 * mp1_osc_gate * edge_arm
    ) * dt
    arm_n = torch.clamp(edge_arm + d_arm, 0.0, 1.0)

    # 2. Csw/ERK/CREB-gated Orb2A -> Orb2B prion oligomerization + ATP/DPM/MBON12-gated reconsolidation restabilization!
    orb2a_raw = kc_orb2a_seed.index_select(0, edge_kc)
    orb2a_e = orb2a_raw * edge_is_ltm
    m12_e = mbon12_recon_lr.index_select(0, edge_side)
    g_recon = torch.clamp(
        2.2
        * atp_ltm_gate
        * g_dpm
        * (m12_e / (m12_e + 0.25))
        * (orb2a_raw / (orb2a_raw + 0.015)),
        0.0,
        1.0,
    )
    d_orb2 = (
        edge_k_nuc * orb2a_e * g_cons * hill_orb * (1.0 - edge_orb2)
        + k_orb2_self * (edge_orb2 * edge_orb2) * (1.0 - edge_orb2)
        - k_orb2_deg * edge_orb2
        - k_ubiq * lab_n * torch.clamp(1.0 - g_recon, 0.0, 1.0) * edge_orb2
    ) * dt
    orb2_n = torch.clamp(edge_orb2 + d_orb2, 0.0, 1.0)

    rate_c = recall_gate_e * replay_e * (g_dpm * orb2_cons_eps + 0.35 * arm_n + (1.0 - orb2_cons_eps) * orb2_n) / edge_tau_cons
    q_cons = torch.exp(-dt * rate_c)
    w_slow_n = torch.clamp(edge_w_slow + (1.0 - q_cons) * (w_n - edge_w_slow), 0.0, w_max)

    stab_blend = torch.clamp(edge_beta * orb2_n * (1.0 - 0.75 * lab_n) + 0.45 * arm_n, max=0.95)
    w_eff = w_n + stab_blend * (w_slow_n - w_n)
    # Intralobar MBON11 (MVP2, g1pedc>a/b) GABAergic shunting expression gate (Perisse et al. Neuron 2016)
    mvp2_div = 1.0 + mvp2_shunt_mbon.index_select(0, edge_mbon)
    mult_n = torch.clamp((w_eff / w_init) / mvp2_div, min=0.0)

    edge_d1des.copy_(d1des_n)
    edge_occ.copy_(occ_n)
    edge_efwd.copy_(efwd_n)
    edge_camp.copy_(camp_n)
    edge_gq.copy_(gq_n)
    edge_ip3.copy_(ip3_n)
    edge_rac1.copy_(rac1_n)
    edge_lab.copy_(lab_n)
    edge_arm.copy_(arm_n)
    edge_w.copy_(w_n)
    edge_orb2.copy_(orb2_n)
    edge_w_slow.copy_(w_slow_n)
    mult_buf.copy_(mult_n)


MB_COMPARTMENT_NAMES: Final[tuple[str, ...]] = (
    "gamma1", "gamma2", "gamma3", "gamma4", "gamma5",
    "alpha'1", "alpha'2", "alpha'3", "beta'1", "beta'2",
    "alpha1", "alpha2", "alpha3", "beta1", "beta2",
)

# Exact MaleCNS v1.0 MBON type -> (comp_id [0..14], zone_id [0..4], ddat_region [0..2],
#                                  is_ltm, tau_cons_s, k_nuc_s, w_slow_beta)
MBON_5ZONE_SPECS: Final[dict[str, tuple[int, int, int, bool, float, float, float]]] = {
    "MBON01":      (4,  4, 0, False, 40.0, 0.000, 0.35),  # g5b'2a (STM)
    "MBON02":      (14, 4, 0, False, 35.0, 0.000, 0.35),  # b2b'2a
    "MBON03":      (9,  4, 0, False, 35.0, 0.000, 0.35),  # b'2mp
    "MBON04":      (9,  4, 0, False, 35.0, 0.000, 0.35),  # b'2mp_bilateral
    "MBON05":      (3,  3, 0, False, 40.0, 0.000, 0.35),  # g4>g1g2
    "MBON06":      (13, 3, 2, True,  18.0, 0.340, 0.70),  # b1>a (LTM)
    "MBON07":      (10, 0, 2, True,  12.0, 0.450, 0.85),  # a1 (Nutritive LTM, NOS-)
    "MBON09":      (2,  2, 1, False, 35.0, 0.000, 0.40),  # g3b'1
    "MBON10":      (8,  3, 2, False, 30.0, 0.000, 0.45),  # b'1
    "MBON11":      (0,  0, 1, False, 30.0, 0.000, 0.40),  # g1pedc>ab (MVP2)
    "MBON12":      (1,  1, 1, False, 30.0, 0.000, 0.40),  # g2a'1
    "MBON13":      (6,  1, 2, False, 24.0, 0.000, 0.50),  # a'2 (MTM/ARM)
    "MBON14":      (12, 2, 2, True,  12.0, 0.450, 0.85),  # a3 (Aversive LTM, NOS-)
    "MBON15":      (5,  0, 2, False, 24.0, 0.000, 0.50),  # a'1
    "MBON15-like": (5,  0, 2, False, 24.0, 0.000, 0.50),
    "MBON16":      (7,  2, 2, False, 24.0, 0.000, 0.50),  # a'3ap
    "MBON17":      (7,  2, 2, False, 24.0, 0.000, 0.50),  # a'3m
    "MBON17-like": (7,  2, 2, False, 24.0, 0.000, 0.50),
    "MBON18":      (11, 1, 2, True,  16.0, 0.360, 0.75),  # a2sc (LTM/ARM)
    "MBON19":      (11, 1, 2, True,  16.0, 0.360, 0.75),  # a2p3p
    "MBON20":      (0,  0, 1, False, 35.0, 0.000, 0.35),  # g1g2
    "MBON21":      (3,  3, 0, False, 40.0, 0.000, 0.35),  # g4g5
    "MBON22":      (0,  0, 1, False, 35.0, 0.000, 0.35),  # calyx
    "MBON23":      (11, 1, 2, True,  16.0, 0.360, 0.75),  # a2sp
    "MBON24":      (14, 4, 0, False, 35.0, 0.000, 0.35),  # b2g5
    "MBON25":      (0,  0, 1, False, 35.0, 0.000, 0.35),  # g1pedc
    "MBON25-like": (0,  0, 1, False, 35.0, 0.000, 0.35),
    "MBON26":      (9,  4, 0, False, 30.0, 0.000, 0.40),  # b'2d
    "MBON27":      (4,  4, 0, False, 35.0, 0.000, 0.35),  # g5d
    "MBON28":      (7,  2, 2, False, 24.0, 0.000, 0.50),  # a'3
    "MBON29":      (4,  4, 0, False, 40.0, 0.000, 0.35),  # g4g5
    "MBON30":      (1,  1, 1, False, 35.0, 0.000, 0.35),  # g1g2g3
    "MBON31":      (1,  1, 1, False, 35.0, 0.000, 0.35),  # g2
    "MBON32":      (1,  1, 1, False, 35.0, 0.000, 0.35),  # g2
    "MBON33":      (2,  2, 1, False, 35.0, 0.000, 0.35),  # g2g3
    "MBON34":      (0,  0, 1, False, 35.0, 0.000, 0.35),  # g1pedc
    "MBON35":      (1,  1, 1, False, 35.0, 0.000, 0.35),  # g2
}

DDAT_KM_BY_REGION: Final[tuple[float, float, float]] = (0.25, 0.23, 0.24)
# Shin, Copeland & Venton (J. Neurochem. 2020) & Handler (2019 GrabDA): Michaelis-Menten dDAT saturation separates 7 Hz tonic (~0.06 uM) from 40-50 Hz US (~0.75 uM)!
DDAT_VMAX_BY_REGION: Final[tuple[float, float, float]] = (3.10, 2.15, 2.65)

NOS_STRONG_DANS: Final[frozenset[str]] = frozenset({
    "PAM01", "PAM02", "PAM07", "PAM08", "PAM12", "PAM15", "PPL101", "PPL103",
})
NOS_MODERATE_DANS: Final[frozenset[str]] = frozenset({
    "PAM05", "PAM06", "PAM13", "PAM14", "PPL102",
})

MB5ZONE_DEFAULTS: Final[dict[str, float]] = {
    "dt_ms": 1.0,
    "w_max": 1.25,
    "w_init_frac": 0.80,
    "w_floor_frac": 0.05,
    "w_min_soft_frac": 0.02,
    # Manoim et al. (2022) mAChR-B lateral inhibition
    "tau_machrb_ms": 150.0,
    "k_machrb_ca": 2.0,
    "k_gio_camp": 2.5,
    # 5-zone subcellular KC axonal Ca2+ & CaM
    "tau_ca_ms": 50.0,
    "tau_cam_on_ms": 10.0,
    "tau_cam_off_ms": 140.0,
    "zone_axial_diff": 0.04,
    # Per-DAN Tsodyks-Markram vesicular DA release, KC->DAN axo-axonic & Shin 2020 dDAT
    # Low tonic u0=0.07 + burst facilitation + Michaelis-Menten dDAT saturation (7 Hz -> ~0.06 uM, 40-50 Hz US -> ~0.75 uM!)
    "da_u0": 0.07,
    "tau_da_fac_ms": 60.0,
    "tau_da_rec_ms": 115.0,
    "gamma_da_uM": 0.95,
    "alpha_dan_kc_loc": 0.30,
    "ddat_k_diff_s": 0.60,
    "kc_dan_axo_fac": 0.85,
    "kc_dan_axo_local": 0.008,
    # DAN <-> DAN & DAN -> APL Dop2R inhibition
    "tau_dop2r_girk_ms": 150.0,
    "dan_dop2r_gk_scale": 0.045,
    "apl_dop2r_supp": 2.2,
    # Rescorla-Wagner MBON -> FBN -> DAN RPE feedback & omission extinction (Eschbach 2020; Felsenberg 2017)
    "rpe_fbn_gain_ns": 1.85,
    "rpe_extinction_gain_ns": 1.25,
    # Handler et al. (2019 Cell) Dop1R1 / Dop1R2 / AC1 / PDE4
    "ec50_d1_uM": 0.58,
    "tau_d1_des_ms": 260.0,
    "d1_des_frac": 0.80,
    "tau_occ_on_ms": 15.0,
    "tau_occ_off_ms": 4500.0,
    "tau_efwd_ms": 2000.0,
    "kappa_occ": 4.0,
    "ec50_d2_uM": 0.0567,
    "tau_gq_up_ms": 250.0,
    "tau_gq_dn_ms": 3500.0,
    "tau_ip3_up_ms": 200.0,
    "tau_ip3_dn_ms": 4500.0,
    "k_rut": 1.65,
    "k_amn_camp": 0.08,
    "tau_camp_ms": 350.0,
    "k_dunce": 1.0,
    "theta_pka": 0.0020,
    # Co-localized Dop2R (G_i) tonic brake (Yamada & Aso 2024) & Satiety MP1 -> MVP2 Dop2R gate
    "tau_da_base_s": 15.0,
    "k_dop2r_ec50_uM": 0.08,
    "k_dop2r_gi": 2.2,
    "mvp2_shunt_gamma": 0.65,
    "mvp2_dop2r_gk_max_ns": 2.40,
    "relief_pam_gain_ns": 1.85,
    # Weight evolution, Handler (2019) IP3R ER-Ca2+ relief LTP, Yamada (2024) cGMP LTP & Felsenberg (2018) reconsolidation
    "k_ltd": 26.0,
    "k_ltp": 3.2,
    "k_er_ltp": 24.0,
    "k_no_forget": 0.22,        # Backward-compat param key: activity-gated NO->cGMP presynaptic LTP!
    "tau_rac1_s": 18.0,
    "k_rac1_forget": 0.085,
    "tau_lab_s": 90.0,
    "k_lab_on_s": 0.45,
    "k_ubiq_s": 0.14,
    "k_homeo": 0.0004,          # Waking STM persists until Rac1 forgetting or SHY sleep downscaling!
    "k_shy_sleep_s": 0.14,
    "k_floor": 0.10,
    "k_anc_0": 0.003,
    "k_anc_ltm": 0.030,
    # Aso et al. (2019) NOS+ DAN -> NO -> sGC -> cGMP (requires >12 Hz burst Ca2+/CaM above 7 Hz tonic pacemaker!)
    "dan_r_base_hz": 12.0,
    "tau_dan_rate_s": 0.5,
    "tau_nos_s": 1.5,
    "k_no_half_hz": 16.0,
    "tau_cgmp_s": 18.0,
    # Radish ARM vs Pagani (2009) Csw/ERK/CREB spaced-training Orb2 LTM + 0.15 Hz MP1 gate
    "k_radish_arm": 0.42,
    "tau_arm_decay_s": 3600.0,
    "csw_tau_pre_s": 1.8,
    "csw_massed_supp": 1200.0,
    "erk_tau_s": 1.1,
    "creb_gain_s": 0.95,
    "creb_tau_decay_s": 1800.0,
    "creb_spaced_thresh": 0.32,  # Requires >= 3-4 distinct post-trial rest pERK waves!
    "basal_orb2a_seed": 0.0030,  # Strictly below 0.00193/k_nuc saddle-node bifurcation -> reversible monomer (<0.05)!
    "mp1_osc_freq_hz": 0.15,
    # Live graded DPM (5-HT + amnesiac) + bistable cubic double-well Orb2 LTM
    "tau_dpm_5ht_s": 2.0,
    "tau_dpm_amn_s": 90.0,
    "dpm_grade_half": 0.025,
    "k_5ht": 0.18,
    "dpm_cons_leak": 0.05,
    "k_surp_uM": 0.08,
    "k_orb2_dev_frac": 0.16,
    "k_orb2_self": 0.50,
    "k_orb2_deg": 0.06,
    "orb2_cons_eps": 0.15,
}


class MushroomBody5Zone(nn.Module):
    """5-Zone Subcellular Compartmental Mushroom Body Plasticity Engine (v2.0)."""

    def __init__(
        self,
        engine: Any,
        *,
        dt_ms: float = 1.0,
        **param_overrides: float,
    ) -> None:
        super().__init__()
        self._engine = engine
        params = dict(MB5ZONE_DEFAULTS)
        params["dt_ms"] = float(dt_ms)
        for k, v in param_overrides.items():
            if k not in params:
                raise ValueError(f"Unknown MushroomBody5Zone parameter: {k}")
            params[k] = float(v)
        self.params = params

        self.dt_ms = float(params["dt_ms"])
        self.dt_s = self.dt_ms / 1000.0
        self.w_max = float(params["w_max"])
        self.w_init = float(params["w_init_frac"]) * self.w_max
        self.w_floor = float(params["w_floor_frac"]) * self.w_max
        self.w_min_soft = float(params["w_min_soft_frac"]) * self.w_max

        self.k_orb2_self = float(params["k_orb2_self"])
        self.k_orb2_deg = float(params["k_orb2_deg"])
        if not (0.0 < self.k_orb2_deg < 0.25 * self.k_orb2_self):
            raise ValueError("Orb2 bistability requires 0 < k_orb2_deg < 0.25 * k_orb2_self")
        disc = math.sqrt(1.0 - 4.0 * self.k_orb2_deg / self.k_orb2_self)
        self.orb2_unstable_thresh = 0.5 * (1.0 - disc)
        self.orb2_stable_high = 0.5 * (1.0 + disc)

        self._frozen: bool = False
        self.edge_update_interval_ms: int = 1
        self._step_counter: int = 0
        dev = engine.device
        dtype = torch.float32

        t = engine.tables_np
        self.kc_global_i = torch.from_numpy(t["idx_KC"]).to(device=dev, dtype=torch.long)
        self.mbon_global_i = torch.from_numpy(t["idx_MBON"]).to(device=dev, dtype=torch.long)
        self.dan_global_i = torch.from_numpy(t["idx_DAN"]).to(device=dev, dtype=torch.long)
        self.dpm_global_i = torch.from_numpy(t["idx_DPM"]).to(device=dev, dtype=torch.long)
        apl_np = t.get("idx_APL", np.zeros(0, dtype=np.int64)).astype(np.int64)
        self.apl_global_i = torch.from_numpy(apl_np).to(device=dev, dtype=torch.long)

        self.n_kc = int(self.kc_global_i.numel())
        self.n_mbon = int(self.mbon_global_i.numel())
        self.n_dan = int(self.dan_global_i.numel())
        self.n_zones = 5

        km_kc_np = t["km_kc_i"].astype(np.int64)
        km_mbon_np = t["km_mbon_i"].astype(np.int64)
        km_syn_np = t["km_syn"].astype(np.float32)
        self.n_edges = int(len(km_kc_np))

        mbon_types = [engine.cell_types[int(g)] for g in t["idx_MBON"]]
        mbon_sides = [engine.sides[int(g)] for g in t["idx_MBON"]]
        mbon_side_lr = np.array([1 if s == "R" else 0 for s in mbon_sides], dtype=np.int64)

        mbon_comp = np.zeros(self.n_mbon, dtype=np.int64)
        mbon_zone = np.zeros(self.n_mbon, dtype=np.int64)
        mbon_ddat_reg = np.ones(self.n_mbon, dtype=np.int64)
        mbon_is_ltm = np.zeros(self.n_mbon, dtype=np.float32)
        mbon_tau_cons = np.full(self.n_mbon, 30.0, dtype=np.float32)
        mbon_k_nuc = np.zeros(self.n_mbon, dtype=np.float32)
        mbon_beta = np.full(self.n_mbon, 0.40, dtype=np.float32)

        for i, mt in enumerate(mbon_types):
            spec = MBON_5ZONE_SPECS.get(mt, (1, 1, 1, False, 30.0, 0.0, 0.40))
            mbon_comp[i], mbon_zone[i], mbon_ddat_reg[i], ltm_f, tc, kn, bt = spec
            mbon_is_ltm[i] = 1.0 if ltm_f else 0.0
            mbon_tau_cons[i] = tc
            mbon_k_nuc[i] = kn if ltm_f else 0.0
            mbon_beta[i] = bt

        # Approach vs Avoid MBON indices inside `0..n_mbon-1` for closed-loop RPE & extinction
        app_set = set(int(x) for x in t.get("idx_MBON_approach", np.zeros(0, dtype=np.int64)))
        avd_set = set(int(x) for x in t.get("idx_MBON_avoid", np.zeros(0, dtype=np.int64)))
        mbon_app_loc = np.array([i for i, g in enumerate(t["idx_MBON"]) if int(g) in app_set], dtype=np.int64)
        mbon_avd_loc = np.array([i for i, g in enumerate(t["idx_MBON"]) if int(g) in avd_set], dtype=np.int64)
        self.register_buffer("mbon_app_loc", torch.from_numpy(mbon_app_loc).to(device=dev, dtype=torch.long))
        self.register_buffer("mbon_avd_loc", torch.from_numpy(mbon_avd_loc).to(device=dev, dtype=torch.long))
        self.register_buffer("mbon_side_lr_t", torch.from_numpy(mbon_side_lr).to(device=dev, dtype=torch.long))

        # MBON11 (MVP2, g1pedc>a/b) intralobar GABAergic hierarchical expression gate & MBON12 (g2a'1) reconsolidation loop
        mbon11_loc = np.array([i for i, mt in enumerate(mbon_types) if mt == "MBON11"], dtype=np.int64)
        mbon12_loc = np.array([i for i, mt in enumerate(mbon_types) if mt == "MBON12"], dtype=np.int64)
        mvp2_tgt_types = {"MBON01", "MBON02", "MBON03", "MBON04", "MBON06", "MBON07", "MBON14", "MBON18", "MBON19"}
        mvp2_tgt_w = np.array([1.0 if mt in mvp2_tgt_types else 0.0 for mt in mbon_types], dtype=np.float32)
        self.register_buffer("mbon11_loc", torch.from_numpy(mbon11_loc).to(device=dev, dtype=torch.long))
        self.register_buffer("mbon11_global_i", self.mbon_global_i.index_select(0, self.mbon11_loc) if len(mbon11_loc) else torch.zeros(0, dtype=torch.long, device=dev))
        self.register_buffer("mbon12_loc", torch.from_numpy(mbon12_loc).to(device=dev, dtype=torch.long))
        self.register_buffer("mvp2_target_mask", torch.from_numpy(mvp2_tgt_w).to(device=dev, dtype=dtype))

        # Per-KC lobe classification: KCab vs KCa'b' vs KCg!
        kc_types = [engine.cell_types[int(g)] for g in t["idx_KC"]]
        kc_sides = np.array([1 if engine.sides[int(g)] == "R" else 0 for g in t["idx_KC"]], dtype=np.int64)
        kc_is_ab_np = np.array([ct.startswith("KCab") for ct in kc_types], dtype=bool)
        kc_is_apbp_np = np.array([ct.startswith(("KCa'b'", "KCapbp", "KCa`b`")) for ct in kc_types], dtype=bool)
        kc_ddat_reg = np.array([0 if ct.startswith("KCg") else 2 for ct in kc_types], dtype=np.int64)

        self.register_buffer("kc_side_lr", torch.from_numpy(kc_sides).to(device=dev, dtype=torch.long))
        self.register_buffer("kc_is_ab_f", torch.from_numpy(kc_is_ab_np.astype(np.float32)).to(device=dev, dtype=dtype))
        self.register_buffer(
            "zone_cable_att",
            torch.tensor([[1.00, 0.96, 0.92, 0.89, 0.86]], dtype=dtype, device=dev),
        )

        edge_comp_np = mbon_comp[km_mbon_np]
        edge_zone_np = mbon_zone[km_mbon_np]
        edge_side_np = mbon_side_lr[km_mbon_np]
        edge_is_ab_np = kc_is_ab_np[km_kc_np]
        edge_is_apbp_np = kc_is_apbp_np[km_kc_np]
        edge_is_ltm_np = mbon_is_ltm[km_mbon_np] * edge_is_ab_np.astype(np.float32)
        edge_tau_cons_np = mbon_tau_cons[km_mbon_np]
        # Strictly zero Orb2 prion nucleation outside KCab LTM compartments!
        edge_k_nuc_np = (mbon_k_nuc[km_mbon_np] * edge_is_ltm_np).astype(np.float32)
        edge_beta_np = np.where(edge_is_ab_np, np.maximum(mbon_beta[km_mbon_np], 0.70), mbon_beta[km_mbon_np]).astype(np.float32)

        self.register_buffer("edge_kc", torch.from_numpy(km_kc_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_mbon", torch.from_numpy(km_mbon_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_comp", torch.from_numpy(edge_comp_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_zone", torch.from_numpy(edge_zone_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_kc_zone_flat", torch.from_numpy(km_kc_np * 5 + edge_zone_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_syn", torch.from_numpy(km_syn_np).to(device=dev, dtype=dtype))
        self.register_buffer("edge_side", torch.from_numpy(edge_side_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_tau_cons", torch.from_numpy(edge_tau_cons_np).to(device=dev, dtype=dtype))
        self.register_buffer("edge_k_nuc", torch.from_numpy(edge_k_nuc_np).to(device=dev, dtype=dtype))
        self.register_buffer("edge_beta", torch.from_numpy(edge_beta_np).to(device=dev, dtype=dtype))
        self.register_buffer("edge_is_ab", torch.from_numpy(edge_is_ab_np.astype(np.float32)).to(device=dev, dtype=dtype))
        self.register_buffer("edge_is_apbp", torch.from_numpy(edge_is_apbp_np.astype(np.float32)).to(device=dev, dtype=dtype))
        self.register_buffer("edge_is_ltm", torch.from_numpy(edge_is_ltm_np).to(device=dev, dtype=dtype))

        # Per-DAN family (PAM/PPL1/MP1) & Aso 2019 NOS+ mask
        dan_types = [engine.cell_types[int(g)] for g in t["idx_DAN"]]
        dan_pam = np.array([1.0 if dt_.startswith("PAM") else 0.0 for dt_ in dan_types], dtype=np.float32)
        dan_ppl1 = np.array([1.0 if dt_.startswith("PPL1") else 0.0 for dt_ in dan_types], dtype=np.float32)
        dan_mp1 = np.array([1.0 if dt_ == "PPL101" else 0.0 for dt_ in dan_types], dtype=np.float32)
        dan_pam_relief = np.array(
            [1.0 if dt_ in ("PAM01", "PAM02", "PAM06", "PAM08", "PAM15") else 0.0 for dt_ in dan_types],
            dtype=np.float32,
        )
        if float(dan_pam_relief.sum()) == 0.0:
            dan_pam_relief = dan_pam.copy()
        dan_ppl1_recon = np.array([1.0 if dt_ in ("PPL103", "PPL101") else 0.0 for dt_ in dan_types], dtype=np.float32)
        dan_nos = np.array(
            [1.0 if dt_ in NOS_STRONG_DANS else (0.2 if dt_ in NOS_MODERATE_DANS else 0.0) for dt_ in dan_types],
            dtype=np.float32,
        )
        self.register_buffer("dan_pam_mask", torch.from_numpy(dan_pam).to(device=dev, dtype=dtype))
        self.register_buffer("dan_ppl1_mask", torch.from_numpy(dan_ppl1).to(device=dev, dtype=dtype))
        self.register_buffer("dan_mp1_mask", torch.from_numpy(dan_mp1).to(device=dev, dtype=dtype))
        self.register_buffer("dan_pam_relief_mask", torch.from_numpy(dan_pam_relief).to(device=dev, dtype=dtype))
        self.register_buffer("dan_ppl1_recon_mask", torch.from_numpy(dan_ppl1_recon).to(device=dev, dtype=dtype))
        self.register_buffer("dan_nos_mask", torch.from_numpy(dan_nos).to(device=dev, dtype=dtype))

        # Connectome matrices W_{DAN->MBON}, W_{DAN<->DAN}, Zone-Partitioned W_{DAN->(KC,5)}, W_{KC->DAN}
        w_dm_sp = sparse.csr_matrix((t["w_dm_data"], t["w_dm_indices"], t["w_dm_indptr"]), shape=(self.n_mbon, self.n_dan), dtype=np.float32)
        w_dm_np = w_dm_sp.toarray()
        w_dd_sp = sparse.csr_matrix(
            (t["w_dd_data"] * float(params["dan_dop2r_gk_scale"]), t["w_dd_indices"], t["w_dd_indptr"]),
            shape=(self.n_dan, self.n_dan),
            dtype=np.float32,
        )
        self.register_buffer("w_dan_mbon", torch.from_numpy(w_dm_np).to(device=dev, dtype=dtype))
        self.register_buffer("w_dan_dan", torch.from_numpy(w_dd_sp.toarray()).to(device=dev, dtype=dtype))

        # Determine each DAN's anatomical axonal zone (0..4) from its strongest target MBON compartment!
        dan_zone_np = np.zeros(self.n_dan, dtype=np.int64)
        for d_i in range(self.n_dan):
            col = w_dm_np[:, d_i] if self.n_mbon > 0 else np.zeros(0)
            if col.size > 0 and float(col.max()) > 0.0:
                dan_zone_np[d_i] = int(mbon_zone[int(np.argmax(col))])
            else:
                dt_s = dan_types[d_i]
                dan_zone_np[d_i] = 0 if dt_s.startswith("PPL1") else 4

        # Build zone-segregated `(5 * n_kc, n_dan)` CSR `w_dan_kc_5z_csr` -> ZERO cross-zone DA bleed!
        w_dk_coo = sparse.csr_matrix(
            (t["w_dk_data"], t["w_dk_indices"], t["w_dk_indptr"]),
            shape=(self.n_kc, self.n_dan),
            dtype=np.float32,
        ).tocoo()
        dk_5z_rows = w_dk_coo.row.astype(np.int64) * 5 + dan_zone_np[w_dk_coo.col.astype(np.int64)]
        w_dk_5z_csr = sparse.csr_matrix(
            (w_dk_coo.data, (dk_5z_rows, w_dk_coo.col)),
            shape=(self.n_kc * 5, self.n_dan),
            dtype=np.float32,
        )
        self.w_dan_kc_5z_csr = torch.sparse_csr_tensor(
            torch.from_numpy(w_dk_5z_csr.indptr.astype(np.int32)).to(device=dev),
            torch.from_numpy(w_dk_5z_csr.indices.astype(np.int32)).to(device=dev),
            torch.from_numpy(w_dk_5z_csr.data.astype(np.float32)).to(device=dev),
            size=(self.n_kc * 5, self.n_dan),
            device=dev,
        )
        kc_zone_has_dan = (np.diff(w_dk_5z_csr.indptr) > 0).astype(np.float32)  # (5 * n_kc,)
        edge_flat_np = km_kc_np * 5 + edge_zone_np
        self.register_buffer(
            "edge_has_dan_zone",
            torch.from_numpy(kc_zone_has_dan[edge_flat_np] if len(kc_zone_has_dan) else np.zeros(self.n_edges, dtype=np.float32)).to(device=dev, dtype=dtype),
        )

        # Compile `KC -> DAN` nicotinic axo-axonic matrix `w_kd_csr` (Cervantes-Sandoval et al. 2017)
        if "w_kd_indptr" in t and len(t["w_kd_indptr"]) == self.n_dan + 1:
            self.w_kd_csr = torch.sparse_csr_tensor(
                torch.from_numpy(t["w_kd_indptr"]).to(device=dev, dtype=torch.int32),
                torch.from_numpy(t["w_kd_indices"]).to(device=dev, dtype=torch.int32),
                torch.from_numpy(t["w_kd_data"]).to(device=dev, dtype=dtype),
                size=(self.n_dan, self.n_kc),
                device=dev,
            )
            self._has_w_kd = int(t["w_kd_indptr"][-1]) > 0
        else:
            self.w_kd_csr = None
            self._has_w_kd = False

        self.w_machrb_csr = torch.sparse_csr_tensor(
            torch.from_numpy(t["w_machrb_indptr"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["w_machrb_indices"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["w_machrb_data"]).to(device=dev, dtype=dtype),
            size=(self.n_kc, self.n_kc),
            device=dev,
        )

        dpm_sides = [engine.sides[int(g)] for g in t["idx_DPM"]]
        self._dpm_l_idx = [int(g) for g, s in zip(t["idx_DPM"], dpm_sides) if s != "R"]
        self._dpm_r_idx = [int(g) for g, s in zip(t["idx_DPM"], dpm_sides) if s == "R"]
        self.register_buffer("_dpm_l_idx_t", torch.tensor(self._dpm_l_idx, dtype=torch.long, device=dev))
        self.register_buffer("_dpm_r_idx_t", torch.tensor(self._dpm_r_idx, dtype=torch.long, device=dev))
        self.register_buffer("_dpm_rel_buf", torch.zeros(2, dtype=dtype, device=dev))

        km_lut = np.asarray(DDAT_KM_BY_REGION, dtype=np.float32)
        vmax_lut = np.asarray(DDAT_VMAX_BY_REGION, dtype=np.float32)
        self.register_buffer("mbon_ddat_km", torch.from_numpy(km_lut[mbon_ddat_reg]).to(device=dev, dtype=dtype))
        self.register_buffer("mbon_ddat_vmax", torch.from_numpy(vmax_lut[mbon_ddat_reg]).to(device=dev, dtype=dtype))
        self.register_buffer("kc_ddat_km", torch.from_numpy(km_lut[kc_ddat_reg]).to(device=dev, dtype=dtype).unsqueeze(1))
        self.register_buffer("kc_ddat_vmax", torch.from_numpy(vmax_lut[kc_ddat_reg]).to(device=dev, dtype=dtype).unsqueeze(1))
        self.register_buffer("mbon_is_ltm", torch.from_numpy(mbon_is_ltm).to(device=dev, dtype=dtype))

        # Side x Zone (2, 5) pooling weights from MBON compartments for local APL Dop2R disinhibition
        sz_mbon_w = np.zeros((10, max(1, self.n_mbon)), dtype=np.float32)
        for m_i in range(self.n_mbon):
            row_sz = int(mbon_side_lr[m_i]) * 5 + int(mbon_zone[m_i])
            sz_mbon_w[row_sz, m_i] = 1.0
        row_cnt = np.maximum(sz_mbon_w.sum(axis=1, keepdims=True), 1.0)
        self.register_buffer("sz_mbon_pool", torch.from_numpy(sz_mbon_w / row_cnt).to(device=dev, dtype=dtype))

        q_ms = lambda tau: math.exp(-self.dt_ms / float(tau))
        q_s = lambda tau: math.exp(-self.dt_s / float(tau))
        self.q_machrb = q_ms(params["tau_machrb_ms"])
        self.q_ca = q_ms(params["tau_ca_ms"])
        self.q_cam_on = q_ms(params["tau_cam_on_ms"])
        self.q_cam_off = q_ms(params["tau_cam_off_ms"])
        self.q_da_fac = q_ms(params["tau_da_fac_ms"])
        self.q_da_rec = q_ms(params["tau_da_rec_ms"])
        self.q_dop2r_girk = q_ms(params["tau_dop2r_girk_ms"])
        self.q_d1_des = q_ms(params["tau_d1_des_ms"])
        self.q_occ_on = q_ms(params["tau_occ_on_ms"])
        self.q_occ_off = q_ms(params["tau_occ_off_ms"])
        self.q_efwd = q_ms(params["tau_efwd_ms"])
        self.q_gq_up = q_ms(params["tau_gq_up_ms"])
        self.q_gq_dn = q_ms(params["tau_gq_dn_ms"])
        self.q_ip3_up = q_ms(params["tau_ip3_up_ms"])
        self.q_ip3_dn = q_ms(params["tau_ip3_dn_ms"])
        self.q_rac1 = q_s(params["tau_rac1_s"])
        self.q_lab = q_s(params["tau_lab_s"])
        self.q_ppl1_fast = q_ms(120.0)
        self.q_ppl1_slow = q_ms(1800.0)
        self.q_replay_tag = q_s(1800.0)
        self.q_camp = q_ms(params["tau_camp_ms"])
        self.q_da_base = q_s(params["tau_da_base_s"])
        self.q_dan_rate = q_s(params["tau_dan_rate_s"])
        self.q_nos = q_s(params["tau_nos_s"])
        self.q_cgmp = q_s(params["tau_cgmp_s"])
        self.q_dpm_5ht = q_s(params["tau_dpm_5ht_s"])
        self.q_dpm_amn = q_s(params["tau_dpm_amn_s"])
        self.q_kc_act = q_ms(20.0)
        self.q_mbon_rpe = q_ms(35.0)
        self.q_apl_zone = q_ms(18.0)
        self.q_csw_pre_on = q_s(1.2)
        self.q_csw_pre = q_s(params["csw_tau_pre_s"])
        self.q_csw_desens_on = q_s(4.0)
        self.q_csw_desens_off = q_s(7.5)
        self.q_erk = q_s(params["erk_tau_s"])
        self.q_creb = q_s(params["creb_tau_decay_s"])

        # --- Mutable Biophysical & Molecular State Buffers ---
        self.register_buffer("kc_machrb_trace", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("gk_machrb_kc", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_ca_supp_factor", torch.ones(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_gio_camp_factor", torch.ones(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_zone_ca", torch.zeros((self.n_kc, 5), dtype=dtype, device=dev))
        self.register_buffer("kc_zone_cam", torch.zeros((self.n_kc, 5), dtype=dtype, device=dev))
        # Zone-resolved (n_kc, 5) axonal dopamine & baseline (ZERO cross-valence bleed!)
        self.register_buffer("c_da_kc", torch.zeros((self.n_kc, 5), dtype=dtype, device=dev))
        self.register_buffer("da_base_kc", torch.zeros((self.n_kc, 5), dtype=dtype, device=dev))
        self.register_buffer("kc_act_trace", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_replay_tag", torch.zeros(self.n_kc, dtype=dtype, device=dev))

        # Nuclear Csw/SHP2 -> pERK -> CREB -> Orb2A spacing effect buffers (Pagani et al. Cell 2009)
        self.register_buffer("kc_csw_pre", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_csw_desens", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_perk", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_creb", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer(
            "kc_orb2a_seed",
            torch.full((self.n_kc,), float(params["basal_orb2a_seed"]), dtype=dtype, device=dev),
        )

        # Zone-resolved `(2, 6)` APL compartmental GABA inhibition (calyx + 5 lobe zones per hemisphere)
        self.register_buffer("apl_zone_g", torch.zeros((2, 6), dtype=dtype, device=dev))

        # DAN-level states & Rescorla-Wagner RPE MBON prediction traces
        self.register_buffer("dan_u", torch.full((self.n_dan,), float(params["da_u0"]), dtype=dtype, device=dev))
        self.register_buffer("dan_x", torch.ones(self.n_dan, dtype=dtype, device=dev))
        self.register_buffer("dan_rate_hz", torch.zeros(self.n_dan, dtype=dtype, device=dev))
        self.register_buffer("dan_nos", torch.zeros(self.n_dan, dtype=dtype, device=dev))
        self.register_buffer("dan_dop2r_trace", torch.zeros(self.n_dan, dtype=dtype, device=dev))
        self.register_buffer("gk_dan_dop2r", torch.zeros(self.n_dan, dtype=dtype, device=dev))
        self.register_buffer("mbon_rate_hz", torch.zeros(self.n_mbon, dtype=dtype, device=dev))
        self.register_buffer("mbon_base_hz", torch.full((self.n_mbon,), 6.0, dtype=dtype, device=dev))

        self.register_buffer("c_da_mbon", torch.zeros(self.n_mbon, dtype=dtype, device=dev))
        self.register_buffer("da_base_mbon", torch.zeros(self.n_mbon, dtype=dtype, device=dev))
        self.register_buffer("dop2r_tonic_mbon", torch.zeros(self.n_mbon, dtype=dtype, device=dev))
        self.register_buffer("cgmp_mbon", torch.zeros(self.n_mbon, dtype=dtype, device=dev))
        self.register_buffer("recall_gate_mbon", torch.ones(self.n_mbon, dtype=dtype, device=dev))

        self.register_buffer("dpm_5ht", torch.zeros(2, dtype=dtype, device=dev))
        self.register_buffer("dpm_amn", torch.zeros(2, dtype=dtype, device=dev))
        self.register_buffer("mbon12_recon_lr", torch.full((2,), 0.50, dtype=dtype, device=dev))
        self.register_buffer("mvp2_rate_lr_hz", torch.zeros(2, dtype=dtype, device=dev))
        self.register_buffer("mvp2_shunt_mbon", torch.zeros(self.n_mbon, dtype=dtype, device=dev))
        self.register_buffer("ppl1_fast_hz", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("ppl1_slow_hz", torch.zeros(1, dtype=dtype, device=dev))

        self.register_buffer("edge_d1des", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_occ", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_efwd", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_camp", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_gq", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_ip3", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_rac1", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_lab", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_arm", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_w", torch.full((self.n_edges,), self.w_init, dtype=dtype, device=dev))
        self.register_buffer("edge_w_slow", torch.full((self.n_edges,), self.w_init, dtype=dtype, device=dev))
        self.register_buffer("edge_orb2", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("mult_buf", torch.ones(self.n_edges, dtype=dtype, device=dev))

        self.register_buffer("_mp1_osc_gate_t", torch.zeros((), dtype=dtype, device=dev))
        self.mp1_osc_gate: float = 0.0
        self.gi_from_kc: float = 0.0

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def freeze(self, frozen: bool = True) -> None:
        self._frozen = bool(frozen)

    @property
    def pam_reward_da(self) -> float:
        if self.n_dan == 0:
            return 0.0
        pam_w = torch.mv(self.w_dan_mbon, self.dan_pam_mask)
        m = pam_w > 0.05
        return float(self.c_da_mbon[m].mean().item()) if bool(m.any()) else float(self.c_da_mbon.mean().item())

    @property
    def ppl1_aversive_da(self) -> float:
        if self.n_dan == 0:
            return 0.0
        ppl_w = torch.mv(self.w_dan_mbon, self.dan_ppl1_mask)
        m = ppl_w > 0.05
        return float(self.c_da_mbon[m].mean().item()) if bool(m.any()) else 0.0

    @property
    def dpm_5ht_level(self) -> float:
        return float(self.dpm_5ht.mean().item())

    @property
    def orb2_ltm_mean(self) -> float:
        return float(self.edge_orb2.mean().item()) if self.n_edges > 0 else 0.0

    @property
    def radish_arm_mean(self) -> float:
        return float(self.edge_arm.mean().item()) if self.n_edges > 0 else 0.0

    @property
    def kc_active_fraction(self) -> float:
        return float((self.kc_act_trace > 0.1).float().mean().item()) if self.n_kc > 0 else 0.0

    @torch.no_grad()
    def apply_shy_sleep_downscaling(self, delta_power: float, dt_s: float) -> None:
        """Synaptic Homeostasis Hypothesis (Bushey, Tononi & Cirelli *Science* 2011) slow-wave renormalization.

        Proportionally downscales labile waking `edge_w` deviations toward `w_init` while strictly
        sparing `Orb2`-oligomerized consolidated LTM traces!
        """
        if self._frozen or self.n_edges == 0 or delta_power <= 1e-5:
            return
        k_shy = float(self.params["k_shy_sleep_s"]) * float(delta_power) * float(dt_s)
        orb_free = (1.0 - self.edge_orb2 / 0.80).clamp_min(0.0)
        self.edge_w.add_((self.w_init - self.edge_w) * (k_shy * orb_free)).clamp_(0.0, self.w_max)
        self._refresh_multipliers_()
        if self._engine is not None:
            self._engine.apply_kc_mbon_multipliers(self.mult_buf)

    @torch.no_grad()
    def reset_state(self, *, reset_weights: bool = True, reset_traces: bool = True) -> None:
        if reset_traces:
            self.kc_machrb_trace.zero_()
            self.gk_machrb_kc.zero_()
            self.kc_ca_supp_factor.fill_(1.0)
            self.kc_gio_camp_factor.fill_(1.0)
            self.kc_zone_ca.zero_()
            self.kc_zone_cam.zero_()
            self.c_da_kc.zero_()
            self.da_base_kc.zero_()
            self.kc_act_trace.zero_()
            self.kc_replay_tag.zero_()
            self.kc_csw_pre.zero_()
            self.kc_csw_desens.zero_()
            self.kc_perk.zero_()
            self.kc_creb.zero_()
            self.kc_orb2a_seed.fill_(float(self.params["basal_orb2a_seed"]))
            self.apl_zone_g.zero_()

            self.dan_u.fill_(float(self.params["da_u0"]))
            self.dan_x.fill_(1.0)
            self.dan_rate_hz.zero_()
            self.dan_nos.zero_()
            self.dan_dop2r_trace.zero_()
            self.gk_dan_dop2r.zero_()
            self.mbon_rate_hz.zero_()
            self.mbon_base_hz.fill_(6.0)

            self.c_da_mbon.zero_()
            self.da_base_mbon.zero_()
            self.dop2r_tonic_mbon.zero_()
            self.cgmp_mbon.zero_()
            self.recall_gate_mbon.fill_(1.0)

            self.dpm_5ht.zero_()
            self.dpm_amn.zero_()
            self.mbon12_recon_lr.fill_(0.50)
            self.mvp2_rate_lr_hz.zero_()
            self.mvp2_shunt_mbon.zero_()
            self.ppl1_fast_hz.zero_()
            self.ppl1_slow_hz.zero_()

            self.edge_d1des.zero_()
            self.edge_occ.zero_()
            self.edge_efwd.zero_()
            self.edge_camp.zero_()
            self.edge_gq.zero_()
            self.edge_ip3.zero_()
            self.edge_rac1.zero_()
            self.edge_lab.zero_()
            self._mp1_osc_gate_t.zero_()
            self.mp1_osc_gate = 0.0

        if reset_weights:
            self.edge_w.fill_(self.w_init)
            self.edge_w_slow.fill_(self.w_init)
            self.edge_orb2.zero_()
            self.edge_arm.zero_()
            self._refresh_multipliers_()
            if self._engine is not None:
                self._engine.apply_kc_mbon_multipliers(self.mult_buf)

    @torch.no_grad()
    def _refresh_multipliers_(self) -> None:
        stab_blend = torch.clamp(self.edge_beta * self.edge_orb2 * (1.0 - 0.75 * self.edge_lab) + 0.45 * self.edge_arm, max=0.95)
        w_eff = self.edge_w + stab_blend * (self.edge_w_slow - self.edge_w)
        mvp2_div = 1.0 + self.mvp2_shunt_mbon.index_select(0, self.edge_mbon)
        self.mult_buf.copy_(((w_eff / self.w_init) / mvp2_div).clamp_min(0.0))

    @torch.no_grad()
    def step_1ms(
        self,
        engine: Any = None,
        *,
        kc_spikes: torch.Tensor | None = None,
        dan_spikes: torch.Tensor | None = None,
        dpm_release: torch.Tensor | None = None,
        da_mbon_override: torch.Tensor | None = None,
        dpm_5ht_override: torch.Tensor | None = None,
        atp_ltm_gate: float = 1.0,
        mbon12_gate_override: float | None = None,
        sleep_stage: int = 0,
        replay_ripple_wave: float = 0.0,
        zt_hour: float | None = None,
        clock_amp: float = 0.0,
        pdf_occ: float = 0.60,
    ) -> torch.Tensor:
        """Advance 5-zone compartmental MB plasticity, RPE feedback & spacing cascade by 1.0 ms."""
        eng = self._engine if engine is None else engine
        if self._frozen or self.n_edges == 0:
            return self.mult_buf

        dev = self.edge_w.device
        dt = self.dt_s
        p = self.params

        if kc_spikes is None:
            kc_sp = eng.last_spikes.index_select(0, self.kc_global_i)
        else:
            kc_sp = torch.as_tensor(kc_spikes, dtype=torch.float32, device=dev).reshape(self.n_kc)

        if dan_spikes is None:
            dan_sp = eng.last_spikes.index_select(0, self.dan_global_i)
        else:
            dan_sp = torch.as_tensor(dan_spikes, dtype=torch.float32, device=dev).reshape(self.n_dan)

        if dpm_release is None:
            if eng is not None and self._dpm_l_idx_t.numel() > 0:
                dpm_l_t = eng.graded_release.index_select(0, self._dpm_l_idx_t).mean()
            else:
                dpm_l_t = self._dpm_rel_buf.new_zeros(())
            if eng is not None and self._dpm_r_idx_t.numel() > 0:
                dpm_r_t = eng.graded_release.index_select(0, self._dpm_r_idx_t).mean()
            else:
                dpm_r_t = dpm_l_t
            self._dpm_rel_buf[0] = dpm_l_t
            self._dpm_rel_buf[1] = dpm_r_t
            dpm_rel = self._dpm_rel_buf
        else:
            dpm_rel = torch.as_tensor(dpm_release, dtype=torch.float32, device=dev).reshape(2)

        # 1. KC activity, Manoim (2022) mAChR-B lateral inhibition & engine GIRK coupling
        self.kc_act_trace.mul_(self.q_kc_act).add_(kc_sp)
        self.kc_machrb_trace.mul_(self.q_machrb).add_(kc_sp)
        g_mb = torch.sparse.mm(self.w_machrb_csr, self.kc_machrb_trace.unsqueeze(1)).squeeze(1)
        self.gk_machrb_kc.copy_(g_mb)
        if eng is not None and hasattr(eng, "gk_machrb") and eng.gk_machrb.shape[0] == self.n_kc:
            eng.gk_machrb.copy_((0.025 * g_mb).unsqueeze(1))
            eng.enable_machrb = True
        self.kc_ca_supp_factor.copy_(1.0 / (1.0 + float(p["k_machrb_ca"]) * g_mb))
        self.kc_gio_camp_factor.copy_(1.0 / (1.0 + float(p["k_gio_camp"]) * g_mb))

        # 2. Compartmental `(2, 6)` APL local inhibition + `DAN -> APL` Dop2R US disinhibition (Zhou et al. 2019)
        da_sz = torch.mv(self.sz_mbon_pool, self.c_da_mbon).view(2, 5) if self.n_mbon > 0 else torch.zeros((2, 5), device=dev)
        apl_d2_supp = 1.0 / (1.0 + float(p["apl_dop2r_supp"]) * (da_sz / (da_sz + 0.08)))
        kc_mean_act = kc_sp.mean()
        apl_raw_5z = (2.8 * kc_mean_act) * apl_d2_supp
        self.apl_zone_g[:, 0].mul_(self.q_apl_zone).add_(2.2 * kc_mean_act, alpha=1.0 - self.q_apl_zone)
        self.apl_zone_g[:, 1:].mul_(self.q_apl_zone).add_(apl_raw_5z, alpha=1.0 - self.q_apl_zone)
        if eng is not None and self.apl_global_i.numel() > 0:
            da_mean_us_t = torch.clamp(0.85 * (da_sz.max() - 0.04).clamp_min(0.0), max=1.5)
            eng.add_external_conductance(self.apl_global_i, g_k_nS=da_mean_us_t)

        # 3. Genuinely Zone-Specific 5-Zone Subcellular KC Axonal Ca2+ & CaM `(n_kc, 5)`
        apl_per_kc = self.apl_zone_g[:, 1:].index_select(0, self.kc_side_lr)  # (n_kc, 5)
        d1_loc = (self.c_da_kc * self.c_da_kc) / (self.c_da_kc * self.c_da_kc + float(p["ec50_d1_uM"]) ** 2)
        d2_loc = self.c_da_kc / (self.c_da_kc + float(p["ec50_d2_uM"]))
        zone_mod = self.zone_cable_att * (1.0 + 0.22 * d1_loc) / (1.0 + 0.85 * apl_per_kc + 0.18 * d2_loc)
        ca_in = (kc_sp * self.kc_ca_supp_factor).unsqueeze(1) * zone_mod

        self.kc_zone_ca.mul_(self.q_ca).add_(ca_in)
        diff_c = float(p["zone_axial_diff"])
        if diff_c > 0.0:
            ca_prev = self.kc_zone_ca.clone()
            lap = torch.zeros_like(ca_prev)
            lap[:, 1:] += ca_prev[:, :-1] - ca_prev[:, 1:]
            lap[:, :-1] += ca_prev[:, 1:] - ca_prev[:, :-1]
            self.kc_zone_ca.add_(lap, alpha=diff_c).clamp_min_(0.0)

        cam_up = self.kc_zone_cam + (1.0 - self.q_cam_on) * (self.kc_zone_ca - self.kc_zone_cam)
        cam_dn = self.q_cam_off * self.kc_zone_cam + (1.0 - self.q_cam_off) * self.kc_zone_ca
        self.kc_zone_cam.copy_(torch.where(self.kc_zone_ca > self.kc_zone_cam, cam_up, cam_dn))

        # 4. Per-DAN Tsodyks-Markram Release + `DAN <-> DAN` Dop2R Live Engine Brake + `KC -> DAN` Axo-Axonic Gate
        u0 = float(p["da_u0"])
        s_rel = dan_sp.clamp(0.0, 1.0)
        u_next = (u0 + self.q_da_fac * (self.dan_u - u0) + u0 * (1.0 - self.dan_u) * s_rel).clamp(u0, 1.0)

        self.dan_dop2r_trace.mul_(self.q_dop2r_girk).add_(dan_sp)
        self.gk_dan_dop2r.copy_(torch.mv(self.w_dan_dan, self.dan_dop2r_trace))
        if eng is not None and self.n_dan > 0:
            eng.add_external_conductance(self.dan_global_i, g_k_nS=self.gk_dan_dop2r)

        if self._has_w_kd and self.w_kd_csr is not None:
            ach_ax_d = torch.sparse.mm(self.w_kd_csr, self.kc_act_trace.unsqueeze(1)).squeeze(1)
            ax_sq = ach_ax_d * ach_ax_d
            local_evoked = float(p["kc_dan_axo_local"]) * (ax_sq / (ax_sq + 0.09))
            fac_axo = 1.0 + float(p["kc_dan_axo_fac"]) * ach_ax_d.clamp(0.0, 1.5)
        else:
            local_evoked = torch.zeros_like(dan_sp)
            fac_axo = torch.ones_like(dan_sp)

        autorec_brake = 1.0 / (1.0 + 0.35 * self.gk_dan_dop2r)
        release_d = float(p["gamma_da_uM"]) * u_next * self.dan_x * autorec_brake * (dan_sp * fac_axo + local_evoked)
        x_next = (1.0 - self.q_da_rec * (1.0 - self.dan_x) - u_next * self.dan_x * s_rel).clamp(0.0, 1.0)
        self.dan_u.copy_(u_next)
        self.dan_x.copy_(x_next)

        # 5. Closed-Loop Compartment-Targeted `MBON -> FBN -> DAN` RPE, `MBON12` Reconsolidation,
        #    Intralobar `MBON11` (`MVP2`) Hierarchical Shunting, Satiety `MP1 -> Dop2R` & Shock-Offset Relief Rebound!
        if self.n_dan > 0:
            ppl1_cnt = self.dan_ppl1_mask.sum().clamp_min(1.0)
            ppl1_inst_hz = (dan_sp * self.dan_ppl1_mask).sum() / (ppl1_cnt * dt)
            self.ppl1_fast_hz.mul_(self.q_ppl1_fast).add_(ppl1_inst_hz, alpha=1.0 - self.q_ppl1_fast)
            self.ppl1_slow_hz.mul_(self.q_ppl1_slow).add_(ppl1_inst_hz, alpha=1.0 - self.q_ppl1_slow)
            if eng is not None:
                # Vogt et al. (eLife 2015): Shock termination (PPL1 sAHP pause below slow trace) triggers PAM-g5/b'2a relief rebound!
                relief_drop = torch.clamp((self.ppl1_slow_hz - self.ppl1_fast_hz - 4.0) / 18.0, 0.0, 1.2)
                if float(relief_drop.item()) > 1e-3:
                    eng.add_external_conductance(
                        self.dan_global_i,
                        g_exc_nS=float(p["relief_pam_gain_ns"]) * relief_drop * self.dan_pam_relief_mask,
                    )

        if mbon12_gate_override is not None:
            self.mbon12_recon_lr.fill_(max(0.0, float(mbon12_gate_override)))
        elif eng is None:
            self.mbon12_recon_lr.fill_(0.65)

        if eng is not None and self.n_mbon > 0 and self.n_dan > 0:
            mbon_sp = eng.last_spikes.index_select(0, self.mbon_global_i)
            self.mbon_rate_hz.mul_(self.q_mbon_rpe).add_(mbon_sp * (1.0 / dt), alpha=1.0 - self.q_mbon_rpe)
            self.mbon_base_hz.mul_(0.9998).add_(self.mbon_rate_hz, alpha=0.0002)

            # Intralobar MBON11 (MVP2) feedforward GABAergic shunting onto b'2 & a/b MBONs (Perisse et al. 2016)
            if self.mbon11_loc.numel() > 0:
                r11 = self.mbon_rate_hz.index_select(0, self.mbon11_loc)
                s11 = self.mbon_side_lr_t.index_select(0, self.mbon11_loc)
                r11_l = r11[s11 == 0].mean() if bool((s11 == 0).any()) else r11.mean()
                r11_r = r11[s11 == 1].mean() if bool((s11 == 1).any()) else r11_l
                self.mvp2_rate_lr_hz[0] = r11_l
                self.mvp2_rate_lr_hz[1] = r11_r
                r_mvp2_per_mbon = self.mvp2_rate_lr_hz.index_select(0, self.mbon_side_lr_t)
                mvp2_frac = r_mvp2_per_mbon / (r_mvp2_per_mbon + 22.0)
                self.mvp2_shunt_mbon.copy_(float(p["mvp2_shunt_gamma"]) * self.mvp2_target_mask * mvp2_frac)
                g_shunt_mvp2 = 3.5 * self.mvp2_target_mask * mvp2_frac
                eng.add_external_conductance(self.mbon_global_i, g_inh_nS=0.70 * g_shunt_mvp2, g_k_nS=0.30 * g_shunt_mvp2)

                # Reversible Satiety MP1 (PPL101) -> MBON11 postsynaptic Dop2R Gi/GIRK inhibition (Krashes et al. Cell 2009)!
                da_b11 = self.da_base_mbon.index_select(0, self.mbon11_loc)
                gk_d2_mvp2 = float(p["mvp2_dop2r_gk_max_ns"]) * (da_b11 / (da_b11 + 0.06))
                eng.add_external_conductance(self.mbon11_global_i, g_k_nS=gk_d2_mvp2)

            if self.mbon12_loc.numel() > 0 and mbon12_gate_override is None:
                r12 = self.mbon_rate_hz.index_select(0, self.mbon12_loc)
                s12 = self.mbon_side_lr_t.index_select(0, self.mbon12_loc)
                r12_l = r12[s12 == 0].mean() if bool((s12 == 0).any()) else r12.mean()
                r12_r = r12[s12 == 1].mean() if bool((s12 == 1).any()) else r12_l
                self.mbon12_recon_lr[0] = torch.clamp(r12_l / 18.0, 0.02, 1.5)
                self.mbon12_recon_lr[1] = torch.clamp(r12_r / 18.0, 0.02, 1.5)

            r_app = self.mbon_rate_hz.index_select(0, self.mbon_app_loc).mean() if self.mbon_app_loc.numel() else mbon_sp.new_zeros(())
            r_avd = self.mbon_rate_hz.index_select(0, self.mbon_avd_loc).mean() if self.mbon_avd_loc.numel() else mbon_sp.new_zeros(())
            m12_mean = self.mbon12_recon_lr.mean()
            # Compartment-specific FBN RPE: route omission/extinction specifically to PAM-g5/b'2a & MBON12->PPL103 reconsolidation
            # (sparing PAM11 a1 caloric LTM & PPL106 a3 LTM from single-trial broadcast!)
            v_pred_app = torch.clamp((r_app - r_avd - 1.1) / 28.0, 0.0, 1.5)
            v_pred_avd = torch.clamp((r_avd - r_app - 1.1) / 28.0, 0.0, 1.5)
            g_rpe_exc = float(p["rpe_extinction_gain_ns"]) * (
                v_pred_app * self.dan_ppl1_recon_mask
                + v_pred_avd * self.dan_pam_relief_mask
                + 0.35 * torch.clamp(m12_mean - 0.30, min=0.0) * (self.dan_ppl1_recon_mask + 0.5 * self.dan_pam_relief_mask)
            )
            g_rpe_inh = float(p["rpe_fbn_gain_ns"]) * (v_pred_app * self.dan_pam_mask + v_pred_avd * self.dan_ppl1_mask)
            eng.add_external_conductance(self.dan_global_i, g_exc_nS=g_rpe_exc, g_inh_nS=g_rpe_inh)

        k_diff = float(p["ddat_k_diff_s"])
        if da_mbon_override is None:
            j_da_m = torch.mv(self.w_dan_mbon, release_d)
            v_ddat_m = self.mbon_ddat_vmax * self.c_da_mbon / (self.mbon_ddat_km + self.c_da_mbon)
            self.c_da_mbon.add_(j_da_m).sub_((v_ddat_m + k_diff * self.c_da_mbon) * dt).clamp_min_(0.0)

            j_da_k_5z = torch.sparse.mm(self.w_dan_kc_5z_csr, release_d.unsqueeze(1)).view(self.n_kc, 5)
            v_ddat_k = self.kc_ddat_vmax * self.c_da_kc / (self.kc_ddat_km + self.c_da_kc)
            self.c_da_kc.add_(j_da_k_5z).sub_((v_ddat_k + k_diff * self.c_da_kc) * dt).clamp_min_(0.0)
        else:
            ovr = torch.as_tensor(da_mbon_override, dtype=torch.float32, device=dev).reshape(-1)
            self.c_da_mbon.copy_(ovr[0].expand(self.n_mbon) if ovr.numel() == 1 else ovr[: self.n_mbon])
            self.c_da_kc.zero_()

        da_base_m_prev = self.da_base_mbon.clone()
        da_base_k_prev = self.da_base_kc.clone()
        self.da_base_mbon.mul_(self.q_da_base).add_(self.c_da_mbon, alpha=1.0 - self.q_da_base)
        self.da_base_kc.mul_(self.q_da_base).add_(self.c_da_kc, alpha=1.0 - self.q_da_base)

        k_d2r = float(p["k_dop2r_ec50_uM"])
        self.dop2r_tonic_mbon.copy_(da_base_m_prev / (da_base_m_prev + k_d2r))

        k_surp = float(p["k_surp_uM"])
        da_surp = (self.c_da_mbon - da_base_m_prev).abs()
        self.recall_gate_mbon.copy_(k_surp / (k_surp + da_surp))

        # 6. Pagani et al. (Cell 2009) Nuclear Csw/SHP2 -> pERK -> CREB -> Orb2A Spacing Effect + 0.15 Hz MP1 Gate
        cam_max_kc = self.kc_zone_cam.max(dim=1).values
        rcam_kc = cam_max_kc / (cam_max_kc + 0.35)
        da_max_t = self.c_da_mbon.max() if self.n_mbon else cam_max_kc.new_zeros(())
        da_trial_kc = torch.maximum(self.c_da_kc.max(dim=1).values, 0.62 * da_max_t)
        d1_kc = (da_trial_kc * da_trial_kc) / (da_trial_kc * da_trial_kc + float(p["ec50_d1_uM"]) ** 2)
        i_trial_kc = rcam_kc * d1_kc  # Active CS+US coincidence load per KC
        # Waking CS+US tags participating KCs for Stage-3 8 Hz sleep replay reactivation (Dag et al. eLife 2019; Tainton-Heap 2021)
        if int(sleep_stage) == 3:
            pass
        else:
            self.kc_replay_tag.mul_(self.q_replay_tag)
        self.kc_replay_tag.add_(i_trial_kc * (1.0 - self.kc_replay_tag), alpha=min(1.0, 1.8 * dt)).clamp_(0.0, 1.0)

        ras_tgt = i_trial_kc / (i_trial_kc + 0.10)
        ras_up = self.kc_csw_pre * self.q_csw_pre_on + ras_tgt * (1.0 - self.q_csw_pre_on)
        ras_dn = self.kc_csw_pre * self.q_csw_pre
        self.kc_csw_pre.copy_(torch.where(ras_tgt > self.kc_csw_pre, ras_up, ras_dn))

        # Prolonged continuous (massed) CS+US accumulates Csw/SHP2 phosphatase desensitization (Pagani 2009),
        # preventing a single massed block from generating multiple pERK waves; spaced rest ITIs reset Csw!
        des_tgt = i_trial_kc / (i_trial_kc + 0.004)
        des_up = self.kc_csw_desens * self.q_csw_desens_on + des_tgt * (1.0 - self.q_csw_desens_on)
        des_dn = self.kc_csw_desens * self.q_csw_desens_off
        self.kc_csw_desens.copy_(torch.where(des_tgt > self.kc_csw_desens, des_up, des_dn))

        csw_phosphatase_gate = 1.0 / (1.0 + float(p["csw_massed_supp"]) * (i_trial_kc * i_trial_kc))
        csw_fresh = torch.sigmoid((0.54 - self.kc_csw_desens) / 0.035)
        erk_target = 2.35 * self.kc_csw_pre * csw_phosphatase_gate * csw_fresh
        self.kc_perk.mul_(self.q_erk).add_(erk_target, alpha=1.0 - self.q_erk)

        perk_wave = torch.clamp(self.kc_perk - 0.10, min=0.0, max=0.28) * csw_phosphatase_gate * self.kc_is_ab_f
        # Light-entrained l-LNv PDF -> PDFR Gs/cAMP maintains dCREB2 transcriptional competence (Inami et al. 2020)
        r_pdf = max(0.0, min(1.2, float(pdf_occ)))
        creb_gain_eff = float(p["creb_gain_s"]) * (0.55 + 0.75 * r_pdf)
        self.kc_creb.mul_(self.q_creb).add_(perk_wave, alpha=creb_gain_eff * dt)
        creb_exc = torch.clamp(self.kc_creb - float(p["creb_spaced_thresh"]), min=0.0)
        creb_4 = (creb_exc * creb_exc) ** 2
        spaced_orb2a = creb_4 / (creb_4 + 0.12 ** 4)
        basal_seed = float(p["basal_orb2a_seed"])
        self.kc_orb2a_seed.copy_(
            torch.maximum(self.kc_orb2a_seed * self.q_creb, basal_seed + (1.0 - basal_seed) * spaced_orb2a)
        )

        # Post-spaced-training 0.15 Hz MP1 (PPL101) oscillation inhibits ARM & gates LTM (Plaçais et al. 2012, 2017)
        mean_spaced_t = (spaced_orb2a * self.kc_is_ab_f).max() if self.n_kc > 0 else cam_max_kc.new_zeros(())
        sim_t_s = float(self._step_counter) * dt
        osc_wave = 0.5 * (1.0 + math.sin(2.0 * math.pi * float(p["mp1_osc_freq_hz"]) * sim_t_s))
        self._mp1_osc_gate_t.copy_(mean_spaced_t * float(0.45 + 0.55 * osc_wave))
        if eng is not None and self.n_dan > 0:
            eng.add_external_conductance(self.dan_global_i, g_exc_nS=0.55 * self._mp1_osc_gate_t * self.dan_mp1_mask)

        # NOS+ DAN -> NO -> sGC -> cGMP
        inst_hz = dan_sp / dt
        self.dan_rate_hz.mul_(self.q_dan_rate).add_(inst_hz, alpha=1.0 - self.q_dan_rate)
        exc_hz = (self.dan_rate_hz - float(p["dan_r_base_hz"])).clamp_min(0.0) * self.dan_nos_mask
        self.dan_nos.mul_(self.q_nos).add_(exc_hz, alpha=1.0 - self.q_nos)
        no_drive_d = self.dan_nos / (float(p["k_no_half_hz"]) + self.dan_nos)
        no_drive_m = torch.mv(self.w_dan_mbon, no_drive_d)
        self.cgmp_mbon.mul_(self.q_cgmp).add_(no_drive_m, alpha=1.0 - self.q_cgmp)

        # Live Graded DPM (5-HT + amnesiac)
        if dpm_5ht_override is not None:
            ht_ovr = torch.as_tensor(dpm_5ht_override, dtype=torch.float32, device=dev).reshape(-1).clamp_min(0.0)
            ht_v = ht_ovr[0].expand(2) if ht_ovr.numel() == 1 else ht_ovr[:2]
            self.dpm_5ht.copy_(ht_v)
            self.dpm_amn.mul_(self.q_dpm_amn).add_(ht_v, alpha=1.0 - self.q_dpm_amn)
        else:
            dpm_h = float(p["dpm_grade_half"])
            dpm_drv = dpm_rel / (dpm_rel + dpm_h)
            self.dpm_5ht.mul_(self.q_dpm_5ht).add_(dpm_drv, alpha=1.0 - self.q_dpm_5ht)
            self.dpm_amn.mul_(self.q_dpm_amn).add_(dpm_drv, alpha=1.0 - self.q_dpm_amn)

        self._step_counter += 1
        k_upd = max(1, int(self.edge_update_interval_ms))
        if (k_upd <= 1) or ((self._step_counter % k_upd) == 0):
            dt_e = dt * float(k_upd)
            q_d1_e = self.q_d1_des ** k_upd if k_upd > 1 else self.q_d1_des
            q_occ_on_e = self.q_occ_on ** k_upd if k_upd > 1 else self.q_occ_on
            q_occ_off_e = self.q_occ_off ** k_upd if k_upd > 1 else self.q_occ_off
            q_efwd_e = self.q_efwd ** k_upd if k_upd > 1 else self.q_efwd
            q_camp_e = self.q_camp ** k_upd if k_upd > 1 else self.q_camp
            q_gq_up_e = self.q_gq_up ** k_upd if k_upd > 1 else self.q_gq_up
            q_gq_dn_e = self.q_gq_dn ** k_upd if k_upd > 1 else self.q_gq_dn
            q_ip3_up_e = self.q_ip3_up ** k_upd if k_upd > 1 else self.q_ip3_up
            q_ip3_dn_e = self.q_ip3_dn ** k_upd if k_upd > 1 else self.q_ip3_dn
            q_rac1_e = self.q_rac1 ** k_upd if k_upd > 1 else self.q_rac1
            q_lab_e = self.q_lab ** k_upd if k_upd > 1 else self.q_lab

            # Lyons & Roman (2009) central PER/TIM circadian STM rhythm (ZT 15 peak) & Inami (2020) PDF Orb2 maintenance
            if zt_hour is not None and clock_amp > 1e-4:
                d_zt = ((float(zt_hour) - 15.0 + 12.0) % 24.0) - 12.0
                circ_mb = 0.74 + 0.58 * max(0.0, min(1.0, float(clock_amp))) * math.exp(-(d_zt * d_zt) / (2.0 * 3.8 * 3.8))
            else:
                circ_mb = 1.0
            k_rut_eff = float(p["k_rut"]) * circ_mb
            k_orb2_deg_eff = self.k_orb2_deg * max(0.65, min(1.35, 1.30 - 0.50 * r_pdf))
            replay_boost = (3.2 * max(0.0, float(replay_ripple_wave))) if int(sleep_stage) == 3 else 0.0

            _fused_mb_5zone_edge_cascade(
                self.kc_zone_cam,
                self.c_da_mbon,
                self.c_da_kc,
                da_base_m_prev,
                da_base_k_prev,
                self.dop2r_tonic_mbon,
                self.kc_gio_camp_factor,
                self.cgmp_mbon,
                self.recall_gate_mbon,
                self.dpm_5ht,
                self.dpm_amn,
                self.kc_orb2a_seed,
                self._mp1_osc_gate_t,
                self.mbon12_recon_lr,
                self.mvp2_shunt_mbon,
                self.edge_kc_zone_flat,
                self.edge_mbon,
                self.edge_kc,
                self.edge_side,
                self.edge_has_dan_zone,
                self.edge_is_ab,
                self.edge_is_apbp,
                self.edge_is_ltm,
                self.edge_k_nuc,
                self.edge_tau_cons,
                self.edge_beta,
                self.edge_d1des,
                self.edge_occ,
                self.edge_efwd,
                self.edge_camp,
                self.edge_gq,
                self.edge_ip3,
                self.edge_rac1,
                self.edge_lab,
                self.edge_arm,
                self.edge_w,
                self.edge_w_slow,
                self.edge_orb2,
                self.mult_buf,
                float(p["alpha_dan_kc_loc"]),
                float(p["k_dop2r_gi"]),
                float(p["ec50_d1_uM"]) ** 2,
                float(p["ec50_d2_uM"]),
                float(p["d1_des_frac"]),
                q_d1_e,
                float(p["kappa_occ"]),
                q_occ_on_e,
                q_occ_off_e,
                q_efwd_e,
                float(p["k_dunce"]),
                k_rut_eff,
                float(p["k_amn_camp"]),
                q_camp_e,
                float(p["theta_pka"]),
                q_gq_up_e,
                q_gq_dn_e,
                q_ip3_up_e,
                q_ip3_dn_e,
                q_rac1_e,
                q_lab_e,
                self.w_init,
                self.w_max,
                self.w_min_soft,
                self.w_floor,
                float(p["k_ltd"]),
                float(p["k_ltp"]),
                float(p["k_er_ltp"]),
                float(p["k_no_forget"]),
                float(p["k_rac1_forget"]),
                float(p["k_lab_on_s"]),
                float(p["k_ubiq_s"]),
                max(0.0, min(1.0, float(atp_ltm_gate))),
                replay_boost,
                float(p["k_radish_arm"]),
                float(p["tau_arm_decay_s"]),
                float(p["k_homeo"]),
                float(p["k_floor"]),
                float(p["k_anc_0"]),
                float(p["k_anc_ltm"]),
                float(p["dpm_cons_leak"]),
                float(p["k_5ht"]),
                (float(p["k_orb2_dev_frac"]) * self.w_max) ** 4,
                self.k_orb2_self,
                k_orb2_deg_eff,
                float(p["orb2_cons_eps"]),
                dt_e,
            )
            if eng is not None:
                eng.apply_kc_mbon_multipliers(self.mult_buf)
        return self.mult_buf

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        base = super().state_dict(*args, **kwargs)
        return {
            "buffers": {k: v.detach().cpu().clone() for k, v in base.items()},
            "frozen": bool(self._frozen),
            "step_counter": int(self._step_counter),
            "n_edges": int(self.n_edges),
            "n_kc": int(self.n_kc),
            "n_mbon": int(self.n_mbon),
            "n_dan": int(self.n_dan),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> None:
        bufs = state["buffers"] if "buffers" in state else state
        super().load_state_dict(bufs, strict=strict)
        if "frozen" in state:
            self._frozen = bool(state["frozen"])
        if "step_counter" in state:
            self._step_counter = int(state["step_counter"])
        self._refresh_multipliers_()
        if self._engine is not None:
            self._engine.apply_kc_mbon_multipliers(self.mult_buf)
