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
    edge_has_dan_bool: torch.Tensor,
    edge_is_ab: torch.Tensor,
    edge_is_apbp_ap: torch.Tensor,
    edge_is_apbp_m: torch.Tensor,
    edge_is_ltm: torch.Tensor,
    edge_k_nuc: torch.Tensor,
    edge_inv_tau_cons: torch.Tensor,
    edge_beta: torch.Tensor,
    edge_stm_mask: torch.Tensor,
    edge_arm_capable: torch.Tensor,
    edge_amn_gain: torch.Tensor,
    edge_d1des: torch.Tensor,
    edge_occ: torch.Tensor,
    edge_efwd: torch.Tensor,
    edge_etrace: torch.Tensor,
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
    ws: dict[str, torch.Tensor],
    cg_s: torch.Tensor,
    alpha_loc: float,
    k_dop2r_gi: float,
    ec50_d1_sq: float,
    ec50_d2: float,
    f_des: float,
    kappa_occ: float,
    inv_k_dunce: float,
    k_amn_camp: float,
    theta_pka: float,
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
    k_radish_arm: float,
    inv_tau_arm_decay_s: float,
    k_homeo: float,
    k_floor: float,
    k_anc_0: float,
    k_anc_ltm: float,
    dpm_cons_leak: float,
    k_5ht: float,
    k_orb2_4: float,
    k_orb2_self: float,
    orb2_cons_eps: float,
) -> None:
    """Preallocated in-place 5-zone Handler (2019) / Galili (2011) trace / Felsenberg (2018) / Orb2 cascade.

    MUST remain eager `@torch.no_grad()` (NEVER `@torch.jit.script` on Win32 CUDA!).
    Uses preallocated workspace tensors and 0-D GPU scalar slots (`cg_s`) for zero-alloc eager
    and Win32-safe `torch.cuda.CUDAGraph` replay.
    """
    inv_d2_mbon = ws["inv_d2_mbon"]
    inv_mvp2_mbon = ws["inv_mvp2_mbon"]
    m12_hill_lr = ws["m12_hill_lr"]
    orb2a_hill_kc = ws["orb2a_hill_kc"]

    c_cam = ws["c_cam"]
    r_cam = ws["r_cam"]
    r_eff = ws["r_eff"]
    c_da_raw = ws["c_da_raw"]
    da_base_raw = ws["da_base_raw"]
    bouton = ws["bouton"]
    g_s_ph = ws["g_s_ph"]
    pka = ws["pka"]
    g_d2 = ws["g_d2"]
    d2_us_silent = ws["d2_us_silent"]
    orb_free = ws["orb_free"]
    arm_free = ws["arm_free"]
    plast_gate = ws["plast_gate"]
    g_dpm = ws["g_dpm"]
    replay_e = ws["replay_e"]
    apbp_gate = ws["apbp_gate"]
    g_cons = ws["g_cons"]
    w_n = ws["w_n"]
    t1 = ws["t1"]
    t2 = ws["t2"]
    t3 = ws["t3"]
    t4 = ws["t4"]
    t5 = ws["t5"]
    b1 = ws["b1"]

    s_atp = cg_s[0]
    s_replay = cg_s[1]
    s_k_rut = cg_s[2]
    s_k_orb2_deg = cg_s[3]
    s_dt = cg_s[4]
    s_q_d1 = cg_s[5]
    s_q_occ_on = cg_s[6]
    s_q_occ_off = cg_s[7]
    s_q_efwd = cg_s[8]
    s_log_q_et = cg_s[9]
    s_q_camp = cg_s[10]
    s_q_gq_up = cg_s[11]
    s_q_gq_dn = cg_s[12]
    s_q_ip3_up = cg_s[13]
    s_q_ip3_dn = cg_s[14]
    s_q_rac1 = cg_s[15]
    s_q_lab = cg_s[16]
    s_g_metab = cg_s[17]
    s_g_ap = cg_s[18]
    s_g_m = cg_s[19]

    inv_w_max = 1.0 / w_max
    inv_w_init = 1.0 / w_init
    inv_w_head_er_den = 1.0 / (w_max - w_init + 0.25 * w_max)
    inv_mod_den = 1.0 / (0.30 * w_max)

    # 0. Cheap node-level pre-transforms before edge index_select
    torch.mul(dop2r_tonic_mbon, k_dop2r_gi, out=inv_d2_mbon)
    inv_d2_mbon.add_(1.0).reciprocal_()
    torch.add(mvp2_shunt_mbon, 1.0, out=inv_mvp2_mbon)
    inv_mvp2_mbon.reciprocal_()
    torch.add(mbon12_recon_lr, 0.25, out=m12_hill_lr)
    torch.div(mbon12_recon_lr, m12_hill_lr, out=m12_hill_lr)
    torch.add(kc_orb2a_seed, 0.015, out=orb2a_hill_kc)
    torch.div(kc_orb2a_seed, orb2a_hill_kc, out=orb2a_hill_kc)

    # 1. Zone-isolated raw axonal dopamine & baseline (independent of eligibility traces)
    torch.index_select(c_da_mbon, 0, edge_mbon, out=t1)
    torch.index_select(c_da_kc_5z.reshape(-1), 0, edge_kc_zone_flat, out=t3)
    torch.mul(t1, 1.0 - alpha_loc, out=t4)
    t4.add_(t3, alpha=alpha_loc)
    torch.where(edge_has_dan_bool, t4, t1, out=c_da_raw)

    torch.index_select(da_base_m_prev, 0, edge_mbon, out=t1)
    torch.index_select(da_base_k_5z_prev.reshape(-1), 0, edge_kc_zone_flat, out=t3)
    torch.mul(t1, 1.0 - alpha_loc, out=t5)
    t5.add_(t3, alpha=alpha_loc)
    torch.where(edge_has_dan_bool, t5, t1, out=da_base_raw)

    # 2. KC zone Ca2+/CaM + 2.0 s Rutabaga efwd + 3.8 s Rac1-regulated slow trace buffer (Galili 2011; Shuai 2011)
    #    Prior US-evoked IP3 (backward relief) or simultaneous US DA surge gates out storing a redundant future trace!
    torch.index_select(kc_zone_cam.reshape(-1), 0, edge_kc_zone_flat, out=c_cam)
    torch.add(c_cam, 0.35, out=t1)
    torch.div(c_cam, t1, out=r_cam)

    torch.mul(edge_ip3, -60.0, out=t3)
    t3.add_(1.0).clamp_(0.0, 1.0)
    torch.sub(c_da_raw, da_base_raw, out=t4)
    t4.sub_(0.03).clamp_min_(0.0).mul_(-20.0).add_(1.0).clamp_(0.0, 1.0)
    t3.mul_(t4).mul_(r_cam)  # r_cam_fwd

    torch.sub(edge_efwd, t3, out=t1)
    t1.mul_(s_q_efwd).add_(t3)
    torch.maximum(t3, t1, out=edge_efwd)

    torch.sub(edge_rac1, 0.22, out=t1)
    t1.clamp_min_(0.0).mul_(1.8).add_(1.0).mul_(s_log_q_et).exp_()
    torch.sub(edge_etrace, t3, out=t2)
    t2.mul_(t1).add_(t3)
    torch.maximum(t3, t2, out=edge_etrace)

    # Monotonic thresholded slow-trace readout (clean 1..5 s trace LTD while vanishing by 15 s!)
    torch.sub(edge_etrace, 0.025, out=t2)
    t2.clamp_min_(0.0)
    torch.add(t2, 0.32, out=t3)
    t2.div_(t3).mul_(0.85)  # et_eff in t2

    # Fresh Ca2+/CaM-primed efwd drives higher Rutabaga AC1 Vmax than late trace buffer -> strict G=0 < 1 < 3 < 5 < 15 s!
    torch.mul(edge_efwd, 1.35, out=t1)
    torch.maximum(t1, t2, out=r_eff)
    torch.maximum(r_eff, r_cam, out=r_eff)

    # Trace-primed bouton_gate + Dop1R1 phasic signal (ZERO spurious CS-alone LTD!)
    torch.mul(edge_efwd, 0.85, out=bouton)
    torch.maximum(bouton, t2, out=bouton)
    torch.maximum(bouton, r_cam, out=bouton)
    bouton.mul_(0.35).add_(0.65)
    torch.mul(c_da_raw, bouton, out=t4)  # c_da_e
    torch.mul(da_base_raw, bouton, out=t5)  # da_base_e

    torch.mul(t4, t4, out=t1)
    torch.add(t1, ec50_d1_sq, out=t3)
    t1.div_(t3)  # g_d1
    torch.mul(t5, t5, out=t3)
    torch.add(t3, ec50_d1_sq, out=t4)
    t3.div_(t4)  # g_d1_base

    g_s_ph.copy_(t1).add_(edge_d1des, alpha=-f_des).add_(t3, alpha=-(1.0 - f_des)).clamp_min_(0.0)
    torch.sub(edge_d1des, t1, out=t4)
    t4.mul_(s_q_d1).add_(t1)
    edge_d1des.copy_(t4)

    # 3. Backward US -> CS Rutabaga occlusion ONLY when NO prior CS forward trace exists!
    torch.mul(edge_efwd, 0.85, out=t1)
    torch.maximum(t1, t2, out=t1)
    torch.maximum(t1, r_cam, out=t1)
    t1.mul_(5.5).clamp_(0.0, 1.0).neg_().add_(1.0)
    t1.mul_(g_s_ph).mul_(kappa_occ).clamp_max_(1.0)  # occ_tgt

    torch.sub(edge_occ, t1, out=t2)
    t2.mul_(s_q_occ_on).add_(t1)  # occ_up
    torch.sub(edge_occ, t1, out=t3)
    t3.mul_(s_q_occ_off).add_(t1)  # occ_dn
    torch.gt(t1, edge_occ, out=b1)
    torch.where(b1, t2, t3, out=edge_occ)

    # 4. AC1 (Rutabaga) -> cAMP -> PKA (odor-alone strictly 0.0!)
    torch.index_select(kc_gio_camp_factor, 0, edge_kc, out=t1)
    torch.index_select(inv_d2_mbon, 0, edge_mbon, out=t2)
    t1.mul_(t2)  # g_gi_e
    t2.copy_(edge_occ).neg_().add_(1.0).clamp_min_(0.0)
    t3.copy_(r_eff).mul_(0.35).add_(0.65)
    t1.mul_(t2).mul_(r_eff).mul_(t3).mul_(g_s_ph).mul_(s_k_rut).mul_(inv_k_dunce)  # ac_drive
    torch.sub(edge_camp, t1, out=t2)
    t2.mul_(s_q_camp).add_(t1)
    edge_camp.copy_(t2)
    torch.sub(edge_camp, theta_pka, out=pka)
    pka.clamp_min_(0.0)

    # US-evoked Rutabaga readout consumes/depletes the forward eligibility trace so already-reinforced
    # CS trials do not carry stale forward LTD into subsequent backward relief trials!
    torch.mul(g_s_ph, s_dt, out=t2)
    t2.mul_(-4.5).exp_()
    edge_efwd.mul_(t2)
    edge_etrace.mul_(t2)

    # 5. Handler (2019) Dop1R2 (DAMB) -> G_q -> IP3 -> IP3R ER-Ca2+ Relief LTP (trace-aware silence gate!)
    torch.add(c_da_raw, ec50_d2, out=t1)
    torch.div(c_da_raw, t1, out=g_d2)
    torch.add(da_base_raw, ec50_d2, out=t1)
    torch.div(da_base_raw, t1, out=t2)  # g_d2_base

    torch.sub(c_da_raw, da_base_raw, out=t1)
    t1.sub_(0.11).clamp_min_(0.0)
    t1.mul_(t1)
    torch.add(t1, 0.01, out=t3)
    t1.div_(t3)  # d2_us

    torch.mul(r_cam, -3.5, out=t3)
    t3.add_(1.0).clamp_min_(0.0)
    torch.mul(t1, t3, out=d2_us_silent)

    torch.sub(edge_gq, d2_us_silent, out=t1)
    t1.mul_(s_q_gq_up).add_(d2_us_silent)
    torch.sub(edge_gq, d2_us_silent, out=t3)
    t3.mul_(s_q_gq_dn).add_(d2_us_silent)
    torch.gt(d2_us_silent, edge_gq, out=b1)
    torch.where(b1, t1, t3, out=edge_gq)

    torch.sub(edge_ip3, d2_us_silent, out=t1)
    t1.mul_(s_q_ip3_up).add_(d2_us_silent)
    torch.mul(edge_ip3, s_q_ip3_dn, out=t3)
    torch.gt(d2_us_silent, edge_ip3, out=b1)
    torch.where(b1, t1, t3, out=edge_ip3)

    # IP3R bell-shaped Ca2+ store release (ca_er_rel -> t4)
    torch.add(edge_ip3, 0.12, out=t3)
    torch.div(edge_ip3, t3, out=t1)
    t1.mul_(t1)  # ip3_hill^2
    torch.mul(c_cam, c_cam, out=t3)  # cam2
    torch.add(t3, 0.040, out=t4)
    torch.div(t3, t4, out=t4)
    t1.mul_(t4)
    torch.add(t3, 4.84, out=t4)
    t4.reciprocal_().mul_(4.84)
    t1.mul_(t4)
    torch.mul(g_s_ph, -3.0, out=t4)
    t4.add_(1.0).clamp_min_(0.0)
    t4.mul_(t1)  # ca_er_rel

    # 6. Unpaired Dop1R2 -> Rac1 active STM forgetting (t2 still holds g_d2_base)
    torch.add(g_d2, t2, alpha=-0.5, out=t1)
    t1.clamp_min_(0.0)
    torch.mul(r_cam, -2.5, out=t3)
    t3.add_(1.0).clamp_min_(0.0)
    t1.mul_(t3)  # unpaired_d2
    torch.sub(edge_rac1, t1, out=t3)
    t3.mul_(s_q_rac1).add_(t1)
    edge_rac1.copy_(t3)

    # 7. Felsenberg (2018) CS-only reactivation reconsolidation labilization
    torch.sub(c_da_raw, 0.16, out=t1)
    t1.mul_(4.5).clamp_(0.0, 1.0)  # us_active
    torch.sub(edge_w_slow, w_init, out=t2)
    t2.abs_().mul_(inv_mod_den).clamp_(0.0, 1.0)  # mod_trace
    t3.copy_(t1).neg_().add_(1.0).clamp_min_(0.0).mul_(r_cam).mul_(t2)  # pe_react
    torch.mul(edge_lab, s_q_lab, out=t2)
    t5.copy_(edge_lab).neg_().add_(1.0)
    t3.mul_(edge_orb2).mul_(t5).mul_(k_lab_on).mul_(s_dt)
    t2.add_(t3).clamp_(0.0, 1.0)
    edge_lab.copy_(t2)

    # 8. Weight evolution (LTD, ER-Ca2+ relief LTP, cGMP LTP, Rac1 forgetting, homeo, slow anchor)
    torch.mul(edge_lab, -0.80, out=t2)
    t2.add_(1.0).mul_(edge_orb2)  # orb_lock
    torch.mul(t2, -1.25, out=orb_free)  # -1.0 / 0.80
    orb_free.add_(1.0).clamp_(0.0, 1.0)
    torch.mul(edge_arm, -0.85, out=arm_free)
    arm_free.add_(1.0).clamp_min_(0.0)
    torch.mul(edge_ip3, 3.0, out=plast_gate)
    plast_gate.clamp_(0.0, 1.0)
    torch.maximum(plast_gate, t1, out=plast_gate)
    torch.maximum(plast_gate, orb_free, out=plast_gate)

    w_n.copy_(edge_w)
    # LTD
    torch.sub(edge_w, w_min_soft, out=t3)
    t3.clamp_min_(0.0).mul_(inv_w_max).mul_(pka).mul_(plast_gate).mul_(s_dt)
    w_n.add_(t3, alpha=-k_ltd)
    # LTP (Gq + ER-Ca2+ relief)
    torch.sub(w_max, edge_w, out=t3)
    t3.clamp_min_(0.0)
    torch.mul(t3, inv_w_max, out=t1)  # w_head
    torch.mul(c_cam, edge_gq, out=t5)
    t5.mul_(t1).mul_(k_ltp)
    t3.mul_(inv_w_head_er_den).mul_(t4).mul_(k_er_ltp)  # t4 = ca_er_rel
    t5.add_(t3).mul_(plast_gate).mul_(s_dt)
    w_n.add_(t5)
    # Activity-gated NO -> cGMP presynaptic LTP (Yamada 2024)
    torch.index_select(cgmp_mbon, 0, edge_mbon, out=t3)
    t3.mul_(r_cam).mul_(t1).mul_(orb_free).mul_(s_dt)
    w_n.add_(t3, alpha=k_cgmp_ltp)
    # Labile STM Rac1 forgetting + waking homeostasis + floor + slow anchor
    torch.sub(w_init, edge_w, out=t3)
    t5.copy_(r_cam).neg_().add_(1.0).clamp_min_(0.0)
    t5.mul_(edge_stm_mask).mul_(edge_rac1).mul_(t3).mul_(inv_w_max).mul_(orb_free).mul_(arm_free).mul_(s_dt)
    w_n.add_(t5, alpha=k_rac1_forget)
    t3.mul_(orb_free).mul_(arm_free).mul_(k_homeo)
    torch.sub(w_floor, edge_w, out=t5)
    t5.clamp_min_(0.0).mul_(k_floor)
    t3.add_(t5).mul_(s_dt)
    w_n.add_(t3)
    torch.mul(t2, k_anc_ltm, out=t3)  # t2 = orb_lock
    t3.add_(edge_arm, alpha=0.012).add_(k_anc_0)
    torch.sub(edge_w_slow, edge_w, out=t5)
    t5.mul_(t3).mul_(s_dt)
    w_n.add_(t5)
    w_n.clamp_(0.0, w_max)

    # 9. Graded DPM + sleep replay + Radish ARM vs Orb2 prion consolidation
    torch.index_select(dpm_5ht, 0, edge_side, out=t1)
    torch.index_select(dpm_amn, 0, edge_side, out=t2)
    torch.mul(edge_amn_gain, 0.65, out=t3)
    t3.add_(k_amn_camp).mul_(t2).add_(t1)  # dpm_sig
    torch.add(t3, k_5ht, out=t1)
    t3.div_(t1).mul_(1.0 - dpm_cons_leak).add_(dpm_cons_leak)
    g_dpm.copy_(t3)

    torch.mul(r_cam, edge_is_ab, out=replay_e)
    replay_e.mul_(s_replay).add_(1.0)
    # Chouhan et al. (Nature 2021) fed-sleep KCa'b'-ap vs starved-awake dNPF KCa'b'-m consolidation switch
    torch.mul(edge_is_apbp_ap, s_g_ap, out=apbp_gate)
    apbp_gate.sub_(edge_is_apbp_ap)
    torch.mul(edge_is_apbp_m, s_g_m, out=t1)
    t1.sub_(edge_is_apbp_m)
    apbp_gate.add_(t1).add_(1.0)
    torch.index_select(recall_gate_mbon, 0, edge_mbon, out=t4)  # recall_gate_e
    torch.mul(t4, g_dpm, out=g_cons)
    g_cons.mul_(replay_e).mul_(apbp_gate)

    torch.sub(w_n, w_init, out=t1)
    t1.abs_()
    t1.mul_(t1)
    t1.mul_(t1)  # dev_4
    torch.add(t1, k_orb2_4, out=t2)
    t1.div_(t2)  # hill_orb

    # Radish ARM
    t2.copy_(edge_arm).neg_().add_(1.0).mul_(edge_arm_capable).mul_(g_cons).mul_(t1).mul_(k_radish_arm)
    t3.fill_(1.0).sub_(mp1_osc_gate)
    t2.mul_(t3)
    t2.add_(edge_arm, alpha=-inv_tau_arm_decay_s)
    torch.mul(edge_arm, mp1_osc_gate, out=t3)
    t2.add_(t3, alpha=-0.35)
    t2.mul_(s_dt)
    edge_arm.add_(t2).clamp_(0.0, 1.0)

    # Csw/ERK/CREB-gated Orb2A -> Orb2B prion oligomerization + reconsolidation
    torch.index_select(kc_orb2a_seed, 0, edge_kc, out=t2)
    t2.mul_(edge_is_ltm)  # orb2a_e
    torch.index_select(m12_hill_lr, 0, edge_side, out=t3)
    torch.index_select(orb2a_hill_kc, 0, edge_kc, out=t5)
    t3.mul_(t5).mul_(g_dpm).mul_(s_atp).mul_(2.2).clamp_(0.0, 1.0)  # g_recon
    t3.neg_().add_(1.0).clamp_(0.0, 1.0).mul_(edge_lab).mul_(edge_orb2).mul_(k_ubiq)
    t5.copy_(edge_orb2).neg_().add_(1.0)
    t2.mul_(edge_k_nuc).mul_(g_cons).mul_(t1).mul_(t5).mul_(s_g_metab)
    torch.mul(edge_orb2, edge_orb2, out=t1)
    t1.mul_(t5).mul_(k_orb2_self)
    t2.add_(t1).sub_(t3)
    torch.mul(edge_orb2, s_k_orb2_deg, out=t1)
    t2.sub_(t1).mul_(s_dt)
    edge_orb2.add_(t2).clamp_(0.0, 1.0)

    edge_w.copy_(w_n)

    # Slow consolidation anchor w_slow
    torch.mul(g_dpm, orb2_cons_eps, out=t1)
    t1.add_(edge_arm, alpha=0.35).add_(edge_orb2, alpha=1.0 - orb2_cons_eps)
    t1.mul_(t4).mul_(replay_e).mul_(apbp_gate).mul_(edge_inv_tau_cons).mul_(s_dt).neg_().exp_()
    t1.neg_().add_(1.0)
    torch.sub(edge_w, edge_w_slow, out=t2)
    t2.mul_(t1)
    edge_w_slow.add_(t2).clamp_(0.0, w_max)

    # Effective synaptic multiplier with intralobar MBON11 (MVP2) shunting
    torch.mul(edge_lab, -0.75, out=t1)
    t1.add_(1.0).mul_(edge_orb2).mul_(edge_beta).add_(edge_arm, alpha=0.45).clamp_max_(0.95)
    torch.sub(edge_w_slow, edge_w, out=t2)
    t2.mul_(t1).add_(edge_w).mul_(inv_w_init)
    torch.index_select(inv_mvp2_mbon, 0, edge_mbon, out=t1)
    torch.mul(t2, t1, out=mult_buf)
    mult_buf.clamp_min_(0.0)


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
    # Rescorla-Wagner MBON -> FBN -> DAN RPE, Second-Order Conditioning & Parallel Extinction (Eschbach 2020; Yamada 2023; Felsenberg 2017/2018)
    "rpe_fbn_gain_ns": 1.85,
    "rpe_extinction_gain_ns": 2.85,
    "soc_fbn_gain_ns": 1.65,
    "tau_v_fast_ms": 120.0,
    "tau_v_block_ms": 240.0,
    "tau_v_block_off_ms": 360.0,
    "tau_v_slow_ms": 1600.0,
    "rpe_block_g_inh_ns": 9.50,
    "rpe_block_g_k_ns": 3.20,
    "rpe_block_presyn_k": 5.50,
    "tau_lhon_rate_ms": 35.0,
    "lh_valence_w_lh": 0.45,
    "lh_valence_w_mb": 0.85,
    "lh_valence_r0_hz": 6.0,
    # Handler et al. (2019 Cell) Dop1R1 / Dop1R2 / AC1 / PDE4 + Galili (2011) / Shuai (2011) 3.8 s trace buffer
    "ec50_d1_uM": 0.58,
    "tau_d1_des_ms": 260.0,
    "d1_des_frac": 0.80,
    "tau_occ_on_ms": 15.0,
    "tau_occ_off_ms": 4500.0,
    "tau_efwd_ms": 2000.0,
    "tau_etrace_ms": 3800.0,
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
    "mvp2_dop2r_fast_mix": 0.75,
    "mvp2_hunger_exc_ns": 0.85,
    "mvp2_satiety_mp1_exc_ns": 1.65,
    "mvp2_dnpf_mp1_inh_ns": 2.40,
    "mvp2_conflict_g_inh_ns": 5.50,
    "relief_pam_gain_ns": 0.55,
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
    # Starvation metabolic LTM triage threshold & slope (Placais & Preat Science 2013)
    "starve_ltm_e_half": 0.28,
    "starve_ltm_e_slope": 0.045,
}


class MushroomBody5Zone(nn.Module):
    """5-Zone Subcellular Compartmental Mushroom Body Plasticity Engine (v3.0)."""

    _DYNAMIC_BUFFER_NAMES: Final[tuple[str, ...]] = (
        "kc_machrb_trace",
        "gk_machrb_kc",
        "kc_ca_supp_factor",
        "kc_gio_camp_factor",
        "kc_zone_ca",
        "kc_zone_cam",
        "c_da_kc",
        "da_base_kc",
        "kc_act_trace",
        "kc_replay_tag",
        "kc_csw_pre",
        "kc_csw_desens",
        "kc_perk",
        "kc_creb",
        "kc_orb2a_seed",
        "apl_zone_g",
        "dan_u",
        "dan_x",
        "dan_rate_hz",
        "dan_nos",
        "dan_dop2r_trace",
        "gk_dan_dop2r",
        "dan_rpe_brake",
        "mbon_rate_hz",
        "mbon_base_hz",
        "c_da_mbon",
        "da_base_mbon",
        "dop2r_tonic_mbon",
        "cgmp_mbon",
        "recall_gate_mbon",
        "dpm_5ht",
        "dpm_amn",
        "mbon12_recon_lr",
        "mvp2_rate_lr_hz",
        "mvp2_shunt_mbon",
        "ppl1_fast_hz",
        "ppl1_slow_hz",
        "pam_fast_hz",
        "pam_nonsoc_fast_hz",
        "v_app_fast",
        "v_app_block",
        "v_app_slow",
        "v_avd_fast",
        "v_avd_block",
        "v_avd_slow",
        "soc_hub_rate_hz",
        "fbn_block_rate_hz",
        "fbn_omiss_rate_hz",
        "lhon_app_rate_hz",
        "lhon_avd_rate_hz",
        "mbon_app_rate_hz",
        "mbon_avd_rate_hz",
        "edge_d1des",
        "edge_occ",
        "edge_efwd",
        "edge_etrace",
        "edge_camp",
        "edge_gq",
        "edge_ip3",
        "edge_rac1",
        "edge_lab",
        "edge_arm",
        "edge_w",
        "edge_w_slow",
        "edge_orb2",
        "mult_buf",
        "_mp1_osc_gate_t",
    )

    _V13_ZERO_COMPAT_BUFFERS: Final[tuple[str, ...]] = (
        "edge_etrace",
        "pam_fast_hz",
        "pam_nonsoc_fast_hz",
        "v_app_fast",
        "v_app_block",
        "v_app_slow",
        "v_avd_fast",
        "v_avd_block",
        "v_avd_slow",
        "soc_hub_rate_hz",
        "fbn_block_rate_hz",
        "fbn_omiss_rate_hz",
        "lhon_app_rate_hz",
        "lhon_avd_rate_hz",
        "mbon_app_rate_hz",
        "mbon_avd_rate_hz",
    )

    _V15_ONES_COMPAT_BUFFERS: Final[tuple[str, ...]] = (
        "dan_rpe_brake",
    )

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
        mbon11_l_loc = np.array([i for i in mbon11_loc if mbon_side_lr[i] == 0], dtype=np.int64)
        mbon11_r_loc = np.array([i for i in mbon11_loc if mbon_side_lr[i] == 1], dtype=np.int64)
        mbon12_l_loc = np.array([i for i in mbon12_loc if mbon_side_lr[i] == 0], dtype=np.int64)
        mbon12_r_loc = np.array([i for i in mbon12_loc if mbon_side_lr[i] == 1], dtype=np.int64)
        # Selective avoidance-only MVP2 (MBON11) feedforward GABAergic targets (Perisse 2016; Sayin 2019; Siju 2020)
        mvp2_avd_core = {"MBON01", "MBON02", "MBON03", "MBON04", "MBON05", "MBON24", "MBON29", "MBON30"}
        mvp2_tgt_w = np.array(
            [1.0 if mt in mvp2_avd_core else (0.55 if mt == "MBON07" else 0.0) for mt in mbon_types],
            dtype=np.float32,
        )
        mvp2_leg_types = {"MBON01", "MBON02", "MBON03", "MBON04", "MBON06", "MBON07", "MBON14", "MBON18", "MBON19"}
        mvp2_leg_w = np.array([1.0 if mt in mvp2_leg_types else 0.0 for mt in mbon_types], dtype=np.float32)
        self.register_buffer("mbon11_loc", torch.from_numpy(mbon11_loc).to(device=dev, dtype=torch.long))
        self.register_buffer("mbon11_l_loc", torch.from_numpy(mbon11_l_loc).to(device=dev, dtype=torch.long))
        self.register_buffer("mbon11_r_loc", torch.from_numpy(mbon11_r_loc).to(device=dev, dtype=torch.long))
        self.register_buffer("mbon11_global_i", self.mbon_global_i.index_select(0, self.mbon11_loc) if len(mbon11_loc) else torch.zeros(0, dtype=torch.long, device=dev))
        self.register_buffer("mbon12_loc", torch.from_numpy(mbon12_loc).to(device=dev, dtype=torch.long))
        self.register_buffer("mbon12_l_loc", torch.from_numpy(mbon12_l_loc).to(device=dev, dtype=torch.long))
        self.register_buffer("mbon12_r_loc", torch.from_numpy(mbon12_r_loc).to(device=dev, dtype=torch.long))
        self.register_buffer("mvp2_target_mask", torch.from_numpy(mvp2_tgt_w).to(device=dev, dtype=dtype))
        self.register_buffer("_mvp2_legacy_mask", torch.from_numpy(mvp2_leg_w).to(device=dev, dtype=dtype))
        self._has_mbon11_l: bool = int(len(mbon11_l_loc)) > 0
        self._has_mbon11_r: bool = int(len(mbon11_r_loc)) > 0
        self._has_mbon12_l: bool = int(len(mbon12_l_loc)) > 0
        self._has_mbon12_r: bool = int(len(mbon12_r_loc)) > 0

        # Resolve Second-Order Conditioning (SOC) hub & Lateral Horn (LH) innate-vs-learned populations
        def _resolve_group(table_key: str, query_names: tuple[str, ...]) -> torch.Tensor:
            if table_key in t and len(t[table_key]) > 0:
                return torch.from_numpy(np.asarray(t[table_key], dtype=np.int64)).to(device=dev, dtype=torch.long)
            resolve_fn = getattr(engine, "resolve_indices", None)
            if callable(resolve_fn):
                parts = [np.asarray(resolve_fn(q), dtype=np.int64) for q in query_names]
                non_empty = [p_arr for p_arr in parts if len(p_arr) > 0]
                if non_empty:
                    return torch.from_numpy(np.unique(np.concatenate(non_empty))).to(device=dev, dtype=torch.long)
            return torch.zeros(0, dtype=torch.long, device=dev)

        self.soc_hub_global_i = _resolve_group("", ("SMP108", "CRE011", "SMP177", "AVLP749m"))
        self.fbn_block_global_i = _resolve_group("", ("CRE042", "LHCENT3", "CRE055"))
        self.fbn_omiss_ppl1_global_i = _resolve_group("", ("SMP353", "SMP354", "CRE027"))
        self.lhon_app_global_i = _resolve_group("idx_LHON_approach", ("LHON_approach", "LHPD2a1", "LHPD2b1"))
        self.lhon_avd_global_i = _resolve_group("idx_LHON_avoid", ("LHON_avoid", "LHAV4d1", "LHPV4b3", "LHAV7a7"))
        self.lh_mb_conv_global_i = _resolve_group("idx_LH_MB_conv", ("LH_MB_conv", "CRE011", "AVLP749m"))

        # Per-KC lobe classification: KCab vs KCa'b' vs KCg + visual/multimodal accessory calyx (KCg-d/KCab-p/KCg-s1..4)!
        kc_types = [engine.cell_types[int(g)] for g in t["idx_KC"]]
        kc_sides = np.array([1 if engine.sides[int(g)] == "R" else 0 for g in t["idx_KC"]], dtype=np.int64)
        kc_is_ab_np = np.array([ct.startswith("KCab") for ct in kc_types], dtype=bool)
        kc_is_apbp_np = np.array([ct.startswith(("KCa'b'", "KCapbp", "KCa`b`")) for ct in kc_types], dtype=bool)
        kc_is_apbp_ap_np = np.array([ct.startswith(("KCa'b'-ap", "KCapbp-ap", "KCa`b`-ap")) for ct in kc_types], dtype=bool)
        kc_is_apbp_m_np = np.array([ct.startswith(("KCa'b'-m", "KCapbp-m", "KCa`b`-m")) for ct in kc_types], dtype=bool)
        kc_is_visual_np = np.array([ct.startswith(("KCg-d", "KCab-p", "KCg-s")) for ct in kc_types], dtype=bool)
        kc_ddat_reg = np.array([0 if ct.startswith("KCg") else 2 for ct in kc_types], dtype=np.int64)

        self.register_buffer("kc_side_lr", torch.from_numpy(kc_sides).to(device=dev, dtype=torch.long))
        self.register_buffer("kc_is_ab_f", torch.from_numpy(kc_is_ab_np.astype(np.float32)).to(device=dev, dtype=dtype))
        self.register_buffer("kc_is_visual", torch.from_numpy(kc_is_visual_np.astype(np.float32)).to(device=dev, dtype=dtype))
        self._kc_vis_idx = torch.from_numpy(np.nonzero(kc_is_visual_np)[0].astype(np.int64)).to(device=dev, dtype=torch.long)
        self.register_buffer(
            "zone_cable_att",
            torch.tensor([[1.00, 0.96, 0.92, 0.89, 0.86]], dtype=dtype, device=dev),
        )

        edge_comp_np = mbon_comp[km_mbon_np]
        edge_zone_np = mbon_zone[km_mbon_np]
        edge_side_np = mbon_side_lr[km_mbon_np]
        edge_is_ab_np = kc_is_ab_np[km_kc_np]
        edge_is_apbp_np = kc_is_apbp_np[km_kc_np]
        edge_is_apbp_ap_np = kc_is_apbp_ap_np[km_kc_np]
        edge_is_apbp_m_np = kc_is_apbp_m_np[km_kc_np]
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
        self.register_buffer("edge_is_apbp_ap", torch.from_numpy(edge_is_apbp_ap_np.astype(np.float32)).to(device=dev, dtype=dtype))
        self.register_buffer("edge_is_apbp_m", torch.from_numpy(edge_is_apbp_m_np.astype(np.float32)).to(device=dev, dtype=dtype))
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
        # Second-Order Conditioning (Yamada et al. eLife 2023): student DANs strictly excluding PAM11 (a1) & PPL106 (a3)!
        dan_pam_soc = np.array(
            [1.0 if dt_ in ("PAM01", "PAM02", "PAM06", "PAM08") else 0.0 for dt_ in dan_types],
            dtype=np.float32,
        )
        if float(dan_pam_soc.sum()) == 0.0:
            dan_pam_soc = np.array(
                [1.0 if (dt_.startswith("PAM") and dt_ != "PAM11") else 0.0 for dt_ in dan_types],
                dtype=np.float32,
            )
        dan_ppl1_soc = np.array(
            [1.0 if dt_ in ("PPL101", "PPL102", "PPL103") else 0.0 for dt_ in dan_types],
            dtype=np.float32,
        )
        if float(dan_ppl1_soc.sum()) == 0.0:
            dan_ppl1_soc = np.array(
                [1.0 if (dt_.startswith("PPL1") and dt_ != "PPL106") else 0.0 for dt_ in dan_types],
                dtype=np.float32,
            )
        # Parallel Extinction Without Erasure (Felsenberg 2017/2018): Zone-4 PAM01/02/04/05/06 (g5/b'2/b2, zero a1) & Zone-0/1 PPL101/102/105
        dan_pam_ext = np.array(
            [1.0 if dt_ in ("PAM01", "PAM02", "PAM04", "PAM05", "PAM06") else 0.0 for dt_ in dan_types],
            dtype=np.float32,
        )
        if float(dan_pam_ext.sum()) == 0.0:
            dan_pam_ext = dan_pam_soc.copy()
        dan_ppl1_ext = np.array(
            [1.0 if dt_ in ("PPL101", "PPL102", "PPL105") else 0.0 for dt_ in dan_types],
            dtype=np.float32,
        )
        if float(dan_ppl1_ext.sum()) == 0.0:
            dan_ppl1_ext = dan_ppl1_soc.copy()
        dan_pam_nonsoc = np.clip(dan_pam - dan_pam_soc, 0.0, 1.0).astype(np.float32)
        if float(dan_pam_nonsoc.sum()) == 0.0:
            dan_pam_nonsoc = dan_pam.copy()
        dan_nos = np.array(
            [1.0 if dt_ in NOS_STRONG_DANS else (0.2 if dt_ in NOS_MODERATE_DANS else 0.0) for dt_ in dan_types],
            dtype=np.float32,
        )
        self.register_buffer("dan_pam_mask", torch.from_numpy(dan_pam).to(device=dev, dtype=dtype))
        self.register_buffer("dan_ppl1_mask", torch.from_numpy(dan_ppl1).to(device=dev, dtype=dtype))
        self.register_buffer("dan_mp1_mask", torch.from_numpy(dan_mp1).to(device=dev, dtype=dtype))
        self.register_buffer("dan_pam_relief_mask", torch.from_numpy(dan_pam_relief).to(device=dev, dtype=dtype))
        self.register_buffer("dan_ppl1_recon_mask", torch.from_numpy(dan_ppl1_recon).to(device=dev, dtype=dtype))
        self.register_buffer("dan_pam_soc_mask", torch.from_numpy(dan_pam_soc).to(device=dev, dtype=dtype))
        self.register_buffer("dan_pam_nonsoc_mask", torch.from_numpy(dan_pam_nonsoc).to(device=dev, dtype=dtype))
        self.register_buffer("dan_ppl1_soc_mask", torch.from_numpy(dan_ppl1_soc).to(device=dev, dtype=dtype))
        self.register_buffer("dan_pam_ext_mask", torch.from_numpy(dan_pam_ext).to(device=dev, dtype=dtype))
        self.register_buffer("dan_ppl1_ext_mask", torch.from_numpy(dan_ppl1_ext).to(device=dev, dtype=dtype))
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
        self.q_etrace = q_ms(params["tau_etrace_ms"])
        self.q_v_fast = q_ms(params["tau_v_fast_ms"])
        self.q_v_block = q_ms(params["tau_v_block_ms"])
        self.q_v_block_off = q_ms(params["tau_v_block_off_ms"])
        self.q_v_slow = q_ms(params["tau_v_slow_ms"])
        self.q_lhon_rate = q_ms(params["tau_lhon_rate_ms"])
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
        self.register_buffer("dan_rpe_brake", torch.ones(self.n_dan, dtype=dtype, device=dev))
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
        self.register_buffer("pam_fast_hz", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("pam_nonsoc_fast_hz", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("v_app_fast", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("v_app_block", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("v_app_slow", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("v_avd_fast", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("v_avd_block", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("v_avd_slow", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("soc_hub_rate_hz", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("fbn_block_rate_hz", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("fbn_omiss_rate_hz", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("lhon_app_rate_hz", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("lhon_avd_rate_hz", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("mbon_app_rate_hz", torch.zeros(1, dtype=dtype, device=dev))
        self.register_buffer("mbon_avd_rate_hz", torch.zeros(1, dtype=dtype, device=dev))

        self.register_buffer("edge_d1des", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_occ", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_efwd", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_etrace", torch.zeros(self.n_edges, dtype=dtype, device=dev))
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

        # Precomputed static edge constants (A8 speedup — zero per-step recomputation!)
        self._edge_has_dan_bool: torch.Tensor = self.edge_has_dan_zone > 0.5
        self._edge_not_ab: torch.Tensor = 1.0 - self.edge_is_ab
        self._edge_stm_mask: torch.Tensor = torch.clamp(1.0 - 0.75 * self.edge_is_ltm, min=0.25)
        self._edge_arm_capable: torch.Tensor = torch.clamp(self.edge_is_ab + self.edge_is_apbp, max=1.0)
        self._edge_amn_gain: torch.Tensor = 0.35 + 0.65 * self.edge_is_ab + 1.15 * self.edge_is_apbp
        self._edge_inv_tau_cons: torch.Tensor = 1.0 / self.edge_tau_cons.clamp_min(1e-6)

        # Preallocated scratch workspace & 0-D GPU scalar slots for zero-alloc eager + Win32-safe CUDAGraph replay
        self._da_base_m_prev: torch.Tensor = torch.zeros(self.n_mbon, dtype=dtype, device=dev)
        self._da_base_k_prev: torch.Tensor = torch.zeros((self.n_kc, 5), dtype=dtype, device=dev)
        self._dpm_5ht_eff: torch.Tensor = torch.zeros(2, dtype=dtype, device=dev)
        self._mb_ws: dict[str, torch.Tensor] = {
            "inv_d2_mbon": torch.empty(self.n_mbon, dtype=dtype, device=dev),
            "inv_mvp2_mbon": torch.empty(self.n_mbon, dtype=dtype, device=dev),
            "m12_hill_lr": torch.empty(2, dtype=dtype, device=dev),
            "orb2a_hill_kc": torch.empty(self.n_kc, dtype=dtype, device=dev),
            "c_cam": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "r_cam": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "r_eff": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "c_da_raw": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "da_base_raw": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "bouton": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "g_s_ph": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "pka": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "g_d2": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "d2_us_silent": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "orb_free": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "arm_free": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "plast_gate": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "g_dpm": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "replay_e": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "apbp_gate": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "g_cons": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "w_n": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "t1": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "t2": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "t3": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "t4": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "t5": torch.empty(self.n_edges, dtype=dtype, device=dev),
            "b1": torch.empty(self.n_edges, dtype=torch.bool, device=dev),
        }
        self._cg_scalars_cpu: torch.Tensor = torch.zeros(20, dtype=dtype, device="cpu")
        self._cg_scalars: torch.Tensor = torch.zeros(20, dtype=dtype, device=dev)
        self._enable_cuda_graph: bool = (dev.type == "cuda") and (self.n_edges > 0)
        self._cuda_graph: torch.cuda.CUDAGraph | None = None
        self._cuda_graph_failed: bool = False
        self._cuda_graph_warmup: int = 0
        self._cuda_graph_ptrs: tuple[int, ...] = ()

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
        bath_5ht = float(getattr(self._engine, "pharm_5ht_bath", 0.0)) if self._engine is not None else 0.0
        return float(self.dpm_5ht.mean().item()) + max(0.0, bath_5ht)

    @property
    def orb2_ltm_mean(self) -> float:
        return float(self.edge_orb2.mean().item()) if self.n_edges > 0 else 0.0

    @property
    def radish_arm_mean(self) -> float:
        return float(self.edge_arm.mean().item()) if self.n_edges > 0 else 0.0

    @property
    def kc_active_fraction(self) -> float:
        return float((self.kc_act_trace > 0.1).float().mean().item()) if self.n_kc > 0 else 0.0

    @property
    def visual_kc_active_fraction(self) -> float:
        """Active fraction across visual/multimodal accessory-calyx KCs (`KCg-d`, `KCab-p`, `KCg-s1..4`)."""
        if self._kc_vis_idx.numel() == 0:
            return 0.0
        return float((self.kc_act_trace.index_select(0, self._kc_vis_idx) > 0.1).float().mean().item())

    @torch.no_grad()
    def compartment_mean_weights(self) -> dict[str, float]:
        """Return mean `KC -> MBON` weight `edge_w` for each anatomical MB compartment."""
        if self.n_edges == 0:
            return {name: float(self.w_init) for name in MB_COMPARTMENT_NAMES}
        w_cpu = self.edge_w.detach().cpu()
        comp_cpu = self.edge_comp.detach().cpu()
        out: dict[str, float] = {}
        for cid, name in enumerate(MB_COMPARTMENT_NAMES):
            m = comp_cpu == cid
            out[name] = float(w_cpu[m].mean().item()) if bool(m.any()) else float(self.w_init)
        return out

    @torch.no_grad()
    def compute_olfactory_valence(self, hunger_drive: float = 0.0) -> tuple[float, float, float]:
        """Compute `(V_LH, V_MB, V_net)` innate Lateral Horn vs learned Mushroom Body olfactory valence.

        Implements Dolan et al. (2018) / Das Chakraborty & Sachse (2021) convergence:
          `g_hunger = 0.70 + 0.65 * hunger_drive`, `r_0 = 6.0 Hz`, `w_LH = 0.45`, `w_MB = 0.85`.
        """
        p = self.params
        g_h = 0.70 + 0.65 * max(0.0, min(1.5, float(hunger_drive)))
        r_0 = float(p["lh_valence_r0_hz"])
        w_lh = float(p["lh_valence_w_lh"])
        w_mb = float(p["lh_valence_w_mb"])
        dr_lh_app = max(0.0, float(self.lhon_app_rate_hz.item()))
        dr_lh_avd = max(0.0, float(self.lhon_avd_rate_hz.item()))
        dr_mb_app = max(0.0, float(self.mbon_app_rate_hz.item()))
        dr_mb_avd = max(0.0, float(self.mbon_avd_rate_hz.item()))
        # Symmetric active-channel convergence scaling (~10 odor-responsive LHONs, ~6 core valence MBON compartments)
        # prevents dilution by unrelated-odor silent LHON/MBON channels while keeping exact 1:1 app/avd parity!
        n_lh_min = min(int(self.lhon_app_global_i.numel()), int(self.lhon_avd_global_i.numel()))
        n_mb_min = min(int(self.mbon_app_loc.numel()), int(self.mbon_avd_loc.numel()))
        lh_gain = max(1.0, float(n_lh_min) / 10.0) if n_lh_min > 0 else 1.0
        mb_gain = max(1.0, float(n_mb_min) / 6.0) if n_mb_min > 0 else 1.0
        dr_lh_app *= lh_gain
        dr_lh_avd *= lh_gain
        dr_mb_app *= mb_gain
        dr_mb_avd *= mb_gain
        v_lh = (g_h * dr_lh_app - dr_lh_avd) / (g_h * dr_lh_app + dr_lh_avd + r_0)
        v_mb = (dr_mb_app - dr_mb_avd) / (dr_mb_app + dr_mb_avd + r_0)
        v_net = max(-1.0, min(1.0, w_lh * v_lh + w_mb * v_mb))
        return float(v_lh), float(v_mb), float(v_net)

    @torch.no_grad()
    def apply_shy_sleep_downscaling(
        self,
        delta_power: float = 0.0,
        dt_s: float | None = None,
        *,
        strength: float | None = None,
        dt_ms: float | None = None,
    ) -> None:
        """Stage-2 DEEP_PES Synaptic Homeostasis Hypothesis (Bushey *Science* 2011; De Vivo *Science* 2017).

        Applies multiplicative BRP downscaling to wake-potentiated (`edge_w > w_init`) non-`Orb2`-locked
        synapses (preserving relative weight rank and sparing consolidated `Orb2` LTM traces), while
        preserving labile waking depression recovery (`edge_w < w_init`).
        """
        eff_strength = float(delta_power if strength is None else strength)
        if dt_ms is not None:
            eff_dt_s = float(dt_ms) * 1e-3
        elif dt_s is not None:
            eff_dt_s = float(dt_s)
        else:
            eff_dt_s = self.dt_s
        if self._frozen or self.n_edges == 0 or eff_strength <= 1e-5 or eff_dt_s <= 0.0:
            return
        rate = 1.0 - math.exp(-float(self.params["k_shy_sleep_s"]) * eff_strength * eff_dt_s)
        prot = torch.clamp(self.edge_orb2 / 0.15, 0.0, 1.0)
        unprot = 1.0 - prot
        is_pot = self.edge_w > self.w_init
        w_pot = self.w_init + (self.edge_w - self.w_init) * (1.0 - rate * unprot)
        w_rec = self.edge_w + (self.w_init - self.edge_w) * (rate * unprot)
        self.edge_w.copy_(torch.where(is_pot, w_pot, w_rec).clamp_(0.0, self.w_max))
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
            self.dan_rpe_brake.fill_(1.0)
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
            self.pam_fast_hz.zero_()
            self.pam_nonsoc_fast_hz.zero_()
            self.v_app_fast.zero_()
            self.v_app_block.zero_()
            self.v_app_slow.zero_()
            self.v_avd_fast.zero_()
            self.v_avd_block.zero_()
            self.v_avd_slow.zero_()
            self.soc_hub_rate_hz.zero_()
            self.fbn_block_rate_hz.zero_()
            self.fbn_omiss_rate_hz.zero_()
            self.lhon_app_rate_hz.zero_()
            self.lhon_avd_rate_hz.zero_()
            self.mbon_app_rate_hz.zero_()
            self.mbon_avd_rate_hz.zero_()

            self.edge_d1des.zero_()
            self.edge_occ.zero_()
            self.edge_efwd.zero_()
            self.edge_etrace.zero_()
            self.edge_camp.zero_()
            self.edge_gq.zero_()
            self.edge_ip3.zero_()
            self.edge_rac1.zero_()
            self.edge_lab.zero_()
            self._mp1_osc_gate_t.zero_()
            self.mp1_osc_gate = 0.0
            self._step_counter = 0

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
        ecdysone_20e: float = 0.12,
        hunger_drive: float | None = None,
        dnpf_level: float | None = None,
        energy_reserve: float | None = None,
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

        # A7 Virtual Pharmacology fast-path check (zero overhead when drug-free!)
        pharm_on = False
        if eng is not None:
            is_ph_fn = getattr(eng, "_is_pharm_active", None)
            pharm_on = bool(is_ph_fn()) if callable(is_ph_fn) else bool(getattr(eng, "_pharm_active", False))
        p_cav12 = float(getattr(eng, "pharm_cav12_avail", 1.0)) if pharm_on else 1.0
        p_ca_rel = float(getattr(eng, "pharm_ca_rel_avail", 1.0)) if pharm_on else 1.0
        p_da_synth = float(getattr(eng, "pharm_da_synth_scale", 1.0)) if pharm_on else 1.0
        p_nachr = float(getattr(eng, "pharm_nachr_avail", 1.0)) if pharm_on else 1.0
        p_rdl = float(getattr(eng, "pharm_rdl_avail", 1.0)) if pharm_on else 1.0
        p_5ht_bath = max(0.0, float(getattr(eng, "pharm_5ht_bath", 0.0))) if pharm_on else 0.0

        # 3. Genuinely Zone-Specific 5-Zone Subcellular KC Axonal Ca2+ & CaM `(n_kc, 5)`
        apl_per_kc = self.apl_zone_g[:, 1:].index_select(0, self.kc_side_lr)  # (n_kc, 5)
        d1_loc = (self.c_da_kc * self.c_da_kc) / (self.c_da_kc * self.c_da_kc + float(p["ec50_d1_uM"]) ** 2)
        d2_loc = self.c_da_kc / (self.c_da_kc + float(p["ec50_d2_uM"]))
        zone_mod = self.zone_cable_att * (1.0 + 0.22 * d1_loc) / (1.0 + 0.85 * apl_per_kc + 0.18 * d2_loc)
        if kc_spikes is None and eng is not None and hasattr(eng, "v_siz_mV") and hasattr(eng, "v_th"):
            # Near-threshold SIZ depolarization (within 1.5 mV of spike threshold) on KCab axons drives
            # localized HVA Ca2+ bouton entry (Gruntman & Turner 2013); strictly 0.0 at rest and on subthreshold noise!
            kc_vs = eng.v_siz_mV.index_select(0, self.kc_global_i)
            kc_vth = eng.v_th.squeeze(1).index_select(0, self.kc_global_i)
            sub_ca = 0.12 * self.kc_is_ab_f * torch.clamp((kc_vs - (kc_vth - 1.5)) * (1.0 / 1.5), 0.0, 1.0)
            kc_ca_drive = (kc_sp + sub_ca) * self.kc_ca_supp_factor
        else:
            kc_ca_drive = kc_sp * self.kc_ca_supp_factor
        ca_in = kc_ca_drive.unsqueeze(1) * zone_mod
        if p_cav12 < 1.0:
            ca_in.mul_(p_cav12)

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
            if p_nachr < 1.0:
                ach_ax_d.mul_(p_nachr)
            ax_sq = ach_ax_d * ach_ax_d
            local_evoked = float(p["kc_dan_axo_local"]) * (ax_sq / (ax_sq + 0.09))
            fac_axo = 1.0 + float(p["kc_dan_axo_fac"]) * ach_ax_d.clamp(0.0, 1.5)
        else:
            local_evoked = torch.zeros_like(dan_sp)
            fac_axo = torch.ones_like(dan_sp)

        autorec_brake = 1.0 / (1.0 + 0.35 * self.gk_dan_dop2r)
        da_rel_scale = p_da_synth * p_ca_rel
        release_d = (
            (float(p["gamma_da_uM"]) * da_rel_scale)
            * u_next
            * self.dan_x
            * autorec_brake
            * self.dan_rpe_brake
            * (dan_sp * fac_axo + local_evoked)
        )
        x_next = (1.0 - self.q_da_rec * (1.0 - self.dan_x) - u_next * self.dan_x * s_rel).clamp(0.0, 1.0)
        self.dan_u.copy_(u_next)
        self.dan_x.copy_(x_next)

        # 5. Closed-Loop TD Second-Order Conditioning (Yamada 2023), Felsenberg Parallel Extinction Without Erasure,
        #    LH Innate-vs-Learned Rate Tracking, Intralobar MBON11 (`MVP2`) Shunting & Shock-Offset Relief Rebound!
        if self.n_dan > 0:
            ppl1_cnt = self.dan_ppl1_mask.sum().clamp_min(1.0)
            ppl1_inst_hz = (dan_sp * self.dan_ppl1_mask).sum() / (ppl1_cnt * dt)
            self.ppl1_fast_hz.mul_(self.q_ppl1_fast).add_(ppl1_inst_hz, alpha=1.0 - self.q_ppl1_fast)
            self.ppl1_slow_hz.mul_(self.q_ppl1_slow).add_(ppl1_inst_hz, alpha=1.0 - self.q_ppl1_slow)
            pam_cnt = self.dan_pam_mask.sum().clamp_min(1.0)
            pam_inst_hz = (dan_sp * self.dan_pam_mask).sum() / (pam_cnt * dt)
            self.pam_fast_hz.mul_(self.q_ppl1_fast).add_(pam_inst_hz, alpha=1.0 - self.q_ppl1_fast)
            pam_nonsoc_cnt = self.dan_pam_nonsoc_mask.sum().clamp_min(1.0)
            pam_nonsoc_inst_hz = (dan_sp * self.dan_pam_nonsoc_mask).sum() / (pam_nonsoc_cnt * dt)
            self.pam_nonsoc_fast_hz.mul_(self.q_mbon_rpe).add_(pam_nonsoc_inst_hz, alpha=1.0 - self.q_mbon_rpe)
            if eng is not None:
                # Vogt et al. (eLife 2015): Shock termination (PPL1 sAHP pause below slow trace) triggers PAM-g5/b'2a relief rebound!
                # Zero-sync GPU clamp (eliminates `.item()` CUDA pipeline stall!)
                relief_drop = torch.clamp((self.ppl1_slow_hz - self.ppl1_fast_hz - 10.0) / 22.0, 0.0, 1.0)
                relief_gate = torch.clamp_min(relief_drop - 1e-3, 0.0)
                eng.add_external_conductance(
                    self.dan_global_i,
                    g_exc_nS=float(p["relief_pam_gain_ns"]) * relief_gate * self.dan_pam_relief_mask,
                )

        if mbon12_gate_override is not None:
            self.mbon12_recon_lr.fill_(max(0.0, float(mbon12_gate_override)))
        elif eng is None:
            self.mbon12_recon_lr.fill_(0.65)

        if eng is not None:
            inv_dt = 1.0 / dt
            if self.soc_hub_global_i.numel() > 0:
                hub_inst = eng.last_spikes.index_select(0, self.soc_hub_global_i).mean() * inv_dt
                self.soc_hub_rate_hz.mul_(self.q_mbon_rpe).add_(hub_inst, alpha=1.0 - self.q_mbon_rpe)
            if self.fbn_block_global_i.numel() > 0:
                fbn_blk_inst = eng.last_spikes.index_select(0, self.fbn_block_global_i).mean() * inv_dt
                self.fbn_block_rate_hz.mul_(self.q_mbon_rpe).add_(fbn_blk_inst, alpha=1.0 - self.q_mbon_rpe)
            if self.fbn_omiss_ppl1_global_i.numel() > 0:
                fbn_om_inst = eng.last_spikes.index_select(0, self.fbn_omiss_ppl1_global_i).mean() * inv_dt
                self.fbn_omiss_rate_hz.mul_(self.q_mbon_rpe).add_(fbn_om_inst, alpha=1.0 - self.q_mbon_rpe)
            if self.lhon_app_global_i.numel() > 0:
                lh_app_inst = eng.last_spikes.index_select(0, self.lhon_app_global_i).mean() * inv_dt
                self.lhon_app_rate_hz.mul_(self.q_lhon_rate).add_(lh_app_inst, alpha=1.0 - self.q_lhon_rate)
            if self.lhon_avd_global_i.numel() > 0:
                lh_avd_inst = eng.last_spikes.index_select(0, self.lhon_avd_global_i).mean() * inv_dt
                self.lhon_avd_rate_hz.mul_(self.q_lhon_rate).add_(lh_avd_inst, alpha=1.0 - self.q_lhon_rate)

        if eng is not None and self.n_mbon > 0 and self.n_dan > 0:
            mbon_sp = eng.last_spikes.index_select(0, self.mbon_global_i)
            self.mbon_rate_hz.mul_(self.q_mbon_rpe).add_(mbon_sp * (1.0 / dt), alpha=1.0 - self.q_mbon_rpe)
            self.mbon_base_hz.mul_(0.9998).add_(self.mbon_rate_hz, alpha=0.0002)

            # Intralobar MBON11 (MVP2) feedforward GABAergic shunting onto avoidance MBONs (Perisse 2016; Sayin 2019; Siju 2020)
            # Uses precomputed static L/R masks (ZERO `.any().item()` syncs!)
            mvp2_state_active = (hunger_drive is not None) or (dnpf_level is not None)
            if self.mbon11_loc.numel() > 0:
                r11_l = (
                    self.mbon_rate_hz.index_select(0, self.mbon11_l_loc).mean()
                    if self._has_mbon11_l
                    else self.mbon_rate_hz.index_select(0, self.mbon11_loc).mean()
                )
                r11_r = (
                    self.mbon_rate_hz.index_select(0, self.mbon11_r_loc).mean()
                    if self._has_mbon11_r
                    else r11_l
                )
                self.mvp2_rate_lr_hz[0] = r11_l
                self.mvp2_rate_lr_hz[1] = r11_r
                r_mvp2_per_mbon = self.mvp2_rate_lr_hz.index_select(0, self.mbon_side_lr_t)
                if mvp2_state_active:
                    mvp2_frac = r_mvp2_per_mbon / (r_mvp2_per_mbon + 18.0)
                    self.mvp2_shunt_mbon.copy_(float(p["mvp2_shunt_gamma"]) * self.mvp2_target_mask * mvp2_frac)
                    g_shunt_mvp2 = float(p["mvp2_conflict_g_inh_ns"]) * self.mvp2_target_mask * mvp2_frac
                else:
                    mvp2_frac = r_mvp2_per_mbon / (r_mvp2_per_mbon + 22.0)
                    self.mvp2_shunt_mbon.copy_(float(p["mvp2_shunt_gamma"]) * self._mvp2_legacy_mask * mvp2_frac)
                    g_shunt_mvp2 = 3.5 * self._mvp2_legacy_mask * mvp2_frac
                eng.add_external_conductance(
                    self.mbon_global_i,
                    g_inh_nS=(0.70 * p_rdl) * g_shunt_mvp2,
                    g_k_nS=0.30 * g_shunt_mvp2,
                )

                # Reversible Satiety MP1 (PPL101) -> MBON11 postsynaptic Dop2R Gi/GIRK inhibition (Krashes 2009; Perisse 2016)
                da_b11 = self.da_base_mbon.index_select(0, self.mbon11_loc)
                if mvp2_state_active:
                    da_f11 = self.c_da_mbon.index_select(0, self.mbon11_loc)
                    da_eff11 = torch.maximum(da_b11, float(p["mvp2_dop2r_fast_mix"]) * da_f11)
                else:
                    da_eff11 = da_b11
                gk_d2_mvp2 = float(p["mvp2_dop2r_gk_max_ns"]) * (da_eff11 / (da_eff11 + 0.06))
                eng.add_external_conductance(self.mbon11_global_i, g_k_nS=gk_d2_mvp2)

            # Hunger / dNPF satiety gating of PPL101 (MP1) and odor-gated MBON11 (MVP2) excitability (Perisse 2016; Sayin 2019; Siju 2020)
            if mvp2_state_active:
                h_val = (
                    max(0.0, min(1.0, float(hunger_drive)))
                    if hunger_drive is not None
                    else max(0.0, min(1.0, float(dnpf_level)))
                )
                npf_val = (
                    max(0.0, min(1.0, float(dnpf_level)))
                    if dnpf_level is not None
                    else h_val
                )
                sat_val = max(0.0, min(1.0, 1.0 - 0.65 * h_val - 0.35 * npf_val))
                eng.add_external_conductance(
                    self.dan_global_i,
                    g_exc_nS=(float(p["mvp2_satiety_mp1_exc_ns"]) * sat_val) * self.dan_mp1_mask,
                    g_inh_nS=(float(p["mvp2_dnpf_mp1_inh_ns"]) * npf_val) * self.dan_mp1_mask,
                )
                if self.mbon11_global_i.numel() > 0:
                    kc_act_mean_t = self.kc_act_trace.mean() if self.n_kc > 0 else mbon_sp.new_zeros(())
                    odor_gate_t = torch.clamp((kc_act_mean_t - 0.004) * (1.0 / 0.015), 0.0, 1.0)
                    g_exc_mvp2_t = (float(p["mvp2_hunger_exc_ns"]) * npf_val) * odor_gate_t
                    eng.add_external_conductance(self.mbon11_global_i, g_exc_nS=g_exc_mvp2_t)

            if self.mbon12_loc.numel() > 0 and mbon12_gate_override is None:
                r12_l = (
                    self.mbon_rate_hz.index_select(0, self.mbon12_l_loc).mean()
                    if self._has_mbon12_l
                    else self.mbon_rate_hz.index_select(0, self.mbon12_loc).mean()
                )
                r12_r = (
                    self.mbon_rate_hz.index_select(0, self.mbon12_r_loc).mean()
                    if self._has_mbon12_r
                    else r12_l
                )
                self.mbon12_recon_lr[0] = torch.clamp(r12_l / 18.0, 0.02, 1.5)
                self.mbon12_recon_lr[1] = torch.clamp(r12_r / 18.0, 0.02, 1.5)

            r_app = self.mbon_rate_hz.index_select(0, self.mbon_app_loc).mean() if self.mbon_app_loc.numel() else mbon_sp.new_zeros(())
            r_avd = self.mbon_rate_hz.index_select(0, self.mbon_avd_loc).mean() if self.mbon_avd_loc.numel() else mbon_sp.new_zeros(())
            self.mbon_app_rate_hz.copy_(r_app.reshape(1))
            self.mbon_avd_rate_hz.copy_(r_avd.reshape(1))
            m12_mean = self.mbon12_recon_lr.mean()

            # Temporal-Difference Learned-Value Decomposition (Yamada 2023 SOC; Eschbach 2020 RPE Blocking; Felsenberg 2017/2018 Extinction)
            # 1.1 Hz deadband rejects single-spike rest jitter and naive balanced odors; /6.5 scales sparse-KC MBON imbalance cleanly!
            v_app_inst = torch.clamp((r_app - r_avd - 1.1) / 6.5, 0.0, 1.5)
            v_avd_inst = torch.clamp((r_avd - r_app - 1.1) / 6.5, 0.0, 1.5)
            self.v_app_fast.mul_(self.q_v_fast).add_(v_app_inst, alpha=1.0 - self.q_v_fast)
            vab_up = self.v_app_block * self.q_v_block + v_app_inst * (1.0 - self.q_v_block)
            vab_dn = self.v_app_block * self.q_v_block_off + v_app_inst * (1.0 - self.q_v_block_off)
            self.v_app_block.copy_(torch.where(v_app_inst > self.v_app_block, vab_up, vab_dn))
            self.v_app_slow.mul_(self.q_v_slow).add_(v_app_inst, alpha=1.0 - self.q_v_slow)
            self.v_avd_fast.mul_(self.q_v_fast).add_(v_avd_inst, alpha=1.0 - self.q_v_fast)
            vvb_up = self.v_avd_block * self.q_v_block + v_avd_inst * (1.0 - self.q_v_block)
            vvb_dn = self.v_avd_block * self.q_v_block_off + v_avd_inst * (1.0 - self.q_v_block_off)
            self.v_avd_block.copy_(torch.where(v_avd_inst > self.v_avd_block, vvb_up, vvb_dn))
            self.v_avd_slow.mul_(self.q_v_slow).add_(v_avd_inst, alpha=1.0 - self.q_v_slow)

            # Separate external primary reward US (non-SOC PAM dendritic cholinergic US drive + spike rate)
            # from SOC bursts (PAM01/02/06/08 only), so strong FBN blocking (PAM -> 0 Hz) never misclassifies
            # a blocked primary US delivery as reward omission!
            pam_omiss_present = torch.clamp((self.pam_fast_hz - 4.0) / 5.0, 0.0, 1.0)
            pam_ext_rate = torch.clamp((self.pam_nonsoc_fast_hz - 8.5) / 8.0, 0.0, 1.0)
            if hasattr(eng, "g_ach_fast"):
                pam_ge_dend = eng.g_ach_fast.squeeze(1).index_select(0, self.dan_global_i)
                pam_us_dend = (pam_ge_dend * self.dan_pam_nonsoc_mask).sum() / self.dan_pam_nonsoc_mask.sum().clamp_min(1.0)
                pam_ext_us = torch.maximum(pam_ext_rate, torch.clamp((pam_us_dend - 0.65) / 0.85, 0.0, 1.0))
            else:
                pam_ext_us = pam_ext_rate
            pam_omiss_block = torch.maximum(pam_omiss_present, pam_ext_us)
            ppl1_us_present = torch.clamp((self.ppl1_fast_hz - 12.0) / 12.0, 0.0, 1.0)

            # 1. Phasic TD value-onset teaching burst -> SAME-valence student DANs (Second-Order Conditioning!)
            #    Modulated by live SMP108/CRE011/SMP177/AVLP749m hub rate; strictly spares PAM11 (a1) & PPL106 (a3)!
            #    Closed-loop MBON -> FBN -> DAN Rescorla-Wagner RPE Blocking & Omitted-Reward Negative RPE:
            soc_app = torch.clamp((self.v_app_fast - self.v_app_slow - 0.04) * 3.2, 0.0, 0.28)
            soc_avd = torch.clamp((self.v_avd_fast - self.v_avd_slow - 0.04) * 3.2, 0.0, 1.4)
            onset_app = torch.clamp(((self.v_app_fast - self.v_app_block) / (self.v_app_fast + 0.02) - 0.16) * 6.0, 0.0, 1.0)
            onset_avd = torch.clamp(((self.v_avd_fast - self.v_avd_block) / (self.v_avd_fast + 0.02) - 0.16) * 6.0, 0.0, 1.0)

            p_app = torch.clamp((self.v_app_block - 0.06) / 0.38, 0.0, 1.5)
            p_avd = torch.clamp((self.v_avd_block - 0.06) / 0.38, 0.0, 1.5)
            fbn_blk_gain = 1.0 + 0.35 * torch.clamp(self.fbn_block_rate_hz / 25.0, 0.0, 1.2)
            fbn_omiss_gain = 1.0 + 0.35 * torch.clamp(self.fbn_omiss_rate_hz / 25.0, 0.0, 1.2)

            b_app = p_app * torch.maximum(pam_ext_us, 1.0 - onset_app) * fbn_blk_gain
            b_avd = p_avd * torch.maximum(ppl1_us_present, 1.0 - onset_avd) * fbn_blk_gain

            # Appetitive SOC burst is suppressed during primary US or active FBN blocking so SOC never anti-blocks compound CS1+CS2+US!
            hub_gain = 1.0 + 0.35 * torch.clamp(self.soc_hub_rate_hz / 25.0, 0.0, 1.2)
            soc_app_gate = (1.0 - pam_ext_us) * torch.clamp(1.0 - 1.5 * b_app, 0.0, 1.0)
            g_soc_exc = float(p["soc_fbn_gain_ns"]) * hub_gain * (
                (soc_app * soc_app_gate) * self.dan_pam_soc_mask + soc_avd * self.dan_ppl1_soc_mask
            )

            v_omiss_app = torch.maximum(self.v_app_slow, 0.85 * self.v_app_block)
            omiss_app_delay = torch.clamp((self.v_app_slow - 0.03) / 0.04, 0.0, 1.0)
            omiss_app = (
                2.10
                * torch.clamp(v_omiss_app - 0.065, 0.0, 1.5)
                * (1.0 - onset_app)
                * omiss_app_delay
                * (1.0 - pam_omiss_block)
                * fbn_omiss_gain
            )
            omiss_avd = (
                torch.clamp(self.v_avd_slow - 0.06, 0.0, 1.5)
                * torch.clamp(1.0 - 1.4 * soc_avd, 0.0, 1.0)
                * (1.0 - ppl1_us_present)
            )

            if self.fbn_block_global_i.numel() > 0:
                eng.add_external_conductance(self.fbn_block_global_i, g_exc_nS=2.2 * (p_app + p_avd))
            if self.fbn_omiss_ppl1_global_i.numel() > 0:
                eng.add_external_conductance(self.fbn_omiss_ppl1_global_i, g_exc_nS=2.2 * omiss_app)

            g_ext_exc = float(p["rpe_extinction_gain_ns"]) * (
                omiss_app * self.dan_ppl1_ext_mask
                + omiss_avd * self.dan_pam_ext_mask
                + 0.35 * torch.clamp(m12_mean - 0.30, min=0.0) * (
                    omiss_app * self.dan_ppl1_recon_mask + 0.5 * omiss_avd * self.dan_pam_relief_mask
                )
            )
            # Kamin blocking & reward-omission pause: inhibit SAME-valence DANs (active during predicted US, sparing phasic SOC onset!)
            g_blk_vec = b_app * self.dan_pam_mask + b_avd * self.dan_ppl1_mask
            g_rpe_inh = float(p["rpe_fbn_gain_ns"]) * (
                omiss_app * self.dan_pam_mask + omiss_avd * self.dan_ppl1_mask
            ) + float(p["rpe_block_g_inh_ns"]) * g_blk_vec
            g_rpe_k = float(p["rpe_block_g_k_ns"]) * g_blk_vec

            # Causal 1-step presynaptic GABA_B axonal brake onto predicted-US DAN release (spares phasic SOC onset since b_app == 0 there!)
            rpe_brake_drv = b_app * self.dan_pam_mask + b_avd * ppl1_us_present * self.dan_ppl1_mask
            self.dan_rpe_brake.copy_(1.0 / (1.0 + float(p["rpe_block_presyn_k"]) * rpe_brake_drv))

            # Locomotor AN behavioral-state broadcast onto MB DAN excitability (Zolin et al. Nature 2021; 0.0 at rest)
            an_bg = getattr(eng, "an_broadcast_gains", None)
            if an_bg is not None and an_bg.numel() >= 3:
                g_an_dan = 0.22 * an_bg[2]
                g_dan_exc_tot = g_soc_exc + g_ext_exc + g_an_dan
            else:
                g_dan_exc_tot = g_soc_exc + g_ext_exc
            eng.add_external_conductance(self.dan_global_i, g_exc_nS=g_dan_exc_tot, g_inh_nS=g_rpe_inh, g_k_nS=g_rpe_k)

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

        self._da_base_m_prev.copy_(self.da_base_mbon)
        self._da_base_k_prev.copy_(self.da_base_kc)
        self.da_base_mbon.mul_(self.q_da_base).add_(self.c_da_mbon, alpha=1.0 - self.q_da_base)
        self.da_base_kc.mul_(self.q_da_base).add_(self.c_da_kc, alpha=1.0 - self.q_da_base)

        k_d2r = float(p["k_dop2r_ec50_uM"])
        self.dop2r_tonic_mbon.copy_(self._da_base_m_prev / (self._da_base_m_prev + k_d2r))

        k_surp = float(p["k_surp_uM"])
        da_surp = (self.c_da_mbon - self._da_base_m_prev).abs()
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
        # Adult 20E ecdysone boosts DopEcR cAMP (+25%) & EcR -> CREB -> Orb2A consolidation (1.00 -> 1.85x; Ishimoto 2009/2013)
        e20_f = float(ecdysone_20e)
        if abs(e20_f - 0.12) <= 1e-9:
            dope_camp = 1.0
            ecdysone_ltm_gain = 1.0
            e20_deg_factor = 1.0
        else:
            e20_exc = max(0.0, min(1.0, (e20_f - 0.12) / 0.88))
            dope_camp = 1.0 + 0.25 * e20_exc
            ecdysone_ltm_gain = max(0.65, min(1.85, 1.0 + 0.85 * (e20_f - 0.12) / 0.88))
            e20_deg_factor = 1.0 - 0.15 * e20_exc

        atp_gate_f = max(0.0, min(1.0, float(atp_ltm_gate)))
        if energy_reserve is None:
            g_metab = atp_gate_f
        else:
            e_half = float(p["starve_ltm_e_half"])
            e_slope = max(1e-6, float(p["starve_ltm_e_slope"]))
            z_e = max(-40.0, min(40.0, (float(energy_reserve) - e_half) / e_slope))
            g_metab = atp_gate_f / (1.0 + math.exp(-z_e))

        r_pdf = max(0.0, min(1.2, float(pdf_occ)))
        creb_gain_eff = float(p["creb_gain_s"]) * (0.55 + 0.75 * r_pdf) * ecdysone_ltm_gain * (0.15 + 0.85 * g_metab)
        self.kc_creb.mul_(self.q_creb).add_(perk_wave, alpha=creb_gain_eff * dt)
        creb_exc = torch.clamp(self.kc_creb - float(p["creb_spaced_thresh"]), min=0.0)
        creb_4 = (creb_exc * creb_exc) ** 2
        spaced_raw = creb_4 / (creb_4 + 0.12 ** 4)
        spaced_orb2a = spaced_raw * g_metab
        basal_seed = float(p["basal_orb2a_seed"])
        orb2a_target = (basal_seed + (1.0 - basal_seed) * spaced_orb2a) * ecdysone_ltm_gain
        self.kc_orb2a_seed.copy_(torch.maximum(self.kc_orb2a_seed * self.q_creb, orb2a_target))

        # Post-spaced-training 0.15 Hz MP1 (PPL101) oscillation inhibits ARM & gates LTM (Plaçais et al. 2012, 2013, 2017)
        mean_spaced_t = (spaced_raw * self.kc_is_ab_f).max() if self.n_kc > 0 else cam_max_kc.new_zeros(())
        sim_t_s = float(self._step_counter) * dt
        osc_wave = 0.5 * (1.0 + math.sin(2.0 * math.pi * float(p["mp1_osc_freq_hz"]) * sim_t_s))
        self._mp1_osc_gate_t.copy_(mean_spaced_t * float((0.45 + 0.55 * osc_wave) * g_metab))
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

        # Live Graded DPM (5-HT + amnesiac) + additive exogenous 5-HT bath floor (preserving endogenous dpm_5ht!)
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
        self._dpm_5ht_eff.copy_(self.dpm_5ht)
        if p_5ht_bath > 0.0:
            self._dpm_5ht_eff.add_(p_5ht_bath)

        self._step_counter += 1
        k_upd = max(1, int(self.edge_update_interval_ms))
        if (k_upd <= 1) or ((self._step_counter % k_upd) == 0):
            dt_e = dt * float(k_upd)
            q_d1_e = self.q_d1_des ** k_upd if k_upd > 1 else self.q_d1_des
            q_occ_on_e = self.q_occ_on ** k_upd if k_upd > 1 else self.q_occ_on
            q_occ_off_e = self.q_occ_off ** k_upd if k_upd > 1 else self.q_occ_off
            q_efwd_e = self.q_efwd ** k_upd if k_upd > 1 else self.q_efwd
            log_q_etrace_e = -(self.dt_ms * float(k_upd)) / float(p["tau_etrace_ms"])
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
            k_rut_eff = float(p["k_rut"]) * circ_mb * dope_camp
            k_orb2_deg_eff = self.k_orb2_deg * max(0.65, min(1.35, 1.30 - 0.50 * r_pdf)) * e20_deg_factor
            replay_boost = (3.2 * max(0.0, float(replay_ripple_wave))) if int(sleep_stage) == 3 else 0.0
            if energy_reserve is None and dnpf_level is None:
                g_ap = 1.0
                g_m = 1.0
            else:
                s_slp = 1.0 if int(sleep_stage) >= 1 else 0.0
                rip_f = max(0.0, float(replay_ripple_wave))
                if energy_reserve is not None:
                    f_fed = max(0.0, min(1.0, (float(energy_reserve) - 0.35) / 0.25))
                else:
                    f_fed = 1.0 - max(0.0, min(1.0, float(dnpf_level)))
                npf_c = max(0.0, min(1.0, float(dnpf_level))) if dnpf_level is not None else (1.0 - f_fed)
                g_ap = f_fed * (0.10 + 1.90 * s_slp * (1.0 + 0.8 * rip_f)) + 0.15 * (1.0 - f_fed)
                g_m = 0.10 + 2.20 * npf_c * (1.0 - 0.70 * f_fed) + 0.45 * s_slp * (1.0 - npf_c)

            sc = self._cg_scalars_cpu
            sc[0] = atp_gate_f
            sc[1] = replay_boost
            sc[2] = k_rut_eff
            sc[3] = k_orb2_deg_eff
            sc[4] = dt_e
            sc[5] = q_d1_e
            sc[6] = q_occ_on_e
            sc[7] = q_occ_off_e
            sc[8] = q_efwd_e
            sc[9] = log_q_etrace_e
            sc[10] = q_camp_e
            sc[11] = q_gq_up_e
            sc[12] = q_gq_dn_e
            sc[13] = q_ip3_up_e
            sc[14] = q_ip3_dn_e
            sc[15] = q_rac1_e
            sc[16] = q_lab_e
            sc[17] = g_metab
            sc[18] = g_ap
            sc[19] = g_m
            self._cg_scalars.copy_(sc)

            self._run_edge_cascade()
            if eng is not None:
                eng.apply_kc_mbon_multipliers(self.mult_buf)
        return self.mult_buf

    def _cascade_tensor_ptrs(self) -> tuple[int, ...]:
        return (
            self.kc_zone_cam.data_ptr(),
            self.c_da_mbon.data_ptr(),
            self.c_da_kc.data_ptr(),
            self._da_base_m_prev.data_ptr(),
            self._da_base_k_prev.data_ptr(),
            self.dop2r_tonic_mbon.data_ptr(),
            self.kc_gio_camp_factor.data_ptr(),
            self.cgmp_mbon.data_ptr(),
            self.recall_gate_mbon.data_ptr(),
            self._dpm_5ht_eff.data_ptr(),
            self.dpm_amn.data_ptr(),
            self.kc_orb2a_seed.data_ptr(),
            self._mp1_osc_gate_t.data_ptr(),
            self.mbon12_recon_lr.data_ptr(),
            self.mvp2_shunt_mbon.data_ptr(),
            self.edge_d1des.data_ptr(),
            self.edge_occ.data_ptr(),
            self.edge_efwd.data_ptr(),
            self.edge_etrace.data_ptr(),
            self.edge_camp.data_ptr(),
            self.edge_gq.data_ptr(),
            self.edge_ip3.data_ptr(),
            self.edge_rac1.data_ptr(),
            self.edge_lab.data_ptr(),
            self.edge_arm.data_ptr(),
            self.edge_w.data_ptr(),
            self.edge_w_slow.data_ptr(),
            self.edge_orb2.data_ptr(),
            self.mult_buf.data_ptr(),
            self._cg_scalars.data_ptr(),
        )

    @torch.no_grad()
    def _run_edge_cascade_eager(self) -> None:
        p = self.params
        _fused_mb_5zone_edge_cascade(
            self.kc_zone_cam,
            self.c_da_mbon,
            self.c_da_kc,
            self._da_base_m_prev,
            self._da_base_k_prev,
            self.dop2r_tonic_mbon,
            self.kc_gio_camp_factor,
            self.cgmp_mbon,
            self.recall_gate_mbon,
            self._dpm_5ht_eff,
            self.dpm_amn,
            self.kc_orb2a_seed,
            self._mp1_osc_gate_t,
            self.mbon12_recon_lr,
            self.mvp2_shunt_mbon,
            self.edge_kc_zone_flat,
            self.edge_mbon,
            self.edge_kc,
            self.edge_side,
            self._edge_has_dan_bool,
            self.edge_is_ab,
            self.edge_is_apbp_ap,
            self.edge_is_apbp_m,
            self.edge_is_ltm,
            self.edge_k_nuc,
            self._edge_inv_tau_cons,
            self.edge_beta,
            self._edge_stm_mask,
            self._edge_arm_capable,
            self._edge_amn_gain,
            self.edge_d1des,
            self.edge_occ,
            self.edge_efwd,
            self.edge_etrace,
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
            self._mb_ws,
            self._cg_scalars,
            float(p["alpha_dan_kc_loc"]),
            float(p["k_dop2r_gi"]),
            float(p["ec50_d1_uM"]) ** 2,
            float(p["ec50_d2_uM"]),
            float(p["d1_des_frac"]),
            float(p["kappa_occ"]),
            1.0 / float(p["k_dunce"]),
            float(p["k_amn_camp"]),
            float(p["theta_pka"]),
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
            float(p["k_radish_arm"]),
            1.0 / float(p["tau_arm_decay_s"]),
            float(p["k_homeo"]),
            float(p["k_floor"]),
            float(p["k_anc_0"]),
            float(p["k_anc_ltm"]),
            float(p["dpm_cons_leak"]),
            float(p["k_5ht"]),
            (float(p["k_orb2_dev_frac"]) * self.w_max) ** 4,
            self.k_orb2_self,
            float(p["orb2_cons_eps"]),
        )

    @torch.no_grad()
    def _run_edge_cascade(self) -> None:
        if (not self._enable_cuda_graph) or self._cuda_graph_failed or self.edge_w.device.type != "cuda":
            self._run_edge_cascade_eager()
            return
        if torch.cuda.is_current_stream_capturing():
            self._run_edge_cascade_eager()
            return
        if self._cuda_graph_warmup < 2:
            self._cuda_graph_warmup += 1
            self._run_edge_cascade_eager()
            return
        ptrs = self._cascade_tensor_ptrs()
        if self._cuda_graph is None or self._cuda_graph_ptrs != ptrs:
            try:
                torch.cuda.synchronize(self.edge_w.device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._run_edge_cascade_eager()
                self._cuda_graph = g
                self._cuda_graph_ptrs = ptrs
                g.replay()
                return
            except RuntimeError:
                self._cuda_graph = None
                self._cuda_graph_ptrs = ()
                self._cuda_graph_failed = True
                self._run_edge_cascade_eager()
                return
        try:
            self._cuda_graph.replay()
        except RuntimeError:
            self._cuda_graph = None
            self._cuda_graph_ptrs = ()
            self._cuda_graph_failed = True
            self._run_edge_cascade_eager()

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Serialize ONLY mutable dynamic MB buffers (dropping 41 static topology buffers, saving >3.37 MB!)."""
        return {
            "buffers": {k: getattr(self, k).detach().cpu().clone() for k in self._DYNAMIC_BUFFER_NAMES},
            "frozen": bool(self._frozen),
            "step_counter": int(self._step_counter),
            "edge_update_interval_ms": int(self.edge_update_interval_ms),
            "n_edges": int(self.n_edges),
            "n_kc": int(self.n_kc),
            "n_mbon": int(self.n_mbon),
            "n_dan": int(self.n_dan),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any], strict: bool = False) -> None:
        """Restore dynamic MB buffers in-place (preserving tensor pointers & v1.2 backward compatibility)."""
        bufs = state["buffers"] if "buffers" in state else state
        # Zero-init v1.3+/v1.5 zero-default buffers and ones-init ones-default buffers
        # so legacy v1.2-v1.4 checkpoints load cleanly with exact defaults
        for k in self._V13_ZERO_COMPAT_BUFFERS:
            if k not in bufs:
                getattr(self, k).zero_()
        for k in self._V15_ONES_COMPAT_BUFFERS:
            if k not in bufs:
                getattr(self, k).fill_(1.0)
        missing: list[str] = []
        for k in self._DYNAMIC_BUFFER_NAMES:
            if k in bufs:
                dst: torch.Tensor = getattr(self, k)
                src = bufs[k].detach().to(device=dst.device, dtype=dst.dtype)
                if src.shape != dst.shape:
                    raise ValueError(f"MushroomBody5Zone buffer '{k}' shape mismatch: {tuple(src.shape)} vs {tuple(dst.shape)}")
                dst.copy_(src)
            else:
                missing.append(k)
        if strict and missing:
            raise RuntimeError(f"Missing dynamic MushroomBody5Zone buffers in strict mode: {missing}")
        if "frozen" in state:
            self._frozen = bool(state["frozen"])
        if "step_counter" in state:
            self._step_counter = int(state["step_counter"])
        if "edge_update_interval_ms" in state:
            self.edge_update_interval_ms = max(1, int(state["edge_update_interval_ms"]))
        self.mp1_osc_gate = float(self._mp1_osc_gate_t.item())
        if "mult_buf" not in bufs:
            self._refresh_multipliers_()
        if self._engine is not None:
            self._engine.apply_kc_mbon_multipliers(self.mult_buf)
