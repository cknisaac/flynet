"""Round 3 Avenue 4 + A7 + A8 Tests: Higher-Order MB Learning, LH Convergence, Multi-Cue CX Fusion & CUDA Safety.

Covers:
  1. Second-Order Conditioning (`CS2 -> CS1`, zero primary US, PAM11 a1 spared, CS3 unpaired control).
  2. Parallel Extinction Without Erasure (opposing Zone-4 trace, original Zone 0/1/2 preserved, spontaneous recovery).
  3. Trace Conditioning (`0..15 s` gap monotonic decay, backward relief preserved) & Multimodal `KCg-d/KCab-p` ABA renewal.
  4. Lateral Horn innate valence (`apple_cider_vinegar`, `geosmin`, `CO2`) & Mushroom Body learned override.
  5. Multi-Cue Central Complex compass fusion (`ER5` excluded, darkness persistence & `2-5 deg/s` OU drift,
     `ER4m` polarized-sky dominance & `ER2` inhibition, `ER1` wind anchor + `PFNa->hDeltaC->FC2` upwind vector,
     optomotor recalibration & Fisher 2022 stationary `0.0` drift).
  6. Dynamic-only pickle-free `.npz` `0.0`-drift checkpointing (+ v1.2 back-compat), A7 virtual pharmacology hooks
     (`3-IY`, `Cd2+`, `mecamylamine`, `picrotoxin`, `5-HT`, `octopamine`), and Win32-safe CUDA `CUDAGraph` parity.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import (
    MB_COMPARTMENT_NAMES,
    MushroomBody5Zone,
    _fused_mb_5zone_edge_cascade,
)
from flynet.core.pan_cns_plasticity import PanCNSPlasticity
from flynet.inputs.world_and_rl import WorldAndNaturalRLPort


def _ang_diff_deg(a_rad: float, b_rad: float) -> float:
    return math.degrees(math.atan2(math.sin(a_rad - b_rad), math.cos(a_rad - b_rad)))


def _find_pns(eng: MaleCNSEngine, prefixes: tuple[str, ...]) -> torch.Tensor:
    idx = [
        i
        for i, ct in enumerate(eng.cell_types)
        if any(ct.startswith(p) for p in prefixes) and "PN" in ct
    ]
    return torch.tensor(idx, dtype=torch.long, device=eng.device)


def test_r3_mb_second_order_conditioning_cs2_to_cs1() -> None:
    """Yamada et al. (eLife 2023): `CS2 -> CS1` acquires appetitive LTD with zero primary US while sparing `PAM11` a1."""
    eng = MaleCNSEngine("lite_6k", device="cpu", seed=7, enable_ou_noise=False)
    mb = MushroomBody5Zone(eng)
    mb.edge_update_interval_ms = 5

    # Three disjoint physiological ~8% sparse KC ensembles across all MB lobes
    rng = np.random.default_rng(42)
    perm = rng.permutation(mb.n_kc)
    cs1_loc = torch.from_numpy(np.sort(perm[0:70])).long()
    cs2_loc = torch.from_numpy(np.sort(perm[70:140])).long()
    cs3_loc = torch.from_numpy(np.sort(perm[140:210])).long()
    cs1 = mb.kc_global_i[cs1_loc]
    cs2 = mb.kc_global_i[cs2_loc]
    cs3 = mb.kc_global_i[cs3_loc]

    is_cs1_e = torch.isin(mb.edge_kc, cs1_loc)
    is_cs2_e = torch.isin(mb.edge_kc, cs2_loc)
    is_cs3_e = torch.isin(mb.edge_kc, cs3_loc)
    e_z = mb.edge_zone
    e_c = mb.edge_comp
    e_m = mb.edge_mbon
    z4_mbon = torch.unique(e_m[e_z == 4])
    a1_mbon = torch.unique(e_m[e_c == 10])
    pam_g = mb.dan_global_i[mb.dan_pam_mask > 0.5]
    mbon_app_g = mb.mbon_global_i[mb.mbon_app_loc]
    mbon_avd_g = mb.mbon_global_i[mb.mbon_avd_loc]
    g_kc = 0.17
    bg_app, bg_avd = 0.13, 0.155

    # Phase 1 (FOC): Pair CS1 + PAM reward (2 x 1.0 s)
    for _tr in range(2):
        for t in range(1000):
            eng.add_external_conductance(cs1, g_exc_nS=g_kc)
            if t >= 200:
                eng.add_external_conductance(pam_g, g_exc_nS=4.5)
            eng.step_1ms()
            mb.step_1ms(eng)

    w1_z4_foc = float(mb.edge_w[is_cs1_e & (e_z == 4)].mean().item())
    assert w1_z4_foc < mb.w_init - 0.15, f"FOC must depress CS1->Z4 by >0.15, got w={w1_z4_foc:.4f}"

    # Verify FOC produces positive learned appetitive readout (r_app > r_avd)
    eng.reset_state()
    mb.reset_state(reset_weights=False, reset_traces=True)
    r_app_l, r_avd_l = [], []
    for t in range(450):
        eng.add_external_conductance(mbon_app_g, g_exc_nS=bg_app)
        eng.add_external_conductance(mbon_avd_g, g_exc_nS=bg_avd)
        eng.add_external_conductance(cs1, g_exc_nS=g_kc)
        eng.step_1ms()
        mb.step_1ms(eng)
        if t >= 150:
            r_app_l.append(mb.mbon_app_rate_hz.item())
            r_avd_l.append(mb.mbon_avd_rate_hz.item())
    assert float(np.mean(r_app_l)) > float(np.mean(r_avd_l)), (
        f"Post-FOC CS1 must yield r_app > r_avd, got {np.mean(r_app_l):.2f} vs {np.mean(r_avd_l):.2f}"
    )

    # Phase 2 (SOC, ZERO primary US): CS2 (0..0.8 s) -> CS1 (0.6..1.5 s) x 3 trials
    peak_da_z4 = 0.0
    peak_da_a1 = 0.0
    for _tr in range(3):
        eng.reset_state()
        mb.reset_state(reset_weights=False, reset_traces=True)
        for t in range(1500):
            eng.add_external_conductance(mbon_app_g, g_exc_nS=bg_app)
            eng.add_external_conductance(mbon_avd_g, g_exc_nS=bg_avd)
            if t < 800:
                eng.add_external_conductance(cs2, g_exc_nS=g_kc)
            if t >= 600:
                eng.add_external_conductance(cs1, g_exc_nS=g_kc)
            eng.step_1ms()
            mb.step_1ms(eng)
            if t >= 600:
                peak_da_z4 = max(peak_da_z4, float(mb.c_da_mbon[z4_mbon].max().item()))
                if a1_mbon.numel() > 0:
                    peak_da_a1 = max(peak_da_a1, float(mb.c_da_mbon[a1_mbon].max().item()))

    # Unpaired CS3 control (presented alone in an isolated window)
    eng.reset_state()
    mb.reset_state(reset_weights=False, reset_traces=True)
    for _t in range(1000):
        eng.add_external_conductance(mbon_app_g, g_exc_nS=bg_app)
        eng.add_external_conductance(mbon_avd_g, g_exc_nS=bg_avd)
        eng.add_external_conductance(cs3, g_exc_nS=g_kc)
        eng.step_1ms()
        mb.step_1ms(eng)

    w2_z4 = float(mb.edge_w[is_cs2_e & (e_z == 4)].mean().item())
    w3_z4 = float(mb.edge_w[is_cs3_e & (e_z == 4)].mean().item())

    assert peak_da_z4 > 0.25, f"CS1 onset must evoke student PAM burst >0.25 uM, got {peak_da_z4:.4f}"
    assert peak_da_a1 < 0.10, f"PAM11 (alpha1 teacher) must stay <0.10 uM during SOC, got {peak_da_a1:.4f}"
    assert w2_z4 < mb.w_init - 0.08, f"CS2 must acquire appetitive SOC LTD (< w_init - 0.08), got {w2_z4:.4f}"
    assert abs(w3_z4 - mb.w_init) < 0.015, f"Unpaired CS3 must stay near w_init, got {w3_z4:.4f}"


def test_r3_mb_parallel_extinction_without_erasure_and_spontaneous_recovery() -> None:
    """Felsenberg et al. (2017/2018): Parallel opposing extinction without erasing original trace + spontaneous recovery."""
    eng = MaleCNSEngine("lite_6k", device="cpu", seed=7, enable_ou_noise=False)
    mb = MushroomBody5Zone(eng)
    mb.edge_update_interval_ms = 5

    rng = np.random.default_rng(42)
    perm = rng.permutation(mb.n_kc)
    cs1_loc = torch.from_numpy(np.sort(perm[0:70])).long()
    cs1 = mb.kc_global_i[cs1_loc]
    is_cs1_e = torch.isin(mb.edge_kc, cs1_loc)
    e_z = mb.edge_zone
    ppl1_g = mb.dan_global_i[mb.dan_ppl1_mask > 0.5]
    mbon_app_g = mb.mbon_global_i[mb.mbon_app_loc]
    mbon_avd_g = mb.mbon_global_i[mb.mbon_avd_loc]
    g_kc = 0.18
    bg_app, bg_avd = 0.14, 0.145

    # Phase 1: Aversive FOC (CS1 + PPL1, 2 x 1.1 s)
    for _tr in range(2):
        for t in range(1100):
            eng.add_external_conductance(cs1, g_exc_nS=g_kc)
            if t >= 200:
                eng.add_external_conductance(ppl1_g, g_exc_nS=5.5)
            eng.step_1ms()
            mb.step_1ms(eng)

    comp_w = mb.compartment_mean_weights()
    assert set(comp_w.keys()) == set(MB_COMPARTMENT_NAMES)

    w_z012_pre = float(mb.edge_w[is_cs1_e & (e_z <= 2)].mean().item())
    w_z4_pre = float(mb.edge_w[is_cs1_e & (e_z == 4)].mean().item())
    assert w_z012_pre < 0.72, f"Aversive FOC must depress Zone 0/1/2 < 0.72, got {w_z012_pre:.4f}"
    assert w_z4_pre > 0.96, f"Aversive FOC must preserve Zone 4 > 0.96, got {w_z4_pre:.4f}"

    def _measure_v_mb() -> float:
        eng.reset_state()
        mb.reset_state(reset_weights=False, reset_traces=True)
        vals = []
        for t in range(450):
            eng.add_external_conductance(mbon_app_g, g_exc_nS=bg_app)
            eng.add_external_conductance(mbon_avd_g, g_exc_nS=bg_avd)
            eng.add_external_conductance(cs1, g_exc_nS=g_kc)
            eng.step_1ms()
            mb.step_1ms(eng)
            if t >= 150:
                vals.append(mb.compute_olfactory_valence()[1])
        return float(np.mean(vals))

    v_mb_pre = _measure_v_mb()
    assert v_mb_pre < -0.05, f"Pre-extinction aversive V_MB must be clearly negative, got {v_mb_pre:+.4f}"

    # Phase 2: Sustained unreinforced CS1 (4 x 2.8 s, US = 0) -> parallel opposing Zone-4 extinction!
    for _tr in range(4):
        eng.reset_state()
        mb.reset_state(reset_weights=False, reset_traces=True)
        for _t in range(2800):
            eng.add_external_conductance(mbon_app_g, g_exc_nS=bg_app)
            eng.add_external_conductance(mbon_avd_g, g_exc_nS=bg_avd + 0.02)
            eng.add_external_conductance(cs1, g_exc_nS=g_kc)
            eng.step_1ms()
            mb.step_1ms(eng)

    w_z012_post = float(mb.edge_w[is_cs1_e & (e_z <= 2)].mean().item())
    w_z4_post = float(mb.edge_w[is_cs1_e & (e_z == 4)].mean().item())
    v_mb_post = _measure_v_mb()

    assert w_z4_post < 0.84, f"Sustained omission must carve parallel Zone-4 extinction (<0.84), got {w_z4_post:.4f}"
    assert w_z012_post < 0.76 and abs(w_z012_post - w_z012_pre) < 0.06, (
        f"Original Zone 0/1/2 aversive trace must be preserved without erasure ({w_z012_pre:.4f} -> {w_z012_post:.4f})"
    )
    assert abs(v_mb_post) < 0.45 * abs(v_mb_pre), (
        f"Parallel extinction must neutralize V_MB ({v_mb_pre:+.4f} -> {v_mb_post:+.4f})"
    )

    # Phase 3: Post-extinction tonic Dop1R2 -> Rac1 rest -> Zone 4 decays >2x faster than consolidated Zone 1/2!
    mb_rest = MushroomBody5Zone(eng, dt_ms=20.0)
    mb_rest._engine = None
    mb_rest.load_state_dict(mb.state_dict())
    mb_rest.reset_state(reset_weights=False, reset_traces=True)
    z12_mask = is_cs1_e & ((e_z == 1) | (e_z == 2))
    z4_mask = is_cs1_e & (e_z == 4)
    mb_rest.edge_w_slow[z12_mask] = mb_rest.edge_w[z12_mask]
    mb_rest.edge_arm[z12_mask] = 0.55 * mb_rest._edge_arm_capable[z12_mask]

    w_z4_t0 = float(mb_rest.edge_w[z4_mask].mean().item())
    w_z12_t0 = float(mb_rest.edge_w[z12_mask].mean().item())
    kc_z = torch.zeros(mb_rest.n_kc, dtype=torch.float32)
    dan_z = torch.zeros(mb_rest.n_dan, dtype=torch.float32)
    for _s in range(400):
        mb_rest.step_1ms(None, kc_spikes=kc_z, dan_spikes=dan_z, da_mbon_override=0.14)

    dw_z4_rec = float(mb_rest.edge_w[z4_mask].mean().item()) - w_z4_t0
    dw_z12_rec = float(mb_rest.edge_w[z12_mask].mean().item()) - w_z12_t0
    assert dw_z4_rec > 0.01 and dw_z4_rec > 2.0 * max(0.0, dw_z12_rec), (
        f"Labile Zone-4 extinction trace must recover >2x faster than consolidated Zone 1/2 "
        f"(dw_Z4={dw_z4_rec:+.5f}, dw_Z12={dw_z12_rec:+.5f})"
    )


def test_r3_mb_trace_conditioning_1_to_5s_and_multimodal_context_gating() -> None:
    """Galili (2011) / Shuai (2011) 1-5 s trace conditioning + backward relief + multimodal KCg-d/KCab-p ABA renewal."""
    eng = MaleCNSEngine("lite_6k", device="cpu", seed=17, enable_ou_noise=False)

    # --- Part A: Trace-conditioning gap sweep (0, 1, 3, 5, 15 s) + backward relief + CS-alone ---
    mb = MushroomBody5Zone(eng, dt_ms=5.0)
    mb._engine = None

    ppl_mbon_w = torch.mv(mb.w_dan_mbon, mb.dan_ppl1_mask)
    tgt_mbons = ppl_mbon_w > 0.15
    tgt_edges = tgt_mbons[mb.edge_mbon]
    cs_kcs = torch.unique(mb.edge_kc[tgt_edges])[:50]
    probe_mask = tgt_edges & torch.isin(mb.edge_kc, cs_kcs)
    assert bool(probe_mask.any())

    kc_cs_pulse = torch.zeros(mb.n_kc, dtype=torch.float32)
    kc_cs_pulse[cs_kcs] = 1.0
    kc_zero = torch.zeros(mb.n_kc, dtype=torch.float32)
    dan_zero = torch.zeros(mb.n_dan, dtype=torch.float32)
    dan_us_pulse = mb.dan_ppl1_mask.clone()

    def _pacemaker_dan(step_i: int, us_on: bool) -> torch.Tensor:
        if us_on and (step_i % 4 == 0):
            return dan_us_pulse
        if step_i % 29 == 0:
            return torch.ones(mb.n_dan, dtype=torch.float32)
        return dan_zero

    # Equilibrate 7 Hz tonic baseline
    for s_i in range(400):
        mb.step_1ms(None, kc_spikes=kc_zero, dan_spikes=_pacemaker_dan(s_i, False))
    mb.da_base_mbon.copy_(mb.c_da_mbon)
    mb.da_base_kc.copy_(mb.c_da_kc)
    base_snap = mb.state_dict()

    # CS-alone control
    for s_i in range(400):
        mb.step_1ms(None, kc_spikes=kc_cs_pulse if (s_i % 8 == 0) else kc_zero, dan_spikes=_pacemaker_dan(s_i, False))
    w_cs_alone = float(mb.edge_w[probe_mask].mean().item())
    assert abs(w_cs_alone - mb.w_init) < 0.015, f"CS-alone drifted: {w_cs_alone:.4f}"

    # Trace gap sweep: CS 0..2.0 s, gap G, US 1.0 s (dt = 5 ms -> 200 steps/s)
    dws: dict[float, float] = {}
    for gap_s in (0.0, 1.0, 3.0, 5.0, 15.0):
        mb.load_state_dict(base_snap)
        gap_steps = int(round(gap_s * 200))
        us_start = 400 + gap_steps
        us_end = us_start + 200
        total_steps = us_end + 40
        for s_i in range(total_steps):
            cs_on = 0 <= s_i < 400
            us_on = us_start <= s_i < us_end
            sp_k = kc_cs_pulse if (cs_on and (s_i % 8 == 0)) else kc_zero
            mb.step_1ms(None, kc_spikes=sp_k, dan_spikes=_pacemaker_dan(s_i, us_on))
        dws[gap_s] = float(mb.edge_w[probe_mask].mean().item()) - mb.w_init

    assert dws[0.0] < dws[1.0] < dws[3.0] < dws[5.0] < dws[15.0], f"Trace decay not monotonic: {dws}"
    assert dws[1.0] < -0.10, f"1 s trace LTD must be < -0.10, got {dws[1.0]:.4f}"
    assert dws[3.0] < -0.045, f"3 s trace LTD must be < -0.045, got {dws[3.0]:.4f}"
    assert dws[5.0] < -0.020, f"5 s trace LTD must be < -0.020, got {dws[5.0]:.4f}"
    assert abs(dws[15.0]) < 0.010, f"15 s trace gap must decay to ~0 (<0.010), got {dws[15.0]:.4f}"

    # Backward relief US -> 1.5 s gap -> CS still potentiates!
    mb.load_state_dict(base_snap)
    for s_i in range(1000):
        us_on = 0 <= s_i < 200
        cs_on = 500 <= s_i < 900
        sp_k = kc_cs_pulse if (cs_on and (s_i % 8 == 0)) else kc_zero
        mb.step_1ms(None, kc_spikes=sp_k, dan_spikes=_pacemaker_dan(s_i, us_on))
    w_back = float(mb.edge_w[probe_mask].mean().item())
    assert w_back > mb.w_init + 0.04, f"Backward US->CS must preserve relief LTP (> w_init + 0.04), got {w_back:.4f}"

    # --- Part B: Multimodal Visual (KCg-d / KCab-p) + Olfactory ABA Context Renewal ---
    mb_aba = MushroomBody5Zone(eng)
    mb_aba.edge_update_interval_ms = 5
    vis_loc = mb_aba._kc_vis_idx
    assert vis_loc.numel() >= 20, f"lite_6k must include visual KCg-d/KCab-p neurons, got {vis_loc.numel()}"
    olf_loc = torch.tensor([i for i in range(mb_aba.n_kc) if not bool(mb_aba.kc_is_visual[i])], dtype=torch.long)

    ctx1_loc = vis_loc[: vis_loc.numel() // 2]
    ctx2_loc = vis_loc[vis_loc.numel() // 2 :]
    odor_a_loc = olf_loc[:45]
    ctx1_g = mb_aba.kc_global_i[ctx1_loc]
    ctx2_g = mb_aba.kc_global_i[ctx2_loc]
    odor_a_g = mb_aba.kc_global_i[odor_a_loc]
    ppl1_g = mb_aba.dan_global_i[mb_aba.dan_ppl1_mask > 0.5]
    pam_ext_g = mb_aba.dan_global_i[mb_aba.dan_pam_ext_mask > 0.5]
    mbon_app_g = mb_aba.mbon_global_i[mb_aba.mbon_app_loc]
    mbon_avd_g = mb_aba.mbon_global_i[mb_aba.mbon_avd_loc]

    # Acquisition in Visual Context 1: Odor A + Context 1 + PPL1
    eng.reset_state()
    mb_aba.reset_state(reset_weights=True, reset_traces=True)
    peak_vis_frac = 0.0
    for _tr in range(2):
        for t in range(850):
            eng.add_external_conductance(odor_a_g, g_exc_nS=0.18)
            eng.add_external_conductance(ctx1_g, g_exc_nS=0.22)
            if t >= 150:
                eng.add_external_conductance(ppl1_g, g_exc_nS=5.5)
            eng.step_1ms()
            mb_aba.step_1ms(eng)
            peak_vis_frac = max(peak_vis_frac, mb_aba.visual_kc_active_fraction)
    assert peak_vis_frac > 0.25, f"Visual KC active fraction must activate in Context 1, got {peak_vis_frac:.3f}"

    # Extinction in Visual Context 2: Odor A + Context 2 + Zone-4 opposing PAM
    for _tr in range(2):
        for t in range(850):
            eng.add_external_conductance(odor_a_g, g_exc_nS=0.18)
            eng.add_external_conductance(ctx2_g, g_exc_nS=0.22)
            if t >= 150:
                eng.add_external_conductance(pam_ext_g, g_exc_nS=3.5)
            eng.step_1ms()
            mb_aba.step_1ms(eng)

    def _recall_in_ctx(ctx_g: torch.Tensor) -> float:
        eng.reset_state()
        mb_aba.reset_state(reset_weights=False, reset_traces=True)
        vms = []
        for t in range(420):
            eng.add_external_conductance(odor_a_g, g_exc_nS=0.18)
            eng.add_external_conductance(ctx_g, g_exc_nS=0.22)
            eng.add_external_conductance(mbon_app_g, g_exc_nS=0.12)
            eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.15)
            eng.step_1ms()
            mb_aba.step_1ms(eng)
            if t >= 140:
                vms.append(mb_aba.compute_olfactory_valence()[1])
        return float(np.mean(vms))

    v_ctx1 = _recall_in_ctx(ctx1_g)
    v_ctx2 = _recall_in_ctx(ctx2_g)
    w_ctx1_z4 = float(mb_aba.edge_w[torch.isin(mb_aba.edge_kc, ctx1_loc) & (mb_aba.edge_zone == 4)].mean().item())
    w_ctx2_z4 = float(mb_aba.edge_w[torch.isin(mb_aba.edge_kc, ctx2_loc) & (mb_aba.edge_zone == 4)].mean().item())
    assert w_ctx1_z4 > w_ctx2_z4 + 0.08, (
        f"Context 2 extinction must spare Context 1 visual KCs ({w_ctx1_z4:.4f} vs {w_ctx2_z4:.4f})"
    )
    assert v_ctx1 < v_ctx2 - 0.05, (
        f"ABA renewal must yield stronger aversive recall in Context 1 than Context 2 ({v_ctx1:+.4f} vs {v_ctx2:+.4f})"
    )


def test_r3_lh_innate_valence_and_mb_learned_override() -> None:
    """Dolan (2018) / Das Chakraborty (2021): Innate LH attraction/aversion & bidirectional MB learned override."""
    eng = MaleCNSEngine("lite_6k", device="cpu", seed=11, enable_ou_noise=False)
    mb = MushroomBody5Zone(eng)
    mb.edge_update_interval_ms = 5

    assert mb.lhon_app_global_i.numel() >= 40
    assert mb.lhon_avd_global_i.numel() >= 40
    assert mb.lh_mb_conv_global_i.numel() >= 20

    pn_acv = _find_pns(eng, ("DM1_", "DM2_", "DM4_", "VA2_", "VM2_", "DP1m_"))
    pn_geo = _find_pns(eng, ("DA2_",))
    pn_co2 = _find_pns(eng, ("V_",))
    mbon_app_g = mb.mbon_global_i[mb.mbon_app_loc]
    mbon_avd_g = mb.mbon_global_i[mb.mbon_avd_loc]
    pam_g = mb.dan_global_i[mb.dan_pam_mask > 0.5]
    ppl1_g = mb.dan_global_i[mb.dan_ppl1_mask > 0.5]

    def _naive_lh_probe(odor_dict: dict[str, float], pns: torch.Tensor) -> tuple[float, float, float, float, float]:
        wp = WorldAndNaturalRLPort()
        eng.reset_state()
        mb.reset_state(reset_weights=True, reset_traces=True)
        ra, rv, vl, vm, vn = [], [], [], [], []
        for t in range(220):
            wp.step_1ms(eng, odor=odor_dict)
            eng.add_external_conductance(pns, g_exc_nS=4.5)
            eng.step_1ms()
            mb.step_1ms(eng)
            if t >= 15:
                ra.append(mb.lhon_app_rate_hz.item())
                rv.append(mb.lhon_avd_rate_hz.item())
                a, b, c = mb.compute_olfactory_valence(hunger_drive=0.8)
                vl.append(a)
                vm.append(b)
                vn.append(c)
        return float(np.mean(ra)), float(np.mean(rv)), float(np.mean(vl)), float(np.mean(vm)), float(np.mean(vn))

    # 1. Naive innate food attraction (apple_cider_vinegar)
    ra_acv, rv_acv, vl_acv, _, vn_acv = _naive_lh_probe({"apple_cider_vinegar": 0.9}, pn_acv)
    assert ra_acv > 1.3 * rv_acv, f"ACV must activate LHON_approach > 1.3x avoid ({ra_acv:.2f} vs {rv_acv:.2f})"
    assert vl_acv > 0.15 and vn_acv > 0.08, f"Naive ACV must be innately attractive (V_LH={vl_acv:+.3f}, V_net={vn_acv:+.3f})"

    # 2. Naive innate avoidance (geosmin & CO2)
    ra_geo, rv_geo, vl_geo, _, vn_geo = _naive_lh_probe({"geosmin": 0.9}, pn_geo)
    assert rv_geo > 1.3 * ra_geo, f"Geosmin must activate LHON_avoid > 1.3x approach ({rv_geo:.2f} vs {ra_geo:.2f})"
    assert vl_geo < -0.15 and vn_geo < -0.08, f"Naive geosmin must be innately aversive (V_LH={vl_geo:+.3f}, V_net={vn_geo:+.3f})"

    ra_co2, rv_co2, vl_co2, _, vn_co2 = _naive_lh_probe({"CO2": 0.9}, pn_co2)
    assert rv_co2 > 1.3 * ra_co2, f"CO2 must activate LHON_avoid > 1.3x approach ({rv_co2:.2f} vs {ra_co2:.2f})"
    assert vl_co2 < -0.15 and vn_co2 < -0.08, f"Naive CO2 must be innately aversive (V_LH={vl_co2:+.3f}, V_net={vn_co2:+.3f})"

    # 3. Learned Override A: geosmin + PAM reward overrides innate geosmin avoidance!
    rng = np.random.default_rng(101)
    perm = rng.permutation(mb.n_kc)
    geo_kc = mb.kc_global_i[perm[:85]]
    acv_kc = mb.kc_global_i[perm[85:170]]

    wp_geo = WorldAndNaturalRLPort()
    eng.reset_state()
    mb.reset_state(reset_weights=True, reset_traces=True)
    for _tr in range(2):
        for t in range(900):
            wp_geo.step_1ms(eng, odor={"geosmin": 0.9})
            eng.add_external_conductance(pn_geo, g_exc_nS=4.5)
            eng.add_external_conductance(geo_kc, g_exc_nS=0.22)
            if t >= 150:
                eng.add_external_conductance(pam_g, g_exc_nS=5.5)
            eng.step_1ms()
            mb.step_1ms(eng)

    wp_geo = WorldAndNaturalRLPort()
    eng.reset_state()
    mb.reset_state(reset_weights=False, reset_traces=True)
    vl_l, vm_l, vn_l = [], [], []
    for t in range(220):
        wp_geo.step_1ms(eng, odor={"geosmin": 0.9})
        eng.add_external_conductance(pn_geo, g_exc_nS=4.5)
        eng.add_external_conductance(geo_kc, g_exc_nS=0.50)
        eng.add_external_conductance(mbon_app_g, g_exc_nS=0.05)
        eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.05)
        eng.step_1ms()
        mb.step_1ms(eng)
        if t >= 15:
            a, b, c = mb.compute_olfactory_valence(hunger_drive=0.8)
            vl_l.append(a)
            vm_l.append(b)
            vn_l.append(c)
    assert float(np.mean(vl_l)) < -0.15, f"Innate geosmin LH must remain negative, got {np.mean(vl_l):+.3f}"
    assert float(np.mean(vm_l)) > 0.45, f"Appetitive geosmin V_MB must exceed +0.45, got {np.mean(vm_l):+.3f}"
    assert float(np.mean(vn_l)) > 0.0, f"Learned reward must override innate geosmin aversion, got V_net={np.mean(vn_l):+.3f}"

    # 4. Learned Override B: apple_cider_vinegar + PPL1 punishment overrides innate food attraction!
    wp_acv = WorldAndNaturalRLPort()
    eng.reset_state()
    mb.reset_state(reset_weights=True, reset_traces=True)
    for _tr in range(3):
        for t in range(900):
            wp_acv.step_1ms(eng, odor={"apple_cider_vinegar": 0.9})
            eng.add_external_conductance(pn_acv, g_exc_nS=4.5)
            eng.add_external_conductance(acv_kc, g_exc_nS=0.22)
            if t >= 150:
                eng.add_external_conductance(ppl1_g, g_exc_nS=6.5)
            eng.step_1ms()
            mb.step_1ms(eng)

    wp_acv = WorldAndNaturalRLPort()
    eng.reset_state()
    mb.reset_state(reset_weights=False, reset_traces=True)
    vl_l, vm_l, vn_l = [], [], []
    for t in range(160):
        wp_acv.step_1ms(eng, odor={"apple_cider_vinegar": 0.9})
        eng.add_external_conductance(pn_acv, g_exc_nS=4.5)
        eng.add_external_conductance(acv_kc, g_exc_nS=0.50)
        eng.add_external_conductance(mbon_app_g, g_exc_nS=0.05)
        eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.05)
        eng.step_1ms()
        mb.step_1ms(eng)
        if t >= 15:
            a, b, c = mb.compute_olfactory_valence(hunger_drive=0.8)
            vl_l.append(a)
            vm_l.append(b)
            vn_l.append(c)
    assert float(np.mean(vl_l)) > 0.15, f"Innate ACV LH must remain positive, got {np.mean(vl_l):+.3f}"
    assert float(np.mean(vm_l)) < -0.45, f"Aversive ACV V_MB must be < -0.45, got {np.mean(vm_l):+.3f}"
    assert float(np.mean(vn_l)) < 0.0, f"Learned punishment must override innate ACV attraction, got V_net={np.mean(vn_l):+.3f}"


def test_r3_cx_multicue_fusion_darkness_drift_and_optomotor_recalibration() -> None:
    """Multi-cue ER->EPG plasticity (ER5 excluded), darkness bump persistence & OU drift, Pol/Wind fusion, optomotor remap."""
    eng = MaleCNSEngine("lite_6k", device="cpu", seed=19, enable_ou_noise=False)
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)

    # 1. Verify ER5 sleep homeostat is strictly excluded while vis/pol/wind/rec cues are classified
    pre_types = [eng.cell_types[int(g)] for g in pan.cx_pre_global.tolist()]
    assert not any(ct.startswith("ER5") for ct in pre_types), "ER5 sleep homeostat must be excluded from Circuit 1!"
    cue_ids = pan.cx_edge_cue_id.cpu().numpy()
    assert int((cue_ids == 0).sum()) > 100, "Visual ER2/ER4d/ER3* edges must be present in lite_6k"
    assert int((cue_ids == 1).sum()) > 100, "Polarized-sky ER4m edges must be present in lite_6k"
    assert int((cue_ids == 2).sum()) > 100, "Airflow ER1 edges must be present in lite_6k"
    assert int((cue_ids == 3).sum()) > 0, "Recurrent ER6 edges must be present in lite_6k"
    assert float(pan.cx_edge_k_ltd[pan.cx_edge_cue_id == 3].abs().max().item()) == 0.0

    # 2. Darkness bump persistence & realistic 1.5..6.0 deg/s OU angular diffusion (4.0 s darkness)
    eng.reset_state()
    pan.reset_state()
    for _t in range(400):
        pan.step_1ms(eng, visual_contrast=0.9, visual_landmark_rad=0.0, return_metrics=False)
        eng.step_1ms()

    strengths = []
    ou_deg_s = []
    phase_samples = []
    for t in range(4000):
        pan.step_1ms(eng, visual_contrast=0.0, sky_pol_degree=0.0, wind_fwd=0.0, wind_lat=0.0, return_metrics=False)
        eng.step_1ms()
        if t % 50 == 49:
            _, s = eng.compute_cx_compass()
            strengths.append(s)
            ou_deg_s.append(pan.cx_dark_drift_deg_s)
        if t % 500 == 499:
            ph = math.atan2(float(pan.cx_bump_phase_est[1].item()), float(pan.cx_bump_phase_est[0].item()))
            phase_samples.append(ph)

    min_str = float(min(strengths))
    rms_ou = float(np.sqrt(np.mean(np.square(ou_deg_s))))
    step_rates = [abs(_ang_diff_deg(phase_samples[i], phase_samples[i - 1])) / 0.5 for i in range(1, len(phase_samples))]
    rms_phase = float(np.sqrt(np.mean(np.square(step_rates))))
    end_hd, _ = eng.compute_cx_compass()
    assert min_str > 0.40, f"Darkness EPG bump collapsed: min_str={min_str:.3f}"
    assert abs(_ang_diff_deg(end_hd, 0.0)) < 60.0, f"Darkness EPG bump flipped antipodally: end_hd={math.degrees(end_hd):.1f} deg"
    assert 1.5 <= rms_ou <= 6.0 and 1.5 <= rms_phase <= 6.0, (
        f"Darkness OU diffusion out of [1.5, 6.0] deg/s range: rms_ou={rms_ou:.2f}, rms_phase={rms_phase:.2f}"
    )

    # 3. Polarized-sky dominance & ER4m -> ER2 inhibition under 90-deg landmark conflict
    er2_idx = torch.tensor([i for i, ct in enumerate(eng.cell_types) if ct.startswith("ER2")], dtype=torch.long)
    eng.reset_state()
    pan.reset_state()
    er2_sp_dim = 0.0
    for _t in range(400):
        pan.step_1ms(eng, visual_contrast=0.25, visual_landmark_rad=math.pi / 2.0, sky_pol_degree=0.0, return_metrics=False)
        eng.step_1ms()
        er2_sp_dim += float(eng.last_spikes[er2_idx].mean().item())
    th_vis_only, _ = eng.compute_cx_compass()

    er2_sp_pol = 0.0
    ou_pol = []
    for _t in range(600):
        pan.step_1ms(
            eng,
            visual_contrast=0.25,
            visual_landmark_rad=math.pi / 2.0,
            sky_pol_degree=0.9,
            sky_pol_angle_rad=0.0,
            return_metrics=False,
        )
        eng.step_1ms()
        er2_sp_pol += float(eng.last_spikes[er2_idx].mean().item())
        ou_pol.append(pan.cx_dark_drift_deg_s)
    th_pol, st_pol = eng.compute_cx_compass()
    w_vis, w_pol, _ = pan.cx_cue_weights_vis_pol_wind
    rms_pol_drift = float(np.sqrt(np.mean(np.square(ou_pol[-100:]))))

    assert rms_pol_drift < 1.0, f"Polarized sky must suppress unanchored drift < 1.0 deg/s, got {rms_pol_drift:.3f}"
    assert w_pol > w_vis and st_pol > 0.40
    assert (er2_sp_pol / 0.6) < (er2_sp_dim / 0.4), (
        f"ER4m must inhibit ER2 via MaleCNS GABA ({er2_sp_pol/0.6:.2f} vs {er2_sp_dim/0.4:.2f} Hz)"
    )
    assert abs(_ang_diff_deg(th_pol, 0.0)) < abs(_ang_diff_deg(th_pol, math.pi / 2.0)), (
        f"Polarized sky (0 deg) must dominate dim landmark (90 deg): th_vis={math.degrees(th_vis_only):.1f}, th_pol={math.degrees(th_pol):.1f}"
    )

    # 4. Darkness + steady wind -> ER1 anchors EPG AND PFNa -> hDeltaC -> FC2 encodes upwind heading within +-25 deg!
    eng.reset_state()
    pan.reset_state()
    for _t in range(300):
        pan.step_1ms(eng, visual_contrast=0.9, visual_landmark_rad=0.0, return_metrics=False)
        eng.step_1ms()
    target_wind_deg = math.degrees(math.atan2(0.2, 0.4))  # +26.57 deg
    ph_w0 = None
    for t in range(700):
        pan.step_1ms(
            eng,
            visual_contrast=0.0,
            sky_pol_degree=0.0,
            wind_fwd=0.4,
            wind_lat=0.2,
            wind_upwind_gate=1.0,
            return_metrics=False,
        )
        eng.step_1ms()
        if t == 199:
            ph_w0 = math.atan2(float(pan.cx_bump_phase_est[1].item()), float(pan.cx_bump_phase_est[0].item()))
    ph_w1 = math.atan2(float(pan.cx_bump_phase_est[1].item()), float(pan.cx_bump_phase_est[0].item()))
    wind_drift_deg_s = abs(_ang_diff_deg(ph_w1, ph_w0)) / 0.5
    pfna_deg = math.degrees(pan.pfna_wind_heading_rad)
    hdc_rad, hdc_str = pan.compute_hdeltac_wind_heading(eng)
    fc2_rad, fc2_str = pan.compute_fc2_goal_heading(eng)

    assert wind_drift_deg_s < 1.5, f"ER1 wind anchor must hold EPG drift < 1.5 deg/s, got {wind_drift_deg_s:.3f}"
    assert abs(_ang_diff_deg(pan.pfna_wind_heading_rad, math.radians(target_wind_deg))) < 15.0, f"PFNa heading {pfna_deg:.1f}"
    assert hdc_str > 0.35 and abs(_ang_diff_deg(hdc_rad, math.radians(target_wind_deg))) < 25.0, (
        f"hDeltaC upwind heading {math.degrees(hdc_rad):.1f} deg (str={hdc_str:.2f}) vs target {target_wind_deg:.1f}"
    )
    assert fc2_str > 0.35 and abs(_ang_diff_deg(fc2_rad, math.radians(target_wind_deg))) < 25.0, (
        f"FC2 upwind goal heading {math.degrees(fc2_rad):.1f} deg (str={fc2_str:.2f}) vs target {target_wind_deg:.1f}"
    )

    # 5. Optomotor recalibration (+90 deg rotated landmark + active PEN -> |Delta cx_mult| > 0.05; ER6 fixed; stationary 0.0)
    eng.reset_state()
    pan.reset_state()
    # Stationary gate check (Fisher 2022)
    eng.c_da_cx.zero_()
    pan.cx_r_pen.zero_()
    pan.cx_r_pre.fill_(35.0)
    pan.cx_r_post.fill_(35.0)
    mult_stat_before = pan.cx_mult.clone()
    pan._apply_circuit_updates(eng, valence_override=0.0)
    assert float((pan.cx_mult - mult_stat_before).abs().max().item()) == 0.0

    # Active PEN rotation + rotated landmark at +90 deg
    pan.reset_state()
    mult_before = pan.cx_mult.clone()
    pen_all = pan.pen_global_i
    for _t in range(900):
        eng.add_external_conductance(pen_all, g_exc_nS=3.0)
        pan.step_1ms(eng, visual_contrast=0.95, visual_landmark_rad=math.pi / 2.0, return_metrics=False)
        eng.step_1ms()
    delta_cx = (pan.cx_mult - mult_before).abs()
    max_delta_vis = float(delta_cx[pan.cx_edge_cue_id == 0].max().item())
    max_delta_er6 = float(delta_cx[pan.cx_edge_cue_id == 3].max().item())
    th_remap, _ = eng.compute_cx_compass()
    assert max_delta_vis > 0.05, f"Optomotor +90 deg rotation must remap visual ER->EPG (>0.05), got {max_delta_vis:.4f}"
    assert max_delta_er6 == 0.0, f"Recurrent ER6 weights must stay fixed (0.0), got {max_delta_er6:.6f}"
    assert abs(_ang_diff_deg(th_remap, math.pi / 2.0)) < 25.0, f"Remapped bump must lock near +90 deg, got {math.degrees(th_remap):.1f}"


def test_r3_a4_checkpoint_zero_drift_pharmacology_and_win32_cuda_safety(tmp_path: Path) -> None:
    """Dynamic-only pickle-free `.npz` 0.0-drift checkpointing, A7 MB/CX pharmacology hooks & Win32 CUDA Graph safety."""
    # --- Part A: Win32 non-negotiable TorchScript safety assertion ---
    assert not isinstance(_fused_mb_5zone_edge_cascade, torch.jit.ScriptFunction), (
        "_fused_mb_5zone_edge_cascade MUST remain @torch.no_grad() eager — NEVER @torch.jit.script on Win32!"
    )

    # --- Part B: Dynamic-only `.npz` checkpointing (0.0 exact drift + v1.2 backward-compatibility) ---
    eng = MaleCNSEngine("lite_6k", device="cpu", seed=29, enable_ou_noise=False)
    mb = MushroomBody5Zone(eng)
    mb.edge_update_interval_ms = 5
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=7)

    # Populate all v1.3 dynamic buffers (trace, SOC/v_fast/v_slow, LHON, CX cues, darkness OU drift, wind, fb_valence)
    cs_g = mb.kc_global_i[:60]
    pam_g = mb.dan_global_i[mb.dan_pam_mask > 0.5]
    for t in range(300):
        eng.add_external_conductance(cs_g, g_exc_nS=0.22)
        if t >= 150:
            eng.add_external_conductance(pam_g, g_exc_nS=3.5)
        pan.step_1ms(
            eng,
            visual_contrast=0.0 if t >= 150 else 0.8,
            visual_landmark_rad=0.4 if t < 150 else None,
            wind_fwd=0.0 if t >= 150 else 0.3,
            wind_lat=0.0 if t >= 150 else 0.15,
            valence_override=0.42,
            return_metrics=False,
        )
        eng.step_1ms()
        mb.step_1ms(eng)

    mb_sd = mb.state_dict()
    pan_sd = pan.state_dict()

    # Verify A8 dynamic-only allowlist drops static topology buffers (saving >3 MB!)
    mb_buf_keys = set(mb_sd["buffers"].keys())
    assert mb_buf_keys == set(MushroomBody5Zone._DYNAMIC_BUFFER_NAMES)
    for forbidden_static in ("w_dan_mbon", "w_dan_dan", "edge_kc", "edge_mbon", "edge_comp", "edge_zone", "edge_syn"):
        assert forbidden_static not in mb_buf_keys, f"Static topology buffer '{forbidden_static}' must NOT be serialized!"

    # Round-trip through real pickle-free `.npz` on disk
    npz_path = tmp_path / "r3_a4_ckpt.npz"
    payload: dict[str, np.ndarray] = {}
    for k, v in mb_sd["buffers"].items():
        payload[f"mb_b__{k}"] = v.numpy()
    payload["mb_meta"] = np.array([int(mb_sd["frozen"]), int(mb_sd["step_counter"]), int(mb_sd["edge_update_interval_ms"])], dtype=np.int64)
    for k, v in pan_sd.items():
        payload[f"pan_p__{k}"] = v.numpy()
    np.savez(npz_path, **payload)

    # Snapshot expected values before reset
    ref_mb = {k: getattr(mb, k).detach().clone() for k in ("edge_etrace", "v_app_fast", "v_app_slow", "v_avd_fast", "v_avd_slow", "pam_fast_hz", "lhon_app_rate_hz", "lhon_avd_rate_hz", "edge_w")}
    ref_pan = {k: getattr(pan, k).detach().clone() for k in ("cx_cue_weights", "cx_dark_drift_ou", "cx_bump_phase_est", "pfna_wind_vec_allo", "cx_mult")}
    ref_fb_val = float(pan._last_fb_valence)
    ref_upd_int = int(pan.update_interval_ms)

    # Advance 1 step on reference to capture next-step RNG parity
    eng_snap_v = eng._v_s.clone()
    pan_rng_next_ref = float(torch.randn((), generator=pan.cx_rng).item())

    # Reset everything & mutate interval
    mb.reset_state(reset_weights=True, reset_traces=True)
    mb.edge_update_interval_ms = 1
    pan.reset_state()
    pan.update_interval_ms = 1

    # Reload strictly with allow_pickle=False
    with np.load(npz_path, allow_pickle=False) as loaded:
        mb_loaded = {
            "buffers": {k[len("mb_b__"):]: torch.from_numpy(loaded[k]) for k in loaded.files if k.startswith("mb_b__")},
            "frozen": bool(loaded["mb_meta"][0]),
            "step_counter": int(loaded["mb_meta"][1]),
            "edge_update_interval_ms": int(loaded["mb_meta"][2]),
        }
        pan_loaded = {k[len("pan_p__"):]: torch.from_numpy(loaded[k]) for k in loaded.files if k.startswith("pan_p__")}

    mb.load_state_dict(mb_loaded)
    pan.load_state_dict(pan_loaded)
    eng._v_s.copy_(eng_snap_v)

    for k, ref_t in ref_mb.items():
        err = float((getattr(mb, k) - ref_t).abs().max().item())
        assert err == 0.0, f"MB buffer '{k}' checkpoint drift = {err}"
    assert mb.edge_update_interval_ms == 5
    for k, ref_t in ref_pan.items():
        err = float((getattr(pan, k) - ref_t).abs().max().item())
        assert err == 0.0, f"PanCNS buffer '{k}' checkpoint drift = {err}"
    assert pan._last_fb_valence == ref_fb_val
    assert pan.update_interval_ms == ref_upd_int
    assert pan._last_cx_gate_t is None
    assert float(torch.randn((), generator=pan.cx_rng).item()) == pan_rng_next_ref

    # Legacy v1.2 backward-compatibility load (strip all v1.3 keys -> clean defaults, zero exceptions!)
    mb_v12 = {"buffers": {k: v for k, v in mb_sd["buffers"].items() if k not in MushroomBody5Zone._V13_ZERO_COMPAT_BUFFERS}}
    mb.load_state_dict(mb_v12)
    assert float(mb.edge_etrace.abs().max().item()) == 0.0
    assert float(mb.v_app_fast.abs().max().item()) == 0.0

    pan_v12 = {
        k: v
        for k, v in pan_sd.items()
        if k not in ("cx_cue_weights", "cx_dark_drift_ou", "cx_bump_phase_est", "pfna_wind_vec_allo", "meta_cx_rng_state", "meta_last_fb_valence", "meta_update_interval_ms")
    }
    pan.load_state_dict(pan_v12)
    assert pan.cx_cue_weights_vis_pol_wind == (1.0, 0.0, 0.0)
    assert pan._last_fb_valence == 0.0

    # --- Part C: A7 Virtual Pharmacology Hooks in MushroomBody5Zone & PanCNSPlasticity ---
    def _reset_pharm() -> None:
        eng._pharm_active = False
        eng.pharm_da_synth_scale = 1.0
        eng.pharm_cav12_avail = 1.0
        eng.pharm_ca_rel_avail = 1.0
        eng.pharm_nachr_avail = 1.0
        eng.pharm_rdl_avail = 1.0
        eng.pharm_oa_bath = 0.0
        eng.pharm_5ht_bath = 0.0

    kc_sp = torch.zeros(mb.n_kc, dtype=torch.float32)
    kc_sp[:60] = 1.0
    dan_sp = mb.dan_pam_mask.clone()

    # Baseline drug-free DA & Ca2+
    _reset_pharm()
    mb.reset_state(reset_weights=True, reset_traces=True)
    for _ in range(15):
        mb.step_1ms(eng, kc_spikes=kc_sp, dan_spikes=dan_sp)
    da_base = float(mb.c_da_mbon.max().item())
    ca_base = float(mb.kc_zone_ca[:60].mean().item())
    assert da_base > 0.1 and ca_base > 0.1

    # 3-IY (tyrosine hydroxylase DA depletion)
    _reset_pharm()
    eng._pharm_active = True
    eng.pharm_da_synth_scale = 0.15
    mb.reset_state(reset_weights=True, reset_traces=True)
    for _ in range(15):
        mb.step_1ms(eng, kc_spikes=kc_sp, dan_spikes=dan_sp)
    da_3iy = float(mb.c_da_mbon.max().item())
    assert da_3iy < 0.25 * da_base, f"3-IY must deplete MB DA release ({da_3iy:.4f} vs {da_base:.4f})"

    # Cd2+ (Cav1/2 Ca2+ influx & vesicular release block)
    _reset_pharm()
    eng._pharm_active = True
    eng.pharm_cav12_avail = 0.15
    eng.pharm_ca_rel_avail = 0.02
    mb.reset_state(reset_weights=True, reset_traces=True)
    for _ in range(15):
        mb.step_1ms(eng, kc_spikes=kc_sp, dan_spikes=dan_sp)
    assert float(mb.kc_zone_ca[:60].mean().item()) < 0.25 * ca_base
    assert float(mb.c_da_mbon.max().item()) < 0.05 * da_base

    # Mecamylamine (KC -> DAN nicotinic axo-axonic facilitation block)
    _reset_pharm()
    mb.reset_state(reset_weights=True, reset_traces=True)
    mb.kc_act_trace[:200] = 2.0
    mb.step_1ms(eng, kc_spikes=kc_sp, dan_spikes=torch.zeros(mb.n_dan))
    da_axo_ctrl = float(mb.c_da_mbon.max().item())
    eng._pharm_active = True
    eng.pharm_nachr_avail = 0.05
    mb.reset_state(reset_weights=True, reset_traces=True)
    mb.kc_act_trace[:200] = 2.0
    mb.step_1ms(eng, kc_spikes=kc_sp, dan_spikes=torch.zeros(mb.n_dan))
    da_axo_mec = float(mb.c_da_mbon.max().item())
    if da_axo_ctrl > 1e-5:
        assert da_axo_mec < 0.25 * da_axo_ctrl, f"Mecamylamine must block KC->DAN axo-axonic DA ({da_axo_mec} vs {da_axo_ctrl})"

    # 5-HT bath (additive readout preserving endogenous dpm_5ht for clean washout!)
    _reset_pharm()
    mb.reset_state(reset_weights=True, reset_traces=True)
    eng._pharm_active = True
    eng.pharm_5ht_bath = 0.65
    mb.step_1ms(eng, kc_spikes=torch.zeros(mb.n_kc), dan_spikes=torch.zeros(mb.n_dan), dpm_release=torch.zeros(2))
    assert abs(mb.dpm_5ht_level - 0.65) < 1e-4
    assert float(mb.dpm_5ht.abs().max().item()) == 0.0, "Exogenous 5-HT bath must preserve endogenous dpm_5ht!"
    _reset_pharm()
    assert mb.dpm_5ht_level == 0.0

    # Picrotoxin (real MaleCNS MBON11/MVP2 -> MBON GABAergic CSR block onto target MBONs)
    if mb.mbon11_loc.numel() > 0:
        _reset_pharm()
        eng.reset_state()
        mb.reset_state(reset_weights=True, reset_traces=True)
        gi_ctrl = 0.0
        for _ in range(6):
            eng.add_external_conductance(mb.mbon11_global_i, g_exc_nS=20.0)
            eng.step_1ms()
            mb.step_1ms(eng)
            gi_ctrl = max(gi_ctrl, float(eng.g_gaba[mb.mbon_global_i].max().item()))
        _reset_pharm()
        eng.reset_state()
        mb.reset_state(reset_weights=True, reset_traces=True)
        eng._pharm_active = True
        eng.pharm_rdl_avail = 0.05
        gi_ptx = 0.0
        for _ in range(6):
            eng.add_external_conductance(mb.mbon11_global_i, g_exc_nS=20.0)
            eng.step_1ms()
            mb.step_1ms(eng)
            gi_ptx = max(gi_ptx, float(eng.g_gaba[mb.mbon_global_i].max().item()))
        assert gi_ctrl > 0.1 and gi_ptx < 0.15 * gi_ctrl

    # Octopamine + 5-HT in PanCNSPlasticity (boosts active rotation CX gate while keeping stationary == 0.0!)
    _reset_pharm()
    pan.reset_state()
    eng.c_da_cx.zero_()
    pan.cx_r_pen.zero_()
    pan.cx_r_pre.fill_(30.0)
    pan.cx_r_post.fill_(30.0)
    eng._pharm_active = True
    eng.pharm_oa_bath = 0.70
    eng.pharm_5ht_bath = 0.70
    cx_b0 = pan.cx_mult.clone()
    pan._apply_circuit_updates(eng, valence_override=0.0)
    assert float((pan.cx_mult - cx_b0).abs().max().item()) == 0.0, "Stationary CX gate must stay 0.0 even under OA/5-HT bath!"
    pan.cx_r_pen.fill_(20.0)
    pan._apply_circuit_updates(eng, valence_override=0.0)
    g_oa_5ht = float(pan._last_cx_gate_t.item()) if pan._last_cx_gate_t is not None else pan._last_cx_gate
    _reset_pharm()
    pan.cx_r_pen.fill_(20.0)
    pan._apply_circuit_updates(eng, valence_override=0.0)
    g_ctrl = float(pan._last_cx_gate_t.item()) if pan._last_cx_gate_t is not None else pan._last_cx_gate
    assert g_oa_5ht > g_ctrl, f"OA/5-HT bath must boost active CX plasticity gate ({g_oa_5ht:.4f} vs {g_ctrl:.4f})"

    # --- Part D: Win32-safe CUDA CUDAGraph consecutive replay & bit-parity verification ---
    if torch.cuda.is_available():
        eng_cu = MaleCNSEngine("lite_6k", device="cuda", seed=33, enable_ou_noise=False)
        mb_gr = MushroomBody5Zone(eng_cu)
        mb_eg = MushroomBody5Zone(eng_cu)
        mb_eg._enable_cuda_graph = False

        kc_cu = torch.zeros(mb_gr.n_kc, dtype=torch.float32, device="cuda")
        kc_cu[:60] = 1.0
        dan_cu = mb_gr.dan_ppl1_mask.clone()
        for _ in range(12):  # 2 warmup + 10 captured CUDAGraph replays
            mb_gr.step_1ms(None, kc_spikes=kc_cu, dan_spikes=dan_cu)
            mb_eg.step_1ms(None, kc_spikes=kc_cu, dan_spikes=dan_cu)
        torch.cuda.synchronize()
        assert mb_gr._cuda_graph is not None and not mb_gr._cuda_graph_failed
        max_w_err = float((mb_gr.edge_w - mb_eg.edge_w).abs().max().item())
        max_et_err = float((mb_gr.edge_etrace - mb_eg.edge_etrace).abs().max().item())
        assert max_w_err < 1e-6 and max_et_err < 1e-6, f"CUDAGraph vs eager mismatch: w={max_w_err}, etrace={max_et_err}"
