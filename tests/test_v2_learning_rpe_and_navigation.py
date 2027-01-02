"""Cycle 4 Biophysics & Behavioral Tests: 5-Zone MB Isolation, RPE, Spacing/ARM & FC2 Goal Memory."""
from __future__ import annotations

import numpy as np
import torch

from flynet.core import MaleCNSEngine, MushroomBody5Zone, PanCNSPlasticity
from flynet.types import FlyConfig


def test_v2_5zone_da_subcellular_isolation_axo_axonic_and_yamada_cgmp_ltp() -> None:
    """Verify strict 5-zone `c_da_kc` isolation (`0.0` cross-valence bleed), `KC->DAN`, and Yamada 2024 `cGMP` LTP."""
    eng = MaleCNSEngine(config=FlyConfig(preset="lite_6k", device="cpu", seed=17))
    mb = MushroomBody5Zone(eng, dt_ms=1.0)

    assert mb.c_da_kc.shape == (mb.n_kc, 5)
    assert mb.kc_zone_ca.shape == (mb.n_kc, 5)

    # 1. Spike ONLY Zone-0 DANs (`PPL101` / gamma1pedc) -> Zone 0 receives DA, Zone 4 receives 0.0 bleed!
    dan_types = [eng.cell_types[int(g)] for g in eng.tables_np["idx_DAN"]]
    ppl101_mask = torch.tensor([1.0 if dt == "PPL101" else 0.0 for dt in dan_types], dtype=torch.float32)
    assert float(ppl101_mask.sum().item()) > 0.0

    kc_zero = torch.zeros(mb.n_kc, dtype=torch.float32)
    for _ in range(25):
        mb.step_1ms(eng, kc_spikes=kc_zero, dan_spikes=ppl101_mask)

    da_z0_max = float(mb.c_da_kc[:, 0].max().item())
    da_z4_max = float(mb.c_da_kc[:, 4].max().item())
    assert da_z0_max > 0.02, f"Expected positive Zone-0 axonal DA from PPL101, got {da_z0_max}"
    assert da_z4_max == 0.0, f"Zone-0 PPL101 DA must NEVER bleed into Zone-4 reward compartment (`{da_z4_max}`)!"
    assert float(mb.gk_dan_dop2r.max().item()) > 0.0, "DAN <-> DAN Dop2R GIRK conductance must activate!"

    # 2. Zone-specific KC axonal Ca2+ differentiation across compartments 0 vs 4
    kc_burst = torch.zeros(mb.n_kc, dtype=torch.float32)
    kc_burst[:80] = 1.0
    for _ in range(10):
        mb.step_1ms(eng, kc_spikes=kc_burst, dan_spikes=ppl101_mask)
    ca_diff = float((mb.kc_zone_ca[:80, 0] - mb.kc_zone_ca[:80, 4]).abs().max().item())
    assert ca_diff > 1e-3, f"Expected zone-differentiated KC axonal Ca2+, got diff={ca_diff}"

    # 3. Yamada, Davidson & Hige (J. Physiol. 2024): NO -> sGC -> cGMP slow LTP requires simultaneous KC activity!
    mb.reset_state(reset_weights=True, reset_traces=True)
    # Depress two disjoint KC populations (`0..39` active vs `40..79` silent) onto NOS-innervated MBONs
    active_e = (mb.edge_kc < 40)
    silent_e = (mb.edge_kc >= 40) & (mb.edge_kc < 80)
    mb.edge_w[active_e] = 0.40
    mb.edge_w[silent_e] = 0.40
    mb.edge_w_slow[active_e] = 0.40
    mb.edge_w_slow[silent_e] = 0.40

    # Inject cGMP directly into all MBONs (as after strong NOS+ DAN activation) with 0 phasic DA,
    # while spiking ONLY `kc < 40` (`kc 40..79` remain completely silent, `r_cam_e == 0`).
    mb.cgmp_mbon.fill_(0.85)
    kc_half = torch.zeros(mb.n_kc, dtype=torch.float32)
    kc_half[:40] = 1.0
    dan_zero = torch.zeros(mb.n_dan, dtype=torch.float32)

    # Compare silent edges against an identical 0-cGMP baseline (accounting only for tiny `k_homeo` drift)
    w_silent_t0 = mb.edge_w[silent_e].clone()
    w_active_t0 = mb.edge_w[active_e].clone()
    for step_i in range(250):
        mb.cgmp_mbon.fill_(0.85)
        mb.step_1ms(eng, kc_spikes=kc_half if (step_i % 5 == 0) else kc_zero, dan_spikes=dan_zero)

    dw_active = float((mb.edge_w[active_e] - w_active_t0).mean().item())
    dw_silent = float((mb.edge_w[silent_e] - w_silent_t0).mean().item())
    assert dw_active > 0.015, f"Active KCs with cGMP must undergo Yamada (2024) presynaptic LTP, got dw={dw_active:.5f}"
    assert dw_silent < 0.001, f"Silent KCs (`r_cam_e == 0`) must NOT be erased by cGMP, got dw={dw_silent:.5f}"


def test_v2_spaced_vs_massed_csw_erk_orb2_ltm_vs_radish_arm() -> None:
    """Verify Pagani et al. (Cell 2009) & Plaçais et al. (2012) spaced LTM vs massed Radish ARM dissociation."""
    eng = MaleCNSEngine(config=FlyConfig(preset="lite_6k", device="cpu", seed=23))

    def _make_mb() -> MushroomBody5Zone:
        mb_inst = MushroomBody5Zone(eng, dt_ms=10.0, ltm_time_acceleration=500.0)
        mb_inst._engine = None  # Pure molecular/compartmental assay without redundant CSR scatter each step
        return mb_inst

    mb_spaced = _make_mb()
    mb_massed = _make_mb()

    # Select KCab KCs that form LTM edges (`edge_is_ltm > 0.5`, e.g., alpha1/alpha2/alpha3/beta1)
    ltm_edge_mask = mb_spaced.edge_is_ltm > 0.5
    assert bool(ltm_edge_mask.any()), "lite_6k must include KCab -> LTM MBON synapses!"
    trained_kcs = torch.unique(mb_spaced.edge_kc[ltm_edge_mask])[:40]
    trained_kc_mask = torch.zeros(mb_spaced.n_kc, dtype=torch.bool, device=eng.device)
    trained_kc_mask[trained_kcs] = True
    trained_ltm_edges = ltm_edge_mask & trained_kc_mask[mb_spaced.edge_kc]
    assert bool(trained_ltm_edges.any())

    kc_cs = torch.zeros(mb_spaced.n_kc, dtype=torch.float32, device=eng.device)
    kc_cs[trained_kcs] = 1.0
    kc_off = torch.zeros(mb_spaced.n_kc, dtype=torch.float32, device=eng.device)
    dan_us = mb_spaced.dan_ppl1_mask.clone()  # Aversive US -> alpha3/alpha2 LTM compartments
    dan_off = torch.zeros(mb_spaced.n_dan, dtype=torch.float32, device=eng.device)
    dpm_rest = torch.tensor([0.35, 0.35], dtype=torch.float32, device=eng.device)
    dpm_low = torch.tensor([0.05, 0.05], dtype=torch.float32, device=eng.device)

    # Protocol A (SPACED): 4 x (2.0 s CS+US + 6.0 s rest ITI) = 8.0 s total CS+US, 32.0 s total time
    for _trial in range(4):
        for s_i in range(200):  # 200 * 10 ms = 2.0 s trial
            sp_k = kc_cs if (s_i % 2 == 0) else kc_off
            sp_d = dan_us if (s_i % 2 == 0) else dan_off
            mb_spaced.step_1ms(None, kc_spikes=sp_k, dan_spikes=sp_d, dpm_release=dpm_low)
        for _r_i in range(600):  # 600 * 10 ms = 6.0 s rest ITI
            mb_spaced.step_1ms(None, kc_spikes=kc_off, dan_spikes=dan_off, dpm_release=dpm_rest)

    # Protocol B (MASSED): 1 x 8.0 s continuous CS+US + 24.0 s rest = 8.0 s total CS+US, 32.0 s total time!
    for s_i in range(800):  # 800 * 10 ms = 8.0 s continuous massed block
        sp_k = kc_cs if (s_i % 2 == 0) else kc_off
        sp_d = dan_us if (s_i % 2 == 0) else dan_off
        mb_massed.step_1ms(None, kc_spikes=sp_k, dan_spikes=sp_d, dpm_release=dpm_low)
    for _r_i in range(2400):  # 2400 * 10 ms = 24.0 s rest
        mb_massed.step_1ms(None, kc_spikes=kc_off, dan_spikes=dan_off, dpm_release=dpm_rest)

    creb_spaced = float(mb_spaced.kc_creb[trained_kcs].mean().item())
    creb_massed = float(mb_massed.kc_creb[trained_kcs].mean().item())
    orb2_spaced = float(mb_spaced.edge_orb2[trained_ltm_edges].max().item())
    orb2_massed = float(mb_massed.edge_orb2[trained_ltm_edges].max().item())
    arm_spaced = float(mb_spaced.edge_arm[trained_ltm_edges].mean().item())
    arm_massed = float(mb_massed.edge_arm[trained_ltm_edges].mean().item())

    assert creb_spaced > mb_spaced.params["creb_spaced_thresh"], f"Spaced training must exceed CREB threshold ({creb_spaced:.3f})"
    assert creb_massed < mb_massed.params["creb_spaced_thresh"], f"Massed training must stay below CREB threshold ({creb_massed:.3f})"
    assert orb2_spaced > mb_spaced.orb2_unstable_thresh, (
        f"Spaced training must nucleate bistable Orb2 prion LTM > {mb_spaced.orb2_unstable_thresh:.4f}, got {orb2_spaced:.4f}"
    )
    assert orb2_massed < mb_massed.orb2_unstable_thresh, (
        f"Massed training must remain sub-threshold reversible monomer < {mb_massed.orb2_unstable_thresh:.4f}, got {orb2_massed:.4f}"
    )
    assert arm_massed > arm_spaced, (
        f"Massed training must consolidate higher Radish ARM than MP1-inhibited spaced training ({arm_massed:.4f} vs {arm_spaced:.4f})"
    )


def test_v2_stationary_cx_gate_fc2_goal_memory_and_pfn_velocity() -> None:
    """Verify Fisher 2022 stationary `cx_gate == 0.0`, Pires/Dan 2024 `FC2` goal memory, and `PFNd/v` path integration."""
    eng = MaleCNSEngine(config=FlyConfig(preset="lite_6k", device="cpu", seed=31))
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)

    assert pan.n_fbi_edges > 0 or pan.n_fbe_edges > 0, "lite_6k must wire FB -> FC2 goal-heading synapses!"
    assert pan.fc2_global_i.numel() > 0, "lite_6k must include FC2 goal-heading columns!"

    # 1. Stationary CX gate (`PEN == 0` & `c_da_cx == 0`): zero `ER -> EPG` pinning drift!
    eng.c_da_cx.zero_()
    pan.cx_r_pen.zero_()
    pan.cx_r_pre.fill_(40.0)
    pan.cx_r_post.fill_(40.0)
    cx_before = pan.cx_mult.clone()
    pan._apply_circuit_updates(eng, valence_override=0.0)
    assert float((pan.cx_mult - cx_before).abs().max().item()) == 0.0, (
        "Stationary fixation (`PEN == 0` & `ExR2 == 0`) must cause 0.0 ER->EPG compass erosion!"
    )

    # Active rotation (`PEN > 0`) opens the gate and updates `ER -> EPG`!
    pan.cx_r_pen.fill_(25.0)
    pan._apply_circuit_updates(eng, valence_override=0.0)
    assert float((pan.cx_mult - cx_before).abs().max().item()) > 1e-4

    # 2. Fan-Shaped Body `FC2` Goal-Heading Vector Plasticity: Reward (+1) vs Punishment (-1)
    pan.reset_state(reset_weights=True)
    target_fc2 = pan.fc2_global_i[:4]
    for step_i in range(40):
        # Drive FB tangential/columnar inputs + one localized FC2 heading column
        if pan.fbi_pre_global.numel() > 0:
            eng.add_external_conductance(pan.fbi_pre_global[:8], g_exc_nS=4.5)
        if pan.fbe_pre_global.numel() > 0:
            eng.add_external_conductance(pan.fbe_pre_global[:8], g_exc_nS=4.5)
        eng.add_external_conductance(target_fc2, g_exc_nS=5.5)
        eng.step_1ms()
        pan.step_1ms(eng, valence_override=1.0, v_fwd=0.8, v_lat=0.2)

    if pan.n_fbi_edges > 0:
        assert float(pan.fbi_mult.min().item()) < 0.995, "Positive reward must carve an inhibitory FB_tang -> FC2 trough!"
    if pan.n_fbe_edges > 0:
        assert float(pan.fbe_mult.max().item()) > 1.002, "Positive reward must potentiate columnar PFN/hDelta -> FC2!"

    goal_rad, goal_str = pan.compute_fc2_goal_heading(eng)
    assert np.isfinite(goal_rad) and goal_str > 0.05
    assert float(pan.home_vec_xy.norm().item()) > 0.005, "PFNd/PFNv translational velocity drive must integrate home_vec_xy!"
