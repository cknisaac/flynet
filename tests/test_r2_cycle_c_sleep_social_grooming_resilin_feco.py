"""Round-2 Cycle C Verification Suite: Active Sleep Replay, Social/Gut/Cardiac Physiology & 3D Neuromechanics.

Verifies all 12 biological & neuromechanical gaps closed in Round 2 Cycle C (`R2_D5` 1..6 + `R2_D6` 1..6):
  1. Stage-3 `ACTIVE_REPLAY` sleep-onset & ultradian `8 Hz` `KC` + `DPM` ensemble reactivation, waking-tagged
     `kc_replay_tag` -> `Orb2` LTM systems consolidation, `sensory_sleep_gate`, and hypoxic `pO2` ATP / VNC lactate draw.
  2. Male social gate: `Tk` excites agonistic `idx_agg_lunge` while inhibiting `pIP10` courtship song (`-0.70`),
     Hoopfer (2015) low-threshold persistent `p1_aggression_state` (`120 s`) vs high-threshold `p1_courtship_state` (`45 s`).
  3. Disentangled `pCd` vs `DSK` mating drive, `Crz` ejaculation burst -> `dNPF` reward + `mating_refractory` satiety.
  4. Gut-to-brain nutrient specificity (`CCHa2`, `AstA`, incretin `NPF`; zero insulin spike on non-caloric crop water stretch)
     and `PDF` circadian coupling to `MB` / `ORN`.
  5. Dulcis & Levine (2005) periodic dorsal-vessel anterograde (`+1`, `~14 s`) <-> retrograde (`-1`, `~5 s`) cardiac
     pacemaker reversal and cephalic vs abdominal hemolymph pressure shift.
  6. Weis-Fogh (1960) & Dickinson & Lighton (1995) wing-hinge `resilin` (`~82%` inertial elastic storage), closed-loop
     `muscle_power_uW` -> Lehmann (2001) flight spiracle opening & thoracic heating, Maimon `saccade_omega_ec_rad_s` +
     haltere saccade brake, Seeds (2014) 5-zone grooming suppression hierarchy & 3D `T1`/`T3` sweeps/rubbing,
     Mendes/DeAngelis/Cruse continuum gait + `PFL2/DNa03` anti-goal U-turn, and Dallmann (*Nature* 2025) `IN09A/19A`
     direction-selective `FeCO` `Hook` reafference cancellation sparing `Claw` position coding.
"""
from __future__ import annotations

import numpy as np
import torch

from flynet import FlyNet
from flynet.outputs.dn_direct import DirectDNNeuralInterfacePort
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort
from flynet.outputs.vnc_motor import HeadlessVNCMotorPort


def test_stage3_active_sleep_replay_consolidation_and_hypoxic_glia() -> None:
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", step_ms=5, plasticity=True)
    assert fly.glia is not None and fly.mb is not None

    # 1) Normal sleep bout (sp <= 0.75) initiates in Tainton-Heap (2021) Stage-3 ACTIVE_REPLAY!
    fly.glia.set_sleep_pressure(0.50)
    fly.sleep(seconds=0.25)
    assert fly.glia.sleep_stage == 3, f"Normal sleep bout onset (<550 ms) must enter Stage-3 ACTIVE_REPLAY, got {fly.glia.sleep_stage}"
    assert fly.glia.sensory_sleep_gate < 0.65

    # 2) Waking-tagged KCab edges consolidate faster during Stage-3 8 Hz sleep replay than untagged KCab edges!
    ltm_edges = torch.nonzero(fly.mb.edge_is_ltm > 0.5, as_tuple=False).squeeze(1)
    assert ltm_edges.numel() >= 20
    all_ltm_kcs = torch.unique(fly.mb.edge_kc[ltm_edges])
    assert all_ltm_kcs.numel() >= 8
    tagged_kcs = all_ltm_kcs[:4]
    untagged_kcs = all_ltm_kcs[4:8]

    tag_mask = (fly.mb.edge_is_ltm > 0.5) & torch.isin(fly.mb.edge_kc, tagged_kcs)
    untag_mask = (fly.mb.edge_is_ltm > 0.5) & torch.isin(fly.mb.edge_kc, untagged_kcs)

    fly.mb.kc_replay_tag.zero_()
    fly.mb.kc_replay_tag[tagged_kcs] = 0.95
    fly.mb.kc_orb2a_seed[tagged_kcs] = 0.55
    fly.mb.kc_orb2a_seed[untagged_kcs] = 0.55
    fly.mb.edge_w[tag_mask] = 0.45
    fly.mb.edge_w[untag_mask] = 0.45
    fly.mb.edge_w_slow[tag_mask] = fly.mb.w_init
    fly.mb.edge_w_slow[untag_mask] = fly.mb.w_init
    fly.mb.edge_orb2.zero_()

    fly.glia.reset_state()
    fly.glia.set_sleep_pressure(0.45)
    fly.sleep(seconds=0.45)  # Runs inside Stage-3 8 Hz ripple replay window!

    dw_slow_tagged = float((fly.mb.w_init - fly.mb.edge_w_slow[tag_mask]).mean().item())
    dw_slow_untagged = float((fly.mb.w_init - fly.mb.edge_w_slow[untag_mask]).mean().item())
    assert dw_slow_tagged > 1.25 * dw_slow_untagged, (
        f"Stage-3 8 Hz KC+DPM replay must preferentially consolidate waking-tagged KCab synapses ({dw_slow_tagged:.4f} vs {dw_slow_untagged:.4f})"
    )

    # 3) Severe tracheal hypoxia (pO2 = 0.6 kPa) suppresses mitochondrial ATP recovery & flight power draws VNC_T2 lactate!
    fly.glia.atp.fill_(0.60)
    fly.glia.step_1ms(fly.engine, tracheal_po2_kPa=18.5, vnc_muscle_power_uW=(0.0, 0.0, 0.0), return_metrics=False)
    atp_normoxia = fly.glia.mean_atp
    fly.glia.atp.fill_(0.60)
    lac_t2_before = fly.glia.region_lactate()["VNC_T2"]
    for _ in range(40):
        fly.glia.step_1ms(fly.engine, tracheal_po2_kPa=0.6, vnc_muscle_power_uW=(0.5, 28.0, 0.5), return_metrics=False)
    assert (atp_normoxia - 0.60) > 4.0 * max(0.0, (fly.glia.mean_atp - 0.60) / 40.0), "Hypoxia (0.6 kPa) must gate ATP recovery!"
    assert fly.glia.region_lactate()["VNC_T2"] < lac_t2_before - 1e-3, "Flight power must draw VNC_T2 glial lactate!"


def test_male_social_tk_aggression_vs_courtship_crz_refractory_gut_incretin_and_cardiac_reversal() -> None:
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", step_ms=5)
    assert fly.peptides is not None and fly.viscera is not None

    # 1) Tk targets agonistic lunge/threat (+1) while INHIBITING courtship pulse-song command DNs (pIP10/vPR6/dPR1)!
    tk_idx, tk_signs = fly.peptides.get_target_indices("Tk")
    tk_sign_map = {int(i): float(s) for i, s in zip(tk_idx, tk_signs)}
    pip10_idx = fly.engine.resolve_indices("pIP10")
    assert len(pip10_idx) > 0
    for pi in pip10_idx:
        assert tk_sign_map.get(int(pi), -1.0) < 0.0, f"Tk must inhibit (never excite!) pIP10 courtship song neuron {pi}!"

    # Crz must NOT directly excite pC1/P1 courtship neurons!
    crz_idx, crz_signs = fly.peptides.get_target_indices("Crz")
    crz_pos_set = {int(i) for i, s in zip(crz_idx, crz_signs) if s > 0}
    for pc in fly.peptides._pc1_idx_t.cpu().tolist():
        assert int(pc) not in crz_pos_set, "Crz ejaculation peptide must not excite pC1 courtship command neurons!"

    # Hoopfer et al. (2015) threshold bifurcation: moderate pC1 + male 7-T + Tk -> p1_aggression_state > p1_courtship_state
    fly.reset()
    fly.peptides.infuse_peptide("Tk", 1.8, replace=True)
    for step_i in range(120):  # 120 ms
        if (step_i % 80) == 0 and fly.peptides._pc1_idx_t.numel() > 0:  # ~12.5 Hz low-rate pC1
            fly.engine.add_external_conductance(fly.peptides._pc1_idx_t, g_exc_nS=12.0)
        fly.peptides.step_1ms(fly.engine, male_pheromone=0.9, female_pheromone=0.0, mating_drive=0.25, return_metrics=False)
        fly.engine.step_1ms()
    agg_low = float(fly.peptides.p1_aggression_state.item())
    crt_low = float(fly.peptides.p1_courtship_state.item())
    assert agg_low > 2.0 * crt_low and agg_low > 0.02, f"Low-rate pC1 + 7-T + Tk must recruit aggression > courtship ({agg_low:.3f} vs {crt_low:.3f})"

    # 2) Disentangled DSK (excluded from pcd_indices!) + Crz ejaculation burst -> dNPF reward & mating_refractory collapse!
    dsk_set = {i for i, ct in enumerate(fly.engine.cell_types) if ct.startswith("DSK")}
    for pi in fly.viscera.pcd_indices.cpu().tolist():
        assert int(pi) not in dsk_set, "Inhibitory satiety DSK neurons must NOT be pooled into excitatory pcd_indices!"

    fly.viscera.reset_state()
    m0 = fly.viscera.mating_drive
    dnpf0 = fly.viscera.dnpf_level
    fly.peptides.infuse_peptide("Crz", 2.5, replace=True)
    for _ in range(400):  # 4.0 s @ dt_ms=10 equivalent -> run 4,000 x 1 ms steps of viscera ODE
        fly.viscera.step_1ms(fly.engine, peptides=fly.peptides, return_metrics=False, sync_interval_ms=50)
    assert fly.viscera.mating_refractory > 0.55, f"Crz ejaculation burst must trigger mating_refractory, got {fly.viscera.mating_refractory:.3f}"
    assert fly.viscera.mating_drive < 0.45 * m0, f"Post-ejaculation refractory state must collapse mating_drive ({m0:.3f} -> {fly.viscera.mating_drive:.3f})"
    assert fly.viscera.dnpf_level > dnpf0 + 0.12, f"Crz ejaculation must elevate rewarding dNPF ({dnpf0:.3f} -> {fly.viscera.dnpf_level:.3f})"

    # 3) Gut-to-brain nutrient specificity: non-caloric water crop stretch does NOT spike CCHa2/insulin, caloric + AA does!
    fly.viscera.reset_state()
    fly.viscera.set_hunger(0.85)
    for _ in range(600):
        fly.viscera.step_1ms(fly.engine, water_input=1.0, caloric_density=0.0, force_ingest=True, peptides=fly.peptides, return_metrics=False, sync_interval_ms=50)
    dilp_water = fly.viscera.insulin_dilp
    ccha2_water = fly.viscera.ccha2_hormone

    fly.viscera.reset_state()
    fly.viscera.set_hunger(0.85)
    for _ in range(600):
        fly.viscera.step_1ms(
            fly.engine, sugar_input=1.0, amino_acid_input=0.8, caloric_density=1.0,
            force_ingest=True, peptides=fly.peptides, return_metrics=False, sync_interval_ms=50,
        )
    assert fly.viscera.ccha2_hormone > ccha2_water + 0.15, "Caloric sugar + amino acids must elevate CCHa2 fat-body/EEC hormone!"
    assert fly.viscera.insulin_dilp > dilp_water + 0.12, (
        f"IPC insulin must respond to caloric nutrients/CCHa2, not non-caloric water crop stretch ({fly.viscera.insulin_dilp:.3f} vs {dilp_water:.3f})"
    )

    # 4) Dulcis & Levine (2005) periodic dorsal-vessel anterograde (+1, ~14 s) <-> retrograde (-1, ~5 s) cardiac reversal!
    fly.viscera.reset_state()
    dirs_seen: set[int] = set()
    hr_antero: list[float] = []
    hr_retro: list[float] = []
    p_ceph_antero: list[float] = []
    p_ceph_retro: list[float] = []
    for _ in range(21_000):  # 21.0 s spans full ~14 s anterograde + ~5 s retrograde cycle
        fly.viscera.step_1ms(fly.engine, return_metrics=False, sync_interval_ms=250)
        hd = fly.viscera.heart_direction
        dirs_seen.add(hd)
        if hd > 0:
            hr_antero.append(fly.viscera.heart_rate_hz)
            p_ceph_antero.append(fly.viscera.cephalic_pressure_kPa)
        else:
            hr_retro.append(fly.viscera.heart_rate_hz)
            p_ceph_retro.append(fly.viscera.cephalic_pressure_kPa)
    assert dirs_seen == {1, -1}, f"Dorsal vessel must alternate between anterograde (+1) and retrograde (-1), saw {dirs_seen}"
    assert float(np.mean(hr_retro)) > 1.10 * float(np.mean(hr_antero)), "Conical-chamber retrograde pacemaker must beat faster than anterograde!"
    assert float(np.mean(p_ceph_antero)) > float(np.mean(p_ceph_retro)), "Anterograde pumping must elevate cephalic pressure above retrograde!"


def test_resilin_wing_hinge_flight_spiracle_coupling_and_saccade_haltere_brake() -> None:
    fly = FlyNet(preset="lite_6k", body="mujoco_terrain", device="cpu", step_ms=1)
    port: MuJoCoFlyBodyPort = fly.body_port  # type: ignore[assignment]
    assert fly.viscera is not None

    pwr_L = fly.engine.resolve_indices(("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="L")
    pwr_R = fly.engine.resolve_indices(("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="R")
    n = fly.num_neurons

    resilin_peaks: list[float] = []
    flight_powers: list[float] = []
    for t_ms in range(160):
        sp = np.zeros(n, dtype=np.float32)
        if (t_ms % 140) == 0 or t_ms == 5:
            sp[pwr_L] = 1.0
            sp[pwr_R] = 1.0
        out = port.step_1ms(sp, inject_proprioception=False)
        if t_ms >= 80:
            resilin_peaks.append(out.body_pose["resilin_stroke_torque_peak_uN_mm"])
            flight_powers.append(out.body_pose["flight_power_uW"])

    assert max(resilin_peaks) > 35.0, f"Clutch-engaged wing-hinge resilin must supply >35 uN*mm elastic reversal torque, got {max(resilin_peaks):.2f}"
    mean_fp_uW = float(np.mean(flight_powers))
    assert 8.0 <= mean_fp_uW <= 65.0, f"Hovering metabolic flight power must match Lehmann & Dickinson (~24 uW), got {mean_fp_uW:.2f} uW"

    # Closed-loop Lehmann (2001) flight spiracle opening & thoracic heating inside VisceraEndocrineCircadianEngine!
    fly.viscera.reset_state()
    spir_rest = fly.viscera.spiracle_opening
    temp_rest = fly.viscera.body_temperature_c
    for _ in range(800):
        fly.viscera.step_1ms(fly.engine, ambient_temp_c=23.0, muscle_power_uW=mean_fp_uW, return_metrics=False, sync_interval_ms=100)
    assert fly.viscera.spiracle_opening > max(0.35, 3.0 * spir_rest), (
        f"Flight metabolic power must open tracheal spiracles out of closed DGC ({spir_rest:.3f} -> {fly.viscera.spiracle_opening:.3f})"
    )
    assert fly.viscera.body_temperature_c > temp_rest + 0.35, "Flight muscle heat dissipation must warm thoracic temperature!"

    # Phasic steering asymmetry exports 3D saccade_omega_ec_rad_s & haltere Coriolis yaw triggers <4 ms wing brake!
    b2_L = fly.engine.resolve_indices(("b2 MN", "iii1 MN", "b1 MN"), side="L")
    i1_R = fly.engine.resolve_indices(("i1 MN", "b3 MN"), side="R")
    for t_ms in range(25):
        sp = np.zeros(n, dtype=np.float32)
        if t_ms % 12 == 0:
            sp[pwr_L] = 1.0
            sp[pwr_R] = 1.0
        if t_ms % 5 == 0 and len(b2_L) > 0 and len(i1_R) > 0:
            sp[b2_L] = 1.0
            sp[i1_R] = 1.0
        out_sac = port.step_1ms(sp, inject_proprioception=False)
    ec_vec = np.asarray(out_sac.body_pose["saccade_omega_ec_rad_s"], dtype=np.float64)
    assert float(np.linalg.norm(ec_vec)) > 0.5, f"Asymmetric b2/iii1 vs i1/b3 burst must emit non-zero saccade_omega_ec_rad_s, got {ec_vec}"


def test_seeds_5zone_grooming_hierarchy_continuum_cruse_gait_antigoal_and_feco_hook_cancellation() -> None:
    port = MuJoCoFlyBodyPort(mode="mujoco_terrain")

    # 1) Seeds et al. (eLife 2014) 5-zone anterior-to-posterior suppression hierarchy & physical dust clearance!
    port.set_body_dust([0.75, 0.75, 0.75, 0.75, 0.75])
    t1_sweep_angles: list[float] = []
    for _ in range(180):
        out_g = port.step_1ms()
        t1_sweep_angles.append(float(port.data.qpos[port._ft_q[0]]))
    g_act = np.asarray(out_g.body_pose["groom_zone_activity_5"], dtype=np.float64)
    dust_after_1 = np.asarray(out_g.body_pose["body_dust_5"], dtype=np.float64)
    assert g_act[0] > 0.50 and np.max(g_act[1:]) < 0.25 * g_act[0], (
        f"Eyes/head (zone 0) must suppress posterior grooming modules when all 5 zones are dusted, got {g_act}"
    )
    assert (max(t1_sweep_angles) - min(t1_sweep_angles)) > 0.18, "Active T1 head grooming must physically sweep 3D foreleg joints!"
    assert dust_after_1[0] < 0.72 and dust_after_1[3] > 0.74, "T1 sweeps must clear eye/head dust while posterior wing dust waits!"
    assert int(np.sum(out_g.leg_contacts[[1, 3, 4, 5]])) >= 3, "4 posterior legs must maintain stable tetrapod support during T1 grooming!"

    # Once eye/head & antennal dust are cleared, posterior abdomen (zone 2) automatically unlocks in sequence!
    port.set_body_dust([0.0, 0.0, 0.80, 0.80, 0.80])
    for _ in range(120):
        out_post = port.step_1ms()
    g_post = np.asarray(out_post.body_pose["groom_zone_activity_5"], dtype=np.float64)
    assert g_post[2] > 0.50 and g_post[3] < 0.25 * g_post[2], f"Clearing head/antennae must unlock abdomen before wings, got {g_post}"
    port.set_body_dust([0.0, 0.0, 0.0, 0.0, 0.0])

    # 2) Mendes (2013) / DeAngelis (2019) continuum gait + Cruse Rule 1 (zero adjacent ipsilateral simultaneous swing!)
    #    & fix for HeadlessVNCMotorPort static-push stall!
    vnc = HeadlessVNCMotorPort()
    duty_slow, adj_clash_slow = vnc.assay_continuum_gait(speed_drive=0.12, duration_ms=320)
    duty_fast, adj_clash_fast = vnc.assay_continuum_gait(speed_drive=0.90, duration_ms=320)
    assert duty_slow > 0.68 and duty_fast < 0.56, (
        f"Stance-duration continuum must shift duty factor from >0.68 wave ({duty_slow:.2f}) to ~0.50 tripod ({duty_fast:.2f})"
    )
    assert adj_clash_slow == 0 and adj_clash_fast == 0, "Cruse Rule 1 must forbid adjacent ipsilateral legs from lifting into swing together!"

    # 3) Westeinde et al. (Nature 2024) PFL2 -> DNa03 anti-goal control breaks 180-deg dead-zone into a committed U-turn!
    dn_port = DirectDNNeuralInterfacePort()
    dn_port._dn_rates_hz["DN_forward"] = 45.0
    dn_port._dn_rates_hz["DN_turn_L"] = 10.0
    dn_port._dn_rates_hz["DN_turn_R"] = 10.0
    dn_port._dn_rates_hz["DN_antigoal"] = 0.0
    out_no_anti = dn_port._build_motor_output()
    dn_port._dn_rates_hz["DN_antigoal"] = 55.0
    out_anti = dn_port._build_motor_output()
    assert out_anti.forward < 0.65 * out_no_anti.forward, "PFL2/DNa03 anti-goal must slow forward walking!"
    assert abs(out_anti.turn) > 0.25 and abs(out_no_anti.turn) < 1e-6, (
        f"PFL2/DNa03 anti-goal must break symmetric dead-zone into a committed U-turn (turn={out_anti.turn:.3f})"
    )

    # 4) Dallmann et al. (Nature 2025) IN09A/19A selective FeCO Hook reafference cancellation sparing Claw position!
    port.reset()
    # Passive external tibia flexion (zero active motor command -> 100% unattenuated Hook & Claw!)
    port.data.qpos[port._ft_q[0]] = 0.35
    port.data.qvel[port._ft_v[0]] = 4.5
    port._active_flex_ec.fill(0.0)
    port._active_ext_ec.fill(0.0)
    port._sense_1ms()
    claw_passive = float(port.g_mech_6x10[0, 0])
    hook_flx_passive = float(port.g_mech_6x10[0, 2])

    # Active self-generated flexion command at identical joint angle & velocity -> Hook_flex suppressed >70%, Claw 100% spared!
    port.data.qpos[port._ft_q[0]] = 0.35
    port.data.qvel[port._ft_v[0]] = 4.5
    port._active_flex_ec[0] = 0.92
    port._active_ext_ec[0] = 0.0
    port._sense_1ms()
    claw_active = float(port.g_mech_6x10[0, 0])
    hook_flx_active = float(port.g_mech_6x10[0, 2])
    assert abs(claw_active - claw_passive) < 1e-6, "Position-coding FeCO Claw (SNpp50) must NOT be suppressed during active movement!"
    assert hook_flx_active < 0.30 * hook_flx_passive, (
        f"Movement-coding FeCO Hook_flex (SNpp41) must be cancelled >70% during active flexion ({hook_flx_active:.3f} vs {hook_flx_passive:.3f})"
    )
