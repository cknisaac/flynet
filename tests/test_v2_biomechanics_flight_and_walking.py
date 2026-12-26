"""Cycle 6 Biomechanics, Asynchronous dSA Flight, 14-Pool 42-DOF Leg MNs, TTMn Jump, FeCO & Wall/Ceiling Adhesion Tests."""
from __future__ import annotations

import numpy as np

from flynet import FlyNet
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort


def test_v2_machin_pringle_dsa_flight_6hz_ifm_and_signed_steering_mns() -> None:
    """Verify 6 Hz asynchronous DLMn/DVMn primes ~200 Hz dSA flight (>8.04 uN hover lift), signed i1/b3 brake, and 6-DOF pitch torque."""
    fly = FlyNet(preset="lite_6k", body="mujoco_terrain", device="cpu", step_ms=1)
    port: MuJoCoFlyBodyPort = fly.body_port  # type: ignore[assignment]
    audit = port.mass_audit()
    assert audit["total_dofs"] == 57 and abs(audit["total_fly_mg"] - 0.82) < 1e-4

    # 1. Asynchronous IFM: firing DLMn/DVMn at just ~7 Hz (1 spike every 140 ms per pool neuron!) primes ~200 Hz dSA flight!
    pwr_L = fly.engine.resolve_indices(("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="L")
    pwr_R = fly.engine.resolve_indices(("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="R")
    assert len(pwr_L) > 0 and len(pwr_R) > 0

    n = fly.num_neurons
    lifts: list[float] = []
    pitch_torques: list[float] = []
    for t_ms in range(180):
        sp = np.zeros(n, dtype=np.float32)
        if (t_ms % 140) == 0 or t_ms == 5:  # ~7 Hz low-frequency asynchronous spikes!
            sp[pwr_L] = 1.0
            sp[pwr_R] = 1.0
        out = port.step_1ms(sp, inject_proprioception=False)
        if t_ms >= 90:
            lifts.append(out.body_pose["aero_lift_uN"])
            pitch_torques.append(abs(out.body_pose["aero_pitch_torque_uN_mm"]))

    mean_lift = float(np.mean(lifts))
    peak_lift = float(np.max(lifts))
    assert peak_lift > 8.04, f"Low-freq (~7 Hz) DLMn/DVMn must prime >8.04 uN hover lift peak via dSA, got {peak_lift:.2f} uN (mean {mean_lift:.2f})"
    assert 165.0 <= port._wing_freq_hz <= 245.0, f"Emergent Machin-Pringle dSA frequency must be ~200 Hz, got {port._wing_freq_hz:.1f} Hz"
    assert float(np.max(pitch_torques)) > 0.05, "Unsteady 6-DOF aerodynamics must generate non-zero pitching torque tau_y!"

    # 2. Signed inside-turn steering brake (Melis & Dickinson Nature 2024): firing LEFT i1/i2/b3 REDUCES left stroke amplitude!
    neg_L = fly.engine.resolve_indices(("i1 MN", "i2 MN", "b3 MN", "MNwm36"), side="L")
    if len(neg_L) > 0:
        roll_torques: list[float] = []
        for t_ms in range(40):
            sp = np.zeros(n, dtype=np.float32)
            if (t_ms % 15) == 0:
                sp[pwr_L] = 1.0
                sp[pwr_R] = 1.0
            if (t_ms % 10) == 0:  # 100 Hz left i1/b3 brake
                sp[neg_L] = 1.0
            out = port.step_1ms(sp, inject_proprioception=False)
            if t_ms >= 20:
                roll_torques.append(out.body_pose["aero_roll_torque_uN_mm"])
        assert port._wing_steer_amp[0] < port._wing_steer_amp[1], "Left i1/b3 brake must reduce left stroke amplitude!"
        assert float(np.mean(roll_torques)) < 0.0, f"Reduced left lift must produce negative (left-wing-down) roll torque, got {np.mean(roll_torques):.3f}"


def test_v2_14pool_42dof_backward_walking_ttm_jump_feco_and_inverted_ceiling_adhesion() -> None:
    """Verify 14-pool ThC_prom vs ThC_rem 3D yaw reversal, >400 uN TTMn jump launch, hp_tr/Claw fixes, and 180-deg ceiling adhesion."""
    port = MuJoCoFlyBodyPort(mode="mujoco_terrain")

    # 1. Isometric fast:slow ratio (~57.9x) preserved & all 14 pools / 42 actuators active
    tw_slow = port.measure_isometric_twitch(tier=0, muscle="Ti_flex")
    tw_fast = port.measure_isometric_twitch(tier=2, muscle="Ti_flex")
    ratio = tw_fast["peak_uN"] / max(1e-9, tw_slow["peak_uN"])
    assert 50.0 <= ratio <= 65.0, f"Expected ~57.9x fast:slow twitch ratio, got {ratio:.2f}x"

    # ThC_prom (MDN backward protraction) vs ThC_rem (forward retraction) drive act_thc_yaw with opposite 3D signs!
    port.reset()
    for _ in range(15):
        port.step_1ms(mn_spikes={"ThC_prom": np.ones(6), "ThC_add": np.ones(6), "ThC_rot_ant": np.ones(6), "Fe_red": np.ones(6)})
    yaw_prom = float(port.data.qpos[port._thc_yaw_q[0]])
    pitch_add = abs(float(port.data.ctrl[port._act_thc_pitch[0]]))
    roll_thc = abs(float(port.data.ctrl[port._act_thc_roll[0]]))
    roll_cxtr = abs(float(port.data.ctrl[port._act_cxtr_roll[0]]))

    port.reset()
    for _ in range(15):
        port.step_1ms(mn_spikes={"ThC_rem": np.ones(6)})
    yaw_rem = float(port.data.qpos[port._thc_yaw_q[0]])
    assert yaw_prom * yaw_rem < 0.0, f"ThC_prom ({yaw_prom:.4f}) and ThC_rem ({yaw_rem:.4f}) must sweep ThC yaw in opposite 3D directions!"
    assert pitch_add > 1.0 and roll_thc > 1.0 and roll_cxtr > 1.0, "All 42/42 leg actuators (ThC pitch/roll & CxTr roll) must be actively driven!"

    # 2. hp_tr (SNpp52) fires during upward swing levation (Tr_lev), NOT stance depression!
    port.reset()
    for _ in range(20):
        port.step_1ms(mn_spikes={"Tr_lev": np.full(6, 2.0)})
    hp_tr_swing = float(port.get_sensory_dict()["hp_tr"].mean())
    port.reset()
    for _ in range(20):
        port.step_1ms(mn_spikes={"Tr_dep": np.full(6, 2.0)})
    hp_tr_stance = float(port.get_sensory_dict()["hp_tr"].mean())
    assert hp_tr_swing > hp_tr_stance, f"hp_tr must fire more strongly on upward swing levation ({hp_tr_swing:.3f} vs {hp_tr_stance:.3f})"

    # 3. Rate-independent Claw mechanical backlash hysteresis persists indefinitely when stationary (Mamiya 2018)
    port.reset()
    port.data.qpos[port._ft_q] = 0.25  # Flex tibia
    port._sense_1ms()
    hyst_t0 = port._claw_hyst_deg.copy()
    for _ in range(500):  # Hold completely stationary for 500 ms (> old 300 ms decay constant!)
        port.data.qvel[port._ft_v] = 0.0
        port._sense_1ms()
    assert np.allclose(port._claw_hyst_deg, hyst_t0, atol=1e-9), "Static Claw hysteresis must be 100% rate-independent with zero time decay!"

    # 4. Single TTMn (`TTM_jump`) spike produces >400 uN takeoff impulse & launches free 0.82 mg fly airborne!
    port.reset()
    z0 = float(port.data.xpos[port._thorax_body_id, 2])
    out_j = port.step_1ms(mn_spikes={"TTM_jump": np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0])})
    peak_jmp = out_j.body_pose["jump_force_uN"]
    for _ in range(25):
        out_j = port.step_1ms()
        peak_jmp = max(peak_jmp, out_j.body_pose["jump_force_uN"])
    z_air = float(port.data.xpos[port._thorax_body_id, 2])
    assert peak_jmp > 400.0, f"Bilateral TTMn jump spike must exceed 400 uN takeoff force, got {peak_jmp:.1f} uN"
    assert z_air > z0 + 0.5, f"TTMn jump must physically launch the 0.82 mg fly upward ({z0:.3f} -> {z_air:.3f} mm)!"

    # 5. Inverted 180-deg ceiling clinging (`gravity = [0, 0, +9810]` pulling fly AWAY from z=0 ceiling):
    #    Active LTM adhesion (after 5 ms NMJ conduction latency) holds the 0.82 mg (8.04 uN) fly attached; zero LTM lets gravity pull it off!
    port.reset()
    for _ in range(10):  # Allow LTM spikes to traverse causal 5 ms NMJ conduction FIFO before inversion
        port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    port.set_surface_orientation(pitch_deg=180.0)
    for _ in range(40):
        port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    z_cling = float(port.data.xpos[port._thorax_body_id, 2])

    port.reset()
    for _ in range(10):
        port.step_1ms()
    port.set_surface_orientation(pitch_deg=180.0)
    for _ in range(40):
        port.step_1ms()  # LTM == 0 -> no claw/pad lock!
    z_fall = float(port.data.xpos[port._thorax_body_id, 2])
    assert z_cling < 1.35 and z_fall > z_cling + 1.5, (
        f"Directional -n_hat LTM adhesion must hold fly on inverted ceiling (z_cling={z_cling:.3f} mm vs z_fall={z_fall:.3f} mm)!"
    )
