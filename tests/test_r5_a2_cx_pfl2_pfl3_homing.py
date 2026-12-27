"""CX `PFL3`/`PFL2` goal-heading steering, `PFNd/v -> hDeltaB` velocity integration & sucrose homing tests.

Covers the four `B22` in-vivo validation sub-metrics plus zero-drift & checkpoint invariants:
  - B22a: `PFL3_L/R -> LAL010 -> DNa02` sinusoidal goal-heading steering (`R^2 >= 0.90 / 0.88 / 0.88`).
  - B22b: `PFL2` 180-deg anti-goal peak (`>= 8.0x`), `DNa03 >= 40 Hz`, forward brake `[25%, 70%]`,
          and high-gain turn boost (`|turn|(+-150) / |turn|(+-30) >= 1.25x`).
  - B22c: `PFNd/PFNv -> hDeltaB` 16-combo world-centric travel direction (`MAE <= 20 deg`, `max <= 35 deg`, `str >= 0.35`).
  - B22d: Sucrose-drop path-integration re-zeroing (`home_vec_xy -> 0`), closed-loop `FlyArena3D` homing return
          (`min_dist <= 5.5 mm`, `>= 60%` return from `14.14 mm`, `d_home < 0.35 * d_ctrl`), and strict `0.0` no-goal drift.
  - Additive pickle-free `.npz` checkpoint `0.0`-drift roundtrip, legacy v1.2-v1.4 backward compatibility, and CUDA safety.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.pan_cns_plasticity import PanCNSPlasticity
from flynet.data.loader import CACHE_SCHEMA_VERSION
from flynet.outputs.dn_direct import DirectDNNeuralInterfacePort
from flynet.worlds.arena_3d import Arena3DConfig, FlyArena3D, FlyPose3D


def _ang_err_deg(a_rad: float, b_rad: float) -> float:
    return abs(math.degrees(math.atan2(math.sin(a_rad - b_rad), math.cos(a_rad - b_rad))))


def _r2_against_sin(angles_deg: list[int], values: list[float]) -> tuple[float, float]:
    x = np.sin(np.radians(angles_deg))
    y = np.asarray(values, dtype=np.float64)
    slope = float(np.dot(x, y) / max(float(np.dot(x, x)), 1e-12))
    ss_res = float(np.sum((y - slope * x) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12), slope


@pytest.fixture(scope="module")
def lite_engine() -> MaleCNSEngine:
    return MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)


def test_cx_circuit_resolution_and_pb_fb_alignment_calibration(lite_engine: MaleCNSEngine) -> None:
    """Verify zero-cache-rebuild CX/LAL/DN discovery and auto-calibrated +10.54 deg PB-FB alignment."""
    assert CACHE_SCHEMA_VERSION == 4
    pan = PanCNSPlasticity(lite_engine, dt_ms=1.0, update_interval_ms=5)

    assert pan.pfl3_l.numel() == 12
    assert pan.pfl3_r.numel() == 12
    assert pan.pfl2_global_i.numel() == 12
    assert pan.lal010_l.numel() == 1 and pan.lal010_r.numel() == 1
    assert pan.lal121_l.numel() == 1 and pan.lal121_r.numel() == 1
    assert pan.lal126_l.numel() == 2 and pan.lal126_r.numel() == 2
    assert pan.dna02_l.numel() == 1 and pan.dna02_r.numel() == 1
    assert pan.dna01_l.numel() == 1 and pan.dna01_r.numel() == 1
    assert pan.dnb01_l.numel() == 1 and pan.dnb01_r.numel() == 1
    assert pan.dna03_global_i.numel() == 2
    assert pan.dn_forward_global_i.numel() == 12
    assert pan.pfnd_l.numel() == 20 and pan.pfnd_r.numel() == 20
    assert pan.pfnv_l.numel() == 10 and pan.pfnv_r.numel() == 10
    assert pan.hdeltab_global_i.numel() == 19

    align_deg = math.degrees(pan.pfl_pb_fb_align_rad)
    assert 9.5 <= align_deg <= 11.5, f"Expected PB-FB alignment offset ~+10.54 deg, got {align_deg:+.2f} deg"


def test_b22a_b22b_pfl3_sinusoidal_steering_and_pfl2_antigoal_brake(lite_engine: MaleCNSEngine) -> None:
    """B22a + B22b: 12-angle FC2 goal sweep verifying PFL3->LAL010->DNa02 steering & PFL2 anti-goal brake/boost."""
    eng = lite_engine
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)
    dn_port = DirectDNNeuralInterfacePort(engine=eng)
    dn_fwd = pan.dn_forward_global_i

    angles_deg = list(range(-180, 180, 30))
    pfl3_diff: list[float] = []
    lal_diff: list[float] = []
    dna02_diff: list[float] = []
    pfl2_rates: list[float] = []
    dna03_rates: list[float] = []
    turns: list[float] = []
    fwds: list[float] = []

    for d_deg in angles_deg:
        eng.reset_state(seed=42)
        pan.reset_state(reset_weights=True)
        dn_port.reset()
        th_g = math.radians(d_deg)
        fc2_proj = (math.cos(th_g) * pan.fc2_cos + math.sin(th_g) * pan.fc2_sin).clamp_min(0.0)

        sp_p3l = sp_p3r = sp_p2 = sp_d2l = sp_d2r = sp_d3 = sp_ll = sp_lr = 0.0
        t_acc = f_acc = 0.0
        n_win = 0
        for k in range(250):
            eng.add_external_conductance(dn_fwd, g_exc_nS=3.0)
            eng.add_external_conductance(pan.fc2_global_i, g_exc_nS=4.5 * fc2_proj)
            pan.step_1ms(eng, visual_contrast=0.95, visual_landmark_rad=0.0, return_metrics=False)
            sp = eng.step_1ms()
            m_out = dn_port.step_1ms(sp, engine=eng)
            if k >= 100:
                sp_p3l += float(sp[pan.pfl3_l].mean().item())
                sp_p3r += float(sp[pan.pfl3_r].mean().item())
                sp_p2 += float(sp[pan.pfl2_global_i].mean().item())
                sp_d2l += float(sp[pan.dna02_l].mean().item())
                sp_d2r += float(sp[pan.dna02_r].mean().item())
                sp_d3 += float(sp[pan.dna03_global_i].mean().item())
                sp_ll += float(sp[pan.lal010_l].mean().item())
                sp_lr += float(sp[pan.lal010_r].mean().item())
                t_acc += float(m_out.turn)
                f_acc += float(m_out.forward)
                n_win += 1

        dt_s = n_win * 1e-3
        pfl3_diff.append((sp_p3l - sp_p3r) / dt_s)
        lal_diff.append((sp_lr - sp_ll) / dt_s)
        dna02_diff.append((sp_d2r - sp_d2l) / dt_s)
        pfl2_rates.append(sp_p2 / dt_s)
        dna03_rates.append(sp_d3 / dt_s)
        turns.append(t_acc / n_win)
        fwds.append(f_acc / n_win)

    # B22a assertions
    r2_pfl3, slope_pfl3 = _r2_against_sin(angles_deg, pfl3_diff)
    r2_dna02, slope_dna02 = _r2_against_sin(angles_deg, dna02_diff)
    r2_turn, slope_turn = _r2_against_sin(angles_deg, turns)
    i_p90 = angles_deg.index(90)
    i_m90 = angles_deg.index(-90)

    assert r2_pfl3 >= 0.90 and slope_pfl3 > 0.0, f"B22a PFL3 R^2={r2_pfl3:.4f}, slope={slope_pfl3:+.2f}"
    assert r2_dna02 >= 0.88 and slope_dna02 > 0.0, f"B22a DNa02 R^2={r2_dna02:.4f}, slope={slope_dna02:+.2f}"
    assert r2_turn >= 0.88 and slope_turn > 0.0, f"B22a turn R^2={r2_turn:.4f}, slope={slope_turn:+.3f}"
    assert lal_diff[i_p90] > 15.0 and lal_diff[i_m90] < -15.0, (
        f"LAL010 contralateral relay must match steering sign at +-90 deg: {lal_diff[i_p90]:+.1f} vs {lal_diff[i_m90]:+.1f} Hz"
    )
    assert turns[i_p90] > 0.35 and turns[i_m90] < -0.35, (
        f"MotorOutput.turn must have strong opposite signs at +-90 deg: {turns[i_p90]:+.3f} vs {turns[i_m90]:+.3f}"
    )

    # B22b assertions
    i0 = angles_deg.index(0)
    i180 = angles_deg.index(-180)
    i30p, i30m = angles_deg.index(30), angles_deg.index(-30)
    i150p, i150m = angles_deg.index(150), angles_deg.index(-150)

    pfl2_ratio = pfl2_rates[i180] / max(pfl2_rates[i0], 0.1)
    dna03_anti = dna03_rates[i180]
    fwd_drop_pct = 100.0 * (1.0 - fwds[i180] / max(fwds[i0], 1e-6))
    boost_pos = abs(turns[i150p]) / max(abs(turns[i30p]), 1e-6)
    boost_neg = abs(turns[i150m]) / max(abs(turns[i30m]), 1e-6)

    assert pfl2_ratio >= 8.0, f"B22b PFL2(180)/PFL2(0) must be >= 8.0x, got {pfl2_ratio:.2f}x"
    assert dna03_anti >= 40.0, f"B22b DNa03(180) must be >= 40 Hz, got {dna03_anti:.1f} Hz"
    assert 25.0 <= fwd_drop_pct <= 70.0, f"B22b forward slowdown must be in [25%, 70%], got {fwd_drop_pct:.1f}%"
    assert boost_pos >= 1.25 and boost_neg >= 1.25, (
        f"B22b turn-gain boost (+-150/+-30) must be >= 1.25x, got +{boost_pos:.2f}x / -{boost_neg:.2f}x"
    )


def test_b22c_pfnd_pfnv_hdeltab_world_centric_travel_vector(lite_engine: MaleCNSEngine) -> None:
    """B22c: 4 headings x 4 body velocities -> hDeltaB world-centric travel vector (MAE <= 20 deg, str >= 0.35)."""
    eng = lite_engine
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)

    errs: list[float] = []
    strs: list[float] = []
    for hd_deg in (0, 90, 180, -90):
        hd_rad = math.radians(hd_deg)
        for vf, vl in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)):
            eng.reset_state(seed=42)
            pan.reset_state(reset_weights=True)
            for _ in range(200):
                pan.step_1ms(
                    eng,
                    visual_contrast=0.95,
                    visual_landmark_rad=hd_rad,
                    v_fwd=vf,
                    v_lat=vl,
                    return_metrics=False,
                )
                eng.step_1ms()
            epg_rad, _ = eng.compute_cx_compass()
            tr_rad, tr_str = pan.compute_hdeltab_travel_heading(eng)
            true_world_rad = epg_rad - math.atan2(vl, vf)
            errs.append(_ang_err_deg(tr_rad, true_world_rad))
            strs.append(tr_str)

    mae_deg = float(np.mean(errs))
    max_err_deg = float(np.max(errs))
    mean_str = float(np.mean(strs))

    assert mae_deg <= 20.0, f"B22c hDeltaB MAE must be <= 20.0 deg, got {mae_deg:.2f} deg"
    assert max_err_deg <= 35.0, f"B22c hDeltaB max_err must be <= 35.0 deg, got {max_err_deg:.2f} deg"
    assert mean_str >= 0.35, f"B22c hDeltaB mean strength must be >= 0.35, got {mean_str:.3f}"


def test_b22d_sucrose_rezeroing_closed_loop_homing_and_zero_no_goal_drift(lite_engine: MaleCNSEngine) -> None:
    """B22d: Sucrose re-zeroing + closed-loop FlyArena3D homing return (>= 60%) vs control + exact 0.0 no-goal drift."""
    eng = lite_engine
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)

    def _run_episode(*, tasted_sucrose: bool) -> tuple[float, float, float, float, float]:
        eng.reset_state(seed=42)
        pan.reset_state(reset_weights=True)
        dn_port = DirectDNNeuralInterfacePort(engine=eng)
        arena = FlyArena3D(
            Arena3DConfig(radius_mm=60.0, sky_pol_degree=0.85, sun_azimuth_rad=0.0, dt_ms=1.0, seed=42)
        )
        pose = FlyPose3D(x_mm=0.0, y_mm=0.0, yaw_rad=0.0)
        dn_fwd = pan.dn_forward_global_i

        # Seed stale non-zero home vector before sucrose drop at origin (0, 0)
        pan.home_vec_xy[0] = 0.80
        pan.home_vec_xy[1] = -0.60
        for _ in range(120):
            pol = arena.sky_pol_angle_for_pose(pose)
            pan.step_1ms(
                eng,
                sky_pol_degree=0.85,
                sky_pol_angle_rad=pol,
                sugar_input=1.0 if tasted_sucrose else 0.0,
                return_metrics=False,
            )
            eng.step_1ms()
        h_after_sugar = float(pan.home_vec_xy.norm().item())
        mem_after_sugar = pan.pi_food_memory
        if not tasted_sucrose:
            pan.home_vec_xy.zero_()

        # Outbound 14.14 mm L-shaped path: (0,0) -> (10,0) -> (10,10) facing North (+pi/2)
        for _ in range(400):
            pol = arena.sky_pol_angle_for_pose(pose)
            pan.step_1ms(eng, sky_pol_degree=0.85, sky_pol_angle_rad=pol, v_fwd=1.0, v_lat=0.0, return_metrics=False)
            eng.step_1ms()
            pose.x_mm += 0.025
        pose.yaw_rad = math.pi / 2.0
        for _ in range(100):
            pol = arena.sky_pol_angle_for_pose(pose)
            pan.step_1ms(eng, sky_pol_degree=0.85, sky_pol_angle_rad=pol, return_metrics=False)
            eng.step_1ms()
        for _ in range(400):
            pol = arena.sky_pol_angle_for_pose(pose)
            pan.step_1ms(eng, sky_pol_degree=0.85, sky_pol_angle_rad=pol, v_fwd=1.0, v_lat=0.0, return_metrics=False)
            eng.step_1ms()
            pose.y_mm += 0.025

        start_dist = math.hypot(pose.x_mm, pose.y_mm)
        dn_port.reset()
        min_dist = start_dist
        v_fwd_prev = 0.0
        v_lat_prev = 0.0
        for _ in range(1600):
            pol = arena.sky_pol_angle_for_pose(pose)
            eng.add_external_conductance(dn_fwd, g_exc_nS=3.0)
            pan.step_1ms(
                eng,
                sky_pol_degree=0.85,
                sky_pol_angle_rad=pol,
                v_fwd=v_fwd_prev,
                v_lat=v_lat_prev,
                return_metrics=False,
            )
            sp = eng.step_1ms()
            m_out = dn_port.step_1ms(sp, engine=eng)
            pose = arena.integrate_pose(pose, m_out, dt_ms=1.0)
            v_fwd_prev = float(np.clip(m_out.forward, -1.5, 1.5))
            v_lat_prev = float(np.clip(-m_out.lateral, -1.5, 1.5))
            d_now = math.hypot(pose.x_mm, pose.y_mm)
            if d_now < min_dist:
                min_dist = d_now
        end_dist = math.hypot(pose.x_mm, pose.y_mm)
        return start_dist, min_dist, end_dist, h_after_sugar, mem_after_sugar

    start_h, min_h, end_h, h_sug, mem_sug = _run_episode(tasted_sucrose=True)
    _, _, end_ctrl, _, mem_ctrl = _run_episode(tasted_sucrose=False)

    assert h_sug < 0.02, f"Sucrose drop must re-zero home_vec_xy rapidly, got norm={h_sug:.4f}"
    assert mem_sug > 0.95 and mem_ctrl == 0.0, f"Expected food memory >0.95 vs 0.0, got {mem_sug:.3f} vs {mem_ctrl:.3f}"
    assert start_h == pytest.approx(14.142, abs=0.05)
    assert min_h <= 5.5, f"B22d homing min_dist must be <= 5.5 mm (>=60% return from 14.14 mm), got {min_h:.2f} mm"
    assert min_h < 0.35 * end_ctrl, (
        f"B22d homing must strongly beat homing-off control (min_h={min_h:.2f} mm vs ctrl={end_ctrl:.2f} mm)"
    )

    # Strict 0.0 no-goal drift check: full PFL3/PFL2 steering vs zeroed PFL gains when no FC2 goal is active
    pan_full = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)
    pan_zero = PanCNSPlasticity(
        eng,
        dt_ms=1.0,
        update_interval_ms=5,
        pfl3_coinc_gain_ns=0.0,
        pfl2_coinc_gain_ns=0.0,
        pfl3_lal_gain_ns=0.0,
        pfl3_steer_gain_ns=0.0,
        pfl3_contra_glucl_ns=0.0,
        pfl2_dna03_gain_ns=0.0,
        pfl2_fwd_brake_ns=0.0,
    )
    dn_fwd = pan_full.dn_forward_global_i

    def _run_no_goal(pan_inst: PanCNSPlasticity) -> tuple[torch.Tensor, torch.Tensor]:
        eng.reset_state(seed=42)
        pan_inst.reset_state(reset_weights=True)
        sp_acc = torch.zeros(eng.num_neurons, dtype=torch.float32)
        for _ in range(150):
            eng.add_external_conductance(dn_fwd, g_exc_nS=3.0)
            pan_inst.step_1ms(
                eng,
                visual_contrast=0.9,
                visual_landmark_rad=0.0,
                v_fwd=0.8,
                v_lat=0.0,
                sugar_input=0.0,
                homing_gate=0.0,
                return_metrics=False,
            )
            sp_acc.add_(eng.step_1ms())
        return eng.v_dend_mV.detach().clone(), sp_acc

    vd_a, sp_a = _run_no_goal(pan_full)
    vd_b, sp_b = _run_no_goal(pan_zero)
    assert float((vd_a - vd_b).abs().max().item()) == 0.0, "No-goal voltage drift must be strictly 0.0!"
    assert float((sp_a - sp_b).abs().max().item()) == 0.0, "No-goal spike drift must be strictly 0.0!"
    assert pan_full.pi_food_memory == 0.0 and not pan_full.pi_homing_active


def test_npz_checkpoint_zero_drift_legacy_compat_and_cuda_safety(
    lite_engine: MaleCNSEngine,
    tmp_path: Path,
) -> None:
    """Verify pickle-free `.npz` 0.0-drift roundtrip, v1.2-v1.4 legacy compat, and CUDA zero-sync execution."""
    eng = lite_engine
    eng.reset_state(seed=42)
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)

    # Populate pfl_rates_3, pi_food_state, and home_vec_xy via live dynamics
    fc2_proj = (pan.fc2_sin).clamp_min(0.0)
    for k in range(120):
        eng.add_external_conductance(pan.fc2_global_i, g_exc_nS=4.5 * fc2_proj)
        pan.step_1ms(
            eng,
            visual_contrast=0.95,
            visual_landmark_rad=0.0,
            v_fwd=0.8,
            v_lat=0.0,
            sugar_input=1.0 if k < 40 else 0.0,
            return_metrics=False,
        )
        eng.step_1ms()

    sd = pan.state_dict()
    assert "pfl_rates_3" in sd and tuple(sd["pfl_rates_3"].shape) == (3,)
    assert "pi_food_state" in sd and tuple(sd["pi_food_state"].shape) == (2,)
    assert float(sd["pfl_rates_3"].abs().max().item()) > 0.0
    assert float(sd["pi_food_state"][0].item()) > 0.5

    ref_pfl = pan.pfl_rates_3.detach().clone()
    ref_food = pan.pi_food_state.detach().clone()
    ref_home = pan.home_vec_xy.detach().clone()

    npz_path = tmp_path / "cx_pfl_homing_ckpt.npz"
    np.savez(npz_path, **{f"pan_p__{k}": v.numpy() for k, v in sd.items()})

    pan.reset_state(reset_weights=True)
    assert float(pan.pfl_rates_3.abs().max().item()) == 0.0
    assert float(pan.pi_food_state.abs().max().item()) == 0.0

    with np.load(npz_path, allow_pickle=False) as loaded:
        restored = {k[len("pan_p__") :]: torch.from_numpy(loaded[k]) for k in loaded.files if k.startswith("pan_p__")}
    pan.load_state_dict(restored)

    assert float((pan.pfl_rates_3 - ref_pfl).abs().max().item()) == 0.0
    assert float((pan.pi_food_state - ref_food).abs().max().item()) == 0.0
    assert float((pan.home_vec_xy - ref_home).abs().max().item()) == 0.0

    # Legacy v1.2-v1.4 checkpoint compatibility (missing `pfl_rates_3` and `pi_food_state` -> clean 0.0 defaults)
    legacy_sd = {k: v for k, v in sd.items() if k not in ("pfl_rates_3", "pi_food_state")}
    pan.load_state_dict(legacy_sd)
    assert float(pan.pfl_rates_3.abs().max().item()) == 0.0
    assert float(pan.pi_food_state.abs().max().item()) == 0.0

    # CUDA execution & finite-state parity check
    if torch.cuda.is_available():
        eng_cu = MaleCNSEngine(preset="lite_6k", device="cuda", enable_ou_noise=False, seed=42)
        pan_cu = PanCNSPlasticity(eng_cu, dt_ms=1.0, update_interval_ms=5)
        proj_cu = pan_cu.fc2_sin.clamp_min(0.0)
        for k in range(25):
            eng_cu.add_external_conductance(pan_cu.fc2_global_i, g_exc_nS=4.5 * proj_cu)
            pan_cu.step_1ms(
                eng_cu,
                visual_contrast=0.95,
                visual_landmark_rad=0.0,
                v_fwd=0.8,
                v_lat=-0.2,
                sugar_input=1.0 if k < 5 else 0.0,
                return_metrics=False,
            )
            eng_cu.step_1ms()
        torch.cuda.synchronize()
        assert torch.isfinite(pan_cu.pfl_rates_3).all()
        assert torch.isfinite(pan_cu.pi_food_state).all()
        assert torch.isfinite(pan_cu.home_vec_xy).all()
        del pan_cu, eng_cu
        torch.cuda.empty_cache()
