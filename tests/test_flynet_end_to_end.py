"""End-to-end verification suite for standalone FlyNet v1.0 + Bucket-1 Biophysics Upgrades."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from flynet import FlyGymAdapter, FlyNet, list_presets


def test_presets_and_full_sdk_end_to_end() -> None:
    presets = list_presets()
    assert set(presets.keys()) == {"full_malecns", "fast_75k", "lite_6k"}

    # 1. Verify all 4 swappable bodies (including 57-DOF articulated MuJoCo fly) + custom channel
    for body_mode in ("mujoco_treadmill", "mujoco_terrain", "vnc_motor", "dn_direct"):
        fly = FlyNet(preset="lite_6k", body=body_mode, device="cpu", step_ms=5, plasticity=True)
        assert fly.num_neurons > 5000
        if body_mode in ("mujoco_treadmill", "mujoco_terrain"):
            audit = fly.body_port.mass_audit()
            assert audit["total_dofs"] == 57 and abs(audit["total_fly_mg"] - 0.82) < 1e-4

        fly.register_output_channel("gf_jump", query="DNp01", gain=1.2)
        fly.opto.record("epg_probe", "EPG")

        rgb = np.zeros((32, 64, 3), dtype=np.uint8)
        rgb[:, 40:52, 1] = 240
        audio = 0.5 * np.sin(2.0 * np.pi * 167.0 * np.arange(80, dtype=np.float32) / 16000.0)

        res = fly.step(
            vision=rgb,
            audio=audio,
            odor={"apple_cider_vinegar": 0.9},
            wind_vec=(0.2, -0.05),
            sugar=1.0,
        )
        assert np.isfinite(res.forward) and np.isfinite(res.turn)
        assert "gf_jump" in res.motor.custom_channels
        assert "epg_probe" in res.telemetry.recorded_traces
        assert 0.15 <= res.telemetry.mean_atp <= 1.01
        assert res.telemetry.max_k_ext_mM >= 4.49

    # 2. Natural sensory RL + Pan-CNS Plasticity + Glia/Sleep + DPM/Orb2 + 0.0 checkpoint drift
    fly_rl = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", step_ms=5, plasticity=True)
    assert fly_rl.pan_plasticity is not None and fly_rl.glia is not None
    w_before = fly_rl.mb.edge_w.detach().clone()
    for _ in range(12):
        fly_rl.step(odor={"apple_cider_vinegar": 0.9}, sugar=1.0)
    w_after = fly_rl.mb.edge_w.detach().clone()
    assert float((w_after - w_before).abs().max().item()) > 1e-4, "Natural sugar RL must modify KC->MBON weights"

    sleep_tel = fly_rl.sleep(seconds=0.25)
    assert sleep_tel.dpm_5ht_level > 0.01
    assert sleep_tel.orb2_ltm_mean > 0.0

    fly_rl.freeze_plasticity(True)
    w_frozen = fly_rl.mb.edge_w.detach().clone()
    fly_rl.step(odor={"benzaldehyde": 0.9}, bitter=1.0)
    assert float((fly_rl.mb.edge_w - w_frozen).abs().max().item()) == 0.0

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "fly_ckpt.npz"
        fly_rl.save(ckpt)
        vd_saved = fly_rl.engine.v_dend_mV.detach().clone()
        orb_saved = fly_rl.mb.edge_orb2.detach().clone()
        atp_saved = fly_rl.glia.mean_atp
        fly_rl.reset()
        fly_rl.load(ckpt)
        assert float((fly_rl.engine.v_dend_mV - vd_saved).abs().max().item()) == 0.0
        assert float((fly_rl.mb.edge_orb2 - orb_saved).abs().max().item()) == 0.0
        assert abs(fly_rl.glia.mean_atp - atp_saved) < 1e-6

    # 3. Verify 25 µs Para Na+ Hodgkin-Huxley + Ephaptic Mode via top-level FlyNet flag
    fly_hh = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        step_ms=2,
        enable_subms_hh=True,
        hh_substeps=40,
        enable_ephaptic=True,
    )
    assert fly_hh.hh_solver is not None and abs(fly_hh.hh_solver.dt_sub_ms - 0.025) < 1e-9
    r_hh = fly_hh.step(odor={"ethyl_butyrate": 0.9})
    assert np.isfinite(r_hh.turn)

    # 4. Verify fast_75k and full_malecns (164,587 intact MaleCNS w/ native 4,109 R1-R8 -> 89k optic lobe!)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fly_75k = FlyNet(preset="fast_75k", body="vnc_motor", device=dev, step_ms=5)
    assert fly_75k.num_neurons == 71_094
    r75 = fly_75k.step(vision=np.full((32, 64, 3), 180, dtype=np.uint8), bitter=0.8)
    assert np.isfinite(r75.turn)

    fly_full = FlyNet(preset="full_malecns", body="mujoco_treadmill", device=dev, step_ms=5)
    assert fly_full.num_neurons == 164_587
    bright_frame = np.zeros((32, 96, 3), dtype=np.uint8)
    bright_frame[:, 60:75, :] = 250
    r_full = fly_full.step(vision=bright_frame, sugar=0.5)
    assert np.isfinite(r_full.forward) and np.isfinite(r_full.turn)
    assert fly_full.vision_port._routing_mode == "r18", "full_malecns must route straight to native R1-R8 photoreceptors!"
    assert "head_angles_rad" in r_full.motor.body_pose and "haltere_coriolis_uN" in r_full.motor.body_pose

    # 5. Verify FlyGymAdapter
    adapter = FlyGymAdapter(fly_rl)
    act, step_res = adapter.act(bright_frame, reward=1.0)
    assert act.shape == (3,) and step_res.telemetry.sim_time_ms > 0.0
    print("ALL STANDALONE FLYNET V1.0 + BUCKET-1 UPGRADE TESTS PASSED!")


if __name__ == "__main__":
    test_presets_and_full_sdk_end_to_end()
