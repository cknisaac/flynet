"""Cycle 7 Whole-Organism Closed-Loop & 25 us SubMsHH Q10 / [K+]_o Depolarization-Block Tests."""
from __future__ import annotations

import numpy as np
import torch

from flynet import FlyNet


def test_v2_subms_hh_25us_ectotherm_q10_waveform_and_k_ext_depolarization_block() -> None:
    """Verify 25 us Para/Kv AP half-width narrows at 31 C vs 18 C and [K+]_o > 30 mM causes h_na inactivation block."""
    fly_cold = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        step_ms=1,
        enable_subms_hh=True,
        hh_substeps=40,
        enable_ephaptic=True,
    )
    fly_warm = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        step_ms=1,
        enable_subms_hh=True,
        hh_substeps=40,
        enable_ephaptic=True,
    )
    assert fly_cold.hh_solver is not None and fly_warm.hh_solver is not None

    fly_cold.engine.set_body_temperature_c(18.0)
    fly_warm.engine.set_body_temperature_c(31.0)
    dn_idx = fly_cold.engine.resolve_indices("DNp01")
    assert len(dn_idx) > 0

    # Deliver a 2 ms suprathreshold excitatory pulse on Giant Fiber DNp01 followed by 3 ms repolarization
    for step_i in range(5):
        if step_i < 2:
            fly_cold.engine.add_external_conductance(dn_idx, g_exc_nS=55.0)
            fly_warm.engine.add_external_conductance(dn_idx, g_exc_nS=55.0)
        fly_cold.hh_solver.step_1ms_with_substeps(fly_cold.engine)
        fly_warm.hh_solver.step_1ms_with_substeps(fly_warm.engine)

    hw_cold = float(fly_cold.hh_solver.last_ap_halfwidth_ms[dn_idx[0]].item())
    hw_warm = float(fly_warm.hh_solver.last_ap_halfwidth_ms[dn_idx[0]].item())
    assert hw_cold > 0.05 and hw_warm > 0.05
    assert hw_warm < hw_cold, f"Ectotherm Q10 at 31 C must narrow 25 us Para/Kv AP half-width vs 18 C ({hw_warm:.3f} vs {hw_cold:.3f} ms)"

    # Pathological extracellular [K+]_o = 34 mM (heat coma spreading depolarization) shifts E_K -> depolarizes SIZ & inactivates Para h_na!
    fly_warm.engine.k_ext_neuron_mM.fill_(34.0)
    for _ in range(15):
        fly_warm.hh_solver.step_1ms_with_substeps(fly_warm.engine)
    spiking_mask = fly_warm.engine.is_spiking_bool.squeeze(1)
    mean_h_na = float(fly_warm.hh_solver.h_na.squeeze(1)[spiking_mask].mean().item())
    mean_vs = float(fly_warm.engine.v_siz_mV[spiking_mask].mean().item())
    assert mean_vs > -40.0 and mean_h_na < 0.45, (
        f"[K+]_o = 34 mM must shift E_K and drive Para h_na depolarization block (V_siz={mean_vs:.1f} mV, h_na={mean_h_na:.3f})"
    )


def test_v2_whole_organism_multimodal_closed_loop_stability() -> None:
    """Verify full v2.0 closed-loop organism stepping with stereo odor, color vision, wind, taste, 57-DOF body, and sleep."""
    fly = FlyNet(preset="lite_6k", body="mujoco_terrain", device="cpu", step_ms=5, plasticity=True)
    rgb = np.zeros((32, 64, 3), dtype=np.uint8)
    rgb[:, 38:52, 2] = 240  # Blue/UV bar on right visual hemifield
    audio = 0.4 * np.sin(2.0 * np.pi * 167.0 * np.arange(80, dtype=np.float32) / 16000.0)

    for _ in range(6):
        res = fly.step(
            vision=rgb,
            audio=audio,
            odor=({"apple_cider_vinegar": 0.4}, {"apple_cider_vinegar": 0.9}),
            wind_vec=(0.2, 0.05, 0.0),
            temperature_c=25.0,
            humidity_rel=0.60,
            sugar=0.8,
            caloric_density=1.0,
            amino_acid=0.4,
            salt_mM=50.0,
        )
        assert np.isfinite(res.forward) and np.isfinite(res.turn)
        assert np.all(np.isfinite(res.motor.body_pose["all_57_joint_angles_rad"]))

    tel_sleep = fly.sleep(seconds=0.05)
    assert np.isfinite(tel_sleep.mean_atp) and tel_sleep.sleep_pressure >= 0.0
