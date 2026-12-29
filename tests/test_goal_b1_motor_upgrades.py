"""Unit & checkpoint-drift tests for 6-Hour Goal Run Block 1 motor upgrades."""
from __future__ import annotations

import numpy as np
import torch

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort
from flynet.outputs.vnc_motor import HeadlessVNCMotorPort


def test_vnc_motor_block1_upgrades_and_zero_drift() -> None:
    eng = MaleCNSEngine(preset="lite_6k", device="cpu")
    vnc = HeadlessVNCMotorPort(engine=eng, dt_ms=1.0)

    # 1. Angle-dependent r_ft(theta): extreme flexion reduces force vs neutral
    sp_flx = np.zeros((6, 12, 3), dtype=np.float32)
    sp_flx[:, 2, :] = 1.0  # Ti_flex
    vnc._q_ft[:] = 0.0
    vnc.activation[:, 2, :] = 0.8
    vnc._step_hill_muscles(np.zeros((6, 12, 3)), oa=0.0)
    f_neutral = float(vnc.muscle_force_uN[0, 2])
    vnc._q_ft[:] = 1.15
    vnc.activation[:, 2, :] = 0.8
    vnc._step_hill_muscles(np.zeros((6, 12, 3)), oa=0.0)
    f_bent = float(vnc.muscle_force_uN[0, 2])
    assert f_bent < f_neutral * 0.85, f"Expected r_ft(theta) drop: neutral={f_neutral}, bent={f_bent}"

    # 2. Retrograde NMJ PHP rises under sustained GluRIIA depression and stays bounded
    vnc.reset()
    for _ in range(500):
        vnc.des_iia[:, 2, :] = 0.40
        vnc._step_hill_muscles(np.zeros((6, 12, 3)), oa=0.0)
    assert float(vnc.php_gain[0, 2]) > 1.002, f"Expected PHP rise, got {vnc.php_gain[0, 2]}"
    assert np.all((vnc.php_gain >= 0.85) & (vnc.php_gain <= 1.40))

    # 3. Hair-plate joint limiters engage unidirectionally at q_thc_p>0.45 and -q_cxtr>0.55 (upward levation)
    vnc._q_thc_p[:] = 0.70
    vnc._q_cxtr[:] = -0.80
    vnc._update_virtual_proprioception()
    assert float(vnc._hair_plate_6x2[0, 0]) > 0.5
    assert float(vnc._hair_plate_6x2[0, 1]) > 0.5
    assert float(vnc.g_mech_6x10[0, 5]) <= 1.75 and float(vnc.g_mech_6x10[0, 6]) <= 1.75
    assert vnc._cs_strain_dir_vec_6x2.shape == (6, 2)

    # 4. Exact 0.0 checkpoint roundtrip + legacy load compatibility (keys stripped)
    sd = vnc.state_dict_numpy()
    vnc_ref = HeadlessVNCMotorPort(engine=eng, dt_ms=1.0)
    vnc_ref.load_state_dict_numpy(sd)
    assert np.max(np.abs(vnc_ref.php_gain - vnc.php_gain)) == 0.0
    assert np.max(np.abs(vnc_ref._hair_plate_6x2 - vnc._hair_plate_6x2)) == 0.0
    assert np.max(np.abs(vnc_ref._cs_strain_dir_vec_6x2 - vnc._cs_strain_dir_vec_6x2)) == 0.0

    # Legacy checkpoint without new keys loads cleanly with neutral defaults
    sd_legacy = {k: v for k, v in sd.items() if k not in ("php_gain", "hair_plate_6x2", "cs_strain_dir_vec_6x2")}
    vnc_leg = HeadlessVNCMotorPort(engine=eng, dt_ms=1.0)
    vnc_leg.load_state_dict_numpy(sd_legacy)
    assert np.all(vnc_leg.php_gain == 1.0)


def test_mujoco_body_block1_upgrades_and_zero_drift() -> None:
    eng = MaleCNSEngine(preset="lite_6k", device="cpu")
    body = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_treadmill")

    # Resilin torque engages strictly beyond |q_ft| > 0.70 rad
    body.data.qpos[body._ft_q] = 0.0
    body._apply_passive_cuticular_recoil()
    t0 = body.data.qfrc_applied[body._ft_v].copy()
    body.data.qpos[body._ft_q] = 1.05
    body._apply_passive_cuticular_recoil()
    t1 = body.data.qfrc_applied[body._ft_v].copy()
    assert np.all(t1 < t0 - 0.1), f"Expected negative resilin restoring torque at +1.05 rad: {t0[0]} -> {t1[0]}"

    # Run a few steps, verify body_pose keys and 0.0 checkpoint roundtrip
    body.reset()
    sp = torch.zeros(eng.n_neurons, dtype=torch.bool)
    for _ in range(5):
        out = body.step_1ms(sp, engine=eng, inject_proprioception=False)
    for k in ("cs_strain_dir_vec_6x2", "hair_plate_6x2", "nmj_php_gain_6x12"):
        assert k in out.body_pose, f"Missing {k} in body_pose"

    sd = body.state_dict_numpy()
    body.des_iia[:] = 0.5
    body.php_gain[:] = 1.23
    body_b = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_treadmill")
    body_b.load_state_dict_numpy(sd)
    assert np.max(np.abs(body_b.php_gain - np.asarray(sd["php_gain"]))) == 0.0
    assert np.max(np.abs(body_b._cs_strain_dir_vec_6x2 - np.asarray(sd["cs_strain_dir_vec_6x2"]))) == 0.0
    assert np.max(np.abs(body_b._hair_plate_6x2 - np.asarray(sd["hair_plate_6x2"]))) == 0.0

    # Continue both from identical checkpoint for 5 steps -> exact 0.0 drift
    body.load_state_dict_numpy(sd)
    for _ in range(5):
        o1 = body.step_1ms(sp, engine=eng, inject_proprioception=False)
        o2 = body_b.step_1ms(sp, engine=eng, inject_proprioception=False)
    assert o1.leg_physiology["T1_L"].ti_flex_force_uN == o2.leg_physiology["T1_L"].ti_flex_force_uN
