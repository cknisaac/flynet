"""Phase 2 (v1.5.1) regression tests: continuous LegPhysiology API, zero switch logic in src/flynet/,
S/I/F force ordering, unilateral T1_L DN selectivity + ablation, and 0.0 checkpoint drift.
"""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import numpy as np

from flynet import FlyNet, LegPhysiology
from flynet.data.loader import LEG_NAMES_6


def test_p2_no_switch_or_keyboard_logic_in_engine() -> None:
    """Ensure virtual switch thresholds, key bindings, or game logic never leak into src/flynet/."""
    src_root = Path(__file__).resolve().parent.parent / "src" / "flynet"
    forbidden = re.compile(r"\b(HysteresisSwitch|switch_fixture|keydown|keyup|virtual_switch|keyboard_key)\b", re.IGNORECASE)
    hits = []
    for py_file in src_root.rglob("*.py"):
        txt = py_file.read_text(encoding="utf-8")
        if forbidden.search(txt):
            hits.append(str(py_file.relative_to(src_root)))
    assert hits == [], f"Forbidden switch/keyboard symbols found in src/flynet: {hits}"


def test_p2_leg_physiology_schema_and_zero_drift() -> None:
    """Verify LegPhysiology continuous outputs on MuJoCo and headless VNC + exact 0.0 CPU drift."""
    for body_mode in ("mujoco_treadmill", "mujoco_terrain", "vnc_motor"):
        fly = FlyNet(preset="lite_6k", body=body_mode, device="cpu", seed=13, step_ms=5)
        res = fly.step(step_ms=5)
        assert set(res.motor.leg_physiology.keys()) == set(LEG_NAMES_6)
        lp = res.motor.leg_physiology["T1_L"]
        assert isinstance(lp, LegPhysiology) and lp.leg_name == "T1_L"
        for field_val in (
            lp.ft_angle_rad, lp.ft_vel_rad_s, lp.ti_flex_force_uN, lp.ti_ext_force_uN,
            lp.net_ft_torque_uNmm, lp.ti_flex_rate_slow_hz, lp.ti_flex_rate_inter_hz,
            lp.ti_flex_rate_fast_hz, lp.ti_ext_rate_slow_hz, lp.ti_ext_rate_fast_hz,
            lp.ground_force_uN, lp.cs_load, lp.feco_flex_activity, lp.muscle_fatigue,
        ):
            assert np.isfinite(field_val)
        assert 0.0 <= lp.muscle_fatigue <= 1.0

    # Exact 0.0 CPU checkpoint drift including _ti_rate_ema
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "p2_ckpt.npz"
        f1 = FlyNet(preset="lite_6k", body="mujoco_treadmill", device="cpu", seed=23)
        f1.step(step_ms=10)
        f1.save(p)
        r1 = f1.step(step_ms=7)

        f2 = FlyNet(preset="lite_6k", body="mujoco_treadmill", device="cpu", seed=99)
        f2.load(p)
        r2 = f2.step(step_ms=7)

        l1 = r1.motor.leg_physiology["T1_L"]
        l2 = r2.motor.leg_physiology["T1_L"]
        assert abs(l1.ft_angle_rad - l2.ft_angle_rad) == 0.0
        assert abs(l1.ti_flex_force_uN - l2.ti_flex_force_uN) == 0.0
        assert abs(l1.ti_flex_rate_slow_hz - l2.ti_flex_rate_slow_hz) == 0.0
        assert abs(l1.muscle_fatigue - l2.muscle_fatigue) == 0.0


def test_p2_motor_validation_artifacts_present() -> None:
    """Verify machine-readable Phase 2 connectome trace & progressive validation artifacts."""
    root = Path(__file__).resolve().parent.parent
    trace_p = root / "experiments" / "results" / "phase2_motor" / "connectome_trace.json"
    val_p = root / "experiments" / "results" / "phase2_motor" / "motor_validation.json"
    assert trace_p.exists(), "connectome_trace.json missing"
    assert val_p.exists(), "motor_validation.json missing"
    trace = json.loads(trace_p.read_text(encoding="utf-8"))
    val = json.loads(val_p.read_text(encoding="utf-8"))
    assert len(trace["unilateral_leg_dns"]["T1_L"]) >= 5
    assert val["stage_a_single_mn"]["monotonic_force_order"] is True
    assert val["stage_b_mn_pool_antagonist"]["passed"] is True
    assert val["stage_e_causal_ablations"]["ablate_t1l_flex_mn_pool"] < val["stage_e_causal_ablations"]["intact"]
