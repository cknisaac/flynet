"""Unit tests & static boundary guard for Block 4 game-independent SensorimotorSession."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from examples.sensorimotor_adapter.session import (
    ExternalSwitchConfig,
    GymSensorimotorEnv,
    SensorimotorSession,
)

_ROOT = Path(__file__).resolve().parent.parent


def test_no_switch_or_keyboard_logic_in_src_flynet() -> None:
    """Static AST/text guard confirming zero keyboard/game/virtual-switch logic inside src/flynet/."""
    src_root = _ROOT / "src" / "flynet"
    forbidden = (
        "pygame",
        "pynput",
        "pyautogui",
        "keyboard_press",
        "key_mapping",
        "keybind",
        "schmitt_trigger",
        "virtual_switch",
        "flynet_mania",
    )
    hits: list[str] = []
    for py_path in sorted(src_root.rglob("*.py")):
        text = py_path.read_text(encoding="utf-8")
        low = text.lower()
        for tok in forbidden:
            if tok in low:
                hits.append(f"{py_path.relative_to(_ROOT)}: contains '{tok}'")
        # Also verify file parses cleanly
        ast.parse(text, filename=str(py_path))
    assert not hits, "Forbidden game/keyboard/switch logic found in src/flynet/:\n" + "\n".join(hits)


def test_sensorimotor_session_and_gym_env_lite_6k(tmp_path: Path) -> None:
    sess = SensorimotorSession(
        preset="lite_6k",
        body="vnc_motor",
        device="cpu",
        seed=7,
        step_ms=5,
        plasticity=True,
        switch_cfg=ExternalSwitchConfig(on_threshold_uN=1.5, off_threshold_uN=0.75),
    )
    frame = np.full((32, 64, 3), 24, dtype=np.uint8)
    frame[:, 10:22, 1] = 220

    s0 = sess.step(frame)
    assert set(s0.leg_physiology.keys()) == {"T1_L", "T1_R", "T2_L", "T2_R", "T3_L", "T3_R"}
    assert set(s0.external_switches.keys()) == {"T1_L", "T1_R", "T2_L", "T2_R", "T3_L", "T3_R"}
    assert np.isfinite(s0.leg_physiology["T1_L"].ti_flex_force_uN)

    # Checkpoint save/load exact continuity
    ckpt = tmp_path / "b4_session.npz"
    sess.save(ckpt)
    s1 = sess.step(frame, sugar=0.5)

    sess2 = SensorimotorSession(
        preset="lite_6k",
        body="vnc_motor",
        device="cpu",
        seed=7,
        step_ms=5,
        plasticity=True,
        switch_cfg=ExternalSwitchConfig(on_threshold_uN=1.5, off_threshold_uN=0.75),
    )
    sess2.load(ckpt)
    s2 = sess2.step(frame, sugar=0.5)
    assert abs(s1.leg_physiology["T1_L"].ti_flex_force_uN - s2.leg_physiology["T1_L"].ti_flex_force_uN) == 0.0

    # Gym-compatible wrapper
    env = GymSensorimotorEnv(sess2, frame_shape=(32, 64, 3))
    obs0, info0 = env.reset()
    assert len(obs0) == 6 and "sim_time_ms" in info0
    obs1, rew1, term1, trunc1, info1 = env.step(frame, sugar=1.0, bitter=0.2)
    assert len(obs1) == 6 and abs(rew1 - 0.8) < 1e-9 and (not term1) and (not trunc1)
    assert "switches" in info1
