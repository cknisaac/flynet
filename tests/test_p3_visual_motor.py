"""Phase 3 (v1.5.1) regression tests: retinal visual stimuli, visual-to-motor artifacts, and controls."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def test_p3_visual_stimuli_pure_pixels() -> None:
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "experiments" / "phase3_visual_motor"))
    import stimuli as S

    b = S.blank_frame()
    l = S.stationary_target("left")
    r = S.stationary_target("right")
    lm0 = S.looming_disc(0, 180, receding=False)
    lm1 = S.looming_disc(180, 180, receding=False)
    assert b.shape == (48, 96, 3) and b.dtype == np.uint8
    # Left target brighter on left half, right target brighter on right half
    assert l[:, :48, :].mean() > l[:, 48:, :].mean()
    assert r[:, 48:, :].mean() > r[:, :48, :].mean()
    # Looming dark disc covers more pixels at t=180 than t=0
    assert (lm1 < 50).sum() > (lm0 < 50).sum()


def test_p3_visual_motor_artifacts_present() -> None:
    root = Path(__file__).resolve().parent.parent
    p = root / "experiments" / "results" / "phase3_visual_motor" / "visual_motor_validation.json"
    assert p.exists(), "visual_motor_validation.json missing"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert "fast_75k" in data["results"]
    m = data["results"]["fast_75k"]["metrics"]
    assert m["repeat_reliability_cos_vpn"] >= 0.50
    assert m["loom_over_recede_ratio"] >= 1.2
    assert m["loom_silenced_hz_sum"] < m["loom_lc4_lplc2_hz_sum"]
