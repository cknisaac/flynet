"""Regression & validation tests for `full_malecns` optic-lobe selectivity and 4-key/6-key chord & rapid-tap benchmark."""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import numpy as np
import torch

from flynet import FlyNet
from flynet.data.loader import LEG_NAMES_6


def test_no_switch_or_keyboard_logic_in_src() -> None:
    """Ensure virtual switch thresholds, chord/tap bench logic, or keyboard bindings never enter src/flynet/."""
    src_root = Path(__file__).resolve().parent.parent / "src" / "flynet"
    forbidden = re.compile(
        r"\b(HysteresisSwitch|switch_fixture|keydown|keyup|virtual_switch|keyboard_key|chord_suite)\b",
        re.IGNORECASE,
    )
    hits = []
    for py_file in src_root.rglob("*.py"):
        if forbidden.search(py_file.read_text(encoding="utf-8")):
            hits.append(str(py_file.relative_to(src_root)))
    assert hits == [], f"Forbidden switch/keyboard tokens in src/flynet: {hits}"


def test_full_malecns_route_a_zero_checkpoint_drift() -> None:
    """Verify Route A (`full_malecns` native R1-R8 + lamina predictive coding) preserves exact 0.0 checkpoint drift."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    frame_a = np.full((48, 96, 3), 24, dtype=np.uint8)
    frame_a[16:32, 12:28, :] = 235
    frame_b = np.full((48, 96, 3), 24, dtype=np.uint8)
    frame_b[16:32, 68:84, :] = 235

    kw = dict(
        preset="full_malecns",
        body="vnc_motor",
        device=dev,
        step_ms=3,
        plasticity=False,
        enable_3d_dendrites=True,
        ou_noise_scale=0.0,
        ambient_world_noise=False,
    )
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "full_malecns_r18_ckpt.npz"
        f1 = FlyNet(seed=31, **kw)
        f1.vision_port.cfg.stochastic_photons = False
        f1.engine.enable_quantal_noise = False
        f1.engine.enable_spontaneous_minis = False
        f1.step(step_ms=3, vision=frame_a)
        f1.save(ckpt)
        v_saved = f1.engine.v_dend_mV.detach().cpu().numpy().copy()
        vp_keys = ("r_hist_adapt", "r_c6_adapt", "v_r_c", "last_g_k_r16", "last_g_k_c6", "hb_irrad_lp")
        vp_saved = {k: getattr(f1.vision_port, k).detach().cpu().numpy().copy() for k in vp_keys}
        r1 = f1.step(step_ms=3, vision=frame_b)
        v1 = f1.engine.v_dend_mV.detach().cpu().numpy().copy()

        f2 = FlyNet(seed=99, **kw)
        f2.vision_port.cfg.stochastic_photons = False
        f2.engine.enable_quantal_noise = False
        f2.engine.enable_spontaneous_minis = False
        f2.load(ckpt)
        assert float(np.max(np.abs(f2.engine.v_dend_mV.detach().cpu().numpy() - v_saved))) == 0.0
        for k, arr in vp_saved.items():
            assert float(np.max(np.abs(getattr(f2.vision_port, k).detach().cpu().numpy() - arr))) == 0.0, f"Drift in {k}"
        r2 = f2.step(step_ms=3, vision=frame_b)
        v2 = f2.engine.v_dend_mV.detach().cpu().numpy().copy()

        # CUDA float32 scatter_add_ reduction order on 164k neurons permits <=1e-4 mV ULP spread after reload
        assert float(np.max(np.abs(v1 - v2))) < 1e-4
        assert abs(r1.motor.leg_physiology["T1_L"].ti_flex_force_uN - r2.motor.leg_physiology["T1_L"].ti_flex_force_uN) < 1e-5
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_full_malecns_visual_motor_validation_artifact() -> None:
    """Verify retinal-only Phase 3 optic-lobe selectivity improvements on full_malecns and fast_75k."""
    root = Path(__file__).resolve().parent.parent
    p = root / "experiments" / "results" / "phase3_visual_motor" / "visual_motor_validation.json"
    assert p.exists(), "visual_motor_validation.json missing"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert "full_malecns" in data["results"] and "fast_75k" in data["results"]

    mf = data["results"]["full_malecns"]["metrics"]
    assert mf["repeat_reliability_cos_vpn"] >= 0.50
    assert mf["spatial_lat_evoked_left_stim"] > 0.50, f"Expected positive evoked left lateralization, got {mf['spatial_lat_evoked_left_stim']}"
    assert mf["spatial_lat_evoked_right_stim"] < -0.50, f"Expected negative evoked right lateralization, got {mf['spatial_lat_evoked_right_stim']}"
    assert mf["spatial_cos_lr_vpn"] < 0.50, f"Expected spatial_cos_lr_vpn < 0.50, got {mf['spatial_cos_lr_vpn']}"
    assert mf["mean_cross_stimulus_cos_vpn"] < 0.50, f"Expected mean_cross_stimulus_cos_vpn < 0.50, got {mf['mean_cross_stimulus_cos_vpn']}"
    assert mf["loom_over_recede_ratio"] >= 1.50, f"Expected looming > 1.5x receding, got {mf['loom_over_recede_ratio']}"
    assert mf["loom_silenced_hz_sum"] < 0.25 * mf["loom_lc4_lplc2_hz_sum"]

    m75 = data["results"]["fast_75k"]["metrics"]
    assert m75["spatial_lat_left_stim"] > 0.50 and m75["spatial_lat_right_stim"] < -0.50
    assert m75["loom_over_recede_ratio"] >= 2.0


def test_full_malecns_chord_and_tap_bench_artifact() -> None:
    """Verify full_malecns 6-leg connectome trace and 4-key/6-key chord & rapid-tap benchmark artifact."""
    root = Path(__file__).resolve().parent.parent
    tr_p = root / "experiments" / "results" / "phase2_motor" / "connectome_trace_full_malecns.json"
    bn_p = root / "experiments" / "results" / "phase2_motor" / "full_malecns_chord_and_tap_bench.json"
    assert tr_p.exists(), "connectome_trace_full_malecns.json missing"
    assert bn_p.exists(), "full_malecns_chord_and_tap_bench.json missing"

    tr = json.loads(tr_p.read_text(encoding="utf-8"))
    assert tr["preset"] == "full_malecns" and tr["num_neurons"] == 164587
    for leg in LEG_NAMES_6:
        assert len(tr["unilateral_leg_dns"][leg]) >= 3

    bn = json.loads(bn_p.read_text(encoding="utf-8"))
    assert bn["preset"] == "full_malecns" and bn["num_neurons"] == 164587
    assert len(bn["primary_4_key_basis"]) == 4
    assert set(bn["ranked_6_leg_basis"]) == set(LEG_NAMES_6)

    cs_closed = bn["chord_suite"]["closed_loop_proprio"]
    cs_neural = bn["chord_suite"]["pure_neural_no_proprio"]
    assert cs_closed["n_chords_tested"] == 13  # 6 (2-key) + 4 (3-key) + 1 (4-key) + 1 (5-key) + 1 (6-key)
    assert cs_neural["n_chords_tested"] == 13
    assert cs_closed["n_all_commanded_hit"] >= 11
    assert cs_closed["n_strict_clean_zero_crosstalk"] >= 8
    assert cs_neural["n_all_commanded_hit"] >= 6
    assert cs_closed["n_all_commanded_hit"] >= cs_neural["n_all_commanded_hit"]
    for mode in ("closed_loop_proprio", "pure_neural_no_proprio"):
        assert "staggered_4key_roll_60ms" in bn["stream_and_hold_plus_tap"][mode]
        assert "hold_plus_concurrent_3key_taps" in bn["stream_and_hold_plus_tap"][mode]
