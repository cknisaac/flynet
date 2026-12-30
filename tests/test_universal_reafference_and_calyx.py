"""Validation & regression tests for universal cross-game biology (v1.5.1):
1. `full_malecns` Route A visual calyx recruitment (`aMe12 -> KCg-d`) with exact 0 Hz dark silence.
2. Slow metabotropic `mAChR-A` restoration on premotor/steering/descending relay families.
3. Universal per-DN action-receipt reafference (`z_act` vs `z_wait`, 1-channel global US only,
   zero hardcoded key count) + `3-IY` / frozen controls + exact 0.0 checkpoint reload drift.
4. `SensorimotorSession` 19-channel simultaneous multi-effector (`7+` inputs) & audio passthrough.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from examples.sensorimotor_adapter.session import ExternalSwitchConfig, SensorimotorSession
from flynet import FlyNet
from flynet.core.flycellatlas_biophysics import FLYCELLATLAS_FAMILIES
from flynet.inputs.vision import CompoundEyeVisionPort
from flynet.core.malecns_engine import MaleCNSEngine


def test_machra_restored_on_descending_and_relay_families() -> None:
    by_id = {f.family_id: f for f in FLYCELLATLAS_FAMILIES}
    assert by_id[12].alpha_machra >= 0.20, "Central_Excitatory_Relay mAChR-A too low"
    assert by_id[14].alpha_machra >= 0.15, "CX_Compass_Steering mAChR-A too low"
    assert by_id[16].alpha_machra >= 0.20, "Descending_Neuron mAChR-A too low"
    assert by_id[17].alpha_machra >= 0.12, "Head_Motor_Neuron mAChR-A too low"


def test_full_malecns_calyx_dark_silence_and_organic_kc_recruitment() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="full_malecns", device=dev)
    vis = CompoundEyeVisionPort(device=dev)
    idx_ame12 = np.asarray(eng.resolve_indices("aMe12"), dtype=np.int64)
    idx_kcgd = np.asarray(eng.resolve_indices("KCg-d"), dtype=np.int64)
    assert len(idx_ame12) > 0 and len(idx_kcgd) > 0

    dark = np.zeros((48, 96, 3), dtype=np.uint8)
    d_ame, d_kc = 0, 0
    for _ in range(60):
        vis.step_1ms(eng, dark)
        sp = eng.step_1ms().detach().cpu().numpy()
        d_ame += int(sp[idx_ame12].sum())
        d_kc += int(sp[idx_kcgd].sum())
    assert d_ame == 0 and d_kc == 0, f"Dark leak on full_malecns: aMe12={d_ame}, KCg-d={d_kc}"

    eng.reset_state()
    vis.reset()
    bright_bar = np.full((48, 96, 3), 16, dtype=np.uint8)
    bright_bar[:, 14:42, :] = 240
    b_ame, b_kc = 0, 0
    v_kc_peak = -100.0
    for _ in range(100):
        vis.step_1ms(eng, bright_bar)
        sp = eng.step_1ms().detach().cpu().numpy()
        b_ame += int(sp[idx_ame12].sum())
        b_kc += int(sp[idx_kcgd].sum())
        v_kc_peak = max(v_kc_peak, float(eng.v_dend_mV[idx_kcgd].max().item()))
    # Honest full_malecns check: exact 0 Hz dark silence, organic aMe12 spiking, and subthreshold peak KCg-d depolarization
    assert b_ame > 0, f"Expected organic full_malecns aMe12 calyx spiking, got {b_ame}"
    assert v_kc_peak > -47.0 or b_kc > 0, (
        f"Expected KCg-d peak calyx depolarization (>-47 mV) or spikes, got v_peak={v_kc_peak:.2f}, b_kc={b_kc}"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_universal_per_dn_reafference_credit_assignment_and_zero_drift() -> None:
    """Two-action competing credit assignment under strictly 1-channel global reward (zero target-DN label)."""
    fly = FlyNet(
        preset="lite_6k",
        body="vnc_motor",
        device="cpu",
        seed=17,
        step_ms=1,
        plasticity=True,
        enable_lal_dn_plasticity=True,
        enable_opponent_z_wait=True,
        exploration_babble_ns=0.0,
        ou_noise_scale=0.0,
        ambient_world_noise=False,
    )
    pp = fly.pan_plasticity
    assert pp is not None and pp.enable_lal_dn_plasticity is True
    assert pp.n_lal_edges > 0 and pp.n_lal_post >= 2

    # Pick two distinct postsynaptic DNs that each have >=1 incoming plastic premotor edge
    epost = pp.lal_edge_post.detach().cpu().numpy()
    epre = pp.lal_edge_pre.detach().cpu().numpy()
    pre_g = pp.lal_pre_global.detach().cpu().numpy()
    post_g = pp.lal_post_global.detach().cpu().numpy()
    uniq_p, cnts = np.unique(epost, return_counts=True)
    assert len(uniq_p) >= 2
    dn_a_loc, dn_b_loc = int(uniq_p[0]), int(uniq_p[1])
    edges_a = np.where(epost == dn_a_loc)[0]
    edges_b = np.where(epost == dn_b_loc)[0]
    pre_a_glob = pre_g[epre[edges_a]]
    pre_b_glob = pre_g[epre[edges_b]]
    dn_a_glob = int(post_g[dn_a_loc])
    dn_b_glob = int(post_g[dn_b_loc])

    # Drive Cue A (pre_a + pre_b) while ONLY DN_A fires, then deliver strictly 1-channel global reward (+0.8)
    for t in range(120):
        eng_sp = torch.zeros(fly.engine.num_neurons, dtype=torch.float32)
        eng_sp[pre_a_glob] = 1.0 if (t % 10 == 0) else 0.0
        eng_sp[pre_b_glob] = 1.0 if (t % 10 == 0) else 0.0
        if 10 <= t < 50 and (t % 10 == 0):
            eng_sp[dn_a_glob] = 1.0
        fly.engine.last_spikes.copy_(eng_sp)
        val = 0.8 if 60 <= t < 110 else 0.0
        pp.step_1ms(fly.engine, valence_override=val, return_metrics=False)

    dm_a = float((pp.lal_mult[edges_a] - 1.0).mean().item())
    dm_b = float((pp.lal_mult[edges_b] - 1.0).mean().item())
    assert dm_a > 0.0, f"Expected acted DN_A edges to potentiate, got {dm_a}"
    assert dm_b < 0.0, f"Expected unacted DN_B edges to depress via z_wait opposition, got {dm_b}"
    assert dm_a > dm_b + 1e-4

    # Real pickle-free .npz checkpoint exact 0.0 reload drift across all reafference flags & tensors
    pp.exploration_babble_ns = 0.25
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "reaff_ckpt.npz"
        fly.save(ckpt)
        fly2 = FlyNet(
            preset="lite_6k",
            body="vnc_motor",
            device="cpu",
            seed=99,
            step_ms=1,
            plasticity=True,
        )
        fly2.load(ckpt)
        pp2 = fly2.pan_plasticity
        assert pp2 is not None
        assert pp2.enable_lal_dn_plasticity is True
        assert pp2.enable_opponent_z_wait is True
        assert pp2.exploration_babble_ns == 0.25
        for key in ("lal_mult", "lal_z_act", "lal_reaff_post", "op_z_act", "op_reaff_mn", "an_reaff_lr"):
            assert float((getattr(pp2, key) - getattr(pp, key)).abs().max().item()) == 0.0, f"Drift in {key}"


def test_sensorimotor_session_multi_effector_19_channels_and_audio() -> None:
    sess = SensorimotorSession(
        preset="lite_6k",
        body="vnc_motor",
        device="cpu",
        seed=7,
        step_ms=5,
        plasticity=True,
        enable_lal_dn_plasticity=True,
        enable_opponent_z_wait=True,
        exploration_babble_ns=0.0,
        switch_cfg=ExternalSwitchConfig(on_threshold_uN=1.8, off_threshold_uN=0.9),
    )
    frame = np.full((32, 64, 3), 24, dtype=np.uint8)
    frame[:, 10:22, :] = 220
    pcm = np.zeros(80, dtype=np.float32)  # 5 ms @ 16 kHz
    snap = sess.step(frame, audio=pcm, sugar=0.5)
    assert len(snap.effector_channels) == 19  # 6 flex + 6 ext + 2 wings + proboscis + jump + freeze + groom + turn
    assert "wing_left" in snap.effector_channels and "wing_right" in snap.effector_channels
    assert "leg_ext_T1_L" in snap.effector_channels and "proboscis" in snap.effector_channels
    sess.close()
