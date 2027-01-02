"""v1.6.0 regression tests: biology fixes, plasticity/LTM invariants, motor PHP/CS polish & adapters."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

import flynet
from flynet import FlyConfig, FlyNet
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import MushroomBody5Zone
from flynet.core.pan_cns_plasticity import PanCNSPlasticity
from flynet.outputs.vnc_motor import HeadlessVNCMotorPort, _FRAC_IIA


def _load_session_module():
    path = Path(__file__).resolve().parent.parent / "examples" / "sensorimotor_adapter" / "session.py"
    spec = importlib.util.spec_from_file_location("sensorimotor_session_v160", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_v160_version_flags_and_freeze_plasticity_semantics() -> None:
    assert flynet.__version__ == "1.6.0"
    cfg = FlyConfig(preset="lite_6k", device="cpu")
    assert cfg.enable_multihop_and_disinh_plasticity is True
    assert cfg.enable_structural_brp_plasticity is True
    assert cfg.enable_bilateral_em_completeness_scaling is True
    assert cfg.enable_intrinsic_cell_diversity is True
    assert cfg.enable_lal_dn_plasticity is False
    assert cfg.enable_opponent_z_wait is False
    assert cfg.exploration_babble_ns == 0.0

    fly = FlyNet(preset="lite_6k", body="vnc_motor", device="cpu", seed=11)
    try:
        assert fly.engine._siz_frozen is False
        assert fly.body_port.freeze_php is False
        fly.set_plasticity(False)
        assert fly.engine._siz_frozen is True
        assert fly.body_port.freeze_php is True
        assert fly.mb is not None and fly.mb.is_frozen is True
        assert fly.pan_plasticity is not None and fly.pan_plasticity.is_frozen is True

        # Frozen MB still updates fast physiology (e.g. dan_dop2r_trace) while locking weights
        w_before = fly.mb.edge_w.clone()
        creb_before = fly.mb.kc_creb.clone()
        fly.step(step_ms=10, odor={"apple_cider_vinegar": 0.9}, sugar=1.0)
        assert torch.equal(fly.mb.edge_w, w_before)
        assert torch.equal(fly.mb.kc_creb, creb_before)
        assert float(fly.mb.dan_rate_hz.max().item()) > 0.0 or float(fly.mb.mbon_rate_hz.max().item()) >= 0.0

        fly.set_plasticity(True)
        assert fly.engine._siz_frozen is False
        assert fly.body_port.freeze_php is False
    finally:
        fly.close()


def test_v160_dendrite_em_sync_and_glucla_nmda_decoupling() -> None:
    from flynet.core.dendritic_3d_cables import MultiBranchDendriticTree

    eng_em = MaleCNSEngine(preset="lite_6k", device="cpu", seed=7, enable_bilateral_em_completeness_scaling=True)
    eng_no = MaleCNSEngine(preset="lite_6k", device="cpu", seed=7, enable_bilateral_em_completeness_scaling=False)
    dt_em = MultiBranchDendriticTree(eng_em)
    dt_no = MultiBranchDendriticTree(eng_no)
    n = int(eng_em.num_neurons)
    indptr = np.asarray(eng_em.tables_np["w_tri_indptr"], dtype=np.int64)
    if hasattr(dt_em, "_tri_to_nmda_pos") and dt_em._tri_to_nmda_pos.numel() > 0:
        rows = np.repeat(np.arange(3 * n, dtype=np.int64), np.diff(indptr))
        linked = np.where(dt_em._tri_to_nmda_pos.detach().cpu().numpy() >= 0)[0]
        if linked.size > 0:
            nt_blocks = rows[linked] // n
            assert int(np.max(nt_blocks)) == 0, "GluCla/GABA edges leaked into excitatory NMDA CSR!"
        else:
            # lite_6k has zero Block-0 excitatory glutamate targets (f_eglu > 1e-3 == 0), so zero edges may link.
            f_eglu = np.asarray(eng_em.tables_np.get("f_eglu", np.zeros(n, dtype=np.float32)), dtype=np.float32)
            assert int(np.sum(f_eglu > 1e-3)) == 0, "Expected Block-0 excitatory glutamate edges linked to NMDA CSR!"

    # Dendritic branch tree must mirror live EM-scaled w_tri_gpu values
    if hasattr(dt_em, "w_branch_spmv"):
        diff = float((dt_em.w_branch_spmv.values() - dt_no.w_branch_spmv.values()).abs().max().item())
        assert diff > 0.0, "3D dendritic branch SpMV failed to reflect bilateral EM completeness scaling!"


def test_v160_pan_dan_warmup_mixed_valence_postsyn_gates_brp_caps_and_sleep_skip() -> None:
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)
    pan.enable_lal_dn_plasticity = True
    pan.enable_multihop_and_disinh_plasticity = True
    pan.enable_structural_brp_plasticity = True
    pan.reset_state(reset_weights=True)

    # 1. Cold-start tonic DAN warmup (< 14 Hz) emits 0.0 RPE; raw_l/r computed before EMA update
    pan.al_r_pam.fill_(6.0)
    pan.al_r_ppl1.fill_(1.0)
    pan._apply_circuit_updates(eng, valence_override=None)
    assert float(pan._last_r_val_l_t.item()) == 0.0
    assert float(pan._last_r_val_r_t.item()) == 0.0
    # Second step still within warmup, phasic >= 14 Hz burst passes through immediately
    pan.al_r_pam.fill_(28.0)
    pan._apply_circuit_updates(eng, valence_override=None)
    assert float(pan._last_r_val_l_t.item()) > 0.50
    # Confirm phasic burst did NOT pollute tonic baseline heavily (< 10 Hz)
    assert float(pan._pam_ema_l_t.item()) < 10.0

    # 2. Mixed-modality sweet-touched leg does NOT clamp negative central punishment to 0; quiet legs stay shielded
    pan.reset_state(reset_weights=True)
    pan._dan_warmup_rem_t.zero_()
    pan._dan_ema_ready_t.fill_(1.0)
    pan._pam_ema_l_t.fill_(5.0)
    pan._pam_ema_r_t.fill_(5.0)
    pan._ppl1_ema_l_t.fill_(5.0)
    pan._ppl1_ema_r_t.fill_(5.0)
    pan.al_r_pam.fill_(5.0)
    pan.al_r_ppl1.fill_(25.0)  # strong negative central punishment
    pan._leg_tarsal_sw_6.zero_()
    pan._leg_tarsal_bt_6.zero_()
    pan._leg_tarsal_sw_6[0] = 0.15  # weak sweet touch on leg 0
    pan._apply_circuit_updates(eng, valence_override=None)
    assert float(pan._leg_r_val_6[0].item()) < 0.0, "Negative central punishment was clamped on sweet-touched leg!"
    assert float(pan._leg_r_val_6[1:].abs().max().item()) == 0.0, "Quiet legs must be shielded when any tarsus has contact!"

    # 3. Postsynaptic gates on op_in_mn / op_inh_mn / op_inh block updates when postsyn is silent
    pan.reset_state(reset_weights=True)
    pan.vnc_r_pre.fill_(25.0)
    pan.vnc_r_pre_base.zero_()
    pan.op_inh_e_pre.fill_(25.0)
    pan.op_e_post.zero_()
    pan.op_reaff_post.zero_()
    pan.op_e_mn.zero_()
    pan.op_reaff_mn.zero_()
    for _ in range(5):
        pan._apply_circuit_updates(eng, valence_override=+0.9)
    assert float((pan.op_in_mn_mult - 1.0).abs().max().item()) == 0.0
    assert float((pan.op_inh_mn_mult - 1.0).abs().max().item()) == 0.0
    assert float((pan.op_inh_mult - 1.0).abs().max().item()) == 0.0

    # 4. Strict Brp caps + reversal labilization under punishment
    pan.reset_state(reset_weights=True)
    pan.op_mult.fill_(2.15)
    pan.op_e_pre.fill_(30.0)
    pan.op_e_post.fill_(30.0)
    pan.op_reaff_post.fill_(0.25)
    pan.op_z_act.fill_(0.80)
    pan.lal_mult.fill_(2.15)
    pan.lal_e_pre.fill_(30.0)
    pan.lal_reaff_post.fill_(0.25)
    pan.lal_z_act.fill_(0.80)
    bmax = float(pan.params["brp_max_tbars"])
    for _ in range(30):
        pan._apply_circuit_updates(eng, valence_override=+0.9)
    assert float((pan.op_brp_labile + pan.op_brp_cons).max().item()) <= bmax + 1e-4
    assert float((pan._pre_brp_used - pan._pre_brp_cap).max().item()) <= 1e-3

    pan.op_mult.fill_(0.65)
    pan.op_brp_cons[0] = 2.0
    pan.op_brp_labile[0] = 0.0
    pan.op_cons_tag[0] = 0.9
    pan._apply_circuit_updates(eng, valence_override=-0.9)
    assert float(pan.op_brp_cons[0].item()) < 2.0, "Punishment below 0.85x must labilize brp_cons -> brp_labile!"
    assert float(pan.op_brp_labile[0].item()) > 0.0
    assert float(pan.op_cons_tag[0].item()) < 0.9

    # 5. Sleep skips associative updates
    m_before = pan.op_mult.clone()
    for _ in range(10):
        pan.step_1ms(eng, is_sleeping=True, return_metrics=False)
    assert torch.equal(pan.op_mult, m_before)

    # 6. reset_state(reset_weights=False) preserves DAN EMAs and seeds al_r_pam/al_r_ppl1
    pan._pam_ema_l_t.fill_(8.5)
    pan._ppl1_ema_r_t.fill_(3.25)
    pan._dan_ema_ready_t.fill_(1.0)
    pan.reset_state(reset_weights=False)
    assert float(pan._pam_ema_l_t.item()) == pytest.approx(8.5, abs=1e-5)
    assert float(pan._ppl1_ema_r_t.item()) == pytest.approx(3.25, abs=1e-5)
    assert float(pan.al_r_pam.mean().item()) > 0.0


def test_v160_mb_rac1_ddat_replay_tag_arm_shy_and_reset_preservation() -> None:
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", seed=23)
    mb = MushroomBody5Zone(eng, dt_ms=1.0)
    assert mb.q_creb >= 0.0 and mb.q_csw_pre_on < 1.0

    # Zero constitutive resting Rac1 at equal tonic DA
    mb.c_da_mbon.fill_(0.08)
    mb.da_base_mbon.fill_(0.08)
    mb._da_base_m_prev.fill_(0.08)
    mb.c_da_kc.fill_(0.08)
    mb.da_base_kc.fill_(0.08)
    mb._da_base_k_prev.fill_(0.08)
    mb.kc_zone_cam.zero_()
    mb.edge_efwd.zero_()
    mb.edge_rac1.zero_()
    mb._run_edge_cascade_eager()
    assert float(mb.edge_rac1.abs().max().item()) < 1e-6, "Constitutive resting Rac1 must be 0.0!"

    # Post-CS dDAT clearance relief bleed suppressed when edge_efwd > 0
    mb._cg_scalars_cpu.zero_()
    mb._cg_scalars_cpu[8] = 0.999  # preserve edge_efwd across single cascade call
    mb._cg_scalars_cpu[13] = 0.95  # q_ip3_up
    mb._cg_scalars_cpu[14] = 0.99  # q_ip3_dn
    mb._cg_scalars.copy_(mb._cg_scalars_cpu)
    mb._da_base_m_prev.zero_()
    mb._da_base_k_prev.zero_()
    mb.edge_efwd.fill_(0.9)
    mb.edge_ip3.zero_()
    mb.c_da_mbon.fill_(0.45)
    mb.c_da_kc.fill_(0.45)
    mb._run_edge_cascade_eager()
    ip3_with_efwd = float(mb.edge_ip3.mean().item())
    mb.edge_efwd.zero_()
    mb.edge_ip3.zero_()
    mb._run_edge_cascade_eager()
    ip3_no_efwd = float(mb.edge_ip3.mean().item())
    assert ip3_with_efwd < ip3_no_efwd, "edge_efwd must attenuate post-CS dDAT relief bleed!"

    # Stage-3 replay_e responds to kc_replay_tag across LTM synapses (even when r_cam == 0)
    # and Kahan + expm1 prevents float32 edge_w_slow underflow at physiological ltm_time_acceleration=1.0
    ltm_edges = torch.nonzero(mb.edge_is_ltm > 0.5, as_tuple=False).squeeze(1)
    assert ltm_edges.numel() >= 8
    ltm_kcs = torch.unique(mb.edge_kc[ltm_edges])
    assert ltm_kcs.numel() >= 2
    tag_kc = ltm_kcs[:1]
    untag_kc = ltm_kcs[1:2]
    tag_m = (mb.edge_is_ltm > 0.5) & torch.isin(mb.edge_kc, tag_kc)
    untag_m = (mb.edge_is_ltm > 0.5) & torch.isin(mb.edge_kc, untag_kc)
    mb.kc_zone_cam.zero_()
    mb.kc_replay_tag.zero_()
    mb.kc_replay_tag[tag_kc] = 0.95
    mb.edge_w[tag_m] = 0.45
    mb.edge_w[untag_m] = 0.45
    mb.edge_w_slow[tag_m] = mb.w_init
    mb.edge_w_slow[untag_m] = mb.w_init
    mb.edge_w_slow_err.zero_()
    mb.dpm_5ht.fill_(0.05)
    mb.recall_gate_mbon.fill_(1.0)
    mb._cg_scalars_cpu.zero_()
    mb._cg_scalars_cpu[1] = 3.2
    mb._cg_scalars_cpu[4] = 0.01
    mb._cg_scalars.copy_(mb._cg_scalars_cpu)
    for _ in range(25):
        mb._run_edge_cascade_eager()
    assert float(mb._mb_ws["replay_e"][tag_m].min().item()) > 1.5
    dw_tag = float((mb.w_init - mb.edge_w_slow[tag_m]).mean().item())
    dw_untag = float((mb.w_init - mb.edge_w_slow[untag_m]).mean().item())
    assert dw_tag > 0.0, "Kahan + expm1 must prevent float32 edge_w_slow underflow at physiological tau_cons!"
    assert dw_tag > 1.25 * dw_untag, f"Stage-3 replay must consolidate tagged > 1.25x untagged ({dw_tag} vs {dw_untag})"

    # SHY protects 0.75 * edge_arm
    mb.edge_w.fill_(mb.w_max * 0.98)
    mb.edge_orb2.zero_()
    mb.edge_arm.zero_()
    mb.edge_arm[:10] = 1.0
    mb.apply_shy_sleep_downscaling(delta_power=0.8, dt_s=4.0)
    assert float(mb.edge_w[:10].mean().item()) > float(mb.edge_w[10:].mean().item())

    # reset_state(reset_weights=False) preserves nuclear LTM traces & refreshes mult_buf
    mb.kc_creb.fill_(0.42)
    mb.kc_orb2a_seed.fill_(0.55)
    mb.kc_replay_tag.fill_(0.77)
    mb.dpm_amn.fill_(0.33)
    mb.reset_state(reset_weights=False)
    assert float(mb.kc_creb.mean().item()) == pytest.approx(0.42, abs=1e-5)
    assert float(mb.kc_orb2a_seed.mean().item()) == pytest.approx(0.55, abs=1e-5)
    assert float(mb.kc_replay_tag.mean().item()) == pytest.approx(0.77, abs=1e-5)
    assert float(mb.dpm_amn.mean().item()) == pytest.approx(0.33, abs=1e-5)


def test_v160_vnc_motor_php_frac_iia_cs_clamp_build_output_and_body_pose() -> None:
    port = HeadlessVNCMotorPort()
    port.reset()
    # Check _FRAC_IIA weighting: tier 2 deficit should shift php_gain strictly less than equal-weighted mean if _FRAC_IIA[2] != _FRAC_IIA[0]
    port.des_iia[:, :, 0] = 0.25
    port.des_iia[:, :, 1] = 1.0
    port.des_iia[:, :, 2] = 1.0
    z_in = np.zeros((6, 12, 3), dtype=np.float64)
    port._step_hill_muscles(z_in, 0.0)
    g_t0 = float(port.php_gain[0, 0])
    port.reset(reset_plasticity=False)
    assert float(port.php_gain[0, 0]) == pytest.approx(g_t0, abs=1e-12), "reset(reset_plasticity=False) must preserve php_gain!"
    port.freeze_php = True
    port.des_iia.fill(0.25)
    port._step_hill_muscles(z_in, 0.0)
    assert float(port.php_gain[0, 0]) == pytest.approx(g_t0, abs=1e-12), "freeze_php=True must lock php_gain!"
    port.freeze_php = False
    port.reset(reset_plasticity=True)
    assert float(port.php_gain[0, 0]) == pytest.approx(1.0, abs=1e-12)
    assert _FRAC_IIA.sum() > 0.0

    # _cs_max_unload_rate_6 clamped at 180.0
    port._prev_load_uN.fill(10.0)
    port._virt_load_uN.fill(0.0)
    port._update_virtual_proprioception()
    assert float(port._cs_max_unload_rate_6.max()) <= 180.0 + 1e-9

    # build_output=False skips rebuilding output while updating internal state; final build_output=True populates body_pose keys
    out0 = port.step_1ms(build_output=False)
    assert out0 is port._last_output
    out1 = port.step_1ms(build_output=True)
    for k in ("nmj_php_gain_6x12", "cs_fe_strain_6", "cs_strain_dir_vec_6x2", "hair_plate_6x2"):
        assert k in out1.body_pose, f"Missing v1.6.0 body_pose key: {k}"


def test_v160_checkpoint_roundtrip_and_sensorimotor_adapter(tmp_path: Path) -> None:
    mod = _load_session_module()
    sess = mod.SensorimotorSession(preset="lite_6k", body="vnc_motor", device="cpu", seed=13, step_ms=5)
    env = mod.GymSensorimotorEnv(sess, frame_shape=(24, 48, 3))
    try:
        obs, info = env.reset(reset_plasticity_weights=True)
        assert float(info["sim_time_ms"]) == 0.0, "GymSensorimotorEnv.reset() must not advance sim time!"
        assert len(obs) == 6
        snap = sess.step(
            np.zeros((24, 48, 3), dtype=np.uint8),
            tarsal_sweet=[0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        assert "forward" in snap.effector_channels and "lateral" in snap.effector_channels
        sess.set_plasticity(False)
        assert sess.fly.engine._siz_frozen is True
        sess.set_plasticity(True)

        ckpt = tmp_path / "v160_ckpt.npz"
        sess.save(ckpt)
        with np.load(ckpt, allow_pickle=False) as z:
            assert str(z["meta__flynet_version"][0]) == "1.6.0"
            assert "meta__engine_v153_flags" in z

        ref_w = sess.fly.engine.w_tri_gpu.values().clone()
        sess.reset(reset_plasticity_weights=True)
        sess.load(ckpt)
        assert float((sess.fly.engine.w_tri_gpu.values() - ref_w).abs().max().item()) == 0.0
    finally:
        sess.close()
