"""Comprehensive game-independent validation & safeguard tests for FlyNet v1.5.3.

Covers:
  1. (F1) Unpolluted surprise RPE (decoupling unsigned PPM3 wake-arousal DA from signed valence)
  2. (F3) Sweet (Gr5a+) vs bitter (Gr66a+) 6-leg tarsal GRN split & opposite valence (no direct US bypass)
  3. (F4) Quiet-neuromere threshold shielding under single-leg bitter + zero bystander Wait+Pain LTP
  4. (F5) Expanded Brain->DN coverage, 2-hop visuomotor relays, ipsi VNC_IN->MN & GABA/GluCl disinhibition
          with contralateral-soma DN attribution & commissural midline protection
  5. (P2) Structural Bruchpilot (Brp) sprouting, bouton saturation, axonal pool cap & SHY sleep consolidation
  6. (P3) Rutabaga/Dunce supralinear coincidence blocking postural spillover & preserving active holds
  7. (P4) Within-animal intrinsic diversity (individual_seed=None) sustained tonic hold & rebound damping
  8. Exact 0.0 allow_pickle=False .npz checkpoint round-trip & legacy checkpoint backward compatibility
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

import flynet
from flynet import FlyNet
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.pan_cns_plasticity import PanCNSPlasticity, _EXCL_COMM_EXC_HL, _EXCL_COMM_INH_HL


def test_waking_locomotion_zero_fake_positive_valence() -> None:
    """(F1) Elevated unsigned PPM3 c_da_fb during waking movement must NOT inject fake positive RPE."""
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)
    pan = PanCNSPlasticity(eng)
    pan.reset_state(reset_weights=True)

    # Simulate steady waking baseline DAN firing (e.g. 8 Hz PAM, 2 Hz PPL1) with HIGH unsigned PPM3 wake DA
    eng.c_da_fb.fill_(0.85)
    pan.al_r_pam.fill_(8.0)
    pan.al_r_ppl1.fill_(2.0)

    vals: list[float] = []
    for _ in range(40):
        pan._apply_circuit_updates(eng, valence_override=None)
        vals.append(float(pan._last_fb_valence_t.item()))

    assert max(abs(v) for v in vals) < 0.05, f"Steady wake DA leaked fake valence: max={max(abs(v) for v in vals):.4f}"
    # Unsigned PPM3 arousal gain must remain strictly positive (> 0.9) and modulate learning rate only
    assert float(pan._last_arousal_gain_t.item()) > 0.95
    assert float(pan.op_vth_offset.abs().max().item()) < 1e-4

    # A genuine positive surprise (PAM jumps above its 8 Hz EMA baseline) MUST yield positive RPE
    pan.al_r_pam.fill_(22.0)
    pan._apply_circuit_updates(eng, valence_override=None)
    assert float(pan._last_fb_valence_t.item()) > 0.25


def test_tarsal_sweet_vs_bitter_opposite_dan_rpe() -> None:
    """(F3) Sweet vs bitter tarsal GRN pools are disjoint, drive zero cross-talk, and yield opposite leg valence."""
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", seed=42)
    try:
        wp = fly.world_port
        wp._ensure_engine_bindings(fly.engine)
        assert wp.cfg.enable_diagnostic_direct_dan_us is False
        # Verify disjoint non-empty sweet vs bitter tarsal pools on all 6 legs
        for li in range(6):
            sw = set(wp._leg_grn_sweet[li].tolist())
            bt = set(wp._leg_grn_bitter[li].tolist())
            assert len(sw) > 0 and len(bt) > 0
            assert len(sw & bt) == 0, f"Leg {li} sweet/bitter tarsal pools overlap!"

        # Check primary sensory routing isolation (sweet drives sweet pool only, bitter drives bitter pool only)
        fly.engine._ext_ge.zero_()
        wp.step_1ms(fly.engine, tarsal_sweet=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], return_metrics=False)
        sw0 = wp._leg_grn_sweet[0]
        bt0 = wp._leg_grn_bitter[0]
        assert float(fly.engine._ext_ge[sw0].mean().item()) > 5.0
        assert float(fly.engine._ext_ge[bt0].abs().max().item()) == 0.0

        fly.engine._ext_ge.zero_()
        wp.step_1ms(fly.engine, tarsal_bitter=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], return_metrics=False)
        assert float(fly.engine._ext_ge[bt0].mean().item()) > 5.0
        assert float(fly.engine._ext_ge[sw0].abs().max().item()) == 0.0

        # Check opposite local leg valence in PanCNSPlasticity
        pan = fly.pan_plasticity
        assert pan is not None
        pan.reset_state(reset_weights=True)
        for _ in range(10):
            fly.step(step_ms=2, tarsal_sweet=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        r_sw = float(pan._leg_r_val_6[0].item())

        fly.reset(reset_plasticity_weights=True)
        for _ in range(10):
            fly.step(step_ms=2, tarsal_bitter=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        r_bt = float(pan._leg_r_val_6[0].item())

        assert r_sw > 0.25 and r_bt < -0.25, f"Expected opposite sweet/bitter leg valence, got sw={r_sw}, bt={r_bt}"
        assert float(pan.op_vth_offset.max().item()) < 3.5, "Must not saturate op_vth_offset to +4 mV"
    finally:
        fly.close()


def test_quiet_neuromere_vth_shielding_under_single_leg_bitter() -> None:
    """(F4) Single-leg bitter shields quiet legs 1..5 (|delta_vth| < 1e-4) and blocks bystander Wait+Pain LTP."""
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=7)
    pan = PanCNSPlasticity(eng)
    pan.enable_lal_dn_plasticity = True
    pan.enable_opponent_z_wait = True
    pan.reset_state(reset_weights=True)

    # Give all 6 leg MNs moderate recent activity + Leg 0 bitter contact only
    pan.op_e_mn.fill_(30.0)
    pan.op_e_mn_base.zero_()
    pan.op_reaff_mn.fill_(0.25)
    pan.op_e_pre.fill_(25.0)
    pan.op_z_act.zero_()
    pan._leg_tarsal_bt_6.zero_()
    pan._leg_tarsal_bt_6[0] = 0.90  # Leg 0 (T1_L) bitter contact ONLY

    v0 = pan.op_vth_offset.clone()
    op0 = pan.op_mult.clone()
    for _ in range(10):
        pan._apply_circuit_updates(eng, valence_override=None)

    dv = pan.op_vth_offset - v0
    leg_mn = pan.op_mn_leg
    assert float(dv[leg_mn == 0].mean().item()) > 1e-3, "Leg 0 receiving bitter must tighten (+delta_vth)"
    quiet_mask = leg_mn >= 1
    assert float(dv[quiet_mask].abs().max().item()) < 1e-4, "Quiet legs 1..5 must be shielded from collateral +delta_vth!"

    # Zero bystander Wait+Pain potentiation on commission error (bitter active)
    quiet_edges = pan.op_edge_leg >= 1
    if bool(quiet_edges.any().item()):
        max_bystander_ltp = float((pan.op_mult[quiet_edges] - op0[quiet_edges]).max().item())
        assert max_bystander_ltp <= 1e-5, f"Quiet bystander edges must not gain Wait+Pain LTP, got +{max_bystander_ltp:.5f}"


def test_multihop_and_gaba_disinhibition_recruits_sparse_t1r_within_caps() -> None:
    """(F5) Expanded Brain->DN, 2-hop relay, ipsi VNC_IN->MN & GABA/GluCl disinhibition + midline guards."""
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)
    pan = PanCNSPlasticity(eng)
    pan.enable_lal_dn_plasticity = True
    pan.enable_multihop_and_disinh_plasticity = True
    pan.reset_state(reset_weights=True)

    assert pan.n_lal_edges > 3905, f"Expected expanded Brain->DN coverage (>3905 in lite_6k), got {pan.n_lal_edges}"
    assert pan.n_lal_relay_edges > 0, "Expected 2-hop visuomotor relay edges"
    assert pan.n_op_in_mn_edges > 0, "Expected selective ipsi VNC_IN->MN edges"
    assert pan.n_lal_inh_edges > 0 and pan.n_op_inh_edges > 0, "Expected GABA/GluCl disinhibition edges"

    # Verify midline commissural exclusions (IN01A/19B/08B/07B/11A exc, IN13B/14A/12B/06B inh)
    if pan.n_op_in_mn_edges > 0:
        pg = pan.vnc_pre_global.index_select(0, pan.op_in_mn_edge_pre).tolist()
        bad_exc = [eng.cell_types[i] for i in pg if eng.cell_types[i].upper().startswith(_EXCL_COMM_EXC_HL)]
        assert len(bad_exc) == 0, f"Excitatory commissural hemilineages leaked into op_in_mn: {bad_exc[:5]}"
    if pan.n_op_inh_edges > 0:
        pg = pan.op_inh_pre_global.index_select(0, pan.op_inh_edge_pre).tolist()
        bad_inh = [eng.cell_types[i] for i in pg if eng.cell_types[i].upper().startswith(_EXCL_COMM_INH_HL)]
        assert len(bad_inh) == 0, f"Contralateral inhibitory separators leaked into op_inh: {bad_inh[:5]}"

    # Bilateral EM completeness scaling must strictly equalize severely truncated T1_R MNs
    t1r_mns = np.where(eng.tables_np["mn_leg_id"] == 2)[0]
    assert float(eng._em_scale_vec[t1r_mns].max().item()) > 1.0, "Expected bilateral EM compensation on T1_R"

    # Paired T1_R visual + action receipt + reward must move relay, ipsi VNC_IN->MN, and disinhibit GABA/GluCl inside [0.50, 2.20]
    pan.lal_e_pre.fill_(25.0)
    pan.lal_reaff_post.fill_(0.25)
    pan.lal_z_act.fill_(0.50)
    pan.lal_relay_e_pre.fill_(25.0)
    pan.vnc_r_pre.fill_(25.0)
    pan.op_e_post.fill_(25.0)
    pan.op_reaff_post.fill_(0.25)
    pan.op_e_mn.fill_(25.0)
    pan.op_reaff_mn.fill_(0.25)
    pan.lal_inh_e_pre.fill_(25.0)
    pan.op_inh_e_pre.fill_(25.0)
    pan._leg_tarsal_sw_6.zero_()
    pan._leg_tarsal_sw_6[2] = 0.90  # T1_R (leg 2)

    for _ in range(15):
        pan._apply_circuit_updates(eng, valence_override=+0.8)
    pan._push_weights_to_engine(eng)

    assert float(pan.lal_relay_mult.max().item()) > 1.001
    assert float(pan.op_in_mn_mult.max().item()) > 1.001
    # Reward induces inhibitory LTD (disinhibition toward 0.50x)
    assert float(pan.lal_inh_mult.min().item()) < 0.999
    assert float(pan.op_inh_mult.min().item()) < 0.999
    for m_t in (pan.lal_mult, pan.lal_relay_mult, pan.op_in_mn_mult, pan.lal_inh_mult, pan.op_inh_mult):
        assert float(m_t.min().item()) >= 0.50 and float(m_t.max().item()) <= 2.20
    assert float(eng.w_tri_gpu.values().min().item()) >= 0.0, "Dale's Law violated!"


def test_structural_brp_sprouting_and_shy_sleep_consolidation_safeguards() -> None:
    """(P2) Nascent Brp sprouting exceeds 2.2x cap safely, respects axonal pool cap, and SHY spares consolidated synapses."""
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)
    pan = PanCNSPlasticity(eng)
    pan.enable_lal_dn_plasticity = True
    pan.enable_structural_brp_plasticity = True
    pan.reset_state(reset_weights=True)

    # Start near 2.2x functional ceiling and drive sustained rewarded coincidence
    pan.op_mult.fill_(2.15)
    pan.op_e_pre.fill_(30.0)
    pan.op_e_post.fill_(30.0)
    pan.op_reaff_post.fill_(0.25)
    pan.op_z_act.fill_(0.80)
    pan.lal_mult.fill_(2.15)
    pan.lal_e_pre.fill_(30.0)
    pan.lal_reaff_post.fill_(0.25)
    pan.lal_z_act.fill_(0.80)

    for _ in range(40):
        pan._apply_circuit_updates(eng, valence_override=+0.9)
    pan._push_weights_to_engine(eng)

    assert float(pan.op_brp_labile.max().item()) > 0.01
    assert float(pan.lal_brp_labile.max().item()) > 0.01
    # Effective conductance on weakest nascent edge exceeds pure 2.2x functional ceiling
    w_pushed = eng.w_tri_gpu.values().index_select(0, pan.op_csr_pos)
    nascent_mask = (pan.op_orig_w > 1e-4) & (pan.op_orig_w < 0.05) & (pan.op_brp_labile > 0.01)
    if bool(nascent_mask.any().item()):
        ratio_eff = (w_pushed[nascent_mask] / pan.op_orig_w[nascent_mask]).max().item()
        assert ratio_eff > 2.20, f"Expected nascent structural sprouting to pass 2.2x cap, got {ratio_eff:.3f}x"

    # Presynaptic Brp pool cap respected
    assert float((pan._pre_brp_used - pan._pre_brp_cap).max().item()) <= 1e-3

    # SHY sleep protects consolidated tag & brp_cons while pruning unprotected labile sprouts
    pan.op_cons_tag[0] = 1.0
    pan.op_brp_cons[0] = 2.0
    pan.op_brp_labile[0] = 1.0
    pan.op_mult[0] = 2.0
    unprot_idx = int(torch.nonzero((pan.op_cons_tag < 0.5) & (pan.op_brp_labile > 0.01))[0].item())
    pan.op_cons_tag[unprot_idx] = 0.0
    pan.op_brp_cons[unprot_idx] = 0.0
    lab_u0 = float(pan.op_brp_labile[unprot_idx].item())
    m_u0 = float(pan.op_mult[unprot_idx].item())

    pan.apply_shy_sleep_downscaling(delta_power=0.8, dt_s=4.0)
    assert float(pan.op_mult[0].item()) == pytest.approx(2.0, abs=1e-5)
    assert float(pan.op_brp_cons[0].item()) >= 2.0
    assert float(pan.op_brp_labile[unprot_idx].item()) < lab_u0 * 0.75
    assert float(pan.op_mult[unprot_idx].item()) < m_u0


def test_rutabaga_dunce_coincidence_blocks_bystander_postural_spillover_and_preserves_holds() -> None:
    """(P3) Postural baseline subtraction blocks standing-tone spillover & active hold blocks Wait+Sugar erasure."""
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)
    pan = PanCNSPlasticity(eng)
    pan.enable_opponent_z_wait = True
    pan.reset_state(reset_weights=True)

    # Constant 25 Hz postural tone (e_post == e_post_base) + weak 1 Hz background pre chatter
    pan.op_e_pre.fill_(1.0)
    pan.op_e_post.fill_(25.0)
    pan.op_e_post_base.fill_(25.0)
    pan.op_e_mn.fill_(25.0)
    pan.op_e_mn_base.fill_(25.0)
    pan.op_z_act.zero_()
    pan.op_reaff_post.zero_()
    pan.op_reaff_mn.zero_()

    # Check supralinear Rutabaga suppression of 1 Hz vs 25 Hz
    g_1hz = float(pan._rutabaga_gate(torch.tensor(1.0), 18.0).item())
    g_25hz = float(pan._rutabaga_gate(torch.tensor(25.0), 18.0).item())
    assert g_1hz < 0.01 and g_25hz > 0.50

    # Rewarding with constant postural tone only must produce ZERO threshold drop & near-zero weight drift
    pan._apply_circuit_updates(eng, valence_override=+0.8)
    assert float(pan.op_vth_offset.abs().max().item()) < 1e-5
    assert float((pan.op_mult - 1.0).abs().max().item()) < 1e-3

    # Active hold receipt on Leg 0 protects its potentiated wire from Wait+Sugar erasure
    leg0_e = torch.nonzero(pan.op_edge_leg == 0).squeeze(1)
    assert leg0_e.numel() > 0
    pan.op_mult.fill_(1.5)
    pan.op_e_pre.fill_(25.0)
    pan.op_z_act.zero_()
    pan._leg_hold_reaff_6.zero_()
    pan._leg_hold_reaff_6[0] = 0.50  # Active sustained hold on Leg 0
    m_before = pan.op_mult[leg0_e].clone()
    pan._apply_circuit_updates(eng, valence_override=+0.8)
    # Leg 0 held wire must NOT be depressed by Wait+Sugar beyond baseline passive forgetting decay!
    k_dec = float(pan.params["op_k_decay_s"])
    dt_s = float(pan.dt_upd_s)
    passive_delta = k_dec * (1.0 - 1.5) * dt_s
    assert float((pan.op_mult[leg0_e] - m_before).min().item()) >= passive_delta - 1e-6


def test_intrinsic_cell_diversity_asynchronous_tonic_hold_and_zero_rebound_double_tap() -> None:
    """(P4) Default individual_seed=None exhibits genuine motor/premotor diversity, better sustained holds & damped CaT rebound."""
    eng_div = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42, enable_intrinsic_cell_diversity=True)
    eng_hom = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42, enable_intrinsic_cell_diversity=False)

    fam = np.asarray(eng_div.tables_np["family_id"], dtype=np.int32)
    in_exc = np.where(fam == 22)[0]
    assert len(in_exc) > 20
    tau_div = (eng_div.c_d[in_exc] / eng_div.g_ld[in_exc]).squeeze(1).numpy()
    tau_hom = (eng_hom.c_d[in_exc] / eng_hom.g_ld[in_exc]).squeeze(1).numpy()
    assert float(tau_hom.std()) < 1e-4
    assert float(tau_div.std()) > 0.8, f"Expected decorrelated tau_m across fam 22, got std={tau_div.std():.4f}"
    assert float(eng_div._tau_dsk_vec[in_exc].std().item()) > 2.0
    assert float(eng_div._stp_x_floor_vec[in_exc].std().item()) > 0.03

    # Verify PFNa (fam 10) & ALPN (fam 2) are untouched
    pfna = eng_div.resolve_indices("PFNa")
    if len(pfna) > 0:
        assert torch.allclose(eng_div.gbar_cat[pfna], eng_hom.gbar_cat[pfna])
        assert torch.allclose(eng_div._cat_rel_gain_vec[pfna], eng_hom._cat_rel_gain_vec[pfna])

    # Compare sustained 400 ms hold spike rate across excitatory VNC premotor pool (150..400 ms late window)
    sub_idx = torch.from_numpy(in_exc[:60]).long()
    sp_late_div = 0.0
    sp_late_hom = 0.0
    for t_ms in range(400):
        eng_div.add_external_conductance(sub_idx, g_exc_nS=3.0)
        eng_hom.add_external_conductance(sub_idx, g_exc_nS=3.0)
        eng_div.step_1ms()
        eng_hom.step_1ms()
        if t_ms >= 150:
            sp_late_div += float(eng_div.last_spikes[sub_idx].sum().item())
            sp_late_hom += float(eng_hom.last_spikes[sub_idx].sum().item())
    assert sp_late_div > sp_late_hom, f"Expected diverse pool to sustain stronger 150-400ms hold ({sp_late_div} vs {sp_late_hom})"

    # Verify damped Ca-alpha1T rebound after 60 ms hyperpolarization on non-GF DNs
    dn_idx = [i for i in eng_div.resolve_indices("DN") if eng_div.cell_types[int(i)] != "DNp01"][:20]
    dn_t = torch.tensor(dn_idx, dtype=torch.long)
    assert float(eng_div.gbar_cat[dn_t].mean().item()) < 0.40 * float(eng_hom.gbar_cat[dn_t].mean().item())
    assert float(eng_div._cat_rel_gain_vec[dn_t].mean().item()) == pytest.approx(0.10, abs=1e-5)


def test_v153_checkpoint_zero_reload_drift(tmp_path: Path) -> None:
    """Exact 0.0 allow_pickle=False .npz round-trip across all v1.5.3 buffers + legacy v1.5.2 backward compatibility."""
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", seed=17)
    try:
        assert flynet.__version__ == "1.6.0"
        pan = fly.pan_plasticity
        assert pan is not None
        pan.enable_lal_dn_plasticity = True
        pan.enable_multihop_and_disinh_plasticity = True
        pan.enable_structural_brp_plasticity = True

        # Populate new v1.5.3 state buffers
        pan._pam_ema_l_t.fill_(7.25)
        pan._pam_ema_r_t.fill_(6.75)
        pan._ppl1_ema_l_t.fill_(2.10)
        pan._dan_ema_ready_t.fill_(1.0)
        pan.op_brp_labile[:10] = 1.5
        pan.op_brp_cons[:10] = 0.75
        pan.op_cons_tag[:10] = 0.60
        pan.op_vth_offset[:5] = -0.85
        pan.op_in_mn_mult[:5] = 1.25
        pan.lal_relay_mult[:5] = 1.18
        pan.lal_inh_mult[:5] = 0.82
        pan.op_inh_mult[:5] = 0.79
        pan._push_weights_to_engine(fly.engine)
        fly.step(step_ms=5, tarsal_sweet=[0.8, 0.0, 0.0, 0.0, 0.0, 0.0])

        ckpt_p = tmp_path / "fly_v153.npz"
        fly.save(ckpt_p)
        with np.load(ckpt_p, allow_pickle=False) as z:
            assert str(z["meta__flynet_version"][0]) == "1.6.0"
            assert len(z["pan_m__edge_counts"]) == 6

        ref_w = fly.engine.w_tri_gpu.values().clone()
        ref_vth = fly.engine.v_th.clone()
        ref_lab = pan.op_brp_labile.clone()
        ref_rl = pan.lal_relay_mult.clone()
        ref_oi = pan.op_inh_mult.clone()

        fly.reset(reset_plasticity_weights=True)
        fly.load(ckpt_p)

        assert float((fly.engine.w_tri_gpu.values() - ref_w).abs().max().item()) == 0.0
        assert float((fly.engine.v_th - ref_vth).abs().max().item()) == 0.0
        assert float((pan.op_brp_labile - ref_lab).abs().max().item()) == 0.0
        assert float((pan.lal_relay_mult - ref_rl).abs().max().item()) == 0.0
        assert float((pan.op_inh_mult - ref_oi).abs().max().item()) == 0.0

        # Legacy v1.5.2 backward-compatibility load (strip all new v1.5.3 keys)
        sd_leg = pan.state_dict()
        for k in list(sd_leg.keys()):
            if k.startswith(("lal_relay_", "op_in_mn_", "lal_inh_", "op_inh_", "op_brp_", "lal_brp_", "op_cons_", "lal_cons_", "_pam_ema", "_ppl1_ema", "_dan_ema", "_leg_", "meta_v153")):
                sd_leg.pop(k)
        pan.load_state_dict(sd_leg)
        assert float(pan.op_brp_labile.abs().max().item()) == 0.0
        assert float((pan.lal_relay_mult - 1.0).abs().max().item()) == 0.0
    finally:
        fly.close()
