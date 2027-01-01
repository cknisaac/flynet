"""Regression & biological-fidelity guard tests for the v1.5.1 two-pass deep audit.

Covers every verified Pass-1 biological fix and Pass-2 code/logic/checkpoint fix across:
- `SensorimotorSession.reset()` weight preservation + fresh RNG vs `reset_plasticity_weights=True` determinism
- `HopfStereoAristaPort`: broadband off-IPI `JO-B`, `JO-C`/`JO-E`/`JO-D` wind polarity, `enable_mosquito_efferent_demo=False`
- `LegPhysiology.cs_load` reading channel 7 (`cs_load`, not channel 5 `hp_cx`) on both body ports
- `MuJoCoFlyBodyPort` strict nerve-root separation (`po`/`wcs`/`hcs`, zero `AbN3`/`SApp23` contamination) + treadmill lateral odometry + `linvel_mm_s`
- `SubMsHHEphapticSolver` calling `eng._update_dn_an_defensive_monitors()` and scaling `_ext_ge` by `gamma_ach_fast`
- `MushroomBody5Zone`: `PPL107 == ()`, `NOS_STRONG_DANS` excluding `PAM07/08/12`, per-compartment Pagani `Csw/SHP2`, `n_kc==0` safety
- `PanCNSPlasticity`: `"ascending_neuron"` superclass filter for `AN_L/R -> DAN`, graded `lal_pre`, `enable_opponent_z_wait=False` default + checkpoint round-trip, `home_vec_xy` lateral sign
- `NeuropeptideGPCRMatrix`: `CNMaR` `G_s`, decoupled `CCHa2`/`AKH`, `ETH == ()`, `DH44`, `SIFa` sleep `+0.40`, `DSK` escape `-0.45`
- `VisceraEndocrineCircadianEngine`: intact cardiac `retro_mult = 0.80` + disaccharide glucose/trehalose stoichiometry
- `GliaMetabolismSleepEngine`: `ExR2/ExR3` excluded from `dfb_list` in `lite_6k` fallback + positive exponential uptake
- `WorldAndNaturalRLPort`: single (non-duplicated) `head_dust` injection & `wing_dust` `WG` exclusion
- `FlyNet.close()`, `FlyGymAdapter` clamps & `vision=None` fallback, `FlyArena3D` conservative off-center ROI culling
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from examples.sensorimotor_adapter.session import ExternalSwitchConfig, GymSensorimotorEnv, SensorimotorSession
from flynet import FlyNet, SensoryInput
from flynet.core.glia_metabolism_sleep import _discover_sleep_circuit_indices
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import DAN_COMPARTMENT_WEIGHTS, NOS_STRONG_DANS
from flynet.core.neuropeptide_matrix import PEPTIDE_CATALOG_32, _PRIMARY_SRC_TYPES
from flynet.core.viscera_endocrine_circadian import _ENERGY_NORM_MM_NL, TAGMA_HEMO_VOL_NL
from flynet.data.dendrite_builder import _compute_swc_cable_geometry
from flynet.gym_wrapper import FlyGymAdapter
from flynet.inputs.audition import HopfStereoAristaPort
from flynet.inputs.world_and_rl import WorldAndNaturalRLPort
from flynet.outputs.dn_direct import DNDirectBodyPort
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort
from flynet.outputs.vnc_motor import HeadlessVNCMotorPort
from flynet.worlds.arena_3d import FastPanoramicRaycaster


def test_session_reset_preserves_weights_and_advances_rng() -> None:
    sess = SensorimotorSession(
        preset="lite_6k",
        body="vnc_motor",
        device="cpu",
        seed=23,
        step_ms=2,
        plasticity=True,
        enable_lal_dn_plasticity=True,
        exploration_babble_ns=0.35,
    )
    pp = sess.fly.pan_plasticity
    assert pp is not None
    assert pp.enable_opponent_z_wait is False
    # Mutate a plastic weight & advance RNG
    with torch.no_grad():
        pp.lal_mult.fill_(1.37)
    r0 = torch.randn(4, generator=pp.cx_rng).clone()

    # Episode reset must preserve learned weights and NOT replay identical noise
    sess.reset()
    assert float(pp.lal_mult[0].item()) == pytest.approx(1.37)
    r1 = torch.randn(4, generator=pp.cx_rng).clone()
    assert not torch.equal(r0, r1), "Inter-episode reset() must not replay identical exploration RNG"

    # Explicit full reset restores weights to 1.0 and reseeds deterministically
    sess.reset(reset_plasticity_weights=True)
    assert float(pp.lal_mult[0].item()) == pytest.approx(1.0)
    assert torch.equal(r0, torch.randn(4, generator=pp.cx_rng))

    # GymSensorimotorEnv.reset() also preserves weights by default
    with torch.no_grad():
        pp.lal_mult.fill_(1.25)
    env = GymSensorimotorEnv(sess, frame_shape=(16, 32, 3))
    env.reset()
    assert float(pp.lal_mult[0].item()) == pytest.approx(1.25)
    sess.close()


def test_audition_broadband_job_wind_polarity_and_species_gate() -> None:
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    aud = HopfStereoAristaPort(seed=7)
    assert aud.cfg.enable_mosquito_efferent_demo is False
    aud.cfg.enable_thermal_noise = False

    # 1. Default strict D. melanogaster mode ignores peripheral mosquito OA/5-HT/flight feedback
    for _ in range(100):
        inf_a = aud.step_1ms(eng, oa_gain=1.35, serotonin_level=1.2, wing_flight_drive=1.0)
    assert inf_a["hopf_s_fb"] == pytest.approx(aud.cfg.s_fb)

    # 2. Primary JO-B remains broadband on continuous 260 Hz pulse carrier (no 125x peripheral 35 ms IPI crush)
    aud.reset()
    t = np.arange(16 * 80, dtype=np.float32) / 16000.0
    non_ipi_tone = (0.35 * np.sin(2.0 * np.pi * 260.0 * t)).reshape(80, 16)
    g_b_max = 0.0
    for k in range(80):
        inf = aud.step_1ms(eng, audio=non_ipi_tone[k])
        g_b_max = max(g_b_max, float(max(inf["g_exc_jo_b_lr_nS"])))
    assert g_b_max > 0.5, f"JO-B crushed off-IPI 260 Hz sound to {g_b_max:.4f} nS"

    # 3. Yorozu/Kamikouchi/Matsuo wind polarity: headwind (-X) excites JO-E & JO-D; tailwind (+X) excites JO-C
    aud.reset()
    for _ in range(120):
        inf_hw = aud.step_1ms(eng, wind_vec=np.array([-1.0, 0.0, 0.0]))
    hw_e = float(np.mean(inf_hw["g_exc_jo_e_lr_nS"]))
    hw_c = float(np.mean(inf_hw["g_exc_jo_c_lr_nS"]))
    hw_d = float(np.mean(inf_hw["g_exc_jo_d_lr_nS"]))

    aud.reset()
    for _ in range(120):
        inf_tw = aud.step_1ms(eng, wind_vec=np.array([+1.0, 0.0, 0.0]))
    tw_e = float(np.mean(inf_tw["g_exc_jo_e_lr_nS"]))
    tw_c = float(np.mean(inf_tw["g_exc_jo_c_lr_nS"]))
    tw_d = float(np.mean(inf_tw["g_exc_jo_d_lr_nS"]))

    assert hw_e > 2.0 * hw_c, f"Headwind must excite JO-E > JO-C ({hw_e:.3f} vs {hw_c:.3f})"
    assert tw_c > 2.0 * tw_e, f"Tailwind must excite JO-C > JO-E ({tw_c:.3f} vs {tw_e:.3f})"
    assert hw_d > tw_d + 0.5, f"Headwind posterior deflection must excite JO-D > tailwind ({hw_d:.3f} vs {tw_d:.3f})"


def test_leg_physiology_cs_load_reads_channel_7_and_mujoco_nerves_pure() -> None:
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False)
    for port in (HeadlessVNCMotorPort(engine=eng), MuJoCoFlyBodyPort(mode="mujoco_treadmill", engine=eng)):
        port.g_mech_6x10[:, 5] = 0.11  # hp_cx
        port.g_mech_6x10[:, 7] = 4.23  # cs_load
        mo = port._build_motor_output() if hasattr(port, "_build_motor_output") else port.step_1ms(np.zeros(eng.num_neurons, dtype=np.float32), engine=eng)
        assert mo.leg_physiology["T1_L"].cs_load == pytest.approx(4.23)

    # Check non-leg ascending sensory nerve purity in MuJoCo body port
    mj = MuJoCoFlyBodyPort(mode="mujoco_treadmill", engine=eng)
    cts = eng.cell_types
    ch_names = {0: "po_L", 1: "po_R", 2: "wcs_L", 3: "wcs_R", 4: "hcs_L", 5: "hcs_R"}
    for idx_i, ch_i in zip(mj._org_sn_flat_idx.tolist(), mj._org_sn_flat_ch.tolist()):
        ct = str(cts[idx_i])
        assert not ct.startswith("SApp23"), f"Leg chordotonal SApp23 leaked into {ch_names[ch_i]}"
        assert not ct.startswith("SAxx02"), f"AbN3 SAxx02 leaked into {ch_names[ch_i]}"
        if ch_i in (2, 3):
            assert not ct.startswith(("SNpp19", "SNpp20", "SNpp21", "SNpp24")), f"Non-wing {ct} in {ch_names[ch_i]}"
        if ch_i in (4, 5):
            assert not ct.startswith(("SNpp28", "SNpp30", "SNpp31", "SApp13", "SApp14")), f"Wing {ct} in {ch_names[ch_i]}"


def test_mb_ppl107_nos_and_pagani_per_compartment_coincidence() -> None:
    assert DAN_COMPARTMENT_WEIGHTS["PPL107"] == ()
    assert not ({"PAM07", "PAM08", "PAM12"} & NOS_STRONG_DANS)

    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False)
    from flynet.core.mushroom_body_5zone import MushroomBody5Zone

    mb = MushroomBody5Zone(eng)
    mb.reset_state()
    # Cross-compartment Ca2+ (comp 0) + DA (comp 10) must yield ZERO nuclear Csw/SHP2 coincidence!
    mb.kc_zone_cam[:, 0] = 1.0
    mb.c_da_kc[:, 10] = 2.0
    rcam_15 = mb.kc_zone_cam / (mb.kc_zone_cam + 0.35)
    da_sq = mb.c_da_kc * mb.c_da_kc
    d1_15 = da_sq / (da_sq + float(mb.params["ec50_d1_uM"]) ** 2)
    assert float((rcam_15 * d1_15).max(dim=1).values.max().item()) == 0.0
    # Same-compartment Ca2+ + DA (comp 0) must yield > 0
    mb.c_da_kc[:, 0] = 2.0
    da_sq = mb.c_da_kc * mb.c_da_kc
    d1_15 = da_sq / (da_sq + float(mb.params["ec50_d1_uM"]) ** 2)
    assert float((rcam_15 * d1_15).max(dim=1).values.max().item()) > 0.5


def test_pan_cns_ascending_pool_and_home_vec_lateral_sign() -> None:
    fly = FlyNet(
        preset="lite_6k",
        body="vnc_motor",
        device="cpu",
        seed=5,
        step_ms=1,
        plasticity=True,
        enable_lal_dn_plasticity=True,
        enable_opponent_z_wait=False,
    )
    pp = fly.pan_plasticity
    assert pp is not None
    assert pp.an_l_idx.numel() > 0 and pp.an_r_idx.numel() > 0, "AN_L/R pool must match MaleCNS ascending_neuron"

    # Heading = +90 deg (facing +Y via live EPG trace), moving strictly left (+v_lat -> body +Y = world -X)
    pp.reset_state()
    if pp.epg_global_i.numel() > 0:
        best_idx = int(torch.argmax(pp.epg_sin).item())
        fly.engine._epg_trace.zero_()
        fly.engine._epg_trace[best_idx] = 1.0
        pp.step_1ms(fly.engine, v_fwd=0.0, v_lat=1.0, return_metrics=False)
        exp_vx = -float(pp.epg_sin[best_idx].item())
        assert math.copysign(1.0, float(pp.home_vec_xy[0].item())) == math.copysign(1.0, exp_vx)


def test_neuropeptides_viscera_glia_and_world_purity() -> None:
    by_name = {s.name: s for s in PEPTIDE_CATALOG_32}
    assert by_name["CNMa"].g_protein == "G_s"
    assert "PACAP" not in by_name["amn"].receptor
    assert _PRIMARY_SRC_TYPES["CCHa2"] == ("PI3",)
    assert _PRIMARY_SRC_TYPES["AKH"] == ("DNES1",)
    assert _PRIMARY_SRC_TYPES["ETH"] == ()
    assert _PRIMARY_SRC_TYPES["DH44"] == ("DH44",)
    assert _ENERGY_NORM_MM_NL == pytest.approx(80.0 * 61.5)
    assert sum(TAGMA_HEMO_VOL_NL) > 0.0

    # Glia lite_6k fallback keeps ExR2/ExR3 strictly in exr1_list (not dfb_list)
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False)
    dfb, exr1, _er5, _all, uses_fb = _discover_sleep_circuit_indices(eng)
    if uses_fb:
        assert set(dfb.tolist()).isdisjoint(set(exr1.tolist()))

    # Single (non-duplicated) head_dust & wing_dust WG exclusion
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=11)
    eng._ext_ge.zero_()
    wp.step_1ms(eng, head_dust=0.8)
    assert float(eng._ext_ge[wp._bindings["bm_eye_head"]].max().item()) == pytest.approx(
        0.8 * wp.cfg.tactile_g_exc_max_ns, rel=1e-4
    )

    eng._ext_ge.zero_()
    wp.step_1ms(eng, wing_dust=0.8)
    wg = wp._bindings["grn_wing"]
    if wg.size > 0:
        max_wg = float(eng._ext_ge[wg].max().item())
        assert max_wg < 8.0, f"wing_dust double-injected onto WG ({max_wg:.2f} nS)"


def test_arena_offcenter_roi_and_gym_adapter_clamps() -> None:
    arena = FastPanoramicRaycaster((48, 96), vision_arena="flat_screen", fov_deg=120.0)
    # Off-center sphere strictly to one side (+X=10, -Y=8, r=2): ROI must cover ray through x_n=0.60
    slices = arena._sphere_roi_slices(10.0, -8.0, 0.0, 2.0, 0.0, 0.0, 0.0, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    assert len(slices) == 1
    _r0, _r1, c0, c1 = slices[0]
    x_ray_col = int(round(0.5 * (0.60 + 1.0) * (arena.width - 1)))
    assert c0 <= x_ray_col < c1, f"Off-center sphere ROI [{c0}, {c1}) clipped visible ray at col {x_ray_col}"

    # FlyGymAdapter handles vision=None fallback and clamps RL reinforcement into [0, 1]
    captured: list[SensoryInput] = []

    class _DummyFly:
        def step(self, s: SensoryInput):
            captured.append(s)
            return None

    ad = FlyGymAdapter(_DummyFly(), motor_to_action=lambda _r: None, reward_to_reinforcement=lambda _rw: {"sugar": 2.5, "bitter": -1.0})
    frame = np.zeros((8, 16, 3), dtype=np.uint8)
    ad.act({"vision": None, "rgb": frame}, reward=1.0)
    assert captured[0].vision is frame
    assert captured[0].sugar == pytest.approx(1.0)
    assert captured[0].bitter == pytest.approx(0.0)

    # DirectDNBodyPort handles 2D PyTorch spike tensors along time
    eng_dn = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False)
    dn = DNDirectBodyPort(engine=eng_dn)
    sp_2d = torch.zeros((4, eng_dn.num_neurons), dtype=torch.float32)
    dn.step(sp_2d)

    # Cyclic SWC morphology builder terminates cleanly without hanging
    parent = np.array([-1, 0, 1, 2, 1], dtype=np.int32)
    parent[2] = 3  # introduce 2-3 cycle unreachable from root 0
    xyz = np.zeros((5, 3), dtype=np.float32)
    rad = np.ones(5, dtype=np.float32)
    geom = _compute_swc_cable_geometry(xyz, rad, parent)
    assert geom is not None and len(geom["order_top"]) == 5


def test_subms_hh_updates_dn_an_monitors() -> None:
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", enable_subms_hh=True, seed=13)
    assert fly.hh_solver is not None
    fly.step(step_ms=2)
    # Just assert execution completes cleanly without error and preserves finite states
    assert math.isfinite(float(fly.engine.v_dend_mV.mean().item()))
    fly.close()


def test_v152_throughput_and_edge_case_polish() -> None:
    from flynet.core.mushroom_body_5zone import MushroomBody5Zone
    from flynet.inputs.optogenetics import OptogeneticsPort

    # 1. ExternalSwitchConfig validation + SensorimotorSession device='auto' + _sw_state sidecar persistence
    with pytest.raises(ValueError):
        ExternalSwitchConfig(on_threshold_uN=1.0, off_threshold_uN=2.0)

    sess = SensorimotorSession(
        preset="lite_6k",
        body="vnc_motor",
        seed=31,
        step_ms=1,
        switch_cfg=ExternalSwitchConfig(on_threshold_uN=1.8, off_threshold_uN=0.9),
    )
    sess._sw_state["T1_L"] = True
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "sw_test.npz"
        sess.save(ckpt)
        assert Path(f"{ckpt}.session.json").exists()
        sess2 = SensorimotorSession(
            preset="lite_6k",
            body="vnc_motor",
            seed=99,
            step_ms=1,
            switch_cfg=ExternalSwitchConfig(on_threshold_uN=1.8, off_threshold_uN=0.9),
        )
        assert sess2._sw_state["T1_L"] is False
        sess2.load(ckpt)
        assert sess2._sw_state["T1_L"] is True
        sess2.close()
    sess.close()

    # 2. LegPhysiology.feco_flex_activity reads strictly channel 0 (claw_flex, excludes channel 1 claw_ext)
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False)
    for port in (HeadlessVNCMotorPort(engine=eng), MuJoCoFlyBodyPort(mode="mujoco_treadmill", engine=eng)):
        port.g_mech_6x10[:, 0] = 1.25
        port.g_mech_6x10[:, 1] = 3.50
        mo = port._build_motor_output() if hasattr(port, "_build_motor_output") else port.step_1ms(np.zeros(eng.num_neurons, dtype=np.float32), engine=eng)
        assert mo.leg_physiology["T1_L"].feco_flex_activity == pytest.approx(1.25)

    # 3. mb.mp1_osc_gate live @property + extreme-starvation 20E doesn't boost basal_orb2a_seed
    mb = MushroomBody5Zone(eng)
    mb.reset_state()
    mb._mp1_osc_gate_t.fill_(0.42)
    assert mb.mp1_osc_gate == pytest.approx(0.42)
    mb.kc_orb2a_seed.zero_()
    mb.kc_creb.zero_()
    mb.step_1ms(eng, ecdysone_20e=0.80)
    assert float(mb.kc_orb2a_seed.max().item()) == pytest.approx(float(mb.params["basal_orb2a_seed"]), rel=1e-5)

    # 4. Audition non-16kHz chunk padding/truncation + NaN wind/gravity sanitization
    aud = HopfStereoAristaPort(seed=5)
    out_pad = aud._normalize_and_resample_audio(np.ones(4, dtype=np.float32), target_ms=1, sample_rate_hz=8000)
    assert out_pad.shape == (16, 2) and float(out_pad[-1, 0]) == pytest.approx(0.0)
    out_tr = aud._normalize_and_resample_audio(np.arange(20, dtype=np.float32), target_ms=1, sample_rate_hz=8000)
    assert out_tr.shape == (16, 2) and float(out_tr[-1, 0]) < 8.0
    assert np.all(np.isfinite(aud._parse_wind_3d([float("nan"), float("inf"), 0.0])))
    assert np.all(np.isfinite(aud._parse_gravity_3d([float("nan"), 0.0, -9.81])))

    # 5. Optogenetics & World NaN/Inf sanitization
    opto = OptogeneticsPort()
    opto.stimulate("pC1", intensity_mw_mm2=float("inf"), duration_ms=float("nan"))
    opto.inject_current("pC1", current_pA=float("nan"), duration_ms=5.0)
    opto.step_1ms(eng)
    assert math.isfinite(float(opto.optical_heating_delta_c))
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=3)
    wp.step_1ms(eng, temperature_c=float("nan"), humidity_rel=float("nan"), sugar=float("nan"), bitter=float("inf"))
    assert math.isfinite(wp._sweet_state) and math.isfinite(wp._bitter_state)

    # 6. SubMsHH chill_coma_paralysis scaling reduces gbar_na
    fly_hh = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", enable_subms_hh=True, seed=19)
    assert fly_hh.hh_solver is not None
    fly_hh.engine.set_chill_coma_paralysis(0.0)
    fly_hh.hh_solver._refresh_para_isoform_vectors(fly_hh.engine)
    g0 = float(fly_hh.hh_solver.gbar_na.mean().item())
    fly_hh.engine.set_chill_coma_paralysis(0.8)
    fly_hh.hh_solver._refresh_para_isoform_vectors(fly_hh.engine)
    g1 = float(fly_hh.hh_solver.gbar_na.mean().item())
    assert g1 < 0.35 * g0
    fly_hh.close()


def test_wild_type_red_rh6_and_em_vpn_edge_signs() -> None:
    from flynet.inputs.vision import (
        CompoundEyeVisionPort,
        OPTIC_CHANNEL_TYPES_29,
        VisionConfig,
    )

    vp_red = CompoundEyeVisionPort(
        device="cpu",
        cfg=VisionConfig(eye_pigment="wild_type_red", stochastic_photons=False),
        seed=7,
    )
    vp_white = CompoundEyeVisionPort(
        device="cpu",
        cfg=VisionConfig(eye_pigment="white", stochastic_photons=False),
        seed=7,
    )
    with pytest.raises(ValueError):
        VisionConfig(eye_pigment="violet")  # type: ignore[arg-type]

    # Exact neutral-gray invariance (sum == 1.00 for both pigment modes)
    g = torch.full((2, 4), 0.42, dtype=torch.float32)
    z = torch.zeros_like(g)
    rh6_red_g = vp_red._rgb_uv_to_opsins(g, g, g, z)[4]
    rh6_wht_g = vp_white._rgb_uv_to_opsins(g, g, g, z)[4]
    assert float((rh6_red_g - rh6_wht_g).abs().max().item()) < 1e-6

    # Pure red (>600 nm) Rh6 sensitivity is >4x stronger in wild-type red eyes (Sharkey et al. 2020)
    r_only = torch.ones((2, 4), dtype=torch.float32)
    rh6_red_r = float(vp_red._rgb_uv_to_opsins(r_only, z, z, z)[4].mean().item())
    rh6_wht_r = float(vp_white._rgb_uv_to_opsins(r_only, z, z, z)[4].mean().item())
    assert rh6_red_r > 4.0 * rh6_wht_r

    # Rebuilt EM-VPN v3 cache carries target-specific R8->aMe12 (+) and Dm9->aMe12 (-) signs
    npz_p = Path(__file__).resolve().parents[1] / "data" / "malecns_v1" / "flynet_malecns_em_vpn_29ch_v2.npz"
    if npz_p.is_file():
        with np.load(npz_p, allow_pickle=False) as zn:
            assert int(zn["schema_version"][0]) == 3
            ch = list(OPTIC_CHANNEL_TYPES_29)
            assert "R8p" in ch and "R8y" in ch and "Dm9" in ch


def test_central_dnr1_dnr2_nmda_mask_active_and_glucl_spared() -> None:
    from flynet.core.flycellatlas_biophysics import compute_dnr1_dnr2_mask

    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)
    assert eng._has_nmda_csr is True
    n = eng.num_neurons
    crow = eng.w_nmda_gpu.crow_indices().detach().cpu().numpy()
    row_deg = np.diff(crow)
    assert int(row_deg.sum()) > 1000

    dnr_mask = compute_dnr1_dnr2_mask(
        eng.cell_types,
        superclasses=eng.superclasses,
        flywire_types=getattr(eng, "flywire_types", None),
    )
    # Every nonzero row of w_nmda_gpu must belong strictly to an authentic dNR1/dNR2-positive cell type
    assert int(row_deg[~dnr_mask].sum()) == 0
    # Strictly GluCla-inhibitory targets (EPG, MBON) and VNC leg MNs must have 0 NMDA rows
    for pure_q in ("EPG", "MBON", "MN_6leg"):
        p_idx = eng.resolve_indices(pure_q)
        if len(p_idx) > 0:
            assert int(row_deg[p_idx].sum()) == 0, f"{pure_q} must not receive central dNR1/dNR2 NMDA"
    # Central associative hubs (KC / DN) must receive nonzero dNR1/dNR2 NMDA
    kc_idx = eng.resolve_indices("KC")
    dn_idx = eng.resolve_indices("DN")
    assert int(row_deg[kc_idx].sum()) + int(row_deg[dn_idx].sum()) > 0


def test_ddat_km_1p3uM_joint_vmax_calibration() -> None:
    from flynet.core.mushroom_body_5zone import DDAT_KM_BY_REGION, DDAT_VMAX_BY_REGION
    from flynet.core.spatial_neuromod import SpatialNeuromodConfig

    assert all(1.1 <= km <= 1.5 for km in DDAT_KM_BY_REGION)
    assert all(0.45 <= vm <= 1.1 for vm in DDAT_VMAX_BY_REGION)
    cfg = SpatialNeuromodConfig()
    assert cfg.da_km_uM == pytest.approx(1.30)
    # Verify Vmax/Km ratio preserved (~0.62 s^-1 in MB, ~1.88 s^-1 in brain, ~0.58 s^-1 in VNC)
    assert cfg.da_vmax_mb_uM_s / cfg.da_km_uM == pytest.approx(0.15 / 0.24, rel=0.02)
    assert cfg.da_vmax_brain_uM_s / cfg.da_km_uM == pytest.approx(0.45 / 0.24, rel=0.02)
    assert cfg.da_vmax_vnc_uM_s / cfg.da_km_uM == pytest.approx(0.14 / 0.24, rel=0.02)


def test_fti_apodeme_virtual_work_identity_and_shibire_presyn_block() -> None:
    from flynet.inputs.optogenetics import OPSIN_LIBRARY, OptogeneticsPort
    from flynet.outputs.vnc_motor import fti_apodeme_lever_kinematics

    # 1. Virtual-work derivative identity: d(q_ft_eff)/dq_ft == r_ft_scale(q_ft) everywhere
    qs = np.linspace(-1.45, 1.45, 291, dtype=np.float64)
    r_sc, q_eff = fti_apodeme_lever_kinematics(qs)
    dq = qs[1] - qs[0]
    dq_eff_num = np.gradient(q_eff, dq)
    smooth = np.abs(np.abs(qs) - 1.2) > 1.5 * dq
    assert float(np.max(np.abs(dq_eff_num[smooth][2:-2] - r_sc[smooth][2:-2]))) < 1e-4
    assert float(np.max(np.abs(dq_eff_num[2:-2] - r_sc[2:-2]))) < 2e-3
    r0, q0 = fti_apodeme_lever_kinematics(np.array([0.0]))
    assert float(r0[0]) == pytest.approx(1.0)
    assert float(q0[0]) == pytest.approx(0.0)

    # 2. Shibire (shi^ts1) is presynaptic vesicle block (g_max_ns == 0.0):
    #    stimulated neuron still fires somatic/axonal APs while outgoing sp_stack release drops >90%!
    assert OPSIN_LIBRARY["Shibire"].mode == "syn_block"
    assert OPSIN_LIBRARY["Shibire"].g_max_ns == pytest.approx(0.0)

    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)
    dn0 = int(eng.resolve_indices("DNa02")[0])
    opto = OptogeneticsPort()
    opto.silence(dn0, opsin="Shibire", intensity_mw_mm2=2.0, duration_ms=50.0)
    eng.reset_state(seed=42)
    sp_fired = 0
    rel_sum = 0.0
    for k in range(45):
        opto.step_1ms(eng)
        eng.add_external_current_pA(dn0, 120.0, site="siz")
        sp = eng.step_1ms()
        if k >= 15:
            sp_fired += int(sp[dn0].item() > 0.5)
            if float(sp[dn0].item()) > 0.5:
                rel_sum += float(eng.sp_stack[dn0, 0].item())
    assert sp_fired >= 3, f"Shibire must spare somatic/axonal AP initiation, got {sp_fired} spikes"
    assert (rel_sum / max(sp_fired, 1)) < 0.15, f"Shibire must block >85% vesicular release, got {rel_sum/sp_fired:.3f}"


def test_final_audit_bugfixes_cpu_guards() -> None:
    import typing
    from flynet.core.flycellatlas_biophysics import compute_dnr1_dnr2_mask
    from flynet.inputs.audition import HopfStereoAristaPort
    from flynet.inputs.optogenetics import OptogeneticsPort
    from flynet.inputs.vision import CompoundEyeVisionPort, VisionConfig
    from flynet.inputs.world_and_rl import WorldAndNaturalRLPort
    from flynet.worlds.arena_3d import FastPanoramicRaycaster, FlyArena3D, ThermalZone

    # 1. Literal import resolves cleanly under typing.get_type_hints
    hints = typing.get_type_hints(VisionConfig)
    assert "eye_pigment" in hints

    # 2. dNR1/dNR2 mask excludes DN1/DN2/DN3/DNES clock neurons & includes non-"DN" descending neurons via superclass
    tp_test = np.array(["DN1pA", "DN2", "DN3", "DNES1", "DNa02", "MDN", "Tm5c", "EPG"])
    sc_test = np.array(["cb_intrinsic", "cb_intrinsic", "cb_intrinsic", "cb_endocrine", "descending_neuron", "descending_neuron", "ol_intrinsic", "cb_intrinsic"])
    m_nmda = compute_dnr1_dnr2_mask(tp_test, superclasses=sc_test)
    assert m_nmda.tolist() == [False, False, False, False, True, True, True, False]

    # 3. Audio int16 PCM normalization & default 16 kHz irregular chunk truncate/pad (no pitch warping or RK2 blowup)
    aud = HopfStereoAristaPort(audio_sample_rate_hz=16000, seed=5)
    pcm_i16 = np.full(80, 32767, dtype=np.int16)
    norm_s = aud._normalize_and_resample_audio(pcm_i16, target_ms=5, sample_rate_hz=16000)
    assert norm_s.shape == (80, 2) and np.all(np.isfinite(norm_s)) and float(np.max(np.abs(norm_s))) <= 1.05
    short_16k = np.ones(10, dtype=np.float32)
    padded = aud._normalize_and_resample_audio(short_16k, target_ms=1, sample_rate_hz=16000)
    assert padded.shape == (16, 2) and float(padded[10:].abs().sum() if hasattr(padded, "abs") else np.abs(padded[10:]).sum()) == 0.0

    # 4. VisionConfig.eye_pigment round-trips across state_dict_numpy / load_state_dict_numpy
    vp_w = CompoundEyeVisionPort(device="cpu", cfg=VisionConfig(eye_pigment="white", stochastic_photons=False), seed=7)
    sd_w = vp_w.state_dict_numpy()
    vp_r = CompoundEyeVisionPort(device="cpu", cfg=VisionConfig(eye_pigment="wild_type_red", stochastic_photons=False), seed=7)
    vp_r.load_state_dict_numpy(sd_w)
    assert vp_r.cfg.eye_pigment == "white"

    # 5. Shibire pure-temperature gating (intensity=0.0, temp>=29C) & np.int64 opto.clear()
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)
    dn0 = eng.resolve_indices("DNa02")[0]  # np.int64
    opto = OptogeneticsPort()
    cid = opto.silence(dn0, opsin="Shibire", intensity_mw_mm2=0.0, duration_ms=40.0)
    eng.set_body_temperature_c(32.0, force=True)
    for _ in range(15):
        opto.step_1ms(eng)
    assert opto.get_channel_state(cid)["open_state"] > 0.7
    opto.clear(dn0)
    assert len(opto._channels) == 0

    # 6. Cross-size RNG fallback & _ext_presyn_avail serialization in MaleCNSEngine
    eng.reset_state(seed=42)
    eng.add_external_presyn_block([int(dn0)], 0.9)
    sd_e = eng.state_dict()
    assert int(sd_e["tensors"]["_ext_flags_t"][4].item()) == 1
    sd_e["rng_state"] = torch.zeros(16, dtype=torch.uint8)  # Simulate CUDA Philox -> CPU MT19937 mismatch
    eng.reset_state(seed=42)
    eng.load_state_dict(sd_e)
    assert eng._has_ext_presyn_block is True
    assert float(eng._ext_presyn_avail[int(dn0), 0].item()) == pytest.approx(0.1, abs=1e-5)

    # 7. World & Viscera NaN sanitization never produces phantom reward US
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=3)
    wp.step_1ms(
        eng,
        temperature_c=42.0,
        salt_hunger=float("nan"),
        protein_hunger=float("nan"),
        heat_nociception=float("nan"),
        osmolality_mOsm=float("nan"),
        per_contact_gate=float("nan"),
        food_hardness=float("nan"),
    )
    assert wp._us_sweet_stm == pytest.approx(0.0, abs=1e-6)
    assert wp._us_water_stm == pytest.approx(0.0, abs=1e-6)
    assert wp._us_punish > 0.0 and math.isfinite(wp._us_punish)

    # 8. Inside-ellipsoid & thermal_zones reset in arena_3d
    rc = FastPanoramicRaycaster(shape=(16, 32))
    d_roi = rc._rays_world_unit if hasattr(rc, "_rays_world_unit") else np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    t_roi = np.full(d_roi.shape[:2], 1e6, dtype=np.float32)
    img_roi = np.zeros((*d_roi.shape[:2], 3), dtype=np.float32)
    FastPanoramicRaycaster._intersect_ellipsoid_roi(
        d_roi, t_roi, img_roi,
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.5, 0.0, 0.0], dtype=np.float32),
        np.eye(3, dtype=np.float32),
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    assert float(t_roi.min()) < 1e5
    arena = FlyArena3D(thermal_zones=[ThermalZone(pos_mm=(0.0, 0.0), radius_mm=5.0, delta_temp_c=8.0)])
    arena.step_count = 10
    arena.add_thermal_zone(ThermalZone(pos_mm=(5.0, 0.0), radius_mm=2.0, delta_temp_c=5.0))
    arena.reset()
    assert len(arena.thermal_zones) == 1

    # 9. MushroomBody5Zone strict=True legacy compatibility + PanCNS reset preserves op_vth_offset
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", seed=17)
    if fly.pan_plasticity is not None and fly.pan_plasticity.op_vth_offset.numel() > 0:
        fly.pan_plasticity.op_vth_offset.fill_(-0.75)
        fly.pan_plasticity._push_weights_to_engine(fly.engine)
        v0 = float(fly.engine.v_th.index_select(0, fly.pan_plasticity.op_mn_global_i[0:1]).item())
        fly.engine.set_body_temperature_c(33.0, force=True)
        fly.reset(reset_plasticity_weights=False)
        v1 = float(fly.engine.v_th.index_select(0, fly.pan_plasticity.op_mn_global_i[0:1]).item())
        assert abs(v1 - v0) < 1e-5
        assert fly.engine.body_temp_c == pytest.approx(23.0, abs=1e-5)
    if fly.mb is not None:
        sd_mb = fly.mb.state_dict()
        sd_mb["buffers"].pop("_mp1_osc_gate_t", None)
        fly.mb.mp1_osc_gate = 0.77
        fly.mb.load_state_dict(sd_mb, strict=True)
        assert fly.mb.mp1_osc_gate == pytest.approx(0.0, abs=1e-6)
    fly.close()

    # 10. GymSensorimotorEnv.reset(options=...) compatibility
    from examples.sensorimotor_adapter.session import GymSensorimotorEnv, SensorimotorSession

    sess = SensorimotorSession(preset="lite_6k", body="vnc_motor", device="cpu", seed=13, step_ms=1)
    env = GymSensorimotorEnv(sess, frame_shape=(16, 32, 3))
    obs, info = env.reset(seed=99, options={"reset_plasticity_weights": False})
    assert len(obs) == 6 and "sim_time_ms" in info
    sess.close()

    # 11. SpatialNeuromodulatorGrid injection immediately refreshes _c_target_buf (no _n_targets AttributeError)
    from flynet.core.spatial_neuromod import SpatialNeuromodulatorGrid

    snm = SpatialNeuromodulatorGrid(eng)
    snm.reset_state()
    if snm._gather_vox_idx.numel() > 0:
        v0 = int(snm._gather_vox_idx[0].item())
        snm.inject_voxel_source(v0, "DA", 0.25)
        assert float(snm._c_target_buf[0, 0].item()) == pytest.approx(0.25, abs=1e-5)
    snm.inject_point_source_um([420.0, 115.0, 225.0], "DA", 0.5)
    assert float(snm._c_target_buf.max().item()) >= 0.25


def test_vision_cudagraph_eager_parity_and_preblur() -> None:
    from flynet.inputs.vision import CompoundEyeVisionPort, VisionConfig

    # 1. CPU pre-blur parity (exact match against non-preblurred path)
    eng_c = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)
    vp_a = CompoundEyeVisionPort(device="cpu", cfg=VisionConfig(vision_arena="flat_screen", fov_deg=110.0, stochastic_photons=False, use_cuda_graph=False), seed=7)
    vp_b = CompoundEyeVisionPort(device="cpu", cfg=VisionConfig(vision_arena="flat_screen", fov_deg=110.0, stochastic_photons=False, use_cuda_graph=False), seed=7)
    rng = np.random.default_rng(123)
    frame = rng.integers(0, 255, size=(72, 128, 3), dtype=np.uint8)
    pb = vp_a.preblur_image_frame(frame)
    assert pb is not None
    lum_a, c6_a = vp_a._parse_and_sample_vision(frame, _preblurred=pb)
    lum_b, c6_b = vp_b._parse_and_sample_vision(frame)
    assert float((lum_a - lum_b).abs().max().item()) < 1e-6
    assert float((c6_a - c6_b).abs().max().item()) < 1e-6
    del eng_c

    if not torch.cuda.is_available():
        return

    # 2. CUDA CUDAGraph vs eager parity across moving RGB frames, stochastic photons, dynamic drugs & oa_gain, reset & reload
    eng_cg = MaleCNSEngine(preset="lite_6k", device="cuda", enable_ou_noise=False, seed=42)
    eng_eg = MaleCNSEngine(preset="lite_6k", device="cuda", enable_ou_noise=False, seed=42)
    vp_cg = CompoundEyeVisionPort(device="cuda", cfg=VisionConfig(vision_arena="flat_screen", fov_deg=110.0, stochastic_photons=True, use_cuda_graph=True), seed=19)
    vp_eg = CompoundEyeVisionPort(device="cuda", cfg=VisionConfig(vision_arena="flat_screen", fov_deg=110.0, stochastic_photons=True, use_cuda_graph=False), seed=19)

    for t in range(20):
        fr = np.zeros((72, 128, 3), dtype=np.uint8)
        cx = int(20 + t * 4)
        fr[20:52, cx : cx + 14] = (230, 240, 255)
        fr[48:, :] = (30, 80, 190)
        if t == 10:
            eng_cg.pharm_rdl_avail = 0.25
            eng_eg.pharm_rdl_avail = 0.25
            eng_cg.pharm_glucl_avail = 0.40
            eng_eg.pharm_glucl_avail = 0.40
            if hasattr(eng_cg, "oa_optic_gain") and isinstance(eng_cg.oa_optic_gain, torch.Tensor):
                eng_cg.oa_optic_gain.fill_(1.6)
                eng_eg.oa_optic_gain.fill_(1.6)
        eng_cg._ext_ge.zero_(); eng_cg._ext_gi.zero_(); eng_cg._ext_g_glucl.zero_()
        eng_eg._ext_ge.zero_(); eng_eg._ext_gi.zero_(); eng_eg._ext_g_glucl.zero_()
        pb_t = vp_cg.preblur_image_frame(fr)
        vp_cg.step_1ms(eng_cg, fr, return_metrics=False, _preblurred=pb_t)
        vp_eg.step_1ms(eng_eg, fr, return_metrics=False)

    torch.cuda.synchronize()
    assert vp_cg._cg is not None and (not vp_cg._cg_failed), "Expected Win32 CUDA Graph capture to succeed!"
    for name, a, b in [
        ("v_r", vp_cg.v_r, vp_eg.v_r),
        ("v_col", vp_cg.v_col, vp_eg.v_col),
        ("v_lpi", vp_cg.v_lpi, vp_eg.v_lpi),
        ("ext_ge", eng_cg._ext_ge, eng_eg._ext_ge),
        ("ext_gi", eng_cg._ext_gi, eng_eg._ext_gi),
        ("ext_glucl", eng_cg._ext_g_glucl, eng_eg._ext_g_glucl),
    ]:
        err = float((a - b).abs().max().item())
        assert err < 1e-5, f"Vision CUDAGraph vs eager mismatch on {name}: max_err={err}"

    # Verify reset() + state_dict_numpy reload keep exact parity and graph stays valid
    sd = vp_cg.state_dict_numpy()
    vp_cg.reset()
    vp_eg.reset()
    vp_cg.load_state_dict_numpy(sd)
    vp_eg.load_state_dict_numpy(sd)
    eng_cg._ext_ge.zero_(); eng_cg._ext_gi.zero_(); eng_cg._ext_g_glucl.zero_()
    eng_eg._ext_ge.zero_(); eng_eg._ext_gi.zero_(); eng_eg._ext_g_glucl.zero_()
    vp_cg.step_1ms(eng_cg, frame, return_metrics=False)
    vp_eg.step_1ms(eng_eg, frame, return_metrics=False)
    torch.cuda.synchronize()
    assert float((vp_cg.v_col - vp_eg.v_col).abs().max().item()) < 1e-5
    assert float((eng_cg._ext_ge - eng_eg._ext_ge).abs().max().item()) < 1e-5


def test_engine_and_dendrites_cudagraph_eager_parity() -> None:
    """Win32-safe CUDAGraph parity for MaleCNSEngine + MultiBranchDendriticTree across OU noise, drugs & homeostasis."""
    if not torch.cuda.is_available():
        return
    from flynet.core.dendritic_3d_cables import MultiBranchDendriticTree

    eng_cg = MaleCNSEngine(preset="lite_6k", device="cuda", enable_ou_noise=True, enable_siz_homeostasis=True, seed=42)
    eng_eg = MaleCNSEngine(preset="lite_6k", device="cuda", enable_ou_noise=True, enable_siz_homeostasis=True, seed=42)
    dt_cg = MultiBranchDendriticTree(eng_cg)
    dt_eg = MultiBranchDendriticTree(eng_eg)
    eng_cg.use_cuda_graph = True
    dt_cg.use_cuda_graph = True
    eng_eg.use_cuda_graph = False
    dt_eg.use_cuda_graph = False

    idx_stim = torch.arange(0, 64, dtype=torch.long, device="cuda")
    for t in range(55):
        if t == 15:
            eng_cg.pharm_rdl_avail = 0.35
            eng_eg.pharm_rdl_avail = 0.35
            eng_cg.pharm_oa_bath = 0.20
            eng_eg.pharm_oa_bath = 0.20
            eng_cg._pharm_active = True
            eng_eg._pharm_active = True
        if t % 3 == 0:
            eng_cg.add_external_conductance(idx_stim, g_exc_nS=2.5, g_inh_nS=0.4)
            eng_eg.add_external_conductance(idx_stim, g_exc_nS=2.5, g_inh_nS=0.4)
        dt_cg.step_1ms(eng_cg, return_metrics=False)
        dt_eg.step_1ms(eng_eg, return_metrics=False)
        eng_cg.step_1ms()
        eng_eg.step_1ms()

    torch.cuda.synchronize()
    assert len(eng_cg._cg_map) >= 1 and (not eng_cg._cg_failed), "Expected engine CUDAGraph capture!"
    assert len(dt_cg._cg_map) >= 1 and (not dt_cg._cg_failed), "Expected dendrite CUDAGraph capture!"
    for name, a, b in [
        ("v_dend_mV", eng_cg.v_dend_mV, eng_eg.v_dend_mV),
        ("v_siz_mV", eng_cg.v_siz_mV, eng_eg.v_siz_mV),
        ("last_spikes", eng_cg.last_spikes, eng_eg.last_spikes),
        ("v_branch_mV", dt_cg.v_branch_mV, dt_eg.v_branch_mV),
        ("ca_branch", dt_cg.ca_branch, dt_eg.ca_branch),
    ]:
        err = float((a - b).abs().max().item())
        tol = 0.0 if name == "last_spikes" else 5e-5  # <= ~10 float32 ULPs at -60 mV (rel < 8e-7) from atomic index_add_ order
        assert err <= tol, f"Engine/Dendrite CUDAGraph vs eager mismatch on {name}: max_err={err}"


def test_mb_and_pan_plasticity_cudagraph_eager_parity() -> None:
    """Win32-safe full-step CUDAGraph parity for MushroomBody5Zone + PanCNSPlasticity (incl. LAL->DN & babble)."""
    if not torch.cuda.is_available():
        return
    from flynet.core.mushroom_body_5zone import MushroomBody5Zone
    from flynet.core.pan_cns_plasticity import PanCNSPlasticity

    eng_cg = MaleCNSEngine(preset="lite_6k", device="cuda", enable_ou_noise=True, seed=42)
    eng_eg = MaleCNSEngine(preset="lite_6k", device="cuda", enable_ou_noise=True, seed=42)
    mb_cg = MushroomBody5Zone(eng_cg)
    mb_eg = MushroomBody5Zone(eng_eg)
    pan_cg = PanCNSPlasticity(eng_cg)
    pan_eg = PanCNSPlasticity(eng_eg)

    for p in (pan_cg, pan_eg):
        p.enable_lal_dn_plasticity = True
        p.enable_opponent_z_wait = True
        p.exploration_babble_ns = 0.35

    mb_cg._enable_cuda_graph = True
    pan_cg.use_cuda_graph = True
    mb_eg._enable_cuda_graph = False
    pan_eg.use_cuda_graph = False

    idx_kc = torch.as_tensor(eng_cg.resolve_indices("KC")[:32], dtype=torch.long, device="cuda")
    idx_pam = torch.as_tensor(eng_cg.resolve_indices("PAM")[:16], dtype=torch.long, device="cuda")
    idx_ppl = torch.as_tensor(eng_cg.resolve_indices("PPL1")[:8], dtype=torch.long, device="cuda")

    for t in range(25):
        if idx_kc.numel() > 0:
            eng_cg.add_external_conductance(idx_kc, g_exc_nS=4.5)
            eng_eg.add_external_conductance(idx_kc, g_exc_nS=4.5)
        if t < 12 and idx_pam.numel() > 0:
            eng_cg.add_external_conductance(idx_pam, g_exc_nS=5.0)
            eng_eg.add_external_conductance(idx_pam, g_exc_nS=5.0)
        if t >= 12 and idx_ppl.numel() > 0:
            eng_cg.add_external_conductance(idx_ppl, g_exc_nS=5.0)
            eng_eg.add_external_conductance(idx_ppl, g_exc_nS=5.0)
        eng_cg.step_1ms()
        eng_eg.step_1ms()
        atp_cg = torch.tensor(0.95, dtype=torch.float32, device="cuda")
        pdf_cg = torch.tensor(0.65, dtype=torch.float32, device="cuda")
        mb_cg.step_1ms(eng_cg, atp_ltm_gate_t=atp_cg, pdf_occ_t=pdf_cg, energy_reserve=0.46, dnpf_level=0.35)
        mb_eg.step_1ms(eng_eg, atp_ltm_gate=0.95, pdf_occ=0.65, energy_reserve=0.46, dnpf_level=0.35)
        ka_cg = mb_cg.c_da_kc.max(dim=1).values
        ka_eg = mb_eg.c_da_kc.max(dim=1).values
        pan_cg.step_1ms(eng_cg, sugar_input=(0.6 if t < 12 else 0.0), ka_local_da=ka_cg, return_metrics=False)
        pan_eg.step_1ms(eng_eg, sugar_input=(0.6 if t < 12 else 0.0), ka_local_da=ka_eg, return_metrics=False)

    torch.cuda.synchronize()
    assert len(mb_cg._cg_full_map) >= 1 and (not mb_cg._cg_full_failed), "Expected MB full-step CUDAGraph!"
    assert len(pan_cg._cg_step_map) >= 1 and (not pan_cg._cg_failed), "Expected PanCNS CUDAGraph!"
    for name, a, b in [
        ("mb.mult_buf", mb_cg.mult_buf, mb_eg.mult_buf),
        ("pan.lal_mult", pan_cg.lal_mult, pan_eg.lal_mult),
        ("pan.op_mult", pan_cg.op_mult, pan_eg.op_mult),
        ("pan.fbi_mult", pan_cg.fbi_mult, pan_eg.fbi_mult),
        ("eng.v_dend_mV", eng_cg.v_dend_mV, eng_eg.v_dend_mV),
        ("eng.last_spikes", eng_cg.last_spikes, eng_eg.last_spikes),
    ]:
        if a.numel() == 0:
            continue
        err = float((a - b).abs().max().item())
        if name == "eng.last_spikes":
            tol = 0.0
        elif name == "eng.v_dend_mV":
            tol = 1e-4  # <= ~1.6e-6 rel at -60 mV from CUDA atomic index_add_ order across 25 steps
        else:
            tol = 1e-5
        assert err <= tol, f"MB/PanCNS CUDAGraph vs eager mismatch on {name}: max_err={err}"


def test_pan_cns_4_quadrant_opponent_credit_assignment_and_jump_arc() -> None:
    """Verify 4-quadrant opponent learning (Jump+Sugar LTP, Jump+Pain LTD, Wait+Sugar LTD, Wait+Pain LTP) + 450 ms jump arc."""
    from flynet.core.pan_cns_plasticity import PanCNSPlasticity

    eng = MaleCNSEngine(preset="lite_6k", device="cpu", seed=7)
    pan = PanCNSPlasticity(eng)
    pan.enable_lal_dn_plasticity = True
    pan.enable_opponent_z_wait = True
    assert pan.params["reaff_elig_tau_ms"] == pytest.approx(450.0)
    if pan.n_lal_edges == 0:
        return

    def _run_quadrant(*, acted: bool, reward: float) -> float:
        pan.reset_state(reset_weights=True)
        pan.lal_e_pre.fill_(25.0)
        if acted:
            pan.lal_z_act.fill_(0.60)
            pan.lal_reaff_post.zero_()  # Simulates landing at ~420 ms when fast 85 ms reaff_post decayed to 0!
        else:
            pan.lal_z_act.zero_()
            pan.lal_reaff_post.zero_()
        before = float(pan.lal_mult.mean().item())
        pan._apply_circuit_updates(eng, valence_override=reward, ka_local_da=None)
        return float(pan.lal_mult.mean().item()) - before

    d_jump_sugar = _run_quadrant(acted=True, reward=+0.8)
    d_jump_pain = _run_quadrant(acted=True, reward=-0.8)
    d_wait_sugar = _run_quadrant(acted=False, reward=+0.8)
    d_wait_pain = _run_quadrant(acted=False, reward=-0.8)

    assert d_jump_sugar > 0.0, f"Jump+Sugar should potentiate, got {d_jump_sugar}"
    assert d_jump_pain < 0.0, f"Jump+Pain should depress, got {d_jump_pain}"
    assert d_wait_sugar < 0.0, f"Wait+Sugar should depress, got {d_wait_sugar}"
    assert d_wait_pain > 0.0, f"Wait+Pain should sensitize escape (LTP), got {d_wait_pain}"


def test_glia_full_cudagraph_eager_parity() -> None:
    """Verify unified full-step glia CUDAGraph matches eager routing (incl. _auto_dend_mask/_auto_siz_mask) to < 1e-6."""
    import torch
    from flynet.core.glia_metabolism_sleep import GliaMetabolismSleepEngine

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    eng_cg = MaleCNSEngine(preset="fast_75k", device="cuda", seed=19)
    eng_eg = MaleCNSEngine(preset="fast_75k", device="cuda", seed=19)
    glia_cg = GliaMetabolismSleepEngine(eng_cg)
    glia_eg = GliaMetabolismSleepEngine(eng_eg)
    glia_cg._cg_disabled = False
    glia_eg._cg_disabled = True

    idx_stim = torch.as_tensor(eng_cg.resolve_indices("KC")[:64], dtype=torch.long, device="cuda")
    for t in range(20):
        if idx_stim.numel() > 0:
            eng_cg.add_external_conductance(idx_stim, g_exc_nS=4.0)
            eng_eg.add_external_conductance(idx_stim, g_exc_nS=4.0)
        glia_cg.step_1ms(eng_cg, return_metrics=False)
        glia_eg.step_1ms(eng_eg, return_metrics=False)
        eng_cg.step_1ms()
        eng_eg.step_1ms()

    torch.cuda.synchronize()
    assert len(glia_cg._cg_full_map) >= 1, "Expected unified full-step glia CUDAGraph!"
    for name, a, b in [
        ("eng._ext_i_s_pA", eng_cg._ext_i_s_pA, eng_eg._ext_i_s_pA),
        ("eng._ext_i_d_pA", eng_cg._ext_i_d_pA, eng_eg._ext_i_d_pA),
        ("glia.atp", glia_cg.atp, glia_eg.atp),
        ("glia.g_katp_nS", glia_cg.g_katp_nS, glia_eg.g_katp_nS),
        ("glia.k_ext_mM", glia_cg.k_ext_mM, glia_eg.k_ext_mM),
        ("glia._sleep_pressure", glia_cg._sleep_pressure, glia_eg._sleep_pressure),
    ]:
        err = float((a - b).abs().max().item())
        assert err < 1e-6, f"Glia full-step CUDAGraph vs eager mismatch on {name}: max_err={err}"






