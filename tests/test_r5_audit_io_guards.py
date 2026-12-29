"""Regression tests for Audit Pass 2 I/O, checkpoint, and sensory-guard fixes (FlyNet v1.5)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.inputs.audition import HopfStereoAristaPort
from flynet.inputs.vision import CompoundEyeVisionPort, DorsalOcelliPort, N_HEX_COLS
from flynet.inputs.world_and_rl import WorldAndNaturalRLPort
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort
from flynet.outputs.vnc_motor import HeadlessVNCMotorPort


@pytest.fixture(scope="module")
def lite_engine() -> MaleCNSEngine:
    return MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)


def test_nan_inf_saccade_efference_copy_guard(lite_engine: MaleCNSEngine) -> None:
    """NaN/Inf saccade_omega_ec_rad_s must return 0.0 and never poison engine currents/conductances."""
    eng = lite_engine
    vp = CompoundEyeVisionPort(device="cpu", seed=7)
    vp._ensure_engine_bindings(eng)
    assert vp._lptc_ec_idx.numel() > 0, "Expected bound LPTC efference-copy indices on lite_6k"

    for bad_omega in (
        (float("nan"), 0.0, 5.0),
        (0.0, float("inf"), 0.0),
        (0.0, 0.0, float("-inf")),
        (float("nan"), float("nan"), float("nan")),
        (1.0, 2.0),  # too short
    ):
        eng._ext_ge.zero_()
        eng._ext_gi.zero_()
        eng._ext_i_d_pA.zero_()
        g_max = vp._inject_lptc_saccade_efference_copy(eng, bad_omega, oa_gain=1.0)
        assert float(g_max.item()) == 0.0
        assert bool(torch.all(torch.isfinite(eng._ext_ge)).item())
        assert bool(torch.all(torch.isfinite(eng._ext_gi)).item())
        assert bool(torch.all(torch.isfinite(eng._ext_i_d_pA)).item())
        assert float(eng._ext_gi.abs().max().item()) == 0.0
        assert float(eng._ext_i_d_pA.abs().max().item()) == 0.0

    # Valid finite saccade still injects cleanly when diagnostic EC is explicitly enabled
    vp.cfg.enable_diagnostic_saccade_ec = True
    eng._ext_gi.zero_()
    eng._ext_i_d_pA.zero_()
    g_valid = vp._inject_lptc_saccade_efference_copy(eng, (0.0, 0.0, 8.0), oa_gain=1.0)
    assert math.isfinite(float(g_valid.item())) and float(g_valid.item()) > 0.0
    assert float(eng._ext_i_d_pA.abs().max().item()) > 0.0


def test_vision_cross_device_rng_reload_and_legacy_state_cleanup(lite_engine: MaleCNSEngine) -> None:
    """Mismatched RNG state sizes must never crash, and absent legacy keys must reset cleanly."""
    eng = lite_engine
    vp = CompoundEyeVisionPort(device="cpu", seed=19)
    vp.cfg.stochastic_photons = True
    for step_i in range(25):
        bar = np.zeros((24, 48, 3), dtype=np.uint8)
        x0 = (step_i * 2) % 48
        bar[:, x0 : min(48, x0 + 8), 1] = 240
        vp.step_1ms(eng, vision=bar, p1_arousal=1.0, return_metrics=False)

    # Confirm port has been driven well away from dark equilibrium
    assert float((vp.v_lpi - vp._dark_snapshot["v_lpi"]).abs().max().item()) > 1e-4

    sd = vp.state_dict_numpy()

    # 1) Cross-device RNG reload simulation: 16-byte CUDA Philox state into 5056-byte CPU Generator
    sd_cross = dict(sd)
    sd_cross["rng_state"] = np.arange(16, dtype=np.uint8)
    vp.load_state_dict_numpy(sd_cross)
    expected_gen = torch.Generator(device="cpu")
    expected_gen.manual_seed(int(vp.seed))
    assert torch.equal(vp._gen.get_state(), expected_gen.get_state())

    # 2) Same-size corrupt MT19937 state triggers RuntimeError guard -> deterministic manual_seed fallback
    sd_bad = dict(sd)
    bad_rng = np.full(vp._gen.get_state().numel(), 255, dtype=np.uint8)
    sd_bad["rng_state"] = bad_rng
    vp.load_state_dict_numpy(sd_bad)
    assert torch.equal(vp._gen.get_state(), expected_gen.get_state())

    # If CUDA is available, also verify real CPU <-> CUDA cross-device reload
    if torch.cuda.is_available():
        vp_gpu = CompoundEyeVisionPort(device="cuda", seed=19)
        vp_gpu.load_state_dict_numpy(sd)  # CPU -> CUDA
        sd_gpu = vp_gpu.state_dict_numpy()
        vp.load_state_dict_numpy(sd_gpu)  # CUDA -> CPU
        del vp_gpu
        torch.cuda.empty_cache()

    # 3) Legacy checkpoint load into already-stepped port resets missing state tensors & preserves v_dm9 fallback
    bright = np.full((24, 48, 3), 220, dtype=np.uint8)
    vp_dirty = CompoundEyeVisionPort(device="cpu", seed=19)
    for _ in range(20):
        vp_dirty.step_1ms(eng, vision=bright, p1_arousal=1.0, return_metrics=False)
    vp_dirty.u_threat_lp.fill_(0.77)
    vp_dirty._pc1_arousal_lp.fill_(18.5)
    vp_dirty.v_dm9_p.fill_(-12.0)
    vp_dirty.v_dm9_y.fill_(-15.0)
    vp_dirty._last_tau_bump_t.fill_(3.2)

    legacy = dict(sd)
    saved_v_dm9 = legacy["v_dm9"].copy()
    for drop_k in ("v_lpi", "r_lpi_eq", "_pc1_arousal_lp", "u_threat_lp", "v_dm9_p", "v_dm9_y", "last_tau_bump_ms"):
        legacy.pop(drop_k, None)

    vp_dirty.load_state_dict_numpy(legacy)
    assert torch.allclose(vp_dirty.v_lpi, vp_dirty._dark_snapshot["v_lpi"])
    assert torch.allclose(vp_dirty.r_lpi_eq, vp_dirty._r_lpi_eq_dark)
    assert torch.allclose(vp_dirty.u_threat_lp, vp_dirty._dark_snapshot["u_threat_lp"])
    assert float(vp_dirty._pc1_arousal_lp.item()) == 0.0
    assert abs(float(vp_dirty._last_tau_bump_t.item()) - 8.5) < 1e-6
    assert np.allclose(vp_dirty.v_dm9_p.cpu().numpy(), saved_v_dm9)
    assert np.allclose(vp_dirty.v_dm9_y.cpu().numpy(), saved_v_dm9)

    # When v_dm9 is also absent, v_dm9 / v_dm9_p / v_dm9_y all reset to dark snapshot
    legacy_no_dm9 = dict(legacy)
    legacy_no_dm9.pop("v_dm9", None)
    vp_dirty.v_dm9_p.fill_(-5.0)
    vp_dirty.v_dm9_y.fill_(-5.0)
    vp_dirty.load_state_dict_numpy(legacy_no_dm9)
    assert torch.allclose(vp_dirty.v_dm9_p, vp_dirty._dark_snapshot["v_dm9_p"])
    assert torch.allclose(vp_dirty.v_dm9_y, vp_dirty._dark_snapshot["v_dm9_y"])


def test_ocelli_3d_bilateral_hex_rgba_uv_parity_and_r_head_guard() -> None:
    """DorsalOcelliPort handles (2, 721, C), uint8 RGBA vs float32 RGB+UV parity, and bad R_head_world."""
    oc = DorsalOcelliPort()
    vp = CompoundEyeVisionPort(device="cpu", seed=3)

    # 1) (2, 721, 3) bilateral hex matches (2, 721) exact [L, 0.5*(L+R), R]
    hex_3 = np.zeros((2, N_HEX_COLS, 3), dtype=np.float32)
    hex_3[0, :, 2] = 0.90  # Left eye blue -> 0.80 * 0.90 = 0.72
    hex_3[1, :, 2] = 0.20  # Right eye blue -> 0.80 * 0.20 = 0.16
    hex_2 = np.zeros((2, N_HEX_COLS), dtype=np.float32)
    hex_2[0, :] = 0.80 * 0.90
    hex_2[1, :] = 0.80 * 0.20
    irr_3 = oc.extract_dorsal_irradiance(vision=hex_3)
    irr_2 = oc.extract_dorsal_irradiance(vision=hex_2)
    expected = np.array([0.72, 0.5 * (0.72 + 0.16), 0.16], dtype=np.float64)
    assert np.allclose(irr_3, expected, atol=1e-6)
    assert np.allclose(irr_3, irr_2, atol=1e-6)

    # (2, 721, 4) float32 RGB+UV weights ch3 as UV; (2, 721, 4) uint8 RGBA ignores ch3 alpha
    hex_4_f = np.zeros((2, N_HEX_COLS, 4), dtype=np.float32)
    hex_4_f[0, :, 3] = 1.0
    hex_4_f[1, :, 3] = 0.2
    irr_4_f = oc.extract_dorsal_irradiance(vision=hex_4_f)
    assert np.allclose(irr_4_f, np.array([0.34, 0.5 * (0.34 + 0.068), 0.068]), atol=1e-6)

    hex_4_u8 = np.zeros((2, N_HEX_COLS, 4), dtype=np.uint8)
    hex_4_u8[:, :, 3] = 255
    assert np.allclose(oc.extract_dorsal_irradiance(vision=hex_4_u8), np.zeros(3), atol=1e-12)

    # 2) uint8 (H, W, 4) RGBA vs uint8 (H, W, 3) RGB parity across BOTH ports, vs float32 (H, W, 4) RGB+UV
    rng = np.random.default_rng(123)
    rgb_u8 = rng.integers(0, 256, size=(24, 48, 3), dtype=np.uint8)
    rgba_u8 = np.concatenate([rgb_u8, np.full((24, 48, 1), 255, dtype=np.uint8)], axis=2)

    assert np.allclose(
        oc.extract_dorsal_irradiance(vision=rgba_u8),
        oc.extract_dorsal_irradiance(vision=rgb_u8),
        atol=1e-12,
    )
    lum_rgb, ch_rgb = vp._parse_and_sample_vision(rgb_u8)
    lum_rgba, ch_rgba = vp._parse_and_sample_vision(rgba_u8)
    assert torch.allclose(lum_rgb, lum_rgba, atol=1e-6)
    assert torch.allclose(ch_rgb, ch_rgba, atol=1e-6)

    # Opaque black uint8 RGBA screenshot must yield 0.0 ocelli irradiance (not 0.34!)
    black_rgba = np.zeros((24, 48, 4), dtype=np.uint8)
    black_rgba[:, :, 3] = 255
    assert np.allclose(oc.extract_dorsal_irradiance(vision=black_rgba), np.zeros(3), atol=1e-12)
    assert np.allclose(oc.extract_dorsal_irradiance(vision=torch.from_numpy(black_rgba)), np.zeros(3), atol=1e-12)

    # Float32 RGB+UV with UV=1.0 still activates ocelli (0.34) & compound-eye Rh3
    uv_f32 = np.zeros((24, 48, 4), dtype=np.float32)
    uv_f32[:, :, 3] = 1.0
    assert np.allclose(oc.extract_dorsal_irradiance(vision=uv_f32), np.full(3, 0.34), atol=1e-6)
    assert np.allclose(oc.extract_dorsal_irradiance(vision=torch.from_numpy(uv_f32)), np.full(3, 0.34), atol=1e-6)

    # 3) R_head_world shape & finiteness guard
    for bad_r in (
        np.zeros((2, 2), dtype=np.float64),
        np.array([1.0, 2.0, 3.0]),
        np.full((3, 3), np.nan, dtype=np.float64),
        np.diag([1.0, np.inf, 1.0]),
    ):
        irr = oc.extract_dorsal_irradiance(R_head_world=bad_r)
        assert irr.shape == (3,)
        assert np.all(np.isfinite(irr))
        assert np.allclose(irr, np.array([0.35, 0.35, 0.35]), atol=1e-12)

    # Valid (3, 3) rolled rotation matrix still modulates L vs R ocelli
    roll = 0.4
    r_roll = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(roll), -math.sin(roll)], [0.0, math.sin(roll), math.cos(roll)]],
        dtype=np.float64,
    )
    irr_roll = oc.extract_dorsal_irradiance(R_head_world=r_roll)
    assert irr_roll[2] > irr_roll[0] + 0.15


def test_nan_tactile_and_bristle_inf_parity(lite_engine: MaleCNSEngine) -> None:
    """NaN/Inf tactile never poisons _tactile_adapt, and _parse_bristle_touch handles +/-inf identically for dict/array."""
    wp = WorldAndNaturalRLPort(seed=5)
    info = wp.step_1ms(lite_engine, tactile=[float("nan"), float("inf"), float("-inf"), 0.5, 2.0, -1.0])
    assert np.all(np.isfinite(wp._tactile_adapt))
    assert wp._tactile_adapt[0] == 0.0
    assert wp._tactile_adapt[1] > 0.0
    assert wp._tactile_adapt[2] == 0.0
    assert wp._tactile_adapt[3] > 0.0
    assert wp._tactile_adapt[4] > 0.0
    assert wp._tactile_adapt[5] == 0.0
    assert math.isfinite(float(info["g_tactile_mean_nS"]))

    d_in = {
        "eye_head_L": float("inf"),
        "eye_head_R": float("-inf"),
        "antenna_L": float("nan"),
        "antenna_R": 0.6,
        "notum_L": 1.8,
        "notum_R": -0.5,
    }
    a_in = np.array([np.inf, -np.inf, np.nan, 0.6, 1.8, -0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u_dict = WorldAndNaturalRLPort._parse_bristle_touch(d_in)
    u_arr = WorldAndNaturalRLPort._parse_bristle_touch(a_in)
    assert np.array_equal(u_dict, u_arr)
    assert u_arr[0] == 0.0 and u_arr[1] == 0.0 and u_arr[2] == 0.0
    assert u_arr[3] == pytest.approx(0.6)
    assert u_arr[4] == pytest.approx(1.0)
    assert u_arr[5] == 0.0


def test_audition_empty_antennal_contact_guard(lite_engine: MaleCNSEngine) -> None:
    """Passing antennal_contact=[] safely treats contact as 0.0 instead of raising IndexError."""
    aud_a = HopfStereoAristaPort(seed=11)
    aud_b = HopfStereoAristaPort(seed=11)
    aud_a.cfg.enable_thermal_noise = False
    aud_b.cfg.enable_thermal_noise = False

    res_none = aud_a.step_1ms(lite_engine, antennal_contact=None)
    res_empty_list = aud_b.step_1ms(lite_engine, antennal_contact=[])
    assert res_empty_list["g_exc_jo_f_lr_nS"] == pytest.approx(res_none["g_exc_jo_f_lr_nS"])

    res_empty_arr = aud_b.step_1ms(lite_engine, antennal_contact=np.array([], dtype=np.float32))
    assert all(math.isfinite(v) for v in res_empty_arr["g_exc_jo_f_lr_nS"])

    res_nonfinite = aud_b.step_1ms(lite_engine, antennal_contact=[float("nan"), float("-inf")])
    assert all(math.isfinite(v) for v in res_nonfinite["g_exc_jo_f_lr_nS"])


def test_mujoco_and_vnc_legacy_checkpoint_cleanup_and_dt_recompute(lite_engine: MaleCNSEngine) -> None:
    """Legacy checkpoints must clear absent rate fields on MuJoCo/VNC ports and recompute VNC dt_ms decays."""
    # --- 1) MuJoCoFlyBodyPort ---
    mj = MuJoCoFlyBodyPort(mode="mujoco_treadmill", engine=lite_engine)
    mj._aux_rates_hz["groom_ant"] = 42.0
    mj._aux_rates_hz["groom_post"] = 31.0
    mj._aux_rates_hz["escape"] = 55.0
    mj._premotor_rates_hz["IN07B"] = 27.0
    mj._premotor_rates_hz["IN09A"] = 33.0
    mj._in09a_rate_hz_6[:] = 18.0
    mj._in19a_rate_hz_6[:] = 14.0
    mj._leg_mn_rate_hz[:] = 25.0
    mj._last_had_spike_stream = True
    mj._groom_neural_fraction = 1.0

    sd_mj = mj.state_dict_numpy()
    legacy_mj = {
        k: v
        for k, v in sd_mj.items()
        if k
        not in (
            "aux_keys",
            "aux_rates",
            "premotor_rates_hz",
            "in09a_rate_hz_6",
            "in19a_rate_hz_6",
            "leg_mn_rate_hz",
            "last_had_spike_stream",
            "groom_neural_fraction",
            "in09_19_rate_hz",
        )
    }
    mj.load_state_dict_numpy(legacy_mj)
    assert all(v == 0.0 for v in mj._aux_rates_hz.values())
    assert all(v == 0.0 for v in mj._premotor_rates_hz.values())
    assert np.all(mj._in09a_rate_hz_6 == 0.0)
    assert np.all(mj._in19a_rate_hz_6 == 0.0)
    assert np.all(mj._leg_mn_rate_hz == 0.0)
    assert mj._last_had_spike_stream is False
    assert mj._groom_neural_fraction == 0.0

    # Partial legacy aux_keys: present keys restored, omitted newer keys cleared
    mj._aux_rates_hz["groom_ant"] = 99.0
    partial_mj = dict(legacy_mj)
    partial_mj["aux_keys"] = np.array(["escape"], dtype="U64")
    partial_mj["aux_rates"] = np.array([12.5], dtype=np.float64)
    mj.load_state_dict_numpy(partial_mj)
    assert mj._aux_rates_hz["escape"] == pytest.approx(12.5)
    assert mj._aux_rates_hz["groom_ant"] == 0.0
    mj.close()

    # --- 2) HeadlessVNCMotorPort ---
    vnc = HeadlessVNCMotorPort(engine=lite_engine, dt_ms=1.0)
    vnc._eff_rates_hz["groom_ant"] = 44.0
    vnc._eff_rates_hz["escape"] = 60.0
    vnc._premotor_rates_hz["IN09A"] = 29.0
    vnc._in09a_rate_hz_6[:] = 21.0
    vnc._in19a_rate_hz_6[:] = 17.0

    sd_vnc = vnc.state_dict_numpy()
    legacy_vnc = {
        k: v
        for k, v in sd_vnc.items()
        if k
        not in (
            "eff_keys",
            "eff_rates",
            "premotor_rates_hz",
            "in09a_rate_hz_6",
            "in19a_rate_hz_6",
            "in09_19_rate_hz",
        )
    }
    legacy_vnc["dt_ms"] = np.array(2.5, dtype=np.float64)
    vnc.load_state_dict_numpy(legacy_vnc)

    assert all(v == 0.0 for v in vnc._eff_rates_hz.values())
    assert all(v == 0.0 for v in vnc._premotor_rates_hz.values())
    assert np.all(vnc._in09a_rate_hz_6 == 0.0)
    assert np.all(vnc._in19a_rate_hz_6 == 0.0)
    assert vnc.dt_ms == pytest.approx(2.5)

    ref_vnc = HeadlessVNCMotorPort(dt_ms=2.5)
    assert np.allclose(vnc._stp_fac_dec, ref_vnc._stp_fac_dec)
    assert np.allclose(vnc._stp_rec_dec, ref_vnc._stp_rec_dec)
    assert vnc._iia_dec == pytest.approx(ref_vnc._iia_dec)
    assert vnc._iib_dec == pytest.approx(ref_vnc._iib_dec)
    assert vnc._des_dec == pytest.approx(ref_vnc._des_dec)
    assert np.allclose(vnc._ca_dec, ref_vnc._ca_dec)

    # Partial legacy eff_keys: present keys restored, omitted newer keys cleared
    vnc._eff_rates_hz["groom_ant"] = 88.0
    partial_vnc = dict(legacy_vnc)
    partial_vnc["eff_keys"] = np.array(["escape"], dtype="U64")
    partial_vnc["eff_rates"] = np.array([19.0], dtype=np.float64)
    vnc.load_state_dict_numpy(partial_vnc)
    assert vnc._eff_rates_hz["escape"] == pytest.approx(19.0)
    assert vnc._eff_rates_hz["groom_ant"] == 0.0
