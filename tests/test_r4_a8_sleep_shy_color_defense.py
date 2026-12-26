"""Unit and live-circuit tests for ER5 slow-wave sleep, SHY, chromatic constancy, skylight CX, and defense.

Covers:
  1. Emergent `0.7-1.1 Hz` `ER5` (`Dmca1D`/`dNR1`/`dSK`) slow-wave oscillation in dark Stage-2 sleep
     (`er5_slow_wave_power > 0.15`, `ExR1` inhibited by `dFB`) and bright visual wake drive exciting
     `ExR1` while suppressing slow-wave power by `>= 65%`.
  2. Stage-2 `SHY` synaptic homeostasis (`apply_shy_sleep_downscaling`) downscaling wake-potentiated
     plastic weights while preserving relative rank order (`rank_corr > 0.99`) and protecting
     consolidated `Orb2` prion LTM (`drift < 1%`).
  3. Chromatic constancy (`Dm9`/von Kries + `Dm8`/`Tm5`/`Tm20`): `3x` illuminant shift produces
     `< 15 deg` hue shift with intact `Dm9` adaptation vs `> 40 deg` when ablated; dorsal UV/Green
     skylight gradient drives the 4th CX `ER->EPG` cue accurately (`< 20 deg` angular error).
  4. Context-dependent defensive choice (`GF`/`LC4` fast looming takeoff vs `LC6`/`LC9`/`LC31` &
     `DNp02/04/11` / `DNp09` slow/repeated looming freezing) and walking-speed shunting
     (`engine.set_locomotor_speed_mm_s(8.0)`) suppressing `DNp09` freezing (`standing >> running`).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from flynet.core.glia_metabolism_sleep import GliaMetabolismSleepEngine
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import MushroomBody5Zone
from flynet.core.pan_cns_plasticity import PanCNSPlasticity
from flynet.inputs.vision import CompoundEyeVisionPort, VisionConfig


def _ang_err_deg(a_rad: float, b_rad: float) -> float:
    return abs(math.degrees(math.atan2(math.sin(a_rad - b_rad), math.cos(a_rad - b_rad))))


def _spearman_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


@pytest.fixture(scope="module")
def lite_engine() -> MaleCNSEngine:
    return MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)


@pytest.fixture(scope="module")
def vision_port() -> CompoundEyeVisionPort:
    return CompoundEyeVisionPort(
        device="cpu",
        cfg=VisionConfig(
            vision_arena="spherical_360",
            enable_dm9_color_constancy=True,
            stochastic_photons=False,
            enable_microsaccades=False,
            enable_male_love_spot=False,
        ),
        seed=42,
    )


# ---------------------------------------------------------------------------
# 1. Emergent 0.7-1.1 Hz ER5 Slow-Wave Sleep & TuBu -> ExR1 Light Suppression
# ---------------------------------------------------------------------------
def test_er5_emergent_slow_wave_sleep_and_tubu_exr1_light_suppression(
    lite_engine: MaleCNSEngine,
) -> None:
    eng = lite_engine
    glia = GliaMetabolismSleepEngine(eng, dt_ms=1.0)
    assert glia.dfb_indices.numel() >= 10
    assert glia.exr1_indices.numel() >= 2
    assert glia.er5_indices.numel() >= 10
    assert glia.tubu_wake_indices.numel() >= 10

    # Phase 1: Dark Stage-2 sleep -> emergent 0.7-1.1 Hz ER5 slow waves & dFB inhibition of ExR1
    eng.reset_state(seed=42)
    glia.reset_state()
    glia.set_sleep_pressure(0.88)
    dark_powers = []
    for k in range(1650):
        glia.step_1ms(eng, is_sleeping=True, nemuri_level=0.45, visual_wake_drive=0.0, return_metrics=False)
        # Step live neural engine across sleep-circuit readout window
        if k >= 1520:
            eng.step_1ms()
        if k >= 1350:
            dark_powers.append(glia.er5_slow_wave_power)

    stage_dark = glia.sleep_stage
    hz_dark = glia.er5_slow_wave_hz
    pwr_dark = float(np.mean(dark_powers))
    exr1_dark = glia.exr1_wake_rate_hz
    dfb_dark = glia.dfb_firing_rate_hz

    assert stage_dark == 2, f"Expected Stage-2 deep slow-wave sleep, got stage={stage_dark}"
    assert 0.70 <= hz_dark <= 1.10, f"Expected ER5 slow-wave frequency in [0.7, 1.1] Hz, got {hz_dark:.3f} Hz"
    assert pwr_dark > 0.15, f"Expected ER5 slow-wave power > 0.15 in dark Stage-2 sleep, got {pwr_dark:.3f}"
    assert dfb_dark > 1.5 and exr1_dark < 2.0 and dfb_dark > exr1_dark, (
        f"Expected dFB active and ExR1 inhibited during dark sleep: dfb={dfb_dark:.2f} Hz, exr1={exr1_dark:.2f} Hz"
    )

    # Phase 2: Bright visual wake drive (TuBu -> ExR1) excites ExR1 & suppresses slow-wave power >= 65%
    bright_powers = []
    for k in range(1850):
        if k >= 1750:
            eng.add_external_conductance(glia.tubu_wake_indices, g_exc_nS=4.5)
        glia.step_1ms(eng, is_sleeping=True, nemuri_level=0.45, visual_wake_drive=1.0, return_metrics=False)
        if k >= 1750:
            eng.step_1ms()
            bright_powers.append(glia.er5_slow_wave_power)

    pwr_bright = float(np.mean(bright_powers))
    exr1_bright = glia.exr1_wake_rate_hz
    supp_frac = 1.0 - (pwr_bright / max(pwr_dark, 1e-6))

    assert exr1_bright > 25.0 and exr1_bright > exr1_dark + 20.0, (
        f"Bright visual wake drive must strongly excite ExR1: dark={exr1_dark:.2f} -> bright={exr1_bright:.2f} Hz"
    )
    assert supp_frac >= 0.65, (
        f"Bright visual wake drive must suppress ER5 slow-wave power by >= 65%, got "
        f"{supp_frac * 100.0:.1f}% (dark={pwr_dark:.3f} -> bright={pwr_bright:.3f})"
    )


# ---------------------------------------------------------------------------
# 2. Stage-2 SHY Synaptic Homeostasis (Rank Preservation & Orb2 LTM Protection)
# ---------------------------------------------------------------------------
def test_stage2_shy_sleep_downscaling_preserves_rank_and_protects_orb2_ltm(
    lite_engine: MaleCNSEngine,
) -> None:
    eng = lite_engine
    mb = MushroomBody5Zone(eng, dt_ms=1.0)
    pan = PanCNSPlasticity(eng, dt_ms=1.0)
    mb.reset_state(reset_weights=True, reset_traces=True)
    pan.reset_state(reset_weights=True)

    # (a) Mushroom Body: potentiated labile weights (within [w_init, w_max]) vs consolidated Orb2 LTM
    rng = np.random.default_rng(42)
    n_e = mb.n_edges
    assert n_e >= 200
    pot_span = max(0.10, float(mb.w_max - mb.w_init) * 0.92)
    pot_vals = mb.w_init + torch.from_numpy(rng.uniform(0.03, pot_span, size=n_e).astype(np.float32))
    mb.edge_w.copy_(pot_vals)
    orb2_mask = torch.zeros(n_e, dtype=torch.bool)
    orb2_mask[:40] = True
    mb.edge_orb2[orb2_mask] = 0.75  # Consolidated prion LTM (> 0.15 protection threshold)
    mb.edge_orb2[~orb2_mask] = 0.0

    w_before_unprot = mb.edge_w[~orb2_mask].detach().cpu().numpy().copy()
    w_before_orb2 = mb.edge_w[orb2_mask].detach().cpu().numpy().copy()

    mb.apply_shy_sleep_downscaling(delta_power=0.80, dt_s=4.0)

    w_after_unprot = mb.edge_w[~orb2_mask].detach().cpu().numpy()
    w_after_orb2 = mb.edge_w[orb2_mask].detach().cpu().numpy()

    assert float(w_after_unprot.mean()) < float(w_before_unprot.mean()) - 0.03, (
        f"SHY must downscale unprotected potentiated weights: "
        f"{float(w_before_unprot.mean()):.4f} -> {float(w_after_unprot.mean()):.4f}"
    )
    rank_corr_mb = _spearman_rank_corr(w_before_unprot, w_after_unprot)
    assert rank_corr_mb > 0.99, f"SHY must preserve relative weight rank (>0.99), got {rank_corr_mb:.6f}"

    orb2_rel_drift = float(np.max(np.abs(w_after_orb2 - w_before_orb2) / np.maximum(w_before_orb2, 1e-6)))
    assert orb2_rel_drift < 0.01, f"Consolidated Orb2 LTM drift must stay < 1%, got {orb2_rel_drift * 100.0:.3f}%"

    # (b) Pan-CNS plasticity SHY downscaling preserves relative rank while renormalizing toward 1.0
    assert pan.cx_mult.numel() >= 20
    cx_before = 1.0 + rng.uniform(0.15, 0.85, size=pan.cx_mult.numel()).astype(np.float32)
    pan.cx_mult.copy_(torch.from_numpy(cx_before))
    pan.apply_shy_sleep_downscaling(delta_power=0.80, dt_s=4.0)
    cx_after = pan.cx_mult.detach().cpu().numpy()
    assert float(cx_after.mean()) < float(cx_before.mean()) - 0.08
    assert _spearman_rank_corr(cx_before, cx_after) > 0.99


# ---------------------------------------------------------------------------
# 3. Chromatic Constancy (Dm9 / von Kries) & 4th CX Skylight UV/Green Cue
# ---------------------------------------------------------------------------
def test_chromatic_constancy_dm9_and_fourth_cx_skylight_cue(
    lite_engine: MaleCNSEngine,
    vision_port: CompoundEyeVisionPort,
) -> None:
    # (a) 3x illuminant shift: intact Dm9/von Kries < 15 deg hue shift vs ablated > 40 deg
    vp = vision_port
    vp.cfg.enable_dm9_color_constancy = True
    roi = (
        (np.abs(vp._ommatidia_az_rad_np) < math.radians(28.0))
        & (np.abs(vp._ommatidia_el_rad_np) < math.radians(22.0))
    )
    refl_hex = np.full((2, 721, 4), 0.35, dtype=np.float32)
    refl_hex[roi] = np.array([0.20, 0.45, 0.25, 0.55], dtype=np.float32)

    def _measure_hue_shift_deg(enable_dm9: bool) -> float:
        vp.cfg.enable_dm9_color_constancy = enable_dm9

        def _hue_angle(illuminant: tuple[float, float, float, float]) -> float:
            vp.reset()
            hx = np.clip(refl_hex * np.asarray(illuminant, dtype=np.float32)[None, None, :], 0.0, 5.0)
            l6, c6 = vp._parse_and_sample_vision(hx)
            for _ in range(165):
                vp._step_photoreceptors_1ms(l6, c6, stochastic=False)
            vec = vp.chromatic_hue_vector(roi_mask=roi)
            return math.atan2(float(vec[1]), float(vec[0]))

        a_neut = _hue_angle((1.0, 1.0, 1.0, 1.0))
        a_3x = _hue_angle((1.0, 3.0, 1.0, 1.0))
        return _ang_err_deg(a_3x, a_neut)

    shift_intact = _measure_hue_shift_deg(enable_dm9=True)
    shift_ablated = _measure_hue_shift_deg(enable_dm9=False)
    assert shift_intact < 15.0, f"Intact Dm9 color constancy hue shift must be < 15 deg, got {shift_intact:.2f} deg"
    assert shift_ablated > 40.0, f"Ablated Dm9 hue shift must be > 40 deg, got {shift_ablated:.2f} deg"

    # (b) Dorsal UV/Green skylight gradient drives the 4th CX ER->EPG compass cue (< 20 deg error)
    vp.cfg.enable_dm9_color_constancy = True
    eng = lite_engine
    pan = PanCNSPlasticity(eng, dt_ms=1.0)
    az_hex = vp._ommatidia_az_rad_np

    for target_deg in (90.0, -90.0):
        target_rad = math.radians(target_deg)
        c_az = np.cos(az_hex - target_rad)
        sky_hex = np.zeros((2, 721, 4), dtype=np.float32)
        sky_hex[:, :, 3] = 0.50 + 0.40 * c_az  # Dorsal UV azimuth peak
        sky_hex[:, :, 1] = 0.50 - 0.40 * c_az  # Opposite Green peak
        sky_hex[:, :, 2] = 0.20
        sky_hex[:, :, 0] = 0.15

        eng.reset_state(seed=42)
        pan.reset_state(reset_weights=True)
        vp.reset()
        for _ in range(65):
            vp.step_1ms(eng, vision=sky_hex, return_metrics=False)
            eng.step_1ms()
            pan.step_1ms(
                eng,
                sky_grad_degree=vp.sky_grad_degree,
                sky_grad_angle_rad=vp.sky_grad_angle_rad,
                return_metrics=False,
            )

        vp_err = _ang_err_deg(vp.sky_grad_angle_rad, target_rad)
        cx_hd, cx_str = eng.compute_cx_compass()
        cx_err = _ang_err_deg(cx_hd, target_rad)
        w4 = pan.cx_cue_weights_4

        assert vp.sky_grad_degree > 0.20
        assert vp_err < 20.0, f"Skylight decoder error {vp_err:.2f} deg >= 20 deg for target {target_deg:+.0f} deg"
        assert w4[3] > 0.35, f"Expected 4th CX skylight cue weight > 0.35, got {w4}"
        assert cx_str > 0.25 and cx_err < 20.0, (
            f"CX EPG compass failed to lock onto dorsal skylight azimuth {target_deg:+.0f} deg: "
            f"cx_hd={math.degrees(cx_hd):+.2f} deg (err={cx_err:.2f} deg, strength={cx_str:.3f})"
        )


# ---------------------------------------------------------------------------
# 4. Context-Dependent Defensive Choice & Walking-Speed Shunting of DNp09
# ---------------------------------------------------------------------------
def test_context_dependent_defensive_choice_and_walking_speed_dnp09_shunt(
    lite_engine: MaleCNSEngine,
    vision_port: CompoundEyeVisionPort,
) -> None:
    eng = lite_engine
    vp = vision_port
    vp.cfg.enable_dm9_color_constancy = True
    bg = np.full((48, 96, 3), 200, dtype=np.uint8)
    yy, xx = np.ogrid[:48, :96]

    def _disk_frame(r: float) -> np.ndarray:
        fr = bg.copy()
        for cx in (26, 70):
            fr[(yy - 24) ** 2 + (xx - cx) ** 2 <= r * r] = 10
        return fr

    gf_idx = eng.resolve_indices("DNp01_GF")
    lc4_idx = eng.resolve_indices("LC4")
    lc6_idx = eng.resolve_indices("LC6")
    lc9_idx = eng.resolve_indices("LC9")
    lc31_idx = eng.resolve_indices("LC31")
    long_idx = eng.resolve_indices("DNp02_04_11")
    dnp09_idx = eng.resolve_indices("DNp09")
    assert all(len(a) >= 2 for a in (gf_idx, lc4_idx, lc6_idx, lc9_idx, lc31_idx, long_idx, dnp09_idx))

    # (a) Fast looming recruits LC4 + Giant Fiber (DNp01_GF) short-latency takeoff
    eng.reset_state(seed=42)
    vp.reset()
    for _ in range(18):
        vp.step_1ms(eng, vision=bg, return_metrics=False)
        eng.step_1ms()

    fast_sp = {k: 0 for k in ("gf", "lc4", "lc6", "lc9", "lc31", "long", "dnp09")}
    for t in range(35):
        r = 2.0 + 18.0 * ((t / 34.0) ** 2)
        vp.step_1ms(eng, vision=_disk_frame(r), return_metrics=False)
        s = eng.step_1ms()
        for k, idx in (
            ("gf", gf_idx), ("lc4", lc4_idx), ("lc6", lc6_idx),
            ("lc9", lc9_idx), ("lc31", lc31_idx), ("long", long_idx), ("dnp09", dnp09_idx),
        ):
            fast_sp[k] += int(s[idx].sum().item())
    fast_choice = eng.defensive_choice
    fast_gf_rate = float(eng.defensive_state[0].item())

    assert fast_sp["lc4"] > 50 and fast_sp["gf"] >= 1
    assert fast_gf_rate > 15.0 and fast_choice == "short_takeoff"
    assert fast_sp["dnp09"] == 0

    # (b) Slow/repeated looming strongly recruits LC6/LC9/LC31 threat accumulators, DNp02/04/11 & DNp09
    eng.reset_state(seed=42)
    vp.reset()
    for _ in range(18):
        vp.step_1ms(eng, vision=bg, return_metrics=False)
        eng.step_1ms()

    slow_sp = {k: 0 for k in ("gf", "lc4", "lc6", "lc9", "lc31", "long", "dnp09")}
    for _cyc in range(3):
        for t in range(65):
            r = 2.0 + 13.0 * (t / 64.0)
            vp.step_1ms(eng, vision=_disk_frame(r), return_metrics=False)
            s = eng.step_1ms()
            for k, idx in (
                ("gf", gf_idx), ("lc4", lc4_idx), ("lc6", lc6_idx),
                ("lc9", lc9_idx), ("lc31", lc31_idx), ("long", long_idx), ("dnp09", dnp09_idx),
            ):
                slow_sp[k] += int(s[idx].sum().item())
        for _ in range(8):
            vp.step_1ms(eng, vision=bg, return_metrics=False)
            s = eng.step_1ms()
            for k, idx in (
                ("gf", gf_idx), ("lc4", lc4_idx), ("lc6", lc6_idx),
                ("lc9", lc9_idx), ("lc31", lc31_idx), ("long", long_idx), ("dnp09", dnp09_idx),
            ):
                slow_sp[k] += int(s[idx].sum().item())

    assert slow_sp["lc6"] > 1.6 * fast_sp["lc6"]
    assert slow_sp["lc9"] > 4.0 * max(fast_sp["lc9"], 1)
    assert slow_sp["lc31"] > 15 and slow_sp["lc31"] > fast_sp["lc31"]
    assert slow_sp["long"] > 1.5 * max(fast_sp["long"], 1)
    assert slow_sp["dnp09"] >= 1

    # (c) Walking speed (8.0 mm/s) shunts DNp09 freezing (standing >> running)
    def _run_dnp09_at_speed(speed_mm_s: float) -> tuple[int, float, str]:
        eng.reset_state(seed=42)
        eng.set_locomotor_speed_mm_s(speed_mm_s)
        assert eng.locomotor_speed_mm_s == pytest.approx(speed_mm_s, abs=1e-6)
        sp_cnt = 0
        for _ in range(55):
            eng.add_external_conductance(dnp09_idx, g_exc_nS=3.5)
            s = eng.step_1ms()
            sp_cnt += int(s[dnp09_idx].sum().item())
        return sp_cnt, float(eng.defensive_state[2].item()), eng.defensive_choice

    sp_stand, rate_stand, choice_stand = _run_dnp09_at_speed(0.0)
    sp_run, rate_run, choice_run = _run_dnp09_at_speed(8.0)

    assert sp_stand >= 10 and rate_stand > 30.0 and choice_stand == "freeze"
    assert sp_run <= 0.15 * sp_stand and rate_run <= 0.15 * rate_stand
    assert choice_run != "freeze"
