"""End-to-end physics, neuroethology, and zero-drift checkpoint tests for `flynet.worlds`."""
from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import pytest

from flynet import FlyNet
from flynet.inputs.audition import HopfStereoAristaPort
from flynet.types import MotorOutput
from flynet.worlds import (
    Arena3DConfig,
    ConspecificBody,
    DyadConfig,
    FlyArena3D,
    FlyPose3D,
    FoodPatch,
    ThermalZone,
    TwoFlyDyad,
    VisualLandmark,
    WingBioacousticsSynth,
    render_eye_frame,
)


def _count_recorded_spikes(fly: FlyNet, key: str) -> int:
    data = fly.opto.get_probe_data(key)
    return int(round(float(np.sum(data["spikes"])) * int(data["n_targets"])))


# ---------------------------------------------------------------------------
# 1. Raycaster Latency, float32 RGB+UV Fidelity, Azimuth Signs & 3-Ocelli
# ---------------------------------------------------------------------------
def test_raycaster_latency_and_head_gaze_frame() -> None:
    pose = FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.0)
    landmarks = [
        VisualLandmark(kind="vertical_bar", pos_mm=(25.0, 12.0, 0.0), radius_mm=2.5),
        VisualLandmark(kind="cylinder", pos_mm=(30.0, -14.0, 0.0), radius_mm=3.0, height_mm=15.0),
        VisualLandmark(kind="cylinder", pos_mm=(-22.0, 15.0, 0.0), radius_mm=2.5, height_mm=20.0),
        VisualLandmark(kind="looming_sphere", pos_mm=(18.0, 4.0, 3.0), radius_mm=3.0),
    ]
    food_patches = [
        FoodPatch(pos_mm=(12.0, -4.0, 0.0), radius_mm=4.0),
        FoodPatch(pos_mm=(-10.0, -12.0, 0.0), radius_mm=3.5),
    ]
    conspecifics = [
        ConspecificBody(pos_mm=(8.0, -1.5, 1.0), yaw_rad=2.5, wing_ext_l=0.6),
    ]

    # Warmup cache
    frame, ocelli = render_eye_frame(
        pose,
        shape=(48, 96),
        include_uv=True,
        landmarks=landmarks,
        food_patches=food_patches,
        conspecifics=conspecifics,
        return_ocelli=True,
    )
    assert frame.shape == (48, 96, 4)
    assert frame.dtype == np.float32
    assert float(frame.min()) >= 0.0 and float(frame.max()) <= 1.0
    assert ocelli.shape == (3,) and ocelli.dtype == np.float32
    assert float(ocelli.min()) >= 0.0 and float(ocelli.max()) <= 1.0

    # Authentic UV channel preserved (dorsal sky UV > 0.85*B; ventral floor UV << 0.85*B)
    sky_uv = float(frame[0, :, 3].mean())
    floor_uv = float(frame[-1, :, 3].mean())
    floor_b = float(frame[-1, :, 2].mean())
    assert sky_uv > 0.70, f"Expected UV-bright sky, got {sky_uv:.3f}"
    assert floor_uv < 0.50 * floor_b, f"Expected UV-dark floor distinct from 0.85*B: UV={floor_uv:.3f}, B={floor_b:.3f}"

    # Benchmark 500 frames on CPU (< 1.5 ms/frame budget)
    n_iters = 500
    t0 = time.perf_counter()
    for _ in range(n_iters):
        render_eye_frame(
            pose,
            shape=(48, 96),
            include_uv=True,
            landmarks=landmarks,
            food_patches=food_patches,
            conspecifics=conspecifics,
            return_ocelli=True,
        )
    mean_ms = ((time.perf_counter() - t0) * 1000.0) / n_iters
    assert mean_ms < 1.5, f"Raycaster exceeded 1.5 ms/frame budget: {mean_ms:.3f} ms"

    # Azimuth sign consistency: +Y_head (LEFT) -> col < W/2; -Y_head (RIGHT) -> col > W/2
    bar_left = [VisualLandmark(kind="vertical_bar", pos_mm=(20.0, +10.0, 0.0), radius_mm=2.0)]
    bar_right = [VisualLandmark(kind="vertical_bar", pos_mm=(20.0, -10.0, 0.0), radius_mm=2.0)]
    f_left = render_eye_frame(pose, shape=(48, 96), landmarks=bar_left)
    f_right = render_eye_frame(pose, shape=(48, 96), landmarks=bar_right)
    cols = np.arange(96, dtype=np.float64)
    dark_l = f_left[14:24, :, :3].mean(axis=(0, 2)) < 0.25
    dark_r = f_right[14:24, :, :3].mean(axis=(0, 2)) < 0.25
    assert np.any(dark_l) and np.any(dark_r)
    cx_l = float(cols[dark_l].mean())
    cx_r = float(cols[dark_r].mean())
    assert cx_l < 48.0, f"Left (+Y) bar must render in left half (col < 48), got {cx_l:.2f}"
    assert cx_r > 48.0, f"Right (-Y) bar must render in right half (col > 48), got {cx_r:.2f}"
    assert abs((cx_l + cx_r) - 95.0) < 1.5, f"Expected symmetric L/R centroids, got {cx_l:.2f}, {cx_r:.2f}"

    # Head gaze rotation (yaw=+0.35 rad CCW/left, roll=+0.25 rad) shifts landmark & tilts ocelli
    bar_center = [VisualLandmark(kind="vertical_bar", pos_mm=(25.0, 0.0, 0.0), radius_mm=2.0)]
    f_c0, oc0 = render_eye_frame(pose, shape=(48, 96), landmarks=bar_center, return_ocelli=True)
    pose_rot = FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.0, head_angles_rad=(0.35, 0.0, 0.25))
    f_c1, oc1 = render_eye_frame(pose_rot, shape=(48, 96), landmarks=bar_center, return_ocelli=True)

    # Turning head LEFT (+0.35 rad) moves stationary world-ahead bar RIGHT in image (+0.35 rad in az_img)
    c_mid0 = float(cols[f_c0[18:22, :, :3].mean(axis=(0, 2)) < 0.25].mean())
    c_mid1 = float(cols[f_c1[18:22, :, :3].mean(axis=(0, 2)) < 0.25].mean())
    px_per_rad = 95.0 / math.radians(240.0)
    shift_rad_img = (c_mid1 - c_mid0) / px_per_rad
    assert abs(shift_rad_img - 0.35) < 0.07, f"Expected +0.35 rad image shift, got {shift_rad_img:+.3f} rad"

    # Roll asymmetry on dorsal 3-ocelli trace
    assert abs(float(oc0[0] - oc0[2])) < 1e-4
    assert abs(float(oc1[0] - oc1[2])) > 0.02, f"Expected strong L/R ocelli roll asymmetry, got {oc1}"

    # Pitch response on center ocellus (nose down -> darker; nose up -> brighter)
    _, oc_down = render_eye_frame(FlyPose3D(head_angles_rad=(0.0, +0.35, 0.0)), shape=(48, 96), return_ocelli=True)
    _, oc_up = render_eye_frame(FlyPose3D(head_angles_rad=(0.0, -0.35, 0.0)), shape=(48, 96), return_ocelli=True)
    assert float(oc_up[1]) > float(oc_down[1]) + 0.04, f"Expected pitch-up brighter center ocellus: up={oc_up}, down={oc_down}"


# ---------------------------------------------------------------------------
# 2. Approaching Looming Sphere -> LPLC2 / LC4 / LC6 / DNp01 (GF) Escape
# ---------------------------------------------------------------------------
def test_looming_predator_triggers_lplc2_lc4_lc6_gf() -> None:
    def _run_sphere_trial(approaching: bool) -> tuple[dict[str, int], float, list[float]]:
        fly = FlyNet(
            preset="lite_6k",
            body="dn_direct",
            device="cpu",
            plasticity=False,
            step_ms=5,
            seed=42,
        )
        for name in ("LPLC2", "LC4", "LC6", "DNp01"):
            fly.opto.record(name, name, mode="spikes")

        # Lateral-frontal azimuth 45 deg (right-frontal)
        az = math.radians(45.0)
        ux, uy = math.cos(az), -math.sin(az)
        d_start = 32.0 if approaching else 4.5
        d_end = 4.5 if approaching else 32.0
        duration_s = 0.180
        v_radial = (d_end - d_start) / duration_s  # mm/s along u

        pose = FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.0)
        p_eye = pose.eye_pos_mm()
        sphere = VisualLandmark(
            kind="looming_sphere",
            pos_mm=(float(p_eye[0] + d_start * ux), float(p_eye[1] + d_start * uy), float(p_eye[2] + 0.5)),
            radius_mm=4.0,
            vel_mm_s=(float(v_radial * ux), float(v_radial * uy), 0.0),
            color_rgbuv=(0.03, 0.03, 0.03, 0.02),
            loom_stop_dist_mm=4.2 if approaching else 0.0,
            name="predator",
        )
        arena = FlyArena3D(Arena3DConfig(radius_mm=60.0, dt_ms=5.0, seed=42), landmarks=[sphere])

        # Brief 60 ms visual adaptation at initial static sphere position (clear transient startup)
        for _ in range(12):
            sens = arena.sense_for_pose(pose)
            fly.step(**sens, step_ms=5)
        fly.opto.get_recorded_traces(clear_buffer=True)

        dark_fracs: list[float] = []
        max_esc = 0.0
        n_steps = 36  # 180 ms
        for _ in range(n_steps):
            sens = arena.sense_for_pose(pose)
            vis = sens["vision"]
            dark_fracs.append(float(np.mean(vis[:, :, :3].mean(axis=-1) < 0.12)))
            res = fly.step(**sens, step_ms=5)
            max_esc = max(max_esc, float(res.motor.escape_jump))
            arena.advance_objects(0.005, target_pose=pose)

        counts = {name: _count_recorded_spikes(fly, name) for name in ("LPLC2", "LC4", "LC6", "DNp01")}
        return counts, max_esc, dark_fracs

    loom_counts, loom_max_esc, loom_dark = _run_sphere_trial(approaching=True)
    rec_counts, _, _ = _run_sphere_trial(approaching=False)

    # Monotonic angular expansion of approaching dark sphere
    assert loom_dark[-1] > 5.0 * max(loom_dark[0], 1e-4)
    assert sum(1 for a, b in zip(loom_dark, loom_dark[1:]) if b >= a - 1e-4) >= len(loom_dark) - 2

    # Biophysical looming escape neural thresholds
    assert loom_counts["LPLC2"] > 10, f"LPLC2 too low: {loom_counts}"
    assert loom_counts["LC4"] > 50, f"LC4 too low: {loom_counts}"
    assert loom_counts["LC6"] > 10, f"LC6 too low: {loom_counts}"
    assert loom_counts["DNp01"] >= 1, f"Giant Fiber DNp01 did not fire: {loom_counts}"
    assert loom_max_esc > 0.30, f"Escape jump drive too low: {loom_max_esc:.3f}"

    # Strong looming vs receding selectivity (> 3x)
    assert loom_counts["LPLC2"] > 3.0 * max(rec_counts["LPLC2"], 1), f"loom={loom_counts} vs rec={rec_counts}"
    assert loom_counts["LC6"] > 3.0 * max(rec_counts["LC6"], 1), f"loom={loom_counts} vs rec={rec_counts}"


# ---------------------------------------------------------------------------
# 3. 3D Odor Plume Advection, Bilateral Delay, Intermittency & Thermo/Hygro
# ---------------------------------------------------------------------------
def test_3d_odor_plume_advection_bilateral_delay_and_thermo_hygro() -> None:
    patch = FoodPatch(
        pos_mm=(0.0, 0.0, 0.0),
        radius_mm=5.0,
        odor={"apple_cider_vinegar": 1.0},
        sucrose=0.90,
        hardness=0.20,
        humidity_boost=0.25,
    )
    hot_zone = ThermalZone(pos_mm=(25.0, 25.0, 0.0), radius_mm=10.0, delta_temp_c=15.0)
    arena = FlyArena3D(
        Arena3DConfig(
            radius_mm=60.0,
            wind_vec_mps=(0.15, 0.0, 0.0),
            plume_enable_filaments=True,
            dt_ms=5.0,
            seed=42,
        ),
        food_patches=[patch],
        thermal_zones=[hot_zone],
    )

    # Spatial advection profile: downwind >> upwind and downwind >> off-axis
    c_down = arena.sample_odor_concentration((25.0, 0.0, 1.0)).get("apple_cider_vinegar", 0.0)
    c_up = arena.sample_odor_concentration((-15.0, 0.0, 1.0)).get("apple_cider_vinegar", 0.0)
    c_off = arena.sample_odor_concentration((25.0, 20.0, 1.0)).get("apple_cider_vinegar", 0.0)
    assert c_down > 5.0 * c_up, f"Expected downwind >> upwind: down={c_down:.4f}, up={c_up:.4f}"
    assert c_down > 4.0 * c_off, f"Expected centerline >> off-axis: down={c_down:.4f}, off={c_off:.4f}"

    # Spatial osmotropotaxis gradient polarity across 0.30 mm antennae
    # Facing upwind (yaw=pi -> +Y_head points toward -Y_world), sitting at y=+5 mm -> Left antenna closer to centerline!
    _, _, grad_pos, _, _ = arena.sample_odor_plume(FlyPose3D(x_mm=20.0, y_mm=+5.0, z_mm=1.0, yaw_rad=math.pi))
    _, _, grad_neg, _, _ = arena.sample_odor_plume(FlyPose3D(x_mm=20.0, y_mm=-5.0, z_mm=1.0, yaw_rad=math.pi))
    assert grad_pos > 0.005 and grad_neg < -0.005, f"Unexpected osmotropotaxis gradient: {grad_pos:+.4f}, {grad_neg:+.4f}"

    # Crosswind bilateral delay (~+2.0 ms) + Demir filament intermittency on live FlyNet
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", plasticity=True, step_ms=5, seed=42)
    pose_cross = FlyPose3D(x_mm=25.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.5 * math.pi)
    whiff_hits = 0
    n_plume_steps = 120  # 600 ms
    for _ in range(n_plume_steps):
        sens = arena.sense_for_pose(pose_cross)
        fly.step(**sens, step_ms=5)
        if fly.world_port._plume_in_whiff:
            whiff_hits += 1
    delay_ms = float(fly.world_port.last_bilateral_odor_delay_ms)
    whiff_duty = whiff_hits / n_plume_steps
    assert 1.5 <= delay_ms <= 2.5, f"Expected ~+2.0 ms crosswind bilateral lag, got {delay_ms:+.3f} ms"
    assert 0.10 < whiff_duty < 0.85, f"Expected intermittent Demir filaments, got duty={whiff_duty:.3f}"

    # Stepping onto FoodPatch activates sugar, tarsal_taste, humidity dome & PAM reward DA
    pam_base = float(fly.mb.pam_reward_da) if fly.mb is not None else 0.0
    pose_food = FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.0)
    sens_food = arena.sense_for_pose(pose_food)
    assert sens_food["sugar"] > 0.80
    assert sens_food["tarsal_taste"] is not None and float(np.max(sens_food["tarsal_taste"])) > 0.50
    assert sens_food["humidity_rel"] > arena.config.ambient_humidity_rel + 0.15
    pam_peak = pam_base
    for _ in range(30):  # 150 ms
        r_f = fly.step(**arena.sense_for_pose(pose_food), step_ms=5)
        pam_peak = max(pam_peak, float(r_f.telemetry.pam_reward_da))
    assert pam_peak > pam_base + 0.10, f"Expected PAM reward DA rise on food patch: base={pam_base:.3f}, peak={pam_peak:.3f}"

    # Walking into hot ThermalZone (23 -> 38 C) drives TRN_VP2 + TrpA1 nociception / PPL1
    fly.reset()
    fly.opto.record("vp2", "TRN_VP2", mode="spikes")
    res_cool = [fly.step(**arena.sense_for_pose(FlyPose3D(x_mm=-20.0, y_mm=-20.0, z_mm=1.0)), step_ms=5) for _ in range(20)]
    vp2_cool = _count_recorded_spikes(fly, "vp2")
    ppl1_cool = max(r.telemetry.ppl1_aversive_da for r in res_cool)
    fly.opto.clear_traces()

    res_hot = []
    for k in range(30):  # Walk smoothly from edge into 38 C center -> positive dT/dt + >= 35 C TrpA1!
        frac = min(1.0, k / 20.0)
        p_walk = FlyPose3D(x_mm=12.0 + 13.0 * frac, y_mm=12.0 + 13.0 * frac, z_mm=1.0)
        res_hot.append(fly.step(**arena.sense_for_pose(p_walk), step_ms=5))
    vp2_hot = _count_recorded_spikes(fly, "vp2")
    ppl1_hot = max(r.telemetry.ppl1_aversive_da for r in res_hot)
    t_center, _ = arena.sample_thermo_hygro((25.0, 25.0, 1.0))
    assert t_center >= 37.5
    assert vp2_hot > vp2_cool + 5, f"Expected TRN_VP2 warm firing rise: cool={vp2_cool}, hot={vp2_hot}"
    assert ppl1_hot > ppl1_cool + 0.05, f"Expected TrpA1 -> PPL1 aversive DA rise: cool={ppl1_cool:.3f}, hot={ppl1_hot:.3f}"


# ---------------------------------------------------------------------------
# 4. Near-Field 1/r^3 Dipole Acoustics, Phase Continuity & Stereo Bearing
# ---------------------------------------------------------------------------
def test_near_field_dipole_acoustics_inverse_cube_and_stereo_bearing() -> None:
    # Phase continuity across 5 ms chunks vs single continuous 105 ms synthesis
    s_chunked = WingBioacousticsSynth()
    chunks = [s_chunked.synthesize_mono(5.0, u_pulse=0.9) for _ in range(21)]
    cat_wave = np.concatenate(chunks)

    s_full = WingBioacousticsSynth()
    full_wave = s_full.synthesize_mono(105.0, u_pulse=0.9)
    assert cat_wave.shape == full_wave.shape
    assert float(np.max(np.abs(cat_wave - full_wave))) < 1e-5, "Phase discontinuity across 5 ms chunks!"

    # Strict Bennet-Clark 1/r^3 (-18.06 dB per distance doubling) across 2.5, 5.0, 10.0 mm
    rms_mono_by_r: dict[float, float] = {}
    db_by_r: dict[float, float] = {}
    rms_stereo_by_r: dict[float, float] = {}
    for r_mm in (2.5, 5.0, 10.0):
        m_att = full_wave.astype(np.float64) * s_full.attenuation_gain(r_mm)
        rms_mono_by_r[r_mm] = float(np.sqrt(np.mean(m_att * m_att)))
        stereo, db_svl = s_full.project_stereo(full_wave, distance_mm=r_mm, azimuth_aud_deg=0.0)
        db_by_r[r_mm] = db_svl
        rms_stereo_by_r[r_mm] = float(np.sqrt(np.mean(stereo.astype(np.float64) ** 2)))

    db_2p5_to_5 = 20.0 * math.log10(rms_mono_by_r[5.0] / rms_mono_by_r[2.5])
    db_5_to_10 = 20.0 * math.log10(rms_mono_by_r[10.0] / rms_mono_by_r[5.0])
    assert abs(db_2p5_to_5 - (-18.0618)) < 0.05, f"Expected -18.06 dB (2.5->5 mm), got {db_2p5_to_5:.2f} dB"
    assert abs(db_5_to_10 - (-18.0618)) < 0.05, f"Expected -18.06 dB (5->10 mm), got {db_5_to_10:.2f} dB"
    assert abs((db_by_r[5.0] - db_by_r[2.5]) - (-18.0618)) < 0.05
    assert abs((db_by_r[10.0] - db_by_r[5.0]) - (-18.0618)) < 0.05
    # Projected stereo at 0.66 mm finite arista baseline also drops steeply (~-16.7 to -17.9 dB/doubling)
    assert -19.0 < 20.0 * math.log10(rms_stereo_by_r[5.0] / rms_stereo_by_r[2.5]) < -16.0
    assert -19.0 < 20.0 * math.log10(rms_stereo_by_r[10.0] / rms_stereo_by_r[5.0]) < -17.0

    # Stereo lateralization: LEFT (+45 deg) vs RIGHT (-45 deg) at 3.5 mm on HopfStereoAristaPort
    def _measure_jo_b_pulse_lr(az_deg: float) -> tuple[float, float]:
        fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", plasticity=False, step_ms=5, seed=42)
        synth = WingBioacousticsSynth()
        g_l_sum, g_r_sum = 0.0, 0.0
        for _ in range(40):  # 200 ms (~5.7 pulses at 35 ms IPI)
            stereo, _ = synth.step_emitter_to_listener(5.0, u_pulse=1.0, distance_mm=3.5, azimuth_aud_deg=az_deg)
            fly.audition_port.set_step_input(audio=stereo, step_ms=5, sample_rate_hz=16000)
            for _ in range(5):
                m = fly.audition_port.step_1ms(fly.engine)
                g_l_sum += m["g_exc_jo_b_pulse_lr_nS"][0]
                g_r_sum += m["g_exc_jo_b_pulse_lr_nS"][1]
        return g_l_sum, g_r_sum

    gl_left, gr_left = _measure_jo_b_pulse_lr(+45.0)
    gl_right, gr_right = _measure_jo_b_pulse_lr(-45.0)
    assert gl_left > 2.0 * gr_left, f"LEFT (+45 deg) should dominate L arista: L={gl_left:.2f}, R={gr_left:.2f}"
    assert gr_right > 2.0 * gl_right, f"RIGHT (-45 deg) should dominate R arista: L={gl_right:.2f}, R={gr_right:.2f}"

    # Live aPN1 distance selectivity (> 5x, target > 10x: 2.8 mm vs 10.0 mm)
    def _count_apn1_at_distance(dist_mm: float) -> int:
        fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", plasticity=False, step_ms=5, seed=42)
        fly.opto.record("apn1", "aPN1", mode="spikes")
        synth = WingBioacousticsSynth()
        for _ in range(70):  # 350 ms (10 pulses)
            stereo, _ = synth.step_emitter_to_listener(5.0, u_pulse=1.0, distance_mm=dist_mm, azimuth_aud_deg=15.0)
            fly.step(audio=stereo, step_ms=5)
        return _count_recorded_spikes(fly, "apn1")

    apn1_near = _count_apn1_at_distance(2.8)
    apn1_far = _count_apn1_at_distance(10.0)
    assert apn1_near >= 25, f"Expected strong near-field aPN1 response at 2.8 mm, got {apn1_near}"
    assert apn1_near > 5.0 * max(apn1_far, 1), f"Expected >5x aPN1 distance selectivity: near={apn1_near}, far={apn1_far}"


# ---------------------------------------------------------------------------
# 5. Live Closed-Loop Male-Female Courtship vs Male-Male Aggression Dyad
# ---------------------------------------------------------------------------
def test_two_fly_male_female_courtship_vs_male_male_aggression_dyad() -> None:
    # Reuse a single pair of FlyNet(lite_6k) organisms (full CNS + 32 peptides + viscera + all sensory/motor ports)
    social_kw = dict(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        plasticity=False,
        enable_5zone_mb=False,
        enable_pan_cns_plasticity=False,
        enable_glia_sleep=False,
        enable_3d_dendrites=False,
        step_ms=5,
    )
    fly_a = FlyNet(seed=42, **social_kw)
    fly_b = FlyNet(seed=43, **social_kw)

    # A. Verify visual conspecific 3D silhouette drives arousal-gated LC10a (> 5x unaroused baseline)
    arena_v = FlyArena3D(Arena3DConfig(radius_mm=30.0, dt_ms=5.0, seed=42))
    pose_m = FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.0)

    def _count_lc10a(p1_arousal: float, with_female: bool) -> int:
        fly_a.reset()
        fly_a.opto.clear(clear_recorders=True)
        fly_a.opto.record("lc10a", "LC10a", mode="spikes")
        for _ in range(16):  # 80 ms retinal light adaptation to clear startup dark->sky transient
            if fly_a.peptides is not None:
                fly_a.peptides.p1_courtship_state.fill_(p1_arousal)
            fly_a.step(**arena_v.sense_for_pose(pose_m), step_ms=5)
        fly_a.opto.clear_traces()
        for k in range(30):  # 150 ms moving female silhouette at d = 5.5 mm
            if fly_a.peptides is not None:
                fly_a.peptides.p1_courtship_state.fill_(p1_arousal)
            cons = ()
            if with_female:
                ang = 0.20 * math.sin(2.0 * math.pi * k / 20.0)
                cons = (
                    ConspecificBody(
                        pos_mm=(5.5 * math.cos(ang), 5.5 * math.sin(ang), 1.0),
                        yaw_rad=math.pi,
                        semi_axes_mm=(1.45, 0.56, 0.50),
                    ),
                )
            fly_a.step(**arena_v.sense_for_pose(pose_m, conspecifics=cons), step_ms=5)
        return _count_recorded_spikes(fly_a, "lc10a")

    lc10a_base_quiet = _count_lc10a(0.0, with_female=False)
    lc10a_empty_aroused = _count_lc10a(0.75, with_female=False)
    lc10a_fem_quiet = _count_lc10a(0.0, with_female=True)
    lc10a_fem_aroused = _count_lc10a(0.75, with_female=True)
    assert lc10a_fem_aroused > 5.0 * max(lc10a_base_quiet, 1), (
        f"LC10a conspecific + arousal drive failed: fem_aroused={lc10a_fem_aroused}, base_quiet={lc10a_base_quiet}"
    )
    assert lc10a_fem_aroused > 1.8 * max(lc10a_empty_aroused, 1), (
        f"Female 3D silhouette should strongly excite LC10a over empty arena: {lc10a_fem_aroused} vs {lc10a_empty_aroused}"
    )
    assert lc10a_fem_aroused > lc10a_fem_quiet, (
        f"P1 arousal should amplify LC10a conspecific response: {lc10a_fem_aroused} vs {lc10a_fem_quiet}"
    )

    # B. Spatial pheromone cutoffs: CHC strict <= 4.0 mm vs volatile cVA 5-20 mm downwind > upwind
    fly_a.reset()
    fly_b.reset()
    fly_a.opto.clear(clear_recorders=True)
    fly_b.opto.clear(clear_recorders=True)
    arena_s = FlyArena3D(Arena3DConfig(radius_mm=35.0, wind_vec_mps=(0.12, 0.0, 0.0), dt_ms=5.0, seed=11))
    dyad_s = TwoFlyDyad(
        fly_a, fly_b, arena=arena_s,
        config=DyadConfig(init_distance_mm=3.2, init_angle_a_rad=0.0, init_angle_b_rad=math.pi),
        sex_a="male", sex_b="female",
    )
    r_close = dyad_s.step(step_ms=5)
    assert r_close.chc_7_11_hd_at_a > 0.25 and r_close.chc_7_t_at_a == 0.0

    # Separate to 6.0 mm: CHC drops strictly to 0.0 while volatile cVA persists and decays over 6->12->20 mm
    dyad_s.pose_a = FlyPose3D(x_mm=-3.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.0)
    dyad_s.pose_b = FlyPose3D(x_mm=+3.0, y_mm=0.0, z_mm=1.0, yaw_rad=math.pi)
    r_6 = dyad_s.step(step_ms=5)
    assert r_6.chc_7_11_hd_at_a == 0.0 and r_6.chc_7_t_at_b == 0.0
    assert r_6.cva_at_b > 0.15

    cva_down_6, _, _ = dyad_s._sample_cva_for_listener(
        FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0), "male", FlyPose3D(x_mm=+6.0, y_mm=0.0, z_mm=1.0)
    )
    cva_down_12, _, _ = dyad_s._sample_cva_for_listener(
        FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0), "male", FlyPose3D(x_mm=+12.0, y_mm=0.0, z_mm=1.0)
    )
    cva_down_20, _, _ = dyad_s._sample_cva_for_listener(
        FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0), "male", FlyPose3D(x_mm=+20.0, y_mm=0.0, z_mm=1.0)
    )
    cva_up_6, _, _ = dyad_s._sample_cva_for_listener(
        FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0), "male", FlyPose3D(x_mm=-6.0, y_mm=0.0, z_mm=1.0)
    )
    assert cva_down_6 > cva_down_12 > cva_down_20 > 0.03
    assert cva_down_6 > 2.0 * cva_up_6, f"Expected downwind cVA > 2x upwind at 6 mm: down={cva_down_6:.3f}, up={cva_up_6:.3f}"

    # C. Closed-loop Male-Female Courtship Dyad (1.5 s) vs distant/silent control
    fly_a.reset()
    fly_b.reset()
    fly_b.opto.record("apn1", "aPN1", mode="spikes")
    arena_c = FlyArena3D(Arena3DConfig(radius_mm=20.0, wind_vec_mps=(0.08, 0.0, 0.0), dt_ms=5.0, seed=42))
    dyad_c = TwoFlyDyad(
        fly_a, fly_b, arena=arena_c,
        config=DyadConfig(init_distance_mm=3.1, init_angle_a_rad=0.0, init_angle_b_rad=math.pi, seed=42),
        sex_a="male", sex_b="female",
    )

    max_pulse = 0.0
    max_db_b = 20.0
    max_fem_rec = 0.0
    court_modes: set[str] = set()
    cop_accepted = False
    for _ in range(160):  # 1.6 s closed-loop courtship (10 ms outer step = 10x 1 ms biological substeps)
        if float(np.linalg.norm(dyad_c.pose_b.pos_mm - dyad_c.pose_a.pos_mm)) > 3.4:
            mid = 0.5 * (dyad_c.pose_a.pos_mm + dyad_c.pose_b.pos_mm)
            dyad_c.pose_a.x_mm, dyad_c.pose_a.y_mm = float(mid[0] - 1.5), float(mid[1])
            dyad_c.pose_a.yaw_rad = 0.0
            dyad_c.pose_b.x_mm, dyad_c.pose_b.y_mm = float(mid[0] + 1.5), float(mid[1])
            dyad_c.pose_b.yaw_rad = math.pi
        r = dyad_c.step(step_ms=10)
        court_modes.add(r.a_social_mode)
        max_db_b = max(max_db_b, r.acoustic_db_at_b)
        max_fem_rec = max(max_fem_rec, r.female_receptivity)
        cop_accepted = cop_accepted or r.copulation_accepted
        if fly_a.peptides is not None:
            max_pulse = max(max_pulse, fly_a.peptides.song_pulse_drive)

    fem_apn1_spikes = _count_recorded_spikes(fly_b, "apn1")
    assert ("courtship_pulse" in court_modes) or ("courtship_sine" in court_modes), f"Male did not court: {court_modes}"
    assert max_pulse > 0.20, f"Expected strong male pulse song drive, got {max_pulse:.3f}"
    assert max_db_b > 65.0, f"Expected >65 dB courtship song at female aristae, got {max_db_b:.1f} dB"
    assert fem_apn1_spikes >= 10, f"Expected female aPN1 auditory spikes from live male song, got {fem_apn1_spikes}"
    assert max_fem_rec >= 0.45, f"Expected female receptivity >= 0.45, got {max_fem_rec:.3f}"
    assert cop_accepted, "Expected copulation_accepted=True during close-range sustained courtship"

    # Distant silent control: receptivity stays near 0
    fly_a.reset()
    fly_b.reset()
    fly_b.opto.clear(clear_recorders=True)
    dyad_far = TwoFlyDyad(
        fly_a, fly_b,
        arena=FlyArena3D(Arena3DConfig(radius_mm=40.0, wind_vec_mps=(0.0, 0.0, 0.0), dt_ms=5.0, seed=52)),
        config=DyadConfig(init_distance_mm=24.0, seed=52),
        sex_a="male", sex_b="female",
    )
    far_rec = max(dyad_far.step(step_ms=10).female_receptivity for _ in range(25))
    assert max_fem_rec > 4.0 * max(far_rec, 0.02), f"Courtship rec={max_fem_rec:.3f} vs far control={far_rec:.3f}"

    # Verify forward-compatible native female receptivity attributes on fly.peptides
    assert fly_b.peptides is not None
    orig_sex = getattr(fly_b.peptides, "sex", None)
    orig_fem_state = getattr(fly_b.peptides, "_female_state", None)
    if orig_fem_state is not None:
        saved_fs = orig_fem_state.copy()
        fly_b.peptides.sex = "female"
        orig_fem_state[0] = 0.0
        orig_fem_state[2] = 0.78  # vpo_open_drive
        orig_fem_state[3] = 0.10  # rejection_drive
        try:
            r_native = dyad_far.step(step_ms=5)
            # Native female circuit stepped 5 ms (slight decay from 0.78 - 0.05 = 0.73)
            assert 0.55 <= r_native.female_receptivity <= 0.80, (
                f"Native female hook failed: {r_native.female_receptivity}"
            )
        finally:
            fly_b.peptides.sex = orig_sex
            orig_fem_state[:] = saved_fs
    else:
        fly_b.peptides.vpo_open_drive = 0.78  # type: ignore[attr-defined]
        fly_b.peptides.rejection_drive = 0.10  # type: ignore[attr-defined]
        try:
            r_native = dyad_far.step(step_ms=5)
            assert abs(r_native.female_receptivity - 0.73) < 1e-4, f"Native female hook failed: {r_native.female_receptivity}"
        finally:
            delattr(fly_b.peptides, "vpo_open_drive")
            delattr(fly_b.peptides, "rejection_drive")

    # D. Closed-loop Male-Male Territorial Aggression Dyad (1.4 s in covered chamber)
    fly_a.reset()
    fly_b.reset()
    arena_a = FlyArena3D(
        Arena3DConfig(
            radius_mm=20.0,
            wind_vec_mps=(0.06, 0.0, 0.0),
            enable_3d_flight=False,
            dt_ms=5.0,
            seed=61,
        )
    )
    dyad_a = TwoFlyDyad(
        fly_a, fly_b, arena=arena_a,
        config=DyadConfig(init_distance_mm=3.0, init_angle_a_rad=0.0, init_angle_b_rad=math.pi, seed=61),
        sex_a="male", sex_b="male",
    )
    tk_init = float(fly_a.peptides.receptor_occupancies().get("Tk", 0.0)) if fly_a.peptides is not None else 0.0
    agg_modes: set[str] = set()
    max_male_song = 0.0
    max_agg_db = 20.0
    saw_7t = False
    saw_cva = False
    for _ in range(140):  # 1.4 s
        if float(np.linalg.norm(dyad_a.pose_b.pos_mm - dyad_a.pose_a.pos_mm)) > 3.5:
            mid = 0.5 * (dyad_a.pose_a.pos_mm + dyad_a.pose_b.pos_mm)
            dyad_a.pose_a.x_mm, dyad_a.pose_a.y_mm = float(mid[0] - 1.5), float(mid[1])
            dyad_a.pose_a.yaw_rad = 0.0
            dyad_a.pose_b.x_mm, dyad_a.pose_b.y_mm = float(mid[0] + 1.5), float(mid[1])
            dyad_a.pose_b.yaw_rad = math.pi
        r = dyad_a.step(step_ms=10)
        agg_modes.add(r.a_social_mode)
        max_agg_db = max(max_agg_db, r.acoustic_db_at_b)
        saw_7t = saw_7t or (r.chc_7_t_at_a > 0.20 and r.chc_7_t_at_b > 0.20)
        saw_cva = saw_cva or (r.cva_at_a > 0.20 and r.cva_at_b > 0.20)
        assert r.chc_7_11_hd_at_a == 0.0 and r.chc_7_11_hd_at_b == 0.0
        assert not r.copulation_accepted
        if fly_a.peptides is not None:
            max_male_song = max(max_male_song, fly_a.peptides.song_pulse_drive, fly_a.peptides.song_sine_drive)

    assert saw_7t and saw_cva, "Both rival males must sense cVA + 7-T"
    assert fly_a.peptides is not None
    p1_agg = float(fly_a.peptides.p1_aggression_state[0].item())
    p1_crt = float(fly_a.peptides.p1_courtship_state[0].item())
    tk_end = float(fly_a.peptides.receptor_occupancies().get("Tk", 0.0))
    assert tk_end > tk_init + 0.05, f"Expected endogenous Tk occupancy rise: init={tk_init:.3f}, end={tk_end:.3f}"
    assert p1_agg > 2.5 * max(p1_crt, 0.01), f"Expected aggression dominance: agg={p1_agg:.3f}, crt={p1_crt:.3f}"
    assert ("threat" in agg_modes) or ("lunge" in agg_modes), f"Expected threat/lunge mode, got {agg_modes}"
    assert max_male_song < 0.05, f"Male-male courtship song must stay silenced, got {max_male_song:.4f}"
    assert max_agg_db < 30.0, f"Static wing-threat must not produce spurious flight buzz, got {max_agg_db:.1f} dB"

    # E. Soft 3D Body Exclusion (hard floor >= 2.0 mm, collision_active=True)
    dyad_a.pose_a = FlyPose3D(x_mm=-0.7, y_mm=0.0, z_mm=1.0, yaw_rad=0.0, vx_mm_s=20.0)
    dyad_a.pose_b = FlyPose3D(x_mm=+0.7, y_mm=0.0, z_mm=1.0, yaw_rad=math.pi, vx_mm_s=-20.0)
    collided = dyad_a._resolve_body_collision()
    sep = float(np.linalg.norm(dyad_a.pose_b.pos_mm - dyad_a.pose_a.pos_mm))
    assert collided is True
    assert sep >= 2.0 - 1e-6, f"Hard body exclusion violated: dist={sep:.4f} mm"


# ---------------------------------------------------------------------------
# 6. Exact 0.0-Drift Strictly Pickle-Free `.npz` Round-Trip (Arena & Dyad)
# ---------------------------------------------------------------------------
def test_arena_and_dyad_zero_drift_pickle_free_npz_roundtrip(tmp_path: Path) -> None:
    # A. FlyArena3D round-trip
    arena_orig = FlyArena3D(
        Arena3DConfig(radius_mm=30.0, wind_vec_mps=(0.14, -0.03, 0.0), dt_ms=5.0, seed=101),
        landmarks=[
            VisualLandmark(kind="looming_sphere", pos_mm=(20.0, 2.0, 2.0), radius_mm=3.0, vel_mm_s=(-40.0, 0.0, 0.0))
        ],
        food_patches=[FoodPatch(pos_mm=(5.0, -3.0, 0.0), odor={"apple_cider_vinegar": 0.9}, depletion_rate=0.2)],
        thermal_zones=[ThermalZone(pos_mm=(-10.0, 8.0, 0.0), delta_temp_c=12.0)],
    )
    arena_orig.advance_objects(0.015)
    arena_orig.pose = arena_orig.integrate_pose(
        arena_orig.pose, MotorOutput(forward=0.6, turn=-0.25, lateral=0.1, escape_jump=0.5), dt_ms=5.0
    )
    arena_npz = tmp_path / "arena_ckpt.npz"
    arena_orig.save(arena_npz)

    with np.load(arena_npz, allow_pickle=False) as z:
        for k in z.files:
            assert z[k].dtype != object, f"Found object dtype array in arena checkpoint: {k}"

    arena_rest = FlyArena3D(Arena3DConfig(radius_mm=30.0, dt_ms=5.0, seed=999))
    arena_rest.load(arena_npz)
    assert np.array_equal(arena_orig.pose.to_vec12(), arena_rest.pose.to_vec12())
    assert arena_orig.landmarks[0].pos_mm == arena_rest.landmarks[0].pos_mm
    assert arena_orig.food_patches[0].source_strength == arena_rest.food_patches[0].source_strength

    # B. Full TwoFlyDyad round-trip across non-aligned prime step boundary (27 ms = 5x5 ms + 2 ms)
    fa1 = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", plasticity=True, step_ms=5, seed=77)
    fb1 = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", plasticity=True, step_ms=5, seed=78)
    dyad_ref = TwoFlyDyad(
        fa1, fb1,
        arena=FlyArena3D(
            Arena3DConfig(radius_mm=25.0, wind_vec_mps=(0.10, 0.02, 0.0), dt_ms=5.0, seed=77),
            food_patches=[FoodPatch(pos_mm=(0.0, 6.0, 0.0), odor={"apple_cider_vinegar": 0.8})],
        ),
        config=DyadConfig(init_distance_mm=3.2, seed=77),
        sex_a="male",
        sex_b="female",
    )
    # Prime male courtship slightly so continuous bioacoustic oscillator is actively emitting across boundary
    if fa1.peptides is not None:
        fa1.peptides.p1_courtship_state.fill_(0.65)

    for _ in range(5):
        dyad_ref.step(step_ms=5)
    dyad_ref.step(step_ms=2)  # 27 ms non-aligned boundary!

    dyad_npz = tmp_path / "dyad_ckpt.npz"
    dyad_ref.save(dyad_npz, include_flies=True)

    # Strictly pickle-free verification
    with np.load(dyad_npz, allow_pickle=False) as z:
        assert len(z.files) > 50
        for k in z.files:
            assert z[k].dtype != object, f"Found object dtype array in dyad checkpoint: {k}"

    # Load into fresh dyad initialized with completely DIFFERENT seeds
    fa2 = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", plasticity=True, step_ms=5, seed=901)
    fb2 = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", plasticity=True, step_ms=5, seed=902)
    dyad_resumed = TwoFlyDyad(
        fa2, fb2,
        arena=FlyArena3D(Arena3DConfig(radius_mm=25.0, wind_vec_mps=(0.0, 0.0, 0.0), dt_ms=5.0, seed=901)),
        config=DyadConfig(init_distance_mm=10.0, seed=901),
        sex_a="male",
        sex_b="female",
    )
    dyad_resumed.load(dyad_npz, load_flies=True)

    # Step both 50 ms further (10 x 5 ms) and assert exact 0.0 drift everywhere!
    for step_i in range(10):
        r_ref = dyad_ref.step(step_ms=5)
        r_res = dyad_resumed.step(step_ms=5)

        assert np.array_equal(r_ref.pose_a.to_vec12(), r_res.pose_a.to_vec12()), f"pose_a drift at step {step_i}"
        assert np.array_equal(r_ref.pose_b.to_vec12(), r_res.pose_b.to_vec12()), f"pose_b drift at step {step_i}"
        assert r_ref.distance_mm == r_res.distance_mm
        assert r_ref.acoustic_db_at_a == r_res.acoustic_db_at_a
        assert r_ref.acoustic_db_at_b == r_res.acoustic_db_at_b
        assert r_ref.female_receptivity == r_res.female_receptivity
        assert r_ref.res_a.telemetry.total_spikes == r_res.res_a.telemetry.total_spikes
        assert r_ref.res_b.telemetry.total_spikes == r_res.res_b.telemetry.total_spikes
        assert np.array_equal(dyad_ref.synth_a.phase_vector(), dyad_resumed.synth_a.phase_vector())
        assert np.array_equal(dyad_ref.synth_b.phase_vector(), dyad_resumed.synth_b.phase_vector())
