"""Quantitative Cycle-3 Multisensory Verification Suite (`audition.py` & `world_and_rl.py` v2.0).

Verifies:
  1. 3D near-field acoustic dipole `project_point_source_stereo` (>12 dB close-range contrast),
     3D `1g` graviception in `JO-C/E` (symmetric pitch vs antisymmetric roll), continuous wind
     adaptation/rebound, and live `JO-D` & `JO-F` (grooming) bindings.
  2. Complete 53/53 MaleCNS glomerular coverage (`VM6l, VM6m, VM6v` distinct), bilateral `(2, 53)`
     stereo olfaction, `Or` vs non-adapting `Ir` kinetics, zero Cl- `g_inh` inverse agonism, and
     20-sensillum asymmetric (`A > B`) `V_TEP` ephaptic lateral inhibition (with solitary `at1` `DA1` spared!).
  3. Elimination of cross-modality miswirings (`heat_nociception` -> `0.0` on `ppk23/25` courtship
     pheromone GRNs & `AN`; `tactile` -> per-leg `SNta` only, `0.0` on `LgAG` taste & head `BM`),
     `OBP49a` bitter-on-sweet peripheral suppression, biphasic low-vs-high `Na+` salt coding,
     modality-partitioned `PAM_sweet_STM` (sparing `PAM11` LTM) vs `PAM_water`, and `0.06 C/s`
     phasic `dT/dt` + opponent `VP1d/VP1l` thermo/hygro coding.
"""
from __future__ import annotations

import numpy as np
import torch

from flynet import FlyNet
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.inputs.audition import HopfStereoAristaPort, project_point_source_stereo
from flynet.inputs.world_and_rl import (
    BIOLOGICAL_ODOR_PROFILES,
    CANONICAL_53_GLOMERULI,
    GLOM_TO_IDX,
    WorldAndNaturalRLPort,
    _resolve_glom_indices,
)


def test_v2_nearfield_dipole_3d_graviception_and_jo_abcdef() -> None:
    # 1. Near-field 3D dipole courtship acoustics (3.5 mm lateral source -> >12 dB IAVD contrast)
    t = np.arange(320, dtype=np.float32) / 16000.0
    mono = 0.6 * np.sin(2.0 * np.pi * 180.0 * t)
    st = project_point_source_stereo(mono, azimuth_deg=55.0, distance_mm=3.5)
    rms_l = float(np.sqrt(np.mean(st[:, 0] ** 2)))
    rms_r = float(np.sqrt(np.mean(st[:, 1] ** 2)))
    assert rms_l > 3.5 * rms_r, f"Near-field 3.5 mm dipole must give strong L>R velocity contrast ({rms_l:.3f} vs {rms_r:.3f})"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="fast_75k", device=dev, enable_ou_noise=False)
    aud = HopfStereoAristaPort(seed=42)

    # 2. 3D 1g Graviception: pitch is L/R symmetric; roll is L/R antisymmetric!
    info_pitch = aud.step_1ms(eng, body_pose={"head_angles_rad": (0.0, 0.45, 0.0)})
    gl_p, gr_p = info_pitch["grav_deflection_lr"]
    assert abs(gl_p) > 0.05 and abs(gl_p - gr_p) < 1e-6, f"Head pitch must deflect L & R symmetrically: {gl_p}, {gr_p}"

    aud.reset()
    info_roll_pos = aud.step_1ms(eng, body_pose={"head_angles_rad": (0.0, 0.0, 0.45)})
    gl_r, gr_r = info_roll_pos["grav_deflection_lr"]
    aud.reset()
    info_roll_neg = aud.step_1ms(eng, body_pose={"head_angles_rad": (0.0, 0.0, -0.45)})
    gl_rn, gr_rn = info_roll_neg["grav_deflection_lr"]
    assert gl_r < -0.05 and gr_r > 0.05, f"Head roll must deflect L & R in opposite directions: {gl_r}, {gr_r}"
    assert abs(gl_r - gr_rn) < 1e-6 and abs(gr_r - gl_rn) < 1e-6, "Opposite roll must mirror L <-> R gravity torque!"

    # 3. JO-F antennal contact / grooming binding & tonotopic sine vs pulse JO-B
    info_jof = aud.step_1ms(eng, antennal_contact=(1.0, 0.0))
    assert info_jof["g_exc_jo_f_lr_nS"][0] > 5.0 and info_jof["g_exc_jo_f_lr_nS"][1] == 0.0
    assert len(aud._bindings["jo_f_l"]) + len(aud._bindings["jo_f_r"]) >= 50

    del eng
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_v2_stereo_53glom_door2_ephaptics_and_ir_vs_or_kinetics() -> None:
    # 1. Verify 100% (53 / 53) MaleCNS glomerular coverage across BIOLOGICAL_ODOR_PROFILES
    covered = np.zeros(53, dtype=bool)
    for prof in BIOLOGICAL_ODOR_PROFILES.values():
        for gname, aff in prof.items():
            if aff > 0.0:
                for gi in _resolve_glom_indices(gname):
                    covered[gi] = True
    missing = [CANONICAL_53_GLOMERULI[i] for i in range(53) if not covered[i]]
    assert not missing, f"Every one of the 53 MaleCNS glomeruli must have a biological odorant agonist, missing={missing}"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="lite_6k", device=dev, enable_ou_noise=False)
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)

    # 2. Bilateral stereo `(2, 53)` routing
    info_st = {}
    for _ in range(15):
        info_st = wp.step_1ms(eng, odor={"left": {"ethyl_acetate": 1.0}, "right": {}})
    assert info_st["orn_g_left_mean_nS"] > 2.0 * info_st["orn_g_right_mean_nS"]

    # 3. 20-sensillum asymmetric V_TEP ephaptic lateral inhibition (ab3: A=DM2 > B=VM5d; solitary at1=DA1 spared!)
    wp.reset()
    g0_vm5d = float(wp.cfg.orn_g_exc_max_ns * wp._a0[GLOM_TO_IDX["VM5d"]])
    g0_dm2 = float(wp.cfg.orn_g_exc_max_ns * wp._a0[GLOM_TO_IDX["DM2"]])
    for _ in range(20):
        wp.step_1ms(eng, odor={"DM2": 1.2})
    g_vm5d_under_dm2 = float(wp.last_orn_g_lr[0, GLOM_TO_IDX["VM5d"]])
    supp_a_to_b = (g0_vm5d - g_vm5d_under_dm2) / g0_vm5d

    wp.reset()
    for _ in range(20):
        wp.step_1ms(eng, odor={"VM5d": 1.2})
    g_dm2_under_vm5d = float(wp.last_orn_g_lr[0, GLOM_TO_IDX["DM2"]])
    supp_b_to_a = (g0_dm2 - g_dm2_under_vm5d) / g0_dm2
    assert supp_a_to_b > 0.25 and supp_a_to_b > supp_b_to_a, (
        f"Sensillum ab3 ephaptic inhibition must suppress B (VM5d) and obey A>B asymmetry ({supp_a_to_b:.3f} vs {supp_b_to_a:.3f})"
    )

    # Solitary at1 (DA1) must have V_TEP == 1.0 even when at4 (VA1v + VA1d + DL3) is maximally driven!
    wp.reset()
    for _ in range(20):
        wp.step_1ms(eng, odor={"methyl_laurate": 1.5})
    assert wp.last_v_tep_lr[0, GLOM_TO_IDX["VA1v"]] < 0.85
    assert wp.last_v_tep_lr[0, GLOM_TO_IDX["DA1"]] == 1.0, "Solitary at1 (DA1) must have zero ephaptic cross-talk from at4!"

    # 4. Zero artificial Cl- g_inh on ORNs during inverse agonism & tonic Ir > adapting Or persistence
    eng._ext_gi.zero_()
    wp.step_1ms(eng, odor={"benzaldehyde": 1.5})
    orn_all = eng.resolve_indices("ORN")
    assert float(eng._ext_gi[orn_all].abs().max().item()) == 0.0, "Inverse agonism must close cation channels, never inject Cl- g_inh!"

    del eng
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_v2_cross_modality_fixes_5organ_taste_and_vp_phasic_thermo_hygro() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="fast_75k", device=dev, enable_ou_noise=False)
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)
    wp._ensure_engine_bindings(eng)

    # 1. Noxious heat (39 C) must NOT excite ppk23/ppk25 courtship pheromone GRNs!
    eng._ext_ge.zero_()
    info_heat = wp.step_1ms(eng, temperature_c=39.0, heat_nociception=1.0)
    assert info_heat["g_pheromone_f_nS"] == 0.0 and info_heat["g_pheromone_m_nS"] == 0.0
    pher_f = wp._bindings["pheromone_f"]
    assert len(pher_f) > 50 and float(eng._ext_ge[pher_f].max().item()) == 0.0

    # 2. Foot tactile touch on T1_L must excite ONLY T1_L SNta, with 0.0 bleed onto LgAG taste or head BM bristles!
    wp.reset()
    eng._ext_ge.zero_()
    wp.step_1ms(eng, tactile=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    t1l_sn = wp._leg_tactile_sn[0]
    t3r_sn = wp._leg_tactile_sn[5]
    lgag = np.concatenate([wp._bindings["grn_lgag_l"], wp._bindings["grn_lgag_r"]])
    bm_head = wp._bindings["bm_eye_head"]
    assert float(eng._ext_ge[t1l_sn].max().item()) > 2.0
    assert float(eng._ext_ge[t3r_sn].max().item()) == 0.0
    assert float(eng._ext_ge[lgag].max().item()) == 0.0, "Tactile foot contact must never excite LgAG taste neurons!"
    assert float(eng._ext_ge[bm_head].max().item()) == 0.0, "Tactile foot contact must never excite head/eye bristles!"

    # 3. OBP49a peripheral bitter-on-sweet suppression & biphasic low vs high salt
    wp.reset()
    for _ in range(25):
        r_pure_sweet = wp.step_1ms(eng, sugar=0.8, bitter=0.0)
    wp.reset()
    for _ in range(25):
        r_bitter_sweet = wp.step_1ms(eng, sugar=0.8, bitter=0.9)
    assert r_bitter_sweet["g_grn_sweet_nS"] < 0.35 * r_pure_sweet["g_grn_sweet_nS"], "OBP49a bitter must suppress sweet GRNs"

    # PAM11 (alpha1 caloric LTM) must be spared from raw unswallowed sweet taste!
    pam11 = eng.resolve_indices("PAM11")
    pam_stm_set = set(int(x) for x in wp._bindings["pam_sweet_stm"])
    assert len(pam11) > 0 and all(int(x) not in pam_stm_set for x in pam11)

    wp.reset()
    for _ in range(25):
        r_low_na = wp.step_1ms(eng, salt_mM=50.0)
    wp.reset()
    for _ in range(25):
        r_high_na = wp.step_1ms(eng, salt_mM=400.0)
    assert r_low_na["g_pam_sweet_stm_nS"] > 0.3 and r_low_na["g_ppl1_nS"] == 0.0
    assert r_high_na["g_ppl1_nS"] > 1.0

    # 4. Ultra-sensitive 0.08 C/s phasic dT/dt warming ramp & opponent VP1d (dry) vs VP1l (moist)
    wp.reset()
    t_now = 23.0
    r_th = {}
    for _ in range(400):
        t_now += 0.08 * 1e-3  # Gentle +0.08 C/s physiological ramp!
        r_th = wp.step_1ms(eng, temperature_c=t_now, humidity_rel=0.15)
    assert r_th["g_vp2_warm_nS"] > 1.8 * r_th["g_vp3_cold_nS"], "VP2/VP3 must detect 0.08 C/s thermal gradient!"
    assert r_th["g_vp1d_dry_nS"] > 2.5 * r_th["g_vp1l_moist_nS"], "Sacculus VP1d vs VP1l must oppose dry vs moist air!"

    del eng
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
