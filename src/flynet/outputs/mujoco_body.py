"""3D MuJoCo Biomechanical Fly Body Port (`MuJoCoFlyBodyPort`) for FlyNet v1.0.

Implements an anatomically scaled **adult male `0.820 mg` 57-DOF whole-body
*Drosophila melanogaster*** (42 leg DOFs + 15 articulated head/wing/haltere/
proboscis/abdomen DOFs) in Froude-accurate physical units:
  - Length : 1 mm  (1e-3 m)
  - Mass   : 1 g   (1e-3 kg; 1 mg = 1e-3)
  - Time   : 1 s   (dt = 0.0005 s; 2 substeps per 1 ms biological step)
  - Gravity: (0, 0, -9810.0) mm/s^2 (exact 1.0 g)
  - Force  : 1 g * mm / s^2 = 1 µN (exact native MuJoCo `<touch>` sensor output)
  - Torque : 1 µN * mm

Two swappable 3D physics arenas:
  - ``"mujoco_treadmill"``: Tethered fly standing on an air-cushioned floating 3D
    spherical foam ball (45 mg, R = 6.0 mm, 3-DOF ball joint). 6-leg stepping
    physically spins the ball via tarsal friction to produce virtual ``forward``
    (mm/s), ``turn`` (rad/s; <0 left, >0 right), and ``lateral`` (mm/s).
  - ``"mujoco_terrain"``: Free-moving 6-legged 0.820 mg fly (6-DOF free root joint)
    on a flat ground plane with switchable ``LTM``-driven tarsal claw/pulvillus
    adhesion, Dickinson (1999) aerodynamic forces, 3D thorax pose, and ground forces.

Includes:
  - 7 anatomical DOFs & actuators per leg (42 total) across
    ``("T1_L", "T2_L", "T1_R", "T2_R", "T3_L", "T3_R")``
  - 15 non-leg articulated organ DOFs & actuators (57 articulated DOFs total):
      * 3-DOF head & cervical neck (``neck_yaw``, ``neck_pitch``, ``neck_roll``)
        with Prosternal Organ (PO) hair-plate proprioception & gaze stabilization
      * 2 x 3-DOF wings (``wing_L/R`` stroke, deviation, pitch) with Dickinson,
        Lehmann & Sane (1999 Science) quasi-steady translational + rotational
        aerodynamics, 167 Hz courtship song, and wing campaniform sensilla (wCS)
      * 2 vibrating ~195 Hz halteres (``haltere_L``, ``haltere_R``) computing 3D
        Coriolis gyroscope forces, haltere campaniform sensilla (hCS) feedback,
        and fast vestibulo-cervical neck gaze stabilization
      * 2-DOF feeding proboscis (``proboscis_rostrum``, ``proboscis_haustellum``)
        driven by ``MN9`` (``MN_PER``) & haustellum MNs
      * 2-DOF male abdomen (``abdomen_pitch``, ``abdomen_yaw``) for counter-balance
        and male courtship abdominal flexion
  - Ache & Matheson (2013) nonlinear passive cuticular spring-damping recoil
  - Azevedo et al. (2020) 3-tier (slow / intermediate / fast) ``GluRIIA/IIB``
    Hill-type muscle force hierarchy (~57.9x fast:slow single-spike twitch ratio)
  - Causal 5 ms efferent NMJ conduction FIFO & 5 ms ascending proprioceptive FIFO
  - Closed-loop 10-channel leg + 6-channel organ (PO/wCS/hCS) mechanosensors
    injected into ``MaleCNS`` every 1 ms
  - Optional ``render_camera(...)`` via ``mujoco.Renderer`` and custom readout channels
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping, Sequence

import mujoco
import numpy as np

from flynet.types import MotorOutput

# ---------------------------------------------------------------------------
# Canonical Constants (MaleCNS v1.0 Adult Male 0.820 mg Biomechanical Standard)
# ---------------------------------------------------------------------------

LEG_NAMES_6: tuple[str, ...] = ("T1_L", "T2_L", "T1_R", "T2_R", "T3_L", "T3_R")
MN_POOL_NAMES: tuple[str, ...] = (
    "Tr_dep",
    "Tr_lev",
    "Ti_flex",
    "Ti_ext",
    "Ta_dep",
    "Ta_lev",
    "LTM",
    "ThC_prom",
    "ThC_rem",
    "ThC_add",
    "ThC_rot_ant",
    "ThC_rot_post",
    "Fe_red",
    "TTM_jump",
)
MUSCLE_NAMES: tuple[str, ...] = (
    "Tr_dep",
    "Tr_lev",
    "Ti_flex",
    "Ti_ext",
    "Ta_dep_LTM",
    "Ta_lev",
    "ThC_prom",
    "ThC_rem",
    "ThC_add",
    "ThC_rot_ant",
    "ThC_rot_post",
    "Fe_red",
)
TIER_NAMES: tuple[str, ...] = ("slow", "intermediate", "fast")
JOINT_PREFIXES_7: tuple[str, ...] = (
    "thc_yaw_",
    "thc_pitch_",
    "thc_roll_",
    "coxa_pitch_",
    "cxtr_roll_",
    "femur_tibia_",
    "tibia_tarsus_",
)
SENSORY_CHANNELS_10: tuple[str, ...] = (
    "claw_flex",   # 0: SNpp50 tonic flexion position + hysteresis
    "claw_ext",    # 1: SNpp51 tonic extension position + hysteresis
    "hook_flex",   # 2: SNpp41 half-wave rectified flexion velocity
    "hook_ext",    # 3: SNpp39 half-wave rectified extension velocity
    "club",        # 4: tonotopic Club vibration (100-400 Hz) + movement
    "hp_cx",       # 5: SNpp45 coxal hair-plate joint limit
    "hp_tr",       # 6: SNpp52 trochanteral hair-plate limit
    "cs_load",     # 7: campaniform sensilla cuticular strain (F_n + dF/dt)
    "tactile_ta",  # 8: tarsal touch onset/hold
    "bristle",     # 9: leg bristle sweep/touch baseline
)

ORGAN_JOINT_NAMES_15: tuple[str, ...] = (
    "neck_yaw",
    "neck_pitch",
    "neck_roll",
    "wing_L_stroke",
    "wing_L_dev",
    "wing_L_pitch",
    "wing_R_stroke",
    "wing_R_dev",
    "wing_R_pitch",
    "haltere_L",
    "haltere_R",
    "proboscis_rostrum",
    "proboscis_haustellum",
    "abdomen_pitch",
    "abdomen_yaw",
)
ORGAN_SENSORY_CHANNELS_6: tuple[str, ...] = (
    "po_neck_L",   # 0: Left Prosternal Organ (PO/CO) neck hair-plate proprioceptor
    "po_neck_R",   # 1: Right Prosternal Organ (PO/CO) neck hair-plate proprioceptor
    "wcs_wing_L",  # 2: Left wing-base campaniform sensilla (wCS) aerodynamic strain
    "wcs_wing_R",  # 3: Right wing-base campaniform sensilla (wCS) aerodynamic strain
    "hcs_halt_L",  # 4: Left haltere campaniform sensilla (hCS) Coriolis gyroscope strain
    "hcs_halt_R",  # 5: Right haltere campaniform sensilla (hCS) Coriolis gyroscope strain
)
_ORGAN_BODY_NAMES: tuple[str, ...] = (
    "thorax",
    "head",
    "abdomen",
    "wing_L",
    "wing_R",
    "haltere_L",
    "haltere_R",
    "proboscis_rostrum",
    "proboscis_haustellum",
)
PREMOTOR_IN_NAMES_7: tuple[str, ...] = ("IN06B", "IN07B", "IN08A", "IN09A", "IN19A", "IN19B", "IN21A")

NMJ_DELAY_MS = 5
ASCENDING_SN_DELAY_MS = 5
FLY_MASS_TARGET_MG = 0.820

# Adult male 0.8200 mg mass budget (0.7300 mg articulated non-leg body + 0.0900 mg 6 legs = exact 0.8200 mg)
BODY_MASS_MG: dict[str, float] = {
    "thorax": 0.3400,                # Indirect flight-muscle thorax (sums w/ organs to exact 0.7300 mg)
    "head": 0.0950,                  # 3-DOF articulated head, compound eyes & antennae
    "abdomen": 0.2850,               # 2-DOF articulated male abdomen
    "wing_L": 0.0040,                # 3-DOF left wing
    "wing_R": 0.0040,                # 3-DOF right wing
    "haltere_L": 0.0004,             # 1-DOF left clubbed haltere gyroscope
    "haltere_R": 0.0004,             # 1-DOF right clubbed haltere gyroscope
    "proboscis_rostrum": 0.0007,     # 2-DOF proboscis rostrum (0.0007 + 0.0005 = 0.0012 mg)
    "proboscis_haustellum": 0.0005,  # 2-DOF proboscis haustellum & labellum
}

# Dickinson, Lehmann & Sane (1999, 2002) & Beatus & Cohen (2015) adult male Drosophila aerodynamics & passive torsion
_RHO_AIR_G_MM3 = 1.225e-6          # 1.225 kg/m^3 == 1.225e-6 g/mm^3
_WING_SPAN_MM = 2.35               # Adult male Drosophila wing length R
_WING_CHORD_MM = 0.72              # Mean aerodynamic chord c_bar
_WING_AREA_MM2 = _WING_SPAN_MM * _WING_CHORD_MM  # 1.692 mm^2 per wing
_WING_R2_MM = 0.56 * _WING_SPAN_MM               # 2nd moment of area radius (1.316 mm)
_WING_R3_MM = 0.60 * _WING_SPAN_MM               # 3rd moment of area radius (1.410 mm)
_WING_RCP_MM = 0.65 * _WING_SPAN_MM              # Center of pressure radius (1.5275 mm)
_WING_C_ROT = math.pi * (0.75 - 0.25)            # Sane & Dickinson (2002) Kramer rotational coeff (1.5708)
_WING_STROKE_TILT_RAD = math.radians(3.0)
_WING_MASS_G = BODY_MASS_MG["wing_L"] * 1e-3     # 4.0e-6 g
_WING_I_PHI = (1.0 / 3.0) * _WING_MASS_G * (_WING_SPAN_MM ** 2)  # 7.363e-6 g*mm^2
_WING_I_THETA_WING = 3.50e-7       # Structural wing pitch inertia (g*mm^2)
_WING_I_THETA_EFF = 3.69e-7        # Effective pitch inertia incl. rotational added mass (g*mm^2)
_WING_I_PHI_THETA_EFF = 8.14e-7    # Structural + added-mass stroke-pitch cross inertia (g*mm^2)
_WING_K_RESILIN_BASE = 2.893       # Beatus & Cohen (2015) resilin torsional stiffness (uN*mm/rad)
_WING_C_THETA_BASE = 0.90e-3       # Beatus & Cohen (2015) resilin torsional damping (uN*mm*s/rad)
_WING_X_COM_TH_MM = -0.19          # Fallback whole-body longitudinal CoM offset in thorax frame (mm)

# Haltere gyroscope geometry (30 deg posterior cant per Pringle 1948 / Nalbach 1993)
_HALTERE_KNOB_MASS_G = 0.00034e-3  # 85% of 0.0004 mg haltere mass concentrated in distal club
_HALTERE_KNOB_R_MM = 0.30          # Effective knob radius from metathoracic hinge
_HALTERE_CANT_RAD = math.radians(30.0)
_HALTERE_U_L = np.array([-math.sin(_HALTERE_CANT_RAD), math.cos(_HALTERE_CANT_RAD), 0.0], dtype=np.float64)
_HALTERE_U_R = np.array([-math.sin(_HALTERE_CANT_RAD), -math.cos(_HALTERE_CANT_RAD), 0.0], dtype=np.float64)
_Z_HAT = np.array([0.0, 0.0, 1.0], dtype=np.float64)
LEG_SEGMENT_MASS_MG: dict[str, dict[str, float]] = {
    "T1": {"coxa": 0.0025, "femur": 0.0052, "tibia": 0.0034, "tarsus": 0.0019},  # 0.0130 mg/leg
    "T2": {"coxa": 0.0029, "femur": 0.0060, "tibia": 0.0039, "tarsus": 0.0022},  # 0.0150 mg/leg
    "T3": {"coxa": 0.0033, "femur": 0.0068, "tibia": 0.0045, "tarsus": 0.0024},  # 0.0170 mg/leg
}
# Adult male CT-scaled segment lengths (mm): strictly T1 < T2 < T3
SEGMENT_LENGTHS_MM: dict[str, dict[str, float]] = {
    "T1": {"coxa": 0.170, "femur": 0.610, "tibia": 0.515, "tarsus": 0.425, "total": 1.720},
    "T2": {"coxa": 0.207, "femur": 0.677, "tibia": 0.640, "tarsus": 0.526, "total": 2.050},
    "T3": {"coxa": 0.244, "femur": 0.790, "tibia": 0.827, "tarsus": 0.620, "total": 2.481},
}

# Kinematic resting posture per leg pair:
#   - Exact 90.0 deg internal FTi angle (femur_deg - tibia_deg = 90 deg)
#   - All 6 tarsus tips sit at identical z_rel (~ -0.795 mm below socket) on flat ground!
_LEG_GEOM_SPEC: dict[str, dict[str, float]] = {
    "T1": {
        "coxa_deg": -75.0,
        "femur_deg": 25.0,
        "tibia_deg": -65.0,
        "tarsus_deg": -78.0,
        "r_coxa": 0.044,
        "r_femur": 0.042,
        "r_tibia": 0.031,
        "r_tarsus": 0.022,
        "r_tip": 0.042,
    },
    "T2": {
        "coxa_deg": -72.0,
        "femur_deg": 38.0,
        "tibia_deg": -52.0,
        "tarsus_deg": -76.0,
        "r_coxa": 0.048,
        "r_femur": 0.045,
        "r_tibia": 0.033,
        "r_tarsus": 0.024,
        "r_tip": 0.042,
    },
    "T3": {
        "coxa_deg": -65.0,
        "femur_deg": 45.0,
        "tibia_deg": -45.0,
        "tarsus_deg": -63.0,
        "r_coxa": 0.051,
        "r_femur": 0.048,
        "r_tibia": 0.035,
        "r_tarsus": 0.026,
        "r_tip": 0.044,
    },
}

# (leg_name, seg_type, side_sign [+1 left / -1 right], socket_xyz_mm, yaw_deg, rgba)
LEG_LAYOUT: tuple[tuple[str, str, float, tuple[float, float, float], float, str], ...] = (
    ("T1_L", "T1", +1.0, (0.32, +0.22, -0.16), +45.0, "0.18 0.82 0.66 1"),
    ("T2_L", "T2", +1.0, (-0.02, +0.26, -0.16), +90.0, "0.22 0.60 0.94 1"),
    ("T1_R", "T1", -1.0, (0.32, -0.22, -0.16), -45.0, "0.94 0.72 0.20 1"),
    ("T2_R", "T2", -1.0, (-0.02, -0.26, -0.16), -90.0, "0.92 0.34 0.50 1"),
    ("T3_L", "T3", +1.0, (-0.34, +0.22, -0.16), +135.0, "0.52 0.76 0.36 1"),
    ("T3_R", "T3", -1.0, (-0.34, -0.22, -0.16), -135.0, "0.78 0.50 0.28 1"),
)

DEFAULT_MUJOCO_CFG: dict[str, float] = {
    "timestep_s": 0.0005,          # 2 x 0.5 ms substeps per 1 ms biological step
    "substeps_per_ms": 2,
    "ball_radius_mm": 6.0,         # Standard Janelia 12 mm diameter floating foam ball
    "ball_mass_mg": 45.0,          # Standard 45 mg styrofoam sphere
    "ball_damping_uNmms_rad": 12.0,  # Air-cushion bearing drag -> realistic 15-40 mm/s walking
    "thorax_z_terrain_mm": 0.996,  # All 6 tarsus tips touch z=0 cleanly at t=0
    "thorax_z_treadmill_mm": 0.870,  # Tethered height above ball apex z=0
    # Passive socket & roll stabilization (tonic coxal/trochanteral musculature)
    "thc_yaw_k": 30.0,
    "thc_yaw_b": 1.80,
    "thc_pitch_k": 140.0,
    "thc_pitch_b": 1.80,
    "thc_roll_k": 140.0,
    "thc_roll_b": 1.80,
    "cxtr_roll_k": 130.0,
    "cxtr_roll_b": 1.70,
    "neural_vestibular_only": 1.0,  # Route haltere hCS gaze strictly through MaleCNS SNha->neck MN when engine is bound
    "enable_clap_and_fling": 1.0,  # Weis-Fogh dorsal clap-and-fling wing interaction (inactive at <=155 deg hover)
    "enable_gaze_haltere": 1.0,    # 5 ms haltere Coriolis inverse-dynamics feedforward neck reflex
    "enable_gaze_ocelli": 1.0,     # 5 ms world-frame ocellar horizon roll/pitch neck reflex
    "enable_gaze_optomotor": 1.0,  # 15 ms visual optomotor leaky gaze-hold neck feedback
    "ttm_jump_peak_uN_per_t2": 340.0,  # Calibrated so a single 1 ms TTMn spike crests at ~485 µN bilateral takeoff force!
}

# ---------------------------------------------------------------------------
# 3-Tier Glutamatergic NMJ Parameters (Calibrated to 57.9x Fast:Slow Ratio)
# ---------------------------------------------------------------------------

_NMJ_PARAMS: dict[str, Any] = {
    # Relative tetanic force capacity per tier (sums to 1.0 across full muscle pool)
    "tier_weights": np.array([0.055, 0.235, 0.710], dtype=np.float64),
    # Tsodyks-Markram presynaptic STP: slow facilitates, fast depresses mildly
    "u0": np.array([0.16, 0.30, 0.50], dtype=np.float64),
    "tau_fac_ms": np.array([90.0, 50.0, 18.0], dtype=np.float64),
    "tau_rec_ms": np.array([75.0, 75.0, 35.0], dtype=np.float64),
    # Dual GluRIIA (slow, high-charge) vs GluRIIB (fast, desensitizing) receptor mix
    "frac_iia": np.array([0.85, 0.50, 0.15], dtype=np.float64),
    "frac_iib": np.array([0.15, 0.50, 0.85], dtype=np.float64),
    "tau_iia_ms": 7.0,
    "tau_iib_ms": 2.8,
    "desens_iia": 0.015,
    "desens_iib": 0.07,
    "tau_des_ms": 24.0,
    # Calibrated so single-spike fast:slow Ti_flex isometric peak ratio == 57.9x
    "ca_gain": np.array([0.3138, 0.280, 0.305], dtype=np.float64),
    "tau_ca_ms": np.array([18.0, 7.5, 5.5], dtype=np.float64),
    # Cooperative troponin-C Hill (nH = 3) activation kinetics
    "k50": np.array([0.44, 0.44, 0.41], dtype=np.float64),
    "tau_rise_ms": np.array([24.0, 9.0, 4.2], dtype=np.float64),
    "tau_fall_ms": np.array([32.0, 9.0, 5.5], dtype=np.float64),
    # C1-smooth Zajac/Full-Ahn Hill force-length and force-velocity parameters
    "vmax_l0_s": np.array([5.5, 11.0, 21.0], dtype=np.float64),
    "vmax_rad_s": np.array([18.1, 36.3, 69.2], dtype=np.float64),
    "hill_a_f0": 0.25,
    "hill_f_ecc": 1.40,
    "hill_v_ecc50": 0.080,
    "hill_wl": 0.45,
    "hill_curvature": 4.0,
    "tau_se_vel_ms": 2.0,
    # Octopamine (OA in [0, 1]) modulation
    "oa_release_gain": 0.28,
    "oa_relax_accel": 0.60,
}

# Peak tetanic isometric torque per muscle (µN*mm) scaled for 0.820 mg adult male
# Order: (Tr_dep, Tr_lev, Ti_flex, Ti_ext, Ta_dep_LTM, Ta_lev, ThC_prom, ThC_rem, ThC_add, ThC_rot_ant, ThC_rot_post, Fe_red)
_MUSCLE_MAX_TORQUE_UNMM = np.array(
    [360.0, 390.0, 145.0, 130.0, 75.0, 65.0, 165.0, 185.0, 130.0, 95.0, 95.0, 90.0],
    dtype=np.float64,
)
# Effective tip force lever arm (mm), anatomical internal apodeme moment arm r_apo (mm), & optimal fiber length l0 (mm)
_MUSCLE_LEVER_MM = np.array(
    [1.15, 1.15, 0.94, 0.94, 0.45, 0.45, 1.15, 1.15, 1.10, 0.85, 0.85, 0.85],
    dtype=np.float64,
)
_APODEME_LEVER_MM = np.array(
    [0.048, 0.044, 0.044, 0.040, 0.032, 0.026, 0.045, 0.045, 0.040, 0.030, 0.030, 0.028],
    dtype=np.float64,
)
_MUSCLE_L0_MM = np.array(
    [0.195, 0.175, 0.145, 0.160, 0.115, 0.095, 0.185, 0.185, 0.160, 0.125, 0.125, 0.120],
    dtype=np.float64,
)
# Bi-articular secondary joint moment arms (mm): proximal Ti_flex -> CxTr & femoral LTM -> FTi
_BIART_TI_FLEX_CXTR_MM = 0.010
_BIART_LTM_FTI_MM = 0.018
_HILL_VMAX_L0_S = np.array([5.5, 11.0, 21.0], dtype=np.float64)
_HILL_K_AF0 = 0.25
_HILL_F_ECC = 1.40
_HILL_V_ECC50 = (_HILL_F_ECC - 1.0) / (1.0 + 1.0 / _HILL_K_AF0)  # Exact C1 match at v=0 (0.080)
_HILL_WL = 0.45
_CAPSULE_MARGIN_RAD = math.radians(12.0)

# Expanded non-leg organ pool count: 26 legacy + 10 gaze/neck 3-axis + 4 aMN + 2 cibarial (MN11/MN12)
_N_ORG_POOLS = 42
_GAZE_K_NECK = 45.0
_GAZE_B_NECK = 0.85
_GAZE_HALT_GAIN = 0.28
_GAZE_K_OC = np.array([0.0, 22.0, 22.0], dtype=np.float64)
_GAZE_K_VIS_I = 34.0
_GAZE_K_VIS_V = 0.25
_ANT_MAX_RAD = math.radians(18.0)
_ANT_SLOW_MAX_RAD = math.radians(15.0)
_ANT_FAST_MAX_RAD = math.radians(14.0)
_ANT_TAU_SLOW_MS = 85.0
_ANT_TAU_FAST_MS = 12.0
_LEG_STIFFNESS_SCALE = np.array([0.88, 1.00, 0.88, 1.00, 1.16, 1.16], dtype=np.float64)  # T1 < T2 < T3
_POOL_NEFF = np.array([
    [3.0, 2.0, 1.5],  # 0: Tr_dep
    [4.0, 2.5, 1.5],  # 1: Tr_lev
    [5.0, 3.0, 2.0],  # 2: Ti_flex
    [1.0, 1.0, 1.0],  # 3: Ti_ext (SETi / FETi)
    [4.0, 2.5, 1.5],  # 4: Ta_dep_LTM
    [2.0, 1.5, 1.0],  # 5: Ta_lev
    [3.0, 2.0, 1.5],  # 6: ThC_prom
    [3.0, 2.0, 1.5],  # 7: ThC_rem
    [2.5, 1.5, 1.0],  # 8: ThC_add
    [2.0, 1.5, 1.0],  # 9: ThC_rot_ant
    [2.0, 1.5, 1.0],  # 10: ThC_rot_post
    [2.0, 1.5, 1.0],  # 11: Fe_red
], dtype=np.float64)

# Ache & Matheson (2013 Curr Biol) nonlinear passive cuticular elasticity
_PASSIVE_CUTICLE: dict[str, float] = {
    "cxtr_k": 55.0,      # µN*mm/rad (compliant postural support carrying 8.04 µN cleanly)
    "cxtr_alpha": 4.5,   # rad^-2 cubic stiffening
    "cxtr_b": 0.65,      # µN*mm*s/rad
    "ft_k": 42.0,        # µN*mm/rad
    "ft_alpha": 4.5,
    "ft_b": 0.48,
    "ta_k": 24.0,
    "ta_alpha": 3.5,
    "ta_b": 0.26,
    "kappa_hist": 0.08,
    "tau_hist_ms": 250.0,
}

# 100-400 Hz substrate/stepping vibration modal oscillators (Club FeCO tonotopy)
_VIB_MODES_HZ = np.array([140.0, 250.0, 370.0], dtype=np.float64)
_VIB_MODES_TAU_MS = np.array([12.0, 9.0, 6.5], dtype=np.float64)
_VIB_MODES_WEIGHT = np.array([0.45, 0.35, 0.20], dtype=np.float64)

# Wing / neck / non-leg campaniform sensilla tokens excluded from leg ch7 (cs_load)
_NON_LEG_CS_PREFIXES: tuple[str, ...] = (
    "SApp01", "SApp02", "SApp03", "SApp05", "SApp06", "SApp07", "SApp08", "SApp15",
    "SNpp20", "SNpp24", "SNpp34",
)
_BRISTLE_SITE_ALIAS: dict[str, int] = {
    "eye_head_l": 0, "eye_l": 0, "eyes_l": 0, "head_l": 0, "eyes_head_l": 0,
    "eye_head_r": 1, "eye_r": 1, "eyes_r": 1, "head_r": 1, "eyes_head_r": 1,
    "antenna_l": 2, "ant_l": 2, "antennae_l": 2,
    "antenna_r": 3, "ant_r": 3, "antennae_r": 3,
    "notum_l": 4, "thorax_l": 4,
    "notum_r": 5, "thorax_r": 5,
    "wing_margin_l": 6, "wing_l": 6, "wings_l": 6,
    "wing_margin_r": 7, "wing_r": 7, "wings_r": 7,
    "abdomen_l": 8, "abd_l": 8,
    "abdomen_r": 9, "abd_r": 9,
}


def _filter_pure_leg_cs_indices(engine: Any | None, idx: np.ndarray) -> np.ndarray:
    """Exclude wing/neck/haltere SApp & non-leg SNpp20/24/34 types from leg cs_load (ch7)."""
    if engine is None or idx.size == 0:
        return idx
    cell_types = getattr(engine, "cell_types", None)
    if cell_types is None:
        tables = getattr(engine, "tables_np", None)
        if isinstance(tables, dict):
            cell_types = tables.get("cell_types", None)
    if cell_types is None:
        return idx
    n_ct = len(cell_types)
    keep: list[int] = []
    for raw_i in idx:
        ii = int(raw_i)
        if ii < 0 or ii >= n_ct:
            continue
        ct_str = str(cell_types[ii])
        tokens = [tok.strip() for tok in ct_str.split(",") if tok.strip()]
        if any(tok.startswith(pref) for tok in tokens for pref in _NON_LEG_CS_PREFIXES):
            continue
        keep.append(ii)
    return np.asarray(keep, dtype=np.int64) if keep else np.empty(0, dtype=np.int64)


# ---------------------------------------------------------------------------
# Geometry, Hill Muscle & Physics Helpers
# ---------------------------------------------------------------------------

def hill_force_length(l_norm: np.ndarray | float) -> np.ndarray:
    """Active insect sarcomere force-length relation f_L(l / l_0) with f_L(1.0) == 1.0."""
    ln = np.asarray(l_norm, dtype=np.float64)
    return np.maximum(0.05, np.exp(-(((ln - 1.0) / _HILL_WL) ** 2)))


def hill_force_velocity(v_norm: np.ndarray | float) -> np.ndarray:
    """Exact C1-smooth Hill force-velocity curve f_V(v / v_max) (K_Hill = 0.25, f_ecc = 1.40, v_ecc50 = 0.080)."""
    vn = np.asarray(v_norm, dtype=np.float64)
    v_pos = np.maximum(0.0, vn)
    v_neg = np.maximum(0.0, -vn)
    f_conc = np.maximum(0.05, (1.0 - v_pos) / (1.0 + v_pos / _HILL_K_AF0))
    f_ecc = 1.0 + (_HILL_F_ECC - 1.0) * (v_neg / (v_neg + _HILL_V_ECC50))
    return np.where(vn >= 0.0, f_conc, f_ecc)


def hill_passive_pe(l_norm: np.ndarray | float) -> np.ndarray:
    """Passive parallel-elastic sarcomere force f_PE(l / l_0) (strictly 0.0 for l / l_0 <= 1.08)."""
    ln = np.asarray(l_norm, dtype=np.float64)
    stretch = np.maximum(0.0, ln - 1.08)
    return 0.06 * np.expm1(np.minimum(3.0, 5.5 * stretch))


def cuticular_capsule_stop_torque(
    q: np.ndarray,
    qdot: np.ndarray,
    q_min: np.ndarray,
    q_max: np.ndarray,
    margin_rad: float = _CAPSULE_MARGIN_RAD,
) -> np.ndarray:
    """Outer-margin exponential cuticular joint-capsule end-stop torque (exact 0.0 across interior ROM)."""
    e_hi = np.maximum(0.0, q - (q_max - margin_rad))
    e_lo = np.maximum(0.0, (q_min + margin_rad) - q)
    elastic = -14.0 * (np.expm1(np.minimum(3.5, 11.0 * e_hi)) - np.expm1(np.minimum(3.5, 11.0 * e_lo)))
    damp = -0.45 * np.minimum(1.0, (e_hi + e_lo) / max(1e-6, margin_rad)) * qdot
    return elastic + damp


def _seg_vec(length_mm: float, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    return length_mm * math.cos(rad), length_mm * math.sin(rad)


def _capsule_inertia_diag(mass_g: float, length_mm: float, radius_mm: float) -> tuple[float, float, float]:
    i_axis = 0.5 * mass_g * (radius_mm ** 2)
    i_perp = mass_g * ((length_mm ** 2) / 12.0 + 0.25 * (radius_mm ** 2))
    floor = 1e-10
    return (max(i_axis, floor), max(i_perp, floor), max(i_perp, floor))


def _coba_lif_rate_hz(g_mech_ns: np.ndarray) -> np.ndarray:
    """Analytical COBA-LIF firing rate (Hz) for primary *Drosophila* mechanosensors."""
    g = np.maximum(0.0, g_mech_ns)
    g_l, c_m, e_l, v_th, v_res, t_ref = 1.2, 15.0, -58.0, -45.0, -60.0, 3.0
    g_tot = g_l + g
    v_inf = (g_l * e_l) / g_tot
    margin = v_inf - v_th
    rates = np.zeros_like(g, dtype=np.float64)
    supra = margin > 0.05
    if np.any(supra):
        tau_eff = c_m / g_tot[supra]
        ratio = np.maximum(1.0 + 1e-6, (v_inf[supra] - v_res) / margin[supra])
        rates[supra] = 1000.0 / (t_ref + tau_eff * np.log(ratio))
    near = (~supra) & (g > 0.05) & (margin > -3.5)
    if np.any(near):
        rates[near] = 10.0 * np.exp(margin[near] / 1.1)
    return rates


def _as_numpy_1d(arr: Any) -> np.ndarray:
    if arr is None:
        return np.empty(0, dtype=np.float64)
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy().ravel()
    return np.asarray(arr).ravel()


def _build_readout_tensor(indices: np.ndarray, device: Any | None = None) -> Any | None:
    if indices.size == 0:
        return None
    try:
        import torch

        t = torch.as_tensor(indices, dtype=torch.long)
        if device is not None:
            t = t.to(device=device)
        return t
    except Exception:
        return None


def _pack_pcg64(rng: np.random.Generator) -> np.ndarray:
    """Serialize NumPy PCG64 Generator state into 6 uint64 values (100% pickle-free)."""
    st_outer = rng.bit_generator.state
    st = st_outer["state"]
    s, inc = int(st["state"]), int(st["inc"])
    mask = (1 << 64) - 1
    return np.array(
        [
            s & mask,
            s >> 64,
            inc & mask,
            inc >> 64,
            int(st_outer["has_uint32"]),
            int(st_outer["uinteger"]),
        ],
        dtype=np.uint64,
    )


def _unpack_pcg64(rng: np.random.Generator, arr: np.ndarray) -> None:
    """Restore NumPy PCG64 Generator state from 6 uint64 values."""
    a = np.asarray(arr, dtype=np.uint64).ravel()
    if a.size != 6:
        return
    rng.bit_generator.state = {
        "bit_generator": "PCG64",
        "state": {
            "state": int(a[0]) | (int(a[1]) << 64),
            "inc": int(a[2]) | (int(a[3]) << 64),
        },
        "has_uint32": int(a[4]),
        "uinteger": int(a[5]),
    }


def _partition_vnc_indices_per_leg(engine: Any, idx_all: np.ndarray, query_name: str) -> list[np.ndarray]:
    """Partition VNC interneuron indices into 6 leg neuromeres (T1_L, T2_L, T1_R, T2_R, T3_L, T3_R)."""
    empty = [np.empty(0, dtype=np.int64) for _ in range(6)]
    if idx_all.size == 0:
        return empty
    tables = getattr(engine, "tables_np", None)
    if isinstance(tables, dict) and "pos_um" in tables and "sides" in tables:
        pos_um = np.asarray(tables["pos_um"], dtype=np.float64)
        sides = tables["sides"]
        z_cent = np.array([540.0, 730.0, 980.0], dtype=np.float64)
        if "mn_leg_id" in tables:
            mn_leg = np.asarray(tables["mn_leg_id"])
            for seg_i, leg_pair in enumerate(((0, 2), (1, 3), (4, 5))):
                m = (mn_leg == leg_pair[0]) | (mn_leg == leg_pair[1])
                if np.any(m):
                    z_cent[seg_i] = float(np.mean(pos_um[m, 2]))
        seg_side_to_leg = {
            (0, "L"): 0,
            (1, "L"): 1,
            (0, "R"): 2,
            (1, "R"): 3,
            (2, "L"): 4,
            (2, "R"): 5,
        }
        buckets: list[list[int]] = [[] for _ in range(6)]
        x_mid = float(np.median(pos_um[idx_all, 0])) if idx_all.size > 0 else 400.0
        for nid in idx_all:
            ii = int(nid)
            if ii >= pos_um.shape[0]:
                continue
            seg_i = int(np.argmin(np.abs(z_cent - pos_um[ii, 2])))
            sd = str(sides[ii]).strip().upper()
            if sd in ("L", "LEFT"):
                buckets[seg_side_to_leg[(seg_i, "L")]].append(ii)
            elif sd in ("R", "RIGHT"):
                buckets[seg_side_to_leg[(seg_i, "R")]].append(ii)
            else:
                s_est = "L" if pos_um[ii, 0] >= x_mid else "R"
                buckets[seg_side_to_leg[(seg_i, s_est)]].append(ii)
        return [np.unique(np.asarray(b, dtype=np.int64)) if b else np.empty(0, dtype=np.int64) for b in buckets]

    idx_l = _resolve_query_indices(engine, (query_name,), side="L")
    idx_r = _resolve_query_indices(engine, (query_name,), side="R")
    if idx_l.size > 0 or idx_r.size > 0:
        return [idx_l, idx_l, idx_r, idx_r, idx_l, idx_r]
    return [idx_all.copy() for _ in range(6)]


def _resolve_query_indices(
    engine: Any | None,
    query: int | str | Sequence[int | str],
    side: str | None = None,
) -> np.ndarray:
    """Resolve an arbitrary query (int, str, or sequence) via duck-typed engine."""
    if engine is None or not hasattr(engine, "resolve_indices"):
        return np.empty(0, dtype=np.int64)
    items: list[int | str]
    if isinstance(query, (int, np.integer, str)):
        items = [query]  # type: ignore[list-item]
    else:
        items = list(query)
    parts: list[np.ndarray] = []
    for item in items:
        try:
            res = engine.resolve_indices(item, side=side)
        except TypeError:
            try:
                res = engine.resolve_indices(item)
            except Exception:
                continue
        except Exception:
            continue
        idx = _as_numpy_1d(res).astype(np.int64, copy=False)
        if idx.size > 0:
            parts.append(idx)
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts))


def _compute_treadmill_rest_pitch_deg(
    seg_type: str,
    socket_xyz: tuple[float, float, float],
    yaw_deg: float,
    thorax_z: float,
    ball_radius: float,
) -> float:
    """Compute resting Coxa-Trochanter pitch offset (deg) so tarsus tip kisses sphere."""
    lens = SEGMENT_LENGTHS_MM[seg_type]
    gs = _LEG_GEOM_SPEC[seg_type]
    cx_x, cx_z = _seg_vec(lens["coxa"], gs["coxa_deg"])
    fe_x, fe_z = _seg_vec(lens["femur"], gs["femur_deg"])
    ti_x, ti_z = _seg_vec(lens["tibia"], gs["tibia_deg"])
    ta_x, ta_z = _seg_vec(lens["tarsus"], gs["tarsus_deg"])

    r_leg_x = fe_x + ti_x + ta_x
    r_leg_z = fe_z + ti_z + ta_z
    sx, sy, sz = socket_xyz
    yaw_rad = math.radians(yaw_deg)

    # Search small pitch angle theta (deg) around +Y axis (positive pitches downward)
    # so distance from ball center (0, 0, -R) equals R + r_tip
    target_dist = ball_radius + gs["r_tip"] - 0.001
    best_deg = 0.0
    best_err = 1e9
    for step in range(-300, 451):
        deg = step * 0.1
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        # Rotation around local +Y axis: x' = x*c + z*s, z' = -x*s + z*c
        rx = cx_x + r_leg_x * c + r_leg_z * s
        rz = cx_z - r_leg_x * s + r_leg_z * c
        wx = sx + rx * math.cos(yaw_rad)
        wy = sy + rx * math.sin(yaw_rad)
        wz = thorax_z + sz + rz
        dist = math.sqrt(wx * wx + wy * wy + (wz + ball_radius) ** 2)
        err = abs(dist - target_dist)
        if err < best_err:
            best_err = err
            best_deg = deg
    return best_deg


# ---------------------------------------------------------------------------
# Procedural Adult Male 0.820 mg 57-DOF Whole-Body MJCF Builder
# ---------------------------------------------------------------------------

def build_male_fly_mjcf_xml(
    mode: Literal["mujoco_treadmill", "mujoco_terrain"] = "mujoco_treadmill",
    cfg: dict[str, Any] | None = None,
) -> tuple[str, np.ndarray]:
    """Build procedural MJCF XML for the 0.820 mg 57-DOF adult male *Drosophila*.

    Articulates all 42 leg DOFs (6 legs x 7 joints) plus 15 whole-body organ DOFs:
      - 3-DOF head & cervical neck (``neck_yaw``, ``neck_pitch``, ``neck_roll``)
      - 2 x 3-DOF wings (``wing_L/R_{stroke,dev,pitch}``)
      - 2 x 1-DOF vibrating halteres (``haltere_L``, ``haltere_R``)
      - 2-DOF proboscis (``proboscis_rostrum``, ``proboscis_haustellum``)
      - 2-DOF male abdomen (``abdomen_pitch``, ``abdomen_yaw``)

    Returns:
        ``(xml_string, rest_cxtr_rad_6)`` where ``rest_cxtr_rad_6`` holds the
        calibrated neutral resting Coxa-Trochanter pitch angles for the 6 legs.
    """
    if mode not in ("mujoco_treadmill", "mujoco_terrain"):
        raise ValueError(f"Unsupported MuJoCo mode {mode!r}; expected 'mujoco_treadmill' or 'mujoco_terrain'")

    p = dict(DEFAULT_MUJOCO_CFG)
    if cfg:
        p.update(cfg)

    ball_r = float(p["ball_radius_mm"])
    ball_m_g = float(p["ball_mass_mg"]) * 1e-3
    ball_i = 0.4 * ball_m_g * (ball_r ** 2)  # Solid/uniform foam sphere inertia (g*mm^2)
    ball_damp = float(p["ball_damping_uNmms_rad"])

    thorax_z = float(p["thorax_z_treadmill_mm"] if mode == "mujoco_treadmill" else p["thorax_z_terrain_mm"])

    # Exact articulated non-leg body masses (g; sum == 0.7300 mg -> total fly == exact 0.8200 mg)
    m_th = BODY_MASS_MG["thorax"] * 1e-3
    m_hd = BODY_MASS_MG["head"] * 1e-3
    m_ab = BODY_MASS_MG["abdomen"] * 1e-3
    m_wg = BODY_MASS_MG["wing_L"] * 1e-3
    m_hl = BODY_MASS_MG["haltere_L"] * 1e-3
    m_pr = BODY_MASS_MG["proboscis_rostrum"] * 1e-3
    m_ph = BODY_MASS_MG["proboscis_haustellum"] * 1e-3

    # Principal ellipsoid / capsule inertias (g*mm^2) per articulated body
    i_th = (
        max(1e-10, 0.2 * m_th * (0.31**2 + 0.30**2)),
        max(1e-10, 0.2 * m_th * (0.49**2 + 0.30**2)),
        max(1e-10, 0.2 * m_th * (0.49**2 + 0.31**2)),
    )
    i_hd = (
        max(1e-10, 0.2 * m_hd * (0.26**2 + 0.21**2)),
        max(1e-10, 0.2 * m_hd * (0.21**2 + 0.21**2)),
        max(1e-10, 0.2 * m_hd * (0.21**2 + 0.26**2)),
    )
    i_ab = (
        max(1e-10, 0.2 * m_ab * (0.31**2 + 0.29**2)),
        max(1e-10, 0.2 * m_ab * (0.56**2 + 0.29**2)),
        max(1e-10, 0.2 * m_ab * (0.56**2 + 0.31**2)),
    )
    i_wg = (
        max(1e-10, 0.2 * m_wg * (0.34**2 + 0.015**2)),
        max(1e-10, 0.2 * m_wg * (1.15**2 + 0.015**2)),
        max(1e-10, 0.2 * m_wg * (1.15**2 + 0.34**2)),
    )
    i_hl = _capsule_inertia_diag(m_hl, 0.30, 0.042)
    i_pr = _capsule_inertia_diag(m_pr, 0.149, 0.032)
    i_ph = _capsule_inertia_diag(m_ph, 0.132, 0.028)

    if mode == "mujoco_treadmill":
        # Vertical pin tether with dorsal collar: x, y, roll, pitch, yaw fixed;
        # free downward Z compliance transfers the fly's full ~8.0442 µN body weight
        # onto the floating ball while the dorsal collar prevents upward launch.
        thorax_joints = """
      <joint name="thorax_z" type="slide" pos="0 0 0" axis="0 0 1"
             limited="true" range="-0.25 0.015"
             stiffness="0.0" damping="1.20"
             solreflimit="0.002 1.0" solimplimit="0.96 0.995 0.001"/>
"""
        arena_xml = f"""
    <geom name="tether_pin" type="cylinder" fromto="-0.08 0 2.25 -0.08 0 1.15" size="0.038"
          density="0" contype="0" conaffinity="0" rgba="0.65 0.72 0.80 1"/>
    <geom name="tether_collar" type="cylinder" fromto="-0.08 0 1.22 -0.08 0 1.12" size="0.072"
          density="0" contype="0" conaffinity="0" rgba="0.32 0.38 0.48 1"/>
    <geom name="ball_cup" type="cylinder" pos="0 0 {-ball_r * 2.0 - 0.35:.4f}" size="{ball_r * 0.75:.4f} 0.35"
          density="0" contype="0" conaffinity="0" rgba="0.14 0.17 0.22 1"/>
    <body name="treadmill_ball" pos="0 0 {-ball_r:.4f}">
      <inertial pos="0 0 0" mass="{ball_m_g:.8e}" diaginertia="{ball_i:.6e} {ball_i:.6e} {ball_i:.6e}"/>
      <joint name="ball_rot" type="ball" pos="0 0 0" damping="{ball_damp:.4f}" armature="2.0e-3"/>
      <geom name="ball_geom" type="sphere" size="{ball_r:.4f}" material="ball_mat"
            contype="2" conaffinity="1" friction="2.2 0.02 0.002"
            solref="0.0012 1.0" solimp="0.98 0.998 0.0005"/>
    </body>
"""
        arena_sensors = """
    <ballquat name="s_ball_quat" joint="ball_rot"/>
    <ballangvel name="s_ball_angvel" joint="ball_rot"/>
    <jointpos name="s_thorax_z" joint="thorax_z"/>
    <frameangvel name="s_thorax_angvel" objtype="body" objname="thorax"/>
"""
        cam_block = """
    <camera name="side" pos="0.0 -8.5 1.2" xyaxes="1 0 0 0 0.15 0.99" fovy="44"/>
    <camera name="top" pos="0.0 0.0 8.5" xyaxes="0 1 0 -1 0 0" fovy="44"/>
    <camera name="front" pos="8.5 0.0 1.5" xyaxes="0 1 0 -0.20 0 0.98" fovy="44"/>
    <camera name="hero" pos="6.2 -5.8 3.6" xyaxes="0.68 0.73 0.0 -0.32 0.30 0.90" fovy="44"/>
"""
    else:
        # Free-moving 6-DOF root joint on flat ground plane!
        thorax_joints = """
      <joint name="root_free" type="free"/>
"""
        arena_xml = """
    <geom name="ground" type="plane" size="250.0 250.0 1.0" material="stage_mat"
          contype="2" conaffinity="1" friction="2.2 0.02 0.002"
          solref="0.0012 1.0" solimp="0.98 0.998 0.0005"/>
"""
        arena_sensors = """
    <framepos name="s_thorax_pos" objtype="body" objname="thorax"/>
    <framequat name="s_thorax_quat" objtype="body" objname="thorax"/>
    <framelinvel name="s_thorax_linvel" objtype="body" objname="thorax"/>
    <frameangvel name="s_thorax_angvel" objtype="body" objname="thorax"/>
"""
        cam_block = """
    <camera name="side" mode="trackcom" target="thorax" pos="0.0 -6.0 1.5" xyaxes="1 0 0 0 0.25 0.97" fovy="44"/>
    <camera name="top" mode="trackcom" target="thorax" pos="0.0 0.0 7.0" xyaxes="0 1 0 -1 0 0" fovy="44"/>
    <camera name="front" mode="trackcom" target="thorax" pos="6.0 0.0 1.8" xyaxes="0 1 0 -0.25 0 0.97" fovy="44"/>
    <camera name="hero" mode="trackcom" target="thorax" pos="4.5 -4.2 3.2" xyaxes="0.68 0.73 0.0 -0.35 0.32 0.88" fovy="44"/>
"""

    legs_xml: list[str] = []
    actuators_xml: list[str] = []
    sensors_xml: list[str] = []
    rest_cxtr_deg = np.zeros(6, dtype=np.float64)

    thc_yk, thc_yb = float(p["thc_yaw_k"]), float(p["thc_yaw_b"])
    thc_pk, thc_pb = float(p["thc_pitch_k"]), float(p["thc_pitch_b"])
    thc_rk, thc_rb = float(p["thc_roll_k"]), float(p["thc_roll_b"])
    cxtr_rk, cxtr_rb = float(p["cxtr_roll_k"]), float(p["cxtr_roll_b"])
    cx_k, cx_b = _PASSIVE_CUTICLE["cxtr_k"], _PASSIVE_CUTICLE["cxtr_b"]
    ft_k, ft_b = _PASSIVE_CUTICLE["ft_k"], _PASSIVE_CUTICLE["ft_b"]
    ta_k, ta_b = _PASSIVE_CUTICLE["ta_k"], _PASSIVE_CUTICLE["ta_b"]

    for idx, (leg_name, seg_type, _side_sign, (sx, sy, sz), yaw_deg, rgba) in enumerate(LEG_LAYOUT):
        lens = SEGMENT_LENGTHS_MM[seg_type]
        gs = _LEG_GEOM_SPEC[seg_type]
        ms = LEG_SEGMENT_MASS_MG[seg_type]

        cx_x, cx_z = _seg_vec(lens["coxa"], gs["coxa_deg"])
        fe_x, fe_z = _seg_vec(lens["femur"], gs["femur_deg"])
        ti_x, ti_z = _seg_vec(lens["tibia"], gs["tibia_deg"])
        ta_x, ta_z = _seg_vec(lens["tarsus"], gs["tarsus_deg"])

        m_cx = ms["coxa"] * 1e-3
        m_fe = ms["femur"] * 1e-3
        m_ti = ms["tibia"] * 1e-3
        m_ta = ms["tarsus"] * 1e-3
        icx = _capsule_inertia_diag(m_cx, lens["coxa"], gs["r_coxa"])
        ife = _capsule_inertia_diag(m_fe, lens["femur"], gs["r_femur"])
        iti = _capsule_inertia_diag(m_ti, lens["tibia"], gs["r_tibia"])
        ita = _capsule_inertia_diag(m_ta, lens["tarsus"], gs["r_tarsus"])

        if mode == "mujoco_treadmill":
            cx_ref_deg = _compute_treadmill_rest_pitch_deg(
                seg_type, (sx, sy, sz), yaw_deg, thorax_z, ball_r
            )
        else:
            cx_ref_deg = 0.8  # Light positive rest posture onto flat plane
        rest_cxtr_deg[idx] = cx_ref_deg

        r_tip = gs["r_tip"]
        r_site = r_tip + 0.015

        # Male T1 sex comb visual highlight
        sex_comb_xml = ""
        if seg_type == "T1":
            sex_comb_xml = (
                f'<geom name="sex_comb_{leg_name}" type="box" '
                f'pos="{0.35 * ta_x:.4f} 0.022 {0.35 * ta_z:.4f}" size="0.035 0.008 0.012" '
                f'density="0" contype="0" conaffinity="0" rgba="0.10 0.07 0.05 1"/>'
            )

        legs_xml.append(f"""
      <body name="coxa_{leg_name}" pos="{sx:.4f} {sy:.4f} {sz:.4f}" euler="0 0 {yaw_deg:.1f}">
        <inertial pos="{0.5 * cx_x:.4f} 0 {0.5 * cx_z:.4f}" mass="{m_cx:.8e}" diaginertia="{icx[0]:.4e} {icx[1]:.4e} {icx[2]:.4e}"/>
        <joint name="thc_yaw_{leg_name}" type="hinge" axis="0 0 1" limited="true" range="-42.0 42.0"
               stiffness="{thc_yk:.3f}" damping="{thc_yb:.4f}" armature="4.5e-3" solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <joint name="thc_pitch_{leg_name}" type="hinge" axis="0 1 0" limited="true" range="-35.0 45.0"
               stiffness="{thc_pk:.3f}" damping="{thc_pb:.4f}" armature="5.0e-3" solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <joint name="thc_roll_{leg_name}" type="hinge" axis="1 0 0" limited="true" range="-25.0 25.0"
               stiffness="{thc_rk:.3f}" damping="{thc_rb:.4f}" armature="5.0e-3" solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <geom name="coxa_geom_{leg_name}" type="capsule" fromto="0 0 0 {cx_x:.4f} 0 {cx_z:.4f}" size="{gs['r_coxa']:.4f}"
              density="0" contype="0" conaffinity="0" rgba="0.30 0.19 0.11 1"/>
        <body name="femur_{leg_name}" pos="{cx_x:.4f} 0 {cx_z:.4f}">
          <inertial pos="{0.5 * fe_x:.4f} 0 {0.5 * fe_z:.4f}" mass="{m_fe:.8e}" diaginertia="{ife[0]:.4e} {ife[1]:.4e} {ife[2]:.4e}"/>
          <joint name="coxa_pitch_{leg_name}" type="hinge" axis="0 1 0" limited="true" range="-55.0 65.0"
                 springref="{cx_ref_deg:.2f}" stiffness="{cx_k:.3f}" damping="{cx_b:.4f}" armature="3.5e-3"
                 solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
          <joint name="cxtr_roll_{leg_name}" type="hinge" axis="1 0 0" limited="true" range="-30.0 30.0"
                 stiffness="{cxtr_rk:.3f}" damping="{cxtr_rb:.4f}" armature="5.0e-3"
                 solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
          <geom name="femur_geom_{leg_name}" type="capsule" fromto="0 0 0 {fe_x:.4f} 0 {fe_z:.4f}" size="{gs['r_femur']:.4f}"
                density="0" contype="0" conaffinity="0" rgba="0.54 0.35 0.16 1"/>
          <geom name="knee_joint_{leg_name}" type="sphere" pos="{fe_x:.4f} 0 {fe_z:.4f}" size="{gs['r_femur'] * 1.05:.4f}"
                density="0" contype="0" conaffinity="0" rgba="0.24 0.15 0.09 1"/>
          <body name="tibia_{leg_name}" pos="{fe_x:.4f} 0 {fe_z:.4f}">
            <inertial pos="{0.5 * ti_x:.4f} 0 {0.5 * ti_z:.4f}" mass="{m_ti:.8e}" diaginertia="{iti[0]:.4e} {iti[1]:.4e} {iti[2]:.4e}"/>
            <joint name="femur_tibia_{leg_name}" type="hinge" axis="0 1 0" limited="true" range="-75.0 75.0"
                   springref="0.0" stiffness="{ft_k:.3f}" damping="{ft_b:.4f}" armature="2.5e-3"
                   solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
            <geom name="tibia_geom_{leg_name}" type="capsule" fromto="0 0 0 {ti_x:.4f} 0 {ti_z:.4f}" size="{gs['r_tibia']:.4f}"
                  density="0" contype="0" conaffinity="0" rgba="0.64 0.43 0.20 1"/>
            <body name="tarsus_{leg_name}" pos="{ti_x:.4f} 0 {ti_z:.4f}">
              <inertial pos="{0.5 * ta_x:.4f} 0 {0.5 * ta_z:.4f}" mass="{m_ta:.8e}" diaginertia="{ita[0]:.4e} {ita[1]:.4e} {ita[2]:.4e}"/>
              <joint name="tibia_tarsus_{leg_name}" type="hinge" axis="0 1 0" limited="true" range="-60.0 60.0"
                     springref="0.0" stiffness="{ta_k:.3f}" damping="{ta_b:.4f}" armature="1.5e-3"
                     solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
              <geom name="tarsus_geom_{leg_name}" type="capsule" fromto="0 0 0 {ta_x:.4f} 0 {ta_z:.4f}" size="{gs['r_tarsus']:.4f}"
                    density="0" contype="0" conaffinity="0" rgba="0.72 0.50 0.25 1"/>
              {sex_comb_xml}
              <geom name="tarsus_tip_{leg_name}" type="sphere" pos="{ta_x:.4f} 0 {ta_z:.4f}" size="{r_tip:.4f}" density="0"
                    contype="1" conaffinity="2" friction="2.2 0.02 0.002"
                    solref="0.0012 1.0" solimp="0.98 0.998 0.0005" rgba="{rgba}"/>
              <site name="tarsus_site_{leg_name}" pos="{ta_x:.4f} 0 {ta_z:.4f}" size="{r_site:.4f}" rgba="1 1 1 0"/>
            </body>
          </body>
        </body>
      </body>
""")

        # 7 independent torque actuators per leg (42 total, torque in µN*mm)
        actuators_xml.append(f"""
    <motor name="act_thc_yaw_{leg_name}" joint="thc_yaw_{leg_name}" gear="1.0" ctrllimited="true" ctrlrange="-280.0 280.0"/>
    <motor name="act_thc_pitch_{leg_name}" joint="thc_pitch_{leg_name}" gear="1.0" ctrllimited="true" ctrlrange="-220.0 220.0"/>
    <motor name="act_thc_roll_{leg_name}" joint="thc_roll_{leg_name}" gear="1.0" ctrllimited="true" ctrlrange="-160.0 160.0"/>
    <motor name="act_cxtr_{leg_name}" joint="coxa_pitch_{leg_name}" gear="1.0" ctrllimited="true" ctrlrange="-350.0 350.0"/>
    <motor name="act_cxtr_roll_{leg_name}" joint="cxtr_roll_{leg_name}" gear="1.0" ctrllimited="true" ctrlrange="-160.0 160.0"/>
    <motor name="act_ft_{leg_name}" joint="femur_tibia_{leg_name}" gear="1.0" ctrllimited="true" ctrlrange="-250.0 250.0"/>
    <motor name="act_ta_{leg_name}" joint="tibia_tarsus_{leg_name}" gear="1.0" ctrllimited="true" ctrlrange="-120.0 120.0"/>
""")

        sensors_xml.append(f"""
    <touch name="s_load_{leg_name}" site="tarsus_site_{leg_name}"/>
    <velocimeter name="s_tip_vel_{leg_name}" site="tarsus_site_{leg_name}"/>
""")

    body_col = 'contype="1" conaffinity="2"' if mode == "mujoco_terrain" else 'contype="0" conaffinity="0"'

    # 15 non-leg articulated organ bodies (Head+Neck 3, Proboscis 2, Wings 6, Halteres 2, Abdomen 2)
    organs_xml = f"""
      <!-- 1. 3-DOF Articulated Head & Cervical Neck + 2-DOF Proboscis -->
      <body name="head" pos="0.46 0 0.03">
        <inertial pos="0.18 0 0.01" mass="{m_hd:.8e}" diaginertia="{i_hd[0]:.5e} {i_hd[1]:.5e} {i_hd[2]:.5e}"/>
        <joint name="neck_yaw" type="hinge" axis="0 0 1" limited="true" range="-35.0 35.0"
               springref="0.0" stiffness="45.0" damping="0.85" armature="5.0e-4"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <joint name="neck_pitch" type="hinge" axis="0 1 0" limited="true" range="-30.0 30.0"
               springref="0.0" stiffness="45.0" damping="0.85" armature="5.0e-4"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <joint name="neck_roll" type="hinge" axis="1 0 0" limited="true" range="-35.0 35.0"
               springref="0.0" stiffness="45.0" damping="0.85" armature="5.0e-4"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <geom name="head_geom" type="ellipsoid" pos="0.18 0 0.01" size="0.21 0.26 0.21" density="0" {body_col} rgba="0.56 0.36 0.14 1"/>
        <geom name="eye_left" type="ellipsoid" pos="0.22 0.20 0.05" size="0.15 0.13 0.17" density="0" contype="0" conaffinity="0" rgba="0.82 0.12 0.09 1"/>
        <geom name="eye_right" type="ellipsoid" pos="0.22 -0.20 0.05" size="0.15 0.13 0.17" density="0" contype="0" conaffinity="0" rgba="0.82 0.12 0.09 1"/>
        <geom name="ant_left" type="capsule" fromto="0.36 0.08 0.00 0.53 0.15 -0.06" size="0.022" density="0" contype="0" conaffinity="0" rgba="0.22 0.14 0.09 1"/>
        <geom name="ant_right" type="capsule" fromto="0.36 -0.08 0.00 0.53 -0.15 -0.06" size="0.022" density="0" contype="0" conaffinity="0" rgba="0.22 0.14 0.09 1"/>
        <body name="proboscis_rostrum" pos="0.20 0 -0.17">
          <inertial pos="-0.07 0 -0.025" mass="{m_pr:.8e}" diaginertia="{i_pr[0]:.4e} {i_pr[1]:.4e} {i_pr[2]:.4e}"/>
          <joint name="proboscis_rostrum" type="hinge" axis="0 -1 0" limited="true" range="0.0 80.0"
                 springref="0.0" stiffness="2.5" damping="0.08" armature="1.5e-4"
                 solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
          <geom name="rostrum_geom" type="capsule" fromto="0 0 0 -0.14 0 -0.05" size="0.032"
                density="0" contype="0" conaffinity="0" rgba="0.44 0.27 0.13 1"/>
          <body name="proboscis_haustellum" pos="-0.14 0 -0.05">
            <inertial pos="0.065 0 -0.01" mass="{m_ph:.8e}" diaginertia="{i_ph[0]:.4e} {i_ph[1]:.4e} {i_ph[2]:.4e}"/>
            <joint name="proboscis_haustellum" type="hinge" axis="0 1 0" limited="true" range="0.0 95.0"
                   springref="0.0" stiffness="1.8" damping="0.06" armature="1.0e-4"
                   solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
            <geom name="haustellum_geom" type="capsule" fromto="0 0 0 0.13 0 -0.02" size="0.026"
                  density="0" contype="0" conaffinity="0" rgba="0.52 0.34 0.16 1"/>
            <geom name="labellum_geom" type="ellipsoid" pos="0.145 0 -0.025" size="0.042 0.048 0.030"
                  density="0" contype="1" conaffinity="2"
                  solref="0.0025 1.0" solimp="0.92 0.99 0.001" rgba="0.62 0.42 0.22 1"/>
            <site name="labellum_site" pos="0.145 0 -0.025" size="0.052" rgba="1 1 1 0"/>
          </body>
        </body>
      </body>

      <!-- 2. 2 x 3-DOF Articulated Wings (stroke, deviation, pitch) -->
      <body name="wing_L" pos="-0.06 0.26 0.22">
        <inertial pos="-1.05 0.12 0.02" mass="{m_wg:.8e}" diaginertia="{i_wg[0]:.4e} {i_wg[1]:.4e} {i_wg[2]:.4e}"/>
        <joint name="wing_L_stroke" type="hinge" axis="0 0 -1" limited="true" range="-10.0 160.0"
               springref="0.0" stiffness="2.0" damping="0.030" armature="6.0e-5"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <joint name="wing_L_dev" type="hinge" axis="0 1 0" limited="true" range="-45.0 55.0"
               springref="5.0" stiffness="3.0" damping="0.030" armature="5.0e-5"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <joint name="wing_L_pitch" type="hinge" axis="1 0 0" limited="true" range="-78.0 78.0"
               springref="0.0" stiffness="1.8" damping="0.020" armature="3.5e-5"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <geom name="wing_left" type="ellipsoid" pos="-1.05 0.12 0.02" size="1.15 0.34 0.015"
              density="0" contype="0" conaffinity="0" rgba="0.80 0.89 0.98 0.34"/>
      </body>
      <body name="wing_R" pos="-0.06 -0.26 0.22">
        <inertial pos="-1.05 -0.12 0.02" mass="{m_wg:.8e}" diaginertia="{i_wg[0]:.4e} {i_wg[1]:.4e} {i_wg[2]:.4e}"/>
        <joint name="wing_R_stroke" type="hinge" axis="0 0 1" limited="true" range="-10.0 160.0"
               springref="0.0" stiffness="2.0" damping="0.030" armature="6.0e-5"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <joint name="wing_R_dev" type="hinge" axis="0 1 0" limited="true" range="-45.0 55.0"
               springref="5.0" stiffness="3.0" damping="0.030" armature="5.0e-5"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <joint name="wing_R_pitch" type="hinge" axis="-1 0 0" limited="true" range="-78.0 78.0"
               springref="0.0" stiffness="1.8" damping="0.020" armature="3.5e-5"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <geom name="wing_right" type="ellipsoid" pos="-1.05 -0.12 0.02" size="1.15 0.34 0.015"
              density="0" contype="0" conaffinity="0" rgba="0.80 0.89 0.98 0.34"/>
      </body>

      <!-- 3. 2 x 1-DOF Vibrating Metathoracic Halteres (30 deg posterior cant) -->
      <body name="haltere_L" pos="-0.26 0.23 0.14" euler="0 0 30">
        <inertial pos="0 0.26 0" mass="{m_hl:.8e}" diaginertia="{i_hl[0]:.4e} {i_hl[1]:.4e} {i_hl[2]:.4e}"/>
        <joint name="haltere_L" type="hinge" axis="1 0 0" limited="true" range="-80.0 80.0"
               springref="0.0" stiffness="0.08" damping="0.0015" armature="1.5e-5"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <geom name="haltere_stalk_L" type="capsule" fromto="0 0 0 0 0.28 0" size="0.014"
              density="0" contype="0" conaffinity="0" rgba="0.88 0.78 0.42 1"/>
        <geom name="haltere_knob_L" type="sphere" pos="0 0.30 0" size="0.042"
              density="0" contype="0" conaffinity="0" rgba="0.95 0.86 0.48 1"/>
      </body>
      <body name="haltere_R" pos="-0.26 -0.23 0.14" euler="0 0 -30">
        <inertial pos="0 -0.26 0" mass="{m_hl:.8e}" diaginertia="{i_hl[0]:.4e} {i_hl[1]:.4e} {i_hl[2]:.4e}"/>
        <joint name="haltere_R" type="hinge" axis="-1 0 0" limited="true" range="-80.0 80.0"
               springref="0.0" stiffness="0.08" damping="0.0015" armature="1.5e-5"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <geom name="haltere_stalk_R" type="capsule" fromto="0 0 0 0 -0.28 0" size="0.014"
              density="0" contype="0" conaffinity="0" rgba="0.88 0.78 0.42 1"/>
        <geom name="haltere_knob_R" type="sphere" pos="0 -0.30 0" size="0.042"
              density="0" contype="0" conaffinity="0" rgba="0.95 0.86 0.48 1"/>
      </body>

      <!-- 4. 2-DOF Articulated Male Abdomen (pitch, yaw) -->
      <body name="abdomen" pos="-0.42 0 -0.02">
        <inertial pos="-0.44 0 -0.03" mass="{m_ab:.8e}" diaginertia="{i_ab[0]:.5e} {i_ab[1]:.5e} {i_ab[2]:.5e}"/>
        <joint name="abdomen_pitch" type="hinge" axis="0 1 0" limited="true" range="-65.0 30.0"
               springref="0.0" stiffness="80.0" damping="1.60" armature="1.5e-3"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <joint name="abdomen_yaw" type="hinge" axis="0 0 1" limited="true" range="-35.0 35.0"
               springref="0.0" stiffness="65.0" damping="1.40" armature="1.5e-3"
               solreflimit="0.002 1.0" solimplimit="0.97 0.998 0.001"/>
        <geom name="abdomen_geom" type="ellipsoid" pos="-0.44 0 -0.03" size="0.56 0.31 0.29" density="0" {body_col} rgba="0.72 0.50 0.20 1"/>
        <geom name="abd_tip_male" type="ellipsoid" pos="-0.86 0 -0.05" size="0.16 0.22 0.21" density="0" contype="0" conaffinity="0" rgba="0.12 0.08 0.05 1"/>
      </body>
"""

    organ_actuators_xml = """
    <motor name="act_neck_yaw" joint="neck_yaw" gear="1.0" ctrllimited="true" ctrlrange="-80.0 80.0"/>
    <motor name="act_neck_pitch" joint="neck_pitch" gear="1.0" ctrllimited="true" ctrlrange="-80.0 80.0"/>
    <motor name="act_neck_roll" joint="neck_roll" gear="1.0" ctrllimited="true" ctrlrange="-80.0 80.0"/>
    <motor name="act_wing_L_stroke" joint="wing_L_stroke" gear="1.0" ctrllimited="true" ctrlrange="-300.0 300.0"/>
    <motor name="act_wing_L_dev" joint="wing_L_dev" gear="1.0" ctrllimited="true" ctrlrange="-160.0 160.0"/>
    <motor name="act_wing_L_pitch" joint="wing_L_pitch" gear="1.0" ctrllimited="true" ctrlrange="-160.0 160.0"/>
    <motor name="act_wing_R_stroke" joint="wing_R_stroke" gear="1.0" ctrllimited="true" ctrlrange="-300.0 300.0"/>
    <motor name="act_wing_R_dev" joint="wing_R_dev" gear="1.0" ctrllimited="true" ctrlrange="-160.0 160.0"/>
    <motor name="act_wing_R_pitch" joint="wing_R_pitch" gear="1.0" ctrllimited="true" ctrlrange="-160.0 160.0"/>
    <motor name="act_haltere_L" joint="haltere_L" gear="1.0" ctrllimited="true" ctrlrange="-45.0 45.0"/>
    <motor name="act_haltere_R" joint="haltere_R" gear="1.0" ctrllimited="true" ctrlrange="-45.0 45.0"/>
    <motor name="act_proboscis_rostrum" joint="proboscis_rostrum" gear="1.0" ctrllimited="true" ctrlrange="-25.0 25.0"/>
    <motor name="act_proboscis_haustellum" joint="proboscis_haustellum" gear="1.0" ctrllimited="true" ctrlrange="-25.0 25.0"/>
    <motor name="act_abdomen_pitch" joint="abdomen_pitch" gear="1.0" ctrllimited="true" ctrlrange="-120.0 120.0"/>
    <motor name="act_abdomen_yaw" joint="abdomen_yaw" gear="1.0" ctrllimited="true" ctrlrange="-120.0 120.0"/>
"""

    xml = f"""
<mujoco model="flynet_male_082mg_57dof_{mode}">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="{float(p['timestep_s']):.5f}" gravity="0 0 -9810.0" integrator="implicitfast" iterations="30" tolerance="1e-9"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight diffuse="0.38 0.40 0.46" ambient="0.30 0.32 0.38" specular="0.35 0.35 0.38"/>
    <rgba haze="0.05 0.07 0.11 1"/>
  </visual>
  <asset>
    <texture name="stage_grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.09 0.11 0.15" rgb2="0.13 0.16 0.22"/>
    <material name="stage_mat" texture="stage_grid" texrepeat="40 40" texuniform="true" reflectance="0.10" specular="0.20"/>
    <texture name="ball_grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.86 0.88 0.90" rgb2="0.24 0.32 0.44"/>
    <material name="ball_mat" texture="ball_grid" texrepeat="6 6" reflectance="0.08" specular="0.18"/>
  </asset>
  <worldbody>
    <light name="key_light" pos="5.0 4.0 9.0" dir="-0.45 -0.35 -0.88" diffuse="0.92 0.90 0.86" specular="0.40 0.40 0.40" castshadow="true"/>
    <light name="rim_light" pos="-5.0 -4.0 6.0" dir="0.55 0.48 -0.70" diffuse="0.36 0.46 0.62" specular="0.22 0.28 0.36" castshadow="false"/>
    {cam_block}
    {arena_xml}
    <body name="food_droplet_body" mocap="true" pos="0.80 0.0 -50.0">
      <geom name="food_droplet" type="sphere" size="0.12"
            density="0" contype="2" conaffinity="1"
            solref="0.004 1.0" solimp="0.90 0.98 0.001" rgba="0.95 0.78 0.18 0.85"/>
    </body>
    <body name="thorax" pos="0 0 {thorax_z:.4f}">
      <inertial pos="0 0 0" mass="{m_th:.8e}" diaginertia="{i_th[0]:.5e} {i_th[1]:.5e} {i_th[2]:.5e}"/>
      {thorax_joints}
      <geom name="thorax_geom" type="ellipsoid" size="0.49 0.31 0.30" density="0" {body_col} rgba="0.68 0.45 0.18 1"/>
      <geom name="scutellum_geom" type="ellipsoid" pos="-0.41 0 0.14" size="0.17 0.19 0.13" density="0" contype="0" conaffinity="0" rgba="0.58 0.36 0.14 1"/>
      {organs_xml}
      {''.join(legs_xml)}
    </body>
  </worldbody>
  <actuator>
    {''.join(actuators_xml)}
    {organ_actuators_xml}
  </actuator>
  <sensor>
    {arena_sensors}
    <touch name="s_load_labellum" site="labellum_site"/>
    {''.join(sensors_xml)}
  </sensor>
</mujoco>
"""
    return xml, np.radians(rest_cxtr_deg)


@dataclass
class _CustomChannel:
    name: str
    query: int | str | Sequence[int | str]
    side: str | None
    tau_ms: float
    gain: float
    threshold: float | None
    indices: np.ndarray
    rate_hz: float = 0.0


# ---------------------------------------------------------------------------
# MuJoCoFlyBodyPort
# ---------------------------------------------------------------------------

class MuJoCoFlyBodyPort:
    """3D MuJoCo biomechanical embodiment adapter for FlyNet.

    Supports both ``"mujoco_treadmill"`` (tethered floating 3D foam ball) and
    ``"mujoco_terrain"`` (free-moving 6-legged fly with ``LTM`` adhesion).
    """

    def __init__(
        self,
        engine: Any | None = None,
        mode: Literal["mujoco_treadmill", "mujoco_terrain"] = "mujoco_treadmill",
        octopamine: float = 0.35,
        stochastic_receptors: bool = False,
        adhesion_max_uN: float = 12.0,
        seed: int = 42,
        cfg: dict[str, Any] | None = None,
        labellum_contact_mode: Literal["open_loop", "closed_loop"] = "open_loop",
        enable_cs_feedback: bool = True,
    ) -> None:
        self.mode: Literal["mujoco_treadmill", "mujoco_terrain"] = mode
        self.cfg = dict(DEFAULT_MUJOCO_CFG)
        if cfg:
            self.cfg.update(cfg)
        self._substeps = int(self.cfg["substeps_per_ms"])
        self._ball_radius_mm = float(self.cfg["ball_radius_mm"])
        self.octopamine = float(np.clip(octopamine, 0.0, 1.0))
        self.stochastic_receptors = bool(stochastic_receptors)
        self.adhesion_max_uN = float(max(0.0, adhesion_max_uN))
        self.labellum_contact_mode: Literal["open_loop", "closed_loop"] = labellum_contact_mode
        self.enable_cs_feedback: bool = bool(enable_cs_feedback)
        self._food_droplet_active = False
        self._food_droplet_pos_mm = np.array([0.80, 0.0, -50.0], dtype=np.float64)
        self._food_droplet_radius_mm = 0.12
        self._food_droplet_hardness = 0.20
        self._wing_hinge_c_scale = 1.0
        self._wing_hinge_k_scale = 1.0
        self._wing_hinge_phasic_adv = 0.0
        self.enable_clap_and_fling: bool = bool(float(self.cfg.get("enable_clap_and_fling", 1.0)) >= 0.5)
        self.enable_gaze_haltere: bool = bool(float(self.cfg.get("enable_gaze_haltere", 1.0)) >= 0.5)
        self.enable_gaze_ocelli: bool = bool(float(self.cfg.get("enable_gaze_ocelli", 1.0)) >= 0.5)
        self.enable_gaze_optomotor: bool = bool(float(self.cfg.get("enable_gaze_optomotor", 1.0)) >= 0.5)
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)

        xml, rest_cxtr_rad = build_male_fly_mjcf_xml(mode=mode, cfg=self.cfg)
        self.mjcf_xml = xml
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        # 42 leg joint addresses & compiled MJCF limits (6 legs x 7 joints)
        self._all_42_jids = np.array(
            [
                self._id(mujoco.mjtObj.mjOBJ_JOINT, f"{pref}{leg}")
                for leg in LEG_NAMES_6
                for pref in JOINT_PREFIXES_7
            ],
            dtype=np.int64,
        )
        self._all_42_q = self.model.jnt_qposadr[self._all_42_jids].astype(np.int64, copy=True)
        self._all_42_v = self.model.jnt_dofadr[self._all_42_jids].astype(np.int64, copy=True)
        self._all_42_qmin = self.model.jnt_range[self._all_42_jids, 0].astype(np.float64, copy=True)
        self._all_42_qmax = self.model.jnt_range[self._all_42_jids, 1].astype(np.float64, copy=True)
        self._thc_yaw_q = self._joint_qpos_arr("thc_yaw_")
        self._thc_yaw_v = self._joint_dof_arr("thc_yaw_")
        self._thc_pitch_q = self._joint_qpos_arr("thc_pitch_")
        self._thc_pitch_v = self._joint_dof_arr("thc_pitch_")
        self._thc_roll_q = self._joint_qpos_arr("thc_roll_")
        self._thc_roll_v = self._joint_dof_arr("thc_roll_")
        self._cxtr_q = self._joint_qpos_arr("coxa_pitch_")
        self._cxtr_v = self._joint_dof_arr("coxa_pitch_")
        self._cxtr_roll_q = self._joint_qpos_arr("cxtr_roll_")
        self._cxtr_roll_v = self._joint_dof_arr("cxtr_roll_")
        self._ft_q = self._joint_qpos_arr("femur_tibia_")
        self._ft_v = self._joint_dof_arr("femur_tibia_")
        self._ta_q = self._joint_qpos_arr("tibia_tarsus_")
        self._ta_v = self._joint_dof_arr("tibia_tarsus_")

        # 42 actuator indices (7 per leg)
        self._act_thc_yaw = self._act_arr("act_thc_yaw_")
        self._act_thc_pitch = self._act_arr("act_thc_pitch_")
        self._act_thc_roll = self._act_arr("act_thc_roll_")
        self._act_cxtr = self._act_arr("act_cxtr_")
        self._act_cxtr_roll = self._act_arr("act_cxtr_roll_")
        self._act_ft = self._act_arr("act_ft_")
        self._act_ta = self._act_arr("act_ta_")

        # 15 non-leg articulated organ joint addresses & actuators (57 articulated DOFs total)
        self._organ_15_q = np.array(
            [self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, name)] for name in ORGAN_JOINT_NAMES_15],
            dtype=np.int64,
        )
        self._organ_15_v = np.array(
            [self.model.jnt_dofadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, name)] for name in ORGAN_JOINT_NAMES_15],
            dtype=np.int64,
        )
        self._all_57_q = np.concatenate([self._all_42_q, self._organ_15_q])

        self._neck_q = self._organ_15_q[0:3]
        self._neck_v = self._organ_15_v[0:3]
        self._wing_q = self._organ_15_q[3:9]        # [L_stroke, L_dev, L_pitch, R_stroke, R_dev, R_pitch]
        self._wing_v = self._organ_15_v[3:9]
        self._haltere_q = self._organ_15_q[9:11]    # [haltere_L, haltere_R]
        self._haltere_v = self._organ_15_v[9:11]
        self._prob_q = self._organ_15_q[11:13]      # [proboscis_rostrum, proboscis_haustellum]
        self._prob_v = self._organ_15_v[11:13]
        self._abd_q = self._organ_15_q[13:15]       # [abdomen_pitch, abdomen_yaw]
        self._abd_v = self._organ_15_v[13:15]

        self._organ_act_ids = np.array(
            [self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{name}") for name in ORGAN_JOINT_NAMES_15],
            dtype=np.int64,
        )
        self._act_neck = self._organ_act_ids[0:3]
        self._act_wing = self._organ_act_ids[3:9]
        self._act_haltere = self._organ_act_ids[9:11]
        self._act_prob = self._organ_act_ids[11:13]
        self._act_abd = self._organ_act_ids[13:15]

        # Tarsus & organ body/geom IDs
        self._tarsus_body_ids = np.array(
            [self._id(mujoco.mjtObj.mjOBJ_BODY, f"tarsus_{leg}") for leg in LEG_NAMES_6],
            dtype=np.int64,
        )
        self._tarsus_geom_ids = np.array(
            [self._id(mujoco.mjtObj.mjOBJ_GEOM, f"tarsus_tip_{leg}") for leg in LEG_NAMES_6],
            dtype=np.int64,
        )
        self._tarsus_geom_to_leg: dict[int, int] = {int(self._tarsus_geom_ids[i]): i for i in range(6)}
        self._labellum_geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, "labellum_geom")
        self._food_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, "food_droplet_body")
        self._food_mocap_id = int(self.model.body_mocapid[self._food_body_id])
        self._food_geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, "food_droplet")
        self._thorax_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self._organ_body_ids: dict[str, int] = {
            name: self._id(mujoco.mjtObj.mjOBJ_BODY, name) for name in _ORGAN_BODY_NAMES
        }

        # Sensor addresses
        self._labellum_load_adr = int(self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, "s_load_labellum")])
        self._load_adr = np.array(
            [self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, f"s_load_{leg}")] for leg in LEG_NAMES_6],
            dtype=np.int64,
        )
        self._tip_vel_adr = np.array(
            [self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, f"s_tip_vel_{leg}")] for leg in LEG_NAMES_6],
            dtype=np.int64,
        )
        self._thorax_angvel_adr = int(self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_angvel")])
        if mode == "mujoco_treadmill":
            self._ball_quat_adr = int(self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, "s_ball_quat")])
            self._ball_angvel_adr = int(self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, "s_ball_angvel")])
        else:
            self._thorax_pos_adr = int(self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_pos")])
            self._thorax_quat_adr = int(self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_quat")])
            self._thorax_linvel_adr = int(self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_linvel")])

        # Left (+1) vs Right (-1) leg side signs and anatomical yaw retraction signs:
        # Fly faces +X (0 deg), left is +Y (+90 deg), rear is -X (+/-180 deg).
        # Therefore posterior retraction sweeps +45 -> +135 (+Z, +1) on Left legs,
        # and -45 -> -135 (-Z, -1) on Right legs!
        self._side_sign = np.array([row[2] for row in LEG_LAYOUT], dtype=np.float64)
        self._retract_yaw_sign = self._side_sign.copy()

        # NMJ precomputed 1 ms discrete-time constants
        self._u0 = _NMJ_PARAMS["u0"].copy()
        self._stp_fac_dec = np.exp(-1.0 / _NMJ_PARAMS["tau_fac_ms"])
        self._stp_rec_dec = np.exp(-1.0 / _NMJ_PARAMS["tau_rec_ms"])
        self._iia_dec = math.exp(-1.0 / _NMJ_PARAMS["tau_iia_ms"])
        self._iib_dec = math.exp(-1.0 / _NMJ_PARAMS["tau_iib_ms"])
        self._des_dec = math.exp(-1.0 / _NMJ_PARAMS["tau_des_ms"])
        self._frac_iia = _NMJ_PARAMS["frac_iia"].copy()
        self._frac_iib = _NMJ_PARAMS["frac_iib"].copy()
        self._ca_dec = np.exp(-1.0 / _NMJ_PARAMS["tau_ca_ms"])
        self._ca_gain = _NMJ_PARAMS["ca_gain"].copy()
        self._k50_cubed = _NMJ_PARAMS["k50"] ** 3
        self._tau_rise = _NMJ_PARAMS["tau_rise_ms"].copy()
        self._tau_fall = _NMJ_PARAMS["tau_fall_ms"].copy()
        self._tier_w = _NMJ_PARAMS["tier_weights"].copy()
        self._vmax = _NMJ_PARAMS["vmax_rad_s"].copy()
        self._vmax_l0_s = _HILL_VMAX_L0_S.copy()

        # Vibration complex phasors (100-400 Hz)
        self._vib_step_z = np.exp(-1.0 / _VIB_MODES_TAU_MS + 1j * 2.0 * math.pi * _VIB_MODES_HZ * 0.001)

        # Ache-Matheson segment-specific passive cuticular spring parameters (T1 < T2 < T3)
        self._cxtr_k = _PASSIVE_CUTICLE["cxtr_k"] * _LEG_STIFFNESS_SCALE
        self._ft_k = _PASSIVE_CUTICLE["ft_k"] * _LEG_STIFFNESS_SCALE
        self._ta_k = _PASSIVE_CUTICLE["ta_k"] * _LEG_STIFFNESS_SCALE
        self._rest0_cxtr = rest_cxtr_rad.copy()
        self._rest0_ft = np.zeros(6, dtype=np.float64)
        self._rest0_ta = np.zeros(6, dtype=np.float64)
        self._hist_alpha = 1.0 - math.exp(-1.0 / (_PASSIVE_CUTICLE["tau_hist_ms"] * self._substeps))
        self._surface_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        # Engine bindings, vectorized index maps, auxiliary readouts, and custom channels
        self._engine: Any | None = None
        self._mn_flat_idx = np.empty(0, dtype=np.int64)
        self._mn_flat_dst = np.empty(0, dtype=np.int64)
        self._ltm_flat_idx = np.empty(0, dtype=np.int64)
        self._ltm_flat_dst = np.empty(0, dtype=np.int64)
        self._ttm_flat_idx = np.empty(0, dtype=np.int64)
        self._ttm_flat_dst = np.empty(0, dtype=np.int64)
        self._oa_eff_idx = np.empty(0, dtype=np.int64)
        self._oa_eff_rate_hz = 0.0
        self._in09_19_idx = np.empty(0, dtype=np.int64)
        self._in09_19_rate_hz = 0.0
        self._in09a_idx_per_leg: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(6)]
        self._in19a_idx_per_leg: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(6)]
        self._feco_hook_idx_per_leg: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(6)]
        self._leg_cs_idx_per_leg: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(6)]
        self._premotor_indices: dict[str, np.ndarray] = {k: np.empty(0, dtype=np.int64) for k in PREMOTOR_IN_NAMES_7}
        self._premotor_rates_hz: dict[str, float] = {k: 0.0 for k in PREMOTOR_IN_NAMES_7}
        self._in09a_rate_hz_6 = np.zeros(6, dtype=np.float64)
        self._in19a_rate_hz_6 = np.zeros(6, dtype=np.float64)
        self._mn_count_per_leg = np.ones(6, dtype=np.float64)
        self._leg_mn_rate_hz = np.zeros(6, dtype=np.float64)
        self._last_had_spike_stream = False
        self._readout_union_idx = np.empty(0, dtype=np.int64)
        self._readout_idx_gpu: Any | None = None
        self._compact_spikes_buf = np.empty(0, dtype=np.float64)
        self._sn_flat_idx = np.empty(0, dtype=np.int64)
        self._sn_flat_ch = np.empty(0, dtype=np.int64)
        self._sn_has_dups = False
        self._sn_uniq_idx = np.empty(0, dtype=np.int64)
        self._sn_uniq_inv = np.empty(0, dtype=np.int64)

        # Non-leg 42-pool neural motor/gaze/aMN bindings & 6-ch organ sensory bindings (PO / wCS / hCS)
        self._org_flat_idx = np.empty(0, dtype=np.int64)
        self._org_flat_dst = np.empty(0, dtype=np.int64)
        self._org_pool_sizes = np.ones(_N_ORG_POOLS, dtype=np.float64)
        self._neck_pool_indices: dict[str, np.ndarray] = {}
        self._gaze_dn_indices: dict[str, np.ndarray] = {}
        self._amn_indices: dict[str, np.ndarray] = {}
        self._amn_extra_R_idx = np.empty(0, dtype=np.int64)
        self._org_sn_flat_idx = np.empty(0, dtype=np.int64)
        self._org_sn_flat_ch = np.empty(0, dtype=np.int64)
        self._org_sn_has_dups = False
        self._org_sn_uniq_idx = np.empty(0, dtype=np.int64)
        self._org_sn_uniq_inv = np.empty(0, dtype=np.int64)

        self._aux_indices: dict[str, np.ndarray] = {}
        self._aux_rates_hz: dict[str, float] = {}
        self._custom_channels: dict[str, _CustomChannel] = {}

        # Optional renderer cache
        self._renderer: Any | None = None
        self._renderer_size: tuple[int, int] = (0, 0)
        self.last_render_error: str | None = None

        self._mn_buf = np.zeros((6, 12, 3), dtype=np.float64)
        self._ltm_buf = np.zeros((6, 3), dtype=np.float64)
        self._ttm_buf = np.zeros(6, dtype=np.float64)
        self._last_output = MotorOutput()

        if engine is not None:
            self.bind_engine(engine)
        self.reset()

    def _id(self, kind: int, name: str) -> int:
        idx = mujoco.mj_name2id(self.model, kind, name)
        if idx < 0:
            raise ValueError(f"Missing MuJoCo object {name!r}")
        return idx

    def _joint_qpos_arr(self, prefix: str) -> np.ndarray:
        return np.array(
            [self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{leg}")] for leg in LEG_NAMES_6],
            dtype=np.int64,
        )

    def _joint_dof_arr(self, prefix: str) -> np.ndarray:
        return np.array(
            [self.model.jnt_dofadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{leg}")] for leg in LEG_NAMES_6],
            dtype=np.int64,
        )

    def _act_arr(self, prefix: str) -> np.ndarray:
        return np.array(
            [self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{leg}") for leg in LEG_NAMES_6],
            dtype=np.int64,
        )

    # -----------------------------------------------------------------------
    # Engine Binding & Custom Channels
    # -----------------------------------------------------------------------

    def _rebuild_readout_union(self) -> None:
        parts: list[np.ndarray] = []
        for arr in (
            self._mn_flat_idx,
            self._ltm_flat_idx,
            self._ttm_flat_idx,
            self._oa_eff_idx,
            self._in09_19_idx,
            self._org_flat_idx,
            self._amn_extra_R_idx,
        ):
            if arr.size > 0:
                parts.append(arr)
        parts.extend(arr for arr in self._premotor_indices.values() if arr.size > 0)
        parts.extend(arr for arr in self._in09a_idx_per_leg if arr.size > 0)
        parts.extend(arr for arr in self._in19a_idx_per_leg if arr.size > 0)
        parts.extend(arr for arr in self._aux_indices.values() if arr.size > 0)
        parts.extend(ch.indices for ch in self._custom_channels.values() if ch.indices.size > 0)
        if parts:
            union_idx = np.unique(np.concatenate(parts)).astype(np.int64, copy=False)
            self._readout_union_idx = union_idx
            self._compact_spikes_buf = np.zeros(int(union_idx[-1]) + 1, dtype=np.float64)
        else:
            self._readout_union_idx = np.empty(0, dtype=np.int64)
            self._compact_spikes_buf = np.empty(0, dtype=np.float64)
        dev = getattr(self._engine, "device", None) if self._engine is not None else None
        self._readout_idx_gpu = _build_readout_tensor(self._readout_union_idx, device=dev)

    def _spikes_to_numpy_1d(self, spikes: Any) -> np.ndarray:
        if spikes is None:
            return np.empty(0, dtype=np.float64)
        if hasattr(spikes, "detach"):
            if getattr(spikes, "device", None) is not None and spikes.device.type != "cpu":
                n = int(spikes.numel())
                if n == 0 or self._readout_union_idx.size == 0:
                    return np.empty(0, dtype=np.float64)
                idx_t = self._readout_idx_gpu
                if idx_t is None or idx_t.device != spikes.device:
                    idx_t = _build_readout_tensor(self._readout_union_idx, device=spikes.device)
                    self._readout_idx_gpu = idx_t
                if idx_t is None:
                    return _as_numpy_1d(spikes).astype(np.float64, copy=False)
                valid_u = self._readout_union_idx
                if int(valid_u[-1]) >= n:
                    mask = valid_u < n
                    valid_u = valid_u[mask]
                    if valid_u.size == 0:
                        return np.empty(0, dtype=np.float64)
                    idx_sel = _build_readout_tensor(valid_u, device=spikes.device)
                else:
                    idx_sel = idx_t
                vals = spikes.reshape(-1).index_select(0, idx_sel).detach().cpu().numpy()
                self._compact_spikes_buf[valid_u] = vals
                return self._compact_spikes_buf[: min(n, self._compact_spikes_buf.size)]
            return spikes.detach().numpy().ravel().astype(np.float64, copy=False)
        return np.asarray(spikes, dtype=np.float64).ravel()

    def set_food_droplet(
        self,
        pos_xyz_mm: Sequence[float] | np.ndarray = (0.80, 0.0, 0.56),
        radius_mm: float = 0.12,
        hardness: float = 0.15,
        contact_mode: Literal["open_loop", "closed_loop"] = "closed_loop",
    ) -> None:
        """Place a physical 3D food droplet for closed-loop labellar contact & hardness gating."""
        pos = np.asarray(pos_xyz_mm, dtype=np.float64).reshape(3)
        rad = float(max(0.02, radius_mm))
        hard = float(np.clip(hardness, 0.0, 1.0))
        self._food_droplet_active = True
        self._food_droplet_pos_mm = pos.copy()
        self._food_droplet_radius_mm = rad
        self._food_droplet_hardness = hard
        self.labellum_contact_mode = contact_mode
        self.data.mocap_pos[self._food_mocap_id] = pos
        self.model.geom_size[self._food_geom_id, 0] = rad
        self.model.geom_rbound[self._food_geom_id] = rad
        # Compliant time constant scales smoothly from soft liquid/agar (0.006 s) to hard crystal (0.0015 s)
        self.model.geom_solref[self._food_geom_id, 0] = 0.0060 - 0.0045 * hard
        mujoco.mj_forward(self.model, self.data)

    def clear_food_droplet(self) -> None:
        """Disable and park the 3D food droplet out of arena bounds, returning to open-loop contact mode."""
        self._food_droplet_active = False
        self._food_droplet_pos_mm = np.array([0.80, 0.0, -50.0], dtype=np.float64)
        self.labellum_contact_mode = "open_loop"
        self.data.mocap_pos[self._food_mocap_id] = self._food_droplet_pos_mm
        mujoco.mj_forward(self.model, self.data)

    def set_wing_hinge_override(
        self,
        c_scale: float = 1.0,
        k_scale: float = 1.0,
        phasic_advance: float = 0.0,
    ) -> None:
        """Configure optional passive wing-hinge resilin damping/stiffness scale and phasic pitch advance."""
        self._wing_hinge_c_scale = float(max(0.05, c_scale))
        self._wing_hinge_k_scale = float(max(0.05, k_scale))
        self._wing_hinge_phasic_adv = float(np.clip(phasic_advance, -1.0, 1.0))

    def set_gaze_pathways(
        self,
        *,
        haltere: bool | None = None,
        ocelli: bool | None = None,
        optomotor: bool | None = None,
    ) -> None:
        """Enable or ablate individual 3-axis head-neck gaze stabilization reflex pathways."""
        if haltere is not None:
            self.enable_gaze_haltere = bool(haltere)
        if ocelli is not None:
            self.enable_gaze_ocelli = bool(ocelli)
        if optomotor is not None:
            self.enable_gaze_optomotor = bool(optomotor)

    def bind_engine(self, engine: Any) -> None:
        """Bind a duck-typed FlyNet engine for MN readouts and SN proprioception."""
        self._engine = engine

        mn_idx_parts: list[np.ndarray] = []
        mn_dst_parts: list[np.ndarray] = []
        ltm_idx_parts: list[np.ndarray] = []
        ltm_dst_parts: list[np.ndarray] = []
        ttm_idx_parts: list[np.ndarray] = []
        ttm_dst_parts: list[np.ndarray] = []
        leg_mn_sets: list[list[np.ndarray]] = [[] for _ in range(6)]
        _pool_to_m = {
            0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4,
            7: 6, 8: 7, 9: 8, 10: 9, 11: 10, 12: 11,
        }
        mn_pools = engine.get_leg_mn_pools() if hasattr(engine, "get_leg_mn_pools") else {}
        for leg_i, leg in enumerate(LEG_NAMES_6):
            leg_dict = mn_pools.get(leg, {}) if isinstance(mn_pools, dict) else {}
            for p_i, pool in enumerate(MN_POOL_NAMES):
                pool_dict = leg_dict.get(pool, {}) if isinstance(leg_dict, dict) else {}
                for t_i, tier in enumerate(TIER_NAMES):
                    raw = pool_dict.get(tier, ()) if isinstance(pool_dict, dict) else ()
                    idx = _as_numpy_1d(raw).astype(np.int64, copy=False)
                    if idx.size == 0:
                        continue
                    if p_i == 13:  # TTM_jump (mesothoracic escape jump muscle)
                        ttm_idx_parts.append(idx)
                        ttm_dst_parts.append(np.full(idx.size, leg_i, dtype=np.int64))
                    else:
                        dst_m = _pool_to_m[p_i]
                        mn_idx_parts.append(idx)
                        mn_dst_parts.append(np.full(idx.size, leg_i * 36 + dst_m * 3 + t_i, dtype=np.int64))
                        leg_mn_sets[leg_i].append(idx)
                        if p_i == 6:  # LTM
                            ltm_idx_parts.append(idx)
                            ltm_dst_parts.append(np.full(idx.size, leg_i * 3 + t_i, dtype=np.int64))
        self._mn_flat_idx = np.concatenate(mn_idx_parts) if mn_idx_parts else np.empty(0, dtype=np.int64)
        self._mn_flat_dst = np.concatenate(mn_dst_parts) if mn_dst_parts else np.empty(0, dtype=np.int64)
        self._ltm_flat_idx = np.concatenate(ltm_idx_parts) if ltm_idx_parts else np.empty(0, dtype=np.int64)
        self._ltm_flat_dst = np.concatenate(ltm_dst_parts) if ltm_dst_parts else np.empty(0, dtype=np.int64)
        self._ttm_flat_idx = np.concatenate(ttm_idx_parts) if ttm_idx_parts else np.empty(0, dtype=np.int64)
        self._ttm_flat_dst = np.concatenate(ttm_dst_parts) if ttm_dst_parts else np.empty(0, dtype=np.int64)
        for leg_i in range(6):
            self._mn_count_per_leg[leg_i] = float(
                np.unique(np.concatenate(leg_mn_sets[leg_i])).size if leg_mn_sets[leg_i] else 1
            )
        self._oa_eff_idx = _resolve_query_indices(engine, ("vnc_efferent", "EN00B", "OA-VUM"))
        # Segregate IN09A (20.1x Hook-selective 100% GABA canceller) from IN19A (34.8x Claw-selective brake)
        # and bind full VNC premotor interneuron complement (IN06B/07B/08A/09A/19A/19B/21A)
        in09a_all = _resolve_query_indices(engine, ("IN09A",))
        in19a_all = _resolve_query_indices(engine, ("IN19A",))
        if in09a_all.size > 0 and in19a_all.size > 0:
            in09a_all = np.setdiff1d(in09a_all, in19a_all, assume_unique=True)
        self._premotor_indices = {
            "IN06B": _resolve_query_indices(engine, ("IN06B",)),
            "IN07B": _resolve_query_indices(engine, ("IN07B",)),
            "IN08A": _resolve_query_indices(engine, ("IN08A",)),
            "IN09A": in09a_all,
            "IN19A": in19a_all,
            "IN19B": _resolve_query_indices(engine, ("IN19B",)),
            "IN21A": _resolve_query_indices(engine, ("IN21A",)),
        }
        self._premotor_rates_hz = {k: 0.0 for k in PREMOTOR_IN_NAMES_7}
        self._in09a_idx_per_leg = _partition_vnc_indices_per_leg(engine, in09a_all, "IN09A")
        self._in19a_idx_per_leg = _partition_vnc_indices_per_leg(engine, in19a_all, "IN19A")
        self._in09_19_idx = np.unique(np.concatenate([in09a_all, in19a_all])) if (in09a_all.size + in19a_all.size) > 0 else np.empty(0, dtype=np.int64)

        sn_idx_parts: list[np.ndarray] = []
        sn_ch_parts: list[np.ndarray] = []
        self._feco_hook_idx_per_leg = [np.empty(0, dtype=np.int64) for _ in range(6)]
        self._leg_cs_idx_per_leg = [np.empty(0, dtype=np.int64) for _ in range(6)]
        sn_map = engine.get_leg_sn_channels() if hasattr(engine, "get_leg_sn_channels") else {}
        for leg_i, leg in enumerate(LEG_NAMES_6):
            leg_sn = sn_map.get(leg, {}) if isinstance(sn_map, dict) else {}
            hook_parts: list[np.ndarray] = []
            for ch_i, ch in enumerate(SENSORY_CHANNELS_10):
                raw = leg_sn.get(ch, ()) if isinstance(leg_sn, dict) else ()
                idx = _as_numpy_1d(raw).astype(np.int64, copy=False)
                if ch_i == 7:  # Pure leg campaniform sensilla (exclude wing/neck SApp & non-leg SNpp20/24/34)
                    idx = _filter_pure_leg_cs_indices(engine, idx)
                    self._leg_cs_idx_per_leg[leg_i] = idx
                if idx.size == 0:
                    continue
                sn_idx_parts.append(idx)
                sn_ch_parts.append(np.full(idx.size, leg_i * 10 + ch_i, dtype=np.int64))
                if ch_i in (2, 3):  # hook_flex / hook_ext (strictly sparing Claw ch 0, 1!)
                    hook_parts.append(idx)
            if hook_parts:
                self._feco_hook_idx_per_leg[leg_i] = np.unique(np.concatenate(hook_parts))
        if sn_idx_parts:
            self._sn_flat_idx = np.concatenate(sn_idx_parts)
            self._sn_flat_ch = np.concatenate(sn_ch_parts)
            uniq, inv = np.unique(self._sn_flat_idx, return_inverse=True)
            self._sn_has_dups = uniq.size != self._sn_flat_idx.size
            self._sn_uniq_idx = uniq
            self._sn_uniq_inv = inv
        else:
            self._sn_flat_idx = np.empty(0, dtype=np.int64)
            self._sn_flat_ch = np.empty(0, dtype=np.int64)
            self._sn_has_dups = False
            self._sn_uniq_idx = np.empty(0, dtype=np.int64)
            self._sn_uniq_inv = np.empty(0, dtype=np.int64)

        # Auxiliary & signed wing/sclerite motor pools (Melis & Dickinson Nature 2024; Whitehead Science 2022)
        wing_pwr_L = _resolve_query_indices(engine, ("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="L")
        wing_pwr_R = _resolve_query_indices(engine, ("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="R")
        # Signed steering MN functional groups:
        #   - Amplitude boosters (+amp, +forward stroke offset): b1, b2, iii1
        #   - Inside-turn amplitude reducers/brakes (-amp!): i1, i2, b3
        #   - Pitch / angle-of-attack & CoP rotators: hg1, hg2, hg3, hg4, iii3
        #   - Thoracic box stiffness / resonant frequency boosters: ps1, ps2, tp1, tp2, tpn
        steer_pos_L = _resolve_query_indices(engine, ("b1 MN", "b2 MN", "iii1 MN", "MNwm35"), side="L")
        steer_pos_R = _resolve_query_indices(engine, ("b1 MN", "b2 MN", "iii1 MN", "MNwm35"), side="R")
        steer_neg_L = _resolve_query_indices(engine, ("i1 MN", "i2 MN", "b3 MN", "MNwm36"), side="L")
        steer_neg_R = _resolve_query_indices(engine, ("i1 MN", "i2 MN", "b3 MN", "MNwm36"), side="R")
        steer_pit_L = _resolve_query_indices(engine, ("hg1 MN", "hg2 MN", "hg3 MN", "hg4 MN", "iii3 MN"), side="L")
        steer_pit_R = _resolve_query_indices(engine, ("hg1 MN", "hg2 MN", "hg3 MN", "hg4 MN", "iii3 MN"), side="R")
        steer_frq_L = _resolve_query_indices(engine, ("ps1 MN", "ps2 MN", "tp1 MN", "tp2 MN", "tpn MN"), side="L")
        steer_frq_R = _resolve_query_indices(engine, ("ps1 MN", "ps2 MN", "tp1 MN", "tp2 MN", "tpn MN"), side="R")
        wing_str_L = np.unique(np.concatenate([steer_pos_L, steer_neg_L, steer_pit_L, steer_frq_L]))
        wing_str_R = np.unique(np.concatenate([steer_pos_R, steer_neg_R, steer_pit_R, steer_frq_R]))

        wing_dn_L = _resolve_query_indices(engine, ("DN_wing_L", "DNg02"), side="L")
        wing_dn_R = _resolve_query_indices(engine, ("DN_wing_R", "DNg02"), side="R")
        song_pulse_L = _resolve_query_indices(engine, ("pIP10", "vPR6"), side="L")
        song_pulse_R = _resolve_query_indices(engine, ("pIP10", "vPR6"), side="R")
        song_sine_L = _resolve_query_indices(engine, ("dPR1", "TN1"), side="L")
        song_sine_R = _resolve_query_indices(engine, ("dPR1", "TN1"), side="R")
        wing_song_L = np.unique(np.concatenate([song_pulse_L, song_sine_L]))
        wing_song_R = np.unique(np.concatenate([song_pulse_R, song_sine_R]))

        def _u(*arrs: np.ndarray) -> np.ndarray:
            non = [a for a in arrs if a.size > 0]
            if not non:
                return np.empty(0, dtype=np.int64)
            return non[0] if len(non) == 1 else np.unique(np.concatenate(non))

        # Complete 44 MaleCNS Neck_MN complement (including GNG276/283/641/648/650/653 CvN neck MNs)
        neck_queries = (
            "Neck_MN_all", "Neck_MN", "neck_motor", "NMN",
            "ADNM1 MN", "ADNM2 MN", "FNM2",
            "MNnm03", "MNnm07,MNnm12", "MNnm08", "MNnm09", "MNnm10", "MNnm11", "MNnm13", "MNnm14",
            "CvN4", "CvN5", "CvN6", "CvN7",
            "GNG276", "GNG283", "GNG641", "GNG648", "GNG650", "GNG653",
        )
        neck_L = _resolve_query_indices(engine, neck_queries, side="L")
        neck_R = _resolve_query_indices(engine, neck_queries, side="R")
        if neck_L.size == 0 and neck_R.size == 0:
            neck_all_fb = _resolve_query_indices(engine, ("neck_motor", "NMN", "DNg01"))
            if neck_all_fb.size > 0:
                mid = max(1, neck_all_fb.size // 2)
                neck_L = neck_all_fb[:mid]
                neck_R = neck_all_fb[mid:] if neck_all_fb.size > 1 else neck_all_fb
        neck_all = _u(neck_L, neck_R)

        # EM-segregated 3-axis bilateral neck motor pools (signed yaw, pitch, roll)
        neck_yaw_ipsi_q = ("GNG283", "GNG276", "GNG650", "GNG653", "MNnm11", "MNnm14", "FNM2", "MNnm07,MNnm12")
        neck_yaw_contra_q = ("ADNM1 MN", "ADNM2 MN")
        neck_yaw_L = _u(
            _resolve_query_indices(engine, neck_yaw_ipsi_q, side="L"),
            _resolve_query_indices(engine, neck_yaw_contra_q, side="R"),
        )
        neck_yaw_R = _u(
            _resolve_query_indices(engine, neck_yaw_ipsi_q, side="R"),
            _resolve_query_indices(engine, neck_yaw_contra_q, side="L"),
        )
        if neck_yaw_L.size == 0:
            neck_yaw_L = neck_L
        if neck_yaw_R.size == 0:
            neck_yaw_R = neck_R

        neck_roll_ipsi_q = ("CvN6", "CvN7", "MNnm08", "MNnm09", "MNnm10", "MNnm13", "GNG648", "MNnm03")
        neck_roll_contra_q = ("CvN5", "GNG641")
        neck_roll_L = _u(
            _resolve_query_indices(engine, neck_roll_ipsi_q, side="L"),
            _resolve_query_indices(engine, neck_roll_contra_q, side="R"),
        )
        neck_roll_R = _u(
            _resolve_query_indices(engine, neck_roll_ipsi_q, side="R"),
            _resolve_query_indices(engine, neck_roll_contra_q, side="L"),
        )
        if neck_roll_L.size == 0:
            neck_roll_L = neck_L
        if neck_roll_R.size == 0:
            neck_roll_R = neck_R

        neck_pit_up = _resolve_query_indices(engine, ("CvN6", "CvN7", "MNnm09", "MNnm10", "ADNM1 MN", "ADNM2 MN"))
        neck_pit_dn = _resolve_query_indices(engine, ("CvN5", "GNG641", "FNM2", "MNnm08", "MNnm11"))
        if neck_pit_up.size == 0:
            neck_pit_up = neck_L
        if neck_pit_dn.size == 0:
            neck_pit_dn = neck_R

        # Gaze descending & visual/ocellar premotor populations (DNp15/DNHS1, DNb03, DNp20/22/28, HS/VS/H2/VCH/DCH/OCG)
        gaze_yaw_q = ("DNp15", "DNb03", "HSN", "HSE", "HSS", "H2", "VCH", "DCH")
        gaze_roll_q = ("DNp20", "DNp22", "DNp28", "VS", "OCG")
        gaze_yaw_dn_L = _resolve_query_indices(engine, gaze_yaw_q, side="L")
        gaze_yaw_dn_R = _resolve_query_indices(engine, gaze_yaw_q, side="R")
        gaze_roll_dn_L = _resolve_query_indices(engine, gaze_roll_q, side="L")
        gaze_roll_dn_R = _resolve_query_indices(engine, gaze_roll_q, side="R")

        self._neck_pool_indices = {
            "all": neck_all,
            "L": neck_L,
            "R": neck_R,
            "yaw_L": neck_yaw_L,
            "yaw_R": neck_yaw_R,
            "roll_L": neck_roll_L,
            "roll_R": neck_roll_R,
            "pitch_up": neck_pit_up,
            "pitch_dn": neck_pit_dn,
        }
        self._gaze_dn_indices = {
            "DNp15": _resolve_query_indices(engine, ("DNp15",)),
            "DNb03": _resolve_query_indices(engine, ("DNb03",)),
            "DNp20": _resolve_query_indices(engine, ("DNp20",)),
            "DNp22": _resolve_query_indices(engine, ("DNp22",)),
            "DNp28": _resolve_query_indices(engine, ("DNp28",)),
            "HS": _resolve_query_indices(engine, ("HSN", "HSE", "HSS")),
            "VS": _resolve_query_indices(engine, ("VS",)),
            "H2": _resolve_query_indices(engine, ("H2",)),
            "VCH_DCH": _resolve_query_indices(engine, ("VCH", "DCH")),
            "OCG": _resolve_query_indices(engine, ("OCG",)),
            "yaw_L": gaze_yaw_dn_L,
            "yaw_R": gaze_yaw_dn_R,
            "roll_L": gaze_roll_dn_L,
            "roll_R": gaze_roll_dn_R,
        }

        # Complete 13 MaleCNS antennal motor neurons (aMN, strictly excluding retinal muscle PS349)
        ps349_idx = _resolve_query_indices(engine, ("PS349",))
        amn_abd_q = ("GNG649", "GNG652", "PS348")
        amn_add_q = ("GNG651", "GNG133", "GNG668")
        amn_abd_L = _resolve_query_indices(engine, amn_abd_q, side="L")
        amn_abd_R = _resolve_query_indices(engine, amn_abd_q, side="R")
        amn_add_L = _resolve_query_indices(engine, amn_add_q, side="L")
        amn_add_R = _resolve_query_indices(engine, amn_add_q, side="R")
        amn_raw_all = _resolve_query_indices(engine, ("aMN",))
        amn_raw_L = _resolve_query_indices(engine, ("aMN",), side="L")
        amn_raw_R = _resolve_query_indices(engine, ("aMN",), side="R")
        if ps349_idx.size > 0:
            amn_raw_all = np.setdiff1d(amn_raw_all, ps349_idx, assume_unique=True)
            amn_raw_L = np.setdiff1d(amn_raw_L, ps349_idx, assume_unique=True)
            amn_raw_R = np.setdiff1d(amn_raw_R, ps349_idx, assume_unique=True)
            amn_abd_L = np.setdiff1d(amn_abd_L, ps349_idx, assume_unique=True)
            amn_abd_R = np.setdiff1d(amn_abd_R, ps349_idx, assume_unique=True)
            amn_add_L = np.setdiff1d(amn_add_L, ps349_idx, assume_unique=True)
            amn_add_R = np.setdiff1d(amn_add_R, ps349_idx, assume_unique=True)
        if amn_abd_L.size == 0 and amn_raw_L.size > 0:
            amn_abd_L = amn_raw_L
        if amn_abd_R.size == 0 and amn_raw_R.size > 0:
            amn_abd_R = amn_raw_R
        amn_typed = _u(amn_abd_L, amn_abd_R, amn_add_L, amn_add_R)
        amn_all = _u(amn_typed, amn_raw_all)
        amn_extra_R = np.setdiff1d(amn_raw_R, amn_typed, assume_unique=True) if amn_raw_R.size > 0 else np.empty(0, dtype=np.int64)
        self._amn_extra_R_idx = amn_extra_R
        self._amn_indices = {
            "all": amn_all,
            "L": _u(amn_abd_L, amn_add_L, amn_raw_L),
            "R": _u(amn_abd_R, amn_add_R, amn_raw_R),
            "abd_L": amn_abd_L,
            "abd_R": amn_abd_R,
            "add_L": amn_add_L,
            "add_R": amn_add_R,
        }

        lptc_L = _resolve_query_indices(engine, ("LPTC",), side="L")
        lptc_R = _resolve_query_indices(engine, ("LPTC",), side="R")
        halt_L = _resolve_query_indices(engine, ("hDVM MN", "hi1 MN", "hi2 MN", "hiii2 MN", "MNhm03", "MNhm42", "MNhm43"), side="L")
        halt_R = _resolve_query_indices(engine, ("hDVM MN", "hi1 MN", "hi2 MN", "hiii2 MN", "MNhm03", "MNhm42", "MNhm43"), side="R")
        # Separate external proboscis unfolding (MN9 rostrum + MN6/7/8 haustellum) from internal cibarial suction (MN11/MN12)
        prob_ros = _resolve_query_indices(engine, ("MN_PER", "MN9"))
        prob_hau_ext = _resolve_query_indices(engine, ("MN6", "MN7", "MN8"))
        prob_hau = _u(prob_ros, prob_hau_ext) if prob_hau_ext.size > 0 else prob_ros
        mn11_idx = _resolve_query_indices(engine, ("MN11", "MN11D", "MN11V"))
        mn12_idx = _resolve_query_indices(engine, ("MN12", "MN12D"))
        abd_L = _resolve_query_indices(engine, ("MNad", "abdomen_motor", "fruDsx"), side="L")
        abd_R = _resolve_query_indices(engine, ("MNad", "abdomen_motor", "fruDsx"), side="R")

        org_pools: tuple[np.ndarray, ...] = (
            neck_L,        # 0
            neck_R,        # 1
            lptc_L,        # 2
            lptc_R,        # 3
            wing_pwr_L,    # 4: DLMn/DVMn async Ca2+ primer L (saturates at 3-12 Hz!)
            wing_pwr_R,    # 5: DLMn/DVMn async Ca2+ primer R
            steer_pos_L,   # 6: +amp L (b1, b2, iii1)
            steer_pos_R,   # 7: +amp R
            wing_dn_L,     # 8: DN_wing_L / DNg02_L
            wing_dn_R,     # 9: DN_wing_R / DNg02_R
            song_pulse_L,  # 10: pulse song L (pIP10, vPR6)
            song_pulse_R,  # 11: pulse song R
            halt_L,        # 12
            halt_R,        # 13
            prob_ros,      # 14: MN9 rostrum protraction
            prob_hau,      # 15: MN9 + MN6/7/8 external haustellum (decoupled from cibarial MN11/12)
            abd_L,         # 16
            abd_R,         # 17
            steer_neg_L,   # 18: -amp brake L (i1, i2, b3)
            steer_neg_R,   # 19: -amp brake R
            steer_pit_L,   # 20: pitch/AoA/CoP L (hg1-4, iii3)
            steer_pit_R,   # 21: pitch/AoA/CoP R
            steer_frq_L,   # 22: box stiffness/freq L (ps1-2, tp1-2, tpn)
            steer_frq_R,   # 23: box stiffness/freq R
            song_sine_L,   # 24: sine song L (dPR1, TN1)
            song_sine_R,   # 25: sine song R
            neck_yaw_L,    # 26: segregated neck yaw L
            neck_yaw_R,    # 27: segregated neck yaw R
            neck_roll_L,   # 28: segregated neck roll L
            neck_roll_R,   # 29: segregated neck roll R
            neck_pit_up,   # 30: dorsal pitch-up neck MNs
            neck_pit_dn,   # 31: ventral pitch-down neck MNs
            gaze_yaw_dn_L, # 32: DNp15/DNb03/HS/H2 yaw L
            gaze_yaw_dn_R, # 33: DNp15/DNb03/HS/H2 yaw R
            gaze_roll_dn_L,# 34: DNp20/DNp22/DNp28/VS/OCG roll L
            gaze_roll_dn_R,# 35: DNp20/DNp22/DNp28/VS/OCG roll R
            amn_abd_L,     # 36: aMN slow wind/visual abductors L
            amn_abd_R,     # 37: aMN slow wind/visual abductors R
            amn_add_L,     # 38: aMN fast mechanosensory adductors L
            amn_add_R,     # 39: aMN fast mechanosensory adductors R
            mn11_idx,      # 40: cibarial emptying MN11D/V telemetry
            mn12_idx,      # 41: cibarial filling MN12D telemetry
        )
        org_idx_parts: list[np.ndarray] = []
        org_dst_parts: list[np.ndarray] = []
        org_sizes = np.ones(len(org_pools), dtype=np.float64)
        for p_i, arr in enumerate(org_pools):
            if arr.size > 0:
                org_idx_parts.append(arr)
                org_dst_parts.append(np.full(arr.size, p_i, dtype=np.int64))
                org_sizes[p_i] = float(arr.size)
        self._org_flat_idx = np.concatenate(org_idx_parts) if org_idx_parts else np.empty(0, dtype=np.int64)
        self._org_flat_dst = np.concatenate(org_dst_parts) if org_dst_parts else np.empty(0, dtype=np.int64)
        self._org_pool_sizes = org_sizes

        # Non-leg ascending sensory targets: PO neck hair-plates, wCS wing CS, hCS haltere CS
        po_L = _resolve_query_indices(
            engine, ("prosternal_sn", "neck_sn", "SNcv", "SNpp01", "SNpp02", "SNpp03", "SNpp04", "SNpp05", "SApp01", "SApp04", "SAxx02"), side="L"
        )
        po_R = _resolve_query_indices(
            engine, ("prosternal_sn", "neck_sn", "SNcv", "SNpp01", "SNpp02", "SNpp03", "SNpp04", "SNpp05", "SApp01", "SApp04", "SAxx02"), side="R"
        )
        wcs_L = _resolve_query_indices(
            engine, ("wing_cs", "wCS", "SNwi", "SNpp16", "SNpp19", "SNpp20", "SNpp21", "SNpp23", "SNpp24", "SApp06,SApp15", "SApp07", "SApp08", "SApp23"), side="L"
        )
        wcs_R = _resolve_query_indices(
            engine, ("wing_cs", "wCS", "SNwi", "SNpp16", "SNpp19", "SNpp20", "SNpp21", "SNpp23", "SNpp24", "SApp06,SApp15", "SApp07", "SApp08", "SApp23"), side="R"
        )
        hcs_L = _resolve_query_indices(
            engine, ("haltere_cs", "hCS", "SNha", "SNpp28", "SNpp30", "SNpp31", "SNpp32", "SNpp33", "SNpp34", "SNpp35", "SNpp36", "SNpp37", "SNpp38", "SApp13", "SApp14", "SApp19", "SApp20", "SApp21", "SApp23"), side="L"
        )
        hcs_R = _resolve_query_indices(
            engine, ("haltere_cs", "hCS", "SNha", "SNpp28", "SNpp30", "SNpp31", "SNpp32", "SNpp33", "SNpp34", "SNpp35", "SNpp36", "SNpp37", "SNpp38", "SApp13", "SApp14", "SApp19", "SApp20", "SApp21", "SApp23"), side="R"
        )
        org_sn_parts: list[np.ndarray] = []
        org_sn_ch_parts: list[np.ndarray] = []
        for ch_i, arr in enumerate((po_L, po_R, wcs_L, wcs_R, hcs_L, hcs_R)):
            if arr.size > 0:
                org_sn_parts.append(arr)
                org_sn_ch_parts.append(np.full(arr.size, ch_i, dtype=np.int64))
        if org_sn_parts:
            self._org_sn_flat_idx = np.concatenate(org_sn_parts)
            self._org_sn_flat_ch = np.concatenate(org_sn_ch_parts)
            u_o, inv_o = np.unique(self._org_sn_flat_idx, return_inverse=True)
            self._org_sn_has_dups = u_o.size != self._org_sn_flat_idx.size
            self._org_sn_uniq_idx = u_o
            self._org_sn_uniq_inv = inv_o
        else:
            self._org_sn_flat_idx = np.empty(0, dtype=np.int64)
            self._org_sn_flat_ch = np.empty(0, dtype=np.int64)
            self._org_sn_has_dups = False
            self._org_sn_uniq_idx = np.empty(0, dtype=np.int64)
            self._org_sn_uniq_inv = np.empty(0, dtype=np.int64)

        groom_post = _resolve_query_indices(engine, ("DNp13", "DNb01", "DNg27"))
        groom_ant_raw = _resolve_query_indices(
            engine,
            (
                "DN_groom", "DNg62", "DNge078", "aDN1", "aDN2", "DNg11",
                "DNg12_a", "DNg12_b", "DNg12_c", "DNg12_d", "DNg12_e", "DNg12_f", "DNg12_g", "DNg12_h",
                "DNg12",
            ),
        )
        groom_ant = (
            np.setdiff1d(groom_ant_raw, groom_post, assume_unique=True)
            if groom_post.size > 0
            else groom_ant_raw
        )
        groom_all_parts = [arr for arr in (groom_ant, groom_post) if arr.size > 0]
        groom_all = np.unique(np.concatenate(groom_all_parts)) if groom_all_parts else np.empty(0, dtype=np.int64)

        self._aux_indices = {
            "escape": _resolve_query_indices(engine, ("DN_escape", "DNp01_GF", "DNp01", "TTMn")),
            "halt": _resolve_query_indices(engine, ("DN_halt", "DN_Bluebell", "DN_Foxglove", "DNg60", "GNG458", "DNg93", "DNp42")),
            "freeze": _resolve_query_indices(engine, ("DN_freeze", "DNp09")),
            "groom": groom_all,
            "groom_ant": groom_ant,
            "groom_post": groom_post,
            "wing_L": np.unique(np.concatenate([wing_dn_L, wing_pwr_L, wing_str_L, wing_song_L])),
            "wing_R": np.unique(np.concatenate([wing_dn_R, wing_pwr_R, wing_str_R, wing_song_R])),
            "per": prob_ros,
        }
        self._aux_rates_hz = {k: 0.0 for k in self._aux_indices}

        # Re-resolve any previously registered custom channels
        for ch in self._custom_channels.values():
            ch.indices = _resolve_query_indices(engine, ch.query, side=ch.side)
        self._rebuild_readout_union()

    def register_channel(
        self,
        name: str,
        query: int | str | Sequence[int | str],
        tau_ms: float = 15.0,
        gain: float = 1.0,
        threshold: float | None = None,
        side: str | None = None,
    ) -> np.ndarray:
        """Bind arbitrary neurons/populations to `out.custom_channels[name]`."""
        idx = _resolve_query_indices(self._engine, query, side=side)
        self._custom_channels[name] = _CustomChannel(
            name=name,
            query=query,
            side=side,
            tau_ms=max(0.5, float(tau_ms)),
            gain=float(gain),
            threshold=None if threshold is None else float(threshold),
            indices=idx,
            rate_hz=0.0,
        )
        self._rebuild_readout_union()
        return idx.copy()

    # Alias matching both naming conventions
    register_custom_channel = register_channel

    def unregister_channel(self, name: str) -> None:
        self._custom_channels.pop(name, None)
        self._rebuild_readout_union()

    def list_channels(self) -> list[str]:
        return list(self._custom_channels.keys())

    # -----------------------------------------------------------------------
    # Audit & Reset
    # -----------------------------------------------------------------------

    def mass_audit(self) -> dict[str, Any]:
        """Return exact compiled MuJoCo masses (mg), organ breakdown, and 57-DOF audit."""
        per_organ_mg: dict[str, float] = {
            name: float(self.model.body_mass[bid]) * 1e3
            for name, bid in self._organ_body_ids.items()
        }
        body_mg = sum(per_organ_mg.values())
        leg_masses_mg: dict[str, float] = {}
        for leg in LEG_NAMES_6:
            m_leg = 0.0
            for part in ("coxa", "femur", "tibia", "tarsus"):
                bid = self._id(mujoco.mjtObj.mjOBJ_BODY, f"{part}_{leg}")
                m_leg += float(self.model.body_mass[bid]) * 1e3
            leg_masses_mg[leg] = m_leg
        legs_total_mg = sum(leg_masses_mg.values())
        total_fly_mg = body_mg + legs_total_mg
        leg_dofs = int(self._all_42_q.size)
        organ_dofs = int(self._organ_15_q.size)
        return {
            "total_fly_mg": total_fly_mg,
            "central_body_mg": body_mg,
            "all_legs_mg": legs_total_mg,
            "leg_mass_fraction": legs_total_mg / total_fly_mg,
            "per_organ_mg": per_organ_mg,
            "per_leg_mg": leg_masses_mg,
            "fly_weight_uN": total_fly_mg * 9.81,
            "leg_dofs": leg_dofs,
            "organ_dofs": organ_dofs,
            "total_dofs": leg_dofs + organ_dofs,
            "leg_actuators": leg_dofs,
            "organ_actuators": organ_dofs,
            "total_actuators": int(self.model.nu),
        }

    def set_surface_orientation(self, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
        """Orient the world gravity vector relative to the local substrate plane (z=0).

        - `pitch_deg=0, roll_deg=0`: flat horizontal floor (`gravity = [0, 0, -9810]`, normal `[0, 0, +1]`).
        - `pitch_deg=90`: vertical wall climbing (`gravity = [-9810, 0, 0]`, normal `[0, 0, +1]`).
        - `pitch_deg=180` (or `roll_deg=180`): inverted ceiling clinging (`gravity = [0, 0, +9810]`, normal `[0, 0, +1]`).
        """
        cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
        cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        gx = -9810.0 * sp
        gy = 9810.0 * cp * sr
        gz = -9810.0 * cp * cr
        self.model.opt.gravity[:] = (gx, gy, gz)
        self._surface_normal[:] = (0.0, 0.0, 1.0)
        return self.model.opt.gravity.copy()

    def reset(self) -> None:
        """Reset MuJoCo physics, NMJ states, FIFOs, and mechanosensory channels."""
        mujoco.mj_resetData(self.model, self.data)
        self._rng = np.random.default_rng(self._seed)

        # Place legs in calibrated standing posture & wings at neutral folded deviation
        self.data.qpos[self._cxtr_q] = self._rest0_cxtr
        self.data.qpos[self._ft_q] = self._rest0_ft
        self.data.qpos[self._ta_q] = self._rest0_ta
        self.data.qpos[self._wing_q[1]] = math.radians(5.0)
        self.data.qpos[self._wing_q[4]] = math.radians(5.0)
        mujoco.mj_forward(self.model, self.data)

        # 3-tier NMJ & muscle state tensors across all 12 Hill leg muscles: shape (6 legs, 12 muscles, 3 tiers)
        shape = (6, 12, 3)
        self._nmj_delay = np.zeros((NMJ_DELAY_MS, 6, 12, 3), dtype=np.float64)
        self._ltm_delay = np.zeros((NMJ_DELAY_MS, 6, 3), dtype=np.float64)
        self._ttm_delay = np.zeros((2, 6), dtype=np.float64)
        self.stp_u = np.broadcast_to(self._u0, shape).copy()
        self.stp_r = np.ones(shape, dtype=np.float64)
        self.g_iia = np.zeros(shape, dtype=np.float64)
        self.g_iib = np.zeros(shape, dtype=np.float64)
        self.des_iia = np.ones(shape, dtype=np.float64)
        self.des_iib = np.ones(shape, dtype=np.float64)
        self.calcium = np.zeros(shape, dtype=np.float64)
        self.activation = np.zeros(shape, dtype=np.float64)
        self.ltm_activation = np.zeros(6, dtype=np.float64)
        self._ttm_act = np.zeros(6, dtype=np.float64)
        self.jump_force_uN = 0.0
        self._jump_leg_uN = np.zeros(6, dtype=np.float64)
        self._oa_eff_rate_hz = 0.0
        self._in09_19_rate_hz = 0.0
        self._in09a_rate_hz_6 = np.zeros(6, dtype=np.float64)
        self._in19a_rate_hz_6 = np.zeros(6, dtype=np.float64)
        self._leg_mn_rate_hz = np.zeros(6, dtype=np.float64)
        self._last_had_spike_stream = False
        for k in self._premotor_rates_hz:
            self._premotor_rates_hz[k] = 0.0
        self._active_flex_ec = np.zeros(6, dtype=np.float64)
        self._active_ext_ec = np.zeros(6, dtype=np.float64)
        self._body_dust_5 = np.zeros(5, dtype=np.float64)
        self._groom_act_5 = np.zeros(5, dtype=np.float64)
        self._groom_phase_rad = 0.0
        self._groom_bout_phase_rad = 0.0
        self._groom_active_zone = -1
        self._groom_bout_mode = "idle"
        self._groom_neural_fraction = 0.0
        self._cs_peak_force_6 = np.zeros(6, dtype=np.float64)
        self._cs_max_unload_rate_6 = np.full(6, 15.0, dtype=np.float64)
        self._cs_swing_release_6 = np.zeros(6, dtype=np.float64)
        self._cs_tr_fe_ti_3x6 = np.zeros((3, 6), dtype=np.float64)
        self._cs_stance_reinforce_6 = np.zeros(6, dtype=np.float64)
        self._bristle_drive_10 = np.zeros(10, dtype=np.float64)
        self._bristle_fifo_25x10 = np.zeros((25, 10), dtype=np.float64)
        self._bristle_scratch_env_6 = np.zeros(6, dtype=np.float64)
        self.muscle_torque_uNmm = np.zeros((6, 12), dtype=np.float64)
        self.muscle_force_uN = np.zeros((6, 12), dtype=np.float64)
        self._v_short_filt = np.zeros((6, 12), dtype=np.float64)
        self._hill_l_norm = np.ones((6, 12), dtype=np.float64)
        self._hill_f_vel = np.ones((6, 12, 3), dtype=np.float64)
        self._biart_tau_ft = np.zeros(6, dtype=np.float64)
        self._biart_tau_cxtr = np.zeros(6, dtype=np.float64)

        # Ache-Matheson history-dependent resting angles (rad)
        self.rest_cxtr = self._rest0_cxtr.copy()
        self.rest_ft = self._rest0_ft.copy()
        self.rest_ta = self._rest0_ta.copy()
        self._tarsus_rest_elev_rad = np.radians(np.array([78.8, 76.4, 78.8, 76.4, 63.0, 63.0], dtype=np.float64))
        self._com_local_rest = np.array([_WING_X_COM_TH_MM, 0.0, -0.04], dtype=np.float64)

        # Forces, vibrations, 3D contacts, directional LTM adhesion, and 10-ch mechanosensory states
        self.ground_forces_uN = np.zeros(6, dtype=np.float64)
        self._prev_forces_uN = np.zeros(6, dtype=np.float64)
        self._dfdt_uN_s = np.zeros(6, dtype=np.float64)
        self._vib_z = np.zeros((6, len(_VIB_MODES_HZ)), dtype=np.complex128)
        self.club_vibration_env = np.zeros(6, dtype=np.float64)
        self.labellum_contact_force_uN = 0.0
        self.labellum_in_contact = False
        self.per_contact_gate_phys = 0.0
        self.food_hardness_eff = 0.0
        self.tarsal_normal_forces_uN = np.zeros(6, dtype=np.float64)
        self.leg_contact_gates_6 = np.zeros(6, dtype=np.float64)
        self.tarsal_shear_prox_uN = np.zeros(6, dtype=np.float64)
        self._tarsal_shear_filt = np.zeros(6, dtype=np.float64)
        self.tarsal_peel_angle_deg = np.zeros(6, dtype=np.float64)
        self.ltm_adhesion_uN = np.zeros(6, dtype=np.float64)
        self.tarsal_detachment_mode: list[str] = ["air"] * 6
        self._tarsal_ft_vec = np.zeros((6, 3), dtype=np.float64)
        self._tarsal_n_hat = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (6, 1))
        self._tarsal_in_contact = np.zeros(6, dtype=bool)

        self.g_mech_6x10 = np.zeros((6, 10), dtype=np.float64)
        self.receptor_rates_hz_6x10 = np.zeros((6, 10), dtype=np.float64)
        self._claw_hyst_deg = np.zeros(6, dtype=np.float64)
        self._prev_theta_fti_deg = np.full(6, 90.0, dtype=np.float64)
        self._prev_ft_qdot = np.zeros(6, dtype=np.float64)
        self.fti_angle_deg = np.full(6, 90.0, dtype=np.float64)
        self._sn_delay = np.zeros((ASCENDING_SN_DELAY_MS, 6, 10), dtype=np.float64)

        # Non-leg 15-DOF organ neural, 20 kHz Machin-Pringle dSA + passive torsional resilin wing pitch & unsteady aero
        self._org_delay = np.zeros((NMJ_DELAY_MS, _N_ORG_POOLS), dtype=np.float64)
        self._org_rates_hz = np.zeros(_N_ORG_POOLS, dtype=np.float64)
        self._amn_extra_R_rate_hz = 0.0
        self._ifm_ca_rate_hz = np.zeros(2, dtype=np.float64)
        self._ifm_ca = np.zeros(2, dtype=np.float64)
        self._ifm_x = np.zeros(2, dtype=np.float64)
        self._ifm_v = np.zeros(2, dtype=np.float64)
        self._ifm_u_dlm = np.zeros(2, dtype=np.float64)
        self._ifm_u_dvm = np.zeros(2, dtype=np.float64)
        self._ifm_zero_cross_t_s = np.zeros(2, dtype=np.float64)
        self._ifm_sim_t_s = 0.0
        self._wing_theta = np.zeros(2, dtype=np.float64)
        self._wing_theta_dot = np.zeros(2, dtype=np.float64)
        self._wing_gamma = np.zeros(2, dtype=np.float64)
        self._wing_gamma_rev = np.zeros(2, dtype=np.float64)
        self._wing_t_rev_s = np.full(2, 0.01, dtype=np.float64)
        self._wing_phi_cur = np.full(2, 1.35, dtype=np.float64)
        self._wing_phi_dot_cur = np.zeros(2, dtype=np.float64)
        self._wing_dev_cur = np.full(2, math.radians(5.0), dtype=np.float64)
        self._wing_dev_dot_cur = np.zeros(2, dtype=np.float64)
        self._wing_aoa_mid_deg = np.full(2, 90.0, dtype=np.float64)
        self._wing_rev_pitch_deg = np.zeros(2, dtype=np.float64)
        self._wing_steer_amp = np.zeros(2, dtype=np.float64)
        self._wing_steer_off = np.zeros(2, dtype=np.float64)
        self._wing_steer_pit = np.zeros(2, dtype=np.float64)
        self._wing_steer_phasic = np.zeros(2, dtype=np.float64)
        self._wing_a_neg = np.zeros(2, dtype=np.float64)
        self._wing_a_frq = np.zeros(2, dtype=np.float64)
        self._wing_box_stiff = np.ones(2, dtype=np.float64)
        self._song_pulse_env = np.zeros(2, dtype=np.float64)
        self._song_sine_env = np.zeros(2, dtype=np.float64)
        self._song_phase_rad = np.zeros(2, dtype=np.float64)
        self._wing_rev_phi = np.full(2, 1.35, dtype=np.float64)
        self._prev_phi_sign = np.ones(2, dtype=np.float64)
        self._wing_phase_rad = 0.0
        self._haltere_phase_rad = 0.0
        self._wing_env = np.zeros(2, dtype=np.float64)
        self._prev_wing_v = np.zeros(6, dtype=np.float64)
        # Weis-Fogh dorsal clap-and-fling state
        self._cf_prox_peak = 0.0
        self._cf_gamma = np.zeros(2, dtype=np.float64)
        self._cf_latched = np.zeros(2, dtype=np.float64)
        self.aero_lift_cf_uN = 0.0
        self.wing_dorsal_gap_min_deg = 180.0
        self.clap_fling_active = False
        self._aero_1ms_cf_gap_min = 180.0
        self.aero_lift_uN = 0.0
        self.aero_lift_trans_uN = 0.0
        self.aero_lift_rot_uN = 0.0
        self.aero_lift_wc_uN = 0.0
        self.aero_ground_effect_factor = 1.0
        self.aero_thrust_uN = 0.0
        self.aero_side_force_uN = 0.0
        self.aero_yaw_torque_uN_mm = 0.0
        self.aero_pitch_torque_uN_mm = 0.0
        self.aero_roll_torque_uN_mm = 0.0
        self._aero_body_wrench = np.zeros(6, dtype=np.float64)
        self._aero_drag_power_uW = 0.0
        self._aero_mech_power_uW = 0.0
        self._o2_metabolic_flight_power_uW = 0.0
        self._resilin_stroke_torque_peak_uN_mm = 0.0
        self._ifm_resilin_peak_sub = 0.0
        self._ifm_wcs_strain_lr = np.zeros(2, dtype=np.float64)
        self._ifm_u_mean_sub = 0.0
        self._aero_1ms_steps = 0
        self._aero_1ms_acc = np.zeros(15, dtype=np.float64)
        self._aero_1ms_aoa_num = np.zeros(2, dtype=np.float64)
        self._aero_1ms_aoa_den = np.zeros(2, dtype=np.float64)
        self._flight_power_uW = 0.0
        self._leg_power_uW = 0.0
        self._saccade_omega_ec = np.zeros(3, dtype=np.float64)
        self.haltere_coriolis_uN = np.zeros(3, dtype=np.float64)
        self.haltere_coriolis_LR_uN = np.zeros((2, 3), dtype=np.float64)
        self._haltere_omega_hat = np.zeros(3, dtype=np.float64)
        self.organ_g_mech_6 = np.zeros(6, dtype=np.float64)
        self._organ_sn_delay = np.zeros((ASCENDING_SN_DELAY_MS, 6), dtype=np.float64)
        self._wing_drive_L = 0.0
        self._wing_drive_R = 0.0
        self._wing_is_courtship = False
        self._wing_freq_hz = 200.0
        self._haltere_amp_rad = 0.55 if self._engine is None else 0.15
        self._neck_mn_tau = np.zeros(3, dtype=np.float64)
        # Closed-loop 3-axis head-neck gaze stabilization (5 ms haltere FF, 5 ms ocelli, 15 ms optomotor)
        self._gaze_fifo_halt = np.zeros((5, 3), dtype=np.float64)
        self._gaze_fifo_oc = np.zeros((5, 3), dtype=np.float64)
        self._gaze_fifo_vis = np.zeros((15, 3), dtype=np.float64)
        self._gaze_halt_th_hat = np.zeros(3, dtype=np.float64)
        self._gaze_oc_lp = np.zeros(3, dtype=np.float64)
        self._gaze_vis_lp = np.zeros(3, dtype=np.float64)
        self._gaze_vis_int = np.zeros(3, dtype=np.float64)
        self._gaze_tau_halt = np.zeros(3, dtype=np.float64)
        self._gaze_tau_oc = np.zeros(3, dtype=np.float64)
        self._gaze_tau_vis = np.zeros(3, dtype=np.float64)
        self._gaze_tau_total = np.zeros(3, dtype=np.float64)
        self._gaze_body_sq = np.zeros(3, dtype=np.float64)
        self._gaze_ret_sq = np.zeros(3, dtype=np.float64)
        self._gaze_slip_reduction_3axis = np.zeros(3, dtype=np.float64)
        self._head_world_rotmat = np.eye(3, dtype=np.float64)
        # Zero-DOF active antennal scape-pedicel ODE (13 aMNs -> slow 85 ms abductors / fast 12 ms adductors)
        self._ant_angles_rad = np.zeros(2, dtype=np.float64)
        self._ant_theta_slow = np.zeros(2, dtype=np.float64)
        self._ant_theta_fast = np.zeros(2, dtype=np.float64)
        self._prob_tgt_rad = np.zeros(2, dtype=np.float64)
        self._abd_tau = np.zeros(2, dtype=np.float64)

        # Virtual locomotion accumulators
        self._virtual_pos_mm = np.zeros(2, dtype=np.float64)
        self._virtual_yaw_rad = 0.0
        self._ball_rot_rad = np.zeros(3, dtype=np.float64)
        self._forward_filt = 0.0
        self._turn_filt = 0.0
        self._lateral_filt = 0.0

        for k in self._aux_rates_hz:
            self._aux_rates_hz[k] = 0.0
        for ch in self._custom_channels.values():
            ch.rate_hz = 0.0

        self.t_ms = 0

        saved_grav = self.model.opt.gravity.copy()
        self.model.opt.gravity[:] = (0.0, 0.0, -9810.0)
        self.data.mocap_pos[self._food_mocap_id] = (0.80, 0.0, -50.0)
        # Settle gently for 60 ms so all 6 legs seat evenly onto the ball or ground
        for _ in range(60):
            self._apply_passive_cuticular_recoil()
            self.data.ctrl[:] = 0.0
            self.data.xfrc_applied[:] = 0.0
            for _s in range(self._substeps):
                mujoco.mj_step(self.model, self.data)
        self.model.opt.gravity[:] = saved_grav
        if self._food_droplet_active:
            self.data.mocap_pos[self._food_mocap_id] = self._food_droplet_pos_mm
        else:
            self.data.mocap_pos[self._food_mocap_id] = (0.80, 0.0, -50.0)

        # Zero residual settling velocity on the floating ball / thorax
        if self.mode == "mujoco_treadmill":
            ball_jnt = self._id(mujoco.mjtObj.mjOBJ_JOINT, "ball_rot")
            ball_dof = int(self.model.jnt_dofadr[ball_jnt])
            self.data.qvel[ball_dof : ball_dof + 3] = 0.0
            mujoco.mj_forward(self.model, self.data)
        else:
            mujoco.mj_forward(self.model, self.data)

        # Measure calibrated whole-body CoM offset in thorax frame & resting tarsus shaft elevation angles
        r_th0 = self.data.xmat[self._thorax_body_id].reshape(3, 3)
        com_w = self.data.subtree_com[self._thorax_body_id] - self.data.xpos[self._thorax_body_id]
        self._com_local_rest = (r_th0.T @ com_w).astype(np.float64)
        for i in range(6):
            tip_p = self.data.geom_xpos[self._tarsus_geom_ids[i]]
            tb_p = self.data.xpos[self._tarsus_body_ids[i]]
            e_ta = tip_p - tb_p
            e_n = float(np.linalg.norm(e_ta))
            if e_n > 1e-6:
                self._tarsus_rest_elev_rad[i] = math.asin(min(1.0, abs(float(e_ta[2]) / e_n)))

        self._prev_forces_uN[:] = np.maximum(0.0, self.data.sensordata[self._load_adr])
        self._cs_peak_force_6[:] = self._prev_forces_uN
        self._cs_max_unload_rate_6.fill(15.0)
        self._prev_ft_qdot[:] = self.data.qvel[self._ft_v]
        self._prev_theta_fti_deg[:] = 90.0 - np.degrees(self.data.qpos[self._ft_q])
        self._prev_wing_v[:] = self.data.qvel[self._wing_v]
        self._head_world_rotmat = self.data.xmat[self._organ_body_ids["head"]].reshape(3, 3).copy()
        self._vib_z.fill(0.0j)
        self._dfdt_uN_s.fill(0.0)
        self._claw_hyst_deg.fill(0.0)
        self._sense_1ms()
        self._claw_hyst_deg.fill(0.0)
        # Pre-fill 5 ms ascending proprioceptive FIFOs with natural resting posture feedback
        self._sn_delay[:] = self.g_mech_6x10[None, :, :]
        self._organ_sn_delay[:] = self.organ_g_mech_6[None, :]
        self._last_output = self._build_motor_output()

    def set_body_dust(self, dust_5: Sequence[float] | np.ndarray | float) -> np.ndarray:
        """Set 5-zone cuticular dust load `(eyes_head, antennae, abdomen, wings, thorax)` in `[0, 1]` (Seeds et al. eLife 2014)."""
        arr = np.broadcast_to(np.asarray(dust_5, dtype=np.float64), (5,))
        self._body_dust_5[:] = np.clip(arr, 0.0, 1.0)
        return self._body_dust_5.copy()

    def set_bristle_touch(
        self,
        drive_10: Sequence[float] | np.ndarray | Mapping[str, float] | None,
    ) -> np.ndarray:
        """Set 10-site bilateral mechanosensory bristle deflection drive for ipsilateral aimed leg scratching."""
        out = np.zeros(10, dtype=np.float64)
        if drive_10 is not None:
            if isinstance(drive_10, Mapping):
                for raw_k, raw_v in drive_10.items():
                    val = float(raw_v)
                    if not math.isfinite(val) or val <= 0.0:
                        continue
                    idx = _BRISTLE_SITE_ALIAS.get(str(raw_k).strip().lower())
                    if idx is not None:
                        out[idx] = max(out[idx], min(1.5, val))
            else:
                arr = np.nan_to_num(
                    np.asarray(drive_10, dtype=np.float64).reshape(-1),
                    nan=0.0,
                    posinf=1.5,
                    neginf=0.0,
                )
                n = min(10, arr.size)
                if n > 0:
                    out[:n] = np.clip(arr[:n], 0.0, 1.5)
        self._bristle_drive_10[:] = out
        return self._bristle_drive_10.copy()

    # -----------------------------------------------------------------------
    # MN Spike Decoding & 3-Tier Hill Muscle Physics (14 MaleCNS Pools -> 42/42 DOFs)
    # -----------------------------------------------------------------------

    def _extract_mn_from_spikes(self, spikes_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract `(6, 12, 3)` Hill muscle spikes + `(6, 3)` LTM spikes + `(6,)` TTMn jump spikes."""
        buf = self._mn_buf
        ltm = self._ltm_buf
        ttm = self._ttm_buf
        buf.fill(0.0)
        ltm.fill(0.0)
        ttm.fill(0.0)
        n = spikes_1d.size
        if n == 0:
            return buf, ltm, ttm

        if self._mn_flat_idx.size > 0:
            idx = self._mn_flat_idx
            dst = self._mn_flat_dst
            if idx.max() >= n:
                mask = idx < n
                idx = idx[mask]
                dst = dst[mask]
            if idx.size > 0:
                buf[:] = np.bincount(dst, weights=spikes_1d[idx], minlength=216).reshape(6, 12, 3)

        if self._ltm_flat_idx.size > 0:
            l_idx = self._ltm_flat_idx
            l_dst = self._ltm_flat_dst
            if l_idx.max() >= n:
                mask = l_idx < n
                l_idx = l_idx[mask]
                l_dst = l_dst[mask]
            if l_idx.size > 0:
                ltm[:] = np.bincount(l_dst, weights=spikes_1d[l_idx], minlength=18).reshape(6, 3)

        if self._ttm_flat_idx.size > 0:
            t_idx = self._ttm_flat_idx
            t_dst = self._ttm_flat_dst
            if t_idx.max() >= n:
                mask = t_idx < n
                t_idx = t_idx[mask]
                t_dst = t_dst[mask]
            if t_idx.size > 0:
                ttm[:] = np.bincount(t_dst, weights=spikes_1d[t_idx], minlength=6)
        return buf, ltm, ttm

    def _unpack_explicit_mn(self, mn_spikes: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Accept dict or ndarray `(6, 14, 3)` / `(6, 12, 3)` / `(6, 7, 3)` / `(6, 6, 3)` / `(6, 2, 3)` MN spike counts."""
        buf = self._mn_buf
        ltm = self._ltm_buf
        ttm = self._ttm_buf
        buf.fill(0.0)
        ltm.fill(0.0)
        ttm.fill(0.0)

        if isinstance(mn_spikes, dict):
            src = mn_spikes["pools"] if "pools" in mn_spikes and isinstance(mn_spikes["pools"], dict) else mn_spikes

            def _add(key: str, dst_m: int, is_ltm: bool = False) -> None:
                if key not in src or src[key] is None:
                    return
                arr = np.asarray(src[key], dtype=np.float64)
                if arr.shape == (6, 3):
                    buf[:, dst_m, :] += arr
                    if is_ltm:
                        ltm[:] += arr
                elif arr.shape == (6,):
                    buf[:, dst_m, 0] += 0.50 * arr
                    buf[:, dst_m, 1] += 0.30 * arr
                    buf[:, dst_m, 2] += 0.20 * arr
                    if is_ltm:
                        ltm[:, 0] += 0.50 * arr
                        ltm[:, 1] += 0.30 * arr
                        ltm[:, 2] += 0.20 * arr
                else:
                    raise ValueError(f"Pool {key!r} has invalid shape {arr.shape}; expected (6, 3) or (6,)")

            _add("Tr_dep", 0)
            _add("Tr_lev", 1)
            _add("Ti_flex", 2)
            _add("Ti_ext", 3)
            _add("Ta_dep", 4)
            _add("LTM", 4, is_ltm=True)
            _add("Ta_dep_LTM", 4, is_ltm=True)
            _add("Ta_lev", 5)
            _add("ThC_prom", 6)
            _add("ThC_rem", 7)
            _add("ThC_add", 8)
            _add("ThC_rot_ant", 9)
            _add("ThC_rot_post", 10)
            _add("Fe_red", 11)
            if "TTM_jump" in src and src["TTM_jump"] is not None:
                arr_t = np.asarray(src["TTM_jump"], dtype=np.float64)
                ttm[:] = arr_t.sum(axis=1) if arr_t.shape == (6, 3) else arr_t.reshape(6)
            return buf, ltm, ttm

        arr = np.asarray(mn_spikes, dtype=np.float64)
        if arr.shape == (6, 14, 3):
            buf[:, 0:4, :] = arr[:, 0:4, :]
            buf[:, 4, :] = arr[:, 4, :] + arr[:, 6, :]
            buf[:, 5, :] = arr[:, 5, :]
            buf[:, 6:12, :] = arr[:, 7:13, :]
            ltm[:] = arr[:, 6, :]
            ttm[:] = arr[:, 13, :].sum(axis=1)
        elif arr.shape == (6, 12, 3):
            buf[:] = arr
            ltm[:] = 0.5 * arr[:, 4, :]
        elif arr.shape == (6, 7, 3):
            buf[:, 0:4, :] = arr[:, 0:4, :]
            buf[:, 4, :] = arr[:, 4, :] + arr[:, 6, :]
            buf[:, 5, :] = arr[:, 5, :]
            ltm[:] = arr[:, 6, :]
        elif arr.shape == (6, 6, 3):
            buf[:, 0:6, :] = arr
            ltm[:] = 0.5 * arr[:, 4, :]
        elif arr.shape == (6, 2, 3):
            flx, ext = arr[:, 0, :], arr[:, 1, :]
            buf[:, 0, :] = 0.90 * flx
            buf[:, 1, :] = 0.75 * ext
            buf[:, 2, :] = 1.00 * flx
            buf[:, 3, :] = 1.00 * ext
            buf[:, 4, :] = 0.80 * flx
            buf[:, 5, :] = 0.65 * ext
            ltm[:] = 0.50 * flx
        else:
            raise ValueError(f"Unsupported explicit mn_spikes shape {arr.shape}")
        return buf, ltm, ttm

    def _step_nmj_and_muscles(
        self,
        incoming_6x12x3: np.ndarray,
        incoming_ltm_6x3: np.ndarray,
        incoming_ttm_6: np.ndarray,
        oa: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance 3-tier Azevedo (2020) STP + GluRIIA/IIB + 12-muscle Hill ODE + TTMn jump across all 42 leg DOFs."""
        self.stp_u = self._u0 + (self.stp_u - self._u0) * self._stp_fac_dec
        self.stp_r = 1.0 - (1.0 - self.stp_r) * self._stp_rec_dec

        oa_rel = 1.0 + _NMJ_PARAMS["oa_release_gain"] * oa
        q_rel = self.stp_u * self.stp_r * incoming_6x12x3 * oa_rel

        has_sp = incoming_6x12x3 > 0.0
        if np.any(has_sp):
            frac = np.minimum(1.0, incoming_6x12x3 / _POOL_NEFF[None, :, :])
            u_next = self.stp_u + self._u0 * (1.0 - self.stp_u) * frac
            r_next = np.maximum(0.05, self.stp_r * (1.0 - self.stp_u * frac))
            self.stp_u = np.where(has_sp, u_next, self.stp_u)
            self.stp_r = np.where(has_sp, r_next, self.stp_r)

        self.des_iia = 1.0 - (1.0 - self.des_iia) * self._des_dec
        self.des_iib = 1.0 - (1.0 - self.des_iib) * self._des_dec
        self.g_iia = self.g_iia * self._iia_dec + self.des_iia * q_rel
        self.g_iib = self.g_iib * self._iib_dec + self.des_iib * q_rel
        if np.any(has_sp):
            q_eff = np.minimum(q_rel, 2.5)
            self.des_iia = np.maximum(0.25, self.des_iia * (1.0 - _NMJ_PARAMS["desens_iia"] * q_eff))
            self.des_iib = np.maximum(0.20, self.des_iib * (1.0 - _NMJ_PARAMS["desens_iib"] * q_eff))

        g_nmj = self._frac_iia * self.g_iia + self._frac_iib * self.g_iib

        self.calcium *= self._ca_dec
        self.calcium += (1.0 - self.calcium) * (1.0 - np.exp(-self._ca_gain * g_nmj))
        ca3 = self.calcium * self.calcium * self.calcium
        a_inf = ca3 / (self._k50_cubed + ca3)

        tau_fall_eff = self._tau_fall / (1.0 + _NMJ_PARAMS["oa_relax_accel"] * oa)
        a_rise = 1.0 - np.exp(-1.0 / self._tau_rise)
        a_fall = 1.0 - np.exp(-1.0 / tau_fall_eff)
        alpha = np.where(a_inf > self.activation, a_rise, a_fall)
        self.activation += (a_inf - self.activation) * alpha

        # Smooth LTM unguitractor claw/pulvillus engagement in [0, 1] (peeled cleanly by active Ta_lev)
        ltm_drive = np.clip((incoming_ltm_6x3 * self._tier_w[None, :]).sum(axis=1) * 1.6, 0.0, 1.0)
        ta_lev_peel = np.clip((self.activation[:, 5, :] * self._tier_w[None, :]).sum(axis=1) * 1.5, 0.0, 1.0)
        self.ltm_activation += (ltm_drive - self.ltm_activation) * (1.0 - math.exp(-1.0 / 12.0))
        self.ltm_activation = np.maximum(0.0, self.ltm_activation * (1.0 - 0.55 * ta_lev_peel))

        # Dedicated fast TTMn (tergotrochanteral jump muscle) twitch (tau_rise ~ 0.8 ms, tau_fall ~ 3.5 ms)
        ttm_tgt = np.clip(incoming_ttm_6, 0.0, 1.0)
        self._ttm_act = np.where(
            ttm_tgt > self._ttm_act,
            self._ttm_act + (1.0 - math.exp(-1.0 / 0.8)) * (ttm_tgt - self._ttm_act),
            self._ttm_act * math.exp(-1.0 / 3.5),
        )
        peak_t2 = float(self.cfg.get("ttm_jump_peak_uN_per_t2", 340.0))
        ttm_profile = np.array([0.12 * peak_t2, peak_t2, 0.12 * peak_t2, peak_t2, 0.18 * peak_t2, 0.18 * peak_t2])
        self._jump_leg_uN[:] = self._ttm_act * ttm_profile
        self.jump_force_uN = float(self._jump_leg_uN.sum())

        # Hill force-length f_L(l/l0), exact C1 force-velocity f_V(v/vmax), passive f_PE & bi-articular coupling
        q_thc_y = self.data.qpos[self._thc_yaw_q] * self._retract_yaw_sign
        v_thc_y = self.data.qvel[self._thc_yaw_v] * self._retract_yaw_sign
        q_thc_p = self.data.qpos[self._thc_pitch_q]
        v_thc_p = self.data.qvel[self._thc_pitch_v]
        q_thc_r = self.data.qpos[self._thc_roll_q] * self._side_sign
        v_thc_r = self.data.qvel[self._thc_roll_v] * self._side_sign
        q_cxtr = self.data.qpos[self._cxtr_q] - self._rest0_cxtr
        v_cxtr = self.data.qvel[self._cxtr_v]
        q_cxr = self.data.qpos[self._cxtr_roll_q] * self._side_sign
        v_cxr = self.data.qvel[self._cxtr_roll_v] * self._side_sign
        q_ft = self.data.qpos[self._ft_q]
        v_ft = self.data.qvel[self._ft_v]
        q_ta = self.data.qpos[self._ta_q]
        v_ta = self.data.qvel[self._ta_v]

        q_m = np.stack(
            [q_cxtr, -q_cxtr, q_ft, -q_ft, q_ta, -q_ta, -q_thc_y, q_thc_y, q_thc_p, q_thc_r, -q_thc_r, q_cxr],
            axis=1,
        )
        v_raw = np.stack(
            [v_cxtr, -v_cxtr, v_ft, -v_ft, v_ta, -v_ta, -v_thc_y, v_thc_y, v_thc_p, v_thc_r, -v_thc_r, v_cxr],
            axis=1,
        )
        a_se = 1.0 - math.exp(-1.0 / _NMJ_PARAMS["tau_se_vel_ms"])
        self._v_short_filt += a_se * (v_raw - self._v_short_filt)
        v_short = self._v_short_filt

        # Per-muscle normalized fiber length l/l0 & shortening speed v_fib (l0/s), with bi-articular coupling
        dl_mm = -_APODEME_LEVER_MM[None, :] * q_m
        dl_mm[:, 2] -= _BIART_TI_FLEX_CXTR_MM * q_cxtr   # Proximal Ti_flex crosses CxTr
        dl_mm[:, 4] -= _BIART_LTM_FTI_MM * q_ft          # Femoral LTM crosses flexor side of FTi
        l_norm = np.clip(1.0 + dl_mm / _MUSCLE_L0_MM[None, :], 0.45, 1.65)

        v_fib = (_APODEME_LEVER_MM[None, :] * v_short) / _MUSCLE_L0_MM[None, :]
        v_fib[:, 2] += (_BIART_TI_FLEX_CXTR_MM * v_short[:, 0]) / _MUSCLE_L0_MM[2]
        v_fib[:, 4] += (_BIART_LTM_FTI_MM * v_short[:, 2]) / _MUSCLE_L0_MM[4]
        v_norm = v_fib[:, :, None] / self._vmax_l0_s[None, None, :]

        f_len = hill_force_length(l_norm)[:, :, None]
        f_vel = hill_force_velocity(v_norm)
        f_pe = hill_passive_pe(l_norm)
        self._hill_l_norm[:] = l_norm
        self._hill_f_vel[:] = f_vel

        act_weighted = (self.activation * self._tier_w[None, None, :] * f_len * f_vel).sum(axis=2) + f_pe
        self.muscle_torque_uNmm[:] = act_weighted * _MUSCLE_MAX_TORQUE_UNMM[None, :]
        self.muscle_force_uN[:] = self.muscle_torque_uNmm / _MUSCLE_LEVER_MM[None, :]

        # Bi-articular secondary joint torques: femoral LTM -> FTi & proximal Ti_flex -> CxTr
        self._biart_tau_ft[:] = self.muscle_force_uN[:, 4] * _BIART_LTM_FTI_MM
        self._biart_tau_cxtr[:] = self.muscle_force_uN[:, 2] * _BIART_TI_FLEX_CXTR_MM

        # Dallmann et al. (Nature 2025): segregated IN09A direction-selective efference copy for FeCO Hook gating!
        act_iso = (self.activation * self._tier_w[None, None, :]).sum(axis=2)
        gaba_boost = 1.0 + 0.35 * np.minimum(1.0, self._in09a_rate_hz_6 / 40.0)
        self._active_flex_ec[:] = np.clip(act_iso[:, 2] * 1.35 * gaba_boost, 0.0, 1.5)
        self._active_ext_ec[:] = np.clip(act_iso[:, 3] * 1.35 * gaba_boost, 0.0, 1.5)
        leg_mech_uW = float(np.sum(np.abs(self.muscle_torque_uNmm) * np.abs(v_raw)) * 1e-3)
        self._leg_power_uW = leg_mech_uW / 0.12

        # Closed-loop Campaniform Sensilla (TrCS/fCS/tiCS) stance reinforcement & unloading swing gate
        # (Zill et al. 2012, 2015; Dallmann et al. 2017)
        c_tr = self._cs_tr_fe_ti_3x6[0]
        c_fe = self._cs_tr_fe_ti_3x6[1]
        u_ul = self._cs_tr_fe_ti_3x6[2]
        gamma_st = np.clip(0.65 * c_tr + 0.35 * c_fe, 0.0, 1.0)

        rel_tgt = np.where(u_ul > 0.28, np.clip(u_ul / 0.42, 0.0, 1.0), 0.0)
        a_rel_r = 1.0 - math.exp(-1.0 / 2.0)
        a_rel_f = 1.0 - math.exp(-1.0 / 18.0)
        self._cs_swing_release_6 += np.where(rel_tgt > self._cs_swing_release_6, a_rel_r, a_rel_f) * (
            rel_tgt - self._cs_swing_release_6
        )

        cs_postural_cxtr = np.zeros(6, dtype=np.float64)
        if self.enable_cs_feedback:
            self._cs_stance_reinforce_6[:] = gamma_st
            dep_boost = np.minimum(0.45, 0.65 * gamma_st)
            ext_boost = np.minimum(0.40, 0.48 * gamma_st)
            self.muscle_torque_uNmm[:, 0] *= (1.0 + dep_boost)
            self.muscle_torque_uNmm[:, 3] *= (1.0 + ext_boost)
            # Smooth tonic postural resistance (zero contact chatter) when grounded and not in grooming anchor mode
            fn_gate = self.ground_forces_uN / (0.60 + self.ground_forces_uN)
            cs_postural_cxtr = np.where(self.ground_forces_uN > 0.35, 2.4 * gamma_st * fn_gate, 0.0)
            if self._groom_active_zone >= 0:
                cs_postural_cxtr *= 0.25

            load_lock = np.clip((gamma_st - 0.315) / 0.045, 0.0, 1.0)
            ul_clear = 1.0 - np.clip((u_ul - 0.20) / 0.15, 0.0, 1.0)
            rel = self._cs_swing_release_6
            lev_supp = 0.86 * load_lock * ul_clear * (1.0 - 0.85 * rel)
            self.muscle_torque_uNmm[:, 1] *= (1.0 - lev_supp)

            self.muscle_torque_uNmm[:, 0] *= (1.0 - 0.65 * rel)
            self.muscle_torque_uNmm[:, 1] *= (1.0 + 0.45 * rel)
            self.muscle_force_uN[:, 0] = self.muscle_torque_uNmm[:, 0] / _MUSCLE_LEVER_MM[0]
            self.muscle_force_uN[:, 1] = self.muscle_torque_uNmm[:, 1] / _MUSCLE_LEVER_MM[1]
            self.muscle_force_uN[:, 3] = self.muscle_torque_uNmm[:, 3] / _MUSCLE_LEVER_MM[3]
        else:
            self._cs_stance_reinforce_6.fill(0.0)

        t_m = self.muscle_torque_uNmm
        # Independent actuation of all 42 leg DOFs (7 joints x 6 legs):
        #   - ThC yaw: independent ThC_rem (7) - ThC_prom (6) enables MDN 3D backward walking!
        #     (Softly falls back to coxotrochanteral synergy only if legacy 6-pool input leaves ThC silent.)
        thc_active = (t_m[:, 6] + t_m[:, 7]) > 0.25
        synergy_yaw = (0.72 * t_m[:, 0] + 0.40 * t_m[:, 4]) - (0.78 * t_m[:, 1] + 0.35 * t_m[:, 5])
        neural_thc_yaw = (t_m[:, 7] - t_m[:, 6]) + 0.16 * (t_m[:, 0] - t_m[:, 1])
        tau_thc_yaw = self._retract_yaw_sign * np.where(thc_active, neural_thc_yaw, synergy_yaw)
        tau_thc_pitch = t_m[:, 8]
        tau_thc_roll = self._side_sign * (t_m[:, 9] - t_m[:, 10])
        tau_cxtr = (t_m[:, 0] - t_m[:, 1]) + self._biart_tau_cxtr + 0.85 * self._jump_leg_uN + cs_postural_cxtr
        tau_cxtr_roll = self._side_sign * t_m[:, 11]
        tau_ft = (t_m[:, 2] - t_m[:, 3]) + self._biart_tau_ft - 0.65 * self._jump_leg_uN
        tau_ta = t_m[:, 4] - t_m[:, 5]

        # Strict Seeds et al. (eLife 2014) 5-zone anterior-to-posterior suppression hierarchy
        # + nested 6.2 Hz fast stroke / 0.46 Hz sweep-vs-leg-rub bout CPG (Mueller 2019; Ravbar 2021)
        # + T2 thorax/notum grooming & neural-first DN gating (zero walking MN false positives!)
        groom_ant_dn = float(np.clip(1.0 - math.exp(-self._aux_rates_hz.get("groom_ant", 0.0) / 50.0), 0.0, 1.0))
        groom_post_dn = float(np.clip(1.0 - math.exp(-self._aux_rates_hz.get("groom_post", 0.0) / 50.0), 0.0, 1.0))
        groom_dn = float(np.clip(1.0 - math.exp(-self._aux_rates_hz.get("groom", 0.0) / 60.0), 0.0, 1.0))
        mn_t1_hz = 0.5 * (float(self._leg_mn_rate_hz[0]) + float(self._leg_mn_rate_hz[2]))
        mn_t2_hz = 0.5 * (float(self._leg_mn_rate_hz[1]) + float(self._leg_mn_rate_hz[3]))
        mn_t3_hz = 0.5 * (float(self._leg_mn_rate_hz[4]) + float(self._leg_mn_rate_hz[5]))

        has_dust = float(np.max(self._body_dust_5)) > 0.02
        has_act = float(np.max(self._groom_act_5)) > 0.02
        dn_groom_active = (groom_ant_dn > 0.12) or (groom_post_dn > 0.12) or (groom_dn > 0.15)
        is_bound_neural = bool(
            self._engine is not None
            and self._last_had_spike_stream
            and (groom_ant_dn > 0.12 or groom_post_dn > 0.12)
        )

        if has_dust or has_act or dn_groom_active:
            s_drv = self._body_dust_5.copy()
            if groom_ant_dn > 0.12:
                if s_drv[0] > 0.02 or (s_drv[0] <= 0.02 and s_drv[1] <= 0.02):
                    s_drv[0] = max(s_drv[0], groom_ant_dn)
                if s_drv[1] > 0.02:
                    s_drv[1] = max(s_drv[1], 0.90 * groom_ant_dn)
            elif groom_dn > 0.15 and not has_dust:
                s_drv[0] = max(s_drv[0], 0.65 * groom_dn)
            if groom_post_dn > 0.12:
                post_has_dust = bool(np.any(s_drv[2:5] > 0.02))
                for z_i in (2, 3, 4):
                    if s_drv[z_i] > 0.02 or (not post_has_dust and z_i == 2):
                        s_drv[z_i] = max(s_drv[z_i], groom_post_dn)

            a_g = 1.0 - math.exp(-1.0 / 18.0)
            prev_act = self._groom_act_5.copy()
            for z_i in range(5):
                ant_inh = 16.0 * float(np.sum(np.maximum(0.0, s_drv[:z_i] - 0.04) + 1.5 * prev_act[:z_i]))
                if s_drv[z_i] > 0.03:
                    # Saturating sensory drive stays suprathreshold (>0.40) until dust clears below 0.03,
                    # preventing low-dust deadlock while preserving strict anterior-to-posterior suppression!
                    s_sat = (1.35 * s_drv[z_i]) / (0.08 + s_drv[z_i])
                    tgt_z = s_sat / (1.0 + ant_inh)
                else:
                    tgt_z = 0.0
                self._groom_act_5[z_i] += a_g * (float(np.clip(tgt_z, 0.0, 1.0)) - self._groom_act_5[z_i])

            z_star = -1
            for z_i in range(5):
                if self._groom_act_5[z_i] > 0.22:
                    z_star = z_i
                    break
            self._groom_active_zone = z_star
            self._groom_neural_fraction = 1.0 if is_bound_neural else 0.0

            if z_star >= 0:
                act_z = float(self._groom_act_5[z_star])
                # Nested CPG: 6.2 Hz fast stroke oscillator inside 0.46 Hz slow sweep/leg-rub bout cycle
                self._groom_phase_rad = (self._groom_phase_rad + 2.0 * math.pi * 6.2 * 0.001) % (2.0 * math.pi)
                self._groom_bout_phase_rad = (self._groom_bout_phase_rad + 2.0 * math.pi * 0.46 * 0.001) % (2.0 * math.pi)
                is_sweep = math.sin(self._groom_bout_phase_rad) >= -0.15
                self._groom_bout_mode = "sweep" if is_sweep else "leg_rub"
                sw = math.sin(self._groom_phase_rad)
                rb = math.cos(self._groom_phase_rad)
                in07b_gate = (
                    (0.55 + 0.45 * min(1.0, self._premotor_rates_hz.get("IN07B", 0.0) / 30.0))
                    if is_bound_neural
                    else 1.0
                )

                if z_star in (0, 1):
                    # Anterior eyes/head (0) or antennae (1) -> T1 ([0, 2]); posterior T2+T3 anchor (>= 3 contacts)
                    anchor_w = float(np.clip(act_z * in07b_gate, 0.0, 1.0))
                    tau_cxtr[[1, 3]] += 11.0 * anchor_w
                    tau_cxtr[[4, 5]] += 22.0 * anchor_w
                    self.ltm_activation[[1, 3, 4, 5]] = np.maximum(self.ltm_activation[[1, 3, 4, 5]], 0.72 * anchor_w)
                    if not (is_bound_neural and mn_t1_hz > 12.0):
                        if is_sweep:
                            tau_cxtr[[0, 2]] -= 82.0 * act_z
                            tau_thc_yaw[0] -= 60.0 * act_z
                            tau_thc_yaw[2] += 60.0 * act_z
                            tau_thc_pitch[[0, 2]] += 26.0 * act_z * max(0.0, rb)
                            tau_ft[[0, 2]] += 86.0 * act_z * sw
                        else:
                            # Bilateral T1 tarsal rubbing clears transferred foreleg dust
                            tau_cxtr[[0, 2]] -= 64.0 * act_z
                            tau_thc_yaw[0] -= 72.0 * act_z
                            tau_thc_yaw[2] += 72.0 * act_z
                            tau_ft[0] += 72.0 * act_z * sw
                            tau_ft[2] -= 72.0 * act_z * sw
                            tau_ta[[0, 2]] += 22.0 * act_z * rb
                    v_tip_0 = float(np.linalg.norm(self.data.sensordata[self._tip_vel_adr[0] : self._tip_vel_adr[0] + 3]))
                    v_tip_2 = float(np.linalg.norm(self.data.sensordata[self._tip_vel_adr[2] : self._tip_vel_adr[2] + 3]))
                    v_pair = 0.5 * (abs(float(v_ft[0])) + abs(float(v_ft[2]))) + 0.05 * 0.5 * (v_tip_0 + v_tip_2)
                elif z_star in (2, 3):
                    # Posterior abdomen (2) or wings (3) -> T3 ([4, 5]); anterior T1+T2 anchor (>= 3 contacts)
                    anchor_w = float(np.clip(act_z * in07b_gate, 0.0, 1.0))
                    tau_cxtr[[0, 2]] += 22.0 * anchor_w
                    tau_cxtr[[1, 3]] += 8.0 * anchor_w
                    self.ltm_activation[[0, 1, 2, 3]] = np.maximum(self.ltm_activation[[0, 1, 2, 3]], 0.72 * anchor_w)
                    if not (is_bound_neural and mn_t3_hz > 12.0):
                        if is_sweep:
                            tau_cxtr[[4, 5]] -= 82.0 * act_z
                            tau_thc_yaw[4] += 52.0 * act_z
                            tau_thc_yaw[5] -= 52.0 * act_z
                            tau_thc_pitch[[4, 5]] += 24.0 * act_z * max(0.0, rb)
                            tau_ft[[4, 5]] += 86.0 * act_z * sw
                        else:
                            tau_cxtr[[4, 5]] -= 64.0 * act_z
                            tau_thc_yaw[4] += 66.0 * act_z
                            tau_thc_yaw[5] -= 66.0 * act_z
                            tau_ft[4] += 72.0 * act_z * sw
                            tau_ft[5] -= 72.0 * act_z * sw
                            tau_ta[[4, 5]] += 22.0 * act_z * rb
                    v_tip_4 = float(np.linalg.norm(self.data.sensordata[self._tip_vel_adr[4] : self._tip_vel_adr[4] + 3]))
                    v_tip_5 = float(np.linalg.norm(self.data.sensordata[self._tip_vel_adr[5] : self._tip_vel_adr[5] + 3]))
                    v_pair = 0.5 * (abs(float(v_ft[4])) + abs(float(v_ft[5]))) + 0.05 * 0.5 * (v_tip_4 + v_tip_5)
                else:
                    # Thorax / notum (4) -> T2 ([1, 3]) dorsal sweep + posterior T3 postural assist; T1+T3 anchor (>= 3 contacts)
                    anchor_w = float(np.clip(act_z * in07b_gate, 0.0, 1.0))
                    tau_cxtr[[0, 2]] += 22.0 * anchor_w
                    tau_cxtr[[4, 5]] += 22.0 * anchor_w
                    self.ltm_activation[[0, 2, 4, 5]] = np.maximum(self.ltm_activation[[0, 2, 4, 5]], 0.72 * anchor_w)
                    if not (is_bound_neural and mn_t2_hz > 12.0):
                        if is_sweep:
                            tau_cxtr[[1, 3]] -= 76.0 * act_z
                            tau_thc_yaw[1] -= 36.0 * act_z
                            tau_thc_yaw[3] += 36.0 * act_z
                            tau_thc_pitch[[1, 3]] += 24.0 * act_z * max(0.0, rb)
                            tau_ft[[1, 3]] += 82.0 * act_z * sw
                            tau_ft[[4, 5]] += 4.0 * act_z * sw  # mild posterior T3 thoracic assist while anchored
                        else:
                            tau_cxtr[[1, 3]] -= 62.0 * act_z
                            tau_thc_yaw[1] -= 48.0 * act_z
                            tau_thc_yaw[3] += 48.0 * act_z
                            tau_ft[1] += 70.0 * act_z * sw
                            tau_ft[3] -= 70.0 * act_z * sw
                            tau_ta[[1, 3]] += 20.0 * act_z * rb
                    v_tip_1 = float(np.linalg.norm(self.data.sensordata[self._tip_vel_adr[1] : self._tip_vel_adr[1] + 3]))
                    v_tip_3 = float(np.linalg.norm(self.data.sensordata[self._tip_vel_adr[3] : self._tip_vel_adr[3] + 3]))
                    v_pair = 0.5 * (abs(float(v_ft[1])) + abs(float(v_ft[3]))) + 0.05 * 0.5 * (v_tip_1 + v_tip_3)

                # Strict single-zone dust clearance: ONLY z_star clears, and primarily during sweep bouts!
                if self._body_dust_5[z_star] > 0.0 and is_sweep:
                    if is_bound_neural and ((z_star in (0, 1) and mn_t1_hz > 12.0) or (z_star in (2, 3) and mn_t3_hz > 12.0)):
                        if v_pair > 0.15:
                            self._body_dust_5[z_star] = max(
                                0.0,
                                self._body_dust_5[z_star] - 0.34 * max(0.35, act_z) * min(2.0, v_pair / 3.5) * 0.001,
                            )
                    else:
                        self._body_dust_5[z_star] = max(
                            0.0,
                            self._body_dust_5[z_star] - 0.36 * act_z * min(2.0, 0.50 + v_pair / 3.5) * 0.001,
                        )
            else:
                self._groom_bout_mode = "idle"
        else:
            self._groom_neural_fraction = 0.0
            self._groom_act_5 *= math.exp(-1.0 / 18.0)
            self._groom_active_zone = -1
            self._groom_bout_mode = "idle"

        # Somatotopic single-bristle aimed leg scratching reflex (25 ms causal FIFO; works with body_dust == 0!)
        # Vandervorst & Ghysen (Nature 1980): eye/ant -> ipsi T1, notum -> ipsi T2, wing/abdomen -> ipsi T3
        bm_slot = self.t_ms % 25
        delayed_bm = self._bristle_fifo_25x10[bm_slot].copy()
        self._bristle_fifo_25x10[bm_slot] = self._bristle_drive_10
        leg_bm_in = np.array(
            [
                max(delayed_bm[0], delayed_bm[2]),  # 0: T1_L <- eye_head_L, antenna_L
                delayed_bm[4],                      # 1: T2_L <- notum_L
                max(delayed_bm[1], delayed_bm[3]),  # 2: T1_R <- eye_head_R, antenna_R
                delayed_bm[5],                      # 3: T2_R <- notum_R
                max(delayed_bm[6], delayed_bm[8]),  # 4: T3_L <- wing_margin_L, abdomen_L
                max(delayed_bm[7], delayed_bm[9]),  # 5: T3_R <- wing_margin_R, abdomen_R
            ],
            dtype=np.float64,
        )
        a_scr_r = 1.0 - math.exp(-1.0 / 12.0)
        a_scr_f = 1.0 - math.exp(-1.0 / 140.0)
        self._bristle_scratch_env_6 += np.where(leg_bm_in > self._bristle_scratch_env_6, a_scr_r, a_scr_f) * (
            leg_bm_in - self._bristle_scratch_env_6
        )
        max_scr = float(np.max(self._bristle_scratch_env_6))
        if self._groom_active_zone < 0 and max_scr > 0.05:
            self._groom_phase_rad = (self._groom_phase_rad + 2.0 * math.pi * 6.5 * 0.001) % (2.0 * math.pi)
            sw_bm = math.sin(self._groom_phase_rad)
            rb_bm = math.cos(self._groom_phase_rad)
            yaw_aim = (-52.0, -42.0, +52.0, +42.0, +52.0, -52.0)
            for l_i in range(6):
                env_i = float(self._bristle_scratch_env_6[l_i])
                if env_i > 0.05:
                    eff_i = env_i * (0.30 + 0.70 * env_i)
                    tau_cxtr[l_i] -= 94.0 * eff_i
                    tau_thc_yaw[l_i] += yaw_aim[l_i] * eff_i
                    tau_thc_pitch[l_i] += 28.0 * eff_i * (0.55 + 0.45 * max(0.0, rb_bm))
                    tau_ft[l_i] += 108.0 * eff_i * sw_bm
                else:
                    # Pentapod stance reinforcement on the 5 non-scratching anchor legs
                    tau_cxtr[l_i] += 14.0 * max_scr
                    self.ltm_activation[l_i] = max(self.ltm_activation[l_i], 0.65 * max_scr)

        return tau_thc_yaw, tau_thc_pitch, tau_thc_roll, tau_cxtr, tau_cxtr_roll, tau_ft, tau_ta

    def _apply_passive_cuticular_recoil(self) -> None:
        """Ache & Matheson (2013) cubic cuticular stiffening + viscoelastic resting creep."""
        q_cxtr = self.data.qpos[self._cxtr_q]
        q_ft = self.data.qpos[self._ft_q]
        q_ta = self.data.qpos[self._ta_q]

        kh = _PASSIVE_CUTICLE["kappa_hist"]
        ha = self._hist_alpha
        self.rest_cxtr += ha * ((self._rest0_cxtr + kh * (q_cxtr - self._rest0_cxtr)) - self.rest_cxtr)
        self.rest_ft += ha * ((self._rest0_ft + kh * (q_ft - self._rest0_ft)) - self.rest_ft)
        self.rest_ta += ha * ((self._rest0_ta + kh * (q_ta - self._rest0_ta)) - self.rest_ta)

        d_cxtr = np.clip(q_cxtr - self.rest_cxtr, -0.8, 0.8)
        d_ft = np.clip(q_ft - self.rest_ft, -0.8, 0.8)
        d_ta = np.clip(q_ta - self.rest_ta, -0.8, 0.8)

        tau_nl_cxtr = self._cxtr_k * ((self.rest_cxtr - self._rest0_cxtr) - _PASSIVE_CUTICLE["cxtr_alpha"] * (d_cxtr ** 3))
        tau_nl_ft = self._ft_k * ((self.rest_ft - self._rest0_ft) - _PASSIVE_CUTICLE["ft_alpha"] * (d_ft ** 3))
        tau_nl_ta = self._ta_k * ((self.rest_ta - self._rest0_ta) - _PASSIVE_CUTICLE["ta_alpha"] * (d_ta ** 3))

        self.data.qfrc_applied[:] = 0.0
        self.data.qfrc_applied[self._cxtr_v] = tau_nl_cxtr
        self.data.qfrc_applied[self._ft_v] = tau_nl_ft
        self.data.qfrc_applied[self._ta_v] = tau_nl_ta

        # Outer-12 deg exponential cuticular joint-capsule end-stops across all 42 leg DOFs
        tau_cap = cuticular_capsule_stop_torque(
            self.data.qpos[self._all_42_q],
            self.data.qvel[self._all_42_v],
            self._all_42_qmin,
            self._all_42_qmax,
        )
        self.data.qfrc_applied[self._all_42_v] += tau_cap

        # Weis-Fogh (1960) & Dickinson & Lighton (Science 1995): clutch-engaged pleural wing-hinge resilin elastic recoil
        # stores & returns ~82% of wing stroke/pitch inertial reversal energy!
        res_peak = 0.0
        if not self._wing_is_courtship:
            q_w = self.data.qpos[self._wing_q]
            for s_i in (0, 1):
                drv_s = self._wing_drive_L if s_i == 0 else self._wing_drive_R
                clutch_g = float(np.clip(max(abs(self._ifm_x[s_i]), drv_s) / 0.25, 0.0, 1.0))
                if clutch_g > 0.04 and (abs(self._ifm_x[s_i]) > 0.02 or abs(self._ifm_v[s_i]) > 5.0):
                    off = s_i * 3
                    phi_center = float(np.clip(1.35 + self._wing_steer_off[s_i], 0.55, 1.85))
                    tau_res_phi = -82.0 * clutch_g * (float(q_w[off]) - phi_center)
                    self.data.qfrc_applied[self._wing_v[off]] += tau_res_phi
                    res_peak = max(res_peak, abs(tau_res_phi))
        res_peak = max(res_peak, self._ifm_resilin_peak_sub)
        self._resilin_stroke_torque_peak_uN_mm = max(0.88 * self._resilin_stroke_torque_peak_uN_mm, res_peak)

    def _extract_3d_contacts(self) -> None:
        """Extract exact 3D MuJoCo contact normal & tangential shear forces for all 6 tarsi + labellum."""
        f6 = np.zeros(6, dtype=np.float64)
        tarsal_fn = np.zeros(6, dtype=np.float64)
        tarsal_ft_vec = np.zeros((6, 3), dtype=np.float64)
        tarsal_n_sum = np.zeros((6, 3), dtype=np.float64)
        tarsal_in_con = np.zeros(6, dtype=bool)
        lab_fn = 0.0
        lab_in_con = False

        lab_gid = self._labellum_geom_id
        g2l = self._tarsus_geom_to_leg
        for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            is_lab = (g1 == lab_gid) or (g2 == lab_gid)
            leg_hit = g2l.get(g2, -1)
            sgn = +1.0
            if leg_hit < 0:
                leg_hit = g2l.get(g1, -1)
                sgn = -1.0
            if not is_lab and leg_hit < 0:
                continue

            mujoco.mj_contactForce(self.model, self.data, ci, f6)
            r_c = con.frame.reshape(3, 3)  # row 0: normal (geom1 -> geom2), rows 1..2: tangent basis
            f_world = r_c.T @ f6[:3]       # 3D force exerted BY geom1 ON geom2 (exact uN)
            if is_lab:
                s_lab = +1.0 if g2 == lab_gid else -1.0
                n_hat = s_lab * r_c[0]
                f_sub_on_org = s_lab * f_world
                fn_c = max(0.0, float(np.dot(f_sub_on_org, n_hat)))
                lab_fn += fn_c
                lab_in_con = True
            if leg_hit >= 0:
                n_hat = sgn * r_c[0]
                f_sub_on_org = sgn * f_world
                fn_c = max(0.0, float(np.dot(f_sub_on_org, n_hat)))
                f_foot_on_sub_t = -(f_sub_on_org - fn_c * n_hat)
                tarsal_fn[leg_hit] += fn_c
                tarsal_ft_vec[leg_hit] += f_foot_on_sub_t
                tarsal_n_sum[leg_hit] += n_hat * max(fn_c, 1e-3)
                tarsal_in_con[leg_hit] = True

        lab_touch = max(0.0, float(self.data.sensordata[self._labellum_load_adr]))
        if lab_in_con:
            lab_fn = max(lab_fn, lab_touch)
        elif lab_touch > 0.02:
            lab_fn = lab_touch
            lab_in_con = True

        self.labellum_contact_force_uN = float(lab_fn)
        self.labellum_in_contact = bool(lab_fn > 0.02)
        self.per_contact_gate_phys = float(lab_fn / (0.18 + lab_fn)) if lab_fn > 0.02 else 0.0
        self.food_hardness_eff = (
            float(np.clip(self._food_droplet_hardness * (lab_fn / (0.40 + lab_fn)), 0.0, 1.0))
            if lab_fn > 0.02
            else 0.0
        )

        self.tarsal_normal_forces_uN[:] = tarsal_fn
        self.leg_contact_gates_6[:] = np.where(tarsal_fn > 0.0, tarsal_fn / (0.25 + tarsal_fn), 0.0)
        self._tarsal_ft_vec[:] = tarsal_ft_vec
        self._tarsal_in_contact[:] = tarsal_in_con

        p_th = self.data.xpos[self._thorax_body_id]
        a_ta_lev = (self.activation[:, 5, :] * self._tier_w[None, :]).sum(axis=1)
        qdot_ta = self.data.qvel[self._ta_v]
        for i in range(6):
            n_vec = tarsal_n_sum[i]
            n_norm = float(np.linalg.norm(n_vec))
            n_hat = (n_vec / n_norm) if n_norm > 1e-6 else self._surface_normal
            self._tarsal_n_hat[i] = n_hat

            tip_pos = self.data.geom_xpos[self._tarsus_geom_ids[i]]
            dp = p_th - tip_pos
            v_prox = dp - float(np.dot(dp, n_hat)) * n_hat
            vp_norm = float(np.linalg.norm(v_prox))
            if vp_norm > 1e-6:
                u_prox = v_prox / vp_norm
                f_prox = float(np.dot(tarsal_ft_vec[i], u_prox))
            else:
                f_prox = 0.0
            self.tarsal_shear_prox_uN[i] = f_prox
            if tarsal_in_con[i]:
                self._tarsal_shear_filt[i] += 0.35 * (f_prox - self._tarsal_shear_filt[i])
            else:
                self._tarsal_shear_filt[i] *= 0.85

            tb_pos = self.data.xpos[self._tarsus_body_ids[i]]
            e_ta = tip_pos - tb_pos
            e_norm = float(np.linalg.norm(e_ta))
            if e_norm > 1e-6:
                e_hat = e_ta / e_norm
                # Angle from outward normal (small ~5-20 deg when pad flat/engaged; increases >35 deg during peel!)
                tilt_rad = math.acos(min(1.0, max(0.0, abs(float(np.dot(e_hat, n_hat))))))
            else:
                tilt_rad = 0.0
            phi_peel_rad = tilt_rad + 0.45 * float(a_ta_lev[i]) + 0.08 * max(0.0, -float(qdot_ta[i]))
            self.tarsal_peel_angle_deg[i] = math.degrees(phi_peel_rad)

    def _apply_tarsal_adhesion(self) -> None:
        """Apply directional proximal-shear & Kendall peel-off LTM pulvilli adhesion + TTMn takeoff impulse."""
        self.data.xfrc_applied[:] = 0.0
        self.ltm_adhesion_uN.fill(0.0)
        if self.mode != "mujoco_terrain":
            return

        # 1. TTMn mesothoracic takeoff ground-reaction impulse when standing/near substrate
        if self.jump_force_uN > 1.0:
            z_th = float(self.data.xpos[self._thorax_body_id, 2])
            if z_th < 1.65 or float(self.ground_forces_uN.sum()) > 0.15:
                r_th = self.data.xmat[self._thorax_body_id].reshape(3, 3)
                # T2 jump launches upward (+Z) and slightly forward (+X, ~68 deg takeoff angle; Card & Dickinson 2008)
                f_jmp = self.jump_force_uN * (0.92 * self._surface_normal + 0.38 * r_th[:, 0])
                self.data.xfrc_applied[self._thorax_body_id, 0:3] += f_jmp
                self.tarsal_detachment_mode = ["air"] * 6
                return  # TTMn jump detaches tarsal pads cleanly for takeoff!

        if self.adhesion_max_uN <= 0.0:
            self.tarsal_detachment_mode = ["air"] * 6
            return

        # Niederegger & Gorb (2003); Labonte & Federle (PNAS 2016):
        # Directional proximal-shear engagement & Kendall critical peel-off detachment law!
        a_ta_lev = (self.activation[:, 5, :] * self._tier_w[None, :]).sum(axis=1)
        phi_c_rad = math.radians(38.0)
        modes: list[str] = ["air"] * 6
        leg_mass_g = FLY_MASS_TARGET_MG * 1e-3 / 6.0

        for i in range(6):
            n_hat = self._tarsal_n_hat[i]
            # Ceiling hanging load along outward normal (+n_hat when inverted 180 deg)
            f_hang = max(0.0, float(np.dot(leg_mass_g * self.model.opt.gravity, n_hat)))
            tip_z = float(self.data.geom_xpos[self._tarsus_geom_ids[i], 2])
            in_phys_contact = bool(self._tarsal_in_contact[i] or (self.tarsal_normal_forces_uN[i] > 0.05))
            # Allow sub-180um proximity engagement only when actually hanging (ceiling) or in physical contact
            near_substrate = in_phys_contact or (f_hang > 0.10 and tip_z < 0.18)
            if not near_substrate:
                modes[i] = "air"
                continue

            a_ltm = float(np.clip(self.ltm_activation[i], 0.0, 1.0))
            f_prox_inst = float(self.tarsal_shear_prox_uN[i])
            f_prox = min(f_prox_inst, float(self._tarsal_shear_filt[i])) if self._tarsal_shear_filt[i] < -0.5 else f_prox_inst
            f_prox_eff = f_prox + 3.2 * a_ltm + 0.50 * f_hang

            if f_prox >= -0.5:
                pos_s = max(0.0, f_prox_eff)
                g_shear = 0.28 + 0.72 * (pos_s / (1.5 + pos_s))
            else:
                # Distal push (Ti_ext) buckles tenent spatulae -> steep detachment collapse!
                g_shear = 0.22 * math.exp((f_prox + 0.5) / 0.55)

            phi_peel_rad = math.radians(float(self.tarsal_peel_angle_deg[i]))
            g_peel = (1.0 / (1.0 + math.exp((phi_peel_rad - phi_c_rad) / 0.14))) * (1.0 - 0.80 * float(a_ta_lev[i]))

            if a_ltm <= 0.02:
                f_adh = 0.0
            else:
                f_adh = self.adhesion_max_uN * a_ltm * g_shear * g_peel

            self.ltm_adhesion_uN[i] = f_adh
            if f_adh > 0.05:
                self.data.xfrc_applied[self._tarsus_body_ids[i], 0:3] += -f_adh * n_hat

            if g_peel < 0.35 or float(a_ta_lev[i]) > 0.35:
                modes[i] = "peel_release"
            elif f_prox < -0.5:
                modes[i] = "distal_push_release"
            elif f_adh > 0.5:
                modes[i] = "pull_locked"
            else:
                modes[i] = "distal_push_release" if f_prox < 0.0 else "peel_release"
        self.tarsal_detachment_mode = modes

    # -----------------------------------------------------------------------
    # 15-DOF Organ Biomechanics, 0.05 ms Machin-Pringle dSA Flight & Unsteady 6-DOF Aero
    # -----------------------------------------------------------------------

    def _extract_organ_rates_1ms(self, spikes_1d: np.ndarray) -> None:
        """Decode 42 MaleCNS non-leg motor/gaze/aMN/song pools through causal 5 ms efferent FIFO."""
        slot = self.t_ms % NMJ_DELAY_MS
        delayed_hz = self._org_delay[slot].copy()

        n = spikes_1d.size
        if n > 0 and self._org_flat_idx.size > 0:
            idx = self._org_flat_idx
            dst = self._org_flat_dst
            if idx.max() >= n:
                mask = idx < n
                idx = idx[mask]
                dst = dst[mask]
            if idx.size > 0:
                cnts = np.bincount(dst, weights=spikes_1d[idx], minlength=_N_ORG_POOLS)
                self._org_delay[slot] = (cnts / self._org_pool_sizes) * 1000.0
            else:
                self._org_delay[slot].fill(0.0)
        else:
            self._org_delay[slot].fill(0.0)

        alpha_org = 1.0 - math.exp(-1.0 / 12.0)
        self._org_rates_hz += alpha_org * (delayed_hz - self._org_rates_hz)

        # Track optional untyped right aMN fallback cell without diluting typed bilateral aMN abductor symmetry
        if n > 0 and self._amn_extra_R_idx.size > 0:
            v_ex = self._amn_extra_R_idx[self._amn_extra_R_idx < n]
            ex_hz = (float(np.sum(spikes_1d[v_ex])) / v_ex.size) * 1000.0 if v_ex.size > 0 else 0.0
        else:
            ex_hz = 0.0
        self._amn_extra_R_rate_hz += alpha_org * (ex_hz - self._amn_extra_R_rate_hz)

        # Asynchronous IFM [Ca2+]_ifm kinetics (tau ~ 140 ms; Gordon & Dickinson PNAS 2006):
        # Troponin Ca2+ occupancy saturates cleanly near ~0.78-0.82 across 5-20 Hz tonic DLMn/DVMn firing!
        alpha_ifm = 1.0 - math.exp(-1.0 / 140.0)
        self._ifm_ca_rate_hz[0] += alpha_ifm * (max(delayed_hz[4], 0.35 * delayed_hz[8]) - self._ifm_ca_rate_hz[0])
        self._ifm_ca_rate_hz[1] += alpha_ifm * (max(delayed_hz[5], 0.35 * delayed_hz[9]) - self._ifm_ca_rate_hz[1])
        for s_i in (0, 1):
            rhz = self._ifm_ca_rate_hz[s_i]
            self._ifm_ca[s_i] = 0.816 * (rhz * rhz) / (rhz * rhz + 1.6 * 1.6) if rhz > 0.1 else 0.0

        r = self._org_rates_hz
        _n = lambda val, sc: (1.0 - math.exp(-val / sc)) if val > 0.0 else 0.0
        a_lptc_L, a_lptc_R = _n(r[2], 80.0), _n(r[3], 80.0)
        a_nyL, a_nyR = _n(r[26], 60.0), _n(r[27], 60.0)
        a_nrL, a_nrR = _n(r[28], 60.0), _n(r[29], 60.0)
        a_npU, a_npD = _n(r[30], 60.0), _n(r[31], 60.0)
        a_gyL, a_gyR = _n(r[32], 60.0), _n(r[33], 60.0)
        a_grL, a_grR = _n(r[34], 60.0), _n(r[35], 60.0)

        # Signed 18-MN wing sclerite steering map (Melis & Dickinson Nature 2024; Whitehead Science 2022)
        a_posL, a_posR = _n(r[6], 35.0), _n(r[7], 35.0)     # b1, b2, iii1 (+amp, +forward stroke offset)
        a_wdL, a_wdR = _n(r[8], 40.0), _n(r[9], 40.0)       # DN_wing / DNg02 throttle
        a_negL, a_negR = _n(r[18], 35.0), _n(r[19], 35.0)   # i1, i2, b3 (-amp inside-turn brake!)
        a_pitL, a_pitR = _n(r[20], 35.0), _n(r[21], 35.0)   # hg1-4, iii3 (pitch/AoA & longitudinal CoP)
        a_frqL, a_frqR = _n(r[22], 40.0), _n(r[23], 40.0)   # ps1-2, tp1-2, tpn (box stiffness / frequency)

        # Fast <4 ms haltere Coriolis yaw counter-brake during high-rate yaw saccades (>6 rad/s; Dickinson 1999) + 3D efference copy!
        oh_yaw = float(np.clip(self._haltere_omega_hat[2], -30.0, 30.0))
        halt_yaw_brake = 0.004 * oh_yaw if abs(oh_yaw) > 6.0 else 0.0
        self._wing_steer_amp[0] = 0.26 * a_posL + 0.18 * a_wdL - 0.38 * a_negL + halt_yaw_brake
        self._wing_steer_amp[1] = 0.26 * a_posR + 0.18 * a_wdR - 0.38 * a_negR - halt_yaw_brake
        self._wing_steer_off[0] = 0.22 * a_posL - 0.20 * a_negL + 0.15 * a_pitL
        self._wing_steer_off[1] = 0.22 * a_posR - 0.20 * a_negR + 0.15 * a_pitR
        self._wing_steer_pit[0] = 0.28 * a_pitL - 0.10 * a_negL
        self._wing_steer_pit[1] = 0.28 * a_pitR - 0.10 * a_negR
        self._wing_steer_phasic[0] = 0.28 * a_posL
        self._wing_steer_phasic[1] = 0.28 * a_posR
        self._wing_a_neg[0] = a_negL
        self._wing_a_neg[1] = a_negR
        self._wing_a_frq[0] = a_frqL
        self._wing_a_frq[1] = a_frqR
        self._wing_box_stiff[0] = 1.0 + 0.28 * a_frqL
        self._wing_box_stiff[1] = 1.0 + 0.28 * a_frqR

        steer_asym = (a_posL - a_negL) - (a_posR - a_negR)
        pitch_cmd = (a_pitL + a_pitR) - 0.5 * (a_negL + a_negR)
        self._saccade_omega_ec[0] = 5.0 * steer_asym
        self._saccade_omega_ec[1] = 3.5 * pitch_cmd
        self._saccade_omega_ec[2] = -18.0 * steer_asym

        # Spike-driven male courtship pulse & sine song envelopes (ZERO hardcoded `t_ms % 35`!)
        for s_i, p_idx, s_idx in ((0, 10, 24), (1, 11, 25)):
            p_in = min(1.0, delayed_hz[p_idx] / 120.0)
            self._song_pulse_env[s_i] = max(
                self._song_pulse_env[s_i] * math.exp(-1.0 / 8.5),
                self._song_pulse_env[s_i] + (1.0 - math.exp(-1.0 / 2.2)) * (p_in - self._song_pulse_env[s_i]),
            )
            s_in = _n(r[s_idx], 30.0)
            self._song_sine_env[s_i] += (1.0 - math.exp(-1.0 / 14.0)) * (s_in - self._song_sine_env[s_i])

        a_hL, a_hR = _n(r[12], 50.0), _n(r[13], 50.0)
        a_pr = _n(r[14], 42.0)
        a_ph = _n(max(r[14], r[15]), 42.0)
        a_abL, a_abR = _n(r[16], 50.0), _n(r[17], 50.0)

        # 1. Segregated 3-axis Neck MN + Gaze DN/LPTC/OCG torques (µN*mm; signed yaw, pitch, roll)
        self._neck_mn_tau[0] = 28.0 * (a_nyL - a_nyR) + 10.0 * (a_gyL - a_gyR) + 6.0 * (a_lptc_L - a_lptc_R)
        self._neck_mn_tau[1] = 22.0 * (a_npD - a_npU)
        self._neck_mn_tau[2] = 24.0 * (a_nrR - a_nrL) + 10.0 * (a_grR - a_grL)

        # 1b. Zero-DOF active antennal scape-pedicel ODE (slow 85 ms wind/visual abductors vs fast 12 ms adductors)
        r_abd_L = float(r[36])
        r_abd_R = max(float(r[37]), self._amn_extra_R_rate_hz)
        r_add_L = float(r[38])
        r_add_R = float(r[39])
        a_abd = np.array([_n(r_abd_L, 45.0), _n(r_abd_R, 45.0)], dtype=np.float64)
        a_add = np.array([_n(r_add_L, 45.0), _n(r_add_R, 45.0)], dtype=np.float64)
        a_slow = 1.0 - math.exp(-1.0 / _ANT_TAU_SLOW_MS)
        a_fast = 1.0 - math.exp(-1.0 / _ANT_TAU_FAST_MS)
        self._ant_theta_slow += a_slow * (_ANT_SLOW_MAX_RAD * a_abd - self._ant_theta_slow)
        self._ant_theta_fast += a_fast * (-_ANT_FAST_MAX_RAD * a_add - self._ant_theta_fast)
        self._ant_angles_rad[:] = np.clip(self._ant_theta_slow + self._ant_theta_fast, -_ANT_MAX_RAD, _ANT_MAX_RAD)

        # 2. Flight vs neural courtship mode detection
        caL = max(self._ifm_ca[0], a_wdL)
        caR = max(self._ifm_ca[1], a_wdR)
        songL = max(self._song_pulse_env[0], self._song_sine_env[0])
        songR = max(self._song_pulse_env[1], self._song_sine_env[1])
        self._wing_drive_L = float(np.clip(max(caL, songL), 0.0, 1.0))
        self._wing_drive_R = float(np.clip(max(caR, songR), 0.0, 1.0))
        bilateral_flight = (max(self._ifm_ca[0], self._ifm_ca[1]) > 0.12) or (min(a_wdL, a_wdR) > 0.25)
        self._wing_is_courtship = (not bilateral_flight) and (max(songL, songR) > 0.04)

        # 3. Haltere oscillation amplitude (gated on live hDVM/hi1/hi2 when engine bound; 0.55 rad unbound for gyro tests)
        if self._engine is None:
            flight_act = max(self._wing_drive_L, self._wing_drive_R, a_hL, a_hR)
            self._haltere_amp_rad = 0.55 + 0.55 * flight_act
        else:
            self._haltere_amp_rad = (
                0.15
                + 0.40 * max(a_hL, a_hR)
                + 0.55 * max(self._wing_drive_L, self._wing_drive_R)
            )

        # 4. Proboscis target unfolding angles
        self._prob_tgt_rad[0] = a_pr * math.radians(74.0)
        self._prob_tgt_rad[1] = a_ph * math.radians(88.0)

        # 5. Male abdomen pitch & yaw counter-balance (gated on MNad & flight pitch synergy when bound)
        court_flex = max(songL, songR)
        abd_sym = 0.5 * (a_abL + a_abR)
        if self._engine is None:
            flight_trim = 8.0 if self.aero_lift_uN > 2.0 else 0.0
            self._abd_tau[0] = -55.0 * (abd_sym + 0.70 * court_flex) + flight_trim
            self._abd_tau[1] = 35.0 * (a_abL - a_abR) - 6.0 * float(np.clip(self._turn_filt, -3.0, 3.0))
        else:
            neural_pitch_trim = 10.0 * (0.5 * (a_pitL + a_pitR)) + 4.0 * max(self._ifm_ca[0], self._ifm_ca[1]) * abd_sym
            self._abd_tau[0] = -55.0 * (abd_sym + 0.70 * court_flex) + neural_pitch_trim
            self._abd_tau[1] = 35.0 * (a_abL - a_abR) + 12.0 * steer_asym

    def _compute_haltere_coriolis_and_gyro(self, dt_s: float) -> None:
        """Compute exact 3D Coriolis force F_cor = -2 m_knob (Omega_th x v_haltere) and hCS gyro estimate."""
        adr = self._thorax_angvel_adr
        sd = self.data.sensordata
        owx = float(sd[adr])
        owy = float(sd[adr + 1])
        owz = float(sd[adr + 2])
        a_gyro = 1.0 - math.exp(-dt_s / 0.004)

        if abs(owx) < 1e-9 and abs(owy) < 1e-9 and abs(owz) < 1e-9:
            self.haltere_coriolis_LR_uN.fill(0.0)
            self.haltere_coriolis_uN.fill(0.0)
            self._haltere_omega_hat *= (1.0 - a_gyro)
            return

        # Rotate world angular velocity into thorax body frame: omega_body = R_th^T @ omega_world
        xm = self.data.xmat[self._thorax_body_id]
        obx = float(xm[0]) * owx + float(xm[3]) * owy + float(xm[6]) * owz
        oby = float(xm[1]) * owx + float(xm[4]) * owy + float(xm[7]) * owz
        obz = float(xm[2]) * owx + float(xm[5]) * owy + float(xm[8]) * owz

        q_hL = float(self.data.qpos[self._haltere_q[0]])
        q_hR = float(self.data.qpos[self._haltere_q[1]])
        v_hL = float(self.data.qvel[self._haltere_v[0]])
        v_hR = float(self.data.qvel[self._haltere_v[1]])

        # Haltere knob velocities in thorax local frame (mm/s); u_L=(-0.5,+0.866,0), u_R=(-0.5,-0.866,0)
        cL, sL = math.cos(q_hL), math.sin(q_hL)
        cR, sR = math.cos(q_hR), math.sin(q_hR)
        rk_vL = _HALTERE_KNOB_R_MM * v_hL
        rk_vR = _HALTERE_KNOB_R_MM * v_hR
        u_x = -0.5
        u_y = 0.8660254037844386
        vLx = rk_vL * (-sL * u_x)
        vLy = rk_vL * (-sL * u_y)
        vLz = rk_vL * cL
        vRx = rk_vR * (-sR * u_x)
        vRy = rk_vR * (sR * u_y)
        vRz = rk_vR * cR

        # Exact 3D Coriolis forces F_cor = -2 * m_knob * (omega_body x v) in µN
        c_fac = -2.0 * _HALTERE_KNOB_MASS_G
        fLx = c_fac * (oby * vLz - obz * vLy)
        fLy = c_fac * (obz * vLx - obx * vLz)
        fLz = c_fac * (obx * vLy - oby * vLx)
        fRx = c_fac * (oby * vRz - obz * vRy)
        fRy = c_fac * (obz * vRx - obx * vRz)
        fRz = c_fac * (obx * vRy - oby * vRx)

        self.haltere_coriolis_LR_uN[0, 0] = fLx
        self.haltere_coriolis_LR_uN[0, 1] = fLy
        self.haltere_coriolis_LR_uN[0, 2] = fLz
        self.haltere_coriolis_LR_uN[1, 0] = fRx
        self.haltere_coriolis_LR_uN[1, 1] = fRy
        self.haltere_coriolis_LR_uN[1, 2] = fRz
        self.haltere_coriolis_uN[0] = fLx + fRx
        self.haltere_coriolis_uN[1] = fLy + fRy
        self.haltere_coriolis_uN[2] = fLz + fRz

        # Synchronous phase demodulation strictly from (F_cor_L, F_cor_R, v_L, v_R) via analytic 3x3 solve:
        #   (v_L x F_cor_L + v_R x F_cor_R) / (-2 m_k) = [ (|v_L|^2 + |v_R|^2) I - v_L v_L^T - v_R v_R^T ] Omega
        v_sq = vLx * vLx + vLy * vLy + vLz * vLz + vRx * vRx + vRy * vRy + vRz * vRz
        if v_sq > 1.0:
            inv_c = 1.0 / c_fac
            bx = ((vLy * fLz - vLz * fLy) + (vRy * fRz - vRz * fRy)) * inv_c
            by = ((vLz * fLx - vLx * fLz) + (vRz * fRx - vRx * fRz)) * inv_c
            bz = ((vLx * fLy - vLy * fLx) + (vRx * fRy - vRy * fRx)) * inv_c

            d_reg = v_sq + max(10.0, 0.04 * v_sq)
            a00 = d_reg - vLx * vLx - vRx * vRx
            a11 = d_reg - vLy * vLy - vRy * vRy
            a22 = d_reg - vLz * vLz - vRz * vRz
            a01 = -(vLx * vLy + vRx * vRy)
            a02 = -(vLx * vLz + vRx * vRz)
            a12 = -(vLy * vLz + vRy * vRz)

            c00 = a11 * a22 - a12 * a12
            c01 = a02 * a12 - a01 * a22
            c02 = a01 * a12 - a02 * a11
            c11 = a00 * a22 - a02 * a02
            c12 = a01 * a02 - a00 * a12
            c22 = a00 * a11 - a01 * a01
            det = a00 * c00 + a01 * c01 + a02 * c02
            if abs(det) > 1e-12:
                inv_det = 1.0 / det
                ox = max(-40.0, min(40.0, (c00 * bx + c01 * by + c02 * bz) * inv_det))
                oy = max(-40.0, min(40.0, (c01 * bx + c11 * by + c12 * bz) * inv_det))
                oz = max(-40.0, min(40.0, (c02 * bx + c12 * by + c22 * bz) * inv_det))
            else:
                ox = oy = oz = 0.0
        else:
            ox = oy = oz = 0.0

        self._haltere_omega_hat[0] += a_gyro * (ox - self._haltere_omega_hat[0])
        self._haltere_omega_hat[1] += a_gyro * (oy - self._haltere_omega_hat[1])
        self._haltere_omega_hat[2] += a_gyro * (oz - self._haltere_omega_hat[2])

    def _step_gaze_stabilization_1ms(self) -> None:
        """Advance Nyquist-stable 2-loop 3-axis gaze controller (5 ms haltere FF, 5 ms ocelli, 15 ms optomotor)."""
        r_th = self.data.xmat[self._thorax_body_id].reshape(3, 3)
        r_head = self.data.xmat[self._organ_body_ids["head"]].reshape(3, 3)
        self._head_world_rotmat = r_head.copy()

        adr = self._thorax_angvel_adr
        w_world = self.data.sensordata[adr : adr + 3]
        w_body = r_th.T @ w_world
        # Axis order: [0=yaw (Z), 1=pitch (Y), 2=roll (X)] matching _neck_q / _neck_v / _act_neck
        omega_body_ypr = np.array([float(w_body[2]), float(w_body[1]), float(w_body[0])], dtype=np.float64)
        qdot_neck_ypr = self.data.qvel[self._neck_v].astype(np.float64, copy=False)
        omega_ret_ypr = omega_body_ypr + qdot_neck_ypr

        # World zenith [0, 0, 1] in head frame is row 2 of R_head_world
        z_head = r_head[2, :]
        pitch_w = math.atan2(-float(z_head[0]), float(z_head[2]))
        roll_w = math.atan2(float(z_head[1]), float(z_head[2]))
        th_oc_ypr = np.array([0.0, pitch_w, roll_w], dtype=np.float64)

        oh_ypr = np.array(
            [float(self._haltere_omega_hat[2]), float(self._haltere_omega_hat[1]), float(self._haltere_omega_hat[0])],
            dtype=np.float64,
        )

        # Causal ring-buffer FIFOs: 5 ms haltere & ocellar latency, 15 ms visual optomotor latency
        slot5 = self.t_ms % 5
        slot15 = self.t_ms % 15
        oh_del = self._gaze_fifo_halt[slot5].copy()
        oc_del = self._gaze_fifo_oc[slot5].copy()
        vis_del = self._gaze_fifo_vis[slot15].copy()
        self._gaze_fifo_halt[slot5] = oh_ypr
        self._gaze_fifo_oc[slot5] = th_oc_ypr
        self._gaze_fifo_vis[slot15] = omega_ret_ypr

        # 1. Fast 5 ms haltere inverse-dynamics feedforward (zero DC drift, open-loop stable)
        self._gaze_halt_th_hat = math.exp(-1.0 / 120.0) * self._gaze_halt_th_hat + oh_del * 1e-3
        if self.enable_gaze_haltere:
            self._gaze_tau_halt[:] = -_GAZE_HALT_GAIN * (
                _GAZE_K_NECK * self._gaze_halt_th_hat + _GAZE_B_NECK * oh_del
            )
        else:
            self._gaze_tau_halt.fill(0.0)

        # 2. Fast 5 ms world-frame ocellar horizon reflex (roll & pitch only)
        a_oc = 1.0 - math.exp(-1.0 / 2.5)
        self._gaze_oc_lp += a_oc * (oc_del - self._gaze_oc_lp)
        if self.enable_gaze_ocelli:
            self._gaze_tau_oc[:] = -_GAZE_K_OC * self._gaze_oc_lp
        else:
            self._gaze_tau_oc.fill(0.0)

        # 3. 15 ms visual optomotor leaky gaze-hold (K_vis_v = 0.25 < b_neck = 0.85 -> >60 deg phase margin)
        a_vis = 1.0 - math.exp(-1.0 / 6.0)
        self._gaze_vis_lp += a_vis * (vis_del - self._gaze_vis_lp)
        self._gaze_vis_int = math.exp(-1.0 / 240.0) * self._gaze_vis_int + self._gaze_vis_lp * 1e-3
        if self.enable_gaze_optomotor:
            self._gaze_tau_vis[:] = -(_GAZE_K_VIS_I * self._gaze_vis_int + _GAZE_K_VIS_V * self._gaze_vis_lp)
        else:
            self._gaze_tau_vis.fill(0.0)

        self._gaze_tau_total[:] = np.clip(
            self._gaze_tau_halt + self._gaze_tau_oc + self._gaze_tau_vis,
            -80.0,
            80.0,
        )

        # Running 200 ms RMS retinal slip reduction telemetry per axis
        a_rms = 1.0 - math.exp(-1.0 / 200.0)
        self._gaze_body_sq += a_rms * (omega_body_ypr * omega_body_ypr - self._gaze_body_sq)
        self._gaze_ret_sq += a_rms * (omega_ret_ypr * omega_ret_ypr - self._gaze_ret_sq)
        for ax_i in range(3):
            if self._gaze_body_sq[ax_i] > 1e-4:
                red = 1.0 - math.sqrt(max(0.0, self._gaze_ret_sq[ax_i]) / self._gaze_body_sq[ax_i])
                self._gaze_slip_reduction_3axis[ax_i] = float(np.clip(red, -1.0, 1.0))
            else:
                self._gaze_slip_reduction_3axis[ax_i] = 0.0

    def _compute_wing_aerodynamics(self) -> tuple[float, float]:
        """Finalize 1 ms unsteady LEV/Kramer/wake-capture/clap-and-fling/ground-effect aero telemetry."""
        if self._aero_1ms_steps > 0:
            inv_n = 1.0 / float(self._aero_1ms_steps)
            acc = self._aero_1ms_acc
            self.aero_lift_uN = float(acc[0] * inv_n)
            self.aero_lift_trans_uN = float(acc[1] * inv_n)
            self.aero_lift_rot_uN = float(acc[2] * inv_n)
            self.aero_lift_wc_uN = float(acc[3] * inv_n)
            self.aero_thrust_uN = float(acc[4] * inv_n)
            self.aero_side_force_uN = float(acc[5] * inv_n)
            self.aero_roll_torque_uN_mm = float(acc[6] * inv_n)
            self.aero_pitch_torque_uN_mm = float(acc[7] * inv_n)
            self.aero_yaw_torque_uN_mm = float(acc[8] * inv_n)
            self.aero_ground_effect_factor = float(acc[9] * inv_n)
            p_aero_mean = float(acc[10] * inv_n)
            p_flight_mean = float(acc[11] * inv_n)
            wcs_l = float(acc[12] * inv_n)
            wcs_r = float(acc[13] * inv_n)
            self.aero_lift_cf_uN = float(acc[14] * inv_n)
            self.wing_dorsal_gap_min_deg = float(self._aero_1ms_cf_gap_min)
            self.clap_fling_active = bool(
                self.enable_clap_and_fling and (self.aero_lift_cf_uN > 0.05 or self.wing_dorsal_gap_min_deg < 22.0)
            )

            self._aero_drag_power_uW = p_aero_mean
            self._aero_mech_power_uW = p_aero_mean
            self._flight_power_uW = 0.75 * self._flight_power_uW + 0.25 * p_flight_mean
            self._o2_metabolic_flight_power_uW = self._flight_power_uW / 0.105

            for s_i in (0, 1):
                if self._aero_1ms_aoa_den[s_i] > 1e-6:
                    self._wing_aoa_mid_deg[s_i] = float(self._aero_1ms_aoa_num[s_i] / self._aero_1ms_aoa_den[s_i])
            return wcs_l, wcs_r

        # Quiescent or courtship-song fallback (no 20 kHz flight integration ran this ms)
        q_w = self.data.qpos[self._wing_q]
        v_w = self.data.qvel[self._wing_v]
        half_rho_s = 0.5 * _RHO_AIR_G_MM3 * _WING_AREA_MM2
        strain_lr = [0.0, 0.0]
        for s_i in (0, 1):
            off = s_i * 3
            u_t = _WING_R2_MM * math.hypot(float(v_w[off]), float(v_w[off + 1]))
            if u_t > 5.0:
                strain_lr[s_i] = half_rho_s * (u_t * u_t) * 1.4
        self.aero_lift_uN = 0.0
        self.aero_lift_trans_uN = 0.0
        self.aero_lift_rot_uN = 0.0
        self.aero_lift_wc_uN = 0.0
        self.aero_lift_cf_uN = 0.0
        self.wing_dorsal_gap_min_deg = 180.0
        self.clap_fling_active = False
        self.aero_thrust_uN = 0.0
        self.aero_side_force_uN = 0.0
        self.aero_yaw_torque_uN_mm = 0.0
        self.aero_pitch_torque_uN_mm = 0.0
        self.aero_roll_torque_uN_mm = 0.0
        self._aero_drag_power_uW = 0.0
        self._aero_mech_power_uW = 0.0
        self._flight_power_uW *= 0.80
        self._o2_metabolic_flight_power_uW = self._flight_power_uW / 0.105
        return strain_lr[0], strain_lr[1]

    def _apply_aerodynamic_wrench(self) -> None:
        """Apply unsteady 6-DOF CoM-trimmed aerodynamic wrench + physical flapping counter-torque damping."""
        if self.mode != "mujoco_terrain":
            return
        if (
            abs(self._aero_body_wrench[2]) <= 1e-4
            and abs(self._aero_body_wrench[3]) <= 1e-4
            and abs(self._aero_body_wrench[4]) <= 1e-4
            and abs(self._aero_body_wrench[5]) <= 1e-4
        ):
            return
        r_th = self.data.xmat[self._thorax_body_id].reshape(3, 3)

        # Physical Hedrick/Cheng (2009/2010) Flapping Counter-Torque (FCT) aerodynamic rotational & body drag
        u_scale = min(1.5, self._ifm_u_mean_sub / 1500.0)
        f_body = self._aero_body_wrench[0:3].copy()
        t_body = self._aero_body_wrench[3:6].copy()
        if u_scale > 0.05:
            sd = self.data.sensordata
            v_w = sd[self._thorax_linvel_adr : self._thorax_linvel_adr + 3]
            w_w = sd[self._thorax_angvel_adr : self._thorax_angvel_adr + 3]
            v_b = r_th.T @ v_w
            w_b = r_th.T @ w_w
            # Body + wing translational air drag (uN/(mm/s)) applied at whole-body CoM + FCT rotational damping
            com_w_d = self.data.subtree_com[self._thorax_body_id] - self.data.xpos[self._thorax_body_id]
            com_l_d = r_th.T @ com_w_d
            dfx = -0.008 * u_scale * float(v_b[0])
            dfy = -0.008 * u_scale * float(v_b[1])
            dfz = -0.006 * u_scale * float(v_b[2])
            f_body[0] += dfx
            f_body[1] += dfy
            f_body[2] += dfz
            t_body[1] += float(com_l_d[2]) * dfx - float(com_l_d[0]) * dfz
            t_body[0] -= 0.035 * u_scale * float(w_b[0])
            t_body[1] -= 0.075 * u_scale * float(w_b[1])
            t_body[2] -= 0.035 * u_scale * float(w_b[2])

        f_world = np.clip(r_th @ f_body, -45.0, 45.0)
        t_world = np.clip(r_th @ t_body, -45.0, 45.0)
        self.data.xfrc_applied[self._thorax_body_id, 0:3] += f_world
        self.data.xfrc_applied[self._thorax_body_id, 3:6] += t_world

    def _step_machin_pringle_ifm_substep(self, dt_s: float) -> None:
        """Advance coupled 20 kHz Machin-Pringle dSA resonator, 2nd-order passive resilin pitch ODE & 4-mech aero."""
        n_ifm = max(1, int(round(dt_s / 0.00005)))
        dt_ifm = dt_s / float(n_ifm)
        tau_dsa = 0.00080  # 0.80 ms myosin stretch-activation delay (Machin & Pringle 1959)
        a_dsa = dt_ifm / tau_dsa
        # Harmonic-balance corrected thoracic structural frequency (167.5 Hz + dSA in-phase stiffness -> 200.1 Hz!)
        omega_struct_sq = (2.0 * math.pi * 167.5) ** 2
        g_dsa = 1.12e6
        k_coup = 8.5e4
        c_lin = 160.0
        c_quad = 0.163

        # Near-ground Cheeseman-Bennett / Wieselsberger takeoff lift boost G(z) for z < 2R = 4.70 mm
        z_th = float(self.data.xpos[self._thorax_body_id, 2])
        two_r = 2.0 * _WING_SPAN_MM
        if z_th >= two_r:
            g_z = 1.0
        else:
            z_eff = max(0.42 * _WING_SPAN_MM, z_th)
            cb = 1.0 / max(0.05, 1.0 - (_WING_SPAN_MM / (4.0 * z_eff)) ** 2) - 1.0
            taper = 0.25 + 0.375 * (1.0 + math.cos(math.pi * (z_eff - 0.42 * _WING_SPAN_MM) / (1.58 * _WING_SPAN_MM)))
            g_z = 1.0 + min(0.28, 0.72 * cb * taper)

        deg72 = math.radians(7.2)
        deg982 = math.radians(9.82)
        half_rho_s = 0.5 * _RHO_AIR_G_MM3 * _WING_AREA_MM2
        rot_pref = 0.42 * _WING_C_ROT * _RHO_AIR_G_MM3 * (_WING_CHORD_MM ** 2) * (_WING_SPAN_MM ** 2)
        rot_drag_c = 0.25 * _RHO_AIR_G_MM3 * (_WING_CHORD_MM ** 4) * _WING_SPAN_MM
        th_lim = math.radians(78.0)
        dev_rest = math.radians(5.0)
        sin_tilt = math.sin(_WING_STROKE_TILT_RAD)
        a_gamma = dt_ifm / 0.00055
        inv_i_th = 1.0 / _WING_I_THETA_EFF
        # Live whole-body CoM offset in thorax frame (exact longitudinal pitch trim during hover)
        r_th_cur = self.data.xmat[self._thorax_body_id].reshape(3, 3)
        com_w_cur = self.data.subtree_com[self._thorax_body_id] - self.data.xpos[self._thorax_body_id]
        com_loc_cur = r_th_cur.T @ com_w_cur
        x_com_th = float(com_loc_cur[0])
        z_com_th = float(com_loc_cur[2])

        sub_wrench = np.zeros(6, dtype=np.float64)
        sub_res_peak = 0.0
        sub_u_sum = 0.0
        ca_0 = max(self._ifm_ca[0], 0.78 * (1.0 - math.exp(-self._org_rates_hz[8] / 40.0)))
        ca_1 = max(self._ifm_ca[1], 0.78 * (1.0 - math.exp(-self._org_rates_hz[9] / 40.0)))
        ca_pair = (ca_0, ca_1)

        flight_active_any = (not self._wing_is_courtship) and (
            max(ca_0, ca_1) > 0.04
            or max(abs(self._ifm_x[0]), abs(self._ifm_x[1])) > 1e-3
            or max(abs(self._ifm_v[0]), abs(self._ifm_v[1])) > 2.0
        )
        if not flight_active_any:
            self._aero_body_wrench.fill(0.0)
            self._ifm_resilin_peak_sub = 0.0
            self._ifm_u_mean_sub = 0.0
            self._wing_theta *= math.exp(-dt_s / 0.004)
            self._wing_theta_dot *= math.exp(-dt_s / 0.002)
            self._wing_gamma *= math.exp(-dt_s / 0.002)
            self._wing_gamma_rev *= math.exp(-dt_s / 0.002)
            self._cf_gamma *= math.exp(-dt_s / 0.00110)
            self._cf_prox_peak = 0.0
            self._cf_latched.fill(0.0)
            self.aero_ground_effect_factor = g_z
            return

        cf_decay = math.exp(-dt_ifm / 0.00110)
        cf_kj_pref = _RHO_AIR_G_MM3 * (0.75 * _WING_SPAN_MM)
        half_pi = 0.5 * math.pi
        use_cf = self.enable_clap_and_fling

        for _ in range(n_ifm):
            self._ifm_sim_t_s += dt_ifm
            x_diff = self._ifm_x[1] - self._ifm_x[0]
            w_omega = max(600.0, 2.0 * math.pi * self._wing_freq_hz)

            fz_s = fl_s = fr_s = fw_s = fcf_s = fx_s = fy_s = tx_s = ty_s = tz_s = 0.0
            pa_s = pin_s = 0.0
            wcs_s0 = wcs_s1 = 0.0
            u_pair = 0.0

            # Pass 1: advance bilateral Machin-Pringle dSA stroke kinematics so both wings share synchronous dorsal gap
            wing_kin: list[tuple[float, float, float, float, float, float, float, float, float]] = []
            for s_i in (0, 1):
                ca_g = ca_pair[s_i]
                x = self._ifm_x[s_i]
                v = self._ifm_v[s_i]
                if ca_g > 0.04 and abs(x) + abs(v) * 1e-3 < 1e-4:
                    v += 180.0
                self._ifm_u_dlm[s_i] += a_dsa * (max(0.0, -x) - self._ifm_u_dlm[s_i])
                self._ifm_u_dvm[s_i] += a_dsa * (max(0.0, x) - self._ifm_u_dvm[s_i])

                k_sq = omega_struct_sq * self._wing_box_stiff[s_i]
                f_dsa = ca_g * g_dsa * (self._ifm_u_dlm[s_i] - self._ifm_u_dvm[s_i])
                f_coup = k_coup * (x_diff if s_i == 0 else -x_diff)
                f_damp = (c_lin + c_quad * abs(v)) * v
                acc = f_dsa + f_coup - k_sq * x - f_damp
                v_new = v + dt_ifm * acc
                x_new = max(-1.45, min(1.45, x + dt_ifm * v_new))
                if x <= 0.0 and x_new > 0.0 and ca_g > 0.04:
                    prev_t = self._ifm_zero_cross_t_s[s_i]
                    if prev_t > 0.0:
                        period = self._ifm_sim_t_s - prev_t
                        if 0.0025 < period < 0.010:
                            self._wing_freq_hz = 0.8 * self._wing_freq_hz + 0.2 * (1.0 / period)
                    self._ifm_zero_cross_t_s[s_i] = self._ifm_sim_t_s
                self._ifm_v[s_i] = v_new
                self._ifm_x[s_i] = x_new

                # Stroke & figure-8 deviation kinematics (upper clip 1.48 rad -> 169.6 deg maximal escape clap-and-fling)
                amp_phi = float(np.clip(1.225 + self._wing_steer_amp[s_i], 0.30, 1.48))
                phi_center = float(np.clip(1.35 + self._wing_steer_off[s_i], 0.55, 1.85))
                phi = phi_center + amp_phi * x_new
                phi_dot = amp_phi * v_new
                phi_ddot = amp_phi * acc

                c_est = max(-1.2, min(1.2, v_new / w_omega))
                amp_dev = 0.16 * (amp_phi / 1.225)
                dev = dev_rest + 0.08 * self._wing_steer_amp[s_i] + amp_dev * (2.0 * x_new * c_est)
                dev_dot = 2.0 * amp_dev * w_omega * (c_est * c_est - x_new * x_new)
                self._wing_phi_cur[s_i] = phi
                self._wing_phi_dot_cur[s_i] = phi_dot
                self._wing_dev_cur[s_i] = dev
                self._wing_dev_dot_cur[s_i] = dev_dot

                # Pleural resilin stroke elastic recoil peak (82.0 uN*mm/rad)
                drv_s = self._wing_drive_L if s_i == 0 else self._wing_drive_R
                clutch_g = min(1.0, max(0.0, max(abs(x_new), drv_s) / 0.25))
                sub_res_peak = max(sub_res_peak, 82.0 * clutch_g * abs(phi - phi_center))
                wing_kin.append((x_new, amp_phi, phi_center, phi, phi_dot, phi_ddot, dev, dev_dot, acc))

            # Bilateral Weis-Fogh dorsal gap & smoothstep proximity gate (22 deg -> 10 deg; exact 0.0 at 140 deg hover!)
            phi_tilde_L = max(-half_pi, min(half_pi, -wing_kin[0][1] * wing_kin[0][0]))
            phi_tilde_R = max(-half_pi, min(half_pi, -wing_kin[1][1] * wing_kin[1][0]))
            dorsal_gap_rad = max(0.0, math.pi - (phi_tilde_L + phi_tilde_R))
            dorsal_gap_deg = math.degrees(dorsal_gap_rad)
            if dorsal_gap_deg < self._aero_1ms_cf_gap_min:
                self._aero_1ms_cf_gap_min = dorsal_gap_deg

            if use_cf and dorsal_gap_deg < 22.0:
                u_cf = max(0.0, min(1.0, (22.0 - dorsal_gap_deg) / 12.0))
                p_cf = u_cf * u_cf * (3.0 - 2.0 * u_cf)
                if p_cf > self._cf_prox_peak:
                    self._cf_prox_peak = p_cf
            else:
                p_cf = 0.0

            # Clear dorsal proximity peak once both wings pass ventral midstroke
            if wing_kin[0][0] > 0.20 and wing_kin[1][0] > 0.20:
                self._cf_prox_peak = 0.0

            # Pass 2: unsteady LEV, Kramer, wake-capture, Weis-Fogh clap-and-fling & passive torsional pitch ODE
            for s_i, side_sign in ((0, +1.0), (1, -1.0)):
                x_new, amp_phi, phi_center, phi, phi_dot, phi_ddot, dev, dev_dot, _acc = wing_kin[s_i]
                self._cf_gamma[s_i] *= cf_decay

                # Stroke reversal tracking for Wagner starting vortex, wake-capture & Weis-Fogh fling latch
                sgn_phi = 1.0 if phi_dot >= 0.0 else -1.0
                th = self._wing_theta[s_i]
                th_dot = self._wing_theta_dot[s_i]
                if sgn_phi != self._prev_phi_sign[s_i] and (abs(x_new) > 0.10 or abs(phi_ddot) > 1e4):
                    self._wing_rev_phi[s_i] = phi
                    self._wing_gamma_rev[s_i] = self._wing_gamma[s_i]
                    self._wing_t_rev_s[s_i] = 0.0
                    self._wing_rev_pitch_deg[s_i] = math.degrees(sgn_phi * th)
                    self._prev_phi_sign[s_i] = sgn_phi
                    if use_cf and sgn_phi > 0.0 and x_new < 0.0 and self._cf_prox_peak > 0.0:
                        # Dorsal reversal fling-vortex circulation latch (gamma_cf = 1.32, tau = 1.10 ms)
                        self._cf_gamma[s_i] = 1.32 * self._cf_prox_peak * _WING_CHORD_MM * (_WING_R2_MM * w_omega * amp_phi)
                        self._cf_latched[s_i] = self._cf_prox_peak
                    elif sgn_phi < 0.0 and x_new > 0.0:
                        # Ventral reversal clears downstroke fling latch
                        self._cf_latched[s_i] = 0.0
                        self._cf_gamma[s_i] = 0.0

                # Signed geometric angle of attack alpha_eff in [0.02, pi - 0.02]
                alpha_eff = min(math.pi - 0.02, max(0.02, 0.5 * math.pi - sgn_phi * th))
                alpha_tilde = min(alpha_eff, math.pi - alpha_eff)
                sigma_alpha = 1.0 if alpha_eff <= 0.5 * math.pi else -1.0

                # 1. LEV delayed stall + Wagner starting vortex (suppressed during dorsal fling) + near-ground G(z)
                wag_scale = (1.0 - 0.85 * self._cf_latched[s_i]) if (use_cf and sgn_phi > 0.0) else 1.0
                wagner = 1.0 - 0.22 * wag_scale * math.exp(-abs(phi - self._wing_rev_phi[s_i]) / 0.28)
                cl_raw = 0.225 + 1.58 * math.sin(2.13 * alpha_tilde - deg72)
                cl = sigma_alpha * cl_raw * wagner * g_z
                cd = max(0.05, 1.92 - 1.55 * math.cos(2.04 * alpha_tilde - deg982)) * (1.0 + 0.12 * (g_z - 1.0))

                u_t = _WING_R2_MM * math.hypot(phi_dot, dev_dot)
                u_pair += 0.5 * u_t
                q_dyn = half_rho_s * (u_t * u_t)
                f_l_tr = q_dyn * cl
                f_d_tr = q_dyn * cd

                # 1b. Weis-Fogh Kutta-Joukowski fling lift (downstroke) & dorsal clap-squeeze impulse (upstroke)
                if use_cf:
                    if sgn_phi > 0.0 and self._cf_gamma[s_i] > 1e-9:
                        f_l_cf = cf_kj_pref * u_t * self._cf_gamma[s_i] * math.sin(alpha_tilde) * g_z
                    elif sgn_phi < 0.0 and p_cf > 0.0:
                        f_l_cf = 0.16 * p_cf * max(0.0, f_l_tr)
                    else:
                        f_l_cf = 0.0
                    if f_l_cf > 0.0:
                        f_d_tr += 0.32 * f_l_cf
                else:
                    f_l_cf = 0.0

                # 2. Bound LEV circulation & Dickinson (1999) wake-capture impulse at reversals
                self._wing_gamma[s_i] += a_gamma * (0.5 * u_t * _WING_CHORD_MM * max(0.0, cl_raw) - self._wing_gamma[s_i])
                self._wing_t_rev_s[s_i] += dt_ifm
                t_rev = self._wing_t_rev_s[s_i]
                v_wake = 0.45 * self._wing_gamma_rev[s_i] / _WING_CHORD_MM
                e_wc = math.exp(-t_rev / 0.00075) * (1.0 - math.exp(-t_rev / 0.00010))
                f_l_wc = 3.2 * half_rho_s * v_wake * (v_wake + 0.65 * u_t) * math.sin(2.0 * sgn_phi * th) * e_wc * g_z

                # 3. Sane & Dickinson (2002) Kramer rotational circulation (C_rot = pi/2)
                omega_rot = -sgn_phi * th_dot
                f_l_rot = rot_pref * abs(phi_dot) * omega_rot * math.cos(th)

                # 4. 2nd-order passive torsional resilin wing pitch ODE (Beatus & Cohen 2015; Bergou 2010)
                f_n = f_l_tr * math.cos(alpha_eff) + f_d_tr * math.sin(alpha_eff)
                d_cop = (0.15 + 0.25 * math.sin(alpha_eff)) * _WING_CHORD_MM
                tau_aero_cop = sgn_phi * f_n * d_cop - rot_drag_c * abs(th_dot) * th_dot
                tau_inertial = (
                    _WING_I_PHI_THETA_EFF * phi_ddot * math.cos(th)
                    + _WING_I_THETA_WING * (phi_dot * phi_dot) * math.sin(th) * math.cos(th)
                )
                theta_active = (
                    self._wing_steer_pit[s_i]
                    + (self._wing_steer_phasic[s_i] + self._wing_hinge_phasic_adv) * (-x_new)
                )
                k_res = (
                    _WING_K_RESILIN_BASE
                    * (1.0 + 0.35 * self._wing_a_frq[s_i] - 0.25 * self._wing_a_neg[s_i])
                    * self._wing_hinge_k_scale
                )
                c_th = (
                    _WING_C_THETA_BASE
                    * (1.0 + 0.40 * self._wing_a_neg[s_i])
                    * self._wing_hinge_c_scale
                )
                dth = th - theta_active
                tau_spring = k_res * dth + 0.50 * k_res * (dth * dth * dth)
                th_ddot = (tau_aero_cop + tau_inertial - tau_spring - c_th * th_dot) * inv_i_th
                th_dot_new = th_dot + dt_ifm * th_ddot
                th_new = th + dt_ifm * th_dot_new
                if th_new > th_lim:
                    th_new = th_lim
                    if th_dot_new > 0.0:
                        th_dot_new = 0.0
                elif th_new < -th_lim:
                    th_new = -th_lim
                    if th_dot_new < 0.0:
                        th_dot_new = 0.0
                self._wing_theta[s_i] = th_new
                self._wing_theta_dot[s_i] = th_dot_new

                # Midstroke speed-weighted AoA accumulator (u_t^4 emphasizes midstroke aerodynamic peak)
                u2 = u_t * u_t
                w_aoa = u2 * u2
                self._aero_1ms_aoa_num[s_i] += w_aoa * math.degrees(alpha_eff)
                self._aero_1ms_aoa_den[s_i] += w_aoa

                # CoM-trimmed 6-DOF aerodynamic wrench (uN, uN*mm)
                f_z = f_l_tr + f_l_rot + f_l_wc + f_l_cf
                f_x = max(0.0, f_z) * (sin_tilt + 0.35 * self._wing_steer_off[s_i]) + 0.08 * f_d_tr * math.sin(max(0.0, phi))
                f_y = -side_sign * max(0.0, f_z) * math.sin(dev - dev_rest) * 0.35

                # Exact odd-symmetric phasic x_cp sweep centered on live whole-body CoM (zero secular hover flip!)
                x_cp = x_com_th + _WING_RCP_MM * (
                    -0.38 * math.sin(phi_center) * math.sin(phi - phi_center)
                    + 0.65 * self._wing_steer_off[s_i]
                    + 0.45 * self._wing_steer_pit[s_i]
                )
                y_cp = side_sign * (0.26 + _WING_RCP_MM * math.sin(max(0.0, phi)))

                tau_x = y_cp * f_z
                tau_y = -x_cp * f_z + z_com_th * f_x
                tau_z = -y_cp * f_x - side_sign * sgn_phi * f_d_tr * _WING_RCP_MM * 0.25

                fz_s += f_z
                fl_s += f_l_tr
                fr_s += f_l_rot
                fw_s += f_l_wc
                fcf_s += f_l_cf
                fx_s += f_x
                fy_s += f_y
                tx_s += tau_x
                ty_s += tau_y
                tz_s += tau_z

                # Exact 3rd-moment blade-element aerodynamic mechanical power & 18% residual non-resilin inertial work
                u_r3 = _WING_R3_MM * abs(phi_dot)
                pa_s += half_rho_s * cd * (u_r3 * u_r3 * u_r3) * 1e-3
                pin_s += 0.18 * max(0.0, _WING_I_PHI * phi_ddot * phi_dot) * 1e-3
                if s_i == 0:
                    wcs_s0 = abs(f_z) + f_d_tr
                else:
                    wcs_s1 = abs(f_z) + f_d_tr

            # Excess Rankine-Froude induced + basal IFM overhead (preserves ~24.7 uW flight_power_uW -> ~235 uW O2 metabolic)
            fz_pos = max(0.0, fz_s)
            p_ind_ex = 0.15 * fz_pos * math.sqrt(fz_pos / (2.0 * _RHO_AIR_G_MM3 * 13.53)) * 1e-3 if fz_pos > 1e-3 else 0.0
            p_flight_eff = 1.18 * pa_s + p_ind_ex + pin_s + 3.8 * max(ca_0, ca_1)

            sub_wrench[0] += fx_s
            sub_wrench[1] += fy_s
            sub_wrench[2] += fz_s
            sub_wrench[3] += tx_s
            sub_wrench[4] += ty_s
            sub_wrench[5] += tz_s
            sub_u_sum += u_pair

            self._aero_1ms_steps += 1
            acc_1 = self._aero_1ms_acc
            acc_1[0] += fz_s
            acc_1[1] += fl_s
            acc_1[2] += fr_s
            acc_1[3] += fw_s
            acc_1[4] += fx_s
            acc_1[5] += fy_s
            acc_1[6] += tx_s
            acc_1[7] += ty_s
            acc_1[8] += tz_s
            acc_1[9] += g_z
            acc_1[10] += pa_s
            acc_1[11] += p_flight_eff
            acc_1[12] += wcs_s0
            acc_1[13] += wcs_s1
            acc_1[14] += fcf_s

        inv_sub = 1.0 / float(n_ifm)
        self._aero_body_wrench[:] = sub_wrench * inv_sub
        self._ifm_resilin_peak_sub = sub_res_peak
        self._ifm_u_mean_sub = sub_u_sum * inv_sub

    def _drive_organ_actuators_substep(self, dt_s: float) -> None:
        """Drive all 15 non-leg organ actuators via 20 kHz coupled dSA + passive torsional wing pitch & song."""
        self._step_machin_pringle_ifm_substep(dt_s)

        flight_on = (not self._wing_is_courtship) and max(abs(self._ifm_x[0]), abs(self._ifm_x[1])) > 0.03
        if flight_on:
            # Anti-phase haltere entrainment through metathoracic scutellar linkage
            x_mean = 0.5 * (self._ifm_x[0] + self._ifm_x[1])
            v_mean = 0.5 * (self._ifm_v[0] + self._ifm_v[1])
            h_omega = 2.0 * math.pi * self._wing_freq_hz
            qh_tgt = -self._haltere_amp_rad * float(np.clip(x_mean, -1.0, 1.0))
            vh_tgt = -self._haltere_amp_rad * float(np.clip(v_mean, -1600.0, 1600.0))
        else:
            h_omega = 2.0 * math.pi * 195.0
            self._haltere_phase_rad = (self._haltere_phase_rad + h_omega * dt_s) % (2.0 * math.pi)
            qh_tgt = self._haltere_amp_rad * math.sin(self._haltere_phase_rad)
            vh_tgt = self._haltere_amp_rad * h_omega * math.cos(self._haltere_phase_rad)

        # 2. Vibrating halteres
        ah_ff = -1.5e-5 * (h_omega * h_omega) * qh_tgt
        q_hL, q_hR = float(self.data.qpos[self._haltere_q[0]]), float(self.data.qpos[self._haltere_q[1]])
        v_hL, v_hR = float(self.data.qvel[self._haltere_v[0]]), float(self.data.qvel[self._haltere_v[1]])
        self.data.ctrl[self._act_haltere[0]] = ah_ff + 15.0 * (qh_tgt - q_hL) + 0.018 * (vh_tgt - v_hL)
        self.data.ctrl[self._act_haltere[1]] = ah_ff + 15.0 * (qh_tgt - q_hR) + 0.018 * (vh_tgt - v_hR)

        # 3. 3-DOF Head & Neck: segregated 44-Neck_MN neural drive + 2-loop 3-axis gaze stabilization
        self.data.ctrl[self._act_neck[0]] = float(np.clip(self._neck_mn_tau[0] + self._gaze_tau_total[0], -80.0, 80.0))
        self.data.ctrl[self._act_neck[1]] = float(np.clip(self._neck_mn_tau[1] + self._gaze_tau_total[1], -80.0, 80.0))
        self.data.ctrl[self._act_neck[2]] = float(np.clip(self._neck_mn_tau[2] + self._gaze_tau_total[2], -80.0, 80.0))

        # 4. 2 x 3-DOF Wings (mirror 20 kHz passive torsional pitch + dSA stroke, OR spike-driven courtship song)
        dev_rest = math.radians(5.0)
        q_w = self.data.qpos[self._wing_q]
        v_w = self.data.qvel[self._wing_v]
        w_omega = 2.0 * math.pi * self._wing_freq_hz

        for s_i in (0, 1):
            off = s_i * 3
            p_env = self._song_pulse_env[s_i]
            s_env = self._song_sine_env[s_i]
            song_drv = max(p_env, s_env)
            if self._wing_is_courtship and song_drv > 0.02:
                song_freq = 185.0 if p_env >= s_env else 150.0
                s_omega = 2.0 * math.pi * song_freq
                self._song_phase_rad[s_i] = (self._song_phase_rad[s_i] + s_omega * dt_s) % (2.0 * math.pi)
                x_n = math.sin(self._song_phase_rad[s_i])
                v_n = s_omega * math.cos(self._song_phase_rad[s_i])
                c_est = math.cos(self._song_phase_rad[s_i])
                center = 1.25 * song_drv
                amp_phi = 0.32 * p_env + 0.16 * s_env
                amp_dev = 0.08 * song_drv
                dev_off = 0.14 * song_drv
                amp_pit = 0.50 * song_drv
                phi_osc = amp_phi * x_n
                phi_tgt = center + phi_osc
                v_phi_tgt = amp_phi * v_n
                a_phi_ff = -6.7e-5 * (s_omega * s_omega) * phi_osc
                dev_osc = amp_dev * (2.0 * x_n * c_est)
                dev_tgt = dev_rest + dev_off + dev_osc
                v_dev_tgt = 2.0 * amp_dev * s_omega * (c_est * c_est - x_n * x_n)
                a_dev_ff = -5.5e-5 * (4.0 * s_omega * s_omega) * dev_osc
                pit_tgt = amp_pit * c_est
                v_pit_tgt = -amp_pit * s_omega * x_n
                a_pit_ff = -3.8e-5 * (s_omega * s_omega) * pit_tgt
                self.data.ctrl[self._act_wing[off]] = (
                    a_phi_ff + 2.0 * phi_tgt + 0.030 * v_phi_tgt
                    + 50.0 * (phi_tgt - float(q_w[off])) + 0.055 * (v_phi_tgt - float(v_w[off]))
                )
                self.data.ctrl[self._act_wing[off + 1]] = (
                    a_dev_ff + 3.0 * (dev_tgt - dev_rest) + 0.030 * v_dev_tgt
                    + 32.0 * (dev_tgt - float(q_w[off + 1])) + 0.040 * (v_dev_tgt - float(v_w[off + 1]))
                )
                self.data.ctrl[self._act_wing[off + 2]] = (
                    a_pit_ff + 1.8 * pit_tgt + 0.020 * v_pit_tgt
                    + 28.0 * (pit_tgt - float(q_w[off + 2])) + 0.030 * (v_pit_tgt - float(v_w[off + 2]))
                )
            elif abs(self._ifm_x[s_i]) > 0.02 or abs(self._ifm_v[s_i]) > 5.0:
                center = float(np.clip(1.35 + self._wing_steer_off[s_i], 0.55, 1.85))
                phi_tgt = float(self._wing_phi_cur[s_i])
                v_phi_tgt = float(self._wing_phi_dot_cur[s_i])
                dev_tgt = float(self._wing_dev_cur[s_i])
                v_dev_tgt = float(self._wing_dev_dot_cur[s_i])
                pit_tgt = float(self._wing_theta[s_i])
                v_pit_tgt = float(self._wing_theta_dot[s_i])
                om_eff = max(600.0, w_omega)
                a_phi_ff = -6.7e-5 * (om_eff * om_eff) * (phi_tgt - center)
                a_dev_ff = -5.5e-5 * (4.0 * om_eff * om_eff) * (dev_tgt - dev_rest)
                drv_s = self._wing_drive_L if s_i == 0 else self._wing_drive_R
                clutch_g = float(np.clip(max(abs(self._ifm_x[s_i]), drv_s) / 0.25, 0.0, 1.0))
                tau_res_comp_phi = -82.0 * clutch_g * (float(q_w[off]) - center) if clutch_g > 0.04 else 0.0
                self.data.ctrl[self._act_wing[off]] = (
                    (a_phi_ff - tau_res_comp_phi) + 2.0 * phi_tgt + 0.030 * v_phi_tgt
                    + 50.0 * (phi_tgt - float(q_w[off])) + 0.055 * (v_phi_tgt - float(v_w[off]))
                )
                self.data.ctrl[self._act_wing[off + 1]] = (
                    a_dev_ff + 3.0 * (dev_tgt - dev_rest) + 0.030 * v_dev_tgt
                    + 32.0 * (dev_tgt - float(q_w[off + 1])) + 0.040 * (v_dev_tgt - float(v_w[off + 1]))
                )
                # Mirror 20 kHz passively integrated torsional resilin wing pitch onto MuJoCo visual/wCS hinge
                self.data.ctrl[self._act_wing[off + 2]] = (
                    1.8 * pit_tgt + 0.020 * v_pit_tgt
                    + 32.0 * (pit_tgt - float(q_w[off + 2])) + 0.030 * (v_pit_tgt - float(v_w[off + 2]))
                )
            else:
                self.data.ctrl[self._act_wing[off]] = 0.0
                self.data.ctrl[self._act_wing[off + 1]] = 0.0
                self.data.ctrl[self._act_wing[off + 2]] = 0.0

        # 5. 2-DOF Feeding Proboscis (rostrum + haustellum)
        q_pr, q_ph = float(self.data.qpos[self._prob_q[0]]), float(self.data.qpos[self._prob_q[1]])
        v_pr, v_ph = float(self.data.qvel[self._prob_v[0]]), float(self.data.qvel[self._prob_v[1]])
        t_pr, t_ph = float(self._prob_tgt_rad[0]), float(self._prob_tgt_rad[1])
        self.data.ctrl[self._act_prob[0]] = (2.5 * t_pr + 10.0 * (t_pr - q_pr) - 0.12 * v_pr) if t_pr > 1e-4 else 0.0
        self.data.ctrl[self._act_prob[1]] = (1.8 * t_ph + 10.0 * (t_ph - q_ph) - 0.10 * v_ph) if t_ph > 1e-4 else 0.0

        # 6. 2-DOF Male Abdomen (pitch + yaw)
        self.data.ctrl[self._act_abd[0]] = self._abd_tau[0]
        self.data.ctrl[self._act_abd[1]] = self._abd_tau[1]

    def _sense_organs_1ms(self, wcs_strain_L: float, wcs_strain_R: float) -> None:
        """Compute 6-ch non-leg organ mechanosensory conductances (PO neck, wCS wing, directional hCS haltere)."""
        q_ny, q_np, q_nr = (
            float(self.data.qpos[self._neck_q[0]]),
            float(self.data.qpos[self._neck_q[1]]),
            float(self.data.qpos[self._neck_q[2]]),
        )
        v_n_mag = (
            abs(float(self.data.qvel[self._neck_v[0]]))
            + abs(float(self.data.qvel[self._neck_v[1]]))
            + abs(float(self.data.qvel[self._neck_v[2]]))
        )
        def_L = max(0.0, q_ny) + 0.5 * max(0.0, -q_nr) + 0.5 * abs(q_np) + 0.08 * v_n_mag
        def_R = max(0.0, -q_ny) + 0.5 * max(0.0, q_nr) + 0.5 * abs(q_np) + 0.08 * v_n_mag
        self.organ_g_mech_6[0] = 1.90 * (def_L / (0.25 + def_L))
        self.organ_g_mech_6[1] = 1.90 * (def_R / (0.25 + def_R))

        v_w = self.data.qvel[self._wing_v]
        a_w = (v_w - self._prev_wing_v) * 1000.0
        self._prev_wing_v[:] = v_w
        sw_L = wcs_strain_L / 3.0 + abs(float(a_w[0])) / 1.5e6
        sw_R = wcs_strain_R / 3.0 + abs(float(a_w[3])) / 1.5e6
        self.organ_g_mech_6[2] = 2.00 * (sw_L / (0.50 + sw_L))
        self.organ_g_mech_6[3] = 2.00 * (sw_R / (0.50 + sw_R))

        # Directional Haltere Campaniform Sensilla (hCS) encoding signed yaw/roll Coriolis asymmetry for neural gaze!
        f_cL = float(np.linalg.norm(self.haltere_coriolis_LR_uN[0]))
        f_cR = float(np.linalg.norm(self.haltere_coriolis_LR_uN[1]))
        oh = self._haltere_omega_hat
        dir_L = max(0.0, -oh[2]) * 0.35 + max(0.0, oh[0]) * 0.25
        dir_R = max(0.0, oh[2]) * 0.35 + max(0.0, -oh[0]) * 0.25
        sh_L = f_cL / 0.0015 + dir_L + 0.05 * min(1.0, abs(float(self.data.qvel[self._haltere_v[0]])) / 500.0)
        sh_R = f_cR / 0.0015 + dir_R + 0.05 * min(1.0, abs(float(self.data.qvel[self._haltere_v[1]])) / 500.0)
        self.organ_g_mech_6[4] = 2.20 * (sh_L / (0.60 + sh_L))
        self.organ_g_mech_6[5] = 2.20 * (sh_R / (0.60 + sh_R))

        q_w = self.data.qpos[self._wing_q]
        for s_i in range(2):
            q_str = max(0.0, float(q_w[s_i * 3]))
            v_str = abs(float(v_w[s_i * 3]))
            raw_env = float(np.clip(q_str / 1.30 + 0.15 * min(1.0, v_str / 450.0), 0.0, 1.0))
            tau_w = 12.0 if raw_env > self._wing_env[s_i] else 22.0
            self._wing_env[s_i] += (1.0 - math.exp(-1.0 / tau_w)) * (raw_env - self._wing_env[s_i])

    # -----------------------------------------------------------------------
    # 10-Channel Closed-Loop NOMPC/Piezo Proprioception
    # -----------------------------------------------------------------------

    def _sense_1ms(self, refresh_contacts: bool = True) -> None:
        """Compute 10-channel biophysical NOMPC/Piezo receptor conductances (nS) and 3D contact gates."""
        if refresh_contacts:
            self._extract_3d_contacts()
        q_thc_p = self.data.qpos[self._thc_pitch_q]
        q_thc_y = self.data.qpos[self._thc_yaw_q]
        q_cxtr = self.data.qpos[self._cxtr_q]
        q_ft = self.data.qpos[self._ft_q]
        qdot_ft = self.data.qvel[self._ft_v]
        qddot_ft = (qdot_ft - self._prev_ft_qdot) * 1000.0
        self._prev_ft_qdot[:] = qdot_ft

        forces_uN = np.maximum(0.0, self.data.sensordata[self._load_adr])
        self.ground_forces_uN[:] = forces_uN

        # 100-400 Hz Club FeCO vibration modal oscillators (zero deadzone down to sub-0.01 µN ripples!)
        self._vib_z *= self._vib_step_z[None, :]
        raw_df = forces_uN - self._prev_forces_uN
        amp_v = np.minimum(1.2, np.abs(raw_df) / 18.0)
        self._vib_z += amp_v[:, None] * np.array([[0.85, 0.95, 0.75]], dtype=np.float64)
        self.club_vibration_env[:] = (np.abs(self._vib_z) * _VIB_MODES_WEIGHT[None, :]).sum(axis=1)

        inst_dfdt = raw_df * 1000.0
        self._prev_forces_uN[:] = forces_uN
        a_df = 1.0 - math.exp(-1.0 / 3.0)
        self._dfdt_uN_s += a_df * (inst_dfdt - self._dfdt_uN_s)

        # True internal FTi angle (90 deg neutral; <90 flexed; >90 extended)
        theta_fti_deg = 90.0 - np.degrees(q_ft)
        self.fti_angle_deg[:] = theta_fti_deg

        # Rate-independent mechanical backlash Claw hysteresis (Mamiya et al. Neuron 2018; zero static time decay!)
        dtheta = theta_fti_deg - self._prev_theta_fti_deg
        self._prev_theta_fti_deg[:] = theta_fti_deg
        self._claw_hyst_deg[:] = np.clip(self._claw_hyst_deg - 1.4 * dtheta, -6.5, 6.5)
        theta_eff = theta_fti_deg - self._claw_hyst_deg

        g = self.g_mech_6x10

        # Ch 0: claw_flex (SNpp50)
        g[:, 0] = 1.48 / (1.0 + np.exp((theta_eff - 76.5) / 14.5))
        # Ch 1: claw_ext (SNpp51)
        g[:, 1] = 1.48 / (1.0 + np.exp((103.5 - theta_eff) / 14.5))
        # Ch 2 & 3: hook_flex / hook_ext — Dallmann et al. (Nature 2025) selective reafference cancellation:
        #   - Bound CNS engine: unattenuated Hook enters CNS; central IN09A axo-axonic shunt cancels it!
        #   - Unbound standalone port: peripheral (1 + 4.5 * _active_*_ec) fallback spares Claw Ch 0/1!
        v_flx = np.maximum(0.0, qdot_ft) ** 1.2
        v_ext = np.maximum(0.0, -qdot_ft) ** 1.2
        if self._engine is None:
            g[:, 2] = (1.85 * (v_flx / (3.2 ** 1.2 + v_flx))) / (1.0 + 4.5 * np.clip(self._active_flex_ec, 0.0, 1.5))
            g[:, 3] = (1.85 * (v_ext / (3.2 ** 1.2 + v_ext))) / (1.0 + 4.5 * np.clip(self._active_ext_ec, 0.0, 1.5))
        else:
            g[:, 2] = 1.85 * (v_flx / (3.2 ** 1.2 + v_flx))
            g[:, 3] = 1.85 * (v_ext / (3.2 ** 1.2 + v_ext))
        # Ch 4: club (100-400 Hz vibration + bidirectional joint movement)
        club_in = np.abs(qdot_ft) / 6.0 + np.abs(qddot_ft) / 300.0 + 1.35 * self.club_vibration_env
        club_p = club_in ** 1.1
        g[:, 4] = 2.20 * (club_p / (0.45 ** 1.1 + club_p))
        # Ch 5: hp_cx (coxal hair-plate limit)
        thc_deg = np.degrees(q_thc_p) + 0.5 * np.abs(np.degrees(q_thc_y))
        g[:, 5] = 1.75 / (1.0 + np.exp(-(thc_deg - 22.0) / 4.5))
        # Ch 6: hp_tr (SNpp52 trochanteral hair-plate limit -> fires during upward swing levation, -cxtr_deg > 20 deg!)
        cxtr_deg = np.degrees(q_cxtr - self._rest0_cxtr)
        g[:, 6] = 1.75 / (1.0 + np.exp(-(-cxtr_deg - 20.0) / 5.0))
        # Ch 7: cs_load — 3-segment leg Campaniform Sensilla (TrCS, fCS, tiCS) matched to 0.820 mg stance loads
        # + Dallmann et al. (2017) unloading-rate transient u_ul (K_cs = 2.8 uN -> ~55-115 Hz tripod, <3 Hz air)
        self._cs_peak_force_6 = np.maximum(forces_uN, self._cs_peak_force_6 * math.exp(-1.0 / 120.0))
        neg_dfdt = np.maximum(0.0, -self._dfdt_uN_s)
        self._cs_max_unload_rate_6 = np.maximum(
            15.0,
            np.maximum(neg_dfdt, self._cs_max_unload_rate_6 * math.exp(-1.0 / 250.0)),
        )
        tau_cxtr_pos = np.maximum(0.0, self.muscle_torque_uNmm[:, 0] - self.muscle_torque_uNmm[:, 1])
        tau_ft_abs = np.abs(self.muscle_torque_uNmm[:, 2] - self.muscle_torque_uNmm[:, 3])
        s_tr = np.maximum(0.0, forces_uN + 0.008 * tau_cxtr_pos + 0.006 * np.maximum(0.0, self._dfdt_uN_s))
        s_fe = np.maximum(0.0, 0.75 * forces_uN + 0.010 * tau_ft_abs)
        c_tr = s_tr / (2.8 + s_tr)
        c_fe = s_fe / (3.0 + s_fe)
        sig_ul = 1.0 / (
            1.0
            + np.exp(
                -np.clip(
                    (0.38 * self._cs_peak_force_6 - forces_uN) / (0.12 * self._cs_peak_force_6 + 0.15),
                    -20.0,
                    20.0,
                )
            )
        )
        ul_ok = (self._cs_peak_force_6 > 0.35) & (neg_dfdt > 0.25 * self._cs_max_unload_rate_6)
        u_ul = np.where(ul_ok, (neg_dfdt / (25.0 + neg_dfdt)) * sig_ul, 0.0)
        self._cs_tr_fe_ti_3x6[0] = c_tr
        self._cs_tr_fe_ti_3x6[1] = c_fe
        self._cs_tr_fe_ti_3x6[2] = u_ul
        s_cs_comb = 0.55 * s_tr + 0.30 * s_fe + 2.0 * u_ul
        g[:, 7] = 1.95 * (s_cs_comb / (2.8 + s_cs_comb))
        # Ch 8: tactile_ta (tarsal touch onset/hold)
        s_ta = np.abs(self._dfdt_uN_s) / 2500.0 + 0.35 * (forces_uN / (8.0 + forces_uN))
        g[:, 8] = 1.90 * (s_ta / (0.35 + s_ta))
        # Ch 9: bristle (tarsal tip sweep/airflow + light touch)
        tip_speeds = np.array(
            [float(np.linalg.norm(self.data.sensordata[a : a + 3])) for a in self._tip_vel_adr],
            dtype=np.float64,
        )
        s_br = 0.025 + tip_speeds / 40.0 + 0.08 * (forces_uN / (20.0 + forces_uN))
        g[:, 9] = 1.40 * (s_br / (1.0 + s_br))

        self.receptor_rates_hz_6x10[:] = _coba_lif_rate_hz(g)
        wcs_L, wcs_R = self._compute_wing_aerodynamics()
        self._sense_organs_1ms(wcs_L, wcs_R)

    def _inject_delayed_proprioception(self, engine: Any | None) -> None:
        """Push 10-ch leg + 6-ch organ (PO/wCS/hCS) conductances through 5 ms FIFOs into engine."""
        slot = self.t_ms % ASCENDING_SN_DELAY_MS
        delayed_g = self._sn_delay[slot].copy()
        self._sn_delay[slot] = self.g_mech_6x10
        delayed_org_g = self._organ_sn_delay[slot].copy()
        self._organ_sn_delay[slot] = self.organ_g_mech_6

        eng = engine if engine is not None else self._engine
        if eng is None or not hasattr(eng, "add_external_conductance"):
            return

        if self._sn_flat_idx.size > 0:
            g_vec = delayed_g.ravel()[self._sn_flat_ch].astype(np.float32, copy=False)
            if not self._sn_has_dups:
                eng.add_external_conductance(self._sn_flat_idx, g_exc_nS=g_vec)
            else:
                sum_g = np.zeros(self._sn_uniq_idx.size, dtype=np.float32)
                np.add.at(sum_g, self._sn_uniq_inv, g_vec)
                eng.add_external_conductance(self._sn_uniq_idx, g_exc_nS=sum_g)

        if self._org_sn_flat_idx.size > 0:
            go_vec = delayed_org_g[self._org_sn_flat_ch].astype(np.float32, copy=False)
            if not self._org_sn_has_dups:
                eng.add_external_conductance(self._org_sn_flat_idx, g_exc_nS=go_vec)
            else:
                sum_go = np.zeros(self._org_sn_uniq_idx.size, dtype=np.float32)
                np.add.at(sum_go, self._org_sn_uniq_inv, go_vec)
                eng.add_external_conductance(self._org_sn_uniq_idx, g_exc_nS=sum_go)

        # Anterior-to-posterior CNS grooming hierarchy inhibition (Seeds et al. 2014):
        # suppress posterior groom_post DNs (DNp13/DNb01/DNg27) via GABA_A + GABA_B GIRK K+ during anterior cleaning
        ant_supp = max(float(self._groom_act_5[0]), float(self._groom_act_5[1]))
        gpost_idx = self._aux_indices.get("groom_post", None)
        if ant_supp > 0.05 and gpost_idx is not None and gpost_idx.size > 0:
            try:
                eng.add_external_conductance(
                    gpost_idx,
                    g_inh_nS=float(6.0 * ant_supp),
                    g_k_nS=float(6.0 * ant_supp),
                )
            except TypeError:
                eng.add_external_conductance(gpost_idx, g_inh_nS=float(6.0 * ant_supp))

    def _update_aux_and_custom_channels(self, spikes_1d: np.ndarray) -> None:
        """Update auxiliary non-leg readouts and user-registered custom channels."""
        alpha_aux = 1.0 - math.exp(-1.0 / 15.0)
        n = spikes_1d.size
        for name, idx in self._aux_indices.items():
            if idx.size == 0 or n == 0:
                self._aux_rates_hz[name] *= (1.0 - alpha_aux)
                continue
            valid = idx[idx < n]
            inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * 1000.0 if valid.size > 0 else 0.0
            self._aux_rates_hz[name] += alpha_aux * (inst_hz - self._aux_rates_hz[name])

        for ch in self._custom_channels.values():
            alpha = 1.0 - math.exp(-1.0 / ch.tau_ms)
            if ch.indices.size == 0 or n == 0:
                ch.rate_hz *= (1.0 - alpha)
            else:
                valid = ch.indices[ch.indices < n]
                inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * 1000.0 if valid.size > 0 else 0.0
                ch.rate_hz += alpha * (inst_hz - ch.rate_hz)

    def _build_motor_output(self) -> MotorOutput:
        """Assemble canonical `MotorOutput` from live 3D MuJoCo physics + aux channels."""
        if self.mode == "mujoco_treadmill":
            omega = self.data.sensordata[self._ball_angvel_adr : self._ball_angvel_adr + 3]
            wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
            # Ball physics sign conventions (fly faces +X, left is +Y, dorsal is +Z):
            #   - Walking forward (+X) pushes ball top backward (-X) -> wy < 0 -> forward = -wy * R
            #   - Turning right (CW) pushes left feet backward at +Y -> wz > 0 -> turn = +wz (>0 right, <0 left)
            #   - Sidestepping right (-Y) pushes ball top left (+Y) -> wx < 0 -> lateral = -wx * R
            inst_fwd = -wy * self._ball_radius_mm
            inst_turn = wz
            inst_lat = -wx * self._ball_radius_mm

            a_loc = 1.0 - math.exp(-1.0 / 6.0)
            self._forward_filt += a_loc * (inst_fwd - self._forward_filt)
            self._turn_filt += a_loc * (inst_turn - self._turn_filt)
            self._lateral_filt += a_loc * (inst_lat - self._lateral_filt)

            self._ball_rot_rad += omega * 0.001
            self._virtual_yaw_rad += -inst_turn * 0.001  # standard +CCW yaw heading
            c, s = math.cos(self._virtual_yaw_rad), math.sin(self._virtual_yaw_rad)
            self._virtual_pos_mm[0] += (inst_fwd * c - inst_lat * s) * 0.001
            self._virtual_pos_mm[1] += (inst_fwd * s + inst_lat * c) * 0.001

            ball_quat = self.data.sensordata[self._ball_quat_adr : self._ball_quat_adr + 4].copy()
            body_pose: dict[str, Any] = {
                "pos_mm": np.array([self._virtual_pos_mm[0], self._virtual_pos_mm[1], 0.0], dtype=np.float32),
                "yaw_rad": float(self._virtual_yaw_rad),
                "ball_rot_rad": self._ball_rot_rad.astype(np.float32),
                "ball_quat": ball_quat.astype(np.float32),
                "ball_angvel_rad_s": omega.astype(np.float32),
                "ground_forces_uN": self.ground_forces_uN.astype(np.float32),
                "total_ground_force_uN": float(self.ground_forces_uN.sum()),
            }
            forward = float(self._forward_filt)
            turn = float(self._turn_filt)
            lateral = float(self._lateral_filt)
        else:
            pos = self.data.sensordata[self._thorax_pos_adr : self._thorax_pos_adr + 3]
            quat = self.data.sensordata[self._thorax_quat_adr : self._thorax_quat_adr + 4]
            linvel = self.data.sensordata[self._thorax_linvel_adr : self._thorax_linvel_adr + 3]
            angvel = self.data.sensordata[self._thorax_angvel_adr : self._thorax_angvel_adr + 3]

            qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
            yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            cy, sy = math.cos(yaw), math.sin(yaw)
            # Project world velocity into fly body frame (+X forward, -Y right)
            v_fwd = float(linvel[0]) * cy + float(linvel[1]) * sy
            v_right = float(linvel[0]) * sy - float(linvel[1]) * cy
            turn_rate = -float(angvel[2])  # <0 left (CCW), >0 right (CW)

            a_loc = 1.0 - math.exp(-1.0 / 6.0)
            self._forward_filt += a_loc * (v_fwd - self._forward_filt)
            self._turn_filt += a_loc * (turn_rate - self._turn_filt)
            self._lateral_filt += a_loc * (v_right - self._lateral_filt)

            body_pose = {
                "pos_mm": pos.astype(np.float32),
                "quat": quat.astype(np.float32),
                "yaw_rad": float(yaw),
                "ground_forces_uN": self.ground_forces_uN.astype(np.float32),
                "total_ground_force_uN": float(self.ground_forces_uN.sum()),
                "ltm_adhesion_uN": self.ltm_adhesion_uN.astype(np.float32),
            }
            forward = float(self._forward_filt)
            turn = float(self._turn_filt)
            lateral = float(self._lateral_filt)

        # Append 15-DOF whole-body organ kinematics, unsteady aerodynamics, 3D contacts & premotor telemetry
        head_ang = self.data.qpos[self._neck_q].astype(np.float32)
        wing_ang = self.data.qpos[self._wing_q].astype(np.float32)
        halt_ang = self.data.qpos[self._haltere_q].astype(np.float32)
        prob_ang = self.data.qpos[self._prob_q].astype(np.float32)
        abd_ang = self.data.qpos[self._abd_q].astype(np.float32)

        body_pose["head_angles_rad"] = head_ang
        body_pose["head_world_rotmat"] = self._head_world_rotmat.astype(np.float32)
        body_pose["gaze_slip_reduction_3axis"] = self._gaze_slip_reduction_3axis.astype(np.float32)
        body_pose["gaze_haltere_torque_uNmm"] = self._gaze_tau_halt.astype(np.float32)
        body_pose["gaze_ocellar_torque_uNmm"] = self._gaze_tau_oc.astype(np.float32)
        body_pose["gaze_optomotor_torque_uNmm"] = self._gaze_tau_vis.astype(np.float32)
        ant_ang_f32 = self._ant_angles_rad.astype(np.float32)
        body_pose["antennal_angles_rad"] = ant_ang_f32
        body_pose["antenna_angles_rad"] = ant_ang_f32.copy()
        body_pose["wing_angles_rad"] = wing_ang
        body_pose["haltere_angles_rad"] = halt_ang
        body_pose["proboscis_angles_rad"] = prob_ang
        body_pose["abdomen_angles_rad"] = abd_ang
        body_pose["all_57_joint_angles_rad"] = self.data.qpos[self._all_57_q].astype(np.float32)
        body_pose["aero_lift_uN"] = float(self.aero_lift_uN)
        body_pose["aero_lift_trans_uN"] = float(self.aero_lift_trans_uN)
        body_pose["aero_lift_rot_uN"] = float(self.aero_lift_rot_uN)
        body_pose["aero_lift_wc_uN"] = float(self.aero_lift_wc_uN)
        body_pose["aero_lift_cf_uN"] = float(self.aero_lift_cf_uN)
        body_pose["aero_lift_clap_fling_uN"] = float(self.aero_lift_cf_uN)
        body_pose["wing_dorsal_gap_deg"] = float(self.wing_dorsal_gap_min_deg)
        body_pose["wing_dorsal_gap_min_deg"] = float(self.wing_dorsal_gap_min_deg)
        body_pose["clap_fling_active"] = bool(self.clap_fling_active)
        body_pose["aero_ground_effect_factor"] = float(self.aero_ground_effect_factor)
        body_pose["mn11_rate_hz"] = float(self._org_rates_hz[40])
        body_pose["mn12_rate_hz"] = float(self._org_rates_hz[41])
        body_pose["aero_thrust_uN"] = float(self.aero_thrust_uN)
        body_pose["aero_side_force_uN"] = float(self.aero_side_force_uN)
        body_pose["aero_yaw_torque_uN_mm"] = float(self.aero_yaw_torque_uN_mm)
        body_pose["aero_pitch_torque_uN_mm"] = float(self.aero_pitch_torque_uN_mm)
        body_pose["aero_roll_torque_uN_mm"] = float(self.aero_roll_torque_uN_mm)
        body_pose["wingbeat_freq_hz"] = float(self._wing_freq_hz)
        body_pose["wing_pitch_passive_rad"] = self._wing_theta.astype(np.float32)
        body_pose["wing_aoa_mid_deg"] = self._wing_aoa_mid_deg.astype(np.float32)
        body_pose["wing_rev_pitch_deg"] = self._wing_rev_pitch_deg.astype(np.float32)
        body_pose["jump_force_uN"] = float(self.jump_force_uN)
        body_pose["haltere_coriolis_uN"] = self.haltere_coriolis_uN.astype(np.float32)
        body_pose["haltere_omega_hat_rad_s"] = self._haltere_omega_hat.astype(np.float32)
        body_pose["resilin_stroke_torque_peak_uN_mm"] = float(self._resilin_stroke_torque_peak_uN_mm)
        body_pose["aero_mech_power_uW"] = float(self._aero_mech_power_uW)
        body_pose["flight_power_uW"] = float(self._flight_power_uW)
        body_pose["o2_metabolic_flight_power_uW"] = float(self._o2_metabolic_flight_power_uW)
        body_pose["leg_power_uW"] = float(self._leg_power_uW)
        body_pose["muscle_power_uW"] = float(self._flight_power_uW + self._leg_power_uW)
        body_pose["saccade_omega_ec_rad_s"] = self._saccade_omega_ec.astype(np.float32)
        body_pose["groom_zone_activity_5"] = self._groom_act_5.astype(np.float32)
        body_pose["body_dust_5"] = self._body_dust_5.astype(np.float32)
        body_pose["groom_neural_fraction"] = float(self._groom_neural_fraction)
        body_pose["groom_ant_rate_hz"] = float(self._aux_rates_hz.get("groom_ant", 0.0))
        body_pose["groom_post_rate_hz"] = float(self._aux_rates_hz.get("groom_post", 0.0))
        body_pose["groom_active_zone"] = int(self._groom_active_zone)
        body_pose["groom_bout_mode"] = str(self._groom_bout_mode)
        body_pose["cs_tr_strain_6"] = self._cs_tr_fe_ti_3x6[0].astype(np.float32)
        body_pose["cs_fe_strain_6"] = self._cs_tr_fe_ti_3x6[1].astype(np.float32)
        body_pose["cs_ti_unload_6"] = self._cs_tr_fe_ti_3x6[2].astype(np.float32)
        body_pose["cs_stance_reinforce_6"] = self._cs_stance_reinforce_6.astype(np.float32)
        body_pose["bristle_scratch_leg_6"] = self._bristle_scratch_env_6.astype(np.float32)
        body_pose["labellum_contact_force_uN"] = float(self.labellum_contact_force_uN)
        body_pose["labellum_in_contact"] = bool(self.labellum_in_contact)
        body_pose["per_contact_gate_phys"] = float(self.per_contact_gate_phys)
        body_pose["food_hardness_eff"] = float(self.food_hardness_eff)
        body_pose["tarsal_normal_forces_uN"] = self.tarsal_normal_forces_uN.astype(np.float32)
        body_pose["leg_contact_gates_6"] = self.leg_contact_gates_6.astype(np.float32)
        body_pose["tarsal_shear_prox_uN"] = self.tarsal_shear_prox_uN.astype(np.float32)
        body_pose["tarsal_peel_angle_deg"] = self.tarsal_peel_angle_deg.astype(np.float32)
        body_pose["tarsal_detachment_mode"] = list(self.tarsal_detachment_mode)
        body_pose["vnc_premotor_rates_hz"] = {k: float(self._premotor_rates_hz[k]) for k in PREMOTOR_IN_NAMES_7}

        # Physical proboscis extension in [0, 1] directly from 3D rostrum + haustellum unfolding
        ext_ros = float(np.clip(float(prob_ang[0]) / math.radians(74.0), 0.0, 1.0))
        ext_hau = float(np.clip(float(prob_ang[1]) / math.radians(88.0), 0.0, 1.0))
        phys_proboscis_ext = float(np.clip(0.55 * ext_ros + 0.45 * ext_hau, 0.0, 1.0))

        # Physical wing extension/flapping amplitude in [0, 1] directly from 3D wing joints
        phys_wing_L = float(np.clip(self._wing_env[0], 0.0, 1.0))
        phys_wing_R = float(np.clip(self._wing_env[1], 0.0, 1.0))

        custom_out: dict[str, float] = {}
        for name, ch in self._custom_channels.items():
            val = ch.gain * (ch.rate_hz / 100.0)
            if ch.threshold is not None:
                val = 1.0 if val >= ch.threshold else 0.0
            custom_out[name] = float(val)

        def _norm_aux(key: str, scale_hz: float = 80.0) -> float:
            r = self._aux_rates_hz.get(key, 0.0)
            return float(np.clip(1.0 - math.exp(-r / scale_hz), 0.0, 1.0)) if r > 0.0 else 0.0

        return MotorOutput(
            forward=forward,
            turn=turn,
            lateral=lateral,
            escape_jump=max(_norm_aux("escape", 50.0), float(np.clip(self.jump_force_uN / 480.0, 0.0, 1.0))),
            freeze_halt=max(_norm_aux("halt", 60.0), _norm_aux("freeze", 60.0)),
            groom=_norm_aux("groom", 60.0),
            wing_left=phys_wing_L,
            wing_right=phys_wing_R,
            proboscis_extension=phys_proboscis_ext,
            leg_flexion=self.ground_forces_uN.astype(np.float32),
            leg_contacts=(self.ground_forces_uN > 0.25).astype(bool),
            joint_angles_rad=self.data.qpos[self._all_42_q].astype(np.float32),
            body_pose=body_pose,
            custom_channels=custom_out,
        )

    # -----------------------------------------------------------------------
    # Public Stepping & Inspection API
    # -----------------------------------------------------------------------

    def _write_central_feco_hook_shunt(self, engine: Any | None) -> None:
        """Write per-leg spiking IN09A central axo-axonic Hook GABA shunt into engine (strictly sparing Claw)."""
        eng = engine if engine is not None else self._engine
        if eng is None or not hasattr(eng, "_feco_hook_efference_shunt"):
            return
        shunt_buf = eng._feco_hook_efference_shunt
        if shunt_buf is None:
            return
        try:
            import torch

            with torch.no_grad():
                n_buf = int(shunt_buf.shape[0])
                for leg_i in range(6):
                    rate_i = float(self._in09a_rate_hz_6[leg_i])
                    hook_idx = self._feco_hook_idx_per_leg[leg_i]
                    if rate_i <= 1e-4 or hook_idx.size == 0:
                        continue
                    valid = hook_idx[hook_idx < n_buf]
                    if valid.size == 0:
                        continue
                    shunt_val = float(4.5 * min(1.5, rate_i / 30.0))
                    idx_t = torch.as_tensor(valid, dtype=torch.long, device=shunt_buf.device)
                    shunt_buf[idx_t, 0] = torch.maximum(
                        shunt_buf[idx_t, 0],
                        torch.full((valid.size,), shunt_val, dtype=shunt_buf.dtype, device=shunt_buf.device),
                    )
        except Exception:
            pass

    def step_1ms(
        self,
        spikes: Any | None = None,
        *,
        engine: Any | None = None,
        octopamine: float | None = None,
        mn_spikes: Any | None = None,
        inject_proprioception: bool = True,
    ) -> MotorOutput:
        """Advance 3D MuJoCo body, 3-tier NMJ, and closed-loop 10-ch proprioception by 1 ms."""
        oa_base = self.octopamine if octopamine is None else float(np.clip(octopamine, 0.0, 1.0))

        spikes_1d = np.empty(0, dtype=np.float64)
        if mn_spikes is not None:
            counts, ltm_counts, ttm_counts = self._unpack_explicit_mn(mn_spikes)
        elif isinstance(spikes, dict) or (
            isinstance(spikes, np.ndarray) and spikes.ndim == 3 and spikes.shape[0] == 6
        ):
            counts, ltm_counts, ttm_counts = self._unpack_explicit_mn(spikes)
        else:
            spikes_1d = self._spikes_to_numpy_1d(spikes)
            counts, ltm_counts, ttm_counts = self._extract_mn_from_spikes(spikes_1d)

        n_sp = spikes_1d.size
        self._last_had_spike_stream = n_sp > 0
        a_in = 1.0 - math.exp(-1.0 / 18.0)

        # Track per-leg MN firing rate (for neural-first grooming detection)
        inst_leg_mn_hz = (counts.sum(axis=(1, 2)) / np.maximum(1.0, self._mn_count_per_leg)) * 1000.0
        self._leg_mn_rate_hz += a_in * (inst_leg_mn_hz - self._leg_mn_rate_hz)

        # Peripheral EN00B* (OA-VUM) VNC octopaminergic efferent gain & segregated VNC premotor rates
        if n_sp > 0 and self._oa_eff_idx.size > 0:
            valid_oa = self._oa_eff_idx[self._oa_eff_idx < n_sp]
            oa_hz = (float(np.sum(spikes_1d[valid_oa])) / valid_oa.size) * 1000.0 if valid_oa.size > 0 else 0.0
        else:
            oa_hz = 0.0

        for name in PREMOTOR_IN_NAMES_7:
            p_idx = self._premotor_indices[name]
            if n_sp > 0 and p_idx.size > 0:
                valid_p = p_idx[p_idx < n_sp]
                p_hz = (float(np.sum(spikes_1d[valid_p])) / valid_p.size) * 1000.0 if valid_p.size > 0 else 0.0
            else:
                p_hz = 0.0
            self._premotor_rates_hz[name] += a_in * (p_hz - self._premotor_rates_hz[name])

        for leg_i in range(6):
            idx9 = self._in09a_idx_per_leg[leg_i]
            if n_sp > 0 and idx9.size > 0:
                v9 = idx9[idx9 < n_sp]
                r9 = (float(np.sum(spikes_1d[v9])) / v9.size) * 1000.0 if v9.size > 0 else 0.0
            else:
                r9 = 0.0
            self._in09a_rate_hz_6[leg_i] += a_in * (r9 - self._in09a_rate_hz_6[leg_i])

            idx19 = self._in19a_idx_per_leg[leg_i]
            if n_sp > 0 and idx19.size > 0:
                v19 = idx19[idx19 < n_sp]
                r19 = (float(np.sum(spikes_1d[v19])) / v19.size) * 1000.0 if v19.size > 0 else 0.0
            else:
                r19 = 0.0
            self._in19a_rate_hz_6[leg_i] += a_in * (r19 - self._in19a_rate_hz_6[leg_i])

        self._in09_19_rate_hz = float(self._premotor_rates_hz["IN09A"])
        self._oa_eff_rate_hz += (1.0 - math.exp(-1.0 / 60.0)) * (oa_hz - self._oa_eff_rate_hz)
        oa = float(np.clip(oa_base + (0.55 * (1.0 - math.exp(-self._oa_eff_rate_hz / 25.0)) if octopamine is None else 0.0), 0.0, 1.0))

        # Write central axo-axonic Hook GABA shunt directly into bound engine from per-leg spiking IN09A
        self._write_central_feco_hook_shunt(engine)

        # Causal 5 ms efferent NMJ conduction FIFO (2 ms fast Giant-Fiber/TTMn FIFO)
        slot = self.t_ms % NMJ_DELAY_MS
        incoming = self._nmj_delay[slot].copy()
        incoming_ltm = self._ltm_delay[slot].copy()
        self._nmj_delay[slot] = counts
        self._ltm_delay[slot] = ltm_counts

        ttm_slot = self.t_ms % 2
        incoming_ttm = self._ttm_delay[ttm_slot].copy()
        self._ttm_delay[ttm_slot] = ttm_counts

        # Decode 26 non-leg organ motor/steering/song pools through causal 5 ms efferent FIFO
        self._extract_organ_rates_1ms(spikes_1d)

        # 3-tier Hill muscle torques (µN*mm) across all 12 muscle groups -> all 42 leg DOFs
        (
            tau_thc_yaw,
            tau_thc_pitch,
            tau_thc_roll,
            tau_cxtr,
            tau_cxtr_roll,
            tau_ft,
            tau_ta,
        ) = self._step_nmj_and_muscles(incoming, incoming_ltm, incoming_ttm, oa)

        # Drive all 42 leg actuators independently (7 actuators x 6 legs)
        self.data.ctrl[:] = 0.0
        self.data.ctrl[self._act_thc_yaw] = tau_thc_yaw
        self.data.ctrl[self._act_thc_pitch] = tau_thc_pitch
        self.data.ctrl[self._act_thc_roll] = tau_thc_roll
        self.data.ctrl[self._act_cxtr] = tau_cxtr
        self.data.ctrl[self._act_cxtr_roll] = tau_cxtr_roll
        self.data.ctrl[self._act_ft] = tau_ft
        self.data.ctrl[self._act_ta] = tau_ta

        # Reset 1 ms 20 kHz aero accumulators before MuJoCo substeps
        self._aero_1ms_steps = 0
        self._aero_1ms_acc.fill(0.0)
        self._aero_1ms_aoa_num.fill(0.0)
        self._aero_1ms_aoa_den.fill(0.0)
        self._aero_1ms_cf_gap_min = 180.0

        # Sub-stepped MuJoCo integration (2 x 0.5 ms) with passive cuticular recoil,
        # 15-DOF organ actuators, haltere Coriolis gyro, tarsal adhesion & wing aerodynamics
        dt_sub = float(self.model.opt.timestep)
        for _ in range(self._substeps):
            self._compute_haltere_coriolis_and_gyro(dt_sub)
            self._drive_organ_actuators_substep(dt_sub)
            self._apply_passive_cuticular_recoil()
            self._apply_tarsal_adhesion()
            self._apply_aerodynamic_wrench()
            mujoco.mj_step(self.model, self.data)
            self._extract_3d_contacts()

        # Sync post-step kinematics/sensors/contacts to exact t + 1 ms while preserving solver warmstart (0.0-drift!)
        warm_saved = self.data.qacc_warmstart.copy()
        mujoco.mj_forward(self.model, self.data)
        self.data.qacc_warmstart[:] = warm_saved

        # Advance 1 ms causal 3-axis head-neck gaze stabilization controller (5 ms haltere/ocelli, 15 ms optomotor)
        self._step_gaze_stabilization_1ms()

        self.t_ms += 1
        self._sense_1ms(refresh_contacts=True)
        if inject_proprioception:
            self._inject_delayed_proprioception(engine)
        self._update_aux_and_custom_channels(spikes_1d)
        self._last_output = self._build_motor_output()
        return self._last_output

    def step(
        self,
        spikes: Any | None = None,
        *,
        dt_ms: float = 1.0,
        engine: Any | None = None,
        octopamine: float | None = None,
        mn_spikes: Any | None = None,
        inject_proprioception: bool = True,
    ) -> MotorOutput:
        """Step 1 ms (or T ms if given 2D `(T, N)` spike window or `dt_ms > 1`)."""
        if isinstance(spikes, np.ndarray) and spikes.ndim == 2:
            out = self._last_output
            for t in range(spikes.shape[0]):
                out = self.step_1ms(
                    spikes[t],
                    engine=engine,
                    octopamine=octopamine,
                    inject_proprioception=inject_proprioception,
                )
            return out
        n_steps = max(1, int(round(dt_ms)))
        out = self._last_output
        for _ in range(n_steps):
            out = self.step_1ms(
                spikes,
                engine=engine,
                octopamine=octopamine,
                mn_spikes=mn_spikes,
                inject_proprioception=inject_proprioception,
            )
        return out

    def read_output(self) -> MotorOutput:
        return self._last_output

    def get_sensory_conductances(self) -> np.ndarray:
        """Return `(6, 10)` continuous NOMPC/Piezo receptor conductances in nS."""
        return self.g_mech_6x10.copy()

    def get_sensory_dict(self) -> dict[str, np.ndarray]:
        """Return dict mapping each of the 10 leg sensory channel names to `(6,)` nS."""
        return {name: self.g_mech_6x10[:, i].copy() for i, name in enumerate(SENSORY_CHANNELS_10)}

    def get_organ_sensory_dict(self) -> dict[str, float]:
        """Return dict mapping each of the 6 non-leg organ sensory channels (PO/wCS/hCS) to nS."""
        return {name: float(self.organ_g_mech_6[i]) for i, name in enumerate(ORGAN_SENSORY_CHANNELS_6)}

    def measure_isometric_twitch(
        self,
        tier: int,
        muscle: str = "Ti_flex",
        duration_ms: int = 250,
        n_spikes: int = 1,
        isi_ms: int = 20,
        octopamine: float = 0.0,
    ) -> dict[str, float]:
        """Pure-ODE isometric twitch assay (does not mutate live MuJoCo body state)."""
        if tier not in (0, 1, 2):
            raise ValueError("tier must be 0 (slow), 1 (intermediate), or 2 (fast)")
        m_idx = MUSCLE_NAMES.index(muscle)
        u0 = float(_NMJ_PARAMS["u0"][tier])
        u, r = u0, 1.0
        g_iia = g_iib = 0.0
        des_iia = des_iib = 1.0
        ca = act = 0.0

        fac_dec = math.exp(-1.0 / float(_NMJ_PARAMS["tau_fac_ms"][tier]))
        rec_dec = math.exp(-1.0 / float(_NMJ_PARAMS["tau_rec_ms"][tier]))
        iia_dec = math.exp(-1.0 / _NMJ_PARAMS["tau_iia_ms"])
        iib_dec = math.exp(-1.0 / _NMJ_PARAMS["tau_iib_ms"])
        des_dec = math.exp(-1.0 / _NMJ_PARAMS["tau_des_ms"])
        ca_dec = math.exp(-1.0 / float(_NMJ_PARAMS["tau_ca_ms"][tier]))
        f_iia = float(_NMJ_PARAMS["frac_iia"][tier])
        f_iib = float(_NMJ_PARAMS["frac_iib"][tier])
        ca_g = float(_NMJ_PARAMS["ca_gain"][tier])
        k50_3 = float(_NMJ_PARAMS["k50"][tier]) ** 3
        a_rise = 1.0 - math.exp(-1.0 / float(_NMJ_PARAMS["tau_rise_ms"][tier]))
        tau_fall_eff = float(_NMJ_PARAMS["tau_fall_ms"][tier]) / (1.0 + _NMJ_PARAMS["oa_relax_accel"] * octopamine)
        a_fall = 1.0 - math.exp(-1.0 / tau_fall_eff)
        max_f_uN = float(_MUSCLE_MAX_TORQUE_UNMM[m_idx] / _MUSCLE_LEVER_MM[m_idx]) * float(_NMJ_PARAMS["tier_weights"][tier])
        oa_rel = 1.0 + _NMJ_PARAMS["oa_release_gain"] * octopamine

        spike_times = {t * isi_ms for t in range(n_spikes)}
        trace = np.zeros(duration_ms, dtype=np.float64)
        for t in range(duration_ms):
            sp = 1.0 if t in spike_times else 0.0
            u = u0 + (u - u0) * fac_dec
            r = 1.0 - (1.0 - r) * rec_dec
            q_rel = u * r * sp * oa_rel
            if sp > 0.0:
                u_new = u + u0 * (1.0 - u)
                r = max(0.05, r * (1.0 - u))
                u = u_new
            des_iia = 1.0 - (1.0 - des_iia) * des_dec
            des_iib = 1.0 - (1.0 - des_iib) * des_dec
            g_iia = g_iia * iia_dec + des_iia * q_rel
            g_iib = g_iib * iib_dec + des_iib * q_rel
            if sp > 0.0:
                des_iia = max(0.25, des_iia * (1.0 - _NMJ_PARAMS["desens_iia"] * q_rel))
                des_iib = max(0.20, des_iib * (1.0 - _NMJ_PARAMS["desens_iib"] * q_rel))
            g_nmj = f_iia * g_iia + f_iib * g_iib
            ca = ca * ca_dec + (1.0 - ca) * (1.0 - math.exp(-ca_g * g_nmj))
            ca3 = ca * ca * ca
            a_inf = ca3 / (k50_3 + ca3)
            act += (a_inf - act) * (a_rise if a_inf > act else a_fall)
            trace[t] = act * max_f_uN

        peak_idx = int(np.argmax(trace))
        return {
            "tier": TIER_NAMES[tier],
            "muscle": muscle,
            "peak_uN": float(trace[peak_idx]),
            "impulse_uN_ms": float(trace.sum()),
            "time_to_peak_ms": float(peak_idx),
        }

    def render_camera(
        self,
        width: int = 320,
        height: int = 240,
        camera: str = "side",
    ) -> np.ndarray | None:
        """Render RGB `(height, width, 3)` uint8 frame via `mujoco.Renderer`.

        Gracefully returns `None` (recording `self.last_render_error`) if headless
        OpenGL rendering is unavailable on the host system.
        """
        try:
            if self._renderer is None or self._renderer_size != (height, width):
                if self._renderer is not None:
                    try:
                        self._renderer.close()
                    except Exception:
                        pass
                self._renderer = mujoco.Renderer(self.model, height=height, width=width)
                self._renderer_size = (height, width)
            self._renderer.update_scene(self.data, camera=camera)
            frame = self._renderer.render()
            self.last_render_error = None
            return np.asarray(frame, dtype=np.uint8)
        except Exception as exc:  # pragma: no cover - headless GL guard
            self.last_render_error = f"{type(exc).__name__}: {exc}"
            return None

    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        """Serialize complete MuJoCo physics, FIFOs, NMJ, wing-pitch/wake-capture, contact & RNG state (pickle-free)."""
        aux_keys = sorted(self._aux_rates_hz.keys())
        aux_rates = np.array([float(self._aux_rates_hz[k]) for k in aux_keys], dtype=np.float64)
        custom_keys = sorted(self._custom_channels.keys())
        custom_rates = np.array([float(self._custom_channels[k].rate_hz) for k in custom_keys], dtype=np.float64)
        premotor_rates = np.array([float(self._premotor_rates_hz[k]) for k in PREMOTOR_IN_NAMES_7], dtype=np.float64)
        return {
            "kind": np.array(f"mujoco:{self.mode}"),
            "t_ms": np.array(int(self.t_ms), dtype=np.int64),
            "octopamine": np.array(float(self.octopamine), dtype=np.float64),
            "adhesion_max_uN": np.array(float(self.adhesion_max_uN), dtype=np.float64),
            "labellum_contact_mode": np.array(str(self.labellum_contact_mode)),
            "food_droplet_active": np.array(int(self._food_droplet_active), dtype=np.int8),
            "food_droplet_pos_mm": self._food_droplet_pos_mm.copy(),
            "food_droplet_radius_mm": np.array(float(self._food_droplet_radius_mm), dtype=np.float64),
            "food_droplet_hardness": np.array(float(self._food_droplet_hardness), dtype=np.float64),
            "wing_hinge_override": np.array(
                [self._wing_hinge_c_scale, self._wing_hinge_k_scale, self._wing_hinge_phasic_adv],
                dtype=np.float64,
            ),
            "rng_pcg64": _pack_pcg64(self._rng),
            # Exact MuJoCo state
            "mj_time": np.array(float(self.data.time), dtype=np.float64),
            "mj_qpos": self.data.qpos.copy(),
            "mj_qvel": self.data.qvel.copy(),
            "mj_act": self.data.act.copy(),
            "mj_qacc_warmstart": self.data.qacc_warmstart.copy(),
            "mj_ctrl": self.data.ctrl.copy(),
            "mj_qfrc_applied": self.data.qfrc_applied.copy(),
            "mj_xfrc_applied": self.data.xfrc_applied.copy(),
            "mj_gravity": self.model.opt.gravity.copy(),
            "surface_normal": self._surface_normal.copy(),
            # NMJ / muscle / FIFOs / premotor / grooming
            "nmj_delay": self._nmj_delay.copy(),
            "ltm_delay": self._ltm_delay.copy(),
            "ttm_delay": self._ttm_delay.copy(),
            "stp_u": self.stp_u.copy(),
            "stp_r": self.stp_r.copy(),
            "g_iia": self.g_iia.copy(),
            "g_iib": self.g_iib.copy(),
            "des_iia": self.des_iia.copy(),
            "des_iib": self.des_iib.copy(),
            "calcium": self.calcium.copy(),
            "activation": self.activation.copy(),
            "ltm_activation": self.ltm_activation.copy(),
            "ttm_act": self._ttm_act.copy(),
            "jump_force_uN": np.array(float(self.jump_force_uN), dtype=np.float64),
            "jump_leg_uN": self._jump_leg_uN.copy(),
            "oa_eff_rate_hz": np.array(float(self._oa_eff_rate_hz), dtype=np.float64),
            "in09_19_rate_hz": np.array(float(self._in09_19_rate_hz), dtype=np.float64),
            "in09a_rate_hz_6": self._in09a_rate_hz_6.copy(),
            "in19a_rate_hz_6": self._in19a_rate_hz_6.copy(),
            "leg_mn_rate_hz": self._leg_mn_rate_hz.copy(),
            "last_had_spike_stream": np.array(int(self._last_had_spike_stream), dtype=np.int8),
            "premotor_rates_hz": premotor_rates,
            "active_flex_ec": self._active_flex_ec.copy(),
            "active_ext_ec": self._active_ext_ec.copy(),
            "body_dust_5": self._body_dust_5.copy(),
            "groom_act_5": self._groom_act_5.copy(),
            "groom_phase_rad": np.array(float(self._groom_phase_rad), dtype=np.float64),
            "groom_bout_phase_rad": np.array(float(self._groom_bout_phase_rad), dtype=np.float64),
            "groom_neural_fraction": np.array(float(self._groom_neural_fraction), dtype=np.float64),
            "cs_peak_force_6": self._cs_peak_force_6.copy(),
            "cs_max_unload_rate_6": self._cs_max_unload_rate_6.copy(),
            "cs_swing_release_6": self._cs_swing_release_6.copy(),
            "cs_tr_fe_ti_3x6": self._cs_tr_fe_ti_3x6.copy(),
            "cs_feedback_enabled": np.array(int(self.enable_cs_feedback), dtype=np.int8),
            "bristle_drive_10": self._bristle_drive_10.copy(),
            "bristle_fifo_25x10": self._bristle_fifo_25x10.copy(),
            "bristle_scratch_env_6": self._bristle_scratch_env_6.copy(),
            "muscle_torque_uNmm": self.muscle_torque_uNmm.copy(),
            "muscle_force_uN": self.muscle_force_uN.copy(),
            "v_short_filt": self._v_short_filt.copy(),
            "hill_l_norm": self._hill_l_norm.copy(),
            "hill_f_vel": self._hill_f_vel.copy(),
            "biart_tau": np.vstack([self._biart_tau_ft, self._biart_tau_cxtr]).copy(),
            "rest_cxtr": self.rest_cxtr.copy(),
            "rest_ft": self.rest_ft.copy(),
            "rest_ta": self.rest_ta.copy(),
            "tarsus_rest_elev_rad": self._tarsus_rest_elev_rad.copy(),
            "com_local_rest": self._com_local_rest.copy(),
            # Forces, vibration, 3D contacts & 10-ch leg sensory
            "ground_forces_uN": self.ground_forces_uN.copy(),
            "prev_forces_uN": self._prev_forces_uN.copy(),
            "dfdt_uN_s": self._dfdt_uN_s.copy(),
            "vib_z_real": self._vib_z.real.astype(np.float64, copy=True),
            "vib_z_imag": self._vib_z.imag.astype(np.float64, copy=True),
            "club_vibration_env": self.club_vibration_env.copy(),
            "labellum_contact_force_uN": np.array(float(self.labellum_contact_force_uN), dtype=np.float64),
            "labellum_in_contact": np.array(int(self.labellum_in_contact), dtype=np.int8),
            "per_contact_gate_phys": np.array(float(self.per_contact_gate_phys), dtype=np.float64),
            "food_hardness_eff": np.array(float(self.food_hardness_eff), dtype=np.float64),
            "tarsal_normal_forces_uN": self.tarsal_normal_forces_uN.copy(),
            "leg_contact_gates_6": self.leg_contact_gates_6.copy(),
            "tarsal_shear_prox_uN": self.tarsal_shear_prox_uN.copy(),
            "tarsal_shear_filt": self._tarsal_shear_filt.copy(),
            "tarsal_peel_angle_deg": self.tarsal_peel_angle_deg.copy(),
            "ltm_adhesion_uN": self.ltm_adhesion_uN.copy(),
            "tarsal_detachment_mode": np.array(self.tarsal_detachment_mode, dtype="U32"),
            "tarsal_ft_vec": self._tarsal_ft_vec.copy(),
            "tarsal_n_hat": self._tarsal_n_hat.copy(),
            "tarsal_in_contact": self._tarsal_in_contact.astype(np.int8),
            "g_mech_6x10": self.g_mech_6x10.copy(),
            "receptor_rates_hz_6x10": self.receptor_rates_hz_6x10.copy(),
            "claw_hyst_deg": self._claw_hyst_deg.copy(),
            "prev_theta_fti_deg": self._prev_theta_fti_deg.copy(),
            "prev_ft_qdot": self._prev_ft_qdot.copy(),
            "fti_angle_deg": self.fti_angle_deg.copy(),
            "sn_delay": self._sn_delay.copy(),
            # 15-DOF organ, Machin-Pringle dSA, passive wing pitch, wake capture & aero
            "org_delay": self._org_delay.copy(),
            "org_rates_hz": self._org_rates_hz.copy(),
            "ifm_ca_rate_hz": self._ifm_ca_rate_hz.copy(),
            "ifm_ca": self._ifm_ca.copy(),
            "ifm_x": self._ifm_x.copy(),
            "ifm_v": self._ifm_v.copy(),
            "ifm_u_dlm": self._ifm_u_dlm.copy(),
            "ifm_u_dvm": self._ifm_u_dvm.copy(),
            "ifm_zero_cross_t_s": self._ifm_zero_cross_t_s.copy(),
            "ifm_sim_t_s": np.array(float(self._ifm_sim_t_s), dtype=np.float64),
            "wing_theta": self._wing_theta.copy(),
            "wing_theta_dot": self._wing_theta_dot.copy(),
            "wing_gamma": self._wing_gamma.copy(),
            "wing_gamma_rev": self._wing_gamma_rev.copy(),
            "wing_t_rev_s": self._wing_t_rev_s.copy(),
            "wing_phi_cur": self._wing_phi_cur.copy(),
            "wing_phi_dot_cur": self._wing_phi_dot_cur.copy(),
            "wing_dev_cur": self._wing_dev_cur.copy(),
            "wing_dev_dot_cur": self._wing_dev_dot_cur.copy(),
            "wing_aoa_mid_deg": self._wing_aoa_mid_deg.copy(),
            "wing_rev_pitch_deg": self._wing_rev_pitch_deg.copy(),
            "wing_steer_amp": self._wing_steer_amp.copy(),
            "wing_steer_off": self._wing_steer_off.copy(),
            "wing_steer_pit": self._wing_steer_pit.copy(),
            "wing_steer_phasic": self._wing_steer_phasic.copy(),
            "wing_a_neg": self._wing_a_neg.copy(),
            "wing_a_frq": self._wing_a_frq.copy(),
            "wing_box_stiff": self._wing_box_stiff.copy(),
            "song_pulse_env": self._song_pulse_env.copy(),
            "song_sine_env": self._song_sine_env.copy(),
            "song_phase_rad": self._song_phase_rad.copy(),
            "wing_rev_phi": self._wing_rev_phi.copy(),
            "prev_phi_sign": self._prev_phi_sign.copy(),
            "wing_phase_rad": np.array(float(self._wing_phase_rad), dtype=np.float64),
            "haltere_phase_rad": np.array(float(self._haltere_phase_rad), dtype=np.float64),
            "wing_env": self._wing_env.copy(),
            "prev_wing_v": self._prev_wing_v.copy(),
            "aero_scalars": np.array(
                [
                    self.aero_lift_uN,
                    self.aero_lift_trans_uN,
                    self.aero_lift_rot_uN,
                    self.aero_lift_wc_uN,
                    self.aero_ground_effect_factor,
                    self.aero_thrust_uN,
                    self.aero_side_force_uN,
                    self.aero_yaw_torque_uN_mm,
                    self.aero_pitch_torque_uN_mm,
                    self.aero_roll_torque_uN_mm,
                    self._aero_drag_power_uW,
                    self._aero_mech_power_uW,
                    self._o2_metabolic_flight_power_uW,
                    self._resilin_stroke_torque_peak_uN_mm,
                    self._ifm_resilin_peak_sub,
                    self._ifm_u_mean_sub,
                    self._flight_power_uW,
                    self._leg_power_uW,
                    self._wing_drive_L,
                    self._wing_drive_R,
                    self._wing_freq_hz,
                    self._haltere_amp_rad,
                ],
                dtype=np.float64,
            ),
            "wing_is_courtship": np.array(int(self._wing_is_courtship), dtype=np.int8),
            "aero_body_wrench": self._aero_body_wrench.copy(),
            "saccade_omega_ec": self._saccade_omega_ec.copy(),
            "haltere_coriolis_uN": self.haltere_coriolis_uN.copy(),
            "haltere_coriolis_LR_uN": self.haltere_coriolis_LR_uN.copy(),
            "haltere_omega_hat": self._haltere_omega_hat.copy(),
            "organ_g_mech_6": self.organ_g_mech_6.copy(),
            "organ_sn_delay": self._organ_sn_delay.copy(),
            "neck_mn_tau": self._neck_mn_tau.copy(),
            "prob_tgt_rad": self._prob_tgt_rad.copy(),
            "abd_tau": self._abd_tau.copy(),
            # Clap-and-fling, 3-axis gaze stabilization & zero-DOF active antennae
            "cf_state": np.array(
                [
                    self._cf_prox_peak,
                    self._cf_gamma[0],
                    self._cf_gamma[1],
                    self._cf_latched[0],
                    self._cf_latched[1],
                    self.aero_lift_cf_uN,
                ],
                dtype=np.float64,
            ),
            "cf_gap_min_deg": np.array([self.wing_dorsal_gap_min_deg], dtype=np.float64),
            "gaze_fifo_halt": self._gaze_fifo_halt.copy(),
            "gaze_fifo_oc": self._gaze_fifo_oc.copy(),
            "gaze_fifo_vis": self._gaze_fifo_vis.copy(),
            "gaze_filters": np.vstack(
                [self._gaze_halt_th_hat, self._gaze_oc_lp, self._gaze_vis_lp, self._gaze_vis_int]
            ).copy(),
            "gaze_torques": np.vstack(
                [self._gaze_tau_halt, self._gaze_tau_oc, self._gaze_tau_vis, self._gaze_tau_total]
            ).copy(),
            "gaze_rms_sq": np.vstack(
                [self._gaze_body_sq, self._gaze_ret_sq, self._gaze_slip_reduction_3axis]
            ).copy(),
            "gaze_flags": np.array(
                [
                    int(self.enable_clap_and_fling),
                    int(self.enable_gaze_haltere),
                    int(self.enable_gaze_ocelli),
                    int(self.enable_gaze_optomotor),
                ],
                dtype=np.int8,
            ),
            "ant_angles": np.vstack([self._ant_angles_rad, self._ant_theta_slow, self._ant_theta_fast]).copy(),
            "amn_extra_R_rate_hz": np.array(float(self._amn_extra_R_rate_hz), dtype=np.float64),
            # Odometry & aux/custom channels
            "virtual_pos_mm": self._virtual_pos_mm.copy(),
            "virtual_yaw_rad": np.array(float(self._virtual_yaw_rad), dtype=np.float64),
            "ball_rot_rad": self._ball_rot_rad.copy(),
            "forward_filt": np.array(float(self._forward_filt), dtype=np.float64),
            "turn_filt": np.array(float(self._turn_filt), dtype=np.float64),
            "lateral_filt": np.array(float(self._lateral_filt), dtype=np.float64),
            "aux_keys": np.array(aux_keys, dtype="U64"),
            "aux_rates": aux_rates,
            "custom_keys": np.array(custom_keys, dtype="U64"),
            "custom_rates": custom_rates,
        }

    def load_state_dict_numpy(self, d: dict[str, np.ndarray]) -> None:
        """Restore exact pickle-free state saved by `state_dict_numpy()` with 0.0 drift."""
        if not d:
            return
        if "t_ms" in d:
            self.t_ms = int(np.asarray(d["t_ms"]).item())
        if "octopamine" in d:
            self.octopamine = float(np.asarray(d["octopamine"]).item())
        if "adhesion_max_uN" in d:
            self.adhesion_max_uN = float(np.asarray(d["adhesion_max_uN"]).item())
        if "labellum_contact_mode" in d:
            cm = str(np.asarray(d["labellum_contact_mode"]).item())
            if cm in ("open_loop", "closed_loop"):
                self.labellum_contact_mode = cm  # type: ignore[assignment]
        if "food_droplet_active" in d:
            active = bool(int(np.asarray(d["food_droplet_active"]).item()))
            if active:
                pos = np.asarray(d["food_droplet_pos_mm"], dtype=np.float64).reshape(3)
                rad = float(np.asarray(d["food_droplet_radius_mm"]).item())
                hard = float(np.asarray(d["food_droplet_hardness"]).item())
                self.set_food_droplet(pos, radius_mm=rad, hardness=hard, contact_mode=self.labellum_contact_mode)
            else:
                cm_saved = self.labellum_contact_mode
                self.clear_food_droplet()
                self.labellum_contact_mode = cm_saved
        if "wing_hinge_override" in d:
            ov = np.asarray(d["wing_hinge_override"], dtype=np.float64).ravel()
            if ov.size >= 3:
                self.set_wing_hinge_override(float(ov[0]), float(ov[1]), float(ov[2]))
        if "rng_pcg64" in d:
            _unpack_pcg64(self._rng, d["rng_pcg64"])

        # Restore MuJoCo physics state (preserve exact qacc_warmstart after mj_forward!)
        if "mj_gravity" in d:
            self.model.opt.gravity[:] = np.asarray(d["mj_gravity"], dtype=np.float64).reshape(3)
        if "surface_normal" in d:
            self._surface_normal[:] = np.asarray(d["surface_normal"], dtype=np.float64).reshape(3)
        if "mj_time" in d:
            self.data.time = float(np.asarray(d["mj_time"]).item())
        if "mj_qpos" in d:
            self.data.qpos[:] = np.asarray(d["mj_qpos"], dtype=np.float64)
        if "mj_qvel" in d:
            self.data.qvel[:] = np.asarray(d["mj_qvel"], dtype=np.float64)
        if "mj_act" in d and self.data.act.size > 0:
            self.data.act[:] = np.asarray(d["mj_act"], dtype=np.float64)
        if "mj_ctrl" in d:
            self.data.ctrl[:] = np.asarray(d["mj_ctrl"], dtype=np.float64)
        if "mj_qfrc_applied" in d:
            self.data.qfrc_applied[:] = np.asarray(d["mj_qfrc_applied"], dtype=np.float64)
        if "mj_xfrc_applied" in d:
            self.data.xfrc_applied[:] = np.asarray(d["mj_xfrc_applied"], dtype=np.float64)
        if "mj_qacc_warmstart" in d:
            self.data.qacc_warmstart[:] = np.asarray(d["mj_qacc_warmstart"], dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)
        if "mj_qacc_warmstart" in d:
            self.data.qacc_warmstart[:] = np.asarray(d["mj_qacc_warmstart"], dtype=np.float64)

        for attr, key in (
            ("_nmj_delay", "nmj_delay"),
            ("_ltm_delay", "ltm_delay"),
            ("_ttm_delay", "ttm_delay"),
            ("stp_u", "stp_u"),
            ("stp_r", "stp_r"),
            ("g_iia", "g_iia"),
            ("g_iib", "g_iib"),
            ("des_iia", "des_iia"),
            ("des_iib", "des_iib"),
            ("calcium", "calcium"),
            ("activation", "activation"),
            ("ltm_activation", "ltm_activation"),
            ("_ttm_act", "ttm_act"),
            ("_jump_leg_uN", "jump_leg_uN"),
            ("_active_flex_ec", "active_flex_ec"),
            ("_active_ext_ec", "active_ext_ec"),
            ("_body_dust_5", "body_dust_5"),
            ("_groom_act_5", "groom_act_5"),
            ("muscle_torque_uNmm", "muscle_torque_uNmm"),
            ("muscle_force_uN", "muscle_force_uN"),
            ("_v_short_filt", "v_short_filt"),
            ("rest_cxtr", "rest_cxtr"),
            ("rest_ft", "rest_ft"),
            ("rest_ta", "rest_ta"),
            ("_tarsus_rest_elev_rad", "tarsus_rest_elev_rad"),
            ("_com_local_rest", "com_local_rest"),
            ("ground_forces_uN", "ground_forces_uN"),
            ("_prev_forces_uN", "prev_forces_uN"),
            ("_dfdt_uN_s", "dfdt_uN_s"),
            ("club_vibration_env", "club_vibration_env"),
            ("tarsal_normal_forces_uN", "tarsal_normal_forces_uN"),
            ("leg_contact_gates_6", "leg_contact_gates_6"),
            ("tarsal_shear_prox_uN", "tarsal_shear_prox_uN"),
            ("_tarsal_shear_filt", "tarsal_shear_filt"),
            ("tarsal_peel_angle_deg", "tarsal_peel_angle_deg"),
            ("ltm_adhesion_uN", "ltm_adhesion_uN"),
            ("_tarsal_ft_vec", "tarsal_ft_vec"),
            ("_tarsal_n_hat", "tarsal_n_hat"),
            ("g_mech_6x10", "g_mech_6x10"),
            ("receptor_rates_hz_6x10", "receptor_rates_hz_6x10"),
            ("_claw_hyst_deg", "claw_hyst_deg"),
            ("_prev_theta_fti_deg", "prev_theta_fti_deg"),
            ("_prev_ft_qdot", "prev_ft_qdot"),
            ("fti_angle_deg", "fti_angle_deg"),
            ("_sn_delay", "sn_delay"),
            ("_ifm_ca_rate_hz", "ifm_ca_rate_hz"),
            ("_ifm_ca", "ifm_ca"),
            ("_ifm_x", "ifm_x"),
            ("_ifm_v", "ifm_v"),
            ("_ifm_u_dlm", "ifm_u_dlm"),
            ("_ifm_u_dvm", "ifm_u_dvm"),
            ("_ifm_zero_cross_t_s", "ifm_zero_cross_t_s"),
            ("_wing_theta", "wing_theta"),
            ("_wing_theta_dot", "wing_theta_dot"),
            ("_wing_gamma", "wing_gamma"),
            ("_wing_gamma_rev", "wing_gamma_rev"),
            ("_wing_t_rev_s", "wing_t_rev_s"),
            ("_wing_phi_cur", "wing_phi_cur"),
            ("_wing_phi_dot_cur", "wing_phi_dot_cur"),
            ("_wing_dev_cur", "wing_dev_cur"),
            ("_wing_dev_dot_cur", "wing_dev_dot_cur"),
            ("_wing_aoa_mid_deg", "wing_aoa_mid_deg"),
            ("_wing_rev_pitch_deg", "wing_rev_pitch_deg"),
            ("_wing_steer_amp", "wing_steer_amp"),
            ("_wing_steer_off", "wing_steer_off"),
            ("_wing_steer_pit", "wing_steer_pit"),
            ("_wing_steer_phasic", "wing_steer_phasic"),
            ("_wing_a_neg", "wing_a_neg"),
            ("_wing_a_frq", "wing_a_frq"),
            ("_wing_box_stiff", "wing_box_stiff"),
            ("_song_pulse_env", "song_pulse_env"),
            ("_song_sine_env", "song_sine_env"),
            ("_song_phase_rad", "song_phase_rad"),
            ("_wing_rev_phi", "wing_rev_phi"),
            ("_prev_phi_sign", "prev_phi_sign"),
            ("_wing_env", "wing_env"),
            ("_prev_wing_v", "prev_wing_v"),
            ("_aero_body_wrench", "aero_body_wrench"),
            ("_saccade_omega_ec", "saccade_omega_ec"),
            ("haltere_coriolis_uN", "haltere_coriolis_uN"),
            ("haltere_coriolis_LR_uN", "haltere_coriolis_LR_uN"),
            ("_haltere_omega_hat", "haltere_omega_hat"),
            ("organ_g_mech_6", "organ_g_mech_6"),
            ("_organ_sn_delay", "organ_sn_delay"),
            ("_neck_mn_tau", "neck_mn_tau"),
            ("_prob_tgt_rad", "prob_tgt_rad"),
            ("_abd_tau", "abd_tau"),
        ):
            if key in d:
                getattr(self, attr)[:] = np.asarray(d[key], dtype=np.float64)

        # Backward-compatible pad/slice for org_delay (legacy 26 -> current 42 pools) & org_rates_hz
        if "org_delay" in d:
            src_od = np.asarray(d["org_delay"], dtype=np.float64)
            self._org_delay.fill(0.0)
            r_copy = min(self._org_delay.shape[0], src_od.shape[0])
            c_copy = min(self._org_delay.shape[1], src_od.shape[1]) if src_od.ndim == 2 else 0
            if r_copy > 0 and c_copy > 0:
                self._org_delay[:r_copy, :c_copy] = src_od[:r_copy, :c_copy]
        if "org_rates_hz" in d:
            src_or = np.asarray(d["org_rates_hz"], dtype=np.float64).ravel()
            self._org_rates_hz.fill(0.0)
            c_copy = min(self._org_rates_hz.size, src_or.size)
            if c_copy > 0:
                self._org_rates_hz[:c_copy] = src_or[:c_copy]

        # Backward-compatible restore for Hill, clap-and-fling, 3-axis gaze & active antennal states
        if "hill_l_norm" in d:
            self._hill_l_norm[:] = np.asarray(d["hill_l_norm"], dtype=np.float64)
        else:
            self._hill_l_norm.fill(1.0)
        if "hill_f_vel" in d:
            self._hill_f_vel[:] = np.asarray(d["hill_f_vel"], dtype=np.float64)
        else:
            self._hill_f_vel.fill(1.0)
        if "biart_tau" in d:
            bt = np.asarray(d["biart_tau"], dtype=np.float64)
            if bt.shape == (2, 6):
                self._biart_tau_ft[:] = bt[0]
                self._biart_tau_cxtr[:] = bt[1]
        else:
            self._biart_tau_ft.fill(0.0)
            self._biart_tau_cxtr.fill(0.0)

        if "cf_state" in d:
            cf = np.asarray(d["cf_state"], dtype=np.float64).ravel()
            if cf.size >= 6:
                self._cf_prox_peak = float(cf[0])
                self._cf_gamma[0] = float(cf[1])
                self._cf_gamma[1] = float(cf[2])
                self._cf_latched[0] = float(cf[3])
                self._cf_latched[1] = float(cf[4])
                self.aero_lift_cf_uN = float(cf[5])
        else:
            self._cf_prox_peak = 0.0
            self._cf_gamma.fill(0.0)
            self._cf_latched.fill(0.0)
            self.aero_lift_cf_uN = 0.0
        if "cf_gap_min_deg" in d:
            self.wing_dorsal_gap_min_deg = float(np.asarray(d["cf_gap_min_deg"], dtype=np.float64).ravel()[0])
        else:
            self.wing_dorsal_gap_min_deg = 180.0
        if "gaze_flags" in d:
            gf = np.asarray(d["gaze_flags"]).ravel()
            if gf.size >= 4:
                self.enable_clap_and_fling = bool(int(gf[0]) != 0)
                self.enable_gaze_haltere = bool(int(gf[1]) != 0)
                self.enable_gaze_ocelli = bool(int(gf[2]) != 0)
                self.enable_gaze_optomotor = bool(int(gf[3]) != 0)
        self.clap_fling_active = bool(
            self.enable_clap_and_fling and (self.aero_lift_cf_uN > 0.05 or self.wing_dorsal_gap_min_deg < 22.0)
        )

        if "gaze_fifo_halt" in d:
            self._gaze_fifo_halt[:] = np.asarray(d["gaze_fifo_halt"], dtype=np.float64)
        else:
            self._gaze_fifo_halt.fill(0.0)
        if "gaze_fifo_oc" in d:
            self._gaze_fifo_oc[:] = np.asarray(d["gaze_fifo_oc"], dtype=np.float64)
        else:
            self._gaze_fifo_oc.fill(0.0)
        if "gaze_fifo_vis" in d:
            self._gaze_fifo_vis[:] = np.asarray(d["gaze_fifo_vis"], dtype=np.float64)
        else:
            self._gaze_fifo_vis.fill(0.0)
        if "gaze_filters" in d:
            gfl = np.asarray(d["gaze_filters"], dtype=np.float64)
            if gfl.shape == (4, 3):
                self._gaze_halt_th_hat[:] = gfl[0]
                self._gaze_oc_lp[:] = gfl[1]
                self._gaze_vis_lp[:] = gfl[2]
                self._gaze_vis_int[:] = gfl[3]
        else:
            self._gaze_halt_th_hat.fill(0.0)
            self._gaze_oc_lp.fill(0.0)
            self._gaze_vis_lp.fill(0.0)
            self._gaze_vis_int.fill(0.0)
        if "gaze_torques" in d:
            gt = np.asarray(d["gaze_torques"], dtype=np.float64)
            if gt.shape == (4, 3):
                self._gaze_tau_halt[:] = gt[0]
                self._gaze_tau_oc[:] = gt[1]
                self._gaze_tau_vis[:] = gt[2]
                self._gaze_tau_total[:] = gt[3]
        else:
            self._gaze_tau_halt.fill(0.0)
            self._gaze_tau_oc.fill(0.0)
            self._gaze_tau_vis.fill(0.0)
            self._gaze_tau_total.fill(0.0)
        if "gaze_rms_sq" in d:
            gr = np.asarray(d["gaze_rms_sq"], dtype=np.float64)
            if gr.shape == (3, 3):
                self._gaze_body_sq[:] = gr[0]
                self._gaze_ret_sq[:] = gr[1]
                self._gaze_slip_reduction_3axis[:] = gr[2]
        else:
            self._gaze_body_sq.fill(0.0)
            self._gaze_ret_sq.fill(0.0)
            self._gaze_slip_reduction_3axis.fill(0.0)
        self._head_world_rotmat = self.data.xmat[self._organ_body_ids["head"]].reshape(3, 3).copy()

        if "ant_angles" in d:
            aa = np.asarray(d["ant_angles"], dtype=np.float64)
            if aa.shape == (3, 2):
                self._ant_angles_rad[:] = aa[0]
                self._ant_theta_slow[:] = aa[1]
                self._ant_theta_fast[:] = aa[2]
        else:
            self._ant_angles_rad.fill(0.0)
            self._ant_theta_slow.fill(0.0)
            self._ant_theta_fast.fill(0.0)
        if "amn_extra_R_rate_hz" in d:
            self._amn_extra_R_rate_hz = float(np.asarray(d["amn_extra_R_rate_hz"]).item())
        else:
            self._amn_extra_R_rate_hz = 0.0

        if "vib_z_real" in d and "vib_z_imag" in d:
            self._vib_z[:] = (
                np.asarray(d["vib_z_real"], dtype=np.float64)
                + 1j * np.asarray(d["vib_z_imag"], dtype=np.float64)
            )
        if "tarsal_detachment_mode" in d:
            self.tarsal_detachment_mode = [str(x) for x in np.asarray(d["tarsal_detachment_mode"]).ravel()]
        if "tarsal_in_contact" in d:
            self._tarsal_in_contact[:] = np.asarray(d["tarsal_in_contact"]).astype(bool)
        if "jump_force_uN" in d:
            self.jump_force_uN = float(np.asarray(d["jump_force_uN"]).item())
        if "oa_eff_rate_hz" in d:
            self._oa_eff_rate_hz = float(np.asarray(d["oa_eff_rate_hz"]).item())
        if "in09_19_rate_hz" in d:
            self._in09_19_rate_hz = float(np.asarray(d["in09_19_rate_hz"]).item())
        if "in09a_rate_hz_6" in d:
            self._in09a_rate_hz_6[:] = np.asarray(d["in09a_rate_hz_6"], dtype=np.float64).reshape(6)
        else:
            self._in09a_rate_hz_6.fill(0.0)
        if "in19a_rate_hz_6" in d:
            self._in19a_rate_hz_6[:] = np.asarray(d["in19a_rate_hz_6"], dtype=np.float64).reshape(6)
        else:
            self._in19a_rate_hz_6.fill(0.0)
        if "leg_mn_rate_hz" in d:
            self._leg_mn_rate_hz[:] = np.asarray(d["leg_mn_rate_hz"], dtype=np.float64).reshape(6)
        else:
            self._leg_mn_rate_hz.fill(0.0)
        if "last_had_spike_stream" in d:
            self._last_had_spike_stream = bool(int(np.asarray(d["last_had_spike_stream"]).item()))
        else:
            self._last_had_spike_stream = False
        for k in self._premotor_rates_hz:
            self._premotor_rates_hz[k] = 0.0
        if "premotor_rates_hz" in d:
            pr = np.asarray(d["premotor_rates_hz"], dtype=np.float64).ravel()
            for i, k in enumerate(PREMOTOR_IN_NAMES_7):
                if i < pr.size:
                    self._premotor_rates_hz[k] = float(pr[i])
        if "in09_19_rate_hz" not in d:
            self._in09_19_rate_hz = float(self._premotor_rates_hz.get("IN09A", 0.0))
        if "groom_phase_rad" in d:
            self._groom_phase_rad = float(np.asarray(d["groom_phase_rad"]).item())
        if "groom_bout_phase_rad" in d:
            self._groom_bout_phase_rad = float(np.asarray(d["groom_bout_phase_rad"]).item())
        else:
            self._groom_bout_phase_rad = 0.0
        if "groom_neural_fraction" in d:
            self._groom_neural_fraction = float(np.asarray(d["groom_neural_fraction"]).item())
        else:
            self._groom_neural_fraction = 0.0
        z_restored = -1
        for z_i in range(5):
            if self._groom_act_5[z_i] > 0.22:
                z_restored = z_i
                break
        self._groom_active_zone = z_restored
        if z_restored >= 0:
            self._groom_bout_mode = "sweep" if math.sin(self._groom_bout_phase_rad) >= -0.15 else "leg_rub"
        else:
            self._groom_bout_mode = "idle"

        if "cs_peak_force_6" in d:
            self._cs_peak_force_6[:] = np.asarray(d["cs_peak_force_6"], dtype=np.float64).reshape(6)
        else:
            self._cs_peak_force_6[:] = self.ground_forces_uN
        if "cs_max_unload_rate_6" in d:
            self._cs_max_unload_rate_6[:] = np.asarray(d["cs_max_unload_rate_6"], dtype=np.float64).reshape(6)
        else:
            self._cs_max_unload_rate_6.fill(15.0)
        if "cs_swing_release_6" in d:
            self._cs_swing_release_6[:] = np.asarray(d["cs_swing_release_6"], dtype=np.float64).reshape(6)
        else:
            self._cs_swing_release_6.fill(0.0)
        if "cs_tr_fe_ti_3x6" in d:
            self._cs_tr_fe_ti_3x6[:] = np.asarray(d["cs_tr_fe_ti_3x6"], dtype=np.float64).reshape(3, 6)
        else:
            self._cs_tr_fe_ti_3x6.fill(0.0)
        if "cs_feedback_enabled" in d:
            self.enable_cs_feedback = bool(int(np.asarray(d["cs_feedback_enabled"]).item()) != 0)
        else:
            self.enable_cs_feedback = True
        if self.enable_cs_feedback:
            self._cs_stance_reinforce_6[:] = np.clip(
                0.65 * self._cs_tr_fe_ti_3x6[0] + 0.35 * self._cs_tr_fe_ti_3x6[1], 0.0, 1.0
            )
        else:
            self._cs_stance_reinforce_6.fill(0.0)
        if "bristle_drive_10" in d:
            self._bristle_drive_10[:] = np.asarray(d["bristle_drive_10"], dtype=np.float64).reshape(10)
        else:
            self._bristle_drive_10.fill(0.0)
        if "bristle_fifo_25x10" in d:
            self._bristle_fifo_25x10[:] = np.asarray(d["bristle_fifo_25x10"], dtype=np.float64).reshape(25, 10)
        else:
            self._bristle_fifo_25x10.fill(0.0)
        if "bristle_scratch_env_6" in d:
            self._bristle_scratch_env_6[:] = np.asarray(d["bristle_scratch_env_6"], dtype=np.float64).reshape(6)
        else:
            self._bristle_scratch_env_6.fill(0.0)
        if "labellum_contact_force_uN" in d:
            self.labellum_contact_force_uN = float(np.asarray(d["labellum_contact_force_uN"]).item())
        if "labellum_in_contact" in d:
            self.labellum_in_contact = bool(int(np.asarray(d["labellum_in_contact"]).item()))
        if "per_contact_gate_phys" in d:
            self.per_contact_gate_phys = float(np.asarray(d["per_contact_gate_phys"]).item())
        if "food_hardness_eff" in d:
            self.food_hardness_eff = float(np.asarray(d["food_hardness_eff"]).item())
        if "ifm_sim_t_s" in d:
            self._ifm_sim_t_s = float(np.asarray(d["ifm_sim_t_s"]).item())
        if "wing_phase_rad" in d:
            self._wing_phase_rad = float(np.asarray(d["wing_phase_rad"]).item())
        if "haltere_phase_rad" in d:
            self._haltere_phase_rad = float(np.asarray(d["haltere_phase_rad"]).item())
        if "wing_is_courtship" in d:
            self._wing_is_courtship = bool(int(np.asarray(d["wing_is_courtship"]).item()))
        if "aero_scalars" in d:
            sc = np.asarray(d["aero_scalars"], dtype=np.float64).ravel()
            if sc.size >= 22:
                (
                    self.aero_lift_uN,
                    self.aero_lift_trans_uN,
                    self.aero_lift_rot_uN,
                    self.aero_lift_wc_uN,
                    self.aero_ground_effect_factor,
                    self.aero_thrust_uN,
                    self.aero_side_force_uN,
                    self.aero_yaw_torque_uN_mm,
                    self.aero_pitch_torque_uN_mm,
                    self.aero_roll_torque_uN_mm,
                    self._aero_drag_power_uW,
                    self._aero_mech_power_uW,
                    self._o2_metabolic_flight_power_uW,
                    self._resilin_stroke_torque_peak_uN_mm,
                    self._ifm_resilin_peak_sub,
                    self._ifm_u_mean_sub,
                    self._flight_power_uW,
                    self._leg_power_uW,
                    self._wing_drive_L,
                    self._wing_drive_R,
                    self._wing_freq_hz,
                    self._haltere_amp_rad,
                ) = [float(x) for x in sc[:22]]
        for k in self._aux_rates_hz:
            self._aux_rates_hz[k] = 0.0
        if "aux_keys" in d and "aux_rates" in d:
            keys = [str(k) for k in np.asarray(d["aux_keys"]).ravel()]
            vals = np.asarray(d["aux_rates"], dtype=np.float64).ravel()
            for k, v in zip(keys, vals):
                if k in self._aux_rates_hz:
                    self._aux_rates_hz[k] = float(v)
        if "custom_keys" in d and "custom_rates" in d:
            ckeys = [str(k) for k in np.asarray(d["custom_keys"]).ravel()]
            cvals = np.asarray(d["custom_rates"], dtype=np.float64).ravel()
            for k, v in zip(ckeys, cvals):
                if k in self._custom_channels:
                    self._custom_channels[k].rate_hz = float(v)

        # Snapshot odometry & output filters so rebuilding _last_output causes 0.0 state mutation!
        vpos = np.asarray(d["virtual_pos_mm"], dtype=np.float64).copy() if "virtual_pos_mm" in d else self._virtual_pos_mm.copy()
        vyaw = float(np.asarray(d["virtual_yaw_rad"]).item()) if "virtual_yaw_rad" in d else self._virtual_yaw_rad
        brot = np.asarray(d["ball_rot_rad"], dtype=np.float64).copy() if "ball_rot_rad" in d else self._ball_rot_rad.copy()
        fwd_s = float(np.asarray(d["forward_filt"]).item()) if "forward_filt" in d else self._forward_filt
        trn_s = float(np.asarray(d["turn_filt"]).item()) if "turn_filt" in d else self._turn_filt
        lat_s = float(np.asarray(d["lateral_filt"]).item()) if "lateral_filt" in d else self._lateral_filt

        self._virtual_pos_mm[:] = vpos
        self._virtual_yaw_rad = vyaw
        self._ball_rot_rad[:] = brot
        self._forward_filt = fwd_s
        self._turn_filt = trn_s
        self._lateral_filt = lat_s
        self._last_output = self._build_motor_output()
        self._virtual_pos_mm[:] = vpos
        self._virtual_yaw_rad = vyaw
        self._ball_rot_rad[:] = brot
        self._forward_filt = fwd_s
        self._turn_filt = trn_s
        self._lateral_filt = lat_s
        self._last_output.forward = fwd_s
        self._last_output.turn = trn_s
        self._last_output.lateral = lat_s

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
