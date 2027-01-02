"""Canonical data structures, presets, and Input/Output port contracts for FlyNet."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

PresetName = Literal["full_malecns", "fast_75k", "lite_6k"]
BodyMode = Literal["mujoco_treadmill", "mujoco_terrain", "vnc_motor", "dn_direct"]
VisionArenaMode = Literal["panoramic_240", "flat_screen", "spherical_360"]
SexType = Literal["male", "female"]


@dataclass
class FlyConfig:
    """Configuration for instantiating a standalone living FlyNet organism."""

    preset: PresetName = "fast_75k"
    body: BodyMode = "mujoco_treadmill"
    device: str = "auto"  # "auto" selects "cuda" if available else "cpu"
    dt_ms: float = 1.0
    step_ms: int = 5  # Default outer control step (5 x 1 ms biological substeps)
    plasticity: bool = True
    vision_arena: VisionArenaMode = "panoramic_240"
    fov_deg: float = 240.0
    audio_sample_rate_hz: int = 16000
    ambient_world_noise: bool = True
    ou_noise_scale: float = 1.0
    enable_gap_junctions: bool = True
    enable_neuromodulators: bool = True
    enable_5zone_mb: bool = True
    enable_pan_cns_plasticity: bool = True
    enable_glia_sleep: bool = True
    enable_3d_dendrites: bool = True
    enable_viscera_endocrine: bool = True
    enable_neuropeptides: bool = True
    enable_subms_hh: bool = False
    hh_substeps: int = 40
    enable_ephaptic: bool = True
    seed: int = 42
    data_dir: Path | str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    enable_quantal_noise: bool = False
    enable_spontaneous_minis: bool = False
    quantal_tbar_mode: str = "whole_axon"
    dendrite_topology: str = "4p4d"
    pharmacology: Any | None = None
    sex: SexType = "male"
    individual_seed: int | None = None
    individuality_config: Any | None = None
    enable_spatial_neuromod: bool = False
    spatial_neuromod_config: Any | None = None
    enable_lal_dn_plasticity: bool = False
    enable_opponent_z_wait: bool = False
    exploration_babble_ns: float = 0.0
    enable_multihop_and_disinh_plasticity: bool = True
    enable_structural_brp_plasticity: bool = True
    enable_bilateral_em_completeness_scaling: bool = True
    enable_intrinsic_cell_diversity: bool = True


@dataclass
class SensoryInput:
    """Multi-modal sensory & natural reinforcement inputs for `fly.step(...)`.

    Every field is optional (`None` / `0.0` falls back to natural ambient resting physiology):
      - `vision`: Grayscale `(H, W)` or RGB `(H, W, 3)` uint8/float32 image, OR `(2, 721)` hex array.
      - `ocelli`: Optional `(3,)` `[left, medial, right]` dorsal sky irradiance in `[0, 1]` (auto-derived from top of `vision` if `None`).
      - `audio`: Mono `(N,)` or stereo `(N, 2)` float32 pressure/velocity chunk for this step window.
      - `odor`: `(51,)` glomerulus concentration vector in `[0, 1]`, OR `dict[str, float]` mapping odorant/glomerulus names (e.g. `{"DA1": 0.8, "DM1": 0.6, "apple_cider_vinegar": 0.9}`).
      - `wind_vec`: `(2,)` `[wind_x_mps, wind_y_mps]` airflow vector deflecting antennal `JO-C/E`.
      - `temperature_c`: Ambient temperature in Celsius (`23.0` neutral; `>= 40.0` recruits acute `TrpA1`/`pain` heat nociceptors).
      - `humidity_rel`: Relative humidity in `[0, 1]` (`VP4/VP5` hygrosensors).
      - `tactile`: Optional `(6,)` per-leg external touch/substrate vibration in `[0, 1]`.
      - `sugar`: Natural appetitive reward in `[0, 1]` -> excites sweet `Gr5a/Gr64f` GRNs -> `SEZ` -> `PAM` reward DANs!
      - `water`: Natural thirst-quenching water reward in `[0, 1]` -> excites `ppk28` water GRNs -> `SEZ` -> `PAM` DANs.
      - `bitter`: Natural aversive punishment in `[0, 1]` -> excites `Gr66a` bitter GRNs -> `SEZ` -> `PPL1` punishment DANs!
      - `heat_nociception`: Thermal/mechano pain in `[0, 1]` -> excites `ppk/TrpA1` nociceptors -> ascending `SEZ/AN` -> `PPL1` DANs!
      - `custom_currents_pA`: Optional `dict[int | str, float]` direct somatic current injection (`bodyId`, `cell_type`, or group name).
    """

    vision: np.ndarray | None = None
    ocelli: np.ndarray | Sequence[float] | None = None
    sky_pol_angle_rad: float | np.ndarray | None = None
    sky_pol_degree: float = 0.0
    audio: np.ndarray | None = None
    odor: np.ndarray | Mapping[str, float] | None = None
    wind_vec: Sequence[float] | None = None
    gravity_vec: Sequence[float] | None = None
    temperature_c: float = 23.0
    humidity_rel: float = 0.55
    tactile: np.ndarray | Sequence[float] | None = None
    sugar: float = 0.0
    water: float = 0.0
    bitter: float = 0.0
    salt_mM: float = 0.0
    amino_acid: float = 0.0
    fatty_acid: float = 0.0
    sour_acid: float = 0.0
    carbonation: float = 0.0
    caloric_density: float | None = None
    food_hardness: float = 0.20
    tarsal_taste: np.ndarray | Sequence[float] | None = None
    tarsal_sweet: np.ndarray | Sequence[float] | None = None
    tarsal_bitter: np.ndarray | Sequence[float] | None = None
    body_dust: np.ndarray | Sequence[float] | float | None = None
    female_pheromone_7_11_hd: float = 0.0
    male_pheromone_7_t: float = 0.0
    heat_nociception: float = 0.0
    custom_currents_pA: Mapping[int | str, float] | None = None
    cva_pheromone: float = 0.0
    protein_ingest: float = 0.0
    crowding_drive: float = 0.0
    bristle_touch: Mapping[str, float] | np.ndarray | Sequence[float] | None = None


@dataclass
class LegPhysiology:
    """Continuous per-leg physiological readout (zero switches, thresholds, or game logic)."""

    leg_name: str
    ft_angle_rad: float = 0.0
    ft_vel_rad_s: float = 0.0
    coxa_pitch_rad: float = 0.0
    trochanter_angle_rad: float = 0.0
    tarsus_angle_rad: float = 0.0
    ti_flex_force_uN: float = 0.0
    ti_ext_force_uN: float = 0.0
    net_ft_torque_uNmm: float = 0.0
    ti_flex_rate_slow_hz: float = 0.0
    ti_flex_rate_inter_hz: float = 0.0
    ti_flex_rate_fast_hz: float = 0.0
    ti_ext_rate_slow_hz: float = 0.0
    ti_ext_rate_fast_hz: float = 0.0
    ground_force_uN: float = 0.0
    cs_load: float = 0.0
    feco_flex_activity: float = 0.0
    muscle_fatigue: float = 0.0


@dataclass
class MotorOutput:
    """Task-agnostic behavioral & actuator outputs across all `BodyMode` adapters.

    Works seamlessly for 2D/3D steering games, locomotion, button pressing, courtship, or RL:
      - `forward`: Continuous forward walking drive / ball velocity (`mm/s` in MuJoCo, normalized `[-0.5, 1.0]` in headless modes).
      - `turn`: Continuous yaw turning rate (`rad/s` or `[-1.0, +1.0]`, `< 0` left, `> 0` right).
      - `lateral`: Continuous side-stepping / strafe velocity.
      - `escape_jump`: Giant-Fiber (`DNp01`) + jump motor burst in `[0, 1]`.
      - `freeze_halt`: Halt / freezing command (`DNp09` / stopper pathways) in `[0, 1]`.
      - `groom`: Antennal / foreleg grooming command (`aDN1/aDN2/DNg11`) in `[0, 1]`.
      - `wing_left`, `wing_right`: Left/right wing steering / courtship pulse song drive in `[0, 1]`.
      - `proboscis_extension`: Feeding PER (`MN9` / feeding command) in `[0, 1]`.
      - `leg_flexion`: `(6,)` `[T1_L, T2_L, T1_R, T2_R, T3_L, T3_R]` net downward/flexion drive or contact force (`µN` in MuJoCo).
      - `leg_contacts`: `(6,)` boolean array indicating foot contact / switch press per leg.
      - `joint_angles_rad`: Optional `(42,)` 3D leg joint angles when `body` uses MuJoCo (`None` otherwise).
      - `body_pose`: Optional dict (`pos_mm`, `ball_rot_rad`, `ground_forces_uN`) from MuJoCo physics.
      - `custom_channels`: User-registered custom DN/MN readout channels (`dict[str, float]`).
    """

    forward: float = 0.0
    turn: float = 0.0
    lateral: float = 0.0
    escape_jump: float = 0.0
    freeze_halt: float = 0.0
    groom: float = 0.0
    wing_left: float = 0.0
    wing_right: float = 0.0
    proboscis_extension: float = 0.0
    leg_flexion: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float32))
    leg_contacts: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=bool))
    joint_angles_rad: np.ndarray | None = None
    body_pose: dict[str, Any] = field(default_factory=dict)
    custom_channels: dict[str, float] = field(default_factory=dict)
    leg_physiology: dict[str, LegPhysiology] = field(default_factory=dict)


@dataclass
class NeuralTelemetry:
    """Live biological observability snapshot from the simulated Drosophila CNS."""

    sim_time_ms: float
    total_spikes: int
    kc_active_fraction: float
    mbon_approach_rate_hz: float
    mbon_avoid_rate_hz: float
    pam_reward_da: float
    ppl1_aversive_da: float
    dpm_5ht_level: float
    orb2_ltm_mean: float
    cx_heading_rad: float  # Emergent Ellipsoid Body EPG compass bump angle in [-pi, pi]
    cx_bump_strength: float
    mean_atp: float = 1.0
    max_k_ext_mM: float = 4.5
    sleep_pressure: float = 0.0
    dfb_sleep_rate_hz: float = 0.0
    hunger_drive: float = 0.45
    circadian_hour: float = 2.0
    heart_rate_hz: float = 2.5
    branch_voltage_spread_mV: float = 0.0
    dn_rates_hz: dict[str, float] = field(default_factory=dict)
    recorded_traces: dict[str, np.ndarray] = field(default_factory=dict)
    lh_innate_valence: float = 0.0
    mb_learned_valence: float = 0.0
    net_olfactory_valence: float = 0.0
    cx_cue_weights_vis_pol_wind: tuple[float, float, float] = (1.0, 0.0, 0.0)
    pfna_wind_heading_rad: float = 0.0
    social_mode: str = "idle"
    optical_heating_delta_c: float = 0.0
    sex: str = "male"
    individual_seed: int | None = None
    er5_slow_wave_hz: float = 0.0
    er5_slow_wave_power: float = 0.0
    cibarial_pump_hz: float = 0.0
    nemuri_level: float = 0.0
    jh_hormone: float = 0.5
    ecdysone_20e: float = 0.12
    hsp70_level: float = 0.0
    chill_coma_paralysis: float = 0.0
    female_receptivity_state: float = 0.0
    oviposition_drive: float = 0.0
    pi_food_memory: float = 0.0
    pi_homing_active: bool = False


@dataclass
class FlyStepResult:
    """Returned by `fly.step(...)`: pairs behavioral `motor` outputs with live `telemetry`."""

    motor: MotorOutput
    telemetry: NeuralTelemetry

    # Convenient top-level shortcuts so `act = fly.step(...); act.turn, act.forward` works directly!
    @property
    def forward(self) -> float:
        return self.motor.forward

    @property
    def turn(self) -> float:
        return self.motor.turn

    @property
    def lateral(self) -> float:
        return self.motor.lateral

    @property
    def escape(self) -> float:
        return self.motor.escape_jump

    @property
    def leg_flexion(self) -> np.ndarray:
        return self.motor.leg_flexion

    @property
    def leg_contacts(self) -> np.ndarray:
        return self.motor.leg_contacts
