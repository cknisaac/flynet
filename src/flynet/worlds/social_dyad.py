"""Closed-loop Two-Fly *Drosophila* Social Dyad Engine (`TwoFlyDyad`).

Couples two living :class:`~flynet.FlyNet` organisms inside a shared
:class:`~flynet.worlds.arena_3d.FlyArena3D` across four simultaneous,
strictly causal sensory modalities every step:
  1. **3D Vision**: Each fly sees the conspecific's analytic 3D body ellipsoid
     silhouette + extended wing blades (azimuth, elevation, size, motion).
  2. **Near-Field `1/r^3` Dipole Bioacoustics** (:class:`WingBioacousticsSynth`):
     Phase-continuous `16 kHz` synthesis of canonical *D. melanogaster*
     `250 Hz / 35 ms IPI` courtship pulse song, `160 Hz` sine song, and `200 Hz`
     flight wingbeat, attenuated once by Bennet-Clark (1998)
     `(r_0 / max(r, r_0))^3` before stereophonic dipole projection onto the
     listener's `±45°` aristae (`project_point_source_stereo`).
  3. **Volatile `cVA` vs Contact CHC Chemosensation**:
     Downwind-advected `cVA` (`Or67d`/`DA1`, `~5-20 mm` range + close cuticular
     boundary layer) vs strictly contact-gated (`dist <= 4.0 mm`) non-volatile
     cuticular hydrocarbons (`7,11-HD` female aphrodisiac, `7-T` male aversive)
     and directional leg tactile contact (`dist <= 3.5 mm`).
  4. **Soft 3D Body Exclusion & Social Readout**:
     Elastic body separation (`d_min = 2.5 mm`, hard floor `2.0 mm`) with
     tangential sliding, Male–Female courtship receptivity & copulation
     acceptance (forward-compatible with native dimorphic female `vpo_open_drive`
     / `female_receptivity_state` / `rejection_drive` circuits), and Male–Male
     `cVA + 7-T` `Tk/aIPg` agonistic threat & lunge escalation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch

from flynet.inputs.audition import project_point_source_stereo
from flynet.types import FlyStepResult, MotorOutput

from .arena_3d import (
    Arena3DConfig,
    ConspecificBody,
    FlyArena3D,
    FlyPose3D,
    _pack_pcg64,
    _unpack_pcg64,
    evaluate_odor_plume_3d,
)

SexLiteral = Literal["male", "female"]

MALE_SEMI_AXES_MM: tuple[float, float, float] = (1.30, 0.50, 0.45)
FEMALE_SEMI_AXES_MM: tuple[float, float, float] = (1.45, 0.56, 0.50)
WING_ORIGIN_BODY_MM: np.ndarray = np.array([-0.15, 0.0, 0.22], dtype=np.float64)


# ---------------------------------------------------------------------------
# Configuration & Telemetry Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class DyadConfig:
    """Biophysical parameters for closed-loop :class:`TwoFlyDyad` interaction."""

    init_distance_mm: float = 6.0
    init_angle_a_rad: float = 0.0
    init_angle_b_rad: float = math.pi
    d_min_mm: float = 2.5
    collision_stiffness: float = 0.85
    hard_min_dist_mm: float = 2.0
    chc_contact_dist_mm: float = 4.0
    cva_range_still_mm: float = 8.0
    cva_plume_sigma0_mm: float = 3.5
    acoustic_r0_mm: float = 2.5
    acoustic_ref_amp: float = 1.35
    pulse_carrier_hz: float = 250.0
    pulse_ipi_ms: float = 35.0
    pulse_sigma_ms: float = 2.8
    sine_carrier_hz: float = 160.0
    wingbeat_hz: float = 200.0
    sample_rate_hz: int = 16000
    copulation_dist_mm: float = 3.5
    copulation_bearing_deg: float = 50.0
    copulation_receptivity_thresh: float = 0.45
    copulation_hold_ms: float = 100.0
    enable_post_copulatory_satiety: bool = False
    female_mated: bool = False
    seed: int = 42


@dataclass
class DyadStepResult:
    """Complete closed-loop social, kinematic, acoustic, and chemosensory telemetry per step."""

    step_index: int
    sim_time_ms: float
    res_a: FlyStepResult
    res_b: FlyStepResult
    pose_a: FlyPose3D
    pose_b: FlyPose3D
    distance_mm: float
    bearing_a_to_b_rad: float
    bearing_b_to_a_rad: float
    a_social_mode: str
    b_social_mode: str
    acoustic_db_at_a: float
    acoustic_db_at_b: float
    cva_at_a: float
    cva_at_b: float
    chc_7_11_hd_at_a: float
    chc_7_t_at_a: float
    chc_7_11_hd_at_b: float
    chc_7_t_at_b: float
    female_receptivity: float
    copulation_accepted: bool
    collision_active: bool


# ---------------------------------------------------------------------------
# Phase-Continuous Near-Field 1/r^3 Dipole Bioacoustics Synthesizer
# ---------------------------------------------------------------------------
class WingBioacousticsSynth:
    """Phase-continuous `16 kHz` *Drosophila* wing song synthesizer with `1/r^3` dipole projection.

    Synthesizes canonical *D. melanogaster* pulse song (`250 Hz` carrier, `35 ms` IPI,
    Gaussian envelope `sigma = 2.8 ms`), sine song (`160 Hz`), and flight wingbeat
    (`200 Hz` + `400 Hz` 2nd harmonic). Applies Bennet-Clark (1998) near-field particle-velocity
    attenuation `(r_0 / max(r, r_0))^3` **once** before calling
    :func:`~flynet.inputs.audition.project_point_source_stereo` so there is zero double-attenuation.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = 16000,
        r0_mm: float = 2.5,
        ref_amp: float = 1.35,
        pulse_carrier_hz: float = 250.0,
        pulse_ipi_ms: float = 35.0,
        pulse_sigma_ms: float = 2.8,
        sine_carrier_hz: float = 160.0,
        wingbeat_hz: float = 200.0,
    ) -> None:
        self.sample_rate_hz = max(4000, int(sample_rate_hz))
        self.r0_mm = max(0.5, float(r0_mm))
        self.ref_amp = max(0.0, float(ref_amp))
        self.pulse_carrier_hz = float(pulse_carrier_hz)
        self.pulse_ipi_ms = max(5.0, float(pulse_ipi_ms))
        self.pulse_sigma_ms = max(0.5, float(pulse_sigma_ms))
        self.sine_carrier_hz = float(sine_carrier_hz)
        self.wingbeat_hz = float(wingbeat_hz)
        self.reset()

    def reset(self) -> None:
        """Reset all continuous carrier phases and IPI clock to `0.0`."""
        self.pulse_phase_rad: float = 0.0
        self.sine_phase_rad: float = 0.0
        self.wing_phase_rad: float = 0.0
        self.ipi_clock_ms: float = 0.0

    def attenuation_gain(self, distance_mm: float) -> float:
        """Bennet-Clark (1998) near-field dipole particle-velocity amplitude factor `(r0 / max(r, r0))^3`."""
        r_eff = max(float(distance_mm), self.r0_mm)
        ratio = self.r0_mm / r_eff
        return float(ratio * ratio * ratio)

    def synthesize_mono(
        self,
        step_ms: float,
        *,
        u_pulse: float = 0.0,
        u_sine: float = 0.0,
        u_flight: float = 0.0,
    ) -> np.ndarray:
        """Synthesize a phase-continuous `(N,) float32` mono particle-velocity chunk at source `r0`."""
        n_samp = max(1, int(round(float(step_ms) * self.sample_rate_hz / 1000.0)))
        dt_s = 1.0 / float(self.sample_rate_hz)
        dt_ms = 1000.0 * dt_s
        k = np.arange(n_samp, dtype=np.float64)
        mono = np.zeros(n_samp, dtype=np.float64)

        up = max(0.0, min(1.5, float(u_pulse)))
        us = max(0.0, min(1.5, float(u_sine)))
        uf = max(0.0, min(1.5, float(u_flight)))

        if up > 0.10 and up >= us:
            ipi = self.pulse_ipi_ms
            t_center = 0.5 * ipi
            t_ipi = (self.ipi_clock_ms + k * dt_ms) % ipi
            # Circular signed distance to pulse peak -> zero wrap discontinuity
            d_t = ((t_ipi - t_center + 0.5 * ipi) % ipi) - 0.5 * ipi
            env = np.exp(-0.5 * (d_t / self.pulse_sigma_ms) ** 2)
            phi_p = self.pulse_phase_rad + (2.0 * math.pi * self.pulse_carrier_hz * dt_s) * k
            mono += (self.ref_amp * up) * env * np.sin(phi_p)
        elif us > 0.10 and us > up:
            phi_s = self.sine_phase_rad + (2.0 * math.pi * self.sine_carrier_hz * dt_s) * k
            mono += (0.85 * self.ref_amp * us) * np.sin(phi_s)

        if uf > 0.15:
            phi_w = self.wing_phase_rad + (2.0 * math.pi * self.wingbeat_hz * dt_s) * k
            mono += (0.72 * self.ref_amp * uf) * (0.85 * np.sin(phi_w) + 0.22 * np.sin(2.0 * phi_w))

        # Always advance continuous oscillator phases for click-free resumption across chunks
        two_pi = 2.0 * math.pi
        self.pulse_phase_rad = (self.pulse_phase_rad + two_pi * self.pulse_carrier_hz * n_samp * dt_s) % two_pi
        self.sine_phase_rad = (self.sine_phase_rad + two_pi * self.sine_carrier_hz * n_samp * dt_s) % two_pi
        self.wing_phase_rad = (self.wing_phase_rad + two_pi * self.wingbeat_hz * n_samp * dt_s) % two_pi
        self.ipi_clock_ms = (self.ipi_clock_ms + n_samp * dt_ms) % self.pulse_ipi_ms

        return mono.astype(np.float32)

    def project_stereo(
        self,
        mono_pcm: np.ndarray,
        *,
        distance_mm: float,
        azimuth_aud_deg: float,
        elevation_deg: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        """Apply single `1/r^3` near-field attenuation + stereo arista dipole projection; return `(stereo, dB_SVL)`."""
        m = np.asarray(mono_pcm, dtype=np.float64).reshape(-1)
        if m.size == 0:
            return np.zeros((0, 2), dtype=np.float32), 20.0
        g_nf = self.attenuation_gain(distance_mm)
        m_att = m * g_nf
        if not np.any(m_att):
            return np.zeros((m.size, 2), dtype=np.float32), 20.0

        stereo = project_point_source_stereo(
            m_att,
            azimuth_deg=float(azimuth_aud_deg),
            distance_mm=max(1.0, float(distance_mm)),
            elevation_deg=float(elevation_deg),
            sample_rate_hz=self.sample_rate_hz,
        )
        u_rms = float(np.sqrt(np.mean(m_att * m_att)))
        db_svl = max(20.0, 20.0 * math.log10(max(u_rms, 1e-5) / 0.5) + 88.0)
        return stereo, float(db_svl)

    def step_emitter_to_listener(
        self,
        step_ms: float,
        *,
        u_pulse: float = 0.0,
        u_sine: float = 0.0,
        u_flight: float = 0.0,
        distance_mm: float = 3.0,
        azimuth_aud_deg: float = 0.0,
        elevation_deg: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        """Synthesize mono waveform and project to listener's stereo aristae in one call."""
        mono = self.synthesize_mono(step_ms, u_pulse=u_pulse, u_sine=u_sine, u_flight=u_flight)
        return self.project_stereo(
            mono,
            distance_mm=distance_mm,
            azimuth_aud_deg=azimuth_aud_deg,
            elevation_deg=elevation_deg,
        )

    def phase_vector(self) -> np.ndarray:
        """Pack continuous oscillator phases into a `(4,) float64` array."""
        return np.array(
            [self.pulse_phase_rad, self.sine_phase_rad, self.wing_phase_rad, self.ipi_clock_ms],
            dtype=np.float64,
        )

    def set_phase_vector(self, vec: Sequence[float] | np.ndarray) -> None:
        v = np.asarray(vec, dtype=np.float64).reshape(-1)
        if v.size < 4:
            raise ValueError(f"Expected 4-element acoustic phase vector, got {v.size}")
        self.pulse_phase_rad = float(v[0])
        self.sine_phase_rad = float(v[1])
        self.wing_phase_rad = float(v[2])
        self.ipi_clock_ms = float(v[3])


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _detect_fly_sex(
    fly: Any,
    override: SexLiteral | None,
    default: SexLiteral,
) -> SexLiteral:
    if override is not None:
        s = str(override).strip().lower()
        if s in ("male", "female"):
            return s  # type: ignore[return-value]
        raise ValueError(f"sex must be 'male' or 'female', got {override!r}")
    raw = getattr(fly, "sex", getattr(getattr(fly, "config", None), "sex", None))
    if raw is not None:
        s = str(raw).strip().lower()
        if s in ("male", "female"):
            return s  # type: ignore[return-value]
    return default


def _read_scalar_attr(obj: Any, *names: str) -> float | None:
    if obj is None:
        return None
    for nm in names:
        if hasattr(obj, nm):
            val = getattr(obj, nm)
            if isinstance(val, torch.Tensor):
                if val.numel() > 0:
                    return float(val.reshape(-1)[0].item())
            else:
                try:
                    return float(val)
                except (TypeError, ValueError):
                    continue
    return None


def _has_native_female_circuit(fly: Any) -> bool:
    """True only when `fly` is actively running a female sexually dimorphic circuit."""
    pep = getattr(fly, "peptides", None)
    pep_sex = getattr(pep, "sex", None)
    if pep_sex is not None:
        return str(pep_sex).strip().lower() == "female"
    fly_sex = getattr(fly, "sex", getattr(getattr(fly, "config", None), "sex", None))
    if fly_sex is not None:
        return str(fly_sex).strip().lower() == "female"
    if pep is not None:
        for nm in ("vpo_open_drive", "vpo_dn_drive", "female_receptivity_state", "female_receptivity"):
            if hasattr(pep, nm):
                return True
    return False


def _directional_tactile_6(distance_mm: float, bearing_rad: float, contact_radius_mm: float = 3.5) -> np.ndarray | None:
    """Map close-range conspecific bump onto `LEG_NAMES_6 = (T1_L, T2_L, T1_R, T2_R, T3_L, T3_R)`."""
    if distance_mm > contact_radius_mm:
        return None
    amp = float(np.clip((contact_radius_mm - distance_mm) / 1.0, 0.15, 1.0))
    tact = np.zeros(6, dtype=np.float32)
    b_deg = math.degrees(bearing_rad)
    s_b = math.sin(bearing_rad)  # >0 Left, <0 Right
    if abs(b_deg) <= 60.0:
        tact[0] = float(np.clip(amp * (0.65 + 0.35 * s_b), 0.0, 1.0))  # T1_L
        tact[2] = float(np.clip(amp * (0.65 - 0.35 * s_b), 0.0, 1.0))  # T1_R
    elif 60.0 < b_deg <= 120.0:
        tact[1] = amp                  # T2_L
        tact[0] = 0.40 * amp           # T1_L
    elif -120.0 <= b_deg < -60.0:
        tact[3] = amp                  # T2_R
        tact[2] = 0.40 * amp           # T1_R
    else:
        tact[4] = float(np.clip(amp * (0.65 + 0.35 * s_b), 0.0, 1.0))  # T3_L
        tact[5] = float(np.clip(amp * (0.65 - 0.35 * s_b), 0.0, 1.0))  # T3_R
    return tact


def _merge_cva_payload(
    base_odor: Any,
    cva_val: float,
    cva_grad_lr: float,
    chi_cva: float,
    enable_filaments: bool,
    *,
    use_explicit_stereo: bool = False,
) -> Any:
    """Merge volatile `cVA_pheromone` into an arena odor payload without mutating inputs."""
    if cva_val <= 1e-4:
        return base_odor
    if base_odor is None:
        if enable_filaments:
            return {
                "plume": {"cVA_pheromone": float(cva_val)},
                "intermittency": float(chi_cva),
                "gradient_lr": float(cva_grad_lr),
            }
        if use_explicit_stereo:
            return {
                "left": {"cVA_pheromone": float(cva_val * (1.0 + cva_grad_lr))},
                "right": {"cVA_pheromone": float(cva_val * (1.0 - cva_grad_lr))},
            }
        return {"cVA_pheromone": float(cva_val)}
    if isinstance(base_odor, Mapping):
        if "plume" in base_odor:
            out = dict(base_odor)
            pl = dict(base_odor["plume"]) if isinstance(base_odor["plume"], Mapping) else {}
            pl["cVA_pheromone"] = max(float(pl.get("cVA_pheromone", 0.0)), float(cva_val))
            out["plume"] = pl
            out["intermittency"] = max(float(out.get("intermittency", 0.05)), float(chi_cva))
            if abs(float(out.get("gradient_lr", 0.0))) < abs(cva_grad_lr):
                out["gradient_lr"] = float(cva_grad_lr)
            return out
        if "left" in base_odor or "right" in base_odor:
            out = dict(base_odor)
            l_d = dict(out.get("left") or {})
            r_d = dict(out.get("right") or {})
            l_d["cVA_pheromone"] = max(float(l_d.get("cVA_pheromone", 0.0)), float(cva_val * (1.0 + cva_grad_lr)))
            r_d["cVA_pheromone"] = max(float(r_d.get("cVA_pheromone", 0.0)), float(cva_val * (1.0 - cva_grad_lr)))
            out["left"] = l_d
            out["right"] = r_d
            return out
        out = dict(base_odor)
        out["cVA_pheromone"] = max(float(out.get("cVA_pheromone", 0.0)), float(cva_val))
        return out
    return base_odor


def _pack_fly_to_arrays(fly: Any, prefix: str) -> dict[str, np.ndarray]:
    """Serialize a `FlyNet` organism into strictly pickle-free prefixed NumPy arrays."""
    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir) / "fly.npz"
        fly.save(p, compressed=False)
        with np.load(p, allow_pickle=False) as z:
            return {f"{prefix}{k}": z[k].copy() for k in z.files}


def _load_fly_from_arrays(fly: Any, d: Mapping[str, np.ndarray], prefix: str) -> bool:
    """Restore a `FlyNet` organism from prefixed NumPy arrays (`allow_pickle=False`)."""
    plen = len(prefix)
    sub = {k[plen:]: np.asarray(v) for k, v in d.items() if k.startswith(prefix)}
    if not sub:
        return False
    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir) / "fly.npz"
        with open(p, "wb") as fh:
            np.savez(fh, **sub)
        fly.load(p)
    return True


# ---------------------------------------------------------------------------
# TwoFlyDyad — Simultaneous Closed-Loop Multi-Animal Engine
# ---------------------------------------------------------------------------
class TwoFlyDyad:
    """Closed-loop two-fly *Drosophila* social interaction engine (courtship & aggression)."""

    def __init__(
        self,
        fly_a: Any,
        fly_b: Any,
        arena: FlyArena3D | None = None,
        *,
        config: DyadConfig | None = None,
        sex_a: SexLiteral | None = None,
        sex_b: SexLiteral | None = None,
        pose_a: FlyPose3D | None = None,
        pose_b: FlyPose3D | None = None,
    ) -> None:
        self.fly_a = fly_a
        self.fly_b = fly_b
        self.config: DyadConfig = config if config is not None else DyadConfig()
        self.arena: FlyArena3D = (
            arena
            if arena is not None
            else FlyArena3D(Arena3DConfig(radius_mm=30.0, seed=self.config.seed))
        )
        self.sex_a: SexLiteral = _detect_fly_sex(fly_a, sex_a, default="male")
        self.sex_b: SexLiteral = _detect_fly_sex(fly_b, sex_b, default="female")

        self.synth_a = WingBioacousticsSynth(
            sample_rate_hz=self.config.sample_rate_hz,
            r0_mm=self.config.acoustic_r0_mm,
            ref_amp=self.config.acoustic_ref_amp,
            pulse_carrier_hz=self.config.pulse_carrier_hz,
            pulse_ipi_ms=self.config.pulse_ipi_ms,
            pulse_sigma_ms=self.config.pulse_sigma_ms,
            sine_carrier_hz=self.config.sine_carrier_hz,
            wingbeat_hz=self.config.wingbeat_hz,
        )
        self.synth_b = WingBioacousticsSynth(
            sample_rate_hz=self.config.sample_rate_hz,
            r0_mm=self.config.acoustic_r0_mm,
            ref_amp=self.config.acoustic_ref_amp,
            pulse_carrier_hz=self.config.pulse_carrier_hz,
            pulse_ipi_ms=self.config.pulse_ipi_ms,
            pulse_sigma_ms=self.config.pulse_sigma_ms,
            sine_carrier_hz=self.config.sine_carrier_hz,
            wingbeat_hz=self.config.wingbeat_hz,
        )

        # Cache auditory & social cell-type indices once for zero-overhead female receptivity readout
        self._idx_a = self._resolve_social_indices(fly_a)
        self._idx_b = self._resolve_social_indices(fly_b)
        self._rng = np.random.default_rng(self.config.seed + 77)

        self._init_pose_a = pose_a.copy() if pose_a is not None else None
        self._init_pose_b = pose_b.copy() if pose_b is not None else None
        self.reset(reset_flies=False)

    @staticmethod
    def _resolve_social_indices(fly: Any) -> dict[str, torch.Tensor]:
        eng = getattr(fly, "engine", None)
        if eng is None or not hasattr(eng, "resolve_indices"):
            return {}
        dev = eng.device
        out: dict[str, torch.Tensor] = {}
        for name in ("aPN1", "vPN1", "pC1a", "vpoDN"):
            try:
                idx = np.asarray(eng.resolve_indices(name), dtype=np.int64)
            except Exception:
                idx = np.zeros(0, dtype=np.int64)
            out[name] = torch.as_tensor(idx, dtype=torch.long, device=dev)
        return out

    def reset(
        self,
        *,
        reset_flies: bool = False,
        pose_a: FlyPose3D | None = None,
        pose_b: FlyPose3D | None = None,
    ) -> None:
        """Reset poses, acoustic oscillator phases, receptivity state, and optionally both flies."""
        if reset_flies:
            self.fly_a.reset()
            self.fly_b.reset()
        self.arena.reset()
        self.synth_a.reset()
        self.synth_b.reset()
        self._rng = np.random.default_rng(self.config.seed + 77)

        half_d = 0.5 * self.config.init_distance_mm
        z0 = self.arena.config.stand_height_mm
        if pose_a is not None:
            self.pose_a = pose_a.copy()
        elif self._init_pose_a is not None:
            self.pose_a = self._init_pose_a.copy()
        else:
            self.pose_a = FlyPose3D(x_mm=-half_d, y_mm=0.0, z_mm=z0, yaw_rad=self.config.init_angle_a_rad)

        if pose_b is not None:
            self.pose_b = pose_b.copy()
        elif self._init_pose_b is not None:
            self.pose_b = self._init_pose_b.copy()
        else:
            self.pose_b = FlyPose3D(x_mm=+half_d, y_mm=0.0, z_mm=z0, yaw_rad=self.config.init_angle_b_rad)

        self.step_index: int = 0
        self.sim_time_ms: float = 0.0
        self._female_receptivity: float = 0.0
        self._copulation_hold_ms: float = 0.0
        self._copulation_accepted: bool = False
        self._female_mated: bool = bool(self.config.female_mated)
        self._fem_apn1_ema: float = 0.0
        self._fem_pc1a_ema: float = 0.0

        # Sync initial mated post-copulatory Sex Peptide state into any native sex="female" organism
        if self._female_mated:
            for fly, sex in ((self.fly_a, self.sex_a), (self.fly_b, self.sex_b)):
                if sex == "female" and _has_native_female_circuit(fly):
                    self._deliver_native_female_sex_peptide(fly, equilibrate_silencing=True)

        # Snapshot scalars carried across steps for exact simultaneous causality & 0.0-drift checkpoints:
        # [wing_l, wing_r, flight_power_uW, body_pulse_env, body_sine_env, prev_escape_jump]
        self._snap_a: np.ndarray = np.zeros(6, dtype=np.float64)
        self._snap_b: np.ndarray = np.zeros(6, dtype=np.float64)

    @staticmethod
    def _extract_motor_snap(motor: MotorOutput) -> np.ndarray:
        bp = motor.body_pose if isinstance(motor.body_pose, Mapping) else {}
        return np.array(
            [
                float(motor.wing_left),
                float(motor.wing_right),
                float(bp.get("flight_power_uW", 0.0)),
                float(bp.get("song_pulse_env", 0.0)),
                float(bp.get("song_sine_env", 0.0)),
                float(motor.escape_jump),
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _build_conspecific_body(
        pose: FlyPose3D,
        sex: SexLiteral,
        fly: Any,
        snap: np.ndarray,
        bearing_to_partner_rad: float,
        fly_id: int,
    ) -> ConspecificBody:
        semi = FEMALE_SEMI_AXES_MM if sex == "female" else MALE_SEMI_AXES_MM
        w_l = float(snap[0])
        w_r = float(snap[1])
        pep = getattr(fly, "peptides", None)
        if sex == "male" and pep is not None:
            u_song = max(float(getattr(pep, "song_pulse_drive", 0.0)), float(getattr(pep, "song_sine_drive", 0.0)))
            if u_song > 0.15:
                # Male extends the wing closer to the female during unilateral courtship singing
                if bearing_to_partner_rad >= 0.0:
                    w_l = max(w_l, u_song)
                else:
                    w_r = max(w_r, u_song)
            u_thr = float(getattr(pep, "agg_threat_drive", 0.0))
            if u_thr > 0.15:
                # Bilateral wing-threat display during male-male agonistic escalation
                w_l = max(w_l, u_thr)
                w_r = max(w_r, u_thr)

        return ConspecificBody(
            pos_mm=(pose.x_mm, pose.y_mm, pose.z_mm),
            yaw_rad=pose.yaw_rad,
            pitch_rad=pose.pitch_rad,
            roll_rad=pose.roll_rad,
            semi_axes_mm=semi,
            wing_ext_l=w_l,
            wing_ext_r=w_r,
            fly_id=fly_id,
        )

    def _compute_emission_drives(
        self,
        fly: Any,
        pose: FlyPose3D,
        sex: SexLiteral,
        snap: np.ndarray,
    ) -> tuple[float, float, float]:
        """Extract `(u_pulse, u_sine, u_flight)` bioacoustic drives for an emitter fly."""
        w_l, w_r, fl_pw, bp_pulse, bp_sine = float(snap[0]), float(snap[1]), float(snap[2]), float(snap[3]), float(snap[4])
        if sex == "female":
            u_pulse = 0.0
            u_sine = 0.0
        else:
            pep = getattr(fly, "peptides", None)
            u_pulse = max(float(getattr(pep, "song_pulse_drive", 0.0)) if pep is not None else 0.0, bp_pulse)
            u_sine = max(float(getattr(pep, "song_sine_drive", 0.0)) if pep is not None else 0.0, bp_sine)

        if pose.is_flying:
            u_flight = 1.0
        elif fl_pw > 1.0:
            u_flight = min(1.0, fl_pw / 18.0)
        else:
            u_flight = 0.0
        return float(u_pulse), float(u_sine), float(u_flight)

    def _sample_cva_for_listener(
        self,
        emitter_pose: FlyPose3D,
        emitter_sex: SexLiteral,
        listener_pose: FlyPose3D,
    ) -> tuple[float, float, float]:
        """Sample volatile `cVA` (`Or67d`/`DA1`) concentration, bilateral gradient & intermittency."""
        if emitter_sex == "male":
            q_cva = 1.0
        elif self._female_mated:
            q_cva = 0.65
        else:
            return 0.0, 0.0, 0.05

        cfg = self.config
        p_src = emitter_pose.pos_mm
        p_c, p_l, p_r = listener_pose.antenna_positions_mm()
        wind = self.arena.wind_world_m_s
        diff = min(self.arena.config.plume_diffusivity_mm2_s, 180.0)

        c_c, x_par, r_perp, sig = evaluate_odor_plume_3d(
            p_c, p_src, wind,
            source_strength=q_cva,
            sigma0_mm=cfg.cva_plume_sigma0_mm,
            diffusivity_mm2_s=diff,
            sigma_still_mm=cfg.cva_range_still_mm,
            lambda_up_mm=4.0,
            near_body_bl_scale=0.65,
            near_body_bl_sigma_mm=2.4,
        )
        c_l, _, _, _ = evaluate_odor_plume_3d(
            p_l, p_src, wind,
            source_strength=q_cva,
            sigma0_mm=cfg.cva_plume_sigma0_mm,
            diffusivity_mm2_s=diff,
            sigma_still_mm=cfg.cva_range_still_mm,
            lambda_up_mm=4.0,
            near_body_bl_scale=0.65,
            near_body_bl_sigma_mm=2.4,
        )
        c_r, _, _, _ = evaluate_odor_plume_3d(
            p_r, p_src, wind,
            source_strength=q_cva,
            sigma0_mm=cfg.cva_plume_sigma0_mm,
            diffusivity_mm2_s=diff,
            sigma_still_mm=cfg.cva_range_still_mm,
            lambda_up_mm=4.0,
            near_body_bl_scale=0.65,
            near_body_bl_sigma_mm=2.4,
        )
        grad_lr = float(np.clip((c_l - c_r) / (c_l + c_r + 1e-6), -0.85, 0.85))
        if x_par > -4.0:
            chi = self.arena.config.plume_max_intermittency * math.exp(
                -(r_perp * r_perp) / max(2.0 * (1.25 * sig) ** 2, 1e-6)
            )
            chi_cva = float(np.clip(chi, 0.15, 0.90))
        else:
            chi_cva = 0.20
        return float(np.clip(c_c, 0.0, 1.5)), grad_lr, chi_cva

    def _compute_contact_chc(
        self,
        distance_mm: float,
        listener_bearing_rad: float,
        partner_sex: SexLiteral,
    ) -> tuple[float, float]:
        """Compute strictly contact-gated (`dist <= 4.0 mm`) `(chc_7_11_hd, chc_7_t)`."""
        cfg = self.config
        if distance_mm > cfg.chc_contact_dist_mm:
            return 0.0, 0.0
        denom = max(0.25, cfg.chc_contact_dist_mm - cfg.d_min_mm)
        prox = float(np.clip((cfg.chc_contact_dist_mm - distance_mm) / denom, 0.25, 1.0))
        tap_dir = 0.40 + 0.60 * max(0.0, math.cos(listener_bearing_rad))
        s_chc = float(np.clip(prox * tap_dir, 0.0, 1.0))
        if partner_sex == "female":
            return s_chc, 0.0
        return 0.0, s_chc

    def _resolve_body_collision(self) -> bool:
        """Apply symmetric elastic 3D body exclusion (`d_min=2.5 mm`, hard floor `2.0 mm`) + tangential slide."""
        cfg = self.config
        pa = self.pose_a.pos_mm
        pb = self.pose_b.pos_mm
        delta = pb - pa
        dist = float(np.linalg.norm(delta))
        if dist >= cfg.d_min_mm:
            return False

        if dist > 1e-6:
            n_hat = delta / dist
        else:
            n_hat = np.array([math.cos(self.pose_a.yaw_rad), math.sin(self.pose_a.yaw_rad), 0.0], dtype=np.float64)

        pen_soft = cfg.d_min_mm - dist
        pen_hard = max(0.0, cfg.hard_min_dist_mm - dist)
        push = max(0.5 * cfg.collision_stiffness * pen_soft, 0.5 * pen_hard)

        self.pose_a.x_mm -= float(push * n_hat[0])
        self.pose_a.y_mm -= float(push * n_hat[1])
        self.pose_a.z_mm -= float(push * n_hat[2])
        self.pose_b.x_mm += float(push * n_hat[0])
        self.pose_b.y_mm += float(push * n_hat[1])
        self.pose_b.z_mm += float(push * n_hat[2])

        self.arena.enforce_arena_bounds(self.pose_a)
        self.arena.enforce_arena_bounds(self.pose_b)

        # Guarantee hard floor even after ground/wall clamp
        delta2 = self.pose_b.pos_mm - self.pose_a.pos_mm
        dist2 = float(np.linalg.norm(delta2))
        if dist2 < cfg.hard_min_dist_mm:
            dxy = math.hypot(float(delta2[0]), float(delta2[1]))
            if dxy > 1e-6:
                nx, ny = float(delta2[0]) / dxy, float(delta2[1]) / dxy
            else:
                nx, ny = 1.0, 0.0
            need = 0.5 * (cfg.hard_min_dist_mm - dist2 + 1e-3)
            self.pose_a.x_mm -= need * nx
            self.pose_a.y_mm -= need * ny
            self.pose_b.x_mm += need * nx
            self.pose_b.y_mm += need * ny
            self.arena.enforce_arena_bounds(self.pose_a)
            self.arena.enforce_arena_bounds(self.pose_b)

        # Project out inward normal velocity while preserving smooth tangential sliding
        v_rel = self.pose_b.vel_mm_s - self.pose_a.vel_mm_s
        vn = float(np.dot(v_rel, n_hat))
        if vn < 0.0:
            self.pose_a.vx_mm_s += float(0.5 * vn * n_hat[0])
            self.pose_a.vy_mm_s += float(0.5 * vn * n_hat[1])
            self.pose_a.vz_mm_s += float(0.5 * vn * n_hat[2])
            self.pose_b.vx_mm_s -= float(0.5 * vn * n_hat[0])
            self.pose_b.vy_mm_s -= float(0.5 * vn * n_hat[1])
            self.pose_b.vz_mm_s -= float(0.5 * vn * n_hat[2])
        return True

    @staticmethod
    def _deliver_native_female_sex_peptide(fly: Any, *, equilibrate_silencing: bool = False) -> None:
        """Deliver male seminal Sex Peptide (SP) to a native `sex="female"` FlyNet organism."""
        if not _has_native_female_circuit(fly):
            return
        visc = getattr(fly, "viscera", None)
        cur_sp = float(getattr(visc, "sex_peptide_level", 0.0)) if visc is not None else 0.0
        fly_cfg_sex = str(getattr(getattr(fly, "config", None), "sex", "female")).strip().lower()
        if cur_sp < 0.99:
            if hasattr(fly, "deliver_sex_peptide") and fly_cfg_sex == "female":
                fly.deliver_sex_peptide(1.0)
            elif visc is not None and getattr(visc, "sex", None) == "female" and hasattr(visc, "deliver_sex_peptide"):
                visc.deliver_sex_peptide(1.0)
        if equilibrate_silencing:
            if visc is not None and getattr(visc, "sex", None) == "female":
                sp_v = float(getattr(visc, "sex_peptide_level", 0.0))
                if sp_v > 0.0:
                    sil_eq = 1.0 - (1.0 / (1.0 + (sp_v / 0.25) ** 2))
                    if hasattr(visc, "_spr_sag_silencing"):
                        visc._spr_sag_silencing = max(float(visc._spr_sag_silencing), sil_eq)
                    if hasattr(visc, "_mating_drive"):
                        visc._mating_drive = max(0.0, min(1.0, 1.0 - float(visc._spr_sag_silencing)))
            pep = getattr(fly, "peptides", None)
            if pep is not None and hasattr(pep, "_female_state"):
                pep._female_state[0] = 0.0
                pep._female_state[2] = 0.0

    @staticmethod
    def _mean_group_rate_hz(fly: Any, idx_t: torch.Tensor | None) -> float:
        if idx_t is None or idx_t.numel() == 0:
            return 0.0
        eng = getattr(fly, "engine", None)
        if eng is None or not hasattr(eng, "last_spikes"):
            return 0.0
        dt_ms = max(0.1, float(getattr(fly.config, "dt_ms", 1.0)))
        return float(eng.last_spikes.index_select(0, idx_t).mean().item()) * (1000.0 / dt_ms)

    def _update_female_receptivity_and_copulation(
        self,
        *,
        step_ms: int,
        distance_mm: float,
        bearing_a_to_b: float,
        bearing_b_to_a: float,
        cva_at_a: float,
        cva_at_b: float,
    ) -> tuple[float, bool]:
        """Update female receptivity (`vpoDN`/`pC1a`/auditory+`cVA`) and copulation acceptance."""
        if self.sex_a == self.sex_b:
            self._female_receptivity = 0.0
            self._copulation_hold_ms = 0.0
            self._copulation_accepted = False
            return 0.0, False

        if self.sex_a == "male":
            fly_m, fly_f = self.fly_a, self.fly_b
            idx_f = self._idx_b
            bearing_m_to_f = bearing_a_to_b
            cva_at_f = cva_at_b
        else:
            fly_m, fly_f = self.fly_b, self.fly_a
            idx_f = self._idx_a
            bearing_m_to_f = bearing_b_to_a
            cva_at_f = cva_at_a

        pep_f = getattr(fly_f, "peptides", None)
        use_native_female = _has_native_female_circuit(fly_f)
        native_vpo = _read_scalar_attr(pep_f, "vpo_open_drive", "vpo_dn_drive") if use_native_female else None
        native_rec = _read_scalar_attr(pep_f, "female_receptivity_state", "female_receptivity") if use_native_female else None
        native_rej = _read_scalar_attr(pep_f, "rejection_drive") if use_native_female else None

        a_ema = -math.expm1(-float(step_ms) / 120.0)
        apn1_hz = self._mean_group_rate_hz(fly_f, idx_f.get("aPN1"))
        vpn1_hz = self._mean_group_rate_hz(fly_f, idx_f.get("vPN1"))
        pc1a_hz = self._mean_group_rate_hz(fly_f, idx_f.get("pC1a"))
        self._fem_apn1_ema += a_ema * (max(apn1_hz, vpn1_hz) - self._fem_apn1_ema)
        self._fem_pc1a_ema += a_ema * (pc1a_hz - self._fem_pc1a_ema)

        if use_native_female and (native_vpo is not None or native_rec is not None):
            rec_raw = max(native_vpo or 0.0, native_rec or 0.0) - 0.50 * (native_rej or 0.0)
            if self._female_mated:
                rec_raw = min(rec_raw, 0.10)
            self._female_receptivity = float(np.clip(rec_raw, 0.0, 1.0))
        else:
            # Biological fallback on single-sex connectome: integrate female Hopf 35 ms IPI resonance +
            # aPN1/vPN1/pC1a auditory circuit + pro-receptive male cVA (tau_rise = 400 ms)
            aud_f = getattr(fly_f, "audition_port", None)
            ipi_gate = float(np.max(getattr(aud_f, "_ipi_gate_lr", np.zeros(2)))) if aud_f is not None else 0.0
            sine_rms2 = float(np.max(getattr(aud_f, "_b_sine_rms2", np.zeros(2)))) if aud_f is not None else 0.0
            pulse_rms2 = float(np.max(getattr(aud_f, "_b_pulse_rms2", np.zeros(2)))) if aud_f is not None else 0.0
            sine_rms = math.sqrt(max(0.0, sine_rms2))
            pulse_rms = math.sqrt(max(0.0, pulse_rms2))

            sig_ipi = float(np.clip(ipi_gate / 0.10, 0.0, 1.0))
            sig_pulse_env = float(np.clip((pulse_rms - 35e-9) / 140e-9, 0.0, 1.0))
            sig_sine = float(np.clip((sine_rms - 35e-9) / 140e-9, 0.0, 1.0))
            sig_apn1 = float(np.clip(self._fem_apn1_ema / 22.0, 0.0, 1.0))
            sig_pc1a = float(np.clip(self._fem_pc1a_ema / 18.0, 0.0, 1.0))

            aud_sig = max(sig_ipi, 0.78 * sig_pulse_env, 0.65 * sig_sine, sig_apn1)
            cva_sig = float(np.clip(cva_at_f, 0.0, 1.0))
            rec_drive = 0.85 * aud_sig + 0.30 * cva_sig * (0.25 + 0.75 * aud_sig) + 0.25 * sig_pc1a
            if self._female_mated:
                rec_drive *= 0.10
            rec_target = float(np.clip(rec_drive, 0.0, 1.0))
            tau_ms = 400.0 if rec_target > self._female_receptivity else 900.0
            alpha = -math.expm1(-float(step_ms) / tau_ms)
            self._female_receptivity = float(
                np.clip(self._female_receptivity + alpha * (rec_target - self._female_receptivity), 0.0, 1.0)
            )

        cfg = self.config
        pep_m = getattr(fly_m, "peptides", None)
        male_p1 = (
            float(pep_m.p1_courtship_state[0].item())
            if (pep_m is not None and hasattr(pep_m, "p1_courtship_state"))
            else 0.0
        )
        elig = (
            (not self._female_mated)
            and (distance_mm <= cfg.copulation_dist_mm)
            and (abs(math.degrees(bearing_m_to_f)) <= cfg.copulation_bearing_deg)
            and (self._female_receptivity >= cfg.copulation_receptivity_thresh)
            and (male_p1 >= 0.35)
        )
        if elig:
            self._copulation_hold_ms += float(step_ms)
        else:
            self._copulation_hold_ms = max(0.0, self._copulation_hold_ms - 0.5 * float(step_ms))

        if self._copulation_hold_ms >= cfg.copulation_hold_ms:
            self._copulation_accepted = True
            if cfg.enable_post_copulatory_satiety and not self._female_mated:
                self._female_mated = True
                if pep_m is not None and hasattr(pep_m, "infuse_peptide"):
                    pep_m.infuse_peptide("Crz", 1.5)
                if use_native_female:
                    self._deliver_native_female_sex_peptide(fly_f, equilibrate_silencing=False)

        return float(self._female_receptivity), bool(self._copulation_accepted)

    def _social_mode_for_fly(self, fly: Any, res: FlyStepResult, sex: SexLiteral) -> str:
        raw_mode = str(res.telemetry.social_mode)
        if sex == "female":
            if _has_native_female_circuit(fly):
                return raw_mode
            if self._female_mated:
                return "rejected"
            if self._female_receptivity >= self.config.copulation_receptivity_thresh:
                return "receptive"
            return "idle"
        return raw_mode

    # -------------------------------------------------------------------
    # Main Closed-Loop Step & Rollout
    # -------------------------------------------------------------------
    def step(self, step_ms: int | None = None) -> DyadStepResult:
        """Advance both flies, 3D vision, dipole bioacoustics, pheromones & collisions by one step."""
        actual_ms = max(1, int(self.arena.config.dt_ms if step_ms is None else step_ms))

        # 1. Snapshot live states (strictly simultaneous A <-> B causality)
        pose_a0 = self.pose_a.copy()
        pose_b0 = self.pose_b.copy()
        pa0 = pose_a0.pos_mm
        pb0 = pose_b0.pos_mm
        dist0 = float(np.linalg.norm(pb0 - pa0))

        # Head-frame relative bearings (+Left / -Right, matching Audition phi_aud = atan2(+vy, vx))
        r_head_a = pose_a0.head_rotmat()
        r_head_b = pose_b0.head_rotmat()
        vb_in_a = r_head_a.T @ (pb0 - pose_a0.eye_pos_mm())
        va_in_b = r_head_b.T @ (pa0 - pose_b0.eye_pos_mm())
        bearing_a_to_b = math.atan2(float(vb_in_a[1]), float(vb_in_a[0]))
        bearing_b_to_a = math.atan2(float(va_in_b[1]), float(va_in_b[0]))

        # 2. Modality 1 — Simultaneous 3D Vision (each fly sees partner's 3D ellipsoid + wings)
        body_b = self._build_conspecific_body(pose_b0, self.sex_b, self.fly_b, self._snap_b, bearing_b_to_a, fly_id=1)
        body_a = self._build_conspecific_body(pose_a0, self.sex_a, self.fly_a, self._snap_a, bearing_a_to_b, fly_id=0)

        # `mujoco_terrain` supplies thorax `quat` + neck `head_angles_rad`, so world wind is rotated
        # directly inside `FlyNet.step()`. Other body modes supply only `head_angles_rad`, so
        # `sense_for_pose(..., wind_in_world_frame=False)` transforms into thorax frame to avoid double neck rotation.
        wind_world_a = getattr(getattr(self.fly_a, "config", None), "body", "") == "mujoco_terrain"
        wind_world_b = getattr(getattr(self.fly_b, "config", None), "body", "") == "mujoco_terrain"

        sens_a = self.arena.sense_for_pose(pose_a0, conspecifics=(body_b,), wind_in_world_frame=wind_world_a)
        sens_b = self.arena.sense_for_pose(pose_b0, conspecifics=(body_a,), wind_in_world_frame=wind_world_b)

        # 3. Modality 2 — Near-Field 1/r^3 Dipole Bioacoustics (A -> B and B -> A)
        up_a, us_a, uf_a = self._compute_emission_drives(self.fly_a, pose_a0, self.sex_a, self._snap_a)
        up_b, us_b, uf_b = self._compute_emission_drives(self.fly_b, pose_b0, self.sex_b, self._snap_b)

        p_wing_a = pa0 + pose_a0.body_rotmat() @ WING_ORIGIN_BODY_MM
        p_wing_b = pb0 + pose_b0.body_rotmat() @ WING_ORIGIN_BODY_MM

        # Sound from B arriving at A's head
        dp_b_to_a = p_wing_b - pose_a0.eye_pos_mm()
        r_b_to_a = max(1.0, float(np.linalg.norm(dp_b_to_a)))
        vh_b_in_a = r_head_a.T @ dp_b_to_a
        phi_aud_a = math.degrees(math.atan2(float(vh_b_in_a[1]), float(vh_b_in_a[0])))
        el_aud_a = math.degrees(math.atan2(float(vh_b_in_a[2]), math.hypot(float(vh_b_in_a[0]), float(vh_b_in_a[1]))))
        audio_at_a, db_at_a = self.synth_b.step_emitter_to_listener(
            float(actual_ms),
            u_pulse=up_b, u_sine=us_b, u_flight=uf_b,
            distance_mm=r_b_to_a, azimuth_aud_deg=phi_aud_a, elevation_deg=el_aud_a,
        )

        # Sound from A arriving at B's head
        dp_a_to_b = p_wing_a - pose_b0.eye_pos_mm()
        r_a_to_b = max(1.0, float(np.linalg.norm(dp_a_to_b)))
        vh_a_in_b = r_head_b.T @ dp_a_to_b
        phi_aud_b = math.degrees(math.atan2(float(vh_a_in_b[1]), float(vh_a_in_b[0])))
        el_aud_b = math.degrees(math.atan2(float(vh_a_in_b[2]), math.hypot(float(vh_a_in_b[0]), float(vh_a_in_b[1]))))
        audio_at_b, db_at_b = self.synth_a.step_emitter_to_listener(
            float(actual_ms),
            u_pulse=up_a, u_sine=us_a, u_flight=uf_a,
            distance_mm=r_a_to_b, azimuth_aud_deg=phi_aud_b, elevation_deg=el_aud_b,
        )

        sens_a["audio"] = audio_at_a
        sens_b["audio"] = audio_at_b

        # 4. Modality 3 — Volatile cVA Plume (5-20 mm) & Strictly Contact-Gated CHCs (<= 4.0 mm) + Tactile
        cva_at_a, cva_grad_a, chi_cva_a = self._sample_cva_for_listener(pose_b0, self.sex_b, pose_a0)
        cva_at_b, cva_grad_b, chi_cva_b = self._sample_cva_for_listener(pose_a0, self.sex_a, pose_b0)

        chc_711_a, chc_7t_a = self._compute_contact_chc(dist0, bearing_a_to_b, self.sex_b)
        chc_711_b, chc_7t_b = self._compute_contact_chc(dist0, bearing_b_to_a, self.sex_a)

        use_fil = self.arena.config.plume_enable_filaments
        use_exp_st = bool(getattr(self.arena.config, "use_explicit_stereo_odor", False))
        sens_a["cva_pheromone"] = cva_at_a
        sens_a["odor"] = _merge_cva_payload(sens_a["odor"], cva_at_a, cva_grad_a, chi_cva_a, use_fil, use_explicit_stereo=use_exp_st)
        sens_a["female_pheromone_7_11_hd"] = chc_711_a
        sens_a["male_pheromone_7_t"] = (
            chc_7t_a if (self.sex_a == "male" or _has_native_female_circuit(self.fly_a)) else 0.0
        )

        sens_b["cva_pheromone"] = cva_at_b
        sens_b["odor"] = _merge_cva_payload(sens_b["odor"], cva_at_b, cva_grad_b, chi_cva_b, use_fil, use_explicit_stereo=use_exp_st)
        sens_b["female_pheromone_7_11_hd"] = chc_711_b
        sens_b["male_pheromone_7_t"] = (
            chc_7t_b if (self.sex_b == "male" or _has_native_female_circuit(self.fly_b)) else 0.0
        )

        tact_a = _directional_tactile_6(dist0, bearing_a_to_b)
        tact_b = _directional_tactile_6(dist0, bearing_b_to_a)
        if tact_a is not None:
            sens_a["tactile"] = tact_a
        if tact_b is not None:
            sens_b["tactile"] = tact_b

        # 5. Step both living FlyNet organisms
        res_a: FlyStepResult = self.fly_a.step(**sens_a, step_ms=actual_ms)
        res_b: FlyStepResult = self.fly_b.step(**sens_b, step_ms=actual_ms)

        # 6. Advance shared arena objects + integrate both 3D poses + soft 3D body exclusion
        dt_s = actual_ms * 1e-3
        self.arena.advance_objects(dt_s, target_pose=pose_a0)
        self.pose_a = self.arena.integrate_pose(
            pose_a0, res_a.motor, dt_ms=float(actual_ms), prev_escape_jump=float(self._snap_a[5])
        )
        self.pose_b = self.arena.integrate_pose(
            pose_b0, res_b.motor, dt_ms=float(actual_ms), prev_escape_jump=float(self._snap_b[5])
        )
        collision_active = self._resolve_body_collision()

        self._snap_a = self._extract_motor_snap(res_a.motor)
        self._snap_b = self._extract_motor_snap(res_b.motor)
        self.arena.pose = self.pose_a.copy()
        self.arena.sim_time_ms += float(actual_ms)
        self.arena.step_count += 1
        self.step_index += 1
        self.sim_time_ms += float(actual_ms)

        # Post-step geometry & receptivity readout
        pa1 = self.pose_a.pos_mm
        pb1 = self.pose_b.pos_mm
        dist1 = float(np.linalg.norm(pb1 - pa1))
        vb_a1 = self.pose_a.head_rotmat().T @ (pb1 - self.pose_a.eye_pos_mm())
        va_b1 = self.pose_b.head_rotmat().T @ (pa1 - self.pose_b.eye_pos_mm())
        b_a_to_b_1 = math.atan2(float(vb_a1[1]), float(vb_a1[0]))
        b_b_to_a_1 = math.atan2(float(va_b1[1]), float(va_b1[0]))

        fem_rec, cop_acc = self._update_female_receptivity_and_copulation(
            step_ms=actual_ms,
            distance_mm=dist1,
            bearing_a_to_b=b_a_to_b_1,
            bearing_b_to_a=b_b_to_a_1,
            cva_at_a=cva_at_a,
            cva_at_b=cva_at_b,
        )

        return DyadStepResult(
            step_index=self.step_index,
            sim_time_ms=self.sim_time_ms,
            res_a=res_a,
            res_b=res_b,
            pose_a=self.pose_a.copy(),
            pose_b=self.pose_b.copy(),
            distance_mm=dist1,
            bearing_a_to_b_rad=b_a_to_b_1,
            bearing_b_to_a_rad=b_b_to_a_1,
            a_social_mode=self._social_mode_for_fly(self.fly_a, res_a, self.sex_a),
            b_social_mode=self._social_mode_for_fly(self.fly_b, res_b, self.sex_b),
            acoustic_db_at_a=db_at_a,
            acoustic_db_at_b=db_at_b,
            cva_at_a=cva_at_a,
            cva_at_b=cva_at_b,
            chc_7_11_hd_at_a=chc_711_a,
            chc_7_t_at_a=chc_7t_a,
            chc_7_11_hd_at_b=chc_711_b,
            chc_7_t_at_b=chc_7t_b,
            female_receptivity=fem_rec,
            copulation_accepted=cop_acc,
            collision_active=collision_active,
        )

    def run(self, steps: int, *, step_ms: int | None = None) -> list[DyadStepResult]:
        """Run `steps` closed-loop dyad iterations and return the trajectory list."""
        return [self.step(step_ms=step_ms) for _ in range(max(0, int(steps)))]

    # -------------------------------------------------------------------
    # Strictly Pickle-Free Serialization (allow_pickle=False, 0.0 Drift)
    # -------------------------------------------------------------------
    def state_dict_numpy(self, *, include_flies: bool = True) -> dict[str, np.ndarray]:
        """Serialize complete dyad, continuous acoustic phases, arena & optionally both flies (`allow_pickle=False`)."""
        out: dict[str, np.ndarray] = {
            "dyad_meta__step_index": np.array([self.step_index], dtype=np.int64),
            "dyad_meta__sim_time_ms": np.array([self.sim_time_ms], dtype=np.float64),
            "dyad_meta__sex": np.array([self.sex_a, self.sex_b], dtype="U16"),
            "dyad_meta__flags": np.array(
                [1 if self._copulation_accepted else 0, 1 if self._female_mated else 0],
                dtype=np.int8,
            ),
            "dyad_rng_pcg64": _pack_pcg64(self._rng),
            "dyad_pose_a": self.pose_a.to_vec12(),
            "dyad_pose_a_flags": np.array([1 if self.pose_a.is_flying else 0], dtype=np.int8),
            "dyad_pose_b": self.pose_b.to_vec12(),
            "dyad_pose_b_flags": np.array([1 if self.pose_b.is_flying else 0], dtype=np.int8),
            "dyad_acoustic_phase": np.concatenate([self.synth_a.phase_vector(), self.synth_b.phase_vector()]),
            "dyad_receptivity_state": np.array(
                [
                    self._female_receptivity,
                    self._copulation_hold_ms,
                    self._fem_apn1_ema,
                    self._fem_pc1a_ema,
                ],
                dtype=np.float64,
            ),
            "dyad_snap_a": self._snap_a.astype(np.float64, copy=True),
            "dyad_snap_b": self._snap_b.astype(np.float64, copy=True),
        }

        for k, arr in self.arena.state_dict_numpy().items():
            out[f"arena__{k}"] = np.asarray(arr)

        if include_flies:
            out.update(_pack_fly_to_arrays(self.fly_a, "fly_a__"))
            out.update(_pack_fly_to_arrays(self.fly_b, "fly_b__"))

        return out

    def load_state_dict_numpy(
        self,
        d: Mapping[str, np.ndarray],
        *,
        load_flies: bool = True,
    ) -> None:
        """Restore complete dyad, acoustic phases, arena & optionally both flies with exact `0.0` drift."""
        if "dyad_meta__step_index" in d:
            self.step_index = int(np.asarray(d["dyad_meta__step_index"]).reshape(-1)[0])
        if "dyad_meta__sim_time_ms" in d:
            self.sim_time_ms = float(np.asarray(d["dyad_meta__sim_time_ms"]).reshape(-1)[0])
        if "dyad_meta__sex" in d:
            sx = np.asarray(d["dyad_meta__sex"]).ravel()
            if sx.size >= 2:
                self.sex_a = str(sx[0])  # type: ignore[assignment]
                self.sex_b = str(sx[1])  # type: ignore[assignment]
        if "dyad_meta__flags" in d:
            fl = np.asarray(d["dyad_meta__flags"], dtype=np.int8).ravel()
            if fl.size >= 1:
                self._copulation_accepted = bool(fl[0] != 0)
            if fl.size >= 2:
                self._female_mated = bool(fl[1] != 0)
        if "dyad_rng_pcg64" in d:
            _unpack_pcg64(self._rng, d["dyad_rng_pcg64"])
        if "dyad_pose_a" in d:
            fl_a = bool(int(np.asarray(d["dyad_pose_a_flags"]).reshape(-1)[0]) != 0) if "dyad_pose_a_flags" in d else False
            self.pose_a = FlyPose3D.from_vec12(d["dyad_pose_a"], is_flying=fl_a)
        if "dyad_pose_b" in d:
            fl_b = bool(int(np.asarray(d["dyad_pose_b_flags"]).reshape(-1)[0]) != 0) if "dyad_pose_b_flags" in d else False
            self.pose_b = FlyPose3D.from_vec12(d["dyad_pose_b"], is_flying=fl_b)
        if "dyad_acoustic_phase" in d:
            ph = np.asarray(d["dyad_acoustic_phase"], dtype=np.float64).ravel()
            if ph.size >= 8:
                self.synth_a.set_phase_vector(ph[:4])
                self.synth_b.set_phase_vector(ph[4:8])
        if "dyad_receptivity_state" in d:
            rs = np.asarray(d["dyad_receptivity_state"], dtype=np.float64).ravel()
            if rs.size >= 1:
                self._female_receptivity = float(rs[0])
            if rs.size >= 2:
                self._copulation_hold_ms = float(rs[1])
            if rs.size >= 3:
                self._fem_apn1_ema = float(rs[2])
            if rs.size >= 4:
                self._fem_pc1a_ema = float(rs[3])
        if "dyad_snap_a" in d:
            self._snap_a = np.asarray(d["dyad_snap_a"], dtype=np.float64).reshape(6).copy()
        if "dyad_snap_b" in d:
            self._snap_b = np.asarray(d["dyad_snap_b"], dtype=np.float64).reshape(6).copy()

        arena_sub = {k[len("arena__") :]: v for k, v in d.items() if k.startswith("arena__")}
        if arena_sub:
            self.arena.load_state_dict_numpy(arena_sub)

        if load_flies:
            _load_fly_from_arrays(self.fly_a, d, "fly_a__")
            _load_fly_from_arrays(self.fly_b, d, "fly_b__")

    state_dict = state_dict_numpy
    load_state_dict = load_state_dict_numpy

    def save(
        self,
        path: str | Path,
        *,
        include_flies: bool = True,
        compressed: bool = False,
    ) -> Path:
        """Save complete dyad (+ arena + optionally both flies) to a pickle-free `.npz` checkpoint."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.state_dict_numpy(include_flies=include_flies)
        with open(target, "wb") as fh:
            if compressed:
                np.savez_compressed(fh, **arrays)
            else:
                np.savez(fh, **arrays)
        return target

    def load(self, path: str | Path, *, load_flies: bool = True) -> None:
        """Load complete dyad (+ arena + optionally both flies) from a pickle-free `.npz` checkpoint."""
        with np.load(Path(path), allow_pickle=False) as z:
            self.load_state_dict_numpy({k: z[k] for k in z.files}, load_flies=load_flies)
