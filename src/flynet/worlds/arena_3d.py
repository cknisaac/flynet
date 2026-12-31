"""Closed-loop 3D *Drosophila* neuroethology arena, RGB+UV raycaster & plume physics.

Provides a fast, zero-dependency (pure NumPy + math) 3D closed-loop environment
matched to FlyNet's biophysical sensory and motor contracts:
  - Vectorized ROI-culled panoramic RGB+UV (`float32` in `[0, 1]`) raycaster
    supporting `panoramic_240`, `spherical_360`, and `flat_screen` projections
    plus a 15-ray 3-ocelli (`[L, C, R]`) `Rh2 + UV` dorsal luminance sensor.
  - Analytic cylinders, vertical landmarks, looming spheres (ballistic or
    constant-`l/v` radial expansion), low food mounds with top caps, and 3D
    conspecific body + extended-wing ellipsoids.
  - 3D advection-diffusion Gaussian odor plumes with Method-of-Images ground
    reflection, head-frame relative airflow (`JO-C/E` & `1-3 ms` bilateral
    antennal lag), Demir (2020) spatial intermittency, and bilateral spatial
    osmotropotaxis gradients.
  - Super-Gaussian thermal zones, evaporative food-patch humidity domes, and
    6-leg anatomical tarsal + labellar gustation (`LEG_NAMES_6` ordering).
  - Deterministic PCG64 RNG and strictly pickle-free `.npz` (`allow_pickle=False`)
    serialization with exact `0.0` drift.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from flynet.types import FlyStepResult, MotorOutput, SensoryInput, VisionArenaMode

# ---------------------------------------------------------------------------
# Anatomical Constants (Adult Drosophila melanogaster, mm)
# ---------------------------------------------------------------------------
EYE_OFFSET_BODY_MM: np.ndarray = np.array([0.65, 0.0, 0.12], dtype=np.float64)
ANTENNA_OFFSET_HEAD_MM: np.ndarray = np.array([0.32, 0.0, 0.04], dtype=np.float64)
ANTENNA_HALF_SPACING_MM: float = 0.15  # 0.30 mm inter-antennal spacing (WorldRLConfig)
PROBOSCIS_OFFSET_BODY_MM: np.ndarray = np.array([0.70, 0.0, 0.0], dtype=np.float64)

# 6-leg tarsus contact offsets in body frame (+X forward, +Y left, +Z dorsal)
# Matches MaleCNS LEG_NAMES_6 = ("T1_L", "T2_L", "T1_R", "T2_R", "T3_L", "T3_R")
TARSUS_OFFSETS_BODY_MM: np.ndarray = np.array(
    [
        [+0.85, +0.62, 0.0],  # 0: T1_L
        [+0.00, +0.85, 0.0],  # 1: T2_L
        [+0.85, -0.62, 0.0],  # 2: T1_R
        [+0.00, -0.85, 0.0],  # 3: T2_R
        [-0.90, +0.72, 0.0],  # 4: T3_L
        [-0.90, -0.72, 0.0],  # 5: T3_R
    ],
    dtype=np.float64,
)

# Exact DorsalOcelliPort Rh2 (420 nm) + UV (360 nm) spectral weighting
OCELLI_RGBUV_WEIGHTS: np.ndarray = np.array([0.02, 0.16, 0.48, 0.34], dtype=np.float32)

GRAVITY_MM_S2: float = 9810.0
FLY_WEIGHT_UN: float = 8.0442  # 0.820 mg * 9.81 m/s^2
FLY_MASS_KG_PER_MM_UN: float = 0.820e-3  # a_z [mm/s^2] = (F_uN - W_uN) / 0.820e-3

LandmarkKind = Literal["vertical_bar", "cylinder", "sphere", "looming_sphere"]


# ---------------------------------------------------------------------------
# Rotation, Angle & PCG64 Serialization Utilities
# ---------------------------------------------------------------------------
def wrap_pi(angle_rad: float) -> float:
    """Wrap angle in radians into `[-pi, +pi)`."""
    return float(((float(angle_rad) + math.pi) % (2.0 * math.pi)) - math.pi)


def euler_ypr_to_rotmat(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Intrinsic Z (yaw) -> Y (pitch) -> X (roll) `3x3` rotation matrix (`float64`)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def quat_to_rotmat(quat_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert unit quaternion `(w, x, y, z)` to `3x3` rotation matrix (`float64`)."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    if q.size < 4:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    nrm = math.sqrt(w * w + x * x + y * y + z * z)
    if nrm <= 1e-12 or not math.isfinite(nrm):
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / nrm, x / nrm, y / nrm, z / nrm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_euler_ypr(rot: np.ndarray) -> tuple[float, float, float]:
    """Extract intrinsic Z-Y-X `(yaw, pitch, roll)` from a `3x3` rotation matrix."""
    r = np.asarray(rot, dtype=np.float64)
    sp = float(np.clip(-r[2, 0], -1.0, 1.0))
    pitch = math.asin(sp)
    if abs(sp) < 0.99999:
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
    else:
        yaw = math.atan2(-float(r[0, 1]), float(r[1, 1]))
        roll = 0.0
    return yaw, pitch, roll


def _pack_pcg64(rng: np.random.Generator) -> np.ndarray:
    """Pack NumPy PCG64 generator state into a pickle-free `(6,) uint64` array."""
    bg = rng.bit_generator.state
    st = bg["state"]
    s, inc = int(st["state"]), int(st["inc"])
    mask = (1 << 64) - 1
    return np.array(
        [
            s & mask,
            s >> 64,
            inc & mask,
            inc >> 64,
            int(bg["has_uint32"]),
            int(bg["uinteger"]),
        ],
        dtype=np.uint64,
    )


def _unpack_pcg64(rng: np.random.Generator, arr: np.ndarray) -> None:
    """Restore NumPy PCG64 generator state from a `(6,) uint64` array."""
    a = np.asarray(arr, dtype=np.uint64).reshape(-1)
    if a.size < 6:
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


def _to_vec3(v: Sequence[float] | np.ndarray, default_z: float = 0.0) -> tuple[float, float, float]:
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    if arr.size == 2:
        return (float(arr[0]), float(arr[1]), float(default_z))
    if arr.size >= 3:
        return (float(arr[0]), float(arr[1]), float(arr[2]))
    raise ValueError(f"Expected 2D or 3D vector, got length {arr.size}")


def _to_rgbuv(v: Sequence[float] | np.ndarray) -> tuple[float, float, float, float]:
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    if arr.size == 3:
        r, g, b = float(arr[0]), float(arr[1]), float(arr[2])
        return (
            float(np.clip(r, 0.0, 1.0)),
            float(np.clip(g, 0.0, 1.0)),
            float(np.clip(b, 0.0, 1.0)),
            float(np.clip(0.85 * b, 0.0, 1.0)),
        )
    if arr.size >= 4:
        return (
            float(np.clip(arr[0], 0.0, 1.0)),
            float(np.clip(arr[1], 0.0, 1.0)),
            float(np.clip(arr[2], 0.0, 1.0)),
            float(np.clip(arr[3], 0.0, 1.0)),
        )
    raise ValueError(f"Expected 3-channel RGB or 4-channel RGB+UV color, got length {arr.size}")


# ---------------------------------------------------------------------------
# Core Scene & Pose Dataclasses
# ---------------------------------------------------------------------------
@dataclass(init=False)
class FlyPose3D:
    """6-DOF body pose + 3-DOF neck/head orientation + linear velocity in arena frame (`mm`, `rad`).

    Body & head coordinate convention (matching FlyNet ports):
      `+X` forward, `+Y` left, `+Z` dorsal/up; intrinsic `Z-Y-X` Euler `(yaw, pitch, roll)`.
    """

    x_mm: float = 0.0
    y_mm: float = 0.0
    z_mm: float = 1.0
    yaw_rad: float = 0.0
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    vx_mm_s: float = 0.0
    vy_mm_s: float = 0.0
    vz_mm_s: float = 0.0
    head_yaw_rad: float = 0.0
    head_pitch_rad: float = 0.0
    head_roll_rad: float = 0.0
    is_flying: bool = False

    def __init__(
        self,
        x_mm: float = 0.0,
        y_mm: float = 0.0,
        z_mm: float = 1.0,
        yaw_rad: float = 0.0,
        pitch_rad: float = 0.0,
        roll_rad: float = 0.0,
        vx_mm_s: float = 0.0,
        vy_mm_s: float = 0.0,
        vz_mm_s: float = 0.0,
        head_yaw_rad: float = 0.0,
        head_pitch_rad: float = 0.0,
        head_roll_rad: float = 0.0,
        is_flying: bool = False,
        *,
        head_angles_rad: Sequence[float] | None = None,
    ) -> None:
        self.x_mm = float(x_mm)
        self.y_mm = float(y_mm)
        self.z_mm = float(z_mm)
        self.yaw_rad = wrap_pi(yaw_rad)
        self.pitch_rad = float(pitch_rad)
        self.roll_rad = float(roll_rad)
        self.vx_mm_s = float(vx_mm_s)
        self.vy_mm_s = float(vy_mm_s)
        self.vz_mm_s = float(vz_mm_s)
        if head_angles_rad is not None:
            ha = np.asarray(head_angles_rad, dtype=np.float64).reshape(-1)
            if ha.size < 3:
                raise ValueError(f"head_angles_rad requires 3 elements (yaw, pitch, roll), got {ha.size}")
            self.head_yaw_rad = float(ha[0])
            self.head_pitch_rad = float(ha[1])
            self.head_roll_rad = float(ha[2])
        else:
            self.head_yaw_rad = float(head_yaw_rad)
            self.head_pitch_rad = float(head_pitch_rad)
            self.head_roll_rad = float(head_roll_rad)
        self.is_flying = bool(is_flying)

    @property
    def head_angles_rad(self) -> tuple[float, float, float]:
        """Head-relative `(yaw, pitch, roll)` neck angles in radians."""
        return (self.head_yaw_rad, self.head_pitch_rad, self.head_roll_rad)

    @head_angles_rad.setter
    def head_angles_rad(self, value: Sequence[float]) -> None:
        ha = np.asarray(value, dtype=np.float64).reshape(-1)
        if ha.size < 3:
            raise ValueError(f"head_angles_rad requires 3 elements (yaw, pitch, roll), got {ha.size}")
        self.head_yaw_rad = float(ha[0])
        self.head_pitch_rad = float(ha[1])
        self.head_roll_rad = float(ha[2])

    @property
    def pos_mm(self) -> np.ndarray:
        """World-frame body position `(x, y, z)` in mm (`float64`)."""
        return np.array([self.x_mm, self.y_mm, self.z_mm], dtype=np.float64)

    @property
    def vel_mm_s(self) -> np.ndarray:
        """World-frame linear velocity `(vx, vy, vz)` in mm/s (`float64`)."""
        return np.array([self.vx_mm_s, self.vy_mm_s, self.vz_mm_s], dtype=np.float64)

    def body_rotmat(self) -> np.ndarray:
        """Body-to-world `3x3` rotation matrix (`float64`)."""
        return euler_ypr_to_rotmat(self.yaw_rad, self.pitch_rad, self.roll_rad)

    def head_rotmat(self) -> np.ndarray:
        """Head-to-world `3x3` rotation matrix `R_body @ R_ypr(head_angles)` (`float64`)."""
        r_body = self.body_rotmat()
        if (
            abs(self.head_yaw_rad) <= 1e-12
            and abs(self.head_pitch_rad) <= 1e-12
            and abs(self.head_roll_rad) <= 1e-12
        ):
            return r_body
        return r_body @ euler_ypr_to_rotmat(self.head_yaw_rad, self.head_pitch_rad, self.head_roll_rad)

    def eye_pos_mm(self) -> np.ndarray:
        """Compound-eye midpoint world position `p + R_body @ [0.65, 0, 0.12]` in mm."""
        return self.pos_mm + self.body_rotmat() @ EYE_OFFSET_BODY_MM

    def antenna_positions_mm(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(center_mm, left_mm, right_mm)` world positions of the bilateral antennae."""
        r_head = self.head_rotmat()
        p_eye = self.eye_pos_mm()
        p_center = p_eye + r_head @ ANTENNA_OFFSET_HEAD_MM
        y_left = r_head[:, 1] * ANTENNA_HALF_SPACING_MM
        return p_center, p_center + y_left, p_center - y_left

    def copy(self) -> FlyPose3D:
        return FlyPose3D(
            x_mm=self.x_mm,
            y_mm=self.y_mm,
            z_mm=self.z_mm,
            yaw_rad=self.yaw_rad,
            pitch_rad=self.pitch_rad,
            roll_rad=self.roll_rad,
            vx_mm_s=self.vx_mm_s,
            vy_mm_s=self.vy_mm_s,
            vz_mm_s=self.vz_mm_s,
            head_yaw_rad=self.head_yaw_rad,
            head_pitch_rad=self.head_pitch_rad,
            head_roll_rad=self.head_roll_rad,
            is_flying=self.is_flying,
        )

    def to_vec12(self) -> np.ndarray:
        """Pack continuous pose fields into a `(12,) float64` array."""
        return np.array(
            [
                self.x_mm, self.y_mm, self.z_mm,
                self.yaw_rad, self.pitch_rad, self.roll_rad,
                self.vx_mm_s, self.vy_mm_s, self.vz_mm_s,
                self.head_yaw_rad, self.head_pitch_rad, self.head_roll_rad,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_vec12(cls, vec: Sequence[float] | np.ndarray, *, is_flying: bool = False) -> FlyPose3D:
        v = np.asarray(vec, dtype=np.float64).reshape(-1)
        if v.size < 12:
            raise ValueError(f"Expected 12-element pose vector, got {v.size}")
        return cls(
            x_mm=float(v[0]), y_mm=float(v[1]), z_mm=float(v[2]),
            yaw_rad=float(v[3]), pitch_rad=float(v[4]), roll_rad=float(v[5]),
            vx_mm_s=float(v[6]), vy_mm_s=float(v[7]), vz_mm_s=float(v[8]),
            head_yaw_rad=float(v[9]), head_pitch_rad=float(v[10]), head_roll_rad=float(v[11]),
            is_flying=bool(is_flying),
        )


@dataclass
class VisualLandmark:
    """3D visual primitive (`vertical_bar`, `cylinder`, `sphere`, or `looming_sphere`)."""

    kind: LandmarkKind = "vertical_bar"
    pos_mm: tuple[float, float, float] = (20.0, 0.0, 0.0)
    radius_mm: float = 3.0
    height_mm: float = 35.0
    vel_mm_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    color_rgbuv: tuple[float, float, float, float] = (0.06, 0.06, 0.06, 0.04)
    loom_l_over_v_ms: float | None = None
    loom_stop_dist_mm: float = 3.5
    name: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("vertical_bar", "cylinder", "sphere", "looming_sphere"):
            raise ValueError(f"Unsupported VisualLandmark kind {self.kind!r}")
        self.pos_mm = _to_vec3(self.pos_mm, default_z=0.0)
        self.vel_mm_s = _to_vec3(self.vel_mm_s, default_z=0.0)
        self.color_rgbuv = _to_rgbuv(self.color_rgbuv)
        self.radius_mm = max(0.05, float(self.radius_mm))
        self.height_mm = max(0.05, float(self.height_mm))
        if self.loom_l_over_v_ms is not None:
            self.loom_l_over_v_ms = float(self.loom_l_over_v_ms)
        self.loom_stop_dist_mm = max(0.0, float(self.loom_stop_dist_mm))
        self.name = str(self.name)


@dataclass(init=False)
class FoodPatch:
    """Nutritive 3D food mound driving visual, olfactory plume, humidity & 5-organ gustatory ports."""

    pos_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius_mm: float = 5.0
    height_mm: float = 1.2
    odor: dict[str, float] = field(default_factory=lambda: {"apple_cider_vinegar": 1.0})
    source_strength: float = 1.0
    sucrose: float = 0.8
    water: float = 0.3
    bitter: float = 0.0
    salt_mM: float = 0.0
    amino_acid: float = 0.0
    fatty_acid: float = 0.0
    sour_acid: float = 0.0
    hardness: float = 0.20
    humidity_boost: float = 0.25
    color_rgbuv: tuple[float, float, float, float] = (0.78, 0.62, 0.18, 0.12)
    depletion_rate: float = 0.0
    name: str = ""

    def __init__(
        self,
        pos_mm: Sequence[float] = (0.0, 0.0, 0.0),
        radius_mm: float = 5.0,
        height_mm: float = 1.2,
        odor: Mapping[str, float] | None = None,
        source_strength: float = 1.0,
        sucrose: float = 0.8,
        water: float = 0.3,
        bitter: float = 0.0,
        salt_mM: float = 0.0,
        amino_acid: float = 0.0,
        fatty_acid: float = 0.0,
        sour_acid: float = 0.0,
        hardness: float = 0.20,
        humidity_boost: float = 0.25,
        color_rgbuv: Sequence[float] = (0.78, 0.62, 0.18, 0.12),
        depletion_rate: float = 0.0,
        name: str = "",
        *,
        sugar: float | None = None,
        humidity: float | None = None,
    ) -> None:
        self.pos_mm = _to_vec3(pos_mm, default_z=0.0)
        self.radius_mm = max(0.2, float(radius_mm))
        self.height_mm = max(0.05, float(height_mm))
        self.odor = (
            {str(k): float(v) for k, v in odor.items()}
            if odor is not None
            else {"apple_cider_vinegar": 1.0}
        )
        self.source_strength = max(0.0, float(source_strength))
        self.sucrose = float(np.clip(sucrose if sugar is None else sugar, 0.0, 1.0))
        self.water = float(np.clip(water, 0.0, 1.0))
        self.bitter = float(np.clip(bitter, 0.0, 1.0))
        self.salt_mM = max(0.0, float(salt_mM))
        self.amino_acid = float(np.clip(amino_acid, 0.0, 1.0))
        self.fatty_acid = float(np.clip(fatty_acid, 0.0, 1.0))
        self.sour_acid = float(np.clip(sour_acid, 0.0, 1.0))
        self.hardness = float(np.clip(hardness, 0.0, 1.0))
        self.humidity_boost = float(np.clip(humidity_boost if humidity is None else humidity, -1.0, 1.0))
        self.color_rgbuv = _to_rgbuv(color_rgbuv)
        self.depletion_rate = max(0.0, float(depletion_rate))
        self.name = str(name)

    @property
    def sugar(self) -> float:
        return self.sucrose

    @sugar.setter
    def sugar(self, value: float) -> None:
        self.sucrose = float(np.clip(value, 0.0, 1.0))

    @property
    def humidity(self) -> float:
        return self.humidity_boost

    @humidity.setter
    def humidity(self, value: float) -> None:
        self.humidity_boost = float(np.clip(value, -1.0, 1.0))


@dataclass
class ThermalZone:
    """Super-Gaussian local thermal & humidity zone (`TRN_VP2/VP3a/b`, `TrpA1`, `HRN_VP4/5`)."""

    pos_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius_mm: float = 12.0
    delta_temp_c: float = 14.0
    delta_humidity: float = 0.0
    sharpness: float = 2.0
    name: str = ""

    def __post_init__(self) -> None:
        self.pos_mm = _to_vec3(self.pos_mm, default_z=0.0)
        self.radius_mm = max(0.5, float(self.radius_mm))
        self.delta_temp_c = float(self.delta_temp_c)
        self.delta_humidity = float(self.delta_humidity)
        self.sharpness = max(0.5, float(self.sharpness))
        self.name = str(self.name)


@dataclass(init=False)
class ConspecificBody:
    """3D ellipsoid silhouette (+ optional extended wing blades) of another *Drosophila*."""

    pos_mm: tuple[float, float, float] = (0.0, 0.0, 1.0)
    yaw_rad: float = 0.0
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    semi_axes_mm: tuple[float, float, float] = (1.30, 0.50, 0.45)
    color_rgbuv: tuple[float, float, float, float] = (0.20, 0.14, 0.08, 0.04)
    wing_ext_l: float = 0.0
    wing_ext_r: float = 0.0
    fly_id: int = 0

    def __init__(
        self,
        pos_mm: Sequence[float] = (0.0, 0.0, 1.0),
        yaw_rad: float = 0.0,
        pitch_rad: float = 0.0,
        roll_rad: float = 0.0,
        semi_axes_mm: Sequence[float] = (1.30, 0.50, 0.45),
        color_rgbuv: Sequence[float] = (0.20, 0.14, 0.08, 0.04),
        wing_ext_l: float = 0.0,
        wing_ext_r: float = 0.0,
        fly_id: int = 0,
        *,
        body_len_mm: float | None = None,
        body_rad_mm: float | None = None,
        rgb_uv: Sequence[float] | None = None,
    ) -> None:
        self.pos_mm = _to_vec3(pos_mm, default_z=1.0)
        self.yaw_rad = wrap_pi(yaw_rad)
        self.pitch_rad = float(pitch_rad)
        self.roll_rad = float(roll_rad)
        if body_len_mm is not None or body_rad_mm is not None:
            sa = _to_vec3(semi_axes_mm, default_z=0.45)
            a = max(0.2, 0.5 * float(body_len_mm)) if body_len_mm is not None else sa[0]
            b = max(0.1, float(body_rad_mm)) if body_rad_mm is not None else sa[1]
            c = max(0.1, 0.9 * float(body_rad_mm)) if body_rad_mm is not None else sa[2]
            self.semi_axes_mm = (a, b, c)
        else:
            sa = _to_vec3(semi_axes_mm, default_z=0.45)
            self.semi_axes_mm = (max(0.2, sa[0]), max(0.1, sa[1]), max(0.1, sa[2]))
        self.color_rgbuv = _to_rgbuv(color_rgbuv if rgb_uv is None else rgb_uv)
        self.wing_ext_l = float(np.clip(wing_ext_l, 0.0, 1.0))
        self.wing_ext_r = float(np.clip(wing_ext_r, 0.0, 1.0))
        self.fly_id = int(fly_id)

    @property
    def body_len_mm(self) -> float:
        return 2.0 * self.semi_axes_mm[0]

    @property
    def body_rad_mm(self) -> float:
        return self.semi_axes_mm[1]

    @property
    def rgb_uv(self) -> tuple[float, float, float, float]:
        return self.color_rgbuv


@dataclass
class Arena3DConfig:
    """Configuration for :class:`FlyArena3D` (scalar/tuple primitives for clean serialization)."""

    radius_mm: float = 60.0
    wall_height_mm: float = 35.0
    ceiling_z_mm: float = 35.0
    stand_height_mm: float = 1.0
    vision_arena: VisionArenaMode = "panoramic_240"
    fov_deg: float = 240.0
    render_shape: tuple[int, int] = (48, 96)
    include_uv: bool = True
    wind_vec_mps: tuple[float, float, float] = (0.15, 0.0, 0.0)
    ambient_temp_c: float = 23.0
    ambient_humidity_rel: float = 0.55
    sun_azimuth_rad: float = 0.0
    sun_elevation_rad: float = 0.7853981633974483  # 45 deg
    sky_pol_degree: float = 0.65
    plume_diffusivity_mm2_s: float = 300.0
    plume_sigma0_mm: float = 2.5
    plume_enable_filaments: bool = True
    plume_max_intermittency: float = 0.72
    spatial_gradient_gain: float = 1.0
    use_explicit_stereo_odor: bool = False
    enable_floor_texture: bool = True
    floor_checker_mm: float = 8.0
    v_walk_max_mm_s: float = 25.0
    v_lat_max_mm_s: float = 8.0
    omega_turn_max_rad_s: float = 6.0
    enable_3d_flight: bool = True
    jump_vz_mm_s: float = 180.0
    dt_ms: float = 5.0
    seed: int = 42

    def __post_init__(self) -> None:
        self.radius_mm = max(5.0, float(self.radius_mm))
        self.wall_height_mm = max(2.0, float(self.wall_height_mm))
        self.ceiling_z_mm = max(self.stand_height_mm + 1.0, float(self.ceiling_z_mm))
        self.stand_height_mm = max(0.1, float(self.stand_height_mm))
        self.render_shape = (int(self.render_shape[0]), int(self.render_shape[1]))
        self.wind_vec_mps = _to_vec3(self.wind_vec_mps, default_z=0.0)


# ---------------------------------------------------------------------------
# Fast Vectorized ROI-Culled Panoramic RGB+UV Raycaster + 3-Ocelli Sensor
# ---------------------------------------------------------------------------
def _arena_fov_deg(vision_arena: VisionArenaMode, fov_deg: float) -> tuple[float, float]:
    """Match `CompoundEyeVisionPort._arena_fov_deg()` exactly."""
    if vision_arena == "spherical_360":
        return 360.0, 180.0
    if vision_arena == "flat_screen":
        hfov = float(np.clip(fov_deg if fov_deg <= 150.0 else 110.0, 30.0, 140.0))
        vfov = float(np.clip(hfov * 0.72, 24.0, 115.0))
        return hfov, vfov
    hfov = float(np.clip(fov_deg, 60.0, 360.0))
    return hfov, 156.5


def _build_ocelli_rays_head() -> np.ndarray:
    """Build `(15, 3) float32` defocused 5-ray cones for `[Left, Center, Right]` dorsal ocelli."""
    # Vision azimuth sign: <0 Left (+Y_head), >0 Right (-Y_head)
    centers_deg = (
        (-55.0, 45.0),  # Left lateral ocellus
        (0.0, 40.0),    # Medial/center ocellus
        (+55.0, 45.0),  # Right lateral ocellus
    )
    cone_rad = math.radians(18.0)
    rays = np.empty((15, 3), dtype=np.float32)
    idx = 0
    for az_deg, el_deg in centers_deg:
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        c_vec = np.array(
            [math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el)],
            dtype=np.float64,
        )
        # Orthonormal tangent basis around ocellus axis
        t_az = np.array([-math.sin(az), -math.cos(az), 0.0], dtype=np.float64)
        t_el = np.array(
            [-math.sin(el) * math.cos(az), math.sin(el) * math.sin(az), math.cos(el)],
            dtype=np.float64,
        )
        offsets = (
            (0.0, 0.0),
            (+cone_rad, 0.0),
            (-cone_rad, 0.0),
            (0.0, +cone_rad),
            (0.0, -cone_rad),
        )
        for da, de in offsets:
            v = c_vec + math.tan(da) * t_az + math.tan(de) * t_el
            v /= max(float(np.linalg.norm(v)), 1e-12)
            rays[idx] = v.astype(np.float32)
            idx += 1
    return rays


_OCELLI_RAYS_HEAD: np.ndarray = _build_ocelli_rays_head()

# Precomputed scene palette (RGB+UV float32 in [0, 1])
_SKY_HORIZON: np.ndarray = np.array([0.56, 0.66, 0.78, 0.52], dtype=np.float32)
_SKY_ZENITH: np.ndarray = np.array([0.36, 0.62, 0.96, 0.96], dtype=np.float32)
_SKY_DELTA: np.ndarray = (_SKY_ZENITH - _SKY_HORIZON).astype(np.float32)
_SUN_COLOR: np.ndarray = np.array([1.00, 0.97, 0.90, 0.98], dtype=np.float32)
_FLOOR_BASE: np.ndarray = np.array([0.38, 0.34, 0.28, 0.07], dtype=np.float32)
_WALL_BASE: np.ndarray = np.array([0.78, 0.80, 0.80, 0.42], dtype=np.float32)
_WING_COLOR: np.ndarray = np.array([0.34, 0.32, 0.30, 0.14], dtype=np.float32)


class FastPanoramicRaycaster:
    """Vectorized ROI-culled panoramic RGB+UV raycaster & 15-ray 3-ocelli renderer.

    Produces `float32` RGB+UV frames in `[0, 1]` matching `CompoundEyeVisionPort`'s
    image azimuth convention (`col 0 = Left / +Y_head`, `col W-1 = Right / -Y_head`,
    `row 0 = Dorsal / +Z_head`, `row H-1 = Ventral / -Z_head`).
    """

    def __init__(
        self,
        shape: tuple[int, int] = (48, 96),
        *,
        vision_arena: VisionArenaMode = "panoramic_240",
        fov_deg: float = 240.0,
        include_uv: bool = True,
    ) -> None:
        self.height = max(2, int(shape[0]))
        self.width = max(2, int(shape[1]))
        self.shape = (self.height, self.width)
        self.vision_arena: VisionArenaMode = vision_arena
        self.fov_deg = float(fov_deg)
        self.include_uv = bool(include_uv)

        hfov_deg, vfov_deg = _arena_fov_deg(vision_arena, fov_deg)
        self.hfov_deg = hfov_deg
        self.vfov_deg = vfov_deg
        self.half_hfov_rad = math.radians(0.5 * hfov_deg)
        self.half_vfov_rad = math.radians(0.5 * vfov_deg)
        self._tan_h = math.tan(min(self.half_hfov_rad, 1.52))
        self._tan_v = math.tan(min(self.half_vfov_rad, 1.52))

        self._rays_head = self._build_ray_lut()
        self._n_px = self.height * self.width
        n_tot = self._n_px + 15  # Append 15 dorsal-ocelli rays to share GEMM + sky/floor/wall pass!
        self._rays_all = np.vstack([self._rays_head, _OCELLI_RAYS_HEAD]).astype(np.float32, copy=False)
        # Precomputed level-horizon sky/floor row split (contiguous slice -> zero fancy-indexing when pitch=roll=0)
        dz_head_2d = self._rays_head[:, 2].reshape(self.height, self.width)
        row_has_floor = np.all(dz_head_2d < -1e-5, axis=1)
        row_has_sky = np.all(dz_head_2d >= -1e-5, axis=1)
        self._level_floor_r0: int = int(np.argmax(row_has_floor)) if np.any(row_has_floor) else self.height
        self._level_sky_ok: bool = bool(
            self._level_floor_r0 > 0
            and np.all(row_has_sky[: self._level_floor_r0])
            and np.all(row_has_floor[self._level_floor_r0 :])
        )
        if self._level_sky_ok:
            n_fl_start = self._level_floor_r0 * self.width
            self._level_fl_slice = slice(n_fl_start, self._n_px)
            self._level_sky_base = (
                _SKY_HORIZON[None, :]
                + np.clip(self._rays_all[:, 2], 0.0, 1.0)[:, None] * _SKY_DELTA[None, :]
            ).astype(np.float32)
            self._level_inv_neg_dz_fl = (-1.0 / self._rays_head[n_fl_start:, 2]).astype(np.float32)
            self._level_a_xy_all = np.maximum(1e-6, 1.0 - self._rays_all[:, 2] ** 2).astype(np.float32)
            self._level_inv_a_xy_all = (1.0 / self._level_a_xy_all).astype(np.float32)
            self._level_inv_sqrt_a_xy_all = (1.0 / np.sqrt(self._level_a_xy_all)).astype(np.float32)
        else:
            self._level_fl_slice = slice(0, 0)
            self._level_sky_base = np.empty((0, 4), dtype=np.float32)
            self._level_inv_neg_dz_fl = np.empty(0, dtype=np.float32)
            self._level_a_xy_all = np.empty(0, dtype=np.float32)
            self._level_inv_a_xy_all = np.empty(0, dtype=np.float32)
            self._level_inv_sqrt_a_xy_all = np.empty(0, dtype=np.float32)

        # Pre-allocated scratch buffers -> zero per-frame full-frame heap allocation
        self._d_world = np.empty((n_tot, 3), dtype=np.float32)
        self._img = np.empty((n_tot, 4), dtype=np.float32)
        self._t_best = np.empty(n_tot, dtype=np.float32)
        self._tmp1 = np.empty(n_tot, dtype=np.float32)
        self._tmp2 = np.empty(n_tot, dtype=np.float32)
        self._tmp3 = np.empty(n_tot, dtype=np.float32)
        self._tmp4 = np.empty(n_tot, dtype=np.float32)
        self._bmask = np.empty(n_tot, dtype=np.bool_)
        self._color_cache: dict[tuple[float, float, float, float], np.ndarray] = {}
        self._eye_xy = np.empty(2, dtype=np.float32)
        self._sun_dir = np.empty(3, dtype=np.float32)
        self._eye_f32 = np.empty(3, dtype=np.float32)
        self._w_inv_axes = np.array([[1.0 / 0.95], [1.0 / 0.34], [1.0 / 0.04]], dtype=np.float64)

    def _build_ray_lut(self) -> np.ndarray:
        """Precompute `(H*W, 3) float32` unit direction vectors in head frame."""
        h, w = self.height, self.width
        if self.vision_arena == "flat_screen":
            x_n = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]  # -1 Left, +1 Right
            y_n = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]  # -1 Top, +1 Bottom
            dx = np.ones((h, w), dtype=np.float64)
            dy = np.broadcast_to(-x_n * self._tan_h, (h, w))
            dz = np.broadcast_to(-y_n * self._tan_v, (h, w))
            nrm = np.sqrt(dx * dx + dy * dy + dz * dz)
            rays = np.stack([dx / nrm, dy / nrm, dz / nrm], axis=-1)
            return rays.reshape(-1, 3).astype(np.float32)

        # Equirectangular panoramic_240 or spherical_360
        az = np.linspace(-self.half_hfov_rad, self.half_hfov_rad, w, dtype=np.float64)[None, :]
        el = np.linspace(self.half_vfov_rad, -self.half_vfov_rad, h, dtype=np.float64)[:, None]
        cos_el = np.cos(el)
        dx = cos_el * np.cos(az)
        dy = -cos_el * np.sin(az)  # az < 0 (Left cols) -> +Y_head (Left)
        dz = np.broadcast_to(np.sin(el), (h, w))
        rays = np.stack([dx, dy, dz], axis=-1)
        return rays.reshape(-1, 3).astype(np.float32)

    def _az_el_to_roi_slices(
        self,
        az_min: float,
        az_max: float,
        el_min: float,
        el_max: float,
    ) -> list[tuple[int, int, int, int]]:
        """Convert angular bounds to one (or two wrapped) `(r0, r1, c0, c1)` pixel ROI slices."""
        h, w = self.height, self.width
        hv = self.half_vfov_rad
        if el_max < -hv or el_min > hv:
            return []
        r0 = max(0, int(math.floor((hv - min(el_max, hv)) / max(2.0 * hv, 1e-6) * (h - 1))) - 1)
        r1 = min(h, int(math.ceil((hv - max(el_min, -hv)) / max(2.0 * hv, 1e-6) * (h - 1))) + 2)
        if r1 <= r0:
            return []

        if (az_max - az_min) >= (2.0 * math.pi - 0.05) or el_max > 1.38 or el_min < -1.38:
            return [(r0, r1, 0, w)]

        hh = self.half_hfov_rad
        intervals: list[tuple[float, float]] = []
        if az_min < -math.pi:
            intervals.append((-math.pi, min(az_max, math.pi)))
            intervals.append((az_min + 2.0 * math.pi, math.pi))
        elif az_max > math.pi:
            intervals.append((max(az_min, -math.pi), math.pi))
            intervals.append((-math.pi, az_max - 2.0 * math.pi))
        else:
            intervals.append((az_min, az_max))

        slices: list[tuple[int, int, int, int]] = []
        inv_span = (w - 1) / max(2.0 * hh, 1e-6)
        for a0, a1 in intervals:
            lo = max(a0, -hh)
            hi = min(a1, hh)
            if hi < lo:
                continue
            c0 = max(0, int(math.floor((lo + hh) * inv_span)) - 1)
            c1 = min(w, int(math.ceil((hi + hh) * inv_span)) + 2)
            if c1 > c0:
                slices.append((r0, r1, c0, c1))
        return slices

    def _sphere_roi_slices(
        self,
        cx: float,
        cy: float,
        cz: float,
        r_bound: float,
        ex: float,
        ey: float,
        ez: float,
        rt: tuple[float, ...],
    ) -> list[tuple[int, int, int, int]]:
        """Compute conservative pixel ROI slice(s) for a bounding sphere using scalar math."""
        h, w = self.height, self.width
        dx, dy, dz = cx - ex, cy - ey, cz - ez
        vx = rt[0] * dx + rt[1] * dy + rt[2] * dz
        vy = rt[3] * dx + rt[4] * dy + rt[5] * dz
        vz = rt[6] * dx + rt[7] * dy + rt[8] * dz
        dist = math.sqrt(vx * vx + vy * vy + vz * vz)
        if dist <= r_bound * 1.05:
            return [(0, h, 0, w)]

        if self.vision_arena == "flat_screen":
            if vx + r_bound <= 0.05:
                return []
            if vx - r_bound <= 0.10:
                return [(0, h, 0, w)]
            x_near = vx - r_bound
            x_far = vx + r_bound
            nx_lo, nx_hi = (-vy - r_bound), (-vy + r_bound)
            ny_lo, ny_hi = (-vz - r_bound), (-vz + r_bound)
            x_min = nx_lo / ((x_near if nx_lo < 0.0 else x_far) * self._tan_h)
            x_max = nx_hi / ((x_near if nx_hi > 0.0 else x_far) * self._tan_h)
            y_min = ny_lo / ((x_near if ny_lo < 0.0 else x_far) * self._tan_v)
            y_max = ny_hi / ((x_near if ny_hi > 0.0 else x_far) * self._tan_v)
            if x_max < -1.0 or x_min > 1.0 or y_max < -1.0 or y_min > 1.0:
                return []
            c0 = max(0, int(math.floor(0.5 * (max(x_min, -1.0) + 1.0) * (w - 1))) - 1)
            c1 = min(w, int(math.ceil(0.5 * (min(x_max, 1.0) + 1.0) * (w - 1))) + 2)
            r0 = max(0, int(math.floor(0.5 * (max(y_min, -1.0) + 1.0) * (h - 1))) - 1)
            r1 = min(h, int(math.ceil(0.5 * (min(y_max, 1.0) + 1.0) * (h - 1))) + 2)
            return [(r0, r1, c0, c1)] if (r1 > r0 and c1 > c0) else []

        az_c = math.atan2(-vy, vx)
        el_c = math.atan2(vz, math.hypot(vx, vy))
        ang_r = math.asin(min(1.0, r_bound / dist)) + 0.07
        az_r = ang_r / max(math.cos(min(abs(el_c) + ang_r, 1.42)), 0.15)
        return self._az_el_to_roi_slices(az_c - az_r, az_c + az_r, el_c - ang_r, el_c + ang_r)

    def _cylinder_roi_slices(
        self,
        cx: float,
        cy: float,
        z0: float,
        z1: float,
        radius: float,
        ex: float,
        ey: float,
        ez: float,
        rt: tuple[float, ...],
    ) -> list[tuple[int, int, int, int]]:
        """Conservative ROI for a vertical cylinder `(cx, cy, z in [z0, z1], radius)` using scalar math."""
        h, w = self.height, self.width
        dx, dy = cx - ex, cy - ey
        d_xy = math.hypot(dx, dy)
        if d_xy <= radius * 1.15:
            return [(0, h, 0, w)]

        dz0 = z0 - ez
        dzm = 0.5 * (z0 + z1) - ez
        dz1 = z1 - ez
        bx = rt[0] * dx + rt[1] * dy
        by = rt[3] * dx + rt[4] * dy
        bz = rt[6] * dx + rt[7] * dy
        v0x, v0y, v0z = bx + rt[2] * dz0, by + rt[5] * dz0, bz + rt[8] * dz0
        vmx, vmy, vmz = bx + rt[2] * dzm, by + rt[5] * dzm, bz + rt[8] * dzm
        v1x, v1y, v1z = bx + rt[2] * dz1, by + rt[5] * dz1, bz + rt[8] * dz1

        if self.vision_arena == "flat_screen":
            if (v0x + radius <= 0.05) and (vmx + radius <= 0.05) and (v1x + radius <= 0.05):
                return []
            if (v0x - radius <= 0.10) or (vmx - radius <= 0.10) or (v1x - radius <= 0.10):
                return [(0, h, 0, w)]
            x_lo, x_hi = 1e9, -1e9
            y_lo, y_hi = 1e9, -1e9
            for vx, vy, vz in ((v0x, v0y, v0z), (vmx, vmy, vmz), (v1x, v1y, v1z)):
                xn = vx - radius
                xf = vx + radius
                nx_lo, nx_hi = (-vy - radius), (-vy + radius)
                ny_lo, ny_hi = (-vz - radius), (-vz + radius)
                x_lo = min(x_lo, nx_lo / ((xn if nx_lo < 0.0 else xf) * self._tan_h))
                x_hi = max(x_hi, nx_hi / ((xn if nx_hi > 0.0 else xf) * self._tan_h))
                y_lo = min(y_lo, ny_lo / ((xn if ny_lo < 0.0 else xf) * self._tan_v))
                y_hi = max(y_hi, ny_hi / ((xn if ny_hi > 0.0 else xf) * self._tan_v))
            if x_hi < -1.0 or x_lo > 1.0 or y_hi < -1.0 or y_lo > 1.0:
                return []
            c0 = max(0, int(math.floor(0.5 * (max(x_lo, -1.0) + 1.0) * (w - 1))) - 1)
            c1 = min(w, int(math.ceil(0.5 * (min(x_hi, 1.0) + 1.0) * (w - 1))) + 2)
            r0 = max(0, int(math.floor(0.5 * (max(y_lo, -1.0) + 1.0) * (h - 1))) - 1)
            r1 = min(h, int(math.ceil(0.5 * (min(y_hi, 1.0) + 1.0) * (h - 1))) + 2)
            return [(r0, r1, c0, c1)] if (r1 > r0 and c1 > c0) else []

        az_m = math.atan2(-vmy, vmx)
        el_min, el_max = 1e9, -1e9
        az_lo, az_hi = az_m, az_m
        max_az_r = 0.0
        dzc = min(z1, max(z0, ez)) - ez
        vcx, vcy, vcz = bx + rt[2] * dzc, by + rt[5] * dzc, bz + rt[8] * dzc
        for vx, vy, vz in ((v0x, v0y, v0z), (vmx, vmy, vmz), (v1x, v1y, v1z), (vcx, vcy, vcz)):
            dist = math.sqrt(vx * vx + vy * vy + vz * vz)
            if dist <= radius * 1.05:
                return [(0, h, 0, w)]
            az_i = az_m + wrap_pi(math.atan2(-vy, vx) - az_m)
            el_i = math.atan2(vz, math.hypot(vx, vy))
            ar = math.asin(min(1.0, radius / dist)) + 0.06
            if az_i < az_lo:
                az_lo = az_i
            if az_i > az_hi:
                az_hi = az_i
            if el_i - ar < el_min:
                el_min = el_i - ar
            if el_i + ar > el_max:
                el_max = el_i + ar
            az_r = ar / max(math.cos(min(abs(el_i) + ar, 1.38)), 0.18)
            if az_r > max_az_r:
                max_az_r = az_r
        return self._az_el_to_roi_slices(az_lo - max_az_r, az_hi + max_az_r, el_min, el_max)

    @staticmethod
    def _intersect_cylinder_roi(
        d_roi: np.ndarray,
        t_roi: np.ndarray,
        img_roi: np.ndarray,
        x_eye: float,
        y_eye: float,
        z_eye: float,
        cx: float,
        cy: float,
        z0: float,
        z1: float,
        radius: float,
        color_f32: np.ndarray,
    ) -> None:
        """Exact analytic cylinder side + top/bottom disk cap intersection inside ROI slice."""
        ox = x_eye - cx
        oy = y_eye - cy
        r2 = radius * radius
        dx = d_roi[:, :, 0]
        dy = d_roi[:, :, 1]
        dz = d_roi[:, :, 2]

        a = dx * dx + dy * dy
        b = ox * dx + oy * dy
        c_xy = ox * ox + oy * oy - r2
        disc = b * b - a * c_xy

        hi, hj = np.nonzero((disc > 0.0) & (a > 1e-10))
        if hi.size > 0:
            sd = np.sqrt(disc[hi, hj])
            t_side = ((-b[hi, hj] - sd) if c_xy >= 0.0 else (-b[hi, hj] + sd)) / a[hi, hj]
            z_hit = z_eye + t_side * dz[hi, hj]
            ok = (t_side > 0.05) & (t_side < t_roi[hi, hj]) & (z_hit >= z0) & (z_hit <= z1)
            if ok.any():
                oi, oj = hi[ok], hj[ok]
                t_roi[oi, oj] = t_side[ok]
                img_roi[oi, oj] = color_f32

        # When standing inside a mound cylinder (z0 <= z_eye <= z1), shade downward rays hitting the patch floor
        if c_xy < 0.0 and z0 <= z_eye <= z1:
            di, dj = np.nonzero(dz < -1e-5)
            if di.size > 0:
                t_fl = (z0 - z_eye) / dz[di, dj]
                hx = ox + t_fl * dx[di, dj]
                hy = oy + t_fl * dy[di, dj]
                ok = (t_fl > 0.05) & (t_fl < t_roi[di, dj]) & ((hx * hx + hy * hy) <= r2)
                if ok.any():
                    oi, oj = di[ok], dj[ok]
                    t_roi[oi, oj] = t_fl[ok]
                    img_roi[oi, oj] = color_f32

        # Top disk cap (for low food patches when eye is above mound top)
        if z_eye > z1:
            di, dj = np.nonzero(dz < -1e-5)
            if di.size > 0:
                t_cap = (z1 - z_eye) / dz[di, dj]
                hx = ox + t_cap * dx[di, dj]
                hy = oy + t_cap * dy[di, dj]
                ok = (t_cap > 0.05) & (t_cap < t_roi[di, dj]) & ((hx * hx + hy * hy) <= r2)
                if ok.any():
                    oi, oj = di[ok], dj[ok]
                    t_roi[oi, oj] = t_cap[ok]
                    img_roi[oi, oj] = np.minimum(1.0, color_f32 * 1.08)

        # Bottom disk cap for elevated floating cylinders
        if z0 > 0.05 and z_eye < z0:
            ui, uj = np.nonzero(dz > 1e-5)
            if ui.size > 0:
                t_cap = (z0 - z_eye) / dz[ui, uj]
                hx = ox + t_cap * dx[ui, uj]
                hy = oy + t_cap * dy[ui, uj]
                ok = (t_cap > 0.05) & (t_cap < t_roi[ui, uj]) & ((hx * hx + hy * hy) <= r2)
                if ok.any():
                    oi, oj = ui[ok], uj[ok]
                    t_roi[oi, oj] = t_cap[ok]
                    img_roi[oi, oj] = color_f32 * 0.85

    @staticmethod
    def _intersect_sphere_roi(
        d_roi: np.ndarray,
        t_roi: np.ndarray,
        img_roi: np.ndarray,
        p_eye_f32: np.ndarray,
        p_center_f32: np.ndarray,
        radius: float,
        color_f32: np.ndarray,
        sun_dir_f32: np.ndarray,
    ) -> None:
        """Exact analytic unit-ray sphere intersection with fused Lambertian shading."""
        o = p_eye_f32 - p_center_f32
        c_val = float(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]) - radius * radius
        b = d_roi @ o
        disc = b * b - c_val
        hi, hj = np.nonzero(disc > 0.0)
        if hi.size == 0:
            return
        bh = b[hi, hj]
        sd = np.sqrt(disc[hi, hj])
        t = (-bh - sd) if c_val > 0.0 else (-bh + sd)
        ok = (t > 0.05) & (t < t_roi[hi, hj])
        if not ok.any():
            return
        oi, oj = hi[ok], hj[ok]
        tm = t[ok]
        t_roi[oi, oj] = tm
        # Fused identity: n . s = ((o . s) + t * (d . s)) / R
        o_dot_s = float(o[0] * sun_dir_f32[0] + o[1] * sun_dir_f32[1] + o[2] * sun_dir_f32[2])
        d_dot_s = d_roi[oi, oj] @ sun_dir_f32
        ndotl = np.clip((o_dot_s + tm * d_dot_s) * (1.0 / max(radius, 1e-4)), 0.0, 1.0)
        img_roi[oi, oj] = color_f32 * (0.75 + 0.25 * ndotl)[:, None]

    @staticmethod
    def _intersect_ellipsoid_roi(
        d_roi: np.ndarray,
        t_roi: np.ndarray,
        img_roi: np.ndarray,
        p_eye_f32: np.ndarray,
        p_c_f32: np.ndarray,
        mat_m: np.ndarray,
        color_f32: np.ndarray,
        edge_aa: bool = True,
    ) -> None:
        """Exact analytic 3D ellipsoid intersection in unit-sphere frame `M = diag(1/a,1/b,1/c) R^T`."""
        o_loc = mat_m @ (p_eye_f32 - p_c_f32)
        d_loc = d_roi @ mat_m.T
        a = d_loc[:, :, 0] * d_loc[:, :, 0] + d_loc[:, :, 1] * d_loc[:, :, 1] + d_loc[:, :, 2] * d_loc[:, :, 2]
        b = d_loc @ o_loc
        c_val = float(o_loc[0] * o_loc[0] + o_loc[1] * o_loc[1] + o_loc[2] * o_loc[2]) - 1.0
        disc = b * b - a * c_val
        hi, hj = np.nonzero(disc > 0.0) if c_val > 0.0 else np.nonzero((disc > 0.0) & (a > 1e-10))
        if hi.size == 0:
            return
        ah = a[hi, hj]
        dh = disc[hi, hj]
        t = ((-b[hi, hj] - np.sqrt(dh)) if c_val > 0.0 else (-b[hi, hj] + np.sqrt(dh))) / ah
        ok = (t > 0.05) & (t < t_roi[hi, hj])
        if not ok.any():
            return
        oi, oj = hi[ok], hj[ok]
        tok = t[ok]
        if edge_aa and c_val > 0.0:
            alpha = np.minimum(1.0, (10.0 * dh[ok]) / (ah[ok] + 1e-12))[:, None]
            img_roi[oi, oj] = alpha * color_f32 + (1.0 - alpha) * img_roi[oi, oj]
            sol = dh[ok] > 0.05 * ah[ok]
            if sol.any():
                t_roi[oi[sol], oj[sol]] = tok[sol]
        else:
            t_roi[oi, oj] = tok
            img_roi[oi, oj] = color_f32

    def _get_color_f32(self, rgba: tuple[float, float, float, float]) -> np.ndarray:
        arr = self._color_cache.get(rgba)
        if arr is None:
            if len(self._color_cache) >= 64:
                self._color_cache.clear()
            arr = np.array(rgba, dtype=np.float32)
            self._color_cache[rgba] = arr
        return arr

    def render(
        self,
        pose: FlyPose3D,
        *,
        landmarks: Sequence[VisualLandmark] = (),
        food_patches: Sequence[FoodPatch] = (),
        conspecifics: Sequence[ConspecificBody] = (),
        arena_radius_mm: float = 60.0,
        wall_height_mm: float = 35.0,
        sun_azimuth_rad: float = 0.0,
        sun_elevation_rad: float = 0.7853981633974483,
        enable_floor_texture: bool = True,
        floor_checker_mm: float = 8.0,
        return_ocelli: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Render a panoramic `float32` RGB+UV (or RGB) frame `(H, W, 4|3)` and optional `(3,)` ocelli."""
        p_eye_f64 = pose.eye_pos_mm()
        r_head_f64 = pose.head_rotmat()
        rt_flat = (
            float(r_head_f64[0, 0]), float(r_head_f64[1, 0]), float(r_head_f64[2, 0]),
            float(r_head_f64[0, 1]), float(r_head_f64[1, 1]), float(r_head_f64[2, 1]),
            float(r_head_f64[0, 2]), float(r_head_f64[1, 2]), float(r_head_f64[2, 2]),
        )
        ex, ey, ez = float(p_eye_f64[0]), float(p_eye_f64[1]), float(p_eye_f64[2])
        p_eye_f32 = self._eye_f32
        p_eye_f32[0], p_eye_f32[1], p_eye_f32[2] = ex, ey, ez
        r_head_f32 = r_head_f64.astype(np.float32)

        sun_dir_f32 = self._sun_dir
        cos_se = math.cos(sun_elevation_rad)
        sun_dir_f32[0] = cos_se * math.cos(sun_azimuth_rad)
        sun_dir_f32[1] = cos_se * math.sin(sun_azimuth_rad)
        sun_dir_f32[2] = math.sin(sun_elevation_rad)

        # 1. Single BLAS GEMM rotates all H*W eye rays + 15 dorsal-ocelli rays into world coordinates
        np.matmul(self._rays_all, r_head_f32.T, out=self._d_world)
        dx = self._d_world[:, 0]
        dy = self._d_world[:, 1]
        dz = self._d_world[:, 2]
        n_px = self._n_px
        is_level = self._level_sky_ok and (float(r_head_f64[2, 2]) >= 0.999999)

        # 2. Sky gradient + sun disc + 3. Floor plane + 4. Arena wall
        self._t_best.fill(1e6)
        if is_level:
            # Contiguous-slice fast path (bit-identical to general path when head pitch=roll=0)
            np.copyto(self._img, self._level_sky_base)
            np.matmul(self._d_world, sun_dir_f32, out=self._tmp1)
            if float(self._tmp1.max()) > 0.985:
                sun_idx = np.flatnonzero(self._tmp1 > 0.985)
                w_sun = np.clip((self._tmp1[sun_idx] - 0.985) * 83.333336, 0.0, 1.0)[:, None]
                self._img[sun_idx] = (1.0 - w_sun) * self._img[sun_idx] + w_sun * _SUN_COLOR

            if ez > 0.0:
                fs = self._level_fl_slice
                t_fl = ez * self._level_inv_neg_dz_fl
                self._t_best[fs] = t_fl
                if enable_floor_texture and floor_checker_mm > 0.1:
                    inv_tile = 1.0 / floor_checker_mm
                    fx = ex + t_fl * dx[fs]
                    fy = ey + t_fl * dy[fs]
                    chk = (np.floor(fx * inv_tile).astype(np.int32) ^ np.floor(fy * inv_tile).astype(np.int32)) & 1
                    mod = 1.0 + 0.10 * (2.0 * chk - 1.0) * np.exp(-0.02 * t_fl)
                    np.multiply(_FLOOR_BASE[None, :], mod[:, None], out=self._img[fs])
                else:
                    self._img[fs] = _FLOOR_BASE

            c_xy = ex * ex + ey * ey - arena_radius_mm * arena_radius_mm
            t_w = self._tmp3
            if abs(ex) > 1e-6 or abs(ey) > 1e-6:
                self._eye_xy[0], self._eye_xy[1] = ex, ey
                b_xy = self._tmp2
                np.matmul(self._d_world[:, :2], self._eye_xy, out=b_xy)
                np.multiply(b_xy, b_xy, out=t_w)
                t_w -= c_xy * self._level_a_xy_all
                np.maximum(t_w, 0.0, out=t_w)
                np.sqrt(t_w, out=t_w)
                t_w -= b_xy
                t_w *= self._level_inv_a_xy_all
            else:
                np.multiply(self._level_inv_sqrt_a_xy_all, math.sqrt(max(0.0, -c_xy)), out=t_w)
            z_w = self._tmp4
            np.multiply(t_w, dz, out=z_w)
            z_w += ez
            w_idx = np.flatnonzero((t_w > 0.0) & (t_w < self._t_best) & (z_w >= 0.0) & (z_w <= wall_height_mm))
            if w_idx.size > 0:
                self._t_best[w_idx] = t_w[w_idx]
                grad_w = (0.86 + (0.14 / max(wall_height_mm, 1e-3)) * z_w[w_idx])[:, None]
                self._img[w_idx] = _WALL_BASE * grad_w
        else:
            np.clip(dz, 0.0, 1.0, out=self._tmp1)
            np.multiply(self._tmp1[:, None], _SKY_DELTA[None, :], out=self._img)
            self._img += _SKY_HORIZON

            np.matmul(self._d_world, sun_dir_f32, out=self._tmp1)
            if float(self._tmp1.max()) > 0.985:
                sun_idx = np.flatnonzero(self._tmp1 > 0.985)
                w_sun = np.clip((self._tmp1[sun_idx] - 0.985) * 83.333336, 0.0, 1.0)[:, None]
                self._img[sun_idx] = (1.0 - w_sun) * self._img[sun_idx] + w_sun * _SUN_COLOR

            if ez > 0.0:
                fl_idx = np.flatnonzero(dz < -1e-5)
                if fl_idx.size > 0:
                    t_fl = (-ez) / dz[fl_idx]
                    self._t_best[fl_idx] = t_fl
                    if enable_floor_texture and floor_checker_mm > 0.1:
                        inv_tile = 1.0 / floor_checker_mm
                        fx = ex + t_fl * dx[fl_idx]
                        fy = ey + t_fl * dy[fl_idx]
                        chk = (np.floor(fx * inv_tile).astype(np.int32) ^ np.floor(fy * inv_tile).astype(np.int32)) & 1
                        mod = 1.0 + 0.10 * (2.0 * chk - 1.0) * np.exp(-0.02 * t_fl)
                        self._img[fl_idx] = _FLOOR_BASE * mod[:, None]
                    else:
                        self._img[fl_idx] = _FLOOR_BASE

            a_xy = self._tmp1
            np.multiply(dz, dz, out=a_xy)
            np.subtract(1.0, a_xy, out=a_xy)
            c_xy = ex * ex + ey * ey - arena_radius_mm * arena_radius_mm
            t_w = self._tmp3
            if abs(ex) > 1e-6 or abs(ey) > 1e-6:
                self._eye_xy[0], self._eye_xy[1] = ex, ey
                b_xy = self._tmp2
                np.matmul(self._d_world[:, :2], self._eye_xy, out=b_xy)
                np.multiply(b_xy, b_xy, out=t_w)
                t_w -= c_xy * a_xy
                np.maximum(t_w, 0.0, out=t_w)
                np.sqrt(t_w, out=t_w)
                t_w -= b_xy
            else:
                np.multiply(a_xy, -c_xy, out=t_w)
                np.maximum(t_w, 0.0, out=t_w)
                np.sqrt(t_w, out=t_w)
            a_xy += 1e-6
            t_w /= a_xy
            z_w = self._tmp4
            np.multiply(t_w, dz, out=z_w)
            z_w += ez
            w_idx = np.flatnonzero((t_w > 0.0) & (t_w < self._t_best) & (z_w >= 0.0) & (z_w <= wall_height_mm))
            if w_idx.size > 0:
                self._t_best[w_idx] = t_w[w_idx]
                grad_w = (0.86 + (0.14 / max(wall_height_mm, 1e-3)) * z_w[w_idx])[:, None]
                self._img[w_idx] = _WALL_BASE * grad_w

        # 5. ROI-culled 2D views over eye pixels (zero-copy slices of first _n_px rows)
        d_2d = self._d_world[:n_px].reshape(self.height, self.width, 3)
        t_2d = self._t_best[:n_px].reshape(self.height, self.width)
        img_2d = self._img[:n_px].reshape(self.height, self.width, 4)

        sphere_landmarks: list[VisualLandmark] = []
        for lm in landmarks:
            col_f32 = self._get_color_f32(lm.color_rgbuv)
            lx, ly, lz = lm.pos_mm
            if lm.kind in ("vertical_bar", "cylinder"):
                z0 = 0.0 if lm.kind == "vertical_bar" else lz
                z1 = wall_height_mm if lm.kind == "vertical_bar" else (z0 + lm.height_mm)
                rois = self._cylinder_roi_slices(lx, ly, z0, z1, lm.radius_mm, ex, ey, ez, rt_flat)
                for r0, r1, c0, c1 in rois:
                    self._intersect_cylinder_roi(
                        d_2d[r0:r1, c0:c1], t_2d[r0:r1, c0:c1], img_2d[r0:r1, c0:c1],
                        ex, ey, ez, lx, ly, z0, z1, lm.radius_mm, col_f32,
                    )
            else:
                sphere_landmarks.append(lm)
                rois = self._sphere_roi_slices(lx, ly, lz, lm.radius_mm, ex, ey, ez, rt_flat)
                if rois:
                    pc_f32 = np.array((lx, ly, lz), dtype=np.float32)
                    for r0, r1, c0, c1 in rois:
                        self._intersect_sphere_roi(
                            d_2d[r0:r1, c0:c1], t_2d[r0:r1, c0:c1], img_2d[r0:r1, c0:c1],
                            p_eye_f32, pc_f32, lm.radius_mm, col_f32, sun_dir_f32,
                        )

        # 6. Food patches rendered as low cylinders with top disk caps
        for fp in food_patches:
            fx, fy, fz = fp.pos_mm
            z1 = fz + fp.height_mm
            rois = self._cylinder_roi_slices(fx, fy, fz, z1, fp.radius_mm, ex, ey, ez, rt_flat)
            if rois:
                col_f32 = self._get_color_f32(fp.color_rgbuv)
                for r0, r1, c0, c1 in rois:
                    self._intersect_cylinder_roi(
                        d_2d[r0:r1, c0:c1], t_2d[r0:r1, c0:c1], img_2d[r0:r1, c0:c1],
                        ex, ey, ez, fx, fy, fz, z1, fp.radius_mm, col_f32,
                    )

        # 7. Conspecific 3D ellipsoids + optional extended singing/threat wings
        for con in conspecifics:
            cx, cy, cz = con.pos_mm
            r_bound = max(con.semi_axes_mm)
            rois = self._sphere_roi_slices(cx, cy, cz, r_bound, ex, ey, ez, rt_flat)
            r_c: np.ndarray | None = None
            if rois:
                r_c = euler_ypr_to_rotmat(con.yaw_rad, con.pitch_rad, con.roll_rad)
                sa = con.semi_axes_mm
                mat_m = np.empty((3, 3), dtype=np.float32)
                mat_m[0] = r_c[:, 0] * (1.0 / sa[0])
                mat_m[1] = r_c[:, 1] * (1.0 / sa[1])
                mat_m[2] = r_c[:, 2] * (1.0 / sa[2])
                pc_f32 = np.array((cx, cy, cz), dtype=np.float32)
                col_f32 = self._get_color_f32(con.color_rgbuv)
                for r0, r1, c0, c1 in rois:
                    self._intersect_ellipsoid_roi(
                        d_2d[r0:r1, c0:c1], t_2d[r0:r1, c0:c1], img_2d[r0:r1, c0:c1],
                        p_eye_f32, pc_f32, mat_m, col_f32, edge_aa=True,
                    )

            # Extended left/right wing blades during courtship song or agonistic wing-threat
            if con.wing_ext_l > 0.20 or con.wing_ext_r > 0.20:
                if r_c is None:
                    r_c = euler_ypr_to_rotmat(con.yaw_rad, con.pitch_rad, con.roll_rad)
                for side_sign, w_ext in ((+1.0, con.wing_ext_l), (-1.0, con.wing_ext_r)):
                    if w_ext <= 0.20:
                        continue
                    ang_out = side_sign * (0.35 + 1.10 * w_ext)
                    r_w = r_c @ euler_ypr_to_rotmat(ang_out, -0.18 * w_ext, 0.0)
                    wx = cx + float(r_c[0, 0]) * (-0.10) + float(r_c[0, 1]) * (side_sign * 0.42) + float(r_c[0, 2]) * 0.22 + float(r_w[0, 0]) * (-0.75) + float(r_w[0, 1]) * (side_sign * 0.12)
                    wy = cy + float(r_c[1, 0]) * (-0.10) + float(r_c[1, 1]) * (side_sign * 0.42) + float(r_c[1, 2]) * 0.22 + float(r_w[1, 0]) * (-0.75) + float(r_w[1, 1]) * (side_sign * 0.12)
                    wz = cz + float(r_c[2, 0]) * (-0.10) + float(r_c[2, 1]) * (side_sign * 0.42) + float(r_c[2, 2]) * 0.22 + float(r_w[2, 0]) * (-0.75) + float(r_w[2, 1]) * (side_sign * 0.12)
                    w_rois = self._sphere_roi_slices(wx, wy, wz, 0.96, ex, ey, ez, rt_flat)
                    if w_rois:
                        mat_w = (r_w.T * self._w_inv_axes).astype(np.float32)
                        wc_f32 = np.array((wx, wy, wz), dtype=np.float32)
                        for r0, r1, c0, c1 in w_rois:
                            self._intersect_ellipsoid_roi(
                                d_2d[r0:r1, c0:c1], t_2d[r0:r1, c0:c1], img_2d[r0:r1, c0:c1],
                                p_eye_f32, wc_f32, mat_w, _WING_COLOR, edge_aa=True,
                            )

        frame = img_2d.copy() if self.include_uv else img_2d[:, :, :3].copy()
        if return_ocelli:
            # Last 15 rays already shaded for sky + sun + floor + wall; apply overhead spheres only
            if sphere_landmarks:
                d_oc = self._d_world[n_px:]
                t_oc = self._t_best[n_px:]
                img_oc = self._img[n_px:]
                for sp in sphere_landmarks:
                    o = p_eye_f32 - np.array(sp.pos_mm, dtype=np.float32)
                    c_v = float(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]) - sp.radius_mm * sp.radius_mm
                    b_s = d_oc @ o
                    disc_s = b_s * b_s - c_v
                    idx_s = np.flatnonzero(disc_s > 0.0)
                    if idx_s.size > 0:
                        sd = np.sqrt(disc_s[idx_s])
                        ts = (-b_s[idx_s] - sd) if c_v > 0.0 else (-b_s[idx_s] + sd)
                        ok = (ts > 0.05) & (ts < t_oc[idx_s])
                        if ok.any():
                            oi = idx_s[ok]
                            t_oc[oi] = ts[ok]
                            img_oc[oi] = self._get_color_f32(sp.color_rgbuv)
            lum_15 = self._img[n_px:] @ OCELLI_RGBUV_WEIGHTS
            ocelli_lcr = np.clip(lum_15.reshape(3, 5).mean(axis=1), 0.0, 1.0).astype(np.float32)
            return frame, ocelli_lcr
        return frame


_RAYCASTER_CACHE: dict[tuple[int, int, VisionArenaMode, float, bool], FastPanoramicRaycaster] = {}


def render_eye_frame(
    pose: FlyPose3D,
    shape: tuple[int, int] = (48, 96),
    *,
    vision_arena: VisionArenaMode = "panoramic_240",
    fov_deg: float = 240.0,
    include_uv: bool = True,
    landmarks: Sequence[VisualLandmark] = (),
    food_patches: Sequence[FoodPatch] = (),
    conspecifics: Sequence[ConspecificBody] = (),
    arena_radius_mm: float = 60.0,
    wall_height_mm: float = 35.0,
    sun_azimuth_rad: float = 0.0,
    sun_elevation_rad: float = 0.7853981633974483,
    enable_floor_texture: bool = True,
    floor_checker_mm: float = 8.0,
    return_ocelli: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Render a `float32` RGB+UV panoramic eye frame `(H, W, 4)` (or `(H, W, 3)`) using a cached raycaster."""
    key = (int(shape[0]), int(shape[1]), vision_arena, round(float(fov_deg), 4), bool(include_uv))
    rc = _RAYCASTER_CACHE.get(key)
    if rc is None:
        if len(_RAYCASTER_CACHE) >= 16:
            _RAYCASTER_CACHE.clear()
        rc = FastPanoramicRaycaster(
            shape=(key[0], key[1]),
            vision_arena=vision_arena,
            fov_deg=float(fov_deg),
            include_uv=bool(include_uv),
        )
        _RAYCASTER_CACHE[key] = rc
    return rc.render(
        pose,
        landmarks=landmarks,
        food_patches=food_patches,
        conspecifics=conspecifics,
        arena_radius_mm=arena_radius_mm,
        wall_height_mm=wall_height_mm,
        sun_azimuth_rad=sun_azimuth_rad,
        sun_elevation_rad=sun_elevation_rad,
        enable_floor_texture=enable_floor_texture,
        floor_checker_mm=floor_checker_mm,
        return_ocelli=return_ocelli,
    )


# ---------------------------------------------------------------------------
# 3D Advection-Diffusion Gaussian Plume Kernel (Shared with Social Dyad cVA)
# ---------------------------------------------------------------------------
def evaluate_odor_plume_3d(
    p_sample_mm: np.ndarray,
    p_source_mm: np.ndarray,
    wind_world_mps: np.ndarray,
    *,
    source_strength: float = 1.0,
    sigma0_mm: float = 2.5,
    diffusivity_mm2_s: float = 300.0,
    sigma_still_mm: float = 6.0,
    lambda_up_mm: float = 3.0,
    z_ground_mm: float = 0.0,
    near_body_bl_scale: float = 0.0,
    near_body_bl_sigma_mm: float = 3.2,
) -> tuple[float, float, float, float]:
    """Evaluate 3D advection-diffusion Gaussian plume with Method-of-Images ground reflection.

    Returns `(concentration, x_parallel_mm, r_perp_mm, sigma_mm)`.
    """
    q = float(source_strength)
    if q <= 0.0:
        return 0.0, 0.0, 1e6, sigma0_mm

    dp = p_sample_mm - p_source_mm
    dist2 = float(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2])
    dist = math.sqrt(dist2)

    u_vec = 1000.0 * wind_world_mps  # mm/s
    u2 = float(u_vec[0] * u_vec[0] + u_vec[1] * u_vec[1] + u_vec[2] * u_vec[2])
    u = math.sqrt(u2)

    c_still = q / (1.0 + dist2 / max(sigma_still_mm * sigma_still_mm, 1e-6))
    w_adv = u2 / (u2 + 400.0)  # smooth blend around u = 20 mm/s (0.02 m/s)

    if u > 1e-6:
        inv_u = 1.0 / u
        ux, uy, uz = float(u_vec[0]) * inv_u, float(u_vec[1]) * inv_u, float(u_vec[2]) * inv_u
        x_par = float(dp[0] * ux + dp[1] * uy + dp[2] * uz)
        px = float(dp[0]) - x_par * ux
        py = float(dp[1]) - x_par * uy
        pz = float(dp[2]) - x_par * uz
        r_perp = math.sqrt(px * px + py * py + pz * pz)

        u_xy = math.hypot(float(u_vec[0]), float(u_vec[1]))
        if u_xy > 1e-6:
            r_perp_xy = abs(float(dp[0]) * (-float(u_vec[1]) / u_xy) + float(dp[1]) * (float(u_vec[0]) / u_xy))
        else:
            r_perp_xy = math.hypot(float(dp[0]), float(dp[1]))

        sig0_sq = sigma0_mm * sigma0_mm
        sig_sq = sig0_sq + (2.0 * diffusivity_mm2_s * max(x_par, 0.0)) / max(u, 30.0)
        sigma = math.sqrt(sig_sq)
        sig_z_sq = (0.70 * sigma) ** 2

        if x_par < 0.0:
            # Péclet upwind molecular/eddy back-diffusion attenuation
            lam_eff = max(0.4, lambda_up_mm / (1.0 + u / 100.0))
            g_up = math.exp(x_par / lam_eff) / (1.0 + (x_par * x_par) / max(sig0_sq, 1e-6))
        else:
            g_up = 1.0

        dz_dir = float(p_sample_mm[2] - p_source_mm[2])
        dz_img = float(p_sample_mm[2] + p_source_mm[2] - 2.0 * z_ground_mm)
        z_refl = 0.5 * (
            math.exp(-(dz_dir * dz_dir) / max(2.0 * sig_z_sq, 1e-6))
            + math.exp(-(dz_img * dz_img) / max(2.0 * sig_z_sq, 1e-6))
        )
        c_adv = q * (sig0_sq / sig_sq) * math.exp(-(r_perp_xy * r_perp_xy) / max(2.0 * sig_sq, 1e-6)) * z_refl * g_up
    else:
        x_par = 0.0
        r_perp = dist
        sigma = sigma_still_mm
        c_adv = 0.0

    conc = w_adv * c_adv + (1.0 - w_adv) * c_still
    if near_body_bl_scale > 0.0:
        c_bl = q * near_body_bl_scale * math.exp(-0.5 * dist2 / max(near_body_bl_sigma_mm * near_body_bl_sigma_mm, 1e-6))
        if c_bl > conc:
            conc = c_bl
    return float(conc), float(x_par), float(r_perp), float(sigma)


# ---------------------------------------------------------------------------
# FlyArena3D — Closed-Loop Native 3D Neuroethology World
# ---------------------------------------------------------------------------
class FlyArena3D:
    """Closed-loop 3D *Drosophila* neuroethology arena with RGB+UV vision, plumes & thermo/hygro."""

    @staticmethod
    def _clone_landmark(lm: VisualLandmark) -> VisualLandmark:
        return VisualLandmark(
            kind=lm.kind,
            pos_mm=lm.pos_mm,
            radius_mm=lm.radius_mm,
            height_mm=lm.height_mm,
            vel_mm_s=lm.vel_mm_s,
            color_rgbuv=lm.color_rgbuv,
            loom_l_over_v_ms=lm.loom_l_over_v_ms,
            loom_stop_dist_mm=lm.loom_stop_dist_mm,
            name=lm.name,
        )

    @staticmethod
    def _clone_food_patch(fp: FoodPatch) -> FoodPatch:
        return FoodPatch(
            pos_mm=fp.pos_mm,
            radius_mm=fp.radius_mm,
            height_mm=fp.height_mm,
            odor=dict(fp.odor),
            source_strength=fp.source_strength,
            sucrose=fp.sucrose,
            water=fp.water,
            bitter=fp.bitter,
            salt_mM=fp.salt_mM,
            amino_acid=fp.amino_acid,
            fatty_acid=fp.fatty_acid,
            sour_acid=fp.sour_acid,
            hardness=fp.hardness,
            humidity_boost=fp.humidity_boost,
            color_rgbuv=fp.color_rgbuv,
            depletion_rate=fp.depletion_rate,
            name=fp.name,
        )

    @staticmethod
    def _clone_thermal_zone(tz: ThermalZone) -> ThermalZone:
        return ThermalZone(
            pos_mm=tz.pos_mm,
            radius_mm=tz.radius_mm,
            delta_temp_c=tz.delta_temp_c,
            delta_humidity=tz.delta_humidity,
            sharpness=tz.sharpness,
            name=tz.name,
        )

    def __init__(
        self,
        config: Arena3DConfig | None = None,
        *,
        landmarks: Sequence[VisualLandmark] = (),
        food_patches: Sequence[FoodPatch] = (),
        thermal_zones: Sequence[ThermalZone] = (),
        initial_pose: FlyPose3D | None = None,
    ) -> None:
        self.config: Arena3DConfig = config if config is not None else Arena3DConfig()
        self.landmarks: list[VisualLandmark] = list(landmarks)
        self.food_patches: list[FoodPatch] = list(food_patches)
        self.thermal_zones: list[ThermalZone] = list(thermal_zones)
        self._initial_landmarks: list[VisualLandmark] = [self._clone_landmark(lm) for lm in self.landmarks]
        self._initial_food_patches: list[FoodPatch] = [self._clone_food_patch(fp) for fp in self.food_patches]
        self._initial_thermal_zones: list[ThermalZone] = [self._clone_thermal_zone(tz) for tz in self.thermal_zones]

        self.raycaster = FastPanoramicRaycaster(
            shape=self.config.render_shape,
            vision_arena=self.config.vision_arena,
            fov_deg=self.config.fov_deg,
            include_uv=self.config.include_uv,
        )
        self._rng = np.random.default_rng(self.config.seed)
        self.wind_world_m_s: np.ndarray = np.asarray(self.config.wind_vec_mps, dtype=np.float64).copy()
        self.sim_time_ms: float = 0.0
        self.step_count: int = 0
        self._prev_escape_jump: float = 0.0
        self._initial_pose: FlyPose3D = (
            initial_pose.copy()
            if initial_pose is not None
            else FlyPose3D(z_mm=self.config.stand_height_mm)
        )
        self.pose: FlyPose3D = self._initial_pose.copy()

    @property
    def wind_vec_mps(self) -> tuple[float, float, float]:
        """Current world-frame wind vector `(wx, wy, wz)` in m/s."""
        return (
            float(self.wind_world_m_s[0]),
            float(self.wind_world_m_s[1]),
            float(self.wind_world_m_s[2]),
        )

    @wind_vec_mps.setter
    def wind_vec_mps(self, value: Sequence[float]) -> None:
        self.wind_world_m_s = np.asarray(_to_vec3(value, default_z=0.0), dtype=np.float64)

    @property
    def sky_pol_degree(self) -> float:
        return float(self.config.sky_pol_degree)

    def sky_pol_angle_for_pose(self, pose: FlyPose3D) -> float:
        """Rayleigh celestial E-vector angle in head frame: `wrap_pi(sun_az + pi/2 - head_yaw_world)`."""
        head_yaw_world = pose.yaw_rad + pose.head_yaw_rad
        return wrap_pi(self.config.sun_azimuth_rad + 0.5 * math.pi - head_yaw_world)

    def add_landmark(self, landmark: VisualLandmark) -> VisualLandmark:
        self.landmarks.append(landmark)
        if self.step_count == 0 and self.sim_time_ms == 0.0:
            self._initial_landmarks.append(self._clone_landmark(landmark))
        return landmark

    def add_food_patch(self, patch: FoodPatch) -> FoodPatch:
        self.food_patches.append(patch)
        if self.step_count == 0 and self.sim_time_ms == 0.0:
            self._initial_food_patches.append(self._clone_food_patch(patch))
        return patch

    def add_thermal_zone(self, zone: ThermalZone) -> ThermalZone:
        self.thermal_zones.append(zone)
        if self.step_count == 0 and self.sim_time_ms == 0.0:
            self._initial_thermal_zones.append(self._clone_thermal_zone(zone))
        return zone

    def reset(self, *, pose: FlyPose3D | None = None) -> None:
        """Reset RNG, clock, wind field, initial scene objects, and active fly pose."""
        self._rng = np.random.default_rng(self.config.seed)
        self.wind_world_m_s = np.asarray(self.config.wind_vec_mps, dtype=np.float64).copy()
        self.landmarks = [self._clone_landmark(lm) for lm in self._initial_landmarks]
        self.food_patches = [self._clone_food_patch(fp) for fp in self._initial_food_patches]
        self.thermal_zones = [self._clone_thermal_zone(tz) for tz in self._initial_thermal_zones]
        self.sim_time_ms = 0.0
        self.step_count = 0
        self._prev_escape_jump = 0.0
        self.pose = (
            pose.copy()
            if pose is not None
            else self._initial_pose.copy()
        )

    # -------------------------------------------------------------------
    # Vision & Ocelli Rendering
    # -------------------------------------------------------------------
    def render_eye_frame(
        self,
        pose: FlyPose3D,
        *,
        conspecifics: Sequence[ConspecificBody] = (),
        return_ocelli: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Render the compound-eye `float32` RGB+UV frame (+ optional `(3,)` dorsal ocelli)."""
        return self.raycaster.render(
            pose,
            landmarks=self.landmarks,
            food_patches=self.food_patches,
            conspecifics=conspecifics,
            arena_radius_mm=self.config.radius_mm,
            wall_height_mm=self.config.wall_height_mm,
            sun_azimuth_rad=self.config.sun_azimuth_rad,
            sun_elevation_rad=self.config.sun_elevation_rad,
            enable_floor_texture=self.config.enable_floor_texture,
            floor_checker_mm=self.config.floor_checker_mm,
            return_ocelli=return_ocelli,
        )

    # -------------------------------------------------------------------
    # 3D Odor Plume, Wind, Thermo/Hygro & 6-Leg Gustation Sampling
    # -------------------------------------------------------------------
    def sample_odor_concentration(
        self,
        pos_mm: Sequence[float] | np.ndarray,
        *,
        extra_sources: Sequence[tuple[np.ndarray, Mapping[str, float], float, float, float, float, float]] = (),
    ) -> dict[str, float]:
        """Sample merged odorant concentrations `{odor_name: conc}` at any 3D point in the arena."""
        p = np.asarray(_to_vec3(pos_mm, default_z=self.config.stand_height_mm), dtype=np.float64)
        cfg = self.config
        merged: dict[str, float] = {}
        for fp in self.food_patches:
            if fp.source_strength <= 0.0 or not fp.odor:
                continue
            c_sc, _, _, _ = evaluate_odor_plume_3d(
                p,
                np.asarray(fp.pos_mm, dtype=np.float64),
                self.wind_world_m_s,
                source_strength=fp.source_strength,
                sigma0_mm=max(cfg.plume_sigma0_mm, 0.5 * fp.radius_mm),
                diffusivity_mm2_s=cfg.plume_diffusivity_mm2_s,
                sigma_still_mm=max(6.0, 1.5 * fp.radius_mm),
                lambda_up_mm=3.0,
            )
            if c_sc > 1e-6:
                for k, v in fp.odor.items():
                    merged[k] = merged.get(k, 0.0) + c_sc * float(v)
        for src_p, src_odor, src_q, sig0, diff_mm2_s, sig_still, lam_up in extra_sources:
            c_sc, _, _, _ = evaluate_odor_plume_3d(
                p,
                src_p,
                self.wind_world_m_s,
                source_strength=src_q,
                sigma0_mm=sig0,
                diffusivity_mm2_s=diff_mm2_s,
                sigma_still_mm=sig_still,
                lambda_up_mm=lam_up,
            )
            if c_sc > 1e-6:
                for k, v in src_odor.items():
                    merged[k] = merged.get(k, 0.0) + c_sc * float(v)
        return merged

    def sample_odor_plume(
        self,
        pose: FlyPose3D,
    ) -> tuple[dict[str, float], float, float, dict[str, float], dict[str, float]]:
        """Sample centerline & bilateral antenna odor fields, Demir intermittency `chi`, and `gradient_lr`."""
        cfg = self.config
        p_c, p_l, p_r = pose.antenna_positions_mm()
        odor_c: dict[str, float] = {}
        odor_l: dict[str, float] = {}
        odor_r: dict[str, float] = {}
        c_l_tot = 0.0
        c_r_tot = 0.0
        chi_best = 0.0

        for fp in self.food_patches:
            if fp.source_strength <= 0.0 or not fp.odor:
                continue
            p_src = np.asarray(fp.pos_mm, dtype=np.float64)
            sig0 = max(cfg.plume_sigma0_mm, 0.5 * fp.radius_mm)
            sig_still = max(6.0, 1.5 * fp.radius_mm)

            c_c, x_par, r_perp, sig = evaluate_odor_plume_3d(
                p_c, p_src, self.wind_world_m_s,
                source_strength=fp.source_strength,
                sigma0_mm=sig0,
                diffusivity_mm2_s=cfg.plume_diffusivity_mm2_s,
                sigma_still_mm=sig_still,
                lambda_up_mm=3.0,
            )
            c_l, _, _, _ = evaluate_odor_plume_3d(
                p_l, p_src, self.wind_world_m_s,
                source_strength=fp.source_strength,
                sigma0_mm=sig0,
                diffusivity_mm2_s=cfg.plume_diffusivity_mm2_s,
                sigma_still_mm=sig_still,
                lambda_up_mm=3.0,
            )
            c_r, _, _, _ = evaluate_odor_plume_3d(
                p_r, p_src, self.wind_world_m_s,
                source_strength=fp.source_strength,
                sigma0_mm=sig0,
                diffusivity_mm2_s=cfg.plume_diffusivity_mm2_s,
                sigma_still_mm=sig_still,
                lambda_up_mm=3.0,
            )

            c_l_tot += c_l
            c_r_tot += c_r
            if x_par > -3.0:
                chi_k = cfg.plume_max_intermittency * math.exp(
                    -(r_perp * r_perp) / max(2.0 * (1.15 * sig) ** 2, 1e-6)
                )
                if chi_k > chi_best:
                    chi_best = chi_k

            for k, v in fp.odor.items():
                fv = float(v)
                if c_c > 1e-6:
                    odor_c[k] = odor_c.get(k, 0.0) + c_c * fv
                if c_l > 1e-6:
                    odor_l[k] = odor_l.get(k, 0.0) + c_l * fv
                if c_r > 1e-6:
                    odor_r[k] = odor_r.get(k, 0.0) + c_r * fv

        chi_local = float(np.clip(chi_best, 0.05, 0.90)) if odor_c else 0.05
        grad_lr = float(
            np.clip(
                cfg.spatial_gradient_gain * (c_l_tot - c_r_tot) / (c_l_tot + c_r_tot + 1e-6),
                -0.85,
                0.85,
            )
        )
        return odor_c, chi_local, grad_lr, odor_l, odor_r

    def sample_thermo_hygro(self, pos_mm: Sequence[float] | np.ndarray) -> tuple[float, float]:
        """Evaluate ambient + local super-Gaussian thermal zones & evaporative food humidity domes."""
        p = np.asarray(_to_vec3(pos_mm, default_z=self.config.stand_height_mm), dtype=np.float64)
        temp_c = float(self.config.ambient_temp_c)
        rh = float(self.config.ambient_humidity_rel)

        for tz in self.thermal_zones:
            dp = p - np.asarray(tz.pos_mm, dtype=np.float64)
            dist = float(np.linalg.norm(dp))
            w = math.exp(-((dist / tz.radius_mm) ** tz.sharpness))
            temp_c += tz.delta_temp_c * w
            rh += tz.delta_humidity * w

        for fp in self.food_patches:
            if abs(fp.humidity_boost) <= 1e-6:
                continue
            d_xy = math.hypot(float(p[0]) - fp.pos_mm[0], float(p[1]) - fp.pos_mm[1])
            dz = max(0.0, float(p[2]) - fp.pos_mm[2])
            r_eff = max(fp.radius_mm, 1.0)
            w_h = math.exp(-0.5 * ((d_xy / (1.4 * r_eff)) ** 2 + (dz / 4.0) ** 2))
            rh += fp.humidity_boost * w_h

        return float(temp_c), float(np.clip(rh, 0.02, 0.99))

    def sample_gustation(self, pose: FlyPose3D) -> dict[str, Any]:
        """Evaluate 6-leg tarsal foot contact & labellar gustation across all `FoodPatch` mounds."""
        tarsal_taste = np.zeros(6, dtype=np.float32)
        sugar = 0.0
        water = 0.0
        bitter = 0.0
        salt_mM = 0.0
        amino_acid = 0.0
        fatty_acid = 0.0
        sour_acid = 0.0
        hardness = 0.20

        if not self.food_patches or pose.z_mm > self.config.stand_height_mm + 2.0:
            return {
                "sugar": 0.0,
                "water": 0.0,
                "bitter": 0.0,
                "salt_mM": 0.0,
                "amino_acid": 0.0,
                "fatty_acid": 0.0,
                "sour_acid": 0.0,
                "food_hardness": 0.20,
                "tarsal_taste": None,
            }

        r_body = pose.body_rotmat()
        p_body = pose.pos_mm
        tarsi_world = p_body[None, :] + TARSUS_OFFSETS_BODY_MM @ r_body.T
        p_prob = p_body + r_body @ PROBOSCIS_OFFSET_BODY_MM

        best_hard_w = 0.0
        any_tarsal = False

        for fp in self.food_patches:
            if fp.source_strength <= 0.0:
                continue
            if pose.z_mm > fp.pos_mm[2] + fp.height_mm + 1.5:
                continue
            fx, fy = fp.pos_mm[0], fp.pos_mm[1]
            r2 = fp.radius_mm * fp.radius_mm
            patch_chem = fp.source_strength * max(fp.sucrose, fp.water, fp.bitter, fp.amino_acid, fp.fatty_acid)

            leg_hits = 0
            for l_i in range(6):
                dx = float(tarsi_world[l_i, 0]) - fx
                dy = float(tarsi_world[l_i, 1]) - fy
                if (dx * dx + dy * dy) <= r2:
                    tarsal_taste[l_i] = max(float(tarsal_taste[l_i]), float(np.clip(patch_chem, 0.0, 1.0)))
                    leg_hits += 1
                    any_tarsal = True

            # Labellar / body contact
            d_prob2 = (float(p_prob[0]) - fx) ** 2 + (float(p_prob[1]) - fy) ** 2
            d_body2 = (pose.x_mm - fx) ** 2 + (pose.y_mm - fy) ** 2
            if d_prob2 <= r2 or d_body2 <= r2:
                w = float(np.clip(fp.source_strength, 0.0, 1.0))
            elif leg_hits > 0:
                w = float(np.clip(fp.source_strength * (0.5 + 0.5 * leg_hits / 6.0), 0.0, 1.0))
            else:
                w = 0.0

            if w > 0.0:
                sugar = max(sugar, w * fp.sucrose)
                water = max(water, w * fp.water)
                bitter = max(bitter, w * fp.bitter)
                salt_mM = max(salt_mM, w * fp.salt_mM)
                amino_acid = max(amino_acid, w * fp.amino_acid)
                fatty_acid = max(fatty_acid, w * fp.fatty_acid)
                sour_acid = max(sour_acid, w * fp.sour_acid)
                if w > best_hard_w:
                    best_hard_w = w
                    hardness = fp.hardness

        return {
            "sugar": float(np.clip(sugar, 0.0, 1.0)),
            "water": float(np.clip(water, 0.0, 1.0)),
            "bitter": float(np.clip(bitter, 0.0, 1.0)),
            "salt_mM": float(salt_mM),
            "amino_acid": float(np.clip(amino_acid, 0.0, 1.0)),
            "fatty_acid": float(np.clip(fatty_acid, 0.0, 1.0)),
            "sour_acid": float(np.clip(sour_acid, 0.0, 1.0)),
            "food_hardness": float(hardness),
            "tarsal_taste": tarsal_taste if any_tarsal else None,
        }

    def relative_wind_for_pose(
        self,
        pose: FlyPose3D,
        *,
        in_world_frame: bool = False,
    ) -> tuple[float, float, float]:
        """Compute airflow vector relative to fly velocity, in thorax/body frame (default) or world frame.

        When ``in_world_frame=False``, transforms into the thorax/body frame
        (``pose.body_rotmat().T @ (w_world - v_fly)``) rather than the head frame, because
        ``FlyNet.step()`` and ``HopfStereoAristaPort`` apply the neck ``head_angles_rad``
        rotation once across all body modes (avoiding double-rotation in ``dn_direct`` and
        ``mujoco_treadmill``).
        """
        v_fly_mps = pose.vel_mm_s * 1e-3
        w_rel_world = self.wind_world_m_s - v_fly_mps
        if in_world_frame:
            return (float(w_rel_world[0]), float(w_rel_world[1]), float(w_rel_world[2]))
        r_body = pose.body_rotmat()
        w_body = r_body.T @ w_rel_world
        return (float(w_body[0]), float(w_body[1]), float(w_body[2]))

    def sense_for_pose(
        self,
        pose: FlyPose3D,
        *,
        conspecifics: Sequence[ConspecificBody] = (),
        wind_in_world_frame: bool = False,
    ) -> dict[str, Any]:
        """Build a ready-to-pass `dict` of `FlyNet.step(...)` sensory kwargs for `pose`."""
        vision, ocelli = self.render_eye_frame(pose, conspecifics=conspecifics, return_ocelli=True)
        odor_c, chi_local, grad_lr, odor_l, odor_r = self.sample_odor_plume(pose)

        odor_payload: dict[str, Any] | None
        has_odor = bool(odor_c) and max(abs(v) for v in odor_c.values()) > 1e-4
        if not has_odor:
            odor_payload = None
        elif self.config.plume_enable_filaments:
            odor_payload = {
                "plume": odor_c,
                "intermittency": chi_local,
                "gradient_lr": grad_lr,
            }
        elif self.config.use_explicit_stereo_odor:
            odor_payload = {"left": odor_l, "right": odor_r}
        else:
            odor_payload = odor_c

        wind_vec = self.relative_wind_for_pose(pose, in_world_frame=wind_in_world_frame)
        temp_c, rh = self.sample_thermo_hygro(pose.eye_pos_mm())
        gust = self.sample_gustation(pose)

        out: dict[str, Any] = {
            "vision": vision,
            "ocelli": ocelli,
            "sky_pol_degree": float(self.config.sky_pol_degree),
            "sky_pol_angle_rad": self.sky_pol_angle_for_pose(pose),
            "odor": odor_payload,
            "wind_vec": wind_vec,
            "temperature_c": temp_c,
            "humidity_rel": rh,
            **gust,
        }
        return out

    def sense(
        self,
        pose: FlyPose3D,
        *,
        conspecifics: Sequence[ConspecificBody] = (),
        wind_in_world_frame: bool = False,
    ) -> SensoryInput:
        """Build a :class:`SensoryInput` dataclass ready for `fly.step(sensory)`."""
        return SensoryInput(**self.sense_for_pose(pose, conspecifics=conspecifics, wind_in_world_frame=wind_in_world_frame))

    # -------------------------------------------------------------------
    # Object Dynamics & 2D/3D Kinematic Pose Integration
    # -------------------------------------------------------------------
    def advance_objects(
        self,
        dt_s: float,
        *,
        target_pose: FlyPose3D | None = None,
    ) -> None:
        """Advance moving landmarks (e.g., ballistic or constant-`l/v` looming spheres) & food depletion."""
        if dt_s <= 0.0:
            return
        p_eye = target_pose.eye_pos_mm() if target_pose is not None else self.pose.eye_pos_mm()
        for lm in self.landmarks:
            if lm.kind == "looming_sphere" and lm.loom_l_over_v_ms is not None and abs(lm.loom_l_over_v_ms) > 1e-6:
                pos = np.asarray(lm.pos_mm, dtype=np.float64)
                rel = pos - p_eye
                dist = float(np.linalg.norm(rel))
                if dist > 1e-6:
                    u_dir = rel / dist
                    v_radial = lm.radius_mm / (lm.loom_l_over_v_ms * 1e-3)  # >0 approach, <0 recede
                    if v_radial > 0.0:
                        d_new = max(lm.loom_stop_dist_mm, dist - v_radial * dt_s)
                    else:
                        d_new = dist - v_radial * dt_s
                    pos_new = p_eye + u_dir * d_new
                    lm.pos_mm = (float(pos_new[0]), float(pos_new[1]), float(pos_new[2]))
            elif lm.vel_mm_s != (0.0, 0.0, 0.0):
                pos = np.asarray(lm.pos_mm, dtype=np.float64)
                vel = np.asarray(lm.vel_mm_s, dtype=np.float64)
                pos_new = pos + vel * dt_s
                if lm.kind == "looming_sphere" and lm.loom_stop_dist_mm > 0.0:
                    rel_old = pos - p_eye
                    approaching = float(np.dot(vel, -rel_old)) > 0.0
                    rel_new = pos_new - p_eye
                    d_new = float(np.linalg.norm(rel_new))
                    if approaching and d_new < lm.loom_stop_dist_mm:
                        d_old = float(np.linalg.norm(rel_old))
                        u_dir = (rel_old / d_old) if d_old > 1e-6 else np.array([1.0, 0.0, 0.0])
                        pos_new = p_eye + u_dir * lm.loom_stop_dist_mm
                lm.pos_mm = (float(pos_new[0]), float(pos_new[1]), float(pos_new[2]))

        # Optional food patch depletion while grounded on patch
        ref_pose = target_pose if target_pose is not None else self.pose
        for fp in self.food_patches:
            if fp.depletion_rate > 0.0 and fp.source_strength > 0.0:
                d_xy = math.hypot(ref_pose.x_mm - fp.pos_mm[0], ref_pose.y_mm - fp.pos_mm[1])
                if d_xy <= fp.radius_mm and ref_pose.z_mm <= fp.pos_mm[2] + fp.height_mm + 1.5:
                    fp.source_strength = max(0.0, fp.source_strength - fp.depletion_rate * dt_s)

    def enforce_arena_bounds(self, pose: FlyPose3D) -> FlyPose3D:
        """Clamp pose inside cylindrical arena walls with smooth tangential sliding (thigmotaxis)."""
        r_max = max(1.0, self.config.radius_mm - 1.5)
        r_xy = math.hypot(pose.x_mm, pose.y_mm)
        if r_xy > r_max and r_xy > 1e-9:
            nx = pose.x_mm / r_xy
            ny = pose.y_mm / r_xy
            pose.x_mm = nx * r_max
            pose.y_mm = ny * r_max
            v_rad = pose.vx_mm_s * nx + pose.vy_mm_s * ny
            if v_rad > 0.0:
                pose.vx_mm_s -= v_rad * nx
                pose.vy_mm_s -= v_rad * ny
        pose.z_mm = float(np.clip(pose.z_mm, self.config.stand_height_mm, self.config.ceiling_z_mm))
        if pose.z_mm <= self.config.stand_height_mm + 1e-6 and pose.vz_mm_s < 0.0:
            pose.vz_mm_s = 0.0
        pose.is_flying = pose.z_mm > (self.config.stand_height_mm + 0.15)
        return pose

    def integrate_pose(
        self,
        pose: FlyPose3D,
        motor: MotorOutput,
        *,
        dt_ms: float | None = None,
        z_vel_mm_s: float | None = None,
        prev_escape_jump: float | None = None,
    ) -> FlyPose3D:
        """Integrate `MotorOutput` over `dt_ms` preserving exact FlyNet motor sign & unit contracts."""
        cfg = self.config
        dt_s = float(cfg.dt_ms if dt_ms is None else dt_ms) * 1e-3
        if dt_s <= 0.0:
            return pose.copy()

        out = pose.copy()
        bp = motor.body_pose if isinstance(motor.body_pose, Mapping) else {}
        is_mujoco = bool(bp and ("ball_rot_rad" in bp or "quat" in bp))

        # Sync neck head orientation from body port if present
        if "head_angles_rad" in bp:
            ha = np.asarray(bp["head_angles_rad"], dtype=np.float64).reshape(-1)
            if ha.size >= 3 and np.all(np.isfinite(ha[:3])):
                out.head_angles_rad = (float(ha[0]), float(ha[1]), float(ha[2]))

        # Direct 6-DOF pose sync for free-walking mujoco_terrain when quaternion + position are live
        if "quat" in bp and "pos_mm" in bp:
            p_m = np.asarray(bp["pos_mm"], dtype=np.float64).reshape(-1)
            if p_m.size >= 3 and np.all(np.isfinite(p_m[:3])):
                out.x_mm = float(p_m[0])
                out.y_mm = float(p_m[1])
                out.z_mm = max(cfg.stand_height_mm, float(p_m[2]))
            yaw, pitch, roll = rotmat_to_euler_ypr(quat_to_rotmat(bp["quat"]))
            out.yaw_rad, out.pitch_rad, out.roll_rad = wrap_pi(yaw), pitch, roll
            if "linvel_mm_s" in bp:
                lv = np.asarray(bp["linvel_mm_s"], dtype=np.float64).reshape(-1)
                if lv.size >= 3 and np.all(np.isfinite(lv[:3])):
                    out.vx_mm_s, out.vy_mm_s, out.vz_mm_s = float(lv[0]), float(lv[1]), float(lv[2])
            return self.enforce_arena_bounds(out)

        # Standard integration for dn_direct, vnc_motor, mujoco_treadmill
        raw_mf = float(motor.forward)
        raw_ml = float(motor.lateral)
        raw_mt = float(motor.turn)
        v_fwd = (raw_mf if math.isfinite(raw_mf) else 0.0) * (1.0 if is_mujoco else cfg.v_walk_max_mm_s)
        v_right = (raw_ml if math.isfinite(raw_ml) else 0.0) * (1.0 if is_mujoco else cfg.v_lat_max_mm_s)
        omega_turn = (raw_mt if math.isfinite(raw_mt) else 0.0) * (1.0 if is_mujoco else cfg.omega_turn_max_rad_s)

        # Verified sign contract: turn > 0 = RIGHT (CW = -d(yaw)/dt); lateral > 0 = RIGHT (-Y_body)
        yaw = wrap_pi(out.yaw_rad - omega_turn * dt_s)
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx = v_fwd * cy + v_right * sy
        vy = v_fwd * sy - v_right * cy

        out.yaw_rad = yaw
        out.vx_mm_s = vx
        out.vy_mm_s = vy
        out.x_mm += vx * dt_s
        out.y_mm += vy * dt_s

        # Vertical / flight / Giant-Fiber escape-jump physics
        if z_vel_mm_s is not None:
            raw_zv = float(z_vel_mm_s)
            vz = raw_zv if math.isfinite(raw_zv) else 0.0
            out.vz_mm_s = vz
            out.z_mm += vz * dt_s
        elif cfg.enable_3d_flight:
            vz = out.vz_mm_s if math.isfinite(out.vz_mm_s) else 0.0
            esc_prev = self._prev_escape_jump if prev_escape_jump is None else float(prev_escape_jump)
            raw_esc = float(motor.escape_jump)
            esc_now = raw_esc if math.isfinite(raw_esc) else 0.0
            grounded = out.z_mm <= (cfg.stand_height_mm + 0.10)
            if grounded and esc_now > 0.35 and esc_prev <= 0.35:
                vz = max(vz, esc_now * cfg.jump_vz_mm_s)

            a_z = 0.0
            if "aero_lift_uN" in bp:
                lift_un = float(bp["aero_lift_uN"])
                a_z = float(np.clip((lift_un - FLY_WEIGHT_UN) / FLY_MASS_KG_PER_MM_UN, -GRAVITY_MM_S2, 2.5 * GRAVITY_MM_S2))
            elif (not grounded) or vz > 0.0:
                # Once airborne (e.g. after escape jump takeoff), bilateral wingbeat sustains 3D flight;
                # grounded bilateral wing elevation (e.g. agonistic wing-threat) does not levitate.
                w_bi = min(float(motor.wing_left), float(motor.wing_right))
                if w_bi > 0.45:
                    lift_frac = (w_bi - 0.45) / 0.55
                    a_z = float(np.clip((lift_frac * 1.35 - 1.0) * GRAVITY_MM_S2, -GRAVITY_MM_S2, 1.5 * GRAVITY_MM_S2))
                else:
                    a_z = -GRAVITY_MM_S2

            if (not grounded) or vz > 0.0 or a_z > 0.0:
                vz = (vz + a_z * dt_s) * math.exp(-dt_s / 0.15)
                out.z_mm += vz * dt_s
                out.vz_mm_s = vz
            else:
                out.vz_mm_s = 0.0
            if prev_escape_jump is None:
                self._prev_escape_jump = esc_now

        return self.enforce_arena_bounds(out)

    def step_fly(
        self,
        fly: Any,
        pose: FlyPose3D | None = None,
        *,
        step_ms: int | None = None,
        conspecifics: Sequence[ConspecificBody] = (),
        extra_sensory: Mapping[str, Any] | None = None,
        z_vel_mm_s: float | None = None,
    ) -> tuple[FlyPose3D, FlyStepResult, dict[str, Any]]:
        """Run one closed-loop arena + FlyNet step: sense -> step CNS -> advance objects -> integrate pose."""
        cur_pose = self.pose if pose is None else pose
        actual_ms = int(self.config.dt_ms if step_ms is None else step_ms)
        if actual_ms < 1:
            actual_ms = 1
        wind_world = getattr(getattr(fly, "config", None), "body", "") == "mujoco_terrain"

        sensory_dict = self.sense_for_pose(cur_pose, conspecifics=conspecifics, wind_in_world_frame=wind_world)
        if extra_sensory:
            sensory_dict.update(extra_sensory)

        res: FlyStepResult = fly.step(**sensory_dict, step_ms=actual_ms)
        dt_s = actual_ms * 1e-3
        self.advance_objects(dt_s, target_pose=cur_pose)
        new_pose = self.integrate_pose(cur_pose, res.motor, dt_ms=float(actual_ms), z_vel_mm_s=z_vel_mm_s)
        self.pose = new_pose
        self.sim_time_ms += float(actual_ms)
        self.step_count += 1
        return new_pose, res, sensory_dict

    # -------------------------------------------------------------------
    # Strictly Pickle-Free Serialization (allow_pickle=False, 0.0 Drift)
    # -------------------------------------------------------------------
    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        """Serialize complete arena RNG, clock, wind, pose & mutable scene objects (`allow_pickle=False`)."""
        out: dict[str, np.ndarray] = {
            "rng_pcg64": _pack_pcg64(self._rng),
            "meta_scalars": np.array(
                [float(self.sim_time_ms), float(self.step_count), float(self._prev_escape_jump)],
                dtype=np.float64,
            ),
            "wind_world_m_s": self.wind_world_m_s.astype(np.float64, copy=True),
            "pose_vec": self.pose.to_vec12(),
            "pose_flags": np.array([1 if self.pose.is_flying else 0], dtype=np.int8),
        }

        # Landmarks
        n_lm = len(self.landmarks)
        out["lm_count"] = np.array([n_lm], dtype=np.int64)
        if n_lm > 0:
            out["lm_pos"] = np.array([lm.pos_mm for lm in self.landmarks], dtype=np.float64)
            out["lm_vel"] = np.array([lm.vel_mm_s for lm in self.landmarks], dtype=np.float64)
            out["lm_color"] = np.array([lm.color_rgbuv for lm in self.landmarks], dtype=np.float64)
            out["lm_scalars"] = np.array(
                [
                    [
                        lm.radius_mm,
                        lm.height_mm,
                        math.nan if lm.loom_l_over_v_ms is None else float(lm.loom_l_over_v_ms),
                        lm.loom_stop_dist_mm,
                    ]
                    for lm in self.landmarks
                ],
                dtype=np.float64,
            )
            out["lm_kind"] = np.array([lm.kind for lm in self.landmarks], dtype="U24")
            out["lm_name"] = np.array([lm.name for lm in self.landmarks], dtype="U64")

        # Food patches
        n_fp = len(self.food_patches)
        out["fp_count"] = np.array([n_fp], dtype=np.int64)
        if n_fp > 0:
            out["fp_scalars"] = np.array(
                [
                    [
                        fp.pos_mm[0], fp.pos_mm[1], fp.pos_mm[2],
                        fp.radius_mm, fp.height_mm, fp.source_strength,
                        fp.sucrose, fp.water, fp.bitter, fp.salt_mM,
                        fp.amino_acid, fp.fatty_acid, fp.sour_acid,
                        fp.hardness, fp.humidity_boost, fp.depletion_rate,
                        fp.color_rgbuv[0], fp.color_rgbuv[1], fp.color_rgbuv[2], fp.color_rgbuv[3],
                    ]
                    for fp in self.food_patches
                ],
                dtype=np.float64,
            )
            out["fp_name"] = np.array([fp.name for fp in self.food_patches], dtype="U64")
            owners: list[int] = []
            okeys: list[str] = []
            ovals: list[float] = []
            for idx, fp in enumerate(self.food_patches):
                for k, v in sorted(fp.odor.items()):
                    owners.append(idx)
                    okeys.append(str(k))
                    ovals.append(float(v))
            out["fp_odor_owner"] = np.array(owners, dtype=np.int64)
            out["fp_odor_key"] = np.array(okeys, dtype="U64")
            out["fp_odor_val"] = np.array(ovals, dtype=np.float64)

        # Thermal zones
        n_tz = len(self.thermal_zones)
        out["tz_count"] = np.array([n_tz], dtype=np.int64)
        if n_tz > 0:
            out["tz_scalars"] = np.array(
                [
                    [
                        tz.pos_mm[0], tz.pos_mm[1], tz.pos_mm[2],
                        tz.radius_mm, tz.delta_temp_c, tz.delta_humidity, tz.sharpness,
                    ]
                    for tz in self.thermal_zones
                ],
                dtype=np.float64,
            )
            out["tz_name"] = np.array([tz.name for tz in self.thermal_zones], dtype="U64")

        return out

    def load_state_dict_numpy(self, d: Mapping[str, np.ndarray]) -> None:
        """Restore complete arena state from pickle-free NumPy arrays with exact `0.0` drift."""
        if "rng_pcg64" in d:
            _unpack_pcg64(self._rng, d["rng_pcg64"])
        if "meta_scalars" in d:
            ms = np.asarray(d["meta_scalars"], dtype=np.float64).reshape(-1)
            if ms.size >= 1:
                self.sim_time_ms = float(ms[0])
            if ms.size >= 2:
                self.step_count = int(round(float(ms[1])))
            if ms.size >= 3:
                self._prev_escape_jump = float(ms[2])
        if "wind_world_m_s" in d:
            self.wind_world_m_s = np.asarray(d["wind_world_m_s"], dtype=np.float64).reshape(3).copy()
        if "pose_vec" in d:
            is_fl = bool(int(np.asarray(d["pose_flags"]).reshape(-1)[0]) != 0) if "pose_flags" in d else False
            self.pose = FlyPose3D.from_vec12(d["pose_vec"], is_flying=is_fl)

        if "lm_count" in d:
            n_lm = int(np.asarray(d["lm_count"]).reshape(-1)[0])
            lms: list[VisualLandmark] = []
            if n_lm > 0:
                pos_a = np.asarray(d["lm_pos"], dtype=np.float64)
                vel_a = np.asarray(d["lm_vel"], dtype=np.float64)
                col_a = np.asarray(d["lm_color"], dtype=np.float64)
                sc_a = np.asarray(d["lm_scalars"], dtype=np.float64)
                kind_a = np.asarray(d["lm_kind"])
                name_a = np.asarray(d["lm_name"])
                for i in range(n_lm):
                    lv_raw = float(sc_a[i, 2])
                    lms.append(
                        VisualLandmark(
                            kind=str(kind_a[i]),  # type: ignore[arg-type]
                            pos_mm=(float(pos_a[i, 0]), float(pos_a[i, 1]), float(pos_a[i, 2])),
                            radius_mm=float(sc_a[i, 0]),
                            height_mm=float(sc_a[i, 1]),
                            vel_mm_s=(float(vel_a[i, 0]), float(vel_a[i, 1]), float(vel_a[i, 2])),
                            color_rgbuv=(float(col_a[i, 0]), float(col_a[i, 1]), float(col_a[i, 2]), float(col_a[i, 3])),
                            loom_l_over_v_ms=None if math.isnan(lv_raw) else lv_raw,
                            loom_stop_dist_mm=float(sc_a[i, 3]),
                            name=str(name_a[i]),
                        )
                    )
            self.landmarks = lms

        if "fp_count" in d:
            n_fp = int(np.asarray(d["fp_count"]).reshape(-1)[0])
            fps: list[FoodPatch] = []
            if n_fp > 0:
                sc_a = np.asarray(d["fp_scalars"], dtype=np.float64)
                name_a = np.asarray(d["fp_name"])
                odor_maps: list[dict[str, float]] = [{} for _ in range(n_fp)]
                if "fp_odor_owner" in d:
                    owners = np.asarray(d["fp_odor_owner"], dtype=np.int64).ravel()
                    okeys = np.asarray(d["fp_odor_key"]).ravel()
                    ovals = np.asarray(d["fp_odor_val"], dtype=np.float64).ravel()
                    for ow, ok, ov in zip(owners, okeys, ovals):
                        if 0 <= int(ow) < n_fp:
                            odor_maps[int(ow)][str(ok)] = float(ov)
                for i in range(n_fp):
                    s = sc_a[i]
                    fps.append(
                        FoodPatch(
                            pos_mm=(float(s[0]), float(s[1]), float(s[2])),
                            radius_mm=float(s[3]),
                            height_mm=float(s[4]),
                            odor=odor_maps[i],
                            source_strength=float(s[5]),
                            sucrose=float(s[6]),
                            water=float(s[7]),
                            bitter=float(s[8]),
                            salt_mM=float(s[9]),
                            amino_acid=float(s[10]),
                            fatty_acid=float(s[11]),
                            sour_acid=float(s[12]),
                            hardness=float(s[13]),
                            humidity_boost=float(s[14]),
                            depletion_rate=float(s[15]),
                            color_rgbuv=(float(s[16]), float(s[17]), float(s[18]), float(s[19])),
                            name=str(name_a[i]),
                        )
                    )
            self.food_patches = fps

        if "tz_count" in d:
            n_tz = int(np.asarray(d["tz_count"]).reshape(-1)[0])
            tzs: list[ThermalZone] = []
            if n_tz > 0:
                sc_a = np.asarray(d["tz_scalars"], dtype=np.float64)
                name_a = np.asarray(d["tz_name"])
                for i in range(n_tz):
                    s = sc_a[i]
                    tzs.append(
                        ThermalZone(
                            pos_mm=(float(s[0]), float(s[1]), float(s[2])),
                            radius_mm=float(s[3]),
                            delta_temp_c=float(s[4]),
                            delta_humidity=float(s[5]),
                            sharpness=float(s[6]),
                            name=str(name_a[i]),
                        )
                    )
            self.thermal_zones = tzs

    state_dict = state_dict_numpy
    load_state_dict = load_state_dict_numpy

    def save(self, path: str | Path, *, compressed: bool = False) -> Path:
        """Save arena state to a strictly pickle-free `.npz` file (`allow_pickle=False`)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.state_dict_numpy()
        with open(target, "wb") as fh:
            if compressed:
                np.savez_compressed(fh, **arrays)
            else:
                np.savez(fh, **arrays)
        return target

    def load(self, path: str | Path) -> None:
        """Load arena state from a strictly pickle-free `.npz` file (`allow_pickle=False`)."""
        with np.load(Path(path), allow_pickle=False) as z:
            self.load_state_dict_numpy({k: z[k] for k in z.files})
