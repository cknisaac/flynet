"""Top-level unified FlyNet SDK (`FlyNet` & `list_presets`).

Couples the single-animal intact adult Drosophila CNS (`Janelia MaleCNS v1.0`
with `sex="male"|"female"` `fru`/`dsx` sexually dimorphic circuits)
with multi-modal sensory ports, natural sensory RL (`GRN/Nociceptor -> SEZ -> PAM/PPL1`),
5-zone compartmental Mushroom Body plasticity + `DPM/Orb2` LTM consolidation,
Pan-CNS plasticity (Central Complex `ER->EPG` multi-cue fusion, Antennal Lobe `LN->PN`, VNC reflex),
16-region 4-subtype Glial `[K+]_o` / `ATP` shuttle & `dFB/R5` `Sandman` homeostatic sleep,
3-compartment hemolymph/thermal/tracheal viscera & dual M/E circadian clock,
32-neuropeptide GPCR matrix & unified male/female (`sex="male"|"female"` `fru`/`dsx`) social state,
optional `25 µs` `Para` `Na+` Hodgkin-Huxley action-potential waveforms + ephaptic coupling,
virtual optogenetics & pharmacology, and swappable `57-DOF` 3D MuJoCo / VNC / Direct-DN bodies.
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .core import (
    GliaMetabolismSleepEngine,
    IndividualityConfig,
    MaleCNSEngine,
    MultiBranchDendriticTree,
    MushroomBody5Zone,
    NeuropeptideGPCRMatrix,
    PanCNSPlasticity,
    SpatialNeuromodConfig,
    SpatialNeuromodulatorGrid,
    SubMsHHEphapticSolver,
    VisceraEndocrineCircadianEngine,
    apply_developmental_variability,
    individuality_state_dict_numpy,
    parse_individuality_state_dict_numpy,
)
from .data.loader import load_preset_tables
from .inputs import (
    CompoundEyeVisionPort,
    DorsalOcelliPort,
    HopfStereoAristaPort,
    PharmacologyConfig,
    PharmacologyManager,
    VirtualOptogeneticsRig,
    WorldAndNaturalRLPort,
)
from .inputs.world_and_rl import GLOM_TO_IDX
from .outputs import create_output_port
from .types import (
    BodyMode,
    FlyConfig,
    FlyStepResult,
    MotorOutput,
    NeuralTelemetry,
    PresetName,
    SensoryInput,
    SexType,
    VisionArenaMode,
)

PRESET_CATALOG: dict[str, dict[str, Any]] = {
    "full_malecns": {
        "neurons": 164_587,
        "graded_neurons": 92_399,
        "spiking_neurons": 72_534,
        "synaptic_edges_csr": 6_901_264,
        "optic_lobe": "Native MaleCNS v1.0 4,109 R1-R8 -> 93,493 EM optic-lobe cells (graded + dual LPTC + spiking)",
        "recommended_hardware": "CUDA GPU (>= 4 GB VRAM) or desktop workstation CPU",
    },
    "fast_75k": {
        "neurons": 71_111,
        "graded_neurons": 350,
        "spiking_neurons": 71_090,
        "synaptic_edges_csr": 4_054_053,
        "optic_lobe": "Fast causal 30k-microvillus + chromatic/DRA/bilateral 29ch EM VPN -> full brain (+H1/l-LNv/HBeyelet) & VNC",
        "recommended_hardware": "CUDA GPU or modern multi-core CPU",
    },
    "lite_6k": {
        "neurons": 13_500,
        "graded_neurons": 350,
        "spiking_neurons": 13_496,
        "synaptic_edges_csr": 459_051,
        "optic_lobe": "Fast causal retina -> balanced EM MaleCNS subcircuit (29ch VPN + intact 2,635 ORNs + calyx/LVIN + 15-comp MB/FBN + CX/FC2 + 15-lineage VNC)",
        "recommended_hardware": "Any laptop CPU (~120+ sim-Hz) or GPU",
    },
}

_ENG_EXT_BUFFER_KEYS: frozenset[str] = frozenset({
    "_ext_ge",
    "_ext_gi",
    "_ext_g_glucl",
    "_ext_i_d_pA",
    "_ext_i_s_pA",
    "_ext_i_soma_pA",
    "_ext_g_opto",
    "_ext_i_opto_rev",
    "_ext_g_opto_cl",
    "_ext_presyn_avail",
    "_gk_extra_ext",
    "_ext_flags_t",
})


def list_presets() -> dict[str, dict[str, Any]]:
    """Return metadata describing available FlyNet connectome scale presets."""
    return {k: dict(v) for k, v in PRESET_CATALOG.items()}


def _quat_to_rotmat(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert unit quaternion `(w, x, y, z)` to `3x3` rotation matrix."""
    arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if arr.size < 4:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
    nrm = math.sqrt(w * w + x * x + y * y + z * z)
    if nrm <= 1e-12:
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


def _euler_ypr_to_rotmat(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Intrinsic Z-Y-X `(yaw, pitch, roll)` rotation matrix."""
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


def _wind_to_head_frame(
    wind_vec: Sequence[float] | None,
    body_pose: Mapping[str, Any] | None,
) -> tuple[float, float]:
    """Project 2D/3D world airflow vector into head-frame `(wind_fwd, wind_lat)` (m/s)."""
    if wind_vec is None:
        return 0.0, 0.0
    w = np.asarray(wind_vec, dtype=np.float64).reshape(-1)
    if w.size < 2:
        return 0.0, 0.0
    w_world = np.zeros(3, dtype=np.float64)
    w_world[: min(3, w.size)] = w[: min(3, w.size)]
    if not np.all(np.isfinite(w_world)):
        return 0.0, 0.0
    if not body_pose:
        return float(w_world[0]), float(w_world[1])

    r_head = np.eye(3, dtype=np.float64)
    rotated = False
    if "thorax_quat" in body_pose:
        r_head = _quat_to_rotmat(body_pose["thorax_quat"])
        rotated = True
    elif "quat" in body_pose:
        r_head = _quat_to_rotmat(body_pose["quat"])
        rotated = True
    if "head_angles_rad" in body_pose:
        ha = np.asarray(body_pose["head_angles_rad"], dtype=np.float64).reshape(-1)
        if ha.size >= 3 and (abs(float(ha[0])) > 1e-9 or abs(float(ha[1])) > 1e-9 or abs(float(ha[2])) > 1e-9):
            r_head = r_head @ _euler_ypr_to_rotmat(float(ha[0]), float(ha[1]), float(ha[2]))
            rotated = True
    if not rotated:
        return float(w_world[0]), float(w_world[1])
    u_head = r_head.T @ w_world
    return float(u_head[0]), float(u_head[1])


def _compute_visual_contrast(vision: np.ndarray | torch.Tensor) -> float:
    """Compute normalized `[0, 1]` spatial visual contrast of a vision frame for CX cue weighting."""
    if isinstance(vision, torch.Tensor):
        if vision.numel() == 0:
            return 0.0
        im_t = vision.detach()
        im_t = (im_t.to(dtype=torch.float32) / 255.0) if (not im_t.is_floating_point()) else im_t.to(dtype=torch.float32)
        im_t = torch.nan_to_num(im_t, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
        if im_t.ndim == 3:
            if im_t.shape[-1] in (1, 3, 4):
                im_t = im_t.mean(dim=-1)
            elif im_t.shape[0] in (1, 3, 4):
                im_t = im_t.mean(dim=0)
        return float(max(0.0, min(1.0, float(im_t.std(unbiased=False).item()) * 3.5)))
    im = np.asarray(vision)
    if im.size == 0:
        return 0.0
    im_f = (im.astype(np.float32) / 255.0) if np.issubdtype(im.dtype, np.integer) else im.astype(np.float32)
    im_f = np.nan_to_num(im_f, nan=0.0, posinf=1.0, neginf=0.0)
    im_f = np.clip(im_f, 0.0, 1.0)
    if im_f.ndim == 3:
        # Collapse RGB/RGBA channel axis to luminance before spatial contrast std
        if im_f.shape[-1] in (1, 3, 4):
            im_f = im_f.mean(axis=-1)
        elif im_f.shape[0] in (1, 3, 4):
            im_f = im_f.mean(axis=0)
    return float(np.clip(float(np.std(im_f)) * 3.5, 0.0, 1.0))


def _extract_cva_from_odor_single(spec: Any, da1_idx: int) -> float:
    """Extract steady-state `cVA` (`Or67d`/`DA1`) stimulus level from a mono odor dict or vector."""
    if spec is None:
        return 0.0
    if isinstance(spec, Mapping):
        best = 0.0
        for k, v in spec.items():
            kl = str(k).strip().lower()
            if kl in ("cva_pheromone", "cva", "da1", "orn_da1"):
                try:
                    best = max(best, float(v))
                except (TypeError, ValueError):
                    pass
        return best
    arr = np.asarray(spec, dtype=np.float64)
    if arr.ndim == 1 and arr.size > da1_idx:
        return max(0.0, float(arr[da1_idx]))
    if arr.ndim == 2 and arr.shape[-1] > da1_idx:
        return max(0.0, float(np.max(arr[:, da1_idx])))
    return 0.0


def _extract_cva_from_odor(
    odor: np.ndarray | Mapping[str, Any] | Sequence[Any] | None,
    da1_idx: int,
) -> float:
    """Extract steady-state `cVA` (`Or67d`/`DA1`) intensity from any mono/stereo/plume odor input."""
    if odor is None:
        return 0.0
    if isinstance(odor, Mapping):
        if "left" in odor or "right" in odor or "L" in odor or "R" in odor:
            return max(
                _extract_cva_from_odor_single(odor.get("left", odor.get("L")), da1_idx),
                _extract_cva_from_odor_single(odor.get("right", odor.get("R")), da1_idx),
            )
        if "plume" in odor:
            return _extract_cva_from_odor_single(odor.get("plume"), da1_idx)
        return _extract_cva_from_odor_single(odor, da1_idx)
    if isinstance(odor, (tuple, list)) and len(odor) == 2 and (
        isinstance(odor[0], (Mapping, np.ndarray, list, tuple)) or odor[0] is None
    ):
        return max(
            _extract_cva_from_odor_single(odor[0], da1_idx),
            _extract_cva_from_odor_single(odor[1], da1_idx),
        )
    return _extract_cva_from_odor_single(odor, da1_idx)


def _merge_cva_single_side(spec: Any, cva: float) -> Any:
    """Return a copy of a single-side odor spec with `cVA_pheromone` merged in without mutating input."""
    if spec is None:
        return {"cVA_pheromone": cva}
    if isinstance(spec, Mapping):
        out = dict(spec)
        out["cVA_pheromone"] = max(float(out.get("cVA_pheromone", 0.0)), cva)
        return out
    arr = np.asarray(spec, dtype=np.float64).copy()
    if arr.ndim == 1 and arr.size >= 14:
        arr[1] = max(float(arr[1]), 0.98 * cva)    # DA1 (idx 1 in both 51 & 53 canonical tuples)
        arr[13] = max(float(arr[13]), 0.52 * cva)  # DL3 (idx 13 in both 51 & 53 canonical tuples)
        return arr
    return {"cVA_pheromone": cva}


def _merge_cva_into_odor(
    odor: np.ndarray | Mapping[str, Any] | Sequence[Any] | None,
    cva_pheromone: float,
) -> Any:
    """Non-mutating merge of explicit `cva_pheromone` into any mono/stereo/plume odor input."""
    cva = float(cva_pheromone)
    if cva <= 0.0:
        return odor
    if odor is None:
        return {"cVA_pheromone": cva}
    if isinstance(odor, Mapping):
        if "left" in odor or "right" in odor or "L" in odor or "R" in odor:
            out = dict(odor)
            lk = "left" if "left" in out else ("L" if "L" in out else "left")
            rk = "right" if "right" in out else ("R" if "R" in out else "right")
            out[lk] = _merge_cva_single_side(out.get(lk), cva)
            out[rk] = _merge_cva_single_side(out.get(rk), cva)
            return out
        if "plume" in odor:
            out = dict(odor)
            out["plume"] = _merge_cva_single_side(out.get("plume"), cva)
            return out
        return _merge_cva_single_side(odor, cva)
    if isinstance(odor, (tuple, list)) and len(odor) == 2:
        if (
            isinstance(odor[0], Mapping)
            or isinstance(odor[1], Mapping)
            or odor[0] is None
            or odor[1] is None
        ):
            return (_merge_cva_single_side(odor[0], cva), _merge_cva_single_side(odor[1], cva))
        l_arr = np.asarray(odor[0], dtype=np.float64).copy()
        r_arr = np.asarray(odor[1], dtype=np.float64).copy()
        if l_arr.ndim == 1 and r_arr.ndim == 1 and l_arr.size >= 14 and r_arr.size >= 14:
            l_arr[1] = max(float(l_arr[1]), 0.98 * cva)
            l_arr[13] = max(float(l_arr[13]), 0.52 * cva)
            r_arr[1] = max(float(r_arr[1]), 0.98 * cva)
            r_arr[13] = max(float(r_arr[13]), 0.52 * cva)
            return (l_arr, r_arr)
    arr = np.asarray(odor, dtype=np.float64).copy()
    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 14:
        arr[:, 1] = np.maximum(arr[:, 1], 0.98 * cva)
        arr[:, 13] = np.maximum(arr[:, 13], 0.52 * cva)
        return arr
    if arr.ndim == 1 and arr.size >= 14:
        arr[1] = max(float(arr[1]), 0.98 * cva)
        arr[13] = max(float(arr[13]), 0.52 * cva)
        return arr
    return {"cVA_pheromone": cva}


def _pack_body_pose(pose: Mapping[str, Any], prefix: str = "meta__last_body_pose__") -> dict[str, np.ndarray]:
    """Serialize `FlyNet._last_body_pose` into strictly pickle-free typed NumPy arrays."""
    out: dict[str, np.ndarray] = {}
    for k, v in pose.items():
        ks = str(k)
        if isinstance(v, (bool, np.bool_)):
            out[f"{prefix}b__{ks}"] = np.array([1 if bool(v) else 0], dtype=np.int8)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            out[f"{prefix}f__{ks}"] = np.array([float(v)], dtype=np.float64)
        elif isinstance(v, np.ndarray):
            if v.dtype != object:
                out[f"{prefix}a__{ks}"] = v.copy()
        elif isinstance(v, (list, tuple)):
            if all(isinstance(x, str) for x in v):
                s_vals = [str(x) for x in v]
                w_u = max(1, max((len(s) for s in s_vals), default=1))
                out[f"{prefix}ls__{ks}"] = np.array(s_vals, dtype=f"U{w_u}")
            elif all(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) for x in v):
                out[f"{prefix}a__{ks}"] = np.asarray(v, dtype=np.float64)
        elif isinstance(v, Mapping):
            raw_keys = sorted(v.keys(), key=lambda mk: str(mk))
            if all(isinstance(v[mk], (int, float, np.integer, np.floating)) and not isinstance(v[mk], (bool, np.bool_)) for mk in raw_keys):
                s_keys = [str(mk) for mk in raw_keys]
                w_u = max(1, max((len(s) for s in s_keys), default=1))
                out[f"{prefix}dk__{ks}"] = np.array(s_keys, dtype=f"U{w_u}")
                out[f"{prefix}dv__{ks}"] = np.array([float(v[mk]) for mk in raw_keys], dtype=np.float64)
    return out


def _unpack_body_pose(z: Any, prefix: str = "meta__last_body_pose__") -> dict[str, Any]:
    """Deserialize `FlyNet._last_body_pose` from pickle-free typed NumPy arrays."""
    pose: dict[str, Any] = {}
    dict_keys: dict[str, list[str]] = {}
    dict_vals: dict[str, np.ndarray] = {}
    plen = len(prefix)
    for key in z.files:
        if not key.startswith(prefix):
            continue
        rem = key[plen:]
        if rem.startswith("b__"):
            pose[rem[3:]] = bool(int(np.asarray(z[key]).reshape(-1)[0]) != 0)
        elif rem.startswith("f__"):
            pose[rem[3:]] = float(np.asarray(z[key]).reshape(-1)[0])
        elif rem.startswith("a__"):
            pose[rem[3:]] = np.asarray(z[key]).copy()
        elif rem.startswith("ls__"):
            pose[rem[4:]] = [str(x) for x in np.asarray(z[key]).ravel()]
        elif rem.startswith("dk__"):
            dict_keys[rem[4:]] = [str(x) for x in np.asarray(z[key]).ravel()]
        elif rem.startswith("dv__"):
            dict_vals[rem[4:]] = np.asarray(z[key], dtype=np.float64).ravel()
    for dk, ks in dict_keys.items():
        vs = dict_vals.get(dk)
        if vs is not None:
            pose[dk] = {k: float(v) for k, v in zip(ks, vs)}
    return pose


def _extract_prefixed_numpy(z: Any, prefix: str) -> dict[str, np.ndarray]:
    plen = len(prefix)
    return {key[plen:]: z[key] for key in z.files if key.startswith(prefix)}


class FlyNet:
    """Living, plug-and-play whole-organism *Drosophila melanogaster* (`MaleCNS v1.0`)."""

    def __init__(
        self,
        config: FlyConfig | None = None,
        *,
        preset: PresetName | None = None,
        body: BodyMode | None = None,
        device: str | None = None,
        dt_ms: float | None = None,
        step_ms: int | None = None,
        plasticity: bool | None = None,
        vision_arena: VisionArenaMode | None = None,
        fov_deg: float | None = None,
        audio_sample_rate_hz: int | None = None,
        ambient_world_noise: bool | None = None,
        ou_noise_scale: float | None = None,
        enable_gap_junctions: bool | None = None,
        enable_neuromodulators: bool | None = None,
        enable_5zone_mb: bool | None = None,
        enable_pan_cns_plasticity: bool | None = None,
        enable_glia_sleep: bool | None = None,
        enable_3d_dendrites: bool | None = None,
        enable_viscera_endocrine: bool | None = None,
        enable_neuropeptides: bool | None = None,
        enable_subms_hh: bool | None = None,
        hh_substeps: int | None = None,
        enable_ephaptic: bool | None = None,
        enable_quantal_noise: bool | None = None,
        enable_spontaneous_minis: bool | None = None,
        quantal_tbar_mode: str | None = None,
        dendrite_topology: str | None = None,
        pharmacology: PharmacologyConfig | Mapping[str, float] | None = None,
        sex: SexType | None = None,
        individual_seed: int | None = None,
        individuality_config: IndividualityConfig | Mapping[str, Any] | None = None,
        enable_spatial_neuromod: bool | None = None,
        spatial_neuromod_config: SpatialNeuromodConfig | Mapping[str, Any] | None = None,
        enable_lal_dn_plasticity: bool | None = None,
        enable_opponent_z_wait: bool | None = None,
        exploration_babble_ns: float | None = None,
        enable_multihop_and_disinh_plasticity: bool | None = None,
        enable_structural_brp_plasticity: bool | None = None,
        enable_bilateral_em_completeness_scaling: bool | None = None,
        enable_intrinsic_cell_diversity: bool | None = None,
        seed: int | None = None,
        data_dir: Path | str | None = None,
    ) -> None:
        base = config if config is not None else FlyConfig()
        overrides: dict[str, Any] = {}
        for key, val in (
            ("preset", preset),
            ("body", body),
            ("device", device),
            ("dt_ms", dt_ms),
            ("step_ms", step_ms),
            ("plasticity", plasticity),
            ("vision_arena", vision_arena),
            ("fov_deg", fov_deg),
            ("audio_sample_rate_hz", audio_sample_rate_hz),
            ("ambient_world_noise", ambient_world_noise),
            ("ou_noise_scale", ou_noise_scale),
            ("enable_gap_junctions", enable_gap_junctions),
            ("enable_neuromodulators", enable_neuromodulators),
            ("enable_5zone_mb", enable_5zone_mb),
            ("enable_pan_cns_plasticity", enable_pan_cns_plasticity),
            ("enable_glia_sleep", enable_glia_sleep),
            ("enable_3d_dendrites", enable_3d_dendrites),
            ("enable_viscera_endocrine", enable_viscera_endocrine),
            ("enable_neuropeptides", enable_neuropeptides),
            ("enable_subms_hh", enable_subms_hh),
            ("hh_substeps", hh_substeps),
            ("enable_ephaptic", enable_ephaptic),
            ("enable_quantal_noise", enable_quantal_noise),
            ("enable_spontaneous_minis", enable_spontaneous_minis),
            ("quantal_tbar_mode", quantal_tbar_mode),
            ("dendrite_topology", dendrite_topology),
            ("pharmacology", pharmacology),
            ("sex", sex),
            ("individual_seed", individual_seed),
            ("individuality_config", individuality_config),
            ("enable_spatial_neuromod", enable_spatial_neuromod),
            ("spatial_neuromod_config", spatial_neuromod_config),
            ("enable_lal_dn_plasticity", enable_lal_dn_plasticity),
            ("enable_opponent_z_wait", enable_opponent_z_wait),
            ("exploration_babble_ns", exploration_babble_ns),
            ("enable_multihop_and_disinh_plasticity", enable_multihop_and_disinh_plasticity),
            ("enable_structural_brp_plasticity", enable_structural_brp_plasticity),
            ("enable_bilateral_em_completeness_scaling", enable_bilateral_em_completeness_scaling),
            ("enable_intrinsic_cell_diversity", enable_intrinsic_cell_diversity),
            ("seed", seed),
            ("data_dir", data_dir),
        ):
            if val is not None:
                overrides[key] = val
        self.config: FlyConfig = replace(base, **overrides) if overrides else base

        sex_norm = str(self.config.sex).strip().lower()
        if sex_norm not in ("male", "female"):
            raise ValueError(f"sex must be 'male' or 'female', got {self.config.sex!r}")
        if sex_norm != self.config.sex:
            self.config = replace(self.config, sex=sex_norm)  # type: ignore[arg-type]

        # 1. Core Intact MaleCNS v1.0 Biophysical Engine
        self.engine = MaleCNSEngine(
            config=self.config,
            enable_quantal_noise=self.config.enable_quantal_noise,
            enable_spontaneous_minis=self.config.enable_spontaneous_minis,
            quantal_tbar_mode=self.config.quantal_tbar_mode,
            individual_seed=self.config.individual_seed,
            individuality_config=self.config.individuality_config,
            enable_bilateral_em_completeness_scaling=self.config.enable_bilateral_em_completeness_scaling,
            enable_intrinsic_cell_diversity=self.config.enable_intrinsic_cell_diversity,
        )

        # 2. 5-Zone Mushroom Body Plasticity + Pan-CNS (CX/AL/VNC) Plasticity
        self.mb: MushroomBody5Zone | None = (
            MushroomBody5Zone(self.engine, dt_ms=self.config.dt_ms)
            if self.config.enable_5zone_mb
            else None
        )
        self.pan_plasticity: PanCNSPlasticity | None = (
            PanCNSPlasticity(self.engine, dt_ms=self.config.dt_ms)
            if self.config.enable_pan_cns_plasticity
            else None
        )
        if self.pan_plasticity is not None:
            self.pan_plasticity.enable_lal_dn_plasticity = bool(self.config.enable_lal_dn_plasticity)
            self.pan_plasticity.enable_opponent_z_wait = bool(self.config.enable_opponent_z_wait)
            self.pan_plasticity.exploration_babble_ns = max(0.0, float(self.config.exploration_babble_ns))
            self.pan_plasticity.enable_multihop_and_disinh_plasticity = bool(self.config.enable_multihop_and_disinh_plasticity)
            self.pan_plasticity.enable_structural_brp_plasticity = bool(self.config.enable_structural_brp_plasticity)
        self.freeze_plasticity(not self.config.plasticity)

        # 3. 16-Region 4-Subtype Glia/[K+]_o/ATP/Sleep + 2-Level 8-Branch 3D Dendrites + Viscera/Circadian + 32 Peptides
        self.glia: GliaMetabolismSleepEngine | None = (
            GliaMetabolismSleepEngine(self.engine, dt_ms=self.config.dt_ms)
            if self.config.enable_glia_sleep
            else None
        )
        self.dendrites: MultiBranchDendriticTree | None = (
            MultiBranchDendriticTree(
                self.engine,
                dt_ms=self.config.dt_ms,
                enable_nmda=True,
                topology=self.config.dendrite_topology,
            )
            if self.config.enable_3d_dendrites
            else None
        )
        self.viscera: VisceraEndocrineCircadianEngine | None = (
            VisceraEndocrineCircadianEngine(self.engine, dt_ms=self.config.dt_ms, sex=self.config.sex)
            if self.config.enable_viscera_endocrine
            else None
        )
        self.peptides: NeuropeptideGPCRMatrix | None = (
            NeuropeptideGPCRMatrix(self.engine, dt_ms=self.config.dt_ms, sex=self.config.sex)
            if self.config.enable_neuropeptides
            else None
        )

        # 3b. Optional 3D Voxelized Volume-Transmission Neuromodulator PDE Grid (DA/OA/5-HT/NO/Peptides)
        if self.config.enable_spatial_neuromod:
            snm_raw = self.config.spatial_neuromod_config
            if snm_raw is None or isinstance(snm_raw, SpatialNeuromodConfig):
                snm_cfg: SpatialNeuromodConfig | None = snm_raw
            elif isinstance(snm_raw, Mapping):
                snm_cfg = SpatialNeuromodConfig(**dict(snm_raw))
            else:
                raise TypeError(
                    f"Expected SpatialNeuromodConfig, mapping, or None for spatial_neuromod_config, got {type(snm_raw)!r}"
                )
            self.spatial_neuromod: SpatialNeuromodulatorGrid | None = SpatialNeuromodulatorGrid(
                engine=self.engine,
                config=snm_cfg,
                device=self.engine.device,
                peptides=self.peptides,
            )
        else:
            self.spatial_neuromod = None

        # 4. Optional Sub-Millisecond (25 µs) Para Na+ Hodgkin-Huxley & Ephaptic Solver
        self.hh_solver: SubMsHHEphapticSolver | None = (
            SubMsHHEphapticSolver(
                self.engine,
                substeps=self.config.hh_substeps,
                enable_ephaptic=self.config.enable_ephaptic,
            )
            if self.config.enable_subms_hh
            else None
        )

        # 5. Plug-and-Play Multi-Modal Sensory, Natural RL, Optogenetics & Pharmacology Ports
        self.vision_port = CompoundEyeVisionPort(
            vision_arena=self.config.vision_arena,
            fov_deg=self.config.fov_deg,
            device=str(self.engine.device),
            seed=self.config.seed,
            sex=self.config.sex,
        )
        self.ocelli_port = DorsalOcelliPort()
        self.audition_port = HopfStereoAristaPort(
            audio_sample_rate_hz=self.config.audio_sample_rate_hz,
            seed=self.config.seed,
        )
        self.world_port = WorldAndNaturalRLPort(
            ambient_world_noise=self.config.ambient_world_noise,
            seed=self.config.seed,
        )
        self.opto = VirtualOptogeneticsRig()

        pharm_raw = self.config.pharmacology
        if isinstance(pharm_raw, PharmacologyConfig) or pharm_raw is None:
            pharm_cfg: PharmacologyConfig | None = pharm_raw
        elif isinstance(pharm_raw, Mapping):
            pharm_cfg = PharmacologyConfig(initial_drugs_uM={str(k): float(v) for k, v in pharm_raw.items()})
        else:
            raise TypeError(f"Expected PharmacologyConfig, mapping, or None for pharmacology, got {type(pharm_raw)!r}")
        self.pharmacology = PharmacologyManager(config=pharm_cfg)
        self.pharmacology.sync_to_engine(self.engine)

        # 6. Swappable Output / 57-DOF 3D Embodiment Adapter
        self.body_port = create_output_port(self.config.body, engine=self.engine)
        self._last_v_fwd: float = 0.0
        self._last_v_lat: float = 0.0
        self._last_body_pose: dict[str, Any] = {}

        # Cached population indices for fast telemetry readout
        self._da1_glom_idx: int = int(GLOM_TO_IDX.get("DA1", 1))
        self._idx_kc = torch.as_tensor(
            self.engine.resolve_indices("KC"), dtype=torch.long, device=self.engine.device
        )
        self._idx_mbon_app = torch.as_tensor(
            self.engine.resolve_indices("MBON_approach"), dtype=torch.long, device=self.engine.device
        )
        self._idx_mbon_avd = torch.as_tensor(
            self.engine.resolve_indices("MBON_avoid"), dtype=torch.long, device=self.engine.device
        )
        self._idx_dpm = self.engine.resolve_indices("DPM")
        self._dn_telemetry_groups: dict[str, torch.Tensor] = {
            name: torch.as_tensor(
                self.engine.resolve_indices(query), dtype=torch.long, device=self.engine.device
            )
            for name, query in (
                ("forward", "DN_forward"),
                ("turn_L", "DN_turn_L"),
                ("turn_R", "DN_turn_R"),
                ("escape", "DN_escape"),
                ("halt", "DN_halt"),
                ("groom", "DN_groom"),
                ("wing_L", "DN_wing_L"),
                ("wing_R", "DN_wing_R"),
            )
        }
        self._dn_telemetry_names: tuple[str, ...] = tuple(self._dn_telemetry_groups.keys())
        self._last_oa_vuma1_f: float = 0.0
        self._cached_atp_g_t: torch.Tensor = torch.ones((), dtype=torch.float32, device=self.engine.device)
        self._cached_atp_g_f: float = 1.0
        self._shy_acc_dt_s: float = 0.0
        self._shy_last_dp: float = 0.0

    @property
    def preset(self) -> PresetName:
        return self.config.preset

    @property
    def body(self) -> BodyMode:
        return self.config.body

    @property
    def num_neurons(self) -> int:
        return self.engine.num_neurons

    @property
    def sex(self) -> SexType:
        return self.config.sex

    @property
    def individual_seed(self) -> int | None:
        return self.engine.individual_seed

    def register_output_channel(
        self,
        name: str,
        query: int | str | Sequence[int | str],
        *,
        tau_ms: float = 15.0,
        gain: float = 1.0,
        threshold: float | None = None,
        side: str | None = None,
    ) -> np.ndarray:
        """Bind any custom neuron / Descending Neuron population to `res.motor.custom_channels[name]`."""
        return self.body_port.register_channel(
            name=name,
            query=query,
            tau_ms=tau_ms,
            gain=gain,
            threshold=threshold,
            side=side,
        )

    def freeze_plasticity(self, frozen: bool = True) -> None:
        """Freeze (`True`) or unfreeze (`False`) all MB, Pan-CNS, SIZ homeostasis & NMJ PHP plasticity."""
        f = bool(frozen)
        self.config.plasticity = not f
        if self.mb is not None:
            self.mb.freeze(f)
        if self.pan_plasticity is not None:
            self.pan_plasticity.freeze(f)
        if hasattr(self, "engine") and self.engine is not None and hasattr(self.engine, "_siz_frozen"):
            self.engine._siz_frozen = f
        if hasattr(self, "body_port") and self.body_port is not None and hasattr(self.body_port, "freeze_php"):
            self.body_port.freeze_php = f

    def set_plasticity(self, enabled: bool) -> None:
        """Convenience alias for `freeze_plasticity(not enabled)`."""
        self.freeze_plasticity(not bool(enabled))

    def apply_drug(
        self,
        drug: str,
        concentration_uM: float | None = None,
        *,
        concentration_nM: float | None = None,
        tau_onset_ms: float = 0.0,
    ) -> dict[str, float]:
        """Apply a virtual bath/hemolymph drug concentration (`uM` or `nM`) and sync to the CNS engine."""
        return self.pharmacology.apply_drug(
            drug,
            concentration_uM=concentration_uM,
            concentration_nM=concentration_nM,
            tau_onset_ms=tau_onset_ms,
            engine=self.engine,
        )

    def washout(
        self,
        drug: str | None = None,
        *,
        tau_washout_ms: float = 0.0,
    ) -> dict[str, float]:
        """Wash out a single drug or all active bath drugs (`drug=None`) and sync to the CNS engine."""
        return self.pharmacology.washout(
            drug=drug,
            tau_washout_ms=tau_washout_ms,
            engine=self.engine,
        )

    def immune_challenge(
        self,
        pathogen_load: float = 0.8,
        *,
        kind: str = "gram_pos",
    ) -> dict[str, float]:
        """Inject a Gram-positive (Toll) or Gram-negative (IMD) bacterial challenge into hemolymph."""
        if self.viscera is None:
            return {}
        return self.viscera.immune_challenge(float(pathogen_load), kind=kind)

    def deliver_sex_peptide(self, dose: float = 1.0) -> dict[str, float]:
        """Deliver male seminal Sex Peptide (`SP -> SPR -> SAG` post-mating switch) in female mode."""
        if self.config.sex != "female":
            raise ValueError("deliver_sex_peptide() is only valid in female mode (sex='female')")
        if self.viscera is None:
            return {
                "sex_peptide_level": 0.0,
                "egg_load": 0.0,
                "spr_sag_silencing": 0.0,
                "sag_activity": 1.0,
                "mating_count": 0.0,
            }
        sp_lvl = self.viscera.deliver_sex_peptide(amount=float(dose))
        return {
            "sex_peptide_level": float(sp_lvl),
            "egg_load": float(self.viscera.egg_load),
            "spr_sag_silencing": float(self.viscera.spr_sag_silencing),
            "sag_activity": float(self.viscera.sag_activity),
            "mating_count": float(self.viscera.mating_count),
        }

    def set_adult_age_days(
        self,
        days: float,
        *,
        social_experience: float | None = None,
    ) -> None:
        """Set adult post-eclosion age in days (and optionally social housing experience) for Corpora Allata JH."""
        if self.viscera is None:
            return
        self.viscera.set_adult_age_days(float(days))
        if social_experience is not None:
            self.viscera.set_social_experience(float(social_experience))

    def _step_core_1ms(
        self,
        *,
        is_sleeping: bool = False,
        arousal_shock: float = 0.0,
        dishabituate_signal: float = 0.0,
        sugar_input: float = 0.0,
        water_input: float = 0.0,
        caloric_density: float | None = None,
        amino_acid_input: float = 0.0,
        protein_ingest: float = 0.0,
        salt_mM_input: float = 0.0,
        bitter_input: float = 0.0,
        food_hardness: float = 0.20,
        male_pheromone: float = 0.0,
        female_pheromone: float = 0.0,
        cva_pheromone: float = 0.0,
        crowding_drive: float = 0.0,
        song_ipi_drive: float = 0.0,
        muscle_power_uW: float = 0.0,
        flight_power_uW: float | None = None,
        leg_power_uW: float | None = None,
        ambient_temp_c: float = 23.0,
        humidity_rel: float = 0.55,
        light_level: float = 0.5,
        visual_wake_drive: float | None = None,
        v_fwd: float = 0.0,
        v_lat: float = 0.0,
        locomotor_speed_mm_s: float | None = None,
        visual_contrast: float | None = None,
        visual_landmark_rad: float | None = None,
        sky_pol_degree: float | None = None,
        sky_pol_angle_rad: float | None = None,
        sky_grad_degree: float = 0.0,
        sky_grad_angle_rad: float = 0.0,
        wind_fwd: float = 0.0,
        wind_lat: float = 0.0,
        tarsal_sweet_6: np.ndarray | Sequence[float] | None = None,
        tarsal_bitter_6: np.ndarray | Sequence[float] | None = None,
        step_pharmacology: bool = True,
        _read_vision_sky_grad: bool = False,
    ) -> torch.Tensor:
        """Advance Pharmacology + 3D Dendrites + Viscera/Circadian + 32 Peptides + Glia/Sleep/SHY + CNS + Spatial Neuromod + Plasticity by 1 ms."""
        if step_pharmacology:
            self.pharmacology.step_1ms(self.engine)

        # Clean zero-double-advance handshake between 2-level 8-branch dendrites & 25 us HH solver
        if self.dendrites is not None:
            if self.hh_solver is not None:
                self.dendrites.stage_1ms_spmv(self.engine)
            else:
                self.dendrites.step_1ms(self.engine, return_metrics=False)

        eff_sleeping = bool(
            is_sleeping or (self.glia is not None and self.glia.autonomous_sleeping and arousal_shock < 0.35)
        )
        pes_active = bool(self.glia is not None and self.glia.sleep_stage == 2)
        if self.viscera is not None:
            sp_for_visc = float(self.glia._cached_sp_val) if self.glia is not None else 0.0
            self.viscera.step_1ms(
                self.engine,
                sugar_input=sugar_input,
                water_input=water_input,
                caloric_density=caloric_density,
                amino_acid_input=amino_acid_input,
                protein_ingest=protein_ingest,
                salt_mM_input=salt_mM_input,
                bitter_input=bitter_input,
                food_hardness=food_hardness,
                muscle_power_uW=muscle_power_uW,
                flight_power_uW=flight_power_uW,
                leg_power_uW=leg_power_uW,
                ambient_temp_c=ambient_temp_c,
                humidity_rel=humidity_rel,
                light_level=light_level,
                is_sleeping=eff_sleeping,
                pes_active=pes_active,
                sleep_pressure=sp_for_visc,
                conspecific_density=(float(crowding_drive) if float(crowding_drive) > 0.0 else None),
                peptides=self.peptides,
                return_metrics=False,
                sync_interval_ms=10,
            )
            self.engine.set_chill_coma_paralysis(self.viscera.chill_coma_paralysis)
        else:
            self.engine.set_body_temperature_c(ambient_temp_c)

        if self.peptides is not None:
            m_drv = self.viscera.mating_drive if self.viscera is not None else 0.5
            m_ref = self.viscera.mating_refractory if self.viscera is not None else 0.0
            sp_lvl = self.viscera.sex_peptide_level if self.viscera is not None else 0.0
            egg_ld = (
                self.viscera.egg_load
                if self.viscera is not None
                else (0.65 if self.config.sex == "female" else 0.0)
            )
            nem_pep = self.viscera.nemuri_level if self.viscera is not None else 0.0
            ovi_cd = self.viscera.oviposition_refractory_ms if self.viscera is not None else 0.0
            sub_sweet = float(max(0.0, min(1.0, (sugar_input + 0.5 * water_input) * max(0.0, 1.0 - food_hardness))))
            sub_avers = float(max(bitter_input, 1.0 if salt_mM_input > 200.0 else 0.0))
            self.peptides.step_1ms(
                self.engine,
                male_pheromone=male_pheromone,
                female_pheromone=female_pheromone,
                cva_pheromone=cva_pheromone,
                mating_drive=m_drv,
                mating_refractory=m_ref,
                song_ipi_drive=song_ipi_drive,
                sex_peptide_level=sp_lvl,
                egg_load=egg_ld,
                substrate_soft_sweet=sub_sweet,
                substrate_aversive=sub_avers,
                crowding_drive=crowding_drive,
                nemuri_level=nem_pep,
                ovi_cooldown_ms=ovi_cd,
                viscera=self.viscera,
                return_metrics=False,
            )

        if self.glia is not None:
            zt_now = self.viscera.circadian_hour if self.viscera is not None else 2.0
            e_res = self.viscera.energy_reserve if self.viscera is not None else 0.55
            po2_now = self.viscera.tracheal_po2_kPa if self.viscera is not None else 18.0
            po2_3 = self.viscera.tracheal_po2_3_kPa if self.viscera is not None else None
            temp_3 = self.viscera.temp_3_c if self.viscera is not None else None
            treh_3 = self.viscera.trehalose_3_mM if self.viscera is not None else None
            nem_lvl = self.viscera.nemuri_level if self.viscera is not None else 0.0
            hsp70_lvl = self.viscera.hsp70_level if self.viscera is not None else 0.0
            coma_lvl = self.viscera.chill_coma_state if self.viscera is not None else 0.0
            hk_exc = self.viscera.hemo_k_excess if self.viscera is not None else 0.0
            e20_lvl = self.viscera.ecdysone_20e if self.viscera is not None else 0.12
            if visual_wake_drive is not None:
                vis_wake = max(0.0, min(1.0, float(visual_wake_drive))) if not eff_sleeping else 0.0
            else:
                vis_wake = max(0.0, min(1.0, (light_level - 0.5) * 2.0)) if (not eff_sleeping and light_level > 0.5) else 0.0
            fl_p = float(muscle_power_uW if flight_power_uW is None else flight_power_uW)
            lg_p = float(0.0 if leg_power_uW is None else leg_power_uW)
            vnc_pwr = (0.35 * lg_p, fl_p + 0.35 * lg_p, 0.30 * lg_p)
            self.glia.step_1ms(
                self.engine,
                is_sleeping=is_sleeping,
                arousal_shock=arousal_shock,
                circadian_hour=zt_now,
                energy_reserve=e_res,
                tracheal_po2_kPa=po2_now,
                tracheal_po2_3_kPa=po2_3,
                temp_3_c=temp_3,
                trehalose_3_mM=treh_3,
                vnc_muscle_power_uW=vnc_pwr,
                nemuri_level=nem_lvl,
                hsp70_level=hsp70_lvl,
                chill_coma_state=coma_lvl,
                hemo_k_excess=hk_exc,
                ecdysone_20e=e20_lvl,
                visual_wake_drive=vis_wake,
                return_metrics=False,
                sync_interval_ms=10,
            )
            eff_sleeping = bool(is_sleeping or self.glia.autonomous_sleeping)

        # Stage-3 sleep replay tags remain observable telemetry; do NOT force external
        # conductance onto KCs or DPM (no hippocampal-style 8 Hz ripple clamp in D. melanogaster).
        slp_stage = self.glia.sleep_stage if self.glia is not None else 0
        ripple_w = self.glia.replay_ripple_wave if self.glia is not None else 0.0

        spd_mm_s = (
            float(locomotor_speed_mm_s)
            if locomotor_speed_mm_s is not None
            else float(math.hypot(v_fwd, v_lat) * 12.0)
        )
        self.engine.set_locomotor_speed_mm_s(spd_mm_s)

        if self.hh_solver is not None:
            spikes = self.hh_solver.step_1ms_with_substeps(self.engine, mb_plasticity=None)
        else:
            spikes = self.engine.step_1ms(mb_plasticity=None)

        if self.spatial_neuromod is not None:
            self.spatial_neuromod.step_1ms(
                self.engine,
                glia=self.glia,
                peptides=self.peptides,
                is_sleeping=eff_sleeping,
                sleep_stage=slp_stage,
                return_metrics=False,
            )

        need_oa_sync = self.config.body != "dn_direct" and hasattr(self.engine, "c_oa_vuma1")
        need_sky_sync = bool(_read_vision_sky_grad) and hasattr(self.vision_port, "_sky_grad_deg_t") and hasattr(self.vision_port, "_sky_grad_ang_t")
        is_cuda_core = self.engine.device.type == "cuda"
        if self.mb is not None:
            k_upd = max(1, int(self.mb.edge_update_interval_ms))
            need_atp = (self.glia is not None) and (
                (self.mb._step_counter == 0) or (((self.mb._step_counter + 1) % k_upd) == 0)
            )
            need_pdf = self.peptides is not None
            atp_g_t: torch.Tensor | None = None
            pdf_v_t: torch.Tensor | None = None
            sky_d_t: torch.Tensor | None = None
            if is_cuda_core:
                # Persistent GPU ATP gate prevents non-sync steps from overwriting mb._cg_atp_t with 1.0!
                if need_atp:
                    self._cached_atp_g_t.copy_(self.glia._compute_atp_ltm_gate_tensor().reshape(()).to(dtype=torch.float32))
                elif self.glia is None:
                    self._cached_atp_g_t.fill_(1.0)
                atp_g_t = self._cached_atp_g_t
                if need_pdf:
                    pdf_v_t = self.peptides.r_occ[2].reshape(()).to(dtype=torch.float32)
                if need_sky_sync:
                    sky_d_t = self.vision_port._sky_grad_deg_t.reshape(()).to(device=self.engine.device, dtype=torch.float32)
                atp_g = self._cached_atp_g_f
                pdf_v = self.viscera.pdf_level if self.viscera is not None else 0.60
            else:
                sync_ts: list[torch.Tensor] = []
                sync_tags: list[str] = []
                if need_atp:
                    sync_ts.append(self.glia._compute_atp_ltm_gate_tensor().reshape(()).to(dtype=torch.float32))
                    sync_tags.append("atp")
                if need_pdf:
                    sync_ts.append(self.peptides.r_occ[2].reshape(()).to(dtype=torch.float32))
                    sync_tags.append("pdf")
                if need_oa_sync:
                    sync_ts.append(self.engine.c_oa_vuma1.reshape(()).to(dtype=torch.float32))
                    sync_tags.append("oa")
                if need_sky_sync:
                    sync_ts.append(self.vision_port._sky_grad_deg_t.reshape(()).to(device=self.engine.device, dtype=torch.float32))
                    sync_tags.append("sky_d")
                    sync_ts.append(self.vision_port._sky_grad_ang_t.reshape(()).to(device=self.engine.device, dtype=torch.float32))
                    sync_tags.append("sky_a")
                sync_vals: dict[str, float] = {}
                if sync_ts:
                    packed = torch.stack(sync_ts).detach().cpu().tolist()
                    for tag_k, v_k in zip(sync_tags, packed):
                        sync_vals[tag_k] = float(v_k)
                if "atp" in sync_vals:
                    self._cached_atp_g_f = sync_vals["atp"]
                    self._cached_atp_g_t.fill_(self._cached_atp_g_f)
                elif self.glia is None:
                    self._cached_atp_g_f = 1.0
                    self._cached_atp_g_t.fill_(1.0)
                atp_g = self._cached_atp_g_f
                pdf_v = sync_vals.get("pdf", self.viscera.pdf_level if self.viscera is not None else 0.60)
                if need_oa_sync:
                    self._last_oa_vuma1_f = sync_vals.get("oa", 0.0)
                if "sky_d" in sync_vals:
                    sky_grad_degree = sync_vals["sky_d"]
                    sky_grad_angle_rad = sync_vals["sky_a"]

            zt_mb = self.viscera.circadian_hour if self.viscera is not None else None
            clk_amp = self.viscera.circadian_clock_amplitude if self.viscera is not None else 0.0
            e20_mb = self.viscera.ecdysone_20e if self.viscera is not None else 0.12
            h_mb = float(self.viscera.hunger_drive) if self.viscera is not None else None
            dnpf_mb = float(self.viscera.dnpf_level) if self.viscera is not None else None
            eres_mb = float(self.viscera.energy_reserve) if self.viscera is not None else None
            self.mb.step_1ms(
                self.engine,
                atp_ltm_gate=float(atp_g),
                atp_ltm_gate_t=atp_g_t,
                sleep_stage=slp_stage,
                replay_ripple_wave=ripple_w,
                zt_hour=zt_mb,
                clock_amp=clk_amp,
                pdf_occ=float(pdf_v),
                pdf_occ_t=pdf_v_t,
                ecdysone_20e=float(e20_mb),
                hunger_drive=h_mb,
                dnpf_level=dnpf_mb,
                energy_reserve=eres_mb,
            )
        elif need_oa_sync or need_sky_sync:
            sky_d_t = None
            if is_cuda_core:
                if need_sky_sync:
                    sky_d_t = self.vision_port._sky_grad_deg_t.reshape(()).to(device=self.engine.device, dtype=torch.float32)
            else:
                sync_ts_light: list[torch.Tensor] = []
                sync_tags_light: list[str] = []
                if need_oa_sync:
                    sync_ts_light.append(self.engine.c_oa_vuma1.reshape(()).to(dtype=torch.float32))
                    sync_tags_light.append("oa")
                if need_sky_sync:
                    sync_ts_light.append(self.vision_port._sky_grad_deg_t.reshape(()).to(device=self.engine.device, dtype=torch.float32))
                    sync_tags_light.append("sky_d")
                    sync_ts_light.append(self.vision_port._sky_grad_ang_t.reshape(()).to(device=self.engine.device, dtype=torch.float32))
                    sync_tags_light.append("sky_a")
                packed_light = torch.stack(sync_ts_light).detach().cpu().tolist()
                vals_light = {tag_k: float(v_k) for tag_k, v_k in zip(sync_tags_light, packed_light)}
                if need_oa_sync:
                    self._last_oa_vuma1_f = vals_light["oa"]
                if "sky_d" in vals_light:
                    sky_grad_degree = vals_light["sky_d"]
                    sky_grad_angle_rad = vals_light["sky_a"]
        else:
            sky_d_t = None

        if self.pan_plasticity is not None:
            k_pan_upd = max(1, int(self.pan_plasticity.update_interval_ms))
            need_ka_da = (self.mb is not None) and (
                (k_pan_upd <= 1) or (((self.pan_plasticity._step_count + 1) % k_pan_upd) == 0)
            )
            ka_da = (
                (self.mb.c_da_kc - self.mb.da_base_kc).clamp_min(0.0).max(dim=1).values
                if need_ka_da
                else None
            )
            self.pan_plasticity.step_1ms(
                self.engine,
                dishabituate_signal=dishabituate_signal,
                v_fwd=v_fwd,
                v_lat=v_lat,
                sugar_input=sugar_input,
                visual_contrast=visual_contrast,
                visual_landmark_rad=visual_landmark_rad,
                sky_pol_degree=sky_pol_degree,
                sky_pol_angle_rad=sky_pol_angle_rad,
                sky_grad_degree=sky_grad_degree,
                sky_grad_deg_t=sky_d_t,
                sky_grad_angle_rad=sky_grad_angle_rad,
                wind_fwd=wind_fwd,
                wind_lat=wind_lat,
                tarsal_sweet_6=tarsal_sweet_6,
                tarsal_bitter_6=tarsal_bitter_6,
                ka_local_da=ka_da,
                is_sleeping=eff_sleeping,
                return_metrics=False,
            )

        # Synaptic Homeostasis Hypothesis (SHY; Bushey, Tononi & Cirelli Science 2011) slow-wave downscaling!
        # Strided at 50 ms during Stage-2 DEEP_PES (mathematically identical exponential decay, 50x fewer scatters!).
        if eff_sleeping and slp_stage == 2 and self.glia is not None:
            dp = float(self.glia._last_delta_power) if is_cuda_core else self.glia.delta_wave_power
            if dp > 1e-4:
                self._shy_acc_dt_s += self.config.dt_ms * 1e-3
                self._shy_last_dp = dp
                if self._shy_acc_dt_s >= 0.050:
                    dt_flush = self._shy_acc_dt_s
                    self._shy_acc_dt_s = 0.0
                    if self.mb is not None:
                        self.mb.apply_shy_sleep_downscaling(dp, dt_flush)
                    if self.pan_plasticity is not None:
                        self.pan_plasticity.apply_shy_sleep_downscaling(dp, dt_flush)
        return spikes

    @torch.no_grad()
    def step(
        self,
        sensory: SensoryInput | None = None,
        *,
        step_ms: int | None = None,
        vision: np.ndarray | None = None,
        ocelli: np.ndarray | Sequence[float] | None = None,
        sky_pol_angle_rad: float | np.ndarray | None = None,
        sky_pol_degree: float | None = None,
        audio: np.ndarray | None = None,
        odor: np.ndarray | Mapping[str, float] | None = None,
        wind_vec: Sequence[float] | None = None,
        gravity_vec: Sequence[float] | None = None,
        temperature_c: float | None = None,
        humidity_rel: float | None = None,
        tactile: np.ndarray | Sequence[float] | None = None,
        sugar: float | None = None,
        water: float | None = None,
        bitter: float | None = None,
        salt_mM: float | None = None,
        amino_acid: float | None = None,
        fatty_acid: float | None = None,
        sour_acid: float | None = None,
        carbonation: float | None = None,
        caloric_density: float | None = None,
        tarsal_taste: np.ndarray | Sequence[float] | None = None,
        tarsal_sweet: np.ndarray | Sequence[float] | None = None,
        tarsal_bitter: np.ndarray | Sequence[float] | None = None,
        female_pheromone_7_11_hd: float | None = None,
        male_pheromone_7_t: float | None = None,
        cva_pheromone: float | None = None,
        protein_ingest: float | None = None,
        crowding_drive: float | None = None,
        heat_nociception: float | None = None,
        food_hardness: float | None = None,
        body_dust: np.ndarray | Sequence[float] | float | None = None,
        bristle_touch: Mapping[str, float] | np.ndarray | Sequence[float] | None = None,
        custom_currents_pA: Mapping[int | str, float] | None = None,
    ) -> FlyStepResult:
        """Advance the whole organism by `step_ms` (`1 ms` biological substeps) and return `FlyStepResult`."""
        s = sensory if sensory is not None else SensoryInput()
        kw_updates: dict[str, Any] = {}
        for k, v in (
            ("vision", vision),
            ("ocelli", ocelli),
            ("sky_pol_angle_rad", sky_pol_angle_rad),
            ("sky_pol_degree", sky_pol_degree),
            ("audio", audio),
            ("odor", odor),
            ("wind_vec", wind_vec),
            ("gravity_vec", gravity_vec),
            ("temperature_c", temperature_c),
            ("humidity_rel", humidity_rel),
            ("tactile", tactile),
            ("sugar", sugar),
            ("water", water),
            ("bitter", bitter),
            ("salt_mM", salt_mM),
            ("amino_acid", amino_acid),
            ("fatty_acid", fatty_acid),
            ("sour_acid", sour_acid),
            ("carbonation", carbonation),
            ("caloric_density", caloric_density),
            ("tarsal_taste", tarsal_taste),
            ("tarsal_sweet", tarsal_sweet),
            ("tarsal_bitter", tarsal_bitter),
            ("female_pheromone_7_11_hd", female_pheromone_7_11_hd),
            ("male_pheromone_7_t", male_pheromone_7_t),
            ("cva_pheromone", cva_pheromone),
            ("protein_ingest", protein_ingest),
            ("crowding_drive", crowding_drive),
            ("heat_nociception", heat_nociception),
            ("food_hardness", food_hardness),
            ("body_dust", body_dust),
            ("bristle_touch", bristle_touch),
            ("custom_currents_pA", custom_currents_pA),
        ):
            if v is not None:
                kw_updates[k] = v
        if kw_updates:
            s = replace(s, **kw_updates)

        n_substeps = max(1, int(self.config.step_ms if step_ms is None else step_ms))

        self.audition_port.set_step_input(
            audio=s.audio,
            wind_vec=s.wind_vec,
            gravity_vec=s.gravity_vec,
            step_ms=n_substeps,
            sample_rate_hz=self.config.audio_sample_rate_hz,
        )

        # Precompute step-invariant cue scalars once outside the 1 ms inner loop
        odor_eff = (
            _merge_cva_into_odor(s.odor, float(s.cva_pheromone))
            if (float(s.cva_pheromone) > 0.0 and _extract_cva_from_odor(s.odor, self._da1_glom_idx) <= 0.0)
            else s.odor
        )
        odor_cva_in = _extract_cva_from_odor(odor_eff, self._da1_glom_idx)
        # Pre-upload & corneal-PSF pre-blur unchanged video frames once per outer `fly.step()` call
        # so multi-substep calls (and 1 ms RL steps) never repeat F.conv2d ops, H2D copies, or ocelli D2H downloads!
        dev = self.engine.device
        s_vis_dev: Any = s.vision
        vis_preblur: tuple[torch.Tensor, torch.Tensor | None] | None = None
        pre_ocelli_3: np.ndarray | None = None
        if s.vision is not None:
            if isinstance(s.vision, torch.Tensor):
                s_vis_dev = s.vision.detach().to(device=dev)
            else:
                s_vis_dev = torch.as_tensor(np.asarray(s.vision), device=dev)
            if n_substeps >= 1 and hasattr(self.vision_port, "preblur_image_frame"):
                vis_preblur = self.vision_port.preblur_image_frame(s_vis_dev)
            if s.ocelli is None:
                pre_ocelli_3 = self.ocelli_port.extract_dorsal_irradiance(vision=s_vis_dev)

        vis_contrast: float | None = _compute_visual_contrast(s_vis_dev) if s.vision is not None else None
        pol_deg: float | None = float(s.sky_pol_degree) if float(s.sky_pol_degree) > 0.0 else None
        if s.sky_pol_angle_rad is None:
            pol_ang: float | None = None
        elif isinstance(s.sky_pol_angle_rad, np.ndarray):
            pol_ang = float(np.mean(s.sky_pol_angle_rad)) if s.sky_pol_angle_rad.size > 0 else 0.0
        else:
            pol_ang = float(s.sky_pol_angle_rad)

        if s.tactile is not None:
            tact_arr = np.asarray(s.tactile, dtype=np.float64)
            tact_arr = np.nan_to_num(tact_arr, nan=0.0, posinf=1.0, neginf=0.0)
            tact_max = float(np.max(tact_arr)) if tact_arr.size > 0 else 0.0
        else:
            tact_max = 0.0
        h_noci_f = float(s.heat_nociception) if math.isfinite(float(s.heat_nociception)) else 0.0
        bit_f = float(s.bitter) if math.isfinite(float(s.bitter)) else 0.0
        sug_f = float(s.sugar) if math.isfinite(float(s.sugar)) else 0.0
        wat_f = float(s.water) if math.isfinite(float(s.water)) else 0.0
        aa_f = float(s.amino_acid) if math.isfinite(float(s.amino_acid)) else 0.0
        prot_f = float(s.protein_ingest) if math.isfinite(float(s.protein_ingest)) else 0.0
        salt_f = float(s.salt_mM) if math.isfinite(float(s.salt_mM)) else 0.0
        m_pher_f = float(s.male_pheromone_7_t) if math.isfinite(float(s.male_pheromone_7_t)) else 0.0
        f_pher_f = float(s.female_pheromone_7_11_hd) if math.isfinite(float(s.female_pheromone_7_11_hd)) else 0.0
        crowd_f = float(s.crowding_drive) if math.isfinite(float(s.crowding_drive)) else 0.0
        hum_f = float(s.humidity_rel) if math.isfinite(float(s.humidity_rel)) else 0.55
        amb_temp_f = float(s.temperature_c) if math.isfinite(float(s.temperature_c)) else 23.0
        arousal_shock = float(max(h_noci_f, 0.75 * bit_f, 0.85 * tact_max))
        salience_dishab = float(
            max(sug_f, wat_f, bit_f, aa_f, h_noci_f, 1.0 if salt_f > 200.0 else 0.0)
        )

        dev = self.engine.device
        total_spikes_t = torch.zeros((), dtype=torch.float32, device=dev)
        mbon_app_t = torch.zeros((), dtype=torch.float32, device=dev)
        mbon_avd_t = torch.zeros((), dtype=torch.float32, device=dev)
        dn_sums_t: dict[str, torch.Tensor] = {
            k: torch.zeros((), dtype=torch.float32, device=dev) for k in self._dn_telemetry_names
        }

        motor_out: MotorOutput | None = None
        last_pose: dict[str, Any] = dict(self._last_body_pose)
        user_dust_5: np.ndarray | None = None
        if s.body_dust is not None:
            if hasattr(self.body_port, "set_body_dust"):
                self.body_port.set_body_dust(s.body_dust)
            user_dust_5 = np.clip(np.broadcast_to(np.asarray(s.body_dust, dtype=np.float64), (5,)), 0.0, 1.0).copy()

        da1_base = float(self.world_port.cfg.orn_g_exc_max_ns * self.world_port._a0[self._da1_glom_idx])
        da1_span = max(1e-6, 0.75 * float(self.world_port.cfg.orn_g_exc_max_ns) - da1_base)
        need_body_oa = self.config.body != "dn_direct" and hasattr(self.engine, "c_oa_vuma1")
        is_mujoco = self.config.body.startswith("mujoco")
        vel_scale = 0.08 if is_mujoco else 1.0

        # Pre-upload handled above before `_compute_visual_contrast`
        for sub_i in range(n_substeps):
            self.pharmacology.step_1ms(self.engine)

            sens_gate = self.glia.sensory_sleep_gate if self.glia is not None else 1.0
            # v1.6.0: Do not inject ground-truth body yaw rate into LPTCs by default (diagnostic flag only).
            sac_ec = None
            head_angles = last_pose.get("head_angles_rad", None)
            r_head_w = last_pose.get("head_world_rotmat", None)
            ant_angles = last_pose.get("antennal_angles_rad", last_pose.get("ant_angles_rad", None))
            sky_grad_deg = 0.0
            sky_grad_ang = 0.0
            read_vis_sky = False
            if s.vision is not None or s.sky_pol_degree > 0.0:
                # Only apply 3D world-frame retinal ray rotation when an embodied 3D plant provides
                # a physically damped `head_world_rotmat`; headless `dn_direct`/`vnc_motor` modes
                # export un-damped neck readout angles for external egocentric renderers (e.g. FlyArena3D).
                use_gaze_rot = r_head_w is not None
                self.vision_port.step_1ms(
                    self.engine,
                    vision=s_vis_dev,
                    sky_pol_angle_rad=s.sky_pol_angle_rad,
                    sky_pol_degree=s.sky_pol_degree,
                    saccade_omega_ec_rad_s=sac_ec,
                    head_angles_rad=head_angles if use_gaze_rot else None,
                    body_pose=last_pose if use_gaze_rot else None,
                    R_head_world=r_head_w,
                    sensory_gate=sens_gate,
                    p1_arousal=self.peptides.p1_courtship_state if self.peptides is not None else None,
                    return_metrics=False,
                    _preblurred=vis_preblur,
                )
                read_vis_sky = hasattr(self.vision_port, "_sky_grad_deg_t") and hasattr(self.vision_port, "_sky_grad_ang_t")
            if s.vision is not None or s.ocelli is not None:
                use_pre_oc = pre_ocelli_3 is not None
                self.ocelli_port.step_1ms(
                    self.engine,
                    ocelli=pre_ocelli_3 if use_pre_oc else s.ocelli,
                    vision=None if use_pre_oc else s_vis_dev,
                    body_pose=last_pose,
                    R_head_world=r_head_w,
                )

            # Live closed-loop cuticular dust -> sensory bristles (5 body zones: eyes/head, ant, abdomen, wings, thorax)
            body_dust_live = getattr(self.body_port, "body_dust_5", None)
            if body_dust_live is None:
                body_dust_live = getattr(self.body_port, "_body_dust_5", None)
            if body_dust_live is None:
                body_dust_live = user_dust_5
            if body_dust_live is not None:
                head_dust_v = float(body_dust_live[0])
                ant_dust_v = float(body_dust_live[1])
                abdomen_dust_v = float(body_dust_live[2])
                wing_dust_v = float(body_dust_live[3])
                thorax_dust_v = float(body_dust_live[4])
            else:
                head_dust_v = 0.0
                ant_dust_v = 0.0
                abdomen_dust_v = 0.0
                wing_dust_v = 0.0
                thorax_dust_v = 0.0

            # Active Hopf aristae + 3D 1g graviception + wind adaptation (skip dpm_5ht sync unless mosquito demo enabled)
            sht_lvl = (
                self.mb.dpm_5ht_level
                if (self.mb is not None and self.audition_port.cfg.enable_mosquito_efferent_demo)
                else 0.0
            )
            fl_drv = min(1.0, float(last_pose.get("flight_power_uW", 0.0)) / 18.0)
            self.audition_port.step_1ms(
                self.engine,
                body_pose=last_pose,
                antennal_contact=(ant_dust_v, ant_dust_v) if ant_dust_v > 0.0 else None,
                ant_angles_rad=ant_angles,
                serotonin_level=sht_lvl,
                wing_flight_drive=fl_drv,
                sensory_gate=sens_gate,
            )
            song_ipi_drv = float(np.max(self.audition_port.last_ipi_gate_lr))

            eff_sugar = float(s.sugar) * (self.viscera.reward_motivation_gain if self.viscera is not None else 1.0)
            eff_water = float(s.water) * (self.viscera.water_motivation_gain if self.viscera is not None else 1.0)
            prot_h = float(getattr(self.viscera, "protein_hunger", 0.35)) if self.viscera is not None else 0.35
            salt_h = float(getattr(self.viscera, "salt_hunger", 0.35)) if self.viscera is not None else 0.35
            osm_v = float(getattr(self.viscera, "osmolality_mOsm", 310.0)) if self.viscera is not None else 310.0
            swallow_g = float(getattr(self.viscera, "swallowing_gate", 0.0)) if self.viscera is not None else 0.0
            circ_orn = float(getattr(self.viscera, "circadian_orn_gain", 1.0)) if self.viscera is not None else 1.0
            jh_or47b_g = float(getattr(self.viscera, "jh_or47b_gain", 1.0)) if self.viscera is not None else 1.0

            # Closed-loop 3D labellar & tarsal physical contact gating (open_loop default preserves 100% v1.2 behavior!)
            lab_mode = getattr(self.body_port, "labellum_contact_mode", "open_loop")
            if lab_mode == "closed_loop":
                raw_pg = float(
                    last_pose.get("per_contact_gate_phys", getattr(self.body_port, "per_contact_gate_phys", 0.0))
                )
                per_gate = max(0.0, min(1.0, raw_pg)) if math.isfinite(raw_pg) else 0.0
                eff_food_hard = float(
                    last_pose.get("food_hardness_eff", getattr(self.body_port, "food_hardness_eff", s.food_hardness))
                )
            else:
                per_gate = 1.0
                eff_food_hard = float(s.food_hardness)
            leg_gates = getattr(self.body_port, "leg_contact_gates_6", None)

            # Local optical head heating couples into peripheral thermoreceptors (not ambient thorax/abdomen convection!)
            eff_temp_c = amb_temp_f + float(self.opto.optical_heating_delta_c)

            self.world_port.step_1ms(
                self.engine,
                odor=odor_eff,
                temperature_c=eff_temp_c,
                humidity_rel=s.humidity_rel,
                tactile=s.tactile,
                sugar=max(0.0, min(1.0, eff_sugar)),
                water=max(0.0, min(1.0, eff_water)),
                bitter=s.bitter,
                salt_mM=s.salt_mM,
                amino_acid=s.amino_acid,
                fatty_acid=s.fatty_acid,
                sour_acid=s.sour_acid,
                carbonation=s.carbonation,
                tarsal_taste=s.tarsal_taste,
                tarsal_sweet=s.tarsal_sweet,
                tarsal_bitter=s.tarsal_bitter,
                female_pheromone_7_11_hd=s.female_pheromone_7_11_hd,
                male_pheromone_7_t=s.male_pheromone_7_t,
                heat_nociception=s.heat_nociception,
                per_contact_gate=per_gate,
                food_hardness=eff_food_hard,
                head_dust=head_dust_v,
                abdomen_dust=abdomen_dust_v,
                thorax_dust=thorax_dust_v,
                wing_dust=wing_dust_v,
                bristle_touch=s.bristle_touch,
                protein_hunger=prot_h,
                salt_hunger=salt_h,
                osmolality_mOsm=osm_v,
                swallowing_gate=swallow_g,
                circadian_orn_gain=circ_orn,
                jh_or47b_gain=jh_or47b_g,
                sensory_gate=sens_gate,
                wind_vec=s.wind_vec,
                ant_angles_rad=ant_angles,
                leg_contact_gates=leg_gates,
                custom_currents_pA=s.custom_currents_pA,
                return_metrics=False,
            )
            self.opto.step_1ms(self.engine, sample_probes=False)
            # v1.6.0: Bristle touch propagates strictly through primary mechanosensory afferents
            # inside `world_port` -> VNC connectome (removed direct `body_port.set_bristle_touch` bypass).

            # Unified cVA drive from explicit `cva_pheromone`, `cVA`/`DA1` odor stimulus, OR `Or67d/DA1` ORN conductance
            da1_g = float(np.max(self.world_port.last_orn_g_lr[:, self._da1_glom_idx]))
            da1_norm = max(0.0, (da1_g - da1_base - 0.15) / da1_span)
            cva_in_f = float(s.cva_pheromone) if math.isfinite(float(s.cva_pheromone)) else 0.0
            cva_drv = max(cva_in_f, odor_cva_in if math.isfinite(odor_cva_in) else 0.0, min(1.5, da1_norm))

            w_fwd, w_lat = _wind_to_head_frame(s.wind_vec, last_pose)
            has_vis_lum = s.vision is not None or s.ocelli is not None
            light_lvl = float(np.mean(self.ocelli_port.last_lum_lcr)) if has_vis_lum else 0.35
            vis_wake_in = float(max(0.0, min(1.0, (light_lvl - 0.35) / 0.65))) if has_vis_lum else 0.0
            speed_mm_s = math.hypot(self._last_v_fwd, self._last_v_lat) * (12.5 if is_mujoco else 12.0)
            spikes = self._step_core_1ms(
                is_sleeping=False,
                arousal_shock=arousal_shock,
                dishabituate_signal=salience_dishab,
                sugar_input=max(0.0, min(1.0, sug_f * per_gate)),
                water_input=max(0.0, min(1.0, wat_f * per_gate)),
                caloric_density=s.caloric_density,
                amino_acid_input=max(0.0, min(1.0, aa_f * per_gate)),
                protein_ingest=max(0.0, min(1.0, prot_f * per_gate)),
                salt_mM_input=max(0.0, salt_f * per_gate),
                bitter_input=max(0.0, min(1.0, bit_f * per_gate)),
                food_hardness=eff_food_hard,
                male_pheromone=max(0.0, m_pher_f),
                female_pheromone=max(0.0, f_pher_f),
                cva_pheromone=cva_drv,
                crowding_drive=max(0.0, crowd_f),
                song_ipi_drive=song_ipi_drv,
                muscle_power_uW=float(last_pose.get("muscle_power_uW", 0.0)),
                flight_power_uW=float(last_pose["flight_power_uW"]) if "flight_power_uW" in last_pose else None,
                leg_power_uW=float(last_pose["leg_power_uW"]) if "leg_power_uW" in last_pose else None,
                ambient_temp_c=amb_temp_f,
                humidity_rel=max(0.0, min(1.0, hum_f)),
                light_level=light_lvl,
                visual_wake_drive=vis_wake_in,
                v_fwd=self._last_v_fwd,
                v_lat=self._last_v_lat,
                locomotor_speed_mm_s=speed_mm_s,
                visual_contrast=vis_contrast,
                sky_pol_degree=pol_deg,
                sky_pol_angle_rad=pol_ang,
                sky_grad_degree=sky_grad_deg,
                sky_grad_angle_rad=sky_grad_ang,
                wind_fwd=w_fwd,
                wind_lat=w_lat,
                tarsal_sweet_6=self.world_port.last_tarsal_sweet_6,
                tarsal_bitter_6=self.world_port.last_tarsal_bitter_6,
                step_pharmacology=False,
                _read_vision_sky_grad=read_vis_sky,
            )
            self.opto.sample_probes_1ms(self.engine)

            # Zero-sync GPU 0-D tensor accumulation (read back ONCE after loop!)
            total_spikes_t.add_(spikes.sum())
            if self._idx_mbon_app.numel() > 0:
                mbon_app_t.add_(spikes.index_select(0, self._idx_mbon_app).mean())
            if self._idx_mbon_avd.numel() > 0:
                mbon_avd_t.add_(spikes.index_select(0, self._idx_mbon_avd).mean())
            for name in self._dn_telemetry_names:
                idx_t = self._dn_telemetry_groups[name]
                if idx_t.numel() > 0:
                    dn_sums_t[name].add_(spikes.index_select(0, idx_t).mean())

            oa_val = min(1.0, self._last_oa_vuma1_f + self.pharmacology.pharm_oa_bath) if need_body_oa else 0.0
            is_last_sub = sub_i == (n_substeps - 1)
            if is_last_sub:
                motor_out = self.body_port.step_1ms(
                    spikes,
                    engine=self.engine,
                    octopamine=oa_val,
                    inject_proprioception=True,
                )
            else:
                try:
                    motor_out = self.body_port.step_1ms(
                        spikes,
                        engine=self.engine,
                        octopamine=oa_val,
                        inject_proprioception=True,
                        build_output=False,
                    )
                except TypeError:
                    motor_out = self.body_port.step_1ms(
                        spikes,
                        engine=self.engine,
                        octopamine=oa_val,
                        inject_proprioception=True,
                    )
            if motor_out.body_pose:
                last_pose = motor_out.body_pose
                self._last_body_pose = last_pose
            if dev.type == "cuda" and need_body_oa and hasattr(self.body_port, "last_engine_oa_vuma1"):
                self._last_oa_vuma1_f = float(self.body_port.last_engine_oa_vuma1)
            self._last_v_fwd = float(np.clip(motor_out.forward * vel_scale, -1.5, 1.5))
            self._last_v_lat = float(np.clip(-motor_out.lateral * vel_scale, -1.5, 1.5))

        assert motor_out is not None
        need_oa_tel_sync = (
            dev.type == "cuda"
            and need_body_oa
            and not hasattr(self.body_port, "last_engine_oa_vuma1")
            and hasattr(self.engine, "c_oa_vuma1")
        )
        tel_tensors = [total_spikes_t, mbon_app_t, mbon_avd_t] + [dn_sums_t[k] for k in self._dn_telemetry_names]
        if need_oa_tel_sync:
            tel_tensors.append(self.engine.c_oa_vuma1.reshape(()).to(dtype=torch.float32))
        gpu_tel_map: dict[str, Any] | None = None
        if dev.type == "cuda":
            extra_names, extra_ts = self._collect_gpu_telemetry_tensors(dev)
            base_n = len(tel_tensors)
            tel_tensors.extend(extra_ts)
            tel_vals = torch.stack(tel_tensors).detach().cpu().tolist()
            gpu_tel_map = {nm: float(tel_vals[base_n + idx_k]) for idx_k, nm in enumerate(extra_names)}
            if need_oa_tel_sync:
                self._last_oa_vuma1_f = float(tel_vals[base_n - 1])
        else:
            tel_vals = torch.stack(tel_tensors).detach().cpu().tolist()
            if need_oa_tel_sync:
                self._last_oa_vuma1_f = float(tel_vals[-1])
        total_spikes = int(round(tel_vals[0]))
        mbon_app_spikes = float(tel_vals[1])
        mbon_avd_spikes = float(tel_vals[2])
        dn_spike_sums = {k: float(tel_vals[3 + i]) for i, k in enumerate(self._dn_telemetry_names)}

        telemetry = self._build_telemetry(
            n_substeps=n_substeps,
            total_spikes=total_spikes,
            mbon_app_spikes=mbon_app_spikes,
            mbon_avd_spikes=mbon_avd_spikes,
            dn_spike_sums=dn_spike_sums,
            gpu_tel=gpu_tel_map,
        )
        return FlyStepResult(motor=motor_out, telemetry=telemetry)

    @torch.no_grad()
    def rest(
        self,
        seconds: float = 5.0,
        *,
        dpm_consolidation_drive_nS: float = 0.0,
        is_sleeping: bool = False,
    ) -> NeuralTelemetry:
        """Simulate quiet dark rest (or deep `dFB` sleep when `is_sleeping=True`).

        Gated metabolically by `self.glia.atp_ltm_gate` (Plaçais & Preat *Science* 2013) so
        endogenous `DPM (5-HT/amnesiac)` activity locks recent synaptic changes into `Orb2` LTM.
        `dpm_consolidation_drive_nS` defaults to `0.0` (no forced external DPM clamp; pass > 0
        only for explicit diagnostic optogenetic/current stimulation).
        """
        n_ms = max(1, int(round(float(seconds) * 1000.0 / max(self.config.dt_ms, 1e-6))))
        dev = self.engine.device
        total_spikes_t = torch.zeros((), dtype=torch.float32, device=dev)
        mbon_app_t = torch.zeros((), dtype=torch.float32, device=dev)
        mbon_avd_t = torch.zeros((), dtype=torch.float32, device=dev)
        dn_sums_t: dict[str, torch.Tensor] = {
            k: torch.zeros((), dtype=torch.float32, device=dev) for k in self._dn_telemetry_names
        }
        atp_gate = (
            self.glia.atp_ltm_gate
            if (self.glia is not None and dpm_consolidation_drive_nS > 0.0)
            else 1.0
        )

        for step_i in range(n_ms):
            if dpm_consolidation_drive_nS > 0.0 and (step_i > 0) and ((step_i % 50) == 0) and (self.glia is not None):
                atp_gate = self.glia.atp_ltm_gate
            if len(self._idx_dpm) > 0 and dpm_consolidation_drive_nS > 0.0:
                self.engine.add_external_conductance(
                    self._idx_dpm, g_exc_nS=float(dpm_consolidation_drive_nS * max(0.55, atp_gate))
                )
            self.opto.step_1ms(self.engine, sample_probes=False)
            spikes = self._step_core_1ms(
                is_sleeping=is_sleeping,
                dishabituate_signal=0.0,
                sugar_input=0.0,
                water_input=0.0,
                ambient_temp_c=23.0,
                light_level=0.0,
            )
            self.opto.sample_probes_1ms(self.engine)
            total_spikes_t.add_(spikes.sum())

            if self._idx_mbon_app.numel() > 0:
                mbon_app_t.add_(spikes.index_select(0, self._idx_mbon_app).mean())
            if self._idx_mbon_avd.numel() > 0:
                mbon_avd_t.add_(spikes.index_select(0, self._idx_mbon_avd).mean())
            for name in self._dn_telemetry_names:
                idx_t = self._dn_telemetry_groups[name]
                if idx_t.numel() > 0:
                    dn_sums_t[name].add_(spikes.index_select(0, idx_t).mean())

            need_oa_rest = self.config.body != "dn_direct" and hasattr(self.engine, "c_oa_vuma1")
            oa_rest = min(1.0, self._last_oa_vuma1_f + self.pharmacology.pharm_oa_bath) if need_oa_rest else 0.0
            if step_i == (n_ms - 1):
                m_rest = self.body_port.step_1ms(
                    spikes, engine=self.engine, octopamine=oa_rest, inject_proprioception=True
                )
            else:
                try:
                    m_rest = self.body_port.step_1ms(
                        spikes, engine=self.engine, octopamine=oa_rest, inject_proprioception=True, build_output=False
                    )
                except TypeError:
                    m_rest = self.body_port.step_1ms(
                        spikes, engine=self.engine, octopamine=oa_rest, inject_proprioception=True
                    )
            if m_rest.body_pose:
                self._last_body_pose = m_rest.body_pose
            is_mj_rest = self.config.body.startswith("mujoco")
            vs_rest = 0.08 if is_mj_rest else 1.0
            self._last_v_fwd = float(np.clip(m_rest.forward * vs_rest, -1.5, 1.5))
            self._last_v_lat = float(np.clip(-m_rest.lateral * vs_rest, -1.5, 1.5))

        if self._shy_acc_dt_s > 0.0 and self._shy_last_dp > 1e-4:
            dt_flush = self._shy_acc_dt_s
            dp_flush = self._shy_last_dp
            self._shy_acc_dt_s = 0.0
            if self.mb is not None:
                self.mb.apply_shy_sleep_downscaling(dp_flush, dt_flush)
            if self.pan_plasticity is not None:
                self.pan_plasticity.apply_shy_sleep_downscaling(dp_flush, dt_flush)

        need_oa_rest_sync = (
            dev.type == "cuda"
            and self.config.body != "dn_direct"
            and hasattr(self.engine, "c_oa_vuma1")
        )
        tel_tensors = [total_spikes_t, mbon_app_t, mbon_avd_t] + [dn_sums_t[k] for k in self._dn_telemetry_names]
        if need_oa_rest_sync:
            tel_tensors.append(self.engine.c_oa_vuma1.reshape(()).to(dtype=torch.float32))
        gpu_tel_map: dict[str, Any] | None = None
        if dev.type == "cuda":
            extra_names, extra_ts = self._collect_gpu_telemetry_tensors(dev)
            base_n = len(tel_tensors)
            tel_tensors.extend(extra_ts)
            tel_vals = torch.stack(tel_tensors).detach().cpu().tolist()
            gpu_tel_map = {nm: float(tel_vals[base_n + idx_k]) for idx_k, nm in enumerate(extra_names)}
            if need_oa_rest_sync:
                self._last_oa_vuma1_f = float(tel_vals[base_n - 1])
        else:
            tel_vals = torch.stack(tel_tensors).detach().cpu().tolist()
            if need_oa_rest_sync:
                self._last_oa_vuma1_f = float(tel_vals[-1])
        total_spikes = int(round(tel_vals[0]))
        mbon_app_spikes = float(tel_vals[1])
        mbon_avd_spikes = float(tel_vals[2])
        dn_spike_sums = {k: float(tel_vals[3 + i]) for i, k in enumerate(self._dn_telemetry_names)}

        return self._build_telemetry(
            n_substeps=n_ms,
            total_spikes=total_spikes,
            mbon_app_spikes=mbon_app_spikes,
            mbon_avd_spikes=mbon_avd_spikes,
            dn_spike_sums=dn_spike_sums,
            gpu_tel=gpu_tel_map,
        )

    def sleep(self, seconds: float = 5.0) -> NeuralTelemetry:
        """Enter biological `dFB/R5` sleep: clears `[K+]_o` 2.5x faster, restores `ATP`, decays sleep drive, and consolidates `Orb2` LTM."""
        return self.rest(seconds=seconds, dpm_consolidation_drive_nS=0.0, is_sleeping=True)

    def _collect_gpu_telemetry_tensors(self, dev: torch.device) -> tuple[list[str], list[torch.Tensor]]:
        """Gather all telemetry scalars as 0-D GPU tensors for ONE single batched D2H transfer."""
        names: list[str] = []
        ts: list[torch.Tensor] = []
        z0 = torch.zeros((), dtype=torch.float32, device=dev)

        def _add(nm: str, t: torch.Tensor) -> None:
            names.append(nm)
            ts.append(t.reshape(()).to(device=dev, dtype=torch.float32))

        eng = self.engine
        if getattr(eng, "_epg_idx_t", None) is not None and eng._epg_idx_t.numel() > 0:
            act = eng._epg_trace
            _add("cx_tot", act.sum())
            _add("cx_x", (act * eng._epg_cos_t).sum())
            _add("cx_y", (act * eng._epg_sin_t).sum())
            v_epg = (eng.v_dend_mV.index_select(0, eng._epg_idx_t) - eng.e_l.squeeze(1).index_select(0, eng._epg_idx_t)).clamp_min(0.0)
            _add("cx_vtot", v_epg.sum())
            _add("cx_vx", (v_epg * eng._epg_cos_t).sum())
            _add("cx_vy", (v_epg * eng._epg_sin_t).sum())

        if self.mb is not None:
            mb = self.mb
            _add("kc_frac", (mb.kc_act_trace > 0.1).float().mean() if mb.n_kc > 0 else z0)
            if mb.n_dan > 0:
                if not hasattr(self, "_mb_pam_mask_t") or self._mb_pam_mask_dev != id(mb):
                    pw = torch.mv(mb.w_dan_mbon, mb.dan_pam_mask) > 0.05
                    pl = torch.mv(mb.w_dan_mbon, mb.dan_ppl1_mask) > 0.05
                    self._mb_pam_mask_t = pw
                    self._mb_ppl_mask_t = pl
                    self._mb_pam_has = bool(pw.any().item())
                    self._mb_ppl_has = bool(pl.any().item())
                    self._mb_pam_mask_dev = id(mb)
                _add("pam_da", mb.c_da_mbon[self._mb_pam_mask_t].mean() if self._mb_pam_has else mb.c_da_mbon.mean())
                _add("ppl1_da", mb.c_da_mbon[self._mb_ppl_mask_t].mean() if self._mb_ppl_has else z0)
            else:
                _add("pam_da", z0)
                _add("ppl1_da", z0)
            _add("dpm_5ht", mb.dpm_5ht.mean())
            _add("orb2_mean", mb.edge_orb2.mean() if mb.n_edges > 0 else z0)
            _add("lh_app", mb.lhon_app_rate_hz)
            _add("lh_avd", mb.lhon_avd_rate_hz)
            _add("mb_app", mb.mbon_app_rate_hz)
            _add("mb_avd", mb.mbon_avd_rate_hz)
        else:
            _add("kc_frac", eng.last_spikes.index_select(0, self._idx_kc).mean() if self._idx_kc.numel() > 0 else z0)

        if self.glia is not None:
            g = self.glia
            _add("mean_atp", g.atp.mean())
            _add("max_k", g.k_ext_mM.max())
            _add("sp_press", g._sleep_pressure[0])
            _add("er5_pwr", g._er5_aux_t[2])
            _add("er5_hz", g._er5_aux_t[3])
            if hasattr(g, "dfb_rate_hz") and isinstance(g.dfb_rate_hz, torch.Tensor) and g.dfb_rate_hz.numel() > 0:
                _add("dfb_hz", g.dfb_rate_hz.mean())
            elif hasattr(g, "_dfb_rate_hz") and isinstance(g._dfb_rate_hz, torch.Tensor) and g._dfb_rate_hz.numel() > 0:
                _add("dfb_hz", g._dfb_rate_hz.mean())

        if self.dendrites is not None:
            vb = self.dendrites.v_branch_mV
            _add("b_spread", (vb.max(dim=1).values - vb.min(dim=1).values).mean())

        if self.pan_plasticity is not None:
            pp = self.pan_plasticity
            _add("cw0", pp.cx_cue_weights[0])
            _add("cw1", pp.cx_cue_weights[1])
            _add("cw2", pp.cx_cue_weights[2])
            _add("wx", pp.pfna_wind_vec_allo[0])
            _add("wy", pp.pfna_wind_vec_allo[1])
            _add("pi0", pp.pi_food_state[0])
            _add("pi1", pp.pi_food_state[1])

        if self.peptides is not None and self.config.sex != "female":
            pep = self.peptides
            if hasattr(pep, "p1_courtship_state") and isinstance(pep.p1_courtship_state, torch.Tensor):
                _add("pep_c", pep.p1_courtship_state[0])
                _add("pep_a", pep.p1_aggression_state[0])
                _add("pep_p", pep.song_cpg_state[0])
                _add("pep_s", pep.song_cpg_state[1])
                _add("pep_l", pep._agg_lunge_t[0])

        return names, ts

    def _build_telemetry(
        self,
        *,
        n_substeps: int,
        total_spikes: int,
        mbon_app_spikes: float,
        mbon_avd_spikes: float,
        dn_spike_sums: Mapping[str, float],
        gpu_tel: Mapping[str, float] | None = None,
    ) -> NeuralTelemetry:
        window_s = max(1e-6, (n_substeps * self.config.dt_ms) * 1e-3)
        hunger = self.viscera.hunger_drive if self.viscera is not None else 0.45
        if gpu_tel is not None:
            if "cx_tot" in gpu_tel:
                tot_c = gpu_tel["cx_tot"]
                if tot_c > 1e-6:
                    cx_heading = math.atan2(gpu_tel["cx_y"], gpu_tel["cx_x"])
                    cx_strength = min(1.0, math.hypot(gpu_tel["cx_x"], gpu_tel["cx_y"]) / (tot_c + 1e-9))
                elif gpu_tel["cx_vtot"] > 1e-6:
                    cx_heading = math.atan2(gpu_tel["cx_vy"], gpu_tel["cx_vx"])
                    cx_strength = min(1.0, math.hypot(gpu_tel["cx_vx"], gpu_tel["cx_vy"]) / (gpu_tel["cx_vtot"] + 1e-9))
                else:
                    cx_heading, cx_strength = 0.0, 0.0
            else:
                cx_heading, cx_strength = 0.0, 0.0
            kc_frac = gpu_tel["kc_frac"]
            if self.mb is not None:
                pam_da = gpu_tel["pam_da"]
                ppl1_da = gpu_tel["ppl1_da"]
                bath_5ht = max(0.0, float(getattr(self.engine, "pharm_5ht_bath", 0.0)))
                dpm_5ht = gpu_tel["dpm_5ht"] + bath_5ht
                orb2_mean = gpu_tel["orb2_mean"]
                p_mb = self.mb.params
                g_h = 0.70 + 0.65 * max(0.0, min(1.5, float(hunger)))
                r_0 = float(p_mb["lh_valence_r0_hz"])
                n_lh_min = min(int(self.mb.lhon_app_global_i.numel()), int(self.mb.lhon_avd_global_i.numel()))
                n_mb_min = min(int(self.mb.mbon_app_loc.numel()), int(self.mb.mbon_avd_loc.numel()))
                lh_gain = max(1.0, float(n_lh_min) / 10.0) if n_lh_min > 0 else 1.0
                mb_gain = max(1.0, float(n_mb_min) / 6.0) if n_mb_min > 0 else 1.0
                dr_la = max(0.0, gpu_tel["lh_app"]) * lh_gain
                dr_lv = max(0.0, gpu_tel["lh_avd"]) * lh_gain
                dr_ma = max(0.0, gpu_tel["mb_app"]) * mb_gain
                dr_mv = max(0.0, gpu_tel["mb_avd"]) * mb_gain
                lh_val = (g_h * dr_la - dr_lv) / (g_h * dr_la + dr_lv + r_0)
                mb_val = (dr_ma - dr_mv) / (dr_ma + dr_mv + r_0)
                net_val = max(-1.0, min(1.0, float(p_mb["lh_valence_w_lh"]) * lh_val + float(p_mb["lh_valence_w_mb"]) * mb_val))
            else:
                pam_da = ppl1_da = dpm_5ht = orb2_mean = lh_val = mb_val = net_val = 0.0
            mean_atp = gpu_tel.get("mean_atp", 1.0)
            max_k = gpu_tel.get("max_k", 4.5)
            sp_press = gpu_tel.get("sp_press", 0.0)
            dfb_hz = gpu_tel["dfb_hz"] if "dfb_hz" in gpu_tel else (self.glia.dfb_firing_rate_hz if self.glia is not None else 0.0)
            er5_pwr = gpu_tel.get("er5_pwr", 0.0)
            er5_hz = gpu_tel.get("er5_hz", 0.0)
            b_spread = gpu_tel.get("b_spread", 0.0)
            if self.pan_plasticity is not None:
                cx_cue_w = (gpu_tel["cw0"], gpu_tel["cw1"], gpu_tel["cw2"])
                wx, wy = gpu_tel["wx"], gpu_tel["wy"]
                pfna_wind_hd = 0.0 if math.hypot(wx, wy) <= 1e-6 else float(math.atan2(wy, wx))
                pi_fmem = gpu_tel["pi0"]
                pi_home_act = gpu_tel["pi1"] > 0.5
            else:
                cx_cue_w = (1.0, 0.0, 0.0)
                pfna_wind_hd = 0.0
                pi_fmem = 0.0
                pi_home_act = False
            if self.peptides is None:
                soc_mode = "idle"
            elif "pep_c" in gpu_tel:
                if getattr(self.peptides, "_last_mating_refractory", 0.0) > 0.50:
                    soc_mode = "refractory"
                else:
                    c_v, a_v, u_p, u_s, lunge_v = gpu_tel["pep_c"], gpu_tel["pep_a"], gpu_tel["pep_p"], gpu_tel["pep_s"], gpu_tel["pep_l"]
                    if lunge_v > 0.10:
                        soc_mode = "lunge"
                    elif a_v > 0.15 and a_v >= c_v:
                        soc_mode = "threat"
                    elif u_p > 0.15 and u_p >= u_s:
                        soc_mode = "courtship_pulse"
                    elif u_s > 0.15 and u_s > u_p:
                        soc_mode = "courtship_sine"
                    else:
                        soc_mode = "idle"
            else:
                soc_mode = self.peptides.social_mode
        else:
            cx_heading, cx_strength = self.engine.compute_cx_compass()
            if self.mb is not None:
                kc_frac = self.mb.kc_active_fraction
                pam_da = self.mb.pam_reward_da
                ppl1_da = self.mb.ppl1_aversive_da
                dpm_5ht = self.mb.dpm_5ht_level
                orb2_mean = self.mb.orb2_ltm_mean
                lh_val, mb_val, net_val = self.mb.compute_olfactory_valence(hunger_drive=hunger)
            else:
                kc_frac = (
                    float(self.engine.last_spikes.index_select(0, self._idx_kc).mean().item())
                    if self._idx_kc.numel() > 0
                    else 0.0
                )
                pam_da = 0.0
                ppl1_da = 0.0
                dpm_5ht = 0.0
                orb2_mean = 0.0
                lh_val = 0.0
                mb_val = 0.0
                net_val = 0.0

            mean_atp = self.glia.mean_atp if self.glia is not None else 1.0
            max_k = self.glia.max_k_ext_mM if self.glia is not None else 4.5
            sp_press = self.glia.sleep_pressure if self.glia is not None else 0.0
            dfb_hz = self.glia.dfb_firing_rate_hz if self.glia is not None else 0.0
            b_spread = (
                float((self.dendrites.v_branch_mV.max(dim=1).values - self.dendrites.v_branch_mV.min(dim=1).values).mean().item())
                if self.dendrites is not None
                else 0.0
            )
            if self.pan_plasticity is not None:
                cx_cue_w = self.pan_plasticity.cx_cue_weights_vis_pol_wind
                pfna_wind_hd = self.pan_plasticity.pfna_wind_heading_rad
                pi_fmem = float(self.pan_plasticity.pi_food_memory)
                pi_home_act = bool(self.pan_plasticity.pi_homing_active)
            else:
                cx_cue_w = (1.0, 0.0, 0.0)
                pfna_wind_hd = 0.0
                pi_fmem = 0.0
                pi_home_act = False
            soc_mode = self.peptides.social_mode if self.peptides is not None else "idle"
            er5_hz = float(self.glia.er5_slow_wave_hz) if self.glia is not None else 0.0
            er5_pwr = float(self.glia.er5_slow_wave_power) if self.glia is not None else 0.0

        zt_h = self.viscera.circadian_hour if self.viscera is not None else 2.0
        hr_hz = self.viscera.heart_rate_hz if self.viscera is not None else 2.5
        opto_heat = float(self.opto.optical_heating_delta_c)
        cib_hz = float(self.viscera.cibarial_pump_hz) if self.viscera is not None else 0.0
        nem_lvl = float(self.viscera.nemuri_level) if self.viscera is not None else 0.0
        jh_val = float(self.viscera.jh_hormone) if self.viscera is not None else 0.5
        e20_val = float(self.viscera.ecdysone_20e) if self.viscera is not None else 0.12
        hsp70_val = float(self.viscera.hsp70_level) if self.viscera is not None else 0.0
        coma_val = float(self.viscera.chill_coma_paralysis) if self.viscera is not None else 0.0
        fem_rec = float(self.peptides.female_receptivity_state) if self.peptides is not None else 0.0
        ovi_drv = float(self.peptides.oviposition_drive) if self.peptides is not None else 0.0

        return NeuralTelemetry(
            sim_time_ms=float(self.engine.sim_time_ms),
            total_spikes=int(total_spikes),
            kc_active_fraction=float(kc_frac),
            mbon_approach_rate_hz=float(mbon_app_spikes / window_s),
            mbon_avoid_rate_hz=float(mbon_avd_spikes / window_s),
            pam_reward_da=float(pam_da),
            ppl1_aversive_da=float(ppl1_da),
            dpm_5ht_level=float(dpm_5ht),
            orb2_ltm_mean=float(orb2_mean),
            cx_heading_rad=float(cx_heading),
            cx_bump_strength=float(cx_strength),
            mean_atp=float(mean_atp),
            max_k_ext_mM=float(max_k),
            sleep_pressure=float(sp_press),
            dfb_sleep_rate_hz=float(dfb_hz),
            hunger_drive=float(hunger),
            circadian_hour=float(zt_h),
            heart_rate_hz=float(hr_hz),
            branch_voltage_spread_mV=float(b_spread),
            dn_rates_hz={k: float(v / window_s) for k, v in dn_spike_sums.items()},
            recorded_traces=self.opto.get_recorded_traces(clear_buffer=False),
            lh_innate_valence=float(lh_val),
            mb_learned_valence=float(mb_val),
            net_olfactory_valence=float(net_val),
            cx_cue_weights_vis_pol_wind=(float(cx_cue_w[0]), float(cx_cue_w[1]), float(cx_cue_w[2])),
            pfna_wind_heading_rad=float(pfna_wind_hd),
            social_mode=str(soc_mode),
            optical_heating_delta_c=opto_heat,
            sex=str(self.config.sex),
            individual_seed=self.engine.individual_seed,
            er5_slow_wave_hz=er5_hz,
            er5_slow_wave_power=er5_pwr,
            cibarial_pump_hz=cib_hz,
            nemuri_level=nem_lvl,
            jh_hormone=jh_val,
            ecdysone_20e=e20_val,
            hsp70_level=hsp70_val,
            chill_coma_paralysis=coma_val,
            female_receptivity_state=fem_rec,
            oviposition_drive=ovi_drv,
            pi_food_memory=pi_fmem,
            pi_homing_active=pi_home_act,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        reset_plasticity_weights: bool = True,
        washout_drugs: bool = True,
        reseed_rng: bool | None = None,
    ) -> None:
        """Reset neural membrane dynamics, glia/ATP, opto/pharmacology, sensory adaptation states, and body pose."""
        do_reseed = reset_plasticity_weights if reseed_rng is None else bool(reseed_rng)
        if seed is not None:
            s_i = int(seed)
            self.config.seed = s_i
            if self.pan_plasticity is not None:
                self.pan_plasticity._cx_seed = s_i + 404
            if hasattr(self.vision_port, "seed"):
                self.vision_port.seed = s_i
            if hasattr(self.audition_port, "_seed"):
                self.audition_port._seed = s_i
            if hasattr(self.world_port, "_seed"):
                self.world_port._seed = s_i
            do_reseed = True
        self.engine.reset_state(seed=seed, reseed_rng=do_reseed, reset_homeostasis=reset_plasticity_weights)
        self.pharmacology.reset(washout_drugs=washout_drugs, engine=self.engine)
        if self.mb is not None:
            self.mb.reset_state(reset_weights=reset_plasticity_weights, reset_traces=True)
        if self.pan_plasticity is not None:
            self.pan_plasticity.reset_state(reset_weights=reset_plasticity_weights, reseed_rng=do_reseed)
        if self.glia is not None:
            self.glia.reset_state()
        if self.dendrites is not None:
            self.dendrites.reset_state()
        if self.viscera is not None:
            self.viscera.reset_state()
        if self.peptides is not None:
            self.peptides.reset_state()
        if self.spatial_neuromod is not None:
            self.spatial_neuromod.reset_state()
        if self.hh_solver is not None:
            self.hh_solver.reset_state()
        self.vision_port.reset()
        self.ocelli_port.reset()
        self.audition_port.reset()
        self.world_port.reset()
        self.opto.reset(clear_channels=True, clear_recorders=False)
        try:
            self.body_port.reset(reset_plasticity=reset_plasticity_weights)
        except TypeError:
            self.body_port.reset()
        self._last_v_fwd = 0.0
        self._last_v_lat = 0.0
        self._last_oa_vuma1_f = 0.0
        self._cached_atp_g_t.fill_(1.0)
        self._cached_atp_g_f = 1.0
        self._shy_acc_dt_s = 0.0
        self._shy_last_dp = 0.0
        self._last_body_pose = {}

    def close(self) -> None:
        """Release any underlying body-port / renderer resources (e.g. MuJoCo)."""
        if hasattr(self.body_port, "close"):
            self.body_port.close()

    def save(self, path: str | Path, *, compressed: bool = False) -> Path:
        """Save complete whole-organism state (schema v2) to a strictly pickle-free `.npz` file (`0.0` drift)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        eng_sd = self.engine.state_dict()
        arrays: dict[str, np.ndarray] = {
            "meta__schema_version": np.array([2], dtype=np.int32),
            "meta__flynet_version": np.array(["1.6.0"]),
            "meta__engine_v153_flags": np.array(
                [
                    1 if self.engine.enable_bilateral_em_completeness_scaling else 0,
                    1 if self.engine.enable_intrinsic_cell_diversity else 0,
                ],
                dtype=np.int8,
            ),
            "meta__preset": np.array([str(eng_sd["preset"])]),
            "meta__sex": np.array([str(self.config.sex)]),
            "meta__num_neurons": np.array([int(eng_sd["num_neurons"])], dtype=np.int64),
            "meta__sim_time_ms": np.array([float(eng_sd["sim_time_ms"])], dtype=np.float64),
            "meta__body_temp_c": np.array([float(eng_sd.get("body_temp_c", 23.0))], dtype=np.float64),
            "meta__seed": np.array([int(eng_sd["seed"])], dtype=np.int64),
            "meta__homeo_step_mod": np.array([int(eng_sd.get("homeo_step_mod", 0))], dtype=np.int64),
            "meta__body_mode": np.array([str(self.config.body)]),
            "meta__last_v_fwd": np.array([float(self._last_v_fwd)], dtype=np.float64),
            "meta__last_v_lat": np.array([float(self._last_v_lat)], dtype=np.float64),
            "eng_rng__state": eng_sd["rng_state"].detach().cpu().numpy(),
            "eng_w_tri_km_vals": eng_sd["w_tri_km_vals"].detach().cpu().numpy(),
        }
        arrays.update(individuality_state_dict_numpy(self.engine.individual_seed, self.engine.individuality_config))
        if self._last_body_pose:
            arrays.update(_pack_body_pose(self._last_body_pose))

        for k, t_val in eng_sd["tensors"].items():
            if k in _ENG_EXT_BUFFER_KEYS:
                arrays[f"eng_ext__{k}"] = t_val.detach().cpu().numpy()
            else:
                arrays[f"eng_t__{k}"] = t_val.detach().cpu().numpy()

        if self.dendrites is not None:
            d_sd = self.dendrites.state_dict()
            arrays["dend_m__num_neurons"] = np.array([int(d_sd["num_neurons"])], dtype=np.int64)
            arrays["dend_m__n_branches"] = np.array([int(d_sd["n_branches"])], dtype=np.int64)
            arrays["dend_m__topology"] = np.array([str(d_sd.get("topology", self.config.dendrite_topology))])
            arrays["dend_m__enable_nmda"] = np.array([1 if d_sd["enable_nmda"] else 0], dtype=np.int8)
            arrays["dend_m__sim_time_ms"] = np.array([float(d_sd["sim_time_ms"])], dtype=np.float64)
            for k, t_val in d_sd.items():
                if isinstance(t_val, torch.Tensor):
                    arrays[f"dend_t__{k}"] = t_val.detach().cpu().numpy()

        if self.mb is not None:
            mb_sd = self.mb.state_dict()
            arrays["mb_m__frozen"] = np.array([1 if mb_sd["frozen"] else 0], dtype=np.int8)
            arrays["mb_m__step_counter"] = np.array([int(mb_sd.get("step_counter", 0))], dtype=np.int64)
            arrays["mb_m__edge_update_interval_ms"] = np.array(
                [int(mb_sd.get("edge_update_interval_ms", self.mb.edge_update_interval_ms))],
                dtype=np.int64,
            )
            for k, t_val in mb_sd["buffers"].items():
                arrays[f"mb_b__{k}"] = t_val.detach().cpu().numpy()

        if self.pan_plasticity is not None:
            for k, t_val in self.pan_plasticity.state_dict().items():
                if k.startswith("meta_"):
                    arrays[f"pan_m__{k[5:]}"] = t_val.detach().cpu().numpy()
                else:
                    arrays[f"pan_p__{k}"] = t_val.detach().cpu().numpy()

        if self.glia is not None:
            g_sd = self.glia.state_dict()
            arrays["glia_m__num_neurons"] = np.array([int(g_sd["num_neurons"])], dtype=np.int64)
            arrays["glia_m__sim_time_ms"] = np.array([float(g_sd["sim_time_ms"])], dtype=np.float64)
            arrays["glia_m__last_sleep_stage"] = np.array([int(g_sd.get("last_sleep_stage", 0))], dtype=np.int64)
            arrays["glia_m__last_delta_power"] = np.array([float(g_sd.get("last_delta_power", 0.0))], dtype=np.float64)
            arrays["glia_m__last_bbb_perm"] = np.array([float(g_sd.get("last_bbb_perm", 0.45))], dtype=np.float64)
            for k, t_val in g_sd.items():
                if isinstance(t_val, torch.Tensor):
                    arrays[f"glia_t__{k}"] = t_val.detach().cpu().numpy()

        if self.viscera is not None:
            v_sd = self.viscera.state_dict()
            arrays["visc_m__num_neurons"] = np.array([int(v_sd["num_neurons"])], dtype=np.int64)
            for k, t_val in v_sd.items():
                if isinstance(t_val, torch.Tensor):
                    arrays[f"visc_t__{k}"] = t_val.detach().cpu().numpy()

        if self.peptides is not None:
            p_sd = self.peptides.state_dict()
            arrays["pep_m__num_neurons"] = np.array([int(p_sd["num_neurons"])], dtype=np.int64)
            arrays["pep_m__num_peptides"] = np.array([int(p_sd["num_peptides"])], dtype=np.int64)
            arrays["pep_m__dt_ms"] = np.array([float(p_sd["dt_ms"])], dtype=np.float64)
            arrays["pep_m__update_interval_ms"] = np.array([int(p_sd["update_interval_ms"])], dtype=np.int64)
            arrays["pep_m__step_counter"] = np.array([int(p_sd["step_counter"])], dtype=np.int64)
            arrays["pep_m__sim_time_ms"] = np.array([float(p_sd["sim_time_ms"])], dtype=np.float64)
            for k, t_val in p_sd.items():
                if isinstance(t_val, torch.Tensor):
                    arrays[f"pep_t__{k}"] = t_val.detach().cpu().numpy()

        if self.hh_solver is not None:
            hh_sd = self.hh_solver.state_dict()
            arrays["hh_m__num_neurons"] = np.array([int(hh_sd["num_neurons"])], dtype=np.int64)
            arrays["hh_m__substeps"] = np.array([int(hh_sd["substeps"])], dtype=np.int64)
            arrays["hh_m__dt_sub_ms"] = np.array([float(hh_sd["dt_sub_ms"])], dtype=np.float64)
            arrays["hh_m__enable_ephaptic"] = np.array([1 if hh_sd["enable_ephaptic"] else 0], dtype=np.int8)
            arrays["hh_m__n_fascicles"] = np.array([int(hh_sd["n_fascicles"])], dtype=np.int64)
            arrays["hh_m__sim_time_ms"] = np.array([float(hh_sd.get("sim_time_ms", 0.0))], dtype=np.float64)
            for k, t_val in hh_sd["tensors"].items():
                arrays[f"hh_t__{k}"] = t_val.detach().cpu().numpy()

        if self.spatial_neuromod is not None:
            for k, arr in self.spatial_neuromod.state_dict_numpy().items():
                arrays[f"snm__{k}"] = np.asarray(arr)

        for k, arr in self.pharmacology.state_dict_numpy().items():
            arrays[f"pharm__{k}"] = np.asarray(arr)

        for prefix, port in (
            ("in_vis__", self.vision_port),
            ("in_oc__", self.ocelli_port),
            ("in_aud__", self.audition_port),
            ("in_wld__", self.world_port),
            ("in_opto__", self.opto),
            ("out_body__", self.body_port),
        ):
            if hasattr(port, "state_dict_numpy"):
                for k, arr in port.state_dict_numpy().items():
                    arrays[f"{prefix}{k}"] = np.asarray(arr)

        with open(target, "wb") as fh:
            if compressed:
                np.savez_compressed(fh, **arrays)
            else:
                np.savez(fh, **arrays)
        return target

    def _refresh_individualized_derived_caches(self) -> None:
        """Refresh derived leak/weight caches on engine, glia & peptides after cross-seed structural sync."""
        eng = self.engine
        dev = eng.device
        t = eng.tables_np
        n = int(eng.num_neurons)

        # 1. Refresh Walk-OFF -> DN lateral inhibition weights & target dendritic leak on engine
        if hasattr(eng, "_dn_lat_tgt_global") and eng._dn_lat_tgt_global.numel() > 0:
            wo_parts = [
                eng.resolve_indices(q)
                for q in ("DN_Foxglove", "DN_Bluebell", "GNG458", "DNg60", "DNge046", "DNg108", "GNG013")
            ]
            wo_nonempty = [arr for arr in wo_parts if len(arr) > 0]
            dn_np = np.asarray(t.get("idx_DN", np.zeros(0, dtype=np.int64)), dtype=np.int64)
            if wo_nonempty and len(dn_np) > 0:
                wo_mask = np.zeros(n, dtype=bool)
                wo_mask[np.unique(np.concatenate(wo_nonempty))] = True
                indptr = np.asarray(t["w_tri_indptr"], dtype=np.int64)
                indices = np.asarray(t["w_tri_indices"], dtype=np.int64)
                data = np.asarray(t["w_tri_data"], dtype=np.float32)
                pre_l: list[np.ndarray] = []
                post_l: list[np.ndarray] = []
                w_l: list[np.ndarray] = []
                for blk in (1, 2):
                    off = blk * n
                    for post_i in dn_np:
                        if wo_mask[post_i]:
                            continue
                        s = int(indptr[off + post_i])
                        e = int(indptr[off + post_i + 1])
                        if e <= s:
                            continue
                        row_pre = indices[s:e] % n
                        hit = wo_mask[row_pre]
                        if np.any(hit):
                            pre_l.append(row_pre[hit].astype(np.int64))
                            post_l.append(np.full(int(np.sum(hit)), int(post_i), dtype=np.int64))
                            w_l.append(data[s:e][hit].astype(np.float32))
                if pre_l:
                    all_pre = np.concatenate(pre_l)
                    all_post = np.concatenate(post_l)
                    all_w = np.concatenate(w_l)
                    uniq_post, post_loc = np.unique(all_post, return_inverse=True)
                    eng._dn_lat_pre = torch.from_numpy(all_pre).to(device=dev, dtype=torch.long)
                    eng._dn_lat_post_loc = torch.from_numpy(post_loc.astype(np.int64)).to(device=dev, dtype=torch.long)
                    eng._dn_lat_tgt_global = torch.from_numpy(uniq_post.astype(np.int64)).to(device=dev, dtype=torch.long)
                    eng._dn_lat_w = torch.from_numpy(all_w).to(device=dev, dtype=torch.float32)
                    eng._dn_lat_gld_tgt = eng.g_ld.squeeze(1).index_select(0, eng._dn_lat_tgt_global).clone()

        # 2. Refresh GliaMetabolismSleepEngine derived conductance caches
        if self.glia is not None:
            g = self.glia
            gp = g.params
            if hasattr(g, "_g_ls") and hasattr(eng, "g_ls"):
                g._g_ls.copy_(eng.g_ls.squeeze(1).detach())
            if hasattr(g, "_g_ld") and hasattr(eng, "g_ld"):
                g._g_ld.copy_(eng.g_ld.squeeze(1).detach())
            if hasattr(g, "_g_tot") and hasattr(g, "_g_ls") and hasattr(g, "_g_ld"):
                g._g_tot.copy_(g._g_ls + g._g_ld)
            g._g_katp_max.copy_(g._g_ls * float(gp["katp_g_rel_max"]))
            g._g_k_leak.copy_(g._g_ls * float(gp["k_leak_fraction"]))
            if g.sleep_circuit_indices.numel() > 0:
                g_tot_slp = g._g_tot.index_select(0, g.sleep_circuit_indices)
                g._sleep_g_sandman_max.copy_(g_tot_slp * float(gp["sandman_g_rel_max"]) * g._slp_is_dfb_mask)
                g._sleep_i_pacemaker.copy_(g_tot_slp * float(gp["dfb_pacemaker_mV"]) * g._slp_is_dfb_mask)
            if g.er5_indices.numel() > 0:
                g._er5_g_tot.copy_(g._g_tot.index_select(0, g.er5_indices))
            if g.arousal_dn_indices.numel() > 0:
                g._dn_g_damp_max.copy_(g._g_ls.index_select(0, g.arousal_dn_indices) * float(gp["arousal_damp_g_rel"]))

        # 3. Refresh NeuropeptideGPCRMatrix target passive conductance scales
        if self.peptides is not None and self.peptides._tgt_unique_idx.numel() > 0:
            pep = self.peptides
            g_ld_tgt = eng.g_ld.squeeze(1).index_select(0, pep._tgt_unique_idx)
            g_ls_tgt = eng.g_ls.squeeze(1).index_select(0, pep._tgt_unique_idx)
            c_s_tgt = (eng.dt_ms / torch.clamp(eng.inv_cs.squeeze(1), min=1e-9)).index_select(0, pep._tgt_unique_idx)
            pep._scale_dg_exc_nS.copy_(g_ld_tgt * float(1.0 - eng.q_ach))
            pep._scale_dg_inh_nS.copy_(g_ld_tgt * float(1.0 - eng.q_gaba))
            pep._scale_g_girk_nS.copy_(g_ls_tgt)
            pep._tgt_inv_cs_dt.copy_(pep.dt_ms / torch.clamp(c_s_tgt, min=1e-6))

        # 4. Refresh SpatialNeuromodulatorGrid unipolar arbor release CSRs & invalidate CUDA Graph
        if self.spatial_neuromod is not None and hasattr(self.spatial_neuromod, "rebuild_from_engine"):
            self.spatial_neuromod.rebuild_from_engine(eng, peptides=self.peptides)

    def load(self, path: str | Path) -> None:
        """Restore complete whole-organism state from `.npz` with exact `0.0` drift (supports v2 & legacy v1)."""
        target = Path(path)
        with np.load(target, allow_pickle=False) as z:
            files = set(z.files)
            schema_v = int(z["meta__schema_version"][0]) if "meta__schema_version" in files else 1
            preset_key = "meta__preset" if "meta__preset" in files else "meta_preset"
            saved_preset = str(z[preset_key][0])
            if saved_preset != self.preset:
                raise ValueError(
                    f"Checkpoint preset {saved_preset!r} does not match active FlyNet preset {self.preset!r}"
                )

            saved_sex = str(z["meta__sex"][0]).strip().lower() if "meta__sex" in files else "male"
            if saved_sex != self.config.sex:
                raise ValueError(
                    f"Checkpoint sex {saved_sex!r} does not match active FlyNet sex {self.config.sex!r}"
                )

            def _get_meta(v2_key: str, v1_key: str, default: Any = None) -> Any:
                if v2_key in files:
                    return z[v2_key][0]
                if v1_key in files:
                    return z[v1_key][0]
                return default

            # 0. Developmental Individuality & engine v1.5.3+ structural flag regeneration
            saved_ind_seed, saved_ind_cfg = parse_individuality_state_dict_numpy(z)
            cur_eng_flags = (
                bool(self.engine.enable_bilateral_em_completeness_scaling),
                bool(self.engine.enable_intrinsic_cell_diversity),
            )
            if "meta__engine_v153_flags" in files:
                ef_arr = z["meta__engine_v153_flags"]
                saved_eng_flags = (bool(int(ef_arr[0]) != 0), bool(int(ef_arr[1]) != 0))
            else:
                saved_eng_flags = cur_eng_flags
            need_ind_rebuild = (saved_ind_seed != self.engine.individual_seed) or (
                saved_ind_seed is not None and saved_ind_cfg != self.engine.individuality_config
            )
            if need_ind_rebuild or (saved_eng_flags != cur_eng_flags):
                self.engine.enable_bilateral_em_completeness_scaling = saved_eng_flags[0]
                self.engine.enable_intrinsic_cell_diversity = saved_eng_flags[1]
                self.config.enable_bilateral_em_completeness_scaling = saved_eng_flags[0]
                self.config.enable_intrinsic_cell_diversity = saved_eng_flags[1]
                clean_tables, _ = load_preset_tables(self.preset, data_dir=self.config.data_dir)
                apply_developmental_variability(
                    self,
                    saved_ind_seed,
                    saved_ind_cfg,
                    baseline_tables=clean_tables,
                )

            # 1. Core MaleCNSEngine (force=True temperature + exact staged eng_ext__* + homeo_step_mod)
            eng_tensors: dict[str, torch.Tensor] = {}
            for key in z.files:
                if key.startswith("eng_t__"):
                    eng_tensors[key[len("eng_t__") :]] = torch.from_numpy(z[key])
                elif key.startswith("eng_ext__"):
                    eng_tensors[key[len("eng_ext__") :]] = torch.from_numpy(z[key])
            rng_key = "eng_rng__state" if "eng_rng__state" in files else "eng_rng_state"
            eng_sd: dict[str, Any] = {
                "preset": saved_preset,
                "num_neurons": int(_get_meta("meta__num_neurons", "meta_num_neurons")),
                "sim_time_ms": float(_get_meta("meta__sim_time_ms", "meta_sim_time_ms")),
                "body_temp_c": float(_get_meta("meta__body_temp_c", "meta_body_temp_c", 23.0)),
                "seed": int(_get_meta("meta__seed", "meta_seed", self.config.seed)),
                "homeo_step_mod": int(z["meta__homeo_step_mod"][0]) if "meta__homeo_step_mod" in files else 0,
                "rng_state": torch.from_numpy(z[rng_key]),
                "w_tri_km_vals": torch.from_numpy(z["eng_w_tri_km_vals"]),
                "tensors": eng_tensors,
            }
            self.engine.load_state_dict(eng_sd)
            saved_seed = int(eng_sd["seed"])
            self.config.seed = saved_seed
            if self.pan_plasticity is not None:
                self.pan_plasticity._cx_seed = saved_seed + 404
            if hasattr(self.vision_port, "seed"):
                self.vision_port.seed = saved_seed
            if hasattr(self.audition_port, "_seed"):
                self.audition_port._seed = saved_seed
            if hasattr(self.world_port, "_seed"):
                self.world_port._seed = saved_seed

            # 2. 2-Level 8-Branch Dendritic Tree (restores enable_nmda, w_branch_vals, ext branch buffers)
            dend_num_k = "dend_m__num_neurons" if "dend_m__num_neurons" in files else "dend_meta__num_neurons"
            if self.dendrites is not None:
                if dend_num_k in files:
                    dend_sd: dict[str, Any] = {
                        "num_neurons": int(_get_meta("dend_m__num_neurons", "dend_meta__num_neurons")),
                        "n_branches": int(_get_meta("dend_m__n_branches", "dend_meta__n_branches")),
                        "enable_nmda": bool(int(_get_meta("dend_m__enable_nmda", "dend_meta__enable_nmda", 1)) != 0),
                        "sim_time_ms": float(_get_meta("dend_m__sim_time_ms", "dend_meta__sim_time_ms", 0.0)),
                    }
                    if "dend_m__topology" in files:
                        dend_sd["topology"] = str(z["dend_m__topology"][0])
                    for key in z.files:
                        if key.startswith("dend_t__"):
                            dend_sd[key[len("dend_t__") :]] = torch.from_numpy(z[key])
                    self.dendrites.load_state_dict(dend_sd)
                else:
                    self.dendrites.reset_state()

            # 3. 5-Zone Mushroom Body Plasticity (dynamic-only buffers + legacy v1 fallback)
            mb_frz_k = "mb_m__frozen" if "mb_m__frozen" in files else "mb_frozen"
            if self.mb is not None:
                if mb_frz_k in files:
                    mb_buffers = {
                        key[len("mb_b__") :]: torch.from_numpy(z[key])
                        for key in z.files
                        if key.startswith("mb_b__")
                    }
                    frozen = bool(int(z[mb_frz_k][0]) != 0)
                    step_cnt = int(_get_meta("mb_m__step_counter", "mb_step_counter", 0))
                    mb_load: dict[str, Any] = {
                        "buffers": mb_buffers,
                        "frozen": frozen,
                        "step_counter": step_cnt,
                    }
                    if "mb_m__edge_update_interval_ms" in files:
                        mb_load["edge_update_interval_ms"] = int(z["mb_m__edge_update_interval_ms"][0])
                    self.mb.load_state_dict(mb_load)
                    self.config.plasticity = not frozen
                else:
                    self.mb.reset_state(reset_weights=True, reset_traces=True)

            # 4. Pan-CNS Plasticity (restores cx/al/vnc/fb/ka weights, multi-cue weights, RNG & pushes cleanly)
            if self.pan_plasticity is not None:
                pan_sd: dict[str, torch.Tensor] = {}
                for key in z.files:
                    if key.startswith("pan_p__"):
                        pan_sd[key[len("pan_p__") :]] = torch.from_numpy(z[key])
                    elif key.startswith("pan_m__"):
                        pan_sd[f"meta_{key[len('pan_m__') :]}"] = torch.from_numpy(z[key])
                if pan_sd:
                    self.pan_plasticity.load_state_dict(pan_sd)
                    if self.mb is None and "meta_frozen" in pan_sd:
                        self.config.plasticity = not bool(self.pan_plasticity._frozen)
                else:
                    self.pan_plasticity.reset_state(reset_weights=True, reseed_rng=True)

            # 5. 4-Subtype Glia, ATP/Lactate Shuttle & 3-Stage Sleep
            glia_num_k = "glia_m__num_neurons" if "glia_m__num_neurons" in files else "glia_meta__num_neurons"
            if self.glia is not None:
                if glia_num_k in files:
                    glia_sd: dict[str, Any] = {
                        "num_neurons": int(_get_meta("glia_m__num_neurons", "glia_meta__num_neurons")),
                        "sim_time_ms": float(_get_meta("glia_m__sim_time_ms", "glia_meta__sim_time_ms", 0.0)),
                    }
                    if "glia_m__last_sleep_stage" in files:
                        glia_sd["last_sleep_stage"] = int(z["glia_m__last_sleep_stage"][0])
                    if "glia_m__last_delta_power" in files:
                        glia_sd["last_delta_power"] = float(z["glia_m__last_delta_power"][0])
                    if "glia_m__last_bbb_perm" in files:
                        glia_sd["last_bbb_perm"] = float(z["glia_m__last_bbb_perm"][0])
                    for key in z.files:
                        if key.startswith("glia_t__"):
                            glia_sd[key[len("glia_t__") :]] = torch.from_numpy(z[key])
                    self.glia.load_state_dict(glia_sd)
                else:
                    self.glia.reset_state()

            # 6. 3-Compartment Viscera, Endocrine & Dual M/E Circadian Clock
            visc_num_k = "visc_m__num_neurons" if "visc_m__num_neurons" in files else "visc_meta__num_neurons"
            if self.viscera is not None:
                if visc_num_k in files:
                    visc_sd: dict[str, Any] = {
                        "num_neurons": int(_get_meta("visc_m__num_neurons", "visc_meta__num_neurons")),
                    }
                    for key in z.files:
                        if key.startswith("visc_t__"):
                            visc_sd[key[len("visc_t__") :]] = torch.from_numpy(z[key])
                    self.viscera.load_state_dict(visc_sd)
                else:
                    self.viscera.reset_state()

            # 7. 32-Neuropeptide GPCR Matrix & Unified Social State (direct restore, zero early recompute on v2!)
            pep_num_k = "pep_m__num_neurons" if "pep_m__num_neurons" in files else "pep_meta__num_neurons"
            if self.peptides is not None:
                if pep_num_k in files:
                    pep_sd: dict[str, Any] = {
                        "num_neurons": int(_get_meta("pep_m__num_neurons", "pep_meta__num_neurons")),
                        "num_peptides": int(_get_meta("pep_m__num_peptides", "pep_meta__num_peptides")),
                        "dt_ms": float(_get_meta("pep_m__dt_ms", "pep_meta__dt_ms", self.config.dt_ms)),
                        "update_interval_ms": int(_get_meta("pep_m__update_interval_ms", "pep_meta__update_interval_ms", 5)),
                        "step_counter": int(_get_meta("pep_m__step_counter", "pep_meta__step_counter", 0)),
                        "sim_time_ms": float(_get_meta("pep_m__sim_time_ms", "pep_meta__sim_time_ms", 0.0)),
                    }
                    for key in z.files:
                        if key.startswith("pep_t__"):
                            pep_sd[key[len("pep_t__") :]] = torch.from_numpy(z[key])
                    self.peptides.load_state_dict(pep_sd)
                else:
                    self.peptides.reset_state()

            # 7b. Optional 3D Spatial Neuromodulator Diffusion Grid
            snm_d = _extract_prefixed_numpy(z, "snm__")
            if self.spatial_neuromod is not None:
                if snm_d:
                    self.spatial_neuromod.load_state_dict_numpy(snm_d)
                else:
                    self.spatial_neuromod.reset_state()

            # 8. Virtual Pharmacology Manager + sync to engine
            pharm_d = _extract_prefixed_numpy(z, "pharm__")
            if pharm_d:
                self.pharmacology.load_state_dict_numpy(pharm_d, engine=self.engine)
            else:
                self.pharmacology.reset(washout_drugs=True, engine=self.engine)

            # 9. Optional 25 us Para Na+ Hodgkin-Huxley & Ephaptic Solver
            hh_num_k = "hh_m__num_neurons" if "hh_m__num_neurons" in files else "hh_meta__num_neurons"
            if self.hh_solver is not None:
                if hh_num_k in files:
                    hh_tensors = {
                        key[len("hh_t__") :]: torch.from_numpy(z[key])
                        for key in z.files
                        if key.startswith("hh_t__")
                    }
                    hh_sd: dict[str, Any] = {
                        "num_neurons": int(_get_meta("hh_m__num_neurons", "hh_meta__num_neurons")),
                        "substeps": int(_get_meta("hh_m__substeps", "hh_meta__substeps")),
                        "dt_sub_ms": float(_get_meta("hh_m__dt_sub_ms", "hh_meta__dt_sub_ms")),
                        "enable_ephaptic": bool(int(_get_meta("hh_m__enable_ephaptic", "hh_meta__enable_ephaptic", 1)) != 0),
                        "n_fascicles": int(_get_meta("hh_m__n_fascicles", "hh_meta__n_fascicles")),
                        "sim_time_ms": float(z["hh_m__sim_time_ms"][0]) if "hh_m__sim_time_ms" in files else float(self.engine.sim_time_ms),
                        "tensors": hh_tensors,
                    }
                    self.hh_solver.load_state_dict(hh_sd)
                else:
                    self.hh_solver.reset_state()

            # 10. All Input Ports (Vision, Ocelli, Audition, World/RL, Optogenetics)
            for prefix, port in (
                ("in_vis__", self.vision_port),
                ("in_oc__", self.ocelli_port),
                ("in_aud__", self.audition_port),
                ("in_wld__", self.world_port),
                ("in_opto__", self.opto),
            ):
                port_d = _extract_prefixed_numpy(z, prefix)
                if port_d and hasattr(port, "load_state_dict_numpy"):
                    port.load_state_dict_numpy(port_d)
                elif hasattr(port, "reset"):
                    if port is self.opto:
                        port.reset(clear_channels=True, clear_recorders=False)
                    else:
                        port.reset()

            # 11. Output Body Port (MuJoCo / VNC / Direct-DN)
            out_body_d = _extract_prefixed_numpy(z, "out_body__")
            saved_body_mode = str(z["meta__body_mode"][0]) if "meta__body_mode" in files else None
            if out_body_d and hasattr(self.body_port, "load_state_dict_numpy") and (
                saved_body_mode is None or saved_body_mode == self.config.body
            ):
                self.body_port.load_state_dict_numpy(out_body_d)
            elif hasattr(self.body_port, "reset"):
                self.body_port.reset()

            # 12. Top-level FlyNet scalars & cached body pose
            if schema_v >= 2:
                self._last_v_fwd = float(z["meta__last_v_fwd"][0]) if "meta__last_v_fwd" in files else 0.0
                self._last_v_lat = float(z["meta__last_v_lat"][0]) if "meta__last_v_lat" in files else 0.0
                self._last_body_pose = _unpack_body_pose(z)
            else:
                self._last_v_fwd = 0.0
                self._last_v_lat = 0.0
                self._last_body_pose = {}
            self._last_oa_vuma1_f = float(self.engine.c_oa_vuma1.item()) if hasattr(self.engine, "c_oa_vuma1") else 0.0
