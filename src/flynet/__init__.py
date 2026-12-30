"""FlyNet: Biologically Grounded Whole-Organism Adult Drosophila Simulator & SDK."""
from __future__ import annotations

import sys
import torch


def _apply_win32_torchscript_nvfuser_guard() -> None:
    """Disable PyTorch Windows CUDA TorchScript C++ profiling/NVFuser graph fusion to prevent 2nd-call hangs."""
    if sys.platform != "win32":
        return
    for _jit_attr, _jit_val in (
        ("_jit_set_profiling_executor", False),
        ("_jit_set_profiling_mode", False),
        ("_jit_set_texpr_fuser_enabled", False),
        ("_jit_override_can_fuse_on_gpu", False),
        ("_jit_override_can_fuse_on_cpu", False),
    ):
        _jit_fn = getattr(torch._C, _jit_attr, None)
        if callable(_jit_fn):
            try:
                _jit_fn(_jit_val)
            except Exception:
                pass


_apply_win32_torchscript_nvfuser_guard()

from .api import PRESET_CATALOG, FlyNet, list_presets
from .core import (
    IndividualityConfig,
    IndividualityReport,
    SpatialNeuromodConfig,
    SpatialNeuromodulatorGrid,
    apply_developmental_variability,
)
from .gym_wrapper import FlyGymAdapter
from .inputs import (
    BIOLOGICAL_ODOR_PROFILES,
    CANONICAL_51_GLOMERULI,
    DRUG_LIBRARY,
    DRUG_NAMES,
    OPSIN_LIBRARY,
    OptogeneticsPort,
    PharmacologyConfig,
    PharmacologyManager,
    VirtualOptogeneticsRig,
)
from .types import (
    BodyMode,
    FlyConfig,
    FlyStepResult,
    LegPhysiology,
    MotorOutput,
    NeuralTelemetry,
    PresetName,
    SensoryInput,
    SexType,
    VisionArenaMode,
)
from .worlds import (
    Arena3DConfig,
    DyadConfig,
    DyadStepResult,
    FlyArena3D,
    FlyPose3D,
    TwoFlyDyad,
)

__version__ = "1.5.2"

__all__ = [
    "__version__",
    "Arena3DConfig",
    "BIOLOGICAL_ODOR_PROFILES",
    "BodyMode",
    "CANONICAL_51_GLOMERULI",
    "DRUG_LIBRARY",
    "DRUG_NAMES",
    "DyadConfig",
    "DyadStepResult",
    "FlyArena3D",
    "FlyConfig",
    "FlyGymAdapter",
    "FlyNet",
    "FlyPose3D",
    "FlyStepResult",
    "IndividualityConfig",
    "IndividualityReport",
    "LegPhysiology",
    "MotorOutput",
    "NeuralTelemetry",
    "OPSIN_LIBRARY",
    "OptogeneticsPort",
    "PRESET_CATALOG",
    "PharmacologyConfig",
    "PharmacologyManager",
    "PresetName",
    "SensoryInput",
    "SexType",
    "SpatialNeuromodConfig",
    "SpatialNeuromodulatorGrid",
    "TwoFlyDyad",
    "VirtualOptogeneticsRig",
    "VisionArenaMode",
    "apply_developmental_variability",
    "list_presets",
]
