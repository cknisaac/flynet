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
    MotorOutput,
    NeuralTelemetry,
    PresetName,
    SensoryInput,
    VisionArenaMode,
)

__version__ = "1.3.0"

__all__ = [
    "__version__",
    "BIOLOGICAL_ODOR_PROFILES",
    "BodyMode",
    "CANONICAL_51_GLOMERULI",
    "DRUG_LIBRARY",
    "DRUG_NAMES",
    "FlyConfig",
    "FlyGymAdapter",
    "FlyNet",
    "FlyStepResult",
    "MotorOutput",
    "NeuralTelemetry",
    "OPSIN_LIBRARY",
    "OptogeneticsPort",
    "PRESET_CATALOG",
    "PharmacologyConfig",
    "PharmacologyManager",
    "PresetName",
    "SensoryInput",
    "VirtualOptogeneticsRig",
    "VisionArenaMode",
    "list_presets",
]
