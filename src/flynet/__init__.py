"""FlyNet: Biologically Grounded Whole-Organism Adult Drosophila Simulator & SDK."""
from __future__ import annotations

from .api import PRESET_CATALOG, FlyNet, list_presets
from .gym_wrapper import FlyGymAdapter
from .inputs import BIOLOGICAL_ODOR_PROFILES, CANONICAL_51_GLOMERULI, OPSIN_LIBRARY, VirtualOptogeneticsRig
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

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BIOLOGICAL_ODOR_PROFILES",
    "BodyMode",
    "CANONICAL_51_GLOMERULI",
    "FlyConfig",
    "FlyGymAdapter",
    "FlyNet",
    "FlyStepResult",
    "MotorOutput",
    "NeuralTelemetry",
    "OPSIN_LIBRARY",
    "PRESET_CATALOG",
    "PresetName",
    "SensoryInput",
    "VirtualOptogeneticsRig",
    "VisionArenaMode",
    "list_presets",
]
