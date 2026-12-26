"""Plug-and-play multi-modal sensory, natural RL, and virtual optogenetics input ports."""
from __future__ import annotations

from flynet.inputs.audition import (
    AuditionConfig,
    HopfStereoAristaPort,
    project_point_source_stereo,
)
from flynet.inputs.optogenetics import (
    OPSIN_LIBRARY,
    OpsinKinetics,
    VirtualOptogeneticsRig,
)
from flynet.inputs.vision import (
    CompoundEyeVisionPort,
    DorsalOcelliPort,
    N_HEX_COLS,
    OcelliConfig,
    VisionConfig,
)
from flynet.inputs.world_and_rl import (
    BIOLOGICAL_ODOR_PROFILES,
    CANONICAL_51_GLOMERULI,
    WorldAndNaturalRLPort,
    WorldRLConfig,
)

__all__ = [
    "AuditionConfig",
    "BIOLOGICAL_ODOR_PROFILES",
    "CANONICAL_51_GLOMERULI",
    "CompoundEyeVisionPort",
    "DorsalOcelliPort",
    "HopfStereoAristaPort",
    "N_HEX_COLS",
    "OPSIN_LIBRARY",
    "OcelliConfig",
    "OpsinKinetics",
    "VirtualOptogeneticsRig",
    "VisionConfig",
    "WorldAndNaturalRLPort",
    "WorldRLConfig",
    "project_point_source_stereo",
]
