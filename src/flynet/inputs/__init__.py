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
    OptogeneticsPort,
    VirtualOptogeneticsRig,
    drosophila_cuticle_transmission,
    opsin_spectral_weight,
    optical_heating_coeff_c_per_mw_mm2,
)
from flynet.inputs.pharmacology import (
    DRUG_ALIASES,
    DRUG_LIBRARY,
    DRUG_NAMES,
    DrugSpec,
    PharmacologyConfig,
    PharmacologyManager,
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
    "DRUG_ALIASES",
    "DRUG_LIBRARY",
    "DRUG_NAMES",
    "DorsalOcelliPort",
    "DrugSpec",
    "HopfStereoAristaPort",
    "N_HEX_COLS",
    "OPSIN_LIBRARY",
    "OcelliConfig",
    "OpsinKinetics",
    "OptogeneticsPort",
    "PharmacologyConfig",
    "PharmacologyManager",
    "VirtualOptogeneticsRig",
    "VisionConfig",
    "WorldAndNaturalRLPort",
    "WorldRLConfig",
    "drosophila_cuticle_transmission",
    "opsin_spectral_weight",
    "optical_heating_coeff_c_per_mw_mm2",
    "project_point_source_stereo",
]
