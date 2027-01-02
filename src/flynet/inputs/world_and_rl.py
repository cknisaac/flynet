"""Multi-modal stereo olfaction (53 glom + 20-sensillum V_TEP ephaptics), 5-organ 8-chemical taste,
7-subpopulation thermo/hygro, somatotopic mechanoreception & natural sensory RL port for FlyNet (v2.0).

Implements `WorldAndNaturalRLPort` (v2.0):
  1. **Bilateral Stereo `(2, 53)` `[Left, Right]` Olfaction (`DoOR 2.0` + 20-Sensillum Ephaptics)**:
     - Covers all **53 MaleCNS v1.0 `ORN_*` glomeruli** (`ORN_VM6l`, `ORN_VM6m`, `ORN_VM6v` distinct!),
       preserving Gaudry et al. (*Nature* 2013) stereo osmotropotaxis and Kadakia et al. (*Nature* 2022)
       bilateral odor-packet motion correlation.
     - Receptor-class-specific transduction kinetics:
         * `Or/Orco`: exact Gorur-Shandilya Weber-Fechner integral `Ca2+` adaptation + `35 ms`
           differentiating filter (fixing v1.0's `4x` recovery leak and spurious Cl- `g_inh`).
         * `Ir8a/Ir25a` (`VL2a/p, VM1, VM4, VC5, DP1l/m, DC4, DL2d/v, VL1, VM6l/m/v`): non-adapting
           tonic acid/amine/ammonia integrators (Cao et al. *Curr. Biol.* 2016; Vulpe et al. 2021).
         * `Gr21a/Gr63a` (`V` `CO2`): low-adaptation tonic alarm kinetics.
     - Analytic `1 ms` **20-sensillum transepithelial potential (`V_TEP`) ephaptic lateral inhibition**
       with Zhang et al. (*Nat. Commun.* 2019) morphometric `A > B` asymmetry (`w_A = 1.80 > w_B = 1.00`),
       sharing the exact Couto et al. (2005) / Task et al. (2022) `OLFACTORY_SENSILLA_MAP` with
       `SubMsHHEphapticSolver` (`at1` `DA1` solitary!).
     - Built-in dictionary of **44 biological odorant profiles** (`DoOR 2.0` + deorphanized `Ir`/`Amt`/
       pheromone ligands) covering **100% (`53/53`)** of MaleCNS olfactory glomeruli.
  2. **5-Organ 8-Chemical Somatotopic Gustation, Contact Pheromones (`ppk23/ppk25`) & Modality-Partitioned RL**:
     - Routes 8 chemical tastants (`sugar, water, salt_mM` biphasic, `bitter`, `sour_acid`,
       `amino_acid`, `fatty_acid`, `carbonation`) with `OBP49a` peripheral bitter-on-sweet inhibition
       (Jeong et al. *Neuron* 2013) and `>300 mOsm` osmotic water inhibition (Cameron et al. *Nature* 2010)
       across all **5 MaleCNS gustatory organs** (`tarsal LgLG/LgAG`, `labellar LB1..4`, `taste-peg tpGRN`,
       `pharyngeal PhG1..16`, `wing WG1..4`; Tastekin et al. *Cell* 2026).
     - Fixes v1.0 cross-modality miswirings: routes `female_pheromone_7_11_hd` / `male_pheromone_7_t`
       exclusively onto `idx_pheromone_F` (`ppk25+`) / `idx_pheromone_M` (`ppk23+`), routes 6-leg
       `tactile` strictly per-leg onto `SNta*` (`tactile_ta`), deletes indiscriminate `idx_AN` (`1,846`)
       and valence-collapsed `idx_SEZ` (`2,164`) broadcasts, and partitions sub-saturating ascending US
       drives across `PAM_sweet_STM`, `PAM_water` (`PAM04`), and `PPL1_punish` (sparing `PAM11` alpha1
       LTM for post-ingestive `Dh44` caloric absorption!).
  3. **7-Population `VP` Phasic-Tonic Thermo/Hygro (`0.06 C/s` `dT/dt` Sensitivity)**:
     - Splits opponent dry (`HRN_VP1d`, `HRN_VP4`), moist (`HRN_VP1l`, `HRN_VP5`), evaporative
       hygrocooling (`TRN_VP1m`), aristal warm (`TRN_VP2`), and aristal cooling (`TRN_VP3a`, `TRN_VP3b`)
       populations (Marin et al. 2020; Budelli et al. 2019; Alpert et al. 2020).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from flynet.core.subms_hh_ephaptic import OLFACTORY_SENSILLA_MAP
from flynet.data.loader import LEG_NAMES_6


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

# ---------------------------------------------------------------------------
# Canonical 53 MaleCNS v1.0 Olfactory Glomeruli (VM6l, VM6m, VM6v segregated!)
# ---------------------------------------------------------------------------

CANONICAL_53_GLOMERULI: tuple[str, ...] = (
    "D", "DA1", "DA2", "DA3", "DA4l", "DA4m",
    "DC1", "DC2", "DC3", "DC4",
    "DL1", "DL2d", "DL2v", "DL3", "DL4", "DL5",
    "DM1", "DM2", "DM3", "DM4", "DM5", "DM6",
    "DP1l", "DP1m",
    "V",
    "VA1d", "VA1v", "VA2", "VA3", "VA4", "VA5", "VA6", "VA7l", "VA7m",
    "VC1", "VC2", "VC3", "VC4", "VC5",
    "VL1", "VL2a", "VL2p",
    "VM1", "VM2", "VM3", "VM4", "VM5d", "VM5v", "VM6l", "VM6m", "VM6v", "VM7d", "VM7v",
)
assert len(CANONICAL_53_GLOMERULI) == 53

# Backward-compatible 51-glomerulus tuple alias
CANONICAL_51_GLOMERULI: tuple[str, ...] = (
    *CANONICAL_53_GLOMERULI[:48],
    "VM6",
    *CANONICAL_53_GLOMERULI[51:],
)

GLOM_TO_IDX: dict[str, int] = {g: i for i, g in enumerate(CANONICAL_53_GLOMERULI)}
_GLOM_LOWER_TO_IDX: dict[str, int] = {g.lower(): i for i, g in enumerate(CANONICAL_53_GLOMERULI)}

# Ionotropic Receptor (`Ir8a` / `Ir25a` / `Amt`) non-adapting tonic glomeruli (Cao et al. 2016; Task et al. 2022)
IR_TONIC_GLOMERULI: frozenset[str] = frozenset({
    "DC4", "DL2d", "DL2v", "DP1l", "DP1m", "VC5", "VL1", "VL2a", "VL2p",
    "VM1", "VM4", "VM6l", "VM6m", "VM6v",
})

# Clean-air spontaneous firing rates (Hz) per glomerulus (Hallem & Carlson 2006; Wilson 2013)
GLOM_SPONTANEOUS_HZ: dict[str, float] = {
    "DA2": 2.0, "V": 3.5, "DC4": 3.5, "DL4": 3.0, "DA4l": 3.5, "DA4m": 3.5, "VA5": 3.0,
    "DM1": 8.0, "DM2": 10.5, "DM3": 8.5, "DM4": 9.0, "DM5": 7.5, "DM6": 7.0,
    "VA2": 9.5, "VA3": 7.0, "VA4": 6.5, "VA6": 6.0, "VA7l": 6.0, "VA7m": 6.5,
    "VM2": 7.5, "VM3": 7.0, "VM5d": 8.5, "VM5v": 7.0,
    "VM6l": 6.0, "VM6m": 6.2, "VM6v": 6.8, "VM7d": 9.0, "VM7v": 8.0,
    "DC1": 7.5, "DC2": 6.5, "DL1": 7.0, "DL2d": 5.5, "DL2v": 5.5, "DL5": 6.5, "D": 7.0,
    "VC1": 6.5, "VC2": 8.0, "VC3": 8.5, "VC4": 7.0, "DA3": 6.5,
    "VA1v": 16.0, "DA1": 12.0, "VA1d": 13.0, "DL3": 10.0, "DC3": 8.5,
    "VL1": 6.0, "VL2a": 8.0, "VL2p": 5.5, "VM1": 6.5, "VM4": 7.0,
    "DP1l": 6.0, "DP1m": 7.5, "VC5": 5.5,
}

# 44 Literature-Verified Biological Odorant Profiles (DoOR 2.0 Münch & Galizia 2016; Hallem & Carlson 2006;
# Silbering et al. 2011; Ronderos et al. 2014; Dweck et al. 2015; Vulpe et al. 2021; Task et al. 2022)
# Covers 100% (53 / 53) of MaleCNS olfactory glomeruli!
BIOLOGICAL_ODOR_PROFILES: dict[str, dict[str, float]] = {
    "apple_cider_vinegar": {
        "DM1": 0.95, "DM2": 0.85, "DM4": 0.82, "VA2": 0.78, "VM2": 0.68,
        "DP1m": 0.58, "DP1l": 0.52, "VM7d": 0.50, "VM7v": 0.44, "VC3": 0.42,
        "DM3": 0.38, "VM5d": 0.36, "DC4": 0.48, "DA2": -0.22,
    },
    "banana_isoamyl_acetate": {
        "DM2": 0.94, "DM3": 0.88, "VM5d": 0.82, "DM6": 0.76, "DM1": 0.72,
        "VM7d": 0.68, "VA2": 0.64, "VC3": 0.52, "VM2": 0.46, "VM5v": 0.44, "VA3": 0.38,
    },
    "ethyl_acetate": {
        "DM1": 0.96, "DM4": 0.88, "DM2": 0.78, "VA2": 0.68, "VM7d": 0.56,
        "VM5d": 0.48, "VM2": 0.42, "VC3": 0.35,
    },
    "ethyl_butyrate": {
        "DM2": 0.96, "VM5d": 0.90, "VM5v": 0.84, "DM1": 0.78, "DM6": 0.72,
        "VA2": 0.68, "DM3": 0.58, "VC3": 0.50, "VM2": 0.44, "VA4": 0.40,
    },
    "ethyl_hexanoate": {
        "DM2": 0.95, "VM5d": 0.88, "DM3": 0.76, "VM2": 0.68, "VA6": 0.52, "VC4": 0.48,
    },
    "pentyl_acetate": {
        "DM3": 0.92, "DM2": 0.86, "VM5v": 0.80, "DA4l": 0.62, "VA3": 0.58, "VM7d": 0.64,
    },
    "propyl_acetate": {
        "DM4": 0.92, "DM1": 0.88, "DM2": 0.76, "VM7d": 0.62, "VA2": 0.54,
    },
    "geranyl_acetate": {
        "VA6": 0.95, "DM3": 0.52, "VA4": 0.74, "VM7v": 0.48, "D": 0.44,
    },
    "methyl_salicylate": {
        "DL1": 0.94, "VC2": 0.72, "DA4m": 0.58, "VA7m": 0.54, "DM2": -0.25,
    },
    "benzaldehyde": {
        "DC2": 0.90, "DL1": 0.86, "DL5": 0.80, "DM5": 0.68, "VA3": 0.62,
        "DL4": 0.42, "VA5": 0.38, "VC3": 0.36, "DA4l": 0.44,
        "DM4": -0.65, "VA2": -0.55, "VM2": -0.45,
    },
    "3_octanol": {
        "DC2": 0.92, "DM3": 0.84, "VM2": 0.76, "VM3": 0.70, "DL1": 0.64,
        "DM6": 0.58, "VA7l": 0.50, "VC1": 0.46, "DL5": 0.42, "DM2": 0.38,
    },
    "1_octen_3_ol": {
        "DC1": 0.92, "DC2": 0.86, "VA7m": 0.74, "DA4m": 0.66, "DL5": 0.54, "VC3": 0.48,
    },
    "1_hexanol": {
        "DM2": 0.86, "VC3": 0.88, "VM5v": 0.78, "DL5": 0.74, "DA3": 0.62, "VA3": 0.52, "VM3": 0.64,
    },
    "2_heptanone": {
        "VM7d": 0.94, "DM3": 0.86, "VM2": 0.80, "VC1": 0.72, "VA4": 0.66, "DA4l": 0.54,
    },
    "2_butanone": {
        "VM7d": 0.90, "DM1": 0.74, "DM4": 0.70, "VC2": 0.52,
    },
    "diacetyl": {
        "VA2": 0.96, "DM1": 0.62, "VM2": 0.54, "VM7v": 0.58,
    },
    "acetoin": {
        "VA2": 0.92, "DM4": 0.58, "DP1m": 0.46, "VC3": 0.40,
    },
    "4_methylcyclohexanol": {
        "DC2": 0.86, "VM2": 0.82, "DM2": 0.74, "DL1": 0.68, "VC2": 0.64,
        "DM3": 0.58, "VA6": 0.54, "DM5": 0.48, "VM3": 0.42, "DL5": 0.36,
    },
    "farnesol": {
        # Citrus peel Or83c -> DC3 labeled-line attractant (Ronderos et al. 2014)
        "DC3": 0.97, "DA3": 0.24, "D": 0.30,
    },
    "linalool": {
        # Or69a -> D floral/kairomone terpene alcohol (Lebreton et al. 2017)
        "D": 0.94, "DC1": 0.68, "VA7l": 0.56, "VA5": 0.48, "VC1": 0.52,
    },
    "limonene": {
        # Citrus Or19a -> DC1 oviposition attractant (Dweck et al. 2013)
        "DC1": 0.96, "D": 0.54, "DA4m": 0.42, "VA7m": 0.38,
    },
    "alpha_pinene": {
        "DC1": 0.84, "D": 0.66, "DA4l": 0.58, "VA7m": 0.62, "DL4": 0.48,
    },
    "beta_caryophyllene": {
        "DC1": 0.90, "VA7m": 0.72, "DA4m": 0.56, "DA3": 0.44,
    },
    "4_ethylguaiacol": {
        # Yeast phenolic Or71a -> VC2 antioxidant marker (Dweck et al. 2015)
        "VC2": 0.96, "VC1": 0.68, "VA7l": 0.78, "VA4": 0.44,
    },
    "fenchone": {
        "VC1": 0.94, "VA7l": 0.64, "VA5": 0.58, "DL4": 0.52,
    },
    "2_methylphenol": {
        "VA7l": 0.95, "VC1": 0.74, "DA3": 0.68, "DL4": 0.54,
    },
    "geosmin": {
        # Labeled-line toxic mold channel Or56a -> DA2 (Stensmyr et al. 2012)
        "DA2": 0.98, "DM1": -0.30, "DM2": -0.25,
    },
    "CO2": {
        # Labeled-line stress/alarm channel Gr21a/Gr63a -> V (Suh et al. 2004)
        "V": 0.98, "DC4": 0.20, "DM1": -0.18,
    },
    "cVA_pheromone": {
        # cis-Vaccenyl acetate Or67d -> DA1 (at1) + Or65a -> DL3 (at4C) (Kurtovic et al. 2007)
        "DA1": 0.98, "DL3": 0.52, "VA1v": 0.12, "VA1d": 0.08,
    },
    "methyl_laurate": {
        # Or47b -> VA1v (at4A) + Or88a -> VA1d (at4B) aggregation/mating pheromone (Dweck et al. 2015)
        "VA1v": 0.96, "VA1d": 0.88,
    },
    "palmitoleic_acid": {
        "VA1v": 0.92, "VA1d": 0.64,
    },
    "methyl_myristate": {
        "VA1d": 0.95, "VA1v": 0.58,
    },
    "phenylacetic_acid": {
        # Food-modulated courtship enhancer Ir84a -> VL2a (Grosjean et al. 2011 Nature)
        "VL2a": 0.96, "DP1m": 0.36, "DC4": 0.28,
    },
    "propionic_acid": {
        # Ir75a/b/c -> DP1l, DL2d, DL2v fermented short-chain acid (Prieto-Godino et al. 2017)
        "DL2d": 0.94, "DL2v": 0.92, "DP1l": 0.88, "DP1m": 0.64, "DC4": 0.58, "VL1": 0.42,
    },
    "butyric_acid": {
        "DL2d": 0.90, "DL2v": 0.95, "DP1l": 0.78, "VC3": 0.52, "VM6l": 0.48,
    },
    "2_oxopentanoic_acid": {
        # Ir31a -> VL2p keto-acid channel (Silbering et al. 2011)
        "VL2p": 0.96, "DP1l": 0.48, "VM6m": 0.44,
    },
    "lactic_acid": {
        "DC4": 0.88, "DP1m": 0.82, "VM6l": 0.72, "VM6m": 0.64,
    },
    "acetic_acid": {
        "DC4": 0.92, "DP1m": 0.88, "DP1l": 0.82, "VL2a": 0.52, "DL2d": 0.46, "DM1": 0.38,
    },
    "ammonia": {
        # Amt/Rh50 sacculus III -> VM6v + Ir92a -> VM1 ammonia/amine pathway (Min 2013; Vulpe 2021)
        "VM6v": 0.98, "VM1": 0.95, "VM6m": 0.68, "VM6l": 0.52, "VL1": 0.58,
    },
    "trimethylamine": {
        "VM1": 0.94, "VM6v": 0.76, "VM4": 0.68, "VC5": 0.54,
    },
    "phenylethylamine": {
        "VM1": 0.88, "VM4": 0.84, "VL2a": 0.62, "VC5": 0.58,
    },
    "putrescine": {
        "VC5": 0.94, "VL1": 0.86, "VM4": 0.84, "VM1": 0.62, "VM6v": 0.48,
    },
    "ethanol": {
        "VM7d": 0.88, "DM1": 0.76, "DM4": 0.72, "DM5": 0.60, "VM2": 0.54,
        "DP1m": 0.48, "VA2": 0.42, "VC3": 0.35,
    },
    "yeast": {
        "VC2": 0.92, "DC1": 0.88, "VA6": 0.84, "VM7v": 0.76, "DM2": 0.64,
        "DM1": 0.58, "VL1": 0.52, "VM4": 0.48, "VC4": 0.62, "VM5v": 0.56,
        "VM6v": 0.54, "DL2d": 0.48,
    },
}

_ODOR_PROFILE_LOWER: dict[str, dict[str, float]] = {
    k.lower(): v for k, v in BIOLOGICAL_ODOR_PROFILES.items()
}


def _resolve_glom_indices(name: str) -> tuple[int, ...]:
    """Resolve `"DM1"`, `"ORN_DM1"`, `"VM6v"`, or umbrella `"VM6"` to tuple of `[0..52]` indices."""
    s = name.strip()
    if s.upper().startswith("ORN_"):
        s = s[4:]
    low = s.lower()
    if low in _GLOM_LOWER_TO_IDX:
        return (_GLOM_LOWER_TO_IDX[low],)
    if low == "vm6":
        return (GLOM_TO_IDX["VM6l"], GLOM_TO_IDX["VM6m"], GLOM_TO_IDX["VM6v"])
    return ()


def _build_sensillum_ephaptic_tables() -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Precompute 20-sensillum co-housed index & Zhang et al. (2019) morphometric `A > B > C > D` weights."""
    morph_ranks = (1.80, 1.00, 0.85, 0.75)
    sens_list: list[tuple[np.ndarray, np.ndarray]] = []
    in_sens = np.zeros(53, dtype=bool)
    for _, gloms in OLFACTORY_SENSILLA_MAP.items():
        idxs: list[int] = []
        wts: list[float] = []
        for rank_i, gname in enumerate(gloms):
            for gi in _resolve_glom_indices(gname):
                if not in_sens[gi]:
                    idxs.append(gi)
                    wts.append(morph_ranks[min(rank_i, len(morph_ranks) - 1)])
                    in_sens[gi] = True
        if len(idxs) >= 2:
            sens_list.append((np.asarray(idxs, dtype=np.int64), np.asarray(wts, dtype=np.float64)))
    return sens_list, in_sens


_SENSILLUM_EPHAPTIC_TABLES, _GLOM_HAS_SENSILLUM = _build_sensillum_ephaptic_tables()

# Canonical 10 bilateral somatotopic cuticular mechanosensory bristle sites
BRISTLE_SITES_10: tuple[str, ...] = (
    "eye_head_L", "eye_head_R",
    "antenna_L", "antenna_R",
    "notum_L", "notum_R",
    "wing_margin_L", "wing_margin_R",
    "abdomen_L", "abdomen_R",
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


@dataclass
class WorldRLConfig:
    """Biophysical parameters for `WorldAndNaturalRLPort` (v2.0)."""

    ambient_world_noise: bool = True
    # Nagel-Wilson / Gorur-Shandilya / Cao receptor-class kinetic olfaction
    orn_k_on: float = 0.025
    orn_k_off: float = 2.0
    orn_tau_bind_or_ms: float = 8.0
    orn_tau_bind_ir_ms: float = 22.0
    orn_tau_adapt_ms: float = 250.0
    orn_tau_rec_ms: float = 1800.0
    orn_tau_hp_ms: float = 35.0
    orn_g_exc_max_ns: float = 9.5
    # 20-sensillum transepithelial endolymph (V_TEP) ephaptic shunting (Su 2012; Zhang 2019)
    ephaptic_kappa_lymph: float = 0.42
    ephaptic_baseline_supp: float = 0.72

    # Filamentous turbulent odor plumes & bilateral inter-antennal delay (Demir 2020; Kadakia 2022)
    enable_turbulent_plume: bool = False
    plume_intermittency: float = 0.35
    plume_whiff_min_ms: float = 8.0
    plume_whiff_max_ms: float = 400.0
    plume_blank_min_ms: float = 15.0
    plume_blank_max_ms: float = 1600.0
    plume_pareto_alpha: float = 1.5
    plume_edge_tau_ms: float = 3.0
    antenna_spacing_mm: float = 0.30
    enable_bilateral_wind_delay: bool = True

    # 7-Population VP Thermo/Hygro (Budelli 2019; Alpert 2020; Marin 2020)
    vp_tau_fast_ms: float = 60.0
    vp_tau_slow_ms: float = 4000.0
    vp_k_dt_c_per_s: float = 0.06
    vp_g_exc_max_ns: float = 7.2

    # Somatotopic 6-leg SNta tactile & head/mouthpart bristles
    tactile_tau_adapt_ms: float = 40.0
    tactile_g_exc_max_ns: float = 7.5

    # 5-Organ 8-Chemical Gustation, Contact Pheromones & Sub-Saturating Modality-Partitioned RL
    grn_tau_rise_ms: float = 8.0
    grn_tau_decay_ms: float = 160.0
    sez_relay_tau_ms: float = 12.0
    grn_g_exc_max_ns: float = 11.0
    pheromone_g_exc_max_ns: float = 9.5
    noci_g_exc_max_ns: float = 11.5
    obp49a_bitter_supp: float = 3.2      # Jeong et al. (Neuron 2013) OBP49a peripheral bitter-on-sweet block
    acid_sweet_supp: float = 1.4
    water_osm_half_mOsm: float = 300.0   # Cameron et al. (Nature 2010) ppk28 osmotic inhibition
    # Sub-saturating ascending US relays (~2x g_Ld) — strictly diagnostic-only (off by default!)
    # so DANs are recruited organically via SEZ/VNC -> DAN CSR synapses.
    enable_diagnostic_direct_dan_us: bool = False
    dan_pam_sweet_stm_ns: float = 1.95
    dan_pam_water_ns: float = 1.85
    dan_ppl1_punish_ns: float = 2.05
    # Adult D. melanogaster acute noxious heat nociception (Tracey 2003; Neely 2011; 35 C is warm avoidance)
    heat_nociception_threshold_c: float = 40.0


class WorldAndNaturalRLPort:
    """Stereo `(2, 53)` olfaction + 20-sensillum ephaptics, 5-organ taste, 7-VP thermo/hygro & natural RL."""

    def __init__(
        self,
        *,
        ambient_world_noise: bool = True,
        cfg: WorldRLConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg if cfg is not None else WorldRLConfig(ambient_world_noise=bool(ambient_world_noise))
        self.seed = int(seed)

        self._spont_hz = np.array(
            [GLOM_SPONTANEOUS_HZ.get(g, 6.5) for g in CANONICAL_53_GLOMERULI],
            dtype=np.float64,
        )
        self._a0 = np.clip(self._spont_hz / 165.0, 0.01, 0.20)  # (53,)
        self._eps0 = np.log((1.0 - self._a0) / self._a0)        # (53,)

        # Receptor-class vectors (1, 53): Or/Orco vs Ir8a/Ir25a vs Gr21a/Gr63a (V)
        is_ir = np.array([g in IR_TONIC_GLOMERULI for g in CANONICAL_53_GLOMERULI], dtype=bool)
        is_v = np.array([g == "V" for g in CANONICAL_53_GLOMERULI], dtype=bool)
        self._m_orco_vec = (~(is_ir | is_v)).astype(np.float64)[None, :]  # 38 Or/Orco glomeruli sensitize via PKC-S289!
        tau_bind = np.where(is_ir, self.cfg.orn_tau_bind_ir_ms, self.cfg.orn_tau_bind_or_ms)
        self._a_bind_vec = (-np.expm1(-1.0 / np.maximum(tau_bind, 1.0)))[None, :]
        self._wf_alpha_vec = np.where(is_ir, 0.08, np.where(is_v, 0.25, 1.00))[None, :]
        self._hp_beta_vec = np.where(is_ir, 0.40, np.where(is_v, 0.85, 2.80))[None, :]

        self._engine_cache_id: int | None = None
        self._orn_lr_indices: list[list[np.ndarray]] = [
            [np.zeros(0, dtype=np.int64) for _ in range(53)],
            [np.zeros(0, dtype=np.int64) for _ in range(53)],
        ]
        self._orn_lr_gain: np.ndarray = np.ones((2, 53), dtype=np.float64)
        self._orn_flat_idx_gpu: torch.Tensor | None = None
        self._orn_flat_slot_gpu: torch.Tensor | None = None
        self._orn_slot_counts: np.ndarray = np.zeros(106, dtype=np.int64)
        self._world_all_idx_gpu: torch.Tensor | None = None
        self._world_all_slot_gpu: torch.Tensor | None = None
        self._world_g_buf_cpu: np.ndarray = np.zeros(160, dtype=np.float32)
        self._world_g_buf_gpu: torch.Tensor | None = None
        self._world_slot_map: dict[str, int] = {}
        self._leg_tactile_sn: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(6)]
        self._leg_grn_sn: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(6)]
        self._leg_grn_sweet: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(6)]
        self._leg_grn_bitter: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(6)]
        self.last_tarsal_sweet_6: np.ndarray = np.zeros(6, dtype=np.float32)
        self.last_tarsal_bitter_6: np.ndarray = np.zeros(6, dtype=np.float32)
        self._bristle_site_indices: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(10)]
        self._bindings: dict[str, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed + 303)
        # Demir (2020) semi-Markov turbulent filament state & 16 ms bilateral delay ring buffer
        self._plume_timer_ms: float = 0.0
        self._plume_in_whiff: bool = False
        self._plume_amp: float = 1.0
        self._plume_env: float = 0.0
        self._odor_ring_pos = np.zeros((16, 53), dtype=np.float64)
        self._odor_ring_neg = np.zeros((16, 53), dtype=np.float64)
        self._odor_ring_ptr: int = 0
        self.last_bilateral_odor_delay_ms: float = 0.0
        self._last_ant_angles_rad = np.zeros(2, dtype=np.float64)
        self.last_d_ant_eff_mm: float = float(self.cfg.antenna_spacing_mm)
        self.last_eta_olf_lr = np.ones(2, dtype=np.float64)

        # Bilateral `(2, 53)` `[Left, Right]` receptor, Orco PKC-S289 sensitization & Weber-Fechner states
        self._r_star = np.stack([self._a0, self._a0], axis=0).copy()
        self._orn_eps_ca = np.zeros((2, 53), dtype=np.float64)
        self._p_orco = np.zeros((2, 53), dtype=np.float64)
        self._orn_eps = np.stack([self._eps0, self._eps0], axis=0).copy()
        self._orn_a_bar = np.stack([self._a0, self._a0], axis=0).copy()
        self._nompc_labellar_adapt = 0.0
        self.last_nompc_hard_inh = 0.0
        self.last_v_tep_lr = np.ones((2, 53), dtype=np.float64)
        self.last_orn_g_lr = np.zeros((2, 53), dtype=np.float64)

        # Two-filter phasic-tonic thermal (arista + sacculus wet-bulb) & humidity derivatives
        self._temp_prev: float | None = None
        self._dt_fast = 0.0
        self._dt_adapt = 0.0
        self._temp_sac_prev: float | None = None
        self._dt_sac_fast = 0.0
        self._dt_sac_adapt = 0.0
        self._rh_prev: float | None = None
        self._drh_fast = 0.0
        self._drh_adapt = 0.0

        # 6-leg somatotopic tactile adaptation state & 10-site NOMPC bristle habituation state
        self._tactile_adapt = np.zeros(6, dtype=np.float64)
        self.last_tarsal_sweet_6 = np.zeros(6, dtype=np.float32)
        self.last_tarsal_bitter_6 = np.zeros(6, dtype=np.float32)
        self._bm_adapt_10 = np.zeros(10, dtype=np.float64)
        self._bm_hab_10 = np.ones(10, dtype=np.float64)
        self._bm_prev_10 = np.zeros(10, dtype=np.float64)
        self.last_bristle_drive_10 = np.zeros(10, dtype=np.float64)

        # 8-chemical & contact-pheromone kinetic envelopes
        self._sweet_state = 0.0
        self._water_state = 0.0
        self._bitter_state = 0.0
        self._low_salt_state = 0.0
        self._high_salt_state = 0.0
        self._amino_state = 0.0
        self._fatty_state = 0.0
        self._sour_state = 0.0
        self._carb_state = 0.0
        self._pher_f_state = 0.0
        self._pher_m_state = 0.0
        self._noci_state = 0.0

        self._us_sweet_stm = 0.0
        self._us_water_stm = 0.0
        self._us_punish = 0.0

    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        """Serialize complete olfaction, plume, delay ring, thermo/hygro, gustation, and PCG64 RNG state (`allow_pickle=False`)."""
        return {
            "rng_pcg64": _pack_pcg64(self._rng),
            "plume_state": np.array(
                [
                    float(self._plume_timer_ms),
                    1.0 if self._plume_in_whiff else 0.0,
                    float(self._plume_amp),
                    float(self._plume_env),
                    float(self.last_bilateral_odor_delay_ms),
                ],
                dtype=np.float64,
            ),
            "odor_ring_pos": self._odor_ring_pos.copy(),
            "odor_ring_neg": self._odor_ring_neg.copy(),
            "odor_ring_ptr": np.array([int(self._odor_ring_ptr)], dtype=np.int64),
            "last_ant_angles_rad": self._last_ant_angles_rad.copy(),
            "r_star": self._r_star.copy(),
            "orn_eps_ca": self._orn_eps_ca.copy(),
            "p_orco": self._p_orco.copy(),
            "orn_eps": self._orn_eps.copy(),
            "orn_a_bar": self._orn_a_bar.copy(),
            "last_v_tep_lr": self.last_v_tep_lr.copy(),
            "last_orn_g_lr": self.last_orn_g_lr.copy(),
            "nompc_state": np.array([float(self._nompc_labellar_adapt), float(self.last_nompc_hard_inh)], dtype=np.float64),
            "thermo_prev_valid": np.array(
                [
                    1 if self._temp_prev is not None else 0,
                    1 if self._rh_prev is not None else 0,
                    1 if self._temp_sac_prev is not None else 0,
                ],
                dtype=np.int8,
            ),
            "thermo_state": np.array(
                [
                    0.0 if self._temp_prev is None else float(self._temp_prev),
                    float(self._dt_fast),
                    float(self._dt_adapt),
                    0.0 if self._rh_prev is None else float(self._rh_prev),
                    float(self._drh_fast),
                    float(self._drh_adapt),
                    0.0 if self._temp_sac_prev is None else float(self._temp_sac_prev),
                    float(self._dt_sac_fast),
                    float(self._dt_sac_adapt),
                ],
                dtype=np.float64,
            ),
            "tactile_adapt": self._tactile_adapt.copy(),
            "bm_adapt_10": self._bm_adapt_10.copy(),
            "bm_hab_10": self._bm_hab_10.copy(),
            "bm_prev_10": self._bm_prev_10.copy(),
            "bm_last_drive_10": self.last_bristle_drive_10.copy(),
            "gust_us_state": np.array(
                [
                    self._sweet_state, self._water_state, self._bitter_state,
                    self._low_salt_state, self._high_salt_state, self._amino_state,
                    self._fatty_state, self._sour_state, self._carb_state,
                    self._pher_f_state, self._pher_m_state, self._noci_state,
                    self._us_sweet_stm, self._us_water_stm, self._us_punish,
                ],
                dtype=np.float64,
            ),
        }

    def load_state_dict_numpy(self, d: Mapping[str, np.ndarray]) -> None:
        """Restore complete world & natural RL state from pickle-free NumPy arrays with exact `0.0` drift."""
        if "rng_pcg64" in d:
            _unpack_pcg64(self._rng, d["rng_pcg64"])
        if "plume_state" in d:
            ps = np.asarray(d["plume_state"], dtype=np.float64).reshape(-1)
            if ps.size >= 4:
                self._plume_timer_ms = float(ps[0])
                self._plume_in_whiff = bool(ps[1] >= 0.5)
                self._plume_amp = float(ps[2])
                self._plume_env = float(ps[3])
            if ps.size >= 5:
                self.last_bilateral_odor_delay_ms = float(ps[4])
        if "odor_ring_pos" in d:
            self._odor_ring_pos = np.asarray(d["odor_ring_pos"], dtype=np.float64).reshape(16, 53).copy()
        if "odor_ring_neg" in d:
            self._odor_ring_neg = np.asarray(d["odor_ring_neg"], dtype=np.float64).reshape(16, 53).copy()
        if "odor_ring_ptr" in d:
            self._odor_ring_ptr = int(np.asarray(d["odor_ring_ptr"], dtype=np.int64).reshape(-1)[0]) & 15
        if "last_ant_angles_rad" in d:
            self._last_ant_angles_rad = np.asarray(d["last_ant_angles_rad"], dtype=np.float64).reshape(2).copy()
        else:
            self._last_ant_angles_rad = np.zeros(2, dtype=np.float64)
        self.last_d_ant_eff_mm = self._effective_antenna_spacing_mm(
            float(self._last_ant_angles_rad[0]), float(self._last_ant_angles_rad[1])
        )
        self.last_eta_olf_lr = np.ones(2, dtype=np.float64)
        for attr, key in (
            ("_r_star", "r_star"),
            ("_orn_eps_ca", "orn_eps_ca"),
            ("_p_orco", "p_orco"),
            ("_orn_eps", "orn_eps"),
            ("_orn_a_bar", "orn_a_bar"),
            ("last_v_tep_lr", "last_v_tep_lr"),
            ("last_orn_g_lr", "last_orn_g_lr"),
        ):
            if key in d:
                setattr(self, attr, np.asarray(d[key], dtype=np.float64).reshape(2, 53).copy())
        if "nompc_state" in d:
            ns = np.asarray(d["nompc_state"], dtype=np.float64).reshape(-1)
            if ns.size >= 2:
                self._nompc_labellar_adapt = float(ns[0])
                self.last_nompc_hard_inh = float(ns[1])
        if "thermo_state" in d:
            ts = np.asarray(d["thermo_state"], dtype=np.float64).reshape(-1)
            tv = np.asarray(d["thermo_prev_valid"], dtype=np.int8).reshape(-1) if "thermo_prev_valid" in d else np.zeros(3, dtype=np.int8)
            if ts.size >= 6:
                self._temp_prev = float(ts[0]) if (tv.size >= 1 and int(tv[0]) != 0) else None
                self._dt_fast = float(ts[1])
                self._dt_adapt = float(ts[2])
                self._rh_prev = float(ts[3]) if (tv.size >= 2 and int(tv[1]) != 0) else None
                self._drh_fast = float(ts[4])
                self._drh_adapt = float(ts[5])
            if ts.size >= 9:
                self._temp_sac_prev = float(ts[6]) if (tv.size >= 3 and int(tv[2]) != 0) else None
                self._dt_sac_fast = float(ts[7])
                self._dt_sac_adapt = float(ts[8])
        if "tactile_adapt" in d:
            self._tactile_adapt = np.asarray(d["tactile_adapt"], dtype=np.float64).reshape(6).copy()
        if "bm_adapt_10" in d:
            self._bm_adapt_10 = np.asarray(d["bm_adapt_10"], dtype=np.float64).reshape(10).copy()
        else:
            self._bm_adapt_10 = np.zeros(10, dtype=np.float64)
        if "bm_hab_10" in d:
            self._bm_hab_10 = np.asarray(d["bm_hab_10"], dtype=np.float64).reshape(10).copy()
        else:
            self._bm_hab_10 = np.ones(10, dtype=np.float64)
        if "bm_prev_10" in d:
            self._bm_prev_10 = np.asarray(d["bm_prev_10"], dtype=np.float64).reshape(10).copy()
        else:
            self._bm_prev_10 = np.zeros(10, dtype=np.float64)
        if "bm_last_drive_10" in d:
            self.last_bristle_drive_10 = np.asarray(d["bm_last_drive_10"], dtype=np.float64).reshape(10).copy()
        else:
            self.last_bristle_drive_10 = np.zeros(10, dtype=np.float64)
        if "gust_us_state" in d:
            gs = np.asarray(d["gust_us_state"], dtype=np.float64).reshape(-1)
            if gs.size >= 15:
                (
                    self._sweet_state, self._water_state, self._bitter_state,
                    self._low_salt_state, self._high_salt_state, self._amino_state,
                    self._fatty_state, self._sour_state, self._carb_state,
                    self._pher_f_state, self._pher_m_state, self._noci_state,
                    self._us_sweet_stm, self._us_water_stm, self._us_punish,
                ) = (float(gs[i]) for i in range(15))

    state_dict = state_dict_numpy
    load_state_dict = load_state_dict_numpy

    def _resolve_first_nonempty(self, engine: Any, queries: Sequence[str], side: str | None = None) -> np.ndarray:
        for q in queries:
            idx = np.asarray(engine.resolve_indices(q, side=side), dtype=np.int64)
            if len(idx) > 0:
                return idx
        return np.zeros(0, dtype=np.int64)

    def _resolve_union(self, engine: Any, queries: Sequence[str], side: str | None = None) -> np.ndarray:
        parts: list[np.ndarray] = []
        for q in queries:
            try:
                res = engine.resolve_indices(q, side=side)
            except TypeError:
                try:
                    res = engine.resolve_indices(q)
                except Exception:
                    continue
            except Exception:
                continue
            arr = np.asarray(res, dtype=np.int64).reshape(-1)
            if arr.size > 0:
                parts.append(arr)
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)

    def _ensure_engine_bindings(self, engine: Any) -> None:
        eid = id(engine)
        if self._engine_cache_id == eid:
            return
        self._engine_cache_id = eid

        # 1. Bilateral `(2, 53)` `[Left, Right]` ORN bindings + L/R truncation count compensation
        self._orn_lr_indices = [
            [np.zeros(0, dtype=np.int64) for _ in range(53)],
            [np.zeros(0, dtype=np.int64) for _ in range(53)],
        ]
        self._orn_lr_gain = np.ones((2, 53), dtype=np.float64)
        gmap = engine.get_orn_glomerulus_map() if hasattr(engine, "get_orn_glomerulus_map") else {}
        sides_arr = getattr(engine, "sides", None)
        mapped_count = 0

        if gmap:
            buckets_lr: list[list[list[np.ndarray]]] = [[[] for _ in range(53)], [[] for _ in range(53)]]
            for raw_name, arr in gmap.items():
                gis = _resolve_glom_indices(str(raw_name))
                idx = np.asarray(arr, dtype=np.int64)
                if not gis or len(idx) == 0:
                    continue
                for gi in gis:
                    if sides_arr is not None:
                        l_m = np.array([sides_arr[int(ii)] != "R" for ii in idx], dtype=bool)
                        if np.any(l_m):
                            buckets_lr[0][gi].append(idx[l_m])
                        if np.any(~l_m):
                            buckets_lr[1][gi].append(idx[~l_m])
                    else:
                        mid = max(1, len(idx) // 2)
                        buckets_lr[0][gi].append(idx[:mid])
                        buckets_lr[1][gi].append(idx[mid:])
                    mapped_count += len(idx)

            for gi in range(53):
                for s_i in (0, 1):
                    if buckets_lr[s_i][gi]:
                        self._orn_lr_indices[s_i][gi] = np.unique(np.concatenate(buckets_lr[s_i][gi]))
                nl = len(self._orn_lr_indices[0][gi])
                nr = len(self._orn_lr_indices[1][gi])
                if nl > 0 and nr > 0:
                    n_mean = 0.5 * (nl + nr)
                    self._orn_lr_gain[0, gi] = float(np.clip((n_mean / nl) ** 0.35, 0.75, 1.35))
                    self._orn_lr_gain[1, gi] = float(np.clip((n_mean / nr) ** 0.35, 0.75, 1.35))

        if mapped_count == 0:
            all_orn = np.asarray(engine.resolve_indices("ORN"), dtype=np.int64)
            if len(all_orn) > 0:
                for gi in range(53):
                    sub = all_orn[gi::53]
                    mid = len(sub) // 2
                    self._orn_lr_indices[0][gi] = sub[:mid]
                    self._orn_lr_indices[1][gi] = sub[mid:]

        # Precompute flat batched GPU ORN index & slot tables (1 H2D + 1 index_add_ vs 106 per-glom loops!)
        self._orn_flat_idx_gpu = None
        self._orn_flat_slot_gpu = None
        self._orn_slot_counts = np.zeros(106, dtype=np.int64)
        orn_idx_chunks: list[np.ndarray] = []
        orn_slot_chunks: list[np.ndarray] = []
        for s_i in (0, 1):
            for gi in range(53):
                slot = s_i * 53 + gi
                arr = self._orn_lr_indices[s_i][gi]
                n_arr = len(arr)
                self._orn_slot_counts[slot] = n_arr
                if n_arr > 0:
                    orn_idx_chunks.append(arr)
                    orn_slot_chunks.append(np.full(n_arr, slot, dtype=np.int64))
        ext_ge = getattr(engine, "_ext_ge", None)
        if orn_idx_chunks and isinstance(ext_ge, torch.Tensor):
            dev = ext_ge.device
            self._orn_flat_idx_gpu = torch.as_tensor(np.concatenate(orn_idx_chunks), dtype=torch.long, device=dev)
            self._orn_flat_slot_gpu = torch.as_tensor(np.concatenate(orn_slot_chunks), dtype=torch.long, device=dev)

        # 2. All 8 Distinct MaleCNS VP Thermo/Hygro Subpopulations (Marin et al. 2020)
        vp1d = self._resolve_first_nonempty(engine, ("HRN_VP1d",))
        vp1l = self._resolve_first_nonempty(engine, ("HRN_VP1l",))
        vp1m = self._resolve_first_nonempty(engine, ("TRN_VP1m", "VP1"))
        vp2 = self._resolve_first_nonempty(engine, ("TRN_VP2", "VP2"))
        vp3a = self._resolve_first_nonempty(engine, ("TRN_VP3a", "VP3"))
        vp3b = self._resolve_first_nonempty(engine, ("TRN_VP3b",))
        vp4 = self._resolve_first_nonempty(engine, ("HRN_VP4", "VP4"))
        vp5 = self._resolve_first_nonempty(engine, ("HRN_VP5", "VP5"))

        # 3. Strictly Somatotopic 6-Leg SNta Tactile (`tactile_ta`) & 10-Site Bilateral Mechanosensory Bristles
        self._leg_tactile_sn = [np.zeros(0, dtype=np.int64) for _ in range(6)]
        t3_bristle_lr = [np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)]
        if hasattr(engine, "get_leg_sn_channels"):
            sn_map = engine.get_leg_sn_channels()
            for l_i, lname in enumerate(LEG_NAMES_6):
                ch_dict = sn_map.get(lname, {})
                self._leg_tactile_sn[l_i] = np.asarray(ch_dict.get("tactile_ta", []), dtype=np.int64)
            t3_bristle_lr[0] = np.asarray(sn_map.get("T3_L", {}).get("bristle", []), dtype=np.int64)
            t3_bristle_lr[1] = np.asarray(sn_map.get("T3_R", {}).get("bristle", []), dtype=np.int64)

        tables_np = getattr(engine, "tables_np", None)
        sn_leg_id_arr = tables_np.get("sn_leg_id", None) if isinstance(tables_np, dict) else None

        bm_sites: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(10)]
        for s_i, sd in ((0, "L"), (1, "R")):
            # Eye / head mechanosensory bristles (automatic fallback when pruned in compact presets)
            eye_s = self._resolve_union(engine, ("BM_InOm", "BM_Vt_PoOc", "BM_vOcci_vPoOr", "BM_Vib"), side=sd)
            if eye_s.size == 0:
                eye_s = self._resolve_union(engine, ("BM_Taste",), side=sd)
            bm_sites[0 + s_i] = eye_s

            # Antennal grooming mechanosensory Johnston's Organ F-subgroup
            bm_sites[2 + s_i] = self._resolve_union(engine, ("JO-F",), side=sd)

            # Thorax / notum macrochaete bristles (non-leg SNta04/06/07/11/14/18; fallback T2 SNta + AN17A076 + DNg35)
            notum_s = self._resolve_union(engine, ("SNta04", "SNta06", "SNta07", "SNta11", "SNta14", "SNta18"), side=sd)
            if notum_s.size > 0 and sn_leg_id_arr is not None:
                valid_mask = (notum_s < len(sn_leg_id_arr)) & (sn_leg_id_arr[np.minimum(notum_s, len(sn_leg_id_arr) - 1)] == -1)
                non_leg = notum_s[valid_mask]
                if non_leg.size > 0:
                    notum_s = non_leg
            if notum_s.size == 0:
                t2_leg_idx = 1 if s_i == 0 else 3
                fb_parts = [p for p in (self._leg_tactile_sn[t2_leg_idx], self._resolve_union(engine, ("AN17A076",), side=sd)) if p.size > 0]
                notum_s = np.unique(np.concatenate(fb_parts)) if fb_parts else np.zeros(0, dtype=np.int64)
            bm_sites[4 + s_i] = notum_s

            # Wing-margin mechanosensory & gustatory-mechanosensory bristles (WG + SNpp16/19)
            bm_sites[6 + s_i] = self._resolve_union(engine, ("WG", "SNpp16", "SNpp19"), side=sd)

            # Abdomen mechanosensory bristles (SNxx03/04/14; fallback T3 bristle afferents only, never DNp13!)
            abd_s = self._resolve_union(engine, ("SNxx03", "SNxx04", "SNxx14"), side=sd)
            if abd_s.size == 0:
                abd_s = t3_bristle_lr[s_i] if t3_bristle_lr[s_i].size > 0 else np.zeros(0, dtype=np.int64)
            bm_sites[8 + s_i] = abd_s

        self._bristle_site_indices = bm_sites

        bm_eye_head_primary = self._resolve_union(engine, ("BM_InOm", "BM_Vt_PoOc", "BM_vOcci_vPoOr", "BM_Vib"))
        bm_eye_head = bm_eye_head_primary if bm_eye_head_primary.size > 0 else np.unique(np.concatenate([bm_sites[0], bm_sites[1]]))
        bm_notum = np.unique(np.concatenate([bm_sites[4], bm_sites[5]])) if (bm_sites[4].size + bm_sites[5].size) > 0 else np.zeros(0, dtype=np.int64)
        bm_wing_margin = np.unique(np.concatenate([bm_sites[6], bm_sites[7]])) if (bm_sites[6].size + bm_sites[7].size) > 0 else np.zeros(0, dtype=np.int64)
        bm_abdomen = np.unique(np.concatenate([bm_sites[8], bm_sites[9]])) if (bm_sites[8].size + bm_sites[9].size) > 0 else np.zeros(0, dtype=np.int64)
        bm_escape_dn = self._resolve_union(engine, ("DNp01", "DNp02", "DNp04", "DNp11"))

        groom_ant_q = (
            "DN_groom", "DNg62", "DNge078", "aDN1", "aDN2", "DNg11",
            "DNg12_a", "DNg12_b", "DNg12_c", "DNg12_d", "DNg12_e", "DNg12_f", "DNg12_g", "DNg12_h",
            "DNg12",
        )
        groom_post_dn_l = self._resolve_union(engine, ("DNp13", "DNb01", "DNg27"), side="L")
        groom_post_dn_r = self._resolve_union(engine, ("DNp13", "DNb01", "DNg27"), side="R")
        groom_post_dn_all = np.unique(np.concatenate([groom_post_dn_l, groom_post_dn_r])) if (groom_post_dn_l.size + groom_post_dn_r.size) > 0 else self._resolve_union(engine, ("DNp13", "DNb01", "DNg27"))
        groom_ant_dn_l = self._resolve_union(engine, groom_ant_q, side="L")
        groom_ant_dn_r = self._resolve_union(engine, groom_ant_q, side="R")
        if groom_post_dn_all.size > 0:
            groom_ant_dn_l = np.setdiff1d(groom_ant_dn_l, groom_post_dn_all, assume_unique=True)
            groom_ant_dn_r = np.setdiff1d(groom_ant_dn_r, groom_post_dn_all, assume_unique=True)
        groom_ant_dn_all = np.unique(np.concatenate([groom_ant_dn_l, groom_ant_dn_r])) if (groom_ant_dn_l.size + groom_ant_dn_r.size) > 0 else np.zeros(0, dtype=np.int64)
        groom_post_abd = self._resolve_union(engine, ("DNp13",))
        groom_post_wing = self._resolve_union(engine, ("DNb01", "DNg27"))

        bm_labellar_outer = np.unique(
            np.concatenate(
                [
                    np.asarray(engine.resolve_indices(q), dtype=np.int64)
                    for q in ("BM_Taste", "BM_Hau", "BM_MaPa")
                ]
            )
        )
        bm_peg_inner = np.unique(
            np.concatenate(
                [
                    np.asarray(engine.resolve_indices(q), dtype=np.int64)
                    for q in ("TPMN1", "TPMN2")
                ]
            )
        )
        bm_mouth_tex = np.unique(np.concatenate([bm_labellar_outer, bm_peg_inner]))
        bm_pharynx_flow = np.asarray(engine.resolve_indices("aPhM"), dtype=np.int64)

        # 4. 5-Organ Gustatory System (`Tastekin et al. Cell 2026`), Contact Pheromones & Nociceptors
        grn_sweet_lb1 = self._resolve_first_nonempty(engine, ("GRN_sweet", "LB1"))
        grn_water_lb3 = self._resolve_first_nonempty(engine, ("GRN_water", "LB3"))
        grn_bitter_lb2 = self._resolve_first_nonempty(engine, ("GRN_bitter", "LB2"))
        grn_yeast_lb4 = self._resolve_first_nonempty(engine, ("GRN_yeast_salt", "LB4"))
        tp_claw = np.asarray(engine.resolve_indices("claw_tpGRN"), dtype=np.int64)
        tp_dorsal = np.asarray(engine.resolve_indices("dorsal_tpGRN"), dtype=np.int64)
        grn_phg = self._resolve_first_nonempty(engine, ("PhG",))
        grn_wing = self._resolve_first_nonempty(engine, ("WG",))
        grn_lgag_l = self._resolve_first_nonempty(engine, ("LgAG",), side="left")
        grn_lgag_r = self._resolve_first_nonempty(engine, ("LgAG",), side="right")
        grn_lglg_l = self._resolve_first_nonempty(engine, ("LgLG",), side="left")
        grn_lglg_r = self._resolve_first_nonempty(engine, ("LgLG",), side="right")

        # Partition ascending tarsal GRNs (LgAG) & local gustatory neurons (LgLG) into sweet (appetitive)
        # vs bitter (aversive) pools by subtype / 3-hop MaleCNS projection polarity toward PAM_app vs PPL1+PAM12.
        def _split_leg_grn_valence(lgag_arr: np.ndarray, lglg_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if len(lgag_arr) == 0 and len(lglg_arr) == 0:
                empty = np.zeros(0, dtype=np.int64)
                return empty, empty
            cts_e = getattr(engine, "cell_types", None)
            sw_list: list[int] = []
            bt_list: list[int] = []
            pol_map: dict[int, float] = {}
            tbl_e = getattr(engine, "tables_np", None)
            if isinstance(tbl_e, Mapping) and "w_tri_indptr" in tbl_e and len(lgag_arr) > 0:
                try:
                    import scipy.sparse as _sp

                    n_e = int(engine.num_neurons)
                    indptr_e = np.asarray(tbl_e["w_tri_indptr"], dtype=np.int64)
                    indices_e = np.asarray(tbl_e["w_tri_indices"], dtype=np.int64)
                    data_e = np.abs(np.asarray(tbl_e["w_tri_data"], dtype=np.float32))
                    exc_end = int(indptr_e[n_e])
                    a_exc = _sp.csr_matrix(
                        (data_e[:exc_end], indices_e[:exc_end] % n_e, indptr_e[: n_e + 1]),
                        shape=(n_e, n_e),
                        dtype=np.float32,
                    )
                    row_s = np.asarray(a_exc.sum(axis=1), dtype=np.float32).ravel()
                    inv_r = np.where(row_s > 1e-6, 1.0 / np.maximum(row_s, 1e-6), 0.0).astype(np.float32)
                    p_fwd = (_sp.diags(inv_r, format="csr") @ a_exc).T.tocsr()
                    pam_all_e = np.asarray(engine.resolve_indices("PAM"), dtype=np.int64)
                    ppl1_e = np.asarray(engine.resolve_indices("PPL1"), dtype=np.int64)
                    if cts_e is not None and len(pam_all_e) > 0:
                        pam12_e = np.array([int(i) for i in pam_all_e if str(cts_e[int(i)]).startswith("PAM12")], dtype=np.int64)
                        pam_app_e = np.array([int(i) for i in pam_all_e if not str(cts_e[int(i)]).startswith("PAM12")], dtype=np.int64)
                    else:
                        pam12_e = np.zeros(0, dtype=np.int64)
                        pam_app_e = pam_all_e
                    avd_e = np.unique(np.concatenate([ppl1_e, pam12_e])) if (len(ppl1_e) + len(pam12_e)) > 0 else np.zeros(0, dtype=np.int64)
                    v_app = np.zeros(n_e, dtype=np.float32)
                    v_avd = np.zeros(n_e, dtype=np.float32)
                    if len(pam_app_e) > 0:
                        v_app[pam_app_e] = 1.0 / float(len(pam_app_e))
                    if len(avd_e) > 0:
                        v_avd[avd_e] = 1.0 / float(len(avd_e))
                    # Backward influence (P_fwd @ v gives pre score reaching app vs avd targets)
                    s_app = p_fwd @ v_app
                    s_app = s_app + 0.35 * (p_fwd @ s_app) + 0.12 * (p_fwd @ (p_fwd @ s_app))
                    s_avd = p_fwd @ v_avd
                    s_avd = s_avd + 0.35 * (p_fwd @ s_avd) + 0.12 * (p_fwd @ (p_fwd @ s_avd))
                    for gi in lgag_arr.tolist():
                        pol_map[int(gi)] = float(s_app[int(gi)] - s_avd[int(gi)])
                except Exception:
                    pol_map = {}

            for gi in lgag_arr.tolist():
                pol = pol_map.get(int(gi), 0.0)
                if pol > 1e-7:
                    sw_list.append(int(gi))
                elif pol < -1e-7:
                    bt_list.append(int(gi))
            # Minimum-pool top-polarity guard so neither sweet nor bitter LgAG pool is starved
            if len(lgag_arr) >= 6:
                k_min = max(3, len(lgag_arr) // 3)
                if len(sw_list) < k_min or len(bt_list) < k_min:
                    ordered = sorted(lgag_arr.tolist(), key=lambda g: pol_map.get(int(g), 0.0), reverse=True)
                    sw_set = set(sw_list)
                    bt_set = set(bt_list)
                    for gi in ordered:
                        if len(sw_list) >= k_min:
                            break
                        if int(gi) not in sw_set and int(gi) not in bt_set:
                            sw_list.append(int(gi))
                            sw_set.add(int(gi))
                    for gi in reversed(ordered):
                        if len(bt_list) >= k_min:
                            break
                        if int(gi) not in bt_set and int(gi) not in sw_set:
                            bt_list.append(int(gi))
                            bt_set.add(int(gi))
            # Assign unpolarized LgAG subtypes cleanly without overlapping sweet & bitter pools
            unpol = [int(gi) for gi in lgag_arr.tolist() if int(gi) not in sw_list and int(gi) not in bt_list]
            for k_u, gi in enumerate(unpol):
                if k_u % 2 == 0:
                    sw_list.append(gi)
                else:
                    bt_list.append(gi)
            # Supplement bitter/defensive tarsal pool with ipsilateral local LgLG gustatory neurons
            if len(lglg_arr) > 0:
                bt_list.extend(int(x) for x in lglg_arr.tolist())
            if not sw_list and len(lgag_arr) > 0:
                sw_list = [int(x) for x in lgag_arr.tolist()]
            if not bt_list and len(lglg_arr) > 0:
                bt_list = [int(x) for x in lglg_arr.tolist()]
            sw_arr = np.unique(np.asarray(sw_list, dtype=np.int64))
            bt_arr = np.unique(np.asarray(bt_list, dtype=np.int64))
            if sw_arr.size > 0 and bt_arr.size > 0:
                bt_arr = np.setdiff1d(bt_arr, sw_arr, assume_unique=True)
            return sw_arr, bt_arr

        grn_sw_l, grn_bt_l = _split_leg_grn_valence(grn_lgag_l, grn_lglg_l)
        grn_sw_r, grn_bt_r = _split_leg_grn_valence(grn_lgag_r, grn_lglg_r)

        def _stride3(arr: np.ndarray, offset: int) -> np.ndarray:
            if len(arr) >= 3:
                return arr[offset::3]
            return arr

        self._leg_grn_sweet = [
            _stride3(grn_sw_l, 0),  # T1_L
            _stride3(grn_sw_l, 1),  # T2_L
            _stride3(grn_sw_r, 0),  # T1_R
            _stride3(grn_sw_r, 1),  # T2_R
            _stride3(grn_sw_l, 2),  # T3_L
            _stride3(grn_sw_r, 2),  # T3_R
        ]
        self._leg_grn_bitter = [
            _stride3(grn_bt_l, 0),  # T1_L
            _stride3(grn_bt_l, 1),  # T2_L
            _stride3(grn_bt_r, 0),  # T1_R
            _stride3(grn_bt_r, 1),  # T2_R
            _stride3(grn_bt_l, 2),  # T3_L
            _stride3(grn_bt_r, 2),  # T3_R
        ]
        # Legacy combined view
        self._leg_grn_sn = [
            np.unique(np.concatenate([self._leg_grn_sweet[i], self._leg_grn_bitter[i]]))
            if (len(self._leg_grn_sweet[i]) + len(self._leg_grn_bitter[i])) > 0
            else np.zeros(0, dtype=np.int64)
            for i in range(6)
        ]

        pheromone_f = self._resolve_first_nonempty(engine, ("pheromone_F",))
        pheromone_m = self._resolve_first_nonempty(engine, ("pheromone_M",))
        nociceptor = self._resolve_first_nonempty(engine, ("nociceptor",))

        # 5. Modality-Partitioned Sub-Saturating Reward (`PAM`) & Punishment (`PPL1`) Subtypes
        #    (Excludes PAM11 alpha1 caloric LTM and PAM12/PAM-g3 sugar-suppressed/aversive per Yamagata 2016!)
        pam_sweet_parts = [
            np.asarray(engine.resolve_indices(q), dtype=np.int64)
            for q in ("PAM01", "PAM02", "PAM06", "PAM08", "PAM10", "PAM13", "PAM14", "PAM15")
        ]
        pam_sweet_stm = np.unique(np.concatenate(pam_sweet_parts)) if pam_sweet_parts else np.zeros(0, dtype=np.int64)
        if len(pam_sweet_stm) == 0:
            pam_all = self._resolve_first_nonempty(engine, ("PAM",))
            excl_set = set(int(x) for x in engine.resolve_indices("PAM11")) | set(int(x) for x in engine.resolve_indices("PAM12"))
            pam_sweet_stm = np.array([int(x) for x in pam_all if int(x) not in excl_set], dtype=np.int64)

        # Include PAM08 (PAM-g4) in water reward cluster (Lin et al. 2014)
        pam_water_parts = [
            np.asarray(engine.resolve_indices(q), dtype=np.int64)
            for q in ("PAM03", "PAM04", "PAM05", "PAM08")
        ]
        pam_water = np.unique(np.concatenate(pam_water_parts)) if pam_water_parts else np.zeros(0, dtype=np.int64)
        if len(pam_water) == 0:
            pam_water = pam_sweet_stm

        oa_vuma = self._resolve_first_nonempty(engine, ("OA-VUMa",))
        ppl1_punish = self._resolve_first_nonempty(engine, ("PPL1",))

        self._bindings = {
            "vp1d": vp1d, "vp1l": vp1l, "vp1m": vp1m, "vp2": vp2,
            "vp3a": vp3a, "vp3b": vp3b, "vp4": vp4, "vp5": vp5,
            "bm_eye_head": bm_eye_head, "bm_mouth_tex": bm_mouth_tex,
            "bm_notum": bm_notum, "bm_wing_margin": bm_wing_margin,
            "bm_abdomen": bm_abdomen, "bm_escape_dn": bm_escape_dn,
            "groom_ant_dn_l": groom_ant_dn_l, "groom_ant_dn_r": groom_ant_dn_r,
            "groom_ant_dn_all": groom_ant_dn_all,
            "groom_post_dn_l": groom_post_dn_l, "groom_post_dn_r": groom_post_dn_r,
            "groom_post_abd": groom_post_abd, "groom_post_wing": groom_post_wing,
            "bm_labellar_outer": bm_labellar_outer, "bm_peg_inner": bm_peg_inner,
            "bm_pharynx_flow": bm_pharynx_flow,
            "grn_sweet_lb1": grn_sweet_lb1, "grn_water_lb3": grn_water_lb3,
            "grn_bitter_lb2": grn_bitter_lb2, "grn_yeast_lb4": grn_yeast_lb4,
            "tp_claw": tp_claw, "tp_dorsal": tp_dorsal,
            "grn_phg": grn_phg, "grn_wing": grn_wing,
            "grn_lgag_l": grn_sw_l, "grn_lgag_r": grn_sw_r,
            "grn_lglg_l": grn_bt_l, "grn_lglg_r": grn_bt_r,
            "pheromone_f": pheromone_f, "pheromone_m": pheromone_m,
            "nociceptor": nociceptor,
            "oa_vuma": oa_vuma,
            "pam_sweet_stm": pam_sweet_stm,
            "pam_water": pam_water,
            "ppl1_punish": ppl1_punish,
        }
        # Precompile single 160-slot batched GPU scatter table (106 ORNs + 54 non-olfactory sensory channels)
        # -> 1 H2D copy + 1 index_select + 1 add_external_conductance per 1 ms instead of ~20 separate calls!
        self._world_all_idx_gpu = None
        self._world_all_slot_gpu = None
        self._world_g_buf_gpu = None
        self._world_slot_map = {}
        ext_ge = getattr(engine, "_ext_ge", None)
        if isinstance(ext_ge, torch.Tensor) and ext_ge.device.type == "cuda":
            dev = ext_ge.device
            all_idx: list[np.ndarray] = []
            all_slot: list[np.ndarray] = []
            if orn_idx_chunks:
                all_idx.extend(orn_idx_chunks)
                all_slot.extend(orn_slot_chunks)
            abd_sn = (
                np.setdiff1d(bm_abdomen, groom_post_abd, assume_unique=True)
                if groom_post_abd.size > 0 and bm_abdomen.size > 0
                else bm_abdomen
            )
            wing_bm = (
                np.setdiff1d(bm_wing_margin, grn_wing, assume_unique=True)
                if grn_wing.size > 0 and bm_wing_margin.size > 0
                else bm_wing_margin
            )
            slot_entries: list[tuple[str, np.ndarray]] = [
                ("vp1d", vp1d), ("vp1l", vp1l), ("vp1m", vp1m), ("vp2", vp2),
                ("vp3a", vp3a), ("vp3b", vp3b), ("vp4", vp4), ("vp5", vp5),
                ("tac_0", self._leg_tactile_sn[0]), ("tac_1", self._leg_tactile_sn[1]),
                ("tac_2", self._leg_tactile_sn[2]), ("tac_3", self._leg_tactile_sn[3]),
                ("tac_4", self._leg_tactile_sn[4]), ("tac_5", self._leg_tactile_sn[5]),
                ("bm_0", bm_sites[0]), ("bm_1", bm_sites[1]), ("bm_2", bm_sites[2]), ("bm_3", bm_sites[3]),
                ("bm_4", bm_sites[4]), ("bm_5", bm_sites[5]), ("bm_6", bm_sites[6]), ("bm_7", bm_sites[7]),
                ("bm_8", bm_sites[8]), ("bm_9", bm_sites[9]),
                ("dust_head", bm_eye_head), ("dust_abd", abd_sn), ("dust_notum", bm_notum), ("dust_wing", wing_bm),
                ("lgrn_sw_0", self._leg_grn_sweet[0]), ("lgrn_sw_1", self._leg_grn_sweet[1]),
                ("lgrn_sw_2", self._leg_grn_sweet[2]), ("lgrn_sw_3", self._leg_grn_sweet[3]),
                ("lgrn_sw_4", self._leg_grn_sweet[4]), ("lgrn_sw_5", self._leg_grn_sweet[5]),
                ("lgrn_bt_0", self._leg_grn_bitter[0]), ("lgrn_bt_1", self._leg_grn_bitter[1]),
                ("lgrn_bt_2", self._leg_grn_bitter[2]), ("lgrn_bt_3", self._leg_grn_bitter[3]),
                ("lgrn_bt_4", self._leg_grn_bitter[4]), ("lgrn_bt_5", self._leg_grn_bitter[5]),
                ("lgag_l", grn_sw_l), ("lgag_r", grn_sw_r),
                ("lglg_l", grn_bt_l), ("lglg_r", grn_bt_r),
                ("bm_labellar_outer", bm_labellar_outer), ("bm_peg_inner", bm_peg_inner),
                ("grn_sweet_lb1", grn_sweet_lb1), ("grn_water_lb3", grn_water_lb3),
                ("grn_bitter_lb2", grn_bitter_lb2), ("grn_yeast_lb4", grn_yeast_lb4),
                ("tp_claw", tp_claw), ("tp_dorsal", tp_dorsal),
                ("grn_phg", grn_phg), ("bm_pharynx_flow", bm_pharynx_flow), ("grn_wing", grn_wing),
                ("pheromone_f", pheromone_f), ("pheromone_m", pheromone_m), ("nociceptor", nociceptor),
                ("oa_vuma", oa_vuma), ("pam_sweet_stm", pam_sweet_stm),
                ("pam_water", pam_water), ("ppl1_punish", ppl1_punish),
            ]
            slot_id = 106
            for s_name, s_arr in slot_entries:
                self._world_slot_map[s_name] = slot_id
                arr_i = np.asarray(s_arr, dtype=np.int64)
                if arr_i.size > 0:
                    all_idx.append(arr_i)
                    all_slot.append(np.full(arr_i.size, slot_id, dtype=np.int64))
                slot_id += 1
            self._world_g_buf_cpu_t = torch.zeros(slot_id, dtype=torch.float32, pin_memory=(dev.type == "cuda"))
            self._world_g_buf_cpu = self._world_g_buf_cpu_t.numpy()
            self._world_g_buf_gpu = torch.zeros(slot_id, dtype=torch.float32, device=dev)
            if all_idx:
                self._world_all_idx_gpu = torch.as_tensor(np.concatenate(all_idx), dtype=torch.long, device=dev)
                self._world_all_slot_gpu = torch.as_tensor(np.concatenate(all_slot), dtype=torch.long, device=dev)

    def _parse_single_side_odor(self, spec: Any, s_pos_1d: np.ndarray, s_neg_1d: np.ndarray) -> None:
        if spec is None:
            return
        if isinstance(spec, Mapping):
            for key, raw_val in spec.items():
                val = float(raw_val)
                if not math.isfinite(val) or val == 0.0:
                    continue
                k_str = str(key).strip()
                prof = BIOLOGICAL_ODOR_PROFILES.get(k_str) or _ODOR_PROFILE_LOWER.get(k_str.lower())
                if prof is not None:
                    conc = max(0.0, val)
                    for gname, aff in prof.items():
                        for gi in _resolve_glom_indices(gname):
                            if aff >= 0.0:
                                s_pos_1d[gi] += conc * aff
                            else:
                                s_neg_1d[gi] += conc * (-aff)
                    continue
                for gi in _resolve_glom_indices(k_str):
                    if val >= 0.0:
                        s_pos_1d[gi] += val
                    else:
                        s_neg_1d[gi] += -val
        else:
            arr = np.nan_to_num(np.asarray(spec, dtype=np.float64).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0)
            if len(arr) == 51:
                # Backward-compatible 51-glomerulus ordering (slot 48 = VM6 -> VM6l/m/v)
                for idx51, gname in enumerate(CANONICAL_51_GLOMERULI):
                    v = float(arr[idx51])
                    for gi in _resolve_glom_indices(gname):
                        if v >= 0.0:
                            s_pos_1d[gi] += v
                        else:
                            s_neg_1d[gi] += -v
            else:
                n = min(len(arr), 53)
                s_pos_1d[:n] += np.maximum(0.0, arr[:n])
                s_neg_1d[:n] += np.maximum(0.0, -arr[:n])

    def _sample_bounded_pareto_ms(self, t_min: float, t_max: float, alpha: float) -> float:
        """Draw a heavy-tailed Demir (2020) tempered-Pareto duration in `[t_min, t_max]` (ms)."""
        a = max(1.0, float(t_min))
        b = max(a + 1.0, float(t_max))
        al = max(1.05, float(alpha))
        u = float(self._rng.uniform(0.0, 1.0))
        om = 1.0 - al
        a_om = a ** om
        b_om = b ** om
        val = (a_om - u * (a_om - b_om)) ** (1.0 / om)
        return float(min(b, max(a, val)))

    @staticmethod
    def _bounded_pareto_mean(t_min: float, t_max: float, alpha: float) -> float:
        a = max(1.0, float(t_min))
        b = max(a + 1.0, float(t_max))
        al = max(1.05, float(alpha))
        if abs(al - 2.0) < 1e-4:
            return math.log(b / a) / max((1.0 / a) - (1.0 / b), 1e-12)
        num = (al - 1.0) * ((b ** (2.0 - al)) - (a ** (2.0 - al)))
        den = (2.0 - al) * ((a ** (1.0 - al)) - (b ** (1.0 - al)))
        return float(num / max(den, 1e-12))

    def _step_turbulent_plume_1ms(self, intermittency: float) -> float:
        """Advance Demir (2020) semi-Markov whiff/blank filament state machine by 1 ms; return envelope."""
        c = self.cfg
        chi = float(np.clip(intermittency, 0.02, 0.98))
        alpha = max(1.05, float(c.plume_pareto_alpha))
        if self._plume_timer_ms <= 0.0:
            self._plume_in_whiff = not self._plume_in_whiff
            if self._plume_in_whiff:
                self._plume_timer_ms = self._sample_bounded_pareto_ms(c.plume_whiff_min_ms, c.plume_whiff_max_ms, alpha)
                self._plume_amp = float(np.clip(math.exp(float(self._rng.normal(-0.10, 0.45))), 0.15, 4.0))
            else:
                mean_w = self._bounded_pareto_mean(c.plume_whiff_min_ms, c.plume_whiff_max_ms, alpha)
                mean_b = self._bounded_pareto_mean(c.plume_blank_min_ms, c.plume_blank_max_ms, alpha)
                scale_b = (mean_w / max(mean_b, 1e-6)) * ((1.0 - chi) / chi)
                dur_b = self._sample_bounded_pareto_ms(c.plume_blank_min_ms, c.plume_blank_max_ms, alpha) * scale_b
                self._plume_timer_ms = max(1.0, float(dur_b))
        self._plume_timer_ms -= 1.0
        target = self._plume_amp if self._plume_in_whiff else 0.0
        a_edge = -math.expm1(-1.0 / max(c.plume_edge_tau_ms, 0.5))
        self._plume_env += a_edge * (target - self._plume_env)
        return float(self._plume_env)

    @staticmethod
    def _read_ring_interpolated(ring: np.ndarray, ptr: int, delay_ms: float) -> np.ndarray:
        """Fractional linear interpolation on the 16 ms odor advection ring buffer."""
        d = max(0.0, min(14.999, float(delay_ms)))
        k0 = int(math.floor(d))
        k1 = k0 + 1
        frac = d - k0
        return (1.0 - frac) * ring[(ptr - k0) & 15] + frac * ring[(ptr - k1) & 15]

    @staticmethod
    def _parse_ant_angles_rad(
        ant_angles_rad: Sequence[float] | None = None,
        antenna_angles_rad: Sequence[float] | None = None,
    ) -> tuple[float, float]:
        src = ant_angles_rad if ant_angles_rad is not None else antenna_angles_rad
        if src is None:
            return 0.0, 0.0
        aa = np.asarray(src, dtype=np.float64).reshape(-1)
        th_max = math.radians(18.0)
        th_l = float(np.clip(aa[0], -th_max, th_max)) if aa.size >= 1 and math.isfinite(float(aa[0])) else 0.0
        th_r = float(np.clip(aa[1], -th_max, th_max)) if aa.size >= 2 and math.isfinite(float(aa[1])) else th_l
        return th_l, th_r

    def _effective_antenna_spacing_mm(self, theta_l: float, theta_r: float) -> float:
        """Compute effective bilateral inter-antennal spacing (mm; `0.199-0.367 mm` across `±18 deg`, exact `0.30 mm` at neutral)."""
        d0 = max(0.0, float(self.cfg.antenna_spacing_mm))
        if abs(theta_l) <= 1e-12 and abs(theta_r) <= 1e-12:
            return d0
        psi0 = math.radians(52.0)
        # Scale scape-funiculus lever length (0.22 mm at 0.30 mm baseline) proportionally to configured spacing
        l_ant = d0 * (0.22 / 0.30)
        return max(0.05, d0 + l_ant * (math.sin(psi0 + theta_l) + math.sin(psi0 + theta_r) - 2.0 * math.sin(psi0)))

    @staticmethod
    def _compute_eta_olf_lr(
        wind_vec: Sequence[float] | None,
        theta_l: float,
        theta_r: float,
    ) -> np.ndarray:
        """Compute boundary-layer directional odorant capture modulation `eta_olf_lr` (`1.000` at neutral or zero wind)."""
        if wind_vec is None or (abs(theta_l) <= 1e-12 and abs(theta_r) <= 1e-12):
            return np.ones(2, dtype=np.float64)
        w = np.asarray(wind_vec, dtype=np.float64).reshape(-1)
        if w.size < 2:
            return np.ones(2, dtype=np.float64)
        u = np.array([float(w[0]), float(w[1]), float(w[2]) if w.size >= 3 else 0.0], dtype=np.float64)
        nrm = float(np.linalg.norm(u))
        if not math.isfinite(nrm) or nrm <= 1e-6:
            return np.ones(2, dtype=np.float64)
        u_hat = u / nrm
        psi0 = math.radians(52.0)
        alp0 = math.radians(30.0)
        ca, sa = math.cos(alp0), math.sin(alp0)
        n_l0 = np.array([math.cos(psi0) * ca, +math.sin(psi0) * ca, sa], dtype=np.float64)
        n_r0 = np.array([math.cos(psi0) * ca, -math.sin(psi0) * ca, sa], dtype=np.float64)
        n_l = np.array([math.cos(psi0 + theta_l) * ca, +math.sin(psi0 + theta_l) * ca, sa], dtype=np.float64)
        n_r = np.array([math.cos(psi0 + theta_r) * ca, -math.sin(psi0 + theta_r) * ca, sa], dtype=np.float64)
        eta_l = 1.0 + 0.14 * (abs(float(np.dot(u_hat, n_l))) - abs(float(np.dot(u_hat, n_l0))))
        eta_r = 1.0 + 0.14 * (abs(float(np.dot(u_hat, n_r))) - abs(float(np.dot(u_hat, n_r0))))
        return np.array([max(0.5, eta_l), max(0.5, eta_r)], dtype=np.float64)

    def _compute_bilateral_delay_ms(
        self,
        wind_vec: Sequence[float] | None,
        *,
        d_ant_mm: float | None = None,
    ) -> float:
        """Compute cross-wind bilateral inter-antennal lag (ms; >0: Left leads Right, <0: Right leads Left)."""
        if wind_vec is None or not self.cfg.enable_bilateral_wind_delay:
            return 0.0
        w = np.asarray(wind_vec, dtype=np.float64).reshape(-1)
        if w.size < 2:
            return 0.0
        ux = float(w[0])
        uy = float(w[1])  # Head frame: +Y Left, -Y Right; L->R crosswind has uy < 0 -> Left leads (+dt_lr)!
        uz = float(w[2]) if w.size >= 3 else 0.0
        u_sq = ux * ux + uy * uy + uz * uz
        if not math.isfinite(u_sq) or u_sq <= 0.0:
            return 0.0
        d_ant_m = max(0.0, float(self.cfg.antenna_spacing_mm if d_ant_mm is None else d_ant_mm)) * 1e-3
        dt_ms = 1000.0 * (d_ant_m * (-uy)) / (u_sq + 0.02 * 0.02)
        return float(np.clip(dt_ms, -10.0, 10.0))

    def _parse_odor_with_physics(
        self,
        odor: np.ndarray | Mapping[str, Any] | None,
        *,
        wind_vec: Sequence[float] | None = None,
        ant_angles_rad: Sequence[float] | None = None,
        antenna_angles_rad: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Parse mono/stereo/plume odor with Demir (2020) turbulence, active antennal spacing & wind delay."""
        s_pos = np.zeros((2, 53), dtype=np.float64)
        s_neg = np.zeros((2, 53), dtype=np.float64)
        dt_lr_ms = 0.0
        is_explicit_stereo = False
        th_l, th_r = self._parse_ant_angles_rad(ant_angles_rad, antenna_angles_rad)
        self._last_ant_angles_rad[0] = th_l
        self._last_ant_angles_rad[1] = th_r
        d_ant_eff = self._effective_antenna_spacing_mm(th_l, th_r)
        self.last_d_ant_eff_mm = d_ant_eff
        eta_olf = self._compute_eta_olf_lr(wind_vec, th_l, th_r)
        self.last_eta_olf_lr = eta_olf

        if odor is not None:
            if isinstance(odor, Mapping) and ("left" in odor or "right" in odor or "L" in odor or "R" in odor):
                is_explicit_stereo = True
                l_spec = odor.get("left", odor.get("L"))
                r_spec = odor.get("right", odor.get("R"))
                self._parse_single_side_odor(l_spec, s_pos[0], s_neg[0])
                self._parse_single_side_odor(r_spec, s_pos[1], s_neg[1])
            elif (
                isinstance(odor, (tuple, list))
                and len(odor) == 2
                and (isinstance(odor[0], Mapping) or isinstance(odor[1], Mapping) or odor[0] is None or odor[1] is None)
            ):
                is_explicit_stereo = True
                self._parse_single_side_odor(odor[0], s_pos[0], s_neg[0])
                self._parse_single_side_odor(odor[1], s_pos[1], s_neg[1])
            elif not isinstance(odor, Mapping):
                arr = np.asarray(odor, dtype=np.float64)
                if arr.ndim == 2 and arr.shape[0] == 2:
                    is_explicit_stereo = True
                    self._parse_single_side_odor(arr[0], s_pos[0], s_neg[0])
                    self._parse_single_side_odor(arr[1], s_pos[1], s_neg[1])

        if not is_explicit_stereo:
            p1 = np.zeros(53, dtype=np.float64)
            n1 = np.zeros(53, dtype=np.float64)
            use_plume = bool(self.cfg.enable_turbulent_plume)
            intermittency = float(self.cfg.plume_intermittency)
            gradient_lr = 0.0

            if odor is not None:
                if isinstance(odor, Mapping) and "plume" in odor:
                    use_plume = True
                    raw_int = float(odor.get("intermittency", self.cfg.plume_intermittency))
                    intermittency = float(np.clip(raw_int, 0.0, 1.0)) if math.isfinite(raw_int) else float(self.cfg.plume_intermittency)
                    raw_glr = float(odor.get("gradient_lr", 0.0))
                    gradient_lr = float(np.clip(raw_glr, -1.0, 1.0)) if math.isfinite(raw_glr) else 0.0
                    self._parse_single_side_odor(odor["plume"], p1, n1)
                else:
                    self._parse_single_side_odor(odor, p1, n1)

            has_mono_odor = bool(np.any(p1 > 0.0) or np.any(n1 > 0.0))
            if use_plume:
                if has_mono_odor:
                    env = self._step_turbulent_plume_1ms(intermittency)
                    p1 *= env
                    n1 *= env
                else:
                    a_edge = -math.expm1(-1.0 / max(self.cfg.plume_edge_tau_ms, 0.5))
                    self._plume_env += a_edge * (0.0 - self._plume_env)

            # Write centerline odor into 16 ms bilateral advection ring buffer & apply wind lag
            ptr = self._odor_ring_ptr
            self._odor_ring_pos[ptr] = p1
            self._odor_ring_neg[ptr] = n1
            dt_lr_ms = self._compute_bilateral_delay_ms(wind_vec, d_ant_mm=d_ant_eff)
            if abs(dt_lr_ms) > 1e-6:
                if dt_lr_ms > 0.0:
                    # Left antenna is windward (0 lag), Right antenna lags by +dt_lr_ms
                    s_pos[0] = p1
                    s_neg[0] = n1
                    s_pos[1] = self._read_ring_interpolated(self._odor_ring_pos, ptr, dt_lr_ms)
                    s_neg[1] = self._read_ring_interpolated(self._odor_ring_neg, ptr, dt_lr_ms)
                else:
                    # Right antenna is windward (0 lag), Left antenna lags by |dt_lr_ms|
                    s_pos[0] = self._read_ring_interpolated(self._odor_ring_pos, ptr, -dt_lr_ms)
                    s_neg[0] = self._read_ring_interpolated(self._odor_ring_neg, ptr, -dt_lr_ms)
                    s_pos[1] = p1
                    s_neg[1] = n1
            else:
                s_pos[0] = p1
                s_neg[0] = n1
                s_pos[1] = p1
                s_neg[1] = n1
            self._odor_ring_ptr = (ptr + 1) & 15

            if abs(gradient_lr) > 1e-9:
                g_l = max(0.0, 1.0 + gradient_lr)
                g_r = max(0.0, 1.0 - gradient_lr)
                s_pos[0] *= g_l
                s_neg[0] *= g_l
                s_pos[1] *= g_r
                s_neg[1] *= g_r

        if abs(float(eta_olf[0]) - 1.0) > 1e-12 or abs(float(eta_olf[1]) - 1.0) > 1e-12:
            s_pos *= eta_olf[:, None]
            s_neg *= eta_olf[:, None]

        if self.cfg.ambient_world_noise:
            s_pos[:, GLOM_TO_IDX["V"]] += 0.002
            s_pos += self._rng.uniform(0.0, 0.0003, size=(2, 53))

        self.last_bilateral_odor_delay_ms = dt_lr_ms
        return np.clip(s_pos, 0.0, 5.0), np.clip(s_neg, 0.0, 5.0), dt_lr_ms

    def parse_odor_input(
        self,
        odor: np.ndarray | Mapping[str, Any] | None,
        *,
        wind_vec: Sequence[float] | None = None,
        ant_angles_rad: Sequence[float] | None = None,
        antenna_angles_rad: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Parse mono, stereo, or plume `odor` into `(2, 53)` `[Left, Right]` agonist & inverse-agonist matrices."""
        s_pos, s_neg, _ = self._parse_odor_with_physics(
            odor, wind_vec=wind_vec, ant_angles_rad=ant_angles_rad, antenna_angles_rad=antenna_angles_rad
        )
        return s_pos, s_neg

    def _step_olfaction_1ms(
        self,
        engine: Any,
        odor: np.ndarray | Mapping[str, Any] | None,
        *,
        wind_vec: Sequence[float] | None = None,
        ant_angles_rad: Sequence[float] | None = None,
        antenna_angles_rad: Sequence[float] | None = None,
        jh_or47b_gain: float = 1.0,
        protein_hunger: float = 0.0,
        circadian_orn_gain: float = 1.0,
        sensory_gate: float = 1.0,
    ) -> dict[str, Any]:
        c = self.cfg
        s_pos, s_neg, dt_lr_ms = self._parse_odor_with_physics(
            odor, wind_vec=wind_vec, ant_angles_rad=ant_angles_rad, antenna_angles_rad=antenna_angles_rad
        )

        # Adult Juvenile Hormone (JH/Met) age-dependent Or47b (VA1v) & Or88a (VA1d) sensitization (Lin et al. 2016)
        jh_g = float(jh_or47b_gain)
        if abs(jh_g - 1.0) > 1e-9:
            jh_g_eff = float(np.clip(jh_g, 0.25, 2.0))
            s_pos[:, GLOM_TO_IDX["VA1v"]] *= jh_g_eff
            s_pos[:, GLOM_TO_IDX["VA1d"]] *= 0.5 + 0.5 * jh_g_eff

        # Protein hunger selectively sensitizes yeast/fermentation amino-acid channels (Steck 2018; Münch 2022)
        if protein_hunger > 0.35:
            p_boost = 1.0 + 0.45 * (protein_hunger - 0.35) / 0.65
            for yg in ("VC2", "DC1", "VA6", "VM7v", "VL1", "VM6v"):
                s_pos[:, GLOM_TO_IDX[yg]] *= p_boost

        a0_row = self._a0[None, :]
        eps0_row = self._eps0[None, :]

        # Stage 1: Receptor-class binding (`Or` 8 ms vs `Ir` 22 ms) + inverse-agonist channel closure
        ratio = (1.0 + s_pos / c.orn_k_off) / (1.0 + s_pos / c.orn_k_on)
        a_inf_exc = 1.0 / (1.0 + np.exp(np.clip(self._orn_eps, -12.0, 12.0)) * ratio)
        a_inh = 0.92 * (s_neg / (0.14 + s_neg)) * a0_row
        r_inf = np.clip(a_inf_exc - a_inh, 0.0, 1.0)
        self._r_star += self._a_bind_vec * (r_inf - self._r_star)

        # Biphasic Orco (Or83b) PKC-S289 subthreshold sensitization (Getahun et al. 2013, 2016; Sargsyan 2011)
        # paired with suprathreshold Ca2+ Weber-Fechner adaptation (Gorur-Shandilya et al. 2017)!
        dr_pos = np.maximum(0.0, self._r_star - a0_row)
        phi_sub = (dr_pos / (dr_pos + 0.018)) * np.exp(-dr_pos / 0.075)
        dr_can = np.maximum(0.0, dr_pos - 0.12)
        phi_can = (dr_can * dr_can) / (0.08 * 0.08 + dr_can * dr_can)
        dp_orco = self._m_orco_vec * (
            (phi_sub * (1.0 - self._p_orco)) / 1400.0
            - (phi_can * self._p_orco) / 450.0
            - self._p_orco / 14000.0
        )
        self._p_orco = np.clip(self._p_orco + dp_orco, 0.0, 1.0)

        dr_wf = np.maximum(0.0, dr_pos - 0.045)
        d_eps_ca = (
            self._wf_alpha_vec * (2.6 * dr_wf / c.orn_tau_adapt_ms)
            - self._orn_eps_ca / (c.orn_tau_rec_ms * (1.0 + 4.0 * dr_wf))
        )
        self._orn_eps_ca = np.clip(self._orn_eps_ca + d_eps_ca, 0.0, 10.0)
        self._orn_eps = np.clip(eps0_row + self._orn_eps_ca - 1.35 * self._p_orco, -4.0, 10.0)

        # Stage 2: Differentiating filter (`2.8` on phasic Or/Orco vs `0.40` on tonic Ir8a/Ir25a!)
        a_hp = -math.expm1(-1.0 / c.orn_tau_hp_ms)
        self._orn_a_bar += a_hp * (self._r_star - self._orn_a_bar)
        drive_raw = np.clip(self._r_star + self._hp_beta_vec * (self._r_star - self._orn_a_bar), 0.0, 1.5)

        # Clean-air spontaneous conductance calibrated to Hallem & Carlson (2006) / Bhandawat (2007) (~7-10 Hz ORN rest)
        g0_base = np.clip(0.11 * (self._spont_hz[None, :] / 7.5), 0.03, 0.22)
        g_above = g0_base + (c.orn_g_exc_max_ns - g0_base) * ((drive_raw - a0_row) / np.maximum(1.0 - a0_row, 1e-6))
        g_below = g0_base * (drive_raw / np.maximum(a0_row, 1e-6))
        g_trans = np.clip(np.where(drive_raw >= a0_row, g_above, g_below), 0.0, 15.0)  # (2, 53)
        # Adult JH/Met ppk25 transduction-gain scaling on Or47b (VA1v) & Or88a (VA1d) (Lin et al. Nature 2016)
        if abs(jh_g - 1.0) > 1e-9:
            jh_g_eff = float(np.clip(jh_g, 0.25, 2.0))
            va1v_i = GLOM_TO_IDX["VA1v"]
            va1d_i = GLOM_TO_IDX["VA1d"]
            g_trans[:, va1v_i] = np.clip(
                g0_base[:, va1v_i] + jh_g_eff * (g_trans[:, va1v_i] - g0_base[:, va1v_i]),
                0.0,
                15.0,
            )
            g_trans[:, va1d_i] = np.clip(
                g0_base[:, va1d_i] + (0.65 + 0.35 * jh_g_eff) * (g_trans[:, va1d_i] - g0_base[:, va1d_i]),
                0.0,
                15.0,
            )
        # Autonomous peripheral PER/TIM circadian olfactory rhythm (Krishnan et al. Nature 1999: ZT 17 peak!)
        circ_g = max(0.5, min(1.6, float(circadian_orn_gain))) * max(0.15, min(1.0, float(sensory_gate)))
        g_trans = np.clip((0.35 + 0.65 * circ_g) * g0_base + circ_g * (g_trans - g0_base), 0.0, 15.0)

        # Stage 3: Analytic 20-Sensillum Transepithelial Endolymph (V_TEP) Ephaptic Lateral Inhibition
        v_tep = np.ones((2, 53), dtype=np.float64)
        g_eff = g_trans.copy()
        kap = c.ephaptic_kappa_lymph
        gam_e = c.ephaptic_baseline_supp
        for idxs, morph_w in _SENSILLUM_EPHAPTIC_TABLES:
            dg_pos = np.maximum(0.0, g_trans[:, idxs] - g0_base[:, idxs])  # (2, K)
            i_lymph = (dg_pos * morph_w[None, :]).sum(axis=1, keepdims=True)
            vt_s = 1.0 / (1.0 + kap * (i_lymph / c.orn_g_exc_max_ns))      # (2, 1) in (0, 1]
            v_tep[:, idxs] = vt_s
            vuln = 1.0 / np.sqrt(morph_w)[None, :]
            g_eff[:, idxs] = np.clip(
                g_trans[:, idxs] * (vt_s ** vuln) - gam_e * vuln * (1.0 - vt_s) * g0_base[:, idxs],
                0.0,
                15.0,
            )

        self.last_v_tep_lr = v_tep
        self.last_orn_g_lr = g_eff

        # Batched 1-H2D / 1-index_add_ bilateral cation transduction conductance injection (200x faster on CUDA!)
        g_scaled_106 = (g_eff * self._orn_lr_gain).reshape(106)
        if self._world_all_idx_gpu is not None:
            g_106_f32 = np.where(g_scaled_106 > 1e-4, g_scaled_106, 0.0).astype(np.float32, copy=False)
            self._world_g_buf_cpu[:106] = g_106_f32
            n_driven = int(np.sum(self._orn_slot_counts[g_106_f32 > 0.0]))
        elif self._orn_flat_idx_gpu is not None and self._orn_flat_slot_gpu is not None:
            g_106_f32 = np.where(g_scaled_106 > 1e-4, g_scaled_106, 0.0).astype(np.float32, copy=False)
            g_106_gpu = torch.from_numpy(g_106_f32).to(device=self._orn_flat_idx_gpu.device)
            g_flat = g_106_gpu.index_select(0, self._orn_flat_slot_gpu)
            engine.add_external_conductance(self._orn_flat_idx_gpu, g_exc_nS=g_flat)
            n_driven = int(np.sum(self._orn_slot_counts[g_106_f32 > 0.0]))
        else:
            n_driven = 0
            for s_i in (0, 1):
                for gi in range(53):
                    idx = self._orn_lr_indices[s_i][gi]
                    if len(idx) == 0:
                        continue
                    ge = float(g_scaled_106[s_i * 53 + gi])
                    if ge > 1e-4:
                        engine.add_external_conductance(idx, g_exc_nS=ge)
                        n_driven += len(idx)

        mean_r = 0.5 * (self._r_star[0] + self._r_star[1])
        return {
            "n_orn_driven": n_driven,
            "r_star_max": float(self._r_star.max()),
            "orn_g_exc_max_nS": float(g_eff.max()),
            "orn_g_left_mean_nS": float(g_eff[0].mean()),
            "orn_g_right_mean_nS": float(g_eff[1].mean()),
            "min_sensillum_v_tep": float(v_tep.min()),
            "orco_pkc_sensitization_max": float(self._p_orco.max()),
            "bilateral_odor_delay_ms": float(dt_lr_ms),
            "d_ant_eff_mm": float(self.last_d_ant_eff_mm),
            "eta_olf_lr": (float(self.last_eta_olf_lr[0]), float(self.last_eta_olf_lr[1])),
            "plume_envelope": float(self._plume_env),
            "top_glomerulus": CANONICAL_53_GLOMERULI[int(np.argmax(mean_r - self._a0))],
        }

    def _step_thermo_hygro_tactile_1ms(
        self,
        engine: Any,
        *,
        temperature_c: float,
        humidity_rel: float,
        tactile: np.ndarray | Sequence[float] | None,
        head_dust: float = 0.0,
        wind_vec: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        c = self.cfg
        b = self._bindings
        raw_t = float(temperature_c)
        t_c = float(np.clip(raw_t, -50.0, 100.0)) if math.isfinite(raw_t) else 23.0
        raw_rh = float(humidity_rel)
        rh = float(np.clip(raw_rh if math.isfinite(raw_rh) else 0.55, 0.0, 1.0))

        # Stull (2011) closed-form wet-bulb temperature, Magnus-Tetens VPD & convective airflow cooling
        rh_pct = 100.0 * float(np.clip(rh, 0.05, 0.99))
        t_wb = (
            t_c * math.atan(0.151977 * math.sqrt(rh_pct + 8.313659))
            + math.atan(t_c + rh_pct)
            - math.atan(rh_pct - 1.676331)
            + 0.00391838 * (rh_pct ** 1.5) * math.atan(0.023101 * rh_pct)
            - 4.686035
        )
        dt_wb = max(0.0, t_c - t_wb)
        e_sat_kpa = 0.6108 * math.exp((17.27 * t_c) / (t_c + 237.3))
        vpd_kpa = max(0.0, e_sat_kpa * (1.0 - rh))

        v_wind = 0.0
        if wind_vec is not None:
            w_arr = np.asarray(wind_vec, dtype=np.float64).reshape(-1)
            if w_arr.size >= 2:
                v_wind = float(np.linalg.norm(w_arr[: min(3, w_arr.size)]))
                if not math.isfinite(v_wind):
                    v_wind = 0.0
        eta_wind = 0.35 + 0.65 * (v_wind / (v_wind + 0.25))
        evap_cool_sac = 0.55 * eta_wind * dt_wb
        evap_cool_arista = 0.14 * eta_wind * dt_wb
        t_sac = t_c - evap_cool_sac
        t_arista = t_c - evap_cool_arista

        # Two-filter phasic-tonic thermal (arista & sacculus wet-bulb) & humidity derivatives
        af_t = -math.expm1(-1.0 / c.vp_tau_fast_ms)
        as_t = -math.expm1(-1.0 / c.vp_tau_slow_ms)

        d_inst_t = 0.0 if self._temp_prev is None else (t_arista - self._temp_prev) * 1000.0
        self._temp_prev = t_arista
        self._dt_fast += af_t * (d_inst_t - self._dt_fast)
        self._dt_adapt += as_t * (self._dt_fast - self._dt_adapt)
        dt_eff = self._dt_fast - 0.65 * self._dt_adapt  # C/s at arista

        d_inst_tsac = 0.0 if self._temp_sac_prev is None else (t_sac - self._temp_sac_prev) * 1000.0
        self._temp_sac_prev = t_sac
        self._dt_sac_fast += af_t * (d_inst_tsac - self._dt_sac_fast)
        self._dt_sac_adapt += as_t * (self._dt_sac_fast - self._dt_sac_adapt)
        dt_sac_eff = self._dt_sac_fast - 0.65 * self._dt_sac_adapt  # C/s at sacculus

        d_inst_rh = 0.0 if self._rh_prev is None else (rh - self._rh_prev) * 1000.0
        self._rh_prev = rh
        self._drh_fast += af_t * (d_inst_rh - self._drh_fast)
        self._drh_adapt += as_t * (self._drh_fast - self._drh_adapt)
        drh_eff = self._drh_fast - 0.65 * self._drh_adapt  # RH/s

        sig = lambda x: 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))
        k_dt = c.vp_k_dt_c_per_s
        phasic_t = (2.2 * dt_eff) / (k_dt + abs(dt_eff))
        phasic_tsac = (2.2 * dt_sac_eff) / (k_dt + abs(dt_sac_eff))

        # Pure excitatory cation open-probability modulation around ~15-20 Hz resting tone (zero Cl- g_inh!)
        g_vp2 = c.vp_g_exc_max_ns * sig(-1.25 + phasic_t + 0.32 * (t_arista - 25.0))            # Aristal warm dT/dt > 0
        g_vp3a = c.vp_g_exc_max_ns * sig(-1.25 - phasic_t + 0.25 * (23.0 - t_arista))           # Aristal phasic cooling
        g_vp3b = c.vp_g_exc_max_ns * sig(-1.35 - 0.55 * phasic_t + 0.55 * (21.5 - t_arista))    # Tonic cold
        # Sacculus opponent triad: VP1d/VP4 dry (RH + VPD) vs VP1l/VP5 moist vs VP1m evaporative hygrocooling (T_sac)
        phasic_rh = (1.8 * drh_eff) / (0.04 + abs(drh_eff))
        vpd_norm = float(np.clip((vpd_kpa - 1.25) / 1.25, -1.0, 2.5))
        g_vp1d = c.vp_g_exc_max_ns * sig(-1.10 - phasic_rh + 2.4 * (0.50 - rh) + 0.45 * vpd_norm)
        g_vp4 = c.vp_g_exc_max_ns * sig(-1.15 - 0.8 * phasic_rh + 2.5 * (0.52 - rh) + 0.65 * vpd_norm)
        g_vp1l = c.vp_g_exc_max_ns * sig(-1.10 + phasic_rh + 2.4 * (rh - 0.50) - 0.40 * vpd_norm)
        g_vp5 = c.vp_g_exc_max_ns * sig(-1.15 + 0.8 * phasic_rh + 2.5 * (rh - 0.48) - 0.50 * vpd_norm)
        g_vp1m = c.vp_g_exc_max_ns * sig(-1.25 - 0.85 * phasic_tsac + 0.30 * (22.0 - t_sac) + 0.35 * evap_cool_sac)

        use_batch = self._world_all_idx_gpu is not None
        sm = self._world_slot_map
        buf_c = self._world_g_buf_cpu
        for k_vp, gv in (
            ("vp1d", g_vp1d), ("vp1l", g_vp1l), ("vp1m", g_vp1m),
            ("vp2", g_vp2), ("vp3a", g_vp3a), ("vp3b", g_vp3b),
            ("vp4", g_vp4), ("vp5", g_vp5),
        ):
            if use_batch:
                buf_c[sm[k_vp]] = float(gv) if gv > 1e-4 else 0.0
            elif len(b[k_vp]) > 0 and gv > 1e-4:
                engine.add_external_conductance(b[k_vp], g_exc_nS=float(gv))

        # Strictly somatotopic 6-leg tactile routing onto per-leg SNta (`tactile_ta`) — ZERO LgAG/head-BM cross-bleed!
        g_tact_mean = 0.0
        if tactile is not None:
            t_raw = np.asarray(tactile, dtype=np.float64).reshape(-1)
            t_vec = np.clip(np.nan_to_num(t_raw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            if t_vec.size < 6:
                padded = np.zeros(6, dtype=np.float64)
                padded[: t_vec.size] = t_vec
                t_vec = padded
            else:
                t_vec = t_vec[:6]
            a_tac = -math.expm1(-1.0 / c.tactile_tau_adapt_ms)
            self._tactile_adapt += a_tac * (t_vec - self._tactile_adapt)
            t_phasic = np.clip(0.45 * t_vec + 0.85 * np.maximum(0.0, t_vec - self._tactile_adapt), 0.0, 1.0)
            g_legs = c.tactile_g_exc_max_ns * t_phasic
            g_tact_mean = float(g_legs.mean())

            for l_i in range(6):
                gl = float(g_legs[l_i])
                if use_batch:
                    buf_c[sm[f"tac_{l_i}"]] = gl if gl > 1e-4 else 0.0
                else:
                    sn_idx = self._leg_tactile_sn[l_i]
                    if len(sn_idx) > 0 and gl > 1e-4:
                        engine.add_external_conductance(sn_idx, g_exc_nS=gl)
        else:
            self._tactile_adapt *= math.exp(-1.0 / c.tactile_tau_adapt_ms)
            if use_batch:
                for l_i in range(6):
                    buf_c[sm[f"tac_{l_i}"]] = 0.0

        return {
            "g_vp1d_dry_nS": g_vp1d,
            "g_vp1l_moist_nS": g_vp1l,
            "g_vp1m_evap_nS": g_vp1m,
            "g_vp2_warm_nS": g_vp2,
            "g_vp3_cold_nS": g_vp3a,
            "g_vp4_dry_nS": g_vp4,
            "g_vp5_moist_nS": g_vp5,
            "wet_bulb_temp_c": t_wb,
            "evap_cooling_sac_c": evap_cool_sac,
            "evap_cooling_arista_c": evap_cool_arista,
            "vpd_kPa": vpd_kpa,
            "dtemp_dt_eff_c_s": dt_eff,
            "g_tactile_mean_nS": g_tact_mean,
        }

    @staticmethod
    def _parse_bristle_touch(bristle_touch: Mapping[str, float] | np.ndarray | Sequence[float] | None) -> np.ndarray:
        """Parse 10-site bilateral somatotopic bristle deflections into `(10,) float64` in `[0, 1]`."""
        u = np.zeros(10, dtype=np.float64)
        if bristle_touch is None:
            return u
        if isinstance(bristle_touch, Mapping):
            for raw_k, raw_v in bristle_touch.items():
                val = float(raw_v)
                if not math.isfinite(val) or val <= 0.0:
                    continue
                idx = _BRISTLE_SITE_ALIAS.get(str(raw_k).strip().lower())
                if idx is not None:
                    u[idx] = max(u[idx], min(1.0, val))
            return u
        raw = np.asarray(bristle_touch, dtype=np.float64).reshape(-1)
        arr = np.where(np.isfinite(raw), raw, 0.0)
        n = min(10, arr.size)
        if n > 0:
            u[:n] = np.clip(arr[:n], 0.0, 1.0)
        return u

    def _step_bristle_somatosensory_1ms(
        self,
        engine: Any,
        *,
        bristle_touch: Mapping[str, float] | np.ndarray | Sequence[float] | None = None,
        tactile: np.ndarray | Sequence[float] | None = None,
        head_dust: float = 0.0,
        abdomen_dust: float = 0.0,
        thorax_dust: float = 0.0,
        wing_dust: float = 0.0,
    ) -> dict[str, Any]:
        """Advance 10-site phasic-tonic NOMPC bristle transduction, Corfas-Dudai habituation & escape routing."""
        c = self.cfg
        b = self._bindings

        u = self._parse_bristle_touch(bristle_touch)
        e = np.maximum(0.0, u - self._bm_prev_10)

        # Fast NOMPC phasic-tonic transduction (tau_adapt = 35 ms)
        a_bm = -math.expm1(-1.0 / 35.0)
        self._bm_adapt_10 += a_bm * (u - self._bm_adapt_10)
        r_nompc = np.clip(0.35 * u + 0.95 * np.maximum(0.0, u - self._bm_adapt_10), 0.0, 1.2)

        # Heterotypic dishabituation (Corfas & Dudai 1989): strong novel onset at site j != k restores site k
        strong_onset = e > 0.35
        n_strong = int(np.sum(strong_onset))
        if n_strong > 0:
            for k in range(10):
                other_strong = (n_strong - (1 if strong_onset[k] else 0)) > 0
                if other_strong and e[k] < 0.05:
                    self._bm_hab_10[k] = min(1.0, self._bm_hab_10[k] + 0.78 * (1.0 - self._bm_hab_10[k]))

        # Effective bristle drive uses current habituation state before updating synaptic depression
        drive_10 = r_nompc * self._bm_hab_10
        self.last_bristle_drive_10[:] = drive_10

        # Site-specific central habituation on rising edges (e_k > 0.20) + slow spontaneous recovery (tau = 18 s)
        for k in range(10):
            if e[k] > 0.20:
                self._bm_hab_10[k] = max(0.15, self._bm_hab_10[k] - 0.14 * (self._bm_hab_10[k] - 0.10))
        self._bm_hab_10 = np.clip(self._bm_hab_10 + (1.0 - self._bm_hab_10) / 18000.0, 0.15, 1.0)
        self._bm_prev_10[:] = u

        # Somatotopic conductance injection strictly onto primary 10 bilateral bristle afferents
        # (no direct grooming DN aDN1/2, DNg11/12, DNp13, DNb01, DNg27 or escape DNp01/02/04/11 bypasses!)
        use_batch = self._world_all_idx_gpu is not None
        sm = self._world_slot_map
        buf_c = self._world_g_buf_cpu
        g_bm_max = 0.0
        for k in range(10):
            dk = float(drive_10[k])
            if dk <= 1e-4:
                if use_batch:
                    buf_c[sm[f"bm_{k}"]] = 0.0
                continue
            gk = 8.5 * dk
            if gk > g_bm_max:
                g_bm_max = gk
            if use_batch:
                buf_c[sm[f"bm_{k}"]] = float(gk)
            else:
                idx_k = self._bristle_site_indices[k]
                if idx_k.size > 0:
                    engine.add_external_conductance(idx_k, g_exc_nS=float(gk))

        # Tonic non-habituating dust routed strictly to primary mechanosensory/bristle sensory neurons
        hd = float(np.clip(head_dust, 0.0, 1.0))
        ad = float(np.clip(abdomen_dust, 0.0, 1.0))
        td = float(np.clip(thorax_dust, 0.0, 1.0))
        wd = float(np.clip(wing_dust, 0.0, 1.0))
        if use_batch:
            buf_c[sm["dust_head"]] = float(c.tactile_g_exc_max_ns * hd) if hd > 1e-4 else 0.0
            buf_c[sm["dust_abd"]] = float(c.tactile_g_exc_max_ns * ad) if ad > 1e-4 else 0.0
            buf_c[sm["dust_notum"]] = float(c.tactile_g_exc_max_ns * td) if td > 1e-4 else 0.0
            buf_c[sm["dust_wing"]] = float(c.tactile_g_exc_max_ns * wd) if wd > 1e-4 else 0.0
        else:
            if hd > 1e-4 and b["bm_eye_head"].size > 0:
                engine.add_external_conductance(b["bm_eye_head"], g_exc_nS=float(c.tactile_g_exc_max_ns * hd))
            if ad > 1e-4 and b["bm_abdomen"].size > 0:
                abd_sn = (
                    np.setdiff1d(b["bm_abdomen"], b["groom_post_abd"], assume_unique=True)
                    if b["groom_post_abd"].size > 0
                    else b["bm_abdomen"]
                )
                if abd_sn.size > 0:
                    engine.add_external_conductance(abd_sn, g_exc_nS=float(c.tactile_g_exc_max_ns * ad))
            if td > 1e-4 and b["bm_notum"].size > 0:
                engine.add_external_conductance(b["bm_notum"], g_exc_nS=float(c.tactile_g_exc_max_ns * td))
            if wd > 1e-4 and b["bm_wing_margin"].size > 0:
                wing_bm = (
                    np.setdiff1d(b["bm_wing_margin"], b["grn_wing"], assume_unique=True)
                    if b["grn_wing"].size > 0
                    else b["bm_wing_margin"]
                )
                if wing_bm.size > 0:
                    engine.add_external_conductance(wing_bm, g_exc_nS=float(c.tactile_g_exc_max_ns * wd))

        # Escape DNs (DNp01/02/04/11) are driven strictly via mechanosensory/visual -> DN CSR pathways.
        g_esc = 0.0

        return {
            "bristle_drive_10": drive_10.copy(),
            "bristle_hab_10": self._bm_hab_10.copy(),
            "g_bristle_max_nS": float(g_bm_max),
            "g_bristle_escape_nS": float(g_esc),
        }

    def _step_gustation_pheromones_and_rl_1ms(
        self,
        engine: Any,
        *,
        sugar: float,
        water: float,
        bitter: float,
        salt_mM: float,
        amino_acid: float,
        fatty_acid: float,
        sour_acid: float,
        carbonation: float,
        tarsal_taste: np.ndarray | Sequence[float] | None,
        tarsal_sweet: np.ndarray | Sequence[float] | None = None,
        tarsal_bitter: np.ndarray | Sequence[float] | None = None,
        female_pheromone_7_11_hd: float,
        male_pheromone_7_t: float,
        heat_nociception: float,
        temperature_c: float,
        protein_hunger: float,
        salt_hunger: float,
        osmolality_mOsm: float,
        per_contact_gate: float,
        swallowing_gate: float,
        food_hardness: float = 0.20,
        wing_dust: float = 0.0,
        leg_contact_gates: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """5-organ 8-chemical taste, `OBP49a` peripheral gating, `ppk23/25` pheromones & modality-partitioned RL."""
        c = self.cfg
        b = self._bindings

        c_sug = float(np.clip(np.nan_to_num(float(sugar), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        c_wat = float(np.clip(np.nan_to_num(float(water), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        c_bit = float(np.clip(np.nan_to_num(float(bitter), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        c_na = max(0.0, float(np.nan_to_num(float(salt_mM), nan=0.0, posinf=1000.0, neginf=0.0)))
        c_aa = float(np.clip(np.nan_to_num(float(amino_acid), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        c_fat = float(np.clip(np.nan_to_num(float(fatty_acid), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        c_aci = float(np.clip(np.nan_to_num(float(sour_acid), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        c_co2 = float(np.clip(np.nan_to_num(float(carbonation), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))

        # 1. Peripheral OBP49a bitter-on-sweet inhibition (Jeong et al. 2013) & osmotic ppk28 inhibition (Cameron 2010)
        sweet_eff = c_sug / (1.0 + c.obp49a_bitter_supp * c_bit + c.acid_sweet_supp * c_aci)
        solute_mOsm = 340.0 * c_sug + 2.0 * c_na + 120.0 * c_aa
        water_eff = c_wat / (1.0 + (solute_mOsm / c.water_osm_half_mOsm) ** 2.5 + 1.8 * c_bit)

        # 2. Biphasic Na+ salt coding (Jaeger et al. eLife 2018): low-salt (<100 mM) appetitive vs high-salt (>200 mM) aversive
        sh_f = float(np.clip(np.nan_to_num(float(salt_hunger), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        low_salt_eff = (0.45 + 1.25 * sh_f) * (c_na / (25.0 + c_na)) * math.exp(-c_na / 135.0)
        low_salt_eff = float(np.clip(low_salt_eff / (1.0 + 2.0 * c_bit), 0.0, 1.0))
        high_na_exc = max(0.0, c_na - 150.0)
        high_salt_eff = float((high_na_exc * high_na_exc) / (120.0 * 120.0 + high_na_exc * high_na_exc))

        # 3. Protein-state-modulated amino acid (Steck 2018), medium-chain fatty acid, sour & carbonation
        ph_f = float(np.clip(np.nan_to_num(float(protein_hunger), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        aa_eff = float(np.clip(c_aa * (0.55 + 1.15 * ph_f), 0.0, 1.0))
        fat_eff = float(np.clip(c_fat / (1.0 + 2.0 * c_bit), 0.0, 1.0))
        sour_app = float(c_aci * math.exp(-3.0 * c_aci) * 0.45)
        sour_av = float((c_aci * c_aci) / (0.30 + c_aci * c_aci))

        # 4. True TrpA1 / C4da thermal & mechanical nociception (strictly decoupled from ppk23/25 pheromones!)
        temp_f = float(temperature_c)
        temp_f = float(np.clip(temp_f, -50.0, 100.0)) if math.isfinite(temp_f) else 23.0
        if temp_f >= c.heat_nociception_threshold_c:
            heat_from_temp = 0.25 + 0.75 * min(1.0, (temp_f - c.heat_nociception_threshold_c) / 5.0)
        else:
            heat_from_temp = 0.0
        noci_f = float(np.clip(np.nan_to_num(float(heat_nociception), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        noci_in = max(noci_f, heat_from_temp)

        def _upd(state: float, inp: float) -> float:
            tau = c.grn_tau_rise_ms if inp > state else c.grn_tau_decay_ms
            return state + (-math.expm1(-1.0 / tau)) * (inp - state)

        self._sweet_state = _upd(self._sweet_state, sweet_eff)
        self._water_state = _upd(self._water_state, water_eff)
        self._bitter_state = _upd(self._bitter_state, c_bit)
        self._low_salt_state = _upd(self._low_salt_state, low_salt_eff)
        self._high_salt_state = _upd(self._high_salt_state, high_salt_eff)
        self._amino_state = _upd(self._amino_state, aa_eff)
        self._fatty_state = _upd(self._fatty_state, fat_eff)
        self._sour_state = _upd(self._sour_state, sour_av)
        self._carb_state = _upd(self._carb_state, c_co2)
        self._pher_f_state = _upd(self._pher_f_state, float(np.clip(np.nan_to_num(float(female_pheromone_7_11_hd), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)))
        self._pher_m_state = _upd(self._pher_m_state, float(np.clip(np.nan_to_num(float(male_pheromone_7_t), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)))
        self._noci_state = _upd(self._noci_state, float(np.clip(np.nan_to_num(float(noci_in), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)))

        # 5. Route across the 5 anatomical MaleCNS gustatory organs (Tastekin et al. Cell 2026)
        #    - Organ 1: 6-leg tarsal GRNs (`LgLG` + `LgAG`) detect substrate tastants immediately on foot contact!
        leg_gates: np.ndarray | None = None
        if leg_contact_gates is not None:
            raw_lg = np.clip(np.nan_to_num(np.asarray(leg_contact_gates, dtype=np.float64).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            leg_gates = np.ones(6, dtype=np.float64)
            leg_gates[: min(6, raw_lg.size)] = raw_lg[: min(6, raw_lg.size)]

        use_batch = self._world_all_idx_gpu is not None
        sm = self._world_slot_map
        buf_c = self._world_g_buf_cpu
        if use_batch:
            for l_i in range(6):
                buf_c[sm[f"lgrn_sw_{l_i}"]] = 0.0
                buf_c[sm[f"lgrn_bt_{l_i}"]] = 0.0
            buf_c[sm["lgag_l"]] = 0.0
            buf_c[sm["lgag_r"]] = 0.0
            buf_c[sm["lglg_l"]] = 0.0
            buf_c[sm["lglg_r"]] = 0.0

        # Resolve per-leg sweet (Gr5a+) and bitter (Gr66a+) tarsal vectors with backward compatibility
        sw_leg6: np.ndarray | None = None
        bt_leg6: np.ndarray | None = None
        if tarsal_sweet is not None:
            raw_sw = np.clip(np.nan_to_num(np.asarray(tarsal_sweet, dtype=np.float64).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            sw_leg6 = np.zeros(6, dtype=np.float64)
            sw_leg6[: min(6, raw_sw.size)] = raw_sw[: min(6, raw_sw.size)]
        if tarsal_bitter is not None:
            raw_bt = np.clip(np.nan_to_num(np.asarray(tarsal_bitter, dtype=np.float64).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            bt_leg6 = np.zeros(6, dtype=np.float64)
            bt_leg6[: min(6, raw_bt.size)] = raw_bt[: min(6, raw_bt.size)]
        if tarsal_taste is not None and (sw_leg6 is None or bt_leg6 is None):
            tt_raw = np.clip(np.nan_to_num(np.asarray(tarsal_taste, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            if tt_raw.ndim == 2 and tt_raw.shape[1] >= 2:
                if sw_leg6 is None:
                    sw_leg6 = np.zeros(6, dtype=np.float64)
                    sw_leg6[: min(6, tt_raw.shape[0])] = tt_raw[: min(6, tt_raw.shape[0]), 0]
                if bt_leg6 is None:
                    bt_leg6 = np.zeros(6, dtype=np.float64)
                    bt_leg6[: min(6, tt_raw.shape[0])] = tt_raw[: min(6, tt_raw.shape[0]), 1]
            else:
                tt_1d = tt_raw.reshape(-1)
                if sw_leg6 is None:
                    sw_leg6 = np.zeros(6, dtype=np.float64)
                    sw_leg6[: min(6, tt_1d.size)] = tt_1d[: min(6, tt_1d.size)]

        self.last_tarsal_sweet_6.fill(0.0)
        self.last_tarsal_bitter_6.fill(0.0)
        if sw_leg6 is not None or bt_leg6 is not None:
            for l_i in range(6):
                gate_i = float(leg_gates[l_i]) if leg_gates is not None else 1.0
                if sw_leg6 is not None:
                    sv = float(sw_leg6[l_i] * gate_i)
                    self.last_tarsal_sweet_6[l_i] = sv
                    g_sw = float(c.grn_g_exc_max_ns * sv)
                    if use_batch:
                        buf_c[sm[f"lgrn_sw_{l_i}"]] = g_sw if g_sw > 1e-4 else 0.0
                    elif g_sw > 1e-4 and len(self._leg_grn_sweet[l_i]) > 0:
                        engine.add_external_conductance(self._leg_grn_sweet[l_i], g_exc_nS=g_sw)
                if bt_leg6 is not None:
                    bv = float(bt_leg6[l_i] * gate_i)
                    self.last_tarsal_bitter_6[l_i] = bv
                    g_bt = float(c.grn_g_exc_max_ns * bv)
                    if use_batch:
                        buf_c[sm[f"lgrn_bt_{l_i}"]] = g_bt if g_bt > 1e-4 else 0.0
                    elif g_bt > 1e-4 and len(self._leg_grn_bitter[l_i]) > 0:
                        engine.add_external_conductance(self._leg_grn_bitter[l_i], g_exc_nS=g_bt)
        else:
            # Separate appetitive vs aversive tarsal GRN channels (never pool bitter into sweet LgAG!)
            tarsal_app = max(self._sweet_state, self._water_state, self._amino_state, self._low_salt_state)
            tarsal_avd = self._bitter_state
            gate_l = float(max(leg_gates[0], leg_gates[1], leg_gates[4])) if leg_gates is not None else 1.0
            gate_r = float(max(leg_gates[2], leg_gates[3], leg_gates[5])) if leg_gates is not None else 1.0
            if tarsal_app > 1e-4:
                g_tl = float(0.80 * c.grn_g_exc_max_ns * tarsal_app * gate_l)
                g_tr = float(0.80 * c.grn_g_exc_max_ns * tarsal_app * gate_r)
                if use_batch:
                    buf_c[sm["lgag_l"]] = g_tl if g_tl > 1e-4 else 0.0
                    buf_c[sm["lgag_r"]] = g_tr if g_tr > 1e-4 else 0.0
                else:
                    if len(b["grn_lgag_l"]) > 0 and g_tl > 1e-4:
                        engine.add_external_conductance(b["grn_lgag_l"], g_exc_nS=g_tl)
                    if len(b["grn_lgag_r"]) > 0 and g_tr > 1e-4:
                        engine.add_external_conductance(b["grn_lgag_r"], g_exc_nS=g_tr)
            if tarsal_avd > 1e-4:
                g_bl = float(0.80 * c.grn_g_exc_max_ns * tarsal_avd * gate_l)
                g_br = float(0.80 * c.grn_g_exc_max_ns * tarsal_avd * gate_r)
                if use_batch:
                    buf_c[sm["lglg_l"]] = g_bl if g_bl > 1e-4 else 0.0
                    buf_c[sm["lglg_r"]] = g_br if g_br > 1e-4 else 0.0
                else:
                    if len(b["grn_lglg_l"]) > 0 and g_bl > 1e-4:
                        engine.add_external_conductance(b["grn_lglg_l"], g_exc_nS=g_bl)
                    if len(b["grn_lglg_r"]) > 0 and g_br > 1e-4:
                        engine.add_external_conductance(b["grn_lglg_r"], g_exc_nS=g_br)

        #    - Organ 2 & 3: External labellar bristles (`LB1..4` + `BM_Taste` NOMPC) & inner taste pegs (`tpGRN` + `TPMN1/2`)
        #      (Jeong et al. 2016; Sánchez-Alcañiz et al. 2017; Zhou et al. 2019)
        h_food = float(np.clip(np.nan_to_num(float(food_hardness), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        pg_f = float(np.clip(np.nan_to_num(float(per_contact_gate), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        sw_f = float(np.clip(np.nan_to_num(float(swallowing_gate), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        wd_f = float(np.clip(np.nan_to_num(float(wing_dust), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
        has_labellar_stim = max(
            self._sweet_state, self._water_state, self._bitter_state,
            self._amino_state, self._fatty_state, self._low_salt_state,
            self._high_salt_state, self._sour_state, self._carb_state,
        ) > 1e-3
        f_mech_lb = (pg_f * h_food) if has_labellar_stim else 0.0
        self._nompc_labellar_adapt += (-math.expm1(-1.0 / 45.0)) * (f_mech_lb - self._nompc_labellar_adapt)
        r_nompc = float(np.clip(0.50 * f_mech_lb + 0.80 * max(0.0, f_mech_lb - self._nompc_labellar_adapt), 0.0, 1.2))
        nompc_ex = max(0.0, r_nompc - 0.36)
        i_hard = (nompc_ex * nompc_ex) / (0.20 * 0.20 + nompc_ex * nompc_ex)
        self.last_nompc_hard_inh = float(i_hard)

        r_p_nompc = r_nompc ** 1.6
        g_bm_outer = c.tactile_g_exc_max_ns * (r_p_nompc / (0.36 ** 1.6 + r_p_nompc)) if r_nompc > 1e-4 else 0.0
        peg_gate = 1.0 / (1.0 + math.exp(-(pg_f - 0.62) / 0.08)) if pg_f < 0.99 else 1.0
        tpmn_ex = max(0.0, r_nompc - 0.40)
        g_tpmn_inner = c.tactile_g_exc_max_ns * peg_gate * ((tpmn_ex * tpmn_ex) / (0.22 * 0.22 + tpmn_ex * tpmn_ex))

        # Presynaptic NOMPC -> GABA_B inhibition of sweet LB1 axon terminals on hard (>2% agarose) substrates!
        g_lb1 = (
            c.grn_g_exc_max_ns
            * pg_f
            * min(1.0, self._sweet_state + 0.65 * self._fatty_state + 0.35 * self._low_salt_state)
            / (1.0 + 3.4 * i_hard)
        )
        g_lb3 = c.grn_g_exc_max_ns * pg_f * self._water_state
        g_lb2 = c.grn_g_exc_max_ns * pg_f * min(1.0, self._bitter_state + 0.85 * self._high_salt_state + 0.65 * self._sour_state)
        g_lb4 = c.grn_g_exc_max_ns * pg_f * min(1.0, self._amino_state + 0.80 * self._low_salt_state + sour_app)
        g_tp_claw = c.grn_g_exc_max_ns * pg_f * peg_gate * min(1.0, 0.90 * self._carb_state + 0.75 * self._amino_state + 0.55 * self._fatty_state)
        g_tp_dors = c.grn_g_exc_max_ns * pg_f * peg_gate * min(1.0, 0.80 * self._bitter_state + 0.75 * self._high_salt_state)

        #    - Organ 4 & 5: Internal pharyngeal `PhG1..16` + `aPhM` (swallowing-gated) & Wing margin `WG` GRNs!
        g_phg = c.grn_g_exc_max_ns * sw_f * min(
            1.0, self._sweet_state + 0.8 * self._amino_state + 0.8 * self._water_state + self._bitter_state
        )
        g_aphm = 0.65 * g_phg
        g_wing_grn = 0.55 * c.grn_g_exc_max_ns * min(1.0, wd_f + 0.35 * self._bitter_state * (1.0 if wd_f > 0 else 0.0))

        for key_b, gv in (
            ("bm_labellar_outer", g_bm_outer),
            ("bm_peg_inner", g_tpmn_inner),
            ("grn_sweet_lb1", g_lb1),
            ("grn_water_lb3", g_lb3),
            ("grn_bitter_lb2", g_lb2),
            ("grn_yeast_lb4", g_lb4),
            ("tp_claw", g_tp_claw),
            ("tp_dorsal", g_tp_dors),
            ("grn_phg", g_phg),
            ("bm_pharynx_flow", g_aphm),
            ("grn_wing", g_wing_grn),
        ):
            if use_batch:
                buf_c[sm[key_b]] = float(gv) if gv > 1e-4 else 0.0
            elif len(b[key_b]) > 0 and gv > 1e-4:
                engine.add_external_conductance(b[key_b], g_exc_nS=float(gv))

        # 6. Foreleg/Wing Contact Pheromones (`ppk25+` F-cells vs `ppk23+/ppk25-` M-cells) & True Nociceptors
        foreleg_gate = float(max(leg_gates[0], leg_gates[2])) if leg_gates is not None else 1.0
        g_pher_f = c.pheromone_g_exc_max_ns * self._pher_f_state * foreleg_gate
        g_pher_m = c.pheromone_g_exc_max_ns * self._pher_m_state * foreleg_gate
        g_noci = c.noci_g_exc_max_ns * self._noci_state

        if use_batch:
            buf_c[sm["pheromone_f"]] = float(g_pher_f) if g_pher_f > 1e-4 else 0.0
            buf_c[sm["pheromone_m"]] = float(g_pher_m) if g_pher_m > 1e-4 else 0.0
            buf_c[sm["nociceptor"]] = float(g_noci) if g_noci > 1e-4 else 0.0
        else:
            if len(b["pheromone_f"]) > 0 and g_pher_f > 1e-4:
                engine.add_external_conductance(b["pheromone_f"], g_exc_nS=float(g_pher_f))
            if len(b["pheromone_m"]) > 0 and g_pher_m > 1e-4:
                engine.add_external_conductance(b["pheromone_m"], g_exc_nS=float(g_pher_m))
            if len(b["nociceptor"]) > 0 and g_noci > 1e-4:
                engine.add_external_conductance(b["nociceptor"], g_exc_nS=float(g_noci))

        # 7. Sub-Saturating Modality-Partitioned Ascending Reinforcement (`OA-VUMa -> PAM_STM`, `PAM_water`, `PPL1`)
        #    Deletes the indiscriminate 2,164-cell `idx_SEZ` & 1,846-cell `idx_AN` clamps!
        sweet_nutr_us = (
            min(1.0, self._sweet_state + 0.80 * self._amino_state + 0.70 * self._fatty_state + 0.55 * self._low_salt_state + 0.30 * self._carb_state)
            / (1.0 + 2.2 * i_hard)
        )
        osm_raw = float(osmolality_mOsm)
        osm_f = osm_raw if math.isfinite(osm_raw) else 310.0
        water_us = self._water_state * float(np.clip((osm_f - 292.0) / 35.0, 0.25, 1.40))
        punish_us = min(1.0, max(self._bitter_state, self._high_salt_state, self._sour_state, self._noci_state))

        a_sez = -math.expm1(-1.0 / c.sez_relay_tau_ms)
        self._us_sweet_stm += a_sez * (sweet_nutr_us - self._us_sweet_stm)
        self._us_water_stm += a_sez * (min(1.0, water_us) - self._us_water_stm)
        self._us_punish += a_sez * (punish_us - self._us_punish)

        if c.enable_diagnostic_direct_dan_us:
            g_pam_sweet = c.dan_pam_sweet_stm_ns * self._us_sweet_stm
            g_pam_water = c.dan_pam_water_ns * self._us_water_stm
            g_ppl1 = c.dan_ppl1_punish_ns * self._us_punish
            if use_batch:
                buf_c[sm["oa_vuma"]] = float(2.4 * self._us_sweet_stm) if self._us_sweet_stm > 1e-4 else 0.0
                buf_c[sm["pam_sweet_stm"]] = float(g_pam_sweet) if g_pam_sweet > 1e-4 else 0.0
                buf_c[sm["pam_water"]] = float(g_pam_water) if g_pam_water > 1e-4 else 0.0
                buf_c[sm["ppl1_punish"]] = float(g_ppl1) if g_ppl1 > 1e-4 else 0.0
            else:
                if len(b["oa_vuma"]) > 0 and self._us_sweet_stm > 1e-4:
                    engine.add_external_conductance(b["oa_vuma"], g_exc_nS=float(2.4 * self._us_sweet_stm))
                if len(b["pam_sweet_stm"]) > 0 and g_pam_sweet > 1e-4:
                    engine.add_external_conductance(b["pam_sweet_stm"], g_exc_nS=float(g_pam_sweet))
                if len(b["pam_water"]) > 0 and g_pam_water > 1e-4:
                    engine.add_external_conductance(b["pam_water"], g_exc_nS=float(g_pam_water))
                if len(b["ppl1_punish"]) > 0 and g_ppl1 > 1e-4:
                    engine.add_external_conductance(b["ppl1_punish"], g_exc_nS=float(g_ppl1))
        else:
            # Default: zero direct US -> DAN bypass; primary GRNs/nociceptors recruit DANs via SEZ/VNC CSR pathways.
            g_pam_sweet = 0.0
            g_pam_water = 0.0
            g_ppl1 = 0.0
            if use_batch:
                buf_c[sm["oa_vuma"]] = 0.0
                buf_c[sm["pam_sweet_stm"]] = 0.0
                buf_c[sm["pam_water"]] = 0.0
                buf_c[sm["ppl1_punish"]] = 0.0

        return {
            "g_grn_sweet_nS": g_lb1,
            "g_bm_labellar_outer_nS": g_bm_outer,
            "g_tpmn_peg_inner_nS": g_tpmn_inner,
            "nompc_hardness_inh": i_hard,
            "g_grn_water_nS": g_lb3,
            "g_grn_bitter_nS": g_lb2,
            "g_grn_yeast_salt_nS": g_lb4,
            "g_grn_pharyngeal_nS": g_phg,
            "g_pheromone_f_nS": g_pher_f,
            "g_pheromone_m_nS": g_pher_m,
            "g_nociceptor_nS": g_noci,
            "g_pam_nS": max(g_pam_sweet, g_pam_water),
            "g_pam_sweet_stm_nS": g_pam_sweet,
            "g_pam_water_nS": g_pam_water,
            "g_ppl1_nS": g_ppl1,
            "heat_nociception_effective": noci_in,
        }

    @torch.no_grad()
    def step_1ms(
        self,
        engine: Any,
        *,
        odor: np.ndarray | Mapping[str, Any] | None = None,
        temperature_c: float = 23.0,
        humidity_rel: float = 0.55,
        tactile: np.ndarray | Sequence[float] | None = None,
        sugar: float = 0.0,
        water: float = 0.0,
        bitter: float = 0.0,
        salt_mM: float = 0.0,
        amino_acid: float = 0.0,
        fatty_acid: float = 0.0,
        sour_acid: float = 0.0,
        carbonation: float = 0.0,
        tarsal_taste: np.ndarray | Sequence[float] | None = None,
        tarsal_sweet: np.ndarray | Sequence[float] | None = None,
        tarsal_bitter: np.ndarray | Sequence[float] | None = None,
        female_pheromone_7_11_hd: float = 0.0,
        male_pheromone_7_t: float = 0.0,
        heat_nociception: float = 0.0,
        protein_hunger: float = 0.35,
        salt_hunger: float = 0.35,
        osmolality_mOsm: float = 310.0,
        per_contact_gate: float = 1.0,
        swallowing_gate: float = 0.0,
        food_hardness: float = 0.20,
        head_dust: float = 0.0,
        abdomen_dust: float = 0.0,
        thorax_dust: float = 0.0,
        wing_dust: float = 0.0,
        bristle_touch: Mapping[str, float] | np.ndarray | Sequence[float] | None = None,
        circadian_orn_gain: float = 1.0,
        sensory_gate: float = 1.0,
        wind_vec: Sequence[float] | None = None,
        ant_angles_rad: Sequence[float] | None = None,
        antenna_angles_rad: Sequence[float] | None = None,
        jh_or47b_gain: float = 1.0,
        leg_contact_gates: Sequence[float] | np.ndarray | None = None,
        custom_currents_pA: Mapping[int | str, float] | None = None,
        return_metrics: bool = True,
    ) -> dict[str, Any]:
        """Advance stereo olfaction, 7-VP thermo/hygro, somatotopic touch, 5-organ taste & natural RL by `1 ms`."""
        self._ensure_engine_bindings(engine)

        olf_info = self._step_olfaction_1ms(
            engine,
            odor=odor,
            wind_vec=wind_vec,
            ant_angles_rad=ant_angles_rad,
            antenna_angles_rad=antenna_angles_rad,
            jh_or47b_gain=jh_or47b_gain,
            protein_hunger=protein_hunger,
            circadian_orn_gain=circadian_orn_gain,
            sensory_gate=sensory_gate,
        )
        th_info = self._step_thermo_hygro_tactile_1ms(
            engine,
            temperature_c=temperature_c,
            humidity_rel=humidity_rel,
            tactile=tactile,
            head_dust=head_dust,
            wind_vec=wind_vec,
        )
        bm_info = self._step_bristle_somatosensory_1ms(
            engine,
            bristle_touch=bristle_touch,
            tactile=tactile,
            head_dust=head_dust,
            abdomen_dust=abdomen_dust,
            thorax_dust=thorax_dust,
            wing_dust=wing_dust,
        )
        rl_info = self._step_gustation_pheromones_and_rl_1ms(
            engine,
            sugar=sugar,
            water=water,
            bitter=bitter,
            salt_mM=salt_mM,
            amino_acid=amino_acid,
            fatty_acid=fatty_acid,
            sour_acid=sour_acid,
            carbonation=carbonation,
            tarsal_taste=tarsal_taste,
            tarsal_sweet=tarsal_sweet,
            tarsal_bitter=tarsal_bitter,
            female_pheromone_7_11_hd=female_pheromone_7_11_hd,
            male_pheromone_7_t=male_pheromone_7_t,
            heat_nociception=heat_nociception,
            temperature_c=temperature_c,
            protein_hunger=protein_hunger,
            salt_hunger=salt_hunger,
            osmolality_mOsm=osmolality_mOsm,
            per_contact_gate=per_contact_gate,
            swallowing_gate=swallowing_gate,
            food_hardness=food_hardness,
            wing_dust=wing_dust,
            leg_contact_gates=leg_contact_gates,
        )

        if self._world_all_idx_gpu is not None and self._world_g_buf_gpu is not None:
            if hasattr(self, "_world_g_buf_cpu_t"):
                self._world_g_buf_gpu.copy_(self._world_g_buf_cpu_t, non_blocking=True)
            else:
                self._world_g_buf_gpu.copy_(torch.from_numpy(self._world_g_buf_cpu), non_blocking=True)
            g_flat_all = self._world_g_buf_gpu.index_select(0, self._world_all_slot_gpu)
            engine.add_external_conductance(self._world_all_idx_gpu, g_exc_nS=g_flat_all)

        n_custom = 0
        if custom_currents_pA:
            for key, current_val in custom_currents_pA.items():
                cur = float(current_val)
                if not math.isfinite(cur) or cur == 0.0:
                    continue
                if isinstance(key, (int, np.integer)):
                    idx = np.array([int(key)], dtype=np.int64)
                else:
                    idx = np.asarray(engine.resolve_indices(str(key)), dtype=np.int64)
                if len(idx) > 0:
                    engine.add_external_current_pA(idx, cur)
                    n_custom += len(idx)

        if not return_metrics:
            return {}

        return {
            **olf_info,
            **th_info,
            **bm_info,
            **rl_info,
            "n_custom_current_targets": n_custom,
        }
