"""Glia, Metabolic ATP/Lactate Shuttle & Sleep Homeostasis Engine (`GliaMetabolismSleepEngine`).

Models the ~15,400 adult *Drosophila melanogaster* CNS glial cells (astrocyte-like,
cortex, and ensheathing/surface glia), whole-CNS metabolic energy homeostasis, and the
homeostatic `R5 (ER5) -> ExR1 -> dFB` (`Sandman` K2P) sleep switch on `engine.device`
using 100% vectorized `O(N)` PyTorch operations.

Biophysical foundations:
  1. **16-Region Glial Syncytium & Extracellular `[K+]_o` Spatial Buffering**
     (Kremer et al., *Glia* 2017; Melom & Littleton, *eLife* 2013):
       - Partitions every neuron `0..N-1` in `lite_6k`, `fast_75k`, or `full_malecns`
         into 16 anatomical CNS compartments (`OL_L`, `OL_R`, `AL_L`, `AL_R`, `MB_L`,
         `MB_R`, `CX`, `LAL_L`, `LAL_R`, `Protocerebrum`, `SEZ`, `Neck`, `VNC_T1`,
         `VNC_T2`, `VNC_T3`, `VNC_Abd`).
       - Tracks regional extracellular `[K+]_o` (resting `4.5 mM`) under spiking/graded
         K+ efflux, glial `Kir` + `Na+/K+-ATPase` clearance (`tau_clear ~ 600 ms`), and
         gap-junctional (`Innexin`) syncytial diffusion across neighboring neuropils.
       - Computes exact Nernst reversal shift `dE_K = 25.7 mV * ln([K+]_o / 4.5)` at
         25 C (`RT/F = 25.7 mV`) and injects the resulting depolarizing current into
         `engine` whenever `[K+]_o > 4.55 mM`.

  2. **Glia-to-Neuron Alanine/Lactate Shuttle & Per-Neuron `ATP` / `K_ATP` Fatigue**
     (Volkenhoff et al., *Cell Metab* 2015; Placais & Preat, *Science* 2013;
     Placais et al., *eLife* 2017):
       - Tracks per-neuron normalized `[ATP]_i` (`1.0` = `2.5 mM` rest, floor `0.15`)
         and regional glial glycogen/lactate reserve `G_lactate` (`1.0` rest).
       - Action potentials (`Na+/K+-ATPase` pump load), graded release, and synaptic
         conductances consume neuronal `ATP`; astrocyte/cortex glia sense regional
         `[K+]_o` & synaptic uptake (plus `DPM` upregulation in `MB_L`/`MB_R`) to
         shuttle alanine/lactate (`J_shuttle`) for mitochondrial ATP recovery.
       - Sustained extreme firing dropping `[ATP]_i < 0.88` opens metabolic `K_ATP`
         potassium channels (`g_katp_nS = g_katp_max * relu(0.88 - atp)`), naturally
         hyperpolarizing fatigued neurons via an authentic stamina ceiling.
       - Exposes `atp_ltm_gate` in `[0, 1]` to metabolically gate `Orb2` long-term
         memory consolidation.

  3. **Homeostatic Sleep Pressure & `R5 -> ExR1 -> dFB` (`Sandman` K2P) Sleep Switch**
     (Pimentel et al., *Nature* 2016; Donlea et al., *Neuron* 2018;
     Kempf et al., *Nature* 2019):
       - Discovers real `MaleCNS v1.0` sleep-promoting dorsal Fan-Shaped Body
         (`FB6*`, `FB7*`, `FB8*`), `ExR1`, and Ellipsoid Body `R5` (`ER5`) neurons
         (with automatic homologous `ExR2`/`ExR3`/`ER*` fallback on `lite_6k`).
       - Accumulates waking `sleep_pressure` in `[0, 1]` from cumulative waking
         synaptic/metabolic `ROS/NADPH` load (`Shaker Kv-beta Hyperkinetic` sensor).
       - Rising `sleep_pressure` drives `Sandman` K2P leak internalization on
         `dFB / ExR1 / ER5`, toggling them from silent `DOWN` state into tonic `UP`
         firing and damping locomotor/arousal DNs.
       - `is_sleeping=True` clears `sleep_pressure`, accelerates glial `[K+]_o` and
         waste clearance (`2.5x` glymphatic/convective clearance), and restores
         neuronal `ATP` and glial glycogen reserves.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

if sys.platform == "win32":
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

if TYPE_CHECKING:
    from flynet.core.malecns_engine import MaleCNSEngine


@torch.jit.script
def _fused_glia_neuron_step(
    sp: torch.Tensor,
    graded: torch.Tensor,
    g_ach_1d: torch.Tensor,
    v_s: torch.Tensor,
    v_d: torch.Tensor,
    is_graded: torch.Tensor,
    inv_g_ld_norm: torch.Tensor,
    neuron_region_id: torch.Tensor,
    delta_ek_active: torch.Tensor,
    g_k_leak: torch.Tensor,
    shuttle_reg: torch.Tensor,
    atp: torch.Tensor,
    g_katp_nS: torch.Tensor,
    g_katp_max: torch.Tensor,
    c_eff_over_dt: torch.Tensor,
    inv_c_eff_dt: torch.Tensor,
    i_total_pA: torch.Tensor,
    k_graded_weight: float,
    atp_cost_spike: float,
    atp_cost_graded_dt: float,
    atp_cost_syn_dt: float,
    atp_rec_scale: float,
    atp_rest: float,
    atp_floor: float,
    katp_atp_thresh: float,
    e_k: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TorchScript-fused O(N) neuronal ATP, K_ATP fatigue & Nernst [K+]_o ionic current kernel."""
    v_act = torch.where(is_graded, v_d, v_s)
    syn_norm_i = torch.clamp(g_ach_1d * inv_g_ld_norm, max=12.0)
    atp_spend_i = atp_cost_spike * sp + atp_cost_graded_dt * graded + atp_cost_syn_dt * syn_norm_i

    shuttle_per_neuron = shuttle_reg.index_select(0, neuron_region_id)
    atp_rec_i = atp_rec_scale * shuttle_per_neuron * torch.clamp(atp_rest - atp, min=0.0)
    atp_n = torch.clamp(atp + atp_rec_i - atp_spend_i, atp_floor, atp_rest)

    atp_def = torch.clamp(katp_atp_thresh - atp_n, min=0.0)
    g_katp_new = g_katp_max * atp_def
    g_katp_eff = c_eff_over_dt * (1.0 - torch.exp(-(g_katp_new * inv_c_eff_dt)))
    i_katp_pA = g_katp_eff * (e_k - v_act)
    i_k_ext_pA = g_k_leak * delta_ek_active.index_select(0, neuron_region_id)

    atp.copy_(atp_n)
    g_katp_nS.copy_(g_katp_new)
    i_total_pA.copy_(i_k_ext_pA + i_katp_pA)
    return v_act, atp_spend_i.mean(), torch.clamp(atp_rest - atp_n.mean(), min=0.0)

# ---------------------------------------------------------------------------
# 16 Canonical Drosophila CNS Glial Compartments (~15,400 Total CNS Glia)
# ---------------------------------------------------------------------------
CNS_GLIAL_REGIONS: Final[tuple[str, ...]] = (
    "OL_L",           # 0: Left Optic Lobe
    "OL_R",           # 1: Right Optic Lobe
    "AL_L",           # 2: Left Antennal Lobe
    "AL_R",           # 3: Right Antennal Lobe
    "MB_L",           # 4: Left Mushroom Body
    "MB_R",           # 5: Right Mushroom Body
    "CX",             # 6: Central Complex
    "LAL_L",          # 7: Left Lateral Accessory Lobe
    "LAL_R",          # 8: Right Lateral Accessory Lobe
    "Protocerebrum",  # 9: Central Protocerebrum (SLP/SIP/SMP/LH/VLP/AOTU/WED)
    "SEZ",            # 10: Subesophageal Zone / Gnathal Ganglia
    "Neck",           # 11: Cervical Connective (DNs / ANs)
    "VNC_T1",         # 12: Prothoracic Neuromere (T1)
    "VNC_T2",         # 13: Mesothoracic Neuromere (T2 / Wing / Haltere)
    "VNC_T3",         # 14: Metathoracic Neuromere (T3)
    "VNC_Abd",        # 15: Abdominal Neuromere (Abd)
)
REGION_NAME_TO_ID: Final[dict[str, int]] = {
    name: idx for idx, name in enumerate(CNS_GLIAL_REGIONS)
}
NUM_GLIAL_REGIONS: Final[int] = len(CNS_GLIAL_REGIONS)

# Kremer et al. (2017 Glia) regional adult Drosophila CNS glial census (~15,400 total)
REGION_GLIAL_COUNTS: Final[tuple[int, ...]] = (
    3200,  # OL_L
    3200,  # OL_R
    420,   # AL_L
    420,   # AL_R
    580,   # MB_L
    580,   # MB_R
    560,   # CX
    300,   # LAL_L
    300,   # LAL_R
    2100,  # Protocerebrum
    900,   # SEZ
    240,   # Neck
    720,   # VNC_T1
    860,   # VNC_T2
    640,   # VNC_T3
    380,   # VNC_Abd
)
TOTAL_CNS_GLIA: Final[int] = sum(REGION_GLIAL_COUNTS)  # 15,400

# Kremer et al. (2017 Glia) 4 canonical Drosophila CNS glial subtypes summing to 15,400 cells
GLIAL_SUBTYPE_NAMES: Final[tuple[str, ...]] = ("ALG", "EG", "CG", "PG_SPG")
GLIAL_SUBTYPE_SHARES: Final[dict[str, float]] = {
    "ALG": 0.24,     # Astrocyte-like glia (neuropil Eaat1/Gat + K+ + Ca2+->Spatzle)
    "EG": 0.35,      # Ensheathing glia (inter-neuropil diffusion barrier)
    "CG": 0.20,      # Cortex glia (somatic K+ buffering + glycolysis/lactate shuttle)
    "PG_SPG": 0.21,  # Perineurial 17% + Subperineurial 4% surface Blood-Brain Barrier
}
GLIAL_SUBTYPE_COUNTS: Final[dict[str, int]] = {
    "ALG": 3696,
    "EG": 5390,
    "CG": 3080,
    "PG_SPG": 3234,
}
# Regional tagma mapping for the 16 CNS glial compartments (`0=Head`, `1=Thorax`, `2=Abdomen`)
REGION_TAGMA_IDS: Final[tuple[int, ...]] = (
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  # 0..10: OL_L..SEZ -> Head
    1, 1, 1, 1,                       # 11..14: Neck, VNC_T1..T3 -> Thorax
    2,                                # 15: VNC_Abd -> Abdomen
)
# Anatomical subtype enrichment matrix (16 regions x 4 subtypes: ALG, EG, CG, PG_SPG)
_REGION_SUBTYPE_ENRICHMENT: Final[tuple[tuple[float, float, float, float], ...]] = (
    (1.10, 1.10, 1.15, 1.05),  # 0: OL_L
    (1.10, 1.10, 1.15, 1.05),  # 1: OL_R
    (1.20, 1.25, 0.95, 1.00),  # 2: AL_L
    (1.20, 1.25, 0.95, 1.00),  # 3: AL_R
    (1.15, 1.00, 1.25, 1.00),  # 4: MB_L
    (1.15, 1.00, 1.25, 1.00),  # 5: MB_R
    (1.20, 1.20, 1.00, 0.95),  # 6: CX
    (1.00, 1.00, 0.95, 0.95),  # 7: LAL_L
    (1.00, 1.00, 0.95, 0.95),  # 8: LAL_R
    (1.00, 1.15, 1.15, 1.00),  # 9: Protocerebrum
    (0.95, 0.95, 1.00, 1.00),  # 10: SEZ
    (0.25, 1.50, 0.15, 1.15),  # 11: Neck (ensheathed tract, minimal somata/synapses)
    (1.10, 0.95, 1.05, 1.05),  # 12: VNC_T1
    (1.15, 1.00, 1.10, 1.05),  # 13: VNC_T2
    (1.10, 0.95, 1.05, 1.05),  # 14: VNC_T3
    (0.90, 0.90, 1.00, 1.05),  # 15: VNC_Abd
)

# Anatomical Innexin gap-junctional glial syncytium adjacency pairs
_SYNCYTIUM_EDGES: Final[tuple[tuple[str, str, float], ...]] = (
    ("OL_L", "Protocerebrum", 0.50),
    ("OL_R", "Protocerebrum", 0.50),
    ("AL_L", "Protocerebrum", 0.70),
    ("AL_R", "Protocerebrum", 0.70),
    ("AL_L", "MB_L", 0.60),
    ("AL_R", "MB_R", 0.60),
    ("AL_L", "SEZ", 0.50),
    ("AL_R", "SEZ", 0.50),
    ("MB_L", "Protocerebrum", 0.80),
    ("MB_R", "Protocerebrum", 0.80),
    ("MB_L", "CX", 0.55),
    ("MB_R", "CX", 0.55),
    ("MB_L", "LAL_L", 0.45),
    ("MB_R", "LAL_R", 0.45),
    ("CX", "Protocerebrum", 0.90),
    ("CX", "LAL_L", 0.75),
    ("CX", "LAL_R", 0.75),
    ("LAL_L", "Protocerebrum", 0.75),
    ("LAL_R", "Protocerebrum", 0.75),
    ("LAL_L", "LAL_R", 0.65),
    ("LAL_L", "SEZ", 0.55),
    ("LAL_R", "SEZ", 0.55),
    ("Protocerebrum", "SEZ", 0.85),
    ("SEZ", "Neck", 0.60),
    ("Neck", "VNC_T1", 0.60),
    ("VNC_T1", "VNC_T2", 0.85),
    ("VNC_T2", "VNC_T3", 0.85),
    ("VNC_T3", "VNC_Abd", 0.75),
)

# Cell-type prefix tuples for anatomical compartment assignment
_OL_PREFIXES: Final[tuple[str, ...]] = (
    "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8",
    "L1", "L2", "L3", "L4", "L5",
    "Mi", "Tm", "T4", "T5", "LC", "LPLC", "VS", "HS", "LPT", "Lawf", "Dm",
)
_MB_PREFIXES: Final[tuple[str, ...]] = (
    "KC", "MBON", "PAM", "PPL1", "PPL2", "MB-", "MB_",
)
_CX_PREFIXES: Final[tuple[str, ...]] = (
    "EPG", "Delta7", "PEN", "PEG", "PFL", "PFN", "PFR", "PFG",
    "FB", "FC", "FR", "FS", "ER", "ExR", "EL", "hDelta", "vDelta",
    "IbSpsP", "SpsP", "LPsP", "GLNO", "LNO",
)
_AL_PREFIXES: Final[tuple[str, ...]] = (
    "ORN", "VP", "vPN", "lPN", "adPN", "mPN", "mALT", "lLN", "vLN", "ALLN", "AL-", "AL_",
)
_LAL_PREFIXES: Final[tuple[str, ...]] = ("LAL", "PS", "VES")
_SEZ_PREFIXES: Final[tuple[str, ...]] = (
    "GRN", "GNG", "SEZ", "AMMC", "JO", "OCG", "Fdg", "MN_PER",
)

# Default biophysical parameters
GLIA_METABOLISM_SLEEP_DEFAULTS: Final[dict[str, float]] = {
    "dt_ms": 1.0,
    # 1. Extracellular [K+]_o spatial buffering (Kremer 2017; Melom & Littleton 2013)
    "k_ext_rest_mM": 4.5,
    "k_ext_thresh_mM": 4.55,
    "k_ext_min_mM": 3.5,
    "k_ext_max_mM": 45.0,          # Allows >30 mM anoxic/CTmax spreading-depolarization coma (Armstrong 2011)
    "nernst_rt_f_mV": 25.52,         # RT/F at 23 C (296.15 K), scaled live by (T_body + 273.15) / 296.15
    "ct_max_c": 38.8,                # Critical thermal maximum for Drosophila CNS spreading depolarization
    "ct_min_c": 6.0,                 # Critical chill-coma spreading depolarization onset (MacMillan 2015)
    "tau_k_clear_ms": 600.0,         # Glial Kir + Na+/K+-ATPase clearance time constant
    "sleep_clearance_mult": 2.5,     # 2.5x glymphatic/convective clearance during sleep
    "k_sync_diff_rate_ms": 0.0012,   # Resting intact Innexin gap-junctional syncytial diffusion rate (ms^-1)
    "eg_barrier_eta": 0.72,          # EG barrier attenuation factor (1.0 intact -> 0.28x base; 0.15 ablated -> 3.18x)
    "k_sync_base_ms": 0.0042857143,  # Ungated base syncytium rate = 0.0012 / (1 - 0.72)
    "k_cn_couple_ms": 0.0008,        # Cortex-neuropil [K+]_o coupling across EG sheath (ms^-1)
    # 1b. Astrocyte-like (ALG) Eaat1 (Glu) & Gat (GABA) uptake/spillover (Stork 2014; Muthukumar 2014)
    "eaat1_scale": 1.0,              # Genetic/pharmacological Eaat1 transporter activity multiplier
    "gat_scale": 1.0,                # Genetic/pharmacological Gat transporter activity multiplier
    "eaat1_vmax_ms": 0.045,          # Eaat1 Michaelis-Menten Vmax (tau ~ 18 ms)
    "gat_vmax_ms": 0.036,            # Gat Michaelis-Menten Vmax (tau ~ 24 ms)
    "k_rel_glu_ms": 0.012,           # Regional glutamatergic synaptic cleft accumulation rate (ms^-1)
    "k_rel_gaba_ms": 0.010,          # Regional GABAergic synaptic cleft accumulation rate (ms^-1)
    "d_nt_diff_ms": 0.0025,          # Inter-neuropil Glu/GABA diffusion rate across L_EG (ms^-1)
    "nt_spill_thresh": 0.35,         # Ambient spillover onset threshold (0.0 spillover at quiet rest)
    "gamma_k_efflux_mM": 0.032,      # Regional [K+]_o efflux per spike/neuron/ms
    "k_graded_weight": 0.35,         # Relative K+ efflux weight of graded vesicular activity
    "k_leak_fraction": 0.65,         # K+ fraction of somatic leak for Nernst dE_K current
    # 2. Glia-to-neuron alanine/lactate shuttle & ATP / K_ATP fatigue (Volkenhoff 2015; Placais 2013/2017)
    "atp_rest": 1.0,                 # Normalized 1.0 == 2.5 mM intracellular ATP
    "atp_floor": 0.15,
    "atp_cost_spike": 0.0045,        # ATP fraction consumed per action potential (Na+/K+ pump)
    "atp_cost_graded": 0.0012,       # ATP fraction consumed per unit graded release per ms
    "atp_cost_syn": 0.00014,         # ATP fraction consumed per ms per normalized synaptic g_ach/g_ld
    "atp_recovery_rate_ms": 0.00060, # Basal mitochondrial ATP recovery rate (ms^-1)
    "atp_sleep_recovery_mult": 2.5,  # Sleep ATP restoration speedup
    "shuttle_k_gain": 0.45,          # Astrocyte [K+]_o sensing boost to lactate shuttle
    "shuttle_syn_gain": 0.25,        # Synaptic uptake sensing boost to lactate shuttle
    "shuttle_dpm_gain": 0.65,        # DPM consolidation pyruvate/lactate boost in MB (Placais 2017)
    "lactate_rest": 1.0,
    "lactate_floor": 0.10,
    "lactate_deplete_rate_ms": 0.00035,
    "lactate_refill_rate_ms": 0.00025,
    "lactate_sleep_refill_mult": 3.0,
    "katp_atp_thresh": 0.88,         # K_ATP opening threshold (ATP < 0.88)
    "katp_g_rel_max": 6.0,           # g_katp_max = katp_g_rel_max * g_ls (nS)
    "ltm_gate_half_atp": 0.72,       # Placais & Preat 2013 LTM metabolic gating midpoint
    "ltm_gate_slope": 0.06,
    # 3. Homeostatic sleep pressure & R5 -> ExR1 -> dFB Sandman K2P switch (Pimentel 2016; Donlea 2018; Kempf 2019)
    "tau_ros_wake_s": 120.0,
    "tau_ros_sleep_s": 2.0,
    "k_ros_act": 2.5,                # Waking spiking/graded ROS production
    "k_ros_reg_peak": 1.2,           # Peak regional burst ROS production
    "k_ros_atp": 4.0,                # Mitochondrial ATP-turnover ROS production
    "k_sp_base_s": 0.0004,           # Basal waking sleep pressure drift (s^-1)
    "k_sp_ros_s": 0.06,              # Hyperkinetic ROS/NADPH -> sleep pressure coupling (s^-1)
    "k_sp_act_s": 0.65,              # Whole-CNS waking synaptic/spike sleep-need load (s^-1)
    "k_sp_reg_peak_s": 0.20,         # Local intense burst sleep-need contribution (s^-1)
    "k_sp_atp_s": 0.35,              # Energy-deficit sleep pressure contribution (s^-1)
    "tau_sleep_clear_s": 4.0,        # Sleep pressure clearance time constant during sleep (s)
    "sandman_sp_half": 0.48,         # Sleep pressure midpoint for Sandman K2P endocytosis
    "sandman_sp_slope": 0.12,        # Sigmoid steepness of Sandman K2P internalization
    "sandman_g_rel_max": 2.20,       # Max Sandman K2P conductance relative to (g_ls + g_ld)
    "sandman_tau_s": 2.5,            # Dynamic Dop1R2-exocytosis vs sleep-endocytosis K2P trafficking (Pimentel 2016)
    "exr2_da_wake_gain": 2.40,       # Wake-promoting ExR2/PPM3 Dop1R2 -> Sandman exocytosis gain
    "auto_sleep_enter_sp": 0.72,     # Autonomous hysteretic sleep entry threshold
    "auto_sleep_exit_sp": 0.18,      # Autonomous hysteretic sleep wake threshold
    "dfb_pacemaker_mV": 18.0,        # Constitutive inward drive on dFB/ExR1/ER5 (mV * g_tot = pA)
    "er5_delta_freq_hz": 1.05,       # Raccuglia et al. (2019) ~1 Hz ER5 slow-wave sleep delta oscillation
    "pes_freq_hz": 0.50,             # van Alphen et al. (Sci. Adv. 2021) ~0.5 Hz deep-sleep Proboscis Extension Sleep
    "dfb_ros_boost": 0.35,           # Kempf 2019 Hyperkinetic ROS excitability gain
    "tau_dfb_rate_ms": 100.0,        # EMA time constant for dFB firing rate readout (ms)
    "arousal_damp_g_rel": 0.90,      # Mild DN locomotor damping conductance rel. to g_ls when dFB active / sleeping
}


def _build_syncytium_adjacency(device: torch.device) -> torch.Tensor:
    """Build symmetric base adjacency matrix `(16, 16)` for dynamic EG-gated Laplacian `L_EG`."""
    adj = np.zeros((NUM_GLIAL_REGIONS, NUM_GLIAL_REGIONS), dtype=np.float32)
    for src, dst, weight in _SYNCYTIUM_EDGES:
        i = REGION_NAME_TO_ID[src]
        j = REGION_NAME_TO_ID[dst]
        adj[i, j] = float(weight)
        adj[j, i] = float(weight)
    return torch.from_numpy(adj).to(device=device, dtype=torch.float32)


def _build_syncytium_laplacian(device: torch.device) -> torch.Tensor:
    """Build symmetric gap-junctional diffusion Laplacian `(16, 16)` conserving total K+."""
    adj = _build_syncytium_adjacency(device)
    return adj - torch.diag(adj.sum(dim=1))


def _partition_neurons_to_16_regions(engine: MaleCNSEngine) -> np.ndarray:
    """Map every neuron `0..N-1` onto one of the 16 canonical CNS glial compartments."""
    n = engine.num_neurons
    region_id = np.full(n, REGION_NAME_TO_ID["Protocerebrum"], dtype=np.int64)

    t = engine.tables_np
    scs = engine.superclasses
    cts = engine.cell_types
    sides = engine.sides
    insts = getattr(engine, "_instances", [""] * n)

    mn_leg = t["mn_leg_id"] if "mn_leg_id" in t else np.full(n, -1, dtype=np.int64)
    sn_leg = t["sn_leg_id"] if "sn_leg_id" in t else np.full(n, -1, dtype=np.int64)
    pos_um = t["pos_um"] if "pos_um" in t else None

    sez_set = set(int(x) for x in t["idx_SEZ"]) if "idx_SEZ" in t else set()
    mb_set: set[int] = set()
    for key in ("idx_KC", "idx_MBON", "idx_DAN", "idx_APL", "idx_DPM"):
        if key in t:
            mb_set.update(int(x) for x in t[key])
    al_set: set[int] = set()
    for key in ("idx_ORN", "idx_VP"):
        if key in t:
            al_set.update(int(x) for x in t[key])

    ol_l, ol_r = REGION_NAME_TO_ID["OL_L"], REGION_NAME_TO_ID["OL_R"]
    al_l, al_r = REGION_NAME_TO_ID["AL_L"], REGION_NAME_TO_ID["AL_R"]
    mb_l, mb_r = REGION_NAME_TO_ID["MB_L"], REGION_NAME_TO_ID["MB_R"]
    cx_id = REGION_NAME_TO_ID["CX"]
    lal_l, lal_r = REGION_NAME_TO_ID["LAL_L"], REGION_NAME_TO_ID["LAL_R"]
    proto_id = REGION_NAME_TO_ID["Protocerebrum"]
    sez_id = REGION_NAME_TO_ID["SEZ"]
    neck_id = REGION_NAME_TO_ID["Neck"]
    t1_id = REGION_NAME_TO_ID["VNC_T1"]
    t2_id = REGION_NAME_TO_ID["VNC_T2"]
    t3_id = REGION_NAME_TO_ID["VNC_T3"]
    abd_id = REGION_NAME_TO_ID["VNC_Abd"]

    for i in range(n):
        sc = scs[i]
        ct = cts[i]
        is_r = sides[i] == "R"

        # 1. Optic Lobes (L / R)
        if sc in (
            "ol_sensory",
            "ol_intrinsic",
            "visual_projection",
            "visual_projection_tbc",
            "visual_centrifugal",
        ) or ct.startswith(_OL_PREFIXES):
            region_id[i] = ol_r if is_r else ol_l
            continue

        # 2. Cervical Connective / Neck (Descending & Ascending tracts)
        if sc in (
            "descending_neuron",
            "ascending_neuron",
            "sensory_descending",
            "efferent_descending",
            "sensory_ascending",
            "sensory_ascending_tbc",
            "efferent_ascending",
        ) or ct.startswith(("DN", "AN")):
            region_id[i] = neck_id
            continue

        # 3. Ventral Nerve Cord (T1, T2, T3, Abd)
        if sc.startswith("vnc"):
            leg = int(mn_leg[i]) if int(mn_leg[i]) >= 0 else int(sn_leg[i])
            if leg in (0, 2):  # T1_L, T1_R
                region_id[i] = t1_id
                continue
            if leg in (1, 3):  # T2_L, T2_R
                region_id[i] = t2_id
                continue
            if leg in (4, 5):  # T3_L, T3_R
                region_id[i] = t3_id
                continue

            low = (ct + " " + insts[i]).lower()
            if any(k in low for k in ("abd", "anm", "abn", "ovipos", "genit")):
                region_id[i] = abd_id
                continue
            if any(k in low for k in ("ttmn", "psi", "dlm", "dvm", "wing", "haltere", "meso")):
                region_id[i] = t2_id
                continue

            if pos_um is not None:
                z = float(pos_um[i, 2])
                if not math.isnan(z):
                    if z < 640.0:
                        region_id[i] = t1_id
                    elif z < 870.0:
                        region_id[i] = t2_id
                    elif z < 1005.0:
                        region_id[i] = t3_id
                    else:
                        region_id[i] = abd_id
                    continue

            region_id[i] = t2_id
            continue

        # 4. Mushroom Bodies (L / R)
        if i in mb_set or ct.startswith(_MB_PREFIXES) or ct in ("APL", "DPM"):
            region_id[i] = mb_r if is_r else mb_l
            continue

        # 5. Central Complex (CX)
        if ct.startswith(_CX_PREFIXES):
            region_id[i] = cx_id
            continue

        # 6. Antennal Lobes (L / R)
        if (
            i in al_set
            or ct.startswith(_AL_PREFIXES)
            or "_adPN" in ct
            or "_lPN" in ct
            or "_l2PN" in ct
            or "_vPN" in ct
        ):
            region_id[i] = al_r if is_r else al_l
            continue

        # 7. Lateral Accessory Lobes (L / R)
        if ct.startswith(_LAL_PREFIXES) or "LAL" in ct:
            region_id[i] = lal_r if is_r else lal_l
            continue

        # 8. Subesophageal Zone (SEZ)
        if (
            i in sez_set
            or sc in ("cb_motor", "ENS", "cb_sensory", "cb_sensory_tbc")
            or ct.startswith(_SEZ_PREFIXES)
        ):
            region_id[i] = sez_id
            continue

        # 9. Central Protocerebrum (all remaining central-brain neurons)
        region_id[i] = proto_id

    return region_id


def _discover_sleep_circuit_indices(
    engine: MaleCNSEngine,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Discover real MaleCNS v1.0 `dFB` (`FB6*`/`FB7*`/`FB8*`), `ExR1`, and `R5` (`ER5`) neurons.

    On `fast_75k` and `full_malecns`, returns the exact traced MaleCNS v1.0 sleep-homeostat
    neurons (`~185 dFB`, `4 ExR1`, `21 ER5`). On `lite_6k` where `FB6-8`/`ExR1`/`ER5` are
    pruned from the 6k subcircuit, falls back cleanly to homologous Ellipsoid Body extrinsic
    and ring sleep-modulatory neurons (`ExR2`/`ExR3`/`ER6`/`ER2*`/`ER4*`).
    """
    n = engine.num_neurons
    cts = engine.cell_types
    fws = getattr(engine, "_flywire_types", [""] * n)

    dfb_list: list[int] = []
    exr1_list: list[int] = []
    er5_list: list[int] = []

    for i in range(n):
        ct = cts[i]
        fw = fws[i]
        if ct.startswith(("FB6", "FB7", "FB8")) or fw.startswith(("FB6", "FB7", "FB8")):
            dfb_list.append(i)
        if ct.startswith("ExR1") or fw.startswith("ExR1"):
            exr1_list.append(i)
        if ct.startswith("ER5") or fw.startswith("ER5"):
            er5_list.append(i)

    uses_fallback = False
    if not dfb_list and not exr1_list and not er5_list:
        # `lite_6k` homologous CX/EB sleep-regulatory fallback (ExR2/ExR3 + ER6/ER2*/ER4*)
        uses_fallback = True
        for i in range(n):
            ct = cts[i]
            if ct.startswith(("ExR2", "ExR3")):
                exr1_list.append(i)
            elif ct.startswith("ER6"):
                dfb_list.append(i)
                er5_list.append(i)
            elif ct.startswith(("ER2", "ER4")):
                er5_list.append(i)

    dfb_arr = np.unique(np.asarray(dfb_list, dtype=np.int64))
    exr1_arr = np.unique(np.asarray(exr1_list, dtype=np.int64))
    er5_arr = np.unique(np.asarray(er5_list, dtype=np.int64))
    all_sleep = np.unique(np.concatenate([dfb_arr, exr1_arr, er5_arr])).astype(np.int64)
    return dfb_arr, exr1_arr, er5_arr, all_sleep, uses_fallback


def _discover_tubu_wake_indices(engine: MaleCNSEngine) -> np.ndarray:
    """Discover visual waking `TuBu` (`TuBu06`/`TuBu07`/`TuBu01`/`TuBu09`) inputs to `ExR1` & `ER5`."""
    n = engine.num_neurons
    cts = engine.cell_types
    fws = getattr(engine, "_flywire_types", [""] * n)
    primary = [
        i
        for i in range(n)
        if cts[i] in ("TuBu06", "TuBu07", "TuBu01", "TuBu09")
        or fws[i] in ("TuBu06", "TuBu07", "TuBu01", "TuBu09")
    ]
    if not primary:
        primary = [i for i in range(n) if cts[i].startswith("TuBu") or fws[i].startswith("TuBu")]
    return np.unique(np.asarray(primary, dtype=np.int64)) if primary else np.zeros(0, dtype=np.int64)


def _discover_arousal_dn_indices(engine: MaleCNSEngine) -> np.ndarray:
    """Collect waking locomotor/arousal Descending Neuron indices damped by dFB / sleep."""
    parts: list[np.ndarray] = []
    for key in (
        "idx_DN_forward",
        "idx_DN_turn_L",
        "idx_DN_turn_R",
        "idx_DN_escape",
        "idx_DN_wing_L",
        "idx_DN_wing_R",
    ):
        if key in engine.tables_np and len(engine.tables_np[key]) > 0:
            parts.append(engine.tables_np[key].astype(np.int64))
    if not parts and "idx_DN" in engine.tables_np:
        parts.append(engine.tables_np["idx_DN"].astype(np.int64))
    if not parts:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(parts)).astype(np.int64)


class GliaMetabolismSleepEngine:
    """Whole-CNS Glial Syncytium, Metabolic ATP/Lactate Shuttle & dFB/R5 Sleep Homeostat.

    100% vectorized `O(N)` PyTorch engine on `engine.device` supporting all three
    FlyNet presets (`lite_6k`, `fast_75k`, `full_malecns`) with exact `0.0`-drift
    pickle-free tensor serialization.
    """

    def __init__(
        self,
        engine: MaleCNSEngine,
        dt_ms: float = 1.0,
        **param_overrides: float,
    ) -> None:
        self._engine = engine
        self.device: torch.device = engine.device
        self.num_neurons: int = int(engine.num_neurons)

        params = dict(GLIA_METABOLISM_SLEEP_DEFAULTS)
        params["dt_ms"] = float(dt_ms)
        for k, v in param_overrides.items():
            if k not in params:
                raise ValueError(f"Unknown GliaMetabolismSleepEngine parameter: {k}")
            params[k] = float(v)
        self.params: dict[str, float] = params
        self.dt_ms: float = float(params["dt_ms"])
        self.dt_s: float = self.dt_ms / 1000.0

        dev = self.device
        n = self.num_neurons
        self.glial_cell_count: int = TOTAL_CNS_GLIA
        self.region_names: tuple[str, ...] = CNS_GLIAL_REGIONS
        self.subtype_names: tuple[str, ...] = GLIAL_SUBTYPE_NAMES
        self.subtype_counts: dict[str, int] = dict(GLIAL_SUBTYPE_COUNTS)
        self.eaat1_scale: float = float(params["eaat1_scale"])
        self.gat_scale: float = float(params["gat_scale"])

        # 1. Partition every neuron 0..N-1 into 16 anatomical CNS glial compartments
        region_id_np = _partition_neurons_to_16_regions(engine)
        counts_np = np.bincount(region_id_np, minlength=NUM_GLIAL_REGIONS).astype(np.int64)
        self.region_counts: dict[str, int] = {
            name: int(counts_np[i]) for i, name in enumerate(CNS_GLIAL_REGIONS)
        }
        self._neuron_region_id = torch.from_numpy(region_id_np).to(device=dev, dtype=torch.long)
        self._inv_region_count = torch.from_numpy(
            1.0 / np.maximum(counts_np.astype(np.float32), 1.0)
        ).to(device=dev, dtype=torch.float32)
        self._region_has_neurons = torch.from_numpy(
            (counts_np > 0).astype(np.float32)
        ).to(device=dev, dtype=torch.float32)
        self._syncytium_adj_base = _build_syncytium_adjacency(dev)
        self._syncytium_lap = _build_syncytium_laplacian(dev)

        # Glial regional census weights & 4-subtype (ALG, EG, CG, PG_SPG) enrichment (16, 4)
        self._region_glia_counts = torch.tensor(
            REGION_GLIAL_COUNTS, dtype=torch.float32, device=dev
        )
        # Glia-to-neuron regional buffering capacity factor (centered around 1.0; Kremer et al. 2017)
        glia_per_n = (self._region_glia_counts / float(TOTAL_CNS_GLIA)) / (
            torch.from_numpy(np.maximum(counts_np.astype(np.float32), 1.0) / float(max(1, n))).to(device=dev)
        )
        self._region_glia_factor = torch.clamp(glia_per_n.sqrt(), 0.65, 1.65)
        self._region_subtype_factor = (
            torch.tensor(_REGION_SUBTYPE_ENRICHMENT, dtype=torch.float32, device=dev)
            * self._region_glia_factor.unsqueeze(1)
        )
        self._region_tagma_id = torch.tensor(REGION_TAGMA_IDS, dtype=torch.long, device=dev)
        self._cg_alg_shuttle_factor = (
            0.70 * self._region_subtype_factor[:, 2] + 0.30 * self._region_subtype_factor[:, 0]
        )
        mn9_np = engine.tables_np.get("idx_MN_PER", np.zeros(0, dtype=np.int64)).astype(np.int64)
        self.mn9_pes_indices = torch.from_numpy(mn9_np).to(device=dev, dtype=torch.long)

        # 2. Discover real MaleCNS v1.0 decoupled dFB (FB6/7/8), ExR1 (Helicon), R5 (ER5), TuBu, DPM, MB & locomotor DNs
        dfb_np, exr1_np, er5_np, all_sleep_np, uses_fb = _discover_sleep_circuit_indices(engine)
        tubu_np = _discover_tubu_wake_indices(engine)
        self.uses_lite_sleep_homologs: bool = bool(uses_fb)
        self.dfb_indices = torch.from_numpy(dfb_np).to(device=dev, dtype=torch.long)
        self.exr1_indices = torch.from_numpy(exr1_np).to(device=dev, dtype=torch.long)
        self.er5_indices = torch.from_numpy(er5_np).to(device=dev, dtype=torch.long)
        self.tubu_wake_indices = torch.from_numpy(tubu_np).to(device=dev, dtype=torch.long)
        # Canonical aliases for decoupled sleep sub-populations
        self.idx_dFB = self.dfb_indices
        self.idx_ExR1 = self.exr1_indices
        self.idx_ER5 = self.er5_indices
        self.idx_TuBu_wake = self.tubu_wake_indices
        self.sleep_circuit_indices = torch.from_numpy(all_sleep_np).to(device=dev, dtype=torch.long)
        dfb_set = set(int(x) for x in dfb_np)
        self._slp_is_dfb_mask = torch.tensor(
            [1.0 if int(x) in dfb_set else 0.0 for x in all_sleep_np],
            dtype=torch.float32,
            device=dev,
        )
        self.arousal_dn_indices = torch.from_numpy(
            _discover_arousal_dn_indices(engine)
        ).to(device=dev, dtype=torch.long)

        self.dpm_indices = engine.dpm_i.to(device=dev, dtype=torch.long)
        mb_mask_np = (region_id_np == REGION_NAME_TO_ID["MB_L"]) | (
            region_id_np == REGION_NAME_TO_ID["MB_R"]
        )
        self.mb_indices = torch.from_numpy(np.where(mb_mask_np)[0].astype(np.int64)).to(
            device=dev, dtype=torch.long
        )
        self._mb_reg_mask = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._mb_reg_mask[REGION_NAME_TO_ID["MB_L"]] = 1.0
        self._mb_reg_mask[REGION_NAME_TO_ID["MB_R"]] = 1.0

        # 3. Cached static per-neuron biophysical constants (1D float32, length N)
        self._all_idx = torch.arange(n, dtype=torch.long, device=dev)
        self._g_ls = engine.g_ls.squeeze(1).detach().clone()
        self._g_ld = engine.g_ld.squeeze(1).detach().clone()
        self._g_tot = self._g_ls + self._g_ld
        self._inv_g_ld_norm = 1.0 / (self._g_ld + 0.1)
        self._is_graded = engine.is_graded_bool.squeeze(1).detach().clone()
        # Membrane capacitance for active compartment (dendrite for graded, soma for spiking)
        c_s = (self.dt_ms / engine.inv_cs.squeeze(1)).detach().clone()
        c_d = (self.dt_ms / engine.inv_cd.squeeze(1)).detach().clone()
        self._c_eff = torch.where(self._is_graded, c_d, c_s).clamp_min(1.0)
        self._inv_c_eff_dt = self.dt_ms / self._c_eff
        self._c_eff_over_dt = self._c_eff / self.dt_ms
        self._e_k: float = float(engine.e_k)

        # Pre-computed K_ATP max conductance & Nernst K+ leak conductance (1D, length N)
        self._g_katp_max = self._g_ls * float(params["katp_g_rel_max"])
        self._g_k_leak = self._g_ls * float(params["k_leak_fraction"])

        # Decoupled sleep-circuit static conductance scales (dFB Sandman K2P vs ExR1 GIRK vs ER5 slow-wave)
        if self.sleep_circuit_indices.numel() > 0:
            g_tot_slp = self._g_tot.index_select(0, self.sleep_circuit_indices)
            self._sleep_g_sandman_max = g_tot_slp * float(params["sandman_g_rel_max"]) * self._slp_is_dfb_mask
            self._sleep_i_pacemaker = g_tot_slp * float(params["dfb_pacemaker_mV"]) * self._slp_is_dfb_mask
            self._sleep_c_eff = self._c_eff.index_select(0, self.sleep_circuit_indices)
            self._sleep_inv_c_dt = self.dt_ms / self._sleep_c_eff
            self._sleep_c_over_dt = self._sleep_c_eff / self.dt_ms
        else:
            self._sleep_g_sandman_max = torch.zeros(0, dtype=torch.float32, device=dev)
            self._sleep_i_pacemaker = torch.zeros(0, dtype=torch.float32, device=dev)
            self._sleep_c_eff = torch.zeros(0, dtype=torch.float32, device=dev)
            self._sleep_inv_c_dt = torch.zeros(0, dtype=torch.float32, device=dev)
            self._sleep_c_over_dt = torch.zeros(0, dtype=torch.float32, device=dev)

        if self.exr1_indices.numel() > 0:
            self._exr1_c_eff = self._c_eff.index_select(0, self.exr1_indices)
            self._exr1_inv_c_dt = self.dt_ms / self._exr1_c_eff
            self._exr1_c_over_dt = self._exr1_c_eff / self.dt_ms
        else:
            self._exr1_c_eff = torch.zeros(0, dtype=torch.float32, device=dev)
            self._exr1_inv_c_dt = torch.zeros(0, dtype=torch.float32, device=dev)
            self._exr1_c_over_dt = torch.zeros(0, dtype=torch.float32, device=dev)

        if self.er5_indices.numel() > 0:
            self._er5_g_tot = self._g_tot.index_select(0, self.er5_indices)
        else:
            self._er5_g_tot = torch.zeros(0, dtype=torch.float32, device=dev)

        if self.arousal_dn_indices.numel() > 0:
            self._dn_g_damp_max = self._g_ls.index_select(0, self.arousal_dn_indices) * float(
                params["arousal_damp_g_rel"]
            )
            self._dn_c_eff = self._c_eff.index_select(0, self.arousal_dn_indices)
            self._dn_inv_c_dt = self.dt_ms / self._dn_c_eff
            self._dn_c_over_dt = self._dn_c_eff / self.dt_ms
        else:
            self._dn_g_damp_max = torch.zeros(0, dtype=torch.float32, device=dev)
            self._dn_c_eff = torch.zeros(0, dtype=torch.float32, device=dev)
            self._dn_inv_c_dt = torch.zeros(0, dtype=torch.float32, device=dev)
            self._dn_c_over_dt = torch.zeros(0, dtype=torch.float32, device=dev)

        # Pre-computed exponential decay constants
        self._q_dfb_rate: float = math.exp(-self.dt_ms / float(params["tau_dfb_rate_ms"]))
        self._q_ros_wake: float = math.exp(-self.dt_s / float(params["tau_ros_wake_s"]))
        self._q_ros_sleep: float = math.exp(-self.dt_s / float(params["tau_ros_sleep_s"]))
        self._q_sleep_clear: float = math.exp(-self.dt_s / float(params["tau_sleep_clear_s"]))
        self._q_astro_ca: float = math.exp(-self.dt_ms / 450.0)
        self._q_spatzle: float = math.exp(-self.dt_s / 8.0)
        self._q_sandman: float = math.exp(-self.dt_s / float(params["sandman_tau_s"]))
        self._q_spg_mg: float = math.exp(-self.dt_s / 120.0)
        self._q_pg_tret1: float = math.exp(-self.dt_s / 30.0)
        self._q_pg_clock: float = math.exp(-self.dt_s / 5400.0)

        # 4. Pre-allocated mutable dynamic state tensors (all on `self.device`)
        self.k_ext_mM = torch.empty(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.k_neuropil_mM = torch.empty(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.delta_ek_mV = torch.empty(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.g_lactate = torch.empty(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.astro_ca = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.alg_glu_ext = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.alg_gaba_ext = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.eg_barrier = torch.ones(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.spg_mg_i = torch.full((3,), 0.88, dtype=torch.float32, device=dev)
        self.spg_mdr65 = torch.full((3,), 0.79, dtype=torch.float32, device=dev)
        self.pg_tret1_expr = torch.ones(3, dtype=torch.float32, device=dev)
        self.pg_clock_phase = torch.zeros(1, dtype=torch.float32, device=dev)
        self.atp = torch.empty(n, dtype=torch.float32, device=dev)
        self.g_katp_nS = torch.empty(n, dtype=torch.float32, device=dev)
        self.g_sandman_nS = torch.empty(
            self.sleep_circuit_indices.numel(), dtype=torch.float32, device=dev
        )
        self._ros_load = torch.zeros(1, dtype=torch.float32, device=dev)
        self._glia_lipid_ros = torch.zeros(1, dtype=torch.float32, device=dev)
        self.spatzle_cytokine = torch.zeros(1, dtype=torch.float32, device=dev)
        self._sleep_pressure = torch.zeros(1, dtype=torch.float32, device=dev)
        self._sandman_surf = torch.ones(1, dtype=torch.float32, device=dev)
        self._auto_sleep_flag = torch.zeros(1, dtype=torch.float32, device=dev)
        self._sleep_bout_ms = torch.zeros(1, dtype=torch.float32, device=dev)
        self._dfb_rate_hz = torch.zeros(1, dtype=torch.float32, device=dev)
        # Emergent biophysical 0.7-1.1 Hz ER5 (Dmca1D/dNR1/dSK) slow-wave state & diagnostics
        # er5_sw_state: [m_cal, h_cal, ca_sk, v_sw_mV]
        # _er5_aux_t: [v_fast, v_slow, delta_power, osc_hz, last_zc_ms, prev_v_delta, exr1_rate_hz, tubu_rate_hz, er5_rate_hz, sim_ms_gpu]
        self.er5_sw_state = torch.tensor([0.05, 0.90, 0.05, -56.0], dtype=torch.float32, device=dev)
        self._er5_aux_t = torch.tensor(
            [-56.0, -56.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32,
            device=dev,
        )
        self._q_er5_rate: float = math.exp(-self.dt_ms / 80.0)
        self._last_sleep_stage: int = 0
        self._last_delta_power: float = 0.0
        self._last_er5_sw_hz: float = 0.0
        self._last_bbb_perm: float = 0.45
        self._last_nemuri_level: float = 0.0
        self._last_hsp70_level: float = 0.0
        self._last_chill_coma: float = 0.0
        self._last_temp_head_c: float = 23.0
        self._cached_sp_val: float = 0.0
        self._cached_auto_sleep: bool = False
        self._cached_bout_ms: float = 0.0
        self._sim_time_ms: float = 0.0

        # Scratch buffers (strictly overwritten each step; not part of persistent state)
        self._reg_5_idx = self._neuron_region_id.unsqueeze(1).expand(-1, 5)
        self._reg_5_buf = torch.zeros((NUM_GLIAL_REGIONS, 5), dtype=torch.float32, device=dev)
        self._reg_shuttle_buf = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._shuttle_for_atp_buf = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._delta_ek_active_buf = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._r_reg_buf = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._syn_reg_buf = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._pump_intact_tagma_buf = torch.ones(3, dtype=torch.float32, device=dev)
        self._g_syn_1d_buf = torch.zeros(n, dtype=torch.float32, device=dev)
        self._v_act_buf = torch.zeros(n, dtype=torch.float32, device=dev)
        self._mean_atp_spend_buf = torch.zeros(1, dtype=torch.float32, device=dev)
        self._mean_atp_def_buf = torch.zeros(1, dtype=torch.float32, device=dev)
        self._mean_act_buf = torch.zeros(1, dtype=torch.float32, device=dev)
        self._last_glu_spill_reg = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._last_gaba_spill_reg = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._zero_16 = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._sandman_sleep_cap = torch.tensor([0.12], dtype=torch.float32, device=dev)
        # Preallocated H2D parameter vectors + optional Win32-safe CUDA Graph slots
        _pin = dev.type == "cuda"
        self._glia_pre_in_cpu = torch.zeros(20, dtype=torch.float32, pin_memory=_pin)
        self._glia_pre_in_gpu = torch.zeros(20, dtype=torch.float32, device=dev)
        self._glia_post_in_cpu = torch.zeros(16, dtype=torch.float32, pin_memory=_pin)
        self._glia_post_in_gpu = torch.zeros(16, dtype=torch.float32, device=dev)
        self._cg_pre: Any = None
        self._cg_post: Any = None
        self._cg_full_map: dict[tuple[bool, int], Any] = {}
        self._cg_eng: Any = None
        self._cg_disabled: bool = dev.type != "cuda"
        self._i_total_pA = torch.zeros(n, dtype=torch.float32, device=dev)
        self._cg_full_scalars_cpu = torch.zeros(9, dtype=torch.float32, pin_memory=_pin)
        self._cg_full_scalars_gpu = torch.zeros(9, dtype=torch.float32, device=dev)

        self.reset_state()

    # -----------------------------------------------------------------------
    # Public Readout Properties & Controls
    # -----------------------------------------------------------------------
    @property
    def mean_atp(self) -> float:
        """Mean normalized intracellular `[ATP]_i` across all CNS neurons (`1.0` = `2.5 mM`)."""
        return float(self.atp.mean().item())

    @property
    def min_atp(self) -> float:
        """Minimum normalized intracellular `[ATP]_i` across all CNS neurons."""
        return float(self.atp.min().item())

    @property
    def max_k_ext_mM(self) -> float:
        """Peak extracellular potassium `[K+]_o` (mM) across the 16 CNS glial compartments."""
        return float(self.k_ext_mM.max().item())

    @property
    def mean_k_ext_mM(self) -> float:
        """Mean extracellular potassium `[K+]_o` (mM) across the 16 CNS glial compartments."""
        return float(self.k_ext_mM.mean().item())

    @property
    def mean_lactate_reserve(self) -> float:
        """Mean regional glial glycogen/lactate reserve `G_lactate` in `[0.10, 1.0]`."""
        return float(self.g_lactate.mean().item())

    @property
    def mean_g_katp_nS(self) -> float:
        """Mean open metabolic `K_ATP` conductance (nS) across all neurons."""
        return float(self.g_katp_nS.mean().item())

    @property
    def max_g_katp_nS(self) -> float:
        """Maximum open metabolic `K_ATP` conductance (nS) on the most fatigued neuron."""
        return float(self.g_katp_nS.max().item())

    @property
    def ros_load(self) -> float:
        """Cumulative waking mitochondrial `ROS/NADPH` redox sensor load (`Hyperkinetic`)."""
        return float(self._ros_load.item())

    @property
    def sleep_pressure(self) -> float:
        """Homeostatic sleep pressure in `[0.0, 1.0]`."""
        return float(self._sleep_pressure.item())

    @sleep_pressure.setter
    def sleep_pressure(self, value: float) -> None:
        self.set_sleep_pressure(value)

    @torch.no_grad()
    def set_sleep_pressure(self, value: float) -> None:
        """Set homeostatic sleep pressure clamped to `[0.0, 1.0]` and equilibrate `Sandman` K2P state."""
        val = float(min(1.0, max(0.0, float(value))))
        self._sleep_pressure.fill_(val)
        self._cached_sp_val = val
        f_eq = self._compute_sandman_target_tensor(arousal_shock=0.0)
        self._sandman_surf.copy_(f_eq)
        if val >= float(self.params["auto_sleep_enter_sp"]):
            self._auto_sleep_flag.fill_(1.0)
            self._cached_auto_sleep = True
        elif val <= float(self.params["auto_sleep_exit_sp"]):
            self._auto_sleep_flag.zero_()
            self._cached_auto_sleep = False
        if self.sleep_circuit_indices.numel() > 0:
            self.g_sandman_nS.copy_(self._sleep_g_sandman_max * self._sandman_surf)

    @torch.no_grad()
    def equilibrate_circadian_bbb(
        self,
        circadian_hour: float,
        *,
        is_sleeping: bool = False,
    ) -> float:
        """Equilibrate Zhang et al. (Cell 2018) `PG -> Inx1/2 -> SPG [Mg2+]_i -> Mdr65` BBB at `circadian_hour`."""
        phi = 2.0 * math.pi * (float(circadian_hour) % 24.0) / 24.0
        g_inx = 0.5 * (1.0 - math.cos(phi - 0.5 * math.pi))
        mg_eq = max(0.05, min(1.0, 0.98 - 0.60 * g_inx - (0.12 if is_sleeping else 0.0)))
        mdr_eq = (mg_eq * mg_eq) / (0.45 * 0.45 + mg_eq * mg_eq)
        p_bbb = max(0.25, min(1.0, 1.0 - 0.72 * mdr_eq))
        self.pg_clock_phase.fill_(phi)
        self.spg_mg_i.fill_(mg_eq)
        self.spg_mdr65.fill_(mdr_eq)
        self._last_bbb_perm = float(p_bbb)
        return float(p_bbb)

    @property
    def autonomous_sleeping(self) -> bool:
        """Whether the fly has autonomously entered homeostatic `R5/dFB` sleep (zero-sync cached)."""
        return bool(self._cached_auto_sleep)

    @property
    def sleep_stage(self) -> int:
        """Active biological sleep stage (`0=AWAKE, 1=LIGHT_SW, 2=DEEP_PES, 3=ACTIVE_REPLAY`)."""
        return int(self._last_sleep_stage)

    @property
    def delta_wave_power(self) -> float:
        """Emergent biophysical `0.7-1.1 Hz` `ER5` (`Dmca1D`/`dNR1`/`dSK`) slow-wave delta power in `[0, 1]`."""
        return float(self._er5_aux_t[2].item())

    @property
    def er5_slow_wave_power(self) -> float:
        """Emergent `0.7-1.1 Hz` `ER5` slow-wave burst power in `[0, 1]` (suppressed by visual `TuBu -> ExR1` light)."""
        return float(self._er5_aux_t[2].item())

    @property
    def er5_delta_power(self) -> float:
        """Alias for `er5_slow_wave_power` in `[0, 1]`."""
        return self.er5_slow_wave_power

    @property
    def er5_slow_wave_hz(self) -> float:
        """Emergent instantaneous zero-crossing frequency (Hz) of the `ER5` slow-wave oscillation (`~0.7-1.1 Hz`)."""
        return float(self._er5_aux_t[3].item())

    @property
    def exr1_wake_rate_hz(self) -> float:
        """Smoothed population firing rate (Hz) of visually-gated wake-promoting `ExR1` (`Helicon`) neurons."""
        return float(self._er5_aux_t[6].item())

    @property
    def tubu_wake_rate_hz(self) -> float:
        """Smoothed population firing rate (Hz) of visual waking `TuBu` inputs onto `ExR1`/`ER5`."""
        return float(self._er5_aux_t[7].item())

    @property
    def er5_firing_rate_hz(self) -> float:
        """Smoothed population firing rate (Hz) of Ellipsoid Body `ER5` (`R5`) sleep-homeostat neurons."""
        return float(self._er5_aux_t[8].item())

    @property
    def bbb_permeability(self) -> float:
        """`PG/SPG` Blood-Brain Barrier circadian `Inx1/2 -> [Mg2+]_i -> Mdr65` head permeability in `[0.25, 1.0]`."""
        p_head = float((1.0 - 0.72 * self.spg_mdr65[0]).clamp(0.25, 1.0).item())
        self._last_bbb_perm = p_head
        return p_head

    @property
    def bbb_entry_gain(self) -> float:
        """Peripheral hormone/xenobiotic CNS entry multiplier (`0.60 + 0.55 * P_BBB_head`)."""
        return float(0.60 + 0.55 * self.bbb_permeability)

    @property
    def alg_glu_spillover(self) -> torch.Tensor:
        """Regional ambient `GluCla` spillover conductance factor `(16,)` (`0.0` at quiet rest)."""
        return self._last_glu_spill_reg

    @property
    def alg_gaba_spillover(self) -> torch.Tensor:
        """Regional ambient `GABA` spillover conductance factor `(16,)` (`0.0` at quiet rest)."""
        return self._last_gaba_spill_reg

    @property
    def in_thermal_coma(self) -> bool:
        """True during `>CTmax` heat or `<CTmin` chill-coma `[K+]_o > 26 mM` spreading depolarization."""
        return self.max_k_ext_mM > 26.0

    @property
    def in_chill_coma(self) -> bool:
        """True during reversible chill-coma paralysis (`chill_coma_state > 0.5` or cold `[K+]_o > 26 mM`)."""
        return bool(self._last_chill_coma > 0.5 or (self.max_k_ext_mM > 26.0 and self._last_temp_head_c < 10.0))

    @property
    def replay_ripple_wave(self) -> float:
        """Stage-3 `8 Hz` active-sleep ripple wave in `[0, 1]` driving waking-tagged `KC+DPM` ensemble reactivation."""
        if self._last_sleep_stage != 3:
            return 0.0
        return float(0.5 * (1.0 + math.sin(2.0 * math.pi * 8.0 * (self._sim_time_ms * 1e-3))))

    @property
    def sensory_sleep_gate(self) -> float:
        """Sensory arousal-threshold attenuation (`1.0` awake, `0.55` light SW, `0.32..0.20` deep PES / Nemuri)."""
        if self._last_sleep_stage == 2:
            return float(max(0.20, 0.32 - 0.12 * self._last_nemuri_level))
        if self._last_sleep_stage in (1, 3):
            return 0.55
        return 1.0

    @property
    def dfb_firing_rate_hz(self) -> float:
        """Smoothed population firing rate (Hz) of `dFB / ExR1 / ER5` sleep-switch neurons."""
        return float(self._dfb_rate_hz.item())

    @property
    def sandman_open_fraction(self) -> float:
        """Surface fraction of open `Sandman` K2P leak channels on `dFB` (`1.0`=DOWN, `0.0`=UP)."""
        return float(self._compute_sandman_open_fraction_tensor().item())

    @property
    def atp_ltm_gate(self) -> float:
        """Metabolic gate in `[0.0, 1.0]` for `Orb2` LTM consolidation (Placais & Preat 2013)."""
        return float(self._compute_atp_ltm_gate_tensor().item())

    def region_k_ext_mM(self) -> dict[str, float]:
        """Return dict mapping each of the 16 CNS glial region names to `[K+]_o` (mM)."""
        vals = self.k_ext_mM.detach().cpu().tolist()
        return {name: float(vals[i]) for i, name in enumerate(CNS_GLIAL_REGIONS)}

    def region_lactate(self) -> dict[str, float]:
        """Return dict mapping each of the 16 CNS glial region names to `G_lactate`."""
        vals = self.g_lactate.detach().cpu().tolist()
        return {name: float(vals[i]) for i, name in enumerate(CNS_GLIAL_REGIONS)}

    def summary_metrics(self) -> dict[str, float]:
        """Return scalar telemetry snapshot of glial, metabolic, and sleep-homeostat state."""
        packed = torch.stack(
            (
                self.atp.mean(),
                self.atp.min(),
                self.k_ext_mM.max(),
                self.k_ext_mM.mean(),
                self.delta_ek_mV.max(),
                self.g_lactate.mean(),
                self.g_katp_nS.mean(),
                self.g_katp_nS.max(),
                self._sleep_pressure.squeeze(0),
                self._ros_load.squeeze(0),
                self._dfb_rate_hz.squeeze(0),
                self._compute_sandman_open_fraction_tensor().squeeze(0),
                self._compute_atp_ltm_gate_tensor(),
            )
        ).detach().cpu().tolist()
        return {
            "mean_atp": float(packed[0]),
            "min_atp": float(packed[1]),
            "max_k_ext_mM": float(packed[2]),
            "mean_k_ext_mM": float(packed[3]),
            "max_delta_ek_mV": float(packed[4]),
            "mean_lactate_reserve": float(packed[5]),
            "mean_g_katp_nS": float(packed[6]),
            "max_g_katp_nS": float(packed[7]),
            "sleep_pressure": float(packed[8]),
            "ros_load": float(packed[9]),
            "dfb_firing_rate_hz": float(packed[10]),
            "sandman_open_fraction": float(packed[11]),
            "atp_ltm_gate": float(packed[12]),
        }

    # -----------------------------------------------------------------------
    # Internal Biophysical Helpers
    # -----------------------------------------------------------------------
    def _compute_sandman_target_tensor(self, arousal_shock: float = 0.0) -> torch.Tensor:
        p = self.params
        da_wake = (
            float(p["exr2_da_wake_gain"]) * self._engine.c_da_cx
            if self._engine is not None and hasattr(self._engine, "c_da_cx")
            else 0.0
        )
        eff_sleep_drive = self._sleep_pressure + 0.30 * self.spatzle_cytokine - 0.45 * da_wake - 0.85 * float(arousal_shock)
        return torch.sigmoid(
            -(eff_sleep_drive - float(p["sandman_sp_half"])) / float(p["sandman_sp_slope"])
        )

    def _compute_sandman_open_fraction_tensor(self) -> torch.Tensor:
        return self._sandman_surf

    def _compute_atp_ltm_gate_tensor(self) -> torch.Tensor:
        p = self.params
        mean_all = self.atp.mean()
        if self.mb_indices.numel() > 0:
            mean_mb = self.atp.index_select(0, self.mb_indices).mean()
            eff_atp = torch.minimum(mean_all, mean_mb)
        else:
            eff_atp = mean_all
        mb_lac = 0.5 * (
            self.g_lactate[REGION_NAME_TO_ID["MB_L"]]
            + self.g_lactate[REGION_NAME_TO_ID["MB_R"]]
        )
        energy = eff_atp * (0.75 + 0.25 * mb_lac)
        return torch.sigmoid(
            (energy - float(p["ltm_gate_half_atp"])) / float(p["ltm_gate_slope"])
        ).clamp(0.0, 1.0)

    # -----------------------------------------------------------------------
    # Reset & 1.0 ms Vectorized Stepper
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def reset_state(self) -> None:
        """Reset all 4-subtype glial, metabolic, BBB, and sleep-homeostat states to physiological rest."""
        p = self.params
        self.k_ext_mM.fill_(float(p["k_ext_rest_mM"]))
        self.k_neuropil_mM.fill_(float(p["k_ext_rest_mM"]))
        self.delta_ek_mV.zero_()
        self.g_lactate.fill_(float(p["lactate_rest"]))
        self.astro_ca.zero_()
        self.alg_glu_ext.zero_()
        self.alg_gaba_ext.zero_()
        self.eg_barrier.fill_(1.0)
        self.pg_tret1_expr.fill_(1.0)
        self.equilibrate_circadian_bbb(2.0, is_sleeping=False)
        self.atp.fill_(float(p["atp_rest"]))
        self.g_katp_nS.zero_()
        self._ros_load.zero_()
        self._glia_lipid_ros.zero_()
        self.spatzle_cytokine.zero_()
        self._sleep_pressure.zero_()
        self._auto_sleep_flag.zero_()
        self._sleep_bout_ms.zero_()
        self._dfb_rate_hz.zero_()
        self.er5_sw_state.copy_(
            torch.tensor([0.05, 0.90, 0.05, -56.0], dtype=torch.float32, device=self.device)
        )
        self._er5_aux_t.copy_(
            torch.tensor([-56.0, -56.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        )
        self._sandman_surf.copy_(self._compute_sandman_target_tensor(arousal_shock=0.0))
        if self.sleep_circuit_indices.numel() > 0:
            self.g_sandman_nS.copy_(self._sleep_g_sandman_max * self._sandman_surf)
        self._last_glu_spill_reg.zero_()
        self._last_gaba_spill_reg.zero_()
        self._last_sleep_stage = 0
        self._last_delta_power = 0.0
        self._last_er5_sw_hz = 0.0
        self._last_nemuri_level = 0.0
        self._last_hsp70_level = 0.0
        self._last_chill_coma = 0.0
        self._last_temp_head_c = 23.0
        self._cached_sp_val = 0.0
        self._cached_auto_sleep = False
        self._cached_bout_ms = 0.0
        self.eaat1_scale = float(p["eaat1_scale"])
        self.gat_scale = float(p["gat_scale"])
        self._sim_time_ms = 0.0

    def _run_glia_pre_subtypes(self, eng: MaleCNSEngine, *, cpu_skip_zero_spill: bool) -> None:
        """Pure-tensor pre-fused 4-subtype glial ODE block (CUDA-Graph capturable; zero syncs!)."""
        p = self.params
        dt_ms = self.dt_ms
        in_v = self._glia_pre_in_gpu
        t3_t = in_v[0:3]
        po2_3_t = in_v[3:6]
        eaat1_s = in_v[9:10]
        gat_s = in_v[10:11]
        sleep_mult_t = in_v[11:12]
        eg_slp_t = in_v[12:13]
        oa_bath_t = in_v[13:14]
        spz_sleep_t = in_v[14:15]
        write_scale_t = in_v[15:16]
        ct_max_t = in_v[16:17]
        ct_min_t = in_v[17:18]
        hemo_k_exc_t = in_v[18:19]

        sp = eng.last_spikes
        graded = eng.graded_release
        g_gaba_1d = eng.g_gaba.squeeze(1)
        g_glucl_1d = eng.g_glucl.squeeze(1)
        self._g_syn_1d_buf.copy_(eng.g_ach.squeeze(1) + 0.75 * g_gaba_1d + 0.85 * g_glucl_1d)
        g_syn_1d = self._g_syn_1d_buf

        t_body_reg = t3_t.index_select(0, self._region_tagma_id)
        po2_reg = po2_3_t.index_select(0, self._region_tagma_id)

        q10_glia_reg = torch.pow(2.15, (t_body_reg - 23.0) * 0.1)
        pump_fail_reg = torch.sigmoid((t_body_reg - (ct_max_t + 0.3)) / 0.35) + torch.sigmoid(
            ((ct_min_t - 0.3) - t_body_reg) / 0.35
        )
        pump_intact_reg = (1.0 - pump_fail_reg.clamp(max=0.98)).clamp(min=0.02)
        pump_fail_tagma = torch.sigmoid((t3_t - (ct_max_t + 0.3)) / 0.35) + torch.sigmoid(
            ((ct_min_t - 0.3) - t3_t) / 0.35
        )
        self._pump_intact_tagma_buf.copy_((1.0 - pump_fail_tagma.clamp(max=0.98)).clamp(min=0.02))

        k_rest = float(p["k_ext_rest_mM"])
        k_gr_w = float(p["k_graded_weight"])
        act_i = sp + k_gr_w * graded
        self._mean_act_buf.copy_(act_i.mean().unsqueeze(0))
        syn_norm_i = (g_syn_1d * self._inv_g_ld_norm).clamp(max=14.0)
        glu_norm_i = (g_glucl_1d * self._inv_g_ld_norm).clamp(max=14.0)
        gaba_norm_i = (g_gaba_1d * self._inv_g_ld_norm).clamp(max=14.0)

        # Single stacked (N, 5) -> (16, 5) scatter_add (2.4x faster than 5 separate scatters!)
        src_5 = torch.stack((sp, graded, syn_norm_i, glu_norm_i, gaba_norm_i), dim=1)
        self._reg_5_buf.zero_()
        self._reg_5_buf.scatter_add_(0, self._reg_5_idx, src_5)
        reg_means = self._reg_5_buf * self._inv_region_count.unsqueeze(1)
        r_spike_reg = reg_means[:, 0]
        r_graded_reg = reg_means[:, 1]
        syn_reg = reg_means[:, 2]
        glu_reg = reg_means[:, 3]
        gaba_reg = reg_means[:, 4]
        r_reg = r_spike_reg + k_gr_w * r_graded_reg
        self._r_reg_buf.copy_(r_reg)
        self._syn_reg_buf.copy_(syn_reg)

        f_alg = self._region_subtype_factor[:, 0]
        f_cg = self._region_subtype_factor[:, 2]

        # 2a. Ensheathing Glia (EG) dynamic inter-neuropil barrier Laplacian L_EG (16x16)
        eg_eff = self.eg_barrier * eg_slp_t
        eg_pair = 0.5 * (eg_eff.unsqueeze(1) + eg_eff.unsqueeze(0))
        a_eff = self._syncytium_adj_base * (1.0 - float(p["eg_barrier_eta"]) * eg_pair).clamp_min(0.05)
        l_eg = a_eff - torch.diag(a_eff.sum(dim=1))

        # 2b. Astrocyte-like Glia (ALG): unconditionally positive exponential-split Michaelis-Menten Eaat1/Gat clearance + spillover
        d_nt_dt = float(p["d_nt_diff_ms"]) * dt_ms
        k_glu_clear = float(p["eaat1_vmax_ms"]) * f_alg * eaat1_s * pump_intact_reg * sleep_mult_t / (0.40 + self.alg_glu_ext)
        k_gaba_clear = float(p["gat_vmax_ms"]) * f_alg * gat_s * pump_intact_reg * sleep_mult_t / (0.45 + self.alg_gaba_ext)
        glu_prev = self.alg_glu_ext.clone()
        gaba_prev = self.alg_gaba_ext.clone()
        self.alg_glu_ext.mul_(torch.exp(-k_glu_clear * dt_ms))
        self.alg_gaba_ext.mul_(torch.exp(-k_gaba_clear * dt_ms))
        glu_uptake = (glu_prev - self.alg_glu_ext) / dt_ms
        gaba_uptake = (gaba_prev - self.alg_gaba_ext) / dt_ms
        d_glu = (float(p["k_rel_glu_ms"]) * glu_reg) * dt_ms + d_nt_dt * torch.mv(l_eg, self.alg_glu_ext)
        d_gaba = (float(p["k_rel_gaba_ms"]) * gaba_reg) * dt_ms + d_nt_dt * torch.mv(l_eg, self.alg_gaba_ext)
        self.alg_glu_ext.add_(d_glu).clamp_(0.0, 8.0)
        self.alg_gaba_ext.add_(d_gaba).clamp_(0.0, 8.0)

        nt_thresh = float(p["nt_spill_thresh"])
        glu_spill_reg = 0.32 * (self.alg_glu_ext - nt_thresh).clamp_min(0.0)
        gaba_spill_reg = 0.28 * (self.alg_gaba_ext - nt_thresh).clamp_min(0.0)
        self._last_glu_spill_reg.copy_(glu_spill_reg)
        self._last_gaba_spill_reg.copy_(gaba_spill_reg)
        if cpu_skip_zero_spill:
            if float(glu_spill_reg.max().item()) > 0.0:
                g_glucl_1d.addcmul_(glu_spill_reg.index_select(0, self._neuron_region_id), self._g_ld)
            if float(gaba_spill_reg.max().item()) > 0.0:
                g_gaba_1d.addcmul_(gaba_spill_reg.index_select(0, self._neuron_region_id), self._g_ld)
        else:
            g_glucl_1d.addcmul_(
                (glu_spill_reg * write_scale_t).index_select(0, self._neuron_region_id), self._g_ld
            )
            g_gaba_1d.addcmul_(
                (gaba_spill_reg * write_scale_t).index_select(0, self._neuron_region_id), self._g_ld
            )

        # Astrocytic [Ca2+] -> Spatzle -> ER5 Toll
        if hasattr(eng, "c_oa_vuma1") and hasattr(eng, "c_tyr"):
            mono_astro_t = eng.c_oa_vuma1 + eng.c_tyr + oa_bath_t
        elif hasattr(eng, "c_oa_vuma1"):
            mono_astro_t = eng.c_oa_vuma1 + oa_bath_t
        else:
            mono_astro_t = oa_bath_t
        astro_in = (
            0.35 * (syn_reg + 10.0 * (glu_uptake + gaba_uptake)) + 1.8 * r_reg + 0.40 * mono_astro_t
        ).clamp(0.0, 4.0)
        self.astro_ca.mul_(self._q_astro_ca).add_(astro_in, alpha=1.0 - self._q_astro_ca)
        spz_tgt = (self.astro_ca.mean() - 0.12).clamp_min(0.0) * 1.4
        self.spatzle_cytokine.mul_(self._q_spatzle).add_(
            spz_tgt * spz_sleep_t, alpha=1.0 - self._q_spatzle
        ).clamp_(0.0, 1.5)

        # 2c. Cortex Glia (CG: somatic k_ext_mM) vs ALG (neuropil k_neuropil_mM), coupled across EG sheath
        q10_cap = q10_glia_reg.clamp(max=2.2)
        tau_clear_soma = float(p["tau_k_clear_ms"]) / (f_cg * sleep_mult_t * pump_intact_reg * q10_cap)
        tau_clear_np = float(p["tau_k_clear_ms"]) / (f_alg * sleep_mult_t * pump_intact_reg * q10_cap)
        k_coma_leak = (
            torch.where(
                pump_fail_reg > 0.08,
                (0.28 * pump_fail_reg.clamp(max=1.0)) * dt_ms,
                self._zero_16,
            )
            + (0.18 * hemo_k_exc_t) * dt_ms
        )
        k_cn_flux = (float(p["k_cn_couple_ms"]) * (1.0 - 0.65 * eg_eff) * dt_ms) * (
            self.k_neuropil_mM - self.k_ext_mM
        )
        k_sync_dt = float(p["k_sync_base_ms"]) * dt_ms
        k_soma_efflux = float(p["gamma_k_efflux_mM"]) * r_spike_reg * dt_ms + k_coma_leak
        k_soma_clear = ((self.k_ext_mM - k_rest) / tau_clear_soma) * dt_ms
        k_soma_diff = k_sync_dt * torch.mv(l_eg, self.k_ext_mM)

        k_np_efflux = float(p["gamma_k_efflux_mM"]) * (k_gr_w * r_graded_reg) * dt_ms + k_coma_leak
        k_np_clear = ((self.k_neuropil_mM - k_rest) / tau_clear_np) * dt_ms
        k_np_diff = k_sync_dt * torch.mv(l_eg, self.k_neuropil_mM)

        k_min = float(p["k_ext_min_mM"])
        k_max = float(p["k_ext_max_mM"])
        self.k_ext_mM.add_(k_soma_efflux - k_soma_clear + k_soma_diff + k_cn_flux).clamp_(k_min, k_max)
        self.k_neuropil_mM.add_(k_np_efflux - k_np_clear + k_np_diff - k_cn_flux).clamp_(k_min, k_max)

        if hasattr(eng, "k_ext_neuron_mM"):
            k_n_new = self.k_ext_mM.index_select(0, self._neuron_region_id)
            eng.k_ext_neuron_mM.squeeze(1).copy_(
                torch.where(write_scale_t > 0.5, k_n_new, eng.k_ext_neuron_mM.squeeze(1))
            )

        rt_f_reg = float(p["nernst_rt_f_mV"]) * ((t_body_reg + 273.15) / 296.15)
        self.delta_ek_mV.copy_(rt_f_reg * torch.log(self.k_ext_mM / k_rest))
        k_thresh = float(p["k_ext_thresh_mM"])
        self._delta_ek_active_buf.copy_(
            torch.where(self.k_ext_mM > k_thresh, self.delta_ek_mV.clamp_min(0.0), self._zero_16)
        )

        if self.dpm_indices.numel() > 0:
            dpm_act = graded.index_select(0, self.dpm_indices).mean()
        else:
            dpm_act = self._zero_16[0]
        dpm_boost_reg = self._mb_reg_mask * (float(p["shuttle_dpm_gain"]) * dpm_act)

        k_excess = (self.k_ext_mM - k_rest).clamp_min(0.0)
        shuttle_reg = self.g_lactate * self._cg_alg_shuttle_factor * (
            1.0
            + float(p["shuttle_k_gain"]) * k_excess
            + float(p["shuttle_syn_gain"]) * syn_reg
            + 0.30 * self.astro_ca
            + dpm_boost_reg
        )
        self._reg_shuttle_buf.copy_(shuttle_reg)
        o2_gate_reg = (po2_reg * po2_reg) / (po2_reg * po2_reg + 2.4 * 2.4)
        self._shuttle_for_atp_buf.copy_(shuttle_reg * pump_intact_reg * o2_gate_reg)

    def _run_glia_post_bbb_sleep(self, eng: MaleCNSEngine) -> None:
        """Pure-tensor post-fused PG/SPG BBB, lactate, ROS/Sandman & dFB block (CUDA-Graph capturable)."""
        p = self.params
        dt_ms = self.dt_ms
        dt_s = self.dt_s
        pin = self._glia_post_in_gpu
        target_phi_t = pin[0:1]
        eff_slp_f = pin[1:2]
        arousal_t = pin[2:3]
        pace_wave_t = pin[3:4]
        vnc_t1_t = pin[4:5]
        vnc_t2_t = pin[5:6]
        vnc_t3_t = pin[6:7]
        clear_q_t = pin[7:8]
        beta_ox_q_t = pin[8:9]
        lac_slp_mult_t = pin[9:10]
        write_scale_t = pin[10:11]
        nemuri_t = pin[11:12]
        coma_t = pin[12:13]
        ros_20e_mult_t = pin[13:14]
        stage_t = pin[14:15]
        vis_wake_ext_t = pin[15:16]
        treh_3_t = self._glia_pre_in_gpu[6:9]

        sp = eng.last_spikes
        v_act = self._v_act_buf
        r_reg = self._r_reg_buf
        syn_reg = self._syn_reg_buf
        shuttle_reg = self._reg_shuttle_buf

        # 2d. PG/SPG Blood-Brain Barrier: regional Tret1-1 + circadian Inx1/2 -> Mg2+ -> Mdr65
        d_phi_pg = torch.sin(target_phi_t - self.pg_clock_phase) * (1.0 - self._q_pg_clock)
        self.pg_clock_phase.add_(d_phi_pg).remainder_(2.0 * math.pi)
        g_inx = 0.5 * (1.0 - torch.cos(self.pg_clock_phase - 0.5 * math.pi))
        mg_tgt = (0.98 - 0.60 * g_inx - 0.12 * eff_slp_f).clamp(0.05, 1.0)
        self.spg_mg_i.mul_(self._q_spg_mg).add_(mg_tgt, alpha=1.0 - self._q_spg_mg)
        mg_sq = self.spg_mg_i * self.spg_mg_i
        self.spg_mdr65.copy_((mg_sq / (0.45 * 0.45 + mg_sq)) * self._pump_intact_tagma_buf)

        tret1_tgt = 1.0 + 0.85 * ((30.0 - treh_3_t) / 25.0).clamp(0.0, 1.0)
        self.pg_tret1_expr.mul_(self._q_pg_tret1).add_(tret1_tgt, alpha=1.0 - self._q_pg_tret1)
        j_tret1_3 = 1.90 * self.pg_tret1_expr * (treh_3_t / (35.0 + treh_3_t))
        bbb_supply_reg = j_tret1_3.index_select(0, self._region_tagma_id).clamp(0.25, 1.75)

        lac_refill_mult = lac_slp_mult_t * bbb_supply_reg
        lac_deplete = float(p["lactate_deplete_rate_ms"]) * dt_ms * shuttle_reg * (r_reg + 0.05 * syn_reg)
        lac_deplete[REGION_NAME_TO_ID["VNC_T1"]].add_(vnc_t1_t.squeeze(0))
        lac_deplete[REGION_NAME_TO_ID["VNC_T2"]].add_(vnc_t2_t.squeeze(0))
        lac_deplete[REGION_NAME_TO_ID["VNC_T3"]].add_(vnc_t3_t.squeeze(0))
        lac_refill = (
            float(p["lactate_refill_rate_ms"])
            * lac_refill_mult
            * dt_ms
            * (float(p["lactate_rest"]) - self.g_lactate).clamp_min(0.0)
        )
        self.g_lactate.add_(lac_refill - lac_deplete).clamp_(
            float(p["lactate_floor"]), float(p["lactate_rest"])
        )

        # 3. Decoupled dFB/ExR1/ER5/TuBu Rate Tracking, NLaz/GLaz ROS, Nemuri Sandman & Emergent ER5 Slow Waves
        inv_dt_ms = 1000.0 / dt_ms
        if self.dfb_indices.numel() > 0:
            inst_dfb_hz = sp.index_select(0, self.dfb_indices).mean() * inv_dt_ms
            self._dfb_rate_hz.mul_(self._q_dfb_rate).add_(inst_dfb_hz, alpha=1.0 - self._q_dfb_rate)
        elif self.sleep_circuit_indices.numel() > 0:
            inst_dfb_hz = sp.index_select(0, self.sleep_circuit_indices).mean() * inv_dt_ms
            self._dfb_rate_hz.mul_(self._q_dfb_rate).add_(inst_dfb_hz, alpha=1.0 - self._q_dfb_rate)

        q_er = self._q_er5_rate
        one_m_q_er = 1.0 - q_er
        exr1_rate_prev = self._er5_aux_t[6:7]
        tubu_rate_prev = self._er5_aux_t[7:8]
        er5_rate_prev = self._er5_aux_t[8:9]
        if self.exr1_indices.numel() > 0:
            exr1_rate_new = exr1_rate_prev * q_er + one_m_q_er * (sp.index_select(0, self.exr1_indices).mean() * inv_dt_ms)
        else:
            exr1_rate_new = exr1_rate_prev * q_er
        if self.tubu_wake_indices.numel() > 0:
            tubu_rate_new = tubu_rate_prev * q_er + one_m_q_er * (sp.index_select(0, self.tubu_wake_indices).mean() * inv_dt_ms)
        else:
            tubu_rate_new = tubu_rate_prev * q_er
        if self.er5_indices.numel() > 0:
            er5_rate_new = er5_rate_prev * q_er + one_m_q_er * (sp.index_select(0, self.er5_indices).mean() * inv_dt_ms)
            v_er5_mean = v_act.index_select(0, self.er5_indices).mean().unsqueeze(0)
        else:
            er5_rate_new = er5_rate_prev * q_er
            v_er5_mean = self.er5_sw_state[3:4]

        mean_act = self._mean_act_buf
        max_reg_act = r_reg.max().unsqueeze(0)
        mean_atp_spend = self._mean_atp_spend_buf
        mean_atp_def = self._mean_atp_def_buf
        nlaz_glaz_transfer = 0.12 * self._ros_load * dt_s

        # Branchless sleep vs wake ROS / lipid / sleep_pressure update
        ros_slp = (self._ros_load * self._q_ros_sleep - nlaz_glaz_transfer).clamp_min(0.0)
        lip_slp = (self._glia_lipid_ros + nlaz_glaz_transfer) * beta_ox_q_t
        sp_slp = self._sleep_pressure * clear_q_t

        ros_in = (
            (
                float(p["k_ros_act"]) * mean_act
                + float(p["k_ros_reg_peak"]) * max_reg_act
                + float(p["k_ros_atp"]) * mean_atp_spend
            )
            * ros_20e_mult_t
            * dt_s
        )
        ros_wk = (self._ros_load * self._q_ros_wake + ros_in - nlaz_glaz_transfer).clamp(0.0, 10.0)
        lip_wk = ((self._glia_lipid_ros + nlaz_glaz_transfer) * math.exp(-dt_s / 45.0)).clamp(0.0, 10.0)
        d_sp = (
            float(p["k_sp_base_s"])
            + float(p["k_sp_ros_s"]) * (ros_wk + 0.5 * lip_wk)
            + float(p["k_sp_act_s"]) * mean_act
            + float(p["k_sp_reg_peak_s"]) * max_reg_act
            + float(p["k_sp_atp_s"]) * mean_atp_def
            + 0.04 * self.spatzle_cytokine
        ) * (1.0 - self._sleep_pressure).clamp_min(0.0) * dt_s
        sp_wk = (self._sleep_pressure + d_sp).clamp(0.0, 1.0)

        is_slp_b = eff_slp_f > 0.5
        self._ros_load.copy_(torch.where(is_slp_b, ros_slp, ros_wk))
        self._glia_lipid_ros.copy_(torch.where(is_slp_b, lip_slp, lip_wk))
        self._sleep_pressure.copy_(torch.where(is_slp_b, sp_slp, sp_wk))

        # Nemuri-modulated Sandman K2P endocytosis & elevated arousal threshold (Toda et al. Science 2019)
        da_wake = float(p["exr2_da_wake_gain"]) * eng.c_da_cx if hasattr(eng, "c_da_cx") else 0.0
        arousal_eff = arousal_t * (1.0 - 0.55 * nemuri_t)
        eff_sleep_drive = (
            self._sleep_pressure
            + 0.30 * self.spatzle_cytokine
            + 0.65 * nemuri_t
            - 0.45 * da_wake
            - 0.85 * arousal_eff
        )
        f_sand_tgt = torch.sigmoid(-(eff_sleep_drive - float(p["sandman_sp_half"])) / float(p["sandman_sp_slope"]))
        f_sand_tgt = torch.where(is_slp_b, torch.minimum(f_sand_tgt, self._sandman_sleep_cap), f_sand_tgt)
        self._sandman_surf.mul_(self._q_sandman).add_(f_sand_tgt, alpha=1.0 - self._q_sandman)

        # Emergent biophysical 0.7-1.1 Hz ER5 (Dmca1D/dNR1/dSK) slow-wave oscillator gated by visual TuBu -> ExR1 light
        r_tubu_norm = ((tubu_rate_new - 2.0) / 18.0).clamp(0.0, 1.5)
        r_exr1_norm = ((exr1_rate_new - 3.0) / 15.0).clamp(0.0, 1.5)
        vis_wake = torch.clamp(0.85 * r_tubu_norm + 0.75 * r_exr1_norm + vis_wake_ext_t, 0.0, 1.0)

        is_sw_stage = is_slp_b & ((stage_t == 1.0) | (stage_t == 2.0))
        sw_stage_f = is_sw_stage.to(torch.float32)
        stage_floor = torch.where(stage_t == 2.0, torch.full_like(stage_t, 0.72), torch.full_like(stage_t, 0.55))
        sp_drive = ((self._sleep_pressure + 0.45 * nemuri_t + 0.25 * self.spatzle_cytokine - 0.30) / 0.45).clamp(0.0, 1.0)
        sw_gate = torch.maximum(sp_drive, stage_floor) * sw_stage_f
        g_sw = sw_gate * (1.0 - 0.92 * vis_wake)

        m_sw = self.er5_sw_state[0:1]
        h_sw = self.er5_sw_state[1:2]
        ca_sw = self.er5_sw_state[2:3]
        v_sw = self.er5_sw_state[3:4]

        m_inf = torch.sigmoid((v_sw + 44.0) / 3.2)
        h_inf = torch.sigmoid(-(v_sw + 28.0) / 5.5)
        m_new = (m_sw + (dt_ms / 8.0) * (m_inf - m_sw)).clamp(0.0, 1.0)
        h_new = (h_sw + (dt_ms / 460.0) * (h_inf - h_sw)).clamp(0.0, 1.0)
        i_cal_sw = 1.55 * g_sw * m_new * h_new * (35.0 - v_sw)
        b_nmda_sw = 1.0 / (1.0 + 0.30 * torch.exp(-0.18 * (v_sw + 30.0)))
        i_nmda_sw = 0.65 * g_sw * b_nmda_sw * (0.0 - v_sw)
        ca3_sw = ca_sw * ca_sw * ca_sw
        i_sk_sw = 3.20 * (ca3_sw / (ca3_sw + 0.110592)) * (-80.0 - v_sw)
        i_leak_sw = 0.85 * (-58.0 - v_sw)
        i_vis_clamp = 3.50 * vis_wake * (-42.0 - v_sw)
        i_live_er5 = 0.04 * (v_er5_mean - v_sw)
        i_bias_sw = 16.5 * g_sw
        v_sw_new = (
            v_sw + (dt_ms / 18.0) * (i_leak_sw + i_cal_sw + i_nmda_sw + i_sk_sw + i_vis_clamp + i_live_er5 + i_bias_sw)
        ).clamp(-80.0, 10.0)
        ca_in_sw = 0.000108 * torch.clamp(i_cal_sw + 0.40 * i_nmda_sw, min=0.0) * m_new
        ca_sw_new = (ca_sw + dt_ms * (-ca_sw / 1180.0 + ca_in_sw)).clamp(0.0, 3.0)
        self.er5_sw_state.copy_(torch.cat((m_new, h_new, ca_sw_new, v_sw_new), dim=0))

        # Causal 0.3-2.0 Hz delta bandpass power & zero-crossing frequency tracker (pure GPU ops, zero sync!)
        v_fast_old = self._er5_aux_t[0:1]
        v_slow_old = self._er5_aux_t[1:2]
        p_delta_old = self._er5_aux_t[2:3]
        osc_hz_old = self._er5_aux_t[3:4]
        last_zc_old = self._er5_aux_t[4:5]
        prev_vd_old = self._er5_aux_t[5:6]
        sim_ms_new = self._er5_aux_t[9:10] + dt_ms

        v_fast_new = v_fast_old + (dt_ms / 70.0) * (v_sw_new - v_fast_old)
        v_slow_new = v_slow_old + (dt_ms / 550.0) * (v_sw_new - v_slow_old)
        vd_new = v_fast_new - v_slow_new
        p_inst = torch.clamp((vd_new * vd_new) / (8.5 * 8.5), 0.0, 1.0) * sw_stage_f
        p_delta_new = (p_delta_old + (dt_ms / 260.0) * (p_inst - p_delta_old)).clamp(0.0, 1.0)
        p_delta_new = torch.where(is_sw_stage, p_delta_new, p_delta_old * math.exp(-dt_ms / 120.0))

        up_zc = (prev_vd_old <= 0.0) & (vd_new > 0.0) & is_sw_stage & (vis_wake < 0.65)
        period_ms = sim_ms_new - last_zc_old
        valid_period = up_zc & (last_zc_old > 0.0) & (period_ms >= 500.0) & (period_ms <= 2500.0)
        f_inst = 1000.0 / period_ms.clamp(min=500.0, max=2500.0)
        osc_hz_upd = torch.where(
            valid_period,
            torch.where(osc_hz_old > 0.05, 0.55 * osc_hz_old + 0.45 * f_inst, f_inst),
            osc_hz_old,
        )
        osc_hz_new = torch.where(is_slp_b & (vis_wake < 0.68), osc_hz_upd, osc_hz_old * math.exp(-dt_ms / 350.0))
        last_zc_new = torch.where(up_zc, sim_ms_new, torch.where(is_sw_stage, last_zc_old, torch.full_like(last_zc_old, -1.0)))

        self._er5_aux_t.copy_(
            torch.cat(
                (
                    v_fast_new,
                    v_slow_new,
                    p_delta_new,
                    osc_hz_new,
                    last_zc_new,
                    vd_new,
                    exr1_rate_new,
                    tubu_rate_new,
                    er5_rate_new,
                    sim_ms_new,
                ),
                dim=0,
            )
        )

        # Decoupled sleep-circuit currents:
        #   1) dFB (FB6/FB7/FB8): Sandman K2P leak + constitutive ROS/Nemuri pacemaker (NO Sandman on ExR1!)
        if self.sleep_circuit_indices.numel() > 0:
            self.g_sandman_nS.copy_(self._sleep_g_sandman_max * self._sandman_surf)
            v_slp = v_act.index_select(0, self.sleep_circuit_indices)
            g_sand_eff = self._sleep_c_over_dt * (
                1.0 - torch.exp(-(self.g_sandman_nS * self._sleep_inv_c_dt))
            )
            i_sandman_pA = g_sand_eff * (self._e_k - v_slp)
            pace_mod = 0.75 + 0.50 * p_delta_new
            i_pace_pA = self._sleep_i_pacemaker * pace_mod * (
                1.0 + float(p["dfb_ros_boost"]) * (self._sleep_pressure + 0.35 * self.spatzle_cytokine + 0.45 * nemuri_t)
            )
            self._i_total_pA.index_add_(0, self.sleep_circuit_indices, (i_sandman_pA + i_pace_pA) * write_scale_t)

        #   2) ExR1 (Helicon): inhibited by dFB via AstA-R1 GIRK (3.2 nS) & excited by visual TuBu wake light
        if self.exr1_indices.numel() > 0:
            v_exr1 = v_act.index_select(0, self.exr1_indices)
            a_dfb = torch.clamp(
                torch.maximum(self._dfb_rate_hz / 25.0, (1.0 - self._sandman_surf) * eff_slp_f),
                0.0,
                1.0,
            )
            g_girk_exr1 = 3.2 * a_dfb * (0.25 + 0.75 * eff_slp_f)
            g_girk_exr1_eff = self._exr1_c_over_dt * (1.0 - torch.exp(-(g_girk_exr1 * self._exr1_inv_c_dt)))
            i_exr1_girk = g_girk_exr1_eff * (self._e_k - v_exr1)
            g_vis_exr1 = 2.6 * torch.clamp(r_tubu_norm + vis_wake_ext_t, 0.0, 1.5)
            i_exr1_vis = g_vis_exr1 * (0.0 - v_exr1)
            self._i_total_pA.index_add_(0, self.exr1_indices, (i_exr1_girk + i_exr1_vis) * write_scale_t)

        #   3) ER5 (R5 ring): coupled to emergent 0.7-1.1 Hz Dmca1D/dNR1/dSK slow-wave oscillation
        if self.er5_indices.numel() > 0:
            i_er5_sw = self._er5_g_tot * (
                0.85 * (v_sw_new + 58.0) * sw_stage_f + 0.45 * (v_sw_new + 58.0) * vis_wake
            )
            self._i_total_pA.index_add_(0, self.er5_indices, i_er5_sw * write_scale_t)

        if self.arousal_dn_indices.numel() > 0:
            dfb_drive = (self._dfb_rate_hz / 25.0).clamp(0.0, 1.0)
            damp_frac = torch.clamp(dfb_drive + 0.65 * eff_slp_f + 0.55 * nemuri_t + 0.95 * coma_t, 0.0, 1.0)
            g_damp = self._dn_g_damp_max * damp_frac
            v_dn = v_act.index_select(0, self.arousal_dn_indices)
            g_damp_eff = self._dn_c_over_dt * (1.0 - torch.exp(-(g_damp * self._dn_inv_c_dt)))
            i_damp_pA = g_damp_eff * (self._e_k - v_dn)
            self._i_total_pA.index_add_(0, self.arousal_dn_indices, i_damp_pA * write_scale_t)

    def _run_glia_full_step_core(self, eng: MaleCNSEngine, *, sleep_rec_mult: float) -> None:
        """Full 1 ms glia pre + TorchScript ATP/K_ATP + post BBB/sleep + engine current injection (CUDA-Graph-safe)."""
        p = self.params
        dt_ms = self.dt_ms
        self._run_glia_pre_subtypes(eng, cpu_skip_zero_spill=False)
        v_act, mean_atp_spend, mean_atp_def = _fused_glia_neuron_step(
            eng.last_spikes,
            eng.graded_release,
            self._g_syn_1d_buf,
            eng.v_soma_mV,
            eng.v_dend_mV,
            self._is_graded,
            self._inv_g_ld_norm,
            self._neuron_region_id,
            self._delta_ek_active_buf,
            self._g_k_leak,
            self._shuttle_for_atp_buf,
            self.atp,
            self.g_katp_nS,
            self._g_katp_max,
            self._c_eff_over_dt,
            self._inv_c_eff_dt,
            self._i_total_pA,
            float(p["k_graded_weight"]),
            float(p["atp_cost_spike"]),
            float(p["atp_cost_graded"]) * dt_ms,
            float(p["atp_cost_syn"]) * dt_ms,
            float(p["atp_recovery_rate_ms"]) * sleep_rec_mult * dt_ms,
            float(p["atp_rest"]),
            float(p["atp_floor"]),
            float(p["katp_atp_thresh"]),
            self._e_k,
        )
        self._v_act_buf.copy_(v_act)
        self._mean_atp_spend_buf.copy_(mean_atp_spend.unsqueeze(0))
        self._mean_atp_def_buf.copy_(mean_atp_def.unsqueeze(0))
        self._run_glia_post_bbb_sleep(eng)
        if (
            hasattr(eng, "_ext_i_s_pA")
            and hasattr(eng, "_ext_i_d_pA")
            and hasattr(eng, "_auto_dend_mask")
            and hasattr(eng, "_auto_siz_mask")
        ):
            col_ws = self._i_total_pA.unsqueeze(1) * self._glia_post_in_gpu[10]
            eng._ext_i_d_pA.addcmul_(col_ws, eng._auto_dend_mask)
            eng._ext_i_s_pA.addcmul_(col_ws, eng._auto_siz_mask)

    def _capture_full_cuda_graph(self, eng: MaleCNSEngine, *, eff_sleeping: bool) -> bool:
        """Capture Win32-safe single-replay full-step CUDA Graph for glia (pre + fused ATP + post + current add)."""
        if self._cg_disabled or self.device.type != "cuda":
            return False
        if not (
            hasattr(eng, "_ext_i_s_pA")
            and hasattr(eng, "_ext_i_d_pA")
            and hasattr(eng, "_auto_dend_mask")
            and hasattr(eng, "_auto_siz_mask")
        ):
            return False
        p = self.params
        sleep_rec_mult = float(p["atp_sleep_recovery_mult"]) if eff_sleeping else 1.0
        snaps = (
            self.alg_glu_ext.clone(),
            self.alg_gaba_ext.clone(),
            self.astro_ca.clone(),
            self.spatzle_cytokine.clone(),
            self.k_ext_mM.clone(),
            self.k_neuropil_mM.clone(),
            self.delta_ek_mV.clone(),
            self.pg_clock_phase.clone(),
            self.spg_mg_i.clone(),
            self.spg_mdr65.clone(),
            self.pg_tret1_expr.clone(),
            self.g_lactate.clone(),
            self._dfb_rate_hz.clone(),
            self._ros_load.clone(),
            self._glia_lipid_ros.clone(),
            self._sleep_pressure.clone(),
            self._sandman_surf.clone(),
            self.g_sandman_nS.clone(),
            self.er5_sw_state.clone(),
            self._er5_aux_t.clone(),
            self.atp.clone(),
            self.g_katp_nS.clone(),
            self._i_total_pA.clone(),
            self._v_act_buf.clone(),
            self._mean_atp_spend_buf.clone(),
            self._mean_atp_def_buf.clone(),
        )
        saved_pre15 = self._glia_pre_in_gpu[15].clone()
        saved_post10 = self._glia_post_in_gpu[10].clone()
        try:
            self._glia_pre_in_gpu[15] = 0.0
            self._glia_post_in_gpu[10] = 0.0
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run_glia_full_step_core(eng, sleep_rec_mult=sleep_rec_mult)
            torch.cuda.current_stream(self.device).wait_stream(stream)

            g_full = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_full):
                self._run_glia_full_step_core(eng, sleep_rec_mult=sleep_rec_mult)
            self._cg_full_map[(bool(eff_sleeping), id(eng))] = g_full
            self._cg_eng = eng
            ok = True
        except RuntimeError:
            self._cg_full_map.clear()
            ok = False
        finally:
            self._glia_pre_in_gpu[15].copy_(saved_pre15)
            self._glia_post_in_gpu[10].copy_(saved_post10)
            (
                s_glu, s_gaba, s_aca, s_spz, s_ke, s_kn, s_dek, s_pcp,
                s_mg, s_mdr, s_tr, s_lac, s_dfb, s_ros, s_lip, s_sp, s_snd, s_gsnd,
                s_er5_sw, s_er5_aux, s_atp, s_gkatp, s_itot, s_vact, s_ms, s_md,
            ) = snaps
            self.alg_glu_ext.copy_(s_glu)
            self.alg_gaba_ext.copy_(s_gaba)
            self.astro_ca.copy_(s_aca)
            self.spatzle_cytokine.copy_(s_spz)
            self.k_ext_mM.copy_(s_ke)
            self.k_neuropil_mM.copy_(s_kn)
            self.delta_ek_mV.copy_(s_dek)
            self.pg_clock_phase.copy_(s_pcp)
            self.spg_mg_i.copy_(s_mg)
            self.spg_mdr65.copy_(s_mdr)
            self.pg_tret1_expr.copy_(s_tr)
            self.g_lactate.copy_(s_lac)
            self._dfb_rate_hz.copy_(s_dfb)
            self._ros_load.copy_(s_ros)
            self._glia_lipid_ros.copy_(s_lip)
            self._sleep_pressure.copy_(s_sp)
            self._sandman_surf.copy_(s_snd)
            self.g_sandman_nS.copy_(s_gsnd)
            self.er5_sw_state.copy_(s_er5_sw)
            self._er5_aux_t.copy_(s_er5_aux)
            self.atp.copy_(s_atp)
            self.g_katp_nS.copy_(s_gkatp)
            self._i_total_pA.copy_(s_itot)
            self._v_act_buf.copy_(s_vact)
            self._mean_atp_spend_buf.copy_(s_ms)
            self._mean_atp_def_buf.copy_(s_md)
        return ok

    def _capture_cuda_graphs(self, eng: MaleCNSEngine) -> bool:
        """Capture Win32-safe CUDA Graphs for the pre- and post-fused glial ODE blocks (zero side effects)."""
        if self._cg_disabled or self.device.type != "cuda":
            return False
        # Snapshot small mutable state tensors (~1.2 KB total) so capture leaves 0.0 side effects
        snaps = (
            self.alg_glu_ext.clone(),
            self.alg_gaba_ext.clone(),
            self.astro_ca.clone(),
            self.spatzle_cytokine.clone(),
            self.k_ext_mM.clone(),
            self.k_neuropil_mM.clone(),
            self.delta_ek_mV.clone(),
            self.pg_clock_phase.clone(),
            self.spg_mg_i.clone(),
            self.spg_mdr65.clone(),
            self.pg_tret1_expr.clone(),
            self.g_lactate.clone(),
            self._dfb_rate_hz.clone(),
            self._ros_load.clone(),
            self._glia_lipid_ros.clone(),
            self._sleep_pressure.clone(),
            self._sandman_surf.clone(),
            self.g_sandman_nS.clone(),
            self.er5_sw_state.clone(),
            self._er5_aux_t.clone(),
        )
        try:
            # Zero write_scale during warmup/capture so eng buffers are untouched
            self._glia_pre_in_gpu[15] = 0.0
            self._glia_post_in_gpu[10] = 0.0
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run_glia_pre_subtypes(eng, cpu_skip_zero_spill=False)
                    self._run_glia_post_bbb_sleep(eng)
            torch.cuda.current_stream(self.device).wait_stream(stream)

            g_pre = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_pre):
                self._run_glia_pre_subtypes(eng, cpu_skip_zero_spill=False)

            g_post = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_post):
                self._run_glia_post_bbb_sleep(eng)

            self._cg_pre = g_pre
            self._cg_post = g_post
            self._cg_eng = eng
            ok = True
        except RuntimeError:
            self._cg_disabled = True
            self._cg_pre = None
            self._cg_post = None
            self._cg_eng = None
            ok = False
        finally:
            (
                s_glu, s_gaba, s_aca, s_spz, s_ke, s_kn, s_dek, s_pcp,
                s_mg, s_mdr, s_tr, s_lac, s_dfb, s_ros, s_lip, s_sp, s_snd, s_gsnd,
                s_er5_sw, s_er5_aux,
            ) = snaps
            self.alg_glu_ext.copy_(s_glu)
            self.alg_gaba_ext.copy_(s_gaba)
            self.astro_ca.copy_(s_aca)
            self.spatzle_cytokine.copy_(s_spz)
            self.k_ext_mM.copy_(s_ke)
            self.k_neuropil_mM.copy_(s_kn)
            self.delta_ek_mV.copy_(s_dek)
            self.pg_clock_phase.copy_(s_pcp)
            self.spg_mg_i.copy_(s_mg)
            self.spg_mdr65.copy_(s_mdr)
            self.pg_tret1_expr.copy_(s_tr)
            self.g_lactate.copy_(s_lac)
            self._dfb_rate_hz.copy_(s_dfb)
            self._ros_load.copy_(s_ros)
            self._glia_lipid_ros.copy_(s_lip)
            self._sleep_pressure.copy_(s_sp)
            self._sandman_surf.copy_(s_snd)
            self.g_sandman_nS.copy_(s_gsnd)
            self.er5_sw_state.copy_(s_er5_sw)
            self._er5_aux_t.copy_(s_er5_aux)
        return ok

    @torch.no_grad()
    @torch.no_grad()
    def step_1ms(
        self,
        engine: MaleCNSEngine | None = None,
        *,
        is_sleeping: bool = False,
        arousal_shock: float = 0.0,
        circadian_hour: float = 2.0,
        energy_reserve: float = 0.55,
        tracheal_po2_kPa: float = 18.0,
        tracheal_po2_3_kPa: Sequence[float] | None = None,
        temp_3_c: Sequence[float] | None = None,
        trehalose_3_mM: Sequence[float] | None = None,
        vnc_muscle_power_uW: Sequence[float] | None = None,
        nemuri_level: float = 0.0,
        hsp70_level: float = 0.0,
        chill_coma_state: float = 0.0,
        hemo_k_excess: float = 0.0,
        ecdysone_20e: float = 0.12,
        visual_wake_drive: float = 0.0,
        return_metrics: bool = True,
        sync_interval_ms: int = 10,
    ) -> dict[str, float]:
        """Advance 4-subtype glia (`ALG/EG/CG/PG-SPG`), ATP shuttle, emergent ER5 slow waves & Nemuri/Hsp70 by 1 ms."""
        eng = self._engine if engine is None else engine
        p = self.params
        dt_ms = self.dt_ms
        dt_s = self.dt_s

        nemuri_v = max(0.0, min(1.0, float(nemuri_level)))
        hsp70_v = max(0.0, min(1.0, float(hsp70_level)))
        coma_v = max(0.0, min(1.0, float(chill_coma_state)))
        hemo_k_v = max(0.0, min(1.0, float(hemo_k_excess)))
        e20_v = max(0.05, min(1.0, float(ecdysone_20e)))
        vis_ext_v = max(0.0, min(1.0, float(visual_wake_drive)))
        self._last_nemuri_level = nemuri_v
        self._last_hsp70_level = hsp70_v
        self._last_chill_coma = coma_v

        # Autonomous hysteretic wake <-> sleep state machine (zero extra CUDA syncs: 1 packed 3-float read / sync_interval_ms!)
        step_idx = int(round(self._sim_time_ms / max(dt_ms, 1e-6)))
        s_int = max(1, int(sync_interval_ms))
        enter_sp_eff_est = max(0.25, float(p["auto_sleep_enter_sp"]) - 0.50 * nemuri_v)
        awake_far = (
            (not is_sleeping)
            and (not self._cached_auto_sleep)
            and (nemuri_v < 0.25)
            and (self._cached_sp_val < enter_sp_eff_est - 0.05)
        )
        eff_sync_int = max(s_int, 250) if awake_far else s_int
        need_sync = (self.device.type == "cpu") or (step_idx > 0 and (step_idx % eff_sync_int) == 0)
        if need_sync:
            sync_vals = (
                torch.stack((self._sleep_pressure[0], self._er5_aux_t[2], self._er5_aux_t[3]))
                .detach()
                .cpu()
                .tolist()
            )
            self._cached_sp_val = float(sync_vals[0])
            self._last_delta_power = float(sync_vals[1])
            self._last_er5_sw_hz = float(sync_vals[2])
        sp_cur = self._cached_sp_val
        auto_now = self._cached_auto_sleep
        wake_thresh = 0.35 + 0.40 * nemuri_v
        enter_sp_eff = max(0.25, float(p["auto_sleep_enter_sp"]) - 0.50 * nemuri_v)
        if arousal_shock >= wake_thresh:
            auto_now = False
        elif (
            (not auto_now)
            and (sp_cur >= enter_sp_eff or nemuri_v >= 0.45)
            and arousal_shock < (0.15 + 0.25 * nemuri_v)
        ):
            auto_now = True
        elif auto_now and sp_cur <= float(p["auto_sleep_exit_sp"]) and nemuri_v < 0.25:
            auto_now = False
        if auto_now != self._cached_auto_sleep:
            self._cached_auto_sleep = auto_now
            self._auto_sleep_flag.fill_(1.0 if auto_now else 0.0)
        eff_sleeping = bool(is_sleeping or auto_now)

        if eff_sleeping:
            bout_ms = self._cached_bout_ms + dt_ms
            self._cached_bout_ms = bout_ms
            self._sleep_bout_ms.fill_(bout_ms)
            if nemuri_v > 0.35:
                stage = 2
            elif sp_cur <= 0.75:
                cyc_ms = bout_ms % 4500.0
                if bout_ms < 550.0 or cyc_ms >= 3200.0:
                    stage = 3
                elif cyc_ms >= 1400.0:
                    stage = 2
                else:
                    stage = 1
            else:
                if bout_ms < 1200.0 or ((bout_ms % 1800.0) < 1250.0):
                    stage = 2
                else:
                    stage = 3
        else:
            if self._cached_bout_ms != 0.0:
                self._cached_bout_ms = 0.0
                self._sleep_bout_ms.zero_()
            stage = 0
        self._last_sleep_stage = stage

        # Pack ALL scalar/tagma parameters into 2 small static buffers (1 non-blocking H2D copy each!)
        pre_c = self._glia_pre_in_cpu
        if temp_3_c is not None:
            t0, t1, t2 = float(temp_3_c[0]), float(temp_3_c[1]), float(temp_3_c[2])
            pre_c[0] = t0 if math.isfinite(t0) else 23.0
            pre_c[1] = t1 if math.isfinite(t1) else 23.0
            pre_c[2] = t2 if math.isfinite(t2) else 23.0
        else:
            t_b = float(getattr(eng, "body_temp_c", 23.0))
            t_b = t_b if math.isfinite(t_b) else 23.0
            pre_c[0] = pre_c[1] = pre_c[2] = t_b
        self._last_temp_head_c = float(pre_c[0])
        if tracheal_po2_3_kPa is not None:
            po0, po1, po2 = float(tracheal_po2_3_kPa[0]), float(tracheal_po2_3_kPa[1]), float(tracheal_po2_3_kPa[2])
            pre_c[3] = max(0.0, po0 if math.isfinite(po0) else 21.0)
            pre_c[4] = max(0.0, po1 if math.isfinite(po1) else 21.0)
            pre_c[5] = max(0.0, po2 if math.isfinite(po2) else 21.0)
        else:
            p0_raw = float(tracheal_po2_kPa)
            p0 = max(0.0, p0_raw if math.isfinite(p0_raw) else 21.0)
            pre_c[3] = pre_c[4] = pre_c[5] = p0
        if trehalose_3_mM is not None:
            tr_a, tr_b, tr_c = float(trehalose_3_mM[0]), float(trehalose_3_mM[1]), float(trehalose_3_mM[2])
            pre_c[6] = max(0.0, tr_a if math.isfinite(tr_a) else 60.0)
            pre_c[7] = max(0.0, tr_b if math.isfinite(tr_b) else 60.0)
            pre_c[8] = max(0.0, tr_c if math.isfinite(tr_c) else 60.0)
        else:
            er_raw = float(energy_reserve)
            tr0 = max(0.0, 60.0 * (er_raw if math.isfinite(er_raw) else 1.0))
            pre_c[6] = pre_c[7] = pre_c[8] = tr0
        pes_conv_mult = 1.8 if stage == 2 else 1.0
        sleep_mult = float(p["sleep_clearance_mult"]) * pes_conv_mult if eff_sleeping else 1.0
        pre_c[9] = max(0.01, float(self.eaat1_scale))
        pre_c[10] = max(0.01, float(self.gat_scale))
        pre_c[11] = sleep_mult
        pre_c[12] = 0.70 if stage == 2 else 1.0
        pre_c[13] = max(0.0, float(getattr(eng, "pharm_oa_bath", 0.0)))
        pre_c[14] = 0.3 if eff_sleeping else 1.0
        pre_c[15] = 1.0
        pre_c[16] = float(p["ct_max_c"]) + 0.7 * hsp70_v + 0.25 * max(0.0, e20_v - 0.12)
        pre_c[17] = float(p["ct_min_c"])
        pre_c[18] = hemo_k_v
        ros_20e_mult = 1.0 - 0.15 * max(0.0, e20_v - 0.12) / 0.88
        pre_c[19] = ros_20e_mult

        t_s_now = self._sim_time_ms * 1e-3
        post_c = self._glia_post_in_cpu
        circ_f = float(circadian_hour)
        post_c[0] = 2.0 * math.pi * ((circ_f if math.isfinite(circ_f) else 12.0) % 24.0) / 24.0
        post_c[1] = 1.0 if eff_sleeping else 0.0
        ar_f = float(arousal_shock)
        post_c[2] = ar_f if math.isfinite(ar_f) else 0.0
        post_c[3] = 1.0
        if vnc_muscle_power_uW is not None:
            post_c[4] = 0.0028 * max(0.0, float(vnc_muscle_power_uW[0])) * dt_s
            post_c[5] = 0.0028 * max(0.0, float(vnc_muscle_power_uW[1])) * dt_s
            post_c[6] = 0.0028 * max(0.0, float(vnc_muscle_power_uW[2])) * dt_s
        else:
            post_c[4] = post_c[5] = post_c[6] = 0.0
        post_c[7] = math.exp(-dt_s * (1.45 if stage == 2 else 1.0) / float(p["tau_sleep_clear_s"]))
        post_c[8] = math.exp(-dt_s * (2.4 if stage == 2 else 1.4) / 2.5)
        post_c[9] = float(p["lactate_sleep_refill_mult"]) if eff_sleeping else 1.0
        post_c[10] = 1.0
        post_c[11] = nemuri_v
        post_c[12] = coma_v
        post_c[13] = ros_20e_mult
        post_c[14] = float(stage)
        post_c[15] = vis_ext_v

        self._glia_pre_in_gpu.copy_(pre_c, non_blocking=True)
        self._glia_post_in_gpu.copy_(post_c, non_blocking=True)

        # Unified single-replay full-step CUDAGraph on CUDA (pre + TorchScript ATP/K_ATP + post + current add!)
        used_full_cg = False
        if (not self._cg_disabled) and self.device.type == "cuda" and (not torch.cuda.is_current_stream_capturing()):
            if self._cg_eng is not eng:
                self._cg_full_map.clear()
                self._cg_pre = None
                self._cg_post = None
            fk = (bool(eff_sleeping), id(eng))
            g_full = self._cg_full_map.get(fk)
            if g_full is None:
                if self._capture_full_cuda_graph(eng, eff_sleeping=bool(eff_sleeping)):
                    g_full = self._cg_full_map.get(fk)
            if g_full is not None:
                try:
                    g_full.replay()
                    used_full_cg = True
                    eng._glia_injected_ek_leak = True
                    eng._has_ext_input = True
                except RuntimeError:
                    self._cg_full_map.clear()
                    used_full_cg = False

        if not used_full_cg:
            use_cg = False
            if (not self._cg_disabled) and self.device.type == "cuda":
                if self._cg_pre is None or self._cg_eng is not eng:
                    use_cg = self._capture_cuda_graphs(eng)
                    # Always restore live write_scale=1.0 values even if capture fell back to eager
                    self._glia_pre_in_gpu.copy_(pre_c, non_blocking=True)
                    self._glia_post_in_gpu.copy_(post_c, non_blocking=True)
                else:
                    use_cg = True

            # 1. Pre-fused 4-subtype glial ODEs (CUDAGraph on CUDA, eager on CPU)
            if use_cg:
                self._cg_pre.replay()
            else:
                self._run_glia_pre_subtypes(eng, cpu_skip_zero_spill=(self.device.type == "cpu"))

            # 2. Untouched TorchScript-fused O(N) ATP, K_ATP & Nernst [K+]_o current kernel!
            sleep_rec_mult = float(p["atp_sleep_recovery_mult"]) if eff_sleeping else 1.0
            v_act, mean_atp_spend, mean_atp_def = _fused_glia_neuron_step(
                eng.last_spikes,
                eng.graded_release,
                self._g_syn_1d_buf,
                eng.v_soma_mV,
                eng.v_dend_mV,
                self._is_graded,
                self._inv_g_ld_norm,
                self._neuron_region_id,
                self._delta_ek_active_buf,
                self._g_k_leak,
                self._shuttle_for_atp_buf,
                self.atp,
                self.g_katp_nS,
                self._g_katp_max,
                self._c_eff_over_dt,
                self._inv_c_eff_dt,
                self._i_total_pA,
                float(p["k_graded_weight"]),
                float(p["atp_cost_spike"]),
                float(p["atp_cost_graded"]) * dt_ms,
                float(p["atp_cost_syn"]) * dt_ms,
                float(p["atp_recovery_rate_ms"]) * sleep_rec_mult * dt_ms,
                float(p["atp_rest"]),
                float(p["atp_floor"]),
                float(p["katp_atp_thresh"]),
                self._e_k,
            )
            self._v_act_buf.copy_(v_act)
            self._mean_atp_spend_buf.copy_(mean_atp_spend.unsqueeze(0))
            self._mean_atp_def_buf.copy_(mean_atp_def.unsqueeze(0))

            # 3. Post-fused PG/SPG BBB, Tret1-1, lactate, ROS/Sandman & decoupled dFB/ExR1/ER5 block
            if use_cg:
                self._cg_post.replay()
            else:
                self._run_glia_post_bbb_sleep(eng)
                if self.device.type == "cpu":
                    self._last_bbb_perm = float((1.0 - 0.72 * self.spg_mdr65[0]).clamp(0.25, 1.0).item())
                    self._last_delta_power = float(self._er5_aux_t[2].item())
                    self._last_er5_sw_hz = float(self._er5_aux_t[3].item())

        # Deep-Sleep Stage 2 (~0.5 Hz) Proboscis-Extension Sleep (PES) convective pumping (van Alphen Sci. Adv. 2021)
        if stage == 2 and self.mn9_pes_indices.numel() > 0:
            pes_phase = (t_s_now * float(p["pes_freq_hz"])) % 1.0
            if pes_phase < 0.22:
                eng.add_external_conductance(self.mn9_pes_indices, g_exc_nS=1.65)

        if not used_full_cg:
            # Inject vectorized glial + metabolic + sleep currents into `MaleCNSEngine` (fast global path when available!)
            eng._glia_injected_ek_leak = True
            if hasattr(eng, "add_global_current_pA"):
                eng.add_global_current_pA(self._i_total_pA)
            else:
                eng.add_external_current_pA(self._all_idx, self._i_total_pA)
        self._sim_time_ms += dt_ms

        return self.summary_metrics() if return_metrics else {}

    # -----------------------------------------------------------------------
    # Zero-Drift Pickle-Free Tensor Serialization (Backward-Compatible with v1.2)
    # -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Serialize complete 4-subtype glial, metabolic, BBB, and sleep state (`0.0` drift, pickle-free)."""
        bbb_p = float((1.0 - 0.72 * self.spg_mdr65[0]).clamp(0.25, 1.0).item())
        self._last_bbb_perm = bbb_p
        self._last_delta_power = float(self._er5_aux_t[2].item())
        self._cached_sp_val = float(self._sleep_pressure[0].item())
        return {
            "num_neurons": int(self.num_neurons),
            "sim_time_ms": float(self._sim_time_ms),
            "last_sleep_stage": int(self._last_sleep_stage),
            "last_delta_power": float(self._last_delta_power),
            "last_bbb_perm": float(bbb_p),
            "k_ext_mM": self.k_ext_mM.detach().cpu().clone(),
            "k_neuropil_mM": self.k_neuropil_mM.detach().cpu().clone(),
            "delta_ek_mV": self.delta_ek_mV.detach().cpu().clone(),
            "g_lactate": self.g_lactate.detach().cpu().clone(),
            "astro_ca": self.astro_ca.detach().cpu().clone(),
            "alg_glu_ext": self.alg_glu_ext.detach().cpu().clone(),
            "alg_gaba_ext": self.alg_gaba_ext.detach().cpu().clone(),
            "eg_barrier": self.eg_barrier.detach().cpu().clone(),
            "spg_mg_i": self.spg_mg_i.detach().cpu().clone(),
            "spg_mdr65": self.spg_mdr65.detach().cpu().clone(),
            "pg_tret1_expr": self.pg_tret1_expr.detach().cpu().clone(),
            "pg_clock_phase": self.pg_clock_phase.detach().cpu().clone(),
            "atp": self.atp.detach().cpu().clone(),
            "g_katp_nS": self.g_katp_nS.detach().cpu().clone(),
            "g_sandman_nS": self.g_sandman_nS.detach().cpu().clone(),
            "ros_load": self._ros_load.detach().cpu().clone(),
            "glia_lipid_ros": self._glia_lipid_ros.detach().cpu().clone(),
            "spatzle_cytokine": self.spatzle_cytokine.detach().cpu().clone(),
            "sleep_pressure": self._sleep_pressure.detach().cpu().clone(),
            "sandman_surf": self._sandman_surf.detach().cpu().clone(),
            "auto_sleep_flag": self._auto_sleep_flag.detach().cpu().clone(),
            "sleep_bout_ms": self._sleep_bout_ms.detach().cpu().clone(),
            "dfb_rate_hz": self._dfb_rate_hz.detach().cpu().clone(),
            # Compact tensor packing the 4 scalar sleep/BBB fields so FlyNet.save() auto-persists them!
            "sleep_bbb_meta": torch.tensor(
                [
                    float(self._last_sleep_stage),
                    float(self._last_delta_power),
                    float(bbb_p),
                    float(self._cached_sp_val),
                ],
                dtype=torch.float64,
            ),
            "nemuri_hsp_vec": torch.tensor(
                [float(self._last_nemuri_level), float(self._last_hsp70_level)],
                dtype=torch.float32,
            ),
            "er5_sw_state": self.er5_sw_state.detach().cpu().clone(),
            "er5_sw_aux": self._er5_aux_t.detach().cpu().clone(),
            "coma_meta": torch.tensor(
                [float(self._last_chill_coma), float(self._last_temp_head_c)],
                dtype=torch.float32,
            ),
            "transporter_scales": torch.tensor(
                [float(self.eaat1_scale), float(self.gat_scale)],
                dtype=torch.float32,
            ),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete 4-subtype glial, metabolic, BBB, and sleep state with exact `0.0` drift."""
        if int(state["num_neurons"]) != self.num_neurons:
            raise ValueError(
                f"GliaMetabolismSleepEngine neuron count mismatch: "
                f"state has {state['num_neurons']}, engine has {self.num_neurons}"
            )
        dev = self.device
        p = self.params
        self.k_ext_mM.copy_(state["k_ext_mM"].to(device=dev, dtype=torch.float32))
        if "k_neuropil_mM" in state:
            self.k_neuropil_mM.copy_(state["k_neuropil_mM"].to(device=dev, dtype=torch.float32))
        else:
            self.k_neuropil_mM.copy_(self.k_ext_mM)
        self.delta_ek_mV.copy_(state["delta_ek_mV"].to(device=dev, dtype=torch.float32))
        self.g_lactate.copy_(state["g_lactate"].to(device=dev, dtype=torch.float32))
        if "astro_ca" in state:
            self.astro_ca.copy_(state["astro_ca"].to(device=dev, dtype=torch.float32))
        else:
            self.astro_ca.zero_()
        if "alg_glu_ext" in state:
            self.alg_glu_ext.copy_(state["alg_glu_ext"].to(device=dev, dtype=torch.float32))
        else:
            self.alg_glu_ext.zero_()
        if "alg_gaba_ext" in state:
            self.alg_gaba_ext.copy_(state["alg_gaba_ext"].to(device=dev, dtype=torch.float32))
        else:
            self.alg_gaba_ext.zero_()
        if "eg_barrier" in state:
            self.eg_barrier.copy_(state["eg_barrier"].to(device=dev, dtype=torch.float32))
        else:
            self.eg_barrier.fill_(1.0)
        if "spg_mg_i" in state and "spg_mdr65" in state:
            self.spg_mg_i.copy_(state["spg_mg_i"].to(device=dev, dtype=torch.float32))
            self.spg_mdr65.copy_(state["spg_mdr65"].to(device=dev, dtype=torch.float32))
        else:
            self.equilibrate_circadian_bbb(2.0, is_sleeping=False)
        if "pg_tret1_expr" in state:
            self.pg_tret1_expr.copy_(state["pg_tret1_expr"].to(device=dev, dtype=torch.float32))
        else:
            self.pg_tret1_expr.fill_(1.0)
        if "pg_clock_phase" in state:
            self.pg_clock_phase.copy_(state["pg_clock_phase"].to(device=dev, dtype=torch.float32))
        else:
            self.pg_clock_phase.fill_(2.0 * math.pi * (2.0 / 24.0))

        self.atp.copy_(state["atp"].to(device=dev, dtype=torch.float32))
        self.g_katp_nS.copy_(state["g_katp_nS"].to(device=dev, dtype=torch.float32))
        if self.g_sandman_nS.numel() > 0 and "g_sandman_nS" in state:
            self.g_sandman_nS.copy_(state["g_sandman_nS"].to(device=dev, dtype=torch.float32))
        self._ros_load.copy_(state["ros_load"].to(device=dev, dtype=torch.float32))
        if "glia_lipid_ros" in state:
            self._glia_lipid_ros.copy_(state["glia_lipid_ros"].to(device=dev, dtype=torch.float32))
        else:
            self._glia_lipid_ros.zero_()
        if "spatzle_cytokine" in state:
            self.spatzle_cytokine.copy_(state["spatzle_cytokine"].to(device=dev, dtype=torch.float32))
        else:
            self.spatzle_cytokine.zero_()
        self._sleep_pressure.copy_(state["sleep_pressure"].to(device=dev, dtype=torch.float32))
        if "sandman_surf" in state:
            self._sandman_surf.copy_(state["sandman_surf"].to(device=dev, dtype=torch.float32))
        if "auto_sleep_flag" in state:
            self._auto_sleep_flag.copy_(state["auto_sleep_flag"].to(device=dev, dtype=torch.float32))
        else:
            self._auto_sleep_flag.zero_()
        if "sleep_bout_ms" in state:
            self._sleep_bout_ms.copy_(state["sleep_bout_ms"].to(device=dev, dtype=torch.float32))
        else:
            self._sleep_bout_ms.zero_()
        self._dfb_rate_hz.copy_(state["dfb_rate_hz"].to(device=dev, dtype=torch.float32))
        if "transporter_scales" in state:
            ts_l = state["transporter_scales"].detach().cpu().reshape(-1).tolist()
            if len(ts_l) >= 1:
                self.eaat1_scale = float(ts_l[0])
            if len(ts_l) >= 2:
                self.gat_scale = float(ts_l[1])
        else:
            self.eaat1_scale = float(self.params["eaat1_scale"])
            self.gat_scale = float(self.params["gat_scale"])
        self._sim_time_ms = float(state["sim_time_ms"])

        # Restore cached sleep & BBB scalars cleanly (supports v1.3 sleep_bbb_meta, scalar keys, and legacy v1.2)
        self._cached_auto_sleep = bool(float(self._auto_sleep_flag.item()) > 0.5)
        self._cached_bout_ms = float(self._sleep_bout_ms.item())
        if "sleep_bbb_meta" in state:
            meta = state["sleep_bbb_meta"].detach().cpu().to(dtype=torch.float64).tolist()
            self._last_sleep_stage = int(round(meta[0])) if len(meta) >= 1 else 0
            self._last_delta_power = float(meta[1]) if len(meta) >= 2 else 0.0
            self._last_bbb_perm = float(meta[2]) if len(meta) >= 3 else float((1.0 - 0.72 * self.spg_mdr65[0]).clamp(0.25, 1.0).item())
            self._cached_sp_val = float(meta[3]) if len(meta) >= 4 else float(self._sleep_pressure.item())
        else:
            self._last_sleep_stage = int(state.get("last_sleep_stage", 0))
            self._last_delta_power = float(state.get("last_delta_power", 0.0))
            if "last_bbb_perm" in state:
                self._last_bbb_perm = float(state["last_bbb_perm"])
            else:
                self._last_bbb_perm = float((1.0 - 0.72 * self.spg_mdr65[0]).clamp(0.25, 1.0).item())
            self._cached_sp_val = float(self._sleep_pressure.item())
        nt_thresh = float(p["nt_spill_thresh"])
        self._last_glu_spill_reg.copy_(0.32 * (self.alg_glu_ext - nt_thresh).clamp_min(0.0))
        self._last_gaba_spill_reg.copy_(0.28 * (self.alg_gaba_ext - nt_thresh).clamp_min(0.0))

        # Restore optional v1.4 Nemuri/Hsp70 & emergent ER5 slow-wave state (legacy v1.2/v1.3 safe)
        if "nemuri_hsp_vec" in state:
            nh = state["nemuri_hsp_vec"].detach().cpu().to(dtype=torch.float32).tolist()
            self._last_nemuri_level = float(nh[0]) if len(nh) >= 1 else 0.0
            self._last_hsp70_level = float(nh[1]) if len(nh) >= 2 else 0.0
        else:
            self._last_nemuri_level = 0.0
            self._last_hsp70_level = 0.0
        if "er5_sw_state" in state:
            self.er5_sw_state.copy_(state["er5_sw_state"].to(device=dev, dtype=torch.float32))
        else:
            self.er5_sw_state.copy_(
                torch.tensor([0.05, 0.90, 0.05, -56.0], dtype=torch.float32, device=dev)
            )
        if "er5_sw_aux" in state:
            self._er5_aux_t.copy_(state["er5_sw_aux"].to(device=dev, dtype=torch.float32))
            self._last_er5_sw_hz = float(self._er5_aux_t[3].item())
        else:
            self._er5_aux_t.copy_(
                torch.tensor(
                    [-56.0, -56.0, float(self._last_delta_power), 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, float(self._sim_time_ms)],
                    dtype=torch.float32,
                    device=dev,
                )
            )
            self._last_er5_sw_hz = 0.0
        if "coma_meta" in state:
            cm = state["coma_meta"].detach().cpu().to(dtype=torch.float32).tolist()
            self._last_chill_coma = float(cm[0]) if len(cm) >= 1 else 0.0
            self._last_temp_head_c = float(cm[1]) if len(cm) >= 2 else 23.0
        else:
            self._last_chill_coma = 0.0
            self._last_temp_head_c = 23.0
