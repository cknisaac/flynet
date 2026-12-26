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
    "ct_min_c": 8.5,                 # Critical chill-coma spreading depolarization onset
    "tau_k_clear_ms": 600.0,         # Glial Kir + Na+/K+-ATPase clearance time constant
    "sleep_clearance_mult": 2.5,     # 2.5x glymphatic/convective clearance during sleep
    "k_sync_diff_rate_ms": 0.0012,   # Innexin gap-junctional syncytial diffusion rate (ms^-1)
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


def _build_syncytium_laplacian(device: torch.device) -> torch.Tensor:
    """Build symmetric gap-junctional diffusion Laplacian `(16, 16)` conserving total K+."""
    adj = np.zeros((NUM_GLIAL_REGIONS, NUM_GLIAL_REGIONS), dtype=np.float32)
    for src, dst, weight in _SYNCYTIUM_EDGES:
        i = REGION_NAME_TO_ID[src]
        j = REGION_NAME_TO_ID[dst]
        adj[i, j] = float(weight)
        adj[j, i] = float(weight)
    deg = adj.sum(axis=1)
    lap = adj - np.diag(deg)
    return torch.from_numpy(lap).to(device=device, dtype=torch.float32)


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
                dfb_list.append(i)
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
        self._syncytium_lap = _build_syncytium_laplacian(dev)

        # Glial regional census weights (astrocyte-like, cortex, ensheathing ~15,400 total)
        self._region_glia_counts = torch.tensor(
            REGION_GLIAL_COUNTS, dtype=torch.float32, device=dev
        )
        # Glia-to-neuron regional buffering capacity factor (centered around 1.0; Kremer et al. 2017)
        glia_per_n = (self._region_glia_counts / float(TOTAL_CNS_GLIA)) / (
            torch.from_numpy(np.maximum(counts_np.astype(np.float32), 1.0) / float(max(1, n))).to(device=dev)
        )
        self._region_glia_factor = torch.clamp(glia_per_n.sqrt(), 0.65, 1.65)
        mn9_np = engine.tables_np.get("idx_MN_PER", np.zeros(0, dtype=np.int64)).astype(np.int64)
        self.mn9_pes_indices = torch.from_numpy(mn9_np).to(device=dev, dtype=torch.long)

        # 2. Discover real MaleCNS v1.0 dFB (FB6/7/8), ExR1, R5 (ER5), DPM, MB, and locomotor DN indices
        dfb_np, exr1_np, er5_np, all_sleep_np, uses_fb = _discover_sleep_circuit_indices(engine)
        self.uses_lite_sleep_homologs: bool = bool(uses_fb)
        self.dfb_indices = torch.from_numpy(dfb_np).to(device=dev, dtype=torch.long)
        self.exr1_indices = torch.from_numpy(exr1_np).to(device=dev, dtype=torch.long)
        self.er5_indices = torch.from_numpy(er5_np).to(device=dev, dtype=torch.long)
        self.sleep_circuit_indices = torch.from_numpy(all_sleep_np).to(device=dev, dtype=torch.long)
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

        # Sleep-circuit static conductance scales
        if self.sleep_circuit_indices.numel() > 0:
            g_tot_slp = self._g_tot.index_select(0, self.sleep_circuit_indices)
            self._sleep_g_sandman_max = g_tot_slp * float(params["sandman_g_rel_max"])
            self._sleep_i_pacemaker = g_tot_slp * float(params["dfb_pacemaker_mV"])
            self._sleep_c_eff = self._c_eff.index_select(0, self.sleep_circuit_indices)
            self._sleep_inv_c_dt = self.dt_ms / self._sleep_c_eff
            self._sleep_c_over_dt = self._sleep_c_eff / self.dt_ms
        else:
            self._sleep_g_sandman_max = torch.zeros(0, dtype=torch.float32, device=dev)
            self._sleep_i_pacemaker = torch.zeros(0, dtype=torch.float32, device=dev)
            self._sleep_c_eff = torch.zeros(0, dtype=torch.float32, device=dev)
            self._sleep_inv_c_dt = torch.zeros(0, dtype=torch.float32, device=dev)
            self._sleep_c_over_dt = torch.zeros(0, dtype=torch.float32, device=dev)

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

        # 4. Pre-allocated mutable dynamic state tensors (all on `self.device`)
        self.k_ext_mM = torch.empty(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.delta_ek_mV = torch.empty(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.g_lactate = torch.empty(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self.astro_ca = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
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
        self._last_sleep_stage: int = 0
        self._last_delta_power: float = 0.0
        self._last_bbb_perm: float = 0.5
        self._sim_time_ms: float = 0.0

        # Scratch buffers (strictly overwritten each step; not part of persistent state)
        self._reg_act_buf = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._reg_syn_buf = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._reg_shuttle_buf = torch.zeros(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._i_total_pA = torch.zeros(n, dtype=torch.float32, device=dev)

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
        f_eq = self._compute_sandman_target_tensor(arousal_shock=0.0)
        self._sandman_surf.copy_(f_eq)
        if val >= float(self.params["auto_sleep_enter_sp"]):
            self._auto_sleep_flag.fill_(1.0)
        elif val <= float(self.params["auto_sleep_exit_sp"]):
            self._auto_sleep_flag.zero_()
        if self.sleep_circuit_indices.numel() > 0:
            self.g_sandman_nS.copy_(self._sleep_g_sandman_max * self._sandman_surf)

    @property
    def autonomous_sleeping(self) -> bool:
        """Whether the fly has autonomously entered homeostatic `R5/dFB` sleep."""
        return bool(float(self._auto_sleep_flag.item()) > 0.5)

    @property
    def sleep_stage(self) -> int:
        """Active biological sleep stage (`0=AWAKE, 1=LIGHT_SW, 2=DEEP_PES, 3=ACTIVE_REPLAY`)."""
        return int(self._last_sleep_stage)

    @property
    def delta_wave_power(self) -> float:
        """Instantaneous `~1 Hz` `ER5` slow-wave delta oscillation power in `[0, 1]` driving `SHY`."""
        return float(self._last_delta_power)

    @property
    def bbb_permeability(self) -> float:
        """`PG/SPG` Blood-Brain Barrier circadian + metabolic `Mdr65/Tret1-1` permeability in `[0, 1]`."""
        return float(self._last_bbb_perm)

    @property
    def in_thermal_coma(self) -> bool:
        """True during `>38.8 C` CTmax or `<8.5 C` chill-coma `[K+]_o > 26 mM` spreading depolarization."""
        return self.max_k_ext_mM > 26.0

    @property
    def replay_ripple_wave(self) -> float:
        """Stage-3 `8 Hz` active-sleep ripple wave in `[0, 1]` driving waking-tagged `KC+DPM` ensemble reactivation."""
        if self._last_sleep_stage != 3:
            return 0.0
        return float(0.5 * (1.0 + math.sin(2.0 * math.pi * 8.0 * (self._sim_time_ms * 1e-3))))

    @property
    def sensory_sleep_gate(self) -> float:
        """Sensory arousal-threshold attenuation factor (`1.0` awake, `0.55` light SW, `0.32` deep PES)."""
        if self._last_sleep_stage == 2:
            return 0.32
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
        """Reset all glial, metabolic, BBB, and sleep-homeostat states to physiological rest."""
        p = self.params
        self.k_ext_mM.fill_(float(p["k_ext_rest_mM"]))
        self.delta_ek_mV.zero_()
        self.g_lactate.fill_(float(p["lactate_rest"]))
        self.astro_ca.zero_()
        self.atp.fill_(float(p["atp_rest"]))
        self.g_katp_nS.zero_()
        self._ros_load.zero_()
        self._glia_lipid_ros.zero_()
        self.spatzle_cytokine.zero_()
        self._sleep_pressure.zero_()
        self._auto_sleep_flag.zero_()
        self._sleep_bout_ms.zero_()
        self._dfb_rate_hz.zero_()
        self._sandman_surf.copy_(self._compute_sandman_target_tensor(arousal_shock=0.0))
        if self.sleep_circuit_indices.numel() > 0:
            self.g_sandman_nS.copy_(self._sleep_g_sandman_max * self._sandman_surf)
        self._last_sleep_stage = 0
        self._last_delta_power = 0.0
        self._last_bbb_perm = 0.5
        self._sim_time_ms = 0.0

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
        vnc_muscle_power_uW: Sequence[float] | None = None,
        return_metrics: bool = True,
    ) -> dict[str, float]:
        """Advance glial `[K+]_o`, astrocyte `Spätzle/GLaz/BBB`, ATP shuttle & 3-stage sleep by 1 ms."""
        eng = self._engine if engine is None else engine
        p = self.params
        dt_ms = self.dt_ms
        dt_s = self.dt_s

        # Autonomous hysteretic wake <-> sleep state machine + instant sensory arousal wake-up!
        sp_cur = float(self._sleep_pressure.item())
        auto_now = float(self._auto_sleep_flag.item()) > 0.5
        if arousal_shock >= 0.35:
            auto_now = False
        elif (not auto_now) and sp_cur >= float(p["auto_sleep_enter_sp"]) and arousal_shock < 0.15:
            auto_now = True
        elif auto_now and sp_cur <= float(p["auto_sleep_exit_sp"]):
            auto_now = False
        self._auto_sleep_flag.fill_(1.0 if auto_now else 0.0)
        eff_sleeping = bool(is_sleeping or auto_now)

        if eff_sleeping:
            bout_ms = float(self._sleep_bout_ms.item()) + dt_ms
            self._sleep_bout_ms.fill_(bout_ms)
            # 3-Stage Drosophila sleep architecture (Tainton-Heap Curr. Biol. 2021; van Alphen Sci. Adv. 2021):
            #   - Normal sleep bouts (sp_cur <= 0.75) initiate in Stage 3 (ACTIVE_REPLAY, <550 ms) with 8 Hz KC+DPM replay,
            #     then cycle ultradianly through Stage 1 (LIGHT_SW), Stage 2 (DEEP_PES 0.5 Hz clearance), and Stage 3!
            #   - High sleep-pressure rebound (sp_cur > 0.75) enters Stage 2 (DEEP_PES) first, alternating into Stage 3 replay!
            if sp_cur <= 0.75:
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
            self._sleep_bout_ms.zero_()
            stage = 0
        self._last_sleep_stage = stage

        sp = eng.last_spikes                          # (N,) 0.0 or 1.0
        graded = eng.graded_release                   # (N,) >= 0.0
        # Include GABA_A + GluCla chloride pump/cotransporter load in total synaptic ATP consumption!
        g_syn_1d = eng.g_ach.squeeze(1) + 0.75 * eng.g_gaba.squeeze(1) + 0.85 * eng.g_glucl.squeeze(1)
        v_s = eng.v_soma_mV                           # (N,) mV
        v_d = eng.v_dend_mV                           # (N,) mV
        v_act = torch.where(self._is_graded, v_d, v_s)

        # -------------------------------------------------------------------
        # 1. 16-Region Glial Syncytium, Astrocyte [Ca2+] & CTmax/CTmin [K+]_o Coma
        # -------------------------------------------------------------------
        k_rest = float(p["k_ext_rest_mM"])
        act_i = sp + float(p["k_graded_weight"]) * graded
        syn_norm_i = (g_syn_1d * self._inv_g_ld_norm).clamp(max=14.0)

        self._reg_act_buf.zero_()
        self._reg_act_buf.scatter_add_(0, self._neuron_region_id, act_i)
        r_reg = self._reg_act_buf * self._inv_region_count

        self._reg_syn_buf.zero_()
        self._reg_syn_buf.scatter_add_(0, self._neuron_region_id, syn_norm_i)
        syn_reg = self._reg_syn_buf * self._inv_region_count

        # Astrocytic [Ca2+] (Ma et al. Nature 2016: OA/Tyr + Eaat1/Gat uptake) -> Spätzle -> ER5 Toll (Blum 2021)
        mono_astro = float(eng.c_oa_vuma1.item()) + float(eng.c_tyr.item()) if hasattr(eng, "c_tyr") else 0.0
        astro_in = (0.35 * syn_reg + 1.8 * r_reg + 0.40 * mono_astro).clamp(0.0, 4.0)
        self.astro_ca.mul_(self._q_astro_ca).add_(astro_in, alpha=1.0 - self._q_astro_ca)
        spz_tgt = (self.astro_ca.mean() - 0.12).clamp_min(0.0) * 1.4
        self.spatzle_cytokine.mul_(self._q_spatzle).add_(
            spz_tgt * (0.3 if eff_sleeping else 1.0), alpha=1.0 - self._q_spatzle
        ).clamp_(0.0, 1.5)

        # Ectotherm temperature & CTmax (>38.8 C) / CTmin (<8.5 C) glial Na+/K+-ATPase pump failure (Armstrong 2011)
        t_body = float(getattr(eng, "body_temp_c", 23.0))
        q10_glia = 2.15 ** ((t_body - 23.0) / 10.0)
        ct_max = float(p["ct_max_c"])
        ct_min = float(p["ct_min_c"])
        pump_fail = 1.0 / (1.0 + math.exp(-(t_body - (ct_max + 0.3)) / 0.35)) + 1.0 / (
            1.0 + math.exp(-((ct_min - 0.3) - t_body) / 0.35)
        )
        pump_intact = max(0.02, 1.0 - min(0.98, pump_fail))

        pes_convective_mult = 1.8 if stage == 2 else 1.0
        sleep_mult = float(p["sleep_clearance_mult"]) * pes_convective_mult if eff_sleeping else 1.0
        tau_clear_reg = float(p["tau_k_clear_ms"]) / (self._region_glia_factor * sleep_mult * pump_intact * min(2.2, q10_glia))

        # Thermal/anoxic pump collapse leaks intracellular K+ into cleft -> [K+]_o surges > 32 mM (spreading depolarization!)
        k_coma_leak = (0.28 * min(1.0, pump_fail)) * dt_ms if pump_fail > 0.08 else 0.0
        k_efflux = float(p["gamma_k_efflux_mM"]) * r_reg * dt_ms + k_coma_leak
        k_clear = ((self.k_ext_mM - k_rest) / tau_clear_reg) * dt_ms
        k_diff = (float(p["k_sync_diff_rate_ms"]) * dt_ms) * torch.mv(self._syncytium_lap, self.k_ext_mM)
        self.k_ext_mM.add_(k_efflux - k_clear + k_diff).clamp_(
            float(p["k_ext_min_mM"]), float(p["k_ext_max_mM"])
        )

        # Couple regional [K+]_o live to per-neuron `k_ext_neuron_mM` (drives dynamic kazachoc KCC E_Cl!)
        if hasattr(eng, "k_ext_neuron_mM"):
            eng.k_ext_neuron_mM.squeeze(1).copy_(self.k_ext_mM.index_select(0, self._neuron_region_id))

        # Thermodynamic Nernst K+ reversal shift: dE_K = (RT/F) * ln([K+]_o / 4.5)
        rt_f_now = float(p["nernst_rt_f_mV"]) * ((t_body + 273.15) / 296.15)
        self.delta_ek_mV.copy_(rt_f_now * torch.log(self.k_ext_mM / k_rest))
        k_thresh = float(p["k_ext_thresh_mM"])
        delta_ek_active = torch.where(
            self.k_ext_mM > k_thresh,
            self.delta_ek_mV.clamp_min(0.0),
            torch.zeros_like(self.delta_ek_mV),
        )

        if self.dpm_indices.numel() > 0:
            dpm_act = graded.index_select(0, self.dpm_indices).mean()
        else:
            dpm_act = self._ros_load.new_zeros(())
        dpm_boost_reg = self._mb_reg_mask * (float(p["shuttle_dpm_gain"]) * dpm_act)

        k_excess = (self.k_ext_mM - k_rest).clamp_min(0.0)
        shuttle_reg = self.g_lactate * self._region_glia_factor * (
            1.0
            + float(p["shuttle_k_gain"]) * k_excess
            + float(p["shuttle_syn_gain"]) * syn_reg
            + 0.30 * self.astro_ca
            + dpm_boost_reg
        )
        self._reg_shuttle_buf.copy_(shuttle_reg)

        po2 = max(0.0, float(tracheal_po2_kPa))
        o2_gate = (po2 * po2) / (po2 * po2 + 2.4 * 2.4)
        rec_mult = (float(p["atp_sleep_recovery_mult"]) if eff_sleeping else 1.0) * pump_intact * o2_gate
        v_act, mean_atp_spend, mean_atp_def = _fused_glia_neuron_step(
            sp,
            graded,
            g_syn_1d,
            v_s,
            v_d,
            self._is_graded,
            self._inv_g_ld_norm,
            self._neuron_region_id,
            delta_ek_active,
            self._g_k_leak,
            shuttle_reg,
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
            float(p["atp_recovery_rate_ms"]) * rec_mult * dt_ms,
            float(p["atp_rest"]),
            float(p["atp_floor"]),
            float(p["katp_atp_thresh"]),
            self._e_k,
        )

        # PG/SPG Blood-Brain Barrier: starvation Tret1-1 upregulation (Volkenhoff 2015) + circadian night Inx1/2->Mg2+->Mdr65 (Zhang 2018)
        night_phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * ((circadian_hour - 6.0) % 24.0) / 24.0))
        self._last_bbb_perm = float(0.35 + 0.50 * night_phase + 0.15 * (1.0 if eff_sleeping else 0.0))
        tret1_upreg = 1.0 + 0.65 * max(0.0, 0.50 - float(energy_reserve))  # Tret1-1 spares brain during starvation!
        bbb_supply = max(0.30, min(1.6, (0.45 + 0.85 * float(energy_reserve)) * tret1_upreg))

        lac_refill_mult = (float(p["lactate_sleep_refill_mult"]) if eff_sleeping else 1.0) * bbb_supply
        lac_deplete = (
            float(p["lactate_deplete_rate_ms"]) * dt_ms * shuttle_reg * (r_reg + 0.05 * syn_reg)
        )
        if vnc_muscle_power_uW is not None:
            for reg_nm, p_uw in zip(("VNC_T1", "VNC_T2", "VNC_T3"), vnc_muscle_power_uW):
                if float(p_uw) > 0.0:
                    lac_deplete[REGION_NAME_TO_ID[reg_nm]] += 0.0028 * float(p_uw) * dt_s
        lac_refill = (
            float(p["lactate_refill_rate_ms"])
            * lac_refill_mult
            * dt_ms
            * (float(p["lactate_rest"]) - self.g_lactate).clamp_min(0.0)
        )
        self.g_lactate.add_(lac_refill - lac_deplete).clamp_(
            float(p["lactate_floor"]), float(p["lactate_rest"])
        )

        # -------------------------------------------------------------------
        # 3. NLaz/GLaz Lipid-ROS Shuttle, ExR2->Sandman ODE, ~1 Hz ER5 & 0.5 Hz PES Sleep
        # -------------------------------------------------------------------
        if self.sleep_circuit_indices.numel() > 0:
            inst_dfb_hz = sp.index_select(0, self.sleep_circuit_indices).mean() * (1000.0 / dt_ms)
            self._dfb_rate_hz.mul_(self._q_dfb_rate).add_(inst_dfb_hz, alpha=1.0 - self._q_dfb_rate)

        mean_act = act_i.mean()
        max_reg_act = r_reg.max()

        # Haynes et al. (Nat. Neurosci. 2024): 2-stage neuronal ROS -> NLaz/GLaz apolipoprotein shuttle -> glial lipid beta-oxidation
        nlaz_glaz_transfer = 0.12 * self._ros_load * dt_s
        if eff_sleeping:
            self._ros_load.mul_(self._q_ros_sleep).sub_(nlaz_glaz_transfer).clamp_min_(0.0)
            beta_ox_mult = 2.4 if stage == 2 else 1.4
            self._glia_lipid_ros.add_(nlaz_glaz_transfer).mul_(math.exp(-dt_s * beta_ox_mult / 2.5))
            clear_q = math.exp(-dt_s * (1.45 if stage == 2 else 1.0) / float(p["tau_sleep_clear_s"]))
            self._sleep_pressure.mul_(clear_q)
        else:
            ros_in = (
                float(p["k_ros_act"]) * mean_act
                + float(p["k_ros_reg_peak"]) * max_reg_act
                + float(p["k_ros_atp"]) * mean_atp_spend
            ) * dt_s
            self._ros_load.mul_(self._q_ros_wake).add_(ros_in - nlaz_glaz_transfer).clamp_(0.0, 10.0)
            self._glia_lipid_ros.add_(nlaz_glaz_transfer).mul_(math.exp(-dt_s / 45.0)).clamp_(0.0, 10.0)

            d_sp = (
                float(p["k_sp_base_s"])
                + float(p["k_sp_ros_s"]) * (self._ros_load + 0.5 * self._glia_lipid_ros)
                + float(p["k_sp_act_s"]) * mean_act
                + float(p["k_sp_reg_peak_s"]) * max_reg_act
                + float(p["k_sp_atp_s"]) * mean_atp_def
                + 0.04 * self.spatzle_cytokine
            ) * (1.0 - self._sleep_pressure).clamp_min(0.0) * dt_s
            self._sleep_pressure.add_(d_sp).clamp_(0.0, 1.0)

        # Dynamic Sandman K2P trafficking + ~1 Hz ER5 slow-wave delta oscillator (Pimentel 2016; Raccuglia 2019)
        f_sand_tgt = self._compute_sandman_target_tensor(arousal_shock=arousal_shock)
        if eff_sleeping:
            f_sand_tgt = torch.minimum(f_sand_tgt, torch.tensor([0.12], device=self.device))
        self._sandman_surf.mul_(self._q_sandman).add_(f_sand_tgt, alpha=1.0 - self._q_sandman)

        t_s_now = self._sim_time_ms * 1e-3
        if eff_sleeping and stage in (1, 2):
            delta_osc = 0.5 * (1.0 + math.sin(2.0 * math.pi * float(p["er5_delta_freq_hz"]) * t_s_now))
            self._last_delta_power = float(delta_osc * (1.0 if stage == 2 else 0.7))
            pace_wave = 0.55 + 0.75 * delta_osc
        else:
            self._last_delta_power = 0.0
            pace_wave = 1.0

        if self.sleep_circuit_indices.numel() > 0:
            self.g_sandman_nS.copy_(self._sleep_g_sandman_max * self._sandman_surf)
            v_slp = v_act.index_select(0, self.sleep_circuit_indices)
            g_sand_eff = self._sleep_c_over_dt * (
                1.0 - torch.exp(-(self.g_sandman_nS * self._sleep_inv_c_dt))
            )
            i_sandman_pA = g_sand_eff * (self._e_k - v_slp)
            i_pace_pA = self._sleep_i_pacemaker * pace_wave * (
                1.0 + float(p["dfb_ros_boost"]) * (self._sleep_pressure + 0.35 * self.spatzle_cytokine)
            )
            self._i_total_pA.index_add_(0, self.sleep_circuit_indices, i_sandman_pA + i_pace_pA)

        # Deep-Sleep Stage 2 (~0.5 Hz) Proboscis-Extension Sleep (PES) convective pumping (van Alphen Sci. Adv. 2021)
        if stage == 2 and self.mn9_pes_indices.numel() > 0:
            pes_phase = (t_s_now * float(p["pes_freq_hz"])) % 1.0
            if pes_phase < 0.22:
                eng.add_external_conductance(self.mn9_pes_indices, g_exc_nS=1.65)

        # Waking-arousal DN damping when dFB is firing in UP state or during sleep
        if self.arousal_dn_indices.numel() > 0:
            dfb_drive = (self._dfb_rate_hz / 25.0).clamp(0.0, 1.0)
            damp_frac = torch.clamp(dfb_drive + (0.65 if eff_sleeping else 0.0), 0.0, 1.0)
            g_damp = self._dn_g_damp_max * damp_frac
            v_dn = v_act.index_select(0, self.arousal_dn_indices)
            g_damp_eff = self._dn_c_over_dt * (1.0 - torch.exp(-(g_damp * self._dn_inv_c_dt)))
            i_damp_pA = g_damp_eff * (self._e_k - v_dn)
            self._i_total_pA.index_add_(0, self.arousal_dn_indices, i_damp_pA)

        # Inject vectorized glial + metabolic + sleep currents into `MaleCNSEngine` (to active compartment!)
        eng.add_external_current_pA(self._all_idx, self._i_total_pA)
        self._sim_time_ms += dt_ms

        return self.summary_metrics() if return_metrics else {}

    # -----------------------------------------------------------------------
    # Zero-Drift Pickle-Free Tensor Serialization
    # -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Serialize complete glial, metabolic, and sleep state as a pickle-free tensor dict."""
        return {
            "num_neurons": int(self.num_neurons),
            "sim_time_ms": float(self._sim_time_ms),
            "k_ext_mM": self.k_ext_mM.detach().cpu().clone(),
            "delta_ek_mV": self.delta_ek_mV.detach().cpu().clone(),
            "g_lactate": self.g_lactate.detach().cpu().clone(),
            "astro_ca": self.astro_ca.detach().cpu().clone(),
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
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete glial, metabolic, and sleep state with exact `0.0` reload drift."""
        if int(state["num_neurons"]) != self.num_neurons:
            raise ValueError(
                f"GliaMetabolismSleepEngine neuron count mismatch: "
                f"state has {state['num_neurons']}, engine has {self.num_neurons}"
            )
        dev = self.device
        self.k_ext_mM.copy_(state["k_ext_mM"].to(device=dev, dtype=torch.float32))
        self.delta_ek_mV.copy_(state["delta_ek_mV"].to(device=dev, dtype=torch.float32))
        self.g_lactate.copy_(state["g_lactate"].to(device=dev, dtype=torch.float32))
        if "astro_ca" in state:
            self.astro_ca.copy_(state["astro_ca"].to(device=dev, dtype=torch.float32))
        self.atp.copy_(state["atp"].to(device=dev, dtype=torch.float32))
        self.g_katp_nS.copy_(state["g_katp_nS"].to(device=dev, dtype=torch.float32))
        if self.g_sandman_nS.numel() > 0 and "g_sandman_nS" in state:
            self.g_sandman_nS.copy_(state["g_sandman_nS"].to(device=dev, dtype=torch.float32))
        self._ros_load.copy_(state["ros_load"].to(device=dev, dtype=torch.float32))
        if "glia_lipid_ros" in state:
            self._glia_lipid_ros.copy_(state["glia_lipid_ros"].to(device=dev, dtype=torch.float32))
        if "spatzle_cytokine" in state:
            self.spatzle_cytokine.copy_(state["spatzle_cytokine"].to(device=dev, dtype=torch.float32))
        self._sleep_pressure.copy_(state["sleep_pressure"].to(device=dev, dtype=torch.float32))
        if "sandman_surf" in state:
            self._sandman_surf.copy_(state["sandman_surf"].to(device=dev, dtype=torch.float32))
        if "auto_sleep_flag" in state:
            self._auto_sleep_flag.copy_(state["auto_sleep_flag"].to(device=dev, dtype=torch.float32))
        if "sleep_bout_ms" in state:
            self._sleep_bout_ms.copy_(state["sleep_bout_ms"].to(device=dev, dtype=torch.float32))
        self._dfb_rate_hz.copy_(state["dfb_rate_hz"].to(device=dev, dtype=torch.float32))
        self._sim_time_ms = float(state["sim_time_ms"])
