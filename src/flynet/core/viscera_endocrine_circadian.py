"""Visceral Organs, Endocrine Motivation Gating, Cardiac Pacemaker & 24h Circadian Clock.

Implements `VisceraEndocrineCircadianEngine` across all three FlyNet presets
(`"lite_6k"`, `"fast_75k"`, `"full_malecns"`), giving the simulated adult
*Drosophila melanogaster* authentic internal visceral homeostasis, neuroendocrine
motivation gating, dorsal-vessel hemolymph pulsatility, and a light-entrained
24-hour molecular + neural circadian clock:

  1. **Physical Crop & Midgut Visceral Tank + `Piezo` `ENS` Stretch Mechanoreceptors**
     (Pool et al., *Neuron* 2014; Wang et al., *Nature* 2020):
       - Tracks physical crop volume `crop_volume_nL` (`0..1000 nL`, resting partially
         fed `~300 nL`), crop sugar/nutrient volume `crop_sugar_nL`, hemolymph
         trehalose/glucose `energy_reserve` in `[0, 1]`, and hemolymph osmolality
         `osmolality_mOsm` (`310 mOsm` isotonic; rises with evaporation/activity ->
         `thirst_drive` in `[0, 1]`; drops on water ingestion).
       - Active feeding (`sugar_input > 0` or `water_input > 0`), amplified by live
         `MN9` (`MN_PER`) cibarial/proboscis pumping, fills `crop_volume_nL`; gut
         peristalsis absorbs crop sugar into `energy_reserve`, while neuronal and
         muscular metabolic burn depletes `energy_reserve` ->
         `hunger_drive = clip(1.0 - energy_reserve, 0.0, 1.0)`.
       - Crop distension (`crop_volume_nL > 450 nL`) activates `Piezo` stretch
         receptors on real MaleCNS `"ENS"` enteric afferents and downstream `ENS -> SEZ`
         satiety relays, suppressing further `MN9` (`MN_PER`) feeding!

  2. **Endocrine Motivation Gating (`IPC` `dILP2/3/5` vs. `AKH` + `dNPF / sNPF`)**
     (Krashes et al., *Cell* 2009; Root et al., *Cell* 2011; Perisse et al., *Neuron* 2016):
       - Tracks circulating `insulin_dilp` (Pars Intercerebralis `IPC` / `cb_endocrine`),
         `akh_hormone` (Corpora Cardiaca starvation hormone), `dnpf_level`, and `snpf_level`.
       - Hungry state: `sNPF` presynaptically sensitizes appetitive `ORNs` (`DM1`, `DM2`,
         `DM4`, `VM2`); `dNPF` inhibits the tonic `MP1` (`PPL101` / `PPL1-γ1pedc`)
         motivational brake on Mushroom Body approach `MBONs`; exposes
         `reward_motivation_gain` (`0.35` stuffed -> `1.65` hungry) and
         `water_motivation_gain` (`0.35` -> `1.65` thirsty).
       - Satiated state: high `insulin_dilp` and crop stretch inhibit `MN9` (`MN_PER`)
         and restore the tonic `MP1` (`PPL101`) brake.

  3. **24-Hour Molecular (`PER/TIM`) & Neural (`s-LNv / l-LNv / LNd / DN1p` + `PDF`) Clock**
     (Nitabach & Taghert, *Curr Biol* 2008; Liang et al., *Science* 2016):
       - Discovers real MaleCNS v1.0 circadian clock neurons (`s-LNv`, `l-LNv`, `LNd`,
         `LPN`, `DN1a`, `DN1p`, `DN2`, `DN3`, `HBeyelet`) with graceful fallback on `lite_6k`.
       - Advances continuous float64 `circadian_hour` in `[0.0, 24.0)` (configurable
         `circadian_speedup` plus `set_circadian_hour(zt_h)`), coupled to a Goodwin-style
         `PER/TIM` molecular oscillator entrained by ambient light via a *Drosophila*
         `Cryptochrome` (`CRY`) + `HBeyelet` Phase Response Curve (PRC).
       - Drives dawn `s-LNv / l-LNv` `PDF` release (`ZT 0-3`), bimodal crepuscular
         morning (`ZT 0`) & evening (`ZT 12`) locomotor arousal, and nighttime
         `DN1p -> ER5/ExR1/dFB` sleep promotion (`ZT 14-22`, Process C).

  4. **Dorsal Vessel Cardiac Pacemaker & Hemolymph Hydraulic Pressure**
     (Dulcis & Levine, *J Neurosci* 2005):
       - Integrates dorsal-vessel heartbeat phase (`heart_rate_hz` from `~2.2-2.5 Hz` at
         rest/sleep up to `~4.5-4.9 Hz` under `Octopamine` / `Corazonin` arousal and
         locomotion) and pulsatile `hemolymph_pressure_kPa` (`0.4..1.1 kPa`), supporting
         metabolic delivery and leg hydraulic extension tone.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

if TYPE_CHECKING:
    from flynet.core.malecns_engine import MaleCNSEngine

# ---------------------------------------------------------------------------
# Constants & Biophysical Parameter Defaults
# ---------------------------------------------------------------------------
APPETITIVE_ORN_GLOMERULI: Final[tuple[str, ...]] = ("DM1", "DM2", "DM4", "VM2")
_DESCENDING_SUPERCLASSES: Final[frozenset[str]] = frozenset({
    "descending_neuron",
    "sensory_descending",
    "efferent_descending",
})

VISCERA_ENDOCRINE_CIRCADIAN_DEFAULTS: Final[dict[str, float]] = {
    "dt_ms": 1.0,
    # 1. Crop & midgut visceral tank + Piezo ENS stretch (Pool 2014; Wang 2020)
    "crop_capacity_nL": 1000.0,
    "crop_rest_nL": 300.0,
    "crop_stretch_thresh_nL": 450.0,
    "crop_stretch_span_nL": 400.0,
    "ingest_base_nL_per_s": 180.0,      # Baseline contact ingestion rate (nL/s)
    "mn9_pump_max_boost": 2.5,          # Cibarial/PER MN9 pumping amplification
    "mn9_pump_rate_ref_hz": 35.0,
    "peristalsis_rest_rate_s": 0.020,   # Resting crop emptying rate (s^-1)
    "peristalsis_full_rate_s": 0.140,   # Active post-prandial peristalsis rate (s^-1)
    "sugar_fast_energy_per_nL": 0.0016, # Fast midgut/pharyngeal glucose-to-energy transfer
    "sugar_gut_energy_per_nL": 0.0022,  # Peristaltic crop-sugar absorption to energy_reserve
    "energy_basal_burn_s": 0.0014,      # Resting metabolic energy burn (s^-1)
    "energy_neural_burn_gain": 0.040,   # Whole-CNS spiking metabolic cost scaling
    "energy_motor_burn_gain": 0.060,    # Locomotor DN/MN muscular burn scaling
    "sleep_metabolic_factor": 0.45,     # Metabolic rate reduction during sleep
    # Hemolymph osmolality & thirst homeostasis
    "osmolality_isotonic_mOsm": 310.0,
    "osmolality_min_mOsm": 290.0,
    "osmolality_max_mOsm": 420.0,
    "osmolality_thirst_span_mOsm": 80.0,
    "osm_evap_base_mOsm_s": 0.05,
    "osm_activity_gain_mOsm_s": 1.20,
    "water_osm_drop_per_nL": 0.18,
    # Piezo ENS stretch & satiety synaptic coupling (nS per 1 ms step; ~3x steady-state for ACh, ~8x for GABA)
    "ens_stretch_g_exc_nS": 0.42,
    "sez_satiety_g_exc_nS": 0.18,
    "mn9_satiety_g_inh_nS": 0.85,
    # 2. Endocrine motivation gating (IPC dILP2/3/5 vs AKH + dNPF / sNPF)
    "tau_dilp_s": 0.35,
    "tau_akh_s": 0.35,
    "tau_dnpf_s": 0.30,
    "tau_snpf_s": 0.30,
    "ipc_glucose_g_exc_nS": 0.34,
    "snpf_orn_g_exc_nS": 0.24,          # Root et al. 2011 presynaptic ORN sensitization
    "snpf_orn_thresh": 0.18,
    "dnpf_mp1_g_inh_nS": 0.70,          # Krashes et al. 2009 dNPF inhibition of PPL101 (MP1)
    "satiety_mp1_g_exc_nS": 0.58,       # Satiated tonic MP1 brake restoration (Krashes 2009)
    "motivation_gain_min": 0.35,
    "motivation_gain_max": 1.65,
    # 3. 24-hour Goodwin PER/TIM molecular + neural circadian clock
    "circadian_period_h": 24.0,
    "circadian_speedup": 1.0,
    "cry_prc_gain_rad_per_h": 0.22,     # Cryptochrome / HBeyelet light phase-response amplitude
    "cry_tim_deg_gain": 0.35,           # Light-induced TIM degradation factor
    "goodwin_relax_rate_h": 1.6,        # Molecular oscillator relaxation rate (h^-1)
    "tau_pdf_s": 0.40,                  # Fast local neuropeptide readout filtering (s)
    "clock_slnv_g_exc_nS": 0.42,
    "clock_llnv_g_exc_nS": 0.36,
    "clock_lnd_g_exc_nS": 0.38,
    "clock_lpn_g_exc_nS": 0.28,
    "clock_dn1a_g_exc_nS": 0.30,
    "clock_dn1p_g_exc_nS": 0.44,
    "clock_sleep_target_g_exc_nS": 0.32,  # DN1p -> ER5/ExR1/dFB nighttime sleep drive
    "clock_arousal_dn_g_exc_nS": 0.05,    # Mild crepuscular morning/evening DN arousal bias
    # 4. Dorsal vessel cardiac pacemaker & hemolymph hydraulic pressure (Dulcis & Levine 2005)
    "hr_rest_hz": 2.40,
    "hr_sleep_drop_hz": 0.25,
    "hr_min_hz": 2.00,
    "hr_max_hz": 5.20,
    "hr_oa_gain_hz": 1.90,              # Octopamine cardioacceleration
    "hr_crz_gain_hz": 0.45,             # Corazonin cardioacceleration
    "hr_loco_gain_hz": 0.65,            # Locomotor metabolic demand acceleration
    "hr_circadian_gain_hz": 0.20,
    "oa_k_half": 0.25,
    "tau_hr_s": 0.25,
    "pressure_min_kPa": 0.40,
    "pressure_max_kPa": 1.10,
    # Population firing-rate EMA time constant (ms)
    "tau_rate_ema_ms": 60.0,
}

# ---------------------------------------------------------------------------
# 3-Compartment (Head / Thorax / Abdomen) Physical Geometry (`0.8200 mg` Fly)
# ---------------------------------------------------------------------------
TAGMA_NAMES: Final[tuple[str, str, str]] = ("head", "thorax", "abdomen")
TAGMA_CORE_MASS_MG: Final[tuple[float, float, float]] = (0.0962, 0.3400, 0.2850)
TAGMA_APPENDAGE_MASS_MG: Final[float] = 0.0988
TOTAL_FLY_MASS_MG: Final[float] = 0.8200
TAGMA_THERMAL_CAP_UJ_K: Final[tuple[float, float, float]] = (341.5, 1207.0, 1011.8)
TAGMA_HEMO_VOL_NL: Final[tuple[float, float, float]] = (10.0, 28.0, 42.0)
TOTAL_HEMO_VOL_NL: Final[float] = 80.0
TAGMA_TRACHEAL_VOL_NL: Final[tuple[float, float, float]] = (8.0, 30.0, 22.0)
TOTAL_TRACHEAL_VOL_NL: Final[float] = 60.0
TAGMA_G_AIR0_UW_K: Final[tuple[float, float, float]] = (81.0, 174.0, 209.0)
TAGMA_CONV_COEFF: Final[tuple[float, float, float]] = (1.0, 0.9, 0.8)
_HEMO_RHO_CP_UJ_NL_K: Final[float] = 4.13
_G_CUTICLE_HT_UW_K: Final[float] = 18.0
_G_CUTICLE_TA_UW_K: Final[float] = 26.0
_ETA_AORTA_HX: Final[float] = 0.80
_ALPHA_AORTA: Final[float] = 0.65
_BETA_OST: Final[float] = 0.85
_GAMMA_OST: Final[float] = 1.35
_V_STROKE_ANTERO_NL: Final[float] = 2.4
_V_STROKE_RETRO_NL: Final[float] = 2.2
_ENERGY_NORM_MM_NL: Final[float] = 80.0 * 66.0  # 5280.0 mM*nL trehalose-equiv at reserve=1.0

_PHOTOPERIOD_MODES: Final[tuple[str, ...]] = ("manual", "LD", "DD", "LL")
_PHOTOPERIOD_MODE_TO_ID: Final[dict[str, int]] = {m: i for i, m in enumerate(_PHOTOPERIOD_MODES)}
_V12_STATE_SCALAR_COUNT: Final[int] = 55
_V14_BRIDGE_MAGIC: Final[float] = -9.87654321e12

_SEZ_CPG_KEYS: Final[tuple[str, ...]] = (
    "_cib_vol_nL",
    "_cib_phase_state",
    "_cib_pump_hz",
    "_cib_phase_rad",
    "_mn11_rate_hz",
    "_mn12_rate_hz",
    "_fdg_rate_hz",
    "_in1_rate_hz",
    "_in1_persist_drive",
    "_hugin_rate_hz",
    "_satiety_shutoff",
    "_cib_phase_timer_ms",
)

_IMMUNE_EE_JH_KEYS: Final[tuple[str, ...]] = (
    "_crop_protein_nL",
    "_midgut_aa",
    "_ee_dh31",
    "_ee_astc",
    "_ee_tk",
    "_pathogen_gpos",
    "_pathogen_gneg",
    "_toll_dif",
    "_imd_relish",
    "_amp_drosomycin",
    "_amp_diptericin",
    "_nemuri_level",
    "_upd3_cytokine",
    "_adult_age_days",
    "_social_experience",
    "_jh_hormone",
    "_ecdysone_20e",
    "_hemolymph_k_mM",
    "_cold_exposure_s",
    "_chill_coma_state",
    "_hsp70_level",
    "_endocrine_speedup",
)

_FEMALE_REPRO_KEYS: Final[tuple[str, ...]] = (
    "_sex_peptide_level",
    "_egg_load",
    "_eggs_laid",
    "_oviposition_refractory_ms",
    "_spr_sag_silencing",
    "_mating_count",
)

# Ordered float64 scalar state keys for exact 0.0-drift serialization
# Prefix [0..54] is the exact v1.2.0 55-scalar layout; [55..93] are v1.3.0 extensions (+39).
_STATE_SCALAR_KEYS: Final[tuple[str, ...]] = (
    "_crop_volume_nL",
    "_crop_sugar_nL",
    "_energy_reserve",
    "_osmolality_mOsm",
    "_insulin_dilp",
    "_akh_hormone",
    "_dnpf_level",
    "_snpf_level",
    "_circadian_hour",
    "_circadian_speedup",
    "_per_mrna",
    "_per_tim_protein",
    "_per_tim_nuclear",
    "_pdf_level",
    "_s_lnv_drive",
    "_lnd_drive",
    "_dn1p_sleep_drive",
    "_circadian_arousal_drive",
    "_heart_rate_hz",
    "_cardiac_phase_rad",
    "_hemolymph_pressure_kPa",
    "_mn9_rate_hz",
    "_ens_rate_hz",
    "_ipc_rate_hz",
    "_npf_rate_hz",
    "_crz_rate_hz",
    "_oa_rate_hz",
    "_s_lnv_rate_hz",
    "_dn1p_rate_hz",
    "_hbeyelet_rate_hz",
    "_loco_rate_hz",
    "_oa_drive",
    "_sim_time_ms",
    "_cib_rate_hz",
    "_crop_calorie_nL",
    "_midgut_hexose",
    "_dh44_activity",
    "_protein_aa_reserve",
    "_salt_na_reserve",
    "_body_temp_c",
    "_tracheal_po2_kPa",
    "_tracheal_pco2_kPa",
    "_spiracle_open",
    "_dgc_burst_flag",
    "_hindgut_fill",
    "_mating_drive",
    "_swallowing_gate",
    "_mating_refractory",
    "_ccha2_hormone",
    "_asta_gut_hormone",
    "_incretin_npf",
    "_heart_direction",
    "_heart_bout_s",
    "_cephalic_pressure_kPa",
    "_abdominal_pressure_kPa",
    # --- v1.3.0 3-Compartment Hemolymph / Thermal / Tracheal Gas (+27) ---
    "_temp_head_c",
    "_temp_thorax_c",
    "_temp_abdomen_c",
    "_trehalose_head_mM",
    "_trehalose_thorax_mM",
    "_trehalose_abdomen_mM",
    "_glucose_head_mM",
    "_glucose_thorax_mM",
    "_glucose_abdomen_mM",
    "_ilp_head",
    "_ilp_thorax",
    "_ilp_abdomen",
    "_akh_head",
    "_akh_thorax",
    "_akh_abdomen",
    "_crz_head",
    "_crz_thorax",
    "_crz_abdomen",
    "_po2_head_kPa",
    "_po2_thorax_kPa",
    "_po2_abdomen_kPa",
    "_pco2_head_kPa",
    "_pco2_thorax_kPa",
    "_pco2_abdomen_kPa",
    "_spiracle_open_thorax",
    "_spiracle_open_abdomen",
    "_hemolymph_flow_nL_s",
    # --- v1.3.0 Coupled Dual M/E Circadian Oscillators (+12) ---
    "_theta_m_rad",
    "_theta_e_rad",
    "_amp_m",
    "_amp_e",
    "_light_fast_ema",
    "_light_ll_ema",
    "_zt_external_h",
    "_light_on_h",
    "_light_off_h",
    "_photoperiod_mode_id",
    "_siesta_drive",
    "_itp_clock_drive",
)


def _wrap_rad(angle: float) -> float:
    """Wrap angle in radians into `[-pi, +pi)`."""
    return ((angle + math.pi) % (2.0 * math.pi)) - math.pi


def advect_3comp_solute(
    x_h: float,
    x_t: float,
    x_a: float,
    q_nL_s: float,
    q_mix_nL_s: float,
    dt_s: float,
) -> tuple[float, float, float]:
    """Exact mass-conserving (`sum(V_k * dX_k/dt) == 0`) 3-compartment hemolymph advection."""
    v_h, v_t, v_a = TAGMA_HEMO_VOL_NL
    if q_nL_s >= 0.0:
        q_p = q_nL_s
        f_h = q_p * (_ALPHA_AORTA * x_a + (1.0 - _ALPHA_AORTA) * x_t - x_h) + q_mix_nL_s * (x_t - x_h)
        f_t = (
            q_p * (x_h + (1.0 - _ALPHA_AORTA) * x_a - (2.0 - _ALPHA_AORTA) * x_t)
            + q_mix_nL_s * (x_h + x_a - 2.0 * x_t)
        )
        f_a = q_p * (x_t - x_a) + q_mix_nL_s * (x_t - x_a)
    else:
        q_m = -q_nL_s
        g_ht = (1.0 - _BETA_OST) * q_m + q_mix_nL_s
        g_ta = _GAMMA_OST * q_m + q_mix_nL_s
        f_h = g_ht * (x_t - x_h)
        f_t = g_ht * (x_h - x_t) + g_ta * (x_a - x_t)
        f_a = g_ta * (x_t - x_a)
    return (
        x_h + (f_h / v_h) * dt_s,
        x_t + (f_t / v_t) * dt_s,
        x_a + (f_a / v_a) * dt_s,
    )


def advect_3comp_thermal_flux(
    t_h: float,
    t_t: float,
    t_a: float,
    q_nL_s: float,
) -> tuple[float, float, float]:
    """Exact energy-conserving (`q_H + q_T + q_A == 0`) 3-compartment hemolymph heat advection (`uW`)."""
    if q_nL_s >= 0.0:
        rcq = _HEMO_RHO_CP_UJ_NL_K * q_nL_s
        t_aorta = _ETA_AORTA_HX * t_t + (1.0 - _ETA_AORTA_HX) * t_a
        q_h = rcq * (t_aorta - t_h)
        q_t = rcq * (t_h - t_t + _ETA_AORTA_HX * (t_a - t_t))
        q_a = rcq * (t_t - t_a)
    else:
        rcq = _HEMO_RHO_CP_UJ_NL_K * (-q_nL_s)
        one_m_b = 1.0 - _BETA_OST
        q_h = rcq * one_m_b * (t_t - t_h)
        q_t = rcq * (one_m_b * (t_h - t_t) + _GAMMA_OST * (t_a - t_t))
        q_a = rcq * _GAMMA_OST * (t_t - t_a)
    return q_h, q_t, q_a


# ---------------------------------------------------------------------------
# Pure Math Helpers (Float64)
# ---------------------------------------------------------------------------
def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _circ_diff_h(h: float, peak_h: float, period_h: float = 24.0) -> float:
    """Shortest signed circular difference `(h - peak_h)` in `[-period/2, +period/2]`."""
    d = (h - peak_h) % period_h
    if d > 0.5 * period_h:
        d -= period_h
    return d


def _circ_gaussian(h: float, peak_h: float, sigma_h: float, period_h: float = 24.0) -> float:
    """Periodic Gaussian tuning curve in `(0, 1]` peaking at `peak_h`."""
    d = _circ_diff_h(h, peak_h, period_h)
    return math.exp(-0.5 * (d / sigma_h) ** 2)


def _goodwin_equilibrium_at_zt(zt_h: float) -> tuple[float, float, float]:
    """Canonical *Drosophila* `PER/TIM` molecular limit-cycle state `(M, P, N)` at `zt_h`.

      - `M` (`per/tim` mRNA): peaks in early evening (~ZT 14).
      - `P` (cytoplasmic `PER/TIM`): peaks in early-mid night (~ZT 18).
      - `N` (nuclear `PER/TIM` repressor): peaks in late night (~ZT 22), degraded at dawn.
    """
    two_pi_24 = (2.0 * math.pi) / 24.0
    m = 0.5 + 0.45 * math.cos(two_pi_24 * (zt_h - 14.0))
    p = 0.5 + 0.45 * math.cos(two_pi_24 * (zt_h - 18.0))
    n = 0.5 + 0.45 * math.cos(two_pi_24 * (zt_h - 22.0))
    return _clamp(m, 0.02, 1.0), _clamp(p, 0.02, 1.0), _clamp(n, 0.02, 1.0)


# ---------------------------------------------------------------------------
# MaleCNS v1.0 Circuit Discovery Helpers (All 3 Presets)
# ---------------------------------------------------------------------------
def _discover_ens_sez_satiety_relays(
    engine: MaleCNSEngine,
    ens_np: np.ndarray,
) -> np.ndarray:
    """Find `SEZ` neurons postsynaptic to `ENS` afferents plus `Hugin-RG` / `DMS` satiety cells."""
    n = engine.num_neurons
    cts = engine.cell_types
    fws = getattr(engine, "_flywire_types", [""] * n)
    t = engine.tables_np

    relays: list[int] = []
    # Endocrine satiety / crop-motility neurons (`Hugin-RG`, `DMS`)
    for i in range(n):
        ct = cts[i]
        fw = fws[i]
        if ct in ("Hugin-RG", "DMS") or fw in ("Hugin-RG", "DMS"):
            relays.append(i)

    # Direct connectome-traced `ENS -> SEZ` postsynaptic targets
    sez_np = t["idx_SEZ"].astype(np.int64) if "idx_SEZ" in t else np.zeros(0, dtype=np.int64)
    if len(ens_np) > 0 and len(sez_np) > 0 and "w_tri_indptr" in t and "w_tri_indices" in t:
        ens_mask = np.zeros(n, dtype=bool)
        ens_mask[ens_np] = True
        indptr = t["w_tri_indptr"]
        indices = t["w_tri_indices"]
        for s in sez_np:
            si = int(s)
            hit = False
            for row in (si, si + n, si + 2 * n):
                start = int(indptr[row])
                end = int(indptr[row + 1])
                if end > start:
                    pre_ids = indices[start:end] % n
                    if bool(ens_mask[pre_ids].any()):
                        hit = True
                        break
            if hit:
                relays.append(si)

    if not relays and len(sez_np) > 0:
        relays.extend(int(x) for x in sez_np[: min(24, len(sez_np))])

    return np.unique(np.asarray(relays, dtype=np.int64))


def _discover_viscera_endocrine_circadian_circuits(
    engine: MaleCNSEngine,
) -> dict[str, np.ndarray]:
    """Discover real MaleCNS v1.0 visceral, endocrine, reward, clock, sleep, and cardiac circuits."""
    n = engine.num_neurons
    cts = engine.cell_types
    fws = getattr(engine, "_flywire_types", [""] * n)
    scs = engine.superclasses
    t = engine.tables_np

    # 1. Visceral / Feeding: ENS, MN9 (MN_PER), Cibarial Suction (MN11/12), SEZ satiety, ISN, DH44, PAM11, PPM1201, FB4, Spiracles, HGN1
    ens_np = t["idx_ENS"].astype(np.int64) if "idx_ENS" in t else engine.resolve_indices("ENS")
    mn9_np = t["idx_MN_PER"].astype(np.int64) if "idx_MN_PER" in t else engine.resolve_indices("MN9")
    cib_np = (
        t["idx_MN_CIB"].astype(np.int64)
        if "idx_MN_CIB" in t and len(t["idx_MN_CIB"]) > 0
        else engine.resolve_indices(("MN11D", "MN11V", "MN12D", "MN12V"))
    )
    mn11_np = (
        t["idx_MN11"].astype(np.int64)
        if "idx_MN11" in t and len(t["idx_MN11"]) > 0
        else np.array(
            [i for i in range(n) if cts[i].startswith("MN11") or fws[i].startswith("MN11")],
            dtype=np.int64,
        )
    )
    mn12_np = (
        t["idx_MN12"].astype(np.int64)
        if "idx_MN12" in t and len(t["idx_MN12"]) > 0
        else np.array(
            [i for i in range(n) if cts[i].startswith("MN12") or fws[i].startswith("MN12")],
            dtype=np.int64,
        )
    )
    fdg_np = (
        t["idx_Fdg"].astype(np.int64)
        if "idx_Fdg" in t and len(t["idx_Fdg"]) > 0
        else np.array(
            [i for i in range(n) if cts[i] == "GNG588" or fws[i] == "GNG588"],
            dtype=np.int64,
        )
    )
    in1_parts: list[np.ndarray] = []
    if "idx_IN1" in t and len(t["idx_IN1"]) > 0:
        in1_parts.append(t["idx_IN1"].astype(np.int64))
    in1_extra = np.array(
        [
            i
            for i in range(n)
            if cts[i] in ("GNG406", "PRW046", "PRW049", "GNG174")
            or fws[i] in ("CB1659", "CB2071b", "CB2553")
        ],
        dtype=np.int64,
    )
    if len(in1_extra) > 0:
        in1_parts.append(in1_extra)
    in1_np = np.unique(np.concatenate(in1_parts)).astype(np.int64) if in1_parts else np.zeros(0, dtype=np.int64)
    hugin_rg_np = np.array(
        [i for i in range(n) if cts[i] == "Hugin-RG" or fws[i] == "Hugin-RG"],
        dtype=np.int64,
    )
    hugin_all_parts: list[np.ndarray] = []
    if "idx_Hugin_all" in t and len(t["idx_Hugin_all"]) > 0:
        hugin_all_parts.append(t["idx_Hugin_all"].astype(np.int64))
    hugin_extra = np.array(
        [
            i
            for i in range(n)
            if cts[i] in ("Hugin-RG", "SMP741", "DNg26", "GNG656")
            or fws[i] in ("Hugin-RG", "CB0878", "CB2748")
        ],
        dtype=np.int64,
    )
    if len(hugin_extra) > 0:
        hugin_all_parts.append(hugin_extra)
    hugin_all_np = (
        np.unique(np.concatenate(hugin_all_parts)).astype(np.int64)
        if hugin_all_parts
        else hugin_rg_np
    )
    aphm_np = np.array(
        [i for i in range(n) if cts[i].startswith("aPhM") or fws[i].startswith("aPhM")],
        dtype=np.int64,
    )
    gng334_019_np = np.array(
        [i for i in range(n) if cts[i] in ("GNG334", "GNG019")],
        dtype=np.int64,
    )
    gng099_np = np.array([i for i in range(n) if cts[i] == "GNG099"], dtype=np.int64)
    gng001_np = np.array([i for i in range(n) if cts[i] == "GNG001"], dtype=np.int64)
    ca_dh31_np = np.array([i for i in range(n) if cts[i] in ("DNES2", "DNES3")], dtype=np.int64)
    sag_np = np.array([i for i in range(n) if cts[i] == "ANXXX150"], dtype=np.int64)
    dh44_np = (
        t["idx_DH44"].astype(np.int64)
        if "idx_DH44" in t and len(t["idx_DH44"]) > 0
        else engine.resolve_indices("DH44")
    )
    pam11_np = engine.resolve_indices("PAM11")
    isn_np = engine.resolve_indices("ISN")
    ppm1201_np = engine.resolve_indices(("PPM1201", "PPM1202"))
    fb4_np = np.array([i for i, ct in enumerate(cts) if ct.startswith("FB4")], dtype=np.int64)
    spir_np = (
        t["idx_MN_SPIR"].astype(np.int64)
        if "idx_MN_SPIR" in t and len(t["idx_MN_SPIR"]) > 0
        else np.zeros(0, dtype=np.int64)
    )
    hgn1_np = np.array([i for i, ct in enumerate(cts) if "HGN" in ct or ct.startswith("MNad")], dtype=np.int64)
    # Disentangle excitatory pCd mating-drive integrators from inhibitory DSK satiety neurons (Zhang et al. 2016 / Thornquist 2020)!
    pcd_np = np.array([i for i, ct in enumerate(cts) if ct.startswith("pCd")], dtype=np.int64)
    dsk_np = np.array([i for i, ct in enumerate(cts) if ct.startswith("DSK")], dtype=np.int64)
    pc1_np = np.array([i for i, ct in enumerate(cts) if ct.startswith("pC1")], dtype=np.int64)
    smpa_np = engine.resolve_indices(("PAM01", "PAM05", "PAM08"))
    sez_satiety_np = _discover_ens_sez_satiety_relays(engine, ens_np)

    # 2. Appetitive ORNs (DM1, DM2, DM4, VM2) sensitized by sNPF (Root et al. 2011)
    orn_map = engine.get_orn_glomerulus_map()
    app_orn_parts = [
        orn_map[g] for g in APPETITIVE_ORN_GLOMERULI if g in orn_map and len(orn_map[g]) > 0
    ]
    app_orn_np = (
        np.unique(np.concatenate(app_orn_parts)).astype(np.int64)
        if app_orn_parts
        else (t["idx_ORN"].astype(np.int64) if "idx_ORN" in t else np.zeros(0, dtype=np.int64))
    )

    # 3. Motivation Brake (`PPL101` / `MP1` / `PPL1-γ1pedc`), `IPC`, `NPF`, `CRZ`, `OA`
    ppl101_list: list[int] = []
    ipc_list: list[int] = []
    npf_list: list[int] = []
    crz_list: list[int] = []
    oa_list: list[int] = []

    # 4. Circadian Clock Populations (strict matching: exclude descending neurons & AL lPNs!)
    s_lnv_list: list[int] = []
    l_lnv_list: list[int] = []
    lnd_list: list[int] = []
    fifth_slnv_list: list[int] = []
    lpn_list: list[int] = []
    dn1a_list: list[int] = []
    dn1p_list: list[int] = []
    dn2_list: list[int] = []
    dn3_list: list[int] = []
    hbeyelet_list: list[int] = []

    # 5. Sleep-promoting targets (`ER5` / `ExR1` / `dFB` `FB6-8`, with `lite_6k` homolog fallback)
    sleep_tgt_list: list[int] = []
    sleep_fb_list: list[int] = []

    for i in range(n):
        ct = cts[i]
        fw = fws[i]
        sc = scs[i]

        # PPL101 (MP1)
        if ct == "PPL101" or fw == "PPL101":
            ppl101_list.append(i)

        # Pars Intercerebralis IPC (dILP2/3/5)
        if ct == "IPC" or fw == "IPC":
            ipc_list.append(i)

        # NPF neurons (`NPFL1-I`, etc., excluding descending neurons)
        if sc not in _DESCENDING_SUPERCLASSES and (ct.startswith("NPF") or fw.startswith("NPF")):
            npf_list.append(i)

        # Corazonin (`CRZ` endocrine + `CRZ01`/`CRZ02`)
        if ct.startswith("CRZ") or fw == "CRZ" or fw.startswith("CRZ"):
            crz_list.append(i)

        # Octopamine (`OA-*` neurons)
        if ct.startswith("OA-") or fw.startswith("OA-"):
            oa_list.append(i)

        # Circadian clock neurons (exclude descending superclasses!)
        if sc not in _DESCENDING_SUPERCLASSES:
            if ct == "s-LNv" or fw.startswith("s-LNv"):
                s_lnv_list.append(i)
            if ct == "l-LNv" or fw.startswith("l-LNv"):
                l_lnv_list.append(i)
            if ct.startswith("LNd") or ct == "5thsLNv_LNd6" or fw.startswith("LNd") or ",LNd" in fw:
                lnd_list.append(i)
            if ct == "5thsLNv_LNd6" or "5thsLNv" in ct or "5th-sLNv" in fw or "5thsLNv" in fw:
                fifth_slnv_list.append(i)
            if ct == "LPN" or ct.startswith("LPN_"):
                lpn_list.append(i)
            if ct == "DN1a" or fw == "DN1a":
                dn1a_list.append(i)
            if ct.startswith("DN1p") or fw.startswith("DN1p") or fw == "DN1-l":
                dn1p_list.append(i)
            if (ct == "DN2" or ct.startswith("DN2_")) or (fw == "DN2" or fw.startswith("DN2_")):
                dn2_list.append(i)
            if (ct == "DN3" or ct.startswith("DN3_")) or (fw == "DN3" or fw.startswith("DN3_")):
                dn3_list.append(i)
            if ct in ("HBeyelet", "HB-eyelet") or fw in ("HBeyelet", "HB-eyelet"):
                hbeyelet_list.append(i)

        # Sleep targets (`ER5`, `ExR1`, `FB6*`/`FB7*`/`FB8*`)
        if ct.startswith(("ER5", "ExR1", "FB6", "FB7", "FB8")) or fw.startswith(
            ("ER5", "ExR1", "FB6", "FB7", "FB8")
        ):
            sleep_tgt_list.append(i)
        elif ct.startswith(("ExR2", "ExR3", "ER6", "ER2", "ER4")):
            sleep_fb_list.append(i)

    # Also include engine's OA GPCR source neurons in `oa_indices`
    for oa_src_attr in ("oa_vuma1_src", "oa_optic_src"):
        src_t = getattr(engine, oa_src_attr, None)
        if src_t is not None and src_t.numel() > 0:
            oa_list.extend(int(x) for x in src_t.detach().cpu().tolist())

    # Fallback for PPL101 if ever absent in a custom subcircuit
    if not ppl101_list and "idx_PPL1" in t and len(t["idx_PPL1"]) > 0:
        ppl101_list.extend(int(x) for x in t["idx_PPL1"][:2])

    # Fallback for sleep targets on `lite_6k`
    if not sleep_tgt_list and sleep_fb_list:
        sleep_tgt_list = sleep_fb_list

    # Locomotor DN & Leg MN populations for metabolic burn, cardiac demand & crepuscular bias
    loco_dn_parts: list[np.ndarray] = []
    for k in ("idx_DN_forward", "idx_DN_turn_L", "idx_DN_turn_R", "idx_DN_escape"):
        if k in t and len(t[k]) > 0:
            loco_dn_parts.append(t[k].astype(np.int64))
    loco_dn_np = (
        np.unique(np.concatenate(loco_dn_parts)).astype(np.int64)
        if loco_dn_parts
        else (t["idx_DN"].astype(np.int64) if "idx_DN" in t else np.zeros(0, dtype=np.int64))
    )
    dn_fwd_np = (
        t["idx_DN_forward"].astype(np.int64)
        if "idx_DN_forward" in t and len(t["idx_DN_forward"]) > 0
        else loco_dn_np
    )
    leg_mn_np = (
        t["idx_MN_6leg"].astype(np.int64) if "idx_MN_6leg" in t else np.zeros(0, dtype=np.int64)
    )

    def _u(lst: list[int]) -> np.ndarray:
        return np.unique(np.asarray(lst, dtype=np.int64)) if lst else np.zeros(0, dtype=np.int64)

    return {
        "ens": np.unique(ens_np).astype(np.int64),
        "mn9": np.unique(mn9_np).astype(np.int64),
        "sez_satiety": sez_satiety_np,
        "appetitive_orn": app_orn_np,
        "ppl101": _u(ppl101_list),
        "ipc": _u(ipc_list),
        "npf": _u(npf_list),
        "crz": _u(crz_list),
        "oa": _u(oa_list),
        "s_lnv": _u(s_lnv_list),
        "l_lnv": _u(l_lnv_list),
        "lnd": _u(lnd_list),
        "fifth_slnv": _u(fifth_slnv_list),
        "lpn": _u(lpn_list),
        "dn1a": _u(dn1a_list),
        "dn1p": _u(dn1p_list),
        "dn2": _u(dn2_list),
        "dn3": _u(dn3_list),
        "hbeyelet": _u(hbeyelet_list),
        "sleep_target": _u(sleep_tgt_list),
        "loco_dn": loco_dn_np,
        "dn_forward": dn_fwd_np,
        "leg_mn": leg_mn_np,
        "cibarial_mn": np.unique(cib_np).astype(np.int64),
        "mn11": np.unique(mn11_np).astype(np.int64),
        "mn12": np.unique(mn12_np).astype(np.int64),
        "fdg": np.unique(fdg_np).astype(np.int64),
        "in1": np.unique(in1_np).astype(np.int64),
        "hugin_all": np.unique(hugin_all_np).astype(np.int64),
        "hugin_rg": np.unique(hugin_rg_np).astype(np.int64),
        "aphm": np.unique(aphm_np).astype(np.int64),
        "gng334_019": np.unique(gng334_019_np).astype(np.int64),
        "gng099": np.unique(gng099_np).astype(np.int64),
        "gng001": np.unique(gng001_np).astype(np.int64),
        "ca_dh31": np.unique(ca_dh31_np).astype(np.int64),
        "sag": np.unique(sag_np).astype(np.int64),
        "dh44": np.unique(dh44_np).astype(np.int64),
        "pam11": np.unique(pam11_np).astype(np.int64),
        "isn": np.unique(isn_np).astype(np.int64),
        "ppm1201": np.unique(ppm1201_np).astype(np.int64),
        "fb4": np.unique(fb4_np).astype(np.int64),
        "spiracle_mn": np.unique(spir_np).astype(np.int64),
        "hgn1": np.unique(hgn1_np).astype(np.int64),
        "pcd": np.unique(pcd_np).astype(np.int64),
        "dsk": np.unique(dsk_np).astype(np.int64),
        "pc1": np.unique(pc1_np).astype(np.int64),
        "smpa_dan": np.unique(smpa_np).astype(np.int64),
    }


# ---------------------------------------------------------------------------
# Main Engine: VisceraEndocrineCircadianEngine
# ---------------------------------------------------------------------------
class VisceraEndocrineCircadianEngine:
    """Whole-organism Viscera, Endocrine Motivation, Dorsal-Vessel Heart & 24h Circadian Clock.

    Designed for 1.0 ms closed-loop coupling with `MaleCNSEngine` on CPU or CUDA across
    all three FlyNet presets (`"lite_6k"`, `"fast_75k"`, `"full_malecns"`), with float64
    phase/metabolic precision and exact `0.0`-drift pickle-free serialization.
    """

    def __init__(
        self,
        engine: MaleCNSEngine,
        dt_ms: float = 1.0,
        initial_hunger: float = 0.45,
        initial_thirst: float = 0.25,
        initial_zt_hour: float = 2.0,
        *,
        circadian_speedup: float = 1.0,
        sex: str = "male",
        **param_overrides: float,
    ) -> None:
        if sex not in ("male", "female"):
            raise ValueError(f"sex must be 'male' or 'female', got {sex!r}")
        self.sex: str = str(sex)
        self._engine = engine
        self.device: torch.device = engine.device
        self.num_neurons: int = int(engine.num_neurons)

        params = dict(VISCERA_ENDOCRINE_CIRCADIAN_DEFAULTS)
        params["dt_ms"] = float(dt_ms)
        params["circadian_speedup"] = float(max(0.0, circadian_speedup))
        for k, v in param_overrides.items():
            if k not in params:
                raise ValueError(f"Unknown VisceraEndocrineCircadianEngine parameter: {k}")
            params[k] = float(v)
        self.params: dict[str, float] = params
        self.dt_ms: float = float(params["dt_ms"])
        self.dt_s: float = self.dt_ms / 1000.0
        self.dt_h_base: float = self.dt_ms / 3_600_000.0

        self._initial_hunger: float = _clamp(float(initial_hunger), 0.0, 1.0)
        self._initial_thirst: float = _clamp(float(initial_thirst), 0.0, 1.0)
        self._initial_zt_hour: float = float(initial_zt_hour) % 24.0
        self._initial_circadian_speedup: float = float(max(0.0, params["circadian_speedup"]))

        # Discover real MaleCNS v1.0 visceral, endocrine, reward, clock, sleep & cardiac circuits
        circuits = _discover_viscera_endocrine_circadian_circuits(engine)
        dev = self.device

        def _t(key: str) -> torch.Tensor:
            return torch.from_numpy(circuits[key]).to(device=dev, dtype=torch.long)

        self.ens_indices: torch.Tensor = _t("ens")
        self.mn9_indices: torch.Tensor = _t("mn9")
        self.sez_satiety_indices: torch.Tensor = _t("sez_satiety")
        self.appetitive_orn_indices: torch.Tensor = _t("appetitive_orn")
        self.ppl101_indices: torch.Tensor = _t("ppl101")
        self.ipc_indices: torch.Tensor = _t("ipc")
        self.npf_indices: torch.Tensor = _t("npf")
        self.crz_indices: torch.Tensor = _t("crz")
        self.oa_indices: torch.Tensor = _t("oa")
        self.s_lnv_indices: torch.Tensor = _t("s_lnv")
        self.l_lnv_indices: torch.Tensor = _t("l_lnv")
        self.lnd_indices: torch.Tensor = _t("lnd")
        self.fifth_slnv_indices: torch.Tensor = _t("fifth_slnv")
        self.lpn_indices: torch.Tensor = _t("lpn")
        self.dn1a_indices: torch.Tensor = _t("dn1a")
        self.dn1p_indices: torch.Tensor = _t("dn1p")
        self.dn2_indices: torch.Tensor = _t("dn2")
        self.dn3_indices: torch.Tensor = _t("dn3")
        self.hbeyelet_indices: torch.Tensor = _t("hbeyelet")
        self.sleep_target_indices: torch.Tensor = _t("sleep_target")
        self.loco_dn_indices: torch.Tensor = _t("loco_dn")
        self.dn_forward_indices: torch.Tensor = _t("dn_forward")
        self.leg_mn_indices: torch.Tensor = _t("leg_mn")
        self.cibarial_mn_indices: torch.Tensor = _t("cibarial_mn")
        self.mn11_empty_indices: torch.Tensor = _t("mn11")
        self.mn12_fill_indices: torch.Tensor = _t("mn12")
        self.fdg_indices: torch.Tensor = _t("fdg")
        self.in1_indices: torch.Tensor = _t("in1")
        self.hugin_all_indices: torch.Tensor = _t("hugin_all")
        self.hugin_rg_indices: torch.Tensor = _t("hugin_rg")
        self.aphm_indices: torch.Tensor = _t("aphm")
        self.gng334_019_indices: torch.Tensor = _t("gng334_019")
        self.gng099_indices: torch.Tensor = _t("gng099")
        self.gng001_indices: torch.Tensor = _t("gng001")
        self.ca_dh31_indices: torch.Tensor = _t("ca_dh31")
        self.sag_indices: torch.Tensor = _t("sag")
        self.dh44_indices: torch.Tensor = _t("dh44")
        self.pam11_indices: torch.Tensor = _t("pam11")
        self.isn_indices: torch.Tensor = _t("isn")
        self.ppm1201_indices: torch.Tensor = _t("ppm1201")
        self.fb4_indices: torch.Tensor = _t("fb4")
        self.spiracle_mn_indices: torch.Tensor = _t("spiracle_mn")
        self.hgn1_indices: torch.Tensor = _t("hgn1")
        self.pcd_indices: torch.Tensor = _t("pcd")
        self.dsk_indices: torch.Tensor = _t("dsk")
        self.pc1_indices: torch.Tensor = _t("pc1")
        self.smpa_dan_indices: torch.Tensor = _t("smpa_dan")

        self.uses_lite_clock_fallback: bool = (
            int(self.s_lnv_indices.numel()) == 0 and int(self.dn1p_indices.numel()) == 0
        )
        self.uses_lite_ipc_fallback: bool = int(self.ipc_indices.numel()) == 0
        self.circuit_counts: dict[str, int] = {k: int(len(v)) for k, v in circuits.items()}

        # Combined LNv (s-LNv + l-LNv), E-oscillator (LNd + 5th-sLNv), and motor tensors
        lnv_cat = np.unique(np.concatenate([circuits["s_lnv"], circuits["l_lnv"]])).astype(np.int64)
        self._lnv_all_indices = torch.from_numpy(lnv_cat).to(device=dev, dtype=torch.long)
        e_osc_cat = np.unique(np.concatenate([circuits["lnd"], circuits["fifth_slnv"]])).astype(np.int64)
        self._e_osc_indices = torch.from_numpy(e_osc_cat).to(device=dev, dtype=torch.long)
        motor_cat = np.unique(np.concatenate([circuits["loco_dn"], circuits["leg_mn"]])).astype(
            np.int64
        )
        self._motor_all_indices = torch.from_numpy(motor_cat).to(device=dev, dtype=torch.long)

        # Precomputed GPU index tensor & CPU staging buffer for 1-transfer batched peptide sync
        # (Strictly excludes brain Tk id=7 so gut EEC Tk never triggers spurious male aggression!)
        self._visc_pep_idx = torch.tensor(
            [27, 28, 29, 30, 1, 0, 8, 20, 23, 2, 3, 17, 19, 4, 9, 31],
            dtype=torch.long,
            device=dev,
        )
        self._visc_pep_cpu = torch.zeros(16, dtype=torch.float32)

        # Precomputed flat GPU index/slot tables for 1-transfer batched conductance injection
        exc_groups = (
            self.mn9_indices,             # 0
            self.cibarial_mn_indices,     # 1
            self.dh44_indices,            # 2
            self.pam11_indices,           # 3
            self.ppm1201_indices,         # 4
            self.fb4_indices,             # 5
            self.isn_indices,             # 6
            self.spiracle_mn_indices,     # 7
            self.hgn1_indices,            # 8
            self.pc1_indices,             # 9
            self.dsk_indices,             # 10
            self.ens_indices,             # 11
            self.sez_satiety_indices,     # 12
            self.ipc_indices,             # 13
            self.appetitive_orn_indices,  # 14
            self.ppl101_indices,          # 15
            self.s_lnv_indices,           # 16
            self.l_lnv_indices,           # 17
            self._e_osc_indices,          # 18
            self.lpn_indices,             # 19
            self.dn1a_indices,            # 20
            self.dn1p_indices,            # 21
            self.sleep_target_indices,    # 22
            self.dn_forward_indices,      # 23
            self.hugin_rg_indices,        # 24
            self.ca_dh31_indices,         # 25
            self.mn12_fill_indices,       # 26
            self.mn11_empty_indices,      # 27
            self.fdg_indices,             # 28
            self.aphm_indices,            # 29
            self.hugin_all_indices,       # 30
            self.in1_indices,             # 31
            self.gng334_019_indices,      # 32
            self.gng099_indices,          # 33
            self.gng001_indices,          # 34
        )
        inh_groups = (
            self.isn_indices,             # 0
            self.smpa_dan_indices,        # 1
            self.ppl101_indices,          # 2
            self.mn9_indices,             # 3
            self.mn12_fill_indices,       # 4
            self.mn11_empty_indices,      # 5
            self.fdg_indices,             # 6
            self.loco_dn_indices,         # 7
            self.leg_mn_indices,          # 8
        )

        def _pack_slots(
            groups: tuple[torch.Tensor, ...],
        ) -> tuple[torch.Tensor, torch.Tensor, int]:
            # Deduplicate target indices so CUDA index_add_ has zero atomicAdd race conditions.
            n_slots = len(groups)
            neuron_slots: dict[int, list[int]] = {}
            for slot_i, g_t in enumerate(groups):
                if g_t.numel() > 0:
                    for nid in g_t.detach().cpu().tolist():
                        neuron_slots.setdefault(int(nid), []).append(slot_i)
            if not neuron_slots:
                empty = torch.zeros(0, dtype=torch.long, device=dev)
                return empty, empty, 1
            uniq_ids = sorted(neuron_slots.keys())
            max_k = max(len(neuron_slots[nid]) for nid in uniq_ids)
            slot_table: list[int] = []
            for nid in uniq_ids:
                s_list = neuron_slots[nid]
                slot_table.extend(s_list)
                if len(s_list) < max_k:
                    slot_table.extend([n_slots] * (max_k - len(s_list)))
            return (
                torch.tensor(uniq_ids, dtype=torch.long, device=dev),
                torch.tensor(slot_table, dtype=torch.long, device=dev),
                max_k,
            )

        self._visc_exc_idx, self._visc_exc_slot, self._visc_exc_k = _pack_slots(exc_groups)
        self._visc_inh_idx, self._visc_inh_slot, self._visc_inh_k = _pack_slots(inh_groups)
        self._visc_g_exc_cpu = torch.zeros(len(exc_groups) + 1, dtype=torch.float32)
        self._visc_g_inh_cpu = torch.zeros(len(inh_groups) + 1, dtype=torch.float32)
        self._visc_g_exc_dev = torch.zeros(len(exc_groups) + 1, dtype=torch.float32, device=dev)
        self._visc_g_inh_dev = torch.zeros(len(inh_groups) + 1, dtype=torch.float32, device=dev)

        # Pre-computed exponential smoothing factors
        self._q_rate: float = math.exp(-self.dt_ms / float(params["tau_rate_ema_ms"]))
        self._q_dilp: float = math.exp(-self.dt_s / float(params["tau_dilp_s"]))
        self._q_akh: float = math.exp(-self.dt_s / float(params["tau_akh_s"]))
        self._q_dnpf: float = math.exp(-self.dt_s / float(params["tau_dnpf_s"]))
        self._q_snpf: float = math.exp(-self.dt_s / float(params["tau_snpf_s"]))
        self._q_pdf: float = math.exp(-self.dt_s / float(params["tau_pdf_s"]))
        self._q_hr: float = math.exp(-self.dt_s / float(params["tau_hr_s"]))
        self._zero_t = torch.zeros((), dtype=torch.float32, device=dev)

        # Dynamic state fields (all float64; initialized in `reset_state()`)
        self._crop_volume_nL: float = 0.0
        self._crop_sugar_nL: float = 0.0
        self._energy_reserve: float = 0.0
        self._osmolality_mOsm: float = 0.0
        self._insulin_dilp: float = 0.0
        self._akh_hormone: float = 0.0
        self._dnpf_level: float = 0.0
        self._snpf_level: float = 0.0
        self._circadian_hour: float = 0.0
        self._circadian_speedup: float = self._initial_circadian_speedup
        self._per_mrna: float = 0.5
        self._per_tim_protein: float = 0.5
        self._per_tim_nuclear: float = 0.5
        self._pdf_level: float = 0.0
        self._s_lnv_drive: float = 0.0
        self._lnd_drive: float = 0.0
        self._dn1p_sleep_drive: float = 0.0
        self._circadian_arousal_drive: float = 0.0
        self._heart_rate_hz: float = float(params["hr_rest_hz"])
        self._cardiac_phase_rad: float = 0.0
        self._hemolymph_pressure_kPa: float = 0.60
        self._mn9_rate_hz: float = 0.0
        self._ens_rate_hz: float = 0.0
        self._ipc_rate_hz: float = 0.0
        self._npf_rate_hz: float = 0.0
        self._crz_rate_hz: float = 0.0
        self._oa_rate_hz: float = 0.0
        self._s_lnv_rate_hz: float = 0.0
        self._dn1p_rate_hz: float = 0.0
        self._hbeyelet_rate_hz: float = 0.0
        self._loco_rate_hz: float = 0.0
        self._oa_drive: float = 0.0
        self._sim_time_ms: float = 0.0
        self._cib_rate_hz: float = 0.0
        self._crop_calorie_nL: float = 0.0
        self._midgut_hexose: float = 0.0
        self._dh44_activity: float = 0.0
        self._protein_aa_reserve: float = 0.65
        self._salt_na_reserve: float = 0.65
        self._temp_head_c: float = 23.0
        self._temp_thorax_c: float = 23.0
        self._temp_abdomen_c: float = 23.0
        self._trehalose_head_mM: float = 33.0
        self._trehalose_thorax_mM: float = 33.0
        self._trehalose_abdomen_mM: float = 33.0
        self._glucose_head_mM: float = 1.65
        self._glucose_thorax_mM: float = 1.65
        self._glucose_abdomen_mM: float = 1.65
        self._ilp_head: float = 0.0
        self._ilp_thorax: float = 0.0
        self._ilp_abdomen: float = 0.0
        self._akh_head: float = 0.0
        self._akh_thorax: float = 0.0
        self._akh_abdomen: float = 0.0
        self._crz_head: float = 0.0
        self._crz_thorax: float = 0.0
        self._crz_abdomen: float = 0.0
        self._tracheal_po2_kPa: float = 18.0
        self._tracheal_pco2_kPa: float = 2.5
        self._po2_head_kPa: float = 18.0
        self._po2_thorax_kPa: float = 18.0
        self._po2_abdomen_kPa: float = 18.0
        self._pco2_head_kPa: float = 2.5
        self._pco2_thorax_kPa: float = 2.5
        self._pco2_abdomen_kPa: float = 2.5
        self._spiracle_open: float = 0.06
        self._spiracle_open_thorax: float = 0.06
        self._spiracle_open_abdomen: float = 0.06
        self._dgc_burst_flag: float = 0.0
        self._hindgut_fill: float = 0.15
        self._mating_drive: float = 0.35
        self._swallowing_gate: float = 0.0
        self._mating_refractory: float = 0.0
        self._ccha2_hormone: float = 0.25
        self._asta_gut_hormone: float = 0.14
        self._incretin_npf: float = 0.0
        self._heart_direction: float = 1.0
        self._heart_bout_s: float = 0.0
        self._cephalic_pressure_kPa: float = 0.68
        self._abdominal_pressure_kPa: float = 0.52
        self._hemolymph_flow_nL_s: float = 5.76
        self._theta_m_rad: float = 0.0
        self._theta_e_rad: float = 0.0
        self._amp_m: float = 1.0
        self._amp_e: float = 1.0
        self._light_fast_ema: float = 0.5
        self._light_ll_ema: float = 0.5
        self._zt_external_h: float = 0.0
        self._light_on_h: float = 0.0
        self._light_off_h: float = 12.0
        self._photoperiod_mode_id: float = 0.0
        self._siesta_drive: float = 0.0
        self._itp_clock_drive: float = 0.0
        # SEZ ~6 Hz cibarial half-center CPG states (serialized in `sez_cpg_vec (12,)`)
        self._cib_vol_nL: float = 0.0
        self._cib_phase_state: float = 0.0
        self._cib_pump_hz: float = 0.0
        self._cib_phase_rad: float = 0.0
        self._mn11_rate_hz: float = 0.0
        self._mn12_rate_hz: float = 0.0
        self._fdg_rate_hz: float = 0.0
        self._in1_rate_hz: float = 0.0
        self._in1_persist_drive: float = 0.0
        self._hugin_rate_hz: float = 0.0
        self._satiety_shutoff: float = 0.0
        self._cib_phase_timer_ms: float = 0.0
        self._sez_mn11_drive: float = 0.0
        self._sez_mn12_drive: float = 0.0
        # Gut-brain EE macronutrient, Toll/IMD/Nemuri immune, JH/20E, chill-coma & Hsp70 states
        # (serialized in `immune_ee_jh_vec (22,)`)
        self._crop_protein_nL: float = 0.0
        self._midgut_aa: float = 0.0
        self._ee_dh31: float = 0.0
        self._ee_astc: float = 0.0
        self._ee_tk: float = 0.0
        self._pathogen_gpos: float = 0.0
        self._pathogen_gneg: float = 0.0
        self._toll_dif: float = 0.0
        self._imd_relish: float = 0.0
        self._amp_drosomycin: float = 0.0
        self._amp_diptericin: float = 0.0
        self._nemuri_level: float = 0.0
        self._upd3_cytokine: float = 0.0
        self._adult_age_days: float = 5.0
        self._social_experience: float = 0.50
        self._jh_hormone: float = 0.725
        self._ecdysone_20e: float = 0.12
        self._hemolymph_k_mM: float = 15.0
        self._cold_exposure_s: float = 0.0
        self._chill_coma_state: float = 0.0
        self._hsp70_level: float = 0.0
        self._endocrine_speedup: float = 1.0
        # Female reproductive state (serialized in `female_repro_vec (6,)`; strictly zero in male mode)
        self._sex_peptide_level: float = 0.0
        self._egg_load: float = 0.0
        self._eggs_laid: float = 0.0
        self._oviposition_refractory_ms: float = 0.0
        self._spr_sag_silencing: float = 0.0
        self._mating_count: float = 0.0
        self._cached_neural_batch: list[float] | None = None
        self._cached_has_peptides: bool = False

        self.reset_state()

    # -----------------------------------------------------------------------
    # Internal Equilibrium Helpers
    # -----------------------------------------------------------------------
    def _compute_crop_stretch(self) -> float:
        p = self.params
        return _clamp(
            (self._crop_volume_nL - float(p["crop_stretch_thresh_nL"]))
            / float(p["crop_stretch_span_nL"]),
            0.0,
            1.0,
        )

    def _compute_endocrine_targets(
        self,
        hunger: float,
        energy: float,
        crop_stretch: float,
        ipc_norm: float,
        npf_norm: float,
        e_crz: float = 0.0,
    ) -> tuple[float, float, float, float]:
        # Sano et al. (PLoS Genet. 2015) & Yoshinari et al. (2021): IPC dILP2/3/5 responds to caloric energy,
        # fat-body/EEC CCHa2, and midgut incretin NPF — NOT non-caloric water crop stretch!
        astc_fasting = max(0.0, self._ee_astc - 0.42)
        dilp_tgt = _clamp(
            0.52 * energy
            + 0.38 * self._ccha2_hormone
            + 0.20 * self._incretin_npf
            + 0.15 * ipc_norm
            - 0.10 * astc_fasting
            - 0.25 * self._upd3_cytokine,
            0.0,
            1.0,
        )
        akh_tgt = _clamp(
            0.85 * hunger
            + 0.20 * (1.0 - dilp_tgt)
            - 0.10 * self._ccha2_hormone
            + 0.18 * astc_fasting
            - 0.12 * self._ee_tk,
            0.0,
            1.0,
        )
        # Tayler et al. (Curr. Biol. 2012) & Zer-Krispil et al. (2018): Crz ejaculation burst elevates rewarding dNPF!
        crz_reward = 0.52 * max(e_crz, 0.65 * self._mating_refractory)
        dnpf_tgt = _clamp(
            0.75 * hunger + 0.25 * akh_tgt - 0.20 * crop_stretch + 0.10 * npf_norm + 0.22 * self._incretin_npf + crz_reward,
            0.0,
            1.0,
        )
        snpf_tgt = _clamp(0.80 * hunger + 0.25 * (1.0 - dilp_tgt), 0.0, 1.0)
        return dilp_tgt, akh_tgt, dnpf_tgt, snpf_tgt

    def _compute_circadian_drives(
        self,
        zt_h: float,
        light_level: float,
        lnv_norm: float = 0.0,
        dn1p_norm: float = 0.0,
    ) -> tuple[float, float, float, float, float, float, float, float]:
        # Emergent M (s-LNv, PDF) and E (LNd/5th-sLNv, ITP/sNPF) peaks, midday siesta & DN1p Process C
        m_act = self._amp_m * math.exp(-0.5 * (_wrap_rad(self._theta_m_rad - 0.13) / 0.576) ** 2)
        e_act = self._amp_e * math.exp(-0.5 * (_wrap_rad(self._theta_e_rad) / 0.628) ** 2)
        siesta = (
            _clamp(1.0 - 1.35 * max(m_act, e_act), 0.0, 1.0)
            * light_level
            * _clamp(0.6 + 0.08 * (self._temp_head_c - 22.0), 0.3, 1.3)
        )
        dn1p_night = self._amp_e * math.exp(-0.5 * (_wrap_rad(self._theta_e_rad - 1.18) / 0.838) ** 2)
        dn1p_d = max(0.45 * siesta, dn1p_night)

        s_lnv_d = m_act
        l_lnv_d = _clamp(
            0.65 * self._amp_m * math.exp(-0.5 * (_wrap_rad(self._theta_m_rad - 0.39) / 0.785) ** 2)
            + 0.35 * light_level,
            0.0,
            1.0,
        )
        lnd_d = e_act

        pdf_tgt = _clamp(0.80 * s_lnv_d + 0.15 * l_lnv_d + 0.15 * lnv_norm, 0.0, 1.0)
        dn1p_sleep = _clamp(0.85 * dn1p_d + 0.15 * dn1p_norm, 0.0, 1.0)
        arousal = _clamp(
            0.15 + 0.85 * max(m_act, e_act) - 0.15 * dn1p_d - 0.20 * siesta,
            0.0,
            1.0,
        )
        return s_lnv_d, l_lnv_d, lnd_d, dn1p_d, pdf_tgt, dn1p_sleep, arousal, siesta

    def _compute_hemolymph_flow_nL_s(self) -> float:
        """Signed pulsatile dorsal-vessel volumetric flow `Q(t)` in `nL/s`."""
        d_h = 1.0 if self._heart_direction >= 0.0 else -1.0
        v_stroke = _V_STROKE_ANTERO_NL if d_h > 0.0 else _V_STROKE_RETRO_NL
        eta_hyd = 1.0 - 0.35 * self.thirst_drive
        return d_h * v_stroke * self._heart_rate_hz * (1.0 + 0.45 * math.sin(self._cardiac_phase_rad)) * eta_hyd

    def _compute_jh_target(self) -> float:
        d = max(0.0, float(self._adult_age_days))
        f_age = 0.18 + 0.82 * ((d * d) / (4.0 + d * d))
        f_nutr = 0.65 + 0.35 * (0.60 * self._energy_reserve + 0.40 * self._protein_aa_reserve)
        f_soc = 0.85 + 0.20 * self._social_experience
        return _clamp(f_age * f_nutr * f_soc * (1.0 - 0.50 * self._upd3_cytokine), 0.05, 1.0)

    def _equilibrate_endocrine(self) -> None:
        h = self.hunger_drive
        e = self._energy_reserve
        cs = self._compute_crop_stretch()
        self._ee_astc = _clamp(0.65 * (1.0 - e) + 0.35 * (1.0 - self._protein_aa_reserve), 0.0, 1.0)
        self._ccha2_hormone = _clamp(0.45 * e, 0.0, 1.0)
        self._incretin_npf = 0.0
        self._asta_gut_hormone = _clamp(0.25 * e, 0.0, 1.0)
        dilp_t, akh_t, dnpf_t, snpf_t = self._compute_endocrine_targets(h, e, cs, 0.0, 0.0)
        self._insulin_dilp = dilp_t
        self._ilp_head = dilp_t
        self._ilp_thorax = dilp_t
        self._ilp_abdomen = dilp_t
        self._akh_hormone = akh_t
        self._akh_head = akh_t
        self._akh_thorax = akh_t
        self._akh_abdomen = akh_t
        self._crz_head = 0.0
        self._crz_thorax = 0.0
        self._crz_abdomen = 0.0
        self._dnpf_level = dnpf_t
        self._snpf_level = snpf_t

    def _equilibrate_circadian(self, light_level: float = 0.5) -> None:
        zt = self._circadian_hour
        a_bar = 0.5 * (self._amp_m + self._amp_e)
        m0, p0, n0 = _goodwin_equilibrium_at_zt(zt)
        self._per_mrna = _clamp(0.5 + a_bar * (m0 - 0.5), 0.02, 1.0)
        self._per_tim_protein = _clamp(0.5 + a_bar * (p0 - 0.5), 0.02, 1.0)
        self._per_tim_nuclear = _clamp(0.5 + a_bar * (n0 - 0.5), 0.02, 1.0)
        s_lnv_d, _, lnd_d, _, pdf_t, dn1p_slp, arousal, siesta = self._compute_circadian_drives(
            zt, light_level
        )
        self._s_lnv_drive = s_lnv_d
        self._lnd_drive = lnd_d
        self._itp_clock_drive = lnd_d
        self._pdf_level = pdf_t
        self._dn1p_sleep_drive = dn1p_slp
        self._circadian_arousal_drive = arousal
        self._siesta_drive = siesta

    def _update_pressure(self) -> None:
        p = self.params
        hydration = 1.0 - 0.35 * self.thirst_drive
        hr_norm = _clamp((self._heart_rate_hz - 2.0) / 3.0, 0.0, 1.2)
        p_mean = (0.52 + 0.30 * hr_norm) * hydration
        p_pulse = 0.14 * (0.5 + 0.5 * math.sin(self._cardiac_phase_rad)) * (
            0.8 + 0.4 * self._oa_drive
        )
        self._hemolymph_pressure_kPa = _clamp(
            p_mean + p_pulse,
            float(p["pressure_min_kPa"]),
            float(p["pressure_max_kPa"]),
        )
        if self._heart_direction >= 0.0:
            self._cephalic_pressure_kPa = _clamp(self._hemolymph_pressure_kPa + 0.11, 0.35, 1.25)
            self._abdominal_pressure_kPa = _clamp(self._hemolymph_pressure_kPa - 0.08, 0.35, 1.25)
        else:
            self._cephalic_pressure_kPa = _clamp(self._hemolymph_pressure_kPa - 0.09, 0.35, 1.25)
            self._abdominal_pressure_kPa = _clamp(self._hemolymph_pressure_kPa + 0.12, 0.35, 1.25)
        self._hemolymph_flow_nL_s = self._compute_hemolymph_flow_nL_s()

    # -----------------------------------------------------------------------
    # Public Properties & Control Methods
    # -----------------------------------------------------------------------
    @property
    def hunger_drive(self) -> float:
        """Homeostatic hunger drive in `[0.0, 1.0]` (`clip(1.0 - energy_reserve, 0.0, 1.0)`)."""
        return _clamp(1.0 - self._energy_reserve, 0.0, 1.0)

    @property
    def energy_reserve(self) -> float:
        """Circulating hemolymph trehalose/glucose energy store in `[0.0, 1.0]`."""
        return float(self._energy_reserve)

    @property
    def thirst_drive(self) -> float:
        """Osmotic thirst drive in `[0.0, 1.0]` derived from hemolymph osmolality."""
        p = self.params
        return _clamp(
            (self._osmolality_mOsm - float(p["osmolality_isotonic_mOsm"]))
            / float(p["osmolality_thirst_span_mOsm"]),
            0.0,
            1.0,
        )

    @property
    def osmolality_mOsm(self) -> float:
        """Hemolymph osmolality in mOsm (`310 mOsm` isotonic)."""
        return float(self._osmolality_mOsm)

    @property
    def crop_volume_nL(self) -> float:
        """Physical crop visceral tank volume in nanoliters (`0..1000 nL`)."""
        return float(self._crop_volume_nL)

    @property
    def crop_sugar_nL(self) -> float:
        """Nutritive sugar-equivalent fluid volume stored in the crop (`0..1000 nL`)."""
        return float(self._crop_sugar_nL)

    @property
    def crop_stretch(self) -> float:
        """Normalized `Piezo` crop-distension stretch signal in `[0.0, 1.0]` (onset `> 450 nL`)."""
        return self._compute_crop_stretch()

    @property
    def insulin_dilp(self) -> float:
        """Circulating Pars Intercerebralis `dILP2/3/5` insulin level in `[0.0, 1.0]`."""
        return float(self._insulin_dilp)

    @property
    def akh_hormone(self) -> float:
        """Circulating Corpora Cardiaca Adipokinetic Hormone (`AKH`) level in `[0.0, 1.0]`."""
        return float(self._akh_hormone)

    @property
    def dnpf_level(self) -> float:
        """Hunger-driven `dNPF` neuropeptide level in `[0.0, 1.0]` inhibiting `MP1` (`PPL101`)."""
        return float(self._dnpf_level)

    @property
    def snpf_level(self) -> float:
        """Hunger-driven `sNPF` level in `[0.0, 1.0]` sensitizing appetitive `ORNs`."""
        return float(self._snpf_level)

    @property
    def reward_motivation_gain(self) -> float:
        """Biologically scaled appetitive food/reward gain (`0.35` stuffed -> `1.65` hungry), modulated by ISN & Upd3."""
        p = self.params
        g_min = float(p["motivation_gain_min"])
        g_span = float(p["motivation_gain_max"]) - g_min
        # Jourjine et al. (Cell 2016): high osmolality (Nanchung -> inhibits ISN) suppresses sugar feeding!
        isn_sugar_bias = 0.20 * self._akh_hormone - 0.25 * self.thirst_drive
        need = _clamp(
            0.80 * self.hunger_drive
            + 0.25 * self._akh_hormone
            + isn_sugar_bias
            - 0.35 * self._compute_crop_stretch()
            - 0.55 * self._upd3_cytokine,
            0.0,
            1.0,
        )
        return g_min + g_span * need

    @property
    def sugar_motivation_gain(self) -> float:
        """Alias for `reward_motivation_gain` (`0.35..1.65`)."""
        return self.reward_motivation_gain

    @property
    def sugar_hunger_drive(self) -> float:
        """Carbohydrate-specific hunger drive in `[0, 1]` decoupled from protein hunger."""
        hex_norm = self._midgut_hexose / (0.35 + self._midgut_hexose)
        return _clamp(
            (1.0 - self._energy_reserve)
            + 0.18 * self._ee_tk
            - 0.30 * hex_norm
            - 0.25 * self._compute_crop_stretch()
            - 0.55 * self._upd3_cytokine,
            0.0,
            1.0,
        )

    @property
    def protein_hunger_drive(self) -> float:
        """Protein / essential amino-acid hunger drive in `[0, 1]` decoupled from sugar hunger."""
        return _clamp(
            (1.0 - self._protein_aa_reserve)
            - 0.35 * self._ee_dh31
            - 0.25 * self._ee_tk
            - 0.20 * self._compute_crop_stretch()
            - 0.55 * self._upd3_cytokine,
            0.0,
            1.0,
        )

    @property
    def protein_motivation_gain(self) -> float:
        """Biologically scaled protein/yeast foraging motivation gain (`0.35..1.65`)."""
        p = self.params
        g_min = float(p["motivation_gain_min"])
        g_span = float(p["motivation_gain_max"]) - g_min
        return g_min + g_span * self.protein_hunger_drive

    @property
    def macronutrient_preference_index(self) -> float:
        """Macronutrient foraging balance in `[-1, +1]` (`+1` protein/yeast, `-1` sugar)."""
        return _clamp(self.protein_hunger_drive - self.sugar_hunger_drive, -1.0, 1.0)

    @property
    def water_motivation_gain(self) -> float:
        """Biologically scaled water reward gain (`0.35` hydrated -> `1.65` thirsty), reciprocally gated by ISN."""
        p = self.params
        g_min = float(p["motivation_gain_min"])
        g_span = float(p["motivation_gain_max"]) - g_min
        isn_water_bias = 0.22 * self.thirst_drive - 0.18 * self._akh_hormone
        need = _clamp(self.thirst_drive + isn_water_bias - 0.25 * self._compute_crop_stretch(), 0.0, 1.0)
        return g_min + g_span * need

    @property
    def protein_hunger(self) -> float:
        """Essential amino-acid / yeast hunger drive in `[0, 1]` driving `CNMa` + `PPM1201 -> FB4`."""
        return self.protein_hunger_drive

    @property
    def salt_hunger(self) -> float:
        """Sodium homeostasis hunger drive in `[0, 1]`."""
        return _clamp(1.0 - self._salt_na_reserve, 0.0, 1.0)

    @property
    def swallowing_gate(self) -> float:
        """Closed-loop `MN9` + `MN11/12` cibarial suction gate in `[0, 1]` opening internal `PhG` taste."""
        return float(self._swallowing_gate)

    @property
    def swallow_gate(self) -> float:
        """Alias for `swallowing_gate` in `[0, 1]`."""
        return float(self._swallowing_gate)

    @property
    def cibarial_pump_hz(self) -> float:
        """Active SEZ cibarial half-center pumping frequency (`~6.0 Hz` on low-viscosity sucrose)."""
        return float(self._cib_pump_hz)

    @property
    def cibarial_phase_rad(self) -> float:
        """Instantaneous cibarial CPG phase angle in `[0, 2*pi)`."""
        return float(self._cib_phase_rad)

    @property
    def cibarial_vol_nL(self) -> float:
        """Instantaneous physical cibarial chamber fill volume (`0..1.35 nL` per stroke)."""
        return float(self._cib_vol_nL)

    @property
    def sez_mn11_drive(self) -> float:
        """Active SEZ `MN11D/V` cibarial half-center drive in `[0, 1]` (anti-phase with `MN12`)."""
        return float(self._sez_mn11_drive)

    @property
    def sez_mn12_drive(self) -> float:
        """Active SEZ `MN12D` cibarial half-center drive in `[0, 1]` (anti-phase with `MN11`)."""
        return float(self._sez_mn12_drive)

    @property
    def sez_in1_drive(self) -> float:
        """Persistent `IN1` (`GNG406`/`PRW046`) pharyngeal sucrose-hunger integration drive in `[0, 1]`."""
        return float(self._in1_persist_drive)

    @property
    def in1_sucrose_drive(self) -> float:
        """Alias for `sez_in1_drive` in `[0, 1]`."""
        return float(self._in1_persist_drive)

    @property
    def hugin_satiety_shutoff(self) -> float:
        """Dual `Piezo/ENS` + `Hugin` + `dILP` crop-stretch satiety shutoff gate in `[0, 1]`."""
        return float(self._satiety_shutoff)

    @property
    def mn11_rate_hz(self) -> float:
        return float(self._mn11_rate_hz)

    @property
    def mn12_rate_hz(self) -> float:
        return float(self._mn12_rate_hz)

    @property
    def fdg_rate_hz(self) -> float:
        return float(self._fdg_rate_hz)

    @property
    def hugin_rate_hz(self) -> float:
        return float(self._hugin_rate_hz)

    @property
    def crop_protein_nL(self) -> float:
        """Dietary protein fluid volume stored in the crop (`0..1000 nL`)."""
        return float(self._crop_protein_nL)

    @property
    def midgut_aa(self) -> float:
        """Luminal midgut amino-acid pool (`tau = 8.0 s`) driving enteroendocrine `DH31`/`Tk`."""
        return float(self._midgut_aa)

    @property
    def ee_dh31(self) -> float:
        """Gut enteroendocrine `DH31` level in `[0, 1]` (protein-activated peristalsis & courtship switch)."""
        return float(self._ee_dh31)

    @property
    def ee_tk(self) -> float:
        """Gut enteroendocrine `Tk` level in `[0, 1]` (strictly decoupled from brain `Tk` aggression!)."""
        return float(self._ee_tk)

    @property
    def ee_astc(self) -> float:
        """Fasting enteroendocrine `AstC` somatostatin level in `[0, 1]`."""
        return float(self._ee_astc)

    @property
    def hugin_rg_drive(self) -> float:
        """`Piezo` crop/midgut distension & EEC satiety drive onto `Hugin-RG` in `[0, 1]`."""
        crop_s = self._compute_crop_stretch()
        midgut_s = _clamp((self._midgut_hexose + self._midgut_aa - 0.60) / 1.80, 0.0, 1.0)
        gut_piezo = _clamp(max(crop_s, 0.65 * crop_s + 0.45 * midgut_s), 0.0, 1.0)
        return _clamp(
            0.55 * gut_piezo
            + 0.25 * self._asta_gut_hormone
            + 0.20 * self._ee_dh31
            + 0.15 * _clamp(self._ens_rate_hz / 40.0, 0.0, 1.0),
            0.0,
            1.0,
        )

    @property
    def pathogen_gpos(self) -> float:
        return float(self._pathogen_gpos)

    @property
    def pathogen_gneg(self) -> float:
        return float(self._pathogen_gneg)

    @property
    def toll_dif(self) -> float:
        return float(self._toll_dif)

    @property
    def imd_relish(self) -> float:
        return float(self._imd_relish)

    @property
    def amp_drosomycin(self) -> float:
        return float(self._amp_drosomycin)

    @property
    def amp_diptericin(self) -> float:
        return float(self._amp_diptericin)

    @property
    def nemuri_level(self) -> float:
        """Infection- and sleep-deprivation-induced `NEMURI` sleep AMP level in `[0, 1]`."""
        return float(self._nemuri_level)

    @property
    def upd3_cytokine(self) -> float:
        """Hemocyte/fat-body `Upd3 / JAK-STAT` immunometabolic cytokine level in `[0, 1]`."""
        return float(self._upd3_cytokine)

    @property
    def insulin_sensitivity(self) -> float:
        """Peripheral `ImpL2`/JAK-STAT insulin sensitivity (`1.0` healthy -> `0.40` septic)."""
        return float(1.0 - 0.60 * self._upd3_cytokine)

    @property
    def adult_age_days(self) -> float:
        return float(self._adult_age_days)

    @property
    def social_experience(self) -> float:
        return float(self._social_experience)

    @property
    def jh_hormone(self) -> float:
        """Corpora Allata Juvenile Hormone (`JH`) titer in `[0.05, 1.0]`."""
        return float(self._jh_hormone)

    @property
    def jh_or47b_gain(self) -> float:
        """`JH`/`Met` age- and social-dependent `Or47b` (`ORN_VA1v`) sensitivity gain (`1.00x` at Day 5)."""
        return _clamp(1.0 + 1.22 * (self._jh_hormone - 0.72165), 0.35, 1.65)

    @property
    def jh_courtship_gain(self) -> float:
        """`JH`-dependent adult male courtship vigor gain (`1.00x` at Day 5)."""
        return _clamp(1.0 + 0.75 * (self._jh_hormone - 0.72165), 0.45, 1.35)

    @property
    def ecdysone_20e(self) -> float:
        """Adult steroid hormone 20-hydroxyecdysone (`20E`) titer (`0.12` basal -> `1.0` stress/rejection surge)."""
        return float(self._ecdysone_20e)

    @property
    def ecdysone_ltm_gain(self) -> float:
        """`20E` (`DopEcR`/`EcR`) Mushroom Body `CREB`/`Orb2` LTM consolidation gain (`1.00..1.85x`)."""
        return _clamp(1.0 + 0.85 * (self._ecdysone_20e - 0.12) / 0.88, 0.65, 1.85)

    @property
    def hemolymph_k_mM(self) -> float:
        """Hemolymph potassium `[K+]_h` in mM (`15.0 mM` rest -> up to `46.0 mM` cold hyperkalemia)."""
        return float(self._hemolymph_k_mM)

    @property
    def cold_exposure_s(self) -> float:
        """Cumulative sub-`6.5 C` cold-exposure duration burden in seconds governing CCRT."""
        return float(self._cold_exposure_s)

    @property
    def chill_coma_state(self) -> float:
        """Reversible neuromuscular chill-coma paralysis state in `[0, 1]`."""
        return float(self._chill_coma_state)

    @property
    def chill_coma_paralysis(self) -> float:
        """Alias for `chill_coma_state` in `[0, 1]`."""
        return float(self._chill_coma_state)

    @property
    def in_chill_coma(self) -> bool:
        return bool(self._chill_coma_state > 0.5)

    @property
    def hemo_k_excess(self) -> float:
        """Normalized hyperkalemic `[K+]_h` excess in `[0, 1]` coupled to glial CNS `[K+]_o` coma."""
        return _clamp((self._hemolymph_k_mM - 20.0) / 18.0, 0.0, 1.0)

    @property
    def hsp70_level(self) -> float:
        """Heat-shock-primed `Hsp70` molecular chaperone level in `[0, 1]`."""
        return float(self._hsp70_level)

    @property
    def ct_max_effective_c(self) -> float:
        """Dynamic acute `CTmax` spreading-depolarization threshold (`38.8 C` unprimed -> `~41.2 C` primed)."""
        return float(38.8 + 2.4 * self._hsp70_level + 0.25 * max(0.0, self._ecdysone_20e - 0.12))

    @property
    def ct_min_effective_c(self) -> float:
        """Acute chill-coma onset `CTmin` threshold (`6.0 C`)."""
        return 6.0

    @property
    def endocrine_speedup(self) -> float:
        """Time-scaling multiplier for slow endocrine, immune, chill-coma, and Hsp70 assays."""
        return float(self._endocrine_speedup)

    @endocrine_speedup.setter
    def endocrine_speedup(self, value: float) -> None:
        self._endocrine_speedup = _clamp(float(value), 0.0, 1e6)

    @property
    def sex_peptide_level(self) -> float:
        """Seminal Sex Peptide (`SP`) titer in `[0, 1]` (`0.0` in males and virgin females)."""
        return float(self._sex_peptide_level)

    @property
    def egg_load(self) -> float:
        """Mature oocyte load in `[0, 1]` (`0.0` in male mode)."""
        return float(self._egg_load)

    @property
    def eggs_laid(self) -> int:
        """Cumulative integer count of deposited eggs (`0` in male mode)."""
        return int(round(self._eggs_laid))

    @property
    def oviposition_refractory_ms(self) -> float:
        """Post-oviposition retraction cooldown timer in ms."""
        return float(self._oviposition_refractory_ms)

    @property
    def spr_sag_silencing(self) -> float:
        """`SP -> SPR` (`G_i`) silencing of `SPSN -> SAG` in `[0, 1]` (`0` virgin, `~0.94` mated)."""
        return float(self._spr_sag_silencing)

    @property
    def sag_activity(self) -> float:
        """Active ascending `SAG` (`ANXXX150`) receptivity tone in `[0, 1]` (`1` virgin, `<0.1` mated)."""
        return _clamp(1.0 - self._spr_sag_silencing, 0.0, 1.0) if self.sex == "female" else 0.0

    @property
    def spsn_activity(self) -> float:
        """Uterine `SPSN` activity in `[0, 1]` suppressed by `SP -> SPR`."""
        if self.sex != "female":
            return 0.0
        return float(1.0 / (1.0 + (self._sex_peptide_level / 0.25) ** 2))

    @property
    def mating_count(self) -> int:
        return int(round(self._mating_count))

    @property
    def dh44_caloric_signal(self) -> float:
        """Post-ingestive `DH44` (`Glut1/K_ATP`) midgut D-glucose caloric nutrient signal in `[0, 1]`."""
        return float(self._dh44_activity)

    @property
    def _body_temp_c(self) -> float:
        """Backward-compatible scalar alias for canonical thoracic temperature."""
        return float(self._temp_thorax_c)

    @_body_temp_c.setter
    def _body_temp_c(self, value: float) -> None:
        v = float(value)
        self._temp_head_c = v
        self._temp_thorax_c = v
        self._temp_abdomen_c = v

    @property
    def body_temperature_c(self) -> float:
        """Live canonical ectotherm thoracic temperature (`C`) driving `MaleCNSEngine` $Q_{10}$ kinetics."""
        return float(self._temp_thorax_c)

    @property
    def temp_head_c(self) -> float:
        return float(self._temp_head_c)

    @property
    def temp_thorax_c(self) -> float:
        return float(self._temp_thorax_c)

    @property
    def temp_abdomen_c(self) -> float:
        return float(self._temp_abdomen_c)

    @property
    def temp_3_c(self) -> tuple[float, float, float]:
        return (float(self._temp_head_c), float(self._temp_thorax_c), float(self._temp_abdomen_c))

    @property
    def mean_body_temp_c(self) -> float:
        c_h, c_t, c_a = TAGMA_THERMAL_CAP_UJ_K
        return float((c_h * self._temp_head_c + c_t * self._temp_thorax_c + c_a * self._temp_abdomen_c) / (c_h + c_t + c_a))

    @property
    def trehalose_head_mM(self) -> float:
        return float(self._trehalose_head_mM)

    @property
    def trehalose_thorax_mM(self) -> float:
        return float(self._trehalose_thorax_mM)

    @property
    def trehalose_abdomen_mM(self) -> float:
        return float(self._trehalose_abdomen_mM)

    @property
    def trehalose_3_mM(self) -> tuple[float, float, float]:
        return (
            float(self._trehalose_head_mM),
            float(self._trehalose_thorax_mM),
            float(self._trehalose_abdomen_mM),
        )

    @property
    def glucose_3_mM(self) -> tuple[float, float, float]:
        return (
            float(self._glucose_head_mM),
            float(self._glucose_thorax_mM),
            float(self._glucose_abdomen_mM),
        )

    @property
    def tracheal_po2_kPa(self) -> float:
        return float(self._tracheal_po2_kPa)

    @property
    def tracheal_pco2_kPa(self) -> float:
        return float(self._tracheal_pco2_kPa)

    @property
    def tracheal_po2_3_kPa(self) -> tuple[float, float, float]:
        return (float(self._po2_head_kPa), float(self._po2_thorax_kPa), float(self._po2_abdomen_kPa))

    @property
    def tracheal_pco2_3_kPa(self) -> tuple[float, float, float]:
        return (float(self._pco2_head_kPa), float(self._pco2_thorax_kPa), float(self._pco2_abdomen_kPa))

    @property
    def spiracle_opening(self) -> float:
        return float(self._spiracle_open)

    @property
    def spiracle_open_thorax(self) -> float:
        return float(self._spiracle_open_thorax)

    @property
    def spiracle_open_abdomen(self) -> float:
        return float(self._spiracle_open_abdomen)

    @property
    def hemolymph_flow_nL_s(self) -> float:
        """Signed pulsatile dorsal-vessel volumetric flow rate `Q(t)` in `nL/s` (`+` antero, `-` retro)."""
        return float(self._hemolymph_flow_nL_s)

    @property
    def mating_drive(self) -> float:
        return float(self._mating_drive)

    @property
    def mating_refractory(self) -> float:
        """Post-ejaculatory `Crz`-triggered reproductive satiety/refractory state in `[0, 1]`."""
        return float(self._mating_refractory)

    @property
    def ccha2_hormone(self) -> float:
        """Fat-body & midgut enteroendocrine `CCHa2` caloric/amino-acid hormone in `[0, 1]`."""
        return float(self._ccha2_hormone)

    @property
    def asta_gut_hormone(self) -> float:
        """Enteroendocrine `AstA` post-ingestive nutrient satiety hormone in `[0, 1]`."""
        return float(self._asta_gut_hormone)

    @property
    def incretin_npf(self) -> float:
        """Midgut enteroendocrine incretin `NPF` sugar hormone in `[0, 1]`."""
        return float(self._incretin_npf)

    @property
    def heart_direction(self) -> int:
        """Dorsal-vessel pumping direction (`+1` anterograde toward head, `-1` retrograde toward abdomen)."""
        return 1 if self._heart_direction >= 0.0 else -1

    @property
    def cephalic_pressure_kPa(self) -> float:
        return float(self._cephalic_pressure_kPa)

    @property
    def abdominal_pressure_kPa(self) -> float:
        return float(self._abdominal_pressure_kPa)

    @property
    def circadian_clock_amplitude(self) -> float:
        """Molecular `PER/TIM` limit-cycle oscillation amplitude in `[0, 1]`."""
        return _clamp(abs(self._per_mrna - 0.5) + abs(self._per_tim_nuclear - 0.5), 0.0, 1.0)

    @property
    def circadian_orn_gain(self) -> float:
        """Circadian olfactory receptor gain (`~1.28` early-night ZT 17 peak, `~0.72` midday ZT 5 trough; Krishnan 1999)."""
        amp = min(1.0, self.circadian_clock_amplitude / 0.45)
        return float(1.0 + 0.28 * amp * math.cos(2.0 * math.pi * (self._circadian_hour - 17.0) / 24.0))

    @property
    def circadian_hour(self) -> float:
        """Continuous circadian Zeitgeber/subjective time in `[0.0, 24.0)` hours."""
        return float(self._circadian_hour)

    @property
    def circadian_speedup(self) -> float:
        """Multiplier on circadian clock progression (`1.0` = real-time, `> 1.0` = accelerated)."""
        return float(self._circadian_speedup)

    @circadian_speedup.setter
    def circadian_speedup(self, value: float) -> None:
        self._circadian_speedup = float(max(0.0, float(value)))

    @property
    def pdf_level(self) -> float:
        """Circadian `PDF` neuropeptide release from `s-LNv / l-LNv` in `[0.0, 1.0]`."""
        return float(self._pdf_level)

    @property
    def pdf_neuropeptide(self) -> float:
        """Alias for `pdf_level` (`s-LNv / l-LNv` Pigment Dispersing Factor release)."""
        return float(self._pdf_level)

    @property
    def circadian_sleep_drive(self) -> float:
        """Process C nighttime `DN1p -> ER5/ExR1/dFB` sleep-promotion drive in `[0.0, 1.0]`."""
        return float(self._dn1p_sleep_drive)

    @property
    def circadian_arousal_drive(self) -> float:
        """Bimodal crepuscular morning (`ZT 0`) & evening (`ZT 12`) locomotor arousal in `[0, 1]`."""
        return float(self._circadian_arousal_drive)

    @property
    def per_mrna(self) -> float:
        """Goodwin `per/tim` circadian mRNA transcript abundance in `[0.0, 1.0]`."""
        return float(self._per_mrna)

    @property
    def per_tim_protein(self) -> float:
        """Goodwin cytoplasmic `PER/TIM` heterodimer level in `[0.0, 1.0]`."""
        return float(self._per_tim_protein)

    @property
    def per_tim_nuclear(self) -> float:
        """Goodwin nuclear `PER/TIM` transcriptional repressor level in `[0.0, 1.0]`."""
        return float(self._per_tim_nuclear)

    @property
    def heart_rate_hz(self) -> float:
        """Dorsal-vessel cardiac pacemaker frequency in Hz (`~2.2-2.5` rest -> `~4.8` OA arousal)."""
        return float(self._heart_rate_hz)

    @property
    def hemolymph_pressure_kPa(self) -> float:
        """Pulsatile dorsal-vessel hemolymph hydraulic pressure in kPa (`0.4..1.1 kPa`)."""
        return float(self._hemolymph_pressure_kPa)

    @property
    def leg_hydraulic_tone(self) -> float:
        """Normalized hemolymph hydraulic extension support tone in `[0.0, 1.0]`."""
        p = self.params
        p_min = float(p["pressure_min_kPa"])
        p_span = max(1e-6, float(p["pressure_max_kPa"]) - p_min)
        return _clamp((self._hemolymph_pressure_kPa - p_min) / p_span, 0.0, 1.0)

    @property
    def m_peak_activity(self) -> float:
        """Morning (`s-LNv`, PDF) circadian pacemaker output in `[0, 1]`."""
        return float(self._s_lnv_drive)

    @property
    def e_peak_activity(self) -> float:
        """Evening (`LNd` / `5th-sLNv`, ITP/sNPF) circadian pacemaker output in `[0, 1]`."""
        return float(self._lnd_drive)

    @property
    def siesta_drive(self) -> float:
        """Emergent midday siesta sleep drive in `[0, 1]` scaling with photoperiod & warmth."""
        return float(self._siesta_drive)

    @property
    def amp_m(self) -> float:
        return float(self._amp_m)

    @property
    def amp_e(self) -> float:
        return float(self._amp_e)

    @property
    def theta_m_rad(self) -> float:
        return float(self._theta_m_rad)

    @property
    def theta_e_rad(self) -> float:
        return float(self._theta_e_rad)

    @property
    def itp_clock_drive(self) -> float:
        return float(self._itp_clock_drive)

    @property
    def photoperiod_mode(self) -> str:
        idx = int(round(self._photoperiod_mode_id))
        if 0 <= idx < len(_PHOTOPERIOD_MODES):
            return _PHOTOPERIOD_MODES[idx]
        return "manual"

    def set_photoperiod(
        self,
        light_on_h: float = 0.0,
        light_off_h: float = 12.0,
        mode: str = "LD",
    ) -> None:
        """Configure photoperiod regime (`"manual"`, `"LD"`, `"DD"`, `"LL"`) for dual M/E oscillators."""
        if mode not in _PHOTOPERIOD_MODE_TO_ID:
            raise ValueError(f"Unknown photoperiod_mode {mode!r}; expected one of {_PHOTOPERIOD_MODES}")
        self._light_on_h = float(light_on_h) % 24.0
        self._light_off_h = float(light_off_h) % 24.0
        self._photoperiod_mode_id = float(_PHOTOPERIOD_MODE_TO_ID[mode])
        if mode == "DD":
            self._light_fast_ema = 0.0
            self._light_ll_ema = 0.0
        elif mode == "LL":
            self._light_fast_ema = 1.0
            self._light_ll_ema = max(self._light_ll_ema, 0.5)

    def set_hunger(self, val: float) -> None:
        """Set internal hunger drive in `[0.0, 1.0]` and equilibrate visceral/endocrine state."""
        h = _clamp(float(val), 0.0, 1.0)
        e = 1.0 - h
        self._energy_reserve = e
        self._trehalose_head_mM = 60.0 * e
        self._trehalose_thorax_mM = 60.0 * e
        self._trehalose_abdomen_mM = 60.0 * e
        self._glucose_head_mM = 3.0 * e
        self._glucose_thorax_mM = 3.0 * e
        self._glucose_abdomen_mM = 3.0 * e
        # Coherent physical crop volume (`~300 nL` at h=0.45, `< 60 nL` starving, `> 520 nL` stuffed)
        crop_ref = float(self.params["crop_rest_nL"])
        self._crop_volume_nL = _clamp(
            crop_ref * (e / 0.55),
            0.0,
            float(self.params["crop_capacity_nL"]) * 0.90,
        )
        self._crop_sugar_nL = 0.75 * self._crop_volume_nL
        self._crop_calorie_nL = self._crop_sugar_nL
        self._crop_protein_nL = 0.0
        self._equilibrate_endocrine()

    def immune_challenge(
        self,
        pathogen_load: float,
        kind: str = "gram_pos",
    ) -> dict[str, float]:
        """Inject a Gram-positive (Toll -> Dif -> Drosomycin) or Gram-negative (IMD -> Relish -> Diptericin) challenge."""
        if kind not in ("gram_pos", "gram_neg"):
            raise ValueError(f"Unknown immune challenge kind {kind!r}; expected 'gram_pos' or 'gram_neg'")
        load = max(0.0, float(pathogen_load))
        if kind == "gram_pos":
            self._pathogen_gpos = _clamp(self._pathogen_gpos + load, 0.0, 10.0)
        else:
            self._pathogen_gneg = _clamp(self._pathogen_gneg + load, 0.0, 10.0)
        return {
            "pathogen_gpos": float(self._pathogen_gpos),
            "pathogen_gneg": float(self._pathogen_gneg),
            "toll_dif": float(self._toll_dif),
            "imd_relish": float(self._imd_relish),
            "nemuri_level": float(self._nemuri_level),
            "upd3_cytokine": float(self._upd3_cytokine),
        }

    def set_adult_age_days(self, days: float, *, equilibrate_jh: bool = True) -> float:
        """Set post-eclosion adult age in days (`0..120`) and optionally equilibrate Corpora Allata `JH`."""
        self._adult_age_days = _clamp(float(days), 0.0, 120.0)
        if equilibrate_jh:
            self._jh_hormone = self._compute_jh_target()
        return float(self._jh_hormone)

    def set_social_experience(self, level: float, *, equilibrate_jh: bool = True) -> float:
        """Set social-housing experience in `[0, 1]` and optionally equilibrate Corpora Allata `JH`."""
        self._social_experience = _clamp(float(level), 0.0, 1.0)
        if equilibrate_jh:
            self._jh_hormone = self._compute_jh_target()
        return float(self._jh_hormone)

    def infuse_jh(self, amount: float, *, replace: bool = False) -> float:
        """Exogenous Juvenile Hormone (e.g., methoprene) infusion in `[0.05, 1.0]`."""
        val = float(amount)
        self._jh_hormone = _clamp(val if replace else self._jh_hormone + val, 0.05, 1.0)
        return float(self._jh_hormone)

    def trigger_ecdysone_pulse(self, amount: float = 0.50) -> float:
        """Trigger an acute adult `20E` (20-hydroxyecdysone) pulse boosting MB `DopEcR`/`EcR` LTM."""
        self._ecdysone_20e = _clamp(self._ecdysone_20e + max(0.0, float(amount)), 0.05, 1.0)
        return float(self._ecdysone_20e)

    def infuse_ecdysone_20e(self, amount: float, *, replace: bool = False) -> float:
        """Set or infuse adult `20E` titer in `[0.05, 1.0]`."""
        val = float(amount)
        self._ecdysone_20e = _clamp(val if replace else self._ecdysone_20e + val, 0.05, 1.0)
        return float(self._ecdysone_20e)

    def deliver_sex_peptide(self, amount: float = 1.0, *, replace: bool = False) -> float:
        """Deliver male seminal Sex Peptide (`SP -> SPR -> SAG` post-mating switch) in female mode."""
        if self.sex != "female":
            raise ValueError("deliver_sex_peptide() is only valid in female mode (sex='female')")
        prev_sp = self._sex_peptide_level
        val = float(amount)
        self._sex_peptide_level = _clamp(val if replace else self._sex_peptide_level + val, 0.0, 1.0)
        if val > 0.0 and (not replace or prev_sp < 0.30 <= self._sex_peptide_level):
            self._mating_count += 1.0
        return float(self._sex_peptide_level)

    def set_egg_load(self, egg_load: float) -> float:
        """Set mature female oocyte load in `[0, 1]`."""
        if self.sex != "female":
            raise ValueError("set_egg_load() is only valid in female mode (sex='female')")
        self._egg_load = _clamp(float(egg_load), 0.0, 1.0)
        return float(self._egg_load)

    def record_egg_laid(self) -> int:
        """Record one completed female oviposition event (decrements `egg_load` & starts 400 ms cooldown)."""
        if self.sex != "female":
            return 0
        self._eggs_laid += 1.0
        self._egg_load = max(0.0, self._egg_load - 0.08)
        self._oviposition_refractory_ms = 400.0
        return int(round(self._eggs_laid))

    def record_oviposition_event(self) -> int:
        """Alias for `record_egg_laid()`."""
        return self.record_egg_laid()

    def set_thirst(self, val: float) -> None:
        """Set internal osmotic thirst drive in `[0.0, 1.0]`."""
        th = _clamp(float(val), 0.0, 1.0)
        p = self.params
        self._osmolality_mOsm = float(p["osmolality_isotonic_mOsm"]) + (
            float(p["osmolality_thirst_span_mOsm"]) * th
        )
        self._update_pressure()

    def set_circadian_hour(self, zt_h: float) -> None:
        """Set circadian Zeitgeber hour in `[0.0, 24.0)` and align dual M/E & molecular clock state."""
        period = float(self.params["circadian_period_h"])
        zt = float(zt_h) % period
        two_pi = 2.0 * math.pi
        self._circadian_hour = zt
        self._zt_external_h = zt
        self._theta_m_rad = ((two_pi / period) * (zt - self._light_on_h)) % two_pi
        self._theta_e_rad = ((two_pi / period) * (zt - self._light_off_h)) % two_pi
        self._amp_m = 1.0
        self._amp_e = 1.0
        # Infer photoperiod lighting for equilibrium (`ZT 0..12` day at default 0..12)
        if self._light_on_h < self._light_off_h:
            is_day = self._light_on_h <= zt < self._light_off_h
        elif self._light_on_h > self._light_off_h:
            is_day = zt >= self._light_on_h or zt < self._light_off_h
        else:
            is_day = False
        canon_light = 0.8 if is_day else 0.0
        self._light_fast_ema = canon_light
        self._light_ll_ema = 0.5
        self._equilibrate_circadian(light_level=canon_light)

    def summary_metrics(self) -> dict[str, float]:
        """Return complete scalar telemetry snapshot of visceral, endocrine, circadian & cardiac state."""
        return {
            "crop_volume_nL": float(self._crop_volume_nL),
            "crop_sugar_nL": float(self._crop_sugar_nL),
            "crop_stretch": float(self._compute_crop_stretch()),
            "energy_reserve": float(self._energy_reserve),
            "hunger_drive": float(self.hunger_drive),
            "osmolality_mOsm": float(self._osmolality_mOsm),
            "thirst_drive": float(self.thirst_drive),
            "insulin_dilp": float(self._insulin_dilp),
            "akh_hormone": float(self._akh_hormone),
            "dnpf_level": float(self._dnpf_level),
            "snpf_level": float(self._snpf_level),
            "reward_motivation_gain": float(self.reward_motivation_gain),
            "water_motivation_gain": float(self.water_motivation_gain),
            "circadian_hour": float(self._circadian_hour),
            "per_mrna": float(self._per_mrna),
            "per_tim_protein": float(self._per_tim_protein),
            "per_tim_nuclear": float(self._per_tim_nuclear),
            "pdf_level": float(self._pdf_level),
            "s_lnv_drive": float(self._s_lnv_drive),
            "lnd_drive": float(self._lnd_drive),
            "dn1p_sleep_drive": float(self._dn1p_sleep_drive),
            "circadian_sleep_drive": float(self._dn1p_sleep_drive),
            "circadian_arousal_drive": float(self._circadian_arousal_drive),
            "heart_rate_hz": float(self._heart_rate_hz),
            "hemolymph_pressure_kPa": float(self._hemolymph_pressure_kPa),
            "leg_hydraulic_tone": float(self.leg_hydraulic_tone),
            "mn9_rate_hz": float(self._mn9_rate_hz),
            "ens_rate_hz": float(self._ens_rate_hz),
            "ipc_rate_hz": float(self._ipc_rate_hz),
            "s_lnv_rate_hz": float(self._s_lnv_rate_hz),
            "dn1p_rate_hz": float(self._dn1p_rate_hz),
            "oa_drive": float(self._oa_drive),
            "temp_head_c": float(self._temp_head_c),
            "temp_thorax_c": float(self._temp_thorax_c),
            "temp_abdomen_c": float(self._temp_abdomen_c),
            "trehalose_head_mM": float(self._trehalose_head_mM),
            "trehalose_thorax_mM": float(self._trehalose_thorax_mM),
            "trehalose_abdomen_mM": float(self._trehalose_abdomen_mM),
            "hemolymph_flow_nL_s": float(self._hemolymph_flow_nL_s),
            "spiracle_open_thorax": float(self._spiracle_open_thorax),
            "spiracle_open_abdomen": float(self._spiracle_open_abdomen),
            "m_peak_activity": float(self._s_lnv_drive),
            "e_peak_activity": float(self._lnd_drive),
            "siesta_drive": float(self._siesta_drive),
            "amp_m": float(self._amp_m),
            "amp_e": float(self._amp_e),
            "cibarial_pump_hz": float(self._cib_pump_hz),
            "cibarial_phase_rad": float(self._cib_phase_rad),
            "sez_mn11_drive": float(self._sez_mn11_drive),
            "sez_mn12_drive": float(self._sez_mn12_drive),
            "sez_in1_drive": float(self._in1_persist_drive),
            "hugin_satiety_shutoff": float(self._satiety_shutoff),
            "sugar_hunger_drive": float(self.sugar_hunger_drive),
            "protein_hunger_drive": float(self.protein_hunger_drive),
            "macronutrient_preference_index": float(self.macronutrient_preference_index),
            "ee_dh31": float(self._ee_dh31),
            "ee_tk": float(self._ee_tk),
            "ee_astc": float(self._ee_astc),
            "nemuri_level": float(self._nemuri_level),
            "upd3_cytokine": float(self._upd3_cytokine),
            "jh_hormone": float(self._jh_hormone),
            "jh_or47b_gain": float(self.jh_or47b_gain),
            "ecdysone_20e": float(self._ecdysone_20e),
            "hemolymph_k_mM": float(self._hemolymph_k_mM),
            "chill_coma_state": float(self._chill_coma_state),
            "hsp70_level": float(self._hsp70_level),
            "ct_max_effective_c": float(self.ct_max_effective_c),
        }

    # -----------------------------------------------------------------------
    # Reset & 1.0 ms Closed-Loop Biophysical Stepper
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def reset_state(self) -> None:
        """Reset all visceral, endocrine, circadian, and cardiac states to initial values."""
        p = self.params
        self._circadian_speedup = self._initial_circadian_speedup
        self._mn9_rate_hz = 0.0
        self._ens_rate_hz = 0.0
        self._ipc_rate_hz = 0.0
        self._npf_rate_hz = 0.0
        self._crz_rate_hz = 0.0
        self._oa_rate_hz = 0.0
        self._s_lnv_rate_hz = 0.0
        self._dn1p_rate_hz = 0.0
        self._hbeyelet_rate_hz = 0.0
        self._loco_rate_hz = 0.0
        self._oa_drive = 0.0
        self._cib_rate_hz = 0.0
        self._midgut_hexose = 0.0
        self._dh44_activity = 0.0
        self._protein_aa_reserve = 0.65
        self._salt_na_reserve = 0.65
        self._temp_head_c = 23.0
        self._temp_thorax_c = 23.0
        self._temp_abdomen_c = 23.0
        self._tracheal_po2_kPa = 18.0
        self._tracheal_pco2_kPa = 2.5
        self._po2_head_kPa = 18.0
        self._po2_thorax_kPa = 18.0
        self._po2_abdomen_kPa = 18.0
        self._pco2_head_kPa = 2.5
        self._pco2_thorax_kPa = 2.5
        self._pco2_abdomen_kPa = 2.5
        self._spiracle_open = 0.06
        self._spiracle_open_thorax = 0.06
        self._spiracle_open_abdomen = 0.06
        self._dgc_burst_flag = 0.0
        self._hindgut_fill = 0.15
        self._mating_drive = 0.35
        self._swallowing_gate = 0.0
        self._mating_refractory = 0.0
        self._ccha2_hormone = 0.25
        self._asta_gut_hormone = 0.14
        self._incretin_npf = 0.0
        self._heart_direction = 1.0
        self._heart_bout_s = 0.0
        self._light_on_h = 0.0
        self._light_off_h = 12.0
        self._photoperiod_mode_id = 0.0
        self._amp_m = 1.0
        self._amp_e = 1.0
        self._light_fast_ema = 0.5
        self._light_ll_ema = 0.5
        self._siesta_drive = 0.0
        self._itp_clock_drive = 0.0
        self._cib_vol_nL = 0.0
        self._cib_phase_state = 0.0
        self._cib_pump_hz = 0.0
        self._cib_phase_rad = 0.0
        self._mn11_rate_hz = 0.0
        self._mn12_rate_hz = 0.0
        self._fdg_rate_hz = 0.0
        self._in1_rate_hz = 0.0
        self._in1_persist_drive = 0.0
        self._hugin_rate_hz = 0.0
        self._satiety_shutoff = 0.0
        self._cib_phase_timer_ms = 0.0
        self._sez_mn11_drive = 0.0
        self._sez_mn12_drive = 0.0
        self._crop_protein_nL = 0.0
        self._midgut_aa = 0.0
        self._ee_dh31 = 0.0
        self._ee_tk = 0.0
        self._pathogen_gpos = 0.0
        self._pathogen_gneg = 0.0
        self._toll_dif = 0.0
        self._imd_relish = 0.0
        self._amp_drosomycin = 0.0
        self._amp_diptericin = 0.0
        self._nemuri_level = 0.0
        self._upd3_cytokine = 0.0
        self._adult_age_days = 5.0
        self._social_experience = 0.50
        self._ecdysone_20e = 0.12
        self._hemolymph_k_mM = 15.0
        self._cold_exposure_s = 0.0
        self._chill_coma_state = 0.0
        self._hsp70_level = 0.0
        self._endocrine_speedup = 1.0
        self._sex_peptide_level = 0.0
        self._egg_load = 0.65 if self.sex == "female" else 0.0
        self._eggs_laid = 0.0
        self._oviposition_refractory_ms = 0.0
        self._spr_sag_silencing = 0.0
        self._mating_count = 0.0

        self.set_hunger(self._initial_hunger)
        self._jh_hormone = self._compute_jh_target()
        if self.sex == "female":
            self._mating_drive = 1.0
        self.set_thirst(self._initial_thirst)
        self.set_circadian_hour(self._initial_zt_hour)

        self._heart_rate_hz = float(p["hr_rest_hz"])
        self._cardiac_phase_rad = 0.0
        self._update_pressure()
        self._sim_time_ms = 0.0
        self._cached_neural_batch = None
        self._cached_has_peptides = False

    @torch.no_grad()
    def _read_neural_activity_batch(
        self,
        eng: MaleCNSEngine,
        peptides: Any = None,
    ) -> list[float]:
        """Single-transfer vectorized readout of all monitored populations, OA pools & Crz occupancy."""
        sp = eng.last_spikes
        gr = eng.graded_release
        z = self._zero_t

        def _mean(idx: torch.Tensor) -> torch.Tensor:
            return sp.index_select(0, idx).mean() if idx.numel() > 0 else z

        def _mean_any(idx: torch.Tensor) -> torch.Tensor:
            if idx.numel() == 0:
                return z
            return (sp.index_select(0, idx) + gr.index_select(0, idx)).mean()

        if peptides is not None and hasattr(peptides, "r_occ"):
            crz_occ_t = peptides.r_occ[10].to(device=z.device, dtype=z.dtype)
            hugin_occ_t = peptides.r_occ[31].to(device=z.device, dtype=z.dtype)
        else:
            crz_occ_t = z
            hugin_occ_t = z

        packed = torch.stack(
            (
                sp.mean(),
                _mean(self.mn9_indices),
                _mean(self.ens_indices),
                _mean(self.ipc_indices),
                _mean(self.npf_indices),
                _mean(self.crz_indices),
                _mean(self.oa_indices),
                _mean(self._lnv_all_indices),
                _mean(self.dn1p_indices),
                _mean_any(self.hbeyelet_indices),
                _mean(self._motor_all_indices),
                eng.c_oa_vuma1.squeeze(0),
                eng.c_oa_optic.squeeze(0),
                _mean(self.cibarial_mn_indices),
                _mean(self.dh44_indices),
                _mean(self.pcd_indices),
                crz_occ_t,
                _mean(self.mn11_empty_indices),
                _mean(self.mn12_fill_indices),
                _mean(self.fdg_indices),
                _mean(self.in1_indices),
                _mean(self.hugin_all_indices),
                hugin_occ_t,
            )
        )
        return [float(x) for x in packed.detach().cpu().tolist()]

    @torch.no_grad()
    def step_1ms(
        self,
        engine: MaleCNSEngine | None = None,
        *,
        sugar_input: float = 0.0,
        water_input: float = 0.0,
        caloric_density: float | None = None,
        amino_acid_input: float = 0.0,
        protein_ingest: float = 0.0,
        salt_mM_input: float = 0.0,
        bitter_input: float = 0.0,
        food_hardness: float = 0.20,
        muscle_power_uW: float = 0.0,
        flight_power_uW: float | None = None,
        leg_power_uW: float | None = None,
        ambient_temp_c: float = 23.0,
        humidity_rel: float = 0.55,
        light_level: float = 0.5,
        is_sleeping: bool = False,
        pes_active: bool = False,
        sleep_pressure: float = 0.0,
        conspecific_density: float | None = None,
        courtship_rejection: float = 0.0,
        pharm_oa_bath: float | None = None,
        force_ingest: bool = False,
        peptides: Any = None,
        return_metrics: bool = True,
        sync_interval_ms: int = 1,
    ) -> dict[str, float]:
        """Advance 3-compartment hemolymph/thermal/gas, SEZ CPG, EE/immune/JH/20E/thermal, clock & heart by 1 ms."""
        eng = self._engine if engine is None else engine
        p = self.params
        dt_ms = self.dt_ms
        dt_s = self.dt_s
        inv_dt_s = 1000.0 / dt_ms
        q_r = self._q_rate
        one_minus_q_r = 1.0 - q_r

        sugar_in = _clamp(float(sugar_input), 0.0, 1.0)
        water_in = _clamp(float(water_input), 0.0, 1.0)
        light_in = _clamp(float(light_level), 0.0, 1.0)
        prot_in = _clamp(max(float(amino_acid_input), float(protein_ingest)), 0.0, 1.0)

        # Single-transfer readout of live neural spikes, OA pools & peptide GPCR occupancies
        has_pep = peptides is not None and hasattr(peptides, "r_occ")
        step_idx = int(round(self._sim_time_ms / max(dt_ms, 1e-6)))
        if (
            sync_interval_ms <= 1
            or self._cached_neural_batch is None
            or (has_pep != self._cached_has_peptides)
            or (step_idx % int(sync_interval_ms)) == 0
        ):
            self._cached_neural_batch = self._read_neural_activity_batch(eng, peptides=peptides)
            self._cached_has_peptides = has_pep
        batch = self._cached_neural_batch
        (
            mean_cns_sp,
            mn9_sp,
            ens_sp,
            ipc_sp,
            npf_sp,
            crz_sp,
            oa_sp,
            lnv_sp,
            dn1p_sp,
            hb_sp,
            motor_sp,
            c_oa_vuma1,
            c_oa_optic,
            cib_sp,
            dh44_sp,
            pcd_sp,
        ) = batch[:16]
        pep_crz_occ = float(batch[16]) if len(batch) >= 17 else 0.0
        mn11_sp = float(batch[17]) if len(batch) >= 18 else cib_sp
        mn12_sp = float(batch[18]) if len(batch) >= 19 else cib_sp
        fdg_sp = float(batch[19]) if len(batch) >= 20 else 0.0
        in1_sp = float(batch[20]) if len(batch) >= 21 else 0.0
        hugin_sp = float(batch[21]) if len(batch) >= 22 else 0.0
        pep_hugin_occ = float(batch[22]) if len(batch) >= 23 else 0.0

        # Resolve thoracic IFM flight vs leg power inputs (backward-compatible with scalar muscle_power_uW)
        if flight_power_uW is None and leg_power_uW is None:
            p_flight = max(0.0, float(muscle_power_uW))
            p_leg = 0.0
            p_musc = p_flight
        else:
            p_flight = max(0.0, float(0.0 if flight_power_uW is None else flight_power_uW))
            p_leg = max(0.0, float(0.0 if leg_power_uW is None else leg_power_uW))
            p_musc = max(max(0.0, float(muscle_power_uW)), p_flight + p_leg)
        u_flight = _clamp(p_flight / 24.0, 0.0, 1.5)
        q_flow = self._compute_hemolymph_flow_nL_s()
        self._hemolymph_flow_nL_s = q_flow
        q_mix = 0.5 + 1.5 * u_flight
        endo_speed = max(1.0, float(self._endocrine_speedup))
        dt_th_s = dt_s * endo_speed
        dt_h_imm = dt_th_s / 3600.0

        # -------------------------------------------------------------------
        # 0. Exact Energy-Conserving 3-Compartment (H/T/A) Thermal Advection
        # -------------------------------------------------------------------
        t_amb = _clamp(float(ambient_temp_c), -2.0, 48.0)
        t_h, t_t, t_a = self._temp_head_c, self._temp_thorax_c, self._temp_abdomen_c
        q_th_h, q_th_t, q_th_a = advect_3comp_thermal_flux(t_h, t_t, t_a, q_flow)

        p_h_uw = 6.0 + 40.0 * mean_cns_sp
        p_t_uw = min(
            1100.0,
            12.0 + 34.0 * p_flight + 16.0 * p_leg + 320.0 * _clamp(self._loco_rate_hz / 40.0, 0.0, 1.5),
        )
        p_a_uw = 8.0

        g_air_h = TAGMA_G_AIR0_UW_K[0] * (1.0 + TAGMA_CONV_COEFF[0] * u_flight)
        g_air_t = TAGMA_G_AIR0_UW_K[1] * (1.0 + TAGMA_CONV_COEFF[1] * u_flight)
        g_air_a = TAGMA_G_AIR0_UW_K[2] * (1.0 + TAGMA_CONV_COEFF[2] * u_flight)

        c_h, c_t, c_a = TAGMA_THERMAL_CAP_UJ_K
        dt_h_c = (p_h_uw + q_th_h + _G_CUTICLE_HT_UW_K * (t_t - t_h) - g_air_h * (t_h - t_amb)) / c_h
        dt_t_c = (
            p_t_uw
            + q_th_t
            + _G_CUTICLE_HT_UW_K * (t_h - t_t)
            + _G_CUTICLE_TA_UW_K * (t_a - t_t)
            - g_air_t * (t_t - t_amb)
        ) / c_t
        dt_a_c = (p_a_uw + q_th_a + _G_CUTICLE_TA_UW_K * (t_t - t_a) - g_air_a * (t_a - t_amb)) / c_a

        new_th = _clamp(t_h + dt_h_c * dt_s, -2.0, 50.0)
        new_tt = _clamp(t_t + dt_t_c * dt_s, -2.0, 50.0)
        new_ta = _clamp(t_a + dt_a_c * dt_s, -2.0, 50.0)
        # During accelerated thermal/endocrine assays (endocrine_speedup > 1), equilibrate resting body T cleanly
        if endo_speed > 1.0 and p_flight == 0.0 and p_leg == 0.0:
            alpha_th = 1.0 - math.exp(-max(0.0, dt_th_s - dt_s) / 4.5)
            new_th = _clamp(new_th + alpha_th * (t_amb - new_th), -2.0, 50.0)
            new_tt = _clamp(new_tt + alpha_th * (t_amb - new_tt), -2.0, 50.0)
            new_ta = _clamp(new_ta + alpha_th * (t_amb - new_ta), -2.0, 50.0)
        self._temp_head_c = new_th
        self._temp_thorax_c = new_tt
        self._temp_abdomen_c = new_ta

        if hasattr(eng, "set_body_temperature_c") and abs(self._temp_thorax_c - float(getattr(eng, "body_temp_c", 23.0))) > 0.03:
            eng.set_body_temperature_c(self._temp_thorax_c)
        q10_metab = 2.15 ** ((self._temp_thorax_c - 23.0) / 10.0)

        # 0b. Chill-Coma [K+]_h Hyperkalemia, Duration-Dependent CCRT & Hsp70 Thermotolerance Priming
        t_cold = min(self._temp_head_c, self._temp_thorax_c, self._temp_abdomen_c)
        g_cold = 0.0 if t_cold > 14.0 else 1.0 / (1.0 + math.exp((t_cold - 6.5) / 0.75))
        if (
            g_cold > 0.0
            or self._cold_exposure_s > 0.0
            or self._hemolymph_k_mM != 15.0
            or self._chill_coma_state > 0.0
        ):
            if g_cold > 0.10:
                self._cold_exposure_s = min(14400.0, self._cold_exposure_s + g_cold * dt_th_s)
            else:
                self._cold_exposure_s *= math.exp(-dt_th_s / 1800.0)
                if self._cold_exposure_s < 1e-6:
                    self._cold_exposure_s = 0.0
            tau_k_rec = (180.0 + 0.30 * self._cold_exposure_s) / max(0.15, q10_metab)
            r_leak = (g_cold / 900.0) * (1.0 + 0.60 * max(0.0, 6.5 - t_cold) / 6.5)
            r_clr = (1.0 - g_cold) / tau_k_rec
            r_tot = r_leak + r_clr
            k_eq = (46.0 * r_leak + 15.0 * r_clr) / max(r_tot, 1e-12)
            self._hemolymph_k_mM = _clamp(
                k_eq + (self._hemolymph_k_mM - k_eq) * math.exp(-r_tot * dt_th_s),
                10.0,
                58.0,
            )
            if abs(self._hemolymph_k_mM - 15.0) < 1e-6 and g_cold == 0.0:
                self._hemolymph_k_mM = 15.0

            dt_coma_s = dt_s * min(endo_speed, 50.0)
            if self._temp_head_c <= 6.0 or self._hemolymph_k_mM >= 26.0:
                q_c = math.exp(-dt_coma_s / 0.8)
                self._chill_coma_state = _clamp(1.0 + (self._chill_coma_state - 1.0) * q_c, 0.0, 1.0)
            elif self._temp_head_c > 8.0 and self._hemolymph_k_mM < 19.5:
                q_c = math.exp(-dt_coma_s / 1.5)
                self._chill_coma_state = _clamp(self._chill_coma_state * q_c, 0.0, 1.0)
                if self._chill_coma_state < 1e-5:
                    self._chill_coma_state = 0.0
        if hasattr(eng, "chill_coma_paralysis"):
            eng.chill_coma_paralysis = float(self._chill_coma_state)

        # Sublethal heat-shock Hsp70 priming (36-37 C -> shifts acute CTmax +1.9..+2.4 C)
        if self._temp_thorax_c >= 30.0 or self._hsp70_level > 0.0:
            u_hsp = (
                1.0 / (1.0 + math.exp(-(self._temp_thorax_c - 34.8) / 0.55))
            ) * (
                1.0 / (1.0 + math.exp(-(39.2 - self._temp_thorax_c) / 0.65))
            )
            r_hsp_on = u_hsp / 900.0
            r_hsp_off = 1.0 / 14400.0
            r_hsp_tot = r_hsp_on + r_hsp_off
            hsp_eq = r_hsp_on / r_hsp_tot
            self._hsp70_level = _clamp(
                hsp_eq + (self._hsp70_level - hsp_eq) * math.exp(-r_hsp_tot * dt_th_s),
                0.0,
                1.0,
            )
            if self._hsp70_level < 1e-6 and u_hsp < 1e-4:
                self._hsp70_level = 0.0

        # 0c. Toll / IMD Innate Immune Axis, Nemuri Sickness Sleep & Upd3/JAK-STAT Immunometabolism
        sp_in = _clamp(float(sleep_pressure), 0.0, 1.0)
        if (
            self._pathogen_gpos > 0.0
            or self._pathogen_gneg > 0.0
            or self._toll_dif > 0.0
            or self._imd_relish > 0.0
            or self._amp_drosomycin > 0.0
            or self._amp_diptericin > 0.0
            or self._nemuri_level > 0.0
            or self._upd3_cytokine > 0.0
            or sp_in > 0.62
        ):
            m_slp = 1.45 if is_sleeping else 1.00
            k_clr_pos = m_slp * (0.04 + 0.85 * self._amp_drosomycin + 0.35 * self._nemuri_level)
            k_clr_neg = m_slp * (0.04 + 0.95 * self._amp_diptericin + 0.35 * self._nemuri_level)
            if self._pathogen_gpos > 0.0:
                g_pos = 0.14 * (1.0 - self._pathogen_gpos / 10.0) - k_clr_pos
                self._pathogen_gpos = _clamp(self._pathogen_gpos * math.exp(g_pos * dt_h_imm), 0.0, 10.0)
                if self._pathogen_gpos < 1e-5:
                    self._pathogen_gpos = 0.0
            if self._pathogen_gneg > 0.0:
                g_neg = 0.22 * (1.0 - self._pathogen_gneg / 10.0) - k_clr_neg
                self._pathogen_gneg = _clamp(self._pathogen_gneg * math.exp(g_neg * dt_h_imm), 0.0, 10.0)
                if self._pathogen_gneg < 1e-5:
                    self._pathogen_gneg = 0.0

            p_pos = self._pathogen_gpos
            p_neg = self._pathogen_gneg
            s_toll = (p_pos + 0.03 * p_neg) / (0.45 + p_pos + 0.03 * p_neg) if (p_pos + p_neg) > 0.0 else 0.0
            s_imd = (p_neg + 0.03 * p_pos) / (0.40 + p_neg + 0.03 * p_pos) if (p_pos + p_neg) > 0.0 else 0.0
            tau_dif = 2.5 if s_toll > self._toll_dif else 8.0
            tau_rel = 1.2 if s_imd > self._imd_relish else 6.0
            self._toll_dif = _clamp(s_toll + (self._toll_dif - s_toll) * math.exp(-dt_h_imm / tau_dif), 0.0, 1.0)
            self._imd_relish = _clamp(s_imd + (self._imd_relish - s_imd) * math.exp(-dt_h_imm / tau_rel), 0.0, 1.0)

            e_alloc = _clamp(0.25 + 0.75 * (self._energy_reserve + 0.35 * self._upd3_cytokine), 0.25, 1.0)
            dif_15 = self._toll_dif ** 1.5
            rel_15 = self._imd_relish ** 1.5
            k_amp_15 = 0.28 ** 1.5
            drs_tgt = e_alloc * (dif_15 / (k_amp_15 + dif_15)) if dif_15 > 0.0 else 0.0
            dpt_tgt = e_alloc * (rel_15 / (k_amp_15 + rel_15)) if rel_15 > 0.0 else 0.0
            tau_drs = 5.5 if drs_tgt > self._amp_drosomycin else 32.0
            tau_dpt = 2.5 if dpt_tgt > self._amp_diptericin else 18.0
            self._amp_drosomycin = _clamp(
                drs_tgt + (self._amp_drosomycin - drs_tgt) * math.exp(-dt_h_imm / tau_drs), 0.0, 1.0
            )
            self._amp_diptericin = _clamp(
                dpt_tgt + (self._amp_diptericin - dpt_tgt) * math.exp(-dt_h_imm / tau_dpt), 0.0, 1.0
            )

            nf_max = max(self._toll_dif, self._imd_relish)
            nf_min = min(self._toll_dif, self._imd_relish)
            nur_tgt = _clamp(
                0.85 * nf_max + 0.25 * nf_min + 0.55 * (max(0.0, sp_in - 0.62) / 0.38),
                0.0,
                1.0,
            )
            tau_nur = 2.0 if nur_tgt > self._nemuri_level else (6.0 if is_sleeping else 10.0)
            self._nemuri_level = _clamp(
                nur_tgt + (self._nemuri_level - nur_tgt) * math.exp(-dt_h_imm / tau_nur), 0.0, 1.0
            )

            upd3_tgt = _clamp(
                0.75 * nf_max + 0.35 * ((p_pos + p_neg) / (1.0 + p_pos + p_neg)),
                0.0,
                1.0,
            )
            tau_upd3 = 1.5 if upd3_tgt > self._upd3_cytokine else 10.0
            self._upd3_cytokine = _clamp(
                upd3_tgt + (self._upd3_cytokine - upd3_tgt) * math.exp(-dt_h_imm / tau_upd3), 0.0, 1.0
            )

        # Update population firing-rate EMAs (Hz)
        self._mn9_rate_hz = q_r * self._mn9_rate_hz + one_minus_q_r * (mn9_sp * inv_dt_s)
        self._cib_rate_hz = q_r * self._cib_rate_hz + one_minus_q_r * (cib_sp * inv_dt_s)
        self._mn11_rate_hz = q_r * self._mn11_rate_hz + one_minus_q_r * (mn11_sp * inv_dt_s)
        self._mn12_rate_hz = q_r * self._mn12_rate_hz + one_minus_q_r * (mn12_sp * inv_dt_s)
        self._fdg_rate_hz = q_r * self._fdg_rate_hz + one_minus_q_r * (fdg_sp * inv_dt_s)
        self._in1_rate_hz = q_r * self._in1_rate_hz + one_minus_q_r * (in1_sp * inv_dt_s)
        self._hugin_rate_hz = q_r * self._hugin_rate_hz + one_minus_q_r * (hugin_sp * inv_dt_s)
        self._ens_rate_hz = q_r * self._ens_rate_hz + one_minus_q_r * (ens_sp * inv_dt_s)
        self._ipc_rate_hz = q_r * self._ipc_rate_hz + one_minus_q_r * (ipc_sp * inv_dt_s)
        self._npf_rate_hz = q_r * self._npf_rate_hz + one_minus_q_r * (npf_sp * inv_dt_s)
        self._crz_rate_hz = q_r * self._crz_rate_hz + one_minus_q_r * (crz_sp * inv_dt_s)
        self._oa_rate_hz = q_r * self._oa_rate_hz + one_minus_q_r * (oa_sp * inv_dt_s)
        self._s_lnv_rate_hz = q_r * self._s_lnv_rate_hz + one_minus_q_r * (lnv_sp * inv_dt_s)
        self._dn1p_rate_hz = q_r * self._dn1p_rate_hz + one_minus_q_r * (dn1p_sp * inv_dt_s)
        self._hbeyelet_rate_hz = q_r * self._hbeyelet_rate_hz + one_minus_q_r * (hb_sp * 220.0)
        self._loco_rate_hz = q_r * self._loco_rate_hz + one_minus_q_r * (motor_sp * inv_dt_s)

        # -------------------------------------------------------------------
        # 1. SEZ ~6 Hz Anti-Phase Cibarial Half-Center CPG, IN1/Fdg & Piezo/Hugin Satiety Shutoff
        # -------------------------------------------------------------------
        g_exc_slots = [0.0] * 35
        g_inh_slots = [0.0] * 9
        any_exc = False
        any_inh = False
        crop_cap = float(p["crop_capacity_nL"])
        room_frac = _clamp((crop_cap - self._crop_volume_nL) / 150.0, 0.0, 1.0)
        crop_stretch_pre = self._compute_crop_stretch()

        # Dual Piezo/ENS + Hugin (CAP2b_PK) + dILP crop-stretch satiety shutoff
        hugin_norm = max(pep_hugin_occ, _clamp(self._hugin_rate_hz / 30.0, 0.0, 1.0))
        satiety_shutoff = _clamp(
            0.85 * crop_stretch_pre
            + 0.40 * hugin_norm * (0.25 + 0.75 * crop_stretch_pre)
            + 0.25 * max(0.0, self._insulin_dilp - 0.45) / 0.55,
            0.0,
            1.0,
        )
        self._satiety_shutoff = satiety_shutoff

        # Gustatory-cibarial motor reflex when palatable nutrient contacts labellum (vetoed by bitter, hardness, Upd3 & satiety!)
        bitter_veto = _clamp(1.0 - 1.35 * max(0.0, float(bitter_input)), 0.0, 1.0)
        hard_veto = _clamp(1.0 - 0.85 * max(0.0, float(food_hardness) - 0.55) / 0.45, 0.15, 1.0)
        anorexia_gate = 1.0 - 0.65 * self._upd3_cytokine
        coma_gate = 1.0 - 0.95 * self._chill_coma_state
        palatable_drive = (
            max(
                sugar_in * (1.0 - satiety_shutoff),
                water_in * (0.4 + 0.8 * self.thirst_drive) * (1.0 - 0.85 * crop_stretch_pre),
                prot_in * self.protein_hunger_drive * (1.0 - satiety_shutoff),
            )
            * bitter_veto
            * hard_veto
            * anorexia_gate
            * coma_gate
        )

        # Stage 1: Fdg (GNG588) feeding command & MN9 rostrum protraction
        if (not is_sleeping) and palatable_drive > 0.05:
            g_exc_slots[0] = 1.55 * palatable_drive
            if self.fdg_indices.numel() > 0:
                g_exc_slots[28] = 1.45 * palatable_drive
            any_exc = True

        # Stage 2: Persistent IN1 (GNG406/PRW046) pharyngeal sucrose-hunger integrator (Yapici et al. Cell 2016)
        in1_suc_in = _clamp(
            max(
                sugar_in * bitter_veto * (1.0 - satiety_shutoff),
                _clamp(self._in1_rate_hz / 45.0, 0.0, 1.0) * (1.0 - satiety_shutoff),
            ),
            0.0,
            1.0,
        ) * coma_gate
        if (not is_sleeping) and sugar_in > 0.05 and satiety_shutoff < 0.85 and self.in1_indices.numel() > 0:
            g_exc_slots[31] = 1.60 * sugar_in * bitter_veto * (1.0 - satiety_shutoff) * (0.45 + 0.55 * self._swallowing_gate)
            any_exc = True
        if in1_suc_in > self._in1_persist_drive:
            tau_in1 = 0.25
        else:
            tau_in1 = max(0.80, 12.0 * (1.0 - 0.92 * max(crop_stretch_pre, satiety_shutoff)))
        self._in1_persist_drive = _clamp(
            in1_suc_in + (self._in1_persist_drive - in1_suc_in) * math.exp(-dt_s / tau_in1),
            0.0,
            1.0,
        )
        if self._in1_persist_drive < 1e-6 and in1_suc_in == 0.0:
            self._in1_persist_drive = 0.0

        # Stage 3: Rhythmic ~6.0 Hz anti-phase cibarial half-center CPG (MN12D fill <-> MN11D/V empty)
        viscosity_factor = 1.0 + 1.4 * max(0.0, float(food_hardness) - 0.15)
        t_fill_ms = 83.33333333333333 * viscosity_factor
        t_empty_ms = 83.33333333333333
        f_inst_hz = 1000.0 / (t_fill_ms + t_empty_ms)

        cpg_drive = (
            _clamp(
                max(palatable_drive, 0.65 * self._in1_persist_drive * (1.0 - satiety_shutoff) * anorexia_gate * coma_gate),
                0.0,
                1.0,
            )
            if not is_sleeping
            else 0.0
        )
        has_split_cib = self.mn11_empty_indices.numel() > 0 and self.mn12_fill_indices.numel() > 0
        if cpg_drive > 0.06:
            self._cib_phase_timer_ms += dt_ms
            if self._cib_phase_state < 0.5:
                # Phase 0 (diastole / fill): MN12D active, MN11D/V reciprocally inhibited via GNG001
                frac = _clamp(self._cib_phase_timer_ms / t_fill_ms, 0.0, 1.0)
                self._cib_phase_rad = math.pi * frac
                self._cib_vol_nL = _clamp(1.35 * frac, 0.0, 1.35)
                env = min(1.0, 0.35 + 1.35 * math.sin(math.pi * frac))
                self._sez_mn12_drive = cpg_drive * env
                self._sez_mn11_drive = 0.0
                if has_split_cib:
                    g_exc_slots[26] = 2.45 * self._sez_mn12_drive
                    g_inh_slots[5] += 3.60 * cpg_drive
                    if self.gng001_indices.numel() > 0:
                        g_exc_slots[34] = 1.15 * cpg_drive
                    if frac >= 0.72 and self.aphm_indices.numel() > 0:
                        g_exc_slots[29] = 1.25 * cpg_drive
                    any_exc = True
                    any_inh = True
                else:
                    g_exc_slots[1] = 1.75 * cpg_drive
                    any_exc = True
                if self._cib_phase_timer_ms >= t_fill_ms:
                    self._cib_phase_state = 1.0
                    self._cib_phase_timer_ms = 0.0
            else:
                # Phase 1 (systole / empty): MN11D/V active via GNG334/019, MN12D reciprocally inhibited via GNG099
                frac = _clamp(self._cib_phase_timer_ms / t_empty_ms, 0.0, 1.0)
                self._cib_phase_rad = math.pi * (1.0 + frac)
                self._cib_vol_nL = _clamp(1.35 * (1.0 - frac), 0.0, 1.35)
                env = min(1.0, 0.35 + 1.35 * math.sin(math.pi * frac))
                self._sez_mn11_drive = cpg_drive * env
                self._sez_mn12_drive = 0.0
                if has_split_cib:
                    g_exc_slots[27] = 2.45 * self._sez_mn11_drive
                    g_inh_slots[4] += 3.60 * cpg_drive
                    if self.gng334_019_indices.numel() > 0:
                        g_exc_slots[32] = 1.20 * cpg_drive
                    if self.gng099_indices.numel() > 0:
                        g_exc_slots[33] = 1.15 * cpg_drive
                    any_exc = True
                    any_inh = True
                else:
                    g_exc_slots[1] = 1.75 * cpg_drive
                    any_exc = True
                if self._cib_phase_timer_ms >= t_empty_ms:
                    self._cib_phase_state = 0.0
                    self._cib_phase_timer_ms = 0.0
            q_hz = math.exp(-dt_s / 0.08)
            self._cib_pump_hz = q_hz * self._cib_pump_hz + (1.0 - q_hz) * f_inst_hz
        else:
            self._sez_mn11_drive = 0.0
            self._sez_mn12_drive = 0.0
            q_off = math.exp(-dt_s / 0.15)
            self._cib_vol_nL *= q_off
            self._cib_pump_hz *= q_off
            if self._cib_pump_hz < 1e-5:
                self._cib_pump_hz = 0.0
            if self._cib_vol_nL < 1e-6:
                self._cib_vol_nL = 0.0
            self._cib_phase_timer_ms = 0.0

        # Stage 4: Hard Piezo/ENS + Hugin satiety inhibition onto MN9, MN11, MN12, and Fdg!
        if satiety_shutoff > 1e-4:
            g_inh_slots[4] += 2.60 * satiety_shutoff
            g_inh_slots[5] += 2.60 * satiety_shutoff
            g_inh_slots[6] += 1.60 * satiety_shutoff
            any_inh = True
            if crop_stretch_pre > 1e-4:
                if self.hugin_all_indices.numel() > 0:
                    g_exc_slots[30] = 0.90 * crop_stretch_pre
                    any_exc = True
                if self.gng099_indices.numel() > 0:
                    g_exc_slots[33] = max(g_exc_slots[33], 1.25 * crop_stretch_pre)
                    any_exc = True
                if self.gng001_indices.numel() > 0:
                    g_exc_slots[34] = max(g_exc_slots[34], 1.25 * crop_stretch_pre)
                    any_exc = True

        # Strictly closed-loop volumetric suction: 0.0 nL/s when MN9 & MN11/12 are silent (`force_ingest=False`)!
        mn9_act = _clamp(self._mn9_rate_hz / float(p["mn9_pump_rate_ref_hz"]) + 0.8 * mn9_sp, 0.0, 1.5)
        if has_split_cib:
            cib_rate_comb = max(self._cib_rate_hz, self._mn11_rate_hz + self._mn12_rate_hz)
            cib_sp_comb = max(cib_sp, mn11_sp, mn12_sp)
            cib_act = _clamp(cib_rate_comb / 28.0 + 0.9 * cib_sp_comb, 0.0, 1.5)
        else:
            cib_act = _clamp(self._cib_rate_hz / 28.0 + 0.9 * cib_sp, 0.0, 1.5) if self.cibarial_mn_indices.numel() > 0 else mn9_act
        if force_ingest:
            pump_gate = 1.5
        else:
            pump_gate = (
                _clamp(1.35 * min(max(mn9_act, 0.35 * cib_act), max(cib_act, 0.45 * mn9_act)) * 2.0, 0.0, 3.2)
                * (1.0 - 0.92 * satiety_shutoff)
                * coma_gate
            )
        self._swallowing_gate = _clamp(pump_gate / 1.5, 0.0, 1.0)

        base_rate = float(p["ingest_base_nL_per_s"]) * pump_gate * room_frac * dt_s
        cal_dens = 1.0 if caloric_density is None else _clamp(float(caloric_density), 0.0, 2.0)
        salt_norm = _clamp(float(salt_mM_input) / 100.0, 0.0, 1.5) if float(salt_mM_input) <= 180.0 else 0.0

        sugar_ingest_nL = sugar_in * base_rate
        calorie_ingest_nL = sugar_ingest_nL * cal_dens
        water_ingest_nL = water_in * base_rate
        prot_ingest_nL = prot_in * base_rate
        total_ingest_nL = sugar_ingest_nL + water_ingest_nL + prot_ingest_nL

        # Gut peristalsis (accelerated +25% by enteroendocrine DH31) absorbs crop contents into midgut
        fullness = _clamp(self._crop_volume_nL / crop_cap, 0.0, 1.0)
        k_peri = (
            float(p["peristalsis_rest_rate_s"])
            + (float(p["peristalsis_full_rate_s"]) - float(p["peristalsis_rest_rate_s"])) * fullness
        ) * (1.0 + 0.25 * self._ee_dh31) * min(2.0, q10_metab)
        d_vol_empty_nL = k_peri * self._crop_volume_nL * dt_s
        sugar_conc = self._crop_sugar_nL / self._crop_volume_nL if self._crop_volume_nL > 1e-6 else 0.0
        cal_conc = self._crop_calorie_nL / self._crop_volume_nL if self._crop_volume_nL > 1e-6 else 0.0
        prot_conc = self._crop_protein_nL / self._crop_volume_nL if self._crop_volume_nL > 1e-6 else 0.0
        d_sugar_absorb_nL = min(self._crop_sugar_nL, d_vol_empty_nL * sugar_conc)
        d_cal_absorb_nL = min(self._crop_calorie_nL, d_vol_empty_nL * cal_conc)
        d_prot_absorb_nL = min(self._crop_protein_nL, d_vol_empty_nL * prot_conc)

        self._crop_volume_nL = _clamp(self._crop_volume_nL + total_ingest_nL - d_vol_empty_nL, 0.0, crop_cap)
        self._crop_sugar_nL = _clamp(self._crop_sugar_nL + sugar_ingest_nL - d_sugar_absorb_nL, 0.0, self._crop_volume_nL)
        self._crop_calorie_nL = _clamp(self._crop_calorie_nL + calorie_ingest_nL - d_cal_absorb_nL, 0.0, self._crop_volume_nL)
        self._crop_protein_nL = _clamp(self._crop_protein_nL + prot_ingest_nL - d_prot_absorb_nL, 0.0, self._crop_volume_nL)

        # Delayed Midgut D-Glucose -> 6 DH44 (Glut1/K_ATP) Brain Caloric Sensors -> PAM11 LTM Wave (Dus 2015)
        self._midgut_hexose = _clamp(
            self._midgut_hexose * math.exp(-dt_s / 6.0) + 0.065 * calorie_ingest_nL + 0.14 * d_cal_absorb_nL,
            0.0,
            2.5,
        )
        # Luminal midgut amino-acid pool (tau = 8.0 s) driving enteroendocrine DH31 & Tk
        self._midgut_aa = _clamp(
            self._midgut_aa * math.exp(-dt_s / 8.0) + 0.070 * prot_ingest_nL + 0.15 * d_prot_absorb_nL,
            0.0,
            2.5,
        )
        dh44_tgt = self._midgut_hexose / (0.28 + self._midgut_hexose)
        self._dh44_activity = self._dh44_activity * math.exp(-dt_s / 1.5) + (1.0 - math.exp(-dt_s / 1.5)) * dh44_tgt
        if self._dh44_activity > 0.03:
            g_exc_slots[2] = 1.85 * self._dh44_activity
            g_exc_slots[3] = 1.65 * self._dh44_activity
            any_exc = True

        # Macronutrient homeostasis: Protein (CNMa + PPM1201 -> FB4) & Salt
        prot_burn = 0.0005 * (1.0 + 0.40 * self._jh_hormone + 1.50 * self._upd3_cytokine) * q10_metab * dt_s
        self._protein_aa_reserve = _clamp(
            self._protein_aa_reserve + (0.0025 * prot_ingest_nL + 0.0050 * d_prot_absorb_nL) - prot_burn,
            0.0,
            1.0,
        )
        self._salt_na_reserve = _clamp(self._salt_na_reserve + 0.0040 * salt_norm * base_rate - 0.0004 * q10_metab * dt_s, 0.0, 1.0)
        if self.protein_hunger_drive > 0.45:
            p_exc = (self.protein_hunger_drive - 0.45) / 0.55
            g_exc_slots[4] = 1.35 * p_exc
            g_exc_slots[5] = 0.75 * p_exc
            any_exc = True

        # ISN (4 Interoceptive SEZ Neurons): AKH excites, Nanchung osmolality inhibits (Jourjine Cell 2016)
        if self.isn_indices.numel() > 0:
            g_isn_exc = 1.15 * self._akh_hormone
            g_isn_inh = 1.35 * self.thirst_drive
            if g_isn_exc > 0.02:
                g_exc_slots[6] = g_isn_exc
                any_exc = True
            if g_isn_inh > 0.02:
                g_inh_slots[0] = g_isn_inh
                any_inh = True

        # Enteroendocrine Gut Hormones: DH31, gut Tk (decoupled from brain Tk!), fasting AstC, CCHa2, incretin NPF, AstA
        hex_norm = self._midgut_hexose / (0.35 + self._midgut_hexose)
        aa_norm = self._midgut_aa / (0.30 + self._midgut_aa)
        q_ee = math.exp(-dt_s / 0.45)
        dh31_tgt = _clamp(0.85 * aa_norm + 0.18 * max(0.0, self._protein_aa_reserve - 0.65), 0.0, 1.0)
        tk_gut_tgt = _clamp(0.80 * aa_norm + 0.20 * max(0.0, self._protein_aa_reserve - 0.65) - 0.20 * hex_norm, 0.0, 1.0)
        astc_tgt = _clamp(
            0.65 * (1.0 - self._energy_reserve) + 0.35 * (1.0 - self._protein_aa_reserve) - 0.55 * hex_norm - 0.45 * aa_norm,
            0.0,
            1.0,
        )
        self._ee_dh31 = q_ee * self._ee_dh31 + (1.0 - q_ee) * dh31_tgt
        self._ee_tk = q_ee * self._ee_tk + (1.0 - q_ee) * tk_gut_tgt
        self._ee_astc = q_ee * self._ee_astc + (1.0 - q_ee) * astc_tgt

        ccha2_tgt = _clamp(
            0.45 * self._energy_reserve
            + 0.44 * hex_norm
            + 0.32 * aa_norm
            + 0.15 * max(0.0, self._protein_aa_reserve - 0.65),
            0.0,
            1.0,
        )
        incretin_tgt = _clamp(0.65 * hex_norm + 0.25 * self._dh44_activity, 0.0, 1.0)
        asta_tgt = _clamp(0.50 * hex_norm + 0.35 * aa_norm + 0.25 * self._energy_reserve, 0.0, 1.0)
        q_gut = math.exp(-dt_s / 0.32)
        self._ccha2_hormone = q_gut * self._ccha2_hormone + (1.0 - q_gut) * ccha2_tgt
        self._incretin_npf = q_gut * self._incretin_npf + (1.0 - q_gut) * incretin_tgt
        self._asta_gut_hormone = q_gut * self._asta_gut_hormone + (1.0 - q_gut) * asta_tgt

        # 3-Compartment (H/T/A) Trehalose & Glucose Reactions + Exact Mass-Conserving Advection
        metab_mult = (float(p["sleep_metabolic_factor"]) if is_sleeping else 1.0) * q10_metab
        d_energy_gain = (
            calorie_ingest_nL * float(p["sugar_fast_energy_per_nL"])
            + d_cal_absorb_nL * float(p["sugar_gut_energy_per_nL"])
        )
        v_h, v_t, v_a = TAGMA_HEMO_VOL_NL
        tr_h, tr_t, tr_a = self._trehalose_head_mM, self._trehalose_thorax_mM, self._trehalose_abdomen_mM
        gl_h, gl_t, gl_a = self._glucose_head_mM, self._glucose_thorax_mM, self._glucose_abdomen_mM
        if d_energy_gain > 0.0:
            d_gluc_a = (d_energy_gain * _ENERGY_NORM_MM_NL) / (2.0 * v_a)
            gl_a_new = gl_a + d_gluc_a
            if gl_a_new > 10.0:
                tr_a = min(70.0, tr_a + 0.5 * (gl_a_new - 10.0))
                gl_a = 10.0
            else:
                gl_a = gl_a_new
        # Fat-body tps1 synthesis modulated by Upd3/ImpL2 peripheral insulin sensitivity
        ilp_eff_abd = self._ilp_abdomen * self.insulin_sensitivity
        tps1_conv = min(0.5 * max(0.0, gl_a - 0.5), 0.25 * (0.4 + 0.8 * ilp_eff_abd) * max(0.0, gl_a - 0.5) * dt_s)
        gl_a -= 2.0 * tps1_conv
        tr_a = min(70.0, tr_a + tps1_conv)
        if tr_a > 2.0 and tr_a < 40.0 and self._akh_abdomen > 0.05:
            tr_a = min(70.0, tr_a + 0.015 * self._akh_abdomen * (40.0 - tr_a) * dt_s)

        # Regional metabolic burn (Head neural/BBB, Thorax IFM/leg, Abdomen basal + immune AMP synthesis)
        basal_s = float(p["energy_basal_burn_s"]) * metab_mult
        burn_h_mm = ((0.25 * basal_s + float(p["energy_neural_burn_gain"]) * mean_cns_sp * metab_mult) * _ENERGY_NORM_MM_NL * dt_s) / v_h
        burn_t_mm = ((0.45 * basal_s + (float(p["energy_motor_burn_gain"]) * motor_sp + 0.00014 * p_musc) * metab_mult) * _ENERGY_NORM_MM_NL * dt_s) / v_t
        burn_immune_mm = (
            0.0028 * (self._amp_drosomycin + self._amp_diptericin + 0.5 * self._upd3_cytokine) * _ENERGY_NORM_MM_NL * dt_s
        ) / v_a
        burn_a_mm = (0.30 * basal_s * _ENERGY_NORM_MM_NL * dt_s) / v_a + burn_immune_mm

        def _burn_tagma(tr_v: float, gl_v: float, b_v: float) -> tuple[float, float]:
            if b_v <= 0.0:
                return tr_v, gl_v
            if tr_v >= b_v:
                return tr_v - b_v, gl_v
            rem = b_v - tr_v
            return 0.0, max(0.0, gl_v - 0.5 * rem)

        tr_h, gl_h = _burn_tagma(tr_h, gl_h, burn_h_mm)
        tr_t, gl_t = _burn_tagma(tr_t, gl_t, burn_t_mm)
        tr_a, gl_a = _burn_tagma(tr_a, gl_a, burn_a_mm)

        # Exact mass-conserving hemolymph advection for trehalose & glucose
        tr_h, tr_t, tr_a = advect_3comp_solute(tr_h, tr_t, tr_a, q_flow, q_mix, dt_s)
        gl_h, gl_t, gl_a = advect_3comp_solute(gl_h, gl_t, gl_a, q_flow, q_mix, dt_s)
        self._trehalose_head_mM = _clamp(tr_h, 0.0, 70.0)
        self._trehalose_thorax_mM = _clamp(tr_t, 0.0, 70.0)
        self._trehalose_abdomen_mM = _clamp(tr_a, 0.0, 70.0)
        self._glucose_head_mM = _clamp(gl_h, 0.0, 10.0)
        self._glucose_thorax_mM = _clamp(gl_t, 0.0, 10.0)
        self._glucose_abdomen_mM = _clamp(gl_a, 0.0, 10.0)

        total_sugar_mm_nl = (
            v_h * (self._trehalose_head_mM + 2.0 * self._glucose_head_mM)
            + v_t * (self._trehalose_thorax_mM + 2.0 * self._glucose_thorax_mM)
            + v_a * (self._trehalose_abdomen_mM + 2.0 * self._glucose_abdomen_mM)
        )
        self._energy_reserve = _clamp(total_sugar_mm_nl / _ENERGY_NORM_MM_NL, 0.0, 1.0)
        hunger = self.hunger_drive

        # Regional 3-Compartment Tracheal Gas-Exchange (H: 0 spiracles, T: flight spiracles, A: water-conserving spiracles)
        v_tr_h, v_tr_t, v_tr_a = TAGMA_TRACHEAL_VOL_NL
        j_o2_h = (0.25 * 0.35 + 4.5 * mean_cns_sp) * v_tr_h * metab_mult
        j_o2_t = (0.45 * 0.35 + 14.0 * motor_sp + 0.42 * p_musc) * v_tr_t * metab_mult
        j_o2_a = (0.30 * 0.35 + 0.8 * k_peri) * v_tr_a * metab_mult
        j_co2_h = 0.88 * j_o2_h
        j_co2_t = 0.88 * j_o2_t
        j_co2_a = 0.88 * j_o2_a

        if self._loco_rate_hz > 14.0 or p_musc > 3.5:
            self._dgc_burst_flag = 1.0
            u_fl_spir = _clamp(p_musc / 24.0, 0.0, 1.5)
            spir_t_tgt = _clamp(
                max(0.35 + 0.65 * (self._loco_rate_hz / 45.0), 0.32 + 0.68 * u_fl_spir),
                0.25,
                1.0,
            )
            if self._pco2_abdomen_kPa >= 4.2 or self._po2_abdomen_kPa <= 6.5:
                spir_a_tgt = 0.75
            else:
                spir_a_tgt = _clamp(0.15 + 0.20 * min(1.0, u_fl_spir), 0.15, 0.38)
        else:
            if self._dgc_burst_flag > 0.5:
                if self._pco2_thorax_kPa <= 1.8 and self._po2_thorax_kPa >= 17.5:
                    self._dgc_burst_flag = 0.0
                spir_t_tgt = 0.78
            else:
                if (
                    self._pco2_thorax_kPa >= 4.2
                    or self._po2_thorax_kPa <= 6.5
                    or self._po2_head_kPa <= 6.5
                ):
                    self._dgc_burst_flag = 1.0
                    spir_t_tgt = 0.78
                else:
                    spir_t_tgt = 0.02 if self._po2_thorax_kPa > 9.0 else 0.10
            if self._pco2_abdomen_kPa >= 4.2 or self._po2_abdomen_kPa <= 6.5:
                spir_a_tgt = 0.75
            else:
                spir_a_tgt = 0.02 if self._po2_abdomen_kPa > 9.0 else 0.10

        spir_alpha = min(1.0, dt_s / 0.12)
        self._spiracle_open_thorax = _clamp(
            self._spiracle_open_thorax + (spir_t_tgt - self._spiracle_open_thorax) * spir_alpha,
            0.01,
            1.0,
        )
        self._spiracle_open_abdomen = _clamp(
            self._spiracle_open_abdomen + (spir_a_tgt - self._spiracle_open_abdomen) * spir_alpha,
            0.01,
            1.0,
        )
        self._spiracle_open = 0.70 * self._spiracle_open_thorax + 0.30 * self._spiracle_open_abdomen

        g_spir_t = 4.0 + 172.0 * self._spiracle_open_thorax
        g_spir_a = 2.0 + 48.0 * self._spiracle_open_abdomen
        g_tr_ht = 4.5 + (3.5 if pes_active else 0.0)
        g_tr_ta = 3.2

        po2_h, po2_t, po2_a = self._po2_head_kPa, self._po2_thorax_kPa, self._po2_abdomen_kPa
        pco2_h, pco2_t, pco2_a = self._pco2_head_kPa, self._pco2_thorax_kPa, self._pco2_abdomen_kPa

        f_o2_ht = g_tr_ht * (po2_t - po2_h)
        f_o2_ta = g_tr_ta * (po2_t - po2_a)
        self._po2_head_kPa = _clamp(po2_h + ((f_o2_ht - j_o2_h) / v_tr_h) * dt_s, 0.5, 21.3)
        self._po2_thorax_kPa = _clamp(
            po2_t + ((g_spir_t * (21.3 - po2_t) - f_o2_ht - f_o2_ta - j_o2_t) / v_tr_t) * dt_s,
            0.5,
            21.3,
        )
        self._po2_abdomen_kPa = _clamp(
            po2_a + ((g_spir_a * (21.3 - po2_a) + f_o2_ta - j_o2_a) / v_tr_a) * dt_s,
            0.5,
            21.3,
        )

        f_co2_ht = 1.25 * g_tr_ht * (pco2_t - pco2_h)
        f_co2_ta = 1.25 * g_tr_ta * (pco2_t - pco2_a)
        self._pco2_head_kPa = _clamp(pco2_h + ((j_co2_h + f_co2_ht) / v_tr_h) * dt_s, 0.04, 15.0)
        self._pco2_thorax_kPa = _clamp(
            pco2_t + ((j_co2_t - 1.25 * g_spir_t * (pco2_t - 0.04) - f_co2_ht - f_co2_ta) / v_tr_t) * dt_s,
            0.04,
            15.0,
        )
        self._pco2_abdomen_kPa = _clamp(
            pco2_a + ((j_co2_a - 1.25 * g_spir_a * (pco2_a - 0.04) + f_co2_ta) / v_tr_a) * dt_s,
            0.04,
            15.0,
        )

        self._tracheal_po2_kPa = (
            v_tr_h * self._po2_head_kPa + v_tr_t * self._po2_thorax_kPa + v_tr_a * self._po2_abdomen_kPa
        ) / TOTAL_TRACHEAL_VOL_NL
        self._tracheal_pco2_kPa = (
            v_tr_h * self._pco2_head_kPa + v_tr_t * self._pco2_thorax_kPa + v_tr_a * self._pco2_abdomen_kPa
        ) / TOTAL_TRACHEAL_VOL_NL
        if self.spiracle_mn_indices.numel() > 0 and self._spiracle_open > 0.15:
            g_exc_slots[7] = 1.2 * self._spiracle_open
            any_exc = True

        # Tetens Vapor Pressure Deficit VPD(T, RH) coupled to spiracle opening for respiratory water loss!
        rh = _clamp(float(humidity_rel), 0.02, 1.0)
        esat_kPa = 0.61078 * math.exp((17.27 * t_amb) / (t_amb + 237.3))
        vpd_norm = max(0.1, (esat_kPa * (1.0 - rh)) / 1.26)  # 1.0 at 23 C, 55% RH
        d_osm_evap = (
            float(p["osm_evap_base_mOsm_s"]) * vpd_norm * (0.20 + 0.80 * self._spiracle_open)
            + float(p["osm_activity_gain_mOsm_s"]) * (mean_cns_sp + motor_sp)
        ) * dt_s
        d_osm_water = water_ingest_nL * float(p["water_osm_drop_per_nL"])
        self._osmolality_mOsm = _clamp(
            self._osmolality_mOsm + d_osm_evap - d_osm_water,
            float(p["osmolality_min_mOsm"]),
            float(p["osmolality_max_mOsm"]),
        )

        # Malpighian tubule diuresis (CAPA/DH44/LK vs antidiuretic ITP) -> hindgut Piezo -> HGN1 defecation
        diuresis_rate = max(0.0, 0.008 * (1.0 - self.thirst_drive) + 0.012 * self._dh44_activity)
        self._hindgut_fill = _clamp(self._hindgut_fill + (diuresis_rate + 0.0005 * d_vol_empty_nL) * dt_s, 0.0, 1.0)
        if self._hindgut_fill >= 0.88:
            if self.hgn1_indices.numel() > 0:
                g_exc_slots[8] = 2.0
                any_exc = True
            self._hindgut_fill = 0.12

        # Adult JH (Corpora Allata) & 20E (20-hydroxyecdysone) endocrinology
        self._adult_age_days = min(120.0, self._adult_age_days + dt_h_imm / 24.0)
        if conspecific_density is not None:
            soc_tgt = _clamp(float(conspecific_density), 0.0, 1.0)
            tau_soc = 6.0 if soc_tgt > self._social_experience else 24.0
            self._social_experience = _clamp(
                soc_tgt + (self._social_experience - soc_tgt) * math.exp(-dt_h_imm / tau_soc),
                0.0,
                1.0,
            )
        jh_tgt = self._compute_jh_target()
        self._jh_hormone = _clamp(
            jh_tgt + (self._jh_hormone - jh_tgt) * math.exp(-dt_h_imm / 8.0),
            0.05,
            1.0,
        )
        s_stress_20e = max(
            _clamp(float(courtship_rejection), 0.0, 1.0),
            max(0.0, self._temp_thorax_c - 32.0) / 7.0,
            max(0.0, hunger - 0.75) / 0.25,
            self._upd3_cytokine,
        )
        e20_tgt = _clamp(0.12 + 0.68 * s_stress_20e + 0.45 * self._mating_refractory, 0.05, 1.0)
        if abs(e20_tgt - self._ecdysone_20e) > 1e-9:
            tau_20e = 1.5 if e20_tgt > self._ecdysone_20e else 6.0
            self._ecdysone_20e = _clamp(
                e20_tgt + (self._ecdysone_20e - e20_tgt) * math.exp(-dt_h_imm / tau_20e),
                0.05,
                1.0,
            )
        if self.ca_dh31_indices.numel() > 0 and (abs(self._jh_hormone - 0.72165) > 0.05 or self._ee_dh31 > 0.05):
            g_exc_slots[25] = 0.35 * max(self._jh_hormone, self._ee_dh31)
            any_exc = True

        # Sex-specific reproductive physiology (100% unchanged in male mode; SP->SPR->SAG + vitellogenesis in female mode)
        e_crz = max(pep_crz_occ, _clamp(self._crz_rate_hz / 35.0, 0.0, 1.0))
        if self.sex == "female":
            self._mating_refractory = 0.0
            if self._sex_peptide_level > 0.0:
                self._sex_peptide_level *= math.exp(-dt_th_s / 604800.0)
                if self._sex_peptide_level < 1e-6:
                    self._sex_peptide_level = 0.0
            sil_tgt = 1.0 - (1.0 / (1.0 + (self._sex_peptide_level / 0.25) ** 2))
            self._spr_sag_silencing = _clamp(
                sil_tgt + (self._spr_sag_silencing - sil_tgt) * math.exp(-dt_s / 0.15),
                0.0,
                1.0,
            )
            if self._oviposition_refractory_ms > 0.0:
                self._oviposition_refractory_ms = max(0.0, self._oviposition_refractory_ms - dt_ms)
            d_egg = (
                0.0005
                * (0.20 + 0.80 * self._sex_peptide_level)
                * self._energy_reserve
                * self._protein_aa_reserve
                * (1.0 - self._egg_load)
                * dt_s
            )
            self._egg_load = _clamp(self._egg_load + d_egg, 0.0, 1.0)
            self._mating_drive = _clamp(1.0 - self._spr_sag_silencing, 0.0, 1.0)
        else:
            self._mating_refractory = _clamp(
                self._mating_refractory * math.exp(-dt_s / 1800.0)
                + 3.4 * max(0.0, e_crz - 0.18) * (1.0 - self._mating_refractory) * dt_s,
                0.0,
                1.0,
            )
            jh_crt_gain = self.jh_courtship_gain
            m_rise = (
                (0.0002 + 0.002 * pcd_sp) * jh_crt_gain + 0.015 * self._ee_dh31
            ) * (1.0 - self._mating_refractory)
            m_drop = (3.2 * self._mating_refractory + 1.8 * max(0.0, e_crz - 0.20)) * self._mating_drive
            self._mating_drive = _clamp(self._mating_drive + (m_rise - m_drop) * dt_s, 0.0, 1.0)
            if self.pc1_indices.numel() > 0:
                pc1_drv = (
                    (0.28 * max(0.0, self._mating_drive - 0.25)) * jh_crt_gain
                    + 0.18 * self._ee_dh31 * (1.0 - self._mating_refractory)
                )
                if pc1_drv > 1e-6:
                    g_exc_slots[9] = pc1_drv
                    any_exc = True
            if self._mating_refractory > 0.15:
                if self.dsk_indices.numel() > 0:
                    g_exc_slots[10] = 0.65 * self._mating_refractory
                    any_exc = True
                if self.smpa_dan_indices.numel() > 0:
                    g_inh_slots[1] = 0.55 * self._mating_refractory
                    any_inh = True

        # Piezo ENS stretch mechanoreceptor signal (onset > 450 nL) & Hugin-RG excitation
        crop_stretch = self._compute_crop_stretch()
        hugin_rg_d = self.hugin_rg_drive
        if crop_stretch > 1e-6:
            if self.ens_indices.numel() > 0:
                g_exc_slots[11] = float(p["ens_stretch_g_exc_nS"]) * crop_stretch
                any_exc = True
            if self.sez_satiety_indices.numel() > 0:
                g_exc_slots[12] = float(p["sez_satiety_g_exc_nS"]) * crop_stretch
                any_exc = True
        if self.hugin_rg_indices.numel() > 0 and hugin_rg_d > 0.08:
            g_exc_slots[24] = 0.55 * hugin_rg_d
            any_exc = True

        # Chill-coma neuromuscular paralysis onto locomotor DNs, leg MNs & MN9
        if self._chill_coma_state > 0.05:
            g_inh_slots[7] = 3.5 * self._chill_coma_state
            g_inh_slots[8] = 3.5 * self._chill_coma_state
            g_inh_slots[3] = max(g_inh_slots[3], 2.5 * self._chill_coma_state)
            any_inh = True

        # -------------------------------------------------------------------
        # 2. 3-Compartment Advected Endocrine Hormones (ILP_3, AKH_3, Crz_3) + dNPF/sNPF
        # -------------------------------------------------------------------
        ipc_norm = _clamp(self._ipc_rate_hz / 40.0, 0.0, 1.0)
        npf_norm = _clamp(self._npf_rate_hz / 40.0, 0.0, 1.0)
        dilp_tgt, akh_tgt, dnpf_tgt, snpf_tgt = self._compute_endocrine_targets(
            hunger, self._energy_reserve, crop_stretch, ipc_norm, npf_norm, e_crz=e_crz
        )

        # ILP secreted in Head (IPC), advected H -> T -> A; AKH secreted in Thorax (CC); Crz in Head + Abdomen
        k_sys_cl = 0.08
        tau_dilp = max(1e-3, float(p["tau_dilp_s"]))
        tau_akh = max(1e-3, float(p["tau_akh_s"]))
        ilp_h, ilp_t, ilp_a = advect_3comp_solute(
            self._ilp_head, self._ilp_thorax, self._ilp_abdomen, q_flow, q_mix, dt_s
        )
        self._ilp_head = _clamp(ilp_h + ((dilp_tgt - self._ilp_head) / tau_dilp) * dt_s, 0.0, 1.0)
        self._ilp_thorax = _clamp(ilp_t - k_sys_cl * self._ilp_thorax * dt_s, 0.0, 1.0)
        self._ilp_abdomen = _clamp(ilp_a - k_sys_cl * self._ilp_abdomen * dt_s, 0.0, 1.0)
        self._insulin_dilp = self._ilp_head

        akh_h, akh_t, akh_a = advect_3comp_solute(
            self._akh_head, self._akh_thorax, self._akh_abdomen, q_flow, q_mix, dt_s
        )
        self._akh_head = _clamp(akh_h - k_sys_cl * self._akh_head * dt_s, 0.0, 1.0)
        self._akh_thorax = _clamp(akh_t + ((akh_tgt - self._akh_thorax) / tau_akh) * dt_s, 0.0, 1.0)
        self._akh_abdomen = _clamp(akh_a - k_sys_cl * self._akh_abdomen * dt_s, 0.0, 1.0)
        self._akh_hormone = self._akh_thorax

        crz_h, crz_t, crz_a = advect_3comp_solute(
            self._crz_head, self._crz_thorax, self._crz_abdomen, q_flow, q_mix, dt_s
        )
        self._crz_head = _clamp(crz_h + ((e_crz - self._crz_head) / 0.40) * dt_s, 0.0, 1.0)
        self._crz_thorax = _clamp(crz_t - k_sys_cl * self._crz_thorax * dt_s, 0.0, 1.0)
        self._crz_abdomen = _clamp(crz_a + ((pep_crz_occ - self._crz_abdomen) / 0.40) * dt_s, 0.0, 1.0)

        self._dnpf_level = self._q_dnpf * self._dnpf_level + (1.0 - self._q_dnpf) * dnpf_tgt
        self._snpf_level = self._q_snpf * self._snpf_level + (1.0 - self._q_snpf) * snpf_tgt

        # Caloric energy_reserve + head sugar + CCHa2/incretin NPF drive real Pars Intercerebralis IPC neurons
        head_energy = _clamp((self._trehalose_head_mM + 2.0 * self._glucose_head_mM) / 66.0, 0.0, 1.0)
        ipc_drive = _clamp(
            0.35 * self._energy_reserve + 0.20 * head_energy + 0.35 * self._ccha2_hormone + 0.20 * self._incretin_npf - 0.20,
            0.0,
            1.0,
        )
        if self.ipc_indices.numel() > 0 and ipc_drive > 1e-6:
            g_exc_slots[13] = float(p["ipc_glucose_g_exc_nS"]) * ipc_drive
            any_exc = True

        # Hungry sNPF presynaptic sensitization of appetitive ORNs (DM1, DM2, DM4, VM2)
        snpf_excess = max(0.0, self._snpf_level - float(p["snpf_orn_thresh"]))
        if self.appetitive_orn_indices.numel() > 0 and snpf_excess > 1e-6:
            g_exc_slots[14] = float(p["snpf_orn_g_exc_nS"]) * snpf_excess
            any_exc = True

        # Hungry dNPF inhibits tonic MP1 (PPL101) brake; satiation restores MP1 brake
        if self.ppl101_indices.numel() > 0:
            g_inh_mp1 = float(p["dnpf_mp1_g_inh_nS"]) * self._dnpf_level
            satiety_brake = _clamp(
                0.65 * self._insulin_dilp + 0.35 * crop_stretch - 0.50 * self._dnpf_level,
                0.0,
                1.0,
            )
            g_exc_mp1 = float(p["satiety_mp1_g_exc_nS"]) * satiety_brake
            if g_exc_mp1 > 1e-6:
                g_exc_slots[15] = g_exc_mp1
                any_exc = True
            if g_inh_mp1 > 1e-6:
                g_inh_slots[2] = g_inh_mp1
                any_inh = True

        # Satiated state (high insulin_dilp + distended crop + Hugin) inhibits MN9 (MN_PER) feeding
        if self.mn9_indices.numel() > 0:
            satiety_mn9 = _clamp(
                max(
                    0.60 * crop_stretch + 0.40 * max(0.0, self._insulin_dilp - 0.45) / 0.55,
                    0.95 * satiety_shutoff,
                ),
                0.0,
                1.0,
            )
            if satiety_mn9 > 1e-6:
                g_inh_slots[3] = max(g_inh_slots[3], max(float(p["mn9_satiety_g_inh_nS"]), 1.65 * satiety_shutoff) * satiety_mn9)
                any_inh = True

        # -------------------------------------------------------------------
        # 3. Coupled Dual M (s-LNv, PDF) + E (LNd/5th-sLNv, ITP/sNPF) Circadian Oscillators
        # -------------------------------------------------------------------
        period_h = float(p["circadian_period_h"])
        two_pi = 2.0 * math.pi
        q10_clock = 1.02 ** ((self._temp_head_c - 23.0) / 10.0)
        dt_h_ext = self.dt_h_base * self._circadian_speedup
        dt_h = dt_h_ext * q10_clock
        hb_norm = _clamp(self._hbeyelet_rate_hz / 40.0, 0.0, 1.0)
        mode_id = int(round(self._photoperiod_mode_id))

        if mode_id == 0:
            # "manual" mode: exact v1.2 backward-compatible light_level + CRY PRC + aligned M/E readouts
            light_eff = _clamp(light_in + 0.25 * hb_norm, 0.0, 1.0)
            phi = (two_pi * self._circadian_hour) / period_h
            night_gate = max(0.0, -math.sin(phi))
            prc_rad_per_h = float(p["cry_prc_gain_rad_per_h"]) * light_eff * night_gate * math.cos(phi)
            d_phi = (two_pi / period_h + prc_rad_per_h) * dt_h
            self._circadian_hour = (self._circadian_hour + (d_phi * period_h) / two_pi) % period_h
            self._zt_external_h = (self._zt_external_h + dt_h_ext) % 24.0
            self._theta_m_rad = ((two_pi / period_h) * (self._circadian_hour - self._light_on_h)) % two_pi
            self._theta_e_rad = ((two_pi / period_h) * (self._circadian_hour - self._light_off_h)) % two_pi
            self._amp_m = 1.0
            self._amp_e = 1.0
            if dt_h > 0.0:
                q_lf = math.exp(-dt_h / 0.6)
                self._light_fast_ema = q_lf * self._light_fast_ema + (1.0 - q_lf) * light_eff
        else:
            # "LD" (1), "DD" (2), or "LL" (3): autonomous coupled dual M + E phase-amplitude oscillators
            self._zt_external_h = (self._zt_external_h + dt_h_ext) % 24.0
            if mode_id == 1:
                zt_e = self._zt_external_h
                if self._light_on_h < self._light_off_h:
                    is_day = self._light_on_h <= zt_e < self._light_off_h
                elif self._light_on_h > self._light_off_h:
                    is_day = zt_e >= self._light_on_h or zt_e < self._light_off_h
                else:
                    is_day = False
                light_eff = 1.0 if is_day else 0.0
            elif mode_id == 2:
                light_eff = 0.0
            else:
                light_eff = 1.0

            if dt_h > 0.0:
                l_on = max(0.0, light_eff - self._light_fast_ema)
                l_off = max(0.0, self._light_fast_ema - light_eff)
                q_lf = math.exp(-dt_h / 0.6)
                self._light_fast_ema = q_lf * self._light_fast_ema + (1.0 - q_lf) * light_eff
                q_ll = math.exp(-dt_h / 18.0)
                self._light_ll_ema = q_ll * self._light_ll_ema + (1.0 - q_ll) * light_eff

                omega_m = two_pi / 23.75
                omega_e = two_pi / 24.15
                psi_me0 = 11.5 * (two_pi / 24.0)
                k_m_to_e = 0.14 * (1.0 - 0.72 * light_eff) * self._amp_m
                k_e_to_m = 0.012 * (0.85 + 0.50 * light_eff) * self._amp_e

                tm = self._theta_m_rad
                te = self._theta_e_rad
                d_tm = (
                    omega_m
                    + 2.00 * l_on * math.sin(0.08 - tm)
                    + 0.12 * light_eff * max(0.0, -math.sin(tm)) * math.cos(tm)
                    + k_e_to_m * math.sin((te + psi_me0) - tm)
                )
                d_te = (
                    omega_e
                    + 2.80 * l_off * math.sin(0.38 - te)
                    - 0.50 * light_eff * max(0.0, -math.sin(te)) * max(0.0, math.cos(te))
                    + k_m_to_e * math.sin((tm - psi_me0) - te)
                )
                self._theta_m_rad = (tm + d_tm * dt_h) % two_pi
                self._theta_e_rad = (te + d_te * dt_h) % two_pi

                ll_exc = max(0.0, (self._light_ll_ema - 0.82) / 0.18)
                self._amp_m = _clamp(
                    self._amp_m + (0.08 * (1.0 - self._amp_m) - 0.45 * ll_exc * self._amp_m) * dt_h,
                    0.08,
                    1.0,
                )
                self._amp_e = _clamp(
                    self._amp_e + (0.08 * (1.0 - self._amp_e) - 0.45 * ll_exc * self._amp_e) * dt_h,
                    0.08,
                    1.0,
                )
            self._circadian_hour = ((self._theta_m_rad / two_pi) * period_h + self._light_on_h) % period_h

        # Goodwin-style PER/TIM molecular TTFL coupled to mean M/E phase & amplitude
        a_bar = 0.5 * (self._amp_m + self._amp_e)
        m_eq0, p_eq0, n_eq0 = _goodwin_equilibrium_at_zt(self._circadian_hour)
        m_eq = 0.5 + a_bar * (m_eq0 - 0.5)
        p_eq = 0.5 + a_bar * (p_eq0 - 0.5)
        n_eq = 0.5 + a_bar * (n_eq0 - 0.5)
        k_rel = min(1.0, float(p["goodwin_relax_rate_h"]) * dt_h)
        cry_deg = float(p["cry_tim_deg_gain"]) * light_eff * dt_h
        self._per_mrna = _clamp(self._per_mrna + k_rel * (m_eq - self._per_mrna), 0.02, 1.0)
        self._per_tim_protein = _clamp(
            self._per_tim_protein + k_rel * (p_eq - self._per_tim_protein) - cry_deg * self._per_tim_protein,
            0.02,
            1.0,
        )
        self._per_tim_nuclear = _clamp(
            self._per_tim_nuclear + k_rel * (n_eq - self._per_tim_nuclear) - 0.5 * cry_deg * self._per_tim_nuclear,
            0.02,
            1.0,
        )

        # Clock neuron circadian drives, PDF/ITP neuropeptides & Process C sleep drive
        lnv_norm = _clamp(self._s_lnv_rate_hz / 40.0, 0.0, 1.0)
        dn1p_norm = _clamp(self._dn1p_rate_hz / 40.0, 0.0, 1.0)
        (
            s_lnv_d,
            l_lnv_d,
            lnd_d,
            dn1p_d,
            pdf_tgt,
            dn1p_sleep,
            arousal_d,
            siesta_d,
        ) = self._compute_circadian_drives(
            self._circadian_hour, light_eff, lnv_norm=lnv_norm, dn1p_norm=dn1p_norm
        )
        self._s_lnv_drive = s_lnv_d
        self._lnd_drive = lnd_d
        self._itp_clock_drive = lnd_d
        self._siesta_drive = siesta_d
        self._pdf_level = self._q_pdf * self._pdf_level + (1.0 - self._q_pdf) * pdf_tgt
        self._dn1p_sleep_drive = dn1p_sleep
        self._circadian_arousal_drive = arousal_d

        # Single-transfer batched GPU update of 16 visceral/circadian/EE peptides into NeuropeptideGPCRMatrix
        # (Strictly excludes brain Tk id=7 so gut EEC Tk never triggers male aggression!)
        if peptides is not None and hasattr(peptides, "c_pep"):
            cp = peptides.c_pep
            vp = self._visc_pep_cpu
            vp[0] = 0.65 * self._ilp_head                                            # 27: dILP2
            vp[1] = 0.60 * self._ilp_head                                            # 28: dILP3
            vp[2] = 0.55 * self._ilp_head                                            # 29: dILP5
            vp[3] = 0.70 * self._akh_thorax                                          # 30: AKH
            vp[4] = 0.55 * self._dnpf_level                                          # 1:  dNPF
            vp[5] = max(0.50 * self._snpf_level, 0.35 * self._itp_clock_drive)       # 0:  sNPF
            vp[6] = 0.80 * self._dh44_activity                                       # 8:  DH44
            vp[7] = 0.65 * self.protein_hunger_drive                                 # 20: CNMa
            vp[8] = max(0.70 * self.thirst_drive, 0.55 * self._itp_clock_drive)      # 23: ITP
            vp[9] = 0.65 * self._pdf_level                                           # 2:  PDF
            vp[10] = 0.55 * self._asta_gut_hormone                                   # 3:  AstA
            vp[11] = 0.65 * max(0.35 * self._asta_gut_hormone, self._mating_refractory)  # 17: DSK
            vp[12] = 0.75 * self._ccha2_hormone                                      # 19: CCHa2
            vp[13] = 0.45 * max(0.0, self._ee_astc - 0.42) / 0.58                    # 4:  AstC (fasting excess)
            vp[14] = 0.65 * self._ee_dh31                                            # 9:  DH31 (protein EEC)
            vp[15] = 0.60 * max(0.0, hugin_rg_d - 0.08) / 0.92                       # 31: CAP2b_PK (Hugin-RG)
            idx_dev = self._visc_pep_idx if self._visc_pep_idx.device == cp.device else self._visc_pep_idx.to(cp.device)
            vals_dev = vp.to(device=cp.device, dtype=cp.dtype, non_blocking=True)
            cp.index_copy_(0, idx_dev, torch.maximum(cp.index_select(0, idx_dev), vals_dev))

        # Drive real MaleCNS clock neuron populations (gracefully no-op if pruned on lite_6k)
        if self.s_lnv_indices.numel() > 0 and s_lnv_d > 0.02:
            g_exc_slots[16] = float(p["clock_slnv_g_exc_nS"]) * s_lnv_d
            any_exc = True
        if self.l_lnv_indices.numel() > 0 and l_lnv_d > 0.02:
            g_exc_slots[17] = float(p["clock_llnv_g_exc_nS"]) * l_lnv_d
            any_exc = True
        if self._e_osc_indices.numel() > 0 and lnd_d > 0.02:
            g_exc_slots[18] = float(p["clock_lnd_g_exc_nS"]) * lnd_d
            any_exc = True
        if self.lpn_indices.numel() > 0:
            lpn_d = _circ_gaussian(self._circadian_hour, 14.0, 3.5, period_h)
            if lpn_d > 0.02:
                g_exc_slots[19] = float(p["clock_lpn_g_exc_nS"]) * lpn_d
                any_exc = True
        if self.dn1a_indices.numel() > 0:
            dn1a_d = _circ_gaussian(self._circadian_hour, 20.0, 3.5, period_h)
            if dn1a_d > 0.02:
                g_exc_slots[20] = float(p["clock_dn1a_g_exc_nS"]) * dn1a_d
                any_exc = True
        if self.dn1p_indices.numel() > 0 and dn1p_d > 0.02:
            g_exc_slots[21] = float(p["clock_dn1p_g_exc_nS"]) * dn1p_d
            any_exc = True

        # Couple Process C (DN1p nighttime sleep drive) into ER5 / ExR1 / dFB across ALL presets!
        if self.sleep_target_indices.numel() > 0 and dn1p_sleep > 0.05:
            g_exc_slots[22] = float(p["clock_sleep_target_g_exc_nS"]) * dn1p_sleep
            any_exc = True

        # Mild crepuscular morning/evening locomotor arousal bias on waking forward DNs (damped by Nemuri & chill coma)
        if (not is_sleeping) and self.dn_forward_indices.numel() > 0:
            crepuscular_excess = max(0.0, arousal_d - 0.45) * (1.0 - 0.75 * self._nemuri_level) * coma_gate
            if crepuscular_excess > 1e-6:
                g_exc_slots[23] = float(p["clock_arousal_dn_g_exc_nS"]) * crepuscular_excess
                any_exc = True

        # Single-transfer batched conductance injection into `engine` (zero-collision unique indices!)
        if any_exc and self._visc_exc_idx.numel() > 0:
            for si, sv in enumerate(g_exc_slots):
                self._visc_g_exc_cpu[si] = sv
            self._visc_g_exc_dev.copy_(self._visc_g_exc_cpu, non_blocking=True)
            g_e_vec = self._visc_g_exc_dev.index_select(0, self._visc_exc_slot)
            if self._visc_exc_k > 1:
                g_e_vec = g_e_vec.view(self._visc_exc_idx.numel(), self._visc_exc_k).sum(dim=1)
            if hasattr(eng, "_ext_ge"):
                eng._ext_ge.squeeze(1).index_add_(0, self._visc_exc_idx, g_e_vec)
                eng._has_ext_input = True
            else:
                eng.add_external_conductance(self._visc_exc_idx, g_exc_nS=g_e_vec)
        if any_inh and self._visc_inh_idx.numel() > 0:
            for si, sv in enumerate(g_inh_slots):
                self._visc_g_inh_cpu[si] = sv
            self._visc_g_inh_dev.copy_(self._visc_g_inh_cpu, non_blocking=True)
            g_i_vec = self._visc_g_inh_dev.index_select(0, self._visc_inh_slot)
            if self._visc_inh_k > 1:
                g_i_vec = g_i_vec.view(self._visc_inh_idx.numel(), self._visc_inh_k).sum(dim=1)
            if hasattr(eng, "_ext_gi"):
                eng._ext_gi.squeeze(1).index_add_(0, self._visc_inh_idx, g_i_vec)
                eng._has_ext_input = True
            else:
                eng.add_external_conductance(self._visc_inh_idx, g_inh_nS=g_i_vec)

        # -------------------------------------------------------------------
        # 4. Dorsal Vessel Cardiac Pacemaker & Hemolymph Hydraulic Pressure
        # -------------------------------------------------------------------
        oa_bath = (
            max(0.0, float(getattr(eng, "pharm_oa_bath", 0.0)))
            if pharm_oa_bath is None
            else max(0.0, float(pharm_oa_bath))
        )
        oa_conc = max(
            0.5 * (c_oa_vuma1 + c_oa_optic),
            0.85 * c_oa_vuma1,
            0.85 * c_oa_optic,
        ) + oa_bath
        oa_gpcr = oa_conc / (float(p["oa_k_half"]) + oa_conc) if oa_conc > 0.0 else 0.0
        oa_drive = _clamp(max(oa_gpcr, self._oa_rate_hz / 30.0), 0.0, 1.0)
        self._oa_drive = oa_drive

        crz_drive = _clamp(max(self._crz_rate_hz / 30.0, self._crz_thorax), 0.0, 1.0)
        loco_drive = _clamp(self._loco_rate_hz / 25.0, 0.0, 1.0)

        # Dulcis & Levine (J. Neurosci. 2005) periodic dorsal-vessel cardiac reversal:
        #   - Anterograde (+1, abdominal A7/A8 pacemaker -> cephalic aorta, ~13.5 s bout)
        #   - Retrograde (-1, conical-chamber A1 pacemaker -> abdomen, ~4.8 s bout, ~1.24x faster intrinsic beat!)
        self._heart_bout_s += dt_s
        if self._heart_direction >= 0.0:
            t_antero = max(6.0, 13.5 - 3.5 * oa_drive)
            if self._heart_bout_s >= t_antero:
                self._heart_direction = -1.0
                self._heart_bout_s = 0.0
        else:
            if self._heart_bout_s >= 4.8:
                self._heart_direction = 1.0
                self._heart_bout_s = 0.0

        retro_mult = 1.24 if self._heart_direction < 0.0 else 1.0
        hr_base = (float(p["hr_rest_hz"]) - (float(p["hr_sleep_drop_hz"]) if is_sleeping else 0.0)) * (q10_metab ** 0.55)
        hr_raw = (
            hr_base
            + float(p["hr_oa_gain_hz"]) * oa_drive
            + float(p["hr_crz_gain_hz"]) * crz_drive
            + float(p["hr_loco_gain_hz"]) * loco_drive
            + float(p["hr_circadian_gain_hz"]) * arousal_d
        ) * retro_mult * (1.0 - 0.72 * self._chill_coma_state)
        hr_lo = 0.25 if self._chill_coma_state > 0.10 else float(p["hr_min_hz"]) * 0.65
        hr_target = _clamp(hr_raw, hr_lo, float(p["hr_max_hz"]) * 1.55)
        self._heart_rate_hz = self._q_hr * self._heart_rate_hz + (1.0 - self._q_hr) * hr_target
        self._cardiac_phase_rad = (
            self._cardiac_phase_rad + 2.0 * math.pi * self._heart_rate_hz * dt_s
        ) % (2.0 * math.pi)
        self._update_pressure()

        self._sim_time_ms += dt_ms
        return self.summary_metrics() if return_metrics else {}

    # -----------------------------------------------------------------------
    # Zero-Drift Pickle-Free Serialization (Exact 94-Scalar Core + Additive v1.4 Vectors)
    # -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Serialize complete visceral, endocrine, circadian, SEZ CPG, immune/JH/thermal & female state (`0.0` drift)."""
        vec = torch.tensor(
            [float(getattr(self, k)) for k in _STATE_SCALAR_KEYS],
            dtype=torch.float64,
        )
        sez_vec = torch.tensor(
            [float(getattr(self, k)) for k in _SEZ_CPG_KEYS],
            dtype=torch.float64,
        )
        imm_vec = torch.tensor(
            [float(getattr(self, k)) for k in _IMMUNE_EE_JH_KEYS],
            dtype=torch.float64,
        )
        fem_vec = torch.tensor(
            [float(getattr(self, k)) for k in _FEMALE_REPRO_KEYS],
            dtype=torch.float64,
        )
        out: dict[str, Any] = {
            "num_neurons": int(self.num_neurons),
            "state_vec": vec,
            "sez_cpg_vec": sez_vec,
            "immune_ee_jh_vec": imm_vec,
            "female_repro_vec": fem_vec,
            "cached_has_peptides": torch.tensor([1 if self._cached_has_peptides else 0], dtype=torch.int8),
        }
        if self._cached_neural_batch is not None:
            # Self-delimiting bridge trailer preserves 0.0 drift even through v1.3 2-key checkpoint callers,
            # while explicit sez_cpg_vec / immune_ee_jh_vec / female_repro_vec keys always take precedence.
            bridged = (
                list(self._cached_neural_batch)
                + [_V14_BRIDGE_MAGIC]
                + [float(getattr(self, k)) for k in _SEZ_CPG_KEYS]
                + [float(getattr(self, k)) for k in _IMMUNE_EE_JH_KEYS]
                + [float(getattr(self, k)) for k in _FEMALE_REPRO_KEYS]
            )
            out["cached_neural_batch"] = torch.tensor(bridged, dtype=torch.float64)
        for k in _STATE_SCALAR_KEYS:
            out[k.lstrip("_")] = float(getattr(self, k))
        return out

    def _migrate_v13_to_v14_state_extensions(self) -> None:
        """Initialize v1.4 SEZ CPG, EE/immune/JH/20E/thermal & female repro extensions coherently from v1.2/v1.3."""
        self._cib_vol_nL = 0.0
        self._cib_phase_state = 0.0
        self._cib_pump_hz = 0.0
        self._cib_phase_rad = 0.0
        self._mn11_rate_hz = self._cib_rate_hz
        self._mn12_rate_hz = self._cib_rate_hz
        self._fdg_rate_hz = 0.0
        self._in1_rate_hz = 0.0
        self._in1_persist_drive = 0.0
        self._hugin_rate_hz = 0.0
        self._satiety_shutoff = _clamp(0.85 * self._compute_crop_stretch(), 0.0, 1.0)
        self._cib_phase_timer_ms = 0.0
        self._sez_mn11_drive = 0.0
        self._sez_mn12_drive = 0.0
        self._crop_protein_nL = 0.0
        self._midgut_aa = 0.0
        self._ee_dh31 = 0.0
        self._ee_astc = _clamp(
            0.65 * (1.0 - self._energy_reserve) + 0.35 * (1.0 - self._protein_aa_reserve),
            0.0,
            1.0,
        )
        self._ee_tk = 0.0
        self._pathogen_gpos = 0.0
        self._pathogen_gneg = 0.0
        self._toll_dif = 0.0
        self._imd_relish = 0.0
        self._amp_drosomycin = 0.0
        self._amp_diptericin = 0.0
        self._nemuri_level = 0.0
        self._upd3_cytokine = 0.0
        self._adult_age_days = 5.0
        self._social_experience = 0.50
        self._jh_hormone = self._compute_jh_target()
        self._ecdysone_20e = 0.12
        self._hemolymph_k_mM = 15.0
        self._cold_exposure_s = 0.0
        self._chill_coma_state = 0.0
        self._hsp70_level = 0.0
        self._endocrine_speedup = 1.0
        self._sex_peptide_level = 0.0
        self._egg_load = 0.65 if self.sex == "female" else 0.0
        self._eggs_laid = 0.0
        self._oviposition_refractory_ms = 0.0
        self._spr_sag_silencing = 0.0
        self._mating_count = 0.0

    def _migrate_v12_state_extensions(self) -> None:
        """Initialize v1.3 3-compartment & dual-clock extensions coherently from loaded v1.2 fields."""
        e = _clamp(float(self._energy_reserve), 0.0, 1.0)
        self._trehalose_head_mM = 60.0 * e
        self._trehalose_thorax_mM = 60.0 * e
        self._trehalose_abdomen_mM = 60.0 * e
        self._glucose_head_mM = 3.0 * e
        self._glucose_thorax_mM = 3.0 * e
        self._glucose_abdomen_mM = 3.0 * e
        self._ilp_head = self._insulin_dilp
        self._ilp_thorax = self._insulin_dilp
        self._ilp_abdomen = self._insulin_dilp
        self._akh_head = self._akh_hormone
        self._akh_thorax = self._akh_hormone
        self._akh_abdomen = self._akh_hormone
        self._crz_head = 0.0
        self._crz_thorax = 0.0
        self._crz_abdomen = 0.0
        self._po2_head_kPa = self._tracheal_po2_kPa
        self._po2_thorax_kPa = self._tracheal_po2_kPa
        self._po2_abdomen_kPa = self._tracheal_po2_kPa
        self._pco2_head_kPa = self._tracheal_pco2_kPa
        self._pco2_thorax_kPa = self._tracheal_pco2_kPa
        self._pco2_abdomen_kPa = self._tracheal_pco2_kPa
        self._spiracle_open_thorax = self._spiracle_open
        self._spiracle_open_abdomen = self._spiracle_open
        self._hemolymph_flow_nL_s = self._compute_hemolymph_flow_nL_s()
        two_pi = 2.0 * math.pi
        zt = float(self._circadian_hour) % 24.0
        self._light_on_h = 0.0
        self._light_off_h = 12.0
        self._photoperiod_mode_id = 0.0
        self._zt_external_h = zt
        self._theta_m_rad = ((two_pi / 24.0) * zt) % two_pi
        self._theta_e_rad = ((two_pi / 24.0) * (zt - 12.0)) % two_pi
        self._amp_m = 1.0
        self._amp_e = 1.0
        self._light_fast_ema = 0.8 if zt < 12.0 else 0.0
        self._light_ll_ema = 0.5
        self._siesta_drive = 0.0
        self._itp_clock_drive = self._lnd_drive

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete visceral, endocrine, circadian, SEZ CPG, immune/JH/thermal & female state (`0.0` drift)."""
        if "num_neurons" in state and int(state["num_neurons"]) != self.num_neurons:
            raise ValueError(
                f"VisceraEndocrineCircadianEngine neuron count mismatch: "
                f"state has {state['num_neurons']}, engine has {self.num_neurons}"
            )
        is_legacy_v12 = False
        if "state_vec" in state:
            vec = state["state_vec"].detach().cpu().to(dtype=torch.float64).tolist()
            if len(vec) == len(_STATE_SCALAR_KEYS):
                for k, val in zip(_STATE_SCALAR_KEYS, vec):
                    setattr(self, k, float(val))
            elif len(vec) == _V12_STATE_SCALAR_COUNT:
                # Legacy v1.2.0 checkpoint (55 scalars): load prefix and auto-migrate v1.3 + v1.4 fields
                is_legacy_v12 = True
                for k, val in zip(_STATE_SCALAR_KEYS[:_V12_STATE_SCALAR_COUNT], vec):
                    setattr(self, k, float(val))
                self._migrate_v12_state_extensions()
            else:
                raise ValueError(
                    f"state_vec length mismatch: got {len(vec)}, expected {len(_STATE_SCALAR_KEYS)} "
                    f"(or legacy {_V12_STATE_SCALAR_COUNT})"
                )
        else:
            has_v13 = "temp_head_c" in state
            for k in _STATE_SCALAR_KEYS:
                pub_k = k.lstrip("_")
                if pub_k in state:
                    setattr(self, k, float(state[pub_k]))
            if not has_v13:
                is_legacy_v12 = True
                self._migrate_v12_state_extensions()

        # Always start v1.4 extensions from coherent defaults, then overlay explicit or bridged v1.4 vectors
        self._migrate_v13_to_v14_state_extensions()

        # Parse cached_neural_batch & check for optional self-delimiting v1.4 bridge trailer
        bridged_v14: list[float] | None = None
        ext_len = len(_SEZ_CPG_KEYS) + len(_IMMUNE_EE_JH_KEYS) + len(_FEMALE_REPRO_KEYS)
        if "cached_neural_batch" in state:
            raw_batch = [
                float(x) for x in state["cached_neural_batch"].detach().cpu().to(dtype=torch.float64).tolist()
            ]
            if len(raw_batch) >= ext_len + 1 and raw_batch[-(ext_len + 1)] == _V14_BRIDGE_MAGIC:
                batch = raw_batch[: -(ext_len + 1)]
                if not is_legacy_v12:
                    bridged_v14 = raw_batch[-ext_len:]
            else:
                batch = raw_batch
            self._cached_neural_batch = batch
            if "cached_has_peptides" in state:
                chp = state["cached_has_peptides"]
                self._cached_has_peptides = bool(int(chp.reshape(-1)[0].item()) != 0)
            else:
                self._cached_has_peptides = len(batch) >= 17
        else:
            self._cached_neural_batch = None
            if "cached_has_peptides" in state:
                chp = state["cached_has_peptides"]
                self._cached_has_peptides = bool(int(chp.reshape(-1)[0].item()) != 0)
            else:
                self._cached_has_peptides = False

        has_explicit_v14 = (
            "sez_cpg_vec" in state or "immune_ee_jh_vec" in state or "female_repro_vec" in state
        )
        if has_explicit_v14:
            if "sez_cpg_vec" in state:
                sv = state["sez_cpg_vec"].detach().cpu().to(dtype=torch.float64).tolist()
                for k, val in zip(_SEZ_CPG_KEYS, sv):
                    setattr(self, k, float(val))
            if "immune_ee_jh_vec" in state:
                iv = state["immune_ee_jh_vec"].detach().cpu().to(dtype=torch.float64).tolist()
                for k, val in zip(_IMMUNE_EE_JH_KEYS, iv):
                    setattr(self, k, float(val))
            if "female_repro_vec" in state:
                fv = state["female_repro_vec"].detach().cpu().to(dtype=torch.float64).tolist()
                for k, val in zip(_FEMALE_REPRO_KEYS, fv):
                    setattr(self, k, float(val))
        elif bridged_v14 is not None:
            n_s = len(_SEZ_CPG_KEYS)
            n_i = len(_IMMUNE_EE_JH_KEYS)
            for k, val in zip(_SEZ_CPG_KEYS, bridged_v14[:n_s]):
                setattr(self, k, float(val))
            for k, val in zip(_IMMUNE_EE_JH_KEYS, bridged_v14[n_s : n_s + n_i]):
                setattr(self, k, float(val))
            for k, val in zip(_FEMALE_REPRO_KEYS, bridged_v14[n_s + n_i :]):
                setattr(self, k, float(val))
        # Recompute instantaneous anti-phase MN11/MN12 readout drives coherently from restored sez_cpg_vec
        is_pumping = (self._cib_pump_hz > 0.05) and (
            self._cib_phase_timer_ms > 0.0
            or (self._cib_vol_nL > 0.01 and self._in1_persist_drive > 0.05)
        )
        if is_pumping:
            anorexia_g = 1.0 - 0.65 * self._upd3_cytokine
            coma_g = 1.0 - 0.95 * self._chill_coma_state
            cpg_in1 = 0.65 * self._in1_persist_drive * (1.0 - self._satiety_shutoff) * anorexia_g * coma_g
            cpg_pump = _clamp(self._cib_pump_hz / 6.0, 0.0, 1.0) * (1.0 - self._satiety_shutoff) * anorexia_g * coma_g
            cpg_est = _clamp(max(cpg_in1, cpg_pump), 0.0, 1.0)
            if cpg_est > 0.06:
                if self._cib_phase_state < 0.5:
                    frac = _clamp(self._cib_phase_rad / math.pi, 0.0, 1.0)
                    env = min(1.0, 0.35 + 1.35 * math.sin(math.pi * frac))
                    self._sez_mn12_drive = cpg_est * env
                    self._sez_mn11_drive = 0.0
                else:
                    frac = _clamp((self._cib_phase_rad - math.pi) / math.pi, 0.0, 1.0)
                    env = min(1.0, 0.35 + 1.35 * math.sin(math.pi * frac))
                    self._sez_mn11_drive = cpg_est * env
                    self._sez_mn12_drive = 0.0
            else:
                self._sez_mn11_drive = 0.0
                self._sez_mn12_drive = 0.0
        else:
            self._sez_mn11_drive = 0.0
            self._sez_mn12_drive = 0.0
