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

# Ordered float64 scalar state keys for exact 0.0-drift serialization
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
)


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
        **param_overrides: float,
    ) -> None:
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

        # Combined LNv (s-LNv + l-LNv) and motor (loco DN + leg MN) tensors for fast single-batch readout
        lnv_cat = np.unique(np.concatenate([circuits["s_lnv"], circuits["l_lnv"]])).astype(np.int64)
        self._lnv_all_indices = torch.from_numpy(lnv_cat).to(device=dev, dtype=torch.long)
        motor_cat = np.unique(np.concatenate([circuits["loco_dn"], circuits["leg_mn"]])).astype(
            np.int64
        )
        self._motor_all_indices = torch.from_numpy(motor_cat).to(device=dev, dtype=torch.long)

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
        self._body_temp_c: float = 23.0
        self._tracheal_po2_kPa: float = 18.0
        self._tracheal_pco2_kPa: float = 2.5
        self._spiracle_open: float = 0.06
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
        self._cached_neural_batch: list[float] | None = None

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
        dilp_tgt = _clamp(
            0.52 * energy + 0.38 * self._ccha2_hormone + 0.20 * self._incretin_npf + 0.15 * ipc_norm,
            0.0,
            1.0,
        )
        akh_tgt = _clamp(
            0.85 * hunger + 0.20 * (1.0 - dilp_tgt) - 0.10 * self._ccha2_hormone, 0.0, 1.0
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
    ) -> tuple[float, float, float, float, float, float, float]:
        period = float(self.params["circadian_period_h"])
        s_lnv_d = _circ_gaussian(zt_h, 1.0, 2.6, period)
        l_lnv_d = _clamp(0.65 * _circ_gaussian(zt_h, 1.5, 3.0, period) + 0.35 * light_level, 0.0, 1.0)
        lnd_d = _circ_gaussian(zt_h, 11.5, 2.6, period)
        dn1p_d = _circ_gaussian(zt_h, 16.5, 3.2, period)

        pdf_tgt = _clamp(0.80 * s_lnv_d + 0.15 * l_lnv_d + 0.15 * lnv_norm, 0.0, 1.0)
        dn1p_sleep = _clamp(0.85 * dn1p_d + 0.15 * dn1p_norm, 0.0, 1.0)

        # Bimodal crepuscular Drosophila locomotor arousal (Morning ZT 0.5 & Evening ZT 12.0)
        m_peak = _circ_gaussian(zt_h, 0.5, 2.2, period)
        e_peak = _circ_gaussian(zt_h, 12.0, 2.4, period)
        arousal = _clamp(0.15 + 0.85 * max(m_peak, e_peak) - 0.15 * dn1p_d, 0.0, 1.0)
        return s_lnv_d, l_lnv_d, lnd_d, dn1p_d, pdf_tgt, dn1p_sleep, arousal

    def _equilibrate_endocrine(self) -> None:
        h = self.hunger_drive
        e = self._energy_reserve
        cs = self._compute_crop_stretch()
        self._ccha2_hormone = _clamp(0.45 * e, 0.0, 1.0)
        self._incretin_npf = 0.0
        self._asta_gut_hormone = _clamp(0.25 * e, 0.0, 1.0)
        dilp_t, akh_t, dnpf_t, snpf_t = self._compute_endocrine_targets(h, e, cs, 0.0, 0.0)
        self._insulin_dilp = dilp_t
        self._akh_hormone = akh_t
        self._dnpf_level = dnpf_t
        self._snpf_level = snpf_t

    def _equilibrate_circadian(self, light_level: float = 0.5) -> None:
        zt = self._circadian_hour
        self._per_mrna, self._per_tim_protein, self._per_tim_nuclear = _goodwin_equilibrium_at_zt(zt)
        s_lnv_d, _, lnd_d, _, pdf_t, dn1p_slp, arousal = self._compute_circadian_drives(
            zt, light_level
        )
        self._s_lnv_drive = s_lnv_d
        self._lnd_drive = lnd_d
        self._pdf_level = pdf_t
        self._dn1p_sleep_drive = dn1p_slp
        self._circadian_arousal_drive = arousal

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
        """Biologically scaled appetitive food/reward gain (`0.35` stuffed -> `1.65` hungry), modulated by ISN reciprocity."""
        p = self.params
        g_min = float(p["motivation_gain_min"])
        g_span = float(p["motivation_gain_max"]) - g_min
        # Jourjine et al. (Cell 2016): high osmolality (Nanchung -> inhibits ISN) suppresses sugar feeding!
        isn_sugar_bias = 0.20 * self._akh_hormone - 0.25 * self.thirst_drive
        need = _clamp(
            0.80 * self.hunger_drive + 0.25 * self._akh_hormone + isn_sugar_bias - 0.35 * self._compute_crop_stretch(),
            0.0,
            1.0,
        )
        return g_min + g_span * need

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
        return _clamp(1.0 - self._protein_aa_reserve, 0.0, 1.0)

    @property
    def salt_hunger(self) -> float:
        """Sodium homeostasis hunger drive in `[0, 1]`."""
        return _clamp(1.0 - self._salt_na_reserve, 0.0, 1.0)

    @property
    def swallowing_gate(self) -> float:
        """Closed-loop `MN9` + `MN11/12` cibarial suction gate in `[0, 1]` opening internal `PhG` taste."""
        return float(self._swallowing_gate)

    @property
    def dh44_caloric_signal(self) -> float:
        """Post-ingestive `DH44` (`Glut1/K_ATP`) midgut D-glucose caloric nutrient signal in `[0, 1]`."""
        return float(self._dh44_activity)

    @property
    def body_temperature_c(self) -> float:
        """Live ectotherm body temperature (`C`) driving `MaleCNSEngine` $Q_{10}$ kinetics."""
        return float(self._body_temp_c)

    @property
    def tracheal_po2_kPa(self) -> float:
        return float(self._tracheal_po2_kPa)

    @property
    def tracheal_pco2_kPa(self) -> float:
        return float(self._tracheal_pco2_kPa)

    @property
    def spiracle_opening(self) -> float:
        return float(self._spiracle_open)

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

    def set_hunger(self, val: float) -> None:
        """Set internal hunger drive in `[0.0, 1.0]` and equilibrate visceral/endocrine state."""
        h = _clamp(float(val), 0.0, 1.0)
        self._energy_reserve = 1.0 - h
        # Coherent physical crop volume (`~300 nL` at h=0.45, `< 60 nL` starving, `> 520 nL` stuffed)
        crop_ref = float(self.params["crop_rest_nL"])
        self._crop_volume_nL = _clamp(
            crop_ref * ((1.0 - h) / 0.55),
            0.0,
            float(self.params["crop_capacity_nL"]) * 0.90,
        )
        self._crop_sugar_nL = 0.75 * self._crop_volume_nL
        self._crop_calorie_nL = self._crop_sugar_nL
        self._equilibrate_endocrine()

    def set_thirst(self, val: float) -> None:
        """Set internal osmotic thirst drive in `[0.0, 1.0]`."""
        th = _clamp(float(val), 0.0, 1.0)
        p = self.params
        self._osmolality_mOsm = float(p["osmolality_isotonic_mOsm"]) + (
            float(p["osmolality_thirst_span_mOsm"]) * th
        )
        self._update_pressure()

    def set_circadian_hour(self, zt_h: float) -> None:
        """Set circadian Zeitgeber hour in `[0.0, 24.0)` and align molecular/neural clock state."""
        period = float(self.params["circadian_period_h"])
        self._circadian_hour = float(zt_h) % period
        # Infer canonical photoperiod lighting (`ZT 0..12` day, `ZT 12..24` night) for equilibrium
        canon_light = 0.8 if self._circadian_hour < 12.0 else 0.0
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
        self._body_temp_c = 23.0
        self._tracheal_po2_kPa = 18.0
        self._tracheal_pco2_kPa = 2.5
        self._spiracle_open = 0.06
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

        self.set_hunger(self._initial_hunger)
        self.set_thirst(self._initial_thirst)
        self.set_circadian_hour(self._initial_zt_hour)

        self._heart_rate_hz = float(p["hr_rest_hz"])
        self._cardiac_phase_rad = 0.0
        self._update_pressure()
        self._sim_time_ms = 0.0
        self._cached_neural_batch = None

    @torch.no_grad()
    def _read_neural_activity_batch(self, eng: MaleCNSEngine) -> list[float]:
        """Single-transfer vectorized readout of all monitored populations (incl. graded HBeyelet!) & OA pools."""
        sp = eng.last_spikes
        gr = eng.graded_release
        z = self._zero_t

        def _mean(idx: torch.Tensor) -> torch.Tensor:
            return sp.index_select(0, idx).mean() if idx.numel() > 0 else z

        def _mean_any(idx: torch.Tensor) -> torch.Tensor:
            if idx.numel() == 0:
                return z
            return (sp.index_select(0, idx) + gr.index_select(0, idx)).mean()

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
        salt_mM_input: float = 0.0,
        bitter_input: float = 0.0,
        food_hardness: float = 0.20,
        muscle_power_uW: float = 0.0,
        ambient_temp_c: float = 23.0,
        humidity_rel: float = 0.55,
        light_level: float = 0.5,
        is_sleeping: bool = False,
        force_ingest: bool = False,
        peptides: Any = None,
        return_metrics: bool = True,
        sync_interval_ms: int = 1,
    ) -> dict[str, float]:
        """Advance viscera, hormones, 24h circadian clock & dorsal-vessel heart by 1 ms.

        Reads live neural spiking and octopamine levels from `engine`, integrates all
        physiological ODEs in float64, injects resulting visceral/endocrine/circadian
        conductances into `engine` for the next 1 ms step, and returns scalar telemetry.
        """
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

        # Single-transfer readout of live neural spikes & wireless octopamine pools
        step_idx = int(round(self._sim_time_ms / max(dt_ms, 1e-6)))
        if (
            sync_interval_ms <= 1
            or self._cached_neural_batch is None
            or (step_idx % int(sync_interval_ms)) == 0
        ):
            self._cached_neural_batch = self._read_neural_activity_batch(eng)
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
        ) = self._cached_neural_batch

        # Ectotherm Body Temperature Balance & Live MaleCNSEngine Q10 Coupling (tau_thermal ~ 1.8 s for 0.82 mg fly!)
        p_musc = max(0.0, float(muscle_power_uW))
        flight_heat_c = 1.2 * _clamp(self._loco_rate_hz / 40.0, 0.0, 1.5) + _clamp(0.085 * p_musc, 0.0, 3.2)
        t_amb = _clamp(float(ambient_temp_c), 2.0, 46.0)
        q_temp = math.exp(-dt_s / 1.8)
        self._body_temp_c = q_temp * self._body_temp_c + (1.0 - q_temp) * (t_amb + flight_heat_c)
        if hasattr(eng, "set_body_temperature_c") and abs(self._body_temp_c - float(getattr(eng, "body_temp_c", 23.0))) > 0.03:
            eng.set_body_temperature_c(self._body_temp_c)
        q10_metab = 2.15 ** ((self._body_temp_c - 23.0) / 10.0)

        # Update population firing-rate EMAs (Hz)
        self._mn9_rate_hz = q_r * self._mn9_rate_hz + one_minus_q_r * (mn9_sp * inv_dt_s)
        self._cib_rate_hz = q_r * self._cib_rate_hz + one_minus_q_r * (cib_sp * inv_dt_s)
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
        # 1. Closed-Loop MN9 Reach + MN11/12 Cibarial Suction + Dh44 Caloric Sensing
        # -------------------------------------------------------------------
        crop_cap = float(p["crop_capacity_nL"])
        room_frac = _clamp((crop_cap - self._crop_volume_nL) / 150.0, 0.0, 1.0)
        crop_stretch_pre = self._compute_crop_stretch()

        # Gustatory-cibarial motor reflex when palatable nutrient contacts labellum (vetoed by bitter or hard substrate!)
        bitter_veto = _clamp(1.0 - 1.35 * max(0.0, float(bitter_input)), 0.0, 1.0)
        hard_veto = _clamp(1.0 - 0.85 * max(0.0, float(food_hardness) - 0.55) / 0.45, 0.15, 1.0)
        palatable_drive = (
            max(
                sugar_in * (1.0 - 0.7 * crop_stretch_pre),
                water_in * (0.4 + 0.8 * self.thirst_drive),
                float(amino_acid_input) * self.protein_hunger,
            )
            * bitter_veto
            * hard_veto
        )
        if (not is_sleeping) and palatable_drive > 0.05:
            if self.mn9_indices.numel() > 0:
                eng.add_external_conductance(self.mn9_indices, g_exc_nS=1.55 * palatable_drive)
            if self.cibarial_mn_indices.numel() > 0:
                eng.add_external_conductance(self.cibarial_mn_indices, g_exc_nS=1.75 * palatable_drive)

        # Strictly closed-loop volumetric suction: 0.0 nL/s when MN9 & MN11/12 are silent (`force_ingest=False`)!
        mn9_act = _clamp(self._mn9_rate_hz / float(p["mn9_pump_rate_ref_hz"]) + 0.8 * mn9_sp, 0.0, 1.5)
        cib_act = _clamp(self._cib_rate_hz / 28.0 + 0.9 * cib_sp, 0.0, 1.5) if self.cibarial_mn_indices.numel() > 0 else mn9_act
        if force_ingest:
            pump_gate = 1.5
        else:
            pump_gate = _clamp(1.35 * min(max(mn9_act, 0.35 * cib_act), max(cib_act, 0.45 * mn9_act)) * 2.0, 0.0, 3.2)
        self._swallowing_gate = _clamp(pump_gate / 1.5, 0.0, 1.0)

        base_rate = float(p["ingest_base_nL_per_s"]) * pump_gate * room_frac * dt_s
        cal_dens = 1.0 if caloric_density is None else _clamp(float(caloric_density), 0.0, 2.0)
        aa_in = _clamp(float(amino_acid_input), 0.0, 1.0)
        salt_norm = _clamp(float(salt_mM_input) / 100.0, 0.0, 1.5) if float(salt_mM_input) <= 180.0 else 0.0

        sugar_ingest_nL = sugar_in * base_rate
        calorie_ingest_nL = sugar_ingest_nL * cal_dens
        water_ingest_nL = water_in * base_rate
        aa_ingest_nL = aa_in * base_rate
        total_ingest_nL = sugar_ingest_nL + water_ingest_nL + 0.5 * aa_ingest_nL

        # Gut peristalsis absorbs crop contents into midgut hexose -> hemolymph trehalose
        fullness = _clamp(self._crop_volume_nL / crop_cap, 0.0, 1.0)
        k_peri = (
            float(p["peristalsis_rest_rate_s"])
            + (float(p["peristalsis_full_rate_s"]) - float(p["peristalsis_rest_rate_s"])) * fullness
        ) * min(2.0, q10_metab)
        d_vol_empty_nL = k_peri * self._crop_volume_nL * dt_s
        sugar_conc = self._crop_sugar_nL / self._crop_volume_nL if self._crop_volume_nL > 1e-6 else 0.0
        cal_conc = self._crop_calorie_nL / self._crop_volume_nL if self._crop_volume_nL > 1e-6 else 0.0
        d_sugar_absorb_nL = min(self._crop_sugar_nL, d_vol_empty_nL * sugar_conc)
        d_cal_absorb_nL = min(self._crop_calorie_nL, d_vol_empty_nL * cal_conc)

        self._crop_volume_nL = _clamp(self._crop_volume_nL + total_ingest_nL - d_vol_empty_nL, 0.0, crop_cap)
        self._crop_sugar_nL = _clamp(self._crop_sugar_nL + sugar_ingest_nL - d_sugar_absorb_nL, 0.0, self._crop_volume_nL)
        self._crop_calorie_nL = _clamp(self._crop_calorie_nL + calorie_ingest_nL - d_cal_absorb_nL, 0.0, self._crop_volume_nL)

        # Delayed Midgut D-Glucose -> 6 DH44 (Glut1/K_ATP) Brain Caloric Sensors -> PAM11 (alpha1) LTM Wave (Dus 2015; Musso 2015)
        self._midgut_hexose = _clamp(
            self._midgut_hexose * math.exp(-dt_s / 6.0) + 0.065 * calorie_ingest_nL + 0.14 * d_cal_absorb_nL,
            0.0,
            2.5,
        )
        dh44_tgt = self._midgut_hexose / (0.28 + self._midgut_hexose)
        self._dh44_activity = self._dh44_activity * math.exp(-dt_s / 1.5) + (1.0 - math.exp(-dt_s / 1.5)) * dh44_tgt
        if self._dh44_activity > 0.03:
            if self.dh44_indices.numel() > 0:
                eng.add_external_conductance(self.dh44_indices, g_exc_nS=1.85 * self._dh44_activity)
            if self.pam11_indices.numel() > 0:
                eng.add_external_conductance(self.pam11_indices, g_exc_nS=1.65 * self._dh44_activity)

        # Macronutrient homeostasis: Protein (CNMa + PPM1201 -> FB4 yeast diet switch; Münch 2022) & Salt
        self._protein_aa_reserve = _clamp(self._protein_aa_reserve + 0.0045 * aa_ingest_nL - 0.0005 * q10_metab * dt_s, 0.0, 1.0)
        self._salt_na_reserve = _clamp(self._salt_na_reserve + 0.0040 * salt_norm * base_rate - 0.0004 * q10_metab * dt_s, 0.0, 1.0)
        if self.protein_hunger > 0.45:
            p_exc = (self.protein_hunger - 0.45) / 0.55
            if self.ppm1201_indices.numel() > 0:
                eng.add_external_conductance(self.ppm1201_indices, g_exc_nS=1.35 * p_exc)
            if self.fb4_indices.numel() > 0:
                eng.add_external_conductance(self.fb4_indices, g_exc_nS=0.75 * p_exc)

        # ISN (4 Interoceptive SEZ Neurons): AKH excites, Nanchung osmolality inhibits (Jourjine Cell 2016)
        if self.isn_indices.numel() > 0:
            g_isn_exc = 1.15 * self._akh_hormone
            g_isn_inh = 1.35 * self.thirst_drive
            eng.add_external_conductance(
                self.isn_indices,
                g_exc_nS=g_isn_exc if g_isn_exc > 0.02 else None,
                g_inh_nS=g_isn_inh if g_isn_inh > 0.02 else None,
            )

        # Enteroendocrine & Fat-Body Nutrient Hormones: CCHa2, incretin NPF, and AstA (zero response to non-caloric water!)
        hex_norm = self._midgut_hexose / (0.35 + self._midgut_hexose)
        aa_flux = _clamp((aa_ingest_nL / max(dt_s, 1e-6)) / 120.0, 0.0, 1.0)
        ccha2_tgt = _clamp(
            0.45 * self._energy_reserve
            + 0.44 * hex_norm
            + 0.30 * aa_flux
            + 0.15 * max(0.0, self._protein_aa_reserve - 0.65),
            0.0,
            1.0,
        )
        incretin_tgt = _clamp(0.65 * hex_norm + 0.25 * self._dh44_activity, 0.0, 1.0)
        asta_tgt = _clamp(0.50 * hex_norm + 0.35 * aa_flux + 0.25 * self._energy_reserve, 0.0, 1.0)
        q_gut = math.exp(-dt_s / 0.32)
        self._ccha2_hormone = q_gut * self._ccha2_hormone + (1.0 - q_gut) * ccha2_tgt
        self._incretin_npf = q_gut * self._incretin_npf + (1.0 - q_gut) * incretin_tgt
        self._asta_gut_hormone = q_gut * self._asta_gut_hormone + (1.0 - q_gut) * asta_tgt

        # Energy reserve update: strictly caloric absorption (`calorie_ingest_nL` + `d_cal_absorb_nL`) minus Q10 metabolic burn!
        metab_mult = (float(p["sleep_metabolic_factor"]) if is_sleeping else 1.0) * q10_metab
        d_energy_gain = (
            calorie_ingest_nL * float(p["sugar_fast_energy_per_nL"])
            + d_cal_absorb_nL * float(p["sugar_gut_energy_per_nL"])
        )
        metab_rate = (
            float(p["energy_basal_burn_s"])
            + float(p["energy_neural_burn_gain"]) * mean_cns_sp
            + float(p["energy_motor_burn_gain"]) * motor_sp
            + 0.00014 * p_musc
        ) * metab_mult
        d_energy_burn = metab_rate * dt_s
        self._energy_reserve = _clamp(self._energy_reserve + d_energy_gain - d_energy_burn, 0.0, 1.0)
        hunger = self.hunger_drive

        # Tracheal Gas-Exchange Valve (Hysteretic Resting DGC vs Flight/Locomotor Proportional Opening; Lehmann 2001; Hetz 2005)
        o2_cons_kPa_s = (0.35 + 14.0 * motor_sp + 4.5 * mean_cns_sp + 0.42 * p_musc) * metab_mult
        co2_prod_kPa_s = 0.88 * o2_cons_kPa_s
        if self._loco_rate_hz > 14.0 or p_musc > 3.5:
            # Continuous proportional aerobic valve during locomotion/flight (up to 12x conductance!)
            self._dgc_burst_flag = 1.0
            spir_tgt = _clamp(
                max(0.35 + 0.65 * (self._loco_rate_hz / 45.0), 0.32 + 0.68 * (p_musc / 26.0)),
                0.25,
                1.0,
            )
        else:
            # Resting Discontinuous Gas-Exchange Cycle (DGC): C-phase -> F-phase -> O-burst!
            if self._dgc_burst_flag > 0.5:
                if self._tracheal_pco2_kPa <= 1.8 and self._tracheal_po2_kPa >= 17.5:
                    self._dgc_burst_flag = 0.0
                spir_tgt = 0.78
            else:
                if self._tracheal_pco2_kPa >= 4.2 or self._tracheal_po2_kPa <= 6.5:
                    self._dgc_burst_flag = 1.0
                    spir_tgt = 0.78
                else:
                    # Closed / micro-flutter phase (~4 kPa hypoxic setpoint protects against ROS!)
                    spir_tgt = 0.02 if self._tracheal_po2_kPa > 9.0 else 0.10
        self._spiracle_open = _clamp(self._spiracle_open + (spir_tgt - self._spiracle_open) * min(1.0, dt_s / 0.12), 0.01, 1.0)
        g_diff_o2 = 0.18 + 2.40 * self._spiracle_open
        self._tracheal_po2_kPa = _clamp(self._tracheal_po2_kPa + (g_diff_o2 * (21.3 - self._tracheal_po2_kPa) - o2_cons_kPa_s) * dt_s, 0.5, 21.3)
        self._tracheal_pco2_kPa = _clamp(self._tracheal_pco2_kPa + (co2_prod_kPa_s - (1.25 * g_diff_o2) * (self._tracheal_pco2_kPa - 0.04)) * dt_s, 0.04, 15.0)
        if self.spiracle_mn_indices.numel() > 0 and self._spiracle_open > 0.15:
            eng.add_external_conductance(self.spiracle_mn_indices, g_exc_nS=1.2 * self._spiracle_open)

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
                eng.add_external_conductance(self.hgn1_indices, g_exc_nS=2.0)
            self._hindgut_fill = 0.12

        # Male pCd/NPF reproductive mating drive & Crz ejaculation burst -> dNPF reward + mating_refractory collapse (Tayler 2012; Thornquist 2020)
        pep_crz_occ = 0.0
        if peptides is not None and hasattr(peptides, "r_occ"):
            pep_crz_occ = float(peptides.r_occ[10].item())
        e_crz = max(pep_crz_occ, _clamp(self._crz_rate_hz / 35.0, 0.0, 1.0))
        self._mating_refractory = _clamp(
            self._mating_refractory * math.exp(-dt_s / 1800.0)
            + 3.4 * max(0.0, e_crz - 0.18) * (1.0 - self._mating_refractory) * dt_s,
            0.0,
            1.0,
        )
        m_rise = (0.0002 + 0.002 * pcd_sp) * (1.0 - self._mating_refractory)
        m_drop = (3.2 * self._mating_refractory + 1.8 * max(0.0, e_crz - 0.20)) * self._mating_drive
        self._mating_drive = _clamp(self._mating_drive + (m_rise - m_drop) * dt_s, 0.0, 1.0)
        if self._mating_drive > 0.25 and self.pc1_indices.numel() > 0:
            eng.add_external_conductance(self.pc1_indices, g_exc_nS=0.28 * (self._mating_drive - 0.25))
        if self._mating_refractory > 0.15:
            if self.dsk_indices.numel() > 0:
                eng.add_external_conductance(self.dsk_indices, g_exc_nS=0.65 * self._mating_refractory)
            if self.smpa_dan_indices.numel() > 0:
                eng.add_external_conductance(self.smpa_dan_indices, g_inh_nS=0.55 * self._mating_refractory)

        # Piezo ENS stretch mechanoreceptor signal (onset > 450 nL)
        crop_stretch = self._compute_crop_stretch()
        if crop_stretch > 1e-6:
            if self.ens_indices.numel() > 0:
                eng.add_external_conductance(
                    self.ens_indices,
                    g_exc_nS=float(p["ens_stretch_g_exc_nS"]) * crop_stretch,
                )
            if self.sez_satiety_indices.numel() > 0:
                eng.add_external_conductance(
                    self.sez_satiety_indices,
                    g_exc_nS=float(p["sez_satiety_g_exc_nS"]) * crop_stretch,
                )

        # -------------------------------------------------------------------
        # 2. Endocrine Motivation Gating (IPC dILP2/3/5 vs AKH + dNPF / sNPF)
        # -------------------------------------------------------------------
        ipc_norm = _clamp(self._ipc_rate_hz / 40.0, 0.0, 1.0)
        npf_norm = _clamp(self._npf_rate_hz / 40.0, 0.0, 1.0)
        dilp_tgt, akh_tgt, dnpf_tgt, snpf_tgt = self._compute_endocrine_targets(
            hunger, self._energy_reserve, crop_stretch, ipc_norm, npf_norm, e_crz=e_crz
        )

        self._insulin_dilp = self._q_dilp * self._insulin_dilp + (1.0 - self._q_dilp) * dilp_tgt
        self._akh_hormone = self._q_akh * self._akh_hormone + (1.0 - self._q_akh) * akh_tgt
        self._dnpf_level = self._q_dnpf * self._dnpf_level + (1.0 - self._q_dnpf) * dnpf_tgt
        self._snpf_level = self._q_snpf * self._snpf_level + (1.0 - self._q_snpf) * snpf_tgt

        # Caloric energy_reserve + CCHa2/incretin NPF drive real Pars Intercerebralis IPC neurons (zero water-stretch response!)
        ipc_drive = _clamp(0.55 * self._energy_reserve + 0.35 * self._ccha2_hormone + 0.20 * self._incretin_npf - 0.20, 0.0, 1.0)
        if self.ipc_indices.numel() > 0 and ipc_drive > 1e-6:
            eng.add_external_conductance(
                self.ipc_indices,
                g_exc_nS=float(p["ipc_glucose_g_exc_nS"]) * ipc_drive,
            )

        # Hungry sNPF presynaptic sensitization of appetitive ORNs (DM1, DM2, DM4, VM2)
        snpf_excess = max(0.0, self._snpf_level - float(p["snpf_orn_thresh"]))
        if self.appetitive_orn_indices.numel() > 0 and snpf_excess > 1e-6:
            eng.add_external_conductance(
                self.appetitive_orn_indices,
                g_exc_nS=float(p["snpf_orn_g_exc_nS"]) * snpf_excess,
            )

        # Hungry dNPF inhibits tonic MP1 (PPL101) brake; satiation restores MP1 brake
        if self.ppl101_indices.numel() > 0:
            g_inh_mp1 = float(p["dnpf_mp1_g_inh_nS"]) * self._dnpf_level
            satiety_brake = _clamp(
                0.65 * self._insulin_dilp + 0.35 * crop_stretch - 0.50 * self._dnpf_level,
                0.0,
                1.0,
            )
            g_exc_mp1 = float(p["satiety_mp1_g_exc_nS"]) * satiety_brake
            eng.add_external_conductance(
                self.ppl101_indices,
                g_exc_nS=g_exc_mp1 if g_exc_mp1 > 1e-6 else None,
                g_inh_nS=g_inh_mp1 if g_inh_mp1 > 1e-6 else None,
            )

        # Satiated state (high insulin_dilp + distended crop) inhibits MN9 (MN_PER) feeding
        if self.mn9_indices.numel() > 0:
            satiety_mn9 = _clamp(
                0.60 * crop_stretch + 0.40 * max(0.0, self._insulin_dilp - 0.45) / 0.55,
                0.0,
                1.0,
            )
            if satiety_mn9 > 1e-6:
                eng.add_external_conductance(
                    self.mn9_indices,
                    g_inh_nS=float(p["mn9_satiety_g_inh_nS"]) * satiety_mn9,
                )

        # Unify visceral endocrine hormone pools bidirectionally with NeuropeptideGPCRMatrix!
        if peptides is not None and hasattr(peptides, "c_pep"):
            cp = peptides.c_pep
            # Blend circulating visceral pools (`[0..1]`) into corresponding extracellular GPCR pools
            cp[27] = max(float(cp[27].item()), 0.65 * self._insulin_dilp)  # dILP2
            cp[28] = max(float(cp[28].item()), 0.60 * self._insulin_dilp)  # dILP3
            cp[29] = max(float(cp[29].item()), 0.55 * self._insulin_dilp)  # dILP5
            cp[30] = max(float(cp[30].item()), 0.70 * self._akh_hormone)   # AKH
            cp[1] = max(float(cp[1].item()), 0.55 * self._dnpf_level)      # dNPF
            cp[0] = max(float(cp[0].item()), 0.50 * self._snpf_level)      # sNPF
            cp[8] = max(float(cp[8].item()), 0.80 * self._dh44_activity)   # DH44
            cp[20] = max(float(cp[20].item()), 0.65 * self.protein_hunger) # CNMa
            cp[23] = max(float(cp[23].item()), 0.70 * self.thirst_drive)   # ITP
            cp[2] = max(float(cp[2].item()), 0.65 * self._pdf_level)       # PDF
            cp[3] = max(float(cp[3].item()), 0.55 * self._asta_gut_hormone) # AstA
            cp[17] = max(float(cp[17].item()), 0.65 * max(0.35 * self._asta_gut_hormone, self._mating_refractory)) # DSK
            cp[19] = max(float(cp[19].item()), 0.75 * self._ccha2_hormone) # CCHa2

        # -------------------------------------------------------------------
        # 3. 24-Hour Temperature-Compensated (Q10 ~ 1.02) PER/TIM & Neural Clock
        # -------------------------------------------------------------------
        period_h = float(p["circadian_period_h"])
        q10_clock = 1.02 ** ((self._body_temp_c - 23.0) / 10.0)
        dt_h = self.dt_h_base * self._circadian_speedup * q10_clock
        hb_norm = _clamp(self._hbeyelet_rate_hz / 40.0, 0.0, 1.0)
        light_eff = _clamp(light_in + 0.25 * hb_norm, 0.0, 1.0)

        # Cryptochrome / HBeyelet light Phase Response Curve (delays early night, advances late night)
        phi = (2.0 * math.pi * self._circadian_hour) / period_h
        night_gate = max(0.0, -math.sin(phi))
        prc_rad_per_h = float(p["cry_prc_gain_rad_per_h"]) * light_eff * night_gate * math.cos(phi)
        d_phi = ((2.0 * math.pi) / period_h + prc_rad_per_h) * dt_h
        self._circadian_hour = (self._circadian_hour + (d_phi * period_h) / (2.0 * math.pi)) % period_h

        # Goodwin-style PER/TIM molecular oscillator coupled to CRY light TIM degradation
        m_eq, p_eq, n_eq = _goodwin_equilibrium_at_zt(self._circadian_hour)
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

        # Clock neuron circadian drives, PDF neuropeptide & Process C sleep drive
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
        ) = self._compute_circadian_drives(
            self._circadian_hour, light_eff, lnv_norm=lnv_norm, dn1p_norm=dn1p_norm
        )
        self._s_lnv_drive = s_lnv_d
        self._lnd_drive = lnd_d
        self._pdf_level = self._q_pdf * self._pdf_level + (1.0 - self._q_pdf) * pdf_tgt
        self._dn1p_sleep_drive = dn1p_sleep
        self._circadian_arousal_drive = arousal_d

        # Drive real MaleCNS clock neuron populations (gracefully no-op if pruned on lite_6k)
        if self.s_lnv_indices.numel() > 0 and s_lnv_d > 0.02:
            eng.add_external_conductance(
                self.s_lnv_indices, g_exc_nS=float(p["clock_slnv_g_exc_nS"]) * s_lnv_d
            )
        if self.l_lnv_indices.numel() > 0 and l_lnv_d > 0.02:
            eng.add_external_conductance(
                self.l_lnv_indices, g_exc_nS=float(p["clock_llnv_g_exc_nS"]) * l_lnv_d
            )
        if self.lnd_indices.numel() > 0 and lnd_d > 0.02:
            eng.add_external_conductance(
                self.lnd_indices, g_exc_nS=float(p["clock_lnd_g_exc_nS"]) * lnd_d
            )
        if self.lpn_indices.numel() > 0:
            lpn_d = _circ_gaussian(self._circadian_hour, 14.0, 3.5, period_h)
            if lpn_d > 0.02:
                eng.add_external_conductance(
                    self.lpn_indices, g_exc_nS=float(p["clock_lpn_g_exc_nS"]) * lpn_d
                )
        if self.dn1a_indices.numel() > 0:
            dn1a_d = _circ_gaussian(self._circadian_hour, 20.0, 3.5, period_h)
            if dn1a_d > 0.02:
                eng.add_external_conductance(
                    self.dn1a_indices, g_exc_nS=float(p["clock_dn1a_g_exc_nS"]) * dn1a_d
                )
        if self.dn1p_indices.numel() > 0 and dn1p_d > 0.02:
            eng.add_external_conductance(
                self.dn1p_indices, g_exc_nS=float(p["clock_dn1p_g_exc_nS"]) * dn1p_d
            )

        # Couple Process C (DN1p nighttime sleep drive) into ER5 / ExR1 / dFB across ALL presets!
        if self.sleep_target_indices.numel() > 0 and dn1p_sleep > 0.05:
            eng.add_external_conductance(
                self.sleep_target_indices,
                g_exc_nS=float(p["clock_sleep_target_g_exc_nS"]) * dn1p_sleep,
            )

        # Mild crepuscular morning/evening locomotor arousal bias on waking forward DNs
        if (not is_sleeping) and self.dn_forward_indices.numel() > 0:
            crepuscular_excess = max(0.0, arousal_d - 0.45)
            if crepuscular_excess > 1e-6:
                eng.add_external_conductance(
                    self.dn_forward_indices,
                    g_exc_nS=float(p["clock_arousal_dn_g_exc_nS"]) * crepuscular_excess,
                )

        # -------------------------------------------------------------------
        # 4. Dorsal Vessel Cardiac Pacemaker & Hemolymph Hydraulic Pressure
        # -------------------------------------------------------------------
        oa_conc = max(
            0.5 * (c_oa_vuma1 + c_oa_optic),
            0.85 * c_oa_vuma1,
            0.85 * c_oa_optic,
        )
        oa_gpcr = oa_conc / (float(p["oa_k_half"]) + oa_conc) if oa_conc > 0.0 else 0.0
        oa_drive = _clamp(max(oa_gpcr, self._oa_rate_hz / 30.0), 0.0, 1.0)
        self._oa_drive = oa_drive

        crz_drive = _clamp(self._crz_rate_hz / 30.0, 0.0, 1.0)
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
        hr_target = _clamp(
            (
                hr_base
                + float(p["hr_oa_gain_hz"]) * oa_drive
                + float(p["hr_crz_gain_hz"]) * crz_drive
                + float(p["hr_loco_gain_hz"]) * loco_drive
                + float(p["hr_circadian_gain_hz"]) * arousal_d
            )
            * retro_mult,
            float(p["hr_min_hz"]) * 0.65,
            float(p["hr_max_hz"]) * 1.55,
        )
        self._heart_rate_hz = self._q_hr * self._heart_rate_hz + (1.0 - self._q_hr) * hr_target
        self._cardiac_phase_rad = (
            self._cardiac_phase_rad + 2.0 * math.pi * self._heart_rate_hz * dt_s
        ) % (2.0 * math.pi)
        self._update_pressure()

        self._sim_time_ms += dt_ms
        return self.summary_metrics() if return_metrics else {}

    # -----------------------------------------------------------------------
    # Zero-Drift Pickle-Free Serialization
    # -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Serialize complete visceral, endocrine, circadian & cardiac state (`0.0` drift, pickle-free)."""
        vec = torch.tensor(
            [float(getattr(self, k)) for k in _STATE_SCALAR_KEYS],
            dtype=torch.float64,
        )
        out: dict[str, Any] = {
            "num_neurons": int(self.num_neurons),
            "state_vec": vec,
        }
        if self._cached_neural_batch is not None:
            out["cached_neural_batch"] = torch.tensor(self._cached_neural_batch, dtype=torch.float64)
        for k in _STATE_SCALAR_KEYS:
            out[k.lstrip("_")] = float(getattr(self, k))
        return out

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete visceral, endocrine, circadian & cardiac state with exact `0.0` drift."""
        if "num_neurons" in state and int(state["num_neurons"]) != self.num_neurons:
            raise ValueError(
                f"VisceraEndocrineCircadianEngine neuron count mismatch: "
                f"state has {state['num_neurons']}, engine has {self.num_neurons}"
            )
        if "state_vec" in state:
            vec = state["state_vec"].detach().cpu().to(dtype=torch.float64).tolist()
            if len(vec) != len(_STATE_SCALAR_KEYS):
                raise ValueError(
                    f"state_vec length mismatch: got {len(vec)}, expected {len(_STATE_SCALAR_KEYS)}"
                )
            for k, val in zip(_STATE_SCALAR_KEYS, vec):
                setattr(self, k, float(val))
        else:
            for k in _STATE_SCALAR_KEYS:
                pub_k = k.lstrip("_")
                if pub_k in state:
                    setattr(self, k, float(state[pub_k]))
        if "cached_neural_batch" in state:
            self._cached_neural_batch = [
                float(x) for x in state["cached_neural_batch"].detach().cpu().to(dtype=torch.float64).tolist()
            ]
        else:
            self._cached_neural_batch = None
