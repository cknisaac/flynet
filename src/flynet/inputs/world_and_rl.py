"""Multi-modal chemosensory, thermo/hygro, tactile, and natural sensory RL port for FlyNet.

Implements `WorldAndNaturalRLPort`:
  1. **51-Glomerulus Nagel-Wilson Kinetic Olfaction**:
     - Two-step receptor binding + Ca2+/Orco Weber-Fechner adaptation ODE (`R*`) +
       35 ms differentiating filter across all 51 *Drosophila* olfactory glomeruli.
     - Built-in dictionary of 14 real biological odorant profiles from Hallem & Carlson (2006)
       and DoOR 2.0 (Münch & Galizia 2016): `"apple_cider_vinegar"`, `"banana_isoamyl_acetate"`,
       `"ethyl_acetate"`, `"ethyl_butyrate"`, `"benzaldehyde"`, `"3_octanol"`,
       `"4_methylcyclohexanol"`, `"geosmin"`, `"CO2"`, `"cVA_pheromone"`, `"ethanol"`, `"yeast"`,
       `"acetic_acid"`, `"putrescine"`.
     - Also accepts direct glomerulus names (`"DM1"`, `"DA1"`, `"DL5"`, `"V"`, `"VA1v"`, `"DC2"`,
       with or without `"ORN_"` prefix) OR raw `(51,)` numpy arrays.
  2. **Thermo/Hygro (`VP1-VP5`) & Tactile (`LgAG` / bristles)**:
     - Encodes `temperature_c` (cold `VP3` `< 20 C`, warm `VP2` `> 26 C`, cooling `VP1`),
       `humidity_rel` (`VP4` dry / `VP5` moist), and 6-leg external `tactile` contacts.
  3. **Natural Sensory Reinforcement Learning (`GRN / Nociceptor -> SEZ -> PAM / PPL1`)**:
     - Strictly biophysical conductance-based sensory pathways (ZERO artificial weight hacking):
       * Appetitive (`sugar > 0` or `water > 0`): excites `"GRN_sweet"` / `"GRN_water"` primary
         gustatory afferents and recruits the disynaptic `"SEZ"` appetitive relay onto `"PAM"`
         reward dopamine neurons (Burke et al. 2012; Huetteroth et al. 2015).
       * Aversive (`bitter > 0`, `heat_nociception > 0`, or `temperature_c >= 35.0`): excites
         `"GRN_bitter"` / `"nociceptor"` primary afferents and ascending aversive relays onto
         `"PPL1"` punishment dopamine neurons (Galili et al. 2014; Masek et al. 2015).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Canonical 51 Drosophila Olfactory Glomeruli & DoOR 2.0 / Hallem-Carlson Profiles
# ---------------------------------------------------------------------------

CANONICAL_51_GLOMERULI: tuple[str, ...] = (
    "D", "DA1", "DA2", "DA3", "DA4l", "DA4m",
    "DC1", "DC2", "DC3", "DC4",
    "DL1", "DL2d", "DL2v", "DL3", "DL4", "DL5",
    "DM1", "DM2", "DM3", "DM4", "DM5", "DM6",
    "DP1l", "DP1m",
    "V",
    "VA1d", "VA1v", "VA2", "VA3", "VA4", "VA5", "VA6", "VA7l", "VA7m",
    "VC1", "VC2", "VC3", "VC4", "VC5",
    "VL1", "VL2a", "VL2p",
    "VM1", "VM2", "VM3", "VM4", "VM5d", "VM5v", "VM6", "VM7d", "VM7v",
)
assert len(CANONICAL_51_GLOMERULI) == 51
GLOM_TO_IDX: dict[str, int] = {g: i for i, g in enumerate(CANONICAL_51_GLOMERULI)}
_GLOM_LOWER_TO_IDX: dict[str, int] = {g.lower(): i for i, g in enumerate(CANONICAL_51_GLOMERULI)}

# Clean-air spontaneous firing rates (Hz) per glomerulus (Hallem & Carlson 2006; Wilson 2013)
GLOM_SPONTANEOUS_HZ: dict[str, float] = {
    "DA2": 2.0, "V": 3.5, "DC4": 3.5, "DL4": 3.0, "DA4l": 3.5, "DA4m": 3.5, "VA5": 3.0,
    "DM1": 8.0, "DM2": 10.5, "DM3": 8.5, "DM4": 9.0, "DM5": 7.5, "DM6": 7.0,
    "VA2": 9.5, "VA3": 7.0, "VA4": 6.5, "VA6": 6.0, "VA7l": 6.0, "VA7m": 6.5,
    "VM2": 7.5, "VM3": 7.0, "VM5d": 8.5, "VM5v": 7.0, "VM6": 6.2, "VM7d": 9.0, "VM7v": 8.0,
    "DC1": 7.5, "DC2": 6.5, "DL1": 7.0, "DL2d": 5.5, "DL2v": 5.5, "DL5": 6.5, "D": 7.0,
    "VC1": 6.5, "VC2": 8.0, "VC3": 8.5, "VC4": 7.0, "DA3": 6.5,
    "VA1v": 16.0, "DA1": 12.0, "VA1d": 13.0, "DL3": 10.0, "DC3": 8.5,
    "VL1": 6.0, "VL2a": 8.0, "VL2p": 5.5, "VM1": 6.5, "VM4": 7.0,
    "DP1l": 6.0, "DP1m": 7.5, "VC5": 5.5,
}

# 14 Real Biological Odorant Profiles (Hallem & Carlson 2006; Münch & Galizia 2016 DoOR 2.0)
# Positive affinities = agonist excitation; negative affinities = inhibitory off-target suppression!
BIOLOGICAL_ODOR_PROFILES: dict[str, dict[str, float]] = {
    "apple_cider_vinegar": {
        "DM1": 0.95, "DM2": 0.85, "DM4": 0.82, "VA2": 0.78, "VM2": 0.68,
        "DP1m": 0.58, "DP1l": 0.52, "VM7d": 0.50, "VM7v": 0.44, "VC3": 0.42,
        "DM3": 0.38, "VM5d": 0.36, "DA2": -0.22,
    },
    "banana_isoamyl_acetate": {
        "DM2": 0.94, "DM3": 0.88, "VM5d": 0.82, "DM6": 0.76, "DM1": 0.72,
        "VM7d": 0.68, "VA2": 0.64, "VC3": 0.52, "VM2": 0.46, "VM5v": 0.44,
    },
    "ethyl_acetate": {
        "DM1": 0.96, "DM4": 0.88, "DM2": 0.78, "VA2": 0.68, "VM7d": 0.56,
        "VM5d": 0.48, "VM2": 0.42, "VC3": 0.35,
    },
    "ethyl_butyrate": {
        "DM2": 0.96, "VM5d": 0.90, "VM5v": 0.84, "DM1": 0.78, "DM6": 0.72,
        "VA2": 0.68, "DM3": 0.58, "VC3": 0.50, "VM2": 0.44,
    },
    "benzaldehyde": {
        "DC2": 0.90, "DL1": 0.86, "DL5": 0.80, "DM5": 0.68, "VA3": 0.62,
        "DL4": 0.42, "VA5": 0.38, "VC3": 0.36,
        # Classic Hallem & Carlson (2006) inhibitory off-target suppression below spontaneous baseline
        "DM4": -0.65, "VA2": -0.55, "VM2": -0.45,
    },
    "3_octanol": {
        "DC2": 0.92, "DM3": 0.84, "VM2": 0.76, "VM3": 0.70, "DL1": 0.64,
        "DM6": 0.58, "VA7l": 0.50, "VC1": 0.46, "DL5": 0.42, "DM2": 0.38,
    },
    "4_methylcyclohexanol": {
        "DC2": 0.86, "VM2": 0.82, "DM2": 0.74, "DL1": 0.68, "VC2": 0.64,
        "DM3": 0.58, "VA6": 0.54, "DM5": 0.48, "VM3": 0.42, "DL5": 0.36,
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
        # cis-Vaccenyl acetate pheromone Or67d -> DA1 + Or65a -> DL3 (Kurtovic et al. 2007)
        "DA1": 0.98, "DL3": 0.52, "VA1v": 0.18, "VA1d": 0.12,
    },
    "ethanol": {
        "VM7d": 0.88, "DM1": 0.76, "DM4": 0.72, "DM5": 0.60, "VM2": 0.54,
        "DP1m": 0.48, "VA2": 0.42, "VC3": 0.35,
    },
    "yeast": {
        "VC2": 0.92, "DC1": 0.88, "VA6": 0.84, "VM7v": 0.76, "DM2": 0.64,
        "DM1": 0.58, "VL1": 0.52, "VM4": 0.48, "VC4": 0.62, "VM5v": 0.56,
    },
    "acetic_acid": {
        "DC4": 0.90, "DP1m": 0.86, "DP1l": 0.80, "VL2a": 0.68, "DM1": 0.45,
    },
    "putrescine": {
        "VC5": 0.92, "VL1": 0.86, "VM4": 0.82, "VL2a": 0.74, "VM1": 0.60,
    },
}

_ODOR_PROFILE_LOWER: dict[str, dict[str, float]] = {
    k.lower(): v for k, v in BIOLOGICAL_ODOR_PROFILES.items()
}


def _canonical_glom_index(name: str) -> int | None:
    """Resolve `"DM1"`, `"ORN_DM1"`, `"dm1"`, or sub-glomerulus `"VM6l"` to `[0..50]`."""
    s = name.strip()
    if s.upper().startswith("ORN_"):
        s = s[4:]
    low = s.lower()
    if low in _GLOM_LOWER_TO_IDX:
        return _GLOM_LOWER_TO_IDX[low]
    if low.startswith("vm6"):
        return GLOM_TO_IDX["VM6"]
    return None


@dataclass
class WorldRLConfig:
    """Biophysical parameters for `WorldAndNaturalRLPort`."""

    ambient_world_noise: bool = True
    # Nagel-Wilson kinetic olfaction
    orn_k_on: float = 0.025
    orn_k_off: float = 2.0
    orn_tau_bind_ms: float = 8.0
    orn_tau_adapt_ms: float = 250.0
    orn_tau_rec_ms: float = 1800.0
    orn_tau_hp_ms: float = 35.0
    orn_g_exc_max_ns: float = 9.5
    orn_g_inh_supp_ns: float = 2.8

    # Thermo/Hygro VP1-VP5
    vp_g_exc_max_ns: float = 7.5
    vp_g_inh_max_ns: float = 2.2

    # Tactile 6-leg LgAG & bristles
    tactile_tau_adapt_ms: float = 40.0
    tactile_g_exc_max_ns: float = 7.5

    # Natural sensory RL (GRN / Nociceptor -> SEZ -> PAM / PPL1)
    grn_tau_rise_ms: float = 8.0
    grn_tau_decay_ms: float = 160.0
    sez_relay_tau_ms: float = 12.0
    grn_g_exc_max_ns: float = 11.5
    noci_g_exc_max_ns: float = 12.5
    sez_g_exc_max_ns: float = 8.5
    dan_pam_g_exc_max_ns: float = 9.5
    dan_ppl1_g_exc_max_ns: float = 10.5
    heat_nociception_threshold_c: float = 35.0


class WorldAndNaturalRLPort:
    """Olfaction (51 glom Nagel-Wilson), thermo/hygro (VP1-VP5), tactile, and natural sensory RL."""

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
            [GLOM_SPONTANEOUS_HZ.get(g, 6.5) for g in CANONICAL_51_GLOMERULI],
            dtype=np.float64,
        )
        # Resting baseline activity a_0 in (0, 1) and free-energy epsilon_0 per glomerulus
        self._a0 = np.clip(self._spont_hz / 165.0, 0.01, 0.20)
        self._eps0 = np.log((1.0 - self._a0) / self._a0)

        self._engine_cache_id: int | None = None
        self._orn_glom_indices: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(51)]
        self._bindings: dict[str, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed + 303)
        # 51-glomerulus Nagel-Wilson kinetic state
        self._r_star = self._a0.copy()         # Active bound receptor state R*
        self._orn_eps = self._eps0.copy()      # Ca2+/Orco Weber-Fechner adaptation free energy
        self._orn_a_bar = self._a0.copy()      # 35 ms differentiating filter baseline

        # Thermo/Hygro derivative filter state
        self._temp_lp = 23.0
        self._rh_lp = 0.55

        # 6-leg tactile adaptation state
        self._tactile_adapt = np.zeros(6, dtype=np.float64)

        # Natural sensory RL receptor & disynaptic SEZ relay states
        self._sweet_state = 0.0
        self._water_state = 0.0
        self._bitter_state = 0.0
        self._noci_state = 0.0
        self._sez_appetitive = 0.0
        self._sez_aversive = 0.0

    def _resolve_first_nonempty(self, engine: Any, queries: Sequence[str], side: str | None = None) -> np.ndarray:
        for q in queries:
            idx = np.asarray(engine.resolve_indices(q, side=side), dtype=np.int64)
            if len(idx) > 0:
                return idx
        return np.zeros(0, dtype=np.int64)

    def _ensure_engine_bindings(self, engine: Any) -> None:
        eid = id(engine)
        if self._engine_cache_id == eid:
            return
        self._engine_cache_id = eid

        # 1. ORN 51-glomerulus binding via engine.get_orn_glomerulus_map() + fallback
        self._orn_glom_indices = [np.zeros(0, dtype=np.int64) for _ in range(51)]
        gmap = engine.get_orn_glomerulus_map() if hasattr(engine, "get_orn_glomerulus_map") else {}
        mapped_count = 0
        if gmap:
            buckets: list[list[np.ndarray]] = [[] for _ in range(51)]
            for raw_name, arr in gmap.items():
                gi = _canonical_glom_index(str(raw_name))
                idx = np.asarray(arr, dtype=np.int64)
                if gi is not None and len(idx) > 0:
                    buckets[gi].append(idx)
                    mapped_count += len(idx)
            for gi in range(51):
                if buckets[gi]:
                    self._orn_glom_indices[gi] = np.unique(np.concatenate(buckets[gi]))

        if mapped_count == 0:
            all_orn = np.asarray(engine.resolve_indices("ORN"), dtype=np.int64)
            if len(all_orn) > 0:
                for gi in range(51):
                    self._orn_glom_indices[gi] = all_orn[gi::51]

        # 2. Thermo/Hygro VP1-VP5
        vp1 = self._resolve_first_nonempty(engine, ("VP1", "HRN_VP1", "TRN_VP1"))
        vp2 = self._resolve_first_nonempty(engine, ("VP2", "TRN_VP2", "thermo_warm"))
        vp3 = self._resolve_first_nonempty(engine, ("VP3", "TRN_VP3", "TRN_VP3a", "thermo_cold"))
        vp4 = self._resolve_first_nonempty(engine, ("VP4", "HRN_VP4", "hygro_dry"))
        vp5 = self._resolve_first_nonempty(engine, ("VP5", "HRN_VP5", "hygro_moist"))

        # 3. Tactile (tarsal LgAG + bristles BM)
        lgag_l = self._resolve_first_nonempty(engine, ("LgAG", "tarsal"), side="left")
        lgag_r = self._resolve_first_nonempty(engine, ("LgAG", "tarsal"), side="right")
        lgag_all = self._resolve_first_nonempty(engine, ("LgAG", "tarsal", "tactile"))
        bm_all = self._resolve_first_nonempty(engine, ("BM", "bristle", "mechanosensory"))

        # 4. Natural sensory RL primary afferents & disynaptic SEZ -> PAM / PPL1 relays
        grn_sweet = self._resolve_first_nonempty(engine, ("GRN_sweet", "GRN_sugar", "Gr5a", "Gr64f"))
        grn_water = self._resolve_first_nonempty(engine, ("GRN_water", "ppk28"))
        grn_bitter = self._resolve_first_nonempty(engine, ("GRN_bitter", "Gr66a"))
        nociceptor = self._resolve_first_nonempty(engine, ("nociceptor", "TrpA1", "ppk", "C4da"))
        sez = self._resolve_first_nonempty(engine, ("SEZ", "SEZ_relay", "GNG"))
        asc_noci = self._resolve_first_nonempty(engine, ("AN", "sensory_ascending"))
        pam = self._resolve_first_nonempty(engine, ("PAM", "PAM_DAN"))
        ppl1 = self._resolve_first_nonempty(engine, ("PPL1", "PPL1_DAN"))

        self._bindings = {
            "vp1": vp1, "vp2": vp2, "vp3": vp3, "vp4": vp4, "vp5": vp5,
            "lgag_l": lgag_l, "lgag_r": lgag_r, "lgag_all": lgag_all, "bm_all": bm_all,
            "grn_sweet": grn_sweet, "grn_water": grn_water,
            "grn_bitter": grn_bitter, "nociceptor": nociceptor,
            "sez": sez, "asc_noci": asc_noci,
            "pam": pam, "ppl1": ppl1,
        }

    def parse_odor_input(
        self,
        odor: np.ndarray | Mapping[str, float] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Parse `odor` into `(51,)` positive agonist & `(51,)` inhibitory antagonist vectors."""
        s_pos = np.zeros(51, dtype=np.float64)
        s_neg = np.zeros(51, dtype=np.float64)

        if self.cfg.ambient_world_noise:
            # Trace ambient room 400 ppm CO2 + gentle olfactory micro-turbulence
            s_pos[GLOM_TO_IDX["V"]] += 0.012
            s_pos += self._rng.uniform(0.0, 0.004, size=51)

        if odor is None:
            return s_pos, s_neg

        if isinstance(odor, Mapping):
            for key, raw_val in odor.items():
                val = float(raw_val)
                if not math.isfinite(val) or val == 0.0:
                    continue
                k_str = str(key).strip()
                # Check biological odorant profile first
                prof = BIOLOGICAL_ODOR_PROFILES.get(k_str) or _ODOR_PROFILE_LOWER.get(k_str.lower())
                if prof is not None:
                    conc = max(0.0, val)
                    for gname, aff in prof.items():
                        gi = _canonical_glom_index(gname)
                        if gi is not None:
                            if aff >= 0.0:
                                s_pos[gi] += conc * aff
                            else:
                                s_neg[gi] += conc * (-aff)
                    continue
                # Direct glomerulus name ("DM1", "DA1", "ORN_DL5", "V", "VA1v", "DC2", ...)
                gi = _canonical_glom_index(k_str)
                if gi is not None:
                    if val >= 0.0:
                        s_pos[gi] += val
                    else:
                        s_neg[gi] += -val
        else:
            arr = np.asarray(odor, dtype=np.float64).reshape(-1)
            n = min(len(arr), 51)
            vals = np.nan_to_num(arr[:n], nan=0.0, posinf=1.0, neginf=0.0)
            s_pos[:n] += np.maximum(0.0, vals)
            s_neg[:n] += np.maximum(0.0, -vals)

        return np.clip(s_pos, 0.0, 5.0), np.clip(s_neg, 0.0, 5.0)

    def _step_olfaction_1ms(
        self,
        engine: Any,
        odor: np.ndarray | Mapping[str, float] | None,
    ) -> dict[str, Any]:
        c = self.cfg
        s_pos, s_neg = self.parse_odor_input(odor)

        # Stage 1: Nagel-Wilson / Gorur-Shandilya two-step receptor binding + adaptation ODE (R*)
        ratio = (1.0 + s_pos / c.orn_k_off) / (1.0 + s_pos / c.orn_k_on)
        a_inf_exc = 1.0 / (1.0 + np.exp(np.clip(self._orn_eps, -12.0, 12.0)) * ratio)
        a_inh = 0.85 * (s_neg / (0.14 + s_neg)) * self._a0
        r_inf = np.clip(a_inf_exc - a_inh, 0.0, 1.0)

        a_bind = -math.expm1(-1.0 / c.orn_tau_bind_ms)
        self._r_star += a_bind * (r_inf - self._r_star)

        # Weber-Fechner Ca2+/Orco adaptation free-energy ODE
        d_eps = (
            2.6 * (self._r_star - self._a0)
            - (self._orn_eps - self._eps0) * (1000.0 / c.orn_tau_rec_ms)
        ) * (1.0 / c.orn_tau_adapt_ms)
        self._orn_eps = np.clip(self._orn_eps + d_eps, -4.0, 10.0)

        # Stage 2: Nagel-Wilson 35 ms differentiating filter
        a_hp = -math.expm1(-1.0 / c.orn_tau_hp_ms)
        self._orn_a_bar += a_hp * (self._r_star - self._orn_a_bar)
        drive = np.clip(self._r_star + 2.8 * (self._r_star - self._orn_a_bar), 0.0, 1.5)

        # Convert receptor drive relative to spontaneous baseline into g_exc / g_inh (nS)
        delta_drive = drive - self._a0
        g_exc_51 = np.clip(c.orn_g_exc_max_ns * np.maximum(0.0, drive), 0.0, 15.0)
        g_inh_51 = np.clip(c.orn_g_inh_supp_ns * np.maximum(0.0, -delta_drive / np.maximum(self._a0, 0.02)), 0.0, 6.0)

        n_driven = 0
        for gi in range(51):
            idx = self._orn_glom_indices[gi]
            if len(idx) == 0:
                continue
            ge = float(g_exc_51[gi])
            gi_val = float(g_inh_51[gi])
            if ge > 1e-4 or gi_val > 1e-4:
                engine.add_external_conductance(idx, g_exc_nS=ge, g_inh_nS=gi_val if gi_val > 1e-4 else None)
                n_driven += len(idx)

        return {
            "n_orn_driven": n_driven,
            "r_star_max": float(self._r_star.max()),
            "orn_g_exc_max_nS": float(g_exc_51.max()),
            "orn_g_inh_max_nS": float(g_inh_51.max()),
            "top_glomerulus": CANONICAL_51_GLOMERULI[int(np.argmax(self._r_star - self._a0))],
        }

    def _step_thermo_hygro_tactile_1ms(
        self,
        engine: Any,
        *,
        temperature_c: float,
        humidity_rel: float,
        tactile: np.ndarray | Sequence[float] | None,
    ) -> dict[str, Any]:
        c = self.cfg
        b = self._bindings
        t_c = float(temperature_c)
        rh = float(np.clip(humidity_rel, 0.0, 1.0))

        # Phasic temperature & humidity derivatives
        dtemp_dt = (t_c - self._temp_lp) / 0.25
        drh_dt = (rh - self._rh_lp) / 0.50
        self._temp_lp += (-math.expm1(-1.0 / 250.0)) * (t_c - self._temp_lp)
        self._rh_lp += (-math.expm1(-1.0 / 500.0)) * (rh - self._rh_lp)

        sig = lambda x: 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))

        # Cold VP3 (< 20 C strong), Warm VP2 (> 26 C strong), Evaporative/Cooling VP1
        cold_act = sig((21.5 - t_c) / 1.8) + 0.35 * max(0.0, -dtemp_dt)
        warm_act = sig((t_c - 25.5) / 1.8) + 0.35 * max(0.0, dtemp_dt)
        vp1_act = (1.0 - rh) * sig((24.0 - t_c) / 2.2) + 0.25 * max(0.0, -dtemp_dt)
        dry_act = max(0.0, (0.55 - rh) / 0.55) + 0.45 * max(0.0, -drh_dt)
        moist_act = max(0.0, (rh - 0.45) / 0.55) + 0.45 * max(0.0, drh_dt)

        g_vp3 = min(c.vp_g_exc_max_ns, c.vp_g_exc_max_ns * cold_act)
        g_vp2 = min(c.vp_g_exc_max_ns, c.vp_g_exc_max_ns * warm_act)
        g_vp1 = min(c.vp_g_exc_max_ns, c.vp_g_exc_max_ns * vp1_act)
        g_vp4 = min(c.vp_g_exc_max_ns, c.vp_g_exc_max_ns * dry_act)
        g_vp5 = min(c.vp_g_exc_max_ns, c.vp_g_exc_max_ns * moist_act)

        if len(b["vp3"]) > 0:
            engine.add_external_conductance(b["vp3"], g_exc_nS=g_vp3, g_inh_nS=min(c.vp_g_inh_max_ns, 0.3 * g_vp2))
        if len(b["vp2"]) > 0:
            engine.add_external_conductance(b["vp2"], g_exc_nS=g_vp2, g_inh_nS=min(c.vp_g_inh_max_ns, 0.3 * g_vp3))
        if len(b["vp1"]) > 0 and g_vp1 > 0.05:
            engine.add_external_conductance(b["vp1"], g_exc_nS=g_vp1)
        if len(b["vp4"]) > 0:
            engine.add_external_conductance(b["vp4"], g_exc_nS=g_vp4, g_inh_nS=min(c.vp_g_inh_max_ns, 0.3 * g_vp5))
        if len(b["vp5"]) > 0:
            engine.add_external_conductance(b["vp5"], g_exc_nS=g_vp5, g_inh_nS=min(c.vp_g_inh_max_ns, 0.3 * g_vp4))

        # 6-leg tactile encoding [T1_L, T2_L, T1_R, T2_R, T3_L, T3_R] onto LgAG & bristles
        g_tact_mean = 0.0
        if tactile is not None:
            t_vec = np.clip(np.asarray(tactile, dtype=np.float64).reshape(-1), 0.0, 1.0)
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

            # Left legs: indices 0, 1, 4; Right legs: indices 2, 3, 5
            g_left = float(g_legs[[0, 1, 4]].mean())
            g_right = float(g_legs[[2, 3, 5]].mean())
            if len(b["lgag_l"]) > 0 and g_left > 1e-4:
                engine.add_external_conductance(b["lgag_l"], g_exc_nS=g_left)
            if len(b["lgag_r"]) > 0 and g_right > 1e-4:
                engine.add_external_conductance(b["lgag_r"], g_exc_nS=g_right)
            if len(b["lgag_l"]) == 0 and len(b["lgag_r"]) == 0 and len(b["lgag_all"]) > 0 and g_tact_mean > 1e-4:
                engine.add_external_conductance(b["lgag_all"], g_exc_nS=g_tact_mean)
            if len(b["bm_all"]) > 0 and g_tact_mean > 1e-4:
                engine.add_external_conductance(b["bm_all"], g_exc_nS=0.6 * g_tact_mean)
        else:
            self._tactile_adapt *= math.exp(-1.0 / c.tactile_tau_adapt_ms)

        return {
            "g_vp2_warm_nS": g_vp2,
            "g_vp3_cold_nS": g_vp3,
            "g_vp4_dry_nS": g_vp4,
            "g_vp5_moist_nS": g_vp5,
            "g_tactile_mean_nS": g_tact_mean,
        }

    def _step_natural_rl_1ms(
        self,
        engine: Any,
        *,
        sugar: float,
        water: float,
        bitter: float,
        heat_nociception: float,
        temperature_c: float,
    ) -> dict[str, Any]:
        """Natural sensory RL: `GRN / Nociceptor -> SEZ -> PAM / PPL1` (zero weight hacking!)."""
        c = self.cfg
        b = self._bindings

        s_in = float(np.clip(sugar, 0.0, 1.0))
        w_in = float(np.clip(water, 0.0, 1.0))
        bit_in = float(np.clip(bitter, 0.0, 1.0))

        # TrpA1 noxious heat threshold at >= 35.0 C
        if temperature_c >= c.heat_nociception_threshold_c:
            heat_from_temp = 0.25 + 0.75 * min(1.0, (temperature_c - c.heat_nociception_threshold_c) / 5.0)
        else:
            heat_from_temp = 0.0
        noci_in = max(float(np.clip(heat_nociception, 0.0, 1.0)), heat_from_temp)

        # Receptor kinetic envelopes (fast onset, physiological adaptation decay)
        def _upd(state: float, inp: float) -> float:
            tau = c.grn_tau_rise_ms if inp > state else c.grn_tau_decay_ms
            return state + (-math.expm1(-1.0 / tau)) * (inp - state)

        self._sweet_state = _upd(self._sweet_state, s_in)
        self._water_state = _upd(self._water_state, w_in)
        self._bitter_state = _upd(self._bitter_state, bit_in)
        self._noci_state = _upd(self._noci_state, noci_in)

        # Disynaptic SEZ / ascending relay integration
        app_drive = max(self._sweet_state, 0.85 * self._water_state)
        av_drive = max(self._bitter_state, self._noci_state)
        a_sez = -math.expm1(-1.0 / c.sez_relay_tau_ms)
        self._sez_appetitive += a_sez * (app_drive - self._sez_appetitive)
        self._sez_aversive += a_sez * (av_drive - self._sez_aversive)

        g_grn_sweet = c.grn_g_exc_max_ns * self._sweet_state
        g_grn_water = c.grn_g_exc_max_ns * self._water_state
        g_grn_bitter = c.grn_g_exc_max_ns * self._bitter_state
        g_noci = c.noci_g_exc_max_ns * self._noci_state
        g_sez = c.sez_g_exc_max_ns * max(self._sez_appetitive, self._sez_aversive)
        g_pam = c.dan_pam_g_exc_max_ns * self._sez_appetitive
        g_ppl1 = c.dan_ppl1_g_exc_max_ns * self._sez_aversive

        # 1. Primary gustatory & nociceptive sensory afferents
        if len(b["grn_sweet"]) > 0 and g_grn_sweet > 1e-4:
            engine.add_external_conductance(b["grn_sweet"], g_exc_nS=g_grn_sweet)
        if len(b["grn_water"]) > 0 and g_grn_water > 1e-4:
            engine.add_external_conductance(b["grn_water"], g_exc_nS=g_grn_water)
        if len(b["grn_bitter"]) > 0 and g_grn_bitter > 1e-4:
            engine.add_external_conductance(b["grn_bitter"], g_exc_nS=g_grn_bitter)
        if len(b["nociceptor"]) > 0 and g_noci > 1e-4:
            engine.add_external_conductance(b["nociceptor"], g_exc_nS=g_noci)

        # 2. Disynaptic SEZ & ascending relays (Burke 2012; Galili 2014; Huetteroth 2015)
        if len(b["sez"]) > 0 and g_sez > 1e-4:
            engine.add_external_conductance(b["sez"], g_exc_nS=g_sez)
        if len(b["asc_noci"]) > 0 and g_noci > 1e-4:
            engine.add_external_conductance(b["asc_noci"], g_exc_nS=0.75 * g_noci)

        # 3. Natural recruitment of PAM (reward) & PPL1 (punishment) dopaminergic neurons
        if len(b["pam"]) > 0 and g_pam > 1e-4:
            engine.add_external_conductance(b["pam"], g_exc_nS=g_pam)
        if len(b["ppl1"]) > 0 and g_ppl1 > 1e-4:
            engine.add_external_conductance(b["ppl1"], g_exc_nS=g_ppl1)

        return {
            "g_grn_sweet_nS": g_grn_sweet,
            "g_grn_water_nS": g_grn_water,
            "g_grn_bitter_nS": g_grn_bitter,
            "g_nociceptor_nS": g_noci,
            "g_sez_nS": g_sez,
            "g_pam_nS": g_pam,
            "g_ppl1_nS": g_ppl1,
            "heat_nociception_effective": noci_in,
        }

    def step_1ms(
        self,
        engine: Any,
        *,
        odor: np.ndarray | Mapping[str, float] | None = None,
        temperature_c: float = 23.0,
        humidity_rel: float = 0.55,
        tactile: np.ndarray | Sequence[float] | None = None,
        sugar: float = 0.0,
        water: float = 0.0,
        bitter: float = 0.0,
        heat_nociception: float = 0.0,
        custom_currents_pA: Mapping[int | str, float] | None = None,
    ) -> dict[str, Any]:
        """Advance all world chemosensory, thermo/hygro, tactile & natural RL channels by `1 ms`."""
        self._ensure_engine_bindings(engine)

        olf_info = self._step_olfaction_1ms(engine, odor=odor)
        th_info = self._step_thermo_hygro_tactile_1ms(
            engine,
            temperature_c=temperature_c,
            humidity_rel=humidity_rel,
            tactile=tactile,
        )
        rl_info = self._step_natural_rl_1ms(
            engine,
            sugar=sugar,
            water=water,
            bitter=bitter,
            heat_nociception=heat_nociception,
            temperature_c=temperature_c,
        )

        # Optional direct somatic current injections from SensoryInput.custom_currents_pA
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

        return {
            **olf_info,
            **th_info,
            **rl_info,
            "n_custom_current_targets": n_custom,
        }
