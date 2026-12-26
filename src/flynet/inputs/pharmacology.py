"""Virtual bath/hemolymph pharmacology port for Drosophila CNS biophysics.

Implements Hill dose-response kinetics, exponential perfusion wash-in/wash-out, engine scalar
synchronization, and pickle-free `.npz` checkpointing for 7 canonical neuroactive compounds:
  - `TTX`: `Para` (`DmNav`) fast + persistent `I_NaP` blocker (`IC50 = 10 nM`)
  - `picrotoxin`: dual-affinity `Rdl` GABA_A (`IC50 = 1.5 uM`) & `GluCla` (`IC50 = 40 uM`) blocker
  - `Cd2+`: `Dmca1D`/`Cac` (`Cav1/2`, `IC50 = 20 uM`, `n_H = 1.1`, `release = cav12^2.2`) & `Cav3` (`50 uM`)
  - `3-IY`: tyrosine hydroxylase (`pale`) inhibitor depleting DA synthesis (`IC50 = 500 uM`, floor `0.08`)
  - `mecamylamine`: central nicotinic `nAChR` antagonist (`IC50 = 5.0 uM`)
  - `octopamine`: exogenous `OA` GPCR bath agonist (`EC50 = 10.0 uM`, `B_max = 0.85`)
  - `5-HT`: exogenous serotonin GPCR bath agonist (`EC50 = 10.0 uM`, `B_max = 0.85`)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping

import numpy as np


DRUG_NAMES: tuple[str, ...] = (
    "TTX",
    "picrotoxin",
    "Cd2+",
    "3-IY",
    "mecamylamine",
    "octopamine",
    "5-HT",
)
_DRUG_INDEX: dict[str, int] = {name: i for i, name in enumerate(DRUG_NAMES)}
_IDX_TTX = _DRUG_INDEX["TTX"]
_IDX_PTX = _DRUG_INDEX["picrotoxin"]
_IDX_CD = _DRUG_INDEX["Cd2+"]
_IDX_3IY = _DRUG_INDEX["3-IY"]
_IDX_MEC = _DRUG_INDEX["mecamylamine"]
_IDX_OA = _DRUG_INDEX["octopamine"]
_IDX_5HT = _DRUG_INDEX["5-HT"]

DRUG_ALIASES: dict[str, str] = {
    "ttx": "TTX",
    "tetrodotoxin": "TTX",
    "picrotoxin": "picrotoxin",
    "ptx": "picrotoxin",
    "cd2+": "Cd2+",
    "cd": "Cd2+",
    "cdcl2": "Cd2+",
    "cadmium": "Cd2+",
    "3-iy": "3-IY",
    "3iy": "3-IY",
    "3_iy": "3-IY",
    "3-iodotyrosine": "3-IY",
    "mecamylamine": "mecamylamine",
    "mec": "mecamylamine",
    "octopamine": "octopamine",
    "oa": "octopamine",
    "5-ht": "5-HT",
    "5ht": "5-HT",
    "serotonin": "5-HT",
}


@dataclass(frozen=True)
class DrugSpec:
    """Literature-calibrated pharmacology specification for a Drosophila neuroactive compound."""

    name: str
    mode: Literal["antagonist", "synthesis_inhibitor", "agonist"]
    targets: tuple[str, ...]
    ic50_or_ec50_uM: float
    hill_n: float = 1.0
    secondary_ic50_uM: float | None = None
    secondary_hill_n: float = 1.0
    min_residual: float = 0.0
    max_bath_effect: float = 0.0
    release_cooperativity: float = 1.0
    reference: str = ""


DRUG_LIBRARY: dict[str, DrugSpec] = {
    "TTX": DrugSpec(
        name="TTX",
        mode="antagonist",
        targets=("Para", "DmNav", "I_NaP"),
        ic50_or_ec50_uM=0.010,
        hill_n=1.0,
        reference="O'Dowd & Aldrich 1988; Warmke et al. J. Gen. Physiol. 1997",
    ),
    "picrotoxin": DrugSpec(
        name="picrotoxin",
        mode="antagonist",
        targets=("Rdl", "GluCla"),
        ic50_or_ec50_uM=1.5,
        hill_n=1.0,
        secondary_ic50_uM=40.0,
        secondary_hill_n=1.0,
        reference="ffrench-Constant 1993; Cully et al. 1996; Liu & Wilson PNAS 2013",
    ),
    "Cd2+": DrugSpec(
        name="Cd2+",
        mode="antagonist",
        targets=("Dmca1D", "Cac", "Ca-alpha1T"),
        ic50_or_ec50_uM=20.0,
        hill_n=1.1,
        secondary_ic50_uM=50.0,
        secondary_hill_n=1.0,
        release_cooperativity=2.2,
        reference="Worrell & Levine 2008; Gu et al. 2009; Kadas et al. 2017",
    ),
    "3-IY": DrugSpec(
        name="3-IY",
        mode="synthesis_inhibitor",
        targets=("pale", "DA_pool"),
        ic50_or_ec50_uM=500.0,
        hill_n=1.0,
        min_residual=0.08,
        reference="Neckameyer 1996; Bainton et al. 2000; Riemensperger 2011",
    ),
    "mecamylamine": DrugSpec(
        name="mecamylamine",
        mode="antagonist",
        targets=("nAChR", "Dalpha1-7", "Dbeta1-3"),
        ic50_or_ec50_uM=5.0,
        hill_n=1.0,
        reference="Su & O'Dowd 2003; Gu & O'Dowd 2006; Campusano 2007; Kazama & Wilson 2008",
    ),
    "octopamine": DrugSpec(
        name="octopamine",
        mode="agonist",
        targets=("Oamb", "Octbeta1-3R"),
        ic50_or_ec50_uM=10.0,
        hill_n=1.0,
        max_bath_effect=0.85,
        reference="Suver, Mamiya & Dickinson Curr. Biol. 2012",
    ),
    "5-HT": DrugSpec(
        name="5-HT",
        mode="agonist",
        targets=("5-HT1A", "5-HT1B", "5-HT2A", "5-HT2B", "5-HT7"),
        ic50_or_ec50_uM=10.0,
        hill_n=1.0,
        max_bath_effect=0.85,
        reference="Dacks et al. J. Neurosci. 2009; Yuan et al. 2005",
    ),
}


def canonicalize_drug_name(drug: str) -> str:
    """Resolve case-insensitive drug name or wet-lab alias to a canonical `DRUG_NAMES` entry."""
    key = str(drug).strip().lower()
    canonical = DRUG_ALIASES.get(key)
    if canonical is None:
        supported = ", ".join(DRUG_NAMES)
        raise ValueError(f"Unknown drug '{drug}'. Supported drugs: {supported}")
    return canonical


def _hill_availability(conc_uM: float, ic50_uM: float, hill_n: float = 1.0) -> float:
    c = max(0.0, float(conc_uM))
    if c <= 0.0:
        return 1.0
    return 1.0 / (1.0 + (c / ic50_uM) ** hill_n)


def _hill_agonist_bath(conc_uM: float, ec50_uM: float, hill_n: float = 1.0, b_max: float = 0.85) -> float:
    c = max(0.0, float(conc_uM))
    if c <= 0.0:
        return 0.0
    cn = c ** hill_n
    return b_max * (cn / (cn + ec50_uM ** hill_n))


def _da_pool_target(conc_3iy_uM: float) -> float:
    spec = DRUG_LIBRARY["3-IY"]
    avail = _hill_availability(conc_3iy_uM, spec.ic50_or_ec50_uM, spec.hill_n)
    floor = spec.min_residual
    return floor + (1.0 - floor) * avail


@dataclass
class PharmacologyConfig:
    """Optional configuration for initializing `PharmacologyManager` bath drugs."""

    initial_drugs_uM: dict[str, float] = field(default_factory=dict)
    default_tau_onset_ms: float = 0.0
    default_tau_washout_ms: float = 0.0


class PharmacologyManager:
    """Manages virtual bath/hemolymph pharmacology dose-response, perfusion kinetics, and engine sync."""

    def __init__(self, config: PharmacologyConfig | None = None) -> None:
        self.config: PharmacologyConfig = config if config is not None else PharmacologyConfig()
        n = len(DRUG_NAMES)
        self._target_uM: np.ndarray = np.zeros(n, dtype=np.float64)
        self._eff_uM: np.ndarray = np.zeros(n, dtype=np.float64)
        self._tau_ms: np.ndarray = np.zeros(n, dtype=np.float64)
        self._da_pool: float = 1.0

        self.pharm_para_avail: float = 1.0
        self.pharm_rdl_avail: float = 1.0
        self.pharm_glucl_avail: float = 1.0
        self.pharm_cav12_avail: float = 1.0
        self.pharm_cav3_avail: float = 1.0
        self.pharm_ca_rel_avail: float = 1.0
        self.pharm_da_synth_scale: float = 1.0
        self.pharm_nachr_avail: float = 1.0
        self.pharm_oa_bath: float = 0.0
        self.pharm_5ht_bath: float = 0.0
        self._active: bool = False
        self._has_engine_effect: bool = False

        if self.config.initial_drugs_uM:
            for name, conc in self.config.initial_drugs_uM.items():
                self.apply_drug(
                    name,
                    concentration_uM=float(conc),
                    tau_onset_ms=float(self.config.default_tau_onset_ms),
                )

    @property
    def is_active(self) -> bool:
        """True if any drug is currently applied or undergoing perfusion wash-in/wash-out."""
        return bool(self._active)

    @property
    def active_drugs(self) -> dict[str, float]:
        """Dictionary of drugs with non-zero effective bath concentration (`uM`)."""
        return {
            name: float(self._eff_uM[i])
            for i, name in enumerate(DRUG_NAMES)
            if self._eff_uM[i] > 0.0
        }

    def get_concentration_uM(self, drug: str) -> float:
        """Return current effective bath concentration (`uM`) for `drug`."""
        idx = _DRUG_INDEX[canonicalize_drug_name(drug)]
        return float(self._eff_uM[idx])

    def _recompute_scalars(self) -> None:
        s_ttx = DRUG_LIBRARY["TTX"]
        s_ptx = DRUG_LIBRARY["picrotoxin"]
        s_cd = DRUG_LIBRARY["Cd2+"]
        s_mec = DRUG_LIBRARY["mecamylamine"]
        s_oa = DRUG_LIBRARY["octopamine"]
        s_5ht = DRUG_LIBRARY["5-HT"]

        self.pharm_para_avail = _hill_availability(
            float(self._eff_uM[_IDX_TTX]), s_ttx.ic50_or_ec50_uM, s_ttx.hill_n
        )
        self.pharm_rdl_avail = _hill_availability(
            float(self._eff_uM[_IDX_PTX]), s_ptx.ic50_or_ec50_uM, s_ptx.hill_n
        )
        assert s_ptx.secondary_ic50_uM is not None
        self.pharm_glucl_avail = _hill_availability(
            float(self._eff_uM[_IDX_PTX]), s_ptx.secondary_ic50_uM, s_ptx.secondary_hill_n
        )
        cav12 = _hill_availability(
            float(self._eff_uM[_IDX_CD]), s_cd.ic50_or_ec50_uM, s_cd.hill_n
        )
        assert s_cd.secondary_ic50_uM is not None
        self.pharm_cav12_avail = cav12
        self.pharm_cav3_avail = _hill_availability(
            float(self._eff_uM[_IDX_CD]), s_cd.secondary_ic50_uM, s_cd.secondary_hill_n
        )
        self.pharm_ca_rel_avail = cav12 ** s_cd.release_cooperativity
        self.pharm_da_synth_scale = float(min(1.0, max(DRUG_LIBRARY["3-IY"].min_residual, self._da_pool)))
        self.pharm_nachr_avail = _hill_availability(
            float(self._eff_uM[_IDX_MEC]), s_mec.ic50_or_ec50_uM, s_mec.hill_n
        )
        self.pharm_oa_bath = _hill_agonist_bath(
            float(self._eff_uM[_IDX_OA]), s_oa.ic50_or_ec50_uM, s_oa.hill_n, s_oa.max_bath_effect
        )
        self.pharm_5ht_bath = _hill_agonist_bath(
            float(self._eff_uM[_IDX_5HT]), s_5ht.ic50_or_ec50_uM, s_5ht.hill_n, s_5ht.max_bath_effect
        )

        self._has_engine_effect = bool(
            np.any(self._eff_uM > 0.0) or abs(self._da_pool - 1.0) > 0.0
        )
        self._active = bool(self._has_engine_effect or np.any(self._target_uM > 0.0))

    def apply_drug(
        self,
        drug: str,
        concentration_uM: float | None = None,
        *,
        concentration_nM: float | None = None,
        tau_onset_ms: float = 0.0,
        engine: Any | None = None,
    ) -> dict[str, float]:
        """Apply a bath/hemolymph concentration of `drug` (instant when `tau_onset_ms == 0.0`)."""
        if concentration_uM is None and concentration_nM is None:
            raise ValueError("Must provide either `concentration_uM` or `concentration_nM`.")
        if concentration_uM is not None and concentration_nM is not None:
            raise ValueError("Specify only one of `concentration_uM` or `concentration_nM`, not both.")

        conc = float(concentration_uM) if concentration_uM is not None else float(concentration_nM) * 1e-3
        if conc < 0.0 or not math.isfinite(conc):
            raise ValueError(f"Drug concentration must be finite and >= 0, got {conc}.")
        tau = float(tau_onset_ms)
        if tau < 0.0 or not math.isfinite(tau):
            raise ValueError(f"`tau_onset_ms` must be finite and >= 0, got {tau}.")

        canonical = canonicalize_drug_name(drug)
        idx = _DRUG_INDEX[canonical]

        if tau <= 0.0:
            self._target_uM[idx] = conc
            self._eff_uM[idx] = conc
            self._tau_ms[idx] = 0.0
            if idx == _IDX_3IY:
                self._da_pool = _da_pool_target(conc)
        else:
            self._target_uM[idx] = conc
            self._tau_ms[idx] = tau

        self._recompute_scalars()
        if engine is not None:
            self.sync_to_engine(engine)
        return self.summary()

    def washout(
        self,
        drug: str | None = None,
        *,
        tau_washout_ms: float = 0.0,
        engine: Any | None = None,
    ) -> dict[str, float]:
        """Wash out a single drug or all active drugs (`drug=None`), instantly or exponentially."""
        tau = float(tau_washout_ms)
        if tau < 0.0 or not math.isfinite(tau):
            raise ValueError(f"`tau_washout_ms` must be finite and >= 0, got {tau}.")

        if drug is None:
            if tau <= 0.0:
                self._target_uM.fill(0.0)
                self._eff_uM.fill(0.0)
                self._tau_ms.fill(0.0)
                self._da_pool = 1.0
            else:
                self._target_uM.fill(0.0)
                for i in range(len(DRUG_NAMES)):
                    if self._eff_uM[i] > 0.0 or (i == _IDX_3IY and abs(self._da_pool - 1.0) > 0.0):
                        self._tau_ms[i] = tau
                    else:
                        self._tau_ms[i] = 0.0
        else:
            canonical = canonicalize_drug_name(drug)
            idx = _DRUG_INDEX[canonical]
            if tau <= 0.0:
                self._target_uM[idx] = 0.0
                self._eff_uM[idx] = 0.0
                self._tau_ms[idx] = 0.0
                if idx == _IDX_3IY:
                    self._da_pool = 1.0
            else:
                self._target_uM[idx] = 0.0
                if self._eff_uM[idx] > 0.0 or (idx == _IDX_3IY and abs(self._da_pool - 1.0) > 0.0):
                    self._tau_ms[idx] = tau
                else:
                    self._tau_ms[idx] = 0.0

        self._recompute_scalars()
        if engine is not None:
            self.sync_to_engine(engine)
        return self.summary()

    def sync_to_engine(self, engine: Any) -> None:
        """Write current receptor availability and bath-agonist scalars onto `engine`."""
        engine.pharm_para_avail = float(self.pharm_para_avail)
        engine.pharm_rdl_avail = float(self.pharm_rdl_avail)
        engine.pharm_glucl_avail = float(self.pharm_glucl_avail)
        engine.pharm_cav12_avail = float(self.pharm_cav12_avail)
        engine.pharm_cav3_avail = float(self.pharm_cav3_avail)
        engine.pharm_ca_rel_avail = float(self.pharm_ca_rel_avail)
        engine.pharm_da_synth_scale = float(self.pharm_da_synth_scale)
        engine.pharm_nachr_avail = float(self.pharm_nachr_avail)
        engine.pharm_oa_bath = float(self.pharm_oa_bath)
        engine.pharm_5ht_bath = float(self.pharm_5ht_bath)
        engine._pharm_active = bool(self._has_engine_effect)

    def step_1ms(self, engine: Any | None = None) -> dict[str, float]:
        """Advance exponential perfusion kinetics by `1.0 ms` and sync scalars to `engine`."""
        if not self._active:
            if engine is not None and getattr(engine, "_pharm_active", False):
                self.sync_to_engine(engine)
            return self.summary()

        changed = False
        for i in range(len(DRUG_NAMES)):
            tau = float(self._tau_ms[i])
            if tau <= 0.0:
                continue
            alpha = -math.expm1(-1.0 / tau)
            tgt = float(self._target_uM[i])
            cur = float(self._eff_uM[i])
            diff = tgt - cur
            if abs(diff) <= 1e-12:
                self._eff_uM[i] = tgt
            else:
                nxt = cur + alpha * diff
                if abs(tgt - nxt) <= 1e-12:
                    nxt = tgt
                self._eff_uM[i] = max(0.0, nxt)
                changed = True

            if i == _IDX_3IY:
                da_tgt = _da_pool_target(float(self._eff_uM[_IDX_3IY]))
                da_diff = da_tgt - self._da_pool
                if abs(da_diff) <= 1e-12:
                    self._da_pool = da_tgt
                else:
                    nxt_da = self._da_pool + alpha * da_diff
                    if abs(da_tgt - nxt_da) <= 1e-12:
                        nxt_da = da_tgt
                    self._da_pool = min(1.0, max(DRUG_LIBRARY["3-IY"].min_residual, nxt_da))
                    changed = True

                if self._eff_uM[i] == tgt and self._da_pool == da_tgt:
                    self._tau_ms[i] = 0.0
            else:
                if self._eff_uM[i] == tgt:
                    self._tau_ms[i] = 0.0

        if changed or np.any(self._tau_ms == 0.0):
            self._recompute_scalars()

        if engine is not None:
            self.sync_to_engine(engine)
        return self.summary()

    def reset(self, washout_drugs: bool = True, *, engine: Any | None = None) -> None:
        """Reset pharmacology state; by default washes out all drugs cleanly to drug-free rest."""
        if washout_drugs:
            self.washout(drug=None, tau_washout_ms=0.0, engine=engine)
        elif engine is not None:
            self.sync_to_engine(engine)

    def summary(self) -> dict[str, float]:
        """Return current receptor availabilities, bath agonist levels, and effective drug concentrations."""
        out: dict[str, float] = {
            "pharm_para_avail": float(self.pharm_para_avail),
            "pharm_rdl_avail": float(self.pharm_rdl_avail),
            "pharm_glucl_avail": float(self.pharm_glucl_avail),
            "pharm_cav12_avail": float(self.pharm_cav12_avail),
            "pharm_cav3_avail": float(self.pharm_cav3_avail),
            "pharm_ca_rel_avail": float(self.pharm_ca_rel_avail),
            "pharm_da_synth_scale": float(self.pharm_da_synth_scale),
            "pharm_nachr_avail": float(self.pharm_nachr_avail),
            "pharm_oa_bath": float(self.pharm_oa_bath),
            "pharm_5ht_bath": float(self.pharm_5ht_bath),
        }
        for i, name in enumerate(DRUG_NAMES):
            out[f"{name}_uM"] = float(self._eff_uM[i])
        return out

    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        """Serialize pharmacology state to pickle-free NumPy arrays (`allow_pickle=False` safe)."""
        return {
            "pharm_target_uM": np.asarray(self._target_uM, dtype=np.float64).copy(),
            "pharm_eff_uM": np.asarray(self._eff_uM, dtype=np.float64).copy(),
            "pharm_tau_ms": np.asarray(self._tau_ms, dtype=np.float64).copy(),
            "pharm_da_pool": np.array([float(self._da_pool)], dtype=np.float64),
        }

    def load_state_dict_numpy(
        self,
        d: Mapping[str, np.ndarray],
        *,
        engine: Any | None = None,
    ) -> None:
        """Restore pharmacology state from pickle-free NumPy arrays (backward-compatible defaults)."""
        n = len(DRUG_NAMES)
        tgt_raw = d.get("pharm_target_uM", d.get("target_uM"))
        if tgt_raw is not None:
            tgt = np.asarray(tgt_raw, dtype=np.float64).reshape(-1)
            if len(tgt) != n:
                raise ValueError(f"Expected pharm_target_uM length {n}, got {len(tgt)}")
            self._target_uM = np.maximum(0.0, tgt).copy()
        else:
            self._target_uM = np.zeros(n, dtype=np.float64)

        eff_raw = d.get("pharm_eff_uM", d.get("eff_uM"))
        if eff_raw is not None:
            eff = np.asarray(eff_raw, dtype=np.float64).reshape(-1)
            if len(eff) != n:
                raise ValueError(f"Expected pharm_eff_uM length {n}, got {len(eff)}")
            self._eff_uM = np.maximum(0.0, eff).copy()
        else:
            self._eff_uM = self._target_uM.copy()

        tau_raw = d.get("pharm_tau_ms", d.get("tau_ms"))
        if tau_raw is not None:
            tau = np.asarray(tau_raw, dtype=np.float64).reshape(-1)
            if len(tau) != n:
                raise ValueError(f"Expected pharm_tau_ms length {n}, got {len(tau)}")
            self._tau_ms = np.maximum(0.0, tau).copy()
        else:
            self._tau_ms = np.zeros(n, dtype=np.float64)

        da_raw = d.get("pharm_da_pool", d.get("da_pool"))
        if da_raw is not None:
            val = float(np.asarray(da_raw, dtype=np.float64).reshape(-1)[0])
            self._da_pool = min(1.0, max(DRUG_LIBRARY["3-IY"].min_residual, val))
        else:
            self._da_pool = _da_pool_target(float(self._eff_uM[_IDX_3IY]))

        self._recompute_scalars()
        if engine is not None:
            self.sync_to_engine(engine)

    state_dict = state_dict_numpy
    load_state_dict = load_state_dict_numpy
