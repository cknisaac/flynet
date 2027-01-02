"""Per-individual developmental variability and behavioral idiosyncrasy for FlyNet.

Implements biologically grounded, deterministic developmental stochasticity over
compiled MaleCNS connectome and biophysical tables seeded by ``individual_seed``:

1. **Stochastic Olfactory ``uPN -> KC`` Calyx Claw Rewiring**
   (Caron et al., *Nature* 2013; Zheng et al., *Curr. Biol.* 2022):
   Resamples ipsilateral cholinergic olfactory uniglomerular PN partners across
   olfactory Kenyon cell calyx claws without replacement from the empirical
   glomerular sampling distribution ``p_glom`` (preserving food-odor
   overconvergence), strictly in-place inside Block-0 KC CSR rows so
   ``w_tri_indptr``, ``nnz``, all plastic CSR positions (``km_csr_pos``,
   ``PanCNSPlasticity``), per-KC claw degree, and per-KC total calyx
   conductance are exactly conserved. Visual accessory calyx KCs
   (``KCg-d``, ``KCab-p``, ``KCg-s*``), ``KC <-> KC``, ``PAM -> KC``, and
   ``VP*`` thermo/hygro pathways are strictly excluded.

2. **Synaptic Weight & Homeostatic Biophysical Ion-Channel Expression CV**
   (Tobin et al., *eLife* 2017; Honegger et al., *PNAS* 2020; Schulz, Goaillard
   & Marder, *Nat. Neurosci.* 2006 / *PNAS* 2007):
   Applies log-normal edge weight heterogeneity (elevated on ``ORN -> ALPN``
   synapses) with per-row multi-input E/I-preserving normalization so whole-CNS
   excitatory/inhibitory balance is conserved, paired with positively co-varying
   ion-channel conductance expression CV and spiking-only ``v_th`` threshold
   jitter (leaving graded non-spiking neurons strictly untouched).

3. **Persistent Structural Steering Handedness**
   (Buchanan, Kain & de Bivort, *PNAS* 2015; Skutt-Kakaria et al., 2019;
   Werkhoven et al., *eLife* 2021):
   Optionally centers the single-specimen MaleCNS baseline L/R steering
   asymmetry before drawing a lifelong zero-mean individual bias
   ``delta_handedness`` across ``PFL3 -> DN_turn/DNa03/LAL``, ``PFL2 -> DNa03``,
   ``LAL -> DN_turn``, ``PFN -> hDelta/FC2/vDelta``, and correlated spiking
   ``DNa/DNb`` threshold asymmetry.

4. **Visual-Fixation Dorsal Cluster Neuron (``DCN`` / ``LC14``) Idiosyncrasy**
   (Linneweber, Hassan, Hiesinger et al., *Science* 2020):
   Applies a zero-mean developmental L/R asymmetry ``delta_dcn_asym`` to
   contralateral ``LC14a-1/LC14a-2/LC14b`` projections in full-optic-lobe
   connectomes, automatically falling back to homologous lobula/medulla
   object-fixation visual projection neurons (``LC10*/LC12/LC15/MeTu*``) in
   reduced presets without optic-lobe intrinsic cells.

When ``individual_seed is None``, this module performs zero copies and zero
mutations, guaranteeing exact bit-for-bit identity with the baseline connectome.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
import time
from typing import Any, Final, Mapping

import numpy as np


# Canonical 53 MaleCNS olfactory glomeruli plus merged VM6 label (VM6_adPN / VM6_lvPN)
_OLFACTORY_GLOMERULI: Final[frozenset[str]] = frozenset({
    "D", "DA1", "DA2", "DA3", "DA4l", "DA4m",
    "DC1", "DC2", "DC3", "DC4",
    "DL1", "DL2d", "DL2v", "DL3", "DL4", "DL5",
    "DM1", "DM2", "DM3", "DM4", "DM5", "DM6",
    "DP1l", "DP1m",
    "V",
    "VA1d", "VA1v", "VA2", "VA3", "VA4", "VA5", "VA6", "VA7l", "VA7m",
    "VC1", "VC2", "VC3", "VC4", "VC5",
    "VL1", "VL2a", "VL2p",
    "VM1", "VM2", "VM3", "VM4", "VM5d", "VM5v", "VM6", "VM6l", "VM6m", "VM6v", "VM7d", "VM7v",
})

_UPN_SUFFIXES: Final[tuple[str, ...]] = ("adPN", "lPN", "vPN", "ilPN", "lvPN", "l2PN", "ivPN")
_VIS_KC_EXACT: Final[frozenset[str]] = frozenset({"KCg-d", "KCab-p"})

_DN_TURN_TYPES: Final[frozenset[str]] = frozenset({
    "DNa01", "DNa02", "DNb01", "DNb02", "DNg97", "DNg13",
})
_DN_VTH_TYPES: Final[frozenset[str]] = frozenset({
    "DNa01", "DNa02", "DNg13", "DNb01", "DNb02",
})
_FB_TARGET_PREFIXES: Final[tuple[str, ...]] = ("hDelta", "FC2", "vDelta")
_VISFIX_FALLBACK_PREFIXES: Final[tuple[str, ...]] = ("LC10", "LC12", "LC15", "MeTu")

# Mutable per-neuron biophysical arrays copied on individualization to prevent CPU shared-memory aliasing
_MUTABLE_BIO_KEYS: Final[tuple[str, ...]] = (
    "v_th",
    "g_ld",
    "g_ls",
    "g_lsoma",
    "g_c",
    "g_cbf",
    "gbar_a",
    "gbar_shab",
    "gbar_nap",
    "gbar_cat",
    "gbar_cal",
    "gbar_ih",
    "gbar_shaker",
    "gbar_kna",
)

# Active and passive conductance vectors scaled by developmental ion-channel expression CV
_CHANNEL_CV_KEYS: Final[tuple[str, ...]] = (
    "g_ld",
    "g_ls",
    "g_lsoma",
    "g_c",
    "gbar_a",
    "gbar_shab",
    "gbar_nap",
    "gbar_cat",
    "gbar_cal",
    "gbar_ih",
    "gbar_shaker",
)

_INDIVIDUALITY_CFG_VERSION: Final[int] = 1
_INDIVIDUALITY_SEED_TAG: Final[int] = 0x464C59494E44  # "FLYIND"
_VTH_JITTER_CLIP_MV: Final[float] = 2.50
_VTH_MIN_ABOVE_EL_MV: Final[float] = 3.50

_CONFIG_ALIASES: Final[dict[str, str]] = {
    "syn_weight_cv": "synaptic_weight_cv",
    "orn_pn_cv": "orn_pn_weight_cv",
    "channel_cv": "channel_expression_cv",
    "v_th_jitter_mV": "v_th_jitter_mv",
    "handedness_sd": "steering_lr_asym_std",
    "dcn_asym_sd": "dcn_lr_asym_std",
}


@dataclass(frozen=True)
class IndividualityConfig:
    """Configuration controlling per-individual developmental variability."""

    # 1. Olfactory uPN -> KC calyx claw rewiring
    enable_pn_kc_rewiring: bool = True
    pn_kc_rewire_fraction: float = 1.0
    pn_kc_conserve_conductance: bool = True

    # 2. Synaptic weight heterogeneity with E/I balance conservation
    enable_synaptic_cv: bool = True
    synaptic_weight_cv: float = 0.15
    orn_pn_weight_cv: float = 0.20
    preserve_ei_balance: bool = True

    # 3. Homeostatically co-varying biophysical expression CV & spiking-only v_th jitter
    enable_biophysics_cv: bool = True
    channel_expression_cv: float = 0.14
    channel_covary_rho: float = 0.40
    v_th_jitter_mv: float = 0.80

    # 4. Persistent structural CX/LAL/DN locomotor handedness
    enable_lr_handedness: bool = True
    steering_lr_asym_std: float = 0.09
    steering_lr_asym_max: float = 0.16
    steering_dn_vth_asym_mv: float = 0.70
    center_specimen_lr_bias: bool = True

    # 5. Dorsal Cluster Neuron (LC14) / homologous visual-fixation L/R idiosyncrasy
    enable_dcn_visual_asym: bool = True
    dcn_lr_asym_std: float = 0.09
    dcn_lr_asym_max: float = 0.18

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.pn_kc_rewire_fraction) <= 1.0):
            raise ValueError(f"pn_kc_rewire_fraction must be in [0, 1], got {self.pn_kc_rewire_fraction}")
        for name in (
            "synaptic_weight_cv",
            "orn_pn_weight_cv",
            "channel_expression_cv",
            "v_th_jitter_mv",
            "steering_lr_asym_std",
            "steering_lr_asym_max",
            "steering_dn_vth_asym_mv",
            "dcn_lr_asym_std",
            "dcn_lr_asym_max",
        ):
            val = float(getattr(self, name))
            if (not math.isfinite(val)) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val}")
        rho = float(self.channel_covary_rho)
        if (not math.isfinite(rho)) or rho < 0.0 or rho >= 1.0:
            raise ValueError(f"channel_covary_rho must be in [0, 1), got {rho}")

    # Convenient read-only property aliases
    @property
    def syn_weight_cv(self) -> float:
        return self.synaptic_weight_cv

    @property
    def orn_pn_cv(self) -> float:
        return self.orn_pn_weight_cv

    @property
    def channel_cv(self) -> float:
        return self.channel_expression_cv

    @property
    def v_th_jitter_mV(self) -> float:
        return self.v_th_jitter_mv

    @property
    def handedness_sd(self) -> float:
        return self.steering_lr_asym_std

    @property
    def dcn_asym_sd(self) -> float:
        return self.dcn_lr_asym_std

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | IndividualityConfig | None) -> IndividualityConfig:
        """Build an ``IndividualityConfig`` from a mapping or existing config."""
        if mapping is None:
            return cls()
        if isinstance(mapping, cls):
            return mapping
        valid_names = {f.name: f for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for raw_key, raw_val in mapping.items():
            key = str(raw_key)
            if key.startswith("ind__cfg__"):
                key = key[len("ind__cfg__") :]
            key = _CONFIG_ALIASES.get(key, key)
            if key not in valid_names:
                raise ValueError(f"Unknown IndividualityConfig field: {raw_key!r}")
            f_info = valid_names[key]
            val = raw_val
            if isinstance(val, np.ndarray):
                val = val.reshape(-1)[0].item()
            elif isinstance(val, np.generic):
                val = val.item()
            if f_info.type is bool or f_info.type == "bool":
                kwargs[key] = bool(int(val) != 0) if isinstance(val, (int, float, np.number)) else bool(val)
            else:
                kwargs[key] = float(val)
        return cls(**kwargs)

    def to_numpy_dict(self, *, prefix: str = "") -> dict[str, np.ndarray]:
        """Serialize all configuration fields into strictly pickle-free 1-element NumPy arrays."""
        out: dict[str, np.ndarray] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            key = f"{prefix}{f.name}"
            if isinstance(val, bool):
                out[key] = np.array([1 if val else 0], dtype=np.int8)
            else:
                out[key] = np.array([float(val)], dtype=np.float64)
        return out

    @classmethod
    def from_numpy_dict(cls, d: Mapping[str, Any]) -> IndividualityConfig:
        """Deserialize strictly pickle-free NumPy scalar arrays produced by ``to_numpy_dict``."""
        if not d:
            return cls()
        valid_names = {f.name: f for f in fields(cls)}
        parsed: dict[str, Any] = {}
        for raw_k, raw_v in d.items():
            k = str(raw_k)
            if k.startswith("ind__cfg__"):
                k = k[len("ind__cfg__") :]
            if k not in valid_names:
                continue
            scalar = np.asarray(raw_v).reshape(-1)[0].item()
            f_info = valid_names[k]
            if f_info.type is bool or f_info.type == "bool":
                parsed[k] = bool(int(scalar) != 0)
            else:
                parsed[k] = float(scalar)
        return cls(**parsed)


@dataclass(frozen=True)
class IndividualityReport:
    """Summary metrics returned by ``apply_developmental_variability_tables``."""

    individual_seed: int | None
    active: bool
    n_kc_claws_rewired: int
    n_olf_kcs_rewired: int
    delta_handedness: float
    delta_dcn_asym: float
    dcn_substrate: str
    ei_log_mae: float
    max_kc_degree_diff: int
    max_kc_conductance_diff: float
    n_synapses_perturbed: int
    n_spiking_vth_jittered: int
    v_th_jitter_std_mv: float
    specimen_lr_centered: bool
    transform_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-friendly dictionary representation of this report."""
        return {
            "individual_seed": self.individual_seed,
            "active": self.active,
            "n_kc_claws_rewired": self.n_kc_claws_rewired,
            "n_olf_kcs_rewired": self.n_olf_kcs_rewired,
            "delta_handedness": self.delta_handedness,
            "delta_dcn_asym": self.delta_dcn_asym,
            "dcn_substrate": self.dcn_substrate,
            "ei_log_mae": self.ei_log_mae,
            "max_kc_degree_diff": self.max_kc_degree_diff,
            "max_kc_conductance_diff": self.max_kc_conductance_diff,
            "n_synapses_perturbed": self.n_synapses_perturbed,
            "n_spiking_vth_jittered": self.n_spiking_vth_jittered,
            "v_th_jitter_std_mv": self.v_th_jitter_std_mv,
            "specimen_lr_centered": self.specimen_lr_centered,
            "transform_ms": self.transform_ms,
        }


def individuality_state_dict_numpy(
    individual_seed: int | None,
    config: IndividualityConfig | Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Serialize developmental individuality metadata into compact pickle-free `.npz` keys.

    When ``individual_seed is None``, returns an empty dict (zero keys added,
    preserving exact backward compatibility with baseline checkpoints).
    When ``individual_seed`` is set, emits ``ind__seed``, ``ind__cfg_version``,
    and ``ind__cfg__<field>`` scalar arrays (< 1 KB total payload, ``allow_pickle=False``).
    """
    if individual_seed is None:
        return {}
    if isinstance(individual_seed, bool) or not isinstance(individual_seed, (int, np.integer)):
        raise TypeError(f"individual_seed must be an integer or None, got {type(individual_seed).__name__}")
    cfg = IndividualityConfig.from_mapping(config)
    out: dict[str, np.ndarray] = {
        "ind__seed": np.array([int(individual_seed)], dtype=np.int64),
        "ind__cfg_version": np.array([_INDIVIDUALITY_CFG_VERSION], dtype=np.int32),
    }
    out.update(cfg.to_numpy_dict(prefix="ind__cfg__"))
    return out


def parse_individuality_state_dict_numpy(
    d: Mapping[str, Any],
) -> tuple[int | None, IndividualityConfig | None]:
    """Parse ``ind__*`` arrays from a checkpoint mapping or ``NpzFile``.

    Returns ``(None, None)`` when ``ind__seed`` is absent (legacy or baseline checkpoint).
    """
    if "ind__seed" not in d:
        return None, None
    seed_val = int(np.asarray(d["ind__seed"]).reshape(-1)[0].item())
    cfg_entries = {k: d[k] for k in d.keys() if str(k).startswith("ind__cfg__")}
    cfg = IndividualityConfig.from_numpy_dict(cfg_entries) if cfg_entries else IndividualityConfig()
    return seed_val, cfg


# ---------------------------------------------------------------------------
# Internal Vectorized Biological Helpers
# ---------------------------------------------------------------------------
def _spawn_rngs(individual_seed: int) -> tuple[np.random.Generator, ...]:
    """Spawn 5 independent deterministic PCG64 streams for the 5 developmental modules."""
    seed_i = int(individual_seed)
    sign_bit = 1 if seed_i < 0 else 0
    mag = abs(seed_i)
    # Split arbitrary-precision Python ints into 64-bit limbs cleanly
    limbs: list[int] = []
    if mag == 0:
        limbs.append(0)
    else:
        while mag > 0:
            limbs.append(mag & 0xFFFFFFFFFFFFFFFF)
            mag >>= 64
    root_ss = np.random.SeedSequence([*limbs, sign_bit, _INDIVIDUALITY_SEED_TAG])
    children = root_ss.spawn(5)
    return tuple(np.random.Generator(np.random.PCG64(ch)) for ch in children)


def _row_sums_csr(indptr: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Fast O(nnz) per-row sum of a CSR matrix using ``np.add.reduceat``."""
    n_rows = int(len(indptr) - 1)
    sums = np.zeros(n_rows, dtype=np.float64)
    if len(data) == 0 or n_rows == 0:
        return sums
    row_deg = np.diff(indptr)
    nonempty = row_deg > 0
    if not np.any(nonempty):
        return sums
    starts = indptr[:-1][nonempty]
    sums[nonempty] = np.add.reduceat(data.astype(np.float64, copy=False), starts)
    return sums


def _compute_ei_log_mae(sum_before: np.ndarray, sum_after: np.ndarray, n: int) -> float:
    """Compute whole-CNS mean absolute log-ratio drift in E/I synaptic conductance."""
    if n <= 0 or len(sum_before) < 3 * n or len(sum_after) < 3 * n:
        return 0.0
    e0 = sum_before[:n]
    i0 = sum_before[n : 2 * n] + sum_before[2 * n : 3 * n]
    e1 = sum_after[:n]
    i1 = sum_after[n : 2 * n] + sum_after[2 * n : 3 * n]
    valid = (e0 > 1e-9) & (i0 > 1e-9) & (e1 > 1e-9) & (i1 > 1e-9)
    if not np.any(valid):
        return 0.0
    log_diff = np.abs(np.log((e1[valid] / i1[valid]) / (e0[valid] / i0[valid])))
    return float(np.mean(log_diff))


def _classify_cell_types(tp_arr: np.ndarray) -> dict[str, np.ndarray]:
    """Single-pass classification of unique cell-type labels into boolean neuron masks."""
    n = int(len(tp_arr))
    tp_u = tp_arr if tp_arr.dtype.kind == "U" else tp_arr.astype(str, copy=False)
    uniq_tp, inv = np.unique(tp_u, return_inverse=True)
    m = len(uniq_tp)
    u_list = uniq_tp.tolist()

    u_olf_kc = np.zeros(m, dtype=bool)
    u_olf_upn = np.zeros(m, dtype=bool)
    u_alpn = np.zeros(m, dtype=bool)
    u_orn = np.zeros(m, dtype=bool)
    u_pfl3 = np.zeros(m, dtype=bool)
    u_pfl2 = np.zeros(m, dtype=bool)
    u_pfn = np.zeros(m, dtype=bool)
    u_lal = np.zeros(m, dtype=bool)
    u_dna01 = np.zeros(m, dtype=bool)
    u_dna02 = np.zeros(m, dtype=bool)
    u_dna03 = np.zeros(m, dtype=bool)
    u_dn_turn_other = np.zeros(m, dtype=bool)
    u_dn_vth = np.zeros(m, dtype=bool)
    u_fb_tgt = np.zeros(m, dtype=bool)
    u_dcn = np.zeros(m, dtype=bool)
    u_visfix = np.zeros(m, dtype=bool)
    u_tubu = np.zeros(m, dtype=bool)
    u_aotu = np.zeros(m, dtype=bool)

    for idx, ct in enumerate(u_list):
        if not ct:
            continue
        if ct.startswith("KC"):
            if (ct not in _VIS_KC_EXACT) and (not ct.startswith("KCg-s")):
                u_olf_kc[idx] = True
        elif ct.startswith("ORN_"):
            u_orn[idx] = True
        elif ct.startswith("LC14"):
            u_dcn[idx] = True
        elif ct.startswith(_VISFIX_FALLBACK_PREFIXES):
            u_visfix[idx] = True
        elif ct.startswith("TuBu"):
            u_tubu[idx] = True
        elif ct.startswith("AOTU"):
            u_aotu[idx] = True
        elif ct == "PFL3":
            u_pfl3[idx] = True
        elif ct == "PFL2":
            u_pfl2[idx] = True
        elif ct.startswith("PFN"):
            u_pfn[idx] = True
        elif ct.startswith("LAL"):
            u_lal[idx] = True
        elif ct == "DNa01":
            u_dna01[idx] = True
            u_dn_vth[idx] = True
        elif ct == "DNa02":
            u_dna02[idx] = True
            u_dn_vth[idx] = True
        elif ct == "DNa03":
            u_dna03[idx] = True
        elif ct in _DN_TURN_TYPES:
            u_dn_turn_other[idx] = True
            if ct in _DN_VTH_TYPES:
                u_dn_vth[idx] = True
        elif ct.startswith(_FB_TARGET_PREFIXES):
            u_fb_tgt[idx] = True

        if ct.endswith(_UPN_SUFFIXES):
            u_alpn[idx] = True
            if "_" in ct:
                glom = ct.split("_", 1)[0]
                if glom in _OLFACTORY_GLOMERULI:
                    u_olf_upn[idx] = True

    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return {
            "is_olf_kc": empty,
            "is_olf_upn": empty,
            "is_alpn": empty,
            "is_orn": empty,
            "is_pfl3": empty,
            "is_pfl2": empty,
            "is_pfn": empty,
            "is_lal": empty,
            "is_dna01": empty,
            "is_dna02": empty,
            "is_dna03": empty,
            "is_dn_turn_other": empty,
            "is_dn_vth": empty,
            "is_fb_tgt": empty,
            "is_dcn": empty,
            "is_visfix": empty,
            "is_tubu": empty,
            "is_aotu": empty,
        }

    return {
        "is_olf_kc": u_olf_kc[inv],
        "is_olf_upn": u_olf_upn[inv],
        "is_alpn": u_alpn[inv],
        "is_orn": u_orn[inv],
        "is_pfl3": u_pfl3[inv],
        "is_pfl2": u_pfl2[inv],
        "is_pfn": u_pfn[inv],
        "is_lal": u_lal[inv],
        "is_dna01": u_dna01[inv],
        "is_dna02": u_dna02[inv],
        "is_dna03": u_dna03[inv],
        "is_dn_turn_other": u_dn_turn_other[inv],
        "is_dn_vth": u_dn_vth[inv],
        "is_fb_tgt": u_fb_tgt[inv],
        "is_dcn": u_dcn[inv],
        "is_visfix": u_visfix[inv],
        "is_tubu": u_tubu[inv],
        "is_aotu": u_aotu[inv],
    }


def _rewire_olfactory_pn_kc_claws(
    *,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n: int,
    is_olf_kc: np.ndarray,
    is_olf_upn: np.ndarray,
    sides: np.ndarray,
    rewire_fraction: float,
    conserve_conductance: bool,
    rng: np.random.Generator,
) -> tuple[int, int, int, float]:
    """In-place Efraimidis-Spirakis olfactory uPN -> KC calyx claw rewiring.

    Strictly operates inside Block-0 olfactory KC CSR rows (``0 <= row < n``),
    preserving exact ``w_tri_indptr``, ``nnz``, strictly sorted CSR column
    indices, exact per-KC in-degree, and (when ``conserve_conductance=True``)
    exact per-KC total excitatory calyx conductance.
    """
    olf_kc_rows = np.where(is_olf_kc)[0]
    if len(olf_kc_rows) == 0 or rewire_fraction <= 0.0:
        return 0, 0, 0, 0.0

    # Pass 1: collect empirical ipsilateral uPN claw counts & weights per hemisphere
    is_side_l = sides == "L"
    is_side_r = sides == "R"
    upn_counts_l = np.zeros(n, dtype=np.int32)
    upn_counts_r = np.zeros(n, dtype=np.int32)
    upn_weights_l: list[np.ndarray] = []
    upn_weights_r: list[np.ndarray] = []
    kc_claw_records: list[tuple[int, int, np.ndarray]] = []

    for kc_idx_raw in olf_kc_rows:
        kc_idx = int(kc_idx_raw)
        if is_side_l[kc_idx]:
            h_code = 0
            side_mask = is_side_l
        elif is_side_r[kc_idx]:
            h_code = 1
            side_mask = is_side_r
        else:
            continue
        start = int(indptr[kc_idx])
        end = int(indptr[kc_idx + 1])
        if end <= start:
            continue
        row_pre = indices[start:end] % n
        ipsi_mask = is_olf_upn[row_pre] & side_mask[row_pre]
        if not np.any(ipsi_mask):
            continue
        pos_ipsi = np.where(ipsi_mask)[0]
        pre_ipsi = row_pre[pos_ipsi]
        if h_code == 0:
            np.add.at(upn_counts_l, pre_ipsi, 1)
            if not conserve_conductance:
                upn_weights_l.append(data[start + pos_ipsi])
        else:
            np.add.at(upn_counts_r, pre_ipsi, 1)
            if not conserve_conductance:
                upn_weights_r.append(data[start + pos_ipsi])
        kc_claw_records.append((kc_idx, h_code, pos_ipsi))

    if not kc_claw_records:
        return 0, 0, 0, 0.0

    # Build hemisphere-specific candidate pools weighted by empirical calyx claw share (exact p_glom!)
    pu_l = np.where(upn_counts_l > 0)[0].astype(np.int32)
    pw_l = upn_counts_l[pu_l].astype(np.float64)
    pu_r = np.where(upn_counts_r > 0)[0].astype(np.int32)
    pw_r = upn_counts_r[pu_r].astype(np.float64)
    pool_u = (pu_l, pu_r)
    pool_w = (pw_l, pw_r)
    pool_w_sample = (
        np.concatenate(upn_weights_l).astype(np.float32, copy=False) if upn_weights_l else np.empty(0, dtype=np.float32),
        np.concatenate(upn_weights_r).astype(np.float32, copy=False) if upn_weights_r else np.empty(0, dtype=np.float32),
    )

    # Pass 2: Efraimidis-Spirakis weighted sampling without replacement per olfactory KC row
    n_claws_rewired = 0
    n_kcs_rewired = 0
    max_deg_diff = 0
    max_cond_diff = 0.0
    occ_buf = np.zeros(n, dtype=bool)

    for kc_idx, h_code, pos_ipsi in kc_claw_records:
        pu = pool_u[h_code]
        pw = pool_w[h_code]
        m_pool = len(pu)
        if m_pool == 0:
            continue

        start = int(indptr[kc_idx])
        end = int(indptr[kc_idx + 1])
        deg_before = end - start
        row_cols = indices[start:end].copy()
        row_vals = data[start:end].copy()
        sum_before = float(np.sum(row_vals, dtype=np.float64))

        if rewire_fraction >= 1.0:
            pos_rew = pos_ipsi
        else:
            sel = rng.random(len(pos_ipsi)) < rewire_fraction
            if not np.any(sel):
                continue
            pos_rew = pos_ipsi[sel]

        k = int(len(pos_rew))
        if k == 0:
            continue

        # Identify presynaptic neurons already occupying non-rewired slots in this CSR row
        row_pre = row_cols % n
        keep_mask = np.ones(deg_before, dtype=bool)
        keep_mask[pos_rew] = False
        keep_pre = row_pre[keep_mask]
        if len(keep_pre) > 0:
            occ_buf[keep_pre] = True
            avail = ~occ_buf[pu]
            occ_buf[keep_pre] = False
            cand_u = pu[avail]
            cand_w = pw[avail]
        else:
            cand_u = pu
            cand_w = pw

        m_cand = len(cand_u)
        if m_cand < k:
            # Too few disjoint candidates (only possible on tiny synthetic graphs); skip safely
            continue

        # Efraimidis-Spirakis (2006) weighted reservoir keys: minimize Exp(1) / w_i <=> maximize U^(1/w_i)
        exp_keys = rng.exponential(scale=1.0, size=m_cand) / cand_w
        if k == m_cand:
            chosen_idx = np.arange(m_cand, dtype=np.int64)
        else:
            chosen_idx = np.argpartition(exp_keys, k - 1)[:k]
        new_pre = cand_u[chosen_idx]

        # Preserve each claw's axonal delay bin while updating presynaptic uPN partner
        old_delays = row_cols[pos_rew] // n
        row_cols[pos_rew] = old_delays * n + new_pre

        if conserve_conductance:
            if k > 1:
                row_vals[pos_rew] = row_vals[pos_rew][rng.permutation(k)]
        elif len(pool_w_sample[h_code]) > 0:
            w_draw = pool_w_sample[h_code][rng.integers(0, len(pool_w_sample[h_code]), size=k)]
            row_vals[pos_rew] = w_draw

        # Maintain strict CSR ascending column order in-place without changing indptr or nnz
        order = np.argsort(row_cols, kind="mergesort")
        indices[start:end] = row_cols[order]
        data[start:end] = row_vals[order]

        deg_after = int(indptr[kc_idx + 1] - indptr[kc_idx])
        max_deg_diff = max(max_deg_diff, abs(deg_after - deg_before))
        sum_after = float(np.sum(data[start:end], dtype=np.float64))
        max_cond_diff = max(max_cond_diff, abs(sum_after - sum_before))

        n_claws_rewired += k
        n_kcs_rewired += 1

    return n_claws_rewired, n_kcs_rewired, max_deg_diff, max_cond_diff


def _apply_synaptic_weight_cv(
    *,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n: int,
    is_orn: np.ndarray,
    is_alpn: np.ndarray,
    syn_cv: float,
    orn_pn_cv: float,
    preserve_ei_balance: bool,
    rng: np.random.Generator,
) -> int:
    """Apply unit-mean log-normal synaptic CV with optional multi-input per-row E/I normalization."""
    nnz = int(len(data))
    if nnz == 0 or (syn_cv <= 0.0 and orn_pn_cv <= 0.0):
        return 0

    sum_pre = _row_sums_csr(indptr, data) if preserve_ei_balance else None

    if syn_cv > 0.0:
        sigma = math.sqrt(math.log1p(syn_cv * syn_cv))
        mu = -0.5 * sigma * sigma
        z = rng.standard_normal(nnz, dtype=np.float32)
        mult = np.exp(np.float32(mu) + np.float32(sigma) * z)
        np.clip(mult, np.float32(0.25), np.float32(3.0), out=mult)
    else:
        mult = np.ones(nnz, dtype=np.float32)

    # Override ORN -> ALPN Block-0 edges with dedicated peripheral olfactory synaptic CV
    if orn_pn_cv > 0.0 and abs(orn_pn_cv - syn_cv) > 1e-12:
        alpn_rows = np.where(is_alpn)[0]
        if len(alpn_rows) > 0 and np.any(is_orn):
            sigma_op = math.sqrt(math.log1p(orn_pn_cv * orn_pn_cv))
            mu_op = -0.5 * sigma_op * sigma_op
            for post_i in alpn_rows:
                s = int(indptr[post_i])
                e = int(indptr[post_i + 1])
                if e <= s:
                    continue
                row_pre = indices[s:e] % n
                m_orn = is_orn[row_pre]
                k_orn = int(np.sum(m_orn))
                if k_orn == 0:
                    continue
                z_op = rng.standard_normal(k_orn, dtype=np.float32)
                m_vals = np.exp(np.float32(mu_op) + np.float32(sigma_op) * z_op)
                np.clip(m_vals, np.float32(0.25), np.float32(3.0), out=m_vals)
                mult[s + np.where(m_orn)[0]] = m_vals

    data *= mult

    if preserve_ei_balance and sum_pre is not None:
        row_deg = np.diff(indptr)
        sum_post = _row_sums_csr(indptr, data)
        scale = np.ones(len(row_deg), dtype=np.float32)
        multi = (row_deg >= 2) & (sum_post > 1e-12) & (sum_pre > 1e-12)
        scale[multi] = (sum_pre[multi] / sum_post[multi]).astype(np.float32)
        data *= np.repeat(scale, row_deg)

    return nnz


def _apply_biophysics_variability(
    *,
    out: dict[str, Any],
    n: int,
    channel_cv: float,
    covary_rho: float,
    v_th_jitter_mv: float,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """Apply co-varying ion-channel expression CV and spiking-only ``v_th`` jitter."""
    if n <= 0:
        return 0, 0.0

    # 1. Positively co-varying log-normal expression CV across passive & active conductances
    if channel_cv > 0.0:
        sigma = math.sqrt(math.log1p(channel_cv * channel_cv))
        mu = -0.5 * sigma * sigma
        rho = float(np.clip(covary_rho, 0.0, 0.99))
        a_sh = math.sqrt(rho)
        b_ind = math.sqrt(1.0 - rho)
        z_shared = rng.standard_normal(n, dtype=np.float32) if rho > 0.0 else None

        for key in _CHANNEL_CV_KEYS:
            if key not in out:
                continue
            vec = out[key]
            if len(vec) != n:
                continue
            z_ind = rng.standard_normal(n, dtype=np.float32)
            if z_shared is not None:
                z_eff = np.float32(a_sh) * z_shared + np.float32(b_ind) * z_ind
            else:
                z_eff = z_ind
            mult = np.exp(np.float32(mu) + np.float32(sigma) * z_eff)
            np.clip(mult, np.float32(0.35), np.float32(2.60), out=mult)
            pos = vec > 0.0
            if np.any(pos):
                vec[pos] = (vec[pos] * mult[pos]).astype(vec.dtype, copy=False)

    # 2. Spiking-only threshold jitter (strictly preserving graded non-spiking v_th = 1e6)
    n_vth_jittered = 0
    vth_std_mv = 0.0
    if v_th_jitter_mv > 0.0 and "v_th" in out and "is_spiking" in out:
        is_sp = np.asarray(out["is_spiking"]) > 0.5
        n_sp = int(np.sum(is_sp))
        if n_sp > 0:
            v_th = out["v_th"]
            v_th_before = v_th[is_sp].astype(np.float64, copy=True)
            dv = rng.normal(0.0, v_th_jitter_mv, size=n_sp).astype(np.float32)
            clip_lim = max(_VTH_JITTER_CLIP_MV, 3.0 * float(v_th_jitter_mv))
            np.clip(dv, -clip_lim, clip_lim, out=dv)
            v_new = v_th[is_sp] + dv
            if "e_l" in out and len(out["e_l"]) == n:
                min_vth = np.asarray(out["e_l"], dtype=np.float32)[is_sp] + np.float32(_VTH_MIN_ABOVE_EL_MV)
                v_new = np.maximum(v_new, min_vth)
            v_th[is_sp] = v_new.astype(v_th.dtype, copy=False)
            n_vth_jittered = n_sp
            vth_std_mv = float(np.std(v_th[is_sp].astype(np.float64) - v_th_before))

    return n_vth_jittered, vth_std_mv


def _collect_pathway_positions(
    *,
    indptr: np.ndarray,
    indices: np.ndarray,
    n: int,
    block: int,
    pre_mask: np.ndarray,
    post_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect CSR positions and postsynaptic neuron indices for a targeted pathway."""
    if len(post_rows) == 0 or not np.any(pre_mask):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32)
    pos_parts: list[np.ndarray] = []
    post_parts: list[np.ndarray] = []
    row_offset = int(block) * int(n)
    for post_i in post_rows:
        r = row_offset + int(post_i)
        s = int(indptr[r])
        e = int(indptr[r + 1])
        if e <= s:
            continue
        row_pre = indices[s:e] % n
        hit = np.where(pre_mask[row_pre])[0]
        if len(hit) > 0:
            pos_parts.append(s + hit.astype(np.int64))
            post_parts.append(np.full(len(hit), int(post_i), dtype=np.int32))
    if not pos_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32)
    return np.concatenate(pos_parts), np.concatenate(post_parts)


def _scale_bilateral_pathway(
    *,
    data: np.ndarray,
    positions: np.ndarray,
    post_indices: np.ndarray,
    sides: np.ndarray,
    center_lr: bool,
    delta_asym: float,
) -> bool:
    """Optionally center L/R conductance parity and apply ``(1 +/- delta_asym)`` by postsynaptic side."""
    if len(positions) == 0:
        return False
    p_sides = sides[post_indices]
    m_l = p_sides == "L"
    m_r = p_sides == "R"
    pos_l = positions[m_l]
    pos_r = positions[m_r]
    if len(pos_l) == 0 and len(pos_r) == 0:
        return False

    centered = False
    if center_lr and len(pos_l) > 0 and len(pos_r) > 0:
        w_l = float(np.sum(data[pos_l], dtype=np.float64))
        w_r = float(np.sum(data[pos_r], dtype=np.float64))
        if w_l > 1e-12 and w_r > 1e-12:
            target = 0.5 * (w_l + w_r)
            data[pos_l] *= np.float32(target / w_l)
            data[pos_r] *= np.float32(target / w_r)
            centered = True

    if abs(delta_asym) > 0.0:
        if len(pos_r) > 0:
            data[pos_r] *= np.float32(max(0.05, 1.0 + delta_asym))
        if len(pos_l) > 0:
            data[pos_l] *= np.float32(max(0.05, 1.0 - delta_asym))

    return centered


def _apply_steering_handedness(
    *,
    out: dict[str, Any],
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n: int,
    masks: dict[str, np.ndarray],
    sides: np.ndarray,
    cfg: IndividualityConfig,
    rng: np.random.Generator,
) -> tuple[float, bool]:
    """Apply zero-mean structural CX/LAL/DN steering handedness and DN threshold asymmetry."""
    if cfg.steering_lr_asym_std > 0.0 and cfg.steering_lr_asym_max > 0.0:
        raw_d = float(rng.normal(0.0, cfg.steering_lr_asym_std))
        delta_hand = float(np.clip(raw_d, -cfg.steering_lr_asym_max, cfg.steering_lr_asym_max))
    else:
        delta_hand = 0.0

    # Disjoint postsynaptic populations to guarantee zero double-scaling and per-type L/R parity
    rows_dna01 = np.where(masks["is_dna01"])[0]
    rows_dna02 = np.where(masks["is_dna02"])[0]
    rows_dna03 = np.where(masks["is_dna03"])[0]
    rows_dn_other = np.where(masks["is_dn_turn_other"])[0]
    rows_lal = np.where(masks["is_lal"])[0]
    rows_fb_tgt = np.where(masks["is_fb_tgt"])[0]

    any_centered = False

    # 1. Excitatory steering pathways (delta_hand > 0 strengthens RIGHT hemisphere -> right turn)
    exc_pathways: tuple[tuple[np.ndarray, np.ndarray, float], ...] = (
        (masks["is_pfl3"], rows_dna02, delta_hand),
        (masks["is_pfl3"], rows_dna01, delta_hand),
        (masks["is_pfl3"], rows_dn_other, delta_hand),
        (masks["is_pfl3"], rows_dna03, delta_hand),
        (masks["is_pfl3"], rows_lal, delta_hand),
        (masks["is_pfl2"], rows_dna03, delta_hand),
        (masks["is_lal"], rows_dna02, delta_hand),
        (masks["is_lal"], rows_dna01, delta_hand),
        (masks["is_lal"], rows_dn_other, delta_hand),
        (masks["is_pfn"], rows_fb_tgt, 0.5 * delta_hand),
    )
    for pre_m, post_r, d_eff in exc_pathways:
        pos, p_idx = _collect_pathway_positions(
            indptr=indptr, indices=indices, n=n, block=0, pre_mask=pre_m, post_rows=post_r
        )
        if _scale_bilateral_pathway(
            data=data,
            positions=pos,
            post_indices=p_idx,
            sides=sides,
            center_lr=cfg.center_specimen_lr_bias,
            delta_asym=d_eff,
        ):
            any_centered = True

    # 2. Center inhibitory LAL -> DN_turn specimen baseline bias when requested (preserve parity)
    if cfg.center_specimen_lr_bias:
        for post_r in (rows_dna02, rows_dna01, rows_dn_other):
            for inh_blk in (1, 2):
                pos, p_idx = _collect_pathway_positions(
                    indptr=indptr,
                    indices=indices,
                    n=n,
                    block=inh_blk,
                    pre_mask=masks["is_lal"],
                    post_rows=post_r,
                )
                if _scale_bilateral_pathway(
                    data=data,
                    positions=pos,
                    post_indices=p_idx,
                    sides=sides,
                    center_lr=True,
                    delta_asym=0.0,
                ):
                    any_centered = True

    # 3. Correlated spiking DNa/DNb threshold asymmetry (lower v_th on R when delta_hand > 0)
    if (
        cfg.steering_dn_vth_asym_mv > 0.0
        and abs(delta_hand) > 0.0
        and "v_th" in out
        and "is_spiking" in out
    ):
        norm_denom = max(float(cfg.steering_lr_asym_max), 1e-6)
        dv_dn = float(
            np.clip(
                (delta_hand / norm_denom) * float(cfg.steering_dn_vth_asym_mv),
                -float(cfg.steering_dn_vth_asym_mv),
                float(cfg.steering_dn_vth_asym_mv),
            )
        )
        is_sp = np.asarray(out["is_spiking"]) > 0.5
        dn_sp = masks["is_dn_vth"] & is_sp
        dn_r = dn_sp & (sides == "R")
        dn_l = dn_sp & (sides == "L")
        v_th = out["v_th"]
        has_el = ("e_l" in out) and (len(out["e_l"]) == n)
        if np.any(dn_r):
            v_r = v_th[dn_r] - np.float32(dv_dn)
            if has_el:
                v_r = np.maximum(v_r, np.asarray(out["e_l"], dtype=np.float32)[dn_r] + np.float32(_VTH_MIN_ABOVE_EL_MV))
            v_th[dn_r] = v_r.astype(v_th.dtype, copy=False)
        if np.any(dn_l):
            v_l = v_th[dn_l] + np.float32(dv_dn)
            if has_el:
                v_l = np.maximum(v_l, np.asarray(out["e_l"], dtype=np.float32)[dn_l] + np.float32(_VTH_MIN_ABOVE_EL_MV))
            v_th[dn_l] = v_l.astype(v_th.dtype, copy=False)

    return delta_hand, any_centered


def _apply_dcn_visual_asymmetry(
    *,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n: int,
    masks: dict[str, np.ndarray],
    sides: np.ndarray,
    cfg: IndividualityConfig,
    rng: np.random.Generator,
) -> tuple[float, str, bool]:
    """Apply developmental L/R asymmetry to contralateral LC14 DCNs or homologous fixation VPNs."""
    if cfg.dcn_lr_asym_std > 0.0 and cfg.dcn_lr_asym_max > 0.0:
        raw_d = float(rng.normal(0.0, cfg.dcn_lr_asym_std))
        delta_dcn = float(np.clip(raw_d, -cfg.dcn_lr_asym_max, cfg.dcn_lr_asym_max))
    else:
        delta_dcn = 0.0

    blk0_end = int(indptr[n]) if len(indptr) > n else 0
    if blk0_end <= 0:
        return 0.0, "none", False

    blk0_pre = indices[:blk0_end] % n
    row_deg_blk0 = np.diff(indptr[: n + 1])

    # Primary substrate: Dorsal Cluster Neurons (LC14a-1, LC14a-2, LC14b) contralateral projections
    is_dcn = masks["is_dcn"]
    if np.any(is_dcn):
        dcn_pos = np.where(is_dcn[blk0_pre])[0]
        if len(dcn_pos) > 0:
            blk0_post = np.repeat(np.arange(n, dtype=np.int32), row_deg_blk0)
            pre_s = sides[blk0_pre[dcn_pos]]
            post_i = blk0_post[dcn_pos]
            post_s = sides[post_i]
            contra = (pre_s != post_s) & ((pre_s == "L") | (pre_s == "R")) & ((post_s == "L") | (post_s == "R"))
            if np.any(contra):
                c_pos = dcn_pos[contra]
                c_post = post_i[contra]
                centered = _scale_bilateral_pathway(
                    data=data,
                    positions=c_pos,
                    post_indices=c_post,
                    sides=sides,
                    center_lr=cfg.center_specimen_lr_bias,
                    delta_asym=delta_dcn,
                )
                return delta_dcn, "LC14_contralateral", centered

    # Homologous fallback for presets without optic-lobe intrinsic cells: LC10/LC12/LC15/MeTu -> TuBu/AOTU/LAL
    is_visfix = masks["is_visfix"]
    if np.any(is_visfix):
        vf_pos = np.where(is_visfix[blk0_pre])[0]
        if len(vf_pos) > 0:
            blk0_post = np.repeat(np.arange(n, dtype=np.int32), row_deg_blk0)
            vf_post = blk0_post[vf_pos]
            is_tubu = masks["is_tubu"]
            is_aotu = masks["is_aotu"]
            is_lal = masks["is_lal"]

            m_tubu = is_tubu[vf_post]
            m_aotu = is_aotu[vf_post] & (~m_tubu)
            m_lal = is_lal[vf_post] & (~m_tubu) & (~m_aotu)
            m_other = (~m_tubu) & (~m_aotu) & (~m_lal)

            any_centered = False
            for sub_m in (m_tubu, m_aotu, m_lal, m_other):
                if not np.any(sub_m):
                    continue
                if _scale_bilateral_pathway(
                    data=data,
                    positions=vf_pos[sub_m],
                    post_indices=vf_post[sub_m],
                    sides=sides,
                    center_lr=cfg.center_specimen_lr_bias,
                    delta_asym=delta_dcn,
                ):
                    any_centered = True
            return delta_dcn, "LC10_LC12_LC15_MeTu_fallback", any_centered

    return 0.0, "none", False


def _sync_ort_weights_from_w_tri(
    *,
    out: dict[str, Any],
    w_tri_indptr: np.ndarray,
    w_tri_indices: np.ndarray,
    w_tri_data: np.ndarray,
    n: int,
) -> None:
    """Keep companion ``w_ort_data`` synchronized with Block-1 ``w_tri_data`` if present."""
    if not ("w_ort_indptr" in out and "w_ort_indices" in out and "w_ort_data" in out):
        return
    ort_data = out["w_ort_data"]
    if len(ort_data) == 0 or len(w_tri_indptr) <= 2 * n:
        return
    blk1_start = int(w_tri_indptr[n])
    blk1_end = int(w_tri_indptr[2 * n])
    if blk1_end <= blk1_start:
        return

    ort_indptr = out["w_ort_indptr"]
    ort_indices = out["w_ort_indices"]
    blk1_cols = w_tri_indices[blk1_start:blk1_end].astype(np.int64, copy=False)
    ort_cols = ort_indices.astype(np.int64, copy=False)
    stride = np.int64(max(int(blk1_cols.max()), int(ort_cols.max())) + 1)

    blk1_rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(w_tri_indptr[n : 2 * n + 1]))
    blk1_keys = blk1_rows * stride + blk1_cols

    ort_rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(ort_indptr))
    ort_keys = ort_rows * stride + ort_cols

    pos = np.searchsorted(blk1_keys, ort_keys)
    valid = (pos < len(blk1_keys)) & (blk1_keys[np.minimum(pos, len(blk1_keys) - 1)] == ort_keys)
    ort_data_new = np.array(ort_data, copy=True)
    if np.any(valid):
        # Cap Ort entry to updated Block-1 weight so pure Rdl (tri_gaba - tri_ort) stays exact
        ort_data_new[valid] = np.minimum(ort_data_new[valid], w_tri_data[blk1_start + pos[valid]])
    out["w_ort_data"] = ort_data_new


# ---------------------------------------------------------------------------
# Public Table & Live-Engine Transform API
# ---------------------------------------------------------------------------
def apply_developmental_variability_tables(
    tables_np: Mapping[str, Any],
    individual_seed: int | None = None,
    config: IndividualityConfig | Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], IndividualityReport]:
    """Deterministically transform compiled MaleCNS tables for one individual fly.

    Args:
        tables_np: Compiled preset dictionary returned by ``load_preset_tables``.
        individual_seed: Integer seed specifying a unique individual fly. When
            ``None``, returns ``tables_np`` unmodified with zero copies/mutations.
        config: Optional ``IndividualityConfig`` (or mapping of overrides).

    Returns:
        ``(tables_out, report)`` where ``tables_out`` is the individualized
        table dict (identical object to ``tables_np`` when ``individual_seed is None``)
        and ``report`` is an ``IndividualityReport`` summarizing exact metrics.
    """
    t0 = time.perf_counter()

    if individual_seed is None:
        report = IndividualityReport(
            individual_seed=None,
            active=False,
            n_kc_claws_rewired=0,
            n_olf_kcs_rewired=0,
            delta_handedness=0.0,
            delta_dcn_asym=0.0,
            dcn_substrate="none",
            ei_log_mae=0.0,
            max_kc_degree_diff=0,
            max_kc_conductance_diff=0.0,
            n_synapses_perturbed=0,
            n_spiking_vth_jittered=0,
            v_th_jitter_std_mv=0.0,
            specimen_lr_centered=False,
            transform_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return tables_np, report  # type: ignore[return-value]

    if isinstance(individual_seed, bool) or not isinstance(individual_seed, (int, np.integer)):
        raise TypeError(f"individual_seed must be an integer or None, got {type(individual_seed).__name__}")

    seed_int = int(individual_seed)
    cfg = IndividualityConfig.from_mapping(config)
    rng_rewire, rng_syn, rng_bio, rng_hand, rng_dcn = _spawn_rngs(seed_int)

    # Shallow copy dict and deep-copy all mutable structural & biophysical arrays (prevents CPU aliasing)
    out: dict[str, Any] = dict(tables_np)
    indptr = np.asarray(tables_np["w_tri_indptr"])
    out["w_tri_indptr"] = np.array(indptr, copy=True)
    out["w_tri_indices"] = np.array(tables_np["w_tri_indices"], copy=True)
    out["w_tri_data"] = np.array(tables_np["w_tri_data"], copy=True)
    for key in _MUTABLE_BIO_KEYS:
        if key in tables_np:
            out[key] = np.array(tables_np[key], copy=True)

    n = int(np.asarray(tables_np["n_neurons"]).reshape(-1)[0])
    w_indptr = out["w_tri_indptr"]
    w_indices = out["w_tri_indices"]
    w_data = out["w_tri_data"]

    sum_baseline = _row_sums_csr(w_indptr, w_data)

    tp_arr = np.asarray(tables_np["cell_types"])
    sides_raw = np.asarray(tables_np["sides"])
    sides_arr = sides_raw if sides_raw.dtype.kind == "U" else sides_raw.astype(str, copy=False)
    masks = _classify_cell_types(tp_arr)

    # 1. Stochastic Olfactory uPN -> KC Calyx Claw Rewiring
    n_kc_claws_rewired = 0
    n_olf_kcs_rewired = 0
    max_kc_deg_diff = 0
    max_kc_cond_diff = 0.0
    if cfg.enable_pn_kc_rewiring and cfg.pn_kc_rewire_fraction > 0.0:
        n_kc_claws_rewired, n_olf_kcs_rewired, max_kc_deg_diff, max_kc_cond_diff = _rewire_olfactory_pn_kc_claws(
            indptr=w_indptr,
            indices=w_indices,
            data=w_data,
            n=n,
            is_olf_kc=masks["is_olf_kc"],
            is_olf_upn=masks["is_olf_upn"],
            sides=sides_arr,
            rewire_fraction=float(cfg.pn_kc_rewire_fraction),
            conserve_conductance=bool(cfg.pn_kc_conserve_conductance),
            rng=rng_rewire,
        )

    # 2. Synaptic Weight CV with Per-Row Multi-Input E/I Balance Preservation
    n_syn_perturbed = 0
    if cfg.enable_synaptic_cv and (cfg.synaptic_weight_cv > 0.0 or cfg.orn_pn_weight_cv > 0.0):
        n_syn_perturbed = _apply_synaptic_weight_cv(
            indptr=w_indptr,
            indices=w_indices,
            data=w_data,
            n=n,
            is_orn=masks["is_orn"],
            is_alpn=masks["is_alpn"],
            syn_cv=float(cfg.synaptic_weight_cv),
            orn_pn_cv=float(cfg.orn_pn_weight_cv),
            preserve_ei_balance=bool(cfg.preserve_ei_balance),
            rng=rng_syn,
        )

    # 3. Biophysical Ion-Channel Expression CV & Spiking-Only Threshold Jitter
    n_vth_jittered = 0
    vth_std_mv = 0.0
    if cfg.enable_biophysics_cv:
        n_vth_jittered, vth_std_mv = _apply_biophysics_variability(
            out=out,
            n=n,
            channel_cv=float(cfg.channel_expression_cv),
            covary_rho=float(cfg.channel_covary_rho),
            v_th_jitter_mv=float(cfg.v_th_jitter_mv),
            rng=rng_bio,
        )

    # 4. Persistent Structural Steering Handedness (CX / LAL / DN)
    delta_hand = 0.0
    hand_centered = False
    if cfg.enable_lr_handedness:
        delta_hand, hand_centered = _apply_steering_handedness(
            out=out,
            indptr=w_indptr,
            indices=w_indices,
            data=w_data,
            n=n,
            masks=masks,
            sides=sides_arr,
            cfg=cfg,
            rng=rng_hand,
        )

    # 5. Visual-Fixation DCN (LC14) / Homologous VPN L/R Idiosyncrasy
    delta_dcn = 0.0
    dcn_substrate = "none"
    dcn_centered = False
    if cfg.enable_dcn_visual_asym:
        delta_dcn, dcn_substrate, dcn_centered = _apply_dcn_visual_asymmetry(
            indptr=w_indptr,
            indices=w_indices,
            data=w_data,
            n=n,
            masks=masks,
            sides=sides_arr,
            cfg=cfg,
            rng=rng_dcn,
        )

    # 6. Keep companion Ort histamine matrix coherent with Block 1 when present
    if n_syn_perturbed > 0:
        _sync_ort_weights_from_w_tri(
            out=out,
            w_tri_indptr=w_indptr,
            w_tri_indices=w_indices,
            w_tri_data=w_data,
            n=n,
        )

    sum_final = _row_sums_csr(w_indptr, w_data)
    ei_log_mae = _compute_ei_log_mae(sum_baseline, sum_final, n)

    report = IndividualityReport(
        individual_seed=seed_int,
        active=True,
        n_kc_claws_rewired=int(n_kc_claws_rewired),
        n_olf_kcs_rewired=int(n_olf_kcs_rewired),
        delta_handedness=float(delta_hand),
        delta_dcn_asym=float(delta_dcn),
        dcn_substrate=dcn_substrate,
        ei_log_mae=float(ei_log_mae),
        max_kc_degree_diff=int(max_kc_deg_diff),
        max_kc_conductance_diff=float(max_kc_cond_diff),
        n_synapses_perturbed=int(n_syn_perturbed),
        n_spiking_vth_jittered=int(n_vth_jittered),
        v_th_jitter_std_mv=float(vth_std_mv),
        specimen_lr_centered=bool(hand_centered or dcn_centered),
        transform_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return out, report


def sync_tables_to_engine(
    engine: Any,
    tables_np: dict[str, Any],
    *,
    dendrites: Any | None = None,
    pan_plasticity: Any | None = None,
    glia: Any | None = None,
    hh_solver: Any | None = None,
    spatial_neuromod: Any | None = None,
) -> None:
    """Synchronize individualized ``tables_np`` into a live ``MaleCNSEngine`` and subsystems.

    Updates ``w_tri_gpu``, ``km_orig_w``, ``w_ort_gpu``, all biophysical leak and
    active-channel tensors, ``_v_th_base``, OU noise drifts, and any attached
    ``MultiBranchDendriticTree``, ``PanCNSPlasticity``, ``GliaMetabolismSleepEngine``,
    ``SubMsHHEphapticSolver``, and ``SpatialNeuromodulatorGrid`` structural caches.
    """
    import torch

    dev = engine.device
    n = int(engine.num_neurons)
    d_bins = int(engine.n_delay_bins)
    t = tables_np
    engine.tables_np = t

    # 1. Chemical synaptic CSR matrices & baseline KC->MBON weights
    engine.w_tri_gpu = torch.sparse_csr_tensor(
        torch.from_numpy(np.array(t["w_tri_indptr"], copy=True)).to(device=dev, dtype=torch.int32),
        torch.from_numpy(np.array(t["w_tri_indices"], copy=True)).to(device=dev, dtype=torch.int32),
        torch.from_numpy(np.array(t["w_tri_data"], copy=True)).to(device=dev, dtype=torch.float32),
        size=(3 * n, d_bins * n),
        device=dev,
    )
    if engine.km_csr_pos.numel() > 0:
        engine.km_orig_w = engine.w_tri_gpu.values().index_select(0, engine.km_csr_pos).clone()
    if getattr(engine, "_has_ort_csr", False) and "w_ort_data" in t and len(t["w_ort_data"]) > 0:
        engine.w_ort_gpu = torch.sparse_csr_tensor(
            torch.from_numpy(np.array(t["w_ort_indptr"], copy=True)).to(device=dev, dtype=torch.int32),
            torch.from_numpy(np.array(t["w_ort_indices"], copy=True)).to(device=dev, dtype=torch.int32),
            torch.from_numpy(np.array(t["w_ort_data"], copy=True)).to(device=dev, dtype=torch.float32),
            size=(n, d_bins * n),
            device=dev,
        )

    # 2. Per-neuron passive & active biophysical vectors (copy=True avoids CPU aliasing)
    def _copy_col(attr_name: str, key: str) -> None:
        if key in t and hasattr(engine, attr_name):
            src = torch.from_numpy(np.array(t[key], copy=True)).to(device=dev, dtype=torch.float32).unsqueeze(1)
            getattr(engine, attr_name).copy_(src)

    for attr in (
        "g_ld",
        "g_ls",
        "g_lsoma",
        "g_c",
        "g_cbf",
        "v_th",
        "gbar_a",
        "gbar_shab",
        "gbar_nap",
        "gbar_cat",
        "gbar_cal",
        "gbar_ih",
        "gbar_shaker",
        "gbar_kna",
        "c_d",
        "dg_dsk",
        "dg_kcnq",
        "f_ach_slow",
        "u_stp_0",
    ):
        _copy_col(attr, attr)
    if "c_d" in t and hasattr(engine, "inv_cd"):
        dt_e = float(getattr(engine, "dt_ms", 1.0))
        engine.inv_cd.copy_(dt_e / engine.c_d.clamp_min(0.25))
        engine.inv_cd_trunk.copy_(dt_e / (engine._tree_trunk_frac * engine.c_d).clamp_min(0.15))
    if "f_ach_slow" in t and hasattr(engine, "f_ach_fast"):
        engine.f_ach_slow.clamp_(0.0, 1.0)
        engine.f_ach_fast.copy_(1.0 - engine.f_ach_slow)
    if "u_stp_0" in t and hasattr(engine, "inv_u_stp_0"):
        engine.inv_u_stp_0.copy_(1.0 / torch.clamp(engine.u_stp_0, min=1e-4))
    if "tau_rec_stp" in t and hasattr(engine, "_tau_rec_base"):
        src_tr = torch.from_numpy(np.array(t["tau_rec_stp"], copy=True)).to(device=dev, dtype=torch.float32).unsqueeze(1)
        engine._tau_rec_base.copy_(src_tr.clamp_min(1.0))
    if hasattr(engine, "g_tonic_ach"):
        if "g_tonic_ach" in t:
            _copy_col("g_tonic_ach", "g_tonic_ach")
        else:
            engine.g_tonic_ach.zero_()
    if hasattr(engine, "_cat_rel_gain_vec"):
        engine._cat_rel_gain_vec.fill_(float(engine.cat_rel_gain))
    if hasattr(engine, "_stp_x_floor_vec"):
        engine._stp_x_floor_vec.fill_(float(engine.stp_x_floor))
    if hasattr(engine, "_tau_dsk_vec"):
        engine._tau_dsk_vec.fill_(float(engine.params["tau_dsk_ms"]))
    if hasattr(engine, "_tau_kcnq_vec"):
        engine._tau_kcnq_vec.fill_(float(engine.params["tau_kcnq_ms"]))
    if hasattr(engine, "_cell_diversity_z"):
        engine._cell_diversity_z.zero_()
    if hasattr(engine, "_em_scale_vec"):
        engine._em_scale_vec.fill_(1.0)

    # Preserve PFNa Cav3 / Ih g_ld coupling rule from MaleCNSEngine.__init__
    pfna_idx = engine.resolve_indices("PFNa")
    if len(pfna_idx) > 0:
        pf_t = torch.from_numpy(pfna_idx).to(device=dev, dtype=torch.long)
        engine.gbar_cat.index_copy_(0, pf_t, torch.clamp(1.50 * engine.g_ld.index_select(0, pf_t), 0.65, 1.15))
        engine.gbar_ih.index_copy_(0, pf_t, torch.clamp(0.42 * engine.g_ld.index_select(0, pf_t), 0.18, 0.35))

    engine._v_th_base.copy_(engine.v_th)
    engine._gbar_nap_base.copy_(engine.gbar_nap)
    engine._gbar_shaker_base.copy_(engine.gbar_shaker)
    engine._g_c_base.copy_(engine.g_c)

    engine.g_ld_trunk.copy_(engine._tree_trunk_frac * engine.g_ld)
    engine.g_ld_el.copy_(engine.g_ld * engine.e_l)
    engine.g_ld_el_trunk.copy_(engine.g_ld_trunk * engine.e_l)
    engine.g_ls_el.copy_(engine.g_ls * engine.e_l)
    engine.g_lsoma_el.copy_(engine.g_lsoma * engine.e_l)
    if hasattr(engine, "_rebuild_nmda_csr"):
        engine._rebuild_nmda_csr(t)
    engine.soma_spikelet.copy_(
        float(engine.params["soma_spikelet_mv"]) * (engine.g_cbf / (engine.g_lsoma + engine.g_cbf + 0.25))
    )

    ou_s = engine.ou_noise_scale if engine.enable_ou_noise else 0.0
    ou_diff = math.sqrt(max(0.0, 1.0 - engine.q_bg * engine.q_bg))
    engine.ou_drift_e.copy_(engine.g_ld * (float(engine.params["ou_mu_e_rel"]) * (1.0 - engine.q_bg) * ou_s))
    engine.ou_std_e.copy_(engine.g_ld * (float(engine.params["ou_sigma_e_rel"]) * ou_diff * ou_s))
    engine.ou_drift_i.copy_(engine.g_ld * (float(engine.params["ou_mu_i_rel"]) * (1.0 - engine.q_bg) * ou_s))
    engine.ou_std_i.copy_(engine.g_ld * (float(engine.params["ou_sigma_i_rel"]) * ou_diff * ou_s))

    if hasattr(engine, "_apply_bilateral_em_completeness_scaling"):
        engine._apply_bilateral_em_completeness_scaling(t)
    if engine.km_csr_pos.numel() > 0:
        engine.km_orig_w = engine.w_tri_gpu.values().index_select(0, engine.km_csr_pos).clone()
    if hasattr(engine, "_apply_intrinsic_cell_diversity"):
        engine._apply_intrinsic_cell_diversity(t)
    if hasattr(engine, "_recompute_kinetic_decays"):
        engine._recompute_kinetic_decays()
    if hasattr(engine, "_apply_siz_homeostasis_scales"):
        engine._apply_siz_homeostasis_scales()

    # 3. Synchronize MultiBranchDendriticTree (branch biophysics + segregated w_branch_spmv + LUT cache)
    tree = dendrites if dendrites is not None else getattr(engine, "_dendrite_tree", None)
    if tree is not None:
        f_tot = float(tree.params["branch_cap_total_frac"])
        k_p = int(tree.n_primary_branches)
        g_ld_b = f_tot * engine.g_ld
        tree.g_l_branch.copy_(g_ld_b * tree.branch_cap_frac)
        tree.g_l_el_branch.copy_(tree.g_l_branch * engine.e_l)
        if hasattr(tree, "c_branch") and hasattr(tree, "inv_c_branch"):
            tree.c_branch.copy_(((f_tot * engine.c_d) * tree.branch_cap_frac).clamp_min(1e-4))
            tree.inv_c_branch.copy_(float(tree.dt_ms) / tree.c_branch)
            if hasattr(tree, "gamma_ca_branch"):
                tree.gamma_ca_branch.copy_(
                    0.022 * torch.clamp(torch.pow(1.5 / tree.c_branch.clamp_min(0.02), 0.65), 0.45, 2.80)
                )
        tree._g_nmda_cap.copy_(float(tree.params["nmda_cap_rel"]) * (tree.g_l_branch + tree.branch_g_ax_nS))

        w_prox = tree.branch_cap_frac[:, :k_p] / tree.branch_cap_frac[:, :k_p].sum(dim=1, keepdim=True).clamp_min(1e-6)
        w_dist = tree.branch_cap_frac[:, k_p:] / tree.branch_cap_frac[:, k_p:].sum(dim=1, keepdim=True).clamp_min(1e-6)
        cal_part = torch.cat((0.25 * w_prox, 0.75 * w_dist), dim=1)
        shal_part = torch.cat((0.35 * w_prox, 0.65 * w_dist), dim=1)
        tree.gbar_cal_branch.copy_((f_tot * engine.gbar_cal) * cal_part)
        tree.gbar_shal_branch.copy_((f_tot * engine.gbar_a) * shal_part)
        tree.dg_dsk_branch.copy_((f_tot * engine.dg_dsk) * tree.branch_cap_frac)
        tree.dg_bk_branch.copy_((f_tot * engine.dg_bk) * tree.branch_cap_frac)

        # Re-apply distal plateau calibration minimums against updated electrotonic trunk load
        if not tree.is_2p6d:
            g_ax_p = tree.branch_g_ax_nS[:, :4]
            g_ax_d = tree.branch_g_ax_nS[:, 4:]
            g_ser_d = (g_ax_d * g_ax_p) / (g_ax_d + g_ax_p).clamp_min(1e-6)
        else:
            g_ax_p_rep = torch.stack(
                (
                    tree.branch_g_ax_nS[:, 0], tree.branch_g_ax_nS[:, 0], tree.branch_g_ax_nS[:, 0],
                    tree.branch_g_ax_nS[:, 1], tree.branch_g_ax_nS[:, 1], tree.branch_g_ax_nS[:, 1],
                ),
                dim=1,
            )
            g_ax_d = tree.branch_g_ax_nS[:, 2:]
            g_ser_d = (g_ax_d * g_ax_p_rep) / (g_ax_d + g_ax_p_rep).clamp_min(1e-6)
        g_trunk_load = engine.g_ld + engine.g_ls + engine.g_lsoma
        g_in_dist = tree.g_l_branch[:, k_p:] + (g_ser_d * g_trunk_load) / (g_ser_d + g_trunk_load).clamp_min(1e-6)

        tp_np = t["cell_types"].astype(str)
        fw_np = t["flywire_types"].astype(str) if "flywire_types" in t else np.full(n, "", dtype="U1")
        fam_np = t["family_id"] if "family_id" in t else np.zeros(n, dtype=np.int32)
        is_pc1_np = np.array(
            [x.startswith(("pC1", "P1")) or f.startswith("pC1") for x, f in zip(tp_np, fw_np)], dtype=bool
        )
        is_cx_plat_np = np.array([x.startswith(("EPG", "hDelta", "FC2")) for x in tp_np], dtype=bool)
        is_mn_slow_inter_np = (fam_np == 19) | (fam_np == 20)
        if np.any(is_pc1_np):
            m_t = torch.from_numpy(is_pc1_np).to(device=dev)
            tree.gbar_cal_branch[m_t, k_p:] = torch.maximum(tree.gbar_cal_branch[m_t, k_p:], 0.58 * g_in_dist[m_t])
            tree.dg_dsk_branch[m_t, k_p:] = torch.maximum(tree.dg_dsk_branch[m_t, k_p:], 0.10 * g_in_dist[m_t])
            tree.dg_bk_branch[m_t, k_p:] = torch.maximum(tree.dg_bk_branch[m_t, k_p:], 0.10 * g_in_dist[m_t])
        if np.any(is_cx_plat_np):
            m_t = torch.from_numpy(is_cx_plat_np).to(device=dev)
            tree.gbar_cal_branch[m_t, k_p:] = torch.maximum(tree.gbar_cal_branch[m_t, k_p:], 0.42 * g_in_dist[m_t])
            tree.dg_dsk_branch[m_t, k_p:] = torch.maximum(tree.dg_dsk_branch[m_t, k_p:], 0.25 * g_in_dist[m_t])
            tree.dg_bk_branch[m_t, k_p:] = torch.maximum(tree.dg_bk_branch[m_t, k_p:], 0.25 * g_in_dist[m_t])
        if np.any(is_mn_slow_inter_np):
            m_t = torch.from_numpy(is_mn_slow_inter_np).to(device=dev)
            tree.gbar_cal_branch[m_t, k_p:] = torch.maximum(tree.gbar_cal_branch[m_t, k_p:], 0.50 * g_in_dist[m_t])
            tree.dg_dsk_branch[m_t, k_p:] = torch.maximum(tree.dg_dsk_branch[m_t, k_p:], 0.85 * g_in_dist[m_t])
            tree.dg_bk_branch[m_t, k_p:] = torch.maximum(tree.dg_bk_branch[m_t, k_p:], 0.85 * g_in_dist[m_t])
            div_z = getattr(engine, "_cell_diversity_z", None)
            if div_z is not None and bool(getattr(engine, "enable_intrinsic_cell_diversity", False)):
                z_np = div_z.detach().cpu().squeeze(1).numpy()
                slow_idxs = np.where(fam_np == 20)[0]
                excl_idx = int(slow_idxs[0]) if len(slow_idxs) > 0 else -1
                tonic_mn_np = is_mn_slow_inter_np & (z_np < -0.25)
                if 0 <= excl_idx < len(tonic_mn_np):
                    tonic_mn_np[excl_idx] = False
                if np.any(tonic_mn_np):
                    tm_t = torch.from_numpy(tonic_mn_np).to(device=dev)
                    tree.dg_dsk_branch[tm_t, k_p:] = tree.dg_dsk_branch[tm_t, k_p:] * 0.60

        if hasattr(tree, "_plastic_lut_cache"):
            tree._plastic_lut_cache.clear()
        if hasattr(tree, "_cg_map"):
            tree._cg_map.clear()
        if hasattr(engine, "_cg_map"):
            engine._cg_map.clear()
        tree._build_segregated_branch_spmv(engine)

    # 4. Synchronize PanCNSPlasticity baseline edge weights & row normalization sums
    if pan_plasticity is not None:
        w_vals = engine.w_tri_gpu.values()
        for n_attr, pos_attr, orig_attr, row_sum_attr, edge_post_attr in (
            ("n_cx_edges", "cx_csr_pos", "cx_orig_w", "cx_row_base_sum", "cx_edge_post"),
            ("n_al_edges", "al_csr_pos", "al_orig_w", None, None),
            ("n_vnc_edges", "vnc_csr_pos", "vnc_orig_w", None, None),
            ("n_fbi_edges", "fbi_csr_pos", "fbi_orig_w", "fbi_row_base_sum", "fbi_edge_post"),
            ("n_fbe_edges", "fbe_csr_pos", "fbe_orig_w", "fbe_row_base_sum", "fbe_edge_post"),
            ("n_ka_edges", "ka_csr_pos", "ka_orig_w", None, None),
            ("n_op_edges", "op_csr_pos", "op_orig_w", None, None),
            ("n_lal_edges", "lal_csr_pos", "lal_orig_w", None, None),
            ("n_lal_relay_edges", "lal_relay_csr_pos", "lal_relay_orig_w", "lal_relay_row_base_sum", "lal_relay_edge_post"),
            ("n_lal_inh_edges", "lal_inh_csr_pos", "lal_inh_orig_w", None, None),
            ("n_op_inh_edges", "op_inh_csr_pos", "op_inh_orig_w", None, None),
        ):
            if getattr(pan_plasticity, n_attr, 0) > 0:
                new_orig = w_vals.index_select(0, getattr(pan_plasticity, pos_attr)).detach().clone().clamp_min_(0.0)
                setattr(pan_plasticity, orig_attr, new_orig)
                if row_sum_attr is not None and edge_post_attr is not None:
                    r_sum = getattr(pan_plasticity, row_sum_attr)
                    r_sum.zero_()
                    r_sum.index_add_(0, getattr(pan_plasticity, edge_post_attr), new_orig)
        q_mini_ach = getattr(engine, "q_mini_ach", None)
        for q_attr, orig_attr, pg_attr, ep_attr in (
            ("op_q_unit", "op_orig_w", "op_post_global", "op_edge_post"),
            ("lal_q_unit", "lal_orig_w", "lal_post_global", "lal_edge_post"),
        ):
            if hasattr(pan_plasticity, q_attr) and hasattr(pan_plasticity, orig_attr):
                orig_w = getattr(pan_plasticity, orig_attr)
                if orig_w.numel() > 0:
                    if isinstance(q_mini_ach, torch.Tensor) and q_mini_ach.numel() >= n:
                        pg = getattr(pan_plasticity, pg_attr).index_select(0, getattr(pan_plasticity, ep_attr))
                        q1 = (q_mini_ach.reshape(-1).index_select(0, pg) / 5.5).clamp(0.004, 0.06)
                    else:
                        q1 = torch.full_like(orig_w, 0.014)
                    setattr(pan_plasticity, q_attr, q1 * (1.0 / (1.0 + orig_w / (6.0 * q1))))

    # 5. Synchronize GliaMetabolismSleepEngine leak-conductance normalization buffers
    if glia is not None and hasattr(glia, "_g_ld"):
        glia._g_ld.copy_(engine.g_ld.squeeze(1).detach())
        if hasattr(glia, "_g_ls"):
            glia._g_ls.copy_(engine.g_ls.squeeze(1).detach())
            if hasattr(glia, "_g_tot"):
                glia._g_tot.copy_(glia._g_ls + glia._g_ld)
        if hasattr(glia, "_inv_g_ld_norm"):
            glia._inv_g_ld_norm.copy_(1.0 / (glia._g_ld + 0.1))
        if hasattr(glia, "params"):
            gp = glia.params
            if hasattr(glia, "_g_katp_max") and hasattr(glia, "_g_ls"):
                glia._g_katp_max.copy_(glia._g_ls * float(gp["katp_g_rel_max"]))
            if hasattr(glia, "_g_k_leak") and hasattr(glia, "_g_ls"):
                glia._g_k_leak.copy_(glia._g_ls * float(gp["k_leak_fraction"]))
            if hasattr(glia, "sleep_circuit_indices") and glia.sleep_circuit_indices.numel() > 0 and hasattr(glia, "_g_tot"):
                g_tot_slp = glia._g_tot.index_select(0, glia.sleep_circuit_indices)
                glia._sleep_g_sandman_max.copy_(g_tot_slp * float(gp["sandman_g_rel_max"]) * glia._slp_is_dfb_mask)
                glia._sleep_i_pacemaker.copy_(g_tot_slp * float(gp["dfb_pacemaker_mV"]) * glia._slp_is_dfb_mask)
            if hasattr(glia, "er5_indices") and glia.er5_indices.numel() > 0 and hasattr(glia, "_g_tot"):
                glia._er5_g_tot.copy_(glia._g_tot.index_select(0, glia.er5_indices))
            if hasattr(glia, "arousal_dn_indices") and glia.arousal_dn_indices.numel() > 0 and hasattr(glia, "_g_ls"):
                glia._dn_g_damp_max.copy_(glia._g_ls.index_select(0, glia.arousal_dn_indices) * float(gp["arousal_damp_g_rel"]))

    # 6. Synchronize SubMsHHEphapticSolver fascicle dendritic leak & SIZ conductance buffers
    hh = hh_solver if hh_solver is not None else getattr(engine, "_hh_solver", None)
    if hh is not None:
        if hasattr(hh, "_eph_g_ld") and hasattr(hh, "_eph_neuron_idx") and hh._eph_neuron_idx.numel() > 0:
            hh._eph_g_ld.copy_(engine.g_ld.squeeze(1).index_select(0, hh._eph_neuron_idx))
        if hasattr(hh, "_c_siz_eff") and hasattr(hh, "c_s") and hasattr(engine, "_g_c_base"):
            hh._c_siz_eff.copy_(torch.maximum(hh.c_s, 0.85 * engine._g_c_base))
            sp_mask_f = engine.is_spiking_bool.to(dtype=torch.float32)
            is_gf_fast = (engine.para_isoform_id == 0) & engine.is_spiking_bool
            gf_na_mult = torch.where(is_gf_fast, torch.full_like(hh._c_siz_eff, 1.35), torch.ones_like(hh._c_siz_eff))
            gf_kv_mult = torch.where(is_gf_fast, torch.full_like(hh._c_siz_eff, 1.55), torch.ones_like(hh._c_siz_eff))
            if hasattr(hh, "_gbar_na_base") and hasattr(hh, "params"):
                hh._gbar_na_base.copy_(sp_mask_f * (float(hh.params["rho_na_ns_per_pf"]) * hh._c_siz_eff) * gf_na_mult)
            if hasattr(hh, "gbar_kv") and hasattr(hh, "params"):
                hh.gbar_kv.copy_(sp_mask_f * (float(hh.params["rho_kv_ns_per_pf"]) * hh._c_siz_eff) * gf_kv_mult)
            if hasattr(hh, "c_d") and hasattr(engine, "c_d"):
                hh.c_d.copy_(engine.c_d)
                if hasattr(hh, "inv_cd_sub"):
                    hh.inv_cd_sub.copy_(float(hh.dt_sub_ms) / hh.c_d.clamp_min(0.25))
                if hasattr(hh, "inv_cd_trunk_sub"):
                    hh.inv_cd_trunk_sub.copy_(float(hh.dt_sub_ms) / (engine._tree_trunk_frac * hh.c_d).clamp_min(0.15))
            if hasattr(hh, "_refresh_para_isoform_vectors"):
                hh._refresh_para_isoform_vectors(engine)
        if hasattr(hh, "_cg_graph"):
            hh._cg_graph = None
            hh._cg_key = None

    # 7. Synchronize SpatialNeuromodulatorGrid unipolar arbor release CSRs & invalidate CUDA Graph
    if spatial_neuromod is not None and hasattr(spatial_neuromod, "rebuild_from_engine"):
        spatial_neuromod.rebuild_from_engine(engine)
    if hasattr(engine, "_cg_map"):
        engine._cg_map.clear()


def apply_developmental_variability(
    target: Any,
    individual_seed: int | None,
    config: IndividualityConfig | Mapping[str, Any] | None = None,
    *,
    baseline_tables: Mapping[str, Any] | None = None,
) -> IndividualityReport:
    """High-level helper applying developmental variability to a ``MaleCNSEngine`` or ``FlyNet``.

    Args:
        target: A ``MaleCNSEngine`` instance or a ``FlyNet`` instance exposing ``.engine``.
        individual_seed: Integer individual seed, or ``None`` to restore/keep baseline.
        config: Optional ``IndividualityConfig`` or mapping of overrides.
        baseline_tables: Optional clean baseline tables dictionary; defaults to
            ``engine.tables_np`` when omitted.

    Returns:
        ``IndividualityReport`` describing the applied developmental transform.
    """
    is_flynet = hasattr(target, "engine") and hasattr(target.engine, "tables_np")
    engine = target.engine if is_flynet else target
    base = baseline_tables if baseline_tables is not None else engine.tables_np
    cfg = IndividualityConfig.from_mapping(config) if individual_seed is not None else None
    tables_out, report = apply_developmental_variability_tables(
        base, individual_seed=individual_seed, config=cfg
    )
    if individual_seed is not None or baseline_tables is not None:
        sync_tables_to_engine(
            engine,
            tables_out,
            dendrites=getattr(target, "dendrites", None) if is_flynet else getattr(engine, "_dendrite_tree", None),
            pan_plasticity=getattr(target, "pan_plasticity", None) if is_flynet else None,
            glia=getattr(target, "glia", None) if is_flynet else None,
            hh_solver=getattr(target, "hh_solver", None) if is_flynet else getattr(engine, "_hh_solver", None),
            spatial_neuromod=getattr(target, "spatial_neuromod", None) if is_flynet else None,
        )
        engine.individual_seed = int(individual_seed) if individual_seed is not None else None
        engine.individuality_config = cfg if individual_seed is not None else None
        engine.individuality_report = report
        if is_flynet:
            if hasattr(target, "config"):
                target.config.individual_seed = engine.individual_seed
                target.config.individuality_config = engine.individuality_config
            refresh_fn = getattr(target, "_refresh_individualized_derived_caches", None)
            if callable(refresh_fn):
                refresh_fn()
    return report


__all__ = [
    "IndividualityConfig",
    "IndividualityReport",
    "apply_developmental_variability_tables",
    "apply_developmental_variability",
    "sync_tables_to_engine",
    "individuality_state_dict_numpy",
    "parse_individuality_state_dict_numpy",
]
