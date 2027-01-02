"""Virtual wet-lab biophysical optogenetics, patch-clamp current injection, and electrophysiology rig.

Implements `VirtualOptogeneticsRig` (aliased as `OptogeneticsPort`, accessible via `fly.opto`):
  - Exact 3-state Markov opsin photocycle (`Closed -> Open -> Desensitized -> Closed`) with
    closed-form 2x2 Sylvester matrix-exponential integration at `dt = 1.0 ms`, literature-verified
    kinetics (`Q10 = 1.9`), peak-to-steady-state desensitization, and slow dark recovery.
  - Skewed rhodopsin action spectra `S(lambda)` with beta-band cross-talk, Beer-Lambert intact
    dorsal cuticle + neuropil attenuation calibrated to Inagaki et al. (Nat. Methods 2014), and
    optical head-capsule heating `optical_heating_delta_c` (`tau_heat = 800 ms`).
  - Direct ohmic conductance staging via `engine.add_external_ohmic_conductance(...)` (with live
    Nernst `E_Cl` binding and Cl- load tracking for `GtACR1`/`GtACR2`, falling back cleanly to
    `engine.add_external_conductance(...)` for legacy mock engines).
  - Pickle-free `.npz` serialization via `state_dict_numpy()` / `load_state_dict_numpy()`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch

TargetSpec = str | int | Sequence[int] | np.ndarray


@dataclass(frozen=True)
class OpsinKinetics:
    """Biophysical activation, deactivation, spectral, and photocycle parameters of an optogenetic tool."""

    name: str
    mode: Literal["exc", "inh", "kir", "syn_block"]
    tau_on_ms: float
    tau_off_ms: float
    g_max_ns: float
    ec50_mw_mm2: float
    hill_n: float = 1.2
    hyperpol_current_pA: float = 0.0  # Additional K+/pump hyperpolarizing current (Kir2.1 / NpHR)
    lambda_peak_nm: float | None = None
    sigma_blue_nm: float = 45.0
    sigma_red_nm: float = 35.0
    beta_blue: float = 0.0
    e_rev_mv: float = 0.0
    use_dynamic_e_cl: bool = False
    tau_des_ms: float | None = None
    tau_rec_dark_ms: float | None = None
    ss_to_peak_ratio: float = 1.0
    q10_kin: float = 1.9
    is_photogated: bool = True


OPSIN_LIBRARY: dict[str, OpsinKinetics] = {
    # Excitatory channelrhodopsins & thermogenetic activators
    "CsChrimson": OpsinKinetics(
        name="CsChrimson",
        mode="exc",
        tau_on_ms=2.0,
        tau_off_ms=21.4,
        g_max_ns=18.0,
        ec50_mw_mm2=0.08,
        hill_n=1.2,
        hyperpol_current_pA=0.0,
        lambda_peak_nm=590.0,
        sigma_blue_nm=58.0,
        sigma_red_nm=38.0,
        beta_blue=0.16,
        e_rev_mv=0.0,
        use_dynamic_e_cl=False,
        tau_des_ms=45.0,
        tau_rec_dark_ms=1500.0,
        ss_to_peak_ratio=0.55,
        q10_kin=1.9,
        is_photogated=True,
    ),
    "ChrimsonR": OpsinKinetics(
        name="ChrimsonR",
        mode="exc",
        tau_on_ms=1.8,
        tau_off_ms=15.8,
        g_max_ns=16.0,
        ec50_mw_mm2=0.12,
        hill_n=1.2,
        hyperpol_current_pA=0.0,
        lambda_peak_nm=590.0,
        sigma_blue_nm=58.0,
        sigma_red_nm=38.0,
        beta_blue=0.16,
        e_rev_mv=0.0,
        use_dynamic_e_cl=False,
        tau_des_ms=40.0,
        tau_rec_dark_ms=1200.0,
        ss_to_peak_ratio=0.58,
        q10_kin=1.9,
        is_photogated=True,
    ),
    "ChR2": OpsinKinetics(
        name="ChR2",
        mode="exc",
        tau_on_ms=1.5,
        tau_off_ms=10.5,
        g_max_ns=14.0,
        ec50_mw_mm2=0.35,
        hill_n=1.2,
        hyperpol_current_pA=0.0,
        lambda_peak_nm=470.0,
        sigma_blue_nm=38.0,
        sigma_red_nm=32.0,
        beta_blue=0.00,
        e_rev_mv=0.0,
        use_dynamic_e_cl=False,
        tau_des_ms=30.0,
        tau_rec_dark_ms=2500.0,
        ss_to_peak_ratio=0.35,
        q10_kin=1.9,
        is_photogated=True,
    ),
    "ReaChR": OpsinKinetics(
        name="ReaChR",
        mode="exc",
        tau_on_ms=2.5,
        tau_off_ms=137.0,
        g_max_ns=15.0,
        ec50_mw_mm2=0.15,
        hill_n=1.1,
        hyperpol_current_pA=0.0,
        lambda_peak_nm=595.0,
        sigma_blue_nm=62.0,
        sigma_red_nm=44.0,
        beta_blue=0.14,
        e_rev_mv=0.0,
        use_dynamic_e_cl=False,
        tau_des_ms=65.0,
        tau_rec_dark_ms=3000.0,
        ss_to_peak_ratio=0.50,
        q10_kin=1.9,
        is_photogated=True,
    ),
    "TrpA1": OpsinKinetics(
        name="TrpA1",
        mode="exc",
        tau_on_ms=12.0,
        tau_off_ms=40.0,
        g_max_ns=16.0,
        ec50_mw_mm2=0.50,
        hill_n=1.5,
        hyperpol_current_pA=0.0,
        lambda_peak_nm=None,
        sigma_blue_nm=45.0,
        sigma_red_nm=35.0,
        beta_blue=0.0,
        e_rev_mv=0.0,
        use_dynamic_e_cl=False,
        tau_des_ms=None,
        tau_rec_dark_ms=None,
        ss_to_peak_ratio=1.0,
        q10_kin=1.9,
        is_photogated=False,
    ),
    # Inhibitory light-gated anion channels, pumps & constitutive clamps
    "GtACR1": OpsinKinetics(
        name="GtACR1",
        mode="inh",
        tau_on_ms=1.5,
        tau_off_ms=55.0,
        g_max_ns=35.0,
        ec50_mw_mm2=0.05,
        hill_n=1.2,
        hyperpol_current_pA=0.0,
        lambda_peak_nm=515.0,
        sigma_blue_nm=44.0,
        sigma_red_nm=36.0,
        beta_blue=0.10,
        e_rev_mv=-68.0,
        use_dynamic_e_cl=True,
        tau_des_ms=80.0,
        tau_rec_dark_ms=4000.0,
        ss_to_peak_ratio=0.48,
        q10_kin=1.9,
        is_photogated=True,
    ),
    "GtACR2": OpsinKinetics(
        name="GtACR2",
        mode="inh",
        tau_on_ms=1.0,
        tau_off_ms=25.0,
        g_max_ns=28.0,
        ec50_mw_mm2=0.10,
        hill_n=1.2,
        hyperpol_current_pA=0.0,
        lambda_peak_nm=470.0,
        sigma_blue_nm=36.0,
        sigma_red_nm=30.0,
        beta_blue=0.00,
        e_rev_mv=-68.0,
        use_dynamic_e_cl=True,
        tau_des_ms=50.0,
        tau_rec_dark_ms=2500.0,
        ss_to_peak_ratio=0.42,
        q10_kin=1.9,
        is_photogated=True,
    ),
    "NpHR": OpsinKinetics(
        name="NpHR",
        mode="inh",
        tau_on_ms=2.0,
        tau_off_ms=8.0,
        g_max_ns=14.0,
        ec50_mw_mm2=0.60,
        hill_n=1.0,
        hyperpol_current_pA=-65.0,
        lambda_peak_nm=590.0,
        sigma_blue_nm=48.0,
        sigma_red_nm=38.0,
        beta_blue=0.08,
        e_rev_mv=-90.0,
        use_dynamic_e_cl=False,
        tau_des_ms=120.0,
        tau_rec_dark_ms=1000.0,
        ss_to_peak_ratio=0.80,
        q10_kin=1.9,
        is_photogated=True,
    ),
    "Kir2.1": OpsinKinetics(
        name="Kir2.1",
        mode="kir",
        tau_on_ms=1.0,
        tau_off_ms=2.0,
        g_max_ns=42.0,
        ec50_mw_mm2=0.20,
        hill_n=1.0,
        hyperpol_current_pA=-110.0,
        lambda_peak_nm=None,
        sigma_blue_nm=45.0,
        sigma_red_nm=35.0,
        beta_blue=0.0,
        e_rev_mv=-80.0,
        use_dynamic_e_cl=False,
        tau_des_ms=None,
        tau_rec_dark_ms=None,
        ss_to_peak_ratio=1.0,
        q10_kin=1.9,
        is_photogated=False,
    ),
    "Shibire": OpsinKinetics(
        name="Shibire",
        mode="syn_block",
        tau_on_ms=3.0,
        tau_off_ms=15.0,
        g_max_ns=0.0,
        ec50_mw_mm2=0.20,
        hill_n=1.0,
        hyperpol_current_pA=0.0,
        lambda_peak_nm=None,
        sigma_blue_nm=45.0,
        sigma_red_nm=35.0,
        beta_blue=0.0,
        e_rev_mv=-70.0,
        use_dynamic_e_cl=False,
        tau_des_ms=None,
        tau_rec_dark_ms=None,
        ss_to_peak_ratio=1.0,
        q10_kin=1.9,
        is_photogated=False,
    ),
}
_OPSIN_LOWER: dict[str, OpsinKinetics] = {k.lower(): v for k, v in OPSIN_LIBRARY.items()}

# Piecewise log-linear Beer-Lambert calibration knots (Inagaki et al., Nat. Methods 2014):
# Exact transmission at z = 100 um: 470 nm = 1.10%, 530 nm = 4.80%, 617 nm = 7.80%, 627 nm = 8.58%.
_CUTICLE_LAMBDA_NM: tuple[float, ...] = (400.0, 470.0, 530.0, 617.0, 627.0, 700.0)
_CUTICLE_MU_EFF_MM: tuple[float, ...] = (13.5, 8.5, 5.2, 2.8, 2.6, 2.0)
_CUTICLE_LOG_T_ENTRY: tuple[float, ...] = (
    math.log(0.0080),
    math.log(0.0110) + 0.85,
    math.log(0.0480) + 0.52,
    math.log(0.0780) + 0.28,
    math.log(0.0858) + 0.26,
    math.log(0.1450),
)

_HEAT_LAMBDA_NM: tuple[float, ...] = (400.0, 470.0, 530.0, 617.0, 700.0)
_HEAT_KAPPA_CUTICLE: tuple[float, ...] = (0.25, 0.22, 0.19, 0.18, 0.17)
_HEAT_KAPPA_OPEN: tuple[float, ...] = (0.060, 0.050, 0.035, 0.025, 0.020)

_KIND_TO_CODE: dict[str, int] = {"stimulate": 0, "silence": 1, "current": 2}
_CODE_TO_KIND: tuple[Literal["stimulate", "silence", "current"], ...] = ("stimulate", "silence", "current")


def _lookup_opsin(name: str) -> OpsinKinetics:
    spec = OPSIN_LIBRARY.get(name) or _OPSIN_LOWER.get(name.strip().lower())
    if spec is None:
        supported = ", ".join(OPSIN_LIBRARY.keys())
        raise ValueError(f"Unknown opsin '{name}'. Supported opsins: {supported}")
    return spec


def _piecewise_linear(x: float, xs: tuple[float, ...], ys: tuple[float, ...]) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        if x <= x1:
            t = (x - x0) / (x1 - x0)
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def opsin_spectral_weight(spec: OpsinKinetics | str, wavelength_nm: float | None) -> float:
    """Skewed rhodopsin spectral sensitivity template `S(lambda) in [0, 1]` with blue beta-band."""
    if isinstance(spec, str):
        spec = _lookup_opsin(spec)
    if wavelength_nm is None or spec.lambda_peak_nm is None or not spec.is_photogated:
        return 1.0
    lam = float(wavelength_nm)
    lam_pk = float(spec.lambda_peak_nm)
    sigma = float(spec.sigma_blue_nm) if lam <= lam_pk else float(spec.sigma_red_nm)
    sigma = max(sigma, 1e-6)
    main = math.exp(-0.5 * ((lam - lam_pk) / sigma) ** 2)
    beta = 0.0
    if spec.beta_blue > 0.0:
        beta = float(spec.beta_blue) * math.exp(-0.5 * ((lam - (lam_pk - 125.0)) / 45.0) ** 2)
    return float(min(1.0, max(0.0, main + beta)))


def drosophila_cuticle_transmission(wavelength_nm: float, depth_um: float = 100.0) -> float:
    """Beer-Lambert intact dorsal head cuticle + central-brain transmission fraction in `[0, 1]`.

    Calibrated to Inagaki et al. (Nat. Methods 2014) at `depth_um = 100.0`:
      - `470 nm` (blue): `1.10%` (`0.0110`)
      - `530 nm` (green): `4.80%` (`0.0480`)
      - `617 nm` (red-orange): `7.80%` (`0.0780`)
      - `627 nm` (deep red): `8.58%` (`0.0858`)
    """
    lam = float(wavelength_nm)
    depth_mm = max(0.0, float(depth_um)) * 1e-3
    log_t_entry = _piecewise_linear(lam, _CUTICLE_LAMBDA_NM, _CUTICLE_LOG_T_ENTRY)
    mu_eff = _piecewise_linear(lam, _CUTICLE_LAMBDA_NM, _CUTICLE_MU_EFF_MM)
    trans = math.exp(log_t_entry - mu_eff * depth_mm)
    return float(min(1.0, max(0.0, trans)))


def optical_heating_coeff_c_per_mw_mm2(wavelength_nm: float, through_cuticle: bool) -> float:
    """Steady-state adult head optical heating coefficient `kappa_heat` (`C` per `mW/mm^2`)."""
    lam = float(wavelength_nm)
    table = _HEAT_KAPPA_CUTICLE if through_cuticle else _HEAT_KAPPA_OPEN
    return float(_piecewise_linear(lam, _HEAT_LAMBDA_NM, table))


def _normalize_cod(c: float, o: float, d: float) -> tuple[float, float, float]:
    c_cl = max(0.0, float(c))
    o_cl = max(0.0, float(o))
    d_cl = max(0.0, float(d))
    total = c_cl + o_cl + d_cl
    if total <= 0.0:
        return (1.0, 0.0, 0.0)
    inv = 1.0 / total
    o_n = o_cl * inv
    d_n = d_cl * inv
    c_n = max(0.0, 1.0 - o_n - d_n)
    return (c_n, o_n, d_n)


def _step_3state_opsin_exact(
    c: float,
    o: float,
    d: float,
    k_on: float,
    k_off: float,
    k_des: float,
    k_rec: float,
    dt_ms: float = 1.0,
) -> tuple[float, float, float]:
    """Exact closed-form 2x2 Sylvester matrix-exponential integrator for 3-state `C -> O -> D -> C`.

    Eliminates `C = 1 - O - D` to integrate `dy/dt = A y + b` with `y = [O, D]^T` exactly across
    distinct real, repeated real, and complex conjugate eigenvalues, preserving exact positivity
    and probability conservation `C + O + D == 1.0`.
    """
    c0, o0, d0 = _normalize_cod(c, o, d)
    dt = float(dt_ms)
    if dt <= 0.0:
        return (c0, o0, d0)

    kon = max(0.0, float(k_on))
    koff = max(0.0, float(k_off))
    kdes = max(0.0, float(k_des))
    krec = max(0.0, float(k_rec))

    # Degenerate / reduced-rank Markov subcases where det(A) == 0
    if kdes == 0.0 and krec == 0.0:
        rtot = kon + koff
        if rtot <= 0.0:
            return (c0, o0, d0)
        o_inf = (kon / rtot) * (1.0 - d0)
        o_new = o_inf + (o0 - o_inf) * math.exp(-rtot * dt)
        return _normalize_cod(1.0 - o_new - d0, o_new, d0)

    if krec == 0.0 and kon == 0.0:
        rtot = koff + kdes
        if rtot <= 0.0:
            return (c0, o0, d0)
        e = math.exp(-rtot * dt)
        o_new = o0 * e
        d_new = d0 + o0 * (kdes / rtot) * (-math.expm1(-rtot * dt))
        return _normalize_cod(1.0 - o_new - d_new, o_new, d_new)

    det_a = kon * (krec + kdes) + (koff + kdes) * krec
    if det_a <= 1e-30:
        return (c0, o0, d0)

    a11 = -(kon + koff + kdes)
    a12 = -kon
    a21 = kdes
    a22 = -krec

    inv_det = 1.0 / det_a
    o_inf = (kon * krec) * inv_det
    d_inf = (kon * kdes) * inv_det

    mu = 0.5 * (a11 + a22)
    b11 = 0.5 * (a11 - a22)
    # Half-discriminant delta = ((a11 - a22)/2)^2 + a12 * a21
    delta = b11 * b11 + a12 * a21

    if delta > 1e-24:
        omega = math.sqrt(delta)
        e1 = math.exp((mu + omega) * dt)
        e2 = math.exp((mu - omega) * dt)
        c_ident = 0.5 * (e1 + e2)
        c_b = e1 * (-math.expm1(-2.0 * omega * dt)) / (2.0 * omega)
    elif delta < -1e-24:
        omega = math.sqrt(-delta)
        e_mu = math.exp(mu * dt)
        wdt = omega * dt
        c_ident = e_mu * math.cos(wdt)
        c_b = e_mu * (math.sin(wdt) / omega)
    else:
        e_mu = math.exp(mu * dt)
        c_ident = e_mu
        c_b = e_mu * dt

    m11 = c_ident + c_b * b11
    m12 = c_b * a12
    m21 = c_b * a21
    m22 = c_ident - c_b * b11

    do0 = o0 - o_inf
    dd0 = d0 - d_inf
    o_new = o_inf + m11 * do0 + m12 * dd0
    d_new = d_inf + m21 * do0 + m22 * dd0
    return _normalize_cod(1.0 - o_new - d_new, o_new, d_new)


@dataclass
class _OptoChannel:
    channel_id: str
    kind: Literal["stimulate", "silence", "current"]
    target: TargetSpec
    side: str | None
    intensity_mw_mm2: float = 1.0
    opsin: OpsinKinetics | None = None
    current_pA: float = 0.0
    remaining_ms: float | None = None  # None = indefinite until clear()
    closed_state: float = 1.0          # Opsin dark-adapted closed fraction C in [0, 1]
    open_state: float = 0.0            # Opsin open-channel fraction O in [0, 1]
    desensitized_state: float = 0.0    # Opsin desensitized fraction D in [0, 1]
    light_on: bool = True
    wavelength_nm: float | None = None
    through_cuticle: bool = False
    tissue_depth_um: float = 100.0
    e_rev_mv: float | None = None
    enable_desensitization: bool = True
    enable_heating: bool = True
    cached_engine_id: int | None = None
    cached_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    cached_idx_tensor: torch.Tensor | None = None
    cached_idx_tensor: torch.Tensor | None = None


@dataclass
class _RecordingProbe:
    name: str
    target: TargetSpec
    side: str | None
    mode: Literal["voltage", "spikes", "both"] = "voltage"
    max_samples: int = 60000
    voltages: list[float] = field(default_factory=list)
    spikes: list[float] = field(default_factory=list)
    cached_engine_id: int | None = None
    cached_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    cached_idx_tensor: torch.Tensor | None = None


def _target_key(target: TargetSpec) -> tuple[str, Any]:
    if isinstance(target, str):
        return ("str", target)
    if isinstance(target, (int, np.integer)):
        return ("int", int(target))
    arr = np.asarray(target, dtype=np.int64).reshape(-1)
    return ("arr", arr.tobytes())


def _resolve_target_indices(engine: Any, target: TargetSpec, side: str | None) -> np.ndarray:
    """Resolve string query, integer index, or sequence of indices against `engine`."""
    if isinstance(target, (int, np.integer)):
        idx = int(target)
        if 0 <= idx < int(getattr(engine, "num_neurons", idx + 1)):
            return np.array([idx], dtype=np.int64)
        return np.zeros(0, dtype=np.int64)
    if isinstance(target, str):
        return np.asarray(engine.resolve_indices(target, side=side), dtype=np.int64)
    arr = np.asarray(target, dtype=np.int64).reshape(-1)
    n_max = int(getattr(engine, "num_neurons", int(arr.max()) + 1 if len(arr) else 0))
    return arr[(arr >= 0) & (arr < n_max)]


def _to_numpy_1d(val: Any) -> np.ndarray | None:
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().numpy().reshape(-1)
    return np.asarray(val).reshape(-1)


def _read_engine_attr_mean(engine: Any, idx_arr: np.ndarray, idx_tensor: torch.Tensor | None, attrs: tuple[str, ...]) -> tuple[float | None, torch.Tensor | None]:
    for attr in attrs:
        buf = getattr(engine, attr, None)
        if buf is None:
            continue
        if isinstance(buf, torch.Tensor):
            flat = buf.reshape(-1)
            if int(flat.numel()) <= int(idx_arr.max()):
                continue
            if buf.is_cuda:
                if idx_tensor is None or idx_tensor.device != buf.device:
                    idx_tensor = torch.as_tensor(idx_arr, dtype=torch.long, device=buf.device)
                return float(flat.index_select(0, idx_tensor).mean().item()), idx_tensor
            return float(flat[idx_arr].mean().item()), idx_tensor
        arr = np.asarray(buf).reshape(-1)
        if len(arr) > int(idx_arr.max()):
            return float(np.mean(arr[idx_arr])), idx_tensor
    return None, idx_tensor


def _read_engine_voltages(engine: Any, indices: np.ndarray, site: str = "soma") -> np.ndarray | None:
    if hasattr(engine, "get_voltages") and callable(engine.get_voltages):
        return _to_numpy_1d(engine.get_voltages(indices))
    site_map = {
        "soma": ("v_soma_mV", "v_dend_mV", "v_siz_mV", "v_mV", "v_mv", "v_mem", "v"),
        "dend": ("v_dend_mV", "v_soma_mV", "v_siz_mV", "v_mV", "v_mv", "v_mem", "v"),
        "siz": ("v_siz_mV", "v_dend_mV", "v_soma_mV", "v_mV", "v_mv", "v_mem", "v"),
    }
    for attr in site_map.get(site, site_map["soma"]):
        buf = getattr(engine, attr, None)
        if buf is not None:
            arr = _to_numpy_1d(buf)
            if arr is not None and len(arr) > int(indices.max()):
                return arr[indices].astype(np.float32)
    return None


def _read_engine_spikes(engine: Any, indices: np.ndarray) -> np.ndarray | None:
    if hasattr(engine, "get_spikes") and callable(engine.get_spikes):
        return _to_numpy_1d(engine.get_spikes(indices))
    for attr in ("last_spikes", "spikes", "s"):
        buf = getattr(engine, attr, None)
        if buf is not None:
            arr = _to_numpy_1d(buf)
            if arr is not None and len(arr) > int(indices.max()):
                return arr[indices].astype(np.float32)
    return None


class VirtualOptogeneticsRig:
    """Expressive virtual wet-lab optogenetics, current-clamp, and electrophysiology rig (`fly.opto`)."""

    def __init__(self) -> None:
        self._channels: list[_OptoChannel] = []
        self._probes: dict[str, _RecordingProbe] = {}
        self._next_id: int = 1
        self._default_through_cuticle: bool = False
        self._default_enable_heating: bool = True
        self._default_depth_um: float = 100.0
        self._optical_heating_delta_c: float = 0.0
        self._tau_heat_ms: float = 800.0

    @property
    def optical_heating_delta_c(self) -> float:
        """Current optically induced head-capsule temperature rise (`C`)."""
        return float(self._optical_heating_delta_c)

    @property
    def through_cuticle_default(self) -> bool:
        return bool(self._default_through_cuticle)

    @property
    def enable_heating_default(self) -> bool:
        return bool(self._default_enable_heating)

    @property
    def default_depth_um(self) -> float:
        return float(self._default_depth_um)

    def set_optics(
        self,
        through_cuticle: bool | None = None,
        enable_heating: bool | None = None,
        default_depth_um: float | None = None,
    ) -> None:
        """Configure default optical preparation mode (open-cuticle vs intact cuticle, heating, depth)."""
        if through_cuticle is not None:
            self._default_through_cuticle = bool(through_cuticle)
        if enable_heating is not None:
            self._default_enable_heating = bool(enable_heating)
        if default_depth_um is not None:
            self._default_depth_um = max(0.0, float(default_depth_um))

    def reset(self, *, clear_channels: bool = True, clear_recorders: bool = False) -> None:
        """Reset optical heating, trace buffers, and active channels (or dark-adapt channels)."""
        self._optical_heating_delta_c = 0.0
        self.clear_traces()
        if clear_channels:
            self._channels.clear()
        else:
            for ch in self._channels:
                ch.closed_state = 1.0
                ch.open_state = 0.0
                ch.desensitized_state = 0.0
        if clear_recorders:
            self._probes.clear()

    def _alloc_id(self, prefix: str) -> str:
        cid = f"{prefix}_{self._next_id}"
        self._next_id += 1
        return cid

    def _inherit_recovering_state(
        self,
        kind: Literal["stimulate", "silence"],
        target: TargetSpec,
        side: str | None,
        opsin_name: str,
    ) -> tuple[float, float, float]:
        """Inherit dark-recovering `(C, O, D)` state if the same target+opsin just finished a pulse."""
        t_key = _target_key(target)
        for i, existing in enumerate(self._channels):
            if (
                existing.kind == kind
                and existing.opsin is not None
                and existing.opsin.name == opsin_name
                and existing.side == side
                and _target_key(existing.target) == t_key
                and (
                    not existing.light_on
                    or (existing.remaining_ms is not None and existing.remaining_ms <= 0.0)
                )
            ):
                cod = (existing.closed_state, existing.open_state, existing.desensitized_state)
                del self._channels[i]
                return cod
        return (1.0, 0.0, 0.0)

    def stimulate(
        self,
        target: TargetSpec,
        intensity_mw_mm2: float = 1.0,
        opsin: str = "CsChrimson",
        duration_ms: float | None = None,
        side: str | None = None,
        *,
        wavelength_nm: float | None = None,
        through_cuticle: bool | None = None,
        tissue_depth_um: float | None = None,
        e_rev_mv: float | None = None,
        enable_desensitization: bool = True,
        enable_heating: bool | None = None,
    ) -> str:
        """Optogenetically excite `target` using an excitatory opsin (`CsChrimson`, `ChrimsonR`, `ChR2`, `ReaChR`, `TrpA1`)."""
        spec = _lookup_opsin(opsin)
        if spec.mode != "exc":
            raise ValueError(f"Opsin '{opsin}' is inhibitory; use silence() instead of stimulate().")
        raw_int = float(intensity_mw_mm2)
        intensity = max(0.0, raw_int) if math.isfinite(raw_int) else 0.0
        raw_dur = None if duration_ms is None else float(duration_ms)
        dur = None if raw_dur is None else (max(0.0, raw_dur) if math.isfinite(raw_dur) else 0.0)
        eff_cuticle = self._default_through_cuticle if through_cuticle is None else bool(through_cuticle)
        eff_depth = self._default_depth_um if tissue_depth_um is None else max(0.0, float(tissue_depth_um))
        eff_heat = self._default_enable_heating if enable_heating is None else bool(enable_heating)
        eff_lam = spec.lambda_peak_nm if wavelength_nm is None else float(wavelength_nm)
        eff_erev = None if e_rev_mv is None else float(e_rev_mv)

        c0, o0, d0 = self._inherit_recovering_state("stimulate", target, side, spec.name)
        cid = self._alloc_id("stim")
        self._channels.append(_OptoChannel(
            channel_id=cid,
            kind="stimulate",
            target=target,
            side=side,
            intensity_mw_mm2=intensity,
            opsin=spec,
            remaining_ms=dur,
            closed_state=c0,
            open_state=o0,
            desensitized_state=d0,
            light_on=(dur is None or dur > 0.0) and intensity > 0.0,
            wavelength_nm=eff_lam,
            through_cuticle=eff_cuticle,
            tissue_depth_um=eff_depth,
            e_rev_mv=eff_erev,
            enable_desensitization=bool(enable_desensitization),
            enable_heating=eff_heat,
        ))
        return cid

    def silence(
        self,
        target: TargetSpec,
        intensity_mw_mm2: float = 1.0,
        opsin: str = "GtACR1",
        duration_ms: float | None = None,
        side: str | None = None,
        *,
        wavelength_nm: float | None = None,
        through_cuticle: bool | None = None,
        tissue_depth_um: float | None = None,
        e_rev_mv: float | None = None,
        enable_desensitization: bool = True,
        enable_heating: bool | None = None,
    ) -> str:
        """Optogenetically or constitutively silence `target` (`GtACR1`, `GtACR2`, `NpHR`, `Kir2.1`, `Shibire`)."""
        spec = _lookup_opsin(opsin)
        if spec.mode == "exc":
            raise ValueError(f"Opsin '{opsin}' is excitatory; use stimulate() instead of silence().")
        raw_int = float(intensity_mw_mm2)
        intensity = max(0.0, raw_int) if math.isfinite(raw_int) else 0.0
        raw_dur = None if duration_ms is None else float(duration_ms)
        dur = None if raw_dur is None else (max(0.0, raw_dur) if math.isfinite(raw_dur) else 0.0)
        eff_cuticle = self._default_through_cuticle if through_cuticle is None else bool(through_cuticle)
        eff_depth = self._default_depth_um if tissue_depth_um is None else max(0.0, float(tissue_depth_um))
        eff_heat = self._default_enable_heating if enable_heating is None else bool(enable_heating)
        eff_lam = spec.lambda_peak_nm if wavelength_nm is None else float(wavelength_nm)
        eff_erev = None if e_rev_mv is None else float(e_rev_mv)

        c0, o0, d0 = self._inherit_recovering_state("silence", target, side, spec.name)
        cid = self._alloc_id("sil")
        self._channels.append(_OptoChannel(
            channel_id=cid,
            kind="silence",
            target=target,
            side=side,
            intensity_mw_mm2=intensity,
            opsin=spec,
            remaining_ms=dur,
            closed_state=c0,
            open_state=o0,
            desensitized_state=d0,
            light_on=(dur is None or dur > 0.0) and (intensity > 0.0 or spec.mode == "syn_block"),
            wavelength_nm=eff_lam,
            through_cuticle=eff_cuticle,
            tissue_depth_um=eff_depth,
            e_rev_mv=eff_erev,
            enable_desensitization=bool(enable_desensitization),
            enable_heating=eff_heat,
        ))
        return cid

    def inject_current(
        self,
        target: TargetSpec,
        current_pA: float,
        duration_ms: float | None = None,
        side: str | None = None,
    ) -> str:
        """Inject direct somatic patch-clamp current (`pA`, positive or negative) into `target`."""
        raw_cur = float(current_pA)
        cur = raw_cur if math.isfinite(raw_cur) else 0.0
        raw_dur = None if duration_ms is None else float(duration_ms)
        dur = None if raw_dur is None else (max(0.0, raw_dur) if math.isfinite(raw_dur) else 0.0)
        cid = self._alloc_id("cur")
        self._channels.append(_OptoChannel(
            channel_id=cid,
            kind="current",
            target=target,
            side=side,
            current_pA=cur,
            remaining_ms=dur,
            light_on=(dur is None or dur > 0.0),
        ))
        return cid

    def set_intensity(self, channel_id: str, intensity_mw_mm2: float) -> None:
        """Update irradiance (`mW/mm^2`) of an existing channel without resetting its `(C, O, D)` state."""
        raw_int = float(intensity_mw_mm2)
        intensity = max(0.0, raw_int) if math.isfinite(raw_int) else 0.0
        for ch in self._channels:
            if ch.channel_id == channel_id:
                ch.intensity_mw_mm2 = intensity
                is_syn_blk = ch.opsin is not None and ch.opsin.mode == "syn_block"
                ch.light_on = (ch.remaining_ms is None or ch.remaining_ms > 0.0) and (intensity > 0.0 or is_syn_blk)
                return
        raise KeyError(f"Unknown optogenetics channel_id '{channel_id}'")

    def set_light(self, channel_id: str, on: bool, *, duration_ms: float | None = None) -> None:
        """Toggle light state of an existing channel while preserving `(C, O, D)` photocycle state."""
        for ch in self._channels:
            if ch.channel_id == channel_id:
                if duration_ms is not None:
                    raw_dur = float(duration_ms)
                    ch.remaining_ms = max(0.0, raw_dur) if math.isfinite(raw_dur) else 0.0
                if on:
                    is_syn_blk = ch.opsin is not None and ch.opsin.mode == "syn_block"
                    ch.light_on = (ch.remaining_ms is None or ch.remaining_ms > 0.0) and (
                        ch.kind == "current" or ch.intensity_mw_mm2 > 0.0 or is_syn_blk
                    )
                else:
                    ch.light_on = False
                return
        raise KeyError(f"Unknown optogenetics channel_id '{channel_id}'")

    def get_channel_state(self, channel_id: str) -> dict[str, Any]:
        """Inspect live `(C, O, D)` photocycle and optical state of a channel."""
        for ch in self._channels:
            if ch.channel_id == channel_id:
                return {
                    "channel_id": ch.channel_id,
                    "kind": ch.kind,
                    "opsin": ch.opsin.name if ch.opsin is not None else None,
                    "closed_state": float(ch.closed_state),
                    "open_state": float(ch.open_state),
                    "desensitized_state": float(ch.desensitized_state),
                    "light_on": bool(ch.light_on),
                    "intensity_mw_mm2": float(ch.intensity_mw_mm2),
                    "wavelength_nm": ch.wavelength_nm,
                    "through_cuticle": bool(ch.through_cuticle),
                    "tissue_depth_um": float(ch.tissue_depth_um),
                    "remaining_ms": ch.remaining_ms,
                }
        raise KeyError(f"Unknown optogenetics channel_id '{channel_id}'")

    def record(
        self,
        name: str,
        target: TargetSpec,
        side: str | None = None,
        *,
        mode: Literal["voltage", "spikes", "both"] = "voltage",
        max_samples: int = 60000,
    ) -> None:
        """Register a 1 ms virtual electrophysiology recording probe retrievable in `recorded_traces`."""
        self._probes[str(name)] = _RecordingProbe(
            name=str(name),
            target=target,
            side=side,
            mode=mode,
            max_samples=max(1, int(max_samples)),
        )

    def clear(
        self,
        target: TargetSpec | None = None,
        *,
        clear_recorders: bool = False,
    ) -> None:
        """Clear active optogenetic/current protocols (all if `target is None`, else matching `target`)."""
        if target is None:
            self._channels.clear()
            if clear_recorders:
                self._probes.clear()
            return

        t_str = str(target) if isinstance(target, str) else None
        t_key = _target_key(target)
        kept: list[_OptoChannel] = []
        for ch in self._channels:
            match = (t_str is not None and ch.channel_id == t_str) or (_target_key(ch.target) == t_key)
            if not match:
                kept.append(ch)
        self._channels = kept

        if clear_recorders and t_str is not None:
            self._probes.pop(t_str, None)

    def clear_traces(self) -> None:
        """Clear accumulated trace samples while keeping registered recording probes active."""
        for p in self._probes.values():
            p.voltages.clear()
            p.spikes.clear()

    def get_recorded_traces(self, *, clear_buffer: bool = False) -> dict[str, np.ndarray]:
        """Return `dict[name, np.ndarray]` of logged 1 ms traces for `NeuralTelemetry.recorded_traces`."""
        out: dict[str, np.ndarray] = {}
        for name, probe in self._probes.items():
            if probe.mode == "spikes":
                arr = np.asarray(probe.spikes, dtype=np.float32)
            elif probe.mode == "both":
                v = np.asarray(probe.voltages, dtype=np.float32)
                s = np.asarray(probe.spikes, dtype=np.float32)
                arr = np.stack([v, s], axis=-1) if len(v) == len(s) and len(v) > 0 else np.zeros((0, 2), dtype=np.float32)
            else:
                if len(probe.voltages) > 0:
                    arr = np.asarray(probe.voltages, dtype=np.float32)
                else:
                    arr = np.asarray(probe.spikes, dtype=np.float32)
            out[name] = arr
            if clear_buffer:
                probe.voltages.clear()
                probe.spikes.clear()
        return out

    def get_probe_data(self, name: str) -> dict[str, Any]:
        """Return detailed voltage (mV) and spike-fraction/count arrays for a named probe."""
        probe = self._probes[name]
        return {
            "name": probe.name,
            "voltage_mV": np.asarray(probe.voltages, dtype=np.float32),
            "spikes": np.asarray(probe.spikes, dtype=np.float32),
            "n_targets": int(len(probe.cached_indices)),
        }

    @property
    def recorded_traces(self) -> dict[str, np.ndarray]:
        """Snapshot of all recorded 1 ms electrophysiology traces."""
        return self.get_recorded_traces(clear_buffer=False)

    def _resolve_channel_erev(self, engine: Any, ch: _OptoChannel, spec: OpsinKinetics, idx: np.ndarray) -> Any:
        if ch.e_rev_mv is not None:
            return float(ch.e_rev_mv)
        if spec.use_dynamic_e_cl:
            e_gaba = getattr(engine, "e_gaba_vec", None)
            if e_gaba is not None:
                if isinstance(e_gaba, torch.Tensor):
                    if ch.cached_idx_tensor is None or ch.cached_idx_tensor.device != e_gaba.device:
                        ch.cached_idx_tensor = torch.as_tensor(idx, dtype=torch.long, device=e_gaba.device)
                    return e_gaba.reshape(-1).index_select(0, ch.cached_idx_tensor)
                e_arr = np.asarray(e_gaba, dtype=np.float32).reshape(-1)
                return e_arr[idx]
        return float(spec.e_rev_mv)

    def sample_probes_1ms(self, engine: Any) -> None:
        """Sample all registered virtual electrophysiology recording probes from `engine`."""
        eid = id(engine)
        for probe in self._probes.values():
            if probe.cached_engine_id != eid:
                probe.cached_indices = _resolve_target_indices(engine, probe.target, probe.side)
                probe.cached_engine_id = eid
                probe.cached_idx_tensor = None
            idx = probe.cached_indices
            want_v = probe.mode in ("voltage", "both")
            want_s = probe.mode in ("spikes", "both")
            if len(idx) == 0:
                v_val = float("nan")
                s_val = 0.0
            else:
                v_val = float("nan")
                s_val = 0.0
                if want_v:
                    if hasattr(engine, "get_voltages") and callable(engine.get_voltages):
                        v_arr = _to_numpy_1d(engine.get_voltages(idx))
                        if v_arr is not None and len(v_arr) > 0:
                            v_val = float(np.mean(v_arr))
                    else:
                        v_m, probe.cached_idx_tensor = _read_engine_attr_mean(
                            engine, idx, probe.cached_idx_tensor, ("v_soma_mV", "v_dend_mV", "v_siz_mV", "v_mV", "v_mv", "v_mem", "v")
                        )
                        if v_m is not None:
                            v_val = v_m
                if want_s:
                    if hasattr(engine, "get_spikes") and callable(engine.get_spikes):
                        s_arr = _to_numpy_1d(engine.get_spikes(idx))
                        if s_arr is not None and len(s_arr) > 0:
                            s_val = float(np.mean(s_arr))
                    else:
                        s_m, probe.cached_idx_tensor = _read_engine_attr_mean(
                            engine, idx, probe.cached_idx_tensor, ("last_spikes", "spikes", "s")
                        )
                        if s_m is not None:
                            s_val = s_m

            if want_v and (not math.isnan(v_val)):
                probe.voltages.append(v_val)
                if len(probe.voltages) > probe.max_samples + 256:
                    del probe.voltages[: len(probe.voltages) - probe.max_samples]
            if want_s:
                probe.spikes.append(s_val)
                if len(probe.spikes) > probe.max_samples + 256:
                    del probe.spikes[: len(probe.spikes) - probe.max_samples]

    @torch.no_grad()
    def step_1ms(self, engine: Any, *, sample_probes: bool = True) -> dict[str, Any]:
        """Advance 3-state opsin photocycles, optical heating, apply conductances/currents, and optionally sample probes."""
        eid = id(engine)
        body_temp_c = float(getattr(engine, "body_temp_c", 23.0))
        has_ohmic = hasattr(engine, "add_external_ohmic_conductance") and callable(
            getattr(engine, "add_external_ohmic_conductance")
        )

        total_g_exc = 0.0
        total_g_inh = 0.0
        total_cur_pA = 0.0
        delta_t_ss = 0.0
        surviving: list[_OptoChannel] = []

        for ch in self._channels:
            if ch.cached_engine_id != eid:
                ch.cached_indices = _resolve_target_indices(engine, ch.target, ch.side)
                ch.cached_engine_id = eid
                ch.cached_idx_tensor = None
            idx = ch.cached_indices

            # Handle timer / light gate
            if ch.remaining_ms is not None:
                if ch.remaining_ms <= 0.0:
                    ch.light_on = False
                else:
                    ch.remaining_ms = max(0.0, ch.remaining_ms - 1.0)

            if ch.kind == "current":
                if ch.light_on and len(idx) > 0 and math.isfinite(ch.current_pA) and ch.current_pA != 0.0:
                    try:
                        engine.add_external_current_pA(idx, ch.current_pA, site="soma")
                    except TypeError:
                        engine.add_external_current_pA(idx, ch.current_pA)
                    total_cur_pA += ch.current_pA
                if ch.remaining_ms is None or ch.remaining_ms > 0.0:
                    surviving.append(ch)
                continue

            spec = ch.opsin
            assert spec is not None
            eff_temp_c = body_temp_c + self._optical_heating_delta_c
            q_t = float(spec.q10_kin) ** ((eff_temp_c - 23.0) / 10.0)

            if spec.is_photogated:
                lam = spec.lambda_peak_nm if ch.wavelength_nm is None else ch.wavelength_nm
                lam_eff = 590.0 if lam is None else float(lam)

                if ch.light_on and ch.intensity_mw_mm2 > 0.0:
                    if ch.enable_heating:
                        kappa = optical_heating_coeff_c_per_mw_mm2(lam_eff, ch.through_cuticle)
                        delta_t_ss += kappa * ch.intensity_mw_mm2
                    t_opt = (
                        drosophila_cuticle_transmission(lam_eff, depth_um=ch.tissue_depth_um)
                        if ch.through_cuticle
                        else 1.0
                    )
                    s_lam = opsin_spectral_weight(spec, lam_eff)
                    i_eff = ch.intensity_mw_mm2 * t_opt * s_lam
                else:
                    i_eff = 0.0

                k_off = q_t / max(spec.tau_off_ms, 0.1)
                k_on_max = q_t / max(spec.tau_on_ms, 0.1)
                r_ratio = max(1.05, k_on_max / max(k_off, 1e-9))
                ec50 = max(spec.ec50_mw_mm2, 1e-9)

                use_des = (
                    ch.enable_desensitization
                    and spec.tau_des_ms is not None
                    and spec.tau_rec_dark_ms is not None
                    and spec.ss_to_peak_ratio < 1.0
                )

                if i_eff > 0.0:
                    x_n = (i_eff / ec50) ** spec.hill_n
                    k_on = k_on_max * (x_n / ((r_ratio - 1.0) + x_n))
                    if use_des:
                        u_light = i_eff / (i_eff + ec50)
                        gamma = min(1.0, max(0.0, spec.ss_to_peak_ratio))
                        tau_des = max(float(spec.tau_des_ms), 0.1)
                        tau_rec = max(float(spec.tau_rec_dark_ms), 1.0)
                        k_des = q_t * ((1.0 - gamma) / tau_des) * u_light
                        k_rec = q_t * ((1.0 / tau_rec) + (gamma / tau_des) * u_light)
                    else:
                        k_des = 0.0
                        k_rec = (
                            q_t / max(float(spec.tau_rec_dark_ms), 1.0)
                            if spec.tau_rec_dark_ms is not None
                            else 0.0
                        )
                else:
                    k_on = 0.0
                    k_des = 0.0
                    k_rec = (
                        q_t / max(float(spec.tau_rec_dark_ms), 1.0)
                        if spec.tau_rec_dark_ms is not None
                        else 0.0
                    )

                ch.closed_state, ch.open_state, ch.desensitized_state = _step_3state_opsin_exact(
                    ch.closed_state,
                    ch.open_state,
                    ch.desensitized_state,
                    k_on,
                    k_off,
                    k_des,
                    k_rec,
                    dt_ms=1.0,
                )
            else:
                # Non-photogated tools: TrpA1, Kir2.1, Shibire (shi^ts1 dynamin presynaptic vesicle block)
                if spec.mode == "syn_block":
                    temp_gate = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (eff_temp_c - 29.0) / 0.8))))
                    int_gate = 0.0
                    if ch.light_on and ch.intensity_mw_mm2 > 0.0:
                        i_n = ch.intensity_mw_mm2 ** spec.hill_n
                        ec_n = spec.ec50_mw_mm2 ** spec.hill_n
                        int_gate = i_n / (i_n + ec_n)
                    s_inf = max(int_gate, temp_gate) if ch.light_on else 0.0
                    tau = max((spec.tau_on_ms if s_inf > ch.open_state else spec.tau_off_ms) / q_t, 0.2)
                elif ch.light_on and ch.intensity_mw_mm2 > 0.0:
                    if spec.mode == "kir":
                        s_inf = min(1.0, ch.intensity_mw_mm2 / max(spec.ec50_mw_mm2, 1e-6))
                    else:
                        i_n = ch.intensity_mw_mm2 ** spec.hill_n
                        ec_n = spec.ec50_mw_mm2 ** spec.hill_n
                        s_inf = i_n / (i_n + ec_n)
                    tau = max(spec.tau_on_ms / q_t, 0.2)
                else:
                    s_inf = 0.0
                    tau = max(spec.tau_off_ms / q_t, 0.2)

                ch.open_state += (-math.expm1(-1.0 / tau)) * (s_inf - ch.open_state)
                ch.open_state = max(0.0, min(1.0, ch.open_state))
                ch.desensitized_state = 0.0
                ch.closed_state = max(0.0, 1.0 - ch.open_state)

            if len(idx) > 0 and ch.open_state > 1e-5:
                if spec.mode == "syn_block":
                    # shi^ts1 blocks dynamin-dependent presynaptic vesicle release while sparing somatic/axonal APs
                    if hasattr(engine, "add_external_presyn_block") and callable(
                        getattr(engine, "add_external_presyn_block")
                    ):
                        engine.add_external_presyn_block(idx, ch.open_state)
                    else:
                        engine.add_external_conductance(idx, g_inh_nS=48.0 * ch.open_state)
                        total_g_inh += 48.0 * ch.open_state
                else:
                    g_val = spec.g_max_ns * ch.open_state
                    if has_ohmic:
                        e_rev_arg = self._resolve_channel_erev(engine, ch, spec, idx)
                        is_cl = bool(spec.use_dynamic_e_cl)
                        try:
                            engine.add_external_ohmic_conductance(idx, g_val, e_rev_arg, is_cl=is_cl)
                        except TypeError:
                            engine.add_external_ohmic_conductance(idx, g_val, e_rev_arg)
                        if spec.mode == "exc":
                            total_g_exc += g_val
                        else:
                            total_g_inh += g_val
                    else:
                        if spec.mode == "exc":
                            engine.add_external_conductance(idx, g_exc_nS=g_val)
                            total_g_exc += g_val
                        else:
                            engine.add_external_conductance(idx, g_inh_nS=g_val)
                            total_g_inh += g_val

                    if spec.hyperpol_current_pA != 0.0:
                        i_hyp = spec.hyperpol_current_pA * ch.open_state
                        engine.add_external_current_pA(idx, i_hyp)
                        total_cur_pA += i_hyp

            # Keep channel alive while indefinite, light scheduled, tail open, or dark-recovering
            if (
                ch.light_on
                or ch.remaining_ms is None
                or ch.remaining_ms > 0.0
                or ch.open_state > 1e-4
                or ch.desensitized_state > 1e-4
            ):
                surviving.append(ch)

        self._channels = surviving

        # Advance head-capsule optical heating ODE (tau_heat = 800 ms)
        if delta_t_ss != 0.0 or self._optical_heating_delta_c != 0.0:
            alpha_h = -math.expm1(-1.0 / self._tau_heat_ms)
            self._optical_heating_delta_c += alpha_h * (delta_t_ss - self._optical_heating_delta_c)
            if delta_t_ss == 0.0 and abs(self._optical_heating_delta_c) < 1e-15:
                self._optical_heating_delta_c = 0.0

        # Sample all registered virtual electrophysiology recording probes (unless caller invokes sample_probes_1ms post-step)
        if sample_probes:
            self.sample_probes_1ms(engine)

        return {
            "active_protocols": len(self._channels),
            "total_g_exc_nS": total_g_exc,
            "total_g_inh_nS": total_g_inh,
            "total_current_pA": total_cur_pA,
            "optical_heating_delta_c": self._optical_heating_delta_c,
            "recorded_names": list(self._probes.keys()),
        }

    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        """Serialize complete rig optics, heating, and active channels into pickle-free NumPy arrays."""
        k = len(self._channels)
        ch_id_list: list[str] = []
        ch_kind = np.zeros(k, dtype=np.int8)
        ch_opsin_list: list[str] = []
        ch_side_list: list[str] = []
        ch_target_kind = np.zeros(k, dtype=np.int8)
        ch_target_str_list: list[str] = []
        ch_target_int = np.full(k, -1, dtype=np.int64)
        ch_target_offsets = np.zeros(k + 1, dtype=np.int64)
        flat_chunks: list[np.ndarray] = []

        ch_intensity = np.zeros(k, dtype=np.float64)
        ch_current_pA = np.zeros(k, dtype=np.float64)
        ch_remaining_ms = np.full(k, -1.0, dtype=np.float64)
        ch_c = np.ones(k, dtype=np.float64)
        ch_o = np.zeros(k, dtype=np.float64)
        ch_d = np.zeros(k, dtype=np.float64)
        ch_light_on = np.zeros(k, dtype=np.int8)
        ch_wavelength_nm = np.full(k, np.nan, dtype=np.float64)
        ch_through_cuticle = np.zeros(k, dtype=np.int8)
        ch_tissue_depth_um = np.full(k, 100.0, dtype=np.float64)
        ch_e_rev_mv = np.full(k, np.nan, dtype=np.float64)
        ch_enable_desensitization = np.ones(k, dtype=np.int8)
        ch_enable_heating = np.ones(k, dtype=np.int8)

        cursor = 0
        for i, ch in enumerate(self._channels):
            ch_id_list.append(str(ch.channel_id))
            ch_kind[i] = _KIND_TO_CODE[ch.kind]
            ch_opsin_list.append(ch.opsin.name if ch.opsin is not None else "")
            ch_side_list.append("" if ch.side is None else str(ch.side))

            if isinstance(ch.target, str):
                ch_target_kind[i] = 0
                ch_target_str_list.append(ch.target)
            elif isinstance(ch.target, (int, np.integer)):
                ch_target_kind[i] = 1
                ch_target_str_list.append("")
                ch_target_int[i] = int(ch.target)
            else:
                ch_target_kind[i] = 2
                ch_target_str_list.append("")
                arr = np.asarray(ch.target, dtype=np.int64).reshape(-1)
                flat_chunks.append(arr)
                cursor += len(arr)
            ch_target_offsets[i + 1] = cursor

            ch_intensity[i] = float(ch.intensity_mw_mm2)
            ch_current_pA[i] = float(ch.current_pA)
            ch_remaining_ms[i] = -1.0 if ch.remaining_ms is None else float(ch.remaining_ms)
            ch_c[i] = float(ch.closed_state)
            ch_o[i] = float(ch.open_state)
            ch_d[i] = float(ch.desensitized_state)
            ch_light_on[i] = 1 if ch.light_on else 0
            ch_wavelength_nm[i] = np.nan if ch.wavelength_nm is None else float(ch.wavelength_nm)
            ch_through_cuticle[i] = 1 if ch.through_cuticle else 0
            ch_tissue_depth_um[i] = float(ch.tissue_depth_um)
            ch_e_rev_mv[i] = np.nan if ch.e_rev_mv is None else float(ch.e_rev_mv)
            ch_enable_desensitization[i] = 1 if ch.enable_desensitization else 0
            ch_enable_heating[i] = 1 if ch.enable_heating else 0

        flat_indices = (
            np.concatenate(flat_chunks).astype(np.int64, copy=False)
            if flat_chunks
            else np.zeros(0, dtype=np.int64)
        )

        return {
            "next_id": np.array([int(self._next_id)], dtype=np.int64),
            "optical_heating_delta_c": np.array([float(self._optical_heating_delta_c)], dtype=np.float64),
            "opto_flags": np.array(
                [1 if self._default_through_cuticle else 0, 1 if self._default_enable_heating else 0],
                dtype=np.int8,
            ),
            "default_depth_um": np.array([float(self._default_depth_um)], dtype=np.float64),
            "ch_id": np.array(ch_id_list, dtype=str) if k > 0 else np.zeros(0, dtype="<U1"),
            "ch_kind": ch_kind,
            "ch_opsin_name": np.array(ch_opsin_list, dtype=str) if k > 0 else np.zeros(0, dtype="<U1"),
            "ch_side": np.array(ch_side_list, dtype=str) if k > 0 else np.zeros(0, dtype="<U1"),
            "ch_target_kind": ch_target_kind,
            "ch_target_str": np.array(ch_target_str_list, dtype=str) if k > 0 else np.zeros(0, dtype="<U1"),
            "ch_target_int": ch_target_int,
            "ch_target_offsets": ch_target_offsets,
            "ch_target_indices_flat": flat_indices,
            "ch_intensity": ch_intensity,
            "ch_current_pA": ch_current_pA,
            "ch_remaining_ms": ch_remaining_ms,
            "ch_c": ch_c,
            "ch_o": ch_o,
            "ch_d": ch_d,
            "ch_light_on": ch_light_on,
            "ch_wavelength_nm": ch_wavelength_nm,
            "ch_through_cuticle": ch_through_cuticle,
            "ch_tissue_depth_um": ch_tissue_depth_um,
            "ch_e_rev_mv": ch_e_rev_mv,
            "ch_enable_desensitization": ch_enable_desensitization,
            "ch_enable_heating": ch_enable_heating,
        }

    def load_state_dict_numpy(self, d: Mapping[str, np.ndarray]) -> None:
        """Restore complete rig optics, heating, and active channels from pickle-free NumPy arrays."""
        self.clear_traces()
        if "next_id" in d:
            self._next_id = int(np.asarray(d["next_id"]).reshape(-1)[0])
        else:
            self._next_id = 1

        if "optical_heating_delta_c" in d:
            self._optical_heating_delta_c = float(np.asarray(d["optical_heating_delta_c"]).reshape(-1)[0])
        elif "opto_heating_delta_c" in d:
            self._optical_heating_delta_c = float(np.asarray(d["opto_heating_delta_c"]).reshape(-1)[0])
        else:
            self._optical_heating_delta_c = 0.0

        if "opto_flags" in d:
            flags = np.asarray(d["opto_flags"]).reshape(-1)
            if len(flags) >= 2:
                self._default_through_cuticle = bool(int(flags[0]) != 0)
                self._default_enable_heating = bool(int(flags[1]) != 0)
        else:
            self._default_through_cuticle = False
            self._default_enable_heating = True

        if "default_depth_um" in d:
            self._default_depth_um = max(0.0, float(np.asarray(d["default_depth_um"]).reshape(-1)[0]))
        else:
            self._default_depth_um = 100.0

        self._channels.clear()
        if "ch_kind" not in d:
            return

        ch_kind = np.asarray(d["ch_kind"], dtype=np.int8).reshape(-1)
        k = int(len(ch_kind))
        if k == 0:
            return

        ch_id = np.asarray(d["ch_id"]).reshape(-1)
        ch_opsin_name = np.asarray(d["ch_opsin_name"]).reshape(-1)
        ch_side = np.asarray(d["ch_side"]).reshape(-1)
        ch_target_kind = np.asarray(d["ch_target_kind"], dtype=np.int8).reshape(-1)
        ch_target_str = np.asarray(d["ch_target_str"]).reshape(-1)
        ch_target_int = np.asarray(d["ch_target_int"], dtype=np.int64).reshape(-1)
        ch_target_offsets = np.asarray(d["ch_target_offsets"], dtype=np.int64).reshape(-1)
        flat_indices = np.asarray(d["ch_target_indices_flat"], dtype=np.int64).reshape(-1)

        ch_intensity = np.asarray(d["ch_intensity"], dtype=np.float64).reshape(-1)
        ch_current_pA = np.asarray(d["ch_current_pA"], dtype=np.float64).reshape(-1)
        ch_remaining_ms = np.asarray(d["ch_remaining_ms"], dtype=np.float64).reshape(-1)
        ch_c = np.asarray(d["ch_c"], dtype=np.float64).reshape(-1)
        ch_o = np.asarray(d["ch_o"], dtype=np.float64).reshape(-1)
        ch_d = np.asarray(d["ch_d"], dtype=np.float64).reshape(-1)
        ch_light_on = np.asarray(d["ch_light_on"], dtype=np.int8).reshape(-1)
        ch_wavelength_nm = np.asarray(d["ch_wavelength_nm"], dtype=np.float64).reshape(-1)
        ch_through_cuticle = np.asarray(d["ch_through_cuticle"], dtype=np.int8).reshape(-1)
        ch_tissue_depth_um = np.asarray(d["ch_tissue_depth_um"], dtype=np.float64).reshape(-1)
        ch_e_rev_mv = np.asarray(d["ch_e_rev_mv"], dtype=np.float64).reshape(-1)
        ch_enable_des = np.asarray(d["ch_enable_desensitization"], dtype=np.int8).reshape(-1)
        ch_enable_heat = np.asarray(d["ch_enable_heating"], dtype=np.int8).reshape(-1)

        for i in range(k):
            kind = _CODE_TO_KIND[int(ch_kind[i])]
            op_name = str(ch_opsin_name[i])
            spec = _lookup_opsin(op_name) if op_name else None
            side_str = str(ch_side[i])
            side = None if side_str == "" else side_str

            tk = int(ch_target_kind[i])
            if tk == 0:
                target: TargetSpec = str(ch_target_str[i])
            elif tk == 1:
                target = int(ch_target_int[i])
            else:
                s0 = int(ch_target_offsets[i])
                s1 = int(ch_target_offsets[i + 1])
                target = flat_indices[s0:s1].copy()

            rem = float(ch_remaining_ms[i])
            remaining_ms = None if rem < 0.0 else rem
            lam = float(ch_wavelength_nm[i])
            wavelength_nm = None if math.isnan(lam) else lam
            erev = float(ch_e_rev_mv[i])
            e_rev_mv = None if math.isnan(erev) else erev

            self._channels.append(_OptoChannel(
                channel_id=str(ch_id[i]),
                kind=kind,
                target=target,
                side=side,
                intensity_mw_mm2=float(ch_intensity[i]),
                opsin=spec,
                current_pA=float(ch_current_pA[i]),
                remaining_ms=remaining_ms,
                closed_state=float(ch_c[i]),
                open_state=float(ch_o[i]),
                desensitized_state=float(ch_d[i]),
                light_on=bool(int(ch_light_on[i]) != 0),
                wavelength_nm=wavelength_nm,
                through_cuticle=bool(int(ch_through_cuticle[i]) != 0),
                tissue_depth_um=float(ch_tissue_depth_um[i]),
                e_rev_mv=e_rev_mv,
                enable_desensitization=bool(int(ch_enable_des[i]) != 0),
                enable_heating=bool(int(ch_enable_heat[i]) != 0),
            ))

    state_dict = state_dict_numpy
    load_state_dict = load_state_dict_numpy


OptogeneticsPort = VirtualOptogeneticsRig
