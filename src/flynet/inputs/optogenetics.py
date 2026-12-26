"""Virtual wet-lab optogenetics, patch-clamp current injection, and electrophysiology rig for FlyNet.

Implements `VirtualOptogeneticsRig` (accessible via `fly.opto`):
  - `stimulate(target, intensity_mw_mm2=1.0, opsin="CsChrimson", duration_ms=None, side=None)`
    Drives depolarizing cationic `g_exc_nS` with realistic opsin activation/deactivation kinetics
    (`CsChrimson`, `ChR2`, `ReaChR`, `TrpA1`).
  - `silence(target, intensity_mw_mm2=1.0, opsin="GtACR1", duration_ms=None, side=None)`
    Drives light-gated Cl- shunting `g_inh_nS` (`GtACR1`, `GtACR2`, `NpHR`) or hyperpolarizing
    K+ clamp (`Kir2.1`) / synaptic block (`Shibire`).
  - `inject_current(target, current_pA, duration_ms=None, side=None)`
    Direct patch-clamp somatic current injection via `engine.add_external_current_pA(...)`.
  - `record(name, target, side=None)`
    Logs 1 ms spike/voltage traces retrievable in `telemetry.recorded_traces` via
    `get_recorded_traces()` / `recorded_traces`.
  - `clear(target=None)` & `step_1ms(engine)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Sequence

import numpy as np
import torch

TargetSpec = str | int | Sequence[int] | np.ndarray


@dataclass(frozen=True)
class OpsinKinetics:
    """Biophysical activation, deactivation, and conductance parameters of an optogenetic tool."""

    name: str
    mode: Literal["exc", "inh", "kir"]
    tau_on_ms: float
    tau_off_ms: float
    g_max_ns: float
    ec50_mw_mm2: float
    hill_n: float = 1.2
    hyperpol_current_pA: float = 0.0  # Additional K+/pump hyperpolarizing current (Kir2.1 / NpHR)


OPSIN_LIBRARY: dict[str, OpsinKinetics] = {
    # Excitatory channelrhodopsins & thermogenetic activators
    "CsChrimson": OpsinKinetics(
        name="CsChrimson", mode="exc", tau_on_ms=2.0, tau_off_ms=15.0,
        g_max_ns=18.0, ec50_mw_mm2=0.45, hill_n=1.2,
    ),
    "ChR2": OpsinKinetics(
        name="ChR2", mode="exc", tau_on_ms=1.5, tau_off_ms=10.0,
        g_max_ns=14.0, ec50_mw_mm2=0.80, hill_n=1.2,
    ),
    "ReaChR": OpsinKinetics(
        name="ReaChR", mode="exc", tau_on_ms=2.5, tau_off_ms=22.0,
        g_max_ns=15.0, ec50_mw_mm2=0.50, hill_n=1.1,
    ),
    "TrpA1": OpsinKinetics(
        name="TrpA1", mode="exc", tau_on_ms=12.0, tau_off_ms=40.0,
        g_max_ns=16.0, ec50_mw_mm2=0.50, hill_n=1.5,
    ),
    # Inhibitory light-gated anion channels & constitutive clamps
    "GtACR1": OpsinKinetics(
        name="GtACR1", mode="inh", tau_on_ms=1.5, tau_off_ms=12.0,
        g_max_ns=35.0, ec50_mw_mm2=0.25, hill_n=1.2,
    ),
    "GtACR2": OpsinKinetics(
        name="GtACR2", mode="inh", tau_on_ms=1.0, tau_off_ms=6.0,
        g_max_ns=28.0, ec50_mw_mm2=0.35, hill_n=1.2,
    ),
    "NpHR": OpsinKinetics(
        name="NpHR", mode="inh", tau_on_ms=2.0, tau_off_ms=8.0,
        g_max_ns=14.0, ec50_mw_mm2=0.60, hill_n=1.0, hyperpol_current_pA=-65.0,
    ),
    "Kir2.1": OpsinKinetics(
        name="Kir2.1", mode="kir", tau_on_ms=1.0, tau_off_ms=2.0,
        g_max_ns=42.0, ec50_mw_mm2=0.20, hill_n=1.0, hyperpol_current_pA=-110.0,
    ),
    "Shibire": OpsinKinetics(
        name="Shibire", mode="inh", tau_on_ms=3.0, tau_off_ms=15.0,
        g_max_ns=48.0, ec50_mw_mm2=0.20, hill_n=1.0,
    ),
}
_OPSIN_LOWER: dict[str, OpsinKinetics] = {k.lower(): v for k, v in OPSIN_LIBRARY.items()}


def _lookup_opsin(name: str) -> OpsinKinetics:
    spec = OPSIN_LIBRARY.get(name) or _OPSIN_LOWER.get(name.strip().lower())
    if spec is None:
        supported = ", ".join(OPSIN_LIBRARY.keys())
        raise ValueError(f"Unknown opsin '{name}'. Supported opsins: {supported}")
    return spec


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
    open_state: float = 0.0            # Opsin open-channel fraction s in [0, 1]
    light_on: bool = True
    cached_engine_id: int | None = None
    cached_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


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

    def _alloc_id(self, prefix: str) -> str:
        cid = f"{prefix}_{self._next_id}"
        self._next_id += 1
        return cid

    def stimulate(
        self,
        target: TargetSpec,
        intensity_mw_mm2: float = 1.0,
        opsin: str = "CsChrimson",
        duration_ms: float | None = None,
        side: str | None = None,
    ) -> str:
        """Optogenetically excite `target` using an excitatory opsin (`CsChrimson`, `ChR2`, etc.)."""
        spec = _lookup_opsin(opsin)
        if spec.mode != "exc":
            raise ValueError(f"Opsin '{opsin}' is inhibitory; use silence() instead of stimulate().")
        intensity = max(0.0, float(intensity_mw_mm2))
        dur = None if duration_ms is None else max(0.0, float(duration_ms))
        cid = self._alloc_id("stim")
        self._channels.append(_OptoChannel(
            channel_id=cid,
            kind="stimulate",
            target=target,
            side=side,
            intensity_mw_mm2=intensity,
            opsin=spec,
            remaining_ms=dur,
            open_state=0.0,
            light_on=(dur is None or dur > 0.0) and intensity > 0.0,
        ))
        return cid

    def silence(
        self,
        target: TargetSpec,
        intensity_mw_mm2: float = 1.0,
        opsin: str = "GtACR1",
        duration_ms: float | None = None,
        side: str | None = None,
    ) -> str:
        """Optogenetically or constitutively silence `target` (`GtACR1`, `GtACR2`, `Kir2.1`, etc.)."""
        spec = _lookup_opsin(opsin)
        if spec.mode == "exc":
            raise ValueError(f"Opsin '{opsin}' is excitatory; use stimulate() instead of silence().")
        intensity = max(0.0, float(intensity_mw_mm2))
        dur = None if duration_ms is None else max(0.0, float(duration_ms))
        cid = self._alloc_id("sil")
        self._channels.append(_OptoChannel(
            channel_id=cid,
            kind="silence",
            target=target,
            side=side,
            intensity_mw_mm2=intensity,
            opsin=spec,
            remaining_ms=dur,
            open_state=0.0,
            light_on=(dur is None or dur > 0.0) and intensity > 0.0,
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
        cur = float(current_pA)
        dur = None if duration_ms is None else max(0.0, float(duration_ms))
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
        kept: list[_OptoChannel] = []
        for ch in self._channels:
            match = (
                (t_str is not None and (ch.channel_id == t_str or (isinstance(ch.target, str) and ch.target == t_str)))
                or (t_str is None and isinstance(ch.target, int) and isinstance(target, int) and ch.target == target)
            )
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
                # Default "voltage": population mean membrane voltage (mV); falls back to spikes if no voltage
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

    def step_1ms(self, engine: Any) -> dict[str, Any]:
        """Advance opsin kinetics, apply conductances/currents to `engine`, and sample probes."""
        eid = id(engine)
        total_g_exc = 0.0
        total_g_inh = 0.0
        total_cur_pA = 0.0
        surviving: list[_OptoChannel] = []

        for ch in self._channels:
            if ch.cached_engine_id != eid:
                ch.cached_indices = _resolve_target_indices(engine, ch.target, ch.side)
                ch.cached_engine_id = eid
            idx = ch.cached_indices

            # Handle timer / light gate
            if ch.remaining_ms is not None:
                if ch.remaining_ms <= 0.0:
                    ch.light_on = False
                else:
                    ch.remaining_ms = max(0.0, ch.remaining_ms - 1.0)

            if ch.kind == "current":
                if ch.light_on and len(idx) > 0 and ch.current_pA != 0.0:
                    try:
                        engine.add_external_current_pA(idx, ch.current_pA, site="soma")
                    except TypeError:
                        engine.add_external_current_pA(idx, ch.current_pA)
                    total_cur_pA += ch.current_pA
                if ch.remaining_ms is None or ch.remaining_ms > 0.0:
                    surviving.append(ch)
                continue

            # Opsin activation/deactivation exponential-Euler ODE (dt = 1.0 ms)
            spec = ch.opsin
            assert spec is not None
            if ch.light_on and ch.intensity_mw_mm2 > 0.0:
                if spec.mode == "kir":
                    s_inf = min(1.0, ch.intensity_mw_mm2 / max(spec.ec50_mw_mm2, 1e-6))
                else:
                    i_n = ch.intensity_mw_mm2 ** spec.hill_n
                    ec_n = spec.ec50_mw_mm2 ** spec.hill_n
                    s_inf = i_n / (i_n + ec_n)
                tau = spec.tau_on_ms
            else:
                s_inf = 0.0
                tau = spec.tau_off_ms

            ch.open_state += (-math.expm1(-1.0 / max(tau, 0.2))) * (s_inf - ch.open_state)
            ch.open_state = max(0.0, min(1.0, ch.open_state))

            if len(idx) > 0 and ch.open_state > 1e-5:
                g_val = spec.g_max_ns * ch.open_state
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

            # Keep channel alive while light is still scheduled OR opsin tail hasn't decayed
            if ch.light_on or ch.open_state > 1e-4:
                surviving.append(ch)

        self._channels = surviving

        # Sample all registered virtual electrophysiology recording probes
        for probe in self._probes.values():
            if probe.cached_engine_id != eid:
                probe.cached_indices = _resolve_target_indices(engine, probe.target, probe.side)
                probe.cached_engine_id = eid
            idx = probe.cached_indices
            if len(idx) == 0:
                v_val = float("nan")
                s_val = 0.0
            else:
                v_arr = _read_engine_voltages(engine, idx)
                s_arr = _read_engine_spikes(engine, idx)
                v_val = float(np.mean(v_arr)) if v_arr is not None and len(v_arr) > 0 else float("nan")
                s_val = float(np.mean(s_arr)) if s_arr is not None and len(s_arr) > 0 else 0.0

            if not math.isnan(v_val):
                probe.voltages.append(v_val)
                if len(probe.voltages) > probe.max_samples:
                    del probe.voltages[0]
            probe.spikes.append(s_val)
            if len(probe.spikes) > probe.max_samples:
                del probe.spikes[0]

        return {
            "active_protocols": len(self._channels),
            "total_g_exc_nS": total_g_exc,
            "total_g_inh_nS": total_g_inh,
            "total_current_pA": total_cur_pA,
            "recorded_names": list(self._probes.keys()),
        }
