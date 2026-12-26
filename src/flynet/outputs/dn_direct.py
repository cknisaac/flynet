"""Direct Descending-Neuron Neural Interface Port (`DirectDNNeuralInterfacePort`).

Low-latency neural decoder reading spikes directly from verified `MaleCNS v1.0`
Descending Neuron (DN) and head-motor ensembles with causal exponential synaptic
filters (`tau = 15 ms` default) -> normalized `MotorOutput`.

Built-in decoded populations:
  - `DN_forward` (+ bilateral forward-walking DNs `DNg97`, `DNg14`, `DNb02`, `BDN2`)
  - `DN_backward` (`MDN`)
  - `DN_turn_L` vs `DN_turn_R` (including `DNa02`, `DNa01`, `DNg13` split by hemisphere)
  - `DN_escape` (`DNp01` Giant Fiber / `TTMn`)
  - `DN_halt` (`DNp09`)
  - `DN_groom` (`aDN1`, `aDN2`, `DNg11`)
  - `DN_flight` (`DNg02` bilateral wing-stroke flight throttle; Namiki et al. 2022)
  - `DN_wing_L` / `DN_wing_R` (`pIP10`, `dPR1`, `DNg02`)
  - `MN_PER` (`MN9` proboscis extension motor neurons)

Also exposes `register_channel(name, query, tau_ms=15.0, gain=1.0, threshold=None)`
so any user can bind arbitrary neurons or populations to custom game buttons/axes
(`out.custom_channels["fire_button"]`, `out.custom_channels["paddle_up"]`, etc.)
in one line of Python.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from flynet.types import MotorOutput


def _as_numpy_1d(arr: Any) -> np.ndarray:
    if arr is None:
        return np.empty(0, dtype=np.float64)
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy().ravel()
    return np.asarray(arr).ravel()


def _resolve_query_indices(
    engine: Any | None,
    query: int | str | Sequence[int | str],
    side: str | None = None,
) -> np.ndarray:
    if engine is None or not hasattr(engine, "resolve_indices"):
        return np.empty(0, dtype=np.int64)
    items = [query] if isinstance(query, (int, np.integer, str)) else list(query)
    parts: list[np.ndarray] = []
    for item in items:
        try:
            res = engine.resolve_indices(item, side=side)
        except TypeError:
            try:
                res = engine.resolve_indices(item)
            except Exception:
                continue
        except Exception:
            continue
        idx = _as_numpy_1d(res).astype(np.int64, copy=False)
        if idx.size > 0:
            parts.append(idx)
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts))


def _union_indices(*arrays: np.ndarray) -> np.ndarray:
    non_empty = [a for a in arrays if a.size > 0]
    if not non_empty:
        return np.empty(0, dtype=np.int64)
    if len(non_empty) == 1:
        return non_empty[0]
    return np.unique(np.concatenate(non_empty))


@dataclass
class _CustomChannel:
    name: str
    query: int | str | Sequence[int | str]
    side: str | None
    tau_ms: float
    gain: float
    threshold: float | None
    indices: np.ndarray
    rate_hz: float = 0.0


class DirectDNNeuralInterfacePort:
    """Low-latency direct Descending Neuron -> `MotorOutput` neural interface."""

    def __init__(
        self,
        engine: Any | None = None,
        tau_ms: float = 15.0,
        dt_ms: float = 1.0,
        rate_scale_hz: float = 60.0,
    ) -> None:
        self.tau_ms = max(0.5, float(tau_ms))
        self.dt_ms = float(dt_ms)
        self.rate_scale_hz = max(1.0, float(rate_scale_hz))
        self._alpha_default = 1.0 - math.exp(-self.dt_ms / self.tau_ms)

        self._engine: Any | None = None
        self._dn_indices: dict[str, np.ndarray] = {}
        self._dn_rates_hz: dict[str, float] = {
            k: 0.0
            for k in (
                "DN_forward",
                "DN_backward",
                "DN_turn_L",
                "DN_turn_R",
                "DN_lateral_L",
                "DN_lateral_R",
                "DN_antigoal",
                "DN_escape",
                "DN_halt",
                "DN_groom",
                "DN_groom_ant",
                "DN_groom_post",
                "DN_flight",
                "DN_wing_L",
                "DN_wing_R",
                "MN_PER",
            )
        }
        self._custom_channels: dict[str, _CustomChannel] = {}
        self.t_ms = 0
        self._last_output = MotorOutput()

        if engine is not None:
            self.bind_engine(engine)
        self.reset()

    def bind_engine(self, engine: Any) -> None:
        """Bind a duck-typed FlyNet engine and resolve MaleCNS DN ensembles."""
        self._engine = engine

        self._dn_indices = {
            "DN_forward": _union_indices(
                _resolve_query_indices(engine, ("DN_forward",)),
                _resolve_query_indices(engine, ("DNg97", "DNg14", "DNb02", "BDN2")),
            ),
            "DN_backward": _resolve_query_indices(engine, ("DN_backward", "MDN")),
            "DN_turn_L": _union_indices(
                _resolve_query_indices(engine, ("DN_turn_L",)),
                _resolve_query_indices(engine, ("DNa02", "DNa01", "DNg13"), side="L"),
            ),
            "DN_turn_R": _union_indices(
                _resolve_query_indices(engine, ("DN_turn_R",)),
                _resolve_query_indices(engine, ("DNa02", "DNa01", "DNg13"), side="R"),
            ),
            "DN_lateral_L": _union_indices(
                _resolve_query_indices(engine, ("DN_lateral_L",)),
                _resolve_query_indices(engine, ("DNg13",), side="L"),
            ),
            "DN_lateral_R": _union_indices(
                _resolve_query_indices(engine, ("DN_lateral_R",)),
                _resolve_query_indices(engine, ("DNg13",), side="R"),
            ),
            "DN_antigoal": _resolve_query_indices(engine, ("DN_antigoal", "DNa03", "PFL2")),
            "DN_escape": _resolve_query_indices(engine, ("DN_escape", "DNp01_GF", "DNp01", "TTMn")),
            "DN_halt": _resolve_query_indices(engine, ("DN_halt", "DNp09")),
            "DN_groom": _resolve_query_indices(engine, ("DN_groom", "aDN1", "aDN2", "DNg11", "DNg12")),
            "DN_groom_ant": _resolve_query_indices(engine, ("aDN1", "aDN2", "DNg11", "DNg12")),
            "DN_groom_post": _resolve_query_indices(engine, ("DNp13", "DNb01", "DNg27")),
            "DN_flight": _resolve_query_indices(engine, ("DNg02",)),
            "DN_wing_L": _union_indices(
                _resolve_query_indices(engine, ("DN_wing_L",)),
                _resolve_query_indices(engine, ("pIP10", "dPR1", "DNg02"), side="L"),
            ),
            "DN_wing_R": _union_indices(
                _resolve_query_indices(engine, ("DN_wing_R",)),
                _resolve_query_indices(engine, ("pIP10", "dPR1", "DNg02"), side="R"),
            ),
            "MN_PER": _resolve_query_indices(engine, ("MN_PER", "MN9")),
        }
        self._dn_rates_hz = {k: 0.0 for k in self._dn_indices}

        # Re-resolve any previously registered custom channels
        for ch in self._custom_channels.values():
            ch.indices = _resolve_query_indices(engine, ch.query, side=ch.side)

    def register_channel(
        self,
        name: str,
        query: int | str | Sequence[int | str],
        tau_ms: float = 15.0,
        gain: float = 1.0,
        threshold: float | None = None,
        side: str | None = None,
    ) -> np.ndarray:
        """Bind arbitrary neurons or DN/MN populations to `out.custom_channels[name]`.

        Args:
            name: Output key inside `MotorOutput.custom_channels`.
            query: Neuron local index / bodyId, `cell_type` / group name, or sequence thereof.
            tau_ms: Causal exponential synaptic filter time constant (ms).
            gain: Linear gain applied to normalized firing rate (`rate_hz / 100.0`).
            threshold: If set, outputs binary `1.0` when `gain * rate_hz / 100.0 >= threshold`
                else `0.0` (ideal for discrete buttons/triggers).
            side: Optional hemisphere filter (`"L"`, `"R"`, or `None`).

        Returns:
            Resolved `int64` local neuron index array.
        """
        idx = _resolve_query_indices(self._engine, query, side=side)
        self._custom_channels[name] = _CustomChannel(
            name=name,
            query=query,
            side=side,
            tau_ms=max(0.5, float(tau_ms)),
            gain=float(gain),
            threshold=None if threshold is None else float(threshold),
            indices=idx,
            rate_hz=0.0,
        )
        return idx.copy()

    register_custom_channel = register_channel

    def unregister_channel(self, name: str) -> None:
        self._custom_channels.pop(name, None)

    def list_channels(self) -> list[str]:
        return list(self._custom_channels.keys())

    def get_dn_rates_hz(self) -> dict[str, float]:
        """Return live exponentially filtered firing rates (Hz) for all DN & custom channels."""
        out = dict(self._dn_rates_hz)
        for name, ch in self._custom_channels.items():
            out[f"custom:{name}"] = float(ch.rate_hz)
        return out

    def reset(self) -> None:
        """Reset all causal exponential synaptic filter states to 0."""
        self.t_ms = 0
        for k in self._dn_rates_hz:
            self._dn_rates_hz[k] = 0.0
        for ch in self._custom_channels.values():
            ch.rate_hz = 0.0
        self._last_output = MotorOutput()

    def _norm_rate(self, rate_hz: float, scale_hz: float | None = None) -> float:
        if rate_hz <= 0.0:
            return 0.0
        sc = self.rate_scale_hz if scale_hz is None else scale_hz
        return float(np.clip(1.0 - math.exp(-rate_hz / sc), 0.0, 1.0))

    def _build_motor_output(self) -> MotorOutput:
        r = self._dn_rates_hz
        fwd_dn = self._norm_rate(r.get("DN_forward", 0.0))
        back_dn = self._norm_rate(r.get("DN_backward", 0.0))
        turn_l = self._norm_rate(r.get("DN_turn_L", 0.0))
        turn_r = self._norm_rate(r.get("DN_turn_R", 0.0))
        lat_l = self._norm_rate(r.get("DN_lateral_L", 0.0))
        lat_r = self._norm_rate(r.get("DN_lateral_R", 0.0))
        escape = self._norm_rate(r.get("DN_escape", 0.0), scale_hz=45.0)
        halt = self._norm_rate(r.get("DN_halt", 0.0))
        groom = self._norm_rate(r.get("DN_groom", 0.0))
        flight = self._norm_rate(r.get("DN_flight", 0.0))
        wing_l = max(self._norm_rate(r.get("DN_wing_L", 0.0)), flight)
        wing_r = max(self._norm_rate(r.get("DN_wing_R", 0.0)), flight)
        per = self._norm_rate(r.get("MN_PER", 0.0))

        # Symmetric bilateral DNa01/DNa02 co-activation also contributes softly to forward drive
        bilateral_walk = min(turn_l, turn_r) * 0.45
        # Westeinde et al. (Nature 2024): PFL2 -> DNa03 anti-goal slows forward walking & breaks 180-deg dead-zone into a U-turn!
        u_anti = self._norm_rate(r.get("DN_antigoal", 0.0), scale_hz=45.0)
        forward = float(
            np.clip(
                (fwd_dn + bilateral_walk - 0.70 * back_dn) * (1.0 - 0.85 * halt) * (1.0 - 0.62 * u_anti),
                -0.5,
                1.0,
            )
        )
        # Turn in [-1, +1]: <0 left (DN_turn_L), >0 right (DN_turn_R)
        asym = turn_r - turn_l
        anti_break = (0.48 * u_anti * (1.0 if asym >= 0.0 else -1.0)) if abs(asym) < 0.08 else 0.0
        turn = float(np.clip(asym * (1.0 + 1.65 * u_anti) + anti_break, -1.0, 1.0))
        lateral = float(np.clip(lat_r - lat_l, -1.0, 1.0))

        custom_out: dict[str, float] = {}
        for name, ch in self._custom_channels.items():
            val = ch.gain * (ch.rate_hz / 100.0)
            if ch.threshold is not None:
                val = 1.0 if val >= ch.threshold else 0.0
            custom_out[name] = float(val)

        return MotorOutput(
            forward=forward,
            turn=turn,
            lateral=lateral,
            escape_jump=escape,
            freeze_halt=halt,
            groom=groom,
            wing_left=wing_l,
            wing_right=wing_r,
            proboscis_extension=per,
            leg_flexion=np.zeros(6, dtype=np.float32),
            leg_contacts=np.zeros(6, dtype=bool),
            joint_angles_rad=None,
            body_pose={},
            custom_channels=custom_out,
        )

    def step_1ms(
        self,
        spikes: Any | None = None,
        *,
        engine: Any | None = None,
        octopamine: float | None = None,
        mn_spikes: Any | None = None,
        inject_proprioception: bool = False,
    ) -> MotorOutput:
        """Filter 1 ms CNS spike vector through causal DN & custom synapses -> `MotorOutput`."""
        del engine, octopamine, mn_spikes, inject_proprioception  # unused in direct DN mode
        spikes_1d = _as_numpy_1d(spikes).astype(np.float64, copy=False)
        n = spikes_1d.size
        inv_dt_s = 1000.0 / self.dt_ms
        alpha = self._alpha_default

        for name, idx in self._dn_indices.items():
            if idx.size == 0 or n == 0:
                self._dn_rates_hz[name] *= (1.0 - alpha)
            else:
                valid = idx[idx < n]
                inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * inv_dt_s if valid.size > 0 else 0.0
                self._dn_rates_hz[name] += alpha * (inst_hz - self._dn_rates_hz[name])

        for ch in self._custom_channels.values():
            a_ch = 1.0 - math.exp(-self.dt_ms / ch.tau_ms)
            if ch.indices.size == 0 or n == 0:
                ch.rate_hz *= (1.0 - a_ch)
            else:
                valid = ch.indices[ch.indices < n]
                inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * inv_dt_s if valid.size > 0 else 0.0
                ch.rate_hz += a_ch * (inst_hz - ch.rate_hz)

        self.t_ms += 1
        self._last_output = self._build_motor_output()
        return self._last_output

    def step(
        self,
        spikes: Any | None = None,
        *,
        dt_ms: float = 1.0,
        engine: Any | None = None,
        octopamine: float | None = None,
        mn_spikes: Any | None = None,
        inject_proprioception: bool = False,
    ) -> MotorOutput:
        if isinstance(spikes, np.ndarray) and spikes.ndim == 2:
            out = self._last_output
            for t in range(spikes.shape[0]):
                out = self.step_1ms(spikes[t])
            return out
        n_steps = max(1, int(round(dt_ms)))
        out = self._last_output
        for _ in range(n_steps):
            out = self.step_1ms(spikes)
        return out

    def read_output(self) -> MotorOutput:
        return self._last_output
