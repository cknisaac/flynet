"""Diagnostic-only virtual switch/hysteresis fixture for Phase 2 motor validation.

Strictly lives under `experiments/` — NEVER imported by `src/flynet/`.
Converts continuous per-leg physiological signals (`LegPhysiology`) into
diagnostic binary ON/OFF events so experiments can measure onset latency,
release latency, sustained hold stability, repetition fidelity, and resting
false activations without introducing thresholds into the biological engine.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HysteresisSwitchConfig:
    """Schmitt-trigger diagnostic detector thresholds."""

    on_threshold: float
    off_threshold: float
    min_hold_ms: int = 1


class HysteresisSwitch:
    """Stateful single-channel Schmitt trigger for diagnostic latency measurement."""

    def __init__(self, cfg: HysteresisSwitchConfig) -> None:
        if cfg.off_threshold > cfg.on_threshold:
            raise ValueError("off_threshold must be <= on_threshold")
        self.cfg = cfg
        self.state: bool = False
        self._above_ms: int = 0
        self.events: list[tuple[int, str, float]] = []

    def reset(self) -> None:
        self.state = False
        self._above_ms = 0
        self.events.clear()

    def update(self, t_ms: int, value: float) -> bool:
        if not self.state:
            if value >= self.cfg.on_threshold:
                self._above_ms += 1
                if self._above_ms >= self.cfg.min_hold_ms:
                    self.state = True
                    self.events.append((t_ms, "ON", float(value)))
            else:
                self._above_ms = 0
        else:
            if value <= self.cfg.off_threshold:
                self.state = False
                self._above_ms = 0
                self.events.append((t_ms, "OFF", float(value)))
        return self.state

    @property
    def n_on_events(self) -> int:
        return sum(1 for _, kind, _ in self.events if kind == "ON")

    @property
    def on_times_ms(self) -> list[int]:
        return [t for t, kind, _ in self.events if kind == "ON"]

    @property
    def off_times_ms(self) -> list[int]:
        return [t for t, kind, _ in self.events if kind == "OFF"]


def measure_pulse_latencies(
    times_ms: list[int],
    values: list[float],
    stim_start_ms: int,
    stim_end_ms: int,
    on_threshold: float,
    off_threshold: float,
) -> dict[str, float | int | None]:
    """Measure onset latency, release latency, hold fraction, and false activations."""
    sw = HysteresisSwitch(HysteresisSwitchConfig(on_threshold=on_threshold, off_threshold=off_threshold))
    on_during = 0
    total_during = 0
    false_pre = 0
    for t, v in zip(times_ms, values):
        prev = sw.state
        cur = sw.update(t, v)
        if t < stim_start_ms and cur and not prev:
            false_pre += 1
        if stim_start_ms <= t < stim_end_ms:
            total_during += 1
            if cur:
                on_during += 1

    on_after_start = [t for t in sw.on_times_ms if stim_start_ms <= t < stim_end_ms]
    off_after_end = [t for t in sw.off_times_ms if t >= stim_end_ms]
    return {
        "false_activations_pre": false_pre,
        "onset_latency_ms": float(on_after_start[0] - stim_start_ms) if on_after_start else None,
        "release_latency_ms": float(off_after_end[0] - stim_end_ms) if off_after_end else None,
        "hold_fraction": float(on_during / total_during) if total_during > 0 else 0.0,
        "n_on_events": sw.n_on_events,
    }
