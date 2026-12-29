"""Game-independent SensorimotorSession adapter (strictly outside `src/flynet/`).

Streams continuous `(H, W, 3)` RGB frames + optional natural biological reinforcement
(`sugar`, `bitter`, `heat_nociception`) into `FlyNet`, returning structured per-leg
`LegPhysiology` + telemetry snapshots with deterministic checkpointing and optional
external diagnostic hysteresis switch readout.

Zero game-specific or keyboard-mapping logic lives inside `src/flynet/`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from flynet import FlyNet, LegPhysiology, NeuralTelemetry
from flynet.data.loader import LEG_NAMES_6


@dataclass
class ExternalSwitchConfig:
    """Optional external Schmitt-trigger config (kept outside the biological engine)."""

    on_threshold_uN: float = 1.8
    off_threshold_uN: float = 0.9


@dataclass
class SensorimotorSnapshot:
    """Single step observation from a game-independent `SensorimotorSession`."""

    sim_time_ms: float
    leg_physiology: dict[str, LegPhysiology]
    telemetry: NeuralTelemetry
    external_switches: dict[str, bool] = field(default_factory=dict)


class SensorimotorSession:
    """Reusable, game-independent closed-loop adapter for FlyNet."""

    def __init__(
        self,
        *,
        preset: str = "fast_75k",
        body: str = "vnc_motor",
        device: str = "cuda",
        seed: int = 42,
        individual_seed: int | None = None,
        step_ms: int = 5,
        plasticity: bool = True,
        switch_cfg: ExternalSwitchConfig | None = None,
    ) -> None:
        self.fly = FlyNet(
            preset=preset,
            body=body,
            device=device,
            seed=seed,
            individual_seed=individual_seed,
            step_ms=step_ms,
            plasticity=plasticity,
        )
        self.step_ms = int(step_ms)
        self.switch_cfg = switch_cfg
        self._sw_state: dict[str, bool] = {l: False for l in LEG_NAMES_6}

    def reset(self) -> None:
        self.fly.reset()
        self._sw_state = {l: False for l in LEG_NAMES_6}

    def step(
        self,
        rgb_frame: np.ndarray | None = None,
        *,
        sugar: float = 0.0,
        bitter: float = 0.0,
        heat_nociception: float = 0.0,
        odor: dict[str, float] | None = None,
    ) -> SensorimotorSnapshot:
        res = self.fly.step(
            step_ms=self.step_ms,
            vision=rgb_frame,
            sugar=sugar,
            bitter=bitter,
            heat_nociception=heat_nociception,
            odor=odor,
        )
        ext_sw: dict[str, bool] = {}
        if self.switch_cfg is not None:
            on_t = self.switch_cfg.on_threshold_uN
            off_t = self.switch_cfg.off_threshold_uN
            for lname in LEG_NAMES_6:
                lp = res.motor.leg_physiology.get(lname)
                f_val = float(lp.ti_flex_force_uN) if lp is not None else 0.0
                if not self._sw_state[lname] and f_val >= on_t:
                    self._sw_state[lname] = True
                elif self._sw_state[lname] and f_val <= off_t:
                    self._sw_state[lname] = False
                ext_sw[lname] = self._sw_state[lname]
        return SensorimotorSnapshot(
            sim_time_ms=float(res.telemetry.sim_time_ms),
            leg_physiology=dict(res.motor.leg_physiology),
            telemetry=res.telemetry,
            external_switches=ext_sw,
        )

    def rest(self, seconds: float = 1.0) -> NeuralTelemetry:
        return self.fly.rest(seconds=seconds)

    def sleep(self, seconds: float = 1.0) -> NeuralTelemetry:
        return self.fly.sleep(seconds=seconds)

    def save(self, path: str | Path) -> Path:
        return self.fly.save(Path(path))

    def load(self, path: str | Path) -> None:
        self.fly.load(Path(path))
        self._sw_state = {l: False for l in LEG_NAMES_6}

    def close(self) -> None:
        if hasattr(self.fly, "close"):
            self.fly.close()


class GymSensorimotorEnv:
    """Minimal Gymnasium-compatible wrapper stub (no dependency on gymnasium unless imported)."""

    def __init__(self, session: SensorimotorSession, *, frame_shape: tuple[int, int, int] = (48, 96, 3)) -> None:
        self.session = session
        self.frame_shape = frame_shape
        self.last_obs: SensorimotorSnapshot | None = None

    def reset(self, *, seed: int | None = None) -> tuple[dict[str, float], dict[str, Any]]:
        self.session.reset()
        snap = self.session.step(np.zeros(self.frame_shape, dtype=np.uint8))
        self.last_obs = snap
        return {l: lp.ti_flex_force_uN for l, lp in snap.leg_physiology.items()}, {"sim_time_ms": snap.sim_time_ms}

    def step(
        self,
        rgb_frame: np.ndarray,
        *,
        sugar: float = 0.0,
        bitter: float = 0.0,
        heat_nociception: float = 0.0,
    ) -> tuple[dict[str, float], float, bool, bool, dict[str, Any]]:
        snap = self.session.step(rgb_frame, sugar=sugar, bitter=bitter, heat_nociception=heat_nociception)
        self.last_obs = snap
        obs = {l: lp.ti_flex_force_uN for l, lp in snap.leg_physiology.items()}
        reward = float(sugar - bitter - heat_nociception)
        return obs, reward, False, False, {"sim_time_ms": snap.sim_time_ms, "switches": snap.external_switches}
