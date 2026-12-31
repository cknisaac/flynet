"""Game-independent SensorimotorSession adapter (strictly outside `src/flynet/`).

Streams continuous `(H, W, 3)` RGB frames + optional natural biological reinforcement
(`sugar`, `bitter`, `heat_nociception`) into `FlyNet`, returning structured per-leg
`LegPhysiology` + telemetry snapshots with deterministic checkpointing and optional
external diagnostic hysteresis switch readout.

Zero game-specific or keyboard-mapping logic lives inside `src/flynet/`.
"""
from __future__ import annotations

import json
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

    def __post_init__(self) -> None:
        if float(self.off_threshold_uN) > float(self.on_threshold_uN):
            raise ValueError(
                f"off_threshold_uN ({self.off_threshold_uN}) must be <= on_threshold_uN ({self.on_threshold_uN})"
            )


@dataclass
class SensorimotorSnapshot:
    """Single step observation from a game-independent `SensorimotorSession`."""

    sim_time_ms: float
    leg_physiology: dict[str, LegPhysiology]
    telemetry: NeuralTelemetry
    external_switches: dict[str, bool] = field(default_factory=dict)
    effector_channels: dict[str, float] = field(default_factory=dict)


class SensorimotorSession:
    """Reusable, game-independent closed-loop adapter for FlyNet."""

    def __init__(
        self,
        *,
        preset: str = "fast_75k",
        body: str = "vnc_motor",
        device: str = "auto",
        seed: int = 42,
        individual_seed: int | None = None,
        step_ms: int = 5,
        plasticity: bool = True,
        enable_lal_dn_plasticity: bool = True,
        enable_opponent_z_wait: bool = False,
        exploration_babble_ns: float = 0.0,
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
            enable_lal_dn_plasticity=enable_lal_dn_plasticity,
            enable_opponent_z_wait=enable_opponent_z_wait,
            exploration_babble_ns=exploration_babble_ns,
        )
        self.step_ms = int(step_ms)
        self.switch_cfg = switch_cfg
        self._sw_state: dict[str, bool] = {l: False for l in LEG_NAMES_6}

    def reset(self, *, seed: int | None = None, reset_plasticity_weights: bool = False) -> None:
        self.fly.reset(seed=seed, reset_plasticity_weights=reset_plasticity_weights)
        self._sw_state = {l: False for l in LEG_NAMES_6}

    def step(
        self,
        rgb_frame: np.ndarray | None = None,
        *,
        audio: np.ndarray | None = None,
        sugar: float = 0.0,
        bitter: float = 0.0,
        heat_nociception: float = 0.0,
        odor: dict[str, float] | None = None,
    ) -> SensorimotorSnapshot:
        res = self.fly.step(
            step_ms=self.step_ms,
            vision=rgb_frame,
            audio=audio,
            sugar=sugar,
            bitter=bitter,
            heat_nociception=heat_nociception,
            odor=odor,
        )
        ext_sw: dict[str, bool] = {}
        effectors: dict[str, float] = {}
        for lname in LEG_NAMES_6:
            lp = res.motor.leg_physiology.get(lname)
            effectors[f"leg_flex_{lname}"] = float(lp.ti_flex_force_uN) if lp is not None else 0.0
            effectors[f"leg_ext_{lname}"] = float(lp.ti_ext_force_uN) if lp is not None else 0.0
        effectors["wing_left"] = float(res.motor.wing_left)
        effectors["wing_right"] = float(res.motor.wing_right)
        effectors["proboscis"] = float(res.motor.proboscis_extension)
        effectors["escape_jump"] = float(res.motor.escape_jump)
        effectors["freeze_halt"] = float(res.motor.freeze_halt)
        effectors["groom"] = float(res.motor.groom)
        effectors["turn"] = float(res.motor.turn)
        if self.switch_cfg is not None:
            on_t = self.switch_cfg.on_threshold_uN
            off_t = self.switch_cfg.off_threshold_uN
            for lname in LEG_NAMES_6:
                f_val = effectors[f"leg_flex_{lname}"]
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
            effector_channels=effectors,
        )

    def rest(self, seconds: float = 1.0) -> NeuralTelemetry:
        return self.fly.rest(seconds=seconds)

    def sleep(self, seconds: float = 1.0) -> NeuralTelemetry:
        return self.fly.sleep(seconds=seconds)

    def save(self, path: str | Path) -> Path:
        target = self.fly.save(Path(path))
        sidecar = Path(f"{target}.session.json")
        sidecar.write_text(
            json.dumps({"external_switches": {k: bool(v) for k, v in self._sw_state.items()}}),
            encoding="utf-8",
        )
        return target

    def load(self, path: str | Path) -> None:
        target = Path(path)
        self.fly.load(target)
        sidecar = Path(f"{target}.session.json")
        if sidecar.exists():
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            saved_sw = data.get("external_switches") or {}
            self._sw_state = {l: bool(saved_sw.get(l, False)) for l in LEG_NAMES_6}
        else:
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

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        reset_plasticity_weights: bool = False,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        eff_reset_w = bool((options or {}).get("reset_plasticity_weights", reset_plasticity_weights))
        self.session.reset(seed=seed, reset_plasticity_weights=eff_reset_w)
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
