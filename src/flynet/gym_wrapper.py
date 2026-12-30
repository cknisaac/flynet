"""Drop-in Gymnasium & Custom Game Adapter for FlyNet.

Bridges any external environment `(obs, reward)` loop onto a living `FlyNet`
organism without modifying any internal biological code.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Mapping

import numpy as np

from .types import FlyStepResult, SensoryInput


def _default_obs_to_sensory(obs: Any) -> SensoryInput:
    """Default mapper: treats 2D/3D numpy arrays as visual frames, dicts as SensoryInput kwargs."""
    if isinstance(obs, SensoryInput):
        return obs
    if isinstance(obs, Mapping):
        allowed = set(SensoryInput.__dataclass_fields__.keys())
        kwargs = {k: v for k, v in obs.items() if k in allowed}
        if kwargs.get("vision") is None:
            for key in ("rgb", "image", "pixels", "screen", "frame"):
                if key in obs and obs[key] is not None:
                    kwargs["vision"] = obs[key]
                    break
        return SensoryInput(**kwargs)
    arr = np.asarray(obs)
    if arr.ndim in (2, 3):
        return SensoryInput(vision=arr)
    raise TypeError(
        f"Cannot automatically map observation of shape {arr.shape} / type {type(obs)} "
        "to SensoryInput; pass a custom `obs_to_sensory` callable to FlyGymAdapter."
    )


def _default_motor_to_action(res: FlyStepResult) -> np.ndarray:
    """Default continuous action vector `[forward, turn, escape_jump]`."""
    return np.array([res.forward, res.turn, res.escape], dtype=np.float32)


def _default_reward_to_reinforcement(reward: float) -> dict[str, float]:
    """Default natural sensory RL mapping: positive reward -> sugar GRNs, negative -> bitter GRNs."""
    if reward > 0.0:
        return {"sugar": float(np.clip(reward, 0.0, 1.0))}
    if reward < 0.0:
        return {"bitter": float(np.clip(-reward, 0.0, 1.0))}
    return {}


class FlyGymAdapter:
    """Universal adapter pairing any Gymnasium / custom game environment with `FlyNet`.

    Example:
        adapter = FlyGymAdapter(
            fly,
            obs_to_sensory=lambda frame: SensoryInput(vision=frame),
            motor_to_action=lambda res: np.array([res.turn, res.forward]),
        )
        action, step_result = adapter.act(obs, reward=prev_reward)
    """

    def __init__(
        self,
        fly: Any,
        obs_to_sensory: Callable[[Any], SensoryInput | Mapping[str, Any]] | None = None,
        motor_to_action: Callable[[FlyStepResult], Any] | None = None,
        reward_to_reinforcement: Callable[[float], Mapping[str, float]] | None = None,
    ) -> None:
        self.fly = fly
        self.obs_to_sensory = obs_to_sensory or _default_obs_to_sensory
        self.motor_to_action = motor_to_action or _default_motor_to_action
        self.reward_to_reinforcement = (
            reward_to_reinforcement or _default_reward_to_reinforcement
        )

    def act(self, obs: Any, reward: float = 0.0) -> tuple[Any, FlyStepResult]:
        """Convert `obs` + `reward` into biological stimuli, step `fly`, and decode an action."""
        raw_sensory = self.obs_to_sensory(obs)
        if isinstance(raw_sensory, Mapping):
            sensory = SensoryInput(**dict(raw_sensory))
        elif isinstance(raw_sensory, SensoryInput):
            sensory = raw_sensory
        else:
            raise TypeError(
                f"`obs_to_sensory` must return SensoryInput or dict, got {type(raw_sensory)}"
            )

        rl_signals = dict(self.reward_to_reinforcement(float(reward)) or {})
        if rl_signals:
            updates: dict[str, Any] = {}
            for key in ("sugar", "water", "bitter", "heat_nociception"):
                if key in rl_signals:
                    updates[key] = float(np.clip(float(getattr(sensory, key, 0.0)) + float(rl_signals[key]), 0.0, 1.0))
            if "temperature_c" in rl_signals:
                updates["temperature_c"] = float(rl_signals["temperature_c"])
            if updates:
                sensory = replace(sensory, **updates)

        res: FlyStepResult = self.fly.step(sensory)
        action = self.motor_to_action(res)
        return action, res

    def run_episode(
        self,
        env: Any,
        max_steps: int | None = None,
        rest_after_s: float = 0.0,
        reset_fly: bool = False,
    ) -> dict[str, Any]:
        """Run one complete Gymnasium `(reset -> step)` episode and return summary metrics."""
        if reset_fly:
            self.fly.reset()
        reset_out = env.reset()
        obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        prev_reward = 0.0
        total_reward = 0.0
        steps = 0
        last_res: FlyStepResult | None = None

        while True:
            if max_steps is not None and steps >= max_steps:
                break
            action, res = self.act(obs, reward=prev_reward)
            step_out = env.step(action)
            if len(step_out) == 5:
                obs, reward, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                obs, reward, done, info = step_out
            prev_reward = float(reward)
            total_reward += float(reward)
            last_res = res
            steps += 1
            if done:
                break

        # Deliver terminal step reinforcement if non-zero
        if abs(prev_reward) > 1e-9:
            _, last_res = self.act(obs, reward=prev_reward)

        if rest_after_s > 0.0:
            self.fly.rest(seconds=float(rest_after_s))

        return {
            "total_reward": total_reward,
            "steps": steps,
            "last_telemetry": last_res.telemetry if last_res is not None else None,
            "info": info if "info" in locals() else {},
        }
