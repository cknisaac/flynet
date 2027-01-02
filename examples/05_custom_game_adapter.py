"""Example 05: Custom Game Adapter — "Fly Dodger & Nectar Chaser".

A complete, zero-dependency 2D mini-game showing how to adapt FlyNet to ANY custom
game or Gymnasium-style environment using:
  - `fly.register_output_channel("dodge_dash", query="DNp01", gain=1.5)`
  - `FlyGymAdapter` bridging `(obs, reward) <-> (SensoryInput, MotorOutput)`
  - Natural reinforcement: catching golden nectar -> `sugar=1.0`, hitting dark looming
    hazards -> `bitter=1.0` & `heat_nociception=0.6`
  - Offline episode consolidation with `fly.rest(seconds=1.0)`

Game Rules:
  - The fly moves horizontally along the bottom of a 48x96 flat arena (`turn`).
  - Golden bright drops (nectar) fall from the top -> catch them for +1.0 reward.
  - Dark expanding circles (looming hazards) fall from the top -> dodge them!
  - Firing the custom Giant Fiber channel (`dodge_dash`) triggers a quick evasive sidestep.

Usage:
  python examples/05_custom_game_adapter.py
  python examples/05_custom_game_adapter.py --preset fast_75k --episodes 3
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import numpy as np

from flynet import FlyGymAdapter, FlyNet, FlyStepResult, SensoryInput


@dataclass
class FallingObject:
    x: float        # Normalized horizontal position in [0.1, 0.9]
    y: float        # Normalized vertical position in [0.0 (top), 1.0 (bottom)]
    vy: float       # Vertical speed per step
    kind: str       # "nectar" or "hazard"


class FlyDodgerEnv:
    """Self-contained 2D Gymnasium-style mini-environment (pure NumPy)."""

    def __init__(self, height: int = 48, width: int = 96, seed: int = 7) -> None:
        self.height = height
        self.width = width
        self.rng = np.random.default_rng(seed)
        self.player_x = 0.5
        self.step_count = 0
        self.max_steps = 60
        self.objects: list[FallingObject] = []
        self.nectar_caught = 0
        self.hazards_hit = 0
        self.dashes_triggered = 0

    def reset(self) -> tuple[np.ndarray, dict]:
        self.player_x = 0.5
        self.step_count = 0
        self.nectar_caught = 0
        self.hazards_hit = 0
        self.dashes_triggered = 0
        self.objects = [
            FallingObject(x=0.32, y=0.15, vy=0.045, kind="nectar"),
            FallingObject(x=0.68, y=0.05, vy=0.050, kind="hazard"),
        ]
        return self._render(), self._info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        turn_cmd = float(np.clip(action[0], -1.0, 1.0))
        dash_val = float(action[1])

        # Move horizontally using continuous turn output
        dx = 0.045 * turn_cmd
        if dash_val > 0.35:
            # Giant Fiber escape burst triggers a crisp evasive sidestep away from center/hazard
            self.dashes_triggered += 1
            dx += 0.09 if turn_cmd >= 0.0 else -0.09

        self.player_x = float(np.clip(self.player_x + dx, 0.08, 0.92))
        self.step_count += 1

        reward = 0.0
        remaining: list[FallingObject] = []
        for obj in self.objects:
            obj.y += obj.vy
            if obj.y >= 0.88:
                hit_dist = abs(obj.x - self.player_x)
                if hit_dist < 0.14:
                    if obj.kind == "nectar":
                        reward += 1.0
                        self.nectar_caught += 1
                    else:
                        reward -= 1.0
                        self.hazards_hit += 1
                # Respawn at top with new horizontal coordinate
                remaining.append(
                    FallingObject(
                        x=float(self.rng.uniform(0.12, 0.88)),
                        y=0.02,
                        vy=float(self.rng.uniform(0.040, 0.060)),
                        kind=obj.kind,
                    )
                )
            else:
                remaining.append(obj)
        self.objects = remaining

        terminated = False
        truncated = self.step_count >= self.max_steps
        return self._render(), reward, terminated, truncated, self._info()

    def _info(self) -> dict:
        nearest_nectar = min(
            (abs(o.x - self.player_x) for o in self.objects if o.kind == "nectar"),
            default=1.0,
        )
        return {
            "nectar_proximity": float(np.clip(1.0 - nearest_nectar, 0.0, 1.0)),
            "nectar_caught": self.nectar_caught,
            "hazards_hit": self.hazards_hit,
            "dashes_triggered": self.dashes_triggered,
        }

    def _render(self) -> np.ndarray:
        """Render a (H, W, 3) uint8 ego-centered visual frame for the fly's retina."""
        img = np.full((self.height, self.width, 3), 130, dtype=np.uint8)
        yy, xx = np.ogrid[: self.height, : self.width]

        # Draw player marker along bottom edge
        px = int(self.player_x * (self.width - 1))
        img[self.height - 4 :, max(0, px - 3) : min(self.width, px + 4), :] = (60, 220, 120)

        for obj in self.objects:
            # Shift object horizontally relative to player so the fly sees ego-centered motion
            rel_x = np.clip(0.5 + (obj.x - self.player_x), 0.02, 0.98)
            cx = int(rel_x * (self.width - 1))
            cy = int(obj.y * (self.height - 1))
            # Looming expansion as objects approach the fly
            radius = max(2, int(2 + 6 * obj.y))
            disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
            if obj.kind == "nectar":
                img[disk] = (255, 225, 40)   # Bright golden nectar
            else:
                img[disk] = (25, 10, 10)     # Dark looming predator

        return img


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Custom game adapter demo using FlyGymAdapter.")
    parser.add_argument(
        "--preset",
        default="lite_6k",
        choices=["lite_6k", "fast_75k", "full_malecns"],
        help="Connectome scale preset (default: lite_6k).",
    )
    parser.add_argument(
        "--body",
        default="dn_direct",
        choices=["mujoco_treadmill", "mujoco_terrain", "vnc_motor", "dn_direct"],
        help="Output body backend (default: dn_direct for fast game loops).",
    )
    parser.add_argument("--device", default="auto", help="Compute device.")
    parser.add_argument("--episodes", type=int, default=2, help="Number of game episodes (default: 2).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    fly = FlyNet(
        preset=args.preset,
        body=args.body,
        vision_arena="flat_screen",
        plasticity=True,
        device=args.device,
        step_ms=5,
    )

    # Register a custom descending-neuron channel: Giant Fiber (DNp01) -> evasive dash!
    fly.register_output_channel("dodge_dash", query="DNp01", gain=1.5)

    def obs_to_sensory(obs: np.ndarray) -> SensoryInput:
        # Feed the ego-centered 2D game frame to the fly's retina, plus a faint fruity cue
        return SensoryInput(
            vision=obs,
            odor={"apple_cider_vinegar": 0.35},
            temperature_c=23.0,
        )

    def motor_to_action(res: FlyStepResult) -> np.ndarray:
        dash = res.motor.custom_channels.get("dodge_dash", res.escape)
        return np.array([res.turn, dash], dtype=np.float32)

    def reward_to_reinforcement(reward: float) -> dict[str, float]:
        if reward > 0.0:
            return {"sugar": float(np.clip(reward, 0.0, 1.0))}
        if reward < 0.0:
            mag = float(np.clip(-reward, 0.0, 1.0))
            return {"bitter": mag, "heat_nociception": 0.6 * mag}
        return {}

    adapter = FlyGymAdapter(
        fly,
        obs_to_sensory=obs_to_sensory,
        motor_to_action=motor_to_action,
        reward_to_reinforcement=reward_to_reinforcement,
    )

    env = FlyDodgerEnv(seed=7)
    print(
        f"=== Fly Dodger & Nectar Chaser (preset={args.preset}, body={args.body}) ===\n"
        f"Running {args.episodes} episodes ({env.max_steps} steps each) via FlyGymAdapter...\n"
    )

    for ep in range(1, args.episodes + 1):
        obs, info = env.reset()
        prev_reward = 0.0
        total_reward = 0.0
        last_res: FlyStepResult | None = None

        while True:
            action, res = adapter.act(obs, reward=prev_reward)
            obs, reward, terminated, truncated, info = env.step(action)
            prev_reward = reward
            total_reward += reward
            last_res = res
            if terminated or truncated:
                if prev_reward != 0.0:
                    _, last_res = adapter.act(obs, reward=prev_reward)
                break

        t = last_res.telemetry if last_res is not None else None
        orb2_val = t.orb2_ltm_mean if t is not None else 0.0
        pam_val = t.pam_reward_da if t is not None else 0.0
        ppl1_val = t.ppl1_aversive_da if t is not None else 0.0
        print(
            f"Episode {ep} | score={total_reward:+5.1f} | "
            f"nectar={info['nectar_caught']} hazards_hit={info['hazards_hit']} "
            f"dn_dashes={info['dashes_triggered']} | "
            f"PAM={pam_val:.3f} PPL1={ppl1_val:.3f} Orb2={orb2_val:.4f}"
        )

        # Offline dark rest between episodes consolidates Mushroom Body LTM, then reset episode traces
        if ep < args.episodes:
            fly.rest(seconds=1.0)
            fly.reset(reset_plasticity_weights=False)

    print("\nFinished! Swap FlyDodgerEnv for any Gymnasium env (Atari, MuJoCo, custom 3D) using the same adapter.")


if __name__ == "__main__":
    main()
