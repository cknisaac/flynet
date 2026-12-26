"""Example 01: 5-Line FlyNet Quickstart & Multi-Sensory Telemetry.

Demonstrates the minimal FlyNet SDK workflow:
  1. Instantiate a living adult Drosophila (MaleCNS v1.0) with one line.
  2. Feed multi-sensory world inputs (vision, odor, wind, natural sugar).
  3. Inspect behavioral motor outputs and live CNS neural telemetry.
  4. Consolidate short-term Mushroom Body traces via dark quiet rest (`fly.rest`).

Usage:
  python examples/01_quickstart_5_lines.py
  python examples/01_quickstart_5_lines.py --preset fast_75k --body mujoco_treadmill
  python examples/01_quickstart_5_lines.py --preset full_malecns --device cuda
"""
from __future__ import annotations

import argparse
import numpy as np

from flynet import FlyNet, list_presets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FlyNet 5-line quickstart demo.")
    parser.add_argument(
        "--preset",
        default="lite_6k",
        choices=["lite_6k", "fast_75k", "full_malecns"],
        help="Connectome scale preset (default: lite_6k for fast laptop CPU runs).",
    )
    parser.add_argument(
        "--body",
        default="mujoco_treadmill",
        choices=["mujoco_treadmill", "mujoco_terrain", "vnc_motor", "dn_direct"],
        help="Output body backend (default: mujoco_treadmill).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: 'auto', 'cpu', or 'cuda'.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=20,
        help="Number of simulation steps to run (default: 20).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=== FlyNet Available Presets ===")
    print(list_presets())
    print()

    # 1) Create a living FlyNet organism in one line
    fly = FlyNet(
        preset=args.preset,
        body=args.body,
        plasticity=True,
        vision_arena="panoramic_240",
        device=args.device,
        step_ms=5,
    )

    # 2) Build a simple visual scene: bright vertical landmark slightly right of center
    frame = np.full((32, 96, 3), 24, dtype=np.uint8)
    frame[:, 56:66, :] = 230

    # 3) Step the organism with multi-modal sensory input + natural sugar reward
    print(
        f"Running {args.steps} steps (preset={args.preset}, body={args.body}, "
        f"step_ms=5 -> {args.steps * 5} ms simulated time)..."
    )
    res = None
    for step_idx in range(args.steps):
        sugar_now = 0.8 if step_idx >= args.steps // 2 else 0.0
        res = fly.step(
            vision=frame,
            odor={"apple_cider_vinegar": 0.8},
            wind_vec=(0.15, 0.0),
            temperature_c=23.0,
            sugar=sugar_now,
        )
        if step_idx in (0, args.steps // 2, args.steps - 1):
            t = res.telemetry
            print(
                f"  step={step_idx:02d} (t={t.sim_time_ms:5.0f} ms) | "
                f"fwd={res.forward:+6.2f} turn={res.turn:+6.2f} esc={res.escape:.2f} "
                f"per={res.motor.proboscis_extension:.2f} | "
                f"spikes={t.total_spikes:5d} kc={t.kc_active_fraction:.3f} "
                f"cx={t.cx_heading_rad:+.2f} rad pam={t.pam_reward_da:.3f}"
            )

    # 4) Dark quiet rest triggers DPM (5-HT) + Orb2 long-term memory consolidation
    print("\nEntering dark quiet rest (0.5 s) for DPM/Orb2 LTM consolidation...")
    fly.rest(seconds=0.5)
    after_rest = fly.step(vision=frame, odor={"apple_cider_vinegar": 0.8})
    t_after = after_rest.telemetry
    print(
        f"Post-rest telemetry | dpm_5ht={t_after.dpm_5ht_level:.3f} "
        f"orb2_ltm={t_after.orb2_ltm_mean:.4f} "
        f"mbon_approach={t_after.mbon_approach_rate_hz:.1f} Hz "
        f"mbon_avoid={t_after.mbon_avoid_rate_hz:.1f} Hz"
    )


if __name__ == "__main__":
    main()
