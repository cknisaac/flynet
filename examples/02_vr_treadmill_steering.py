"""Example 02: 240-Degree VR Treadmill Visual Bar Tracking.

Presents a moving high-contrast vertical visual stripe sweeping across a 240-degree
panoramic arena to a 0.820 mg adult male fly tethered over a 3D MuJoCo VR treadmill
ball (`body="mujoco_treadmill"`).

Observes:
  - Visual steering (`res.turn`, `res.forward`) tracking left/center/right targets.
  - Emergent Central Complex `EPG` heading compass (`cx_heading_rad`, `cx_bump_strength`).
  - Live optogenetic/electrophysiological recording of the `EPG` population (`fly.opto.record`).

Usage:
  python examples/02_vr_treadmill_steering.py
  python examples/02_vr_treadmill_steering.py --preset fast_75k
  python examples/02_vr_treadmill_steering.py --preset full_malecns --device cuda
"""
from __future__ import annotations

import argparse
import math
import numpy as np

from flynet import FlyNet


def render_panoramic_bar(
    bar_azimuth_deg: float,
    height: int = 32,
    width: int = 120,
    fov_deg: float = 240.0,
    bar_width_deg: float = 22.0,
) -> np.ndarray:
    """Render a high-contrast vertical stripe inside a 240-deg panoramic RGB frame.

    Azimuth convention: -120 deg = far left, 0 deg = straight ahead, +120 deg = far right.
    """
    frame = np.full((height, width, 3), 210, dtype=np.uint8)  # Bright uniform sky/wall
    # Mild dorsal-ventral luminance gradient for realistic ocellar horizon cues
    sky_grad = np.linspace(235, 185, height, dtype=np.float32)[:, None, None]
    frame[:] = np.clip(sky_grad, 0, 255).astype(np.uint8)

    az = np.linspace(-0.5 * fov_deg, 0.5 * fov_deg, width, dtype=np.float32)
    mask = np.abs(az - bar_azimuth_deg) <= (0.5 * bar_width_deg)
    # Dark vertical landmark (classic Buridan/menotaxis stripe)
    frame[:, mask, :] = 15
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VR treadmill 240-deg visual bar tracking.")
    parser.add_argument(
        "--preset",
        default="lite_6k",
        choices=["lite_6k", "fast_75k", "full_malecns"],
        help="Connectome scale preset (default: lite_6k).",
    )
    parser.add_argument(
        "--body",
        default="mujoco_treadmill",
        choices=["mujoco_treadmill", "mujoco_terrain", "vnc_motor", "dn_direct"],
        help="Body backend (default: mujoco_treadmill).",
    )
    parser.add_argument("--device", default="auto", help="Compute device.")
    parser.add_argument(
        "--steps-per-phase",
        type=int,
        default=25,
        help="Steps per target azimuth phase (default: 25).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    fly = FlyNet(
        preset=args.preset,
        body=args.body,
        vision_arena="panoramic_240",
        plasticity=False,  # Pure innate visuomotor & Central Complex tracking
        device=args.device,
        step_ms=5,
    )

    # Attach a live virtual electrode to the Ellipsoid Body EPG heading compass
    fly.opto.record("compass", "EPG")

    phases = [
        ("Bar LEFT  (-50 deg)", -50.0),
        ("Bar CENTER ( 0 deg)", 0.0),
        ("Bar RIGHT (+50 deg)", +50.0),
    ]

    print(
        f"=== VR Treadmill Steering Demo (preset={args.preset}, body={args.body}) ===\n"
        f"Each phase = {args.steps_per_phase} steps x 5 ms = {args.steps_per_phase * 5} ms\n"
    )

    for label, target_deg in phases:
        turns: list[float] = []
        forwards: list[float] = []
        headings_deg: list[float] = []
        bumps: list[float] = []
        epg_shape = None
        last_pose = {}

        for step_idx in range(args.steps_per_phase):
            # Subtle 5-deg micro-oscillation keeps elementary motion detectors (T4/T5) engaged
            jitter = 5.0 * math.sin(2.0 * math.pi * step_idx / max(1, args.steps_per_phase))
            frame = render_panoramic_bar(target_deg + jitter)
            res = fly.step(vision=frame, wind_vec=(0.05, 0.0))

            turns.append(res.turn)
            forwards.append(res.forward)
            headings_deg.append(math.degrees(res.telemetry.cx_heading_rad))
            bumps.append(res.telemetry.cx_bump_strength)
            last_pose = res.motor.body_pose

            epg_trace = res.telemetry.recorded_traces.get("compass")
            if epg_trace is not None:
                epg_shape = tuple(np.asarray(epg_trace).shape)

        mean_fwd = float(np.mean(forwards))
        mean_turn = float(np.mean(turns))
        mean_hdg = float(np.mean(headings_deg))
        mean_bump = float(np.mean(bumps))
        ball_rot = last_pose.get("ball_rot_rad")
        ball_str = f"ball_rot={np.round(ball_rot, 3)}" if ball_rot is not None else "headless"

        print(
            f"{label} | mean_fwd={mean_fwd:+6.2f} | mean_turn={mean_turn:+6.3f} | "
            f"EPG_heading={mean_hdg:+6.1f} deg (bump={mean_bump:.2f}, trace={epg_shape}) | {ball_str}"
        )

    fly.opto.clear()
    print("\nDone. Try --preset fast_75k or --preset full_malecns for full EM optic lobe tracking.")


if __name__ == "__main__":
    main()
