"""Example 04: Stereo Drosophila Courtship Pulse Song (167 Hz, 35 ms IPI).

Synthesizes a biologically realistic Drosophila melanogaster courtship pulse song
(167 Hz sinusoidal carrier, 35 ms inter-pulse interval, 16 kHz stereo audio) and
presents it sequentially from the LEFT side, SILENCE, and RIGHT side.

Signal path inside MaleCNS v1.0:
  Stereo audio (16 kHz)
    -> Left/Right active Hopf-oscillator arista mechanics
    -> Johnston's Organ mechanosensors (JO-A / JO-B)
    -> aPN1 -> vPN1 -> pC1 -> vPR6 / dPR1 / pIP10 (fru/dsx network)
    -> Oriented turning (`res.turn`) & unilateral wing extension (`wing_left`, `wing_right`)

Usage:
  python examples/04_courtship_song_audio.py
  python examples/04_courtship_song_audio.py --preset fast_75k
"""
from __future__ import annotations

import argparse
import numpy as np

from flynet import FlyNet


def synthesize_pulse_song(
    duration_s: float,
    sample_rate_hz: int = 16000,
    carrier_hz: float = 167.0,
    ipi_ms: float = 35.0,
    pulse_sigma_ms: float = 4.5,
    left_gain: float = 1.0,
    right_gain: float = 1.0,
    amplitude: float = 0.85,
) -> np.ndarray:
    """Generate a stereo (N, 2) float32 Drosophila courtship pulse train."""
    n_samples = int(round(duration_s * sample_rate_hz))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate_hz)

    # Periodic Gaussian pulse envelope at `ipi_ms` (35 ms is canonical D. melanogaster IPI)
    ipi_s = ipi_ms * 1e-3
    sigma_s = pulse_sigma_ms * 1e-3
    phase_s = np.mod(t + 0.5 * ipi_s, ipi_s) - 0.5 * ipi_s
    envelope = np.exp(-0.5 * (phase_s / sigma_s) ** 2).astype(np.float32)

    carrier = np.sin(2.0 * np.pi * carrier_hz * t).astype(np.float32)
    mono = amplitude * envelope * carrier

    stereo = np.stack([left_gain * mono, right_gain * mono], axis=-1).astype(np.float32)
    return stereo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stereo 167 Hz / 35 ms IPI courtship song demo.")
    parser.add_argument(
        "--preset",
        default="lite_6k",
        choices=["lite_6k", "fast_75k", "full_malecns"],
        help="Connectome scale preset (default: lite_6k).",
    )
    parser.add_argument(
        "--body",
        default="vnc_motor",
        choices=["mujoco_treadmill", "mujoco_terrain", "vnc_motor", "dn_direct"],
        help="Body backend (default: vnc_motor).",
    )
    parser.add_argument("--device", default="auto", help="Compute device.")
    parser.add_argument(
        "--phase-ms",
        type=int,
        default=210,
        help="Duration of each stimulus phase in ms (default: 210 ms = 6 pulses @ 35 ms IPI).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sr = 16000
    step_ms = 5
    chunk_len = int(sr * (step_ms * 1e-3))  # 80 samples per 5 ms step
    n_steps = max(1, args.phase_ms // step_ms)

    fly = FlyNet(
        preset=args.preset,
        body=args.body,
        plasticity=False,
        device=args.device,
        step_ms=step_ms,
    )

    # Record key auditory & courtship command populations
    fly.opto.record("aPN1", "aPN1")
    fly.opto.record("pC1", "pC1")
    fly.opto.record("pIP10", "pIP10")

    duration_s = (n_steps * step_ms) * 1e-3
    conditions = [
        ("LEFT  167 Hz / 35 ms IPI", synthesize_pulse_song(duration_s, sr, left_gain=1.0, right_gain=0.15)),
        ("QUIET silence baseline  ", np.zeros((n_steps * chunk_len, 2), dtype=np.float32)),
        ("RIGHT 167 Hz / 35 ms IPI", synthesize_pulse_song(duration_s, sr, left_gain=0.15, right_gain=1.0)),
    ]

    print(
        f"=== Stereo Courtship Song Demo (preset={args.preset}, body={args.body}) ===\n"
        f"Carrier=167 Hz | IPI=35 ms | Sample rate={sr} Hz | Phase={args.phase_ms} ms ({n_steps} steps)\n"
    )

    for label, stereo_wave in conditions:
        turns: list[float] = []
        wing_l: list[float] = []
        wing_r: list[float] = []
        apn1_act: list[float] = []
        pc1_act: list[float] = []
        pip10_act: list[float] = []

        for idx in range(n_steps):
            chunk = stereo_wave[idx * chunk_len : (idx + 1) * chunk_len]
            res = fly.step(audio=chunk)

            turns.append(res.turn)
            wing_l.append(res.motor.wing_left)
            wing_r.append(res.motor.wing_right)

            traces = res.telemetry.recorded_traces
            if "aPN1" in traces:
                apn1_act.append(float(np.mean(np.abs(traces["aPN1"]))))
            if "pC1" in traces:
                pc1_act.append(float(np.mean(np.abs(traces["pC1"]))))
            if "pIP10" in traces:
                pip10_act.append(float(np.mean(np.abs(traces["pIP10"]))))

        apn1_str = f"{float(np.mean(apn1_act)):.3f}" if apn1_act else "n/a"
        pc1_str = f"{float(np.mean(pc1_act)):.3f}" if pc1_act else "n/a"
        pip10_str = f"{float(np.mean(pip10_act)):.3f}" if pip10_act else "n/a"

        print(
            f"{label} | turn={float(np.mean(turns)):+6.3f} | "
            f"wing_L={float(np.mean(wing_l)):.3f} wing_R={float(np.mean(wing_r)):.3f} | "
            f"aPN1={apn1_str} pC1={pc1_str} pIP10={pip10_str}"
        )

    fly.opto.clear()


if __name__ == "__main__":
    main()
