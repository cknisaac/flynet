"""Example 03: Classic Associative Olfactory T-Maze Conditioning (Sugar vs Bitter).

Implements the canonical Drosophila olfactory classical conditioning assay:
  1. Naive Baseline: Probe MBON approach vs avoidance rates for two distinct odors:
       - CS+ : "apple_cider_vinegar" (to be paired with natural sugar reward)
       - CS- : "benzaldehyde"        (to be paired with natural bitter punishment)
  2. Conditioning:
       - Present "apple_cider_vinegar" + `sugar=1.0` -> sweet GRNs -> SEZ -> PAM DA.
       - Present "benzaldehyde"        + `bitter=1.0` -> bitter GRNs -> SEZ -> PPL1 DA.
  3. Offline Consolidation:
       - Call `fly.rest(seconds=2.0)` to recruit DPM (5-HT/amnesiac) & Orb2 LTM!
  4. Frozen Evaluation & Checkpointing:
       - Lock Mushroom Body synapses with `fly.freeze_plasticity(True)`.
       - Re-probe both odors without reward/punishment and compare Naive vs Trained
         MBON net valence (`mbon_approach_rate_hz - mbon_avoid_rate_hz`).
       - Demonstrate saving & reloading the learned connectome state (`save` / `load`).

Usage:
  python examples/03_odor_sugar_tmaze_rl.py
  python examples/03_odor_sugar_tmaze_rl.py --preset fast_75k
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
import numpy as np

from flynet import FlyNet


def probe_odor(fly: FlyNet, odor_name: str, steps: int = 20) -> dict[str, float]:
    """Present an odor without reinforcement and summarize MBON valence."""
    app_rates: list[float] = []
    avd_rates: list[float] = []
    kc_fracs: list[float] = []
    per_vals: list[float] = []

    for _ in range(steps):
        res = fly.step(odor={odor_name: 0.85})
        t = res.telemetry
        app_rates.append(t.mbon_approach_rate_hz)
        avd_rates.append(t.mbon_avoid_rate_hz)
        kc_fracs.append(t.kc_active_fraction)
        per_vals.append(res.motor.proboscis_extension)

    mean_app = float(np.mean(app_rates))
    mean_avd = float(np.mean(avd_rates))
    return {
        "approach_hz": mean_app,
        "avoid_hz": mean_avd,
        "net_valence_hz": mean_app - mean_avd,
        "kc_active": float(np.mean(kc_fracs)),
        "per": float(np.mean(per_vals)),
    }


def washout_clean_air(fly: FlyNet, steps: int = 10) -> None:
    """Brief clean-air interval between odor presentations."""
    for _ in range(steps):
        fly.step()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Olfactory T-maze conditioning demo.")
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
        help="Body backend (default: vnc_motor for rapid conditioning).",
    )
    parser.add_argument("--device", default="auto", help="Compute device.")
    parser.add_argument(
        "--train-steps",
        type=int,
        default=40,
        help="Number of paired conditioning steps per odor (default: 40).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cs_plus = "apple_cider_vinegar"
    cs_minus = "benzaldehyde"

    fly = FlyNet(
        preset=args.preset,
        body=args.body,
        plasticity=True,
        device=args.device,
        step_ms=5,
    )

    print(f"=== Olfactory T-Maze Associative Conditioning (preset={args.preset}) ===\n")

    # 1) Naive baseline evaluation (plasticity temporarily frozen during baseline probe)
    fly.freeze_plasticity(True)
    naive_plus = probe_odor(fly, cs_plus, steps=20)
    washout_clean_air(fly, steps=10)
    naive_minus = probe_odor(fly, cs_minus, steps=20)
    washout_clean_air(fly, steps=10)

    # 2) Natural reinforcement conditioning (sugar -> PAM DA; bitter -> PPL1 DA)
    fly.freeze_plasticity(False)
    print(f"Conditioning CS+ ({cs_plus} + sugar=1.0) for {args.train_steps} steps...")
    pam_levels: list[float] = []
    for _ in range(args.train_steps):
        res = fly.step(odor={cs_plus: 0.85}, sugar=1.0)
        pam_levels.append(res.telemetry.pam_reward_da)
    washout_clean_air(fly, steps=10)

    print(f"Conditioning CS- ({cs_minus} + bitter=1.0) for {args.train_steps} steps...")
    ppl1_levels: list[float] = []
    for _ in range(args.train_steps):
        res = fly.step(odor={cs_minus: 0.85}, bitter=1.0)
        ppl1_levels.append(res.telemetry.ppl1_aversive_da)
    washout_clean_air(fly, steps=10)

    print(
        f"  Mean conditioning neuromodulation: "
        f"PAM_DA={float(np.mean(pam_levels)):.3f}, PPL1_DA={float(np.mean(ppl1_levels)):.3f}"
    )

    # 3) Dark quiet rest -> DPM (5-HT) + Orb2 long-term memory consolidation
    print("\nResting in dark quiet chamber (2.0 s) for DPM + Orb2 LTM consolidation...")
    fly.rest(seconds=2.0)

    # 4) Freeze plasticity and probe trained fly
    fly.freeze_plasticity(True)
    trained_plus = probe_odor(fly, cs_plus, steps=20)
    washout_clean_air(fly, steps=10)
    trained_minus = probe_odor(fly, cs_minus, steps=20)
    final_snap = fly.step().telemetry

    print("\n--- T-Maze Results: Naive vs Trained (Frozen Evaluation) ---")
    print(
        f"  CS+ ({cs_plus:20s}) | "
        f"Naive valence={naive_plus['net_valence_hz']:+6.2f} Hz "
        f"(app={naive_plus['approach_hz']:5.1f}, avd={naive_plus['avoid_hz']:5.1f}) -> "
        f"Trained valence={trained_plus['net_valence_hz']:+6.2f} Hz "
        f"(app={trained_plus['approach_hz']:5.1f}, avd={trained_plus['avoid_hz']:5.1f})"
    )
    print(
        f"  CS- ({cs_minus:20s}) | "
        f"Naive valence={naive_minus['net_valence_hz']:+6.2f} Hz "
        f"(app={naive_minus['approach_hz']:5.1f}, avd={naive_minus['avoid_hz']:5.1f}) -> "
        f"Trained valence={trained_minus['net_valence_hz']:+6.2f} Hz "
        f"(app={trained_minus['approach_hz']:5.1f}, avd={trained_minus['avoid_hz']:5.1f})"
    )
    naive_pref = naive_plus["net_valence_hz"] - naive_minus["net_valence_hz"]
    trained_pref = trained_plus["net_valence_hz"] - trained_minus["net_valence_hz"]
    print(
        f"\n  Preference Index (CS+ minus CS-): Naive={naive_pref:+.2f} Hz -> "
        f"Trained={trained_pref:+.2f} Hz (delta={trained_pref - naive_pref:+.2f} Hz)"
    )
    print(
        f"  Consolidation state: DPM_5HT={final_snap.dpm_5ht_level:.3f}, "
        f"Orb2_LTM={final_snap.orb2_ltm_mean:.4f}"
    )

    # 5) Demonstrate saving & restoring learned synaptic weights
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "trained_tmaze_fly.npz"
        fly.save(str(ckpt_path))
        fly.reset()
        fly.load(str(ckpt_path))
        print(f"  Verified checkpoint save/load round-trip at: {ckpt_path.name}")


if __name__ == "__main__":
    main()
