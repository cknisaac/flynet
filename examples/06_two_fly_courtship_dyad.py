"""Example 06: Closed-Loop Two-Fly *Drosophila* Courtship & Aggression Dyad.

Demonstrates two intact living :class:`~flynet.FlyNet` organisms interacting in
real time inside a shared 3D ethology arena (:class:`~flynet.worlds.FlyArena3D`)
via :class:`~flynet.worlds.TwoFlyDyad`:
  1. **Male–Female Courtship Dyad**:
     - Male sees the female's 3D ellipsoid silhouette (`LC10a`), taps
       non-volatile female `7,11-HD` (`ppk25+`), and sings real phase-continuous
       `250 Hz / 35 ms IPI` pulse song and `160 Hz` sine song.
     - Female hears the near-field `1/r^3` dipole song across her `±45°` aristae
       (`HopfStereoAristaPort` -> `aPN1`/`pC1a`) alongside downwind-advected male
       `cVA` (`Or67d`/`DA1`), elevating female receptivity toward copulation.
  2. **Male–Male Territorial Aggression Dyad**:
     - Mutual volatile `cVA` + contact `7-T` (`ppk23+`) suppresses courtship
       song and drives endogenous Tachykinin (`Tk`) and `aIPg` wing-threat /
       lunge escalation.

Usage:
  python examples/06_two_fly_courtship_dyad.py
  python examples/06_two_fly_courtship_dyad.py --mode courtship --duration-s 2.5
  python examples/06_two_fly_courtship_dyad.py --mode aggression --preset fast_75k
  python examples/06_two_fly_courtship_dyad.py --body vnc_motor
"""
from __future__ import annotations

import argparse
import math
import time

from flynet import FlyNet
from flynet.worlds import (
    Arena3DConfig,
    DyadConfig,
    FlyArena3D,
    FoodPatch,
    TwoFlyDyad,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Closed-loop two-fly Drosophila courtship vs aggression dyad demo."
    )
    parser.add_argument(
        "--preset",
        default="lite_6k",
        choices=["lite_6k", "fast_75k", "full_malecns"],
        help="Connectome scale preset (default: lite_6k).",
    )
    parser.add_argument(
        "--mode",
        default="both",
        choices=["both", "courtship", "aggression"],
        help="Dyad scenario to run (default: both).",
    )
    parser.add_argument(
        "--body",
        default="dn_direct",
        choices=["dn_direct", "vnc_motor", "mujoco_treadmill", "mujoco_terrain"],
        help="Motor embodiment adapter (default: dn_direct).",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.055,
        help="Simulation duration per dyad in seconds (default: 0.055 for fast <15s demo; use 2.5 for full bout).",
    )
    parser.add_argument(
        "--step-ms",
        type=int,
        default=5,
        help="Closed-loop step interval in ms (default: 5).",
    )
    parser.add_argument(
        "--init-distance-mm",
        type=float,
        default=3.0,
        help="Initial separation between Fly A and Fly B in mm (default: 3.0).",
    )
    parser.add_argument("--device", default="auto", help="Compute device ('auto', 'cpu', or 'cuda').")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    return parser.parse_args()


def run_dyad_scenario(
    *,
    fly_a: FlyNet,
    fly_b: FlyNet,
    label: str,
    sex_a: str,
    sex_b: str,
    duration_s: float,
    step_ms: int,
    init_distance_mm: float,
    seed: int,
) -> dict[str, float | str | bool]:
    """Run one closed-loop dyad episode inside a 20 mm circular arena with yeast/vinegar food patch."""
    t0 = time.perf_counter()
    fly_a.reset()
    fly_b.reset()

    # For short interactive demos (< 0.8 s), initialize both dyads at mature socially active baseline
    # so the Male-Female vs Male-Male bifurcation unfolds immediately within ~140 ms.
    if duration_s < 0.8 and fly_a.peptides is not None:
        if sex_a == "male" and sex_b == "female":
            fly_a.peptides.p1_courtship_state.fill_(0.50)
        elif sex_a == "male" and sex_b == "male":
            fly_a.peptides.p1_aggression_state.fill_(0.35)
            fly_a.peptides.infuse_peptide("Tk", 0.35)

    arena = FlyArena3D(
        Arena3DConfig(
            radius_mm=20.0,
            wind_vec_mps=(0.10, 0.0, 0.0),
            enable_3d_flight=False,  # Covered shallow Drosophila courtship/aggression chamber
            dt_ms=float(step_ms),
            seed=seed,
        ),
        food_patches=[
            FoodPatch(
                pos_mm=(0.0, 8.0, 0.0),
                radius_mm=4.5,
                odor={"apple_cider_vinegar": 0.9, "4_ethylguaiacol": 0.4},
                sucrose=0.85,
                hardness=0.20,
                humidity_boost=0.20,
                name="yeast_vinegar_patch",
            )
        ],
    )
    dyad = TwoFlyDyad(
        fly_a,
        fly_b,
        arena=arena,
        config=DyadConfig(
            init_distance_mm=init_distance_mm,
            init_angle_a_rad=0.0,
            init_angle_b_rad=math.pi,
            seed=seed,
        ),
        sex_a=sex_a,  # type: ignore[arg-type]
        sex_b=sex_b,  # type: ignore[arg-type]
    )

    n_steps = max(1, int(round((duration_s * 1000.0) / max(1, step_ms))))
    report_ms = 250.0 if duration_s >= 0.8 else 15.0
    report_every = max(1, int(round(report_ms / max(1, step_ms))))

    print(
        f"\n=== {label} ({sex_a.upper()} vs {sex_b.upper()} | preset={fly_a.preset}, "
        f"body={fly_a.body}, d0={init_distance_mm:.1f} mm, T={duration_s:.2f} s) ===",
        flush=True,
    )
    print(
        "  t_ms | dist_mm | brg_deg | mode_A          / mode_B     | song_dB | "
        "cVA_B / 7,11HD_A / 7T_A | fem_rec | cop",
        flush=True,
    )
    print("-" * 106, flush=True)

    max_song_db = 20.0
    max_pulse_drive = 0.0
    max_fem_rec = 0.0
    modes_a: set[str] = set()
    cop_ever = False

    for i in range(n_steps):
        res = dyad.step(step_ms=step_ms)
        modes_a.add(res.a_social_mode)
        max_song_db = max(max_song_db, res.acoustic_db_at_b)
        max_fem_rec = max(max_fem_rec, res.female_receptivity)
        cop_ever = cop_ever or res.copulation_accepted
        if fly_a.peptides is not None:
            max_pulse_drive = max(max_pulse_drive, fly_a.peptides.song_pulse_drive)

        if ((i + 1) % report_every == 0) or (i == 0) or (i + 1 == n_steps):
            print(
                f"{res.sim_time_ms:6.0f} | {res.distance_mm:7.2f} | "
                f"{math.degrees(res.bearing_a_to_b_rad):+7.1f} | "
                f"{res.a_social_mode:<15s} / {res.b_social_mode:<10s} | "
                f"{res.acoustic_db_at_b:7.1f} | "
                f"{res.cva_at_b:5.2f} / {res.chc_7_11_hd_at_a:8.2f} / {res.chc_7_t_at_a:4.2f} | "
                f"{res.female_receptivity:7.3f} | {'YES' if res.copulation_accepted else 'no '}",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    pep_a = fly_a.peptides
    p1_crt = float(pep_a.p1_courtship_state[0].item()) if pep_a is not None else 0.0
    p1_agg = float(pep_a.p1_aggression_state[0].item()) if pep_a is not None else 0.0
    tk_occ = float(pep_a.receptor_occupancies().get("Tk", 0.0)) if pep_a is not None else 0.0
    print(
        f"Summary [{label}]: wall={wall_s:.2f} s | P1_court={p1_crt:.3f}, P1_agg={p1_agg:.3f}, "
        f"Tk_occ={tk_occ:.3f} | max_pulse={max_pulse_drive:.3f}, max_dB={max_song_db:.1f} | "
        f"max_fem_rec={max_fem_rec:.3f} | copulated={cop_ever} | modes_A={sorted(modes_a)}",
        flush=True,
    )
    return {
        "label": label,
        "p1_courtship": p1_crt,
        "p1_aggression": p1_agg,
        "tk_occ": tk_occ,
        "max_pulse_drive": max_pulse_drive,
        "max_song_db": max_song_db,
        "max_fem_rec": max_fem_rec,
        "copulated": cop_ever,
    }


def main() -> None:
    t_total = time.perf_counter()
    args = parse_args()
    eff_device = "cpu" if (args.device == "auto" and args.preset == "lite_6k") else args.device

    # Keep full intact CNS, 32 neuropeptides, viscera, vision, ocelli, audition & olfaction live;
    # skip plasticity/sleep/3D-dendrite overhead in fast headless social demo.
    common_kw = dict(
        preset=args.preset,
        body=args.body,
        device=eff_device,
        step_ms=args.step_ms,
        plasticity=False,
        enable_5zone_mb=False,
        enable_pan_cns_plasticity=False,
        enable_glia_sleep=False,
        enable_3d_dendrites=False,
    )
    fly_a = FlyNet(seed=args.seed, **common_kw)
    fly_b = FlyNet(seed=args.seed + 1000, **common_kw)

    modes = ("courtship", "aggression") if args.mode == "both" else (args.mode,)
    for m in modes:
        if m == "courtship":
            run_dyad_scenario(
                fly_a=fly_a,
                fly_b=fly_b,
                label="Male-Female Courtship Dyad",
                sex_a="male",
                sex_b="female",
                duration_s=args.duration_s,
                step_ms=args.step_ms,
                init_distance_mm=args.init_distance_mm,
                seed=args.seed,
            )
        else:
            run_dyad_scenario(
                fly_a=fly_a,
                fly_b=fly_b,
                label="Male-Male Aggression Dyad",
                sex_a="male",
                sex_b="male",
                duration_s=args.duration_s,
                step_ms=args.step_ms,
                init_distance_mm=args.init_distance_mm,
                seed=args.seed + 7,
            )
    print(f"\nCompleted in {time.perf_counter() - t_total:.2f} s.", flush=True)


if __name__ == "__main__":
    main()
