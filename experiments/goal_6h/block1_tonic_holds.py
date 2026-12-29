"""6-Hour Goal Run — Block 1: Tonic Leg-Holding DN Ensembles & Burst-Sustained Holds.

Investigates the phasic hold adaptation limitation discovered in Phase 2 (`DNg101`/`DNg54`):
  1. Single-DN constant step (baseline from Phase 2)
  2. Synergistic 2-DN and 3-DN unilateral `T1_L` ensembles (`DNg101 + DNg54`, `DNg101 + DNg54 + DNge036`)
  3. Phasic burst-sustained trains (`15 Hz` and `25 Hz` bursts over `300 ms` and `1000 ms` holds)
  4. Baseline-noise-referenced diagnostic threshold (`mu_rest + 4*sigma_rest` from 500 ms rest)
     alongside raw continuous force/angle traces across all 6 legs.

Saves `experiments/results/goal_6h/block1_tonic_holds.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "experiments" / "phase2_motor"))
from switch_fixture import HysteresisSwitch, HysteresisSwitchConfig  # noqa: E402

from flynet.core.malecns_engine import MaleCNSEngine  # noqa: E402
from flynet.data.loader import LEG_NAMES_6  # noqa: E402
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort  # noqa: E402


def _eval_ensemble(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    dn_ids: list[int],
    *,
    target_leg: str = "T1_L",
    hold_ms: int = 500,
    burst_hz: float = 0.0,
    duty: float = 0.5,
    g_stim_nS: float = 40.0,
    rest_ms: int = 300,
    tail_ms: int = 150,
    inject_proprio: bool = True,
) -> dict:
    eng.reset_state()
    body.reset()
    total_ms = rest_ms + hold_ms + tail_ms
    period = int(round(1000.0 / burst_hz)) if burst_hz > 0.0 else 0
    on_w = max(1, int(round(period * duty))) if period > 0 else 0

    f_target = []
    ang_target = []
    f_off = {l: [] for l in LEG_NAMES_6 if l != target_leg}
    for ti in range(total_ms):
        stim = None
        if rest_ms <= ti < rest_ms + hold_ms:
            if period == 0 or ((ti - rest_ms) % period) < on_w:
                stim = dn_ids
        if stim is not None:
            eng.add_external_conductance(stim, g_exc_nS=g_stim_nS)
        sp = eng.step_1ms()
        out = body.step_1ms(sp, engine=eng, inject_proprioception=inject_proprio)
        lp = out.leg_physiology[target_leg]
        f_target.append(float(lp.ti_flex_force_uN))
        ang_target.append(float(math.degrees(lp.ft_angle_rad)))
        for l2 in f_off:
            f_off[l2].append(float(out.leg_physiology[l2].ti_flex_force_uN))

    f_arr = np.asarray(f_target, dtype=np.float64)
    a_arr = np.asarray(ang_target, dtype=np.float64)
    mu_r = float(np.mean(f_arr[rest_ms // 2 : rest_ms]))
    sd_r = float(np.std(f_arr[rest_ms // 2 : rest_ms]))
    a_r = float(np.mean(a_arr[rest_ms // 2 : rest_ms]))

    df = f_arr - mu_r
    da = np.abs(a_arr - a_r)
    hold_seg = df[rest_ms : rest_ms + hold_ms]
    late_seg = df[rest_ms + hold_ms // 2 : rest_ms + hold_ms]
    peak_df = float(np.max(hold_seg))
    mean_hold_df = float(np.mean(hold_seg))
    mean_late_df = float(np.mean(late_seg))
    peak_da = float(np.max(da[rest_ms : rest_ms + hold_ms]))

    # Baseline-noise-referenced threshold (mu_rest + 4*sigma_rest, floor 1.2 uN above mu_rest)
    on_th = max(1.2, 4.0 * sd_r)
    off_th = 0.5 * on_th
    sw = HysteresisSwitch(HysteresisSwitchConfig(on_threshold=on_th, off_threshold=off_th))
    false_pre = 0
    on_hold = 0
    for ti in range(total_ms):
        prev = sw.state
        cur = sw.update(ti, float(df[ti]))
        if ti < rest_ms and cur and not prev:
            false_pre += 1
        if rest_ms <= ti < rest_ms + hold_ms and cur:
            on_hold += 1
    on_after = [t for t in sw.on_times_ms if rest_ms <= t < rest_ms + hold_ms]
    off_after = [t for t in sw.off_times_ms if t >= rest_ms + hold_ms]

    # Off-target force ratio
    off_peaks = {}
    for l2, arr in f_off.items():
        v = np.asarray(arr, dtype=np.float64)
        mu2 = float(np.mean(v[rest_ms // 2 : rest_ms]))
        off_peaks[l2] = round(float(np.max(v[rest_ms : rest_ms + hold_ms] - mu2)), 3)
    max_off = max(off_peaks.values()) if off_peaks else 0.0

    return {
        "dn_ids": dn_ids,
        "target_leg": target_leg,
        "hold_ms": hold_ms,
        "burst_hz": burst_hz,
        "duty": duty,
        "inject_proprio": inject_proprio,
        "rest_mu_uN": round(mu_r, 4),
        "rest_sd_uN": round(sd_r, 4),
        "noise_ref_on_th_uN": round(on_th, 3),
        "peak_df_uN": round(peak_df, 3),
        "mean_hold_df_uN": round(mean_hold_df, 3),
        "mean_late_hold_df_uN": round(mean_late_df, 3),
        "peak_disp_deg": round(peak_da, 3),
        "hold_duty_active": round(float(on_hold / max(1, hold_ms)), 3),
        "false_pre": false_pre,
        "onset_ms": float(on_after[0] - rest_ms) if on_after else None,
        "release_ms": float(off_after[0] - (rest_ms + hold_ms)) if off_after else None,
        "off_target_ratio": round(max_off / max(peak_df, 1e-6), 3) if peak_df > 0.1 else 999.0,
        "off_peaks_uN": off_peaks,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--out", default="experiments/results/goal_6h/block1_tonic_holds.json")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="fast_75k", device=dev)
    body = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_treadmill")

    trace = json.loads((_ROOT / "experiments/results/phase2_motor/connectome_trace.json").read_text(encoding="utf-8"))
    # Known selective T1_L DNs from Phase 2: DNg101=1332, DNg54=2445, DNge036=607
    t1l_ids = {d["cell_type"]: int(d["idx"]) for d in trace["unilateral_leg_dns"]["T1_L"]}
    d101 = t1l_ids.get("DNg101", 1332)
    d54 = t1l_ids.get("DNg54", 2445)
    d36 = t1l_ids.get("DNge036", 607)

    configs = [
        ("DNg101_step_500ms", [d101], 500, 0.0, 1.0, True),
        ("DNg101_burst_15Hz_500ms", [d101], 500, 15.0, 0.45, True),
        ("DNg101_burst_25Hz_500ms", [d101], 500, 25.0, 0.45, True),
        ("DNg101_DNg54_step_500ms", [d101, d54], 500, 0.0, 1.0, True),
        ("DNg101_DNg54_burst_20Hz_500ms", [d101, d54], 500, 20.0, 0.50, True),
        ("DNg101_DNg54_DNge036_burst_20Hz_1000ms", [d101, d54, d36], 1000, 20.0, 0.50, True),
        ("DNg101_DNg54_no_proprio_500ms", [d101, d54], 500, 20.0, 0.50, False),
    ]

    results = {}
    print(f"=== Block 1 Tonic Holds ({args.tag}, device={dev}) ===")
    for name, ids, hold_ms, bhz, duty, prop in configs:
        r = _eval_ensemble(eng, body, ids, hold_ms=hold_ms, burst_hz=bhz, duty=duty, inject_proprio=prop)
        results[name] = r
        print(f"  {name:40s}: peak={r['peak_df_uN']:5.2f}uN late={r['mean_late_hold_df_uN']:+5.2f}uN "
              f"hold={r['hold_duty_active']:.2f} off={r['off_target_ratio']:.2f} false={r['false_pre']} on={r['onset_ms']} rel={r['release_ms']}")

    out_p = _ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    prev[args.tag] = results
    out_p.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"Wrote {out_p} (tag={args.tag})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
