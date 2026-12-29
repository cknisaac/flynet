"""6-Hour Goal Run — Block 2: Full-Scale Visuomotor Learning (`fast_75k` & `full_malecns`).

Scales Phase 4's visuomotor operant conditioning from `lite_6k` to:
  - `fast_75k` (71,111 neurons, N=5 `individual_seed` flies, 60-trial spaced `fly.sleep()` vs
    massed Orb2 + Circuit 6 consolidation, Tasks 1/2/5/6/7/8/9 + negative/ablation controls)
  - `full_malecns` (164,587 neurons, native R1-R8 retina, N=3 seeds, core acquisition,
    retention, reversal & controls + CUDA VRAM telemetry)

Optional `--with-site3` flag also runs a head-to-head comparison against `Circuit 7`
(toggleable `MBON/PFL -> LAL/SMP -> DN` 3-factor neuromodulatory plasticity, if enabled).

Strictly game-independent. Zero external readouts, backprop, target limbs, desired timing,
or explicit RPE signals.

Saves `experiments/results/goal_6h/block2_learning.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from flynet import FlyNet

_ROOT = Path(__file__).resolve().parent.parent.parent


def _stats(xs: list[float]) -> dict[str, float]:
    arr = np.asarray(xs, dtype=np.float64)
    n = len(arr)
    mu = float(np.mean(arr)) if n > 0 else 0.0
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    d = mu / sd if sd > 1e-12 else (99.0 if abs(mu) > 1e-12 else 0.0)
    return {
        "n": n,
        "mean": round(mu, 6),
        "std": round(sd, 6),
        "ci95_lo": round(mu - ci95, 6),
        "ci95_hi": round(mu + ci95, 6),
        "cohen_d_vs_zero": round(d, 3),
    }


def _cohen_d(a: list[float], b: list[float]) -> float:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if aa.size < 2 or bb.size < 2:
        return 0.0
    vp = 0.5 * (np.var(aa, ddof=1) + np.var(bb, ddof=1))
    if vp < 1e-18:
        return 0.0
    return round(float((np.mean(aa) - np.mean(bb)) / math.sqrt(vp)), 3)


def _vis_frame(side: str, *, shifted: bool = False, contrast: int = 235) -> np.ndarray:
    f = np.full((32, 64, 3), 16, dtype=np.uint8)
    if side == "left":
        x0 = 10 if shifted else 6
        f[:, x0 : x0 + 12, 1] = contrast
    elif side == "right":
        x0 = 42 if shifted else 46
        f[:, x0 : x0 + 12, 1] = contrast
    return f


def _make_fly(
    preset: str,
    ind_seed: int,
    *,
    device: str = "cuda",
    enable_site3: bool = False,
) -> FlyNet:
    fly = FlyNet(
        preset=preset,
        body="vnc_motor",
        device=device,
        seed=200 + ind_seed,
        individual_seed=ind_seed,
        step_ms=5,
        plasticity=True,
    )
    if enable_site3 and fly.pan_plasticity is not None and hasattr(fly.pan_plasticity, "enable_lal_dn_plasticity"):
        fly.pan_plasticity.enable_lal_dn_plasticity = True
    return fly


def _probe_t1(fly: FlyNet, side: str, *, n_steps: int = 6, shifted: bool = False) -> tuple[float, float]:
    fl, fr = [], []
    frm = _vis_frame(side, shifted=shifted)
    for _ in range(n_steps):
        r = fly.step(step_ms=5, vision=frm)
        fl.append(float(r.motor.leg_physiology["T1_L"].ti_flex_force_uN))
        fr.append(float(r.motor.leg_physiology["T1_R"].ti_flex_force_uN))
    return float(np.mean(fl)), float(np.mean(fr))


def _kc_vis_rate(fly: FlyNet, kc_vis_idx: np.ndarray, frm: np.ndarray, n_steps: int = 12) -> float:
    if len(kc_vis_idx) == 0:
        return 0.0
    tot = 0.0
    for _ in range(n_steps):
        fly.step(step_ms=5, vision=frm)
        sp = fly.engine.last_spikes
        if isinstance(sp, torch.Tensor):
            tot += float(sp.index_select(0, torch.as_tensor(kc_vis_idx, device=sp.device)).sum().item())
        else:
            tot += float(np.asarray(sp)[kc_vis_idx].sum())
    return tot / (len(kc_vis_idx) * (n_steps * 0.005))


def _run_preset_suite(
    preset: str,
    seeds: list[int],
    *,
    device: str,
    n_trials: int,
    do_spaced_vs_massed: bool,
    enable_site3: bool = False,
) -> dict:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    mb_dw_intact, mb_dw_dis, mb_dw_3iy, mb_dw_foxp = [], [], [], []
    op_dvth_intact, op_dvth_dis, op_dvth_3iy, op_dvth_foxp = [], [], [], []
    s3_dm_intact = []
    kc_vis_hz_list = []

    spaced_ret, massed_ret = [], []
    t2_gain, t2_yoked, t5_disc, t6_rev, t7_ret, t8_gen, t9_indep = [], [], [], [], [], [], []

    for si, sd in enumerate(seeds):
        print(f"  [{preset}, site3={enable_site3}] seed {sd} ({si+1}/{len(seeds)})...")
        # --- Controls (MB/op/site3 double/triple dissociation) ---
        for cond in ("intact", "disabled", "3iy", "foxp_ko"):
            fly = _make_fly(preset, sd, device=device, enable_site3=enable_site3)
            pp = fly.pan_plasticity
            mb = fly.mb
            w0 = mb.edge_w.detach().clone()
            ov0 = pp.op_vth_offset.detach().clone()
            s3_0 = pp.lal_mult.detach().clone() if (hasattr(pp, "lal_mult") and pp.lal_mult.numel() > 0) else None

            if cond == "disabled":
                fly.freeze_plasticity(True)
                pp.enable_operant_vnc = False
                if hasattr(pp, "enable_lal_dn_plasticity"):
                    pp.enable_lal_dn_plasticity = False
            elif cond == "3iy":
                fly.apply_drug("3-iy", 5000.0)
            elif cond == "foxp_ko":
                pp.foxp_knockout = True

            # Visual KC recruitment probe on intact seed 0
            if cond == "intact" and si == 0:
                ct = np.asarray(fly.engine.tables_np["cell_types"]).astype(str)
                kc_vis = np.where(np.array([s.startswith(("KCg-d", "KCab-p")) for s in ct], dtype=bool))[0]
                kc_vis_hz_list.append(round(_kc_vis_rate(fly, kc_vis, _vis_frame("left")), 4))

            # Conditioning: visual cue + sugar US
            for k in range(20):
                sug = 1.0 if 4 <= k < 16 else 0.0
                fly.step(step_ms=5, vision=_vis_frame("left"), sugar=sug)

            dw = float((mb.edge_w - w0).abs().mean().item())
            dvth = float((pp.op_vth_offset - ov0).abs().max().item())
            if cond == "intact":
                mb_dw_intact.append(dw)
                op_dvth_intact.append(dvth)
                if s3_0 is not None:
                    s3_dm_intact.append(float((pp.lal_mult - s3_0).abs().mean().item()))
            elif cond == "disabled":
                mb_dw_dis.append(dw)
                op_dvth_dis.append(dvth)
            elif cond == "3iy":
                mb_dw_3iy.append(dw)
                op_dvth_3iy.append(dvth)
            elif cond == "foxp_ko":
                mb_dw_foxp.append(dw)
                op_dvth_foxp.append(dvth)

        # --- Spaced (`fly.sleep()` consolidation) vs Massed training ---
        if do_spaced_vs_massed:
            f_sp = _make_fly(preset, sd, device=device, enable_site3=enable_site3)
            f_ms = _make_fly(preset, sd, device=device, enable_site3=enable_site3)
            l0_sp, _ = _probe_t1(f_sp, "left")
            l0_ms, _ = _probe_t1(f_ms, "left")

            n_blk = 3
            per_blk = max(6, n_trials // n_blk)
            us_log = []
            for b in range(n_blk):
                for _ in range(per_blk):
                    rl = f_sp.step(step_ms=5, vision=_vis_frame("left"))
                    rew = 1.0 if rl.motor.leg_physiology["T1_L"].ti_flex_force_uN >= l0_sp else 0.0
                    us_log.append(rew)
                    if rew > 0.0:
                        f_sp.step(step_ms=5, vision=_vis_frame("left"), sugar=1.0)
                if b < n_blk - 1:
                    f_sp.sleep(seconds=0.35)

            for k in range(n_blk * per_blk):
                rl = f_ms.step(step_ms=5, vision=_vis_frame("left"))
                if rl.motor.leg_physiology["T1_L"].ti_flex_force_uN >= l0_ms:
                    f_ms.step(step_ms=5, vision=_vis_frame("left"), sugar=1.0)

            # Retention after blank rest
            f_sp.rest(seconds=0.10)
            f_ms.rest(seconds=0.10)
            lsp, _ = _probe_t1(f_sp, "left")
            lms, _ = _probe_t1(f_ms, "left")
            spaced_ret.append(lsp - l0_sp)
            massed_ret.append(lms - l0_ms)
            t2_gain.append(lsp - l0_sp)
            t7_ret.append(lsp - l0_sp)

            # Task 8 Generalization (shifted cue)
            lgen, _ = _probe_t1(f_sp, "left", shifted=True)
            t8_gen.append(lgen - l0_sp)

            # Task 6 Reversal
            pre_rev = float(f_sp.step(step_ms=5, vision=_vis_frame("left")).motor.leg_physiology["T1_L"].ti_flex_force_uN)
            for _ in range(max(12, n_trials // 3)):
                f_sp.step(step_ms=5, vision=_vis_frame("left"), bitter=1.0)
                f_sp.step(step_ms=5, vision=_vis_frame("right"), sugar=1.0)
            post_rev = float(f_sp.step(step_ms=5, vision=_vis_frame("left")).motor.leg_physiology["T1_L"].ti_flex_force_uN)
            t6_rev.append(pre_rev - post_rev)

            # Yoked Task 2
            fy = _make_fly(preset, sd, device=device, enable_site3=enable_site3)
            ly0, _ = _probe_t1(fy, "left")
            for k in range(len(us_log)):
                fy.step(step_ms=5, vision=_vis_frame("left"))
                if us_log[k] > 0.0:
                    fy.step(step_ms=5, vision=None, sugar=1.0)
            ly_post, _ = _probe_t1(fy, "left")
            t2_yoked.append(ly_post - ly0)

            # Task 5: Two-stimulus -> two-different-legs (Cue L -> T1_L, Cue R -> T1_R)
            f5 = _make_fly(preset, sd, device=device, enable_site3=enable_site3)
            for _ in range(max(15, n_trials // 2)):
                rl = f5.step(step_ms=5, vision=_vis_frame("left"))
                if rl.motor.leg_physiology["T1_L"].ti_flex_force_uN >= rl.motor.leg_physiology["T1_R"].ti_flex_force_uN:
                    f5.step(step_ms=5, vision=_vis_frame("left"), sugar=1.0)
                rr = f5.step(step_ms=5, vision=_vis_frame("right"))
                if rr.motor.leg_physiology["T1_R"].ti_flex_force_uN >= rr.motor.leg_physiology["T1_L"].ti_flex_force_uN:
                    f5.step(step_ms=5, vision=_vis_frame("right"), sugar=1.0)
            al, ar = _probe_t1(f5, "left")
            bl, br = _probe_t1(f5, "right")
            t5_disc.append(0.5 * ((al - ar) + (br - bl)))

            # Task 9: Independent alternating timing
            t9_0, _ = _probe_t1(f5, "left")
            for k in range(16):
                f5.step(step_ms=5, vision=_vis_frame("left" if k % 2 == 0 else "right"), sugar=1.0)
            t9_1, _ = _probe_t1(f5, "left")
            t9_indep.append(t9_1 - t9_0)
        else:
            # Core full_malecns acquisition + retention + reversal
            f_fm = _make_fly(preset, sd, device=device, enable_site3=enable_site3)
            l0, _ = _probe_t1(f_fm, "left", n_steps=4)
            for _ in range(n_trials):
                rl = f_fm.step(step_ms=5, vision=_vis_frame("left"))
                if rl.motor.leg_physiology["T1_L"].ti_flex_force_uN >= l0:
                    f_fm.step(step_ms=5, vision=_vis_frame("left"), sugar=1.0)
            lp, _ = _probe_t1(f_fm, "left", n_steps=4)
            t2_gain.append(lp - l0)
            f_fm.rest(seconds=0.05)
            lr, _ = _probe_t1(f_fm, "left", n_steps=4)
            t7_ret.append(lr - l0)
            for _ in range(10):
                f_fm.step(step_ms=5, vision=_vis_frame("left"), bitter=1.0)
                f_fm.step(step_ms=5, vision=_vis_frame("right"), sugar=1.0)
            lrev, _ = _probe_t1(f_fm, "left", n_steps=4)
            t6_rev.append(lr - lrev)

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    out = {
        "preset": preset,
        "enable_site3": enable_site3,
        "seeds": seeds,
        "n_trials": n_trials,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": peak_vram_mb,
        "kc_vis_rate_hz_seed0": kc_vis_hz_list[0] if kc_vis_hz_list else 0.0,
        "mb_dw": {
            "intact": _stats(mb_dw_intact),
            "disabled": _stats(mb_dw_dis),
            "3iy": _stats(mb_dw_3iy),
            "foxp_ko": _stats(mb_dw_foxp),
        },
        "op_dvth_mv": {
            "intact": _stats(op_dvth_intact),
            "disabled": _stats(op_dvth_dis),
            "3iy": _stats(op_dvth_3iy),
            "foxp_ko": _stats(op_dvth_foxp),
        },
        "Task2_acquisition_uN": _stats(t2_gain),
        "Task6_reversal_delta_uN": _stats(t6_rev),
        "Task7_retention_delta_uN": _stats(t7_ret),
    }
    if s3_dm_intact:
        out["site3_lal_dn_mean_abs_dm"] = _stats(s3_dm_intact)
    if do_spaced_vs_massed:
        out["spaced_retention_uN"] = _stats(spaced_ret)
        out["massed_retention_uN"] = _stats(massed_ret)
        out["spaced_vs_massed_cohen_d"] = _cohen_d(spaced_ret, massed_ret)
        out["Task2_yoked_uN"] = _stats(t2_yoked)
        out["Task2_vs_yoked_cohen_d"] = _cohen_d(t2_gain, t2_yoked)
        out["Task5_two_stim_two_leg_uN"] = _stats(t5_disc)
        out["Task8_generalization_uN"] = _stats(t8_gen)
        out["Task9_independent_timing_uN"] = _stats(t9_indep)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-full", action="store_true", help="Also run full_malecns (N=3)")
    ap.add_argument("--with-site3", action="store_true", help="Also compare Site 3 (LAL/DN) on fast_75k")
    ap.add_argument("--only-site3", action="store_true", help="Run only Site 3 (LAL/DN) on fast_75k")
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--n-trials", type=int, default=54)
    ap.add_argument("--tag", default="strict_mb_vnc")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    all_seeds = [11, 23, 37, 53, 71, 89, 101, 127, 137, 151]
    seeds_75 = all_seeds[: args.n_seeds]
    print(f"=== Block 2 Full-Scale Learning ({args.tag}, device={dev}) ===")

    res: dict = {}
    if not args.only_site3:
        res["fast_75k_strict"] = _run_preset_suite(
            "fast_75k", seeds_75, device=dev, n_trials=args.n_trials, do_spaced_vs_massed=True, enable_site3=False
        )
        print("  fast_75k_strict done:", json.dumps({k: res["fast_75k_strict"][k] for k in ("runtime_s", "peak_vram_mb", "kc_vis_rate_hz_seed0", "Task5_two_stim_two_leg_uN", "spaced_vs_massed_cohen_d")}))

    if args.with_site3 or args.only_site3:
        res["fast_75k_site3"] = _run_preset_suite(
            "fast_75k", seeds_75, device=dev, n_trials=args.n_trials, do_spaced_vs_massed=True, enable_site3=True
        )
        print("  fast_75k_site3 done:", json.dumps({k: res["fast_75k_site3"][k] for k in ("runtime_s", "peak_vram_mb", "Task5_two_stim_two_leg_uN", "spaced_vs_massed_cohen_d")}))

    if args.with_full:
        res["full_malecns_strict"] = _run_preset_suite(
            "full_malecns", all_seeds[:3], device=dev, n_trials=24, do_spaced_vs_massed=False, enable_site3=False
        )
        print("  full_malecns_strict done:", json.dumps({k: res["full_malecns_strict"][k] for k in ("runtime_s", "peak_vram_mb", "kc_vis_rate_hz_seed0", "Task2_acquisition_uN", "Task6_reversal_delta_uN")}))

    out_p = _ROOT / "experiments/results/goal_6h/block2_learning.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    prev[args.tag] = res
    out_p.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"Wrote {out_p} (tag={args.tag})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
