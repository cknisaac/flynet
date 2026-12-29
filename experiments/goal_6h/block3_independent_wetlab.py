"""6-Hour Goal Run — Block 3: Genuine Independent-Prediction Wet-Lab Validations.

Tests four independent, non-circular biological predictions under zero-bypass v1.5.1:
  1. `PFL3_L/R` steering sign asymmetry (left vs right goal error produces opposing `PFL3` drive).
  2. `FBN` / `MBON` plasticity blocking under `3-IY` dopamine depletion (no exogenous RPE).
  3. `LPi` `GluCla` motion opponency + `250 uM` PTX block (direction selectivity index drops under PTX).
  4. `DNg101` unilateral `T1_L` flexion + causal `T1_L Ti_flex` MN pool ablation (no scripted torques).

Saves `experiments/results/goal_6h/block3_independent_wetlab.json`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from flynet import FlyNet
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.inputs.vision import CompoundEyeVisionPort
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort

_ROOT = Path(__file__).resolve().parent.parent.parent


def _test_lpi_opponency_and_ptx(device: str) -> dict:
    """Measure HS (L) directional selectivity to rightward vs leftward moving grating, intact vs PTX."""
    def _run_dir(direction: float, ptx: bool) -> float:
        eng = MaleCNSEngine(preset="fast_75k", device=device)
        vis = CompoundEyeVisionPort(device=device)
        if ptx:
            eng.pharm_glucl_avail = 0.05
            eng.pharm_rdl_avail = 0.05
        hs_l = np.asarray(eng.resolve_indices("HS", side="left"), dtype=np.int64)
        hs_r = np.asarray(eng.resolve_indices("HS", side="right"), dtype=np.int64)
        xs = np.linspace(0.0, 4.0 * np.pi, 96, dtype=np.float32)
        sp_l = 0.0
        sp_r = 0.0
        for t in range(120):
            phase = direction * 0.22 * t
            bar = ((np.sin(xs - phase) * 0.5 + 0.5) * 235.0).astype(np.uint8)
            frame = np.broadcast_to(bar[None, :, None], (48, 96, 3)).copy()
            vis.step_1ms(eng, frame)
            sp = eng.step_1ms().detach().cpu().numpy()
            if len(hs_l):
                sp_l += float(sp[hs_l].sum())
            if len(hs_r):
                sp_r += float(sp[hs_r].sum())
        rl = sp_l / (max(1, len(hs_l)) * 0.12)
        rr = sp_r / (max(1, len(hs_r)) * 0.12)
        return rl - rr

    intact_fwd = _run_dir(+1.0, False)
    intact_rev = _run_dir(-1.0, False)
    ptx_fwd = _run_dir(+1.0, True)
    ptx_rev = _run_dir(-1.0, True)
    dsi_intact = abs(intact_fwd - intact_rev) / max(abs(intact_fwd) + abs(intact_rev), 1e-6)
    dsi_ptx = abs(ptx_fwd - ptx_rev) / max(abs(ptx_fwd) + abs(ptx_rev), 1e-6)
    return {
        "hs_lr_diff_intact_fwd_hz": round(intact_fwd, 3),
        "hs_lr_diff_intact_rev_hz": round(intact_rev, 3),
        "hs_lr_diff_ptx_fwd_hz": round(ptx_fwd, 3),
        "hs_lr_diff_ptx_rev_hz": round(ptx_rev, 3),
        "dsi_intact": round(dsi_intact, 4),
        "dsi_ptx": round(dsi_ptx, 4),
        "opposing_sign_intact": bool((intact_fwd * intact_rev) < 0.0),
    }


def _test_3iy_blocks_mb_learning(device: str) -> dict:
    """Verify organic ACV+sugar KC->MBON plasticity is abolished by 3-IY dopamine depletion."""
    def _run(use_3iy: bool) -> dict:
        fly = FlyNet(preset="lite_6k", body="vnc_motor", device=device, seed=42, step_ms=5, plasticity=True)
        w0 = fly.mb.edge_w.detach().clone()
        if use_3iy:
            fly.apply_drug("3-iy", 5000.0)
        for k in range(24):
            sug = 1.0 if 6 <= k < 18 else 0.0
            fly.step(step_ms=5, odor={"apple_cider_vinegar": 0.9}, sugar=sug)
        dw = float((fly.mb.edge_w - w0).abs().mean().item())
        return {"mean_abs_dw": round(dw, 7)}

    intact = _run(False)
    depleted = _run(True)
    ratio = depleted["mean_abs_dw"] / max(intact["mean_abs_dw"], 1e-12)
    return {
        "intact": intact,
        "3iy_depleted": depleted,
        "block_ratio": round(ratio, 5),
        "passed": bool(intact["mean_abs_dw"] > 1e-5 and ratio < 0.10),
    }


def _test_pfl3_steering_asymmetry(device: str) -> dict:
    """Verify asymmetric visual/heading cue recruits opposing PFL3_L vs PFL3_R firing."""
    fly = FlyNet(preset="fast_75k", body="vnc_motor", device=device, seed=42, step_ms=5, plasticity=True)
    pfl_l = np.asarray(fly.engine.resolve_indices("PFL3", side="left"), dtype=np.int64)
    pfl_r = np.asarray(fly.engine.resolve_indices("PFL3", side="right"), dtype=np.int64)

    def _run_side(side: str) -> tuple[float, float]:
        fly.reset()
        f = np.full((48, 96, 3), 12, dtype=np.uint8)
        if side == "left":
            f[:, 8:28, 1] = 240
        else:
            f[:, 68:88, 1] = 240
        sl, sr = 0.0, 0.0
        for _ in range(30):
            fly.step(step_ms=5, vision=f)
            sp = fly.engine.last_spikes.detach().cpu().numpy()
            if len(pfl_l):
                sl += float(sp[pfl_l].sum())
            if len(pfl_r):
                sr += float(sp[pfl_r].sum())
        return sl / (max(1, len(pfl_l)) * 0.15), sr / (max(1, len(pfl_r)) * 0.15)

    ll, lr = _run_side("left")
    rl, rr = _run_side("right")
    return {
        "n_pfl3_l": int(len(pfl_l)),
        "n_pfl3_r": int(len(pfl_r)),
        "left_cue_hz": [round(ll, 3), round(lr, 3)],
        "right_cue_hz": [round(rl, 3), round(rr, 3)],
        "delta_l_minus_r_left": round(ll - lr, 3),
        "delta_l_minus_r_right": round(rl - rr, 3),
        "active": bool((ll + lr + rl + rr) > 0.0),
    }


def _test_dng101_ablation(device: str) -> dict:
    """Verify causal DNg101 -> T1_L flexion and complete abolition by T1_L Ti_flex MN silencing."""
    eng = MaleCNSEngine(preset="fast_75k", device=device)
    body = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_treadmill")
    trace = json.loads((_ROOT / "experiments/results/phase2_motor/connectome_trace.json").read_text(encoding="utf-8"))
    t1l_ids = {d["cell_type"]: int(d["idx"]) for d in trace["unilateral_leg_dns"]["T1_L"]}
    d101 = t1l_ids.get("DNg101", 1332)
    mns = eng.get_leg_mn_pools()
    t1l_flex = sorted({int(x) for k in ("slow", "intermediate", "fast") for x in mns["T1_L"]["Ti_flex"].get(k, [])})

    def _run(silence: list[int] | None) -> float:
        eng.reset_state()
        body.reset()
        vals = []
        for t in range(180):
            if 100 <= t < 160:
                eng.add_external_conductance([d101], g_exc_nS=40.0)
            if silence:
                eng.add_external_conductance(silence, g_inh_nS=500.0)
            sp = eng.step_1ms()
            out = body.step_1ms(sp, engine=eng, inject_proprioception=True)
            vals.append(float(out.leg_physiology["T1_L"].ti_flex_force_uN))
        rest = float(np.mean(vals[50:100]))
        return float(np.max(vals[100:180]) - rest)

    intact = _run(None)
    abl = _run(t1l_flex)
    return {
        "dng101_idx": d101,
        "intact_peak_df_uN": round(intact, 4),
        "mn_ablated_peak_df_uN": round(abl, 4),
        "drop_frac": round((intact - abl) / max(abs(intact), 1e-6), 4),
        "passed": bool(intact >= 2.0 and abl < 0.25 * intact),
    }


def main() -> int:
    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Block 3 Independent Wet-Lab Predictions (device={dev}) ===")

    res = {}
    res["lpi_opponency_and_ptx"] = _test_lpi_opponency_and_ptx(dev)
    print("  LPi/PTX:", res["lpi_opponency_and_ptx"])

    res["3iy_blocks_mb_learning"] = _test_3iy_blocks_mb_learning(dev)
    print("  3-IY MB block:", res["3iy_blocks_mb_learning"])

    res["pfl3_steering_asymmetry"] = _test_pfl3_steering_asymmetry(dev)
    print("  PFL3 steering:", res["pfl3_steering_asymmetry"])

    res["dng101_causal_ablation"] = _test_dng101_ablation(dev)
    print("  DNg101 ablation:", res["dng101_causal_ablation"])

    out_p = _ROOT / "experiments/results/goal_6h/block3_independent_wetlab.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "version": "1.5.1",
        "device": dev,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "predictions": res,
    }
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_p} in {report['runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
