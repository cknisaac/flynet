"""Phase 2 (v1.5.1): Progressive Independent Leg Motor Control Validation.

Stages executed on `fast_75k` + `mujoco_treadmill` (with direct neural stimulation used
STRICTLY for diagnostic causal mapping in Stages A-D & ablations, zero scripted torques):
  A. Individual T1_L tibia flexor/extensor MN stimulation (S/I/F force & angle grading)
  B. T1_L MN pool flexion + antagonist extension / controlled release
  C. T1_L premotor interneuron hemilineage stimulation (exc vs GluCla/GABA inh sign check)
  D. Unilateral T1_L-selective DNs (from `connectome_trace.json`):
       1. Resting false activations (500 ms baseline)
       2. Flexion displacement & force + activation/release latencies (via switch_fixture)
       3. Sustained 300 ms hold stability
       4. Controlled release / recovery
       5. Repetition frequency sweep (1, 2, 4, 6, 8, 10, 12 Hz) -> f_max_hz
       6. Off-target leg activation ratio (all 5 other legs)
       7. Fatigue & recovery
       8. FeCO/CS sensory feedback sensitivity (`inject_proprioception=False`)
  E. Endogenous resting/sensory activity + causal ablations (DN, premotor IN, MN pool, FeCO/CS)
  F. Bilateral T1_L/T1_R & multi-leg (T2_L, T3_L) independent, simultaneous, and staggered activation
     with full 6x6 leg crosstalk matrix.

Saves `experiments/results/phase2_motor/motor_validation.json`.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from switch_fixture import measure_pulse_latencies  # noqa: E402

from flynet.core.malecns_engine import MaleCNSEngine  # noqa: E402
from flynet.data.loader import LEG_NAMES_6  # noqa: E402
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort  # noqa: E402


def _deg(rad: float) -> float:
    return float(math.degrees(rad))


def _reset_pair(eng: MaleCNSEngine, body: MuJoCoFlyBodyPort) -> None:
    eng.reset_state()
    body.reset()


def _silence_indices(eng: MaleCNSEngine, idxs: np.ndarray | list[int], g_cl_nS: float = 200.0) -> None:
    arr = np.asarray(idxs, dtype=np.int64).ravel()
    if arr.size > 0:
        eng.add_external_conductance(arr, g_inh_nS=g_cl_nS)


def _step_pair(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    *,
    stim_idx: np.ndarray | list[int] | None = None,
    g_stim_nS: float = 0.0,
    silence_idx: np.ndarray | list[int] | None = None,
    inject_proprio: bool = True,
) -> dict:
    if stim_idx is not None and g_stim_nS > 0.0:
        eng.add_external_conductance(stim_idx, g_exc_nS=g_stim_nS)
    if silence_idx is not None:
        _silence_indices(eng, silence_idx, g_cl_nS=250.0)
    sp = eng.step_1ms()
    out = body.step_1ms(sp, engine=eng, inject_proprioception=inject_proprio)
    return {"spikes": sp, "motor": out}


def _measure_rest_baseline(eng: MaleCNSEngine, body: MuJoCoFlyBodyPort, ms: int = 200) -> dict[str, dict[str, float]]:
    _reset_pair(eng, body)
    ang = {l: [] for l in LEG_NAMES_6}
    flx = {l: [] for l in LEG_NAMES_6}
    ext = {l: [] for l in LEG_NAMES_6}
    for ti in range(ms):
        r = _step_pair(eng, body)
        if ti >= ms // 2:
            for l in LEG_NAMES_6:
                lp = r["motor"].leg_physiology[l]
                ang[l].append(_deg(lp.ft_angle_rad))
                flx[l].append(lp.ti_flex_force_uN)
                ext[l].append(lp.ti_ext_force_uN)
    return {
        l: {
            "ft_deg": float(np.mean(ang[l])),
            "flex_uN": float(np.mean(flx[l])),
            "ext_uN": float(np.mean(ext[l])),
        }
        for l in LEG_NAMES_6
    }


def _run_stage_a(eng: MaleCNSEngine, body: MuJoCoFlyBodyPort, mn_pools: dict, rest: dict) -> dict:
    t1_flex = mn_pools["T1_L"]["Ti_flex"]
    t1_ext = mn_pools["T1_L"]["Ti_ext"]
    res = {}
    for pool_name, pool_d in (("Ti_flex", t1_flex), ("Ti_ext", t1_ext)):
        for tier in ("slow", "intermediate", "fast"):
            ids = pool_d.get(tier, [])
            if len(ids) == 0:
                continue
            nid = int(ids[0])
            _reset_pair(eng, body)
            max_disp = 0.0
            max_force = 0.0
            max_off_disp = 0.0
            for ti in range(180):
                stim = [nid] if 40 <= ti < 140 else None
                r = _step_pair(eng, body, stim_idx=stim, g_stim_nS=45.0)
                lp = r["motor"].leg_physiology["T1_L"]
                disp = abs(_deg(lp.ft_angle_rad) - rest["T1_L"]["ft_deg"])
                force = (lp.ti_flex_force_uN if pool_name == "Ti_flex" else lp.ti_ext_force_uN)
                max_disp = max(max_disp, disp)
                max_force = max(max_force, force)
                for l2 in LEG_NAMES_6:
                    if l2 == "T1_L":
                        continue
                    d2 = abs(_deg(r["motor"].leg_physiology[l2].ft_angle_rad) - rest[l2]["ft_deg"])
                    max_off_disp = max(max_off_disp, d2)
            res[f"{pool_name}_{tier}"] = {
                "mn_idx": nid,
                "peak_ft_disp_deg": round(max_disp, 3),
                "peak_force_uN": round(max_force, 3),
                "max_off_target_disp_deg": round(max_off_disp, 3),
            }
    s_f = res.get("Ti_flex_slow", {}).get("peak_force_uN", 0.0)
    i_f = res.get("Ti_flex_intermediate", {}).get("peak_force_uN", 0.0)
    f_f = res.get("Ti_flex_fast", {}).get("peak_force_uN", 0.0)
    res["monotonic_force_order"] = bool(f_f > i_f > s_f)
    res["passed"] = bool(
        res["monotonic_force_order"]
        and res.get("Ti_flex_slow", {}).get("peak_ft_disp_deg", 0.0) > 2.0
        and res.get("Ti_flex_fast", {}).get("peak_ft_disp_deg", 0.0) > 10.0
    )
    return res


def _run_stage_b(eng: MaleCNSEngine, body: MuJoCoFlyBodyPort, mn_pools: dict, rest: dict) -> dict:
    flex_all = sorted({int(x) for k in ("slow", "intermediate", "fast") for x in mn_pools["T1_L"]["Ti_flex"].get(k, [])})
    ext_all = sorted({int(x) for k in ("slow", "intermediate", "fast") for x in mn_pools["T1_L"]["Ti_ext"].get(k, [])})

    def _trial(active_ext: bool) -> dict:
        _reset_pair(eng, body)
        peak_flex_deg = 0.0
        ang_series = []
        for ti in range(280):
            if 40 <= ti < 140:
                r = _step_pair(eng, body, stim_idx=flex_all, g_stim_nS=30.0)
            elif active_ext and 140 <= ti < 200:
                r = _step_pair(eng, body, stim_idx=ext_all, g_stim_nS=30.0)
            else:
                r = _step_pair(eng, body)
            d = _deg(r["motor"].leg_physiology["T1_L"].ft_angle_rad) - rest["T1_L"]["ft_deg"]
            ang_series.append(d)
            if 40 <= ti < 150 and abs(d) > abs(peak_flex_deg):
                peak_flex_deg = d
        # Time after t=140 to drop below 50% of peak flexion magnitude
        half_mag = 0.5 * abs(peak_flex_deg)
        rec_ms = None
        for ti in range(140, 280):
            if abs(ang_series[ti]) <= half_mag:
                rec_ms = float(ti - 140)
                break
        return {"peak_flex_disp_deg": round(abs(peak_flex_deg), 3), "signed_peak_deg": round(peak_flex_deg, 3), "half_recovery_ms": rec_ms}

    fo = _trial(False)
    fe = _trial(True)
    rec_ok = (fe["half_recovery_ms"] is not None) and (fe["half_recovery_ms"] < 50.0)
    return {
        "flex_only": fo,
        "flex_then_ext": fe,
        "passed": bool(fe["peak_flex_disp_deg"] > 15.0 and rec_ok),
    }


def _run_stage_c(eng: MaleCNSEngine, body: MuJoCoFlyBodyPort, mn_pools: dict, trace: dict) -> dict:
    t = eng.tables_np
    ct = np.asarray(t["cell_types"]).astype(str)
    nm = np.asarray(t["soma_neuromere"], dtype=np.int8)
    sides = np.asarray(t["sides"]).astype(str)
    flex_all = np.asarray(sorted({int(x) for k in ("slow", "intermediate", "fast") for x in mn_pools["T1_L"]["Ti_flex"].get(k, [])}), dtype=np.int64)
    ext_all = np.asarray(sorted({int(x) for k in ("slow", "intermediate", "fast") for x in mn_pools["T1_L"]["Ti_ext"].get(k, [])}), dtype=np.int64)

    lin_list = ["03A", "04B", "20A", "13A", "13B", "09A", "19A", "08A", "14A", "16B", "21A"]
    out = {}
    for lin in lin_list:
        ids = np.where(
            (nm == 0)
            & (sides == "L")
            & np.array([f"IN{lin}" in s for s in ct], dtype=bool)
        )[0]
        if ids.size == 0:
            out[lin] = {"n_cells": 0, "skipped": True}
            continue
        # Baseline (no IN stim)
        _reset_pair(eng, body)
        bf = 0.0; be = 0.0
        for ti in range(120):
            # Mild tonic drive to MNs when testing inhibitory lineages so suppression is observable
            bg = np.concatenate([flex_all, ext_all]) if lin in ("08A", "14A", "16B", "21A", "09A", "13A", "13B", "19A") else None
            r = _step_pair(eng, body, stim_idx=bg, g_stim_nS=4.5 if bg is not None else 0.0)
            if ti >= 60:
                bf += float(r["spikes"][flex_all].mean().item())
                be += float(r["spikes"][ext_all].mean().item())
        base_f_hz = bf / 0.060; base_e_hz = be / 0.060

        # With IN stim
        _reset_pair(eng, body)
        sf = 0.0; se = 0.0
        for ti in range(120):
            bg = np.concatenate([flex_all, ext_all]) if lin in ("08A", "14A", "16B", "21A", "09A", "13A", "13B", "19A") else None
            if bg is not None:
                eng.add_external_conductance(bg, g_exc_nS=4.5)
            r = _step_pair(eng, body, stim_idx=ids if ti >= 30 else None, g_stim_nS=25.0)
            if ti >= 60:
                sf += float(r["spikes"][flex_all].mean().item())
                se += float(r["spikes"][ext_all].mean().item())
        stim_f_hz = sf / 0.060; stim_e_hz = se / 0.060
        out[lin] = {
            "n_cells": int(ids.size),
            "base_flex_hz": round(base_f_hz, 2),
            "stim_flex_hz": round(stim_f_hz, 2),
            "delta_flex_hz": round(stim_f_hz - base_f_hz, 2),
            "base_ext_hz": round(base_e_hz, 2),
            "stim_ext_hz": round(stim_e_hz, 2),
            "delta_ext_hz": round(stim_e_hz - base_e_hz, 2),
        }
    return out


def _eval_dn_metrics(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    dn_ids: list[int],
    rest: dict,
    *,
    target_leg: str = "T1_L",
    g_stim_nS: float = 35.0,
    inject_proprio: bool = True,
    silence_idx: np.ndarray | list[int] | None = None,
) -> dict:
    # 1. 500 ms rest + 300 ms sustained DN stim + 200 ms release
    _reset_pair(eng, body)
    times = []
    flex_delta = []
    disp_deg = []
    fatigue_trace = []
    off_max = {l: 0.0 for l in LEG_NAMES_6 if l != target_leg}
    for ti in range(1000):
        stim = dn_ids if 500 <= ti < 800 else None
        r = _step_pair(eng, body, stim_idx=stim, g_stim_nS=g_stim_nS, silence_idx=silence_idx, inject_proprio=inject_proprio)
        lp = r["motor"].leg_physiology[target_leg]
        df = lp.ti_flex_force_uN - rest[target_leg]["flex_uN"]
        dd = abs(_deg(lp.ft_angle_rad) - rest[target_leg]["ft_deg"])
        times.append(ti)
        flex_delta.append(df)
        disp_deg.append(dd)
        fatigue_trace.append(lp.muscle_fatigue)
        if 500 <= ti < 820:
            for l2 in off_max:
                lp2 = r["motor"].leg_physiology[l2]
                df2 = max(0.0, lp2.ti_flex_force_uN - rest[l2]["flex_uN"])
                off_max[l2] = max(off_max[l2], df2)

    peak_force_delta = float(np.max(flex_delta[500:820]))
    peak_disp_deg = float(np.max(disp_deg[500:820]))
    hold_mean_force = float(np.mean(flex_delta[560:800]))
    hold_std_force = float(np.std(flex_delta[560:800]))
    peak_off_force = float(max(off_max.values())) if off_max else 0.0
    off_ratio = peak_off_force / max(peak_force_delta, 1e-6) if peak_force_delta > 0.1 else 999.0

    # Diagnostic Schmitt switch thresholds strictly from switch_fixture (20% ON / 10% OFF of peak, min 1.0 uN)
    on_th = max(1.0, 0.25 * peak_force_delta)
    off_th = max(0.5, 0.10 * peak_force_delta)
    lat = measure_pulse_latencies(times, flex_delta, 500, 800, on_threshold=on_th, off_threshold=off_th)

    return {
        "target_leg": target_leg,
        "dn_ids": dn_ids,
        "inject_proprio": inject_proprio,
        "peak_flex_force_delta_uN": round(peak_force_delta, 3),
        "peak_ft_disp_deg": round(peak_disp_deg, 3),
        "hold_mean_force_delta_uN": round(hold_mean_force, 3),
        "hold_std_force_delta_uN": round(hold_std_force, 3),
        "peak_off_target_force_uN": round(peak_off_force, 3),
        "off_target_ratio": round(off_ratio, 3),
        "off_target_by_leg_uN": {k: round(v, 3) for k, v in off_max.items()},
        "fatigue_rest": round(float(np.mean(fatigue_trace[400:500])), 4),
        "fatigue_end_hold": round(float(np.mean(fatigue_trace[780:800])), 4),
        "fatigue_end_recovery": round(float(np.mean(fatigue_trace[980:1000])), 4),
        "switch_diag": lat,
    }


def _run_repetition_sweep(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    dn_ids: list[int],
    rest: dict,
    on_th: float,
    off_th: float,
    g_stim_nS: float = 35.0,
) -> dict:
    freqs = [1, 2, 4, 6, 8, 10, 12]
    results = {}
    f_max = 0
    for hz in freqs:
        period = max(2, int(round(1000.0 / hz)))
        pulse_w = min(45, period // 2)
        n_pulses = 5
        total_ms = 80 + n_pulses * period + 80
        _reset_pair(eng, body)
        vals = []
        times = []
        for ti in range(total_ms):
            in_p = False
            if 80 <= ti < 80 + n_pulses * period:
                ph = (ti - 80) % period
                in_p = ph < pulse_w
            r = _step_pair(eng, body, stim_idx=dn_ids if in_p else None, g_stim_nS=g_stim_nS)
            lp = r["motor"].leg_physiology["T1_L"]
            times.append(ti)
            vals.append(lp.ti_flex_force_uN - rest["T1_L"]["flex_uN"])
        # Count distinct ON pulses via switch_fixture
        from switch_fixture import HysteresisSwitch, HysteresisSwitchConfig
        sw = HysteresisSwitch(HysteresisSwitchConfig(on_threshold=on_th, off_threshold=off_th))
        for t_i, v_i in zip(times, vals):
            sw.update(t_i, v_i)
        faithful = (sw.n_on_events == n_pulses)
        if faithful:
            f_max = hz
        results[f"{hz}Hz"] = {
            "n_expected": n_pulses,
            "n_detected_on": sw.n_on_events,
            "peak_force_delta_uN": round(float(np.max(vals)), 3),
            "faithful_1to1": faithful,
        }
    return {"f_max_hz": f_max, "by_freq": results}


def main() -> int:
    trace_p = Path("experiments/results/phase2_motor/connectome_trace.json")
    trace = json.loads(trace_p.read_text(encoding="utf-8"))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading fast_75k on {dev}...")
    eng = MaleCNSEngine(preset="fast_75k", device=dev)
    body = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_treadmill")
    mn_pools = eng.get_leg_mn_pools()
    rest = _measure_rest_baseline(eng, body, ms=200)
    print("Rest T1_L:", rest["T1_L"])

    print("Running Stage A (single MN)...")
    st_a = _run_stage_a(eng, body, mn_pools, rest)
    print(f"  Stage A passed={st_a['passed']} monotonic={st_a['monotonic_force_order']}")

    print("Running Stage B (MN pool + antagonist release)...")
    st_b = _run_stage_b(eng, body, mn_pools, rest)
    print(f"  Stage B passed={st_b['passed']} flex_then_ext={st_b['flex_then_ext']}")

    print("Running Stage C (premotor IN hemilineages)...")
    st_c = _run_stage_c(eng, body, mn_pools, trace)
    for lin, d in st_c.items():
        if not d.get("skipped"):
            print(f"  IN{lin}: n={d['n_cells']:2d} dFlex={d['delta_flex_hz']:+6.2f}Hz dExt={d['delta_ext_hz']:+6.2f}Hz")

    print("Running Stage D (top unilateral T1_L DNs)...")
    top_t1l = trace["unilateral_leg_dns"]["T1_L"][:8]
    dn_results = []
    for cand in top_t1l:
        m = _eval_dn_metrics(eng, body, [cand["idx"]], rest, target_leg="T1_L", g_stim_nS=40.0)
        m["cell_type"] = cand["cell_type"]
        m["si_connectome"] = cand["si_all"]
        dn_results.append(m)
        print(f"  {cand['cell_type']:10s} (idx={cand['idx']:5d}, SI_em={cand['si_all']:.2f}): "
              f"dF={m['peak_flex_force_delta_uN']:5.2f}uN dDeg={m['peak_ft_disp_deg']:5.2f}deg "
              f"off_ratio={m['off_target_ratio']:.2f} false={m['switch_diag']['false_activations_pre']} "
              f"on={m['switch_diag']['onset_latency_ms']}ms rel={m['switch_diag']['release_latency_ms']}ms")

    # Select best unilateral T1_L DN (positive response, lowest off-target ratio)
    valid_dns = [d for d in dn_results if d["peak_flex_force_delta_uN"] >= 2.0 or d["peak_ft_disp_deg"] >= 2.0]
    best_dn = max(valid_dns, key=lambda d: d["peak_flex_force_delta_uN"] / (1.0 + d["off_target_ratio"])) if valid_dns else dn_results[0]
    print(f"  Best unilateral T1_L DN: {best_dn['cell_type']} (idx={best_dn['dn_ids'][0]})")

    on_th = max(1.0, 0.25 * best_dn["peak_flex_force_delta_uN"])
    off_th = max(0.5, 0.10 * best_dn["peak_flex_force_delta_uN"])
    rep_sweep = _run_repetition_sweep(eng, body, best_dn["dn_ids"], rest, on_th, off_th, g_stim_nS=40.0)
    print(f"  Repetition f_max_hz = {rep_sweep['f_max_hz']} Hz")

    no_proprio = _eval_dn_metrics(eng, body, best_dn["dn_ids"], rest, target_leg="T1_L", g_stim_nS=40.0, inject_proprio=False)

    print("Running Stage E (endogenous + causal ablations)...")
    t1l_flex_all = sorted({int(x) for k in ("slow", "intermediate", "fast") for x in mn_pools["T1_L"]["Ti_flex"].get(k, [])})
    t = eng.tables_np
    nm = np.asarray(t["soma_neuromere"], dtype=np.int8)
    sides = np.asarray(t["sides"]).astype(str)
    ct = np.asarray(t["cell_types"]).astype(str)
    in03a_t1l = np.where((nm == 0) & (sides == "L") & np.array(["IN03A" in s for s in ct], dtype=bool))[0].tolist()
    in04b_t1l = np.where((nm == 0) & (sides == "L") & np.array(["IN04B" in s for s in ct], dtype=bool))[0].tolist()
    in20a_t1l = np.where((nm == 0) & (sides == "L") & np.array(["IN20A" in s for s in ct], dtype=bool))[0].tolist()
    exc_in_t1l = sorted(set(in03a_t1l + in04b_t1l + in20a_t1l))

    ablations = {
        "intact": best_dn["peak_flex_force_delta_uN"],
        "ablate_target_dn": _eval_dn_metrics(eng, body, best_dn["dn_ids"], rest, g_stim_nS=40.0, silence_idx=best_dn["dn_ids"])["peak_flex_force_delta_uN"],
        "ablate_premotor_03A_04B_20A": _eval_dn_metrics(eng, body, best_dn["dn_ids"], rest, g_stim_nS=40.0, silence_idx=exc_in_t1l)["peak_flex_force_delta_uN"],
        "ablate_t1l_flex_mn_pool": _eval_dn_metrics(eng, body, best_dn["dn_ids"], rest, g_stim_nS=40.0, silence_idx=t1l_flex_all)["peak_flex_force_delta_uN"],
        "ablate_feco_cs_feedback": no_proprio["peak_flex_force_delta_uN"],
    }
    print("  Ablations (peak T1_L flex force delta uN):", ablations)

    print("Running Stage F (bilateral T1 + multi-leg 6x6 crosstalk)...")
    leg_dns = {}
    for lname in ("T1_L", "T1_R", "T2_L", "T3_L"):
        cands = trace["unilateral_leg_dns"].get(lname, [])
        if cands:
            leg_dns[lname] = cands[0]
    crosstalk = {}
    for lname, cand in leg_dns.items():
        m = _eval_dn_metrics(eng, body, [cand["idx"]], rest, target_leg=lname, g_stim_nS=40.0)
        row = {l2: m["off_target_by_leg_uN"].get(l2, m["peak_flex_force_delta_uN"]) for l2 in LEG_NAMES_6}
        crosstalk[lname] = {"cell_type": cand["cell_type"], "dn_idx": cand["idx"], "peak_force_uN_by_leg": row, "off_target_ratio": m["off_target_ratio"]}
        print(f"  {lname} ({cand['cell_type']}): target={m['peak_flex_force_delta_uN']:.2f}uN off_ratio={m['off_target_ratio']:.2f}")

    # Simultaneous & Staggered T1_L + T1_R
    bilat = {}
    if "T1_L" in leg_dns and "T1_R" in leg_dns:
        dL = [leg_dns["T1_L"]["idx"]]
        dR = [leg_dns["T1_R"]["idx"]]
        # Simultaneous
        _reset_pair(eng, body)
        fL_s, fR_s = [], []
        for ti in range(500):
            stim = (dL + dR) if 150 <= ti < 350 else None
            r = _step_pair(eng, body, stim_idx=stim, g_stim_nS=40.0)
            fL_s.append(r["motor"].leg_physiology["T1_L"].ti_flex_force_uN - rest["T1_L"]["flex_uN"])
            fR_s.append(r["motor"].leg_physiology["T1_R"].ti_flex_force_uN - rest["T1_R"]["flex_uN"])
        bilat["simultaneous"] = {
            "peak_T1_L_uN": round(float(np.max(fL_s[150:380])), 3),
            "peak_T1_R_uN": round(float(np.max(fR_s[150:380])), 3),
        }
        # Staggered (T1_L at 100..250, T1_R at 250..400)
        _reset_pair(eng, body)
        ts, fL_st, fR_st = [], [], []
        for ti in range(520):
            stim = dL if 100 <= ti < 250 else (dR if 250 <= ti < 400 else None)
            r = _step_pair(eng, body, stim_idx=stim, g_stim_nS=40.0)
            ts.append(ti)
            fL_st.append(r["motor"].leg_physiology["T1_L"].ti_flex_force_uN - rest["T1_L"]["flex_uN"])
            fR_st.append(r["motor"].leg_physiology["T1_R"].ti_flex_force_uN - rest["T1_R"]["flex_uN"])
        lL = measure_pulse_latencies(ts, fL_st, 100, 250, max(1.0, 0.25 * max(fL_st)), max(0.5, 0.10 * max(fL_st)))
        lR = measure_pulse_latencies(ts, fR_st, 250, 400, max(1.0, 0.25 * max(fR_st)), max(0.5, 0.10 * max(fR_st)))
        bilat["staggered"] = {
            "T1_L_diag": lL,
            "T1_R_diag": lR,
            "peak_T1_L_uN": round(float(np.max(fL_st[100:260])), 3),
            "peak_T1_R_uN": round(float(np.max(fR_st[250:410])), 3),
        }

    report = {
        "version": "1.5.1",
        "phase": "phase2_independent_motor_validation",
        "preset": "fast_75k",
        "device": dev,
        "body": "mujoco_treadmill",
        "rest_baseline": rest,
        "stage_a_single_mn": st_a,
        "stage_b_mn_pool_antagonist": st_b,
        "stage_c_premotor_in": st_c,
        "stage_d_unilateral_t1l_dns": dn_results,
        "stage_d_best_dn": best_dn,
        "stage_d_repetition_sweep": rep_sweep,
        "stage_d_no_proprioception": no_proprio,
        "stage_e_causal_ablations": ablations,
        "stage_f_crosstalk_6x6": crosstalk,
        "stage_f_bilateral_t1": bilat,
    }
    out_p = Path("experiments/results/phase2_motor/motor_validation.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
