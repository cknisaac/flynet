"""full_malecns (164,587 neurons) 4-Key / 6-Key Chord & Rapid-Tap Motor Benchmark.

Evaluates whether the full adult male Drosophila connectome (`full_malecns`) + 38-DoF
MuJoCo biomechanical body (`mujoco_treadmill`) can drive 4 to 6 independent legs across:
  1. 6-leg EM-traced unilateral Descending Neuron (DN) screening & resting noise baseline
  2. 6x6 single-leg selectivity, latency & crosstalk matrices (closed-loop vs pure neural)
  3. Simultaneous multi-leg chords: all 2-key (6), 3-key (4), 4-key (1), 5-key (1), & 6-key (1) chords
  4. Rapid-tap repetition frequency sweep (1, 2, 4, 6, 8, 10, 12, 15 Hz) -> true 1:1 release-verified f_max_hz
  5. Staggered 4-key roll stream (60 ms IOI = 16.7 actions/s) + sustained Hold-on-Leg-A while Tapping B/C/D

Strictly game-independent: virtual Schmitt-trigger switch detectors live ONLY inside
`experiments/phase2_motor/switch_fixture.py` (never inside `src/flynet/`).

Saves `experiments/results/phase2_motor/full_malecns_chord_and_tap_bench.json`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from switch_fixture import (  # noqa: E402
    HysteresisSwitch,
    HysteresisSwitchConfig,
    measure_pulse_latencies,
)

from flynet.core.malecns_engine import MaleCNSEngine  # noqa: E402
from flynet.data.loader import LEG_NAMES_6  # noqa: E402
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort  # noqa: E402


def _deg(rad: float) -> float:
    return float(math.degrees(rad))


def _reset_pair(eng: MaleCNSEngine, body: MuJoCoFlyBodyPort) -> None:
    eng.reset_state()
    body.reset()


def _step_pair(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    *,
    stim_idx: list[int] | np.ndarray | None = None,
    g_stim_nS: float = 0.0,
    inject_proprio: bool = True,
) -> dict:
    if stim_idx is not None and len(stim_idx) > 0 and g_stim_nS > 0.0:
        eng.add_external_conductance(stim_idx, g_exc_nS=g_stim_nS)
    sp = eng.step_1ms()
    out = body.step_1ms(sp, engine=eng, inject_proprioception=inject_proprio)
    return {"spikes": sp, "motor": out}


def measure_rest_noise(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    *,
    inject_proprio: bool = True,
    total_ms: int = 500,
    settle_ms: int = 150,
) -> dict[str, dict[str, float]]:
    """Measure resting mean, std, and max excursion per leg after settling."""
    _reset_pair(eng, body)
    ang = {l: [] for l in LEG_NAMES_6}
    flx = {l: [] for l in LEG_NAMES_6}
    ext = {l: [] for l in LEG_NAMES_6}
    for ti in range(total_ms):
        r = _step_pair(eng, body, inject_proprio=inject_proprio)
        if ti >= settle_ms:
            for l in LEG_NAMES_6:
                lp = r["motor"].leg_physiology[l]
                ang[l].append(_deg(lp.ft_angle_rad))
                flx[l].append(lp.ti_flex_force_uN)
                ext[l].append(lp.ti_ext_force_uN)
    out = {}
    for l in LEG_NAMES_6:
        arr = np.asarray(flx[l], dtype=np.float64)
        mu = float(np.mean(arr))
        sd = float(np.std(arr))
        out[l] = {
            "ft_deg": round(float(np.mean(ang[l])), 4),
            "flex_uN": round(mu, 4),
            "flex_std_uN": round(sd, 4),
            "flex_max_excursion_uN": round(float(np.max(arr) - mu), 4),
            "ext_uN": round(float(np.mean(ext[l])), 4),
        }
    return out


def screen_6leg_unilateral_dns(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    trace: dict,
    rest_cl: dict[str, dict[str, float]],
    *,
    g_stim_nS: float = 40.0,
) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    """Screen top EM-traced unilateral DN candidates (single + 2-DN pair) for all 6 legs."""
    selected: dict[str, dict] = {}
    all_screened: dict[str, list[dict]] = {}
    rest_noise_floors: dict[str, float] = {
        l: max(
            1.5,
            4.5 * rest_cl[l]["flex_std_uN"],
            1.35 * rest_cl[l]["flex_max_excursion_uN"],
        )
        for l in LEG_NAMES_6
    }

    for leg in LEG_NAMES_6:
        raw_cands = trace["unilateral_leg_dns"].get(leg, [])
        # Filter to excitatory tibia-flexor DNs with high anatomical unilateral selectivity
        pos_cands = [
            c for c in raw_cands
            if c.get("flex_eff_signed", 0.0) > 0.6 and c.get("si_all", 0.0) >= 0.60
        ]
        if not pos_cands:
            pos_cands = [c for c in raw_cands if c.get("flex_eff_signed", 0.0) > 0.0][:4]

        trials_to_test: list[tuple[str, list[int], float]] = []
        for c in pos_cands[:4]:
            trials_to_test.append((f"{c['cell_type']}({c['idx']})", [int(c["idx"])], float(c["si_all"])))
        # Also test top-2 high-SI pair for legs whose single DNs have modest 1-hop synapse counts (e.g. T1_R, T2_R)
        hi_si = [c for c in pos_cands if c.get("si_all", 0.0) >= 0.78][:2]
        seen_id_sets = {tuple(sorted(t[1])) for t in trials_to_test}
        if len(hi_si) == 2:
            lbl = f"{hi_si[0]['cell_type']}({hi_si[0]['idx']})+{hi_si[1]['cell_type']}({hi_si[1]['idx']})"
            ids = [int(hi_si[0]["idx"]), int(hi_si[1]["idx"])]
            if tuple(sorted(ids)) not in seen_id_sets:
                si_m = 0.5 * (float(hi_si[0]["si_all"]) + float(hi_si[1]["si_all"]))
                trials_to_test.append((lbl, ids, si_m))
                seen_id_sets.add(tuple(sorted(ids)))
        # For T1_L, explicitly include the canonical DNg101+DNg54 pair if both exist in trace
        if leg == "T1_L":
            dng101_c = next((c for c in raw_cands if int(c["idx"]) == 1426 or c["cell_type"] == "DNg101"), None)
            dng54_c = next((c for c in raw_cands if int(c["idx"]) == 2639 or c["cell_type"] == "DNg54"), None)
            if dng101_c is not None and dng54_c is not None:
                ids = [int(dng101_c["idx"]), int(dng54_c["idx"])]
                if tuple(sorted(ids)) not in seen_id_sets:
                    lbl = f"{dng101_c['cell_type']}({dng101_c['idx']})+{dng54_c['cell_type']}({dng54_c['idx']})"
                    si_m = 0.5 * (float(dng101_c["si_all"]) + float(dng54_c["si_all"]))
                    trials_to_test.append((lbl, ids, si_m))
                    seen_id_sets.add(tuple(sorted(ids)))

        leg_evals: list[dict] = []
        for label, dn_ids, si_em in trials_to_test:
            _reset_pair(eng, body)
            t_peak = 0.0
            t_deg = 0.0
            off_peaks = {o: 0.0 for o in LEG_NAMES_6 if o != leg}
            for ti in range(340):
                stim = dn_ids if 120 <= ti < 260 else None
                r = _step_pair(eng, body, stim_idx=stim, g_stim_nS=g_stim_nS, inject_proprio=True)
                if 120 <= ti < 280:
                    lp = r["motor"].leg_physiology[leg]
                    df = lp.ti_flex_force_uN - rest_cl[leg]["flex_uN"]
                    dd = abs(_deg(lp.ft_angle_rad) - rest_cl[leg]["ft_deg"])
                    t_peak = max(t_peak, df)
                    t_deg = max(t_deg, dd)
                    for o in off_peaks:
                        lpo = r["motor"].leg_physiology[o]
                        off_peaks[o] = max(off_peaks[o], max(0.0, lpo.ti_flex_force_uN - rest_cl[o]["flex_uN"]))
            max_off = max(off_peaks.values()) if off_peaks else 0.0
            off_ratio = max_off / max(t_peak, 1e-6) if t_peak > 0.2 else 999.0
            # Noise-floor-normalized SNR penalized ONLY by excess off-target force above each leg's rest noise floor
            snr_target = t_peak / rest_noise_floors[leg]
            excess_off = max(
                (max(0.0, off_peaks[o] - rest_noise_floors[o]) / rest_noise_floors[o] for o in off_peaks),
                default=0.0,
            )
            # Prefer clean single DNs slightly (1.08x) unless 2-DN pair gives much stronger selective drive
            single_bonus = 1.08 if len(dn_ids) == 1 else 1.0
            score = single_bonus * snr_target / (1.0 + 2.5 * excess_off)
            rec = {
                "label": label,
                "dn_ids": dn_ids,
                "n_dns": len(dn_ids),
                "si_em": round(si_em, 3),
                "peak_flex_delta_uN": round(t_peak, 3),
                "peak_ft_disp_deg": round(t_deg, 3),
                "snr_target": round(snr_target, 3),
                "excess_off_norm": round(excess_off, 3),
                "max_off_target_uN": round(max_off, 3),
                "off_target_ratio": round(off_ratio, 3),
                "off_by_leg_uN": {k: round(v, 3) for k, v in off_peaks.items()},
                "selection_score": round(score, 3),
            }
            leg_evals.append(rec)

        hi_si_evals = [d for d in leg_evals if d["si_em"] >= 0.75]
        if hi_si_evals and max(d["snr_target"] for d in hi_si_evals) >= 1.0:
            hi_si_evals.sort(key=lambda d: d["selection_score"], reverse=True)
            leg_evals.sort(key=lambda d: (1 if d["si_em"] >= 0.75 else 0, d["selection_score"]), reverse=True)
        else:
            leg_evals.sort(key=lambda d: d["selection_score"], reverse=True)
        all_screened[leg] = leg_evals
        selected[leg] = leg_evals[0]
        b = leg_evals[0]
        print(
            f"  [Screen {leg}] Best={b['label']:32s} dF={b['peak_flex_delta_uN']:6.2f} uN "
            f"SNR={b['snr_target']:4.2f} exOff={b['excess_off_norm']:.2f} "
            f"dDeg={b['peak_ft_disp_deg']:5.2f} deg (SI_em={b['si_em']:.2f})"
        )

    return selected, all_screened


def build_leg_thresholds(
    selected: dict[str, dict],
    rest: dict[str, dict[str, float]],
    single_peaks: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Baseline-noise-referenced Schmitt thresholds (strictly diagnostic)."""
    th = {}
    for leg in LEG_NAMES_6:
        pk = single_peaks[leg] if single_peaks is not None else selected[leg]["peak_flex_delta_uN"]
        noise_floor = max(
            1.5,
            4.5 * rest[leg]["flex_std_uN"],
            1.35 * rest[leg]["flex_max_excursion_uN"],
        )
        on_th = max(noise_floor, 0.25 * pk)
        off_th = max(0.5 * noise_floor, 0.11 * pk)
        if off_th >= on_th:
            off_th = 0.6 * on_th
        th[leg] = {
            "on_uN": round(float(on_th), 3),
            "off_uN": round(float(off_th), 3),
            "rest_noise_floor_uN": round(float(noise_floor), 3),
        }
    return th


def run_single_leg_matrix(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    selected: dict[str, dict],
    rest: dict[str, dict[str, float]],
    *,
    inject_proprio: bool,
    g_stim_nS: float = 40.0,
) -> tuple[dict[str, dict], dict[str, dict[str, float]]]:
    """Run 6x6 single-leg pulse selectivity, crosstalk, and latency evaluation."""
    raw_traces: dict[str, dict[str, list[float]]] = {}
    times = list(range(540))
    single_peaks: dict[str, float] = {}

    for target_leg in LEG_NAMES_6:
        _reset_pair(eng, body)
        dn_ids = selected[target_leg]["dn_ids"]
        tr = {l: [] for l in LEG_NAMES_6}
        deg_peak = 0.0
        for ti in times:
            stim = dn_ids if 180 <= ti < 360 else None
            r = _step_pair(eng, body, stim_idx=stim, g_stim_nS=g_stim_nS, inject_proprio=inject_proprio)
            for l in LEG_NAMES_6:
                lp = r["motor"].leg_physiology[l]
                tr[l].append(lp.ti_flex_force_uN - rest[l]["flex_uN"])
                if l == target_leg and 180 <= ti < 380:
                    deg_peak = max(deg_peak, abs(_deg(lp.ft_angle_rad) - rest[l]["ft_deg"]))
        raw_traces[target_leg] = tr
        single_peaks[target_leg] = max(0.0, float(np.max(tr[target_leg][180:380])))
        raw_traces[target_leg]["_deg_peak"] = [deg_peak]

    thresholds = build_leg_thresholds(selected, rest, single_peaks=single_peaks)
    matrix: dict[str, dict] = {}
    for target_leg in LEG_NAMES_6:
        tr = raw_traces[target_leg]
        by_leg_peak = {
            l: round(max(0.0, float(np.max(tr[l][180:380]))), 3)
            for l in LEG_NAMES_6
        }
        tgt_pk = by_leg_peak[target_leg]
        off_pks = [by_leg_peak[l] for l in LEG_NAMES_6 if l != target_leg]
        max_off = max(off_pks) if off_pks else 0.0
        off_ratio = max_off / max(tgt_pk, 1e-6) if tgt_pk > 0.2 else 999.0

        lat = measure_pulse_latencies(
            times,
            tr[target_leg],
            180,
            360,
            on_threshold=thresholds[target_leg]["on_uN"],
            off_threshold=thresholds[target_leg]["off_uN"],
        )
        # Check if any off-target leg tripped its own diagnostic Schmitt trigger during target stim
        off_false_trips = []
        for l in LEG_NAMES_6:
            if l == target_leg:
                continue
            sw_o = HysteresisSwitch(HysteresisSwitchConfig(
                on_threshold=thresholds[l]["on_uN"],
                off_threshold=thresholds[l]["off_uN"],
            ))
            for ti, val in zip(times[180:380], tr[l][180:380]):
                sw_o.update(ti, val)
            if sw_o.n_on_events > 0:
                off_false_trips.append(l)

        matrix[target_leg] = {
            "label": selected[target_leg]["label"],
            "dn_ids": selected[target_leg]["dn_ids"],
            "target_peak_uN": tgt_pk,
            "target_peak_deg": round(float(tr["_deg_peak"][0]), 3),
            "max_off_target_uN": round(max_off, 3),
            "off_target_ratio": round(off_ratio, 3),
            "peak_uN_by_leg": by_leg_peak,
            "off_target_switch_trips": off_false_trips,
            "switch_diag": lat,
        }
    return matrix, thresholds


def run_chord_suite(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    selected: dict[str, dict],
    rest: dict[str, dict[str, float]],
    single_matrix: dict[str, dict],
    thresholds: dict[str, dict[str, float]],
    primary_4: list[str],
    ranked_6: list[str],
    *,
    inject_proprio: bool,
    g_stim_nS: float = 40.0,
) -> dict:
    """Evaluate all 2-key, 3-key, 4-key (on primary_4), plus 5-key and 6-key chords."""
    chord_specs: list[tuple[str, tuple[str, ...]]] = []
    for pair in itertools.combinations(primary_4, 2):
        chord_specs.append((f"2key_{'+'.join(pair)}", pair))
    for trip in itertools.combinations(primary_4, 3):
        chord_specs.append((f"3key_{'+'.join(trip)}", trip))
    chord_specs.append((f"4key_{'+'.join(primary_4)}", tuple(primary_4)))
    chord_specs.append((f"5key_{'+'.join(ranked_6[:5])}", tuple(ranked_6[:5])))
    chord_specs.append(("6key_ALL_6_LEGS", tuple(LEG_NAMES_6)))

    results = {}
    n_pass_strict = 0
    n_pass_hit = 0
    for cname, legs_on in chord_specs:
        _reset_pair(eng, body)
        dn_union = sorted({nid for l in legs_on for nid in selected[l]["dn_ids"]})
        tr = {l: [] for l in LEG_NAMES_6}
        for ti in range(440):
            stim = dn_union if 140 <= ti < 300 else None
            r = _step_pair(eng, body, stim_idx=stim, g_stim_nS=g_stim_nS, inject_proprio=inject_proprio)
            for l in LEG_NAMES_6:
                tr[l].append(r["motor"].leg_physiology[l].ti_flex_force_uN - rest[l]["flex_uN"])

        cmd_hits = []
        cmd_peaks = {}
        cmd_ratios_vs_single = []
        cmd_onsets = {}
        uncmd_trips = []
        uncmd_peaks = {}

        for l in LEG_NAMES_6:
            pk = round(max(0.0, float(np.max(tr[l][140:320]))), 3)
            sw = HysteresisSwitch(HysteresisSwitchConfig(
                on_threshold=thresholds[l]["on_uN"],
                off_threshold=thresholds[l]["off_uN"],
            ))
            for ti in range(140, 330):
                sw.update(ti, tr[l][ti])
            if l in legs_on:
                cmd_peaks[l] = pk
                s_pk = max(single_matrix[l]["target_peak_uN"], 1e-6)
                cmd_ratios_vs_single.append(pk / s_pk)
                if sw.n_on_events > 0:
                    cmd_hits.append(l)
                    cmd_onsets[l] = float(sw.on_times_ms[0] - 140)
                else:
                    cmd_onsets[l] = None
            else:
                uncmd_peaks[l] = pk
                if sw.n_on_events > 0:
                    uncmd_trips.append(l)

        all_hit = len(cmd_hits) == len(legs_on)
        strict_clean = all_hit and (len(uncmd_trips) == 0)
        if all_hit:
            n_pass_hit += 1
        if strict_clean:
            n_pass_strict += 1

        on_vals = [v for v in cmd_onsets.values() if v is not None]
        onset_spread_ms = round(float(max(on_vals) - min(on_vals)), 2) if len(on_vals) >= 2 else 0.0

        results[cname] = {
            "commanded_legs": list(legs_on),
            "k_keys": len(legs_on),
            "n_commanded_hit": len(cmd_hits),
            "all_commanded_hit": all_hit,
            "uncommanded_false_trips": uncmd_trips,
            "strict_clean_chord": strict_clean,
            "mean_peak_retention_vs_single": round(float(np.mean(cmd_ratios_vs_single)), 3),
            "onset_spread_ms": onset_spread_ms,
            "commanded_peaks_uN": cmd_peaks,
            "commanded_onsets_ms": cmd_onsets,
            "uncommanded_peaks_uN": uncmd_peaks,
        }

    return {
        "n_chords_tested": len(chord_specs),
        "n_all_commanded_hit": n_pass_hit,
        "n_strict_clean_zero_crosstalk": n_pass_strict,
        "chords": results,
    }


def run_rapid_tap_sweep(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    selected: dict[str, dict],
    rest: dict[str, dict[str, float]],
    thresholds: dict[str, dict[str, float]],
    legs_to_test: list[str],
    *,
    inject_proprio: bool,
    g_stim_nS: float = 40.0,
) -> dict[str, dict]:
    """Measure true release-verified 1:1 rapid-tap f_max_hz across 2..15 Hz per leg."""
    freqs = [2, 4, 6, 8, 10, 12, 15]
    out: dict[str, dict] = {}

    for leg in legs_to_test:
        dn_ids = selected[leg]["dn_ids"]
        on_th = thresholds[leg]["on_uN"]
        off_th = thresholds[leg]["off_uN"]
        by_f = {}
        f_max_strict = 0
        for hz in freqs:
            period = max(4, int(round(1000.0 / hz)))
            pulse_w = min(28, max(12, int(round(0.38 * period))))
            n_pulses = 5
            lead_ms = 120
            total_ms = lead_ms + n_pulses * period + 120
            _reset_pair(eng, body)
            vals = []
            for ti in range(total_ms):
                in_p = False
                if lead_ms <= ti < lead_ms + n_pulses * period:
                    in_p = ((ti - lead_ms) % period) < pulse_w
                r = _step_pair(eng, body, stim_idx=dn_ids if in_p else None, g_stim_nS=g_stim_nS, inject_proprio=inject_proprio)
                vals.append(r["motor"].leg_physiology[leg].ti_flex_force_uN - rest[leg]["flex_uN"])

            sw = HysteresisSwitch(HysteresisSwitchConfig(on_threshold=on_th, off_threshold=off_th))
            for ti in range(lead_ms, total_ms):
                sw.update(ti, vals[ti])

            # Measure per-cycle peak and inter-pulse trough modulation depth
            cyc_peaks = []
            cyc_troughs = []
            cyc_hits = 0
            for p_i in range(n_pulses):
                t0 = lead_ms + p_i * period
                t1 = min(total_ms, t0 + period)
                seg = vals[t0:t1]
                pk_i = float(np.max(seg))
                cyc_peaks.append(pk_i)
                half = t0 + period // 2
                tr_i = float(np.min(vals[half:min(total_ms, t1 + 10)]))
                if p_i < n_pulses - 1:
                    cyc_troughs.append(tr_i)
                if pk_i >= on_th and tr_i <= off_th:
                    cyc_hits += 1

            mean_pk = float(np.mean(cyc_peaks)) if cyc_peaks else 0.0
            mean_tr = float(np.mean(cyc_troughs)) if cyc_troughs else 0.0
            mod_depth = (mean_pk - mean_tr) / max(mean_pk, 1e-6) if mean_pk > 0.2 else 0.0
            per_pulse_hit_rate = cyc_hits / float(n_pulses)
            # Strict 1:1 requires exact 5 ON detections AND at least 4 clean OFF releases between taps!
            faithful = (sw.n_on_events == n_pulses) and (len(sw.off_times_ms) >= n_pulses - 1)
            if faithful:
                f_max_strict = hz

            by_f[f"{hz}Hz"] = {
                "pulse_width_ms": pulse_w,
                "period_ms": period,
                "n_expected": n_pulses,
                "n_detected_on": sw.n_on_events,
                "n_detected_off": len(sw.off_times_ms),
                "mean_peak_uN": round(mean_pk, 3),
                "mean_trough_uN": round(mean_tr, 3),
                "modulation_depth": round(mod_depth, 3),
                "per_pulse_hit_rate": round(per_pulse_hit_rate, 3),
                "faithful_1to1_with_release": faithful,
            }
        out[leg] = {
            "label": selected[leg]["label"],
            "f_max_hz": f_max_strict,
            "by_freq": by_f,
        }
        print(f"  [RapidTap {leg} proprio={inject_proprio}] f_max_hz = {f_max_strict:2d} Hz")

    return out


def run_stream_and_hold_plus_tap(
    eng: MaleCNSEngine,
    body: MuJoCoFlyBodyPort,
    selected: dict[str, dict],
    rest: dict[str, dict[str, float]],
    thresholds: dict[str, dict[str, float]],
    primary_4: list[str],
    *,
    inject_proprio: bool,
    g_stim_nS: float = 40.0,
) -> dict:
    """Test (A) 8-note 4-key staggered roll (60 ms IOI = 16.7 notes/s) & (B) Hold K1 + Tap K2/K3/K4."""
    # (A) 8-note 4-key roll: K1, K2, K3, K4, K1, K2, K3, K4 every 60 ms (26 ms pulse)
    ioi_ms = 60
    pw_ms = 26
    schedule = [(120 + k * ioi_ms, primary_4[k % 4]) for k in range(8)]
    total_roll_ms = 120 + 8 * ioi_ms + 140

    _reset_pair(eng, body)
    tr_roll = {l: [] for l in LEG_NAMES_6}
    for ti in range(total_roll_ms):
        active_dns: list[int] = []
        for t0, leg in schedule:
            if t0 <= ti < t0 + pw_ms:
                active_dns.extend(selected[leg]["dn_ids"])
        r = _step_pair(eng, body, stim_idx=active_dns if active_dns else None, g_stim_nS=g_stim_nS, inject_proprio=inject_proprio)
        for l in LEG_NAMES_6:
            tr_roll[l].append(r["motor"].leg_physiology[l].ti_flex_force_uN - rest[l]["flex_uN"])

    switches_roll = {
        l: HysteresisSwitch(HysteresisSwitchConfig(
            on_threshold=thresholds[l]["on_uN"],
            off_threshold=thresholds[l]["off_uN"],
        ))
        for l in primary_4
    }
    for ti in range(110, total_roll_ms):
        for l in primary_4:
            switches_roll[l].update(ti, tr_roll[l][ti])

    detected_notes = sorted(
        [(t_on, l) for l in primary_4 for t_on in switches_roll[l].on_times_ms],
        key=lambda x: x[0],
    )
    latencies_roll = []
    matched_notes = 0
    for t_sched, leg_sched in schedule:
        matches = [t_on for t_on, l_det in detected_notes if l_det == leg_sched and 0 <= (t_on - t_sched) <= 65]
        if matches:
            matched_notes += 1
            latencies_roll.append(float(matches[0] - t_sched))

    roll_summary = {
        "primary_4_keys": primary_4,
        "ioi_ms": ioi_ms,
        "effective_stream_actions_per_s": round(1000.0 / ioi_ms, 2),
        "n_scheduled_notes": len(schedule),
        "n_matched_notes": matched_notes,
        "n_total_detected_on": len(detected_notes),
        "detected_sequence": [l for _, l in detected_notes],
        "expected_sequence": [l for _, l in schedule],
        "exact_order_match": [l for _, l in detected_notes] == [l for _, l in schedule],
        "mean_onset_latency_ms": round(float(np.mean(latencies_roll)), 2) if latencies_roll else None,
        "onset_jitter_std_ms": round(float(np.std(latencies_roll)), 2) if len(latencies_roll) >= 2 else 0.0,
    }

    # (B) Hold K1 (t=120..520 ms, 25 Hz descending burst train: 26 ms ON / 14 ms OFF)
    #     while tapping K2 (t=180), K3 (t=290), K4 (t=400)
    hold_leg = primary_4[0]
    tap_schedule = [(180, primary_4[1]), (290, primary_4[2]), (400, primary_4[3])]
    total_ht_ms = 640
    _reset_pair(eng, body)
    tr_ht = {l: [] for l in LEG_NAMES_6}
    for ti in range(total_ht_ms):
        active_dns = []
        if 120 <= ti < 520 and ((ti - 120) % 40) < 28:
            active_dns.extend(selected[hold_leg]["dn_ids"])
        for t0, tleg in tap_schedule:
            if t0 <= ti < t0 + 28:
                active_dns.extend(selected[tleg]["dn_ids"])
        r = _step_pair(eng, body, stim_idx=active_dns if active_dns else None, g_stim_nS=g_stim_nS, inject_proprio=inject_proprio)
        for l in LEG_NAMES_6:
            tr_ht[l].append(r["motor"].leg_physiology[l].ti_flex_force_uN - rest[l]["flex_uN"])

    hold_diag = measure_pulse_latencies(
        list(range(total_ht_ms)),
        tr_ht[hold_leg],
        120,
        520,
        on_threshold=thresholds[hold_leg]["on_uN"],
        off_threshold=thresholds[hold_leg]["off_uN"],
    )
    tap_hits = {}
    for t0, tleg in tap_schedule:
        sw_t = HysteresisSwitch(HysteresisSwitchConfig(
            on_threshold=thresholds[tleg]["on_uN"],
            off_threshold=thresholds[tleg]["off_uN"],
        ))
        for ti in range(120, total_ht_ms):
            sw_t.update(ti, tr_ht[tleg][ti])
        tap_hits[tleg] = {
            "n_detected_on": sw_t.n_on_events,
            "n_detected_off": len(sw_t.off_times_ms),
            "onset_latency_ms": float(sw_t.on_times_ms[0] - t0) if sw_t.on_times_ms else None,
            "clean_1to1_tap": (sw_t.n_on_events == 1 and len(sw_t.off_times_ms) >= 1),
        }

    hold_plus_tap = {
        "hold_leg": hold_leg,
        "hold_duration_ms": 400,
        "hold_fraction": round(float(hold_diag["hold_fraction"]), 3),
        "hold_onset_ms": hold_diag["onset_latency_ms"],
        "hold_release_ms": hold_diag["release_latency_ms"],
        "concurrent_taps": tap_hits,
        "all_concurrent_taps_clean": all(d["clean_1to1_tap"] for d in tap_hits.values()),
    }

    return {
        "staggered_4key_roll_60ms": roll_summary,
        "hold_plus_concurrent_3key_taps": hold_plus_tap,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="full_malecns")
    ap.add_argument("--trace", default="experiments/results/phase2_motor/connectome_trace_full_malecns.json")
    ap.add_argument("--out", default="experiments/results/phase2_motor/full_malecns_chord_and_tap_bench.json")
    ap.add_argument("--g-stim-ns", type=float, default=40.0)
    args = ap.parse_args()

    t_start = time.perf_counter()
    trace = json.loads(Path(args.trace).read_text(encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"=== Loading {args.preset} (N={trace['num_neurons']}) + mujoco_treadmill on {dev} ===")
    eng = MaleCNSEngine(preset=args.preset, device=dev)
    body = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_treadmill")

    print("\n[1/5] Measuring resting baseline & FeCO/CS noise floor (closed-loop & pure neural)...")
    rest_closed = measure_rest_noise(eng, body, inject_proprio=True)
    rest_neural = measure_rest_noise(eng, body, inject_proprio=False)
    for l in LEG_NAMES_6:
        print(
            f"  {l}: closed_mean={rest_closed[l]['flex_uN']:5.2f}uN (std={rest_closed[l]['flex_std_uN']:.3f}, max_exc={rest_closed[l]['flex_max_excursion_uN']:.2f}) | "
            f"neural_std={rest_neural[l]['flex_std_uN']:.3f}uN"
        )

    print("\n[2/5] Screening EM-traced unilateral DNs across all 6 legs...")
    selected_dns, all_screened = screen_6leg_unilateral_dns(
        eng, body, trace, rest_closed, g_stim_nS=args.g_stim_ns
    )

    print("\n[3/5] Running 6x6 single-leg selectivity & latency matrices (closed-loop & pure neural)...")
    single_closed, th_closed = run_single_leg_matrix(
        eng, body, selected_dns, rest_closed, inject_proprio=True, g_stim_nS=args.g_stim_ns
    )
    single_neural, th_neural = run_single_leg_matrix(
        eng, body, selected_dns, rest_neural, inject_proprio=False, g_stim_nS=args.g_stim_ns
    )

    # Rank all 6 legs by closed-loop SNR (peak / rest_noise_floor), penalizing excess off-target switch trips
    def _leg_rank_key(l: str) -> tuple[int, float]:
        has_onset = 1 if single_closed[l]["switch_diag"]["onset_latency_ms"] is not None else 0
        snr = single_closed[l]["target_peak_uN"] / th_closed[l]["rest_noise_floor_uN"]
        adj_snr = snr / (1.0 + 0.75 * len(single_closed[l]["off_target_switch_trips"]))
        return (has_onset, adj_snr)

    ranked_6 = sorted(LEG_NAMES_6, key=_leg_rank_key, reverse=True)
    primary_4 = ranked_6[:4]
    print(f"  Ranked 6-leg motor basis: {ranked_6}")
    print(f"  Primary 4-key basis     : {primary_4}")
    for l in LEG_NAMES_6:
        sc = single_closed[l]
        sn = single_neural[l]
        snr_c = sc["target_peak_uN"] / th_closed[l]["rest_noise_floor_uN"]
        print(
            f"  {l}: dF_closed={sc['target_peak_uN']:6.2f}uN (SNR={snr_c:.2f}, trips={sc['off_target_switch_trips']}) | "
            f"dF_neural={sn['target_peak_uN']:6.2f}uN (trips={sn['off_target_switch_trips']}) | "
            f"onset={sc['switch_diag']['onset_latency_ms']}ms rel={sc['switch_diag']['release_latency_ms']}ms"
        )

    print("\n[4/5] Running 2-key, 3-key, 4-key, 5-key & 6-key simultaneous chord suites...")
    chords_closed = run_chord_suite(
        eng, body, selected_dns, rest_closed, single_closed, th_closed,
        primary_4, ranked_6, inject_proprio=True, g_stim_nS=args.g_stim_ns,
    )
    chords_neural = run_chord_suite(
        eng, body, selected_dns, rest_neural, single_neural, th_neural,
        primary_4, ranked_6, inject_proprio=False, g_stim_nS=args.g_stim_ns,
    )
    print(
        f"  Chords (closed-loop): all_hit={chords_closed['n_all_commanded_hit']}/{chords_closed['n_chords_tested']}, "
        f"strict_zero_crosstalk={chords_closed['n_strict_clean_zero_crosstalk']}/{chords_closed['n_chords_tested']}"
    )
    print(
        f"  Chords (pure neural): all_hit={chords_neural['n_all_commanded_hit']}/{chords_neural['n_chords_tested']}, "
        f"strict_zero_crosstalk={chords_neural['n_strict_clean_zero_crosstalk']}/{chords_neural['n_chords_tested']}"
    )

    print("\n[5/5] Running rapid-tap repetition sweep (2..15 Hz) & staggered stream / hold+tap assays...")
    taps_closed = run_rapid_tap_sweep(
        eng, body, selected_dns, rest_closed, th_closed, LEG_NAMES_6,
        inject_proprio=True, g_stim_nS=args.g_stim_ns,
    )
    taps_neural = run_rapid_tap_sweep(
        eng, body, selected_dns, rest_neural, th_neural, primary_4,
        inject_proprio=False, g_stim_nS=args.g_stim_ns,
    )
    streams_closed = run_stream_and_hold_plus_tap(
        eng, body, selected_dns, rest_closed, th_closed, primary_4,
        inject_proprio=True, g_stim_nS=args.g_stim_ns,
    )
    streams_neural = run_stream_and_hold_plus_tap(
        eng, body, selected_dns, rest_neural, th_neural, primary_4,
        inject_proprio=False, g_stim_nS=args.g_stim_ns,
    )

    vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1) if torch.cuda.is_available() else 0.0
    elapsed_s = round(time.perf_counter() - t_start, 2)

    report = {
        "version": "1.5.1",
        "benchmark": "full_malecns_chord_and_rapid_tap",
        "preset": args.preset,
        "num_neurons": int(eng.num_neurons),
        "device": dev,
        "body": "mujoco_treadmill",
        "g_stim_nS": args.g_stim_ns,
        "peak_vram_mb": vram_mb,
        "wall_time_s": elapsed_s,
        "ranked_6_leg_basis": ranked_6,
        "primary_4_key_basis": primary_4,
        "selected_unilateral_dns": selected_dns,
        "all_screened_candidates": all_screened,
        "rest_baseline": {
            "closed_loop_proprio": rest_closed,
            "pure_neural_no_proprio": rest_neural,
        },
        "diagnostic_schmitt_thresholds_uN": {
            "closed_loop_proprio": th_closed,
            "pure_neural_no_proprio": th_neural,
        },
        "single_leg_6x6_matrix": {
            "closed_loop_proprio": single_closed,
            "pure_neural_no_proprio": single_neural,
        },
        "chord_suite": {
            "closed_loop_proprio": chords_closed,
            "pure_neural_no_proprio": chords_neural,
        },
        "rapid_tap_sweep": {
            "closed_loop_proprio_all_6": taps_closed,
            "pure_neural_primary_4": taps_neural,
        },
        "stream_and_hold_plus_tap": {
            "closed_loop_proprio": streams_closed,
            "pure_neural_no_proprio": streams_neural,
        },
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (VRAM={vram_mb} MB, wall={elapsed_s} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
