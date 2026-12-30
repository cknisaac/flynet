"""Phase 3 (v1.5.1): Retinal-only Visual-to-Motor Validation.

Every final experiment enters STRICTLY through retinal pixel frames (`vision=...`).
Traces neural activity through:
  R1-R8 photoreceptors -> Optic Lobe -> VPNs (LC4/6/9/10/11/12/15/16/18/21, LPLC2, HS, VS, MeTu, aMe12)
  -> Mushroom Body visual KCs (KCg-d, KCab-p, KCg-s1..4) & Central Complex (TuBu/ER/EPG/PFL)
  -> Leg-selective DNs (DNpe025, DNge036, DNg54, DNg101, DNa02, GF/DNp01)
  -> VNC -> Leg MNs -> Continuous LegPhysiology.

Includes blank, pixel-shuffled, opposite-direction, receding, background-only, and
optic-lobe/VPN silencing controls. Explicitly distinguishes innate visual reflexes from
untrained arbitrary visual-to-leg mappings.

Saves `experiments/results/phase3_visual_motor/visual_motor_validation.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import stimuli as S  # noqa: E402

from flynet import FlyNet  # noqa: E402
from flynet.data.loader import LEG_NAMES_6  # noqa: E402


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _lat_index(l_val: float, r_val: float) -> float:
    den = abs(l_val) + abs(r_val)
    if den < 1e-8:
        return 0.0
    return float((l_val - r_val) / den)


def _gather_groups(fly: FlyNet) -> dict[str, np.ndarray]:
    e = fly.engine
    t = e.tables_np
    ct = np.asarray(t["cell_types"]).astype(str)
    sides = np.asarray(t["sides"]).astype(str)

    def _m(prefixes: tuple[str, ...], side: str | None = None) -> np.ndarray:
        mask = np.array([any(s.startswith(p) for p in prefixes) for s in ct], dtype=bool)
        if side is not None:
            mask &= (sides == side)
        return np.where(mask)[0]

    return {
        "ol_sensory": e.resolve_indices("OL_sensory") if hasattr(e, "resolve_indices") else np.empty(0, dtype=np.int64),
        "lc4_l": _m(("LC4",), "L"),
        "lc4_r": _m(("LC4",), "R"),
        "lplc2_l": _m(("LPLC2",), "L"),
        "lplc2_r": _m(("LPLC2",), "R"),
        "lc10_l": _m(("LC10",), "L"),
        "lc10_r": _m(("LC10",), "R"),
        "lc11_l": _m(("LC11",), "L"),
        "lc11_r": _m(("LC11",), "R"),
        "hs_l": _m(("HS",), "L"),
        "hs_r": _m(("HS",), "R"),
        "vs_l": _m(("VS",), "L"),
        "vs_r": _m(("VS",), "R"),
        "metu": _m(("MeTu",)),
        "ame12": _m(("aMe12",)),
        "kc_vis": _m(("KCg-d", "KCab-p", "KCg-s")),
        "kc_gd": _m(("KCg-d",)),
        "kc_abp": _m(("KCab-p",)),
        "tubu": _m(("TuBu",)),
        "er": _m(("ER",)),
        "epg": _m(("EPG",)),
        "pfl": _m(("PFL",)),
        "gf": _m(("DNp01",)),
        "dna02_l": _m(("DNa02",), "L"),
        "dna02_r": _m(("DNa02",), "R"),
        "dnpe025": _m(("DNpe025",)),
        "dnge036": _m(("DNge036",)),
        "dng54": _m(("DNg54",)),
        "dng101": _m(("DNg101",)),
    }


def _run_trial(
    fly: FlyNet,
    groups: dict[str, np.ndarray],
    vpn_idx: np.ndarray,
    kc_vis_idx: np.ndarray,
    frame_fn,
    duration_ms: int = 180,
    settle_ms: int = 60,
    *,
    silence_idx: np.ndarray | None = None,
    step_ms: int = 5,
) -> dict:
    fly.reset()
    n = fly.engine.num_neurons
    sp_tot = np.zeros(n, dtype=np.float64)
    sp_post = np.zeros(n, dtype=np.float64)
    n_post_steps = 0
    leg_force_peak = {l: 0.0 for l in LEG_NAMES_6}
    leg_force_sum = {l: 0.0 for l in LEG_NAMES_6}
    leg_deg_delta = {l: 0.0 for l in LEG_NAMES_6}
    gf_first_ms = None
    vis_active_ms = 0
    total_ms = settle_ms + duration_ms

    # Baseline leg pose from first settle step
    base_deg = None
    for t_ms in range(0, total_ms, step_ms):
        in_stim = t_ms >= settle_ms
        frame = frame_fn(t_ms - settle_ms) if in_stim else S.blank_frame(16)
        if silence_idx is not None and silence_idx.size > 0:
            fly.engine.add_external_conductance(silence_idx, g_inh_nS=300.0)
        res = fly.step(step_ms=step_ms, vision=frame)
        # Approximate step spikes from engine.last_spikes (1 ms snapshot) * step_ms
        last_sp = fly.engine.last_spikes.detach().cpu().numpy().astype(np.float64)
        sp_tot += last_sp
        if in_stim:
            sp_post += last_sp
            n_post_steps += 1
            if kc_vis_idx.size > 0 and last_sp[kc_vis_idx].sum() > 0:
                vis_active_ms += step_ms
            if gf_first_ms is None and groups["gf"].size > 0 and last_sp[groups["gf"]].sum() > 0:
                gf_first_ms = t_ms - settle_ms
            for l in LEG_NAMES_6:
                lp = res.motor.leg_physiology.get(l)
                if lp is None:
                    continue
                if base_deg is None:
                    base_deg = {ll: res.motor.leg_physiology[ll].ft_angle_rad for ll in LEG_NAMES_6}
                leg_force_peak[l] = max(leg_force_peak[l], lp.ti_flex_force_uN)
                leg_force_sum[l] += lp.ti_flex_force_uN
                leg_deg_delta[l] = max(leg_deg_delta[l], abs(np.degrees(lp.ft_angle_rad - base_deg[l])))

    denom_s = max(1e-6, n_post_steps * 0.001)  # normalized per sample step-ms
    grp_hz = {}
    for k, idx in groups.items():
        if idx.size == 0:
            grp_hz[k] = 0.0
        else:
            grp_hz[k] = round(float(sp_post[idx].mean() / denom_s), 3)

    vpn_vec = sp_post[vpn_idx].copy() if vpn_idx.size > 0 else np.zeros(1)
    kc_vec = sp_post[kc_vis_idx].copy() if kc_vis_idx.size > 0 else np.zeros(1)
    return {
        "group_hz": grp_hz,
        "vpn_vec": vpn_vec,
        "kc_vec": kc_vec,
        "vis_kc_active_ms": vis_active_ms,
        "gf_latency_ms": gf_first_ms,
        "leg_force_mean_uN": {l: round(leg_force_sum[l] / max(1, n_post_steps), 3) for l in LEG_NAMES_6},
        "leg_force_peak_uN": {l: round(leg_force_peak[l], 3) for l in LEG_NAMES_6},
        "leg_deg_delta": {l: round(leg_deg_delta[l], 3) for l in LEG_NAMES_6},
    }


def run_preset(preset: str, device: str) -> dict:
    print(f"\n=== Phase 3 Visual-Motor Validation: preset={preset} device={device} ===")
    fly = FlyNet(
        preset=preset,
        body="vnc_motor",
        device=device,
        seed=42,
        step_ms=5,
        plasticity=False,
        enable_3d_dendrites=True,
    )
    groups = _gather_groups(fly)
    vpn_idx = np.unique(np.concatenate([groups[k] for k in ("lc4_l", "lc4_r", "lplc2_l", "lplc2_r", "lc10_l", "lc10_r", "lc11_l", "lc11_r", "hs_l", "hs_r", "vs_l", "vs_r", "metu", "ame12") if groups[k].size > 0]))
    kc_vis_idx = groups["kc_vis"]
    print(f"  N={fly.num_neurons}, n_vpn={vpn_idx.size}, n_kc_vis={kc_vis_idx.size}, n_kc_gd={groups['kc_gd'].size}, n_kc_abp={groups['kc_abp'].size}")

    def _trial(fn, dur=180, sil=None):
        return _run_trial(fly, groups, vpn_idx, kc_vis_idx, fn, duration_ms=dur, settle_ms=40, silence_idx=sil, step_ms=5)

    # 1. Blank & shuffled controls
    t_blank = _trial(lambda t: S.blank_frame(16))
    t_shuf = _trial(lambda t: S.shuffled_frame(S.stationary_target("left"), seed=17 + t // 10))

    # 2. Spatial L vs R stationary targets (with 2 repeats for reliability)
    t_left_1 = _trial(lambda t: S.stationary_target("left"))
    t_left_2 = _trial(lambda t: S.stationary_target("left"))
    t_right = _trial(lambda t: S.stationary_target("right"))

    # 3. Directional drifting gratings
    t_gr_r = _trial(lambda t: S.drifting_grating(t, direction="right"))
    t_gr_l = _trial(lambda t: S.drifting_grating(t, direction="left"))
    t_gr_u = _trial(lambda t: S.drifting_grating(t, direction="up"))
    t_gr_d = _trial(lambda t: S.drifting_grating(t, direction="down"))

    # 4. Looming vs receding disc
    t_loom = _trial(lambda t: S.looming_disc(t, 180, receding=False), dur=180)
    t_rec = _trial(lambda t: S.looming_disc(t, 180, receding=True), dur=180)

    # 5. Variable duration moving bar
    t_bar_50 = _trial(lambda t: S.moving_bar(t, direction="right"), dur=50)
    t_bar_150 = _trial(lambda t: S.moving_bar(t, direction="right"), dur=150)
    t_bar_300 = _trial(lambda t: S.moving_bar(t, direction="right"), dur=300)

    # 6. Distractor / background motion
    t_bg_only = _trial(lambda t: S.drifting_grating(t, direction="right", contrast=0.25, mean_lum=64.0))
    t_tgt_bg = _trial(lambda t: S.target_with_distractor(t, side="left"))

    # 7. Optic / VPN silencing control during looming
    t_loom_sil = _trial(lambda t: S.looming_disc(t, 180, receding=False), dur=180, sil=vpn_idx)

    # Compute metrics
    r_repeat_vpn = _cos(t_left_1["vpn_vec"], t_left_2["vpn_vec"])
    r_repeat_kc = _cos(t_left_1["kc_vec"], t_left_2["kc_vec"])
    cos_lr_vpn = _cos(t_left_1["vpn_vec"], t_right["vpn_vec"])
    cos_lr_kc = _cos(t_left_1["kc_vec"], t_right["kc_vec"])
    cos_dir_lr = _cos(t_gr_r["vpn_vec"], t_gr_l["vpn_vec"])
    cos_dir_ud = _cos(t_gr_u["vpn_vec"], t_gr_d["vpn_vec"])

    # Lateralization on LC10/LC11/HS
    l_sum_L = t_left_1["group_hz"]["lc10_l"] + t_left_1["group_hz"]["lc11_l"] + t_left_1["group_hz"]["hs_l"]
    l_sum_R = t_left_1["group_hz"]["lc10_r"] + t_left_1["group_hz"]["lc11_r"] + t_left_1["group_hz"]["hs_r"]
    r_sum_L = t_right["group_hz"]["lc10_l"] + t_right["group_hz"]["lc11_l"] + t_right["group_hz"]["hs_l"]
    r_sum_R = t_right["group_hz"]["lc10_r"] + t_right["group_hz"]["lc11_r"] + t_right["group_hz"]["hs_r"]
    lat_L_stim = _lat_index(l_sum_L, l_sum_R)
    lat_R_stim = _lat_index(r_sum_L, r_sum_R)

    # Baseline-subtracted (evoked vs blank) object-VPN (LC10+LC11) lateralization
    b_lc10_l = t_blank["group_hz"]["lc10_l"]
    b_lc10_r = t_blank["group_hz"]["lc10_r"]
    b_lc11_l = t_blank["group_hz"]["lc11_l"]
    b_lc11_r = t_blank["group_hz"]["lc11_r"]
    ev_l_L = max(0.0, t_left_1["group_hz"]["lc10_l"] - b_lc10_l) + max(0.0, t_left_1["group_hz"]["lc11_l"] - b_lc11_l)
    ev_l_R = max(0.0, t_left_1["group_hz"]["lc10_r"] - b_lc10_r) + max(0.0, t_left_1["group_hz"]["lc11_r"] - b_lc11_r)
    ev_r_L = max(0.0, t_right["group_hz"]["lc10_l"] - b_lc10_l) + max(0.0, t_right["group_hz"]["lc11_l"] - b_lc11_l)
    ev_r_R = max(0.0, t_right["group_hz"]["lc10_r"] - b_lc10_r) + max(0.0, t_right["group_hz"]["lc11_r"] - b_lc11_r)
    lat_evoked_L = _lat_index(ev_l_L, ev_l_R)
    lat_evoked_R = _lat_index(ev_r_L, ev_r_R)

    loom_score = t_loom["group_hz"]["lc4_l"] + t_loom["group_hz"]["lc4_r"] + t_loom["group_hz"]["lplc2_l"] + t_loom["group_hz"]["lplc2_r"]
    rec_score = t_rec["group_hz"]["lc4_l"] + t_rec["group_hz"]["lc4_r"] + t_rec["group_hz"]["lplc2_l"] + t_rec["group_hz"]["lplc2_r"]
    loom_sil_score = t_loom_sil["group_hz"]["lc4_l"] + t_loom_sil["group_hz"]["lc4_r"] + t_loom_sil["group_hz"]["lplc2_l"] + t_loom_sil["group_hz"]["lplc2_r"]

    # Distractor robustness: cosine similarity of (tgt+bg - bg_only) vs (clean_tgt - blank)
    d_clean = np.maximum(0.0, t_left_1["vpn_vec"] - t_blank["vpn_vec"])
    d_dist = np.maximum(0.0, t_tgt_bg["vpn_vec"] - t_bg_only["vpn_vec"])
    distractor_cos = _cos(d_clean, d_dist)

    # Pairwise stimulus discrimination across 6 distinct stimuli
    vecs_vpn = [t_left_1["vpn_vec"], t_right["vpn_vec"], t_gr_r["vpn_vec"], t_gr_l["vpn_vec"], t_loom["vpn_vec"], t_shuf["vpn_vec"]]
    cross_sims = [_cos(vecs_vpn[i], vecs_vpn[j]) for i in range(len(vecs_vpn)) for j in range(i + 1, len(vecs_vpn))]
    mean_cross_cos = float(np.mean(cross_sims))

    # Untrained arbitrary visual->single-leg check (T1_L vs T1_R delta)
    arb_left_t1_diff = t_left_1["leg_force_mean_uN"]["T1_L"] - t_left_1["leg_force_mean_uN"]["T1_R"]
    arb_right_t1_diff = t_right["leg_force_mean_uN"]["T1_L"] - t_right["leg_force_mean_uN"]["T1_R"]

    def _strip(d: dict) -> dict:
        return {k: v for k, v in d.items() if k not in ("vpn_vec", "kc_vec")}

    summary = {
        "preset": preset,
        "device": device,
        "num_neurons": int(fly.num_neurons),
        "n_vpn": int(vpn_idx.size),
        "n_kc_vis": int(kc_vis_idx.size),
        "metrics": {
            "repeat_reliability_cos_vpn": round(r_repeat_vpn, 3),
            "repeat_reliability_cos_kc_vis": round(r_repeat_kc, 3),
            "spatial_lat_left_stim": round(lat_L_stim, 3),
            "spatial_lat_right_stim": round(lat_R_stim, 3),
            "spatial_lat_evoked_left_stim": round(lat_evoked_L, 3),
            "spatial_lat_evoked_right_stim": round(lat_evoked_R, 3),
            "spatial_cos_lr_vpn": round(cos_lr_vpn, 3),
            "spatial_cos_lr_kc_vis": round(cos_lr_kc, 3),
            "dir_cos_lr_vpn": round(cos_dir_lr, 3),
            "dir_cos_ud_vpn": round(cos_dir_ud, 3),
            "loom_lc4_lplc2_hz_sum": round(loom_score, 3),
            "recede_lc4_lplc2_hz_sum": round(rec_score, 3),
            "loom_silenced_hz_sum": round(loom_sil_score, 3),
            "loom_over_recede_ratio": round(loom_score / max(rec_score, 1e-3), 3),
            "mean_cross_stimulus_cos_vpn": round(mean_cross_cos, 3),
            "distractor_target_alignment_cos": round(distractor_cos, 3),
            "dur_vis_kc_active_ms": {
                "50ms": t_bar_50["vis_kc_active_ms"],
                "150ms": t_bar_150["vis_kc_active_ms"],
                "300ms": t_bar_300["vis_kc_active_ms"],
            },
            "untrained_arb_left_t1_diff_uN": round(arb_left_t1_diff, 3),
            "untrained_arb_right_t1_diff_uN": round(arb_right_t1_diff, 3),
        },
        "trials": {
            "blank": _strip(t_blank),
            "shuffled": _strip(t_shuf),
            "target_left": _strip(t_left_1),
            "target_right": _strip(t_right),
            "grating_right": _strip(t_gr_r),
            "grating_left": _strip(t_gr_l),
            "grating_up": _strip(t_gr_u),
            "grating_down": _strip(t_gr_d),
            "looming": _strip(t_loom),
            "receding": _strip(t_rec),
            "looming_vpn_silenced": _strip(t_loom_sil),
            "target_plus_distractor": _strip(t_tgt_bg),
            "bg_only": _strip(t_bg_only),
        },
    }
    print("  metrics:", json.dumps(summary["metrics"], indent=2))
    del fly
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=["fast_75k", "full_malecns"])
    ap.add_argument("--out", default="experiments/results/phase3_visual_motor/visual_motor_validation.json")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    results = {p: run_preset(p, dev) for p in args.presets}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"version": "1.5.1", "phase": "phase3_visual_motor", "results": results}, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
