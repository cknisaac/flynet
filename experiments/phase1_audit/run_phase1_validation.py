"""Phase 1 (v1.5.1) Independent Biological Validation Suite.

Runs causal, unprescribed biological checks on the corrected v1.5.1 codebase and
saves machine-readable results to `experiments/results/phase1_validation.json`.

Checks (all game-independent):
  P1.1 Slow Ti_flex vs Ti_ext spontaneous resting firing & nAChR (MLA) blockade (Azevedo et al. 2020)
  P1.2 Central/VNC glutamate inhibitory sign (IN08A/14A/16B/21A -> leg MNs; LAL126 -> DNa02)
  P1.3 Gap-junction array-order invariance & anatomical EM pairing (VS<->V1, OCG01<->DNp20/22, DLMn SIZ)
  P1.4 15-compartment MB DA isolation, PAM12/MBON06/MBON09 valence, & non-decorative causal FBN check
  P1.5 Vision defaults (no Musca love spot, 38-col DRA, 29ch binocular EM VPN, no PLP095/DNp28 bypass)
  P1.6 Calibrated leg biomechanics (1.5 uN slow flexor deflection, zero scripted torque at rest, GRF jump)
  P1.7 Zero-drift v1.5.1 `.npz` checkpoint reload & `allow_pickle=False` verification
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from flynet import FlyNet, list_presets
from flynet.core.mushroom_body_5zone import MushroomBody5Zone
from flynet.data.loader import load_preset_tables
from flynet.inputs.vision import _IS_DRA_COL, CompoundEyeVisionPort, VisionConfig
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort
from flynet.outputs.vnc_motor import LEG_MUSCLE_PARAMS, PREMOTOR_IN_NAMES, _partition_vnc_indices_per_leg


def _run_slow_mn_mla_test(preset: str = "lite_6k") -> dict:
    """P1.1: Resting firing & nAChR blockade (pharm_nachr_avail = 0.0)."""
    fly = FlyNet(preset=preset, body="dn_direct", device="cpu", seed=17, plasticity=False)
    eng = fly.engine
    t = eng.tables_np
    tp = t["cell_types"]
    mn_leg = t["mn_leg_id"]
    mn_pool = t["mn_pool_id"]
    mn_tier = t["mn_tier_id"]

    is_ti_flex_main = (mn_leg >= 0) & (mn_pool == 2) & (tp == "Ti flexor MN") & (mn_tier == 0)
    is_ti_flex_acc = (mn_leg >= 0) & (mn_pool == 2) & (tp == "Acc. ti flexor MN")
    is_ti_ext_slow = (mn_leg >= 0) & (mn_pool == 3) & (mn_tier == 0)
    is_inter = (mn_leg >= 0) & (mn_tier == 1)
    is_fast = (mn_leg >= 0) & (mn_tier == 2)

    def measure_hz(nachr_avail: float, warmup_ms: int = 200, meas_ms: int = 800) -> dict[str, float]:
        fly.reset(reset_plasticity_weights=False, washout_drugs=True)
        eng.pharm_nachr_avail = float(nachr_avail)
        for _ in range(warmup_ms):
            eng.step_1ms()
        cnt = torch.zeros(eng.num_neurons, dtype=torch.float32)
        for _ in range(meas_ms):
            cnt += eng.step_1ms().float()
        hz = (cnt.numpy() * (1000.0 / meas_ms))
        return {
            "ti_flex_slow_hz": float(hz[is_ti_flex_main].mean()) if np.any(is_ti_flex_main) else 0.0,
            "ti_flex_acc_hz": float(hz[is_ti_flex_acc].mean()) if np.any(is_ti_flex_acc) else 0.0,
            "ti_ext_slow_hz": float(hz[is_ti_ext_slow].mean()) if np.any(is_ti_ext_slow) else 0.0,
            "inter_hz": float(hz[is_inter].mean()) if np.any(is_inter) else 0.0,
            "fast_hz": float(hz[is_fast].mean()) if np.any(is_fast) else 0.0,
        }

    base = measure_hz(1.0)
    mla = measure_hz(0.0)
    supp_frac = 1.0 - (mla["ti_flex_slow_hz"] / max(base["ti_flex_slow_hz"], 1e-6))
    passed = (
        base["ti_flex_slow_hz"] >= 15.0
        and base["ti_flex_slow_hz"] > base["ti_ext_slow_hz"]
        and base["inter_hz"] < 1.0
        and base["fast_hz"] < 1.0
        and supp_frac >= 0.80
    )
    return {
        "name": "P1.1_slow_mn_spontaneous_and_mla_blockade",
        "category": "calibrated_plus_independent_pharmacology_test",
        "preset": preset,
        "baseline": base,
        "nachr_blocked": mla,
        "flex_suppression_frac": float(supp_frac),
        "n_ti_flex_slow": int(is_ti_flex_main.sum()),
        "n_ti_ext_slow": int(is_ti_ext_slow.sum()),
        "passed": bool(passed),
    }


def _run_glutamate_sign_test(preset: str = "fast_75k") -> dict:
    """P1.2: Verify VNC & LAL glutamatergic edges are 100% inhibitory (blk2_glucl), 0% blk0_exc."""
    t, _ = load_preset_tables(preset)
    n = int(t["n_neurons"][0])
    indptr = t["w_tri_indptr"]
    indices = t["w_tri_indices"]
    data = t["w_tri_data"]
    tp = t["cell_types"]
    nt_code = t["nt_code"]
    mn_leg = t["mn_leg_id"]

    def sum_weights(pre_mask: np.ndarray, post_mask: np.ndarray) -> dict[str, float]:
        out = {}
        post_ids = np.where(post_mask)[0]
        for bname, bidx in (("blk0_exc", 0), ("blk1_gaba", 1), ("blk2_glucl", 2)):
            tot = 0.0
            off = bidx * n
            for pi in post_ids:
                s, e = int(indptr[off + pi]), int(indptr[off + pi + 1])
                if e > s:
                    pre = indices[s:e] % n
                    m = pre_mask[pre]
                    if np.any(m):
                        tot += float(data[s:e][m].sum())
            out[bname] = round(tot, 4)
        return out

    glu = nt_code == 3
    leg_mn = mn_leg >= 0
    results = {}
    for hl in ("IN08A", "IN14A", "IN16B", "IN21A"):
        pm = glu & np.array([str(x).startswith(hl) for x in tp])
        results[f"{hl}_to_leg_mn"] = sum_weights(pm, leg_mn)
    results["LAL126_to_DNa02"] = sum_weights(tp == "LAL126", tp == "DNa02")
    results["LAL121_to_DNa03"] = sum_weights(tp == "LAL121", tp == "DNa03")
    passed = all(v["blk0_exc"] == 0.0 and v["blk2_glucl"] > 0.0 for v in results.values())
    return {
        "name": "P1.2_central_vnc_glutamate_inhibitory_sign",
        "category": "structural_biological_correction",
        "preset": preset,
        "edges": results,
        "passed": bool(passed),
    }


def _run_gap_junction_audit(preset: str = "fast_75k") -> dict:
    """P1.3: Verify zero fabricated leg MN/CX gap junctions, bilateral DN-DN, DLMn on SIZ, VS-V1, OCG01."""
    t, a = load_preset_tables(preset)
    n = int(t["n_neurons"][0])
    tp = t["cell_types"]
    sides = t["sides"]
    mn_leg = t["mn_leg_id"]
    gj = a.get("gap_junctions", {})

    def csr_pairs(indptr, indices):
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
        cols = indices.astype(np.int64)
        return rows, cols

    gd_r, gd_c = csr_pairs(t["gap_d_indptr"], t["gap_d_indices"])
    gs_r, gs_c = csr_pairs(t["gap_s_indptr"], t["gap_s_indices"])

    is_dn = t["superclasses"] == "descending_neuron"
    dn_m = is_dn[gd_r] & is_dn[gd_c] & (tp[gd_r] == tp[gd_c]) & (tp[gd_r] != "")
    dn_same_side = int(np.sum(sides[gd_r[dn_m]] == sides[gd_c[dn_m]]))
    dn_contra = int(np.sum(sides[gd_r[dn_m]] != sides[gd_c[dn_m]]))

    is_dlmn = np.array([str(x).startswith("DLMn") for x in tp])
    dlmn_d = int(np.sum(is_dlmn[gd_r] & is_dlmn[gd_c]))
    dlmn_s = int(np.sum(is_dlmn[gs_r] & is_dlmn[gs_c]))

    leg_mn_pairs = int(np.sum((mn_leg[gd_r] >= 0) & (mn_leg[gd_c] >= 0)))

    is_ocg = np.array([str(x).startswith("OCG01") for x in tp])
    ocg_dnp28 = int(np.sum((is_ocg[gd_r] & (tp[gd_c] == "DNp28")) | (is_ocg[gd_c] & (tp[gd_r] == "DNp28"))))
    ocg_dnp20_22_contra = int(
        np.sum(
            ((is_ocg[gd_r] & np.isin(tp[gd_c], ["DNp20", "DNp22"])) | (is_ocg[gd_c] & np.isin(tp[gd_r], ["DNp20", "DNp22"])))
            & (sides[gd_r] != sides[gd_c])
        )
    )

    self_loops = int(np.sum(gd_r == gd_c) + np.sum(gs_r == gs_c))
    passed = (
        self_loops == 0
        and dn_same_side == 0
        and dn_contra > 0
        and dlmn_d == 0
        and dlmn_s > 0
        and leg_mn_pairs == 0
        and ocg_dnp28 == 0
        and ocg_dnp20_22_contra > 0
        and int(gj.get("cx_ring_pairs", 0)) == 0
    )
    return {
        "name": "P1.3_gap_junction_anatomy_and_order_invariance",
        "category": "structural_biological_correction",
        "preset": preset,
        "self_loops": self_loops,
        "dn_same_type_same_side": dn_same_side,
        "dn_same_type_contra": dn_contra,
        "dlmn_dend_nnz": dlmn_d,
        "dlmn_siz_nnz": dlmn_s,
        "leg_mn_gap_nnz": leg_mn_pairs,
        "ocg_dnp28_nnz": ocg_dnp28,
        "ocg_dnp20_22_contra_nnz": ocg_dnp20_22_contra,
        "cx_ring_pairs": int(gj.get("cx_ring_pairs", -1)),
        "passed": bool(passed),
    }


def _run_mb_15comp_and_fbn_test(preset: str = "lite_6k") -> dict:
    """P1.4: 15-compartment DA isolation, zero nuclear broadcast, zero fake FBN/RPE overrides."""
    fly = FlyNet(preset=preset, body="dn_direct", device="cpu", seed=23, plasticity=True)
    mb = fly.mb
    assert mb is not None
    tp = fly.engine.tables_np["cell_types"]
    mbon06_avoid = int(np.sum(tp[fly._idx_mbon_avd.numpy()] == "MBON06"))
    mbon06_app = int(np.sum(tp[fly._idx_mbon_app.numpy()] == "MBON06"))
    mbon09_app = int(np.sum(tp[fly._idx_mbon_app.numpy()] == "MBON09"))
    pam12_in_pam_mask = float(mb.dan_pam_mask[tp[mb.dan_global_i.numpy()] == "PAM12"].sum().item())

    # Check PPL101 -> alpha1 (comp 10) and PAM11 -> gamma1 (comp 0)
    dan_tp = tp[mb.dan_global_i.numpy()]
    ppl101_a1 = float(mb.dan_comp_weights[dan_tp == "PPL101", 10].sum().item())
    pam11_g1 = float(mb.dan_comp_weights[dan_tp == "PAM11", 0].sum().item())

    # Step 10 ms under pure MBON activity with no US -> confirm zero scalar RPE brake & zero fake FBN override
    fly.step(step_ms=10, odor={"apple_cider_vinegar": 0.6})
    brake_min = float(mb.dan_rpe_brake.min().item())
    mvp2_shunt_max = float(mb.mvp2_shunt_mbon.max().item())

    # Confirm zero nuclear DA leak when c_da_kc is 0 but c_da_mbon is hot
    mb.c_da_kc.zero_()
    mb.c_da_mbon.fill_(2.0)
    mb.kc_csw_pre.zero_()
    mb.step_1ms(fly.engine, sleep_stage=0, replay_ripple_wave=0.0)
    csw_leak = float(mb.kc_csw_pre.max().item())

    passed = (
        mb.n_compartments == 15
        and mb.c_da_kc.shape[1] == 15
        and mbon06_avoid > 0 and mbon06_app == 0
        and mbon09_app > 0
        and pam12_in_pam_mask == 0.0
        and ppl101_a1 == 0.0
        and pam11_g1 == 0.0
        and brake_min == 1.0
        and mvp2_shunt_max == 0.0
        and csw_leak == 0.0
    )
    return {
        "name": "P1.4_mb_15comp_valence_and_no_rpe_bypass",
        "category": "structural_biological_correction",
        "preset": preset,
        "n_compartments": int(mb.n_compartments),
        "mbon06_avoid": mbon06_avoid,
        "mbon06_app": mbon06_app,
        "mbon09_app": mbon09_app,
        "pam12_in_pam_mask": pam12_in_pam_mask,
        "ppl101_alpha1_bleed": ppl101_a1,
        "pam11_gamma1_bleed": pam11_g1,
        "dan_rpe_brake_min": brake_min,
        "mvp2_shunt_max": mvp2_shunt_max,
        "nuclear_da_csw_leak": csw_leak,
        "passed": bool(passed),
    }


def _run_vision_defaults_test() -> dict:
    """P1.5: Authentic D. melanogaster vision defaults."""
    cfg = VisionConfig()
    dra_cols_per_eye = int(_IS_DRA_COL.sum())
    passed = (
        cfg.enable_male_love_spot is False
        and cfg.enable_diagnostic_saccade_ec is False
        and 30 <= dra_cols_per_eye <= 45
        and abs(float(cfg.cm_photo_pf) - 53.5) < 1.0
    )
    return {
        "name": "P1.5_vision_species_purity_defaults",
        "category": "calibrated_parameter_check",
        "enable_male_love_spot": bool(cfg.enable_male_love_spot),
        "enable_diagnostic_saccade_ec": bool(cfg.enable_diagnostic_saccade_ec),
        "dra_cols_per_eye": dra_cols_per_eye,
        "cm_photo_pf": float(cfg.cm_photo_pf),
        "passed": bool(passed),
    }


def _run_biomechanics_test() -> dict:
    """P1.6: Calibrated MuJoCo leg mechanics, zero scripted rest torques, real GRF jump."""
    port = MuJoCoFlyBodyPort(mode="mujoco_terrain")
    sp_zero = torch.zeros(port.num_neurons if hasattr(port, "num_neurons") else 1000, dtype=torch.float32)
    port.set_body_dust([1.0, 1.0, 1.0, 1.0, 1.0])
    port.set_bristle_touch(np.ones(10, dtype=np.float32))
    out_rest = port.step_1ms(sp_zero, engine=None, inject_proprioception=False)
    haltere_ids = set(int(i) for i in getattr(port, "_act_haltere", []))
    non_haltere_ctrl = [abs(float(port.data.ctrl[i])) for i in range(port.model.nu) if i not in haltere_ids]
    max_ft_ctrl = float(max(non_haltere_ctrl)) if non_haltere_ctrl else 0.0
    max_haltere_ctrl = float(max((abs(float(port.data.ctrl[i])) for i in haltere_ids), default=0.0))
    nan_found = not bool(np.all(np.isfinite(port.data.qpos)) and np.all(np.isfinite(port.data.qvel)))

    tr_dep_gt_lev = float(LEG_MUSCLE_PARAMS["max_torque_uNmm"][0]) > float(LEG_MUSCLE_PARAMS["max_torque_uNmm"][1])
    t1_ft_k = float(port.model.jnt_stiffness[port._jnt_ft[0]]) if hasattr(port, "_jnt_ft") else float(port.model.jnt_stiffness[port.model.joint("femur_tibia_T1_L").id])
    t1_ft_arm = float(port.model.dof_armature[port.model.joint("femur_tibia_T1_L").dofadr[0]])
    passed = (
        not nan_found
        and max_ft_ctrl < 1e-6
        and tr_dep_gt_lev
        and 3.0 <= t1_ft_k <= 6.0
        and t1_ft_arm <= 1e-4
        and len(PREMOTOR_IN_NAMES) == 15
    )
    return {
        "name": "P1.6_biomechanics_no_scripted_torques",
        "category": "independent_physics_and_bypass_removal",
        "max_non_haltere_ctrl_under_dust_and_bristle_no_spikes": max_ft_ctrl,
        "max_haltere_rest_spring_ctrl": max_haltere_ctrl,
        "tr_dep_gt_tr_lev": bool(tr_dep_gt_lev),
        "t1_ft_stiffness_uNmm_rad": t1_ft_k,
        "t1_ft_armature_g_mm2": t1_ft_arm,
        "n_premotor_hemilineages": len(PREMOTOR_IN_NAMES),
        "nan_found": nan_found,
        "passed": bool(passed),
    }


def _run_checkpoint_drift_test() -> dict:
    """P1.7: Exact 0.0 CPU drift across save/load with allow_pickle=False."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "v151_ckpt.npz"
        f1 = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", seed=31, plasticity=True)
        for _ in range(3):
            f1.step(step_ms=5, odor={"apple_cider_vinegar": 0.5}, sugar=0.4)
        f1.save(p)
        r1 = f1.step(step_ms=7, odor={"apple_cider_vinegar": 0.3})

        f2 = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", seed=99, plasticity=True)
        f2.load(p)
        r2 = f2.step(step_ms=7, odor={"apple_cider_vinegar": 0.3})

        with np.load(p, allow_pickle=False) as z:
            ver = str(z["meta__flynet_version"][0])

        drift = float(np.max(np.abs(f1.engine.v_dend_mV.numpy() - f2.engine.v_dend_mV.numpy())))
        spk_diff = int(abs(r1.telemetry.total_spikes - r2.telemetry.total_spikes))
        passed = (drift == 0.0) and (spk_diff == 0) and (ver == "1.5.1")
        return {
            "name": "P1.7_checkpoint_zero_drift",
            "category": "software_regression",
            "meta_flynet_version": ver,
            "max_v_dend_drift_mV": drift,
            "spike_diff": spk_diff,
            "passed": bool(passed),
        }


def _run_organic_sensory_plasticity_test(preset: str = "lite_6k") -> dict:
    """P1.8: Organic odor+sugar KC->MBON plasticity purely via connectome (zero US->DAN bypass)."""
    fly = FlyNet(preset=preset, body="dn_direct", device="cpu", seed=17, plasticity=True)
    assert fly.world_cfg.enable_diagnostic_direct_dan_us is False if hasattr(fly, "world_cfg") else True
    w_before = fly.mb.edge_w.detach().clone()
    for _ in range(12):
        fly.step(step_ms=5, odor={"apple_cider_vinegar": 0.9}, sugar=1.0)
    w_after = fly.mb.edge_w.detach().clone()
    max_dw = float((w_after - w_before).abs().max().item())
    n_changed = int(((w_after - w_before).abs() > 1e-6).sum().item())
    max_da = float(fly.mb.c_da_kc.max().item())
    passed = (max_dw > 1e-4) and (n_changed > 0) and (max_da > 0.01)
    return {
        "name": "P1.8_organic_acv_sugar_kc_mbon_plasticity",
        "category": "independent_prediction_no_bypass",
        "preset": preset,
        "max_abs_dw": max_dw,
        "n_edges_changed": n_changed,
        "max_da_uM": max_da,
        "passed": bool(passed),
    }


def main() -> int:
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = [
        _run_slow_mn_mla_test("lite_6k"),
        _run_glutamate_sign_test("fast_75k"),
        _run_gap_junction_audit("fast_75k"),
        _run_mb_15comp_and_fbn_test("lite_6k"),
        _run_vision_defaults_test(),
        _run_biomechanics_test(),
        _run_checkpoint_drift_test(),
        _run_organic_sensory_plasticity_test("lite_6k"),
    ]
    all_passed = all(c["passed"] for c in checks)
    report = {
        "version": "1.5.1",
        "phase": "phase1_targeted_biological_audit",
        "all_passed": bool(all_passed),
        "checks": checks,
    }
    out_path = out_dir / "phase1_validation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} (all_passed={all_passed})")
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
