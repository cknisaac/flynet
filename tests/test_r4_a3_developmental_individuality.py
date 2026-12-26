"""Unit and live-circuit tests for per-individual developmental variability."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from flynet.core.dendritic_3d_cables import MultiBranchDendriticTree
from flynet.core.individuality import (
    IndividualityConfig,
    IndividualityReport,
    apply_developmental_variability,
    apply_developmental_variability_tables,
    individuality_state_dict_numpy,
    parse_individuality_state_dict_numpy,
)
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import MushroomBody5Zone
from flynet.core.pan_cns_plasticity import PanCNSPlasticity
from flynet.data.loader import load_preset_tables
from flynet.inputs.world_and_rl import BIOLOGICAL_ODOR_PROFILES
from flynet.outputs.dn_direct import DirectDNNeuralInterfacePort


@pytest.fixture(scope="module")
def lite_tables() -> dict[str, Any]:
    """Load clean read-only baseline tables for the lite_6k preset once per module."""
    tables, _ = load_preset_tables("lite_6k")
    return tables


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _odor_upn_drive(tp: np.ndarray, odor_name: str, gain_ns: float) -> tuple[np.ndarray, np.ndarray]:
    prof = BIOLOGICAL_ODOR_PROFILES[odor_name]
    idx_list: list[int] = []
    val_list: list[float] = []
    for i, ct in enumerate(tp):
        if "_" in ct and ct.endswith(("adPN", "lPN", "ilPN", "lvPN", "l2PN", "ivPN")):
            glom = ct.split("_", 1)[0]
            if glom in prof and prof[glom] > 0.0:
                idx_list.append(i)
                val_list.append(gain_ns * float(prof[glom]))
    return np.array(idx_list, dtype=np.int64), np.array(val_list, dtype=np.float32)


def _snapshot_bundle(
    eng: MaleCNSEngine,
    tree: MultiBranchDendriticTree,
    mb: MushroomBody5Zone,
    pan: PanCNSPlasticity,
    ind_seed: int | None,
    ind_cfg: IndividualityConfig | None,
) -> dict[str, np.ndarray]:
    """Pack engine, dendritic tree, MB, PanCNS, and individuality state into pickle-free arrays."""
    arrays: dict[str, np.ndarray] = {}
    arrays.update(individuality_state_dict_numpy(ind_seed, ind_cfg))

    eng_sd = eng.state_dict()
    arrays["eng_meta__sim_time_ms"] = np.array([float(eng_sd["sim_time_ms"])], dtype=np.float64)
    arrays["eng_meta__body_temp_c"] = np.array([float(eng_sd.get("body_temp_c", 23.0))], dtype=np.float64)
    arrays["eng_meta__seed"] = np.array([int(eng_sd["seed"])], dtype=np.int64)
    arrays["eng_meta__homeo_step_mod"] = np.array([int(eng_sd.get("homeo_step_mod", 0))], dtype=np.int64)
    arrays["eng_rng__state"] = eng_sd["rng_state"].detach().cpu().numpy()
    arrays["eng_w_tri_km_vals"] = eng_sd["w_tri_km_vals"].detach().cpu().numpy()
    for k, v in eng_sd["tensors"].items():
        arrays[f"eng_t__{k}"] = v.detach().cpu().numpy()

    d_sd = tree.state_dict()
    arrays["dend_m__num_neurons"] = np.array([int(d_sd["num_neurons"])], dtype=np.int64)
    arrays["dend_m__n_branches"] = np.array([int(d_sd["n_branches"])], dtype=np.int64)
    arrays["dend_m__topology"] = np.array([str(d_sd["topology"])])
    arrays["dend_m__enable_nmda"] = np.array([1 if d_sd["enable_nmda"] else 0], dtype=np.int8)
    arrays["dend_m__sim_time_ms"] = np.array([float(d_sd["sim_time_ms"])], dtype=np.float64)
    for k, v in d_sd.items():
        if isinstance(v, torch.Tensor):
            arrays[f"dend_t__{k}"] = v.detach().cpu().numpy()

    mb_sd = mb.state_dict()
    arrays["mb_m__frozen"] = np.array([1 if mb_sd["frozen"] else 0], dtype=np.int8)
    arrays["mb_m__step_counter"] = np.array([int(mb_sd["step_counter"])], dtype=np.int64)
    arrays["mb_m__edge_update_interval_ms"] = np.array([int(mb_sd["edge_update_interval_ms"])], dtype=np.int64)
    for k, v in mb_sd["buffers"].items():
        arrays[f"mb_b__{k}"] = v.detach().cpu().numpy()

    for k, v in pan.state_dict().items():
        arrays[f"pan__{k}"] = v.detach().cpu().numpy()

    return arrays


def _restore_bundle(
    npz_path: Path,
    eng: MaleCNSEngine,
    tree: MultiBranchDendriticTree,
    mb: MushroomBody5Zone,
    pan: PanCNSPlasticity,
    baseline_tables: dict[str, Any],
) -> tuple[int | None, IndividualityConfig | None]:
    """Load strictly pickle-free `.npz` snapshot and re-individualize structure if needed."""
    with np.load(npz_path, allow_pickle=False) as z:
        saved_seed, saved_cfg = parse_individuality_state_dict_numpy(z)
        tables_restored, _ = apply_developmental_variability_tables(
            baseline_tables, individual_seed=saved_seed, config=saved_cfg
        )
        # Re-synchronize structural weights & biophysics before loading dynamic state
        from flynet.core.individuality import sync_tables_to_engine

        sync_tables_to_engine(eng, tables_restored, dendrites=tree, pan_plasticity=pan)

        eng_tensors = {
            k[len("eng_t__") :]: torch.from_numpy(z[k])
            for k in z.files
            if k.startswith("eng_t__")
        }
        eng.load_state_dict(
            {
                "preset": eng.preset,
                "num_neurons": eng.num_neurons,
                "sim_time_ms": float(z["eng_meta__sim_time_ms"][0]),
                "body_temp_c": float(z["eng_meta__body_temp_c"][0]),
                "seed": int(z["eng_meta__seed"][0]),
                "homeo_step_mod": int(z["eng_meta__homeo_step_mod"][0]),
                "rng_state": torch.from_numpy(z["eng_rng__state"]),
                "w_tri_km_vals": torch.from_numpy(z["eng_w_tri_km_vals"]),
                "tensors": eng_tensors,
            }
        )

        dend_sd: dict[str, Any] = {
            "num_neurons": int(z["dend_m__num_neurons"][0]),
            "n_branches": int(z["dend_m__n_branches"][0]),
            "topology": str(z["dend_m__topology"][0]),
            "enable_nmda": bool(int(z["dend_m__enable_nmda"][0]) != 0),
            "sim_time_ms": float(z["dend_m__sim_time_ms"][0]),
        }
        for k in z.files:
            if k.startswith("dend_t__"):
                dend_sd[k[len("dend_t__") :]] = torch.from_numpy(z[k])
        tree.load_state_dict(dend_sd)

        mb_buffers = {
            k[len("mb_b__") :]: torch.from_numpy(z[k])
            for k in z.files
            if k.startswith("mb_b__")
        }
        mb.load_state_dict(
            {
                "buffers": mb_buffers,
                "frozen": bool(int(z["mb_m__frozen"][0]) != 0),
                "step_counter": int(z["mb_m__step_counter"][0]),
                "edge_update_interval_ms": int(z["mb_m__edge_update_interval_ms"][0]),
            }
        )

        pan_sd = {k[len("pan__") :]: torch.from_numpy(z[k]) for k in z.files if k.startswith("pan__")}
        pan.load_state_dict(pan_sd)

    return saved_seed, saved_cfg


# ---------------------------------------------------------------------------
# Test 1: individual_seed=None Zero Mutation & Bit-Identical Baseline
# ---------------------------------------------------------------------------
def test_individual_seed_none_is_zero_mutation_and_bit_identical(lite_tables: dict[str, Any]) -> None:
    snap_w_idx = lite_tables["w_tri_indices"].copy()
    snap_w_dat = lite_tables["w_tri_data"].copy()
    snap_vth = lite_tables["v_th"].copy()
    snap_gld = lite_tables["g_ld"].copy()

    out, report = apply_developmental_variability_tables(lite_tables, individual_seed=None)
    assert out is lite_tables
    assert isinstance(report, IndividualityReport)
    assert report.active is False
    assert report.individual_seed is None
    assert report.n_kc_claws_rewired == 0
    assert report.delta_handedness == 0.0
    assert report.delta_dcn_asym == 0.0
    assert report.ei_log_mae == 0.0

    # Zero mutation on underlying arrays
    assert np.array_equal(lite_tables["w_tri_indices"], snap_w_idx)
    assert np.array_equal(lite_tables["w_tri_data"], snap_w_dat)
    assert np.array_equal(lite_tables["v_th"], snap_vth)
    assert np.array_equal(lite_tables["g_ld"], snap_gld)

    # Zero ind__* keys emitted when individual_seed is None
    assert individuality_state_dict_numpy(None) == {}

    # Live engine bit-identity when stepping baseline vs individual_seed=None
    eng_a = MaleCNSEngine(preset="lite_6k", device="cpu", seed=42)
    eng_b = MaleCNSEngine(preset="lite_6k", device="cpu", seed=42)
    apply_developmental_variability(eng_b, individual_seed=None)
    pfl3_idx = eng_a.resolve_indices("PFL3")
    for _ in range(30):
        eng_a.add_external_conductance(pfl3_idx, g_exc_nS=2.0)
        eng_b.add_external_conductance(pfl3_idx, g_exc_nS=2.0)
        eng_a.step_1ms()
        eng_b.step_1ms()

    assert torch.equal(eng_a.w_tri_gpu.values(), eng_b.w_tri_gpu.values())
    assert torch.equal(eng_a.v_dend_mV, eng_b.v_dend_mV)
    assert torch.equal(eng_a.v_siz_mV, eng_b.v_siz_mV)
    assert torch.equal(eng_a.last_spikes, eng_b.last_spikes)

    # Input validation guards
    with pytest.raises(TypeError):
        apply_developmental_variability_tables(lite_tables, individual_seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        IndividualityConfig(pn_kc_rewire_fraction=1.5)
    with pytest.raises(ValueError):
        IndividualityConfig(channel_covary_rho=1.0)


# ---------------------------------------------------------------------------
# Test 2: Exact Structural & Biophysical Invariants + fast_75k Latency Check
# ---------------------------------------------------------------------------
def test_structural_biophysical_invariants_and_fast_75k_speed(lite_tables: dict[str, Any]) -> None:
    n = int(lite_tables["n_neurons"][0])
    tp = lite_tables["cell_types"].astype(str)
    indptr_base = lite_tables["w_tri_indptr"]
    indices_base = lite_tables["w_tri_indices"]
    data_base = lite_tables["w_tri_data"]

    # Snapshot baseline arrays to assert zero CPU shared-memory aliasing
    base_vth_snap = lite_tables["v_th"].copy()
    base_gld_snap = lite_tables["g_ld"].copy()
    base_w_snap = data_base.copy()

    # 2a. Pure uPN -> KC claw rewiring invariants
    cfg_rew = IndividualityConfig(
        enable_pn_kc_rewiring=True,
        enable_synaptic_cv=False,
        enable_biophysics_cv=False,
        enable_lr_handedness=False,
        enable_dcn_visual_asym=False,
    )
    out_rew, rep_rew = apply_developmental_variability_tables(lite_tables, individual_seed=101, config=cfg_rew)
    assert rep_rew.active is True
    assert rep_rew.n_kc_claws_rewired > 3500
    assert rep_rew.max_kc_degree_diff == 0
    assert rep_rew.max_kc_conductance_diff < 1e-5
    assert np.array_equal(out_rew["w_tri_indptr"], indptr_base)
    assert len(out_rew["w_tri_indices"]) == len(indices_base)
    assert len(out_rew["w_tri_data"]) == len(data_base)

    # Verify strictly sorted columns & exact conductance sum across ALL KCs,
    # plus strict exclusion of visual accessory calyx KCs, KC<->KC, and PAM->KC edges
    kc_all = np.where([x.startswith("KC") for x in tp])[0]
    vis_kc = np.where([x in ("KCg-d", "KCab-p") or x.startswith("KCg-s") for x in tp])[0]
    is_kc_mask = np.array([x.startswith("KC") for x in tp], dtype=bool)
    is_pam_mask = np.array([x.startswith("PAM") for x in tp], dtype=bool)

    max_kc_cond_diff = 0.0
    for kc_i in kc_all:
        s, e = int(indptr_base[kc_i]), int(indptr_base[kc_i + 1])
        cols_new = out_rew["w_tri_indices"][s:e]
        vals_new = out_rew["w_tri_data"][s:e]
        vals_old = data_base[s:e]
        if len(cols_new) > 1:
            assert np.all(cols_new[:-1] < cols_new[1:]), f"Unsorted/duplicate CSR cols in KC row {kc_i}"
        max_kc_cond_diff = max(max_kc_cond_diff, abs(float(vals_new.sum()) - float(vals_old.sum())))

        # KC->KC and PAM->KC edges inside this KC row must remain identical in (col, weight)
        old_cols = indices_base[s:e]
        old_pre = old_cols % n
        new_pre = cols_new % n
        keep_old = is_kc_mask[old_pre] | is_pam_mask[old_pre]
        keep_new = is_kc_mask[new_pre] | is_pam_mask[new_pre]
        assert np.array_equal(old_cols[keep_old], cols_new[keep_new])
        assert np.array_equal(vals_old[keep_old], vals_new[keep_new])

    assert max_kc_cond_diff < 1e-5

    # Visual accessory calyx KCs must be completely untouched
    for v_kc in vis_kc:
        s, e = int(indptr_base[v_kc]), int(indptr_base[v_kc + 1])
        assert np.array_equal(out_rew["w_tri_indices"][s:e], indices_base[s:e])
        assert np.array_equal(out_rew["w_tri_data"][s:e], data_base[s:e])

    # 2b. Full individuality: E/I conservation, weight CV, graded v_th invariance, km_csr_pos & PanCNS integrity
    out_full, rep_full = apply_developmental_variability_tables(lite_tables, individual_seed=101)
    assert np.array_equal(out_full["w_tri_indptr"], indptr_base)
    assert len(out_full["w_tri_data"]) == len(data_base)
    assert rep_full.ei_log_mae < 0.02

    # Verify km_csr_pos still points to exact same (pre, post) pairs
    km_pos = lite_tables["km_csr_pos"]
    assert np.array_equal(out_full["w_tri_indices"][km_pos], indices_base[km_pos])

    # Verify PanCNSPlasticity discovers identical CSR positions on baseline vs individualized engine
    eng_base = MaleCNSEngine(preset="lite_6k", device="cpu", seed=17)
    pan_base = PanCNSPlasticity(eng_base)
    eng_ind = MaleCNSEngine(preset="lite_6k", device="cpu", seed=17)
    apply_developmental_variability(eng_ind, individual_seed=101, baseline_tables=lite_tables)
    pan_ind = PanCNSPlasticity(eng_ind)
    for pos_attr in ("cx_csr_pos", "al_csr_pos", "vnc_csr_pos", "fbi_csr_pos", "fbe_csr_pos", "ka_csr_pos"):
        assert torch.equal(getattr(pan_base, pos_attr), getattr(pan_ind, pos_attr))

    # Pure synaptic CV preserves < 1e-5 E/I drift on multi-input (deg >= 2) rows and CV in [0.08, 0.25]
    cfg_syn = IndividualityConfig(
        enable_pn_kc_rewiring=False,
        enable_synaptic_cv=True,
        enable_biophysics_cv=False,
        enable_lr_handedness=False,
        enable_dcn_visual_asym=False,
    )
    out_syn, rep_syn = apply_developmental_variability_tables(lite_tables, individual_seed=101, config=cfg_syn)
    assert rep_syn.ei_log_mae < 0.02
    rel_ratio = out_syn["w_tri_data"] / np.maximum(data_base, 1e-12)
    emp_cv = float(np.std(rel_ratio) / np.mean(rel_ratio))
    assert 0.08 <= emp_cv <= 0.25

    row_deg = np.diff(indptr_base)
    multi_rows = np.where(row_deg >= 2)[0]
    for r in multi_rows[:500]:
        s, e = int(indptr_base[r]), int(indptr_base[r + 1])
        s0 = float(data_base[s:e].sum())
        s1 = float(out_syn["w_tri_data"][s:e].sum())
        if s0 > 1e-9:
            assert abs(s1 - s0) / s0 < 1e-5

    # Spiking-only v_th jitter, e_l + 3.5 mV safety margin, and exact 0.0 change on graded neurons
    is_sp = lite_tables["is_spiking"] > 0.5
    is_gr_only = ~is_sp
    vth_diff_sp = out_full["v_th"][is_sp] - base_vth_snap[is_sp]
    assert 0.5 <= float(np.std(vth_diff_sp)) <= 1.2
    assert float(np.min(out_full["v_th"][is_sp] - out_full["e_l"][is_sp])) >= 3.5 - 1e-5
    if np.any(is_gr_only):
        assert np.array_equal(out_full["v_th"][is_gr_only], base_vth_snap[is_gr_only])

    # SIZ homeostasis preserves individualized _v_th_base across 100 ms
    vth_base_before = eng_ind._v_th_base.clone()
    for _ in range(100):
        eng_ind.step_1ms()
    assert torch.equal(eng_ind._v_th_base, vth_base_before)
    assert float((eng_ind.v_th[is_sp] - eng_base.v_th[is_sp]).std().item()) > 0.45

    # No CPU shared-memory aliasing with baseline tables
    out_full["v_th"][0] += 99.0
    out_full["w_tri_data"][0] += 99.0
    out_full["g_ld"][0] += 99.0
    assert np.array_equal(lite_tables["v_th"], base_vth_snap)
    assert np.array_equal(lite_tables["g_ld"], base_gld_snap)
    assert np.array_equal(lite_tables["w_tri_data"], base_w_snap)

    # Deterministic repeatability (including negative integer seeds) & distinctness across seeds
    out_rep1, rep_1 = apply_developmental_variability_tables(lite_tables, individual_seed=-314159)
    out_rep2, rep_2 = apply_developmental_variability_tables(lite_tables, individual_seed=-314159)
    out_other, _ = apply_developmental_variability_tables(lite_tables, individual_seed=271828)
    for k in ("w_tri_indices", "w_tri_data", "v_th", "g_ld", "gbar_cal", "gbar_a"):
        assert np.array_equal(out_rep1[k], out_rep2[k])
    assert rep_1.delta_handedness == rep_2.delta_handedness
    assert rep_1.delta_dcn_asym == rep_2.delta_dcn_asym
    assert not np.array_equal(out_rep1["w_tri_indices"], out_other["w_tri_indices"])
    assert not np.array_equal(out_rep1["v_th"], out_other["v_th"])

    # Config mapping alias compatibility
    alias_cfg = IndividualityConfig.from_mapping(
        {"syn_weight_cv": 0.14, "orn_pn_cv": 0.18, "channel_cv": 0.12, "v_th_jitter_mV": 0.75}
    )
    assert alias_cfg.synaptic_weight_cv == pytest.approx(0.14)
    assert alias_cfg.orn_pn_weight_cv == pytest.approx(0.18)
    assert alias_cfg.channel_expression_cv == pytest.approx(0.12)
    assert alias_cfg.v_th_jitter_mv == pytest.approx(0.75)

    # 2c. fast_75k latency (< 2.0 s) and conservation check
    t_75k, _ = load_preset_tables("fast_75k")
    out_75k, rep_75k = apply_developmental_variability_tables(t_75k, individual_seed=7501)
    assert rep_75k.transform_ms < 2000.0
    assert rep_75k.n_kc_claws_rewired > 15000
    assert rep_75k.max_kc_degree_diff == 0
    assert rep_75k.ei_log_mae < 0.02
    assert np.array_equal(out_75k["w_tri_indptr"], t_75k["w_tri_indptr"])
    assert len(out_75k["w_tri_data"]) == len(t_75k["w_tri_data"])


# ---------------------------------------------------------------------------
# Test 3: Live B=8 Dendritic Tree Sync & Individual KC Odor Coding Diversity
# ---------------------------------------------------------------------------
def test_multibranch_dendrite_sync_and_kc_odor_coding_diversity(lite_tables: dict[str, Any]) -> None:
    tp = lite_tables["cell_types"].astype(str)
    kc_idx = np.where([x.startswith("KC") for x in tp])[0]
    kc_t = torch.from_numpy(kc_idx).long()

    eng = MaleCNSEngine(preset="lite_6k", device="cpu", seed=17, enable_ou_noise=True)
    tree = MultiBranchDendriticTree(eng, topology="4p4d")
    eng._dendrite_tree = tree

    cfg_rew = IndividualityConfig(
        enable_pn_kc_rewiring=True,
        enable_synaptic_cv=False,
        enable_biophysics_cv=False,
        enable_lr_handedness=False,
        enable_dcn_visual_asym=False,
    )
    apply_developmental_variability(eng, individual_seed=42, config=cfg_rew, baseline_tables=lite_tables)

    # Verify exact w_tri_gpu <-> w_branch_spmv conductance sync across all 871 KCs
    tri_indptr = eng.w_tri_gpu.crow_indices().numpy()
    tri_vals = eng.w_tri_gpu.values().numpy()
    br_indptr = tree.w_branch_spmv.crow_indices().numpy()
    br_vals = tree.w_branch_spmv.values().numpy()

    max_sync_diff = 0.0
    for k in kc_idx:
        s_tri = float(tri_vals[tri_indptr[k] : tri_indptr[k + 1]].sum())
        s_br = 0.0
        for b in range(8):
            r = int(k) * 8 + b
            s_br += float(br_vals[br_indptr[r] : br_indptr[r + 1]].sum())
        max_sync_diff = max(max_sync_diff, abs(s_tri - s_br))
    assert max_sync_diff < 1e-5

    # Measure individual KC odor coding across N = 6 individuals with B=8 dendrites active
    acv_idx, acv_g = _odor_upn_drive(tp, "apple_cider_vinegar", gain_ns=1.95)
    oct_idx, oct_g = _odor_upn_drive(tp, "3_octanol", gain_ns=1.95)

    def _run_kc_counts(runtime_seed: int, u_idx: np.ndarray, u_g: np.ndarray, steps: int = 80) -> np.ndarray:
        eng.reset_state(seed=runtime_seed)
        tree.reset_state()
        counts = np.zeros(len(kc_idx), dtype=np.float64)
        for _ in range(steps):
            eng.add_external_conductance(u_idx, g_exc_nS=u_g)
            tree.step_1ms(eng)
            eng.step_1ms()
            counts += eng.last_spikes.index_select(0, kc_t).numpy()
        return counts

    seeds = [201, 202, 203, 204, 205, 206]
    acv_ep1: list[np.ndarray] = []
    acv_ep2: list[np.ndarray] = []
    oct_ep1: list[np.ndarray] = []
    sparsities: list[float] = []

    for ind_seed in seeds:
        apply_developmental_variability(eng, individual_seed=ind_seed, config=cfg_rew, baseline_tables=lite_tables)
        r1 = _run_kc_counts(17, acv_idx, acv_g)
        r2 = _run_kc_counts(83, acv_idx, acv_g)
        ro = _run_kc_counts(17, oct_idx, oct_g)
        acv_ep1.append(r1)
        acv_ep2.append(r2)
        oct_ep1.append(ro)
        sparsities.append(float(np.mean(r1 > 0.0)))

    mean_sparsity = float(np.mean(sparsities))
    within_cos = float(np.mean([_cosine_similarity(acv_ep1[i], acv_ep2[i]) for i in range(len(seeds))]))
    across_cos = float(
        np.mean(
            [
                _cosine_similarity(acv_ep1[i], acv_ep1[j])
                for i in range(len(seeds))
                for j in range(i + 1, len(seeds))
            ]
        )
    )
    acv_oct_cos = float(np.mean([_cosine_similarity(acv_ep1[i], oct_ep1[i]) for i in range(len(seeds))]))

    assert 0.03 <= mean_sparsity <= 0.22
    assert within_cos > 0.90
    assert across_cos < 0.45
    assert (within_cos - across_cos) > 0.50
    assert acv_oct_cos < 0.30


# ---------------------------------------------------------------------------
# Test 4: Persistent Steering Handedness (Test-Retest & Zero Population Mean)
# ---------------------------------------------------------------------------
def test_persistent_steering_handedness_test_retest_and_zero_pop_mean(lite_tables: dict[str, Any]) -> None:
    tp = lite_tables["cell_types"].astype(str)
    pfl3_idx = np.where(tp == "PFL3")[0]
    lal_idx = np.where([x.startswith("LAL") for x in tp])[0]
    steer_idx = np.concatenate([pfl3_idx, lal_idx])
    steer_g = np.concatenate(
        [np.full(len(pfl3_idx), 2.5, dtype=np.float32), np.full(len(lal_idx), 0.7, dtype=np.float32)]
    )

    eng = MaleCNSEngine(preset="lite_6k", device="cpu", seed=11, enable_ou_noise=True)
    dn_port = DirectDNNeuralInterfacePort(eng)

    def _run_episode(runtime_seed: int, steps: int = 160) -> float:
        eng.reset_state(seed=runtime_seed)
        dn_port.reset()
        turns: list[float] = []
        for step in range(steps):
            eng.add_external_conductance(steer_idx, g_exc_nS=steer_g)
            eng.step_1ms()
            out = dn_port.step_1ms(eng.last_spikes)
            if step >= 30:
                turns.append(float(out.turn))
        return float(np.mean(turns))

    ind_seeds = list(range(1000, 1012))
    deltas: list[float] = []
    ep1_turns: list[float] = []
    ep2_turns: list[float] = []

    for s in ind_seeds:
        rep = apply_developmental_variability(eng, individual_seed=s, baseline_tables=lite_tables)
        deltas.append(rep.delta_handedness)
        ep1_turns.append(_run_episode(11))
        ep2_turns.append(_run_episode(97))

    ep1_arr = np.array(ep1_turns, dtype=np.float64)
    ep2_arr = np.array(ep2_turns, dtype=np.float64)
    mean_arr = 0.5 * (ep1_arr + ep2_arr)
    delta_arr = np.array(deltas, dtype=np.float64)

    test_retest_r = float(np.corrcoef(ep1_arr, ep2_arr)[0, 1])
    corr_delta_turn = float(np.corrcoef(delta_arr, mean_arr)[0, 1])
    pop_mean = float(np.mean(mean_arr))
    pop_sem = float(np.std(mean_arr, ddof=1) / np.sqrt(len(mean_arr)))

    assert test_retest_r > 0.70
    assert corr_delta_turn > 0.70
    assert int(np.sum(mean_arr < 0.0)) >= 3
    assert int(np.sum(mean_arr > 0.0)) >= 3
    assert abs(pop_mean) < 3.0 * pop_sem
    assert abs(pop_mean) < 0.035


# ---------------------------------------------------------------------------
# Test 5: Visual-Fixation DCN / Homologous VPN Idiosyncrasy & LC14 Branch
# ---------------------------------------------------------------------------
def test_dcn_visual_fixation_idiosyncrasy_and_lc14_substrate(lite_tables: dict[str, Any]) -> None:
    tp = lite_tables["cell_types"].astype(str)
    sd = lite_tables["sides"].astype(str)

    vf_idx = np.where([x.startswith(("LC10", "LC12", "LC15", "MeTu")) for x in tp])[0]
    tgt_l = np.where([x.startswith(("TuBu", "AOTU", "LAL")) and s == "L" for x, s in zip(tp, sd)])[0]
    tgt_r = np.where([x.startswith(("TuBu", "AOTU", "LAL")) and s == "R" for x, s in zip(tp, sd)])[0]
    tgt_l_t = torch.from_numpy(tgt_l).long()
    tgt_r_t = torch.from_numpy(tgt_r).long()

    cfg_dcn = IndividualityConfig(
        enable_pn_kc_rewiring=False,
        enable_synaptic_cv=False,
        enable_biophysics_cv=False,
        enable_lr_handedness=False,
        enable_dcn_visual_asym=True,
    )
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", seed=31, enable_ou_noise=True)

    deltas: list[float] = []
    ai_ep1: list[float] = []
    ai_ep2: list[float] = []

    for s in range(2000, 2008):
        rep = apply_developmental_variability(eng, individual_seed=s, config=cfg_dcn, baseline_tables=lite_tables)
        assert rep.dcn_substrate == "LC10_LC12_LC15_MeTu_fallback"
        deltas.append(rep.delta_dcn_asym)
        for ep_i, r_seed in enumerate((31, 73)):
            eng.reset_state(seed=r_seed)
            cnt_l = 0.0
            cnt_r = 0.0
            for step in range(150):
                eng.add_external_current_pA(vf_idx, 180.0)
                eng.step_1ms()
                if step >= 20:
                    cnt_l += float(eng.last_spikes.index_select(0, tgt_l_t).sum().item())
                    cnt_r += float(eng.last_spikes.index_select(0, tgt_r_t).sum().item())
            rate_l = cnt_l / max(1, len(tgt_l))
            rate_r = cnt_r / max(1, len(tgt_r))
            ai = (rate_r - rate_l) / (rate_r + rate_l + 1e-6)
            if ep_i == 0:
                ai_ep1.append(ai)
            else:
                ai_ep2.append(ai)

    test_retest_r = float(np.corrcoef(ai_ep1, ai_ep2)[0, 1])
    mean_ai = 0.5 * (np.array(ai_ep1) + np.array(ai_ep2))
    corr_delta_ai = float(np.corrcoef(deltas, mean_ai)[0, 1])
    assert test_retest_r > 0.75
    assert corr_delta_ai > 0.80

    # Verify primary LC14 contralateral DCN detection branch on a synthetic mini-table
    # Neurons: 0=LC14a-1(L), 1=LC14b(R), 2=TmY5a(L), 3=TmY5a(R)
    # Block-0 contralateral edges: row 2 (L) <- pre 1 (R) w=0.80; row 3 (R) <- pre 0 (L) w=1.20
    mini: dict[str, Any] = {
        "n_neurons": np.array([4], dtype=np.int32),
        "cell_types": np.array(["LC14a-1", "LC14b", "TmY5a", "TmY5a"], dtype="U16"),
        "sides": np.array(["L", "R", "L", "R"], dtype="U4"),
        "is_spiking": np.ones(4, dtype=np.float32),
        "v_th": np.full(4, -45.0, dtype=np.float32),
        "e_l": np.full(4, -58.0, dtype=np.float32),
        "w_tri_indptr": np.array([0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2], dtype=np.int32),
        "w_tri_indices": np.array([1, 0], dtype=np.int32),
        "w_tri_data": np.array([0.80, 1.20], dtype=np.float32),
    }
    mini_out, mini_rep = apply_developmental_variability_tables(mini, individual_seed=555, config=cfg_dcn)
    assert mini_rep.dcn_substrate == "LC14_contralateral"
    assert abs(mini_rep.delta_dcn_asym) > 1e-4
    w_post_l = float(mini_out["w_tri_data"][0])
    w_post_r = float(mini_out["w_tri_data"][1])
    # Baseline total conductance (0.80 + 1.20 = 2.00) is centered to 1.00 each before applying (1 +/- delta)
    assert w_post_l == pytest.approx(1.0 - mini_rep.delta_dcn_asym, rel=1e-5)
    assert w_post_r == pytest.approx(1.0 + mini_rep.delta_dcn_asym, rel=1e-5)


# ---------------------------------------------------------------------------
# Test 6: Pickle-Free `.npz` Serialization (< 1 KB) & Exact 0.0-Drift Reload
# ---------------------------------------------------------------------------
def test_pickle_free_npz_serialization_and_zero_drift_reload(
    lite_tables: dict[str, Any],
    tmp_path: Path,
) -> None:
    cfg = IndividualityConfig(
        synaptic_weight_cv=0.14,
        orn_pn_weight_cv=0.18,
        channel_expression_cv=0.12,
        v_th_jitter_mv=0.75,
        steering_lr_asym_std=0.08,
        dcn_lr_asym_std=0.08,
    )
    ind_dict = individuality_state_dict_numpy(777, cfg)
    assert "ind__seed" in ind_dict
    assert any(k.startswith("ind__cfg__") for k in ind_dict)
    raw_payload_bytes = sum(arr.nbytes for arr in ind_dict.values())
    assert raw_payload_bytes < 1024
    for arr in ind_dict.values():
        assert arr.dtype != np.dtype("O")

    meta_npz = tmp_path / "ind_meta_only.npz"
    np.savez_compressed(meta_npz, **ind_dict)
    with np.load(meta_npz, allow_pickle=False) as z:
        parsed_seed, parsed_cfg = parse_individuality_state_dict_numpy(z)
    assert parsed_seed == 777
    assert parsed_cfg == cfg

    # Legacy / baseline compatibility: missing ind__seed returns (None, None)
    assert parse_individuality_state_dict_numpy({}) == (None, None)

    # Live prime-step 27 ms -> 35 ms zero-drift reload with B=8 dendrites + MB + PanCNS
    tp = lite_tables["cell_types"].astype(str)
    acv_idx, acv_g = _odor_upn_drive(tp, "apple_cider_vinegar", gain_ns=2.2)
    pfl3_idx = np.where(tp == "PFL3")[0]

    def _build_stack(ind_seed: int | None, ind_cfg: IndividualityConfig | None, runtime_seed: int):
        e = MaleCNSEngine(preset="lite_6k", device="cpu", seed=runtime_seed, enable_ou_noise=True)
        t = MultiBranchDendriticTree(e, topology="4p4d")
        e._dendrite_tree = t
        m = MushroomBody5Zone(e)
        p = PanCNSPlasticity(e)
        if ind_seed is not None:
            apply_developmental_variability(e, individual_seed=ind_seed, config=ind_cfg, baseline_tables=lite_tables)
            # Re-sync PanCNS baseline weights after applying individuality
            from flynet.core.individuality import sync_tables_to_engine

            sync_tables_to_engine(e, e.tables_np, dendrites=t, pan_plasticity=p)
            e.reset_state(seed=runtime_seed)
            t.reset_state()
            m.reset_state()
            p.reset_state()
        return e, t, m, p

    def _step_stack(e, t, m, p, n_steps: int) -> None:
        for _ in range(n_steps):
            e.add_external_conductance(acv_idx, g_exc_nS=acv_g)
            e.add_external_conductance(pfl3_idx, g_exc_nS=2.0)
            t.step_1ms(e)
            e.step_1ms(mb_plasticity=m)
            m.step_1ms(e)
            p.step_1ms(e)

    # 6a. Source individualized stack (individual_seed=777, runtime_seed=19) steps 27 ms and checkpoints
    eng_a, tree_a, mb_a, pan_a = _build_stack(777, cfg, runtime_seed=19)
    _step_stack(eng_a, tree_a, mb_a, pan_a, 27)

    ckpt_ind = tmp_path / "ckpt_ind_777.npz"
    snap_a = _snapshot_bundle(eng_a, tree_a, mb_a, pan_a, 777, cfg)
    np.savez(ckpt_ind, **snap_a)

    # Restore into BOTH same-seed (777, runtime_seed=999) and cross-seed (None, runtime_seed=5)
    eng_same, tree_same, mb_same, pan_same = _build_stack(777, cfg, runtime_seed=999)
    eng_cross, tree_cross, mb_cross, pan_cross = _build_stack(None, None, runtime_seed=5)
    s_same, c_same = _restore_bundle(ckpt_ind, eng_same, tree_same, mb_same, pan_same, lite_tables)
    s_cross, c_cross = _restore_bundle(ckpt_ind, eng_cross, tree_cross, mb_cross, pan_cross, lite_tables)
    assert s_same == 777 and c_same == cfg
    assert s_cross == 777 and c_cross == cfg

    # Advance all three stacks 35 ms forward and assert exact 0.0 drift
    _step_stack(eng_a, tree_a, mb_a, pan_a, 35)
    _step_stack(eng_same, tree_same, mb_same, pan_same, 35)
    _step_stack(eng_cross, tree_cross, mb_cross, pan_cross, 35)

    for e_chk, t_chk, m_chk, p_chk in (
        (eng_same, tree_same, mb_same, pan_same),
        (eng_cross, tree_cross, mb_cross, pan_cross),
    ):
        assert torch.equal(eng_a.v_dend_mV, e_chk.v_dend_mV)
        assert torch.equal(eng_a.v_siz_mV, e_chk.v_siz_mV)
        assert torch.equal(tree_a.v_branch_mV, t_chk.v_branch_mV)
        assert torch.equal(eng_a.w_tri_gpu.values(), e_chk.w_tri_gpu.values())
        assert torch.equal(tree_a.w_branch_spmv.values(), t_chk.w_branch_spmv.values())
        assert torch.equal(eng_a.last_spikes, e_chk.last_spikes)
        assert torch.equal(mb_a.edge_w, m_chk.edge_w)
        assert torch.equal(pan_a.cx_mult, p_chk.cx_mult)

    # 6b. Loading a baseline (individual_seed=None) checkpoint into an individualized stack restores exact baseline
    eng_base, tree_base, mb_base, pan_base = _build_stack(None, None, runtime_seed=19)
    _step_stack(eng_base, tree_base, mb_base, pan_base, 15)
    ckpt_base = tmp_path / "ckpt_baseline.npz"
    snap_base = _snapshot_bundle(eng_base, tree_base, mb_base, pan_base, None, None)
    assert not any(k.startswith("ind__") for k in snap_base)
    np.savez(ckpt_base, **snap_base)

    eng_rec, tree_rec, mb_rec, pan_rec = _build_stack(777, cfg, runtime_seed=99)
    s_rec, c_rec = _restore_bundle(ckpt_base, eng_rec, tree_rec, mb_rec, pan_rec, lite_tables)
    assert s_rec is None and c_rec is None

    _step_stack(eng_base, tree_base, mb_base, pan_base, 20)
    _step_stack(eng_rec, tree_rec, mb_rec, pan_rec, 20)
    assert torch.equal(eng_base.v_dend_mV, eng_rec.v_dend_mV)
    assert torch.equal(eng_base.v_siz_mV, eng_rec.v_siz_mV)
    assert torch.equal(tree_base.v_branch_mV, tree_rec.v_branch_mV)
    assert torch.equal(eng_base.w_tri_gpu.values(), eng_rec.w_tri_gpu.values())
    assert torch.equal(tree_base.w_branch_spmv.values(), tree_rec.w_branch_spmv.values())
    assert torch.equal(eng_base.last_spikes, eng_rec.last_spikes)
