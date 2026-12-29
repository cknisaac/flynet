"""Round-3 Cycle D Avenue 8 Verification Suite: 0.0-Drift Checkpointing & Win32 CUDA Zero-Hang/Speedup Parity.

Verifies:
  1. Exact `0.0` bit-for-bit checkpoint save/load drift on CPU at prime non-multiple timestamps
     (`t_pre = 27 ms -> t_post = 35 ms`, breaking mod-5, mod-10, and mod-50 cadences) across:
       - Core `_step_core_1ms` with `25 us` Para HH + `B=8` (`4p4d`) dendrites + quantal Binomial
         noise + spontaneous minis + active bath pharmacology perfusion.
       - Full closed-loop `FlyNet.step()` (MuJoCo treadmill + RGB vision + stereo audio +
         odor/sugar + wind + 3-state optogenetics with optical heating + pharmacology).
       - Strictly pickle-free `np.load(..., allow_pickle=False)`, `meta__schema_version == 2`,
         dynamic-only Mushroom Body buffer serialization (static topology buffers excluded),
         `compressed=True` save/load parity, and backward-compatible loading of synthesized
         legacy `v1.2` checkpoints (`len(visc_t__state_vec) == 55`, `B=4` auto-upgrade, no
         `meta__schema_version` / `in_*` / `out_*` keys).
  2. Win32 CUDA zero-hang safety & kernel parity:
       - `_fused_mb_5zone_edge_cascade` is a plain Python function (NEVER `torch.jit.ScriptFunction`).
       - COO gap-junction `index_add_` vs dense CSR SpMV parity (`<= 1e-3`).
       - Batched single-transfer ORN conductance injection vs per-channel loop parity (`<= 1e-5`).
       - `CUDAGraph` vs eager execution parity (`<= 1e-4`) on `lite_6k`.
       - 500 consecutive `1 ms` CUDA steps on `lite_6k` + 50 consecutive `1 ms` CUDA steps on
         `fast_75k` exercising all core engines + sensory ports with ZERO hangs and `0` NaNs/Infs.
       - CUDA prime-step `27 ms -> 35 ms` checkpoint reload with `total_spikes_diff == 0`,
         exact `0.0` post-load restore drift across all subsystems, exact `0.0` post-step drift on
         `last_spikes`/`mb`/`visc`/`pharm`/`body`, and float32 GPU `atomicAdd` ULP parity (`<= 1e-4 mV`)
         on membrane voltages.
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import flynet
from flynet import FlyNet
from flynet.core.mushroom_body_5zone import MushroomBody5Zone, _fused_mb_5zone_edge_cascade
from flynet.inputs.world_and_rl import WorldAndNaturalRLPort


def _max_abs_diff_t(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach() - b.detach()).abs().max().item())


def _max_abs_diff_np(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _assert_finite_tensor(t: torch.Tensor, label: str) -> None:
    n_bad = int((~torch.isfinite(t)).sum().item())
    assert n_bad == 0, f"Found {n_bad} NaN/Inf values in {label}"


def _assert_finite_array(a: np.ndarray, label: str) -> None:
    arr = np.asarray(a, dtype=np.float64)
    n_bad = int((~np.isfinite(arr)).sum())
    assert n_bad == 0, f"Found {n_bad} NaN/Inf values in {label}"


def _verify_schema_v2_npz_invariants(ckpt_path: Path, mb: MushroomBody5Zone) -> set[str]:
    """Assert pickle-free load, schema v2 metadata, and dynamic-only MB buffer serialization."""
    with np.load(ckpt_path, allow_pickle=False) as z:
        files = set(z.files)
        for k in z.files:
            arr = z[k]
            assert arr.dtype != object, f"Checkpoint key '{k}' has forbidden object dtype"

        assert "meta__schema_version" in files
        assert int(z["meta__schema_version"][0]) == 2
        assert str(z["meta__flynet_version"][0]) == flynet.__version__

        # Verify dynamic-only MB serialization: static topology buffers MUST be absent!
        all_mb_bufs = {name for name, _ in mb.named_buffers()}
        dyn_mb_bufs = set(mb._DYNAMIC_BUFFER_NAMES)
        static_mb_bufs = all_mb_bufs - dyn_mb_bufs
        assert len(static_mb_bufs) >= 40, f"Expected >=40 static MB topology buffers, found {len(static_mb_bufs)}"

        leaked_static = [f"mb_b__{name}" for name in sorted(static_mb_bufs) if f"mb_b__{name}" in files]
        assert not leaked_static, f"Static MB topology buffers leaked into .npz checkpoint: {leaked_static[:10]}"

        for req_dyn in ("edge_w", "edge_orb2", "edge_stm" if "edge_stm" in dyn_mb_bufs else "edge_arm", "c_da_kc"):
            assert f"mb_b__{req_dyn}" in files, f"Missing required dynamic MB buffer mb_b__{req_dyn}"
        return files


def _synthesize_legacy_v12_checkpoint(v2_ckpt: Path, legacy_ckpt: Path, mb: MushroomBody5Zone) -> None:
    """Build a strictly pickle-free legacy v1.2 checkpoint (`len(visc_t__state_vec) == 55`, B=4, no schema_version)."""
    v12_arrays: dict[str, np.ndarray] = {}
    v13_only_dend = {
        "g_ach_fast_branch",
        "g_ach_slow_branch",
        "g_ort_branch",
        "m_bk_branch",
        "_ext_ge_b",
        "_ext_gi_b",
        "_ext_glucl_b",
        "_ext_glu_b",
        "_ext_i_b_pA",
        "_ext_b_flags_t",
    }
    v13_only_mb = set(getattr(mb, "_V13_ZERO_COMPAT_BUFFERS", ()))

    with np.load(v2_ckpt, allow_pickle=False) as z:
        # Legacy v1.2 top-level metadata (explicitly NO meta__schema_version, NO in_*/out_*/pharm__/eng_ext__)
        v12_arrays["meta_preset"] = z["meta__preset"].copy()
        v12_arrays["meta_num_neurons"] = z["meta__num_neurons"].copy()
        v12_arrays["meta_sim_time_ms"] = z["meta__sim_time_ms"].copy()
        v12_arrays["meta_body_temp_c"] = z["meta__body_temp_c"].copy()
        v12_arrays["meta_seed"] = z["meta__seed"].copy()
        v12_arrays["eng_rng_state"] = z["eng_rng__state"].copy()
        v12_arrays["eng_w_tri_km_vals"] = z["eng_w_tri_km_vals"].copy()

        # Legacy v1.2 dendrite metadata (B=4)
        v12_arrays["dend_meta__num_neurons"] = z["dend_m__num_neurons"].copy()
        v12_arrays["dend_meta__n_branches"] = np.array([4], dtype=np.int64)
        v12_arrays["dend_meta__enable_nmda"] = z["dend_m__enable_nmda"].copy()
        v12_arrays["dend_meta__sim_time_ms"] = z["dend_m__sim_time_ms"].copy()

        # Legacy v1.2 MB / Glia / Viscera / Peptides metadata
        v12_arrays["mb_frozen"] = z["mb_m__frozen"].copy()
        v12_arrays["mb_step_counter"] = z["mb_m__step_counter"].copy()
        v12_arrays["glia_meta__num_neurons"] = z["glia_m__num_neurons"].copy()
        v12_arrays["glia_meta__sim_time_ms"] = z["glia_m__sim_time_ms"].copy()
        v12_arrays["visc_meta__num_neurons"] = z["visc_m__num_neurons"].copy()
        v12_arrays["pep_meta__num_neurons"] = z["pep_m__num_neurons"].copy()
        v12_arrays["pep_meta__num_peptides"] = z["pep_m__num_peptides"].copy()
        v12_arrays["pep_meta__dt_ms"] = z["pep_m__dt_ms"].copy()
        v12_arrays["pep_meta__update_interval_ms"] = z["pep_m__update_interval_ms"].copy()
        v12_arrays["pep_meta__step_counter"] = z["pep_m__step_counter"].copy()
        v12_arrays["pep_meta__sim_time_ms"] = z["pep_m__sim_time_ms"].copy()

        for key in z.files:
            if key.startswith("eng_t__"):
                v12_arrays[key] = z[key].copy()
            elif key.startswith("dend_t__"):
                sub = key[len("dend_t__") :]
                if sub in v13_only_dend:
                    continue
                arr = z[key]
                if arr.ndim == 2 and arr.shape[1] == 8:
                    v12_arrays[key] = arr[:, :4].copy()
                else:
                    v12_arrays[key] = arr.copy()
            elif key.startswith("mb_b__"):
                sub = key[len("mb_b__") :]
                if sub in v13_only_mb:
                    continue
                v12_arrays[key] = z[key].copy()
            elif key.startswith("pan_p__") or key.startswith("pan_m__"):
                v12_arrays[key] = z[key].copy()
            elif key.startswith("glia_t__"):
                v12_arrays[key] = z[key].copy()
            elif key == "visc_t__state_vec":
                v12_arrays[key] = z[key][:55].copy()
            elif key == "visc_t__cached_neural_batch":
                v12_arrays[key] = z[key].copy()
            elif key.startswith("pep_t__"):
                v12_arrays[key] = z[key].copy()

    with open(legacy_ckpt, "wb") as fh:
        np.savez(fh, **v12_arrays)


def _make_deterministic_multimodal_inputs(n_total: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(202612)
    frames = [rng.integers(0, 255, size=(32, 64, 3), dtype=np.uint8) for _ in range(n_total)]
    t_ax = np.linspace(0.0, 2.0 * np.pi, 16, dtype=np.float32)[:, None]
    stereo = np.array([[1.0, 1.07]], dtype=np.float32)
    audios = [(0.18 * np.sin(t_ax * stereo + 0.15 * k)).astype(np.float32) for k in range(n_total)]
    return frames, audios


def _step_kwargs(k: int, frames: list[np.ndarray], audios: list[np.ndarray]) -> dict[str, Any]:
    return {
        "step_ms": 1,
        "vision": frames[k],
        "audio": audios[k],
        "odor": {"apple_cider_vinegar": 0.75 if (k % 2 == 0) else 0.35},
        "sugar": 0.80 if k < 20 else 0.0,
        "wind_vec": (0.18, -0.06 if (k % 3 != 0) else 0.05),
    }


def test_r3_a8_checkpoint_zero_drift_core_and_full_multimodal_prime_step(tmp_path: Path) -> None:
    """Verify exact 0.0-drift CPU checkpoints (core+HH+quantal+minis+pharm & full multimodal), compression & v1.2 compat."""
    t_pre = 27
    t_post = 35

    # -----------------------------------------------------------------------
    # 1. Core `_step_core_1ms` with 25 us HH + B=8 dendrites + quantal noise + minis + pharmacology
    # -----------------------------------------------------------------------
    core_kw: dict[str, Any] = {
        "preset": "lite_6k",
        "body": "dn_direct",
        "device": "cpu",
        "enable_subms_hh": True,
        "hh_substeps": 40,
        "enable_quantal_noise": True,
        "enable_spontaneous_minis": True,
        "dendrite_topology": "4p4d",
    }
    core_a = FlyNet(**core_kw, seed=77)
    assert core_a.dendrites is not None and core_a.dendrites.n_branches == 8
    assert core_a.hh_solver is not None
    core_a.apply_drug("picrotoxin", 0.6, tau_onset_ms=50.0)
    core_a.apply_drug("octopamine", 2.0, tau_onset_ms=40.0)

    for k in range(t_pre):
        core_a._step_core_1ms(
            sugar_input=0.6 if k < 15 else 0.0,
            wind_fwd=0.15,
            wind_lat=-0.05,
            cva_pheromone=0.25 if (k % 4 == 0) else 0.0,
        )

    ckpt_core = tmp_path / "core_hh_quantal_prime27.npz"
    core_a.save(ckpt_core)
    assert core_a.mb is not None
    _verify_schema_v2_npz_invariants(ckpt_core, core_a.mb)

    # Deliberately start core_b with a DIFFERENT seed to prove RNG state comes solely from checkpoint!
    core_b = FlyNet(**core_kw, seed=3)
    core_b.load(ckpt_core)

    for k in range(t_post):
        inp = {
            "sugar_input": 0.4 if (k % 3 == 0) else 0.0,
            "wind_fwd": 0.12,
            "wind_lat": 0.04,
            "cva_pheromone": 0.2 if (k % 5 == 0) else 0.0,
        }
        core_a._step_core_1ms(**inp)
        core_b._step_core_1ms(**inp)

    assert core_b.dendrites is not None and core_b.glia is not None and core_b.peptides is not None
    assert core_b.mb is not None and core_b.pan_plasticity is not None and core_b.viscera is not None
    assert core_b.hh_solver is not None
    assert core_a.glia is not None and core_a.peptides is not None
    assert core_a.pan_plasticity is not None and core_a.viscera is not None

    core_diffs = {
        "v_dend_mV": _max_abs_diff_t(core_a.engine.v_dend_mV, core_b.engine.v_dend_mV),
        "v_siz_mV": _max_abs_diff_t(core_a.engine.v_siz_mV, core_b.engine.v_siz_mV),
        "v_branch_mV": _max_abs_diff_t(core_a.dendrites.v_branch_mV, core_b.dendrites.v_branch_mV),
        "last_spikes": _max_abs_diff_t(core_a.engine.last_spikes, core_b.engine.last_spikes),
        "atp": _max_abs_diff_t(core_a.glia.atp, core_b.glia.atp),
        "k_ext_mM": _max_abs_diff_t(core_a.glia.k_ext_mM, core_b.glia.k_ext_mM),
        "c_pep": _max_abs_diff_t(core_a.peptides.c_pep, core_b.peptides.c_pep),
        "r_occ": _max_abs_diff_t(core_a.peptides.r_occ, core_b.peptides.r_occ),
        "w_branch_vals": _max_abs_diff_t(
            core_a.dendrites.w_branch_spmv.values(), core_b.dendrites.w_branch_spmv.values()
        ),
        "edge_w": _max_abs_diff_t(core_a.mb.edge_w, core_b.mb.edge_w),
        "cx_mult": _max_abs_diff_t(core_a.pan_plasticity.cx_mult, core_b.pan_plasticity.cx_mult),
        "viscera.state_vec": _max_abs_diff_t(
            core_a.viscera.state_dict()["state_vec"], core_b.viscera.state_dict()["state_vec"]
        ),
        "pharm._eff_uM": _max_abs_diff_np(core_a.pharmacology._eff_uM, core_b.pharmacology._eff_uM),
        "hh_m_na": _max_abs_diff_t(core_a.hh_solver.state_dict()["tensors"]["m_na"], core_b.hh_solver.state_dict()["tensors"]["m_na"]),
    }
    for k, val in core_diffs.items():
        assert val == 0.0, f"Core prime-step 27->35ms non-zero drift on '{k}': {val:.3e}"

    # -----------------------------------------------------------------------
    # 2. Full Closed-Loop `FlyNet.step()` (MuJoCo + Vision + Audio + World + Opto/Heating + Pharm)
    #    at prime t_pre=27 ms -> t_post=35 ms, testing BOTH uncompressed & `compressed=True`!
    # -----------------------------------------------------------------------
    frames, audios = _make_deterministic_multimodal_inputs(t_pre + t_post)
    full_kw: dict[str, Any] = {
        "preset": "lite_6k",
        "body": "mujoco_treadmill",
        "device": "cpu",
        "step_ms": 1,
    }
    full_a = FlyNet(**full_kw, seed=99)
    full_a.apply_drug("picrotoxin", 0.5, tau_onset_ms=60.0)
    full_a.apply_drug("octopamine", 1.5, tau_onset_ms=45.0)
    full_a.opto.stimulate("PAM", intensity_mw_mm2=1.2, opsin="CsChrimson", duration_ms=55.0, enable_heating=True)

    for k in range(t_pre):
        full_a.step(**_step_kwargs(k, frames, audios))

    assert full_a.opto.optical_heating_delta_c > 0.0, "Expected non-zero optical tissue heating at t=27 ms"

    ckpt_uncomp = tmp_path / "full_multimodal_prime27.npz"
    ckpt_comp = tmp_path / "full_multimodal_prime27_compressed.npz"
    full_a.save(ckpt_uncomp, compressed=False)
    full_a.save(ckpt_comp, compressed=True)

    assert full_a.mb is not None
    _verify_schema_v2_npz_invariants(ckpt_uncomp, full_a.mb)
    _verify_schema_v2_npz_invariants(ckpt_comp, full_a.mb)
    assert ckpt_comp.stat().st_size < ckpt_uncomp.stat().st_size, "Expected compressed=True .npz to be strictly smaller"

    full_b = FlyNet(**full_kw, seed=7)
    full_b.load(ckpt_uncomp)
    full_c = FlyNet(**full_kw, seed=13)
    full_c.load(ckpt_comp)

    res_a = res_b = res_c = None
    for k in range(t_pre, t_pre + t_post):
        kw = _step_kwargs(k, frames, audios)
        res_a = full_a.step(**kw)
        res_b = full_b.step(**kw)
        res_c = full_c.step(**kw)

    assert res_a is not None and res_b is not None and res_c is not None
    for tag, cand, res_cand in (("uncompressed", full_b, res_b), ("compressed", full_c, res_c)):
        assert cand.dendrites is not None and cand.glia is not None and cand.peptides is not None
        assert cand.mb is not None and cand.pan_plasticity is not None and cand.viscera is not None
        assert full_a.dendrites is not None and full_a.glia is not None and full_a.peptides is not None
        assert full_a.pan_plasticity is not None and full_a.viscera is not None

        diffs = {
            "v_dend_mV": _max_abs_diff_t(full_a.engine.v_dend_mV, cand.engine.v_dend_mV),
            "v_siz_mV": _max_abs_diff_t(full_a.engine.v_siz_mV, cand.engine.v_siz_mV),
            "v_branch_mV": _max_abs_diff_t(full_a.dendrites.v_branch_mV, cand.dendrites.v_branch_mV),
            "last_spikes": _max_abs_diff_t(full_a.engine.last_spikes, cand.engine.last_spikes),
            "atp": _max_abs_diff_t(full_a.glia.atp, cand.glia.atp),
            "k_ext_mM": _max_abs_diff_t(full_a.glia.k_ext_mM, cand.glia.k_ext_mM),
            "c_pep": _max_abs_diff_t(full_a.peptides.c_pep, cand.peptides.c_pep),
            "r_occ": _max_abs_diff_t(full_a.peptides.r_occ, cand.peptides.r_occ),
            "w_branch_vals": _max_abs_diff_t(
                full_a.dendrites.w_branch_spmv.values(), cand.dendrites.w_branch_spmv.values()
            ),
            "edge_w": _max_abs_diff_t(full_a.mb.edge_w, cand.mb.edge_w),
            "cx_mult": _max_abs_diff_t(full_a.pan_plasticity.cx_mult, cand.pan_plasticity.cx_mult),
            "viscera.state_vec": _max_abs_diff_t(
                full_a.viscera.state_dict()["state_vec"], cand.viscera.state_dict()["state_vec"]
            ),
            "vision.v_r": _max_abs_diff_t(full_a.vision_port.v_r, cand.vision_port.v_r),
            "world._r_star": _max_abs_diff_np(full_a.world_port._r_star, cand.world_port._r_star),
            "audition._d_mech": _max_abs_diff_np(full_a.audition_port._d_mech, cand.audition_port._d_mech),
            "mujoco.qpos": _max_abs_diff_np(full_a.body_port.data.qpos, cand.body_port.data.qpos),
            "mujoco.qvel": _max_abs_diff_np(full_a.body_port.data.qvel, cand.body_port.data.qvel),
            "motor.forward": abs(float(res_a.motor.forward) - float(res_cand.motor.forward)),
            "motor.turn": abs(float(res_a.motor.turn) - float(res_cand.motor.turn)),
            "opto.heating": abs(full_a.opto.optical_heating_delta_c - cand.opto.optical_heating_delta_c),
            "pharm._eff_uM": _max_abs_diff_np(full_a.pharmacology._eff_uM, cand.pharmacology._eff_uM),
        }
        for k, val in diffs.items():
            assert val == 0.0, f"Full multimodal ({tag}) prime-step 27->35ms non-zero drift on '{k}': {val:.3e}"

    # -----------------------------------------------------------------------
    # 3. Backward-Compatible Loading of Synthesized Legacy v1.2 Checkpoint
    #    (len(visc_t__state_vec) == 55, B=4 dendrites, no meta__schema_version, no in_*/out_*)
    # -----------------------------------------------------------------------
    ckpt_legacy = tmp_path / "legacy_v12_compat.npz"
    _synthesize_legacy_v12_checkpoint(ckpt_uncomp, ckpt_legacy, full_a.mb)

    with np.load(ckpt_legacy, allow_pickle=False) as zl:
        lfiles = set(zl.files)
        assert "meta__schema_version" not in lfiles
        assert len(zl["visc_t__state_vec"]) == 55
        assert int(zl["dend_meta__n_branches"][0]) == 4
        assert not any(k.startswith(("in_", "out_", "pharm__")) for k in lfiles)

    full_c.load(ckpt_legacy)
    assert full_c.viscera is not None and len(full_c.viscera.state_dict()["state_vec"]) == 94
    assert full_c.dendrites is not None and full_c.dendrites.n_branches == 8
    assert not full_c.pharmacology.is_active
    res_leg = full_c.step(step_ms=5, vision=frames[0], audio=audios[0], odor={"apple_cider_vinegar": 0.6})
    _assert_finite_tensor(full_c.engine.v_dend_mV, "legacy_v12.v_dend_mV")
    _assert_finite_tensor(full_c.dendrites.v_branch_mV, "legacy_v12.v_branch_mV")
    assert np.isfinite(res_leg.motor.forward) and np.isfinite(res_leg.motor.turn)


def _verify_gap_coo_vs_csr_parity(fly: FlyNet) -> None:
    """Verify compact COO gap-junction `index_add_` matches CSR `torch.sparse.mm` within `<= 1e-3`."""
    eng = fly.engine
    v_d = eng.v_dend_mV.detach().clone()
    v_s = eng.v_siz_mV.detach().clone()

    igap_d_coo = torch.zeros_like(v_d)
    if eng._gap_d_row.numel() > 0:
        igap_d_coo.index_add_(0, eng._gap_d_row, eng._gap_d_val * v_d.index_select(0, eng._gap_d_col))
    igap_d_csr = torch.sparse.mm(eng.gap_d_csr, v_d.unsqueeze(1)).squeeze(1)
    diff_d = _max_abs_diff_t(igap_d_coo, igap_d_csr)
    assert diff_d <= 1e-3, f"Gap dendritic COO vs CSR mismatch on {eng.device}: {diff_d:.3e}"

    igap_s_coo = torch.zeros_like(v_s)
    if eng._gap_s_row.numel() > 0:
        igap_s_coo.index_add_(0, eng._gap_s_row, eng._gap_s_val * v_s.index_select(0, eng._gap_s_col))
    igap_s_csr = torch.sparse.mm(eng.gap_s_csr, v_s.unsqueeze(1)).squeeze(1)
    diff_s = _max_abs_diff_t(igap_s_coo, igap_s_csr)
    assert diff_s <= 1e-3, f"Gap SIZ COO vs CSR mismatch on {eng.device}: {diff_s:.3e}"


def _verify_batched_orn_vs_single_channel_parity(fly: FlyNet) -> None:
    """Verify batched 1-transfer ORN injection matches per-glomerulus loop injection within `<= 1e-5`."""
    eng = fly.engine
    wld: WorldAndNaturalRLPort = fly.world_port
    wld._ensure_engine_bindings(eng)
    assert wld._orn_flat_idx_gpu is not None and wld._orn_flat_slot_gpu is not None

    rng = np.random.default_rng(4242)
    g_eff = rng.uniform(0.0, 6.0, size=(2, 53))
    g_scaled_106 = (g_eff * wld._orn_lr_gain).reshape(106)

    # Path 1: Batched single-transfer index_add_
    ge_batched = torch.zeros(eng.num_neurons, dtype=torch.float32, device=eng.device)
    g_106_f32 = np.where(g_scaled_106 > 1e-4, g_scaled_106, 0.0).astype(np.float32, copy=False)
    g_106_dev = torch.from_numpy(g_106_f32).to(device=eng.device)
    ge_batched.index_add_(0, wld._orn_flat_idx_gpu, g_106_dev.index_select(0, wld._orn_flat_slot_gpu))

    # Path 2: Reference single-channel per-side per-glomerulus loop
    ge_loop = torch.zeros(eng.num_neurons, dtype=torch.float32, device=eng.device)
    for s_i in (0, 1):
        for gi in range(53):
            idx_np = wld._orn_lr_indices[s_i][gi]
            if len(idx_np) == 0:
                continue
            gv = float(g_scaled_106[s_i * 53 + gi])
            if gv > 1e-4:
                idx_t = torch.as_tensor(idx_np, dtype=torch.long, device=eng.device)
                ge_loop.index_add_(0, idx_t, torch.full((len(idx_np),), gv, dtype=torch.float32, device=eng.device))

    diff_orn = _max_abs_diff_t(ge_batched, ge_loop)
    assert diff_orn <= 1e-5, f"Batched ORN vs single-channel parity mismatch on {eng.device}: {diff_orn:.3e}"


def test_r3_a8_win32_cuda_zero_hang_and_kernel_parity(tmp_path: Path) -> None:
    """Verify Win32 NVFuser safety invariant, COO/ORN kernel parity, 500+50 CUDA zero-hang steps, CUDAGraph & CUDA ckpt."""
    # -----------------------------------------------------------------------
    # 1. Always-Run Win32 CUDA NVFuser Safety Invariant & CPU Kernel Parity
    # -----------------------------------------------------------------------
    assert not isinstance(_fused_mb_5zone_edge_cascade, torch.jit.ScriptFunction), (
        "_fused_mb_5zone_edge_cascade MUST NOT be decorated with @torch.jit.script (Win32 CUDA NVFuser hang risk)"
    )
    assert inspect.isfunction(_fused_mb_5zone_edge_cascade)

    fly_cpu = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", seed=17, step_ms=1)
    fly_cpu.step(step_ms=2, odor={"apple_cider_vinegar": 0.7})
    _verify_gap_coo_vs_csr_parity(fly_cpu)
    _verify_batched_orn_vs_single_channel_parity(fly_cpu)
    del fly_cpu

    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable; CPU invariants & kernel parity checks passed")

    # -----------------------------------------------------------------------
    # 2. CUDA Kernel Parity (COO gap-junction & Batched ORN) + CUDAGraph vs Eager Parity
    # -----------------------------------------------------------------------
    frames, audios = _make_deterministic_multimodal_inputs(64)

    fly_cg = FlyNet(preset="lite_6k", body="dn_direct", device="cuda", seed=42, step_ms=1)
    fly_eg = FlyNet(preset="lite_6k", body="dn_direct", device="cuda", seed=42, step_ms=1)
    assert fly_cg.mb is not None and fly_eg.mb is not None
    fly_eg.mb._enable_cuda_graph = False

    for k in range(30):
        kw = _step_kwargs(k, frames, audios)
        fly_cg.step(**kw)
        fly_eg.step(**kw)
    torch.cuda.synchronize()

    assert fly_cg.mb._cuda_graph is not None and not fly_cg.mb._cuda_graph_failed, (
        "Expected Win32-safe MushroomBody5Zone CUDAGraph capture to succeed on CUDA"
    )
    assert _max_abs_diff_t(fly_cg.mb.edge_w, fly_eg.mb.edge_w) <= 1e-4
    assert _max_abs_diff_t(fly_cg.engine.v_dend_mV, fly_eg.engine.v_dend_mV) <= 1e-4
    assert _max_abs_diff_t(fly_cg.engine.v_siz_mV, fly_eg.engine.v_siz_mV) <= 1e-4
    assert fly_cg.glia is not None and fly_eg.glia is not None
    assert _max_abs_diff_t(fly_cg.glia.atp, fly_eg.glia.atp) <= 1e-4

    _verify_gap_coo_vs_csr_parity(fly_cg)
    _verify_batched_orn_vs_single_channel_parity(fly_cg)
    del fly_eg

    # -----------------------------------------------------------------------
    # 3. 500 Consecutive 1 ms CUDA Steps on `lite_6k` (Zero Hangs, Zero NaNs/Infs)
    # -----------------------------------------------------------------------
    assert fly_cg.dendrites is not None and fly_cg.dendrites.n_branches == 8
    for k in range(500):
        fly_cg.step(
            step_ms=1,
            vision=frames[k % len(frames)] if (k % 5 == 0) else None,
            audio=audios[k % len(audios)] if (k % 5 == 0) else None,
            odor={"apple_cider_vinegar": 0.65},
            sugar=0.5 if k < 50 else 0.0,
            wind_vec=(0.14, -0.04),
        )
    torch.cuda.synchronize()

    assert fly_cg.peptides is not None and fly_cg.viscera is not None and fly_cg.pan_plasticity is not None
    _assert_finite_tensor(fly_cg.engine.v_dend_mV, "lite_6k_cuda_500.v_dend_mV")
    _assert_finite_tensor(fly_cg.engine.v_siz_mV, "lite_6k_cuda_500.v_siz_mV")
    _assert_finite_tensor(fly_cg.dendrites.v_branch_mV, "lite_6k_cuda_500.v_branch_mV")
    _assert_finite_tensor(fly_cg.mb.edge_w, "lite_6k_cuda_500.mb.edge_w")
    _assert_finite_tensor(fly_cg.glia.atp, "lite_6k_cuda_500.glia.atp")
    _assert_finite_tensor(fly_cg.glia.k_ext_mM, "lite_6k_cuda_500.glia.k_ext_mM")
    _assert_finite_tensor(fly_cg.peptides.c_pep, "lite_6k_cuda_500.peptides.c_pep")
    _assert_finite_tensor(fly_cg.pan_plasticity.cx_mult, "lite_6k_cuda_500.pan.cx_mult")
    _assert_finite_tensor(fly_cg.viscera.state_dict()["state_vec"], "lite_6k_cuda_500.viscera.state_vec")
    _assert_finite_tensor(fly_cg.vision_port.v_r, "lite_6k_cuda_500.vision.v_r")
    _assert_finite_array(fly_cg.world_port._r_star, "lite_6k_cuda_500.world._r_star")
    _assert_finite_array(fly_cg.audition_port._d_mech, "lite_6k_cuda_500.audition._d_mech")
    del fly_cg
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 4. 50 Consecutive 1 ms CUDA Steps on `fast_75k` (Zero Hangs, Zero NaNs/Infs)
    # -----------------------------------------------------------------------
    fly_75k = FlyNet(preset="fast_75k", body="dn_direct", device="cuda", seed=42, step_ms=1)
    assert fly_75k.num_neurons == 71_111
    assert fly_75k.dendrites is not None and fly_75k.dendrites.n_branches == 8
    for k in range(50):
        fly_75k.step(
            step_ms=1,
            vision=frames[k % len(frames)] if (k % 5 == 0) else None,
            audio=audios[k % len(audios)] if (k % 5 == 0) else None,
            odor={"apple_cider_vinegar": 0.70},
            sugar=0.5 if k < 10 else 0.0,
            wind_vec=(0.12, 0.0),
        )
    torch.cuda.synchronize()
    assert fly_75k.mb is not None and fly_75k.glia is not None
    assert fly_75k.peptides is not None and fly_75k.viscera is not None
    _assert_finite_tensor(fly_75k.engine.v_dend_mV, "fast_75k_cuda_50.v_dend_mV")
    _assert_finite_tensor(fly_75k.engine.v_siz_mV, "fast_75k_cuda_50.v_siz_mV")
    _assert_finite_tensor(fly_75k.dendrites.v_branch_mV, "fast_75k_cuda_50.v_branch_mV")
    _assert_finite_tensor(fly_75k.mb.edge_w, "fast_75k_cuda_50.mb.edge_w")
    _assert_finite_tensor(fly_75k.glia.atp, "fast_75k_cuda_50.glia.atp")
    _assert_finite_tensor(fly_75k.peptides.c_pep, "fast_75k_cuda_50.peptides.c_pep")
    _assert_finite_tensor(fly_75k.viscera.state_dict()["state_vec"], "fast_75k_cuda_50.viscera.state_vec")
    del fly_75k
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 5. CUDA Prime-Step 27 ms -> 35 ms Checkpoint Reload Parity
    # -----------------------------------------------------------------------
    t_pre = 27
    t_post = 35
    ckpt_cuda = tmp_path / "cuda_prime27.npz"

    cuda_a = FlyNet(preset="lite_6k", body="mujoco_treadmill", device="cuda", seed=101, step_ms=1)
    cuda_a.apply_drug("picrotoxin", 0.5, tau_onset_ms=50.0)
    cuda_a.opto.stimulate("PAM", intensity_mw_mm2=1.0, opsin="CsChrimson", duration_ms=45.0, enable_heating=True)

    for k in range(t_pre):
        cuda_a.step(**_step_kwargs(k, frames, audios))
    cuda_a.save(ckpt_cuda)

    cuda_b = FlyNet(preset="lite_6k", body="mujoco_treadmill", device="cuda", seed=5, step_ms=1)
    cuda_b.load(ckpt_cuda)

    # Exact 0.0 bit-for-bit restoration right after load at t = 27 ms across all subsystems
    assert cuda_a.dendrites is not None and cuda_b.dendrites is not None
    assert cuda_a.mb is not None and cuda_b.mb is not None
    assert cuda_a.viscera is not None and cuda_b.viscera is not None
    assert _max_abs_diff_t(cuda_a.engine.v_dend_mV, cuda_b.engine.v_dend_mV) == 0.0
    assert _max_abs_diff_t(cuda_a.engine.v_siz_mV, cuda_b.engine.v_siz_mV) == 0.0
    assert _max_abs_diff_t(cuda_a.dendrites.v_branch_mV, cuda_b.dendrites.v_branch_mV) == 0.0
    assert _max_abs_diff_t(cuda_a.mb.edge_w, cuda_b.mb.edge_w) == 0.0
    assert _max_abs_diff_t(cuda_a.viscera.state_dict()["state_vec"], cuda_b.viscera.state_dict()["state_vec"]) == 0.0
    assert _max_abs_diff_np(cuda_a.pharmacology._eff_uM, cuda_b.pharmacology._eff_uM) == 0.0
    assert _max_abs_diff_np(cuda_a.body_port.data.qpos, cuda_b.body_port.data.qpos) == 0.0
    assert _max_abs_diff_np(cuda_a.body_port.data.qvel, cuda_b.body_port.data.qvel) == 0.0

    sp_tot_a = 0
    sp_tot_b = 0
    res_ca = res_cb = None
    for k in range(t_pre, t_pre + t_post):
        kw = _step_kwargs(k, frames, audios)
        res_ca = cuda_a.step(**kw)
        res_cb = cuda_b.step(**kw)
        sp_tot_a += res_ca.telemetry.total_spikes
        sp_tot_b += res_cb.telemetry.total_spikes
    torch.cuda.synchronize()

    assert res_ca is not None and res_cb is not None
    assert abs(sp_tot_a - sp_tot_b) == 0, f"CUDA prime-step total_spikes_diff={abs(sp_tot_a - sp_tot_b)} != 0"
    assert _max_abs_diff_t(cuda_a.engine.last_spikes, cuda_b.engine.last_spikes) == 0.0
    assert _max_abs_diff_t(cuda_a.mb.edge_w, cuda_b.mb.edge_w) == 0.0
    assert _max_abs_diff_t(cuda_a.viscera.state_dict()["state_vec"], cuda_b.viscera.state_dict()["state_vec"]) == 0.0
    assert _max_abs_diff_np(cuda_a.pharmacology._eff_uM, cuda_b.pharmacology._eff_uM) == 0.0
    assert _max_abs_diff_np(cuda_a.body_port.data.qpos, cuda_b.body_port.data.qpos) == 0.0
    assert _max_abs_diff_np(cuda_a.body_port.data.qvel, cuda_b.body_port.data.qvel) == 0.0
    assert abs(float(res_ca.motor.forward) - float(res_cb.motor.forward)) == 0.0
    assert abs(float(res_ca.motor.turn) - float(res_cb.motor.turn)) == 0.0
    # Note: GPU cuSPARSE / COO index_add_ uses non-associative float32 atomicAdd (~1-4 ULPs <= 1e-4 mV)
    assert _max_abs_diff_t(cuda_a.engine.v_dend_mV, cuda_b.engine.v_dend_mV) <= 1e-4
    assert _max_abs_diff_t(cuda_a.engine.v_siz_mV, cuda_b.engine.v_siz_mV) <= 1e-4
    assert _max_abs_diff_t(cuda_a.dendrites.v_branch_mV, cuda_b.dendrites.v_branch_mV) <= 1e-4
