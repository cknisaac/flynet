"""R5 Audit Regression Guards for Core, API, and 3D Worlds (Critical #1-#7 & Moderate #1-#5).

Fast, deterministic regression tests ensuring every verified audit finding stays fixed:
- Critical #1: Bristle-touch latch clears cleanly when `bristle_touch` stops + male/female docstring.
- Critical #2: Wind vector is never double-rotated by neck `head_angles_rad` across all body modes.
- Critical #3: Cross-seed `FlyNet.load()` rebuilds `SpatialNeuromodulatorGrid` CSRs & invalidates CUDA Graph;
               empty tissue mask guard; peptide release scaling ratio when update intervals differ.
- Critical #4: Public `apply_developmental_variability(fly, seed)` syncs metadata, derived caches & `save()`.
- Critical #5: `TwoFlyDyad` delivers Sex Peptide to native `sex="female"` on copulation & `female_mated=True`.
- Critical #6 + Moderate #4: `VisceraEndocrineCircadianEngine` 0.0 checkpoint drift with `enable_neuropeptides=False`
               (keeping `len(visc_t__state_vec) == 94`) + SEZ MN11/MN12 drive restored on `load_state_dict()`.
- Critical #7: `MaleCNSEngine.reset_state()` resets `_ge_mod`, `_gk_extra`, `_gk_dend_mod`, `_axo_presyn_gate`
               giving 0.0 drift vs fresh `FlyNet`.
- Moderate #1: `MushroomBody5Zone.reset_state(reset_traces=True)` resets `_step_counter = 0`.
- Moderate #2: `glia.er5_slow_wave_power` / `er5_slow_wave_hz` getters are side-effect-free.
- Moderate #5: `PanCNSPlasticity.reset_state()` / legacy `load_state_dict()` + `FlyArena3D.reset()` restores
               initial `landmarks` and `food_patches`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import flynet.api as flynet_api
from flynet import (
    FlyNet,
    IndividualityConfig,
    SpatialNeuromodConfig,
    SpatialNeuromodulatorGrid,
    apply_developmental_variability,
)
from flynet.api import _wind_to_head_frame
from flynet.worlds.arena_3d import (
    Arena3DConfig,
    FlyArena3D,
    FlyPose3D,
    FoodPatch,
    VisualLandmark,
    euler_ypr_to_rotmat,
    quat_to_rotmat,
)
from flynet.worlds.social_dyad import DyadConfig, TwoFlyDyad


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _csr_max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    """Exact max-abs diff between two CSR tensors (checking crow, col, and values)."""
    assert tuple(a.shape) == tuple(b.shape), f"CSR shape mismatch: {a.shape} vs {b.shape}"
    assert torch.equal(a.crow_indices().cpu(), b.crow_indices().cpu()), "CSR crow_indices mismatch"
    assert torch.equal(a.col_indices().cpu(), b.col_indices().cpu()), "CSR col_indices mismatch"
    va = a.values().detach().cpu()
    vb = b.values().detach().cpu()
    if va.numel() == 0:
        return 0.0
    return float((va - vb).abs().max().item())


class _SpyBristleBodyPort:
    """Wraps a real body port to expose `set_bristle_touch` + `_bristle_drive_10` identically to MuJoCo."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._bristle_drive_10 = np.zeros(10, dtype=np.float64)
        self.calls: list[np.ndarray] = []

    def set_bristle_touch(self, drive_10: Any) -> np.ndarray:
        arr = np.asarray(drive_10, dtype=np.float64).reshape(10).copy()
        self._bristle_drive_10[:] = arr
        self.calls.append(arr)
        return self._bristle_drive_10.copy()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# ---------------------------------------------------------------------------
# Critical #1 — Permanent bristle_touch latch + accurate api.py docstring
# ---------------------------------------------------------------------------
def test_critical_1_bristle_touch_clears_and_api_docstring() -> None:
    doc = flynet_api.__doc__ or ""
    assert "male" in doc.lower() and "female" in doc.lower(), "api.py docstring must mention both male and female"
    assert "fru" in doc.lower() and "dsx" in doc.lower(), "api.py docstring must mention fru/dsx circuits"

    fly = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=42,
        enable_3d_dendrites=False,
        enable_glia_sleep=False,
        enable_viscera_endocrine=False,
        enable_neuropeptides=False,
    )
    spy = _SpyBristleBodyPort(fly.body_port)
    fly.body_port = spy

    # Step 1: apply bristle touch -> world_port drives sensory neurons directly (no body_port bypass in v1.5.1!)
    fly.step(bristle_touch={"eye_L": 0.9, "notum_R": 0.6}, step_ms=1)
    assert float(np.max(spy._bristle_drive_10)) == 0.0
    assert float(np.max(fly.world_port.last_bristle_drive_10)) > 0.5

    # Step 2: omit bristle_touch -> world_port decays to 0 cleanly
    fly.step(step_ms=1)
    assert float(np.max(fly.world_port.last_bristle_drive_10)) == 0.0
    assert float(np.max(spy._bristle_drive_10)) == 0.0

    # Also verify on real mujoco_treadmill when mujoco is installed
    try:
        import mujoco  # noqa: F401
    except Exception:
        return
    fly_mj = FlyNet(
        preset="lite_6k",
        body="mujoco_treadmill",
        device="cpu",
        seed=42,
        enable_3d_dendrites=False,
        enable_glia_sleep=False,
        enable_viscera_endocrine=False,
        enable_neuropeptides=False,
    )
    fly_mj.step(bristle_touch={"eye_L": 0.85}, step_ms=1)
    assert float(np.max(fly_mj.world_port.last_bristle_drive_10)) > 0.5
    assert float(np.max(fly_mj.body_port._bristle_drive_10)) == 0.0
    fly_mj.step(step_ms=1)
    assert float(np.max(fly_mj.world_port.last_bristle_drive_10)) == 0.0
    assert float(np.max(fly_mj.body_port._bristle_drive_10)) == 0.0


# ---------------------------------------------------------------------------
# Critical #2 — wind_vec must never be double-rotated by neck head_angles_rad
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("thorax_yaw_deg", [0.0, 45.0, -72.0])
def test_critical_2_wind_vec_no_double_neck_rotation(thorax_yaw_deg: float) -> None:
    arena = FlyArena3D(Arena3DConfig(wind_vec_mps=(1.0, 0.0, 0.0), dt_ms=1.0))
    neck_yaw = math.radians(30.0)
    thorax_yaw = math.radians(thorax_yaw_deg)

    pose = FlyPose3D(
        x_mm=0.0,
        y_mm=0.0,
        z_mm=1.0,
        yaw_rad=thorax_yaw,
        pitch_rad=0.0,
        roll_rad=0.0,
        head_angles_rad=(neck_yaw, 0.0, 0.0),
    )

    # Exact analytical ground-truth wind in head frame: (R_body @ R_neck)^T @ (1, 0, 0)
    r_body = euler_ypr_to_rotmat(thorax_yaw, 0.0, 0.0)
    q_body = (math.cos(0.5 * thorax_yaw), 0.0, 0.0, math.sin(0.5 * thorax_yaw))
    assert float(np.max(np.abs(quat_to_rotmat(q_body) - r_body))) < 1e-12
    w_expected = pose.head_rotmat().T @ np.array([1.0, 0.0, 0.0], dtype=np.float64)

    if abs(thorax_yaw_deg) < 1e-9:
        assert abs(float(w_expected[0]) - math.cos(neck_yaw)) < 1e-12
        assert abs(float(w_expected[1]) - (-math.sin(neck_yaw))) < 1e-12

    # Body poses mirroring all 3 body modes
    mode_specs = [
        ("mujoco_terrain", True, {"quat": q_body, "head_angles_rad": (neck_yaw, 0.0, 0.0)}),
        ("mujoco_treadmill", False, {"head_angles_rad": (neck_yaw, 0.0, 0.0)}),
        ("dn_direct", False, {"head_angles_rad": (neck_yaw, 0.0, 0.0)}),
    ]

    # Check BOTH `_wind_to_head_frame` (CX wind input) AND `HopfStereoAristaPort` (JO-C/E wind deflection)
    aud_ref_fly = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=7,
        enable_3d_dendrites=False,
        enable_glia_sleep=False,
        enable_viscera_endocrine=False,
        enable_neuropeptides=False,
        enable_5zone_mb=False,
        enable_pan_cns_plasticity=False,
    )

    aud_wind_drives: list[np.ndarray] = []
    for mode_name, wind_in_world, body_pose in mode_specs:
        w_in = arena.relative_wind_for_pose(pose, in_world_frame=wind_in_world)
        wf, wl = _wind_to_head_frame(w_in, body_pose)
        err = math.hypot(wf - float(w_expected[0]), wl - float(w_expected[1]))
        assert err < 1e-6, (
            f"Mode {mode_name!r} (thorax_yaw={thorax_yaw_deg} deg): got ({wf:.6f}, {wl:.6f}), "
            f"expected ({w_expected[0]:.6f}, {w_expected[1]:.6f}), err={err:.3e}"
        )

        # Also step audition_port from a clean reset and verify identical JO-C/E/D/F wind deflection
        aud_ref_fly.audition_port.reset()
        aud_ref_fly.engine.reset_state()
        aud_ref_fly.audition_port.step_1ms(
            aud_ref_fly.engine,
            wind_vec=w_in,
            gravity_vec=(0.0, 0.0, 0.0),
            body_pose=body_pose,
        )
        # Inspect injected external excitatory conductance directly
        aud_wind_drives.append(aud_ref_fly.engine._ext_ge.detach().cpu().numpy().copy())

    for idx in (1, 2):
        max_diff = float(np.max(np.abs(aud_wind_drives[0] - aud_wind_drives[idx])))
        assert max_diff < 1e-6, f"Audition JO wind conductance mismatch vs mujoco_terrain (mode {idx}): {max_diff:.3e}"


# ---------------------------------------------------------------------------
# Critical #3 — Cross-seed FlyNet.load() rebuilds SpatialNeuromodulatorGrid CSRs,
#               empty tissue mask guard & peptide release scaling ratio
# ---------------------------------------------------------------------------
def test_critical_3_cross_seed_spatial_neuromod_and_edge_guards(tmp_path: Path) -> None:
    # A. Cross-seed FlyNet.load(): seed 11 -> saved -> loaded into seed 23 AND into seed None
    fly_src = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=101,
        individual_seed=11,
        enable_spatial_neuromod=True,
        enable_3d_dendrites=False,
    )
    fly_src.step(odor={"apple_cider_vinegar": 0.6}, step_ms=5)
    ckpt = tmp_path / "seed11_spatial.npz"
    fly_src.save(ckpt)

    # Fresh reference with seed 11 for structural CSR comparison
    fly_ref11 = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=101,
        individual_seed=11,
        enable_spatial_neuromod=True,
        enable_3d_dendrites=False,
    )

    for target_seed in (23, None):
        fly_dst = FlyNet(
            preset="lite_6k",
            body="dn_direct",
            device="cpu",
            seed=999,
            individual_seed=target_seed,
            enable_spatial_neuromod=True,
            enable_3d_dendrites=False,
        )
        # Confirm pre-load CSRs actually differ across seeds (in shape, sparsity structure, or weights)
        pre_a = fly_dst.spatial_neuromod._w_rel_mono_csr
        pre_b = fly_ref11.spatial_neuromod._w_rel_mono_csr
        assert (
            (tuple(pre_a.shape) != tuple(pre_b.shape))
            or (not torch.equal(pre_a.crow_indices().cpu(), pre_b.crow_indices().cpu()))
            or (not torch.equal(pre_a.col_indices().cpu(), pre_b.col_indices().cpu()))
            or (_csr_max_abs_diff(pre_a, pre_b) > 1e-6)
        )

        # Simulate a stale CUDA graph handle to verify rebuild invalidates `_cg` / `_cg_eng`
        fly_dst.spatial_neuromod._cg = object()  # type: ignore[assignment]
        fly_dst.spatial_neuromod._cg_eng = fly_dst.engine

        fly_dst.load(ckpt)

        assert fly_dst.spatial_neuromod._cg is None
        assert fly_dst.spatial_neuromod._cg_eng is None
        assert _csr_max_abs_diff(fly_dst.spatial_neuromod._w_rel_mono_csr, fly_ref11.spatial_neuromod._w_rel_mono_csr) == 0.0
        assert _csr_max_abs_diff(fly_dst.spatial_neuromod._w_rel_no_csr, fly_ref11.spatial_neuromod._w_rel_no_csr) == 0.0

        # Step both src (from saved point) and dst 5 ms -> exact 0.0 drift on spatial grid & voltages
        # Re-load into a fresh seed-11 clone to compare step-for-step from the exact checkpoint instant
        fly_clone11 = FlyNet(
            preset="lite_6k",
            body="dn_direct",
            device="cpu",
            seed=101,
            individual_seed=11,
            enable_spatial_neuromod=True,
            enable_3d_dendrites=False,
        )
        fly_clone11.load(ckpt)

        fly_clone11.step(odor={"apple_cider_vinegar": 0.4}, step_ms=5)
        fly_dst.step(odor={"apple_cider_vinegar": 0.4}, step_ms=5)

        c_diff = float((fly_clone11.spatial_neuromod.c_grid - fly_dst.spatial_neuromod.c_grid).abs().max().item())
        v_diff = float((fly_clone11.engine._v_d - fly_dst.engine._v_d).abs().max().item())
        assert c_diff == 0.0, f"Cross-seed spatial grid drift (target_seed={target_seed}): {c_diff}"
        assert v_diff == 0.0, f"Cross-seed voltage drift (target_seed={target_seed}): {v_diff}"

    # B. Empty tissue mask guard in inject_point_source_um(..., trilinear=False)
    snm = fly_ref11.spatial_neuromod
    assert snm is not None
    saved_b_lin = snm._brain_tissue_lin
    saved_b_xyz = snm._brain_tissue_xyz
    saved_mask = snm.tissue_mask_np.copy()
    try:
        snm._brain_tissue_lin = np.zeros(0, dtype=np.int64)
        snm._brain_tissue_xyz = np.zeros((0, 3), dtype=np.float32)
        snm.tissue_mask_np[: snm.n_brain_voxels] = False
        c_before = snm.c_grid.clone()
        delta = snm.inject_point_source_um((100.0, 100.0, 100.0), "DA", 0.5, trilinear=False)
        assert delta == 0.0
        assert torch.equal(snm.c_grid, c_before)
    finally:
        snm._brain_tissue_lin = saved_b_lin
        snm._brain_tissue_xyz = saved_b_xyz
        snm.tissue_mask_np[:] = saved_mask

    # C. Peptide release scaling ratio when cfg.peptide_update_interval_ms != peptides.update_interval_ms
    cfg_5 = SpatialNeuromodConfig(enable_spatial_peptides=True, peptide_update_interval_ms=5)
    cfg_10 = SpatialNeuromodConfig(enable_spatial_peptides=True, peptide_update_interval_ms=10)
    grid_5 = SpatialNeuromodulatorGrid(fly_ref11.engine, config=cfg_5, device="cpu", peptides=fly_ref11.peptides)
    grid_10 = SpatialNeuromodulatorGrid(fly_ref11.engine, config=cfg_10, device="cpu", peptides=fly_ref11.peptides)
    assert grid_5._w_rel_pep_csr is not None and grid_10._w_rel_pep_csr is not None
    v5 = grid_5._w_rel_pep_csr.values().detach().cpu()
    v10 = grid_10._w_rel_pep_csr.values().detach().cpu()
    assert v5.numel() > 0
    # When peptide_update_interval_ms doubles (10 vs 5) with peptides.update_interval_ms == 5,
    # per-tick release mass scales by exact factor 2.0 to preserve mass conservation per ms.
    ratio_err = float((v10 - 2.0 * v5).abs().max().item())
    assert ratio_err < 1e-6, f"Peptide release scaling ratio error: {ratio_err}"

    # D. CUDA Graph invalidation & recapture sanity check if CUDA is available
    if torch.cuda.is_available():
        fly_cuda = FlyNet(
            preset="lite_6k",
            body="dn_direct",
            device="cuda",
            seed=101,
            individual_seed=11,
            enable_spatial_neuromod=True,
            enable_3d_dendrites=False,
        )
        fly_cuda.step(step_ms=3)
        fly_cuda.spatial_neuromod.rebuild_from_engine(fly_cuda.engine, peptides=fly_cuda.peptides)
        assert fly_cuda.spatial_neuromod._cg is None
        assert fly_cuda.spatial_neuromod._cg_eng is None
        fly_cuda.step(step_ms=3)
        assert torch.isfinite(fly_cuda.spatial_neuromod.c_grid).all()


# ---------------------------------------------------------------------------
# Critical #4 — Public apply_developmental_variability(fly, seed) metadata & caches
# ---------------------------------------------------------------------------
def test_critical_4_apply_developmental_variability_parity_and_save(tmp_path: Path) -> None:
    fly_a = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=17,
        individual_seed=None,
        enable_spatial_neuromod=True,
        enable_3d_dendrites=False,
    )
    fly_b = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=17,
        individual_seed=7,
        enable_spatial_neuromod=True,
        enable_3d_dendrites=False,
    )

    rep = apply_developmental_variability(fly_a, 7)

    # Metadata updated on both engine and FlyNet.config
    assert rep.individual_seed == 7
    assert fly_a.individual_seed == 7
    assert fly_a.engine.individual_seed == 7
    assert fly_a.config.individual_seed == 7
    assert fly_a.engine.individuality_config == IndividualityConfig()
    assert fly_a.config.individuality_config == IndividualityConfig()

    # Exact 0.0 diff across all derived caches
    assert float((fly_a.engine._dn_lat_w - fly_b.engine._dn_lat_w).abs().max().item()) == 0.0
    assert float((fly_a.glia._g_katp_max - fly_b.glia._g_katp_max).abs().max().item()) == 0.0
    assert float((fly_a.peptides._scale_dg_exc_nS - fly_b.peptides._scale_dg_exc_nS).abs().max().item()) == 0.0
    assert _csr_max_abs_diff(fly_a.spatial_neuromod._w_rel_mono_csr, fly_b.spatial_neuromod._w_rel_mono_csr) == 0.0
    assert _csr_max_abs_diff(fly_a.spatial_neuromod._w_rel_no_csr, fly_b.spatial_neuromod._w_rel_no_csr) == 0.0

    # `fly.save()` persists `ind__seed == 7`
    ckpt = tmp_path / "applied_seed7.npz"
    fly_a.save(ckpt)
    with np.load(ckpt, allow_pickle=False) as z:
        assert int(z["ind__seed"][0]) == 7


# ---------------------------------------------------------------------------
# Critical #5 — TwoFlyDyad Sex Peptide delivery to native sex="female"
# ---------------------------------------------------------------------------
def test_critical_5_dyad_native_female_sex_peptide_delivery() -> None:
    def _make_pair() -> tuple[FlyNet, FlyNet]:
        fly_m = FlyNet(
            preset="lite_6k",
            body="dn_direct",
            device="cpu",
            sex="male",
            seed=11,
            enable_3d_dendrites=False,
            enable_glia_sleep=False,
            enable_5zone_mb=False,
            enable_pan_cns_plasticity=False,
        )
        fly_f = FlyNet(
            preset="lite_6k",
            body="dn_direct",
            device="cpu",
            sex="female",
            seed=22,
            enable_3d_dendrites=False,
            enable_glia_sleep=False,
            enable_5zone_mb=False,
            enable_pan_cns_plasticity=False,
        )
        return fly_m, fly_f

    # A. DyadConfig(female_mated=True) delivers SP in __init__ and reset() -> immediate suppression
    fly_m, fly_f = _make_pair()
    dyad_mated = TwoFlyDyad(
        fly_m,
        fly_f,
        sex_a="male",
        sex_b="female",
        config=DyadConfig(
            female_mated=True,
            init_distance_mm=5.0,
        ),
    )
    assert fly_f.viscera is not None
    assert fly_f.viscera.sex_peptide_level >= 0.99
    assert fly_f.viscera.spr_sag_silencing > 0.8
    assert dyad_mated._female_mated is True
    assert dyad_mated._female_receptivity <= 0.10

    step_res = dyad_mated.step(step_ms=2)
    assert step_res.female_receptivity <= 0.10
    assert step_res.copulation_accepted is False

    # Confirm reset() re-applies SP after clearing viscera
    fly_f.viscera.reset_state()
    assert fly_f.viscera.sex_peptide_level == 0.0
    dyad_mated.reset()
    assert fly_f.viscera.sex_peptide_level >= 0.99
    assert dyad_mated._female_receptivity <= 0.10

    # B. Copulation trigger with enable_post_copulatory_satiety=True calls deliver_sex_peptide(1.0)
    fly_m2, fly_f2 = _make_pair()
    dyad = TwoFlyDyad(
        fly_m2,
        fly_f2,
        sex_a="male",
        sex_b="female",
        config=DyadConfig(
            female_mated=False,
            copulation_dist_mm=6.0,
            copulation_bearing_deg=60.0,
            copulation_receptivity_thresh=0.55,
            copulation_hold_ms=5.0,
            enable_post_copulatory_satiety=True,
            init_distance_mm=3.0,
        ),
    )
    assert fly_f2.viscera is not None
    assert fly_f2.viscera.sex_peptide_level == 0.0

    # Set male P1 courtship drive and female virgin receptivity high so copulation triggers cleanly
    fly_m2.peptides.p1_courtship_state[0] = 0.85
    fly_f2.peptides._female_state[0] = 0.90  # pC1a
    fly_f2.peptides._female_state[2] = 0.85  # vpoDN receptivity

    rec, cop = dyad._update_female_receptivity_and_copulation(
        step_ms=10,
        distance_mm=2.5,
        bearing_a_to_b=0.0,
        bearing_b_to_a=0.0,
        cva_at_a=0.0,
        cva_at_b=0.6,
    )
    assert cop is True
    assert dyad._female_mated is True
    assert fly_f2.viscera.sex_peptide_level >= 0.99, (
        f"Expected Sex Peptide delivered to native female, got {fly_f2.viscera.sex_peptide_level}"
    )

    # Even before SPR/SAG silencing finishes rising, `_female_mated=True` caps receptivity immediately
    rec_after, _ = dyad._update_female_receptivity_and_copulation(
        step_ms=2,
        distance_mm=2.5,
        bearing_a_to_b=0.0,
        bearing_b_to_a=0.0,
        cva_at_a=0.0,
        cva_at_b=0.6,
    )
    assert rec_after <= 0.10, f"Post-copulation receptivity was not capped: {rec_after}"


# ---------------------------------------------------------------------------
# Critical #6 + Moderate #4 — Viscera 0.0 checkpoint drift with enable_neuropeptides=False
#                             + SEZ MN11/MN12 drive restored on load_state_dict()
# ---------------------------------------------------------------------------
def test_critical_6_and_moderate_4_viscera_no_peptides_zero_drift_and_sez_restore(tmp_path: Path) -> None:
    fly_a = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=53,
        enable_neuropeptides=False,
        enable_3d_dendrites=False,
        enable_glia_sleep=False,
        enable_5zone_mb=False,
        enable_pan_cns_plasticity=False,
    )
    # Run to prime t = 17 ms (also feeding sugar to trigger SEZ pharyngeal pumping CPG)
    fly_a.step(sugar=0.9, water=0.4, step_ms=17)

    ckpt = tmp_path / "viscera_no_pep_t17.npz"
    fly_a.save(ckpt)

    # Verify schema invariants: len(visc_t__state_vec) == 94, len(visc_t__sez_cpg_vec) == 12
    with np.load(ckpt, allow_pickle=False) as z:
        assert int(z["visc_t__state_vec"].shape[0]) == 94
        assert int(z["visc_t__sez_cpg_vec"].shape[0]) == 12
        assert "visc_t__cached_has_peptides" in z.files
        assert z["visc_t__cached_has_peptides"].dtype == np.int8
        assert int(z["visc_t__cached_has_peptides"][0]) == 0

    fly_b = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=999,
        enable_neuropeptides=False,
        enable_3d_dendrites=False,
        enable_glia_sleep=False,
        enable_5zone_mb=False,
        enable_pan_cns_plasticity=False,
    )
    fly_b.load(ckpt)
    assert fly_b.viscera._cached_has_peptides is False

    # Advance both identically and assert exact 0.0 drift across all viscera state vectors
    fly_a.step(sugar=0.5, step_ms=13)
    fly_b.step(sugar=0.5, step_ms=13)

    sd_a = fly_a.viscera.state_dict()
    sd_b = fly_b.viscera.state_dict()
    for key in ("state_vec", "sez_cpg_vec", "immune_ee_jh_vec", "female_repro_vec", "cached_has_peptides"):
        diff = float((sd_a[key] - sd_b[key]).abs().max().item())
        assert diff == 0.0, f"Viscera checkpoint drift on {key!r}: {diff}"

    # Moderate #4: Mid-pumping load_state_dict() immediately recomputes _sez_mn11_drive & _sez_mn12_drive
    v = fly_a.viscera
    v._cib_pump_hz = 5.0
    v._cib_phase_timer_ms = 50.0
    v._in1_persist_drive = 0.80
    v._satiety_shutoff = 0.0
    v._cib_phase_state = 1.0  # compression / emptying phase -> MN11 active, MN12 == 0
    v._cib_phase_rad = 1.5 * math.pi
    sd_pump = v.state_dict()

    v2 = fly_b.viscera
    v2._sez_mn11_drive = 0.0
    v2._sez_mn12_drive = 0.0
    v2.load_state_dict(sd_pump)
    assert v2._sez_mn11_drive > 0.0, "Expected non-zero _sez_mn11_drive immediately after load_state_dict()"
    assert v2._sez_mn12_drive == 0.0

    # Anti-phase check: filling phase (_cib_phase_state == 0.0, phase == 0.5*pi) -> MN12 active, MN11 == 0
    v._cib_phase_state = 0.0
    v._cib_phase_rad = 0.5 * math.pi
    v2.load_state_dict(v.state_dict())
    assert v2._sez_mn12_drive > 0.0, "Expected non-zero _sez_mn12_drive immediately after anti-phase load_state_dict()"
    assert v2._sez_mn11_drive == 0.0


# ---------------------------------------------------------------------------
# Critical #7 — MaleCNSEngine.reset_state() clears leaked conductance/gate buffers
# ---------------------------------------------------------------------------
def test_critical_7_engine_reset_state_zero_drift() -> None:
    kwargs = dict(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=77,
        enable_3d_dendrites=False,
    )
    fly_used = FlyNet(**kwargs)

    # Dirty all 4 buffers directly + run 17 ms with rich sensory drive
    fly_used.engine._ge_mod.fill_(0.42)
    fly_used.engine._gk_extra.fill_(0.37)
    fly_used.engine._gk_dend_mod.fill_(0.29)
    fly_used.engine._axo_presyn_gate.fill_(0.55)
    fly_used.step(odor={"apple_cider_vinegar": 0.8}, sugar=0.7, step_ms=17)

    fly_used.reset()

    # Buffers must be cleanly reset
    assert float(fly_used.engine._ge_mod.abs().max().item()) == 0.0
    assert float(fly_used.engine._gk_extra.abs().max().item()) == 0.0
    assert float(fly_used.engine._gk_dend_mod.abs().max().item()) == 0.0
    assert float((fly_used.engine._axo_presyn_gate - 1.0).abs().max().item()) == 0.0

    # Compare trajectory against a brand-new FlyNet with the exact same seed
    fly_fresh = FlyNet(**kwargs)
    res_used = fly_used.step(odor={"apple_cider_vinegar": 0.5}, sugar=0.3, step_ms=11)
    res_fresh = fly_fresh.step(odor={"apple_cider_vinegar": 0.5}, sugar=0.3, step_ms=11)

    assert float((fly_used.engine._v_d - fly_fresh.engine._v_d).abs().max().item()) == 0.0
    assert float((fly_used.engine._v_s - fly_fresh.engine._v_s).abs().max().item()) == 0.0
    assert float((fly_used.engine.g_ach - fly_fresh.engine.g_ach).abs().max().item()) == 0.0
    assert res_used.motor.forward == res_fresh.motor.forward
    assert res_used.motor.turn == res_fresh.motor.turn


# ---------------------------------------------------------------------------
# Moderate #1, #2, #5 — MB _step_counter, Glia read-only properties,
#                        PanCNS reset/legacy load & FlyArena3D.reset()
# ---------------------------------------------------------------------------
def test_moderate_1_mb_reset_step_counter() -> None:
    fly = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=13,
        enable_5zone_mb=True,
        enable_3d_dendrites=False,
        enable_glia_sleep=False,
        enable_viscera_endocrine=False,
        enable_neuropeptides=False,
        enable_pan_cns_plasticity=False,
    )
    assert fly.mb is not None
    fly.step(step_ms=7)
    assert fly.mb._step_counter == 7

    # reset_traces=False keeps _step_counter
    fly.mb.reset_state(reset_weights=False, reset_traces=False)
    assert fly.mb._step_counter == 7

    # reset_traces=True resets _step_counter to 0
    fly.mb.reset_state(reset_weights=False, reset_traces=True)
    assert fly.mb._step_counter == 0


def test_moderate_2_glia_er5_properties_no_side_effects() -> None:
    fly = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=19,
        enable_glia_sleep=True,
        enable_3d_dendrites=False,
        enable_5zone_mb=False,
        enable_pan_cns_plasticity=False,
        enable_viscera_endocrine=False,
        enable_neuropeptides=False,
    )
    g = fly.glia
    assert g is not None
    fly.step(step_ms=5)

    # Set sentinel values on private cache fields and verify property reads do NOT mutate them
    g._last_delta_power = -123.456
    g._last_er5_sw_hz = -789.012
    p = g.er5_slow_wave_power
    hz = g.er5_slow_wave_hz
    assert math.isfinite(p) and p >= 0.0
    assert math.isfinite(hz) and hz >= 0.0
    assert g._last_delta_power == -123.456, "er5_slow_wave_power mutated _last_delta_power"
    assert g._last_er5_sw_hz == -789.012, "er5_slow_wave_hz mutated _last_er5_sw_hz"


def test_moderate_5_pan_cns_plasticity_and_arena_reset() -> None:
    # A. PanCNSPlasticity reset_state & legacy load_state_dict (without pfl_rates_3 / pi_food_state)
    fly = FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=29,
        enable_pan_cns_plasticity=True,
        enable_3d_dendrites=False,
        enable_5zone_mb=False,
        enable_glia_sleep=False,
        enable_viscera_endocrine=False,
        enable_neuropeptides=False,
    )
    p = fly.pan_plasticity
    assert p is not None
    p.pfl_rates_3.fill_(0.88)
    p.pi_food_state.fill_(0.77)
    p.reset_state(reset_weights=False)
    assert float(p.pfl_rates_3.abs().max().item()) == 0.0
    assert float(p.pi_food_state.abs().max().item()) == 0.0

    # Legacy checkpoint without pfl_rates_3 / pi_food_state must zero them on load_state_dict
    sd = p.state_dict()
    sd.pop("pfl_rates_3", None)
    sd.pop("pi_food_state", None)
    p.pfl_rates_3.fill_(0.91)
    p.pi_food_state.fill_(0.63)
    p.load_state_dict(sd)
    assert float(p.pfl_rates_3.abs().max().item()) == 0.0
    assert float(p.pi_food_state.abs().max().item()) == 0.0

    # B. FlyArena3D.reset() restores initial landmarks and food_patches after mutation
    lm_init = VisualLandmark(
        pos_mm=(20.0, 0.0, 2.0),
        radius_mm=3.0,
        height_mm=3.0,
        kind="looming_sphere",
        vel_mm_s=(-10.0, 5.0, 0.0),
        name="loom_1",
    )
    fp_init = FoodPatch(
        pos_mm=(0.0, 0.0, 0.0),
        radius_mm=8.0,
        source_strength=1.0,
        depletion_rate=0.5,
        name="sugar_1",
    )
    arena = FlyArena3D(
        Arena3DConfig(dt_ms=10.0),
        landmarks=[lm_init],
        food_patches=[fp_init],
        initial_pose=FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0),
    )

    # Advance objects -> landmark moves and food depletes
    arena.advance_objects(1.0)
    assert arena.landmarks[0].pos_mm != (20.0, 0.0, 2.0)
    assert arena.food_patches[0].source_strength < 1.0

    # Reset -> both restored to exact initial snapshots
    arena.reset()
    assert arena.landmarks[0].pos_mm == (20.0, 0.0, 2.0)
    assert arena.food_patches[0].source_strength == pytest.approx(1.0, abs=1e-12)
