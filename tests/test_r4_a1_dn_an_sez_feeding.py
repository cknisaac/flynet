"""Unit and live-circuit tests for DN-DN lateral coordination, AN broadcasts, and SEZ cibarial CPG.

Covers:
  1. Brain-compartment DN-DN lateral coordination (`Foxglove`/`Bluebell` -> `BDN2` suppression >= 50%)
     and clean finite updates of `engine.dn_coord_rates`, `engine.an_state_rates`, and
     `engine.an_broadcast_gains`.
  2. Ascending Neuron (`AN_loco`, `AN_flight`, `AN_groom`, `AN_reaff`) behavioral-state broadcasts
     modulating OA arousal pools, LAL/CX velocity targets, and MB DAN excitability without runaway
     excitation.
  3. ~6 Hz SEZ anti-phase cibarial pumping half-center CPG (`MN12` fill vs `MN11` empty anti-phase
     firing, viscosity slowing at `food_hardness >= 0.8`, persistent `IN1` sucrose integration
     hungry > sated, and `Hugin`/`Piezo` full-crop satiety shutoff with zero overfilling).
  4. Pickle-free `0.0`-drift `.npz` save/load roundtrip across `FlyNet` with active SEZ pumping
     (`len(visc_t__state_vec) == 94` and `visc_t__sez_cpg_vec` preserved).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from flynet import FlyNet
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import MushroomBody5Zone
from flynet.core.viscera_endocrine_circadian import VisceraEndocrineCircadianEngine


@pytest.fixture(scope="module")
def lite_engine() -> MaleCNSEngine:
    return MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)


def _assert_finite_tensor(t: torch.Tensor, label: str) -> None:
    assert bool(torch.isfinite(t).all().item()), f"Non-finite values detected in {label}"


# ---------------------------------------------------------------------------
# 1. DN-DN Lateral Coordination (Foxglove / Bluebell -> BDN2)
# ---------------------------------------------------------------------------
def test_dn_dn_lateral_coordination_foxglove_bluebell_suppresses_bdn2(
    lite_engine: MaleCNSEngine,
) -> None:
    eng = lite_engine
    bdn2_idx = eng.resolve_indices("BDN2")
    fg_idx = eng.resolve_indices("DN_Foxglove")
    bb_idx = eng.resolve_indices("DN_Bluebell")
    assert len(bdn2_idx) >= 2
    assert len(fg_idx) >= 2 and len(bb_idx) >= 2
    walkoff_idx = np.unique(np.concatenate([fg_idx, bb_idx]))

    def _run_condition(recruit_walkoff: bool, steps: int = 220) -> dict[str, float]:
        eng.reset_state(seed=42)
        bdn2_spikes = 0.0
        wo_spikes = 0.0
        for step in range(steps):
            eng.add_external_conductance(bdn2_idx, g_exc_nS=3.0)
            if recruit_walkoff:
                eng.add_external_conductance(walkoff_idx, g_exc_nS=10.0)
            sp = eng.step_1ms()
            if step >= 40:
                bdn2_spikes += float(sp[bdn2_idx].mean().item())
                wo_spikes += float(sp[walkoff_idx].mean().item())
        win_s = (steps - 40) * 1e-3
        _assert_finite_tensor(eng.dn_coord_rates, "engine.dn_coord_rates")
        _assert_finite_tensor(eng.an_state_rates, "engine.an_state_rates")
        _assert_finite_tensor(eng.an_broadcast_gains, "engine.an_broadcast_gains")
        return {
            "bdn2_hz": bdn2_spikes / win_s,
            "walkoff_hz": wo_spikes / win_s,
            "dn_coord_bdn2": float(eng.dn_coord_rates[0].item()),
            "dn_coord_fgbb": float(eng.dn_coord_rates[6].item()),
        }

    base = _run_condition(recruit_walkoff=False)
    supp = _run_condition(recruit_walkoff=True)

    assert base["bdn2_hz"] > 20.0, f"Baseline BDN2 rate too low: {base['bdn2_hz']:.2f} Hz"
    assert supp["walkoff_hz"] > 20.0, f"Foxglove/Bluebell failed to fire: {supp['walkoff_hz']:.2f} Hz"
    suppression_frac = 1.0 - (supp["bdn2_hz"] / max(base["bdn2_hz"], 1e-6))
    assert suppression_frac >= 0.50, (
        f"Expected >= 50% BDN2 suppression under Foxglove/Bluebell recruitment, got "
        f"{suppression_frac * 100.0:.1f}% (base={base['bdn2_hz']:.2f} Hz, supp={supp['bdn2_hz']:.2f} Hz)"
    )

    assert eng.dn_coord_rates.shape == (7,)
    assert eng.an_state_rates.shape == (5,)
    assert eng.an_broadcast_gains.shape == (4,)
    assert base["dn_coord_bdn2"] > 15.0
    assert supp["dn_coord_fgbb"] > 15.0
    assert supp["dn_coord_bdn2"] <= 0.50 * base["dn_coord_bdn2"]
    assert float(eng.dn_coord_rates.min().item()) >= 0.0
    assert float(eng.an_state_rates.min().item()) >= 0.0
    assert float(eng.an_broadcast_gains.min().item()) >= 0.0
    assert float(eng.an_broadcast_gains.max().item()) <= 1.0


# ---------------------------------------------------------------------------
# 2. AN Ascending Behavioral-State Broadcasts (Locomotion, Flight, Grooming)
# ---------------------------------------------------------------------------
def test_an_ascending_state_broadcasts_modulate_targets_without_runaway(
    lite_engine: MaleCNSEngine,
) -> None:
    eng = lite_engine
    mb = MushroomBody5Zone(eng, dt_ms=1.0)
    an_loco = eng.resolve_indices("AN_loco")
    an_flight = eng.resolve_indices("AN_flight")
    an_groom = eng.resolve_indices("AN_groom")
    an_reaff = eng.resolve_indices("AN_reaff")
    assert len(an_loco) >= 2 and len(an_flight) >= 2 and len(an_groom) >= 2 and len(an_reaff) >= 2

    def _run_an(stim_idx: np.ndarray | None, steps: int = 120) -> dict[str, float]:
        eng.reset_state(seed=42)
        mb.reset_state(reset_weights=True, reset_traces=True)
        total_sp = 0.0
        for _ in range(steps):
            if stim_idx is not None:
                eng.add_external_conductance(stim_idx, g_exc_nS=8.0)
            sp = eng.step_1ms()
            mb.step_1ms(eng)
            total_sp += float(sp.mean().item())
        _assert_finite_tensor(eng.v_dend_mV, "v_dend_mV")
        _assert_finite_tensor(eng.v_siz_mV, "v_siz_mV")
        _assert_finite_tensor(eng.an_state_rates, "an_state_rates")
        _assert_finite_tensor(eng.an_broadcast_gains, "an_broadcast_gains")
        lal_v = float(eng.v_dend_mV.index_select(0, eng._an_lal_cx_tgt).mean().item())
        return {
            "r_loco": float(eng.an_state_rates[0].item()),
            "r_flight": float(eng.an_state_rates[1].item()),
            "r_groom": float(eng.an_state_rates[2].item()),
            "r_reaff": float(eng.an_state_rates[3].item()),
            "g_oa": float(eng.an_broadcast_gains[0].item()),
            "g_cx": float(eng.an_broadcast_gains[1].item()),
            "g_mb": float(eng.an_broadcast_gains[2].item()),
            "g_reaff": float(eng.an_broadcast_gains[3].item()),
            "c_oa_vuma1": float(eng.c_oa_vuma1.item()),
            "c_oa_optic": float(eng.c_oa_optic.item()),
            "lal_v_mV": lal_v,
            "mean_cns_hz": (total_sp / (steps * 1e-3)),
        }

    rest = _run_an(None)
    loco = _run_an(an_loco)
    flight = _run_an(an_flight)
    groom = _run_an(an_groom)
    reaff = _run_an(an_reaff)

    # Rest stays quiet
    assert rest["g_oa"] < 0.05 and rest["g_cx"] < 0.05 and rest["g_mb"] < 0.05

    # Locomotion AN broadcasts cleanly to OA arousal pools, LAL/CX targets, and MB DAN gain
    assert loco["r_loco"] > 20.0
    assert loco["g_oa"] > 0.45 and loco["g_cx"] > 0.40 and loco["g_mb"] > 0.40
    assert loco["c_oa_vuma1"] > rest["c_oa_vuma1"] + 0.25
    assert loco["c_oa_optic"] > rest["c_oa_optic"] + 0.25
    assert loco["lal_v_mV"] > rest["lal_v_mV"] + 0.05

    # Flight AN broadcasts strongly to OA/CX/MB
    assert flight["r_flight"] > 20.0
    assert flight["g_oa"] > 0.50 and flight["g_cx"] > 0.40 and flight["g_mb"] > 0.35
    assert flight["c_oa_optic"] > rest["c_oa_optic"] + 0.25

    # Grooming AN activates grooming channel cleanly without spurious locomotor OA/CX surge
    assert groom["r_groom"] > 20.0
    assert groom["g_oa"] < 0.25 * loco["g_oa"]
    assert groom["g_cx"] < 0.25 * loco["g_cx"]

    # Reafferent AN activates visual reafference broadcast gain cleanly
    assert reaff["r_reaff"] > 20.0 and reaff["g_reaff"] > 0.45

    # Strictly bounded network firing (zero runaway excitation)
    for label, m in (("loco", loco), ("flight", flight), ("groom", groom), ("reaff", reaff)):
        assert 0.0 <= m["mean_cns_hz"] < 35.0, f"Runaway excitation in {label}: {m['mean_cns_hz']:.2f} Hz"


# ---------------------------------------------------------------------------
# 3. ~6 Hz SEZ Cibarial Pumping CPG, Viscosity, IN1 Persistence & Satiety Shutoff
# ---------------------------------------------------------------------------
def test_sez_cibarial_pumping_cpg_antiphase_viscosity_in1_and_satiety_shutoff(
    lite_engine: MaleCNSEngine,
) -> None:
    eng = lite_engine
    visc = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0)
    assert visc.mn11_empty_indices.numel() >= 2 and visc.mn12_fill_indices.numel() >= 2

    # (a) Hungry sucrose feeding -> ~6 Hz pumping & MN12/MN11 anti-phase firing (corr < -0.35)
    eng.reset_state(seed=42)
    visc.reset_state()
    visc.set_hunger(0.85)
    mn11_sp = np.zeros(520, dtype=np.float64)
    mn12_sp = np.zeros(520, dtype=np.float64)
    mn11_drv = np.zeros(520, dtype=np.float64)
    mn12_drv = np.zeros(520, dtype=np.float64)
    for k in range(680):
        visc.step_1ms(eng, sugar_input=0.90, food_hardness=0.15, return_metrics=False)
        sp = eng.step_1ms()
        if k >= 160:
            j = k - 160
            mn11_sp[j] = float(sp.index_select(0, visc.mn11_empty_indices).mean().item())
            mn12_sp[j] = float(sp.index_select(0, visc.mn12_fill_indices).mean().item())
            mn11_drv[j] = visc.sez_mn11_drive
            mn12_drv[j] = visc.sez_mn12_drive

    pump_low_visc = visc.cibarial_pump_hz
    assert 5.0 <= pump_low_visc <= 7.0, f"Expected ~6 Hz low-viscosity pump rate, got {pump_low_visc:.3f} Hz"

    bin_mn11 = mn11_sp.reshape(-1, 20).mean(axis=1)
    bin_mn12 = mn12_sp.reshape(-1, 20).mean(axis=1)
    corr_spikes = float(np.corrcoef(bin_mn11, bin_mn12)[0, 1])
    corr_drives = float(np.corrcoef(mn11_drv, mn12_drv)[0, 1])
    assert float(bin_mn11.mean()) > 0.005 and float(bin_mn12.mean()) > 0.005
    assert corr_spikes < -0.35, (
        f"Expected anti-phase MN12 vs MN11 firing (corr < -0.35), got {corr_spikes:.3f}"
    )
    assert corr_drives < -0.60, f"Expected anti-phase MN12/MN11 CPG drives, got {corr_drives:.3f}"

    # (b) High viscosity (food_hardness >= 0.8) slows pump rate by >= 15%
    eng.reset_state(seed=42)
    visc.reset_state()
    visc.set_hunger(0.85)
    for _ in range(300):
        visc.step_1ms(eng, sugar_input=0.90, food_hardness=0.85, return_metrics=False)
        eng.step_1ms()
    pump_high_visc = visc.cibarial_pump_hz
    drop_frac = (pump_low_visc - pump_high_visc) / max(pump_low_visc, 1e-6)
    assert drop_frac >= 0.15, (
        f"Expected >= 15% pump slowdown under high viscosity, got {drop_frac * 100.0:.1f}% "
        f"({pump_low_visc:.3f} -> {pump_high_visc:.3f} Hz)"
    )

    # (c) Persistent post-contact IN1 sucrose integration: hungry >> sated
    def _run_in1_persistence(hunger: float) -> tuple[float, float]:
        eng.reset_state(seed=42)
        visc.reset_state()
        visc.set_hunger(hunger)
        if hunger < 0.25:
            visc._crop_volume_nL = 780.0
            visc._crop_sugar_nL = 620.0
            visc._crop_calorie_nL = 620.0
            visc._equilibrate_endocrine()
        for _ in range(180):
            visc.step_1ms(eng, sugar_input=0.95, food_hardness=0.15, return_metrics=False)
            eng.step_1ms()
        peak_in1 = visc.sez_in1_drive
        # 1.2 s post-contact sugar withdrawal (pure ODE persistence readout; no extra sugar)
        for _ in range(1200):
            visc.step_1ms(eng, sugar_input=0.0, food_hardness=0.15, return_metrics=False, sync_interval_ms=20)
        post_in1 = visc.sez_in1_drive
        return peak_in1, post_in1

    h_peak, h_post = _run_in1_persistence(0.88)
    s_peak, s_post = _run_in1_persistence(0.10)
    assert h_peak > 0.45 and h_post > 0.35, f"Hungry IN1 must persist post-contact: peak={h_peak:.3f}, post={h_post:.3f}"
    assert h_post > 2.5 * s_post, (
        f"Hungry IN1 post-contact drive must far exceed sated: hungry={h_post:.3f} vs sated={s_post:.3f}"
    )

    # (d) Full crop (>= 800 nL) triggers Hugin/Piezo satiety shutoff & zero overfilling
    eng.reset_state(seed=42)
    visc.reset_state()
    visc.set_hunger(0.20)
    visc._crop_volume_nL = 860.0
    visc._crop_sugar_nL = 700.0
    visc._crop_calorie_nL = 700.0
    visc._equilibrate_endocrine()
    max_crop_seen = visc.crop_volume_nL
    for _ in range(140):
        visc.step_1ms(eng, sugar_input=1.0, food_hardness=0.15, return_metrics=False)
        eng.step_1ms()
        max_crop_seen = max(max_crop_seen, visc.crop_volume_nL)

    assert visc.hugin_satiety_shutoff > 0.70, (
        f"Expected hugin_satiety_shutoff > 0.70 at full crop, got {visc.hugin_satiety_shutoff:.3f}"
    )
    assert visc.swallow_gate < 0.15, (
        f"Expected swallow_gate < 0.15 under full-crop satiety shutoff, got {visc.swallow_gate:.3f}"
    )
    assert max_crop_seen <= float(visc.params["crop_capacity_nL"]) + 1e-6, (
        f"Crop overfilled above capacity: {max_crop_seen:.2f} nL"
    )
    assert visc.crop_volume_nL <= 920.0, f"Unexpected continued crop filling during satiety: {visc.crop_volume_nL:.1f} nL"


# ---------------------------------------------------------------------------
# 4. Pickle-Free 0.0-Drift .npz Roundtrip Across FlyNet With Active SEZ Pumping
# ---------------------------------------------------------------------------
def test_flynet_active_sez_pumping_checkpoint_zero_drift_roundtrip(tmp_path: Path) -> None:
    kw = dict(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        ou_noise_scale=0.0,
        enable_3d_dendrites=False,
    )
    fly_a = FlyNet(**kw, seed=42)
    assert fly_a.viscera is not None
    fly_a.viscera.set_hunger(0.85)

    an_loco = fly_a.engine.resolve_indices("AN_loco")
    # Run to prime timestamp t = 73 ms with active SEZ pumping + AN locomotor activity
    for k in range(73):
        if k >= 45:
            fly_a.engine.add_external_conductance(an_loco, g_exc_nS=6.0)
        fly_a._step_core_1ms(sugar_input=0.90, food_hardness=0.15)

    assert fly_a.viscera.cibarial_pump_hz > 2.0
    assert fly_a.viscera.sez_in1_drive > 0.15

    ckpt = tmp_path / "flynet_sez_cpg_t73.npz"
    fly_a.save(ckpt)

    with np.load(ckpt, allow_pickle=False) as z:
        for key in z.files:
            assert z[key].dtype != object, f"Forbidden object dtype in checkpoint key {key}"
        assert "visc_t__state_vec" in z.files
        assert len(z["visc_t__state_vec"]) == 94, f"Expected 94-scalar core state_vec, got {len(z['visc_t__state_vec'])}"
        assert "visc_t__sez_cpg_vec" in z.files
        assert len(z["visc_t__sez_cpg_vec"]) == 12
        assert float(z["visc_t__sez_cpg_vec"][2]) == pytest.approx(fly_a.viscera.cibarial_pump_hz, abs=0.0)

    # Restore into a fresh FlyNet initialized with a different seed and continue stepping 25 ms
    fly_b = FlyNet(**kw, seed=9)
    fly_b.load(ckpt)
    assert fly_b.viscera is not None
    assert fly_b.viscera.cibarial_pump_hz == fly_a.viscera.cibarial_pump_hz
    assert fly_b.viscera.cibarial_phase_rad == fly_a.viscera.cibarial_phase_rad
    assert fly_b.viscera.sez_in1_drive == fly_a.viscera.sez_in1_drive

    for k in range(25):
        if k % 2 == 0:
            fly_a.engine.add_external_conductance(an_loco, g_exc_nS=5.0)
            fly_b.engine.add_external_conductance(an_loco, g_exc_nS=5.0)
        fly_a._step_core_1ms(sugar_input=0.85, food_hardness=0.20)
        fly_b._step_core_1ms(sugar_input=0.85, food_hardness=0.20)

    assert float((fly_a.engine.v_dend_mV - fly_b.engine.v_dend_mV).abs().max().item()) == 0.0
    assert float((fly_a.engine.v_siz_mV - fly_b.engine.v_siz_mV).abs().max().item()) == 0.0
    assert float((fly_a.engine.last_spikes - fly_b.engine.last_spikes).abs().max().item()) == 0.0
    assert float((fly_a.engine.dn_coord_rates - fly_b.engine.dn_coord_rates).abs().max().item()) == 0.0
    assert float((fly_a.engine.an_state_rates - fly_b.engine.an_state_rates).abs().max().item()) == 0.0
    assert float((fly_a.engine.an_broadcast_gains - fly_b.engine.an_broadcast_gains).abs().max().item()) == 0.0
    assert fly_a.viscera.cibarial_pump_hz == fly_b.viscera.cibarial_pump_hz
    assert fly_a.viscera.cibarial_phase_rad == fly_b.viscera.cibarial_phase_rad
    assert fly_a.viscera.cibarial_vol_nL == fly_b.viscera.cibarial_vol_nL
    assert fly_a.viscera.sez_in1_drive == fly_b.viscera.sez_in1_drive
    assert fly_a.viscera.crop_volume_nL == fly_b.viscera.crop_volume_nL
