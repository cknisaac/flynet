"""Unit and live-circuit tests for gut-brain EE signaling, Toll/IMD immunity, JH/20E, and thermal tolerance.

Covers:
  1. Gut-brain enteroendocrine macronutrient axis: sugar-only vs protein feeding dissociates
     `macronutrient_preference_index`, activates `ee_dh31` and `ee_tk` while keeping brain
     `peptides.c_pep[7]` (`Tk` aggression) strictly decoupled (`0.0`), fasting elevates `ee_astc`,
     and non-caloric water crop stretch activates `hugin_rg_drive` without elevating `dh44_caloric_signal`.
  2. Toll/IMD innate immunity & `Nemuri` sickness sleep: Gram+ (`toll_dif`/`amp_drosomycin`) vs
     Gram- (`imd_relish`/`amp_diptericin`) pathway specificity, `nemuri_level` & `upd3_cytokine`
     sickness anorexia and elevated arousal threshold, and `1.45x` faster pathogen clearance during sleep.
  3. Adult `JH` & `20E` endocrinology: post-eclosion age progression (`0.5 -> 5.0 -> 7.0 d`) increases
     `jh_or47b_gain` (`Day 5 == 1.000`, `Day 7 / Day 1 >= 2.0x`) and amplifies `VA1v` ORN response;
     `viscera.trigger_ecdysone_pulse()` boosts `ecdysone_ltm_gain` (`>= 1.5x`) and `Orb2` LTM consolidation.
  4. Chill-coma `[K+]_h` hyperkalemia & duration-dependent CCRT (`>= 2.0x`), reversible paralysis synced
     to `engine`, and `36.5 C` sublethal `Hsp70` priming shifting `ct_max_effective_c` by `>= 1.5 C` to
     prevent glial `[K+]_o` coma at `39.8 C`.
  5. Pickle-free `0.0`-drift `.npz` roundtrip across `FlyNet` with active immune, JH, and Hsp70 states
     (`len(visc_t__state_vec) == 94`).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from flynet import FlyNet
from flynet.core.glia_metabolism_sleep import GliaMetabolismSleepEngine
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import MushroomBody5Zone
from flynet.core.neuropeptide_matrix import PEPTIDE_NAME_TO_ID, NeuropeptideGPCRMatrix
from flynet.core.viscera_endocrine_circadian import VisceraEndocrineCircadianEngine
from flynet.inputs.world_and_rl import GLOM_TO_IDX, WorldAndNaturalRLPort


@pytest.fixture(scope="module")
def lite_engine() -> MaleCNSEngine:
    return MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)


@pytest.fixture(scope="module")
def lite_fly() -> FlyNet:
    return FlyNet(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        seed=42,
        ou_noise_scale=0.0,
        enable_3d_dendrites=False,
    )


# ---------------------------------------------------------------------------
# 1. Gut-Brain Enteroendocrine Macronutrient Axis
# ---------------------------------------------------------------------------
def test_gut_brain_ee_macronutrient_axis_decoupling_fasting_and_water_stretch(
    lite_engine: MaleCNSEngine,
) -> None:
    eng = lite_engine
    visc = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0)
    peps = NeuropeptideGPCRMatrix(eng, dt_ms=1.0)
    assert PEPTIDE_NAME_TO_ID["Tk"] == 7

    # (a) Sugar-only feeding shifts macronutrient_preference_index positive (+, toward protein)
    eng.reset_state(seed=42)
    visc.reset_state()
    peps.reset_state()
    visc.set_hunger(0.80)
    mpi_init = visc.macronutrient_preference_index
    for _ in range(1100):
        visc.step_1ms(
            eng, sugar_input=0.95, force_ingest=True, peptides=peps, return_metrics=False, sync_interval_ms=25
        )
    mpi_sugar = visc.macronutrient_preference_index
    dh44_sugar = visc.dh44_caloric_signal
    assert mpi_sugar > mpi_init + 0.25, (
        f"Sugar-only feeding should shift macronutrient_preference_index positive: "
        f"init={mpi_init:+.3f}, sugar={mpi_sugar:+.3f}"
    )
    assert dh44_sugar > 0.40

    # (b) Protein feeding shifts macronutrient_preference_index negative (-, toward sugar),
    #     activates ee_dh31 & ee_tk while keeping brain Tk (c_pep[7]) strictly 0.0
    eng.reset_state(seed=42)
    visc.reset_state()
    peps.reset_state()
    visc.set_hunger(0.80)
    for _ in range(400):
        visc.step_1ms(eng, protein_ingest=0.95, force_ingest=True, peptides=peps, return_metrics=False)
    mpi_prot = visc.macronutrient_preference_index
    assert mpi_prot < mpi_init - 0.20, (
        f"Protein feeding should shift macronutrient_preference_index negative: "
        f"init={mpi_init:+.3f}, prot={mpi_prot:+.3f}"
    )
    assert visc.ee_dh31 > 0.25, f"Expected elevated ee_dh31 after protein ingestion, got {visc.ee_dh31:.3f}"
    assert visc.ee_tk > 0.25, f"Expected elevated ee_tk after protein ingestion, got {visc.ee_tk:.3f}"
    assert float(peps.c_pep[PEPTIDE_NAME_TO_ID["DH31"]].item()) > 0.15
    assert float(peps.c_pep[7].item()) == 0.0, (
        f"Gut ee_tk must stay strictly decoupled from brain Tk (c_pep[7]), got {float(peps.c_pep[7].item()):.6f}"
    )

    # (c) Fasting raises ee_astc above fed baseline
    ee_astc_fed = visc.ee_astc
    eng.reset_state(seed=42)
    visc.reset_state()
    visc.set_hunger(0.92)
    visc._protein_aa_reserve = 0.20
    for _ in range(500):
        visc.step_1ms(eng, sugar_input=0.0, protein_ingest=0.0, peptides=peps, return_metrics=False)
    ee_astc_fast = visc.ee_astc
    assert ee_astc_fast > 0.65 and ee_astc_fast > ee_astc_fed + 0.30, (
        f"Fasting must raise ee_astc: fast={ee_astc_fast:.3f} vs fed={ee_astc_fed:.3f}"
    )

    # (d) Non-caloric water crop stretch activates hugin_rg_drive without elevating dh44_caloric_signal
    eng.reset_state(seed=42)
    visc.reset_state()
    visc.set_hunger(0.95)
    visc._crop_volume_nL = 20.0
    visc._crop_sugar_nL = 0.0
    visc._crop_calorie_nL = 0.0
    visc.set_thirst(0.90)
    hugin_pre = visc.hugin_rg_drive
    for _ in range(3600):
        visc.step_1ms(
            eng,
            water_input=1.0,
            sugar_input=0.0,
            caloric_density=0.0,
            force_ingest=True,
            return_metrics=False,
            sync_interval_ms=30,
        )
    assert visc.crop_volume_nL > 700.0, f"Water crop tank failed to fill: {visc.crop_volume_nL:.1f} nL"
    assert visc.hugin_rg_drive > 0.30 and visc.hugin_rg_drive > hugin_pre + 0.25, (
        f"Water stretch must elevate hugin_rg_drive: pre={hugin_pre:.3f}, post={visc.hugin_rg_drive:.3f}"
    )
    assert visc.dh44_caloric_signal < 0.01, (
        f"Non-caloric water must not elevate dh44_caloric_signal, got {visc.dh44_caloric_signal:.4f}"
    )


# ---------------------------------------------------------------------------
# 2. Toll/IMD Innate Immunity, Nemuri Sickness Sleep & 1.45x Sleep Clearance
# ---------------------------------------------------------------------------
def test_toll_imd_innate_immunity_nemuri_sickness_sleep_and_clearance(
    lite_engine: MaleCNSEngine,
    lite_fly: FlyNet,
) -> None:
    eng = lite_engine
    fly = lite_fly
    assert fly.viscera is not None and fly.glia is not None

    # (a) Gram-positive challenge selectively induces Toll/Dif -> Drosomycin
    fly.reset()
    rew_healthy = fly.viscera.reward_motivation_gain
    fly.viscera.endocrine_speedup = 72000.0  # 1 ms = 0.02 h -> 250 steps = 5.0 h
    res_gp = fly.immune_challenge(1.2, kind="gram_pos")
    assert res_gp["pathogen_gpos"] == pytest.approx(1.2, abs=1e-6)
    for _ in range(250):
        fly.viscera.step_1ms(fly.engine, is_sleeping=False, return_metrics=False, sync_interval_ms=25)
    gp_dif = fly.viscera.toll_dif
    gp_rel = fly.viscera.imd_relish
    gp_drs = fly.viscera.amp_drosomycin
    gp_dpt = fly.viscera.amp_diptericin
    gp_nur = fly.viscera.nemuri_level
    gp_upd3 = fly.viscera.upd3_cytokine
    rew_sick = fly.viscera.reward_motivation_gain

    assert gp_dif > 0.45 and gp_dif > 4.0 * gp_rel
    assert gp_drs > 0.20 and gp_drs > 2.5 * gp_dpt
    assert gp_nur > 0.35 and gp_upd3 > 0.40
    assert rew_sick < rew_healthy - 0.25, (
        f"Sickness anorexia must drop reward_motivation_gain: healthy={rew_healthy:.3f}, sick={rew_sick:.3f}"
    )

    # (b) Gram-negative challenge selectively induces IMD/Relish -> Diptericin
    fly.reset()
    fly.viscera.endocrine_speedup = 72000.0
    res_gn = fly.immune_challenge(1.2, kind="gram_neg")
    assert res_gn["pathogen_gneg"] == pytest.approx(1.2, abs=1e-6)
    for _ in range(250):
        fly.viscera.step_1ms(fly.engine, is_sleeping=False, return_metrics=False, sync_interval_ms=25)
    gn_dif = fly.viscera.toll_dif
    gn_rel = fly.viscera.imd_relish
    gn_drs = fly.viscera.amp_drosomycin
    gn_dpt = fly.viscera.amp_diptericin
    assert gn_rel > 0.50 and gn_rel > 5.0 * gn_dif
    assert gn_dpt > 0.35 and gn_dpt > 5.0 * gn_drs
    assert fly.viscera.nemuri_level > 0.45 and fly.viscera.upd3_cytokine > 0.45

    # (c) Elevated sleep depth & arousal threshold: moderate shock wakes healthy control but not infected fly
    glia_ctrl = GliaMetabolismSleepEngine(eng, dt_ms=1.0)
    glia_sick = GliaMetabolismSleepEngine(eng, dt_ms=1.0)
    eng.reset_state(seed=42)
    glia_ctrl.set_sleep_pressure(0.80)
    glia_sick.set_sleep_pressure(0.80)

    # Settle both into autonomous sleep, then apply moderate arousal_shock = 0.45
    for _ in range(40):
        glia_ctrl.step_1ms(eng, is_sleeping=False, arousal_shock=0.0, nemuri_level=0.0, return_metrics=False)
        glia_sick.step_1ms(eng, is_sleeping=False, arousal_shock=0.0, nemuri_level=0.60, return_metrics=False)
    assert glia_ctrl.autonomous_sleeping and glia_sick.autonomous_sleeping
    assert glia_sick.sensory_sleep_gate < glia_ctrl.sensory_sleep_gate

    for _ in range(30):
        glia_ctrl.step_1ms(eng, is_sleeping=False, arousal_shock=0.45, nemuri_level=0.0, return_metrics=False)
        glia_sick.step_1ms(eng, is_sleeping=False, arousal_shock=0.45, nemuri_level=0.60, return_metrics=False)
    assert not glia_ctrl.autonomous_sleeping and glia_ctrl.sleep_stage == 0
    assert glia_sick.autonomous_sleeping and glia_sick.sleep_stage == 2

    # (d) 1.45x faster pathogen clearance rate during sleep vs wakefulness
    visc_wake = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0)
    visc_sleep = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0)
    for v in (visc_wake, visc_sleep):
        v.reset_state()
        v.endocrine_speedup = 36000.0  # 1 ms = 0.01 h
        v.immune_challenge(1.0, kind="gram_pos")
        # Pre-equilibrate identical AMP & Nemuri levels so clearance multiplier is measured cleanly
        v._toll_dif = 0.65
        v._amp_drosomycin = 0.60
        v._nemuri_level = 0.50

    p0 = visc_wake.pathogen_gpos
    # Single-hour exact instantaneous clearance check + multi-hour residual comparison
    dt_h_step = 0.01
    visc_wake.step_1ms(eng, is_sleeping=False, return_metrics=False)
    visc_sleep.step_1ms(eng, is_sleeping=True, return_metrics=False)
    k_wake = 0.14 * (1.0 - p0 / 10.0) - math.log(visc_wake.pathogen_gpos / p0) / dt_h_step
    k_sleep = 0.14 * (1.0 - p0 / 10.0) - math.log(visc_sleep.pathogen_gpos / p0) / dt_h_step
    clearance_ratio = k_sleep / max(k_wake, 1e-9)
    assert clearance_ratio == pytest.approx(1.45, rel=0.02), (
        f"Expected 1.45x faster sleep pathogen clearance, got {clearance_ratio:.4f}x"
    )

    for _ in range(150):
        visc_wake.step_1ms(eng, is_sleeping=False, return_metrics=False, sync_interval_ms=25)
        visc_sleep.step_1ms(eng, is_sleeping=True, return_metrics=False, sync_interval_ms=25)
    assert visc_sleep.pathogen_gpos < 0.70 * visc_wake.pathogen_gpos


# ---------------------------------------------------------------------------
# 3. Adult JH Age-Dependent Or47b/VA1v Gain & 20E Ecdysone Orb2 LTM Consolidation
# ---------------------------------------------------------------------------
def test_adult_jh_age_or47b_va1v_and_20e_ecdysone_orb2_ltm(
    lite_engine: MaleCNSEngine,
    lite_fly: FlyNet,
) -> None:
    eng = lite_engine
    fly = lite_fly
    fly.reset()
    assert fly.viscera is not None

    # (a) Adult age progression 0.5 -> 1.0 -> 5.0 -> 7.0 d increases JH & jh_or47b_gain
    fly.set_adult_age_days(0.5)
    g_d05 = fly.viscera.jh_or47b_gain
    jh_d05 = fly.viscera.jh_hormone

    fly.set_adult_age_days(1.0)
    g_d1 = fly.viscera.jh_or47b_gain
    jh_d1 = fly.viscera.jh_hormone

    fly.set_adult_age_days(5.0)
    g_d5 = fly.viscera.jh_or47b_gain
    jh_d5 = fly.viscera.jh_hormone

    fly.set_adult_age_days(7.0)
    g_d7 = fly.viscera.jh_or47b_gain
    jh_d7 = fly.viscera.jh_hormone

    assert jh_d05 < jh_d1 < jh_d5 < jh_d7
    assert g_d05 < g_d1 < g_d5 < g_d7
    assert g_d5 == pytest.approx(1.000, abs=1e-3), f"Expected Day 5 jh_or47b_gain == 1.000, got {g_d5:.5f}"
    assert (g_d7 / g_d1) >= 2.0, f"Expected Day 7 / Day 1 jh_or47b_gain >= 2.0x, got {g_d7 / g_d1:.3f}x"

    # Verify amplification of VA1v ORN response in WorldAndNaturalRLPort
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)
    va1v_i = GLOM_TO_IDX["VA1v"]

    def _va1v_orn_response(jh_gain: float) -> float:
        wp.reset()
        eng.reset_state(seed=42)
        g_vals = []
        for _ in range(40):
            wp.step_1ms(eng, odor={"VA1v": 0.30}, jh_or47b_gain=jh_gain)
            g_vals.append(float(np.mean(wp.last_orn_g_lr[:, va1v_i])))
        return float(np.mean(g_vals[-15:]))

    r_va1v_d1 = _va1v_orn_response(g_d1)
    r_va1v_d7 = _va1v_orn_response(g_d7)
    assert r_va1v_d7 > 1.8 * r_va1v_d1, (
        f"Day 7 JH must strongly amplify VA1v ORN response vs Day 1: {r_va1v_d7:.3f} vs {r_va1v_d1:.3f} nS"
    )

    # (b) viscera.trigger_ecdysone_pulse() boosts ecdysone_ltm_gain >= 1.5x & Orb2 LTM consolidation
    visc = fly.viscera
    visc.reset_state()
    e20_base = visc.ecdysone_20e
    gain_base = visc.ecdysone_ltm_gain
    visc.trigger_ecdysone_pulse(0.65)
    e20_pulse = visc.ecdysone_20e
    gain_pulse = visc.ecdysone_ltm_gain
    assert gain_base == pytest.approx(1.000, abs=1e-3)
    assert gain_pulse >= 1.50, f"Expected ecdysone_ltm_gain >= 1.5x after 20E pulse, got {gain_pulse:.3f}x"

    mb = MushroomBody5Zone(eng, dt_ms=1.0)
    mb.edge_update_interval_ms = 5
    ab_idx = torch.nonzero(mb.kc_is_ab_f > 0.5, as_tuple=False).squeeze(1)
    assert ab_idx.numel() >= 30
    trained_kc = ab_idx[:35]
    trained_edge_mask = torch.isin(mb.edge_kc, trained_kc) & (mb.edge_is_ltm > 0.5)
    assert int(trained_edge_mask.sum().item()) > 0

    def _run_orb2_consolidation(e20_level: float) -> tuple[float, float]:
        mb.reset_state(reset_weights=True, reset_traces=True)
        # Seed post-training synaptic deviation + active pERK/CREB spacing state, then consolidate under DPM
        mb.edge_w[trained_edge_mask] = mb.w_init * 0.45
        mb.edge_w_slow[trained_edge_mask] = mb.w_init
        mb.kc_perk[trained_kc] = 0.34
        mb.kc_creb[trained_kc] = float(mb.params["creb_spaced_thresh"]) * 0.98
        dpm_rel = torch.tensor([0.90, 0.90], dtype=torch.float32)
        zero_kc = torch.zeros(mb.n_kc, dtype=torch.float32)
        zero_dan = torch.zeros(mb.n_dan, dtype=torch.float32)
        for _ in range(750):
            mb.kc_perk[trained_kc] = torch.clamp(mb.kc_perk[trained_kc], min=0.28)
            mb.step_1ms(
                engine=None,
                kc_spikes=zero_kc,
                dan_spikes=zero_dan,
                dpm_release=dpm_rel,
                atp_ltm_gate=1.0,
                ecdysone_20e=e20_level,
            )
        return (
            float(mb.edge_orb2[trained_edge_mask].mean().item()),
            float(mb.orb2_ltm_mean),
        )

    orb2_tr_base, orb2_mean_base = _run_orb2_consolidation(e20_base)
    orb2_tr_pulse, orb2_mean_pulse = _run_orb2_consolidation(e20_pulse)
    assert orb2_tr_pulse > 0.05
    assert orb2_tr_pulse > 1.35 * orb2_tr_base, (
        f"20E pulse must increase Orb2 LTM consolidation on trained KCab edges: "
        f"pulse={orb2_tr_pulse:.4f} vs base={orb2_tr_base:.4f}"
    )
    assert orb2_mean_pulse > 1.35 * orb2_mean_base


# ---------------------------------------------------------------------------
# 4. Chill-Coma [K+]_h CCRT & Hsp70 CTmax Thermal Priming
# ---------------------------------------------------------------------------
def test_chill_coma_hyperkalemia_ccrt_and_hsp70_ctmax_priming(
    lite_engine: MaleCNSEngine,
) -> None:
    eng = lite_engine
    visc = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0)
    glia = GliaMetabolismSleepEngine(eng, dt_ms=1.0)

    # (a) Cold exposure (<= 2 C) raises [K+]_h, induces reversible chill_coma_paralysis synced to engine,
    #     and longer cold exposure yields strictly longer CCRT (>= 2.0x)
    def _measure_ccrt(cold_steps: int) -> dict[str, float]:
        eng.reset_state(seed=42)
        visc.reset_state()
        visc.endocrine_speedup = 3000.0  # 1 ms = 3 s
        for _ in range(cold_steps):
            visc.step_1ms(eng, ambient_temp_c=1.0, return_metrics=False, sync_interval_ms=25)
        k_peak = visc.hemolymph_k_mM
        coma_peak = visc.chill_coma_paralysis
        eng_coma_peak = eng.chill_coma_paralysis
        ccrt_steps = 0
        for s in range(2500):
            visc.step_1ms(eng, ambient_temp_c=23.0, return_metrics=False, sync_interval_ms=25)
            ccrt_steps = s + 1
            if visc.chill_coma_paralysis < 0.5:
                break
        # Continue warming briefly to confirm full reversibility
        for _ in range(150):
            visc.step_1ms(eng, ambient_temp_c=23.0, return_metrics=False, sync_interval_ms=25)
        return {
            "k_peak": k_peak,
            "coma_peak": coma_peak,
            "eng_coma_peak": eng_coma_peak,
            "ccrt_steps": float(ccrt_steps),
            "coma_after": visc.chill_coma_paralysis,
            "eng_coma_after": eng.chill_coma_paralysis,
        }

    short_c = _measure_ccrt(80)
    long_c = _measure_ccrt(400)

    assert short_c["k_peak"] > 22.0 and long_c["k_peak"] > short_c["k_peak"] + 10.0
    assert short_c["coma_peak"] > 0.85 and long_c["coma_peak"] > 0.95
    assert short_c["eng_coma_peak"] == pytest.approx(short_c["coma_peak"], abs=1e-6)
    assert long_c["eng_coma_peak"] == pytest.approx(long_c["coma_peak"], abs=1e-6)
    assert short_c["coma_after"] < 0.05 and short_c["eng_coma_after"] < 0.05
    assert long_c["coma_after"] < 0.05 and long_c["eng_coma_after"] < 0.05
    ccrt_ratio = long_c["ccrt_steps"] / max(short_c["ccrt_steps"], 1.0)
    assert ccrt_ratio >= 2.0, (
        f"Longer cold exposure must produce >= 2.0x CCRT, got {ccrt_ratio:.2f}x "
        f"(short={short_c['ccrt_steps']:.0f}, long={long_c['ccrt_steps']:.0f})"
    )

    # (b) Sublethal 36.5 C heat priming induces Hsp70, shifts ct_max_effective_c >= +1.5 C,
    #     and prevents glial [K+]_o spreading-depolarization coma at 39.8 C
    eng.reset_state(seed=42)
    visc.reset_state()
    ct_unprimed = visc.ct_max_effective_c
    visc.endocrine_speedup = 6000.0  # 1 ms = 6 s -> 300 steps = 30 min at 36.5 C
    for _ in range(300):
        visc.step_1ms(eng, ambient_temp_c=36.5, return_metrics=False, sync_interval_ms=25)
    hsp_primed = visc.hsp70_level
    ct_primed = visc.ct_max_effective_c
    assert hsp_primed > 0.65, f"Expected strong Hsp70 induction at 36.5 C, got {hsp_primed:.3f}"
    assert (ct_primed - ct_unprimed) >= 1.5, (
        f"Expected CTmax shift >= 1.5 C, got {ct_primed - ct_unprimed:+.2f} C "
        f"({ct_unprimed:.2f} -> {ct_primed:.2f} C)"
    )

    # Acute 39.8 C thermal challenge: unprimed enters glial [K+]_o coma, primed stays intact
    glia.reset_state()
    eng.reset_state(seed=42)
    for _ in range(200):
        glia.step_1ms(eng, temp_3_c=(39.8, 39.8, 39.8), hsp70_level=0.0, return_metrics=False)
    k_unprimed = glia.max_k_ext_mM
    coma_unprimed = glia.in_thermal_coma

    glia.reset_state()
    eng.reset_state(seed=42)
    for _ in range(200):
        glia.step_1ms(eng, temp_3_c=(39.8, 39.8, 39.8), hsp70_level=hsp_primed, return_metrics=False)
    k_primed = glia.max_k_ext_mM
    coma_primed = glia.in_thermal_coma

    assert coma_unprimed and k_unprimed > 26.0, f"Unprimed fly must enter thermal coma at 39.8 C (max K+={k_unprimed:.2f} mM)"
    assert (not coma_primed) and k_primed < 10.0, (
        f"Hsp70-primed fly must resist thermal coma at 39.8 C (max K+={k_primed:.2f} mM)"
    )


# ---------------------------------------------------------------------------
# 5. Pickle-Free 0.0-Drift .npz Roundtrip With Active Immune + JH + Hsp70
# ---------------------------------------------------------------------------
def test_flynet_immune_jh_hsp70_checkpoint_zero_drift_roundtrip(tmp_path: Path) -> None:
    kw = dict(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        ou_noise_scale=0.0,
        enable_3d_dendrites=False,
    )
    fly_a = FlyNet(**kw, seed=42)
    assert fly_a.viscera is not None and fly_a.glia is not None
    fly_a.set_adult_age_days(7.0)
    fly_a.viscera.trigger_ecdysone_pulse(0.55)
    fly_a.viscera.endocrine_speedup = 72000.0
    fly_a.immune_challenge(1.0, kind="gram_pos")

    # Prime 27 ms at 36.5 C with protein ingestion so immune, EE, JH, 20E & Hsp70 are all active
    for _ in range(27):
        fly_a._step_core_1ms(ambient_temp_c=36.5, protein_ingest=0.80)

    assert fly_a.viscera.toll_dif > 0.05
    assert fly_a.viscera.nemuri_level > 0.01
    assert fly_a.viscera.hsp70_level > 0.15
    assert fly_a.viscera.jh_or47b_gain > 1.01

    ckpt = tmp_path / "flynet_immune_jh_hsp70_t27.npz"
    fly_a.save(ckpt)

    with np.load(ckpt, allow_pickle=False) as z:
        for key in z.files:
            assert z[key].dtype != object, f"Forbidden object dtype in checkpoint key {key}"
        assert "visc_t__state_vec" in z.files
        assert len(z["visc_t__state_vec"]) == 94
        assert "visc_t__immune_ee_jh_vec" in z.files
        assert len(z["visc_t__immune_ee_jh_vec"]) == 22

    fly_b = FlyNet(**kw, seed=13)
    fly_b.load(ckpt)
    assert fly_b.viscera is not None and fly_b.glia is not None

    for _ in range(25):
        fly_a._step_core_1ms(ambient_temp_c=36.5, protein_ingest=0.60)
        fly_b._step_core_1ms(ambient_temp_c=36.5, protein_ingest=0.60)

    assert float((fly_a.engine.v_dend_mV - fly_b.engine.v_dend_mV).abs().max().item()) == 0.0
    assert float((fly_a.engine.last_spikes - fly_b.engine.last_spikes).abs().max().item()) == 0.0
    assert float((fly_a.glia.k_ext_mM - fly_b.glia.k_ext_mM).abs().max().item()) == 0.0
    assert fly_a.viscera.toll_dif == fly_b.viscera.toll_dif
    assert fly_a.viscera.amp_drosomycin == fly_b.viscera.amp_drosomycin
    assert fly_a.viscera.nemuri_level == fly_b.viscera.nemuri_level
    assert fly_a.viscera.upd3_cytokine == fly_b.viscera.upd3_cytokine
    assert fly_a.viscera.jh_hormone == fly_b.viscera.jh_hormone
    assert fly_a.viscera.ecdysone_20e == fly_b.viscera.ecdysone_20e
    assert fly_a.viscera.hsp70_level == fly_b.viscera.hsp70_level
    assert fly_a.viscera.hemolymph_k_mM == fly_b.viscera.hemolymph_k_mM
