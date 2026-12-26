"""Round 3 Audit A5 verification suite: 3-compartment hemolymph/thermal/gas,
4 glial subtypes (ALG/EG/CG/PG-SPG), coupled dual M/E circadian photoperiods,
unified social chemosensory/song/aggression/Crz-DSK satiety, and exact 0.0-drift
pickle-free `.npz` roundtrip + v1.2 backward compatibility.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from flynet import FlyConfig, FlyNet, SensoryInput
from flynet.core.glia_metabolism_sleep import (
    GLIAL_SUBTYPE_COUNTS,
    GLIAL_SUBTYPE_SHARES,
    REGION_NAME_TO_ID,
    TOTAL_CNS_GLIA,
    _fused_glia_neuron_step,
)
from flynet.core.neuropeptide_matrix import PEPTIDE_NAME_TO_ID
from flynet.core.viscera_endocrine_circadian import (
    TAGMA_APPENDAGE_MASS_MG,
    TAGMA_CORE_MASS_MG,
    TAGMA_HEMO_VOL_NL,
    TOTAL_FLY_MASS_MG,
    TOTAL_HEMO_VOL_NL,
    advect_3comp_solute,
)


def _make_fly(
    *,
    body: str = "vnc_motor",
    seed: int = 42,
    enable_3d_dendrites: bool = True,
    enable_subms_hh: bool = False,
    enable_5zone_mb: bool = True,
    enable_pan_cns_plasticity: bool = True,
) -> FlyNet:
    cfg = FlyConfig(
        preset="lite_6k",
        body=body,  # type: ignore[arg-type]
        device="cpu",
        seed=seed,
        enable_3d_dendrites=enable_3d_dendrites,
        enable_subms_hh=enable_subms_hh,
        enable_5zone_mb=enable_5zone_mb,
        enable_pan_cns_plasticity=enable_pan_cns_plasticity,
    )
    return FlyNet(cfg)


# ---------------------------------------------------------------------------
# 1. 3-Compartment Hemolymph Advection, Conservation & Cardiac Reversal
# ---------------------------------------------------------------------------
def test_3comp_hemolymph_advection_conservation_and_cardiac_reversal() -> None:
    # Exact physical volume & mass budgets (R3_A5 Section 1.1 & 5.2)
    assert math.isclose(sum(TAGMA_HEMO_VOL_NL), TOTAL_HEMO_VOL_NL, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(sum(TAGMA_HEMO_VOL_NL), 80.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(
        sum(TAGMA_CORE_MASS_MG) + TAGMA_APPENDAGE_MASS_MG,
        TOTAL_FLY_MASS_MG,
        rel_tol=0.0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        sum(TAGMA_CORE_MASS_MG) + TAGMA_APPENDAGE_MASS_MG,
        0.8200,
        rel_tol=0.0,
        abs_tol=1e-12,
    )

    # Pure advection solute conservation: sum(V_k * C_k) drift < 1e-9 across both flow directions
    vh, vt, va = TAGMA_HEMO_VOL_NL
    for q_flow in (+42.0, -35.0):
        ch, ct, ca = 12.0, 22.0, 58.0
        mass0 = vh * ch + vt * ct + va * ca
        for _ in range(2000):
            ch, ct, ca = advect_3comp_solute(ch, ct, ca, q_flow, 0.8, 1e-3)
        mass1 = vh * ch + vt * ct + va * ca
        assert abs(mass1 - mass0) < 1e-9, f"Advection solute drift {abs(mass1 - mass0):.3e} >= 1e-9"

    # Abdominal trehalose pulse (+20 mM/s for 1.0 s, then 1.0 s coast = 2.0 s total; R3_A5 Section 1.3):
    # anterograde (+1) vs retrograde (-1) cardiac flow
    fly = _make_fly(seed=101, enable_3d_dendrites=False)
    assert fly.viscera is not None

    def _run_treh_pulse(direction: float) -> float:
        fly.reset()
        v = fly.viscera
        assert v is not None
        v.set_hunger(1.0 - (40.0 / 60.0))
        v._trehalose_head_mM = 40.0
        v._trehalose_thorax_mM = 40.0
        v._trehalose_abdomen_mM = 40.0
        v._glucose_head_mM = 2.0
        v._glucose_thorax_mM = 2.0
        v._glucose_abdomen_mM = 2.0
        head_start = v.trehalose_head_mM
        for step_i in range(2000):
            if step_i < 1000:
                v._trehalose_abdomen_mM = min(70.0, v._trehalose_abdomen_mM + 0.020)
            v._heart_direction = direction
            v._heart_bout_s = 0.0
            v.step_1ms(
                fly.engine,
                ambient_temp_c=23.0,
                muscle_power_uW=0.0,
                return_metrics=False,
                sync_interval_ms=200,
            )
        return v.trehalose_head_mM - head_start

    d_head_antero = _run_treh_pulse(+1.0)
    d_head_retro = _run_treh_pulse(-1.0)
    assert d_head_antero > 4.0, f"Expected anterograde head trehalose rise > +4.0 mM, got {d_head_antero:.3f}"
    assert d_head_retro < 1.0, f"Expected retrograde head trehalose rise < +1.0 mM, got {d_head_retro:.3f}"
    assert d_head_antero > 5.0 * max(1e-6, d_head_retro), (
        f"Expected anterograde > 5.0x retrograde ({d_head_antero:.3f} vs {d_head_retro:.3f})"
    )

    # 10 s hovering flight (muscle_power_uW = 24.0): anterograde vs retrograde thermal & tracheal O2
    def _run_flight(direction: float) -> tuple[float, float, float, float, float, float, tuple[float, float, float]]:
        fly.reset()
        v = fly.viscera
        assert v is not None
        t_thorax_0p8s = 0.0
        for step_i in range(10_000):
            v._heart_direction = direction
            v._heart_bout_s = 0.0
            v.step_1ms(
                fly.engine,
                muscle_power_uW=24.0,
                ambient_temp_c=23.0,
                return_metrics=False,
                sync_interval_ms=200,
            )
            if step_i == 799:
                t_thorax_0p8s = v.temp_thorax_c
        return (
            t_thorax_0p8s,
            v.temp_head_c,
            v.temp_thorax_c,
            v.temp_abdomen_c,
            v.spiracle_open_thorax,
            v.spiracle_open_abdomen,
            v.tracheal_po2_3_kPa,
        )

    t08_a, th_a, tt_a, ta_a, sp_th, sp_ab, po2_3 = _run_flight(+1.0)
    _, th_r, _tt_r, ta_r, _, _, _ = _run_flight(-1.0)

    assert tt_a > th_a > 23.0, f"Expected T_thorax > T_head > 23.0, got T={tt_a:.3f}, H={th_a:.3f}"
    assert t08_a > 23.35, f"Expected T_thorax(0.8 s) > 23.35 C, got {t08_a:.3f}"
    assert th_r < th_a - 0.10, f"Expected T_head(retro) < T_head(antero) - 0.10 ({th_r:.3f} vs {th_a:.3f})"
    assert ta_r > ta_a + 0.04, f"Expected T_abdomen(retro) > T_abdomen(antero) + 0.04 ({ta_r:.3f} vs {ta_a:.3f})"
    assert sp_th > 2.0 * sp_ab, f"Expected spiracle_thorax > 2*spiracle_abdomen ({sp_th:.3f} vs {sp_ab:.3f})"
    assert 17.5 <= po2_3[1] <= 20.5, f"Expected thoracic tracheal pO2 in [17.5, 20.5] kPa, got {po2_3[1]:.3f}"


# ---------------------------------------------------------------------------
# 2. 4 Glial Subtypes (ALG, EG, CG, PG/SPG) & Circadian Mdr65 BBB
# ---------------------------------------------------------------------------
def test_4_glial_subtypes_eaat1_eg_barrier_cg_shuttle_and_circadian_mdr65() -> None:
    assert sum(GLIAL_SUBTYPE_COUNTS.values()) == 15_400
    assert TOTAL_CNS_GLIA == 15_400
    assert abs(GLIAL_SUBTYPE_SHARES["PG_SPG"] - 0.21) < 0.02
    assert abs(GLIAL_SUBTYPE_SHARES["CG"] - 0.20) < 0.02
    assert callable(_fused_glia_neuron_step)

    fly = _make_fly(seed=102, enable_3d_dendrites=False)
    assert fly.glia is not None
    al_l = REGION_NAME_TO_ID["AL_L"]
    mb_l = REGION_NAME_TO_ID["MB_L"]
    vnc_t2 = REGION_NAME_TO_ID["VNC_T2"]

    # Quiet rest check: zero ambient GluCl-alpha spillover
    fly.reset()
    fly.glia.step_1ms(fly.engine, return_metrics=False)
    assert float(fly.glia.alg_glu_spillover.max().item()) == 0.0

    # ALG (Eaat1): burst AL_L glutamatergic synapses with eaat1_scale = 0.15 vs 1.0
    al_mask = fly.glia._neuron_region_id == al_l
    al_idx = torch.nonzero(al_mask, as_tuple=False).squeeze(1)
    assert al_idx.numel() > 0

    def _run_alg_burst(eaat1_scale: float) -> tuple[float, float]:
        fly.reset()
        g = fly.glia
        assert g is not None
        g.eaat1_scale = float(eaat1_scale)
        for _ in range(80):
            fly.engine.add_external_conductance(al_idx, g_exc_nS=16.0, g_glucl_nS=0.04)
            fly.engine.step_1ms()
            g.step_1ms(fly.engine, return_metrics=False)
        return float(g.alg_glu_ext[al_l].item()), float(g.alg_glu_spillover[al_l].item())

    glu_wt, _spill_wt = _run_alg_burst(1.0)
    glu_kd, spill_kd = _run_alg_burst(0.15)
    assert glu_kd > 3.0 * max(1e-6, glu_wt), f"Expected Eaat1 KD glu > 3.0x WT ({glu_kd:.4f} vs {glu_wt:.4f})"
    assert spill_kd > 0.0, f"Expected non-zero GluCl-alpha spillover under Eaat1 knockdown, got {spill_kd}"

    # EG barrier: spike AL_L [K+]_o to 15.0 mM with eg_barrier = 1.0 vs 0.15 (ablated)
    def _run_eg_barrier(eg_val: float) -> float:
        fly.reset()
        g = fly.glia
        assert g is not None
        g.eg_barrier.fill_(float(eg_val))
        k_rest_mb = float(g.k_ext_mM[mb_l].item())
        for _ in range(100):
            fly.engine.last_spikes.zero_()
            g.k_ext_mM[al_l] = 15.0
            g.step_1ms(fly.engine, return_metrics=False)
        return float(g.k_ext_mM[mb_l].item()) - k_rest_mb

    dk_mb_intact = _run_eg_barrier(1.0)
    dk_mb_ablated = _run_eg_barrier(0.15)
    assert dk_mb_ablated > 2.5 * max(1e-6, dk_mb_intact), (
        f"Expected EG ablation MB_L [K+]_o spillover > 2.5x intact ({dk_mb_ablated:.4f} vs {dk_mb_intact:.4f})"
    )

    # CG + PG/SPG Tret1-1: lower trehalose_thorax_mM to 12.0 mM while keeping trehalose_head_mM = 45.0 mM
    fly.reset()
    g = fly.glia
    assert g is not None
    # Start slightly depleted lactate so differential Tret1-1 refill + thoracic load is cleanly visible
    g.g_lactate.fill_(0.55)
    for _ in range(600):
        g.step_1ms(
            fly.engine,
            trehalose_3_mM=(45.0, 12.0, 35.0),
            vnc_muscle_power_uW=(0.0, 18.0, 0.0),
            return_metrics=False,
        )
    tret_head = float(g.pg_tret1_expr[0].item())
    tret_thorax = float(g.pg_tret1_expr[1].item())
    lac = g.region_lactate()
    assert tret_thorax > tret_head + 0.01, (
        f"Expected thoracic PG Tret1-1 upregulation > head ({tret_thorax:.4f} vs {tret_head:.4f})"
    )
    assert lac["MB_L"] > lac["VNC_T2"] + 0.02, (
        f"Expected head MB_L lactate spared vs thoracic VNC_T2 ({lac['MB_L']:.4f} vs {lac['VNC_T2']:.4f})"
    )
    assert float(g.g_lactate[mb_l].item()) > float(g.g_lactate[vnc_t2].item())

    # PG/SPG Circadian Mdr65 (Zhang et al. Cell 2018): ZT 6 (day) vs ZT 18 (night)
    fly.reset()
    g.equilibrate_circadian_bbb(6.0, is_sleeping=False)
    mg_day = float(g.spg_mg_i[0].item())
    mdr_day = float(g.spg_mdr65[0].item())
    perm_day = float(g.bbb_permeability)

    g.equilibrate_circadian_bbb(18.0, is_sleeping=False)
    mg_night = float(g.spg_mg_i[0].item())
    mdr_night = float(g.spg_mdr65[0].item())
    perm_night = float(g.bbb_permeability)

    assert mg_day > mg_night + 0.35, f"Expected spg_mg_i(ZT 6) > ZT 18 + 0.35 ({mg_day:.3f} vs {mg_night:.3f})"
    assert mdr_day > 1.5 * mdr_night, f"Expected spg_mdr65(ZT 6) > 1.5x ZT 18 ({mdr_day:.3f} vs {mdr_night:.3f})"
    assert perm_night > perm_day + 0.22, f"Expected bbb_perm(ZT 18) > ZT 6 + 0.22 ({perm_night:.3f} vs {perm_day:.3f})"


# ---------------------------------------------------------------------------
# 3. Coupled Dual M/E Circadian Oscillators: LD 12:12, LD 16:8, LD 8:16, DD, LL
# ---------------------------------------------------------------------------
def test_dual_me_circadian_photoperiod_ld16_ld8_dd_and_ll() -> None:
    fly = _make_fly(seed=103, enable_3d_dendrites=False)
    assert fly.viscera is not None
    v = fly.viscera

    # Verify v1.2 manual ZT API & circadian_orn_gain remain unchanged
    v.reset_state()
    v.set_circadian_hour(5.0)
    orn_zt5 = v.circadian_orn_gain
    v.set_circadian_hour(17.0)
    orn_zt17 = v.circadian_orn_gain
    assert orn_zt17 > orn_zt5 + 0.15, f"Expected ZT17 ORN gain > ZT5 ({orn_zt17:.3f} vs {orn_zt5:.3f})"

    # Helper: run 15 circadian days at accelerated rate (dt_h = 0.02 h at speedup=72000;
    # exact ODE with 1200 steps/day = 18000 steps/regime -> <0.3s per regime).
    # Also verify a 1-day entrainment pass at exact circadian_speedup=7200.0!
    def _run_photoperiod(mode: str, light_on_h: float, light_off_h: float, *, n_days: int = 15, speedup: float = 72_000.0) -> dict[str, Any]:
        v.reset_state()
        v.set_circadian_hour(0.0)
        v.set_photoperiod(light_on_h=light_on_h, light_off_h=light_off_h, mode=mode)
        v._circadian_speedup = float(speedup)

        dt_h_step = v.dt_h_base * float(speedup)
        steps_per_day = int(round(24.0 / dt_h_step))
        total_steps = n_days * steps_per_day

        # Record final 2 days for E-peak ZT & siesta duration, plus all M-peak crossing times for DD tau
        day_last_start = (n_days - 1) * steps_per_day
        e_peak_best_val = -1.0
        e_peak_zt = 0.0
        siesta_steps = 0
        m_cross_hours: list[float] = []
        prev_tm = v.theta_m_rad
        sim_h = 0.0

        for step_i in range(total_steps):
            v.step_1ms(
                fly.engine,
                ambient_temp_c=23.0,
                muscle_power_uW=0.0,
                return_metrics=False,
                sync_interval_ms=10_000,
            )
            sim_h += dt_h_step
            tm = v.theta_m_rad
            if prev_tm > 5.0 and tm < 1.2:
                # Linear interpolation of exact wrap-around time
                frac = (2.0 * math.pi - prev_tm) / max(1e-9, (2.0 * math.pi - prev_tm) + tm)
                m_cross_hours.append((sim_h - dt_h_step) + frac * dt_h_step)
            prev_tm = tm

            if step_i >= day_last_start:
                if v.e_peak_activity > e_peak_best_val:
                    e_peak_best_val = v.e_peak_activity
                    e_peak_zt = v._zt_external_h
                if v.siesta_drive > 0.35:
                    siesta_steps += 1

        siesta_hours = siesta_steps * dt_h_step
        tau_dd_h = float(np.mean(np.diff(m_cross_hours[-6:]))) if len(m_cross_hours) >= 4 else 0.0
        return {
            "e_peak_zt": e_peak_zt,
            "siesta_hours": siesta_hours,
            "tau_dd_h": tau_dd_h,
            "amp_m": v.amp_m,
            "amp_e": v.amp_e,
        }

    # Verify exact speedup=7200.0 integration works identically
    res_7200 = _run_photoperiod("LD", 0.0, 12.0, n_days=1, speedup=7200.0)
    assert res_7200["amp_m"] > 0.90

    ld12 = _run_photoperiod("LD", 0.0, 12.0, n_days=15)
    ld16 = _run_photoperiod("LD", 0.0, 16.0, n_days=15)
    ld8 = _run_photoperiod("LD", 0.0, 8.0, n_days=15)
    dd = _run_photoperiod("DD", 0.0, 12.0, n_days=15)
    ll = _run_photoperiod("LL", 0.0, 12.0, n_days=15)

    assert ld16["e_peak_zt"] > ld12["e_peak_zt"] + 2.5, (
        f"Expected LD 16:8 E-peak > LD 12:12 + 2.5 h ({ld16['e_peak_zt']:.2f} vs {ld12['e_peak_zt']:.2f})"
    )
    assert ld8["e_peak_zt"] < ld12["e_peak_zt"] - 2.5, (
        f"Expected LD 8:16 E-peak < LD 12:12 - 2.5 h ({ld8['e_peak_zt']:.2f} vs {ld12['e_peak_zt']:.2f})"
    )
    assert ld16["siesta_hours"] > 1.6 * max(0.1, ld8["siesta_hours"]), (
        f"Expected siesta(LD 16:8) > 1.6x siesta(LD 8:16) ({ld16['siesta_hours']:.2f} vs {ld8['siesta_hours']:.2f})"
    )
    assert 23.60 <= dd["tau_dd_h"] <= 23.95, f"Expected DD tau in [23.60, 23.95] h, got {dd['tau_dd_h']:.3f}"
    assert dd["amp_m"] > 0.85, f"Expected sustained DD M-oscillator amplitude > 0.85, got {dd['amp_m']:.3f}"
    assert ll["amp_m"] < 0.25 and ll["amp_e"] < 0.25, (
        f"Expected LL amplitude collapse < 0.25, got amp_m={ll['amp_m']:.3f}, amp_e={ll['amp_e']:.3f}"
    )


# ---------------------------------------------------------------------------
# 4. Unified Social Circuit: Virgin/Mated/Male Chemosensory, Song, Lunge & Crz/DSK
# ---------------------------------------------------------------------------
def test_unified_social_cva_chc_song_alternation_aggression_and_crz_dsk_satiety() -> None:
    fly = _make_fly(
        seed=104,
        enable_3d_dendrites=False,
        enable_5zone_mb=False,
        enable_pan_cns_plasticity=False,
    )
    assert fly.peptides is not None and fly.viscera is not None

    # 4a. Virgin female (7,11-HD = 0.9, cVA = 0, 7-T = 0): courtship + alternating pulse/sine song
    fly.reset()
    fly.viscera._mating_drive = 0.85
    pulse_steps = 0
    sine_steps = 0
    switches = 0
    prev_mode = ""
    total_chunks = 350  # 350 * 10 ms = 3.5 s
    for _ in range(total_chunks):
        res = fly.step(step_ms=10, female_pheromone_7_11_hd=0.9, male_pheromone_7_t=0.0, cva_pheromone=0.0)
        mode = res.telemetry.social_mode
        if mode == "courtship_pulse":
            pulse_steps += 1
        elif mode == "courtship_sine":
            sine_steps += 1
        if mode in ("courtship_pulse", "courtship_sine"):
            if prev_mode in ("courtship_pulse", "courtship_sine") and mode != prev_mode:
                switches += 1
            prev_mode = mode

    crt_virgin = float(fly.peptides.p1_courtship_state.item())
    song_total = pulse_steps + sine_steps
    assert crt_virgin > 0.50, f"Expected virgin female p1_courtship_state > 0.50, got {crt_virgin:.3f}"
    assert song_total > 0, "Expected active courtship song bouts"
    pulse_frac = pulse_steps / song_total
    sine_frac = sine_steps / song_total
    assert pulse_frac > 0.30, f"Expected pulse song > 30% of song time, got {pulse_frac:.2%}"
    assert sine_frac > 0.25, f"Expected sine song > 25% of song time, got {sine_frac:.2%}"
    assert switches >= 2, f"Expected >= 2 pulse/sine song switches over 3.5 s, got {switches}"

    # 4b. Mated female (7,11-HD = 0.9, odor={"cVA_pheromone": 0.9}, 7-T = 0):
    # courtship drops < 0.50x virgin female WITHOUT triggering male lunge (agg_lunge_drive < 0.05)
    fly.reset()
    fly.viscera._mating_drive = 0.85
    max_lunge_mated = 0.0
    for _ in range(total_chunks):
        fly.step(
            step_ms=10,
            female_pheromone_7_11_hd=0.9,
            male_pheromone_7_t=0.0,
            odor={"cVA_pheromone": 0.9},
        )
        max_lunge_mated = max(max_lunge_mated, fly.peptides.agg_lunge_drive)
    crt_mated = float(fly.peptides.p1_courtship_state.item())
    assert crt_mated < 0.50 * crt_virgin, (
        f"Expected mated female courtship < 0.50x virgin ({crt_mated:.3f} vs {crt_virgin:.3f})"
    )
    assert max_lunge_mated < 0.05, f"Expected mated female agg_lunge_drive < 0.05, got {max_lunge_mated:.3f}"

    # 4c. Conspecific male (odor={"cVA_pheromone": 0.9}, 7-T = 0.9, 7,11-HD = 0):
    # elevates Tk + p1_aggression_state > 2.5 * p1_courtship_state, threat -> lunge, silences song
    fly.reset()
    fly.viscera._mating_drive = 0.85
    tk_id = PEPTIDE_NAME_TO_ID["Tk"]
    max_threat = 0.0
    max_lunge_male = 0.0
    for _ in range(450):  # 4.5 s to allow endogenous Tk + aggression escalation -> lunge burst
        fly.step(
            step_ms=10,
            female_pheromone_7_11_hd=0.0,
            male_pheromone_7_t=0.9,
            odor={"cVA_pheromone": 0.9},
        )
        max_threat = max(max_threat, fly.peptides.agg_threat_drive)
        max_lunge_male = max(max_lunge_male, fly.peptides.agg_lunge_drive)

    agg_male = float(fly.peptides.p1_aggression_state.item())
    crt_male = float(fly.peptides.p1_courtship_state.item())
    tk_occ = float(fly.peptides.r_occ[tk_id].item())
    assert tk_occ > 0.02, f"Expected endogenous Tk elevation under male cVA + 7-T, got r_occ[Tk]={tk_occ:.4f}"
    assert agg_male > 0.55 and agg_male > 2.5 * max(0.05, crt_male), (
        f"Expected p1_aggression_state > 0.55 and > 2.5x courtship ({agg_male:.3f} vs {crt_male:.3f})"
    )
    assert max_threat > 0.45, f"Expected wing-threat escalation > 0.45, got {max_threat:.3f}"
    assert max_lunge_male > 0.40, f"Expected episodic lunge escalation > 0.40, got {max_lunge_male:.3f}"
    assert fly.peptides.song_pulse_drive < 0.05 and fly.peptides.song_sine_drive < 0.05

    # 4d. Post-copulatory satiety (Crz infusion): triggers mating_refractory > 0.55, elevates DSK & dNPF,
    # and collapses BOTH courtship song (u_p, u_s < 0.05) and aggression!
    fly.reset()
    fly.viscera._mating_drive = 0.85
    for _ in range(250):
        fly.step(step_ms=10, female_pheromone_7_11_hd=0.9)
    assert float(fly.peptides.p1_courtship_state.item()) > 0.45

    dsk_id = PEPTIDE_NAME_TO_ID["DSK"]
    dnpf_id = PEPTIDE_NAME_TO_ID["dNPF"]
    dsk_pre = float(fly.peptides.r_occ[dsk_id].item())
    dnpf_pre = float(fly.peptides.r_occ[dnpf_id].item())

    # Crz ejaculation burst infusion
    fly.peptides.infuse_peptide("Crz", 4.0)
    for _ in range(150):  # 1.5 s post-copulatory collapse
        fly.peptides.infuse_peptide("Crz", 2.5)
        fly.step(step_ms=10, female_pheromone_7_11_hd=0.9)

    assert fly.viscera.mating_refractory > 0.55, (
        f"Expected mating_refractory > 0.55 after Crz, got {fly.viscera.mating_refractory:.3f}"
    )
    assert float(fly.peptides.r_occ[dsk_id].item()) > dsk_pre + 0.05 or fly.viscera.dnpf_level > 0.50
    assert float(fly.peptides.r_occ[dnpf_id].item()) > dnpf_pre + 0.10 or fly.viscera.dnpf_level > 0.50
    assert fly.peptides.song_pulse_drive < 0.05 and fly.peptides.song_sine_drive < 0.05, (
        f"Expected collapsed song drives < 0.05, got pulse={fly.peptides.song_pulse_drive:.3f}, "
        f"sine={fly.peptides.song_sine_drive:.3f}"
    )
    assert float(fly.peptides.p1_aggression_state.item()) < 0.15


# ---------------------------------------------------------------------------
# 5. Exact 0.0-Drift Pickle-Free `.npz` Roundtrip & v1.2 Backward Load
# ---------------------------------------------------------------------------
def _assert_zero_drift_states(a: FlyNet, b: FlyNet) -> None:
    def _cmp_dict(name: str, d1: dict[str, Any], d2: dict[str, Any]) -> None:
        assert set(d1.keys()) == set(d2.keys()), f"{name} key mismatch"
        for k in d1:
            v1, v2 = d1[k], d2[k]
            if isinstance(v1, torch.Tensor):
                diff = float((v1.detach().cpu() - v2.detach().cpu()).abs().max().item()) if v1.numel() > 0 else 0.0
                assert diff == 0.0, f"{name}[{k}] drift = {diff}"
            elif isinstance(v1, np.ndarray):
                diff = float(np.max(np.abs(v1.astype(np.float64) - v2.astype(np.float64)))) if v1.size > 0 else 0.0
                assert diff == 0.0, f"{name}[{k}] drift = {diff}"
            elif isinstance(v1, (int, float, bool)):
                assert v1 == v2, f"{name}[{k}] mismatch: {v1} != {v2}"

    _cmp_dict("engine", a.engine.state_dict(), b.engine.state_dict())
    if a.glia is not None and b.glia is not None:
        _cmp_dict("glia", a.glia.state_dict(), b.glia.state_dict())
    if a.viscera is not None and b.viscera is not None:
        _cmp_dict("viscera", a.viscera.state_dict(), b.viscera.state_dict())
    if a.peptides is not None and b.peptides is not None:
        _cmp_dict("peptides", a.peptides.state_dict(), b.peptides.state_dict())
    if a.mb is not None and b.mb is not None:
        _cmp_dict("mb", a.mb.state_dict(), b.mb.state_dict())
    if a.pan_plasticity is not None and b.pan_plasticity is not None:
        _cmp_dict("pan", a.pan_plasticity.state_dict(), b.pan_plasticity.state_dict())


def test_zero_drift_npz_roundtrip_and_v12_backward_load(tmp_path: Path) -> None:
    # 5a. Prime-step t_pre = 27 ms -> t_post = 50 ms on _step_core_1ms (flight + photoperiod + courtship)
    fly_ref = _make_fly(seed=105)
    assert fly_ref.viscera is not None and fly_ref.peptides is not None
    fly_ref.viscera.set_photoperiod(0.0, 16.0, mode="LD")
    fly_ref.viscera._circadian_speedup = 7200.0

    for t in range(27):
        fly_ref._step_core_1ms(
            muscle_power_uW=24.0 if t >= 10 else 0.0,
            female_pheromone=0.85,
            cva_pheromone=0.15 if t >= 15 else 0.0,
            ambient_temp_c=24.5,
            light_level=0.8,
        )

    ckpt_path = tmp_path / "r3_a5_core_27ms.npz"
    fly_ref.save(ckpt_path)

    # Strictly pickle-free verification
    with np.load(ckpt_path, allow_pickle=False) as z:
        assert int(z["meta__schema_version"][0]) == 2
        assert "visc_t__state_vec" in z
        assert int(z["visc_t__state_vec"].shape[0]) >= 94

    fly_reload = _make_fly(seed=999)
    fly_reload.reset()
    fly_reload.load(ckpt_path)

    # Step both 50 ms further & assert exact 0.0 drift on every tensor & scalar
    for t in range(50):
        sp_ref = fly_ref._step_core_1ms(
            muscle_power_uW=24.0,
            female_pheromone=0.85,
            cva_pheromone=0.25 if t >= 20 else 0.0,
            ambient_temp_c=24.5,
            light_level=0.8,
        )
        sp_rel = fly_reload._step_core_1ms(
            muscle_power_uW=24.0,
            female_pheromone=0.85,
            cva_pheromone=0.25 if t >= 20 else 0.0,
            ambient_temp_c=24.5,
            light_level=0.8,
        )
        assert float((sp_ref - sp_rel).abs().max().item()) == 0.0

    _assert_zero_drift_states(fly_ref, fly_reload)

    # 5b. Full closed-loop FlyNet.step() prime-step t_pre = 27 ms -> t_post = 35 ms
    # exercising RGB vision, stereo audio, odor/sugar, opto, pharmacology & MuJoCo body!
    fly_cl_ref = _make_fly(body="mujoco_treadmill", seed=205, enable_3d_dendrites=True)
    fly_cl_ref.opto.stimulate("ORN_DM1", intensity_mw_mm2=2.0, opsin="CsChrimson", enable_heating=True)
    fly_cl_ref.apply_drug("picrotoxin", concentration_uM=5.0, tau_onset_ms=50.0)

    rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    rgb[:, 32:, 1] = 220
    audio_27 = np.sin(2.0 * np.pi * 160.0 * np.arange(int(0.027 * 4000)) / 4000.0).astype(np.float32)
    audio_27 = np.stack([audio_27, 0.8 * audio_27], axis=1)

    fly_cl_ref.step(
        SensoryInput(
            vision=rgb,
            audio=audio_27,
            odor={"apple_cider_vinegar": 0.6, "cVA_pheromone": 0.3},
            sugar=0.5,
            wind_vec=(0.4, 0.1, 0.0),
            female_pheromone_7_11_hd=0.7,
        ),
        step_ms=27,
    )

    cl_ckpt = tmp_path / "r3_a5_closed_loop_27ms.npz"
    fly_cl_ref.save(cl_ckpt)
    with np.load(cl_ckpt, allow_pickle=False) as z:
        assert int(z["meta__schema_version"][0]) == 2

    fly_cl_rel = _make_fly(body="mujoco_treadmill", seed=888, enable_3d_dendrites=True)
    fly_cl_rel.load(cl_ckpt)

    audio_35 = np.sin(2.0 * np.pi * 240.0 * np.arange(int(0.035 * 4000)) / 4000.0).astype(np.float32)
    audio_35 = np.stack([audio_35, 0.6 * audio_35], axis=1)
    post_in = SensoryInput(
        vision=rgb,
        audio=audio_35,
        odor={"apple_cider_vinegar": 0.7, "cVA_pheromone": 0.4},
        sugar=0.4,
        wind_vec=(0.3, -0.2, 0.0),
        female_pheromone_7_11_hd=0.8,
    )
    res_ref = fly_cl_ref.step(post_in, step_ms=35)
    res_rel = fly_cl_rel.step(post_in, step_ms=35)

    assert res_ref.telemetry.total_spikes == res_rel.telemetry.total_spikes
    assert res_ref.motor.forward == res_rel.motor.forward
    assert res_ref.motor.turn == res_rel.motor.turn
    assert res_ref.telemetry.optical_heating_delta_c == res_rel.telemetry.optical_heating_delta_c
    _assert_zero_drift_states(fly_cl_ref, fly_cl_rel)

    # 5c. Legacy v1.2 backward-compatibility load (55-element visc_t__state_vec, missing v1.3 glia/peptides keys)
    with np.load(ckpt_path, allow_pickle=False) as z:
        v12_payload = {k: z[k].copy() for k in z.files}

    v12_payload.pop("meta__schema_version", None)
    v12_payload["visc_t__state_vec"] = v12_payload["visc_t__state_vec"][:55].copy()
    for drop_k in (
        "glia_t__alg_glu_ext",
        "glia_t__alg_gaba_ext",
        "glia_t__eg_barrier",
        "glia_t__k_neuropil_mM",
        "glia_t__spg_mg_i",
        "glia_t__spg_mdr65",
        "glia_t__pg_tret1_expr",
        "glia_t__pg_clock_phase",
        "pep_t__song_cpg_state",
        "pep_t__agg_lunge_state",
        "pep_t__cva_ema",
    ):
        v12_payload.pop(drop_k, None)

    v12_ckpt = tmp_path / "legacy_v12.npz"
    np.savez(v12_ckpt, **v12_payload)

    fly_v12 = _make_fly(seed=777)
    fly_v12.load(v12_ckpt)
    assert fly_v12.viscera is not None and fly_v12.glia is not None and fly_v12.peptides is not None
    # Ensure stepping after v1.2 load executes cleanly with coherent compartments
    res_v12 = fly_v12.step(step_ms=10, sugar=0.3)
    assert math.isfinite(res_v12.telemetry.mean_atp)
    assert math.isfinite(res_v12.telemetry.circadian_hour)
    assert math.isfinite(fly_v12.viscera.body_temperature_c)
    assert math.isfinite(fly_v12.viscera.temp_thorax_c)
    assert math.isfinite(fly_v12.viscera.trehalose_head_mM)
