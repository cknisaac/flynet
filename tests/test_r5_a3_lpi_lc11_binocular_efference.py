"""Verification suite for LPi GluCla opponency, LC11 surround tuning, binocular HS/VS flow & saccade efference copy.

Covers all 4 B23 biophysical capabilities on `lite_6k` (`cpu`, `seed=42`):
  1. B23a: T4 ON-motion revival, explicit 4-layer COBA LPi (LPi1-2/2-1/3-4/4-3), 3-level GluCla
     opponent subtraction (`DSI >= 0.80`, `dV_ND < -2.0 mV`, `3 Hz` counterphase flicker suppression
     `>= 70%`), zero dark tonic leak, `10 uM` PTX sparing vs `250 uM` PTX abolition (`dV_ND > +2.0 mV`).
  2. B23b: `LC11` oriented flanking `Rdl` surround (`8-15 deg` spot peak, `>= 60%` wide-bar suppression,
     `>= 50%` moving-background suppression), `10 uM` PTX `>= 3x` bar unmasking, and functional
     dissociation from `LC18` (`4 deg` tiny spot) and `LC15` (`90x10 deg` narrow vertical bar).
  3. B23c: Binocular `HS` yaw (`|R_yaw|/|T_fwd| >= 2.5x`, odd symmetry) vs forward thrust
     (`|T_fwd|/|R_yaw| >= 5.0x`, even symmetry), `VS` horizontal-yaw rejection (`<= 0.30x`),
     `H1` B->F sign fix, and digitless MaleCNS `VS` anterior-pitch to lateral-roll gradient.
  4. B23d: Non-shunting gain-matched signed saccade efference copy (`>= 70%` reafference cancellation,
     `>= 65%` bidirectional `+/-delta_omega` external perturbation sensitivity retention,
     `lptc_efference_copy_max_gi_nS > 0`), additive pickle-free `.npz` state keys (`v_lpi`, `r_lpi_eq`)
     with exact `0.0` round-trip drift and legacy checkpoint dark-equilibrium fallback.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.inputs.pharmacology import PharmacologyManager
from flynet.inputs.vision import CompoundEyeVisionPort, N_HEX_COLS, VisionConfig

_H = 64
_W = 128
_HFOV_DEG = 240.0
_VFOV_DEG = 156.5
_XS_DEG = np.linspace(-0.5 * _HFOV_DEG, 0.5 * _HFOV_DEG, _W, dtype=np.float32)[None, :]
_YS_DEG = np.linspace(0.5 * _VFOV_DEG, -0.5 * _VFOV_DEG, _H, dtype=np.float32)[:, None]


def _make_grating_frame(kind: str, t_ms: int, vel_deg_s: float = 120.0, wl_deg: float = 60.0) -> np.ndarray:
    ph = vel_deg_s * (t_ms / 1000.0)
    if kind == "ccw":
        pat = np.where(np.sin(2.0 * math.pi * (_XS_DEG - ph) / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "cw":
        pat = np.where(np.sin(2.0 * math.pi * (_XS_DEG + ph) / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "thrust":
        pat = np.where(np.sin(2.0 * math.pi * (np.abs(_XS_DEG) - ph) / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "v_down":
        pat = np.where(np.sin(2.0 * math.pi * (_YS_DEG + ph) / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "v_up":
        pat = np.where(np.sin(2.0 * math.pi * (_YS_DEG - ph) / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "flicker":
        # 3 Hz counterphase square-wave flicker with contrast reversal at t = 83 ms (mid-window)
        sgn = 1.0 if math.cos(2.0 * math.pi * 3.0 * (t_ms / 1000.0)) >= 0.0 else -1.0
        pat = np.where(sgn * np.sin(2.0 * math.pi * _XS_DEG / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "gray":
        return np.full((_H, _W, 3), 128, dtype=np.uint8)
    else:
        raise ValueError(f"Unknown grating kind: {kind}")
    return np.broadcast_to(pat[:, :, None], (_H, _W, 3)).copy()


@pytest.fixture(scope="module")
def lite_ctx() -> tuple[MaleCNSEngine, CompoundEyeVisionPort, PharmacologyManager, tuple[float, float, float]]:
    eng = MaleCNSEngine(
        preset="lite_6k",
        device="cpu",
        enable_ou_noise=False,
        enable_siz_homeostasis=False,
        seed=42,
    )
    vp = CompoundEyeVisionPort(
        device="cpu",
        cfg=VisionConfig(
            vision_arena="panoramic_240",
            fov_deg=_HFOV_DEG,
            stochastic_photons=False,
            enable_microsaccades=False,
        ),
        seed=42,
    )
    pharm = PharmacologyManager()
    vp._ensure_engine_bindings(eng)
    # Measure live static-gray resting potentials (HS_L, HS_R, VS) once as patch-clamp baseline
    base = _run_grating_trial(eng, vp, pharm, "gray", v_base=(0.0, 0.0, 0.0), dur_ms=180)
    v_rest = (base["dv_hs_l"], base["dv_hs_r"], base["dv_vs"])
    return eng, vp, pharm, v_rest


def _run_grating_trial(
    eng: MaleCNSEngine,
    vp: CompoundEyeVisionPort,
    pharm: PharmacologyManager,
    kind: str,
    *,
    v_base: tuple[float, float, float],
    vel_deg_s: float = 120.0,
    dur_ms: int = 180,
    settle_ms: int = 30,
    window_start_ms: int = 70,
    ptx_uM: float = 0.0,
    ec_omega: tuple[float, float, float] | None = None,
) -> dict[str, float]:
    hs_l = np.unique(np.concatenate([eng.resolve_indices(q, side="L") for q in ("HSN", "HSE", "HSS")]))
    hs_r = np.unique(np.concatenate([eng.resolve_indices(q, side="R") for q in ("HSN", "HSE", "HSS")]))
    vs_all = eng.resolve_indices("VS")
    el_l, el_r, el_vs = v_base

    eng.reset_state(seed=42)
    vp.reset()
    pharm.washout(engine=eng)
    if ptx_uM > 0.0:
        pharm.apply_drug("picrotoxin", concentration_uM=ptx_uM, engine=eng)

    gray = np.full((_H, _W, 3), 128, dtype=np.uint8)
    for _ in range(settle_ms):
        vp.step_1ms(eng, vision=gray, return_metrics=False)
        eng.step_1ms()

    dv_l_list: list[float] = []
    dv_r_list: list[float] = []
    dv_vs_list: list[float] = []
    ext_gi_lptc_max = 0.0
    ext_glucl_l_list: list[float] = []
    ec_max_gi = 0.0
    last_metrics: dict[str, float] = {}

    for t in range(dur_ms):
        fr = _make_grating_frame(kind, t, vel_deg_s=vel_deg_s)
        want_m = t == (dur_ms - 1)
        m = vp.step_1ms(eng, vision=fr, saccade_omega_ec_rad_s=ec_omega, return_metrics=want_m)
        if want_m:
            ec_max_gi = float(m.get("lptc_efference_copy_max_gi_nS", 0.0))
            last_metrics = {
                "hs_yaw_dv_mv": float(m.get("hs_yaw_dv_mv", 0.0)),
                "hs_thrust_dv_mv": float(m.get("hs_thrust_dv_mv", 0.0)),
            }
        if t >= window_start_ms:
            if ec_omega is None:
                ext_gi_lptc_max = max(
                    ext_gi_lptc_max,
                    float(eng._ext_gi[hs_l].max().item()),
                    float(eng._ext_gi[hs_r].max().item()),
                    float(eng._ext_gi[vs_all].max().item()),
                )
            ext_glucl_l_list.append(float(eng._ext_g_glucl[hs_l].mean().item()))
        eng.step_1ms()
        if t >= window_start_ms:
            dv_l_list.append(float(eng.v_dend_mV[hs_l].mean().item()) - el_l)
            dv_r_list.append(float(eng.v_dend_mV[hs_r].mean().item()) - el_r)
            dv_vs_list.append(float(eng.v_dend_mV[vs_all].mean().item()) - el_vs)

    dv_l = float(np.mean(dv_l_list))
    dv_r = float(np.mean(dv_r_list))
    dv_vs = float(np.mean(dv_vs_list))
    return {
        "dv_hs_l": dv_l,
        "dv_hs_r": dv_r,
        "dv_vs": dv_vs,
        "r_yaw": 0.5 * (dv_r - dv_l),
        "t_fwd": 0.5 * (dv_r + dv_l),
        "ext_gi_lptc_max": ext_gi_lptc_max,
        "ext_glucl_hs_l": float(np.mean(ext_glucl_l_list)),
        "ec_max_gi_nS": ec_max_gi,
        "last_hs_yaw_dv_mv": last_metrics.get("hs_yaw_dv_mv", 0.0),
        "last_hs_thrust_dv_mv": last_metrics.get("hs_thrust_dv_mv", 0.0),
    }


def _run_lc11_target_trial(
    eng: MaleCNSEngine,
    vp: CompoundEyeVisionPort,
    pharm: PharmacologyManager,
    h_deg: float,
    w_deg: float,
    *,
    with_bg: bool = False,
    ptx_uM: float = 0.0,
    dur_ms: int = 100,
) -> dict[str, float]:
    lc11 = eng.resolve_indices("LC11")
    lc15 = eng.resolve_indices("LC15")
    lc18 = eng.resolve_indices("LC18")

    eng.reset_state(seed=42)
    vp.reset()
    pharm.washout(engine=eng)
    if ptx_uM > 0.0:
        pharm.apply_drug("picrotoxin", concentration_uM=ptx_uM, engine=eng)

    bg = np.full((_H, _W, 3), 200, dtype=np.uint8)
    for _ in range(25):
        vp.step_1ms(eng, vision=bg, return_metrics=False)
        eng.step_1ms()

    sp11 = 0
    sp15 = 0
    sp18 = 0
    for t in range(dur_ms):
        if with_bg:
            ph = 90.0 * (t / 1000.0)
            bpat = np.where(np.sin(2.0 * math.pi * (_XS_DEG - ph) / 30.0) >= 0.0, 225, 30).astype(np.uint8)
            fr = np.broadcast_to(bpat[:, :, None], (_H, _W, 3)).copy()
        else:
            fr = bg.copy()
        shift_deg = -20.0 + 90.0 * (t / 1000.0)
        for cx_base in (-45.0, +45.0):
            m = (np.abs(_XS_DEG - (cx_base + shift_deg)) <= 0.5 * w_deg) & (np.abs(_YS_DEG) <= 0.5 * h_deg)
            fr[m] = 0
        vp.step_1ms(eng, vision=fr, return_metrics=False)
        sp = eng.step_1ms()
        sp11 += int(sp[lc11].sum().item())
        sp15 += int(sp[lc15].sum().item())
        sp18 += int(sp[lc18].sum().item())

    return {"sp_lc11": float(sp11), "sp_lc15": float(sp15), "sp_lc18": float(sp18)}


# ---------------------------------------------------------------------------
# B23a: LPi GluCla Opponent Subtraction, T4 Revival, Flicker & 250 uM PTX
# ---------------------------------------------------------------------------
def test_b23a_lpi_glucl_opponency_t4_revival_flicker_and_ptx(
    lite_ctx: tuple[MaleCNSEngine, CompoundEyeVisionPort, PharmacologyManager, tuple[float, float, float]],
) -> None:
    eng, vp, pharm, v_rest = lite_ctx

    # 1. Strict dark equilibrium calibration (zero dark tonic leak into LPTCs/VPNs)
    eng.reset_state(seed=42)
    vp.reset()
    pharm.washout(engine=eng)
    assert vp.v_lpi.shape == (2, 4, N_HEX_COLS)
    assert float(vp.v_lpi.min().item()) == pytest.approx(-54.0, abs=1e-4)
    assert float(vp.v_lpi.max().item()) == pytest.approx(-54.0, abs=1e-4)
    assert float(vp.r_lpi_eq.abs().max().item()) == pytest.approx(0.0, abs=1e-6)
    for _ in range(10):
        vp.step_1ms(eng, vision=None, return_metrics=False)
    assert float(eng._ext_g_glucl.abs().max().item()) == 0.0
    assert float(eng._ext_ge.abs().max().item()) < 1e-4
    assert float(eng._ext_gi.abs().max().item()) < 1e-4

    # 2. T4 ON-motion revival with strong PD/ND selectivity alongside T5
    vp.reset()
    gray = np.full((_H, _W, 3), 128, dtype=np.uint8)
    for _ in range(25):
        l6, c6 = vp._parse_and_sample_vision(gray)
        vp._step_optic_lobe_1ms(vp._step_photoreceptors_1ms(l6, c6, stochastic=False))
    dr_t4_r_a: list[float] = []
    dr_t4_r_b: list[float] = []
    for t in range(120):
        l6, c6 = vp._parse_and_sample_vision(_make_grating_frame("ccw", t, vel_deg_s=120.0))
        r_out = vp._step_optic_lobe_1ms(vp._step_photoreceptors_1ms(l6, c6, stochastic=False))
        if t >= 60:
            dr = torch.relu(r_out - vp.r_out_eq.view(1, 1, -1) - vp.cfg.vpn_deadband)
            dr_t4_r_a.append(float(dr[1, :, 6].mean().item()))
            dr_t4_r_b.append(float(dr[1, :, 7].mean().item()))
    t4_pd = float(np.mean(dr_t4_r_a))
    t4_nd = float(np.mean(dr_t4_r_b))
    assert t4_pd > 0.025, f"Revived T4 ON-motion PD must be > 0.025, got {t4_pd:.4f}"
    assert t4_pd > 5.0 * max(t4_nd, 1e-4), f"T4 ON-motion must be direction-selective ({t4_pd:.4f} vs {t4_nd:.4f})"

    # 3. Live LPi GluCla opponency on HS & VS + 3 Hz flicker rejection + dual-affinity PTX
    wt_ccw = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=120.0)
    wt_flk = _run_grating_trial(eng, vp, pharm, "flicker", v_base=v_rest, vel_deg_s=120.0)
    wt_vdn = _run_grating_trial(eng, vp, pharm, "v_down", v_base=v_rest, vel_deg_s=120.0)
    wt_vup = _run_grating_trial(eng, vp, pharm, "v_up", v_base=v_rest, vel_deg_s=120.0)
    ptx10_ccw = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=120.0, ptx_uM=10.0)
    ptx250_ccw = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=120.0, ptx_uM=250.0)
    ptx250_flk = _run_grating_trial(eng, vp, pharm, "flicker", v_base=v_rest, vel_deg_s=120.0, ptx_uM=250.0)

    # LPTC inhibition routed strictly to g_glucl_nS (g_inh_nS == 0 without efference copy)
    assert wt_ccw["ext_gi_lptc_max"] == 0.0, f"LPTC opponent inhibition must not use g_inh_nS, got {wt_ccw['ext_gi_lptc_max']}"
    assert wt_ccw["ext_glucl_hs_l"] > 0.10, f"Expected active LPi GluCla drive on ND HS_L, got {wt_ccw['ext_glucl_hs_l']}"

    pd_hs = wt_ccw["dv_hs_r"]
    nd_hs = wt_ccw["dv_hs_l"]
    dsi_hs = (pd_hs - nd_hs) / (abs(pd_hs) + abs(nd_hs) + 1e-6)
    dsi_vs = (wt_vdn["dv_vs"] - wt_vup["dv_vs"]) / (abs(wt_vdn["dv_vs"]) + abs(wt_vup["dv_vs"]) + 1e-6)
    flk_mean = 0.5 * (wt_flk["dv_hs_l"] + wt_flk["dv_hs_r"])
    flk_supp = 1.0 - max(0.0, flk_mean) / max(pd_hs, 1e-6)

    dsi_ptx10 = (ptx10_ccw["dv_hs_r"] - ptx10_ccw["dv_hs_l"]) / (
        abs(ptx10_ccw["dv_hs_r"]) + abs(ptx10_ccw["dv_hs_l"]) + 1e-6
    )
    dsi_ptx250 = (ptx250_ccw["dv_hs_r"] - ptx250_ccw["dv_hs_l"]) / (
        abs(ptx250_ccw["dv_hs_r"]) + abs(ptx250_ccw["dv_hs_l"]) + 1e-6
    )
    flk_ptx250 = 0.5 * (ptx250_flk["dv_hs_l"] + ptx250_flk["dv_hs_r"])

    assert 5.0 <= pd_hs <= 18.0, f"HS PD depolarization out of physiological band: {pd_hs:+.2f} mV"
    assert nd_hs < -2.0, f"HS ND must hyperpolarize < -2.0 mV via LPi GluCla, got {nd_hs:+.2f} mV"
    assert dsi_hs >= 0.80, f"HS DSI must be >= 0.80, got {dsi_hs:.3f}"
    assert wt_vdn["dv_vs"] >= 6.0 and wt_vup["dv_vs"] < -2.0 and dsi_vs >= 0.80, (
        f"VS opponency failed: down={wt_vdn['dv_vs']:+.2f}, up={wt_vup['dv_vs']:+.2f}, DSI={dsi_vs:.3f}"
    )
    assert flk_supp >= 0.70, f"3 Hz counterphase flicker suppression must be >= 70%, got {flk_supp * 100:.1f}%"

    # 10 uM PTX spares GluCla opponency while 250 uM PTX abolishes ND hyperpolarization & flicker cancel
    assert ptx10_ccw["dv_hs_l"] < -1.5 and dsi_ptx10 >= 0.75, (
        f"10 uM PTX should spare LPi GluCla opponency: ND={ptx10_ccw['dv_hs_l']:+.2f}, DSI={dsi_ptx10:.3f}"
    )
    assert ptx250_ccw["dv_hs_l"] > 2.0, (
        f"250 uM PTX must abolish ND hyperpolarization (> +2.0 mV), got {ptx250_ccw['dv_hs_l']:+.2f} mV"
    )
    assert dsi_ptx250 < dsi_hs - 0.30, (
        f"250 uM PTX must collapse DSI by > 0.30: WT={dsi_hs:.3f} -> PTX={dsi_ptx250:.3f}"
    )
    assert flk_ptx250 > flk_mean + 5.0, (
        f"250 uM PTX must abolish flicker cancellation: WT={flk_mean:+.2f} -> PTX={flk_ptx250:+.2f} mV"
    )


# ---------------------------------------------------------------------------
# B23b: LC11 Small-Object Bandpass, Rdl Oriented Surround & 10 uM PTX
# ---------------------------------------------------------------------------
def test_b23b_lc11_bandpass_rdl_surround_ptx10_and_lc15_lc18_dissociation(
    lite_ctx: tuple[MaleCNSEngine, CompoundEyeVisionPort, PharmacologyManager, tuple[float, float, float]],
) -> None:
    eng, vp, pharm, _ = lite_ctx

    spot_sizes = (4, 8, 10, 12, 15, 25)
    spot_res = {sz: _run_lc11_target_trial(eng, vp, pharm, float(sz), float(sz)) for sz in spot_sizes}
    bar45 = _run_lc11_target_trial(eng, vp, pharm, 45.0, 10.0)
    bar90_wt = _run_lc11_target_trial(eng, vp, pharm, 90.0, 10.0)
    spot10_bg = _run_lc11_target_trial(eng, vp, pharm, 10.0, 10.0, with_bg=True)
    bar90_ptx10 = _run_lc11_target_trial(eng, vp, pharm, 90.0, 10.0, ptx_uM=10.0)

    lc11_spots = {sz: spot_res[sz]["sp_lc11"] for sz in spot_sizes}
    peak_deg = max(spot_sizes, key=lambda sz: lc11_spots[sz])
    peak_sp = lc11_spots[peak_deg]
    bar45_supp = 1.0 - (bar45["sp_lc11"] / max(peak_sp, 1.0))
    bg_supp = 1.0 - (spot10_bg["sp_lc11"] / max(spot_res[10]["sp_lc11"], 1.0))

    assert 8 <= peak_deg <= 15, f"LC11 size peak must lie in [8, 15] deg, got {peak_deg} deg ({lc11_spots})"
    assert peak_sp >= 60.0, f"LC11 peak response too weak: {peak_sp} spikes"
    assert lc11_spots[25] < 0.60 * peak_sp, f"LC11 must roll off on 25 deg object ({lc11_spots[25]} vs {peak_sp})"
    assert bar45_supp >= 0.60, f"LC11 45x10 bar suppression must be >= 60%, got {bar45_supp * 100:.1f}%"
    assert bg_supp >= 0.50, (
        f"LC11 moving background suppression must be >= 50%, got {bg_supp * 100:.1f}% "
        f"(bg={spot10_bg['sp_lc11']} vs uniform={spot_res[10]['sp_lc11']})"
    )
    assert bar90_ptx10["sp_lc11"] >= 3.0 * max(bar90_wt["sp_lc11"], 5.0), (
        f"10 uM PTX must unmask LC11 bar firing >= 3x: WT={bar90_wt['sp_lc11']} -> PTX10={bar90_ptx10['sp_lc11']}"
    )

    # Functional dissociation from LC18 (tiny 4 deg spot) & LC15 (tall 90x10 vertical bar)
    assert spot_res[4]["sp_lc18"] >= 30.0 and spot_res[4]["sp_lc11"] <= 5.0, (
        f"LC18/LC11 dissociation failed on 4 deg spot: LC18={spot_res[4]['sp_lc18']}, LC11={spot_res[4]['sp_lc11']}"
    )
    assert bar90_wt["sp_lc15"] >= 80.0 and bar90_wt["sp_lc11"] <= 0.20 * peak_sp and bar90_wt["sp_lc15"] >= 5.0 * max(bar90_wt["sp_lc11"], 1.0), (
        f"LC15/LC11 dissociation failed on 90x10 bar: LC15={bar90_wt['sp_lc15']}, LC11={bar90_wt['sp_lc11']} (peak={peak_sp})"
    )


# ---------------------------------------------------------------------------
# B23c: Binocular HS/VS Yaw vs Thrust Flow & H1/VS Efference Vectors
# ---------------------------------------------------------------------------
def test_b23c_binocular_hs_vs_flow_decomposition_and_h1_vs_vectors(
    lite_ctx: tuple[MaleCNSEngine, CompoundEyeVisionPort, PharmacologyManager, tuple[float, float, float]],
) -> None:
    eng, vp, pharm, v_rest = lite_ctx

    # 1. Verify H1 B->F sign fix & digitless MaleCNS VS anterior-pitch to lateral-roll gradient
    ec_idx = vp._lptc_ec_idx.detach().cpu().numpy()
    ec_pvec = vp._lptc_ec_pvec.detach().cpu().numpy()
    h1_r = [k for k, g in enumerate(ec_idx) if eng.cell_types[int(g)] == "H1" and eng.sides[int(g)] == "R"]
    h1_l = [k for k, g in enumerate(ec_idx) if eng.cell_types[int(g)] == "H1" and eng.sides[int(g)] == "L"]
    h2_r = [k for k, g in enumerate(ec_idx) if eng.cell_types[int(g)] == "H2" and eng.sides[int(g)] == "R"]
    hs_r_ec = [k for k, g in enumerate(ec_idx) if eng.cell_types[int(g)] == "HSN" and eng.sides[int(g)] == "R"]
    assert h1_r and h1_l and h2_r and hs_r_ec
    assert ec_pvec[h1_r[0], 2] == pytest.approx(-1.0, abs=1e-5)
    assert ec_pvec[h1_l[0], 2] == pytest.approx(+1.0, abs=1e-5)
    assert ec_pvec[h1_r[0], 2] == pytest.approx(ec_pvec[h2_r[0], 2], abs=1e-5)
    assert ec_pvec[h1_r[0], 2] == pytest.approx(-ec_pvec[hs_r_ec[0], 2], abs=1e-5)

    vs_ec_pos = [k for k, g in enumerate(ec_idx) if eng.cell_types[int(g)] == "VS"]
    assert len(vs_ec_pos) >= 16
    vs_px = ec_pvec[vs_ec_pos, 0]
    vs_py = ec_pvec[vs_ec_pos, 1]
    assert float(np.std(vs_py)) > 0.35, f"Digitless VS cells must span pitch-roll gradient, std(p_y)={np.std(vs_py):.3f}"
    assert float(np.min(vs_py)) < -0.50 and float(np.max(vs_py)) > 0.50, (
        f"Digitless VS cells must span anterior-pitch to posterior-pitch: p_y in [{vs_py.min():.2f}, {vs_py.max():.2f}]"
    )
    assert float(np.max(np.abs(vs_px))) > 0.80, "Digitless VS cells must include lateral roll-tuned cells"

    # 2. Binocular HS/VS yaw vs thrust flow decomposition
    ccw = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=120.0)
    cw = _run_grating_trial(eng, vp, pharm, "cw", v_base=v_rest, vel_deg_s=120.0)
    thr = _run_grating_trial(eng, vp, pharm, "thrust", v_base=v_rest, vel_deg_s=120.0)
    vdn = _run_grating_trial(eng, vp, pharm, "v_down", v_base=v_rest, vel_deg_s=120.0)

    yaw_ratio_ccw = abs(ccw["r_yaw"]) / max(abs(ccw["t_fwd"]), 1e-4)
    yaw_ratio_cw = abs(cw["r_yaw"]) / max(abs(cw["t_fwd"]), 1e-4)
    thr_ratio = abs(thr["t_fwd"]) / max(abs(thr["r_yaw"]), 1e-4)
    vs_yaw_bleed = max(abs(ccw["dv_vs"]), abs(cw["dv_vs"])) / max(abs(vdn["dv_vs"]), 1e-4)

    assert ccw["r_yaw"] >= 5.0, f"CCW yaw R_yaw must be >= +5.0 mV, got {ccw['r_yaw']:+.2f} mV"
    assert cw["r_yaw"] <= -5.0, f"CW yaw R_yaw must be <= -5.0 mV, got {cw['r_yaw']:+.2f} mV"
    assert yaw_ratio_ccw >= 2.5, f"CCW yaw |R_yaw|/|T_fwd| must be >= 2.5x, got {yaw_ratio_ccw:.2f}x"
    assert yaw_ratio_cw >= 2.5, f"CW yaw |R_yaw|/|T_fwd| must be >= 2.5x, got {yaw_ratio_cw:.2f}x"
    assert thr["t_fwd"] >= 5.0 and thr_ratio >= 5.0, (
        f"Thrust T_fwd must be >= +5.0 mV with |T_fwd|/|R_yaw| >= 5.0x, got T={thr['t_fwd']:+.2f}, ratio={thr_ratio:.2f}x"
    )
    assert vs_yaw_bleed <= 0.30, (
        f"VS must reject horizontal yaw (<= 0.30x of downward PD), got {vs_yaw_bleed:.3f}x "
        f"(ccw={ccw['dv_vs']:+.2f}, cw={cw['dv_vs']:+.2f}, down={vdn['dv_vs']:+.2f})"
    )
    # Optional binocular metrics reported in return_metrics=True have matching signs
    assert ccw["last_hs_yaw_dv_mv"] > 3.0 and cw["last_hs_yaw_dv_mv"] < -3.0 and thr["last_hs_thrust_dv_mv"] > 3.0


# ---------------------------------------------------------------------------
# B23d: Signed Non-Shunting Saccade Efference Copy, Perturbations & .npz Drift
# ---------------------------------------------------------------------------
def test_b23d_saccade_efference_copy_perturbations_and_zero_drift_npz(
    lite_ctx: tuple[MaleCNSEngine, CompoundEyeVisionPort, PharmacologyManager, tuple[float, float, float]],
    tmp_path: Path,
) -> None:
    eng, vp, pharm, v_rest = lite_ctx
    ec_omega = (0.0, 0.0, math.radians(150.0))  # +2.618 rad/s CCW voluntary saccade

    r150_no = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=150.0, ec_omega=None)
    r150_ec = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=150.0, ec_omega=ec_omega)
    r270_no = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=270.0, ec_omega=None)
    r270_ec = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=270.0, ec_omega=ec_omega)
    r30_no = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=30.0, ec_omega=None)
    r30_ec = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=30.0, ec_omega=ec_omega)

    cancel_frac = 1.0 - abs(r150_ec["r_yaw"]) / max(abs(r150_no["r_yaw"]), 1e-6)
    pert_pos_no = r270_no["r_yaw"] - r150_no["r_yaw"]
    pert_pos_ec = r270_ec["r_yaw"] - r150_ec["r_yaw"]
    pert_neg_no = r30_no["r_yaw"] - r150_no["r_yaw"]
    pert_neg_ec = r30_ec["r_yaw"] - r150_ec["r_yaw"]
    pert_pos_ret = pert_pos_ec / max(pert_pos_no, 1e-6)
    pert_neg_ret = pert_neg_ec / min(pert_neg_no, -1e-6)

    assert r150_ec["ec_max_gi_nS"] > 0.0 and r150_ec["ec_max_gi_nS"] <= 1.2, (
        f"Expected mild non-shunting g_inh_ec in (0, 1.2] nS, got {r150_ec['ec_max_gi_nS']:.4f}"
    )
    assert cancel_frac >= 0.70, (
        f"Saccade efference copy must cancel >= 70% of HS yaw reafference, got {cancel_frac * 100:.1f}% "
        f"(noEC={r150_no['r_yaw']:+.2f} -> EC={r150_ec['r_yaw']:+.2f} mV)"
    )
    assert pert_pos_no > 0.5 and pert_neg_no < -2.0
    assert pert_pos_ret >= 0.65, (
        f"Positive external perturbation retention must be >= 65%, got {pert_pos_ret * 100:.1f}% "
        f"(EC={pert_pos_ec:+.2f} vs noEC={pert_pos_no:+.2f} mV)"
    )
    assert pert_neg_ret >= 0.65, (
        f"Negative external perturbation retention must be >= 65%, got {pert_neg_ret * 100:.1f}% "
        f"(EC={pert_neg_ec:+.2f} vs noEC={pert_neg_no:+.2f} mV)"
    )

    # Additive strictly pickle-free .npz checkpoint round-trip (exact 0.0 drift) + legacy fallback
    eng.reset_state(seed=42)
    vp.reset()
    pharm.washout(engine=eng)
    for t in range(45):
        vp.step_1ms(eng, vision=_make_grating_frame("ccw", t, vel_deg_s=150.0), return_metrics=False)
        eng.step_1ms()
    assert float(torch.max(torch.abs(vp.v_lpi - (-54.0))).item()) > 1.0, "Expected live non-rest v_lpi before save"

    vp_sd = vp.state_dict_numpy()
    eng_sd = eng.state_dict()
    assert "v_lpi" in vp_sd and vp_sd["v_lpi"].shape == (2, 4, N_HEX_COLS) and vp_sd["v_lpi"].dtype == np.float32
    assert "r_lpi_eq" in vp_sd and vp_sd["r_lpi_eq"].shape == (4,) and vp_sd["r_lpi_eq"].dtype == np.float32

    ckpt_vp = tmp_path / "vision_lpi_state.npz"
    np.savez(ckpt_vp, **vp_sd)
    with np.load(ckpt_vp, allow_pickle=False) as z_vp:
        loaded_vp = {k: z_vp[k] for k in z_vp.files}

    # Reference 25 ms continuation without reload
    for t in range(45, 70):
        vp.step_1ms(eng, vision=_make_grating_frame("ccw", t, vel_deg_s=150.0), saccade_omega_ec_rad_s=ec_omega, return_metrics=False)
        eng.step_1ms()
    ref_v_lpi = vp.v_lpi.clone()
    ref_vd = eng.v_dend_mV.clone()

    # Reload into a fresh port + restored engine and continue 25 ms -> exact 0.0 drift!
    vp_reload = CompoundEyeVisionPort(
        device="cpu",
        cfg=VisionConfig(
            vision_arena="panoramic_240",
            fov_deg=_HFOV_DEG,
            stochastic_photons=False,
            enable_microsaccades=False,
        ),
        seed=42,
    )
    vp_reload.load_state_dict_numpy(loaded_vp)
    eng.load_state_dict(eng_sd)
    for t in range(45, 70):
        vp_reload.step_1ms(eng, vision=_make_grating_frame("ccw", t, vel_deg_s=150.0), saccade_omega_ec_rad_s=ec_omega, return_metrics=False)
        eng.step_1ms()

    drift_lpi = float(torch.max(torch.abs(vp_reload.v_lpi - ref_v_lpi)).item())
    drift_vd = float(torch.max(torch.abs(eng.v_dend_mV - ref_vd)).item())
    assert max(drift_lpi, drift_vd) == 0.0, f"Expected exact 0.0 checkpoint drift, got lpi={drift_lpi}, vd={drift_vd}"

    # Legacy v1.4.0 checkpoint compatibility (missing v_lpi & r_lpi_eq -> clean dark-equilibrium fallback)
    legacy_dict = {k: v for k, v in loaded_vp.items() if k not in ("v_lpi", "r_lpi_eq")}
    vp_reload.v_lpi.fill_(-30.0)
    vp_reload.r_lpi_eq.fill_(0.5)
    vp_reload.load_state_dict_numpy(legacy_dict)
    assert float(torch.max(torch.abs(vp_reload.v_lpi - (-54.0))).item()) == 0.0
    assert float(torch.max(torch.abs(vp_reload.r_lpi_eq - vp_reload._r_lpi_eq_dark)).item()) == 0.0


def test_b23_lpi_lc11_cpu_overhead_budget(
    lite_ctx: tuple[MaleCNSEngine, CompoundEyeVisionPort, PharmacologyManager, tuple[float, float, float]],
) -> None:
    """Verify the new LPi + LC11 oriented-surround tensor math stays within budget on CPU."""
    eng, vp, _, _ = lite_ctx
    vp._ensure_engine_bindings(eng)
    cache = vp._vpn_cache
    assert cache is not None

    dr_pos_3d = torch.rand((2, N_HEX_COLS, 14), dtype=torch.float32) * 0.15
    r_ctr = torch.rand((2, N_HEX_COLS), dtype=torch.float32) * 0.15
    r_li_surr = torch.rand((2, N_HEX_COLS), dtype=torch.float32) * 0.10
    r_wf_bg = torch.rand((2, 1), dtype=torch.float32) * 0.05
    p_lptc = cache["P_lptc"]
    w_pos_m = cache["W_pos_lptc_mot"]
    w_lpi_m = cache["W_lpi_lptc"]
    p_sub_11 = cache["P_sub_lc11"]
    p_veto_11 = cache["P_veto_lc11"]
    opp_idx = vp._lpi_opp_idx

    # Warmup
    with torch.no_grad():
        for _ in range(25):
            r_lpi = torch.relu((vp.v_lpi + 54.0) / 32.0)
            dr_lpi = torch.relu(r_lpi - vp.r_lpi_eq.view(1, 4, 1))
            dr_lpi_opp = dr_lpi.index_select(1, opp_idx)
            dr_lpi_opp_t = dr_lpi_opp.transpose(1, 2)
            lptc_in = torch.cat(
                [torch.relu(dr_pos_3d[:, :, 6:10] - 1.60 * dr_lpi_opp_t),
                 torch.relu(dr_pos_3d[:, :, 10:14] - 1.60 * dr_lpi_opp_t),
                 torch.relu(dr_lpi - 0.90 * dr_lpi_opp).transpose(1, 2)],
                dim=-1,
            ).reshape(2 * N_HEX_COLS, 12)
            pool12 = p_lptc @ lptc_in
            _ = (w_pos_m * pool12[:, :8]).sum(dim=1)
            _ = (w_lpi_m * pool12[:, 8:12]).sum(dim=1)
            s_vh = r_ctr @ vp._W_li_lc11_vh_t
            s_surr = torch.maximum(s_vh[:, :N_HEX_COLS], s_vh[:, N_HEX_COLS:]) + 0.90 * r_li_surr + 2.40 * r_wf_bg
            r_net = torch.relu(r_ctr - 2.15 * s_surr).reshape(2 * N_HEX_COLS, 1)
            _ = p_sub_11 @ (r_net ** 4)
            _ = torch.mv(p_veto_11, s_surr.reshape(-1))

        n_iters = 500
        t0 = time.perf_counter()
        for _ in range(n_iters):
            r_lpi = torch.relu((vp.v_lpi + 54.0) / 32.0)
            dr_lpi = torch.relu(r_lpi - vp.r_lpi_eq.view(1, 4, 1))
            dr_lpi_opp = dr_lpi.index_select(1, opp_idx)
            dr_lpi_opp_t = dr_lpi_opp.transpose(1, 2)
            lptc_in = torch.cat(
                [torch.relu(dr_pos_3d[:, :, 6:10] - 1.60 * dr_lpi_opp_t),
                 torch.relu(dr_pos_3d[:, :, 10:14] - 1.60 * dr_lpi_opp_t),
                 torch.relu(dr_lpi - 0.90 * dr_lpi_opp).transpose(1, 2)],
                dim=-1,
            ).reshape(2 * N_HEX_COLS, 12)
            pool12 = p_lptc @ lptc_in
            _ = (w_pos_m * pool12[:, :8]).sum(dim=1)
            _ = (w_lpi_m * pool12[:, 8:12]).sum(dim=1)
            s_vh = r_ctr @ vp._W_li_lc11_vh_t
            s_surr = torch.maximum(s_vh[:, :N_HEX_COLS], s_vh[:, N_HEX_COLS:]) + 0.90 * r_li_surr + 2.40 * r_wf_bg
            r_net = torch.relu(r_ctr - 2.15 * s_surr).reshape(2 * N_HEX_COLS, 1)
            _ = p_sub_11 @ (r_net ** 4)
            _ = torch.mv(p_veto_11, s_surr.reshape(-1))
        ms_per_step = ((time.perf_counter() - t0) * 1000.0) / n_iters

    assert ms_per_step < 1.50, f"Incremental LPi+LC11 math unexpectedly slow: {ms_per_step:.4f} ms/step"
