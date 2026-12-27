"""Quantitative *In Vivo* Wet-Lab Validation Scorecard for FlyNet v1.5.0 (Benchmarks B21-B24).

Evaluates FlyNet v1.5.0 (`preset="lite_6k"`, `device="cpu"`, `seed=42`) directly against
published *Drosophila melanogaster* *in vivo* numerical tolerance bands across 4 new
whole-organism neuroethology domains (16 quantitative sub-metrics), complementing B1-B10
in `tests/test_r3_invivo_validation.py` (44 sub-metrics) and B11-B20 in
`tests/test_r4_invivo_validation.py` (40 sub-metrics) for a unified 24-benchmark,
100-sub-metric scorecard:

  - **B21**: Mechanosensory Bristles, Campaniform Sensilla Load Feedback & Grooming Hierarchy
             (Vandervorst & Ghysen 1980; Corfas & Dudai 1989; Zill 2004; Seeds *eLife* 2014;
              Hampel 2015, 2020; Dallmann *Proc. R. Soc. B* 2017)
  - **B22**: Central Complex `PFL3`/`PFL2` Goal Steering, `PFNd/v -> hDeltaB` Velocity & Sucrose Homing
             (Kim & Dickinson 2017; Stone 2017; Lu *Nature* 2022; Lyu *Nature* 2022;
              Mussells Pires *Nature* 2024; Westeinde *Nature* 2024)
  - **B23**: `LPi` `GluCla` Motion Opponency, `LC11` Small-Object Tuning, Binocular Flow & Efference Copy
             (Krapp & Hengstenberg 1996; Schnell 2010; Kim *Science* 2015; Mauss *Cell* 2015;
              Keleş & Frye 2017; Tanaka & Clark 2020; Fenk 2021)
  - **B24**: Mushroom Body `MVP2` Conflict Gating, `FBN` Rescorla-Wagner `RPE` & Starvation Triage
             (Plaçais & Preat *Science* 2013; Perisse *Neuron* 2016; Felsenberg *Cell* 2018;
              Sayin *Neuron* 2019; Eschbach *Nat. Neurosci.* 2020; Siju 2020;
              Bennett *Nat. Commun.* 2021; Chouhan *Nature* 2021; Springer & Nawrot 2021)

Usage:
  - Standard regression run (never modifies `docs/VALIDATION.md`):
      `pytest tests/test_r5_invivo_validation.py -v`
  - Full 24-benchmark regression run:
      `pytest tests/test_r3_invivo_validation.py tests/test_r4_invivo_validation.py tests/test_r5_invivo_validation.py -v`
  - Run all 24 benchmarks (B1-B24) and regenerate unified `docs/VALIDATION.md`:
      `python tests/test_r5_invivo_validation.py --write-docs`
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Callable

import numpy as np
import pytest
import torch

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_r3_invivo_validation import (
    DEVICE,
    PRESET,
    SEED,
    ScorecardCollector,
    _detach_dendrites,
    _make_base_engine,
)

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import MushroomBody5Zone
from flynet.core.pan_cns_plasticity import PanCNSPlasticity
from flynet.inputs.pharmacology import PharmacologyManager
from flynet.inputs.vision import CompoundEyeVisionPort, N_HEX_COLS, VisionConfig
from flynet.inputs.world_and_rl import BRISTLE_SITES_10, WorldAndNaturalRLPort
from flynet.outputs.dn_direct import DirectDNNeuralInterfacePort
from flynet.outputs.mujoco_body import LEG_NAMES_6, MuJoCoFlyBodyPort
from flynet.outputs.vnc_motor import HeadlessVNCMotorPort
from flynet.worlds.arena_3d import Arena3DConfig, FlyArena3D, FlyPose3D


# ---------------------------------------------------------------------------
# Shared Helpers & Module Fixtures
# ---------------------------------------------------------------------------

_CONTAMINANT_CS_PREFIXES = (
    "SApp01",
    "SApp02",
    "SApp03",
    "SApp05",
    "SApp06",
    "SApp07",
    "SApp08",
    "SApp15",
    "SNpp20",
    "SNpp24",
    "SNpp34",
)

_VIS_H = 64
_VIS_W = 128
_VIS_HFOV_DEG = 240.0
_VIS_VFOV_DEG = 156.5
_VIS_XS_DEG = np.linspace(-0.5 * _VIS_HFOV_DEG, 0.5 * _VIS_HFOV_DEG, _VIS_W, dtype=np.float32)[None, :]
_VIS_YS_DEG = np.linspace(0.5 * _VIS_VFOV_DEG, -0.5 * _VIS_VFOV_DEG, _VIS_H, dtype=np.float32)[:, None]


def _ang_err_deg(a_rad: float, b_rad: float) -> float:
    return abs(math.degrees(math.atan2(math.sin(a_rad - b_rad), math.cos(a_rad - b_rad))))


def _r2_against_sin(angles_deg: list[int], values: list[float]) -> tuple[float, float]:
    x = np.sin(np.radians(angles_deg))
    y = np.asarray(values, dtype=np.float64)
    slope = float(np.dot(x, y) / max(float(np.dot(x, x)), 1e-12))
    ss_res = float(np.sum((y - slope * x) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12), slope


def _make_grating_frame(kind: str, t_ms: int, vel_deg_s: float = 120.0, wl_deg: float = 60.0) -> np.ndarray:
    ph = vel_deg_s * (t_ms / 1000.0)
    if kind == "ccw":
        pat = np.where(np.sin(2.0 * math.pi * (_VIS_XS_DEG - ph) / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "cw":
        pat = np.where(np.sin(2.0 * math.pi * (_VIS_XS_DEG + ph) / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "thrust":
        pat = np.where(np.sin(2.0 * math.pi * (np.abs(_VIS_XS_DEG) - ph) / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "v_down":
        pat = np.where(np.sin(2.0 * math.pi * (_VIS_YS_DEG + ph) / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "v_up":
        pat = np.where(np.sin(2.0 * math.pi * (_VIS_YS_DEG - ph) / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "flicker":
        sgn = 1.0 if math.cos(2.0 * math.pi * 3.0 * (t_ms / 1000.0)) >= 0.0 else -1.0
        pat = np.where(sgn * np.sin(2.0 * math.pi * _VIS_XS_DEG / wl_deg) >= 0.0, 255, 0).astype(np.uint8)
    elif kind == "gray":
        return np.full((_VIS_H, _VIS_W, 3), 128, dtype=np.uint8)
    else:
        raise ValueError(f"Unknown grating kind: {kind}")
    return np.broadcast_to(pat[:, :, None], (_VIS_H, _VIS_W, 3)).copy()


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

    eng.reset_state(seed=SEED)
    vp.reset()
    pharm.washout(engine=eng)
    if ptx_uM > 0.0:
        pharm.apply_drug("picrotoxin", concentration_uM=ptx_uM, engine=eng)

    gray = np.full((_VIS_H, _VIS_W, 3), 128, dtype=np.uint8)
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

    eng.reset_state(seed=SEED)
    vp.reset()
    pharm.washout(engine=eng)
    if ptx_uM > 0.0:
        pharm.apply_drug("picrotoxin", concentration_uM=ptx_uM, engine=eng)

    bg = np.full((_VIS_H, _VIS_W, 3), 200, dtype=np.uint8)
    for _ in range(25):
        vp.step_1ms(eng, vision=bg, return_metrics=False)
        eng.step_1ms()

    sp11 = 0
    sp15 = 0
    sp18 = 0
    for t in range(dur_ms):
        if with_bg:
            ph = 90.0 * (t / 1000.0)
            bpat = np.where(np.sin(2.0 * math.pi * (_VIS_XS_DEG - ph) / 30.0) >= 0.0, 225, 30).astype(np.uint8)
            fr = np.broadcast_to(bpat[:, :, None], (_VIS_H, _VIS_W, 3)).copy()
        else:
            fr = bg.copy()
        shift_deg = -20.0 + 90.0 * (t / 1000.0)
        for cx_base in (-45.0, +45.0):
            m = (np.abs(_VIS_XS_DEG - (cx_base + shift_deg)) <= 0.5 * w_deg) & (np.abs(_VIS_YS_DEG) <= 0.5 * h_deg)
            fr[m] = 0
        vp.step_1ms(eng, vision=fr, return_metrics=False)
        sp = eng.step_1ms()
        sp11 += int(sp[lc11].sum().item())
        sp15 += int(sp[lc15].sum().item())
        sp18 += int(sp[lc18].sum().item())

    return {"sp_lc11": float(sp11), "sp_lc15": float(sp15), "sp_lc18": float(sp18)}


@pytest.fixture(scope="module")
def shared_engine() -> MaleCNSEngine:
    return _make_base_engine()


@pytest.fixture(scope="module")
def scorecard() -> ScorecardCollector:
    return ScorecardCollector()


# ---------------------------------------------------------------------------
# B21: Mechanosensory Bristles, Campaniform Sensilla Load & Grooming Hierarchy
# ---------------------------------------------------------------------------


def test_b21_mechanosensory_cs_load_and_grooming_hierarchy(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
    tmp_path: Path,
) -> None:
    """B21: 5-zone grooming hierarchy, leg CS load coding, Dallmann unloading, aimed bristle scratch & .npz."""
    t0 = time.perf_counter()
    bid = "B21"
    domain = "Mechanosensory CS Load & Grooming Hierarchy"
    cite = "Corfas & Dudai (1989); Seeds (eLife 2014); Hampel (2015, 2020); Dallmann (2017)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    eng.reset_state(seed=SEED)

    # --- (a) 5-zone suppression hierarchy + nested 6.2 Hz / 0.46 Hz CPG + ant/post DN selectivity ---
    port = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain", enable_cs_feedback=True, seed=SEED)
    vnc = HeadlessVNCMotorPort(engine=eng, enable_cs_feedback=True, seed=SEED)

    audit = port.mass_audit()
    dofs_ok = (audit["total_dofs"] == 57) and (abs(audit["total_fly_mg"] - 0.8200) < 1e-4)
    g_ant = set(port._aux_indices["groom_ant"].tolist())
    g_post = set(port._aux_indices["groom_post"].tolist())
    ant_types = {eng.cell_types[i] for i in g_ant}
    req_ant = ("DNg62", "DNge078", "DNg11", "DNg12_a", "DNg12_c", "DNg12_d", "DNg12_e", "DNg12_h")
    dn_bind_ok = (
        (len(g_ant) == 22)
        and (len(g_post) == 6)
        and g_ant.isdisjoint(g_post)
        and all(r in ant_types for r in req_ant)
    )

    # Zero walking-rate false positives in bound mode
    port.reset()
    mn_pools = eng.get_leg_mn_pools()
    t1_t3_mns = np.unique(
        np.concatenate(
            [
                mn_pools[lg]["Tr_dep"]["all"]
                for lg in ("T1_L", "T1_R", "T3_L", "T3_R")
                if mn_pools[lg]["Tr_dep"]["all"].size > 0
            ]
        )
    )
    n_neu = eng.num_neurons
    for t_ms in range(40):
        sp = np.zeros(n_neu, dtype=np.float32)
        if t_ms % 5 == 0:
            sp[t1_t3_mns] = 1.0
        out_walk = port.step_1ms(sp, inject_proprioception=False)
    walk_fp_ok = (
        int(out_walk.body_pose["groom_active_zone"]) == -1
        and float(np.max(out_walk.body_pose["groom_zone_activity_5"])) < 1e-4
    )

    # Strict 5-zone Seeds (2014) suppression hierarchy & nested fast/slow CPG
    port_ub = MuJoCoFlyBodyPort(mode="mujoco_terrain", seed=SEED)
    port_ub.set_body_dust([0.75, 0.75, 0.75, 0.75, 0.75])
    ft_t1_trace: list[float] = []
    bout_modes: list[str] = []
    max_post_leak = 0.0
    zone0_locked = True
    for t_ms in range(4400):
        port_ub._body_dust_5[:] = [0.75, 0.75, 0.75, 0.75, 0.75]
        out_cpg = port_ub.step_1ms()
        bp = out_cpg.body_pose
        ft_t1_trace.append(float(port_ub.data.qpos[port_ub._ft_q[0]]))
        bout_modes.append(str(bp["groom_bout_mode"]))
        if t_ms >= 80:
            g5 = np.asarray(bp["groom_zone_activity_5"], dtype=np.float64)
            if int(bp["groom_active_zone"]) != 0:
                zone0_locked = False
            max_post_leak = max(max_post_leak, float(np.max(g5[1:])) / max(1e-6, float(g5[0])))

    seg = np.asarray(ft_t1_trace[100:1050], dtype=np.float64)
    seg = seg - np.mean(seg)
    crossings = np.where((seg[:-1] <= 0.0) & (seg[1:] > 0.0))[0]
    stroke_hz = (1.0 / (float(np.mean(np.diff(crossings))) * 0.001)) if len(crossings) >= 2 else 0.0

    sweep_flags = np.array([1 if m == "sweep" else 0 for m in bout_modes[80:]], dtype=np.int32)
    transitions = np.where((sweep_flags[:-1] == 0) & (sweep_flags[1:] == 1))[0]
    bout_hz = (1.0 / (float(np.mean(np.diff(transitions))) * 0.001)) if len(transitions) >= 2 else 0.0

    # Natural 5/5 serial unlock order E(0)->A(1)->Ab(2)->W(3)->T(4) + T2 thorax sweep
    port_ub.reset()
    port_ub.set_body_dust([0.22, 0.22, 0.22, 0.22, 0.22])
    unlock_order: list[int] = []
    t2_thorax_angles: list[float] = []
    thorax_anchors: list[int] = []
    no_premature_clear = True
    prev_dust = port_ub._body_dust_5.copy()
    for _ in range(9000):
        out_s = port_ub.step_1ms()
        bp = out_s.body_pose
        z_act = int(bp["groom_active_zone"])
        if z_act >= 0 and (not unlock_order or unlock_order[-1] != z_act):
            if z_act not in unlock_order:
                unlock_order.append(z_act)
        cur_dust = np.asarray(bp["body_dust_5"], dtype=np.float64)
        if z_act >= 0:
            for z_other in range(5):
                if z_other != z_act and cur_dust[z_other] < prev_dust[z_other] - 1e-12:
                    no_premature_clear = False
        prev_dust = cur_dust
        if z_act == 4:
            t2_thorax_angles.append(float(port_ub.data.qpos[port_ub._ft_q[1]]))
            thorax_anchors.append(int(np.sum(out_s.leg_contacts[[0, 2, 4, 5]])))
        if float(np.max(cur_dust)) < 0.03 and len(unlock_order) == 5:
            break
    t2_exc = (max(t2_thorax_angles) - min(t2_thorax_angles)) if t2_thorax_angles else 0.0
    settled_anc = thorax_anchors[25:]
    t2_ok = (t2_exc > 0.15) and (len(settled_anc) > 15) and (min(settled_anc) >= 3)

    # Live CNS anterior vs posterior DN selectivity
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=SEED)

    def _run_groom_dn(dust5: list[float]) -> tuple[float, float]:
        eng.reset_state(seed=SEED)
        port.reset()
        port.set_body_dust(dust5)
        a_r: list[float] = []
        p_r: list[float] = []
        for k in range(180):
            d5 = port._body_dust_5
            wp.step_1ms(
                eng,
                head_dust=float(d5[0]),
                abdomen_dust=float(d5[2]),
                wing_dust=float(d5[3]),
                thorax_dust=float(d5[4]),
            )
            sp = eng.step_1ms()
            out_p = port.step_1ms(sp, engine=eng, inject_proprioception=True)
            if k >= 80:
                a_r.append(float(out_p.body_pose["groom_ant_rate_hz"]))
                p_r.append(float(out_p.body_pose["groom_post_rate_hz"]))
        return float(np.mean(a_r)), float(np.mean(p_r))

    ant_p1, post_p1 = _run_groom_dn([0.75, 0.75, 0.75, 0.75, 0.75])
    ant_p2, post_p2 = _run_groom_dn([0.0, 0.0, 0.75, 0.75, 0.75])
    ant_sel = ant_p1 / max(0.5, post_p1)
    post_sel = post_p2 / max(0.5, ant_p2)

    p_b21a = (
        dofs_ok
        and dn_bind_ok
        and walk_fp_ok
        and zone0_locked
        and no_premature_clear
        and (max_post_leak < 0.15)
        and (5.0 <= stroke_hz <= 7.5)
        and (0.30 <= bout_hz <= 0.65)
        and (unlock_order == [0, 1, 2, 3, 4])
        and t2_ok
        and (ant_p1 > 15.0)
        and (ant_sel >= 3.0)
        and (post_p2 > 15.0)
        and (post_sel >= 3.0)
    )
    scorecard.record(
        bid,
        domain,
        "5-zone grooming hierarchy, nested CPG & ant/post DN selectivity",
        "Seeds (eLife 2014); Hampel (2015, 2020)",
        "Serial E>A>Ab>W>T; ~6.2/0.46 Hz CPG; ant/post DNs",
        "order=5/5, leak<0.15x, [5.0,7.5]/[0.30,0.65] Hz, DN>=3.0x",
        f"order={unlock_order}, leak={max_post_leak:.3f}x, CPG={stroke_hz:.2f}/{bout_hz:.2f} Hz, DN={ant_sel:.1f}x/{post_sel:.1f}x",
        p_b21a,
    )

    # --- (b) Pure leg CS load coding + Tr_dep boost + loaded Tr_lev suppression ---
    cs_contam = 0
    total_cs_mj = 0
    total_cs_vnc = 0
    for p_obj in (port, vnc):
        cnt = 0
        for leg_i in range(6):
            cs_idx = p_obj._leg_cs_idx_per_leg[leg_i]
            cnt += int(cs_idx.size)
            for nid in cs_idx:
                ct = eng.cell_types[int(nid)]
                for tok in (t.strip() for t in ct.split(",") if t.strip()):
                    if any(tok.startswith(pref) for pref in _CONTAMINANT_CS_PREFIXES):
                        cs_contam += 1
        if p_obj is port:
            total_cs_mj = cnt
        else:
            total_cs_vnc = cnt

    port.reset()
    tripod_a = [0, 3, 4]
    tripod_b = [1, 2, 5]
    lev_b = np.zeros(6, dtype=np.float64)
    lev_b[tripod_b] = 2.0
    for _ in range(40):
        out_tri = port.step_1ms(mn_spikes={"Tr_lev": lev_b}, inject_proprioception=False)
    tripod_force = float(np.mean(port.ground_forces_uN[tripod_a]))
    tripod_cs_hz = float(np.mean(port.receptor_rates_hz_6x10[tripod_a, 7]))
    air_cs_hz = float(np.mean(port.receptor_rates_hz_6x10[tripod_b, 7]))

    eng.reset_state(seed=SEED)
    g_tri = float(np.mean(port.g_mech_6x10[tripod_a, 7]))
    t1l_cs = port._leg_cs_idx_per_leg[0]
    sp_tri = 0
    for _ in range(200):
        eng.add_external_conductance(t1l_cs, g_exc_nS=g_tri)
        sp_tri += int(eng.step_1ms().numpy()[t1l_cs].sum())
    hz_tri_cns = sp_tri / (len(t1l_cs) * 0.2)

    def _measure_loaded_torque(cs_enabled: bool, pool_name: str) -> float:
        p = MuJoCoFlyBodyPort(mode="mujoco_terrain", enable_cs_feedback=cs_enabled, seed=SEED)
        p.reset()
        for _ in range(35):
            p.step_1ms(mn_spikes={"Tr_lev": lev_b}, inject_proprioception=False)
        cmd: dict[str, np.ndarray] = {"Tr_lev": lev_b.copy()}
        if pool_name == "Tr_dep":
            dep_a = np.zeros(6, dtype=np.float64)
            dep_a[tripod_a] = 1.5
            cmd["Tr_dep"] = dep_a
        else:
            cmd["Tr_lev"][tripod_a] = 1.5
        for _ in range(12):
            p.step_1ms(mn_spikes=cmd, inject_proprioception=False)
        col = 0 if pool_name == "Tr_dep" else 1
        return float(np.mean(p.muscle_torque_uNmm[tripod_a, col]))

    dep_on = _measure_loaded_torque(True, "Tr_dep")
    dep_off = _measure_loaded_torque(False, "Tr_dep")
    dep_boost_pct = 100.0 * (dep_on - dep_off) / max(1e-9, dep_off)

    lev_on = _measure_loaded_torque(True, "Tr_lev")
    lev_off = _measure_loaded_torque(False, "Tr_lev")
    lev_supp_pct = 100.0 * (1.0 - lev_on / max(1e-9, lev_off))

    p_b21b = (
        (cs_contam == 0)
        and (total_cs_mj == 24)
        and (total_cs_vnc == 24)
        and (tripod_force > 2.0)
        and (35.0 <= tripod_cs_hz <= 130.0)
        and (35.0 <= hz_tri_cns <= 130.0)
        and (air_cs_hz < 5.0)
        and (float(np.mean(out_tri.body_pose["cs_tr_strain_6"][tripod_a])) > 0.35)
        and (18.0 <= dep_boost_pct <= 45.0)
        and (lev_supp_pct >= 70.0)
    )
    scorecard.record(
        bid,
        domain,
        "Pure leg CS stance load coding, Tr_dep boost & Tr_lev suppression",
        "Zill et al. (2004); Dallmann et al. (2017)",
        "40-120 Hz stance / ~0 Hz swing; +Tr_dep & Tr_lev block",
        "24 CS (0 contam), [35,130]/<5 Hz, dep [+18,+45]%, lev>=70%",
        f"24 CS (0 contam), stance={tripod_cs_hz:.1f} (CNS {hz_tri_cns:.1f})/air={air_cs_hz:.1f} Hz, dep+{dep_boost_pct:.1f}%, lev-{lev_supp_pct:.1f}%",
        p_b21b,
    )

    # --- (c) Dallmann unloading-triggered stance-to-swing [12, 45] ms vs held load & CS ablation ---
    n_steps = 320
    t_unload = 120
    ext_held = np.zeros((n_steps, 6), dtype=np.float64)
    ext_held[:, 0] = 3.5
    ext_unload = np.zeros((n_steps, 6), dtype=np.float64)
    ext_unload[:t_unload, 0] = 3.5
    ext_unload[t_unload : t_unload + 8, 0] = np.linspace(3.5, 0.0, 8)

    vnc_intact = HeadlessVNCMotorPort(engine=eng, enable_cs_feedback=True, seed=SEED)
    eng.reset_state(seed=SEED)
    res_held = vnc_intact.assay_neural_continuum_gait(
        eng, speed_drive=0.50, duration_ms=n_steps, cs_load_feedback=True, external_load_uN=ext_held
    )
    eng.reset_state(seed=SEED)
    res_unload = vnc_intact.assay_neural_continuum_gait(
        eng, speed_drive=0.50, duration_ms=n_steps, cs_load_feedback=True, external_load_uN=ext_unload
    )
    vnc_ablated = HeadlessVNCMotorPort(engine=eng, enable_cs_feedback=False, seed=SEED)
    eng.reset_state(seed=SEED)
    res_ablated = vnc_ablated.assay_neural_continuum_gait(
        eng, speed_drive=0.50, duration_ms=n_steps, cs_load_feedback=True, external_load_uN=ext_held
    )

    post_onsets = [t for t in res_unload["swing_onset_ms_per_leg"][0] if t >= t_unload]
    latency_ms = (post_onsets[0] - t_unload) if post_onsets else -1
    ti_peak = float(res_unload["cs_ti_unload_peak"][0])
    st_held = float(res_held["mean_stance_duration_ms"][0])
    st_unload = float(res_unload["mean_stance_duration_ms"][0])
    st_red_pct = 100.0 * (st_held - st_unload) / max(1e-6, st_held)
    prem_intact = int(res_held["loaded_premature_liftoffs"])
    prem_ablated = int(res_ablated["loaded_premature_liftoffs"])

    # Verify MuJoCo rapid unloading tiCS burst & swing-release gate
    mj_ul = MuJoCoFlyBodyPort(mode="mujoco_terrain", enable_cs_feedback=True, seed=SEED)
    mj_ul.reset()
    for _ in range(30):
        mj_ul.step_1ms(mn_spikes={"Tr_lev": lev_b}, inject_proprioception=False)
    peak_u_ul = 0.0
    peak_rel = 0.0
    for step_u in range(20):
        if step_u < 6:
            mj_ul.data.qvel[2] = 6.0
        out_u = mj_ul.step_1ms(inject_proprioception=False)
        peak_u_ul = max(peak_u_ul, float(out_u.body_pose["cs_ti_unload_6"][0]))
        peak_rel = max(peak_rel, float(mj_ul._cs_swing_release_6[0]))

    p_b21c = (
        (12 <= latency_ms <= 45)
        and (ti_peak > 0.35)
        and (st_red_pct >= 25.0)
        and (prem_intact == 0)
        and (prem_ablated >= 3)
        and (peak_u_ul > 0.30)
        and (peak_rel > 0.25)
    )
    scorecard.record(
        bid,
        domain,
        "Dallmann unloading-triggered stance-to-swing vs held load & CS ablation",
        "Dallmann et al. (Proc. R. Soc. B 2017)",
        "Unloading triggers swing (~20-40 ms); CS prevents loaded lift",
        "lat [12,45] ms, stance drop>=25%, prem intact=0 vs abl>=3",
        f"lat={latency_ms} ms (tiCS={ti_peak:.2f}), stance -{st_red_pct:.1f}% ({st_held:.0f}->{st_unload:.0f} ms), prem={prem_intact} vs {prem_ablated}",
        p_b21c,
    )

    # --- (d) 10-site unilateral bristle aimed scratching T1/T2/T3 + habituation/dishabituation + 0.0-drift .npz ---
    wp.reset()
    wp._ensure_engine_bindings(eng)
    sites_ok = (len(wp._bristle_site_indices) == 10) and all(
        wp._bristle_site_indices[k].size > 0 for k in range(len(BRISTLE_SITES_10))
    )
    for pair_base in (0, 2, 4, 6, 8):
        if not set(wp._bristle_site_indices[pair_base].tolist()).isdisjoint(
            set(wp._bristle_site_indices[pair_base + 1].tolist())
        ):
            sites_ok = False

    eng._ext_ge.zero_()
    wp.step_1ms(eng, head_dust=0.8)
    head_dust_ok = float(eng._ext_ge[wp._bindings["bm_eye_head"]].max().item()) > 4.0

    wp.reset()
    eng._ext_ge.zero_()
    esc_info = wp.step_1ms(eng, bristle_touch={"notum_L": 0.95})
    esc_ok = (esc_info["g_bristle_escape_nS"] == 6.5) and (
        float(eng._ext_ge[wp._bindings["bm_escape_dn"]].max().item()) >= 6.49
    )

    port_sc = MuJoCoFlyBodyPort(mode="mujoco_terrain", seed=SEED)

    def _run_unilateral_touch(site_name: str, target_leg: int, contra_leg: int) -> dict[str, float]:
        wp.reset()
        port_sc.reset()
        q_base = port_sc.data.qpos[port_sc._ft_q].copy()
        q_cx_base = port_sc.data.qpos[port_sc._cxtr_q].copy()
        max_exc = np.zeros(6, dtype=np.float64)
        onset_ms = -1
        min_stance = 6
        for t_ms in range(180):
            touch = {site_name: 0.80} if t_ms < 25 else None
            wp.step_1ms(eng, bristle_touch=touch)
            port_sc.set_bristle_touch(wp.last_bristle_drive_10)
            out_sc = port_sc.step_1ms(inject_proprioception=False)
            exc = np.abs(port_sc.data.qpos[port_sc._ft_q] - q_base) + np.abs(
                port_sc.data.qpos[port_sc._cxtr_q] - q_cx_base
            )
            max_exc = np.maximum(max_exc, exc)
            if onset_ms < 0 and exc[target_leg] > 0.12:
                onset_ms = t_ms
            if t_ms >= 25:
                min_stance = min(min_stance, int(np.sum(out_sc.leg_contacts)))
        other_legs = [i for i in range(6) if i != target_leg]
        return {
            "onset_ms": float(onset_ms),
            "ipsi_contra": float(max_exc[target_leg] / max(1e-4, max_exc[contra_leg])),
            "tgt_other": float(max_exc[target_leg] / max(1e-4, float(np.max(max_exc[other_legs])))),
            "min_stance": float(min_stance),
        }

    aim_res = [
        _run_unilateral_touch("eye_head_L", 0, 2),
        _run_unilateral_touch("notum_L", 1, 3),
        _run_unilateral_touch("wing_margin_L", 4, 5),
    ]
    aim_ok = all(
        (25.0 <= r["onset_ms"] <= 95.0)
        and (r["ipsi_contra"] >= 3.0)
        and (r["tgt_other"] >= 2.5)
        and (r["min_stance"] >= 4.0)
        for r in aim_res
    )
    min_ic = min(r["ipsi_contra"] for r in aim_res)

    # Corfas & Dudai (1989) site-specific habituation (12x notum_L) & heterotypic dishabituation (wing_margin_L)
    wp.reset()
    port_sc.reset()

    def _deliver_pulse(site_name: str, site_idx: int, leg_idx: int) -> tuple[float, float]:
        peak_drv = 0.0
        q_ft0 = float(port_sc.data.qpos[port_sc._ft_q[leg_idx]])
        q_cx0 = float(port_sc.data.qpos[port_sc._cxtr_q[leg_idx]])
        peak_exc = 0.0
        for t_ms in range(120):
            touch = {site_name: 0.75} if t_ms < 25 else None
            wp.step_1ms(eng, bristle_touch=touch)
            peak_drv = max(peak_drv, float(wp.last_bristle_drive_10[site_idx]))
            port_sc.set_bristle_touch(wp.last_bristle_drive_10)
            port_sc.step_1ms(inject_proprioception=False)
            exc = abs(float(port_sc.data.qpos[port_sc._ft_q[leg_idx]]) - q_ft0) + abs(
                float(port_sc.data.qpos[port_sc._cxtr_q[leg_idx]]) - q_cx0
            )
            peak_exc = max(peak_exc, exc)
        return peak_drv, peak_exc

    notum_drvs: list[float] = []
    notum_excs: list[float] = []
    for _ in range(12):
        d_k, e_k = _deliver_pulse("notum_L", 4, 1)
        notum_drvs.append(d_k)
        notum_excs.append(e_k)
    hab_drop_drv = 1.0 - notum_drvs[-1] / notum_drvs[0]
    hab_drop_exc = 1.0 - notum_excs[-1] / notum_excs[0]
    wing_drv, _ = _deliver_pulse("wing_margin_L", 6, 4)
    dishab_drv, dishab_exc = _deliver_pulse("notum_L", 4, 1)
    rec_base_drv = dishab_drv / notum_drvs[0]
    rec_loss_drv = (dishab_drv - notum_drvs[-1]) / max(1e-6, notum_drvs[0] - notum_drvs[-1])
    rec_base_exc = dishab_exc / notum_excs[0]

    # Exact 0.0-drift pickle-free .npz checkpoint roundtrip at prime t = 27 ms
    wA = WorldAndNaturalRLPort(ambient_world_noise=False, seed=SEED)
    wB = WorldAndNaturalRLPort(ambient_world_noise=False, seed=99)
    for t_i in range(27):
        bt = {"notum_L": 0.75} if (t_i % 10) < 4 else ({"wing_margin_L": 0.65} if t_i == 22 else None)
        wA.step_1ms(eng, bristle_touch=bt, head_dust=0.3, abdomen_dust=0.4, thorax_dust=0.5)
    p_wp_npz = tmp_path / "b21_world_t27.npz"
    np.savez(p_wp_npz, **wA.state_dict_numpy())
    with np.load(p_wp_npz, allow_pickle=False) as z_w:
        wB.load_state_dict_numpy({k: z_w[k] for k in z_w.files})
    max_npz_drift = 0.0
    for t_i in range(27, 60):
        bt = {"notum_L": 0.80} if t_i in (30, 31, 45, 46) else None
        rA = wA.step_1ms(eng, bristle_touch=bt, head_dust=0.2, abdomen_dust=0.3, thorax_dust=0.4)
        rB = wB.step_1ms(eng, bristle_touch=bt, head_dust=0.2, abdomen_dust=0.3, thorax_dust=0.4)
        max_npz_drift = max(
            max_npz_drift,
            float(np.max(np.abs(rA["bristle_drive_10"] - rB["bristle_drive_10"]))),
            float(np.max(np.abs(rA["bristle_hab_10"] - rB["bristle_hab_10"]))),
        )

    mA = MuJoCoFlyBodyPort(mode="mujoco_terrain", enable_cs_feedback=True, seed=SEED)
    mB = MuJoCoFlyBodyPort(mode="mujoco_terrain", enable_cs_feedback=False, seed=99)
    for t_i in range(27):
        mA.set_bristle_touch({"notum_L": 0.85} if t_i < 15 else None)
        mA.step_1ms(inject_proprioception=False)
    p_mj_npz = tmp_path / "b21_mujoco_t27.npz"
    np.savez(p_mj_npz, **mA.state_dict_numpy())
    with np.load(p_mj_npz, allow_pickle=False) as z_m:
        mB.load_state_dict_numpy({k: z_m[k] for k in z_m.files})
    for _ in range(27, 65):
        oA = mA.step_1ms(inject_proprioception=False)
        oB = mB.step_1ms(inject_proprioception=False)
        max_npz_drift = max(
            max_npz_drift,
            float(np.max(np.abs(mA.data.qpos - mB.data.qpos))),
            float(np.max(np.abs(mA.data.qvel - mB.data.qvel))),
            float(np.max(np.abs(oA.body_pose["bristle_scratch_leg_6"] - oB.body_pose["bristle_scratch_leg_6"]))),
            float(np.max(np.abs(oA.body_pose["cs_tr_strain_6"] - oB.body_pose["cs_tr_strain_6"]))),
            float(np.max(np.abs(oA.body_pose["cs_ti_unload_6"] - oB.body_pose["cs_ti_unload_6"]))),
        )

    p_b21d = (
        sites_ok
        and head_dust_ok
        and esc_ok
        and aim_ok
        and (hab_drop_drv >= 0.50)
        and (hab_drop_exc >= 0.50)
        and (wing_drv > 0.90 * notum_drvs[0])
        and (rec_base_drv >= 0.70)
        and (rec_loss_drv >= 0.70)
        and (rec_base_exc >= 0.70)
        and (mB.enable_cs_feedback is True)
        and (max_npz_drift == 0.0)
    )
    scorecard.record(
        bid,
        domain,
        "10-site bristle aimed scratching, Corfas-Dudai habituation & .npz drift",
        "Vandervorst & Ghysen (1980); Corfas & Dudai (1989)",
        "Aimed T1/T2/T3 scratch; site habituation & dishabituation",
        "onsets [25,95] ms, i/c>=3x, hab>=50%, dishab>=70%, drift==0.0",
        f"T1/2/3={aim_res[0]['onset_ms']:.0f}/{aim_res[1]['onset_ms']:.0f}/{aim_res[2]['onset_ms']:.0f} ms (min {min_ic:.1f}x), hab -{100*hab_drop_exc:.1f}%, dishab {100*rec_base_exc:.1f}%, drift={max_npz_drift:.1f}",
        p_b21d,
    )

    scorecard.finish_benchmark(
        bid, "test_b21_mechanosensory_cs_load_and_grooming_hierarchy", domain, cite, time.perf_counter() - t0
    )

    assert p_b21a, (
        f"B21a failed: order={unlock_order}, leak={max_post_leak:.3f}, "
        f"CPG={stroke_hz:.2f}/{bout_hz:.2f} Hz, DN={ant_sel:.1f}x/{post_sel:.1f}x"
    )
    assert p_b21b, (
        f"B21b failed: cs={total_cs_mj}/{total_cs_vnc} contam={cs_contam}, "
        f"stance={tripod_cs_hz:.1f}/{hz_tri_cns:.1f} Hz, air={air_cs_hz:.1f}, "
        f"dep=+{dep_boost_pct:.1f}%, lev=-{lev_supp_pct:.1f}%"
    )
    assert p_b21c, (
        f"B21c failed: lat={latency_ms} ms, ti={ti_peak:.2f}, red={st_red_pct:.1f}%, "
        f"prem={prem_intact}/{prem_ablated}, mj=({peak_u_ul:.2f},{peak_rel:.2f})"
    )
    assert p_b21d, (
        f"B21d failed: sites={sites_ok}, aim={aim_ok}, hab={100*hab_drop_exc:.1f}%, "
        f"dishab={100*rec_base_exc:.1f}%, drift={max_npz_drift}"
    )


# ---------------------------------------------------------------------------
# B22: CX Goal Steering (PFL3/PFL2), PFNd/v -> hDeltaB Velocity & Homing
# ---------------------------------------------------------------------------


def test_b22_cx_goal_steering_velocity_and_homing(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
    tmp_path: Path,
) -> None:
    """B22: PFL3->LAL010->DNa02 steering, PFL2 anti-goal brake, PFNd/v->hDeltaB travel & sucrose homing."""
    t0 = time.perf_counter()
    bid = "B22"
    domain = "CX Goal Steering, Velocity & Homing"
    cite = "Kim & Dickinson (2017); Lu & Lyu (Nature 2022); Mussells Pires & Westeinde (Nature 2024)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    eng.reset_state(seed=SEED)
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)
    dn_port = DirectDNNeuralInterfacePort(engine=eng)
    dn_fwd = pan.dn_forward_global_i

    # --- (a) & (b) 12-angle FC2 goal sweep: PFL3 sinusoidal steering & PFL2 anti-goal brake/boost ---
    angles_deg = list(range(-180, 180, 30))
    pfl3_diff: list[float] = []
    lal_diff: list[float] = []
    dna02_diff: list[float] = []
    pfl2_rates: list[float] = []
    dna03_rates: list[float] = []
    turns: list[float] = []
    fwds: list[float] = []

    for d_deg in angles_deg:
        eng.reset_state(seed=SEED)
        pan.reset_state(reset_weights=True)
        dn_port.reset()
        th_g = math.radians(d_deg)
        fc2_proj = (math.cos(th_g) * pan.fc2_cos + math.sin(th_g) * pan.fc2_sin).clamp_min(0.0)

        sp_p3l = sp_p3r = sp_p2 = sp_d2l = sp_d2r = sp_d3 = sp_ll = sp_lr = 0.0
        t_acc = f_acc = 0.0
        n_win = 0
        for k in range(250):
            eng.add_external_conductance(dn_fwd, g_exc_nS=3.0)
            eng.add_external_conductance(pan.fc2_global_i, g_exc_nS=4.5 * fc2_proj)
            pan.step_1ms(eng, visual_contrast=0.95, visual_landmark_rad=0.0, return_metrics=False)
            sp = eng.step_1ms()
            m_out = dn_port.step_1ms(sp, engine=eng)
            if k >= 100:
                sp_p3l += float(sp[pan.pfl3_l].mean().item())
                sp_p3r += float(sp[pan.pfl3_r].mean().item())
                sp_p2 += float(sp[pan.pfl2_global_i].mean().item())
                sp_d2l += float(sp[pan.dna02_l].mean().item())
                sp_d2r += float(sp[pan.dna02_r].mean().item())
                sp_d3 += float(sp[pan.dna03_global_i].mean().item())
                sp_ll += float(sp[pan.lal010_l].mean().item())
                sp_lr += float(sp[pan.lal010_r].mean().item())
                t_acc += float(m_out.turn)
                f_acc += float(m_out.forward)
                n_win += 1

        dt_s = n_win * 1e-3
        pfl3_diff.append((sp_p3l - sp_p3r) / dt_s)
        lal_diff.append((sp_lr - sp_ll) / dt_s)
        dna02_diff.append((sp_d2r - sp_d2l) / dt_s)
        pfl2_rates.append(sp_p2 / dt_s)
        dna03_rates.append(sp_d3 / dt_s)
        turns.append(t_acc / n_win)
        fwds.append(f_acc / n_win)

    r2_pfl3, slope_pfl3 = _r2_against_sin(angles_deg, pfl3_diff)
    r2_dna02, slope_dna02 = _r2_against_sin(angles_deg, dna02_diff)
    r2_turn, slope_turn = _r2_against_sin(angles_deg, turns)
    i_p90 = angles_deg.index(90)
    i_m90 = angles_deg.index(-90)

    p_b22a = (
        (r2_pfl3 >= 0.90)
        and (slope_pfl3 > 0.0)
        and (r2_dna02 >= 0.88)
        and (slope_dna02 > 0.0)
        and (r2_turn >= 0.88)
        and (slope_turn > 0.0)
        and (lal_diff[i_p90] > 15.0)
        and (lal_diff[i_m90] < -15.0)
        and (turns[i_p90] > 0.35)
        and (turns[i_m90] < -0.35)
    )
    scorecard.record(
        bid,
        domain,
        "PFL3 -> LAL010 -> DNa02 sinusoidal goal-heading steering (12 angles)",
        "Mussells Pires (Nature 2024); Westeinde (Nature 2024)",
        "Sinusoidal sin(goal - heading) contralateral steering",
        "R^2 PFL3>=0.90, DNa02>=0.88, turn>=0.88; LAL010 |+-90|>15 Hz",
        f"R^2 PFL3={r2_pfl3:.3f}, DNa02={r2_dna02:.3f}, turn={r2_turn:.3f} (LAL010={lal_diff[i_p90]:+.1f}/{lal_diff[i_m90]:+.1f} Hz)",
        p_b22a,
    )

    i0 = angles_deg.index(0)
    i180 = angles_deg.index(-180)
    i30p, i30m = angles_deg.index(30), angles_deg.index(-30)
    i150p, i150m = angles_deg.index(150), angles_deg.index(-150)

    pfl2_ratio = pfl2_rates[i180] / max(pfl2_rates[i0], 0.1)
    dna03_anti = dna03_rates[i180]
    fwd_drop_pct = 100.0 * (1.0 - fwds[i180] / max(fwds[i0], 1e-6))
    boost_pos = abs(turns[i150p]) / max(abs(turns[i30p]), 1e-6)
    boost_neg = abs(turns[i150m]) / max(abs(turns[i30m]), 1e-6)

    p_b22b = (
        (pfl2_ratio >= 8.0)
        and (dna03_anti >= 40.0)
        and (25.0 <= fwd_drop_pct <= 70.0)
        and (boost_pos >= 1.25)
        and (boost_neg >= 1.25)
    )
    scorecard.record(
        bid,
        domain,
        "PFL2 180-deg anti-goal DNa03 brake & high-gain turn boost",
        "Westeinde (Nature 2024); Mussells Pires (Nature 2024)",
        "Anti-goal PFL2 recruits DNa03, slows forward & boosts turn",
        "PFL2>=8.0x, DNa03>=40 Hz, fwd drop [25,70]%, boost>=1.25x",
        f"PFL2={pfl2_ratio:.1f}x, DNa03={dna03_anti:.1f} Hz, fwd -{fwd_drop_pct:.1f}%, boost={boost_pos:.2f}x/{boost_neg:.2f}x",
        p_b22b,
    )

    # --- (c) PFNd/v -> hDeltaB 16-combo world-centric travel direction ---
    errs: list[float] = []
    strs: list[float] = []
    for hd_deg in (0, 90, 180, -90):
        hd_rad = math.radians(hd_deg)
        for vf, vl in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)):
            eng.reset_state(seed=SEED)
            pan.reset_state(reset_weights=True)
            for _ in range(200):
                pan.step_1ms(
                    eng,
                    visual_contrast=0.95,
                    visual_landmark_rad=hd_rad,
                    v_fwd=vf,
                    v_lat=vl,
                    return_metrics=False,
                )
                eng.step_1ms()
            epg_rad, _ = eng.compute_cx_compass()
            tr_rad, tr_str = pan.compute_hdeltab_travel_heading(eng)
            true_world_rad = epg_rad - math.atan2(vl, vf)
            errs.append(_ang_err_deg(tr_rad, true_world_rad))
            strs.append(tr_str)

    mae_deg = float(np.mean(errs))
    max_err_deg = float(np.max(errs))
    mean_str = float(np.mean(strs))
    p_b22c = (mae_deg <= 20.0) and (max_err_deg <= 35.0) and (mean_str >= 0.35)
    scorecard.record(
        bid,
        domain,
        "PFNd/PFNv -> hDeltaB 16-combo allocentric travel vector",
        "Lu et al. (Nature 2022); Lyu, Abbott & Maimon (Nature 2022)",
        "World-centric travel angle across heading x velocity",
        "MAE <= 20.0 deg, max_err <= 35.0 deg, mean_str >= 0.35",
        f"MAE={mae_deg:.2f} deg, max={max_err_deg:.2f} deg, str={mean_str:.3f} (16 combos)",
        p_b22c,
    )

    # --- (d) Sucrose-drop re-zeroing, closed-loop FlyArena3D homing & 0.0 no-goal / .npz drift ---
    def _run_homing_episode(*, tasted_sucrose: bool) -> tuple[float, float, float, float, float]:
        eng.reset_state(seed=SEED)
        pan.reset_state(reset_weights=True)
        dn_ep = DirectDNNeuralInterfacePort(engine=eng)
        arena = FlyArena3D(
            Arena3DConfig(radius_mm=60.0, sky_pol_degree=0.85, sun_azimuth_rad=0.0, dt_ms=1.0, seed=SEED)
        )
        pose = FlyPose3D(x_mm=0.0, y_mm=0.0, yaw_rad=0.0)

        pan.home_vec_xy[0] = 0.80
        pan.home_vec_xy[1] = -0.60
        for _ in range(120):
            pol = arena.sky_pol_angle_for_pose(pose)
            pan.step_1ms(
                eng,
                sky_pol_degree=0.85,
                sky_pol_angle_rad=pol,
                sugar_input=1.0 if tasted_sucrose else 0.0,
                return_metrics=False,
            )
            eng.step_1ms()
        h_after_sugar = float(pan.home_vec_xy.norm().item())
        mem_after_sugar = pan.pi_food_memory
        if not tasted_sucrose:
            pan.home_vec_xy.zero_()

        for _ in range(400):
            pol = arena.sky_pol_angle_for_pose(pose)
            pan.step_1ms(eng, sky_pol_degree=0.85, sky_pol_angle_rad=pol, v_fwd=1.0, v_lat=0.0, return_metrics=False)
            eng.step_1ms()
            pose.x_mm += 0.025
        pose.yaw_rad = math.pi / 2.0
        for _ in range(100):
            pol = arena.sky_pol_angle_for_pose(pose)
            pan.step_1ms(eng, sky_pol_degree=0.85, sky_pol_angle_rad=pol, return_metrics=False)
            eng.step_1ms()
        for _ in range(400):
            pol = arena.sky_pol_angle_for_pose(pose)
            pan.step_1ms(eng, sky_pol_degree=0.85, sky_pol_angle_rad=pol, v_fwd=1.0, v_lat=0.0, return_metrics=False)
            eng.step_1ms()
            pose.y_mm += 0.025

        start_dist = math.hypot(pose.x_mm, pose.y_mm)
        dn_ep.reset()
        min_dist = start_dist
        v_fwd_prev = 0.0
        v_lat_prev = 0.0
        for _ in range(1600):
            pol = arena.sky_pol_angle_for_pose(pose)
            eng.add_external_conductance(dn_fwd, g_exc_nS=3.0)
            pan.step_1ms(
                eng,
                sky_pol_degree=0.85,
                sky_pol_angle_rad=pol,
                v_fwd=v_fwd_prev,
                v_lat=v_lat_prev,
                return_metrics=False,
            )
            sp = eng.step_1ms()
            m_out = dn_ep.step_1ms(sp, engine=eng)
            pose = arena.integrate_pose(pose, m_out, dt_ms=1.0)
            v_fwd_prev = float(np.clip(m_out.forward, -1.5, 1.5))
            v_lat_prev = float(np.clip(-m_out.lateral, -1.5, 1.5))
            d_now = math.hypot(pose.x_mm, pose.y_mm)
            if d_now < min_dist:
                min_dist = d_now
        end_dist = math.hypot(pose.x_mm, pose.y_mm)
        return start_dist, min_dist, end_dist, h_after_sugar, mem_after_sugar

    start_h, min_h, _, h_sug, mem_sug = _run_homing_episode(tasted_sucrose=True)
    _, _, end_ctrl, _, mem_ctrl = _run_homing_episode(tasted_sucrose=False)
    ret_pct = 100.0 * (start_h - min_h) / max(start_h, 1e-6)

    # Strict 0.0 no-goal voltage & spike drift check (restore baseline CX weights before instantiating pan_zero!)
    pan.reset_state(reset_weights=True)
    pan_zero = PanCNSPlasticity(
        eng,
        dt_ms=1.0,
        update_interval_ms=5,
        pfl3_coinc_gain_ns=0.0,
        pfl2_coinc_gain_ns=0.0,
        pfl3_lal_gain_ns=0.0,
        pfl3_steer_gain_ns=0.0,
        pfl3_contra_glucl_ns=0.0,
        pfl2_dna03_gain_ns=0.0,
        pfl2_fwd_brake_ns=0.0,
    )

    def _run_no_goal(pan_inst: PanCNSPlasticity) -> tuple[torch.Tensor, torch.Tensor]:
        eng.reset_state(seed=SEED)
        pan_inst.reset_state(reset_weights=True)
        sp_acc = torch.zeros(eng.num_neurons, dtype=torch.float32)
        for _ in range(150):
            eng.add_external_conductance(dn_fwd, g_exc_nS=3.0)
            pan_inst.step_1ms(
                eng,
                visual_contrast=0.9,
                visual_landmark_rad=0.0,
                v_fwd=0.8,
                v_lat=0.0,
                sugar_input=0.0,
                homing_gate=0.0,
                return_metrics=False,
            )
            sp_acc.add_(eng.step_1ms())
        return eng.v_dend_mV.detach().clone(), sp_acc

    vd_a, sp_a = _run_no_goal(pan)
    vd_b, sp_b = _run_no_goal(pan_zero)
    no_goal_drift = max(
        float((vd_a - vd_b).abs().max().item()),
        float((sp_a - sp_b).abs().max().item()),
    )

    # Exact 0.0 pickle-free .npz checkpoint roundtrip for PFL/PI state
    eng.reset_state(seed=SEED)
    pan.reset_state(reset_weights=True)
    fc2_s = pan.fc2_sin.clamp_min(0.0)
    for k in range(60):
        eng.add_external_conductance(pan.fc2_global_i, g_exc_nS=4.5 * fc2_s)
        pan.step_1ms(
            eng,
            visual_contrast=0.95,
            visual_landmark_rad=0.0,
            v_fwd=0.8,
            v_lat=0.0,
            sugar_input=1.0 if k < 25 else 0.0,
            return_metrics=False,
        )
        eng.step_1ms()
    sd = pan.state_dict()
    ref_pfl = pan.pfl_rates_3.detach().clone()
    ref_food = pan.pi_food_state.detach().clone()
    ref_home = pan.home_vec_xy.detach().clone()
    p_cx_npz = tmp_path / "b22_cx_pfl_pi.npz"
    np.savez(p_cx_npz, **{f"pan_p__{k}": v.numpy() for k, v in sd.items()})
    pan.reset_state(reset_weights=True)
    with np.load(p_cx_npz, allow_pickle=False) as z_cx:
        restored = {k[len("pan_p__") :]: torch.from_numpy(z_cx[k]) for k in z_cx.files if k.startswith("pan_p__")}
    pan.load_state_dict(restored)
    ckpt_drift = max(
        float((pan.pfl_rates_3 - ref_pfl).abs().max().item()),
        float((pan.pi_food_state - ref_food).abs().max().item()),
        float((pan.home_vec_xy - ref_home).abs().max().item()),
    )
    max_b22_drift = max(no_goal_drift, ckpt_drift)

    pan.reset_state(reset_weights=True)
    eng.reset_state(seed=SEED)

    p_b22d = (
        (h_sug < 0.02)
        and (mem_sug > 0.95)
        and (mem_ctrl == 0.0)
        and (min_h <= 5.5)
        and (ret_pct >= 60.0)
        and (min_h < 0.35 * end_ctrl)
        and (max_b22_drift == 0.0)
    )
    scorecard.record(
        bid,
        domain,
        "Sucrose PI re-zeroing, closed-loop FlyArena3D homing & 0.0 drift",
        "Kim & Dickinson (Curr. Biol. 2017); Stone (2017)",
        "Sucrose resets home vector; closed-loop return to origin",
        "rezero<0.02, min<=5.5 mm (<0.35x ctrl), no-goal/ckpt drift==0.0",
        f"rezero={h_sug:.4f}, return {start_h:.2f}->{min_h:.2f} mm ({ret_pct:.1f}% vs ctrl {end_ctrl:.2f} mm), drift={max_b22_drift:.1f}",
        p_b22d,
    )

    scorecard.finish_benchmark(
        bid, "test_b22_cx_goal_steering_velocity_and_homing", domain, cite, time.perf_counter() - t0
    )

    assert p_b22a, f"B22a failed: R^2=({r2_pfl3:.3f},{r2_dna02:.3f},{r2_turn:.3f}), LAL=({lal_diff[i_p90]:+.1f},{lal_diff[i_m90]:+.1f})"
    assert p_b22b, f"B22b failed: PFL2={pfl2_ratio:.1f}x, DNa03={dna03_anti:.1f}, fwd=-{fwd_drop_pct:.1f}%, boost=({boost_pos:.2f},{boost_neg:.2f})"
    assert p_b22c, f"B22c failed: MAE={mae_deg:.2f}, max={max_err_deg:.2f}, str={mean_str:.3f}"
    assert p_b22d, f"B22d failed: rezero={h_sug:.4f}, min={min_h:.2f} vs ctrl={end_ctrl:.2f}, drift={max_b22_drift}"


# ---------------------------------------------------------------------------
# B23: LPi GluCla Opponency, LC11 Surround, Binocular Flow & Efference Copy
# ---------------------------------------------------------------------------


def test_b23_lpi_opponency_lc11_binocular_flow_and_efference_copy(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
    tmp_path: Path,
) -> None:
    """B23: LPi GluCla opponency & PTX, LC11 surround & 10 uM PTX, binocular HS/VS flow & saccade efference copy."""
    t0 = time.perf_counter()
    bid = "B23"
    domain = "LPi Opponency, LC11 & Efference Copy"
    cite = "Krapp (1996); Schnell (2010); Kim (Science 2015); Mauss (Cell 2015); Keleş & Frye (2017)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    eng.reset_state(seed=SEED)

    vp = CompoundEyeVisionPort(
        device=DEVICE,
        cfg=VisionConfig(
            vision_arena="panoramic_240",
            fov_deg=_VIS_HFOV_DEG,
            stochastic_photons=False,
            enable_microsaccades=False,
        ),
        seed=SEED,
    )
    pharm = PharmacologyManager()
    vp._ensure_engine_bindings(eng)

    try:
        # Measure static-gray patch-clamp resting potentials (HS_L, HS_R, VS)
        base = _run_grating_trial(eng, vp, pharm, "gray", v_base=(0.0, 0.0, 0.0), dur_ms=180)
        v_rest = (base["dv_hs_l"], base["dv_hs_r"], base["dv_vs"])

        # --- (a) LPi GluCla DSI, ND hyperpolarization, 3 Hz flicker suppression & 10 vs 250 uM PTX ---
        eng.reset_state(seed=SEED)
        vp.reset()
        pharm.washout(engine=eng)
        for _ in range(10):
            vp.step_1ms(eng, vision=None, return_metrics=False)
        dark_ok = (
            float(eng._ext_g_glucl.abs().max().item()) == 0.0
            and float(eng._ext_ge.abs().max().item()) < 1e-4
            and float(eng._ext_gi.abs().max().item()) < 1e-4
        )

        # T4 ON-motion PD/ND selectivity
        vp.reset()
        gray = np.full((_VIS_H, _VIS_W, 3), 128, dtype=np.uint8)
        for _ in range(25):
            l6, c6 = vp._parse_and_sample_vision(gray)
            vp._step_optic_lobe_1ms(vp._step_photoreceptors_1ms(l6, c6, stochastic=False))
        dr_t4_pd: list[float] = []
        dr_t4_nd: list[float] = []
        for t in range(120):
            l6, c6 = vp._parse_and_sample_vision(_make_grating_frame("ccw", t, vel_deg_s=120.0))
            r_out = vp._step_optic_lobe_1ms(vp._step_photoreceptors_1ms(l6, c6, stochastic=False))
            if t >= 60:
                dr = torch.relu(r_out - vp.r_out_eq.view(1, 1, -1) - vp.cfg.vpn_deadband)
                dr_t4_pd.append(float(dr[1, :, 6].mean().item()))
                dr_t4_nd.append(float(dr[1, :, 7].mean().item()))
        t4_pd = float(np.mean(dr_t4_pd))
        t4_nd = float(np.mean(dr_t4_nd))
        t4_ok = (t4_pd > 0.025) and (t4_pd > 5.0 * max(t4_nd, 1e-4))

        wt_ccw = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=120.0)
        wt_flk = _run_grating_trial(eng, vp, pharm, "flicker", v_base=v_rest, vel_deg_s=120.0)
        wt_vdn = _run_grating_trial(eng, vp, pharm, "v_down", v_base=v_rest, vel_deg_s=120.0)
        wt_vup = _run_grating_trial(eng, vp, pharm, "v_up", v_base=v_rest, vel_deg_s=120.0)
        ptx10_ccw = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=120.0, ptx_uM=10.0)
        ptx250_ccw = _run_grating_trial(eng, vp, pharm, "ccw", v_base=v_rest, vel_deg_s=120.0, ptx_uM=250.0)
        ptx250_flk = _run_grating_trial(eng, vp, pharm, "flicker", v_base=v_rest, vel_deg_s=120.0, ptx_uM=250.0)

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

        p_b23a = (
            dark_ok
            and t4_ok
            and (wt_ccw["ext_gi_lptc_max"] == 0.0)
            and (wt_ccw["ext_glucl_hs_l"] > 0.10)
            and (5.0 <= pd_hs <= 18.0)
            and (nd_hs < -2.0)
            and (dsi_hs >= 0.80)
            and (wt_vdn["dv_vs"] >= 6.0)
            and (wt_vup["dv_vs"] < -2.0)
            and (dsi_vs >= 0.80)
            and (flk_supp >= 0.70)
            and (ptx10_ccw["dv_hs_l"] < -1.5)
            and (dsi_ptx10 >= 0.75)
            and (ptx250_ccw["dv_hs_l"] > 2.0)
            and (dsi_ptx250 < dsi_hs - 0.30)
            and (flk_ptx250 > flk_mean + 5.0)
        )
        scorecard.record(
            bid,
            domain,
            "LPi GluCla motion opponency, 3 Hz flicker cancel & 250 uM PTX block",
            "Mauss et al. (Cell 2015); Schnell et al. (2010)",
            "GluCla ND hyperpol, flicker cancel; 250 uM PTX abolishes",
            "DSI>=0.80, ND<-2 mV, flk>=70%, PTX250 ND>+2 mV & dDSI>0.30",
            f"HS={pd_hs:+.1f}/{nd_hs:+.1f} mV (DSI={dsi_hs:.3f}, VS={dsi_vs:.3f}), flk -{100*flk_supp:.1f}%, PTX250 ND={ptx250_ccw['dv_hs_l']:+.1f} mV (DSI={dsi_ptx250:.3f})",
            p_b23a,
        )

        # --- (b) LC11 8-15 deg peak, wide-bar & moving-BG suppression, 10 uM PTX unmasking ---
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

        p_b23b = (
            (8 <= peak_deg <= 15)
            and (peak_sp >= 60.0)
            and (lc11_spots[25] < 0.60 * peak_sp)
            and (bar45_supp >= 0.60)
            and (bg_supp >= 0.50)
            and (bar90_ptx10["sp_lc11"] >= 3.0 * max(bar90_wt["sp_lc11"], 5.0))
            and (spot_res[4]["sp_lc18"] >= 30.0)
            and (spot_res[4]["sp_lc11"] <= 5.0)
            and (bar90_wt["sp_lc15"] >= 80.0)
            and (bar90_wt["sp_lc11"] <= 0.20 * peak_sp)
            and (bar90_wt["sp_lc15"] >= 5.0 * max(bar90_wt["sp_lc11"], 1.0))
        )
        scorecard.record(
            bid,
            domain,
            "LC11 8-15 deg small-object peak, Rdl surround & 10 uM PTX unmasking",
            "Keleş & Frye (Curr. Biol. 2017); Tanaka & Clark (2020)",
            "~10 deg peak; wide-bar & BG block; 10 uM PTX unmasks",
            "peak [8,15] deg, bar>=60%, bg>=50%, PTX10>=3.0x, LC15/18 dissoc",
            f"peak={peak_deg} deg ({peak_sp:.0f} sp), bar45 -{100*bar45_supp:.1f}%, bg -{100*bg_supp:.1f}%, PTX10 bar90={bar90_wt['sp_lc11']:.0f}->{bar90_ptx10['sp_lc11']:.0f} sp",
            p_b23b,
        )

        # --- (c) Binocular HS yaw vs thrust separation & VS yaw rejection ---
        ec_idx = vp._lptc_ec_idx.detach().cpu().numpy()
        ec_pvec = vp._lptc_ec_pvec.detach().cpu().numpy()
        h1_r = [k for k, g in enumerate(ec_idx) if eng.cell_types[int(g)] == "H1" and eng.sides[int(g)] == "R"]
        h1_l = [k for k, g in enumerate(ec_idx) if eng.cell_types[int(g)] == "H1" and eng.sides[int(g)] == "L"]
        vs_pos = [k for k, g in enumerate(ec_idx) if eng.cell_types[int(g)] == "VS"]
        vec_ok = (
            bool(h1_r and h1_l and len(vs_pos) >= 16)
            and (abs(float(ec_pvec[h1_r[0], 2]) - (-1.0)) < 1e-4)
            and (abs(float(ec_pvec[h1_l[0], 2]) - (+1.0)) < 1e-4)
            and (float(np.std(ec_pvec[vs_pos, 1])) > 0.35)
        )

        wt_cw = _run_grating_trial(eng, vp, pharm, "cw", v_base=v_rest, vel_deg_s=120.0)
        wt_thr = _run_grating_trial(eng, vp, pharm, "thrust", v_base=v_rest, vel_deg_s=120.0)
        yaw_ratio_ccw = abs(wt_ccw["r_yaw"]) / max(abs(wt_ccw["t_fwd"]), 1e-4)
        yaw_ratio_cw = abs(wt_cw["r_yaw"]) / max(abs(wt_cw["t_fwd"]), 1e-4)
        min_yaw_ratio = min(yaw_ratio_ccw, yaw_ratio_cw)
        thr_ratio = abs(wt_thr["t_fwd"]) / max(abs(wt_thr["r_yaw"]), 1e-4)
        vs_yaw_bleed = max(abs(wt_ccw["dv_vs"]), abs(wt_cw["dv_vs"])) / max(abs(wt_vdn["dv_vs"]), 1e-4)

        p_b23c = (
            vec_ok
            and (wt_ccw["r_yaw"] >= 5.0)
            and (wt_cw["r_yaw"] <= -5.0)
            and (min_yaw_ratio >= 2.5)
            and (wt_thr["t_fwd"] >= 5.0)
            and (thr_ratio >= 5.0)
            and (vs_yaw_bleed <= 0.30)
        )
        scorecard.record(
            bid,
            domain,
            "Binocular HS yaw vs thrust flow decomposition & VS yaw rejection",
            "Krapp & Hengstenberg (1996); Schnell et al. (2010)",
            "Odd HS yaw vs even HS thrust; VS rejects horizontal yaw",
            "|R_yaw|>=5 mV (>=2.5x), T_fwd>=5 mV (>=5.0x), VS bleed<=0.30x",
            f"yaw={wt_ccw['r_yaw']:+.1f}/{wt_cw['r_yaw']:+.1f} mV ({min_yaw_ratio:.1f}x), thrust={wt_thr['t_fwd']:+.1f} mV ({thr_ratio:.1f}x), VS bleed={vs_yaw_bleed:.3f}x",
            p_b23c,
        )

        # --- (d) Signed saccade efference copy cancellation + bidirectional perturbation retention + 0.0 .npz drift ---
        ec_omega = (0.0, 0.0, math.radians(150.0))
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

        # Pickle-free .npz roundtrip (v_lpi, r_lpi_eq) exact 0.0 drift
        eng.reset_state(seed=SEED)
        vp.reset()
        pharm.washout(engine=eng)
        for t in range(45):
            vp.step_1ms(eng, vision=_make_grating_frame("ccw", t, vel_deg_s=150.0), return_metrics=False)
            eng.step_1ms()
        vp_sd = vp.state_dict_numpy()
        eng_sd = eng.state_dict()
        ckpt_vp = tmp_path / "b23_vision_lpi_state.npz"
        np.savez(ckpt_vp, **vp_sd)
        with np.load(ckpt_vp, allow_pickle=False) as z_vp:
            loaded_vp = {k: z_vp[k] for k in z_vp.files}

        for t in range(45, 70):
            vp.step_1ms(
                eng,
                vision=_make_grating_frame("ccw", t, vel_deg_s=150.0),
                saccade_omega_ec_rad_s=ec_omega,
                return_metrics=False,
            )
            eng.step_1ms()
        ref_v_lpi = vp.v_lpi.clone()
        ref_vd = eng.v_dend_mV.clone()

        vp_reload = CompoundEyeVisionPort(
            device=DEVICE,
            cfg=VisionConfig(
                vision_arena="panoramic_240",
                fov_deg=_VIS_HFOV_DEG,
                stochastic_photons=False,
                enable_microsaccades=False,
            ),
            seed=SEED,
        )
        vp_reload.load_state_dict_numpy(loaded_vp)
        eng.load_state_dict(eng_sd)
        for t in range(45, 70):
            vp_reload.step_1ms(
                eng,
                vision=_make_grating_frame("ccw", t, vel_deg_s=150.0),
                saccade_omega_ec_rad_s=ec_omega,
                return_metrics=False,
            )
            eng.step_1ms()
        b23_drift = max(
            float(torch.max(torch.abs(vp_reload.v_lpi - ref_v_lpi)).item()),
            float(torch.max(torch.abs(eng.v_dend_mV - ref_vd)).item()),
        )

        p_b23d = (
            (0.0 < r150_ec["ec_max_gi_nS"] <= 1.2)
            and (cancel_frac >= 0.70)
            and (pert_pos_no > 0.5)
            and (pert_neg_no < -2.0)
            and (pert_pos_ret >= 0.65)
            and (pert_neg_ret >= 0.65)
            and ("v_lpi" in vp_sd)
            and (vp_sd["v_lpi"].shape == (2, 4, N_HEX_COLS))
            and (b23_drift == 0.0)
        )
        scorecard.record(
            bid,
            domain,
            "Signed saccade efference copy cancel, +-perturbation retention & .npz drift",
            "Kim, Fitzgerald & Maimon (Science 2015); Fenk (2021)",
            "Gain-matched reafference cancel; external perturbations intact",
            "cancel>=70%, +-pert ret>=65%, gi<=1.2 nS, .npz drift==0.0",
            f"cancel={100*cancel_frac:.1f}% ({r150_no['r_yaw']:+.1f}->{r150_ec['r_yaw']:+.1f} mV), pert={100*pert_pos_ret:.1f}%/{100*pert_neg_ret:.1f}%, gi={r150_ec['ec_max_gi_nS']:.2f} nS, drift={b23_drift:.1f}",
            p_b23d,
        )
    finally:
        pharm.washout(engine=eng)

    scorecard.finish_benchmark(
        bid, "test_b23_lpi_opponency_lc11_binocular_flow_and_efference_copy", domain, cite, time.perf_counter() - t0
    )

    assert p_b23a, (
        f"B23a failed: HS={pd_hs:+.1f}/{nd_hs:+.1f} DSI={dsi_hs:.3f}, VS={dsi_vs:.3f}, "
        f"flk={100*flk_supp:.1f}%, PTX250 ND={ptx250_ccw['dv_hs_l']:+.1f} DSI={dsi_ptx250:.3f}"
    )
    assert p_b23b, (
        f"B23b failed: peak={peak_deg} deg ({peak_sp}), bar45={100*bar45_supp:.1f}%, "
        f"bg={100*bg_supp:.1f}%, PTX10={bar90_wt['sp_lc11']}->{bar90_ptx10['sp_lc11']}"
    )
    assert p_b23c, (
        f"B23c failed: yaw={wt_ccw['r_yaw']:+.1f}/{wt_cw['r_yaw']:+.1f} ({min_yaw_ratio:.1f}x), "
        f"thr={wt_thr['t_fwd']:+.1f} ({thr_ratio:.1f}x), VS_bleed={vs_yaw_bleed:.3f}x"
    )
    assert p_b23d, (
        f"B23d failed: cancel={100*cancel_frac:.1f}%, pert={100*pert_pos_ret:.1f}%/{100*pert_neg_ret:.1f}%, "
        f"gi={r150_ec['ec_max_gi_nS']:.3f}, drift={b23_drift}"
    )


# ---------------------------------------------------------------------------
# B24: MB MVP2 Conflict Gating, FBN Rescorla-Wagner RPE & Starvation Triage
# ---------------------------------------------------------------------------


def _find_pns(eng: MaleCNSEngine, prefixes: tuple[str, ...]) -> torch.Tensor:
    idx = [
        i
        for i, ct in enumerate(eng.cell_types)
        if any(ct.startswith(p) for p in prefixes) and "PN" in ct
    ]
    return torch.tensor(idx, dtype=torch.long, device=eng.device)


def test_b24_mb_mvp2_conflict_fbn_rpe_and_starvation_triage(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
    tmp_path: Path,
) -> None:
    """B24: MVP2 hunger conflict flip, FBN Kamin blocking, omitted-reward RPE & starvation triage/sleep switch."""
    t0 = time.perf_counter()
    bid = "B24"
    domain = "MB MVP2 Conflict, FBN RPE & Starvation Triage"
    cite = "Plaçais & Preat (Science 2013); Perisse (2016); Felsenberg (2018); Eschbach (2020); Chouhan (Nature 2021)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    eng.reset_state(seed=SEED)
    mb = MushroomBody5Zone(eng)
    mb.edge_update_interval_ms = 5

    try:
        # --- (a) MVP2 hunger-modulated risk-tolerance conflict flip & GtACR1 reversion ---
        mbon_types = [eng.cell_types[int(g)] for g in eng.tables_np["idx_MBON"]]
        tgt_np = mb.mvp2_target_mask.cpu().numpy()
        mask_ok = (
            all(
                all(abs(tgt_np[i] - 1.0) < 1e-6 for i, t in enumerate(mbon_types) if t == mt)
                for mt in ("MBON01", "MBON02", "MBON03", "MBON04", "MBON05", "MBON24", "MBON29", "MBON30")
            )
            and all(
                all(abs(tgt_np[i]) < 1e-6 for i, t in enumerate(mbon_types) if t == mt)
                for mt in ("MBON06", "MBON14", "MBON18", "MBON19")
            )
            and all(abs(tgt_np[i] - 0.55) < 1e-6 for i, t in enumerate(mbon_types) if t == "MBON07")
        )

        # Zero spontaneous MVP2 firing in odorless silence even when hungry
        eng.reset_state(seed=SEED)
        mb.reset_state(reset_weights=True, reset_traces=True)
        for _ in range(150):
            eng.step_1ms()
            mb.step_1ms(eng, hunger_drive=0.85, dnpf_level=0.85)
        silent_mvp2_hz = float(mb.mvp2_rate_lr_hz.mean().item())

        pn_acv = _find_pns(eng, ("DM1_", "DM2_", "DM4_", "VA2_", "VM2_", "DP1m_"))
        rng_a = np.random.default_rng(SEED)
        acv_kc = mb.kc_global_i[rng_a.permutation(mb.n_kc)[:85]]
        mbon11_g = mb.mbon11_global_i
        m4m6_loc = torch.tensor(
            [i for i, mt in enumerate(mbon_types) if mt in ("MBON01", "MBON02", "MBON03", "MBON04", "MBON29")],
            dtype=torch.long,
        )
        mbon_app_g = mb.mbon_global_i[mb.mbon_app_loc]
        mbon_avd_g = mb.mbon_global_i[mb.mbon_avd_loc]
        ppl1_g = mb.dan_global_i[mb.dan_ppl1_mask > 0.5]

        wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=SEED)
        eng.reset_state(seed=SEED)
        wp.reset()
        mb.reset_state(reset_weights=True, reset_traces=True)
        for t in range(800):
            wp.step_1ms(eng, odor={"apple_cider_vinegar": 0.9})
            eng.add_external_conductance(pn_acv, g_exc_nS=4.5)
            eng.add_external_conductance(acv_kc, g_exc_nS=0.22)
            if t >= 150:
                eng.add_external_conductance(ppl1_g, g_exc_nS=4.5)
            eng.step_1ms()
            mb.step_1ms(eng)
        conflict_snap = mb.state_dict()

        def _run_conflict(h: float, npf: float, *, block_mvp2: bool = False) -> tuple[float, float, float]:
            eng.reset_state(seed=SEED)
            wp.reset()
            mb.load_state_dict(conflict_snap)
            mb.reset_state(reset_weights=False, reset_traces=True)
            for _ in range(150):
                eng.step_1ms()
                mb.step_1ms(eng, hunger_drive=h, dnpf_level=npf)
            r11_l: list[float] = []
            rm4_l: list[float] = []
            vn_l: list[float] = []
            for t in range(450):
                wp.step_1ms(eng, odor={"apple_cider_vinegar": 0.9})
                eng.add_external_conductance(pn_acv, g_exc_nS=4.5)
                eng.add_external_conductance(acv_kc, g_exc_nS=0.40)
                eng.add_external_conductance(mbon_app_g, g_exc_nS=0.05)
                eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.05)
                if block_mvp2:
                    eng.add_external_ohmic_conductance(mbon11_g, g_nS=30.0, e_rev_mV=-65.0, is_cl=True)
                eng.step_1ms()
                mb.step_1ms(eng, hunger_drive=h, dnpf_level=npf)
                if t >= 120:
                    r11_l.append(float(mb.mvp2_rate_lr_hz.mean().item()))
                    rm4_l.append(float(mb.mbon_rate_hz[m4m6_loc].mean().item()))
                    vn_l.append(mb.compute_olfactory_valence(hunger_drive=h)[2])
            return float(np.mean(r11_l)), float(np.mean(rm4_l)), float(np.mean(vn_l))

        r_mvp2_sat, r_m4_sat, v_sat = _run_conflict(0.10, 0.10, block_mvp2=False)
        r_mvp2_hng, r_m4_hng, v_hng = _run_conflict(0.85, 0.85, block_mvp2=False)
        r_mvp2_blk, r_m4_blk, v_blk = _run_conflict(0.85, 0.85, block_mvp2=True)
        mvp2_ratio = r_mvp2_hng / max(r_mvp2_sat, 0.1)
        m4_ratio = r_m4_hng / max(r_m4_sat, 1e-6)

        p_b24a = (
            mask_ok
            and (silent_mvp2_hz < 0.5)
            and (r_mvp2_hng >= 1.50 * max(r_mvp2_sat, 0.1))
            and (r_m4_hng <= 0.70 * r_m4_sat)
            and (v_sat < 0.0 < v_hng)
            and ((v_hng - v_sat) >= 0.20)
            and (r_mvp2_blk < 0.5)
            and (v_blk <= v_hng - 0.15)
            and (r_m4_blk >= 1.25 * max(r_m4_hng, 0.01))
        )
        scorecard.record(
            bid,
            domain,
            "MVP2 hunger-modulated risk-tolerance conflict flip & GtACR1 reversion",
            "Perisse (Neuron 2016); Sayin (Neuron 2019); Siju (2020)",
            "Hunger raises MVP2 (~2x), suppresses M4/M6, flips V_net; GtACR1 reverts",
            "MVP2>=1.5x, M4/M6<=0.70x, V_sat<0<V_hng (dV>=0.20), GtACR1 reverts",
            f"MVP2 {r_mvp2_sat:.1f}->{r_mvp2_hng:.1f} Hz ({mvp2_ratio:.1f}x), M4/M6 {r_m4_sat:.1f}->{r_m4_hng:.1f} Hz ({m4_ratio:.2f}x), V={v_sat:+.2f}->{v_hng:+.2f} (blk {v_blk:+.2f})",
            p_b24a,
        )

        # --- (b) FBN Rescorla-Wagner Kamin blocking (CS1+CS2+US) ---
        fbn_blk_ok = mb.fbn_block_global_i.numel() >= 4
        rng_b = np.random.default_rng(SEED)
        perm = rng_b.permutation(mb.n_kc)
        cs0_loc = torch.from_numpy(np.sort(perm[0:85])).long()
        cs1_loc = torch.from_numpy(np.sort(perm[85:170])).long()
        cs2_loc = torch.from_numpy(np.sort(perm[170:255])).long()
        cs0 = mb.kc_global_i[cs0_loc]
        cs1 = mb.kc_global_i[cs1_loc]
        cs2 = mb.kc_global_i[cs2_loc]

        is_cs1_e = torch.isin(mb.edge_kc, cs1_loc)
        is_cs2_e = torch.isin(mb.edge_kc, cs2_loc)
        e_z = mb.edge_zone
        z4_mbon = torch.unique(mb.edge_mbon[e_z == 4])
        pam_g = mb.dan_global_i[mb.dan_pam_mask > 0.5]

        # Phase 1 (FOC): Pair CS1 + PAM reward (2 x 1.0 s) — shared by B24b and B24c
        eng.reset_state(seed=SEED)
        mb.reset_state(reset_weights=True, reset_traces=True)
        for _ in range(2):
            for t in range(1000):
                eng.add_external_conductance(cs1, g_exc_nS=0.22)
                if t >= 200:
                    eng.add_external_conductance(pam_g, g_exc_nS=2.5)
                eng.step_1ms()
                mb.step_1ms(eng)
        dw_cs1 = float(mb.edge_w[is_cs1_e & (e_z == 4)].mean().item()) - mb.w_init
        foc_snap = mb.state_dict()

        # Phase 2A (Blocked): Compound CS1 + CS2 + PAM (2 x 1.0 s)
        mb.load_state_dict(foc_snap)
        da_peak_blk = 0.0
        fbn_blk_peak = 0.0
        for _ in range(2):
            eng.reset_state(seed=SEED)
            mb.reset_state(reset_weights=False, reset_traces=True)
            for t in range(1000):
                eng.add_external_conductance(mbon_app_g, g_exc_nS=0.18)
                eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.21)
                eng.add_external_conductance(cs1, g_exc_nS=0.25)
                eng.add_external_conductance(cs2, g_exc_nS=0.18)
                if t >= 200:
                    eng.add_external_conductance(pam_g, g_exc_nS=0.50)
                eng.step_1ms()
                mb.step_1ms(eng)
                if t >= 200:
                    da_peak_blk = max(da_peak_blk, float(mb.c_da_mbon[z4_mbon].mean().item()))
                    fbn_blk_peak = max(fbn_blk_peak, float(mb.fbn_block_rate_hz.item()))
        dw_cs2_blk = float(mb.edge_w[is_cs2_e & (e_z == 4)].mean().item()) - mb.w_init

        # Phase 2B (Control): Naive CS0 + CS2 + PAM (identical US, 2 x 1.0 s)
        mb.reset_state(reset_weights=True, reset_traces=True)
        da_peak_ctl = 0.0
        for _ in range(2):
            eng.reset_state(seed=SEED)
            mb.reset_state(reset_weights=False, reset_traces=True)
            for t in range(1000):
                eng.add_external_conductance(mbon_app_g, g_exc_nS=0.18)
                eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.21)
                eng.add_external_conductance(cs0, g_exc_nS=0.25)
                eng.add_external_conductance(cs2, g_exc_nS=0.18)
                if t >= 200:
                    eng.add_external_conductance(pam_g, g_exc_nS=0.50)
                eng.step_1ms()
                mb.step_1ms(eng)
                if t >= 200:
                    da_peak_ctl = max(da_peak_ctl, float(mb.c_da_mbon[z4_mbon].mean().item()))
        dw_cs2_ctl = float(mb.edge_w[is_cs2_e & (e_z == 4)].mean().item()) - mb.w_init

        ltd_reduction = 1.0 - abs(dw_cs2_blk) / max(abs(dw_cs2_ctl), 1e-6)
        da_ratio = da_peak_blk / max(da_peak_ctl, 1e-6)
        p_b24b = (
            fbn_blk_ok
            and (abs(dw_cs1) >= 0.15)
            and (fbn_blk_peak >= 10.0)
            and (ltd_reduction >= 0.40)
            and (da_ratio <= 0.65)
        )
        scorecard.record(
            bid,
            domain,
            "FBN Rescorla-Wagner Kamin blocking (CS2 LTD drop & PAM DA attenuation)",
            "Eschbach (Nat. Neurosci. 2020); Bennett (2021); Springer & Nawrot (2021)",
            "Predicted US recruits GABA FBNs, attenuating DA & blocking CS2 LTD",
            "CS2 LTD drop>=40%, DA_blk<=0.65x ctl, |dw_CS1|>=0.15, FBN>=10 Hz",
            f"CS2 LTD -{100*ltd_reduction:.1f}% ({dw_cs2_ctl:+.3f}->{dw_cs2_blk:+.3f}), DA={da_ratio:.2f}x ({da_peak_blk:.2f}/{da_peak_ctl:.2f} uM), FBN={fbn_blk_peak:.1f} Hz",
            p_b24b,
        )

        # --- (c) Omitted-reward negative RPE (PPL101/102/105 recruitment & PAM pause) ---
        dan_types = [eng.cell_types[int(g)] for g in eng.tables_np["idx_DAN"]]
        ext_np = mb.dan_ppl1_ext_mask.cpu().numpy()
        ppl102_vals = [ext_np[i] for i, dt in enumerate(dan_types) if dt == "PPL102"]
        om_wiring_ok = (mb.fbn_omiss_ppl1_global_i.numel() >= 12) and bool(ppl102_vals) and all(v > 0.5 for v in ppl102_vals)

        ppl1_ext_g = mb.dan_global_i[mb.dan_ppl1_ext_mask > 0.5]
        ppl1_mbons = torch.mv(mb.w_dan_mbon, mb.dan_ppl1_ext_mask) > 0.15

        def _run_omission_probe(cs_g: torch.Tensor, *, use_foc: bool) -> tuple[float, float, float, float]:
            eng.reset_state(seed=SEED)
            if use_foc:
                mb.load_state_dict(foc_snap)
                mb.reset_state(reset_weights=False, reset_traces=True)
            else:
                mb.reset_state(reset_weights=True, reset_traces=True)
            ppl1_sp = 0.0
            pam_sp = 0.0
            da_vals: list[float] = []
            fbn_peak = 0.0
            for t in range(1500):
                eng.add_external_conductance(mbon_app_g, g_exc_nS=0.19)
                eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.22)
                eng.add_external_conductance(pam_g, g_exc_nS=0.055)
                eng.add_external_conductance(cs_g, g_exc_nS=0.25)
                sp = eng.step_1ms()
                mb.step_1ms(eng)
                if t >= 250:
                    ppl1_sp += float(sp[ppl1_ext_g].mean().item())
                    pam_sp += float(sp[pam_g].mean().item())
                    da_vals.append(float(mb.c_da_mbon[ppl1_mbons].mean().item()))
                    fbn_peak = max(fbn_peak, float(mb.fbn_omiss_rate_hz.item()))
            return ppl1_sp / 1.25, pam_sp / 1.25, float(np.mean(da_vals)), fbn_peak

        r_ppl1_omiss, r_pam_omiss, da_ppl1_omiss, fbn_om_peak = _run_omission_probe(cs1, use_foc=True)
        r_ppl1_naive, r_pam_base, da_ppl1_naive, _ = _run_omission_probe(cs0, use_foc=False)
        pam_pause_ratio = r_pam_omiss / max(r_pam_base, 1e-6)

        p_b24c = (
            om_wiring_ok
            and (fbn_om_peak >= 10.0)
            and (r_ppl1_omiss >= 10.0)
            and (r_ppl1_omiss >= 2.0 * max(r_ppl1_naive, 0.1))
            and (da_ppl1_omiss >= 0.08)
            and (da_ppl1_naive < 0.03)
            and (r_pam_omiss <= 0.85 * r_pam_base)
        )
        scorecard.record(
            bid,
            domain,
            "Omitted-reward negative RPE (PPL101/102/105 recruitment & PAM pause)",
            "Felsenberg (Nature 2017; Cell 2018); Eschbach (2020)",
            "Omitted expected reward recruits PPL1 extinction DANs & pauses PAM",
            "PPL1>=10 Hz (>=2x naive), DA>=0.08 vs <0.03 uM, PAM<=0.85x base",
            f"PPL1={r_ppl1_omiss:.1f} vs {r_ppl1_naive:.1f} Hz (DA={da_ppl1_omiss:.3f}/{da_ppl1_naive:.3f} uM), PAM={pam_pause_ratio:.2f}x ({r_pam_omiss:.1f}/{r_pam_base:.1f} Hz)",
            p_b24c,
        )

        # --- (d) Plaçais starvation Orb2/MP1 triage (Radish ARM spared) + Chouhan fed-sleep vs starved dNPF switch ---
        def _run_spaced_aversive(e_res: float) -> tuple[float, float, float]:
            mb_s = MushroomBody5Zone(eng, dt_ms=10.0)
            mb_s._engine = None
            mb_s.edge_update_interval_ms = 5
            ltm_edge_mask = mb_s.edge_is_ltm > 0.5
            trained_kcs = torch.unique(mb_s.edge_kc[ltm_edge_mask])[:40]
            trained_kc_mask = torch.zeros(mb_s.n_kc, dtype=torch.bool)
            trained_kc_mask[trained_kcs] = True
            trained_ltm_edges = ltm_edge_mask & trained_kc_mask[mb_s.edge_kc]

            kc_cs = torch.zeros(mb_s.n_kc, dtype=torch.float32)
            kc_cs[trained_kcs] = 1.0
            kc_off = torch.zeros(mb_s.n_kc, dtype=torch.float32)
            dan_us = mb_s.dan_ppl1_mask.clone()
            dan_off = torch.zeros(mb_s.n_dan, dtype=torch.float32)
            dpm_rest = torch.tensor([0.35, 0.35], dtype=torch.float32)
            dpm_low = torch.tensor([0.05, 0.05], dtype=torch.float32)

            mp1_post: list[float] = []
            for _ in range(4):
                for s_i in range(200):
                    mb_s.step_1ms(
                        None,
                        kc_spikes=kc_cs if (s_i % 2 == 0) else kc_off,
                        dan_spikes=dan_us if (s_i % 2 == 0) else dan_off,
                        dpm_release=dpm_low,
                        energy_reserve=e_res,
                    )
                for _ in range(600):
                    mb_s.step_1ms(
                        None,
                        kc_spikes=kc_off,
                        dan_spikes=dan_off,
                        dpm_release=dpm_rest,
                        energy_reserve=e_res,
                    )
                    mp1_post.append(float(mb_s._mp1_osc_gate_t.item()))
            return (
                float(mb_s.edge_orb2[trained_ltm_edges].mean().item()),
                float(mb_s.edge_arm[trained_ltm_edges].mean().item()),
                float(np.mean(mp1_post[-600:])),
            )

        orb2_fed, arm_fed, mp1_fed = _run_spaced_aversive(0.70)
        orb2_stv, arm_stv, mp1_stv = _run_spaced_aversive(0.15)

        # Pre-formed bistable Orb2 LTM stays locked under starvation
        mb_lock = MushroomBody5Zone(eng, dt_ms=10.0)
        mb_lock._engine = None
        ltm_m = mb_lock.edge_is_ltm > 0.5
        mb_lock.edge_w[ltm_m] = 0.40
        mb_lock.edge_w_slow[ltm_m] = 0.40
        mb_lock.edge_orb2[ltm_m] = 0.86
        kc_z = torch.zeros(mb_lock.n_kc, dtype=torch.float32)
        dan_z = torch.zeros(mb_lock.n_dan, dtype=torch.float32)
        for _ in range(300):
            mb_lock.step_1ms(None, kc_spikes=kc_z, dan_spikes=dan_z, energy_reserve=0.15)
        preformed_orb2 = float(mb_lock.edge_orb2[ltm_m].mean().item())

        # Chouhan et al. (Nature 2021) KCa'b'-ap (Fed+Sleep) vs KCa'b'-m (Starved+Awake dNPF) consolidation switch
        mb_ch = MushroomBody5Zone(eng, dt_ms=10.0)
        mb_ch._engine = None
        mb_ch.edge_update_interval_ms = 5
        ap_mask = mb_ch.edge_is_apbp_ap > 0.5
        m_mask = mb_ch.edge_is_apbp_m > 0.5
        dpm_rest = torch.tensor([0.35, 0.35], dtype=torch.float32)

        def _run_chouhan(e_res: float, npf: float, slp: int, rip: float) -> tuple[float, float]:
            mb_ch.reset_state(reset_weights=True, reset_traces=True)
            mb_ch.edge_w[ap_mask | m_mask] = 0.50
            for _ in range(1500):
                mb_ch.step_1ms(
                    None,
                    kc_spikes=kc_z,
                    dan_spikes=dan_z,
                    dpm_release=dpm_rest,
                    sleep_stage=slp,
                    replay_ripple_wave=rip,
                    energy_reserve=e_res,
                    dnpf_level=npf,
                )
            cons_ap = float(abs(mb_ch.edge_w_slow[ap_mask].mean().item() - mb_ch.w_init))
            cons_m = float(abs(mb_ch.edge_w_slow[m_mask].mean().item() - mb_ch.w_init))
            return cons_ap, cons_m

        cons_fed_slp_ap, _ = _run_chouhan(0.70, 0.10, slp=3, rip=0.5)
        cons_fed_awk_ap, cons_fed_awk_m = _run_chouhan(0.70, 0.10, slp=0, rip=0.0)
        _, cons_stv_awk_m = _run_chouhan(0.15, 0.85, slp=0, rip=0.0)
        _, cons_stv_ko_m = _run_chouhan(0.15, 0.00, slp=0, rip=0.0)

        # Pickle-free .npz checkpoint roundtrip (exact 0.0 drift on all dynamic MB buffers)
        sd_mb = mb.state_dict()
        ckpt_mb = tmp_path / "b24_mb_state.npz"
        payload = {f"mb_b__{k}": v.numpy() for k, v in sd_mb["buffers"].items()}
        payload["mb_meta"] = np.array(
            [int(sd_mb["frozen"]), int(sd_mb["step_counter"]), int(sd_mb["edge_update_interval_ms"])],
            dtype=np.int64,
        )
        np.savez(ckpt_mb, **payload)
        mb_copy = MushroomBody5Zone(eng)
        mb_copy._engine = None
        with np.load(ckpt_mb, allow_pickle=False) as z_mb:
            mb_copy.load_state_dict(
                {
                    "buffers": {k[len("mb_b__") :]: torch.from_numpy(z_mb[k]) for k in z_mb.files if k.startswith("mb_b__")},
                    "frozen": bool(z_mb["mb_meta"][0]),
                    "step_counter": int(z_mb["mb_meta"][1]),
                    "edge_update_interval_ms": int(z_mb["mb_meta"][2]),
                }
            )
        mb_ckpt_drift = max(
            float((getattr(mb, k) - getattr(mb_copy, k)).abs().max().item())
            for k in MushroomBody5Zone._DYNAMIC_BUFFER_NAMES
        )

        fed_slp_ratio = cons_fed_slp_ap / max(cons_fed_awk_ap, 1e-6)
        stv_awk_ratio = cons_stv_awk_m / max(cons_fed_awk_m, 1e-6)
        npf_ko_ratio = cons_stv_ko_m / max(cons_stv_awk_m, 1e-6)
        arm_ratio = arm_stv / max(arm_fed, 1e-6)
        mp1_ratio = mp1_stv / max(mp1_fed, 1e-6)

        p_b24d = (
            (orb2_fed > 0.25)
            and (orb2_stv < 0.140)
            and (orb2_stv <= 0.30 * orb2_fed)
            and (mp1_stv <= 0.20 * mp1_fed)
            and (arm_stv >= 1.15 * arm_fed)
            and (preformed_orb2 > 0.82)
            and (int((ap_mask & m_mask).sum().item()) == 0)
            and (cons_fed_slp_ap >= 2.0 * cons_fed_awk_ap)
            and (cons_stv_awk_m >= 2.0 * cons_fed_awk_m)
            and (cons_stv_ko_m <= 0.40 * cons_stv_awk_m)
            and (mb_ckpt_drift == 0.0)
        )
        scorecard.record(
            bid,
            domain,
            "Plaçais starvation Orb2/MP1 triage (ARM spared) & Chouhan sleep/dNPF switch",
            "Plaçais & Preat (Science 2013); Chouhan et al. (Nature 2021)",
            "Starvation blocks MP1/Orb2 & spares ARM; fed sleep vs starved dNPF",
            "Orb2<0.14 (<=0.3x), MP1<=0.2x, ARM>=1.15x; slp>=2x, dNPF>=2x, KO<=0.4x",
            f"Orb2={orb2_stv:.3f}/{orb2_fed:.3f}, MP1={mp1_ratio:.2f}x, ARM={arm_ratio:.2f}x; slp={fed_slp_ratio:.1f}x, dNPF={stv_awk_ratio:.1f}x (KO={npf_ko_ratio:.2f}x), drift={mb_ckpt_drift:.1f}",
            p_b24d,
        )
    finally:
        # Leave shared_engine cleanly restored to neutral baseline weights
        mb.reset_state(reset_weights=True, reset_traces=True)
        mb._refresh_multipliers_()
        eng.apply_kc_mbon_multipliers(mb.mult_buf)
        eng.reset_state(seed=SEED)

    scorecard.finish_benchmark(
        bid, "test_b24_mb_mvp2_conflict_fbn_rpe_and_starvation_triage", domain, cite, time.perf_counter() - t0
    )

    assert p_b24a, (
        f"B24a failed: MVP2={r_mvp2_sat:.1f}->{r_mvp2_hng:.1f} ({mvp2_ratio:.2f}x), "
        f"M4/M6={r_m4_sat:.1f}->{r_m4_hng:.1f}/{r_m4_blk:.1f}, V={v_sat:+.2f}->{v_hng:+.2f}/{v_blk:+.2f}"
    )
    assert p_b24b, (
        f"B24b failed: dw_cs1={dw_cs1:+.3f}, LTD drop={100*ltd_reduction:.1f}%, "
        f"DA={da_ratio:.2f}x, FBN={fbn_blk_peak:.1f} Hz"
    )
    assert p_b24c, (
        f"B24c failed: PPL1={r_ppl1_omiss:.1f}/{r_ppl1_naive:.1f} Hz, DA={da_ppl1_omiss:.3f}/{da_ppl1_naive:.3f}, "
        f"PAM={r_pam_omiss:.1f}/{r_pam_base:.1f} Hz, FBN={fbn_om_peak:.1f} Hz"
    )
    assert p_b24d, (
        f"B24d failed: Orb2={orb2_stv:.3f}/{orb2_fed:.3f}, MP1={mp1_ratio:.2f}x, ARM={arm_ratio:.2f}x, "
        f"slp={fed_slp_ratio:.2f}x, dNPF={stv_awk_ratio:.2f}x, KO={npf_ko_ratio:.2f}x, drift={mb_ckpt_drift}"
    )


# ---------------------------------------------------------------------------
# Unified FlyNet v1.5.0 Markdown Scorecard Renderer (B1-B24, 100 Sub-Metrics)
# ---------------------------------------------------------------------------


def render_v150_markdown(
    collector: ScorecardCollector,
    *,
    num_neurons: int,
    total_elapsed_s: float,
    preset: str = PRESET,
    device: str = DEVICE,
    seed: int = SEED,
) -> str:
    """Render the unified FlyNet v1.5.0 B1-B24 (24 benchmarks, 100 sub-metrics) Markdown scorecard."""
    n_bench = len(collector.benchmarks)
    n_bench_pass = sum(1 for b in collector.benchmarks if b.passed)
    all_metrics = [m for b in collector.benchmarks for m in b.metrics]
    n_metrics = len(all_metrics)
    n_metrics_pass = sum(1 for m in all_metrics if m.passed)
    status_label = (
        "ALL PASSED" if (n_bench == n_bench_pass and n_metrics == n_metrics_pass) else "ATTENTION REQUIRED"
    )

    lines: list[str] = [
        "# FlyNet v1.5.0 — Quantitative *In Vivo* Wet-Lab Validation Scorecard",
        "",
        (
            f"**Scorecard Status:** `{n_bench_pass} / {n_bench}` Benchmarks Passed "
            f"(`{n_metrics_pass} / {n_metrics}` quantitative *in vivo* sub-metrics within published tolerance bands — **{status_label}**)"
        ),
        "",
        (
            "This document is automatically generated from live deterministic runs of "
            "[`tests/test_r3_invivo_validation.py`](../tests/test_r3_invivo_validation.py) (`B1–B10`), "
            "[`tests/test_r4_invivo_validation.py`](../tests/test_r4_invivo_validation.py) (`B11–B20`), and "
            "[`tests/test_r5_invivo_validation.py`](../tests/test_r5_invivo_validation.py) (`B21–B24`). "
            "Every measured value below comes directly from executing FlyNet v1.5.0's intact `MaleCNS v1.0` "
            "biophysical CNS engine, 2-level 8-branch 3D dendritic cables, 3D voxelized spatial neuromodulation "
            "PDE grid, developmental connectome individuality, SEZ cibarial CPG & DN–AN premotor coordination, "
            "5-zone Mushroom Body plasticity with `MVP2` conflict gating, `FBN` Rescorla–Wagner `RPE` & metabolic "
            "starvation triage, Central Complex `PFL3`/`PFL2` goal steering & `PFNd/v -> hDeltaB` path-integration "
            "homing, `LPi` `GluCla` motion opponency, `LC11` small-object surround tuning, binocular `HS`/`VS` flow "
            "& saccade efference copy, 10-site somatotopic bristle reflexes, pure leg Campaniform Sensilla load "
            "feedback & 5-zone grooming hierarchy, emergent `ER5`/`ExR1` slow-wave sleep & Stage-2 `SHY` homeostasis, "
            "`Dm9` von Kries color constancy & dorsal skylight CX compass, defensive `LC9`/`LC31`/`DNp09` action "
            "selection, gut enteroendocrine macronutrients & `Nemuri` neuro-immunology, adult `JH`/`20E`/chill-coma/"
            "`Hsp70` physiology, sexually dimorphic female circuits, `0.820 mg` `57-DOF` Hill/Weis-Fogh/gaze/antennal "
            "`MuJoCo` biomechanics, 3D ethology arena & two-fly social dyads, 3-state optogenetics rig, and virtual "
            "bath pharmacology manager."
        ),
        "",
        "---",
        "",
        "## 1. Execution Configuration & Reproduction",
        "",
        "| Parameter | Value |",
        "| :--- | :--- |",
        "| FlyNet Version | `v1.5.0` |",
        f"| Connectome Preset | `{preset}` (`{num_neurons:,}` neurons) |",
        f"| Compute Device | `{device}` |",
        f"| Deterministic Seed | `{seed}` |",
        f"| Total Wall-Clock Runtime | `{total_elapsed_s:.2f} s` |",
        "| Pytest Verification Command | `pytest tests/test_r3_invivo_validation.py tests/test_r4_invivo_validation.py tests/test_r5_invivo_validation.py -v` |",
        "| Scorecard Regeneration Command | `python tests/test_r5_invivo_validation.py --write-docs` |",
        "",
        "---",
        "",
        "## 2. Benchmark Summary (B1–B24)",
        "",
        "| ID | Domain | Benchmark Test | Sub-Metrics | CPU Time | Status |",
        "| :--- | :--- | :--- | :---: | ---: | :---: |",
    ]

    for b in collector.benchmarks:
        sub_pass = sum(1 for m in b.metrics if m.passed)
        sub_tot = len(b.metrics)
        badge = "PASS" if b.passed else "FAIL"
        lines.append(
            f"| **{b.benchmark_id}** | {b.domain} | `{b.test_name}` | "
            f"`{sub_pass}/{sub_tot}` | `{b.elapsed_s:.2f} s` | **{badge}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Detailed Quantitative *In Vivo* Validation Matrix",
            "",
            "| ID | Circuit Metric | Published *In Vivo* Value | Tolerance Band | Measured FlyNet Value | Primary Citation | Status |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :---: |",
        ]
    )

    for m in all_metrics:
        badge = "PASS" if m.passed else "FAIL"
        lines.append(
            f"| **{m.benchmark_id}** | {m.metric} | {m.invivo_target} | "
            f"`{m.tolerance_band}` | `{m.measured}` | {m.citation} | **{badge}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Methodological Notes",
            "",
            "- **B1 (Unipolar T-Junction Electrotonics):** Under `MaleCNS v1.0` passive cell-body-fiber coupling (`g_cbf = 0.045 * C_soma`), dendritic-to-somatic glomerular DC transfer (`dV_soma / dV_dend`) lies directly in the Gouwens & Wilson (2009) `0.50–0.75` band, while somatic-to-dendritic transfer (`dV_dend / dV_soma`) reflects the asymmetric soma-vs-dendrite impedance divider (`R_soma > R_dend`) with monotonic attenuation `dV_soma > dV_dend > dV_siz > 0` and authentic backpropagating somatic spikelets.",
            "- **B2 (`lite_6k` Antennal Lobe Convergence):** Because `lite_6k` retains a subsampled fraction of peripheral ORNs per glomerulus (`6 / 74` `ORN_DM1` cells) relative to intact `fast_75k` / `full_malecns`, the `DM1_lPN` divisive-normalization assay drives the intact `lLN2F`/`lLN2P` GABAergic ALLN microcircuit at physiological broad-odor rates alongside `WorldAndNaturalRLPort` background odorant stimulation, confirming genuine `Rdl`-mediated lateral suppression and partial rescue under `10 uM` `picrotoxin` (sparing `GABA_B`).",
            "- **B4 (`Orb2` & `Radish` Kinetics):** Spaced (`4 x 2 s`, `6 s` ITI) and massed (`1 x 8 s`, `24 s` rest) consolidation protocols integrate the full 32-second molecular `CSW -> ERK -> CREB -> Orb2 / Radish` cascade at `dt_ms = 10.0` with `edge_update_interval_ms = 5`.",
            "- **B9 (`GtACR1` Dynamic `E_Cl`):** `GtACR1` binds dynamically to `engine.e_gaba_vec` (live `kazachoc` KCC Nernst `E_Cl`). Resting Cl- clamp potential is measured at resting membrane potential (`[-72, -62] mV`), and spike-silencing efficacy (`>= 90%`) is verified under suprathreshold synaptic drive in the presence of `250 uM` `picrotoxin`.",
            "- **B10 (`Ort` Histamine Sparing):** On `lite_6k` (where retinal `L1-L5` `w_ort` edges are absent and replaced by `CompoundEyeVisionPort`), `Ort` histamine (`tau = 1.6 ms`) immunity to `250 uM` `picrotoxin` is verified directly through the engine's `tau_gaba_vec < 3.0 ms` `Ort`-sparing branch alongside full `Rdl` vs. `GluCla` differential blockade.",
            "- **B11 (3D Volume-Transmission PDE Steady State):** Spatial decay length scales (`DA`, `5-HT`, `NO`, `OA`) and `dDAT`/`EG` perturbations are integrated to `15–20 s` steady state at `dt_ms = 5.0` (well within the explicit FTCS CFL limit, `CFL < 0.03 << 0.50`), while heterogeneous-`EG` mass conservation is verified over `1,000` continuous `1.0 ms` steps across both Brain and VNC compartments.",
            "- **B12 (Individual Connectome Checkpointing):** Cross-seed `.npz` checkpointing verifies exact `0.0` voltage, weight, and spike drift with `allow_pickle=False` when reloading an individualized organism (`individual_seed=777`) saved at prime timestamp `t = 27 ms` into a fresh baseline organism (`individual_seed=None`).",
            "- **B14 & B15 (Accelerated Endocrine, Immune & Thermal Time Scales):** Multi-hour physiological cascades (6 h Toll/IMD/Nemuri/Upd3 immune progression, 5 vs. 60 min chill-coma `[K+]_h` hyperkalemia & CCRT, and 37.5 min sublethal `36.5 C` `Hsp70` priming) use `viscera.endocrine_speedup` while keeping all neural/glial membrane and synaptic steps at exact `1.0 ms` biological resolution.",
            "- **B19 (`ER5` Slow-Wave Sleep & `SHY`):** Slow-wave `0.70–1.10 Hz` oscillations emerge biophysically from `ER5` `Dmca1D`/`dNR1`/`dSK` membrane and calcium dynamics without any exogenous wall-clock sine wave; Stage-2 `SHY` downscaling is tested across both Mushroom Body `KC -> MBON` weights (within `[w_init, w_max]`) and Pan-CNS `CX` plastic weights while confirming `< 1.0%` drift on consolidated `Orb2` prion LTM synapses.",
            "- **B20 (`Dm9` Color Constancy & Dorsal Skylight Compass):** Receptor-level von Kries gain adaptation and multi-columnar `Dm9` excitatory feedback are evaluated after `450 ms` chromatic equilibration (`tau_vK = 120 ms`) under a `3x` Green ambient illuminant shift (`enable_dm9_color_constancy=True` vs `False`); dorsal UV/Green skylight azimuth navigation is evaluated across `-60`, `0`, and `+60 deg` with zero `DRA` polarization input.",
            "- **B21 (Mechanosensory CS Load & Grooming Hierarchy):** Pure leg Campaniform Sensilla (`TrCS`/`fCS`/`tiCS`, `24` neurons in `lite_6k` with zero wing/neck `SApp`/`SNpp` contamination) are evaluated under physiological tripod stance loads (`~2.68 uN/leg`) and rapid unloading ramps (`3.5 -> 0.0 uN` over `8 ms`); aimed scratching and Corfas–Dudai habituation/dishabituation are evaluated with `body_dust == 0` alongside prime-timestamp `t = 27 ms` pickle-free `.npz` roundtrips.",
            "- **B22 (CX `PFL3`/`PFL2` Steering & Path-Integration Homing):** All `PFL3`/`PFL2`/`LAL010`/`DNa02`/`DNa03`/`PFNd`/`PFNv`/`hDeltaB` populations are resolved dynamically from `MaleCNS v1.0` without cache rebuilds; closed-loop `FlyArena3D` homing follows a `14.14 mm` L-shaped outbound excursion after sucrose re-zeroing at `(0, 0)`, paired with exact `0.0` no-goal drift verification.",
            "- **B23 (`LPi` `GluCla` Opponency, `LC11` Surround & Saccade Efference Copy):** Explicit 4-layer COBA `LPi` interneurons route opponent inhibition exclusively through `GluCla` (`g_glucl_nS`), cleanly separating `10 uM` `picrotoxin` (`Rdl`-selective `LC11` bar unmasking, `GluCla` spared) from `250 uM` `picrotoxin` (ND hyperpolarization & flicker-cancellation abolished); non-shunting gain-matched efference copy (`g_inh_ec <= 1.2 nS`) cancels voluntary saccade reafference while retaining bidirectional `+/-delta_omega` external perturbation sensitivity.",
            "- **B24 (`MVP2` Conflict Gating, `FBN` `RPE` & Metabolic Starvation Triage):** Hunger-modulated `PPL101 (MP1) -| MBON11 (MVP2) -| M4/M6` conflict gating, closed-loop `MBON -> CRE042/SMP353/354 -> DAN` Rescorla–Wagner `RPE` (Kamin blocking and reward-omission `PPL1` recruitment), and Plaçais/Chouhan metabolic `Orb2`/`Radish` triage and `KCa'b'-ap`/`KCa'b'-m` sleep switches execute on intact `MaleCNS v1.0` compartments with zero drift on unmodulated baseline protocols (`B3`/`B4`).",
            "",
            "---",
            "",
            "## 5. Primary Literature Citations",
            "",
            "- Allen, M. J. et al. (2006). Giant fiber escape system physiology. *J. Neurobiol.* 66.",
            "- Aso, Y. et al. (2019). Nitric oxide acts as a cotransmitter in a subset of dopaminergic neurons to diversify memory dynamics. *eLife* 8:e49257.",
            "- Azevedo, A. W. et al. (2020). A size principle for recruitment of *Drosophila* leg motor neurons. *eLife* 9:e56754.",
            "- Bainton, R. J. et al. (2000). Dopamine modulates acute responses to cocaine, nicotine and ethanol in *Drosophila*. *Curr. Biol.* 10:187–194.",
            "- Bennet-Clark, H. C. (1999). Resonators in insect sound production: how insect loud voices work. *J. Exp. Biol.* 202:3347–3357.",
            "- Bennett, J. E. M., Philippides, A. & Nowotny, T. (2021). Learning with reinforcement prediction errors in a model of the *Drosophila* mushroom body. *Nat. Commun.* 12:2569.",
            "- Bhandawat, V. et al. (2007). Sensory processing in the *Drosophila* antennal lobe increases reliability and separability of ensemble odor representations. *Nat. Neurosci.* 10:1474–1482.",
            "- Braun, J. et al. (2024). Descending networks transform command signals into population motor control. *Nature* 630:686–694.",
            "- Buchanan, S. M. et al. (2015). Neuronal control of locomotor handedness in *Drosophila*. *PNAS* 112:6700–6705.",
            "- Bushey, D., Tononi, G. & Cirelli, C. (2011). Sleep and synaptic homeostasis: structural evidence in *Drosophila*. *Science* 332:1576–1581.",
            "- Caron, S. J. C. et al. (2013). Random convergence of olfactory inputs in the *Drosophila* mushroom body. *Nature* 497:113–117.",
            "- Cellini, B. & Mongeau, J.-M. (2020). Active vision shapes and coordinates flight motor responses in flies. *PNAS* 117:23085–23095.",
            "- Chouhan, N. S. et al. (2021). Availability of food determines the need for sleep in memory consolidation. *Nature* 589:582–585.",
            "- Cohn, R., Morantte, I. & Ruta, V. (2015). Coordinated and compartmentalized neuromodulation shapes sensory processing in *Drosophila*. *Cell* 163:1742–1755.",
            "- Corfas, G. & Dudai, Y. (1989). Habituation and dishabituation of a cleaning reflex in normal and mutant *Drosophila*. *J. Neurosci.* 9:56–62.",
            "- Cragg, S. J. & Rice, M. E. (2004). DAncing past the DAT at a DA synapse. *Trends Neurosci.* 27:270–277.",
            "- Dallmann, C. J., Hoinville, T., Dürr, V. & Schmitz, J. (2017). A load-based mechanism for inter-leg coordination in insects. *Proc. R. Soc. B* 284:20171755.",
            "- Demir, M. et al. (2020). Walking *Drosophila* navigate complex plumes using stochastic decisions biased by the timing of odor encounters. *eLife* 9:e57524.",
            "- Dickinson, M. H. & Tu, M. S. (1997). The function of dipteran flight muscle. *Comp. Biochem. Physiol. A* 116:223–238.",
            "- Donlea, J. M. et al. (2018). Recurrent circuitry for balancing sleep need and sleep. *Neuron* 97:378–389.",
            "- Eschbach, C. et al. (2020). Recurrent architecture for adaptive regulation of learning in the insect brain. *Nat. Neurosci.* 23:544–555.",
            "- Felsenberg, J. et al. (2017). Re-evaluation of learned information in *Drosophila*. *Nature* 544:240–244.",
            "- Felsenberg, J. et al. (2018). Integration of parallel opposing memories underlies memory extinction. *Cell* 175:709–722.",
            "- Fenk, L. M., Kim, A. J. & Maimon, G. (2021). Suppression of motion vision during course-changing, but not course-stabilizing, navigational turns. *Curr. Biol.* 31:4608–4619.",
            "- Gouwens, N. W. & Wilson, R. I. (2009). Signal propagation in *Drosophila* central neurons. *J. Neurosci.* 29:6239–6249.",
            "- Govorunova, E. G. et al. (2015). Natural light-gated anion channels: A family of microbial rhodopsins for advanced optogenetics. *Science* 349:647–650.",
            "- Green, J. et al. (2017). A neural circuit architecture for angular integration in *Drosophila*. *Nature* 546:101–106.",
            "- Gu, H. & O'Dowd, D. K. (2006). Cholinergic synaptic transmission in adult *Drosophila* Kenyon cells in situ. *J. Neurosci.* 26:265–272.",
            "- Hampel, S. et al. (2015). A neural command circuit for grooming movement control. *eLife* 4:e08758.",
            "- Hampel, S. et al. (2020). Distinct subpopulations of mechanosensory chordotonal organ neurons elicit grooming of the fruit fly antennae. *eLife* 9:e59976.",
            "- Handler, A. et al. (2019). Distinct dopamine receptor pathways underlie the temporal sensitivity of associative learning. *Cell* 178:60–75.",
            "- Heath, S. L. et al. (2020). Circuit mechanisms underlying chromatic encoding in *Drosophila* photoreceptors. *Curr. Biol.* 30:264–275.",
            "- Hige, T. et al. (2015). Heterosynaptic plasticity underlies aversive olfactory learning in *Drosophila*. *Neuron* 88:985–998.",
            "- Hill, A. V. (1938). The heat of shortening and the dynamic constants of muscle. *Proc. R. Soc. Lond. B* 126:136–195.",
            "- Hindmarsh Sten, T. et al. (2021). Sexual arousal gates visual processing during *Drosophila* courtship. *Nature* 595:549–553.",
            "- Inagaki, H. K. et al. (2014). Optogenetic control of *Drosophila* using a red-shifted channelrhodopsin reveals experience-dependent influences on courtship. *Nat. Methods* 11:325–332.",
            "- Ishimoto, H., Sakai, T. & Kitamoto, T. (2009). Ecdysone signaling regulates the formation of long-term courtship memory in adult *Drosophila melanogaster*. *PNAS* 106:6381–6386.",
            "- Keleş, M. F. & Frye, M. A. (2017). Object-detecting neurons in *Drosophila*. *Curr. Biol.* 27:680–687.",
            "- Kim, A. J., Fitzgerald, J. K. & Maimon, G. (2015). Cellular evidence for efference copy in *Drosophila* visuomotor processing. *Science* 348:1113–1117.",
            "- Kim, I. S. & Dickinson, M. H. (2017). Idiothetic path integration in the fruit fly *Drosophila melanogaster*. *Curr. Biol.* 27:2227–2238.",
            "- Klapoetke, N. C. et al. (2014). Independent optical excitation of distinct neural populations. *Nat. Methods* 11:338–346.",
            "- Klapoetke, N. C. et al. (2017). Ultra-selective looming detection from radial motion opponency. *Nature* 551:237–241.",
            "- Kohl, J. et al. (2013). A bidirectional circuit switch reroutes pheromone signals in male and female brains. *Cell* 155:1610–1623.",
            "- Krapp, H. G. & Hengstenberg, R. (1996). Estimation of self-motion by optic flow processing in single visual interneurons. *Nature* 384:463–466.",
            "- Krebs, R. A. & Feder, M. E. (1998). Hsp70 and larval thermotolerance in *Drosophila melanogaster*: how much is enough and when is more too much? *J. Insect Physiol.* 44:1091–1101.",
            "- Kuo, T.-H. & Williams, J. A. (2014). Increased sleep promotes survival during a bacterial infection in *Drosophila*. *Sleep* 37:1077–1086.",
            "- Lehmann, F.-O., Sane, S. P. & Dickinson, M. H. (2005). The aerodynamic effects of wing-wing interaction in flapping insect wings. *J. Exp. Biol.* 208:3075–3092.",
            "- Lemaitre, B. & Hoffmann, J. (2007). The host defense of *Drosophila melanogaster*. *Annu. Rev. Immunol.* 25:697–743.",
            "- Lin, H.-H. et al. (2016). Hormonal modulation of pheromone detection enhances male courtship success. *Neuron* 90:1272–1285.",
            "- Lin, J. Y. et al. (2013). ReaChR: a red-shifted variant of channelrhodopsin enables deep transcranial optogenetic excitation. *Nat. Neurosci.* 16:1499–1508.",
            "- Lindsay, T. et al. (2017). Optogenetic analysis of synaptic transmission in the *Drosophila* flight steering system. *Curr. Biol.* 27.",
            "- Linneweber, G. A. et al. (2020). A neurodevelopmental origin of behavioral individuality in the *Drosophila* visual system. *Science* 367:1112–1119.",
            "- Liu, W. W. & Wilson, R. I. (2013). Glutamate is an inhibitory neurotransmitter in the *Drosophila* olfactory system. *PNAS* 110:10294–10299.",
            "- Lu, J. et al. (2022). Transforming representations of movement from body- to world-centric space. *Nature* 601:98–104.",
            "- Lyu, C., Abbott, L. F. & Maimon, G. (2022). Building an allocentric travelling direction signal via vector computation. *Nature* 601:92–97.",
            "- MacMillan, H. A. et al. (2015). Parallel ionoregulatory adjustments underlie phenotypic plasticity and evolution of *Drosophila* cold tolerance. *J. Exp. Biol.* 218:423–432.",
            "- Majumdar, A. et al. (2012). Critical role of amyloid-like oligomers of *Drosophila* Orb2 in the persistence of memory. *Cell* 148:515–529.",
            "- Manzo, A. et al. (2012). Motor neurons controlling fluid ingestion in *Drosophila*. *PNAS* 109:6307–6312.",
            "- Mauss, A. S. et al. (2015). Neural circuit to integrate opposing motions in the visual field. *Cell* 162:351–362.",
            "- Melis, J. M. et al. (2024). Machine learning reveals the control mechanics of an insect wing hinge. *Nature* 628:795–803.",
            "- Modi, M. N., Shuai, Y. & Turner, G. C. (2020). The *Drosophila* mushroom body: from architecture to algorithm in a learning circuit. *Annu. Rev. Neurosci.* 43:465–484.",
            "- Mohammad, F. et al. (2017). Optogenetic inhibition of behavior with anion channelrhodopsins. *Nat. Methods* 14:271–274.",
            "- Mussells Pires, P. et al. (2024). Converting an allocentric goal into an egocentric steering signal. *Nature* 626:808–818.",
            "- Nagel, G. et al. (2003). Channelrhodopsin-2, a directly light-gated cation-selective membrane channel. *PNAS* 100:13940–13945.",
            "- Olsen, S. R. & Wilson, R. I. (2008). Lateral presynaptic inhibition mediates gain control in an olfactory circuit. *Nature* 452:956–960.",
            "- Olsen, S. R. et al. (2010). Divisive normalization in olfactory population codes. *Neuron* 66:287–299.",
            "- Owen, S. F. et al. (2019). Thermal constraints on in vivo optogenetic manipulations. *Nat. Neurosci.* 22:1061–1065.",
            "- Pagani, M. R. et al. (2009). Phosphatase SHP2 regulates the spacing effect for long-term memory induction. *Cell* 139:186–198.",
            "- Perisse, E. et al. (2016). Aversive learning and appetitive motivation toggle feed-forward inhibition in the *Drosophila* mushroom body. *Neuron* 90:1086–1099.",
            "- Plaçais, P.-Y. et al. (2012). Slow oscillations in two pairs of dopaminergic neurons gate long-term memory formation in *Drosophila*. *Nat. Neurosci.* 15:592–599.",
            "- Plaçais, P.-Y. & Preat, T. (2013). To favor survival under food shortage, the brain disables costly memory. *Science* 339:440–442.",
            "- Raccuglia, D. et al. (2019). Network-specific synchronization of electrical slow-wave oscillations regulates sleep drive in *Drosophila*. *Curr. Biol.* 29:3611–3621.",
            "- Sancer, G. et al. (2019). Modality-specific circuits for skylight orientation in the fly visual system. *Curr. Biol.* 29:2812–2825.",
            "- Sapkal, N. et al. (2024). Neural circuit mechanisms underlying context-specific halting in *Drosophila*. *Nature* 634:191–200.",
            "- Sayin, S. et al. (2019). A neural circuit arbitrates between persistence and withdrawal in hungry *Drosophila*. *Neuron* 104:544–558.",
            "- Schnell, B. et al. (2010). Processing of horizontal optic flow in three visual interneurons of the *Drosophila* brain. *J. Neurophysiol.* 103:1646–1657.",
            "- Schretter, C. E. et al. (2020). Cell types and neuronal circuitry underlying female aggression in *Drosophila*. *eLife* 9:e58942.",
            "- Seeds, A. M. et al. (2014). A suppression hierarchy among competing motor programs drives sequential grooming in *Drosophila*. *eLife* 3:e02951.",
            "- Seelig, J. D. & Jayaraman, V. (2015). Neural dynamics for landmark orientation and angular path integration. *Nature* 521:186–191.",
            "- Shin, M., Copeland, J. M. & Venton, B. J. (2020). Real-time measurement of stimulated dopamine release in compartments of the adult *Drosophila melanogaster* mushroom body. *Anal. Chem.* 92:14398–14407.",
            "- Siju, K. P. et al. (2020). Valence and state-dependent population coding in dopaminergic neurons in the fly mushroom body. *Curr. Biol.* 30:2104–2115.",
            "- Springer, M. & Nawrot, M. P. (2021). A mechanistic model for reward prediction and extinction learning in the fruit fly. *eNeuro* 8:ENEURO.0549-20.2021.",
            "- Steck, K. et al. (2018). Internal amino acid state modulates yeast taste neurons to support protein homeostasis in *Drosophila*. *eLife* 7:e31625.",
            "- Stone, T. et al. (2017). An anatomically constrained model for path integration in the bee brain. *Curr. Biol.* 27:3069–3085.",
            "- Suver, M. P. et al. (2012). Octopamine neurons mediate flight-induced modulation of visual processing in *Drosophila*. *Curr. Biol.* 22:2294–2302.",
            "- Suver, M. P. et al. (2023). Active antennal movements in *Drosophila* support wind-direction sensing. *Curr. Biol.* 33:1322–1334.",
            "- Tanaka, R. & Clark, D. A. (2020). Object-displacement-sensitive visual neurons drive freezing in *Drosophila*. *Curr. Biol.* 30:2532–2550.",
            "- Tanouye, M. A. & Wyman, R. J. (1980). Motor outputs of giant nerve fiber in *Drosophila*. *J. Neurophysiol.* 44:405–421.",
            "- Toda, H. et al. (2019). A sleep-inducing gene, *nemuri*, links sleep and immune function in *Drosophila*. *Science* 363:509–515.",
            "- Turner, G. C. et al. (2008). Olfactory representations by *Drosophila* mushroom body neurons. *J. Neurophysiol.* 99:734–746.",
            "- Vandervorst, P. & Ghysen, A. (1980). Genetic control of sensory connections in *Drosophila*. *Nature* 286:65–67.",
            "- Wang, F. et al. (2020). Neural circuitry linking mating and egg laying in *Drosophila* females. *Nature* 579:101–105.",
            "- Wang, K. et al. (2021). Neural circuit mechanisms of sexual receptivity in *Drosophila* females. *Nature* 589:577–581.",
            "- Warmke, J. W. et al. (1997). Functional expression of *Drosophila* para sodium channels. *J. Gen. Physiol.* 110:119–133.",
            "- Warren, T. L., Giraldo, Y. M. & Dickinson, M. H. (2019). Celestial navigation in *Drosophila*. *J. Exp. Biol.* 222:jeb186148.",
            "- Westeinde, E. A. et al. (2024). Transforming a head-direction signal into a goal-oriented steering command. *Nature* 626:819–826.",
            "- Worrell, J. W. & Levine, R. B. (2008). Characterization of voltage-dependent Ca2+ currents in identified *Drosophila* motoneurons in situ. *J. Neurophysiol.* 100:868–878.",
            "- Yapici, N. et al. (2008). A receptor that mediates the post-mating switch in *Drosophila* reproductive behaviour. *Nature* 451:33–37.",
            "- Yapici, N. et al. (2016). A taste circuit that regulates ingestion by integrating food and hunger signals. *Cell* 165:715–729.",
            "- Zacarias, R. et al. (2018). Speed dependent descending control of freezing behavior in *Drosophila melanogaster*. *Nat. Commun.* 9:3650.",
            "- Zill, S., Schmitz, J. & Büschges, A. (2004). Load sensing and control of posture and locomotion. *Arthropod Struct. Dev.* 33:273–297.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Explicit CLI Entrypoint (`--write-docs` runs unified B1-B24 scorecard)
# ---------------------------------------------------------------------------


def run_all_benchmarks(*, write_docs: bool = False, docs_path: Path | None = None) -> ScorecardCollector:
    """Execute all 24 quantitative *in vivo* benchmarks (B1-B24) and optionally emit `docs/VALIDATION.md`."""
    import test_r3_invivo_validation as r3
    import test_r4_invivo_validation as r4

    t_all = time.perf_counter()
    eng = _make_base_engine()
    collector = ScorecardCollector()

    with tempfile.TemporaryDirectory(prefix="flynet_val_v150_") as tmp_dir:
        tmp = Path(tmp_dir)
        runners: list[tuple[str, Callable[[], None]]] = [
            # B1-B10 (v1.3.0 core biophysics, circuits, optogenetics & pharmacology)
            ("B1", lambda: r3.test_b01_unipolar_alpn_biophysics(eng, collector)),
            ("B2", lambda: r3.test_b02_al_orn_pn_divisive_normalization(eng, collector)),
            ("B3", lambda: r3.test_b03_mb_sparsity_forward_ltd_backward_relief_3iy(eng, collector)),
            ("B4", lambda: r3.test_b04_mb_spaced_vs_massed_ltm_arm(eng, collector)),
            ("B5", lambda: r3.test_b05_cx_epg_compass_fwhm_dark_persistence(eng, collector)),
            ("B6", lambda: r3.test_b06_leg_mn_henneman_sif_recruitment(eng, collector)),
            ("B7", lambda: r3.test_b07_giant_fiber_latencies_ff_and_pharmacology(eng, collector)),
            ("B8", lambda: r3.test_b08_flight_wbf_lift_steering_and_octopamine(eng, collector)),
            ("B9", lambda: r3.test_b09_optogenetics_3state_cuticle_and_heating(eng, collector)),
            ("B10", lambda: r3.test_b10_pharmacology_selectivity_washout_and_ckpt(eng, collector, tmp)),
            # B11-B20 (v1.4.0 expanded whole-organism neuroethology & physiology)
            ("B11", lambda: r4.test_b11_3d_spatial_neuromodulation_length_scales(eng, collector)),
            ("B12", lambda: r4.test_b12_developmental_individuality_and_handedness(eng, collector, tmp)),
            ("B13", lambda: r4.test_b13_sez_cibarial_cpg_and_dn_an_coordination(eng, collector)),
            ("B14", lambda: r4.test_b14_gut_ee_macronutrients_and_nemuri_immune_sleep(eng, collector)),
            ("B15", lambda: r4.test_b15_adult_jh_20e_chill_coma_and_hsp70_priming(eng, collector)),
            ("B16", lambda: r4.test_b16_hill_muscle_clap_fling_gaze_and_antennae(eng, collector)),
            ("B17", lambda: r4.test_b17_female_dimorphic_courtship_rejection_oviposition_aggression(eng, collector)),
            ("B18", lambda: r4.test_b18_3d_ethology_arena_and_two_fly_social_dyad(eng, collector)),
            ("B19", lambda: r4.test_b19_er5_slow_wave_sleep_and_shy_homeostasis(eng, collector)),
            ("B20", lambda: r4.test_b20_color_constancy_skylight_and_defensive_choice(eng, collector)),
            # B21-B24 (v1.5.0 mechanosensory CS/grooming, CX steering/homing, LPi/LC11/EC & MB conflict/RPE/triage)
            ("B21", lambda: test_b21_mechanosensory_cs_load_and_grooming_hierarchy(eng, collector, tmp)),
            ("B22", lambda: test_b22_cx_goal_steering_velocity_and_homing(eng, collector, tmp)),
            ("B23", lambda: test_b23_lpi_opponency_lc11_binocular_flow_and_efference_copy(eng, collector, tmp)),
            ("B24", lambda: test_b24_mb_mvp2_conflict_fbn_rpe_and_starvation_triage(eng, collector, tmp)),
        ]
        for bid, fn in runners:
            fn()
            rec = collector.benchmarks[-1]
            status = "PASS" if rec.passed else "FAIL"
            print(
                f"[{status}] {bid:3s} {rec.domain:44s} "
                f"({sum(m.passed for m in rec.metrics)}/{len(rec.metrics)} metrics, {rec.elapsed_s:.2f}s)",
                flush=True,
            )

    total_s = time.perf_counter() - t_all
    n_pass = sum(1 for b in collector.benchmarks if b.passed)
    all_m = [m for b in collector.benchmarks for m in b.metrics]
    m_pass = sum(1 for m in all_m if m.passed)
    print(
        f"\nUnified v1.5.0 Scorecard complete: {n_pass}/{len(collector.benchmarks)} benchmarks "
        f"({m_pass}/{len(all_m)} sub-metrics) passed in {total_s:.2f}s.",
        flush=True,
    )

    if write_docs:
        out_path = (
            docs_path
            if docs_path is not None
            else (Path(__file__).resolve().parents[1] / "docs" / "VALIDATION.md")
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        md = render_v150_markdown(
            collector,
            num_neurons=eng.num_neurons,
            total_elapsed_s=total_s,
            preset=PRESET,
            device=DEVICE,
            seed=SEED,
        )
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote unified validation scorecard to {out_path.name} ({out_path.stat().st_size} bytes).", flush=True)

    return collector


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run FlyNet v1.5.0 unified B1-B24 quantitative in vivo validation scorecard."
    )
    parser.add_argument(
        "--write-docs",
        action="store_true",
        help="Write generated unified Markdown scorecard (B1-B24) to docs/VALIDATION.md.",
    )
    parser.add_argument(
        "--docs-path",
        type=Path,
        default=None,
        help="Optional override output path for the Markdown scorecard.",
    )
    args = parser.parse_args(argv)
    collector = run_all_benchmarks(write_docs=args.write_docs, docs_path=args.docs_path)
    return 0 if all(b.passed for b in collector.benchmarks) else 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
