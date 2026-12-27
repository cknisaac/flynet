"""Mechanosensory Bristles, Campaniform Sensilla Load Feedback & Grooming Suppression Hierarchy Suite.

Covers all four validation domains:
  - B21a: 5-zone Seeds (2014) suppression hierarchy, nested 6.2 Hz / 0.46 Hz sweep/leg-rub CPG,
          T2 thorax grooming, DNg12_a..h resolution, and anterior vs posterior DN selectivity.
  - B21b: Pure leg Campaniform Sensilla (TrCS/fCS/tiCS; zero wing/neck SApp contamination),
          physiological tripod stance load coding vs silent air swing, positive Tr_dep boost,
          and loaded Tr_lev suppression vs CS ablation.
  - B21c: Dallmann (2017) unloading-triggered stance-to-swing onset ([12, 45] ms),
          stance-duration reduction vs held load, and CS-ablated premature loaded lift-offs.
  - B21d: 10-site bilateral somatotopic bristle aimed scratching (T1/T2/T3 with body_dust == 0),
          Corfas & Dudai (1989) site-specific habituation & heterotypic dishabituation,
          sharp-impact escape drive, v1.4.0 backward checkpoint load, and exact 0.0-drift .npz roundtrip.
"""
from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import torch

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.data.loader import load_preset_tables
from flynet.inputs.world_and_rl import BRISTLE_SITES_10, WorldAndNaturalRLPort
from flynet.outputs.mujoco_body import LEG_NAMES_6, MuJoCoFlyBodyPort
from flynet.outputs.vnc_motor import HeadlessVNCMotorPort


_CONTAMINANT_CS_PREFIXES = (
    "SApp01", "SApp02", "SApp03", "SApp05", "SApp06", "SApp07", "SApp08", "SApp15",
    "SNpp20", "SNpp24", "SNpp34",
)


def _make_lite_engine() -> MaleCNSEngine:
    return MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, seed=42)


# ---------------------------------------------------------------------------
# B21a: 5-Zone Grooming Suppression Hierarchy, Nested CPG, T2 Thorax & DNs
# ---------------------------------------------------------------------------

def test_b21a_grooming_hierarchy_nested_cpg_t2_thorax_and_dn_selectivity() -> None:
    eng = _make_lite_engine()
    port = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain", seed=42)
    vnc = HeadlessVNCMotorPort(engine=eng, seed=42)

    # 1. Hard biomechanical invariants & full DNg12_a..h resolution (disjoint from groom_post)
    audit = port.mass_audit()
    assert audit["total_dofs"] == 57
    assert abs(audit["total_fly_mg"] - 0.8200) < 1e-4

    for p_obj, idx_map in ((port, port._aux_indices), (vnc, vnc._eff_indices)):
        g_ant = set(idx_map["groom_ant"].tolist())
        g_post = set(idx_map["groom_post"].tolist())
        assert len(g_ant) == 22, f"{type(p_obj).__name__}: expected 22 anterior groom DNs in lite_6k, got {len(g_ant)}"
        assert len(g_post) == 6, f"{type(p_obj).__name__}: expected 6 posterior groom DNs in lite_6k, got {len(g_post)}"
        assert g_ant.isdisjoint(g_post), "Anterior and posterior grooming DN sets must be strictly disjoint!"
        ant_types = {eng.cell_types[i] for i in g_ant}
        for req in ("DNg62", "DNge078", "DNg11", "DNg12_a", "DNg12_c", "DNg12_d", "DNg12_e", "DNg12_h"):
            assert req in ant_types, f"Missing {req} in groom_ant binding: {sorted(ant_types)}"

    # 2. Zero walking-rate false positives in bound mode (spiking T1/T3 MNs with 0 dust and silent groom DNs)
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
    n = eng.num_neurons
    for t_ms in range(40):
        sp = np.zeros(n, dtype=np.float32)
        if t_ms % 5 == 0:
            sp[t1_t3_mns] = 1.0
        out_walk = port.step_1ms(sp, inject_proprioception=False)
    assert out_walk.body_pose["groom_active_zone"] == -1
    assert float(np.max(out_walk.body_pose["groom_zone_activity_5"])) < 1e-4

    # 3. Strict 5-zone Seeds (2014) serial unlock order E(0) > A(1) > Ab(2) > W(3) > T(4) + posterior leak < 0.15x
    port_ub = MuJoCoFlyBodyPort(mode="mujoco_terrain", seed=42)
    port_ub.set_body_dust([0.75, 0.75, 0.75, 0.75, 0.75])

    # Run first 4500 ms on eyes/head (holding dust level or watching natural clearance) to measure nested CPG!
    ft_t1_trace: list[float] = []
    bout_modes: list[str] = []
    max_post_leak_ratio = 0.0
    for t_ms in range(4400):
        # Keep eyes dusted during nested CPG frequency measurement (first 4400 ms covers ~2 full 0.46 Hz bout cycles)
        port_ub._body_dust_5[:] = [0.75, 0.75, 0.75, 0.75, 0.75]
        out_cpg = port_ub.step_1ms()
        bp = out_cpg.body_pose
        ft_t1_trace.append(float(port_ub.data.qpos[port_ub._ft_q[0]]))
        bout_modes.append(str(bp["groom_bout_mode"]))
        if t_ms >= 80:
            g5 = np.asarray(bp["groom_zone_activity_5"], dtype=np.float64)
            assert bp["groom_active_zone"] == 0
            leak = float(np.max(g5[1:])) / max(1e-6, float(g5[0]))
            max_post_leak_ratio = max(max_post_leak_ratio, leak)

    assert max_post_leak_ratio < 0.15, f"Posterior leak ratio must be < 0.15x active zone, got {max_post_leak_ratio:.4f}"

    # Measure fast stroke frequency during initial sweep bout (t = 100..1050 ms -> ~0.95 s sweep window)
    seg = np.asarray(ft_t1_trace[100:1050], dtype=np.float64)
    seg = seg - np.mean(seg)
    crossings = np.where((seg[:-1] <= 0.0) & (seg[1:] > 0.0))[0]
    assert len(crossings) >= 4, f"Expected >= 4 upward sweep crossings in 0.95 s, got {len(crossings)}"
    mean_period_s = float(np.mean(np.diff(crossings))) * 0.001
    stroke_hz = 1.0 / mean_period_s
    assert 5.0 <= stroke_hz <= 7.5, f"Fast stroke frequency must be in [5.0, 7.5] Hz, got {stroke_hz:.2f} Hz"

    # Measure slow sweep <-> leg_rub bout alternation frequency over 4.4 s
    sweep_flags = np.array([1 if m == "sweep" else 0 for m in bout_modes[80:]], dtype=np.int32)
    transitions = np.where((sweep_flags[:-1] == 0) & (sweep_flags[1:] == 1))[0]
    assert "sweep" in bout_modes[80:] and "leg_rub" in bout_modes[80:], "Must alternate between sweep and leg_rub modes!"
    assert len(transitions) >= 2, f"Expected >= 2 slow bout cycles in 4.32 s, saw {len(transitions)} rises"
    bout_period_s = float(np.mean(np.diff(transitions))) * 0.001
    bout_hz = 1.0 / bout_period_s
    assert 0.30 <= bout_hz <= 0.65, f"Slow sweep/leg-rub bout frequency must be in [0.30, 0.65] Hz, got {bout_hz:.3f} Hz"

    # 4. Natural 5/5 serial unlock order E(0) -> A(1) -> Ab(2) -> W(3) -> T(4) + T2 thorax recruitment!
    port_ub.reset()
    port_ub.set_body_dust([0.22, 0.22, 0.22, 0.22, 0.22])
    unlock_order: list[int] = []
    t2_thorax_angles: list[float] = []
    thorax_anchor_contacts: list[int] = []
    prev_dust = port_ub._body_dust_5.copy()
    for _ in range(9000):
        out_s = port_ub.step_1ms()
        bp = out_s.body_pose
        z_act = int(bp["groom_active_zone"])
        if z_act >= 0 and (not unlock_order or unlock_order[-1] != z_act):
            if z_act not in unlock_order:
                unlock_order.append(z_act)
        # Verify strictly at most z_act loses dust on any step
        cur_dust = np.asarray(bp["body_dust_5"], dtype=np.float64)
        if z_act >= 0:
            for z_other in range(5):
                if z_other != z_act:
                    assert cur_dust[z_other] >= prev_dust[z_other] - 1e-12, (
                        f"Zone {z_other} cleared prematurely while zone {z_act} was active!"
                    )
        prev_dust = cur_dust
        if z_act == 4:
            t2_thorax_angles.append(float(port_ub.data.qpos[port_ub._ft_q[1]]))
            thorax_anchor_contacts.append(int(np.sum(out_s.leg_contacts[[0, 2, 4, 5]])))
        if float(np.max(cur_dust)) < 0.03 and len(unlock_order) == 5:
            break

    assert unlock_order == [0, 1, 2, 3, 4], f"Expected strict 5/5 serial unlock order [0,1,2,3,4], got {unlock_order}"
    assert len(t2_thorax_angles) > 40
    t2_excursion = max(t2_thorax_angles) - min(t2_thorax_angles)
    assert t2_excursion > 0.15, f"Thorax grooming (zone 4) must recruit T2 leg sweep >0.15 rad, got {t2_excursion:.3f}"
    # Skip initial 25 ms zone-3->zone-4 posture transfer window while T3 settles onto substrate
    settled_anchors = thorax_anchor_contacts[25:]
    assert len(settled_anchors) > 15 and min(settled_anchors) >= 3, (
        f"Thorax T2 grooming must maintain >=3 anchor contacts once settled, min={min(settled_anchors) if settled_anchors else -1}"
    )

    # 5. Live CNS anterior vs posterior DN selectivity >= 3.0x (and HeadlessVNCMotorPort body_pose export)
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)
    eng.reset_state()
    port.reset()
    vnc.reset()
    port.set_body_dust([0.75, 0.75, 0.75, 0.75, 0.75])
    ant_rates_p1, post_rates_p1 = [], []
    for t_ms in range(180):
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
        out_v = vnc.step_1ms(sp, engine=eng, inject_proprioception=False)
        if t_ms >= 80:
            ant_rates_p1.append(out_p.body_pose["groom_ant_rate_hz"])
            post_rates_p1.append(out_p.body_pose["groom_post_rate_hz"])
    assert "groom_ant_rate_hz" in out_v.body_pose and "groom_post_rate_hz" in out_v.body_pose
    ant_mean_p1 = float(np.mean(ant_rates_p1))
    post_mean_p1 = float(np.mean(post_rates_p1))
    ant_sel_ratio = ant_mean_p1 / max(0.5, post_mean_p1)
    assert ant_mean_p1 > 15.0 and ant_sel_ratio >= 3.0, (
        f"Anterior grooming must suppress posterior DNs (>=3.0x): ant={ant_mean_p1:.1f} Hz, post={post_mean_p1:.1f} Hz, ratio={ant_sel_ratio:.2f}x"
    )

    # Clear head/antennae dust -> posterior DNs unlock and dominate anterior DNs (>= 3.0x)
    eng.reset_state()
    port.reset()
    port.set_body_dust([0.0, 0.0, 0.75, 0.75, 0.75])
    ant_rates_p2, post_rates_p2 = [], []
    for t_ms in range(180):
        d5 = port._body_dust_5
        wp.step_1ms(
            eng,
            head_dust=float(d5[0]),
            abdomen_dust=float(d5[2]),
            wing_dust=float(d5[3]),
            thorax_dust=float(d5[4]),
        )
        sp = eng.step_1ms()
        out_p2 = port.step_1ms(sp, engine=eng, inject_proprioception=True)
        if t_ms >= 80:
            ant_rates_p2.append(out_p2.body_pose["groom_ant_rate_hz"])
            post_rates_p2.append(out_p2.body_pose["groom_post_rate_hz"])
    ant_mean_p2 = float(np.mean(ant_rates_p2))
    post_mean_p2 = float(np.mean(post_rates_p2))
    post_sel_ratio = post_mean_p2 / max(0.5, ant_mean_p2)
    assert post_mean_p2 > 15.0 and post_sel_ratio >= 3.0, (
        f"Posterior grooming must selectively recruit groom_post DNs (>=3.0x): post={post_mean_p2:.1f} Hz, ant={ant_mean_p2:.1f} Hz, ratio={post_sel_ratio:.2f}x"
    )


# ---------------------------------------------------------------------------
# B21b: Pure Leg CS (TrCS/fCS/tiCS) Stance Load Coding & Force Reinforcement
# ---------------------------------------------------------------------------

def test_b21b_pure_leg_cs_load_coding_depressor_boost_and_levator_suppression() -> None:
    eng = _make_lite_engine()
    mj = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain", enable_cs_feedback=True, seed=42)
    vnc = HeadlessVNCMotorPort(engine=eng, enable_cs_feedback=True, seed=42)

    # 1. Zero wing/neck SApp/non-leg SNpp contamination in ch7 across BOTH MuJoCo & HeadlessVNC ports
    for p_obj in (mj, vnc):
        total_cs = 0
        for leg_i in range(6):
            cs_idx = p_obj._leg_cs_idx_per_leg[leg_i]
            total_cs += int(cs_idx.size)
            for nid in cs_idx:
                ct = eng.cell_types[int(nid)]
                toks = [t.strip() for t in ct.split(",") if t.strip()]
                for tok in toks:
                    assert not any(tok.startswith(pref) for pref in _CONTAMINANT_CS_PREFIXES), (
                        f"Contaminant {ct} leaked into {LEG_NAMES_6[leg_i]} cs_load on {type(p_obj).__name__}!"
                    )
        assert total_cs == 24, f"Expected exact 24 pure leg CS neurons in lite_6k, got {total_cs}"

    # Verify fast_75k purity too if preset is cached locally
    try:
        t75, _ = load_preset_tables("fast_75k")
        class _Mini75:
            def __init__(self, tables: dict[str, Any]) -> None:
                self.tables_np = tables
                self.cell_types = [str(x) for x in tables["cell_types"]]
            def get_leg_sn_channels(self) -> dict[str, dict[str, np.ndarray]]:
                sn_l, sn_c = self.tables_np["sn_leg_id"], self.tables_np["sn_chan_id"]
                return {
                    lg: {"cs_load": np.where((sn_l == li) & (sn_c == 7))[0].astype(np.int64)}
                    for li, lg in enumerate(LEG_NAMES_6)
                }
        m75 = _Mini75(t75)
        v75 = HeadlessVNCMotorPort(engine=m75)
        tot75 = sum(int(arr.size) for arr in v75._leg_cs_idx_per_leg)
        raw75 = sum(int(arr.size) for arr in m75.get_leg_sn_channels().values() for arr in arr.values())
        assert tot75 == 60, f"Expected exact 60 pure leg CS neurons in fast_75k ch7 (121 SApp/SNpp stripped), got {tot75}"
        assert raw75 - tot75 == 121, f"Expected exact 121 wing/neck contaminants stripped in fast_75k, got {raw75 - tot75}"
        for arr in v75._leg_cs_idx_per_leg:
            for nid in arr:
                ct = m75.cell_types[int(nid)]
                assert not any(t.strip().startswith(pref) for t in ct.split(",") for pref in _CONTAMINANT_CS_PREFIXES)
    except FileNotFoundError:
        pass

    # 2. Physiological tripod stance (~2.68 uN/leg) CS firing [35, 130] Hz vs airborne swing < 5 Hz
    #    Lift tripod B ([1: T2_L, 2: T1_R, 5: T3_R]) so tripod A ([0: T1_L, 3: T2_R, 4: T3_L]) carries ~2.68 uN/leg!
    mj.reset()
    tripod_a = [0, 3, 4]
    tripod_b = [1, 2, 5]
    lev_b = np.zeros(6, dtype=np.float64)
    lev_b[tripod_b] = 2.0
    for _ in range(40):
        out_tri = mj.step_1ms(mn_spikes={"Tr_lev": lev_b}, inject_proprioception=False)
    tripod_forces = mj.ground_forces_uN[tripod_a]
    tripod_cs_hz = mj.receptor_rates_hz_6x10[tripod_a, 7]
    air_cs_hz = mj.receptor_rates_hz_6x10[tripod_b, 7]
    assert float(np.mean(tripod_forces)) > 2.0, f"Tripod A must carry ~2.7 uN/leg, got {tripod_forces}"
    assert 35.0 <= float(np.mean(tripod_cs_hz)) <= 130.0, (
        f"Tripod stance CS rate must be in [35, 130] Hz, got {tripod_cs_hz}"
    )
    assert float(np.mean(air_cs_hz)) < 5.0, f"Airborne swing CS rate must be < 5 Hz, got {air_cs_hz}"
    assert float(np.mean(out_tri.body_pose["cs_tr_strain_6"][tripod_a])) > 0.35
    assert float(np.mean(out_tri.body_pose["cs_stance_reinforce_6"][tripod_a])) > 0.35

    # Also verify live MaleCNSEngine SNpp53 spiking rate under tripod stance conductance vs air
    eng.reset_state()
    g_tri = float(np.mean(mj.g_mech_6x10[tripod_a, 7]))
    t1l_cs = mj._leg_cs_idx_per_leg[0]
    sp_tri = 0
    for _ in range(200):
        eng.add_external_conductance(t1l_cs, g_exc_nS=g_tri)
        sp_tri += int(eng.step_1ms().numpy()[t1l_cs].sum())
    hz_tri_cns = sp_tri / (len(t1l_cs) * 0.2)
    assert 35.0 <= hz_tri_cns <= 130.0, f"Live CNS SNpp53 tripod rate must be in [35, 130] Hz, got {hz_tri_cns:.1f} Hz"

    # 3. Positive Tr_dep stance torque boost [+18%, +45%] & loaded Tr_lev suppression >= 70% vs CS-ablated control!
    def _measure_loaded_torques(cs_enabled: bool, pool_name: str) -> float:
        p = MuJoCoFlyBodyPort(mode="mujoco_terrain", enable_cs_feedback=cs_enabled, seed=42)
        p.reset()
        # Establish tripod stance on legs [0, 3, 4] carrying ~2.7 uN/leg
        for _ in range(35):
            p.step_1ms(mn_spikes={"Tr_lev": lev_b}, inject_proprioception=False)
        # Deliver test burst to tripod A while tripod A is carrying full tripod load!
        cmd = {"Tr_lev": lev_b.copy()}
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

    dep_on = _measure_loaded_torques(True, "Tr_dep")
    dep_off = _measure_loaded_torques(False, "Tr_dep")
    dep_boost_pct = 100.0 * (dep_on - dep_off) / max(1e-9, dep_off)
    assert 18.0 <= dep_boost_pct <= 45.0, (
        f"CS stance Tr_dep boost must be in [+18%, +45%], got +{dep_boost_pct:.2f}% (on={dep_on:.2f}, off={dep_off:.2f})"
    )

    lev_on = _measure_loaded_torques(True, "Tr_lev")
    lev_off = _measure_loaded_torques(False, "Tr_lev")
    lev_supp_pct = 100.0 * (1.0 - lev_on / max(1e-9, lev_off))
    assert lev_supp_pct >= 70.0, (
        f"Loaded CS Tr_lev suppression must be >= 70%, got {lev_supp_pct:.2f}% (on={lev_on:.2f}, off={lev_off:.2f})"
    )

    # Verify HeadlessVNCMotorPort enable_cs_feedback toggle matches!
    vnc_on = HeadlessVNCMotorPort(enable_cs_feedback=True, seed=42)
    vnc_off = HeadlessVNCMotorPort(enable_cs_feedback=False, seed=42)
    for v_p in (vnc_on, vnc_off):
        v_p._cs_tr_fe_ti_3x6[0] = 0.52
        v_p._cs_tr_fe_ti_3x6[1] = 0.44
        v_p._cs_tr_fe_ti_3x6[2] = 0.0
    for _ in range(10):
        vnc_on.step_1ms(mn_spikes={"Tr_dep": np.full(6, 1.5)}, inject_proprioception=False)
        vnc_off.step_1ms(mn_spikes={"Tr_dep": np.full(6, 1.5)}, inject_proprioception=False)
    assert float(vnc_on.muscle_force_uN[:, 0].mean()) > 1.15 * float(vnc_off.muscle_force_uN[:, 0].mean())


# ---------------------------------------------------------------------------
# B21c: Dallmann (2017) Unloading-Triggered Stance-to-Swing Transition
# ---------------------------------------------------------------------------

def test_b21c_unloading_triggered_stance_to_swing_vs_held_load_and_ablation() -> None:
    eng = _make_lite_engine()
    n_steps = 320
    t_unload = 120

    # External load schedules on T1_L (leg 0):
    #   - Held load: sustained 3.5 uN throughout trial
    #   - Unload: 3.5 uN for t < 120 ms, rapid ramp unload 3.5 -> 0.0 uN over 8 ms
    ext_held = np.zeros((n_steps, 6), dtype=np.float64)
    ext_held[:, 0] = 3.5

    ext_unload = np.zeros((n_steps, 6), dtype=np.float64)
    ext_unload[:t_unload, 0] = 3.5
    ext_unload[t_unload : t_unload + 8, 0] = np.linspace(3.5, 0.0, 8)

    # 1. Live spiking VNC neural continuum gait with CS load feedback
    vnc_intact = HeadlessVNCMotorPort(engine=eng, enable_cs_feedback=True, seed=42)
    eng.reset_state()
    res_held = vnc_intact.assay_neural_continuum_gait(
        eng, speed_drive=0.50, duration_ms=n_steps, cs_load_feedback=True, external_load_uN=ext_held
    )

    eng.reset_state()
    res_unload = vnc_intact.assay_neural_continuum_gait(
        eng, speed_drive=0.50, duration_ms=n_steps, cs_load_feedback=True, external_load_uN=ext_unload
    )

    # CS-ablated control under identical sustained load!
    vnc_ablated = HeadlessVNCMotorPort(engine=eng, enable_cs_feedback=False, seed=42)
    eng.reset_state()
    res_ablated = vnc_ablated.assay_neural_continuum_gait(
        eng, speed_drive=0.50, duration_ms=n_steps, cs_load_feedback=True, external_load_uN=ext_held
    )

    # Measure unloading-triggered swing onset latency post-unload on T1_L (leg 0)
    post_onsets = [t for t in res_unload["swing_onset_ms_per_leg"][0] if t >= t_unload]
    assert len(post_onsets) >= 1, f"Rapid unloading must trigger T1_L swing onset! onsets={res_unload['swing_onset_ms_per_leg'][0]}"
    latency_ms = post_onsets[0] - t_unload
    assert 12 <= latency_ms <= 45, f"Unloading swing onset latency must be in [12, 45] ms, got {latency_ms} ms"
    assert float(res_unload["cs_ti_unload_peak"][0]) > 0.35, (
        f"Rapid unloading must generate strong tiCS unloading burst, got {res_unload['cs_ti_unload_peak'][0]:.3f}"
    )

    # Stance duration reduction >= 25% vs held load
    st_held = float(res_held["mean_stance_duration_ms"][0])
    st_unload = float(res_unload["mean_stance_duration_ms"][0])
    st_red_pct = 100.0 * (st_held - st_unload) / max(1e-6, st_held)
    assert st_red_pct >= 25.0, (
        f"Unloading must shorten stance duration >= 25% vs held load ({st_unload:.1f} ms vs {st_held:.1f} ms = {st_red_pct:.1f}%)"
    )

    # CS ablation produces >= 3.0x premature loaded lift-offs vs intact CS
    prem_intact = int(res_held["loaded_premature_liftoffs"])
    prem_ablated = int(res_ablated["loaded_premature_liftoffs"])
    assert prem_intact == 0, f"Intact CS must hold stance with 0 premature loaded lift-offs, got {prem_intact}"
    assert prem_ablated >= max(3, 3 * max(1, prem_intact)), (
        f"CS ablation must yield >= 3x premature loaded lift-offs vs intact ({prem_ablated} vs {prem_intact})"
    )

    # 2. Analytic continuum gait assay matches with cs_load_feedback=True and stays bit-identical with False
    vnc_a = HeadlessVNCMotorPort(enable_cs_feedback=True, seed=42)
    d_def1, c_def1 = vnc_a.assay_continuum_gait(0.50, n_steps)
    d_def2, c_def2 = vnc_a.assay_continuum_gait(0.50, n_steps, cs_load_feedback=False)
    assert d_def1 == d_def2 and c_def1 == c_def2 == 0

    vnc_a.assay_continuum_gait(0.50, n_steps, cs_load_feedback=True, external_load_uN=ext_unload)
    m_ul = vnc_a._last_gait_assay_metrics
    onsets_an = [t for t in m_ul["swing_onset_ms_per_leg"][0] if t >= t_unload]
    assert len(onsets_an) >= 1 and 12 <= (onsets_an[0] - t_unload) <= 45

    # 3. MuJoCoFlyBodyPort tiCS unloading burst & swing-release gate during rapid leg lift-off
    mj = MuJoCoFlyBodyPort(mode="mujoco_terrain", enable_cs_feedback=True, seed=42)
    mj.reset()
    # Establish tripod stance on leg 0 (~2.7 uN), then rapidly unload leg 0
    lev_b = np.array([0.0, 2.0, 2.0, 0.0, 0.0, 2.0], dtype=np.float64)
    for _ in range(30):
        mj.step_1ms(mn_spikes={"Tr_lev": lev_b}, inject_proprioception=False)
    # Now suddenly unload leg 0 by lifting thorax gently upward off ground
    peak_u_ul = 0.0
    peak_rel = 0.0
    for step_u in range(20):
        if step_u < 6:
            mj.data.qvel[2] = 6.0  # Upward unloading impulse
        out_u = mj.step_1ms(inject_proprioception=False)
        peak_u_ul = max(peak_u_ul, float(out_u.body_pose["cs_ti_unload_6"][0]))
        peak_rel = max(peak_rel, float(mj._cs_swing_release_6[0]))
    assert peak_u_ul > 0.30 and peak_rel > 0.25, (
        f"MuJoCo rapid unloading must fire tiCS burst & swing release (u_ul={peak_u_ul:.3f}, rel={peak_rel:.3f})"
    )


# ---------------------------------------------------------------------------
# B21d: 10-Site Somatotopic Aimed Scratching, Habituation/Dishabituation & 0.0-Drift .npz
# ---------------------------------------------------------------------------

def test_b21d_somatotopic_bristle_aimed_scratch_habituation_dishabituation_and_zero_drift() -> None:
    eng = _make_lite_engine()
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)
    wp._ensure_engine_bindings(eng)

    # 1. All 10 bilateral somatotopic bristle sites resolved dynamically in lite_6k (L/R disjoint, head_dust alive!)
    assert len(wp._bristle_site_indices) == 10
    for k, site_name in enumerate(BRISTLE_SITES_10):
        assert wp._bristle_site_indices[k].size > 0, f"Site {site_name} must be non-empty in lite_6k!"
    for pair_base in (0, 2, 4, 6, 8):
        s_l = set(wp._bristle_site_indices[pair_base].tolist())
        s_r = set(wp._bristle_site_indices[pair_base + 1].tolist())
        assert s_l.isdisjoint(s_r), f"Left/right bristle sites {pair_base}/{pair_base+1} must be strictly disjoint!"
    assert wp._bindings["bm_eye_head"].size > 0

    # Verify head_dust injects >0 nS in lite_6k (fixing v1.4.0 dead head_dust bug!)
    eng._ext_ge.zero_()
    wp.step_1ms(eng, head_dust=0.8)
    assert float(eng._ext_ge[wp._bindings["bm_eye_head"]].max().item()) > 4.0

    # High-intensity sharp impact injects 6.5 nS onto escape DNs (DNp01/02/04/11)
    wp.reset()
    eng._ext_ge.zero_()
    esc_info = wp.step_1ms(eng, bristle_touch={"notum_L": 0.95})
    assert esc_info["g_bristle_escape_nS"] == 6.5
    assert float(eng._ext_ge[wp._bindings["bm_escape_dn"]].max().item()) >= 6.49

    # 2. Somatotopic single-bristle aimed leg scratching (body_dust == 0):
    #    eye_head_L -> T1_L (0), notum_L -> T2_L (1), wing_margin_L -> T3_L (4)
    port = MuJoCoFlyBodyPort(mode="mujoco_terrain", seed=42)

    def _run_unilateral_touch(site_name: str, target_leg: int, contra_leg: int) -> dict[str, float]:
        wp.reset()
        port.reset()
        assert float(np.max(port._body_dust_5)) == 0.0
        q_base = port.data.qpos[port._ft_q].copy()
        q_cx_base = port.data.qpos[port._cxtr_q].copy()
        max_exc = np.zeros(6, dtype=np.float64)
        onset_ms = -1
        min_stance_legs = 6
        for t_ms in range(180):
            touch = {site_name: 0.80} if t_ms < 25 else None
            wp.step_1ms(eng, bristle_touch=touch)
            port.set_bristle_touch(wp.last_bristle_drive_10)
            out = port.step_1ms(inject_proprioception=False)
            d_ft = np.abs(port.data.qpos[port._ft_q] - q_base)
            d_cx = np.abs(port.data.qpos[port._cxtr_q] - q_cx_base)
            exc = d_ft + d_cx
            max_exc = np.maximum(max_exc, exc)
            if onset_ms < 0 and exc[target_leg] > 0.12:
                onset_ms = t_ms
            if t_ms >= 25:
                min_stance_legs = min(min_stance_legs, int(np.sum(out.leg_contacts)))
        other_legs = [i for i in range(6) if i != target_leg]
        return {
            "onset_ms": float(onset_ms),
            "target_exc": float(max_exc[target_leg]),
            "contra_exc": float(max_exc[contra_leg]),
            "other_max_exc": float(np.max(max_exc[other_legs])),
            "min_stance_legs": float(min_stance_legs),
        }

    for site_name, tgt_i, con_i in (
        ("eye_head_L", 0, 2),
        ("notum_L", 1, 3),
        ("wing_margin_L", 4, 5),
    ):
        res_s = _run_unilateral_touch(site_name, tgt_i, con_i)
        assert 25.0 <= res_s["onset_ms"] <= 95.0, f"{site_name}: onset {res_s['onset_ms']} ms not in [25, 95] ms"
        ipsi_contra = res_s["target_exc"] / max(1e-4, res_s["contra_exc"])
        tgt_other = res_s["target_exc"] / max(1e-4, res_s["other_max_exc"])
        assert ipsi_contra >= 3.0, f"{site_name}: ipsi/contra ratio {ipsi_contra:.2f}x < 3.0x"
        assert tgt_other >= 2.5, f"{site_name}: target/other ratio {tgt_other:.2f}x < 2.5x"
        assert res_s["min_stance_legs"] >= 4, f"{site_name}: expected >=4 stance legs, got {res_s['min_stance_legs']}"

    # 3. Corfas & Dudai (1989) site-specific habituation (12x notum_L) & heterotypic dishabituation (wing_margin_L)
    wp.reset()
    port.reset()

    def _deliver_pulse(site_name: str, site_idx: int, leg_idx: int) -> tuple[float, float]:
        peak_drv = 0.0
        q_ft0 = float(port.data.qpos[port._ft_q[leg_idx]])
        q_cx0 = float(port.data.qpos[port._cxtr_q[leg_idx]])
        peak_exc = 0.0
        for t_ms in range(120):
            touch = {site_name: 0.75} if t_ms < 25 else None
            wp.step_1ms(eng, bristle_touch=touch)
            peak_drv = max(peak_drv, float(wp.last_bristle_drive_10[site_idx]))
            port.set_bristle_touch(wp.last_bristle_drive_10)
            port.step_1ms(inject_proprioception=False)
            exc = abs(float(port.data.qpos[port._ft_q[leg_idx]]) - q_ft0) + abs(float(port.data.qpos[port._cxtr_q[leg_idx]]) - q_cx0)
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
    assert hab_drop_drv >= 0.50, f"12x notum_L bristle drive must habituate >= 50%, got {100*hab_drop_drv:.1f}%"
    assert hab_drop_exc >= 0.50, f"12x notum_L T2_L scratch must habituate >= 50%, got {100*hab_drop_exc:.1f}%"

    # Novel wing_margin_L touch stays unhabituated (> 95% naive) & heterotypically dishabituates notum_L!
    wing_drv, _ = _deliver_pulse("wing_margin_L", 6, 4)
    assert wing_drv > 0.90 * notum_drvs[0], f"Unstimulated wing_margin_L must remain intact ({wing_drv:.3f} vs {notum_drvs[0]:.3f})"

    dishab_drv, dishab_exc = _deliver_pulse("notum_L", 4, 1)
    rec_base_drv = dishab_drv / notum_drvs[0]
    rec_loss_drv = (dishab_drv - notum_drvs[-1]) / max(1e-6, notum_drvs[0] - notum_drvs[-1])
    rec_base_exc = dishab_exc / notum_excs[0]
    assert rec_base_drv >= 0.70 and rec_loss_drv >= 0.70, (
        f"Heterotypic dishabituation must recover >=70%: base={100*rec_base_drv:.1f}%, loss_rec={100*rec_loss_drv:.1f}%"
    )
    assert rec_base_exc >= 0.70, f"Physical T2_L scratch must dishabituate >=70% of naive, got {100*rec_base_exc:.1f}%"

    # 4. Exact 0.0-drift pickle-free .npz checkpoint roundtrip at prime timestamp t = 27 ms + v1.4.0 backward load!
    # 4a. WorldAndNaturalRLPort roundtrip
    wA = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)
    wB = WorldAndNaturalRLPort(ambient_world_noise=False, seed=99)
    for t_i in range(27):
        bt = {"notum_L": 0.75} if (t_i % 10) < 4 else ({"wing_margin_L": 0.65} if t_i == 22 else None)
        wA.step_1ms(eng, bristle_touch=bt, head_dust=0.3, abdomen_dust=0.4, thorax_dust=0.5)
    buf_w = io.BytesIO()
    sd_w = wA.state_dict_numpy()
    np.savez(buf_w, **sd_w)
    buf_w.seek(0)
    wB.load_state_dict_numpy(dict(np.load(buf_w, allow_pickle=False)))
    max_w_diff = 0.0
    for t_i in range(27, 60):
        bt = {"notum_L": 0.80} if t_i in (30, 31, 45, 46) else None
        rA = wA.step_1ms(eng, bristle_touch=bt, head_dust=0.2, abdomen_dust=0.3, thorax_dust=0.4)
        rB = wB.step_1ms(eng, bristle_touch=bt, head_dust=0.2, abdomen_dust=0.3, thorax_dust=0.4)
        max_w_diff = max(
            max_w_diff,
            float(np.max(np.abs(rA["bristle_drive_10"] - rB["bristle_drive_10"]))),
            float(np.max(np.abs(rA["bristle_hab_10"] - rB["bristle_hab_10"]))),
        )
    assert max_w_diff == 0.0, f"WorldAndNaturalRLPort .npz drift must be exact 0.0, got {max_w_diff:.3e}"

    # Legacy v1.4.0 checkpoint backward compatibility (missing new bm_* keys)
    legacy_w = {k: v for k, v in sd_w.items() if not k.startswith("bm_")}
    w_leg = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)
    w_leg.load_state_dict_numpy(legacy_w)
    assert np.allclose(w_leg._bm_hab_10, 1.0) and np.allclose(w_leg._bm_adapt_10, 0.0)
    w_leg.step_1ms(eng, bristle_touch={"notum_L": 0.5})

    # 4b. MuJoCoFlyBodyPort roundtrip with active grooming, CS load & bristle FIFO at prime t = 27 ms!
    mA = MuJoCoFlyBodyPort(mode="mujoco_terrain", enable_cs_feedback=True, seed=42)
    mB = MuJoCoFlyBodyPort(mode="mujoco_terrain", enable_cs_feedback=False, seed=99)
    mA.set_body_dust([0.0, 0.0, 0.0, 0.0, 0.0])
    for t_i in range(27):
        if t_i < 15:
            mA.set_bristle_touch({"notum_L": 0.85})
        else:
            mA.set_bristle_touch(None)
        mA.step_1ms(inject_proprioception=False)
    sd_m = mA.state_dict_numpy()
    buf_m = io.BytesIO()
    np.savez(buf_m, **sd_m)
    buf_m.seek(0)
    mB.load_state_dict_numpy(dict(np.load(buf_m, allow_pickle=False)))
    assert mB.enable_cs_feedback is True
    max_m_diff = 0.0
    for t_i in range(27, 65):
        oA = mA.step_1ms(inject_proprioception=False)
        oB = mB.step_1ms(inject_proprioception=False)
        max_m_diff = max(
            max_m_diff,
            float(np.max(np.abs(mA.data.qpos - mB.data.qpos))),
            float(np.max(np.abs(mA.data.qvel - mB.data.qvel))),
            float(np.max(np.abs(oA.body_pose["bristle_scratch_leg_6"] - oB.body_pose["bristle_scratch_leg_6"]))),
            float(np.max(np.abs(oA.body_pose["cs_tr_strain_6"] - oB.body_pose["cs_tr_strain_6"]))),
            float(np.max(np.abs(oA.body_pose["cs_ti_unload_6"] - oB.body_pose["cs_ti_unload_6"]))),
        )
    assert max_m_diff == 0.0, f"MuJoCoFlyBodyPort .npz drift must be exact 0.0, got {max_m_diff:.3e}"

    # Legacy v1.4.0 checkpoint backward load for MuJoCoFlyBodyPort
    new_mj_keys = {
        "cs_peak_force_6", "cs_max_unload_rate_6", "cs_swing_release_6", "cs_tr_fe_ti_3x6",
        "cs_feedback_enabled", "groom_bout_phase_rad", "bristle_drive_10", "bristle_fifo_25x10",
        "bristle_scratch_env_6",
    }
    m_leg = MuJoCoFlyBodyPort(mode="mujoco_terrain", seed=42)
    m_leg.load_state_dict_numpy({k: v for k, v in sd_m.items() if k not in new_mj_keys})
    m_leg.step_1ms(inject_proprioception=False)

    # 4c. HeadlessVNCMotorPort roundtrip at prime t = 27 ms + legacy v1.4.0 load
    vA = HeadlessVNCMotorPort(enable_cs_feedback=True, seed=42)
    vB = HeadlessVNCMotorPort(enable_cs_feedback=False, seed=99)
    for t_i in range(27):
        vA.step_1ms(mn_spikes={"Tr_dep": np.full(6, 1.0 if t_i < 15 else 0.0)}, inject_proprioception=False)
    sd_v = vA.state_dict_numpy()
    buf_v = io.BytesIO()
    np.savez(buf_v, **sd_v)
    buf_v.seek(0)
    vB.load_state_dict_numpy(dict(np.load(buf_v, allow_pickle=False)))
    assert vB.enable_cs_feedback is True
    max_v_diff = 0.0
    for _ in range(27, 60):
        oA = vA.step_1ms(mn_spikes={"Tr_lev": np.full(6, 0.5)}, inject_proprioception=False)
        oB = vB.step_1ms(mn_spikes={"Tr_lev": np.full(6, 0.5)}, inject_proprioception=False)
        max_v_diff = max(
            max_v_diff,
            float(np.max(np.abs(vA.muscle_force_uN - vB.muscle_force_uN))),
            float(np.max(np.abs(oA.body_pose["cs_tr_strain_6"] - oB.body_pose["cs_tr_strain_6"]))),
            float(np.max(np.abs(oA.body_pose["cs_ti_unload_6"] - oB.body_pose["cs_ti_unload_6"]))),
        )
    assert max_v_diff == 0.0, f"HeadlessVNCMotorPort .npz drift must be exact 0.0, got {max_v_diff:.3e}"

    new_vnc_keys = {
        "cs_peak_force_6", "cs_max_unload_rate_6", "cs_swing_release_6", "cs_tr_fe_ti_3x6",
        "cs_feedback_enabled",
    }
    v_leg = HeadlessVNCMotorPort(seed=42)
    v_leg.load_state_dict_numpy({k: v for k, v in sd_v.items() if k not in new_vnc_keys})
    v_leg.step_1ms(inject_proprioception=False)
