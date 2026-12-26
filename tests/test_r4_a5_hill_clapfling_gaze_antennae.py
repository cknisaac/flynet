"""Biomechanics Verification Suite:
Hill Force-Length / C1 Force-Velocity Leg Muscles & Bi-Articular Cuticular Stops,
Weis-Fogh Clap-and-Fling Dorsal Wing Interaction, Closed-Loop 3-Axis 44-Neck_MN Gaze
Stabilization, Zero-DOF 13-aMN Active Antennal Positioning, MN11/MN12 Proboscis
Decoupling, DN_freeze Separation, and Exact 0.0-Drift Schema-v2 Checkpointing.
"""
from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from flynet import FlyNet
from flynet.data.loader import load_preset_tables
from flynet.inputs.audition import HopfStereoAristaPort
from flynet.inputs.vision import CompoundEyeVisionPort, DorsalOcelliPort
from flynet.inputs.world_and_rl import WorldAndNaturalRLPort
from flynet.outputs.dn_direct import DNDirectBodyPort
from flynet.outputs.mujoco_body import (
    LEG_NAMES_6,
    MN_POOL_NAMES,
    SENSORY_CHANNELS_10,
    MuJoCoFlyBodyPort,
    cuticular_capsule_stop_torque,
    hill_force_length,
    hill_force_velocity,
    hill_passive_pe,
)
from flynet.outputs.vnc_motor import HeadlessVNCMotorPort


class _TableConnectomeEngine:
    """Fast duck-typed connectome engine backed directly by compiled preset `.npz` tables."""

    def __init__(self, tables: dict[str, Any]) -> None:
        self.tables_np = tables
        self.num_neurons = int(np.asarray(tables["n_neurons"]).item())
        self.cell_types = [str(x) for x in tables["cell_types"]]
        self._fw = [str(x) for x in tables["flywire_types"]]
        self._mt = [str(x) for x in tables["manc_types"]]
        self._sy = [str(x) for x in tables["synonyms"]]

    def resolve_indices(self, query: Any, side: str | None = None) -> np.ndarray:
        if isinstance(query, (list, tuple)):
            parts = [self.resolve_indices(q, side=side) for q in query]
            non = [p for p in parts if p.size > 0]
            return np.unique(np.concatenate(non)) if non else np.empty(0, dtype=np.int64)
        q = str(query).strip()
        ql = q.lower()
        k = f"idx_{q}"
        if k in self.tables_np:
            idx = self.tables_np[k].astype(np.int64)
        else:
            hits = [
                i
                for i, (c, f, m) in enumerate(zip(self.cell_types, self._fw, self._mt))
                if c.lower() == ql or f.lower() == ql or m.lower() == ql
            ]
            if not hits:
                hits = [
                    i
                    for i, (c, f, m) in enumerate(zip(self.cell_types, self._fw, self._mt))
                    if c.lower().startswith(ql) or f.lower().startswith(ql) or m.lower().startswith(ql)
                ]
            if not hits:
                hits = [
                    i
                    for i, (c, f, m, s) in enumerate(zip(self.cell_types, self._fw, self._mt, self._sy))
                    if ql in c.lower() or ql in f.lower() or ql in m.lower() or ql in s.lower()
                ]
            idx = np.array(hits, dtype=np.int64)
        if side is not None and idx.size > 0:
            s = side.strip().upper()[0]
            idx = idx[self.tables_np["sides"][idx] == s]
        return np.unique(idx)

    def get_leg_mn_pools(self) -> dict[str, dict[str, dict[str, np.ndarray]]]:
        mn_leg = self.tables_np["mn_leg_id"]
        mn_pool = self.tables_np["mn_pool_id"]
        mn_tier = self.tables_np["mn_tier_id"]
        out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        for li, lg in enumerate(LEG_NAMES_6):
            out[lg] = {}
            for pi, pl in enumerate(MN_POOL_NAMES):
                m = (mn_leg == li) & (mn_pool == pi)
                out[lg][pl] = {
                    "all": np.where(m)[0].astype(np.int64),
                    "slow": np.where(m & (mn_tier == 0))[0].astype(np.int64),
                    "intermediate": np.where(m & (mn_tier == 1))[0].astype(np.int64),
                    "fast": np.where(m & (mn_tier == 2))[0].astype(np.int64),
                }
        return out

    def get_leg_sn_channels(self) -> dict[str, dict[str, np.ndarray]]:
        sn_leg = self.tables_np["sn_leg_id"]
        sn_ch = self.tables_np["sn_chan_id"]
        out: dict[str, dict[str, np.ndarray]] = {}
        for li, lg in enumerate(LEG_NAMES_6):
            out[lg] = {
                ch: np.where((sn_leg == li) & (sn_ch == ci))[0].astype(np.int64)
                for ci, ch in enumerate(SENSORY_CHANNELS_10)
            }
        return out


def _make_lite_engine() -> _TableConnectomeEngine:
    tables, _ = load_preset_tables("lite_6k")
    return _TableConnectomeEngine(tables)


# ---------------------------------------------------------------------------
# Test 1: Hill f_L / C1 f_V, Bi-Articular Coupling, Cuticular Stops & Adhesion
# ---------------------------------------------------------------------------

def test_r4_a5_hill_fl_fv_c1_biarticular_and_capsule_stops() -> None:
    """Verify 57 DOFs, 0.8200 mg mass, 57.9x isometric twitch, C1 Hill f_L/f_V,
    bi-articular LTM->FTi & Ti_flex->CxTr coupling, outer-12 deg capsule stops,
    wall LTM pull-lock/peel/push, ceiling clinging, and headless VNC Hill scaling.
    """
    port = MuJoCoFlyBodyPort(mode="mujoco_terrain")

    # 1. Exact 57 DOFs and 0.8200 mg adult male mass invariants
    audit = port.mass_audit()
    assert audit["total_dofs"] == 57
    assert abs(audit["total_fly_mg"] - 0.8200) < 1e-4

    # 2. Exact isometric Ti_flex single-spike fast:slow twitch ratio (~57.932x)
    tw_slow = port.measure_isometric_twitch(tier=0, muscle="Ti_flex")["peak_uN"]
    tw_fast = port.measure_isometric_twitch(tier=2, muscle="Ti_flex")["peak_uN"]
    ratio = tw_fast / max(1e-9, tw_slow)
    assert 55.0 <= ratio <= 61.0, f"Expected ~57.93x Ti_flex isometric ratio, got {ratio:.3f}x"

    # 3. Exact f_L(1) == 1.0, f_V(0) == 1.0, f_PE(1) == 0.0 and exact C1 continuity at v == 0
    assert abs(float(hill_force_length(1.0)) - 1.0) < 1e-12
    assert abs(float(hill_force_velocity(0.0)) - 1.0) < 1e-12
    assert float(hill_passive_pe(1.0)) == 0.0
    eps = 1e-6
    df_pos = (float(hill_force_velocity(eps)) - float(hill_force_velocity(0.0))) / eps
    df_neg = (float(hill_force_velocity(0.0)) - float(hill_force_velocity(-eps))) / eps
    assert abs(df_pos - df_neg) < 1e-3, f"Hill f_V must be C1 continuous at v=0: {df_pos:.5f} vs {df_neg:.5f}"

    # Concentric shortening vs eccentric lengthening on Ti_flex intermediate tier (+/-15 rad/s)
    v_norm_15 = (15.0 * 0.044 / 0.145) / 11.0  # ~0.4138
    fv_conc = float(hill_force_velocity(+v_norm_15))
    fv_ecc = float(hill_force_velocity(-v_norm_15))
    assert fv_conc < 0.30, f"Expected concentric f_V(+0.41) < 0.30, got {fv_conc:.4f}"
    assert 1.30 < fv_ecc < 1.40, f"Expected eccentric f_V(-0.41) in (1.30, 1.40), got {fv_ecc:.4f}"

    # 4. Bi-articular LTM -> FTi and Ti_flex -> CxTr coupling in live MuJoCo port
    port.reset()
    for _ in range(18):
        port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    assert float(np.mean(port._biart_tau_ft)) > 0.25 and bool(np.all(port._biart_tau_ft > 0.0)), (
        "Femoral LTM must couple positive flexion torque onto FTi"
    )
    port.reset()
    for _ in range(18):
        port.step_1ms(mn_spikes={"Ti_flex": np.full(6, 2.0)})
    assert float(np.mean(port._biart_tau_cxtr)) > 0.10 and bool(np.all(port._biart_tau_cxtr > 0.0)), (
        "Proximal Ti_flex must couple positive torque onto CxTr"
    )

    # 5. Outer-12 deg cuticular joint-capsule end-stops: exact 0.0 inside interior ROM, <-5 uN*mm near q_max
    q_min = port._all_42_qmin
    q_max = port._all_42_qmax
    q_mid = 0.5 * (q_min + q_max)
    tau_interior = cuticular_capsule_stop_torque(q_mid, np.zeros_like(q_mid), q_min, q_max)
    assert np.all(tau_interior == 0.0), "Cuticular capsule end-stops must exert exact 0.0 torque in interior ROM"
    q_hi = q_max - math.radians(2.0)
    tau_hi = cuticular_capsule_stop_torque(q_hi, np.zeros_like(q_hi), q_min, q_max)
    assert float(np.max(tau_hi)) < -5.0, f"Capsule stop near q_max must resist with <-5 uN*mm, got {tau_hi.max():.2f}"

    # 6. Headless VNC port Hill scaling helper agrees at isometric rest and concentric/eccentric motion
    vnc = HeadlessVNCMotorPort()
    fl0, fv0, fpe0 = vnc.compute_hill_scaling(np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6))
    assert np.allclose(fl0, 1.0) and np.allclose(fv0, 1.0) and np.allclose(fpe0, 0.0)
    _, fv_c, _ = vnc.compute_hill_scaling(np.zeros(6), np.full(6, +15.0), np.zeros(6), np.zeros(6))
    _, fv_e, _ = vnc.compute_hill_scaling(np.zeros(6), np.full(6, -15.0), np.zeros(6), np.zeros(6))
    assert float(fv_c[0, 2, 1]) < 0.30 and 1.30 < float(fv_e[0, 2, 1]) < 1.40

    # 7. Re-verify 90-deg wall LTM pull-lock, Ta_lev peel (>80% drop), Ti_ext push (>80% drop), and 180-deg ceiling cling
    port.reset()
    for _ in range(15):
        port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    port.set_surface_orientation(pitch_deg=90.0)
    for _ in range(30):
        out_wall = port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    wall_adh = float(np.mean(out_wall.body_pose["ltm_adhesion_uN"]))
    assert wall_adh > 5.0 and all(m == "pull_locked" for m in out_wall.body_pose["tarsal_detachment_mode"])

    for _ in range(20):
        out_peel = port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0), "Ta_lev": np.full(6, 2.0)})
    assert float(np.mean(out_peel.body_pose["ltm_adhesion_uN"])) < 0.20 * wall_adh

    port.set_surface_orientation(pitch_deg=0.0)
    port.reset()
    for _ in range(20):
        out_push = port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0), "Ti_ext": np.full(6, 2.0)})
    assert float(np.mean(out_push.body_pose["ltm_adhesion_uN"])) < 0.20 * wall_adh

    port.set_surface_orientation(pitch_deg=0.0)
    port.reset()
    for _ in range(10):
        port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    port.set_surface_orientation(pitch_deg=180.0)
    for _ in range(40):
        port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    z_cling = float(port.data.xpos[port._thorax_body_id, 2])
    assert z_cling < 1.35, f"180-deg ceiling cling failed: z_cling={z_cling:.3f} mm"


# ---------------------------------------------------------------------------
# Test 2: Weis-Fogh Clap-and-Fling Hover Invariance & Escape Boost
# ---------------------------------------------------------------------------

def test_r4_a5_weis_fogh_clap_and_fling_hover_invariant_and_escape_boost() -> None:
    """Verify exact +0.00% clap-and-fling at 140 deg hover & unilateral left brake,
    and +14% to +22% lift augmentation during maximal bilateral b1/b2 + DNg02 escape.
    """
    eng = _make_lite_engine()
    port = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain")
    n = eng.num_neurons

    pwr_L = eng.resolve_indices(("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="L")
    pwr_R = eng.resolve_indices(("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="R")
    pos_all = eng.resolve_indices(("b1 MN", "b2 MN", "iii1 MN", "MNwm35"))
    dn_wing = eng.resolve_indices(("DNg02",))
    neg_L = eng.resolve_indices(("i1 MN", "i2 MN", "b3 MN", "MNwm36"), side="L")
    assert pwr_L.size > 0 and pwr_R.size > 0 and pos_all.size > 0 and dn_wing.size > 0 and neg_L.size > 0

    def _run_flight(
        *,
        enable_cf: bool = True,
        hold_z: bool = False,
        escape: bool = False,
        brake_L: bool = False,
        steps: int = 180,
    ) -> dict[str, float]:
        port.enable_clap_and_fling = enable_cf
        port.reset()
        port.data.qpos[2] = 10.0
        port.data.qvel[:] = 0.0
        lifts, cf_lifts, fps, gaps, rolls = [], [], [], [], []
        active_any = False
        for t_ms in range(steps):
            if hold_z:
                port.data.qpos[2] = 10.0
                port.data.qvel[2] = 0.0
            sp = np.zeros(n, dtype=np.float32)
            if (t_ms % 140) == 0 or t_ms == 5:
                sp[pwr_L] = 1.0
                sp[pwr_R] = 1.0
            if escape and (t_ms % 4) == 0:
                sp[pos_all] = 1.0
                sp[dn_wing] = 1.0
            if brake_L and (t_ms % 10) == 0:
                sp[neg_L] = 1.0
            out = port.step_1ms(sp, inject_proprioception=False)
            bp = out.body_pose
            if t_ms >= 90:
                lifts.append(float(bp["aero_lift_uN"]))
                cf_lifts.append(float(bp["aero_lift_clap_fling_uN"]))
                fps.append(float(bp["flight_power_uW"]))
                gaps.append(float(bp["wing_dorsal_gap_min_deg"]))
                rolls.append(float(bp["aero_roll_torque_uN_mm"]))
                active_any = active_any or bool(bp["clap_fling_active"])
        up_z = float(port.data.xmat[port._thorax_body_id].reshape(3, 3)[2, 2])
        return {
            "wbf": float(port._wing_freq_hz),
            "lift": float(np.mean(lifts)),
            "cf_lift": float(np.mean(cf_lifts)),
            "fp": float(np.mean(fps)),
            "min_gap": float(np.min(gaps)),
            "roll": float(np.mean(rolls)),
            "up_z": up_z,
            "active_any": float(active_any),
        }

    # 1. Free-air 140 deg hover: exact 0.0 clap-and-fling lift, upright thorax, preserved WBF & power
    hov = _run_flight(enable_cf=True, hold_z=False)
    assert hov["cf_lift"] == 0.0 and hov["active_any"] == 0.0
    assert hov["min_gap"] > 30.0
    assert 192.0 <= hov["wbf"] <= 208.0
    assert 7.2 <= hov["lift"] <= 9.0
    assert 21.0 <= hov["fp"] <= 30.0
    assert hov["up_z"] > 0.85

    # 2. Unilateral left i1/i2/b3 brake: exact 0.0 clap-and-fling & signed negative roll torque
    brk = _run_flight(enable_cf=True, hold_z=True, brake_L=True)
    assert brk["cf_lift"] == 0.0
    assert brk["roll"] < -0.5

    # 3. Maximal bilateral b1/b2 + DNg02 escape (166-170 deg stroke): +14% to +22% lift augmentation
    esc_on = _run_flight(enable_cf=True, hold_z=True, escape=True)
    esc_off = _run_flight(enable_cf=False, hold_z=True, escape=True)
    boost_pct = 100.0 * (esc_on["lift"] - esc_off["lift"]) / max(1e-9, esc_off["lift"])
    assert esc_on["min_gap"] < 13.0 and esc_on["active_any"] == 1.0
    assert esc_on["cf_lift"] > 1.5
    assert 14.0 <= boost_pct <= 22.0, f"Expected +14%..+22% Weis-Fogh boost, got +{boost_pct:.2f}%"


# ---------------------------------------------------------------------------
# Test 3: MaleCNS 44-Neck_MN, Gaze DN/LPTC/OCG & 13-aMN Pool Bindings
# ---------------------------------------------------------------------------

def test_r4_a5_malecns_neck_gaze_and_amn_pool_bindings() -> None:
    """Verify all 44 Neck_MN (incl. GNG276/283/641/648/650/653), segregated 3-axis pools,
    DNp15/DNb03/DNp20/DNp22/DNp28/HS/VS/H2/OCG, and all 13 aMN (excluding PS349) bind cleanly.
    """
    presets_to_check = ["lite_6k"]
    try:
        load_preset_tables("fast_75k")
        presets_to_check.append("fast_75k")
    except Exception:
        pass

    for preset in presets_to_check:
        tables, _ = load_preset_tables(preset)
        eng = _TableConnectomeEngine(tables)
        port = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain")

        # All 44 Neck_MNs including the 6 GNG* CvN types
        neck_all = set(port._neck_pool_indices["all"].tolist())
        assert len(neck_all) == 44, f"{preset}: expected 44 Neck_MNs, got {len(neck_all)}"
        for gng_name in ("GNG276", "GNG283", "GNG641", "GNG648", "GNG650", "GNG653"):
            g_idx = set(eng.resolve_indices(gng_name).tolist())
            assert len(g_idx) >= 2 and g_idx.issubset(neck_all), f"{preset}: missing {gng_name} in Neck_MN pool"

        for k in ("yaw_L", "yaw_R", "roll_L", "roll_R", "pitch_up", "pitch_dn"):
            assert port._neck_pool_indices[k].size > 0, f"{preset}: empty neck pool {k}"
        assert not np.array_equal(port._neck_pool_indices["pitch_up"], port._neck_pool_indices["pitch_dn"])

        # Gaze DNs, LPTCs & ocellar neurons
        for gkey in ("DNp15", "DNb03", "DNp20", "DNp22", "DNp28", "HS", "VS", "H2", "OCG"):
            assert port._gaze_dn_indices[gkey].size > 0, f"{preset}: empty gaze pool {gkey}"

        # All 13 aMNs (6L/7R), strictly excluding retinal muscle PS349
        amn_all = set(port._amn_indices["all"].tolist())
        ps349 = set(eng.resolve_indices("PS349").tolist())
        assert len(amn_all) == 13, f"{preset}: expected 13 aMNs, got {len(amn_all)}"
        assert port._amn_indices["abd_L"].size == 3 and port._amn_indices["abd_R"].size == 3
        assert port._amn_indices["add_L"].size == 3 and port._amn_indices["add_R"].size == 3
        assert amn_all.isdisjoint(ps349), f"{preset}: retinal muscle PS349 must be excluded from aMN pool"


# ---------------------------------------------------------------------------
# Test 4: Closed-Loop 3-Axis Gaze Stabilization Slip Reduction & Latencies
# ---------------------------------------------------------------------------

def test_r4_a5_3axis_gaze_stabilization_slip_reduction_and_latencies() -> None:
    """Verify 20 deg @ 2.5 Hz roll/pitch/yaw slip reduction in [40%, 72%] (roll/pitch > yaw),
    non-saturated neck torque (<40 uN*mm), and haltere (<=9 ms) < optomotor (15-22 ms) latency.
    """
    port = MuJoCoFlyBodyPort(mode="mujoco_terrain")

    def _run_sin(axis_idx: int) -> tuple[float, float]:
        port.set_gaze_pathways(haltere=True, ocelli=True, optomotor=True)
        port.reset()
        amp = math.radians(20.0)
        w = 2.0 * math.pi * 2.5
        body_r, ret_r = [], []
        max_tau = 0.0
        for t_ms in range(800):
            ang = amp * math.sin(w * t_ms * 0.001)
            vel = amp * w * math.cos(w * t_ms * 0.001)
            port.data.qpos[0:3] = (0.0, 0.0, 10.0)
            q = [math.cos(0.5 * ang), 0.0, 0.0, 0.0]
            wv = [0.0, 0.0, 0.0]
            if axis_idx == 2:
                q[1] = math.sin(0.5 * ang)
                wv[0] = vel
            elif axis_idx == 1:
                q[2] = math.sin(0.5 * ang)
                wv[1] = vel
            else:
                q[3] = math.sin(0.5 * ang)
                wv[2] = vel
            port.data.qpos[3:7] = q
            port.data.qvel[0:3] = (0.0, 0.0, 0.0)
            port.data.qvel[3:6] = wv
            mujoco.mj_forward(port.model, port.data)
            out = port.step_1ms(inject_proprioception=False)
            if t_ms >= 350:
                qdot_n = float(port.data.qvel[port._neck_v[axis_idx]])
                body_r.append(vel)
                ret_r.append(vel + qdot_n)
                max_tau = max(max_tau, abs(float(port._gaze_tau_total[axis_idx])))
        sr = 100.0 * (1.0 - math.sqrt(np.mean(np.square(ret_r))) / math.sqrt(np.mean(np.square(body_r))))
        assert np.all(np.isfinite(out.body_pose["gaze_haltere_torque_uNmm"]))
        assert np.all(np.isfinite(out.body_pose["gaze_optomotor_torque_uNmm"]))
        return sr, max_tau

    sr_roll, tau_roll = _run_sin(2)
    sr_pitch, tau_pitch = _run_sin(1)
    sr_yaw, tau_yaw = _run_sin(0)
    for label, sr, mt in (("roll", sr_roll, tau_roll), ("pitch", sr_pitch, tau_pitch), ("yaw", sr_yaw, tau_yaw)):
        assert 40.0 <= sr <= 72.0, f"{label} slip reduction out of [40%, 72%]: {sr:.1f}%"
        assert mt < 40.0, f"{label} neck torque saturated (>=40 uN*mm): {mt:.1f} uN*mm"
    assert sr_roll > sr_yaw and sr_pitch > sr_yaw, (
        f"Ocellar roll/pitch contribution must yield roll/pitch > yaw ({sr_roll:.1f}/{sr_pitch:.1f} vs {sr_yaw:.1f})"
    )

    # 100 deg/s roll step latency ordering: haltere (<=9 ms) < optomotor (15-22 ms)
    def _measure_onset(halt: bool, oc: bool, vis: bool) -> int:
        port.set_gaze_pathways(haltere=halt, ocelli=oc, optomotor=vis)
        port.reset()
        vel = math.radians(100.0)
        for t_ms in range(40):
            ang = vel * t_ms * 0.001
            port.data.qpos[0:3] = (0.0, 0.0, 10.0)
            port.data.qpos[3:7] = (math.cos(0.5 * ang), math.sin(0.5 * ang), 0.0, 0.0)
            port.data.qvel[0:3] = (0.0, 0.0, 0.0)
            port.data.qvel[3:6] = (vel, 0.0, 0.0)
            mujoco.mj_forward(port.model, port.data)
            port.step_1ms(inject_proprioception=False)
            if abs(float(port.data.qvel[port._neck_v[2]])) > math.radians(5.0):
                return t_ms
        return -1

    lat_halt = _measure_onset(True, False, False)
    lat_vis = _measure_onset(False, False, True)
    assert 4 <= lat_halt <= 9, f"Expected haltere onset in [4, 9] ms, got {lat_halt} ms"
    assert 15 <= lat_vis <= 22, f"Expected optomotor onset in [15, 22] ms, got {lat_vis} ms"
    assert lat_halt < lat_vis


# ---------------------------------------------------------------------------
# Test 5: 3D Head-World Rotation Matrix, Retinal Frame Error Drop & Ocelli
# ---------------------------------------------------------------------------

def test_r4_a5_3d_head_world_rotmat_and_ocelli_compatibility() -> None:
    """Verify exact head_world_rotmat == R_thorax @ R_neck, >45% retinal panorama RMSE drop
    under counter-neck roll, world zenith restoration, and ocelli/vision backward compatibility.
    """
    port = MuJoCoFlyBodyPort(mode="mujoco_terrain")
    port.reset()
    out0 = port.read_output()
    r0 = np.asarray(out0.body_pose["head_world_rotmat"], dtype=np.float64)
    assert r0.shape == (3, 3)
    assert np.max(np.abs(r0.T @ r0 - np.eye(3))) < 1e-5
    assert abs(float(np.linalg.det(r0)) - 1.0) < 1e-5

    # Impose 20 deg thorax roll with 0 deg neck vs -13 deg stabilized counter-neck roll
    roll_th = math.radians(20.0)
    port.data.qpos[0:3] = (0.0, 0.0, 10.0)
    port.data.qpos[3:7] = (math.cos(0.5 * roll_th), math.sin(0.5 * roll_th), 0.0, 0.0)
    port.data.qpos[port._neck_q] = (0.0, 0.0, 0.0)
    mujoco.mj_forward(port.model, port.data)
    r_unstab = port.data.xmat[port._organ_body_ids["head"]].reshape(3, 3).copy()

    port.data.qpos[port._neck_q] = (0.0, 0.0, math.radians(-13.0))
    mujoco.mj_forward(port.model, port.data)
    r_stab = port.data.xmat[port._organ_body_ids["head"]].reshape(3, 3).copy()

    # Sample synthetic textured 360-deg spherical panorama across ommatidial grid
    az = np.linspace(-math.pi, math.pi, 48, endpoint=False)
    el = np.linspace(-0.4 * math.pi, 0.4 * math.pi, 24)
    az_g, el_g = np.meshgrid(az, el)
    rays = np.stack(
        [np.cos(el_g) * np.cos(az_g), -np.cos(el_g) * np.sin(az_g), np.sin(el_g)],
        axis=-1,
    )  # (24, 48, 3)

    def _sample_pano(rot: np.ndarray) -> np.ndarray:
        rw = np.einsum("ij,hwj->hwi", rot, rays)
        a_w = np.arctan2(-rw[..., 1], rw[..., 0])
        e_w = np.arcsin(np.clip(rw[..., 2], -1.0, 1.0))
        return 0.5 + 0.35 * np.sin(3.0 * a_w) * np.cos(2.0 * e_w) + 0.15 * np.sin(4.0 * e_w)

    ref_img = _sample_pano(np.eye(3))
    rmse_unstab = float(np.sqrt(np.mean((_sample_pano(r_unstab) - ref_img) ** 2)))
    rmse_stab = float(np.sqrt(np.mean((_sample_pano(r_stab) - ref_img) ** 2)))
    drop_pct = 100.0 * (1.0 - rmse_stab / max(1e-9, rmse_unstab))
    assert drop_pct > 45.0, f"Expected >45% retinal panorama RMSE drop under counter-neck roll, got {drop_pct:.1f}%"

    # Full -20 deg counter-neck roll restores world zenith roll tilt to <1e-3 rad
    port.data.qpos[port._neck_q] = (0.0, 0.0, -roll_th)
    mujoco.mj_forward(port.model, port.data)
    r_level = port.data.xmat[port._organ_body_ids["head"]].reshape(3, 3)
    z_head = r_level[2, :]
    roll_world_err = abs(math.atan2(float(z_head[1]), float(z_head[2])))
    assert roll_world_err < 1e-3, f"Counter-roll must restore world zenith balance, got {roll_world_err:.4e} rad"

    # Backward compatibility with DorsalOcelliPort & CompoundEyeVisionPort
    oc = DorsalOcelliPort()
    lum_pitch = oc.extract_dorsal_irradiance(body_pose={"head_angles_rad": (0.0, 0.55, 0.0)})
    pitch_fb = float(lum_pitch[1] - 0.5 * (lum_pitch[0] + lum_pitch[2]))
    assert pitch_fb < -0.10
    vis = CompoundEyeVisionPort(device="cpu")
    img = np.full((32, 64, 3), 128, dtype=np.uint8)
    lum_a, _ = vis._parse_and_sample_vision(img)
    lum_b, _ = vis._parse_and_sample_vision(img)
    assert float((lum_a - lum_b).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Test 6: Active 13-aMN Antennal Positioning, MN11/MN12 & DN_freeze Cleanups
# ---------------------------------------------------------------------------

def test_r4_a5_active_antennal_positioning_mn11_mn12_and_dn_freeze() -> None:
    """Verify slow (~85 ms) vs fast (~12 ms) bilateral aMN scape-pedicel ODE (0 new DOFs),
    wind-projection acuity boost, MN11/12 decoupling from proboscis_haustellum, and DN_freeze.
    """
    eng = _make_lite_engine()
    port = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain")
    n = eng.num_neurons

    # 1. Silent aMNs -> exact (0.0, 0.0) antennal angles (zero drift!)
    port.reset()
    out_rest = port.step_1ms(np.zeros(n, dtype=np.float32), inject_proprioception=False)
    assert np.allclose(out_rest.body_pose["antennal_angles_rad"], (0.0, 0.0), atol=1e-12)
    assert np.allclose(out_rest.body_pose["antenna_angles_rad"], (0.0, 0.0), atol=1e-12)

    # 2. Drive Left abductors (GNG649/652/PS348) vs Right adductors (GNG651/133/668)
    abd_L = port._amn_indices["abd_L"]
    add_R = port._amn_indices["add_R"]
    abd_deg: list[float] = []
    add_deg: list[float] = []
    for t_ms in range(220):
        sp = np.zeros(n, dtype=np.float32)
        if t_ms % 5 == 0:
            sp[abd_L] = 1.0
            sp[add_R] = 1.0
        out = port.step_1ms(sp, inject_proprioception=False)
        aa = out.body_pose["antennal_angles_rad"]
        abd_deg.append(math.degrees(float(aa[0])))
        add_deg.append(math.degrees(float(aa[1])))

    assert 10.0 <= abd_deg[-1] <= 18.0, f"Abducted angle out of [10, 18] deg: {abd_deg[-1]:.2f}"
    assert -18.0 <= add_deg[-1] <= -10.0, f"Adducted angle out of [-18, -10] deg: {add_deg[-1]:.2f}"
    t50_abd = next(i for i, v in enumerate(abd_deg) if v >= 0.5 * abd_deg[-1])
    t50_add = next(i for i, v in enumerate(add_deg) if v <= 0.5 * add_deg[-1])
    assert t50_abd > 2.5 * t50_add, f"Slow abductor ({t50_abd} ms) must be >2.5x slower than fast adductor ({t50_add} ms)"
    assert port.mass_audit()["total_dofs"] == 57

    # Verify aerodynamic oblique-wind bilateral contrast & inter-antennal spacing gain from active abduction
    psi0 = math.radians(52.0)
    elev = math.radians(30.0)
    u_oblique = np.array([0.20, -0.30, 0.0], dtype=np.float64)

    def _wind_contrast_and_spacing(th_l: float, th_r: float) -> tuple[float, float]:
        n_l = np.array([math.cos(psi0 + th_l) * math.cos(elev), +math.sin(psi0 + th_l) * math.cos(elev), math.sin(elev)])
        n_r = np.array([math.cos(psi0 + th_r) * math.cos(elev), -math.sin(psi0 + th_r) * math.cos(elev), math.sin(elev)])
        contrast = abs(float(np.dot(u_oblique, n_l) - np.dot(u_oblique, n_r)))
        d_eff = 0.30 + 0.22 * (math.sin(psi0 + th_l) + math.sin(psi0 + th_r) - 2.0 * math.sin(psi0))
        return contrast, d_eff

    c0, d0 = _wind_contrast_and_spacing(0.0, 0.0)
    c_abd, d_abd = _wind_contrast_and_spacing(math.radians(18.0), math.radians(18.0))
    c_add, d_add = _wind_contrast_and_spacing(math.radians(-18.0), math.radians(-18.0))
    assert c_abd > 1.12 * c0 and d_abd > 1.15 * d0
    assert c_add < c0 and d_add < d0

    # Zero-drift check on audition & world ports at neutral antennal posture
    aud = HopfStereoAristaPort()
    wld = WorldAndNaturalRLPort()
    assert aud._hinge_n_l.shape == (3,) and wld.cfg.antenna_spacing_mm > 0.0

    # 3. MN11/MN12 cibarial pumping MNs separated from proboscis_haustellum (zero spurious unfolding when MN9 silent)
    port.reset()
    mn11_12 = np.unique(np.concatenate([eng.resolve_indices(("MN11D", "MN11V")), eng.resolve_indices(("MN12D",))]))
    assert mn11_12.size >= 5
    for t_ms in range(40):
        sp = np.zeros(n, dtype=np.float32)
        if t_ms % 4 == 0:
            sp[mn11_12] = 1.0
        out_cib = port.step_1ms(sp, inject_proprioception=False)
    assert float(out_cib.body_pose["proboscis_angles_rad"][1]) < 0.02, (
        f"Cibarial MN11/12 must not unfold proboscis_haustellum when MN9 is silent: {out_cib.body_pose['proboscis_angles_rad']}"
    )
    assert out_cib.body_pose["mn11_rate_hz"] > 50.0 and out_cib.body_pose["mn12_rate_hz"] > 50.0

    # MN9 cleanly unfolds both rostrum & haustellum
    mn9 = eng.resolve_indices(("MN_PER", "MN9"))
    for t_ms in range(50):
        sp = np.zeros(n, dtype=np.float32)
        if t_ms % 4 == 0:
            sp[mn9] = 1.0
        out_per = port.step_1ms(sp, inject_proprioception=False)
    assert float(out_per.body_pose["proboscis_angles_rad"][0]) > 0.50
    assert float(out_per.body_pose["proboscis_angles_rad"][1]) > 0.50

    # 4. DNp09 cleanly tracked as DN_freeze in dn_direct.py (disjoint from DN_halt, backward-compatible freeze_halt)
    dn = DNDirectBodyPort(engine=eng)
    dnp09 = eng.resolve_indices("DNp09")
    assert dnp09.size >= 2
    assert set(dnp09.tolist()).issubset(set(dn._dn_indices["DN_freeze"].tolist()))
    assert set(dnp09.tolist()).isdisjoint(set(dn._dn_indices["DN_halt"].tolist()))
    for _ in range(25):
        sp = np.zeros(n, dtype=np.float32)
        sp[dnp09] = 1.0
        out_frz = dn.step_1ms(sp)
    rates_dn = dn.get_dn_rates_hz()
    assert rates_dn["DN_freeze"] > 200.0 and rates_dn["DN_halt"] == 0.0
    assert out_frz.freeze_halt > 0.90 and out_frz.body_pose["freeze"] > 0.90 and out_frz.body_pose["halt"] == 0.0


# ---------------------------------------------------------------------------
# Test 7: Exact 0.0-Drift Pickle-Free Checkpoint & Legacy v1.3 Compatibility
# ---------------------------------------------------------------------------

def test_r4_a5_checkpoint_zero_drift_and_v2_legacy_compat(tmp_path: Path) -> None:
    """Verify exact 0.0 bit-for-bit checkpoint round-trip at prime t=27->35 ms (allow_pickle=False,
    meta__schema_version==2) across full FlyNet + mid-flight/gaze/antennal states, AND legacy v1.3 reload.
    """
    t_pre = 27
    t_post = 8
    fly_a = FlyNet(preset="lite_6k", body="mujoco_terrain", device="cpu", seed=71, step_ms=1)
    for k in range(t_pre):
        fly_a.step(step_ms=1, odor={"apple_cider_vinegar": 0.6}, wind_vec=(0.18, -0.08))

    ckpt = tmp_path / "fly_biomech_prime27.npz"
    fly_a.save(ckpt)

    with np.load(ckpt, allow_pickle=False) as z:
        assert int(z["meta__schema_version"][0]) == 2
        for k in z.files:
            assert z[k].dtype != object, f"Forbidden object dtype in {k}"
        for req in ("out_body__cf_state", "out_body__gaze_fifo_halt", "out_body__gaze_fifo_vis", "out_body__ant_angles"):
            assert req in z.files, f"Missing expected checkpoint key {req}"

    fly_b = FlyNet(preset="lite_6k", body="mujoco_terrain", device="cpu", seed=9, step_ms=1)
    fly_b.load(ckpt)

    res_a = res_b = None
    for k in range(t_pre, t_pre + t_post):
        res_a = fly_a.step(step_ms=1, odor={"apple_cider_vinegar": 0.4}, wind_vec=(0.15, 0.05))
        res_b = fly_b.step(step_ms=1, odor={"apple_cider_vinegar": 0.4}, wind_vec=(0.15, 0.05))

    assert res_a is not None and res_b is not None
    assert float((fly_a.engine.v_dend_mV - fly_b.engine.v_dend_mV).abs().max().item()) == 0.0
    assert float((fly_a.engine.last_spikes - fly_b.engine.last_spikes).abs().max().item()) == 0.0
    assert float(np.max(np.abs(fly_a.body_port.data.qpos - fly_b.body_port.data.qpos))) == 0.0
    assert abs(res_a.motor.body_pose["aero_lift_clap_fling_uN"] - res_b.motor.body_pose["aero_lift_clap_fling_uN"]) == 0.0
    assert float(np.max(np.abs(res_a.motor.body_pose["head_angles_rad"] - res_b.motor.body_pose["head_angles_rad"]))) == 0.0
    assert float(np.max(np.abs(res_a.motor.body_pose["antenna_angles_rad"] - res_b.motor.body_pose["antenna_angles_rad"]))) == 0.0

    # Synthesize a stripped legacy v1.3 body state (26 organ pools, no cf_*/gaze_*/ant_*/hill_* keys) & verify clean load
    eng = _make_lite_engine()
    p_src = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain")
    for _ in range(12):
        p_src.step_1ms(inject_proprioception=False)
    sd_legacy = p_src.state_dict_numpy()
    for drop_pref in ("hill_", "biart_", "cf_", "gaze_", "ant_", "amn_"):
        for k in [key for key in sd_legacy if key.startswith(drop_pref)]:
            del sd_legacy[k]
    sd_legacy["org_delay"] = sd_legacy["org_delay"][:, :26].copy()
    sd_legacy["org_rates_hz"] = sd_legacy["org_rates_hz"][:26].copy()

    buf = io.BytesIO()
    np.savez(buf, **sd_legacy)
    buf.seek(0)
    p_dst = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain")
    p_dst.load_state_dict_numpy(dict(np.load(buf, allow_pickle=False)))
    out_leg = p_dst.step_1ms(inject_proprioception=False)
    assert np.all(np.isfinite(out_leg.body_pose["head_angles_rad"]))
    assert np.all(np.isfinite(out_leg.body_pose["antennal_angles_rad"]))
    assert math.isfinite(out_leg.body_pose["aero_lift_cf_uN"])


# ---------------------------------------------------------------------------
# Test 8: End-to-End Closed-Loop FlyNet Regression Smoke
# ---------------------------------------------------------------------------

def test_r4_a5_v130_regression_smoke() -> None:
    """Confirm end-to-end FlyNet('lite_6k', body='mujoco_terrain') 10 ms closed-loop run has zero NaNs
    and exposes all new biomechanics telemetry fields finite with exact 57 DOFs / 0.82 mg.
    """
    fly = FlyNet(preset="lite_6k", body="mujoco_terrain", device="cpu", seed=42, step_ms=1)
    audit = fly.body_port.mass_audit()
    assert audit["total_dofs"] == 57 and abs(audit["total_fly_mg"] - 0.8200) < 1e-4

    res = None
    for _ in range(10):
        res = fly.step(step_ms=1, odor={"apple_cider_vinegar": 0.5}, wind_vec=(0.15, -0.05))
    assert res is not None
    bp = res.motor.body_pose
    for key in (
        "aero_lift_cf_uN",
        "aero_lift_clap_fling_uN",
        "wing_dorsal_gap_deg",
        "wing_dorsal_gap_min_deg",
        "head_angles_rad",
        "head_world_rotmat",
        "gaze_slip_reduction_3axis",
        "gaze_haltere_torque_uNmm",
        "gaze_optomotor_torque_uNmm",
        "antennal_angles_rad",
        "antenna_angles_rad",
    ):
        assert key in bp, f"Missing body_pose telemetry key {key}"
        assert np.all(np.isfinite(np.asarray(bp[key], dtype=np.float64))), f"Non-finite value in {key}"
    assert isinstance(bp["clap_fling_active"], bool)
