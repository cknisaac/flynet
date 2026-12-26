"""Round 3 Avenue 6 & Avenue 8 Verification Suite:
Emergent VNC Premotor Segregation & Neural Gait/Grooming, Unsteady LEV/Kramer/Wake-Capture
Aerodynamics, Passive 2nd-Order Torsional Resilin Wing Pitch, Closed-Loop 3D Labellar/Tarsal
Contact & Shear-Sensitive LTM Pulvilli Detachment, Compact GPU Readout & 0.0-Drift Checkpointing.
"""
from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import torch

from flynet.data.loader import load_preset_tables
from flynet.inputs.world_and_rl import WorldAndNaturalRLPort
from flynet.outputs.dn_direct import DNDirectBodyPort
from flynet.outputs.mujoco_body import (
    LEG_NAMES_6,
    MN_POOL_NAMES,
    PREMOTOR_IN_NAMES_7,
    SENSORY_CHANNELS_10,
    MuJoCoFlyBodyPort,
)
from flynet.outputs.vnc_motor import HeadlessVNCMotorPort


class _LiteTableConnectomeEngine:
    """Lightweight duck-typed spiking connectome runner backed directly by `load_preset_tables('lite_6k')`.

    Allows full connectome-verified testing of output ports (including `IN09A`/`IN19A` segregation,
    central `_feco_hook_efference_shunt`, `aDN1/aDN2/DNg12`/`DNp13` grooming, `BDN2/DNg100` neural
    continuum gait, and `WorldAndNaturalRLPort` closed-loop taste/hardness gating) without coupling to
    internal engine refactorings.
    """

    def __init__(self, tables: dict[str, Any]) -> None:
        self.tables_np = tables
        self.num_neurons = int(np.asarray(tables["n_neurons"]).item())
        self.cell_types = [str(x) for x in tables["cell_types"]]
        self._fw = [str(x) for x in tables["flywire_types"]]
        self._mt = [str(x) for x in tables["manc_types"]]
        self._sy = [str(x) for x in tables["synonyms"]]
        self.device = torch.device("cpu")
        self._feco_hook_efference_shunt = torch.zeros((self.num_neurons, 1), dtype=torch.float32)

        # Lightweight COBA-LIF state for closed-loop spiking gait verification
        self._v = np.full(self.num_neurons, -58.0, dtype=np.float32)
        self._ref = np.zeros(self.num_neurons, dtype=np.int32)
        self._g_exc = np.zeros(self.num_neurons, dtype=np.float32)
        self._g_inh = np.zeros(self.num_neurons, dtype=np.float32)
        self.last_spikes = torch.zeros(self.num_neurons, dtype=torch.float32)
        self.c_oa_vuma1 = torch.zeros(1, dtype=torch.float32)
        self.c_oa_optic = torch.zeros(1, dtype=torch.float32)
        self.c_5ht_al = torch.zeros(1, dtype=torch.float32)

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

    def get_orn_glomerulus_map(self) -> dict[str, np.ndarray]:
        orn_idx = self.tables_np["idx_ORN"].astype(np.int64)
        gmap: dict[str, list[int]] = {}
        for i in orn_idx:
            ct = self.cell_types[int(i)]
            gname = ct[4:] if ct.startswith("ORN_") else ct
            gmap.setdefault(gname, []).append(int(i))
        return {k: np.array(v, dtype=np.int64) for k, v in sorted(gmap.items())}

    def add_external_conductance(
        self,
        indices: Any,
        g_exc_nS: float | np.ndarray | torch.Tensor | None = None,
        g_inh_nS: float | np.ndarray | torch.Tensor | None = None,
        g_k_nS: float | np.ndarray | torch.Tensor | None = None,
    ) -> None:
        del g_k_nS
        if isinstance(indices, torch.Tensor):
            idx = indices.detach().cpu().numpy().astype(np.int64).ravel()
        else:
            idx = np.asarray(indices, dtype=np.int64).ravel()
        if idx.size == 0:
            return
        if g_exc_nS is not None:
            v = g_exc_nS.detach().cpu().numpy() if isinstance(g_exc_nS, torch.Tensor) else np.asarray(g_exc_nS, dtype=np.float32)
            np.add.at(self._g_exc, idx, np.maximum(0.0, v))
        if g_inh_nS is not None:
            v = g_inh_nS.detach().cpu().numpy() if isinstance(g_inh_nS, torch.Tensor) else np.asarray(g_inh_nS, dtype=np.float32)
            np.add.at(self._g_inh, idx, np.maximum(0.0, v))

    def step_1ms(self) -> torch.Tensor:
        self._g_exc *= math.exp(-1.0 / 4.5)
        self._g_inh *= math.exp(-1.0 / 6.0)
        g_tot = 1.2 + self._g_exc + self._g_inh
        i_rev = 1.2 * (-58.0) + self._g_exc * 0.0 + self._g_inh * (-72.0)
        v_inf = i_rev / g_tot
        a = 1.0 - np.exp(-g_tot / 12.0)
        active = self._ref <= 0
        self._v = np.where(active, self._v + a * (v_inf - self._v), -60.0)
        sp = active & (self._v >= -45.0)
        self._v = np.where(sp, -60.0, self._v)
        self._ref = np.where(sp, 3, np.maximum(0, self._ref - 1))
        self.last_spikes = torch.from_numpy(sp.astype(np.float32))
        return self.last_spikes


def _make_lite_engine() -> _LiteTableConnectomeEngine:
    tables, _ = load_preset_tables("lite_6k")
    return _LiteTableConnectomeEngine(tables)


def test_r3_passive_resilin_wing_pitch_lev_wake_capture_and_ground_effect() -> None:
    """Verify 200 Hz harmonic-balance dSA, 2nd-order passive torsional resilin wing pitch,
    LEV + Kramer + wake-capture + ground-effect lift, upright thorax, and signed left-brake roll.
    """
    eng = _make_lite_engine()
    port = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain")

    # 1. Hard invariants: exact 57 DOFs and 0.8200 mg adult male mass
    audit = port.mass_audit()
    assert audit["total_dofs"] == 57
    assert abs(audit["total_fly_mg"] - 0.82) < 1e-4

    pwr_L = eng.resolve_indices(
        ("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="L"
    )
    pwr_R = eng.resolve_indices(
        ("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="R"
    )
    neg_L = eng.resolve_indices(("i1 MN", "i2 MN", "b3 MN", "MNwm36"), side="L")
    assert pwr_L.size > 0 and pwr_R.size > 0 and neg_L.size > 0
    n = eng.num_neurons

    def _run_flight(
        *,
        z_init: float = 10.0,
        hold_z: bool = False,
        c_scale: float = 1.0,
        k_scale: float = 1.0,
        phasic_adv: float = 0.0,
        brake_L: bool = False,
        steps: int = 180,
    ) -> dict[str, float]:
        port.set_wing_hinge_override(c_scale=c_scale, k_scale=k_scale, phasic_advance=phasic_adv)
        port.reset()
        port.data.qpos[2] = z_init
        port.data.qvel[:] = 0.0
        lifts: list[float] = []
        l_rot: list[float] = []
        l_wc: list[float] = []
        fp: list[float] = []
        pa: list[float] = []
        o2: list[float] = []
        aoa: list[float] = []
        rev: list[float] = []
        rolls: list[float] = []
        res_pks: list[float] = []
        ges: list[float] = []
        for t_ms in range(steps):
            if hold_z:
                port.data.qpos[2] = z_init
                port.data.qvel[2] = 0.0
            sp = np.zeros(n, dtype=np.float32)
            if (t_ms % 140) == 0 or t_ms == 5:
                sp[pwr_L] = 1.0
                sp[pwr_R] = 1.0
            if brake_L and (t_ms % 10) == 0:
                sp[neg_L] = 1.0
            out = port.step_1ms(sp, inject_proprioception=False)
            bp = out.body_pose
            if t_ms >= 90:
                lifts.append(float(bp["aero_lift_uN"]))
                l_rot.append(float(bp["aero_lift_rot_uN"]))
                l_wc.append(float(bp["aero_lift_wc_uN"]))
                fp.append(float(bp["flight_power_uW"]))
                pa.append(float(bp["aero_mech_power_uW"]))
                o2.append(float(bp["o2_metabolic_flight_power_uW"]))
                aoa.append(float(bp["wing_aoa_mid_deg"][0]))
                rev.append(float(bp["wing_rev_pitch_deg"][0]))
                rolls.append(float(bp["aero_roll_torque_uN_mm"]))
                res_pks.append(float(bp["resilin_stroke_torque_peak_uN_mm"]))
                ges.append(float(bp["aero_ground_effect_factor"]))
        up_z = float(port.data.xmat[port._thorax_body_id].reshape(3, 3)[2, 2])
        return {
            "freq_hz": float(port._wing_freq_hz),
            "mean_lift": float(np.mean(lifts)),
            "peak_lift": float(np.max(lifts)),
            "mean_rot": float(np.mean(l_rot)),
            "mean_wc": float(np.mean(l_wc)),
            "mean_fp": float(np.mean(fp)),
            "mean_pa": float(np.mean(pa)),
            "mean_o2": float(np.mean(o2)),
            "median_aoa": float(np.median(aoa)),
            "median_rev": float(np.median(rev)),
            "mean_roll": float(np.mean(rolls)),
            "max_res": float(np.max(res_pks)),
            "mean_ge": float(np.mean(ges)),
            "up_z": up_z,
        }

    # 2. Free-air hover (z = 10 mm)
    hov = _run_flight(z_init=10.0, hold_z=False)
    assert 192.0 <= hov["freq_hz"] <= 208.0, f"WBF out of [192, 208] Hz: {hov['freq_hz']:.2f}"
    assert 7.2 <= hov["mean_lift"] <= 9.0 and hov["peak_lift"] > 12.0, f"Hover lift mismatch: {hov}"
    assert 21.0 <= hov["mean_fp"] <= 30.0, f"flight_power_uW out of [21, 30] uW: {hov['mean_fp']:.2f}"
    assert 12.0 <= hov["mean_pa"] <= 22.0 and 180.0 <= hov["mean_o2"] <= 300.0
    assert 38.0 <= hov["median_aoa"] <= 52.0, f"Passive midstroke AoA out of [38, 52] deg: {hov['median_aoa']:.1f}"
    assert hov["median_rev"] > 1.5, f"Passive inertial whip must yield advanced pitch reversal (>1.5 deg): {hov['median_rev']:.2f}"
    assert hov["mean_wc"] > 0.25, f"Wake capture lift must exceed 0.25 uN: {hov['mean_wc']:.3f}"
    assert hov["max_res"] > 35.0, f"Pleural resilin peak must exceed 35 uN*mm: {hov['max_res']:.1f}"
    assert hov["up_z"] > 0.85, f"Free-flying thorax must stay upright (up_z > 0.85), got {hov['up_z']:.3f}"

    # 3. Advanced vs Delayed pitch rotation (Sane & Dickinson Kramer + wake capture phase)
    adv = _run_flight(z_init=10.0, hold_z=True, phasic_adv=0.25)
    dly = _run_flight(z_init=10.0, hold_z=True, c_scale=2.5, k_scale=0.6)
    assert adv["mean_lift"] > 1.35 * dly["mean_lift"], (
        f"Advanced rotation lift ({adv['mean_lift']:.2f}) must exceed 1.35x delayed ({dly['mean_lift']:.2f})"
    )
    assert adv["mean_rot"] > 0.4 and dly["mean_rot"] < 0.0, (
        f"Kramer rotational lift must be >+0.4 uN advanced ({adv['mean_rot']:.2f}) and <0 delayed ({dly['mean_rot']:.2f})"
    )

    # 4. Near-ground takeoff lift boost G(z) for z < 2R = 4.70 mm
    g1 = _run_flight(z_init=1.0, hold_z=True)
    g235 = _run_flight(z_init=2.35, hold_z=True)
    g6 = _run_flight(z_init=6.0, hold_z=True)
    assert g1["mean_lift"] > 1.15 * g6["mean_lift"], f"z=1mm ground cushion must boost >15%: {g1['mean_lift']:.2f} vs {g6['mean_lift']:.2f}"
    assert g235["mean_lift"] > 1.02 * g6["mean_lift"], f"z=R ground cushion must boost >2%: {g235['mean_lift']:.2f} vs {g6['mean_lift']:.2f}"
    assert abs(g6["mean_ge"] - 1.0) < 1e-6, f"Ground effect must decay to 1.0 for z >= 2R, got {g6['mean_ge']}"

    # 5. Signed inside-turn roll torque (< -0.5 uN*mm on left i1/i2/b3 brake)
    brk = _run_flight(z_init=10.0, hold_z=True, brake_L=True)
    assert brk["mean_roll"] < -0.5, f"Left i1/i2/b3 brake must produce negative roll torque <-0.5 uN*mm, got {brk['mean_roll']:.3f}"


def test_r3_shear_sensitive_ltm_pulvilli_pulloff_vs_peeloff_and_3d_labellum_contact() -> None:
    """Verify directional proximal-shear LTM pull-off vs peel-off/distal-push detachment,
    180-deg ceiling clinging, closed-loop 3D labellar contact & hardness gating, and per-leg tarsal gating.
    """
    eng = _make_lite_engine()
    port = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain")
    world = WorldAndNaturalRLPort()
    n = eng.num_neurons

    # 1. 90-deg vertical wall proximal-shear pull-off holding
    port.reset()
    for _ in range(15):
        port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    port.set_surface_orientation(pitch_deg=90.0)
    for _ in range(30):
        out_wall = port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    wall_shear = float(np.mean(out_wall.body_pose["tarsal_shear_prox_uN"]))
    wall_adh = float(np.mean(out_wall.body_pose["ltm_adhesion_uN"]))
    assert wall_shear > 2.0, f"90-deg wall climbing must engage proximal shear >2 uN, got {wall_shear:.2f}"
    assert wall_adh > 5.0, f"90-deg wall LTM adhesion must hold >5 uN/leg, got {wall_adh:.2f}"
    assert all(m == "pull_locked" for m in out_wall.body_pose["tarsal_detachment_mode"])

    # 2. Peel-off detachment via Ta_lev (>80% drop!)
    for _ in range(20):
        out_peel = port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0), "Ta_lev": np.full(6, 2.0)})
    peel_adh = float(np.mean(out_peel.body_pose["ltm_adhesion_uN"]))
    assert peel_adh < 0.20 * wall_adh, f"Ta_lev peel-off must drop LTM adhesion >80% ({peel_adh:.3f} vs {wall_adh:.2f})"

    # 3. Distal-push detachment via Ti_ext (>80% drop with negative proximal shear!)
    port.set_surface_orientation(pitch_deg=0.0)
    port.reset()
    min_shear_seen = 0.0
    for _ in range(20):
        out_push = port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0), "Ti_ext": np.full(6, 2.0)})
        min_shear_seen = min(min_shear_seen, float(np.min(out_push.body_pose["tarsal_shear_prox_uN"])))
    push_adh = float(np.mean(out_push.body_pose["ltm_adhesion_uN"]))
    assert min_shear_seen < -0.5, f"Ti_ext must generate distal push shear <-0.5 uN, got {min_shear_seen:.2f}"
    assert push_adh < 0.20 * wall_adh, f"Ti_ext distal push must drop LTM adhesion >80% ({push_adh:.3f} vs {wall_adh:.2f})"

    # 4. 180-deg inverted ceiling clinging vs falling
    port.set_surface_orientation(pitch_deg=0.0)
    port.reset()
    for _ in range(10):
        port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    port.set_surface_orientation(pitch_deg=180.0)
    for _ in range(40):
        port.step_1ms(mn_spikes={"LTM": np.full(6, 2.0)})
    z_cling = float(port.data.xpos[port._thorax_body_id, 2])

    port.set_surface_orientation(pitch_deg=0.0)
    port.reset()
    for _ in range(10):
        port.step_1ms()
    port.set_surface_orientation(pitch_deg=180.0)
    for _ in range(40):
        port.step_1ms()
    z_fall = float(port.data.xpos[port._thorax_body_id, 2])
    assert z_cling < 1.35 and z_fall > z_cling + 1.5, f"Ceiling cling failed: z_cling={z_cling:.3f}, z_fall={z_fall:.3f}"

    # 5. Closed-loop 3D labellar contact & soft vs hard substrate taste gating
    port.set_surface_orientation(pitch_deg=0.0)
    port.set_food_droplet(pos_xyz_mm=(0.80, 0.0, 0.56), radius_mm=0.12, hardness=0.15)
    assert port.labellum_contact_mode == "closed_loop"
    port.reset()

    # 5a. Folded proboscis (MN9 = 0): zero 3D labellar contact -> zero labellar sweet GRN conductance!
    for _ in range(30):
        out_fold = port.step_1ms(np.zeros(n, dtype=np.float32), inject_proprioception=False)
    assert out_fold.body_pose["labellum_contact_force_uN"] == 0.0
    assert out_fold.body_pose["labellum_in_contact"] is False
    assert out_fold.body_pose["per_contact_gate_phys"] == 0.0
    world.reset()
    for _ in range(15):
        w_fold = world.step_1ms(
            eng,
            sugar=1.0,
            per_contact_gate=out_fold.body_pose["per_contact_gate_phys"],
            food_hardness=0.15,
        )
    assert w_fold["g_grn_sweet_nS"] == 0.0, "Folded proboscis with 0 contact must yield 0.0 sweet GRN conductance!"

    # 5b. Extended proboscis (MN9 active) on soft food (hardness=0.15) vs hard food (hardness=0.92)
    mn9 = eng.resolve_indices(("MN_PER", "MN9"))
    assert mn9.size > 0
    for t_ms in range(80):
        sp = np.zeros(n, dtype=np.float32)
        if t_ms % 5 == 0:
            sp[mn9] = 1.0
        out_soft = port.step_1ms(sp, inject_proprioception=False)
    assert out_soft.body_pose["labellum_contact_force_uN"] > 0.05
    assert out_soft.body_pose["labellum_in_contact"] is True
    gate_soft = float(out_soft.body_pose["per_contact_gate_phys"])
    assert gate_soft > 0.65

    world.reset()
    for _ in range(25):
        w_soft = world.step_1ms(
            eng,
            sugar=1.0,
            per_contact_gate=gate_soft,
            food_hardness=out_soft.body_pose["food_hardness_eff"],
        )
    assert w_soft["g_grn_sweet_nS"] > 2.0, f"Extended soft food contact must drive sweet GRNs >2 nS, got {w_soft['g_grn_sweet_nS']:.2f}"

    # Switch droplet to hard food (hardness=0.92)
    port.set_food_droplet(pos_xyz_mm=(0.80, 0.0, 0.56), radius_mm=0.12, hardness=0.92)
    for t_ms in range(25):
        sp = np.zeros(n, dtype=np.float32)
        if t_ms % 5 == 0:
            sp[mn9] = 1.0
        out_hard = port.step_1ms(sp, inject_proprioception=False)
    gate_hard = float(out_hard.body_pose["per_contact_gate_phys"])
    world.reset()
    for _ in range(25):
        w_hard = world.step_1ms(
            eng,
            sugar=1.0,
            per_contact_gate=gate_hard,
            food_hardness=out_hard.body_pose["food_hardness_eff"],
        )
    assert w_hard["g_grn_sweet_nS"] < 0.50 * w_soft["g_grn_sweet_nS"], (
        f"Hard food must suppress sweet GRNs >50% via NOMPC/TPMN ({w_hard['g_grn_sweet_nS']:.2f} vs {w_soft['g_grn_sweet_nS']:.2f})"
    )
    assert w_hard["g_bm_labellar_outer_nS"] > 2.0 * max(0.05, w_soft["g_bm_labellar_outer_nS"])
    assert w_hard["g_tpmn_peg_inner_nS"] > 2.0 * max(0.05, w_soft["g_tpmn_peg_inner_nS"])

    # 6. Per-leg 3D tarsal contact gating: lift T1_L into swing (Tr_lev = 2.0) -> T1_L gate == 0 while stance legs > 0.5
    port.clear_food_droplet()
    port.reset()
    tr_lev = np.zeros(6, dtype=np.float64)
    tr_lev[0] = 2.0
    for _ in range(25):
        out_sw = port.step_1ms(mn_spikes={"Tr_lev": tr_lev})
    fn6 = out_sw.body_pose["tarsal_normal_forces_uN"]
    g6 = out_sw.body_pose["leg_contact_gates_6"]
    assert fn6[0] == 0.0 and g6[0] == 0.0, f"Lifted T1_L must have 0 normal force & contact gate, got Fn={fn6[0]}, gate={g6[0]}"
    assert float(np.mean(g6[1:])) > 0.50, f"Grounded stance legs must stay contact-gated >0.5, got {g6[1:]}"


def test_r3_emergent_vnc_premotor_segregation_neural_grooming_gait_and_zero_drift_checkpoint() -> None:
    """Verify IN09A vs IN19A segregation, grooming DN split & neural-first grooming,
    neural continuum gait assay, compact GPU readout, and exact 0.0-drift pickle-free .npz reload.
    """
    eng = _make_lite_engine()
    n = eng.num_neurons

    # 1. IN09A (Hook-selective) vs IN19A (Claw-selective) segregation & central _feco_hook_efference_shunt
    mj = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain")
    vnc = HeadlessVNCMotorPort(engine=eng)
    dn = DNDirectBodyPort(engine=eng)

    for port_obj in (mj, vnc):
        in09_set = set(port_obj._premotor_indices["IN09A"].tolist())
        in19_set = set(port_obj._premotor_indices["IN19A"].tolist())
        assert len(in09_set) > 0 and len(in19_set) > 0
        assert in09_set.isdisjoint(in19_set), "IN09A and IN19A must be strictly segregated!"
        for fam in PREMOTOR_IN_NAMES_7:
            assert port_obj._premotor_indices[fam].size > 0, f"Expected non-empty premotor family {fam}"

    sn_map = eng.get_leg_sn_channels()
    hook_all = np.unique(np.concatenate([sn_map[lg][ch] for lg in LEG_NAMES_6 for ch in ("hook_flex", "hook_ext")]))
    claw_all = np.unique(np.concatenate([sn_map[lg][ch] for lg in LEG_NAMES_6 for ch in ("claw_flex", "claw_ext")]))
    in09_idx = mj._premotor_indices["IN09A"]
    in19_idx = mj._premotor_indices["IN19A"]

    # Firing IN19A alone must NOT populate Hook efference shunt
    eng._feco_hook_efference_shunt.zero_()
    sp19 = np.zeros(n, dtype=np.float32)
    sp19[in19_idx] = 1.0
    for _ in range(5):
        mj.step_1ms(sp19, engine=eng, inject_proprioception=False)
    assert float(eng._feco_hook_efference_shunt.abs().max().item()) == 0.0

    # Firing IN09A populates Hook shunt (>1.0) while leaving Claw shunt == 0.0
    sp09 = np.zeros(n, dtype=np.float32)
    sp09[in09_idx] = 1.0
    for _ in range(5):
        out_09 = mj.step_1ms(sp09, engine=eng, inject_proprioception=False)
    assert float(eng._feco_hook_efference_shunt[hook_all].mean().item()) > 1.0
    assert float(eng._feco_hook_efference_shunt[claw_all].abs().max().item()) == 0.0
    assert out_09.body_pose["vnc_premotor_rates_hz"]["IN09A"] > 50.0

    # 2. DN_forward vs DN_groom_post classification (BDN2/DNg100 & DNb08 in forward; DNb01 strictly in groom_post)
    dng100 = set(eng.resolve_indices("DNg100").tolist())
    dnb08 = set(eng.resolve_indices("DNb08").tolist())
    dnb01 = set(eng.resolve_indices("DNb01").tolist())
    dn_fwd_set = set(dn._dn_indices["DN_forward"].tolist())
    dn_gpost_set = set(dn._dn_indices["DN_groom_post"].tolist())
    assert dng100.issubset(dn_fwd_set) and dnb08.issubset(dn_fwd_set)
    assert dnb01.isdisjoint(dn_fwd_set) and dnb01.issubset(dn_gpost_set)

    # 3. Neural-first grooming driving (aDN1/aDN2/DNg12 + T1 MNs -> groom_neural_fraction > 0.5 & >=3 posterior contacts)
    mj.reset()
    mj.set_body_dust([0.85, 0.85, 0.85, 0.85, 0.85])
    assert mj._aux_indices["groom_ant"].size > 0 and mj._aux_indices["groom_post"].size > 0
    mn_pools = eng.get_leg_mn_pools()
    t1_flex = np.unique(
        np.concatenate([mn_pools["T1_L"]["Ti_flex"]["all"], mn_pools["T1_R"]["Ti_flex"]["all"], mn_pools["T1_L"]["Tr_lev"]["all"], mn_pools["T1_R"]["Tr_lev"]["all"]])
    )
    t1_ext = np.unique(np.concatenate([mn_pools["T1_L"]["Ti_ext"]["all"], mn_pools["T1_R"]["Ti_ext"]["all"]]))
    for t_ms in range(100):
        sp = np.zeros(n, dtype=np.float32)
        if t_ms % 4 == 0:
            sp[mj._aux_indices["groom_ant"]] = 1.0
        if (t_ms % 20) < 10:
            sp[t1_flex] = 1.0
        else:
            sp[t1_ext] = 1.0
        out_ng = mj.step_1ms(sp, inject_proprioception=False)
    assert out_ng.body_pose["groom_neural_fraction"] > 0.5
    assert int(np.sum(out_ng.leg_contacts[[1, 3, 4, 5]])) >= 3
    assert float(out_ng.body_pose["body_dust_5"][0]) < 0.85
    assert abs(float(out_ng.body_pose["body_dust_5"][3]) - 0.85) < 1e-6

    # Non-flight haltere gating when bound vs unbound
    mj.reset()
    out_quiet = mj.step_1ms(np.zeros(n, dtype=np.float32), inject_proprioception=False)
    assert mj._haltere_amp_rad < 0.25, f"Bound non-flight haltere amp should be gated (~0.15 rad), got {mj._haltere_amp_rad}"
    mj_unb = MuJoCoFlyBodyPort(mode="mujoco_terrain")
    mj_unb.step_1ms()
    assert abs(mj_unb._haltere_amp_rad - 0.55) < 0.05

    # 4. Emergent neural continuum gait (BDN2/DNg100 + DNg97 + DNg14 + DNb08 + IN06B/IN07B/IN19B)
    res_slow = vnc.assay_neural_continuum_gait(eng, speed_drive=0.12, duration_ms=320)
    res_mid = vnc.assay_neural_continuum_gait(eng, speed_drive=0.50, duration_ms=320)
    res_fast = vnc.assay_neural_continuum_gait(eng, speed_drive=0.90, duration_ms=320)
    assert res_slow["duty_factor"] > 0.65, f"Slow neural wave duty must be >0.65, got {res_slow['duty_factor']:.3f}"
    assert res_fast["duty_factor"] < 0.58, f"Fast neural tripod duty must be <0.58, got {res_fast['duty_factor']:.3f}"
    assert res_slow["duty_factor"] > res_mid["duty_factor"] > res_fast["duty_factor"]
    for res in (res_slow, res_mid, res_fast):
        assert res["in06b_spikes"] > 0 and res["in07b_spikes"] > 0 and res["in19b_spikes"] > 0
        assert res["tr_lev_spikes"] > 0 and res["tr_dep_spikes"] > 0
    # Legacy assay_continuum_gait stays 100% backward-compatible
    d_lo, c_lo = vnc.assay_continuum_gait(0.12, 320)
    d_hi, c_hi = vnc.assay_continuum_gait(0.90, 320)
    assert d_lo > 0.68 and d_hi < 0.56 and c_lo == 0 and c_hi == 0

    # 5. Compact _readout_idx_gpu + CUDA parity (if CUDA available) + exact 0.0-drift pickle-free .npz reload
    for p_obj in (mj, vnc, dn):
        assert p_obj._readout_idx_gpu is not None
        assert int(p_obj._readout_idx_gpu.numel()) < int(0.30 * n)

    if torch.cuda.is_available():
        rng_c = np.random.default_rng(77)
        sp_cpu = torch.from_numpy((rng_c.random(n) < 0.05).astype(np.float32))
        sp_gpu = sp_cpu.to("cuda")
        p_cpu = DNDirectBodyPort(engine=eng)
        p_gpu = DNDirectBodyPort(engine=eng)
        o_c = p_cpu.step_1ms(sp_cpu)
        o_g = p_gpu.step_1ms(sp_gpu)
        assert o_c.forward == o_g.forward and o_c.turn == o_g.turn and o_c.groom == o_g.groom

    rng_sp = np.random.default_rng(2026)
    sp_seq = (rng_sp.random((62, n)) < 0.025).astype(np.float32)

    def _assert_zero_drift(mk_fn: Any, step_fn: Any) -> None:
        pA = mk_fn()
        pB = mk_fn()
        pA.register_channel("test_btn", "DNg100", tau_ms=10.0, gain=1.5)
        pB.register_channel("test_btn", "DNg100", tau_ms=10.0, gain=1.5)
        for t_i in range(27):  # Prime non-multiple timestamp!
            step_fn(pA, t_i)
        buf = io.BytesIO()
        np.savez(buf, **pA.state_dict_numpy())
        buf.seek(0)
        loaded = dict(np.load(buf, allow_pickle=False))
        pB.load_state_dict_numpy(loaded)
        max_diff = 0.0
        for t_i in range(27, 62):
            oA = step_fn(pA, t_i)
            oB = step_fn(pB, t_i)
            max_diff = max(
                max_diff,
                abs(oA.forward - oB.forward),
                abs(oA.turn - oB.turn),
                abs(oA.lateral - oB.lateral),
                abs(oA.wing_left - oB.wing_left),
                abs(oA.proboscis_extension - oB.proboscis_extension),
                abs(oA.custom_channels["test_btn"] - oB.custom_channels["test_btn"]),
            )
            if hasattr(pA, "data"):
                max_diff = max(
                    max_diff,
                    float(np.max(np.abs(pA.data.qpos - pB.data.qpos))),
                    float(np.max(np.abs(pA.data.qvel - pB.data.qvel))),
                )
        assert max_diff == 0.0, f"Expected exact 0.0 checkpoint drift, got {max_diff:.3e}"

    _assert_zero_drift(
        lambda: MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain"),
        lambda p, t: p.step_1ms(sp_seq[t], inject_proprioception=False),
    )
    _assert_zero_drift(
        lambda: MuJoCoFlyBodyPort(engine=eng, mode="mujoco_treadmill"),
        lambda p, t: p.step_1ms(sp_seq[t], inject_proprioception=False),
    )
    _assert_zero_drift(
        lambda: HeadlessVNCMotorPort(engine=eng),
        lambda p, t: p.step_1ms(sp_seq[t], inject_proprioception=False),
    )
    _assert_zero_drift(
        lambda: DNDirectBodyPort(engine=eng),
        lambda p, t: p.step_1ms(sp_seq[t]),
    )
