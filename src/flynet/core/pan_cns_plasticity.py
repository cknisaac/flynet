"""Pan-CNS Non-Mushroom-Body Synaptic Plasticity Engine (`PanCNSPlasticity` v2.0).

Implements literature-grounded synaptic plasticity across **five adaptive circuits outside
the Mushroom Body** directly on `MaleCNSEngine.w_tri_gpu` (and synchronized live with
`MultiBranchDendriticTree.w_branch_spmv`!) across `"lite_6k"`, `"fast_75k"`, and `"full_malecns"`:

1. **Central Complex Visual-Ring (`ER1..6/ExR`) -> `EPG` Heading Compass Plasticity**
   (Fisher et al., *Nature* 2019 & *Nature* 2022; Kim et al., *Nature* 2019):
   - Multiplicatively gated by active rotational/orienting drive (`PEN` angular velocity +
     `ExR2` `c_da_cx`), preventing stationary single-wedge compass erosion!
2. **Antennal Lobe Inhibitory Odor Habituation & Salience Dishabituation (`ALLN -> ALPN/ORN`)**
   (Das et al., *PNAS* 2011; Sudhakaran et al., *Neuron* 2012).
3. **VNC Proprioceptive-Premotor Sensorimotor Gain Calibration (`SN/IN -> MN_6leg`)**
   (Azevedo et al., *Curr. Biol.* 2020; Bässler & Büschges, *Brain Res. Rev.* 1998).
4. **Fan-Shaped Body (`FB`) Dopamine- & Valence-Gated `FC2` Allocentric Goal-Heading Vector Memory**
   (Mussells Pires, Abbott & Maimon, *Nature* 2024; Westeinde et al., *Nature* 2024; Dan et al., *Neuron* 2024):
   - Discovers real MaleCNS inhibitory tangential `FB1..FB9 -> FC2` and excitatory columnar
     `PFN/hDelta/vDelta -> FC2` CSR synapses (`FC2 -> PFL3/PFL2` steering comparator!).
   - Positive valence (`c_da_fb` + `PAM - PPL1`) carves an inhibitory trough (`FB_tang -> FC2` LTD)
     and excitatory peak (`PFN/hDelta -> FC2` LTP) at the active `FC2` heading column `theta_goal`;
     aversive punishment reverses the sign (`theta_goal + pi` repulsion!), paired with per-`FC2`
     heterosynaptic row normalization.
   - Couples body translational velocity `(v_fwd, v_lat)` onto `PFNd_L/R` & `PFNv_L/R` -> `hDeltaB`
     for 4-basis allocentric travel-vector & path integration (Lyu, Abbott & Maimon, *Nature* 2022).
5. **Mushroom Body `KC -> APL` `Dop2R`-Gated Associative Inhibitory Memory Trace**
   (Liu & Davis, *Nat. Neurosci.* 2009; Zhou et al., *PNAS* 2019).
"""
from __future__ import annotations

import math
import re
from typing import Any, Final

import numpy as np
import torch

from flynet.core.malecns_engine import _EPG_WEDGE_ORDER

_ER_COMPASS_RE: Final[re.Pattern[str]] = re.compile(r"^ER(?:1|2|3|4|6)(?:$|[_a-zA-Z])", re.IGNORECASE)
_ER_TYPE_RE: Final[re.Pattern[str]] = _ER_COMPASS_RE  # Backward-compat alias (excludes ER5 sleep homeostat & ExR!)
_PB_GLOM_RE: Final[re.Pattern[str]] = re.compile(r"_([LR][1-9])(?:_|$)")
_ALLN_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:lLN|l2LN|vLN|v2LN|il3LN|AL[-_]?LN|ALLN|ALIN|LN60\b)",
    re.IGNORECASE,
)
_ALPN_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[A-Z]{1,2}\d?[a-z]?_(?:ad|l|v|lv|il)PN"
    r"|M_(?:ad|l|l2|v|lv|il|im|sm|sp|v2)PN"
    r"|MZ_lv\d*PN"
    r"|V_l2PN"
    r"|VP\d?[a-z\d]*_(?:ad|l|v|lv|il)PN"
    r"|ALPN|uPN|mPN)",
    re.IGNORECASE,
)
_FB_TANG_RE: Final[re.Pattern[str]] = re.compile(r"^FB[1-9]", re.IGNORECASE)
_FB_COL_PRE_RE: Final[re.Pattern[str]] = re.compile(r"^(?:PFN|hDelta|vDelta|FC1|FC3)", re.IGNORECASE)
_FB_COL_TAG_RE: Final[re.Pattern[str]] = re.compile(r"_C(\d+)(?!\d)", re.IGNORECASE)

PAN_CNS_PLASTICITY_DEFAULTS: Final[dict[str, float]] = {
    # 1. CX ER -> EPG Visual-Tether Anti-Hebbian LTD (Fisher et al. Nature 2022 rotational gate!)
    "cx_w_min": 0.15,
    "cx_w_max": 2.50,
    "cx_tau_pre_ms": 40.0,
    "cx_tau_post_ms": 40.0,
    "cx_tau_pen_ms": 60.0,
    "cx_rate_thresh_hz": 3.0,
    "cx_rate_half_hz": 25.0,
    "cx_gate_base": 0.00,        # Strictly 0.0 when stationary (`PEN == 0` & `ExR2 == 0` -> zero pinning!)
    "cx_gate_da": 2.40,
    "cx_gate_oa": 1.00,
    "cx_gate_pen": 1.80,
    "cx_k_ltd_s": 3.20,
    "cx_k_ltd_vis": 3.20,        # Visual landmarks (ER2 / ER4d / ER3*)
    "cx_k_ltd_pol": 1.95,        # Polarized sky (ER4m)
    "cx_k_ltd_wind": 2.40,       # Airflow / wind (ER1_a/b/c)
    "cx_k_ltd_rec": 0.00,        # Recurrent feedback (ER6 — fixed!)
    "cx_norm_alpha": 0.40,
    # 1b. Multi-Cue CX Fusion, Self-Sustaining Darkness Ring Attractor & OU Angular Diffusion
    "cx_dark_sustain_nS": 1.88,
    "cx_dark_tau_phase_ms": 45.0,
    "cx_dark_drift_tau_ms": 350.0,
    "cx_dark_drift_sigma_deg_s": 4.6,
    "cx_dark_pen_gain_ns": 0.40,
    "cx_cue_anchor_gain_ns": 2.40,
    "er1_wind_gain_ns": 3.00,
    "er4m_pol_gain_ns": 5.20,
    "er_vis_lmk_gain_ns": 2.60,
    "er_sky_grad_gain_ns": 3.40,
    "pfn_wind_gain_ns": 3.40,
    "pfna_wind_tau_ms": 50.0,
    "wind_fc2_gain_ns": 1.60,
    # 2. AL ALLN -> ALPN & ORN Inhibitory Odor Habituation / Dishabituation
    "al_w_min": 0.50,
    "al_w_max": 2.20,
    "al_tau_trace_ms": 150.0,
    "al_tau_dan_ms": 80.0,
    "al_tau_dishab_ms": 200.0,
    "al_rate_thresh_hz": 2.0,
    "al_rate_half_hz": 20.0,
    "al_dan_thresh_hz": 12.0,
    "al_dan_scale_hz": 25.0,
    "al_k_hab_s": 0.85,
    "al_k_dishab_s": 3.50,
    "al_k_decay_s": 0.015,
    "al_dishab_suppress": 4.0,
    # 3. VNC SN_10ch / Premotor IN -> MN_6leg Homeostatic Hyperactivity Brake (no artificial resting floor!)
    "vnc_w_min": 0.50,
    "vnc_w_max": 1.80,
    "vnc_tau_pre_ms": 200.0,
    "vnc_tau_ca_ms": 500.0,
    "vnc_pre_thresh_hz": 2.0,
    "vnc_pre_half_hz": 20.0,
    "vnc_target_slow_hz": 25.0,
    "vnc_target_inter_hz": 0.0,
    "vnc_target_fast_hz": 0.0,
    "vnc_max_safe_slow_hz": 45.0,
    "vnc_max_safe_inter_hz": 45.0,
    "vnc_max_safe_fast_hz": 60.0,
    "vnc_err_deadband": 0.10,
    "vnc_k_homeo_s": 0.28,
    "vnc_post_gate_w": 0.25,
    "vnc_pre_gate_w": 0.75,
    # 4. Fan-Shaped Body `FB_tang / PFN / hDelta -> FC2` Goal-Heading Vector Memory (Pires 2024; Dan 2024)
    "fb_inh_w_min": 0.20,
    "fb_inh_w_max": 2.40,
    "fb_exc_w_min": 0.40,
    "fb_exc_w_max": 2.20,
    "fb_tau_trace_ms": 65.0,
    "fb_rate_half_hz": 22.0,
    "fb_k_goal_s": 4.20,
    "fb_norm_alpha": 0.35,
    "pfn_vel_gain_ns": 3.20,
    "pfnv_vel_gain_ns": 6.40,       # Compensates 20 PFNv vs 40 PFNd -> hDeltaB EM ratio
    "pfn_base_carrier_ns": 0.35,    # Resting PFN carrier tone enabling stationary compass phase readout
    "hdeltab_phasor_gain_ns": 3.80, # 4-quadrant PFNd/PFNv -> hDeltaB world-centric travel vector drive
    "pi_tau_s": 300.0,              # Fan-Shaped Body path-integration memory decay (Stone et al. 2017)
    "pi_food_tau_s": 45.0,          # Post-sucrose local-search memory decay (Kim & Dickinson 2017)
    "pi_excursion_thresh": 0.28,    # Normalized excursion radius (~7 mm) arming automatic homing
    "pi_fc2_homing_gain_ns": 4.20,  # Context-gated -H/||H|| homing projection onto FC2 goal columns
    # 4b. CX PFL3_L/R Cosine Goal Comparator & PFL2 180-deg Anti-Goal Brake (Pires 2024; Westeinde 2024)
    "pfl_tau_rate_ms": 20.0,
    "pfl3_coinc_gain_ns": 4.20,
    "pfl2_coinc_gain_ns": 5.20,
    "pfl3_lal_gain_ns": 3.40,
    "pfl3_steer_gain_ns": 4.80,
    "pfl3_contra_glucl_ns": 3.50,
    "pfl2_dna03_gain_ns": 6.20,
    "pfl2_fwd_brake_ns": 6.00,
    "pfl2_turn_gain_boost": 0.90,
    # 5. Mushroom Body `KC -> APL` `Dop2R`-Gated Associative LTD (Liu & Davis 2009)
    "ka_w_min": 0.45,
    "ka_w_max": 1.25,
    "ka_k_ltd_s": 2.20,
    "ka_k_rec_s": 0.002,
    # 6. VNC `aPKC`/`FoxP` Operant Motor Self-Learning (Brembs & Plendl 2008; Mendoza 2014; Ehweiner 2024)
    "op_w_min": 0.50,
    "op_w_max": 2.20,
    "op_tau_elig_ms": 600.0,
    "op_rate_half_hz": 18.0,
    "op_k_syn_s": 0.85,
    "op_k_vth_mv_s": 1.60,
    "op_vth_max_mv": 4.0,
    "op_k_vth_decay_s": 0.004,
    "op_k_decay_s": 0.0005,
    # 7. Site 3 (`MBON/PFL/LAL/SMP/VES/CRE/IPS/SPS/GNG/CB/CL/VPN -> DN` 3-factor neuromodulatory plasticity)
    "reaff_tau_ms": 85.0,
    "reaff_elig_tau_ms": 450.0,
    "lal_w_min": 0.50,
    "lal_w_max": 2.20,
    "lal_k_syn_s": 2.40,
    "lal_rate_half_hz": 18.0,
    "lal_k_decay_s": 0.0005,
    "lal_wait_opp_gain": 0.35,
    "op_wait_opp_gain": 0.25,
    "explore_babble_tau_ms": 45.0,
    # 7b. v1.5.3 Surprise RPE EMA, Multi-hop Relays, Disinhibition & Brp Structural Active-Zone Sprouting
    "dan_ema_tau_ms": 2500.0,
    "rpe_deadzone": 0.035,
    "relay_k_syn_s": 1.35,
    "relay_norm_alpha": 0.20,
    "inh_disinh_k_syn_s": 1.80,
    "brp_max_tbars": 14.0,
    "brp_k_sprout_s": 1.20,
    "brp_k_retract_s": 0.45,
    "brp_k_cons_tag_s": 0.35,
    "brp_k_mature_s": 0.18,
    "brp_pool_frac": 0.35,
    "shy_labile_prune_mult": 2.50,
    # Synaptic Homeostasis Hypothesis (SHY) slow-wave sleep renormalization
    "k_shy_sleep_s": 0.12,
    # Shared GPCR half-activation constant (aligned to MaleCNSEngine `gpcr_k_half = 0.35`!)
    "gpcr_k_half": 0.35,
}

_EXCL_COMM_EXC_HL: Final[tuple[str, ...]] = ("IN01A", "IN19B", "IN08B", "IN07B", "IN11A")
_EXCL_COMM_INH_HL: Final[tuple[str, ...]] = ("IN13B", "IN14A", "IN12B", "IN06B")
_LEG_IS_RIGHT: Final[tuple[bool, bool, bool, bool, bool, bool]] = (False, False, True, True, False, True)


def _build_compact_edge_table(
    csr_pos: np.ndarray,
    pre_global: np.ndarray,
    post_global: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(csr_pos) == 0:
        empty_l = torch.zeros(0, dtype=torch.long, device=device)
        return empty_l, empty_l, empty_l, empty_l, empty_l
    uniq_pre, edge_pre = np.unique(pre_global, return_inverse=True)
    uniq_post, edge_post = np.unique(post_global, return_inverse=True)
    return (
        torch.from_numpy(csr_pos.astype(np.int64, copy=False)).to(device=device, dtype=torch.long),
        torch.from_numpy(uniq_pre.astype(np.int64, copy=False)).to(device=device, dtype=torch.long),
        torch.from_numpy(uniq_post.astype(np.int64, copy=False)).to(device=device, dtype=torch.long),
        torch.from_numpy(edge_pre.astype(np.int64, copy=False)).to(device=device, dtype=torch.long),
        torch.from_numpy(edge_post.astype(np.int64, copy=False)).to(device=device, dtype=torch.long),
    )


class PanCNSPlasticity:
    """Vectorized 5-Circuit Pan-CNS non-MB synaptic plasticity & `FC2` goal-memory engine (v2.0)."""

    def __init__(
        self,
        engine: Any,
        dt_ms: float = 1.0,
        update_interval_ms: int = 5,
        **param_overrides: float,
    ) -> None:
        if dt_ms <= 0.0:
            raise ValueError(f"dt_ms must be > 0, got {dt_ms}")
        if int(update_interval_ms) < 1:
            raise ValueError(f"update_interval_ms must be >= 1, got {update_interval_ms}")

        self._engine = engine
        self.device: torch.device = engine.device
        self.dt_ms: float = float(dt_ms)
        self.update_interval_ms: int = int(update_interval_ms)
        self.dt_upd_s: float = (self.dt_ms * float(self.update_interval_ms)) / 1000.0
        self._rate_scale_hz: float = 1000.0 / self.dt_ms

        params = dict(PAN_CNS_PLASTICITY_DEFAULTS)
        for k, v in param_overrides.items():
            if k not in params:
                raise ValueError(f"Unknown PanCNSPlasticity parameter: {k}")
            params[k] = float(v)
        self.params: dict[str, float] = params

        self._frozen: bool = False
        self._step_count: int = 0

        self._discover_circuits(engine)

        q_ms = lambda tau: math.exp(-self.dt_ms / max(1e-6, float(tau)))
        self._q_cx_pre = q_ms(params["cx_tau_pre_ms"])
        self._q_cx_post = q_ms(params["cx_tau_post_ms"])
        self._q_cx_pen = q_ms(params["cx_tau_pen_ms"])
        self._q_al_trace = q_ms(params["al_tau_trace_ms"])
        self._q_al_dan = q_ms(params["al_tau_dan_ms"])
        self._q_al_dishab = q_ms(params["al_tau_dishab_ms"])
        self._q_vnc_pre = q_ms(params["vnc_tau_pre_ms"])
        self._q_vnc_ca = q_ms(params["vnc_tau_ca_ms"])
        self._q_fb_trace = q_ms(params["fb_tau_trace_ms"])
        self._q_pfl_rate = q_ms(params["pfl_tau_rate_ms"])
        self._q_pi_zero = q_ms(25.0)
        self._q_pi_food_charge = q_ms(20.0)
        self._q_pi_food_decay = math.exp(-(self.dt_ms * 1e-3) / max(1.0, float(params["pi_food_tau_s"])))

        dev = self.device
        dtype = torch.float32

        # 1. CX ER -> EPG state (+ Multi-Cue Fusion, Darkness Persistence & OU Drift)
        self.cx_r_pre = torch.zeros(self.n_cx_pre, dtype=dtype, device=dev)
        self.cx_r_post = torch.zeros(self.n_cx_post, dtype=dtype, device=dev)
        self.cx_r_pen = torch.zeros(self.pen_global_i.numel(), dtype=dtype, device=dev)
        self.cx_mult = torch.ones(self.n_cx_edges, dtype=dtype, device=dev)
        self._cx_row_sum_buf = torch.zeros(self.n_cx_post, dtype=dtype, device=dev)
        self.cx_cue_weights = torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=dev)  # [vis, pol, wind]
        self.cx_sky_grad_weight = torch.zeros(1, dtype=dtype, device=dev)  # 4th cue: skylight UV/Green azimuth
        self.cx_dark_drift_ou = torch.zeros(1, dtype=dtype, device=dev)
        self.cx_bump_phase_est = torch.tensor([1.0, 0.0], dtype=dtype, device=dev)
        self.pfna_wind_vec_allo = torch.zeros(2, dtype=dtype, device=dev)
        self._cx_bump_seeded_t = torch.zeros((), dtype=torch.bool, device=dev)
        self._wind_ref_rad: float | None = None
        self._cx_seed: int = int(getattr(engine, "seed", 42)) + 404
        self.cx_rng = torch.Generator(device="cpu")
        self.cx_rng.manual_seed(self._cx_seed)
        self._q_cx_phase = q_ms(params["cx_dark_tau_phase_ms"])
        self._q_cx_ou = q_ms(params["cx_dark_drift_tau_ms"])
        self._q_cx_cue = q_ms(30.0)
        self._q_pfna_wind = q_ms(params["pfna_wind_tau_ms"])

        # 2. AL ALLN -> ALPN & ORN state
        self.al_r_pre = torch.zeros(self.n_al_pre, dtype=dtype, device=dev)
        self.al_r_post = torch.zeros(self.n_al_post, dtype=dtype, device=dev)
        self.al_r_pam = torch.zeros(self.pam_global_i.numel(), dtype=dtype, device=dev)
        self.al_r_ppl1 = torch.zeros(self.ppl1_global_i.numel(), dtype=dtype, device=dev)
        self.al_dishab_trace = torch.zeros(1, dtype=dtype, device=dev)
        self.al_mult = torch.ones(self.n_al_edges, dtype=dtype, device=dev)

        # 3. VNC SN_10ch / Premotor IN -> MN_6leg state
        self.vnc_r_pre = torch.zeros(self.n_vnc_pre, dtype=dtype, device=dev)
        self.vnc_r_pre_base = torch.zeros(self.n_vnc_pre, dtype=dtype, device=dev)
        self.vnc_ca_mn = torch.zeros(self.n_vnc_post, dtype=dtype, device=dev)
        self.vnc_mult = torch.ones(self.n_vnc_edges, dtype=dtype, device=dev)

        # 4. Fan-Shaped Body `FB_tang -> FC2` (inh) & `PFN/hDelta -> FC2` (exc) Goal-Heading Memory
        self.fbi_r_pre = torch.zeros(self.n_fbi_pre, dtype=dtype, device=dev)
        self.fbi_r_post = torch.zeros(self.n_fbi_post, dtype=dtype, device=dev)
        self.fbi_mult = torch.ones(self.n_fbi_edges, dtype=dtype, device=dev)
        self._fbi_row_sum_buf = torch.zeros(self.n_fbi_post, dtype=dtype, device=dev)

        self.fbe_r_pre = torch.zeros(self.n_fbe_pre, dtype=dtype, device=dev)
        self.fbe_r_post = torch.zeros(self.n_fbe_post, dtype=dtype, device=dev)
        self.fbe_mult = torch.ones(self.n_fbe_edges, dtype=dtype, device=dev)
        self._fbe_row_sum_buf = torch.zeros(self.n_fbe_post, dtype=dtype, device=dev)

        # 5. Mushroom Body `KC -> APL` `Dop2R`-gated associative LTD
        self.ka_r_pre = torch.zeros(self.n_ka_pre, dtype=dtype, device=dev)
        self.ka_mult = torch.ones(self.n_ka_edges, dtype=dtype, device=dev)

        # 6. VNC `aPKC`/`FoxP` operant motor self-learning (`DN -> VNC_IN/MN_6leg` + MN intrinsic `v_th`)
        #    with universal per-MN/per-post 2-stage 85 ms action-receipt reafference (`z_act` vs `z_wait`).
        self.enable_operant_vnc: bool = True
        self.foxp_knockout: bool = False
        self._q_op_elig = q_ms(params["op_tau_elig_ms"])
        self._q_reaff = q_ms(params["reaff_tau_ms"])
        self._q_reaff_elig = q_ms(params["reaff_elig_tau_ms"])
        self._q_babble = q_ms(params["explore_babble_tau_ms"])
        self.op_e_pre = torch.zeros(self.n_op_pre, dtype=dtype, device=dev)
        self.op_e_post = torch.zeros(self.n_op_post, dtype=dtype, device=dev)
        self.op_e_mn = torch.zeros(self.op_mn_global_i.numel(), dtype=dtype, device=dev)
        self.op_e_post_base = torch.zeros(self.n_op_post, dtype=dtype, device=dev)
        self.op_e_mn_base = torch.zeros(self.op_mn_global_i.numel(), dtype=dtype, device=dev)
        self.op_cmd_post = torch.zeros(self.n_op_post, dtype=dtype, device=dev)
        self.op_reaff_post = torch.zeros(self.n_op_post, dtype=dtype, device=dev)
        self.op_z_act = torch.zeros(self.n_op_edges, dtype=dtype, device=dev)
        self.op_cmd_mn = torch.zeros(self.op_mn_global_i.numel(), dtype=dtype, device=dev)
        self.op_reaff_mn = torch.zeros(self.op_mn_global_i.numel(), dtype=dtype, device=dev)
        self.op_mult = torch.ones(self.n_op_edges, dtype=dtype, device=dev)
        self.op_vth_offset = torch.zeros(self.op_mn_global_i.numel(), dtype=dtype, device=dev)
        self.op_mn_cons_tag = torch.zeros(self.op_mn_global_i.numel(), dtype=dtype, device=dev)
        self._last_op_valence: float = 0.0

        # 7. Site 3 (OPTIONAL, OFF by default; anatomically inferred hypothesis):
        #    `MBON/PFL/LAL/SMP/VES/CRE/IPS/SPS/GNG/CB/CL/VPN -> DN` with universal per-DN 85 ms action-receipt reafference,
        #    hemisphere AN_L/AN_R -> DAN corollary discharge, and optional endogenous exploratory babbling.
        self.enable_lal_dn_plasticity: bool = False
        self.enable_opponent_z_wait: bool = False
        self.enable_multihop_and_disinh_plasticity: bool = True
        self.enable_structural_brp_plasticity: bool = True
        self.exploration_babble_ns: float = 0.0
        self.lal_e_pre = torch.zeros(self.n_lal_pre, dtype=dtype, device=dev)
        self.lal_e_post = torch.zeros(self.n_lal_post, dtype=dtype, device=dev)
        self.lal_cmd_post = torch.zeros(self.n_lal_post, dtype=dtype, device=dev)
        self.lal_reaff_post = torch.zeros(self.n_lal_post, dtype=dtype, device=dev)
        self.lal_z_act = torch.zeros(self.n_lal_edges, dtype=dtype, device=dev)
        self.lal_babble_ou = torch.zeros(self.n_lal_post, dtype=dtype, device=dev)
        self.lal_mult = torch.ones(self.n_lal_edges, dtype=dtype, device=dev)
        self.an_reaff_lr = torch.zeros(2, dtype=dtype, device=dev)
        self._last_lal_valence: float = 0.0

        # v1.5.3: Multi-hop visuomotor relays, ipsi VNC_IN->MN composition & GABA/GluCla disinhibition
        self.lal_relay_e_pre = torch.zeros(self.n_lal_relay_pre, dtype=dtype, device=dev)
        self.lal_relay_mult = torch.ones(self.n_lal_relay_edges, dtype=dtype, device=dev)
        self._lal_relay_row_sum_buf = torch.zeros(self.n_lal_relay_post, dtype=dtype, device=dev)
        self.op_in_mn_mult = torch.ones(self.n_op_in_mn_edges, dtype=dtype, device=dev)
        self._op_in_mn_expand = torch.ones(self.n_vnc_edges, dtype=dtype, device=dev)
        self.op_inh_mn_mult = torch.ones(self.n_op_inh_mn_edges, dtype=dtype, device=dev)
        self._op_inh_mn_expand = torch.ones(self.n_vnc_edges, dtype=dtype, device=dev)
        self.lal_inh_e_pre = torch.zeros(self.n_lal_inh_pre, dtype=dtype, device=dev)
        self.lal_inh_mult = torch.ones(self.n_lal_inh_edges, dtype=dtype, device=dev)
        self.op_inh_e_pre = torch.zeros(self.n_op_inh_pre, dtype=dtype, device=dev)
        self.op_inh_mult = torch.ones(self.n_op_inh_edges, dtype=dtype, device=dev)

        # v1.5.3: Structural Bruchpilot (Brp) active-zone sprouting & consolidation buffers
        self.op_brp_labile = torch.zeros(self.n_op_edges, dtype=dtype, device=dev)
        self.op_brp_cons = torch.zeros(self.n_op_edges, dtype=dtype, device=dev)
        self.op_cons_tag = torch.zeros(self.n_op_edges, dtype=dtype, device=dev)
        self.lal_brp_labile = torch.zeros(self.n_lal_edges, dtype=dtype, device=dev)
        self.lal_brp_cons = torch.zeros(self.n_lal_edges, dtype=dtype, device=dev)
        self.lal_cons_tag = torch.zeros(self.n_lal_edges, dtype=dtype, device=dev)
        self._pre_brp_used = torch.zeros(int(engine.num_neurons), dtype=dtype, device=dev)

        # v1.5.3: Surprise-RPE causal EMAs (tau = 2500 ms) & 6-leg proprioceptive/tarsal microdomain state
        self._pam_ema_l_t = torch.zeros((), dtype=dtype, device=dev)
        self._pam_ema_r_t = torch.zeros((), dtype=dtype, device=dev)
        self._ppl1_ema_l_t = torch.zeros((), dtype=dtype, device=dev)
        self._ppl1_ema_r_t = torch.zeros((), dtype=dtype, device=dev)
        self._dan_ema_ready_t = torch.zeros((), dtype=dtype, device=dev)
        self._dan_warmup_rem_t = torch.full((), 300.0, dtype=dtype, device=dev)
        self._last_r_val_l_t = torch.zeros((), dtype=dtype, device=dev)
        self._last_r_val_r_t = torch.zeros((), dtype=dtype, device=dev)
        self._last_arousal_gain_t = torch.ones((), dtype=dtype, device=dev)
        self._leg_move_reaff_6 = torch.zeros(6, dtype=dtype, device=dev)
        self._leg_hold_reaff_6 = torch.zeros(6, dtype=dtype, device=dev)
        self._leg_contact_ema_6 = torch.zeros(6, dtype=dtype, device=dev)
        self._leg_contact_base_6 = torch.zeros(6, dtype=dtype, device=dev)
        self._leg_tarsal_sw_6 = torch.zeros(6, dtype=dtype, device=dev)
        self._leg_tarsal_bt_6 = torch.zeros(6, dtype=dtype, device=dev)
        self._leg_r_val_6 = torch.zeros(6, dtype=dtype, device=dev)
        self._is_r_leg_6 = torch.tensor(_LEG_IS_RIGHT, dtype=torch.bool, device=dev)
        self._q_dan_ema = math.exp(-self.dt_ms / max(10.0, float(params["dan_ema_tau_ms"])))
        self._q_post_base = math.exp(-self.dt_ms / 4000.0)
        self._q_leg_move = math.exp(-self.dt_ms / 65.0)
        self._q_leg_tarsal = math.exp(-self.dt_ms / 140.0)

        # Home-vector allocentric path-integration trace across `hDeltaB` / `FC2` columns
        self.home_vec_xy = torch.zeros(2, dtype=dtype, device=dev)
        # Live filtered firing rates (Hz) for `[PFL3_L, PFL3_R, PFL2]` and sucrose homing `[memory, active]`
        self.pfl_rates_3 = torch.zeros(3, dtype=dtype, device=dev)
        self.pi_food_state = torch.zeros(2, dtype=dtype, device=dev)
        self._zero_scalar = torch.zeros((), dtype=dtype, device=dev)
        self._one_scalar = torch.ones((), dtype=dtype, device=dev)

        self._last_cx_gate: float = float(params["cx_gate_base"])
        self._last_cx_gate_t: torch.Tensor | None = torch.full((), float(params["cx_gate_base"]), dtype=dtype, device=dev)
        self._last_fb_valence: float = 0.0
        self._last_fb_valence_t: torch.Tensor = torch.zeros((), dtype=dtype, device=dev)
        self._last_op_valence_t: torch.Tensor = self._last_fb_valence_t
        self._last_lal_valence_t: torch.Tensor = self._last_fb_valence_t
        self._last_metrics: dict[str, float] = {}

        # Coalesced single-scatter buffer across all disjoint Pan-CNS CSR positions
        _pan_pos_parts: list[torch.Tensor] = []
        _pan_slices: dict[str, tuple[int, int]] = {}
        _off = 0
        for _name, _cnt, _pos in (
            ("cx", self.n_cx_edges, self.cx_csr_pos),
            ("al", self.n_al_edges, self.al_csr_pos),
            ("vnc", self.n_vnc_edges, self.vnc_csr_pos),
            ("fbi", self.n_fbi_edges, self.fbi_csr_pos),
            ("fbe", self.n_fbe_edges, self.fbe_csr_pos),
            ("ka", self.n_ka_edges, self.ka_csr_pos),
            ("op", self.n_op_edges, self.op_csr_pos),
            ("lal", self.n_lal_edges, self.lal_csr_pos),
            ("lal_relay", self.n_lal_relay_edges, self.lal_relay_csr_pos),
            ("lal_inh", self.n_lal_inh_edges, self.lal_inh_csr_pos),
            ("op_inh", self.n_op_inh_edges, self.op_inh_csr_pos),
        ):
            if _cnt > 0:
                _pan_pos_parts.append(_pos)
                _pan_slices[_name] = (_off, _off + _cnt)
                _off += _cnt
            else:
                _pan_slices[_name] = (_off, _off)
        self._all_pan_csr_pos: torch.Tensor = torch.cat(_pan_pos_parts, dim=0) if _pan_pos_parts else torch.zeros(0, dtype=torch.long, device=dev)
        self._all_pan_w_buf: torch.Tensor = torch.zeros(_off, dtype=dtype, device=dev)
        self._pan_w_slices: dict[str, tuple[int, int]] = _pan_slices

        # Win32-safe dual CUDA Graph state (no mid-step .cpu().tolist() sync; GPU RNG for babble!)
        self.use_cuda_graph: bool = dev.type == "cuda"
        self._cg_step_map: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self._cg_w_ptrs: tuple[int, ...] = ()
        self._cg_failed: bool = False
        self._cg_scalars: torch.Tensor = torch.zeros(28, dtype=dtype, device=dev)
        self._cg_scalars_cpu: torch.Tensor = torch.zeros(28, dtype=dtype, pin_memory=(dev.type == "cuda"))
        self._cg_sky_t: torch.Tensor = torch.zeros((), dtype=dtype, device=dev)
        self._cg_tarsal_sw_6: torch.Tensor = torch.zeros(6, dtype=dtype, device=dev)
        self._cg_tarsal_bt_6: torch.Tensor = torch.zeros(6, dtype=dtype, device=dev)
        self._cg_babble_z: torch.Tensor = torch.zeros(max(1, self.n_lal_post), dtype=dtype, device=dev)
        if dev.type == "cuda":
            self._cg_babble_rng: torch.Generator | None = torch.Generator(device=dev)
            self._cg_babble_rng.manual_seed(self._cx_seed + 1)
        else:
            self._cg_babble_rng = None
        self._cg_ka_da: torch.Tensor = torch.zeros(max(1, self.n_kc_table), dtype=dtype, device=dev)
        self._cg_has_ka_da: bool = False
        self._refresh_metrics(updated=False)

    def _discover_circuits(self, engine: Any) -> None:
        t = engine.tables_np
        n = int(engine.num_neurons)
        dev = self.device

        cts: list[str] = engine.cell_types
        fws: list[str] = getattr(engine, "_flywire_types", [""] * n)
        scs: list[str] = engine.superclasses

        indptr = np.asarray(t["w_tri_indptr"], dtype=np.int64)
        indices = np.asarray(t["w_tri_indices"], dtype=np.int64)
        nnz = len(indices)

        if nnz > 0:
            row_counts = np.diff(indptr)
            rows = np.repeat(np.arange(3 * n, dtype=np.int64), row_counts)
            nt_block = rows // n
            post_idx = rows % n
            pre_idx = indices % n
        else:
            nt_block = np.zeros(0, dtype=np.int64)
            post_idx = np.zeros(0, dtype=np.int64)
            pre_idx = np.zeros(0, dtype=np.int64)

        occupied = np.zeros(nnz, dtype=bool)
        if "km_csr_pos" in t and len(t["km_csr_pos"]) > 0:
            km_pos = np.asarray(t["km_csr_pos"], dtype=np.int64)
            occupied[km_pos[(km_pos >= 0) & (km_pos < nnz)]] = True

        w_vals = engine.w_tri_gpu.values()

        # --- Circuit 1: CX ER -> EPG (Rdl GABA_A, block 1; strictly EXCLUDES ER5 sleep homeostat & ExR!) ---
        er_mask = np.array(
            [bool(_ER_COMPASS_RE.match(ct) or _ER_COMPASS_RE.match(fw)) for ct, fw in zip(cts, fws)],
            dtype=bool,
        )
        epg_global = (
            engine._epg_idx_t.detach().cpu().numpy().astype(np.int64, copy=False)
            if hasattr(engine, "_epg_idx_t")
            else np.asarray(t.get("idx_EPG", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        )
        epg_mask = np.zeros(n, dtype=bool)
        if len(epg_global) > 0:
            epg_mask[epg_global] = True

        cx_pos_np = np.where((~occupied) & (nt_block == 1) & er_mask[pre_idx] & epg_mask[post_idx])[0]
        occupied[cx_pos_np] = True
        self.cx_csr_pos, self.cx_pre_global, self.cx_post_global, self.cx_edge_pre, self.cx_edge_post = _build_compact_edge_table(
            cx_pos_np, pre_idx[cx_pos_np], post_idx[cx_pos_np], dev
        )
        self.n_cx_edges = int(self.cx_csr_pos.numel())
        self.n_cx_pre = int(self.cx_pre_global.numel())
        self.n_cx_post = int(self.cx_post_global.numel())
        self.cx_orig_w = w_vals.index_select(0, self.cx_csr_pos).detach().clone().clamp_min_(0.0) if self.n_cx_edges else torch.zeros(0, dtype=torch.float32, device=dev)

        # Modality classification of Circuit 1 edges: 0=visual (ER2/ER4d/ER3*), 1=pol (ER4m), 2=wind (ER1), 3=rec (ER6)
        def _er_cue_class(g_idx: int) -> int:
            tag = (cts[g_idx] or fws[g_idx]).upper()
            if tag.startswith("ER4M"):
                return 1
            if tag.startswith("ER1"):
                return 2
            if tag.startswith("ER6"):
                return 3
            return 0

        if self.n_cx_edges > 0:
            cue_ids_np = np.array([_er_cue_class(int(g)) for g in pre_idx[cx_pos_np]], dtype=np.int64)
            p_cx = self.params
            scale_k = float(p_cx["cx_k_ltd_s"]) / 3.20
            lut_k = np.array(
                [
                    float(p_cx["cx_k_ltd_vis"]) * scale_k,
                    float(p_cx["cx_k_ltd_pol"]) * scale_k,
                    float(p_cx["cx_k_ltd_wind"]) * scale_k,
                    float(p_cx["cx_k_ltd_rec"]) * scale_k,
                ],
                dtype=np.float32,
            )
            self.cx_edge_cue_id = torch.from_numpy(cue_ids_np).to(device=dev, dtype=torch.long)
            self.cx_edge_k_ltd = torch.from_numpy(lut_k[cue_ids_np]).to(device=dev, dtype=torch.float32)
        else:
            self.cx_edge_cue_id = torch.zeros(0, dtype=torch.long, device=dev)
            self.cx_edge_k_ltd = torch.zeros(0, dtype=torch.float32, device=dev)

        self.cx_row_base_sum = torch.zeros(self.n_cx_post, dtype=torch.float32, device=dev)
        self.cx_row_can_norm = torch.zeros(self.n_cx_post, dtype=torch.bool, device=dev)
        if self.n_cx_edges > 0:
            self.cx_row_base_sum.index_add_(0, self.cx_edge_post, self.cx_orig_w)
            row_deg = torch.zeros(self.n_cx_post, dtype=torch.int64, device=dev)
            row_deg.index_add_(0, self.cx_edge_post, torch.ones(self.n_cx_edges, dtype=torch.int64, device=dev))
            self.cx_row_can_norm.copy_((row_deg >= 2) & (self.cx_row_base_sum > 1e-8))

        self.pen_global_i = torch.from_numpy(np.asarray(t.get("idx_PEN", np.zeros(0, dtype=np.int64)), dtype=np.int64)).to(device=dev, dtype=torch.long)
        pen_np = np.asarray(t.get("idx_PEN", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        sds_all: list[str] = getattr(engine, "sides", ["L"] * n)
        pen_a_l_np = np.array([g for g in pen_np if cts[int(g)].startswith("PEN_a") and sds_all[int(g)] != "R"], dtype=np.int64)
        pen_a_r_np = np.array([g for g in pen_np if cts[int(g)].startswith("PEN_a") and sds_all[int(g)] == "R"], dtype=np.int64)
        if len(pen_a_l_np) == 0 and len(pen_np) > 0:
            pen_a_l_np = np.array([g for g in pen_np if sds_all[int(g)] != "R"], dtype=np.int64)
        if len(pen_a_r_np) == 0 and len(pen_np) > 0:
            pen_a_r_np = np.array([g for g in pen_np if sds_all[int(g)] == "R"], dtype=np.int64)
        self.pen_a_l = torch.from_numpy(pen_a_l_np).to(device=dev, dtype=torch.long)
        self.pen_a_r = torch.from_numpy(pen_a_r_np).to(device=dev, dtype=torch.long)
        pen_glob_map = {int(g): idx for idx, g in enumerate(pen_np.tolist())}
        self._pen_a_l_loc = torch.tensor([pen_glob_map[int(g)] for g in pen_a_l_np if int(g) in pen_glob_map], dtype=torch.long, device=dev)
        self._pen_a_r_loc = torch.tensor([pen_glob_map[int(g)] for g in pen_a_r_np if int(g) in pen_glob_map], dtype=torch.long, device=dev)

        # EPG compass geometry & modality-specific ring-neuron populations (ER1 wind, ER4m pol, ER2/ER4d vis)
        if hasattr(engine, "_epg_idx_t") and engine._epg_idx_t.numel() > 0:
            self.epg_global_i = engine._epg_idx_t.to(device=dev, dtype=torch.long)
            self.epg_cos = engine._epg_cos_t.to(device=dev, dtype=torch.float32)
            self.epg_sin = engine._epg_sin_t.to(device=dev, dtype=torch.float32)
        else:
            self.epg_global_i = torch.from_numpy(epg_global).to(device=dev, dtype=torch.long)
            epg_ang = np.linspace(-math.pi, math.pi, max(1, len(epg_global)), endpoint=False, dtype=np.float32)[: len(epg_global)]
            self.epg_cos = torch.from_numpy(np.cos(epg_ang)).to(device=dev, dtype=torch.float32)
            self.epg_sin = torch.from_numpy(np.sin(epg_ang)).to(device=dev, dtype=torch.float32)

        # Derive ER azimuthal tuning strictly from real EM connectivity:
        #   1) MeTu retinotopic coordinates -> TuBu -> ER weighted circular mean
        #   2) Fallback when TuBu inputs are absent (e.g., ER1 airflow or reduced presets):
        #      ER -> EPG target compass-wedge angular centroid (NEVER bodyId index linspace!).
        pos_um = np.asarray(t["pos_um"], dtype=np.float32) if "pos_um" in t else np.zeros((n, 3), dtype=np.float32)
        epg_cos_np = self.epg_cos.detach().cpu().numpy().astype(np.float64, copy=False)
        epg_sin_np = self.epg_sin.detach().cpu().numpy().astype(np.float64, copy=False)
        epg_glob_np = self.epg_global_i.detach().cpu().numpy().astype(np.int64, copy=False)
        epg_ang_by_global: dict[int, tuple[float, float]] = {
            int(g): (float(c), float(s)) for g, c, s in zip(epg_glob_np.tolist(), epg_cos_np.tolist(), epg_sin_np.tolist())
        }

        metu_idx_np = np.array([i for i, ct in enumerate(cts) if ct.startswith("MeTu")], dtype=np.int64)
        tubu_idx_np = np.array([i for i, ct in enumerate(cts) if ct.startswith("TuBu")], dtype=np.int64)
        w_tri_data_np = np.asarray(t.get("w_tri_data", np.zeros(0, dtype=np.float32)), dtype=np.float64)

        metu_cs: dict[int, tuple[float, float]] = {}
        if len(metu_idx_np) > 0:
            metu_x = pos_um[metu_idx_np, 0].astype(np.float64)
            for side_flag, az_lo, az_hi in ((False, -math.pi, 0.0), (True, 0.0, math.pi)):
                sm = np.array([sds_all[int(g)] == "R" for g in metu_idx_np], dtype=bool)
                sel = sm if side_flag else ~sm
                if not np.any(sel):
                    continue
                xs = metu_x[sel]
                x_lo, x_hi = float(xs.min()), float(xs.max())
                span = max(x_hi - x_lo, 1e-6)
                # MaleCNS posterior view: left optic lobe spans high X (outer left = max X), right spans low X (outer right = min X).
                frac = (x_hi - xs) / span if not side_flag else (xs - x_lo) / span
                az = az_lo + frac * (az_hi - az_lo)
                for g_m, a_m in zip(metu_idx_np[sel].tolist(), az.tolist()):
                    metu_cs[int(g_m)] = (math.cos(a_m), math.sin(a_m))

        tubu_set = set(int(g) for g in tubu_idx_np.tolist())
        tubu_accum: dict[int, list[float]] = {}
        er_from_tubu: dict[int, list[float]] = {}
        er_from_epg: dict[int, list[float]] = {}
        er_all_set = {i for i, ct in enumerate(cts) if ct.upper().startswith(("ER1", "ER2", "ER3", "ER4", "ER6"))}

        if len(w_tri_data_np) > 0 and len(pre_idx) == len(w_tri_data_np):
            # Pass 1: MeTu -> TuBu retinotopic inheritance
            if metu_cs and tubu_set:
                for p_i, q_i, w_v in zip(pre_idx.tolist(), post_idx.tolist(), w_tri_data_np.tolist()):
                    if w_v > 0.0 and q_i in tubu_set and p_i in metu_cs:
                        mc, ms = metu_cs[p_i]
                        acc = tubu_accum.get(q_i)
                        if acc is None:
                            tubu_accum[q_i] = [w_v * mc, w_v * ms]
                        else:
                            acc[0] += w_v * mc
                            acc[1] += w_v * ms
            tubu_cs: dict[int, tuple[float, float]] = {}
            for tb_i, (sx, sy) in tubu_accum.items():
                nm = math.hypot(sx, sy)
                if nm > 1e-8:
                    tubu_cs[tb_i] = (sx / nm, sy / nm)

            # Pass 2: TuBu -> ER presynaptic inheritance & ER -> EPG postsynaptic fallback
            for p_i, q_i, w_v in zip(pre_idx.tolist(), post_idx.tolist(), w_tri_data_np.tolist()):
                if w_v <= 0.0:
                    continue
                if q_i in er_all_set and p_i in tubu_cs:
                    tc, ts = tubu_cs[p_i]
                    acc_t = er_from_tubu.get(q_i)
                    if acc_t is None:
                        er_from_tubu[q_i] = [w_v * tc, w_v * ts]
                    else:
                        acc_t[0] += w_v * tc
                        acc_t[1] += w_v * ts
                if p_i in er_all_set and q_i in epg_ang_by_global:
                    ec_v, es_v = epg_ang_by_global[q_i]
                    acc_e = er_from_epg.get(p_i)
                    if acc_e is None:
                        er_from_epg[p_i] = [w_v * ec_v, w_v * es_v]
                    else:
                        acc_e[0] += w_v * ec_v
                        acc_e[1] += w_v * es_v

        def _er_pop_with_angles(prefix_tuple: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
            idx_np = np.array(
                [i for i, ct in enumerate(cts) if ct.upper().startswith(prefix_tuple)],
                dtype=np.int64,
            )
            if len(idx_np) == 0:
                return torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, dtype=torch.float32, device=dev)
            ang_np = np.zeros(len(idx_np), dtype=np.float32)
            for k_i, g_i in enumerate(idx_np.tolist()):
                acc_t = er_from_tubu.get(int(g_i))
                if acc_t is not None and math.hypot(acc_t[0], acc_t[1]) > 1e-8:
                    ang_np[k_i] = float(math.atan2(acc_t[1], acc_t[0]))
                    continue
                acc_e = er_from_epg.get(int(g_i))
                if acc_e is not None and math.hypot(acc_e[0], acc_e[1]) > 1e-8:
                    ang_np[k_i] = float(math.atan2(acc_e[1], acc_e[0]))
            return (
                torch.from_numpy(idx_np).to(device=dev, dtype=torch.long),
                torch.from_numpy(ang_np).to(device=dev, dtype=torch.float32),
            )

        self.er1_global_i, self.er1_pref_rad = _er_pop_with_angles(("ER1",))
        self.er4m_global_i, self.er4m_pref_rad = _er_pop_with_angles(("ER4M",))
        self.er_vis_global_i, self.er_vis_pref_rad = _er_pop_with_angles(("ER2", "ER4D"))
        self.er_sky_global_i, self.er_sky_pref_rad = _er_pop_with_angles(("ER2", "ER3W"))
        if self.er_sky_global_i.numel() == 0:
            self.er_sky_global_i, self.er_sky_pref_rad = _er_pop_with_angles(("ER2", "ER3"))
        self.er2_global_i = torch.from_numpy(np.array([i for i, ct in enumerate(cts) if ct.upper().startswith("ER2")], dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.er3_global_i = torch.from_numpy(np.array([i for i, ct in enumerate(cts) if ct.upper().startswith("ER3")], dtype=np.int64)).to(device=dev, dtype=torch.long)

        # --- Circuit 2: AL ALLN -> ALPN & ORN ---
        alln_mask = np.array([bool(_ALLN_TYPE_RE.match(ct) or _ALLN_TYPE_RE.match(fw)) for ct, fw in zip(cts, fws)], dtype=bool)
        alpn_mask = np.array([(sc != "visual_projection") and bool(_ALPN_TYPE_RE.match(ct) or _ALPN_TYPE_RE.match(fw)) for ct, fw, sc in zip(cts, fws, scs)], dtype=bool)
        orn_np = np.asarray(t.get("idx_ORN", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        orn_mask = np.zeros(n, dtype=bool)
        if len(orn_np) > 0:
            orn_mask[orn_np] = True
        al_pos_np = np.where((~occupied) & (nt_block >= 1) & alln_mask[pre_idx] & (alpn_mask | orn_mask)[post_idx])[0]
        occupied[al_pos_np] = True
        self.n_al_to_pn_edges = int(np.sum(alpn_mask[post_idx[al_pos_np]])) if len(al_pos_np) else 0
        self.n_al_to_orn_edges = int(np.sum(orn_mask[post_idx[al_pos_np]])) if len(al_pos_np) else 0
        self.al_csr_pos, self.al_pre_global, self.al_post_global, self.al_edge_pre, self.al_edge_post = _build_compact_edge_table(
            al_pos_np, pre_idx[al_pos_np], post_idx[al_pos_np], dev
        )
        self.n_al_edges = int(self.al_csr_pos.numel())
        self.n_al_pre = int(self.al_pre_global.numel())
        self.n_al_post = int(self.al_post_global.numel())
        self.al_orig_w = w_vals.index_select(0, self.al_csr_pos).detach().clone().clamp_min_(0.0) if self.n_al_edges else torch.zeros(0, dtype=torch.float32, device=dev)

        self.pam_global_i = torch.from_numpy(np.asarray(t.get("idx_PAM", np.zeros(0, dtype=np.int64)), dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.ppl1_global_i = torch.from_numpy(np.asarray(t.get("idx_PPL1", np.zeros(0, dtype=np.int64)), dtype=np.int64)).to(device=dev, dtype=torch.long)

        # --- Circuit 3: VNC SN_10ch / Premotor IN -> MN_6leg ---
        mn_np = np.asarray(t.get("idx_MN_6leg", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        sn_np = np.asarray(t.get("idx_SN_10ch", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        mn_mask = np.zeros(n, dtype=bool)
        sn_mask = np.zeros(n, dtype=bool)
        if len(mn_np) > 0:
            mn_mask[mn_np] = True
        if len(sn_np) > 0:
            sn_mask[sn_np] = True
        vnc_in_mask = np.array([(sc == "vnc_intrinsic") or (sc in ("", "vnc_tbc") and ct.startswith("IN")) for ct, sc in zip(cts, scs)], dtype=bool)
        # Include nt_block == 0 (ACh exc), nt_block == 1 (GABA_A inh), and nt_block == 2 (GluCla inh)!
        vnc_pos_np = np.where((~occupied) & ((nt_block == 0) | (nt_block == 1) | (nt_block == 2)) & (sn_mask | vnc_in_mask)[pre_idx] & mn_mask[post_idx])[0]
        occupied[vnc_pos_np] = True
        self.vnc_csr_pos, self.vnc_pre_global, self.vnc_post_global, self.vnc_edge_pre, self.vnc_edge_post = _build_compact_edge_table(
            vnc_pos_np, pre_idx[vnc_pos_np], post_idx[vnc_pos_np], dev
        )
        self.n_vnc_edges = int(self.vnc_csr_pos.numel())
        self.n_vnc_pre = int(self.vnc_pre_global.numel())
        self.n_vnc_post = int(self.vnc_post_global.numel())
        self.vnc_orig_w = w_vals.index_select(0, self.vnc_csr_pos).detach().clone().clamp_min_(0.0) if self.n_vnc_edges else torch.zeros(0, dtype=torch.float32, device=dev)

        if self.n_vnc_edges > 0:
            vnc_is_exc_np = nt_block[vnc_pos_np] == 0
            self.vnc_edge_is_exc = torch.from_numpy(vnc_is_exc_np).to(device=dev, dtype=torch.bool)
            self.vnc_edge_sign = torch.from_numpy(np.where(vnc_is_exc_np, 1.0, -1.0).astype(np.float32)).to(device=dev)
            self.n_vnc_exc_edges = int(np.sum(vnc_is_exc_np))
            self.n_vnc_inh_edges = int(self.n_vnc_edges - self.n_vnc_exc_edges)
            self.n_vnc_sn_edges = int(np.sum(sn_mask[pre_idx[vnc_pos_np]]))
        else:
            self.vnc_edge_is_exc = torch.zeros(0, dtype=torch.bool, device=dev)
            self.vnc_edge_sign = torch.zeros(0, dtype=torch.float32, device=dev)
            self.n_vnc_exc_edges = 0
            self.n_vnc_inh_edges = 0
            self.n_vnc_sn_edges = 0

        if self.n_vnc_post > 0:
            post_glob_np = self.vnc_post_global.detach().cpu().numpy()
            mn_tier_all = t.get("mn_tier_id", None)
            p = self.params
            tgt = np.zeros(self.n_vnc_post, dtype=np.float32)
            max_safe = np.full(self.n_vnc_post, p["vnc_max_safe_inter_hz"], dtype=np.float32)
            if mn_tier_all is not None:
                tiers = mn_tier_all[post_glob_np]
                tgt[tiers == 0] = p["vnc_target_slow_hz"]
                tgt[tiers == 1] = p["vnc_target_inter_hz"]
                tgt[tiers == 2] = p["vnc_target_fast_hz"]
                max_safe[tiers == 0] = p["vnc_max_safe_slow_hz"]
                max_safe[tiers == 1] = p["vnc_max_safe_inter_hz"]
                max_safe[tiers == 2] = p["vnc_max_safe_fast_hz"]
            self.vnc_mn_target_hz = torch.from_numpy(tgt).to(device=dev, dtype=torch.float32)
            self.vnc_mn_max_safe_hz = torch.from_numpy(max_safe).to(device=dev, dtype=torch.float32)
        else:
            self.vnc_mn_target_hz = torch.zeros(0, dtype=torch.float32, device=dev)
            self.vnc_mn_max_safe_hz = torch.zeros(0, dtype=torch.float32, device=dev)

        # --- Circuit 4: Fan-Shaped Body `FB_tang -> FC2` (inh) & `PFN/hDelta -> FC2` (exc) Goal-Heading Memory ---
        fc2_np = np.asarray(t.get("idx_FC2", engine.resolve_indices("FC2")), dtype=np.int64)
        fc2_mask = np.zeros(n, dtype=bool)
        if len(fc2_np) > 0:
            fc2_mask[fc2_np] = True
        fb_tang_mask = np.array([bool(_FB_TANG_RE.match(ct) or _FB_TANG_RE.match(fw)) for ct, fw in zip(cts, fws)], dtype=bool)
        fb_col_mask = np.array([bool(_FB_COL_PRE_RE.match(ct) or _FB_COL_PRE_RE.match(fw)) for ct, fw in zip(cts, fws)], dtype=bool)

        fbi_pos_np = np.where((~occupied) & (nt_block >= 1) & fb_tang_mask[pre_idx] & fc2_mask[post_idx])[0]
        occupied[fbi_pos_np] = True
        self.fbi_csr_pos, self.fbi_pre_global, self.fbi_post_global, self.fbi_edge_pre, self.fbi_edge_post = _build_compact_edge_table(
            fbi_pos_np, pre_idx[fbi_pos_np], post_idx[fbi_pos_np], dev
        )
        self.n_fbi_edges = int(self.fbi_csr_pos.numel())
        self.n_fbi_pre = int(self.fbi_pre_global.numel())
        self.n_fbi_post = int(self.fbi_post_global.numel())
        self.fbi_orig_w = w_vals.index_select(0, self.fbi_csr_pos).detach().clone().clamp_min_(0.0) if self.n_fbi_edges else torch.zeros(0, dtype=torch.float32, device=dev)
        self.fbi_row_base_sum = torch.zeros(self.n_fbi_post, dtype=torch.float32, device=dev)
        self.fbi_row_can_norm = torch.zeros(self.n_fbi_post, dtype=torch.bool, device=dev)
        if self.n_fbi_edges > 0:
            self.fbi_row_base_sum.index_add_(0, self.fbi_edge_post, self.fbi_orig_w)
            rdeg = torch.zeros(self.n_fbi_post, dtype=torch.int64, device=dev)
            rdeg.index_add_(0, self.fbi_edge_post, torch.ones(self.n_fbi_edges, dtype=torch.int64, device=dev))
            self.fbi_row_can_norm.copy_((rdeg >= 2) & (self.fbi_row_base_sum > 1e-8))

        fbe_pos_np = np.where((~occupied) & (nt_block == 0) & fb_col_mask[pre_idx] & fc2_mask[post_idx])[0]
        occupied[fbe_pos_np] = True
        self.fbe_csr_pos, self.fbe_pre_global, self.fbe_post_global, self.fbe_edge_pre, self.fbe_edge_post = _build_compact_edge_table(
            fbe_pos_np, pre_idx[fbe_pos_np], post_idx[fbe_pos_np], dev
        )
        self.n_fbe_edges = int(self.fbe_csr_pos.numel())
        self.n_fbe_pre = int(self.fbe_pre_global.numel())
        self.n_fbe_post = int(self.fbe_post_global.numel())
        self.fbe_orig_w = w_vals.index_select(0, self.fbe_csr_pos).detach().clone().clamp_min_(0.0) if self.n_fbe_edges else torch.zeros(0, dtype=torch.float32, device=dev)
        self.fbe_row_base_sum = torch.zeros(self.n_fbe_post, dtype=torch.float32, device=dev)
        self.fbe_row_can_norm = torch.zeros(self.n_fbe_post, dtype=torch.bool, device=dev)
        if self.n_fbe_edges > 0:
            self.fbe_row_base_sum.index_add_(0, self.fbe_edge_post, self.fbe_orig_w)
            rdeg_e = torch.zeros(self.n_fbe_post, dtype=torch.int64, device=dev)
            rdeg_e.index_add_(0, self.fbe_edge_post, torch.ones(self.n_fbe_edges, dtype=torch.int64, device=dev))
            self.fbe_row_can_norm.copy_((rdeg_e >= 2) & (self.fbe_row_base_sum > 1e-8))

        # Anatomical azimuth angles for FC2 (`C1..C9`) & hDeltaB (`C1..C12`) columns parsed directly
        # from MaleCNS `_C1.._C12` instance tags (fixes 97.5% bilateral soma-pos_x cancellation!)
        inst_list: list[str] = getattr(engine, "_instances", [""] * n)

        def _extract_fb_column_angles(idx_arr: np.ndarray, default_n_cols: int) -> tuple[np.ndarray, np.ndarray]:
            if len(idx_arr) == 0:
                return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
            col_ids = np.array(
                [
                    int(m.group(1)) if (m := _FB_COL_TAG_RE.search(str(inst_list[int(g)]))) else -1
                    for g in idx_arr
                ],
                dtype=np.int64,
            )
            pos_x = t["pos_um"][idx_arr, 0] if "pos_um" in t else np.arange(len(idx_arr), dtype=np.float32)
            order_x = np.argsort(pos_x)
            fallback_ang = np.empty(len(idx_arr), dtype=np.float32)
            fallback_ang[order_x] = np.linspace(-math.pi, math.pi, len(idx_arr), endpoint=False, dtype=np.float32)
            if np.any(col_ids >= 1):
                n_cols = max(default_n_cols, int(col_ids.max()))
                col_ang = (-math.pi + (2.0 * math.pi * (col_ids - 1)) / float(n_cols)).astype(np.float32)
                angles = np.where(col_ids >= 1, col_ang, fallback_ang).astype(np.float32)
            else:
                angles = fallback_ang
            return angles, col_ids

        if len(fc2_np) > 0:
            fc2_angles, fc2_cols = _extract_fb_column_angles(fc2_np, 9)
            self.fc2_col_ids_np = fc2_cols
            self.fc2_angles_np = fc2_angles
            self.fc2_global_i = torch.from_numpy(fc2_np).to(device=dev, dtype=torch.long)
            self.fc2_cos = torch.from_numpy(np.cos(fc2_angles)).to(device=dev, dtype=torch.float32)
            self.fc2_sin = torch.from_numpy(np.sin(fc2_angles)).to(device=dev, dtype=torch.float32)
        else:
            self.fc2_col_ids_np = np.zeros(0, dtype=np.int64)
            self.fc2_angles_np = np.zeros(0, dtype=np.float32)
            self.fc2_global_i = torch.zeros(0, dtype=torch.long, device=dev)
            self.fc2_cos = torch.zeros(0, dtype=torch.float32, device=dev)
            self.fc2_sin = torch.zeros(0, dtype=torch.float32, device=dev)

        hdb_np = np.asarray(engine.resolve_indices("hDeltaB"), dtype=np.int64)
        if len(hdb_np) > 0:
            hdb_angles, hdb_cols = _extract_fb_column_angles(hdb_np, 12)
            self.hdeltab_col_ids_np = hdb_cols
            self.hdeltab_angles_np = hdb_angles
            self.hdeltab_global_i = torch.from_numpy(hdb_np).to(device=dev, dtype=torch.long)
            self.hdeltab_cos = torch.from_numpy(np.cos(hdb_angles)).to(device=dev, dtype=torch.float32)
            self.hdeltab_sin = torch.from_numpy(np.sin(hdb_angles)).to(device=dev, dtype=torch.float32)
            if np.any(hdb_cols >= 1):
                u_cols, u_cnts = np.unique(hdb_cols, return_counts=True)
                cnt_map = dict(zip(u_cols.tolist(), u_cnts.tolist()))
                w_col = np.array([1.0 / float(cnt_map[int(c)]) for c in hdb_cols], dtype=np.float32)
            else:
                w_col = np.ones(len(hdb_np), dtype=np.float32)
            self.hdeltab_col_w = torch.from_numpy(w_col).to(device=dev, dtype=torch.float32)
        else:
            self.hdeltab_col_ids_np = np.zeros(0, dtype=np.int64)
            self.hdeltab_angles_np = np.zeros(0, dtype=np.float32)
            self.hdeltab_global_i = torch.zeros(0, dtype=torch.long, device=dev)
            self.hdeltab_cos = torch.zeros(0, dtype=torch.float32, device=dev)
            self.hdeltab_sin = torch.zeros(0, dtype=torch.float32, device=dev)
            self.hdeltab_col_w = torch.zeros(0, dtype=torch.float32, device=dev)

        # Translational velocity basis populations `PFNd_L/R`, `PFNv_L/R` & Airflow vector `PFNa_L/R -> hDeltaC -> FC2`
        pfnd_l_np = np.asarray(engine.resolve_indices("PFNd", side="left"), dtype=np.int64)
        pfnd_r_np = np.asarray(engine.resolve_indices("PFNd", side="right"), dtype=np.int64)
        pfnv_l_np = np.asarray(engine.resolve_indices("PFNv", side="left"), dtype=np.int64)
        pfnv_r_np = np.asarray(engine.resolve_indices("PFNv", side="right"), dtype=np.int64)
        self.pfnd_l = torch.from_numpy(pfnd_l_np).to(device=dev, dtype=torch.long)
        self.pfnd_r = torch.from_numpy(pfnd_r_np).to(device=dev, dtype=torch.long)
        self.pfnv_l = torch.from_numpy(pfnv_l_np).to(device=dev, dtype=torch.long)
        self.pfnv_r = torch.from_numpy(pfnv_r_np).to(device=dev, dtype=torch.long)
        self.pfna_l = torch.from_numpy(np.asarray(engine.resolve_indices("PFNa", side="left"), dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.pfna_r = torch.from_numpy(np.asarray(engine.resolve_indices("PFNa", side="right"), dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.lnoa_l = torch.from_numpy(np.asarray(engine.resolve_indices("LNOa", side="left"), dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.lnoa_r = torch.from_numpy(np.asarray(engine.resolve_indices("LNOa", side="right"), dtype=np.int64)).to(device=dev, dtype=torch.long)

        def _extract_pb_angles(idx_arr: np.ndarray) -> np.ndarray:
            if len(idx_arr) == 0:
                return np.zeros(0, dtype=np.float32)
            out_ang = np.empty(len(idx_arr), dtype=np.float32)
            for k_i, g_i in enumerate(idx_arr):
                m_pb = _PB_GLOM_RE.search(str(inst_list[int(g_i)]))
                w_id = _EPG_WEDGE_ORDER.get(m_pb.group(1), k_i % 16) if m_pb else (k_i % 16)
                out_ang[k_i] = float(-math.pi + (2.0 * math.pi * w_id) / 16.0)
            return out_ang

        # Precompute GPU PB & wedge-balanced shifted 4-quadrant basis unit vectors for PFNd_L/R & PFNv_L/R
        for attr_base, idx_arr, delta_deg in (
            ("pfnd_l", pfnd_l_np, -45.0),
            ("pfnd_r", pfnd_r_np, +45.0),
            ("pfnv_l", pfnv_l_np, +135.0),
            ("pfnv_r", pfnv_r_np, -135.0),
        ):
            pb_ang = _extract_pb_angles(idx_arr)
            sh_ang = pb_ang + math.radians(delta_deg)
            if len(pb_ang) > 0:
                ang_bins = np.round(np.degrees(pb_ang), 1)
                u_b, u_c = np.unique(ang_bins, return_counts=True)
                b_map = dict(zip(u_b.tolist(), u_c.tolist()))
                w_pb = np.array([1.0 / float(b_map[float(b)]) for b in ang_bins], dtype=np.float32)
                w_pb /= max(float(w_pb.sum()), 1e-6)
            else:
                w_pb = np.zeros(0, dtype=np.float32)
            setattr(self, f"{attr_base}_pb_cos", torch.from_numpy(np.cos(pb_ang).astype(np.float32)).to(device=dev))
            setattr(self, f"{attr_base}_pb_sin", torch.from_numpy(np.sin(pb_ang).astype(np.float32)).to(device=dev))
            setattr(self, f"{attr_base}_sh_cos", torch.from_numpy((np.cos(sh_ang) * w_pb).astype(np.float32)).to(device=dev))
            setattr(self, f"{attr_base}_sh_sin", torch.from_numpy((np.sin(sh_ang) * w_pb).astype(np.float32)).to(device=dev))

        # CX Goal-Heading Steering Comparator (`PFL3_L/R`, `PFL2`) & Premotor/DN Targets
        pfl3_l_np = np.asarray(engine.resolve_indices("PFL3", side="left"), dtype=np.int64)
        pfl3_r_np = np.asarray(engine.resolve_indices("PFL3", side="right"), dtype=np.int64)
        pfl2_np = np.asarray(engine.resolve_indices("PFL2"), dtype=np.int64)
        self.pfl3_l = torch.from_numpy(pfl3_l_np).to(device=dev, dtype=torch.long)
        self.pfl3_r = torch.from_numpy(pfl3_r_np).to(device=dev, dtype=torch.long)
        self.pfl2_global_i = torch.from_numpy(pfl2_np).to(device=dev, dtype=torch.long)

        pfl3_l_pb = _extract_pb_angles(pfl3_l_np)
        pfl3_r_pb = _extract_pb_angles(pfl3_r_np)
        pfl2_pb = _extract_pb_angles(pfl2_np)
        pfl3_l_fb, _ = _extract_fb_column_angles(pfl3_l_np, 9)
        pfl3_r_fb, _ = _extract_fb_column_angles(pfl3_r_np, 9)
        pfl2_fb, _ = _extract_fb_column_angles(pfl2_np, 9)

        # Auto-calibrate exact PB-vs-FB zero-point offset (~+10.54 deg) without altering `fc2_angles_np`
        if len(pfl3_l_np) > 0 and len(pfl3_r_np) > 0:
            diff_l = pfl3_l_pb - pfl3_l_fb
            diff_r = pfl3_r_pb - pfl3_r_fb
            mu_l = math.atan2(float(np.mean(np.sin(diff_l))), float(np.mean(np.cos(diff_l))))
            mu_r = math.atan2(float(np.mean(np.sin(diff_r))), float(np.mean(np.cos(diff_r))))
            phi_align = 0.5 * (mu_l + mu_r)
        else:
            phi_align = 0.0
        self.pfl_pb_fb_align_rad: float = float(phi_align)

        for attr_base, pb_raw, fb_raw, idx_arr in (
            ("pfl3_l", pfl3_l_pb, pfl3_l_fb, pfl3_l_np),
            ("pfl3_r", pfl3_r_pb, pfl3_r_fb, pfl3_r_np),
            ("pfl2", pfl2_pb, pfl2_fb, pfl2_np),
        ):
            pb_al = (pb_raw - phi_align).astype(np.float32)
            setattr(self, f"{attr_base}_pb_cos", torch.from_numpy(np.cos(pb_al).astype(np.float32)).to(device=dev))
            setattr(self, f"{attr_base}_pb_sin", torch.from_numpy(np.sin(pb_al).astype(np.float32)).to(device=dev))
            setattr(self, f"{attr_base}_fb_cos", torch.from_numpy(np.cos(fb_raw).astype(np.float32)).to(device=dev))
            setattr(self, f"{attr_base}_fb_sin", torch.from_numpy(np.sin(fb_raw).astype(np.float32)).to(device=dev))
            if len(idx_arr) > 0:
                _, col_ids_p = _extract_fb_column_angles(idx_arr, 9)
                if np.any(col_ids_p >= 1):
                    u_cp, c_cp = np.unique(col_ids_p, return_counts=True)
                    cm_p = dict(zip(u_cp.tolist(), c_cp.tolist()))
                    w_p = np.array([1.0 / float(cm_p[int(c)]) for c in col_ids_p], dtype=np.float32)
                else:
                    w_p = np.ones(len(idx_arr), dtype=np.float32)
                w_p /= max(float(w_p.sum()), 1e-6)
            else:
                w_p = np.zeros(0, dtype=np.float32)
            setattr(self, f"{attr_base}_col_w", torch.from_numpy(w_p).to(device=dev, dtype=torch.float32))

        def _res_t(q: str, side: str | None = None) -> torch.Tensor:
            arr = np.asarray(engine.resolve_indices(q, side=side), dtype=np.int64)
            return torch.from_numpy(arr).to(device=dev, dtype=torch.long)

        def _union_t(*queries: tuple[str, str | None]) -> torch.Tensor:
            parts = [np.asarray(engine.resolve_indices(q, side=sd), dtype=np.int64) for q, sd in queries]
            non_empty = [a for a in parts if len(a) > 0]
            if not non_empty:
                return torch.zeros(0, dtype=torch.long, device=dev)
            return torch.from_numpy(np.unique(np.concatenate(non_empty))).to(device=dev, dtype=torch.long)

        self.lal010_l = _res_t("LAL010", "left")
        self.lal010_r = _res_t("LAL010", "right")
        self.lal121_l = _res_t("LAL121", "left")
        self.lal121_r = _res_t("LAL121", "right")
        self.lal126_l = _res_t("LAL126", "left")
        self.lal126_r = _res_t("LAL126", "right")
        self.dna02_l = _res_t("DNa02", "left")
        self.dna02_r = _res_t("DNa02", "right")
        self.dna01_l = _res_t("DNa01", "left")
        self.dna01_r = _res_t("DNa01", "right")
        self.dnb01_l = _res_t("DNb01", "left")
        self.dnb01_r = _res_t("DNb01", "right")
        self.dna03_global_i = _res_t("DNa03")
        dn_fwd_np = np.asarray(t.get("idx_DN_forward", engine.resolve_indices("DN_forward")), dtype=np.int64)
        self.dn_forward_global_i = torch.from_numpy(dn_fwd_np).to(device=dev, dtype=torch.long)
        self.steer_l = _union_t(("DNa02", "left"), ("DNa01", "left"), ("DNb01", "left"))
        self.steer_r = _union_t(("DNa02", "right"), ("DNa01", "right"), ("DNb01", "right"))

        hdc_np = np.asarray(engine.resolve_indices("hDeltaC"), dtype=np.int64)
        if len(hdc_np) > 0:
            hdc_angles, hdc_cols = _extract_fb_column_angles(hdc_np, 12)
            self.hdeltac_col_ids_np = hdc_cols
            self.hdeltac_angles_np = hdc_angles
            self.hdeltac_global_i = torch.from_numpy(hdc_np).to(device=dev, dtype=torch.long)
            self.hdeltac_cos = torch.from_numpy(np.cos(hdc_angles)).to(device=dev, dtype=torch.float32)
            self.hdeltac_sin = torch.from_numpy(np.sin(hdc_angles)).to(device=dev, dtype=torch.float32)
        else:
            self.hdeltac_col_ids_np = np.zeros(0, dtype=np.int64)
            self.hdeltac_angles_np = np.zeros(0, dtype=np.float32)
            self.hdeltac_global_i = torch.zeros(0, dtype=torch.long, device=dev)
            self.hdeltac_cos = torch.zeros(0, dtype=torch.float32, device=dev)
            self.hdeltac_sin = torch.zeros(0, dtype=torch.float32, device=dev)

        # --- Circuit 5: Mushroom Body `KC -> APL` `Dop2R`-Gated Associative LTD ---
        kc_np = np.asarray(t.get("idx_KC", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        apl_np = np.asarray(t.get("idx_APL", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        kc_mask = np.zeros(n, dtype=bool)
        apl_mask = np.zeros(n, dtype=bool)
        if len(kc_np) > 0:
            kc_mask[kc_np] = True
        if len(apl_np) > 0:
            apl_mask[apl_np] = True
        ka_pos_np = np.where((~occupied) & (nt_block == 0) & kc_mask[pre_idx] & apl_mask[post_idx])[0]
        occupied[ka_pos_np] = True
        self.ka_csr_pos, self.ka_pre_global, self.ka_post_global, self.ka_edge_pre, self.ka_edge_post = _build_compact_edge_table(
            ka_pos_np, pre_idx[ka_pos_np], post_idx[ka_pos_np], dev
        )
        self.n_ka_edges = int(self.ka_csr_pos.numel())
        self.n_ka_pre = int(self.ka_pre_global.numel())
        self.n_kc_table = int(len(kc_np))
        kc_glob_to_loc = {int(g): idx for idx, g in enumerate(kc_np.tolist())}
        ka_pre_kc_loc = [kc_glob_to_loc.get(int(g), -1) for g in self.ka_pre_global.detach().cpu().tolist()]
        self.ka_pre_kc_loc = torch.tensor(ka_pre_kc_loc, dtype=torch.long, device=dev)
        self._ka_all_kc_mapped: bool = bool(all(x >= 0 for x in ka_pre_kc_loc)) if ka_pre_kc_loc else False
        self.ka_orig_w = w_vals.index_select(0, self.ka_csr_pos).detach().clone().clamp_min_(0.0) if self.n_ka_edges else torch.zeros(0, dtype=torch.float32, device=dev)

        # --- Circuit 6: VNC `aPKC`/`FoxP` Operant Motor Self-Learning (`DN -> VNC_IN/MN_6leg` + MN `v_th`) ---
        dn_op_mask = np.array([sc == "descending_neuron" for sc in scs], dtype=bool)
        op_tgt_mask = vnc_in_mask | mn_mask
        op_pos_np = np.where((~occupied) & (nt_block == 0) & dn_op_mask[pre_idx] & op_tgt_mask[post_idx])[0]
        occupied[op_pos_np] = True
        self.op_csr_pos, self.op_pre_global, self.op_post_global, self.op_edge_pre, self.op_edge_post = _build_compact_edge_table(
            op_pos_np, pre_idx[op_pos_np], post_idx[op_pos_np], dev
        )
        self.n_op_edges = int(self.op_csr_pos.numel())
        self.n_op_pre = int(self.op_pre_global.numel())
        self.n_op_post = int(self.op_post_global.numel())
        self.op_orig_w = w_vals.index_select(0, self.op_csr_pos).detach().clone().clamp_min_(0.0) if self.n_op_edges else torch.zeros(0, dtype=torch.float32, device=dev)
        self.op_mn_global_i = torch.from_numpy(np.sort(np.unique(mn_np)).astype(np.int64)).to(device=dev, dtype=torch.long) if len(mn_np) > 0 else torch.zeros(0, dtype=torch.long, device=dev)

        # --- Circuit 7 (Site 3, OPTIONAL, OFF by default; anatomically inferred hypothesis):
        #     Expanded 1-hop `Brain -> DN` excitatory premotor coverage (unlocking GNG/CB/CL/IPS/SPS/SAD/WED/SIP/IB/LH/AN
        #     onto sparse T1_R DNs like DNg54_R, DNge011_R, DNge044_R, DNge036_R — excluding KC/APL/DAN/primary sensory). ---
        is_kc_apl_dan = np.array(
            [ct.upper().startswith(("KC", "APL", "PAM", "PPL1", "PPL2", "ORN", "GRN")) for ct in cts],
            dtype=bool,
        )
        is_prim_sens = np.asarray(t.get("is_primary_sensory", np.zeros(n, dtype=np.float32)), dtype=np.float32) > 0.5
        lal_pre_mask = np.array(
            [
                (
                    sc in ("cb_intrinsic", "visual_projection", "ascending_neuron", "sensory_ascending", "efferent_ascending", "ascending", "lal_neuron", "smp_neuron")
                    or ct.upper().startswith(("MBON", "PFL", "LAL", "SMP", "VES", "CRE", "PS", "IPS", "SPS", "GNG", "CB", "CL", "SAD", "WED", "SIP", "SLP", "IB", "AVLP", "PVLP", "PLP", "AOTU", "LH"))
                )
                and (not is_kc_apl_dan[i_c])
                and (not is_prim_sens[i_c])
                and (not dn_op_mask[i_c])
                for i_c, (ct, sc) in enumerate(zip(cts, scs))
            ],
            dtype=bool,
        )
        lal_pos_np = np.where((~occupied) & (nt_block == 0) & lal_pre_mask[pre_idx] & dn_op_mask[post_idx])[0]
        occupied[lal_pos_np] = True
        self.lal_csr_pos, self.lal_pre_global, self.lal_post_global, self.lal_edge_pre, self.lal_edge_post = _build_compact_edge_table(
            lal_pos_np, pre_idx[lal_pos_np], post_idx[lal_pos_np], dev
        )
        self.n_lal_edges = int(self.lal_csr_pos.numel())
        self.n_lal_pre = int(self.lal_pre_global.numel())
        self.n_lal_post = int(self.lal_post_global.numel())
        self.lal_orig_w = w_vals.index_select(0, self.lal_csr_pos).detach().clone().clamp_min_(0.0) if self.n_lal_edges else torch.zeros(0, dtype=torch.float32, device=dev)

        # --- v1.5.3 (F5): Downstream Motor-Reach Neuromere Attribution (NEVER soma `sides`!) ---
        import scipy.sparse as _sp

        exc_end = int(indptr[n]) if len(indptr) >= n + 1 else 0
        if exc_end > 0:
            # Use seed-invariant topological connectivity so motor-reach attribution & edge counts
            # remain strictly identical across all `individual_seed` values during cross-seed load.
            w_exc_np = np.ones(exc_end, dtype=np.float32)
            a_exc = _sp.csr_matrix(
                (w_exc_np, indices[:exc_end] % n, indptr[: n + 1]),
                shape=(n, n),
                dtype=np.float32,
            )
            col_sum = np.asarray(a_exc.sum(axis=0), dtype=np.float32).ravel()
            inv_col = np.where(col_sum > 1e-6, 1.0 / np.maximum(col_sum, 1e-6), 0.0).astype(np.float32)
            p_exc_t = (a_exc @ _sp.diags(inv_col, format="csr")).T.tocsr()
        else:
            p_exc_t = _sp.csr_matrix((n, n), dtype=np.float32)

        mn_leg_all = np.asarray(t.get("mn_leg_id", np.full(n, -1, dtype=np.int8)), dtype=np.int64)
        m_leg6 = np.zeros((n, 6), dtype=np.float32)
        for li in range(6):
            ml = np.where(mn_leg_all == li)[0]
            if len(ml) > 0:
                m_leg6[ml, li] = 1.0
        r1_m = np.asarray(p_exc_t @ m_leg6, dtype=np.float32)
        r2_m = np.asarray(p_exc_t @ r1_m, dtype=np.float32)
        r_motor = m_leg6 + r1_m + 0.65 * r2_m
        best_leg = np.argmax(r_motor, axis=1).astype(np.int64)
        row_ar = np.arange(n)
        top1_m = r_motor[row_ar, best_leg]
        r_sorted = np.sort(r_motor, axis=1)
        top2_m = r_sorted[:, 4]
        leg_sel_np = np.where(top1_m > 1e-5, (top1_m - 0.75 * top2_m) / np.maximum(top1_m, 1e-6), 0.0).astype(np.float32)
        leg_dom_np = np.where(top1_m > 1e-5, best_leg, -1).astype(np.int64)
        # Ensure exact MNs always keep their true anatomical leg_id
        leg_dom_np = np.where(mn_leg_all >= 0, mn_leg_all, leg_dom_np)
        leg_sel_np = np.where(mn_leg_all >= 0, 1.0, leg_sel_np)

        sds_arr = np.asarray(t.get("sides", np.array([""] * n))).astype(str)
        # Motor-hemisphere attribution: use downstream target leg side when known (fixes contra-soma T1_R DNs like DNge036/DNg54!),
        # falling back to soma side ONLY when leg_dom == -1.
        is_right_motor_np = np.array(
            [
                _LEG_IS_RIGHT[int(leg_dom_np[i])] if leg_dom_np[i] >= 0 else (sds_arr[i] == "R")
                for i in range(n)
            ],
            dtype=bool,
        )

        self.neuron_leg_dom = torch.from_numpy(leg_dom_np).to(device=dev, dtype=torch.long)
        self.neuron_leg_sel = torch.from_numpy(leg_sel_np).to(device=dev, dtype=torch.float32)
        self.neuron_is_right_motor = torch.from_numpy(is_right_motor_np).to(device=dev, dtype=torch.bool)

        # Edge-level leg & hemisphere tensors for Circuit 6 (`op_*`) & Circuit 7 (`lal_*`)
        if self.n_op_edges > 0:
            op_p_np = self.op_post_global.index_select(0, self.op_edge_post).detach().cpu().numpy()
            self.op_edge_leg = torch.from_numpy(leg_dom_np[op_p_np]).to(device=dev, dtype=torch.long)
            self.op_edge_is_r = torch.from_numpy(is_right_motor_np[op_p_np]).to(device=dev, dtype=torch.bool)
        else:
            self.op_edge_leg = torch.zeros(0, dtype=torch.long, device=dev)
            self.op_edge_is_r = torch.zeros(0, dtype=torch.bool, device=dev)
        if self.op_mn_global_i.numel() > 0:
            mn_g_np = self.op_mn_global_i.detach().cpu().numpy()
            self.op_mn_leg = torch.from_numpy(leg_dom_np[mn_g_np]).to(device=dev, dtype=torch.long)
        else:
            self.op_mn_leg = torch.zeros(0, dtype=torch.long, device=dev)
        if self.n_lal_edges > 0:
            lal_p_np = self.lal_post_global.index_select(0, self.lal_edge_post).detach().cpu().numpy()
            self.lal_edge_leg = torch.from_numpy(leg_dom_np[lal_p_np]).to(device=dev, dtype=torch.long)
            self.lal_edge_is_r = torch.from_numpy(is_right_motor_np[lal_p_np]).to(device=dev, dtype=torch.bool)
        else:
            self.lal_edge_leg = torch.zeros(0, dtype=torch.long, device=dev)
            self.lal_edge_is_r = torch.zeros(0, dtype=torch.bool, device=dev)

        # --- v1.5.3 (F5.2B): Upstream 2-Hop Visuomotor Relay `(VPN|MBON|PFL) -> CB_Relay -> DN` ---
        relay_src_mask = np.array(
            [
                (sc == "visual_projection" or ct.upper().startswith(("MBON", "PFL")))
                and (not is_kc_apl_dan[i_c])
                for i_c, (ct, sc) in enumerate(zip(cts, scs))
            ],
            dtype=bool,
        )
        cb_relay_mask = np.zeros(n, dtype=bool)
        if self.n_lal_edges > 0:
            lal_pre_g_np = self.lal_pre_global.detach().cpu().numpy()
            for g_r in lal_pre_g_np.tolist():
                if scs[int(g_r)] == "cb_intrinsic" and (not is_kc_apl_dan[int(g_r)]) and (not relay_src_mask[int(g_r)]):
                    cb_relay_mask[int(g_r)] = True
        relay_pos_np = np.where(
            (~occupied)
            & (nt_block == 0)
            & relay_src_mask[pre_idx]
            & cb_relay_mask[post_idx]
            & (pre_idx != post_idx)
        )[0]
        occupied[relay_pos_np] = True
        (
            self.lal_relay_csr_pos,
            self.lal_relay_pre_global,
            self.lal_relay_post_global,
            self.lal_relay_edge_pre,
            self.lal_relay_edge_post,
        ) = _build_compact_edge_table(relay_pos_np, pre_idx[relay_pos_np], post_idx[relay_pos_np], dev)
        self.n_lal_relay_edges = int(self.lal_relay_csr_pos.numel())
        self.n_lal_relay_pre = int(self.lal_relay_pre_global.numel())
        self.n_lal_relay_post = int(self.lal_relay_post_global.numel())
        self.lal_relay_orig_w = (
            w_vals.index_select(0, self.lal_relay_csr_pos).detach().clone().clamp_min_(0.0)
            if self.n_lal_relay_edges
            else torch.zeros(0, dtype=torch.float32, device=dev)
        )
        self.lal_relay_row_base_sum = torch.zeros(self.n_lal_relay_post, dtype=torch.float32, device=dev)
        self.lal_relay_row_can_norm = torch.zeros(self.n_lal_relay_post, dtype=torch.bool, device=dev)
        if self.n_lal_relay_edges > 0:
            self.lal_relay_row_base_sum.index_add_(0, self.lal_relay_edge_post, self.lal_relay_orig_w)
            r_cnt = torch.zeros(self.n_lal_relay_post, dtype=torch.long, device=dev)
            r_cnt.index_add_(0, self.lal_relay_edge_post, torch.ones(self.n_lal_relay_edges, dtype=torch.long, device=dev))
            self.lal_relay_row_can_norm = r_cnt >= 2

        # Compact projection mapping each DN's `lal_reaff_post` (len=n_lal_post) back onto CB_Relay posts (len=n_lal_relay_post)
        if self.n_lal_relay_post > 0 and self.n_lal_edges > 0:
            relay_g_np = self.lal_relay_post_global.detach().cpu().numpy()
            dn_g_np = self.lal_post_global.detach().cpu().numpy()
            r_g2l = {int(g): i for i, g in enumerate(relay_g_np.tolist())}
            d_g2l = {int(g): i for i, g in enumerate(dn_g_np.tolist())}
            lp_np = self.lal_pre_global.index_select(0, self.lal_edge_pre).detach().cpu().numpy()
            ld_np = self.lal_post_global.index_select(0, self.lal_edge_post).detach().cpu().numpy()
            lw_np = self.lal_orig_w.detach().cpu().numpy()
            rr_list: list[int] = []
            dd_list: list[int] = []
            ww_list: list[float] = []
            for p_g, d_g, w_v in zip(lp_np.tolist(), ld_np.tolist(), lw_np.tolist()):
                rl = r_g2l.get(int(p_g), -1)
                dl = d_g2l.get(int(d_g), -1)
                if rl >= 0 and dl >= 0 and w_v > 1e-6:
                    rr_list.append(rl)
                    dd_list.append(dl)
                    ww_list.append(float(w_v))
            if rr_list:
                rr_arr = np.asarray(rr_list, dtype=np.int64)
                dd_arr = np.asarray(dd_list, dtype=np.int64)
                ww_arr = np.asarray(ww_list, dtype=np.float32)
                rs_arr = np.zeros(self.n_lal_relay_post, dtype=np.float32)
                np.add.at(rs_arr, rr_arr, ww_arr)
                wn_arr = ww_arr / np.maximum(rs_arr[rr_arr], 1e-6)
                self._relay_to_dn_r = torch.from_numpy(rr_arr).to(device=dev, dtype=torch.long)
                self._relay_to_dn_d = torch.from_numpy(dd_arr).to(device=dev, dtype=torch.long)
                self._relay_to_dn_w = torch.from_numpy(wn_arr).to(device=dev, dtype=torch.float32)
                self._relay_post_is_r = torch.from_numpy(is_right_motor_np[relay_g_np]).to(device=dev, dtype=torch.bool)
                self._relay_post_leg = torch.from_numpy(leg_dom_np[relay_g_np]).to(device=dev, dtype=torch.long)
            else:
                self._relay_to_dn_r = torch.zeros(0, dtype=torch.long, device=dev)
                self._relay_to_dn_d = torch.zeros(0, dtype=torch.long, device=dev)
                self._relay_to_dn_w = torch.zeros(0, dtype=torch.float32, device=dev)
                self._relay_post_is_r = torch.zeros(self.n_lal_relay_post, dtype=torch.bool, device=dev)
                self._relay_post_leg = torch.full((self.n_lal_relay_post,), -1, dtype=torch.long, device=dev)
        else:
            self._relay_to_dn_r = torch.zeros(0, dtype=torch.long, device=dev)
            self._relay_to_dn_d = torch.zeros(0, dtype=torch.long, device=dev)
            self._relay_to_dn_w = torch.zeros(0, dtype=torch.float32, device=dev)
            self._relay_post_is_r = torch.zeros(0, dtype=torch.bool, device=dev)
            self._relay_post_leg = torch.zeros(0, dtype=torch.long, device=dev)

        # --- v1.5.3 (F5.2C): Selective Ipsilateral `VNC_IN -> MN_6leg` Composition inside Circuit 3 `vnc_csr_pos` ---
        # Excludes excitatory commissural/intersegmental hemilineages (IN01A, IN19B, IN08B, IN07B, IN11A)!
        # v1.6.0: Also tracks selective ipsi non-commissural inhibitory `VNC_IN -> MN_6leg` disinhibition inside `vnc_csr_pos`.
        mn_g2l_map = {int(g): i for i, g in enumerate(self.op_mn_global_i.detach().cpu().tolist())} if self.op_mn_global_i.numel() > 0 else {}
        if self.n_vnc_edges > 0:
            v_pre_g = self.vnc_pre_global.index_select(0, self.vnc_edge_pre).detach().cpu().numpy()
            v_post_g = self.vnc_post_global.index_select(0, self.vnc_edge_post).detach().cpu().numpy()
            v_exc_np = self.vnc_edge_is_exc.detach().cpu().numpy()
            sel_mask = np.zeros(self.n_vnc_edges, dtype=bool)
            sel_inh_mask = np.zeros(self.n_vnc_edges, dtype=bool)
            for k_e in range(self.n_vnc_edges):
                pg, qg = int(v_pre_g[k_e]), int(v_post_g[k_e])
                if not vnc_in_mask[pg]:
                    continue
                ct_up = cts[pg].upper()
                if v_exc_np[k_e]:
                    if ct_up.startswith(_EXCL_COMM_EXC_HL):
                        continue
                    if leg_dom_np[pg] >= 0 and leg_dom_np[pg] == leg_dom_np[qg] and leg_sel_np[pg] >= 0.25:
                        sel_mask[k_e] = True
                else:
                    if ct_up.startswith(_EXCL_COMM_INH_HL):
                        continue
                    if leg_dom_np[qg] >= 0 and leg_sel_np[qg] >= 0.25 and is_right_motor_np[pg] == is_right_motor_np[qg]:
                        sel_inh_mask[k_e] = True
            sel_idx_np = np.where(sel_mask)[0].astype(np.int64)
            self.op_in_mn_vnc_idx = torch.from_numpy(sel_idx_np).to(device=dev, dtype=torch.long)
            self.op_in_mn_edge_pre = self.vnc_edge_pre.index_select(0, self.op_in_mn_vnc_idx) if len(sel_idx_np) else torch.zeros(0, dtype=torch.long, device=dev)
            self.op_in_mn_edge_post = self.vnc_edge_post.index_select(0, self.op_in_mn_vnc_idx) if len(sel_idx_np) else torch.zeros(0, dtype=torch.long, device=dev)
            self.op_in_mn_edge_leg = torch.from_numpy(leg_dom_np[v_post_g[sel_idx_np]]).to(device=dev, dtype=torch.long) if len(sel_idx_np) else torch.zeros(0, dtype=torch.long, device=dev)
            self.op_in_mn_post_to_mn = torch.tensor(
                [mn_g2l_map.get(int(qg), -1) for qg in v_post_g[sel_idx_np].tolist()],
                dtype=torch.long,
                device=dev,
            ) if len(sel_idx_np) else torch.zeros(0, dtype=torch.long, device=dev)
            self.n_op_in_mn_edges = int(len(sel_idx_np))

            sel_inh_np = np.where(sel_inh_mask)[0].astype(np.int64)
            self.op_inh_mn_vnc_idx = torch.from_numpy(sel_inh_np).to(device=dev, dtype=torch.long)
            self.op_inh_mn_edge_pre = self.vnc_edge_pre.index_select(0, self.op_inh_mn_vnc_idx) if len(sel_inh_np) else torch.zeros(0, dtype=torch.long, device=dev)
            self.op_inh_mn_edge_post = self.vnc_edge_post.index_select(0, self.op_inh_mn_vnc_idx) if len(sel_inh_np) else torch.zeros(0, dtype=torch.long, device=dev)
            self.op_inh_mn_edge_leg = torch.from_numpy(leg_dom_np[v_post_g[sel_inh_np]]).to(device=dev, dtype=torch.long) if len(sel_inh_np) else torch.zeros(0, dtype=torch.long, device=dev)
            self.op_inh_mn_post_to_mn = torch.tensor(
                [mn_g2l_map.get(int(qg), -1) for qg in v_post_g[sel_inh_np].tolist()],
                dtype=torch.long,
                device=dev,
            ) if len(sel_inh_np) else torch.zeros(0, dtype=torch.long, device=dev)
            self.n_op_inh_mn_edges = int(len(sel_inh_np))
        else:
            self.op_in_mn_vnc_idx = torch.zeros(0, dtype=torch.long, device=dev)
            self.op_in_mn_edge_pre = torch.zeros(0, dtype=torch.long, device=dev)
            self.op_in_mn_edge_post = torch.zeros(0, dtype=torch.long, device=dev)
            self.op_in_mn_edge_leg = torch.zeros(0, dtype=torch.long, device=dev)
            self.op_in_mn_post_to_mn = torch.zeros(0, dtype=torch.long, device=dev)
            self.n_op_in_mn_edges = 0
            self.op_inh_mn_vnc_idx = torch.zeros(0, dtype=torch.long, device=dev)
            self.op_inh_mn_edge_pre = torch.zeros(0, dtype=torch.long, device=dev)
            self.op_inh_mn_edge_post = torch.zeros(0, dtype=torch.long, device=dev)
            self.op_inh_mn_edge_leg = torch.zeros(0, dtype=torch.long, device=dev)
            self.op_inh_mn_post_to_mn = torch.zeros(0, dtype=torch.long, device=dev)
            self.n_op_inh_mn_edges = 0

        # --- v1.5.3 (F5.2D): `GABA_A` & `GluCla` Inhibitory Disinhibition (nt_block in (1, 2)) ---
        # Strictly excludes contralateral midline separators (IN13B, IN14A, IN12B, IN06B) & cross-side edges!
        lal_inh_pos_np = np.where(
            (~occupied)
            & ((nt_block == 1) | (nt_block == 2))
            & (~is_kc_apl_dan[pre_idx])
            & dn_op_mask[post_idx]
        )[0]
        occupied[lal_inh_pos_np] = True
        (
            self.lal_inh_csr_pos,
            self.lal_inh_pre_global,
            self.lal_inh_post_global,
            self.lal_inh_edge_pre,
            self.lal_inh_edge_post,
        ) = _build_compact_edge_table(lal_inh_pos_np, pre_idx[lal_inh_pos_np], post_idx[lal_inh_pos_np], dev)
        self.n_lal_inh_edges = int(self.lal_inh_csr_pos.numel())
        self.n_lal_inh_pre = int(self.lal_inh_pre_global.numel())
        self.n_lal_inh_post = int(self.lal_inh_post_global.numel())
        self.lal_inh_orig_w = (
            w_vals.index_select(0, self.lal_inh_csr_pos).detach().clone().clamp_min_(0.0)
            if self.n_lal_inh_edges
            else torch.zeros(0, dtype=torch.float32, device=dev)
        )
        if self.n_lal_inh_edges > 0:
            li_p_np = self.lal_inh_post_global.index_select(0, self.lal_inh_edge_post).detach().cpu().numpy()
            self.lal_inh_edge_is_r = torch.from_numpy(is_right_motor_np[li_p_np]).to(device=dev, dtype=torch.bool)
            self.lal_inh_edge_leg = torch.from_numpy(leg_dom_np[li_p_np]).to(device=dev, dtype=torch.long)
            dn_g2l_map = {int(g): i for i, g in enumerate(self.lal_post_global.detach().cpu().tolist())} if self.n_lal_post > 0 else {}
            self.lal_inh_post_to_lal_dn = torch.tensor(
                [dn_g2l_map.get(int(g), -1) for g in self.lal_inh_post_global.detach().cpu().tolist()],
                dtype=torch.long,
                device=dev,
            )
            self._lal_inh_post_mapped = bool(self.n_lal_post > 0 and (self.lal_inh_post_to_lal_dn >= 0).any().item())
        else:
            self.lal_inh_edge_is_r = torch.zeros(0, dtype=torch.bool, device=dev)
            self.lal_inh_edge_leg = torch.zeros(0, dtype=torch.long, device=dev)
            self.lal_inh_post_to_lal_dn = torch.zeros(0, dtype=torch.long, device=dev)
            self._lal_inh_post_mapped = False

        op_inh_cand = np.where(
            (~occupied)
            & ((nt_block == 1) | (nt_block == 2))
            & vnc_in_mask[pre_idx]
            & (mn_mask | vnc_in_mask)[post_idx]
        )[0]
        if len(op_inh_cand) > 0:
            keep_oi = np.zeros(len(op_inh_cand), dtype=bool)
            for idx_k, pos_k in enumerate(op_inh_cand.tolist()):
                pg, qg = int(pre_idx[pos_k]), int(post_idx[pos_k])
                if cts[pg].upper().startswith(_EXCL_COMM_INH_HL):
                    continue
                # Require same-side ipsilateral motor targeting and selective leg targeting
                if leg_dom_np[qg] >= 0 and leg_sel_np[qg] >= 0.25 and is_right_motor_np[pg] == is_right_motor_np[qg]:
                    keep_oi[idx_k] = True
            op_inh_pos_np = op_inh_cand[keep_oi]
        else:
            op_inh_pos_np = np.zeros(0, dtype=np.int64)
        occupied[op_inh_pos_np] = True
        (
            self.op_inh_csr_pos,
            self.op_inh_pre_global,
            self.op_inh_post_global,
            self.op_inh_edge_pre,
            self.op_inh_edge_post,
        ) = _build_compact_edge_table(op_inh_pos_np, pre_idx[op_inh_pos_np], post_idx[op_inh_pos_np], dev)
        self.n_op_inh_edges = int(self.op_inh_csr_pos.numel())
        self.n_op_inh_pre = int(self.op_inh_pre_global.numel())
        self.n_op_inh_post = int(self.op_inh_post_global.numel())
        self.op_inh_orig_w = (
            w_vals.index_select(0, self.op_inh_csr_pos).detach().clone().clamp_min_(0.0)
            if self.n_op_inh_edges
            else torch.zeros(0, dtype=torch.float32, device=dev)
        )
        if self.n_op_inh_edges > 0:
            oi_p_np = self.op_inh_post_global.index_select(0, self.op_inh_edge_post).detach().cpu().numpy()
            self.op_inh_edge_leg = torch.from_numpy(leg_dom_np[oi_p_np]).to(device=dev, dtype=torch.long)
            op_g2l_map = {int(g): i for i, g in enumerate(self.op_post_global.detach().cpu().tolist())} if self.n_op_post > 0 else {}
            self.op_inh_post_to_op = torch.tensor(
                [op_g2l_map.get(int(g), -1) for g in self.op_inh_post_global.detach().cpu().tolist()],
                dtype=torch.long,
                device=dev,
            )
        else:
            self.op_inh_edge_leg = torch.zeros(0, dtype=torch.long, device=dev)
            self.op_inh_post_to_op = torch.zeros(0, dtype=torch.long, device=dev)

        # --- v1.5.3 (Problem 2): Structural Bruchpilot (Brp) unitary conductance & axonal pool cap ---
        q_mini_ach = getattr(engine, "q_mini_ach", None)
        n_tbars_t = getattr(engine, "n_tbars", None)
        if isinstance(n_tbars_t, torch.Tensor) and n_tbars_t.numel() >= n:
            self._pre_brp_cap = float(self.params["brp_pool_frac"]) * n_tbars_t.reshape(-1)[:n].clamp_min(20.0).to(device=dev, dtype=torch.float32)
        else:
            self._pre_brp_cap = torch.full((n,), float(self.params["brp_pool_frac"]) * 100.0, dtype=torch.float32, device=dev)

        def _build_q_unit(orig_w: torch.Tensor, post_glob: torch.Tensor, edge_post: torch.Tensor) -> torch.Tensor:
            if orig_w.numel() == 0:
                return torch.zeros(0, dtype=torch.float32, device=dev)
            if isinstance(q_mini_ach, torch.Tensor) and q_mini_ach.numel() >= n:
                pg = post_glob.index_select(0, edge_post)
                q1 = (q_mini_ach.reshape(-1).index_select(0, pg) / 5.5).clamp(0.004, 0.06)
            else:
                q1 = torch.full_like(orig_w, 0.014)
            # Anatomical bouton saturation: nascent 1-3 T-bar twigs get ~0.70-0.85, 40-T-bar highways get <0.05!
            sat_e = 1.0 / (1.0 + orig_w / (6.0 * q1))
            return q1 * sat_e

        self.op_q_unit = _build_q_unit(self.op_orig_w, self.op_post_global, self.op_edge_post)
        self.lal_q_unit = _build_q_unit(self.lal_orig_w, self.lal_post_global, self.lal_edge_post)
        self.op_edge_pre_glob = self.op_pre_global.index_select(0, self.op_edge_pre) if self.n_op_edges > 0 else torch.zeros(0, dtype=torch.long, device=dev)
        self.lal_edge_pre_glob = self.lal_pre_global.index_select(0, self.lal_edge_pre) if self.n_lal_edges > 0 else torch.zeros(0, dtype=torch.long, device=dev)

        # --- v1.5.3 (F2): Valence-specific L/R DAN pools (PAM_app excl. PAM12 vs PPL1+PAM12) ---
        pam_app_np = np.array([i for i in range(n) if cts[i].upper().startswith("PAM") and not cts[i].upper().startswith("PAM12")], dtype=np.int64)
        pam12_np = np.array([i for i in range(n) if cts[i].upper().startswith("PAM12")], dtype=np.int64)
        ppl1_only_np = np.array([i for i in range(n) if cts[i].upper().startswith("PPL1")], dtype=np.int64)
        avd_dan_np = np.unique(np.concatenate([ppl1_only_np, pam12_np])) if (len(ppl1_only_np) + len(pam12_np)) > 0 else np.zeros(0, dtype=np.int64)
        # Update pam_global_i / ppl1_global_i cleanly to avoid PAM12 reward contamination
        if len(pam_app_np) > 0:
            self.pam_global_i = torch.from_numpy(pam_app_np).to(device=dev, dtype=torch.long)
        if len(avd_dan_np) > 0:
            self.ppl1_global_i = torch.from_numpy(avd_dan_np).to(device=dev, dtype=torch.long)
        self.pam_l_idx = torch.from_numpy(pam_app_np[sds_arr[pam_app_np] != "R"] if len(pam_app_np) else np.zeros(0, dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.pam_r_idx = torch.from_numpy(pam_app_np[sds_arr[pam_app_np] != "L"] if len(pam_app_np) else np.zeros(0, dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.ppl1_l_idx = torch.from_numpy(avd_dan_np[sds_arr[avd_dan_np] != "R"] if len(avd_dan_np) else np.zeros(0, dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.ppl1_r_idx = torch.from_numpy(avd_dan_np[sds_arr[avd_dan_np] != "L"] if len(avd_dan_np) else np.zeros(0, dtype=np.int64)).to(device=dev, dtype=torch.long)
        # Keep local index masks inside al_r_pam / al_r_ppl1 for zero-allocation GPU hemisphere means
        self._pam_is_l_mask = torch.from_numpy((sds_arr[self.pam_global_i.detach().cpu().numpy()] != "R").astype(np.float32)).to(device=dev) if self.pam_global_i.numel() > 0 else torch.zeros(0, dtype=torch.float32, device=dev)
        self._pam_is_r_mask = torch.from_numpy((sds_arr[self.pam_global_i.detach().cpu().numpy()] != "L").astype(np.float32)).to(device=dev) if self.pam_global_i.numel() > 0 else torch.zeros(0, dtype=torch.float32, device=dev)
        self._ppl1_is_l_mask = torch.from_numpy((sds_arr[self.ppl1_global_i.detach().cpu().numpy()] != "R").astype(np.float32)).to(device=dev) if self.ppl1_global_i.numel() > 0 else torch.zeros(0, dtype=torch.float32, device=dev)
        self._ppl1_is_r_mask = torch.from_numpy((sds_arr[self.ppl1_global_i.detach().cpu().numpy()] != "L").astype(np.float32)).to(device=dev) if self.ppl1_global_i.numel() > 0 else torch.zeros(0, dtype=torch.float32, device=dev)

        # Hemisphere-local ascending-neuron (AN_L/AN_R) -> MB DAN corollary-discharge pools (Zolin et al. 2021)
        an_mask = np.array([sc in ("ascending_neuron", "sensory_ascending", "efferent_ascending", "ascending") for sc in scs], dtype=bool)
        self.an_l_idx = torch.from_numpy(np.where(an_mask & (sds_arr == "L"))[0].astype(np.int64)).to(device=dev, dtype=torch.long)
        self.an_r_idx = torch.from_numpy(np.where(an_mask & (sds_arr == "R"))[0].astype(np.int64)).to(device=dev, dtype=torch.long)
        # Keep dan_l_idx / dan_r_idx restricted strictly to appetitive PAM (never co-exciting PPL1!)
        self.dan_l_idx = self.pam_l_idx
        self.dan_r_idx = self.pam_r_idx

        # v1.5.3: 6-leg proprioceptive SN_10ch index groups (Hook/Club move vs CS/SNta contact/hold)
        sn_leg_arr = np.asarray(t.get("sn_leg_id", np.full(n, -1, dtype=np.int8)), dtype=np.int64)
        sn_ch_arr = np.asarray(t.get("sn_chan_id", np.full(n, -1, dtype=np.int8)), dtype=np.int64)
        self._sn_move_idx_6: list[torch.Tensor] = []
        self._sn_contact_idx_6: list[torch.Tensor] = []
        for li in range(6):
            mv_i = np.where((sn_leg_arr == li) & np.isin(sn_ch_arr, [2, 3, 4]))[0].astype(np.int64)
            ct_i = np.where((sn_leg_arr == li) & np.isin(sn_ch_arr, [7, 8]))[0].astype(np.int64)
            self._sn_move_idx_6.append(torch.from_numpy(mv_i).to(device=dev, dtype=torch.long))
            self._sn_contact_idx_6.append(torch.from_numpy(ct_i).to(device=dev, dtype=torch.long))

        if self.n_ka_edges > 0:
            ka_pre_g_np = self.ka_pre_global.index_select(0, self.ka_edge_pre).detach().cpu().numpy()
            self._ka_side_idx = torch.from_numpy(
                np.array([1 if (int(g) < len(sds_arr) and sds_arr[int(g)] == "R") else 0 for g in ka_pre_g_np], dtype=np.int64)
            ).to(device=dev, dtype=torch.long)
        else:
            self._ka_side_idx = torch.zeros(0, dtype=torch.long, device=dev)

    @property
    def _cx_bump_seeded(self) -> bool:
        return bool(self._cx_bump_seeded_t.item())

    @_cx_bump_seeded.setter
    def _cx_bump_seeded(self, val: bool) -> None:
        self._cx_bump_seeded_t.fill_(bool(val))

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def freeze(self, frozen: bool = True) -> None:
        self._frozen = bool(frozen)
        self._last_metrics["frozen"] = 1.0 if self._frozen else 0.0

    @property
    def pfna_wind_heading_rad(self) -> float:
        """Allocentric airflow heading angle (rad) decoded from `PFNa_L/R -> hDeltaC`."""
        wx = float(self.pfna_wind_vec_allo[0].item())
        wy = float(self.pfna_wind_vec_allo[1].item())
        if math.hypot(wx, wy) <= 1e-6:
            return 0.0
        return float(math.atan2(wy, wx))

    @property
    def cx_dark_drift_deg_s(self) -> float:
        """Current instantaneous unanchored darkness OU angular drift rate (deg/s)."""
        return float(math.degrees(float(self.cx_dark_drift_ou[0].item())))

    @property
    def cx_cue_weights_vis_pol_wind(self) -> tuple[float, float, float]:
        """Current normalized `(w_vis, w_pol, w_wind)` CX compass cue-reliability weights."""
        vals = self.cx_cue_weights.detach().cpu().tolist()
        return (float(vals[0]), float(vals[1]), float(vals[2]))

    @property
    def cx_cue_weights_4(self) -> tuple[float, float, float, float]:
        """Current `(w_vis, w_pol, w_wind, w_sky_uv_green)` 4-cue CX compass weights."""
        vals = self.cx_cue_weights.detach().cpu().tolist()
        w_sky = float(self.cx_sky_grad_weight[0].item())
        return (float(vals[0]), float(vals[1]), float(vals[2]), w_sky)

    @property
    def pfl_rates_hz(self) -> tuple[float, float, float]:
        """Current exponentially filtered `(PFL3_L, PFL3_R, PFL2)` firing rates (Hz)."""
        vals = self.pfl_rates_3.detach().cpu().tolist()
        return (float(vals[0]), float(vals[1]), float(vals[2]))

    @property
    def pi_food_memory(self) -> float:
        """Current post-sucrose local-search memory trace (`0.0..1.0`)."""
        return float(self.pi_food_state[0].item())

    @property
    def pi_homing_active(self) -> bool:
        """Whether automatic excursion-triggered path-integration homing is latched active."""
        return bool(float(self.pi_food_state[1].item()) > 0.5)

    @torch.no_grad()
    def compute_fc2_goal_heading(self, engine: Any | None = None) -> tuple[float, float]:
        """Decode emergent allocentric goal heading `(goal_rad, goal_strength)` from `FC2` column activity."""
        eng = self._engine if engine is None else engine
        if self.fc2_global_i.numel() == 0 or eng is None:
            return 0.0, 0.0
        # Subthreshold depolarization above resting tonic baseline (E_L + 2 mV) + recent spikes across FC2 columns
        if hasattr(eng, "e_l"):
            el_fc2 = eng.e_l.index_select(0, self.fc2_global_i).squeeze(1) + 2.0
        else:
            el_fc2 = -56.0
        v_fc2 = (eng.v_dend_mV.index_select(0, self.fc2_global_i) - el_fc2).clamp_min(0.0)
        sp_fc2 = eng.last_spikes.index_select(0, self.fc2_global_i) * 15.0
        act = v_fc2 + sp_fc2
        tot = float(act.sum().item())
        if tot <= 1e-6:
            return 0.0, 0.0
        cx = float((act * self.fc2_cos).sum().item()) / tot
        cy = float((act * self.fc2_sin).sum().item()) / tot
        return math.atan2(cy, cx), math.hypot(cx, cy)

    @torch.no_grad()
    def compute_hdeltac_wind_heading(self, engine: Any | None = None) -> tuple[float, float]:
        """Decode emergent allocentric airflow vector `(wind_rad, bump_strength)` from `hDeltaC` columns."""
        eng = self._engine if engine is None else engine
        if self.hdeltac_global_i.numel() == 0 or eng is None:
            return 0.0, 0.0
        el_hdc = eng.e_l.index_select(0, self.hdeltac_global_i).squeeze(1) + 2.0
        v_hdc = (eng.v_dend_mV.index_select(0, self.hdeltac_global_i) - el_hdc).clamp_min(0.0)
        sp_hdc = eng.last_spikes.index_select(0, self.hdeltac_global_i) * 15.0
        act = v_hdc + sp_hdc
        tot = float(act.sum().item())
        if tot <= 1e-6:
            return 0.0, 0.0
        cx = float((act * self.hdeltac_cos).sum().item()) / tot
        cy = float((act * self.hdeltac_sin).sum().item()) / tot
        return math.atan2(cy, cx), math.hypot(cx, cy)

    @torch.no_grad()
    def compute_hdeltab_travel_heading(self, engine: Any | None = None) -> tuple[float, float]:
        """Decode emergent allocentric travel-direction vector `(travel_rad, bump_strength)` from `hDeltaB` columns."""
        eng = self._engine if engine is None else engine
        if self.hdeltab_global_i.numel() == 0 or eng is None:
            return 0.0, 0.0
        el_hdb = eng.e_l.index_select(0, self.hdeltab_global_i).squeeze(1)
        v_hdb = (eng.v_dend_mV.index_select(0, self.hdeltab_global_i) - el_hdb).clamp_min(0.0)
        sp_hdb = eng.last_spikes.index_select(0, self.hdeltab_global_i) * 15.0
        act = (v_hdb + sp_hdb) * self.hdeltab_col_w
        tot = float(act.sum().item())
        if tot <= 1e-6:
            return 0.0, 0.0
        cx = float((act * self.hdeltab_cos).sum().item()) / tot
        cy = float((act * self.hdeltab_sin).sum().item()) / tot
        return math.atan2(cy, cx), math.hypot(cx, cy)

    @torch.no_grad()
    def apply_shy_sleep_downscaling(
        self,
        delta_power: float = 0.0,
        dt_s: float | None = None,
        *,
        strength: float | None = None,
        dt_ms: float | None = None,
    ) -> None:
        """Stage-2 DEEP_PES Synaptic Homeostasis Hypothesis (SHY) multiplicative renormalization.

        Gently downscales wake-potentiated (`mult > 1.0`) plastic multipliers toward `1.0` while
        preserving strict relative rank order and synchronizing 3D dendritic weights.
        """
        eff_strength = float(delta_power if strength is None else strength)
        if dt_ms is not None:
            eff_dt_s = float(dt_ms) * 1e-3
        elif dt_s is not None:
            eff_dt_s = float(dt_s)
        else:
            eff_dt_s = self.dt_ms * 1e-3
        if self._frozen or eff_strength <= 1e-5 or eff_dt_s <= 0.0:
            return
        rate = 1.0 - math.exp(-float(self.params["k_shy_sleep_s"]) * eff_strength * eff_dt_s)
        rate_prune = 1.0 - math.exp(-float(self.params["k_shy_sleep_s"]) * float(self.params["shy_labile_prune_mult"]) * eff_strength * eff_dt_s)
        for mult_t in (
            self.cx_mult,
            self.al_mult,
            self.vnc_mult,
            self.fbi_mult,
            self.fbe_mult,
            self.ka_mult,
        ):
            if mult_t.numel() > 0:
                is_pot = mult_t > 1.0
                m_pot = 1.0 + (mult_t - 1.0) * (1.0 - rate)
                m_dep = mult_t + (1.0 - mult_t) * rate
                mult_t.copy_(torch.where(is_pot, m_pot, m_dep))

        # v1.6.0: Protect consolidated `op` / `lal` synapses, multi-hop relays & disinhibitory edges symmetrically
        for mult_t, brp_lab, brp_con, ctag in (
            (self.op_mult, self.op_brp_labile, self.op_brp_cons, self.op_cons_tag),
            (self.lal_mult, self.lal_brp_labile, self.lal_brp_cons, self.lal_cons_tag),
        ):
            if mult_t.numel() > 0:
                unprot = (1.0 - ctag).clamp(0.0, 1.0)
                is_pot = mult_t > 1.0
                m_pot = 1.0 + (mult_t - 1.0) * (1.0 - rate * unprot)
                m_dep = mult_t + (1.0 - mult_t) * (rate * unprot)
                mult_t.copy_(torch.where(is_pot, m_pot, m_dep))
                if self.enable_structural_brp_plasticity:
                    # Mature tagged labile sprouts into stable brp_cons during sleep consolidation
                    bmax = float(self.params["brp_max_tbars"])
                    xfer = (0.35 * rate * ctag * brp_lab).clamp_min(0.0)
                    brp_con.add_(xfer).clamp_(0.0, bmax)
                    brp_lab.sub_(xfer).clamp_min_(0.0)
                    # Prune unprotected labile sprouts (preserves brp_cons!)
                    brp_lab.mul_(1.0 - rate_prune * unprot).clamp_min_(0.0)

        # Protect op_in_mn / op_inh_mn / op_inh via op_mn_cons_tag (and op_post tag for non-MN VNC_IN targets)
        if self.op_mn_global_i.numel() > 0:
            for mult_t, p2mn in (
                (self.op_in_mn_mult, self.op_in_mn_post_to_mn),
                (self.op_inh_mn_mult, self.op_inh_mn_post_to_mn),
            ):
                if mult_t.numel() > 0:
                    valid_m = p2mn >= 0
                    ctag_e = torch.where(valid_m, self.op_mn_cons_tag.index_select(0, p2mn.clamp_min(0)), torch.zeros_like(mult_t))
                    unprot_e = (1.0 - ctag_e).clamp(0.0, 1.0)
                    is_pot = mult_t > 1.0
                    mult_t.copy_(torch.where(is_pot, 1.0 + (mult_t - 1.0) * (1.0 - rate * unprot_e), mult_t + (1.0 - mult_t) * (rate * unprot_e)))
        if self.n_op_inh_edges > 0:
            op_post_tag = torch.zeros(max(1, self.n_op_post), dtype=self.op_inh_mult.dtype, device=self.device)
            if self.n_op_edges > 0:
                op_post_cnt = torch.zeros_like(op_post_tag)
                op_post_tag.index_add_(0, self.op_edge_post, self.op_cons_tag)
                op_post_cnt.index_add_(0, self.op_edge_post, torch.ones_like(self.op_cons_tag))
                op_post_tag = (op_post_tag / op_post_cnt.clamp_min(1.0)).clamp(0.0, 1.0)
            p2op = self.op_inh_post_to_op.index_select(0, self.op_inh_edge_post)
            valid_o = p2op >= 0
            ctag_oi = torch.where(valid_o, op_post_tag.index_select(0, p2op.clamp_min(0)), torch.zeros_like(self.op_inh_mult))
            unprot_oi = (1.0 - ctag_oi).clamp(0.0, 1.0)
            is_pot = self.op_inh_mult > 1.0
            self.op_inh_mult.copy_(torch.where(is_pot, 1.0 + (self.op_inh_mult - 1.0) * (1.0 - rate * unprot_oi), self.op_inh_mult + (1.0 - self.op_inh_mult) * (rate * unprot_oi)))

        # Protect lal_relay_mult / lal_inh_mult via per-DN lal_cons_tag mean
        if self.n_lal_edges > 0 and (self.n_lal_relay_edges > 0 or self.n_lal_inh_edges > 0):
            lal_dn_tag = torch.zeros(max(1, self.n_lal_post), dtype=self.lal_mult.dtype, device=self.device)
            lal_dn_cnt = torch.zeros_like(lal_dn_tag)
            lal_dn_tag.index_add_(0, self.lal_edge_post, self.lal_cons_tag)
            lal_dn_cnt.index_add_(0, self.lal_edge_post, torch.ones_like(self.lal_cons_tag))
            lal_dn_tag = (lal_dn_tag / lal_dn_cnt.clamp_min(1.0)).clamp(0.0, 1.0)
            if self.n_lal_inh_edges > 0:
                p_li = self.lal_inh_post_to_lal_dn.index_select(0, self.lal_inh_edge_post)
                valid_li = p_li >= 0
                ctag_li = torch.where(valid_li, lal_dn_tag.index_select(0, p_li.clamp_min(0)), torch.zeros_like(self.lal_inh_mult))
                unprot_li = (1.0 - ctag_li).clamp(0.0, 1.0)
                is_pot = self.lal_inh_mult > 1.0
                self.lal_inh_mult.copy_(torch.where(is_pot, 1.0 + (self.lal_inh_mult - 1.0) * (1.0 - rate * unprot_li), self.lal_inh_mult + (1.0 - self.lal_inh_mult) * (rate * unprot_li)))
            if self.n_lal_relay_edges > 0:
                if self._relay_to_dn_r.numel() > 0:
                    r_tag = torch.zeros(self.n_lal_relay_post, dtype=self.lal_relay_mult.dtype, device=self.device)
                    r_tag.index_add_(0, self._relay_to_dn_r, self._relay_to_dn_w * lal_dn_tag.index_select(0, self._relay_to_dn_d))
                    ctag_rl = r_tag.index_select(0, self.lal_relay_edge_post).clamp(0.0, 1.0)
                else:
                    ctag_rl = torch.zeros_like(self.lal_relay_mult)
                unprot_rl = (1.0 - ctag_rl).clamp(0.0, 1.0)
                is_pot = self.lal_relay_mult > 1.0
                self.lal_relay_mult.copy_(torch.where(is_pot, 1.0 + (self.lal_relay_mult - 1.0) * (1.0 - rate * unprot_rl), self.lal_relay_mult + (1.0 - self.lal_relay_mult) * (rate * unprot_rl)))

        if self.op_vth_offset.numel() > 0:
            unprot_mn = (1.0 - self.op_mn_cons_tag).clamp(0.0, 1.0)
            self.op_vth_offset.mul_(1.0 - 0.25 * rate * unprot_mn)
        self._push_weights_to_engine(self._engine)

    @torch.no_grad()
    def _push_weights_to_engine(self, engine: Any | None = None) -> None:
        eng = self._engine if engine is None else engine
        if eng is None:
            return
        sync_fn = getattr(eng, "update_w_tri_values", None)

        # Compose selective ipsilateral VNC_IN->MN (exc + inh disinhibition) multipliers with Circuit 3 brake
        if self.n_vnc_edges > 0:
            if self.enable_multihop_and_disinh_plasticity and (self.n_op_in_mn_edges > 0 or self.n_op_inh_mn_edges > 0):
                self._op_in_mn_expand.fill_(1.0)
                if self.n_op_in_mn_edges > 0:
                    self._op_in_mn_expand.index_copy_(0, self.op_in_mn_vnc_idx, self.op_in_mn_mult)
                if self.n_op_inh_mn_edges > 0:
                    self._op_inh_mn_expand.fill_(1.0)
                    self._op_inh_mn_expand.index_copy_(0, self.op_inh_mn_vnc_idx, self.op_inh_mn_mult)
                    comp_vnc_m = self._op_in_mn_expand * self._op_inh_mn_expand
                else:
                    comp_vnc_m = self._op_in_mn_expand
                w_vnc_eff = self.vnc_orig_w * (self.vnc_mult * comp_vnc_m).clamp(0.40, 2.20)
            else:
                w_vnc_eff = self.vnc_orig_w * self.vnc_mult
        else:
            w_vnc_eff = self.vnc_orig_w

        # Dual-component functional + structural Brp conductance (exact static CSR pointers!)
        if self.n_op_edges > 0:
            if self.enable_structural_brp_plasticity:
                w_op_eff = self.op_orig_w * self.op_mult + (self.op_brp_labile + self.op_brp_cons) * self.op_q_unit
            else:
                w_op_eff = self.op_orig_w * self.op_mult
        else:
            w_op_eff = self.op_orig_w

        if self.n_lal_edges > 0:
            if self.enable_structural_brp_plasticity:
                w_lal_eff = self.lal_orig_w * self.lal_mult + (self.lal_brp_labile + self.lal_brp_cons) * self.lal_q_unit
            else:
                w_lal_eff = self.lal_orig_w * self.lal_mult
        else:
            w_lal_eff = self.lal_orig_w

        if self._all_pan_csr_pos.numel() > 0:
            buf = self._all_pan_w_buf
            sl = self._pan_w_slices
            for name, cnt, w_new in (
                ("cx", self.n_cx_edges, self.cx_orig_w * self.cx_mult if self.n_cx_edges else self.cx_orig_w),
                ("al", self.n_al_edges, self.al_orig_w * self.al_mult if self.n_al_edges else self.al_orig_w),
                ("vnc", self.n_vnc_edges, w_vnc_eff),
                ("fbi", self.n_fbi_edges, self.fbi_orig_w * self.fbi_mult if self.n_fbi_edges else self.fbi_orig_w),
                ("fbe", self.n_fbe_edges, self.fbe_orig_w * self.fbe_mult if self.n_fbe_edges else self.fbe_orig_w),
                ("ka", self.n_ka_edges, self.ka_orig_w * self.ka_mult if self.n_ka_edges else self.ka_orig_w),
                ("op", self.n_op_edges, w_op_eff),
                ("lal", self.n_lal_edges, w_lal_eff),
                ("lal_relay", self.n_lal_relay_edges, self.lal_relay_orig_w * self.lal_relay_mult if self.n_lal_relay_edges else self.lal_relay_orig_w),
                ("lal_inh", self.n_lal_inh_edges, self.lal_inh_orig_w * self.lal_inh_mult if self.n_lal_inh_edges else self.lal_inh_orig_w),
                ("op_inh", self.n_op_inh_edges, self.op_inh_orig_w * self.op_inh_mult if self.n_op_inh_edges else self.op_inh_orig_w),
            ):
                if cnt > 0:
                    s0, s1 = sl[name]
                    buf[s0:s1].copy_(w_new)
            if callable(sync_fn):
                sync_fn(self._all_pan_csr_pos, buf)
            else:
                eng.w_tri_gpu.values().index_copy_(0, self._all_pan_csr_pos, buf)
        if self.op_mn_global_i.numel() > 0 and hasattr(eng, "v_th") and hasattr(eng, "_v_th_base"):
            if hasattr(eng, "_op_vth_shift"):
                eng._op_vth_shift.index_copy_(0, self.op_mn_global_i, self.op_vth_offset.unsqueeze(1))
                if hasattr(eng, "s_para") and hasattr(eng, "para_dv_m_mv"):
                    s_p = torch.clamp(eng.s_para.index_select(0, self.op_mn_global_i), 0.50, 2.00)
                    v_new = (
                        eng._v_th_base.index_select(0, self.op_mn_global_i)
                        + 0.65 * eng.para_dv_m_mv.index_select(0, self.op_mn_global_i)
                        - 4.2 * torch.log(s_p)
                        + self.op_vth_offset.unsqueeze(1)
                    )
                else:
                    v_new = eng._v_th_base.index_select(0, self.op_mn_global_i) + self.op_vth_offset.unsqueeze(1)
                eng.v_th.index_copy_(0, self.op_mn_global_i, v_new)
            else:
                eng.v_th.index_copy_(
                    0,
                    self.op_mn_global_i,
                    eng._v_th_base.index_select(0, self.op_mn_global_i) + self.op_vth_offset.unsqueeze(1),
                )
        return

    @torch.no_grad()
    def reset_state(self, reset_weights: bool = True, *, reseed_rng: bool | None = None) -> None:
        self.cx_r_pre.zero_()
        self.cx_r_post.zero_()
        self.cx_r_pen.zero_()
        self.al_r_pre.zero_()
        self.al_r_post.zero_()
        self.al_r_pam.zero_()
        self.al_r_ppl1.zero_()
        self.al_dishab_trace.zero_()
        self.vnc_r_pre.zero_()
        self.vnc_r_pre_base.zero_()
        self.vnc_ca_mn.zero_()
        self.fbi_r_pre.zero_()
        self.fbi_r_post.zero_()
        self.fbe_r_pre.zero_()
        self.fbe_r_post.zero_()
        self.ka_r_pre.zero_()
        self.op_e_pre.zero_()
        self.op_e_post.zero_()
        self.op_e_mn.zero_()
        self.op_e_post_base.zero_()
        self.op_e_mn_base.zero_()
        self.op_cmd_post.zero_()
        self.op_reaff_post.zero_()
        self.op_z_act.zero_()
        self.op_cmd_mn.zero_()
        self.op_reaff_mn.zero_()
        self.lal_e_pre.zero_()
        self.lal_e_post.zero_()
        self.lal_cmd_post.zero_()
        self.lal_reaff_post.zero_()
        self.lal_z_act.zero_()
        self.lal_babble_ou.zero_()
        self.lal_relay_e_pre.zero_()
        self.lal_inh_e_pre.zero_()
        self.op_inh_e_pre.zero_()
        self._pre_brp_used.zero_()
        self._op_in_mn_expand.fill_(1.0)
        self._op_inh_mn_expand.fill_(1.0)
        if reset_weights:
            self._pam_ema_l_t.zero_()
            self._pam_ema_r_t.zero_()
            self._ppl1_ema_l_t.zero_()
            self._ppl1_ema_r_t.zero_()
            self._dan_ema_ready_t.zero_()
            self._dan_warmup_rem_t.fill_(300.0)
        else:
            # Preserve tonic DAN EMA baselines across episode resets to prevent phantom negative RPE dips
            if self.pam_global_i.numel() > 0:
                self.al_r_pam.copy_(torch.where(self._pam_is_r_mask > 0.5, self._pam_ema_r_t, self._pam_ema_l_t))
            if self.ppl1_global_i.numel() > 0:
                self.al_r_ppl1.copy_(torch.where(self._ppl1_is_r_mask > 0.5, self._ppl1_ema_r_t, self._ppl1_ema_l_t))
        self._last_r_val_l_t.zero_()
        self._last_r_val_r_t.zero_()
        self._last_arousal_gain_t.fill_(1.0)
        self._leg_move_reaff_6.zero_()
        self._leg_hold_reaff_6.zero_()
        self._leg_contact_ema_6.zero_()
        self._leg_contact_base_6.zero_()
        self._leg_tarsal_sw_6.zero_()
        self._leg_tarsal_bt_6.zero_()
        self._leg_r_val_6.zero_()
        self.an_reaff_lr.zero_()
        self.home_vec_xy.zero_()
        self.pfl_rates_3.zero_()
        self.pi_food_state.zero_()
        self.cx_cue_weights[0] = 1.0
        self.cx_cue_weights[1] = 0.0
        self.cx_cue_weights[2] = 0.0
        self.cx_sky_grad_weight.zero_()
        self.cx_dark_drift_ou.zero_()
        self.cx_bump_phase_est[0] = 1.0
        self.cx_bump_phase_est[1] = 0.0
        self.pfna_wind_vec_allo.zero_()
        self._cx_bump_seeded = False
        self._wind_ref_rad = None
        do_reseed = reset_weights if reseed_rng is None else bool(reseed_rng)
        if do_reseed:
            self.cx_rng.manual_seed(self._cx_seed)
            if self._cg_babble_rng is not None:
                self._cg_babble_rng.manual_seed(self._cx_seed + 1)
        self._step_count = 0
        self._last_cx_gate = float(self.params["cx_gate_base"])
        if self._last_cx_gate_t is not None:
            self._last_cx_gate_t.fill_(self._last_cx_gate)
        else:
            self._last_cx_gate_t = torch.full((), self._last_cx_gate, dtype=self.cx_mult.dtype, device=self.device)
        self._last_fb_valence = 0.0
        self._last_fb_valence_t.zero_()
        self._last_op_valence = 0.0
        self._last_lal_valence = 0.0

        if reset_weights:
            self.cx_mult.fill_(1.0)
            self.al_mult.fill_(1.0)
            self.vnc_mult.fill_(1.0)
            self.fbi_mult.fill_(1.0)
            self.fbe_mult.fill_(1.0)
            self.ka_mult.fill_(1.0)
            self.op_mult.fill_(1.0)
            self.op_vth_offset.zero_()
            self.op_mn_cons_tag.zero_()
            self.lal_mult.fill_(1.0)
            self.lal_relay_mult.fill_(1.0)
            self.op_in_mn_mult.fill_(1.0)
            self.op_inh_mn_mult.fill_(1.0)
            self.lal_inh_mult.fill_(1.0)
            self.op_inh_mult.fill_(1.0)
            self.op_brp_labile.zero_()
            self.op_brp_cons.zero_()
            self.op_cons_tag.zero_()
            self.lal_brp_labile.zero_()
            self.lal_brp_cons.zero_()
            self.lal_cons_tag.zero_()
            self._push_weights_to_engine(self._engine)
        else:
            # Re-apply persisted plastic weights & intrinsic op_vth_offset after engine.reset_state()
            self._push_weights_to_engine(self._engine)
        self._last_metrics["updated"] = 0.0

    @staticmethod
    def _sample_activity(sp_1d: torch.Tensor, gr_1d: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return sp_1d.index_select(0, idx) + gr_1d.index_select(0, idx)

    @torch.no_grad()
    def _run_pan_step_core_cg(
        self,
        eng: Any,
        *,
        do_update: bool,
        has_ka_da: bool,
        has_vel: bool,
        has_wind: bool,
    ) -> None:
        """Zero-sync, RNG-free 1 ms Pan-CNS plasticity core safe for `torch.cuda.CUDAGraph`."""
        p = self.params
        dt_s_1 = self.dt_ms * 1e-3
        sc = self._cg_scalars
        ext_d_t = sc[0]
        v_fwd_t = sc[1]
        v_lat_t = sc[2]
        sugar_t = sc[3]
        c_vis_t = sc[4]
        c_pol_t = sc[5]
        cues_spec_t = sc[6]
        babble_ns_t = sc[7]
        oa_bath_t = sc[8]
        ht_bath_t = sc[9]
        sig_b_t = sc[10]
        tarsal_sw_t = sc[11:17]
        tarsal_bt_t = sc[17:23]
        wind_fwd_t = sc[23]
        wind_lat_t = sc[24]
        c_sky_t = self._cg_sky_t.clamp(0.0, 1.0)
        z0 = self._zero_scalar
        o1 = self._one_scalar
        rs = self._rate_scale_hz
        sp_1d_live = eng.last_spikes

        c_wind_t = (torch.hypot(wind_fwd_t, wind_lat_t) / 0.25).clamp(0.0, 1.0) if has_wind else z0
        r_pol = 2.8 * c_pol_t
        r_vis = (1.0 * c_vis_t) / (1.0 + 2.4 * c_pol_t)
        r_wind = 1.45 * c_wind_t
        r_sky = torch.where(c_sky_t > 0.05, 1.85 * c_sky_t, z0)
        r_tot = r_vis + r_pol + r_wind + r_sky
        has_rt = r_tot > 1e-4
        inv_rt = r_tot.clamp_min(1e-4).reciprocal()
        q_c = self._q_cx_cue
        upd_cues = (cues_spec_t > 0.5) | (c_sky_t > 0.05) | (c_wind_t > 0.08)
        w_v_t = torch.where(has_rt, r_vis * inv_rt, z0)
        w_p_t = torch.where(has_rt, r_pol * inv_rt, z0)
        w_w_t = torch.where(has_rt, r_wind * inv_rt, z0)
        w_s_t = torch.where(has_rt, r_sky * inv_rt, z0)
        self.cx_cue_weights[0] = torch.where(upd_cues, q_c * self.cx_cue_weights[0] + (1.0 - q_c) * w_v_t, self.cx_cue_weights[0])
        self.cx_cue_weights[1] = torch.where(upd_cues, q_c * self.cx_cue_weights[1] + (1.0 - q_c) * w_p_t, self.cx_cue_weights[1])
        self.cx_cue_weights[2] = torch.where(upd_cues, q_c * self.cx_cue_weights[2] + (1.0 - q_c) * w_w_t, self.cx_cue_weights[2])
        self.cx_sky_grad_weight[0] = torch.where(upd_cues, q_c * self.cx_sky_grad_weight[0] + (1.0 - q_c) * w_s_t, q_c * self.cx_sky_grad_weight[0])

        self.cx_dark_drift_ou.mul_(self._q_cx_ou)
        if self.epg_global_i.numel() > 0 and hasattr(eng, "_epg_trace"):
            epg_act = eng._epg_trace
            epg_tot_t = epg_act.sum()
            epg_safe_t = epg_tot_t.clamp_min(1e-6)
            ex_t = (epg_act * self.epg_cos).sum() / epg_safe_t
            ey_t = (epg_act * self.epg_sin).sum() / epg_safe_t
            e_str_t = torch.hypot(ex_t, ey_t)
            e_norm_t = e_str_t.clamp_min(1e-6)
            valid_bump = (epg_tot_t > 0.15) & (e_str_t > 0.15)
            e_unit = torch.stack((ex_t, ey_t)) / e_norm_t
            q_ph = self._q_cx_phase
            blended = q_ph * self.cx_bump_phase_est + (1.0 - q_ph) * e_unit
            b_norm = torch.hypot(blended[0], blended[1])
            normed = torch.where(b_norm > 1e-5, blended / b_norm.clamp_min(1e-6), self.cx_bump_phase_est)
            cand = torch.where(self._cx_bump_seeded_t, normed, e_unit)
            self.cx_bump_phase_est.copy_(torch.where(valid_bump, cand, self.cx_bump_phase_est))
            self._cx_bump_seeded_t.logical_or_(valid_bump)
            has_epg_g = (epg_tot_t > 1e-6) & (e_str_t > 1e-5)
            ec_hd = torch.where(has_epg_g, ex_t / e_norm_t, o1)
            es_hd = torch.where(has_epg_g, ey_t / e_norm_t, z0)
        else:
            ec_hd = o1
            es_hd = z0

        self.pfna_wind_vec_allo.mul_(self._q_pfna_wind)
        if has_wind:
            g_pfn_base_w = float(p.get("pfn_base_carrier_ns", 0.35))
            wg = float(p["pfn_wind_gain_ns"])
            w_p45 = 0.70710678 * (wind_fwd_t + wind_lat_t)
            w_m45 = 0.70710678 * (wind_fwd_t - wind_lat_t)
            g_al = (g_pfn_base_w + wg * torch.relu(w_p45)).clamp_max(5.5)
            g_ar = (g_pfn_base_w + wg * torch.relu(w_m45)).clamp_max(5.5)
            if self.pfna_l.numel() > 0:
                eng._ext_ge.index_add_(0, self.pfna_l, g_al.expand(self.pfna_l.numel()).unsqueeze(1))
            if self.pfna_r.numel() > 0:
                eng._ext_ge.index_add_(0, self.pfna_r, g_ar.expand(self.pfna_r.numel()).unsqueeze(1))
            if self.lnoa_l.numel() > 0:
                eng._ext_ge.index_add_(0, self.lnoa_l, (0.75 * wg * torch.relu(w_p45)).clamp_max(4.0).expand(self.lnoa_l.numel()).unsqueeze(1))
            if self.lnoa_r.numel() > 0:
                eng._ext_ge.index_add_(0, self.lnoa_r, (0.75 * wg * torch.relu(w_m45)).clamp_max(4.0).expand(self.lnoa_r.numel()).unsqueeze(1))
            wx_allo = wind_fwd_t * ec_hd - wind_lat_t * es_hd
            wy_allo = wind_fwd_t * es_hd + wind_lat_t * ec_hd
            self.pfna_wind_vec_allo.add_(torch.stack((wx_allo, wy_allo)), alpha=1.0 - self._q_pfna_wind)
        if has_vel:
            g_pfn_base = float(p.get("pfn_base_carrier_ns", 0.35))
            vg_d = float(p["pfn_vel_gain_ns"])
            vg_v = float(p.get("pfnv_vel_gain_ns", 2.0 * vg_d))
            proj_p45 = 0.70710678 * (v_fwd_t + v_lat_t)
            proj_m45 = 0.70710678 * (v_fwd_t - v_lat_t)
            for idx_q, amp_q in (
                (self.pfnd_l, g_pfn_base + vg_d * torch.relu(proj_p45)),
                (self.pfnd_r, g_pfn_base + vg_d * torch.relu(proj_m45)),
                (self.pfnv_l, g_pfn_base + vg_v * torch.relu(-proj_p45)),
                (self.pfnv_r, g_pfn_base + vg_v * torch.relu(-proj_m45)),
            ):
                if idx_q.numel() > 0:
                    eng._ext_ge.index_add_(0, idx_q, amp_q.expand(idx_q.numel()).unsqueeze(1))
            tau_pi = max(10.0, float(p.get("pi_tau_s", 300.0)))
            vx_comp = v_fwd_t * ec_hd - v_lat_t * es_hd
            vy_comp = v_fwd_t * es_hd + v_lat_t * ec_hd
            self.home_vec_xy.mul_(1.0 - dt_s_1 / tau_pi).add_(torch.stack((vx_comp, vy_comp)), alpha=dt_s_1)

        hi_sug = sugar_t >= 0.25
        lo_sug = sugar_t < 0.05
        self.home_vec_xy.copy_(torch.where(hi_sug, self.home_vec_xy * self._q_pi_zero, self.home_vec_xy))
        pf0_hi = self.pi_food_state[0] * self._q_pi_food_charge + (1.0 - self._q_pi_food_charge)
        pf0_lo = self.pi_food_state[0] * self._q_pi_food_decay
        self.pi_food_state[0] = torch.where(hi_sug, pf0_hi, pf0_lo)
        h_norm = torch.hypot(self.home_vec_xy[0], self.home_vec_xy[1])
        ex_thresh = float(p["pi_excursion_thresh"])
        arm_home = (pf0_lo > 0.15) & (h_norm >= ex_thresh)
        disarm_home = (h_norm < 0.06) | (pf0_lo <= 0.15)
        pf1_lo = torch.where(disarm_home, z0, torch.where(arm_home, o1, self.pi_food_state[1]))
        self.pi_food_state[1] = torch.where(hi_sug, z0, torch.where(lo_sug, pf1_lo, z0))

        q_pfl = self._q_pfl_rate
        r_l_now = (sp_1d_live.index_select(0, self.pfl3_l) * self.pfl3_l_col_w).sum() * rs if self.pfl3_l.numel() > 0 else z0
        r_r_now = (sp_1d_live.index_select(0, self.pfl3_r) * self.pfl3_r_col_w).sum() * rs if self.pfl3_r.numel() > 0 else z0
        r_2_now = sp_1d_live.index_select(0, self.pfl2_global_i).mean() * rs if self.pfl2_global_i.numel() > 0 else z0
        self.pfl_rates_3.mul_(q_pfl).add_(torch.stack((r_l_now, r_r_now, r_2_now)), alpha=1.0 - q_pfl)

        sp_1d = eng.last_spikes
        gr_1d = eng.graded_release
        if self.n_cx_edges > 0:
            self.cx_r_pre.mul_(self._q_cx_pre).add_(self._sample_activity(sp_1d, gr_1d, self.cx_pre_global), alpha=(1.0 - self._q_cx_pre) * rs)
            self.cx_r_post.mul_(self._q_cx_post).add_(self._sample_activity(sp_1d, gr_1d, self.cx_post_global), alpha=(1.0 - self._q_cx_post) * rs)
            if self.pen_global_i.numel() > 0:
                self.cx_r_pen.mul_(self._q_cx_pen).add_(self._sample_activity(sp_1d, gr_1d, self.pen_global_i), alpha=(1.0 - self._q_cx_pen) * rs)
        if self.pam_global_i.numel() > 0:
            self.al_r_pam.mul_(self._q_al_dan).add_(sp_1d.index_select(0, self.pam_global_i), alpha=(1.0 - self._q_al_dan) * rs)
        if self.ppl1_global_i.numel() > 0:
            self.al_r_ppl1.mul_(self._q_al_dan).add_(sp_1d.index_select(0, self.ppl1_global_i), alpha=(1.0 - self._q_al_dan) * rs)
        if self.n_al_edges > 0:
            self.al_r_pre.mul_(self._q_al_trace).add_(self._sample_activity(sp_1d, gr_1d, self.al_pre_global), alpha=(1.0 - self._q_al_trace) * rs)
            self.al_r_post.mul_(self._q_al_trace).add_(self._sample_activity(sp_1d, gr_1d, self.al_post_global), alpha=(1.0 - self._q_al_trace) * rs)
            k_h = p["gpcr_k_half"]
            oa_eff = eng.c_oa_vuma1 + oa_bath_t
            ht_al_eff = eng.c_5ht_al + ht_bath_t
            oa_m = oa_eff / (k_h + oa_eff)
            ht_m = 0.5 * (ht_al_eff / (k_h + ht_al_eff))
            dan_thresh = p["al_dan_thresh_hz"]
            dan_scale = p["al_dan_scale_hz"]
            dan_surge = z0
            if self.al_r_pam.numel() > 0:
                dan_surge = dan_surge + (self.al_r_pam.mean() - dan_thresh).clamp_min(0.0) / dan_scale
            if self.al_r_ppl1.numel() > 0:
                dan_surge = dan_surge + (self.al_r_ppl1.mean() - dan_thresh).clamp_min(0.0) / dan_scale
            drive_d = oa_m + ht_m + dan_surge + ext_d_t
            self.al_dishab_trace.mul_(self._q_al_dishab).add_(drive_d, alpha=1.0 - self._q_al_dishab)
            self.al_dishab_trace.copy_(torch.where(ext_d_t > 0.0, torch.maximum(self.al_dishab_trace, drive_d), self.al_dishab_trace))
        if self.n_vnc_edges > 0:
            sp_vnc_pre = self._sample_activity(sp_1d, gr_1d, self.vnc_pre_global)
            self.vnc_r_pre.mul_(self._q_vnc_pre).add_(sp_vnc_pre, alpha=(1.0 - self._q_vnc_pre) * rs)
            self.vnc_r_pre_base.mul_(self._q_post_base).add_(sp_vnc_pre, alpha=(1.0 - self._q_post_base) * rs)
            self.vnc_ca_mn.mul_(self._q_vnc_ca).add_(self._sample_activity(sp_1d, gr_1d, self.vnc_post_global), alpha=(1.0 - self._q_vnc_ca) * rs)
        if self.n_fbi_edges > 0:
            self.fbi_r_pre.mul_(self._q_fb_trace).add_(self._sample_activity(sp_1d, gr_1d, self.fbi_pre_global), alpha=(1.0 - self._q_fb_trace) * rs)
            self.fbi_r_post.mul_(self._q_fb_trace).add_(self._sample_activity(sp_1d, gr_1d, self.fbi_post_global), alpha=(1.0 - self._q_fb_trace) * rs)
        if self.n_fbe_edges > 0:
            self.fbe_r_pre.mul_(self._q_fb_trace).add_(self._sample_activity(sp_1d, gr_1d, self.fbe_pre_global), alpha=(1.0 - self._q_fb_trace) * rs)
            self.fbe_r_post.mul_(self._q_fb_trace).add_(self._sample_activity(sp_1d, gr_1d, self.fbe_post_global), alpha=(1.0 - self._q_fb_trace) * rs)
        if self.n_ka_edges > 0:
            self.ka_r_pre.mul_(self._q_fb_trace).add_(sp_1d.index_select(0, self.ka_pre_global), alpha=(1.0 - self._q_fb_trace) * rs)

        if self.n_lal_post > 0:
            self.lal_babble_ou.mul_(self._q_babble).add_(self._cg_babble_z[: self.n_lal_post] * sig_b_t)
            g_bab = torch.relu(self.lal_babble_ou - 1.55) * babble_ns_t
            eng._ext_ge.index_add_(0, self.lal_post_global, g_bab.unsqueeze(1))

        if self.an_l_idx.numel() > 0 or self.an_r_idx.numel() > 0:
            r_an_l = sp_1d.index_select(0, self.an_l_idx).mean() * rs if self.an_l_idx.numel() > 0 else z0
            r_an_r = sp_1d.index_select(0, self.an_r_idx).mean() * rs if self.an_r_idx.numel() > 0 else z0
            self.an_reaff_lr[0] = self._q_reaff * self.an_reaff_lr[0] + (1.0 - self._q_reaff) * (r_an_l / (r_an_l + 15.0))
            self.an_reaff_lr[1] = self._q_reaff * self.an_reaff_lr[1] + (1.0 - self._q_reaff) * (r_an_r / (r_an_r + 15.0))
            if self.enable_lal_dn_plasticity:
                if self.dan_l_idx.numel() > 0:
                    eng._ext_ge.index_add_(0, self.dan_l_idx, (0.18 * self.an_reaff_lr[0]).expand(self.dan_l_idx.numel()).unsqueeze(1))
                if self.dan_r_idx.numel() > 0:
                    eng._ext_ge.index_add_(0, self.dan_r_idx, (0.18 * self.an_reaff_lr[1]).expand(self.dan_r_idx.numel()).unsqueeze(1))

        if self.n_op_edges > 0:
            sp_op_pre = self._sample_activity(sp_1d, gr_1d, self.op_pre_global)
            sp_op_post = self._sample_activity(sp_1d, gr_1d, self.op_post_global)
            self.op_e_pre.mul_(self._q_op_elig).add_(sp_op_pre, alpha=(1.0 - self._q_op_elig) * rs)
            self.op_e_post.mul_(self._q_op_elig).add_(sp_op_post, alpha=(1.0 - self._q_op_elig) * rs)
            self.op_e_post_base.mul_(self._q_post_base).add_(sp_op_post, alpha=(1.0 - self._q_post_base) * rs)
            self.op_reaff_post.mul_(self._q_reaff).add_(self.op_cmd_post, alpha=1.0 - self._q_reaff)
            sp_op_cl = sp_op_post.clamp(0.0, 1.0)
            self.op_cmd_post.copy_(torch.maximum(self.op_cmd_post * self._q_reaff, sp_op_cl))
            sw_op = torch.maximum(sp_op_cl, ((self.op_cmd_post - 0.55) / 0.45).clamp(0.0, 1.0))
            up_op_r = self._rutabaga_gate(self.op_e_pre, p["op_rate_half_hz"])
            self.op_z_act.mul_(self._q_reaff_elig)
            self.op_z_act.copy_(torch.maximum(self.op_z_act, up_op_r.index_select(0, self.op_edge_pre) * sw_op.index_select(0, self.op_edge_post)))
        if self.op_mn_global_i.numel() > 0:
            sp_mn = sp_1d.index_select(0, self.op_mn_global_i)
            self.op_e_mn.mul_(self._q_op_elig).add_(sp_mn, alpha=(1.0 - self._q_op_elig) * rs)
            self.op_e_mn_base.mul_(self._q_post_base).add_(sp_mn, alpha=(1.0 - self._q_post_base) * rs)
            self.op_reaff_mn.mul_(self._q_reaff).add_(self.op_cmd_mn, alpha=1.0 - self._q_reaff)
            self.op_cmd_mn.copy_(torch.maximum(self.op_cmd_mn * self._q_reaff, sp_mn.clamp(0.0, 1.0)))
        if self.n_lal_edges > 0 and self.enable_lal_dn_plasticity:
            sp_lp = self._sample_activity(sp_1d, gr_1d, self.lal_pre_global)
            sp_ld = sp_1d.index_select(0, self.lal_post_global)
            self.lal_e_pre.mul_(self._q_reaff_elig).add_(sp_lp, alpha=(1.0 - self._q_reaff_elig) * rs)
            self.lal_e_post.mul_(self._q_reaff_elig).add_(sp_ld, alpha=(1.0 - self._q_reaff_elig) * rs)
            self.lal_reaff_post.mul_(self._q_reaff).add_(self.lal_cmd_post, alpha=1.0 - self._q_reaff)
            sp_ld_cl = sp_ld.clamp(0.0, 1.0)
            self.lal_cmd_post.copy_(torch.maximum(self.lal_cmd_post * self._q_reaff, sp_ld_cl))
            sw_ld = torch.maximum(sp_ld_cl, ((self.lal_cmd_post - 0.55) / 0.45).clamp(0.0, 1.0))
            up_l_r = self._rutabaga_gate(self.lal_e_pre, p["lal_rate_half_hz"])
            self.lal_z_act.mul_(self._q_reaff_elig)
            self.lal_z_act.copy_(torch.maximum(self.lal_z_act, up_l_r.index_select(0, self.lal_edge_pre) * sw_ld.index_select(0, self.lal_edge_post)))
        self._update_v153_extra_traces(sp_1d, gr_1d, rs, tarsal_sw_t, tarsal_bt_t)

        if do_update:
            self._apply_circuit_updates(eng, valence_override=None, ka_local_da=(self._cg_ka_da[: self.n_kc_table] if has_ka_da else None))
            self._push_weights_to_engine(eng)

    @staticmethod
    def _rutabaga_gate(x: torch.Tensor, k_half: float) -> torch.Tensor:
        """Rutabaga/Dunce supralinear Hill (n=2) coincidence gate with 8% basal foot for sparse pathways."""
        xp = x.clamp_min(0.0)
        kf = max(1e-4, float(k_half))
        u1 = xp / (xp + kf)
        x2 = xp * xp
        u2 = x2 / (x2 + kf * kf)
        return 0.08 * u1 + 0.92 * u2

    @torch.no_grad()
    def _update_v153_extra_traces(
        self,
        sp_1d: torch.Tensor,
        gr_1d: torch.Tensor,
        rs: float,
        tarsal_sw_6: torch.Tensor | None = None,
        tarsal_bt_6: torch.Tensor | None = None,
    ) -> None:
        """Shared zero-sync v1.5.3 trace updater (used identically by CUDAGraph & eager paths)."""
        if self.enable_multihop_and_disinh_plasticity:
            if self.n_lal_relay_pre > 0 and self.enable_lal_dn_plasticity:
                self.lal_relay_e_pre.mul_(self._q_reaff_elig).add_(
                    self._sample_activity(sp_1d, gr_1d, self.lal_relay_pre_global),
                    alpha=(1.0 - self._q_reaff_elig) * rs,
                )
            if self.n_lal_inh_pre > 0 and self.enable_lal_dn_plasticity:
                self.lal_inh_e_pre.mul_(self._q_reaff_elig).add_(
                    self._sample_activity(sp_1d, gr_1d, self.lal_inh_pre_global),
                    alpha=(1.0 - self._q_reaff_elig) * rs,
                )
            if self.n_op_inh_pre > 0 and self.enable_operant_vnc:
                self.op_inh_e_pre.mul_(self._q_op_elig).add_(
                    self._sample_activity(sp_1d, gr_1d, self.op_inh_pre_global),
                    alpha=(1.0 - self._q_op_elig) * rs,
                )

        # Endogenous 6-leg proprioceptive move (FeCO Hook/Club) & hold (CS_load + SNta) receipts
        qm = self._q_leg_move
        qb = self._q_post_base
        for li in range(6):
            mv_idx = self._sn_move_idx_6[li]
            ct_idx = self._sn_contact_idx_6[li]
            if mv_idx.numel() > 0:
                r_mv = sp_1d.index_select(0, mv_idx).mean() * rs
                self._leg_move_reaff_6[li] = qm * self._leg_move_reaff_6[li] + (1.0 - qm) * r_mv
            if ct_idx.numel() > 0:
                r_ct = sp_1d.index_select(0, ct_idx).mean() * rs
                self._leg_contact_ema_6[li] = qm * self._leg_contact_ema_6[li] + (1.0 - qm) * r_ct
                self._leg_contact_base_6[li] = qb * self._leg_contact_base_6[li] + (1.0 - qb) * r_ct
                self._leg_hold_reaff_6[li] = torch.clamp(
                    (self._leg_contact_ema_6[li] - 1.15 * self._leg_contact_base_6[li]) / 12.0, 0.0, 1.0
                )

        qt = self._q_leg_tarsal
        self._leg_tarsal_sw_6.mul_(qt)
        self._leg_tarsal_bt_6.mul_(qt)
        if tarsal_sw_6 is not None:
            self._leg_tarsal_sw_6.copy_(torch.maximum(self._leg_tarsal_sw_6, tarsal_sw_6.clamp(0.0, 1.0)))
        if tarsal_bt_6 is not None:
            self._leg_tarsal_bt_6.copy_(torch.maximum(self._leg_tarsal_bt_6, tarsal_bt_6.clamp(0.0, 1.0)))

    @torch.no_grad()
    def _capture_pan_cuda_graph(self, eng: Any, cg_key: tuple[Any, ...]) -> bool:
        do_update, has_ka_da, has_vel, has_wind = bool(cg_key[0]), bool(cg_key[1]), bool(cg_key[2]), bool(cg_key[3])
        t_names = (
            "cx_r_pre", "cx_r_post", "cx_r_pen", "cx_mult", "cx_cue_weights", "cx_sky_grad_weight",
            "cx_dark_drift_ou", "cx_bump_phase_est", "pfna_wind_vec_allo", "_cx_bump_seeded_t",
            "al_r_pre", "al_r_post", "al_r_pam", "al_r_ppl1", "al_dishab_trace", "al_mult",
            "vnc_r_pre", "vnc_r_pre_base", "vnc_ca_mn", "vnc_mult",
            "fbi_r_pre", "fbi_r_post", "fbi_mult", "fbe_r_pre", "fbe_r_post", "fbe_mult",
            "ka_r_pre", "ka_mult",
            "op_e_pre", "op_e_post", "op_e_mn", "op_e_post_base", "op_e_mn_base",
            "op_cmd_post", "op_reaff_post", "op_z_act",
            "op_cmd_mn", "op_reaff_mn", "op_mult", "op_vth_offset", "op_mn_cons_tag",
            "lal_e_pre", "lal_e_post", "lal_cmd_post", "lal_reaff_post", "lal_z_act", "lal_babble_ou", "lal_mult",
            "lal_relay_e_pre", "lal_relay_mult", "op_in_mn_mult", "_op_in_mn_expand", "op_inh_mn_mult", "_op_inh_mn_expand",
            "lal_inh_e_pre", "lal_inh_mult", "op_inh_e_pre", "op_inh_mult",
            "op_brp_labile", "op_brp_cons", "op_cons_tag",
            "lal_brp_labile", "lal_brp_cons", "lal_cons_tag", "_pre_brp_used", "_all_pan_w_buf",
            "_pam_ema_l_t", "_pam_ema_r_t", "_ppl1_ema_l_t", "_ppl1_ema_r_t", "_dan_ema_ready_t", "_dan_warmup_rem_t",
            "_last_r_val_l_t", "_last_r_val_r_t", "_last_arousal_gain_t",
            "_leg_move_reaff_6", "_leg_hold_reaff_6", "_leg_contact_ema_6", "_leg_contact_base_6",
            "_leg_tarsal_sw_6", "_leg_tarsal_bt_6", "_leg_r_val_6",
            "an_reaff_lr", "home_vec_xy", "pfl_rates_3", "pi_food_state", "_last_fb_valence_t", "_last_cx_gate_t",
            "_cx_row_sum_buf", "_fbi_row_sum_buf", "_fbe_row_sum_buf", "_lal_relay_row_sum_buf",
        )
        snaps = {k: getattr(self, k).clone() for k in t_names if hasattr(self, k) and isinstance(getattr(self, k), torch.Tensor)}
        snap_ext_ge = eng._ext_ge.clone()
        snap_v_th = eng.v_th.clone() if (do_update and hasattr(eng, "v_th")) else None
        snap_op_vth = eng._op_vth_shift.clone() if (do_update and hasattr(eng, "_op_vth_shift")) else None
        snap_w_tri = eng.w_tri_gpu.values().clone() if do_update else None
        dt_tree = getattr(eng, "_dendrite_tree", None)
        snap_tree_vals = dt_tree.w_branch_spmv.values().clone() if (do_update and dt_tree is not None) else None
        try:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run_pan_step_core_cg(eng, do_update=do_update, has_ka_da=has_ka_da, has_vel=has_vel, has_wind=has_wind)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._run_pan_step_core_cg(eng, do_update=do_update, has_ka_da=has_ka_da, has_vel=has_vel, has_wind=has_wind)
            self._cg_step_map[cg_key] = g
            ok = True
        except RuntimeError:
            self._cg_step_map.clear()
            self._cg_failed = True
            ok = False
        finally:
            for k, v in snaps.items():
                getattr(self, k).copy_(v)
            eng._ext_ge.copy_(snap_ext_ge)
            if snap_v_th is not None:
                eng.v_th.copy_(snap_v_th)
            if snap_op_vth is not None:
                eng._op_vth_shift.copy_(snap_op_vth)
            if snap_w_tri is not None:
                eng.w_tri_gpu.values().copy_(snap_w_tri)
            if snap_tree_vals is not None and dt_tree is not None:
                dt_tree.w_branch_spmv.values().copy_(snap_tree_vals)
        return ok

    @torch.no_grad()
    def step_1ms(
        self,
        engine: Any | None = None,
        *,
        dishabituate_signal: float = 0.0,
        valence_override: float | None = None,
        v_fwd: float = 0.0,
        v_lat: float = 0.0,
        homing_gate: float = 0.0,
        sugar_input: float = 0.0,
        visual_contrast: float | None = None,
        visual_landmark_rad: float | None = None,
        sky_pol_degree: float | None = None,
        sky_pol_angle_rad: float | None = None,
        sky_grad_degree: float = 0.0,
        sky_grad_deg_t: torch.Tensor | None = None,
        sky_grad_angle_rad: float | None = None,
        home_vec_xy: Any = None,
        ka_local_da: torch.Tensor | None = None,
        wind_fwd: float = 0.0,
        wind_lat: float = 0.0,
        wind_upwind_gate: float = 0.0,
        tarsal_sweet_6: np.ndarray | Sequence[float] | None = None,
        tarsal_bitter_6: np.ndarray | Sequence[float] | None = None,
        is_sleeping: bool = False,
        return_metrics: bool = True,
    ) -> dict[str, float]:
        """Advance all 5 Pan-CNS plasticity circuits using strictly causal connectome activity (no analytical CX/DN bypasses)."""
        eng = self._engine if engine is None else engine
        p = self.params
        dt_s_1 = self.dt_ms * 1e-3
        w_fwd_in = float(wind_fwd)
        w_lat_in = float(wind_lat)
        has_wind = math.hypot(w_fwd_in, w_lat_in) > 0.02

        # Zero-sync Win32-safe dual CUDA Graph fast path
        if (
            self.use_cuda_graph
            and (not self._cg_failed)
            and self.device.type == "cuda"
            and (not self._frozen)
            and eng is not None
            and valence_override is None
            and (not return_metrics)
            and (not bool(getattr(eng, "_has_ext_presyn_block", False)))
            and (ka_local_da is None or (isinstance(ka_local_da, torch.Tensor) and ka_local_da.numel() == self.n_kc_table))
            and (not torch.cuda.is_current_stream_capturing())
        ):
            v_fwd_f = float(v_fwd)
            v_lat_f = float(v_lat)
            has_vel = (abs(v_fwd_f) > 1e-4) or (abs(v_lat_f) > 1e-4)
            c_vis = 0.0 if visual_contrast is None else max(0.0, min(1.0, float(visual_contrast)))
            c_pol = 0.0 if sky_pol_degree is None else max(0.0, min(1.0, float(sky_pol_degree)))
            if visual_landmark_rad is not None and visual_contrast is None:
                c_vis = 1.0
            if sky_pol_angle_rad is not None and sky_pol_degree is None:
                c_pol = 1.0
            cues_spec = (
                (visual_contrast is not None)
                or (visual_landmark_rad is not None)
                or (sky_pol_degree is not None)
                or (sky_pol_angle_rad is not None)
            )
            babble_on = (
                (not is_sleeping)
                and self.exploration_babble_ns > 0.0
                and self.n_lal_post > 0
                and bool(getattr(eng, "enable_ou_noise", False))
                and float(getattr(eng, "ou_noise_scale", 0.0)) > 0.0
            )
            if babble_on:
                torch.randn(self.n_lal_post, dtype=torch.float32, device=self.device, generator=self._cg_babble_rng, out=self._cg_babble_z[: self.n_lal_post])
                babble_ns_eff = float(self.exploration_babble_ns)
                sig_b_eff = math.sqrt(max(0.0, 1.0 - self._q_babble * self._q_babble))
            else:
                babble_ns_eff = 0.0
                sig_b_eff = 0.0
            has_ka_da = (not is_sleeping) and (ka_local_da is not None)
            self._step_count += 1
            do_update = (not is_sleeping) and ((self._step_count % self.update_interval_ms) == 0)
            if has_ka_da and do_update:
                self._cg_ka_da[: self.n_kc_table].copy_(ka_local_da.reshape(-1).to(device=self.device, dtype=torch.float32))
            sc = self._cg_scalars_cpu
            sc[0] = max(0.0, float(dishabituate_signal))
            sc[1] = v_fwd_f
            sc[2] = v_lat_f
            sc[3] = max(0.0, float(sugar_input))
            sc[4] = c_vis
            sc[5] = c_pol
            sc[6] = 1.0 if cues_spec else 0.0
            sc[7] = babble_ns_eff
            sc[8] = max(0.0, float(getattr(eng, "pharm_oa_bath", 0.0)))
            sc[9] = max(0.0, float(getattr(eng, "pharm_5ht_bath", 0.0)))
            sc[10] = sig_b_eff
            if tarsal_sweet_6 is not None:
                if isinstance(tarsal_sweet_6, torch.Tensor):
                    t_s_cpu = tarsal_sweet_6.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
                    n_s = min(6, int(t_s_cpu.numel()))
                    sc[11:17].zero_()
                    if n_s > 0:
                        sc[11 : 11 + n_s].copy_(t_s_cpu[:n_s])
                else:
                    arr_s = np.asarray(tarsal_sweet_6, dtype=np.float32).ravel()
                    n_s = min(6, int(arr_s.size))
                    sc[11:17].zero_()
                    for _i in range(n_s):
                        sc[11 + _i] = float(arr_s[_i])
            else:
                sc[11:17].zero_()
            if tarsal_bitter_6 is not None:
                if isinstance(tarsal_bitter_6, torch.Tensor):
                    t_b_cpu = tarsal_bitter_6.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
                    n_b = min(6, int(t_b_cpu.numel()))
                    sc[17:23].zero_()
                    if n_b > 0:
                        sc[17 : 17 + n_b].copy_(t_b_cpu[:n_b])
                else:
                    arr_b = np.asarray(tarsal_bitter_6, dtype=np.float32).ravel()
                    n_b = min(6, int(arr_b.size))
                    sc[17:23].zero_()
                    for _i in range(n_b):
                        sc[17 + _i] = float(arr_b[_i])
            else:
                sc[17:23].zero_()
            sc[23] = w_fwd_in if has_wind else 0.0
            sc[24] = w_lat_in if has_wind else 0.0
            sc[25] = 1.0 if is_sleeping else 0.0
            sc[26] = 1.0 if has_wind else 0.0
            self._cg_scalars.copy_(sc, non_blocking=True)
            if sky_grad_deg_t is not None:
                self._cg_sky_t.copy_(sky_grad_deg_t.reshape(()).to(device=self.device, dtype=torch.float32))
            else:
                self._cg_sky_t.fill_(max(0.0, min(1.0, float(sky_grad_degree))))
            dt_tree_cg = getattr(eng, "_dendrite_tree", None)
            w_ptrs = (
                int(eng.w_tri_gpu.values().data_ptr()),
                int(dt_tree_cg.w_branch_spmv.values().data_ptr()) if dt_tree_cg is not None else 0,
                int(eng._ext_ge.data_ptr()),
            )
            if w_ptrs != self._cg_w_ptrs:
                self._cg_step_map.clear()
                self._cg_w_ptrs = w_ptrs
            cg_key = (
                do_update,
                has_ka_da and do_update,
                has_vel,
                has_wind,
                id(eng),
                bool(self.enable_operant_vnc),
                bool(self.foxp_knockout),
                bool(self.enable_lal_dn_plasticity),
                bool(self.enable_opponent_z_wait),
                bool(self.enable_multihop_and_disinh_plasticity),
                bool(self.enable_structural_brp_plasticity),
            )
            g_pan = self._cg_step_map.get(cg_key)
            if g_pan is None:
                if self._capture_pan_cuda_graph(eng, cg_key):
                    g_pan = self._cg_step_map.get(cg_key)
            if g_pan is not None:
                try:
                    g_pan.replay()
                    if has_vel or has_wind or babble_on or (
                        self.enable_lal_dn_plasticity and (self.dan_l_idx.numel() > 0 or self.dan_r_idx.numel() > 0)
                    ):
                        eng._has_ext_input = True
                    return {}
                except RuntimeError:
                    self._cg_step_map.clear()
                    self._cg_failed = True
            self._step_count -= 1

        if sky_grad_deg_t is not None:
            sky_grad_degree = float(sky_grad_deg_t.item())

        # 0. Sensory cue-reliability weights & read-only CX telemetry.
        #    Direct world-angle ER/EPG injections, scalar darkness sustain, analytic PFNa->hDeltaC->FC2,
        #    m_pfn heading pre-multiplication, hDeltaB phasor, home_vec_xy->FC2, and PFL2/3->LAL/DN bypasses
        #    are removed so all CX compass/vector/steering dynamics run through real MaleCNS CSR synapses.
        del sky_grad_angle_rad, home_vec_xy, homing_gate, wind_upwind_gate
        if eng is not None:
            w_fwd_f = float(wind_fwd)
            w_lat_f = float(wind_lat)
            w_spd = math.hypot(w_fwd_f, w_lat_f)
            c_vis = 0.0 if visual_contrast is None else max(0.0, min(1.0, float(visual_contrast)))
            c_pol = 0.0 if sky_pol_degree is None else max(0.0, min(1.0, float(sky_pol_degree)))
            c_sky = max(0.0, min(1.0, float(sky_grad_degree)))
            has_sky = c_sky > 0.05
            c_wind = min(1.0, w_spd / 0.25) if w_spd > 0.02 else 0.0
            cues_specified = (
                (visual_contrast is not None)
                or (visual_landmark_rad is not None)
                or (sky_pol_degree is not None)
                or (sky_pol_angle_rad is not None)
                or has_sky
                or (w_spd > 0.02)
            )
            if visual_landmark_rad is not None and visual_contrast is None:
                c_vis = 1.0
            if sky_pol_angle_rad is not None and sky_pol_degree is None:
                c_pol = 1.0

            if cues_specified:
                r_pol = 2.8 * c_pol
                r_vis = (1.0 * c_vis) / (1.0 + 2.4 * c_pol)
                r_wind = 1.45 * c_wind
                r_sky = (1.85 * c_sky) if has_sky else 0.0
                r_tot = r_vis + r_pol + r_wind + r_sky
                q_c = self._q_cx_cue
                if r_tot > 1e-4:
                    w_v_t = r_vis / r_tot
                    w_p_t = r_pol / r_tot
                    w_w_t = r_wind / r_tot
                    w_s_t = r_sky / r_tot
                else:
                    w_v_t = w_p_t = w_w_t = w_s_t = 0.0
                self.cx_cue_weights[0] = q_c * self.cx_cue_weights[0] + (1.0 - q_c) * w_v_t
                self.cx_cue_weights[1] = q_c * self.cx_cue_weights[1] + (1.0 - q_c) * w_p_t
                self.cx_cue_weights[2] = q_c * self.cx_cue_weights[2] + (1.0 - q_c) * w_w_t
                self.cx_sky_grad_weight[0] = q_c * self.cx_sky_grad_weight[0] + (1.0 - q_c) * w_s_t
            else:
                self.cx_sky_grad_weight.mul_(self._q_cx_cue)

            # Read-only compass phase estimate computed strictly FROM live EPG firing rates (zero injection!)
            self.cx_dark_drift_ou.mul_(self._q_cx_ou)
            self._wind_ref_rad = None
            if self.epg_global_i.numel() > 0 and hasattr(eng, "_epg_trace"):
                epg_act = eng._epg_trace
                epg_tot_t = epg_act.sum()
                epg_safe_t = epg_tot_t.clamp_min(1e-6)
                ex_t = (epg_act * self.epg_cos).sum() / epg_safe_t
                ey_t = (epg_act * self.epg_sin).sum() / epg_safe_t
                e_str_t = torch.hypot(ex_t, ey_t)
                valid_bump = (epg_tot_t > 0.15) & (e_str_t > 0.15)
                e_unit = torch.stack((ex_t, ey_t)) / e_str_t.clamp_min(1e-6)
                q_ph = self._q_cx_phase
                blended = q_ph * self.cx_bump_phase_est + (1.0 - q_ph) * e_unit
                b_norm = torch.hypot(blended[0], blended[1])
                normed = torch.where(b_norm > 1e-5, blended / b_norm.clamp_min(1e-6), self.cx_bump_phase_est)
                cand = torch.where(self._cx_bump_seeded_t, normed, e_unit)
                self.cx_bump_phase_est.copy_(torch.where(valid_bump, cand, self.cx_bump_phase_est))
                self._cx_bump_seeded_t.logical_or_(valid_bump)

            # Body-frame sensory airflow input to LNOa_L/R & PFNa_L/R (zero world-frame rotation injection onto hDeltaC/FC2!)
            q_w = self._q_pfna_wind
            if w_spd > 0.02:
                g_pfn_base_w = float(p.get("pfn_base_carrier_ns", 0.35))
                wg = float(p["pfn_wind_gain_ns"])
                w_p45 = 0.70710678 * (w_fwd_f + w_lat_f)
                w_m45 = 0.70710678 * (w_fwd_f - w_lat_f)
                g_al = min(5.5, g_pfn_base_w + wg * max(0.0, w_p45))
                g_ar = min(5.5, g_pfn_base_w + wg * max(0.0, w_m45))
                if self.pfna_l.numel() > 0:
                    eng.add_external_conductance(self.pfna_l, g_exc_nS=g_al)
                if self.pfna_r.numel() > 0:
                    eng.add_external_conductance(self.pfna_r, g_exc_nS=g_ar)
                if self.lnoa_l.numel() > 0 and w_p45 > 0.0:
                    eng.add_external_conductance(self.lnoa_l, g_exc_nS=min(4.0, 0.75 * wg * w_p45))
                if self.lnoa_r.numel() > 0 and w_m45 > 0.0:
                    eng.add_external_conductance(self.lnoa_r, g_exc_nS=min(4.0, 0.75 * wg * w_m45))
                if self.epg_global_i.numel() > 0 and hasattr(eng, "_epg_trace"):
                    epg_act_w = eng._epg_trace
                    epg_tot_w = epg_act_w.sum()
                    epg_safe_w = epg_tot_w.clamp_min(1e-6)
                    ex_w = (epg_act_w * self.epg_cos).sum() / epg_safe_w
                    ey_w = (epg_act_w * self.epg_sin).sum() / epg_safe_w
                    e_str_w = torch.hypot(ex_w, ey_w)
                    e_norm_w = e_str_w.clamp_min(1e-6)
                    has_epg_w = (epg_tot_w > 1e-6) & (e_str_w > 1e-5)
                    ec_w = torch.where(has_epg_w, ex_w / e_norm_w, self._one_scalar)
                    es_w = torch.where(has_epg_w, ey_w / e_norm_w, self._zero_scalar)
                else:
                    ec_w = self._one_scalar
                    es_w = self._zero_scalar
                wx_allo = w_fwd_f * ec_w - w_lat_f * es_w
                wy_allo = w_fwd_f * es_w + w_lat_f * ec_w
                self.pfna_wind_vec_allo[0] = q_w * self.pfna_wind_vec_allo[0] + (1.0 - q_w) * wx_allo
                self.pfna_wind_vec_allo[1] = q_w * self.pfna_wind_vec_allo[1] + (1.0 - q_w) * wy_allo
            else:
                self.pfna_wind_vec_allo.mul_(q_w)

        # Body-frame translational velocity sensory input to PFNd/PFNv (NO heading pre-multiplication,
        # NO analytic hDeltaB phasor injection, NO home_vec_xy -> FC2 injection, NO PFL2/3 -> LAL/DN bypass!).
        if eng is not None:
            z0 = self._zero_scalar
            o1 = self._one_scalar
            rs = self._rate_scale_hz
            sp_1d_live = eng.last_spikes

            if self.epg_global_i.numel() > 0 and hasattr(eng, "_epg_trace"):
                epg_act_g = eng._epg_trace
                epg_tot_g = epg_act_g.sum()
                epg_safe_g = epg_tot_g.clamp_min(1e-6)
                ex_g = (epg_act_g * self.epg_cos).sum() / epg_safe_g
                ey_g = (epg_act_g * self.epg_sin).sum() / epg_safe_g
                e_str_g = torch.hypot(ex_g, ey_g)
                e_norm_g = e_str_g.clamp_min(1e-6)
                has_epg_g = (epg_tot_g > 1e-6) & (e_str_g > 1e-5)
                ec_hd = torch.where(has_epg_g, ex_g / e_norm_g, o1)
                es_hd = torch.where(has_epg_g, ey_g / e_norm_g, z0)
            else:
                ec_hd = o1
                es_hd = z0

            g_pfn_base = float(p.get("pfn_base_carrier_ns", 0.35))
            v_fwd_f = float(v_fwd)
            v_lat_f = float(v_lat)
            if (abs(v_fwd_f) > 1e-4) or (abs(v_lat_f) > 1e-4):
                vg_d = float(p["pfn_vel_gain_ns"])
                vg_v = float(p.get("pfnv_vel_gain_ns", 2.0 * vg_d))
                proj_p45 = 0.70710678 * (v_fwd_f + v_lat_f)
                proj_m45 = 0.70710678 * (v_fwd_f - v_lat_f)
                for idx_q, amp_q in (
                    (self.pfnd_l, g_pfn_base + vg_d * max(0.0, proj_p45)),
                    (self.pfnd_r, g_pfn_base + vg_d * max(0.0, proj_m45)),
                    (self.pfnv_l, g_pfn_base + vg_v * max(0.0, -proj_p45)),
                    (self.pfnv_r, g_pfn_base + vg_v * max(0.0, -proj_m45)),
                ):
                    if idx_q.numel() > 0:
                        eng.add_external_conductance(idx_q, g_exc_nS=amp_q)

                # Read-only pose displacement telemetry (zero injection onto FC2!)
                tau_pi = max(10.0, float(p.get("pi_tau_s", 300.0)))
                vx_comp = v_fwd_f * ec_hd - v_lat_f * es_hd
                vy_comp = v_fwd_f * es_hd + v_lat_f * ec_hd
                self.home_vec_xy.mul_(1.0 - dt_s_1 / tau_pi).add_(torch.stack((vx_comp, vy_comp)), alpha=dt_s_1)

            sugar_f = max(0.0, float(sugar_input))
            if sugar_f >= 0.25:
                self.home_vec_xy.mul_(self._q_pi_zero)
                self.pi_food_state[0].mul_(self._q_pi_food_charge).add_(1.0 - self._q_pi_food_charge)
                self.pi_food_state[1].zero_()
            else:
                self.pi_food_state[0].mul_(self._q_pi_food_decay)
                h_norm = torch.hypot(self.home_vec_xy[0], self.home_vec_xy[1])
                mem_food = self.pi_food_state[0]
                act_prev = self.pi_food_state[1]
                ex_thresh = float(p["pi_excursion_thresh"])
                if sugar_f < 0.05:
                    arm_home = (mem_food > 0.15) & (h_norm >= ex_thresh)
                    disarm_home = (h_norm < 0.06) | (mem_food <= 0.15)
                    self.pi_food_state[1] = torch.where(disarm_home, z0, torch.where(arm_home, o1, act_prev))
                else:
                    self.pi_food_state[1].zero_()

            # Read-only live PFL3_L/R & PFL2 firing-rate telemetry (zero analytical DN bypass!)
            q_pfl = self._q_pfl_rate
            r_l_now = (sp_1d_live.index_select(0, self.pfl3_l) * self.pfl3_l_col_w).sum() * rs if self.pfl3_l.numel() > 0 else z0
            r_r_now = (sp_1d_live.index_select(0, self.pfl3_r) * self.pfl3_r_col_w).sum() * rs if self.pfl3_r.numel() > 0 else z0
            r_2_now = sp_1d_live.index_select(0, self.pfl2_global_i).mean() * rs if self.pfl2_global_i.numel() > 0 else z0
            self.pfl_rates_3.mul_(q_pfl).add_(torch.stack((r_l_now, r_r_now, r_2_now)), alpha=1.0 - q_pfl)

        if self._frozen:
            self._last_metrics["updated"] = 0.0
            self._last_metrics["frozen"] = 1.0
            return dict(self._last_metrics) if return_metrics else {}

        if eng is None:
            self._last_metrics["updated"] = 0.0
            return dict(self._last_metrics) if return_metrics else {}
        sp_1d = eng.presyn_gated_spikes_1d() if hasattr(eng, "presyn_gated_spikes_1d") else eng.last_spikes
        gr_1d = eng.graded_release
        rs = self._rate_scale_hz

        if self.n_cx_edges > 0:
            self.cx_r_pre.mul_(self._q_cx_pre).add_(self._sample_activity(sp_1d, gr_1d, self.cx_pre_global), alpha=(1.0 - self._q_cx_pre) * rs)
            self.cx_r_post.mul_(self._q_cx_post).add_(self._sample_activity(sp_1d, gr_1d, self.cx_post_global), alpha=(1.0 - self._q_cx_post) * rs)
            if self.pen_global_i.numel() > 0:
                self.cx_r_pen.mul_(self._q_cx_pen).add_(self._sample_activity(sp_1d, gr_1d, self.pen_global_i), alpha=(1.0 - self._q_cx_pen) * rs)

        if self.pam_global_i.numel() > 0:
            self.al_r_pam.mul_(self._q_al_dan).add_(sp_1d.index_select(0, self.pam_global_i), alpha=(1.0 - self._q_al_dan) * rs)
        if self.ppl1_global_i.numel() > 0:
            self.al_r_ppl1.mul_(self._q_al_dan).add_(sp_1d.index_select(0, self.ppl1_global_i), alpha=(1.0 - self._q_al_dan) * rs)

        if self.n_al_edges > 0:
            self.al_r_pre.mul_(self._q_al_trace).add_(self._sample_activity(sp_1d, gr_1d, self.al_pre_global), alpha=(1.0 - self._q_al_trace) * rs)
            self.al_r_post.mul_(self._q_al_trace).add_(self._sample_activity(sp_1d, gr_1d, self.al_post_global), alpha=(1.0 - self._q_al_trace) * rs)

            k_h = p["gpcr_k_half"]
            oa_bath = max(0.0, float(getattr(eng, "pharm_oa_bath", 0.0)))
            ht_bath = max(0.0, float(getattr(eng, "pharm_5ht_bath", 0.0)))
            oa_eff = eng.c_oa_vuma1 + oa_bath
            ht_al_eff = eng.c_5ht_al + ht_bath
            oa_m = oa_eff / (k_h + oa_eff)
            ht_m = 0.5 * (ht_al_eff / (k_h + ht_al_eff))
            dan_thresh = p["al_dan_thresh_hz"]
            dan_scale = p["al_dan_scale_hz"]
            dan_surge = torch.zeros(1, dtype=torch.float32, device=self.device)
            if self.al_r_pam.numel() > 0:
                dan_surge.add_((self.al_r_pam.mean() - dan_thresh).clamp_min(0.0) / dan_scale)
            if self.al_r_ppl1.numel() > 0:
                dan_surge.add_((self.al_r_ppl1.mean() - dan_thresh).clamp_min(0.0) / dan_scale)

            ext_d = max(0.0, float(dishabituate_signal))
            drive_d = oa_m + ht_m + dan_surge + ext_d
            self.al_dishab_trace.mul_(self._q_al_dishab).add_(drive_d, alpha=1.0 - self._q_al_dishab)
            if ext_d > 0.0:
                self.al_dishab_trace.copy_(torch.maximum(self.al_dishab_trace, drive_d))

        if self.n_vnc_edges > 0:
            sp_vnc_pre = self._sample_activity(sp_1d, gr_1d, self.vnc_pre_global)
            self.vnc_r_pre.mul_(self._q_vnc_pre).add_(sp_vnc_pre, alpha=(1.0 - self._q_vnc_pre) * rs)
            self.vnc_r_pre_base.mul_(self._q_post_base).add_(sp_vnc_pre, alpha=(1.0 - self._q_post_base) * rs)
            self.vnc_ca_mn.mul_(self._q_vnc_ca).add_(self._sample_activity(sp_1d, gr_1d, self.vnc_post_global), alpha=(1.0 - self._q_vnc_ca) * rs)

        if self.n_fbi_edges > 0:
            self.fbi_r_pre.mul_(self._q_fb_trace).add_(self._sample_activity(sp_1d, gr_1d, self.fbi_pre_global), alpha=(1.0 - self._q_fb_trace) * rs)
            self.fbi_r_post.mul_(self._q_fb_trace).add_(self._sample_activity(sp_1d, gr_1d, self.fbi_post_global), alpha=(1.0 - self._q_fb_trace) * rs)
        if self.n_fbe_edges > 0:
            self.fbe_r_pre.mul_(self._q_fb_trace).add_(self._sample_activity(sp_1d, gr_1d, self.fbe_pre_global), alpha=(1.0 - self._q_fb_trace) * rs)
            self.fbe_r_post.mul_(self._q_fb_trace).add_(self._sample_activity(sp_1d, gr_1d, self.fbe_post_global), alpha=(1.0 - self._q_fb_trace) * rs)
        if self.n_ka_edges > 0:
            self.ka_r_pre.mul_(self._q_fb_trace).add_(sp_1d.index_select(0, self.ka_pre_global), alpha=(1.0 - self._q_fb_trace) * rs)
        # Optional endogenous exploratory motor babbling across DNs (strictly 0.0 when disabled or deterministic!)
        if (
            self.exploration_babble_ns > 0.0
            and (not self._frozen)
            and (not is_sleeping)
            and self.n_lal_post > 0
            and bool(getattr(eng, "enable_ou_noise", False))
            and float(getattr(eng, "ou_noise_scale", 0.0)) > 0.0
        ):
            sig_b = math.sqrt(max(0.0, 1.0 - self._q_babble * self._q_babble))
            if self.device.type == "cuda" and self._cg_babble_rng is not None:
                z_b = torch.randn(self.n_lal_post, dtype=torch.float32, device=self.device, generator=self._cg_babble_rng)
            else:
                z_b = torch.randn(self.n_lal_post, dtype=torch.float32, generator=self.cx_rng).to(self.device)
            self.lal_babble_ou.mul_(self._q_babble).add_(z_b, alpha=sig_b)
            g_bab = torch.relu(self.lal_babble_ou - 1.55) * float(self.exploration_babble_ns)
            eng.add_external_conductance(self.lal_post_global, g_exc_nS=g_bab)

        # Hemisphere-local AN_L/AN_R -> DAN corollary-discharge trace (strictly 0.0 at rest!)
        # Trace updates continuously; conductance injection is gated behind opt-in LAL->DN plasticity (zero .item() stalls).
        if self.an_l_idx.numel() > 0 or self.an_r_idx.numel() > 0:
            r_an_l = sp_1d.index_select(0, self.an_l_idx).mean() * rs if self.an_l_idx.numel() > 0 else self._zero_scalar
            r_an_r = sp_1d.index_select(0, self.an_r_idx).mean() * rs if self.an_r_idx.numel() > 0 else self._zero_scalar
            self.an_reaff_lr[0] = self._q_reaff * self.an_reaff_lr[0] + (1.0 - self._q_reaff) * (r_an_l / (r_an_l + 15.0))
            self.an_reaff_lr[1] = self._q_reaff * self.an_reaff_lr[1] + (1.0 - self._q_reaff) * (r_an_r / (r_an_r + 15.0))
            if self.enable_lal_dn_plasticity:
                if self.dan_l_idx.numel() > 0:
                    eng.add_external_conductance(self.dan_l_idx, g_exc_nS=0.18 * self.an_reaff_lr[0])
                if self.dan_r_idx.numel() > 0:
                    eng.add_external_conductance(self.dan_r_idx, g_exc_nS=0.18 * self.an_reaff_lr[1])

        if self.n_op_edges > 0:
            sp_op_pre = self._sample_activity(sp_1d, gr_1d, self.op_pre_global)
            sp_op_post = self._sample_activity(sp_1d, gr_1d, self.op_post_global)
            self.op_e_pre.mul_(self._q_op_elig).add_(sp_op_pre, alpha=(1.0 - self._q_op_elig) * rs)
            self.op_e_post.mul_(self._q_op_elig).add_(sp_op_post, alpha=(1.0 - self._q_op_elig) * rs)
            self.op_e_post_base.mul_(self._q_post_base).add_(sp_op_post, alpha=(1.0 - self._q_post_base) * rs)
            # 2-stage 85 ms internal postsynaptic spike-history / efference eligibility cascade (per-post target)
            self.op_reaff_post.mul_(self._q_reaff).add_(self.op_cmd_post, alpha=1.0 - self._q_reaff)
            sp_op_cl = sp_op_post.clamp(0.0, 1.0)
            self.op_cmd_post.copy_(torch.maximum(self.op_cmd_post * self._q_reaff, sp_op_cl))
            sw_op = torch.maximum(sp_op_cl, ((self.op_cmd_post - 0.55) / 0.45).clamp(0.0, 1.0))
            up_op_r = self._rutabaga_gate(self.op_e_pre, p["op_rate_half_hz"])
            self.op_z_act.mul_(self._q_reaff_elig)
            self.op_z_act.copy_(
                torch.maximum(
                    self.op_z_act,
                    up_op_r.index_select(0, self.op_edge_pre) * sw_op.index_select(0, self.op_edge_post),
                )
            )
        if self.op_mn_global_i.numel() > 0:
            sp_mn = sp_1d.index_select(0, self.op_mn_global_i)
            self.op_e_mn.mul_(self._q_op_elig).add_(sp_mn, alpha=(1.0 - self._q_op_elig) * rs)
            self.op_e_mn_base.mul_(self._q_post_base).add_(sp_mn, alpha=(1.0 - self._q_post_base) * rs)
            self.op_reaff_mn.mul_(self._q_reaff).add_(self.op_cmd_mn, alpha=1.0 - self._q_reaff)
            self.op_cmd_mn.copy_(torch.maximum(self.op_cmd_mn * self._q_reaff, sp_mn.clamp(0.0, 1.0)))
        if self.n_lal_edges > 0 and self.enable_lal_dn_plasticity:
            sp_lp = self._sample_activity(sp_1d, gr_1d, self.lal_pre_global)
            sp_ld = sp_1d.index_select(0, self.lal_post_global)
            self.lal_e_pre.mul_(self._q_reaff_elig).add_(sp_lp, alpha=(1.0 - self._q_reaff_elig) * rs)
            self.lal_e_post.mul_(self._q_reaff_elig).add_(sp_ld, alpha=(1.0 - self._q_reaff_elig) * rs)
            # 2-stage 85 ms internal postsynaptic spike-history / efference eligibility cascade (per-DN)
            self.lal_reaff_post.mul_(self._q_reaff).add_(self.lal_cmd_post, alpha=1.0 - self._q_reaff)
            sp_ld_cl = sp_ld.clamp(0.0, 1.0)
            self.lal_cmd_post.copy_(torch.maximum(self.lal_cmd_post * self._q_reaff, sp_ld_cl))
            sw_ld = torch.maximum(sp_ld_cl, ((self.lal_cmd_post - 0.55) / 0.45).clamp(0.0, 1.0))
            up_l_r = self._rutabaga_gate(self.lal_e_pre, p["lal_rate_half_hz"])
            self.lal_z_act.mul_(self._q_reaff_elig)
            self.lal_z_act.copy_(
                torch.maximum(
                    self.lal_z_act,
                    up_l_r.index_select(0, self.lal_edge_pre) * sw_ld.index_select(0, self.lal_edge_post),
                )
            )
        def _pad_tarsal(arr_in: Any) -> torch.Tensor | None:
            if arr_in is None:
                return None
            src = torch.as_tensor(arr_in, dtype=torch.float32, device=self.device).reshape(-1)
            if src.numel() >= 6:
                return src[:6]
            out = torch.zeros(6, dtype=torch.float32, device=self.device)
            if src.numel() > 0:
                out[: src.numel()].copy_(src)
            return out

        t_sw_e = _pad_tarsal(tarsal_sweet_6)
        t_bt_e = _pad_tarsal(tarsal_bitter_6)
        self._update_v153_extra_traces(sp_1d, gr_1d, rs, t_sw_e, t_bt_e)

        self._step_count += 1
        do_update = (not self._frozen) and (not is_sleeping) and (self._step_count % self.update_interval_ms == 0)

        if do_update:
            self._apply_circuit_updates(eng, valence_override=valence_override, ka_local_da=ka_local_da)
            self._push_weights_to_engine(eng)
            if return_metrics:
                self._refresh_metrics(updated=True)
        else:
            self._last_metrics["updated"] = 0.0
            self._last_metrics["frozen"] = 1.0 if self._frozen else 0.0

        return dict(self._last_metrics) if return_metrics else {}

    @torch.no_grad()
    def _apply_circuit_updates(
        self,
        eng: Any,
        *,
        valence_override: float | None = None,
        ka_local_da: torch.Tensor | None = None,
    ) -> None:
        p = self.params
        dt_s = self.dt_upd_s
        k_h = p["gpcr_k_half"]

        # 1. CX ER -> EPG Cue-Stratified Anti-Hebbian LTD (Multiplicatively Rotational/ExR2-Gated! Fisher 2022)
        if self.n_cx_edges > 0:
            oa_bath = max(0.0, float(getattr(eng, "pharm_oa_bath", 0.0)))
            ht_bath = max(0.0, float(getattr(eng, "pharm_5ht_bath", 0.0)))
            m_da = eng.c_da_cx / (k_h + eng.c_da_cx)
            oa_eff = eng.c_oa_vuma1 + oa_bath
            m_oa = oa_eff / (k_h + oa_eff)
            c_5ht_src = eng.c_5ht_cx if hasattr(eng, "c_5ht_cx") else eng.c_5ht_al
            ht_eff = c_5ht_src + ht_bath
            m_5ht = ht_eff / (k_h + ht_eff)
            if self.cx_r_pen.numel() > 0:
                pen_hz = (self.cx_r_pen.mean() - 1.5).clamp_min(0.0)
                m_pen = pen_hz / (10.0 + pen_hz)
            else:
                m_pen = torch.zeros(1, dtype=torch.float32, device=self.device)

            # Locomotor AN behavioral-state broadcast (AN19B019/AN08B026; strictly 0.0 when stationary!)
            an_bg = getattr(eng, "an_broadcast_gains", None)
            if an_bg is not None and an_bg.numel() >= 2:
                an_cx_gain = an_bg[1].clamp(0.0, 1.0)
            else:
                an_cx_gain = torch.zeros((), dtype=torch.float32, device=self.device)

            # Multiplicative orienting gate: zero drift when standing motionless (`m_pen == 0` & `m_da == 0`)!
            rot_gate = torch.clamp(m_pen + 1.8 * m_da + float(p["cx_gate_base"]), 0.0, 1.0)
            g_cx = rot_gate * (
                0.65
                + p["cx_gate_da"] * m_da
                + p["cx_gate_oa"] * m_oa
                + 0.45 * m_5ht
                + p["cx_gate_pen"] * m_pen
                + 0.55 * an_cx_gain
            )
            if self._last_cx_gate_t is not None:
                self._last_cx_gate_t.copy_(g_cx.detach().reshape(()))
            else:
                self._last_cx_gate_t = g_cx.detach().reshape(()).clone()

            r_th = p["cx_rate_thresh_hz"]
            r_half = p["cx_rate_half_hz"]
            u_pre = (self.cx_r_pre - r_th).clamp_min(0.0)
            u_pre = u_pre / (u_pre + r_half)
            u_post = (self.cx_r_post - r_th).clamp_min(0.0)
            u_post = u_post / (u_post + r_half)

            # Cue-modality reliability modulation (0=vis, 1=pol, 2=wind, 3=rec ER6 fixed at k=0.0!)
            w_cue_4 = torch.cat([0.25 + 0.75 * self.cx_cue_weights, self.cx_cue_weights.new_zeros((1,))])
            cue_rel = w_cue_4.index_select(0, self.cx_edge_cue_id)
            coact = u_pre.index_select(0, self.cx_edge_pre) * u_post.index_select(0, self.cx_edge_post)
            cx_min, cx_max = p["cx_w_min"], p["cx_w_max"]
            dm_ltd = -self.cx_edge_k_ltd * cue_rel * g_cx * coact * (self.cx_mult - cx_min) * dt_s
            self.cx_mult.add_(dm_ltd).clamp_(cx_min, cx_max)

            self._cx_row_sum_buf.zero_()
            self._cx_row_sum_buf.index_add_(0, self.cx_edge_post, self.cx_orig_w * self.cx_mult)
            ratio = self.cx_row_base_sum / self._cx_row_sum_buf.clamp_min(1e-8)
            row_scale = torch.where(self.cx_row_can_norm, 1.0 + p["cx_norm_alpha"] * (ratio - 1.0), torch.ones_like(ratio))
            edge_scale = torch.where(self.cx_edge_k_ltd > 0.0, row_scale.index_select(0, self.cx_edge_post), torch.ones_like(self.cx_mult))
            self.cx_mult.mul_(edge_scale).clamp_(cx_min, cx_max)

        # 2. AL Inhibitory Odor Habituation (ALLN -> ALPN & ORN)
        if self.n_al_edges > 0:
            al_th, al_half = p["al_rate_thresh_hz"], p["al_rate_half_hz"]
            u_pre = (self.al_r_pre - al_th).clamp_min(0.0)
            u_pre = u_pre / (u_pre + al_half)
            u_post = (self.al_r_post - al_th).clamp_min(0.0)
            u_post = u_post / (u_post + al_half)

            coact = u_pre.index_select(0, self.al_edge_pre) * u_post.index_select(0, self.al_edge_post)
            m_dishab = self.al_dishab_trace.clamp_min(0.0)
            unreinf_gate = 1.0 / (1.0 + p["al_dishab_suppress"] * m_dishab)
            al_min, al_max = p["al_w_min"], p["al_w_max"]
            dm_hab = p["al_k_hab_s"] * unreinf_gate * coact * (al_max - self.al_mult) * dt_s
            dm_dishab = p["al_k_dishab_s"] * m_dishab * (1.0 - self.al_mult) * dt_s
            dm_decay = p["al_k_decay_s"] * (1.0 - self.al_mult) * dt_s
            self.al_mult.add_(dm_hab + dm_dishab + dm_decay).clamp_(al_min, al_max)

        # 3. VNC Proprioceptive-Premotor Sensorimotor Homeostatic Hyperactivity Brake
        #    Never forces quiet fast/inter leg MNs toward artificial 8/15 Hz resting targets;
        #    applies slow downward braking only above max_safe_hz (60 Hz fast, 45 Hz inter/slow),
        #    treating both GABA_A (block 1) and GluCla (block 2) as inhibitory (vnc_edge_sign = -1.0).
        if self.n_vnc_edges > 0:
            excess = (self.vnc_ca_mn - self.vnc_mn_max_safe_hz).clamp_min(0.0)
            ca_err = -(excess / self.vnc_mn_max_safe_hz.clamp_min(1.0)).clamp(0.0, 2.0)
            pre_exc = (self.vnc_r_pre - p["vnc_pre_thresh_hz"]).clamp_min(0.0)
            u_pre = pre_exc / (pre_exc + p["vnc_pre_half_hz"])
            u_post_act = self.vnc_ca_mn / (self.vnc_ca_mn + 5.0)
            gate = p["vnc_pre_gate_w"] * u_pre.index_select(0, self.vnc_edge_pre) + p["vnc_post_gate_w"] * u_post_act.index_select(0, self.vnc_edge_post)
            drive = self.vnc_edge_sign * ca_err.index_select(0, self.vnc_edge_post) * gate
            vnc_min, vnc_max = p["vnc_w_min"], p["vnc_w_max"]
            headroom = torch.where(
                drive >= 0.0,
                (vnc_max - self.vnc_mult) / max(1e-6, vnc_max - 1.0),
                (self.vnc_mult - vnc_min) / max(1e-6, 1.0 - vnc_min),
            ).clamp_min(0.0)
            self.vnc_mult.add_(p["vnc_k_homeo_s"] * drive * headroom * dt_s).clamp_(vnc_min, vnc_max)

        # 4. Fan-Shaped Body `FC2` Allocentric Goal-Heading Vector Plasticity (Pires 2024; Dan 2024)
        #    v1.5.3 (F1/F2): Zero-sync GPU surprise-RPE (baseline-subtracted PAM_app - 1.20*PPL1+PAM12),
        #    decoupling unsigned PPM3 (c_da_fb) wake arousal into a multiplicative learning-rate gain ONLY.
        z0 = self._zero_scalar
        da_fb_t = eng.c_da_fb.reshape(-1)[0].to(device=self.device, dtype=torch.float32) if hasattr(eng, "c_da_fb") else z0
        g_arousal_t = 0.65 + 0.55 * (da_fb_t / (k_h + da_fb_t))
        self._last_arousal_gain_t.copy_(g_arousal_t)

        if self.al_r_pam.numel() > 0:
            pam_l_hz = (self.al_r_pam * self._pam_is_l_mask).sum() / self._pam_is_l_mask.sum().clamp_min(1.0)
            pam_r_hz = (self.al_r_pam * self._pam_is_r_mask).sum() / self._pam_is_r_mask.sum().clamp_min(1.0)
        else:
            pam_l_hz, pam_r_hz = z0, z0
        if self.al_r_ppl1.numel() > 0:
            ppl_l_hz = (self.al_r_ppl1 * self._ppl1_is_l_mask).sum() / self._ppl1_is_l_mask.sum().clamp_min(1.0)
            ppl_r_hz = (self.al_r_ppl1 * self._ppl1_is_r_mask).sum() / self._ppl1_is_r_mask.sum().clamp_min(1.0)
        else:
            ppl_l_hz, ppl_r_hz = z0, z0

        alpha_b = 1.0 - (self._q_dan_ema ** float(self.update_interval_ms))
        alpha_warm = 1.0 - math.exp(-float(self.dt_ms * self.update_interval_ms) / 120.0)
        ready = self._dan_ema_ready_t > 0.5
        in_warmup = self._dan_warmup_rem_t > 0.0
        # Compute surprise RPE against PRIOR EMA baseline BEFORE updating EMA!
        raw_l = ((pam_l_hz - self._pam_ema_l_t) - 1.20 * (ppl_l_hz - self._ppl1_ema_l_t)) / 9.0
        raw_r = ((pam_r_hz - self._pam_ema_r_t) - 1.20 * (ppl_r_hz - self._ppl1_ema_r_t)) / 9.0
        # Allow genuine phasic population surges (|raw| >= 0.25, ~2.25 Hz jump above EMA) through
        # immediately and end warmup so adapted reward tails remain visible, while suppressing slow
        # sub-burst cold-start tonic ramps during the 300 ms warmup.
        is_phasic_l = ready & (raw_l.abs() >= 0.25)
        is_phasic_r = ready & (raw_r.abs() >= 0.25)
        alpha_l = torch.where(in_warmup & (~is_phasic_l), self._one_scalar * alpha_warm, self._one_scalar * alpha_b)
        alpha_r = torch.where(in_warmup & (~is_phasic_r), self._one_scalar * alpha_warm, self._one_scalar * alpha_b)
        self._pam_ema_l_t.copy_(torch.where(ready, self._pam_ema_l_t + alpha_l * (pam_l_hz - self._pam_ema_l_t), pam_l_hz))
        self._pam_ema_r_t.copy_(torch.where(ready, self._pam_ema_r_t + alpha_r * (pam_r_hz - self._pam_ema_r_t), pam_r_hz))
        self._ppl1_ema_l_t.copy_(torch.where(ready, self._ppl1_ema_l_t + alpha_l * (ppl_l_hz - self._ppl1_ema_l_t), ppl_l_hz))
        self._ppl1_ema_r_t.copy_(torch.where(ready, self._ppl1_ema_r_t + alpha_r * (ppl_r_hz - self._ppl1_ema_r_t), ppl_r_hz))
        self._dan_ema_ready_t.fill_(1.0)
        next_warm = (self._dan_warmup_rem_t - float(self.dt_ms * self.update_interval_ms)).clamp_min(0.0)
        self._dan_warmup_rem_t.copy_(torch.where(is_phasic_l | is_phasic_r, z0, next_warm))

        if valence_override is not None:
            r_val_t = self._zero_scalar.new_tensor(float(max(-1.0, min(1.0, valence_override))))
            r_val_l_t = r_val_t
            r_val_r_t = r_val_t
        else:
            dz = float(p["rpe_deadzone"])
            ok_rpe_l = ready & ((~in_warmup) | is_phasic_l)
            ok_rpe_r = ready & ((~in_warmup) | is_phasic_r)
            r_val_l_t = torch.where(ok_rpe_l & (raw_l.abs() >= dz), raw_l.clamp(-1.0, 1.0), z0)
            r_val_r_t = torch.where(ok_rpe_r & (raw_r.abs() >= dz), raw_r.clamp(-1.0, 1.0), z0)
            r_val_t = 0.5 * (r_val_l_t + r_val_r_t)

        self._last_r_val_l_t.copy_(r_val_l_t)
        self._last_r_val_r_t.copy_(r_val_r_t)
        self._last_fb_valence_t.copy_(r_val_t)

        # v1.6.0: Mixed-modality 6-leg contact-gated valence (no negative punishment clamp on sweet leg;
        # global quiet-leg shielding whenever any tarsus has active gustatory contact).
        is_r_leg_6 = self._is_r_leg_6
        r_hemi_6 = torch.where(is_r_leg_6, r_val_r_t.expand(6), r_val_l_t.expand(6))
        has_bt_6 = self._leg_tarsal_bt_6 > 0.02
        has_sw_6 = self._leg_tarsal_sw_6 > 0.02
        any_local_bt = has_bt_6.any()
        any_tarsal = (has_bt_6 | has_sw_6).any()
        r_tarsal_6 = (self._leg_tarsal_sw_6 - 1.20 * self._leg_tarsal_bt_6).clamp(-1.0, 1.0)
        if valence_override is not None:
            r_leg_6 = r_val_t.expand(6)
        else:
            r_touched = torch.where(
                has_bt_6,
                (0.80 * r_tarsal_6 + 0.20 * r_hemi_6).clamp(-1.0, 1.0),
                (0.65 * r_tarsal_6 + 0.35 * r_hemi_6).clamp(-1.0, 1.0),
            )
            r_tarsal_mode = torch.where(has_bt_6 | has_sw_6, r_touched, torch.zeros_like(r_tarsal_6))
            r_leg_6 = torch.where(any_tarsal, r_tarsal_mode, r_hemi_6)
        self._leg_r_val_6.copy_(r_leg_6)

        # Commission-safe Wait+Pain gate: only sensitize unacted escape wires when NO limb acted / had bitter contact
        any_op_act = (self.op_z_act.max() >= 0.04) if self.n_op_edges > 0 else (z0 > 1.0)
        any_lal_act = (self.lal_z_act.max() >= 0.04) if (self.enable_lal_dn_plasticity and self.n_lal_edges > 0) else (z0 > 1.0)
        any_hold_act = (self._leg_hold_reaff_6 >= 0.12).any()
        any_acted_global = (any_op_act | any_lal_act | any_hold_act | any_local_bt).to(dtype=self.cx_mult.dtype)
        wait_pain_gate = 1.0 - any_acted_global

        fb_active_t = r_val_t.abs() > 0.02
        fb_pos_t = r_val_t > 0.0
        fb_half = p["fb_rate_half_hz"]
        an_bg_fb = getattr(eng, "an_broadcast_gains", None)
        if an_bg_fb is not None and an_bg_fb.numel() >= 2:
            k_fb_t = p["fb_k_goal_s"] * (1.0 + 0.35 * an_bg_fb[1].clamp(0.0, 1.0))
        else:
            k_fb_t = self._one_scalar * p["fb_k_goal_s"]
        if self.n_fbi_edges > 0:
            ui_pre = self.fbi_r_pre / (self.fbi_r_pre + fb_half)
            v_post_i = (eng.v_dend_mV.index_select(0, self.fbi_post_global) - (eng.e_l.squeeze(1).index_select(0, self.fbi_post_global) + 2.0)).clamp_min(0.0) / 15.0
            ui_post = torch.clamp(self.fbi_r_post / (self.fbi_r_post + fb_half) + 0.5 * v_post_i, 0.0, 1.5)
            co_i = ui_pre.index_select(0, self.fbi_edge_pre) * ui_post.index_select(0, self.fbi_edge_post)
            imin, imax = p["fb_inh_w_min"], p["fb_inh_w_max"]
            hr_i = torch.where(fb_pos_t, self.fbi_mult - imin, imax - self.fbi_mult).clamp_min(0.0)
            cand_i = (self.fbi_mult + (-k_fb_t * r_val_t * co_i * hr_i * dt_s)).clamp(imin, imax)
            self.fbi_mult.copy_(torch.where(fb_active_t, cand_i, self.fbi_mult))

            self._fbi_row_sum_buf.zero_()
            self._fbi_row_sum_buf.index_add_(0, self.fbi_edge_post, self.fbi_orig_w * self.fbi_mult)
            rat_i = self.fbi_row_base_sum / self._fbi_row_sum_buf.clamp_min(1e-8)
            sc_i = torch.where(self.fbi_row_can_norm, 1.0 + p["fb_norm_alpha"] * (rat_i - 1.0), torch.ones_like(rat_i))
            norm_i = (self.fbi_mult * sc_i.index_select(0, self.fbi_edge_post)).clamp(imin, imax)
            self.fbi_mult.copy_(torch.where(fb_active_t, norm_i, self.fbi_mult))

        if self.n_fbe_edges > 0:
            ue_pre = self.fbe_r_pre / (self.fbe_r_pre + fb_half)
            v_post_e = (eng.v_dend_mV.index_select(0, self.fbe_post_global) - (eng.e_l.squeeze(1).index_select(0, self.fbe_post_global) + 2.0)).clamp_min(0.0) / 15.0
            ue_post = torch.clamp(self.fbe_r_post / (self.fbe_r_post + fb_half) + 0.5 * v_post_e, 0.0, 1.5)
            co_e = ue_pre.index_select(0, self.fbe_edge_pre) * ue_post.index_select(0, self.fbe_edge_post)
            emin, emax = p["fb_exc_w_min"], p["fb_exc_w_max"]
            hr_e = torch.where(fb_pos_t, emax - self.fbe_mult, self.fbe_mult - emin).clamp_min(0.0)
            cand_e = (self.fbe_mult + (k_fb_t * r_val_t * co_e * hr_e * dt_s)).clamp(emin, emax)
            self.fbe_mult.copy_(torch.where(fb_active_t, cand_e, self.fbe_mult))

            self._fbe_row_sum_buf.zero_()
            self._fbe_row_sum_buf.index_add_(0, self.fbe_edge_post, self.fbe_orig_w * self.fbe_mult)
            rat_e = self.fbe_row_base_sum / self._fbe_row_sum_buf.clamp_min(1e-8)
            sc_e = torch.where(self.fbe_row_can_norm, 1.0 + p["fb_norm_alpha"] * (rat_e - 1.0), torch.ones_like(rat_e))
            norm_e = (self.fbe_mult * sc_e.index_select(0, self.fbe_edge_post)).clamp(emin, emax)
            self.fbe_mult.copy_(torch.where(fb_active_t, norm_e, self.fbe_mult))

        # 5. Mushroom Body `KC -> APL` Local-Compartmental-DA Associative LTD (Liu & Davis 2009).
        if self.n_ka_edges > 0:
            kmin, kmax = p["ka_w_min"], p["ka_w_max"]
            if ka_local_da is not None:
                da_t = torch.as_tensor(ka_local_da, dtype=torch.float32, device=self.device).reshape(-1)
                if da_t.numel() == self.n_ka_pre:
                    da_pre = da_t.index_select(0, self.ka_edge_pre)
                elif da_t.numel() == self.n_kc_table and self._ka_all_kc_mapped:
                    da_pre = da_t.index_select(0, self.ka_pre_kc_loc).index_select(0, self.ka_edge_pre)
                elif da_t.numel() == int(getattr(eng, "num_neurons", -1)):
                    da_pre = da_t.index_select(0, self.ka_pre_global.index_select(0, self.ka_edge_pre))
                elif da_t.numel() == self.n_ka_edges:
                    da_pre = da_t
                elif da_t.numel() == 2:
                    da_pre = da_t.index_select(0, self._ka_side_idx)
                else:
                    da_pre = None
                if da_pre is not None:
                    us_da_loc = ((da_pre - 0.08).clamp_min(0.0) / 0.35).clamp_max(1.5)
                    uk_pre = self.ka_r_pre / (self.ka_r_pre + 15.0)
                    dm_ka = -p["ka_k_ltd_s"] * us_da_loc * uk_pre.index_select(0, self.ka_edge_pre) * (self.ka_mult - kmin) * dt_s
                    self.ka_mult.add_(dm_ka)
            self.ka_mult.add_(p["ka_k_rec_s"] * (1.0 - self.ka_mult) * dt_s).clamp_(kmin, kmax)

        # 6. VNC `aPKC`/`FoxP` Operant Motor Self-Learning + 6-Neuromere Shielding + Structural Brp (zero-sync GPU)
        k_op_s = float(p["op_k_syn_s"]) * g_arousal_t
        k_lal_s = float(p["lal_k_syn_s"]) * g_arousal_t
        bmax = float(p["brp_max_tbars"])
        if self.enable_structural_brp_plasticity:
            self._pre_brp_used.zero_()
            if self.n_op_edges > 0:
                self._pre_brp_used.index_add_(0, self.op_edge_pre_glob, self.op_brp_labile + self.op_brp_cons)
            if self.n_lal_edges > 0:
                self._pre_brp_used.index_add_(0, self.lal_edge_pre_glob, self.lal_brp_labile + self.lal_brp_cons)
            avail_brp_n = (1.0 - self._pre_brp_used / self._pre_brp_cap.clamp_min(1.0)).clamp(0.0, 1.0)
        else:
            avail_brp_n = None

        op_brp_pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        lal_brp_pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if self.enable_operant_vnc and (not self.foxp_knockout):
            op_half = p["op_rate_half_hz"]
            omin, omax = p["op_w_min"], p["op_w_max"]
            vlim = p["op_vth_max_mv"]
            w_opp_op = p["op_wait_opp_gain"] if self.enable_opponent_z_wait else 0.0
            uo_phasic = None
            reaff_op_node = None
            if self.n_op_edges > 0:
                up = self._rutabaga_gate(self.op_e_pre, op_half)
                # Baseline-subtracted phasic postsynaptic recruitment (stops standing postural tone from stealing reward!)
                e_post_ex = (self.op_e_post - 1.12 * self.op_e_post_base).clamp_min(0.0)
                uo_phasic = self._rutabaga_gate(e_post_ex, op_half)
                reaff_op_node = (self.op_reaff_post / 0.18).clamp(0.0, 1.0)
                reaff_op = reaff_op_node.index_select(0, self.op_edge_post)
                leg_idx_e = self.op_edge_leg.clamp_min(0)
                has_leg_e = self.op_edge_leg >= 0
                hold_e = torch.where(has_leg_e, self._leg_hold_reaff_6.index_select(0, leg_idx_e), torch.zeros_like(reaff_op))
                r_op_e = torch.where(
                    has_leg_e,
                    r_leg_6.index_select(0, leg_idx_e),
                    torch.where(self.op_edge_is_r, r_val_r_t.expand(self.n_op_edges), r_val_l_t.expand(self.n_op_edges)),
                )
                op_e_active = r_op_e.abs() > 0.03
                op_e_pos = r_op_e > 0.0
                if self.enable_opponent_z_wait:
                    acted_op = ((self.op_z_act >= 0.04) | (hold_e >= 0.12)).to(dtype=self.op_mult.dtype)
                    z_act_op = self.op_z_act
                else:
                    acted_op = ((reaff_op >= 0.12) | (hold_e >= 0.12)).to(dtype=self.op_mult.dtype)
                    z_act_op = self.op_z_act * torch.maximum(reaff_op, hold_e) * acted_op
                elig_phasic = up.index_select(0, self.op_edge_pre) * uo_phasic.index_select(0, self.op_edge_post)
                z_wait_op = up.index_select(0, self.op_edge_pre) * (1.0 - acted_op)
                elig_pos = torch.maximum(elig_phasic, z_act_op)
                dm_op_pos = k_op_s * r_op_e * (
                    elig_pos * (omax - self.op_mult).clamp_min(0.0)
                    - w_opp_op * z_wait_op * (self.op_mult - omin).clamp_min(0.0)
                ) * dt_s
                dm_op_neg = k_op_s * r_op_e * (
                    elig_pos * (self.op_mult - omin).clamp_min(0.0)
                    - (w_opp_op * wait_pain_gate) * z_wait_op * (omax - self.op_mult).clamp_min(0.0)
                ) * dt_s
                cand_op = (self.op_mult + torch.where(op_e_pos, dm_op_pos, dm_op_neg)).clamp(omin, omax)
                self.op_mult.copy_(torch.where(op_e_active, cand_op, self.op_mult))
                if p["op_k_decay_s"] > 0.0:
                    self.op_mult.add_(p["op_k_decay_s"] * (1.0 - self.op_mult) * (1.0 - self.op_cons_tag) * dt_s).clamp_(omin, omax)

                if self.enable_structural_brp_plasticity and avail_brp_n is not None:
                    av_op = avail_brp_n.index_select(0, self.op_edge_pre_glob)
                    sp_drive = ((self.op_mult - 1.25).clamp_min(0.0) / 0.95) * r_op_e.clamp_min(0.0) * elig_pos * av_op
                    rt_drive = (-r_op_e).clamp_min(0.0) * elig_pos
                    op_brp_pending = (sp_drive, rt_drive, elig_pos)
                    tag_drv = ((self.op_mult - 1.15).clamp_min(0.0) / 1.05) * r_op_e.clamp_min(0.0) * elig_pos
                    self.op_cons_tag.add_(
                        (float(p["brp_k_cons_tag_s"]) * tag_drv * (1.0 - self.op_cons_tag) - 0.50 * float(p["brp_k_cons_tag_s"]) * rt_drive * self.op_cons_tag) * dt_s
                    ).clamp_(0.0, 1.0)
                    # Reversal labilization: sustained punishment below 0.85x unlocks consolidated Brp into labile pool
                    labil_op = (0.45 * ((0.85 - self.op_mult).clamp_min(0.0) / 0.35) * rt_drive * dt_s).clamp(0.0, 1.0)
                    dx_rev_op = self.op_brp_cons * labil_op
                    self.op_brp_cons.sub_(dx_rev_op).clamp_min_(0.0)
                    self.op_brp_labile.add_(dx_rev_op)

            u_mn_eff_node: torch.Tensor | None = None
            if self.op_mn_global_i.numel() > 0:
                e_mn_ex = (self.op_e_mn - 1.12 * self.op_e_mn_base).clamp_min(0.0)
                u_mn = self._rutabaga_gate(e_mn_ex, op_half)
                r_mn = (self.op_reaff_mn / 0.18).clamp(0.0, 1.0)
                mn_leg_c = self.op_mn_leg.clamp_min(0)
                mn_has_leg = self.op_mn_leg >= 0
                mn_hold = torch.where(mn_has_leg, self._leg_hold_reaff_6.index_select(0, mn_leg_c), torch.zeros_like(u_mn))
                r_mn_val = torch.where(mn_has_leg, r_leg_6.index_select(0, mn_leg_c), r_val_t.expand(self.op_mn_global_i.numel()))
                mn_act = r_mn_val.abs() > 0.03
                u_mn_eff_node = torch.maximum(u_mn, torch.maximum(r_mn * (r_mn >= 0.12).to(dtype=u_mn.dtype), mn_hold))
                cand_vth = (self.op_vth_offset - float(p["op_k_vth_mv_s"]) * g_arousal_t * r_mn_val * u_mn_eff_node * dt_s).clamp(-vlim, vlim)
                self.op_vth_offset.copy_(torch.where(mn_act, cand_vth, self.op_vth_offset))
                # Gentle unconsolidated threshold decay prevents permanent -4 mV hair-trigger bystander drift
                self.op_vth_offset.mul_(1.0 - float(p["op_k_vth_decay_s"]) * (1.0 - self.op_mn_cons_tag) * dt_s)
                self.op_mn_cons_tag.add_(
                    (
                        float(p["brp_k_cons_tag_s"]) * r_mn_val.clamp_min(0.0) * u_mn_eff_node * (1.0 - self.op_mn_cons_tag)
                        - 0.50 * float(p["brp_k_cons_tag_s"]) * (-r_mn_val).clamp_min(0.0) * u_mn_eff_node * self.op_mn_cons_tag
                    )
                    * dt_s
                ).clamp_(0.0, 1.0)

            # Selective ipsilateral VNC_IN -> MN_6leg operant composition (postsynaptic MN + baseline-subtracted pre gate!)
            if self.enable_multihop_and_disinh_plasticity and (self.n_op_in_mn_edges > 0 or self.n_op_inh_mn_edges > 0):
                vnc_pre_ex = (self.vnc_r_pre - 1.12 * self.vnc_r_pre_base).clamp_min(0.0)
                up_vnc_ex = self._rutabaga_gate(vnc_pre_ex, op_half)
                if self.n_op_in_mn_edges > 0:
                    up_in = up_vnc_ex.index_select(0, self.op_in_mn_edge_pre)
                    if u_mn_eff_node is not None and self.op_in_mn_post_to_mn.numel() > 0:
                        valid_pm = self.op_in_mn_post_to_mn >= 0
                        post_g = torch.where(valid_pm, u_mn_eff_node.index_select(0, self.op_in_mn_post_to_mn.clamp_min(0)), torch.zeros_like(up_in))
                    else:
                        post_g = torch.zeros_like(up_in)
                    r_im = r_leg_6.index_select(0, self.op_in_mn_edge_leg.clamp_min(0))
                    im_act = r_im.abs() > 0.03
                    im_pos = r_im > 0.0
                    hr_im = torch.where(im_pos, (omax - self.op_in_mn_mult).clamp_min(0.0), (self.op_in_mn_mult - omin).clamp_min(0.0))
                    cand_im = (self.op_in_mn_mult + k_op_s * r_im * up_in * post_g * hr_im * dt_s).clamp(omin, omax)
                    self.op_in_mn_mult.copy_(torch.where(im_act, cand_im, self.op_in_mn_mult))
                if self.n_op_inh_mn_edges > 0:
                    up_ihm = up_vnc_ex.index_select(0, self.op_inh_mn_edge_pre)
                    if u_mn_eff_node is not None and self.op_inh_mn_post_to_mn.numel() > 0:
                        valid_im = self.op_inh_mn_post_to_mn >= 0
                        post_ihm = torch.where(valid_im, u_mn_eff_node.index_select(0, self.op_inh_mn_post_to_mn.clamp_min(0)), torch.zeros_like(up_ihm))
                    else:
                        post_ihm = torch.zeros_like(up_ihm)
                    r_ihm = r_leg_6.index_select(0, self.op_inh_mn_edge_leg.clamp_min(0))
                    ihm_act = r_ihm.abs() > 0.03
                    ihm_pos = r_ihm > 0.0
                    hr_ihm = torch.where(ihm_pos, (self.op_inh_mn_mult - omin).clamp_min(0.0), (omax - self.op_inh_mn_mult).clamp_min(0.0))
                    cand_ihm = (self.op_inh_mn_mult - float(p["inh_disinh_k_syn_s"]) * g_arousal_t * r_ihm * up_ihm * post_ihm * hr_ihm * dt_s).clamp(omin, omax)
                    self.op_inh_mn_mult.copy_(torch.where(ihm_act, cand_ihm, self.op_inh_mn_mult))

            # Ipsilateral VNC GABA_A/GluCla disinhibition (postsynaptic gate on op_inh_post_to_op!)
            if self.enable_multihop_and_disinh_plasticity and self.n_op_inh_edges > 0:
                up_oi = self._rutabaga_gate(self.op_inh_e_pre, op_half).index_select(0, self.op_inh_edge_pre)
                if uo_phasic is not None and reaff_op_node is not None and self.op_inh_post_to_op.numel() > 0:
                    op_post_act = torch.maximum(uo_phasic, reaff_op_node)
                    p2o = self.op_inh_post_to_op.index_select(0, self.op_inh_edge_post)
                    valid_o = p2o >= 0
                    post_oi = torch.where(valid_o, op_post_act.index_select(0, p2o.clamp_min(0)), torch.zeros_like(up_oi))
                else:
                    post_oi = torch.zeros_like(up_oi)
                r_oi = r_leg_6.index_select(0, self.op_inh_edge_leg.clamp_min(0))
                oi_act = r_oi.abs() > 0.03
                oi_pos = r_oi > 0.0
                # Inverted sign: reward -> inhibitory LTD (disinhibition toward 0.50x), punishment -> LTP (toward 2.20x)
                hr_oi = torch.where(oi_pos, (self.op_inh_mult - omin).clamp_min(0.0), (omax - self.op_inh_mult).clamp_min(0.0))
                cand_oi = (self.op_inh_mult - float(p["inh_disinh_k_syn_s"]) * g_arousal_t * r_oi * up_oi * post_oi * hr_oi * dt_s).clamp(omin, omax)
                self.op_inh_mult.copy_(torch.where(oi_act, cand_oi, self.op_inh_mult))

        # 7. Site 3: `LAL/MBON/PFL/GNG/CB/CL/IPS/SPS/VPN -> DN` + 2-Hop Relays + Disinhibition + Brp (zero-sync GPU)
        if self.enable_lal_dn_plasticity and self.n_lal_edges > 0:
            lmin, lmax = p["lal_w_min"], p["lal_w_max"]
            lhalf = p["lal_rate_half_hz"]
            w_opp_l = p["lal_wait_opp_gain"] if self.enable_opponent_z_wait else 0.0
            up_l = self._rutabaga_gate(self.lal_e_pre, lhalf)
            reaff_e = (self.lal_reaff_post / 0.18).clamp(0.0, 1.0).index_select(0, self.lal_edge_post)
            l_leg_c = self.lal_edge_leg.clamp_min(0)
            l_has_leg = self.lal_edge_leg >= 0
            l_hold = torch.where(l_has_leg, self._leg_hold_reaff_6.index_select(0, l_leg_c), torch.zeros_like(reaff_e))
            r_lal_e = torch.where(
                l_has_leg,
                r_leg_6.index_select(0, l_leg_c),
                torch.where(
                    self.lal_edge_is_r,
                    r_val_r_t.expand(self.n_lal_edges),
                    r_val_l_t.expand(self.n_lal_edges),
                ),
            )
            lal_e_active = r_lal_e.abs() > 0.03
            lal_e_pos = r_lal_e > 0.0
            if self.enable_opponent_z_wait:
                acted = ((self.lal_z_act >= 0.04) | (l_hold >= 0.12)).to(dtype=self.lal_mult.dtype)
                z_act_e = self.lal_z_act
            else:
                acted = ((reaff_e >= 0.12) | (l_hold >= 0.12)).to(dtype=self.lal_mult.dtype)
                z_act_e = self.lal_z_act * torch.maximum(reaff_e, l_hold) * acted
            z_wait_e = up_l.index_select(0, self.lal_edge_pre) * (1.0 - acted)
            dm_l_pos = k_lal_s * r_lal_e * (
                z_act_e * (lmax - self.lal_mult).clamp_min(0.0)
                - w_opp_l * z_wait_e * (self.lal_mult - lmin).clamp_min(0.0)
            ) * dt_s
            dm_l_neg = k_lal_s * r_lal_e * (
                z_act_e * (self.lal_mult - lmin).clamp_min(0.0)
                - (w_opp_l * wait_pain_gate) * z_wait_e * (lmax - self.lal_mult).clamp_min(0.0)
            ) * dt_s
            cand_l = (self.lal_mult + torch.where(lal_e_pos, dm_l_pos, dm_l_neg)).clamp(lmin, lmax)
            self.lal_mult.copy_(torch.where(lal_e_active, cand_l, self.lal_mult))
            if p["lal_k_decay_s"] > 0.0:
                self.lal_mult.add_(p["lal_k_decay_s"] * (1.0 - self.lal_mult) * (1.0 - self.lal_cons_tag) * dt_s).clamp_(lmin, lmax)

            if self.enable_structural_brp_plasticity and avail_brp_n is not None:
                av_l = avail_brp_n.index_select(0, self.lal_edge_pre_glob)
                sp_l = ((self.lal_mult - 1.25).clamp_min(0.0) / 0.95) * r_lal_e.clamp_min(0.0) * z_act_e * av_l
                rt_l = (-r_lal_e).clamp_min(0.0) * z_act_e
                lal_brp_pending = (sp_l, rt_l, z_act_e)
                tag_l = ((self.lal_mult - 1.15).clamp_min(0.0) / 1.05) * r_lal_e.clamp_min(0.0) * z_act_e
                self.lal_cons_tag.add_(
                    (float(p["brp_k_cons_tag_s"]) * tag_l * (1.0 - self.lal_cons_tag) - 0.50 * float(p["brp_k_cons_tag_s"]) * rt_l * self.lal_cons_tag) * dt_s
                ).clamp_(0.0, 1.0)
                labil_l = (0.45 * ((0.85 - self.lal_mult).clamp_min(0.0) / 0.35) * rt_l * dt_s).clamp(0.0, 1.0)
                dx_rev_l = self.lal_brp_cons * labil_l
                self.lal_brp_cons.sub_(dx_rev_l).clamp_min_(0.0)
                self.lal_brp_labile.add_(dx_rev_l)

            # 2-hop upstream visuomotor relay `(VPN|MBON|PFL) -> CB_Relay -> DN` with soft row normalization
            if self.enable_multihop_and_disinh_plasticity and self.n_lal_relay_edges > 0 and self._relay_to_dn_r.numel() > 0:
                dn_reaff_n = (self.lal_reaff_post / 0.18).clamp(0.0, 1.0)
                relay_reaff = torch.zeros(self.n_lal_relay_post, dtype=self.lal_relay_mult.dtype, device=self.device)
                relay_reaff.index_add_(0, self._relay_to_dn_r, self._relay_to_dn_w * dn_reaff_n.index_select(0, self._relay_to_dn_d))
                up_rl = self._rutabaga_gate(self.lal_relay_e_pre, lhalf).index_select(0, self.lal_relay_edge_pre)
                re_rl = (0.60 * relay_reaff).index_select(0, self.lal_relay_edge_post)
                rl_leg_c = self._relay_post_leg.clamp_min(0)
                rl_has_leg = self._relay_post_leg >= 0
                r_rl = torch.where(
                    rl_has_leg,
                    r_leg_6.index_select(0, rl_leg_c),
                    torch.where(
                        self._relay_post_is_r,
                        r_val_r_t.expand(self.n_lal_relay_post),
                        r_val_l_t.expand(self.n_lal_relay_post),
                    ),
                ).index_select(0, self.lal_relay_edge_post)
                rl_act = r_rl.abs() > 0.03
                rl_pos = r_rl > 0.0
                hr_rl = torch.where(rl_pos, (lmax - self.lal_relay_mult).clamp_min(0.0), (self.lal_relay_mult - lmin).clamp_min(0.0))
                cand_rl = (self.lal_relay_mult + float(p["relay_k_syn_s"]) * g_arousal_t * r_rl * up_rl * re_rl * hr_rl * dt_s).clamp(lmin, lmax)
                self.lal_relay_mult.copy_(torch.where(rl_act, cand_rl, self.lal_relay_mult))

                self._lal_relay_row_sum_buf.zero_()
                self._lal_relay_row_sum_buf.index_add_(0, self.lal_relay_edge_post, self.lal_relay_orig_w * self.lal_relay_mult)
                rat_rl = self.lal_relay_row_base_sum / self._lal_relay_row_sum_buf.clamp_min(1e-8)
                sc_rl = torch.where(self.lal_relay_row_can_norm, 1.0 + float(p["relay_norm_alpha"]) * (rat_rl - 1.0), torch.ones_like(rat_rl))
                norm_rl = (self.lal_relay_mult * sc_rl.index_select(0, self.lal_relay_edge_post)).clamp(lmin, lmax)
                self.lal_relay_mult.copy_(torch.where(rl_act, norm_rl, self.lal_relay_mult))

            # Brain `GABA_A`/`GluCla -> DN` inhibitory disinhibition (inverted valence sign; unmapped re_li=0.0!)
            if self.enable_multihop_and_disinh_plasticity and self.n_lal_inh_edges > 0:
                up_li = self._rutabaga_gate(self.lal_inh_e_pre, lhalf).index_select(0, self.lal_inh_edge_pre)
                if self._lal_inh_post_mapped:
                    dn_reaff_n = (self.lal_reaff_post / 0.18).clamp(0.0, 1.0)
                    p_map = self.lal_inh_post_to_lal_dn.index_select(0, self.lal_inh_edge_post)
                    valid_m = p_map >= 0
                    re_li = torch.where(valid_m, dn_reaff_n.index_select(0, p_map.clamp_min(0)), torch.zeros_like(up_li))
                else:
                    re_li = torch.zeros_like(up_li)
                li_leg_c = self.lal_inh_edge_leg.clamp_min(0)
                li_has_leg = self.lal_inh_edge_leg >= 0
                r_li = torch.where(
                    li_has_leg,
                    r_leg_6.index_select(0, li_leg_c),
                    torch.where(
                        self.lal_inh_edge_is_r,
                        r_val_r_t.expand(self.n_lal_inh_edges),
                        r_val_l_t.expand(self.n_lal_inh_edges),
                    ),
                )
                li_act = r_li.abs() > 0.03
                li_pos = r_li > 0.0
                hr_li = torch.where(li_pos, (self.lal_inh_mult - lmin).clamp_min(0.0), (lmax - self.lal_inh_mult).clamp_min(0.0))
                cand_li = (self.lal_inh_mult - float(p["inh_disinh_k_syn_s"]) * g_arousal_t * r_li * up_li * re_li * hr_li * dt_s).clamp(lmin, lmax)
                self.lal_inh_mult.copy_(torch.where(li_act, cand_li, self.lal_inh_mult))

        # Apply exact per-pre-neuron normalized structural Brp sprouting & maturation (`brp_labile + brp_cons <= bmax`)
        if self.enable_structural_brp_plasticity and (op_brp_pending is not None or lal_brp_pending is not None):
            k_sp = float(p["brp_k_sprout_s"])
            k_rt = float(p["brp_k_retract_s"])
            k_mat = float(p["brp_k_mature_s"])
            rem_n = (self._pre_brp_cap - self._pre_brp_used).clamp_min(0.0)
            req_n = torch.zeros_like(self._pre_brp_used)
            d_add_op = None
            d_add_lal = None
            if op_brp_pending is not None:
                sp_d, rt_d, _ = op_brp_pending
                self.op_brp_labile.mul_((1.0 - k_rt * rt_d * dt_s).clamp_min(0.0))
                cap_e_op = (bmax - self.op_brp_labile - self.op_brp_cons).clamp_min(0.0)
                d_add_op = torch.minimum(k_sp * sp_d * dt_s, cap_e_op)
                req_n.index_add_(0, self.op_edge_pre_glob, d_add_op)
            if lal_brp_pending is not None:
                sp_l, rt_l, _ = lal_brp_pending
                self.lal_brp_labile.mul_((1.0 - k_rt * rt_l * dt_s).clamp_min(0.0))
                cap_e_l = (bmax - self.lal_brp_labile - self.lal_brp_cons).clamp_min(0.0)
                d_add_lal = torch.minimum(k_sp * sp_l * dt_s, cap_e_l)
                req_n.index_add_(0, self.lal_edge_pre_glob, d_add_lal)
            scale_n = torch.where(req_n > 1e-8, (rem_n / req_n.clamp_min(1e-8)).clamp(0.0, 1.0), torch.ones_like(req_n))
            if d_add_op is not None:
                self.op_brp_labile.add_(d_add_op * scale_n.index_select(0, self.op_edge_pre_glob))
                xfer_op = (k_mat * self.op_cons_tag * self.op_brp_labile * dt_s).clamp_min(0.0)
                xfer_op = torch.minimum(xfer_op, (bmax - self.op_brp_cons).clamp_min(0.0))
                self.op_brp_cons.add_(xfer_op)
                self.op_brp_labile.sub_(xfer_op).clamp_min_(0.0)
            if d_add_lal is not None:
                self.lal_brp_labile.add_(d_add_lal * scale_n.index_select(0, self.lal_edge_pre_glob))
                xfer_l = (k_mat * self.lal_cons_tag * self.lal_brp_labile * dt_s).clamp_min(0.0)
                xfer_l = torch.minimum(xfer_l, (bmax - self.lal_brp_cons).clamp_min(0.0))
                self.lal_brp_cons.add_(xfer_l)
                self.lal_brp_labile.sub_(xfer_l).clamp_min_(0.0)
            self._pre_brp_used.zero_()
            if self.n_op_edges > 0:
                self._pre_brp_used.index_add_(0, self.op_edge_pre_glob, self.op_brp_labile + self.op_brp_cons)
            if self.n_lal_edges > 0:
                self._pre_brp_used.index_add_(0, self.lal_edge_pre_glob, self.lal_brp_labile + self.lal_brp_cons)

    @staticmethod
    def _vec_stats(t: torch.Tensor) -> tuple[float, float, float, float]:
        if t.numel() == 0:
            return 1.0, 0.0, 1.0, 1.0
        mean_v = float(t.mean().item())
        std_v = float(t.std(unbiased=False).item()) if t.numel() > 1 else 0.0
        min_v = float(t.min().item())
        max_v = float(t.max().item())
        return mean_v, std_v, min_v, max_v

    @torch.no_grad()
    def _refresh_metrics(self, *, updated: bool) -> None:
        if getattr(self, "_last_cx_gate_t", None) is not None:
            self._last_cx_gate = float(self._last_cx_gate_t.item())
        self._last_fb_valence = float(self._last_fb_valence_t.item())
        self._last_op_valence = self._last_fb_valence
        self._last_lal_valence = self._last_fb_valence
        cx_mean, _, cx_min, cx_max = self._vec_stats(self.cx_mult)
        al_mean, _, _, al_max = self._vec_stats(self.al_mult)
        vnc_mean, _, _, _ = self._vec_stats(self.vnc_mult)
        fbi_mean, _, fbi_min, fbi_max = self._vec_stats(self.fbi_mult)
        fbe_mean, _, _, fbe_max = self._vec_stats(self.fbe_mult)
        ka_mean, _, ka_min, _ = self._vec_stats(self.ka_mult)
        vnc_exc_mean = float(self.vnc_mult[self.vnc_edge_is_exc].mean().item()) if self.n_vnc_exc_edges > 0 else 1.0
        vnc_inh_mean = float(self.vnc_mult[~self.vnc_edge_is_exc].mean().item()) if self.n_vnc_inh_edges > 0 else 1.0

        self._last_metrics = {
            "cx_mult_mean": cx_mean,
            "cx_mult_min": cx_min,
            "cx_mult_max": cx_max,
            "cx_gate": float(self._last_cx_gate),
            "al_mult_mean": al_mean,
            "al_mult_max": al_max,
            "al_dishab_level": float(self.al_dishab_trace.item()),
            "vnc_mult_mean": vnc_mean,
            "vnc_exc_mult_mean": vnc_exc_mean,
            "vnc_inh_mult_mean": vnc_inh_mean,
            "fb_inh_mult_mean": fbi_mean,
            "fb_inh_mult_min": fbi_min,
            "fb_inh_mult_max": fbi_max,
            "fb_exc_mult_mean": fbe_mean,
            "fb_exc_mult_max": fbe_max,
            "fb_valence": float(self._last_fb_valence),
            "kc_apl_mult_mean": ka_mean,
            "kc_apl_mult_min": ka_min,
            "op_mult_mean": float(self.op_mult.mean().item()) if self.n_op_edges > 0 else 1.0,
            "op_vth_abs_max_mv": float(self.op_vth_offset.abs().max().item()) if self.op_mn_global_i.numel() > 0 else 0.0,
            "op_valence": float(self._last_op_valence),
            "lal_mult_mean": float(self.lal_mult.mean().item()) if self.n_lal_edges > 0 else 1.0,
            "lal_enabled": 1.0 if self.enable_lal_dn_plasticity else 0.0,
            "opponent_z_wait_enabled": 1.0 if self.enable_opponent_z_wait else 0.0,
            "frozen": 1.0 if self._frozen else 0.0,
            "updated": 1.0 if updated else 0.0,
        }

    @torch.no_grad()
    def summary(self) -> dict[str, Any]:
        cx_mean, cx_std, cx_min, cx_max = self._vec_stats(self.cx_mult)
        al_mean, al_std, al_min, al_max = self._vec_stats(self.al_mult)
        vnc_mean, vnc_std, vnc_min, vnc_max = self._vec_stats(self.vnc_mult)
        fbi_mean, fbi_std, fbi_min, fbi_max = self._vec_stats(self.fbi_mult)
        fbe_mean, fbe_std, fbe_min, fbe_max = self._vec_stats(self.fbe_mult)
        ka_mean, ka_std, ka_min, ka_max = self._vec_stats(self.ka_mult)
        return {
            "preset": getattr(self._engine, "preset", "unknown"),
            "device": str(self.device),
            "frozen": bool(self._frozen),
            "step_count": int(self._step_count),
            "update_interval_ms": int(self.update_interval_ms),
            "total_plastic_edges": int(
                self.n_cx_edges
                + self.n_al_edges
                + self.n_vnc_edges
                + self.n_fbi_edges
                + self.n_fbe_edges
                + self.n_ka_edges
                + self.n_op_edges
                + self.n_lal_edges
            ),
            "cx_er_to_epg": {
                "n_edges": self.n_cx_edges,
                "mult_mean": cx_mean,
                "mult_std": cx_std,
                "mult_min": cx_min,
                "mult_max": cx_max,
                "cx_cue_weights_vis_pol_wind": self.cx_cue_weights_vis_pol_wind,
                "cx_dark_drift_deg_s": self.cx_dark_drift_deg_s,
                "pfna_wind_heading_rad": self.pfna_wind_heading_rad,
            },
            "al_alln_to_pn": {"n_edges": self.n_al_edges, "mult_mean": al_mean, "mult_std": al_std, "mult_min": al_min, "mult_max": al_max},
            "vnc_pre_to_mn": {"n_edges": self.n_vnc_edges, "mult_mean": vnc_mean, "mult_std": vnc_std, "mult_min": vnc_min, "mult_max": vnc_max},
            "fb_to_fc2_goal": {
                "n_inh_edges": self.n_fbi_edges,
                "n_exc_edges": self.n_fbe_edges,
                "inh_mult_mean": fbi_mean,
                "inh_mult_min": fbi_min,
                "inh_mult_max": fbi_max,
                "exc_mult_mean": fbe_mean,
                "exc_mult_max": fbe_max,
            },
            "kc_to_apl": {"n_edges": self.n_ka_edges, "mult_mean": ka_mean, "mult_std": ka_std, "mult_min": ka_min, "mult_max": ka_max},
        }

    def state_dict(self) -> dict[str, torch.Tensor]:
        if getattr(self, "_last_cx_gate_t", None) is not None:
            self._last_cx_gate = float(self._last_cx_gate_t.item())
        self._last_fb_valence = float(self._last_fb_valence_t.item())
        self._last_op_valence = self._last_fb_valence
        self._last_lal_valence = self._last_fb_valence
        _c = (lambda t: t.detach().cpu() if t.is_cuda else t.detach().clone())
        return {
            "cx_r_pre": _c(self.cx_r_pre),
            "cx_r_post": _c(self.cx_r_post),
            "cx_r_pen": _c(self.cx_r_pen),
            "cx_mult": _c(self.cx_mult),
            "cx_cue_weights": _c(self.cx_cue_weights),
            "cx_sky_grad_weight": _c(self.cx_sky_grad_weight),
            "cx_dark_drift_ou": _c(self.cx_dark_drift_ou),
            "cx_bump_phase_est": _c(self.cx_bump_phase_est),
            "pfna_wind_vec_allo": _c(self.pfna_wind_vec_allo),
            "al_r_pre": _c(self.al_r_pre),
            "al_r_post": _c(self.al_r_post),
            "al_r_pam": _c(self.al_r_pam),
            "al_r_ppl1": _c(self.al_r_ppl1),
            "al_dishab_trace": _c(self.al_dishab_trace),
            "al_mult": _c(self.al_mult),
            "vnc_r_pre": _c(self.vnc_r_pre),
            "vnc_r_pre_base": _c(self.vnc_r_pre_base),
            "vnc_ca_mn": _c(self.vnc_ca_mn),
            "vnc_mult": _c(self.vnc_mult),
            "fbi_r_pre": _c(self.fbi_r_pre),
            "fbi_r_post": _c(self.fbi_r_post),
            "fbi_mult": _c(self.fbi_mult),
            "fbe_r_pre": _c(self.fbe_r_pre),
            "fbe_r_post": _c(self.fbe_r_post),
            "fbe_mult": _c(self.fbe_mult),
            "ka_r_pre": _c(self.ka_r_pre),
            "ka_mult": _c(self.ka_mult),
            "op_e_pre": _c(self.op_e_pre),
            "op_e_post": _c(self.op_e_post),
            "op_e_mn": _c(self.op_e_mn),
            "op_e_post_base": _c(self.op_e_post_base),
            "op_e_mn_base": _c(self.op_e_mn_base),
            "op_cmd_post": _c(self.op_cmd_post),
            "op_reaff_post": _c(self.op_reaff_post),
            "op_z_act": _c(self.op_z_act),
            "op_cmd_mn": _c(self.op_cmd_mn),
            "op_reaff_mn": _c(self.op_reaff_mn),
            "op_mult": _c(self.op_mult),
            "op_vth_offset": _c(self.op_vth_offset),
            "op_mn_cons_tag": _c(self.op_mn_cons_tag),
            "lal_e_pre": _c(self.lal_e_pre),
            "lal_e_post": _c(self.lal_e_post),
            "lal_cmd_post": _c(self.lal_cmd_post),
            "lal_reaff_post": _c(self.lal_reaff_post),
            "lal_z_act": _c(self.lal_z_act),
            "lal_babble_ou": _c(self.lal_babble_ou),
            "lal_mult": _c(self.lal_mult),
            "lal_relay_e_pre": _c(self.lal_relay_e_pre),
            "lal_relay_mult": _c(self.lal_relay_mult),
            "op_in_mn_mult": _c(self.op_in_mn_mult),
            "op_inh_mn_mult": _c(self.op_inh_mn_mult),
            "lal_inh_e_pre": _c(self.lal_inh_e_pre),
            "lal_inh_mult": _c(self.lal_inh_mult),
            "op_inh_e_pre": _c(self.op_inh_e_pre),
            "op_inh_mult": _c(self.op_inh_mult),
            "op_brp_labile": _c(self.op_brp_labile),
            "op_brp_cons": _c(self.op_brp_cons),
            "op_cons_tag": _c(self.op_cons_tag),
            "lal_brp_labile": _c(self.lal_brp_labile),
            "lal_brp_cons": _c(self.lal_brp_cons),
            "lal_cons_tag": _c(self.lal_cons_tag),
            "_pam_ema_l_t": _c(self._pam_ema_l_t),
            "_pam_ema_r_t": _c(self._pam_ema_r_t),
            "_ppl1_ema_l_t": _c(self._ppl1_ema_l_t),
            "_ppl1_ema_r_t": _c(self._ppl1_ema_r_t),
            "_dan_ema_ready_t": _c(self._dan_ema_ready_t),
            "_dan_warmup_rem_t": _c(self._dan_warmup_rem_t),
            "_last_r_val_l_t": _c(self._last_r_val_l_t),
            "_last_r_val_r_t": _c(self._last_r_val_r_t),
            "_last_arousal_gain_t": _c(self._last_arousal_gain_t),
            "_leg_move_reaff_6": _c(self._leg_move_reaff_6),
            "_leg_hold_reaff_6": _c(self._leg_hold_reaff_6),
            "_leg_contact_ema_6": _c(self._leg_contact_ema_6),
            "_leg_contact_base_6": _c(self._leg_contact_base_6),
            "_leg_tarsal_sw_6": _c(self._leg_tarsal_sw_6),
            "_leg_tarsal_bt_6": _c(self._leg_tarsal_bt_6),
            "_leg_r_val_6": _c(self._leg_r_val_6),
            "an_reaff_lr": _c(self.an_reaff_lr),
            "meta_v153_flags": torch.tensor(
                [
                    1 if self.enable_multihop_and_disinh_plasticity else 0,
                    1 if self.enable_structural_brp_plasticity else 0,
                ],
                dtype=torch.int64,
            ),
            "home_vec_xy": _c(self.home_vec_xy),
            "pfl_rates_3": _c(self.pfl_rates_3),
            "pi_food_state": _c(self.pi_food_state),
            "meta_step_count": torch.tensor([self._step_count], dtype=torch.int64),
            "meta_update_interval_ms": torch.tensor([self.update_interval_ms], dtype=torch.int64),
            "meta_frozen": torch.tensor([1 if self._frozen else 0], dtype=torch.int64),
            "meta_last_cx_gate": torch.tensor([self._last_cx_gate], dtype=torch.float64),
            "meta_last_fb_valence": torch.tensor([self._last_fb_valence], dtype=torch.float64),
            "meta_cx_bump_seeded": torch.tensor([1 if self._cx_bump_seeded else 0], dtype=torch.int8),
            "meta_wind_ref_rad": torch.tensor(
                [1.0 if self._wind_ref_rad is not None else 0.0, float(self._wind_ref_rad or 0.0)],
                dtype=torch.float64,
            ),
            "meta_cx_rng_state": self.cx_rng.get_state().detach().cpu().clone(),
            "meta_edge_counts": torch.tensor(
                [self.n_cx_edges, self.n_al_edges, self.n_vnc_edges, self.n_fbi_edges, self.n_fbe_edges, self.n_ka_edges],
                dtype=torch.int64,
            ),
            "meta_op_flags": torch.tensor(
                [self.n_op_edges, 1 if self.enable_operant_vnc else 0, 1 if self.foxp_knockout else 0],
                dtype=torch.int64,
            ),
            "meta_last_op_valence": torch.tensor([self._last_op_valence], dtype=torch.float64),
            "meta_lal_flags": torch.tensor(
                [self.n_lal_edges, 1 if self.enable_lal_dn_plasticity else 0, 1 if self.enable_opponent_z_wait else 0],
                dtype=torch.int64,
            ),
            "meta_last_lal_valence": torch.tensor([self._last_lal_valence], dtype=torch.float64),
            "meta_exploration_babble_ns": torch.tensor([self.exploration_babble_ns], dtype=torch.float64),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if "meta_edge_counts" in state:
            counts = state["meta_edge_counts"].detach().cpu().tolist()
            expected = [self.n_cx_edges, self.n_al_edges, self.n_vnc_edges, self.n_fbi_edges, self.n_fbe_edges, self.n_ka_edges]
            if len(counts) == len(expected) and counts != expected:
                raise ValueError(f"PanCNSPlasticity edge count mismatch: state has {counts}, instance has {expected}")

        # Set clean v1.2 backward-compatibility defaults before restoring present keys
        self.cx_cue_weights[0] = 1.0
        self.cx_cue_weights[1] = 0.0
        self.cx_cue_weights[2] = 0.0
        self.cx_sky_grad_weight.zero_()
        self.cx_dark_drift_ou.zero_()
        self.cx_bump_phase_est[0] = 1.0
        self.cx_bump_phase_est[1] = 0.0
        self.pfna_wind_vec_allo.zero_()
        self.pfl_rates_3.zero_()
        self.pi_food_state.zero_()
        self._cx_bump_seeded = False
        self._wind_ref_rad = None
        self.op_e_pre.zero_()
        self.op_e_post.zero_()
        self.op_e_mn.zero_()
        self.op_e_post_base.zero_()
        self.op_e_mn_base.zero_()
        self.op_cmd_post.zero_()
        self.op_reaff_post.zero_()
        self.op_z_act.zero_()
        self.op_cmd_mn.zero_()
        self.op_reaff_mn.zero_()
        self.op_mult.fill_(1.0)
        self.op_vth_offset.zero_()
        self.op_mn_cons_tag.zero_()
        self.enable_operant_vnc = True
        self.foxp_knockout = False
        self._last_op_valence = 0.0
        self.lal_e_pre.zero_()
        self.lal_e_post.zero_()
        self.lal_cmd_post.zero_()
        self.lal_reaff_post.zero_()
        self.lal_z_act.zero_()
        self.lal_babble_ou.zero_()
        self.lal_mult.fill_(1.0)
        self.lal_relay_e_pre.zero_()
        self.lal_relay_mult.fill_(1.0)
        self.vnc_r_pre_base.zero_()
        self.op_in_mn_mult.fill_(1.0)
        self.op_inh_mn_mult.fill_(1.0)
        self.lal_inh_e_pre.zero_()
        self.lal_inh_mult.fill_(1.0)
        self.op_inh_e_pre.zero_()
        self.op_inh_mult.fill_(1.0)
        self.op_brp_labile.zero_()
        self.op_brp_cons.zero_()
        self.op_cons_tag.zero_()
        self.lal_brp_labile.zero_()
        self.lal_brp_cons.zero_()
        self.lal_cons_tag.zero_()
        self._pam_ema_l_t.zero_()
        self._pam_ema_r_t.zero_()
        self._ppl1_ema_l_t.zero_()
        self._ppl1_ema_r_t.zero_()
        self._dan_ema_ready_t.zero_()
        self._dan_warmup_rem_t.fill_(0.0 if ("_dan_ema_ready_t" in state and "_dan_warmup_rem_t" not in state) else 300.0)
        self._last_r_val_l_t.zero_()
        self._last_r_val_r_t.zero_()
        self._last_arousal_gain_t.fill_(1.0)
        self._leg_move_reaff_6.zero_()
        self._leg_hold_reaff_6.zero_()
        self._leg_contact_ema_6.zero_()
        self._leg_contact_base_6.zero_()
        self._leg_tarsal_sw_6.zero_()
        self._leg_tarsal_bt_6.zero_()
        self._leg_r_val_6.zero_()
        self.an_reaff_lr.zero_()
        self.enable_lal_dn_plasticity = False
        self.enable_opponent_z_wait = False
        self.enable_multihop_and_disinh_plasticity = True
        self.enable_structural_brp_plasticity = True
        self.exploration_babble_ns = 0.0
        self._last_lal_valence = 0.0
        self.cx_rng.manual_seed(self._cx_seed)
        if self._last_cx_gate_t is not None:
            self._last_cx_gate_t.fill_(float(self.params["cx_gate_base"]))

        tensor_names = (
            "cx_r_pre", "cx_r_post", "cx_r_pen", "cx_mult",
            "cx_cue_weights", "cx_sky_grad_weight", "cx_dark_drift_ou", "cx_bump_phase_est", "pfna_wind_vec_allo",
            "al_r_pre", "al_r_post", "al_r_pam", "al_r_ppl1", "al_dishab_trace", "al_mult",
            "vnc_r_pre", "vnc_r_pre_base", "vnc_ca_mn", "vnc_mult",
            "fbi_r_pre", "fbi_r_post", "fbi_mult",
            "fbe_r_pre", "fbe_r_post", "fbe_mult",
            "ka_r_pre", "ka_mult",
            "op_e_pre", "op_e_post", "op_e_mn", "op_e_post_base", "op_e_mn_base",
            "op_cmd_post", "op_reaff_post", "op_z_act",
            "op_cmd_mn", "op_reaff_mn", "op_mult", "op_vth_offset", "op_mn_cons_tag",
            "lal_e_pre", "lal_e_post", "lal_cmd_post", "lal_reaff_post", "lal_z_act",
            "lal_babble_ou", "lal_mult",
            "lal_relay_e_pre", "lal_relay_mult", "op_in_mn_mult", "op_inh_mn_mult",
            "lal_inh_e_pre", "lal_inh_mult", "op_inh_e_pre", "op_inh_mult",
            "op_brp_labile", "op_brp_cons", "op_cons_tag",
            "lal_brp_labile", "lal_brp_cons", "lal_cons_tag",
            "_pam_ema_l_t", "_pam_ema_r_t", "_ppl1_ema_l_t", "_ppl1_ema_r_t", "_dan_ema_ready_t", "_dan_warmup_rem_t",
            "_last_r_val_l_t", "_last_r_val_r_t", "_last_arousal_gain_t",
            "_leg_move_reaff_6", "_leg_hold_reaff_6", "_leg_contact_ema_6", "_leg_contact_base_6",
            "_leg_tarsal_sw_6", "_leg_tarsal_bt_6", "_leg_r_val_6",
            "an_reaff_lr",
            "home_vec_xy", "pfl_rates_3", "pi_food_state",
        )
        for name in tensor_names:
            if name not in state:
                continue
            dst: torch.Tensor = getattr(self, name)
            src = state[name].detach().to(device=self.device, dtype=dst.dtype)
            if src.shape != dst.shape:
                raise ValueError(f"Shape mismatch for '{name}': state has {tuple(src.shape)}, expected {tuple(dst.shape)}")
            dst.copy_(src)

        if "meta_step_count" in state:
            self._step_count = int(state["meta_step_count"].detach().cpu().reshape(-1)[0].item())
        if "meta_update_interval_ms" in state:
            self.update_interval_ms = max(1, int(state["meta_update_interval_ms"].detach().cpu().reshape(-1)[0].item()))
            self.dt_upd_s = (self.dt_ms * float(self.update_interval_ms)) / 1000.0
        if "meta_frozen" in state:
            self._frozen = bool(int(state["meta_frozen"].detach().cpu().reshape(-1)[0].item()) != 0)
        if "meta_last_cx_gate" in state:
            self._last_cx_gate = float(state["meta_last_cx_gate"].detach().cpu().reshape(-1)[0].item())
        if "meta_last_fb_valence" in state:
            self._last_fb_valence = float(state["meta_last_fb_valence"].detach().cpu().reshape(-1)[0].item())
        else:
            self._last_fb_valence = 0.0
        self._last_fb_valence_t.fill_(float(self._last_fb_valence))
        if "meta_cx_bump_seeded" in state:
            self._cx_bump_seeded = bool(int(state["meta_cx_bump_seeded"].detach().cpu().reshape(-1)[0].item()) != 0)
        if "meta_wind_ref_rad" in state:
            wr = state["meta_wind_ref_rad"].detach().cpu().reshape(-1).tolist()
            self._wind_ref_rad = float(wr[1]) if (len(wr) >= 2 and wr[0] > 0.5) else None
        if "meta_cx_rng_state" in state:
            rng_st = state["meta_cx_rng_state"].detach().to(device="cpu", dtype=torch.uint8).contiguous()
            self.cx_rng.set_state(rng_st)
        if "meta_op_flags" in state:
            opf = state["meta_op_flags"].detach().cpu().tolist()
            if len(opf) >= 3:
                self.enable_operant_vnc = bool(opf[1] != 0)
                self.foxp_knockout = bool(opf[2] != 0)
        if "meta_last_op_valence" in state:
            self._last_op_valence = float(state["meta_last_op_valence"].detach().cpu().reshape(-1)[0].item())
        if "meta_lal_flags" in state:
            lf = state["meta_lal_flags"].detach().cpu().tolist()
            if len(lf) >= 2:
                self.enable_lal_dn_plasticity = bool(lf[1] != 0)
            if len(lf) >= 3:
                self.enable_opponent_z_wait = bool(lf[2] != 0)
        if "meta_last_lal_valence" in state:
            self._last_lal_valence = float(state["meta_last_lal_valence"].detach().cpu().reshape(-1)[0].item())
        if "meta_exploration_babble_ns" in state:
            self.exploration_babble_ns = float(state["meta_exploration_babble_ns"].detach().cpu().reshape(-1)[0].item())
        if "meta_v153_flags" in state:
            vf = state["meta_v153_flags"].detach().cpu().tolist()
            if len(vf) >= 1:
                self.enable_multihop_and_disinh_plasticity = bool(vf[0] != 0)
            if len(vf) >= 2:
                self.enable_structural_brp_plasticity = bool(vf[1] != 0)

        self._push_weights_to_engine(self._engine)
        self._refresh_metrics(updated=False)
