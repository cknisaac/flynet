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
    "op_k_decay_s": 0.0005,
    # 7. Site 3 (OPTIONAL, OFF by default; anatomically inferred hypothesis):
    #    `MBON/PFL/LAL/SMP/VES/CRE/PS/VPN -> DN` 3-factor neuromodulatory plasticity with
    #    universal per-DN 2-stage action-receipt reafference (`z_act` vs `z_wait`, tau=85 ms).
    "reaff_tau_ms": 85.0,
    "reaff_elig_tau_ms": 140.0,
    "lal_w_min": 0.50,
    "lal_w_max": 2.20,
    "lal_k_syn_s": 2.40,
    "lal_rate_half_hz": 18.0,
    "lal_k_decay_s": 0.0005,
    "lal_wait_opp_gain": 0.35,
    "op_wait_opp_gain": 0.25,
    "explore_babble_tau_ms": 45.0,
    # Synaptic Homeostasis Hypothesis (SHY) slow-wave sleep renormalization
    "k_shy_sleep_s": 0.12,
    # Shared GPCR half-activation constant (aligned to MaleCNSEngine `gpcr_k_half = 0.35`!)
    "gpcr_k_half": 0.35,
}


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
        self.op_cmd_post = torch.zeros(self.n_op_post, dtype=dtype, device=dev)
        self.op_reaff_post = torch.zeros(self.n_op_post, dtype=dtype, device=dev)
        self.op_z_act = torch.zeros(self.n_op_edges, dtype=dtype, device=dev)
        self.op_cmd_mn = torch.zeros(self.op_mn_global_i.numel(), dtype=dtype, device=dev)
        self.op_reaff_mn = torch.zeros(self.op_mn_global_i.numel(), dtype=dtype, device=dev)
        self.op_mult = torch.ones(self.n_op_edges, dtype=dtype, device=dev)
        self.op_vth_offset = torch.zeros(self.op_mn_global_i.numel(), dtype=dtype, device=dev)
        self._last_op_valence: float = 0.0

        # 7. Site 3 (OPTIONAL, OFF by default; anatomically inferred hypothesis):
        #    `MBON/PFL/LAL/SMP/VES/CRE/PS/VPN -> DN` with universal per-DN 85 ms action-receipt reafference,
        #    hemisphere AN_L/AN_R -> DAN corollary discharge, and optional endogenous exploratory babbling.
        self.enable_lal_dn_plasticity: bool = False
        self.enable_opponent_z_wait: bool = False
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

        # Home-vector allocentric path-integration trace across `hDeltaB` / `FC2` columns
        self.home_vec_xy = torch.zeros(2, dtype=dtype, device=dev)
        # Live filtered firing rates (Hz) for `[PFL3_L, PFL3_R, PFL2]` and sucrose homing `[memory, active]`
        self.pfl_rates_3 = torch.zeros(3, dtype=dtype, device=dev)
        self.pi_food_state = torch.zeros(2, dtype=dtype, device=dev)
        self._zero_scalar = torch.zeros((), dtype=dtype, device=dev)
        self._one_scalar = torch.ones((), dtype=dtype, device=dev)

        self._last_cx_gate: float = float(params["cx_gate_base"])
        self._last_cx_gate_t: torch.Tensor | None = None
        self._last_fb_valence: float = 0.0
        self._last_metrics: dict[str, float] = {}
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
        #     `MBON/PFL/LAL/SMP/VES/CRE/PS/VPN -> DN` excitatory 3-factor neuromodulatory plasticity ---
        lal_pre_mask = np.array(
            [
                ct.upper().startswith(("MBON", "PFL", "LAL", "SMP", "VES", "CRE", "PS", "AVLP", "PVLP", "PLP", "AOTU"))
                or sc in ("lal_neuron", "smp_neuron", "visual_projection")
                for ct, sc in zip(cts, scs)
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

        # Hemisphere-local ascending-neuron (AN_L/AN_R) -> MB DAN corollary-discharge pools (Zolin et al. 2021)
        sds_arr = np.asarray(t.get("sides", np.array([""] * n))).astype(str)
        an_mask = np.array([sc in ("ascending_neuron", "sensory_ascending", "efferent_ascending", "ascending") for sc in scs], dtype=bool)
        dan_mask = np.array([ct.upper().startswith(("PAM", "PPL1")) for ct in cts], dtype=bool)
        self.an_l_idx = torch.from_numpy(np.where(an_mask & (sds_arr == "L"))[0].astype(np.int64)).to(device=dev, dtype=torch.long)
        self.an_r_idx = torch.from_numpy(np.where(an_mask & (sds_arr == "R"))[0].astype(np.int64)).to(device=dev, dtype=torch.long)
        self.dan_l_idx = torch.from_numpy(np.where(dan_mask & (sds_arr == "L"))[0].astype(np.int64)).to(device=dev, dtype=torch.long)
        self.dan_r_idx = torch.from_numpy(np.where(dan_mask & (sds_arr == "R"))[0].astype(np.int64)).to(device=dev, dtype=torch.long)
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
        for mult_t in (
            self.cx_mult,
            self.al_mult,
            self.vnc_mult,
            self.fbi_mult,
            self.fbe_mult,
            self.ka_mult,
            self.op_mult,
            self.lal_mult,
        ):
            if mult_t.numel() > 0:
                is_pot = mult_t > 1.0
                m_pot = 1.0 + (mult_t - 1.0) * (1.0 - rate)
                m_dep = mult_t + (1.0 - mult_t) * (0.25 * rate)
                mult_t.copy_(torch.where(is_pot, m_pot, m_dep))
        self._push_weights_to_engine(self._engine)

    @torch.no_grad()
    def _push_weights_to_engine(self, engine: Any | None = None) -> None:
        eng = self._engine if engine is None else engine
        if eng is None:
            return
        sync_fn = getattr(eng, "update_w_tri_values", None)
        pairs = (
            (self.n_cx_edges, self.cx_csr_pos, self.cx_orig_w, self.cx_mult),
            (self.n_al_edges, self.al_csr_pos, self.al_orig_w, self.al_mult),
            (self.n_vnc_edges, self.vnc_csr_pos, self.vnc_orig_w, self.vnc_mult),
            (self.n_fbi_edges, self.fbi_csr_pos, self.fbi_orig_w, self.fbi_mult),
            (self.n_fbe_edges, self.fbe_csr_pos, self.fbe_orig_w, self.fbe_mult),
            (self.n_ka_edges, self.ka_csr_pos, self.ka_orig_w, self.ka_mult),
            (self.n_op_edges, self.op_csr_pos, self.op_orig_w, self.op_mult),
            (self.n_lal_edges, self.lal_csr_pos, self.lal_orig_w, self.lal_mult),
        )
        if callable(sync_fn):
            for cnt, pos, orig, mult in pairs:
                if cnt > 0:
                    sync_fn(pos, orig * mult)
        else:
            vals = eng.w_tri_gpu.values()
            for cnt, pos, orig, mult in pairs:
                if cnt > 0:
                    vals.index_copy_(0, pos, orig * mult)
        if self.op_mn_global_i.numel() > 0 and hasattr(eng, "v_th") and hasattr(eng, "_v_th_base"):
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
        self.vnc_ca_mn.zero_()
        self.fbi_r_pre.zero_()
        self.fbi_r_post.zero_()
        self.fbe_r_pre.zero_()
        self.fbe_r_post.zero_()
        self.ka_r_pre.zero_()
        self.op_e_pre.zero_()
        self.op_e_post.zero_()
        self.op_e_mn.zero_()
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
        self._step_count = 0
        self._last_cx_gate = float(self.params["cx_gate_base"])
        self._last_cx_gate_t = None
        self._last_fb_valence = 0.0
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
            self.lal_mult.fill_(1.0)
            self._push_weights_to_engine(self._engine)
        else:
            # Re-apply persisted plastic weights & intrinsic op_vth_offset after engine.reset_state()
            self._push_weights_to_engine(self._engine)

        self._refresh_metrics(updated=False)

    @staticmethod
    def _sample_activity(sp_1d: torch.Tensor, gr_1d: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return sp_1d.index_select(0, idx) + gr_1d.index_select(0, idx)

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
        sky_grad_angle_rad: float | None = None,
        home_vec_xy: Any = None,
        ka_local_da: torch.Tensor | None = None,
        wind_fwd: float = 0.0,
        wind_lat: float = 0.0,
        wind_upwind_gate: float = 0.0,
        return_metrics: bool = True,
    ) -> dict[str, float]:
        """Advance all 5 Pan-CNS plasticity circuits using strictly causal connectome activity (no analytical CX/DN bypasses)."""
        eng = self._engine if engine is None else engine
        p = self.params
        dt_s_1 = self.dt_ms * 1e-3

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
                hd_w, _ = eng.compute_cx_compass()
                wx_allo = w_fwd_f * math.cos(hd_w) - w_lat_f * math.sin(hd_w)
                wy_allo = w_fwd_f * math.sin(hd_w) + w_lat_f * math.cos(hd_w)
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
            self.vnc_r_pre.mul_(self._q_vnc_pre).add_(self._sample_activity(sp_1d, gr_1d, self.vnc_pre_global), alpha=(1.0 - self._q_vnc_pre) * rs)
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
            and self.n_lal_post > 0
            and bool(getattr(eng, "enable_ou_noise", False))
            and float(getattr(eng, "ou_noise_scale", 0.0)) > 0.0
        ):
            sig_b = math.sqrt(max(0.0, 1.0 - self._q_babble * self._q_babble))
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
            # 2-stage 85 ms internal postsynaptic spike-history / efference eligibility cascade (per-post target)
            self.op_reaff_post.mul_(self._q_reaff).add_(self.op_cmd_post, alpha=1.0 - self._q_reaff)
            sp_op_cl = sp_op_post.clamp(0.0, 1.0)
            self.op_cmd_post.copy_(torch.maximum(self.op_cmd_post * self._q_reaff, sp_op_cl))
            sw_op = torch.maximum(sp_op_cl, ((self.op_cmd_post - 0.55) / 0.45).clamp(0.0, 1.0))
            up_op_r = self.op_e_pre / (self.op_e_pre + p["op_rate_half_hz"])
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
            up_l_r = self.lal_e_pre / (self.lal_e_pre + p["lal_rate_half_hz"])
            self.lal_z_act.mul_(self._q_reaff_elig)
            self.lal_z_act.copy_(
                torch.maximum(
                    self.lal_z_act,
                    up_l_r.index_select(0, self.lal_edge_pre) * sw_ld.index_select(0, self.lal_edge_post),
                )
            )

        self._step_count += 1
        do_update = (not self._frozen) and (self._step_count % self.update_interval_ms == 0)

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
            self._last_cx_gate_t = g_cx.detach()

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
        fb_ts: list[torch.Tensor] = []
        fb_tags: list[str] = []
        if self.al_r_pam.numel():
            fb_ts.append(self.al_r_pam.mean().reshape(()).to(dtype=torch.float32))
            fb_tags.append("pam")
        if self.al_r_ppl1.numel():
            fb_ts.append(self.al_r_ppl1.mean().reshape(()).to(dtype=torch.float32))
            fb_tags.append("ppl")
        if hasattr(eng, "c_da_fb"):
            fb_ts.append(torch.as_tensor(eng.c_da_fb, dtype=torch.float32, device=self.device).reshape(-1)[0])
            fb_tags.append("da")
        fb_map: dict[str, float] = {}
        if fb_ts:
            for tag_k, v_k in zip(fb_tags, torch.stack(fb_ts).detach().cpu().tolist()):
                fb_map[tag_k] = float(v_k)
        pam_hz = fb_map.get("pam", 0.0)
        ppl_hz = fb_map.get("ppl", 0.0)
        da_fb = fb_map.get("da", 0.0)
        if valence_override is not None:
            r_val = float(max(-1.0, min(1.0, valence_override)))
        else:
            r_val = float(
                max(
                    -1.0,
                    min(
                        1.0,
                        (max(0.0, pam_hz - 9.0) - max(0.0, ppl_hz - 9.0)) / 22.0 + 0.8 * (da_fb / (k_h + da_fb)),
                    ),
                )
            )
        self._last_fb_valence = r_val

        if abs(r_val) > 0.02:
            fb_half = p["fb_rate_half_hz"]
            an_bg_fb = getattr(eng, "an_broadcast_gains", None)
            if an_bg_fb is not None and an_bg_fb.numel() >= 2:
                k_fb = p["fb_k_goal_s"] * (1.0 + 0.35 * an_bg_fb[1].clamp(0.0, 1.0))
            else:
                k_fb = p["fb_k_goal_s"]
            if self.n_fbi_edges > 0:
                ui_pre = self.fbi_r_pre / (self.fbi_r_pre + fb_half)
                # Use live subthreshold + spiking activity on FC2 columns so active goal column is tagged!
                v_post_i = (eng.v_dend_mV.index_select(0, self.fbi_post_global) - (eng.e_l.squeeze(1).index_select(0, self.fbi_post_global) + 2.0)).clamp_min(0.0) / 15.0
                ui_post = torch.clamp(self.fbi_r_post / (self.fbi_r_post + fb_half) + 0.5 * v_post_i, 0.0, 1.5)
                co_i = ui_pre.index_select(0, self.fbi_edge_pre) * ui_post.index_select(0, self.fbi_edge_post)
                imin, imax = p["fb_inh_w_min"], p["fb_inh_w_max"]
                # Reward (r_val > 0) depresses FB_tang -> FC2 inhibition (carves goal trough!); punishment potentiates it!
                hr_i = (self.fbi_mult - imin) if r_val > 0.0 else (imax - self.fbi_mult)
                self.fbi_mult.add_(-k_fb * r_val * co_i * hr_i.clamp_min(0.0) * dt_s).clamp_(imin, imax)

                self._fbi_row_sum_buf.zero_()
                self._fbi_row_sum_buf.index_add_(0, self.fbi_edge_post, self.fbi_orig_w * self.fbi_mult)
                rat_i = self.fbi_row_base_sum / self._fbi_row_sum_buf.clamp_min(1e-8)
                sc_i = torch.where(self.fbi_row_can_norm, 1.0 + p["fb_norm_alpha"] * (rat_i - 1.0), torch.ones_like(rat_i))
                self.fbi_mult.mul_(sc_i.index_select(0, self.fbi_edge_post)).clamp_(imin, imax)

            if self.n_fbe_edges > 0:
                ue_pre = self.fbe_r_pre / (self.fbe_r_pre + fb_half)
                v_post_e = (eng.v_dend_mV.index_select(0, self.fbe_post_global) - (eng.e_l.squeeze(1).index_select(0, self.fbe_post_global) + 2.0)).clamp_min(0.0) / 15.0
                ue_post = torch.clamp(self.fbe_r_post / (self.fbe_r_post + fb_half) + 0.5 * v_post_e, 0.0, 1.5)
                co_e = ue_pre.index_select(0, self.fbe_edge_pre) * ue_post.index_select(0, self.fbe_edge_post)
                emin, emax = p["fb_exc_w_min"], p["fb_exc_w_max"]
                hr_e = (emax - self.fbe_mult) if r_val > 0.0 else (self.fbe_mult - emin)
                self.fbe_mult.add_(k_fb * r_val * co_e * hr_e.clamp_min(0.0) * dt_s).clamp_(emin, emax)

                self._fbe_row_sum_buf.zero_()
                self._fbe_row_sum_buf.index_add_(0, self.fbe_edge_post, self.fbe_orig_w * self.fbe_mult)
                rat_e = self.fbe_row_base_sum / self._fbe_row_sum_buf.clamp_min(1e-8)
                sc_e = torch.where(self.fbe_row_can_norm, 1.0 + p["fb_norm_alpha"] * (rat_e - 1.0), torch.ones_like(rat_e))
                self.fbe_mult.mul_(sc_e.index_select(0, self.fbe_edge_post)).clamp_(emin, emax)

        # 5. Mushroom Body `KC -> APL` Local-Compartmental-DA Associative LTD (Liu & Davis 2009).
        #    Requires explicit local compartmental DA per KC/edge (`ka_local_da`); skips LTD when absent
        #    so brain-wide PAM/PPL1 firing rates never bleed globally across all KC -> APL synapses.
        if self.n_ka_edges > 0:
            kmin, kmax = p["ka_w_min"], p["ka_w_max"]
            if ka_local_da is not None:
                da_t = torch.as_tensor(ka_local_da, dtype=torch.float32, device=self.device).reshape(-1)
                if da_t.numel() == self.n_ka_pre:
                    da_pre = da_t.index_select(0, self.ka_edge_pre)
                elif da_t.numel() == self.n_kc_table and (self.ka_pre_kc_loc >= 0).all():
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

        # 6. VNC `aPKC`/`FoxP` Operant Motor Self-Learning (3-factor `DN -> VNC_IN/MN` + MN intrinsic `v_th`).
        #    Combines slow 600 ms tonic trace with universal per-target 85 ms action-receipt reafference (`z_act` vs `z_wait`).
        r_op = r_val
        self._last_op_valence = r_op
        if self.enable_operant_vnc and (not self.foxp_knockout):
            op_half = p["op_rate_half_hz"]
            omin, omax = p["op_w_min"], p["op_w_max"]
            vlim = p["op_vth_max_mv"]
            w_opp_op = p["op_wait_opp_gain"] if self.enable_opponent_z_wait else 0.0
            if abs(r_op) > 0.03:
                if self.n_op_edges > 0:
                    up = self.op_e_pre / (self.op_e_pre + op_half)
                    uo = self.op_e_post / (self.op_e_post + op_half)
                    reaff_op = (self.op_reaff_post / 0.18).clamp(0.0, 1.0).index_select(0, self.op_edge_post)
                    acted_op = (reaff_op >= 0.12).to(dtype=self.op_mult.dtype)
                    elig_slow = up.index_select(0, self.op_edge_pre) * uo.index_select(0, self.op_edge_post)
                    z_act_op = self.op_z_act * reaff_op * acted_op
                    z_wait_op = up.index_select(0, self.op_edge_pre) * (1.0 - acted_op)
                    elig_pos = torch.maximum(elig_slow, z_act_op)
                    if r_op > 0.0:
                        dm_op = p["op_k_syn_s"] * r_op * (
                            elig_pos * (omax - self.op_mult).clamp_min(0.0)
                            - w_opp_op * z_wait_op * (self.op_mult - omin).clamp_min(0.0)
                        ) * dt_s
                    else:
                        dm_op = p["op_k_syn_s"] * r_op * elig_pos * (self.op_mult - omin).clamp_min(0.0) * dt_s
                    self.op_mult.add_(dm_op).clamp_(omin, omax)
                if self.op_mn_global_i.numel() > 0:
                    u_mn = self.op_e_mn / (self.op_e_mn + op_half)
                    r_mn = (self.op_reaff_mn / 0.18).clamp(0.0, 1.0)
                    u_mn_eff = torch.maximum(u_mn, r_mn * (r_mn >= 0.12).to(dtype=u_mn.dtype))
                    # Reward lowers v_th of recently active MNs; punishment raises v_th (bounded +-4 mV)
                    self.op_vth_offset.add_(-p["op_k_vth_mv_s"] * r_op * u_mn_eff * dt_s).clamp_(-vlim, vlim)
            if self.n_op_edges > 0 and p["op_k_decay_s"] > 0.0:
                self.op_mult.add_(p["op_k_decay_s"] * (1.0 - self.op_mult) * dt_s).clamp_(omin, omax)

        # 7. Site 3 (OPTIONAL, OFF by default; anatomically inferred hypothesis):
        #    `MBON/PFL/LAL/SMP/VES/CRE/PS/VPN -> DN` 3-factor neuromodulatory plasticity with
        #    universal per-DN 85 ms action-receipt reafference (`z_act` vs `z_wait`, zero target action/backprop!).
        self._last_lal_valence = r_val
        if self.enable_lal_dn_plasticity and self.n_lal_edges > 0:
            lmin, lmax = p["lal_w_min"], p["lal_w_max"]
            lhalf = p["lal_rate_half_hz"]
            w_opp_l = p["lal_wait_opp_gain"] if self.enable_opponent_z_wait else 0.0
            if abs(r_val) > 0.03:
                up_l = self.lal_e_pre / (self.lal_e_pre + lhalf)
                reaff_e = (self.lal_reaff_post / 0.18).clamp(0.0, 1.0).index_select(0, self.lal_edge_post)
                acted = (reaff_e >= 0.12).to(dtype=self.lal_mult.dtype)
                z_act_e = self.lal_z_act * reaff_e * acted
                z_wait_e = up_l.index_select(0, self.lal_edge_pre) * (1.0 - acted)
                if r_val > 0.0:
                    dm_l = p["lal_k_syn_s"] * r_val * (
                        z_act_e * (lmax - self.lal_mult).clamp_min(0.0)
                        - w_opp_l * z_wait_e * (self.lal_mult - lmin).clamp_min(0.0)
                    ) * dt_s
                else:
                    dm_l = p["lal_k_syn_s"] * r_val * z_act_e * (self.lal_mult - lmin).clamp_min(0.0) * dt_s
                self.lal_mult.add_(dm_l).clamp_(lmin, lmax)
            if p["lal_k_decay_s"] > 0.0:
                self.lal_mult.add_(p["lal_k_decay_s"] * (1.0 - self.lal_mult) * dt_s).clamp_(lmin, lmax)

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
        return {
            "cx_r_pre": self.cx_r_pre.detach().cpu().clone(),
            "cx_r_post": self.cx_r_post.detach().cpu().clone(),
            "cx_r_pen": self.cx_r_pen.detach().cpu().clone(),
            "cx_mult": self.cx_mult.detach().cpu().clone(),
            "cx_cue_weights": self.cx_cue_weights.detach().cpu().clone(),
            "cx_sky_grad_weight": self.cx_sky_grad_weight.detach().cpu().clone(),
            "cx_dark_drift_ou": self.cx_dark_drift_ou.detach().cpu().clone(),
            "cx_bump_phase_est": self.cx_bump_phase_est.detach().cpu().clone(),
            "pfna_wind_vec_allo": self.pfna_wind_vec_allo.detach().cpu().clone(),
            "al_r_pre": self.al_r_pre.detach().cpu().clone(),
            "al_r_post": self.al_r_post.detach().cpu().clone(),
            "al_r_pam": self.al_r_pam.detach().cpu().clone(),
            "al_r_ppl1": self.al_r_ppl1.detach().cpu().clone(),
            "al_dishab_trace": self.al_dishab_trace.detach().cpu().clone(),
            "al_mult": self.al_mult.detach().cpu().clone(),
            "vnc_r_pre": self.vnc_r_pre.detach().cpu().clone(),
            "vnc_ca_mn": self.vnc_ca_mn.detach().cpu().clone(),
            "vnc_mult": self.vnc_mult.detach().cpu().clone(),
            "fbi_r_pre": self.fbi_r_pre.detach().cpu().clone(),
            "fbi_r_post": self.fbi_r_post.detach().cpu().clone(),
            "fbi_mult": self.fbi_mult.detach().cpu().clone(),
            "fbe_r_pre": self.fbe_r_pre.detach().cpu().clone(),
            "fbe_r_post": self.fbe_r_post.detach().cpu().clone(),
            "fbe_mult": self.fbe_mult.detach().cpu().clone(),
            "ka_r_pre": self.ka_r_pre.detach().cpu().clone(),
            "ka_mult": self.ka_mult.detach().cpu().clone(),
            "op_e_pre": self.op_e_pre.detach().cpu().clone(),
            "op_e_post": self.op_e_post.detach().cpu().clone(),
            "op_e_mn": self.op_e_mn.detach().cpu().clone(),
            "op_cmd_post": self.op_cmd_post.detach().cpu().clone(),
            "op_reaff_post": self.op_reaff_post.detach().cpu().clone(),
            "op_z_act": self.op_z_act.detach().cpu().clone(),
            "op_cmd_mn": self.op_cmd_mn.detach().cpu().clone(),
            "op_reaff_mn": self.op_reaff_mn.detach().cpu().clone(),
            "op_mult": self.op_mult.detach().cpu().clone(),
            "op_vth_offset": self.op_vth_offset.detach().cpu().clone(),
            "lal_e_pre": self.lal_e_pre.detach().cpu().clone(),
            "lal_e_post": self.lal_e_post.detach().cpu().clone(),
            "lal_cmd_post": self.lal_cmd_post.detach().cpu().clone(),
            "lal_reaff_post": self.lal_reaff_post.detach().cpu().clone(),
            "lal_z_act": self.lal_z_act.detach().cpu().clone(),
            "lal_babble_ou": self.lal_babble_ou.detach().cpu().clone(),
            "lal_mult": self.lal_mult.detach().cpu().clone(),
            "an_reaff_lr": self.an_reaff_lr.detach().cpu().clone(),
            "home_vec_xy": self.home_vec_xy.detach().cpu().clone(),
            "pfl_rates_3": self.pfl_rates_3.detach().cpu().clone(),
            "pi_food_state": self.pi_food_state.detach().cpu().clone(),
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
        self.op_cmd_post.zero_()
        self.op_reaff_post.zero_()
        self.op_z_act.zero_()
        self.op_cmd_mn.zero_()
        self.op_reaff_mn.zero_()
        self.op_mult.fill_(1.0)
        self.op_vth_offset.zero_()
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
        self.an_reaff_lr.zero_()
        self.enable_lal_dn_plasticity = False
        self.enable_opponent_z_wait = False
        self.exploration_babble_ns = 0.0
        self._last_lal_valence = 0.0
        self.cx_rng.manual_seed(self._cx_seed)
        self._last_cx_gate_t = None

        tensor_names = (
            "cx_r_pre", "cx_r_post", "cx_r_pen", "cx_mult",
            "cx_cue_weights", "cx_sky_grad_weight", "cx_dark_drift_ou", "cx_bump_phase_est", "pfna_wind_vec_allo",
            "al_r_pre", "al_r_post", "al_r_pam", "al_r_ppl1", "al_dishab_trace", "al_mult",
            "vnc_r_pre", "vnc_ca_mn", "vnc_mult",
            "fbi_r_pre", "fbi_r_post", "fbi_mult",
            "fbe_r_pre", "fbe_r_post", "fbe_mult",
            "ka_r_pre", "ka_mult",
            "op_e_pre", "op_e_post", "op_e_mn", "op_cmd_post", "op_reaff_post", "op_z_act",
            "op_cmd_mn", "op_reaff_mn", "op_mult", "op_vth_offset",
            "lal_e_pre", "lal_e_post", "lal_cmd_post", "lal_reaff_post", "lal_z_act",
            "lal_babble_ou", "lal_mult", "an_reaff_lr",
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

        self._push_weights_to_engine(self._engine)
        self._refresh_metrics(updated=False)
