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
    # 3. VNC SN_10ch / Premotor IN -> MN_6leg Homeostatic Gain Calibration
    "vnc_w_min": 0.50,
    "vnc_w_max": 1.80,
    "vnc_tau_pre_ms": 200.0,
    "vnc_tau_ca_ms": 500.0,
    "vnc_pre_thresh_hz": 2.0,
    "vnc_pre_half_hz": 20.0,
    "vnc_target_slow_hz": 25.0,
    "vnc_target_inter_hz": 15.0,
    "vnc_target_fast_hz": 8.0,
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
        self._cx_bump_seeded: bool = False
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

        def _er_pop_with_angles(prefix_tuple: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
            idx_np = np.array(
                [i for i, ct in enumerate(cts) if ct.upper().startswith(prefix_tuple)],
                dtype=np.int64,
            )
            if len(idx_np) == 0:
                return torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, dtype=torch.float32, device=dev)
            ang_np = np.linspace(-math.pi, math.pi, len(idx_np), endpoint=False, dtype=np.float32)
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
        vnc_pos_np = np.where((~occupied) & ((nt_block == 0) | (nt_block == 1)) & (sn_mask | vnc_in_mask)[pre_idx] & mn_mask[post_idx])[0]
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
            tgt = np.full(self.n_vnc_post, p["vnc_target_inter_hz"], dtype=np.float32)
            if mn_tier_all is not None:
                tiers = mn_tier_all[post_glob_np]
                tgt[tiers == 0] = p["vnc_target_slow_hz"]
                tgt[tiers == 1] = p["vnc_target_inter_hz"]
                tgt[tiers == 2] = p["vnc_target_fast_hz"]
            self.vnc_mn_target_hz = torch.from_numpy(tgt).to(device=dev, dtype=torch.float32)
        else:
            self.vnc_mn_target_hz = torch.zeros(0, dtype=torch.float32, device=dev)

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
        self.ka_orig_w = w_vals.index_select(0, self.ka_csr_pos).detach().clone().clamp_min_(0.0) if self.n_ka_edges else torch.zeros(0, dtype=torch.float32, device=dev)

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
        for mult_t in (self.cx_mult, self.al_mult, self.vnc_mult, self.fbi_mult, self.fbe_mult, self.ka_mult):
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
        )
        if callable(sync_fn):
            for cnt, pos, orig, mult in pairs:
                if cnt > 0:
                    sync_fn(pos, orig * mult)
            return
        vals = eng.w_tri_gpu.values()
        for cnt, pos, orig, mult in pairs:
            if cnt > 0:
                vals.index_copy_(0, pos, orig * mult)

    @torch.no_grad()
    def reset_state(self, reset_weights: bool = True) -> None:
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
        self.pfl_rates_3.zero_()
        self.pi_food_state.zero_()
        self._cx_bump_seeded = False
        self._wind_ref_rad = None
        self.cx_rng.manual_seed(self._cx_seed)
        self._step_count = 0
        self._last_cx_gate = float(self.params["cx_gate_base"])
        self._last_cx_gate_t = None
        self._last_fb_valence = 0.0

        if reset_weights:
            self.cx_mult.fill_(1.0)
            self.al_mult.fill_(1.0)
            self.vnc_mult.fill_(1.0)
            self.fbi_mult.fill_(1.0)
            self.fbe_mult.fill_(1.0)
            self.ka_mult.fill_(1.0)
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
        sky_grad_angle_rad: float = 0.0,
        wind_fwd: float = 0.0,
        wind_lat: float = 0.0,
        wind_upwind_gate: float = 0.0,
        return_metrics: bool = True,
    ) -> dict[str, float]:
        """Advance all 5 Pan-CNS plasticity circuits, Multi-Cue CX Fusion, Darkness Ring Attractor & FB Vectors by 1 ms."""
        eng = self._engine if engine is None else engine
        p = self.params
        dt_s_1 = self.dt_ms * 1e-3

        # 0. Multi-Cue CX Compass Fusion (Visual ER2/4d, Polarized Sky ER4m, Airflow ER1),
        #    Self-Sustaining Darkness Ring Attractor, Realistic ~3.2 deg/s OU Drift & PFNa -> hDeltaC Airflow Fusion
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
                # Hulse et al. (eLife 2021): ER4m polarization strongly suppresses conflicting dim ER2/ER3w landmarks
                # Warren et al. (JEB 2019): 4th skylight UV/Green spectral gradient cue feeds ER2/ER3w compass rings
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

            anchor_strength = max(c_vis, c_pol, c_wind, c_sky) if has_sky else max(c_vis, c_pol, c_wind)

            # Drive modality-specific ring neurons (ER4m pol -> MaleCNS GABA onto ER2/ER3w; ER1 wind; ER2/4d vis; ER2/3w skylight UV/Green)
            phi_pol = float(sky_pol_angle_rad) if sky_pol_angle_rad is not None else 0.0
            if c_pol > 0.05 and self.er4m_global_i.numel() > 0:
                g_pol = float(p["er4m_pol_gain_ns"]) * c_pol * (
                    0.35 + 0.65 * torch.clamp(torch.cos(self.er4m_pref_rad - phi_pol), min=0.0)
                )
                eng.add_external_conductance(self.er4m_global_i, g_exc_nS=g_pol)

            phi_wind = math.atan2(w_lat_f, w_fwd_f) if w_spd > 0.02 else 0.0
            if c_wind > 0.05 and self.er1_global_i.numel() > 0:
                g_er1 = float(p["er1_wind_gain_ns"]) * c_wind * (
                    0.20 + 0.80 * torch.clamp(torch.cos(self.er1_pref_rad - phi_wind), min=0.0)
                )
                eng.add_external_conductance(self.er1_global_i, g_exc_nS=g_er1)

            if c_vis > 0.05 and visual_landmark_rad is not None and self.er_vis_global_i.numel() > 0:
                phi_vis = float(visual_landmark_rad)
                g_vis_er = float(p["er_vis_lmk_gain_ns"]) * c_vis * (
                    0.20 + 0.80 * torch.clamp(torch.cos(self.er_vis_pref_rad - phi_vis), min=0.0)
                )
                eng.add_external_conductance(self.er_vis_global_i, g_exc_nS=g_vis_er)

            phi_sky = float(sky_grad_angle_rad)
            if has_sky and self.er_sky_global_i.numel() > 0:
                g_sky_er = float(p["er_sky_grad_gain_ns"]) * c_sky * (
                    0.20 + 0.80 * torch.clamp(torch.cos(self.er_sky_pref_rad - phi_sky), min=0.0)
                )
                eng.add_external_conductance(self.er_sky_global_i, g_exc_nS=g_sky_er)

            # Self-sustaining EPG ring attractor, cue anchoring & realistic darkness OU diffusion (~3.2 deg/s)
            if self.epg_global_i.numel() > 0 and hasattr(eng, "_epg_trace"):
                epg_act = eng._epg_trace
                epg_tot = float(epg_act.sum().item())
                if epg_tot > 0.15:
                    ex = float((epg_act * self.epg_cos).sum().item()) / epg_tot
                    ey = float((epg_act * self.epg_sin).sum().item()) / epg_tot
                    e_str = math.hypot(ex, ey)
                    if e_str > 0.15:
                        if not self._cx_bump_seeded:
                            self.cx_bump_phase_est[0] = ex / e_str
                            self.cx_bump_phase_est[1] = ey / e_str
                            self._cx_bump_seeded = True
                else:
                    ex = ey = e_str = 0.0

                # Green et al. (Nature 2017): active angular velocity is encoded by LEFT-RIGHT PEN_a asymmetry
                # (NOT symmetric EPG->PEN recurrence which fires both sides equally in darkness!)
                if self._pen_a_l_loc.numel() > 0 and self._pen_a_r_loc.numel() > 0:
                    r_pl = float(self.cx_r_pen.index_select(0, self._pen_a_l_loc).mean().item())
                    r_pr = float(self.cx_r_pen.index_select(0, self._pen_a_r_loc).mean().item())
                    pen_active = abs(r_pl - r_pr) > 30.0
                else:
                    pen_active = False
                g_sust = float(p["cx_dark_sustain_nS"])
                q_ou = self._q_cx_ou
                q_ph = self._q_cx_phase

                if anchor_strength >= 0.10:
                    # Active sensory anchor suppresses unanchored darkness diffusion noise!
                    self.cx_dark_drift_ou.mul_(q_ou)
                    w_v = float(self.cx_cue_weights[0].item())
                    w_p = float(self.cx_cue_weights[1].item())
                    w_w = float(self.cx_cue_weights[2].item())
                    ax = 0.0
                    ay = 0.0
                    if c_pol > 0.05 and (sky_pol_angle_rad is not None or c_pol >= 0.4):
                        ax += w_p * math.cos(phi_pol)
                        ay += w_p * math.sin(phi_pol)
                    if c_vis > 0.05 and visual_landmark_rad is not None:
                        phi_v = float(visual_landmark_rad)
                        ax += w_v * math.cos(phi_v)
                        ay += w_v * math.sin(phi_v)
                    if has_sky:
                        w_s = float(self.cx_sky_grad_weight[0].item())
                        w_s_eff = max(w_s, 0.25 * c_sky) if (c_vis <= 0.05 and c_pol <= 0.05 and c_wind <= 0.05) else w_s
                        ax += w_s_eff * math.cos(phi_sky)
                        ay += w_s_eff * math.sin(phi_sky)
                    if c_wind > 0.05:
                        # Okubo et al. (Neuron 2020): ER1 anchors heading relative to world wind axis (theta_head = wind_ref - phi_wind_ego)
                        if self._wind_ref_rad is None:
                            hd_init = math.atan2(float(self.cx_bump_phase_est[1].item()), float(self.cx_bump_phase_est[0].item())) if self._cx_bump_seeded else 0.0
                            self._wind_ref_rad = hd_init + phi_wind
                        theta_w_anc = self._wind_ref_rad - phi_wind
                        ax += w_w * math.cos(theta_w_anc)
                        ay += w_w * math.sin(theta_w_anc)
                    else:
                        self._wind_ref_rad = None
                    a_norm = math.hypot(ax, ay)
                    if a_norm > 1e-4:
                        ac = ax / a_norm
                        as_ = ay / a_norm
                        # Cue-weighted ER->EPG inhibitory trough + active ring sustain anchors bump smoothly!
                        cos_a = ac * self.epg_cos + as_ * self.epg_sin
                        g_anc = float(p["cx_cue_anchor_gain_ns"]) * anchor_strength
                        g_exc_epg = g_sust * torch.clamp(cos_a, min=0.0).pow(1.5)
                        g_inh_epg = g_anc * 0.55 * (1.0 - cos_a)
                        eng.add_external_conductance(self.epg_global_i, g_exc_nS=g_exc_epg, g_inh_nS=g_inh_epg)
                        self._cx_bump_seeded = True
                        pc = q_ph * float(self.cx_bump_phase_est[0].item()) + (1.0 - q_ph) * ac
                        ps = q_ph * float(self.cx_bump_phase_est[1].item()) + (1.0 - q_ph) * as_
                        pn = math.hypot(pc, ps)
                        if pn > 1e-5:
                            self.cx_bump_phase_est[0] = pc / pn
                            self.cx_bump_phase_est[1] = ps / pn
                    elif e_str > 0.15:
                        pc = q_ph * float(self.cx_bump_phase_est[0].item()) + (1.0 - q_ph) * (ex / e_str)
                        ps = q_ph * float(self.cx_bump_phase_est[1].item()) + (1.0 - q_ph) * (ey / e_str)
                        pn = math.hypot(pc, ps)
                        if pn > 1e-5:
                            self.cx_bump_phase_est[0] = pc / pn
                            self.cx_bump_phase_est[1] = ps / pn
                elif self._cx_bump_seeded:
                    self._wind_ref_rad = None
                    if pen_active:
                        # External PEN_a turn in darkness: track live EPG bump freely & decay OU noise!
                        self.cx_dark_drift_ou.mul_(q_ou)
                        if e_str > 0.15:
                            pc = q_ph * float(self.cx_bump_phase_est[0].item()) + (1.0 - q_ph) * (ex / e_str)
                            ps = q_ph * float(self.cx_bump_phase_est[1].item()) + (1.0 - q_ph) * (ey / e_str)
                            pn = math.hypot(pc, ps)
                            if pn > 1e-5:
                                self.cx_bump_phase_est[0] = pc / pn
                                self.cx_bump_phase_est[1] = ps / pn
                        pc = float(self.cx_bump_phase_est[0].item())
                        ps = float(self.cx_bump_phase_est[1].item())
                        cos_d = pc * self.epg_cos + ps * self.epg_sin
                        eng.add_external_conductance(
                            self.epg_global_i,
                            g_exc_nS=(0.85 * g_sust) * torch.clamp(cos_d, min=0.0).pow(1.5),
                            g_inh_nS=(0.25 * g_sust) * torch.clamp(-cos_d, min=0.0),
                        )
                    else:
                        # Complete darkness: self-sustaining ring attractor + seeded zero-mean OU diffusion (~3.2 deg/s)!
                        sig_rad_s = math.radians(float(p["cx_dark_drift_sigma_deg_s"]))
                        z = float(torch.randn((), generator=self.cx_rng).item())
                        ou_prev = float(self.cx_dark_drift_ou[0].item())
                        ou_new = q_ou * ou_prev + sig_rad_s * math.sqrt(max(0.0, 1.0 - q_ou * q_ou)) * z
                        self.cx_dark_drift_ou[0] = ou_new

                        # Asymmetric PEN_a L/R micro-perturbation corresponding to OU angular velocity
                        g_pen_ou = abs(ou_new) * float(p["cx_dark_pen_gain_ns"])
                        if g_pen_ou > 1e-4:
                            if ou_new > 0.0 and self.pen_a_l.numel() > 0:
                                eng.add_external_conductance(self.pen_a_l, g_exc_nS=g_pen_ou)
                            elif ou_new < 0.0 and self.pen_a_r.numel() > 0:
                                eng.add_external_conductance(self.pen_a_r, g_exc_nS=g_pen_ou)

                        # Rotate persistent ring-attractor phase smoothly by OU angular diffusion (no antipodal sAHP flip!)
                        pc = float(self.cx_bump_phase_est[0].item())
                        ps = float(self.cx_bump_phase_est[1].item())
                        dth = ou_new * dt_s_1
                        cd, sd = math.cos(dth), math.sin(dth)
                        pc_n = pc * cd - ps * sd
                        ps_n = pc * sd + ps * cd
                        pn = math.hypot(pc_n, ps_n)
                        if pn > 1e-5:
                            pc_n /= pn
                            ps_n /= pn
                        self.cx_bump_phase_est[0] = pc_n
                        self.cx_bump_phase_est[1] = ps_n

                        cos_d = pc_n * self.epg_cos + ps_n * self.epg_sin
                        eng.add_external_conductance(
                            self.epg_global_i,
                            g_exc_nS=g_sust * torch.clamp(cos_d, min=0.0).pow(1.5),
                            g_inh_nS=(0.75 * g_sust) * (1.0 - cos_d),
                        )

            # Airflow Vector Fusion: PFNa_L/R (+45/-45 deg wind projection) -> hDeltaC -> FC2 (Currier 2020; Matheson 2022)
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

                if self.hdeltac_global_i.numel() > 0:
                    w_unit_x = wx_allo / w_spd
                    w_unit_y = wy_allo / w_spd
                    proj_hdc = torch.clamp(w_unit_x * self.hdeltac_cos + w_unit_y * self.hdeltac_sin, min=0.0)
                    eng.add_external_conductance(
                        self.hdeltac_global_i,
                        g_exc_nS=min(3.5, 3.0 * w_spd) * proj_hdc,
                    )
                eta_upw = max(0.0, min(1.0, float(wind_upwind_gate)))
                if eta_upw > 1e-4 and self.fc2_global_i.numel() > 0:
                    wx_v = float(self.pfna_wind_vec_allo[0].item())
                    wy_v = float(self.pfna_wind_vec_allo[1].item())
                    wn = math.hypot(wx_v, wy_v)
                    if wn > 1e-5:
                        g_upw = eta_upw * float(p["wind_fc2_gain_ns"]) * math.tanh(wn / 0.25)
                        proj_fc2_w = torch.clamp((wx_v * self.fc2_cos + wy_v * self.fc2_sin) / wn, min=0.0)
                        eng.add_external_conductance(self.fc2_global_i, g_exc_nS=g_upw * proj_fc2_w)
            else:
                self.pfna_wind_vec_allo.mul_(q_w)

        # 4-Quadrant Heading-Modulated `PFNd/PFNv -> hDeltaB` Velocity Integration, CW-Consistent Path Integration,
        # Sucrose-Drop Origin Re-Zeroing & `PFL3_L/R` / `PFL2` Goal-Heading Steering (Zero-Sync GPU Phasors)
        if eng is not None:
            z0 = self._zero_scalar
            o1 = self._one_scalar
            rs = self._rate_scale_hz
            sp_1d_live = eng.last_spikes

            # Pure-GPU EPG unit phasor `(ec, es)` and strength gate `g_e` (zero `.item()` host syncs!)
            if self.epg_global_i.numel() > 0 and hasattr(eng, "_epg_trace"):
                epg_act_g = eng._epg_trace
                epg_tot_g = epg_act_g.sum()
                epg_safe_g = epg_tot_g.clamp_min(1e-6)
                ex_g = (epg_act_g * self.epg_cos).sum() / epg_safe_g
                ey_g = (epg_act_g * self.epg_sin).sum() / epg_safe_g
                e_str_g = torch.hypot(ex_g, ey_g)
                e_norm_g = e_str_g.clamp_min(1e-6)
                ec_g = ex_g / e_norm_g
                es_g = ey_g / e_norm_g
                has_epg_g = (epg_tot_g > 1e-6) & (e_str_g > 1e-5)
                ec_hd = torch.where(has_epg_g, ec_g, o1)
                es_hd = torch.where(has_epg_g, es_g, z0)
                g_e = ((e_str_g - 0.15) / 0.30).clamp(0.0, 1.0) * (epg_tot_g > 0.15).to(torch.float32)
            else:
                ec_g = z0
                es_g = z0
                ec_hd = o1
                es_hd = z0
                g_e = z0

            # Lyu, Abbott & Maimon (Nature 2022) & Lu et al. (Nature 2022):
            # Heading-modulated 4-quadrant `PFNd_L/R` (+45/-45 deg) & `PFNv_L/R` (-135/+135 deg) -> `hDeltaB`
            g_pfn_base = float(p.get("pfn_base_carrier_ns", 0.35))
            v_fwd_f = float(v_fwd)
            v_lat_f = float(v_lat)
            moving = (abs(v_fwd_f) > 1e-4) or (abs(v_lat_f) > 1e-4)
            if moving:
                vg_d = float(p["pfn_vel_gain_ns"])
                vg_v = float(p.get("pfnv_vel_gain_ns", 2.0 * vg_d))
                proj_p45 = 0.70710678 * (v_fwd_f + v_lat_f)
                proj_m45 = 0.70710678 * (v_fwd_f - v_lat_f)

                amp_dl = g_pfn_base + vg_d * max(0.0, proj_p45)
                amp_dr = g_pfn_base + vg_d * max(0.0, proj_m45)
                amp_vl = g_pfn_base + vg_v * max(0.0, -proj_p45)
                amp_vr = g_pfn_base + vg_v * max(0.0, -proj_m45)

                one_minus_ge = 1.0 - g_e
                vx_p = z0
                vy_p = z0
                has_el_eng = hasattr(eng, "e_l")
                for idx_q, amp_q, pb_c, pb_s, sh_c, sh_s in (
                    (self.pfnd_l, amp_dl, self.pfnd_l_pb_cos, self.pfnd_l_pb_sin, self.pfnd_l_sh_cos, self.pfnd_l_sh_sin),
                    (self.pfnd_r, amp_dr, self.pfnd_r_pb_cos, self.pfnd_r_pb_sin, self.pfnd_r_sh_cos, self.pfnd_r_sh_sin),
                    (self.pfnv_l, amp_vl, self.pfnv_l_pb_cos, self.pfnv_l_pb_sin, self.pfnv_l_sh_cos, self.pfnv_l_sh_sin),
                    (self.pfnv_r, amp_vr, self.pfnv_r_pb_cos, self.pfnv_r_pb_sin, self.pfnv_r_sh_cos, self.pfnv_r_sh_sin),
                ):
                    if idx_q.numel() == 0:
                        continue
                    m_pfn = one_minus_ge + g_e * (pb_c * ec_g + pb_s * es_g).clamp_min(0.0).pow(1.2)
                    eng.add_external_conductance(idx_q, g_exc_nS=amp_q * m_pfn)

                    # Read live `PFNd/v` activity for axo-axonic / dendritic (+180 deg) `hDeltaB` phasor summation
                    el_q = eng.e_l.index_select(0, idx_q).squeeze(1) if has_el_eng else -58.0
                    a_q = ((eng.v_dend_mV.index_select(0, idx_q) - el_q - 1.0) / 15.0).clamp_min(0.0) + 1.5 * sp_1d_live.index_select(0, idx_q)
                    vx_p = vx_p + (a_q * sh_c).sum()
                    vy_p = vy_p + (a_q * sh_s).sum()

                if self.hdeltab_global_i.numel() > 0:
                    v_p_norm = torch.hypot(vx_p, vy_p)
                    v_p_safe = v_p_norm.clamp_min(1e-6)
                    vx_u = vx_p / v_p_safe
                    vy_u = vy_p / v_p_safe
                    g_h = float(p["hdeltab_phasor_gain_ns"]) * (v_p_norm / (v_p_norm + 0.15)) * g_e
                    cos_h = vx_u * self.hdeltab_cos + vy_u * self.hdeltab_sin
                    eng.add_external_conductance(
                        self.hdeltab_global_i,
                        g_exc_nS=g_h * cos_h.clamp_min(0.0).pow(1.4),
                        g_inh_nS=(1.8 * g_h) * (-cos_h).clamp_min(0.0),
                    )

                # CW-consistent CX path integration fused with live `hDeltaB` traveling direction (zero `.item()`!)
                speed_2d = math.hypot(v_fwd_f, v_lat_f)
                tau_pi = max(10.0, float(p.get("pi_tau_s", 300.0)))
                vx_comp = v_fwd_f * ec_hd + v_lat_f * es_hd
                vy_comp = v_fwd_f * es_hd - v_lat_f * ec_hd
                if self.hdeltab_global_i.numel() > 0:
                    el_hdb = eng.e_l.index_select(0, self.hdeltab_global_i).squeeze(1) if has_el_eng else -58.0
                    a_hdb = ((eng.v_dend_mV.index_select(0, self.hdeltab_global_i) - el_hdb).clamp_min(0.0) + 15.0 * sp_1d_live.index_select(0, self.hdeltab_global_i)) * self.hdeltab_col_w
                    tot_hdb = a_hdb.sum()
                    tot_hdb_safe = tot_hdb.clamp_min(1e-6)
                    hx_tr = (a_hdb * self.hdeltab_cos).sum() / tot_hdb_safe
                    hy_tr = (a_hdb * self.hdeltab_sin).sum() / tot_hdb_safe
                    tr_str = torch.hypot(hx_tr, hy_tr) * (tot_hdb > 1e-6).to(torch.float32)
                    tr_norm = tr_str.clamp_min(1e-6)
                    w_hdb = ((tr_str - 0.12) / 0.35).clamp(0.0, 0.60)
                    vx_allo = w_hdb * (speed_2d * (hx_tr / tr_norm)) + (1.0 - w_hdb) * vx_comp
                    vy_allo = w_hdb * (speed_2d * (hy_tr / tr_norm)) + (1.0 - w_hdb) * vy_comp
                else:
                    vx_allo, vy_allo = vx_comp, vy_comp
                self.home_vec_xy.mul_(1.0 - dt_s_1 / tau_pi).add_(torch.stack((vx_allo, vy_allo)), alpha=dt_s_1)

            # Sucrose-drop origin re-zeroing (Behbahani et al. 2021) & automatic excursion homing (Kim & Dickinson 2017)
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
                act_next = torch.where(disarm_home, z0, torch.where(arm_home, o1, act_prev))
                self.pi_food_state[1] = act_next
                sig_ex = torch.sigmoid((h_norm - ex_thresh) / 0.06)
                sig_hold = torch.sigmoid((h_norm - 0.06) / 0.04)
                pi_homing_auto = torch.where(act_next > 0.5, torch.maximum(sig_ex, sig_hold), z0)
            else:
                self.pi_food_state[1].zero_()
                pi_homing_auto = z0

            eta_ext = max(0.0, min(1.0, float(homing_gate)))
            eta_home = torch.clamp(mem_food * pi_homing_auto, min=eta_ext, max=1.0)
            if self.fc2_global_i.numel() > 0:
                h_safe = h_norm.clamp_min(1e-6)
                g_pi = eta_home * float(p["pi_fc2_homing_gain_ns"]) * torch.tanh(h_norm / 0.25) * (h_norm > 1e-5).to(torch.float32)
                proj_home = (-(self.home_vec_xy[0] * self.fc2_cos + self.home_vec_xy[1] * self.fc2_sin) / h_safe).clamp_min(0.0)
                eng.add_external_conductance(self.fc2_global_i, g_exc_nS=g_pi * proj_home)

            # Live `PFL3_L/R` Cosine Goal Comparator & `PFL2` 180-deg Anti-Goal Brake -> `LAL010` / `DNa02` / `DNa03` / `DN_forward`
            q_pfl = self._q_pfl_rate
            r_l_now = (sp_1d_live.index_select(0, self.pfl3_l) * self.pfl3_l_col_w).sum() * rs if self.pfl3_l.numel() > 0 else z0
            r_r_now = (sp_1d_live.index_select(0, self.pfl3_r) * self.pfl3_r_col_w).sum() * rs if self.pfl3_r.numel() > 0 else z0
            r_2_now = sp_1d_live.index_select(0, self.pfl2_global_i).mean() * rs if self.pfl2_global_i.numel() > 0 else z0
            self.pfl_rates_3.mul_(q_pfl).add_(torch.stack((r_l_now, r_r_now, r_2_now)), alpha=1.0 - q_pfl)

            if self.fc2_global_i.numel() > 0:
                el_fc2_g = eng.e_l.index_select(0, self.fc2_global_i).squeeze(1) if hasattr(eng, "e_l") else -58.0
                vd_fc2_g = eng.v_dend_mV.index_select(0, self.fc2_global_i)
                sp_fc2_g = sp_1d_live.index_select(0, self.fc2_global_i) * 15.0
                a_fc2_g = (vd_fc2_g - (el_fc2_g + 2.0)).clamp_min(0.0) + sp_fc2_g
                fc2_tot_g = a_fc2_g.sum()
                fc2_safe_g = fc2_tot_g.clamp_min(1e-6)
                fx_g = (a_fc2_g * self.fc2_cos).sum() / fc2_safe_g
                fy_g = (a_fc2_g * self.fc2_sin).sum() / fc2_safe_g
                f_str_g = torch.hypot(fx_g, fy_g)
                f_norm_g = f_str_g.clamp_min(1e-6)
                fc_g = fx_g / f_norm_g
                fs_g = fy_g / f_norm_g
                # Supra-resting goal gate excludes passive E_L equilibration & weak hDeltaB->FC2 walk spillover (`0.0` no-goal drift!)
                a_fc2_sup = (vd_fc2_g - (el_fc2_g + 6.0)).clamp_min(0.0) + sp_fc2_g
                fc2_sup_vec = torch.hypot((a_fc2_sup * self.fc2_cos).sum(), (a_fc2_sup * self.fc2_sin).sum())
                g_f = (
                    ((f_str_g - 0.15) / 0.35).clamp(0.0, 1.0)
                    * (fc2_tot_g > 1.0).to(torch.float32)
                    * ((fc2_sup_vec - 120.0) / 150.0).clamp(0.0, 1.0)
                )
                gamma_goal = g_e * g_f

                g_pfl3_k = float(p["pfl3_coinc_gain_ns"]) * gamma_goal
                if self.pfl3_l.numel() > 0:
                    u_l3 = 0.5 * ((self.pfl3_l_pb_cos * ec_g + self.pfl3_l_pb_sin * es_g) + (self.pfl3_l_fb_cos * fc_g + self.pfl3_l_fb_sin * fs_g))
                    eng.add_external_conductance(
                        self.pfl3_l,
                        g_exc_nS=g_pfl3_k * (u_l3 - 0.22).clamp_min(0.0).pow(1.6),
                        g_inh_nS=(1.8 * gamma_goal) * (-u_l3).clamp_min(0.0),
                    )
                if self.pfl3_r.numel() > 0:
                    u_r3 = 0.5 * ((self.pfl3_r_pb_cos * ec_g + self.pfl3_r_pb_sin * es_g) + (self.pfl3_r_fb_cos * fc_g + self.pfl3_r_fb_sin * fs_g))
                    eng.add_external_conductance(
                        self.pfl3_r,
                        g_exc_nS=g_pfl3_k * (u_r3 - 0.22).clamp_min(0.0).pow(1.6),
                        g_inh_nS=(1.8 * gamma_goal) * (-u_r3).clamp_min(0.0),
                    )
                if self.pfl2_global_i.numel() > 0:
                    g_pfl2_k = float(p["pfl2_coinc_gain_ns"]) * gamma_goal
                    u_p2 = 0.5 * ((self.pfl2_pb_cos * ec_g + self.pfl2_pb_sin * es_g) + (self.pfl2_fb_cos * fc_g + self.pfl2_fb_sin * fs_g))
                    eng.add_external_conductance(
                        self.pfl2_global_i,
                        g_exc_nS=g_pfl2_k * (u_p2 - 0.32).clamp_min(0.0).pow(1.8),
                        g_inh_nS=(1.8 * gamma_goal) * (-u_p2).clamp_min(0.0),
                    )

                # Live `PFL3_L/R` & `PFL2` spike-rate driven premotor steering (`LAL010`, `DNa02/01/DNb01`, `DNa03`, `DN_forward`)
                d_pfl3 = (self.pfl_rates_3[0] - self.pfl_rates_3[1]) / 20.0
                u_r_steer = gamma_goal * (d_pfl3 - 0.05).clamp(0.0, 1.6)
                u_l_steer = gamma_goal * (-d_pfl3 - 0.05).clamp(0.0, 1.6)
                u_2_anti = gamma_goal * ((self.pfl_rates_3[2] - 2.0) / 22.0).clamp(0.0, 1.5)
                g_turn_amp = 1.0 + float(p["pfl2_turn_gain_boost"]) * u_2_anti

                lal_k = float(p["pfl3_lal_gain_ns"])
                steer_k = float(p["pfl3_steer_gain_ns"])
                glucl_k = float(p["pfl3_contra_glucl_ns"])
                if self.lal010_r.numel() > 0:
                    eng.add_external_conductance(self.lal010_r, g_exc_nS=lal_k * u_r_steer + 1.0 * u_2_anti)
                if self.lal010_l.numel() > 0:
                    eng.add_external_conductance(self.lal010_l, g_exc_nS=lal_k * u_l_steer + 1.0 * u_2_anti)
                if self.steer_r.numel() > 0:
                    eng.add_external_conductance(
                        self.steer_r,
                        g_exc_nS=steer_k * g_turn_amp * u_r_steer,
                        g_glucl_nS=glucl_k * u_l_steer,
                    )
                if self.steer_l.numel() > 0:
                    eng.add_external_conductance(
                        self.steer_l,
                        g_exc_nS=steer_k * g_turn_amp * u_l_steer,
                        g_glucl_nS=glucl_k * u_r_steer,
                    )
                if self.dna03_global_i.numel() > 0:
                    eng.add_external_conductance(self.dna03_global_i, g_exc_nS=float(p["pfl2_dna03_gain_ns"]) * u_2_anti)
                if self.dn_forward_global_i.numel() > 0:
                    eng.add_external_conductance(self.dn_forward_global_i, g_inh_nS=float(p["pfl2_fwd_brake_ns"]) * u_2_anti)

        if self._frozen:
            self._last_metrics["updated"] = 0.0
            self._last_metrics["frozen"] = 1.0
            return dict(self._last_metrics) if return_metrics else {}

        sp_1d = eng.last_spikes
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

        self._step_count += 1
        do_update = (not self._frozen) and (self._step_count % self.update_interval_ms == 0)

        if do_update:
            self._apply_circuit_updates(eng, valence_override=valence_override)
            self._push_weights_to_engine(eng)
            if return_metrics:
                self._refresh_metrics(updated=True)
        else:
            self._last_metrics["updated"] = 0.0
            self._last_metrics["frozen"] = 1.0 if self._frozen else 0.0

        return dict(self._last_metrics) if return_metrics else {}

    @torch.no_grad()
    def _apply_circuit_updates(self, eng: Any, *, valence_override: float | None = None) -> None:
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

        # 3. VNC Proprioceptive-Premotor Sensorimotor Gain Calibration
        if self.n_vnc_edges > 0:
            raw_err = ((self.vnc_mn_target_hz - self.vnc_ca_mn) / self.vnc_mn_target_hz.clamp_min(1.0)).clamp(-2.0, 1.0)
            deadband = p["vnc_err_deadband"]
            ca_err = torch.where(raw_err.abs() <= deadband, torch.zeros_like(raw_err), raw_err - torch.sign(raw_err) * deadband)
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
        pam_hz = float(self.al_r_pam.mean().item()) if self.al_r_pam.numel() else 0.0
        ppl_hz = float(self.al_r_ppl1.mean().item()) if self.al_r_ppl1.numel() else 0.0
        da_fb = float(eng.c_da_fb.item()) if hasattr(eng, "c_da_fb") else 0.0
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
                v_post_i = (eng.v_dend_mV.index_select(0, self.fbi_post_global) - (-62.0)).clamp_min(0.0) / 15.0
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
                v_post_e = (eng.v_dend_mV.index_select(0, self.fbe_post_global) - (-62.0)).clamp_min(0.0) / 15.0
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

        # 5. Mushroom Body `KC -> APL` `Dop2R`-Gated Associative LTD (Liu & Davis 2009)
        if self.n_ka_edges > 0:
            us_da = max(0.0, pam_hz - 10.0) / 25.0 + max(0.0, ppl_hz - 10.0) / 25.0
            kmin, kmax = p["ka_w_min"], p["ka_w_max"]
            if us_da > 0.02:
                uk_pre = self.ka_r_pre / (self.ka_r_pre + 15.0)
                dm_ka = -p["ka_k_ltd_s"] * min(1.5, us_da) * uk_pre.index_select(0, self.ka_edge_pre) * (self.ka_mult - kmin) * dt_s
                self.ka_mult.add_(dm_ka)
            self.ka_mult.add_(p["ka_k_rec_s"] * (1.0 - self.ka_mult) * dt_s).clamp_(kmin, kmax)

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
                self.n_cx_edges + self.n_al_edges + self.n_vnc_edges + self.n_fbi_edges + self.n_fbe_edges + self.n_ka_edges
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
        self.cx_rng.manual_seed(self._cx_seed)
        self._last_cx_gate_t = None

        tensor_names = (
            "cx_r_pre", "cx_r_post", "cx_r_pen", "cx_mult",
            "cx_cue_weights", "cx_sky_grad_weight", "cx_dark_drift_ou", "cx_bump_phase_est", "pfna_wind_vec_allo",
            "al_r_pre", "al_r_post", "al_r_pam", "al_r_ppl1", "al_dishab_trace", "al_mult",
            "vnc_r_pre", "vnc_ca_mn", "vnc_mult",
            "fbi_r_pre", "fbi_r_post", "fbi_mult",
            "fbe_r_pre", "fbe_r_post", "fbe_mult",
            "ka_r_pre", "ka_mult", "home_vec_xy", "pfl_rates_3", "pi_food_state",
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

        self._push_weights_to_engine(self._engine)
        self._refresh_metrics(updated=False)
