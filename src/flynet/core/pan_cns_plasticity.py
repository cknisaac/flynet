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

_ER_TYPE_RE: Final[re.Pattern[str]] = re.compile(r"^(?:ER[1-6]|ExR)", re.IGNORECASE)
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
    "cx_norm_alpha": 0.40,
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
    "pfn_vel_gain_ns": 2.80,
    "pfnv_vel_gain_ns": 6.02,       # 2.15x PFNd gain compensating 20 PFNv vs 40 PFNd -> hDeltaB EM ratio!
    "pfn_base_carrier_ns": 0.35,    # Resting PFN carrier tone enabling stationary compass phase readout
    "pi_tau_s": 300.0,              # Fan-Shaped Body path-integration memory decay (Stone et al. 2017)
    "pi_fc2_homing_gain_ns": 2.85,  # Context-gated -H/||H|| homing projection onto FC2 goal columns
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

        dev = self.device
        dtype = torch.float32

        # 1. CX ER -> EPG state
        self.cx_r_pre = torch.zeros(self.n_cx_pre, dtype=dtype, device=dev)
        self.cx_r_post = torch.zeros(self.n_cx_post, dtype=dtype, device=dev)
        self.cx_r_pen = torch.zeros(self.pen_global_i.numel(), dtype=dtype, device=dev)
        self.cx_mult = torch.ones(self.n_cx_edges, dtype=dtype, device=dev)
        self._cx_row_sum_buf = torch.zeros(self.n_cx_post, dtype=dtype, device=dev)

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

        self._last_cx_gate: float = float(params["cx_gate_base"])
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

        # --- Circuit 1: CX ER -> EPG (Rdl GABA_A, block 1) ---
        er_mask = np.array([bool(_ER_TYPE_RE.match(ct) or _ER_TYPE_RE.match(fw)) for ct, fw in zip(cts, fws)], dtype=bool)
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

        self.cx_row_base_sum = torch.zeros(self.n_cx_post, dtype=torch.float32, device=dev)
        self.cx_row_can_norm = torch.zeros(self.n_cx_post, dtype=torch.bool, device=dev)
        if self.n_cx_edges > 0:
            self.cx_row_base_sum.index_add_(0, self.cx_edge_post, self.cx_orig_w)
            row_deg = torch.zeros(self.n_cx_post, dtype=torch.int64, device=dev)
            row_deg.index_add_(0, self.cx_edge_post, torch.ones(self.n_cx_edges, dtype=torch.int64, device=dev))
            self.cx_row_can_norm.copy_((row_deg >= 2) & (self.cx_row_base_sum > 1e-8))

        self.pen_global_i = torch.from_numpy(np.asarray(t.get("idx_PEN", np.zeros(0, dtype=np.int64)), dtype=np.int64)).to(device=dev, dtype=torch.long)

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
        else:
            self.hdeltab_col_ids_np = np.zeros(0, dtype=np.int64)
            self.hdeltab_angles_np = np.zeros(0, dtype=np.float32)
            self.hdeltab_global_i = torch.zeros(0, dtype=torch.long, device=dev)
            self.hdeltab_cos = torch.zeros(0, dtype=torch.float32, device=dev)
            self.hdeltab_sin = torch.zeros(0, dtype=torch.float32, device=dev)

        # Translational velocity basis populations `PFNd_L/R` & `PFNv_L/R` (Lyu, Abbott & Maimon Nature 2022)
        self.pfnd_l = torch.from_numpy(np.asarray(engine.resolve_indices("PFNd", side="left"), dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.pfnd_r = torch.from_numpy(np.asarray(engine.resolve_indices("PFNd", side="right"), dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.pfnv_l = torch.from_numpy(np.asarray(engine.resolve_indices("PFNv", side="left"), dtype=np.int64)).to(device=dev, dtype=torch.long)
        self.pfnv_r = torch.from_numpy(np.asarray(engine.resolve_indices("PFNv", side="right"), dtype=np.int64)).to(device=dev, dtype=torch.long)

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

    @torch.no_grad()
    def compute_fc2_goal_heading(self, engine: Any | None = None) -> tuple[float, float]:
        """Decode emergent allocentric goal heading `(goal_rad, goal_strength)` from `FC2` column activity."""
        eng = self._engine if engine is None else engine
        if self.fc2_global_i.numel() == 0 or eng is None:
            return 0.0, 0.0
        # Subthreshold depolarization above E_L + recent spikes across FC2 columns
        v_fc2 = (eng.v_dend_mV.index_select(0, self.fc2_global_i) - (-58.0)).clamp_min(0.0)
        sp_fc2 = eng.last_spikes.index_select(0, self.fc2_global_i) * 15.0
        act = v_fc2 + sp_fc2
        tot = float(act.sum().item())
        if tot <= 1e-6:
            return 0.0, 0.0
        cx = float((act * self.fc2_cos).sum().item()) / tot
        cy = float((act * self.fc2_sin).sum().item()) / tot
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
        act = v_hdb + sp_hdb
        tot = float(act.sum().item())
        if tot <= 1e-6:
            return 0.0, 0.0
        cx = float((act * self.hdeltab_cos).sum().item()) / tot
        cy = float((act * self.hdeltab_sin).sum().item()) / tot
        return math.atan2(cy, cx), math.hypot(cx, cy)

    @torch.no_grad()
    def apply_shy_sleep_downscaling(self, delta_power: float, dt_s: float) -> None:
        """Synaptic Homeostasis Hypothesis (SHY) proportional renormalization during slow-wave sleep."""
        if self._frozen or delta_power <= 1e-5:
            return
        k_s = float(self.params["k_shy_sleep_s"]) * float(delta_power) * float(dt_s)
        for mult_t in (self.cx_mult, self.al_mult, self.vnc_mult, self.fbi_mult, self.fbe_mult, self.ka_mult):
            if mult_t.numel() > 0:
                mult_t.add_((1.0 - mult_t) * k_s)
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
        self._step_count = 0
        self._last_cx_gate = float(self.params["cx_gate_base"])
        self._last_cx_gate_t: torch.Tensor | None = None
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
        return_metrics: bool = True,
    ) -> dict[str, float]:
        """Advance all 5 Pan-CNS plasticity circuits, `PFNd/v -> hDeltaB` 4-vector basis & `hDeltaB -> FC2` homing by 1.0 ms."""
        eng = self._engine if engine is None else engine
        p = self.params

        # Exact Lyu, Abbott & Maimon (Nature 2022) & Lu et al. (Nature 2022) 4-basis body-to-world rotation drives:
        #   - PFNd_L: +45 deg (forward-ipsilateral L)   -> +v_fwd + v_lat
        #   - PFNd_R: -45 deg (forward-ipsilateral R)   -> +v_fwd - v_lat
        #   - PFNv_L: -135 deg (backward-CONTRALATERAL R, paired w/ hDeltaB +180 deg shift!) -> -v_fwd - v_lat
        #   - PFNv_R: +135 deg (backward-CONTRALATERAL L, paired w/ hDeltaB +180 deg shift!) -> -v_fwd + v_lat
        if eng is not None:
            g_pfn_base = float(p.get("pfn_base_carrier_ns", 0.35))
            moving = (abs(v_fwd) > 1e-4) or (abs(v_lat) > 1e-4)
            if moving:
                vg_d = float(p["pfn_vel_gain_ns"])
                vg_v = float(p.get("pfnv_vel_gain_ns", 2.15 * vg_d))
                proj_p45 = 0.70710678 * (v_fwd + v_lat)
                proj_m45 = 0.70710678 * (v_fwd - v_lat)

                g_dl = min(5.0, g_pfn_base + vg_d * max(0.0, proj_p45))
                g_dr = min(5.0, g_pfn_base + vg_d * max(0.0, proj_m45))
                g_vl = min(5.0, g_pfn_base + vg_v * max(0.0, -proj_p45))
                g_vr = min(5.0, g_pfn_base + vg_v * max(0.0, -proj_m45))
                if self.pfnd_l.numel() > 0:
                    eng.add_external_conductance(self.pfnd_l, g_exc_nS=g_dl)
                if self.pfnd_r.numel() > 0:
                    eng.add_external_conductance(self.pfnd_r, g_exc_nS=g_dr)
                if self.pfnv_l.numel() > 0:
                    eng.add_external_conductance(self.pfnv_l, g_exc_nS=g_vl)
                if self.pfnv_r.numel() > 0:
                    eng.add_external_conductance(self.pfnv_r, g_exc_nS=g_vr)

                speed_2d = math.hypot(v_fwd, v_lat)
                dt_s_1 = self.dt_ms * 1e-3
                tau_pi = max(10.0, float(p.get("pi_tau_s", 300.0)))
                tr_rad, tr_str = self.compute_hdeltab_travel_heading(eng)
                hd_rad, _ = eng.compute_cx_compass()
                vx_comp = v_fwd * math.cos(hd_rad) - v_lat * math.sin(hd_rad)
                vy_comp = v_fwd * math.sin(hd_rad) + v_lat * math.cos(hd_rad)
                if tr_str > 0.02:
                    w_hdb = min(1.0, tr_str / 0.12)
                    vx_allo = w_hdb * (speed_2d * math.cos(tr_rad)) + (1.0 - w_hdb) * vx_comp
                    vy_allo = w_hdb * (speed_2d * math.sin(tr_rad)) + (1.0 - w_hdb) * vy_comp
                else:
                    vx_allo, vy_allo = vx_comp, vy_comp
                self.home_vec_xy[0] = self.home_vec_xy[0] * (1.0 - dt_s_1 / tau_pi) + vx_allo * dt_s_1
                self.home_vec_xy[1] = self.home_vec_xy[1] * (1.0 - dt_s_1 / tau_pi) + vy_allo * dt_s_1

            # Context-gated path-integration homing projection `-H / ||H||` onto FC2 goal-heading columns!
            eta_home = max(0.0, min(1.0, float(homing_gate)))
            if eta_home > 1e-4 and self.fc2_global_i.numel() > 0:
                hx = float(self.home_vec_xy[0].item())
                hy = float(self.home_vec_xy[1].item())
                h_norm = math.hypot(hx, hy)
                if h_norm > 1e-5:
                    g_pi = eta_home * float(p.get("pi_fc2_homing_gain_ns", 2.85)) * math.tanh(h_norm / 0.25)
                    proj_home = torch.clamp(-(hx * self.fc2_cos + hy * self.fc2_sin) / h_norm, min=0.0)
                    eng.add_external_conductance(self.fc2_global_i, g_exc_nS=g_pi * proj_home)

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
            oa_m = eng.c_oa_vuma1 / (k_h + eng.c_oa_vuma1)
            ht_m = 0.5 * (eng.c_5ht_al / (k_h + eng.c_5ht_al))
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

        # 1. CX ER -> EPG Visual-Tether Anti-Hebbian LTD (Multiplicatively Rotational/ExR2-Gated! Fisher 2022)
        if self.n_cx_edges > 0:
            m_da = eng.c_da_cx / (k_h + eng.c_da_cx)
            m_oa = eng.c_oa_vuma1 / (k_h + eng.c_oa_vuma1)
            if self.cx_r_pen.numel() > 0:
                pen_hz = (self.cx_r_pen.mean() - 1.5).clamp_min(0.0)
                m_pen = pen_hz / (10.0 + pen_hz)
            else:
                m_pen = torch.zeros(1, dtype=torch.float32, device=self.device)

            # Multiplicative orienting gate: zero drift when standing motionless (`m_pen == 0` & `m_da == 0`)!
            rot_gate = torch.clamp(m_pen + 1.8 * m_da + float(p["cx_gate_base"]), 0.0, 1.0)
            g_cx = rot_gate * (0.65 + p["cx_gate_da"] * m_da + p["cx_gate_oa"] * m_oa + p["cx_gate_pen"] * m_pen)
            self._last_cx_gate_t = g_cx.detach()

            r_th = p["cx_rate_thresh_hz"]
            r_half = p["cx_rate_half_hz"]
            u_pre = (self.cx_r_pre - r_th).clamp_min(0.0)
            u_pre = u_pre / (u_pre + r_half)
            u_post = (self.cx_r_post - r_th).clamp_min(0.0)
            u_post = u_post / (u_post + r_half)

            coact = u_pre.index_select(0, self.cx_edge_pre) * u_post.index_select(0, self.cx_edge_post)
            cx_min, cx_max = p["cx_w_min"], p["cx_w_max"]
            dm_ltd = -p["cx_k_ltd_s"] * g_cx * coact * (self.cx_mult - cx_min) * dt_s
            self.cx_mult.add_(dm_ltd).clamp_(cx_min, cx_max)

            self._cx_row_sum_buf.zero_()
            self._cx_row_sum_buf.index_add_(0, self.cx_edge_post, self.cx_orig_w * self.cx_mult)
            ratio = self.cx_row_base_sum / self._cx_row_sum_buf.clamp_min(1e-8)
            row_scale = torch.where(self.cx_row_can_norm, 1.0 + p["cx_norm_alpha"] * (ratio - 1.0), torch.ones_like(ratio))
            self.cx_mult.mul_(row_scale.index_select(0, self.cx_edge_post)).clamp_(cx_min, cx_max)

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
            "cx_er_to_epg": {"n_edges": self.n_cx_edges, "mult_mean": cx_mean, "mult_std": cx_std, "mult_min": cx_min, "mult_max": cx_max},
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
        return {
            "cx_r_pre": self.cx_r_pre.detach().cpu().clone(),
            "cx_r_post": self.cx_r_post.detach().cpu().clone(),
            "cx_r_pen": self.cx_r_pen.detach().cpu().clone(),
            "cx_mult": self.cx_mult.detach().cpu().clone(),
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
            "meta_step_count": torch.tensor([self._step_count], dtype=torch.int64),
            "meta_frozen": torch.tensor([1 if self._frozen else 0], dtype=torch.int64),
            "meta_last_cx_gate": torch.tensor([self._last_cx_gate], dtype=torch.float32),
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

        tensor_names = (
            "cx_r_pre", "cx_r_post", "cx_r_pen", "cx_mult",
            "al_r_pre", "al_r_post", "al_r_pam", "al_r_ppl1", "al_dishab_trace", "al_mult",
            "vnc_r_pre", "vnc_ca_mn", "vnc_mult",
            "fbi_r_pre", "fbi_r_post", "fbi_mult",
            "fbe_r_pre", "fbe_r_post", "fbe_mult",
            "ka_r_pre", "ka_mult", "home_vec_xy",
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
        if "meta_frozen" in state:
            self._frozen = bool(int(state["meta_frozen"].detach().cpu().reshape(-1)[0].item()) != 0)
        if "meta_last_cx_gate" in state:
            self._last_cx_gate = float(state["meta_last_cx_gate"].detach().cpu().reshape(-1)[0].item())

        self._push_weights_to_engine(self._engine)
        self._refresh_metrics(updated=False)
