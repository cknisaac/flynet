"""Pan-CNS Non-Mushroom-Body Synaptic Plasticity Engine (`PanCNSPlasticity`).

Implements real, literature-grounded synaptic plasticity across **three major
adaptive circuits outside the Mushroom Body** directly on the live Janelia
MaleCNS v1.0 3-NT CSR matrix (`MaleCNSEngine.w_tri_gpu`) across all FlyNet
presets (`"lite_6k"`, `"fast_75k"`, `"full_malecns"`), on both CPU and CUDA:

1. **Central Complex Visual-Ring -> EPG Heading Compass Plasticity**
   (Fisher et al., *Nature* 2019; Kim et al., *Nature* 2019):
   - Discovers real MaleCNS inhibitory `Rdl GABA_A` CSR edges (row block
     `n : 2*n`) from Ellipsoid Body Ring neurons (`ER1..ER6` / `ExR`) onto
     `EPG` compass wedge neurons.
   - Co-active `ER + EPG` firing, gated by rotational/locomotor neuromodulation
     (`c_da_cx`, `c_oa_vuma1`, and `PEN` angular-velocity drive), drives
     **associative anti-Hebbian LTD** on those inhibitory synapses—carving an
     inhibitory trough at the matching visual azimuth to tether the `EPG`
     heading bump—paired with **heterosynaptic homeostatic row normalization**
     across each `EPG` wedge's incoming `ER` weights (`w_mult in [0.15, 2.50]`).

2. **Antennal Lobe Inhibitory Odor Habituation & Dishabituation**
   (Das et al., *PNAS* 2011; Sudhakaran et al., *Neuron* 2012):
   - Discovers real MaleCNS inhibitory `Rdl GABA_A` (`n : 2*n`) and `GluCla`
     (`2*n : 3*n`) CSR edges from Antennal Lobe Local Interneurons (`ALLN` /
     `lLN` / `l2LN` / `vLN` / `v2LN` / `il3LN` / `ALIN`) onto Antennal Lobe
     Projection Neurons (`ALPN` / `uPN` / `mPN`) and Olfactory Receptor Neurons
     (`ORN`).
   - Sustained unreinforced `LN + PN/ORN` co-activation slowly **potentiates**
     `LN -> PN/ORN` inhibition (`w_mult` up to `2.20x`), habituating persistent
     background odors, while acute salient reward/punishment/novelty surges
     (`PAM` / `PPL1` / `OA` / `5-HT` or explicit `dishabituate_signal`) trigger
     rapid **dishabituation** back toward `1.0x`.

3. **VNC Proprioceptive-Premotor Sensorimotor Gain Calibration**
   (Azevedo et al., *Curr Biol* 2020; Bässler & Büschges, *Brain Res Rev* 1998):
   - Discovers real MaleCNS excitatory `nAChR` (`0 : n`) and inhibitory
     `Rdl GABA_A` (`n : 2*n`) VNC CSR edges from leg proprioceptors (`SN_10ch`)
     and thoracic premotor interneurons (`vnc_intrinsic` / `IN`) onto the `387`
     six-leg motor neurons (`MN_6leg`).
   - Slow homeostatic somatic calcium-error adaptation (`w_mult in [0.50, 1.80]`)
     calibrates excitatory and inhibitory reflex gain relative to tier-specific
     physiological stance/swing target rates (`slow`, `intermediate`, `fast`).

Invariants guaranteed by construction:
- **Strict Dale's Law**: all CSR multipliers stay strictly positive, so no
  synapse ever flips sign (`w_tri_gpu.values() >= 0`).
- **Zero overlap** across the three circuits and with Mushroom Body `KC -> MBON`
  plastic synapses (`engine.km_csr_pos`).
- **Exact `freeze(True)` lock**: `0.0` weight drift while frozen.
- **Zero-drift pickle-free serialization**: `state_dict() -> dict[str, torch.Tensor]`
  and `load_state_dict(state)` restore both internal state and live CSR weights
  with `0.0` reload drift.
"""
from __future__ import annotations

import math
import re
from typing import Any, Final

import numpy as np
import torch

# ---------------------------------------------------------------------------
# MaleCNS v1.0 Cell-Type Discovery Patterns
# ---------------------------------------------------------------------------
# 1. Central Complex Ellipsoid Body Ring neurons (ER1..ER6, ExR)
_ER_TYPE_RE: Final[re.Pattern[str]] = re.compile(r"^(?:ER[1-6]|ExR)", re.IGNORECASE)

# 2. Antennal Lobe Local Interneurons (excludes clock LNd/LNv/LPN & CX LNO)
_ALLN_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:lLN|l2LN|vLN|v2LN|il3LN|AL[-_]?LN|ALLN|ALIN|LN60\b)",
    re.IGNORECASE,
)

# 3. Antennal Lobe Projection Neurons (uPN & mPN; excludes WEDPN, LPN, VPN)
_ALPN_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[A-Z]{1,2}\d?[a-z]?_(?:ad|l|v|lv|il)PN"
    r"|M_(?:ad|l|l2|v|lv|il|im|sm|sp|v2)PN"
    r"|MZ_lv\d*PN"
    r"|V_l2PN"
    r"|VP\d?[a-z\d]*_(?:ad|l|v|lv|il)PN"
    r"|ALPN|uPN|mPN)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Biophysical Plasticity Defaults
# ---------------------------------------------------------------------------
PAN_CNS_PLASTICITY_DEFAULTS: Final[dict[str, float]] = {
    # --- 1. CX ER -> EPG Visual-Tether Anti-Hebbian LTD + Row Normalization ---
    "cx_w_min": 0.15,
    "cx_w_max": 2.50,
    "cx_tau_pre_ms": 40.0,
    "cx_tau_post_ms": 40.0,
    "cx_tau_pen_ms": 60.0,
    "cx_rate_thresh_hz": 3.0,
    "cx_rate_half_hz": 25.0,
    "cx_gate_base": 0.35,
    "cx_gate_da": 2.00,
    "cx_gate_oa": 1.00,
    "cx_gate_pen": 1.50,
    "cx_k_ltd_s": 3.00,          # s^-1 associative LTD rate at unit gate & co-activity
    "cx_norm_alpha": 0.40,       # heterosynaptic row-normalization blend per update tick
    # --- 2. AL ALLN -> ALPN & ORN Inhibitory Odor Habituation / Dishabituation ---
    "al_w_min": 0.50,
    "al_w_max": 2.20,
    "al_tau_trace_ms": 150.0,
    "al_tau_dan_ms": 80.0,
    "al_tau_dishab_ms": 200.0,
    "al_rate_thresh_hz": 2.0,
    "al_rate_half_hz": 20.0,
    "al_dan_thresh_hz": 12.0,
    "al_dan_scale_hz": 25.0,
    "al_k_hab_s": 0.85,          # s^-1 slow habituation potentiation over seconds
    "al_k_dishab_s": 3.50,       # s^-1 rapid neuromodulatory dishabituation back to 1.0x
    "al_k_decay_s": 0.015,       # s^-1 slow spontaneous recovery in odor silence
    "al_dishab_suppress": 4.0,   # suppression of new habituation during salient surge
    # --- 3. VNC SN_10ch / Premotor IN -> MN_6leg Homeostatic Gain Calibration ---
    "vnc_w_min": 0.50,
    "vnc_w_max": 1.80,
    "vnc_tau_pre_ms": 200.0,
    "vnc_tau_ca_ms": 500.0,
    "vnc_pre_thresh_hz": 2.0,
    "vnc_pre_half_hz": 20.0,
    "vnc_target_slow_hz": 25.0,  # postural slow MN tier (mn_tier_id == 0)
    "vnc_target_inter_hz": 15.0, # walking intermediate MN tier (mn_tier_id == 1)
    "vnc_target_fast_hz": 8.0,   # fast ballistic MN tier (mn_tier_id == 2)
    "vnc_err_deadband": 0.10,    # ±10% physiological rate deadband
    "vnc_k_homeo_s": 0.28,       # s^-1 slow homeostatic sensorimotor calibration rate
    "vnc_post_gate_w": 0.25,     # postsynaptic activity gate weight for overload scaling
    "vnc_pre_gate_w": 0.75,      # presynaptic activity gate weight for reflex calibration
    # --- Shared GPCR half-activation constant (matches MaleCNSEngine) ---
    "gpcr_k_half": 0.05,
}


def _build_compact_edge_table(
    csr_pos: np.ndarray,
    pre_global: np.ndarray,
    post_global: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compress arbitrary global edge arrays into compact unique pre/post index tables."""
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
    """Vectorized Pan-CNS non-Mushroom-Body synaptic plasticity engine.

    Mutates live `MaleCNSEngine.w_tri_gpu.values()` in place on CPU or CUDA via
    indexed scatter (`index_copy_`) while preserving Dale's Law (`values >= 0`).
    """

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

        # Discover real MaleCNS v1.0 CSR edges across all three non-MB circuits
        self._discover_circuits(engine)

        # Precompute exact 1 ms exponential trace decay factors
        q_ms = lambda tau: math.exp(-self.dt_ms / max(1e-6, float(tau)))
        self._q_cx_pre = q_ms(params["cx_tau_pre_ms"])
        self._q_cx_post = q_ms(params["cx_tau_post_ms"])
        self._q_cx_pen = q_ms(params["cx_tau_pen_ms"])
        self._q_al_trace = q_ms(params["al_tau_trace_ms"])
        self._q_al_dan = q_ms(params["al_tau_dan_ms"])
        self._q_al_dishab = q_ms(params["al_tau_dishab_ms"])
        self._q_vnc_pre = q_ms(params["vnc_tau_pre_ms"])
        self._q_vnc_ca = q_ms(params["vnc_tau_ca_ms"])

        # Allocate mutable biophysical traces & per-edge weight multipliers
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

        # Cached live telemetry (refreshed on update ticks, reset, and load_state_dict)
        self._last_cx_gate: float = float(params["cx_gate_base"])
        self._last_metrics: dict[str, float] = {}
        self._refresh_metrics(updated=False)

    # -----------------------------------------------------------------------
    # Connectome CSR Edge Discovery (Preset-Agnostic across lite_6k/75k/full)
    # -----------------------------------------------------------------------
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
            nt_block = rows // n        # 0 = nAChR, 1 = Rdl GABA_A, 2 = GluCla
            post_idx = rows % n
            pre_idx = indices % n
        else:
            nt_block = np.zeros(0, dtype=np.int64)
            post_idx = np.zeros(0, dtype=np.int64)
            pre_idx = np.zeros(0, dtype=np.int64)

        # Exclude Mushroom Body KC -> MBON CSR entries defensively so zero overlap is guaranteed
        occupied = np.zeros(nnz, dtype=bool)
        if "km_csr_pos" in t and len(t["km_csr_pos"]) > 0:
            km_pos = np.asarray(t["km_csr_pos"], dtype=np.int64)
            valid_km = km_pos[(km_pos >= 0) & (km_pos < nnz)]
            occupied[valid_km] = True

        w_vals = engine.w_tri_gpu.values()

        # --- Circuit 1: CX Visual-Ring (ER1..ER6 / ExR) -> EPG (Rdl GABA_A, block 1) ---
        er_mask = np.array(
            [bool(_ER_TYPE_RE.match(ct) or _ER_TYPE_RE.match(fw)) for ct, fw in zip(cts, fws)],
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

        cx_sel = (~occupied) & (nt_block == 1) & er_mask[pre_idx] & epg_mask[post_idx]
        cx_pos_np = np.where(cx_sel)[0]
        occupied[cx_pos_np] = True

        (
            self.cx_csr_pos,
            self.cx_pre_global,
            self.cx_post_global,
            self.cx_edge_pre,
            self.cx_edge_post,
        ) = _build_compact_edge_table(
            cx_pos_np, pre_idx[cx_pos_np], post_idx[cx_pos_np], dev
        )
        self.n_cx_edges: int = int(self.cx_csr_pos.numel())
        self.n_cx_pre: int = int(self.cx_pre_global.numel())
        self.n_cx_post: int = int(self.cx_post_global.numel())
        self.cx_orig_w: torch.Tensor = (
            w_vals.index_select(0, self.cx_csr_pos).detach().clone().clamp_min_(0.0)
            if self.n_cx_edges > 0
            else torch.zeros(0, dtype=torch.float32, device=dev)
        )

        # Precompute baseline incoming ER inhibitory conductance & in-degree per EPG wedge
        self.cx_row_base_sum = torch.zeros(self.n_cx_post, dtype=torch.float32, device=dev)
        self.cx_row_can_norm = torch.zeros(self.n_cx_post, dtype=torch.bool, device=dev)
        if self.n_cx_edges > 0:
            self.cx_row_base_sum.index_add_(0, self.cx_edge_post, self.cx_orig_w)
            row_deg = torch.zeros(self.n_cx_post, dtype=torch.int64, device=dev)
            row_deg.index_add_(0, self.cx_edge_post, torch.ones(self.n_cx_edges, dtype=torch.int64, device=dev))
            self.cx_row_can_norm.copy_((row_deg >= 2) & (self.cx_row_base_sum > 1e-8))

        pen_np = np.asarray(t.get("idx_PEN", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        self.pen_global_i = torch.from_numpy(pen_np).to(device=dev, dtype=torch.long)

        # --- Circuit 2: AL Local Interneurons -> ALPN & ORN (GABA_A block 1 & GluCla block 2) ---
        alln_mask = np.array(
            [bool(_ALLN_TYPE_RE.match(ct) or _ALLN_TYPE_RE.match(fw)) for ct, fw in zip(cts, fws)],
            dtype=bool,
        )
        alpn_mask = np.array(
            [
                (sc != "visual_projection")
                and bool(_ALPN_TYPE_RE.match(ct) or _ALPN_TYPE_RE.match(fw))
                for ct, fw, sc in zip(cts, fws, scs)
            ],
            dtype=bool,
        )
        orn_np = np.asarray(t.get("idx_ORN", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        orn_mask = np.zeros(n, dtype=bool)
        if len(orn_np) > 0:
            orn_mask[orn_np] = True
        al_post_mask = alpn_mask | orn_mask

        al_sel = (~occupied) & (nt_block >= 1) & alln_mask[pre_idx] & al_post_mask[post_idx]
        al_pos_np = np.where(al_sel)[0]
        occupied[al_pos_np] = True

        self.n_al_to_pn_edges: int = int(np.sum(alpn_mask[post_idx[al_pos_np]])) if len(al_pos_np) > 0 else 0
        self.n_al_to_orn_edges: int = int(np.sum(orn_mask[post_idx[al_pos_np]])) if len(al_pos_np) > 0 else 0

        (
            self.al_csr_pos,
            self.al_pre_global,
            self.al_post_global,
            self.al_edge_pre,
            self.al_edge_post,
        ) = _build_compact_edge_table(
            al_pos_np, pre_idx[al_pos_np], post_idx[al_pos_np], dev
        )
        self.n_al_edges: int = int(self.al_csr_pos.numel())
        self.n_al_pre: int = int(self.al_pre_global.numel())
        self.n_al_post: int = int(self.al_post_global.numel())
        self.al_orig_w: torch.Tensor = (
            w_vals.index_select(0, self.al_csr_pos).detach().clone().clamp_min_(0.0)
            if self.n_al_edges > 0
            else torch.zeros(0, dtype=torch.float32, device=dev)
        )

        pam_np = np.asarray(t.get("idx_PAM", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        ppl1_np = np.asarray(t.get("idx_PPL1", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        self.pam_global_i = torch.from_numpy(pam_np).to(device=dev, dtype=torch.long)
        self.ppl1_global_i = torch.from_numpy(ppl1_np).to(device=dev, dtype=torch.long)

        # --- Circuit 3: VNC SN_10ch / Premotor IN -> MN_6leg (nAChR block 0 & Rdl block 1) ---
        mn_np = np.asarray(t.get("idx_MN_6leg", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        sn_np = np.asarray(t.get("idx_SN_10ch", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        mn_mask = np.zeros(n, dtype=bool)
        if len(mn_np) > 0:
            mn_mask[mn_np] = True
        sn_mask = np.zeros(n, dtype=bool)
        if len(sn_np) > 0:
            sn_mask[sn_np] = True

        vnc_in_mask = np.array(
            [
                (sc == "vnc_intrinsic")
                or (sc in ("", "vnc_tbc") and ct.startswith("IN"))
                for ct, sc in zip(cts, scs)
            ],
            dtype=bool,
        )
        vnc_pre_mask = sn_mask | vnc_in_mask

        vnc_sel = (~occupied) & ((nt_block == 0) | (nt_block == 1)) & vnc_pre_mask[pre_idx] & mn_mask[post_idx]
        vnc_pos_np = np.where(vnc_sel)[0]
        occupied[vnc_pos_np] = True

        (
            self.vnc_csr_pos,
            self.vnc_pre_global,
            self.vnc_post_global,
            self.vnc_edge_pre,
            self.vnc_edge_post,
        ) = _build_compact_edge_table(
            vnc_pos_np, pre_idx[vnc_pos_np], post_idx[vnc_pos_np], dev
        )
        self.n_vnc_edges: int = int(self.vnc_csr_pos.numel())
        self.n_vnc_pre: int = int(self.vnc_pre_global.numel())
        self.n_vnc_post: int = int(self.vnc_post_global.numel())
        self.vnc_orig_w: torch.Tensor = (
            w_vals.index_select(0, self.vnc_csr_pos).detach().clone().clamp_min_(0.0)
            if self.n_vnc_edges > 0
            else torch.zeros(0, dtype=torch.float32, device=dev)
        )

        if self.n_vnc_edges > 0:
            vnc_is_exc_np = nt_block[vnc_pos_np] == 0
            vnc_sign_np = np.where(vnc_is_exc_np, 1.0, -1.0).astype(np.float32)
            self.vnc_edge_is_exc = torch.from_numpy(vnc_is_exc_np).to(device=dev, dtype=torch.bool)
            self.vnc_edge_sign = torch.from_numpy(vnc_sign_np).to(device=dev, dtype=torch.float32)
            self.n_vnc_exc_edges: int = int(np.sum(vnc_is_exc_np))
            self.n_vnc_inh_edges: int = int(self.n_vnc_edges - self.n_vnc_exc_edges)
            self.n_vnc_sn_edges: int = int(np.sum(sn_mask[pre_idx[vnc_pos_np]]))
        else:
            self.vnc_edge_is_exc = torch.zeros(0, dtype=torch.bool, device=dev)
            self.vnc_edge_sign = torch.zeros(0, dtype=torch.float32, device=dev)
            self.n_vnc_exc_edges = 0
            self.n_vnc_inh_edges = 0
            self.n_vnc_sn_edges = 0

        # Per-MN tier-specific physiological target firing rate (slow / intermediate / fast)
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

    # -----------------------------------------------------------------------
    # Control & Inspection Properties
    # -----------------------------------------------------------------------
    @property
    def frozen(self) -> bool:
        """Whether synaptic weight updates are currently paused."""
        return self._frozen

    @property
    def is_frozen(self) -> bool:
        """Alias for `frozen` (API parity with `MushroomBody5Zone`)."""
        return self._frozen

    def freeze(self, frozen: bool = True) -> None:
        """Lock or unlock all Pan-CNS plastic CSR weights cleanly (`0.0` drift when frozen)."""
        self._frozen = bool(frozen)
        self._last_metrics["frozen"] = 1.0 if self._frozen else 0.0

    @torch.no_grad()
    def _push_weights_to_engine(self, engine: Any | None = None) -> None:
        eng = self._engine if engine is None else engine
        if eng is None:
            return
        sync_fn = getattr(eng, "update_w_tri_values", None)
        if callable(sync_fn):
            if self.n_cx_edges > 0:
                sync_fn(self.cx_csr_pos, self.cx_orig_w * self.cx_mult)
            if self.n_al_edges > 0:
                sync_fn(self.al_csr_pos, self.al_orig_w * self.al_mult)
            if self.n_vnc_edges > 0:
                sync_fn(self.vnc_csr_pos, self.vnc_orig_w * self.vnc_mult)
            return
        vals = eng.w_tri_gpu.values()
        if self.n_cx_edges > 0:
            vals.index_copy_(0, self.cx_csr_pos, self.cx_orig_w * self.cx_mult)
        if self.n_al_edges > 0:
            vals.index_copy_(0, self.al_csr_pos, self.al_orig_w * self.al_mult)
        if self.n_vnc_edges > 0:
            vals.index_copy_(0, self.vnc_csr_pos, self.vnc_orig_w * self.vnc_mult)

    @torch.no_grad()
    def reset_state(self, reset_weights: bool = True) -> None:
        """Reset all activity/calcium/neuromodulator traces and optionally restore 1.0x weights."""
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
        self._step_count = 0
        self._last_cx_gate = float(self.params["cx_gate_base"])
        self._last_cx_gate_t: torch.Tensor | None = None

        if reset_weights:
            self.cx_mult.fill_(1.0)
            self.al_mult.fill_(1.0)
            self.vnc_mult.fill_(1.0)
            self._push_weights_to_engine(self._engine)

        self._refresh_metrics(updated=False)

    # -----------------------------------------------------------------------
    # 1.0 ms Biophysical Plasticity Stepper
    # -----------------------------------------------------------------------
    @staticmethod
    def _sample_activity(sp_1d: torch.Tensor, gr_1d: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return sp_1d.index_select(0, idx) + gr_1d.index_select(0, idx)

    @torch.no_grad()
    def step_1ms(
        self,
        engine: Any | None = None,
        *,
        dishabituate_signal: float = 0.0,
        return_metrics: bool = True,
    ) -> dict[str, float]:
        """Advance Pan-CNS plasticity traces by 1.0 ms and apply batched CSR updates.

        Parameters
        ----------
        engine:
            Optional `MaleCNSEngine` override; defaults to the bound engine.
        dishabituate_signal:
            Optional external acute salience / novelty / reinforcement surge
            (`>= 0.0`) triggering rapid Antennal Lobe dishabituation back to `1.0x`.
        """
        if self._frozen:
            self._last_metrics["updated"] = 0.0
            self._last_metrics["frozen"] = 1.0
            return dict(self._last_metrics) if return_metrics else {}

        eng = self._engine if engine is None else engine
        p = self.params
        sp_1d = eng.last_spikes
        gr_1d = eng.graded_release
        rs = self._rate_scale_hz

        # 1. Fast O(subset) 1.0 ms exponential firing-rate & calcium trace integration
        if self.n_cx_edges > 0:
            self.cx_r_pre.mul_(self._q_cx_pre).add_(
                self._sample_activity(sp_1d, gr_1d, self.cx_pre_global),
                alpha=(1.0 - self._q_cx_pre) * rs,
            )
            self.cx_r_post.mul_(self._q_cx_post).add_(
                self._sample_activity(sp_1d, gr_1d, self.cx_post_global),
                alpha=(1.0 - self._q_cx_post) * rs,
            )
            if self.pen_global_i.numel() > 0:
                self.cx_r_pen.mul_(self._q_cx_pen).add_(
                    self._sample_activity(sp_1d, gr_1d, self.pen_global_i),
                    alpha=(1.0 - self._q_cx_pen) * rs,
                )

        if self.n_al_edges > 0:
            self.al_r_pre.mul_(self._q_al_trace).add_(
                self._sample_activity(sp_1d, gr_1d, self.al_pre_global),
                alpha=(1.0 - self._q_al_trace) * rs,
            )
            self.al_r_post.mul_(self._q_al_trace).add_(
                self._sample_activity(sp_1d, gr_1d, self.al_post_global),
                alpha=(1.0 - self._q_al_trace) * rs,
            )
            if self.pam_global_i.numel() > 0:
                self.al_r_pam.mul_(self._q_al_dan).add_(
                    sp_1d.index_select(0, self.pam_global_i),
                    alpha=(1.0 - self._q_al_dan) * rs,
                )
            if self.ppl1_global_i.numel() > 0:
                self.al_r_ppl1.mul_(self._q_al_dan).add_(
                    sp_1d.index_select(0, self.ppl1_global_i),
                    alpha=(1.0 - self._q_al_dan) * rs,
                )

            # Integrate acute neuromodulatory dishabituation signal (PAM / PPL1 / OA / 5-HT / explicit)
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
            # Decay existing trace, then apply fast rise on salient surge
            self.al_dishab_trace.mul_(self._q_al_dishab).add_(drive_d, alpha=1.0 - self._q_al_dishab)
            if ext_d > 0.0:
                self.al_dishab_trace.copy_(torch.maximum(self.al_dishab_trace, drive_d))

        if self.n_vnc_edges > 0:
            self.vnc_r_pre.mul_(self._q_vnc_pre).add_(
                self._sample_activity(sp_1d, gr_1d, self.vnc_pre_global),
                alpha=(1.0 - self._q_vnc_pre) * rs,
            )
            self.vnc_ca_mn.mul_(self._q_vnc_ca).add_(
                self._sample_activity(sp_1d, gr_1d, self.vnc_post_global),
                alpha=(1.0 - self._q_vnc_ca) * rs,
            )

        self._step_count += 1
        do_update = (not self._frozen) and (self._step_count % self.update_interval_ms == 0)

        if do_update:
            self._apply_circuit_updates(eng)
            self._push_weights_to_engine(eng)
            if return_metrics:
                self._refresh_metrics(updated=True)
        else:
            self._last_metrics["updated"] = 0.0
            self._last_metrics["frozen"] = 1.0 if self._frozen else 0.0

        return dict(self._last_metrics) if return_metrics else {}

    @torch.no_grad()
    def _apply_circuit_updates(self, eng: Any) -> None:
        p = self.params
        dt_s = self.dt_upd_s
        k_h = p["gpcr_k_half"]

        # -------------------------------------------------------------------
        # 1. CX Visual-Ring (ER -> EPG) Anti-Hebbian LTD + Row Normalization
        # -------------------------------------------------------------------
        if self.n_cx_edges > 0:
            m_da = eng.c_da_cx / (k_h + eng.c_da_cx)
            m_oa = eng.c_oa_vuma1 / (k_h + eng.c_oa_vuma1)
            if self.cx_r_pen.numel() > 0:
                pen_hz = self.cx_r_pen.mean()
                m_pen = pen_hz / (20.0 + pen_hz)
            else:
                m_pen = torch.zeros(1, dtype=torch.float32, device=self.device)

            g_cx = p["cx_gate_base"] + p["cx_gate_da"] * m_da + p["cx_gate_oa"] * m_oa + p["cx_gate_pen"] * m_pen
            self._last_cx_gate_t = g_cx.detach()

            r_th = p["cx_rate_thresh_hz"]
            r_half = p["cx_rate_half_hz"]
            er_exc = (self.cx_r_pre - r_th).clamp_min(0.0)
            epg_exc = (self.cx_r_post - r_th).clamp_min(0.0)
            u_pre = er_exc / (er_exc + r_half)
            u_post = epg_exc / (epg_exc + r_half)

            coact = u_pre.index_select(0, self.cx_edge_pre) * u_post.index_select(0, self.cx_edge_post)
            cx_min = p["cx_w_min"]
            cx_max = p["cx_w_max"]

            # Associative anti-Hebbian LTD (carves inhibitory trough at matching azimuth)
            dm_ltd = -p["cx_k_ltd_s"] * g_cx * coact * (self.cx_mult - cx_min) * dt_s
            self.cx_mult.add_(dm_ltd).clamp_(cx_min, cx_max)

            # Heterosynaptic homeostatic row normalization per postsynaptic EPG wedge
            self._cx_row_sum_buf.zero_()
            self._cx_row_sum_buf.index_add_(0, self.cx_edge_post, self.cx_orig_w * self.cx_mult)
            ratio = self.cx_row_base_sum / self._cx_row_sum_buf.clamp_min(1e-8)
            row_scale = torch.where(
                self.cx_row_can_norm,
                1.0 + p["cx_norm_alpha"] * (ratio - 1.0),
                torch.ones_like(ratio),
            )
            self.cx_mult.mul_(row_scale.index_select(0, self.cx_edge_post)).clamp_(cx_min, cx_max)

        # -------------------------------------------------------------------
        # 2. AL Inhibitory Odor Habituation (ALLN -> ALPN & ORN)
        # -------------------------------------------------------------------
        if self.n_al_edges > 0:
            al_th = p["al_rate_thresh_hz"]
            al_half = p["al_rate_half_hz"]
            pre_exc = (self.al_r_pre - al_th).clamp_min(0.0)
            post_exc = (self.al_r_post - al_th).clamp_min(0.0)
            u_pre = pre_exc / (pre_exc + al_half)
            u_post = post_exc / (post_exc + al_half)

            coact = u_pre.index_select(0, self.al_edge_pre) * u_post.index_select(0, self.al_edge_post)
            m_dishab = self.al_dishab_trace.clamp_min(0.0)
            unreinf_gate = 1.0 / (1.0 + p["al_dishab_suppress"] * m_dishab)

            al_min = p["al_w_min"]
            al_max = p["al_w_max"]

            dm_hab = p["al_k_hab_s"] * unreinf_gate * coact * (al_max - self.al_mult) * dt_s
            dm_dishab = p["al_k_dishab_s"] * m_dishab * (1.0 - self.al_mult) * dt_s
            dm_decay = p["al_k_decay_s"] * (1.0 - self.al_mult) * dt_s
            self.al_mult.add_(dm_hab + dm_dishab + dm_decay).clamp_(al_min, al_max)

        # -------------------------------------------------------------------
        # 3. VNC Proprioceptive-Premotor Sensorimotor Gain Calibration
        # -------------------------------------------------------------------
        if self.n_vnc_edges > 0:
            raw_err = ((self.vnc_mn_target_hz - self.vnc_ca_mn) / self.vnc_mn_target_hz.clamp_min(1.0)).clamp(-2.0, 1.0)
            deadband = p["vnc_err_deadband"]
            ca_err = torch.where(
                raw_err.abs() <= deadband,
                torch.zeros_like(raw_err),
                raw_err - torch.sign(raw_err) * deadband,
            )

            pre_exc = (self.vnc_r_pre - p["vnc_pre_thresh_hz"]).clamp_min(0.0)
            u_pre = pre_exc / (pre_exc + p["vnc_pre_half_hz"])
            u_post_act = self.vnc_ca_mn / (self.vnc_ca_mn + 5.0)

            gate = (
                p["vnc_pre_gate_w"] * u_pre.index_select(0, self.vnc_edge_pre)
                + p["vnc_post_gate_w"] * u_post_act.index_select(0, self.vnc_edge_post)
            )
            drive = self.vnc_edge_sign * ca_err.index_select(0, self.vnc_edge_post) * gate

            vnc_min = p["vnc_w_min"]
            vnc_max = p["vnc_w_max"]
            headroom = torch.where(
                drive >= 0.0,
                (vnc_max - self.vnc_mult) / max(1e-6, vnc_max - 1.0),
                (self.vnc_mult - vnc_min) / max(1e-6, 1.0 - vnc_min),
            ).clamp_min(0.0)

            self.vnc_mult.add_(p["vnc_k_homeo_s"] * drive * headroom * dt_s).clamp_(vnc_min, vnc_max)

    # -----------------------------------------------------------------------
    # Telemetry & Summary
    # -----------------------------------------------------------------------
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
        if self.n_vnc_exc_edges > 0:
            vnc_exc_mean = float(self.vnc_mult[self.vnc_edge_is_exc].mean().item())
        else:
            vnc_exc_mean = 1.0
        if self.n_vnc_inh_edges > 0:
            vnc_inh_mean = float(self.vnc_mult[~self.vnc_edge_is_exc].mean().item())
        else:
            vnc_inh_mean = 1.0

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
            "frozen": 1.0 if self._frozen else 0.0,
            "updated": 1.0 if updated else 0.0,
        }

    @torch.no_grad()
    def summary(self) -> dict[str, Any]:
        """Return discovered edge counts and current multiplier statistics across all 3 circuits."""
        cx_mean, cx_std, cx_min, cx_max = self._vec_stats(self.cx_mult)
        al_mean, al_std, al_min, al_max = self._vec_stats(self.al_mult)
        vnc_mean, vnc_std, vnc_min, vnc_max = self._vec_stats(self.vnc_mult)

        if self.n_vnc_exc_edges > 0:
            vnc_exc_mean = float(self.vnc_mult[self.vnc_edge_is_exc].mean().item())
        else:
            vnc_exc_mean = 1.0
        if self.n_vnc_inh_edges > 0:
            vnc_inh_mean = float(self.vnc_mult[~self.vnc_edge_is_exc].mean().item())
        else:
            vnc_inh_mean = 1.0

        return {
            "preset": getattr(self._engine, "preset", "unknown"),
            "device": str(self.device),
            "frozen": bool(self._frozen),
            "step_count": int(self._step_count),
            "update_interval_ms": int(self.update_interval_ms),
            "total_plastic_edges": int(self.n_cx_edges + self.n_al_edges + self.n_vnc_edges),
            "cx_er_to_epg": {
                "n_edges": int(self.n_cx_edges),
                "n_pre": int(self.n_cx_pre),
                "n_post": int(self.n_cx_post),
                "mult_mean": cx_mean,
                "mult_std": cx_std,
                "mult_min": cx_min,
                "mult_max": cx_max,
            },
            "al_alln_to_pn": {
                "n_edges": int(self.n_al_edges),
                "n_to_pn": int(self.n_al_to_pn_edges),
                "n_to_orn": int(self.n_al_to_orn_edges),
                "n_pre": int(self.n_al_pre),
                "n_post": int(self.n_al_post),
                "mult_mean": al_mean,
                "mult_std": al_std,
                "mult_min": al_min,
                "mult_max": al_max,
                "dishab_level": float(self.al_dishab_trace.item()),
            },
            "vnc_pre_to_mn": {
                "n_edges": int(self.n_vnc_edges),
                "n_exc_edges": int(self.n_vnc_exc_edges),
                "n_inh_edges": int(self.n_vnc_inh_edges),
                "n_sn_edges": int(self.n_vnc_sn_edges),
                "n_pre": int(self.n_vnc_pre),
                "n_post": int(self.n_vnc_post),
                "mult_mean": vnc_mean,
                "mult_std": vnc_std,
                "mult_min": vnc_min,
                "mult_max": vnc_max,
                "exc_mult_mean": vnc_exc_mean,
                "inh_mult_mean": vnc_inh_mean,
            },
        }

    # -----------------------------------------------------------------------
    # Zero-Drift Pickle-Free Tensor Serialization
    # -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, torch.Tensor]:
        """Serialize complete Pan-CNS plasticity state as a pickle-free tensor dict (`0.0` drift)."""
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
            "meta_step_count": torch.tensor([self._step_count], dtype=torch.int64),
            "meta_frozen": torch.tensor([1 if self._frozen else 0], dtype=torch.int64),
            "meta_last_cx_gate": torch.tensor([self._last_cx_gate], dtype=torch.float32),
            "meta_edge_counts": torch.tensor(
                [self.n_cx_edges, self.n_al_edges, self.n_vnc_edges],
                dtype=torch.int64,
            ),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Restore complete Pan-CNS plasticity state and live CSR weights with exact `0.0` drift."""
        if "meta_edge_counts" in state:
            counts = state["meta_edge_counts"].detach().cpu().tolist()
            expected = [self.n_cx_edges, self.n_al_edges, self.n_vnc_edges]
            if counts != expected:
                raise ValueError(
                    f"PanCNSPlasticity edge count mismatch: state has {counts}, instance has {expected}"
                )

        tensor_names = (
            "cx_r_pre",
            "cx_r_post",
            "cx_r_pen",
            "cx_mult",
            "al_r_pre",
            "al_r_post",
            "al_r_pam",
            "al_r_ppl1",
            "al_dishab_trace",
            "al_mult",
            "vnc_r_pre",
            "vnc_ca_mn",
            "vnc_mult",
        )
        for name in tensor_names:
            if name not in state:
                raise KeyError(f"Missing key '{name}' in PanCNSPlasticity state_dict")
            dst: torch.Tensor = getattr(self, name)
            src = state[name].detach().to(device=self.device, dtype=dst.dtype)
            if src.shape != dst.shape:
                raise ValueError(
                    f"Shape mismatch for '{name}': state has {tuple(src.shape)}, expected {tuple(dst.shape)}"
                )
            dst.copy_(src)

        if "meta_step_count" in state:
            self._step_count = int(state["meta_step_count"].detach().cpu().reshape(-1)[0].item())
        if "meta_frozen" in state:
            self._frozen = bool(int(state["meta_frozen"].detach().cpu().reshape(-1)[0].item()) != 0)
        if "meta_last_cx_gate" in state:
            self._last_cx_gate = float(state["meta_last_cx_gate"].detach().cpu().reshape(-1)[0].item())

        # Immediately synchronize live MaleCNSEngine CSR non-zero values
        self._push_weights_to_engine(self._engine)
        self._refresh_metrics(updated=False)
