"""5-Zone Subcellular Compartmental Mushroom Body Plasticity Engine (`MushroomBody5Zone`).

Assigns every `KC -> MBON` synapse in the active MaleCNS preset (`full_malecns`,
`fast_75k`, or `lite_6k`) to its exact anatomical MB compartment (`1..15` across
`gamma1..5`, `alpha'1..3`, `beta'1..2`, `alpha1..3`, `beta1..2`) and one of **5
subcellular axonal zones (`0..4`)** along each Kenyon Cell axon (Cohn et al., Cell 2015;
Bilz et al., Neuron 2020), driving:
  - Zone-local presynaptic Cav2 Ca2+ and Ca2+/Calmodulin eligibility traces `(n_kc, 5)`
    with weak electrotonic/axial inter-zone coupling along each KC axon.
  - Real MaleCNS `KC <-> KC` `mAChR-B` lateral inhibition (GIRK K+, Cav2 Ca2+
    suppression, and G_i/o direct Rutabaga AC1 inhibition; Manoim et al., Curr Biol 2022).
  - Live spiking `DAN -> compartment` & `DAN -> KC` dopamine release (`PAM` reward
    vs `PPL1` punishment) with Tsodyks-Markram vesicular dynamics and Shin, Copeland
    & Venton (2020) lobe-specific Michaelis-Menten `dDAT` clearance + `DAN <-> DAN`
    `Dop2R` lateral inhibition.
  - Handler et al. (2019 Cell) temporal-order coincidence detection:
      * Forward (`KC -> DA`): `Dop1R1 (G_s)` + `CaM` -> `Rutabaga AC1 / dunce PDE4`
        -> `cAMP / PKA` presynaptic LTD.
      * Backward (`DA -> KC`): `Dop1R2 (G_q)` + `CaM` -> presynaptic recovery / LTP.
  - Uncapped `Dop2R (G_i)` tonic baseline brake (Yamada & Aso, J Physiol 2024).
  - `NOS+` DAN -> `NO -> sGC -> cGMP` active forgetting strictly sparing `alpha1`
    (`PAM11/MBON07`) and `alpha3` (`PPL106/MBON14`) LTM compartments (Aso et al., eLife 2019).
  - Live graded `DPM (5-HT + amnesiac)` recall-gated consolidation + bistable cubic
    double-well `Orb2` prion-like oligomerization locking LTM against washout.
  - Strict Dale's Law (`w >= 0`, linear quantal multipliers `>= 0`, `gi_from_kc == 0.0`),
    clean `freeze(bool)` toggle, and `state_dict()` / `load_state_dict()` with 0.0 drift.
"""
from __future__ import annotations

import math
from typing import Any, Final

import numpy as np
from scipy import sparse
import torch
from torch import nn


def _fused_mb_5zone_edge_cascade(
    kc_zone_cam: torch.Tensor,
    c_da_mbon: torch.Tensor,
    c_da_kc: torch.Tensor,
    da_base_m_prev: torch.Tensor,
    da_base_k_prev: torch.Tensor,
    dop2r_tonic_mbon: torch.Tensor,
    kc_gio_camp_factor: torch.Tensor,
    cgmp_mbon: torch.Tensor,
    recall_gate_mbon: torch.Tensor,
    dpm_5ht: torch.Tensor,
    dpm_amn: torch.Tensor,
    edge_kc_zone_flat: torch.Tensor,
    edge_mbon: torch.Tensor,
    edge_kc: torch.Tensor,
    edge_side: torch.Tensor,
    edge_has_dan: torch.Tensor,
    edge_is_ab: torch.Tensor,
    edge_k_nuc: torch.Tensor,
    edge_tau_cons: torch.Tensor,
    edge_beta: torch.Tensor,
    edge_d1des: torch.Tensor,
    edge_occ: torch.Tensor,
    edge_camp: torch.Tensor,
    edge_gq: torch.Tensor,
    edge_w: torch.Tensor,
    edge_w_slow: torch.Tensor,
    edge_orb2: torch.Tensor,
    mult_buf: torch.Tensor,
    alpha_loc: float,
    k_dop2r_gi: float,
    ec50_d1_sq: float,
    ec50_d2: float,
    f_des: float,
    q_d1_des: float,
    kappa_occ: float,
    q_occ_on: float,
    q_occ_off: float,
    k_dunce: float,
    k_rut: float,
    k_amn_camp: float,
    q_camp: float,
    theta_pka: float,
    q_gq_up: float,
    q_gq_dn: float,
    w_init: float,
    w_max: float,
    w_min_soft: float,
    w_floor: float,
    k_ltd: float,
    k_ltp: float,
    k_no_forget: float,
    k_homeo: float,
    k_floor: float,
    k_anc_0: float,
    k_anc_ltm: float,
    dpm_cons_leak: float,
    k_5ht: float,
    k_orb2_4: float,
    k_orb2_self: float,
    k_orb2_deg: float,
    orb2_cons_eps: float,
    dt: float,
) -> None:
    """TorchScript-fused 33,496-synapse Handler (2019) + NO/cGMP + DPM/Orb2 molecular cascade."""
    cam_flat = kc_zone_cam.reshape(-1)
    c_cam_e = cam_flat.index_select(0, edge_kc_zone_flat)
    r_cam_e = c_cam_e / (c_cam_e + 0.35)

    c_da_m_e = c_da_mbon.index_select(0, edge_mbon)
    c_da_k_e = c_da_kc.index_select(0, edge_kc)
    has_dan_mask = edge_has_dan > 0.5
    c_da_e = torch.where(has_dan_mask, (1.0 - alpha_loc) * c_da_m_e + alpha_loc * c_da_k_e, c_da_m_e)

    b_m_e = da_base_m_prev.index_select(0, edge_mbon)
    b_k_e = da_base_k_prev.index_select(0, edge_kc)
    da_base_e = torch.where(has_dan_mask, (1.0 - alpha_loc) * b_m_e + alpha_loc * b_k_e, b_m_e)

    dop2r_e = dop2r_tonic_mbon.index_select(0, edge_mbon)
    g_gi_e = kc_gio_camp_factor.index_select(0, edge_kc) / (1.0 + k_dop2r_gi * dop2r_e)
    cgmp_e = cgmp_mbon.index_select(0, edge_mbon)
    recall_gate_e = recall_gate_mbon.index_select(0, edge_mbon)

    c_sq = c_da_e * c_da_e
    g_d1 = c_sq / (c_sq + ec50_d1_sq)
    base_sq = da_base_e * da_base_e
    g_d1_base = base_sq / (base_sq + ec50_d1_sq)
    g_s_ph = torch.clamp(g_d1 - f_des * edge_d1des - (1.0 - f_des) * g_d1_base, min=0.0)
    d1des_n = edge_d1des * q_d1_des + g_d1 * (1.0 - q_d1_des)

    occ_tgt = torch.clamp(kappa_occ * g_s_ph * torch.clamp(1.0 - r_cam_e, min=0.0), max=1.0)
    occ_up = edge_occ + (1.0 - q_occ_on) * (occ_tgt - edge_occ)
    occ_dn = q_occ_off * edge_occ + (1.0 - q_occ_off) * occ_tgt
    occ_n = torch.where(occ_tgt > edge_occ, occ_up, occ_dn)

    amn_e = dpm_amn.index_select(0, edge_side)
    ac_drive = (1.0 / k_dunce) * (
        k_rut * g_gi_e * torch.clamp(1.0 - occ_n, min=0.0) * r_cam_e * g_s_ph
        + k_amn_camp * (0.4 + 0.6 * edge_is_ab) * amn_e * r_cam_e
    )
    camp_n = edge_camp * q_camp + ac_drive * (1.0 - q_camp)
    pka = torch.clamp(camp_n - theta_pka, min=0.0)

    g_d2 = c_da_e / (c_da_e + ec50_d2)
    g_d2_base = da_base_e / (da_base_e + ec50_d2)
    gq_n = torch.where(
        g_d2 > edge_gq,
        q_gq_up * edge_gq + (1.0 - q_gq_up) * g_d2,
        q_gq_dn * edge_gq + (1.0 - q_gq_dn) * g_d2,
    )
    gq_exc = torch.clamp(gq_n - g_d2_base, min=0.0)

    w_soft = torch.clamp(edge_w - w_min_soft, min=0.0) / w_max
    w_head = torch.clamp(w_max - edge_w, min=0.0) / w_max
    orb_free = torch.clamp(1.0 - edge_orb2, min=0.0)

    ltd = -k_ltd * pka * w_soft * dt
    ltp = k_ltp * c_cam_e * gq_exc * w_head * dt
    no_forget = k_no_forget * cgmp_e * ((w_init - edge_w) / w_max) * orb_free * dt
    homeo = (k_homeo * orb_free * (w_init - edge_w) + k_floor * torch.clamp(w_floor - edge_w, min=0.0)) * dt
    k_anc = k_anc_0 + k_anc_ltm * edge_orb2
    anchor = k_anc * (edge_w_slow - edge_w) * dt
    w_n = torch.clamp(edge_w + ltd + ltp + no_forget + homeo + anchor, 0.0, w_max)

    ht_e = dpm_5ht.index_select(0, edge_side)
    dpm_sig = ht_e + 0.5 * amn_e
    g_dpm = dpm_cons_leak + (1.0 - dpm_cons_leak) * (dpm_sig / (dpm_sig + k_5ht))
    g_cons = recall_gate_e * g_dpm

    dev_w = torch.abs(w_n - w_init)
    dev_2 = dev_w * dev_w
    dev_4 = dev_2 * dev_2
    hill_orb = dev_4 / (dev_4 + k_orb2_4)

    d_orb2 = (
        edge_k_nuc * g_cons * hill_orb * (1.0 - edge_orb2)
        + k_orb2_self * (edge_orb2 * edge_orb2) * (1.0 - edge_orb2)
        - k_orb2_deg * edge_orb2
    ) * dt
    orb2_n = torch.clamp(edge_orb2 + d_orb2, 0.0, 1.0)

    rate_c = recall_gate_e * (g_dpm * orb2_cons_eps + (1.0 - orb2_cons_eps) * orb2_n) / edge_tau_cons
    q_cons = torch.exp(-dt * rate_c)
    w_slow_n = torch.clamp(edge_w_slow + (1.0 - q_cons) * (w_n - edge_w_slow), 0.0, w_max)

    w_eff = w_n + (edge_beta * orb2_n) * (w_slow_n - w_n)
    mult_n = torch.clamp(w_eff / w_init, min=0.0)

    edge_d1des.copy_(d1des_n)
    edge_occ.copy_(occ_n)
    edge_camp.copy_(camp_n)
    edge_gq.copy_(gq_n)
    edge_w.copy_(w_n)
    edge_orb2.copy_(orb2_n)
    edge_w_slow.copy_(w_slow_n)
    mult_buf.copy_(mult_n)

# Canonical 15 anatomical MB compartments (1..15)
MB_COMPARTMENT_NAMES: Final[tuple[str, ...]] = (
    "gamma1", "gamma2", "gamma3", "gamma4", "gamma5",        # 0..4  (zones 0..4)
    "alpha'1", "alpha'2", "alpha'3", "beta'1", "beta'2",     # 5..9  (zones 0..4)
    "alpha1", "alpha2", "alpha3", "beta1", "beta2",          # 10..14 (zones 0..4)
)

# Exact MaleCNS v1.0 MBON type -> (comp_id [0..14], zone_id [0..4], ddat_region [0..2],
#                                  is_ltm, tau_cons_s, k_nuc_s, w_slow_beta)
# ddat_region: 0 = medial lobe tips (g4/g5/b'2/b2), 1 = heel/pedc (g1-g3), 2 = vertical (a1-a3/a'1-a'3/b1)
MBON_5ZONE_SPECS: Final[dict[str, tuple[int, int, int, bool, float, float, float]]] = {
    "MBON01":      (4,  4, 0, False, 40.0, 0.025, 0.35),  # g5b'2a
    "MBON02":      (14, 4, 0, False, 35.0, 0.030, 0.35),  # b2b'2a
    "MBON03":      (9,  4, 0, False, 35.0, 0.030, 0.35),  # b'2mp
    "MBON04":      (9,  4, 0, False, 35.0, 0.030, 0.35),  # b'2mp_bilateral
    "MBON05":      (3,  3, 0, False, 40.0, 0.025, 0.35),  # g4>g1g2
    "MBON06":      (13, 3, 2, True,  18.0, 0.220, 0.65),  # b1>a
    "MBON07":      (10, 0, 2, True,  12.0, 0.300, 0.80),  # a1 (LTM, NOS-)
    "MBON09":      (2,  2, 1, False, 35.0, 0.040, 0.40),  # g3b'1
    "MBON10":      (8,  3, 2, False, 30.0, 0.060, 0.45),  # b'1
    "MBON11":      (0,  0, 1, False, 30.0, 0.040, 0.40),  # g1pedc>ab (MVP2)
    "MBON12":      (1,  1, 1, False, 30.0, 0.045, 0.40),  # g2a'1
    "MBON13":      (6,  1, 2, False, 24.0, 0.100, 0.50),  # a'2
    "MBON14":      (12, 2, 2, True,  12.0, 0.300, 0.80),  # a3 (LTM, NOS-)
    "MBON15":      (5,  0, 2, False, 24.0, 0.100, 0.50),  # a'1
    "MBON15-like": (5,  0, 2, False, 24.0, 0.100, 0.50),
    "MBON16":      (7,  2, 2, False, 24.0, 0.100, 0.50),  # a'3ap
    "MBON17":      (7,  2, 2, False, 24.0, 0.100, 0.50),  # a'3m
    "MBON17-like": (7,  2, 2, False, 24.0, 0.100, 0.50),
    "MBON18":      (11, 1, 2, True,  16.0, 0.250, 0.70),  # a2sc
    "MBON19":      (11, 1, 2, True,  16.0, 0.250, 0.70),  # a2p3p
    "MBON20":      (0,  0, 1, False, 35.0, 0.030, 0.35),  # g1g2
    "MBON21":      (3,  3, 0, False, 40.0, 0.025, 0.35),  # g4g5
    "MBON22":      (0,  0, 1, False, 35.0, 0.030, 0.35),  # calyx
    "MBON23":      (11, 1, 2, True,  16.0, 0.250, 0.70),  # a2sp
    "MBON24":      (14, 4, 0, False, 35.0, 0.030, 0.35),  # b2g5
    "MBON25":      (0,  0, 1, False, 35.0, 0.030, 0.35),  # g1pedc
    "MBON25-like": (0,  0, 1, False, 35.0, 0.030, 0.35),
    "MBON26":      (9,  4, 0, False, 30.0, 0.050, 0.40),  # b'2d
    "MBON27":      (4,  4, 0, False, 35.0, 0.030, 0.35),  # g5d
    "MBON28":      (7,  2, 2, False, 24.0, 0.100, 0.50),  # a'3
    "MBON29":      (4,  4, 0, False, 40.0, 0.025, 0.35),  # g4g5
    "MBON30":      (1,  1, 1, False, 35.0, 0.035, 0.35),  # g1g2g3
    "MBON31":      (1,  1, 1, False, 35.0, 0.035, 0.35),  # g2
    "MBON32":      (1,  1, 1, False, 35.0, 0.035, 0.35),  # g2
    "MBON33":      (2,  2, 1, False, 35.0, 0.035, 0.35),  # g2g3
    "MBON34":      (0,  0, 1, False, 35.0, 0.030, 0.35),  # g1pedc
    "MBON35":      (1,  1, 1, False, 35.0, 0.035, 0.35),  # g2
}

# Shin, Copeland & Venton (2020 Anal Chem) lobe-specific dDAT Michaelis-Menten constants
DDAT_KM_BY_REGION: Final[tuple[float, float, float]] = (0.25, 0.23, 0.24)
DDAT_VMAX_BY_REGION: Final[tuple[float, float, float]] = (0.19, 0.12, 0.15)

# Aso et al. (2019 eLife) NOS+ DAN subset mask (PAM11 alpha1 & PPL106 alpha3 are strictly NOS-!)
NOS_STRONG_DANS: Final[frozenset[str]] = frozenset({
    "PAM01", "PAM02", "PAM07", "PAM08", "PAM12", "PAM15", "PPL101", "PPL103",
})
NOS_MODERATE_DANS: Final[frozenset[str]] = frozenset({
    "PAM05", "PAM06", "PAM13", "PAM14", "PPL102",
})

MB5ZONE_DEFAULTS: Final[dict[str, float]] = {
    "dt_ms": 1.0,
    "w_max": 1.25,
    "w_init_frac": 0.80,
    "w_floor_frac": 0.05,
    "w_min_soft_frac": 0.02,
    # Manoim et al. (2022) mAChR-B lateral inhibition
    "tau_machrb_ms": 150.0,
    "k_machrb_ca": 2.0,
    "k_gio_camp": 2.5,
    # 5-zone subcellular KC axonal Ca2+ & CaM
    "tau_ca_ms": 50.0,
    "tau_cam_on_ms": 10.0,
    "tau_cam_off_ms": 140.0,
    "zone_axial_diff": 0.04,    # gentle axial diffusion across adjacent axonal zones (0..4)
    # Per-DAN Tsodyks-Markram vesicular DA release & Shin 2020 dDAT clearance
    "da_u0": 0.25,
    "tau_da_fac_ms": 80.0,
    "tau_da_rec_ms": 400.0,
    "gamma_da_uM": 0.45,
    "alpha_dan_kc_loc": 0.30,
    "ddat_k_diff_s": 0.05,
    # DAN <-> DAN Dop2R lateral inhibition
    "tau_dop2r_girk_ms": 150.0,
    "dan_dop2r_gk_scale": 0.015,
    # Handler et al. (2019 Cell) Dop1R1 / Dop1R2 / AC1 / PDE4
    "ec50_d1_uM": 0.61,
    "tau_d1_des_ms": 90.0,
    "d1_des_frac": 0.92,
    "tau_occ_on_ms": 15.0,
    "tau_occ_off_ms": 400.0,
    "kappa_occ": 4.0,
    "ec50_d2_uM": 0.0567,
    "tau_gq_up_ms": 250.0,
    "tau_gq_dn_ms": 3500.0,
    "k_rut": 1.5,
    "k_amn_camp": 0.08,
    "tau_camp_ms": 350.0,
    "k_dunce": 1.0,
    "theta_pka": 0.0025,
    # Co-localized Dop2R (G_i) tonic brake (uncapped da_base)
    "tau_da_base_s": 15.0,
    "k_dop2r_ec50_uM": 0.08,
    "k_dop2r_gi": 2.2,
    # Weight evolution rates (s^-1)
    "k_ltd": 24.0,
    "k_ltp": 3.2,
    "k_homeo": 0.004,
    "k_floor": 0.10,
    "k_anc_0": 0.003,
    "k_anc_ltm": 0.025,
    # Aso et al. (2019) NOS+ DAN -> NO -> sGC -> cGMP active forgetting
    "dan_r_base_hz": 12.0,
    "tau_dan_rate_s": 0.5,
    "tau_nos_s": 1.5,
    "k_no_half_hz": 18.0,
    "tau_cgmp_s": 18.0,
    "k_no_forget": 0.16,
    # Live graded DPM (5-HT + amnesiac) + bistable cubic double-well Orb2 LTM
    "tau_dpm_5ht_s": 2.0,
    "tau_dpm_amn_s": 90.0,
    "dpm_grade_half": 0.025,
    "k_5ht": 0.18,
    "dpm_cons_leak": 0.05,
    "k_surp_uM": 0.08,
    "k_orb2_dev_frac": 0.18,
    "k_orb2_self": 0.50,
    "k_orb2_deg": 0.06,
    "orb2_cons_eps": 0.15,
}


class MushroomBody5Zone(nn.Module):
    """5-Zone Subcellular Compartmental Mushroom Body Plasticity Engine.

    Directly couples to any `MaleCNSEngine` preset (`full_malecns`, `fast_75k`, `lite_6k`).
    """

    def __init__(
        self,
        engine: Any,
        *,
        dt_ms: float = 1.0,
        **param_overrides: float,
    ) -> None:
        super().__init__()
        self._engine = engine
        params = dict(MB5ZONE_DEFAULTS)
        params["dt_ms"] = float(dt_ms)
        for k, v in param_overrides.items():
            if k not in params:
                raise ValueError(f"Unknown MushroomBody5Zone parameter: {k}")
            params[k] = float(v)
        self.params = params

        self.dt_ms = float(params["dt_ms"])
        self.dt_s = self.dt_ms / 1000.0
        self.w_max = float(params["w_max"])
        self.w_init = float(params["w_init_frac"]) * self.w_max
        self.w_floor = float(params["w_floor_frac"]) * self.w_max
        self.w_min_soft = float(params["w_min_soft_frac"]) * self.w_max

        self.k_orb2_self = float(params["k_orb2_self"])
        self.k_orb2_deg = float(params["k_orb2_deg"])
        if not (0.0 < self.k_orb2_deg < 0.25 * self.k_orb2_self):
            raise ValueError("Orb2 bistability requires 0 < k_orb2_deg < 0.25 * k_orb2_self")
        disc = math.sqrt(1.0 - 4.0 * self.k_orb2_deg / self.k_orb2_self)
        self.orb2_unstable_thresh = 0.5 * (1.0 - disc)
        self.orb2_stable_high = 0.5 * (1.0 + disc)

        self._frozen: bool = False
        self.edge_update_interval_ms: int = 1
        self._step_counter: int = 0
        dev = engine.device
        dtype = torch.float32

        t = engine.tables_np
        self.kc_global_i = torch.from_numpy(t["idx_KC"]).to(device=dev, dtype=torch.long)
        self.mbon_global_i = torch.from_numpy(t["idx_MBON"]).to(device=dev, dtype=torch.long)
        self.dan_global_i = torch.from_numpy(t["idx_DAN"]).to(device=dev, dtype=torch.long)
        self.dpm_global_i = torch.from_numpy(t["idx_DPM"]).to(device=dev, dtype=torch.long)

        self.n_kc = int(self.kc_global_i.numel())
        self.n_mbon = int(self.mbon_global_i.numel())
        self.n_dan = int(self.dan_global_i.numel())
        self.n_zones = 5

        km_kc_np = t["km_kc_i"].astype(np.int64)
        km_mbon_np = t["km_mbon_i"].astype(np.int64)
        km_syn_np = t["km_syn"].astype(np.float32)
        self.n_edges = int(len(km_kc_np))

        # Per-MBON anatomical compartment (0..14), axonal zone (0..4), dDAT region (0..2), LTM params
        mbon_types = [engine.cell_types[int(g)] for g in t["idx_MBON"]]
        mbon_sides = [engine.sides[int(g)] for g in t["idx_MBON"]]
        mbon_side_lr = np.array([1 if s == "R" else 0 for s in mbon_sides], dtype=np.int64)

        mbon_comp = np.zeros(self.n_mbon, dtype=np.int64)
        mbon_zone = np.zeros(self.n_mbon, dtype=np.int64)
        mbon_ddat_reg = np.ones(self.n_mbon, dtype=np.int64)
        mbon_is_ltm = np.zeros(self.n_mbon, dtype=np.float32)
        mbon_tau_cons = np.full(self.n_mbon, 30.0, dtype=np.float32)
        mbon_k_nuc = np.full(self.n_mbon, 0.04, dtype=np.float32)
        mbon_beta = np.full(self.n_mbon, 0.40, dtype=np.float32)

        for i, mt in enumerate(mbon_types):
            spec = MBON_5ZONE_SPECS.get(mt, (1, 1, 1, False, 30.0, 0.04, 0.40))
            mbon_comp[i], mbon_zone[i], mbon_ddat_reg[i], ltm_f, tc, kn, bt = spec
            mbon_is_ltm[i] = 1.0 if ltm_f else 0.0
            mbon_tau_cons[i] = tc
            mbon_k_nuc[i] = kn
            mbon_beta[i] = bt

        # Per-KC lobe classification (alpha/beta vs gamma vs alpha'/beta')
        kc_types = [engine.cell_types[int(g)] for g in t["idx_KC"]]
        kc_is_ab_np = np.array([ct.startswith("KCab") for ct in kc_types], dtype=bool)
        kc_ddat_reg = np.array([0 if ct.startswith("KCg") else 2 for ct in kc_types], dtype=np.int64)

        # Per-edge anatomical assignment (compartment 0..14 & presynaptic KC axonal zone 0..4!)
        edge_comp_np = mbon_comp[km_mbon_np]
        edge_zone_np = mbon_zone[km_mbon_np]
        edge_side_np = mbon_side_lr[km_mbon_np]
        edge_is_ab_np = kc_is_ab_np[km_kc_np]
        edge_tau_cons_np = mbon_tau_cons[km_mbon_np]
        edge_k_nuc_np = np.where(edge_is_ab_np, np.maximum(mbon_k_nuc[km_mbon_np], 0.16), mbon_k_nuc[km_mbon_np]).astype(np.float32)
        edge_beta_np = np.where(edge_is_ab_np, np.maximum(mbon_beta[km_mbon_np], 0.60), mbon_beta[km_mbon_np]).astype(np.float32)

        self.register_buffer("edge_kc", torch.from_numpy(km_kc_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_mbon", torch.from_numpy(km_mbon_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_comp", torch.from_numpy(edge_comp_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_zone", torch.from_numpy(edge_zone_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_kc_zone_flat", torch.from_numpy(km_kc_np * 5 + edge_zone_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_syn", torch.from_numpy(km_syn_np).to(device=dev, dtype=dtype))
        self.register_buffer("edge_side", torch.from_numpy(edge_side_np).to(device=dev, dtype=torch.long))
        self.register_buffer("edge_tau_cons", torch.from_numpy(edge_tau_cons_np).to(device=dev, dtype=dtype))
        self.register_buffer("edge_k_nuc", torch.from_numpy(edge_k_nuc_np).to(device=dev, dtype=dtype))
        self.register_buffer("edge_beta", torch.from_numpy(edge_beta_np).to(device=dev, dtype=dtype))
        self.register_buffer("edge_is_ab", torch.from_numpy(edge_is_ab_np.astype(np.float32)).to(device=dev, dtype=dtype))

        # Per-DAN family (PAM/PPL1/PPL2) & Aso 2019 NOS+ mask
        dan_types = [engine.cell_types[int(g)] for g in t["idx_DAN"]]
        dan_pam = np.array([1.0 if dt_.startswith("PAM") else 0.0 for dt_ in dan_types], dtype=np.float32)
        dan_ppl1 = np.array([1.0 if dt_.startswith("PPL1") else 0.0 for dt_ in dan_types], dtype=np.float32)
        dan_nos = np.array(
            [1.0 if dt_ in NOS_STRONG_DANS else (0.2 if dt_ in NOS_MODERATE_DANS else 0.0) for dt_ in dan_types],
            dtype=np.float32,
        )
        self.register_buffer("dan_pam_mask", torch.from_numpy(dan_pam).to(device=dev, dtype=dtype))
        self.register_buffer("dan_ppl1_mask", torch.from_numpy(dan_ppl1).to(device=dev, dtype=dtype))
        self.register_buffer("dan_nos_mask", torch.from_numpy(dan_nos).to(device=dev, dtype=dtype))

        # Connectome matrices W_{DAN->MBON}, W_{DAN->KC}, W_{DAN<->DAN}, W_{KC<->KC mAChR-B}
        w_dm_sp = sparse.csr_matrix((t["w_dm_data"], t["w_dm_indices"], t["w_dm_indptr"]), shape=(self.n_mbon, self.n_dan), dtype=np.float32)
        w_dd_sp = sparse.csr_matrix(
            (t["w_dd_data"] * float(params["dan_dop2r_gk_scale"]), t["w_dd_indices"], t["w_dd_indptr"]),
            shape=(self.n_dan, self.n_dan),
            dtype=np.float32,
        )
        self.register_buffer("w_dan_mbon", torch.from_numpy(w_dm_sp.toarray()).to(device=dev, dtype=dtype))
        self.register_buffer("w_dan_dan", torch.from_numpy(w_dd_sp.toarray()).to(device=dev, dtype=dtype))

        self.w_dan_kc_csr = torch.sparse_csr_tensor(
            torch.from_numpy(t["w_dk_indptr"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["w_dk_indices"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["w_dk_data"]).to(device=dev, dtype=dtype),
            size=(self.n_kc, self.n_dan),
            device=dev,
        )
        self.w_machrb_csr = torch.sparse_csr_tensor(
            torch.from_numpy(t["w_machrb_indptr"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["w_machrb_indices"]).to(device=dev, dtype=torch.int32),
            torch.from_numpy(t["w_machrb_data"]).to(device=dev, dtype=dtype),
            size=(self.n_kc, self.n_kc),
            device=dev,
        )
        kc_has_dan_np = (np.diff(t["w_dk_indptr"]) > 0).astype(np.float32)
        self.register_buffer("edge_has_dan", torch.from_numpy(kc_has_dan_np[km_kc_np]).to(device=dev, dtype=dtype))

        # Bilateral DPM index mapping (left -> slot 0, right -> slot 1)
        dpm_sides = [engine.sides[int(g)] for g in t["idx_DPM"]]
        self._dpm_l_idx = [int(g) for g, s in zip(t["idx_DPM"], dpm_sides) if s != "R"]
        self._dpm_r_idx = [int(g) for g, s in zip(t["idx_DPM"], dpm_sides) if s == "R"]
        self.register_buffer("_dpm_l_idx_t", torch.tensor(self._dpm_l_idx, dtype=torch.long, device=dev))
        self.register_buffer("_dpm_r_idx_t", torch.tensor(self._dpm_r_idx, dtype=torch.long, device=dev))
        self.register_buffer("_dpm_rel_buf", torch.zeros(2, dtype=dtype, device=dev))

        # Shin 2020 lobe-specific dDAT parameters
        km_lut = np.asarray(DDAT_KM_BY_REGION, dtype=np.float32)
        vmax_lut = np.asarray(DDAT_VMAX_BY_REGION, dtype=np.float32)
        self.register_buffer("mbon_ddat_km", torch.from_numpy(km_lut[mbon_ddat_reg]).to(device=dev, dtype=dtype))
        self.register_buffer("mbon_ddat_vmax", torch.from_numpy(vmax_lut[mbon_ddat_reg]).to(device=dev, dtype=dtype))
        self.register_buffer("kc_ddat_km", torch.from_numpy(km_lut[kc_ddat_reg]).to(device=dev, dtype=dtype))
        self.register_buffer("kc_ddat_vmax", torch.from_numpy(vmax_lut[kc_ddat_reg]).to(device=dev, dtype=dtype))
        self.register_buffer("mbon_is_ltm", torch.from_numpy(mbon_is_ltm).to(device=dev, dtype=dtype))

        # Exact exponential decay factors for `dt_ms`
        q_ms = lambda tau: math.exp(-self.dt_ms / float(tau))
        q_s = lambda tau: math.exp(-self.dt_s / float(tau))
        self.q_machrb = q_ms(params["tau_machrb_ms"])
        self.q_ca = q_ms(params["tau_ca_ms"])
        self.q_cam_on = q_ms(params["tau_cam_on_ms"])
        self.q_cam_off = q_ms(params["tau_cam_off_ms"])
        self.q_da_fac = q_ms(params["tau_da_fac_ms"])
        self.q_da_rec = q_ms(params["tau_da_rec_ms"])
        self.q_dop2r_girk = q_ms(params["tau_dop2r_girk_ms"])
        self.q_d1_des = q_ms(params["tau_d1_des_ms"])
        self.q_occ_on = q_ms(params["tau_occ_on_ms"])
        self.q_occ_off = q_ms(params["tau_occ_off_ms"])
        self.q_gq_up = q_ms(params["tau_gq_up_ms"])
        self.q_gq_dn = q_ms(params["tau_gq_dn_ms"])
        self.q_camp = q_ms(params["tau_camp_ms"])
        self.q_da_base = q_s(params["tau_da_base_s"])
        self.q_dan_rate = q_s(params["tau_dan_rate_s"])
        self.q_nos = q_s(params["tau_nos_s"])
        self.q_cgmp = q_s(params["tau_cgmp_s"])
        self.q_dpm_5ht = q_s(params["tau_dpm_5ht_s"])
        self.q_dpm_amn = q_s(params["tau_dpm_amn_s"])
        self.q_kc_act = q_ms(20.0)

        # --- Mutable Biophysical & Molecular State Buffers ---
        # 1. 5-Zone Subcellular KC Axon Buffers (n_kc, 5)
        self.register_buffer("kc_machrb_trace", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("gk_machrb_kc", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_ca_supp_factor", torch.ones(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_gio_camp_factor", torch.ones(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_zone_ca", torch.zeros((self.n_kc, 5), dtype=dtype, device=dev))
        self.register_buffer("kc_zone_cam", torch.zeros((self.n_kc, 5), dtype=dtype, device=dev))
        self.register_buffer("c_da_kc", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("da_base_kc", torch.zeros(self.n_kc, dtype=dtype, device=dev))
        self.register_buffer("kc_act_trace", torch.zeros(self.n_kc, dtype=dtype, device=dev))

        # 2. DAN-level states
        self.register_buffer("dan_u", torch.full((self.n_dan,), float(params["da_u0"]), dtype=dtype, device=dev))
        self.register_buffer("dan_x", torch.ones(self.n_dan, dtype=dtype, device=dev))
        self.register_buffer("dan_rate_hz", torch.zeros(self.n_dan, dtype=dtype, device=dev))
        self.register_buffer("dan_nos", torch.zeros(self.n_dan, dtype=dtype, device=dev))
        self.register_buffer("dan_dop2r_trace", torch.zeros(self.n_dan, dtype=dtype, device=dev))
        self.register_buffer("gk_dan_dop2r", torch.zeros(self.n_dan, dtype=dtype, device=dev))

        # 3. MBON-compartment states
        self.register_buffer("c_da_mbon", torch.zeros(self.n_mbon, dtype=dtype, device=dev))
        self.register_buffer("da_base_mbon", torch.zeros(self.n_mbon, dtype=dtype, device=dev))
        self.register_buffer("dop2r_tonic_mbon", torch.zeros(self.n_mbon, dtype=dtype, device=dev))
        self.register_buffer("cgmp_mbon", torch.zeros(self.n_mbon, dtype=dtype, device=dev))
        self.register_buffer("recall_gate_mbon", torch.ones(self.n_mbon, dtype=dtype, device=dev))

        # 4. Bilateral graded DPM states (L, R)
        self.register_buffer("dpm_5ht", torch.zeros(2, dtype=dtype, device=dev))
        self.register_buffer("dpm_amn", torch.zeros(2, dtype=dtype, device=dev))

        # 5. Per-edge KC -> MBON molecular cascade (strict Dale's Law: w >= 0)
        self.register_buffer("edge_d1des", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_occ", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_camp", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_gq", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("edge_w", torch.full((self.n_edges,), self.w_init, dtype=dtype, device=dev))
        self.register_buffer("edge_w_slow", torch.full((self.n_edges,), self.w_init, dtype=dtype, device=dev))
        self.register_buffer("edge_orb2", torch.zeros(self.n_edges, dtype=dtype, device=dev))
        self.register_buffer("mult_buf", torch.ones(self.n_edges, dtype=dtype, device=dev))

        # Strict Dale's Law invariant: KC -> MBON never generates inhibitory conductance
        self.gi_from_kc: float = 0.0

    # -----------------------------------------------------------------------
    # Control & Telemetry Properties
    # -----------------------------------------------------------------------
    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def freeze(self, frozen: bool = True) -> None:
        """Pause or resume synaptic plasticity updates cleanly."""
        self._frozen = bool(frozen)

    @property
    def pam_reward_da(self) -> float:
        if self.n_dan == 0:
            return 0.0
        # Mean extracellular DA across PAM-innervated compartments
        pam_w = torch.mv(self.w_dan_mbon, self.dan_pam_mask)
        m = pam_w > 0.05
        return float(self.c_da_mbon[m].mean().item()) if bool(m.any()) else float(self.c_da_mbon.mean().item())

    @property
    def ppl1_aversive_da(self) -> float:
        if self.n_dan == 0:
            return 0.0
        ppl_w = torch.mv(self.w_dan_mbon, self.dan_ppl1_mask)
        m = ppl_w > 0.05
        return float(self.c_da_mbon[m].mean().item()) if bool(m.any()) else 0.0

    @property
    def dpm_5ht_level(self) -> float:
        return float(self.dpm_5ht.mean().item())

    @property
    def orb2_ltm_mean(self) -> float:
        return float(self.edge_orb2.mean().item()) if self.n_edges > 0 else 0.0

    @property
    def kc_active_fraction(self) -> float:
        return float((self.kc_act_trace > 0.1).float().mean().item()) if self.n_kc > 0 else 0.0

    @torch.no_grad()
    def reset_state(self, *, reset_weights: bool = True, reset_traces: bool = True) -> None:
        if reset_traces:
            self.kc_machrb_trace.zero_()
            self.gk_machrb_kc.zero_()
            self.kc_ca_supp_factor.fill_(1.0)
            self.kc_gio_camp_factor.fill_(1.0)
            self.kc_zone_ca.zero_()
            self.kc_zone_cam.zero_()
            self.c_da_kc.zero_()
            self.da_base_kc.zero_()
            self.kc_act_trace.zero_()

            self.dan_u.fill_(float(self.params["da_u0"]))
            self.dan_x.fill_(1.0)
            self.dan_rate_hz.zero_()
            self.dan_nos.zero_()
            self.dan_dop2r_trace.zero_()
            self.gk_dan_dop2r.zero_()

            self.c_da_mbon.zero_()
            self.da_base_mbon.zero_()
            self.dop2r_tonic_mbon.zero_()
            self.cgmp_mbon.zero_()
            self.recall_gate_mbon.fill_(1.0)

            self.dpm_5ht.zero_()
            self.dpm_amn.zero_()

            self.edge_d1des.zero_()
            self.edge_occ.zero_()
            self.edge_camp.zero_()
            self.edge_gq.zero_()

        if reset_weights:
            self.edge_w.fill_(self.w_init)
            self.edge_w_slow.fill_(self.w_init)
            self.edge_orb2.zero_()
            self._refresh_multipliers_()
            if self._engine is not None:
                self._engine.apply_kc_mbon_multipliers(self.mult_buf)

    @torch.no_grad()
    def _refresh_multipliers_(self) -> None:
        w_eff = self.edge_w + (self.edge_beta * self.edge_orb2) * (self.edge_w_slow - self.edge_w)
        self.mult_buf.copy_((w_eff / self.w_init).clamp_min(0.0))

    @torch.no_grad()
    def step_1ms(
        self,
        engine: Any = None,
        *,
        kc_spikes: torch.Tensor | None = None,
        dan_spikes: torch.Tensor | None = None,
        dpm_release: torch.Tensor | None = None,
        da_mbon_override: torch.Tensor | None = None,
        dpm_5ht_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance 5-zone compartmental MB plasticity by 1.0 ms and update engine CSR weights."""
        eng = self._engine if engine is None else engine
        if self._frozen or self.n_edges == 0:
            return self.mult_buf

        dev = self.edge_w.device
        dt = self.dt_s
        p = self.params

        # Read live KC spikes, DAN spikes, and graded DPM release from engine
        if kc_spikes is None:
            kc_sp = eng.last_spikes.index_select(0, self.kc_global_i)
        else:
            kc_sp = torch.as_tensor(kc_spikes, dtype=torch.float32, device=dev).reshape(self.n_kc)

        if dan_spikes is None:
            dan_sp = eng.last_spikes.index_select(0, self.dan_global_i)
        else:
            dan_sp = torch.as_tensor(dan_spikes, dtype=torch.float32, device=dev).reshape(self.n_dan)

        if dpm_release is None:
            if self._dpm_l_idx_t.numel() > 0:
                dpm_l_t = eng.graded_release.index_select(0, self._dpm_l_idx_t).mean()
            else:
                dpm_l_t = self._dpm_rel_buf.new_zeros(())
            if self._dpm_r_idx_t.numel() > 0:
                dpm_r_t = eng.graded_release.index_select(0, self._dpm_r_idx_t).mean()
            else:
                dpm_r_t = dpm_l_t
            self._dpm_rel_buf[0] = dpm_l_t
            self._dpm_rel_buf[1] = dpm_r_t
            dpm_rel = self._dpm_rel_buf
        else:
            dpm_rel = torch.as_tensor(dpm_release, dtype=torch.float32, device=dev).reshape(2)

        # 1. Track smoothed KC activity & Manoim 2022 mAChR-B lateral inhibition
        self.kc_act_trace.mul_(self.q_kc_act).add_(kc_sp)
        self.kc_machrb_trace.mul_(self.q_machrb).add_(kc_sp)
        g_mb = torch.sparse.mm(self.w_machrb_csr, self.kc_machrb_trace.unsqueeze(1)).squeeze(1)
        self.gk_machrb_kc.copy_(g_mb)
        self.kc_ca_supp_factor.copy_(1.0 / (1.0 + float(p["k_machrb_ca"]) * g_mb))
        self.kc_gio_camp_factor.copy_(1.0 / (1.0 + float(p["k_gio_camp"]) * g_mb))

        # 2. 5-Zone Subcellular KC Axonal Ca2+ & Ca2+/Calmodulin Eligibility Traces (n_kc, 5)
        #    - Each zone integrates KC action-potential Cav2 influx (gated by mAChR-B)
        #      with slight proximal-to-distal axonal attenuation & axial coupling
        #      between neighboring zones z-1 <-> z <-> z+1!
        ca_in = (kc_sp * self.kc_ca_supp_factor).unsqueeze(1)
        self.kc_zone_ca.mul_(self.q_ca).add_(ca_in)
        diff_c = float(p["zone_axial_diff"])
        if diff_c > 0.0:
            ca_prev = self.kc_zone_ca.clone()
            # 1D discrete Laplacian along the 5 axonal zones
            lap = torch.zeros_like(ca_prev)
            lap[:, 1:] += ca_prev[:, :-1] - ca_prev[:, 1:]
            lap[:, :-1] += ca_prev[:, 1:] - ca_prev[:, :-1]
            self.kc_zone_ca.add_(lap, alpha=diff_c).clamp_min_(0.0)

        cam_up = self.kc_zone_cam + (1.0 - self.q_cam_on) * (self.kc_zone_ca - self.kc_zone_cam)
        cam_dn = self.q_cam_off * self.kc_zone_cam + (1.0 - self.q_cam_off) * self.kc_zone_ca
        self.kc_zone_cam.copy_(torch.where(self.kc_zone_ca > self.kc_zone_cam, cam_up, cam_dn))

        # 3. Per-DAN Tsodyks-Markram vesicular DA release + Shin 2020 dDAT + NOS/cGMP
        u0 = float(p["da_u0"])
        s_rel = dan_sp.clamp(0.0, 1.0)
        u_next = (u0 + self.q_da_fac * (self.dan_u - u0) + u0 * (1.0 - self.dan_u) * s_rel).clamp(u0, 1.0)
        release_d = dan_sp * u_next * self.dan_x * float(p["gamma_da_uM"])
        x_next = (1.0 - self.q_da_rec * (1.0 - self.dan_x) - u_next * self.dan_x * s_rel).clamp(0.0, 1.0)
        self.dan_u.copy_(u_next)
        self.dan_x.copy_(x_next)

        # DAN <-> DAN Dop2R lateral inhibition trace
        self.dan_dop2r_trace.mul_(self.q_dop2r_girk).add_(dan_sp)
        self.gk_dan_dop2r.copy_(torch.mv(self.w_dan_dan, self.dan_dop2r_trace))

        k_diff = float(p["ddat_k_diff_s"])
        if da_mbon_override is None:
            j_da_m = torch.mv(self.w_dan_mbon, release_d)
            v_ddat_m = self.mbon_ddat_vmax * self.c_da_mbon / (self.mbon_ddat_km + self.c_da_mbon)
            self.c_da_mbon.add_(j_da_m).sub_((v_ddat_m + k_diff * self.c_da_mbon) * dt).clamp_min_(0.0)

            j_da_k = torch.sparse.mm(self.w_dan_kc_csr, release_d.unsqueeze(1)).squeeze(1)
            v_ddat_k = self.kc_ddat_vmax * self.c_da_kc / (self.kc_ddat_km + self.c_da_kc)
            self.c_da_kc.add_(j_da_k).sub_((v_ddat_k + k_diff * self.c_da_kc) * dt).clamp_min_(0.0)
        else:
            ovr = torch.as_tensor(da_mbon_override, dtype=torch.float32, device=dev).reshape(-1)
            self.c_da_mbon.copy_(ovr[0].expand(self.n_mbon) if ovr.numel() == 1 else ovr[: self.n_mbon])
            self.c_da_kc.zero_()

        da_base_m_prev = self.da_base_mbon.clone()
        da_base_k_prev = self.da_base_kc.clone()
        self.da_base_mbon.mul_(self.q_da_base).add_(self.c_da_mbon, alpha=1.0 - self.q_da_base)
        self.da_base_kc.mul_(self.q_da_base).add_(self.c_da_kc, alpha=1.0 - self.q_da_base)

        k_d2r = float(p["k_dop2r_ec50_uM"])
        self.dop2r_tonic_mbon.copy_(da_base_m_prev / (da_base_m_prev + k_d2r))

        k_surp = float(p["k_surp_uM"])
        da_surp = (self.c_da_mbon - da_base_m_prev).abs()
        self.recall_gate_mbon.copy_(k_surp / (k_surp + da_surp))

        # NOS+ DAN -> NO -> sGC -> cGMP active forgetting (spares alpha1/alpha3!)
        inst_hz = dan_sp / dt
        self.dan_rate_hz.mul_(self.q_dan_rate).add_(inst_hz, alpha=1.0 - self.q_dan_rate)
        exc_hz = (self.dan_rate_hz - float(p["dan_r_base_hz"])).clamp_min(0.0) * self.dan_nos_mask
        self.dan_nos.mul_(self.q_nos).add_(exc_hz, alpha=1.0 - self.q_nos)
        no_drive_d = self.dan_nos / (float(p["k_no_half_hz"]) + self.dan_nos)
        no_drive_m = torch.mv(self.w_dan_mbon, no_drive_d)
        self.cgmp_mbon.mul_(self.q_cgmp).add_(no_drive_m, alpha=1.0 - self.q_cgmp)

        # 4. Live Graded DPM (5-HT + amnesiac PACAP-like slow sustain)
        if dpm_5ht_override is not None:
            ht_ovr = torch.as_tensor(dpm_5ht_override, dtype=torch.float32, device=dev).reshape(-1).clamp_min(0.0)
            ht_v = ht_ovr[0].expand(2) if ht_ovr.numel() == 1 else ht_ovr[:2]
            self.dpm_5ht.copy_(ht_v)
            self.dpm_amn.mul_(self.q_dpm_amn).add_(ht_v, alpha=1.0 - self.q_dpm_amn)
        else:
            dpm_h = float(p["dpm_grade_half"])
            dpm_drv = dpm_rel / (dpm_rel + dpm_h)
            self.dpm_5ht.mul_(self.q_dpm_5ht).add_(dpm_drv, alpha=1.0 - self.q_dpm_5ht)
            self.dpm_amn.mul_(self.q_dpm_amn).add_(dpm_drv, alpha=1.0 - self.q_dpm_amn)

        # 5-7. 33,496-edge Handler (2019) + NO/cGMP + DPM/Orb2 molecular cascade
        self._step_counter += 1
        k_upd = max(1, int(self.edge_update_interval_ms))
        if (k_upd <= 1) or ((self._step_counter % k_upd) == 0):
            dt_e = dt * float(k_upd)
            q_d1_e = self.q_d1_des ** k_upd if k_upd > 1 else self.q_d1_des
            q_occ_on_e = self.q_occ_on ** k_upd if k_upd > 1 else self.q_occ_on
            q_occ_off_e = self.q_occ_off ** k_upd if k_upd > 1 else self.q_occ_off
            q_camp_e = self.q_camp ** k_upd if k_upd > 1 else self.q_camp
            q_gq_up_e = self.q_gq_up ** k_upd if k_upd > 1 else self.q_gq_up
            q_gq_dn_e = self.q_gq_dn ** k_upd if k_upd > 1 else self.q_gq_dn

            _fused_mb_5zone_edge_cascade(
                self.kc_zone_cam,
                self.c_da_mbon,
                self.c_da_kc,
                da_base_m_prev,
                da_base_k_prev,
                self.dop2r_tonic_mbon,
                self.kc_gio_camp_factor,
                self.cgmp_mbon,
                self.recall_gate_mbon,
                self.dpm_5ht,
                self.dpm_amn,
                self.edge_kc_zone_flat,
                self.edge_mbon,
                self.edge_kc,
                self.edge_side,
                self.edge_has_dan,
                self.edge_is_ab,
                self.edge_k_nuc,
                self.edge_tau_cons,
                self.edge_beta,
                self.edge_d1des,
                self.edge_occ,
                self.edge_camp,
                self.edge_gq,
                self.edge_w,
                self.edge_w_slow,
                self.edge_orb2,
                self.mult_buf,
                float(p["alpha_dan_kc_loc"]),
                float(p["k_dop2r_gi"]),
                float(p["ec50_d1_uM"]) ** 2,
                float(p["ec50_d2_uM"]),
                float(p["d1_des_frac"]),
                q_d1_e,
                float(p["kappa_occ"]),
                q_occ_on_e,
                q_occ_off_e,
                float(p["k_dunce"]),
                float(p["k_rut"]),
                float(p["k_amn_camp"]),
                q_camp_e,
                float(p["theta_pka"]),
                q_gq_up_e,
                q_gq_dn_e,
                self.w_init,
                self.w_max,
                self.w_min_soft,
                self.w_floor,
                float(p["k_ltd"]),
                float(p["k_ltp"]),
                float(p["k_no_forget"]),
                float(p["k_homeo"]),
                float(p["k_floor"]),
                float(p["k_anc_0"]),
                float(p["k_anc_ltm"]),
                float(p["dpm_cons_leak"]),
                float(p["k_5ht"]),
                (float(p["k_orb2_dev_frac"]) * self.w_max) ** 4,
                self.k_orb2_self,
                self.k_orb2_deg,
                float(p["orb2_cons_eps"]),
                dt_e,
            )
            if eng is not None:
                eng.apply_kc_mbon_multipliers(self.mult_buf)
        return self.mult_buf

    # -----------------------------------------------------------------------
    # Zero-Drift Serialization
    # -----------------------------------------------------------------------
    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Serialize complete 5-zone plasticity state for exact 0.0-drift reload."""
        base = super().state_dict(*args, **kwargs)
        return {
            "buffers": {k: v.detach().cpu().clone() for k, v in base.items()},
            "frozen": bool(self._frozen),
            "step_counter": int(self._step_counter),
            "n_edges": int(self.n_edges),
            "n_kc": int(self.n_kc),
            "n_mbon": int(self.n_mbon),
            "n_dan": int(self.n_dan),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> None:
        """Restore complete 5-zone plasticity state with 0.0 reload drift."""
        bufs = state["buffers"] if "buffers" in state else state
        super().load_state_dict(bufs, strict=strict)
        if "frozen" in state:
            self._frozen = bool(state["frozen"])
        if "step_counter" in state:
            self._step_counter = int(state["step_counter"])
        self._refresh_multipliers_()
        if self._engine is not None:
            self._engine.apply_kc_mbon_multipliers(self.mult_buf)
