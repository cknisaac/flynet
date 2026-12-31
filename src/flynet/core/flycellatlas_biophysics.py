"""FlyCellAtlas & TAPIN-seq grounded biophysical parameter tables for Drosophila CNS (v2.0).

Grounded in single-cell RNA-seq / TAPIN-seq ion-channel and receptor expression atlases:
  - Li et al., *Science* 375, eabk2432 (2022) — Fly Cell Atlas (Head & VNC scRNA-seq)
  - Davis et al., *eLife* 9, e50901 (2020) — Optic-lobe & central 67-type TAPIN-seq
  - Özel et al., *Nature* 589, 88–95 (2021) — >200 optic-lobe transcriptomic clusters
  - Gouwens & Wilson, *J. Neurosci.* 29, 6239–6249 (2009) — Unipolar T-junction
    `(Passive Soma <--g_cbf-- Dendrite <--g_siz--> Spiking Distal SIZ)` & seal-corrected E_L
  - Azevedo et al., *eLife* 9, e56754 (2020) — Leg MN Henneman size principle & SIZ shunting
  - Lin et al., *J. Neurosci.* 32, 7267 (2012) & Günay et al., *PLOS Comput. Biol.* (2015) — Para `I_NaP`
  - Ishida, Sethi, Mohren, Haraguchi, Abbott & Maimon, *Cell* (2025) — `Ca-alpha1T` (Cav3)
    hyperpolarization-evoked Ca2+ spikes & 180-deg `PFNa` vector inversion
  - Kadas et al., *J. Neurosci.* 37, 10971 (2017) & Ryglewski et al., *PLOS Biol.* (2012) — `Dmca1D`/`Cac` & `[Ca2+]_i`-gated `BK`/`dSK`
  - Gonzalo-Gómez et al., *PLoS ONE* 7, e36477 (2012) — `DmIh` (HCN) hyperpolarization sag
  - Pulver & Griffith, *Nature Neurosci.* 13, 53–59 (2010) — Electrogenic `Atpalpha` `Na+/K+-ATPase` multi-second spike-counter sAHP & `Shal` (`Kv4`) deinactivation
  - Hekmat-Scafe et al., *J. Neurosci.* 26, 8943 (2006) — `kazachoc` (`kcc`) Cl- homeostasis
  - Vähäsöyrinki et al., *J. Neurosci.* 26, 2652 (2006) — `Shab` (`Kv2`) graded photoreceptor/lamina bandwidth expansion
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Sequence

import numpy as np


@dataclass(frozen=True)
class ParaIsoformProfile:
    """Alternative splice-isoform kinetic profile for Drosophila *paralytic* (`DmNav`).

    Grounded in O'Dowd et al. (1995), Olson et al. (2008), Lin et al. (2009, 2012),
    and Günay et al. (2015): mutually exclusive Exons K/L govern persistent I_NaP
    window current, while cassette exons f/e/j/h tune V_{1/2,m}, V_{1/2,h}, tau_{m,h},
    and resurgent tail conductance I_NaR.
    """

    isoform_id: int
    name: str
    dv_m_mv: float
    dv_h_mv: float
    tau_scale: float
    exon_l_frac: float
    f_nar: float


PARA_ISOFORM_PROFILES: Final[tuple[ParaIsoformProfile, ...]] = (
    ParaIsoformProfile(0, "PARA_GF_FAST",     -1.7, -0.5, 0.60, 0.25, 0.000),
    ParaIsoformProfile(1, "PARA_SPARSE_KC",    2.3, -2.5, 0.92, 0.00, 0.000),
    ParaIsoformProfile(2, "PARA_CANONICAL",    0.0,  0.0, 1.00, 1.00, 0.000),
    ParaIsoformProfile(3, "PARA_TONIC_EXONL", -2.0,  3.0, 1.15, 1.40, 0.000),
    ParaIsoformProfile(4, "PARA_BURST_CX",    -1.0,  2.5, 1.05, 1.20, 0.000),
)
PARA_ISOFORM_NAMES: Final[tuple[str, ...]] = tuple(p.name for p in PARA_ISOFORM_PROFILES)


@dataclass(frozen=True)
class CellFamilyBiophysics:
    """Unipolar 3-compartment `(Passive Soma <-> Dendrite <-> Distal SIZ)` biophysical profile."""

    family_id: int
    name: str
    # Dendritic, passive-somatic & SIZ membrane parameters (pF, nS, mV, ms)
    cm_dend_pF: float
    cm_soma_pF: float
    gL_dend_nS: float
    gL_soma_nS: float
    g_couple_nS: float      # Dendrite <-> Distal SIZ axial coupling conductance (nS)
    EL_mV: float
    V_thresh_mV: float
    V_reset_mV: float
    t_ref_ms: float
    # Active dendritic & SIZ K+ channels (nS)
    gbar_shal_nS: float     # Somatodendritic Shal (Kv4) transient I_A (Diao et al. 2010)
    dg_bk_nS: float         # Fast Slowpoke (slo) BK
    dg_dsk_nS: float        # Medium Ca2+-activated dSK
    dg_kcnq_nS: float       # Slow M-like KCNQ
    # Receptor transcriptomic scaling factors (nAChR/iGluR, Rdl/Ort, GluCla)
    scale_nachr: float
    scale_rdl_ort: float
    scale_glucl: float
    # Spiking vs non-spiking graded release parameters
    is_spiking: bool
    is_graded: bool
    grade_v_half_mV: float
    grade_k_slope_mV: float
    grade_gain: float
    is_tonic_disinhibitor: bool = False
    # v2.0 FlyCellAtlas / TAPIN-seq active voltage-gated & metabotropic densities
    gbar_shab_nS: float = 0.0    # Shab (Kv2) delayed rectifier on graded & high-bandwidth cells
    gbar_nap_nS: float = 0.0     # Para exon-L persistent Na+ (I_NaP) at SIZ
    gbar_cat_nS: float = 0.0     # Ca-alpha1T (Cav3 T-type) low-threshold rebound / PFNa Ca2+ burst
    gbar_cal_nS: float = 0.0     # Dmca1D / Cacophony (Cav1/Cav2) dendritic plateau & terminal Ca2+
    gbar_ih_nS: float = 0.0      # DmIh (HCN) hyperpolarization-activated inward sag
    ipump_max_pA: float = 2.5    # Atpalpha Na+/K+-ATPase electrogenic sAHP capacity (pA)
    alpha_gabab: float = 0.25    # GABA-B-R1/R2 slow metabotropic GIRK / Cav2 weight
    alpha_mglura: float = 0.15   # DmGluRA metabotropic glutamate weight
    alpha_machra: float = 0.0    # Signed mAChR-A (Gq + on AL iLNs/relays; - adaptation on KCs)
    f_eglu: float = 0.0          # Fraction of incoming Glu decoded via excitatory DKaiR1D/GluRIA/B (0 mV)
    alpha_nmda: float = 0.18     # Postsynaptic dNR1/dNR2 (Nmdar1/2) glutamate-gated coincidence density
    gbar_shaker_nS: float = 0.0  # Axonal/SIZ Shaker (Kv1) fast N-type transient A-current (Ryglewski & Duch 2009)
    gbar_kna_nS: float = 0.0     # dSlo2/Slack Na+-activated K+ shunting brake coupled to I_NaP (Byers et al. 2021)
    homeo_target_hz: float = 4.0 # Pumilio/Cdk5 intrinsic SIZ homeostatic firing set-point (Giachello & Baines 2015)
    # v1.3.0 Para splice isoform & fast/slow nAChR subunit kinetics
    para_isoform_id: int = 2     # Default PARA_CANONICAL (0=GF_FAST, 1=SPARSE_KC, 2=CANONICAL, 3=TONIC_EXONL, 4=BURST_CX)
    f_ach_slow: float = 0.28     # Postsynaptic fraction of slow Ca2+-permeable Dalpha5/Dalpha7 nAChR (tau = 8.5 ms)
    ca_frac_ach: float = 0.06    # Fractional Ca2+ current carried by slow nAChR subunit complex


# 24 biologically distinct FlyCellAtlas cell families spanning the intact adult CNS
FLYCELLATLAS_FAMILIES: Final[tuple[CellFamilyBiophysics, ...]] = (
    # --- Optic Lobe Graded Non-Spiking Families (0..4) ---
    CellFamilyBiophysics(
        family_id=0,
        name="Photoreceptor_R1_R8",
        cm_dend_pF=6.0, cm_soma_pF=4.0, gL_dend_nS=0.55, gL_soma_nS=0.25, g_couple_nS=1.10,
        EL_mV=-58.0, V_thresh_mV=1e6, V_reset_mV=-58.0, t_ref_ms=0.0,
        gbar_shal_nS=0.55, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.0, scale_rdl_ort=1.20, scale_glucl=0.80,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-44.0, grade_k_slope_mV=5.0, grade_gain=0.48,
        gbar_shab_nS=1.65, gbar_cal_nS=0.12, gbar_ih_nS=0.08, ipump_max_pA=3.0,
        alpha_gabab=0.15, alpha_mglura=0.10, f_eglu=0.85, alpha_nmda=0.0,
        para_isoform_id=2, f_ach_slow=0.20, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=1,
        name="Lamina_L1_L5",
        cm_dend_pF=5.5, cm_soma_pF=3.5, gL_dend_nS=0.55, gL_soma_nS=0.22, g_couple_nS=1.15,
        EL_mV=-52.0, V_thresh_mV=1e6, V_reset_mV=-52.0, t_ref_ms=0.0,
        gbar_shal_nS=0.40, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.15, scale_rdl_ort=1.55, scale_glucl=1.10,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-48.0, grade_k_slope_mV=4.5, grade_gain=0.52,
        gbar_shab_nS=0.95, gbar_cal_nS=0.10, gbar_ih_nS=0.14, ipump_max_pA=2.5,
        alpha_gabab=0.18, alpha_mglura=0.12, f_eglu=0.0, alpha_nmda=0.0,
        para_isoform_id=2, f_ach_slow=0.20, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=2,
        name="Medulla_Mi_Tm",
        cm_dend_pF=6.0, cm_soma_pF=4.0, gL_dend_nS=0.52, gL_soma_nS=0.22, g_couple_nS=1.10,
        EL_mV=-54.0, V_thresh_mV=1e6, V_reset_mV=-54.0, t_ref_ms=0.0,
        gbar_shal_nS=0.38, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.35, scale_rdl_ort=1.15, scale_glucl=1.30,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-47.5, grade_k_slope_mV=4.5, grade_gain=0.55,
        gbar_shab_nS=0.45, gbar_cat_nS=0.06, gbar_cal_nS=0.10, gbar_ih_nS=0.12, ipump_max_pA=2.0,
        alpha_gabab=0.22, alpha_mglura=0.15, alpha_machra=0.08, f_eglu=0.0, alpha_nmda=0.05,
        para_isoform_id=2, f_ach_slow=0.22, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=3,
        name="Optic_Amacrine_C_Am_Lawf",
        cm_dend_pF=7.5, cm_soma_pF=4.5, gL_dend_nS=0.58, gL_soma_nS=0.25, g_couple_nS=1.15,
        EL_mV=-54.0, V_thresh_mV=1e6, V_reset_mV=-54.0, t_ref_ms=0.0,
        gbar_shal_nS=0.32, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.15, scale_rdl_ort=1.15, scale_glucl=1.05,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-47.5, grade_k_slope_mV=4.5, grade_gain=0.42,
        gbar_shab_nS=0.35, gbar_cal_nS=0.08, gbar_ih_nS=0.08, ipump_max_pA=2.0,
        alpha_gabab=0.20, alpha_mglura=0.15, f_eglu=0.0, alpha_nmda=0.04,
        para_isoform_id=2, f_ach_slow=0.22, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=4,
        name="Optic_T4_T5",
        cm_dend_pF=5.5, cm_soma_pF=3.2, gL_dend_nS=0.50, gL_soma_nS=0.20, g_couple_nS=1.10,
        EL_mV=-56.0, V_thresh_mV=1e6, V_reset_mV=-56.0, t_ref_ms=0.0,
        gbar_shal_nS=0.35, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.45, scale_rdl_ort=1.15, scale_glucl=1.25,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-48.0, grade_k_slope_mV=4.0, grade_gain=0.62,
        gbar_shab_nS=0.45, gbar_cal_nS=0.12, gbar_ih_nS=0.06, ipump_max_pA=2.0,
        alpha_gabab=0.20, alpha_mglura=0.12, alpha_machra=0.05, f_eglu=0.0, alpha_nmda=0.0,
        para_isoform_id=2, f_ach_slow=0.20, ca_frac_ach=0.07,
    ),
    # --- Optic Spiking & Visual Projection Families (5..7) ---
    CellFamilyBiophysics(
        family_id=5,
        name="Optic_Intrinsic_Spiking",
        cm_dend_pF=6.0, cm_soma_pF=4.0, gL_dend_nS=0.50, gL_soma_nS=0.22, g_couple_nS=1.15,
        EL_mV=-58.0, V_thresh_mV=-45.0, V_reset_mV=-61.0, t_ref_ms=2.0,
        gbar_shal_nS=0.55, dg_bk_nS=0.08, dg_dsk_nS=0.05, dg_kcnq_nS=0.18,
        scale_nachr=1.15, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.02, gbar_cat_nS=0.05, gbar_cal_nS=0.08, gbar_ih_nS=0.06, ipump_max_pA=2.5,
        alpha_gabab=0.22, alpha_mglura=0.15, f_eglu=0.0, alpha_nmda=0.15,
        para_isoform_id=2, f_ach_slow=0.22, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=6,
        name="VPN_VCF_Relay",
        cm_dend_pF=8.0, cm_soma_pF=5.0, gL_dend_nS=0.58, gL_soma_nS=0.25, g_couple_nS=1.35,
        EL_mV=-58.0, V_thresh_mV=-45.0, V_reset_mV=-61.0, t_ref_ms=2.0,
        gbar_shal_nS=1.10, dg_bk_nS=0.10, dg_dsk_nS=0.08, dg_kcnq_nS=0.25,
        scale_nachr=1.25, scale_rdl_ort=1.05, scale_glucl=1.05,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.03, gbar_cat_nS=0.08, gbar_cal_nS=0.12, gbar_ih_nS=0.08, ipump_max_pA=3.5,
        alpha_gabab=0.28, alpha_mglura=0.15, f_eglu=0.0, alpha_nmda=0.20,
        para_isoform_id=2, f_ach_slow=0.24, ca_frac_ach=0.07,
    ),
    CellFamilyBiophysics(
        family_id=7,
        name="LPTC_VS_HS",
        cm_dend_pF=22.0, cm_soma_pF=14.0, gL_dend_nS=1.05, gL_soma_nS=0.45, g_couple_nS=2.80,
        EL_mV=-55.0, V_thresh_mV=-44.0, V_reset_mV=-57.0, t_ref_ms=2.2,
        gbar_shal_nS=0.80, dg_bk_nS=0.12, dg_dsk_nS=0.10, dg_kcnq_nS=0.15,
        scale_nachr=1.35, scale_rdl_ort=1.05, scale_glucl=1.15,
        # Dual graded + spikelet output (Joesch et al. 2008; Schnell et al. 2010)
        is_spiking=True, is_graded=True,
        grade_v_half_mV=-50.0, grade_k_slope_mV=5.0, grade_gain=0.38,
        gbar_shab_nS=0.55, gbar_nap_nS=0.04, gbar_cal_nS=0.20, gbar_ih_nS=0.15, ipump_max_pA=5.0,
        alpha_gabab=0.22, alpha_mglura=0.12, f_eglu=0.0, alpha_nmda=0.12,
        para_isoform_id=2, f_ach_slow=0.20, ca_frac_ach=0.07,
    ),
    # --- Mushroom Body Families (8..11) ---
    CellFamilyBiophysics(
        family_id=8,
        name="Kenyon_Cell",
        cm_dend_pF=3.2, cm_soma_pF=2.2, gL_dend_nS=0.11, gL_soma_nS=0.05, g_couple_nS=0.52,
        EL_mV=-62.0, V_thresh_mV=-45.0, V_reset_mV=-65.0, t_ref_ms=3.0,
        gbar_shal_nS=0.16, dg_bk_nS=0.04, dg_dsk_nS=0.04, dg_kcnq_nS=0.06,
        scale_nachr=5.2, scale_rdl_ort=1.20, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_cal_nS=0.05, gbar_ih_nS=0.02, ipump_max_pA=1.2,
        alpha_gabab=0.38, alpha_mglura=0.22, alpha_machra=-0.18, f_eglu=0.0, alpha_nmda=0.22,
        para_isoform_id=1, f_ach_slow=0.45, ca_frac_ach=0.09,
    ),
    CellFamilyBiophysics(
        family_id=9,
        name="MBON",
        cm_dend_pF=14.0, cm_soma_pF=10.0, gL_dend_nS=0.95, gL_soma_nS=0.38, g_couple_nS=2.10,
        EL_mV=-58.0, V_thresh_mV=-45.0, V_reset_mV=-62.0, t_ref_ms=2.4,
        gbar_shal_nS=1.80, dg_bk_nS=0.18, dg_dsk_nS=0.12, dg_kcnq_nS=0.20,
        scale_nachr=1.15, scale_rdl_ort=1.05, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.05, gbar_cat_nS=0.10, gbar_cal_nS=0.18, gbar_ih_nS=0.12, ipump_max_pA=4.5,
        alpha_gabab=0.28, alpha_mglura=0.20, f_eglu=0.0, alpha_nmda=0.32,
        para_isoform_id=2, f_ach_slow=0.40, ca_frac_ach=0.09,
    ),
    CellFamilyBiophysics(
        family_id=10,
        name="DAN_PAM_PPL",
        cm_dend_pF=11.0, cm_soma_pF=7.5, gL_dend_nS=0.75, gL_soma_nS=0.30, g_couple_nS=1.65,
        EL_mV=-56.0, V_thresh_mV=-45.0, V_reset_mV=-59.0, t_ref_ms=3.0,
        gbar_shal_nS=1.25, dg_bk_nS=0.08, dg_dsk_nS=0.16, dg_kcnq_nS=0.22,
        scale_nachr=1.20, scale_rdl_ort=1.10, scale_glucl=1.05,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        # Endogenous I_NaP + DmIh pacemaker -> ~5-8 Hz tonic resting DAN rate (Gonzalo-Gomez 2012; Cohn 2015)
        gbar_nap_nS=0.14, gbar_cat_nS=0.12, gbar_cal_nS=0.14, gbar_ih_nS=0.28, ipump_max_pA=3.5,
        alpha_gabab=0.32, alpha_mglura=0.22, f_eglu=0.0, alpha_nmda=0.26,
        para_isoform_id=3, f_ach_slow=0.35, ca_frac_ach=0.08,
    ),
    CellFamilyBiophysics(
        family_id=11,
        name="Graded_APL_DPM",
        cm_dend_pF=20.0, cm_soma_pF=14.0, gL_dend_nS=1.00, gL_soma_nS=0.40, g_couple_nS=0.85,
        EL_mV=-55.0, V_thresh_mV=1e6, V_reset_mV=-55.0, t_ref_ms=0.0,
        gbar_shal_nS=0.35, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.15, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-47.0, grade_k_slope_mV=4.2, grade_gain=0.24,
        gbar_shab_nS=0.30, gbar_cal_nS=0.15, gbar_ih_nS=0.08, ipump_max_pA=3.0,
        alpha_gabab=0.25, alpha_mglura=0.15, f_eglu=0.0, alpha_nmda=0.10,
        para_isoform_id=2, f_ach_slow=0.30, ca_frac_ach=0.07,
    ),
    # --- Central Brain, CX, Olfaction, SEZ Families (12..17) ---
    CellFamilyBiophysics(
        family_id=12,
        name="Central_Excitatory_Relay",
        cm_dend_pF=9.5, cm_soma_pF=6.0, gL_dend_nS=0.58, gL_soma_nS=0.24, g_couple_nS=1.35,
        EL_mV=-58.0, V_thresh_mV=-45.0, V_reset_mV=-61.0, t_ref_ms=2.2,
        gbar_shal_nS=1.35, dg_bk_nS=0.08, dg_dsk_nS=0.08, dg_kcnq_nS=0.22,
        scale_nachr=1.15, scale_rdl_ort=1.05, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.04, gbar_cat_nS=0.08, gbar_cal_nS=0.12, gbar_ih_nS=0.10, ipump_max_pA=3.5,
        alpha_gabab=0.34, alpha_mglura=0.18, alpha_machra=0.22, f_eglu=0.0, alpha_nmda=0.25,
        para_isoform_id=2, f_ach_slow=0.28, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=13,
        name="Central_Inhibitory_LN",
        cm_dend_pF=8.5, cm_soma_pF=5.0, gL_dend_nS=0.62, gL_soma_nS=0.25, g_couple_nS=1.45,
        EL_mV=-57.0, V_thresh_mV=-45.0, V_reset_mV=-60.0, t_ref_ms=2.0,
        gbar_shal_nS=0.95, dg_bk_nS=0.06, dg_dsk_nS=0.06, dg_kcnq_nS=0.18,
        scale_nachr=1.15, scale_rdl_ort=1.0, scale_glucl=1.05,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        # AL iLNs express Gq-coupled mAChR-A excitation counteracting STD (Rozenfeld et al. 2019)
        gbar_nap_nS=0.03, gbar_cat_nS=0.08, gbar_cal_nS=0.10, gbar_ih_nS=0.10, ipump_max_pA=3.0,
        alpha_gabab=0.28, alpha_mglura=0.15, alpha_machra=0.26, f_eglu=0.0, alpha_nmda=0.15,
        para_isoform_id=2, f_ach_slow=0.28, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=14,
        name="CX_Compass_Steering",
        cm_dend_pF=10.5, cm_soma_pF=6.5, gL_dend_nS=0.60, gL_soma_nS=0.25, g_couple_nS=1.45,
        EL_mV=-58.0, V_thresh_mV=-45.0, V_reset_mV=-61.0, t_ref_ms=2.2,
        gbar_shal_nS=1.25, dg_bk_nS=0.08, dg_dsk_nS=0.08, dg_kcnq_nS=0.20,
        scale_nachr=1.20, scale_rdl_ort=1.10, scale_glucl=1.10,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        # Enriched Ca-alpha1T (Cav3) + DmIh for rebound & PFNa 180-deg Ca2+ spike inversion (Ishida 2025 Cell)
        gbar_nap_nS=0.06, gbar_cat_nS=0.42, gbar_cal_nS=0.16, gbar_ih_nS=0.20, ipump_max_pA=3.8,
        alpha_gabab=0.32, alpha_mglura=0.20, alpha_machra=0.16, f_eglu=0.0, alpha_nmda=0.35,
        para_isoform_id=4, f_ach_slow=0.35, ca_frac_ach=0.08,
    ),
    CellFamilyBiophysics(
        family_id=15,
        name="Sensory_Brain_Primary",
        cm_dend_pF=4.8, cm_soma_pF=3.2, gL_dend_nS=0.45, gL_soma_nS=0.18, g_couple_nS=1.15,
        EL_mV=-59.0, V_thresh_mV=-45.0, V_reset_mV=-62.0, t_ref_ms=1.8,
        gbar_shal_nS=0.48, dg_bk_nS=0.06, dg_dsk_nS=0.04, dg_kcnq_nS=0.18,
        scale_nachr=1.05, scale_rdl_ort=1.05, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        # High presynaptic GABA_B on ORN/GRN/JO axon terminals (Olsen & Wilson 2008)
        gbar_cal_nS=0.08, gbar_ih_nS=0.06, ipump_max_pA=2.8,
        alpha_gabab=0.55, alpha_mglura=0.15, f_eglu=0.0, alpha_nmda=0.0,
        para_isoform_id=2, f_ach_slow=0.20, ca_frac_ach=0.05,
    ),
    CellFamilyBiophysics(
        family_id=16,
        name="Descending_Neuron",
        cm_dend_pF=16.0, cm_soma_pF=11.0, gL_dend_nS=0.98, gL_soma_nS=0.40, g_couple_nS=2.40,
        EL_mV=-58.0, V_thresh_mV=-45.0, V_reset_mV=-62.0, t_ref_ms=2.6,
        gbar_shal_nS=2.00, dg_bk_nS=0.65, dg_dsk_nS=0.25, dg_kcnq_nS=0.32,
        scale_nachr=1.18, scale_rdl_ort=1.05, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.07, gbar_cat_nS=0.14, gbar_cal_nS=0.28, gbar_ih_nS=0.16, ipump_max_pA=6.5,
        alpha_gabab=0.26, alpha_mglura=0.18, alpha_machra=0.24, f_eglu=0.0, alpha_nmda=0.28,
        para_isoform_id=2, f_ach_slow=0.25, ca_frac_ach=0.07,
    ),
    CellFamilyBiophysics(
        family_id=17,
        name="Head_Motor_Neuron",
        cm_dend_pF=17.0, cm_soma_pF=12.0, gL_dend_nS=1.15, gL_soma_nS=0.45, g_couple_nS=2.60,
        EL_mV=-58.0, V_thresh_mV=-46.0, V_reset_mV=-62.0, t_ref_ms=3.5,
        gbar_shal_nS=1.45, dg_bk_nS=0.30, dg_dsk_nS=0.20, dg_kcnq_nS=0.25,
        scale_nachr=1.15, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.09, gbar_cat_nS=0.12, gbar_cal_nS=0.32, gbar_ih_nS=0.15, ipump_max_pA=7.5,
        alpha_gabab=0.25, alpha_mglura=0.20, alpha_machra=0.14, f_eglu=0.0, alpha_nmda=0.22,
        para_isoform_id=4, f_ach_slow=0.25, ca_frac_ach=0.06,
    ),
    # --- Ventral Nerve Cord Families (18..23; Azevedo et al. 2020 Henneman Law) ---
    CellFamilyBiophysics(
        family_id=18,
        name="MN_Leg_Fast",
        cm_dend_pF=40.0, cm_soma_pF=26.0, gL_dend_nS=3.90, gL_soma_nS=1.20, g_couple_nS=7.50,
        EL_mV=-66.0, V_thresh_mV=-45.0, V_reset_mV=-70.0, t_ref_ms=3.8,
        gbar_shal_nS=2.40, dg_bk_nS=0.70, dg_dsk_nS=0.25, dg_kcnq_nS=0.20,
        scale_nachr=1.08, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.08, gbar_cat_nS=0.15, gbar_cal_nS=0.45, gbar_ih_nS=0.22, ipump_max_pA=14.0,
        alpha_gabab=0.25, alpha_mglura=0.20, f_eglu=0.0, alpha_nmda=0.20,
        para_isoform_id=2, f_ach_slow=0.15, ca_frac_ach=0.05,
    ),
    CellFamilyBiophysics(
        family_id=19,
        name="MN_Leg_Inter",
        cm_dend_pF=21.0, cm_soma_pF=14.0, gL_dend_nS=1.80, gL_soma_nS=0.60, g_couple_nS=4.00,
        EL_mV=-59.0, V_thresh_mV=-45.0, V_reset_mV=-63.0, t_ref_ms=4.2,
        gbar_shal_nS=1.55, dg_bk_nS=0.40, dg_dsk_nS=0.20, dg_kcnq_nS=0.20,
        scale_nachr=1.08, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.10, gbar_cat_nS=0.14, gbar_cal_nS=0.35, gbar_ih_nS=0.18, ipump_max_pA=10.0,
        alpha_gabab=0.25, alpha_mglura=0.20, f_eglu=0.0, alpha_nmda=0.22,
        para_isoform_id=3, f_ach_slow=0.22, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=20,
        name="MN_Leg_Slow_SETi",
        cm_dend_pF=11.0, cm_soma_pF=7.5, gL_dend_nS=0.78, gL_soma_nS=0.28, g_couple_nS=2.00,
        EL_mV=-56.0, V_thresh_mV=-45.0, V_reset_mV=-60.0, t_ref_ms=4.8,
        gbar_shal_nS=0.80, dg_bk_nS=0.20, dg_dsk_nS=0.15, dg_kcnq_nS=0.20,
        scale_nachr=1.10, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        # High-R_in, low-rheobase slow postural MN; silent (0 Hz) without nAChR premotor synaptic tone (Azevedo 2020 eLife)
        gbar_nap_nS=0.08, gbar_cat_nS=0.12, gbar_cal_nS=0.28, gbar_ih_nS=0.16, ipump_max_pA=7.5,
        alpha_gabab=0.26, alpha_mglura=0.20, f_eglu=0.0, alpha_nmda=0.24,
        para_isoform_id=2, f_ach_slow=0.25, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=21,
        name="MN_VNC_Other",
        cm_dend_pF=17.0, cm_soma_pF=11.0, gL_dend_nS=1.45, gL_soma_nS=0.48, g_couple_nS=3.10,
        EL_mV=-58.0, V_thresh_mV=-45.0, V_reset_mV=-62.0, t_ref_ms=3.8,
        gbar_shal_nS=1.70, dg_bk_nS=0.40, dg_dsk_nS=0.20, dg_kcnq_nS=0.20,
        scale_nachr=1.08, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.10, gbar_cat_nS=0.12, gbar_cal_nS=0.32, gbar_ih_nS=0.16, ipump_max_pA=9.0,
        alpha_gabab=0.25, alpha_mglura=0.20, f_eglu=0.0, alpha_nmda=0.20,
        para_isoform_id=2, f_ach_slow=0.22, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=22,
        name="VNC_IN_Excitatory_AN",
        cm_dend_pF=7.5, cm_soma_pF=4.8, gL_dend_nS=0.60, gL_soma_nS=0.24, g_couple_nS=1.45,
        EL_mV=-57.5, V_thresh_mV=-45.0, V_reset_mV=-61.0, t_ref_ms=2.0,
        gbar_shal_nS=0.90, dg_bk_nS=0.12, dg_dsk_nS=0.06, dg_kcnq_nS=0.15,
        scale_nachr=1.10, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.05, gbar_cat_nS=0.14, gbar_cal_nS=0.14, gbar_ih_nS=0.12, ipump_max_pA=4.0,
        alpha_gabab=0.28, alpha_mglura=0.18, alpha_machra=0.08, f_eglu=0.0, alpha_nmda=0.20,
        para_isoform_id=2, f_ach_slow=0.25, ca_frac_ach=0.06,
    ),
    CellFamilyBiophysics(
        family_id=23,
        name="VNC_IN_Inhibitory_SN",
        cm_dend_pF=6.2, cm_soma_pF=4.0, gL_dend_nS=0.58, gL_soma_nS=0.22, g_couple_nS=1.40,
        EL_mV=-57.5, V_thresh_mV=-45.0, V_reset_mV=-61.0, t_ref_ms=1.9,
        gbar_shal_nS=0.60, dg_bk_nS=0.06, dg_dsk_nS=0.04, dg_kcnq_nS=0.14,
        scale_nachr=1.08, scale_rdl_ort=1.05, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
        gbar_nap_nS=0.03, gbar_cat_nS=0.12, gbar_cal_nS=0.10, gbar_ih_nS=0.10, ipump_max_pA=3.5,
        alpha_gabab=0.35, alpha_mglura=0.15, alpha_machra=0.12, f_eglu=0.0, alpha_nmda=0.12,
        para_isoform_id=2, f_ach_slow=0.25, ca_frac_ach=0.06,
    ),
)

assert len(FLYCELLATLAS_FAMILIES) == 24

FAMILY_NAME_TO_ID: Final[dict[str, int]] = {f.name: f.family_id for f in FLYCELLATLAS_FAMILIES}
FAMILY_NAMES: Final[tuple[str, ...]] = tuple(f.name for f in FLYCELLATLAS_FAMILIES)

# Complete Nern et al. (2025 Nature) & Özel et al. (2021 Nature) graded optic-lobe prefixes
LAMINA_GRADED_TYPES: Final[frozenset[str]] = frozenset({"L1", "L2", "L3", "L4", "L5"})
MEDULLA_GRADED_PREFIXES: Final[tuple[str, ...]] = (
    "Mi", "Tm", "Cm", "Sm", "Y", "Tlp",
)
OPTIC_AMACRINE_GRADED_PREFIXES: Final[tuple[str, ...]] = (
    "C2", "C3", "Am", "Lawf", "Dm", "Lai", "T1", "CT1", "Pm", "LPi", "Li",
)
OPTIC_T4_T5_PREFIXES: Final[tuple[str, ...]] = (
    "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d", "T2", "T3",
)
CX_COMPASS_PREFIXES: Final[tuple[str, ...]] = (
    "EPG", "PEN", "PEG", "Delta7", "PFL", "PFN", "PFR", "PFG",
    "ER", "ExR", "FC", "FB", "FS", "FR", "EL", "TuBu", "hDelta", "vDelta",
)

# Photoreceptor histamine Ort (tau ~ 1.6 ms; Pantazis et al. 2008) vs central Rdl GABA_A (tau = 7.5 ms)
ORT_FAST_TARGET_PREFIXES: Final[tuple[str, ...]] = (
    "L1", "L2", "L3", "Am", "Lai", "Dm8", "Dm9", "Dm-DRA", "Tm5", "Tm20", "OCG", "DNp28",
)

# Auditory courtship IPI-rebound cell types (aPN1, aIP-c AVLP720-722m, vPN1 AVLP761-763m)
AUD_REBOUND_TYPES: Final[frozenset[str]] = frozenset({
    "CB1078", "CB1542", "SAD051_a", "SAD051_b", "SAD052", "SAD057",
    "AVLP720m", "AVLP721m", "AVLP722m",
    "AVLP761m", "AVLP762m", "AVLP763m",
})

# Presynaptic O(N) Tsodyks-Markram short-term plasticity table: (U_0, tau_rec_ms, tau_fac_ms)
STP_PRESYN_TABLE: Final[dict[str, tuple[float, float, float]]] = {
    "ORN":          (0.75, 500.0, 0.0),   # Kazama & Wilson 2008 MPFA Pr ~ 0.75, strong vesicle depletion STD
    "JO_B":         (0.45,  38.0, 0.0),   # Fast-recovering auditory JO-B STD preserving 35 ms courtship song pulse IPIs
    "SENSORY":      (0.48, 220.0, 0.0),   # JO / FeCO / CS mechanosensory onset adaptation
    "ALPN":         (0.18, 110.0, 140.0), # Gruntman & Turner 2013 sustaining/facilitating PN->KC calyx claws
    "ALLN":         (0.20, 120.0, 110.0), # Nagel & Wilson 2016 sustaining AL local interneuron inhibition
    "VPN":          (0.32, 190.0, 0.0),   # Visual projection onset STD (fam_id == 6 ONLY!)
    "PN_VPN":       (0.32, 190.0, 0.0),   # Backward-compat alias for VPN
    "KC":           (0.14,  90.0, 220.0), # Sparse KC facilitation (exact 1.0x 1st spike, >1.45x paired-pulse facilitation)
    "MBON_DN":      (0.20, 120.0, 0.0),   # MBON & general DN burst damping
    "GF_DNP01":     (0.45,  22.0, 0.0),   # Tanouye & Wyman 1980 >150 Hz 1:1 Giant Fiber fidelity
    "PSI_LABILE":   (0.68, 180.0, 0.0),   # Tanouye & Wyman 1980 ~50 Hz labile PSI->DLMn cutoff
    "VNC_PREMOTOR": (0.22,  90.0, 40.0),  # 10-15 Hz tripod CPG premotor burst sustain
    "GRADED":       (0.18, 140.0, 0.0),   # Photoreceptor/lamina ribbon RRP adaptation (Nikolaev 2009)
    "DEFAULT":      (0.20, 150.0, 0.0),   # Central & VNC IN baseline
}

# Core biophysical constants (1.0 ms Rush-Larsen + exact unipolar Schur 3-compartment solver)
ENGINE_BIOPHYSICS_DEFAULTS: Final[dict[str, float]] = {
    "dt_ms": 1.0,
    # Fast ionotropic receptor kinetics & reversal potentials
    "tau_ach_ms": 2.5,      # Backward-compatible default single-trace nAChR tau
    "tau_ach_fast_ms": 2.0, # Fast nAChR_fast subunit tau (alpha1/alpha2/alpha6 + fast Dalpha7; SCHEMA v4)
    "tau_ach_slow_ms": 8.5, # Slow Ca2+-permeable Dalpha5/Dalpha7 nAChR subunit tau (SCHEMA v4)
    "f_ca_ach_fast": 0.02,  # Baseline fast nAChR Ca2+ permeability fraction
    "tau_ort_ms": 1.6,      # Ultra-fast Ort histamine Cl- channel (Pantazis et al. 2008)
    "tau_gaba_ms": 7.5,     # Rdl GABA_A / HisCl1
    "tau_glucl_ms": 12.0,   # GluCla
    "e_ach_mv": 0.0,
    "e_na_mv": 55.0,
    "e_ca_mv": 110.0,
    "e_h_mv": -32.0,        # DmIh mixed Na+/K+ HCN reversal (Gonzalo-Gomez et al. 2012)
    "e_gaba_mv": -70.0,     # Baseline Rdl Cl-/HCO3- reversal (dynamically shifted by [Cl-]_i)
    "e_glucl_mv": -74.0,    # Baseline GluCla Cl- reversal (dynamically shifted by [Cl-]_i)
    "e_k_mv": -80.0,
    # Shiu et al. (2024) calibrated charge-matched unitary synapse amplitude
    "w_syn_mv": 0.275,
    "tau_ref_shiu_ms": 5.0,
    # Unipolar geometry: compact distal SIZ & passive soma Cell-Body Fiber (Gouwens & Wilson 2009)
    "siz_cap_ratio": 0.16,
    "siz_cap_min_pf": 0.45,
    "siz_cap_max_pf": 3.20,
    "cbf_g_per_pf": 0.045,
    "cbf_g_min_ns": 0.15,
    "cbf_g_max_ns": 0.80,
    "soma_spikelet_mv": 9.5,
    # Dendritic Shal (Kv4) & Shab (Kv2) + split BK / dSK / KCNQ kinetics
    "shal_v_half_m_mv": -40.0,
    "shal_k_m_mv": 8.0,
    "shal_v_half_h_mv": -65.0,
    "shal_k_h_mv": 6.0,
    "tau_ma_ms": 1.5,
    "tau_ha_ms": 20.0,
    "shab_v_half_mv": -34.0,
    "shab_k_mv": 7.5,
    "tau_shab_ms": 4.5,
    # Axonal / SIZ Shaker (Kv1) fast N-type ball-and-chain transient A-current (Ryglewski & Duch 2009; Gasque 2005)
    "shaker_v_half_m_mv": -26.0,
    "shaker_k_m_mv": 6.5,
    "tau_shk_m_ms": 0.45,
    "shaker_v_half_h_mv": -47.0,
    "shaker_k_h_mv": 5.5,
    "shaker_h_floor": 0.08,
    "tau_shk_h_ms": 4.5,
    # dSlo2 / Slack Na+-activated K+ conductance brake coupled to I_NaP (Byers, Hahm & Tsunoda 2021)
    "kna_ec50_delta_mM": 15.0,
    "kna_nap_micro_mM_per_pA": 0.14,
    "na_influx_mM_per_pA_ms": 1.8e-5,
    # Pumilio -> Para & Cdk5 distal SIZ g_c intrinsic homeostatic plasticity (Giachello & Baines 2015; Günay 2015)
    "tau_siz_homeo_s": 20.0,
    "k_pumilio_s": 0.025,
    "k_cdk5_s": 0.015,
    "tau_bk_ms": 3.0,
    "tau_dsk_ms": 25.0,
    "tau_kcnq_ms": 90.0,
    # Persistent Na+ (I_NaP, Para exon-L), Ca-alpha1T (Cav3), Dmca1D (Cav1/2), and DmIh (HCN)
    "nap_v_half_mv": -46.0,
    "nap_k_mv": 3.8,
    "tau_nap_ms": 5.0,
    "cat_v_half_m_mv": -55.0,
    "cat_k_m_mv": 4.5,
    "tau_cat_m_ms": 2.5,
    "cat_v_half_h_mv": -66.0,
    "cat_k_h_mv": 4.0,
    "tau_cat_h_ms": 45.0,
    "cat_rel_gain": 0.55,   # Ca-alpha1T burst vesicular release efficacy (Ishida et al. 2025 Cell)
    "cal_v_half_mv": -37.5, # Subthreshold Dmca1D L-type dendritic plateau onset (Kadas et al. 2017)
    "cal_k_mv": 4.5,
    "tau_cal_ms": 2.5,
    "tau_cal_cdi_ms": 260.0,
    "cal_cdi_k_uM": 1.8,
    "tau_ca_i_ms": 35.0,
    "ca_i_rest_uM": 0.05,
    "ih_v_half_mv": -85.0,
    "ih_camp_shift_mv": 11.0,
    "ih_k_mv": 7.0,
    "tau_ih_ms": 160.0,
    # dNR1/dNR2 NMDA kinetics calibrated for adult fly CNS [Mg2+]_o = 4.0 mM (Jahr & Stevens; Xia 2005; Miyashita 2012)
    "tau_nmda_ms": 35.0,
    "nmda_mg_coeff": 1.12,
    "nmda_mg_zdelta": 1.58,
    "nmda_ca_frac": 0.11,
    "nmda_cap_rel": 2.2,
    # Electrogenic Atpalpha Na+/K+-ATPase pump sAHP (Pulver & Griffith 2010) & kazachoc KCC Cl-
    "na_i_rest_mM": 10.0,
    "na_i_k_half_mM": 14.0,
    "na_spike_load_mM": 0.38,
    "tau_na_pump_ms": 4500.0,
    "cl_i_rest_mM": 5.5,
    "cl_ext_mM": 117.0,
    "tau_kcc_ms": 1200.0,
    # Slow metabotropic fast-NT receptors (GABA_B, DmGluRA, mAChR-A, mAChR-B)
    "tau_gabab_on_ms": 35.0,
    "tau_gabab_off_ms": 300.0,
    "gabab_k_half": 0.35,
    "tau_mglura_ms": 350.0,
    "tau_machra_ms": 250.0,
    "tau_machrb_ms": 150.0,
    "machrb_gk_per_syn": 0.014,
    # Axo-axonic presynaptic shunt & GABA_B release gating (Dallmann et al. 2024; Olsen & Wilson 2008)
    "axo_shunt_gamma": 0.45,
    "axo_gabab_beta": 1.10,
    "graded_rrp_beta": 0.0025,
    # Dual active-zone release pool floor (Unc13A phasic + Unc13B tonic sustained reserve; Fulterer et al. 2018; Böhme et al. 2016)
    "stp_x_floor": 0.22,
    # Rectifying ShakB(N+16)/ShakB(L) gap junction parameters (Phelan et al. Curr Biol 2008: V_j,1/2 ~ +15..20 mV)
    "rect_v_half_mv": 15.0,
    "rect_k_mv": 5.0,
    "ap_rect_eff_mv": 18.0, # 1-ms charge-equivalent SIZ AP potential across rectifying ShakB(N+16)/(L) synapses
    # Wireless monoaminergic GPCR arousal time constants (ms)
    "tau_oa_vuma1_ms": 500.0,
    "tau_oa_optic_ms": 600.0,
    "tau_5ht_al_ms": 600.0,
    "tau_5ht_cx_ms": 600.0,
    "tau_da_cx_ms": 450.0,
    "tau_da_fb_ms": 450.0,
    "tau_da_ppl2_ms": 500.0,
    "tau_tyr_ms": 400.0,
    "gpcr_k_half": 0.35,
    "oa_optic_gain_alpha": 0.35,
    # Ornstein-Uhlenbeck miniature synaptic conductance background
    "tau_bg_ms": 5.0,
    "ou_mu_e_rel": 0.012,
    "ou_sigma_e_rel": 0.020,
    "ou_mu_i_rel": 0.008,
    "ou_sigma_i_rel": 0.015,
    # VNC completeness-aware homeostatic weight normalization
    "vnc_u0_syn": 200.0,
    "vnc_in_gamma": 0.50,
    "vnc_mn_gamma": 0.72,
    "vnc_in_exc_gain": 0.95,
    "vnc_mn_exc_gain": 3.60,
    "vnc_inh_gain": 1.15,
    "vnc_dn_boost": 3.40,
    "vnc_sn_gain": 1.35,
    # Ectotherm reference temperature (Celsius)
    "temp_ref_c": 23.0,
}


DNR1_DNR2_POSITIVE_PREFIXES: Final[tuple[str, ...]] = (
    "KC", "PAM", "PPL1", "ER", "PFL", "PFN", "FC", "hDelta", "vDelta", "pC1", "P1",
)
_NON_DN_CLOCK_PREFIXES: Final[tuple[str, ...]] = ("DN1", "DN2", "DN3", "DNES")
_EXTRA_DN_PREFIXES: Final[tuple[str, ...]] = ("MDN", "pIP10", "BDN2", "oDN1", "aDN1", "aDN2")

PURE_GLUCL_PREFIXES: Final[tuple[str, ...]] = (
    "Mi1", "Tm3", "L5", "T4", "T5", "EPG", "ORN", "MBON",
    "adPN", "lPN", "vPN", "ilPN", "l2PN", "ivPN", "lLN", "vLN",
    "DN1", "DN2", "DN3", "DNES",
)


def compute_pure_glucl_mask(cell_types: Sequence[str] | np.ndarray) -> np.ndarray:
    """Boolean mask of strictly GluCla-inhibitory postsynaptic cell types (zero dNR1/dNR2 or kainate)."""
    return np.array(
        [
            t.startswith(PURE_GLUCL_PREFIXES)
            or t.endswith(("_adPN", "_lPN", "_vPN", "_lvPN", "_ilPN", "_l2PN", "_ivPN"))
            or ("_adPN" in t)
            or ("_lPN" in t)
            or ("_lvPN" in t)
            or ("_ilPN" in t)
            or ("_l2PN" in t)
            or ("_ivPN" in t)
            for t in (str(x) for x in cell_types)
        ],
        dtype=bool,
    )


def compute_dnr1_dnr2_mask(
    cell_types: Sequence[str] | np.ndarray,
    superclasses: Sequence[str] | np.ndarray | None = None,
    flywire_types: Sequence[str] | np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask of authentic adult Drosophila dNR1/dNR2 (Nmdar1/Nmdar2)-positive targets.

    Includes Tm5c (excitatory kainate Block 0) and central associative/integrative populations
    (KC, PAM/PPL1 DANs, associative CX ER/PFL/PFN/FC/hDelta/vDelta, pC1/P1, descending neurons),
    excluding circadian clock DN1/DN2/DN3/DNES neurons, strictly GluCla-inhibitory targets
    (EPG, MBON, ALPN, ALLN, Mi1, Tm3, L5, T4/T5, ORN), and VNC motor/premotor reciprocal-inhibition pools.
    """
    tp_s = [str(x) for x in cell_types]
    n = len(tp_s)
    sc_s = [str(x) for x in superclasses] if superclasses is not None and len(superclasses) == n else None
    fw_s = [str(x) for x in flywire_types] if flywire_types is not None and len(flywire_types) == n else None
    is_pos = np.zeros(n, dtype=bool)
    for i, t in enumerate(tp_s):
        hit = (
            (t == "Tm5c")
            or t.startswith(DNR1_DNR2_POSITIVE_PREFIXES)
            or (t.startswith("DN") and not t.startswith(_NON_DN_CLOCK_PREFIXES))
            or t.startswith(_EXTRA_DN_PREFIXES)
        )
        if not hit and sc_s is not None:
            sc_i = sc_s[i]
            if sc_i in ("descending_neuron", "descending"):
                hit = True
        if not hit and fw_s is not None:
            fw_i = fw_s[i]
            if fw_i.startswith(("pC1", "P1")):
                hit = True
        is_pos[i] = hit
    return is_pos & (~compute_pure_glucl_mask(tp_s))


def assign_flycellatlas_families(
    superclasses: np.ndarray,
    cell_types: np.ndarray,
    nt_sign: np.ndarray,
    mn_leg_id: np.ndarray,
    mn_pool_id: np.ndarray,
    mn_tier_id: np.ndarray,
    ti_ext_pool_code: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign every neuron in a MaleCNS table to its 24-family FlyCellAtlas ID."""
    n = len(superclasses)
    fam = np.full(n, FAMILY_NAME_TO_ID["Central_Excitatory_Relay"], dtype=np.uint8)
    is_seti = np.zeros(n, dtype=bool)

    for i in range(n):
        sc = str(superclasses[i])
        tp = str(cell_types[i])
        sgn = float(nt_sign[i])

        if sc == "ol_sensory":
            fam[i] = 0  # Photoreceptor_R1_R8 (graded)
            continue

        if sc == "ol_intrinsic":
            if tp in LAMINA_GRADED_TYPES:
                fam[i] = 1  # Lamina_L1_L5 (graded)
            elif tp.startswith(OPTIC_T4_T5_PREFIXES):
                fam[i] = 4  # Optic_T4_T5 (graded)
            elif tp.startswith(OPTIC_AMACRINE_GRADED_PREFIXES):
                fam[i] = 3  # Optic_Amacrine_C_Am_Lawf (graded, incl. CT1, Pm, LPi, Li!)
            elif tp.startswith(MEDULLA_GRADED_PREFIXES):
                fam[i] = 2  # Medulla_Mi_Tm (graded, incl. Cm, Sm, Y, Tlp!)
            else:
                fam[i] = 5  # Optic_Intrinsic_Spiking
            continue

        if tp.startswith(("VS", "HS", "H1", "H2", "LPT")):
            fam[i] = 7  # LPTC_VS_HS (dual graded + spikelet!)
            continue

        if sc in ("visual_projection", "visual_centrifugal"):
            fam[i] = 6  # VPN_VCF_Relay
            continue

        if tp.startswith("KC"):
            fam[i] = 8  # Kenyon_Cell
            continue
        if tp.startswith("MBON"):
            fam[i] = 9  # MBON
            continue
        if tp.startswith(("PAM", "PPL1", "PPL2", "PPM12")):
            fam[i] = 10  # DAN_PAM_PPL
            continue
        if tp in ("APL", "DPM"):
            fam[i] = 11  # Graded_APL_DPM
            continue

        if sc == "descending_neuron":
            fam[i] = 16  # Descending_Neuron
            continue
        if sc in ("cb_motor", "cb_endocrine"):
            fam[i] = 17  # Head_Motor_Neuron / Neurosecretory
            continue
        if sc in ("cb_sensory", "ENS"):
            fam[i] = 15  # Sensory_Brain_Primary
            continue

        if sc == "cb_intrinsic":
            if tp.startswith(CX_COMPASS_PREFIXES):
                fam[i] = 14  # CX_Compass_Steering
            elif sgn < 0.0:
                fam[i] = 13  # Central_Inhibitory_LN
            else:
                fam[i] = 12  # Central_Excitatory_Relay
            continue

        if sc in ("vnc_motor", "vnc_efferent", "vnc_endocrine"):
            if mn_leg_id[i] >= 0:
                tier = int(mn_tier_id[i])
                if int(mn_pool_id[i]) == ti_ext_pool_code and tier == 0:
                    fam[i] = 20  # MN_Leg_Slow_SETi
                    is_seti[i] = True
                elif tier == 0:
                    fam[i] = 20  # MN_Leg_Slow_SETi
                elif tier == 1:
                    fam[i] = 19  # MN_Leg_Inter
                else:
                    fam[i] = 18  # MN_Leg_Fast (incl. FETi, TTM_jump)
            else:
                fam[i] = 21  # MN_VNC_Other
            continue

        if sc in ("ascending_neuron", "efferent_ascending"):
            fam[i] = 22 if sgn >= 0.0 else 23
            continue

        if sc in ("vnc_sensory", "sensory_ascending"):
            fam[i] = 15  # Primary mechano/chemosensory axon terminals (high axo-axonic GABA_B!)
            continue

        if sc == "vnc_intrinsic":
            fam[i] = 23 if sgn < 0.0 else 22
            continue

    return fam, is_seti


def build_biophysical_vectors(
    family_id: np.ndarray,
    cell_types: np.ndarray,
    tot_syn_all: np.ndarray,
    mn_leg_id: np.ndarray,
    mn_size_s: np.ndarray,
    is_seti: np.ndarray,
    superclasses: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Expand 24-family FlyCellAtlas & TAPIN-seq profiles into per-neuron float32 vectors."""
    n = len(family_id)
    n_fam = len(FLYCELLATLAS_FAMILIES)
    p = ENGINE_BIOPHYSICS_DEFAULTS

    def _lut(attr: str) -> np.ndarray:
        return np.array([float(getattr(f, attr)) for f in FLYCELLATLAS_FAMILIES], dtype=np.float32)

    c_d = _lut("cm_dend_pF")[family_id].copy()
    c_soma = _lut("cm_soma_pF")[family_id].copy()
    g_ld = _lut("gL_dend_nS")[family_id].copy()
    g_lsoma = _lut("gL_soma_nS")[family_id].copy()
    g_c = _lut("g_couple_nS")[family_id].copy()
    e_l = _lut("EL_mV")[family_id].copy()
    v_th = _lut("V_thresh_mV")[family_id].copy()
    v_rst = _lut("V_reset_mV")[family_id].copy()
    t_ref = _lut("t_ref_ms")[family_id].copy()
    gbar_a = _lut("gbar_shal_nS")[family_id].copy()
    gbar_shab = _lut("gbar_shab_nS")[family_id].copy()
    gbar_nap = _lut("gbar_nap_nS")[family_id].copy()
    gbar_cat = _lut("gbar_cat_nS")[family_id].copy()
    gbar_cal = _lut("gbar_cal_nS")[family_id].copy()
    gbar_ih = _lut("gbar_ih_nS")[family_id].copy()
    ipump_max = _lut("ipump_max_pA")[family_id].copy()
    dg_bk = _lut("dg_bk_nS")[family_id].copy()
    dg_dsk = _lut("dg_dsk_nS")[family_id].copy()
    dg_kcnq = _lut("dg_kcnq_nS")[family_id].copy()
    scale_nachr = _lut("scale_nachr")[family_id].copy()
    scale_rdl_ort = _lut("scale_rdl_ort")[family_id].copy()
    scale_glucl = _lut("scale_glucl")[family_id].copy()
    alpha_gabab = _lut("alpha_gabab")[family_id].copy()
    alpha_mglura = _lut("alpha_mglura")[family_id].copy()
    alpha_machra = _lut("alpha_machra")[family_id].copy()
    f_eglu = _lut("f_eglu")[family_id].copy()
    alpha_nmda = _lut("alpha_nmda")[family_id].copy()
    f_ach_slow = _lut("f_ach_slow")[family_id].copy()
    ca_frac_ach = _lut("ca_frac_ach")[family_id].copy()
    para_isoform_id = np.array([int(f.para_isoform_id) for f in FLYCELLATLAS_FAMILIES], dtype=np.uint8)[family_id].copy()
    is_spiking = _lut("is_spiking")[family_id].copy()
    is_graded = _lut("is_graded")[family_id].copy()
    grade_v_half = _lut("grade_v_half_mV")[family_id].copy()
    grade_k_slope = _lut("grade_k_slope_mV")[family_id].copy()
    grade_gain = _lut("grade_gain")[family_id].copy()

    # Morphological passive & active scaling across ALL non-leg-MN families (0..17, 21..23)
    for fid in range(n_fam):
        if fid in (18, 19, 20):
            continue
        m = family_id == fid
        if not np.any(m):
            continue
        if fid == 11:  # Giant APL / DPM arbors
            scale = np.full(int(m.sum()), 3.5, dtype=np.float32)
        else:
            med_s = float(np.median(tot_syn_all[m])) + 50.0
            scale = np.clip(((tot_syn_all[m] + 50.0) / med_s) ** 0.22, 0.70, 1.65).astype(np.float32)
        g_ld[m] *= scale
        g_lsoma[m] *= scale
        g_c[m] *= scale
        c_d[m] *= scale
        c_soma[m] *= scale
        ipump_max[m] *= scale

    # Cell-type-specific transcriptomic overrides (TAPIN-seq Davis et al. 2020; Ishida et al. 2025 Cell)
    tp_arr = np.asarray(cell_types, dtype="U48")
    # 1) PFNa: strong Ca-alpha1T (Cav3) + DmIh enabling hyperpolarization-evoked 180-deg Ca2+ vector inversion
    is_pfna = np.array([t.startswith("PFNa") for t in tp_arr], dtype=bool)
    if np.any(is_pfna):
        gbar_cat[is_pfna] = np.clip(1.50 * g_ld[is_pfna], 0.65, 1.15)
        gbar_ih[is_pfna] = np.clip(0.42 * g_ld[is_pfna], 0.18, 0.35)

    # 2) Tm5c: Clumsy / DKaiR1D excitatory kainate glutamate receptor (Karuppudurai et al. 2014 Neuron)
    is_tm5c = tp_arr == "Tm5c"
    if np.any(is_tm5c):
        f_eglu[is_tm5c] = 0.92
        scale_glucl[is_tm5c] = 0.10

    # 3) Strictly GluCla-inhibitory postsynaptic targets (Mi1, Tm3, L5, T4/T5, EPG, ALPNs *_adPN/*_lPN/*_vPN, ALLN, MBON, ORN)
    is_pure_glucl = compute_pure_glucl_mask(tp_arr)
    if np.any(is_pure_glucl):
        f_eglu[is_pure_glucl] = 0.0
    # Restrict functional dNR1/dNR2 NMDA strictly to authentic central associative/integrative targets + Tm5c
    is_dnr12_pos = compute_dnr1_dnr2_mask(tp_arr, superclasses=superclasses)
    alpha_nmda[~is_dnr12_pos] = 0.0

    # 3b) Persistent social/compass plateau hubs (pC1/P1 & EPG/hDelta Dmca1D L-type dendritic bistability; Deutsch 2020; Kadas 2017)
    is_pc1 = np.array([t.startswith(("pC1", "P1")) for t in tp_arr], dtype=bool)
    if np.any(is_pc1):
        gbar_cal[is_pc1] = np.maximum(gbar_cal[is_pc1], 0.42)
    is_cx_plat = np.array([t.startswith(("EPG", "hDelta", "FC2")) for t in tp_arr], dtype=bool)
    if np.any(is_cx_plat):
        gbar_cal[is_cx_plat] = np.maximum(gbar_cal[is_cx_plat], 0.28)

    # 3c) Auditory 35 ms IPI post-inhibitory rebound biophysics on aPN1 / AVLP720-722m / vPN1
    is_aud_rebound = np.isin(tp_arr, list(AUD_REBOUND_TYPES))
    if np.any(is_aud_rebound):
        gbar_cat[is_aud_rebound] = 0.55
        gbar_ih[is_aud_rebound] = 0.22

    # 3d) Para (DmNav) splice-isoform cell-type overrides & receptor subunit kinetics overrides
    is_gf_fast_para = (
        (tp_arr == "DNp01")
        | (tp_arr == "TTMn")
        | (tp_arr == "PSI")
        | np.array([t.startswith("OCG") for t in tp_arr], dtype=bool)
    )
    if np.any(is_gf_fast_para):
        para_isoform_id[is_gf_fast_para] = 0  # PARA_GF_FAST (Exon K + f + a/b)
    if np.any(is_pc1):
        para_isoform_id[is_pc1] = 4  # PARA_BURST_CX (Exon L + h + a/b)

    is_fast_escape_ach = (tp_arr == "DNp01") | (tp_arr == "TTMn") | (tp_arr == "PSI")
    if np.any(is_fast_escape_ach):
        f_ach_slow[is_fast_escape_ach] = 0.12
        ca_frac_ach[is_fast_escape_ach] = 0.08
    is_lptc_centrif = np.isin(tp_arr, ["DCH", "VCH", "V1"])
    if np.any(is_lptc_centrif):
        f_ach_slow[is_lptc_centrif] = 0.20
        ca_frac_ach[is_lptc_centrif] = 0.07

    para_dv_m_mv = np.array([pr.dv_m_mv for pr in PARA_ISOFORM_PROFILES], dtype=np.float32)[para_isoform_id]
    para_dv_h_mv = np.array([pr.dv_h_mv for pr in PARA_ISOFORM_PROFILES], dtype=np.float32)[para_isoform_id]
    para_tau_scale = np.array([pr.tau_scale for pr in PARA_ISOFORM_PROFILES], dtype=np.float32)[para_isoform_id]
    para_exon_l_frac = np.array([pr.exon_l_frac for pr in PARA_ISOFORM_PROFILES], dtype=np.float32)[para_isoform_id]
    para_f_nar = np.array([pr.f_nar for pr in PARA_ISOFORM_PROFILES], dtype=np.float32)[para_isoform_id]

    # 4) SCHEMA v4 decouples ultra-fast 1.6 ms Ort histamine via companion W_ort CSR, so Rdl runs at pure 7.5 ms everywhere!
    tau_gaba_vec = np.full(n, float(p["tau_gaba_ms"]), dtype=np.float32)

    # 5) Primary sensory terminals (100% of CNS inputs onto sensory afferents are axo-axonic!)
    if superclasses is not None:
        sc_arr = np.asarray(superclasses, dtype="U32")
        is_prim_sens = np.isin(sc_arr, ["ol_sensory", "cb_sensory", "vnc_sensory", "sensory_ascending"])
    else:
        is_prim_sens = np.isin(family_id, [0, 15])

    # Giant Fiber (DNp01): huge 7.5 um axon -> low R_in, hyperpolarized, fast tau_m = 8 ms
    is_gf = tp_arr == "DNp01"
    if np.any(is_gf):
        g_ld[is_gf] = 3.00
        g_lsoma[is_gf] = 0.90
        g_c[is_gf] = 7.50
        c_d[is_gf] = 22.0
        c_soma[is_gf] = 16.0
        e_l[is_gf] = -64.0
        v_th[is_gf] = -46.0
        v_rst[is_gf] = -66.0
        t_ref[is_gf] = 1.4

    # Continuous Azevedo et al. (2020 eLife) Henneman size-principle law for leg MNs
    # Slow MNs remain silent (0 Hz) without nAChR premotor synaptic drive while keeping high R_in (~650-720 MOhm).
    g_tonic = np.zeros(n, dtype=np.float32)
    leg_mn_idxs = np.where(mn_leg_id >= 0)[0]
    for idx in leg_mn_idxs:
        s = float(np.clip(mn_size_s[idx], 0.0, 1.0))
        g_tot = 1.4 * ((7.0 / 1.4) ** s)  # 1.4 nS (slow, 714 MOhm) -> 7.0 nS (fast, 143 MOhm)
        tau_m = 14.0 - 4.0 * s            # 14 ms (slow) -> 10 ms (fast)
        g_ld[idx] = 0.68 * g_tot
        g_lsoma[idx] = 0.22 * g_tot
        g_c[idx] = 1.45 * g_tot
        c_d[idx] = tau_m * g_ld[idx]
        c_soma[idx] = 16.0 * g_lsoma[idx]
        e_l[idx] = -56.0 - 12.0 * s
        v_th[idx] = -45.0
        v_rst[idx] = e_l[idx] - 4.0
        gbar_nap[idx] = float(0.08 * (1.0 - 0.40 * s))
        ipump_max[idx] = float(6.5 + 8.5 * s)

    # Unipolar 3-compartment parameters:
    #   - Compact Distal SIZ (`c_s`, `g_ls`): fast axonal Ank2 segment (0.45..3.2 pF)
    #   - Passive Soma (`c_soma`, `g_lsoma`) hanging off thin Cell Body Fiber `g_cbf` (0.15..0.80 nS)
    c_siz = np.clip(float(p["siz_cap_ratio"]) * c_d, float(p["siz_cap_min_pf"]), float(p["siz_cap_max_pf"])).astype(np.float32)
    g_lsiz = np.clip(float(p["siz_cap_ratio"]) * g_ld, 0.04, 0.65).astype(np.float32)
    g_cbf = np.clip(float(p["cbf_g_per_pf"]) * c_soma, float(p["cbf_g_min_ns"]), float(p["cbf_g_max_ns"])).astype(np.float32)

    # Axonal/SIZ Shaker (Kv1) transient I_A & dSlo2/Slack Na+-activated K+ (I_KNa) conductances
    is_sp_mask = is_spiking > 0.5
    gbar_shaker = np.where(is_sp_mask, np.clip(0.55 * gbar_a + 0.35 * c_siz, 0.12, 2.60), 0.0).astype(np.float32)
    # Kenyon Cells have prominent axonal/peduncular Shaker Kv1 (~60% of total KC I_A; Gasque et al. 2005)
    gbar_shaker[family_id == 8] = np.maximum(gbar_shaker[family_id == 8], 0.38)
    # dSlo2 I_KNa enriched in cholinergic central neurons & glutamatergic MNs with I_NaP (Byers et al. 2021)
    gbar_kna = np.where(is_sp_mask, np.clip(0.25 * g_ld + 3.8 * gbar_nap, 0.08, 2.20), 0.0).astype(np.float32)
    homeo_target_hz = np.where(
        family_id == 8, 1.2, np.where(np.isin(family_id, [10, 20]), 7.5, np.where(is_sp_mask, 5.0, 0.0))
    ).astype(np.float32)

    # Graded release resting offset:
    # Tonically active early visual neurons (R1-R8, L1, L2, L3, Mi9, Dm9, Dm-DRA1/2) have
    # grade_r_rest = 0.0 so adapted background luminance drives continuous histamine / GluCla /
    # color-opponent tone (enabling BOTH ON disinhibition and OFF L2/L3/T5 rebound!).
    is_tonic_optic = np.isin(tp_arr, ["L1", "L2", "L3", "Mi9", "Dm9", "Dm-DRA1", "Dm-DRA2"]) | (family_id == 0)
    is_l1 = (tp_arr == "L1") & (is_graded > 0.5)
    sig_at_el = 1.0 / (1.0 + np.exp(-np.clip((e_l - grade_v_half) / np.maximum(grade_k_slope, 1e-3), -30.0, 30.0)))
    grade_r_rest = np.where((is_graded > 0.5) & (~is_tonic_optic), sig_at_el, 0.0).astype(np.float32)

    # Electrotonic DC transfer conductance G_eff_{dend->siz} (accounting for passive soma T-junction!)
    # At DC, passive soma draws 0 net current (`V_soma == V_dend`), so `g_eff_ds` depends cleanly on `(g_ld, g_lsiz, g_c)`!
    g_eff_ds = (g_ld * g_lsiz + g_c * (g_ld + g_lsiz)) / np.maximum(g_c, 1e-6)

    return {
        "family_id": family_id.astype(np.uint8),
        "c_d": c_d,
        "c_s": c_siz,            # Compact distal SIZ capacitance (pF)
        "c_soma": c_soma,        # Passive cell body capacitance (pF)
        "g_ld": g_ld,
        "g_ls": g_lsiz,          # Distal SIZ leak conductance (nS)
        "g_lsoma": g_lsoma,      # Passive soma leak conductance (nS)
        "g_c": g_c,              # Dendrite <-> SIZ coupling conductance (nS)
        "g_cbf": g_cbf,          # Soma <-> Dendrite thin Cell-Body Fiber conductance (nS)
        "e_l": e_l,
        "v_th": v_th,
        "v_rst": v_rst,
        "t_ref": t_ref,
        "gbar_a": gbar_a,
        "gbar_shab": gbar_shab,
        "gbar_nap": gbar_nap,
        "gbar_cat": gbar_cat,
        "gbar_cal": gbar_cal,
        "gbar_ih": gbar_ih,
        "gbar_shaker": gbar_shaker,
        "gbar_kna": gbar_kna,
        "homeo_target_hz": homeo_target_hz,
        "ipump_max": ipump_max,
        "dg_bk": dg_bk,
        "dg_dsk": dg_dsk,
        "dg_kcnq": dg_kcnq,
        "scale_nachr": scale_nachr,
        "scale_rdl_ort": scale_rdl_ort,
        "scale_glucl": scale_glucl,
        "alpha_gabab": alpha_gabab,
        "alpha_mglura": alpha_mglura,
        "alpha_machra": alpha_machra,
        "f_eglu": f_eglu,
        "is_pure_glucl": is_pure_glucl,
        "alpha_nmda": alpha_nmda,
        "f_ach_slow": f_ach_slow,
        "ca_frac_ach": ca_frac_ach,
        "para_isoform_id": para_isoform_id.astype(np.uint8),
        "para_dv_m_mv": para_dv_m_mv,
        "para_dv_h_mv": para_dv_h_mv,
        "para_tau_scale": para_tau_scale,
        "para_exon_l_frac": para_exon_l_frac,
        "para_f_nar": para_f_nar,
        "tau_gaba_vec": tau_gaba_vec,
        "is_primary_sensory": is_prim_sens.astype(np.uint8),
        "is_spiking": is_spiking,
        "is_graded": is_graded,
        "grade_v_half": grade_v_half,
        "grade_k_slope": grade_k_slope,
        "grade_gain": grade_gain,
        "grade_r_rest": grade_r_rest,
        "is_l1_tonic": is_l1.astype(np.uint8),
        "is_tonic_optic": is_tonic_optic.astype(np.uint8),
        "g_tonic": g_tonic,
        "g_eff_ds": g_eff_ds.astype(np.float32),
    }
