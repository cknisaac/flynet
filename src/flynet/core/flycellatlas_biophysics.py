"""FlyCellAtlas-grounded 24-family biophysical parameter table for Drosophila CNS.

Grounded in single-cell RNA-seq ion-channel and neurotransmitter receptor profiles
from the Fly Cell Atlas (Li et al., Science 2022; Davie et al., Cell 2018) and
whole-cell patch-clamp recordings across Drosophila optic lobe, Mushroom Body,
Central Complex, and Ventral Nerve Cord motor pools (Azevedo et al., eLife 2020;
Shiu et al., Nature 2024; Strother et al., eLife 2017; Gruntman et al., eLife 2018).

Key biological upgrade for intact `full_malecns` (164,587 neurons):
  - Real Drosophila photoreceptors (`R1-R8`) and lamina/medulla/lobula intrinsic
    interneurons (`L1-L5`, `Mi1/Mi4/Mi9`, `Tm1-Tm9/Tm20`, `C2/C3`, `Am`, `Lawf`,
    `Dm*`, `Lai`, `T4a-d`, `T5a-d`) express very low `Para/DmNav` voltage-gated
    Na+ channels in FlyCellAtlas and operate as non-spiking graded-potential
    neurons, alongside giant Mushroom Body `APL` and `DPM` interneurons.
  - Each graded family carries calibrated continuous vesicular release parameters
    (`v_half_mV`, `k_slope_mV`, `grade_gain`, `is_tonic_disinhibitor`) so visual
    signals propagate organically across `R1-R8 -> L1-L5 -> Mi/Tm -> T4/T5 -> VPN`
    through the exact same 3-NT (`nAChR`, `Rdl/Ort`, `GluCla`) conductance engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np


@dataclass(frozen=True)
class CellFamilyBiophysics:
    """Single-cell RNA-seq grounded two-compartment unipolar COBA-2C profile."""

    family_id: int
    name: str
    # Dendritic & SIZ/somatic passive membrane (pF, nS, mV, ms)
    cm_dend_pF: float
    cm_soma_pF: float
    gL_dend_nS: float
    gL_soma_nS: float
    g_couple_nS: float
    EL_mV: float
    V_thresh_mV: float
    V_reset_mV: float
    t_ref_ms: float
    # Active K+ channels: Shaker/Shal (I_A) + BK (3ms) / dSK (25ms) / KCNQ (90ms)
    gbar_shal_nS: float
    dg_bk_nS: float
    dg_dsk_nS: float
    dg_kcnq_nS: float
    # Receptor scaling factors (FlyCellAtlas nAChR, Rdl GABA_A / Ort, GluCla)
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


# 24 biologically distinct FlyCellAtlas cell families spanning the intact adult CNS
FLYCELLATLAS_FAMILIES: Final[tuple[CellFamilyBiophysics, ...]] = (
    # --- Optic Lobe Graded Non-Spiking Families (0..4) ---
    CellFamilyBiophysics(
        family_id=0,
        name="Photoreceptor_R1_R8",
        cm_dend_pF=6.0, cm_soma_pF=4.0, gL_dend_nS=0.50, gL_soma_nS=0.35, g_couple_nS=1.00,
        EL_mV=-55.0, V_thresh_mV=1e6, V_reset_mV=-55.0, t_ref_ms=0.0,
        gbar_shal_nS=0.40, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-43.0, grade_k_slope_mV=4.0, grade_gain=0.22,
    ),
    CellFamilyBiophysics(
        family_id=1,
        name="Lamina_L1_L5",
        cm_dend_pF=5.5, cm_soma_pF=3.5, gL_dend_nS=0.50, gL_soma_nS=0.35, g_couple_nS=1.10,
        EL_mV=-52.0, V_thresh_mV=1e6, V_reset_mV=-52.0, t_ref_ms=0.0,
        gbar_shal_nS=0.30, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.1, scale_rdl_ort=1.35, scale_glucl=1.1,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-54.0, grade_k_slope_mV=4.0, grade_gain=0.14,
        is_tonic_disinhibitor=False,  # L1 specifically receives tonic disinhibitor flag per cell
    ),
    CellFamilyBiophysics(
        family_id=2,
        name="Medulla_Mi_Tm",
        cm_dend_pF=6.0, cm_soma_pF=4.0, gL_dend_nS=0.50, gL_soma_nS=0.35, g_couple_nS=1.05,
        EL_mV=-52.0, V_thresh_mV=1e6, V_reset_mV=-52.0, t_ref_ms=0.0,
        gbar_shal_nS=0.35, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.25, scale_rdl_ort=1.0, scale_glucl=1.25,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-43.0, grade_k_slope_mV=4.0, grade_gain=0.18,
    ),
    CellFamilyBiophysics(
        family_id=3,
        name="Optic_Amacrine_C_Am_Lawf",
        cm_dend_pF=7.5, cm_soma_pF=5.0, gL_dend_nS=0.55, gL_soma_nS=0.40, g_couple_nS=1.15,
        EL_mV=-52.0, V_thresh_mV=1e6, V_reset_mV=-52.0, t_ref_ms=0.0,
        gbar_shal_nS=0.30, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-42.0, grade_k_slope_mV=4.5, grade_gain=0.10,
    ),
    CellFamilyBiophysics(
        family_id=4,
        name="Optic_T4_T5",
        cm_dend_pF=5.5, cm_soma_pF=3.5, gL_dend_nS=0.48, gL_soma_nS=0.34, g_couple_nS=1.05,
        EL_mV=-53.0, V_thresh_mV=1e6, V_reset_mV=-53.0, t_ref_ms=0.0,
        gbar_shal_nS=0.30, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.35, scale_rdl_ort=1.05, scale_glucl=1.10,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-43.0, grade_k_slope_mV=3.8, grade_gain=0.22,
    ),
    # --- Optic Spiking & Visual Projection Families (5..7) ---
    CellFamilyBiophysics(
        family_id=5,
        name="Optic_Intrinsic_Spiking",
        cm_dend_pF=6.0, cm_soma_pF=4.0, gL_dend_nS=0.50, gL_soma_nS=0.35, g_couple_nS=1.00,
        EL_mV=-52.0, V_thresh_mV=-45.0, V_reset_mV=-55.0, t_ref_ms=2.2,
        gbar_shal_nS=0.55, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.20,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=6,
        name="VPN_VCF_Relay",
        cm_dend_pF=8.0, cm_soma_pF=5.0, gL_dend_nS=0.60, gL_soma_nS=0.40, g_couple_nS=1.20,
        EL_mV=-52.0, V_thresh_mV=-45.0, V_reset_mV=-55.0, t_ref_ms=2.2,
        gbar_shal_nS=1.20, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.30,
        scale_nachr=1.10, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=7,
        name="LPTC_VS_HS",
        cm_dend_pF=22.0, cm_soma_pF=18.0, gL_dend_nS=1.10, gL_soma_nS=1.00, g_couple_nS=2.80,
        EL_mV=-52.0, V_thresh_mV=-44.0, V_reset_mV=-55.0, t_ref_ms=2.5,
        gbar_shal_nS=0.80, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.15,
        scale_nachr=1.15, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    # --- Mushroom Body Families (8..11) ---
    CellFamilyBiophysics(
        family_id=8,
        name="Kenyon_Cell",
        cm_dend_pF=3.5, cm_soma_pF=2.0, gL_dend_nS=0.10, gL_soma_nS=0.08, g_couple_nS=0.48,
        EL_mV=-58.0, V_thresh_mV=-45.0, V_reset_mV=-62.0, t_ref_ms=3.0,
        gbar_shal_nS=0.14, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.06,
        scale_nachr=4.8, scale_rdl_ort=1.15, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=9,
        name="MBON",
        cm_dend_pF=15.0, cm_soma_pF=12.0, gL_dend_nS=1.00, gL_soma_nS=0.80, g_couple_nS=2.00,
        EL_mV=-55.0, V_thresh_mV=-45.0, V_reset_mV=-60.0, t_ref_ms=2.5,
        gbar_shal_nS=2.00, dg_bk_nS=0.15, dg_dsk_nS=0.10, dg_kcnq_nS=0.20,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=10,
        name="DAN_PAM_PPL",
        cm_dend_pF=12.0, cm_soma_pF=8.0, gL_dend_nS=0.80, gL_soma_nS=0.60, g_couple_nS=1.50,
        EL_mV=-52.0, V_thresh_mV=-45.0, V_reset_mV=-55.0, t_ref_ms=3.0,
        gbar_shal_nS=1.50, dg_bk_nS=0.0, dg_dsk_nS=0.15, dg_kcnq_nS=0.25,
        scale_nachr=1.05, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=11,
        name="Graded_APL_DPM",
        cm_dend_pF=20.0, cm_soma_pF=20.0, gL_dend_nS=1.00, gL_soma_nS=1.00, g_couple_nS=0.42,
        EL_mV=-52.0, V_thresh_mV=1e6, V_reset_mV=-52.0, t_ref_ms=0.0,
        gbar_shal_nS=0.0, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.0,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=False, is_graded=True,
        grade_v_half_mV=-45.0, grade_k_slope_mV=4.0, grade_gain=0.15,
    ),
    # --- Central Brain, CX, Olfaction, SEZ Families (12..16) ---
    CellFamilyBiophysics(
        family_id=12,
        name="Central_Excitatory_Relay",
        cm_dend_pF=10.0, cm_soma_pF=6.0, gL_dend_nS=0.60, gL_soma_nS=0.40, g_couple_nS=1.20,
        EL_mV=-52.0, V_thresh_mV=-45.0, V_reset_mV=-55.0, t_ref_ms=2.2,
        gbar_shal_nS=1.50, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.25,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=13,
        name="Central_Inhibitory_LN",
        cm_dend_pF=9.0, cm_soma_pF=5.0, gL_dend_nS=0.65, gL_soma_nS=0.45, g_couple_nS=1.35,
        EL_mV=-52.0, V_thresh_mV=-45.0, V_reset_mV=-55.0, t_ref_ms=2.0,
        gbar_shal_nS=1.00, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.18,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=14,
        name="CX_Compass_Steering",
        cm_dend_pF=11.0, cm_soma_pF=7.0, gL_dend_nS=0.62, gL_soma_nS=0.42, g_couple_nS=1.30,
        EL_mV=-52.0, V_thresh_mV=-45.0, V_reset_mV=-56.0, t_ref_ms=2.2,
        gbar_shal_nS=1.35, dg_bk_nS=0.05, dg_dsk_nS=0.05, dg_kcnq_nS=0.22,
        scale_nachr=1.05, scale_rdl_ort=1.05, scale_glucl=1.05,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=15,
        name="Sensory_Brain_Primary",
        cm_dend_pF=5.0, cm_soma_pF=3.5, gL_dend_nS=0.45, gL_soma_nS=0.35, g_couple_nS=1.00,
        EL_mV=-55.0, V_thresh_mV=-45.0, V_reset_mV=-58.0, t_ref_ms=2.0,
        gbar_shal_nS=0.50, dg_bk_nS=0.0, dg_dsk_nS=0.0, dg_kcnq_nS=0.20,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=16,
        name="Descending_Neuron",
        cm_dend_pF=16.0, cm_soma_pF=12.0, gL_dend_nS=1.00, gL_soma_nS=0.85, g_couple_nS=2.20,
        EL_mV=-54.0, V_thresh_mV=-45.0, V_reset_mV=-58.0, t_ref_ms=3.0,
        gbar_shal_nS=2.20, dg_bk_nS=0.70, dg_dsk_nS=0.25, dg_kcnq_nS=0.35,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=17,
        name="Head_Motor_Neuron",
        cm_dend_pF=18.0, cm_soma_pF=14.0, gL_dend_nS=1.20, gL_soma_nS=1.00, g_couple_nS=2.60,
        EL_mV=-55.0, V_thresh_mV=-46.0, V_reset_mV=-60.0, t_ref_ms=4.0,
        gbar_shal_nS=1.50, dg_bk_nS=0.30, dg_dsk_nS=0.20, dg_kcnq_nS=0.25,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    # --- Ventral Nerve Cord Families (18..23; Azevedo et al. 2020 Henneman Law) ---
    CellFamilyBiophysics(
        family_id=18,
        name="MN_Leg_Fast",
        cm_dend_pF=42.0, cm_soma_pF=28.0, gL_dend_nS=4.00, gL_soma_nS=3.00, g_couple_nS=8.50,
        EL_mV=-66.0, V_thresh_mV=-45.0, V_reset_mV=-70.0, t_ref_ms=4.0,
        gbar_shal_nS=2.50, dg_bk_nS=0.70, dg_dsk_nS=0.25, dg_kcnq_nS=0.20,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=19,
        name="MN_Leg_Inter",
        cm_dend_pF=22.0, cm_soma_pF=15.0, gL_dend_nS=1.85, gL_soma_nS=1.35, g_couple_nS=4.20,
        EL_mV=-58.0, V_thresh_mV=-45.0, V_reset_mV=-62.0, t_ref_ms=4.5,
        gbar_shal_nS=1.60, dg_bk_nS=0.40, dg_dsk_nS=0.20, dg_kcnq_nS=0.20,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=20,
        name="MN_Leg_Slow_SETi",
        cm_dend_pF=11.5, cm_soma_pF=8.0, gL_dend_nS=0.80, gL_soma_nS=0.60, g_couple_nS=2.00,
        EL_mV=-49.5, V_thresh_mV=-45.0, V_reset_mV=-54.0, t_ref_ms=5.0,
        gbar_shal_nS=0.80, dg_bk_nS=0.20, dg_dsk_nS=0.15, dg_kcnq_nS=0.20,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=21,
        name="MN_VNC_Other",
        cm_dend_pF=18.0, cm_soma_pF=12.0, gL_dend_nS=1.50, gL_soma_nS=1.00, g_couple_nS=3.20,
        EL_mV=-58.0, V_thresh_mV=-45.0, V_reset_mV=-62.0, t_ref_ms=4.0,
        gbar_shal_nS=1.80, dg_bk_nS=0.40, dg_dsk_nS=0.20, dg_kcnq_nS=0.20,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=22,
        name="VNC_IN_Excitatory",
        cm_dend_pF=6.5, cm_soma_pF=4.5, gL_dend_nS=0.60, gL_soma_nS=0.45, g_couple_nS=1.40,
        EL_mV=-55.0, V_thresh_mV=-45.0, V_reset_mV=-60.0, t_ref_ms=2.0,
        gbar_shal_nS=0.90, dg_bk_nS=0.10, dg_dsk_nS=0.05, dg_kcnq_nS=0.15,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
    CellFamilyBiophysics(
        family_id=23,
        name="VNC_IN_Inhibitory_AN_SN",
        cm_dend_pF=6.0, cm_soma_pF=4.0, gL_dend_nS=0.60, gL_soma_nS=0.42, g_couple_nS=1.35,
        EL_mV=-55.0, V_thresh_mV=-45.0, V_reset_mV=-60.0, t_ref_ms=2.0,
        gbar_shal_nS=0.60, dg_bk_nS=0.03, dg_dsk_nS=0.03, dg_kcnq_nS=0.15,
        scale_nachr=1.0, scale_rdl_ort=1.0, scale_glucl=1.0,
        is_spiking=True, is_graded=False,
        grade_v_half_mV=0.0, grade_k_slope_mV=1.0, grade_gain=0.0,
    ),
)

assert len(FLYCELLATLAS_FAMILIES) == 24

FAMILY_NAME_TO_ID: Final[dict[str, int]] = {f.name: f.family_id for f in FLYCELLATLAS_FAMILIES}
FAMILY_NAMES: Final[tuple[str, ...]] = tuple(f.name for f in FLYCELLATLAS_FAMILIES)

# Optic-lobe graded non-spiking type sets (Para/DmNav-low in FlyCellAtlas)
LAMINA_GRADED_TYPES: Final[frozenset[str]] = frozenset({"L1", "L2", "L3", "L4", "L5"})
MEDULLA_GRADED_PREFIXES: Final[tuple[str, ...]] = (
    "Mi1", "Mi2", "Mi4", "Mi9", "Mi13", "Mi15",
    "Tm1", "Tm2", "Tm3", "Tm4", "Tm5", "Tm6", "Tm8", "Tm9", "Tm12", "Tm20", "TmY",
)
OPTIC_AMACRINE_GRADED_PREFIXES: Final[tuple[str, ...]] = (
    "C2", "C3", "Am", "Lawf", "Dm", "Lai", "T1",
)
OPTIC_T4_T5_PREFIXES: Final[tuple[str, ...]] = (
    "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d", "T2", "T3",
)
CX_COMPASS_PREFIXES: Final[tuple[str, ...]] = (
    "EPG", "PEN", "Delta7", "PFL", "PFN", "ER", "TuBu", "hDelta", "vDelta",
)

# Presynaptic O(N) Tsodyks-Markram short-term plasticity table: (U_0, tau_rec_ms, tau_fac_ms)
STP_PRESYN_TABLE: Final[dict[str, tuple[float, float, float]]] = {
    "ORN":      (0.70, 450.0, 0.0),   # Kazama & Wilson 2008 strong STD
    "SENSORY":  (0.55, 250.0, 0.0),   # JO / FeCO / CS onset adaptation
    "PN_VPN":   (0.35, 200.0, 0.0),   # ALPN / VPN moderate STD
    "KC":       (0.25, 150.0, 80.0),  # Sparse KC mild facilitation
    "MBON_DN":  (0.20, 120.0, 0.0),   # Homeostatic burst damping
    "DEFAULT":  (0.20, 150.0, 0.0),   # Central & VNC IN baseline
}

# Core biophysical constants (1.0 ms Euler/Rush-Larsen/semi-implicit solver)
ENGINE_BIOPHYSICS_DEFAULTS: Final[dict[str, float]] = {
    "dt_ms": 1.0,
    # 3-channel ionotropic receptor kinetics & reversal potentials
    "tau_ach_ms": 2.5,
    "tau_gaba_ms": 7.5,     # Rdl GABA_A / Ort HisCl1
    "tau_glucl_ms": 12.0,   # GluCla
    "e_ach_mv": 0.0,
    "e_gaba_mv": -70.0,
    "e_glucl_mv": -74.0,
    "e_k_mv": -80.0,
    # Shiu et al. (2024) calibrated charge-matched unitary synapse amplitude
    "w_syn_mv": 0.275,
    "tau_ref_shiu_ms": 5.0,
    # Shal (Kv4) & split BK / dSK / KCNQ kinetics
    "shal_v_half_m_mv": -40.0,
    "shal_k_m_mv": 8.0,
    "shal_v_half_h_mv": -65.0,
    "shal_k_h_mv": 6.0,
    "tau_ma_ms": 1.5,
    "tau_ha_ms": 20.0,
    "tau_bk_ms": 3.0,
    "tau_dsk_ms": 25.0,
    "tau_kcnq_ms": 90.0,
    # Whole-MB KC mAChR-B slow GIRK K+ inhibition (Manoim et al. 2022)
    "tau_machrb_ms": 150.0,
    "machrb_gk_per_syn": 0.014,
    # Rectifying ShakB(N+16)/ShakB(L) gap junction parameters
    "rect_v_half_mv": 2.0,
    "rect_k_mv": 4.0,
    # Wireless monoaminergic GPCR arousal time constants (ms)
    "tau_oa_vuma1_ms": 500.0,
    "tau_oa_optic_ms": 600.0,
    "tau_5ht_al_ms": 600.0,
    "tau_5ht_cx_ms": 600.0,
    "tau_da_cx_ms": 450.0,
    "tau_da_ppl2_ms": 500.0,
    "gpcr_k_half": 0.35,
    "oa_optic_gain_alpha": 0.30,
    # 100% uniform inhibitable OU miniature synaptic conductance background
    "tau_bg_ms": 5.0,
    "ou_mu_e_rel": 0.012,
    "ou_sigma_e_rel": 0.020,
    "ou_mu_i_rel": 0.008,
    "ou_sigma_i_rel": 0.015,
    # SETi tonic resting postural conductance (nS -> ~10-15 Hz smooth resting tone)
    "seti_g_tonic_ns": 0.165,
    # VNC completeness-aware homeostatic weight normalization (uniform across all legs)
    "vnc_u0_syn": 200.0,
    "vnc_in_gamma": 0.50,
    "vnc_mn_gamma": 0.72,
    "vnc_in_exc_gain": 0.95,
    "vnc_mn_exc_gain": 3.60,
    "vnc_inh_gain": 1.15,
    "vnc_dn_boost": 3.40,
    "vnc_sn_gain": 1.35,
}


def assign_flycellatlas_families(
    superclasses: np.ndarray,
    cell_types: np.ndarray,
    nt_sign: np.ndarray,
    mn_leg_id: np.ndarray,
    mn_pool_id: np.ndarray,
    mn_tier_id: np.ndarray,
    ti_ext_pool_code: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign every neuron in a MaleCNS table to its 24-family FlyCellAtlas ID.

    Returns:
      - family_id: uint8 array `(N,)` in `0..23`.
      - is_seti: bool array `(N,)` marking slow tonic tibial extensors (`SETi`).
    """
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
            elif tp.startswith(MEDULLA_GRADED_PREFIXES):
                fam[i] = 2  # Medulla_Mi_Tm (graded)
            elif tp.startswith(OPTIC_AMACRINE_GRADED_PREFIXES):
                fam[i] = 3  # Optic_Amacrine_C_Am_Lawf (graded)
            else:
                fam[i] = 5  # Optic_Intrinsic_Spiking
            continue

        if tp.startswith(("VS", "HS", "H1", "H2", "LPT")):
            fam[i] = 7  # LPTC_VS_HS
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
        if tp.startswith(("PAM", "PPL1", "PPL2")):
            fam[i] = 10  # DAN_PAM_PPL
            continue
        if tp in ("APL", "DPM"):
            fam[i] = 11  # Graded_APL_DPM
            continue

        if sc == "descending_neuron":
            fam[i] = 16  # Descending_Neuron
            continue
        if sc == "cb_motor":
            fam[i] = 17  # Head_Motor_Neuron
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
                    fam[i] = 18  # MN_Leg_Fast (incl. FETi)
            else:
                fam[i] = 21  # MN_VNC_Other
            continue

        if sc == "vnc_intrinsic":
            fam[i] = 23 if sgn < 0.0 else 22
            continue

        if sc in ("ascending_neuron", "vnc_sensory", "sensory_ascending", "efferent_ascending"):
            fam[i] = 23  # VNC_IN_Inhibitory_AN_SN
            continue

    return fam, is_seti


def build_biophysical_vectors(
    family_id: np.ndarray,
    cell_types: np.ndarray,
    tot_syn_all: np.ndarray,
    mn_leg_id: np.ndarray,
    mn_size_s: np.ndarray,
    is_seti: np.ndarray,
) -> dict[str, np.ndarray]:
    """Expand 24-family FlyCellAtlas parameters into per-neuron float32 vectors.

    Applies:
      - Morphological conductance/capacitance scaling (`tot_syn^0.22`) across brain cells.
      - Giant Fiber (`DNp01`) specialized low-R_in fast-axon constants.
      - Giant `APL` / `DPM` arbor scaling (`3.5x`).
      - Continuous Azevedo et al. (2020 eLife) Henneman size principle across 6-leg MNs.
      - Graded non-spiking vesicular release parameters (`is_graded`, `grade_v_half`,
        `grade_k_slope`, `grade_gain`, `grade_r_rest`, `is_tonic_disinhibitor`).
    """
    n = len(family_id)
    n_fam = len(FLYCELLATLAS_FAMILIES)

    def _lut(attr: str) -> np.ndarray:
        return np.array([float(getattr(f, attr)) for f in FLYCELLATLAS_FAMILIES], dtype=np.float32)

    c_d = _lut("cm_dend_pF")[family_id].copy()
    c_s = _lut("cm_soma_pF")[family_id].copy()
    g_ld = _lut("gL_dend_nS")[family_id].copy()
    g_ls = _lut("gL_soma_nS")[family_id].copy()
    g_c = _lut("g_couple_nS")[family_id].copy()
    e_l = _lut("EL_mV")[family_id].copy()
    v_th = _lut("V_thresh_mV")[family_id].copy()
    v_rst = _lut("V_reset_mV")[family_id].copy()
    t_ref = _lut("t_ref_ms")[family_id].copy()
    gbar_a = _lut("gbar_shal_nS")[family_id].copy()
    dg_bk = _lut("dg_bk_nS")[family_id].copy()
    dg_dsk = _lut("dg_dsk_nS")[family_id].copy()
    dg_kcnq = _lut("dg_kcnq_nS")[family_id].copy()
    scale_nachr = _lut("scale_nachr")[family_id].copy()
    scale_rdl_ort = _lut("scale_rdl_ort")[family_id].copy()
    scale_glucl = _lut("scale_glucl")[family_id].copy()
    is_spiking = _lut("is_spiking")[family_id].copy()
    is_graded = _lut("is_graded")[family_id].copy()
    grade_v_half = _lut("grade_v_half_mV")[family_id].copy()
    grade_k_slope = _lut("grade_k_slope_mV")[family_id].copy()
    grade_gain = _lut("grade_gain")[family_id].copy()

    # Morphological passive scaling across brain & optic families (0..17)
    for fid in range(min(18, n_fam)):
        m = family_id == fid
        if not np.any(m):
            continue
        if fid == 11:  # Giant APL / DPM arbors
            scale = np.full(int(m.sum()), 3.5, dtype=np.float32)
        else:
            med_s = float(np.median(tot_syn_all[m])) + 50.0
            scale = np.clip(((tot_syn_all[m] + 50.0) / med_s) ** 0.22, 0.70, 1.55).astype(np.float32)
        g_ld[m] *= scale
        g_ls[m] *= scale
        g_c[m] *= scale
        c_d[m] *= scale
        c_s[m] *= scale

    # Giant Fiber (DNp01): huge 7.5 um axon -> low R_in, hyperpolarized, fast tau_m = 8 ms
    is_gf = cell_types == "DNp01"
    if np.any(is_gf):
        g_ld[is_gf] = 3.00
        g_ls[is_gf] = 2.50
        g_c[is_gf] = 7.00
        c_d[is_gf] = 24.0
        c_s[is_gf] = 20.0
        e_l[is_gf] = -64.0
        v_th[is_gf] = -46.0
        v_rst[is_gf] = -66.0
        t_ref[is_gf] = 1.5

    # Continuous Azevedo et al. (2020 eLife) Henneman size-principle law for leg MNs
    g_tonic = np.zeros(n, dtype=np.float32)
    leg_mn_idxs = np.where(mn_leg_id >= 0)[0]
    for idx in leg_mn_idxs:
        s = float(np.clip(mn_size_s[idx], 0.0, 1.0))
        g_tot = 1.4 * ((7.0 / 1.4) ** s)  # 1.4 nS (slow, 714 MOhm) -> 7.0 nS (fast, 143 MOhm)
        tau_m = 14.0 - 4.0 * s            # 14 ms (slow) -> 10 ms (fast)
        g_ld[idx] = 0.57 * g_tot
        g_ls[idx] = 0.43 * g_tot
        g_c[idx] = 1.35 * g_tot
        c_d[idx] = tau_m * g_ld[idx]
        c_s[idx] = tau_m * g_ls[idx]
        e_l[idx] = -48.5 - 19.5 * s
        v_th[idx] = -45.0
        v_rst[idx] = e_l[idx] - 4.0
        if is_seti[idx]:
            g_tonic[idx] = float(ENGINE_BIOPHYSICS_DEFAULTS["seti_g_tonic_ns"])

    # Graded release resting offset:
    # - L1 is a tonic GluCla disinhibitor (Strother 2017): releases tonically in darkness
    #   (grade_r_rest = 0.0 subtraction) so light-evoked R1-R6 histamine hyperpolarizes L1
    #   and disinhibits ON-pathway Mi1 / Tm3 / L5!
    # - All other graded cells (R1-R8, L2-L5, Mi/Tm, C/Am/Lawf, T4/T5, APL/DPM) subtract
    #   their resting sigmoid value at V_d = E_L so resting release is 0.0 in darkness/rest.
    is_l1 = (cell_types == "L1") & (is_graded > 0.5)
    sig_at_el = 1.0 / (1.0 + np.exp(-np.clip((e_l - grade_v_half) / np.maximum(grade_k_slope, 1e-3), -30.0, 30.0)))
    grade_r_rest = np.where((is_graded > 0.5) & (~is_l1), sig_at_el, 0.0).astype(np.float32)

    # Electrotonic DC transfer conductance G_eff_{d->s}
    g_eff_ds = (g_ld * g_ls + g_c * (g_ld + g_ls)) / np.maximum(g_c, 1e-6)

    return {
        "family_id": family_id.astype(np.uint8),
        "c_d": c_d,
        "c_s": c_s,
        "g_ld": g_ld,
        "g_ls": g_ls,
        "g_c": g_c,
        "e_l": e_l,
        "v_th": v_th,
        "v_rst": v_rst,
        "t_ref": t_ref,
        "gbar_a": gbar_a,
        "dg_bk": dg_bk,
        "dg_dsk": dg_dsk,
        "dg_kcnq": dg_kcnq,
        "scale_nachr": scale_nachr,
        "scale_rdl_ort": scale_rdl_ort,
        "scale_glucl": scale_glucl,
        "is_spiking": is_spiking,
        "is_graded": is_graded,
        "grade_v_half": grade_v_half,
        "grade_k_slope": grade_k_slope,
        "grade_gain": grade_gain,
        "grade_r_rest": grade_r_rest,
        "is_l1_tonic": is_l1.astype(np.uint8),
        "g_tonic": g_tonic,
        "g_eff_ds": g_eff_ds.astype(np.float32),
    }
