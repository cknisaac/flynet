"""32-Neuropeptide Wireless Volume-Transmission & Slow GPCR Matrix (`NeuropeptideGPCRMatrix`).

Models wireless volume transmission and slow `G_s / G_q / G_i / InR` receptor modulation
for **32 canonical *Drosophila melanogaster* neuropeptide systems** across all three FlyNet
connectome presets (`"lite_6k"`, `"fast_75k"`, `"full_malecns"`) in vectorized `O(32 + M)`
PyTorch on CPU and CUDA.

Biophysical & anatomical foundations:
  - Nässel & Zandawala (*Prog Neurobiol* 2019): canonical adult *Drosophila* neuropeptide
    and protein-hormone chemoconnectome, peptidergic neurosecretory cell groups, receptor
    G-protein coupling, and physiological state-switching roles.
  - Deng et al. (*Neuron* 2019): *Drosophila* chemoconnectome receptor/ligand expression map.
  - Li et al. (*Science* 2022, FlyCellAtlas): single-cell neuropeptide & GPCR profiles.
  - Janelia MaleCNS v1.0 (`cell_types`, `superclasses`, `synonyms`, `fruDsx`) + BANC v888
    (`neuropeptide_verified` -> `malecns_cell_type` homology).
  - Dense-core vesicle (DCV) burst-frequency cooperativity (Shakiryanova et al. *J Neurosci*
    2005; Wong et al. *J Neurosci* 2015): unlike small clear synaptic vesicles, peptidergic
    DCV exocytosis requires sustained high-frequency bursting (`> 8-15 Hz`) to elevate bulk
    presynaptic `[Ca2+]_i` (`tau_ca_dcv = 120 ms`) above a Ca2+ threshold and engage
    second-order Hill (`n = 2`) cooperativity, preventing spontaneous quiet-rest runaway.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

if TYPE_CHECKING:
    from flynet.core.malecns_engine import MaleCNSEngine


# ---------------------------------------------------------------------------
# 32 Canonical Drosophila melanogaster Neuropeptide Systems
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NeuropeptideSpec:
    """Biophysical specification of one *Drosophila* neuropeptide volume-transmission system."""

    peptide_id: int
    name: str
    receptor: str
    g_protein: str
    default_sign: int          # +1: net G_s/G_q excitatory/gain-boosting; -1: net G_i/G_o/InR inhibitory
    tau_decay_s: float         # Peptidase clearance time constant (2.0 s .. 60.0 s)
    tau_ca_dcv_ms: float       # Presynaptic DCV Ca2+ integrator time constant (~120 ms)
    ca_thresh_hz: float        # Burst-frequency Ca2+ threshold below which DCV release is gated off
    ca_k_half_hz: float        # Hill (n=2) half-activation excess frequency (Hz)
    k_release_s: float         # Max release rate at saturating burst (concentration units / s)
    kd_receptor: float         # GPCR half-maximal occupancy EC50 (normalized concentration)
    role: str


PEPTIDE_CATALOG_32: Final[tuple[NeuropeptideSpec, ...]] = (
    NeuropeptideSpec(
        peptide_id=0, name="sNPF", receptor="sNPF-R", g_protein="G_i/G_o",
        default_sign=1, tau_decay_s=3.5, tau_ca_dcv_ms=90.0,
        ca_thresh_hz=5.5, ca_k_half_hz=10.0, k_release_s=1.40, kd_receptor=0.35,
        role="ORN presynaptic sensitization (sparing aversive DA2/V), KC facilitation, IPC & sleep gating",
    ),
    NeuropeptideSpec(
        peptide_id=1, name="dNPF", receptor="NPFR", g_protein="G_i",
        default_sign=-1, tau_decay_s=15.0, tau_ca_dcv_ms=135.0,
        ca_thresh_hz=7.0, ca_k_half_hz=13.0, k_release_s=1.25, kd_receptor=0.35,
        role="Reward/hunger state, inhibits PPL1 aversive brake, promotes male courtship & feeding",
    ),
    NeuropeptideSpec(
        peptide_id=2, name="PDF", receptor="PDFR", g_protein="G_s",
        default_sign=1, tau_decay_s=12.0, tau_ca_dcv_ms=150.0,
        ca_thresh_hz=7.5, ca_k_half_hz=14.0, k_release_s=1.30, kd_receptor=0.35,
        role="cAMP circadian morning arousal on LNd/DN1/ExR and locomotor wakefulness",
    ),
    NeuropeptideSpec(
        peptide_id=3, name="AstA", receptor="AstA-R1/R2", g_protein="G_i",
        default_sign=-1, tau_decay_s=18.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.25, kd_receptor=0.35,
        role="Satiety & sleep promotion, inhibits PAM reward & foraging locomotion",
    ),
    NeuropeptideSpec(
        peptide_id=4, name="AstC", receptor="AstC-R1/R2", g_protein="G_i",
        default_sign=-1, tau_decay_s=16.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.20, kd_receptor=0.35,
        role="Circadian & nociceptive sensory gating",
    ),
    NeuropeptideSpec(
        peptide_id=5, name="MIP", receptor="SPR", g_protein="G_i",
        default_sign=-1, tau_decay_s=20.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.20, kd_receptor=0.35,
        role="Myoinhibitory peptide sleep stabilization & reproductive state gating",
    ),
    NeuropeptideSpec(
        peptide_id=6, name="SIFa", receptor="SIFaR", g_protein="G_q/G_i",
        default_sign=1, tau_decay_s=22.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.20, kd_receptor=0.35,
        role="Pars Intercerebralis SIFamide hub gating sleep, courtship vs feeding priority",
    ),
    NeuropeptideSpec(
        peptide_id=7, name="Tk", receptor="TkR86C/TkR99D", g_protein="G_q",
        default_sign=1, tau_decay_s=5.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.35, kd_receptor=0.35,
        role="Tachykinin male aggression pC1/P1 excitation & presynaptic ORN gain control",
    ),
    NeuropeptideSpec(
        peptide_id=8, name="DH44", receptor="DH44-R1/R2", g_protein="G_s",
        default_sign=1, tau_decay_s=30.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.15, kd_receptor=0.35,
        role="CRF-like post-ingestive nutrient sensor in PI driving gut & locomotor arousal",
    ),
    NeuropeptideSpec(
        peptide_id=9, name="DH31", receptor="DH31-R", g_protein="G_s",
        default_sign=1, tau_decay_s=25.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.20, kd_receptor=0.35,
        role="CGRP-like circadian temperature preference & morning awakening",
    ),
    NeuropeptideSpec(
        peptide_id=10, name="Crz", receptor="CrzR", g_protein="G_q",
        default_sign=1, tau_decay_s=35.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.15, kd_receptor=0.35,
        role="Corazonin stress response, metabolic mobilization & male reproductive reward",
    ),
    NeuropeptideSpec(
        peptide_id=11, name="Lk", receptor="Lkr", g_protein="G_q",
        default_sign=-1, tau_decay_s=28.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.15, kd_receptor=0.35,
        role="Leucokinin meal-size termination, post-prandial sleep & diuresis",
    ),
    NeuropeptideSpec(
        peptide_id=12, name="Ms", receptor="MsR1/R2", g_protein="G_i",
        default_sign=-1, tau_decay_s=18.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.20, kd_receptor=0.35,
        role="Myosuppressin crop, cardiac & visceral/slow motor modulation",
    ),
    NeuropeptideSpec(
        peptide_id=13, name="Proctolin", receptor="Proc-R", g_protein="G_q",
        default_sign=1, tau_decay_s=4.0, tau_ca_dcv_ms=85.0,
        ca_thresh_hz=5.0, ca_k_half_hz=9.5, k_release_s=1.40, kd_receptor=0.35,
        role="Slow leg Motor Neuron cotransmitter boosting tonic posture & slow MN gain",
    ),
    NeuropeptideSpec(
        peptide_id=14, name="CCAP", receptor="CCAP-R", g_protein="G_q",
        default_sign=1, tau_decay_s=20.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.20, kd_receptor=0.35,
        role="Crustacean cardioactive peptide motor rhythm & wing expansion",
    ),
    NeuropeptideSpec(
        peptide_id=15, name="CAPA", receptor="CapaR", g_protein="G_q",
        default_sign=1, tau_decay_s=45.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.10, kd_receptor=0.35,
        role="Visceral osmoregulation & fluid-balance neurohormone",
    ),
    NeuropeptideSpec(
        peptide_id=16, name="FMRFa", receptor="FMRFaR", g_protein="G_q",
        default_sign=1, tau_decay_s=10.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.30, kd_receptor=0.35,
        role="Startle reflex, escape & flight motor gain modulation",
    ),
    NeuropeptideSpec(
        peptide_id=17, name="DSK", receptor="CCKLR-17D1/3", g_protein="G_q/G_i",
        default_sign=-1, tau_decay_s=22.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.20, kd_receptor=0.35,
        role="Drosulfakinin (CCK-like) satiety, social aggression brake & escape modulation",
    ),
    NeuropeptideSpec(
        peptide_id=18, name="CCHa1", receptor="CCHa1-R", g_protein="G_q",
        default_sign=1, tau_decay_s=14.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.25, kd_receptor=0.35,
        role="Olfactory & circadian sensory-to-clock feedback coupling",
    ),
    NeuropeptideSpec(
        peptide_id=19, name="CCHa2", receptor="CCHa2-R", g_protein="G_q",
        default_sign=1, tau_decay_s=40.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.15, kd_receptor=0.35,
        role="Fat-body & gut nutrient signal stimulating IPC insulin release",
    ),
    NeuropeptideSpec(
        peptide_id=20, name="CNMa", receptor="CNMaR", g_protein="G_s",
        default_sign=1, tau_decay_s=16.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.20, kd_receptor=0.35,
        role="Essential amino-acid hunger sensor & wakefulness promotion (G_s; Kim et al. Nature 2021)",
    ),
    NeuropeptideSpec(
        peptide_id=21, name="NTL", receptor="NTLR", g_protein="G_q",
        default_sign=1, tau_decay_s=15.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.25, kd_receptor=0.35,
        role="Natalisin male courtship drive & sexual activity",
    ),
    NeuropeptideSpec(
        peptide_id=22, name="Orcokinin", receptor="orphan (Orcokinin-R candidate)", g_protein="G_s/G_q",
        default_sign=1, tau_decay_s=20.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.20, kd_receptor=0.35,
        role="Circadian & state-dependent locomotor arousal",
    ),
    NeuropeptideSpec(
        peptide_id=23, name="ITP", receptor="Gyc76C", g_protein="rGC_cGMP",
        default_sign=-1, tau_decay_s=35.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.15, kd_receptor=0.35,
        role="Ion transport peptide (Gyc76C receptor guanylyl cyclase; Gera 2024) antidiuretic thirst gating & evening clock output",
    ),
    NeuropeptideSpec(
        peptide_id=24, name="Burs", receptor="rk", g_protein="G_s",
        default_sign=1, tau_decay_s=55.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.10, kd_receptor=0.35,
        role="Bursicon (rickets G_s) cuticular & neuromuscular maturation tone",
    ),
    NeuropeptideSpec(
        peptide_id=25, name="ETH", receptor="ETHR", g_protein="G_q",
        default_sign=1, tau_decay_s=50.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.10, kd_receptor=0.35,
        role="Ecdysis-triggering hormone behavioral sequence orchestration",
    ),
    NeuropeptideSpec(
        peptide_id=26, name="amn", receptor="orphan (cAMP/rut-coupled)", g_protein="G_s",
        default_sign=1, tau_decay_s=6.0, tau_ca_dcv_ms=95.0,
        ca_thresh_hz=4.5, ca_k_half_hz=9.0, k_release_s=1.40, kd_receptor=0.35,
        role="amnesiac DPM G_s cAMP Mushroom Body memory consolidation (receptor orphan in Drosophila)",
    ),
    NeuropeptideSpec(
        peptide_id=27, name="dILP2", receptor="InR", g_protein="RTK_InR",
        default_sign=-1, tau_decay_s=50.0, tau_ca_dcv_ms=190.0,
        ca_thresh_hz=9.0, ca_k_half_hz=16.0, k_release_s=1.10, kd_receptor=0.35,
        role="Insulin-like peptide 2 satiety gating on ORNs, SEZ & DANs",
    ),
    NeuropeptideSpec(
        peptide_id=28, name="dILP3", receptor="InR", g_protein="RTK_InR",
        default_sign=-1, tau_decay_s=45.0, tau_ca_dcv_ms=190.0,
        ca_thresh_hz=9.0, ca_k_half_hz=16.0, k_release_s=1.10, kd_receptor=0.35,
        role="Insulin-like peptide 3 glycemic/osmosensory satiety gating on ORNs, SEZ & DANs",
    ),
    NeuropeptideSpec(
        peptide_id=29, name="dILP5", receptor="InR", g_protein="RTK_InR",
        default_sign=-1, tau_decay_s=60.0, tau_ca_dcv_ms=200.0,
        ca_thresh_hz=9.5, ca_k_half_hz=17.0, k_release_s=1.10, kd_receptor=0.35,
        role="Insulin-like peptide 5 chronic nutritional satiety gating on ORNs, SEZ & DANs",
    ),
    NeuropeptideSpec(
        peptide_id=30, name="AKH", receptor="AkhR", g_protein="G_q",
        default_sign=1, tau_decay_s=40.0, tau_ca_dcv_ms=180.0,
        ca_thresh_hz=8.5, ca_k_half_hz=15.5, k_release_s=1.15, kd_receptor=0.35,
        role="Adipokinetic hormone starvation hyperactivity & foraging locomotion boost",
    ),
    NeuropeptideSpec(
        peptide_id=31, name="CAP2b_PK", receptor="PK2-R", g_protein="G_q",
        default_sign=1, tau_decay_s=12.0, tau_ca_dcv_ms=120.0,
        ca_thresh_hz=6.5, ca_k_half_hz=12.0, k_release_s=1.25, kd_receptor=0.35,
        role="Pyrokinin / SEZ Hugin (legacy key CAP2b_PK; true CAP2b aliases to CAPA) gating feeding suppression vs locomotor drive",
    ),
)

assert len(PEPTIDE_CATALOG_32) == 32

NUM_NEUROPEPTIDES: Final[int] = len(PEPTIDE_CATALOG_32)
PEPTIDE_NAMES_32: Final[tuple[str, ...]] = tuple(p.name for p in PEPTIDE_CATALOG_32)
PEPTIDE_NAME_TO_ID: Final[dict[str, int]] = {p.name: p.peptide_id for p in PEPTIDE_CATALOG_32}

# Case-insensitive aliases for `infuse_peptide` / query ergonomics
_PEPTIDE_ALIASES: Final[dict[str, str]] = {
    **{p.name.lower(): p.name for p in PEPTIDE_CATALOG_32},
    "npf": "dNPF",
    "proc": "Proctolin",
    "tachykinin": "Tk",
    "natalisin": "NTL",
    "cap2b": "CAPA",
    "cap2b_1": "CAPA",
    "cap2b_2": "CAPA",
    "hugin": "CAP2b_PK",
    "hug": "CAP2b_PK",
    "pk": "CAP2b_PK",
    "pyrokinin": "CAP2b_PK",
    "ilp2": "dILP2",
    "ilp3": "dILP3",
    "ilp5": "dILP5",
    "amnesiac": "amn",
    "bursicon": "Burs",
    "corazonin": "Crz",
    "leucokinin": "Lk",
    "myosuppressin": "Ms",
    "drosulfakinin": "DSK",
}

NEUROPEPTIDE_DEFAULTS: Final[dict[str, float]] = {
    "c_max": 5.0,
    "hill_n": 2.0,
    "graded_rate_scale_hz": 260.0,   # Maps graded release (~0.10-0.15) to 26-39 Hz equivalent
    "g_exc_gain_rel": 0.25,          # Single-peptide G_s/G_q excitatory gain (fraction of g_ld)
    "g_inh_gain_rel": 0.50,          # Single-peptide G_i/G_o shunting gain (fraction of g_ld)
    "g_girk_gain_rel": 0.38,         # Single-peptide G_i/G_o somatic GIRK K+ gain (fraction of g_ls)
    "g_exc_sat_rel": 0.24,           # Smooth tanh ceiling on total peptidergic G_s/G_q conductance / g_ld
    "g_inh_sat_rel": 0.65,           # Smooth tanh ceiling on total peptidergic G_i/G_o conductance / g_ld
    "g_girk_sat_rel": 0.50,          # Smooth tanh ceiling on total peptidergic GIRK K+ conductance / g_ls
    "active_eps": 1e-6,              # Fast-path zero-modulation skip threshold
    "max_src_per_peptide": 256,      # Compact cap per peptide keeping O(32 + M_src) ultra-fast
}


# ---------------------------------------------------------------------------
# Curated BANC v888 + MaleCNS v1.0 Verified Peptidergic Cell-Type Homology
# ---------------------------------------------------------------------------
# Maps canonical peptide name -> BANC `neuropeptide_verified` tokens
_BANC_TOKEN_MAP: Final[dict[str, tuple[str, ...]]] = {
    "sNPF": ("sNPF",),
    "dNPF": ("dNPF", "NPF"),
    "PDF": ("Pdf",),
    "AstA": ("AstA",),
    "AstC": ("AstC",),
    "MIP": ("Mip",),
    "SIFa": ("SIFa",),
    "Tk": ("Tk", "tachykinin"),
    "DH44": ("Dh44",),
    "DH31": ("Dh31",),
    "Crz": ("Crz",),
    "Lk": ("Lk",),
    "Ms": ("Ms",),
    "Proctolin": ("Proc",),
    "CCAP": ("CCAP",),
    "CAPA": ("Capa",),
    "FMRFa": ("FMRFa",),
    "DSK": ("Dsk",),
    "CCHa1": ("CCHa1",),
    "CCHa2": (),
    "CNMa": ("CNMa",),
    "NTL": ("Natalisin",),
    "Orcokinin": ("Orcokinin",),
    "ITP": ("ITP",),
    "Burs": (),
    "ETH": (),
    "amn": ("amn",),
    "dILP2": ("Ilp2",),
    "dILP3": ("Ilp3",),
    "dILP5": ("Ilp5",),
    "AKH": (),
    "CAP2b_PK": ("Hug", "Hugin"),
}

# Built-in curated exact cell-type anchors (from BANC v888 + MaleCNS v1.0) so
# mapping works identically even if `banc_888_meta.feather` is not present on disk.
_PRIMARY_SRC_TYPES: Final[dict[str, tuple[str, ...]]] = {
    "sNPF": ("DA2_lPN", "FR1", "CRZ01", "CRZ02", "s-LNv", "Acc. ti flexor MN", "KCab-c", "KCab-m", "KCg-m", "KCg-d"),
    "dNPF": ("DNp29", "NPFL1-I", "LNd_b", "LNd_c", "hDeltaK"),
    "PDF": ("s-LNv", "s-LNv_b", "l-LNv", "BM_InOm"),
    "AstA": ("AstA1", "LPN_a", "hDeltaA", "hDeltaI", "hDeltaJ", "hDeltaK", "SMP001", "SMP202", "SMP540"),
    "AstC": ("DN1pA", "LPN_a", "FB4L", "FB6A", "FB6A_a", "FB6A_b", "DNg26", "DNp27", "hDeltaK"),
    "MIP": ("PFNp_a", "PFNp_b", "PFNp_c", "PFNp_d", "PFNp_e", "PFNm_a", "PFNm_b", "PFGs", "DNg30", "FB2E", "FB2I_a", "FB2I_b"),
    "SIFa": ("DNc01", "DNc02", "EL", "FB4L", "PFL2", "hDeltaE"),
    "Tk": ("CRE021", "hDeltaD", "hDeltaE", "hDeltaF", "hDeltaG", "hDeltaH", "FB4O", "FB4P_b", "FB4Q_a", "FB4R", "AVLP727m"),
    "DH44": ("DH44",),
    "DH31": ("DNES2", "DNES3", "DN1pA", "DN1pB", "ER5", "ER4m", "FB4A_a", "FB4A_b", "vDeltaD", "vDeltaE"),
    "Crz": ("CRZ", "CRZ01", "CRZ02", "SLP444"),
    "Lk": ("LK", "DNg70", "SLP304b", "ENXXX226", "MNad03", "MNad07", "MNad20"),
    "Ms": ("DMS", "DNp32", "FB4Z", "FB4Z_a", "FB5R", "FB5U"),
    "Proctolin": ("Delta7", "FB8B", "FB8C", "FB6M", "FB2B_a", "FB2B_b", "FB4K"),
    "CCAP": ("DNg80", "DNpe048", "PRW068", "CB0153", "CB2748"),
    "CAPA": ("CAPA", "CAPA_a", "CAPA_b", "SLP374", "ENXXX012"),
    "FMRFa": ("FMRFa_Tv", "DNg22", "LHPV6q1", "aMe13", "PEN_a(PEN1)", "PEN_b(PEN2)"),
    "DSK": ("DSKMP3", "DNp30", "DNp62"),
    "CCHa1": ("DN1a",),
    "CCHa2": ("PI3",),
    "CNMa": ("DN1pA", "DN1pB"),
    "NTL": ("AVLP594", "DNg30"),
    "Orcokinin": ("DNp27",),
    "ITP": ("ITP", "5thsLNv_LNd6", "LNd_b"),
    "Burs": ("DNg80", "DNpe048", "PRW068"),
    "ETH": (),  # Peripheral tracheal Inka cells, not CNS CAPA/LK neurons
    "amn": ("DPM",),
    "dILP2": ("IPC",),
    "dILP3": ("IPC", "ISN"),
    "dILP5": ("IPC",),
    "AKH": ("DNES1",),
    "CAP2b_PK": ("Hugin-RG", "DNg26", "CB0878", "CB1024", "CB2748", "SMP741"),
}

# Module-level caches so multi-instance creation has ~0 ms I/O overhead
_BANC_CACHE: dict[str, dict[str, set[str]]] = {}
_FRUDSX_CACHE: dict[str, set[int]] = {}


def _discover_banc_feather(data_dir: Path | None = None) -> Path | None:
    """Locate `banc_888_meta.feather` relative to the repository or data directory."""
    candidates: list[Path] = []
    if data_dir is not None:
        candidates.extend([data_dir / "banc_888_meta.feather", data_dir.parent / "banc_888_meta.feather"])
    repo_data = Path(__file__).resolve().parents[3] / "data"
    candidates.append(repo_data / "banc_888_meta.feather")
    for p in candidates:
        if p.exists():
            return p
    return None


def _discover_malecns_annotations(data_dir: Path | None = None) -> Path | None:
    """Locate MaleCNS v1.0 `body-annotations` feather for optional `fruDsx` enrichment."""
    fname = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    candidates: list[Path] = []
    if data_dir is not None:
        candidates.extend([data_dir / fname, data_dir / "malecns_v1" / fname])
    repo_data = Path(__file__).resolve().parents[3] / "data" / "malecns_v1"
    candidates.append(repo_data / fname)
    for p in candidates:
        if p.exists():
            return p
    return None


def _load_banc_neuropeptide_types(banc_path: Path | None) -> dict[str, set[str]]:
    """Read `neuropeptide_verified -> cell_type` homology table from BANC (cached)."""
    if banc_path is None or not banc_path.exists():
        return {}
    key = str(banc_path.resolve())
    if key in _BANC_CACHE:
        return _BANC_CACHE[key]
    try:
        import pyarrow.feather as ft

        tbl = ft.read_table(
            banc_path,
            columns=["neuropeptide_verified", "malecns_cell_type", "cell_type"],
        )
        npv_col = tbl.column("neuropeptide_verified").to_pylist()
        mc_col = tbl.column("malecns_cell_type").to_pylist()
        ct_col = tbl.column("cell_type").to_pylist()
        tok_to_types: dict[str, set[str]] = {}
        for npv, mc, ct in zip(npv_col, mc_col, ct_col):
            if npv is None:
                continue
            toks = [t.strip() for t in str(npv).split(",") if t.strip()]
            names: list[str] = []
            for raw in (mc, ct):
                if raw is None:
                    continue
                for part in str(raw).split(","):
                    p = part.strip()
                    if p.startswith("auto:"):
                        p = p[5:].strip()
                    if p:
                        names.append(p)
            if not names:
                continue
            for tk in toks:
                tok_to_types.setdefault(tk, set()).update(names)
        _BANC_CACHE[key] = tok_to_types
        return tok_to_types
    except Exception:
        _BANC_CACHE[key] = {}
        return {}


def _load_frudsx_body_ids(ann_path: Path | None) -> set[int]:
    """Read MaleCNS v1.0 `fruDsx`-positive `bodyId` set (cached)."""
    if ann_path is None or not ann_path.exists():
        return set()
    key = str(ann_path.resolve())
    if key in _FRUDSX_CACHE:
        return _FRUDSX_CACHE[key]
    try:
        import pyarrow.feather as ft

        tbl = ft.read_table(ann_path, columns=["bodyId", "fruDsx"])
        bids = tbl.column("bodyId").to_pylist()
        fvals = tbl.column("fruDsx").to_pylist()
        pos = {
            int(b)
            for b, f in zip(bids, fvals)
            if f is not None and str(f) in ("fru_high", "dsx_high", "coexpress_high")
        }
        _FRUDSX_CACHE[key] = pos
        return pos
    except Exception:
        _FRUDSX_CACHE[key] = set()
        return set()


# ---------------------------------------------------------------------------
# Helpers for Deterministic Subset Selection & Canonical Group Discovery
# ---------------------------------------------------------------------------
_PC1_RE: Final[re.Pattern[str]] = re.compile(r"^(?:pC1|P1[_a-z0-9])", re.IGNORECASE)
_DFB_RE: Final[re.Pattern[str]] = re.compile(r"^(?:FB[678]|ExR1\b|ER5\b)", re.IGNORECASE)
_CLOCK_LND_DN1_RE: Final[re.Pattern[str]] = re.compile(r"^(?:LNd|DN1|LPN_|5thsLNv|s-LNv|l-LNv)", re.IGNORECASE)
_ALPN_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[A-Z]{1,2}\d?[a-z]?_(?:ad|l|v|lv|il)PN|M_(?:ad|l|l2|v|lv|il|im|sm|sp|v2)PN|VP\d?[a-z\d]*_(?:ad|l|v|lv|il)PN)",
    re.IGNORECASE,
)


def _stride_cap(idx: np.ndarray, max_n: int) -> np.ndarray:
    """Deterministically cap an int64 index array to at most `max_n` evenly spaced elements."""
    if len(idx) <= max_n or max_n <= 0:
        return idx
    sel = np.linspace(0, len(idx) - 1, num=max_n, dtype=np.int64)
    return idx[sel]


def _slice_Deterministic(idx: np.ndarray, start_frac: float, end_frac: float, max_n: int = 32) -> np.ndarray:
    """Select a deterministic slice of `idx` for homologous fallback on `lite_6k`."""
    if len(idx) == 0:
        return np.zeros(0, dtype=np.int64)
    lo = int(math.floor(start_frac * len(idx)))
    hi = max(lo + 1, int(math.ceil(end_frac * len(idx))))
    hi = min(hi, len(idx))
    sub = idx[lo:hi]
    return _stride_cap(sub, max_n)


# ---------------------------------------------------------------------------
# NeuropeptideGPCRMatrix
# ---------------------------------------------------------------------------
class NeuropeptideGPCRMatrix:
    """Vectorized 32-neuropeptide volume-transmission & slow GPCR modulation matrix.

    Hooks onto any live :class:`~flynet.core.malecns_engine.MaleCNSEngine` (`"lite_6k"`,
    `"fast_75k"`, or `"full_malecns"`) on CPU or CUDA:

    1. Tracks presynaptic dense-core vesicle (DCV) `[Ca2+]_i` (`tau_ca_dcv = 120 ms`)
       per releasing source neuron across spiking and graded (`DPM -> amn`) cells.
    2. Applies burst-frequency Hill (`n = 2`) threshold cooperativity so isolated single
       spikes and quiet-rest background firing produce near-zero DCV release while
       sustained `25-40 Hz` bursts robustly release neuropeptides.
    3. Integrates the 32 extracellular peptide concentration pools `C_pep` (`tau_decay =
       2.0 s .. 60.0 s`) every `update_interval_ms` (default `5 ms`), computes Hill GPCR
       occupancies `R_occ = C_pep / (K_d + C_pep)`, projects through a compact low-rank
       `(M_tgt, 32)` signed receptor weight matrix, and applies net `G_s/G_q` (`g_exc_nS`)
       and `G_i/G_o` (`g_inh_nS` + GIRK K+ current) modulation into `engine`.
    4. Supports virtual pharmacology (`infuse_peptide(name, concentration)`) and exact
       `0.0`-drift pickle-free serialization (`state_dict()` / `load_state_dict()`).
    """

    def __init__(
        self,
        engine: MaleCNSEngine,
        dt_ms: float = 1.0,
        update_interval_ms: int = 5,
        *,
        sex: str = "male",
        params: dict[str, float] | None = None,
        use_banc_homology: bool = True,
        use_frudsx_annotations: bool = True,
    ) -> None:
        if dt_ms <= 0.0:
            raise ValueError(f"dt_ms must be positive, got {dt_ms}")
        if int(update_interval_ms) < 1:
            raise ValueError(f"update_interval_ms must be >= 1, got {update_interval_ms}")
        if sex not in ("male", "female"):
            raise ValueError(f"sex must be 'male' or 'female', got {sex!r}")

        self.sex: str = str(sex)
        self.engine = engine
        self.device = engine.device
        self.num_neurons = int(engine.num_neurons)
        self.dt_ms = float(dt_ms)
        self.update_interval_ms = int(update_interval_ms)
        self.params: dict[str, float] = dict(NEUROPEPTIDE_DEFAULTS)
        if params:
            self.params.update(params)

        self.catalog: tuple[NeuropeptideSpec, ...] = PEPTIDE_CATALOG_32
        self.peptide_names: tuple[str, ...] = PEPTIDE_NAMES_32

        # 1. Resolve anatomical releasing sources & receptor-expressing targets
        self.src_indices: dict[str, np.ndarray] = {}
        self.tgt_indices: dict[str, np.ndarray] = {}
        self.tgt_signs: dict[str, np.ndarray] = {}
        self._build_connectome_mappings(
            use_banc_homology=use_banc_homology,
            use_frudsx_annotations=use_frudsx_annotations,
        )

        # 2. Build compact vectorized source-DCV & low-rank (M_tgt, 32) GPCR tensors
        self._build_vectorized_operators()

        # 3. Allocate state buffers & reset to clean quiet-rest equilibrium
        self._alloc_state_buffers()
        self.reset_state()

    # -----------------------------------------------------------------------
    # Connectome Source & Receptor-Target Discovery (MaleCNS v1.0 + BANC)
    # -----------------------------------------------------------------------
    def _build_connectome_mappings(
        self,
        *,
        use_banc_homology: bool,
        use_frudsx_annotations: bool,
    ) -> None:
        eng = self.engine
        n = self.num_neurons
        t = eng.tables_np
        cts = eng.cell_types
        fws = eng._flywire_types
        mts = eng._manc_types
        syns = eng._synonyms
        scs = eng.superclasses

        # Exact type-string lookup (case-sensitive + case-insensitive)
        type_to_idx: dict[str, list[int]] = {}
        type_low_to_idx: dict[str, list[int]] = {}
        for i in range(n):
            for s in (cts[i], fws[i], mts[i]):
                if s:
                    type_to_idx.setdefault(s, []).append(i)
                    type_low_to_idx.setdefault(s.lower(), []).append(i)

        def _match_types(names: set[str] | tuple[str, ...]) -> np.ndarray:
            out: list[int] = []
            for nm in names:
                if nm in type_to_idx:
                    out.extend(type_to_idx[nm])
                elif nm.lower() in type_low_to_idx:
                    out.extend(type_low_to_idx[nm.lower()])
            return np.unique(np.asarray(out, dtype=np.int64)) if out else np.zeros(0, dtype=np.int64)

        def _grp(key: str) -> np.ndarray:
            arr = eng.resolve_indices(key)
            return arr.astype(np.int64, copy=False) if len(arr) > 0 else np.zeros(0, dtype=np.int64)

        # Optional BANC v888 verified neuropeptide homology & MaleCNS fruDsx sets
        banc_map = _load_banc_neuropeptide_types(_discover_banc_feather()) if use_banc_homology else {}
        frudsx_bids = _load_frudsx_body_ids(_discover_malecns_annotations()) if use_frudsx_annotations else set()

        # Precompute canonical functional populations present across presets
        idx_orn = _grp("ORN")
        idx_kc = _grp("KC")
        idx_mbon = _grp("MBON")
        idx_dan = _grp("DAN")
        idx_pam = _grp("PAM")
        idx_ppl1 = _grp("PPL1")
        idx_ppl101 = np.array(
            [i for i in range(n) if cts[i] == "PPL101" or fws[i] == "PPL101"],
            dtype=np.int64,
        )
        if len(idx_ppl101) == 0 and len(idx_ppl1) > 0:
            idx_ppl101 = idx_ppl1[:2]
        idx_dan_non_ppl101 = (
            np.setdiff1d(idx_dan, idx_ppl101, assume_unique=True)
            if len(idx_ppl101) > 0
            else idx_dan
        )
        idx_dpm = _grp("DPM")
        idx_epg = _grp("EPG")
        idx_delta7 = _grp("Delta7")
        idx_pen = _grp("PEN")
        idx_pfl = _grp("PFL")
        idx_exr = _grp("ExR")
        idx_sez = _grp("SEZ")
        idx_ens = _grp("ENS")
        idx_grn_sweet = _grp("GRN_sweet")
        idx_grn_bitter = _grp("GRN_bitter")
        idx_grn_water = _grp("GRN_water")
        idx_noci = _grp("nociceptor")
        idx_vp = _grp("VP")
        idx_vpn = _grp("VPN")
        idx_dn_fwd = _grp("DN_forward")
        idx_dn_turn = np.unique(np.concatenate([_grp("DN_turn_L"), _grp("DN_turn_R")]))
        idx_dn_esc = _grp("DN_escape")
        idx_dn_halt = _grp("DN_halt")
        idx_dn_groom = _grp("DN_groom")
        idx_dn_wing = np.unique(np.concatenate([_grp("DN_wing_L"), _grp("DN_wing_R")]))
        idx_gf_ttm = np.unique(np.concatenate([_grp("DNp01_GF"), _grp("TTMn"), _grp("PSI")]))
        idx_mn_per = _grp("MN_PER")
        idx_mn_cib = np.unique(
            np.concatenate(
                [
                    t["idx_MN_CIB"].astype(np.int64) if "idx_MN_CIB" in t and len(t["idx_MN_CIB"]) > 0 else np.zeros(0, dtype=np.int64),
                    np.array([i for i, ct in enumerate(cts) if ct.startswith(("MN11", "MN12"))], dtype=np.int64),
                ]
            )
        )
        idx_fdg = np.array([i for i, ct in enumerate(cts) if ct == "GNG588" or fws[i] == "GNG588"], dtype=np.int64)
        idx_mn_6leg = _grp("MN_6leg")

        mn_leg = t["mn_leg_id"]
        mn_tier = t["mn_tier_id"]
        idx_mn_slow = np.where((mn_leg >= 0) & (mn_tier == 0))[0].astype(np.int64)
        idx_mn_inter = np.where((mn_leg >= 0) & (mn_tier == 1))[0].astype(np.int64)

        idx_pc1 = np.array([i for i, ct in enumerate(cts) if _PC1_RE.match(ct)], dtype=np.int64)
        idx_pc1a = np.array(
            [i for i, ct in enumerate(cts) if ct.startswith(("pC1a", "pC1b", "P1a"))],
            dtype=np.int64,
        )
        if len(idx_pc1a) == 0:
            idx_pc1a = idx_pc1
        idx_lc10 = np.array([i for i, ct in enumerate(cts) if ct.startswith("LC10")], dtype=np.int64)
        idx_orn_snpf = np.array([i for i in idx_orn if cts[int(i)] not in ("ORN_DA2", "ORN_V")], dtype=np.int64)
        idx_orn_da1 = np.array([i for i in idx_orn if cts[int(i)] == "ORN_DA1"], dtype=np.int64)
        idx_pip10 = np.unique(
            np.concatenate(
                [
                    _grp("pIP10"),
                    np.array([i for i, ct in enumerate(cts) if ct.startswith("pIP10")], dtype=np.int64),
                ]
            )
        )
        pip10_set = set(int(x) for x in idx_pip10)
        idx_court_song = np.unique(
            np.concatenate(
                [
                    idx_pip10,
                    _grp("vPR6"),
                    _grp("dPR1"),
                    _grp("TN1"),
                    np.array(
                        [i for i, ct in enumerate(cts) if ct.startswith(("pIP10", "vPR6", "dPR1", "TN1"))],
                        dtype=np.int64,
                    ),
                ]
            )
        )
        idx_dpr1_sine = np.array([int(x) for x in idx_court_song if int(x) not in pip10_set], dtype=np.int64)
        if len(idx_dpr1_sine) == 0:
            idx_dpr1_sine = idx_dn_wing
        self._pc1_idx_t = torch.from_numpy(idx_pc1).to(device=self.device, dtype=torch.long)
        self._pc1a_idx_t = torch.from_numpy(idx_pc1a).to(device=self.device, dtype=torch.long)
        self._lc10_idx_t = torch.from_numpy(idx_lc10).to(device=self.device, dtype=torch.long)
        self._orn_da1_idx_t = torch.from_numpy(idx_orn_da1).to(device=self.device, dtype=torch.long)
        self._pip10_idx_t = torch.from_numpy(idx_pip10).to(device=self.device, dtype=torch.long)
        self._dpr1_sine_idx_t = torch.from_numpy(idx_dpr1_sine).to(device=self.device, dtype=torch.long)
        self._court_song_idx_t = torch.from_numpy(idx_court_song).to(device=self.device, dtype=torch.long)
        idx_dfb = np.array([i for i, ct in enumerate(cts) if _DFB_RE.match(ct)], dtype=np.int64)
        idx_clock = np.array([i for i, ct in enumerate(cts) if _CLOCK_LND_DN1_RE.match(ct)], dtype=np.int64)
        idx_alpn = np.array([i for i, ct in enumerate(cts) if _ALPN_RE.match(ct)], dtype=np.int64)
        idx_ipc = _match_types(("IPC",))
        idx_cb_endo = np.array([i for i, sc in enumerate(scs) if sc == "cb_endocrine"], dtype=np.int64)
        idx_vnc_endo = np.array([i for i, sc in enumerate(scs) if sc == "vnc_endocrine"], dtype=np.int64)
        idx_vnc_eff = np.array([i for i, sc in enumerate(scs) if sc == "vnc_efferent"], dtype=np.int64)

        # fruDsx-positive sexually dimorphic cluster (intersected with MaleCNS bodyIds)
        if frudsx_bids:
            idx_frudsx = np.array(
                [i for i, b in enumerate(eng.body_ids) if int(b) in frudsx_bids],
                dtype=np.int64,
            )
        else:
            idx_frudsx = idx_pc1

        # Synonym-matched DH31 / endocrine helpers
        idx_dh31_syn = np.array(
            [i for i, sy in enumerate(syns) if "dh31" in sy.lower()],
            dtype=np.int64,
        )

        # Sleep-circuit targets (dFB / ExR1 / ER5 on fast_75k+, homologous ExR on lite_6k)
        idx_sleep_hub = np.unique(np.concatenate([idx_dfb, idx_exr])) if len(idx_dfb) > 0 else idx_exr
        # Clock arousal targets (LNd / DN1 / ExR on fast_75k+, ExR + EPG clock output on lite_6k)
        idx_clock_arousal = np.unique(np.concatenate([idx_clock, idx_exr])) if len(idx_clock) > 0 else idx_exr
        # IPC targets (IPC on fast_75k+, SEZ/ENS neurosecretory proxy on lite_6k)
        idx_ipc_or_sez = idx_ipc if len(idx_ipc) > 0 else (idx_ens if len(idx_ens) > 0 else idx_sez)

        # Homologous neuroendocrine fallback sources when primary types are absent
        endo_all = np.unique(np.concatenate([idx_cb_endo, idx_vnc_endo, idx_ens]))
        fallback_sources: dict[str, np.ndarray] = {
            "sNPF": _slice_Deterministic(idx_kc, 0.0, 0.15, 64),
            "dNPF": _slice_Deterministic(idx_pam, 0.0, 0.12, 24),
            "PDF": idx_clock if len(idx_clock) > 0 else idx_exr,
            "AstA": np.unique(np.concatenate([idx_dn_halt, _slice_Deterministic(endo_all, 0.0, 0.15, 16)])),
            "AstC": idx_clock if len(idx_clock) > 0 else _slice_Deterministic(endo_all, 0.15, 0.30, 16),
            "MIP": _slice_Deterministic(endo_all, 0.0, 0.25, 16),
            "SIFa": _slice_Deterministic(endo_all, 0.25, 0.50, 16),
            "Tk": _slice_Deterministic(idx_pc1 if len(idx_pc1) > 0 else idx_frudsx, 0.0, 0.25, 24),
            "DH44": idx_cb_endo if len(idx_cb_endo) > 0 else idx_ens,
            "DH31": idx_clock if len(idx_clock) > 0 else _slice_Deterministic(idx_vp, 0.0, 0.25, 16),
            "Crz": idx_cb_endo if len(idx_cb_endo) > 0 else _slice_Deterministic(idx_pc1, 0.25, 0.45, 20),
            "Lk": idx_cb_endo if len(idx_cb_endo) > 0 else idx_ens,
            "Ms": idx_ens if len(idx_ens) > 0 else _slice_Deterministic(endo_all, 0.50, 0.70, 16),
            "Proctolin": np.unique(np.concatenate([idx_delta7, _slice_Deterministic(idx_mn_slow, 0.0, 0.25, 32)])),
            "CCAP": _slice_Deterministic(idx_dn_wing, 0.0, 0.50, 16),
            "CAPA": idx_vnc_endo if len(idx_vnc_endo) > 0 else _slice_Deterministic(endo_all, 0.70, 0.85, 16),
            "FMRFa": np.unique(np.concatenate([idx_dn_esc, idx_vnc_endo])),
            "DSK": _slice_Deterministic(endo_all, 0.30, 0.50, 16),
            "CCHa1": idx_clock if len(idx_clock) > 0 else _slice_Deterministic(endo_all, 0.10, 0.25, 16),
            "CCHa2": _slice_Deterministic(idx_cb_endo if len(idx_cb_endo) > 0 else idx_sez, 0.50, 0.65, 16),
            "CNMa": idx_clock if len(idx_clock) > 0 else _slice_Deterministic(endo_all, 0.65, 0.80, 16),
            "NTL": _slice_Deterministic(idx_pc1 if len(idx_pc1) > 0 else idx_frudsx, 0.45, 0.70, 20),
            "Orcokinin": _slice_Deterministic(idx_dn_fwd, 0.0, 1.0, 16),
            "ITP": idx_clock if len(idx_clock) > 0 else _slice_Deterministic(endo_all, 0.80, 1.0, 16),
            "Burs": np.unique(np.concatenate([idx_vnc_eff, _slice_Deterministic(idx_mn_inter, 0.0, 0.25, 16)])),
            "ETH": np.unique(np.concatenate([idx_vnc_endo, idx_dn_groom])),
            "amn": idx_dpm if len(idx_dpm) > 0 else _slice_Deterministic(idx_kc, 0.50, 0.60, 16),
            "dILP2": idx_cb_endo if len(idx_cb_endo) > 0 else _slice_Deterministic(idx_sez, 0.30, 0.50, 16),
            "dILP3": idx_cb_endo if len(idx_cb_endo) > 0 else _slice_Deterministic(idx_sez, 0.50, 0.70, 16),
            "dILP5": idx_cb_endo if len(idx_cb_endo) > 0 else _slice_Deterministic(idx_sez, 0.70, 0.90, 16),
            "AKH": np.unique(np.concatenate([idx_ens, _slice_Deterministic(idx_cb_endo, 0.0, 0.30, 16)])),
            "CAP2b_PK": _slice_Deterministic(idx_cb_endo if len(idx_cb_endo) > 0 else idx_sez, 0.0, 0.35, 16),
        }

        max_src = int(self.params["max_src_per_peptide"])

        # Resolve source indices for every one of the 32 peptides
        for spec in self.catalog:
            pname = spec.name
            cand_types: set[str] = set(_PRIMARY_SRC_TYPES.get(pname, ()))
            for tok in _BANC_TOKEN_MAP.get(pname, ()):
                cand_types.update(banc_map.get(tok, ()))
            parts: list[np.ndarray] = []
            matched = _match_types(cand_types)
            if len(matched) > 0:
                parts.append(matched)
            # Special biological enrichments
            if pname == "Proctolin" and len(idx_mn_slow) > 0:
                parts.append(_stride_cap(idx_mn_slow, 48))
            elif pname == "DH31" and len(idx_dh31_syn) > 0:
                parts.append(idx_dh31_syn)
            elif pname == "AKH" and len(idx_ens) > 0:
                parts.append(idx_ens)
            elif pname == "Burs" and len(idx_vnc_eff) > 0:
                parts.append(_stride_cap(idx_vnc_eff, 32))
            elif pname == "ETH" and len(idx_vnc_endo) > 0:
                parts.append(idx_vnc_endo)

            src = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
            if len(src) == 0:
                src = fallback_sources.get(pname, np.zeros(0, dtype=np.int64))
            if len(src) == 0:
                # Ultimate deterministic non-empty safety fallback
                src = np.array([spec.peptide_id % n], dtype=np.int64)
            self.src_indices[pname] = _stride_cap(src.astype(np.int64, copy=False), max_src)

        # Resolve receptor-expressing target populations & physiological signed weights
        # Each entry is a list of `(index_array, signed_weight)` where:
        #   signed_weight > 0 -> G_s/G_q depolarizing/gain-boosting (`g_exc_nS`)
        #   signed_weight < 0 -> G_i/G_o/InR GIRK K+ & shunting hyperpolarizing (`g_inh_nS` + GIRK)
        pc1_or_fru = idx_pc1 if len(idx_pc1) > 0 else _stride_cap(idx_frudsx, 128)
        alpn_or_orn = idx_alpn if len(idx_alpn) > 0 else idx_orn
        court_song_set = set(int(x) for x in idx_court_song)
        # Male aggression pathway (Asahina et al. Cell 2014): strictly male P1a / Tk / aIPg_m (AIP),
        # excluding female-only/shared non-_m aIPg and pC1d/pC1e (kept exclusively in sex="female" overlay).
        def _is_female_agg_only(idx_i: int) -> bool:
            ct_i = cts[idx_i]
            return (
                (ct_i.startswith("aIPg") and not ct_i.startswith("aIPg_m"))
                or ct_i.startswith(("pC1d", "pC1e"))
                or ct_i == "pC1_13a"
            )

        idx_tk_male = np.array(
            [int(x) for x in self.src_indices["Tk"] if int(x) not in court_song_set and not _is_female_agg_only(int(x))],
            dtype=np.int64,
        )
        idx_agg_raw = np.unique(
            np.concatenate(
                [
                    np.array(
                        [
                            i for i, ct in enumerate(cts)
                            if ct.startswith(("aIPg_m", "P1a", "DNp09", "DNg02")) or ct == "AVLP727m"
                        ],
                        dtype=np.int64,
                    ),
                    idx_tk_male,
                    pc1_or_fru,
                ]
            )
        )
        idx_agg_lunge = np.array(
            [int(x) for x in idx_agg_raw if int(x) not in court_song_set and not _is_female_agg_only(int(x))],
            dtype=np.int64,
        )
        self._agg_lunge_idx_t = torch.from_numpy(idx_agg_lunge).to(device=self.device, dtype=torch.long)
        idx_aipg = np.array(
            [
                i for i, ct in enumerate(cts)
                if (ct.startswith(("aIPg_m", "P1a")) or ct == "AVLP727m")
                and i not in court_song_set
            ],
            dtype=np.int64,
        )
        if len(idx_aipg) == 0:
            idx_aipg = idx_tk_male if len(idx_tk_male) > 0 else idx_agg_lunge
        idx_dng02 = np.array([i for i, ct in enumerate(cts) if ct.startswith("DNg02")], dtype=np.int64)
        idx_dnp09 = np.array([i for i, ct in enumerate(cts) if ct.startswith("DNp09")], dtype=np.int64)
        if len(idx_dnp09) == 0:
            idx_dnp09 = idx_agg_lunge
        self._aipg_idx_t = torch.from_numpy(idx_aipg).to(device=self.device, dtype=torch.long)
        self._dng02_idx_t = torch.from_numpy(idx_dng02).to(device=self.device, dtype=torch.long)
        self._dnp09_idx_t = torch.from_numpy(idx_dnp09).to(device=self.device, dtype=torch.long)
        self._tk_src_idx_t = torch.from_numpy(self.src_indices["Tk"]).to(device=self.device, dtype=torch.long)

        # Female-mode fru/dsx sexually dimorphic & homologous circuit subsets (untouched in male mode)
        idx_pc1x = np.array([i for i, ct in enumerate(cts) if ct.startswith("pC1x")], dtype=np.int64)
        idx_pc1d = np.array([i for i, ct in enumerate(cts) if ct == "pC1_13a"], dtype=np.int64)
        idx_pc1_dimorphic = np.unique(np.concatenate([idx_pc1x, idx_pc1d])).astype(np.int64)
        idx_aipg_shared = np.array(
            [i for i, ct in enumerate(cts) if ct.startswith("aIPg") and not ct.startswith("aIPg_m")],
            dtype=np.int64,
        )
        idx_aipg_male = np.array([i for i, ct in enumerate(cts) if ct.startswith("aIPg_m")], dtype=np.int64)
        idx_ovidn = np.array([i for i, ct in enumerate(cts) if ct == "DNpe034"], dtype=np.int64)
        idx_oviin = np.array(
            [i for i in range(n) if cts[i] == "oviIN" or fws[i] == "oviIN"],
            dtype=np.int64,
        )
        idx_dnp13 = np.array([i for i, ct in enumerate(cts) if ct == "DNp13"], dtype=np.int64)
        idx_pc2l = np.array(
            [i for i in range(n) if cts[i] == "AVLP567" or "pc2l" in syns[i].lower()],
            dtype=np.int64,
        )
        idx_vpoen = np.array([i for i, ct in enumerate(cts) if ct == "vpoEN"], dtype=np.int64)
        if len(idx_vpoen) == 0:
            idx_vpoen = idx_pc2l
        idx_aspg = np.array(
            [
                i
                for i in range(n)
                if cts[i] in ("AVLP700m", "AVLP727m", "AVLP704m", "AVLP750m", "aSP-g3Am")
                or "asp-g" in syns[i].lower()
            ],
            dtype=np.int64,
        )
        if len(idx_aspg) == 0:
            idx_aspg = idx_pc1x
        idx_mnad = np.array([i for i, ct in enumerate(cts) if ct.startswith("MNad")], dtype=np.int64)
        idx_in08_dpr1 = np.array([i for i, ct in enumerate(cts) if ct == "IN08B001"], dtype=np.int64)
        idx_male_song = np.unique(
            np.concatenate([idx_court_song, idx_in08_dpr1, idx_aipg_male])
        ).astype(np.int64)

        self._pc1x_idx_t = torch.from_numpy(idx_pc1x).to(device=self.device, dtype=torch.long)
        self._pc1d_idx_t = torch.from_numpy(idx_pc1d).to(device=self.device, dtype=torch.long)
        self._pc1_dimorphic_idx_t = torch.from_numpy(idx_pc1_dimorphic).to(device=self.device, dtype=torch.long)
        self._aipg_shared_idx_t = torch.from_numpy(idx_aipg_shared).to(device=self.device, dtype=torch.long)
        self._aipg_male_idx_t = torch.from_numpy(idx_aipg_male).to(device=self.device, dtype=torch.long)
        self._ovidn_idx_t = torch.from_numpy(idx_ovidn).to(device=self.device, dtype=torch.long)
        self._oviin_idx_t = torch.from_numpy(idx_oviin).to(device=self.device, dtype=torch.long)
        self._dnp13_idx_t = torch.from_numpy(idx_dnp13).to(device=self.device, dtype=torch.long)
        self._pc2l_idx_t = torch.from_numpy(idx_pc2l).to(device=self.device, dtype=torch.long)
        self._vpoen_idx_t = torch.from_numpy(idx_vpoen).to(device=self.device, dtype=torch.long)
        self._aspg_idx_t = torch.from_numpy(idx_aspg).to(device=self.device, dtype=torch.long)
        self._mnad_idx_t = torch.from_numpy(idx_mnad).to(device=self.device, dtype=torch.long)
        self._male_song_idx_t = torch.from_numpy(idx_male_song).to(device=self.device, dtype=torch.long)
        self._fem_dn_halt_idx_t = torch.from_numpy(idx_dn_halt).to(device=self.device, dtype=torch.long)
        self._fem_dn_fwd_idx_t = torch.from_numpy(idx_dn_fwd).to(device=self.device, dtype=torch.long)

        target_recipes: dict[str, list[tuple[np.ndarray, float]]] = {
            "sNPF": [
                (idx_orn_snpf, +0.90),     # Presynaptic ORN hunger sensitization (sparing aversive DA2/V!)
                (idx_kc, +0.45),           # MB KC neuromodulatory tone
                (idx_ipc_or_sez, -0.60),   # IPC / sleep-circuit G_i gating
            ],
            # Single canonical source of dNPF (G_i) and dILP (satiety brake) modulation onto PPL101 (MP1):
            "dNPF": [
                (idx_ppl1, -1.00),         # Inhibits PPL1/PPL101 aversive brake (G_i NPFR!)
                (pc1_or_fru, +0.75),       # Disinhibits/promotes male courtship P1/pC1
                (idx_mn_per, +0.70),       # Promotes appetitive feeding PER
                (idx_dn_fwd, +0.55),       # Promotes food-seeking locomotion
            ],
            "PDF": [
                (idx_clock_arousal, +1.00),  # G_s cAMP morning arousal on LNd/DN1/ExR!
                (idx_epg, +0.75),            # Central complex waking compass arousal
                (idx_dn_fwd, +0.75),         # Morning locomotor wakefulness
                (idx_kc, +0.35),             # Inami et al. (2020): PDF -> PDFR Gs/cAMP dCREB2 LTM competence!
                (idx_dpm, +0.45),            # Circadian PDF maintenance of DPM consolidation tone
            ],
            "AstA": [
                (idx_pam, -1.00),          # Inhibits PAM dopaminergic reward/foraging (G_i!)
                (idx_dn_fwd, -0.95),       # Suppresses foraging locomotion
                (idx_grn_sweet, -0.80),    # Satiety attenuation of sweet gustation
                (idx_mn_per, -0.85),       # Suppresses proboscis extension feeding
                (idx_sleep_hub, +0.60),    # Promotes dFB/ExR sleep circuit
            ],
            "AstC": [
                (idx_noci, -1.00),         # Nociceptive gating (G_i AstC-R1/R2)
                (idx_clock_arousal, -0.70),# Circadian evening/sleep brake
                (idx_dn_esc, -0.60),       # Dampens defensive escape hypersensitivity
            ],
            "MIP": [
                (idx_dn_fwd, -0.85),       # Sleep stabilization locomotor suppression
                (pc1_or_fru, -0.75),       # Reproductive state SPR brake
                (idx_sleep_hub, +0.55),    # Stabilizes sleep-promoting hub
            ],
            "SIFa": [
                (idx_mn_per, +0.85),       # Enhances feeding drive
                (idx_grn_sweet, +0.75),    # Gustatory prioritization
                (pc1_or_fru, -0.70),       # Gates courtship vs feeding priority
                (idx_sleep_hub, +0.40),    # Promotes sleep (Park et al. 2014)
            ],
            "Tk": [
                (idx_agg_lunge, +1.00),    # G_q TkR86C male agonistic lunge/wing-threat excitation (Asahina et al. Cell 2014)!
                (idx_court_song, -1.05),   # Suppresses pIP10/vPR6/dPR1 courtship song during male aggression!
                (idx_orn, -0.80),          # Presynaptic TkR99D ORN gain control!
            ],
            "DH44": [
                (idx_ens, +0.90),          # Post-ingestive gut/visceral motor drive
                (idx_dn_fwd, +0.80),       # Nutrient-seeking locomotor arousal
                (idx_pfl, +0.65),          # Steering toward nutrient sources
            ],
            "DH31": [
                (idx_vp, +0.90),           # Circadian temperature preference thermosensors
                (idx_clock_arousal, +0.85),# Morning awakening clock relay
                (idx_dn_fwd, +0.70),       # Awakening locomotor drive
            ],
            "Crz": [
                (idx_pam, +0.80),          # Post-ejaculatory PAM/NPF reward valuation coupling (Tayler et al. 2012)!
                (idx_ens, +0.75),          # Visceral & metabolic mobilization
                (idx_dn_fwd, +0.55),
                (idx_pc1, -0.90),          # Post-copulatory satiety brake on pC1 courtship command!
            ],
            "Lk": [
                (idx_mn_per, -0.95),       # Meal-size termination!
                (idx_grn_sweet, -0.85),    # Suppresses sweet feeding intake
                (idx_ens, +0.70),          # Visceral diuresis
                (idx_dn_halt, +0.65),      # Post-prandial locomotor arrest
                (idx_sleep_hub, +0.55),    # Post-prandial sleep promotion
            ],
            "Ms": [
                (idx_ens, -0.90),          # Crop & cardiac myosuppressin relaxation
                (idx_mn_per, -0.80),       # Inhibits ingestive motor pumping
                (idx_mn_slow, -0.50),      # Tonic visceral/postural relaxation
            ],
            "Proctolin": [
                (idx_mn_slow, +1.00),      # G_q slow leg MN tonic posture & gain boost!
                (idx_delta7, +0.45),       # CX premotor postural tone
            ],
            "CCAP": [
                (idx_dn_wing, +0.95),      # Wing expansion & flight motor rhythm
                (idx_mn_inter, +0.65),     # Rhythmic leg motor drive
            ],
            "CAPA": [
                (idx_ens, +0.90),          # Visceral fluid balance & Malpighian output
                (idx_grn_water, +0.80),    # Osmosensory fluid-balance feedback
            ],
            "FMRFa": [
                (idx_gf_ttm, +1.00),       # Giant Fiber / TTMn / PSI startle-escape boost!
                (idx_dn_wing, +0.85),      # Flight motor modulation
                (idx_dn_esc, +0.75),       # Escape descending gain
            ],
            "DSK": [
                (idx_grn_sweet, -0.90),    # CCK-like satiety suppression
                (idx_mn_per, -0.90),       # Feeding termination
                (pc1_or_fru, -0.75),       # Social/aggression brake
                (idx_dn_esc, -0.45),       # Satiety/stress dampening of escape sensitivity
            ],
            "CCHa1": [
                (idx_orn, +0.75),          # Olfactory sensitivity modulation
                (alpn_or_orn, +0.65),      # Sensory-to-clock projection relay
                (idx_clock_arousal, +0.75),# Circadian clock feedback
            ],
            "CCHa2": [
                (idx_ipc_or_sez, +0.95),   # Fat-body/gut nutrient signal -> IPC insulin!
                (idx_pam, +0.55),          # Post-ingestive nutrient reward tone
            ],
            "CNMa": [
                (idx_dn_fwd, +0.80),       # Amino-acid hunger foraging arousal
                (idx_clock_arousal, +0.70),# Wakefulness promotion
                (idx_sleep_hub, -0.70),    # Suppresses sleep during protein hunger
            ],
            "NTL": [
                (pc1_or_fru, +0.95),       # Male courtship activity drive!
                (idx_dn_wing, +0.75),      # Courtship wing-song motor output
            ],
            "Orcokinin": [
                (idx_dn_fwd, +0.85),       # Locomotor arousal
                (idx_pfl, +0.70),          # CX locomotor steering gain
                (idx_mn_inter, +0.55),     # Thoracic stepping drive
            ],
            "ITP": [
                (idx_grn_water, -0.85),    # Antidiuretic thirst gating
                (idx_ens, -0.70),          # Reduces water excretion
                (idx_clock_arousal, +0.70),# Evening clock pacemaker drive
            ],
            "Burs": [
                (idx_mn_6leg, +0.55),      # Neuromuscular maturation tone
                (idx_dn_wing, +0.65),      # Wing expansion / cuticular tone
            ],
            "ETH": [
                (idx_dn_groom, +0.85),     # Ecdysis / behavioral sequence grooming
                (idx_dn_wing, +0.75),      # Sequential wing motor program
            ],
            "amn": [
                (idx_kc, +0.80),           # DPM G_s cAMP Mushroom Body memory consolidation!
                (idx_mbon, +0.65),         # MB readout consolidation facilitation
            ],
            "dILP2": [
                (idx_orn, -0.80),          # Insulin satiety gating on ORNs
                (idx_sez, -0.75),          # SEZ gustatory/feeding satiety brake
                (idx_dan_non_ppl101, -0.60),  # Attenuates hunger-driven DAN tone
                (idx_ppl101, +0.60),       # Canonical satiety restoration of tonic PPL101 (MP1) brake
            ],
            "dILP3": [
                (idx_orn, -0.70),          # Glycemic satiety gating on ORNs
                (idx_grn_sweet, -0.90),    # Strong sweet taste attenuation
                (idx_sez, -0.70),
                (idx_pam, -0.60),
                (idx_ppl101, +0.55),       # Canonical satiety restoration of tonic PPL101 (MP1) brake
            ],
            "dILP5": [
                (idx_orn, -0.70),          # Chronic nutritional satiety gating
                (idx_sez, -0.70),
                (idx_dan_non_ppl101, -0.70),
                (idx_ppl101, +0.65),       # Canonical satiety restoration of tonic PPL101 (MP1) brake
            ],
            "AKH": [
                (idx_dn_fwd, +1.00),       # Starvation hyperactivity locomotion boost!
                (idx_pfl, +0.80),          # Foraging steering arousal
                (idx_epg, +0.65),          # Navigational compass gain
                (idx_orn, +0.60),          # Starvation olfactory sensitization
            ],
            "CAP2b_PK": [
                (idx_mn_per, -0.95),       # SEZ Hugin suppresses feeding!
                (idx_mn_cib, -0.95),       # Suppresses cibarial MN11/MN12 pumping!
                (idx_fdg, -0.80),          # Inhibits Fdg feeding command!
                (idx_grn_sweet, -0.85),    # Suppresses gustatory intake
                (idx_sez, -0.65),          # Gates SEZ feeding premotor zone
                (idx_dn_fwd, +0.90),       # Promotes escape/foraging locomotion!
                (idx_dn_turn, +0.75),      # Locomotor turning drive
            ],
        }

        self._tgt_weights_map: dict[str, np.ndarray] = {}
        for spec in self.catalog:
            pname = spec.name
            accum: dict[int, float] = {}
            for arr, sw in target_recipes.get(pname, []):
                if len(arr) == 0:
                    continue
                for idx_i in arr:
                    ii = int(idx_i)
                    # Preserve strongest magnitude if a neuron appears in overlapping sub-groups
                    prev = accum.get(ii, 0.0)
                    if abs(sw) > abs(prev):
                        accum[ii] = float(sw)
            if not accum:
                # Guaranteed non-empty fallback
                fallback_i = int((spec.peptide_id * 17 + 3) % n)
                accum[fallback_i] = float(spec.default_sign)

            sorted_items = sorted(accum.items())
            t_idx = np.array([k for k, _ in sorted_items], dtype=np.int64)
            t_w = np.array([v for _, v in sorted_items], dtype=np.float32)
            self.tgt_indices[pname] = t_idx
            self.tgt_signs[pname] = np.where(t_w >= 0.0, 1.0, -1.0).astype(np.float32)
            self._tgt_weights_map[pname] = t_w

    # -----------------------------------------------------------------------
    # Compact O(32 + M_src + M_tgt) Vectorized Operator Construction
    # -----------------------------------------------------------------------
    def _build_vectorized_operators(self) -> None:
        dev = self.device
        eng = self.engine

        # 1. Compact union of releasing source neurons (M_src), partitioned into [spiking | graded]
        all_src_raw = np.unique(np.concatenate([self.src_indices[nm] for nm in self.peptide_names]))
        is_gr_np = eng.tables_np["is_graded"][all_src_raw] > 0.5
        src_sp_np = all_src_raw[~is_gr_np]
        src_gr_np = all_src_raw[is_gr_np]
        all_src = np.concatenate([src_sp_np, src_gr_np]).astype(np.int64, copy=False)

        self._src_unique_idx = torch.from_numpy(all_src).to(device=dev, dtype=torch.long)
        self._src_spike_idx = torch.from_numpy(src_sp_np).to(device=dev, dtype=torch.long)
        self._src_graded_idx = torch.from_numpy(src_gr_np).to(device=dev, dtype=torch.long)
        self._n_src_spike = int(len(src_sp_np))
        self._n_src_graded = int(len(src_gr_np))
        self.num_source_neurons = int(len(all_src))
        src_global_to_local = {int(g): i for i, g in enumerate(all_src)}

        edge_u: list[int] = []
        edge_p: list[int] = []
        edge_w: list[float] = []
        edge_th: list[float] = []
        edge_kh2: list[float] = []
        src_tau_acc = np.zeros(self.num_source_neurons, dtype=np.float64)
        src_tau_cnt = np.zeros(self.num_source_neurons, dtype=np.float64)
        for spec in self.catalog:
            arr = self.src_indices[spec.name]
            inv_k = 1.0 / float(max(1, len(arr)))
            for g in arr:
                u_loc = src_global_to_local[int(g)]
                edge_u.append(u_loc)
                edge_p.append(spec.peptide_id)
                edge_w.append(inv_k)
                edge_th.append(float(spec.ca_thresh_hz))
                edge_kh2.append(float(spec.ca_k_half_hz) ** 2)
                src_tau_acc[u_loc] += float(spec.tau_ca_dcv_ms)
                src_tau_cnt[u_loc] += 1.0

        self._edge_src_u = torch.tensor(edge_u, dtype=torch.long, device=dev)
        self._edge_src_p = torch.tensor(edge_p, dtype=torch.long, device=dev)
        self._edge_src_w = torch.tensor(edge_w, dtype=torch.float32, device=dev)
        self._edge_ca_thresh = torch.tensor(edge_th, dtype=torch.float32, device=dev)
        self._edge_ca_kh2 = torch.tensor(edge_kh2, dtype=torch.float32, device=dev)

        # 2. Per-source & per-peptide DCV kinetic parameter tensors (eliminating hardcoded `catalog[0]` bug!)
        dt_ms = self.dt_ms
        dt_upd_s = (self.dt_ms * float(self.update_interval_ms)) / 1000.0

        src_tau_ms_np = np.where(src_tau_cnt > 0, src_tau_acc / np.maximum(src_tau_cnt, 1.0), 120.0).astype(np.float32)
        q_ca_src = torch.exp(-dt_ms / torch.from_numpy(src_tau_ms_np).to(device=dev).clamp_min(5.0))
        self._q_ca_src = q_ca_src
        self._alpha_ca_src_spike = (1.0 - q_ca_src[: self._n_src_spike]) * (1000.0 / dt_ms)
        self._alpha_ca_src_graded = (1.0 - q_ca_src[self._n_src_spike :]) * float(self.params["graded_rate_scale_hz"])
        self._q_p1_arousal = math.exp(-self.dt_ms / 45_000.0)   # 45 s persistent P1/pC1 courtship arousal state (Hindmarsh Sten 2021)
        self._q_p1_agg = math.exp(-self.dt_ms / 120_000.0)      # 120 s persistent male aggression state (Hoopfer et al. eLife 2015)
        self._q_pc1_rate = math.exp(-self.dt_ms / 45.0)
        self._q_lunge_decay_active = math.exp(-self.dt_ms / 2500.0)
        self._q_lunge_decay_idle = math.exp(-self.dt_ms / 400.0)

        tau_decay_s = torch.tensor([s.tau_decay_s for s in self.catalog], dtype=torch.float32, device=dev)
        self._tau_decay_s = tau_decay_s
        self._k_rel_s = torch.tensor([s.k_release_s for s in self.catalog], dtype=torch.float32, device=dev)
        self._q_pep_upd = torch.exp(-dt_upd_s / torch.clamp(tau_decay_s, min=0.1))
        self._rel_step = self._k_rel_s * dt_upd_s
        self._kd_pep = torch.tensor([s.kd_receptor for s in self.catalog], dtype=torch.float32, device=dev)

        # 3. Compact union of receptor-expressing target neurons (M_tgt), partitioned into [spiking | graded]
        all_tgt_raw = np.unique(np.concatenate([self.tgt_indices[nm] for nm in self.peptide_names]))
        tgt_is_gr_np = eng.tables_np["is_graded"][all_tgt_raw] > 0.5
        tgt_sp_np = all_tgt_raw[~tgt_is_gr_np]
        tgt_gr_np = all_tgt_raw[tgt_is_gr_np]
        all_tgt = np.concatenate([tgt_sp_np, tgt_gr_np]).astype(np.int64, copy=False)

        self._tgt_unique_idx = torch.from_numpy(all_tgt).to(device=dev, dtype=torch.long)
        self._tgt_spike_idx = torch.from_numpy(tgt_sp_np).to(device=dev, dtype=torch.long)
        self._tgt_graded_idx = torch.from_numpy(tgt_gr_np).to(device=dev, dtype=torch.long)
        self._n_tgt_spike = int(len(tgt_sp_np))
        self._n_tgt_graded = int(len(tgt_gr_np))
        self.num_target_neurons = int(len(all_tgt))
        tgt_global_to_local = {int(g): i for i, g in enumerate(all_tgt)}

        w_exc_np = np.zeros((self.num_target_neurons, NUM_NEUROPEPTIDES), dtype=np.float32)
        w_inh_np = np.zeros((self.num_target_neurons, NUM_NEUROPEPTIDES), dtype=np.float32)
        for spec in self.catalog:
            pid = spec.peptide_id
            t_idx = self.tgt_indices[spec.name]
            t_w = self._tgt_weights_map[spec.name]
            for g, w in zip(t_idx, t_w):
                loc = tgt_global_to_local[int(g)]
                if w > 0.0:
                    w_exc_np[loc, pid] = float(w)
                elif w < 0.0:
                    w_inh_np[loc, pid] = float(-w)

        # Sparse CSR (M_tgt, 32) + per-peptide column slices for ultra-fast O(nnz) GPCR projection
        g_exc_gain = float(self.params["g_exc_gain_rel"])
        g_inh_gain = float(self.params["g_inh_gain_rel"])
        g_girk_gain = float(self.params["g_girk_gain_rel"])
        self._girk_to_inh_ratio = g_girk_gain / max(g_inh_gain, 1e-9)

        w_exc_scaled = torch.from_numpy(w_exc_np).to(device=dev, dtype=torch.float32) * g_exc_gain
        w_inh_scaled = torch.from_numpy(w_inh_np).to(device=dev, dtype=torch.float32) * g_inh_gain
        self._w_exc_csr = w_exc_scaled.to_sparse_csr()
        self._w_inh_csr = w_inh_scaled.to_sparse_csr()

        # Per-peptide sparse column slices for fast few-active-peptide path
        self._col_exc_loc: list[torch.Tensor] = []
        self._col_exc_w: list[torch.Tensor] = []
        self._col_inh_loc: list[torch.Tensor] = []
        self._col_inh_w: list[torch.Tensor] = []
        self._pep_has_exc: list[bool] = []
        self._pep_has_inh: list[bool] = []
        for pid in range(NUM_NEUROPEPTIDES):
            e_loc = np.nonzero(w_exc_np[:, pid] > 0.0)[0].astype(np.int64)
            i_loc = np.nonzero(w_inh_np[:, pid] > 0.0)[0].astype(np.int64)
            self._pep_has_exc.append(len(e_loc) > 0)
            self._pep_has_inh.append(len(i_loc) > 0)
            self._col_exc_loc.append(torch.from_numpy(e_loc).to(device=dev, dtype=torch.long))
            self._col_exc_w.append(
                torch.from_numpy((w_exc_np[e_loc, pid] * g_exc_gain).astype(np.float32)).to(device=dev)
            )
            self._col_inh_loc.append(torch.from_numpy(i_loc).to(device=dev, dtype=torch.long))
            self._col_inh_w.append(
                torch.from_numpy((w_inh_np[i_loc, pid] * g_inh_gain).astype(np.float32)).to(device=dev)
            )

        self._any_exc_cols: bool = any(self._pep_has_exc)
        self._any_inh_cols: bool = any(self._pep_has_inh)

        # Per-target passive scaling factors matched to engine's exponential synaptic filters
        g_ld_tgt = eng.g_ld.squeeze(1).index_select(0, self._tgt_unique_idx)
        g_ls_tgt = eng.g_ls.squeeze(1).index_select(0, self._tgt_unique_idx)
        c_s_tgt = (eng.dt_ms / torch.clamp(eng.inv_cs.squeeze(1), min=1e-9)).index_select(0, self._tgt_unique_idx)

        # Scale per-1ms conductance injection by (1 - q_ach) / (1 - q_gaba) so steady-state
        # engine conductance equals exact physiological target conductance in nS.
        self._scale_dg_exc_nS = g_ld_tgt * float(1.0 - eng.q_ach)
        self._scale_dg_inh_nS = g_ld_tgt * float(1.0 - eng.q_gaba)
        self._scale_g_girk_nS = g_ls_tgt
        self._tgt_inv_cs_dt = dt_ms / torch.clamp(c_s_tgt, min=1e-6)
        self._e_k_mV = float(eng.e_k)

    def _alloc_state_buffers(self) -> None:
        dev = self.device
        n = self.num_neurons
        m_src = self.num_source_neurons
        m_tgt = self.num_target_neurons

        self.c_pep = torch.zeros(NUM_NEUROPEPTIDES, dtype=torch.float32, device=dev)
        self.r_occ = torch.zeros(NUM_NEUROPEPTIDES, dtype=torch.float32, device=dev)
        self.ca_src_hz = torch.zeros(m_src, dtype=torch.float32, device=dev)
        self.pep_release_rate = torch.zeros(NUM_NEUROPEPTIDES, dtype=torch.float32, device=dev)
        self.p1_courtship_state = torch.zeros(1, dtype=torch.float32, device=dev)
        self.p1_aggression_state = torch.zeros(1, dtype=torch.float32, device=dev)
        self._pc1_rate_hz = torch.zeros(1, dtype=torch.float32, device=dev)
        # v1.3 Unified Male Social State buffers:
        #   song_cpg_state: [u_p, u_s, a_p, a_s, pulse_phase_ms]
        #   agg_lunge_state: [lunge_accum, lunge_burst_ms]
        #   cva_ema: live ORN_DA1 (Or67d) cVA normalized EMA
        self.song_cpg_state = torch.zeros(5, dtype=torch.float32, device=dev)
        self.agg_lunge_state = torch.zeros(2, dtype=torch.float32, device=dev)
        self.cva_ema = torch.zeros(1, dtype=torch.float32, device=dev)
        self._agg_threat_t = torch.zeros(1, dtype=torch.float32, device=dev)
        self._agg_lunge_t = torch.zeros(1, dtype=torch.float32, device=dev)
        self._zero_1 = torch.zeros(1, dtype=torch.float32, device=dev)
        self._last_mating_refractory: float = 0.0

        # Precomputed flat social conductance slots + Win32-safe CUDA Graph slots (A8)
        def _pack_soc(groups: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
            idx_p: list[torch.Tensor] = []
            sl_p: list[torch.Tensor] = []
            for si, gt in enumerate(groups):
                if gt.numel() > 0:
                    idx_p.append(gt)
                    sl_p.append(torch.full((gt.numel(),), si, dtype=torch.long, device=dev))
            if not idx_p:
                return torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, dtype=torch.long, device=dev)
            return torch.cat(idx_p, dim=0), torch.cat(sl_p, dim=0)

        self._soc_exc_idx, self._soc_exc_slot = _pack_soc((
            self._pc1a_idx_t,       # 0: 1.80 * e_fem
            self._tk_src_idx_t,     # 1: 1.15 * e_agg_chem
            self._pip10_idx_t,      # 2: 1.65 * u_p * pulse_gate
            self._dpr1_sine_idx_t,  # 3: 1.40 * u_s * sine_gate
            self._lc10_idx_t,       # 4: 0.38 * crt * (1 - 0.9*m_ref)
            self._aipg_idx_t,       # 5: 0.45 * threat + 0.90 * lunge
            self._dng02_idx_t,      # 6: 0.40 * threat
            self._dnp09_idx_t,      # 7: 1.10 * lunge
            self._agg_lunge_idx_t,  # 8: 0.35 * agg * (1 - 0.9*m_ref)
        ))
        self._soc_inh_idx, self._soc_inh_slot = _pack_soc((
            self._pc1a_idx_t,       # 0: 1.65 * i_mal
            self._court_song_idx_t, # 1: 0.55 * agg
        ))
        self._soc_in_cpu = torch.zeros(6, dtype=torch.float32)
        self._soc_in_gpu = torch.zeros(6, dtype=torch.float32, device=dev)
        self._soc_cg: Any = None
        self._soc_cg_eng: Any = None
        self._soc_cg_disabled: bool = dev.type != "cuda"

        # Female-mode fru/dsx dimorphic state & batched conductance staging (zero overhead in male mode)
        # [0: female_receptivity_state, 1: female_aggression_state, 2: vpo_open_drive,
        #  3: rejection_drive, 4: ovi_in_activity, 5: oviposition_drive,
        #  6: headbutt_shove_drive, 7: song_35_ema, 8: aSPg_cva_ema]
        self._female_state: np.ndarray = np.zeros(9, dtype=np.float64)
        def _pack_fem_unique(
            groups: tuple[torch.Tensor, ...],
        ) -> tuple[torch.Tensor, torch.Tensor, int]:
            n_slots = len(groups)
            neuron_slots: dict[int, list[int]] = {}
            for slot_i, g_t in enumerate(groups):
                if g_t.numel() > 0:
                    for nid in g_t.detach().cpu().tolist():
                        neuron_slots.setdefault(int(nid), []).append(slot_i)
            if not neuron_slots:
                empty = torch.zeros(0, dtype=torch.long, device=dev)
                return empty, empty, 1
            uniq_ids = sorted(neuron_slots.keys())
            max_k = max(len(neuron_slots[nid]) for nid in uniq_ids)
            slot_table: list[int] = []
            for nid in uniq_ids:
                s_list = neuron_slots[nid]
                slot_table.extend(s_list)
                if len(s_list) < max_k:
                    slot_table.extend([n_slots] * (max_k - len(s_list)))
            return (
                torch.tensor(uniq_ids, dtype=torch.long, device=dev),
                torch.tensor(slot_table, dtype=torch.long, device=dev),
                max_k,
            )

        self._fem_exc_idx, self._fem_exc_slot, self._fem_exc_k = _pack_fem_unique((
            self._aspg_idx_t,        # 0: 1.45 * aSPg_cva_ema
            self._pc1x_idx_t,        # 1: 1.85 * female_receptivity_state
            self._vpoen_idx_t,       # 2: 1.60 * song_35_ema
            self._fem_dn_halt_idx_t, # 3: 0.95 * (0.40 * R_pC1a + 0.60 * vpo_open_drive)
            self._dnp13_idx_t,       # 4: 2.60 * rejection_drive
            self._pc2l_idx_t,        # 5: 1.10 * song_35_ema
            self._mnad_idx_t,        # 6: 1.20 * rejection_drive + 1.40 * oviposition_drive
            self._aipg_shared_idx_t, # 7: 1.65 * headbutt_shove_drive + 0.85 * e_comp
            self._pc1d_idx_t,        # 8: 1.40 * (e_comp + 0.40 * female_aggression_state)
            self._ovidn_idx_t,       # 9: 2.80 * oviposition_drive
            self._oviin_idx_t,       # 10: 1.90 * ovi_in_activity
            self._fem_dn_fwd_idx_t,  # 11: 0.55 * rejection_drive + 0.55 * headbutt_shove_drive
        ))
        self._fem_inh_idx, self._fem_inh_slot, self._fem_inh_k = _pack_fem_unique((
            self._male_song_idx_t,   # 0: 3.50 nS tonic silencing of pIP10/dPR1/vPR6/TN1/aIPg_m*
            self._fem_dn_fwd_idx_t,  # 1: 1.45 * (0.40 * R_pC1a + 0.60 * vpo_open_drive) walking brake
            self._ovidn_idx_t,       # 2: 2.20 * ovi_in_activity GABAergic oviIN -| oviDN veto
        ))
        self._fem_g_exc_cpu = torch.zeros(13, dtype=torch.float32)
        self._fem_g_inh_cpu = torch.zeros(4, dtype=torch.float32)
        self._fem_g_exc_dev = torch.zeros(13, dtype=torch.float32, device=dev)
        self._fem_g_inh_dev = torch.zeros(4, dtype=torch.float32, device=dev)

        # Scratch & compact target GPCR buffers
        self._src_hill_buf = torch.zeros(m_src, dtype=torch.float32, device=dev)
        self._raw_exc_buf = torch.zeros(m_tgt, dtype=torch.float32, device=dev)
        self._raw_inh_buf = torch.zeros(m_tgt, dtype=torch.float32, device=dev)
        self._cached_dg_exc = torch.zeros(m_tgt, dtype=torch.float32, device=dev)
        self._cached_dg_inh = torch.zeros(m_tgt, dtype=torch.float32, device=dev)
        self._cached_g_girk = torch.zeros(m_tgt, dtype=torch.float32, device=dev)
        self._cached_i_girk_tgt = torch.zeros(m_tgt, dtype=torch.float32, device=dev)

        # Contiguous (N, 1) SIMD injection buffers updated every `update_interval_ms`
        self._full_dg_exc_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._full_dg_inh_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._full_i_girk_s_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._full_i_girk_d_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self._has_active_exc: bool = False
        self._has_active_inh: bool = False
        self._has_active_girk_s: bool = False
        self._has_active_girk_d: bool = False
        self._step_counter: int = 0
        self._sim_time_ms: float = 0.0
        self._summary_cache: dict[str, float] = {}

    # -----------------------------------------------------------------------
    # Public Inspection & Virtual Pharmacology API
    # -----------------------------------------------------------------------
    @staticmethod
    def _resolve_peptide_id(name: str) -> int:
        key = name.strip()
        if key in PEPTIDE_NAME_TO_ID:
            return PEPTIDE_NAME_TO_ID[key]
        canon = _PEPTIDE_ALIASES.get(key.lower())
        if canon is not None:
            return PEPTIDE_NAME_TO_ID[canon]
        raise KeyError(
            f"Unknown neuropeptide {name!r}. Valid 32 systems: {', '.join(PEPTIDE_NAMES_32)}"
        )

    def get_spec(self, name: str) -> NeuropeptideSpec:
        """Return the :class:`NeuropeptideSpec` metadata for `name`."""
        return self.catalog[self._resolve_peptide_id(name)]

    def get_source_indices(self, name: str) -> np.ndarray:
        """Return local int64 releasing source neuron indices for neuropeptide `name`."""
        spec = self.get_spec(name)
        return self.src_indices[spec.name].copy()

    def get_target_indices(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return `(target_indices, target_signs)` (`+1.0` G_s/G_q vs `-1.0` G_i/G_o) for `name`."""
        spec = self.get_spec(name)
        return self.tgt_indices[spec.name].copy(), self.tgt_signs[spec.name].copy()

    def peptide_levels(self) -> dict[str, float]:
        """Return all 32 live extracellular neuropeptide concentrations as `{name: float}`."""
        vals = self.c_pep.detach().cpu().tolist()
        return {name: float(val) for name, val in zip(self.peptide_names, vals)}

    def receptor_occupancies(self) -> dict[str, float]:
        """Return all 32 live GPCR Hill occupancies `C / (K_d + C)` as `{name: float}`."""
        vals = self.r_occ.detach().cpu().tolist()
        return {name: float(val) for name, val in zip(self.peptide_names, vals)}

    @property
    def song_pulse_drive(self) -> float:
        """Courtship pulse-song CPG activity `u_p` (`pIP10`, `35 ms` IPI) in `[0, 1]`."""
        return float(self.song_cpg_state[0].item())

    @property
    def song_sine_drive(self) -> float:
        """Courtship sine-song CPG activity `u_s` (`dPR1`/`vPR6`/`TN1`) in `[0, 1]`."""
        return float(self.song_cpg_state[1].item())

    @property
    def agg_threat_drive(self) -> float:
        """Male `P1a`/`Tk`/`aIPg_m`/`DNg02` bilateral wing-threat agonistic drive in `[0, 1]`."""
        return float(self._agg_threat_t.item())

    @property
    def agg_lunge_drive(self) -> float:
        """Episodic male `P1a`/`Tk`/`aIPg_m`/`DNp09` agonistic lunge burst drive in `[0, 1]`."""
        return float(self._agg_lunge_t.item())

    @property
    def female_receptivity_state(self) -> float:
        """Persistent virgin `pC1a` (`pC1x_a-d`) sexual receptivity state in `[0, 1]` (`0.0` in male mode)."""
        return float(self._female_state[0])

    @property
    def female_aggression_state(self) -> float:
        """Persistent female-female `pC1d/e <-> aIPg` aggression state (`tau = 90 s`) in `[0, 1]`."""
        return float(self._female_state[1])

    @property
    def vpo_open_drive(self) -> float:
        """Female `vpoDN` vaginal-plate opening & copulation acceptance drive in `[0, 1]`."""
        return float(self._female_state[2])

    @property
    def rejection_drive(self) -> float:
        """Post-mating `pC2l -> DNp13` (`pMN1`) ovipositor-extrusion rejection drive in `[0, 1]`."""
        return float(self._female_state[3])

    @property
    def ovi_in_activity(self) -> float:
        """GABAergic `oviIN` inhibitory gate onto `oviDN` (`DNpe034`) in `[0, 1]`."""
        return float(self._female_state[4])

    @property
    def oviposition_drive(self) -> float:
        """Mated-female `oviDN` (`DNpe034`) egg-laying motor drive in `[0, 1]`."""
        return float(self._female_state[5])

    @property
    def headbutt_shove_drive(self) -> float:
        """Female-female `pC1d/e <-> aIPg` head-butting / shoving drive in `[0, 1]`."""
        return float(self._female_state[6])

    @property
    def song_35_ema(self) -> float:
        """Smoothed `35 ms` IPI male courtship pulse-song drive onto female `pC1a`/`vpoDN`/`pC2l`."""
        return float(self._female_state[7])

    @property
    def aSPg_cva_ema(self) -> float:
        """Female `Or67d/DA1 -> aSP-g` excitatory `cVA` pheromone relay in `[0, 1.5]`."""
        return float(self._female_state[8])

    @property
    def social_mode(self) -> str:
        """Discrete sex-aware social behavioral state readout."""
        if self.sex == "female":
            ovi_d = float(self._female_state[5])
            vpo_d = float(self._female_state[2])
            rej_d = float(self._female_state[3])
            shv_d = float(self._female_state[6])
            agg_f = float(self._female_state[1])
            if ovi_d > 0.50:
                return "oviposition"
            if vpo_d > 0.50:
                return "receptive_vpo"
            if rej_d > 0.45:
                return "rejection"
            if shv_d > 0.35 or agg_f > 0.35:
                return "female_aggression"
            return "idle"
        if self._last_mating_refractory > 0.50:
            return "refractory"
        packed = torch.stack((
            self.p1_courtship_state[0],
            self.p1_aggression_state[0],
            self.song_cpg_state[0],
            self.song_cpg_state[1],
            self._agg_lunge_t[0],
        )).detach().cpu().tolist()
        c_v, a_v, u_p, u_s, lunge_v = packed
        if lunge_v > 0.10:
            return "lunge"
        if a_v > 0.15 and a_v >= c_v:
            return "threat"
        if u_p > 0.15 and u_p >= u_s:
            return "courtship_pulse"
        if u_s > 0.15 and u_s > u_p:
            return "courtship_sine"
        return "idle"

    @torch.no_grad()
    def infuse_peptide(
        self,
        name: str,
        concentration: float,
        *,
        replace: bool = False,
    ) -> float:
        """Virtual pharmacology API: inject (or set) extracellular concentration of any peptide.

        Args:
            name: Any of the 32 canonical peptide names (e.g. `"dNPF"`, `"PDF"`, `"AstA"`, `"Tk"`).
            concentration: Concentration bolus to add (or target level if `replace=True`).
            replace: If `True`, sets `C_pep[name] = concentration` instead of adding.

        Returns:
            Updated clamped concentration of `name`.
        """
        pid = self._resolve_peptide_id(name)
        c_max = float(self.params["c_max"])
        val = float(concentration)
        if replace:
            new_val = max(0.0, min(c_max, val))
        else:
            cur = float(self.c_pep[pid].item())
            new_val = max(0.0, min(c_max, cur + val))
        self.c_pep[pid] = new_val
        self._recompute_gpcr_projection()
        self._refresh_summary_cache()
        return new_val

    # -----------------------------------------------------------------------
    # Core Vectorized Biophysical Projection & 1 ms Stepper
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def _recompute_gpcr_projection(
        self,
        eng: MaleCNSEngine | None = None,
        *,
        saved_i_girk_tgt: torch.Tensor | None = None,
    ) -> None:
        """Update Hill receptor occupancies `r_occ` and cached low-rank `(M_tgt, 32)` conductances."""
        eps = float(self.params["active_eps"])
        use_eng = self.engine if eng is None else eng
        if self.device.type == "cuda":
            active_mask = self.c_pep > eps
            self.r_occ.copy_(
                torch.where(
                    active_mask,
                    self.c_pep / (self._kd_pep + self.c_pep),
                    torch.zeros_like(self.c_pep),
                )
            )
            has_exc = self._any_exc_cols and self.num_target_neurons > 0
            has_inh = self._any_inh_cols and self.num_target_neurons > 0
            use_sparse_cols = False
            r_list = None
            r_col = self.r_occ.unsqueeze(1)
            active_pids: list[int] = []
        else:
            c_list = self.c_pep.detach().cpu().tolist()
            active_pids = [pid for pid, val in enumerate(c_list) if val > eps]
            if not active_pids:
                self.r_occ.zero_()
                if self._has_active_exc:
                    self._cached_dg_exc.zero_()
                    self._full_dg_exc_col.zero_()
                if self._has_active_inh:
                    self._cached_dg_inh.zero_()
                    self._cached_g_girk.zero_()
                    self._cached_i_girk_tgt.zero_()
                    self._full_dg_inh_col.zero_()
                    self._full_i_girk_s_col.zero_()
                    self._full_i_girk_d_col.zero_()
                self._has_active_exc = False
                self._has_active_inh = False
                self._has_active_girk_s = False
                self._has_active_girk_d = False
                return

            # Hill receptor occupancy R_occ = C / (K_d + C) in [0, 1)
            self.r_occ.copy_(self.c_pep / (self._kd_pep + self.c_pep))

            has_exc = any(self._pep_has_exc[pid] for pid in active_pids)
            has_inh = any(self._pep_has_inh[pid] for pid in active_pids)

            use_sparse_cols = len(active_pids) <= 6
            r_list = self.r_occ.detach().cpu().tolist() if use_sparse_cols else None
            r_col = None if use_sparse_cols else self.r_occ.unsqueeze(1)

        inv_sat_e = 1.0 / float(self.params["g_exc_sat_rel"])
        inv_sat_i = 1.0 / float(self.params["g_inh_sat_rel"])
        inv_sat_k = 1.0 / float(self.params["g_girk_sat_rel"])

        # Excitatory G_s/G_q projection with Michaelis-Menten effector saturation
        if has_exc:
            if use_sparse_cols:
                self._raw_exc_buf.zero_()
                assert r_list is not None
                for pid in active_pids:
                    if self._pep_has_exc[pid]:
                        self._raw_exc_buf.index_add_(0, self._col_exc_loc[pid], self._col_exc_w[pid], alpha=r_list[pid])
                raw_exc = self._raw_exc_buf
            else:
                raw_exc = torch.sparse.mm(self._w_exc_csr, r_col).squeeze(1)

            eff_exc_rel = raw_exc / (1.0 + raw_exc * inv_sat_e)
            self._cached_dg_exc.copy_(eff_exc_rel * self._scale_dg_exc_nS)
            self._full_dg_exc_col.squeeze(1).index_copy_(0, self._tgt_unique_idx, self._cached_dg_exc)
            self._has_active_exc = True
        elif self._has_active_exc:
            self._cached_dg_exc.zero_()
            self._full_dg_exc_col.zero_()
            self._has_active_exc = False

        # Inhibitory G_i/G_o shunting + somatic GIRK K+ projection
        if has_inh:
            if use_sparse_cols:
                self._raw_inh_buf.zero_()
                assert r_list is not None
                for pid in active_pids:
                    if self._pep_has_inh[pid]:
                        self._raw_inh_buf.index_add_(0, self._col_inh_loc[pid], self._col_inh_w[pid], alpha=r_list[pid])
                raw_inh = self._raw_inh_buf
            else:
                raw_inh = torch.sparse.mm(self._w_inh_csr, r_col).squeeze(1)

            eff_inh_rel = raw_inh / (1.0 + raw_inh * inv_sat_i)
            raw_girk = raw_inh * self._girk_to_inh_ratio
            eff_girk_rel = raw_girk / (1.0 + raw_girk * inv_sat_k)

            self._cached_dg_inh.copy_(eff_inh_rel * self._scale_dg_inh_nS)
            self._cached_g_girk.copy_(eff_girk_rel * self._scale_g_girk_nS)
            self._full_dg_inh_col.squeeze(1).index_copy_(0, self._tgt_unique_idx, self._cached_dg_inh)

            n_sp = self._n_tgt_spike
            if saved_i_girk_tgt is not None:
                self._cached_i_girk_tgt.copy_(saved_i_girk_tgt)
            else:
                # Unconditionally stable semi-implicit GIRK conductance factor g / (1 + g*dt/C_s)
                g_girk_eff = self._cached_g_girk / (1.0 + self._cached_g_girk * self._tgt_inv_cs_dt)
                if n_sp > 0:
                    v_s = use_eng.v_soma_mV.index_select(0, self._tgt_spike_idx)
                    self._cached_i_girk_tgt[:n_sp].copy_(g_girk_eff[:n_sp] * (self._e_k_mV - v_s))
                if self._n_tgt_graded > 0:
                    v_d = use_eng.v_dend_mV.index_select(0, self._tgt_graded_idx)
                    self._cached_i_girk_tgt[n_sp:].copy_(g_girk_eff[n_sp:] * (self._e_k_mV - v_d))

            self._has_active_girk_s = n_sp > 0
            if self._has_active_girk_s:
                self._full_i_girk_s_col.squeeze(1).index_copy_(
                    0, self._tgt_spike_idx, self._cached_i_girk_tgt[:n_sp]
                )
            self._has_active_girk_d = self._n_tgt_graded > 0
            if self._has_active_girk_d:
                self._full_i_girk_d_col.squeeze(1).index_copy_(
                    0, self._tgt_graded_idx, self._cached_i_girk_tgt[n_sp:]
                )
            self._has_active_inh = True
        elif self._has_active_inh:
            self._cached_dg_inh.zero_()
            self._cached_g_girk.zero_()
            self._cached_i_girk_tgt.zero_()
            self._full_dg_inh_col.zero_()
            self._full_i_girk_s_col.zero_()
            self._full_i_girk_d_col.zero_()
            self._has_active_inh = False
            self._has_active_girk_s = False
            self._has_active_girk_d = False

    @torch.no_grad()
    def _refresh_summary_cache(self) -> None:
        """Compute lightweight scalar summary metrics with a single compact host transfer."""
        eps = float(self.params["active_eps"])
        z0 = self.c_pep.new_zeros(())
        packed = torch.stack([
            self.c_pep.mean(),
            self.c_pep.max(),
            (self.c_pep > 1e-3).to(dtype=torch.float32).sum(),
            self.r_occ.mean(),
            self.ca_src_hz.mean(),
            self.ca_src_hz.max(),
            self.pep_release_rate.mean(),
            self._cached_dg_exc.mean() if self._has_active_exc else z0,
            self._cached_dg_inh.mean() if self._has_active_inh else z0,
            self._cached_g_girk.mean() if self._has_active_inh else z0,
        ]).detach().cpu().tolist()
        self._summary_cache = {
            "sim_time_ms": float(self._sim_time_ms),
            "mean_concentration": float(packed[0]),
            "max_concentration": float(packed[1]),
            "active_peptides": float(packed[2]),
            "mean_receptor_occupancy": float(packed[3]),
            "mean_ca_dcv_hz": float(packed[4]),
            "max_ca_dcv_hz": float(packed[5]),
            "mean_dcv_release": float(packed[6]),
            "mean_dg_exc_nS": float(packed[7]),
            "mean_dg_inh_nS": float(packed[8]),
            "mean_g_girk_nS": float(packed[9]),
            "has_active_modulation": 1.0 if (self._has_active_exc or self._has_active_inh or packed[1] > eps) else 0.0,
        }

    @torch.no_grad()
    def reset_state(self) -> None:
        """Reset all 32 neuropeptide pools, DCV Ca2+ integrators, and cached GPCR states."""
        self.c_pep.zero_()
        self.r_occ.zero_()
        self.ca_src_hz.zero_()
        self.pep_release_rate.zero_()
        self.p1_courtship_state.zero_()
        self.p1_aggression_state.zero_()
        self._pc1_rate_hz.zero_()
        self.song_cpg_state.zero_()
        self.agg_lunge_state.zero_()
        self.cva_ema.zero_()
        self._agg_threat_t.zero_()
        self._agg_lunge_t.zero_()
        self._last_mating_refractory = 0.0
        self._female_state.fill(0.0)
        self._cached_dg_exc.zero_()
        self._cached_dg_inh.zero_()
        self._cached_g_girk.zero_()
        self._cached_i_girk_tgt.zero_()
        self._full_dg_exc_col.zero_()
        self._full_dg_inh_col.zero_()
        self._full_i_girk_s_col.zero_()
        self._full_i_girk_d_col.zero_()
        self._has_active_exc = False
        self._has_active_inh = False
        self._has_active_girk_s = False
        self._has_active_girk_d = False
        self._step_counter = 0
        self._sim_time_ms = 0.0
        self._refresh_summary_cache()

    def _run_social_step_gpu(self, eng: MaleCNSEngine) -> None:
        """Pure-GPU social ODE + batched conductance injection (CUDA-Graph capturable; zero syncs!)."""
        dt_ms = self.dt_ms
        dt_s = dt_ms * 1e-3
        sin = self._soc_in_gpu
        s_7t = sin[0:1]
        s_711 = sin[1:2]
        cva_in = sin[2:3]
        m_drv = sin[3:4]
        m_ref = sin[4:5]
        write_scale = sin[5:6]

        # 1. Presynaptic DCV Ca2+ integration on compact [spiking | graded] sources
        self.ca_src_hz.mul_(self._q_ca_src)
        n_sp = self._n_src_spike
        if n_sp > 0:
            sp_src = eng.presyn_gated_spikes_1d() if hasattr(eng, "presyn_gated_spikes_1d") else eng.last_spikes
            self.ca_src_hz[:n_sp].addcmul_(
                sp_src.index_select(0, self._src_spike_idx),
                self._alpha_ca_src_spike,
            )
        if self._n_src_graded > 0:
            self.ca_src_hz[n_sp:].addcmul_(
                eng.graded_release.index_select(0, self._src_graded_idx),
                self._alpha_ca_src_graded,
            )

        # 2. Live ORN_DA1 (Or67d) cVA sensory integration + opponent pC1a/mAL gating
        if self._orn_da1_idx_t.numel() > 0:
            da1_rate = eng.last_spikes.index_select(0, self._orn_da1_idx_t).mean() * (1000.0 / dt_ms)
            da1_norm = ((da1_rate - 22.0) / 45.0).clamp(0.0, 1.5)
            self.cva_ema.mul_(self._q_pc1_rate).add_(da1_norm, alpha=1.0 - self._q_pc1_rate)
        s_cva = torch.maximum(self.cva_ema, cva_in).clamp(0.0, 1.5)

        r_tk = self.r_occ[PEPTIDE_NAME_TO_ID["Tk"] : PEPTIDE_NAME_TO_ID["Tk"] + 1]
        r_dsk = self.r_occ[PEPTIDE_NAME_TO_ID["DSK"] : PEPTIDE_NAME_TO_ID["DSK"] + 1]
        r_ntl = self.r_occ[PEPTIDE_NAME_TO_ID["NTL"] : PEPTIDE_NAME_TO_ID["NTL"] + 1]

        s_711_cap = s_711.clamp(max=1.0)
        one_m_ref90 = 1.0 - 0.90 * m_ref
        e_fem = (s_711 / (1.0 + 1.8 * s_cva + 3.5 * s_7t)) * (0.35 + 0.65 * m_drv) * one_m_ref90
        i_mal = (0.90 * s_7t + 0.55 * s_cva + 0.45 * s_7t * s_cva - 0.35 * s_711).clamp(0.0, 1.5)
        e_agg_chem = (0.55 * s_7t + 0.25 * s_cva + 0.85 * s_7t * s_cva) * (1.0 - 0.80 * s_711_cap)

        # 3. Persistent bifurcation: p1_courtship_state (45 s) vs p1_aggression_state (120 s)
        self.p1_courtship_state.mul_(self._q_p1_arousal)
        self.p1_aggression_state.mul_(self._q_p1_agg)
        if self._pc1_idx_t.numel() > 0:
            pc1_sp_t = eng.last_spikes.index_select(0, self._pc1_idx_t).mean()
            self._pc1_rate_hz.mul_(self._q_pc1_rate).add_(
                pc1_sp_t * (1000.0 / dt_ms), alpha=1.0 - self._q_pc1_rate
            )
        else:
            pc1_sp_t = self._zero_1
        r_pc1 = self._pc1_rate_hz

        low_band = ((r_pc1 - 2.0) / 10.0).clamp(0.0, 1.0) * (1.0 - (r_pc1 - 28.0).clamp_min(0.0) / 25.0).clamp_min(0.25)
        high_band = ((r_pc1 - 30.0) / 18.0).clamp(0.0, 1.0) * (1.0 - 0.80 * (s_7t * r_tk).clamp(0.0, 1.0))

        crt_cur = self.p1_courtship_state
        agg_in = (
            0.65 * low_band * (0.40 + 0.85 * r_tk + 0.90 * s_7t + 0.55 * s_cva) * (1.0 - 0.75 * s_711_cap)
            + 0.34 * e_agg_chem * (0.30 + r_tk)
        )
        d_agg = (1.35 * agg_in - 0.65 * crt_cur - 0.55 * r_dsk - 0.60 * m_ref) * dt_s
        self.p1_aggression_state.add_(d_agg).clamp_(0.0, 1.0)
        agg_cur = self.p1_aggression_state

        agonistic_t = (s_7t > 0.25) | ((s_cva > 0.35) & (s_711 < 0.20)) | (r_tk > 0.35)
        sp_crt_gain_t = (
            torch.where(agonistic_t, 0.008 * s_711, (self._zero_1 + 0.045) / (1.0 + 3.8 * s_cva))
            * (1.0 - m_ref)
        )
        d_crt = (
            sp_crt_gain_t * pc1_sp_t
            + (
                0.55 * high_band * (0.50 + 0.80 * m_drv + 0.90 * e_fem + 0.35 * r_ntl) / (1.0 + 2.5 * s_cva)
                + 0.45 * e_fem
                - 0.45 * s_cva
                - 0.55 * agg_cur
                - 0.60 * r_dsk
                - 1.20 * m_ref
            )
            * dt_s
        )
        self.p1_courtship_state.add_(d_crt).clamp_(0.0, 1.0)
        crt_cur = self.p1_courtship_state

        # 4. Adapting Mutual-Inhibition Courtship Song Alternation CPG (pIP10 pulse vs dPR1/vPR6/TN1 sine)
        c_eff = crt_cur * (1.0 - 0.85 * agg_cur) * one_m_ref90
        song_on = c_eff > 0.18
        song_active = song_on.to(torch.float32)
        u_p = self.song_cpg_state[0:1]
        u_s = self.song_cpg_state[1:2]
        a_p = self.song_cpg_state[2:3]
        a_s = self.song_cpg_state[3:4]
        ph_ms = self.song_cpg_state[4:5]

        u_p_tgt = song_active * torch.sigmoid(6.0 * (1.05 * c_eff - 1.45 * u_s - 0.95 * a_p - 0.25))
        u_s_tgt = song_active * torch.sigmoid(6.0 * (1.00 * c_eff - 1.45 * u_p - 0.95 * a_s - 0.25))
        u_p_new = (u_p + (dt_ms / 45.0) * (u_p_tgt - u_p)).clamp(0.0, 1.0)
        u_s_new = (u_s + (dt_ms / 55.0) * (u_s_tgt - u_s)).clamp(0.0, 1.0)
        a_p_new = (a_p + (dt_ms / 650.0) * (u_p - a_p)).clamp(0.0, 1.0)
        a_s_new = (a_s + (dt_ms / 750.0) * (u_s - a_s)).clamp(0.0, 1.0)
        ph_new = torch.where(song_on, (ph_ms + dt_ms).remainder(35.0), self._zero_1)
        self.song_cpg_state.copy_(torch.cat((u_p_new, u_s_new, a_p_new, a_s_new, ph_new), dim=0))

        pulse_gate = ((u_p_new > u_s_new) & (ph_new < 12.0) & song_on).to(torch.float32)
        sine_gate = ((u_s_new >= u_p_new) & song_on).to(torch.float32)

        # 5. Male P1a / Tk / aIPg_m Agonistic Escalation: Wing-Threat -> Episodic Lunge
        threat_t = ((agg_cur - 0.12) / 0.43).clamp(0.0, 1.0) * one_m_ref90
        self._agg_threat_t.copy_(threat_t)

        lunge_elig = (agg_cur >= 0.55) & ((s_7t > 0.20) | (r_tk > 0.35)) & (m_ref < 0.50)
        l_acc = self.agg_lunge_state[0:1]
        l_bst = self.agg_lunge_state[1:2]
        in_burst = l_bst > 0.0
        l_bst_dec = (l_bst - dt_ms).clamp_min(0.0)
        l_acc_step = torch.where(
            lunge_elig,
            torch.where(in_burst, l_acc, l_acc * self._q_lunge_decay_active + (0.95 + 1.10 * (agg_cur - 0.55).clamp_min(0.0)) * dt_s),
            l_acc * self._q_lunge_decay_idle,
        )
        fire_lunge = lunge_elig & (~in_burst) & (l_acc_step >= 0.65)
        l_bst_new = torch.where(lunge_elig, torch.where(fire_lunge, self._zero_1 + 80.0, l_bst_dec), self._zero_1)
        l_acc_new = torch.where(fire_lunge, self._zero_1, l_acc_step)
        self.agg_lunge_state.copy_(torch.cat((l_acc_new, l_bst_new), dim=0))
        lunge_drive_t = ((l_bst_new > 0.0).to(torch.float32) * lunge_elig.to(torch.float32) * (0.55 + 0.45 * agg_cur)).clamp(0.0, 1.0)
        self._agg_lunge_t.copy_(lunge_drive_t)

        # 6. Batched social conductance injection (2 ops replacing 10 separate engine calls!)
        if self._soc_exc_idx.numel() > 0:
            g_exc_9 = torch.cat((
                1.80 * e_fem,
                1.15 * e_agg_chem,
                1.65 * u_p_new * pulse_gate,
                1.40 * u_s_new * sine_gate,
                0.38 * crt_cur * one_m_ref90,
                0.45 * threat_t + 0.90 * lunge_drive_t,
                0.40 * threat_t,
                1.10 * lunge_drive_t,
                0.35 * agg_cur * one_m_ref90,
            ), dim=0) * write_scale
            eng._ext_ge.squeeze(1).index_add_(0, self._soc_exc_idx, g_exc_9.index_select(0, self._soc_exc_slot))
        if self._soc_inh_idx.numel() > 0:
            g_inh_2 = torch.cat((1.65 * i_mal, 0.55 * agg_cur), dim=0) * write_scale
            eng._ext_gi.squeeze(1).index_add_(0, self._soc_inh_idx, g_inh_2.index_select(0, self._soc_inh_slot))

    def _capture_social_cuda_graph(self, eng: MaleCNSEngine) -> bool:
        """Capture Win32-safe CUDA Graph for DCV Ca2+ + unified social ODE (zero side effects)."""
        if self._soc_cg_disabled or self.device.type != "cuda":
            return False
        snaps = (
            self.ca_src_hz.clone(),
            self.cva_ema.clone(),
            self._pc1_rate_hz.clone(),
            self.p1_courtship_state.clone(),
            self.p1_aggression_state.clone(),
            self.song_cpg_state.clone(),
            self.agg_lunge_state.clone(),
            self._agg_threat_t.clone(),
            self._agg_lunge_t.clone(),
        )
        try:
            self._soc_in_gpu[5] = 0.0  # Zero write_scale during warmup/capture
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run_social_step_gpu(eng)
            torch.cuda.current_stream(self.device).wait_stream(stream)

            g_soc = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_soc):
                self._run_social_step_gpu(eng)

            self._soc_cg = g_soc
            self._soc_cg_eng = eng
            ok = True
        except RuntimeError:
            self._soc_cg_disabled = True
            self._soc_cg = None
            self._soc_cg_eng = None
            ok = False
        finally:
            s_ca, s_cva, s_r, s_c, s_a, s_sg, s_lg, s_th, s_lu = snaps
            self.ca_src_hz.copy_(s_ca)
            self.cva_ema.copy_(s_cva)
            self._pc1_rate_hz.copy_(s_r)
            self.p1_courtship_state.copy_(s_c)
            self.p1_aggression_state.copy_(s_a)
            self.song_cpg_state.copy_(s_sg)
            self.agg_lunge_state.copy_(s_lg)
            self._agg_threat_t.copy_(s_th)
            self._agg_lunge_t.copy_(s_lu)
        return ok

    def _step_female_social_1ms(
        self,
        eng: MaleCNSEngine,
        *,
        male_pheromone: float,
        female_pheromone: float,
        cva_pheromone: float,
        song_ipi_drive: float,
        sex_peptide_level: float,
        egg_load: float,
        substrate_soft_sweet: float,
        substrate_aversive: float,
        crowding_drive: float,
        nemuri_level: float,
        ovi_cooldown_ms: float,
        viscera: Any,
    ) -> None:
        """Female-mode fru/dsx dimorphic social step: inverted cVA->aSP-g, vpoDN, SP->DNp13, oviIN-|oviDN & pC1d/e<->aIPg."""
        dt_ms = self.dt_ms
        dt_s = dt_ms * 1e-3

        # 1. Presynaptic DCV Ca2+ integration (all 32 neuropeptides remain live in female mode)
        self.ca_src_hz.mul_(self._q_ca_src)
        n_sp = self._n_src_spike
        if n_sp > 0:
            sp_src = eng.presyn_gated_spikes_1d() if hasattr(eng, "presyn_gated_spikes_1d") else eng.last_spikes
            self.ca_src_hz[:n_sp].addcmul_(
                sp_src.index_select(0, self._src_spike_idx),
                self._alpha_ca_src_spike,
            )
        if self._n_src_graded > 0:
            self.ca_src_hz[n_sp:].addcmul_(
                eng.graded_release.index_select(0, self._src_graded_idx),
                self._alpha_ca_src_graded,
            )

        # Keep all male-specific social states strictly 0.0 in female mode
        self.p1_courtship_state.zero_()
        self.p1_aggression_state.zero_()
        self.song_cpg_state.zero_()
        self.agg_lunge_state.zero_()
        self._agg_threat_t.zero_()
        self._agg_lunge_t.zero_()

        # Compact single-transfer readout of DA1 cVA, dimorphic aIPg firing, and DSK occupancy
        z0 = self._zero_1[0]
        if self._orn_da1_idx_t.numel() > 0:
            da1_rate_t = eng.last_spikes.index_select(0, self._orn_da1_idx_t).mean() * (1000.0 / dt_ms)
            da1_norm_t = ((da1_rate_t - 22.0) / 45.0).clamp(0.0, 1.5)
            self.cva_ema.mul_(self._q_pc1_rate).add_(da1_norm_t, alpha=1.0 - self._q_pc1_rate)
        if self._aipg_shared_idx_t.numel() > 0:
            aipg_sp_t = eng.last_spikes.index_select(0, self._aipg_shared_idx_t).mean() * (1000.0 / dt_ms)
            self._pc1_rate_hz.mul_(self._q_pc1_rate).add_(aipg_sp_t, alpha=1.0 - self._q_pc1_rate)
        else:
            self._pc1_rate_hz.mul_(self._q_pc1_rate)
        r_dsk_t = self.r_occ[PEPTIDE_NAME_TO_ID["DSK"]]
        if self._orn_da1_idx_t.numel() == 0 and self._aipg_shared_idx_t.numel() == 0:
            cva_ema_v = 0.0
            aipg_hz_v = 0.0
            r_dsk = float(r_dsk_t.item())
        else:
            cva_ema_v, aipg_hz_v, r_dsk = (
                torch.stack((self.cva_ema[0], self._pc1_rate_hz[0], r_dsk_t)).detach().cpu().tolist()
            )

        def _cl(x: float, lo: float, hi: float) -> float:
            return lo if x < lo else (hi if x > hi else x)

        def _sig(x: float) -> float:
            if x >= 40.0:
                return 1.0
            if x <= -40.0:
                return 0.0
            return 1.0 / (1.0 + math.exp(-x))

        s_7t = _cl(float(male_pheromone), 0.0, 1.5)
        s_711 = _cl(float(female_pheromone), 0.0, 1.5)
        s_cva = _cl(max(float(cva_ema_v), float(cva_pheromone)), 0.0, 1.5)
        song_in = _cl(float(song_ipi_drive), 0.0, 1.5)
        crowd_in = _cl(float(crowding_drive), 0.0, 1.5)
        nem_brake = 1.0 - 0.65 * _cl(float(nemuri_level), 0.0, 1.0)

        if viscera is not None and getattr(viscera, "sex", "male") == "female":
            sp_val = _cl(
                float(viscera.sex_peptide_level) if sex_peptide_level == 0.0 else float(sex_peptide_level),
                0.0,
                1.0,
            )
            egg_val = _cl(float(viscera.egg_load), 0.0, 1.0)
            cool_ms = float(viscera.oviposition_refractory_ms)
            sag = float(viscera.sag_activity) if abs(sp_val - float(viscera.sex_peptide_level)) < 1e-6 else (
                1.0 / (1.0 + (sp_val / 0.25) ** 2)
            )
        else:
            sp_val = _cl(float(sex_peptide_level), 0.0, 1.0)
            egg_val = _cl(float(egg_load), 0.0, 1.0)
            cool_ms = max(0.0, float(ovi_cooldown_ms))
            sag = 1.0 / (1.0 + (sp_val / 0.25) ** 2)

        mated_gate = _cl((sp_val - 0.25) / 0.35, 0.0, 1.0)

        st = self._female_state
        r_pc1a = float(st[0])
        a_fem = float(st[1])
        vpo_d = float(st[2])
        rej_d = float(st[3])
        ovi_in = float(st[4])
        ovi_d = float(st[5])
        shove_d = float(st[6])
        song_ema = float(st[7])
        aspg_ema = float(st[8])

        # 1) Inverted cVA (Or67d/DA1 -> aSP-g excites virgin pC1a; Kohl et al. Cell 2013) & 35 ms IPI song EMA
        aspg_ema = aspg_ema + (dt_ms / 120.0) * (s_cva - aspg_ema)
        tau_song = 180.0 if song_in > song_ema else 600.0
        song_ema = song_ema + (dt_ms / tau_song) * (song_in - song_ema)

        # 2) Virgin pC1a receptivity (tau_decay = 45 s) -> vpoDN opening + receptive walking brake
        e_rec = (
            sag
            * (0.55 * aspg_ema + 0.70 * song_ema + 0.45 * aspg_ema * song_ema)
            * (1.0 - 0.65 * r_dsk)
            * nem_brake
        )
        dr_pc1a = (
            -(r_pc1a / 45.0)
            + 1.15 * e_rec * (1.0 - r_pc1a)
            - (1.80 * (1.0 - sag) + 0.85 * a_fem + 0.60 * r_dsk) * r_pc1a
        ) * dt_s
        r_pc1a = _cl(r_pc1a + dr_pc1a, 0.0, 1.0)

        g_song = _sig((song_ema - 0.22) / 0.06)
        vpo_tgt = _cl(
            r_pc1a * g_song * (0.75 + 0.55 * song_ema + 0.30 * aspg_ema) * sag * (1.0 - 0.85 * a_fem),
            0.0,
            1.0,
        )
        vpo_d = _cl(vpo_d + (dt_ms / 120.0) * (vpo_tgt - vpo_d), 0.0, 1.0)

        # 3) Post-mating sexual rejection (pC2l -> DNp13 / pMN1, Wang et al. Curr Biol 2020)
        rej_tgt = _cl(
            mated_gate * (0.85 * song_ema + 0.75 * s_cva + 0.55 * s_7t) * (1.0 - 0.70 * ovi_d) * nem_brake,
            0.0,
            1.0,
        )
        rej_d = _cl(rej_d + (dt_ms / 160.0) * (rej_tgt - rej_d), 0.0, 1.0)

        # 4) Female-female competition / crowding (pC1d/e <-> aIPg head-butting/shoving, tau = 90 s)
        s_comp = max(s_711, crowd_in)
        e_comp = (
            (s_comp / (1.0 + 2.5 * s_cva + 2.5 * song_ema))
            * (0.55 + 0.45 * mated_gate + 0.30 * crowd_in)
            * nem_brake
        )
        r_aipg_norm = _cl((float(aipg_hz_v) - 12.0) / 35.0, 0.0, 1.0)
        da_fem = (
            -(a_fem / 90.0)
            + (0.95 * e_comp + 0.55 * r_aipg_norm + 0.25 * a_fem * _sig((a_fem - 0.25) / 0.06)) * (1.0 - a_fem)
            - (0.65 * r_pc1a + 0.55 * r_dsk + 0.40 * ovi_d) * a_fem
        ) * dt_s
        a_fem = _cl(a_fem + da_fem, 0.0, 1.0)
        shove_tgt = _cl((a_fem - 0.15) / 0.65, 0.0, 1.0) * (1.0 - 0.75 * ovi_d)
        shove_d = _cl(shove_d + (dt_ms / 140.0) * (shove_tgt - shove_d), 0.0, 1.0)

        # 5) Oviposition site selection (oviIN -| oviDN / DNpe034, Wang et al. Nature/Cell 2020)
        v_av = _cl((float(substrate_aversive) - 0.15) / 0.15, 0.0, 1.0)
        ovi_in_tgt = _cl(0.85 * sag + 0.50 * r_pc1a + 1.05 * v_av, 0.0, 1.0)
        ovi_in = _cl(ovi_in + (dt_ms / 100.0) * (ovi_in_tgt - ovi_in), 0.0, 1.0)

        mated_ready = _cl((sp_val - 0.20) / 0.20, 0.0, 1.0) * _cl((egg_val - 0.20) / 0.25, 0.0, 1.0)
        e_sub = _cl(float(substrate_soft_sweet), 0.0, 1.0)
        cool_gate = 1.0 if cool_ms <= 0.0 else 0.0
        ovi_tgt = (
            mated_ready
            * _cl(1.0 - 1.15 * ovi_in, 0.0, 1.0)
            * e_sub
            * cool_gate
            * (1.0 - 0.75 * a_fem)
            * nem_brake
        )
        ovi_d = _cl(ovi_d + (dt_ms / 180.0) * (ovi_tgt - ovi_d), 0.0, 1.0)

        if viscera is not None and getattr(viscera, "sex", "male") == "female":
            if ovi_d >= 0.55 and cool_ms <= 0.0 and egg_val >= 0.20:
                viscera.record_egg_laid()

        st[0] = r_pc1a
        st[1] = a_fem
        st[2] = vpo_d
        st[3] = rej_d
        st[4] = ovi_in
        st[5] = ovi_d
        st[6] = shove_d
        st[7] = song_ema
        st[8] = aspg_ema

        # Single-transfer batched female dimorphic conductance injection
        fe = self._fem_g_exc_cpu
        fe[0] = 1.45 * aspg_ema
        fe[1] = 1.85 * r_pc1a
        fe[2] = 1.60 * song_ema
        fe[3] = 0.95 * (0.40 * r_pc1a + 0.60 * vpo_d)
        fe[4] = 2.60 * rej_d
        fe[5] = 1.10 * song_ema
        fe[6] = 1.20 * rej_d + 1.40 * ovi_d
        fe[7] = 1.65 * shove_d + 0.85 * e_comp
        fe[8] = 1.40 * (e_comp + 0.40 * a_fem)
        fe[9] = 2.80 * ovi_d
        fe[10] = 1.90 * ovi_in
        fe[11] = 0.55 * rej_d + 0.55 * shove_d

        fi = self._fem_g_inh_cpu
        fi[0] = 3.50  # Hard-silence male-specific pIP10, dPR1, vPR6, TN1 & aIPg_m*
        fi[1] = 1.45 * (0.40 * r_pc1a + 0.60 * vpo_d)
        fi[2] = 2.20 * ovi_in

        if self._fem_exc_idx.numel() > 0:
            self._fem_g_exc_dev.copy_(fe, non_blocking=True)
            g_e_vec = self._fem_g_exc_dev.index_select(0, self._fem_exc_slot)
            if self._fem_exc_k > 1:
                g_e_vec = g_e_vec.view(self._fem_exc_idx.numel(), self._fem_exc_k).sum(dim=1)
            if hasattr(eng, "_ext_ge"):
                eng._ext_ge.squeeze(1).index_add_(0, self._fem_exc_idx, g_e_vec)
                eng._has_ext_input = True
            else:
                eng.add_external_conductance(self._fem_exc_idx, g_exc_nS=g_e_vec)
        if self._fem_inh_idx.numel() > 0:
            self._fem_g_inh_dev.copy_(fi, non_blocking=True)
            g_i_vec = self._fem_g_inh_dev.index_select(0, self._fem_inh_slot)
            if self._fem_inh_k > 1:
                g_i_vec = g_i_vec.view(self._fem_inh_idx.numel(), self._fem_inh_k).sum(dim=1)
            if hasattr(eng, "_ext_gi"):
                eng._ext_gi.squeeze(1).index_add_(0, self._fem_inh_idx, g_i_vec)
                eng._has_ext_input = True
            else:
                eng.add_external_conductance(self._fem_inh_idx, g_inh_nS=g_i_vec)

    @torch.no_grad()
    def step_1ms(
        self,
        engine: MaleCNSEngine | None = None,
        *,
        male_pheromone: float = 0.0,
        female_pheromone: float = 0.0,
        cva_pheromone: float = 0.0,
        mating_drive: float = 0.5,
        mating_refractory: float = 0.0,
        song_ipi_drive: float = 0.0,
        sex_peptide_level: float = 0.0,
        egg_load: float = 0.8,
        substrate_soft_sweet: float = 0.0,
        substrate_aversive: float = 0.0,
        crowding_drive: float = 0.0,
        nemuri_level: float = 0.0,
        ovi_cooldown_ms: float = 0.0,
        viscera: Any = None,
        return_metrics: bool = True,
    ) -> dict[str, float]:
        """Advance DCV `[Ca2+]_i` tracking, 32-peptide GPCR pools & sex-specific `fru`/`dsx` social state by 1 ms.

        - In `sex="male"` mode: executes the exact bit-identical Win32-safe CUDAGraph GPU male social stepper.
        - In `sex="female"` mode: executes the female dimorphic `cVA->aSP-g`, `vpoDN`, `SP->DNp13`, `oviIN-|oviDN` & `pC1d/e<->aIPg` overlay.
        """
        eng = self.engine if engine is None else engine
        dt_ms = self.dt_ms

        m_ref = max(0.0, min(1.0, float(mating_refractory)))
        self._last_mating_refractory = m_ref

        if self.sex == "female":
            self._step_female_social_1ms(
                eng,
                male_pheromone=male_pheromone,
                female_pheromone=female_pheromone,
                cva_pheromone=cva_pheromone,
                song_ipi_drive=song_ipi_drive,
                sex_peptide_level=sex_peptide_level,
                egg_load=egg_load,
                substrate_soft_sweet=substrate_soft_sweet,
                substrate_aversive=substrate_aversive,
                crowding_drive=crowding_drive,
                nemuri_level=nemuri_level,
                ovi_cooldown_ms=ovi_cooldown_ms,
                viscera=viscera,
            )
        else:
            sc = self._soc_in_cpu
            sc[0] = max(0.0, min(1.5, float(male_pheromone)))
            sc[1] = max(0.0, min(1.5, float(female_pheromone)))
            sc[2] = max(0.0, min(1.5, float(cva_pheromone)))
            sc[3] = max(0.0, min(1.0, float(mating_drive)))
            sc[4] = m_ref
            sc[5] = 1.0
            self._soc_in_gpu.copy_(sc, non_blocking=True)

            use_cg = False
            if (not self._soc_cg_disabled) and self.device.type == "cuda" and hasattr(eng, "_ext_ge"):
                if self._soc_cg is None or self._soc_cg_eng is not eng:
                    use_cg = self._capture_social_cuda_graph(eng)
                    # Always restore live write_scale=1.0 values even if capture fell back to eager
                    self._soc_in_gpu.copy_(sc, non_blocking=True)
                else:
                    use_cg = True

            if use_cg:
                self._soc_cg.replay()
                if self._soc_exc_idx.numel() > 0 or self._soc_inh_idx.numel() > 0:
                    eng._has_ext_input = True
            else:
                self._run_social_step_gpu(eng)
                if self._soc_exc_idx.numel() > 0 or self._soc_inh_idx.numel() > 0:
                    eng._has_ext_input = True

        self._step_counter += 1
        self._sim_time_ms += dt_ms

        # 3. Periodic O(32 + M_tgt) per-peptide DCV cooperativity release, peptidase decay & GPCR projection
        if (self._step_counter % self.update_interval_ms) == 0:
            ca_e = self.ca_src_hz.index_select(0, self._edge_src_u)
            excess_e = (ca_e - self._edge_ca_thresh).clamp_min_(0.0)
            ex_sq = excess_e * excess_e
            edge_hill = ex_sq / (self._edge_ca_kh2 + ex_sq)

            self.pep_release_rate.zero_()
            edge_contrib = edge_hill * self._edge_src_w
            self.pep_release_rate.scatter_add_(0, self._edge_src_p, edge_contrib)

            c_max = float(self.params["c_max"])
            self.c_pep.mul_(self._q_pep_upd).addcmul_(self._rel_step, self.pep_release_rate).clamp_(0.0, c_max)

            self._recompute_gpcr_projection(eng)
            if return_metrics:
                self._refresh_summary_cache()

        # 4. Contiguous SIMD application of net G_s/G_q (`g_exc_nS`) & G_i/G_o (`g_inh_nS` + GIRK)
        if self._has_active_exc:
            eng._ext_ge.add_(self._full_dg_exc_col)
            eng._has_ext_input = True
        if self._has_active_inh:
            eng._ext_gi.add_(self._full_dg_inh_col)
            if self._has_active_girk_s:
                eng._ext_i_s_pA.add_(self._full_i_girk_s_col)
            if self._has_active_girk_d:
                eng._ext_i_d_pA.add_(self._full_i_girk_d_col)
            eng._has_ext_input = True

        if not return_metrics:
            return {}
        out = dict(self._summary_cache)
        out["sim_time_ms"] = float(self._sim_time_ms)
        return out

    # -----------------------------------------------------------------------
    # Zero-Drift Pickle-Free Serialization (A8 Fix + Backward-Compatible v1.2 Load)
    # -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Serialize complete 32-neuropeptide, GPCR projection, DCV Ca2+ & social state (`0.0` drift)."""
        return {
            "num_neurons": int(self.num_neurons),
            "num_peptides": int(NUM_NEUROPEPTIDES),
            "dt_ms": float(self.dt_ms),
            "update_interval_ms": int(self.update_interval_ms),
            "step_counter": int(self._step_counter),
            "sim_time_ms": float(self._sim_time_ms),
            "c_pep": self.c_pep.detach().cpu().clone(),
            "r_occ": self.r_occ.detach().cpu().clone(),
            "ca_src_hz": self.ca_src_hz.detach().cpu().clone(),
            "pep_release_rate": self.pep_release_rate.detach().cpu().clone(),
            "p1_courtship_state": self.p1_courtship_state.detach().cpu().clone(),
            "p1_aggression_state": self.p1_aggression_state.detach().cpu().clone(),
            "pc1_rate_hz": self._pc1_rate_hz.detach().cpu().clone(),
            "cached_i_girk_tgt": self._cached_i_girk_tgt.detach().cpu().clone(),
            "cached_dg_exc": self._cached_dg_exc.detach().cpu().clone(),
            "cached_dg_inh": self._cached_dg_inh.detach().cpu().clone(),
            "cached_g_girk": self._cached_g_girk.detach().cpu().clone(),
            "full_dg_exc_col": self._full_dg_exc_col.detach().cpu().clone(),
            "full_dg_inh_col": self._full_dg_inh_col.detach().cpu().clone(),
            "full_i_girk_s_col": self._full_i_girk_s_col.detach().cpu().clone(),
            "full_i_girk_d_col": self._full_i_girk_d_col.detach().cpu().clone(),
            "active_flags": torch.tensor(
                [
                    int(self._has_active_exc),
                    int(self._has_active_inh),
                    int(self._has_active_girk_s),
                    int(self._has_active_girk_d),
                ],
                dtype=torch.int8,
            ),
            "song_cpg_state": self.song_cpg_state.detach().cpu().clone(),
            "agg_lunge_state": self.agg_lunge_state.detach().cpu().clone(),
            "cva_ema": self.cva_ema.detach().cpu().clone(),
            "social_aux": torch.tensor(
                [
                    float(self._agg_threat_t.item()),
                    float(self._agg_lunge_t.item()),
                    float(self._last_mating_refractory),
                ],
                dtype=torch.float32,
            ),
            "female_state": torch.from_numpy(self._female_state.copy()).to(dtype=torch.float64),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete 32-neuropeptide, GPCR projection & social state with exact `0.0` drift."""
        if int(state["num_neurons"]) != self.num_neurons:
            raise ValueError(
                f"NeuropeptideGPCRMatrix neuron count mismatch: "
                f"state has {state['num_neurons']}, matrix has {self.num_neurons}"
            )
        if int(state["num_peptides"]) != NUM_NEUROPEPTIDES:
            raise ValueError(
                f"NeuropeptideGPCRMatrix peptide count mismatch: "
                f"state has {state['num_peptides']}, expected {NUM_NEUROPEPTIDES}"
            )
        dev = self.device
        if "update_interval_ms" in state:
            new_upd = max(1, int(state["update_interval_ms"]))
            if new_upd != self.update_interval_ms:
                self.update_interval_ms = new_upd
                dt_upd_s = (self.dt_ms * float(self.update_interval_ms)) / 1000.0
                self._q_pep_upd = torch.exp(-dt_upd_s / torch.clamp(self._tau_decay_s, min=0.1))
                self._rel_step = self._k_rel_s * dt_upd_s

        self.c_pep.copy_(state["c_pep"].to(device=dev, dtype=torch.float32))
        self.r_occ.copy_(state["r_occ"].to(device=dev, dtype=torch.float32))
        self.ca_src_hz.copy_(state["ca_src_hz"].to(device=dev, dtype=torch.float32))
        self.pep_release_rate.copy_(state["pep_release_rate"].to(device=dev, dtype=torch.float32))
        if "p1_courtship_state" in state:
            self.p1_courtship_state.copy_(state["p1_courtship_state"].to(device=dev, dtype=torch.float32))
        else:
            self.p1_courtship_state.zero_()
        if "p1_aggression_state" in state:
            self.p1_aggression_state.copy_(state["p1_aggression_state"].to(device=dev, dtype=torch.float32))
        else:
            self.p1_aggression_state.zero_()
        if "pc1_rate_hz" in state:
            self._pc1_rate_hz.copy_(state["pc1_rate_hz"].to(device=dev, dtype=torch.float32))
        else:
            self._pc1_rate_hz.zero_()
        if "song_cpg_state" in state:
            self.song_cpg_state.copy_(state["song_cpg_state"].to(device=dev, dtype=torch.float32))
        else:
            self.song_cpg_state.zero_()
        if "agg_lunge_state" in state:
            self.agg_lunge_state.copy_(state["agg_lunge_state"].to(device=dev, dtype=torch.float32))
        else:
            self.agg_lunge_state.zero_()
        if "cva_ema" in state:
            self.cva_ema.copy_(state["cva_ema"].to(device=dev, dtype=torch.float32))
        else:
            self.cva_ema.zero_()
        if "social_aux" in state:
            aux = state["social_aux"].detach().cpu().to(dtype=torch.float32).tolist()
            self._agg_threat_t.fill_(float(aux[0]) if len(aux) >= 1 else 0.0)
            self._agg_lunge_t.fill_(float(aux[1]) if len(aux) >= 2 else 0.0)
            self._last_mating_refractory = float(aux[2]) if len(aux) >= 3 else 0.0
        else:
            self._agg_threat_t.zero_()
            self._agg_lunge_t.zero_()
            self._last_mating_refractory = 0.0

        if "female_state" in state:
            f_arr = state["female_state"].detach().cpu().to(dtype=torch.float64).numpy().reshape(-1)
            self._female_state.fill(0.0)
            n_copy = min(len(f_arr), len(self._female_state))
            self._female_state[:n_copy] = f_arr[:n_copy]
        else:
            self._female_state.fill(0.0)

        self._step_counter = int(state["step_counter"])
        self._sim_time_ms = float(state["sim_time_ms"])

        if "full_dg_exc_col" in state and "full_dg_inh_col" in state:
            # Exact v1.3 zero-drift restore: do NOT call _recompute_gpcr_projection() early!
            self._full_dg_exc_col.copy_(state["full_dg_exc_col"].to(device=dev, dtype=torch.float32))
            self._full_dg_inh_col.copy_(state["full_dg_inh_col"].to(device=dev, dtype=torch.float32))
            if "full_i_girk_s_col" in state:
                self._full_i_girk_s_col.copy_(state["full_i_girk_s_col"].to(device=dev, dtype=torch.float32))
            else:
                self._full_i_girk_s_col.zero_()
            if "full_i_girk_d_col" in state:
                self._full_i_girk_d_col.copy_(state["full_i_girk_d_col"].to(device=dev, dtype=torch.float32))
            else:
                self._full_i_girk_d_col.zero_()
            if "cached_dg_exc" in state:
                self._cached_dg_exc.copy_(state["cached_dg_exc"].to(device=dev, dtype=torch.float32))
            if "cached_dg_inh" in state:
                self._cached_dg_inh.copy_(state["cached_dg_inh"].to(device=dev, dtype=torch.float32))
            if "cached_g_girk" in state:
                self._cached_g_girk.copy_(state["cached_g_girk"].to(device=dev, dtype=torch.float32))
            if "cached_i_girk_tgt" in state:
                self._cached_i_girk_tgt.copy_(state["cached_i_girk_tgt"].to(device=dev, dtype=torch.float32))
            if "active_flags" in state:
                fl = state["active_flags"].detach().cpu().tolist()
                self._has_active_exc = bool(fl[0])
                self._has_active_inh = bool(fl[1])
                self._has_active_girk_s = bool(fl[2])
                self._has_active_girk_d = bool(fl[3])
            else:
                self._has_active_exc = bool(float(self._full_dg_exc_col.abs().max().item()) > 0.0)
                self._has_active_inh = bool(float(self._full_dg_inh_col.abs().max().item()) > 0.0)
                self._has_active_girk_s = bool(float(self._full_i_girk_s_col.abs().max().item()) > 0.0)
                self._has_active_girk_d = bool(float(self._full_i_girk_d_col.abs().max().item()) > 0.0)
        else:
            # Legacy v1.2 checkpoint fallback (no cached projection columns)
            saved_girk = (
                state["cached_i_girk_tgt"].to(device=dev, dtype=torch.float32)
                if "cached_i_girk_tgt" in state
                else None
            )
            self._recompute_gpcr_projection(saved_i_girk_tgt=saved_girk)
        self._refresh_summary_cache()


__all__ = [
    "NEUROPEPTIDE_DEFAULTS",
    "NUM_NEUROPEPTIDES",
    "PEPTIDE_CATALOG_32",
    "PEPTIDE_NAMES_32",
    "PEPTIDE_NAME_TO_ID",
    "NeuropeptideGPCRMatrix",
    "NeuropeptideSpec",
]
