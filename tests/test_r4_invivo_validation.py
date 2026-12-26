"""Quantitative *In Vivo* Wet-Lab Validation Scorecard for FlyNet v1.4.0 (Benchmarks B11-B20).

Evaluates FlyNet v1.4.0 (`preset="lite_6k"`, `device="cpu"`, `seed=42`) directly against
published *Drosophila melanogaster* *in vivo* numerical tolerance bands across 10 expanded
whole-organism circuit domains (40 quantitative sub-metrics), complementing B1-B10 in
`tests/test_r3_invivo_validation.py` (84 total sub-metrics across 20 benchmarks):

  - **B11**: 3D Spatial Neuromodulation Length Scales (`DA`, `dDAT` KO, `NO`, `OA`, `EG` barrier & conservation)
             (Cragg & Rice *TINS* 2004; Cohn *Cell* 2015; Aso *eLife* 2019; Shin & Venton 2020)
  - **B12**: Developmental Individuality & Handedness (KC claw diversity, turn handedness, DCN fixation, E/I & .npz)
             (Caron *Nature* 2013; Buchanan *PNAS* 2015; Linneweber *Science* 2020)
  - **B13**: SEZ Cibarial CPG & DN-AN Coordination (`~6 Hz` pump, `MN12`/`MN11` anti-phase, viscosity, `Hugin`/`Foxglove`)
             (Manzo *PNAS* 2012; Yapici *Cell* 2016; Braun *Nature* 2024; Sapkal *Nature* 2024)
  - **B14**: Gut EE Macronutrients & Nemuri Immune Sleep (sugar/protein index, `ee_tk`, `Toll`/`IMD`, `Nemuri`/`Upd3`)
             (Lemaitre & Hoffmann 2007; Kuo & Williams *Sleep* 2014; Steck *eLife* 2018; Toda *Science* 2019)
  - **B15**: Adult Endocrinology & Thermal Limits (`JH -> Or47b`, `20E -> Orb2`, chill-coma CCRT, `Hsp70` `CTmax`)
             (Krebs & Feder *J. Insect Physiol.* 1998; Ishimoto *PNAS* 2009; MacMillan *JEB* 2015; Lin *Neuron* 2016)
  - **B16**: Hill Force-Velocity, Weis-Fogh Clap-and-Fling, 3-Axis Gaze & 13-aMN Antennae
             (Hill 1938; Lehmann *JEB* 2005; Azevedo *eLife* 2020; Cellini & Mongeau *PNAS* 2020; Suver *Curr. Biol.* 2023)
  - **B17**: Female Sexually Dimorphic Courtship, Rejection, Oviposition & Aggression
             (Yapici *Nature* 2008; Kohl *Cell* 2013; Schretter *eLife* 2020; Wang *Nature* 2020, 2021)
  - **B18**: 3D Ethology Arena & Two-Fly Social Dyad (RGB+UV raycaster, looming GF, `1/r^3` acoustics/plume, dyads)
             (Bennet-Clark 1999; Klapoetke *Nature* 2017; Demir *eLife* 2020; Hindmarsh Sten *Nature* 2021)
  - **B19**: Emergent `ER5` Slow-Wave Sleep & Stage-2 `SHY` Homeostasis (`0.7-1.1 Hz`, `TuBu->ExR1`, `SHY`, `Orb2`)
             (Bushey *Science* 2011; Majumdar *Cell* 2012; Donlea *Neuron* 2018; Raccuglia *Curr. Biol.* 2019)
  - **B20**: `Dm9` Color Constancy, Skylight Compass & Defensive Choice (`von Kries`, UV/Green CX, `LC9/LC31`, `DNp09`)
             (Zacarias *Nat. Commun.* 2018; Sancer *Curr. Biol.* 2019; Warren *JEB* 2019; Heath *Curr. Biol.* 2020)

Usage:
  - Standard regression run (never modifies `docs/VALIDATION.md`):
      `pytest tests/test_r3_invivo_validation.py tests/test_r4_invivo_validation.py -v`
  - Run all 20 benchmarks (B1-B20) and regenerate unified `docs/VALIDATION.md`:
      `python tests/test_r4_invivo_validation.py --write-docs`
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable

import mujoco
import numpy as np
import pytest
import torch

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_r3_invivo_validation import (
    DEVICE,
    PRESET,
    SEED,
    ScorecardCollector,
    _detach_dendrites,
    _make_base_engine,
)

from flynet import FlyConfig, FlyNet
from flynet.core.dendritic_3d_cables import MultiBranchDendriticTree
from flynet.core.glia_metabolism_sleep import (
    GliaMetabolismSleepEngine,
    REGION_NAME_TO_ID,
)
from flynet.core.individuality import (
    IndividualityConfig,
    apply_developmental_variability,
)
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import MushroomBody5Zone
from flynet.core.neuropeptide_matrix import NeuropeptideGPCRMatrix
from flynet.core.pan_cns_plasticity import PanCNSPlasticity
from flynet.core.spatial_neuromod import (
    NUM_SPECIES,
    SPECIES_NAMES,
    SpatialNeuromodConfig,
    SpatialNeuromodulatorGrid,
)
from flynet.core.viscera_endocrine_circadian import VisceraEndocrineCircadianEngine
from flynet.data.loader import load_preset_tables
from flynet.inputs.audition import HopfStereoAristaPort
from flynet.inputs.vision import CompoundEyeVisionPort, VisionConfig
from flynet.inputs.world_and_rl import BIOLOGICAL_ODOR_PROFILES, WorldAndNaturalRLPort
from flynet.outputs.dn_direct import DirectDNNeuralInterfacePort
from flynet.outputs.mujoco_body import (
    MuJoCoFlyBodyPort,
    hill_force_length,
    hill_force_velocity,
)
from flynet.worlds import (
    Arena3DConfig,
    ConspecificBody,
    DyadConfig,
    FlyArena3D,
    FlyPose3D,
    FoodPatch,
    TwoFlyDyad,
    VisualLandmark,
    WingBioacousticsSynth,
    render_eye_frame,
)


# ---------------------------------------------------------------------------
# Shared Helpers & Module Fixtures
# ---------------------------------------------------------------------------


def _circ_abs_diff_deg(a_deg: float, b_deg: float) -> float:
    return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _odor_upn_drive(tp: np.ndarray, odor_name: str, gain_ns: float) -> tuple[np.ndarray, np.ndarray]:
    prof = BIOLOGICAL_ODOR_PROFILES[odor_name]
    idx_list: list[int] = []
    val_list: list[float] = []
    for i, ct in enumerate(tp):
        if "_" in ct and ct.endswith(("adPN", "lPN", "ilPN", "lvPN", "l2PN", "ivPN")):
            glom = ct.split("_", 1)[0]
            if glom in prof and prof[glom] > 0.0:
                idx_list.append(i)
                val_list.append(gain_ns * float(prof[glom]))
    return np.array(idx_list, dtype=np.int64), np.array(val_list, dtype=np.float32)


def _count_opto_spikes(fly: FlyNet, key: str) -> int:
    data = fly.opto.get_probe_data(key)
    return int(round(float(np.sum(data["spikes"])) * int(data["n_targets"])))


@pytest.fixture(scope="module")
def shared_engine() -> MaleCNSEngine:
    return _make_base_engine()


@pytest.fixture(scope="module")
def scorecard() -> ScorecardCollector:
    return ScorecardCollector()


# ---------------------------------------------------------------------------
# B11: 3D Spatial Neuromodulation Length Scales (DA, dDAT KO, NO, OA, EG)
# ---------------------------------------------------------------------------


def test_b11_3d_spatial_neuromodulation_length_scales(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B11: DA decay scale, dDAT KO broadening, NO diffusion & EG insensitivity, OA volume transmission & conservation."""
    t0 = time.perf_counter()
    bid = "B11"
    domain = "3D Spatial Neuromodulation"
    cite = "Cragg & Rice (2004); Cohn (2015); Aso (eLife 2019); Shin & Venton (2020)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    eng.reset_state()
    glia = GliaMetabolismSleepEngine(eng)
    # dt_ms=5.0 stays far inside FTCS stability (CFL < 0.03 << 0.50) and converges 20 s steady state rapidly on CPU
    grid = SpatialNeuromodulatorGrid(eng, SpatialNeuromodConfig(dt_ms=5.0))
    src_v = grid.voxel_index_brain(11, 1, 3)
    if not bool(grid.tissue_mask_np[src_v]):
        mb_vox = np.nonzero(
            grid.tissue_mask_np[: grid.n_brain_voxels]
            & (grid.voxel_region_id_np[: grid.n_brain_voxels] == REGION_NAME_TO_ID["MB_L"])
        )[0]
        src_v = int(mb_vox[len(mb_vox) // 2])

    b_xyz = grid.voxel_centers_um_np[: grid.n_brain_voxels]
    dists = np.linalg.norm(b_xyz - grid.voxel_centers_um_np[src_v][None, :], axis=1)
    t_mask = grid.tissue_mask_np[: grid.n_brain_voxels]
    cx_mask = t_mask & (grid.voxel_region_id_np[: grid.n_brain_voxels] == REGION_NAME_TO_ID["CX"])

    def _run_probe(ddat: float, eg_val: float, steps: int) -> dict[str, dict[str, float]]:
        grid.reset_state()
        grid.ddat_scale = float(ddat)
        glia.eg_barrier.fill_(float(eg_val))
        src_in = torch.full((NUM_SPECIES,), 0.001, dtype=torch.float32, device=grid.device)
        for _ in range(steps):
            grid.c_grid[src_v].add_(src_in)
            grid.step_1ms(eng, glia=glia, enable_release=False, enable_clearance=True)
        c_b = grid.c_grid[: grid.n_brain_voxels].detach().cpu().numpy()
        out: dict[str, dict[str, float]] = {}
        for sid, snm in enumerate(SPECIES_NAMES):
            cs = c_b[:, sid]
            c0 = float(cs[src_v])
            r_mean = float((dists[t_mask] * cs[t_mask]).sum() / (float(cs[t_mask].sum()) + 1e-12))
            fm = t_mask & (dists >= 30.0) & (dists <= 180.0) & (cs > 1e-10)
            slope = float(np.polyfit(dists[fm], np.log(dists[fm] * cs[fm]), 1)[0])
            ell = -1.0 / slope if slope < -1e-6 else 999.0
            out[snm] = {
                "ell_um": ell,
                "r_mean_um": r_mean,
                "cx_ratio": float(cs[cx_mask].mean() / max(c0, 1e-12)),
            }
        return out

    wt = _run_probe(ddat=1.0, eg_val=1.0, steps=4000)      # 20.0 s steady state
    ddat_ko = _run_probe(ddat=0.05, eg_val=1.0, steps=3000) # 15.0 s dDAT blockade
    eg_abl = _run_probe(ddat=1.0, eg_val=0.15, steps=3000)  # 15.0 s EG glial-barrier ablation

    # (a) DA spatial decay length scale (~10-15 um compartment-restricted)
    da_ell = wt["DA"]["ell_um"]
    p_da = 8.0 <= da_ell <= 20.0
    scorecard.record(
        bid, domain, "Dopamine (DA) compartment-restricted decay length lambda_DA",
        "Cragg & Rice (2004); Shin & Venton (2020)", "~10-15 um", "[8.0, 20.0] um",
        f"{da_ell:.2f} um", p_da,
    )

    # (b) dDAT knockout (0.05x) spillover broadening (> 3.0x mean radius & > 5.0x CX spillover)
    ddat_rm_fold = ddat_ko["DA"]["r_mean_um"] / max(wt["DA"]["r_mean_um"], 1e-9)
    ddat_cx_fold = ddat_ko["DA"]["cx_ratio"] / max(wt["DA"]["cx_ratio"], 1e-12)
    p_ddat = (ddat_rm_fold > 3.0) and (ddat_cx_fold > 5.0)
    scorecard.record(
        bid, domain, "dDAT knockout (0.05x) DA spatial broadening (r_mean & CX spillover)",
        "Cohn et al. (Cell 2015); Shin & Venton (2020)", "> 3x spillover expansion", "r_mean > 3.0x, CX > 5.0x",
        f"r_mean {ddat_rm_fold:.2f}x ({wt['DA']['r_mean_um']:.1f}->{ddat_ko['DA']['r_mean_um']:.1f} um), CX {ddat_cx_fold:.1f}x",
        p_ddat,
    )

    # (c) NO longer diffusion radius (~35-60 um) & minimal EG barrier sensitivity vs monoamine DA
    no_ell = wt["NO"]["ell_um"]
    eg_no_fold = eg_abl["NO"]["cx_ratio"] / max(wt["NO"]["cx_ratio"], 1e-12)
    eg_da_fold = eg_abl["DA"]["cx_ratio"] / max(wt["DA"]["cx_ratio"], 1e-12)
    p_no = (25.0 <= no_ell <= 65.0) and (no_ell > 2.0 * da_ell) and (eg_no_fold < 1.25) and (eg_da_fold > 2.5)
    scorecard.record(
        bid, domain, "Nitric Oxide (NO) diffusion radius & EG barrier insensitivity vs DA",
        "Aso et al. (eLife 2019)", "~35-60 um; lipophilic gas bypasses EG", "[25, 65] um; EG_NO < 1.25x, EG_DA > 2.5x",
        f"lambda_NO={no_ell:.1f} um, EG_NO={eg_no_fold:.2f}x vs EG_DA={eg_da_fold:.2f}x", p_no,
    )

    # (d) OA broad volume transmission (>> DA) & 1,000-step heterogeneous-EG mass conservation (< 1e-4)
    oa_rm = wt["OA"]["r_mean_um"]
    da_rm = wt["DA"]["r_mean_um"]
    oa_da_ratio = oa_rm / max(da_rm, 1e-9)

    grid_cons = SpatialNeuromodulatorGrid(eng, SpatialNeuromodConfig(dt_ms=1.0))
    glia.eg_barrier.copy_(torch.linspace(0.15, 1.0, 16, device=eng.device))
    v_vnc = int(grid_cons._vnc_tissue_lin[len(grid_cons._vnc_tissue_lin) // 2])
    for sp in SPECIES_NAMES:
        grid_cons.inject_voxel_source(src_v, sp, 1.25)
        grid_cons.inject_voxel_source(v_vnc, sp, 0.85)
    m_b0 = grid_cons.c_grid[: grid_cons.n_brain_voxels].sum(dim=0).clone()
    m_v0 = grid_cons.c_grid[grid_cons.n_brain_voxels :].sum(dim=0).clone()
    for _ in range(1000):
        grid_cons.step_1ms(eng, glia=glia, enable_release=False, enable_clearance=False)
    m_b1 = grid_cons.c_grid[: grid_cons.n_brain_voxels].sum(dim=0)
    m_v1 = grid_cons.c_grid[grid_cons.n_brain_voxels :].sum(dim=0)
    mass_err = max(
        float(((m_b1 - m_b0).abs() / m_b0).max().item()),
        float(((m_v1 - m_v0).abs() / m_v0).max().item()),
    )
    p_oa_mass = (oa_da_ratio > 2.5) and (oa_rm > wt["5-HT"]["r_mean_um"]) and (mass_err < 1e-4)
    scorecard.record(
        bid, domain, "Octopamine (OA) volume radius vs DA & 1,000-step EG mass conservation",
        "Suver (2012); Cragg & Rice (2004)", "OA >> DA; exact conservative PDE", "OA/DA > 2.5x, rel_err < 1e-4",
        f"OA/DA={oa_da_ratio:.1f}x ({oa_rm:.1f} vs {da_rm:.1f} um), err={mass_err:.2e}", p_oa_mass,
    )

    scorecard.finish_benchmark(
        bid, "test_b11_3d_spatial_neuromodulation_length_scales", domain, cite, time.perf_counter() - t0
    )

    assert p_da, f"B11a DA length scale out of [8, 20] um: {da_ell:.2f}"
    assert p_ddat, f"B11b dDAT broadening failed: r_mean={ddat_rm_fold:.2f}x, CX={ddat_cx_fold:.1f}x"
    assert p_no, f"B11c NO radius/EG failed: ell={no_ell:.1f}, eg_NO={eg_no_fold:.2f}x, eg_DA={eg_da_fold:.2f}x"
    assert p_oa_mass, f"B11d OA/mass failed: OA/DA={oa_da_ratio:.2f}x, err={mass_err:.2e}"


# ---------------------------------------------------------------------------
# B12: Developmental Individuality & Handedness (Caron 2013; Buchanan 2015; Linneweber 2020)
# ---------------------------------------------------------------------------


def test_b12_developmental_individuality_and_handedness(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
    tmp_path: Path,
) -> None:
    """B12: KC odor diversity, persistent turn handedness, DCN fixation variability, E/I & 0.0-drift .npz."""
    t0 = time.perf_counter()
    bid = "B12"
    domain = "Developmental Individuality & Handedness"
    cite = "Caron (Nature 2013); Buchanan (PNAS 2015); Linneweber (Science 2020)"
    scorecard.begin_benchmark()

    del shared_engine  # B12 mutates structural connectome tables per individual; use isolated engine
    baseline_tables, _ = load_preset_tables(PRESET)
    tp = baseline_tables["cell_types"].astype(str)
    sd = baseline_tables["sides"].astype(str)

    eng = MaleCNSEngine(preset=PRESET, device=DEVICE, seed=17, enable_ou_noise=True)
    tree = MultiBranchDendriticTree(eng, topology="4p4d")
    eng._dendrite_tree = tree

    # (a) Within-fly vs across-fly KC odor cosine similarity (Caron et al. Nature 2013)
    kc_idx = np.where([x.startswith("KC") for x in tp])[0]
    kc_t = torch.from_numpy(kc_idx).long()
    acv_idx, acv_g = _odor_upn_drive(tp, "apple_cider_vinegar", gain_ns=1.95)
    cfg_rew = IndividualityConfig(
        enable_pn_kc_rewiring=True,
        enable_synaptic_cv=False,
        enable_biophysics_cv=False,
        enable_lr_handedness=False,
        enable_dcn_visual_asym=False,
    )

    def _run_kc_counts(runtime_seed: int, steps: int = 80) -> np.ndarray:
        eng.reset_state(seed=runtime_seed)
        tree.reset_state()
        counts = np.zeros(len(kc_idx), dtype=np.float64)
        for _ in range(steps):
            eng.add_external_conductance(acv_idx, g_exc_nS=acv_g)
            tree.step_1ms(eng, return_metrics=False)
            eng.step_1ms()
            counts += eng.last_spikes.index_select(0, kc_t).numpy()
        return counts

    kc_seeds = [201, 202, 203, 204, 205, 206]
    ep1_kc: list[np.ndarray] = []
    ep2_kc: list[np.ndarray] = []
    for s in kc_seeds:
        apply_developmental_variability(eng, individual_seed=s, config=cfg_rew, baseline_tables=baseline_tables)
        ep1_kc.append(_run_kc_counts(17))
        ep2_kc.append(_run_kc_counts(83))
    within_cos = float(np.mean([_cosine_sim(ep1_kc[i], ep2_kc[i]) for i in range(len(kc_seeds))]))
    across_cos = float(
        np.mean(
            [
                _cosine_sim(ep1_kc[i], ep1_kc[j])
                for i in range(len(kc_seeds))
                for j in range(i + 1, len(kc_seeds))
            ]
        )
    )
    p_kc = (within_cos >= 0.85) and (across_cos <= 0.45) and ((within_cos - across_cos) >= 0.45)
    scorecard.record(
        bid, domain, "Within-fly vs across-fly KC odor representation cosine",
        "Caron et al. (Nature 2013)", "Random calyx claw sampling (within >> across)",
        "within >= 0.85, across <= 0.45",
        f"within={within_cos:.3f} vs across={across_cos:.3f} (diff={within_cos - across_cos:+.3f})", p_kc,
    )

    # Detach 3D dendrites for fast population-level behavioral assays (b) & (c)
    _detach_dendrites(eng)

    # (b) Persistent turning handedness test-retest correlation (Buchanan et al. PNAS 2015)
    pfl3_idx = np.where(tp == "PFL3")[0]
    lal_idx = np.where([x.startswith("LAL") for x in tp])[0]
    steer_idx = np.concatenate([pfl3_idx, lal_idx])
    steer_g = np.concatenate(
        [np.full(len(pfl3_idx), 2.5, dtype=np.float32), np.full(len(lal_idx), 0.7, dtype=np.float32)]
    )
    dn_port = DirectDNNeuralInterfacePort(eng)

    def _run_turn_ep(runtime_seed: int, steps: int = 140) -> float:
        eng.reset_state(seed=runtime_seed)
        dn_port.reset()
        turns: list[float] = []
        for step in range(steps):
            eng.add_external_conductance(steer_idx, g_exc_nS=steer_g)
            eng.step_1ms()
            out = dn_port.step_1ms(eng.last_spikes)
            if step >= 30:
                turns.append(float(out.turn))
        return float(np.mean(turns))

    h_ep1: list[float] = []
    h_ep2: list[float] = []
    ei_maes: list[float] = []
    for s in range(1000, 1012):
        rep = apply_developmental_variability(eng, individual_seed=s, baseline_tables=baseline_tables)
        ei_maes.append(rep.ei_log_mae)
        h_ep1.append(_run_turn_ep(11))
        h_ep2.append(_run_turn_ep(97))
    hand_r = float(np.corrcoef(h_ep1, h_ep2)[0, 1])
    hand_mean = float(np.mean(0.5 * (np.asarray(h_ep1) + np.asarray(h_ep2))))
    p_hand = (hand_r >= 0.70) and (abs(hand_mean) < 0.05)
    scorecard.record(
        bid, domain, "Persistent turn handedness test-retest correlation (N=12 flies)",
        "Buchanan et al. (PNAS 2015)", "Persistent individual bias, ~0 pop mean",
        "r >= 0.70, abs(pop_mean) < 0.05",
        f"r={hand_r:.3f}, pop_mean={hand_mean:+.4f}", p_hand,
    )

    # (c) DCN/VPN visual stripe-fixation idiosyncrasy (Linneweber et al. Science 2020)
    vf_idx = np.where([x.startswith(("LC10", "LC12", "LC15", "MeTu")) for x in tp])[0]
    tgt_l = np.where([x.startswith(("TuBu", "AOTU", "LAL")) and s == "L" for x, s in zip(tp, sd)])[0]
    tgt_r = np.where([x.startswith(("TuBu", "AOTU", "LAL")) and s == "R" for x, s in zip(tp, sd)])[0]
    tgt_l_t = torch.from_numpy(tgt_l).long()
    tgt_r_t = torch.from_numpy(tgt_r).long()
    cfg_dcn = IndividualityConfig(
        enable_pn_kc_rewiring=False,
        enable_synaptic_cv=False,
        enable_biophysics_cv=False,
        enable_lr_handedness=False,
        enable_dcn_visual_asym=True,
    )
    dcn_ep1: list[float] = []
    dcn_ep2: list[float] = []
    dcn_deltas: list[float] = []
    for s in range(2000, 2008):
        rep = apply_developmental_variability(eng, individual_seed=s, config=cfg_dcn, baseline_tables=baseline_tables)
        dcn_deltas.append(rep.delta_dcn_asym)
        for ep_i, r_seed in enumerate((31, 73)):
            eng.reset_state(seed=r_seed)
            cl = cr = 0.0
            for step in range(130):
                eng.add_external_current_pA(vf_idx, 180.0)
                eng.step_1ms()
                if step >= 20:
                    cl += float(eng.last_spikes.index_select(0, tgt_l_t).sum().item())
                    cr += float(eng.last_spikes.index_select(0, tgt_r_t).sum().item())
            rl = cl / max(1, len(tgt_l))
            rr = cr / max(1, len(tgt_r))
            ai = (rr - rl) / (rr + rl + 1e-6)
            (dcn_ep1 if ep_i == 0 else dcn_ep2).append(ai)
    dcn_r = float(np.corrcoef(dcn_ep1, dcn_ep2)[0, 1])
    dcn_delta_r = float(np.corrcoef(dcn_deltas, 0.5 * (np.asarray(dcn_ep1) + np.asarray(dcn_ep2)))[0, 1])
    p_dcn = (dcn_r >= 0.70) and (dcn_delta_r >= 0.75)
    scorecard.record(
        bid, domain, "DCN/VPN visual stripe-fixation variability (test-retest & asym r)",
        "Linneweber et al. (Science 2020)", "Persistent wiring-driven visual bias",
        "r_retest >= 0.70, r_asym >= 0.75",
        f"r_retest={dcn_r:.3f}, r_asym={dcn_delta_r:.3f}", p_dcn,
    )

    # (d) E/I conductance conservation (log_MAE < 0.05) & exact 0.0 cross-seed pickle-free .npz drift
    max_ei_mae = float(np.max(ei_maes))
    fly_ind = FlyNet(
        preset=PRESET,
        body="dn_direct",
        device=DEVICE,
        seed=SEED,
        step_ms=1,
        individual_seed=777,
        enable_glia_sleep=False,
        enable_viscera_endocrine=False,
        enable_neuropeptides=False,
    )
    for _ in range(27):
        fly_ind.step(step_ms=1, odor={"apple_cider_vinegar": 0.5})
    ckpt_path = tmp_path / "b12_ind_777_prime27.npz"
    fly_ind.save(ckpt_path)
    with np.load(ckpt_path, allow_pickle=False) as z:
        assert all(z[k].dtype != object for k in z.files)
        assert "ind__seed" in z.files

    fly_cross = FlyNet(
        preset=PRESET,
        body="dn_direct",
        device=DEVICE,
        seed=SEED + 55,
        step_ms=1,
        individual_seed=None,
        enable_glia_sleep=False,
        enable_viscera_endocrine=False,
        enable_neuropeptides=False,
    )
    fly_cross.load(ckpt_path)
    max_drift = 0.0
    for _ in range(10):
        ra = fly_ind.step(step_ms=1, odor={"apple_cider_vinegar": 0.5})
        rb = fly_cross.step(step_ms=1, odor={"apple_cider_vinegar": 0.5})
        max_drift = max(
            max_drift,
            float((fly_ind.engine.v_dend_mV - fly_cross.engine.v_dend_mV).abs().max().item()),
            float((fly_ind.engine.v_siz_mV - fly_cross.engine.v_siz_mV).abs().max().item()),
            float((fly_ind.engine.w_tri_gpu.values() - fly_cross.engine.w_tri_gpu.values()).abs().max().item()),
            abs(float(ra.telemetry.total_spikes - rb.telemetry.total_spikes)),
        )
    p_ei_ckpt = (max_ei_mae < 0.05) and (max_drift == 0.0)
    scorecard.record(
        bid, domain, "E/I conductance conservation & cross-seed pickle-free .npz drift",
        "Caron (2013); FlyNet v1.4.0", "Conserved E/I ratio & exact reproducibility",
        "ei_log_mae < 0.05, .npz drift == 0.0",
        f"max_ei_log_mae={max_ei_mae:.5f}, max_drift={max_drift:.1f}", p_ei_ckpt,
    )

    scorecard.finish_benchmark(
        bid, "test_b12_developmental_individuality_and_handedness", domain, cite, time.perf_counter() - t0
    )

    assert p_kc, f"B12a KC diversity failed: within={within_cos:.3f}, across={across_cos:.3f}"
    assert p_hand, f"B12b handedness failed: r={hand_r:.3f}, mean={hand_mean:+.4f}"
    assert p_dcn, f"B12c DCN fixation failed: r={dcn_r:.3f}, delta_r={dcn_delta_r:.3f}"
    assert p_ei_ckpt, f"B12d E/I or checkpoint failed: mae={max_ei_mae:.5f}, drift={max_drift}"


# ---------------------------------------------------------------------------
# B13: SEZ Cibarial CPG & DN-AN Coordination (Manzo 2012; Braun/Sapkal 2024)
# ---------------------------------------------------------------------------


def test_b13_sez_cibarial_cpg_and_dn_an_coordination(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B13: Hungry sucrose ~6 Hz pump, MN12/MN11 anti-phase, viscosity slowdown, Hugin/Piezo & Foxglove/Bluebell."""
    t0 = time.perf_counter()
    bid = "B13"
    domain = "SEZ Cibarial CPG & DN-AN Coordination"
    cite = "Manzo (PNAS 2012); Yapici (Cell 2016); Braun & Sapkal (Nature 2024)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    visc = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0, initial_hunger=0.80)

    # (a) & (b) Hungry sucrose cibarial pump frequency (~5-7 Hz) & live MN12 vs MN11 anti-phase correlation
    eng.reset_state()
    visc.reset_state()
    mn11_tr: list[float] = []
    mn12_tr: list[float] = []
    for i in range(950):
        visc.step_1ms(eng, sugar_input=0.90, food_hardness=0.15, return_metrics=False)
        eng.step_1ms()
        if i >= 200:
            mn11_tr.append(visc.mn11_rate_hz)
            mn12_tr.append(visc.mn12_rate_hz)
    pump_hz_lo = visc.cibarial_pump_hz
    corr_12_11 = float(np.corrcoef(mn12_tr, mn11_tr)[0, 1])

    p_hz = 5.0 <= pump_hz_lo <= 7.0
    p_anti = corr_12_11 < -0.35
    scorecard.record(
        bid, domain, "Hungry sucrose SEZ cibarial pumping frequency",
        "Manzo et al. (PNAS 2012)", "~5-7 Hz (stereotyped ~6 Hz)", "[5.0, 7.0] Hz",
        f"{pump_hz_lo:.2f} Hz", p_hz,
    )
    scorecard.record(
        bid, domain, "Live MN12 (fill) vs MN11 (empty) anti-phase correlation",
        "Manzo et al. (PNAS 2012)", "Reciprocal anti-phase half-center", "Pearson r < -0.35",
        f"r = {corr_12_11:+.3f}", p_anti,
    )

    # (c) Viscosity-dependent pumping slowdown (food_hardness 0.55 vs 0.15 -> >= 15% Hz drop)
    eng.reset_state()
    visc.reset_state()
    for _ in range(950):
        visc.step_1ms(eng, sugar_input=0.90, food_hardness=0.55, return_metrics=False)
        eng.step_1ms()
    pump_hz_hi = visc.cibarial_pump_hz
    visc_drop_pct = 100.0 * (pump_hz_lo - pump_hz_hi) / max(pump_hz_lo, 1e-6)
    p_visc = visc_drop_pct >= 15.0
    scorecard.record(
        bid, domain, "High-viscosity cibarial pump frequency slowdown",
        "Manzo et al. (PNAS 2012)", "20-45% drop via prolonged fill phase", ">= 15.0% reduction",
        f"-{visc_drop_pct:.1f}% ({pump_hz_lo:.2f} -> {pump_hz_hi:.2f} Hz)", p_visc,
    )

    # (d) Full-crop Hugin/Piezo satiety shutoff & Foxglove/Bluebell -> BDN2 walking suppression (>= 50%)
    eng.reset_state()
    visc.reset_state()
    visc._crop_volume_nL = 850.0
    for _ in range(350):
        visc.step_1ms(eng, sugar_input=0.90, food_hardness=0.15, return_metrics=False)
        eng.step_1ms()
    pump_hz_full = visc.cibarial_pump_hz
    sat_full = visc.hugin_satiety_shutoff

    bdn2_idx = eng.resolve_indices(("BDN2", "DNg100"))
    fg_bb_idx = np.unique(
        np.concatenate([eng.resolve_indices(q) for q in ("DN_Foxglove", "DN_Bluebell") if len(eng.resolve_indices(q)) > 0])
    )
    assert len(bdn2_idx) >= 2 and len(fg_bb_idx) >= 2

    def _measure_bdn2(with_walkoff: bool) -> float:
        eng.reset_state()
        sp_sum = 0.0
        for i in range(250):
            eng.add_external_conductance(bdn2_idx, g_exc_nS=1.8)
            if with_walkoff:
                eng.add_external_conductance(fg_bb_idx, g_exc_nS=6.0)
            sp = eng.step_1ms()
            if i >= 50:
                sp_sum += float(sp[bdn2_idx].mean().item())
        return sp_sum / 0.20

    bdn2_base = _measure_bdn2(False)
    bdn2_sup = _measure_bdn2(True)
    bdn2_drop_pct = 100.0 * (bdn2_base - bdn2_sup) / max(bdn2_base, 1e-6)
    p_shut_walk = (sat_full >= 0.70) and (pump_hz_full <= 0.15 * pump_hz_lo) and (bdn2_drop_pct >= 50.0)
    scorecard.record(
        bid, domain, "Full-crop Hugin/Piezo shutoff & Foxglove/Bluebell -> BDN2 suppression",
        "Yapici (2016); Braun & Sapkal (Nature 2024)", "Complete satiety stop; Walk-OFF halts BDN2",
        "shutoff >= 0.70, pump <= 15%, BDN2 drop >= 50%",
        f"shutoff={sat_full:.2f}, pump={pump_hz_full:.2f} Hz, BDN2 -{bdn2_drop_pct:.1f}% ({bdn2_base:.1f}->{bdn2_sup:.1f} Hz)",
        p_shut_walk,
    )

    scorecard.finish_benchmark(
        bid, "test_b13_sez_cibarial_cpg_and_dn_an_coordination", domain, cite, time.perf_counter() - t0
    )

    assert p_hz, f"B13a pump Hz out of [5, 7]: {pump_hz_lo:.2f}"
    assert p_anti, f"B13b MN12/MN11 anti-phase correlation >= -0.35: {corr_12_11:+.3f}"
    assert p_visc, f"B13c viscosity slowdown < 15%: {visc_drop_pct:.1f}%"
    assert p_shut_walk, f"B13d satiety/Walk-OFF failed: sat={sat_full:.2f}, hz={pump_hz_full:.2f}, bdn2_drop={bdn2_drop_pct:.1f}%"


# ---------------------------------------------------------------------------
# B14: Gut EE Macronutrients & Nemuri Immune Sleep
# ---------------------------------------------------------------------------


def test_b14_gut_ee_macronutrients_and_nemuri_immune_sleep(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B14: Macronutrient preference & gut ee_tk decoupling, Toll/IMD selectivity, Nemuri/Upd3, sleep clearance."""
    t0 = time.perf_counter()
    bid = "B14"
    domain = "Gut EE Macronutrients & Nemuri Sleep"
    cite = "Lemaitre & Hoffmann (2007); Kuo & Williams (2014); Steck (2018); Toda (Science 2019)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    visc = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0)
    pep = NeuropeptideGPCRMatrix(eng, dt_ms=1.0)
    glia = GliaMetabolismSleepEngine(eng, dt_ms=1.0)

    # (a) Sugar-starved (-) vs protein-starved (+) macronutrient preference & gut ee_tk decoupled from brain Tk
    visc.reset_state()
    visc.set_hunger(0.85)
    visc._protein_aa_reserve = 0.85
    mpi_sug = visc.macronutrient_preference_index

    visc.reset_state()
    visc.set_hunger(0.15)
    visc._protein_aa_reserve = 0.15
    mpi_prot = visc.macronutrient_preference_index

    eng.reset_state()
    visc.reset_state()
    pep.reset_state()
    visc._protein_aa_reserve = 0.25
    for _ in range(550):
        visc.step_1ms(eng, protein_ingest=0.95, force_ingest=True, peptides=pep, return_metrics=False)
        pep.step_1ms(eng, return_metrics=False)
        eng.step_1ms()
    ee_tk_val = visc.ee_tk
    brain_tk_occ = float(pep.receptor_occupancies().get("Tk", 0.0))
    p_macro = (mpi_prot > 0.25) and (mpi_sug < -0.25) and (ee_tk_val > 0.25) and (brain_tk_occ == 0.0)
    scorecard.record(
        bid, domain, "Macronutrient preference separation & gut ee_tk vs brain Tk decoupling",
        "Steck et al. (eLife 2018)", "Opposite sugar(-)/protein(+) drives; gut Tk isolated",
        "prot > +0.25, sug < -0.25; ee_tk > 0.25, brain_Tk == 0",
        f"MPI prot={mpi_prot:+.2f} vs sug={mpi_sug:+.2f}; ee_tk={ee_tk_val:.3f}, brain_Tk={brain_tk_occ:.3f}",
        p_macro,
    )

    # (b) Toll (Gram+) vs IMD (Gram-) pathway & AMP selectivity
    def _run_immune(kind: str) -> tuple[float, float, float, float]:
        eng.reset_state()
        visc.reset_state()
        visc.endocrine_speedup = 36000.0  # 1 ms = 36 s -> 600 steps = 6 h
        visc.immune_challenge(1.8, kind=kind)
        for _ in range(600):
            visc.step_1ms(eng, return_metrics=False)
        return visc.toll_dif, visc.imd_relish, visc.amp_drosomycin, visc.amp_diptericin

    dif_gp, rel_gp, drs_gp, dpt_gp = _run_immune("gram_pos")
    dif_gn, rel_gn, drs_gn, dpt_gn = _run_immune("gram_neg")
    toll_sel = dif_gp / max(rel_gp, 1e-6)
    imd_sel = rel_gn / max(dif_gn, 1e-6)
    p_imm = (toll_sel >= 3.0) and (imd_sel >= 3.0) and (drs_gp > 2.0 * dpt_gp) and (dpt_gn > 5.0 * drs_gn)
    scorecard.record(
        bid, domain, "Toll (Gram+/Dif/Drs) vs IMD (Gram-/Relish/Dpt) pathway selectivity",
        "Lemaitre & Hoffmann (Annu. Rev. Immunol. 2007)", "Orthogonal Gram+ Toll vs Gram- IMD",
        "Toll_sel >= 3x, IMD_sel >= 3x, AMPs selective",
        f"G+: Dif/Rel={toll_sel:.1f}x (Drs {drs_gp:.2f}>{dpt_gp:.2f}); G-: Rel/Dif={imd_sel:.1f}x (Dpt {dpt_gn:.2f}>{drs_gn:.2f})",
        p_imm,
    )

    # (c) Nemuri sickness sleep depth / elevated arousal threshold & Upd3 infection anorexia (-30% to -80%)
    eng.reset_state()
    visc.reset_state()
    visc.endocrine_speedup = 36000.0
    visc.immune_challenge(2.0, kind="gram_pos")
    for _ in range(600):
        visc.step_1ms(eng, return_metrics=False)
    nem_lvl = visc.nemuri_level
    upd3_lvl = visc.upd3_cytokine
    visc.set_hunger(0.80)
    sh_sick = visc.sugar_hunger_drive

    visc_ctrl = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0)
    visc_ctrl.set_hunger(0.80)
    sh_healthy = visc_ctrl.sugar_hunger_drive
    anorexia_drop_pct = 100.0 * (sh_healthy - sh_sick) / max(sh_healthy, 1e-6)

    # Enter sleep first, then deliver a 0.45 arousal probe: healthy wakes (gate=1.0), Nemuri stays in deep Stage-2!
    def _arousal_probe(nem_v: float) -> tuple[int, float, bool]:
        eng.reset_state()
        glia.reset_state()
        glia._sleep_pressure.fill_(0.80)
        glia._cached_sp_val = 0.80
        for _ in range(60):
            glia.step_1ms(eng, nemuri_level=nem_v, arousal_shock=0.0, return_metrics=False)
        for _ in range(60):
            glia.step_1ms(eng, nemuri_level=nem_v, arousal_shock=0.45, return_metrics=False)
        return glia.sleep_stage, glia.sensory_sleep_gate, glia.autonomous_sleeping

    st_nem, gate_nem, slp_nem = _arousal_probe(nem_lvl)
    st_ctl, gate_ctl, slp_ctl = _arousal_probe(0.0)
    p_nem_anor = (
        slp_nem
        and (not slp_ctl)
        and (st_nem == 2)
        and (gate_nem <= 0.28)
        and (gate_ctl == 1.0)
        and (30.0 <= anorexia_drop_pct <= 80.0)
    )
    scorecard.record(
        bid, domain, "Nemuri sickness sleep depth / arousal threshold & Upd3 anorexia",
        "Toda et al. (Science 2019)", "Deep Stage-2 sleep resistance; -30% to -80% feeding",
        "Nem stays Stage-2 (gate<=0.28) vs ctrl wakes; drop [30,80]%",
        f"Nem={nem_lvl:.2f} Stage-{st_nem} gate={gate_nem:.2f} vs ctrl Stage-{st_ctl} gate={gate_ctl:.1f}; Upd3 anorexia -{anorexia_drop_pct:.1f}%",
        p_nem_anor,
    )

    # (d) Sleep-enhanced pathogen clearance (sleep < awake after matched 6 h post-infection bout)
    def _pathogen_after(is_slp: bool) -> float:
        eng.reset_state()
        visc.reset_state()
        visc.endocrine_speedup = 36000.0
        visc.immune_challenge(1.8, kind="gram_pos")
        for _ in range(600):
            visc.step_1ms(eng, is_sleeping=is_slp, return_metrics=False)
        return visc.pathogen_gpos

    p_awake = _pathogen_after(False)
    p_sleep = _pathogen_after(True)
    clr_ratio = p_sleep / max(p_awake, 1e-6)
    p_clr = (p_sleep < p_awake) and (clr_ratio <= 0.70)
    scorecard.record(
        bid, domain, "Sleep-enhanced Gram+ pathogen clearance (6 h post-infection)",
        "Kuo & Williams (Sleep 2014); Toda (2019)", "Sleep accelerates bacterial clearance",
        "pathogen_sleep <= 0.70 * pathogen_awake",
        f"sleep={p_sleep:.3f} vs awake={p_awake:.3f} (ratio={clr_ratio:.2f}x)", p_clr,
    )

    scorecard.finish_benchmark(
        bid, "test_b14_gut_ee_macronutrients_and_nemuri_immune_sleep", domain, cite, time.perf_counter() - t0
    )

    assert p_macro, f"B14a macro/ee_tk failed: prot={mpi_prot:+.2f}, sug={mpi_sug:+.2f}, ee_tk={ee_tk_val:.3f}, brain_tk={brain_tk_occ}"
    assert p_imm, f"B14b Toll/IMD failed: toll={toll_sel:.1f}x, imd={imd_sel:.1f}x"
    assert p_nem_anor, f"B14c Nemuri/Upd3 failed: nem=({st_nem},{gate_nem:.2f},{slp_nem}), ctrl=({st_ctl},{gate_ctl:.2f},{slp_ctl}), anor={anorexia_drop_pct:.1f}%"
    assert p_clr, f"B14d sleep clearance failed: sleep={p_sleep:.3f}, awake={p_awake:.3f}"


# ---------------------------------------------------------------------------
# B15: Adult JH, 20E, Chill-Coma CCRT & Hsp70 Thermotolerance Priming
# ---------------------------------------------------------------------------


def test_b15_adult_jh_20e_chill_coma_and_hsp70_priming(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B15: Age-dependent JH->Or47b, 20E->Orb2 LTM boost, chill-coma [K+]_h/CCRT, and Hsp70 CTmax shift."""
    t0 = time.perf_counter()
    bid = "B15"
    domain = "Adult Endocrinology & Thermal Limits"
    cite = "Krebs & Feder (1998); Ishimoto (2009); MacMillan (2015); Lin (Neuron 2016)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    visc = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0)
    glia = GliaMetabolismSleepEngine(eng, dt_ms=1.0)
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=SEED)

    # (a) Age-dependent JH -> Or47b (VA1v) gain (Day 7 / Day 1 >= 2.0x) + live ORN_VA1v sensitization
    visc.reset_state()
    visc.set_social_experience(0.80)
    visc.set_adult_age_days(1.0)
    g_d1 = visc.jh_or47b_gain
    visc.set_adult_age_days(7.0)
    g_d7 = visc.jh_or47b_gain
    jh_gain_ratio = g_d7 / max(g_d1, 1e-6)

    orn_va1v = eng.resolve_indices("ORN_VA1v")
    assert len(orn_va1v) >= 2

    def _va1v_spikes(jh_g: float) -> int:
        eng.reset_state()
        wp.reset()
        sp_tot = 0
        for _ in range(220):
            wp.step_1ms(eng, odor={"methyl_laurate": 0.08}, jh_or47b_gain=jh_g)
            sp = eng.step_1ms()
            sp_tot += int(sp[orn_va1v].sum().item())
        return sp_tot

    sp_d1 = _va1v_spikes(g_d1)
    sp_d7 = _va1v_spikes(g_d7)
    p_jh = (jh_gain_ratio >= 2.0) and (sp_d7 > sp_d1)
    scorecard.record(
        bid, domain, "Age-dependent JH -> Or47b (VA1v) gain (Day 7 / Day 1)",
        "Lin et al. (Neuron 2016)", ">= 2x Or47b sensitivity maturation", "Day 7 / Day 1 >= 2.0x, VA1v rises",
        f"{jh_gain_ratio:.2f}x ({g_d1:.3f} -> {g_d7:.3f}; ORN_VA1v {sp_d1} -> {sp_d7} sp)", p_jh,
    )

    # (b) Adult 20E ecdysone surge Orb2 prion LTM boost (>= 1.5x, Ishimoto et al. PNAS 2009)
    def _run_orb2_spaced(e20_val: float) -> float:
        mb = MushroomBody5Zone(eng, dt_ms=10.0)
        mb._engine = None
        mb.edge_update_interval_ms = 5
        ltm_m = mb.edge_is_ltm > 0.5
        t_kcs = torch.unique(mb.edge_kc[ltm_m])[:40]
        k_m = torch.zeros(mb.n_kc, dtype=torch.bool, device=eng.device)
        k_m[t_kcs] = True
        tr_e = ltm_m & k_m[mb.edge_kc]
        kc_cs = torch.zeros(mb.n_kc, dtype=torch.float32, device=eng.device)
        kc_cs[t_kcs] = 1.0
        kc_off = torch.zeros(mb.n_kc, dtype=torch.float32, device=eng.device)
        dan_us = mb.dan_ppl1_mask.clone()
        dan_off = torch.zeros(mb.n_dan, dtype=torch.float32, device=eng.device)
        dpm_rest = torch.tensor([0.35, 0.35], dtype=torch.float32, device=eng.device)
        for _ in range(2):
            for s in range(60):
                mb.step_1ms(
                    eng,
                    kc_spikes=kc_cs if (s % 4 == 0) else kc_off,
                    dan_spikes=dan_us if (s % 3 == 0) else dan_off,
                    dpm_release=dpm_rest,
                    ecdysone_20e=e20_val,
                )
            for _ in range(250):
                mb.step_1ms(
                    eng,
                    kc_spikes=kc_off,
                    dan_spikes=dan_off,
                    dpm_release=dpm_rest,
                    ecdysone_20e=e20_val,
                )
        return float(mb.edge_orb2[tr_e].mean().item())

    orb_basal = _run_orb2_spaced(0.12)
    orb_20e = _run_orb2_spaced(0.95)
    e20_boost = orb_20e / max(orb_basal, 1e-6)
    p_20e = (e20_boost >= 1.50) and (orb_20e > 0.20)
    scorecard.record(
        bid, domain, "Adult 20E ecdysone surge Orb2 prion LTM consolidation boost",
        "Ishimoto et al. (PNAS 2009)", ">= 1.5x LTM enhancement via EcR/DopEcR", "Orb2(20E) / Orb2(basal) >= 1.50x",
        f"{e20_boost:.2f}x ({orb_basal:.4f} -> {orb_20e:.4f})", p_20e,
    )

    # (c) Duration-dependent chill-coma hemolymph [K+]_h & CCRT scaling (long / brief >= 2.0x)
    def _measure_ccrt(cold_steps_s: int) -> tuple[float, int]:
        eng.reset_state()
        visc.reset_state()
        visc.endocrine_speedup = 1000.0  # 1 ms step = 1 s cold/recovery time
        for _ in range(cold_steps_s):
            visc.step_1ms(eng, ambient_temp_c=2.0, return_metrics=False)
        k_peak = visc.hemolymph_k_mM
        ccrt_s = 2000
        for s in range(1, 2000):
            visc.step_1ms(eng, ambient_temp_c=23.0, return_metrics=False)
            if visc.chill_coma_state < 0.20:
                ccrt_s = s
                break
        return k_peak, ccrt_s

    k_brief, ccrt_brief = _measure_ccrt(300)   # 5 min at 2 C
    k_long, ccrt_long = _measure_ccrt(3600)    # 60 min at 2 C
    ccrt_ratio = ccrt_long / max(ccrt_brief, 1)
    p_ccrt = (k_long > k_brief + 8.0) and (ccrt_ratio >= 2.0)
    scorecard.record(
        bid, domain, "Duration-dependent chill-coma [K+]_h & CCRT scaling (60 vs 5 min at 2 C)",
        "MacMillan et al. (J. Exp. Biol. 2015)", "Progressive [K+]_h & >= 2x longer CCRT",
        "CCRT_long / CCRT_brief >= 2.0x, [K+]_h rises",
        f"{ccrt_ratio:.2f}x ({ccrt_brief}s -> {ccrt_long}s; [K+]_h {k_brief:.1f} -> {k_long:.1f} mM)", p_ccrt,
    )

    # (d) Sublethal 36.5 C heat priming Hsp70 CTmax shift (+1.5 to +3.0 C, preventing 39.8 C coma)
    def _run_heat_coma(prime: bool) -> tuple[float, float, float, bool]:
        eng.reset_state()
        visc.reset_state()
        glia.reset_state()
        visc.endocrine_speedup = 1500.0
        if prime:
            for _ in range(1500):  # ~37.5 min sublethal priming at 36.5 C
                visc.step_1ms(eng, ambient_temp_c=36.5, return_metrics=False)
        hsp = visc.hsp70_level
        ctmax = visc.ct_max_effective_c
        eng.set_body_temperature_c(39.8, force=True)
        try:
            for _ in range(350):
                glia.step_1ms(eng, temp_3_c=(39.8, 39.8, 39.8), hsp70_level=hsp, return_metrics=False)
                eng.step_1ms()
            return hsp, ctmax, glia.max_k_ext_mM, glia.in_thermal_coma
        finally:
            eng.set_body_temperature_c(23.0, force=True)

    _, ct_unp, k_unp, coma_unp = _run_heat_coma(False)
    hsp_prm, ct_prm, k_prm, coma_prm = _run_heat_coma(True)
    ct_shift = ct_prm - ct_unp
    p_hsp = (1.5 <= ct_shift <= 3.0) and coma_unp and (not coma_prm)
    scorecard.record(
        bid, domain, "Sublethal heat-priming Hsp70 CTmax shift & 39.8 C coma protection",
        "Krebs & Feder (J. Exp. Biol. 1998)", "+1.5 to +3.0 C CTmax thermotolerance",
        "dCTmax [+1.5, +3.0] C; unprimed coma, primed spared",
        f"+{ct_shift:.2f} C ({ct_unp:.2f}->{ct_prm:.2f} C, Hsp70={hsp_prm:.2f}; 39.8C [K+]o {k_unp:.1f} vs {k_prm:.1f} mM)",
        p_hsp,
    )

    scorecard.finish_benchmark(
        bid, "test_b15_adult_jh_20e_chill_coma_and_hsp70_priming", domain, cite, time.perf_counter() - t0
    )

    assert p_jh, f"B15a JH->Or47b failed: ratio={jh_gain_ratio:.2f}x, sp={sp_d1}->{sp_d7}"
    assert p_20e, f"B15b 20E->Orb2 failed: boost={e20_boost:.2f}x ({orb_basal:.4f}->{orb_20e:.4f})"
    assert p_ccrt, f"B15c CCRT failed: ratio={ccrt_ratio:.2f}x, K={k_brief:.1f}->{k_long:.1f}"
    assert p_hsp, f"B15d Hsp70 failed: shift=+{ct_shift:.2f} C, unp_coma={coma_unp}, prm_coma={coma_prm}"


# ---------------------------------------------------------------------------
# B16: Hill Force-Velocity, Clap-and-Fling, 3-Axis Gaze & 13-aMN Antennae
# ---------------------------------------------------------------------------


def test_b16_hill_muscle_clap_fling_gaze_and_antennae(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B16: Hill F-V + 57.9x twitch, Weis-Fogh lift boost, 44-Neck_MN gaze stabilization, 13-aMN bearing shift."""
    t0 = time.perf_counter()
    bid = "B16"
    domain = "Hill Muscle, Weis-Fogh, Gaze & Antennae"
    cite = "Hill (1938); Lehmann (2005); Azevedo (2020); Cellini & Mongeau (2020); Suver (2023)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    port = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain")

    # (a) Hill F-V concentric drop (< 0.5x) & eccentric boost (> 1.15x) preserving ~57.9x Fast:Slow ratio
    v_norm_15 = (15.0 * 0.044 / 0.145) / 11.0
    fv_conc = float(hill_force_velocity(+v_norm_15))
    fv_ecc = float(hill_force_velocity(-v_norm_15))
    fl_1 = float(hill_force_length(1.0))
    eps = 1e-6
    c1_err = abs(
        (float(hill_force_velocity(eps)) - float(hill_force_velocity(0.0))) / eps
        - (float(hill_force_velocity(0.0)) - float(hill_force_velocity(-eps))) / eps
    )
    tw_slow = port.measure_isometric_twitch(tier=0, muscle="Ti_flex")["peak_uN"]
    tw_fast = port.measure_isometric_twitch(tier=2, muscle="Ti_flex")["peak_uN"]
    fs_ratio = tw_fast / max(1e-9, tw_slow)
    p_hill = (fv_conc < 0.50) and (fv_ecc > 1.15) and (c1_err < 1e-3) and (abs(fl_1 - 1.0) < 1e-9) and (45.0 <= fs_ratio <= 70.0)
    scorecard.record(
        bid, domain, "Hill F-V concentric/eccentric scaling & ~57.9x isometric Fast:Slow",
        "Hill (1938); Azevedo et al. (eLife 2020)", "f_V(+v)<0.5x, f_V(-v)>1.15x, Fast:Slow ~57.9x",
        "conc < 0.50, ecc > 1.15, Fast:Slow [45, 70]x",
        f"conc={fv_conc:.3f}x, ecc={fv_ecc:.3f}x, Fast:Slow={fs_ratio:.2f}x", p_hill,
    )

    # (b) Weis-Fogh clap-and-fling climb/escape lift boost (+8% to +25% vs exact 0.0% at 140 deg hover)
    n = eng.num_neurons
    pwr_l = eng.resolve_indices(("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="L")
    pwr_r = eng.resolve_indices(("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"), side="R")
    pos_all = eng.resolve_indices(("b1 MN", "b2 MN", "iii1 MN", "MNwm35"))
    dn_wing = eng.resolve_indices(("DNg02",))

    def _run_wf(*, enable_cf: bool, escape: bool) -> tuple[float, float, float]:
        port.enable_clap_and_fling = enable_cf
        port.reset()
        port.data.qpos[2] = 10.0
        port.data.qvel[:] = 0.0
        lifts, cf_lifts, gaps = [], [], []
        for t_ms in range(160):
            port.data.qpos[2] = 10.0
            port.data.qvel[2] = 0.0
            sp = np.zeros(n, dtype=np.float32)
            if (t_ms % 140) == 0 or t_ms == 5:
                sp[pwr_l] = 1.0
                sp[pwr_r] = 1.0
            if escape and (t_ms % 4) == 0:
                sp[pos_all] = 1.0
                sp[dn_wing] = 1.0
            out = port.step_1ms(sp, inject_proprioception=False)
            if t_ms >= 80:
                bp = out.body_pose
                lifts.append(float(bp["aero_lift_uN"]))
                cf_lifts.append(float(bp["aero_lift_clap_fling_uN"]))
                gaps.append(float(bp["wing_dorsal_gap_min_deg"]))
        return float(np.mean(lifts)), float(np.mean(cf_lifts)), float(np.min(gaps))

    _, hov_cf, hov_gap = _run_wf(enable_cf=True, escape=False)
    esc_on_l, _, esc_gap = _run_wf(enable_cf=True, escape=True)
    esc_off_l, _, _ = _run_wf(enable_cf=False, escape=True)
    port.enable_clap_and_fling = True
    wf_boost_pct = 100.0 * (esc_on_l - esc_off_l) / max(1e-9, esc_off_l)
    p_wf = (hov_cf == 0.0) and (hov_gap > 25.0) and (8.0 <= wf_boost_pct <= 25.0) and (esc_gap < 14.0)
    scorecard.record(
        bid, domain, "Weis-Fogh clap-and-fling escape lift boost vs 0% hover",
        "Lehmann, Sane & Dickinson (J. Exp. Biol. 2005)", "+9% to +20% boost at <12 deg gap; 0% hover",
        "boost [+8, +25]%, hover_cf == 0.0 uN",
        f"+{wf_boost_pct:.1f}% (gap={esc_gap:.1f} deg; hover cf={hov_cf:.2f} uN, gap={hov_gap:.1f} deg)", p_wf,
    )

    # (c) 3-axis 44-Neck_MN closed-loop gaze stabilization slip reduction (>= 40% on roll, pitch, yaw)
    def _run_gaze_sin(axis_idx: int) -> float:
        port.set_gaze_pathways(haltere=True, ocelli=True, optomotor=True)
        port.reset()
        amp = math.radians(20.0)
        w = 2.0 * math.pi * 2.5
        body_r, ret_r = [], []
        for t_ms in range(700):
            ang = amp * math.sin(w * t_ms * 0.001)
            vel = amp * w * math.cos(w * t_ms * 0.001)
            port.data.qpos[0:3] = (0.0, 0.0, 10.0)
            q = [math.cos(0.5 * ang), 0.0, 0.0, 0.0]
            wv = [0.0, 0.0, 0.0]
            if axis_idx == 2:
                q[1] = math.sin(0.5 * ang)
                wv[0] = vel
            elif axis_idx == 1:
                q[2] = math.sin(0.5 * ang)
                wv[1] = vel
            else:
                q[3] = math.sin(0.5 * ang)
                wv[2] = vel
            port.data.qpos[3:7] = q
            port.data.qvel[0:3] = (0.0, 0.0, 0.0)
            port.data.qvel[3:6] = wv
            mujoco.mj_forward(port.model, port.data)
            port.step_1ms(inject_proprioception=False)
            if t_ms >= 300:
                qdot_n = float(port.data.qvel[port._neck_v[axis_idx]])
                body_r.append(vel)
                ret_r.append(vel + qdot_n)
        return 100.0 * (1.0 - math.sqrt(np.mean(np.square(ret_r))) / math.sqrt(np.mean(np.square(body_r))))

    sr_roll = _run_gaze_sin(2)
    sr_pitch = _run_gaze_sin(1)
    sr_yaw = _run_gaze_sin(0)
    n_neck = len(port._neck_pool_indices["all"])
    p_gaze = (n_neck == 44) and (sr_roll >= 40.0) and (sr_pitch >= 40.0) and (sr_yaw >= 40.0) and (sr_roll > sr_yaw)
    scorecard.record(
        bid, domain, "3-axis 44-Neck_MN closed-loop gaze stabilization slip reduction",
        "Cellini & Mongeau (PNAS 2020)", "45-70% retinal slip reduction (roll/pitch > yaw)",
        "roll, pitch, yaw >= 40.0%, roll > yaw",
        f"roll={sr_roll:.1f}%, pitch={sr_pitch:.1f}%, yaw={sr_yaw:.1f}% ({n_neck} Neck_MNs)", p_gaze,
    )

    # (d) 13-aMN active antennal positioning & bilateral acoustic/airflow bearing shift on HopfStereoAristaPort
    port.reset()
    n_amn = len(port._amn_indices["all"])
    abd_l, abd_r = port._amn_indices["abd_L"], port._amn_indices["abd_R"]
    add_l, add_r = port._amn_indices["add_L"], port._amn_indices["add_R"]
    abd_hist, add_hist = [], []
    for t_ms in range(200):
        sp = np.zeros(n, dtype=np.float32)
        if t_ms % 5 == 0:
            sp[abd_l] = 1.0
            sp[add_r] = 1.0
        out = port.step_1ms(sp, inject_proprioception=False)
        aa = out.body_pose["antennal_angles_rad"]
        abd_hist.append(math.degrees(float(aa[0])))
        add_hist.append(math.degrees(float(aa[1])))
    t50_abd = next(i for i, v in enumerate(abd_hist) if v >= 0.5 * abd_hist[-1])
    t50_add = next(i for i, v in enumerate(add_hist) if v <= 0.5 * add_hist[-1])

    # Feed active bilateral abducted vs neutral vs adducted 13-aMN posture into HopfStereoAristaPort
    aud = HopfStereoAristaPort(seed=SEED)

    def _measure_ant_bearing(th_deg: float) -> float:
        aud.reset()
        eng.reset_state()
        aud.set_step_input(wind_vec=(0.20, -0.30, 0.0), step_ms=60)
        th_rad = math.radians(th_deg)
        m = {}
        for _ in range(60):
            m = aud.step_1ms(eng, ant_angles_rad=(th_rad, th_rad))
        dl, dr = m["wind_d_eff_lr"]
        return abs(float(dl) - float(dr))

    c_neu = _measure_ant_bearing(0.0)
    c_abd = _measure_ant_bearing(abd_hist[-1])
    c_add = _measure_ant_bearing(add_hist[-1])
    shift_abd_pct = 100.0 * (c_abd - c_neu) / max(c_neu, 1e-9)
    shift_add_pct = 100.0 * (c_add - c_neu) / max(c_neu, 1e-9)
    total_dofs = port.mass_audit()["total_dofs"]
    p_amn = (
        (n_amn == 13)
        and (total_dofs == 57)
        and (t50_abd > 2.5 * max(t50_add, 1))
        and (shift_abd_pct >= 10.0)
        and (shift_add_pct <= -10.0)
    )
    scorecard.record(
        bid, domain, "13-aMN active antennal positioning & acoustic/airflow bearing shift",
        "Suver et al. (Curr. Biol. 2023)", "Slow abd / fast add shifts bilateral bearing (+/-15%)",
        "13 aMN, 57 DOF, abd >= +10%, add <= -10%",
        f"abd={abd_hist[-1]:+.1f} deg ({shift_abd_pct:+.1f}%), add={add_hist[-1]:+.1f} deg ({shift_add_pct:+.1f}%), t50={t50_abd}/{t50_add}ms",
        p_amn,
    )

    scorecard.finish_benchmark(
        bid, "test_b16_hill_muscle_clap_fling_gaze_and_antennae", domain, cite, time.perf_counter() - t0
    )

    assert p_hill, f"B16a Hill F-V failed: conc={fv_conc:.3f}, ecc={fv_ecc:.3f}, ratio={fs_ratio:.2f}"
    assert p_wf, f"B16b Weis-Fogh failed: boost=+{wf_boost_pct:.1f}%, hov_cf={hov_cf}, gap={esc_gap:.1f}"
    assert p_gaze, f"B16c Gaze stabilization failed: R={sr_roll:.1f}%, P={sr_pitch:.1f}%, Y={sr_yaw:.1f}%"
    assert p_amn, f"B16d 13-aMN failed: n={n_amn}, dofs={total_dofs}, shift={shift_abd_pct:+.1f}%/{shift_add_pct:+.1f}%"


# ---------------------------------------------------------------------------
# B17: Female Sexually Dimorphic Courtship, Rejection, Oviposition & Aggression
# ---------------------------------------------------------------------------


def test_b17_female_dimorphic_courtship_rejection_oviposition_aggression(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B17: Virgin cVA/song->vpoDN & uniform optics, SP->SAG->DNp13 rejection, oviIN-|oviDN, pC1d/e<->aIPg aggression."""
    t0 = time.perf_counter()
    bid = "B17"
    domain = "Female Sexually Dimorphic Circuits"
    cite = "Yapici (2008); Kohl (Cell 2013); Schretter (2020); Wang (Nature 2020, 2021)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    vp_f = CompoundEyeVisionPort(sex="female", device=DEVICE, seed=SEED)
    visc_f = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0, sex="female")
    pep_f = NeuropeptideGPCRMatrix(eng, dt_ms=1.0, sex="female")

    # (a) Virgin female cVA attraction (aSP-g) + 35 ms pulse song -> vpoDN opening, 0 male song, uniform female optics
    eng.reset_state()
    visc_f.reset_state()
    pep_f.reset_state()
    for _ in range(1000):
        visc_f.step_1ms(eng, return_metrics=False)
        pep_f.step_1ms(eng, cva_pheromone=0.90, song_ipi_drive=0.95, viscera=visc_f, return_metrics=False)
    aspg_v = pep_f.aSPg_cva_ema
    vpo_v = pep_f.vpo_open_drive
    mode_v = pep_f.social_mode
    male_song_v = max(pep_f.song_pulse_drive, pep_f.song_sine_drive)
    ls_off = not vp_f.cfg.enable_male_love_spot
    facet_uniform = float((vp_f.facet_photon_gain - 1.0).abs().max().item()) < 1e-6
    p_virg = (aspg_v >= 0.70) and (vpo_v >= 0.50) and (mode_v == "receptive_vpo") and (male_song_v == 0.0) and ls_off and facet_uniform
    scorecard.record(
        bid, domain, "Virgin female cVA + 35 ms song -> vpoDN, 0 male song & uniform optics",
        "Kohl (Cell 2013); Wang (Nature 2021)", "cVA->aSP-g + song opens vpoDN; no love spot/song",
        "vpo >= 0.50, male_song == 0.0, love_spot == False",
        f"aSP-g={aspg_v:.2f}, vpoDN={vpo_v:.2f} ({mode_v}), male_song={male_song_v:.1f}, love_spot={not ls_off}",
        p_virg,
    )

    # (b) Sex Peptide SP -> SPR -> SAG -> DNp13 post-mating rejection switch
    visc_f.deliver_sex_peptide(1.0)
    for _ in range(600):
        visc_f.step_1ms(eng, return_metrics=False)
        pep_f.step_1ms(eng, cva_pheromone=0.90, male_pheromone=0.80, song_ipi_drive=0.95, viscera=visc_f, return_metrics=False)
    sag_m = visc_f.sag_activity
    vpo_m = pep_f.vpo_open_drive
    rej_m = pep_f.rejection_drive
    mode_m = pep_f.social_mode
    p_sp = (sag_m < 0.15) and (vpo_m < 0.15) and (rej_m >= 0.50) and (mode_m == "rejection")
    scorecard.record(
        bid, domain, "Sex Peptide SP -> SPR -> SAG -> DNp13 post-mating rejection switch",
        "Yapici (Nature 2008); Wang (Curr. Biol. 2020)", "SAG silenced; vpoDN drops; DNp13 rejection ON",
        "SAG < 0.15, vpoDN < 0.15, rejection >= 0.50",
        f"SAG={sag_m:.3f}, vpoDN={vpo_m:.3f}, DNp13_rej={rej_m:.3f} ({mode_m})", p_sp,
    )

    # (c) Mated oviIN -| oviDN soft/sweet egg laying vs aversive/bitter veto
    max_ovi_sweet = 0.0
    min_ovi_in_sweet = 1.0
    for _ in range(550):
        visc_f.step_1ms(eng, return_metrics=False)
        pep_f.step_1ms(eng, substrate_soft_sweet=0.95, substrate_aversive=0.0, viscera=visc_f, return_metrics=False)
        max_ovi_sweet = max(max_ovi_sweet, pep_f.oviposition_drive)
        min_ovi_in_sweet = min(min_ovi_in_sweet, pep_f.ovi_in_activity)
    eggs_sweet = visc_f.eggs_laid

    for _ in range(450):
        visc_f.step_1ms(eng, return_metrics=False)
        pep_f.step_1ms(eng, substrate_soft_sweet=0.95, substrate_aversive=0.90, viscera=visc_f, return_metrics=False)
    ovi_in_av = pep_f.ovi_in_activity
    ovi_av = pep_f.oviposition_drive
    p_ovi = (max_ovi_sweet >= 0.55) and (eggs_sweet >= 1) and (ovi_in_av >= 0.70) and (ovi_av < 0.10)
    scorecard.record(
        bid, domain, "Mated oviIN inhibition of oviDN soft/sweet egg laying vs aversive veto",
        "Wang et al. (Nature 2020)", "Disinhibited oviDN lays eggs; aversive oviIN vetoes",
        "sweet oviDN >= 0.55 & eggs >= 1; aversive oviIN >= 0.70, oviDN < 0.10",
        f"sweet: max_ovi={max_ovi_sweet:.2f} (eggs={eggs_sweet}); aversive: oviIN={ovi_in_av:.2f}, oviDN={ovi_av:.3f}",
        p_ovi,
    )

    # (d) Female-female pC1d/e <-> aIPg persistent headbutt/shove aggression (0 male lunge)
    visc_f.reset_state()
    pep_f.reset_state()
    visc_f.deliver_sex_peptide(1.0)
    for _ in range(1000):
        visc_f.step_1ms(eng, return_metrics=False)
        pep_f.step_1ms(eng, female_pheromone=0.95, crowding_drive=0.95, viscera=visc_f, return_metrics=False)
    agg_stim = pep_f.female_aggression_state
    shv_stim = pep_f.headbutt_shove_drive
    lunge_val = pep_f.agg_lunge_drive
    mode_agg = pep_f.social_mode
    for _ in range(500):
        visc_f.step_1ms(eng, return_metrics=False)
        pep_f.step_1ms(eng, viscera=visc_f, return_metrics=False)
    agg_post = pep_f.female_aggression_state
    p_fagg = (agg_stim >= 0.45) and (shv_stim >= 0.40) and (agg_post >= 0.45) and (lunge_val == 0.0) and (mode_agg == "female_aggression")
    scorecard.record(
        bid, domain, "Female pC1d/e <-> aIPg persistent headbutt/shove aggression (0 male lunge)",
        "Schretter et al. (eLife 2020)", "Persistent >1 min headbutt/shove; zero male lunge",
        "agg >= 0.45 (persists), shove >= 0.40, male_lunge == 0.0",
        f"agg={agg_stim:.2f}->{agg_post:.2f} post-stim, shove={shv_stim:.2f}, male_lunge={lunge_val:.1f} ({mode_agg})",
        p_fagg,
    )

    scorecard.finish_benchmark(
        bid, "test_b17_female_dimorphic_courtship_rejection_oviposition_aggression", domain, cite, time.perf_counter() - t0
    )

    assert p_virg, f"B17a virgin receptivity failed: aspg={aspg_v:.2f}, vpo={vpo_v:.2f}, mode={mode_v}, song={male_song_v}"
    assert p_sp, f"B17b SP rejection failed: sag={sag_m:.3f}, vpo={vpo_m:.3f}, rej={rej_m:.3f}, mode={mode_m}"
    assert p_ovi, f"B17c oviposition failed: sweet=({max_ovi_sweet:.2f},{eggs_sweet}), av=({ovi_in_av:.2f},{ovi_av:.3f})"
    assert p_fagg, f"B17d female aggression failed: agg={agg_stim:.2f}->{agg_post:.2f}, shv={shv_stim:.2f}, lunge={lunge_val}"


# ---------------------------------------------------------------------------
# B18: 3D Ethology Arena & Two-Fly Social Dyad
# ---------------------------------------------------------------------------


def test_b18_3d_ethology_arena_and_two_fly_social_dyad(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B18: RGB+UV raycaster latency & gaze shift, looming GF selectivity, 1/r^3 acoustics & Demir lag, live social dyads."""
    t0 = time.perf_counter()
    bid = "B18"
    domain = "3D Ethology Arena & Two-Fly Social Dyad"
    cite = "Bennet-Clark (1999); Klapoetke (2017); Demir (2020); Hindmarsh Sten (2021)"
    scorecard.begin_benchmark()

    del shared_engine  # B18 runs full end-to-end FlyNet organism instances inside FlyArena3D & TwoFlyDyad

    # (a) 4-channel RGB+UV raycaster latency (< 2.0 ms/frame) + head-gaze yaw shift
    pose0 = FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.0)
    lmks = [
        VisualLandmark(kind="vertical_bar", pos_mm=(25.0, 12.0, 0.0), radius_mm=2.5),
        VisualLandmark(kind="cylinder", pos_mm=(30.0, -14.0, 0.0), radius_mm=3.0, height_mm=15.0),
        VisualLandmark(kind="looming_sphere", pos_mm=(18.0, 4.0, 3.0), radius_mm=3.0),
    ]
    fps = [FoodPatch(pos_mm=(12.0, -4.0, 0.0), radius_mm=4.0)]
    cons = [ConspecificBody(pos_mm=(8.0, -1.5, 1.0), yaw_rad=2.5, wing_ext_l=0.6)]
    frame0, _ = render_eye_frame(pose0, shape=(48, 96), include_uv=True, landmarks=lmks, food_patches=fps, conspecifics=cons, return_ocelli=True)
    t_rc = time.perf_counter()
    for _ in range(300):
        render_eye_frame(pose0, shape=(48, 96), include_uv=True, landmarks=lmks, food_patches=fps, conspecifics=cons, return_ocelli=True)
    rc_ms = (time.perf_counter() - t_rc) * 1000.0 / 300.0

    bar_c = [VisualLandmark(kind="vertical_bar", pos_mm=(25.0, 0.0, 0.0), radius_mm=2.0)]
    f_c0 = render_eye_frame(pose0, shape=(48, 96), landmarks=bar_c)
    f_c1 = render_eye_frame(FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.0, head_angles_rad=(0.35, 0.0, 0.0)), shape=(48, 96), landmarks=bar_c)
    cols = np.arange(96, dtype=np.float64)
    c0 = float(cols[f_c0[18:22, :, :3].mean(axis=(0, 2)) < 0.25].mean())
    c1 = float(cols[f_c1[18:22, :, :3].mean(axis=(0, 2)) < 0.25].mean())
    shift_rad = (c1 - c0) / (95.0 / math.radians(240.0))
    sky_uv = float(frame0[0, :, 3].mean())
    floor_uv = float(frame0[-1, :, 3].mean())
    p_rc = (rc_ms < 2.0) and (abs(shift_rad - 0.35) < 0.07) and (sky_uv > 0.70) and (floor_uv < 0.35)
    scorecard.record(
        bid, domain, "4-channel RGB+UV raycaster latency & head-gaze yaw shift",
        "FlyNet 3D Ethology Arena", "< 2.0 ms/frame; exact +0.35 rad gaze shift",
        "latency < 2.0 ms, abs(shift - 0.35) < 0.07 rad",
        f"{rc_ms:.3f} ms/frame, gaze_shift={shift_rad:+.3f} rad (UV sky={sky_uv:.2f}/floor={floor_uv:.2f})",
        p_rc,
    )

    # (b) Approaching looming sphere LPLC2/LC4/LC6 -> GF (DNp01) selectivity (> 3x looming vs receding)
    social_kw = dict(
        preset=PRESET, body="dn_direct", device=DEVICE, plasticity=False,
        enable_5zone_mb=False, enable_pan_cns_plasticity=False,
        enable_glia_sleep=False, enable_3d_dendrites=False, step_ms=5,
    )
    fly_a = FlyNet(seed=SEED, **social_kw)
    fly_b = FlyNet(seed=SEED + 1, **social_kw)

    def _run_loom_sphere(approaching: bool) -> tuple[dict[str, int], float]:
        fly_a.reset()
        fly_a.opto.clear(clear_recorders=True)
        for nm in ("LPLC2", "LC4", "LC6", "DNp01"):
            fly_a.opto.record(nm, nm, mode="spikes")
        az = math.radians(45.0)
        ux, uy = math.cos(az), -math.sin(az)
        d0, d1 = (32.0, 4.5) if approaching else (4.5, 32.0)
        v_r = (d1 - d0) / 0.180
        pose = FlyPose3D(x_mm=0.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.0)
        pe = pose.eye_pos_mm()
        sph = VisualLandmark(
            kind="looming_sphere",
            pos_mm=(float(pe[0] + d0 * ux), float(pe[1] + d0 * uy), float(pe[2] + 0.5)),
            radius_mm=4.0,
            vel_mm_s=(float(v_r * ux), float(v_r * uy), 0.0),
            color_rgbuv=(0.03, 0.03, 0.03, 0.02),
            loom_stop_dist_mm=4.2 if approaching else 0.0,
            name="predator",
        )
        arena = FlyArena3D(Arena3DConfig(radius_mm=60.0, dt_ms=5.0, seed=SEED), landmarks=[sph])
        for _ in range(12):
            fly_a.step(**arena.sense_for_pose(pose), step_ms=5)
        fly_a.opto.get_recorded_traces(clear_buffer=True)
        max_esc = 0.0
        for _ in range(36):
            res = fly_a.step(**arena.sense_for_pose(pose), step_ms=5)
            max_esc = max(max_esc, float(res.motor.escape_jump))
            arena.advance_objects(0.005, target_pose=pose)
        counts = {nm: _count_opto_spikes(fly_a, nm) for nm in ("LPLC2", "LC4", "LC6", "DNp01")}
        fly_a.opto.clear(clear_recorders=True)
        return counts, max_esc

    loom_c, loom_esc = _run_loom_sphere(True)
    rec_c, _ = _run_loom_sphere(False)
    lplc2_sel = loom_c["LPLC2"] / max(rec_c["LPLC2"], 1)
    lc6_sel = loom_c["LC6"] / max(rec_c["LC6"], 1)
    p_loom = (lplc2_sel > 3.0) and (lc6_sel > 3.0) and (loom_c["LC4"] > 50) and (loom_c["DNp01"] >= 1) and (loom_esc > 0.30)
    scorecard.record(
        bid, domain, "Looming sphere LPLC2/LC4/LC6 -> GF (DNp01) selectivity vs receding",
        "Klapoetke et al. (Nature 2017)", "Selective radial expansion escape (>3x)",
        "LPLC2 & LC6 > 3.0x rec, DNp01 >= 1, esc > 0.30",
        f"LPLC2={loom_c['LPLC2']}/{rec_c['LPLC2']} ({lplc2_sel:.1f}x), LC6={loom_c['LC6']}/{rec_c['LC6']} ({lc6_sel:.1f}x), GF={loom_c['DNp01']} sp (esc={loom_esc:.2f})",
        p_loom,
    )

    # (c) Bennet-Clark 1/r^3 (-18.06 dB/doubling) near-field acoustics & Demir crosswind bilateral odor lag (~2 ms)
    synth = WingBioacousticsSynth()
    wave = synth.synthesize_mono(105.0, u_pulse=0.9)
    rms_2p5 = float(np.sqrt(np.mean((wave.astype(np.float64) * synth.attenuation_gain(2.5)) ** 2)))
    rms_5p0 = float(np.sqrt(np.mean((wave.astype(np.float64) * synth.attenuation_gain(5.0)) ** 2)))
    rms_10 = float(np.sqrt(np.mean((wave.astype(np.float64) * synth.attenuation_gain(10.0)) ** 2)))
    db_dbl1 = 20.0 * math.log10(rms_5p0 / rms_2p5)
    db_dbl2 = 20.0 * math.log10(rms_10 / rms_5p0)

    fly_a.reset()
    arena_p = FlyArena3D(
        Arena3DConfig(radius_mm=60.0, wind_vec_mps=(0.15, 0.0, 0.0), plume_enable_filaments=True, dt_ms=5.0, seed=SEED),
        food_patches=[FoodPatch(pos_mm=(0.0, 0.0, 0.0), radius_mm=5.0, odor={"apple_cider_vinegar": 1.0})],
    )
    pose_cross = FlyPose3D(x_mm=25.0, y_mm=0.0, z_mm=1.0, yaw_rad=0.5 * math.pi)
    for _ in range(30):
        fly_a.step(**arena_p.sense_for_pose(pose_cross), step_ms=5)
    odor_lag_ms = float(fly_a.world_port.last_bilateral_odor_delay_ms)
    p_ac_plume = (abs(db_dbl1 + 18.0618) < 0.10) and (abs(db_dbl2 + 18.0618) < 0.10) and (1.5 <= odor_lag_ms <= 2.5)
    scorecard.record(
        bid, domain, "Bennet-Clark 1/r^3 near-field acoustics & Demir bilateral odor lag",
        "Bennet-Clark (1999); Demir et al. (eLife 2020)", "-18.06 dB/doubling; ~2.0 ms crosswind lag",
        "-18.06 +/- 0.10 dB; lag [1.5, 2.5] ms",
        f"rolloff={db_dbl1:.2f}/{db_dbl2:.2f} dB/dbl, odor_lag={odor_lag_ms:+.2f} ms", p_ac_plume,
    )

    # (d) Live closed-loop Male-Female courtship vs Male-Male aggression dyad dissociation
    fly_a.reset()
    fly_b.reset()
    dyad_mf = TwoFlyDyad(
        fly_a, fly_b,
        arena=FlyArena3D(Arena3DConfig(radius_mm=20.0, wind_vec_mps=(0.08, 0.0, 0.0), dt_ms=5.0, seed=SEED)),
        config=DyadConfig(init_distance_mm=3.1, init_angle_a_rad=0.0, init_angle_b_rad=math.pi, seed=SEED),
        sex_a="male", sex_b="female",
    )
    max_rec = 0.0
    cop_acc = False
    mf_modes: set[str] = set()
    for step_k in range(150):
        if float(np.linalg.norm(dyad_mf.pose_b.pos_mm - dyad_mf.pose_a.pos_mm)) > 3.4:
            mid = 0.5 * (dyad_mf.pose_a.pos_mm + dyad_mf.pose_b.pos_mm)
            dyad_mf.pose_a.x_mm, dyad_mf.pose_a.y_mm, dyad_mf.pose_a.yaw_rad = float(mid[0] - 1.5), float(mid[1]), 0.0
            dyad_mf.pose_b.x_mm, dyad_mf.pose_b.y_mm, dyad_mf.pose_b.yaw_rad = float(mid[0] + 1.5), float(mid[1]), math.pi
        r = dyad_mf.step(step_ms=10)
        mf_modes.add(r.a_social_mode)
        max_rec = max(max_rec, r.female_receptivity)
        cop_acc = cop_acc or r.copulation_accepted
        if step_k >= 50 and cop_acc and max_rec >= 0.50 and (("courtship_pulse" in mf_modes) or ("courtship_sine" in mf_modes)):
            break

    fly_a.reset()
    fly_b.reset()
    dyad_mm = TwoFlyDyad(
        fly_a, fly_b,
        arena=FlyArena3D(Arena3DConfig(radius_mm=20.0, wind_vec_mps=(0.06, 0.0, 0.0), enable_3d_flight=False, dt_ms=5.0, seed=61)),
        config=DyadConfig(init_distance_mm=3.0, init_angle_a_rad=0.0, init_angle_b_rad=math.pi, seed=61),
        sex_a="male", sex_b="male",
    )
    mm_modes: set[str] = set()
    max_mm_song = 0.0
    mm_cop = False
    p1_agg = p1_crt = 0.0
    for step_k in range(130):
        if float(np.linalg.norm(dyad_mm.pose_b.pos_mm - dyad_mm.pose_a.pos_mm)) > 3.5:
            mid = 0.5 * (dyad_mm.pose_a.pos_mm + dyad_mm.pose_b.pos_mm)
            dyad_mm.pose_a.x_mm, dyad_mm.pose_a.y_mm, dyad_mm.pose_a.yaw_rad = float(mid[0] - 1.5), float(mid[1]), 0.0
            dyad_mm.pose_b.x_mm, dyad_mm.pose_b.y_mm, dyad_mm.pose_b.yaw_rad = float(mid[0] + 1.5), float(mid[1]), math.pi
        r = dyad_mm.step(step_ms=10)
        mm_modes.add(r.a_social_mode)
        mm_cop = mm_cop or r.copulation_accepted
        if fly_a.peptides is not None:
            max_mm_song = max(max_mm_song, fly_a.peptides.song_pulse_drive, fly_a.peptides.song_sine_drive)
            p1_agg = float(fly_a.peptides.p1_aggression_state[0].item())
            p1_crt = float(fly_a.peptides.p1_courtship_state[0].item())
        if step_k >= 50 and (("threat" in mm_modes) or ("lunge" in mm_modes)) and (p1_agg >= 0.35) and (p1_agg > 3.0 * max(p1_crt, 0.01)):
            break

    p_dyad = (
        (("courtship_pulse" in mf_modes) or ("courtship_sine" in mf_modes))
        and (max_rec >= 0.45)
        and cop_acc
        and (("threat" in mm_modes) or ("lunge" in mm_modes))
        and (p1_agg > 2.5 * max(p1_crt, 0.01))
        and (max_mm_song < 0.05)
        and (not mm_cop)
    )
    scorecard.record(
        bid, domain, "Live Male-Female courtship vs Male-Male aggression dyad dissociation",
        "Hindmarsh Sten et al. (Nature 2021)", "M-F song/acceptance vs M-M threat/lunge, no song",
        "M-F cop & rec>=0.45; M-M agg>2.5x crt, song<0.05",
        f"M-F: rec={max_rec:.2f} cop={cop_acc}; M-M: agg={p1_agg:.2f} vs crt={p1_crt:.2f}, song={max_mm_song:.3f}",
        p_dyad,
    )

    scorecard.finish_benchmark(
        bid, "test_b18_3d_ethology_arena_and_two_fly_social_dyad", domain, cite, time.perf_counter() - t0
    )

    assert p_rc, f"B18a raycaster failed: ms={rc_ms:.3f}, shift={shift_rad:+.3f}"
    assert p_loom, f"B18b looming failed: loom={loom_c}, rec={rec_c}, esc={loom_esc:.2f}"
    assert p_ac_plume, f"B18c acoustics/plume failed: db={db_dbl1:.2f}/{db_dbl2:.2f}, lag={odor_lag_ms:+.2f} ms"
    assert p_dyad, f"B18d dyad dissociation failed: mf=({mf_modes},{max_rec:.2f},{cop_acc}), mm=({mm_modes},{p1_agg:.2f}/{p1_crt:.2f},{max_mm_song:.3f})"


# ---------------------------------------------------------------------------
# B19: ER5 Slow-Wave Sleep & Stage-2 SHY Homeostasis
# ---------------------------------------------------------------------------


def test_b19_er5_slow_wave_sleep_and_shy_homeostasis(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B19: Emergent dark 0.7-1.1 Hz ER5 slow waves, TuBu->ExR1 light block, Stage-2 SHY rank & Orb2 LTM lock."""
    t0 = time.perf_counter()
    bid = "B19"
    domain = "ER5 Slow-Wave Sleep & SHY Homeostasis"
    cite = "Bushey (Science 2011); Majumdar (2012); Donlea (Neuron 2018); Raccuglia (Curr. Biol. 2019)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    glia = GliaMetabolismSleepEngine(eng, dt_ms=1.0)

    # (a) Emergent dark ER5 slow-wave frequency (0.70-1.10 Hz, Raccuglia et al. Curr. Biol. 2019)
    eng.reset_state()
    glia.reset_state()
    glia._sleep_pressure.fill_(0.85)
    glia._cached_sp_val = 0.85
    p_dark_tr: list[float] = []
    hz_tr: list[float] = []
    for s in range(3000):
        glia.step_1ms(eng, is_sleeping=True, visual_wake_drive=0.0, return_metrics=False)
        eng.step_1ms()
        if s >= 1200:
            p_dark_tr.append(glia.er5_slow_wave_power)
            if glia.er5_slow_wave_hz > 0.10:
                hz_tr.append(glia.er5_slow_wave_hz)
    p_dark = float(np.mean(p_dark_tr))
    er5_hz = float(np.mean(hz_tr)) if hz_tr else glia.er5_slow_wave_hz
    exr1_dark = glia.exr1_wake_rate_hz
    p_er5 = (0.70 <= er5_hz <= 1.10) and (p_dark >= 0.15)
    scorecard.record(
        bid, domain, "Emergent dark ER5 (Dmca1D/dNR1/dSK) slow-wave oscillation frequency",
        "Raccuglia et al. (Curr. Biol. 2019)", "0.5-1.1 Hz compound slow waves", "[0.70, 1.10] Hz, power >= 0.15",
        f"{er5_hz:.3f} Hz (delta_power={p_dark:.3f})", p_er5,
    )

    # (b) TuBu -> ExR1 (Helicon) bright-light suppression (>= 65% delta power drop + ExR1 rate rise)
    tubu_idx = glia.tubu_wake_indices
    assert tubu_idx.numel() > 0 and glia.exr1_indices.numel() > 0
    p_light_tr: list[float] = []
    exr1_light_tr: list[float] = []
    for s in range(1100):
        eng.add_external_conductance(tubu_idx, g_exc_nS=3.5)
        glia.step_1ms(eng, is_sleeping=True, visual_wake_drive=0.95, return_metrics=False)
        eng.step_1ms()
        if s >= 550:
            p_light_tr.append(glia.er5_slow_wave_power)
            exr1_light_tr.append(glia.exr1_wake_rate_hz)
    p_light = float(np.mean(p_light_tr))
    exr1_light = float(np.mean(exr1_light_tr))
    supp_pct = 100.0 * (1.0 - p_light / max(p_dark, 1e-6))
    p_light_supp = (supp_pct >= 65.0) and (exr1_light > exr1_dark + 15.0)
    scorecard.record(
        bid, domain, "TuBu -> ExR1 (Helicon) bright-light suppression of ER5 slow waves",
        "Donlea et al. (Neuron 2018)", "Visual Helicon drive suppresses sleep delta", ">= 65.0% delta drop, ExR1 rises",
        f"-{supp_pct:.1f}% ({p_dark:.3f} -> {p_light:.4f}; ExR1 {exr1_dark:.1f} -> {exr1_light:.1f} Hz)", p_light_supp,
    )

    # (c) & (d) Stage-2 SHY multiplicative synaptic downscaling (rank r > 0.99) & Orb2 prion LTM protection (< 1% drift)
    mb = MushroomBody5Zone(eng, dt_ms=1.0)
    mb._engine = None
    mb.reset_state()
    pan = PanCNSPlasticity(eng, dt_ms=1.0)
    pan.reset_state()
    rng = np.random.default_rng(SEED)

    # Wake-potentiated unprotected weights strictly inside (w_init=1.0, w_max=1.25) & PanCNS cx_mult in [1.15, 1.65]
    mb.edge_w[:100].copy_(torch.tensor(rng.uniform(1.04, 1.24, size=100), dtype=torch.float32))
    mb.edge_orb2[:100].zero_()
    # Consolidated Orb2 prion LTM weights
    mb.edge_w[100:150].fill_(0.45)
    mb.edge_orb2[100:150].fill_(0.85)
    pan.cx_mult.copy_(torch.tensor(rng.uniform(1.15, 1.65, size=pan.cx_mult.numel()), dtype=torch.float32))

    mb_pot0 = mb.edge_w[:100].clone().numpy()
    mb_orb0 = mb.edge_w[100:150].clone().numpy()
    pan_cx0 = pan.cx_mult.clone().numpy()

    # Run Stage-2 DEEP_PES SHY driven by measured dark ER5 delta power over a 4.0 s sleep bout
    mb.apply_shy_sleep_downscaling(delta_power=max(p_dark, 0.30), dt_s=4.0)
    pan.apply_shy_sleep_downscaling(delta_power=max(p_dark, 0.30), dt_s=4.0)

    mb_pot1 = mb.edge_w[:100].clone().numpy()
    mb_orb1 = mb.edge_w[100:150].clone().numpy()
    pan_cx1 = pan.cx_mult.clone().numpy()

    mb_down_pct = 100.0 * (1.0 - float(np.mean(mb_pot1 - mb.w_init)) / float(np.mean(mb_pot0 - mb.w_init)))
    r_mb = float(np.corrcoef(mb_pot0, mb_pot1)[0, 1])
    r_pan = float(np.corrcoef(pan_cx0, pan_cx1)[0, 1])
    orb_drift_pct = 100.0 * float(np.mean(np.abs(mb_orb1 - mb_orb0)) / max(float(np.mean(mb_orb0)), 1e-6))

    p_shy = (10.0 <= mb_down_pct <= 30.0) and (r_mb > 0.99) and (r_pan > 0.99)
    p_orb = (orb_drift_pct < 1.0) and (mb_down_pct >= 10.0)
    scorecard.record(
        bid, domain, "Stage-2 SHY multiplicative downscaling & rank-order preservation",
        "Bushey, Tononi & Cirelli (Science 2011)", "~15-20% downscaling preserving relative weights",
        "downscale [10, 30]%, r > 0.99",
        f"-{mb_down_pct:.1f}% excess (r_MB={r_mb:.5f}, r_CX={r_pan:.5f})", p_shy,
    )
    scorecard.record(
        bid, domain, "Consolidated Orb2 prion LTM protection during Stage-2 SHY",
        "Majumdar et al. (Cell 2012); Bushey (2011)", "Consolidated LTM spared from sleep downscaling",
        "Orb2 drift < 1.0% vs unprotected >= 10%",
        f"Orb2 drift={orb_drift_pct:.4f}% vs unprotected -{mb_down_pct:.1f}%", p_orb,
    )

    scorecard.finish_benchmark(
        bid, "test_b19_er5_slow_wave_sleep_and_shy_homeostasis", domain, cite, time.perf_counter() - t0
    )

    assert p_er5, f"B19a ER5 slow-wave failed: hz={er5_hz:.3f}, p_dark={p_dark:.3f}"
    assert p_light_supp, f"B19b TuBu->ExR1 light suppression failed: -{supp_pct:.1f}%, ExR1={exr1_dark:.1f}->{exr1_light:.1f}"
    assert p_shy, f"B19c SHY failed: down=-{mb_down_pct:.1f}%, r_mb={r_mb:.5f}, r_pan={r_pan:.5f}"
    assert p_orb, f"B19d Orb2 protection failed: drift={orb_drift_pct:.4f}%"


# ---------------------------------------------------------------------------
# B20: Dm9 Color Constancy, Skylight Compass & Defensive Choice
# ---------------------------------------------------------------------------


def test_b20_color_constancy_skylight_and_defensive_choice(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B20: Dm9 von Kries color constancy, dorsal UV/Green skylight CX cue, LC9/LC31 summation, DNp09 walking shunt."""
    t0 = time.perf_counter()
    bid = "B20"
    domain = "Color Constancy, Skylight & Defensive Choice"
    cite = "Zacarias (2018); Sancer (2019); Warren (2019); Heath (Curr. Biol. 2020)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)

    # (a) Dm9 von Kries color constancy under 3x illuminant shift (< 15 deg intact vs > 40 deg ablated)
    vp = CompoundEyeVisionPort(
        cfg=VisionConfig(enable_dm9_color_constancy=True, stochastic_photons=False, vision_arena="panoramic_240"),
        device=DEVICE,
        seed=SEED,
    )
    roi = (np.abs(vp._ommatidia_az_rad_np) < math.radians(24.0)) & (np.abs(vp._ommatidia_el_rad_np) < math.radians(18.0))

    def _hue_deg(dm9_on: bool, illum: tuple[float, float, float, float]) -> float:
        vp.cfg.enable_dm9_color_constancy = dm9_on
        vp.reset()
        img = np.zeros((32, 64, 4), dtype=np.float32)
        bg = np.array([0.30, 0.30, 0.30, 0.30], dtype=np.float32) * np.array(illum, dtype=np.float32)
        tgt = np.array([0.12, 0.45, 0.18, 0.55], dtype=np.float32) * np.array(illum, dtype=np.float32)
        img[:, :, :] = bg
        img[12:20, 26:38, :] = tgt
        lum6, chroma6 = vp._parse_and_sample_vision(img)
        for _ in range(450):
            vp._step_photoreceptors_1ms(lum6, chroma6, stochastic=False)
        hv = vp.chromatic_hue_vector(roi_mask=roi)
        return math.degrees(math.atan2(hv[1], hv[0]))

    hue_neu_on = _hue_deg(True, (1.0, 1.0, 1.0, 1.0))
    hue_shf_on = _hue_deg(True, (1.0, 3.0, 1.0, 1.0))
    hue_neu_off = _hue_deg(False, (1.0, 1.0, 1.0, 1.0))
    hue_shf_off = _hue_deg(False, (1.0, 3.0, 1.0, 1.0))
    shift_on = _circ_abs_diff_deg(hue_shf_on, hue_neu_on)
    shift_off = _circ_abs_diff_deg(hue_shf_off, hue_neu_off)
    p_cc = (shift_on < 15.0) and (shift_off > 40.0)
    scorecard.record(
        bid, domain, "Dm9 von Kries color constancy under 3x illuminant shift (intact vs ablated)",
        "Heath et al. (Curr. Biol. 2020)", "Illumination-invariant hue (<15 deg) lost without Dm9",
        "intact < 15.0 deg, ablated > 40.0 deg",
        f"intact={shift_on:.2f} deg vs Dm9-ablated={shift_off:.2f} deg", p_cc,
    )

    # (b) Dorsal UV/Green skylight 4th CX compass cue (< 20 deg EPG heading error without DRA polarization)
    vp_sky = CompoundEyeVisionPort(
        cfg=VisionConfig(stochastic_photons=False, vision_arena="spherical_360", enable_dm9_color_constancy=False),
        device=DEVICE,
        seed=SEED,
    )
    pan = PanCNSPlasticity(eng, dt_ms=1.0)
    sky_errs: list[float] = []
    h_sky, w_sky = 36, 72
    el_grid = np.linspace(0.5 * math.pi, -0.5 * math.pi, h_sky)[:, None]
    az_grid = np.linspace(-math.pi, math.pi, w_sky)[None, :]
    dorsal_m = (el_grid > math.radians(10.0)).astype(np.float32)

    for tgt_deg in (-60.0, 0.0, +60.0):
        eng.reset_state()
        pan.reset_state()
        vp_sky.reset()
        grad = np.cos(az_grid - math.radians(tgt_deg)) * dorsal_m
        img = np.zeros((h_sky, w_sky, 4), dtype=np.float32)
        img[:, :, 1] = np.clip(0.45 - 0.35 * grad, 0.05, 0.95)
        img[:, :, 3] = np.clip(0.45 + 0.35 * grad, 0.05, 0.95)
        img[:, :, 2] = 0.25
        lum6, chroma6 = vp_sky._parse_and_sample_vision(img)
        for _ in range(180):
            vp_sky._step_photoreceptors_1ms(lum6, chroma6, stochastic=False)
        sky_deg_val = vp_sky.sky_uv_green_strength
        sky_ang_val = vp_sky.sky_uv_green_azimuth_rad
        for _ in range(200):
            pan.step_1ms(eng, sky_grad_degree=sky_deg_val, sky_grad_angle_rad=sky_ang_val, return_metrics=False)
            eng.step_1ms()
        epg_act = eng._epg_trace
        ex = float((epg_act * pan.epg_cos).sum().item())
        ey = float((epg_act * pan.epg_sin).sum().item())
        epg_deg = math.degrees(math.atan2(ey, ex))
        sky_errs.append(_circ_abs_diff_deg(epg_deg, tgt_deg))

    mean_sky_err = float(np.mean(sky_errs))
    max_sky_err = float(np.max(sky_errs))
    w_sky_cue = pan.cx_cue_weights_4[3]
    p_sky = (mean_sky_err < 20.0) and (max_sky_err < 20.0) and (w_sky_cue > 0.50)
    scorecard.record(
        bid, domain, "Dorsal UV/Green skylight 4th CX compass cue (EPG error, zero DRA pol)",
        "Sancer (Curr. Biol. 2019); Warren (JEB 2019)", "Spectral sky azimuth anchors EPG (<20 deg)",
        "mean & max err < 20.0 deg, w_sky > 0.50",
        f"mean_err={mean_sky_err:.2f} deg (max {max_sky_err:.2f} deg, w_sky={w_sky_cue:.2f})", p_sky,
    )

    # (c) Repeated looming LC9/LC31 temporal threat summation (>= 3.0x single brief loom)
    vp.cfg.enable_dm9_color_constancy = True
    lc9_i = eng.resolve_indices("LC9")
    lc31_i = eng.resolve_indices("LC31")
    assert len(lc9_i) >= 8 and len(lc31_i) >= 8

    h_l, w_l = 32, 64
    yy, xx = np.mgrid[0:h_l, 0:w_l]
    bg_l = np.full((h_l, w_l, 3), 0.75, dtype=np.float32)
    loom_frames = []
    for t_i in range(40):
        rad = 2.0 + 10.0 * (t_i / 39.0)
        fr = bg_l.copy()
        fr[((yy - h_l // 2) ** 2 + (xx - w_l // 2) ** 2) <= rad * rad] = 0.04
        loom_frames.append(fr)

    def _run_loom_seq(n_looms: int) -> tuple[int, float]:
        eng.reset_state()
        vp.reset()
        for _ in range(55):
            vp.step_1ms(eng, vision=bg_l, return_metrics=False)
            eng.step_1ms()
        sp_last = 0
        max_thr = 0.0
        for k in range(n_looms):
            for fr in loom_frames:
                vp.step_1ms(eng, vision=fr, return_metrics=False)
                sp = eng.step_1ms()
                if k == n_looms - 1:
                    sp_last += int(sp[lc9_i].sum().item()) + int(sp[lc31_i].sum().item())
                    max_thr = max(max_thr, float(vp.u_threat_lp.max().item()))
            for _ in range(12):
                vp.step_1ms(eng, vision=bg_l, return_metrics=False)
                eng.step_1ms()
        return sp_last, max_thr

    sp_1, thr_1 = _run_loom_seq(1)
    sp_5, thr_5 = _run_loom_seq(5)
    loom_sum_ratio = sp_5 / max(sp_1, 1)
    thr_ratio = thr_5 / max(thr_1, 1e-6)
    p_lc931 = (loom_sum_ratio >= 3.0) and (thr_ratio >= 3.0)
    scorecard.record(
        bid, domain, "Repeated looming LC9/LC31 temporal threat summation (5 vs 1 loom)",
        "Zacarias et al. (Nat. Commun. 2018)", "Repeated looms summate onto freezing circuit",
        "spikes_5 / spikes_1 >= 3.0x, u_threat >= 3.0x",
        f"{loom_sum_ratio:.2f}x ({sp_1} -> {sp_5} sp; u_threat {thr_1:.2f} -> {thr_5:.2f}, {thr_ratio:.2f}x)",
        p_lc931,
    )

    # (d) DNp09 walking-speed defensive freezing shunt (standing >> running, Zacarias 2018)
    dnp09_i = eng.resolve_indices("DNp09")
    assert len(dnp09_i) >= 2

    def _dnp09_hz(speed_mm_s: float) -> float:
        eng.reset_state()
        eng.set_locomotor_speed_mm_s(speed_mm_s)
        sp_s = 0.0
        for i in range(250):
            eng.add_external_conductance(dnp09_i, g_exc_nS=4.5)
            sp = eng.step_1ms()
            if i >= 50:
                sp_s += float(sp[dnp09_i].mean().item())
        eng.set_locomotor_speed_mm_s(0.0)
        return sp_s / 0.20

    r_stand = _dnp09_hz(0.5)
    r_run = _dnp09_hz(10.0)
    shunt_ratio = r_stand / max(r_run, 1.0)
    p_dnp09 = (r_stand >= 40.0) and (r_run <= 10.0) and (shunt_ratio >= 5.0)
    scorecard.record(
        bid, domain, "DNp09 walking-speed freezing shunt (standing 0.5 vs running 10 mm/s)",
        "Zacarias et al. (Nat. Commun. 2018)", "Slow/paused flies freeze; running flies flee",
        "stand >= 40 Hz, run <= 10 Hz, stand >> run",
        f"standing={r_stand:.1f} Hz vs running={r_run:.1f} Hz", p_dnp09,
    )

    scorecard.finish_benchmark(
        bid, "test_b20_color_constancy_skylight_and_defensive_choice", domain, cite, time.perf_counter() - t0
    )

    assert p_cc, f"B20a Dm9 color constancy failed: on={shift_on:.2f} deg, off={shift_off:.2f} deg"
    assert p_sky, f"B20b Skylight CX compass failed: mean={mean_sky_err:.2f}, max={max_sky_err:.2f}, w_sky={w_sky_cue:.2f}"
    assert p_lc931, f"B20c LC9/LC31 summation failed: sp={sp_1}->{sp_5} ({loom_sum_ratio:.2f}x), thr={thr_1:.2f}->{thr_5:.2f}"
    assert p_dnp09, f"B20d DNp09 walking shunt failed: stand={r_stand:.1f} Hz, run={r_run:.1f} Hz"


# ---------------------------------------------------------------------------
# Unified FlyNet v1.4.0 Markdown Scorecard Renderer (B1-B20, 84 Sub-Metrics)
# ---------------------------------------------------------------------------


def render_v140_markdown(
    collector: ScorecardCollector,
    *,
    num_neurons: int,
    total_elapsed_s: float,
    preset: str = PRESET,
    device: str = DEVICE,
    seed: int = SEED,
) -> str:
    """Render the unified FlyNet v1.4.0 B1-B20 (20 benchmarks, 84 sub-metrics) Markdown scorecard."""
    n_bench = len(collector.benchmarks)
    n_bench_pass = sum(1 for b in collector.benchmarks if b.passed)
    all_metrics = [m for b in collector.benchmarks for m in b.metrics]
    n_metrics = len(all_metrics)
    n_metrics_pass = sum(1 for m in all_metrics if m.passed)
    status_label = (
        "ALL PASSED" if (n_bench == n_bench_pass and n_metrics == n_metrics_pass) else "ATTENTION REQUIRED"
    )

    lines: list[str] = [
        "# FlyNet v1.4.0 — Quantitative *In Vivo* Wet-Lab Validation Scorecard",
        "",
        (
            f"**Scorecard Status:** `{n_bench_pass} / {n_bench}` Benchmarks Passed "
            f"(`{n_metrics_pass} / {n_metrics}` quantitative *in vivo* sub-metrics within published tolerance bands — **{status_label}**)"
        ),
        "",
        (
            "This document is automatically generated from live deterministic runs of "
            "[`tests/test_r3_invivo_validation.py`](../tests/test_r3_invivo_validation.py) (`B1–B10`) and "
            "[`tests/test_r4_invivo_validation.py`](../tests/test_r4_invivo_validation.py) (`B11–B20`). "
            "Every measured value below comes directly from executing FlyNet v1.4.0's intact `MaleCNS v1.0` "
            "biophysical CNS engine, 2-level 8-branch 3D dendritic cables, 3D voxelized spatial neuromodulation "
            "PDE grid, developmental connectome individuality, SEZ cibarial CPG & DN–AN premotor coordination, "
            "5-zone Mushroom Body plasticity, emergent `ER5`/`ExR1` slow-wave sleep & Stage-2 `SHY` homeostasis, "
            "`Dm9` von Kries color constancy & dorsal skylight CX compass, defensive `LC9`/`LC31`/`DNp09` action "
            "selection, gut enteroendocrine macronutrients & `Nemuri` neuro-immunology, adult `JH`/`20E`/chill-coma/"
            "`Hsp70` physiology, sexually dimorphic female circuits, `0.820 mg` `57-DOF` Hill/Weis-Fogh/gaze/antennal "
            "`MuJoCo` biomechanics, 3D ethology arena & two-fly social dyads, 3-state optogenetics rig, and virtual "
            "bath pharmacology manager."
        ),
        "",
        "---",
        "",
        "## 1. Execution Configuration & Reproduction",
        "",
        "| Parameter | Value |",
        "| :--- | :--- |",
        "| FlyNet Version | `v1.4.0` |",
        f"| Connectome Preset | `{preset}` (`{num_neurons:,}` neurons) |",
        f"| Compute Device | `{device}` |",
        f"| Deterministic Seed | `{seed}` |",
        f"| Total Wall-Clock Runtime | `{total_elapsed_s:.2f} s` |",
        "| Pytest Verification Command | `pytest tests/test_r3_invivo_validation.py tests/test_r4_invivo_validation.py -v` |",
        "| Scorecard Regeneration Command | `python tests/test_r4_invivo_validation.py --write-docs` |",
        "",
        "---",
        "",
        "## 2. Benchmark Summary (B1–B20)",
        "",
        "| ID | Domain | Benchmark Test | Sub-Metrics | CPU Time | Status |",
        "| :--- | :--- | :--- | :---: | ---: | :---: |",
    ]

    for b in collector.benchmarks:
        sub_pass = sum(1 for m in b.metrics if m.passed)
        sub_tot = len(b.metrics)
        badge = "PASS" if b.passed else "FAIL"
        lines.append(
            f"| **{b.benchmark_id}** | {b.domain} | `{b.test_name}` | "
            f"`{sub_pass}/{sub_tot}` | `{b.elapsed_s:.2f} s` | **{badge}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Detailed Quantitative *In Vivo* Validation Matrix",
            "",
            "| ID | Circuit Metric | Published *In Vivo* Value | Tolerance Band | Measured FlyNet Value | Primary Citation | Status |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :---: |",
        ]
    )

    for m in all_metrics:
        badge = "PASS" if m.passed else "FAIL"
        lines.append(
            f"| **{m.benchmark_id}** | {m.metric} | {m.invivo_target} | "
            f"`{m.tolerance_band}` | `{m.measured}` | {m.citation} | **{badge}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Methodological Notes",
            "",
            "- **B1 (Unipolar T-Junction Electrotonics):** Under `MaleCNS v1.0` passive cell-body-fiber coupling (`g_cbf = 0.045 * C_soma`), dendritic-to-somatic glomerular DC transfer (`dV_soma / dV_dend`) lies directly in the Gouwens & Wilson (2009) `0.50–0.75` band, while somatic-to-dendritic transfer (`dV_dend / dV_soma`) reflects the asymmetric soma-vs-dendrite impedance divider (`R_soma > R_dend`) with monotonic attenuation `dV_soma > dV_dend > dV_siz > 0` and authentic backpropagating somatic spikelets.",
            "- **B2 (`lite_6k` Antennal Lobe Convergence):** Because `lite_6k` retains a subsampled fraction of peripheral ORNs per glomerulus (`6 / 74` `ORN_DM1` cells) relative to intact `fast_75k` / `full_malecns`, the `DM1_lPN` divisive-normalization assay drives the intact `lLN2F`/`lLN2P` GABAergic ALLN microcircuit at physiological broad-odor rates alongside `WorldAndNaturalRLPort` background odorant stimulation, confirming genuine `Rdl`-mediated lateral suppression and partial rescue under `10 uM` `picrotoxin` (sparing `GABA_B`).",
            "- **B4 (`Orb2` & `Radish` Kinetics):** Spaced (`4 x 2 s`, `6 s` ITI) and massed (`1 x 8 s`, `24 s` rest) consolidation protocols integrate the full 32-second molecular `CSW -> ERK -> CREB -> Orb2 / Radish` cascade at `dt_ms = 10.0` with `edge_update_interval_ms = 5`.",
            "- **B9 (`GtACR1` Dynamic `E_Cl`):** `GtACR1` binds dynamically to `engine.e_gaba_vec` (live `kazachoc` KCC Nernst `E_Cl`). Resting Cl- clamp potential is measured at resting membrane potential (`[-72, -62] mV`), and spike-silencing efficacy (`>= 90%`) is verified under suprathreshold synaptic drive in the presence of `250 uM` `picrotoxin`.",
            "- **B10 (`Ort` Histamine Sparing):** On `lite_6k` (where retinal `L1-L5` `w_ort` edges are absent and replaced by `CompoundEyeVisionPort`), `Ort` histamine (`tau = 1.6 ms`) immunity to `250 uM` `picrotoxin` is verified directly through the engine's `tau_gaba_vec < 3.0 ms` `Ort`-sparing branch alongside full `Rdl` vs. `GluCla` differential blockade.",
            "- **B11 (3D Volume-Transmission PDE Steady State):** Spatial decay length scales (`DA`, `5-HT`, `NO`, `OA`) and `dDAT`/`EG` perturbations are integrated to `15–20 s` steady state at `dt_ms = 5.0` (well within the explicit FTCS CFL limit, `CFL < 0.03 << 0.50`), while heterogeneous-`EG` mass conservation is verified over `1,000` continuous `1.0 ms` steps across both Brain and VNC compartments.",
            "- **B12 (Individual Connectome Checkpointing):** Cross-seed `.npz` checkpointing verifies exact `0.0` voltage, weight, and spike drift with `allow_pickle=False` when reloading an individualized organism (`individual_seed=777`) saved at prime timestamp `t = 27 ms` into a fresh baseline organism (`individual_seed=None`).",
            "- **B14 & B15 (Accelerated Endocrine, Immune & Thermal Time Scales):** Multi-hour physiological cascades (6 h Toll/IMD/Nemuri/Upd3 immune progression, 5 vs. 60 min chill-coma `[K+]_h` hyperkalemia & CCRT, and 37.5 min sublethal `36.5 C` `Hsp70` priming) use `viscera.endocrine_speedup` while keeping all neural/glial membrane and synaptic steps at exact `1.0 ms` biological resolution.",
            "- **B19 (`ER5` Slow-Wave Sleep & `SHY`):** Slow-wave `0.70–1.10 Hz` oscillations emerge biophysically from `ER5` `Dmca1D`/`dNR1`/`dSK` membrane and calcium dynamics without any exogenous wall-clock sine wave; Stage-2 `SHY` downscaling is tested across both Mushroom Body `KC -> MBON` weights (within `[w_init, w_max]`) and Pan-CNS `CX` plastic weights while confirming `< 1.0%` drift on consolidated `Orb2` prion LTM synapses.",
            "- **B20 (`Dm9` Color Constancy & Dorsal Skylight Compass):** Receptor-level von Kries gain adaptation and multi-columnar `Dm9` excitatory feedback are evaluated after `450 ms` chromatic equilibration (`tau_vK = 120 ms`) under a `3x` Green ambient illuminant shift (`enable_dm9_color_constancy=True` vs `False`); dorsal UV/Green skylight azimuth navigation is evaluated across `-60`, `0`, and `+60 deg` with zero `DRA` polarization input.",
            "",
            "---",
            "",
            "## 5. Primary Literature Citations",
            "",
            "- Allen, M. J. et al. (2006). Giant fiber escape system physiology. *J. Neurobiol.* 66.",
            "- Aso, Y. et al. (2019). Nitric oxide acts as a cotransmitter in a subset of dopaminergic neurons to diversify memory dynamics. *eLife* 8:e49257.",
            "- Azevedo, A. W. et al. (2020). A size principle for recruitment of *Drosophila* leg motor neurons. *eLife* 9:e56754.",
            "- Bainton, R. J. et al. (2000). Dopamine modulates acute responses to cocaine, nicotine and ethanol in *Drosophila*. *Curr. Biol.* 10:187–194.",
            "- Bennet-Clark, H. C. (1999). Resonators in insect sound production: how insect loud voices work. *J. Exp. Biol.* 202:3347–3357.",
            "- Bhandawat, V. et al. (2007). Sensory processing in the *Drosophila* antennal lobe increases reliability and separability of ensemble odor representations. *Nat. Neurosci.* 10:1474–1482.",
            "- Braun, J. et al. (2024). Descending networks transform command signals into population motor control. *Nature* 630:686–694.",
            "- Buchanan, S. M. et al. (2015). Neuronal control of locomotor handedness in *Drosophila*. *PNAS* 112:6700–6705.",
            "- Bushey, D., Tononi, G. & Cirelli, C. (2011). Sleep and synaptic homeostasis: structural evidence in *Drosophila*. *Science* 332:1576–1581.",
            "- Caron, S. J. C. et al. (2013). Random convergence of olfactory inputs in the *Drosophila* mushroom body. *Nature* 497:113–117.",
            "- Cellini, B. & Mongeau, J.-M. (2020). Active vision shapes and coordinates flight motor responses in flies. *PNAS* 117:23085–23095.",
            "- Cohn, R., Morantte, I. & Ruta, V. (2015). Coordinated and compartmentalized neuromodulation shapes sensory processing in *Drosophila*. *Cell* 163:1742–1755.",
            "- Cragg, S. J. & Rice, M. E. (2004). DAncing past the DAT at a DA synapse. *Trends Neurosci.* 27:270–277.",
            "- Demir, M. et al. (2020). Walking *Drosophila* navigate complex plumes using stochastic decisions biased by the timing of odor encounters. *eLife* 9:e57524.",
            "- Dickinson, M. H. & Tu, M. S. (1997). The function of dipteran flight muscle. *Comp. Biochem. Physiol. A* 116:223–238.",
            "- Donlea, J. M. et al. (2018). Recurrent circuitry for balancing sleep need and sleep. *Neuron* 97:378–389.",
            "- Gouwens, N. W. & Wilson, R. I. (2009). Signal propagation in *Drosophila* central neurons. *J. Neurosci.* 29:6239–6249.",
            "- Govorunova, E. G. et al. (2015). Natural light-gated anion channels: A family of microbial rhodopsins for advanced optogenetics. *Science* 349:647–650.",
            "- Green, J. et al. (2017). A neural circuit architecture for angular integration in *Drosophila*. *Nature* 546:101–106.",
            "- Gu, H. & O'Dowd, D. K. (2006). Cholinergic synaptic transmission in adult *Drosophila* Kenyon cells in situ. *J. Neurosci.* 26:265–272.",
            "- Handler, A. et al. (2019). Distinct dopamine receptor pathways underlie the temporal sensitivity of associative learning. *Cell* 178:60–75.",
            "- Heath, S. L. et al. (2020). Circuit mechanisms underlying chromatic encoding in *Drosophila* photoreceptors. *Curr. Biol.* 30:264–275.",
            "- Hige, T. et al. (2015). Heterosynaptic plasticity underlies aversive olfactory learning in *Drosophila*. *Neuron* 88:985–998.",
            "- Hill, A. V. (1938). The heat of shortening and the dynamic constants of muscle. *Proc. R. Soc. Lond. B* 126:136–195.",
            "- Hindmarsh Sten, T. et al. (2021). Sexual arousal gates visual processing during *Drosophila* courtship. *Nature* 595:549–553.",
            "- Inagaki, H. K. et al. (2014). Optogenetic control of *Drosophila* using a red-shifted channelrhodopsin reveals experience-dependent influences on courtship. *Nat. Methods* 11:325–332.",
            "- Ishimoto, H., Sakai, T. & Kitamoto, T. (2009). Ecdysone signaling regulates the formation of long-term courtship memory in adult *Drosophila melanogaster*. *PNAS* 106:6381–6386.",
            "- Klapoetke, N. C. et al. (2014). Independent optical excitation of distinct neural populations. *Nat. Methods* 11:338–346.",
            "- Klapoetke, N. C. et al. (2017). Ultra-selective looming detection from radial motion opponency. *Nature* 551:237–241.",
            "- Kohl, J. et al. (2013). A bidirectional circuit switch reroutes pheromone signals in male and female brains. *Cell* 155:1610–1623.",
            "- Krebs, R. A. & Feder, M. E. (1998). Hsp70 and larval thermotolerance in *Drosophila melanogaster*: how much is enough and when is more too much? *J. Insect Physiol.* 44:1091–1101.",
            "- Kuo, T.-H. & Williams, J. A. (2014). Increased sleep promotes survival during a bacterial infection in *Drosophila*. *Sleep* 37:1077–1086.",
            "- Lehmann, F.-O., Sane, S. P. & Dickinson, M. H. (2005). The aerodynamic effects of wing-wing interaction in flapping insect wings. *J. Exp. Biol.* 208:3075–3092.",
            "- Lemaitre, B. & Hoffmann, J. (2007). The host defense of *Drosophila melanogaster*. *Annu. Rev. Immunol.* 25:697–743.",
            "- Lin, H.-H. et al. (2016). Hormonal modulation of pheromone detection enhances male courtship success. *Neuron* 90:1272–1285.",
            "- Lin, J. Y. et al. (2013). ReaChR: a red-shifted variant of channelrhodopsin enables deep transcranial optogenetic excitation. *Nat. Neurosci.* 16:1499–1508.",
            "- Lindsay, T. et al. (2017). Optogenetic analysis of synaptic transmission in the *Drosophila* flight steering system. *Curr. Biol.* 27.",
            "- Linneweber, G. A. et al. (2020). A neurodevelopmental origin of behavioral individuality in the *Drosophila* visual system. *Science* 367:1112–1119.",
            "- Liu, W. W. & Wilson, R. I. (2013). Glutamate is an inhibitory neurotransmitter in the *Drosophila* olfactory system. *PNAS* 110:10294–10299.",
            "- MacMillan, H. A. et al. (2015). Parallel ionoregulatory adjustments underlie phenotypic plasticity and evolution of *Drosophila* cold tolerance. *J. Exp. Biol.* 218:423–432.",
            "- Majumdar, A. et al. (2012). Critical role of amyloid-like oligomers of *Drosophila* Orb2 in the persistence of memory. *Cell* 148:515–529.",
            "- Manzo, A. et al. (2012). Motor neurons controlling fluid ingestion in *Drosophila*. *PNAS* 109:6307–6312.",
            "- Melis, J. M. et al. (2024). Machine learning reveals the control mechanics of an insect wing hinge. *Nature* 628:795–803.",
            "- Mohammad, F. et al. (2017). Optogenetic inhibition of behavior with anion channelrhodopsins. *Nat. Methods* 14:271–274.",
            "- Nagel, G. et al. (2003). Channelrhodopsin-2, a directly light-gated cation-selective membrane channel. *PNAS* 100:13940–13945.",
            "- Olsen, S. R. & Wilson, R. I. (2008). Lateral presynaptic inhibition mediates gain control in an olfactory circuit. *Nature* 452:956–960.",
            "- Olsen, S. R. et al. (2010). Divisive normalization in olfactory population codes. *Neuron* 66:287–299.",
            "- Owen, S. F. et al. (2019). Thermal constraints on in vivo optogenetic manipulations. *Nat. Neurosci.* 22:1061–1065.",
            "- Pagani, M. R. et al. (2009). Phosphatase SHP2 regulates the spacing effect for long-term memory induction. *Cell* 139:186–198.",
            "- Plaçais, P.-Y. et al. (2012). Slow oscillations in two pairs of dopaminergic neurons gate long-term memory formation in *Drosophila*. *Nat. Neurosci.* 15:592–599.",
            "- Raccuglia, D. et al. (2019). Network-specific synchronization of electrical slow-wave oscillations regulates sleep drive in *Drosophila*. *Curr. Biol.* 29:3611–3621.",
            "- Sancer, G. et al. (2019). Modality-specific circuits for skylight orientation in the fly visual system. *Curr. Biol.* 29:2812–2825.",
            "- Sapkal, N. et al. (2024). Neural circuit mechanisms underlying context-specific halting in *Drosophila*. *Nature* 634:191–200.",
            "- Schretter, C. E. et al. (2020). Cell types and neuronal circuitry underlying female aggression in *Drosophila*. *eLife* 9:e58942.",
            "- Seelig, J. D. & Jayaraman, V. (2015). Neural dynamics for landmark orientation and angular path integration. *Nature* 521:186–191.",
            "- Shin, M., Copeland, J. M. & Venton, B. J. (2020). Real-time measurement of stimulated dopamine release in compartments of the adult *Drosophila melanogaster* mushroom body. *Anal. Chem.* 92:14398–14407.",
            "- Steck, K. et al. (2018). Internal amino acid state modulates yeast taste neurons to support protein homeostasis in *Drosophila*. *eLife* 7:e31625.",
            "- Suver, M. P. et al. (2012). Octopamine neurons mediate flight-induced modulation of visual processing in *Drosophila*. *Curr. Biol.* 22:2294–2302.",
            "- Suver, M. P. et al. (2023). Active antennal movements in *Drosophila* support wind-direction sensing. *Curr. Biol.* 33:1322–1334.",
            "- Tanouye, M. A. & Wyman, R. J. (1980). Motor outputs of giant nerve fiber in *Drosophila*. *J. Neurophysiol.* 44:405–421.",
            "- Toda, H. et al. (2019). A sleep-inducing gene, *nemuri*, links sleep and immune function in *Drosophila*. *Science* 363:509–515.",
            "- Turner, G. C. et al. (2008). Olfactory representations by *Drosophila* mushroom body neurons. *J. Neurophysiol.* 99:734–746.",
            "- Wang, F. et al. (2020). Neural circuitry linking mating and egg laying in *Drosophila* females. *Nature* 579:101–105.",
            "- Wang, K. et al. (2021). Neural circuit mechanisms of sexual receptivity in *Drosophila* females. *Nature* 589:577–581.",
            "- Warmke, J. W. et al. (1997). Functional expression of *Drosophila* para sodium channels. *J. Gen. Physiol.* 110:119–133.",
            "- Warren, T. L., Giraldo, Y. M. & Dickinson, M. H. (2019). Celestial navigation in *Drosophila*. *J. Exp. Biol.* 222:jeb186148.",
            "- Worrell, J. W. & Levine, R. B. (2008). Characterization of voltage-dependent Ca2+ currents in identified *Drosophila* motoneurons in situ. *J. Neurophysiol.* 100:868–878.",
            "- Yapici, N. et al. (2008). A receptor that mediates the post-mating switch in *Drosophila* reproductive behaviour. *Nature* 451:33–37.",
            "- Yapici, N. et al. (2016). A taste circuit that regulates ingestion by integrating food and hunger signals. *Cell* 165:715–729.",
            "- Zacarias, R. et al. (2018). Speed dependent descending control of freezing behavior in *Drosophila melanogaster*. *Nat. Commun.* 9:3650.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Explicit CLI Entrypoint (`--write-docs` runs unified B1-B20 scorecard)
# ---------------------------------------------------------------------------


def run_all_benchmarks(*, write_docs: bool = False, docs_path: Path | None = None) -> ScorecardCollector:
    """Execute all 20 quantitative *in vivo* benchmarks (B1-B20) and optionally emit `docs/VALIDATION.md`."""
    import test_r3_invivo_validation as r3

    t_all = time.perf_counter()
    eng = _make_base_engine()
    collector = ScorecardCollector()

    with tempfile.TemporaryDirectory(prefix="flynet_val_v140_") as tmp_dir:
        tmp = Path(tmp_dir)
        runners: list[tuple[str, Callable[[], None]]] = [
            # B1-B10 (v1.3.0 core biophysics, circuits, optogenetics & pharmacology)
            ("B1", lambda: r3.test_b01_unipolar_alpn_biophysics(eng, collector)),
            ("B2", lambda: r3.test_b02_al_orn_pn_divisive_normalization(eng, collector)),
            ("B3", lambda: r3.test_b03_mb_sparsity_forward_ltd_backward_relief_3iy(eng, collector)),
            ("B4", lambda: r3.test_b04_mb_spaced_vs_massed_ltm_arm(eng, collector)),
            ("B5", lambda: r3.test_b05_cx_epg_compass_fwhm_dark_persistence(eng, collector)),
            ("B6", lambda: r3.test_b06_leg_mn_henneman_sif_recruitment(eng, collector)),
            ("B7", lambda: r3.test_b07_giant_fiber_latencies_ff_and_pharmacology(eng, collector)),
            ("B8", lambda: r3.test_b08_flight_wbf_lift_steering_and_octopamine(eng, collector)),
            ("B9", lambda: r3.test_b09_optogenetics_3state_cuticle_and_heating(eng, collector)),
            ("B10", lambda: r3.test_b10_pharmacology_selectivity_washout_and_ckpt(eng, collector, tmp)),
            # B11-B20 (v1.4.0 expanded whole-organism neuroethology & physiology)
            ("B11", lambda: test_b11_3d_spatial_neuromodulation_length_scales(eng, collector)),
            ("B12", lambda: test_b12_developmental_individuality_and_handedness(eng, collector, tmp)),
            ("B13", lambda: test_b13_sez_cibarial_cpg_and_dn_an_coordination(eng, collector)),
            ("B14", lambda: test_b14_gut_ee_macronutrients_and_nemuri_immune_sleep(eng, collector)),
            ("B15", lambda: test_b15_adult_jh_20e_chill_coma_and_hsp70_priming(eng, collector)),
            ("B16", lambda: test_b16_hill_muscle_clap_fling_gaze_and_antennae(eng, collector)),
            ("B17", lambda: test_b17_female_dimorphic_courtship_rejection_oviposition_aggression(eng, collector)),
            ("B18", lambda: test_b18_3d_ethology_arena_and_two_fly_social_dyad(eng, collector)),
            ("B19", lambda: test_b19_er5_slow_wave_sleep_and_shy_homeostasis(eng, collector)),
            ("B20", lambda: test_b20_color_constancy_skylight_and_defensive_choice(eng, collector)),
        ]
        for bid, fn in runners:
            fn()
            rec = collector.benchmarks[-1]
            status = "PASS" if rec.passed else "FAIL"
            print(
                f"[{status}] {bid:3s} {rec.domain:44s} "
                f"({sum(m.passed for m in rec.metrics)}/{len(rec.metrics)} metrics, {rec.elapsed_s:.2f}s)",
                flush=True,
            )

    total_s = time.perf_counter() - t_all
    n_pass = sum(1 for b in collector.benchmarks if b.passed)
    all_m = [m for b in collector.benchmarks for m in b.metrics]
    m_pass = sum(1 for m in all_m if m.passed)
    print(
        f"\nUnified v1.4.0 Scorecard complete: {n_pass}/{len(collector.benchmarks)} benchmarks "
        f"({m_pass}/{len(all_m)} sub-metrics) passed in {total_s:.2f}s.",
        flush=True,
    )

    if write_docs:
        out_path = (
            docs_path
            if docs_path is not None
            else (Path(__file__).resolve().parents[1] / "docs" / "VALIDATION.md")
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        md = render_v140_markdown(
            collector,
            num_neurons=eng.num_neurons,
            total_elapsed_s=total_s,
            preset=PRESET,
            device=DEVICE,
            seed=SEED,
        )
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote unified validation scorecard to {out_path.name} ({out_path.stat().st_size} bytes).", flush=True)

    return collector


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run FlyNet v1.4.0 unified B1-B20 quantitative in vivo validation scorecard."
    )
    parser.add_argument(
        "--write-docs",
        action="store_true",
        help="Write generated unified Markdown scorecard (B1-B20) to docs/VALIDATION.md.",
    )
    parser.add_argument(
        "--docs-path",
        type=Path,
        default=None,
        help="Optional override output path for the Markdown scorecard.",
    )
    args = parser.parse_args(argv)
    collector = run_all_benchmarks(write_docs=args.write_docs, docs_path=args.docs_path)
    return 0 if all(b.passed for b in collector.benchmarks) else 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
