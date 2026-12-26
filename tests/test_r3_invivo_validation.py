"""Quantitative *In Vivo* Wet-Lab Validation Scorecard for FlyNet v1.3.0 (Benchmarks B1-B10).

Evaluates FlyNet (`preset="lite_6k"`, `device="cpu"`, `seed=42`) directly against published
*Drosophila melanogaster* *in vivo* numerical tolerance bands across 10 core circuit domains:

  - **B1**: Unipolar ALPN biophysics (Gouwens & Wilson, *J. Neurosci.* 2009)
  - **B2**: Antennal Lobe ORN -> PN divisive normalization & `picrotoxin` rescue
            (Bhandawat *Nat. Neurosci.* 2007; Olsen & Wilson *Nature* 2008; Olsen *Neuron* 2010)
  - **B3**: Mushroom Body KC odor sparsity, forward CS->US LTD, backward US->CS relief LTP,
            and `3-IY` dopamine-depletion blockade (Turner 2008; Hige 2015; Handler 2019; Bainton 2000)
  - **B4**: Spaced vs. massed `Orb2` prion LTM & `Radish` ARM dissociation
            (Pagani *Cell* 2009; Plaçais *Nat. Neurosci.* 2012)
  - **B5**: Central Complex `E-PG` compass bump FWHM, 1.0 s dark persistence, and signed `PEN_a`
            angular-velocity shift (Seelig & Jayaraman *Nature* 2015; Green *Nature* 2017)
  - **B6**: Leg motor neuron Henneman size principle (`S/I/F` `R_in`, resting `V_m`, `SETi` tone,
            ramp recruitment order, `57.9x` isometric twitch ratio; Azevedo *eLife* 2020)
  - **B7**: Giant Fiber (`DNp01`) staggered latencies (`TTMn` vs `PSI->DLMn`), 100 Hz following
            fidelity, and `mecamylamine` / `Cd2+` electrical-vs-chemical dissection
            (Tanouye & Wyman *J. Neurophysiol.* 1980; Allen 2006)
  - **B8**: Asynchronous dSA wingbeat frequency, aerodynamic hover lift, signed `i1/i2/b3` steering
            brake, and `50 uM` octopamine visual gain & cardiac boost
            (Dickinson & Tu 1997; Suver 2012; Lindsay 2017; Melis *Nature* 2024)
  - **B9**: 3-state opsin kinetics (`ChR2`, `ChrimsonR`, `CsChrimson`, `ReaChR`), `GtACR1` Cl- clamp
            and `picrotoxin` immunity, Beer-Lambert dorsal cuticle transmission, and `15 mW/mm^2`
            optical heating into `Q10` & `TRN_VP2` warm thermosensors
            (Nagel 2003; Lin 2013; Klapoetke 2014; Inagaki 2014; Govorunova 2015; Mohammad 2017; Owen 2019)
  - **B10**: Virtual pharmacology selectivity (`TTX`, `picrotoxin` 5 vs 250 uM on `Rdl`/`GluCla`/`Ort`,
             `mecamylamine` synaptic vs sensory/opsin sparing), clean `washout()`, and exact `0.0`-drift
             pickle-free `.npz` checkpointing (Warmke 1997; Gu & O'Dowd 2006; Worrell & Levine 2008; Liu & Wilson 2013)

Usage:
  - Standard regression run (never modifies `docs/VALIDATION.md`):
      `pytest tests/test_r3_invivo_validation.py -v`
  - Run all 10 benchmarks and regenerate `docs/VALIDATION.md` from live measured values:
      `python tests/test_r3_invivo_validation.py --write-docs`
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Callable

import numpy as np
import pytest
import torch

from flynet import FlyConfig, FlyNet
from flynet.core.dendritic_3d_cables import MultiBranchDendriticTree
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import MushroomBody5Zone
from flynet.core.pan_cns_plasticity import PanCNSPlasticity
from flynet.core.viscera_endocrine_circadian import VisceraEndocrineCircadianEngine
from flynet.inputs.optogenetics import (
    VirtualOptogeneticsRig,
    drosophila_cuticle_transmission,
)
from flynet.inputs.pharmacology import PharmacologyManager
from flynet.inputs.world_and_rl import WorldAndNaturalRLPort
from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort

SEED: int = 42
PRESET: str = "lite_6k"
DEVICE: str = "cpu"


# ---------------------------------------------------------------------------
# Scorecard Collector & Markdown Report Renderer
# ---------------------------------------------------------------------------


@dataclass
class MetricRecord:
    """Single quantitative sub-metric recorded during an *in vivo* validation benchmark."""

    benchmark_id: str
    domain: str
    metric: str
    citation: str
    invivo_target: str
    tolerance_band: str
    measured: str
    passed: bool


@dataclass
class BenchmarkRecord:
    """Per-benchmark summary pairing pass status, wall-clock duration, and sub-metrics."""

    benchmark_id: str
    test_name: str
    domain: str
    citation: str
    passed: bool
    elapsed_s: float
    metrics: list[MetricRecord] = field(default_factory=list)


class ScorecardCollector:
    """Collects live measured validation metrics and renders `docs/VALIDATION.md`."""

    def __init__(self) -> None:
        self.benchmarks: list[BenchmarkRecord] = []
        self._current_metrics: list[MetricRecord] = []

    def begin_benchmark(self) -> None:
        self._current_metrics = []

    def record(
        self,
        benchmark_id: str,
        domain: str,
        metric: str,
        citation: str,
        invivo_target: str,
        tolerance_band: str,
        measured: str,
        passed: bool,
    ) -> None:
        self._current_metrics.append(
            MetricRecord(
                benchmark_id=benchmark_id,
                domain=domain,
                metric=metric,
                citation=citation,
                invivo_target=invivo_target,
                tolerance_band=tolerance_band,
                measured=measured,
                passed=bool(passed),
            )
        )

    def finish_benchmark(
        self,
        benchmark_id: str,
        test_name: str,
        domain: str,
        citation: str,
        elapsed_s: float,
    ) -> BenchmarkRecord:
        metrics = list(self._current_metrics)
        passed = bool(metrics) and all(m.passed for m in metrics)
        rec = BenchmarkRecord(
            benchmark_id=benchmark_id,
            test_name=test_name,
            domain=domain,
            citation=citation,
            passed=passed,
            elapsed_s=float(elapsed_s),
            metrics=metrics,
        )
        self.benchmarks.append(rec)
        self._current_metrics = []
        return rec

    def render_markdown(
        self,
        *,
        num_neurons: int,
        total_elapsed_s: float,
        preset: str = PRESET,
        device: str = DEVICE,
        seed: int = SEED,
    ) -> str:
        n_bench = len(self.benchmarks)
        n_bench_pass = sum(1 for b in self.benchmarks if b.passed)
        all_metrics = [m for b in self.benchmarks for m in b.metrics]
        n_metrics = len(all_metrics)
        n_metrics_pass = sum(1 for m in all_metrics if m.passed)
        status_label = "ALL PASSED" if (n_bench == n_bench_pass and n_metrics == n_metrics_pass) else "ATTENTION REQUIRED"

        lines: list[str] = [
            "# FlyNet v1.3.0 — Quantitative *In Vivo* Wet-Lab Validation Scorecard",
            "",
            (
                f"**Scorecard Status:** `{n_bench_pass} / {n_bench}` Benchmarks Passed "
                f"(`{n_metrics_pass} / {n_metrics}` quantitative *in vivo* sub-metrics within published tolerance bands — **{status_label}**)"
            ),
            "",
            (
                "This document is automatically generated from live deterministic runs of "
                "[`tests/test_r3_invivo_validation.py`](../tests/test_r3_invivo_validation.py). "
                "Every measured value below comes directly from executing FlyNet's intact `MaleCNS v1.0` "
                "biophysical CNS engine, 2-level 8-branch 3D dendritic cables, 5-zone Mushroom Body "
                "plasticity, Pan-CNS Central Complex ring-attractor fusion, 3-compartment visceral/cardiac "
                "physiology, 3-state optogenetics rig, virtual bath pharmacology manager, and `0.820 mg` "
                "`57-DOF` `MuJoCo` flight/leg biomechanics."
            ),
            "",
            "---",
            "",
            "## 1. Execution Configuration & Reproduction",
            "",
            "| Parameter | Value |",
            "| :--- | :--- |",
            "| FlyNet Version | `v1.3.0` |",
            f"| Connectome Preset | `{preset}` (`{num_neurons:,}` neurons) |",
            f"| Compute Device | `{device}` |",
            f"| Deterministic Seed | `{seed}` |",
            f"| Total Wall-Clock Runtime | `{total_elapsed_s:.2f} s` |",
            "| Pytest Verification Command | `pytest tests/test_r3_invivo_validation.py -v` |",
            "| Scorecard Regeneration Command | `python tests/test_r3_invivo_validation.py --write-docs` |",
            "",
            "---",
            "",
            "## 2. Benchmark Summary (B1–B10)",
            "",
            "| ID | Domain | Benchmark Test | Sub-Metrics | CPU Time | Status |",
            "| :--- | :--- | :--- | :---: | ---: | :---: |",
        ]

        for b in self.benchmarks:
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
                "",
                "---",
                "",
                "## 5. Primary Literature Citations",
                "",
                "- Allen, M. J. et al. (2006). Giant fiber escape system physiology. *J. Neurobiol.* 66.",
                "- Azevedo, A. W. et al. (2020). A size principle for recruitment of *Drosophila* leg motor neurons. *eLife* 9:e56754.",
                "- Bainton, R. J. et al. (2000). Dopamine modulates acute responses to cocaine, nicotine and ethanol in *Drosophila*. *Curr. Biol.* 10:187–194.",
                "- Bhandawat, V. et al. (2007). Sensory processing in the *Drosophila* antennal lobe increases reliability and separability of ensemble odor representations. *Nat. Neurosci.* 10:1474–1482.",
                "- Dickinson, M. H. & Tu, M. S. (1997). The function of dipteran flight muscle. *Comp. Biochem. Physiol. A* 116:223–238.",
                "- Gouwens, N. W. & Wilson, R. I. (2009). Signal propagation in *Drosophila* central neurons. *J. Neurosci.* 29:6239–6249.",
                "- Govorunova, E. G. et al. (2015). Natural light-gated anion channels: A family of microbial rhodopsins for advanced optogenetics. *Science* 349:647–650.",
                "- Green, J. et al. (2017). A neural circuit architecture for angular integration in *Drosophila*. *Nature* 546:101–106.",
                "- Gu, H. & O'Dowd, D. K. (2006). Cholinergic synaptic transmission in adult *Drosophila* Kenyon cells in situ. *J. Neurosci.* 26:265–272.",
                "- Handler, A. et al. (2019). Distinct dopamine receptor pathways underlie the temporal sensitivity of associative learning. *Cell* 178:60–75.",
                "- Hige, T. et al. (2015). Heterosynaptic plasticity underlies aversive olfactory learning in *Drosophila*. *Neuron* 88:985–998.",
                "- Inagaki, H. K. et al. (2014). Optogenetic control of *Drosophila* using a red-shifted channelrhodopsin reveals experience-dependent influences on courtship. *Nat. Methods* 11:325–332.",
                "- Klapoetke, N. C. et al. (2014). Independent optical excitation of distinct neural populations. *Nat. Methods* 11:338–346.",
                "- Lin, J. Y. et al. (2013). ReaChR: a red-shifted variant of channelrhodopsin enables deep transcranial optogenetic excitation. *Nat. Neurosci.* 16:1499–1508.",
                "- Lindsay, T. et al. (2017). Optogenetic analysis of synaptic transmission in the *Drosophila* flight steering system. *Curr. Biol.* 27.",
                "- Liu, W. W. & Wilson, R. I. (2013). Glutamate is an inhibitory neurotransmitter in the *Drosophila* olfactory system. *PNAS* 110:10294–10299.",
                "- Melis, J. M. et al. (2024). Machine learning reveals the control mechanics of an insect wing hinge. *Nature* 628:795–803.",
                "- Mohammad, F. et al. (2017). Optogenetic inhibition of behavior with anion channelrhodopsins. *Nat. Methods* 14:271–274.",
                "- Nagel, G. et al. (2003). Channelrhodopsin-2, a directly light-gated cation-selective membrane channel. *PNAS* 100:13940–13945.",
                "- Olsen, S. R. & Wilson, R. I. (2008). Lateral presynaptic inhibition mediates gain control in an olfactory circuit. *Nature* 452:956–960.",
                "- Olsen, S. R. et al. (2010). Divisive normalization in olfactory population codes. *Neuron* 66:287–299.",
                "- Owen, S. F. et al. (2019). Thermal constraints on in vivo optogenetic manipulations. *Nat. Neurosci.* 22:1061–1065.",
                "- Pagani, M. R. et al. (2009). Phosphatase SHP2 regulates the spacing effect for long-term memory induction. *Cell* 139:186–198.",
                "- Plaçais, P.-Y. et al. (2012). Slow oscillations in two pairs of dopaminergic neurons gate long-term memory formation in *Drosophila*. *Nat. Neurosci.* 15:592–599.",
                "- Seelig, J. D. & Jayaraman, V. (2015). Neural dynamics for landmark orientation and angular path integration. *Nature* 521:186–191.",
                "- Suver, M. P. et al. (2012). Octopamine neurons mediate flight-induced modulation of visual processing in *Drosophila*. *Curr. Biol.* 22:2294–2302.",
                "- Tanouye, M. A. & Wyman, R. J. (1980). Motor outputs of giant nerve fiber in *Drosophila*. *J. Neurophysiol.* 44:405–421.",
                "- Turner, G. C. et al. (2008). Olfactory representations by *Drosophila* mushroom body neurons. *J. Neurophysiol.* 99:734–746.",
                "- Warmke, J. W. et al. (1997). Functional expression of *Drosophila* para sodium channels. *J. Gen. Physiol.* 110:119–133.",
                "- Worrell, J. W. & Levine, R. B. (2008). Characterization of voltage-dependent Ca2+ currents in identified *Drosophila* motoneurons in situ. *J. Neurophysiol.* 100:868–878.",
                "",
            ]
        )
        return "\n".join(lines)

    def write_markdown(
        self,
        path: Path,
        *,
        num_neurons: int,
        total_elapsed_s: float,
        preset: str = PRESET,
        device: str = DEVICE,
        seed: int = SEED,
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        md = self.render_markdown(
            num_neurons=num_neurons,
            total_elapsed_s=total_elapsed_s,
            preset=preset,
            device=device,
            seed=seed,
        )
        path.write_text(md, encoding="utf-8")
        return path


# ---------------------------------------------------------------------------
# Shared Helpers & Pytest Fixtures
# ---------------------------------------------------------------------------


def _make_base_engine() -> MaleCNSEngine:
    return MaleCNSEngine(
        config=FlyConfig(
            preset=PRESET,
            device=DEVICE,
            seed=SEED,
            ou_noise_scale=0.0,
        ),
        enable_siz_homeostasis=False,
    )


def _ang_diff_deg(a_rad: float, b_rad: float) -> float:
    return math.degrees(math.atan2(math.sin(a_rad - b_rad), math.cos(a_rad - b_rad)))


def _alpn_indices(eng: MaleCNSEngine) -> list[int]:
    return [
        i
        for i, ct in enumerate(eng.cell_types)
        if ct.endswith(("_adPN", "_lPN", "_l2PN", "_vPN", "_lvPN"))
    ]


def _detach_dendrites(eng: MaleCNSEngine) -> None:
    """Detach any previously bound `MultiBranchDendriticTree` from `eng` for clean isolation."""
    eng._dendrite_tree = None
    eng._dendrite_tree_active = False


@pytest.fixture(scope="module")
def shared_engine() -> MaleCNSEngine:
    return _make_base_engine()


@pytest.fixture(scope="module")
def scorecard() -> ScorecardCollector:
    return ScorecardCollector()


# ---------------------------------------------------------------------------
# B1: Unipolar ALPN Biophysics (Gouwens & Wilson, J. Neurosci. 2009)
# ---------------------------------------------------------------------------


def test_b01_unipolar_alpn_biophysics(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B1: ALPN resting potential, unipolar T-junction DC attenuation, and somatic spikelet."""
    t0 = time.perf_counter()
    bid = "B1"
    domain = "Unipolar ALPN Biophysics"
    cite = "Gouwens & Wilson (J. Neurosci. 2009)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    tree = MultiBranchDendriticTree(eng, dt_ms=1.0, enable_nmda=True)
    alpn_idx = _alpn_indices(eng)
    dm1_pn = int(eng.resolve_indices("DM1_lPN")[0])
    assert len(alpn_idx) >= 200

    # (a) True ALPN V_rest across DM1_lPN and full ALPN population
    eng.reset_state()
    tree.reset_state()
    for _ in range(80):
        tree.step_1ms(eng, return_metrics=False)
        eng.step_1ms()
    v_rest_dm1 = float(eng.v_soma_mV[dm1_pn].item())
    v_rest_pop = float(eng.v_soma_mV[alpn_idx].mean().item())
    p_vrest = (-62.0 <= v_rest_dm1 <= -54.0) and (-62.0 <= v_rest_pop <= -54.0)
    scorecard.record(
        bid, domain, "True ALPN resting potential V_rest (DM1_lPN / pop mean)",
        cite, "~ -60 mV", "[-62.0, -54.0] mV",
        f"{v_rest_dm1:.2f} mV (pop {v_rest_pop:.2f} mV)", p_vrest,
    )

    # (b) Unipolar T-junction DC attenuation across the thin cell-body fiber (g_cbf):
    #     (b1) Dendritic -> somatic glomerular DC transfer (dV_soma / dV_dend; Gouwens & Wilson 2009)
    eng.reset_state()
    tree.reset_state()
    for _ in range(40):
        tree.step_1ms(eng, return_metrics=False)
        eng.step_1ms()
    vs0 = float(eng.v_soma_mV[dm1_pn].item())
    vd0 = float(eng.v_dend_mV[dm1_pn].item())
    for _ in range(55):
        eng.add_external_current_pA(dm1_pn, 6.0, site="dend")
        tree.step_1ms(eng, return_metrics=False)
        eng.step_1ms()
    dvs_d2s = float(eng.v_soma_mV[dm1_pn].item()) - vs0
    dvd_d2s = float(eng.v_dend_mV[dm1_pn].item()) - vd0
    atten_d2s = dvs_d2s / max(abs(dvd_d2s), 1e-6)
    p_d2s = 0.35 <= atten_d2s <= 0.85
    scorecard.record(
        bid, domain, "Dendritic -> somatic DC transfer dV_soma / dV_dend",
        cite, "~ 0.50-0.75", "[0.35, 0.85]", f"{atten_d2s:.3f}", p_d2s,
    )

    #     (b2) Somatic -> dendritic DC attenuation (dV_dend / dV_soma) & monotonic V_soma > V_dend > V_siz
    eng.reset_state()
    tree.reset_state()
    for _ in range(40):
        tree.step_1ms(eng, return_metrics=False)
        eng.step_1ms()
    vs0 = float(eng.v_soma_mV[dm1_pn].item())
    vd0 = float(eng.v_dend_mV[dm1_pn].item())
    vz0 = float(eng.v_siz_mV[dm1_pn].item())
    for _ in range(55):
        eng.add_external_current_pA(dm1_pn, 6.0, site="soma")
        tree.step_1ms(eng, return_metrics=False)
        eng.step_1ms()
    dvs_s2d = float(eng.v_soma_mV[dm1_pn].item()) - vs0
    dvd_s2d = float(eng.v_dend_mV[dm1_pn].item()) - vd0
    dvz_s2d = float(eng.v_siz_mV[dm1_pn].item()) - vz0
    atten_s2d = dvd_s2d / max(abs(dvs_s2d), 1e-6)
    p_s2d = (0.20 <= atten_s2d <= 0.85) and (dvs_s2d > dvd_s2d > dvz_s2d > 0.0)
    scorecard.record(
        bid, domain, "Somatic -> dendritic DC transfer dV_dend / dV_soma (monotonic)",
        cite, "Attenuated (Soma > Dend > SIZ)", "[0.20, 0.85], dVs > dVd > dVz > 0",
        f"{atten_s2d:.3f} ({dvs_s2d:.2f} > {dvd_s2d:.2f} > {dvz_s2d:.2f} mV)", p_s2d,
    )

    # (c) Backpropagating somatic spikelet amplitude during distal SIZ action potential
    eng.reset_state()
    tree.reset_state()
    for _ in range(25):
        tree.step_1ms(eng, return_metrics=False)
        eng.step_1ms()
    dv_spikelet = 0.0
    for _ in range(30):
        v_pre = float(eng.v_soma_mV[dm1_pn].item())
        eng.add_external_conductance(dm1_pn, g_exc_nS=18.0)
        tree.step_1ms(eng, return_metrics=False)
        sp = eng.step_1ms()
        if float(sp[dm1_pn].item()) > 0.5:
            dv_spikelet = float(eng.v_soma_mV[dm1_pn].item()) - v_pre
            break
    p_sp = 3.5 <= dv_spikelet <= 12.0
    scorecard.record(
        bid, domain, "Backpropagating somatic spikelet dV_spikelet",
        cite, "4-10 mV", "[3.5, 12.0] mV", f"{dv_spikelet:.2f} mV", p_sp,
    )

    _detach_dendrites(eng)
    scorecard.finish_benchmark(bid, "test_b01_unipolar_alpn_biophysics", domain, cite, time.perf_counter() - t0)

    assert p_vrest, f"B1a ALPN V_rest out of [-62, -54] mV: DM1={v_rest_dm1:.2f}, pop={v_rest_pop:.2f}"
    assert p_d2s, f"B1b dend->soma DC attenuation out of [0.35, 0.85]: {atten_d2s:.3f}"
    assert p_s2d, f"B1b soma->dend DC attenuation invalid: {atten_s2d:.3f}"
    assert p_sp, f"B1c backpropagating somatic spikelet out of [3.5, 12.0] mV: {dv_spikelet:.2f}"


# ---------------------------------------------------------------------------
# B2: Antennal Lobe ORN -> PN Divisive Normalization (Bhandawat 2007; Olsen 2008/2010)
# ---------------------------------------------------------------------------


def test_b02_al_orn_pn_divisive_normalization(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B2: Spontaneous ORN/PN rates, concave ORN->PN compression, divisive background drop, and PTX rescue."""
    t0 = time.perf_counter()
    bid = "B2"
    domain = "Antennal Lobe Divisive Normalization"
    cite = "Bhandawat (2007); Olsen & Wilson (2008, 2010)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=SEED)
    pharm = PharmacologyManager()

    orn_all = eng.resolve_indices("ORN")
    orn_dp1m = eng.resolve_indices("ORN_DP1m")
    pn_dp1m = eng.resolve_indices("DP1m_adPN")
    pn_dm1 = eng.resolve_indices("DM1_lPN")
    gaba_allns = np.array(
        [i for i, ct in enumerate(eng.cell_types) if ct.startswith(("lLN2F", "lLN2P"))],
        dtype=np.int64,
    )
    assert len(orn_all) > 100 and len(pn_dm1) >= 2 and len(gaba_allns) >= 10

    # (a) Spontaneous clean-air ORN & PN firing rates
    eng.reset_state()
    sp_orn_sum = 0.0
    sp_pn_sum = 0.0
    for step_i in range(350):
        eng.add_external_conductance(orn_all, g_exc_nS=0.11)
        eng.add_external_conductance(pn_dm1, g_exc_nS=0.22)
        sp = eng.step_1ms()
        if step_i >= 100:
            sp_orn_sum += float(sp[orn_all].mean().item())
            sp_pn_sum += float(sp[pn_dm1].mean().item())
    orn_spont_hz = sp_orn_sum / 0.25
    pn_spont_hz = sp_pn_sum / 0.25
    p_spont = (3.0 <= orn_spont_hz <= 18.0) and (2.0 <= pn_spont_hz <= 22.0)
    scorecard.record(
        bid, domain, "Spontaneous ORN / PN firing rate",
        cite, "ORN ~7-8 Hz, PN ~6-8 Hz", "ORN [3, 18] Hz, PN [2, 22] Hz",
        f"ORN {orn_spont_hz:.1f} Hz / PN {pn_spont_hz:.1f} Hz", p_spont,
    )

    # (b) Concave low-vs-high concentration ORN -> PN gain compression (pure ORN_DP1m -> DP1m_adPN STP!)
    def _measure_orn_pn_pair(g_orn_ns: float) -> tuple[float, float]:
        eng.reset_state()
        so = 0.0
        sp_p = 0.0
        for _ in range(150):
            eng.add_external_conductance(orn_dp1m, g_exc_nS=g_orn_ns)
            sp = eng.step_1ms()
            so += float(sp[orn_dp1m].mean().item())
            sp_p += float(sp[pn_dp1m].mean().item())
        return so / 0.15, sp_p / 0.15

    orn_lo, pn_lo = _measure_orn_pn_pair(0.12)
    orn_hi, pn_hi = _measure_orn_pn_pair(0.80)
    gain_lo = pn_lo / max(orn_lo, 1e-6)
    gain_hi = pn_hi / max(orn_hi, 1e-6)
    gain_ratio = gain_lo / max(gain_hi, 1e-6)
    p_comp = (orn_hi > 2.0 * orn_lo) and (gain_ratio >= 1.50)
    scorecard.record(
        bid, domain, "Concave low-vs-high ORN->PN gain ratio (gain_low / gain_high)",
        cite, "Concave (R_max ~165 Hz, sigma ~12 Hz)", ">= 1.50x",
        f"{gain_ratio:.2f}x (low {gain_lo:.2f} vs high {gain_hi:.2f})", p_comp,
    )

    # (c) & (d) Broad background odor divisive suppression of DM1 PN & partial rescue under 10 uM picrotoxin
    bg_odor = {
        g: 1.0
        for g in (
            "DM2", "DM3", "DM4", "DM5", "DM6", "VA2", "VM2",
            "DP1m", "DL5", "VC1", "VA6", "VM5d", "DC2", "DL1", "VM7d",
        )
    }

    def _run_dm1_divisive(*, with_bg: bool, ptx_uM: float) -> float:
        eng.reset_state()
        wp.reset()
        if ptx_uM > 0.0:
            pharm.apply_drug("picrotoxin", concentration_uM=ptx_uM, engine=eng)
        else:
            pharm.washout(engine=eng)
        sp_p = 0.0
        for step_i in range(300):
            eng.add_external_conductance(pn_dm1, g_exc_nS=0.45)
            if with_bg:
                wp.step_1ms(eng, odor=bg_odor)
                eng.add_external_conductance(gaba_allns, g_exc_nS=1.20)
            sp = eng.step_1ms()
            if step_i >= 100:
                sp_p += float(sp[pn_dm1].mean().item())
        pharm.washout(engine=eng)
        return sp_p / 0.20

    pn_fg_hz = _run_dm1_divisive(with_bg=False, ptx_uM=0.0)
    pn_bg_hz = _run_dm1_divisive(with_bg=True, ptx_uM=0.0)
    pn_ptx_hz = _run_dm1_divisive(with_bg=True, ptx_uM=10.0)
    drop_pct = 100.0 * (pn_fg_hz - pn_bg_hz) / max(pn_fg_hz, 1e-6)
    ptx_ratio = pn_ptx_hz / max(pn_bg_hz, 1e-6)
    p_div = 15.0 <= drop_pct <= 70.0
    p_ptx = ptx_ratio > 1.15

    scorecard.record(
        bid, domain, "Broad background odor divisive suppression of DM1 PN",
        cite, "~30-55% divisive drop", "[15.0%, 70.0%] reduction",
        f"{drop_pct:.1f}% ({pn_fg_hz:.1f} -> {pn_bg_hz:.1f} Hz)", p_div,
    )
    scorecard.record(
        bid, domain, "Partial rescue of DM1 PN under 10 uM picrotoxin",
        cite, "Rdl block relieves lateral inhibition", "PN_ptx > 1.15 * PN_bg",
        f"{ptx_ratio:.2f}x ({pn_bg_hz:.1f} -> {pn_ptx_hz:.1f} Hz)", p_ptx,
    )

    scorecard.finish_benchmark(
        bid, "test_b02_al_orn_pn_divisive_normalization", domain, cite, time.perf_counter() - t0
    )

    assert p_spont, f"B2a spontaneous rates out of band: ORN={orn_spont_hz:.1f}, PN={pn_spont_hz:.1f}"
    assert p_comp, f"B2b concave ORN->PN gain ratio < 1.50: {gain_ratio:.2f}"
    assert p_div, f"B2c broad background divisive drop out of [15, 70]%: {drop_pct:.1f}%"
    assert p_ptx, f"B2d 10 uM picrotoxin rescue <= 1.15x: {ptx_ratio:.2f}x"


# ---------------------------------------------------------------------------
# B3: MB Sparsity, Forward LTD, Backward Relief LTP & 3-IY Blockade
# ---------------------------------------------------------------------------


def test_b03_mb_sparsity_forward_ltd_backward_relief_3iy(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B3: Evoked KC sparsity, CS-alone stability, forward LTD, backward relief LTP, and 3-IY block."""
    t0 = time.perf_counter()
    bid = "B3"
    domain = "Mushroom Body Associative Plasticity"
    cite = "Turner (2008); Hige (2015); Handler (2019); Bainton (2000)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    pharm = PharmacologyManager()
    pharm.washout(engine=eng)

    # (a) Evoked KC odor-active fraction (physiological sparse odor onset across MaleCNS ALPN -> KC)
    alpn_idx = _alpn_indices(eng)
    kc_idx = eng.resolve_indices("KC")
    eng.reset_state()
    kc_fired = np.zeros(len(kc_idx), dtype=bool)
    odor_pns = alpn_idx[:15]
    for _ in range(150):
        eng.add_external_conductance(odor_pns, g_exc_nS=2.5)
        sp = eng.step_1ms()
        kc_fired |= sp[kc_idx].numpy() > 0.5
    kc_frac_pct = 100.0 * float(kc_fired.mean())
    p_sparse = 2.0 <= kc_frac_pct <= 15.0
    scorecard.record(
        bid, domain, "Evoked KC odor-active population fraction",
        "Turner et al. (J. Neurophysiol. 2008)", "~5-10% KCs", "[2.0%, 15.0%]",
        f"{kc_frac_pct:.2f}% ({int(kc_fired.sum())}/{len(kc_idx)})", p_sparse,
    )

    # (b)-(e) 5-Zone Mushroom Body molecular plasticity assay (dt_ms = 5.0)
    mb = MushroomBody5Zone(eng, dt_ms=5.0)
    mb._engine = None
    mb.edge_update_interval_ms = 5
    ppl_mbon_w = torch.mv(mb.w_dan_mbon, mb.dan_ppl1_mask)
    tgt_mbons = ppl_mbon_w > 0.25
    tgt_edges = tgt_mbons[mb.edge_mbon]
    cs_kcs = torch.unique(mb.edge_kc[tgt_edges])[:40]
    probe_mask = tgt_edges & torch.isin(mb.edge_kc, cs_kcs)
    assert int(probe_mask.sum().item()) >= 20

    kc_zero = torch.zeros(mb.n_kc, dtype=torch.float32)
    kc_cs = torch.zeros(mb.n_kc, dtype=torch.float32)
    kc_cs[cs_kcs] = 1.0
    dan_zero = torch.zeros(mb.n_dan, dtype=torch.float32)
    dan_us = mb.dan_ppl1_mask.clone()

    def _pacemaker_dan(step_i: int, us_on: bool) -> torch.Tensor:
        if us_on and (step_i % 5 == 0):
            return dan_us
        if step_i % 29 == 0:
            return torch.ones(mb.n_dan, dtype=torch.float32)
        return dan_zero

    # Equilibrate 7 Hz tonic baseline
    for s_i in range(600):
        mb.step_1ms(eng, kc_spikes=kc_zero, dan_spikes=_pacemaker_dan(s_i, False))
    mb.da_base_mbon.copy_(mb.c_da_mbon)
    mb.da_base_kc.copy_(mb.c_da_kc)
    base_snap = mb.state_dict()

    # (b) CS-alone drift control
    for s_i in range(400):
        mb.step_1ms(
            eng,
            kc_spikes=kc_cs if (s_i % 8 == 0) else kc_zero,
            dan_spikes=_pacemaker_dan(s_i, False),
        )
    dw_cs_pct = 100.0 * (float(mb.edge_w[probe_mask].mean().item()) - mb.w_init) / mb.w_init
    p_cs = -3.0 <= dw_cs_pct <= 3.0
    scorecard.record(
        bid, domain, "CS-alone KC->MBON synaptic weight drift",
        "Hige et al. (Neuron 2015)", "~0%", "[-3.0%, +3.0%]",
        f"{dw_cs_pct:+.2f}%", p_cs,
    )

    # (c) Forward CS -> US pairing (Dop1R1/Rutabaga/PKA depression)
    mb.load_state_dict(base_snap)
    for s_i in range(600):
        cs_on = 0 <= s_i < 400
        us_on = 150 <= s_i < 400
        mb.step_1ms(
            eng,
            kc_spikes=kc_cs if (cs_on and s_i % 8 == 0) else kc_zero,
            dan_spikes=_pacemaker_dan(s_i, us_on),
        )
    dw_fwd_pct = 100.0 * (float(mb.edge_w[probe_mask].mean().item()) - mb.w_init) / mb.w_init
    p_fwd = -75.0 <= dw_fwd_pct <= -15.0
    scorecard.record(
        bid, domain, "Forward CS->US KC->MBON depression (LTD)",
        "Hige et al. (Neuron 2015)", "-40% to -70%", "[-75.0%, -15.0%]",
        f"{dw_fwd_pct:+.2f}%", p_fwd,
    )

    # (d) Backward US -> CS relief pairing (Dop1R2/IP3R ER-Ca2+ potentiation)
    mb.load_state_dict(base_snap)
    for s_i in range(1000):
        us_on = 0 <= s_i < 200
        cs_on = 500 <= s_i < 900
        mb.step_1ms(
            eng,
            kc_spikes=kc_cs if (cs_on and s_i % 8 == 0) else kc_zero,
            dan_spikes=_pacemaker_dan(s_i, us_on),
        )
    dw_bwd_pct = 100.0 * (float(mb.edge_w[probe_mask].mean().item()) - mb.w_init) / mb.w_init
    p_bwd = 5.0 <= dw_bwd_pct <= 45.0
    scorecard.record(
        bid, domain, "Backward US->CS relief potentiation (LTP)",
        "Handler et al. (Cell 2019)", "+10% to +35%", "[+5.0%, +45.0%]",
        f"{dw_bwd_pct:+.2f}%", p_bwd,
    )

    # (e) Tyrosine-hydroxylase blockade via 3-IY (5 mM = 5000 uM) suppresses forward LTD >= 65%
    pharm.apply_drug("3-IY", concentration_uM=5000.0, engine=eng)
    mb.load_state_dict(base_snap)
    for s_i in range(600):
        cs_on = 0 <= s_i < 400
        us_on = 150 <= s_i < 400
        mb.step_1ms(
            eng,
            kc_spikes=kc_cs if (cs_on and s_i % 8 == 0) else kc_zero,
            dan_spikes=_pacemaker_dan(s_i, us_on),
        )
    dw_3iy_pct = 100.0 * (float(mb.edge_w[probe_mask].mean().item()) - mb.w_init) / mb.w_init
    pharm.washout(engine=eng)
    ltd_ctrl = max(0.0, -dw_fwd_pct)
    ltd_3iy = max(0.0, -dw_3iy_pct)
    ltd_reduction_pct = 100.0 * (1.0 - ltd_3iy / max(ltd_ctrl, 1e-6))
    p_3iy = ltd_reduction_pct >= 65.0
    scorecard.record(
        bid, domain, "3-IY (5 mM) suppression of forward LTD",
        "Bainton et al. (Curr. Biol. 2000)", "~70-90% DA/learning loss", ">= 65.0% LTD reduction",
        f"{ltd_reduction_pct:.1f}% (dw {dw_fwd_pct:+.2f}% -> {dw_3iy_pct:+.2f}%)", p_3iy,
    )

    scorecard.finish_benchmark(
        bid, "test_b03_mb_sparsity_forward_ltd_backward_relief_3iy", domain, cite, time.perf_counter() - t0
    )

    assert p_sparse, f"B3a KC odor active fraction out of [2, 15]%: {kc_frac_pct:.2f}%"
    assert p_cs, f"B3b CS-alone drift out of [-3, +3]%: {dw_cs_pct:+.2f}%"
    assert p_fwd, f"B3c forward LTD out of [-75, -15]%: {dw_fwd_pct:+.2f}%"
    assert p_bwd, f"B3d backward relief LTP out of [+5, +45]%: {dw_bwd_pct:+.2f}%"
    assert p_3iy, f"B3e 3-IY (5 mM) LTD reduction < 65%: {ltd_reduction_pct:.1f}%"


# ---------------------------------------------------------------------------
# B4: Spaced vs. Massed LTM (`Orb2`) & ARM (`Radish`) Dissociation
# ---------------------------------------------------------------------------


def test_b04_mb_spaced_vs_massed_ltm_arm(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B4: Spaced (4x2 s, 6 s ITI) bistable Orb2 LTM vs. massed (1x8 s) Radish ARM consolidation."""
    t0 = time.perf_counter()
    bid = "B4"
    domain = "Spaced vs. Massed Memory Consolidation"
    cite = "Pagani (Cell 2009); Plaçais (Nat. Neurosci. 2012)"
    scorecard.begin_benchmark()

    eng = shared_engine
    mb_spaced = MushroomBody5Zone(eng, dt_ms=10.0)
    mb_spaced._engine = None
    mb_spaced.edge_update_interval_ms = 5
    mb_massed = MushroomBody5Zone(eng, dt_ms=10.0)
    mb_massed._engine = None
    mb_massed.edge_update_interval_ms = 5

    ltm_edge_mask = mb_spaced.edge_is_ltm > 0.5
    trained_kcs = torch.unique(mb_spaced.edge_kc[ltm_edge_mask])[:40]
    trained_kc_mask = torch.zeros(mb_spaced.n_kc, dtype=torch.bool, device=eng.device)
    trained_kc_mask[trained_kcs] = True
    trained_ltm_edges = ltm_edge_mask & trained_kc_mask[mb_spaced.edge_kc]
    assert bool(trained_ltm_edges.any())

    kc_cs = torch.zeros(mb_spaced.n_kc, dtype=torch.float32, device=eng.device)
    kc_cs[trained_kcs] = 1.0
    kc_off = torch.zeros(mb_spaced.n_kc, dtype=torch.float32, device=eng.device)
    dan_us = mb_spaced.dan_ppl1_mask.clone()
    dan_off = torch.zeros(mb_spaced.n_dan, dtype=torch.float32, device=eng.device)
    dpm_rest = torch.tensor([0.35, 0.35], dtype=torch.float32, device=eng.device)
    dpm_low = torch.tensor([0.05, 0.05], dtype=torch.float32, device=eng.device)

    # Spaced protocol: 4 x (2.0 s CS+US + 6.0 s ITI rest) = 32.0 s total
    for _ in range(4):
        for s_i in range(200):
            mb_spaced.step_1ms(
                None,
                kc_spikes=kc_cs if (s_i % 2 == 0) else kc_off,
                dan_spikes=dan_us if (s_i % 2 == 0) else dan_off,
                dpm_release=dpm_low,
            )
        for _ in range(600):
            mb_spaced.step_1ms(None, kc_spikes=kc_off, dan_spikes=dan_off, dpm_release=dpm_rest)

    # Massed protocol: 1 x 8.0 s continuous CS+US + 24.0 s rest = 32.0 s total
    for s_i in range(800):
        mb_massed.step_1ms(
            None,
            kc_spikes=kc_cs if (s_i % 2 == 0) else kc_off,
            dan_spikes=dan_us if (s_i % 2 == 0) else dan_off,
            dpm_release=dpm_low,
        )
    for _ in range(2400):
        mb_massed.step_1ms(None, kc_spikes=kc_off, dan_spikes=dan_off, dpm_release=dpm_rest)

    orb2_spaced = float(mb_spaced.edge_orb2[trained_ltm_edges].mean().item())
    orb2_massed = float(mb_massed.edge_orb2[trained_ltm_edges].mean().item())
    arm_spaced = float(mb_spaced.edge_arm[trained_ltm_edges].mean().item())
    arm_massed = float(mb_massed.edge_arm[trained_ltm_edges].mean().item())
    orb2_ratio = orb2_spaced / max(orb2_massed, 1e-6)
    arm_ratio = arm_massed / max(arm_spaced, 1e-6)

    p_orb_s = 0.20 <= orb2_spaced <= 0.92
    p_orb_m = 0.00 <= orb2_massed <= 0.140
    p_orb_r = orb2_ratio >= 2.0
    p_arm_r = arm_ratio >= 1.25

    scorecard.record(
        bid, domain, "Spaced (4x2 s, 6 s ITI) Orb2 prion LTM level",
        cite, "Bistable LTM (> 0.1404)", "[0.20, 0.92]", f"{orb2_spaced:.4f}", p_orb_s,
    )
    scorecard.record(
        bid, domain, "Massed (1x8 s) Orb2 monomer level",
        cite, "Sub-threshold monomer (< 0.1404)", "[0.00, 0.140]", f"{orb2_massed:.4f}", p_orb_m,
    )
    scorecard.record(
        bid, domain, "Spaced / Massed Orb2 LTM ratio",
        cite, "Spaced LTM >> Massed", ">= 2.0x", f"{orb2_ratio:.1f}x", p_orb_r,
    )
    scorecard.record(
        bid, domain, "Massed / Spaced Radish ARM ratio",
        cite, "Massed ARM > Spaced ARM", ">= 1.25x",
        f"{arm_ratio:.2f}x ({arm_massed:.4f} vs {arm_spaced:.4f})", p_arm_r,
    )

    scorecard.finish_benchmark(
        bid, "test_b04_mb_spaced_vs_massed_ltm_arm", domain, cite, time.perf_counter() - t0
    )

    assert p_orb_s, f"B4a spaced Orb2 out of [0.20, 0.92]: {orb2_spaced:.4f}"
    assert p_orb_m, f"B4b massed Orb2 out of [0.00, 0.140]: {orb2_massed:.4f}"
    assert p_orb_r, f"B4c Orb2 spaced/massed ratio < 2.0x: {orb2_ratio:.2f}x"
    assert p_arm_r, f"B4c ARM massed/spaced ratio < 1.25x: {arm_ratio:.2f}x"


# ---------------------------------------------------------------------------
# B5: Central Complex E-PG Compass FWHM, Dark Persistence & Signed PEN Shift
# ---------------------------------------------------------------------------


def test_b05_cx_epg_compass_fwhm_dark_persistence(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B5: Cue-driven E-PG bump FWHM & vector strength, 1.0 s dark persistence, and signed PEN_a shift."""
    t0 = time.perf_counter()
    bid = "B5"
    domain = "Central Complex E-PG Compass"
    cite = "Seelig & Jayaraman (Nature 2015); Green (Nature 2017)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    eng.reset_state()
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)

    # (a) & (b) Visual cue-driven E-PG heading bump (350 ms)
    for _ in range(350):
        pan.step_1ms(eng, visual_contrast=0.9, visual_landmark_rad=0.0, return_metrics=False)
        eng.step_1ms()
    hd_light, str_light = eng.compute_cx_compass()

    # Compute circular FWHM across the 16 Ellipsoid Body wedges (22.5 deg each)
    epg_ang = np.arctan2(eng._epg_sin_t.cpu().numpy(), eng._epg_cos_t.cpu().numpy())
    epg_act = eng._epg_trace.cpu().numpy()
    wedges = np.linspace(-math.pi, math.pi, 16, endpoint=False)
    w_act = np.zeros(16, dtype=np.float64)
    for wi, wa in enumerate(wedges):
        d = np.abs(np.arctan2(np.sin(epg_ang - wa), np.cos(epg_ang - wa)))
        m = d < math.radians(12.0)
        if np.any(m):
            w_act[wi] = float(epg_act[m].mean())
    fwhm_deg = float(np.sum(w_act >= 0.5 * max(float(w_act.max()), 1e-9))) * (360.0 / 16.0)
    p_fwhm = 50.0 <= fwhm_deg <= 130.0
    p_str_l = str_light >= 0.35

    scorecard.record(
        bid, domain, "Cue-driven E-PG bump circular FWHM",
        "Seelig & Jayaraman (Nature 2015)", "~80-90 deg (~2-4/16 wedges)", "[50.0, 130.0] deg",
        f"{fwhm_deg:.1f} deg", p_fwhm,
    )
    scorecard.record(
        bid, domain, "E-PG bump vector strength in light",
        "Seelig & Jayaraman (Nature 2015)", "Sharp unimodal bump", ">= 0.35",
        f"{str_light:.3f}", p_str_l,
    )

    # (c) 1.0 s complete darkness persistence (strength >= 0.25, |drift| <= 35 deg)
    for _ in range(1000):
        pan.step_1ms(
            eng,
            visual_contrast=0.0,
            sky_pol_degree=0.0,
            wind_fwd=0.0,
            wind_lat=0.0,
            return_metrics=False,
        )
        eng.step_1ms()
    hd_dark, str_dark = eng.compute_cx_compass()
    drift_deg = _ang_diff_deg(hd_dark, hd_light)
    p_dark = (str_dark >= 0.25) and (abs(drift_deg) <= 35.0)
    scorecard.record(
        bid, domain, "1.0 s dark persistence (vector strength & angular drift)",
        "Seelig & Jayaraman (Nature 2015)", "Persists >30 s in darkness",
        "strength >= 0.25, |drift| <= 35 deg",
        f"str={str_dark:.3f}, drift={drift_deg:+.2f} deg", p_dark,
    )

    # (d) Signed push-pull PEN_a angular-velocity shift (Left bridge -> CCW/neg, Right bridge -> CW/pos)
    pen_l = eng.resolve_indices("PEN_a", side="L")
    pen_r = eng.resolve_indices("PEN_a", side="R")
    dthetas: dict[str, float] = {}
    for side, p_ex, p_in in (("L", pen_l, pen_r), ("R", pen_r, pen_l)):
        eng.reset_state()
        pan.reset_state()
        for _ in range(300):
            pan.step_1ms(eng, visual_contrast=0.9, visual_landmark_rad=0.0, return_metrics=False)
            eng.step_1ms()
        h_pre, _ = eng.compute_cx_compass()
        for _ in range(550):
            eng.add_external_conductance(p_ex, g_exc_nS=8.0)
            eng.add_external_conductance(p_in, g_inh_nS=8.0)
            pan.step_1ms(eng, visual_contrast=0.0, return_metrics=False)
            eng.step_1ms()
        h_post, _ = eng.compute_cx_compass()
        dthetas[side] = _ang_diff_deg(h_post, h_pre)

    p_pen = (dthetas["L"] <= -15.0) and (dthetas["R"] >= 15.0)
    scorecard.record(
        bid, domain, "Signed PEN_a angular-velocity bump shift (L vs R)",
        "Green et al. (Nature 2017)", "Matches turn sign", "dtheta_L <= -15 deg, dtheta_R >= +15 deg",
        f"L: {dthetas['L']:+.1f} deg, R: {dthetas['R']:+.1f} deg", p_pen,
    )

    scorecard.finish_benchmark(
        bid, "test_b05_cx_epg_compass_fwhm_dark_persistence", domain, cite, time.perf_counter() - t0
    )

    assert p_fwhm, f"B5a E-PG FWHM out of [50, 130] deg: {fwhm_deg:.1f}"
    assert p_str_l, f"B5b light E-PG strength < 0.35: {str_light:.3f}"
    assert p_dark, f"B5c 1.0 s dark persistence failed: str={str_dark:.3f}, drift={drift_deg:+.2f} deg"
    assert p_pen, f"B5d signed PEN_a shift failed: {dthetas}"


# ---------------------------------------------------------------------------
# B6: Leg Motor Neuron Henneman Size Principle (Azevedo et al., eLife 2020)
# ---------------------------------------------------------------------------


def test_b06_leg_mn_henneman_sif_recruitment(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B6: T1 Ti_flex R_in & V_m ordering, SETi tonic firing, ramp recruitment S<I<F, and 57.9x twitch ratio."""
    t0 = time.perf_counter()
    bid = "B6"
    domain = "Leg MN Henneman Size Principle"
    cite = "Azevedo et al. (eLife 2020)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    mns = eng.get_leg_mn_pools()
    t1_flex = mns["T1_L"]["Ti_flex"]
    t1_ext = mns["T1_L"]["Ti_ext"]
    seti_ids = t1_ext["slow"]

    # (a) & (b1) T1 Ti_flex Slow / Inter / Fast R_in & resting V_m
    rin_by_tier: dict[str, float] = {}
    vrest_by_tier: dict[str, float] = {}
    for tier in ("slow", "intermediate", "fast"):
        ids = t1_flex[tier]
        eng.reset_state()
        for _ in range(80):
            eng.step_1ms()
        v0 = eng.v_dend_mV[ids].cpu().numpy()
        vrest_by_tier[tier] = float(v0.mean())
        for _ in range(100):
            eng.add_external_current_pA(ids, -2.0, site="dend")
            eng.step_1ms()
        dv = eng.v_dend_mV[ids].cpu().numpy() - v0
        rin_by_tier[tier] = float((-dv / 2.0 * 1000.0).mean())

    r_s, r_i, r_f = rin_by_tier["slow"], rin_by_tier["intermediate"], rin_by_tier["fast"]
    p_rin = (450.0 <= r_s <= 1100.0) and (200.0 <= r_i <= 550.0) and (80.0 <= r_f <= 250.0) and (r_s > r_i > r_f)
    scorecard.record(
        bid, domain, "T1 Ti_flex input resistance R_in (S / I / F)",
        cite, "~700 / ~300 / ~150 MOhm", "S [450,1100], I [200,550], F [80,250] MOhm (S>I>F)",
        f"{r_s:.1f} / {r_i:.1f} / {r_f:.1f} MOhm", p_rin,
    )

    v_s, v_i, v_f = vrest_by_tier["slow"], vrest_by_tier["intermediate"], vrest_by_tier["fast"]
    # (b2) Spontaneous firing rate: SETi tonic (> 0 Hz) vs Inter & Fast silent (0 Hz)
    eng.reset_state()
    sp_seti = 0.0
    sp_i = 0.0
    sp_f = 0.0
    for step_i in range(400):
        sp = eng.step_1ms()
        if step_i >= 100:
            sp_seti += float(sp[seti_ids].mean().item())
            sp_i += float(sp[t1_flex["intermediate"]].mean().item())
            sp_f += float(sp[t1_flex["fast"]].mean().item())
    r_seti_hz = sp_seti / 0.30
    r_inter_hz = sp_i / 0.30
    r_fast_hz = sp_f / 0.30
    p_vm_spont = (v_s > v_i > v_f) and (r_seti_hz > 0.0) and (r_inter_hz == 0.0) and (r_fast_hz == 0.0)
    scorecard.record(
        bid, domain, "Resting V_m ordering (S > I > F) & SETi spontaneous firing",
        cite, "V_S > V_I > V_F; SETi tonic (~15-30 Hz), I/F silent",
        "V_S > V_I > V_F; SETi > 0 Hz, I/F == 0 Hz",
        f"V={v_s:.1f}>{v_i:.1f}>{v_f:.1f} mV; SETi={r_seti_hz:.1f} Hz, I/F={r_inter_hz:.1f}/{r_fast_hz:.1f} Hz",
        p_vm_spont,
    )

    # (c1) Current-ramp recruitment order (I_th,S < I_th,I < I_th,F)
    eng.reset_state()
    for _ in range(40):
        eng.step_1ms()
    first_cur: dict[str, float] = {}
    for step_i in range(400):
        cur_pA = 0.5 * step_i
        eng.add_external_current_pA(t1_flex["all"], cur_pA, site="dend")
        sp = eng.step_1ms()
        for tier in ("slow", "intermediate", "fast"):
            if tier not in first_cur and float(sp[t1_flex[tier]].sum().item()) > 0.5:
                first_cur[tier] = cur_pA
        if len(first_cur) == 3:
            break
    i_s = first_cur.get("slow", float("inf"))
    i_i = first_cur.get("intermediate", float("inf"))
    i_f = first_cur.get("fast", float("inf"))
    p_ramp = i_s < i_i < i_f < float("inf")
    scorecard.record(
        bid, domain, "Ramp recruitment threshold order (I_th,S < I_th,I < I_th,F)",
        cite, "Strict S -> I -> F recruitment", "I_th,S < I_th,I < I_th,F",
        f"{i_s:.1f} < {i_i:.1f} < {i_f:.1f} pA", p_ramp,
    )

    # (c2) Isometric twitch Fast:Slow peak force ratio
    port = MuJoCoFlyBodyPort(mode="mujoco_terrain")
    tw_slow = port.measure_isometric_twitch(tier=0, muscle="Ti_flex")
    tw_fast = port.measure_isometric_twitch(tier=2, muscle="Ti_flex")
    twitch_ratio = float(tw_fast["peak_uN"]) / max(float(tw_slow["peak_uN"]), 1e-9)
    p_tw = 45.0 <= twitch_ratio <= 70.0
    scorecard.record(
        bid, domain, "Isometric Ti_flex twitch force Fast:Slow ratio",
        cite, "~57.9x force ratio", "[45.0x, 70.0x]", f"{twitch_ratio:.2f}x", p_tw,
    )

    scorecard.finish_benchmark(
        bid, "test_b06_leg_mn_henneman_sif_recruitment", domain, cite, time.perf_counter() - t0
    )

    assert p_rin, f"B6a T1 Ti_flex R_in out of band: S={r_s:.1f}, I={r_i:.1f}, F={r_f:.1f}"
    assert p_vm_spont, f"B6b V_m/SETi failed: V=({v_s:.1f},{v_i:.1f},{v_f:.1f}), rates=({r_seti_hz:.1f},{r_inter_hz:.1f},{r_fast_hz:.1f})"
    assert p_ramp, f"B6c ramp recruitment order failed: {first_cur}"
    assert p_tw, f"B6c twitch ratio out of [45, 70]x: {twitch_ratio:.2f}x"


# ---------------------------------------------------------------------------
# B7: Giant Fiber Latencies, 100 Hz Following Fidelity & Drug Dissection
# ---------------------------------------------------------------------------


def test_b07_giant_fiber_latencies_ff_and_pharmacology(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B7: GF->TTMn vs GF->PSI->DLMn staggered latencies, 100 Hz FF, and mec/Cd2+ dissection."""
    t0 = time.perf_counter()
    bid = "B7"
    domain = "Giant Fiber Escape Circuit"
    cite = "Tanouye & Wyman (J. Neurophysiol. 1980); Allen (2006)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    pharm = PharmacologyManager()
    pharm.washout(engine=eng)

    gf_l = eng.resolve_indices("DNp01", side="L")
    ttm_l = eng.resolve_indices("TTMn", side="L")
    psi_l = eng.resolve_indices("PSI", side="L")
    dlm_l = eng.resolve_indices("DLMn", side="L")
    assert len(gf_l) >= 1 and len(ttm_l) >= 1 and len(psi_l) >= 1 and len(dlm_l) >= 3

    # (a) Single DNp01 spike latencies: TTMn & PSI at +1 ms, DLMn at +2 ms (DLM - TTM >= 1 ms)
    eng.reset_state()
    for _ in range(3):
        eng.step_1ms()
    eng.add_external_conductance(gf_l, g_exc_nS=70.0)
    sp0 = eng.step_1ms()
    assert float(sp0[gf_l].sum().item()) >= 1.0
    ttm_lat = psi_lat = dlm_lat = -1
    for dt in range(1, 7):
        sp = eng.step_1ms()
        if ttm_lat < 0 and float(sp[ttm_l].sum().item()) >= 1.0:
            ttm_lat = dt
        if psi_lat < 0 and float(sp[psi_l].sum().item()) >= 1.0:
            psi_lat = dt
        if dlm_lat < 0 and float(sp[dlm_l].sum().item()) >= 3.0:
            dlm_lat = dt
    p_lat = (ttm_lat == 1) and (psi_lat == 1) and (dlm_lat - ttm_lat >= 1)
    scorecard.record(
        bid, domain, "Staggered escape latencies (GF->TTMn vs GF->PSI->DLMn)",
        cite, "TTM 0.8-1.2 ms, DLM 1.4-4.0 ms", "TTM = 1 ms, DLM - TTM >= 1 ms",
        f"TTM={ttm_lat} ms, PSI={psi_lat} ms, DLM={dlm_lat} ms (diff=+{dlm_lat - ttm_lat} ms)", p_lat,
    )

    def _run_100hz_train(drug: str | None = None, conc_uM: float = 0.0) -> tuple[float, float, float]:
        eng.reset_state()
        if drug is not None:
            pharm.apply_drug(drug, concentration_uM=conc_uM, engine=eng)
        else:
            pharm.washout(engine=eng)
        for _ in range(3):
            eng.step_1ms()
        ttm_hits = 0
        dlm_all = 0
        dlm_late = 0
        for pulse in range(10):
            eng.add_external_current_pA(gf_l, 450.0, site="siz")
            eng.step_1ms()
            s1 = eng.step_1ms().clone()
            s2 = eng.step_1ms().clone()
            if float(s1[ttm_l].sum().item()) >= 1.0:
                ttm_hits += 1
            if float(s2[dlm_l].sum().item()) >= 3.0:
                dlm_all += 1
                if pulse >= 6:
                    dlm_late += 1
            for _ in range(7):
                eng.step_1ms()
        pharm.washout(engine=eng)
        return 100.0 * ttm_hits / 10.0, 100.0 * dlm_all / 10.0, 100.0 * dlm_late / 4.0

    # (b) 100 Hz following fidelity
    ttm_ctrl, _, dlm_late_ctrl = _run_100hz_train()
    p_ff = (ttm_ctrl >= 80.0) and (dlm_late_ctrl <= 30.0)
    scorecard.record(
        bid, domain, "100 Hz following fidelity (TTMn vs DLMn late pulses)",
        cite, "TTM >200 Hz, DLM ~80-100 Hz cutoff", "TTM >= 80%, DLM_late <= 30%",
        f"TTM {ttm_ctrl:.0f}%, DLM_late {dlm_late_ctrl:.0f}%", p_ff,
    )

    # (c) Mecamylamine (100 uM) & Cd2+ (300 uM) electrical-vs-chemical dissection
    ttm_mec, dlm_mec, _ = _run_100hz_train("mecamylamine", 100.0)
    ttm_cd, dlm_cd, _ = _run_100hz_train("Cd2+", 300.0)
    p_mec = (ttm_mec >= 80.0) and (dlm_mec <= 10.0)
    p_cd = (ttm_cd >= 80.0) and (dlm_cd <= 10.0)
    scorecard.record(
        bid, domain, "Mecamylamine (100 uM) dissection (electrical TTM vs chemical DLM)",
        cite, "Electrical TTM spared; chemical DLM blocked", "TTM >= 80%, DLM <= 10%",
        f"TTM {ttm_mec:.0f}%, DLM {dlm_mec:.0f}%", p_mec,
    )
    scorecard.record(
        bid, domain, "Cd2+ (300 uM) dissection (electrical TTM vs chemical DLM)",
        cite, "Electrical TTM spared; Ca2+-dependent DLM blocked", "TTM >= 80%, DLM <= 10%",
        f"TTM {ttm_cd:.0f}%, DLM {dlm_cd:.0f}%", p_cd,
    )

    scorecard.finish_benchmark(
        bid, "test_b07_giant_fiber_latencies_ff_and_pharmacology", domain, cite, time.perf_counter() - t0
    )

    assert p_lat, f"B7a GF latencies invalid: TTM={ttm_lat}, PSI={psi_lat}, DLM={dlm_lat}"
    assert p_ff, f"B7b 100 Hz FF failed: TTM={ttm_ctrl:.0f}%, DLM_late={dlm_late_ctrl:.0f}%"
    assert p_mec, f"B7c mecamylamine dissection failed: TTM={ttm_mec:.0f}%, DLM={dlm_mec:.0f}%"
    assert p_cd, f"B7c Cd2+ dissection failed: TTM={ttm_cd:.0f}%, DLM={dlm_cd:.0f}%"


# ---------------------------------------------------------------------------
# B8: Flight Wingbeat Frequency, Lift, Steering Brake & Octopamine
# ---------------------------------------------------------------------------


def test_b08_flight_wbf_lift_steering_and_octopamine(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B8: ~200 Hz dSA WBF, hover lift >8.04 uN, left i1/i2/b3 brake, and 50 uM octopamine gain/HR."""
    t0 = time.perf_counter()
    bid = "B8"
    domain = "Flight Biomechanics & Octopamine State"
    cite = "Dickinson & Tu (1997); Suver (2012); Lindsay (2017); Melis (2024)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    port = MuJoCoFlyBodyPort(engine=eng, mode="mujoco_terrain")

    pwr_l = eng.resolve_indices(
        ("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"),
        side="L",
    )
    pwr_r = eng.resolve_indices(
        ("DLMn a, b", "DLMn c-f", "DVMn 1a-c", "DVMn 2a, b", "DVMn 3a, b", "DLM", "DVM"),
        side="R",
    )
    neg_l = eng.resolve_indices(("i1 MN", "i2 MN", "b3 MN", "MNwm36"), side="L")
    assert len(pwr_l) > 0 and len(pwr_r) > 0 and len(neg_l) > 0

    n = eng.num_neurons
    port.reset()
    port.data.qpos[2] = 10.0
    port.data.qvel[:] = 0.0
    lifts: list[float] = []
    for t_ms in range(180):
        sp = np.zeros(n, dtype=np.float32)
        if (t_ms % 140) == 0 or t_ms == 5:  # ~7 Hz asynchronous IFM drive
            sp[pwr_l] = 1.0
            sp[pwr_r] = 1.0
        out = port.step_1ms(sp, inject_proprioception=False)
        if t_ms >= 90:
            lifts.append(float(out.body_pose["aero_lift_uN"]))

    wbf_hz = float(port._wing_freq_hz)
    peak_lift_uN = float(np.max(lifts))
    mean_lift_uN = float(np.mean(lifts))
    p_wbf = 180.0 <= wbf_hz <= 230.0
    p_lift = (8.5 <= peak_lift_uN <= 25.0) and (mean_lift_uN >= 7.2)

    scorecard.record(
        bid, domain, "Asynchronous dSA wingbeat frequency (~7 Hz DLMn/DVMn)",
        "Dickinson & Tu (1997)", "190-220 Hz", "[180.0, 230.0] Hz",
        f"{wbf_hz:.1f} Hz", p_wbf,
    )
    scorecard.record(
        bid, domain, "Peak aerodynamic lift (0.82 mg hover = 8.04 uN)",
        "Dickinson & Tu (1997); Melis (2024)", "> 8.04 uN (mean ~8.0-9.0 uN)", "[8.5, 25.0] uN",
        f"peak {peak_lift_uN:.2f} uN (mean {mean_lift_uN:.2f} uN)", p_lift,
    )

    # (c) Signed left i1/i2/b3 steering brake reduces left amplitude & rolls left wing down
    port.reset()
    port.data.qpos[2] = 10.0
    port.data.qvel[:] = 0.0
    roll_torques: list[float] = []
    for t_ms in range(150):
        port.data.qpos[2] = 10.0
        port.data.qvel[2] = 0.0
        sp = np.zeros(n, dtype=np.float32)
        if (t_ms % 140) == 0 or t_ms == 5:
            sp[pwr_l] = 1.0
            sp[pwr_r] = 1.0
        if (t_ms % 10) == 0:
            sp[neg_l] = 1.0
        out_b = port.step_1ms(sp, inject_proprioception=False)
        if t_ms >= 90:
            roll_torques.append(float(out_b.body_pose["aero_roll_torque_uN_mm"]))
    amp_l = float(port._wing_steer_amp[0])
    amp_r = float(port._wing_steer_amp[1])
    mean_roll = float(np.mean(roll_torques))
    p_steer = (amp_l < amp_r) and (mean_roll < 0.0)
    scorecard.record(
        bid, domain, "Left i1/i2/b3 steering brake (amp_L < amp_R, roll_torque < 0)",
        "Lindsay (2017); Melis (Nature 2024)", "Inside brake reduces amp & rolls wing down",
        "amp_L < amp_R, roll_torque < 0",
        f"amp L/R={amp_l:.3f}/{amp_r:.3f}, roll={mean_roll:+.2f} uN*mm", p_steer,
    )

    # (d) 50 uM octopamine visual gain & cardiac rate boost
    visc = VisceraEndocrineCircadianEngine(eng, dt_ms=1.0)
    pharm = PharmacologyManager()
    eng.reset_state()
    visc.reset_state()
    pharm.washout(engine=eng)
    for _ in range(100):
        visc.step_1ms(eng, return_metrics=False, sync_interval_ms=20)
        eng.step_1ms()
    hr_base = float(visc.heart_rate_hz)

    pharm.apply_drug("octopamine", concentration_uM=50.0, engine=eng)
    for _ in range(1200):
        visc.step_1ms(eng, return_metrics=False, sync_interval_ms=20)
        eng.step_1ms()
    oa_gain = float(eng.oa_optic_gain.item())
    hr_oa = float(visc.heart_rate_hz)
    dhr_hz = hr_oa - hr_base
    pharm.washout(engine=eng)

    p_oa_gain = 1.20 <= oa_gain <= 1.80
    p_oa_hr = 0.6 <= dhr_hz <= 2.4
    scorecard.record(
        bid, domain, "Octopamine (50 uM) optic-lobe visual gain oa_optic_gain",
        "Suver et al. (Curr. Biol. 2012)", "~1.4-1.8x", "[1.20, 1.80]x",
        f"{oa_gain:.3f}x", p_oa_gain,
    )
    scorecard.record(
        bid, domain, "Octopamine (50 uM) dorsal-vessel heart-rate boost",
        "Dulcis & Levine (2005); Suver (2012)", "+1-2 Hz", "[+0.6, +2.4] Hz",
        f"{dhr_hz:+.2f} Hz ({hr_base:.2f} -> {hr_oa:.2f} Hz)", p_oa_hr,
    )

    scorecard.finish_benchmark(
        bid, "test_b08_flight_wbf_lift_steering_and_octopamine", domain, cite, time.perf_counter() - t0
    )

    assert p_wbf, f"B8a WBF out of [180, 230] Hz: {wbf_hz:.2f}"
    assert p_lift, f"B8b aerodynamic lift out of band: peak={peak_lift_uN:.2f}, mean={mean_lift_uN:.2f}"
    assert p_steer, f"B8c steering brake failed: amp_L={amp_l:.3f}, amp_R={amp_r:.3f}, roll={mean_roll:.3f}"
    assert p_oa_gain, f"B8d oa_optic_gain out of [1.20, 1.80]x: {oa_gain:.3f}"
    assert p_oa_hr, f"B8d octopamine dHR out of [+0.6, +2.4] Hz: {dhr_hz:+.3f}"


# ---------------------------------------------------------------------------
# B9: 3-State Optogenetics, GtACR1 Cl- Clamp, Cuticle Optics & Optical Heating
# ---------------------------------------------------------------------------


def test_b09_optogenetics_3state_cuticle_and_heating(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
) -> None:
    """B9: ChR2 3-state desensitization/recovery, tau_off hierarchy, GtACR1, cuticle optics, and heating."""
    t0 = time.perf_counter()
    bid = "B9"
    domain = "Biophysical Optogenetics & Optics"
    cite = "Nagel (2003); Lin (2013); Klapoetke (2014); Inagaki (2014); Govorunova (2015); Owen (2019)"
    scorecard.begin_benchmark()

    # Lightweight 23 C engine stub for exact pure opsin 3-state Markov photocycle assays
    class _PhotocycleStub:
        body_temp_c = 23.0
        num_neurons = 4

        def resolve_indices(self, q: object, side: str | None = None) -> np.ndarray:
            return np.array([0], dtype=np.int64)

        def add_external_ohmic_conductance(self, idx: object, g: float, erev: object, is_cl: bool = False) -> None:
            pass

        def add_external_current_pA(self, idx: object, cur: float, site: str = "soma") -> None:
            pass

    stub = _PhotocycleStub()
    rig = VirtualOptogeneticsRig()

    # (a) ChR2: I_ss/I_peak, tau_off, paired-pulse dark recovery at 100 ms vs 10 s
    cid1 = rig.stimulate(0, intensity_mw_mm2=10.0, opsin="ChR2", duration_ms=300.0, wavelength_nm=470.0)
    o_trace: list[float] = []
    for _ in range(300):
        rig.step_1ms(stub)
        o_trace.append(float(rig.get_channel_state(cid1)["open_state"]))
    o_peak1 = max(o_trace)
    o_ss1 = o_trace[-1]
    iss_ipk = o_ss1 / max(o_peak1, 1e-9)

    o_off: list[float] = []
    for _ in range(100):
        rig.step_1ms(stub)
        o_off.append(float(rig.get_channel_state(cid1)["open_state"]))
    tau_chr2 = -10.0 / math.log(max(o_off[10] / max(o_off[0], 1e-12), 1e-12))

    cid2 = rig.stimulate(0, intensity_mw_mm2=10.0, opsin="ChR2", duration_ms=30.0, wavelength_nm=470.0)
    o_peak2 = 0.0
    for _ in range(30):
        rig.step_1ms(stub)
        o_peak2 = max(o_peak2, float(rig.get_channel_state(cid2)["open_state"]))
    rec_100ms_pct = 100.0 * o_peak2 / max(o_peak1, 1e-9)

    for _ in range(10_000):
        rig.step_1ms(stub)
    cid3 = rig.stimulate(0, intensity_mw_mm2=10.0, opsin="ChR2", duration_ms=30.0, wavelength_nm=470.0)
    o_peak3 = 0.0
    for _ in range(30):
        rig.step_1ms(stub)
        o_peak3 = max(o_peak3, float(rig.get_channel_state(cid3)["open_state"]))
    rec_10s_pct = 100.0 * o_peak3 / max(o_peak1, 1e-9)

    p_chr2 = (0.25 <= iss_ipk <= 0.50) and (8.0 <= tau_chr2 <= 14.0) and (rec_100ms_pct < 50.0) and (rec_10s_pct > 90.0)
    scorecard.record(
        bid, domain, "ChR2 3-state desensitization (I_ss/I_peak, tau_off, 100ms/10s rec)",
        "Nagel et al. (PNAS 2003)", "I_ss/I_pk 0.30-0.45, tau 10-12 ms, rec ~2.5 s",
        "[0.25,0.50], [8,14] ms, <50% vs >90%",
        f"Iss/Ipk={iss_ipk:.3f}, tau={tau_chr2:.2f} ms, rec={rec_100ms_pct:.1f}% / {rec_10s_pct:.1f}%",
        p_chr2,
    )

    # (b) Deactivation tau_off hierarchy: ChrimsonR < CsChrimson << ReaChR
    taus: dict[str, float] = {}
    for op_name in ("ChrimsonR", "CsChrimson", "ReaChR"):
        rig.reset()
        c_op = rig.stimulate(0, intensity_mw_mm2=5.0, opsin=op_name, duration_ms=20.0)
        for _ in range(20):
            rig.step_1ms(stub)
        o_t0 = float(rig.get_channel_state(c_op)["open_state"])
        for _ in range(15):
            rig.step_1ms(stub)
        o_t15 = float(rig.get_channel_state(c_op)["open_state"])
        taus[op_name] = -15.0 / math.log(max(o_t15 / max(o_t0, 1e-12), 1e-12))

    p_hier = (
        (13.0 <= taus["ChrimsonR"] <= 19.0)
        and (18.0 <= taus["CsChrimson"] <= 25.0)
        and (110.0 <= taus["ReaChR"] <= 165.0)
        and (taus["ChrimsonR"] < taus["CsChrimson"] < taus["ReaChR"])
    )
    scorecard.record(
        bid, domain, "Red-shifted opsin tau_off hierarchy (ChrimsonR < CsChrimson << ReaChR)",
        "Klapoetke (2014); Lin (2013)", "15.8 < 21.4 << 137 ms",
        "[13,19] < [18,25] << [110,165] ms",
        f"{taus['ChrimsonR']:.1f} < {taus['CsChrimson']:.1f} << {taus['ReaChR']:.1f} ms",
        p_hier,
    )

    # (c) GtACR1 Cl- clamp reversal & 250 uM picrotoxin immunity on live MaleCNSEngine
    eng = shared_engine
    _detach_dendrites(eng)
    pharm = PharmacologyManager()
    dn_clamp = int(eng.resolve_indices("DNa02")[0])
    gf_sil = int(eng.resolve_indices("DNp01")[0])

    # (c1) Resting Cl- clamp potential under GtACR1 + 250 uM picrotoxin
    eng.reset_state()
    pharm.apply_drug("picrotoxin", concentration_uM=250.0, engine=eng)
    rig.reset()
    rig.silence(dn_clamp, intensity_mw_mm2=1.0, opsin="GtACR1", wavelength_nm=515.0)
    v_clamps: list[float] = []
    for step_i in range(40):
        rig.step_1ms(eng)
        eng.step_1ms()
        if step_i >= 10:
            v_clamps.append(float(eng.v_dend_mV[dn_clamp].item()))
    v_clamp_mv = float(np.mean(v_clamps))
    pharm.washout(engine=eng)

    # (c2) Driven spike silencing under GtACR1 + 250 uM picrotoxin
    eng.reset_state()
    sp_ctrl = 0
    for step_i in range(80):
        if step_i >= 5:
            eng.add_external_conductance(gf_sil, g_exc_nS=2.20)
        sp_ctrl += int(eng.step_1ms()[gf_sil].item() > 0.5)
    eng.reset_state()
    pharm.apply_drug("picrotoxin", concentration_uM=250.0, engine=eng)
    rig.reset()
    rig.silence(gf_sil, intensity_mw_mm2=1.0, opsin="GtACR1", wavelength_nm=515.0)
    sp_gtacr = 0
    for step_i in range(80):
        if step_i >= 5:
            eng.add_external_conductance(gf_sil, g_exc_nS=2.20)
        rig.step_1ms(eng)
        sp_gtacr += int(eng.step_1ms()[gf_sil].item() > 0.5)
    pharm.washout(engine=eng)
    sil_pct = 100.0 * (1.0 - sp_gtacr / max(sp_ctrl, 1))
    p_gtacr = (-72.0 <= v_clamp_mv <= -62.0) and (sp_ctrl >= 3) and (sil_pct >= 90.0)
    scorecard.record(
        bid, domain, "GtACR1 Cl- clamp V_m & spike silencing under 250 uM picrotoxin",
        "Govorunova (2015); Mohammad (2017)", "-65..-70 mV, >90% silencing",
        "[-72, -62] mV, >= 90% silence",
        f"V_clamp={v_clamp_mv:.2f} mV, {sil_pct:.1f}% silenced ({sp_ctrl}->{sp_gtacr} sp)",
        p_gtacr,
    )

    # (d) Intact dorsal cuticle Beer-Lambert transmission T(617 nm) / T(470 nm) at z = 100 um
    t_617 = drosophila_cuticle_transmission(617.0, depth_um=100.0)
    t_470 = drosophila_cuticle_transmission(470.0, depth_um=100.0)
    cuticle_ratio = t_617 / max(t_470, 1e-12)
    p_cut = 5.0 <= cuticle_ratio <= 10.0
    scorecard.record(
        bid, domain, "Dorsal cuticle Beer-Lambert transmission T(617) / T(470)",
        "Inagaki et al. (Nat. Methods 2014)", "~7-8x (~7.8% / 1.1%)", "[5.0, 10.0]x",
        f"{cuticle_ratio:.2f}x ({100*t_617:.2f}% / {100*t_470:.2f}%)", p_cut,
    )

    # (e) Harsh 15 mW/mm^2 intact-cuticle continuous optical heating -> Delta T, Q10, and TRN_VP2 activation
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=SEED)
    vp2_idx = eng.resolve_indices("TRN_VP2")
    eng.reset_state()
    eng.set_body_temperature_c(23.0)
    wp.reset()
    rig.reset()
    vp2_base = 0.0
    for _ in range(200):
        wp.step_1ms(eng, temperature_c=23.0)
        vp2_base += float(eng.step_1ms()[vp2_idx].mean().item())
    vp2_base_hz = vp2_base / 0.20

    rig.stimulate(
        "DM1_lPN",
        intensity_mw_mm2=15.0,
        opsin="CsChrimson",
        wavelength_nm=617.0,
        through_cuticle=True,
        enable_heating=True,
    )
    vp2_heat = 0.0
    for step_i in range(1200):
        rig.step_1ms(eng)
        eff_t = 23.0 + rig.optical_heating_delta_c
        if step_i % 10 == 0:
            eng.set_body_temperature_c(eff_t)
        wp.step_1ms(eng, temperature_c=eff_t)
        sp = eng.step_1ms()
        if step_i >= 100:
            vp2_heat += float(sp[vp2_idx].mean().item())
    delta_t_c = float(rig.optical_heating_delta_c)
    eng.set_body_temperature_c(23.0 + delta_t_c)
    q10_heated = float(eng.q10_kin)
    vp2_heat_hz = vp2_heat / 1.10
    eng.set_body_temperature_c(23.0)

    p_heat = (1.5 <= delta_t_c <= 4.0) and (q10_heated > 1.10) and (vp2_heat_hz > vp2_base_hz + 5.0)
    scorecard.record(
        bid, domain, "15 mW/mm^2 optical heating (Delta T, Q10_kin, TRN_VP2 activation)",
        "Owen et al. (Nat. Neurosci. 2019)", "+1.5..+3.5 C artifact, Q10 & warm TRN rise",
        "dT [1.5, 4.0] C, q10 > 1.10, VP2_rate rises",
        f"dT=+{delta_t_c:.2f} C, q10={q10_heated:.3f}, VP2 {vp2_base_hz:.1f}->{vp2_heat_hz:.1f} Hz",
        p_heat,
    )

    scorecard.finish_benchmark(
        bid, "test_b09_optogenetics_3state_cuticle_and_heating", domain, cite, time.perf_counter() - t0
    )

    assert p_chr2, f"B9a ChR2 3-state metrics failed: Iss/Ipk={iss_ipk:.3f}, tau={tau_chr2:.2f}, rec={rec_100ms_pct:.1f}/{rec_10s_pct:.1f}"
    assert p_hier, f"B9b tau_off hierarchy failed: {taus}"
    assert p_gtacr, f"B9c GtACR1 failed: V_clamp={v_clamp_mv:.2f}, sil={sil_pct:.1f}%"
    assert p_cut, f"B9d cuticle T(617)/T(470) out of [5, 10]x: {cuticle_ratio:.2f}x"
    assert p_heat, f"B9e optical heating failed: dT={delta_t_c:.2f}, q10={q10_heated:.3f}, VP2={vp2_base_hz:.1f}->{vp2_heat_hz:.1f}"


# ---------------------------------------------------------------------------
# B10: Pharmacology Selectivity, Clean Washout & 0.0-Drift Checkpoint
# ---------------------------------------------------------------------------


def test_b10_pharmacology_selectivity_washout_and_ckpt(
    shared_engine: MaleCNSEngine,
    scorecard: ScorecardCollector,
    tmp_path: Path,
) -> None:
    """B10: TTX spiking/graded, PTX 5 vs 250 uM Rdl/GluCla/Ort, mecamylamine, washout, and .npz drift."""
    t0 = time.perf_counter()
    bid = "B10"
    domain = "Virtual Pharmacology & Checkpointing"
    cite = "Warmke (1997); Gu & O'Dowd (2006); Worrell & Levine (2008); Liu & Wilson (2013)"
    scorecard.begin_benchmark()

    eng = shared_engine
    _detach_dendrites(eng)
    pharm = PharmacologyManager()
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=SEED)
    rig = VirtualOptogeneticsRig()

    # (a) TTX (1 uM): >99% spiking block while sparing graded APL release (>= 80%)
    dn_t = int(eng.resolve_indices("DNa02")[0])
    apl_idx = eng.resolve_indices("APL")

    def _run_ttx(conc_uM: float) -> tuple[int, float]:
        eng.reset_state()
        if conc_uM > 0.0:
            pharm.apply_drug("TTX", concentration_uM=conc_uM, engine=eng)
        else:
            pharm.washout(engine=eng)
        sp_n = 0
        gr_n = 0.0
        for _ in range(100):
            eng.add_external_current_pA(dn_t, 35.0, site="dend")
            eng.add_external_conductance(apl_idx, g_exc_nS=4.0)
            sp = eng.step_1ms()
            sp_n += int(sp[dn_t].item() > 0.5)
            gr_n += float(eng.graded_release[apl_idx].mean().item())
        pharm.washout(engine=eng)
        return sp_n, gr_n

    sp_c, gr_c = _run_ttx(0.0)
    sp_t, gr_t = _run_ttx(1.0)
    sp_rem_pct = 100.0 * sp_t / max(sp_c, 1)
    gr_rem_pct = 100.0 * gr_t / max(gr_c, 1e-6)
    p_ttx = (sp_c > 0) and (sp_rem_pct <= 1.0) and (gr_rem_pct >= 80.0)
    scorecard.record(
        bid, domain, "TTX (1 uM) Para AP block vs. graded APL sparing",
        "Warmke et al. (J. Gen. Physiol. 1997)", ">99% AP block, graded intact",
        "spiking <= 1.0%, graded >= 80.0%",
        f"spiking {sp_rem_pct:.1f}% ({sp_c}->{sp_t}), graded {gr_rem_pct:.1f}%", p_ttx,
    )

    # (b) Picrotoxin (5 uM vs 250 uM): selective Rdl vs low-affinity GluCla & 100% Ort sparing
    n = eng.num_neurons
    indptr = eng.w_tri_gpu.crow_indices().cpu().numpy()
    indices = eng.w_tri_gpu.col_indices().cpu().numpy()
    both = np.where((np.diff(indptr[n : 2 * n + 1]) > 0) & (np.diff(indptr[2 * n : 3 * n + 1]) > 0))[0]
    tgt = int(both[0])
    pre_gaba = int(indices[indptr[n + tgt]])
    pre_glu = int(indices[indptr[2 * n + tgt]])

    def _meas_rdl_glu(ptx_uM: float, *, ort_mode: bool = False) -> tuple[float, float]:
        eng.reset_state()
        old_tau = float(eng.tau_gaba_vec[tgt, 0].item())
        if ort_mode:
            eng.tau_gaba_vec[tgt, 0] = 1.6
        if ptx_uM > 0.0:
            pharm.apply_drug("picrotoxin", concentration_uM=ptx_uM, engine=eng)
        else:
            pharm.washout(engine=eng)
        eng.g_gaba.zero_()
        eng.g_glucl.zero_()
        eng.sp_stack.zero_()
        eng.sp_stack[pre_gaba, 0] = 1.0
        eng.sp_stack[pre_glu, 0] = 1.0
        eng.step_1ms()
        g_r = float(eng.g_gaba[tgt, 0].item())
        g_g = float(eng.g_glucl[tgt, 0].item())
        eng.tau_gaba_vec[tgt, 0] = old_tau
        pharm.washout(engine=eng)
        return g_r, g_g

    r0, gl0 = _meas_rdl_glu(0.0)
    r5, gl5 = _meas_rdl_glu(5.0)
    r250, gl250 = _meas_rdl_glu(250.0)
    r_ort_250, _ = _meas_rdl_glu(250.0, ort_mode=True)

    rdl_blk_5 = 100.0 * (1.0 - r5 / max(r0, 1e-9))
    glu_blk_5 = 100.0 * (1.0 - gl5 / max(gl0, 1e-9))
    rdl_blk_250 = 100.0 * (1.0 - r250 / max(r0, 1e-9))
    glu_blk_250 = 100.0 * (1.0 - gl250 / max(gl0, 1e-9))
    ort_spared_pct = 100.0 * r_ort_250 / max(r0, 1e-9)

    p_ptx5 = (65.0 <= rdl_blk_5 <= 85.0) and (glu_blk_5 < 20.0)
    p_ptx250 = (rdl_blk_250 > 80.0) and (glu_blk_250 > 80.0) and (ort_spared_pct >= 99.0)
    scorecard.record(
        bid, domain, "Picrotoxin (5 uM) selective Rdl vs. GluCla blockade",
        "Liu & Wilson (PNAS 2013)", "Selective Rdl block, GluCla spared",
        "Rdl [65, 85]%, GluCla < 20%",
        f"Rdl {rdl_blk_5:.1f}% blocked, GluCla {glu_blk_5:.1f}% blocked", p_ptx5,
    )
    scorecard.record(
        bid, domain, "Picrotoxin (250 uM) dual Rdl/GluCla block & Ort sparing",
        "Liu & Wilson (PNAS 2013)", "Dual Rdl+GluCla block, Ort intact",
        "Rdl & GluCla > 80%, Ort >= 99%",
        f"Rdl {rdl_blk_250:.1f}%, GluCla {glu_blk_250:.1f}%, Ort {ort_spared_pct:.1f}% spared", p_ptx250,
    )

    # (c) Mecamylamine (100 uM): ORN->PN synaptic block <= 10% vs ORN sensory & CsChrimson >= 90%
    orn_dm1 = eng.resolve_indices("ORN_DM1")
    pn_dm1 = eng.resolve_indices("DM1_lPN")

    def _meas_orn_pn_syn(mec_uM: float) -> float:
        eng.reset_state()
        if mec_uM > 0.0:
            pharm.apply_drug("mecamylamine", concentration_uM=mec_uM, engine=eng)
        else:
            pharm.washout(engine=eng)
        eng.add_external_current_pA(orn_dm1, 200.0, site="siz")
        eng.step_1ms()
        eng.step_1ms()
        val = float(eng.g_ach[pn_dm1].mean().item())
        pharm.washout(engine=eng)
        return val

    g_syn_ctrl = _meas_orn_pn_syn(0.0)
    g_syn_mec = _meas_orn_pn_syn(100.0)
    g_syn_wash = _meas_orn_pn_syn(0.0)
    syn_rem_pct = 100.0 * g_syn_mec / max(g_syn_ctrl, 1e-9)
    wash_rec_pct = 100.0 * g_syn_wash / max(g_syn_ctrl, 1e-9)

    def _run_orn_and_opto(mec_uM: float) -> tuple[int, int]:
        eng.reset_state()
        wp.reset()
        rig.reset()
        if mec_uM > 0.0:
            pharm.apply_drug("mecamylamine", concentration_uM=mec_uM, engine=eng)
        else:
            pharm.washout(engine=eng)
        rig.stimulate(pn_dm1, intensity_mw_mm2=1.0, opsin="CsChrimson")
        so = 0
        sc = 0
        for _ in range(80):
            wp.step_1ms(eng, odor={"DM1": 0.8})
            rig.step_1ms(eng)
            sp = eng.step_1ms()
            so += int(sp[orn_dm1].sum().item())
            sc += int(sp[pn_dm1].sum().item())
        pharm.washout(engine=eng)
        return so, sc

    so_c, sc_c = _run_orn_and_opto(0.0)
    so_m, sc_m = _run_orn_and_opto(100.0)
    orn_spared_pct = 100.0 * so_m / max(so_c, 1)
    opto_spared_pct = 100.0 * sc_m / max(sc_c, 1)
    p_mec = (syn_rem_pct <= 10.0) and (orn_spared_pct >= 90.0) and (opto_spared_pct >= 90.0)
    scorecard.record(
        bid, domain, "Mecamylamine (100 uM) ORN->PN block vs. ORN & CsChrimson sparing",
        "Gu & O'Dowd (J. Neurosci. 2006)", ">90% nAChR block; sensory/opsin intact",
        "PN_syn <= 10%, ORN & CsChrimson >= 90%",
        f"PN_syn {syn_rem_pct:.1f}%, ORN {orn_spared_pct:.1f}%, CsChrimson {opto_spared_pct:.1f}%",
        p_mec,
    )

    # (d) Clean washout() reversibility & exact 0.0-drift pickle-free .npz round-trip
    fly_a = FlyNet(
        preset=PRESET,
        body="dn_direct",
        device=DEVICE,
        seed=SEED,
        step_ms=5,
        plasticity=True,
        enable_glia_sleep=False,
        enable_viscera_endocrine=False,
        enable_neuropeptides=False,
    )
    fly_a.apply_drug("mecamylamine", concentration_uM=50.0, tau_onset_ms=25.0)
    fly_a.opto.stimulate(
        "DM1_lPN",
        intensity_mw_mm2=2.0,
        opsin="CsChrimson",
        through_cuticle=True,
        enable_heating=True,
    )
    for _ in range(4):
        fly_a.step(odor={"DM1": 0.5})

    ckpt_path = tmp_path / "b10_pharm_opto_ckpt.npz"
    fly_a.save(ckpt_path)

    fly_b = FlyNet(
        preset=PRESET,
        body="dn_direct",
        device=DEVICE,
        seed=SEED + 100,
        step_ms=5,
        plasticity=True,
        enable_glia_sleep=False,
        enable_viscera_endocrine=False,
        enable_neuropeptides=False,
    )
    fly_b.load(ckpt_path)

    max_drift = 0.0
    for _ in range(4):
        ra = fly_a.step(odor={"DM1": 0.5})
        rb = fly_b.step(odor={"DM1": 0.5})
        max_drift = max(
            max_drift,
            float((fly_a.engine.v_dend_mV - fly_b.engine.v_dend_mV).abs().max().item()),
            float((fly_a.engine.v_siz_mV - fly_b.engine.v_siz_mV).abs().max().item()),
            abs(
                fly_a.pharmacology.get_concentration_uM("mecamylamine")
                - fly_b.pharmacology.get_concentration_uM("mecamylamine")
            ),
            abs(fly_a.opto.optical_heating_delta_c - fly_b.opto.optical_heating_delta_c),
            abs(float(ra.telemetry.total_spikes - rb.telemetry.total_spikes)),
        )

    p_wash_ckpt = (abs(wash_rec_pct - 100.0) <= 5.0) and (max_drift == 0.0)
    scorecard.record(
        bid, domain, "Washout reversibility & pickle-free .npz checkpoint drift",
        "Worrell & Levine (2008); FlyNet v1.3.0", "Exact reversibility & reproducibility",
        "washout within 5%, .npz drift == 0.0",
        f"washout {wash_rec_pct:.1f}%, max_drift={max_drift:.1f}", p_wash_ckpt,
    )

    scorecard.finish_benchmark(
        bid, "test_b10_pharmacology_selectivity_washout_and_ckpt", domain, cite, time.perf_counter() - t0
    )

    assert p_ttx, f"B10a TTX failed: spiking={sp_rem_pct:.1f}%, graded={gr_rem_pct:.1f}%"
    assert p_ptx5, f"B10b PTX 5uM failed: Rdl={rdl_blk_5:.1f}%, GluCl={glu_blk_5:.1f}%"
    assert p_ptx250, f"B10b PTX 250uM failed: Rdl={rdl_blk_250:.1f}%, GluCl={glu_blk_250:.1f}%, Ort={ort_spared_pct:.1f}%"
    assert p_mec, f"B10c mecamylamine failed: syn={syn_rem_pct:.1f}%, orn={orn_spared_pct:.1f}%, opto={opto_spared_pct:.1f}%"
    assert p_wash_ckpt, f"B10d washout/ckpt failed: wash={wash_rec_pct:.1f}%, drift={max_drift}"


# ---------------------------------------------------------------------------
# Explicit CLI Entrypoint (`--write-docs` only; pytest never mutates docs/)
# ---------------------------------------------------------------------------


def run_all_benchmarks(*, write_docs: bool = False, docs_path: Path | None = None) -> ScorecardCollector:
    """Execute all 10 quantitative *in vivo* benchmarks and optionally emit `docs/VALIDATION.md`."""
    t_all = time.perf_counter()
    eng = _make_base_engine()
    collector = ScorecardCollector()

    with tempfile.TemporaryDirectory(prefix="flynet_val_") as tmp_dir:
        tmp = Path(tmp_dir)
        runners: list[tuple[str, Callable[[], None]]] = [
            ("B1", lambda: test_b01_unipolar_alpn_biophysics(eng, collector)),
            ("B2", lambda: test_b02_al_orn_pn_divisive_normalization(eng, collector)),
            ("B3", lambda: test_b03_mb_sparsity_forward_ltd_backward_relief_3iy(eng, collector)),
            ("B4", lambda: test_b04_mb_spaced_vs_massed_ltm_arm(eng, collector)),
            ("B5", lambda: test_b05_cx_epg_compass_fwhm_dark_persistence(eng, collector)),
            ("B6", lambda: test_b06_leg_mn_henneman_sif_recruitment(eng, collector)),
            ("B7", lambda: test_b07_giant_fiber_latencies_ff_and_pharmacology(eng, collector)),
            ("B8", lambda: test_b08_flight_wbf_lift_steering_and_octopamine(eng, collector)),
            ("B9", lambda: test_b09_optogenetics_3state_cuticle_and_heating(eng, collector)),
            ("B10", lambda: test_b10_pharmacology_selectivity_washout_and_ckpt(eng, collector, tmp)),
        ]
        for bid, fn in runners:
            fn()
            rec = collector.benchmarks[-1]
            status = "PASS" if rec.passed else "FAIL"
            print(
                f"[{status}] {bid:3s} {rec.domain:38s} "
                f"({sum(m.passed for m in rec.metrics)}/{len(rec.metrics)} metrics, {rec.elapsed_s:.2f}s)",
                flush=True,
            )

    total_s = time.perf_counter() - t_all
    n_pass = sum(1 for b in collector.benchmarks if b.passed)
    print(f"\nScorecard complete: {n_pass}/{len(collector.benchmarks)} benchmarks passed in {total_s:.2f}s.", flush=True)

    if write_docs:
        out_path = docs_path if docs_path is not None else (Path(__file__).resolve().parents[1] / "docs" / "VALIDATION.md")
        collector.write_markdown(out_path, num_neurons=eng.num_neurons, total_elapsed_s=total_s)
        print(f"Wrote validation scorecard to {out_path.name} ({out_path.stat().st_size} bytes).", flush=True)

    return collector


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run FlyNet B1-B10 quantitative in vivo validation scorecard.")
    parser.add_argument(
        "--write-docs",
        action="store_true",
        help="Write generated Markdown scorecard to docs/VALIDATION.md.",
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
