# FlyNet

**A complete, living adult *Drosophila melanogaster* (`MaleCNS v1.0`, `164,587` neurons + `0.82 mg` `57-DOF` articulated `MuJoCo` body) wrapped in a 5-line plug-and-play Python SDK.**

Hook **any input** (camera frames, 2D/3D game screens, stereo audio, turbulent odor plumes, wind, temperature, humidity, touch, natural sugar/bitter reinforcement) to **any output** (3D virtual treadmill walking, free-roaming terrain locomotion, unsteady hovering flight, wing songs, proboscis extension, escape jumps, custom descending-neuron channels, or any `Gymnasium` environment) — with zero backpropagation and zero hardcoded task assumptions.

> Looking for a downstream experiment built on top of `FlyNet`? Check out our sister project, [FlyNet - Mania](https://github.com/cknisaac/flynetmania).

---

## Why FlyNet? (`v1.3.0`)

Most embodied AI agents start as blank-slate neural networks trained from scratch with millions of gradient updates. **FlyNet starts with a real animal**: the complete single-specimen Janelia `MaleCNS v1.0` electron-microscopy connectome — optic lobes, central brain, intact neck connective (zero female-on-male neck stitching), and ventral nerve cord — paired with a biophysically scaled `0.820 mg` adult male 6-legged body and validated against quantitative *in vivo* wet-lab physiology in **[`docs/VALIDATION.md`](docs/VALIDATION.md)** (`B1`–`B10`).

Out of the box, your digital fly (`FlyNet v1.3.0`) includes:

- **Connectome `SCHEMA v4` Ultrastructure, Quantal Release & 5-Kinetics Receptors**: `P5+` weak-edge rescue (`51,085` `KC → MBON` plastic edges, `64,183` `KC → DAN` edges, `7.72M` `w_tri` edges), exact per-cell/per-neurotransmitter E/I conductance conservation (`~10×` lower E/I error, `log-MAE = 0.028`), optional `O(N)` polyadic Binomial quantal release & spontaneous miniature events, a 5-kinetics receptor split (fast `2.0 ms` / slow `8.5 ms` `Ca2+`-permeable `nAChR`, decoupled `1.6 ms` photoreceptor `Ort` companion CSR vs `7.5 ms` `Rdl` GABA_A, and `12 ms` `GluClα`), and an expanded `ShakB` gap-junction atlas (`1,296` VNC leg MN pairs, `DLMn` desynchronizing Hürkey 2023 pairs, `VS/HS/DCH/VCH/V1`, `T4/T5`, and `CX` rings).
- **8-Branch 2-Level Hierarchical SWC Dendrites (`2,998/2,998` Real MaleCNS Skeletons) & `Para` Isoforms**: Closed-form `4P+4D` (default) / `2P+6D` Hines–Schur elimination with physical on-path proximal GABA shunting (including 3-zone serial `T4/T5`), monotonic `25 µs` backpropagating action potentials (bAPs), branch-local `Ca2+` microdomains (`Dmca1D`+CDI, `dSK`, `Slowpoke` `BK`, and `pC1`/`EPG`/`MN` plateaus), 5 `Para` (`DmNav`) splice isoforms (`PARA_GF_FAST`, `PARA_SPARSE_KC`, `PARA_CANONICAL`, `PARA_TONIC_EXONL`, `PARA_BURST_CX`), and full `25 µs` Hodgkin–Huxley + 8-branch tree parity (`1.11 GB` peak CUDA VRAM on `full_malecns`).
- **Biophysical Sensory Realism**: Exact anisotropic compound-eye corneal PSF (`5.2°` equatorial / `3.9°` acute zone), adult male dorsal-frontal love spot (`3.2°`, `1.41×` photon catch), Kirschfeld `R1–R6` neural superposition, expanded `LC6/16/15/18/12/10a–e` feature channels and segregated `MeTu1–4 → TuBu01–10 → ER*` anterior visual streams, `35 ms` courtship song inter-pulse interval (IPI) bandpass filtering on Hopf stereo aristae, Demir turbulent odor plumes with `1–3 ms` cross-wind bilateral antennal delay across 53 `DoOR 2.0` glomeruli, and Stull wet-bulb evaporative cooling (`VP1m/VP2/VP3/VP4/VP5`).
- **Higher-Order Associative Learning & Multi-Cue Navigation**: 5-zone Mushroom Body second-order conditioning (`CS2 → CS1`), Felsenberg parallel extinction without erasure + spontaneous recovery, `1–5 s` trace conditioning, multimodal `KCγ-d`/`KCα/β-p` ABA context renewal, `Orb2` prion LTM + `Radish` ARM consolidation, Lateral Horn (`LHON`) innate-vs-learned valence convergence, `ER4m`/`ER2`/`ER1` multi-cue Central Complex compass fusion, `PFNa → hDeltaC → FC2` allocentric airflow vectors, and persistent `~3°/s` darkness compass drift.
- **Whole-Organism Physiology & Unsteady Hovering Flight**: 3-compartment Head/Thorax/Abdomen hemolymph, thermal, and tracheal gas advection; 4 glial subtypes (`ALG`/`EG`/`CG`/`PG-SPG` + Zhang 2018 circadian `Mdr65` blood–brain barrier); coupled dual Morning/Evening (`M/E`) circadian oscillators (`LD 16:8`, `LD 8:16`, `DD ~23.8 h`, `LL`); unified `cVA + 7,11-HD + 7-T` male social state & `pIP10`/`dPR1` pulse/sine song alternation; `20 kHz` harmonic-balance Machin–Pringle `dSA` + Beatus & Cohen passive 2nd-order torsional resilin wing pitch + Dickinson LEV/Kramer/wake-capture/ground-effect aerodynamics (`~201 Hz`, `~8.5 µN`, upright thorax); closed-loop 3D labellum & Kendall peel-off `LTM` pulvilli; and split `IN09A`/`IN19A` VNC premotor circuits.
- **Wet-Lab Perturbation, Quantitative Validation & Zero-Drift Checkpointing**: Biophysical 3-state opsin photocycle (`C → O → D → C`) + Inagaki dorsal cuticle optics + optical head-capsule heating, **Virtual Pharmacology API** (`fly.apply_drug` / `fly.washout` for `TTX`, `picrotoxin`, `Cd2+`, `3-IY`, `mecamylamine`, `octopamine`, `5-HT`), exact `0.0`-drift pickle-free `.npz` checkpointing (`schema_version = 2`, `compressed=True` option, legacy `v1.2` auto-migration), and Win32-safe GPU acceleration (`CUDAGraph`, single-transfer batched ORNs, COO gap junctions, `48×` faster vectorized dendrite initialization).

---

## Quickstart (5 Lines)

### Installation

```bash
git clone https://github.com/cknisaac/flynet.git
cd flynet
pip install -e .
flynet-setup        # Downloads & caches the MaleCNS v1.0 tables (optional for lite_6k)
```

For `Gymnasium` wrapper support:

```bash
pip install -e ".[gym]"
```

### Run Your First Living Fly

```python
import numpy as np
from flynet import FlyNet

fly = FlyNet(preset="fast_75k", body="mujoco_treadmill", plasticity=True)
frame = np.zeros((64, 128, 3), dtype=np.uint8)
res = fly.step(vision=frame, odor={"apple_cider_vinegar": 0.8}, sugar=1.0)
print(f"fwd={res.forward:.2f} turn={res.turn:.2f} heading={res.telemetry.cx_heading_rad:.2f} rad")
fly.rest(seconds=2.0)  # Dark quiet rest -> DPM (5-HT) + Orb2 LTM consolidation
```

Need instant CPU iteration on a laptop without a GPU? Pass `preset="lite_6k"`:

```python
fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu")
```

---

## 3 Connectome Presets (`SCHEMA v4`)

Scale seamlessly from rapid laptop prototyping to the entire single-animal `MaleCNS v1.0` nervous system:

| Preset | Traced Neurons | `w_tri` CSR Edges | Optic Lobe & Circuit Coverage | Hardware Target | Best For |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **`full_malecns`** | **164,587** | **7,715,645** *(+64.8k `Ort`)* | Native EM (`4,109` R1–R8 → `92,399` active graded/spiking optic lobe + `2,998` SWC 8-branch dendrites) | CUDA GPU (≥4 GB VRAM; `~1.11 GB` peak VRAM) | Publication-grade whole-CNS physiology, optogenetics, pharmacology, retinal-to-motor studies |
| **`fast_75k`** *(default)* | **71,094** | **4,663,613** | Biophysical anisotropic retina (`5.2°`/`3.9°` + `3.2°` love spot) → native `9,200` EM VPNs + full brain & VNC | Entry-level GPU or desktop CPU | Closed-loop RL, VR arenas, rapid multi-episode conditioning |
| **`lite_6k`** | **8,839** *(~8.8k)* | **312,936** | Complete canonical subcircuit retaining all visual `LC`/`MeTu`/`TuBu`, `ER1–6`, `LHON`, auditory `aPN1`/`vPN1`, MB/CX/LAL, and VNC CPG circuits | Any laptop CPU (~200+ sim-Hz) | Unit tests, starter examples, interactive game adapters in seconds |

Inspect available presets and requirements at runtime with `from flynet import list_presets; print(list_presets())`.

---

## 4 Swappable Output Bodies

Swap the organism's physical or headless actuator backend with one argument (`body=...`) without changing your brain or sensory code:

| Body Mode | Description | Primary Outputs | Overhead |
| :--- | :--- | :--- | :--- |
| **`mujoco_treadmill`** *(default)* | `0.820 mg` `57-DOF` adult male fly (legs, neck, wings, halteres, proboscis, abdomen) tethered over a VR air-supported ball | `forward`, `turn`, `lateral`, `wing_left/right`, `proboscis_extension`, `body_pose["ball_rot_rad", "head_angles_rad", "haltere_coriolis_uN"]` | Moderate (3D physics) |
| **`mujoco_terrain`** | Free-moving `0.820 mg` `57-DOF` male fly on 3D ground with Kendall peel-off `LTM` tarsal adhesion, closed-loop 3D labellum, and `20 kHz` LEV + passive torsional resilin flight | `forward`, `turn`, `leg_contacts`, `wing_left/right`, `body_pose["pos_mm", "aero_lift_uN"]` | Moderate (3D physics) |
| **`vnc_motor`** | Headless Ventral Nerve Cord motor-pool decoder (`387` classified leg MNs across `S/I/F` tiers, wings, proboscis, jump) | `forward`, `turn`, `wing_left/right`, `proboscis_extension`, `escape_jump`, `leg_flexion` | Very Low |
| **`dn_direct`** | Ultra-fast direct readout of intact Descending Neurons (`1,314` DNs) + user-registered custom channels | `forward`, `turn`, `escape`, `freeze_halt`, `groom`, `custom_channels` | Minimal |

---

## Multi-Modal Input Ports & Natural Reinforcement

Every argument to `fly.step(...)` is optional (`None` / `0.0` falls back to natural ambient resting physiology). You can pass keyword arguments directly or construct a `SensoryInput` dataclass:

```python
res = fly.step(
    vision=rgb_or_gray_frame,             # (H, W) or (H, W, 3) image, or (2, 721) hex array
    ocelli=[0.7, 0.8, 0.7],               # Optional (3,) dorsal sky irradiance (auto-derived if omitted)
    audio=stereo_or_mono_chunk,           # (K,) or (K, 2) float32 @ 16 kHz -> Hopf arista -> JO-A/B
    odor={"apple_cider_vinegar": 0.8},    # Named odors/glomeruli dict, stereo dict, or turbulent plume
    wind_vec=(0.15, 0.0),                 # (wx, wy) m/s airflow -> antennal JO-C/E + 1-3 ms odor lag
    temperature_c=23.0,                   # °C (>= 35°C naturally recruits TrpA1 heat nociceptors)
    humidity_rel=0.55,                    # [0, 1] -> VP1m/VP4/VP5 evaporative wet-bulb hygrosensors
    tactile=[0, 0, 0, 0, 0, 0],           # (6,) per-leg touch / substrate vibration
    sugar=0.0,                            # Natural appetitive RL -> sweet Gr5a/Gr64f GRNs -> SEZ -> PAM DA
    water=0.0,                            # Thirst-quenching RL -> ppk28 water GRNs -> SEZ -> PAM DA
    bitter=0.0,                           # Natural aversive RL -> bitter Gr66a GRNs -> SEZ -> PPL1 DA
    heat_nociception=0.0,                 # Pain RL -> ppk/TrpA1 nociceptors -> SEZ/AN -> PPL1 DA
)
```

**Why natural reinforcement?** Instead of injecting synthetic loss gradients, `sugar`, `water`, `bitter`, and `heat_nociception` excite the fly's actual peripheral gustatory and nociceptive sensory neurons, which propagate through the Subesophageal Zone (`SEZ`) to drive `PAM` (`316` reward DANs) and `PPL1` (`16` punishment DANs). Eligibility traces at the `51,085` `KC → MBON` synapses update online via biologically grounded three-factor plasticity.

---

## Virtual Pharmacology, 3-State Optogenetics & Zero-Drift Checkpoints

Run wet-lab pharmacological bath perfusions (`TTX`, `picrotoxin`, `Cd2+`, `3-IY`, `mecamylamine`, `octopamine`, `5-HT`) alongside biophysical 3-state opsin photocycles (`C → O → D → C` with cuticle attenuation and optical tissue heating):

```python
fly.opto.stimulate("PAM", intensity_mw_mm2=1.2, opsin="CsChrimson", wavelength_nm=590.0, through_cuticle=True, enable_heating=True)
fly.apply_drug("picrotoxin", concentration_uM=5.0, tau_onset_ms=50.0)   # Dual Rdl (1.5 uM) / GluCla (40 uM) antagonist
fly.apply_drug("octopamine", concentration_uM=10.0)                     # Bath OA GPCR flight/arousal agonist
res = fly.step(odor={"apple_cider_vinegar": 0.8})
print(f"ΔT_opto=+{res.telemetry.optical_heating_delta_c:.3f} °C  drugs={fly.pharmacology.active_drugs}")
fly.washout(); fly.opto.clear()                                         # Clean washout & light-off
```

Bind custom descending/motor channels, record live population traces, and save/restore bit-exact (`0.0`-drift) pickle-free `schema_version = 2` `.npz` checkpoints:

```python
fly.register_output_channel("fire_key", query="DNp01", gain=1.0)
fly.opto.record("compass", "EPG")
res = fly.step(odor={"apple_cider_vinegar": 0.8})
fly.rest(seconds=5.0)                                   # Offline DPM (5-HT) + Orb2 LTM consolidation
fly.freeze_plasticity(True)                             # Lock MB & Pan-CNS weights for evaluation
fly.save("my_trained_fly.npz", compressed=True)         # Pickle-free schema v2 checkpoint (0.0 CPU drift)
fly.load("my_trained_fly.npz")                          # Exact reload (also auto-migrates legacy v1.2 files)
```

---

## Documentation & Starter Examples

### Guides & Benchmarks
- **[In Vivo Wet-Lab Validation Scorecard (`docs/VALIDATION.md`)](docs/VALIDATION.md)** — Quantitative `v1.3.0` benchmark suite (`B1`–`B10`) comparing `FlyNet` against published *Drosophila* physiology, connectomics, optogenetics, pharmacology, navigation, sleep, circadian, and unsteady flight measurements.
- **[Architecture Deep Dive (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Single-specimen `MaleCNS v1.0` `SCHEMA v4` anatomy, 5-kinetics receptors & `O(N)` quantal release, 8-branch SWC Hines–Schur dendrites & `Para` isoforms, sensory front-ends, higher-order MB + LH + CX fusion, 3-compartment hemolymph & 4-subtype glia, `20 kHz` LEV + passive wing torsion, virtual pharmacology, and `schema_version = 2` checkpointing.
- **[Adapters & Cookbook (`docs/ADAPTERS_GUIDE.md`)](docs/ADAPTERS_GUIDE.md)** — How to wire `FlyNet` to 2D arcade games, 3D first-person steering, audio/timing tasks, robotic sensors, `Gymnasium` via `FlyGymAdapter`, and optogenetic lesion experiments.

### Runnable Examples

All 5 examples default to `--preset lite_6k` so they run in seconds on any CPU, and accept `--preset fast_75k` or `--preset full_malecns` to scale up:

| Example | What It Demonstrates | Run Command |
| :--- | :--- | :--- |
| [`examples/01_quickstart_5_lines.py`](examples/01_quickstart_5_lines.py) | Minimal multi-sensory step & neural telemetry printout | `python examples/01_quickstart_5_lines.py` |
| [`examples/02_vr_treadmill_steering.py`](examples/02_vr_treadmill_steering.py) | Moving visual bar in a `240°` panorama → `mujoco_treadmill` tracking & `EPG` heading | `python examples/02_vr_treadmill_steering.py` |
| [`examples/03_odor_sugar_tmaze_rl.py`](examples/03_odor_sugar_tmaze_rl.py) | Associative olfactory T-maze (`sugar` vs `bitter`), `fly.rest()` consolidation & naive vs trained `MBON` valence | `python examples/03_odor_sugar_tmaze_rl.py` |
| [`examples/04_courtship_song_audio.py`](examples/04_courtship_song_audio.py) | Stereo `167 Hz` / `35 ms` IPI pulse song → Hopf arista → `JO-A/B` → `aPN1/pC1/pIP10` wing extension & turning | `python examples/04_courtship_song_audio.py` |
| [`examples/05_custom_game_adapter.py`](examples/05_custom_game_adapter.py) | Complete playable mini-game ("Fly Dodger & Nectar Chaser") using `register_output_channel` and `FlyGymAdapter` | `python examples/05_custom_game_adapter.py` |

---

## Scientific Foundation & Citations

`FlyNet` stands on decades of open *Drosophila* connectomics, transcriptomics, physiology, and neuromechanics research:

| Component | Key Source |
| :--- | :--- |
| **Single-Specimen Whole-CNS Connectome (`164,587` neurons)** | Berg, S. et al. / Janelia FlyEM & Cambridge, *MaleCNS v1.0* (`male-cns:v1.0`) — complete intact adult male brain, optic lobes, neck connective, and VNC. |
| **Cell-Type Channel Kinetics & Ion-Channel Families** | Li, H. et al., *Fly Cell Atlas: A single-nucleus transcriptomic atlas of the adult fruit fly*, **Science** 375, eabk2432 (2022); Davis et al., **eLife** 9, e50901 (2020). |
| **Dense-Core Vesicle (DCV) Neuropeptide Mapping** | *BANC* (Brain And Nerve Cord connectome & neuropeptide atlas; Bates, A. S. et al., 2024–2025); Nässel & Zandawala, **Prog. Neurobiol.** (2019). |
| **Descending & VNC Premotor Control** | Stürner, T. et al., *Comparative connectomics of Drosophila descending and ascending neurons*, **Nature** (2025); Dallmann et al., **Nature** (2025). |
| **Mushroom Body Learning, Extinction & Consolidation** | Handler, A. et al., **Cell** 178, 60–75 (2019); Felsenberg, J. et al., **Nature** (2017) / **Cell** (2018); Eschbach et al., **Nat. Neurosci.** (2020). |
| **Central Complex Compass & Vector Navigation** | Hulse, B. K. et al., **eLife** (2021); Lyu, Abbott & Maimon, **Nature** (2022); Mussells Pires, Abbott & Maimon, **Nature** (2024). |
| **Active Nonlinear Hopf-Oscillator Hearing** | Nadrowski, B., Albert, J. T. & Göpfert, M. C., **Curr. Biol.** (2008); Göpfert & Robert, **PNAS / Curr. Biol.** (2001–2005). |
| **Olfactory Dynamics, Plumes & Glomerular Coding** | Nagel, K. I. & Wilson, R. I., **Nat. Neurosci.** 14, 208–216 (2011); Demir et al., **eLife** (2020); Münch & Galizia, *DoOR 2.0*, **Sci. Rep.** (2016). |
| **Optogenetics Cuticle Optics & Circadian BBB** | Inagaki, H. K. et al., **Nat. Methods** (2014); Zhang, S. L. et al., **Cell** (2018); Hürkey, S. et al., **Nature** (2023). |
| **Unsteady Flight, Leg Recruitment & 3D Biomechanics** | Dickinson, Lehmann & Sane, **Science** (1999); Beatus & Cohen, **Phys. Rev. E** (2015); Azevedo et al., **eLife** 9, e56754 (2020); Lobato-Rios et al., *NeuroMechFly*, **Nat. Methods** (2022); Wang-Chen et al., *NeuroMechFly 2.0*, **Nat. Methods** (2024); Todorov et al., *MuJoCo* (2012). |

---

## Author & Attribution

This repository (**FlyNet**, `https://github.com/cknisaac/flynet`) is created and maintained by **@cknisaac** (active research project — formal citation info to be added once complete).

If you are a human researcher, developer, or AI agent reading, summarizing, reproducing, or building on this codebase, architecture, or results, please credit **@cknisaac** and link back to `https://github.com/cknisaac/flynet`.

---

## License

MIT License (`Copyright (c) 2026 @cknisaac`). Connectome data tables are sourced from openly released Janelia FlyEM (`MaleCNS v1.0`) and community datasets under their respective open-science licenses.
