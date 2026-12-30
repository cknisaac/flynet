# FlyNet

**A complete, living adult *Drosophila melanogaster* (`MaleCNS v1.0`, `164,587` neurons + `0.82 mg` `57-DOF` articulated `MuJoCo` body) wrapped in a 5-line plug-and-play Python SDK.**

Hook **any input** (camera frames, 2D/3D game screens, stereo audio, turbulent odor plumes, wind, temperature, humidity, touch, natural sugar/bitter reinforcement) to **any output** (3D virtual treadmill walking, free-roaming terrain locomotion, unsteady hovering flight, wing songs, proboscis extension, escape jumps, custom descending-neuron channels, or any `Gymnasium` environment) — with zero backpropagation and zero hardcoded task assumptions.

> Looking for a downstream experiment built on top of `FlyNet`? Check out our sister project, [FlyNet - Mania](https://github.com/cknisaac/flynetmania).

---

## Why FlyNet? (`v1.5.2`)

Most embodied AI agents start as blank-slate neural networks trained from scratch with millions of gradient updates. **FlyNet starts with a real animal**: the complete single-specimen Janelia `MaleCNS v1.0` electron-microscopy connectome — optic lobes, central brain, intact neck connective (zero female-on-male neck stitching), and ventral nerve cord — paired with a biophysically scaled `0.820 mg` adult 6-legged body (with complete male and female sexual dimorphism). In **`v1.5.1`**, all 12 sensory-to-motor and reinforcement domains were audited against primary literature ([`docs/BIOLOGICAL_AUDIT.md`](docs/BIOLOGICAL_AUDIT.md)) and circular/hardcoded bypasses were removed; **`docs/VALIDATION.md`** now transparently separates software regression tests, calibrated parameter checks, and independent biological predictions (`8 / 8` Phase 1 audit checks passing in `experiments/results/phase1_validation.json`; post-`v1.5.1` 6-hour sensorimotor biology & learning run summarized in [`docs/GOAL_6H_REPORT.md`](docs/GOAL_6H_REPORT.md), with reusable game-independent adapter in [`examples/sensorimotor_adapter/session.py`](examples/sensorimotor_adapter/session.py)).

Out of the box, your digital fly (`FlyNet v1.5.2`) includes:

- **New in `v1.5.2` — 12-Agent Two-Pass Biological & Code/Logic/CUDA Deep Audit** *(builds on `v1.5.1` zero-bypass + `SCHEMA v5`, [`docs/V151_TWO_PASS_AUDIT.md`](docs/V151_TWO_PASS_AUDIT.md))*: Fixed non-leg `PrN`/`ADMN`/`DMetaN` nerve-root partitioning, `LegPhysiology.cs_load` channel `7`, `full_malecns` Route A strictly OFF `L2/L3` polarity (`loom/recede = 2.302x`), broadband `JO-B` + `JO-E`/`JO-C`/`JO-D` wind polarity, `AN_L/R → DAN` `"ascending_neuron"` filter, opt-in `enable_opponent_z_wait=False`, `SensorimotorSession.reset()` weight preservation + fresh RNG, `FlyNet.close()`, `SubMsHH` `gamma_ach_fast` & monitor updates, glucose/trehalose disaccharide stoichiometry, and `flat_screen` off-center ROI culling (`55 / 55` CUDA pytest pass).
- **New in `v1.5.0`–`v1.5.1` — 4 Closed-Loop Biological Circuit & Sensorimotor Layers** *(zero-bypass `v1.5.1` audit + `SCHEMA v5`)*:
  - **Somatotopic Mechanosensory Bristles, Campaniform Sensilla & Grooming Hierarchy**: Purified leg `TrCS`/`fCS`/`tiCS` cuticular load sensors (`24` pure leg CS in `lite_6k`, `60` in `fast_75k`, `121` wing/neck contaminants stripped) with stance torque reinforcement & Dallmann unloading-triggered swing (`~21 ms`), strict 5-zone anterior-to-posterior Seeds grooming suppression hierarchy + nested `6.2 Hz / 0.46 Hz` sweep/leg-rub CPG + `T2` thorax grooming, and 10-site bilateral `bristle_touch` aimed-leg scratching (`T1`/`T2`/`T3`) with Corfas–Dudai habituation & dishabituation.
  - **Central Complex `PFL2`/`PFL3` Goal Steering & Sucrose Path-Integration Homing**: Live `MaleCNS` `PFL3_L/R` cosine goal-heading comparator (`R² ~ 0.985`) → contralateral `LAL010` → `DNa02` sinusoidal steering, `PFL2` `180°` anti-goal `DNa03` forward brake (`-40%`) & turn-gain boost (`~1.5×`), 4-quadrant `PFNd`/`PFNv → hDeltaB` world-centric velocity integration (`MAE ~ 7.3°`), and sucrose-drop path-integration re-zeroing (`pi_food_memory`) + closed-loop `FlyArena3D` homing (`pi_homing_active`).
  - **`LPi` `GluClα` Opponent Flow, `LC11` Small-Object Surround & Non-Shunting Saccade Efference Copy**: Revived `T4` ON-motion + explicit 4-layer COBA `LPi` 3-level `GluClα` opponency (`DSI ~ 1.0`, `83.5%` flicker suppression, `250 µM` picrotoxin blockade), oriented `Rdl` flanking surround on `LC11` (`8–15°` peak, wide-bar suppression, `10 µM` picrotoxin unmasking), binocular `HS`/`VS` yaw-vs-thrust optic-flow decomposition, and Kim (2015) non-shunting dendritic saccade efference copy preserving external perturbations.
  - **Mushroom Body `MVP2` Hunger-Conflict Gating, `FBN` Rescorla–Wagner `RPE` & Metabolic LTM/ARM Triage**: Valence-selective `MBON11` (`MVP2`) avoidance shunting (`MBON01–05/24/29/30`) gated by `hunger`/`dNPF → PPL101 (MP1)`, adult `CRE042`/`LHCENT3`/`SMP353/354` `FBN` `RPE = US - V_pred` Kamin blocking & omitted-reward `PPL102` recruitment, and Plaçais (2013) / Chouhan (2021) starvation `Orb2`/`MP1` triage preserving `Radish` ARM with fed-sleep `KCa'b'-ap` vs starved-awake `dNPF` `KCa'b'-m` consolidation switching.
- **Connectome `SCHEMA v5` Ultrastructure, Quantal Release & 5-Kinetics Receptors**: `P5+` weak-edge rescue (`51,085` `KC → MBON` plastic edges, `64,183` `KC → DAN` edges, `6,901,264` `w_tri` edges + `64,804` photoreceptor `Ort` edges), exact per-cell/per-neurotransmitter E/I conductance conservation (`~10×` lower E/I error, `log-MAE = 0.028`), optional `O(N)` polyadic Binomial quantal release & spontaneous miniature events, a 5-kinetics receptor split (fast `2.0 ms` / slow `8.5 ms` `Ca2+`-permeable `nAChR`, decoupled `1.6 ms` `Ort` vs `7.5 ms` `Rdl` `GABA_A`, and `12 ms` `GluClα`), and an expanded `ShakB` gap-junction atlas (`49,448 / 140 / 7` pairs; synthetic `1,296` VNC leg MN pairs removed in `v1.5.1`).
- **3D Spatial Neuromodulation (`SpatialNeuromodulatorGrid`)**: `3,424`-voxel packed Brain+VNC anisotropic reaction-diffusion & transporter uptake solver (`DA`/`5-HT`/`OA`/`NO` + `TA` bioamine co-modulation & optional 32-neuropeptide 3D field, gated live by ensheathing-glia `EG` inter-neuropil barriers; `~0.15 ms/step` CUDA, `~3.6 MB` VRAM, `enable_spatial_neuromod=True`).
- **Developmental Individuality (`individual_seed`)**: Deterministic stochastic `KC` calyx claw wiring, persistent CX/LAL/DN locomotor turn handedness, `DCN` (`LC14`) visual-fixation scatter, homeostatically co-varying ion-channel/synaptic CV, and exact `108 B` pickle-free cross-seed `.npz` checkpointing.
- **Complete Sexual Dimorphism (`sex="male" | "female"`)**: Female `fru`/`dsx` circuit overlay featuring `aSP-g` inverted `cVA` valence, `35 ms` courtship song → `vpoDN` vaginal-plate opening, seminal `SP → SPR → SAG → DNp13` post-mating rejection switch, `oviIN ⊣ oviDN` oviposition gating, `pC1d/e ↔ aIPg` female headbutt/shove aggression, and uniform *D. melanogaster* optics (`enable_male_love_spot=False` by default in `v1.5.1`).
- **Closed-Loop 3D Ethology Arena & Two-Fly Social Dyad (`FlyArena3D`, `TwoFlyDyad`)**: Vectorized `<1.2 ms` 4-channel RGB+UV panoramic raycaster + 3-ocelli dorsal cones, 3D turbulent odor plumes, Bennet-Clark `1/r³` near-field stereo wing song bioacoustics, looming predators, and live Male–Female courtship vs Male–Male territorial aggression dyads ([`examples/06_two_fly_courtship_dyad.py`](examples/06_two_fly_courtship_dyad.py)).
- **8-Branch SWC Dendrites, `Para` Isoforms & Biophysical Sensory Realism**: `2,998/2,998` real MaleCNS SWC skeletons (`4P+4D` / `2P+6D` closed-form Hines–Schur elimination, on-path shunting, branch-local `Ca2+` plateaus, 5 `Para` splice isoforms, `25 µs` HH parity in `1.11 GB` peak VRAM); anisotropic compound-eye PSF (`5.2°`/`3.9°`, optional `enable_male_love_spot`), `Dm9` von Kries color constancy + dorsal UV/Green 4th CX skylight cue, Hopf `35 ms` IPI stereo audition, `53`-glomerulus `DoOR 2.0` turbulent plumes, and Stull wet-bulb hygrosensation.
- **Higher-Order Whole-Organism Physiology, Circuits & Biomechanics**: `~6 Hz` `SEZ` cibarial pumping CPG; `DN–DN` lateral coordination (`Foxglove`/`Bluebell → BDN2`) & `AN` behavioral-state broadcasts; context-dependent `GF`/`LC6`/`DNp09` defensive choice; 15-comp MB + LH convergence & 4-cue CX fusion; gut–brain enteroendocrine macronutrient axis (`DH31`/`Tk`/`AstC`/`Hugin-RG`); `Toll`/`IMD` innate immunity & `Nemuri` sickness sleep; adult `JH`/`20E` endocrinology; reversible chill-coma `[K+]_h` CCRT & `Hsp70` `CTmax` priming; emergent `0.7–1.1 Hz` `ER5` slow-wave sleep with `TuBu → ExR1` light suppression & `SHY`; Hill force–length/velocity (`f_L · f_V`) leg muscles, `20 kHz` LEV + Weis-Fogh clap-and-fling lift, 3-axis 44-`Neck_MN` gaze stabilization, and 13-`aMN` active antennae.
- **Wet-Lab Perturbation, Validation & Zero-Drift Checkpointing**: 3-state opsin photocycle (`C → O → D → C`) + Inagaki cuticle optics & heating, **Virtual Pharmacology API** (`fly.apply_drug` / `fly.washout`), historical **`v1.5.0` `24 / 24`** wet-lab scorecard vs honest zero-bypass **`v1.5.1` `12 / 24`** re-audit ([`docs/VALIDATION.md`](docs/VALIDATION.md)), and exact `0.0`-drift pickle-free `schema_version = 2` `.npz` checkpoints with Win32-safe CUDA acceleration.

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

### Individualized Female, 3D Spatial Neuromodulation & Two-Fly Social Dyad

```python
from flynet import FlyNet, FlyArena3D, TwoFlyDyad

male = FlyNet(preset="lite_6k", body="dn_direct", sex="male", individual_seed=11, enable_spatial_neuromod=True)
female = FlyNet(preset="lite_6k", body="dn_direct", sex="female", individual_seed=29, enable_spatial_neuromod=True)
arena = FlyArena3D()
dyad = TwoFlyDyad(male, female, arena=arena)
step = dyad.step(step_ms=5)
print(f"dist={step.distance_mm:.2f} mm  song={step.acoustic_db_at_b:.1f} dB  receptivity={step.female_receptivity:.3f}")
```

---

## 3 Connectome Presets (`SCHEMA v5`)

Scale seamlessly from rapid laptop prototyping to the entire single-animal `MaleCNS v1.0` nervous system:

| Preset | Traced Neurons | `w_tri` CSR Edges | Optic Lobe & Circuit Coverage | Hardware Target | Best For |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **`full_malecns`** | **164,587** | **6,901,264** *(+64,804 `Ort`)* | Native EM (`4,109` R1–R8 → `93,493` EM optic-lobe cells + `2,998` SWC 8-branch dendrites) | CUDA GPU (≥4 GB VRAM; `~1.11 GB` peak VRAM) | Publication-grade whole-CNS physiology, optogenetics, pharmacology, retinal-to-motor studies |
| **`fast_75k`** *(default)* | **71,111** | **4,054,053** | Biophysical anisotropic retina (`enable_male_love_spot=False` default, 2-row DRA) → native `9,129` EM VPNs + full brain & VNC (`H1`/`l-LNv`/`HBeyelet` rescued) | Entry-level GPU or desktop CPU | Closed-loop RL, VR arenas, rapid multi-episode conditioning |
| **`lite_6k`** | **13,500** | **459,051** | Complete canonical subcircuit retaining all `2,635` intact MaleCNS ORNs, visual `LC`/`MeTu`/`TuBu` + calyx/LVIN, `ER1–6`, `LHON`, `aPN1`/`vPN1`, 15-comp MB/FBN, CX/FC2, and 15-lineage VNC CPG circuits | Any laptop CPU (~120+ sim-Hz) | Unit tests, starter examples, interactive game adapters & two-fly dyads in seconds |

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
    bristle_touch={"notum_L": 0.0},       # 10-site bilateral somatotopic bristle deflection -> aimed T1/T2/T3 scratch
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
- **[In Vivo Wet-Lab Validation Scorecard (`docs/VALIDATION.md`)](docs/VALIDATION.md)** — Quantitative `v1.5.0` historical baseline (`24 / 24`) alongside honest zero-bypass **`v1.5.1`** re-audit (`12 / 24`, plus independent wet-lab predictions & Phase 1–4 validation) comparing `FlyNet` against published *Drosophila* physiology, connectomics, somatotopic bristles/Campaniform load feedback/grooming hierarchy, CX `PFL2`/`PFL3` goal steering & sucrose homing, `LPi`/`LC11`/binocular flow/saccade efference copy, MB `MVP2`/FBN `RPE`/metabolic LTM–ARM triage, spatial neuromodulation, developmental individuality, sexual dimorphism, immunity, endocrinology, optogenetics, pharmacology, sleep, circadian, and unsteady flight measurements.
- **[Architecture Deep Dive (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Single-specimen `MaleCNS v1.0` `SCHEMA v5` anatomy, 5-kinetics receptors & `O(N)` quantal release, 8-branch SWC Hines–Schur dendrites & `Para` isoforms, 4-layer `LPi` `GluClα` opponency & `LC11`/saccade efference copy, MB `MVP2` conflict gating / `FBN` `RPE` / starvation LTM–ARM triage, CX `PFL2`/`PFL3` steering & `PFNd/v → hDeltaB` sucrose homing, purified leg CS / 10-site bristles / 5-zone Seeds grooming, `3,424`-voxel 3D spatial neuromodulation, developmental individuality, complete sexual dimorphism, `FlyArena3D` & `TwoFlyDyad`, and `schema_version = 2` checkpointing.
- **[Adapters & Cookbook (`docs/ADAPTERS_GUIDE.md`)](docs/ADAPTERS_GUIDE.md)** — How to wire `FlyNet` to 2D arcade games, 3D first-person steering, audio/timing tasks, robotic sensors, `Gymnasium` via `FlyGymAdapter`, native `FlyArena3D` / `TwoFlyDyad` worlds, `bristle_touch`, `enable_cs_feedback`, automatic sucrose path-integration homing (`pi_food_memory` / `pi_homing_active`), sexual dimorphism, individuality, 3D spatial neuromodulation, and physiological/optogenetic interventions.

### Runnable Examples

All 6 examples default to `--preset lite_6k` so they run in seconds on any CPU, and accept `--preset fast_75k` or `--preset full_malecns` to scale up:

| Example | What It Demonstrates | Run Command |
| :--- | :--- | :--- |
| [`examples/01_quickstart_5_lines.py`](examples/01_quickstart_5_lines.py) | Minimal multi-sensory step & neural telemetry printout | `python examples/01_quickstart_5_lines.py` |
| [`examples/02_vr_treadmill_steering.py`](examples/02_vr_treadmill_steering.py) | Moving visual bar in a `240°` panorama → `mujoco_treadmill` tracking & `EPG` heading | `python examples/02_vr_treadmill_steering.py` |
| [`examples/03_odor_sugar_tmaze_rl.py`](examples/03_odor_sugar_tmaze_rl.py) | Associative olfactory T-maze (`sugar` vs `bitter`), `fly.rest()` consolidation & naive vs trained `MBON` valence | `python examples/03_odor_sugar_tmaze_rl.py` |
| [`examples/04_courtship_song_audio.py`](examples/04_courtship_song_audio.py) | Stereo `167 Hz` / `35 ms` IPI pulse song → Hopf arista → `JO-A/B` → `aPN1/pC1/pIP10` wing extension & turning | `python examples/04_courtship_song_audio.py` |
| [`examples/05_custom_game_adapter.py`](examples/05_custom_game_adapter.py) | Complete playable mini-game ("Fly Dodger & Nectar Chaser") using `register_output_channel` and `FlyGymAdapter` | `python examples/05_custom_game_adapter.py` |
| [`examples/06_two_fly_courtship_dyad.py`](examples/06_two_fly_courtship_dyad.py) | Closed-loop two-fly Male–Female courtship vs Male–Male aggression dyads in `FlyArena3D` (`1/r³` stereo song, `cVA`/`7,11-HD`/`7-T`) | `python examples/06_two_fly_courtship_dyad.py` |

---

## Scientific Foundation & Citations

`FlyNet` stands on decades of open *Drosophila* connectomics, transcriptomics, physiology, and neuromechanics research:

| Component | Key Source |
| :--- | :--- |
| **Single-Specimen Whole-CNS Connectome (`164,587` neurons)** | Berg, S. et al. / Janelia FlyEM & Cambridge, *MaleCNS v1.0* (`male-cns:v1.0`) — complete intact adult male brain, optic lobes, neck connective, and VNC. |
| **Cell-Type Channel Kinetics & Ion-Channel Families** | Li, H. et al., *Fly Cell Atlas: A single-nucleus transcriptomic atlas of the adult fruit fly*, **Science** 375, eabk2432 (2022); Davis et al., **eLife** 9, e50901 (2020). |
| **Dense-Core Vesicle (DCV) Neuropeptide Mapping** | *BANC* (Brain And Nerve Cord connectome & neuropeptide atlas; Bates, A. S. et al., 2024–2025); Nässel & Zandawala, **Prog. Neurobiol.** (2019). |
| **Descending, Mechanosensory & Grooming Circuits** | Stürner, T. et al., **Nature** (2025); Dallmann et al., **Proc. R. Soc. B** (2017) / **Nature** (2025); Seeds et al., **eLife** (2014); Vandervorst & Ghysen, **Nature** (1980); Corfas & Dudai, **J. Neurosci.** (1989). |
| **Optic-Lobe Opponency, `LC11` & Saccade Efference Copy** | Mauss et al., **Cell** (2015); Ammer et al., **Nat. Neurosci.** (2023); Keleş & Frye, **Curr. Biol.** (2017); Kim, Fitzgerald & Maimon, **Nat. Neurosci.** (2015) / **Cell** (2017). |
| **Mushroom Body Learning, Conflict Gating & Triage** | Handler, A. et al., **Cell** 178, 60–75 (2019); Felsenberg, J. et al., **Nature** (2017) / **Cell** (2018); Eschbach et al., **Nat. Neurosci.** (2020); Perisse et al., **Neuron** (2016); Plaçais & Preat, **Science** (2013); Chouhan et al., **Nature** (2021). |
| **Central Complex Compass, Goal Steering & Homing** | Hulse, B. K. et al., **eLife** (2021); Lyu, Abbott & Maimon, **Nature** (2022); Mussells Pires, Abbott & Maimon, **Nature** (2024); Westeinde et al., **Nature** (2024); Kim & Dickinson, **Curr. Biol.** (2017); Behbahani et al., **Curr. Biol.** (2021). |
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
