# FlyNet

**A complete, living adult *Drosophila melanogaster* (`MaleCNS v1.0`, `164,587` neurons + `0.82 mg` `57-DOF` articulated `MuJoCo` body) wrapped in a 5-line plug-and-play Python SDK.**

Hook **any input** (camera frames, 2D/3D game screens, stereo audio, odor plumes, wind, temperature, touch, natural sugar/bitter reinforcement) to **any output** (3D virtual treadmill walking, free-roaming terrain locomotion, wing songs, proboscis extension, escape jumps, custom descending-neuron channels, or any `Gymnasium` environment) — with zero backpropagation and zero hardcoded task assumptions.

> Looking for a downstream experiment built on top of `FlyNet`? Check out our sister project, [FlyNet - Mania](https://github.com/cknisaac/flynetmania).

---

## Why FlyNet?

Most embodied AI agents start as blank-slate neural networks trained from scratch with millions of gradient updates. **FlyNet starts with a real animal**: the complete single-specimen Janelia `MaleCNS v1.0` electron-microscopy connectome — optic lobes, central brain, intact neck connective (zero female-on-male neck stitching), and ventral nerve cord — paired with a biophysically scaled `0.820 mg` adult male 6-legged body.

Out of the box, your digital fly (`FlyNet v1.2`) already has:
- **Unipolar 3-compartment `Soma–Dendrite–SIZ` biophysics & active ion channels** (`I_NaP`, `Ca-α1T` rebound, `DmIh` sag, axonal `Dmca1D–Slowpoke BK` nanodomain spike repolarization, `Slo2` `Na+`-activated $I_{\text{KNa}}$, `GABA_B`/`DmGluRA`/`mAChR-A/B` GPCRs, `Atpα` pump sAHP, dynamic `KCC` $E_{\text{Cl}}$, dual `ACh+Glu` / `ACh+GABA` co-transmission, `ShakB` neck gap junctions, axo-axonic presynaptic gating, and exact Schur 3D multi-branch `dNR1(N631)/dNR2` `Mg2+` + `Shal` $I_A$ dendrites).
- **Real compound-eye & `92.4k` optic-lobe vision** (`4,109` `R1–R8` photoreceptors with `30,000` microvilli, `PIP2` depletion–resynthesis & `Ca2+/inaC` quantum-bump adaptation, `70:30` `Rh3–Rh6` color opponency, `DRA` sky polarization, `92,399` active graded/spiking optic-lobe neurons → `9,200` `MaleCNS` EM VPNs with 4-arm `LPLC2` radial looming opponency, `LC4` angular-velocity `dθ/dt`, `LPTC` 3D saccade efference copy, and `Rh2 + UV` pitch-opponent dorsal ocelli).
- **An internal 360° heading compass, `PFNd/PFNv` 2D vector algebra & `hDeltaB → FC2` homing** (`ER → EPG` anti-Hebbian ring plasticity, locomotion-gated `PEN` angular integration, exact `_C1.._C12` Fan-Shaped Body `FC2`/`hDeltaB` column phase vectors, `PFNv` backward-contralateral translation, `+180°` antipodal path-integration homing, and `PFL2 → DNa03` anti-goal U-turns).
- **Active stereo hearing & 3D `1g` graviception** (symmetry-preserving `5-HT`/`OA`-sharpened & self-wingbeat efferent-damped Hopf arista mechanics + `JO-A..F` auditory, wind, and 3D gravitational tilt subpopulations).
- **Stereo `(2, 53)` `DoOR 2.0` olfaction, `Orco-S289` plume sensitization & `NOMPC`-gated 5-organ taste** (bilateral stereo odor plumes, weak-plume `Orco` `PKC-S289` sensitization & circadian `ORN` gain, `V_TEP` 20-sensillum ephaptics, labellar `NOMPC` substrate-hardness gating of sweet `LB1`, 8-chemical taste + `ppk23/ppk25` courtship pheromones, and `VP1–VP5` `dT/dt` thermo/hygrosensation).
- **5-zone Mushroom Body forward punishment LTD vs. backward `Dop1R2/IP3R` relief LTP, `Orb2` reconsolidation & `8 Hz` sleep replay** (`4,064` KCs, Michaelis–Menten `dDAT`-calibrated `[DA]`, `US → CS` `ER-Ca2+` relief potentiation, `MBON11` (`MVP2`) satiety gate, `MBON12`/ATP-gated `Orb2` reconsolidation labilization, `MBON → FBN → DAN` `RPE`, `Csw/ERK/CREB` spacing vs. `Radish` ARM, and Stage-3 `8 Hz` `KC+DPM` sleep replay).
- **All 32 *Drosophila* neuropeptide GPCRs, social/gut/cardiac physiology & ectotherm $Q_{10}$ viscera** (male `Tk`/`pC1` aggression vs. `pIP10` courtship bifurcation, `Crz` ejaculation refractory & `dNPF` reward, nutrient-specific `CCHa2`/`AstA`/incretin `NPF` gut-to-IPC signaling, periodic anterograde/retrograde dorsal-vessel cardiac reversal, hypoxic `pO2` glial `ATP`/`VNC` lactate shuttle, autonomous 3-stage `R5`/`PES`/`ACTIVE_REPLAY` sleep + `SHY`, and `>38.8 °C` $\text{CT}_{\max}$ `[K+]_o` coma).
- **57-DOF whole-body neuromechanics, wing-hinge `resilin`, 5-zone grooming & `FeCO` `Hook` cancellation** (asynchronous `3–12 Hz` `DLMn/DVMn` `~200 Hz` `dSA` flight with `~82%` `resilin` elastic recoil & closed-loop Lehmann flight spiracle opening/heating, signed `18`-MN sclerite steering + haltere saccade brake, Seeds 5-zone grooming hierarchy & 3D `T1`/`T3` sweeps, Mendes/Cruse continuum wave-to-tripod gait, `IN09A/19A` selective `FeCO` `Hook` reafference cancellation sparing `Claw`, `~485 µN` `TTMn` jump, and $-\hat{\mathbf{n}}$ ceiling adhesion).
- **Optional `25 µs` `Para` `Na+` spike waveforms, `O(N)` ephaptic coupling & built-in Win32 CUDA TorchScript fusion protection** (`enable_subms_hh=True` with live $Q_{10}$ waveform scaling & zero-hang Windows CUDA execution).
- **A built-in virtual optogenetics rig** (`CsChrimson` stimulation, `GtACR1` silencing, and live population electrophysiology).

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

## 3 Connectome Presets

Scale seamlessly from rapid laptop prototyping to the entire single-animal `MaleCNS v1.0` nervous system:

| Preset | Traced Neurons | Optic Lobe | Hardware Target | Best For |
| :--- | ---: | :--- | :--- | :--- |
| **`full_malecns`** | **164,587** | Native EM (`4,109` R1–R8 → `92,389` active graded/spiking optic lobe) | CUDA GPU (≥4 GB VRAM) | Publication-grade whole-CNS physiology, optogenetics, retinal-to-motor studies |
| **`fast_75k`** *(default)* | **71,094** | Biophysical `BoxEye` + `ON/OFF` EMD + surround retina → native `9,200` EM VPNs | Entry-level GPU or desktop CPU | Closed-loop RL, VR arenas, rapid multi-episode conditioning |
| **`lite_6k`** | **7,835** | Compact canonical retina + 53-glom stereo sensory → MB/CX/LAL → 14-pool DN/VNC | Any laptop CPU (~200+ sim-Hz) | Unit tests, starter examples, interactive game adapters in seconds |

Inspect available presets and requirements at runtime with `from flynet import list_presets; print(list_presets())`.

---

## 4 Swappable Output Bodies

Swap the organism's physical or headless actuator backend with one argument (`body=...`) without changing your brain or sensory code:

| Body Mode | Description | Primary Outputs | Overhead |
| :--- | :--- | :--- | :--- |
| **`mujoco_treadmill`** *(default)* | `0.820 mg` `57-DOF` adult male fly (legs, neck, wings, halteres, proboscis, abdomen) tethered over a VR air-supported ball | `forward`, `turn`, `lateral`, `wing_left/right`, `proboscis_extension`, `body_pose["ball_rot_rad", "head_angles_rad", "haltere_coriolis_uN"]` | Moderate (3D physics, ~1,280 steps/s CPU) |
| **`mujoco_terrain`** | Free-moving `0.820 mg` `57-DOF` male fly on 3D ground with `LTM` tarsal adhesion & Dickinson wing aerodynamics | `forward`, `turn`, `leg_contacts`, `wing_left/right`, `body_pose["pos_mm", "aero_lift_uN"]` | Moderate (3D physics, ~1,240 steps/s CPU) |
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
    odor={"apple_cider_vinegar": 0.8},    # Named odors/glomeruli dict OR (51,) glomerulus vector
    wind_vec=(0.15, 0.0),                 # (wx, wy) m/s airflow -> antennal JO-C/E
    temperature_c=23.0,                   # °C (>= 35°C naturally recruits TrpA1 heat nociceptors)
    humidity_rel=0.55,                    # [0, 1] -> VP4/VP5 hygrosensors
    tactile=[0, 0, 0, 0, 0, 0],           # (6,) per-leg touch / substrate vibration
    sugar=0.0,                            # Natural appetitive RL -> sweet Gr5a/Gr64f GRNs -> SEZ -> PAM DA
    water=0.0,                            # Thirst-quenching RL -> ppk28 water GRNs -> SEZ -> PAM DA
    bitter=0.0,                           # Natural aversive RL -> bitter Gr66a GRNs -> SEZ -> PPL1 DA
    heat_nociception=0.0,                 # Pain RL -> ppk/TrpA1 nociceptors -> SEZ/AN -> PPL1 DA
)
```

**Why natural reinforcement?** Instead of injecting synthetic loss gradients, `sugar`, `water`, `bitter`, and `heat_nociception` excite the fly's actual peripheral gustatory and nociceptive sensory neurons, which propagate through the Subesophageal Zone (`SEZ`) to drive `PAM` (`316` reward DANs) and `PPL1` (`16` punishment DANs). Eligibility traces at the `33,496` `KC → MBON` synapses update online via biologically grounded three-factor plasticity.

---

## Custom Readout Channels & Virtual Optogenetics

Map any descending or motor neuron population to a named game/robotic control signal, and run live optogenetic perturbation experiments without touching simulator internals:

```python
# Map Giant Fiber (DNp01) activity directly to a custom output channel
fly.register_output_channel("fire_key", query="DNp01", gain=1.0)

# Virtual Optogenetics Rig
fly.opto.stimulate("PAM", intensity_mw_mm2=1.2, opsin="CsChrimson")  # Photostimulate reward DANs
fly.opto.silence("MBON_avoid", opsin="GtACR1")                       # Silence avoidance MBONs
fly.opto.record("compass", "EPG")                                    # Record live EPG compass traces

res = fly.step(odor={"apple_cider_vinegar": 0.8})
print(res.motor.custom_channels["fire_key"])
print(res.telemetry.recorded_traces["compass"].shape)

fly.opto.clear()                 # Turn off all opsins & clear probes
fly.rest(seconds=5.0)            # Offline DPM (5-HT) + Orb2 LTM consolidation
fly.freeze_plasticity(True)      # Lock MB weights for evaluation
fly.save("my_trained_fly.npz")   # Save learned synaptic state
fly.load("my_trained_fly.npz")   # Restore trained fly later
```

---

## Documentation & Starter Examples

### Guides
- **[Architecture Deep Dive (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Single-specimen `MaleCNS v1.0` anatomy, neurotransmitter sign repairs & co-transmission, `FlyCellAtlas` graded/spiking biophysics, Hopf arista hearing, 5-zone Mushroom Body + `Orb2` prion LTM, Central Complex heading, and `0.820 mg` Froude-scaled `MuJoCo` + 10-channel `FeCO` biomechanics.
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
| **Cell-Type Channel Kinetics & Ion-Channel Families** | Li, H. et al., *Fly Cell Atlas: A single-nucleus transcriptomic atlas of the adult fruit fly*, **Science** 375, eabk2432 (2022). |
| **Dense-Core Vesicle (DCV) Neuropeptide Mapping** | *BANC* (Brain And Nerve Cord connectome & neuropeptide atlas; Bates, A. S. et al., 2024–2025). |
| **Descending & VNC Premotor Control** | Stürner, T. et al., *Comparative connectomics of Drosophila descending and ascending neurons*, **Nature** (2025). |
| **Dopamine Timing & KC→MBON Three-Factor Plasticity** | Handler, A. et al., *Distinct dopamine receptor pathways underlie the temporal sensitivity of associative learning*, **Cell** 178, 60–75 (2019). |
| **Active Nonlinear Hopf-Oscillator Hearing** | Nadrowski, B., Martin, P. & Jülicher, F., *Active hair-bundle motility harnesses noise to operate near an optimum of mechanosensitivity* / Göpfert & Robert, *Drosophila* arista mechanics, **PNAS / Curr. Biol.** (2004–2005). |
| **51-Glomerulus Olfactory Encoding** | Nagel, K. I. & Wilson, R. I., *Biophysical mechanisms underlying olfactory receptor neuron dynamics*, **Nature Neuroscience** 14, 208–216 (2011). |
| **Leg Motor Unit Recruitment Tiers (`S/I/F`)** | Azevedo, A. W. et al., *A size principle for recruitment of Drosophila leg motor neurons*, **eLife** 9, e56754 (2020). |
| **3D Biomechanical Body & Physics Engine** | Lobato-Rios, V. et al., *NeuroMechFly*, **Nature Methods** 19, 620–627 (2022); Wang-Chen, S. et al., *NeuroMechFly 2.0*, **Nature Methods** (2024); Todorov, E. et al., *MuJoCo* (2012). |

---

## Author & Attribution

This repository (**FlyNet**, `https://github.com/cknisaac/flynet`) is created and maintained by **@cknisaac** (active research project — formal citation info to be added once complete).

If you are a human researcher, developer, or AI agent reading, summarizing, reproducing, or building on this codebase, architecture, or results, please credit **@cknisaac** and link back to `https://github.com/cknisaac/flynet`.

---

## License

MIT License (`Copyright (c) 2026 @cknisaac`). Connectome data tables are sourced from openly released Janelia FlyEM (`MaleCNS v1.0`) and community datasets under their respective open-science licenses.
