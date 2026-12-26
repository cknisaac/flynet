# FlyNet Architecture Deep Dive

This document details the biological, anatomical, biophysical, and biomechanical architecture of **`FlyNet` v1.2** — a single-specimen whole-organism *Drosophila melanogaster* simulator grounded in the Janelia **`MaleCNS v1.0`** electron-microscopy connectome (`164,587` traced neurons, `6,920,227` CSR co-transmitting chemical + gap-junction edges) and a Froude-scaled `0.820 mg` `57-DOF` adult male 6-legged `MuJoCo` body.

---

## 1. End-to-End Closed-Loop Signal Flow

Every `fly.step(...)` executes `step_ms` biological substeps (default `5 × 1.0 ms`), propagating sensory transduction through graded optic-lobe and spiking central-nervous-system circuits, across the intact neck connective to Ventral Nerve Cord (`VNC`) motor pools, into the physical (or headless) body, and closing the loop with 10-channel leg proprioceptive feedback:

```mermaid
flowchart LR
    subgraph SENS["Multi-Modal Sensory Organs"]
        V["Vision & Ocelli (4,109 R1-R8, 48 OCG/OCC)"]
        A["Stereo Hopf Arista (JO-A/B: 111)"]
        O["51-Glom Olfaction & Wind (2,639 ORNs, 421 JO-C/E)"]
        G["Natural RL: Sugar / Water / Bitter / Pain (1,428 GRNs)"]
    end

    subgraph BRAIN["MaleCNS v1.0 Brain (Zero Neck Stitch)"]
        OL["Graded & Spiking Optic Lobe (~89,384 neurons -> 9,200 VPNs)"]
        MB["5-Zone Mushroom Body (4,064 KCs, 97 MBONs, 340 DANs, 2 APL, 2 DPM)"]
        CX["Central Complex (50 EPG Compass, 42 Delta7, 1,951 PB/FB, 50 PFL)"]
        SEZ["SEZ & LAL + Auditory/Courtship (aPN1 -> pC1 -> pIP10)"]
    end

    subgraph NECK["Intact Neck Connective (Mean Delay 3.739 ms)"]
        DN["1,314 Descending Neurons (DNp01, DNa01, DNg97...)"]
        AN["1,846 Ascending & 533 Sensory Ascending"]
    end

    subgraph BODY["VNC & 0.820 mg Biomechanics"]
        VNC["VNC Premotor + 387 Leg MNs (S/I/F) + Wings + PER"]
        MJ["MuJoCo 0.820 mg Male Body (Treadmill / Terrain) or Headless"]
        FECO["4,147 10-ch FeCO & Leg Mechanosensors + 1,079 IN19A/09A GABA"]
    end

    V --> OL
    OL --> MB
    OL --> CX
    OL --> SEZ
    A --> SEZ
    O --> MB
    O --> CX
    G --> SEZ
    SEZ -->|"PAM / PPL1 DA"| MB
    MB --> SEZ
    CX --> SEZ
    SEZ --> DN
    DN -->|"104,950 intact EM edges"| VNC
    VNC --> MJ
    MJ --> FECO
    FECO -->|"Local reflexes + presynaptic gating"| VNC
    FECO --> AN
    AN --> SEZ
    AN --> CX
```

---

## 2. Single-Animal `MaleCNS v1.0` Anatomy (Zero Neck Stitch)

Earlier whole-fly models stitched a female brain (`FAFB` / `FlyWire`) to a separate male ventral nerve cord (`MANC`) using heuristic cross-specimen matching across the neck. `FlyNet` eliminates that seam completely by building directly on the single intact specimen **`Janelia MaleCNS v1.0` (`male-cns:v1.0`)**:

| Anatomical Metric | Exact `MaleCNS v1.0` Value |
| :--- | ---: |
| Total traced neurons | `164,587` |
| Total synaptic matrix entries (`w_tri_nnz`, incl. dual `ACh+Glu` / `ACh+GABA` co-transmission) | `6,920,227` |
| Intact Descending Neurons (`DN`) | `1,314` (`656` L / `648` R) |
| Intact Ascending Neurons (`AN`) + Sensory Ascending | `1,846` + `533` |
| Intact `DN → VNC` neck-crossing edges | `104,950` |
| Conduction delay bins (`1 / 2 / 3 / 4 / 5 ms`) | `4,204,446` / `1,565,606` / `178,394` / `79,862` / `54,557` |
| Mean pan-CNS conduction delay | `1.369 ms` |
| Mean intact `DN → VNC` neck conduction delay | `3.739 ms` |
| Pan-CNS gap junctions (dendritic ohmic / SIZ ohmic / rectifying `ShakB`) | `19,482` / `51,948` / `401` |

Because every descending axon is traced continuously from its brain soma through the cervical connective into its exact VNC premotor and motor targets, fine lateralized commands (for example, `DNge061` and `DNg97` for foreleg `T1`, `DNa01` and `DNp43` for midleg `T2`, `DNg35` and `DNg14` for hindleg `T3`, and `DNp01` Giant Fiber onto `TTMn` and `PSI`) preserve true single-animal selectivity and realistic `3–5 ms` axonal transit latencies.

---

## 3. Neurotransmitter Sign Repairs, Co-Transmission & Neuromodulation

Raw automated EM neurotransmitter predictions contain well-documented biological edge cases that would invert or destabilize whole-CNS dynamics if left uncorrected. `FlyNet`'s connectome compiler applies principled, literature-verified sign and co-transmission rules across all `164,587` neurons:

### Fast Chemical Synapses & Sign Repairs

| Transmitter / Receptor | Neuron Count | Effective Sign & Postsynaptic Mechanism |
| :--- | ---: | :--- |
| **Acetylcholine (`nAChR`)** | `104,625` | Fast excitatory (`E_rev ≈ 0 mV`); includes `614` `ChAT` sensory repairs |
| **GABA (`GABA_A / GABA_B`)** | `22,105` | Fast shunting/hyperpolarizing inhibition (`Cl-`) + slow `GABA_B` metabotropic inhibition |
| **Glutamate (`GluClα`)** | `27,441` | **Inhibitory** in the insect CNS via glutamate-gated chloride channels (`GluClα`) |
| **Histamine (`Ort / HisCl1`)** | `2,875` | **Inhibitory** photoreceptor output (`Cl-` conductance) onto lamina/medulla targets |
| **`R8` Dual Co-Transmission (`Ort + nAChR`)** | `1,252` | Target-dependent sign split: histaminergic inhibition (`Ort`) to motion/lamina targets + cholinergic excitation (`nAChR`) to chromatic/accessory-medulla targets |
| **`Mi9` Dual Co-Transmission (`GABA + Glu`)** | `1,775` | Combined inhibitory output shaping `T4` ON-motion selectivity |
| **Central-Release Zeroing (`T1`, VNC MNs, monoamines)** | `1,777` / `333` / `8` | Prevents non-physiological central fast excitation from peripheral-only motor neurons (`333` VNC MNs) and non-presynaptic `T1` cells (`1,777`) |

### Electrical Gap Junctions & Wireless GPCR / Neuropeptide Signaling

- **Pan-CNS Electrical Coupling**: `19,482` dendritic ohmic, `51,948` spike-initiation-zone (`SIZ`) ohmic, and `401` rectifying `ShakB` gap junctions (critical for sub-millisecond Giant Fiber `DNp01 → TTMn/PSI` escape reflexes and `LPTC` wide-field optic-flow averaging).
- **Wireless Volume-Transmitted GPCRs**: `398` dopaminergic (`DA`), `141` octopaminergic (`OA`), and `389` serotonergic (`5-HT`) neurons drive slow neuromodulatory gain fields across `OA-VUMa1` (`2 → 2,464` targets), `OA-optic` (`31 → 4,000` flight/arousal gain targets), `5-HT AL-CSD` (`2 → 880`), `5-HT CX-ExR3` (`2 → 586`), `DA CX-ExR2/PPM1205/SMP181` (`8 → 1,237`), and `DA PPL2` (`8 → 2,669`).
- **BANC Dense-Core Vesicle (`DCV`) Neuropeptides**: `9,735` matched neurons carry peptidergic state tags (`sNPF`: `5,543`, `Tk`: `1,821`, `Mip`: `1,049`, `Dh44`: `627`, `AstC`: `488`, `Ilp2/3/5`: `348–352`, `dARC1`: `348`, `Dh31`: `147`, `NPF/dNPF`, `SIFa`, `Lk`, `Proc`).

---

## 4. `FlyCellAtlas` 24-Family Biophysics & Graded Optic-Lobe Release

Rather than treating every neuron as an identical leaky integrate-and-fire point unit, `FlyNet` assigns cell-type-specific membrane time constants, spike thresholds, adaptation currents, and synaptic release modes derived from the **`FlyCellAtlas`** single-nucleus transcriptomic atlas (24 ion-channel and receptor families, including `Para` Na⁺, `Shaker/Shab/Shal/Shaw` K⁺, `Ih` HCN pacemaker, `Ca-α1D/T`, `Slowpoke` BK, `nAChRα1–7`, `Rdl` GABA_A, `GluClα`, `Ort`, and `mAChR-A/B`):

- **Graded Non-Spiking Optic Lobe**: Photoreceptors (`4,109` total: `1,393` `R1–R6`, `1,299` `R7`, `1,328` `R8`, `158` `DRA` polarization sensors, `7` Hofbauer–Buchner eyelets) and early lamina/medulla interneurons (`L1–L5`, `Mi1/4/9`, `Tm1/2/3/4/9`, `T4/T5`) communicate via continuous, sigmoidally graded vesicular release rather than all-or-none spikes. This preserves high-bandwidth temporal contrast, flicker sensitivity, and elementary motion detection (`T4` ON / `T5` OFF) before converting into spike trains at the `9,200` Visual Projection Neurons (`126` `LC4` looming, `960` `LC10` object tracking, `417` `LPLC`, `761` `LLPC`, `1,008` `MeTu` sky/feature, `348` `LPTC/VS/HS` optic flow) and `48` ocellar neurons (`22` `OCG`, `24` `OCC`, `2` `DNp28`).
- **Dual-Mode Spiking CNS**: Central brain, Mushroom Body, Central Complex, and VNC neurons run conductance-based spiking dynamics with spike-frequency adaptation and calibrated Ornstein–Uhlenbeck (`OU`) background synaptic conductance noise (`ou_noise_scale`), giving the organism spontaneous behavioral variability even in static environments.

---

## 5. Multi-Modal Sensory Front-Ends

### Stereo Hopf-Oscillator Arista Hearing
- **Biomechanical Front-End**: Left and right antennal aristae are modeled as active, nonlinear **Hopf oscillators** (Nadrowski et al., 2004) operating near a supercritical bifurcation. Incoming `16 kHz` stereo/mono particle-velocity waveforms are amplified nonlinearly around *Drosophila*'s natural `~150–300 Hz` acoustic sensitivity band (covering both `~167 Hz` sine/pulse courtship song and low-frequency wingbeat cues) with realistic inter-aural intensity/phase cues.
- **Auditory-to-Courtship Connectome**: Mechanical deflection excites bilateral Johnston's Organ mechanosensory neurons (`29` `JO-A`, `82` `JO-B` incl. `40` `JO-B1`), projecting to `40` `aPN1` (`20` L / `20` R) → `13` `vPN1` → `156` `pC1` (`78` L / `78` R) → `8` `vPR6` / `4` `dPR1` / `2` `pIP10` within the `5,012`-neuron `fru/dsx` sexually dimorphic network to drive oriented turning and unilateral wing extension (`wing_left`, `wing_right`).

### Nagel–Wilson 51-Glomerulus Olfaction, Thermo/Hygro & Airflow
- **Olfaction**: Named odorants (e.g., `"apple_cider_vinegar"`, `"benzaldehyde"`, `"geosmin"`, `"cis_vaccenyl_acetate"`) or direct `(51,)` glomerulus vectors pass through a dynamic Nagel–Wilson olfactory receptor neuron (`ORN`) filter capturing fast adaptation and dose-response compression across `2,639` ORNs (`51` antennal-lobe glomeruli).
- **Airflow, Temperature & Humidity**: `wind_vec` deflects `421` tonic `JO-C/D/E/F` mechanosensors (feeding Central Complex anemotaxis); `temperature_c` and `humidity_rel` drive `91` `VP1–VP5` antennal thermo/hygrosensors, with temperatures `≥ 35 °C` recruiting `TrpA1` thermal nociceptors.

### Natural Gustatory & Nociceptive Reinforcement
- `sugar` excites sweet `Gr5a/Gr64f` Gustatory Receptor Neurons (`1,428` GRNs + `1,097` tarsal taste/mechanosensors), and `water` excites `ppk28` water GRNs — routing through the Subesophageal Zone (`SEZ`) to activate `316` **`PAM`** reward dopaminergic neurons and proboscis extension (`MN9`).
- `bitter` excites `Gr66a` bitter GRNs and `heat_nociception` excites `ppk/TrpA1` nociceptors — routing through `SEZ` and ascending pathways to activate `16` **`PPL1`** aversive dopaminergic neurons and defensive avoidance/escape circuits.

---

## 6. 5-Zone Compartmental Mushroom Body & `DPM/Orb2` Prion LTM

Associative learning in `FlyNet` is 100% local, biologically grounded, and requires **zero backpropagation**:

- **Sparse Expansion & Decorrelation**: Sensory projections (olfactory `PNs`, visual `VPNs`, gustatory/thermo pathways) expand onto `4,064` Kenyon Cells (`1,342` `KCγ-m`, `206` `KCγ-d`, `1,681` `KCα/β`, `129` `KCα/β-p`, `695` `KCα'/β'`). Global inhibitory feedback from `2` `APL` neurons plus `33,247` lateral `KC → KC` `mAChR-B` inhibitory synapses (`211,732` EM synapses) maintain sparse population coding (`~5–10%` `kc_active_fraction`).
- **5-Zone Compartmental Axons**: Each KC axon is partitioned into distinct dopaminergic compartments (`γ1–γ5`, `α/β`, `α'/β'`), forming `33,496` plastic `KC → MBON` edges (`402,850` EM synapses) onto `97` Mushroom Body Output Neurons (including approach/avoidance valence hubs such as bilateral `MBON11/MVP2` and `MBON35`), modulated by `5,624` `DAN → KC` and `1,408` `DAN → MBON` edges.
- **Handler-Style Coincidence Detection**: Presynaptic KC spikes open a `Ca²⁺`/calmodulin eligibility window (`~1–2 s`). Coincident dopamine release (`PAM` for reward, `PPL1` for punishment) activates `Dop1R1` (depression) vs `Dop1R2` (potentiation) depending on relative timing (Handler et al., 2019), shifting the balance between `mbon_approach_rate_hz` and `mbon_avoid_rate_hz`.
- **Offline `DPM` + `Orb2` Long-Term Memory Consolidation**: Calling `fly.rest(seconds=...)` places the fly in dark, quiet rest where the `2` Dorsal Paired Medial (`DPM`) serotonergic/amnesiac neurons replay and stabilize labile short-term memory (`STM`) traces into persistent amyloid-like **`Orb2`** long-term memory (`LTM`) weights (`telemetry.dpm_5ht_level`, `telemetry.orb2_ltm_mean`) that resist decay across future episodes.

---

## 7. Central Complex Navigation & Steering

The Central Complex integrates visual landmarks (`156` `TuBu` → `282` `ER` ring neurons), wind direction, and self-motion (angular velocity) into an emergent heading bump across `50` **`EPG`** compass neurons (`25` L / `25` R) stabilized by `42` inhibitory **`Δ7`** neurons (`telemetry.cx_heading_rad`, `telemetry.cx_bump_strength`). Downstream Fan-Shaped Body (`1,951` `PB/FB` neurons) and `50` `PFL1/2/3` steering neurons compare current heading against behavioral goals and project asymmetrically into the `665`-neuron Lateral Accessory Lobe (`LAL`), driving left/right steering DNs (`DNa02`, `DNa01`, `DNg97`, etc.).

---

## 8. `0.820 mg` Adult Male Biomechanics & 10-Channel `FeCO` Feedback

When using `body="mujoco_treadmill"` or `body="mujoco_terrain"`, the VNC controls a Froude-scaled, micro-Newton (`µN`) 3D adult male body matched directly to the `MaleCNS v1.0` specimen:

| Body Segment / Parameter | Exact Value |
| :--- | :--- |
| Total body mass / weight | **`0.820 mg`** / **`8.044 µN`** |
| Thorax / Head / Abdomen mass | `0.305 mg` / `0.130 mg` / `0.295 mg` |
| Six legs combined mass fraction | `10.98%` (`T1`: `1.72 mm`, `T2`: `2.05 mm`, `T3`: `2.481 mm`) |
| Single-leg peak isometric force | `140.0 µN` (recommended actuation threshold `~35.0 µN`) |
| Male dimorphism | `11` T1 sex-comb bristles per foreleg |
| Classified leg motor neurons (`MNs`) | `387+` across `T1_L, T2_L, T1_R, T2_R, T3_L, T3_R` spanning all **`14` anatomical pools** (`Tr_dep`, `Tr_lev`, `Ti_flex`, `Ti_ext`, `Ta_dep`, `Ta_lev`, `LTM`, `ThC_prom`, `ThC_rem`, `ThC_add`, `ThC_rot_ant`, `ThC_rot_post`, `Fe_red`, `TTM_jump`) across **Slow / Intermediate / Fast (`S/I/F`)** recruitment tiers (Azevedo et al., 2020), driving all `42/42` leg DOFs independently plus `~485 µN` `TTMn` escape jumps and directional $-\hat{\mathbf{n}}$ wall/ceiling adhesion |
| Mapped 10-channel leg sensory neurons | `4,147` (`NOMPC`/`Piezo` Femoral Chordotonal Organ `FeCO`: `claw_flex`, `claw_ext`, `hook_flex`, `hook_ext`, `club`, plus `hp_cx`, `hp_tr`, `cs_load`, `tactile_ta`, `bristle`) |
| Presynaptic sensory gating interneurons | `1,079` GABAergic `IN19A/09A` neurons (`54,389` synapses) suppressing self-generated reafference during active leg swing |

---

## 9. Multi-Scale Preset Architecture

All three presets expose the **exact same `FlyNet` Python API, sensory ports, motor schema, optogenetics rig, and telemetry fields**:

1. **`full_malecns` (`164,587` neurons)**: Loads the complete `6,920,227`-edge sparse co-transmitting graph including all `4,109` photoreceptors and `92,399` graded/spiking optic-lobe neurons (with hybrid orphan lamina rescue and built-in Win32 CUDA TorchScript/NVFuser protection). Best run on CUDA GPUs.
2. **`fast_75k` (`71,094` neurons)**: Preserves the entire central brain, Mushroom Body, Central Complex, intact neck connective, and VNC at full EM resolution (`3,918,650` CSR edges), while replacing the early lamina/medulla pixel-level layers with a fast analytical retinotopic stage that directly drives the native `9,200` EM Visual Projection Neurons (`LC4`, `LC10`, `LPLC2`, `MeTu`, `LPTC`).
3. **`lite_6k` (`7,835` neurons)**: Extracts a balanced, anatomically verified canonical subcircuit (`206,683` CSR edges) spanning vision, stereo hearing, 53-glomerulus stereo olfaction, 5-organ taste, sparse KCs/MBONs/DANs/APL/DPM, `EPG`/`FC2`/`hDeltaB` compass & vector homing, key steering/anti-goal/escape/grooming DNs, and all 14 leg/wing/proboscis motor pools. Runs at interactive speed on any laptop CPU while faithfully demonstrating every behavioral and learning mechanism in the SDK.
