# FlyNet Architecture Deep Dive (`v1.3.0`)

This document details the biological, anatomical, biophysical, biomechanical, and software architecture of **`FlyNet` v1.3.0** — a single-specimen whole-organism *Drosophila melanogaster* simulator grounded in the Janelia **`MaleCNS v1.0`** electron-microscopy connectome (`SCHEMA v4`: `164,587` traced neurons, `7,715,645` co-transmitting chemical CSR edges + `64,813` photoreceptor `Ort` edges + `53,131` electrical `ShakB` gap-junction entries), `2,998` real 3D SWC 8-branch dendritic skeletons (`DENDRITE_CACHE_SCHEMA_VERSION = 2`), and a Froude-scaled `0.820 mg` `57-DOF` adult male `MuJoCo` body.

For quantitative comparison against published *in vivo* wet-lab physiology across 10 benchmark suites (`B1`–`B10`), see **[`docs/VALIDATION.md`](VALIDATION.md)**.

---

## 1. End-to-End Closed-Loop Signal Flow

Every `fly.step(...)` executes `step_ms` biological substeps (default `5 × 1.0 ms`), advancing virtual pharmacology, multi-modal sensory transduction, 8-branch 2-level dendritic cables, 3-compartment viscera/circadian physiology, 32 neuropeptide GPCRs, 4-subtype glia & sleep homeostasis, core `MaleCNS` spiking/graded dynamics (or optional `25 µs` `Para` Hodgkin–Huxley + ephaptic integration), 5-zone Mushroom Body + Pan-CNS plasticity, and `57-DOF` whole-body neuromechanics:

```mermaid
flowchart LR
    subgraph SENS["Multi-Modal Sensory & Perturbation Ports"]
        V["Vision & Ocelli (4,109 R1-R8, PSF 5.2/3.9 deg, 3.2 deg Love Spot, 48 OCG/OCC)"]
        A["Stereo Hopf Arista (35 ms IPI Bandpass, JO-A..F)"]
        O["53-Glom DoOR 2.0 Plumes + 1-3 ms Wind Lag & Wet-Bulb VP1m-VP5"]
        G["5-Organ Taste / Pheromones / Natural RL & 3-State Opto + Pharmacology"]
    end

    subgraph BRAIN["MaleCNS v1.0 Brain (SCHEMA v4, Zero Neck Stitch)"]
        OL["Graded & Spiking Optic Lobe (92,399 cells -> LC6/16/15/18/12/10a-e & MeTu1-4)"]
        MB["5-Zone MB (4,064 KCs, 51,085 KC->MBON, 64,183 KC->DAN) + LH Convergence"]
        CX["CX Multi-Cue Fusion (ER4m/ER2/ER1 -> 50 EPG, PFNa -> hDeltaC -> FC2)"]
        PHYS["3-Comp Hemolymph, 4-Subtype Glia (ALG/EG/CG/PG-SPG), Dual M/E Clock, 32 Peptides"]
    end

    subgraph NECK["Intact Neck Connective (Mean Delay 3.739 ms)"]
        DN["1,314 Descending Neurons (DNp01, DNa01/02, pIP10, dPR1, DNg97...)"]
        AN["1,846 Ascending & 533 Sensory Ascending"]
    end

    subgraph BODY["VNC & 0.820 mg Biomechanics"]
        VNC["VNC Premotor + 387 Leg MNs (S/I/F) + 20 kHz dSA Flight + PER"]
        MJ["MuJoCo 0.820 mg Body (Treadmill / Terrain, LEV + Passive Torsion, LTM Pulvilli)"]
        FECO["4,147 10-ch FeCO + Split IN09A/IN19A Reafference Gating"]
    end

    V --> OL
    OL --> MB
    OL --> CX
    A --> BRAIN
    O --> MB
    O --> CX
    G --> BRAIN
    PHYS <--> BRAIN
    BRAIN --> DN
    DN -->|"104,950 intact EM edges"| VNC
    VNC --> MJ
    MJ --> FECO
    FECO --> VNC
    FECO --> AN
    AN --> BRAIN
```

---

## 2. Single-Animal `MaleCNS v1.0` Connectome (`SCHEMA v4`)

`FlyNet` builds directly on the intact single-specimen **`Janelia MaleCNS v1.0`** connectome (`CACHE_SCHEMA_VERSION = 4`), eliminating cross-specimen neck stitching while recovering critical weak synapses and exact cell-by-cell E/I balance:

| Anatomical / Compiler Metric | `full_malecns` (`SCHEMA v4`) |
| :--- | ---: |
| Total traced neurons | `164,587` (`92,399` graded / `72,534` spiking) |
| Chemical CSR entries (`w_tri_nnz`, `P5+` weak-edge rescue) | `7,715,645` |
| Dedicated photoreceptor `Ort` companion CSR (`w_ort_nnz`, `τ = 1.6 ms`) | `64,813` |
| Plastic `KC → MBON` edges (`km_plastic_edges`) | `51,085` |
| Axo-axonic `KC → DAN` edges (`w_kc_dan_nnz`) | `64,183` |
| `DAN → KC` / `DAN → MBON` / `DAN ↔ DAN` edges | `21,598` / `2,215` / `212` |
| `KC → KC` lateral `mAChR-B` edges | `33,247` |
| Intact `DN` / `AN` / Sensory Ascending (`DN → VNC` edges) | `1,314` / `1,846` / `533` (`104,950` edges, mean `3.739 ms`) |
| Per-cell, per-NT E/I conductance conservation (`ei_conservation_log_mae`) | `0.0278` (`~10×` lower E/I error vs uniform scaling) |
| Median polyadic presynaptic fanout (`median_poly_fanout`) | `6.90` postsynaptic sites per T-bar |
| Expanded `ShakB` gap junctions (dendritic ohmic / SIZ ohmic / rectifying) | `52,618` / `110` / `403` |

### `P5+` Weak-Edge Rescue & Per-Cell / Per-NT Conductance Conservation
- Rather than truncating all low-count edges globally, `SCHEMA v4` applies a **`P5+` weak-edge rescue policy** preserving functionally critical sparse projections (notably `51,085` `KC → MBON` and `64,183` `KC → DAN` Mushroom Body pathways) while bounding `w_tri_nnz` to `7.72M`.
- Unresolved sub-threshold synapse weight is restored via asymmetric per-neuron, per-neurotransmitter multipliers `kappa_cons_{exc, gaba, glucl}` clamped to `[1.0, 2.5]`, conserving each cell's true E/I conductance ratio (`ei_conservation_log_mae = 0.028`).

### Expanded `ShakB` Electrical Gap-Junction Atlas
- Includes `1,296` VNC leg motor-neuron electrical pairs, desynchronizing `DLMn` flight motor-neuron pairs (Hürkey et al., *Nature* 2023), optic-lobe wide-field `VS`/`HS`/`DCH`/`VCH`/`V1` networks, `T4`/`T5` local motion layers, Central Complex `EPG`/`Δ7` ring coupling, and Giant Fiber `DNp01 → TTMn/PSI` rectifying `ShakB(N+16)/ShakB(L)` junctions.
- Executed via compact COO edge buffers (`_gap_d_row`, `_gap_d_col`, `_gap_d_val`) with `index_add_` (`~9.65×` faster on CUDA than `164k × 164k` cuSPARSE SpMV while matching CSR within `<= 1e-3`).

---

## 3. 5-Kinetics Receptors, `O(N)` Polyadic Quantal Release & `Para` Isoforms

### 5-Kinetics Fast Synaptic Receptor Split
`MaleCNSEngine` resolves five biophysically distinct fast synaptic receptor conductances (plus slow `GABA_B`, `DmGluRA`, `mAChR-A/B`, and `dNR1/dNR2` NMDA):

| Receptor Channel | Decay `τ` (`23 °C`) | Reversal / Mechanism |
| :--- | ---: | :--- |
| **Fast `nAChR`** (`Dα1–4/Dβ1–3`) | `2.0 ms` | Fast depolarizing `Na+/K+` (`0 mV`), dominant on Giant Fiber & rapid sensory relays |
| **Slow `Ca2+`-permeable `nAChR`** (`Dα5–7`) | `8.5 ms` | Prolonged cholinergic envelope (`0 mV`) with fractional postsynaptic `Ca2+` influx (`ca_frac_ach`) |
| **Photoreceptor `Ort` (`HisCl1`)** | `1.6 ms` | Dedicated companion CSR (`w_ort_gpu`, `64,813` edges on `full_malecns`), decoupled from `7.5 ms` `Rdl` and spared by picrotoxin |
| **`Rdl` `GABA_A`** | `7.5 ms` | Fast shunting/hyperpolarizing `Cl-` conductance (live `KCC`-regulated `E_Cl ≈ -70 mV`) |
| **`GluClα`** | `12.0 ms` | Inhibitory insect CNS glutamate-gated `Cl-` channel (`E_Cl ≈ -74 mV`, lower picrotoxin affinity `IC50 = 40 µM`) |

### Optional `O(N)` Polyadic Quantal Release & Spontaneous Minis
- Default execution is deterministic (`enable_quantal_noise=False`, `enable_spontaneous_minis=False`).
- Enabling `enable_quantal_noise=True` draws unbiased per-axon Binomial vesicular release across real MaleCNS presynaptic T-bar counts (`n_tbars`, median polyadic fanout `6.90`), naturally reproducing high-reliability `ORN` vs high-CV `KC` release statistics and shared-cleft sister-target correlation (`> 0.99`) in `O(N)` time with zero GPU–CPU syncs.
- Enabling `enable_spontaneous_minis=True` injects Poisson miniature synaptic conductance quanta scaled to each neuron's anatomical postsynaptic site count (`MBON > 4× KC` mini rate, `0.5–2.5 mV` single KC mEPSP).

### 5 `Para` (`DmNav`) Splice Isoforms & `FlyCellAtlas` Biophysics
All `164,587` neurons are parameterized across 24 `FlyCellAtlas` / TAPIN-seq cell families (active `Shal` `I_A`, `Shaker` `Kv1`, `Shab` `Kv2`, `I_NaP`, `Ca-α1T`, `Dmca1D`, `DmIh`, `Slowpoke` `BK`, `dSK`, `Slo2` `I_KNa`, `Atpα` pump sAHP, and `KCC` `Cl-` homeostasis) plus 5 *paralytic* (`DmNav`) splice isoforms governing `V_{1/2,m}`, `V_{1/2,h}`, kinetic scaling, Exon-L persistent current, and resurgent `I_NaR`:

| Isoform | `ΔV_m` (`mV`) | `ΔV_h` (`mV`) | `τ` Scale | Exon-L Fraction | Resurgent `f_NaR` | Representative Circuits |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `PARA_GF_FAST` | `-1.7` | `-0.5` | `0.60` | `0.25` | `0.000` | Giant Fiber `DNp01`, ultra-fast escape relays |
| `PARA_SPARSE_KC` | `+2.3` | `-2.5` | `0.92` | `0.00` | `0.000` | High-threshold sparse Mushroom Body Kenyon Cells |
| `PARA_CANONICAL` | `0.0` | `0.0` | `1.00` | `1.00` | `0.004` | Canonical central brain & VNC interneurons |
| `PARA_TONIC_EXONL` | `-2.0` | `+3.0` | `1.15` | `1.40` | `0.016` | Tonic firing `P1`/`pC1`, descending & motor units |
| `PARA_BURST_CX` | `-1.0` | `+2.5` | `1.05` | `1.20` | `0.010` | Bursting Central Complex `EPG`/`PEN`/`PFN` neurons |

---

## 4. 8-Branch 2-Level Hierarchical SWC Dendrites & `25 µs` HH Parity

`MultiBranchDendriticTree` (`DENDRITE_CACHE_SCHEMA_VERSION = 2`) compiles all **`2,998/2,998`** real micron-scale `.swc` skeletons from Janelia `MaleCNS v1.0` (all `1,314` DNs, `97` MBONs, `387` leg MNs, CX/LAL/auditory hubs, and representative VPNs/T4–T5) alongside ROI-stratified arbors for all remaining neurons into an 8-branch 2-level tree (`4P+4D` default: 4 proximal shafts `P0..P3` attached to the primary trunk `V_d` and 4 distal tufts `D0..D3` attached to `P0..P3`; optional `2P+6D` topology). Capacitance `C_d` and leak `g_Ld` are strictly conserved (`85%` across the 8 branches + `15%` on the primary trunk).

### Exact Closed-Form 2-Level Hines / Schur Elimination
For each distal tuft $d$ attached to proximal parent $p$ with axial conductance $g_{\text{ax},d}$, and each proximal shaft $p$ attached to the primary trunk $V_d$ with axial conductance $g_{\text{ax},p}$, backward Euler elimination reduces the 8-compartment tree to an exact scalar Thevenin load on $V_d$ in two closed-form passes:

$$
\alpha_d = \frac{V_d^n + (\Delta t / C_d) I_{\text{rev},d}}{1 + (\Delta t / C_d)(g_{\text{mem},d} + g_{\text{ax},d})}, \qquad
\beta_d = \frac{(\Delta t / C_d) g_{\text{ax},d}}{1 + (\Delta t / C_d)(g_{\text{mem},d} + g_{\text{ax},d})}
$$

$$
g_{\text{mem},p}^{\text{eff}} = g_{\text{mem},p} + \sum_{d \in \text{ch}(p)} g_{\text{ax},d}(1 - \beta_d), \qquad
I_{\text{rev},p}^{\text{eff}} = I_{\text{rev},p} + \sum_{d \in \text{ch}(p)} g_{\text{ax},d} \alpha_d
$$

$$
\alpha_p = \frac{V_p^n + (\Delta t / C_p) I_{\text{rev},p}^{\text{eff}}}{1 + (\Delta t / C_p)(g_{\text{mem},p}^{\text{eff}} + g_{\text{ax},p})}, \qquad
\beta_p = \frac{(\Delta t / C_p) g_{\text{ax},p}}{1 + (\Delta t / C_p)(g_{\text{mem},p}^{\text{eff}} + g_{\text{ax},p})}
$$

$$
g_{\text{tree}}^{\text{eff}} = \sum_{p} g_{\text{ax},p}(1 - \beta_p), \qquad
I_{\text{tree}}^{\text{eff}} = \sum_{p} g_{\text{ax},p} \alpha_p
$$

After solving the coupled `(Soma–Trunk–SIZ)` system for $V_{\text{trunk}}^{n+1}$, exact back-substitution updates every compartment unconditionally stably:

$$
V_p^{n+1} = \alpha_p + \beta_p V_{\text{trunk}}^{n+1}, \qquad
V_d^{n+1} = \alpha_d + \beta_d V_p^{n+1}
$$

- **On-Path Proximal Shunting & Serial `T4/T5`**: Excitatory synapses route onto distal tufts `D0..D3` while local GABA/GluCl interneurons synapse onto proximal shafts `P0..P3` for authentic on-path divisive veto. On `T4/T5` motion detectors, `D0 (Mi9/Tm9) → P0 (Mi1/Tm3/Tm1–4) → P2 (Mi4/C3/CT1) → Trunk` implements a true 3-zone serial cable chain.
- **Branch-Local `Ca2+` Microdomains & Plateaus**: High surface-to-volume distal tufts integrate local `Dmca1D` (with `Ca2+`-dependent inactivation `h_cal`), `dNR1/dNR2` NMDA `Mg2+` unblock, `Shal`, `dSK`, and `Slowpoke` `BK`, generating cell-class-specific dendritic plateaus on `pC1` (`> 100 ms`), `EPG`/`FC2` (`~55 ms`), and slow/intermediate leg MNs (`~60 ms`, braked by `dSK`/`BK`).
- **Full `25 µs` HH + Tree Parity**: When `enable_subms_hh=True` (`40 × 25 µs` Rush–Larsen substeps per `1 ms`), `SubMsHHEphapticSolver` couples directly with the 8-branch Schur solver via a zero-double-advance staging handshake (`stage_1ms_spmv`), delivering monotonic dendritic bAP attenuation, live `25 µs` bAP–NMDA coincidence detection, and `O(N)` sensillum/lamina/fascicle ephaptic fields within **`1.11 GB` peak CUDA VRAM** on `full_malecns`.

---

## 5. Biophysical Sensory Front-Ends

- **Compound Eye & Optic-Lobe Streams (`vision.py`)**: Exact anisotropic corneal point-spread function (`5.2°` equatorial / `3.9°` frontal acute zone), adult male dorsal-frontal love spot (`3.2°` acceptance angle, `1.41×` photon catch), `30,000`-microvillus `PIP2`/`Ca2+` phototransduction, Kirschfeld asymmetric 6-ommatidia `R1–R6` neural superposition, `70:30` `Rh3–Rh6` color opponency, `DRA` Malus's-law sky polarization, expanded lobula columnar feature detectors (`LC4`, `LC6`, `LC16`, `LC15`, `LC18`, `LC11`, `LC12`, `LC10a–e`, `LPLC2`), segregated anterior visual streams (`MeTu1–4 → TuBu01–10 → ER*`), and `Rh2 + UV` dorsal ocelli (`OCG`/`OCC`/`DNp28`).
- **Active Stereo Hearing & Song IPI Tuning (`audition.py`)**: `32 kHz` RK2 Nadrowski–Albert–Göpfert active Hopf arista oscillators (`Q10 = 1.95`, `5-HT`/`OA`/flight corollary gating) driving `JO-A..F` (push–pull acoustic, `3D 1g` graviception, head-frame relative airflow, and antennal grooming), plus a `35 ms` species-specific courtship pulse-song IPI bandpass pathway through `aPN1` (`6` MaleCNS types) → `vPN1` → `pC1`.
- **Stereo Olfaction, Turbulent Plumes & Wet-Bulb Hygrosensation (`world_and_rl.py`)**: Bilateral `(2, 53)` `DoOR 2.0` glomeruli (`42` built-in odor profiles), `Or/Orco` PKC-S289 sensitization + Weber–Fechner adaptation vs non-adapting `Ir8a/Ir25a` acid/amine channels, 20-sensillum `V_TEP` ephaptic inhibition, Demir intermittent turbulent odor plumes with `1–3 ms` cross-wind inter-antennal propagation lag, 5-organ 8-chemical taste (`OBP49a` bitter-on-sweet & `NOMPC` hardness gating), and Stull wet-bulb evaporative cooling across `VP1m/VP2/VP3/VP4/VP5`.

---

## 6. Higher-Order Associative Learning & Multi-Cue Navigation

### 5-Zone Mushroom Body & Lateral Horn Convergence (`mushroom_body_5zone.py`)
- Strict `(n_kc, 5)` subcellular compartmental dopamine & `Ca2+` isolation across `51,085` plastic `KC → MBON` and `64,183` `KC → DAN` edges (`4,064` KCs, `97` MBONs, `340` DANs, `2` zone-resolved `APL`, `2` `DPM`).
- Supports forward `CS → US` `Dop1R1` LTD, backward `US → CS` `Dop1R2/IP3R` relief LTP, **`CS2 → CS1` second-order conditioning** via `MBON → FBN → DAN` prediction-error routing, **Felsenberg parallel extinction without erasure** with spontaneous recovery, **`1–5 s` trace conditioning**, **multimodal `KCγ-d`/`KCα/β-p` ABA context renewal**, spaced-vs-massed `Csw/pERK/CREB → Orb2` LTM vs `Radish` ARM consolidation, Stage-3 `8 Hz` `KC+DPM` sleep replay, and **Lateral Horn (`LHON` approach/avoidance + `CRE/SMP/LHCENT`) innate-vs-learned valence convergence**.

### Multi-Cue Central Complex Compass & Airflow Vectors (`pan_cns_plasticity.py`)
- Combines visual landmarks (`ER2`/`ER4d`/`ER3`), skylight polarization (`ER4m`), and head-frame wind (`ER1_a/b/c`) onto the `50`-neuron `EPG` ring attractor with rotational `PEN` + `ExR2` anti-Hebbian plasticity, dynamic cue reweighting (`telemetry.cx_cue_weights_vis_pol_wind`), persistent self-sustaining darkness ring bump with realistic `~3°/s` OU angular drift, `PFNd`/`PFNv` → `hDeltaB` 2D path integration, and **`PFNa → hDeltaC → FC2`** allocentric airflow vector memory feeding `PFL2`/`PFL3` steering.

---

## 7. Whole-Organism Physiology: 3-Comp Hemolymph, 4 Glia, Dual `M/E` Clock & Social State

- **3-Compartment Hemolymph, Thermal & Tracheal Advection (`viscera_endocrine_circadian.py`)**: Models coupled **Head, Thorax, and Abdomen** compartments for trehalose/glucose, `dILP2/3/5`, `AKH`, `Crz`, `pO2`/`pCO2`, spiracle opening, and flight thoracic heating, driven by periodic anterograde (`+1`) / retrograde (`-1`) dorsal-vessel cardiac pumping (`2.2–4.9 Hz`).
- **4 Glial Subtypes & Circadian Blood–Brain Barrier (`glia_metabolism_sleep.py`)**: Partitions the 16-region CNS syncytium into **Astrocyte-Like Glia (`ALG`)** (`EAAT1`/`GAT` neurotransmitter uptake & `Ca2+`/Spätzle signaling), **Ensheathing Glia (`EG`)** (neuropil diffusion barrier), **Cortex Glia (`CG`)** (somatic `[K+]_o` buffering & alanine/lactate shuttle), and **Perineurial/Subperineurial Glia (`PG/SPG`)** implementing the Zhang et al. (*Cell* 2018) circadian `Mdr65` xenobiotic efflux BBB (`Tret1-1` trehalose import), alongside `R5 → ExR1 → dFB` (`Sandman` K2P) 3-stage sleep (`SHY` downscaling + `8 Hz` replay).
- **Coupled Dual Morning/Evening (`M/E`) Circadian Oscillators**: Separate light-entrained `s-LNv` Morning (`PDF`) and `LNd/5th s-LNv` Evening (`ITP`) phase oscillators reproducing photoperiod tracking (`LD 16:8` summer siesta, `LD 8:16` winter consolidation), free-running constant darkness (`DD ~23.8 h`), and constant-light (`LL`) arrhythmia.
- **32-Neuropeptide Matrix & Unified Male Social State (`neuropeptide_matrix.py`)**: Burst-gated DCV release (`n = 2` Hill cooperativity) across 32 *Drosophila* neuropeptides plus unified `cVA` (`Or67d`/`DA1`) + `7,11-HD` (`ppk25+`) + `7-T` (`ppk23+`) social integration driving `Tk`/`pC1` aggression vs courtship mode switching and `pIP10`/`dPR1` pulse-vs-sine song alternation (`telemetry.social_mode`).

---

## 8. `0.820 mg` Biomechanics, `20 kHz` Unsteady Flight & Closed-Loop Contact

When using `body="mujoco_treadmill"` or `body="mujoco_terrain"` (`mujoco_body.py`), the intact VNC (`387+` classified leg MNs across `14` pools and `S/I/F` Azevedo tiers, `4,147` 10-channel `FeCO`/leg sensors, and split `IN09A`/`IN19A` presynaptic gating sparing `Claw` position while cancelling `Hook` velocity reafference) drives a Froude-scaled `0.820 mg` (`8.044 µN`) `57-DOF` adult male body:

- **`20 kHz` Harmonic-Balance Unsteady Flight & Passive Wing Torsion**: Asynchronous `3–12 Hz` `DLMn`/`DVMn` spikes drive a `20 kHz` harmonic-balance Machin–Pringle delayed stretch-activation (`dSA`) thorax oscillator coupled to Beatus & Cohen (2015) passive 2nd-order torsional resilin wing pitch and Dickinson unsteady aerodynamics (leading-edge vortex `LEV`, Kramer rotational lift, wake capture, and near-ground effect), generating upright hovering flight (`~201 Hz` wingbeat, `~8.5 µN` mean lift) with `~82%` elastic resilin energy recovery and signed 18-MN sclerite steering + haltere Coriolis damping.
- **Closed-Loop 3D Labellum & Kendall Peel-Off `LTM` Pulvilli**: Supports physical 3D proboscis–substrate contact gating (`labellum_contact_mode="closed_loop"`) and directional Kendall peel-off `LTM` tarsal pulvillus adhesion for vertical/inverted walking, alongside `~485 µN` `TTMn` escape jumps and 5-zone Seeds grooming.

---

## 9. Wet-Lab Perturbation: 3-State Optogenetics & Virtual Pharmacology

- **Biophysical 3-State Opsin Photocycle (`optogenetics.py`)**: Exact closed-form `2 × 2` Sylvester matrix-exponential integration of the `Closed → Open → Desensitized → Closed` Markov photocycle (`CsChrimson`, `ChrimsonR`, `ChR2`, `ReaChR`, `GtACR1`, `GtACR2`, `NpHR`, `TrpA1`, `Kir2.1`, `Shibire`), skewed rhodopsin action spectra `S(λ)` with β-band cross-talk, Inagaki et al. (*Nat. Methods* 2014) Beer–Lambert intact dorsal cuticle + neuropil attenuation, optical head-capsule heating (`τ_heat = 800 ms`, coupled live to peripheral thermoreceptors and CNS `Q10`), and direct ohmic conductance staging (`GtACR1/2` bound to live `E_Cl`, immune to synaptic blockers).
- **Virtual Pharmacology (`pharmacology.py`)**: Hill dose-response kinetics and exponential wash-in/wash-out perfusion (`fly.apply_drug` / `fly.washout`) across 7 canonical compounds: `TTX` (`Para`/`I_NaP`, `IC50 = 10 nM`), `picrotoxin` (`Rdl` `1.5 µM` & `GluClα` `40 µM`), `Cd2+` (`Cav1/2` `20 µM` with `2.2`-power release cooperativity & `Cav3` `50 µM`), `3-IY` (`pale` DA synthesis, `500 µM`, floor `0.08`), `mecamylamine` (`nAChR`, `5.0 µM`), `octopamine` (`EC50 = 10 µM`), and `5-HT` (`EC50 = 10 µM`).

---

## 10. Pickle-Free `schema_version = 2` Checkpoints & Win32-Safe GPU Acceleration

### `schema_version = 2` `.npz` Checkpoint Contract (`0.0` Drift)
- `FlyNet.save(path, compressed=False)` writes strictly numeric/UTF-8 NumPy arrays guaranteed to load under `np.load(..., allow_pickle=False)` with `meta__schema_version = 2` and `meta__flynet_version = "1.3.0"`.
- **Complete State Coverage**: Serializes all 12 namespaces — `meta__*` (including `homeo_step_mod` and typed `_last_body_pose`), `eng_t__*` + staged `eng_ext__*` + `eng_rng__*` (including quantal RNG), `dend_m/t__*` (all `B=8` branch tensors, `enable_nmda`, and `w_branch_vals`), `mb_m/b__*` (**dynamic-only allowlist**, excluding 50 static topology buffers to save `> 3.37 MB`), `pan_m/p__*`, `glia_m/t__*`, `visc_m/t__*` (94-element 3-comp/dual-clock state vector), `pep_m/t__*` (direct `r_occ`/GPCR restore with zero early recompute), `pharm__*`, `hh_m/t__*`, all 5 input ports (`in_vis__`, `in_oc__`, `in_aud__`, `in_wld__`, `in_opto__`, with 128-bit PCG64 states split losslessly into `uint64`), and output body port (`out_body__`, including MuJoCo `qpos`/`qvel`/FIFOs).
- **Verified Parity & Compatibility**: Bit-for-bit **`0.0` drift on CPU** across prime non-multiple steps (`27 ms → 35 ms`, breaking mod-5/10/50 cadences) for both core+HH+quantal+minis+pharmacology and full multimodal+MuJoCo+opto loops (uncompressed and `compressed=True`), exact `0` spike drift on CUDA, and seamless backward-compatible auto-migration of legacy `v1.2` checkpoints (`55`-element viscera vector, `B=4 → B=8` dendrite auto-padding).

### Win32-Safe GPU Execution & Speedups
- **Win32 CUDA TorchScript/NVFuser Protection**: Centralized 5-flag TorchScript/NVFuser guard at `flynet` import time; `_fused_mb_5zone_edge_cascade` runs in preallocated zero-allocation eager Python + optional Win32-safe `torch.cuda.CUDAGraph` replay (never `@torch.jit.script`, eliminating Windows 2nd-call NVFuser hangs).
- **Zero-Sync Hot Path**: Eliminates inner-loop GPU→CPU `.item()` pipeline stalls via GPU-side telemetry accumulation, batched 1-transfer 106-channel ORN conductance injection, batched 13-peptide visceral updates, precomputed `sync_plastic_weights` LUTs, compact COO gap-junction `index_add_`, Win32-safe `CUDAGraph` capture on Mushroom Body and Glia kernels, and **`~48×` faster vectorized `int64` `tri_to_branch_pos` dendrite initialization**.

---

## 11. Multi-Scale Preset Architecture

All three presets expose the **exact same `FlyNet` Python API, sensory ports, pharmacology/optogenetics rigs, motor schema, checkpoint contract, and telemetry fields**:

1. **`full_malecns` (`164,587` neurons, `7,715,645` `w_tri` + `64,813` `Ort` edges)**: Complete intact connectome including all `4,109` photoreceptors, `92,399` graded/spiking optic-lobe neurons, and all `2,998` real SWC 8-branch dendrites (`~1.11 GB` peak CUDA VRAM with `25 µs` HH + `B=8` trees).
2. **`fast_75k` (`71,094` neurons, `4,663,613` `w_tri` edges)**: Full EM central brain, Mushroom Body (`51,085` `KC → MBON`), Central Complex, intact neck connective, VNC, and `2,918` SWC 8-branch dendrites driven by the analytical anisotropic compound-eye retina onto native `9,200` EM VPNs.
3. **`lite_6k` (`8,839` neurons, `312,936` `w_tri` edges)**: Anatomically verified canonical subcircuit retaining all visual `LC`/`MeTu`/`TuBu` feature streams, `ER1–6` multi-cue compass rings, `LHON` valence relays, `aPN1`/`vPN1` auditory song circuits, sparse MB (`11,883` `KC → MBON`), `FC2`/`hDeltaB`/`PFNa` navigation, `1,571` SWC 8-branch dendrites, and all 14 leg/wing/proboscis VNC CPG & motor pools.
