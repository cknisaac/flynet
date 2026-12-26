# FlyNet Architecture Deep Dive (`v1.4.0`)

This document details the biological, anatomical, biophysical, biomechanical, and software architecture of **`FlyNet` v1.4.0** — a single-specimen whole-organism *Drosophila melanogaster* simulator grounded in the Janelia **`MaleCNS v1.0`** electron-microscopy connectome (`SCHEMA v4`: `164,587` traced neurons, `7,733,297` co-transmitting chemical CSR edges + `64,813` photoreceptor `Ort` edges + `53,131` electrical `ShakB` gap-junction entries), `2,998` real 3D SWC 8-branch dendritic skeletons (`DENDRITE_CACHE_SCHEMA_VERSION = 2`), optional `3,424`-voxel 3D spatial neuromodulation, deterministic developmental individuality (`individual_seed`), complete `male` / `female` sexual dimorphism, native 3D ethology worlds (`FlyArena3D`, `TwoFlyDyad`), and a Froude-scaled `0.820 mg` `57-DOF` articulated `MuJoCo` body.

For quantitative comparison against published *in vivo* wet-lab physiology across `20` benchmark suites (`B1`–`B20`, `84` quantitative sub-metrics), see **[`docs/VALIDATION.md`](VALIDATION.md)**.

---

## 1. End-to-End Closed-Loop Signal Flow

Every `fly.step(...)` executes `step_ms` biological substeps (default `5 × 1.0 ms`), advancing virtual pharmacology, multi-modal sensory transduction (including `Dm9` von Kries color constancy and 4th CX skylight cue), 8-branch 2-level dendritic cables, 3-compartment viscera/immune/endocrine/circadian & `~6 Hz` `SEZ` cibarial CPG physiology, sex-specific 32-neuropeptide GPCRs, 4-subtype glia & emergent `0.7–1.1 Hz` `ER5` slow-wave sleep homeostasis, core `MaleCNS` spiking/graded dynamics with `DN–DN`/`AN` coordination (or optional `25 µs` `Para` Hodgkin–Huxley + ephaptic integration), optional `3,424`-voxel 3D spatial neuromodulation, 5-zone Mushroom Body + Pan-CNS plasticity, and `57-DOF` whole-body neuromechanics:

```mermaid
flowchart LR
    subgraph SENS["Multi-Modal Sensory & Perturbation Ports"]
        V["Vision & Ocelli (4,109 R1-R8, Dm9 von Kries, UV/Green Sky, Sex Optics, 48 OCG/OCC)"]
        A["Stereo Hopf Arista (35 ms IPI Bandpass, JO-A..F, 13-aMN Active Positioning)"]
        O["53-Glom DoOR 2.0 Plumes + 1-3 ms Wind Lag & Wet-Bulb VP1m-VP5"]
        G["5-Organ Taste / Pheromones / Natural RL & 3-State Opto + Pharmacology"]
    end

    subgraph BRAIN["MaleCNS v1.0 Brain (SCHEMA v4, Individuality + Sex Overlay)"]
        OL["Graded & Spiking Optic Lobe (93,493 cells -> LC6/16/15/18/12/10a-e & MeTu1-4)"]
        MB["5-Zone MB (4,064 KCs, 51,085 KC->MBON, 64,183 KC->DAN) + LH Convergence"]
        CX["CX 4-Cue Fusion (Vis/Pol/Wind/UV-Green -> 50 EPG, PFNa -> hDeltaC -> FC2)"]
        PHYS["3-Comp Viscera, SEZ CPG, EE/Toll-IMD/Nemuri/JH-20E, 4-Glia/ER5 Sleep, 3D Spatial NM"]
    end

    subgraph NECK["Intact Neck Connective (Mean Delay 3.739 ms)"]
        DN["1,314 DNs (DN-DN Lateral Shunt, GF/LC6/DNp09 Choice, Sex fru/dsx Circuits)"]
        AN["1,846 ANs (5-ch Behavioral-State Broadcasts) & 533 Sensory Ascending"]
    end

    subgraph BODY["VNC & 0.820 mg Biomechanics / 3D Arena"]
        VNC["VNC Premotor + 387 Leg MNs (Hill fL*fV) + 20 kHz dSA/Weis-Fogh + 44-Neck_MN"]
        MJ["MuJoCo 0.820 mg Body / FlyArena3D / TwoFlyDyad (RGB+UV Raycaster & 1/r^3 Song)"]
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
| Chemical CSR entries (`w_tri_nnz`, `P5+` weak-edge rescue) | `7,733,297` |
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
- Rather than truncating all low-count edges globally, `SCHEMA v4` applies a **`P5+` weak-edge rescue policy** preserving functionally critical sparse projections (notably `51,085` `KC → MBON` and `64,183` `KC → DAN` Mushroom Body pathways) while bounding `w_tri_nnz` to `7.73M`.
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

## 5. Biophysical Sensory Front-Ends & Color Constancy

- **Compound Eye, `Dm9` Color Constancy & Optic-Lobe Streams (`vision.py`)**: Exact anisotropic corneal point-spread function (`5.2°` equatorial / `3.9°` frontal acute zone), sex-dimorphic dorsal-frontal love spot (`3.2°` acceptance angle, `1.41×` photon catch in `sex="male"`; disabled for uniform female optics in `sex="female"`), `30,000`-microvillus `PIP2`/`Ca2+` phototransduction, Kirschfeld asymmetric 6-ommatidia `R1–R6` neural superposition, `70:30` `Rh3–Rh6` color opponency with multi-columnar **`Dm9` von Kries illuminant-invariant color constancy**, `DRA` Malus's-law sky polarization, a **dorsal UV/Green chromatic skylight-gradient analyzer** feeding the 4th Central Complex compass cue, expanded lobula columnar feature detectors (`LC4`, `LC6`, `LC16`, `LC15`, `LC18`, `LC11`, `LC12`, `LC10a–e`, `LPLC2`), segregated anterior visual streams (`MeTu1–4 → TuBu01–10 → ER*`), and `Rh2 + UV` dorsal ocelli (`OCG`/`OCC`/`DNp28`).
- **Active Stereo Hearing & Song IPI Tuning (`audition.py`)**: `32 kHz` RK2 Nadrowski–Albert–Göpfert active Hopf arista oscillators (`Q10 = 1.95`, `5-HT`/`OA`/flight corollary gating, and active 13-`aMN` antennal-angle projection) driving `JO-A..F` (push–pull acoustic, `3D 1g` graviception, head-frame relative airflow, and antennal grooming), plus a `35 ms` species-specific courtship pulse-song IPI bandpass pathway through `aPN1` (`6` MaleCNS types) → `vPN1` → `pC1`.
- **Stereo Olfaction, Turbulent Plumes & Wet-Bulb Hygrosensation (`world_and_rl.py`)**: Bilateral `(2, 53)` `DoOR 2.0` glomeruli (`44` built-in odor profiles), `Or/Orco` PKC-S289 sensitization + Weber–Fechner adaptation vs non-adapting `Ir8a/Ir25a` acid/amine channels, adult `JH`-modulated `Or47b` sensitivity, 20-sensillum `V_TEP` ephaptic inhibition, Demir intermittent turbulent odor plumes with `1–3 ms` cross-wind inter-antennal propagation lag, 5-organ 8-chemical taste (`OBP49a` bitter-on-sweet & `NOMPC` hardness gating), and Stull wet-bulb evaporative cooling across `VP1m/VP2/VP3/VP4/VP5`.

---

## 6. Higher-Order Associative Learning, 4-Cue CX Navigation & Action Selection

### 5-Zone Mushroom Body & Lateral Horn Convergence (`mushroom_body_5zone.py`)
- Strict `(n_kc, 5)` subcellular compartmental dopamine & `Ca2+` isolation across `51,085` plastic `KC → MBON` and `64,183` `KC → DAN` edges (`4,064` KCs, `97` MBONs, `340` DANs, `2` zone-resolved `APL`, `2` `DPM`).
- Supports forward `CS → US` `Dop1R1` LTD, backward `US → CS` `Dop1R2/IP3R` relief LTP, **`CS2 → CS1` second-order conditioning** via `MBON → FBN → DAN` prediction-error routing, **Felsenberg parallel extinction without erasure** with spontaneous recovery, **`1–5 s` trace conditioning**, **multimodal `KCγ-d`/`KCα/β-p` ABA context renewal**, spaced-vs-massed `Csw/pERK/CREB → Orb2` LTM vs `Radish` ARM consolidation (gated by `20E` ecdysone and metabolic `ATP`), Stage-3 `8 Hz` `KC+DPM` sleep replay, and **Lateral Horn (`LHON` approach/avoidance + `CRE/SMP/LHCENT`) innate-vs-learned valence convergence**.

### 4-Cue Central Complex Compass & Airflow Vectors (`pan_cns_plasticity.py`)
- Combines **4 natural compass cues** — visual landmarks (`ER2`/`ER4d`/`ER3`), skylight linear polarization (`ER4m`), head-frame wind (`ER1_a/b/c`), and the **dorsal UV/Green chromatic skylight gradient** (`sky_grad_degree`/`sky_grad_angle_rad`) — onto the `50`-neuron `EPG` ring attractor with rotational `PEN` + `ExR2` anti-Hebbian plasticity, dynamic cue reweighting (`telemetry.cx_cue_weights_vis_pol_wind`), persistent self-sustaining darkness ring bump with realistic `~3°/s` OU angular drift, `PFNd`/`PFNv` → `hDeltaB` 2D path integration, and **`PFNa → hDeltaC → FC2`** allocentric airflow vector memory feeding `PFL2`/`PFL3` steering.

### `DN–DN` Lateral Coordination, `AN` Broadcasts, `SEZ` Cibarial CPG & Defensive Choice
- **`DN–DN` Lateral Coordination (`malecns_engine.py`)**: Resolves 7 functional descending clusters (`BDN2`/`DNg100`, `DNa02`, `MDN`, `DNp09`, `DNp01` GF, `DNp02/04/06/11`, and Walk-OFF hubs `Foxglove`/`Bluebell`/`GNG458`/`DNg60`/`DNge046`/`DNg108`/`GNG013`) executing authentic EM GABA/GluCl lateral shunting (`Foxglove`/`Bluebell → BDN2` and competing locomotor DNs) to enforce clean behavioral mutual exclusion.
- **5-Channel `AN` Behavioral-State Broadcasts**: Ascending ensembles (`AN_loco`, `AN_flight`, `AN_groom`, `AN_reaff`, `AN_Brake`) broadcast live VNC motor state back to central brain decision hubs.
- **Context-Dependent `GF`/`LC6`/`DNp09` Defensive Choice**: Looming stimuli dynamically arbitrate between ultra-fast short-mode Giant Fiber escape (`DNp01`), coordinated long-mode `LC6 → DNp02/04/06/11` escape, and locomotor-speed-gated freezing (`DNp09`, preferentially recruited during active walking or low-speed looming contexts).
- **`~6 Hz` `SEZ` Cibarial Pumping CPG (`viscera_endocrine_circadian.py`)**: Couples pharyngeal `MN11`/`MN12` suction/compression rhythm (`~6 Hz`), `FDG` feeding command, persistent `IN1` ingestion interneuron drive, and `Hugin-RG` satiety shutoff (`telemetry.cibarial_pump_hz`) directly to crop filling and swallowing gates.

---

## 7. Whole-Organism Physiology, 3D Spatial Neuromodulation, Individuality & Sexual Dimorphism

### 3D Spatial Neuromodulation (`SpatialNeuromodulatorGrid`, `spatial_neuromod.py`)
- Opt-in (`enable_spatial_neuromod=True`) explicit, conservative 3D anisotropic reaction–diffusion and Michaelis–Menten transporter-uptake solver over a packed **`3,424`-voxel** Brain (`20 × 12 × 10 = 2,400`, `36.6 × 33.0 × 35.0 µm`) + VNC (`8 × 8 × 16 = 1,024`, `33.0 × 34.0 × 40.5 µm`) grid split at the cervical connective (`Z = 430.0 µm`) with exact Neumann zero-flux `PG/SPG` outer boundaries (`~0.15 ms/step` CUDA via Win32-safe `CUDAGraph`, `~3.6 MB` VRAM).
- Solves `DA`, `OA` (paired with `MaleCNSEngine` `TA` tyramine co-modulation), `5-HT`, and lipophilic `NO` (`NOS+` burst threshold `> 12 Hz`, `n = 2` Hill cooperativity) plus an optional 5-ms-strided 32-neuropeptide 3D field.
- Inter-neuropil face permeability is gated live on GPU by ensheathing-glia barriers `glia.eg_barrier` (`η_EG = [0.85, 0.75, 0.80, 0.12]` — compartmentalizing monoamines while letting `NO` cross lipid barriers), with top-`K` (`K ≤ 4`) arbor-aware postsynaptic release, `dDAT`/`dSERT` uptake, Stokes–Einstein/`Q10` temperature scaling, and virtual pharmacology hooks (`3-IY`, `Cd2+`, bath `OA`/`5-HT`).

### Developmental Individuality (`individual_seed`, `individuality.py`)
- Seeding `FlyNet(..., individual_seed=...)` (optionally parameterized by `IndividualityConfig`) generates a biologically grounded, deterministically reproducible individual fly without altering baseline topology (`individual_seed=None` performs zero copies and zero mutations):
  1. **Stochastic `uPN → KC` Calyx Claw Rewiring**: Resamples ipsilateral olfactory `uPN` inputs onto olfactory KCs without replacement from the empirical glomerular distribution `p_glom` strictly in-place (preserving `w_tri_indptr`, `nnz`, claw degree, and per-KC conductance while excluding visual accessory calyx KCs).
  2. **E/I-Conserving Synaptic & Homeostatic Ion-Channel CV**: Log-normal edge heterogeneity (`synaptic_weight_cv = 0.15`, `orn_pn_weight_cv = 0.20` with per-row E/I normalization) paired with positively co-varying (`ρ = 0.40`) conductance expression CV and spiking-only `v_th` jitter.
  3. **Persistent Structural Turn Handedness**: Zero-mean individual L/R bias across `PFL3 → DN_turn/DNa03/LAL`, `PFL2 → DNa03`, `LAL → DN_turn`, `PFN → hDelta/FC2/vDelta`, and spiking `DNa/DNb` thresholds.
  4. **`DCN` (`LC14`) Visual-Fixation Idiosyncrasy**: L/R asymmetry across contralateral `LC14a/b` projections (with automatic `LC10/LC12/LC15/MeTu` fallback on reduced presets).
  5. **`108 B` Cross-Seed Checkpointing**: Serializes only `ind__seed` and `ind__cfg__*` (`108 B` raw) and regenerates the exact structural individual before restoring dynamic state on `fly.load(...)`.

### Complete Sexual Dimorphism (`sex="male" | "female"`, `neuropeptide_matrix.py`, `viscera_endocrine_circadian.py`, `vision.py`)
- Switching `sex="female"` overlays female *fruitless* / *doublesex* (`fru`/`dsx`) circuitry and optics onto the intact CNS while preserving full male behavior by default (`sex="male"`):
  - **Inverted `cVA` Valence & Song Receptivity**: Female `aSP-g` circuits convert male `cVA` (`Or67d`/`DA1`) into an aphrodisiac receptivity cue alongside `35 ms` IPI pulse song driving `vpoDN` vaginal-plate opening (`telemetry.female_receptivity_state`).
  - **Post-Mating Switch & Oviposition**: Seminal Sex Peptide (`fly.deliver_sex_peptide()`) activates `SP → SPR → SAG` silencing → `DNp13` ovipositor extrusion rejection, suppresses courtship receptivity, and recruits `oviIN ⊣ oviDN` (`DNpe034`) oviposition gating on soft, sweet, non-aversive substrates (`telemetry.oviposition_drive`).
  - **Female Aggression & Uniform Optics**: Activates shared `pC1d/e ↔ aIPg` headbutt/shove aggression (silencing male-only `aIPg_m` and male song `pIP10`/`dPR1` pathways) and disables the male dorsal-frontal love spot (`enable_male_love_spot=False`).

### Gut–Brain Axis, Innate Immunity, Endocrinology, Thermal Limits & `ER5` Slow-Wave Sleep
- **3-Compartment Hemolymph & Gut–Brain Enteroendocrine (`EE`) Axis (`viscera_endocrine_circadian.py`)**: Models coupled Head/Thorax/Abdomen trehalose/glucose, `dILP2/3/5`, `AKH`, `Crz`, `pO2`/`pCO2`, dorsal-vessel pumping (`2.2–4.9 Hz`), and macronutrient-specific midgut enteroendocrine hormones (`DH31`, `Tk`, `AstC`, plus `Hugin-RG` satiety) tracking carbohydrate, protein/amino-acid, and salt intake.
- **Innate Immunity (`Toll`/`IMD`) & `Nemuri` Sickness Sleep**: `fly.immune_challenge(kind="gram_pos" | "gram_neg")` triggers `Toll/Dif` (Drosomycin) or `IMD/Relish` (Diptericin) antimicrobial peptide cascades, `Upd3` cytokine signaling, and `Nemuri` sleep-inducing peptide (`telemetry.nemuri_level`) driving restorative sickness sleep.
- **Adult `JH` / `20E` Endocrinology**: Tracks `Corpora Allata` Juvenile Hormone (`JH`, regulated by adult post-eclosion age and social housing via `fly.set_adult_age_days()`, modulating `Or47b` pheromone gain) and `20`-hydroxyecdysone (`20E`, gating long-term memory consolidation and stress/reproductive tone).
- **Reversible Ectotherm Chill-Coma (`CCRT`) & `Hsp70` Thermal Priming (`CTmax`)**: Cold exposure elevates hemolymph `[K+]_h` and induces reversible chill-coma neuromuscular paralysis (`telemetry.chill_coma_paralysis`) with realistic recovery kinetics (`CCRT`); sub-lethal heat stress induces `Hsp70` chaperone priming (`telemetry.hsp70_level`), raising the upper critical thermal maximum (`CTmax`).
- **4 Glial Subtypes, Circadian BBB & Emergent `0.7–1.1 Hz` `ER5` Slow-Wave Sleep (`glia_metabolism_sleep.py`)**: Partitions the 16-region syncytium into `ALG`, `EG`, `CG`, and `PG/SPG` (Zhang 2018 circadian `Mdr65` BBB), coupled to dual Morning/Evening (`M/E`) `PER/TIM` circadian oscillators (`LD 16:8`, `LD 8:16`, `DD ~23.8 h`, `LL`). Rising homeostatic sleep pressure drives emergent **`0.7–1.1 Hz` `ER5` slow-wave oscillations** (`telemetry.er5_slow_wave_hz`, `er5_slow_wave_power`) coupled to `dFB` (`Sandman` K2P), suppressed during waking illumination via visual **`TuBu` (`TuBu01/06/07/09`) → `ExR1`** wake drive, and driving **Synaptic Homeostasis Hypothesis (`SHY`)** slow-wave downscaling across Mushroom Body and Pan-CNS synapses alongside Stage-3 `8 Hz` memory replay.

---

## 8. `0.820 mg` Biomechanics, Hill Muscles, Weis-Fogh Lift, 44-`Neck_MN` Gaze & 13-`aMN` Antennae

When using `body="mujoco_treadmill"` or `body="mujoco_terrain"` (`mujoco_body.py`), the intact VNC (`387+` classified leg MNs across `14` pools and `S/I/F` Azevedo tiers, `4,147` 10-channel `FeCO`/leg sensors, and split `IN09A`/`IN19A` presynaptic gating sparing `Claw` position while cancelling `Hook` velocity reafference) drives a Froude-scaled `0.820 mg` (`8.044 µN`) `57-DOF` articulated fly body:

- **Hill Force–Length & Force–Velocity Leg Muscles (`f_L · f_V`)**: Upgrades all 12 leg muscle groups across `S/I/F` tiers (`v_max = 5.5 / 11.0 / 21.0 L0/s`) with `C^1`-smooth Zajac/Full–Ahn force–length (`f_L`) and concentric/eccentric force–velocity (`f_V`, `f_ecc = 1.40`) scaling atop cooperative troponin-C (`n_H = 3`) activation.
- **`20 kHz` Unsteady Flight, Passive Wing Torsion & Weis-Fogh Clap-and-Fling**: Asynchronous `3–12 Hz` `DLMn`/`DVMn` spikes drive a `20 kHz` harmonic-balance Machin–Pringle `dSA` thorax oscillator coupled to Beatus & Cohen (2015) passive 2nd-order torsional resilin wing pitch, Dickinson unsteady aerodynamics (`LEV`, Kramer rotational lift, wake capture, near-ground effect), and **Weis-Fogh dorsal clap-and-fling** lift augmentation at high stroke amplitudes (`~201 Hz` wingbeat, `~8.5 µN` mean hover lift, `~82%` elastic resilin recovery, 18-MN sclerite steering, and haltere Coriolis damping).
- **3-Axis 44-`Neck_MN` Gaze Stabilization & 13-`aMN` Active Antennae**: Maps the complete **44 MaleCNS cervical neck motor neurons (`Neck_MN`)** to 3-axis head stabilization (`neck_yaw`, `neck_pitch`, `neck_roll`) driven by optic-flow `LPTC`, dorsal ocelli, and haltere Coriolis feedback, and maps all **13 antennal motor neurons (`aMN`, strictly excluding retinal muscle `PS349`)** to bilateral active antennal positioning that feeds live head-frame angles into olfactory and auditory transduction.
- **Closed-Loop 3D Labellum & Kendall Peel-Off `LTM` Pulvilli**: Supports physical 3D proboscis–substrate contact gating (`labellum_contact_mode="closed_loop"`) and directional Kendall peel-off `LTM` tarsal pulvillus adhesion, alongside `~485 µN` `TTMn` escape jumps and 5-zone Seeds grooming.

---

## 9. Native 3D Ethology Arena (`FlyArena3D`) & Two-Fly Social Dyad (`TwoFlyDyad`)

`flynet.worlds` provides zero-dependency pure-NumPy closed-loop 3D ethology environments tailored directly to `FlyNet`'s sensory and motor ports:

- **`FlyArena3D` (`worlds/arena_3d.py`)**:
  - **Vectorized `<1.2 ms` RGB+UV Raycaster**: ROI-culled 4-channel `float32` panoramic raycaster (`panoramic_240`, `spherical_360`, `flat_screen`, default `48 × 96 × 4`) plus a 15-ray 3-ocelli (`[L, C, R]`) `Rh2 + UV` dorsal luminance cone.
  - **3D Scene & Plume Physics**: Analytic `VisualLandmark` bars/cylinders/spheres (including ballistic or constant-`l/v` looming predators), `FoodPatch` mounds with 3D advection–diffusion Gaussian odor plumes (Method-of-Images ground reflection, Demir spatial intermittency, bilateral osmotropotaxis gradients, evaporative humidity domes, and 6-leg tarsal + labellar gustation), and super-Gaussian `ThermalZone` gradients.
- **`TwoFlyDyad` (`worlds/social_dyad.py`)**:
  - Couples two independent living `FlyNet` organisms inside a shared `FlyArena3D` across 4 causal channels every step: (1) analytic 3D conspecific body + extended-wing ellipsoid silhouettes, (2) phase-continuous `16 kHz` `WingBioacousticsSynth` pulse (`250 Hz`, `35 ms` IPI) / sine (`160 Hz`) / flight (`200 Hz`) wing song with single-pass Bennet-Clark `(r_0 / max(r, r_0))^3` dipole attenuation onto `±45°` stereo aristae, (3) downwind-advected volatile `cVA` vs contact-gated (`≤ 4.0 mm`) cuticular hydrocarbons (`7,11-HD`, `7-T`) and leg touch (`≤ 3.5 mm`), and (4) soft 3D body exclusion (`d_min = 2.5 mm`) with live Male–Female courtship/copulation acceptance vs Male–Male `Tk`/`aIPg` aggression escalation.
  - Both `FlyArena3D` and `TwoFlyDyad` provide deterministic PCG64 RNGs and strictly pickle-free `.npz` `save()` / `load()` serialization with `0.0` drift.

---

## 10. Wet-Lab Perturbation: 3-State Optogenetics & Virtual Pharmacology

- **Biophysical 3-State Opsin Photocycle (`optogenetics.py`)**: Exact closed-form `2 × 2` Sylvester matrix-exponential integration of the `Closed → Open → Desensitized → Closed` Markov photocycle (`CsChrimson`, `ChrimsonR`, `ChR2`, `ReaChR`, `GtACR1`, `GtACR2`, `NpHR`, `TrpA1`, `Kir2.1`, `Shibire`), skewed rhodopsin action spectra `S(λ)` with β-band cross-talk, Inagaki et al. (*Nat. Methods* 2014) Beer–Lambert intact dorsal cuticle + neuropil attenuation, optical head-capsule heating (`τ_heat = 800 ms`, coupled live to peripheral thermoreceptors and CNS `Q10`), and direct ohmic conductance staging (`GtACR1/2` bound to live `E_Cl`, immune to synaptic blockers).
- **Virtual Pharmacology (`pharmacology.py`)**: Hill dose-response kinetics and exponential wash-in/wash-out perfusion (`fly.apply_drug` / `fly.washout`) across 7 canonical compounds: `TTX` (`Para`/`I_NaP`, `IC50 = 10 nM`), `picrotoxin` (`Rdl` `1.5 µM` & `GluClα` `40 µM`), `Cd2+` (`Cav1/2` `20 µM` with `2.2`-power release cooperativity & `Cav3` `50 µM`), `3-IY` (`pale` DA synthesis, `500 µM`, floor `0.08`), `mecamylamine` (`nAChR`, `5.0 µM`), `octopamine` (`EC50 = 10 µM`), and `5-HT` (`EC50 = 10 µM`).

---

## 11. Additive `schema_version = 2` Checkpoints & Win32-Safe GPU Acceleration

### Additive `schema_version = 2` `.npz` Checkpoint Contract (`0.0` Drift)
- `FlyNet.save(path, compressed=False)` writes strictly numeric/UTF-8 NumPy arrays guaranteed to load under `np.load(..., allow_pickle=False)` with `meta__schema_version = 2`, `meta__flynet_version = "1.4.0"`, and `meta__sex` (`"male"` or `"female"`).
- **Complete State Coverage & Additive `v1.4.0` Extensions**:
  - Preserves all core namespaces (`meta__*`, `eng_t__*` / `eng_ext__*` / `eng_rng__*`, `dend_m/t__*`, dynamic-only `mb_m/b__*`, `pan_m/p__*`, `glia_m/t__*`, `visc_m/t__*`, `pep_m/t__*`, `pharm__*`, `hh_m/t__*`, all 5 input ports `in_*`, and `out_body__`).
  - **`ind__*` (`108 B` Cross-Seed Individuality)**: Stores `ind__seed`, `ind__cfg_version`, and `ind__cfg__*`; on `fly.load(...)`, any seed/config mismatch deterministically regenerates the exact individualized connectome/biophysics and refreshes derived engine/glia/peptide caches *before* restoring dynamic tensors.
  - **`snm__*` (3D Spatial Neuromodulation)**: Persists the `(3424, 4)` concentration field, `eg_barrier`, `nos_rate_hz`, transporter scales, and step counters.
  - **Backward-Compatible Viscera Extension Vectors**: Strictly preserves `len(visc_t__state_vec) == 94` (identical to `v1.3.0`) while appending dedicated additive vectors `visc_t__sez_cpg_vec` `(12,)`, `visc_t__immune_ee_jh_vec` `(22,)`, and `visc_t__female_repro_vec` `(6,)`.
- **Verified Parity & Compatibility**: Bit-for-bit **`0.0` drift on CPU** across prime non-multiple steps (including cross-seed `individual_seed` loads, `enable_spatial_neuromod=True`, `sex="female"`, `25 µs` HH, pharmacology, optogenetics, and MuJoCo loops; uncompressed and `compressed=True`), exact `0` spike drift on CUDA, and seamless backward-compatible auto-migration of `v1.3` and legacy `v1.2` (`55`-element viscera vector, `B=4 → B=8` dendrites) checkpoints.

### Win32-Safe GPU Execution & Speedups
- **Win32 CUDA TorchScript/NVFuser Protection**: Centralized 5-flag TorchScript/NVFuser guard at `flynet` import time; `_fused_mb_5zone_edge_cascade` and `SpatialNeuromodulatorGrid` run in preallocated zero-allocation eager Python + optional Win32-safe `torch.cuda.CUDAGraph` replay (eliminating Windows 2nd-call NVFuser hangs).
- **Zero-Sync Hot Path**: Eliminates inner-loop GPU→CPU `.item()` pipeline stalls via GPU-side telemetry accumulation, batched 1-transfer 106-channel ORN conductance injection, batched visceral/peptide updates, precomputed `sync_plastic_weights` LUTs, compact COO gap-junction `index_add_`, Win32-safe `CUDAGraph` capture on Mushroom Body, Glia, and 3D Spatial Neuromodulation kernels, and **`~48×` faster vectorized `int64` `tri_to_branch_pos` dendrite initialization**.

---

## 12. Multi-Scale Preset Architecture

All three presets expose the **exact same `FlyNet` Python API, sensory ports, sexual dimorphism, individuality, 3D spatial neuromodulation, pharmacology/optogenetics rigs, motor schema, checkpoint contract, and telemetry fields**:

1. **`full_malecns` (`164,587` neurons, `7,733,297` `w_tri` + `64,813` `Ort` edges)**: Complete intact connectome including all `4,109` photoreceptors, `93,493` EM optic-lobe cells, and all `2,998` real SWC 8-branch dendrites (`~1.11 GB` peak CUDA VRAM with `25 µs` HH + `B=8` trees).
2. **`fast_75k` (`71,094` neurons, `4,681,419` `w_tri` edges)**: Full EM central brain, Mushroom Body (`51,085` `KC → MBON`), Central Complex, intact neck connective, VNC, and `2,918` SWC 8-branch dendrites driven by the analytical anisotropic compound-eye retina onto native `9,129` EM VPNs.
3. **`lite_6k` (`9,075` neurons, `329,760` `w_tri` edges)**: Anatomically verified canonical subcircuit retaining all visual `LC`/`MeTu`/`TuBu` feature streams, `ER1–6` multi-cue compass rings, `LHON` valence relays, `aPN1`/`vPN1` auditory song circuits, `DN–DN`/`AN` coordination hubs, sparse MB (`11,883` `KC → MBON`), `FC2`/`hDeltaB`/`PFNa` navigation, SWC 8-branch dendrites, and all 14 leg/wing/proboscis/neck/antennal VNC CPG & motor pools.
