# FlyNet Architecture Deep Dive (`v1.5.1`)

This document details the biological, anatomical, biophysical, biomechanical, and software architecture of **`FlyNet` v1.5.1** — a single-specimen whole-organism *Drosophila melanogaster* simulator grounded in the Janelia **`MaleCNS v1.0`** electron-microscopy connectome (`SCHEMA v5`: `164,587` traced neurons, `6,901,264` co-transmitting chemical CSR edges + `64,804` photoreceptor `Ort` edges + `49,448` dendritic / `140` SIZ / `7` rectifying order-independent `ShakB` gap-junction entries), `2,998` real 3D SWC 8-branch dendritic skeletons (`DENDRITE_CACHE_SCHEMA_VERSION = 2`), **15-compartment** Mushroom Body subcellular dopamine/Ca²⁺ isolation (with scalar RPE/MVP2/US→DAN bypasses removed), central/VNC `GluClα` glutamate inhibition, dual-pool `Unc13A`/`Unc13B` STP (`stp_x_floor = 0.22`), clean-air ORN kinetics (`g0_base ~ 0.11 nS`), 15 VNC premotor hemilineages partitioned by `soma_neuromere`, calibrated low-armature MuJoCo leg mechanics, and species-pure *D. melanogaster* optics (`enable_male_love_spot = False` default, 2-row DRA).

For the full 12-domain targeted audit and honest recalibration of legacy `B1–B24` benchmarks, see **[`docs/BIOLOGICAL_AUDIT.md`](BIOLOGICAL_AUDIT.md)** and **[`docs/VALIDATION.md`](VALIDATION.md)**. For the post-`v1.5.1` 6-hour autonomous sensorimotor run (motor upgrades, full-scale `fast_75k`/`full_malecns` learning, Site 3 comparison, zero-bypass `B1–B24` re-audit, and RTX 3080 profiling), see **[`docs/GOAL_6H_REPORT.md`](GOAL_6H_REPORT.md)** and the game-independent adapter in [`examples/sensorimotor_adapter/session.py`](../examples/sensorimotor_adapter/session.py).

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

    subgraph BRAIN["MaleCNS v1.0 Brain (SCHEMA v5, Individuality + Sex Overlay)"]
        OL["Graded & Spiking Optic Lobe (93,493 cells, 4-Layer LPi GluCla, LC11/15/18, HS/VS EC)"]
        MB["15-Comp MB (4,064 KCs, 51,085 KC->MBON, MVP2 Gating, FBN RPE, LTM/ARM Triage) + LH"]
        CX["CX 4-Cue Compass -> PFNd/v-hDeltaB, FC2 Homing, PFL2/PFL3 -> LAL010 -> DNa02/03"]
        PHYS["3-Comp Viscera, SEZ CPG, EE/Toll-IMD/Nemuri/JH-20E, 4-Glia/ER5 Sleep, 3D Spatial NM"]
    end

    subgraph NECK["Intact Neck Connective (Mean Delay 3.739 ms)"]
        DN["1,314 DNs (DN-DN Lateral Shunt, GF/LC6/DNp09 Choice, Sex fru/dsx Circuits)"]
        AN["1,846 ANs (5-ch Behavioral-State Broadcasts) & 533 Sensory Ascending"]
    end

    subgraph BODY["VNC & 0.820 mg Biomechanics / 3D Arena"]
        VNC["VNC Premotor + 387 Leg MNs (Hill fL*fV) + 20 kHz dSA/Weis-Fogh + 44-Neck_MN"]
        MJ["MuJoCo 0.820 mg Body / FlyArena3D / TwoFlyDyad (RGB+UV Raycaster & 1/r^3 Song)"]
        FECO["4,147 FeCO + Purified Tr/f/tiCS Load-Swing + 10-Site Bristles & 5-Zone Grooming"]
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

## 2. Single-Animal `MaleCNS v1.0` Connectome (`SCHEMA v5`)

`FlyNet` builds directly on the intact single-specimen **`Janelia MaleCNS v1.0`** connectome (`CACHE_SCHEMA_VERSION = 5`), eliminating cross-specimen neck stitching while recovering critical weak synapses and exact cell-by-cell E/I balance (see §12 for `v1.5.1` delta details):

| Anatomical / Compiler Metric | `full_malecns` (`SCHEMA v5`) |
| :--- | ---: |
| Total traced neurons | `164,587` (`92,399` graded / `72,534` spiking) |
| Chemical CSR entries (`w_tri_nnz`, `P5+` weak-edge rescue) | `6,901,264` |
| Dedicated photoreceptor `Ort` companion CSR (`w_ort_nnz`, `τ = 1.6 ms`) | `64,804` |
| Plastic `KC → MBON` edges (`km_plastic_edges`) | `51,085` |
| Axo-axonic `KC → DAN` edges (`w_kc_dan_nnz`) | `64,183` |
| `DAN → KC` / `DAN → MBON` / `DAN ↔ DAN` edges | `21,598` / `2,215` / `212` |
| `KC → KC` lateral `mAChR-B` edges | `33,247` |
| Intact `DN` / `AN` / Sensory Ascending (`DN → VNC` edges) | `1,314` / `1,846` / `533` (`104,950` edges, mean `3.739 ms`) |
| Per-cell, per-NT E/I conductance conservation (`ei_conservation_log_mae`) | `0.0278` (`~10×` lower E/I error vs uniform scaling) |
| Median polyadic presynaptic fanout (`median_poly_fanout`) | `6.90` postsynaptic sites per T-bar |
| Expanded `ShakB` gap junctions (dendritic ohmic / SIZ ohmic / rectifying) | `49,448` / `140` / `7` |

### `P5+` Weak-Edge Rescue & Per-Cell / Per-NT Conductance Conservation
- Rather than truncating all low-count edges globally, `SCHEMA v5` applies a **`P5+` weak-edge rescue policy** preserving functionally critical sparse projections (notably `51,085` `KC → MBON` and `64,183` `KC → DAN` Mushroom Body pathways) while bounding `w_tri_nnz` to `6.90M`.
- Unresolved sub-threshold synapse weight is restored via asymmetric per-neuron, per-neurotransmitter multipliers `kappa_cons_{exc, gaba, glucl}` clamped to `[1.0, 2.5]`, conserving each cell's true E/I conductance ratio (`ei_conservation_log_mae = 0.028`).

### Expanded `ShakB` Electrical Gap-Junction Atlas
- Includes desynchronizing `DLMn` flight motor-neuron pairs (Hürkey et al., *Nature* 2023), optic-lobe wide-field `VS`/`HS`/`DCH`/`VCH`/`V1` networks, `T4`/`T5` local motion layers, Central Complex `EPG`/`Δ7` ring coupling, and Giant Fiber `DNp01 → TTMn/PSI` rectifying `ShakB(N+16)/ShakB(L)` junctions (synthetic `1,296` VNC leg MN electrical pairs removed in `v1.5.1`).
- Executed via compact COO edge buffers (`_gap_d_row`, `_gap_d_col`, `_gap_d_val`) with `index_add_` (`~9.65×` faster on CUDA than `164k × 164k` cuSPARSE SpMV while matching CSR within `<= 1e-3`).

---

## 3. 5-Kinetics Receptors, `O(N)` Polyadic Quantal Release & `Para` Isoforms

### 5-Kinetics Fast Synaptic Receptor Split
`MaleCNSEngine` resolves five biophysically distinct fast synaptic receptor conductances (plus slow `GABA_B`, `DmGluRA`, `mAChR-A/B`, and `dNR1/dNR2` NMDA):

| Receptor Channel | Decay `τ` (`23 °C`) | Reversal / Mechanism |
| :--- | ---: | :--- |
| **Fast `nAChR`** (`Dα1–4/Dβ1–3`) | `2.0 ms` | Fast depolarizing `Na+/K+` (`0 mV`), dominant on Giant Fiber & rapid sensory relays |
| **Slow `Ca2+`-permeable `nAChR`** (`Dα5–7`) | `8.5 ms` | Prolonged cholinergic envelope (`0 mV`) with fractional postsynaptic `Ca2+` influx (`ca_frac_ach`) |
| **Photoreceptor `Ort` (`HisCl1`)** | `1.6 ms` | Dedicated companion CSR (`w_ort_gpu`, `64,804` edges on `full_malecns`), decoupled from `7.5 ms` `Rdl` and spared by picrotoxin |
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

## 5. Biophysical Sensory Front-Ends, Color Constancy & Optic-Lobe Circuits

- **Compound Eye, `Dm9` Color Constancy & Optic-Lobe Streams (`vision.py`)**: Exact anisotropic corneal point-spread function (`5.2°` equatorial / `3.9°` frontal acute zone), sex-dimorphic dorsal-frontal love spot (`3.2°` acceptance angle, `1.41×` photon catch in `sex="male"`; disabled for uniform female optics in `sex="female"`), `30,000`-microvillus `PIP2`/`Ca2+` phototransduction, Kirschfeld asymmetric 6-ommatidia `R1–R6` neural superposition, `70:30` `Rh3–Rh6` color opponency with multi-columnar **`Dm9` von Kries illuminant-invariant color constancy**, `DRA` Malus's-law sky polarization, a **dorsal UV/Green chromatic skylight-gradient analyzer** feeding the 4th Central Complex compass cue, expanded lobula columnar feature detectors (`LC4`, `LC6`, `LC16`, `LC15`, `LC18`, `LC11`, `LC12`, `LC10a–e`, `LPLC2`), segregated anterior visual streams (`MeTu1–4 → TuBu01–10 → ER*`), and `Rh2 + UV` dorsal ocelli (`OCG`/`OCC`/`DNp28`).
- **Active Stereo Hearing & Song IPI Tuning (`audition.py`)**: `32 kHz` RK2 Nadrowski–Albert–Göpfert active Hopf arista oscillators (`Q10 = 1.95`, `5-HT`/`OA`/flight corollary gating, and active 13-`aMN` antennal-angle projection) driving `JO-A..F` (push–pull acoustic, `3D 1g` graviception, head-frame relative airflow, and antennal grooming), plus a `35 ms` species-specific courtship pulse-song IPI bandpass pathway through `aPN1` (`6` MaleCNS types) → `vPN1` → `pC1`.
- **Stereo Olfaction, Turbulent Plumes & Wet-Bulb Hygrosensation (`world_and_rl.py`)**: Bilateral `(2, 53)` `DoOR 2.0` glomeruli (`44` built-in odor profiles), `Or/Orco` PKC-S289 sensitization + Weber–Fechner adaptation vs non-adapting `Ir8a/Ir25a` acid/amine channels, adult `JH`-modulated `Or47b` sensitivity, 20-sensillum `V_TEP` ephaptic inhibition, Demir intermittent turbulent odor plumes with `1–3 ms` cross-wind inter-antennal propagation lag, 5-organ 8-chemical taste (`OBP49a` bitter-on-sweet & `NOMPC` hardness gating), and Stull wet-bulb evaporative cooling across `VP1m/VP2/VP3/VP4/VP5`.

### `LPi` `GluClα` Opponent Flow, `LC11` Small-Object Surround, Binocular `HS`/`VS` & Non-Shunting Saccade Efference Copy (`vision.py`)
- **Revived `T4` ON-Motion & Explicit 4-Layer COBA `LPi` 3-Level `GluClα` Opponency** (Mauss et al., *Cell* 2015; Ammer et al., *Nat. Neurosci.* 2023): Recalibrated `T4a–d` graded ON-motion (`_sig(v_t4, -61.0, 2.0)`) pairs with `T5a–d` OFF-motion to drive explicit 4-layer COBA `LPi` graded states (`v_lpi` `(2, 4, 721)`, representing `LPi1-2`/`LPi2-1`/`LPi3-4`/`LPi4-3`, `E_L = -54 mV`, `E_GluCl = -74 mV`, dark-calibrated equilibrium `r_lpi_eq`). Scaled live by `engine.pharm_glucl_avail`, three-level opponency executes exclusively on `LPTC` rows (sparing `LPLC2` radial looming): (1) presynaptic `LPi → T4/T5` terminal subtraction, (2) reciprocal `LPi ↔ LPi` sharpening, and (3) Ohm's-law-balanced postsynaptic `LPi → HS/VS/H2` `GluClα` dendritic hyperpolarization (`g_glucl_nS`, zero `g_inh_nS` crosstalk), paired with clean cardinal `HS` (`T4a/T5a` vs `T4b/T5b`), `H1/H2` (`T4b/T5b` vs `T4a/T5a`), and `VS` (`T4d/T5d` vs `T4c/T5c`) weights. Achieves `DSI ~ 1.0`, `83.5%` counterphase flicker suppression, clean `10 µM` picrotoxin sparing, and full `250 µM` picrotoxin blockade (`IC50_GluCl = 40 µM`).
- **Oriented `Rdl` Flanking Surround on `LC11`** (Keleş & Frye, *Curr. Biol.* 2017; Tanaka & Clark, *Curr. Biol.* 2020): Precomputed vertical and horizontal flanking hex kernels (`W_li_lc11_v`, `W_li_lc11_h`; inner radius `~3.9°`) combine with wide-field motion and `engine.pharm_rdl_avail` (`IC50_Rdl = 1.5 µM`) to yield a sharp `8–15°` dark-spot peak, complete wide-bar (`>= 45°`) and moving-background suppression, clean dissociation from `LC15` (wide bars) and `LC18` (`~4°` spots), and selective wide-bar unmasking under `10 µM` picrotoxin.
- **Binocular `HS`/`VS` Optic-Flow Decomposition & Non-Shunting Saccade Efference Copy** (Krapp & Hengstenberg, *Nature* 1996; Kim, Fitzgerald & Maimon, *Nat. Neurosci.* 2015; Kim et al., *Cell* 2017): Opponent null-direction hyperpolarization yields odd-symmetric yaw (`R_yaw = 0.5*(ΔV_R - ΔV_L)`) cleanly separated from even-symmetric forward thrust (`T_fwd = 0.5*(ΔV_R + ΔV_L)`) with zero yaw bleed into `VS`, while retinotopic `VS` pitch-to-roll tuning spans `-75°..+105°`. During voluntary turns (`saccade_omega_ec_rad_s`), gain-matched dendritic current injection (`I_ec` scaled by cell `g_ld` with minimal `g_inh_ec <= 1.2 nS`) cancels self-generated visual reafference without shunting out superimposed bidirectional external perturbations.

---

## 6. Higher-Order Associative Learning, 4-Cue CX Navigation & Action Selection

### 5-Zone Mushroom Body & Lateral Horn Convergence (`mushroom_body_5zone.py`)
- Strict `(n_kc, 5)` subcellular compartmental dopamine & `Ca2+` isolation across `51,085` plastic `KC → MBON` and `64,183` `KC → DAN` edges (`4,064` KCs, `97` MBONs, `340` DANs, `2` zone-resolved `APL`, `2` `DPM`).
- Supports forward `CS → US` `Dop1R1` LTD, backward `US → CS` `Dop1R2/IP3R` relief LTP, **`CS2 → CS1` second-order conditioning** via `MBON → FBN → DAN` prediction-error routing, **Felsenberg parallel extinction without erasure** with spontaneous recovery, **`1–5 s` trace conditioning**, **multimodal `KCγ-d`/`KCα/β-p` ABA context renewal**, spaced-vs-massed `Csw/pERK/CREB → Orb2` LTM vs `Radish` ARM consolidation (gated by `20E` ecdysone and metabolic `ATP`), Stage-3 `8 Hz` `KC+DPM` sleep replay, and **Lateral Horn (`LHON` approach/avoidance + `CRE/SMP/LHCENT`) innate-vs-learned valence convergence**.

### `MVP2` Hunger-Conflict Gating, Adult `FBN` Rescorla–Wagner `RPE` & Metabolic LTM/ARM Triage (`mushroom_body_5zone.py`)
- **Valence-Selective `MBON11` (`MVP2`) Hunger-Conflict Gating** (Perisse et al., *Neuron* 2016; Sayin et al., *Neuron* 2019; Siju et al., *Curr. Biol.* 2020): `api.py` forwards live visceral `hunger_drive`, `dnpf_level`, and `energy_reserve` to `mb.step_1ms()`. Satiety drives `PPL101 (MP1)` tonic/fast `Dop2R` inhibition onto `MBON11`, whereas hunger/`dNPF` suppresses `MP1` and boosts odor-gated `MBON11` excitability (`~2×`), selectively shunting avoidance `M4`/`M6` outputs (`MBON01–05`, `MBON24`, `MBON29`, `MBON30`, sparing approach `MBON06/14/18/19`) via `Rdl`/GIRK to flip conflicted odor valence toward risk-tolerant approach (reverted by `MBON11` `GtACR1` silencing or `Rdl` block).
- **Adult `MBON → FBN → DAN` Rescorla–Wagner `RPE = US - V_pred`, Kamin Blocking & Omission** (Eschbach et al., *Nat. Neurosci.* 2020; Felsenberg et al., *Cell* 2018): Resolves distinct adult feedback interneurons across all 3 presets — inhibitory blocking FBNs (`CRE042`, `LHCENT3`, `CRE055`), excitatory `PAM` second-order hubs (`SMP108`, `CRE011`, `SMP177`), and excitatory `PPL1` omission hubs (`SMP353`, `SMP354`, `CRE027`) — while expanding `dan_ppl1_ext_mask` with `PPL102` (`γ2α′1`) and separating non-SOC reward `PAM` drive (`pam_nonsoc_fast_hz`). Fast-medium prediction traces (`v_app_block`/`v_avd_block`, `τ = 240 ms`) recruit inhibitory FBNs plus a causal presynaptic `GABA_B` axonal brake (`dan_rpe_brake`) onto same-valence DANs during expected compound `CS1+CS2+US` trials (Kamin blocking without perturbing second-order conditioning), while unreinforced `CS1` elicits negative `RPE < 0`, recruiting `PPL101/102/105` and pausing `PAM`.
- **Starvation `Orb2`/`ARM` Triage & Fed-Sleep vs Starved-Awake Consolidation Switch** (Plaçais & Preat, *Science* 2013; Chouhan et al., *Nature* 2021): Visceral energy depletion gates `g_metab = atp_ltm_gate · σ((energy_reserve - 0.28)/0.045)` to shut down `0.15 Hz` `MP1` oscillations, `CREB`, and de novo `Orb2` prion nucleation while preserving pre-formed LTM and unmasking energy-cheap `Radish` `ARM` (with `DPM` spared during `fly.rest()`). Subtype-resolved `KCa'b'-ap` (`ap1/ap2`) vs `KCa'b'-m` masks inside `_fused_mb_5zone_edge_cascade` (eager Win32 `CUDAGraph`-capturable, zero host syncs) enforce fed sleep-dependent `KCa'b'-ap` consolidation versus starved-awake `dNPF`-driven `KCa'b'-m` sleep-bypass consolidation.

### 4-Cue Central Complex Compass, `PFL2`/`PFL3` Goal Steering & Sucrose Path-Integration Homing (`pan_cns_plasticity.py`)
- **4-Cue Compass Fusion & Airflow Vectors**: Combines visual landmarks (`ER2`/`ER4d`/`ER3`), skylight linear polarization (`ER4m`), head-frame wind (`ER1_a/b/c`), and the **dorsal UV/Green chromatic skylight gradient** (`sky_grad_degree`/`sky_grad_angle_rad`) onto the `50`-neuron `EPG` ring attractor with rotational `PEN` + `ExR2` anti-Hebbian plasticity, dynamic cue reweighting (`telemetry.cx_cue_weights_vis_pol_wind`), persistent self-sustaining darkness ring bump with `~3°/s` OU drift, and **`PFNa → hDeltaC → FC2`** allocentric airflow vector memory.
- **Live `PFL3_L/R` Cosine Goal Comparator & `PFL2` `180°` Anti-Goal Brake** (Mussells Pires, Abbott & Maimon, *Nature* 2024; Westeinde et al., *Nature* 2024): Exact PB–FB anatomical alignment (`+10.54°` zero-point offset) and zero-sync GPU unit-phasor coincidence between `EPG` (`46` cells) and `FC2` (`92` cells) drive `PFL3_L/R` (`24` cells, sinusoidal goal-error fit `R² ~ 0.985`) → contralateral `LAL010` + push–pull `LAL121/126` `GluClα` → `DNa02`/`DNa01`/`DNb01` steering, while `PFL2` (`12` cells) peaks at `180°` anti-goal to excite bilateral `DNa03`, brake `DN_forward` (`-40%`), and boost turn gain (`~1.5×`). A strict goal gate (`γ_goal = 0` whenever no `FC2` bump is active) guarantees exact `0.0` drift on non-goal episodes.
- **4-Quadrant `PFNd`/`PFNv → hDeltaB` World-Centric Velocity Integration & Sucrose Path-Integration Homing** (Lyu, Abbott & Maimon, *Nature* 2022; Kim & Dickinson, *Curr. Biol.* 2017; Behbahani et al., *Curr. Biol.* 2021): Under a single CW-positive Arena/CX coordinate contract, heading-modulated `PFNd_L/R` (`±45°`, axo-axonic) and `PFNv_L/R` (`±135°`, dendritic `+180°` shift) phasors sum onto `hDeltaB` (`19` cells) to track world-centric traveling direction invariant to body heading (`MAE ~ 7.3°`). Tasting sucrose (`sugar >= 0.25`) rapidly re-zeros `home_vec_xy` (`τ = 25 ms`) and charges `pi_food_memory` (`τ = 45 s`); off-food excursions past `||home_vec_xy|| >= 0.28` automatically activate `pi_homing_active` and project `-H/||H||` onto `FC2` for closed-loop return in `FlyArena3D`.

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
- **Closed-Loop 3D Labellum & Kendall Peel-Off `LTM` Pulvilli**: Supports physical 3D proboscis–substrate contact gating (`labellum_contact_mode="closed_loop"`) and directional Kendall peel-off `LTM` tarsal pulvillus adhesion, alongside `~485 µN` `TTMn` escape jumps.

### Somatotopic Mechanosensory Bristles, Purified Leg Campaniform Sensilla & Seeds Grooming Hierarchy (`world_and_rl.py`, `mujoco_body.py`, `vnc_motor.py`)
- **Purified 3-Segment Leg Campaniform Sensilla (`TrCS`, `fCS`, `tiCS`) & Unloading-Triggered Swing** (Zill et al., *J. Neurophysiol.* 2012, 2015; Dallmann et al., *Proc. R. Soc. B* 2017): Dynamic runtime filtering strips `121` wing/neck/haltere `SApp`/`SNpp20/24/34` contaminants from `ch7` `cs_load` (`24` pure leg CS in `lite_6k`, `60` in `fast_75k`, zero cache rebuild). Physiological scaling (`K_cs = 2.8 µN`, matched to the `0.820 mg` / `8.04 µN` adult fly) drives `TrCS`/`fCS` positive stance torque reinforcement (`Tr_dep`/`Ti_ext` boost, loaded `Tr_lev` attenuation) and `tiCS` unloading transients (`F_n < 0.38 F_pk`, `-dF/dt > 0.25 R_ul`) that trigger stance-to-swing in `~21 ms` (ablatable via `body_port.enable_cs_feedback = False` on both `MuJoCoFlyBodyPort` and `HeadlessVNCMotorPort`).
- **Strict 5-Zone Seeds Grooming Hierarchy, Nested CPG Syntax & `T2` Thorax Cleaning** (Seeds et al., *eLife* 2014; Mueller et al., *PLoS Comput. Biol.* 2019; Ravbar et al., *eLife* 2021): Full anterior (`DNg62`/`DNge078`/`DNg11`/`DNg12_{a..h}`) vs posterior (`DNp13`/`DNb01`/`DNg27`) grooming DN resolution (strictly decoupled from walking rates) integrates all 5 `body_dust_5` zones (`eyes_head > antennae > abdomen > wings > thorax`) with winner-take-all anterior-to-posterior suppression, live inhibitory shunting of posterior grooming DNs during anterior cleaning, nested `6.2 Hz` fast stroke / `0.46 Hz` sweep-vs-leg-rub CPG bout alternation, and `T2` middle-leg recruitment for thorax/notum grooming (`>= 3` anchor legs maintained).
- **10-Site Bilateral `bristle_touch` Aimed-Leg Scratching & Corfas–Dudai Habituation** (Vandervorst & Ghysen, *Nature* 1980; Corfas & Dudai, *J. Neurosci.* 1989): Phasic-tonic `NOMPC` transduction across 10 bilateral sites (`eye_head`, `antenna`, `notum`, `wing_margin`, `abdomen` L/R; automatic `lite_6k` fallback) feeds a `25 ms` causal latency FIFO executing ipsilateral aimed-leg wipes (`eye/antenna → T1`, `notum → T2`, `wing_margin/abdomen → T3`) under pentapod stance anchoring, routes high-impact jolts to escape DNs (`DNp01/02/04/11`), and implements site-specific habituation (`τ_rec = 18 s`) with heterotypic dishabituation.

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
- `FlyNet.save(path, compressed=False)` writes strictly numeric/UTF-8 NumPy arrays guaranteed to load under `np.load(..., allow_pickle=False)` with `meta__schema_version = 2`, `meta__flynet_version = "1.5.1"`, and `meta__sex` (`"male"` or `"female"`).
- **Complete State Coverage & Additive `v1.4.0` / `v1.5.0` Extensions**:
  - Preserves all core namespaces (`meta__*`, `eng_t__*` / `eng_ext__*` / `eng_rng__*`, `dend_m/t__*`, dynamic-only `mb_m/b__*`, `pan_m/p__*`, `glia_m/t__*`, `visc_m/t__*`, `pep_m/t__*`, `pharm__*`, `hh_m/t__*`, all 5 input ports `in_*`, and `out_body__`).
  - **`ind__*` (`108 B` Cross-Seed Individuality)**: Stores `ind__seed`, `ind__cfg_version`, and `ind__cfg__*`; on `fly.load(...)`, any seed/config mismatch deterministically regenerates the exact individualized connectome/biophysics and refreshes derived engine/glia/peptide caches *before* restoring dynamic tensors.
  - **`snm__*` (3D Spatial Neuromodulation)**: Persists the `(3424, 4)` concentration field, `eg_barrier`, `nos_rate_hz`, transporter scales, and step counters.
  - **Backward-Compatible Viscera Extension Vectors**: Strictly preserves `len(visc_t__state_vec) == 94` (identical to `v1.3.0`) while appending dedicated additive vectors `visc_t__sez_cpg_vec` `(12,)`, `visc_t__immune_ee_jh_vec` `(22,)`, and `visc_t__female_repro_vec` `(6,)`.
  - **Additive `v1.5.0` Circuit State Keys** *(all optional with exact backward-compatible defaults on legacy `v1.2`–`v1.4` loads)*:
    - `in_vis__v_lpi` `(2, 4, 721)` & `in_vis__r_lpi_eq` `(4,)`: explicit 4-layer COBA `LPi` voltage state & dark equilibrium.
    - `in_wld__bm_adapt_10`, `in_wld__bm_hab_10`, `in_wld__bm_prev_10`, `in_wld__bm_last_drive_10`: 10-site `NOMPC` bristle adaptation & Corfas–Dudai habituation state.
    - `out_body__cs_peak_force_6`, `out_body__cs_max_unload_rate_6`, `out_body__cs_swing_release_6`, `out_body__cs_tr_fe_ti_3x6`, `out_body__cs_feedback_enabled`, `out_body__groom_bout_phase_rad`, `out_body__bristle_drive_10`, `out_body__bristle_fifo_25x10`, `out_body__bristle_scratch_env_6`: leg Campaniform load/unloading traces, nested grooming bout phase, and aimed-scratch FIFO.
    - `pan_p__pfl_rates_3` `(3,)` & `pan_p__pi_food_state` `(2,)`: live `PFL3_L/R` & `PFL2` rate traces plus sucrose `pi_food_memory` & `pi_homing_active`.
    - `mb_b__v_app_block`, `mb_b__v_avd_block`, `mb_b__dan_rpe_brake` *(default `1.0`)*, `mb_b__pam_nonsoc_fast_hz`, `mb_b__fbn_block_rate_hz`, `mb_b__fbn_omiss_rate_hz`: `FBN` Rescorla–Wagner blocking & omitted-reward `RPE` buffers.
- **Verified Parity & Compatibility**: Bit-for-bit **`0.0` drift on CPU** across prime non-multiple steps (including cross-seed `individual_seed` loads, `enable_spatial_neuromod=True`, `sex="female"`, `25 µs` HH, pharmacology, optogenetics, `bristle_touch`/CS feedback, `LPi` opponency, `PFL2`/`PFL3` homing, and MuJoCo loops; uncompressed and `compressed=True`), exact `0` spike drift on CUDA, and seamless backward-compatible auto-migration of `v1.4`, `v1.3`, and legacy `v1.2` (`55`-element viscera vector, `B=4 → B=8` dendrites) checkpoints.

### Win32-Safe GPU Execution & Speedups
- **Win32 CUDA TorchScript/NVFuser Protection**: Centralized 5-flag TorchScript/NVFuser guard at `flynet` import time; `_fused_mb_5zone_edge_cascade` and `SpatialNeuromodulatorGrid` run in preallocated zero-allocation eager Python + optional Win32-safe `torch.cuda.CUDAGraph` replay (eliminating Windows 2nd-call NVFuser hangs).
- **Zero-Sync Hot Path**: Eliminates inner-loop GPU→CPU `.item()` pipeline stalls via GPU-side telemetry accumulation, batched 1-transfer 106-channel ORN conductance injection, batched visceral/peptide updates, precomputed `sync_plastic_weights` LUTs, compact COO gap-junction `index_add_`, Win32-safe `CUDAGraph` capture on Mushroom Body, Glia, and 3D Spatial Neuromodulation kernels, and **`~48×` faster vectorized `int64` `tri_to_branch_pos` dendrite initialization**.

---

- **All `LegPhysiology` Continuous Per-Leg Readout (`types.py`, `mujoco_body.py`, `vnc_motor.py`)**: Exposes continuous per-leg joint angles/velocities, `Ti_flex`/`Ti_ext` forces & net torque, S/I/F firing rates (`_ti_rate_ema`, saved/restored with `0.0` drift), ground force, `cs_load`, `feco_flex_activity`, and `muscle_fatigue` on `MotorOutput.leg_physiology` with **zero** virtual switches or thresholds inside `src/flynet/` (diagnostic switch fixture lives strictly in `experiments/phase2_motor/switch_fixture.py`).
- **Circuit 6 VNC `aPKC`/`FoxP` Operant Motor Self-Learning (`pan_cns_plasticity.py`)**: Discovers `13,244` non-occupied excitatory `DN → VNC_IN / MN_6leg` edges and `375` leg MNs (`lite_6k`), updating 3-factor eligibility-gated synaptic multipliers (`op_mult ∈ [0.5, 2.2]`) and bounded intrinsic MN threshold offsets (`op_vth_offset ∈ [-4, +4] mV`) purely from endogenous `PAM`/`PPL1` activity (`foxp_knockout` toggle for double dissociation; additive `0.0`-drift checkpoint keys).

## 12. Multi-Scale Preset Architecture

All three presets expose the **exact same `FlyNet` Python API, sensory ports, sexual dimorphism, individuality, 3D spatial neuromodulation, pharmacology/optogenetics rigs, motor schema, checkpoint contract, and telemetry fields**:

1. **`full_malecns` (`164,587` neurons, `6,901,264` `w_tri` + `64,804` `Ort` edges, `SCHEMA v5`)**: Complete intact connectome including all `4,109` photoreceptors, `93,493` EM optic-lobe cells, and all `2,998` real SWC 8-branch dendrites (`~1.11 GB` peak CUDA VRAM with `25 µs` HH + `B=8` trees).
2. **`fast_75k` (`71,111` neurons, `4,054,053` `w_tri` edges, `SCHEMA v5`)**: Full EM central brain, Mushroom Body (`51,085` `KC → MBON`, 15 compartments), Central Complex, intact neck connective, VNC, rescued `H1`/`l-LNv`/`HBeyelet`, and `2,918` SWC 8-branch dendrites driven by the species-pure *D. melanogaster* retina (`enable_male_love_spot=False`) onto native `9,129` EM VPNs.
3. **`lite_6k` (`13,500` neurons, `459,051` `w_tri` edges, `SCHEMA v5`)**: Anatomically verified canonical subcircuit retaining all `2,635` intact MaleCNS ORNs (53 glomeruli, authentic `ORN→ALPN` convergence), visual `LC`/`MeTu`/`TuBu` + calyx/LVIN, `ER1–6` multi-cue compass rings, `LHON` valence relays, `aPN1`/`vPN1` auditory song circuits, `DN–DN`/`AN` coordination hubs, 15-compartment MB (`14,293` `KC → MBON`), `FC2`/`hDeltaB`/`PFNa` navigation, `1,630` SWC 8-branch dendrites, and all 14 leg/wing/proboscis/neck/antennal VNC CPG & 15 premotor hemilineage pools.
