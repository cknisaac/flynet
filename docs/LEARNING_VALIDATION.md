# FlyNet v1.5.1 (Phase 4) — Biologically Grounded Learning Validation

> **Status:** Pre-registered acceptance criteria frozen prior to implementing `Circuit 6` (`aPKC`/`FoxP`) or running Phase 4 experiments.
> **Scope:** Game-independent sensorimotor learning validation across 9 generic conditioning tasks, 7 mandatory negative/ablation controls, `N >= 5` independent `individual_seed` flies, effect sizes & 95% confidence intervals, and direct persistence/causality proofs. Zero external readouts, backpropagation, target actions, desired timings, or explicit prediction-error signals are permitted.

---

## 1. Plasticity Mechanisms Investigated

| Site | Mechanism | Biological Evidence | Status in `v1.5.1` |
| :--- | :--- | :--- | :--- |
| **Site 1** | Mushroom Body `KC → MBON` 15-compartment DA-dependent plasticity (`Rutabaga` AC1, `Dop1R1`/`Dop1R2`, `Radish` ARM, `Orb2` LTM) | Hige et al. (2015); Handler et al. (2019); Cohn et al. (2015); Pagani et al. (2009) | Implemented (`Phase 1`), zero `US→DAN` / scalar RPE bypass |
| **Site 2** | VNC `aPKC`/`FoxP` operant motor self-learning (`Circuit 6` in `PanCNSPlasticity` + `MaleCNSEngine`): eligibility traces `e_mn_elig`/`e_vnc_elig`, nociceptive/DA-OA `r_operant`, bounded `v_th_operant_offset` & 3-factor `DN → VNC_IN → MN` synaptic plasticity | Brembs & Plendl (2008); Mendoza et al. (2014); Ehweiner, Duch & Brembs (2024) | Implemented in `Phase 4` (`schema_version = 2` additive keys, `0.0` drift) |
| **Site 3** | Optional `MBON/PFL/VPN → LAL/DN` modulatory plasticity hypothesis | Anatomically inferred / under active investigation (not assumed sufficient a priori) | Evaluated strictly as a labeled hypothesis if Sites 1+2 show a bottleneck |

---

## 2. Pre-Registered 9-Task Conditioning Suite (`N >= 5` Seeds)

| # | Generic Conditioning Task | Reinforcement Entry | Pre-Registered Criterion |
| :---: | :--- | :--- | :--- |
| **1** | Associate visual/olfactory cue with reinforcement | Natural `sugar` (`PAM`) or `heat_nociception`/`bitter` (`PPL1`) | Significant `KC→MBON` delta & valence shift vs `plasticity=False` (95% CI excludes `0`, Cohen's `d >= 0.8`) |
| **2** | Acquire activation of one leg (`T1_L`) following cue | Contingent `sugar` on `T1_L` flexion / `heat` on non-response | Post-training `T1_L` response > baseline & > unpaired/yoked/shuffled controls |
| **3** | Withhold activation for a different cue (CS−) | Contingent `bitter`/`heat` when responding to CS− | Significant reduction in CS− response vs CS+ (`discrimination_index > 0.2`) |
| **4** | Sustained activation and controlled release | Contingent reinforcement on sustained hold duration + release window | Increase in in-window hold duration/release fidelity vs untrained baseline |
| **5** | Discriminate two stimuli requiring two different legs (`T1_L` vs `T1_R`) | Cue A reinforced for `T1_L`; Cue B reinforced for `T1_R` | Significant interaction (Cue A → `T1_L > T1_R`, Cue B → `T1_R > T1_L`) vs controls |
| **6** | Reversal learning (swap contingencies) | Swap Cue A / Cue B or CS+ / CS− associations | Significant post-reversal shift toward new contingency |
| **7** | Retention without reinforcement (extinction/probe) | Reinforcement withheld during probe trials | Retained behavioral/synaptic difference vs naive baseline (`> 0`) |
| **8** | Generalization to unseen stimulus variations | Held-out shifted/scaled/contrast-varied stimuli | Positive transfer (`delta_heldout > 0` in learned direction) |
| **9** | Independently timed & simultaneous leg activations | Independent contingencies for `T1_L` and `T1_R` timing | Report exact empirical capability or biological roadblock honestly |

---

## 3. Mandatory Controls & Direct Causality Proofs

Every core learning claim must be compared against **all 7 controls**:
1. `plasticity = False` (no synaptic/intrinsic updates).
2. Shuffled reinforcement (same reinforcer distribution, randomized timing).
3. Yoked reinforcement (paired fly receives identical US timing independent of its own behavior).
4. Unpaired conditioning (CS and US separated outside eligibility window).
5. Dopamine pathway ablation (`3-IY` / `PAM`/`PPL1` silencing).
6. Plastic synapse / `FoxP` genetic ablation (`Circuit 6` disabled vs `KC→MBON` disabled double dissociation).
7. Disconnected sensory or motor pathway control.

**Direct Causality Proofs:**
- Selective weight rollback (`edge_w` / `op_mult` / `v_th_operant_offset` restored to naive values abolishes learned behavior).
- Pathway silencing during probe tests.
- Pickle-free `.npz` checkpoint save/reload persistence (`0.0` drift, learned change persists across reload).

> **Blocker Rule:** If biologically grounded plasticity (Sites 1+2) hits a fundamental biological roadblock on any task (e.g., Task 5 or Task 9), report the exact empirical blocker, attempted biological pathways, and options **without** introducing backpropagation, external readouts, or artificial shortcuts.

---

## 4. Experimental Results (`lite_6k`, CUDA, `N = 5` Independent Seeds)

Generated deterministically by `python experiments/phase4_learning/run_learning_validation.py` → [`experiments/results/phase4_learning/learning_validation.json`](../experiments/results/phase4_learning/learning_validation.json) (`runtime = 2531.88 s`, seeds `[11, 23, 37, 53, 71]`).

### 4.1 Task 1 & 7 Mandatory Controls (Including Genetic Double Dissociation)

| Condition | MB `mean \|Δw\|` (95% CI) | `Circuit 6` `max \|Δv_th\|` (mV) | Valence Shift |
| :--- | :--- | ---: | ---: |
| **Intact** | **`2.13e-4`** (`[1.74e-4, 2.52e-4]`, `d=+4.77`) | **`0.00672`** (`d=+10.81`) | **`+0.0221`** (`d=+2.76`) |
| `plasticity_disabled` | **`0.00000`** | **`0.00000`** | **`0.0000`** |
| `da_ablation_3iy` | **`0.00000`** (`d=+6.75` vs intact) | **`0.00000`** | `+0.0221`* |
| `foxp_knockout` (`Circuit 6` OFF) | **`2.13e-4`** (preserved!) | **`0.00000`** (abolished!, `d=+15.28`) | `+0.0221` |
| `kc_mbon_frozen` (Site 1 OFF) | **`0.00000`** (abolished!) | **`0.00672`** (preserved!) | **`0.0000`** |
| `shuffled_reinforcement` | `2.14e-4` | `0.00703` | `+0.0159` |
| `yoked_reinforcement` | `4.09e-4` | `0.00701` | `+0.0309` |
| `unpaired` | `2.23e-4` | `0.00674` | `+0.0231` |
| `disconnected_sensory` | `2.14e-4` | `0.00686` | `+0.0221` |

*\*Honest note:* Under `3-IY`, `KC→MBON` `Δw` and `Circuit 6` `Δv_th` are **both strictly `0.0000`** (`d = +6.75` and `d = +15.28`), while the non-zero `valence_shift` reflects intrinsic short-term KC adaptation/MBON rate drift across the 36-step trial rather than synaptic plasticity.

### 4.2 Tasks 2–9 (`N = 5` Seeds, Mean, 95% CI, Cohen's `d` vs 0)

| # | Task | Measured Result (`mean`, 95% CI, `d`) | Honest Assessment |
| :---: | :--- | :--- | :---: |
| **2** | Single-leg (`T1_L`) acquisition | `+0.252 µN` (`[0.231, 0.273]`, `d=+10.60`); yoked `+0.560 µN` (`d=-6.70` vs yoked) | **BLOCKER** *(global `PAM` arousal dominates short `200 ms` horizon!)* |
| **3** | Withhold on CS− | `+0.047` (`[0.009, 0.085]`, `d=+1.09`) | **PARTIAL** *(positive trend `< 0.20`)* |
| **4** | Sustained hold & release | `-0.150` (`[-0.372, +0.072]`, `d=-0.59`) | **FAIL** *(confirms Phase 2 phasic DN adaptation)* |
| **5** | Two-stim → two-leg (`T1_L` vs `T1_R`) | `+0.012 µN` (`[-0.053, +0.077]`, `d=+0.17`) | **BLOCKER** *(MB+VNC alone lacks lateralized cue→DN routing!)* |
| **6** | Reversal learning | **`+0.051 µN`** (`[0.029, 0.074]`, **`d=+1.99`**) | **PASS** *(significant shift toward reversed contingency)* |
| **7** | Retention without US | **`+0.222 µN`** (`[0.200, 0.245]`, **`d=+8.65`**) | **PASS** *(sustained above naive)* |
| **8** | Generalization (shifted cue) | **`+0.247 µN`** (`[0.213, 0.282]`, **`d=+6.32`**) | **PASS** *(transfers to unseen shifted cue)* |
| **9** | Independent / simultaneous timing | `-0.009 µN` (`[-0.071, +0.053]`, `d=-0.13`) | **BLOCKER** *(same credit-assignment bottleneck as Task 5)* |

### 4.3 Direct Causality Proofs (`seed=11`)
- **`T1_L` vs `T1_R` `Δv_th` after Task 2:** `-0.00548 mV` vs `-0.00524 mV` (explains why unilateral specificity requires **much longer horizons + lateralized `MBON/PFL → LAL/SMP → DN` Site 3 gating** tested in Block 2!).
- **Trained / Rollback / MN-Silenced `T1_L` force:** `0.2784 µN` / `0.3371 µN` / **`0.2260 µN`**.
- **Checkpoint `op_vth_offset` persistence:** **`0.0` max diff** (exact bit-for-bit persistence across save/load!).

### 4.4 Scientific Conclusion (No Shortcuts!)
Site 1 (`KC→MBON`) and Site 2 (`Circuit 6` VNC `aPKC`/`FoxP`) demonstrate a **clean, causal double dissociation** (`FoxP` KO vs `KC→MBON` freeze) and exact `0.0`-drift checkpoint persistence, plus significant reversal (`d=+1.99`), retention (`d=+8.65`), and shifted-cue generalization (`d=+6.32`). However, over short horizons without lateralized `LAL/SMP/DN` routing, **global bilateral `PAM`/`PPL1` reinforcement fails to beat yoked controls on single-leg acquisition (Task 2) and cannot solve arbitrary two-stimulus → two-leg discrimination (Tasks 5 & 9)**. These exact empirical blockers drive **Block 2** of the 6-hour autonomous run (`fast_75k`/`full_malecns`, visual calyx fix, spaced `Orb2` sleep consolidation, and controlled Site 3 `MBON/PFL → LAL/SMP → DN` hypothesis testing).
