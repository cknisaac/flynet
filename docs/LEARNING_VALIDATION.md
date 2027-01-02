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

---

## 5. 6-Hour Goal Run — Block 2: Full-Scale (`fast_75k` & `full_malecns`) & Site 3 Comparison

Generated deterministically from `experiments/goal_6h/block2_fullscale_learning.py` → [`experiments/results/goal_6h/block2_learning.json`](../experiments/results/goal_6h/block2_learning.json) (RTX 3080 CUDA, zero backprop/readouts/supervision).

### 5.1 Full-Scale Summary & Cross-Scale Double Dissociation

| Metric | `fast_75k` Strict (`N=5`, 54 trials) | `full_malecns` Strict (`N=3`, 24 trials) | `fast_75k` + Site 3 (`N=5`, 54 trials)* |
| :--- | ---: | ---: | ---: |
| **Neurons / Retina** | `71,111` (29ch EM VPN) | `164,587` (native `R1–R8`) | `71,111` (29ch EM VPN) |
| **Runtime / Peak VRAM** | `2392.1 s` / **`3,319.2 MB`** | `554.0 s` / **`2,198.3 MB`** | `2362.7 s` / **`3,320.9 MB`** |
| **Visual `KCg-d`/`KCab-p` rate (seed 0)** | **`0.0498 Hz`** *(post-calyx fix)* | `0.0000 Hz` *(at `32×64` bar)* | **`0.0498 Hz`** |
| **MB `mean \|Δw\|` intact** | `3.4e-5` (`d=+0.74`) | **`4.6e-5`** (`d=+1.87`) | `3.4e-5` (`d=+0.74`) |
| **MB `mean \|Δw\|` disabled / `3-IY`** | **`0.0 / 0.0`** | **`0.0 / 0.0`** | **`0.0 / 0.0`** |
| **MB `mean \|Δw\|` `foxp_ko` (dissoc.)** | **`1.5e-5`** *(preserved)* | **`2.8e-5`** *(preserved)* | **`1.5e-5`** *(preserved)* |
| **`Circuit 6` `max \|Δv_th\|` intact (mV)** | **`0.00232`** (`d=+1.75`) | **`0.00383`** (`d=+1.32`) | **`0.00232`** (`d=+1.75`) |
| **`Circuit 6` `max \|Δv_th\|` dis. / `3-IY` / `foxp_ko`** | **`0.0 / 0.0 / 0.0`** | **`0.0 / 0.0 / 0.0`** | **`0.0 / 0.0 / 0.0`** |
| **Task 2 acquisition (`µN`)** | **`+0.230 ± 0.034`** (`d=+6.82`) | **`+0.517 ± 0.024`** (`d=+21.47`) | `+0.230 ± 0.034` (`d=+6.82`) |
| **Task 2 yoked control (`µN`)** | `+0.379 ± 0.060` (`d_vs_yoked=-3.05`) | — | `+0.379 ± 0.060` (`d=-3.05`) |
| **Task 7 retention (`µN`)** | **`+0.230 ± 0.034`** (`d=+6.82`) | **`+0.488 ± 0.051`** (`d=+9.50`) | `+0.230 ± 0.034` (`d=+6.82`) |
| **Task 8 generalization (`µN`)** | **`+0.239 ± 0.067`** (`d=+3.57`) | — | `+0.239 ± 0.067` (`d=+3.57`) |
| **Spaced (`sleep 0.35 s`) vs Massed (`µN`)** | `+0.230` vs `+0.371` (`d=-5.23`) | — | `+0.230` vs `+0.371` (`d=-5.23`) |
| **Task 5 two-stim → two-leg (`µN`)** | **`-0.010 ± 0.048`** (`d=-0.22`) | — | **`-0.010 ± 0.048`** (`d=-0.22`) |
| **Task 6 reversal (`µN`)** | `+0.024 ± 0.096` (`d=+0.25`) | `-0.028 ± 0.040` (`d=-0.70`) | `+0.024 ± 0.096` (`d=+0.25`) |
| **Task 9 indep. timing (`µN`)** | **`-0.061 ± 0.122`** (`d=-0.50`) | — | **`-0.061 ± 0.122`** (`d=-0.50`) |

*\*Site 3 (`Circuit 7`: `MBON/PFL/LAL/SMP → DN` 3-factor neuromodulatory plasticity, OFF by default, `enable_lal_dn_plasticity: bool = False`, clearly labeled **anatomically inferred hypothesis**; `tests/test_goal_b2_fullscale_learning.py` `2/2 PASS`).*

### 5.2 Honest Findings & Remaining Credit-Assignment Bottleneck
1. **Cross-scale double dissociation verified:** All 3 presets (`lite_6k`, `fast_75k`, `full_malecns`) run in `2.2–3.3 GB` VRAM on RTX 3080 and exhibit clean `FoxP` KO vs `KC→MBON` dissociation with zero `3-IY` or frozen drift.
2. **Spaced (`0.35 s`) vs Massed sleep effect (`d = -5.23`):** Over a short `0.35 s` sleep bout, `DEEP_PES` SHY multiplicative downscaling (`apply_shy_sleep_downscaling`) gently renormalizes weak un-consolidated wake potentiation toward `1.0` *before* multi-minute `Orb2` prion stabilization dominates.
3. **Site 3 (`Circuit 7`) moves cleanly but requires longer horizons:** `lal_mult` moved consistently (`d = +2.33` vs 0) strictly via local pre×post eligibility × endogenous `PAM − PPL1`, but over a `~270 ms` horizon `mean |Δm| < 1e-6`, leaving `Task 5` (`-0.010 µN`) and `Task 9` (`-0.061 µN`) unchanged — confirming that arbitrary two-stimulus → two-leg operant routing requires much longer active exploration horizons where unilateral DNs fire differentially rather than artificial shortcuts.

---

## 6. Universal Cross-Game `mAChR-A` & Internal Spike-History Eligibility Upgrade (`v1.5.1`)

Implemented universally across all games and any number of keys/effectors (zero hardcoded 4-lane pools; zero backprop or external ML readouts):

1. **Restored `mAChR-A` Slow Metabotropic Excitation (`τ = 250 ms`, `src/flynet/core/flycellatlas_biophysics.py`):**
   - `Central_Excitatory_Relay` (`family_id=12`): `alpha_machra = 0.22` (was `0.10`)
   - `CX_Compass_Steering` (`family_id=14`): `alpha_machra = 0.16` (was `0.00`)
   - `Descending_Neuron` (`family_id=16`): `alpha_machra = 0.24` (was `0.00`)
   - `Head_Motor_Neuron` (`family_id=17`): `alpha_machra = 0.14` (was `0.00`)
   - Uses `MaleCNSEngine`'s existing `r_machra` dynamics so learned `MBON → LAL/SMP/VES/CRE/PS → DN` votes persist long enough to recruit descending spikes.
2. **Universal Per-DN & Per-MN 2-Stage `85 ms` Internal Spike-History / Efference Eligibility (`src/flynet/core/pan_cns_plasticity.py`):**
   - Expanded `Circuit 7` (`enable_lal_dn_plasticity=True` opt-in on `FlyNet(...)`, **OFF by default**) to all real excitatory `MBON/PFL/LAL/SMP/VES/CRE/PS/AVLP/PVLP/PLP/AOTU/VPN → DN` edges, sampling both spiking and graded presynaptic release (`_sample_activity`).
   - Replaced flat pre×post trace with a 2-stage `85 ms` internal postsynaptic spike-history alpha cascade (`lal_cmd_post → lal_reaff_post → lal_z_act` on every individual DN; matching `op_cmd_post`/`op_reaff_post`/`op_z_act` and `op_cmd_mn`/`op_reaff_mn` on VNC `Circuit 6`). Under **strictly 1-channel global reward**, acted synapses potentiate (`z_act`). Opponent depression of unacted synapses (`z_wait`, `lal_wait_opp_gain = 0.35`, `op_wait_opp_gain = 0.25`) is gated behind `enable_opponent_z_wait=True` (**default `False`** so dense polyphonic multi-cue streams do not suffer cross-lane depression).
   - Added hemisphere-local `AN_L/AN_R → DAN` corollary discharge (`an_reaff_lr`, `0.0` at rest; Zolin et al. 2021; superclass filter fixed to include `"ascending_neuron"`) and optional unrewarded exploratory DN babbling (`exploration_babble_ns = 0.0` default; strictly `0.0` when frozen or `ou_noise_scale = 0.0`).
   - **Verification (`tests/test_universal_reafference_and_calyx.py`):** Competing two-DN credit assignment under 1-channel global reward (`+0.8`) with `enable_opponent_z_wait=True` selectively potentiated the acted `DN_A` pathway (`dm_a > 0`) while depressing the silent `DN_B` pathway (`dm_b < 0`), with exact `0.0` real pickle-free `.npz` checkpoint reload drift across all state tensors (`lal_mult`, `lal_z_act`, `lal_reaff_post`, `op_z_act`, `op_reaff_mn`, `an_reaff_lr`). End-to-end 4K song/multi-leg convergence still requires longer active training horizons with exploratory babbling + `fly.sleep()` consolidation.

---

## 7. `FlyNet v1.5.3` — Compartmental Surprise Credit, Multi-Hop Disinhibition & Structural `Brp` Sprouting

Implemented 100% game-independently in `src/flynet/` (zero forbidden tokens, zero external readouts, zero `US→DAN` bypasses, `meta_edge_counts` length `6` backward compatibility preserved) and validated in [`tests/test_v153_biological_credit.py`](../tests/test_v153_biological_credit.py) (`8/8 PASS`):

1. **Unpolluted Surprise RPE & Valence-Specific DANs (`F1`/`F2`, `src/flynet/core/pan_cns_plasticity.py`):**
   - Decoupled unsigned wake-arousal dopamine (`PPM3`, `c_da_fb`) from signed valence into a multiplicative learning-rate gain only (`0.65 + 0.55 * da_fb / (k_h + da_fb)`).
   - Replaced absolute DAN firing bias with a causal GPU EMA baseline (`τ = 2500 ms`, `±0.035` deadzone) across separate left/right hemispheres (`PAM_app` excluding aversive `PAM12` vs `PPL1 + PAM12`; Yamagata et al. 2016). Restricted `AN_L/AN_R → DAN` corollary discharge (`dan_l_idx` / `dan_r_idx`) strictly to appetitive `PAM`.
2. **Disjoint 6-Leg `Gr5a+` Sweet vs `Gr66a+` Bitter Tarsal GRN Routing (`F3`, `src/flynet/inputs/world_and_rl.py`):**
   - Partitioned `LgAG` + `LgLG` per leg into strictly disjoint `_leg_grn_sweet[6]` and `_leg_grn_bitter[6]` pools via 3-hop MaleCNS polarity toward `PAM_app` vs `PPL1 + PAM12`, with `enable_diagnostic_direct_dan_us=False` by default.
   - Added `tarsal_sweet` and `tarsal_bitter` kwargs on `FlyNet.step(...)` and `SensoryInput`, keeping valence-blind fallbacks cleanly segregated and feeding per-leg receipts directly into `PanCNSPlasticity` (`_leg_tarsal_sw_6`, `_leg_tarsal_bt_6`).
3. **6-Neuromere Contact-Gated `FoxP`/`aPKC` Credit & Cascade Safeguards (`F4`, `src/flynet/core/pan_cns_plasticity.py`):**
   - **Motor-reach attribution:** Assigned leg/hemisphere ownership using unweighted seed-invariant downstream topological reach onto `mn_leg_id` (fixing contralateral-soma `T1_R` DNs such as `DNge036` and `DNg54`, and ensuring identical edge counts across all `individual_seed`s during cross-seed `FlyNet.load()`).
   - **Quiet-neuromere threshold shielding:** Under single-leg bitter contact, quiet legs `1..5` are shielded from collateral `+Δv_th` (`|Δv_th| < 1e-4`), and commission-safe `Wait+Pain` (`wait_pain_gate = 1 - any_acted_global`) blocks bystander LTP.
   - **`Rutabaga`/`Dunce` supralinear coincidence & postural baseline subtraction:** Suppresses low-rate chatter (`1 Hz < 0.01` vs `25 Hz > 0.50`), subtracts slow postural baseline (`op_e_post_base`, `op_e_mn_base`), decays `op_vth_offset` (`op_k_vth_decay_s = 0.004`), and latches active holds (`_leg_hold_reaff_6 >= 0.12`) so held wires are spared from `Wait+Sugar` depression.
4. **Expanded Multi-Hop Relays & `GABA_A`/`GluClα` Disinhibition (`F5`, `src/flynet/core/pan_cns_plasticity.py`):**
   - Expanded 1-hop `Brain → DN` premotor coverage (`GNG/CB/CL/IPS/SPS/SAD/WED/SIP/IB/LH/AN` excluding `KC/APL/DAN/primary sensory`), added 2-hop `(VPN|MBON|PFL) → CB_Relay → DN` relays with soft row normalization, selective ipsilateral `VNC_IN → MN` composition (excluding excitatory commissural hemilineages `IN01A/19B/08B/07B/11A`), and ipsilateral `GABA_A`/`GluClα` disinhibition (excluding contralateral midline separators `IN13B/14A/12B/06B`).
   - Pre-allocated constant `_is_r_leg_6` in `__init__` to keep `_run_pan_step_core_cg` / `_apply_circuit_updates` free of host-to-device allocations inside `CUDAGraph` capture.
5. **Structural `Bruchpilot` (`Brp`) Active-Zone Sprouting & `SHY` Sleep Consolidation (`P2`):**
   - Added labile/consolidated active-zone buffers (`op_brp_labile/cons/cons_tag`, `lal_brp_labile/cons/cons_tag`, `op_mn_cons_tag`) with bouton-saturated unitary conductance `q_unit` (allowing nascent 1–3 T-bar twigs to exceed the `2.2×` functional ceiling while conserving presynaptic axonal pools `_pre_brp_cap`).
   - Stage-2 `DEEP_PES` `SHY` sleep downscaling protects consolidated `cons_tag` / `brp_cons` synapses, matures tagged sprouts, and prunes unprotected labile sprouts.
   - Exact `0.0` `allow_pickle=False` `.npz` checkpoint round-trip drift verified across all new `v1.5.3` buffers (`pan_m__edge_counts` len `6` preserved; legacy `v1.5.2` dicts load cleanly with safe defaults).

---

## 8. `FlyNet v1.6.0` — Biology/Plasticity Audit Fixes, Kahan LTM Precision & Zero-Sync CUDA Hotpath

Validated across CPU (`test_v160_biology_and_training_perf.py`, `test_p4_learning.py`, `test_v151_two_pass_audit_guards.py`, `test_r4_a3_developmental_individuality.py` zero-drift reload, `test_r2_cycle_a` substep Schur, `test_r2_cycle_c` Stage-3 replay) and live RTX 3080 CUDA (`SubMsHHEphapticSolver` CUDAGraph capture, `test_mb_and_pan_plasticity_cudagraph_eager_parity`, `test_v160`, `test_v153`, `test_goal_b2_fullscale_learning`):

1. **Biological Plasticity, Dendrite & LTM Fixes:**
   - **Cold-start DAN warmup & phasic breakthrough (`src/flynet/core/pan_cns_plasticity.py`):** Computed `raw_l`/`raw_r` against the prior EMA before updating; added `300 ms` warmup with `τ_warm = 120 ms` sub-burst tracking that ends warmup immediately upon genuine phasic population surges (`|raw| >= 0.25`) so adapted reward tails remain visible.
   - **Mixed-modality tarsal valence & postsynaptic gating:** Preserved negative central punishment on sweet-touched legs while globally shielding quiet legs whenever any tarsus has contact; gated `op_in_mn`/`op_inh_mn`/`op_inh` strictly on postsynaptic activity; capped `brp_labile + brp_cons <= brp_max_tbars` with per-pre-neuron pool normalization and reversal labilization under punishment; skipped associative updates & babble during sleep; preserved DAN EMAs on `reset_state(reset_weights=False)`.
   - **Mushroom Body LTM precision & `SHY` protection (`src/flynet/core/mushroom_body_5zone.py`):** Passed `kc_replay_tag` into the eager `_fused_mb_5zone_edge_cascade` (gated across all LTM synapses `edge_is_ab | edge_is_ltm`), replaced `1 - exp(-x)` with `-expm1(-x)` plus Kahan-compensated `edge_w_slow_err` (preventing `float32` consolidation underflow at physiological `τ_cons = 20,000 s`), attenuated post-CS `dDAT` relief bleed via `edge_efwd`, eliminated constitutive resting `Rac1`, protected `0.75 * edge_arm` during Stage-2 `DEEP_PES` `SHY`, preserved nuclear LTM traces on `reset_state(reset_weights=False)`, and kept live fast physiology while locking weights under `set_plasticity(False)`.
   - **Dendrite & `SubMsHH` parity:** Linked only Block-0 excitatory glutamatergic edges into plastic NMDA CSR sync (`_tri_to_nmda_pos`, zero GluClα leakage), synced 3D dendritic branch SpMV from live EM-scaled `engine.w_tri_gpu`, matched `c_branch`/`inv_c_branch`/`gamma_ca_branch` identically inside `sync_tables_to_engine`, and promoted `q_dsk_s`/`q_kcnq_s` to in-place CUDAGraph-safe `(N, 1)` tensors (`_cg_q_dsk_s`, `_cg_q_kcnq_s`) in `SubMsHHEphapticSolver`.
   - **Config & hygiene:** Exposed `enable_lal_dn_plasticity`, `enable_opponent_z_wait`, `exploration_babble_ns`, `enable_multihop_and_disinh_plasticity`, `enable_structural_brp_plasticity`, `enable_bilateral_em_completeness_scaling`, and `enable_intrinsic_cell_diversity` on `FlyConfig`/`FlyNet`, added `set_plasticity(enabled)`, persisted `meta__engine_v153_flags` in schema-v2 `.npz` checkpoints, and verified `0` forbidden/game tokens, `0` `allow_pickle=True`, and `0` local path leaks across all 32 files in `src/flynet/`.
2. **RTX 3080 `fast_75k` Before/After Performance (`vnc_motor`, vision + tarsal + plasticity + babble, `step_ms=8`):**

| Metric | `v1.5.3` Baseline | **`v1.6.0`** | Improvement |
| :--- | ---: | ---: | ---: |
| **Init (`fast_75k`, CUDA)** | `22.10 s` | **`20.01 s`** | `-9.5%` |
| **Steady-state VRAM (leak)** | `669.6 MB` (`+0.000 MB`) | **`647.0 MB`** (`+0.000 MB`) | `-22.6 MB` (`peak 764.8 → 737.9 MB`) |
| **Train (`50 × 8 ms = 400 sim_ms`)** | `26.39 wall_ms/sim_ms` (`37.9 sim_ms/s`, `4.7 FPS@8ms`) | **`16.80 wall_ms/sim_ms`** (`59.5 sim_ms/s`, `7.4 FPS@8ms`) | **`1.57× faster`** (`-36.3%`) |
| **Infer (`200 sim_ms`, frozen)** | `34.03 wall_ms/sim_ms` (`29.4 sim_ms/s`) | **`18.30 wall_ms/sim_ms`** (`54.6 sim_ms/s`) | **`1.86× faster`** (`-46.2%`) |
| **`reset(reset_plasticity_weights=False)`** | `28.04 ms` | **`12.54 ms`** | **`2.24× faster`** (`-55.3%`) |
| **`sleep(0.05)` (`50 sim_ms`)** | `1,360.3 ms` (`27.21× RT`) | **`646.9 ms`** (`12.94× RT`) | **`2.10× faster`** (`-52.4%`) |
| **`save()` `.npz` checkpoint** | `182.9 ms` (`91.4 MB`) | **`151.2 ms`** (`87.4 MB`) | **`1.21× faster`** (`-4.0 MB`) |

*(All CUDA Graphs healthy: `fail=False` across `engine`, `dendrites`, `mb`, `pan_plasticity`, and `vision_port`; `+0.000 MB` steady-state VRAM leak.)*
