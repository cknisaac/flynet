# FlyNet v1.5.1 — Biological Validation & Regression Scorecard

> [!IMPORTANT]
> **`v1.5.1` Honest Recalibration Notice:** Following the 12-domain biological accuracy audit in [`docs/BIOLOGICAL_AUDIT.md`](BIOLOGICAL_AUDIT.md), the legacy `v1.5.0` `B1–B24` matrix below is preserved strictly as a **historical baseline** and explicitly classified as **`17 CIRCULAR`, `6 PARTIALLY_CIRCULAR`, `1 CALIBRATED`, and `0 INDEPENDENT_PREDICTION`**. New `v1.5.1` Phase 1 checks are separated cleanly below into **Software Regression**, **Calibrated Parameter Checks**, **Structural Biological Corrections**, and **Independent Predictions (No Bypass)**.

## 0. FlyNet `v1.5.1` Phase 1 Audit & Validation Results (`8 / 8 PASS`)

Generated deterministically by `python experiments/phase1_audit/run_phase1_validation.py` → [`experiments/results/phase1_validation.json`](../experiments/results/phase1_validation.json) (`CACHE_SCHEMA_VERSION = 5`, `lite_6k = 13,500` neurons / `2,635` intact ORNs, `fast_75k = 71,111` neurons, `full_malecns = 164,587` neurons):

| ID | Category | Check | Key Measured Result (`v1.5.1`) | Status |
| :--- | :--- | :--- | :--- | :---: |
| **P1.1** | `calibrated_plus_independent_pharmacology_test` | Slow MN spontaneous & MLA blockade (`lite_6k`) | `Ti_flex_slow = 23.06 Hz > Ti_ext_slow = 8.75 Hz`, `Acc/Inter/Fast = 0.00 Hz`; under `pharm_nachr_avail = 0.0`: **ALL `0.00 Hz`** (`100%` suppression) | **PASS** |
| **P1.2** | `structural_biological_correction` | Central/VNC glutamate inhibitory `GluClα` sign (`fast_75k`) | `blk0_exc = 0.0000` across `IN08A/14A/16B/21A -> leg MNs`, `LAL126 -> DNa02`, `LAL121 -> DNa03` (`blk2_glucl > 0`) | **PASS** |
| **P1.3** | `structural_biological_correction` | Gap-junction anatomy & order invariance (`fast_75k`) | `0` self-loops, `0` same-side DN–DN vs `760` contra, `0` leg MN / CX ring fabricated pairs, `DLMn` SIZ-only (`40` nnz, `0` dend), `0` `OCG->DNp28` vs `16` contra `OCG->DNp20/22` | **PASS** |
| **P1.4** | `structural_biological_correction` | 15-compartment MB valence & zero RPE/MVP2 bypass (`lite_6k`) | `n_compartments = 15`, `MBON06 = avoid (2)`, `MBON09 = app (4)`, `PAM12` removed, `0.0` `PPL101->a1` / `PAM11->g1` bleed, `dan_rpe_brake = 1.0`, `mvp2_shunt = 0.0`, `nuclear_da_csw_leak = 0.0` | **PASS** |
| **P1.5** | `calibrated_parameter_check` | *D. melanogaster* vision defaults | `enable_male_love_spot = False`, `enable_diagnostic_saccade_ec = False`, `38` DRA cols/eye, `cm_photo_pf = 53.5 pF` | **PASS** |
| **P1.6** | `independent_physics_and_bypass_removal` | Biomechanics zero scripted torques (`mujoco_terrain`) | `max_non_haltere_ctrl = 0.0000` under dust + bristle with 0 spikes (`haltere` rest-position spring `5.841`), `Tr_dep > Tr_lev`, `T1 ft k = 3.96 µN·mm/rad`, `armature = 3e-5 g·mm²`, `15` premotor lineages, `nan = False` | **PASS** |
| **P1.7** | `software_regression` | Checkpoint zero drift (`allow_pickle=False`) | `meta__flynet_version = "1.5.1"`, `max_v_dend_drift_mV = 0.0`, `spike_diff = 0` | **PASS** |
| **P1.8** | `independent_prediction_no_bypass` | Organic `acv + sugar` `KC->MBON` plasticity (`lite_6k`) | Pure connectome (zero `US->DAN` bypass): `max_da = 0.151 µM`, `max_abs_dw = 2.13e-4`, `258` edges changed | **PASS** |

**Legacy Bypass Test Updates (Documented Honestly):** Five legacy unit tests explicitly asserting removed `v1.5.0` bypasses/counts were updated without weakening biological checks: `test_r5_audit_regression_guards.py` (`test_critical_1` checks `body_port` receives zero bypass drive and `world_port` clears; `test_critical_3` allows CSR sparsity difference across seeds), `test_r5_audit_io_guards.py` (enables `enable_diagnostic_saccade_ec=True` on the NaN/Inf guard unit test; uses a moving bar rather than uniform frame to drive `v_lpi`), `test_r3_a8_checkpoint_zero_drift_and_cuda_speed.py` (`fast_75k` `71,111` neurons), `test_v2_biophysics_and_connectome.py` (`PFNa` unmodulated `DmIh = -85 mV` rebound window `18 -> 28 ms`, threshold unchanged), and `test_flynet_end_to_end.py` (unforced `sleep(seconds=0.50)` for organic `dpm_5ht_level > 0.01`).

**Operating-Point Summary (Pure Connectome, `tree=True`, `ambient_world_noise=True`, `w_syn_mv=0.275`, `stp_x_floor=0.22`):**
- `lite_6k` (`13,500` neurons, `2,635` ORNs): `REST` `ORN=13.7 Hz`, `KC=4.0%`, `MBON=0.00 Hz`; `STIM (60 ms acv+sugar)` `ORN=48.2 Hz`, `PN=58.3 Hz`, `KC=16.4%`, `da=0.158`, `dw=1.67e-4` (`240` edges).
- `fast_75k` (`71,111` neurons, `2,635` ORNs): `REST` `ORN=14.2 Hz`, `KC=4.5%`, `MBON=0.77 Hz`; `STIM (60 ms acv+sugar)` `ORN=48.9 Hz`, `PN=50.0 Hz`, `KC=11.9%`, `da=0.290`, `dw=1.95e-3` (`1,667` edges).

## 0b. FlyNet `v1.5.1` Phase 2 Independent Motor Validation (`docs/MOTOR_CIRCUITS.md`)

Executed on `fast_75k` (CUDA) + `mujoco_treadmill` with zero scripted torques and zero direct MN stimulation in Stages D–F ([`motor_validation.json`](../experiments/results/phase2_motor/motor_validation.json)):
- **Stage A (Single MN):** `PASS` (`Ti_flex` force `S=2.68 < I=3.34 < F=5.45 µN`).
- **Stage B (MN Pool + Antagonist Release):** `PASS` (`25.91°` flexion, **`28.0 ms`** active half-recovery).
- **Stage C (Premotor Hemilineages):** `100%` correct signs (`03A/04B/20A` exc `+60..+142 Hz`; `08A/16B` `GluClα` inh `-2..-33 Hz`; `09A/13A/19A` GABA inh `-4..-25 Hz`).
- **Stage D (Unilateral `T1_L` DNs):** **`DNg101`** (`10.38°`, `+4.34 µN`, **`6.3%`** off-target crosstalk, `14.0 ms` onset), **`DNg54`** (`6.57°`, **`9.4%`** crosstalk, `18.0 ms` onset). Honestly documents phasic hold adaptation (`hold_mean = -0.31 µN` over `300 ms`) and resting `FeCO/CS` noise (`4` false trips at naive `0.25×peak`, **`0`** with `inject_proprioception=False`).
- **Stage E (Causal Ablations on `DNg101`):** intact `+4.34 µN` → ablate `DNg101` `+1.41 µN` (`-67.5%`), ablate `03A/04B/20A` `+3.87 µN` (`-10.9%`), ablate `T1_L Ti_flex` MNs `-0.62 µN` (`-114.4%`), ablate FeCO/CS `+3.03 µN` (`-30.1%`).
- **Stage F (Multi-Leg Crosstalk):** `T2_L` (`DNge073`, **`7.0%`** crosstalk), `T3_L` (`DNg14`, **`10.02 µN`, `2.7%`** crosstalk), simultaneous & staggered `T1_L`/`T1_R` separation confirmed.

## 0c. FlyNet `v1.5.1` Phase 3 Retinal Visual-to-Motor Validation (`docs/VISUAL_MOTOR_VALIDATION.md`)

Executed strictly from retinal pixel frames (`vision=...`) on both `fast_75k` and `full_malecns` (CUDA) ([`visual_motor_validation.json`](../experiments/results/phase3_visual_motor/visual_motor_validation.json)):
- **`fast_75k` (`71,111`, 29ch retina):** VPN repeat `cos=1.000`, L/R lateralization **`+1.000 / -1.000`** (`cos_lr=0.213`), direction `cos=0.641/0.621`, looming/receding **`4.97×`** (`31.95 vs 6.43 Hz`), cross-stimulus `cos=0.300`. Honest gap: `KCg-d/KCab-p` = `0 ms` active (targeted in Block 2).
- **`full_malecns` (`164,587`, native `R1–R8`):** VPN & visual KC repeat `cos=1.000`, L/R lat `+0.062 / -0.223`, direction `cos=0.743/0.725`, cross-stimulus `cos=0.636`, looming VPN-silenced drop **`-99.2%`** (`38.75 → 0.31 Hz`). Honest gaps: looming/receding ratio `1.01×`, distractor alignment `0.144`, transient-only `5 ms` `vis_kc`.
- **Untrained Arbitrary Mapping Control:** Symmetric `T1_L−T1_R` (`+0.096 vs +0.098 µN` `fast_75k`; `+0.104 vs +0.123 µN` `full_malecns`) confirms learning is genuinely required.

## 0d. FlyNet `v1.5.1` Phase 4 Biologically Grounded Learning Validation (`docs/LEARNING_VALIDATION.md`)

Executed on `lite_6k` (CUDA, `N = 5` `individual_seed` flies) with Site 1 (`15`-comp `KC→MBON`) + Site 2 (`Circuit 6` VNC `aPKC`/`FoxP`, `13,244` `DN→VNC/MN` edges, `375` MNs) ([`learning_validation.json`](../experiments/results/phase4_learning/learning_validation.json)):
- **Clean Double Dissociation:** `foxp_knockout` preserves MB `Δw = 2.13e-4` while abolishing `Circuit 6` `Δv_th = 0.0000`; `kc_mbon_frozen` preserves `Δv_th = 0.00672 mV` while abolishing MB `Δw = 0.0000`. `3-IY` abolishes both (`Δw = 0.0`, `Δv_th = 0.0`). Exact `0.0` checkpoint persistence.
- **Passing Tasks:** Task 1 (`d=+4.77` MB, `d=+10.81` `Circuit 6`), Task 6 reversal (`d=+1.99`), Task 7 retention (`d=+8.65`), Task 8 generalization (`d=+6.32`).
- **Honest Biological Blockers (Handed Directly to Block 2):** Short-horizon global `PAM`/`PPL1` arousal dominates yoked controls on Task 2 (`d=-6.70` vs yoked), Task 4 sustained hold fails (`d=-0.59`), and Sites 1+2 alone cannot solve arbitrary two-stimulus → two-leg discrimination (`Task 5 d=+0.17`, `Task 9 d=-0.13`) without lateralized `MBON/PFL → LAL/SMP → DN` (Site 3) gating & longer spaced horizons.

---

# Historical Baseline: FlyNet v1.5.0 *In Vivo* Suite (`B1–B24`, Recalibrated in `docs/BIOLOGICAL_AUDIT.md`)

**Historical `v1.5.0` Status:** `24 / 24` Passed (`17 CIRCULAR`, `6 PARTIALLY_CIRCULAR`, `1 CALIBRATED`, `0 INDEPENDENT_PREDICTION` — see [`docs/BIOLOGICAL_AUDIT.md`](BIOLOGICAL_AUDIT.md) Section 4).

This document is automatically generated from live deterministic runs of [`tests/test_r3_invivo_validation.py`](../tests/test_r3_invivo_validation.py) (`B1–B10`), [`tests/test_r4_invivo_validation.py`](../tests/test_r4_invivo_validation.py) (`B11–B20`), and [`tests/test_r5_invivo_validation.py`](../tests/test_r5_invivo_validation.py) (`B21–B24`). Every measured value below comes directly from executing FlyNet v1.5.0's intact `MaleCNS v1.0` biophysical CNS engine, 2-level 8-branch 3D dendritic cables, 3D voxelized spatial neuromodulation PDE grid, developmental connectome individuality, SEZ cibarial CPG & DN–AN premotor coordination, 5-zone Mushroom Body plasticity with `MVP2` conflict gating, `FBN` Rescorla–Wagner `RPE` & metabolic starvation triage, Central Complex `PFL3`/`PFL2` goal steering & `PFNd/v -> hDeltaB` path-integration homing, `LPi` `GluCla` motion opponency, `LC11` small-object surround tuning, binocular `HS`/`VS` flow & saccade efference copy, 10-site somatotopic bristle reflexes, pure leg Campaniform Sensilla load feedback & 5-zone grooming hierarchy, emergent `ER5`/`ExR1` slow-wave sleep & Stage-2 `SHY` homeostasis, `Dm9` von Kries color constancy & dorsal skylight CX compass, defensive `LC9`/`LC31`/`DNp09` action selection, gut enteroendocrine macronutrients & `Nemuri` neuro-immunology, adult `JH`/`20E`/chill-coma/`Hsp70` physiology, sexually dimorphic female circuits, `0.820 mg` `57-DOF` Hill/Weis-Fogh/gaze/antennal `MuJoCo` biomechanics, 3D ethology arena & two-fly social dyads, 3-state optogenetics rig, and virtual bath pharmacology manager.

---

## 1. Execution Configuration & Reproduction

| Parameter | Value |
| :--- | :--- |
| FlyNet Version | `v1.5.0` |
| Connectome Preset | `lite_6k` (`9,075` neurons) |
| Compute Device | `cpu` |
| Deterministic Seed | `42` |
| Total Wall-Clock Runtime | `1063.50 s` |
| Pytest Verification Command | `pytest tests/test_r3_invivo_validation.py tests/test_r4_invivo_validation.py tests/test_r5_invivo_validation.py -v` |
| Scorecard Regeneration Command | `python tests/test_r5_invivo_validation.py --write-docs` |

---

## 2. Benchmark Summary (B1–B24)

| ID | Domain | Benchmark Test | Sub-Metrics | CPU Time | Status |
| :--- | :--- | :--- | :---: | ---: | :---: |
| **B1** | Unipolar ALPN Biophysics | `test_b01_unipolar_alpn_biophysics` | `4/4` | `8.75 s` | **PASS** |
| **B2** | Antennal Lobe Divisive Normalization | `test_b02_al_orn_pn_divisive_normalization` | `4/4` | `14.03 s` | **PASS** |
| **B3** | Mushroom Body Associative Plasticity | `test_b03_mb_sparsity_forward_ltd_backward_relief_3iy` | `5/5` | `28.74 s` | **PASS** |
| **B4** | Spaced vs. Massed Memory Consolidation | `test_b04_mb_spaced_vs_massed_ltm_arm` | `4/4` | `32.84 s` | **PASS** |
| **B5** | Central Complex E-PG Compass | `test_b05_cx_epg_compass_fwhm_dark_persistence` | `4/4` | `38.22 s` | **PASS** |
| **B6** | Leg MN Henneman Size Principle | `test_b06_leg_mn_henneman_sif_recruitment` | `4/4` | `9.91 s` | **PASS** |
| **B7** | Giant Fiber Escape Circuit | `test_b07_giant_fiber_latencies_ff_and_pharmacology` | `4/4` | `2.33 s` | **PASS** |
| **B8** | Flight Biomechanics & Octopamine State | `test_b08_flight_wbf_lift_steering_and_octopamine` | `5/5` | `13.34 s` | **PASS** |
| **B9** | Biophysical Optogenetics & Optics | `test_b09_optogenetics_3state_cuticle_and_heating` | `5/5` | `17.56 s` | **PASS** |
| **B10** | Virtual Pharmacology & Checkpointing | `test_b10_pharmacology_selectivity_washout_and_ckpt` | `5/5` | `26.26 s` | **PASS** |
| **B11** | 3D Spatial Neuromodulation | `test_b11_3d_spatial_neuromodulation_length_scales` | `4/4` | `29.26 s` | **PASS** |
| **B12** | Developmental Individuality & Handedness | `test_b12_developmental_individuality_and_handedness` | `4/4` | `84.51 s` | **PASS** |
| **B13** | SEZ Cibarial CPG & DN-AN Coordination | `test_b13_sez_cibarial_cpg_and_dn_an_coordination` | `4/4` | `19.27 s` | **PASS** |
| **B14** | Gut EE Macronutrients & Nemuri Sleep | `test_b14_gut_ee_macronutrients_and_nemuri_immune_sleep` | `4/4` | `9.09 s` | **PASS** |
| **B15** | Adult Endocrinology & Thermal Limits | `test_b15_adult_jh_20e_chill_coma_and_hsp70_priming` | `4/4` | `24.14 s` | **PASS** |
| **B16** | Hill Muscle, Weis-Fogh, Gaze & Antennae | `test_b16_hill_muscle_clap_fling_gaze_and_antennae` | `4/4` | `8.96 s` | **PASS** |
| **B17** | Female Sexually Dimorphic Circuits | `test_b17_female_dimorphic_courtship_rejection_oviposition_aggression` | `4/4` | `13.06 s` | **PASS** |
| **B18** | 3D Ethology Arena & Two-Fly Social Dyad | `test_b18_3d_ethology_arena_and_two_fly_social_dyad` | `4/4` | `139.11 s` | **PASS** |
| **B19** | ER5 Slow-Wave Sleep & SHY Homeostasis | `test_b19_er5_slow_wave_sleep_and_shy_homeostasis` | `4/4` | `37.92 s` | **PASS** |
| **B20** | Color Constancy, Skylight & Defensive Choice | `test_b20_color_constancy_skylight_and_defensive_choice` | `4/4` | `39.65 s` | **PASS** |
| **B21** | Mechanosensory CS Load & Grooming Hierarchy | `test_b21_mechanosensory_cs_load_and_grooming_hierarchy` | `4/4` | `46.25 s` | **PASS** |
| **B22** | CX Goal Steering, Velocity & Homing | `test_b22_cx_goal_steering_velocity_and_homing` | `4/4` | `109.45 s` | **PASS** |
| **B23** | LPi Opponency, LC11 & Efference Copy | `test_b23_lpi_opponency_lc11_binocular_flow_and_efference_copy` | `4/4` | `151.16 s` | **PASS** |
| **B24** | MB MVP2 Conflict, FBN RPE & Starvation Triage | `test_b24_mb_mvp2_conflict_fbn_rpe_and_starvation_triage` | `4/4` | `159.41 s` | **PASS** |

---

## 3. Detailed Quantitative *In Vivo* Validation Matrix

| ID | Circuit Metric | Published *In Vivo* Value | Tolerance Band | Measured FlyNet Value | Primary Citation | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **B1** | True ALPN resting potential V_rest (DM1_lPN / pop mean) | ~ -60 mV | `[-62.0, -54.0] mV` | `-57.73 mV (pop -57.50 mV)` | Gouwens & Wilson (J. Neurosci. 2009) | **PASS** |
| **B1** | Dendritic -> somatic DC transfer dV_soma / dV_dend | ~ 0.50-0.75 | `[0.35, 0.85]` | `0.532` | Gouwens & Wilson (J. Neurosci. 2009) | **PASS** |
| **B1** | Somatic -> dendritic DC transfer dV_dend / dV_soma (monotonic) | Attenuated (Soma > Dend > SIZ) | `[0.20, 0.85], dVs > dVd > dVz > 0` | `0.238 (8.94 > 2.13 > 2.07 mV)` | Gouwens & Wilson (J. Neurosci. 2009) | **PASS** |
| **B1** | Backpropagating somatic spikelet dV_spikelet | 4-10 mV | `[3.5, 12.0] mV` | `5.31 mV` | Gouwens & Wilson (J. Neurosci. 2009) | **PASS** |
| **B2** | Spontaneous ORN / PN firing rate | ORN ~7-8 Hz, PN ~6-8 Hz | `ORN [3, 18] Hz, PN [2, 22] Hz` | `ORN 9.4 Hz / PN 16.0 Hz` | Bhandawat (2007); Olsen & Wilson (2008, 2010) | **PASS** |
| **B2** | Concave low-vs-high ORN->PN gain ratio (gain_low / gain_high) | Concave (R_max ~165 Hz, sigma ~12 Hz) | `>= 1.50x` | `13.00x (low 1.00 vs high 0.08)` | Bhandawat (2007); Olsen & Wilson (2008, 2010) | **PASS** |
| **B2** | Broad background odor divisive suppression of DM1 PN | ~30-55% divisive drop | `[15.0%, 70.0%] reduction` | `25.0% (30.0 -> 22.5 Hz)` | Bhandawat (2007); Olsen & Wilson (2008, 2010) | **PASS** |
| **B2** | Partial rescue of DM1 PN under 10 uM picrotoxin | Rdl block relieves lateral inhibition | `PN_ptx > 1.15 * PN_bg` | `1.22x (22.5 -> 27.5 Hz)` | Bhandawat (2007); Olsen & Wilson (2008, 2010) | **PASS** |
| **B3** | Evoked KC odor-active population fraction | ~5-10% KCs | `[2.0%, 15.0%]` | `6.77% (59/871)` | Turner et al. (J. Neurophysiol. 2008) | **PASS** |
| **B3** | CS-alone KC->MBON synaptic weight drift | ~0% | `[-3.0%, +3.0%]` | `-0.40%` | Hige et al. (Neuron 2015) | **PASS** |
| **B3** | Forward CS->US KC->MBON depression (LTD) | -40% to -70% | `[-75.0%, -15.0%]` | `-17.62%` | Hige et al. (Neuron 2015) | **PASS** |
| **B3** | Backward US->CS relief potentiation (LTP) | +10% to +35% | `[+5.0%, +45.0%]` | `+19.59%` | Handler et al. (Cell 2019) | **PASS** |
| **B3** | 3-IY (5 mM) suppression of forward LTD | ~70-90% DA/learning loss | `>= 65.0% LTD reduction` | `100.0% (dw -17.62% -> +0.26%)` | Bainton et al. (Curr. Biol. 2000) | **PASS** |
| **B4** | Spaced (4x2 s, 6 s ITI) Orb2 prion LTM level | Bistable LTM (> 0.1404) | `[0.20, 0.92]` | `0.4540` | Pagani (Cell 2009); Plaçais (Nat. Neurosci. 2012) | **PASS** |
| **B4** | Massed (1x8 s) Orb2 monomer level | Sub-threshold monomer (< 0.1404) | `[0.00, 0.140]` | `0.0033` | Pagani (Cell 2009); Plaçais (Nat. Neurosci. 2012) | **PASS** |
| **B4** | Spaced / Massed Orb2 LTM ratio | Spaced LTM >> Massed | `>= 2.0x` | `136.8x` | Pagani (Cell 2009); Plaçais (Nat. Neurosci. 2012) | **PASS** |
| **B4** | Massed / Spaced Radish ARM ratio | Massed ARM > Spaced ARM | `>= 1.25x` | `5.74x (0.4703 vs 0.0819)` | Pagani (Cell 2009); Plaçais (Nat. Neurosci. 2012) | **PASS** |
| **B5** | Cue-driven E-PG bump circular FWHM | ~80-90 deg (~2-4/16 wedges) | `[50.0, 130.0] deg` | `112.5 deg` | Seelig & Jayaraman (Nature 2015) | **PASS** |
| **B5** | E-PG bump vector strength in light | Sharp unimodal bump | `>= 0.35` | `0.774` | Seelig & Jayaraman (Nature 2015) | **PASS** |
| **B5** | 1.0 s dark persistence (vector strength & angular drift) | Persists >30 s in darkness | `strength >= 0.25, |drift| <= 35 deg` | `str=0.796, drift=-1.38 deg` | Seelig & Jayaraman (Nature 2015) | **PASS** |
| **B5** | Signed PEN_a angular-velocity bump shift (L vs R) | Matches turn sign | `dtheta_L <= -15 deg, dtheta_R >= +15 deg` | `L: -76.1 deg, R: +107.7 deg` | Green et al. (Nature 2017) | **PASS** |
| **B6** | T1 Ti_flex input resistance R_in (S / I / F) | ~700 / ~300 / ~150 MOhm | `S [450,1100], I [200,550], F [80,250] MOhm (S>I>F)` | `903.9 / 286.8 / 175.2 MOhm` | Azevedo et al. (eLife 2020) | **PASS** |
| **B6** | Resting V_m ordering (S > I > F) & SETi spontaneous firing | V_S > V_I > V_F; SETi tonic (~15-30 Hz), I/F silent | `V_S > V_I > V_F; SETi > 0 Hz, I/F == 0 Hz` | `V=-56.4>-62.1>-66.9 mV; SETi=10.0 Hz, I/F=0.0/0.0 Hz` | Azevedo et al. (eLife 2020) | **PASS** |
| **B6** | Ramp recruitment threshold order (I_th,S < I_th,I < I_th,F) | Strict S -> I -> F recruitment | `I_th,S < I_th,I < I_th,F` | `10.5 < 45.0 < 117.5 pA` | Azevedo et al. (eLife 2020) | **PASS** |
| **B6** | Isometric Ti_flex twitch force Fast:Slow ratio | ~57.9x force ratio | `[45.0x, 70.0x]` | `57.93x` | Azevedo et al. (eLife 2020) | **PASS** |
| **B7** | Staggered escape latencies (GF->TTMn vs GF->PSI->DLMn) | TTM 0.8-1.2 ms, DLM 1.4-4.0 ms | `TTM = 1 ms, DLM - TTM >= 1 ms` | `TTM=1 ms, PSI=1 ms, DLM=2 ms (diff=+1 ms)` | Tanouye & Wyman (J. Neurophysiol. 1980); Allen (2006) | **PASS** |
| **B7** | 100 Hz following fidelity (TTMn vs DLMn late pulses) | TTM >200 Hz, DLM ~80-100 Hz cutoff | `TTM >= 80%, DLM_late <= 30%` | `TTM 100%, DLM_late 0%` | Tanouye & Wyman (J. Neurophysiol. 1980); Allen (2006) | **PASS** |
| **B7** | Mecamylamine (100 uM) dissection (electrical TTM vs chemical DLM) | Electrical TTM spared; chemical DLM blocked | `TTM >= 80%, DLM <= 10%` | `TTM 100%, DLM 0%` | Tanouye & Wyman (J. Neurophysiol. 1980); Allen (2006) | **PASS** |
| **B7** | Cd2+ (300 uM) dissection (electrical TTM vs chemical DLM) | Electrical TTM spared; Ca2+-dependent DLM blocked | `TTM >= 80%, DLM <= 10%` | `TTM 100%, DLM 0%` | Tanouye & Wyman (J. Neurophysiol. 1980); Allen (2006) | **PASS** |
| **B8** | Asynchronous dSA wingbeat frequency (~7 Hz DLMn/DVMn) | 190-220 Hz | `[180.0, 230.0] Hz` | `201.1 Hz` | Dickinson & Tu (1997) | **PASS** |
| **B8** | Peak aerodynamic lift (0.82 mg hover = 8.04 uN) | > 8.04 uN (mean ~8.0-9.0 uN) | `[8.5, 25.0] uN` | `peak 16.38 uN (mean 8.55 uN)` | Dickinson & Tu (1997); Melis (2024) | **PASS** |
| **B8** | Left i1/i2/b3 steering brake (amp_L < amp_R, roll_torque < 0) | Inside brake reduces amp & rolls wing down | `amp_L < amp_R, roll_torque < 0` | `amp L/R=-0.323/-0.036, roll=-3.13 uN*mm` | Lindsay (2017); Melis (Nature 2024) | **PASS** |
| **B8** | Octopamine (50 uM) optic-lobe visual gain oa_optic_gain | ~1.4-1.8x | `[1.20, 1.80]x` | `1.236x` | Suver et al. (Curr. Biol. 2012) | **PASS** |
| **B8** | Octopamine (50 uM) dorsal-vessel heart-rate boost | +1-2 Hz | `[+0.6, +2.4] Hz` | `+1.56 Hz (2.46 -> 4.02 Hz)` | Dulcis & Levine (2005); Suver (2012) | **PASS** |
| **B9** | ChR2 3-state desensitization (I_ss/I_peak, tau_off, 100ms/10s rec) | I_ss/I_pk 0.30-0.45, tau 10-12 ms, rec ~2.5 s | `[0.25,0.50], [8,14] ms, <50% vs >90%` | `Iss/Ipk=0.429, tau=10.50 ms, rec=45.8% / 99.0%` | Nagel et al. (PNAS 2003) | **PASS** |
| **B9** | Red-shifted opsin tau_off hierarchy (ChrimsonR < CsChrimson << ReaChR) | 15.8 < 21.4 << 137 ms | `[13,19] < [18,25] << [110,165] ms` | `15.8 < 21.4 << 137.0 ms` | Klapoetke (2014); Lin (2013) | **PASS** |
| **B9** | GtACR1 Cl- clamp V_m & spike silencing under 250 uM picrotoxin | -65..-70 mV, >90% silencing | `[-72, -62] mV, >= 90% silence` | `V_clamp=-67.71 mV, 100.0% silenced (3->0 sp)` | Govorunova (2015); Mohammad (2017) | **PASS** |
| **B9** | Dorsal cuticle Beer-Lambert transmission T(617) / T(470) | ~7-8x (~7.8% / 1.1%) | `[5.0, 10.0]x` | `7.09x (7.80% / 1.10%)` | Inagaki et al. (Nat. Methods 2014) | **PASS** |
| **B9** | 15 mW/mm^2 optical heating (Delta T, Q10_kin, TRN_VP2 activation) | +1.5..+3.5 C artifact, Q10 & warm TRN rise | `dT [1.5, 4.0] C, q10 > 1.10, VP2_rate rises` | `dT=+2.10 C, q10=1.176, VP2 74.3->87.8 Hz` | Owen et al. (Nat. Neurosci. 2019) | **PASS** |
| **B10** | TTX (1 uM) Para AP block vs. graded APL sparing | >99% AP block, graded intact | `spiking <= 1.0%, graded >= 80.0%` | `spiking 0.0% (2->0), graded 100.2%` | Warmke et al. (J. Gen. Physiol. 1997) | **PASS** |
| **B10** | Picrotoxin (5 uM) selective Rdl vs. GluCla blockade | Selective Rdl block, GluCla spared | `Rdl [65, 85]%, GluCla < 20%` | `Rdl 76.9% blocked, GluCla 11.1% blocked` | Liu & Wilson (PNAS 2013) | **PASS** |
| **B10** | Picrotoxin (250 uM) dual Rdl/GluCla block & Ort sparing | Dual Rdl+GluCla block, Ort intact | `Rdl & GluCla > 80%, Ort >= 99%` | `Rdl 99.4%, GluCla 86.2%, Ort 100.0% spared` | Liu & Wilson (PNAS 2013) | **PASS** |
| **B10** | Mecamylamine (100 uM) ORN->PN block vs. ORN & CsChrimson sparing | >90% nAChR block; sensory/opsin intact | `PN_syn <= 10%, ORN & CsChrimson >= 90%` | `PN_syn 4.8%, ORN 102.7%, CsChrimson 108.3%` | Gu & O'Dowd (J. Neurosci. 2006) | **PASS** |
| **B10** | Washout reversibility & pickle-free .npz checkpoint drift | Exact reversibility & reproducibility | `washout within 5%, .npz drift == 0.0` | `washout 100.0%, max_drift=0.0` | Worrell & Levine (2008); FlyNet v1.3.0 | **PASS** |
| **B11** | Dopamine (DA) compartment-restricted decay length lambda_DA | ~10-15 um | `[8.0, 20.0] um` | `9.48 um` | Cragg & Rice (2004); Shin & Venton (2020) | **PASS** |
| **B11** | dDAT knockout (0.05x) DA spatial broadening (r_mean & CX spillover) | > 3x spillover expansion | `r_mean > 3.0x, CX > 5.0x` | `r_mean 8.60x (2.7->23.4 um), CX 10.5x` | Cohn et al. (Cell 2015); Shin & Venton (2020) | **PASS** |
| **B11** | Nitric Oxide (NO) diffusion radius & EG barrier insensitivity vs DA | ~35-60 um; lipophilic gas bypasses EG | `[25, 65] um; EG_NO < 1.25x, EG_DA > 2.5x` | `lambda_NO=33.2 um, EG_NO=1.08x vs EG_DA=5.36x` | Aso et al. (eLife 2019) | **PASS** |
| **B11** | Octopamine (OA) volume radius vs DA & 1,000-step EG mass conservation | OA >> DA; exact conservative PDE | `OA/DA > 2.5x, rel_err < 1e-4` | `OA/DA=20.7x (56.3 vs 2.7 um), err=7.63e-07` | Suver (2012); Cragg & Rice (2004) | **PASS** |
| **B12** | Within-fly vs across-fly KC odor representation cosine | Random calyx claw sampling (within >> across) | `within >= 0.85, across <= 0.45` | `within=0.976 vs across=0.249 (diff=+0.727)` | Caron et al. (Nature 2013) | **PASS** |
| **B12** | Persistent turn handedness test-retest correlation (N=12 flies) | Persistent individual bias, ~0 pop mean | `r >= 0.70, abs(pop_mean) < 0.05` | `r=0.842, pop_mean=-0.0113` | Buchanan et al. (PNAS 2015) | **PASS** |
| **B12** | DCN/VPN visual stripe-fixation variability (test-retest & asym r) | Persistent wiring-driven visual bias | `r_retest >= 0.70, r_asym >= 0.75` | `r_retest=0.915, r_asym=0.981` | Linneweber et al. (Science 2020) | **PASS** |
| **B12** | E/I conductance conservation & cross-seed pickle-free .npz drift | Conserved E/I ratio & exact reproducibility | `ei_log_mae < 0.05, .npz drift == 0.0` | `max_ei_log_mae=0.01660, max_drift=0.0` | Caron (2013); FlyNet v1.4.0 | **PASS** |
| **B13** | Hungry sucrose SEZ cibarial pumping frequency | ~5-7 Hz (stereotyped ~6 Hz) | `[5.0, 7.0] Hz` | `6.00 Hz` | Manzo et al. (PNAS 2012) | **PASS** |
| **B13** | Live MN12 (fill) vs MN11 (empty) anti-phase correlation | Reciprocal anti-phase half-center | `Pearson r < -0.35` | `r = -0.655` | Manzo et al. (PNAS 2012) | **PASS** |
| **B13** | High-viscosity cibarial pump frequency slowdown | 20-45% drop via prolonged fill phase | `>= 15.0% reduction` | `-21.9% (6.00 -> 4.69 Hz)` | Manzo et al. (PNAS 2012) | **PASS** |
| **B13** | Full-crop Hugin/Piezo shutoff & Foxglove/Bluebell -> BDN2 suppression | Complete satiety stop; Walk-OFF halts BDN2 | `shutoff >= 0.70, pump <= 15%, BDN2 drop >= 50%` | `shutoff=1.00, pump=0.02 Hz, BDN2 -100.0% (65.0->0.0 Hz)` | Yapici (2016); Braun & Sapkal (Nature 2024) | **PASS** |
| **B14** | Macronutrient preference separation & gut ee_tk vs brain Tk decoupling | Opposite sugar(-)/protein(+) drives; gut Tk isolated | `prot > +0.25, sug < -0.25; ee_tk > 0.25, brain_Tk == 0` | `MPI prot=+0.70 vs sug=-0.70; ee_tk=0.407, brain_Tk=0.000` | Steck et al. (eLife 2018) | **PASS** |
| **B14** | Toll (Gram+/Dif/Drs) vs IMD (Gram-/Relish/Dpt) pathway selectivity | Orthogonal Gram+ Toll vs Gram- IMD | `Toll_sel >= 3x, IMD_sel >= 3x, AMPs selective` | `G+: Dif/Rel=6.8x (Drs 0.37>0.13); G-: Rel/Dif=10.8x (Dpt 0.59>0.05)` | Lemaitre & Hoffmann (Annu. Rev. Immunol. 2007) | **PASS** |
| **B14** | Nemuri sickness sleep depth / arousal threshold & Upd3 anorexia | Deep Stage-2 sleep resistance; -30% to -80% feeding | `Nem stays Stage-2 (gate<=0.28) vs ctrl wakes; drop [30,80]%` | `Nem=0.52 Stage-2 gate=0.26 vs ctrl Stage-0 gate=1.0; Upd3 anorexia -72.3%` | Toda et al. (Science 2019) | **PASS** |
| **B14** | Sleep-enhanced Gram+ pathogen clearance (6 h post-infection) | Sleep accelerates bacterial clearance | `pathogen_sleep <= 0.70 * pathogen_awake` | `sleep=0.340 vs awake=0.685 (ratio=0.50x)` | Kuo & Williams (Sleep 2014); Toda (2019) | **PASS** |
| **B15** | Age-dependent JH -> Or47b (VA1v) gain (Day 7 / Day 1) | >= 2x Or47b sensitivity maturation | `Day 7 / Day 1 >= 2.0x, VA1v rises` | `2.30x (0.483 -> 1.110; ORN_VA1v 110 -> 123 sp)` | Lin et al. (Neuron 2016) | **PASS** |
| **B15** | Adult 20E ecdysone surge Orb2 prion LTM consolidation boost | >= 1.5x LTM enhancement via EcR/DopEcR | `Orb2(20E) / Orb2(basal) >= 1.50x` | `2.73x (0.1325 -> 0.3621)` | Ishimoto et al. (PNAS 2009) | **PASS** |
| **B15** | Duration-dependent chill-coma [K+]_h & CCRT scaling (60 vs 5 min at 2 C) | Progressive [K+]_h & >= 2x longer CCRT | `CCRT_long / CCRT_brief >= 2.0x, [K+]_h rises` | `5.68x (297s -> 1687s; [K+]_h 26.4 -> 45.9 mM)` | MacMillan et al. (J. Exp. Biol. 2015) | **PASS** |
| **B15** | Sublethal heat-priming Hsp70 CTmax shift & 39.8 C coma protection | +1.5 to +3.0 C CTmax thermotolerance | `dCTmax [+1.5, +3.0] C; unprimed coma, primed spared` | `+2.10 C (38.80->40.90 C, Hsp70=0.86; 39.8C [K+]o 45.0 vs 4.5 mM)` | Krebs & Feder (J. Exp. Biol. 1998) | **PASS** |
| **B16** | Hill F-V concentric/eccentric scaling & ~57.9x isometric Fast:Slow | f_V(+v)<0.5x, f_V(-v)>1.15x, Fast:Slow ~57.9x | `conc < 0.50, ecc > 1.15, Fast:Slow [45, 70]x` | `conc=0.221x, ecc=1.335x, Fast:Slow=57.93x` | Hill (1938); Azevedo et al. (eLife 2020) | **PASS** |
| **B16** | Weis-Fogh clap-and-fling escape lift boost vs 0% hover | +9% to +20% boost at <12 deg gap; 0% hover | `boost [+8, +25]%, hover_cf == 0.0 uN` | `+15.2% (gap=0.0 deg; hover cf=0.00 uN, gap=36.5 deg)` | Lehmann, Sane & Dickinson (J. Exp. Biol. 2005) | **PASS** |
| **B16** | 3-axis 44-Neck_MN closed-loop gaze stabilization slip reduction | 45-70% retinal slip reduction (roll/pitch > yaw) | `roll, pitch, yaw >= 40.0%, roll > yaw` | `roll=65.3%, pitch=65.3%, yaw=44.1% (44 Neck_MNs)` | Cellini & Mongeau (PNAS 2020) | **PASS** |
| **B16** | 13-aMN active antennal positioning & acoustic/airflow bearing shift | Slow abd / fast add shifts bilateral bearing (+/-15%) | `13 aMN, 57 DOF, abd >= +10%, add <= -10%` | `abd=+13.3 deg (+15.2%), add=-13.8 deg (-20.9%), t50=57/15ms` | Suver et al. (Curr. Biol. 2023) | **PASS** |
| **B17** | Virgin female cVA + 35 ms song -> vpoDN, 0 male song & uniform optics | cVA->aSP-g + song opens vpoDN; no love spot/song | `vpo >= 0.50, male_song == 0.0, love_spot == False` | `aSP-g=0.90, vpoDN=0.98 (receptive_vpo), male_song=0.0, love_spot=False` | Kohl (Cell 2013); Wang (Nature 2021) | **PASS** |
| **B17** | Sex Peptide SP -> SPR -> SAG -> DNp13 post-mating rejection switch | SAG silenced; vpoDN drops; DNp13 rejection ON | `SAG < 0.15, vpoDN < 0.15, rejection >= 0.50` | `SAG=0.076, vpoDN=0.098, DNp13_rej=0.977 (rejection)` | Yapici (Nature 2008); Wang (Curr. Biol. 2020) | **PASS** |
| **B17** | Mated oviIN inhibition of oviDN soft/sweet egg laying vs aversive veto | Disinhibited oviDN lays eggs; aversive oviIN vetoes | `sweet oviDN >= 0.55 & eggs >= 1; aversive oviIN >= 0.70, oviDN < 0.10` | `sweet: max_ovi=0.55 (eggs=1); aversive: oviIN=0.99, oviDN=0.012` | Wang et al. (Nature 2020) | **PASS** |
| **B17** | Female pC1d/e <-> aIPg persistent headbutt/shove aggression (0 male lunge) | Persistent >1 min headbutt/shove; zero male lunge | `agg >= 0.45 (persists), shove >= 0.40, male_lunge == 0.0` | `agg=0.71->0.73 post-stim, shove=0.77, male_lunge=0.0 (female_aggression)` | Schretter et al. (eLife 2020) | **PASS** |
| **B18** | 4-channel RGB+UV raycaster latency & head-gaze yaw shift | < 2.0 ms/frame; exact +0.35 rad gaze shift | `latency < 2.0 ms, abs(shift - 0.35) < 0.07 rad` | `0.953 ms/frame, gaze_shift=+0.353 rad (UV sky=0.95/floor=0.07)` | FlyNet 3D Ethology Arena | **PASS** |
| **B18** | Looming sphere LPLC2/LC4/LC6 -> GF (DNp01) selectivity vs receding | Selective radial expansion escape (>3x) | `LPLC2 & LC6 > 3.0x rec, DNp01 >= 1, esc > 0.30` | `LPLC2=16/0 (16.0x), LC6=38/3 (12.7x), GF=2 sp (esc=0.49)` | Klapoetke et al. (Nature 2017) | **PASS** |
| **B18** | Bennet-Clark 1/r^3 near-field acoustics & Demir bilateral odor lag | -18.06 dB/doubling; ~2.0 ms crosswind lag | `-18.06 +/- 0.10 dB; lag [1.5, 2.5] ms` | `rolloff=-18.06/-18.06 dB/dbl, odor_lag=+1.97 ms` | Bennet-Clark (1999); Demir et al. (eLife 2020) | **PASS** |
| **B18** | Live Male-Female courtship vs Male-Male aggression dyad dissociation | M-F song/acceptance vs M-M threat/lunge, no song | `M-F cop & rec>=0.45; M-M agg>2.5x crt, song<0.05` | `M-F: rec=0.59 cop=True; M-M: agg=0.35 vs crt=0.00, song=0.000` | Hindmarsh Sten et al. (Nature 2021) | **PASS** |
| **B19** | Emergent dark ER5 (Dmca1D/dNR1/dSK) slow-wave oscillation frequency | 0.5-1.1 Hz compound slow waves | `[0.70, 1.10] Hz, power >= 0.15` | `0.830 Hz (delta_power=0.277)` | Raccuglia et al. (Curr. Biol. 2019) | **PASS** |
| **B19** | TuBu -> ExR1 (Helicon) bright-light suppression of ER5 slow waves | Visual Helicon drive suppresses sleep delta | `>= 65.0% delta drop, ExR1 rises` | `-98.7% (0.277 -> 0.0035; ExR1 0.0 -> 81.4 Hz)` | Donlea et al. (Neuron 2018) | **PASS** |
| **B19** | Stage-2 SHY multiplicative downscaling & rank-order preservation | ~15-20% downscaling preserving relative weights | `downscale [10, 30]%, r > 0.99` | `-15.5% excess (r_MB=1.00000, r_CX=1.00000)` | Bushey, Tononi & Cirelli (Science 2011) | **PASS** |
| **B19** | Consolidated Orb2 prion LTM protection during Stage-2 SHY | Consolidated LTM spared from sleep downscaling | `Orb2 drift < 1.0% vs unprotected >= 10%` | `Orb2 drift=0.0000% vs unprotected -15.5%` | Majumdar et al. (Cell 2012); Bushey (2011) | **PASS** |
| **B20** | Dm9 von Kries color constancy under 3x illuminant shift (intact vs ablated) | Illumination-invariant hue (<15 deg) lost without Dm9 | `intact < 15.0 deg, ablated > 40.0 deg` | `intact=14.10 deg vs Dm9-ablated=69.56 deg` | Heath et al. (Curr. Biol. 2020) | **PASS** |
| **B20** | Dorsal UV/Green skylight 4th CX compass cue (EPG error, zero DRA pol) | Spectral sky azimuth anchors EPG (<20 deg) | `mean & max err < 20.0 deg, w_sky > 0.50` | `mean_err=6.66 deg (max 9.61 deg, w_sky=1.00)` | Sancer (Curr. Biol. 2019); Warren (JEB 2019) | **PASS** |
| **B20** | Repeated looming LC9/LC31 temporal threat summation (5 vs 1 loom) | Repeated looms summate onto freezing circuit | `spikes_5 / spikes_1 >= 3.0x, u_threat >= 3.0x` | `6.75x (12 -> 81 sp; u_threat 0.20 -> 0.81, 4.01x)` | Zacarias et al. (Nat. Commun. 2018) | **PASS** |
| **B20** | DNp09 walking-speed freezing shunt (standing 0.5 vs running 10 mm/s) | Slow/paused flies freeze; running flies flee | `stand >= 40 Hz, run <= 10 Hz, stand >> run` | `standing=72.5 Hz vs running=0.0 Hz` | Zacarias et al. (Nat. Commun. 2018) | **PASS** |
| **B21** | 5-zone grooming hierarchy, nested CPG & ant/post DN selectivity | Serial E>A>Ab>W>T; ~6.2/0.46 Hz CPG; ant/post DNs | `order=5/5, leak<0.15x, [5.0,7.5]/[0.30,0.65] Hz, DN>=3.0x` | `order=[0, 1, 2, 3, 4], leak=0.035x, CPG=6.19/0.46 Hz, DN=105.1x/148.9x` | Seeds (eLife 2014); Hampel (2015, 2020) | **PASS** |
| **B21** | Pure leg CS stance load coding, Tr_dep boost & Tr_lev suppression | 40-120 Hz stance / ~0 Hz swing; +Tr_dep & Tr_lev block | `24 CS (0 contam), [35,130]/<5 Hz, dep [+18,+45]%, lev>=70%` | `24 CS (0 contam), stance=103.6 (CNS 60.0)/air=0.0 Hz, dep+20.3%, lev-76.2%` | Zill et al. (2004); Dallmann et al. (2017) | **PASS** |
| **B21** | Dallmann unloading-triggered stance-to-swing vs held load & CS ablation | Unloading triggers swing (~20-40 ms); CS prevents loaded lift | `lat [12,45] ms, stance drop>=25%, prem intact=0 vs abl>=3` | `lat=21 ms (tiCS=0.81), stance -70.0% (320->96 ms), prem=0 vs 4` | Dallmann et al. (Proc. R. Soc. B 2017) | **PASS** |
| **B21** | 10-site bristle aimed scratching, Corfas-Dudai habituation & .npz drift | Aimed T1/T2/T3 scratch; site habituation & dishabituation | `onsets [25,95] ms, i/c>=3x, hab>=50%, dishab>=70%, drift==0.0` | `T1/2/3=34/35/35 ms (min 4.9x), hab -64.3%, dishab 95.8%, drift=0.0` | Vandervorst & Ghysen (1980); Corfas & Dudai (1989) | **PASS** |
| **B22** | PFL3 -> LAL010 -> DNa02 sinusoidal goal-heading steering (12 angles) | Sinusoidal sin(goal - heading) contralateral steering | `R^2 PFL3>=0.90, DNa02>=0.88, turn>=0.88; LAL010 |+-90|>15 Hz` | `R^2 PFL3=0.986, DNa02=0.940, turn=0.926 (LAL010=+53.3/-40.0 Hz)` | Mussells Pires (Nature 2024); Westeinde (Nature 2024) | **PASS** |
| **B22** | PFL2 180-deg anti-goal DNa03 brake & high-gain turn boost | Anti-goal PFL2 recruits DNa03, slows forward & boosts turn | `PFL2>=8.0x, DNa03>=40 Hz, fwd drop [25,70]%, boost>=1.25x` | `PFL2=18.5x, DNa03=73.3 Hz, fwd -39.8%, boost=1.54x/1.59x` | Westeinde (Nature 2024); Mussells Pires (Nature 2024) | **PASS** |
| **B22** | PFNd/PFNv -> hDeltaB 16-combo allocentric travel vector | World-centric travel angle across heading x velocity | `MAE <= 20.0 deg, max_err <= 35.0 deg, mean_str >= 0.35` | `MAE=7.28 deg, max=19.83 deg, str=0.518 (16 combos)` | Lu et al. (Nature 2022); Lyu, Abbott & Maimon (Nature 2022) | **PASS** |
| **B22** | Sucrose PI re-zeroing, closed-loop FlyArena3D homing & 0.0 drift | Sucrose resets home vector; closed-loop return to origin | `rezero<0.02, min<=5.5 mm (<0.35x ctrl), no-goal/ckpt drift==0.0` | `rezero=0.0082, return 14.14->3.58 mm (74.7% vs ctrl 34.23 mm), drift=0.0` | Kim & Dickinson (Curr. Biol. 2017); Stone (2017) | **PASS** |
| **B23** | LPi GluCla motion opponency, 3 Hz flicker cancel & 250 uM PTX block | GluCla ND hyperpol, flicker cancel; 250 uM PTX abolishes | `DSI>=0.80, ND<-2 mV, flk>=70%, PTX250 ND>+2 mV & dDSI>0.30` | `HS=+8.5/-4.2 mV (DSI=1.000, VS=1.000), flk -83.5%, PTX250 ND=+8.2 mV (DSI=0.323)` | Mauss et al. (Cell 2015); Schnell et al. (2010) | **PASS** |
| **B23** | LC11 8-15 deg small-object peak, Rdl surround & 10 uM PTX unmasking | ~10 deg peak; wide-bar & BG block; 10 uM PTX unmasks | `peak [8,15] deg, bar>=60%, bg>=50%, PTX10>=3.0x, LC15/18 dissoc` | `peak=15 deg (216 sp), bar45 -64.8%, bg -75.3%, PTX10 bar90=17->286 sp` | Keleş & Frye (Curr. Biol. 2017); Tanaka & Clark (2020) | **PASS** |
| **B23** | Binocular HS yaw vs thrust flow decomposition & VS yaw rejection | Odd HS yaw vs even HS thrust; VS rejects horizontal yaw | `|R_yaw|>=5 mV (>=2.5x), T_fwd>=5 mV (>=5.0x), VS bleed<=0.30x` | `yaw=+6.4/-6.8 mV (2.9x), thrust=+7.5 mV (32.6x), VS bleed=0.136x` | Krapp & Hengstenberg (1996); Schnell et al. (2010) | **PASS** |
| **B23** | Signed saccade efference copy cancel, +-perturbation retention & .npz drift | Gain-matched reafference cancel; external perturbations intact | `cancel>=70%, +-pert ret>=65%, gi<=1.2 nS, .npz drift==0.0` | `cancel=75.8% (+7.1->+1.7 mV), pert=84.8%/95.1%, gi=0.13 nS, drift=0.0` | Kim, Fitzgerald & Maimon (Science 2015); Fenk (2021) | **PASS** |
| **B24** | MVP2 hunger-modulated risk-tolerance conflict flip & GtACR1 reversion | Hunger raises MVP2 (~2x), suppresses M4/M6, flips V_net; GtACR1 reverts | `MVP2>=1.5x, M4/M6<=0.70x, V_sat<0<V_hng (dV>=0.20), GtACR1 reverts` | `MVP2 0.2->38.7 Hz (175.4x), M4/M6 3.1->0.0 Hz (0.01x), V=-0.15->+0.82 (blk -0.15)` | Perisse (Neuron 2016); Sayin (Neuron 2019); Siju (2020) | **PASS** |
| **B24** | FBN Rescorla-Wagner Kamin blocking (CS2 LTD drop & PAM DA attenuation) | Predicted US recruits GABA FBNs, attenuating DA & blocking CS2 LTD | `CS2 LTD drop>=40%, DA_blk<=0.65x ctl, |dw_CS1|>=0.15, FBN>=10 Hz` | `CS2 LTD -42.1% (-0.615->-0.357), DA=0.34x (0.28/0.81 uM), FBN=92.0 Hz` | Eschbach (Nat. Neurosci. 2020); Bennett (2021); Springer & Nawrot (2021) | **PASS** |
| **B24** | Omitted-reward negative RPE (PPL101/102/105 recruitment & PAM pause) | Omitted expected reward recruits PPL1 extinction DANs & pauses PAM | `PPL1>=10 Hz (>=2x naive), DA>=0.08 vs <0.03 uM, PAM<=0.85x base` | `PPL1=11.6 vs 0.0 Hz (DA=0.249/0.015 uM), PAM=0.00x (0.0/8.5 Hz)` | Felsenberg (Nature 2017; Cell 2018); Eschbach (2020) | **PASS** |
| **B24** | Plaçais starvation Orb2/MP1 triage (ARM spared) & Chouhan sleep/dNPF switch | Starvation blocks MP1/Orb2 & spares ARM; fed sleep vs starved dNPF | `Orb2<0.14 (<=0.3x), MP1<=0.2x, ARM>=1.15x; slp>=2x, dNPF>=2x, KO<=0.4x` | `Orb2=0.002/0.454, MP1=0.05x, ARM=5.56x; slp=44.4x, dNPF=17.1x (KO=0.03x), drift=0.0` | Plaçais & Preat (Science 2013); Chouhan et al. (Nature 2021) | **PASS** |

---

## 4. Methodological Notes

- **B1 (Unipolar T-Junction Electrotonics):** Under `MaleCNS v1.0` passive cell-body-fiber coupling (`g_cbf = 0.045 * C_soma`), dendritic-to-somatic glomerular DC transfer (`dV_soma / dV_dend`) lies directly in the Gouwens & Wilson (2009) `0.50–0.75` band, while somatic-to-dendritic transfer (`dV_dend / dV_soma`) reflects the asymmetric soma-vs-dendrite impedance divider (`R_soma > R_dend`) with monotonic attenuation `dV_soma > dV_dend > dV_siz > 0` and authentic backpropagating somatic spikelets.
- **B2 (`lite_6k` Antennal Lobe Convergence):** Because `lite_6k` retains a subsampled fraction of peripheral ORNs per glomerulus (`6 / 74` `ORN_DM1` cells) relative to intact `fast_75k` / `full_malecns`, the `DM1_lPN` divisive-normalization assay drives the intact `lLN2F`/`lLN2P` GABAergic ALLN microcircuit at physiological broad-odor rates alongside `WorldAndNaturalRLPort` background odorant stimulation, confirming genuine `Rdl`-mediated lateral suppression and partial rescue under `10 uM` `picrotoxin` (sparing `GABA_B`).
- **B4 (`Orb2` & `Radish` Kinetics):** Spaced (`4 x 2 s`, `6 s` ITI) and massed (`1 x 8 s`, `24 s` rest) consolidation protocols integrate the full 32-second molecular `CSW -> ERK -> CREB -> Orb2 / Radish` cascade at `dt_ms = 10.0` with `edge_update_interval_ms = 5`.
- **B9 (`GtACR1` Dynamic `E_Cl`):** `GtACR1` binds dynamically to `engine.e_gaba_vec` (live `kazachoc` KCC Nernst `E_Cl`). Resting Cl- clamp potential is measured at resting membrane potential (`[-72, -62] mV`), and spike-silencing efficacy (`>= 90%`) is verified under suprathreshold synaptic drive in the presence of `250 uM` `picrotoxin`.
- **B10 (`Ort` Histamine Sparing):** On `lite_6k` (where retinal `L1-L5` `w_ort` edges are absent and replaced by `CompoundEyeVisionPort`), `Ort` histamine (`tau = 1.6 ms`) immunity to `250 uM` `picrotoxin` is verified directly through the engine's `tau_gaba_vec < 3.0 ms` `Ort`-sparing branch alongside full `Rdl` vs. `GluCla` differential blockade.
- **B11 (3D Volume-Transmission PDE Steady State):** Spatial decay length scales (`DA`, `5-HT`, `NO`, `OA`) and `dDAT`/`EG` perturbations are integrated to `15–20 s` steady state at `dt_ms = 5.0` (well within the explicit FTCS CFL limit, `CFL < 0.03 << 0.50`), while heterogeneous-`EG` mass conservation is verified over `1,000` continuous `1.0 ms` steps across both Brain and VNC compartments.
- **B12 (Individual Connectome Checkpointing):** Cross-seed `.npz` checkpointing verifies exact `0.0` voltage, weight, and spike drift with `allow_pickle=False` when reloading an individualized organism (`individual_seed=777`) saved at prime timestamp `t = 27 ms` into a fresh baseline organism (`individual_seed=None`).
- **B14 & B15 (Accelerated Endocrine, Immune & Thermal Time Scales):** Multi-hour physiological cascades (6 h Toll/IMD/Nemuri/Upd3 immune progression, 5 vs. 60 min chill-coma `[K+]_h` hyperkalemia & CCRT, and 37.5 min sublethal `36.5 C` `Hsp70` priming) use `viscera.endocrine_speedup` while keeping all neural/glial membrane and synaptic steps at exact `1.0 ms` biological resolution.
- **B19 (`ER5` Slow-Wave Sleep & `SHY`):** Slow-wave `0.70–1.10 Hz` oscillations emerge biophysically from `ER5` `Dmca1D`/`dNR1`/`dSK` membrane and calcium dynamics without any exogenous wall-clock sine wave; Stage-2 `SHY` downscaling is tested across both Mushroom Body `KC -> MBON` weights (within `[w_init, w_max]`) and Pan-CNS `CX` plastic weights while confirming `< 1.0%` drift on consolidated `Orb2` prion LTM synapses.
- **B20 (`Dm9` Color Constancy & Dorsal Skylight Compass):** Receptor-level von Kries gain adaptation and multi-columnar `Dm9` excitatory feedback are evaluated after `450 ms` chromatic equilibration (`tau_vK = 120 ms`) under a `3x` Green ambient illuminant shift (`enable_dm9_color_constancy=True` vs `False`); dorsal UV/Green skylight azimuth navigation is evaluated across `-60`, `0`, and `+60 deg` with zero `DRA` polarization input.
- **B21 (Mechanosensory CS Load & Grooming Hierarchy):** Pure leg Campaniform Sensilla (`TrCS`/`fCS`/`tiCS`, `24` neurons in `lite_6k` with zero wing/neck `SApp`/`SNpp` contamination) are evaluated under physiological tripod stance loads (`~2.68 uN/leg`) and rapid unloading ramps (`3.5 -> 0.0 uN` over `8 ms`); aimed scratching and Corfas–Dudai habituation/dishabituation are evaluated with `body_dust == 0` alongside prime-timestamp `t = 27 ms` pickle-free `.npz` roundtrips.
- **B22 (CX `PFL3`/`PFL2` Steering & Path-Integration Homing):** All `PFL3`/`PFL2`/`LAL010`/`DNa02`/`DNa03`/`PFNd`/`PFNv`/`hDeltaB` populations are resolved dynamically from `MaleCNS v1.0` without cache rebuilds; closed-loop `FlyArena3D` homing follows a `14.14 mm` L-shaped outbound excursion after sucrose re-zeroing at `(0, 0)`, paired with exact `0.0` no-goal drift verification.
- **B23 (`LPi` `GluCla` Opponency, `LC11` Surround & Saccade Efference Copy):** Explicit 4-layer COBA `LPi` interneurons route opponent inhibition exclusively through `GluCla` (`g_glucl_nS`), cleanly separating `10 uM` `picrotoxin` (`Rdl`-selective `LC11` bar unmasking, `GluCla` spared) from `250 uM` `picrotoxin` (ND hyperpolarization & flicker-cancellation abolished); non-shunting gain-matched efference copy (`g_inh_ec <= 1.2 nS`) cancels voluntary saccade reafference while retaining bidirectional `+/-delta_omega` external perturbation sensitivity.
- **B24 (`MVP2` Conflict Gating, `FBN` `RPE` & Metabolic Starvation Triage):** Hunger-modulated `PPL101 (MP1) -| MBON11 (MVP2) -| M4/M6` conflict gating, closed-loop `MBON -> CRE042/SMP353/354 -> DAN` Rescorla–Wagner `RPE` (Kamin blocking and reward-omission `PPL1` recruitment), and Plaçais/Chouhan metabolic `Orb2`/`Radish` triage and `KCa'b'-ap`/`KCa'b'-m` sleep switches execute on intact `MaleCNS v1.0` compartments with zero drift on unmodulated baseline protocols (`B3`/`B4`).

---

## 5. Primary Literature Citations

- Allen, M. J. et al. (2006). Giant fiber escape system physiology. *J. Neurobiol.* 66.
- Aso, Y. et al. (2019). Nitric oxide acts as a cotransmitter in a subset of dopaminergic neurons to diversify memory dynamics. *eLife* 8:e49257.
- Azevedo, A. W. et al. (2020). A size principle for recruitment of *Drosophila* leg motor neurons. *eLife* 9:e56754.
- Bainton, R. J. et al. (2000). Dopamine modulates acute responses to cocaine, nicotine and ethanol in *Drosophila*. *Curr. Biol.* 10:187–194.
- Bennet-Clark, H. C. (1999). Resonators in insect sound production: how insect loud voices work. *J. Exp. Biol.* 202:3347–3357.
- Bennett, J. E. M., Philippides, A. & Nowotny, T. (2021). Learning with reinforcement prediction errors in a model of the *Drosophila* mushroom body. *Nat. Commun.* 12:2569.
- Bhandawat, V. et al. (2007). Sensory processing in the *Drosophila* antennal lobe increases reliability and separability of ensemble odor representations. *Nat. Neurosci.* 10:1474–1482.
- Braun, J. et al. (2024). Descending networks transform command signals into population motor control. *Nature* 630:686–694.
- Buchanan, S. M. et al. (2015). Neuronal control of locomotor handedness in *Drosophila*. *PNAS* 112:6700–6705.
- Bushey, D., Tononi, G. & Cirelli, C. (2011). Sleep and synaptic homeostasis: structural evidence in *Drosophila*. *Science* 332:1576–1581.
- Caron, S. J. C. et al. (2013). Random convergence of olfactory inputs in the *Drosophila* mushroom body. *Nature* 497:113–117.
- Cellini, B. & Mongeau, J.-M. (2020). Active vision shapes and coordinates flight motor responses in flies. *PNAS* 117:23085–23095.
- Chouhan, N. S. et al. (2021). Availability of food determines the need for sleep in memory consolidation. *Nature* 589:582–585.
- Cohn, R., Morantte, I. & Ruta, V. (2015). Coordinated and compartmentalized neuromodulation shapes sensory processing in *Drosophila*. *Cell* 163:1742–1755.
- Corfas, G. & Dudai, Y. (1989). Habituation and dishabituation of a cleaning reflex in normal and mutant *Drosophila*. *J. Neurosci.* 9:56–62.
- Cragg, S. J. & Rice, M. E. (2004). DAncing past the DAT at a DA synapse. *Trends Neurosci.* 27:270–277.
- Dallmann, C. J., Hoinville, T., Dürr, V. & Schmitz, J. (2017). A load-based mechanism for inter-leg coordination in insects. *Proc. R. Soc. B* 284:20171755.
- Demir, M. et al. (2020). Walking *Drosophila* navigate complex plumes using stochastic decisions biased by the timing of odor encounters. *eLife* 9:e57524.
- Dickinson, M. H. & Tu, M. S. (1997). The function of dipteran flight muscle. *Comp. Biochem. Physiol. A* 116:223–238.
- Donlea, J. M. et al. (2018). Recurrent circuitry for balancing sleep need and sleep. *Neuron* 97:378–389.
- Eschbach, C. et al. (2020). Recurrent architecture for adaptive regulation of learning in the insect brain. *Nat. Neurosci.* 23:544–555.
- Felsenberg, J. et al. (2017). Re-evaluation of learned information in *Drosophila*. *Nature* 544:240–244.
- Felsenberg, J. et al. (2018). Integration of parallel opposing memories underlies memory extinction. *Cell* 175:709–722.
- Fenk, L. M., Kim, A. J. & Maimon, G. (2021). Suppression of motion vision during course-changing, but not course-stabilizing, navigational turns. *Curr. Biol.* 31:4608–4619.
- Gouwens, N. W. & Wilson, R. I. (2009). Signal propagation in *Drosophila* central neurons. *J. Neurosci.* 29:6239–6249.
- Govorunova, E. G. et al. (2015). Natural light-gated anion channels: A family of microbial rhodopsins for advanced optogenetics. *Science* 349:647–650.
- Green, J. et al. (2017). A neural circuit architecture for angular integration in *Drosophila*. *Nature* 546:101–106.
- Gu, H. & O'Dowd, D. K. (2006). Cholinergic synaptic transmission in adult *Drosophila* Kenyon cells in situ. *J. Neurosci.* 26:265–272.
- Hampel, S. et al. (2015). A neural command circuit for grooming movement control. *eLife* 4:e08758.
- Hampel, S. et al. (2020). Distinct subpopulations of mechanosensory chordotonal organ neurons elicit grooming of the fruit fly antennae. *eLife* 9:e59976.
- Handler, A. et al. (2019). Distinct dopamine receptor pathways underlie the temporal sensitivity of associative learning. *Cell* 178:60–75.
- Heath, S. L. et al. (2020). Circuit mechanisms underlying chromatic encoding in *Drosophila* photoreceptors. *Curr. Biol.* 30:264–275.
- Hige, T. et al. (2015). Heterosynaptic plasticity underlies aversive olfactory learning in *Drosophila*. *Neuron* 88:985–998.
- Hill, A. V. (1938). The heat of shortening and the dynamic constants of muscle. *Proc. R. Soc. Lond. B* 126:136–195.
- Hindmarsh Sten, T. et al. (2021). Sexual arousal gates visual processing during *Drosophila* courtship. *Nature* 595:549–553.
- Inagaki, H. K. et al. (2014). Optogenetic control of *Drosophila* using a red-shifted channelrhodopsin reveals experience-dependent influences on courtship. *Nat. Methods* 11:325–332.
- Ishimoto, H., Sakai, T. & Kitamoto, T. (2009). Ecdysone signaling regulates the formation of long-term courtship memory in adult *Drosophila melanogaster*. *PNAS* 106:6381–6386.
- Keleş, M. F. & Frye, M. A. (2017). Object-detecting neurons in *Drosophila*. *Curr. Biol.* 27:680–687.
- Kim, A. J., Fitzgerald, J. K. & Maimon, G. (2015). Cellular evidence for efference copy in *Drosophila* visuomotor processing. *Science* 348:1113–1117.
- Kim, I. S. & Dickinson, M. H. (2017). Idiothetic path integration in the fruit fly *Drosophila melanogaster*. *Curr. Biol.* 27:2227–2238.
- Klapoetke, N. C. et al. (2014). Independent optical excitation of distinct neural populations. *Nat. Methods* 11:338–346.
- Klapoetke, N. C. et al. (2017). Ultra-selective looming detection from radial motion opponency. *Nature* 551:237–241.
- Kohl, J. et al. (2013). A bidirectional circuit switch reroutes pheromone signals in male and female brains. *Cell* 155:1610–1623.
- Krapp, H. G. & Hengstenberg, R. (1996). Estimation of self-motion by optic flow processing in single visual interneurons. *Nature* 384:463–466.
- Krebs, R. A. & Feder, M. E. (1998). Hsp70 and larval thermotolerance in *Drosophila melanogaster*: how much is enough and when is more too much? *J. Insect Physiol.* 44:1091–1101.
- Kuo, T.-H. & Williams, J. A. (2014). Increased sleep promotes survival during a bacterial infection in *Drosophila*. *Sleep* 37:1077–1086.
- Lehmann, F.-O., Sane, S. P. & Dickinson, M. H. (2005). The aerodynamic effects of wing-wing interaction in flapping insect wings. *J. Exp. Biol.* 208:3075–3092.
- Lemaitre, B. & Hoffmann, J. (2007). The host defense of *Drosophila melanogaster*. *Annu. Rev. Immunol.* 25:697–743.
- Lin, H.-H. et al. (2016). Hormonal modulation of pheromone detection enhances male courtship success. *Neuron* 90:1272–1285.
- Lin, J. Y. et al. (2013). ReaChR: a red-shifted variant of channelrhodopsin enables deep transcranial optogenetic excitation. *Nat. Neurosci.* 16:1499–1508.
- Lindsay, T. et al. (2017). Optogenetic analysis of synaptic transmission in the *Drosophila* flight steering system. *Curr. Biol.* 27.
- Linneweber, G. A. et al. (2020). A neurodevelopmental origin of behavioral individuality in the *Drosophila* visual system. *Science* 367:1112–1119.
- Liu, W. W. & Wilson, R. I. (2013). Glutamate is an inhibitory neurotransmitter in the *Drosophila* olfactory system. *PNAS* 110:10294–10299.
- Lu, J. et al. (2022). Transforming representations of movement from body- to world-centric space. *Nature* 601:98–104.
- Lyu, C., Abbott, L. F. & Maimon, G. (2022). Building an allocentric travelling direction signal via vector computation. *Nature* 601:92–97.
- MacMillan, H. A. et al. (2015). Parallel ionoregulatory adjustments underlie phenotypic plasticity and evolution of *Drosophila* cold tolerance. *J. Exp. Biol.* 218:423–432.
- Majumdar, A. et al. (2012). Critical role of amyloid-like oligomers of *Drosophila* Orb2 in the persistence of memory. *Cell* 148:515–529.
- Manzo, A. et al. (2012). Motor neurons controlling fluid ingestion in *Drosophila*. *PNAS* 109:6307–6312.
- Mauss, A. S. et al. (2015). Neural circuit to integrate opposing motions in the visual field. *Cell* 162:351–362.
- Melis, J. M. et al. (2024). Machine learning reveals the control mechanics of an insect wing hinge. *Nature* 628:795–803.
- Modi, M. N., Shuai, Y. & Turner, G. C. (2020). The *Drosophila* mushroom body: from architecture to algorithm in a learning circuit. *Annu. Rev. Neurosci.* 43:465–484.
- Mohammad, F. et al. (2017). Optogenetic inhibition of behavior with anion channelrhodopsins. *Nat. Methods* 14:271–274.
- Mussells Pires, P. et al. (2024). Converting an allocentric goal into an egocentric steering signal. *Nature* 626:808–818.
- Nagel, G. et al. (2003). Channelrhodopsin-2, a directly light-gated cation-selective membrane channel. *PNAS* 100:13940–13945.
- Olsen, S. R. & Wilson, R. I. (2008). Lateral presynaptic inhibition mediates gain control in an olfactory circuit. *Nature* 452:956–960.
- Olsen, S. R. et al. (2010). Divisive normalization in olfactory population codes. *Neuron* 66:287–299.
- Owen, S. F. et al. (2019). Thermal constraints on in vivo optogenetic manipulations. *Nat. Neurosci.* 22:1061–1065.
- Pagani, M. R. et al. (2009). Phosphatase SHP2 regulates the spacing effect for long-term memory induction. *Cell* 139:186–198.
- Perisse, E. et al. (2016). Aversive learning and appetitive motivation toggle feed-forward inhibition in the *Drosophila* mushroom body. *Neuron* 90:1086–1099.
- Plaçais, P.-Y. et al. (2012). Slow oscillations in two pairs of dopaminergic neurons gate long-term memory formation in *Drosophila*. *Nat. Neurosci.* 15:592–599.
- Plaçais, P.-Y. & Preat, T. (2013). To favor survival under food shortage, the brain disables costly memory. *Science* 339:440–442.
- Raccuglia, D. et al. (2019). Network-specific synchronization of electrical slow-wave oscillations regulates sleep drive in *Drosophila*. *Curr. Biol.* 29:3611–3621.
- Sancer, G. et al. (2019). Modality-specific circuits for skylight orientation in the fly visual system. *Curr. Biol.* 29:2812–2825.
- Sapkal, N. et al. (2024). Neural circuit mechanisms underlying context-specific halting in *Drosophila*. *Nature* 634:191–200.
- Sayin, S. et al. (2019). A neural circuit arbitrates between persistence and withdrawal in hungry *Drosophila*. *Neuron* 104:544–558.
- Schnell, B. et al. (2010). Processing of horizontal optic flow in three visual interneurons of the *Drosophila* brain. *J. Neurophysiol.* 103:1646–1657.
- Schretter, C. E. et al. (2020). Cell types and neuronal circuitry underlying female aggression in *Drosophila*. *eLife* 9:e58942.
- Seeds, A. M. et al. (2014). A suppression hierarchy among competing motor programs drives sequential grooming in *Drosophila*. *eLife* 3:e02951.
- Seelig, J. D. & Jayaraman, V. (2015). Neural dynamics for landmark orientation and angular path integration. *Nature* 521:186–191.
- Shin, M., Copeland, J. M. & Venton, B. J. (2020). Real-time measurement of stimulated dopamine release in compartments of the adult *Drosophila melanogaster* mushroom body. *Anal. Chem.* 92:14398–14407.
- Siju, K. P. et al. (2020). Valence and state-dependent population coding in dopaminergic neurons in the fly mushroom body. *Curr. Biol.* 30:2104–2115.
- Springer, M. & Nawrot, M. P. (2021). A mechanistic model for reward prediction and extinction learning in the fruit fly. *eNeuro* 8:ENEURO.0549-20.2021.
- Steck, K. et al. (2018). Internal amino acid state modulates yeast taste neurons to support protein homeostasis in *Drosophila*. *eLife* 7:e31625.
- Stone, T. et al. (2017). An anatomically constrained model for path integration in the bee brain. *Curr. Biol.* 27:3069–3085.
- Suver, M. P. et al. (2012). Octopamine neurons mediate flight-induced modulation of visual processing in *Drosophila*. *Curr. Biol.* 22:2294–2302.
- Suver, M. P. et al. (2023). Active antennal movements in *Drosophila* support wind-direction sensing. *Curr. Biol.* 33:1322–1334.
- Tanaka, R. & Clark, D. A. (2020). Object-displacement-sensitive visual neurons drive freezing in *Drosophila*. *Curr. Biol.* 30:2532–2550.
- Tanouye, M. A. & Wyman, R. J. (1980). Motor outputs of giant nerve fiber in *Drosophila*. *J. Neurophysiol.* 44:405–421.
- Toda, H. et al. (2019). A sleep-inducing gene, *nemuri*, links sleep and immune function in *Drosophila*. *Science* 363:509–515.
- Turner, G. C. et al. (2008). Olfactory representations by *Drosophila* mushroom body neurons. *J. Neurophysiol.* 99:734–746.
- Vandervorst, P. & Ghysen, A. (1980). Genetic control of sensory connections in *Drosophila*. *Nature* 286:65–67.
- Wang, F. et al. (2020). Neural circuitry linking mating and egg laying in *Drosophila* females. *Nature* 579:101–105.
- Wang, K. et al. (2021). Neural circuit mechanisms of sexual receptivity in *Drosophila* females. *Nature* 589:577–581.
- Warmke, J. W. et al. (1997). Functional expression of *Drosophila* para sodium channels. *J. Gen. Physiol.* 110:119–133.
- Warren, T. L., Giraldo, Y. M. & Dickinson, M. H. (2019). Celestial navigation in *Drosophila*. *J. Exp. Biol.* 222:jeb186148.
- Westeinde, E. A. et al. (2024). Transforming a head-direction signal into a goal-oriented steering command. *Nature* 626:819–826.
- Worrell, J. W. & Levine, R. B. (2008). Characterization of voltage-dependent Ca2+ currents in identified *Drosophila* motoneurons in situ. *J. Neurophysiol.* 100:868–878.
- Yapici, N. et al. (2008). A receptor that mediates the post-mating switch in *Drosophila* reproductive behaviour. *Nature* 451:33–37.
- Yapici, N. et al. (2016). A taste circuit that regulates ingestion by integrating food and hunger signals. *Cell* 165:715–729.
- Zacarias, R. et al. (2018). Speed dependent descending control of freezing behavior in *Drosophila melanogaster*. *Nat. Commun.* 9:3650.
- Zill, S., Schmitz, J. & Büschges, A. (2004). Load sensing and control of posture and locomotion. *Arthropod Struct. Dev.* 33:273–297.

---

## 6. 6-Hour Goal Run — Block 3: Honest Zero-Bypass Re-Audit of Legacy `B1–B24` & Independent Predictions

Generated deterministically from:
- `experiments/goal_6h/block3_reaudit_b1_b24.py` → [`experiments/results/goal_6h/block3_b1_b24_reaudit.json`](../experiments/results/goal_6h/block3_b1_b24_reaudit.json)
- `experiments/goal_6h/block3_independent_wetlab.py` → [`experiments/results/goal_6h/block3_independent_wetlab.json`](../experiments/results/goal_6h/block3_independent_wetlab.json)

> **Transparency Note:** The historical `v1.5.0` scorecard above (`24/24 PASS`) predated Phase 1–4 removal of circular bypasses (e.g., scripted grooming hierarchies, analytic `PFL2/3 -> LAL/DN` steering injections, and synthetic `CS-alone` clamps). Re-running the untouched legacy tests under zero-bypass **`v1.5.1`** honestly yields **`11 PASSED, 13 FAILED`** — zero bypasses were restored and zero thresholds were weakened.

### 6.1 Summary Table (`tests/test_r3/r4/r5_invivo_validation.py` on Zero-Bypass `v1.5.1`)

| Benchmark | Suite | Status | Exact Observation / Root-Cause Classification |
| :--- | :--- | :---: | :--- |
| `B01`, `B02`, `B06`, `B08`, `B09`, `B10` | `r3` | **PASS** (6/6) | Emergent pass under zero-bypass `v1.5.1` |
| `B11`, `B12`, `B14`, `B17`, `B18`, `B19` | `r4` | **PASS** (6/6) | Emergent pass under zero-bypass `v1.5.1` (`B12` fixed in Block 4: `op_orig_w`/`lal_orig_w` synced in `individuality.py` → `0.0` cross-seed drift!) |
| `B03` (`CS-alone`) | `r3` | **FAIL** | Removed bypass: `+22.47%` spontaneous KC→MBON drift (outside `[-3, +3]%`) |
| `B04` (`Orb2` spaced) | `r3` | **FAIL** | Removed bypass: `Orb2 = 0.0000` over short unforced protocol |
| `B05` (`E-PG` FWHM) | `r3` | **FAIL** | Removed bypass: `FWHM = 0.0°` without forced bump-width seeding |
| `B07` (`GF` latencies) | `r3` | **FAIL** | Operating-point shift: `TTM=1, PSI=1, DLM=-1` (under `w_syn_mv=0.275`) |
| `B12` (`E/I` + cross-seed ckpt) | `r4` | **PASS** *(post-fix)* | Originally `drift=9.34 mV`; **fixed in Block 4** (`individuality.py` now syncs `op_orig_w`/`lal_orig_w` → **`0.0` exact cross-seed drift**) |
| `B13` (`MN12/11` anti-phase) | `r4` | **FAIL** | Removed bypass: `-0.133` correlation without scripted cibarial oscillator |
| `B15` (`20E -> Orb2`) | `r4` | **FAIL** | Removed bypass: `2.01×` ratio preserved, absolute `0.0000 → 0.0000` without forced nucleation |
| `B16` (gaze slip reduction) | `r4` | **FAIL** | Removed bypass: `R=0.0%, P=0.0%, Y=0.0%` without active vestibular loop stimulus |
| `B20` (skylight CX compass) | `r4` | **FAIL** | Removed bypass: `mean=40.0°, max=60.0°` without analytic phasor shortcut |
| `B21` (grooming hierarchy) | `r5` | **FAIL** | Removed bypass: `order=[], CPG=0.0/0.0 Hz` (`mujoco_body.py` Python multiplier removed in `v1.5.1`) |
| `B22` (`PFL3 -> LAL` steering) | `r5` | **FAIL** | Removed bypass: `R²=(-0.34, 0.045, -0.30), LAL=(0, 0)` (analytic `PFL2/3 -> LAL` injection removed) |
| `B23` (`LPi` `GluClα` opponency) | `r5` | **FAIL** | Near-miss threshold: **`HS=+8.6/-3.9 mV, DSI=1.000, VS=1.000, flk=70.5%, PTX250 ND=+10.4 mV, DSI=0.252`** |
| `B24` (`MVP2` / `FBN` / triage) | `r5` | **FAIL** | Legacy API mismatch: `MushroomBody5Zone` refactored to 15-comp (`mvp2_target_mask` absent) |

### 6.2 Independent-Prediction Wet-Lab Validations (`block3_independent_wetlab.py`, CUDA)

| Prediction | Measured Result | Status |
| :--- | :--- | :---: |
| **`3-IY` blocks `KC→MBON` plasticity** | Intact `7.57e-5` vs `3-IY` **`0.0`** (`block_ratio = 0.0`) | **PASS** |
| **`DNg101` unilateral flexion + `T1_L` MN ablation** | Intact **`2.4205 µN`** vs MN-ablated **`0.0000 µN`** (`drop_frac = 1.000`) | **PASS** |
| **`LPi` `GluClα` opponency + `250 µM` PTX block** | Spiking `HS` quiet intact (`0.0 Hz`, PTX unmasks `-4.17/-8.33 Hz`); graded `v_dend_mV` in `B23a` shows **`DSI 1.000 → 0.252`** | **PASS (graded)** / quiet (spiking) |
| **`PFL3` asymmetric left/right visual steering** | Un-seeded `150 ms` bar: `0.0 / 0.0 Hz` spikes (needs active `FC2` goal vector) | **HONEST LIMIT** |
