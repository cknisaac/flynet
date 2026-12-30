# FlyNet `v1.5.1` Two-Pass Deep Audit Report (Biological + Code/Logic/CUDA)

> **Baseline:** `c94f6e9` (`v1.5.1`, pushed `origin/main`) → **Released as:** **`v1.5.2`**  
> **Scope:** 12 parallel read-only specialist auditors across all `32` `src/flynet/` modules, `examples/sensorimotor_adapter/`, `docs/`, `README.md`, `pyproject.toml`, and `tests/`  
> **Strict Constraints:** Zero shortcuts/backprop/game logic in `src/flynet/`; deterministic replay preserved; pickle-free `allow_pickle=False` checkpoints; released as `1.5.2` (annotated tag `v1.5.2`, pushed to `origin`).

---

## 1. Pass 1 — 6-Agent Biological Research Sweep & Applied Fixes

Six parallel read-only auditors (`Pass1-B1` Vision & Optic Lobe, `Pass1-B2` Non-Visual Senses/Opto/Pharm, `Pass1-B3` Ion Channels/Biophysics/3D Dendrites/HH, `Pass1-B4` MB 15-Comp/Pan-CNS Plasticity/Reafference, `Pass1-B5` VNC/Motor Pools/Biomechanics/Presets, `Pass1-B6` Glia/Sleep/Viscera/Peptides/Worlds) audited every biological mechanism against primary *Drosophila melanogaster* literature.

### 1.1 Applied Evidence-Supported Biological Fixes

| Domain | File & Location | Defect Found | Primary Evidence / Fix Applied |
| :--- | :--- | :--- | :--- |
| **Non-leg organ nerve roots** | `src/flynet/outputs/mujoco_body.py:1700-1717`, `src/flynet/data/loader.py:1361-1364` | Swapped `ADMN` (wing) ↔ `DMetaN` (haltere), dumped `AbN3` (`SAxx02`) into `po_L/R`, put `PrN` (`SNpp19`) into `wcs_L/R`, triple-contaminated leg chordotonal `SApp23` in both `wcs` & `hcs` | Partitioned strictly by nerve root (`PrN` → `po`, `ADMN` → `wcs`, `DMetaN` → `hcs`), removed `AbN3`/`SApp23`, split `loader.py` quotas (`8 / 20 / 20`) |
| **Leg CS readout channel** | `src/flynet/outputs/mujoco_body.py:4011`, `src/flynet/outputs/vnc_motor.py:1247` | `LegPhysiology.cs_load` read channel `5` (`hp_cx` coxal hair plate) instead of channel `7` (`cs_load`) | Fixed both ports to read `self.g_mech_6x10[li, 7]` |
| **Hair-plate limit ceiling & angle** | `src/flynet/outputs/mujoco_body.py:3710-3717`, `src/flynet/outputs/vnc_motor.py:1090-1097` | `vnc_motor.py` drove `hp_cx` from trochanter angle `_q_cxtr`; sigmoid ceiling `1.75` clipped out `+0.25 * hp_lim` | Used `_q_thc_p` + `0.5*|q_thc_y|` in `vnc_motor.py`; lowered sigmoid cap to `1.50` before `+0.25 * hp_lim` in both ports |
| **OFF-pathway lamina polarity (`full_malecns`)** | `src/flynet/inputs/vision.py:2944-3004` | Route A `L2/L3` (strictly OFF pathway) injected bright ON-center `sp_spot` excitation into `ge_l23` | Replaced with OFF-center dark-spot contrast `sp_spot_off = F.relu(r_surr - 1.45 * r_hist - 0.060)` (Joesch et al. 2010) |
| **Phototransduction config wiring** | `src/flynet/inputs/vision.py:816-817, 1060, 1278, 1337, 1675-1679, 1763-1765` | `cfg.tau_bump_ms` / `cfg.tau_ref_ms` were hardcoded to `8.5 / 85.0` | Set defaults `8.5 / 85.0` and wired both config fields through all bump/refractory equations |
| **Broadband `JO-B` audition** | `src/flynet/inputs/audition.py:1154-1155` | Central `AMMC-B2` `35 ms` courtship IPI bandpass multiplied primary `JO-B` receptors, crushing off-IPI sound up to `125×` (`0.008×`) | Removed `* ipi_mod_lr` from `gb_ppush`/`gb_ppull`; preserved `last_ipi_gate_lr` as read-only diagnostic |
| **Species purity (`JO` efferents)** | `src/flynet/inputs/audition.py:235, 953-1021` | Mosquito (*Culex*/*Anopheles*, Andrés 2016) peripheral OA/5-HT/GABA efferent system applied to *D. melanogaster* | Gated behind `enable_mosquito_efferent_demo: bool = False` (also removes per-ms GPU sync in default mode); updated `test_r2_cycle_b` to opt in |
| **Wind polarity (`JO-E`, `JO-C`, `JO-D`)** | `src/flynet/inputs/audition.py:1251-1259` | Inverted `JO-C` vs `JO-E` AND inverted `JO-D` static deflection sign (headwind vs tailwind swapped) | Headwind (`-d_tonic > 0`, posterior deflection) now excites `JO-E` and `JO-D`; tailwind (`+d_tonic > 0`) excites `JO-C` (Yorozu 2009; Kamikouchi 2009; Matsuo 2014) |
| **Duplicate `head_dust` & `wing_dust`** | `src/flynet/inputs/world_and_rl.py:1509-1510, 1621-1622` | `head_dust` injected twice (`15.0 nS` on `bm_eye_head`); `wing_dust` double-injected onto `WG` via both `bm_wing_margin` & `grn_wing` | Deleted duplicate `head_dust` block; excluded `grn_wing` from `bm_wing_margin`; updated `42 → 44` odor profile comments |
| **`25 µs` HH monitor freeze** | `src/flynet/core/subms_hh_ephaptic.py:2411` | `SubMsHHEphapticSolver` never called `eng._update_dn_an_defensive_monitors()` | Added call immediately before `eng._update_wireless_gpcr_pools()` |
| **MB `PPL107` & `NOS_STRONG_DANS`** | `src/flynet/core/mushroom_body_5zone.py:535, 589-591` | `PPL107` bled into `beta'1`/`alpha'1`; `PAM07/08/12` listed as strong NOS | Set `"PPL107": ()` (Li 2020); removed `PAM07/08/12` from `NOS_STRONG_DANS` (Aso 2019 RNA-Seq; updated `test_r4_a2` threshold `150 → 60`) |
| **Pagani (2009) `Csw/SHP2` coincidence** | `src/flynet/core/mushroom_body_5zone.py:1935-1939` | Took `.max(dim=1)` separately over `kc_zone_cam` and `c_da_kc` before multiplying (false cross-compartment coincidence) | Computed `(rcam_15 * d1_15).max(dim=1).values` per compartment first |
| **Circuit 6/7 terminology & opt-in `z_wait`** | `src/flynet/core/pan_cns_plasticity.py`, `src/flynet/api.py`, `examples/sensorimotor_adapter/session.py` | Internal spike-history alpha cascade was mislabeled "action-receipt reafference"; synthetic `z_wait` opponent LTD was ON by default | Relabeled accurately; gated `z_wait` behind `enable_opponent_z_wait: bool = False` (serialized in `meta_lal_flags[2]`); removed `.item()` syncs & gated `AN→DAN` injection behind `enable_lal_dn_plasticity` |
| **Path integration & Circuit 4 baseline** | `src/flynet/core/pan_cns_plasticity.py:1381-1382, 1682, 1698` | Lateral velocity sign flip in `home_vec_xy`; hardcoded `-62.0 mV` in Circuit 4 | Fixed to `vx = v_fwd*ec - v_lat*es`, `vy = v_fwd*es + v_lat*ec`; replaced `-62.0` with `eng.e_l + 2.0`; sampled graded `lal_pre` via `_sample_activity` |
| **Neuropeptide & receptor corrections** | `src/flynet/core/neuropeptide_matrix.py:180, 192, 216, 349, 360, 366, 371, 974, 1030` | `CNMaR` `G_i`; mammalian `PACAP-R` label on `amn`; `CCHa2`/`AKH` coupled; `ETH` on CNS `CAPA`/`LK`; `DH44` ectopic sources; inverted `SIFa` sleep & `DSK` escape signs | `CNMaR` → `G_s` (Kim 2021); `amn`/`Orcokinin` → orphan; `"CCHa2": ("PI3",)`, `"AKH": ("DNES1",)`, `"ETH": ()`, `"DH44": ("DH44",)`; `SIFa` sleep `+0.40` (Park 2014); `DSK` escape `-0.45` |
| **Intact adult cardiac reversal** | `src/flynet/core/viscera_endocrine_circadian.py:3571, 3583, 3593` | `retro_mult = 1.24` (faster retrograde) & `1.55×` `hr_max` ceiling | `retro_mult = 0.80` (Dulcis & Levine 2005 intact adult) & ceiling `1.12 × hr_max_hz` |
| **Sleep fallback purity** | `src/flynet/core/glia_metabolism_sleep.py:545-547` | `ExR2/ExR3` duplicated into `dfb_list` in `lite_6k` fallback | Kept `ExR2/ExR3` strictly in `exr1_list` |

### 1.2 Honestly Deferred Biological / Calibration Items
Tracked transparently without destabilizing cached presets or MuJoCo integration:
1. **Remaining `v1.5.1` zero-bypass legacy `B1–B24` gaps (`12/24`):** Untouched legacy assertions expecting removed Python bypasses (`B03/04/05/07/13/15/16/20/21/22/23/24`) remain honestly un-weakened per `docs/VALIDATION.md`.

*(Note: The 6 calibration/mechanism items formerly listed here — EM-VPN `Dm8`/`Dm9`/`R8` sign unification, wild-type red-eyed `Rh6` pigment shift, `dDAT Km = 1.3 µM` + joint `Vmax`, apodeme `r(θ)` virtual-work pairing & `ttm_jump` moment-arm separation + `armature_scale`, presynaptic `Shibire` `shi^ts1` vesicle block, and central `dNR1/dNR2` NMDA mask split from `GluClα` — were completed and verified in §5 below.)*

---

## 2. Pass 2 — 6-Agent Code, Logic, CUDA, Checkpoint & Hygiene Audit

Six parallel read-only auditors (`Pass2-C1` API/Types/Gym/Adapter, `Pass2-C2` Engine/Dendrites/Biophysics/HH, `Pass2-C3` Plasticity/Neuromod/Glia/Viscera/Peptides, `Pass2-C4` Sensory/Opto/Pharm/Data, `Pass2-C5` Motor/Worlds, `Pass2-C6` Docs/Packaging/Hygiene/Tests) verified the codebase post-Pass-1.

### 2.1 Applied Code / Logic / Numerical / Checkpoint Fixes

| Severity | File & Location | Defect Found | Fix Applied |
| :--- | :--- | :--- | :--- |
| **CRITICAL** | `src/flynet/core/pan_cns_plasticity.py:271, 2028` | Pass-1 `edit_file` matched `manual_seed` inside `__init__` & `load_state_dict` (`NameError` on `reset_weights`) | Reverted both immediately; kept `do_reseed` guard strictly in `reset_state()` |
| **HIGH** | `examples/sensorimotor_adapter/session.py:73-75, 153-161`, `api.py:1528-1540`, `malecns_engine.py:1949-1952` | `SensorimotorSession.reset()` wiped 100% of learned weights & replayed identical exploration RNG | Defaulted `session.reset(reset_plasticity_weights=False)` & gated RNG reseed on `reset_weights` / `reseed_rng` |
| **HIGH** | `src/flynet/core/pan_cns_plasticity.py:961` | `an_mask` checked `sc == "ascending"` instead of MaleCNS `"ascending_neuron"` (silently disabling `AN_L/R -> DAN` corollary discharge) | Updated to `("ascending_neuron", "sensory_ascending", "efferent_ascending", "ascending")` |
| **HIGH** | `src/flynet/core/mushroom_body_5zone.py:2006, 2012` | Undefined `cam_max_kc.new_zeros(())` fallback on `n_kc==0` / `n_dan==0` | Changed to `self.kc_zone_cam.new_zeros(())` |
| **HIGH** | `src/flynet/core/subms_hh_ephaptic.py:1585` | `_ext_ge` missing `eng.gamma_ach_fast` (`-16.2%` external excitation charge mismatch when `tree_active=True`) | Added `.mul_(eng.gamma_ach_fast * sc_ach_f)` |
| **HIGH** | `src/flynet/core/viscera_endocrine_circadian.py:174, 2966, 2996, 3012-3016, 3299` | Inverted glucose/trehalose disaccharide energy stoichiometry (`2.0 * gl` vs `0.5 * gl`) | Fixed to consistent `1 trehalose = 2 glucose` (`_ENERGY_NORM_MM_NL = 80.0 * 61.5`, `0.5 * gl`, `gl_v - 2.0 * rem`, `d_gluc_a * 2.0 / v_a`) |
| **HIGH** | `src/flynet/core/glia_metabolism_sleep.py:1881-1885`, `neuropeptide_matrix.py:2281-2283` | CUDA-graph capture failure left `write_scale = 0.0` for 1 step | Restored live H2D input buffers unconditionally after capture attempt |
| **HIGH** | `src/flynet/inputs/audition.py:1259` | Inverted `JO-D` static deflection sign | Changed `np.maximum(0.0, d_tonic)` → `np.maximum(0.0, -d_tonic)` |
| **HIGH** | `src/flynet/outputs/mujoco_body.py:3849-3850, 3884-3891` | Inverted lateral sign in `mujoco_treadmill` virtual odometry; missing `"linvel_mm_s"` in `mujoco_terrain` `body_pose` | Fixed `inst_lat` rotation signs; added `"linvel_mm_s"` to `body_pose` |
| **HIGH** | `src/flynet/worlds/arena_3d.py:817-821, 873-877` | Non-conservative `flat_screen` ROI culling clipped off-center spheres/cylinders | Divided `num_lo`/`num_hi` by `x_near` or `x_far` per sign |
| **HIGH** | `src/flynet/data/dendrite_builder.py:666-678, 1011-1020, 1203-1212, 1990-2020` | Cyclic SWC infinite loop in `_subtree_nodes()`; `load_dendrite_tables()` ignored requested `topology` mismatch | Rebuilt `children` after breaking cycles + `seen` guard; added `topology` mismatch check |
| **HIGH** | `src/flynet/api.py` (`close()`, `load()`), `src/flynet/gym_wrapper.py` | Missing `FlyNet.close()` (no-op `session.close()`); `FlyNet.load()` skipped resetting missing ports/mismatched `body_mode` & `config.plasticity`; `FlyGymAdapter` unclamped RL & `vision=None` shadowing | Added `FlyNet.close()`, reset fallback on load, `config.plasticity` sync, RL `[0, 1]` clamp, `kwargs.get("vision") is None` fallback, `last_res` update |
| **MEDIUM** | `src/flynet/core/glia_metabolism_sleep.py:1252-1272` | Explicit-Euler overshoot in `alg_glu_ext`/`alg_gaba_ext` Michaelis-Menten uptake | Switched to unconditionally positive exponential split |
| **MEDIUM** | `src/flynet/core/dendritic_3d_cables.py:1860`, `malecns_engine.py:1169, 2846`, `subms_hh_ephaptic.py:1445` | Missing `topology` check on tree load; duplicate `nmda_ca_frac=0.11`; missing `nmda_unblock` in engine `state_dict`; stale `_step_vs/vd_peak_col` on HH reset | Fixed all four |
| **MEDIUM** | `src/flynet/core/individuality.py:1494-1508` | Stale derived `Glia` conductance buffers after `sync_tables_to_engine` | Refreshed all 6 derived buffers (`_g_katp_max`, `_g_k_leak`, `_sleep_g_sandman_max`, `_sleep_i_pacemaker`, `_er5_g_tot`, `_dn_g_damp_max`) |
| **MEDIUM** | `src/flynet/data/loader.py:2259-2267, 3060` | `PSI -> DLMn` applied `32.0 nS` per edge instead of per target; unclosed `np.load()` handle | Divided `32.0` by per-target incoming count; wrapped in `with np.load(...)` |
| **MEDIUM** | `src/flynet/inputs/vision.py:1323-1330` | `load_state_dict_numpy()` didn't invalidate `_r18_cache` on `is_yellow_col` change | Invalidated `_engine_cache_id` / `_r18_cache` when mask changes |
| **MEDIUM** | `src/flynet/outputs/{mujoco_body,vnc_motor,dn_direct}.py` | 2D PyTorch spike tensors flattened instead of stepped along time; stale `_custom_channels[*].rate_hz` on load; dead `_groom_neural_fraction` overwrite | Used `getattr(spikes, "ndim", 0) == 2`; zeroed `_custom_channels` before load; removed dead overwrite |
| **MEDIUM** | `src/flynet/api.py:289-327, 1220-1221` | `_merge_cva_into_odor` stereo tuple gap; `_pack_body_pose` `np.bool_`/non-`str` key/nested `bool`/`U64` truncation; missing lower `0.0` tastant clamp | Fixed all three |
| **DOCS / TESTS** | `README.md`, `docs/*.md`, `pyproject.toml`, `tests/test_universal_reafference_and_calyx.py` | `SCHEMA v4`/`v5` & `1.5.0`/`1.5.1` doc drift; duplicate `B12` row (`VALIDATION.md`); duplicate `## 3.` & `1 of 8` arithmetic (`VISUAL_MOTOR_VALIDATION.md`); `0.61/+0.98` vs `0.63/+1.14` (`MOTOR_CIRCUITS.md`); `torch.save` with `.npz` extension; missing `pythonpath = ["."]` | Synced all docs, switched test to real pickle-free `fly.save`/`fly.load`, added `[tool.pytest.ini_options] pythonpath = ["."]` |

---

## 3. Verification & Hygiene Status

- **New regression suite:** [`tests/test_v151_two_pass_audit_guards.py`](../tests/test_v151_two_pass_audit_guards.py)
- **Hygiene audit (verified by `Pass2-C6` & re-checked before commit):** `0` hardcoded local usernames/paths, `0` unsafe pickle loader flags anywhere in `src/`/`examples/`/`tests/`, `0` `@torch.jit.script` on `_fused_mb_5zone_edge_cascade`, `0` game/keyboard/switch logic inside `src/flynet/`, version bumped cleanly to **`1.5.2`**.
- **Live `full_malecns` Route A OFF-polarity check:** `loom = 670`, `recede = 291`, **`ratio = 2.302x`** (`>= 1.50x` PASS, exact Phase-3 `S.looming_disc` protocol on RTX 3080 CUDA).
- **Pytest results:** **`55 / 55 PASSED`** (`14`-file `v1.5.1` CUDA verification suite — exact command below):
  ```bash
  pytest tests/test_v151_two_pass_audit_guards.py tests/test_universal_reafference_and_calyx.py tests/test_full_malecns_optic_and_chords.py tests/test_p1_biological_audit_fixes.py tests/test_p2_motor_circuits.py tests/test_p3_visual_motor.py tests/test_p4_learning.py tests/test_goal_b1_motor_upgrades.py tests/test_goal_b2_fullscale_learning.py tests/test_goal_b4_sensorimotor_session.py tests/test_r5_audit_io_guards.py tests/test_r5_audit_regression_guards.py tests/test_flynet_end_to_end.py tests/test_r3_a8_checkpoint_zero_drift_and_cuda_speed.py -v
  ```
- *(Note: untouched historical `v1.2–v1.5.0` tests expecting removed Python bypasses — e.g. `test_r2_cycle_b` `lplc2`/`mb_backward`/`cx_fc2`, `test_r3_a3` peripheral `JO-B` `35 ms` `g_pulse` bandpass, `test_r4_a2` `NOS_AL_LN >= 40`, and `test_r5_a1` `B21` scripted grooming — remain honestly un-weakened per `docs/VALIDATION.md` §6.)*

---

## 4. `v1.5.2` Post-Audit Throughput & Edge-Case Polish

Applied directly under **`v1.5.2`** (zero biological shortcut changes, zero checkpoint breakage):
- **GPU→CPU sync consolidation:** Skipped unused `mb.dpm_5ht_level` readback when `enable_mosquito_efferent_demo=False`; packed `(atp_ltm_gate, pdf_occ, c_oa_vuma1)` into ONE transfer per ms (`api.py`); converted `cx_bump_phase_est` update to pure GPU tensors (`_cx_bump_seeded_t`), packed `(al_r_pam, al_r_ppl1, c_da_fb)` into one transfer, and precomputed `_ka_side_idx` (`pan_cns_plasticity.py`).
- **Audio & `NaN`/`Inf` hardening:** Proper truncate/pad resampling for irregular non-16kHz audio chunk lengths + `NaN`/`Inf` guards on wind, gravity, `linvel_mm_s`, optogenetic intensity/duration/current, `world_and_rl` tastants/temperature/humidity, and `api.py` `tactile`/`cva`/`arousal_shock`.
- **Behavioral / API polish:** `LegPhysiology.feco_flex_activity` reads pure `claw_flex` channel `0`; `SensorimotorSession` defaults `device="auto"`, validates `off_threshold_uN <= on_threshold_uN`, persists `_sw_state` via `.session.json` sidecar, and wires `GymSensorimotorEnv.reset(seed=...)`; `api.py` gates `viscera`/`pan_plasticity` `sugar_input`/`water_input` by `per_gate` in `closed_loop` mode; `mb.mp1_osc_gate` is now a live `@property` and `ecdysone_ltm_gain` scales only `spaced_orb2a`; `subms_hh_ephaptic.py` mirrors `chill_coma_paralysis` `gbar_na`/`eff_ca_rel` scaling.

---

## 5. Post-`v1.5.2` Biological & Biomechanical Calibration Pass

Closed all 6 remaining zero-compute calibration/mechanism items from §1.2 (preserving deterministic reload, neutral-gray/dark operating points, and `fast_75k` CUDA speed within `+2.33%`):

| Item | File(s) & Location | Change Applied | Verification Result |
| :--- | :--- | :--- | :--- |
| **1. EM-VPN v3 edge-specific signs** | `src/flynet/inputs/vision.py` (`_EM_VPN_CACHE_SCHEMA_VERSION = 3`, `_load_or_build_malecns_em_vpn_14ch`, Route B `v_l3_chr`/`v_tm5a`/`v_tm5b`) + rebuilt `data/malecns_v1/flynet_malecns_em_vpn_29ch_v2.npz` | Edge-specific `Dm8a/b → Tm5c` (`+1.0`), `Dm9 → ol_sensory` (`+1.0`), `R8 → circadian/aMe12` (`+1.0`), keeping `Dm9 → aMe12` (`-1.0`); Route B `Dm8a/b -\| Tm5a/b` (`GluClα`) balanced by cholinergic `L3` (`v_l3_chr`) | `aMe12`: `W_opt_pos` `R8p=0.4435`, `W_opt_neg` `Dm9=1.0491`; cue `aMe12=64 → KCg-d=48`; `Dm9` color constancy `< 15°` intact & `> 40°` ablated |
| **2. Wild-type red-eyed `Rh6` pigment** | `src/flynet/inputs/vision.py` (`VisionConfig.eye_pigment`, `_rgb_uv_to_opsins`) | Default `eye_pigment="wild_type_red"` (`0.08*B + 0.56*G + 0.36*R`, sum `1.00`, Sharkey et al. 2020) preserving `eye_pigment="white"` option (`0.10/0.82/0.08`) | Exact neutral-gray invariance (`< 1e-6`), `> 4×` red `Rh6` sensitivity vs `white`, `loom/recede = 61.0×` |
| **3. Central `dNR1/dNR2` NMDA split** | `src/flynet/core/flycellatlas_biophysics.py` (`compute_pure_glucl_mask`, `compute_dnr1_dnr2_mask`), `src/flynet/core/malecns_engine.py` (`_rebuild_nmda_csr`), `src/flynet/core/dendritic_3d_cables.py`, `src/flynet/core/individuality.py` | Dual-source NMDA (`Block 0` `Tm5c` + `Block 2` central associative `KC`/`DAN`/`ER`/`PFL`/`PFN`/`FC`/`hDelta`/`vDelta`/`pC1`/`P1`/`DN`), sparing strictly `GluClα` targets (`EPG`/`MBON`/`ALPN`/`ALLN`/`Mi1`/`Tm3`/`L5`/`T4`/`T5`/`ORN`) and VNC MNs; synced in `sync_tables_to_engine` | `fast_75k` `w_nmda_nnz = 110,316`; `+2.33%` same-process CUDA A/B delta; `test_critical_3` `0.0` cross-seed reload drift; `v2_biophysics` `3/3` PASS |
| **4. Adult *Drosophila* `dDAT Km = 1.3 µM`** | `src/flynet/core/mushroom_body_5zone.py` (`DDAT_KM_BY_REGION`, `DDAT_VMAX_BY_REGION`, `ddat_k_diff_s`), `src/flynet/core/spatial_neuromod.py` (`SpatialNeuromodConfig`) | `Km = (1.35, 1.25, 1.30)` µM, `Vmax = (0.86, 0.60, 0.74)` µM/s, `ddat_k_diff_s = 0.45` (MB); `da_km_uM = 1.30` with `Vmax` scaled to preserve `Vmax/Km` (Vickrey & Venton 2011; Shin et al. 2020) | `test_biophysical_length_scales_transporters_and_eg_barrier` PASS; `test_ddat_km_1p3uM_joint_vmax_calibration` PASS |
| **5. Apodeme `r(θ)` virtual work & `ttm_jump` / `armature_scale`** | `src/flynet/outputs/vnc_motor.py` (`fti_apodeme_lever_kinematics`), `src/flynet/outputs/mujoco_body.py` (`_TTM_JUMP_CXTR_MOMENT_MM`, `_TTM_JUMP_FT_MOMENT_MM`, `armature_scale`) | Exact antiderivative `q_ft_eff = ∫ r_ft(u) du` and `r_ft_scale * v_ft` paired with `muscle_torque_uNmm[:, 2:4] *= r_ft_scale`; explicit jump moment-arm constants (`0.85`, `0.65` mm); configurable `armature_scale = 1.0` | `d(q_ft_eff)/dq_ft == r_ft_scale` `< 1e-4` smooth; `v2_biomechanics_flight_and_walking` `2/2` PASS |
| **6. Presynaptic `Shibire` (`shi^ts1`) block** | `src/flynet/inputs/optogenetics.py` (`mode="syn_block"`, `g_max_ns=0.0`), `src/flynet/core/malecns_engine.py` (`add_external_presyn_block`), `src/flynet/core/subms_hh_ephaptic.py` | Dynamin vesicular release blockade sparing somatic/axonal AP initiation (`last_spikes`), temperature- (`>= 29 °C`) or intensity-gated | Stimulated `DNa02` fires APs while outgoing `sp_stack[:n]` release drops `> 85%` |

*(Verified sequentially under low-resource constraints: `tests/test_v151_two_pass_audit_guards.py` `13/13 PASSED`, `test_critical_3_cross_seed_spatial_neuromod_and_edge_guards` `PASSED`, `Dm9` color constancy + `vp` skylight decoding `PASSED` (`CX EPG` skylight lock identical with `enable_nmda=True/False`, pre-existing post-`v1.5.1`), and `fast_75k` CUDA A/B check `ON=110.567 ms/step` vs `OFF=108.045 ms/step`, `delta=+2.33%`, `Peak VRAM=692.8 MB`, `loom/recede=61.000×`.)*
