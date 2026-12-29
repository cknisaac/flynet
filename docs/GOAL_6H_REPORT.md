# FlyNet v1.5.1 — 6-Hour Autonomous Sensorimotor Biology & Learning Report

> **Version:** `1.5.1` (strictly maintained across `pyproject.toml`, `__init__.py`, docs, and local tags)
> **Scope:** Game-independent sensorimotor learning validation across `lite_6k` (`13,500` neurons), `fast_75k` (`71,111` neurons), and `full_malecns` (`164,587` neurons) on RTX 3080 CUDA. Zero external readouts, backpropagation, hardcoded movement sequences, or virtual switches/thresholds inside `src/flynet/`.
> **Local Tags:** `v1.5.1-goal-b1` (`6888df1`) · `v1.5.1-goal-b2` (`dd963c9`) · `v1.5.1-goal-b3` (`a785557`) · `v1.5.1-goal-6h` (Block 4)

---

## Executive Summary

| Block | Deliverable | Key Measured Outcome | Honest Limitation / Finding |
| :---: | :--- | :--- | :--- |
| **1** | Tonic DN holds + 4 biophysical motor upgrades (`r_ft(θ)`, resilin spring, NMJ PHP, directional CS + unidirectional hair plates) | 3-DN burst (`DNg101+DNg54+DNge036`, `20 Hz`) sustains `1000 ms` hold (`hold_duty = 0.51 → 0.61`, `off_ratio = 3.39 → 1.37`, `on = 11 ms`); pure descending crosstalk **`3.0–3.3%`** (`DNg101/DNg54`, `inject_proprio=False`); `0.0` drift | Phase-shifted spontaneous closed-loop treadmill `FeCO/CS` bursts elevate `inject_proprio=True` `off_ratio` (`1.24–3.57`) and keep naive `f_max_hz = 0` |
| **2** | `fast_75k` calyx VPN disinhibition + full-scale learning (`N=5` `fast_75k`, `N=3` `full_malecns`) + optional Site 3 (`LAL/SMP → DN`) | `fast_75k` `dur_vis_kc_active_ms: 0/0/0 → 5/5/10 ms` (`0.00 Hz` dark leak, `loom/recede = 4.308×`); double dissociation holds across all 3 presets (`2.2–3.3 GB` VRAM); `Task 2` **`d=+6.82` / `+21.47`**, `Task 7` **`d=+6.82` / `+9.50`**, `Task 8` **`d=+3.57`** | Short `0.35 s` sleep triggers `DEEP_PES` SHY downscaling (`spaced < massed`, `d=-5.23`); `Task 5` (`-0.010 µN`) and `Task 9` (`-0.061 µN`) remain blocked over `~270 ms` even with Site 3 (`mean |Δm| < 1e-6`) |
| **3** | Honest zero-bypass `B1–B24` re-audit + 4 independent wet-lab predictions | **`12 / 24 PASS`** emergently *(incl. `B12` after `individuality.py` `op_orig_w`/`lal_orig_w` fix!)*; **`3-IY` MB block PASS (`ratio=0.0`)**, **`DNg101` MN ablation PASS (`drop=1.000`)**, graded `LPi`/`PTX` confirmed (`DSI 1.000 → 0.252`) | `12 / 24` legacy tests fail honestly (mostly removed circular bypasses, refactored `mvp2_target_mask`, and `B07` `DLM`) |
| **4** | Game-independent `SensorimotorSession` / `GymSensorimotorEnv` adapter (`examples/sensorimotor_adapter/session.py`) + RTX 3080 stress tests | Zero NaNs across all 5 configs; **`full_malecns` `2.60 step/s` (`12.98 sim-ms/s`) in `1.12 GB` VRAM**; CPU checkpoint drift **`0.0 mV / 0.0 µN`**; static boundary guard clean (`0` game/switch tokens in `src/flynet/`) | Python/CUDA simulation runs at `~0.01×` real-time biological speed (`~10–13 sim-ms/s` with full plasticity + `step_ms=5`) |

---

## Block 1 — Motor Control Upgrades & Tonic Holds
See [`docs/MOTOR_CIRCUITS.md`](MOTOR_CIRCUITS.md) §4 and [`experiments/results/goal_6h/block1_tonic_holds.json`](../experiments/results/goal_6h/block1_tonic_holds.json).
- **Implemented across `mujoco_body.py` and `vnc_motor.py`:** angle-dependent `r_ft(θ)` lever arm (`[0.50, 1.00]`), FTi nonlinear cuticular resilin spring (`|q_ft| > 0.70 rad`), retrograde NMJ PHP (`Gbb/BMP`, `[0.85, 1.40]`, `τ = 60 s`), directional leg CS strain vectors (`cs_strain_dir_vec_6x2`), and unidirectional `1.75 nS`-capped hair-plate joint limiters (`hair_plate_6x2`).
- **Tonic hold improvement (`baseline → upgraded_unidir`):** `DNg101_burst_15Hz_500ms` off-target ratio `2.30 → 0.05` (`rel = 10.0 ms`); `DNg101_DNg54_step_500ms` off-target ratio `1.21 → 0.71` (`rel = 16.0 ms`); `DNg101_DNg54_DNge036_burst_20Hz_1000ms` hold duty `0.51 → 0.61` (`+20%`), off-target ratio `3.39 → 1.37` (`-60%`).
- **Pure descending crosstalk (`inject_proprio=False`):** `DNg101 = 0.033` (`0.13 µN`), `DNg54 = 0.030` (`0.09 µN`, ablating drops `48%`).

## Block 2 — Visual Calyx Disinhibition & Full-Scale Visuomotor Learning
See [`docs/VISUAL_MOTOR_VALIDATION.md`](VISUAL_MOTOR_VALIDATION.md) §3, [`docs/LEARNING_VALIDATION.md`](LEARNING_VALIDATION.md) §5, and [`experiments/results/goal_6h/block2_learning.json`](../experiments/results/goal_6h/block2_learning.json).
- **Accessory calyx VPN disinhibition (`src/flynet/inputs/vision.py`):** Added `cd_drop_col = F.relu(r_cd_eq - cd_now - db)` scaled by `W_cd_neg`, **scoped strictly to `is_calyx_vpn`**. Total darkness (`frame = 0`) produces exact `0.00 Hz` across all 9 calyx VPNs and visual KCs; bright/bar stimuli organically fire `aMe12 = 68 Hz`, `MeVP41 = 129 Hz`, `LoVP42 = 129 Hz`, `PLP095 = 8.33 Hz`, `KCg-d = 1.05–1.09 Hz`, `KCab-p = 0.19 Hz` (`KCab-s = 0.0`, `KCapbp-m = 0.0`).
- **Full-scale double dissociation:** `fast_75k` (`N=5`, `3.24 GB` VRAM) and `full_malecns` (`N=3`, `2.15 GB` VRAM, native `R1–R8`) both show `disabled = 0.0/0.0`, `3-IY = 0.0/0.0`, and `foxp_ko` preserving MB `Δw` while abolishing `Circuit 6` `Δv_th = 0.0`.
- **Optional Site 3 (`Circuit 7`):** `MBON/PFL/LAL/SMP → DN` 3-factor neuromodulatory plasticity added OFF by default (`enable_lal_dn_plasticity = False`, clearly labeled *anatomically inferred hypothesis*, `0.0` drift). `lal_mult` shifted consistently (`d = +2.33` vs 0) via local eligibility × endogenous `PAM − PPL1`, but remained too small (`mean |Δm| < 1e-6`) over `~270 ms` to unlock `Task 5` / `Task 9`.

## Block 3 — Zero-Bypass `B1–B24` Re-Audit & Independent Predictions
See [`docs/VALIDATION.md`](VALIDATION.md) §6, [`experiments/results/goal_6h/block3_b1_b24_reaudit.json`](../experiments/results/goal_6h/block3_b1_b24_reaudit.json), and [`experiments/results/goal_6h/block3_independent_wetlab.json`](../experiments/results/goal_6h/block3_independent_wetlab.json).
- **`12 / 24` legacy tests pass** emergently under zero-bypass `v1.5.1` (`B01, B02, B06, B08, B09, B10, B11, B12*, B14, B17, B18, B19`; *`B12` cross-seed drift fixed in Block 4 via `individuality.py` syncing `op_orig_w` & `lal_orig_w` → `0.0` exact drift!).
- **`12 / 24` legacy tests fail honestly** without restoring bypasses or weakening assertions: removed scripted/analytic bypasses (`B03, B04, B05, B13, B15, B16, B20, B21, B22`), refactored 15-comp MB API (`B24`), near-miss threshold (`B23`: `DSI 1.000 → 0.252`), and `B07` (`DLM=-1` under `w_syn_mv=0.275`).

## Block 4 — Game-Independent `SensorimotorSession` Adapter & RTX 3080 Profiling
See [`examples/sensorimotor_adapter/session.py`](../examples/sensorimotor_adapter/session.py) and [`experiments/results/goal_6h/block4_stress_profile.json`](../experiments/results/goal_6h/block4_stress_profile.json).

| Preset | Body | Device | Steps (`5 ms`) | `step/s` | `sim-ms/s` | Peak VRAM (`MB`) | NaNs |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| `lite_6k` | `vnc_motor` | `cuda` | `200` | `2.06` | `10.32` | **`170.1`** | `false` |
| `lite_6k` | `mujoco_treadmill` | `cuda` | `200` | `1.89` | `9.46` | **`211.7`** | `false` |
| `fast_75k` | `vnc_motor` | `cuda` | `100` | `1.97` | `9.86` | **`737.7`** | `false` |
| `fast_75k` | `mujoco_treadmill` | `cuda` | `50` | `1.88` | `9.40` | **`976.3`** | `false` |
| `full_malecns` | `vnc_motor` | `cuda` | `40` | **`2.60`** | **`12.98`** | **`1,123.4`** | `false` |

- **Core regression suite:** **`36 / 36 PASS`** across `test_p1`, `test_p2`, `test_p3`, `test_p4`, `test_goal_b1`, `test_goal_b2`, `test_goal_b4`, `test_r5_audit_regression_guards`, and `test_r5_audit_io_guards` (after `individuality.py` `op_orig_w`/`lal_orig_w` fix!).
- **Checkpoint zero-drift (CPU):** `cpu_v_dend_drift_mV = 0.0`, `cpu_leg_force_drift_uN = 0.0` (`passed: true`).
- **Hygiene audit:** `0` PII/personal paths, `0` `allow_pickle=True`, `0` tracked binary artifacts, `0` `@torch.jit.script` on `_fused_mb_5zone_edge_cascade`.

---

## Remaining Scientific Frontiers for Sensorimotor Learning
1. **Long-horizon operant exploration (`10–100 s`+ sim time):** Testing `Circuit 6` + `Site 3` (`Circuit 7`) over thousands of active motor spikes per cue so differential `DN` activity drives genuine credit assignment on `Task 5` (two-stim → two-leg) and `Task 9`.
2. **Real-time throughput optimization:** Compiling/batching Python-level `step_1ms` loops (`~10–13 sim-ms/s` currently) to reach `100–500 sim-ms/s` without losing exact biological fidelity.
3. **Modernizing `B1–B24` independent-prediction assertions:** Migrating `B24` to the 15-comp MB API and replacing removed-bypass legacy assertions (`B03/B04/B05/B13/B20/B21/B22`) with wet-lab independent-prediction assays (such as graded `HS` `v_dend_mV` opponency in `B23a`).
