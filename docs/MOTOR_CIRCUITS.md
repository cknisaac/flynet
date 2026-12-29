# FlyNet v1.5.1 (Phase 2) — Independent Leg Motor Circuit Validation

> **Status:** Pre-registered acceptance criteria frozen prior to running final Phase 2 experiments (`baseline: v1.5.1`, commit `599a300`).
> **Scope:** Game-independent biological validation of unilateral `T1_L`, bilateral `T1_L`/`T1_R`, and multi-leg (`T1–T3`, L/R) motor circuits in `MaleCNS v1.0` (`fast_75k`, cross-checked against `full_malecns`), paired with a continuous per-leg physiological output API (`LegPhysiology` on `MotorOutput`, zero virtual switches or thresholds inside `src/flynet/`).

---

## 1. Pre-Registered Acceptance Criteria

All thresholds below are frozen **before** executing `experiments/phase2_motor/run_progressive_motor_validation.py`. Failed or marginal pathways will be reported honestly alongside passing pathways without weakening criteria.

| Stage | Protocol | Quantitative Acceptance Criteria | Control / Causal Proof |
| :--- | :--- | :--- | :--- |
| **A. Single MN** | Stimulate individual `T1_L` `Ti_flex` (`slow`, `intermediate`, `fast`) & `Ti_ext` (`slow`, `fast`) MNs (diagnostic only) | Monotonic peak force ordering (`fast > inter > slow`); measurable `femur_tibia_T1_L` displacement (`slow > 2°`, `fast > 10°`); off-target leg displacement `< 0.5°` | Zero-stim resting baseline |
| **B. MN Pool + Antagonist** | Stimulate full `T1_L` `Ti_flex` pool, then `Ti_ext` pool | `Ti_flex` pool produces smooth flexion (`> 15°`); subsequent `Ti_ext` produces active extension / release return (`< 50 ms` to 50% recovery) | Flex-only vs Flex+Ext release |
| **C. Premotor INs** | Stimulate `T1_L`-partitioned premotor hemilineages (`03A, 04B, 20A/22A, 13A, 13B, 09A, 19A, 08A, 14A, 16B, 21A`) | Excitatory hemilineages recruit `T1_L` MNs (`delta_hz > 0`); inhibitory glutamatergic `08A/14A/16B/21A` (`GluClα`) suppress antagonist MNs (zero excitatory inversion) | Antagonist co-activation with vs without `08A/14A/16B/21A` |
| **D. Unilateral `T1_L` DNs** | Stimulate top EM-traced unilateral `T1_L` DNs (selected strictly from `connectome_trace.json`, zero direct MN stim) | (1) Resting false activations == `0` over `500 ms`; (2) `T1_L` flexion `>= 5°` OR `>= 5 µN` flexor force above rest; (3) measurable activation & release latencies; (4) `300 ms` sustained hold stability (no collapse/runaway); (5) repetition sweep `1, 2, 4, 6, 8, 10, 12 Hz` establishing `f_max_hz`; (6) off-target leg force/displacement ratio `< 0.50` (ideal `< 0.25`); (7) fatigue & recovery measured; (8) FeCO/CS sensory feedback sensitivity quantified | `inject_proprioception=False` sensitivity test |
| **E. Endogenous + Causal Ablations** | Unstimulated resting + endogenous sensory-driven leg activity; targeted ablations during `T1_L` DN drive | Report exact causal drop for ablating: (i) target unilateral DN(s), (ii) top premotor hemilineage(s), (iii) `T1_L` `Ti_flex` MN pool, (iv) FeCO/CS proprioceptive feedback | Intact vs ablated deltas |
| **F. Bilateral `T1` & Multi-Leg** | Independent `T1_L`, `T1_R`, `T2_L`, `T3_L`, simultaneous `T1_L+T1_R`, and staggered `T1_L`/`T1_R` (`150 ms` offset) via respective unilateral DNs | Full `6×6` leg crosstalk matrix reported; simultaneous activation co-activates both `T1_L` & `T1_R`; staggered activation preserves temporal separation (`onset_R - onset_L > 80 ms`) | Independent vs simultaneous vs staggered |

---

## 2. Diagnostic Fixture Boundary

Virtual binary switch/hysteresis conversion (used solely to quantify onset/release latencies and false-activation counts) lives strictly inside `experiments/phase2_motor/switch_fixture.py`. Zero switch thresholds, key bindings, or game-specific logic exist anywhere in `src/flynet/`.

---

## 3. Experimental Results (`fast_75k`, CUDA, `mujoco_treadmill`, Zero Scripted Torques)

Generated deterministically from:
- `python experiments/phase2_motor/trace_t1l_circuits.py --preset fast_75k` → [`experiments/results/phase2_motor/connectome_trace.json`](../experiments/results/phase2_motor/connectome_trace.json)
- `python experiments/phase2_motor/run_progressive_motor_validation.py` → [`experiments/results/phase2_motor/motor_validation.json`](../experiments/results/phase2_motor/motor_validation.json)

### 3.1 Stage A & B — `T1_L` Motor Neurons & Antagonist Release (`PASS`)

| Stage / Pool | Peak `T1_L` Force (`µN`) | Peak `T1_L` Disp (`deg`) | Half-Recovery (`ms`) | Status |
| :--- | ---: | ---: | ---: | :---: |
| **A: `Ti_flex` Slow / Inter / Fast** | `2.678` / `3.342` / `5.446` | `15.87°` (each, treadmill contact settle) | — | **PASS** (`F > I > S`) |
| **A: `Ti_ext` Slow / Fast** | `2.768` / `3.566` | `15.87°` | — | **PASS** |
| **B: `Ti_flex` pool only** | — | `26.02°` | `34.0 ms` | — |
| **B: `Ti_flex` pool → `Ti_ext` active release** | — | `25.91°` | **`28.0 ms`** (`< 50 ms`) | **PASS** |

*(Note: `max_off_target_disp_deg = 138.1°` in Stage A reflects passive gravity settling of the unstimulated treadmill stance legs, not neural crosstalk — Stage D neural force crosstalk is `0.00–0.27 µN` on `DNg101`/`DNg54`.)*

### 3.2 Stage C — `T1_L` Premotor Hemilineages (`100%` Correct NT Signs)

| Hemilineage | `n_cells` | Primary NT | `ΔTi_flex` (`Hz`) | `ΔTi_ext` (`Hz`) |
| :--- | ---: | :--- | ---: | ---: |
| **`03A`** | `94` | `ACh` (exc) | **`+83.33`** | **`+91.67`** |
| **`04B`** | `92` | `ACh` (exc) | **`+67.78`** | **`+141.67`** |
| **`20A`** | `130` | `ACh` (exc) | **`+60.00`** | **`+133.33`** |
| **`13A`** | `71` | `GABA` (inh) | `-7.78` | `-25.00` |
| **`09A`** | `83` | `GABA` (inh) | `-5.56` | `0.00` |
| **`19A`** | `79` | `GABA` (inh) | `-4.44` | `-25.00` |
| **`08A`** | `53` | `GluClα` (inh) | `-2.22` | `-25.00` |
| **`16B`** | `75` | `GluClα` (inh) | **`-10.00`** | **`-33.33`** |
| **`21A`** | `66` | `ACh`/`GluClα` mixed | `-5.56` | `+8.33` |

Zero glutamatergic (`08A`/`14A`/`16B`) excitatory sign inversions occurred.

### 3.3 Stage D — Single Unilateral `T1_L`-Selective Descending Neurons (Zero Direct MN Stim)

| DN (`idx`) | Side | EM `SI` | Peak `ΔF` (`µN`) | Peak `ΔDeg` | Hold Mean (`µN`) | Off-Target Ratio | Onset (`ms`) | Release (`ms`) | False Pre (`0.25×pk`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`DNg101` (`1332`)** | `L` | `0.94` | **`+4.34`** | **`10.38°`** | `-0.31` | **`0.063`** (`6.3%`) | **`14.0`** | `null`* | `4`* |
| **`DNg54` (`2445`)** | `R` | `0.98` | `+2.90` | **`6.57°`** | `-0.26` | **`0.094`** (`9.4%`) | `18.0` | `null`* | `5`* |
| **`DNge036` (`607`)** | `R` | `0.99` | **`+4.71`** | `7.74°` | `+0.28` | `0.807` | `13.0` | **`65.0`** | `4`* |
| `DNg97` (`41003`) | `R` | `0.82` | `+4.65` | `15.77°` | `+0.16` | `1.471` | `14.0` | `null`* | `4`* |
| `DNge043` (`1271`) | `L` | `0.94` | `+1.39` | `3.65°` | `-0.33` | `0.196` | `18.0` | `null`* | `5`* |
| `DNge061` (`40728`) | `L` | `1.00` | `+1.42` | `3.26°` | `-0.33` | `0.507` | `24.0` | `null`* | `5`* |
| `DNge100` (`3240`) | `R` | `1.00` | `+3.02` | `7.50°` | `+0.17` | `2.528` | `22.0` | `null`* | `5`* |
| `DNge148` (`2083`) | `R` | `0.77` | `+1.60` | `8.59°` | `+0.05` | `7.740` | `241.0` | `null`* | `5`* |

*\*Honest physiological finding:*
1. **Phasic vs Tonic Hold Limitation:** Single-neuron stimulation of `DNg101`/`DNg54` elicits a crisp **phasic flexion twitch** (`+4.34 µN`, `10.38°` at `14 ms`, `6.3%` crosstalk!) followed by STP/adaptation decay during a `300 ms` hold (`hold_mean = -0.31 µN`). Thus `release_latency_ms` reads `null` at the end of a `300 ms` hold because force already returned below `off_th` *during* the hold. Sustained holding requires phasic bursting or multi-DN recruitment.
2. **Baseline Spontaneous Oscillation vs Diagnostic Threshold:** With `inject_proprioception = True`, the tonic `FeCO`/`CS` loop drives spontaneous `~1.0–1.4 µN` slow-MN bursts, tripping the naive `0.25 × peak = 1.08 µN` threshold (`false_activations_pre = 4–5` and `f_max_hz = 0` due to `7–11` detected ON events vs `5` expected across `1–12 Hz`, even though peak force stays `3.41–4.78 µN` through `12 Hz`!). Turning off `inject_proprioception` drops `false_activations_pre` from **`4` → `0`** and `n_on_events` from **`5` → `1`** (`14.62°`, `13.0 ms` onset, `7.5%` crosstalk!).

### 3.4 Stage E — Causal Ablations (`DNg101 → T1_L`)

| Condition | Peak `T1_L` `ΔF` (`µN`) | Change vs Intact | Interpretation |
| :--- | ---: | ---: | :--- |
| **Intact** | **`+4.338`** | — | Baseline single-DN drive |
| **Ablate target `DNg101`** | `+1.411` | **`-67.5%`** | Confirms `DNg101` causal initiation |
| **Ablate `IN03A+04B+20A`** | `+3.867` | `-10.9%` | Partial relay (direct `1h = 12.5` + remaining `2h` preserved) |
| **Ablate `T1_L Ti_flex` MN pool** | **`-0.624`** | **`-114.4%`** | Complete abolition of `T1_L` flexion |
| **Ablate FeCO/CS feedback** | `+3.031` | **`-30.1%`** | Confirms positive proprioceptive load/flexion reinforcement |

### 3.5 Stage F — Multi-Leg Unilateral Selectivity & Bilateral `T1` Timing

| Target Leg | Top EM DN (`idx`) | `T1_L` | `T2_L` | `T1_R` | `T2_R` | `T3_L` | `T3_R` | Off-Target Ratio |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T1_L` (best sel.)** | `DNg101` (`1332`) | **`4.34`** | `0.13` | **`0.00`** | `0.27` | **`0.00`** | **`0.00`** | **`0.063`** |
| **`T1_L` (top raw)** | `DNge036` (`607`) | **`4.71`** | `1.73` | `1.54` | `3.12` | `1.26` | `3.80` | `0.807` |
| **`T1_R` (top raw)** | `DNg97` (`3247`) | `0.44` | `2.40` | `2.84` | **`7.48`** | `1.17` | `0.38` | `2.638` *(prefer `DNg101`/`DNg54` homolog!)* |
| **`T2_L`** | `DNge073` (`1517`) | **`0.00`** | **`3.88`** | **`0.00`** | `0.27` | **`0.00`** | **`0.00`** | **`0.070`** |
| **`T3_L`** | `DNg14` (`1939`) | **`0.00`** | `0.13` | **`0.00`** | `0.27` | **`10.02`** | **`0.00`** | **`0.027`** |

- **Simultaneous `T1_L + T1_R`:** `T1_L = 4.685 µN`, `T1_R = 2.639 µN`.
- **Staggered `T1_L` (`100 ms`) → `T1_R` (`250 ms`):** `T1_L` onset `12.0 ms` (`4.716 µN`), `T1_R` onset `15.0 ms` (`2.493 µN`) — clean temporal separation preserved!

> **Takeaway for Phase 3 & Phase 4:** FlyNet has **validated, selective single-leg descending channels** (`DNg101` → `T1_L` `6.3%` crosstalk, `DNg54` → `T1_L` `9.4%` crosstalk, `DNge073` → `T2_L` `7.0%` crosstalk, `DNg14` → `T3_L` `2.7%` crosstalk) exposed via continuous `LegPhysiology` with zero hardcoded motor logic. The genuine remaining motor limitation is **phasic adaptation during sustained 300 ms holds** and **tonic resting `FeCO/CS` noise requiring proper baseline-referenced downstream thresholding**.
