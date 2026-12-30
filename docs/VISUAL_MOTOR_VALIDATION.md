# FlyNet v1.5.1 (Phase 3) — Visual-to-Motor Validation

> **Status:** Pre-registered acceptance criteria frozen prior to running final Phase 3 experiments (`baseline: v1.5.1`).
> **Scope:** Retinal pixel input **only** (no direct optic-lobe/VPN/KC/DN/MN stimulation during final evaluation) on **`full_malecns`** (intact `4,109` `R1–R8` photoreceptors → `93,493` EM optic-lobe cells) and **`fast_75k`** comparison.

---

## 1. Pre-Registered Acceptance Criteria

All thresholds below are frozen **before** executing `experiments/phase3_visual_motor/run_visual_motor_validation.py`.

| Metric | Stimulus / Protocol | Quantitative Acceptance Criteria | Control / Causal Proof |
| :--- | :--- | :--- | :--- |
| **Visual response reliability** | Repeated moving bar, looming disc, stationary spot (`3` repeats each) | Trial-to-trial VPN/KC Pearson correlation `r >= 0.50` across repeats; `delta_hz > 0` above blank | Blank dark/gray frame control |
| **Spatial selectivity** | Left-field vs right-field small object (`16×16` px target) | Lateralization index `|R_L - R_R| / (R_L + R_R)` for `LC10/LC11/HS` and `KCg-d/KCab-p` significantly `> 0.15` (and flips sign L vs R) | Spatially mirrored L/R & shuffled-pixel controls |
| **Directional selectivity** | Drifting grating: `left`, `right`, `up`, `down` | `HS`/`VS`/T4/T5 and visual VPN population cosine distance between opposite directions `> 0.10` | Opposite-direction & blank controls |
| **Looming vs receding selectivity** | Expanding disc vs contracting disc (matched luminance) | `LC4`/`LPLC2`/`GF(DNp01)` response `looming > receding` (`ratio >= 1.5×` or positive `d_rate`) | Luminance-matched receding & blank controls |
| **Stimulus discrimination** | Pairwise cosine similarity across distinct visual stimuli in VPN & visual KC (`KCg-d`, `KCab-p`, `KCg-s1..4`) space | Mean cross-stimulus cosine similarity `< 0.85` (within-stimulus repeat similarity `> cross-stimulus`) | Pixel-shuffled control |
| **Temporal precision & duration** | `50 ms`, `150 ms`, `300 ms` moving-bar presentations | Response duration scales monotonically with stimulus duration (`dur_300 > dur_150 > dur_50`) | Blank baseline |
| **Causal visual→motor pathway access** | Trace `R1–8 → OL → VPN → (visual KCs / CX / direct VPN) → leg DNs → VNC → leg MNs` | Report exact innate reflex latency (`GF`/`DNp01`/`DNa02`) and whether **untrained** arbitrary stimuli evoke selective `T1_L` vs `T1_R` movement (expected: innate reflexes YES, arbitrary untrained stimulus→single-leg mapping NO!) | Optic-lobe silencing & disconnected-pathway control |
| **Distractor / background motion robustness** | Target object + moving background grating | Target-vs-blank representation retains positive cosine alignment (`> 0.30`) with clean target | Background-only control |

---

## 2. Innate Reflexes vs. Arbitrary Learned Associations

Phase 3 explicitly separates:
- **Innate visual reflexes** (e.g., looming `LC4/LPLC2 → GF/DNp02/04/11` escape, wide-field `HS → DNa02` optomotor steering) expected in an **untrained** connectome.
- **Arbitrary visual-to-leg mappings** (e.g., a stationary shape or color cue activating strictly `T1_L`), which an untrained fly **should NOT** possess a priori — proving that Phase 4 learning is genuinely required rather than pre-wired.

---

## 3. Experimental Results (`fast_75k` & `full_malecns`, CUDA, Retinal Pixels Only)

Generated deterministically by `python experiments/phase3_visual_motor/run_visual_motor_validation.py --presets fast_75k full_malecns` → [`experiments/results/phase3_visual_motor/visual_motor_validation.json`](../experiments/results/phase3_visual_motor/visual_motor_validation.json).

| Metric | `fast_75k` (`71,111`, 29ch Retina) | `full_malecns` (`164,587`, Native `R1–R8`) | Pre-Registered Target | Status |
| :--- | ---: | ---: | :--- | :---: |
| **VPN repeat reliability (`cos`)** | **`1.000`** | **`1.000`** | `>= 0.50` | **PASS** |
| **Visual KC repeat reliability (`cos`)** | `0.000` *(silent — Block 2 target!)* | **`1.000`** | `>= 0.50` | **PASS (`full`) / GAP (`fast_75k`)** |
| **Spatial lateralization (`L` / `R` target)** | **`+1.000` / `-1.000`** | `+0.062` / `-0.223` | `|lat| > 0.15`, sign flip | **PASS (`fast`) / PARTIAL (`full`)** |
| **Spatial `L` vs `R` VPN cosine** | **`0.213`** | `0.699` | `< 0.85` | **PASS** |
| **Directional grating `L↔R` / `U↔D` VPN `cos`** | **`0.641` / `0.621`** | **`0.743` / `0.725`** | `< 0.90` | **PASS** |
| **Looming / Receding `LC4+LPLC2` (`Hz` sum)** | **`31.95` / `6.43` (`4.97×`)** | `38.75` / `38.20` (`1.01×`)* | `>= 1.5×` | **PASS (`fast`) / GAP (`full`)** |
| **Looming under VPN silencing (`Hz` sum)** | `17.46` (`-45.4%`) | **`0.31` (`-99.2%`)** | `< intact` | **PASS** |
| **Mean cross-stimulus VPN cosine** | **`0.300`** | **`0.636`** | `< 0.85` | **PASS** |
| **Distractor target-alignment cosine** | `0.117` | `0.144` | `> 0.30` | **FAIL (reported honestly)** |
| **Duration scaling `vis_kc` active ms (`50/150/300`)** | `0 / 0 / 0` | `5 / 5 / 5` | `300 > 150 > 50` | **GAP (transient onset only)** |
| **Untrained arbitrary `L`/`R` → `T1_L−T1_R` (`µN`)** | `+0.096` / `+0.098` | `+0.104` / `+0.123` | Expected: near-zero / symmetric | **PASS (confirms learning required)** |

*\*Honest findings feeding Block 2:*
1. **No Pre-Wired Arbitrary Mapping:** Both `fast_75k` and `full_malecns` produce virtually identical `T1_L−T1_R` differences for left vs right arbitrary targets (`+0.096` vs `+0.098 µN` on `fast_75k`; `+0.104` vs `+0.123 µN` on `full_malecns`), confirming Phase 4 learning is genuinely required.
2. **`fast_75k` Visual Calyx Gap:** While `full_malecns` organically recruits `KCg-d`/`KCab-p` from native `R1–R8` pixels (`repeat_cos = 1.0`), `fast_75k`'s 29-channel analytical retina fails to activate visual KCs (`0 ms` active) — targeted directly in **Block 2** of the 6-hour run.
3. **`full_malecns` Looming vs Receding:** Native EM `LC4/LPLC2` fired strongly to *both* expanding and contracting dark luminance transients (`38.75` vs `38.20 Hz`, dropping `99.2%` when silenced), indicating contrast-transient tuning overshadows expansion selectivity without motion-opponent tuning.
4. **Distractor Robustness:** Target-vs-background alignment (`0.117–0.144`) falls below `0.30` under global drifting grating distractors, documenting a real crowding limitation for cluttered game scenes.

---

## 4. 6-Hour Goal Run — Block 2 Fix: `fast_75k` Accessory Calyx VPN Disinhibition

- **Root Cause Found:** In `flynet_malecns_em_vpn_29ch_v2.npz`, `aMe12` (`n=6`, top `KCg-d` input) had `W_opt_pos = 0` and `W_opt_neg = [('Dm9', 0.985), ('R8p', 0.471), ('R7p', 0.129)]`; `aMe26`, `MeVP41`, and `LoVP42` were similarly dominated by hyperpolarizing `Dm8a/Dm8b/Dm9` (`opt_sign = -1.0`). Previously `vision.py` discarded negative deflections (`cd_now < r_cd_eq`).
- **Biophysical Fix (`src/flynet/inputs/vision.py`):** Added `cd_drop_col = F.relu(r_cd_eq - cd_now - db)` scaled by `W_cd_neg` **scoped strictly to `is_calyx_vpn`** (zero KC bypasses, zero perturbation to `MeTu`/`LC4`/`LPLC2`).
- **Dark-Silence Check (`fast_75k`, CUDA):** Total darkness (`frame=0`) gives exact **`0.00 Hz`** across all 9 accessory calyx VPNs and all KCs (`KCg-d`, `KCab-p`, `KCab-s`, `KCapbp-m`), while bright/bar stimuli organically fire `aMe12=68 Hz`, `MeVP41=129 Hz`, `LoVP42=129 Hz`, `PLP095=8.33 Hz`, `KCg-d=1.05–1.09 Hz`, `KCab-p=0.19 Hz` (`KCab-s=0.0`, `KCapbp-m=0.0`).
- **Post-Fix Phase 3 `fast_75k` (`visual_motor_validation.json`):**
  - `dur_vis_kc_active_ms`: `0 / 0 / 0 ms` → **`5 / 5 / 10 ms`**
  - `loom_over_recede_ratio`: **`4.308×`** (`31.42 vs 7.29 Hz`)
  - `repeat_reliability_cos_vpn`: **`1.000`**; `spatial_lat_left/right`: **`+1.0 / -1.0`** (`cos_lr = 0.243`)
  - `dir_cos_lr_vpn`: **`0.643`**, `dir_cos_ud_vpn`: **`0.628`**, `distractor_target_alignment_cos`: `0.118`
  - `untrained_arb_left/right_t1_diff_uN`: `0.096 / 0.098 µN` (still requires genuine learning!)

---

## 5. `full_malecns` Route A Optic-Lobe Selectivity Fixes (Zero VPN/KC Bypasses)

### 5.1 Root Causes Identified & Peripheral Biological Fixes
1. **1-to-1 Columnar `L1 -> M1/M5` 3D-Dendrite Split (`src/flynet/core/dendritic_3d_cables.py`):**
   - Under `enable_3d_dendrites=True`, single-column lamina monopolar `L1` axons were previously hashed onto only `1` of `4` proximal shafts (`P0..P3`, `25%` coverage in `4P+4D`), saturating that tuft at `E_Cl` while leaving `75%` of proximal shafts un-inhibited (`Tm3 = -36.6 mV` on `blank_frame(16)`).
   - Splitting strictly `L1` inhibitory synapses (`m_l1_col_inh`) evenly across proximal shafts `P0..P_{k_p-1}` (leaving multi-columnar `Li`/`LPi` and `T4/T5` 3-zone serial routing untouched) brought blank `Tm3` straight down to `-50.9 mV`, matching point-dendrite baseline (`-50.8 mV`), with zero impact on `lite_6k`/`fast_75k` and `< 1,200 MB` VRAM.
2. **Intra-Eye `Lai/Am` Surround + Flash-Blanked Temporal Weber Contrast (`src/flynet/inputs/vision.py`):**
   - Replaced signed eye-mean subtraction (which turned the static inner disc of `receding_disc` into a spurious OFF transient) with unilateral `F.relu(±dr_t.mean())` flash blanking, a strong-surround localized dark-spot contrast term (`sp_spot_off = F.relu(r_surr - 1.45 * r_hist - 0.060)`, `0.0` on blank/uniform frames; updated in the two-pass biological audit from the earlier ON-center `sp_spot` term so strictly OFF `L2/L3` only fire to dark decrements), pure OFF `L2/L3` drive (`ge_l23 = 5.20 * off_l + 5.50 * spot_off_l`), and connectome-density-normalized `Lawf1/2 -> L1` resting tone (`ge_l1 = init_mult * 0.30 * lam_lawf_base`). Zero Route B changes; zero new dynamic state tensors (`0.0` checkpoint drift).

### 5.2 Before / After `full_malecns` Phase 3 Validation (Retinal Pixels Only, CUDA)

Artifact: [`experiments/results/phase3_visual_motor/visual_motor_validation.json`](../experiments/results/phase3_visual_motor/visual_motor_validation.json) (re-evaluated via `experiments/phase3_visual_motor/run_visual_motor_validation.py --presets full_malecns`).

| Metric | `full_malecns` Before (v1.5.1 Baseline) | `full_malecns` After (Route A + `L1` + Calyx Fix) | `fast_75k` Ref. | Target |
| :--- | ---: | ---: | ---: | :--- |
| **VPN repeat reliability (`cos`)** | `1.000` | **`1.000`** | `1.000` | `>= 0.50` (**PASS**) |
| **Looming / Receding `LC4+LPLC2` (`Hz` sum)** | `38.75 / 38.20` (`1.01×`) | **`8.49 / 3.69` (`2.301×`)** | `31.42 / 7.29` (`4.308×`) | `>= 1.50×` (**PASS**) |
| **Looming under VPN silencing (`Hz` sum)** | `0.31` (`-99.2%`) | **`0.00` (`-100.0%`)** | — | `< 25%` (**PASS**) |
| **Spatial `L` vs `R` VPN cosine** | `0.699` | **`0.423`** | `0.243` | `< 0.50` (**PASS**) |
| **Directional grating `L↔R` / `U↔D` VPN `cos`** | `0.743 / 0.725` | **`0.349 / 0.352`** | `0.643 / 0.628` | `< 0.90` (**PASS**) |
| **Mean cross-stimulus VPN cosine** | `0.636` | **`0.372`** | `0.300` | `< 0.50` (**PASS**) |
| **Raw `spatial_lat` (`L` / `R` target, incl. `HS`)** | `+0.062 / -0.223` | **`+0.768 / -0.465`** | `+1.000 / -1.000` | `|lat| > 0.15`, sign flip (**PASS**) |
| **Evoked `Δ vs blank` `LC10+LC11` `spatial_lat`** | — | **`+1.000 / -1.000`** | **`+1.000 / -1.000`** | `|lat| > 0.50` (**PASS**) |
| **Visual KC active ms (`50/150/300 ms` bar)** | `5 / 5 / 5` | `0 / 0 / 0` *(`aMe12=4`, `KCg-d v_max=-45.2 mV`)* | `5 / 5 / 10` | `300 > 150 > 50` *(GAP)* |
| **Distractor target-alignment cosine** | `0.144` | **`0.285`** *(up from `0.105`)* | `0.118` | `> 0.30` *(near)* |
| **Untrained arbitrary `L`/`R` → `T1_L−T1_R` (`µN`)** | `+0.104 / +0.123` | `+0.112 / +0.117` | `+0.096 / +0.098` | Near-zero / sym. (**PASS**) |

*\*Honest finding — Real MaleCNS Right-Hemisphere EM Proofreading Asymmetry & Calyx Multi-Claw Threshold:*
- Presynaptic tracing on `blank_frame(16)` confirmed **all 21 lamina/medulla/T4/T5 classes (`L1–L5`, `Mi1/4/9`, `Tm1/2/3/4/9`, `T2`, `T3`, `T4a/b`, `T5a/b`, `C2`, `C3`) fire at exactly `0.00 Hz`**, and eye sampling is cleanly segregated (`target_left` illuminates only `eye0(L)`, `target_right` only `eye1(R)`).
- In the real MaleCNS connectome, the **right optic lobe carries 15–36% higher proofread excitatory synapse weight** (`Tm3: 1.154×`, `T2: 1.355×`, `LC4: 1.319×`, `LPLC2: 1.288×`, `LC11: 1.281×`, `LC10: 1.353×`). After adding full `R7/R8`-coverage-weighted `Dm9/Dm8/Tm5` chromatic rescue and `R7/R8` (`ch >= 1`) depolarization (`24.0 * c6_on`, cap `18.0 nS`, zero `oc_ge` leak onto `Tm5*/Tm20`), **both raw (`+0.768 / -0.465`) and baseline-subtracted evoked `LC10+LC11` (`+1.000 / -1.000`) lateralization pass**, `loom_over_recede_ratio` holds at **`2.301×`** (`0.00 Hz` silenced), and `distractor_target_alignment_cos` climbed from `0.105 → 0.285`.
- **Remaining honest gaps on `full_malecns`:** `aMe12` now fires organically (`4` spikes on `bright_bar`, exact `0` spikes on `dark0`), depolarizing `KCg-d` up to `-45.2 mV` (`0.2 mV` below `-45.0 mV` threshold); sustained `KCg-d` spiking still requires multi-claw coincidence (e.g. chromatic/motion convergence), so `dur_vis_kc_active_ms` remains `0 / 0 / 0 ms` on `full_malecns` (whereas `fast_75k` recruits visual KCs at `5 / 5 / 10 ms`). Distractor crowding (`0.285`) sits just below `0.30`.
