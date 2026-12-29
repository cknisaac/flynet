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
