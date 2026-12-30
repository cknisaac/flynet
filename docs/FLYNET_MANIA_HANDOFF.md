# FlyNet `v1.5.1` → `flynet-mania` Integration & Handoff Guide

> **Purpose:** Complete engineering and biological handoff for an agent integrating **standalone `cknisaac/flynet` (`v1.5.1`)** into **`cknisaac/flynetmania`** (4K / 5K / 6K / 7K+ rhythm games).
> **Core Boundary Rule:** Keep **`src/flynet/` 100% game-independent** — zero key names, switch thresholds, beatmap metadata, lane-indexed dopamine, or game-specific reflex shortcuts belong inside `src/flynet/`. All osu!mania-specific fixtures live inside `flynetmania` (or external adapters modeled on [`examples/sensorimotor_adapter/session.py`](../examples/sensorimotor_adapter/session.py)).

---

## 1. What Standalone `FlyNet v1.5.1` Already Provides (Universal Across All Games & Any Key Count)

Every mechanism below runs natively inside `MaleCNS v1.0` with **zero hardcoded key count**, **strict 1-channel global reinforcement**, and **zero backprop or external ML readouts**:

| Capability | Exact Location / API | Biological Scope |
| :--- | :--- | :--- |
| **Scale presets** | `preset="fast_75k"` (`71,111` neurons, 29ch EM VPN) or `"full_malecns"` (`164,587` neurons, native `R1–R8` + `93,493` EM optic lobe) | Full brain + VNC + `57`-DOF body (`lite_6k` for fast CI tests) |
| **Visual calyx recruitment (`#4a`)** | `src/flynet/inputs/vision.py` (Route A `R7/R8 → Dm9/Dm8/Tm5 → aMe12/MeVP/LoVP → KCg-d/KCab-p` & Route B `fast_75k` accessory calyx disinhibition) | Organic visual KC activity with exact `0.00 Hz` dark silence |
| **Slow metabotropic relays (`#4b`)** | `src/flynet/core/flycellatlas_biophysics.py` (`alpha_machra`: `Central_Excitatory_Relay=0.22`, `CX_Compass_Steering=0.16`, `Descending_Neuron=0.24`, `Head_Motor_Neuron=0.14`; `τ = 250 ms`) | Real `mAChR-A` / `GABA_B` plateau integration along native `MBON → LAL/SMP/VES/CRE/PS → DN` relays |
| **Universal per-DN & per-MN internal spike-history / efference eligibility (`#3`)** | `src/flynet/core/pan_cns_plasticity.py` (`enable_lal_dn_plasticity=True`, optional `enable_opponent_z_wait=False` opt-in on `FlyNet(...)`, `reaff_tau_ms=85.0`, `reaff_elig_tau_ms=140.0`, `lal_z_act` vs opt-in `z_wait`, `op_z_act` vs opt-in `z_wait`) | Works automatically across **all `1,314` DNs and all MNs** under **strict 1-channel global `sugar`/`bitter`/`heat_nociception`** — zero hardcoded 4-lane pools; uses a 2-stage internal postsynaptic spike-history alpha cascade (not peripheral sensory receipt) |
| **Hemisphere `AN_L/R → DAN` corollary discharge** | `src/flynet/core/pan_cns_plasticity.py` (`an_reaff_lr`, `0.0` at rest) | Real ascending-neuron movement feedback into left/right `PAM`/`PPL1` DANs (Zolin et al. 2021) |
| **Exploratory motor babbling** | `FlyNet(..., exploration_babble_ns=0.0)` (`> 0` enables sparse `τ = 45 ms` unrewarded DN exploration when `ou_noise_scale > 0` and not frozen) | Generates initial action receipts without pre-wired game reflexes; strictly `0.0` at deterministic eval / frozen weights |
| **Auditory arista front-end** | `FlyNet.step(audio=pcm)` (`HopfStereoAristaPort`) | Nonlinear mechanical arista + `JO-A/B` hair cells from mono/stereo PCM |
| **19-channel simultaneous multi-effector API (`7+` inputs!)** | [`examples/sensorimotor_adapter/session.py`](../examples/sensorimotor_adapter/session.py) (`SensorimotorSnapshot.effector_channels`) | Exposes `6` `leg_flex_*` + `6` `leg_ext_*` + `wing_left`, `wing_right`, `proboscis`, `escape_jump`, `freeze_halt`, `groom`, `turn` simultaneously |
| **Deterministic checkpoints** | `fly.save(path)` / `fly.load(path)` (pickle-free `.npz`) | Exact `0.0` reload drift on all Route A vision + reafference state tensors |

---

## 2. Validated `MaleCNS` Hardware Mapping (`4K`, `5K`, `6K`, `7K+`)

### 2.1 Zero-Crosstalk 4-Key Basis (`full_malecns`, No `modeled_neck` Required!)
From `experiments/results/phase2_motor/full_malecns_chord_and_tap_bench.json` (`209.3 MB` VRAM, `mujoco_treadmill`):

| Logical Key (example) | Leg | EM-Traced Unilateral DN(s) | Closed-Loop Onset | Rapid-Tap `per_pulse_hit_rate` (`f_max_hz`) |
| :---: | :---: | :--- | ---: | :--- |
| **`K0` (`D`)** | **`T3_R`** | `DNg14` (`130356`) | `19.0 ms` | `1.0` through `8 Hz` (`0 Hz` strict due to rebound bounce) |
| **`K1` (`F`)** | **`T3_L`** | `DNg14` (`2080`) | `16.0 ms` | **`10 Hz` closed-loop / `15 Hz` open-loop** strict `1:1` |
| **`K2` (`J`)** | **`T1_L`** | `DNg101(1426)+DNg54(2639)` | `17.0 ms` | `1.0` through `6 Hz` (`2 Hz` strict open-loop) |
| **`K3` (`K`)** | **`T1_R`** | `DNge036(147)+DNge105(124455)` | `16.0 ms` *(rel `62 ms`)* | `0.8` through `6 Hz` |

- **Simultaneous 4-key chord (`T3_R+T3_L+T1_L+T1_R`):** **`4/4` HIT, `strict_clean_chord = True`, `0` false trips, `99.3%` peak force retention, `7.0 ms` onset spread.**
- **All `13` multi-key chords (2/3/4/5/6-key):** **`12/13` all-hit, `9/13` strict zero-crosstalk** closed-loop.

### 2.2 Scaling to `5K`, `6K`, `7K+` Simultaneous Inputs
Because `LegPhysiology` and `SensorimotorSnapshot.effector_channels` expose **all 19 continuous physiological effectors simultaneously**, any `flynetmania` key mode maps cleanly outside `src/flynet/`:
- **5K / 6K:** Add `T2_R` (`DNp11(238)+DNge059(597)`) and `T2_L` (`DNge073(1621)`) — **requires a hover-keycap rig** (grounded treadmill stance bursts add `11–21 µN` resting noise on `T2_L/T2_R`).
- **7K–12K+:** Add antagonistic extensor pull-up paddles (`leg_ext_T1_L..T3_R`), left/right wing steering (`wing_left`, `wing_right`), proboscis (`proboscis`), jump (`escape_jump`), freeze (`freeze_halt`), or grooming (`groom`). Because `PanCNSPlasticity` tags **every individual DN and MN**, no changes inside `src/flynet/` are needed for `7K+`.
- **Realistic physical contact ceiling:** Standing un-suspended on a treadmill supports **`4` clean keys** (`T3_R, T3_L, T1_L, T1_R`) because `T2_L/T2_R` carry stance balance; suspended in a hover/tether harness, a fly can realistically tap **`~6–9` physical switches** max (`6` legs + `2` wing paddles + `1` proboscis tongue tap), even though the full `57`-DOF skeleton exposes `19` continuous channels.

---

## 3. Mania-Specific Items to Implement Inside `cknisaac/flynetmania`

These items are deliberately **out of scope** for standalone `FlyNet` and belong in `flynetmania`:

1. **(M1) Flat-Screen Playfield Framing & Optional Right-Eye Mirror (`200 Hz` / `5 ms`):**
   - Render the `4K`–`7K+` grayscale/RGB playfield every `5 ms` with **clean dark/low-clutter background** (background grating distractors currently drop visual target alignment to `0.105–0.118`).
   - Optionally mirror the right-half crop horizontally (matching `flynetmania`'s `BoxEye` flat-monitor convention) before passing frames into `session.step(rgb_frame)`.
   - **Recommended starting preset:** `fast_75k` (faster throughput, stronger looming `4.31×`, balanced L/R optics, active `KCg-d/KCab-p`). Use `full_malecns` when auditing native `R1–R8` biology (remembering real MaleCNS has `1.15–1.36×` right-hemisphere EM proofreading asymmetry).
2. **(M2) Hover-Keycap Fixture, Rebound Debounce & Long-Note Holds:**
   - Replace grounded treadmill stance loading with a **hover-keycap body/rig** (eliminating `T2_L/T2_R` `11–21 µN` stance bursts so all 6 legs sit quiet at rest, matching `flynetmania`'s `SixLegs`).
   - Apply **per-leg baseline-referenced hysteresis thresholds** + a **`25 ms` rebound debounce** in your external switch layer (turns `T1_L`/`T3_R`'s `100%` pulse hit rate through `6–8 Hz` into clean `1:1` keypresses!).
   - For sustained long notes (`300–1000 ms`), note that single/paired DNs decay (`hold_fraction ≈ 0.087`); either drive multi-DN burst ensembles (`~20 Hz`) or model dedicated mania-only `DN_hold`/`DN_ext` posture pools strictly inside `flynetmania`.
3. **(M3) Song Audio Passthrough (`MP3 → PCM`):**
   - Resample track audio to `8 kHz` or `16 kHz` mono/stereo `float32` PCM and pass causal `5 ms` chunks via `session.step(frame, audio=pcm_chunk)`.
4. **(M4) OD9 Judge → 1-Channel Global Reinforcement + Babbling Annealing + Sleep Consolidation:**
   - Map `Marvelous / Perfect / Great` → `sugar ∈ (0, 1]` and `Miss / excess press` → `bitter` or `heat_nociception ∈ (0, 1]` (never lane-indexed dopamine!).
   - Start training with gentle `exploration_babble_ns` (e.g. `0.25–0.60 nS`) and anneal toward `0.0` as accuracy rises.
   - Insert `session.sleep(seconds=...)` consolidation intervals between song blocks for `Orb2` prion LTM + SHY renormalization, and call `session.fly.freeze_plasticity(True)` during blind Dan evaluations (`0` drift).
   - *(Optional ablation only)*: If reproducing `flynetmania`'s `--profile motor` vs `--profile mb_necessity` ladder, keep any direct lane-aligned `Optic → DN` fast-reflex prior strictly inside `flynetmania` as a clearly labeled toggleable adapter overlay — never inside `src/flynet/`.
5. **(M5) Optional Selective Neck (`modeled_neck`) Only for Non-Corner DNs:**
   - Standalone `MaleCNS` already delivers **`4/4` strict zero-crosstalk** on `['T3_R', 'T3_L', 'T1_L', 'T1_R']` **without** `modeled_neck`. Only implement a `flynetmania`-side `modeled_neck` wrapper if you explicitly choose to substitute multi-leg steering DNs (`DNg13`/`DNa01`).

---

## 4. Minimal Runnable Starter Snippet (Inside `flynetmania`)

```python
import numpy as np
from examples.sensorimotor_adapter.session import ExternalSwitchConfig, SensorimotorSession

session = SensorimotorSession(
    preset="fast_75k",                 # or "full_malecns"
    body="vnc_motor",                  # or attach flynetmania's hover-keycap body
    device="cuda",
    seed=42,
    step_ms=5,                         # 200 Hz display/keycap poll
    plasticity=True,
    enable_lal_dn_plasticity=True,     # universal #3 per-DN 85 ms internal spike-history eligibility
    enable_opponent_z_wait=False,      # keep False on dense polyphonic streams; set True for sparse competition
    exploration_babble_ns=0.35,        # anneal -> 0.0 during evaluation
    switch_cfg=ExternalSwitchConfig(on_threshold_uN=3.5, off_threshold_uN=1.7),
)
# Between songs/episodes: session.reset() now defaults to reset_plasticity_weights=False (preserves weights + advances RNG)!

key_map = {
    "D": "leg_flex_T3_R",
    "F": "leg_flex_T3_L",
    "J": "leg_flex_T1_L",
    "K": "leg_flex_T1_R",
    # For 7K+, simply add leg_flex_T2_L/R, leg_ext_*, wing_left, wing_right, proboscis...
}

# Example 5 ms closed-loop tick
frame_rgb = np.zeros((48, 96, 3), dtype=np.uint8)
audio_pcm = np.zeros(80, dtype=np.float32)  # 5 ms @ 16 kHz
snap = session.step(frame_rgb, audio=audio_pcm, sugar=0.0, bitter=0.0)
forces = {k: snap.effector_channels[ch] for k, ch in key_map.items()}

# Blind evaluation
session.fly.freeze_plasticity(True)
session.fly.pan_plasticity.exploration_babble_ns = 0.0
session.save("checkpoints/mania_v151_ckpt.npz")
```

---

## 5. Honest Remaining Gaps to Expect During `flynetmania` Testing
1. **Visual crowding:** Moving background videos/BGA distractors drop target-vs-blank VPN cosine alignment to `0.105–0.118`; keep playfield backgrounds dim/static.
2. **Short-horizon `Task 5` / `Task 9` convergence:** Universal per-DN internal spike-history eligibility (with optional `enable_opponent_z_wait=True` for sparse competing choices) is verified unit-level (exact potentiation of acted DN + depression of unacted DN under 1-channel global reward), but end-to-end visuomotor 4K song mastery still requires **long multi-minute active training horizons** with babbling + `sleep()` consolidation.
3. **`full_malecns` right-eye EM proofreading bias:** Right optic lobe carries `1.15–1.36×` more proofread excitatory weight than left (evoked `Δ vs blank` `LC10+LC11` lateralization is clean `+1.0 / -1.0`).
