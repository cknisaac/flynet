# FlyNet Adapters & Developer Cookbook

`FlyNet` is designed as a **general-purpose living organism**. It does not know what a joystick, a game score, a robot wheel, or a `Gymnasium` observation space is — it only understands **sensory physics** (vision, sound, odor, airflow, touch, temperature, taste/pain) and produces **embodied motor behavior** (walking, turning, jumping, grooming, wing extension, proboscis extension, leg flexion, and descending-neuron activity).

This cookbook shows you how to bridge **any external task, game, simulator, or hardware sensor** into `FlyNet` cleanly.

---

## 1. The Core Mental Model

Think like a neuroethologist designing an arena for a real fruit fly:

1. **Map world state → `SensoryInput`**: Put visual scenes onto the fly's retina (`vision`), directional sounds into its stereo aristae (`audio`), chemical/semantic cues into its 53 `DoOR 2.0` olfactory glomeruli (`odor`, with backward-compatible `(51,)` vector support), and task goals/hazards into natural **`sugar` / `water`** (reward) and **`bitter` / `heat_nociception`** (punishment).
2. **Step the organism**: Call `res = fly.step(...)`.
3. **Map `MotorOutput` → world actions**: Read continuous locomotion (`res.forward`, `res.turn`, `res.lateral`), reflexes (`res.escape`, `res.motor.freeze_halt`, `res.motor.proboscis_extension`), per-leg forces (`res.leg_flexion`, `res.leg_contacts`), or bind any specific brain neuron population via `fly.register_output_channel(...)`.
4. **Consolidate memory between episodes**: Call `fly.rest(seconds=2.0)` to let `DPM` (`5-HT`) and `Orb2` consolidate short-term Mushroom Body traces into long-term memory, and `fly.freeze_plasticity(True)` during evaluation.

---

## 2. Adapting 2D Arcade & Top-Down Games

For flat 2D screens (dodgers, platformers, Atari, top-down chasers), use `vision_arena="flat_screen"` so the game frame maps cleanly onto the fly's frontal binocular visual field, and `body="dn_direct"` or `"vnc_motor"` for low-latency control:

```python
import numpy as np
from flynet import FlyNet

fly = FlyNet(
    preset="lite_6k",          # Switch to "fast_75k" or "full_malecns" on GPU
    body="dn_direct",
    vision_arena="flat_screen",
    plasticity=True,
    step_ms=5,
)

# Register custom discrete/analog action buttons from specific descending neurons:
fly.register_output_channel("dash_button", query="DNp01", gain=1.5)   # Giant Fiber looming escape -> dash/jump
fly.register_output_channel("brake_button", query="DNp09", gain=1.0)  # Freezing DN -> brake/crouch

prev_score = 0.0
for frame_idx in range(200):
    frame_rgb = get_game_frame()  # (H, W, 3) uint8 or float32
    score, took_damage = step_game_placeholder()

    # Translate game reward/damage into natural biological reinforcement:
    delta = score - prev_score
    prev_score = score
    sugar = float(np.clip(delta, 0.0, 1.0))
    bitter = 1.0 if took_damage else 0.0

    res = fly.step(vision=frame_rgb, sugar=sugar, bitter=bitter)

    # Read continuous horizontal movement + custom button trigger:
    move_x = res.turn                                          # < 0 left, > 0 right
    dash = res.motor.custom_channels["dash_button"] > 0.5
    brake = res.motor.custom_channels["brake_button"] > 0.5
```

**Design tip:** Flies naturally turn toward high-contrast moving visual targets (`LC10` object tracking) and trigger `DNp01` escape bursts on rapidly expanding looming objects (`LC4`/`LPLC2`). Framing collectibles as bright objects and hazards as rapidly expanding dark/red shapes lets you harness the fly's innate visual wiring *before* any learning even begins!

---

## 3. Adapting 3D First-Person Navigation & VR Steering

For 3D first-person engines (Unity, Godot, MuJoCo arenas, Doom/Minecraft-like views), use a wide-field projection (`vision_arena="panoramic_240"` or `"spherical_360"`) and pair it with `body="mujoco_treadmill"` (for a tethered fly walking on a VR trackball) or `body="mujoco_terrain"` (for free 3D walking):

```python
from flynet import FlyNet

fly = FlyNet(
    preset="fast_75k",
    body="mujoco_treadmill",
    vision_arena="panoramic_240",
    plasticity=True,
)

# Inside your 3D render loop:
res = fly.step(
    vision=panoramic_rgb_240deg,     # (H, W, 3) panoramic camera image
    wind_vec=(wind_x_mps, wind_y_mps),
    odor={"apple_cider_vinegar": plume_concentration},
    sugar=1.0 if reached_goal else 0.0,
)

# Drive the 3D avatar from the fly's physical treadmill velocity:
avatar_speed = res.forward
avatar_yaw_rate = res.turn
internal_compass_rad = res.telemetry.cx_heading_rad  # Emergent EPG ring-attractor angle
```

See [`examples/02_vr_treadmill_steering.py`](../examples/02_vr_treadmill_steering.py) for a complete runnable 240° visual-bar tracking loop.

---

## 4. Adapting Audio, Timing & Sequence Tasks

`FlyNet` accepts raw mono `(K,)` or stereo `(K, 2)` float32 audio chunks at `16 kHz` (`audio_sample_rate_hz=16000`). With `step_ms=5`, each step corresponds to `K = 80` samples (`5 ms × 16 kHz`).

```python
import numpy as np
from flynet import FlyNet

fly = FlyNet(preset="lite_6k", body="vnc_motor", step_ms=5)

sr = 16000
n_samples = int(sr * 0.005)  # 80 samples per 5 ms step
t = np.arange(n_samples, dtype=np.float32) / sr

# Example: 180 Hz stereo pulse biased to the left ear
tone = 0.6 * np.sin(2.0 * np.pi * 180.0 * t)
stereo_chunk = np.stack([tone, 0.2 * tone], axis=-1)

res = fly.step(audio=stereo_chunk)
print("Left/Right wing:", res.motor.wing_left, res.motor.wing_right, "Turn:", res.turn)
```

For precise multi-channel timing or rhythm-like cue tasks:
- **Sensory routing**: Pair stereo `audio` (carrier frequencies near `150–300 Hz` engage the Hopf arista most strongly) with localized visual cues in `vision` or direct `custom_currents_pA` onto sensory populations.
- **Temporal reinforcement**: Because `KC → MBON` eligibility traces peak within `~0.5–2.0 s`, deliver `sugar` promptly on well-timed hits and `bitter` / `heat_nociception` on misses or hazards.
- **Per-leg switches**: When reading discrete multi-key actions from the physical body, `res.leg_flexion` (`(6,)`: `[T1_L, T2_L, T1_R, T2_R, T3_L, T3_R]`) and `res.leg_contacts` (`(6,)` bool) expose all six legs independently!

See [`examples/04_courtship_song_audio.py`](../examples/04_courtship_song_audio.py) for a full stereo pulse-song example.

---

## 5. Adapting Robotic & IoT Sensors

Physical robots and simulated micro-rovers map directly onto `FlyNet`'s sensory suite:

| Robot Sensor | `SensoryInput` Field | Biological Pathway Engaged |
| :--- | :--- | :--- |
| Monocular / panoramic camera | `vision` (`(H, W, 3)`) | `R1–R8` → optic lobe → `LC4/LC10/LPLC/LPTC` |
| Ambient light / sky photodiode array | `ocelli` (`(3,)`) | Dorsal ocelli (`OCG/OCC/DNp28`) roll/pitch stabilization |
| Dual MEMS microphones | `audio` (`(K, 2)` @ 16 kHz) | Stereo Hopf arista → `JO-A/B` → `aPN1` |
| MOX / chemical gas sensors | `odor` (`dict`, `(53,)`, or legacy `(51,)`) | 53-glomerulus `DoOR 2.0` `ORN` → Antennal Lobe → Mushroom Body |
| Anemometer / optical-flow drift | `wind_vec` (`(wx, wy)` m/s) | Antennal `JO-C/E` → Central Complex wind heading |
| Thermistor / hygrometer | `temperature_c`, `humidity_rel` | `VP1–VP5` thermo/hygrosensors + `TrpA1` heat avoidance |
| Foot pressure / bumper switches | `tactile` (`(6,)`) | Tarsal mechanosensors & `FeCO` reflexes |

On the actuator side, feed `res.forward` and `res.turn` directly to differential-drive wheel velocities, or feed `res.motor.joint_angles_rad` (`(42,)`) / `res.leg_flexion` (`(6,)`) to a hexapod controller.

---

## 6. Plugging into `Gymnasium` with `FlyGymAdapter`

Use `FlyGymAdapter` to drop a living `FlyNet` organism straight into any standard `Gymnasium` environment (`obs, reward, terminated, truncated, info = env.step(action)`):

```python
import numpy as np
from flynet import FlyNet, FlyGymAdapter, SensoryInput

fly = FlyNet(preset="lite_6k", body="dn_direct", vision_arena="flat_screen", plasticity=True)

def obs_to_sensory(obs) -> SensoryInput:
    """Convert an environment observation into FlyNet SensoryInput."""
    if isinstance(obs, np.ndarray) and obs.ndim >= 2:
        return SensoryInput(vision=obs)
    # Example: encode a low-dimensional state vector into odor + wind + vision
    vec = np.asarray(obs, dtype=np.float32).ravel()
    odor_vec = np.zeros(53, dtype=np.float32)  # 53 DoOR 2.0 glomeruli (legacy (51,) also supported)
    odor_vec[: min(53, vec.size)] = np.clip(0.5 + 0.5 * np.tanh(vec[:53]), 0.0, 1.0)
    return SensoryInput(odor=odor_vec)

def motor_to_action(res):
    """Map FlyStepResult into the environment's action space."""
    return np.array([res.forward, res.turn, res.escape], dtype=np.float32)

def reward_to_reinforcement(reward: float) -> dict[str, float]:
    """Convert scalar RL reward into natural sugar (appetitive) / bitter (aversive)."""
    if reward > 0.0:
        return {"sugar": float(np.clip(reward, 0.0, 1.0))}
    if reward < 0.0:
        return {"bitter": float(np.clip(-reward, 0.0, 1.0))}
    return {}

adapter = FlyGymAdapter(
    fly,
    obs_to_sensory=obs_to_sensory,
    motor_to_action=motor_to_action,
    reward_to_reinforcement=reward_to_reinforcement,
)

# Standard Gymnasium loop:
# obs, info = env.reset()
# adapter.reset()
# reward = 0.0
# for _ in range(500):
#     action, res = adapter.act(obs, reward=reward)
#     obs, reward, terminated, truncated, info = env.step(action)
#     if terminated or truncated:
#         fly.rest(seconds=2.0)  # Consolidate episode memory!
#         obs, info = env.reset()
```

See [`examples/05_custom_game_adapter.py`](../examples/05_custom_game_adapter.py) for a complete, runnable standalone game using `FlyGymAdapter` and `register_output_channel`.

---

## 7. Virtual Optogenetics & Circuit Perturbation Cookbook

`fly.opto` lets you perform classic *Drosophila* neuroscience interventions cleanly in Python:

### Optogenetic Conditioning (Synthetic Reward Without Sugar)
Pair a neutral odor with `CsChrimson` photostimulation of `PAM` dopamine neurons to implant an artificial appetitive memory:

```python
fly.opto.stimulate("PAM", intensity_mw_mm2=1.2, opsin="CsChrimson")
for _ in range(40):
    fly.step(odor={"apple_cider_vinegar": 0.9})
fly.opto.clear()
fly.rest(seconds=3.0)  # Consolidate into Orb2 LTM
```

### Targeted Loss-of-Function Silencing (`GtACR1`)
Test causal necessity of a circuit node (e.g., silencing avoidance MBONs or the Giant Fiber `DNp01` escape neuron):

```python
fly.opto.silence("MBON_avoid", opsin="GtACR1")
res = fly.step(odor={"benzaldehyde": 0.9})
fly.opto.clear()
```

### Multi-Population Electrophysiology Recording & Checkpointing
```python
fly.opto.record("compass", "EPG")
fly.opto.record("reward_dan", "PAM")
fly.opto.record("escape_dn", "DNp01")

res = fly.step(vision=frame, sugar=0.8)
epg_trace = res.telemetry.recorded_traces["compass"]

# Freeze plasticity for clean A/B evaluation and checkpoint weights:
fly.freeze_plasticity(True)
fly.save("trained_agent.npz")

# Later, restore the exact learned Mushroom Body state:
fly.load("trained_agent.npz")
```

---

## 8. Native 3D Ethology Worlds, Dimorphism, Individuality, 3D Spatial Neuromodulation & Physiology (`v1.5.0`)

`FlyNet v1.5.0` ships built-in closed-loop 3D worlds, somatotopic mechanosensory controls, automatic sucrose path-integration homing, and physiological interventions so you can run multi-sensory navigation, social dyads, population heterogeneity, and wet-lab endocrine/immune experiments with zero external graphics dependencies.

### Closed-Loop 3D Ethology Arena (`FlyArena3D`)
Combine 4-channel RGB+UV panoramic rendering, 3-ocelli dorsal sky cones, turbulent odor plumes, thermal zones, and looming predators in a single step call (`arena.step_fly(...)`):

```python
from flynet import FlyNet, Arena3DConfig, FlyArena3D
from flynet.worlds import FoodPatch, ThermalZone, VisualLandmark

fly = FlyNet(preset="lite_6k", body="dn_direct", vision_arena="panoramic_240")
arena = FlyArena3D(
    Arena3DConfig(radius_mm=40.0, wind_vec_mps=(0.15, 0.0, 0.0), dt_ms=5.0),
    landmarks=[VisualLandmark(kind="vertical_bar", pos_mm=(18.0, 0.0, 0.0), radius_mm=3.0)],
    food_patches=[FoodPatch(pos_mm=(15.0, 5.0, 0.0), odor={"apple_cider_vinegar": 0.9}, sucrose=0.8)],
    thermal_zones=[ThermalZone(pos_mm=(-12.0, -8.0, 0.0), radius_mm=10.0, delta_temp_c=14.0)],
)

pose = None
for _ in range(40):
    pose, res, info = arena.step_fly(fly, pose, step_ms=5)
```

### Two-Fly Social Dyads (`TwoFlyDyad`) & Complete Sexual Dimorphism (`sex="female"`)
Instantiate male and/or female flies and couple them inside a shared `FlyArena3D` with 3D body+wing silhouettes, `1/r³` stereo wing song bioacoustics, downwind `cVA`, and contact `7,11-HD`/`7-T` pheromones:

```python
from flynet import FlyNet, DyadConfig, FlyArena3D, TwoFlyDyad

male = FlyNet(preset="lite_6k", body="dn_direct", sex="male", individual_seed=11)
female = FlyNet(preset="lite_6k", body="dn_direct", sex="female", individual_seed=29)
dyad = TwoFlyDyad(male, female, arena=FlyArena3D(), config=DyadConfig(init_distance_mm=3.0))

step = dyad.step(step_ms=5)
print(
    f"dist={step.distance_mm:.2f} mm  song={step.acoustic_db_at_b:.1f} dB  "
    f"receptivity={step.female_receptivity:.3f}  copulated={step.copulation_accepted}"
)
```

See [`examples/06_two_fly_courtship_dyad.py`](../examples/06_two_fly_courtship_dyad.py) for a complete runnable comparison of Male–Female courtship vs Male–Male aggression dyads.

### Developmental Individuality (`individual_seed`) & 3D Spatial Neuromodulation (`enable_spatial_neuromod=True`)
Create cohorts of distinct biological individuals (with stochastic `KC` calyx wiring, persistent turn handedness, and `DCN` visual scatter) and/or enable the `3,424`-voxel packed Brain+VNC anisotropic diffusion-uptake grid:

```python
from flynet import FlyNet, IndividualityConfig

fly = FlyNet(
    preset="lite_6k",
    body="dn_direct",
    sex="female",
    individual_seed=101,
    individuality_config=IndividualityConfig(synaptic_weight_cv=0.15, steering_lr_asym_std=0.09),
    enable_spatial_neuromod=True,
)
res = fly.step(odor={"apple_cider_vinegar": 0.8}, sugar=0.9)
da_mb = fly.spatial_neuromod.region_mean_uM("MB_L", "DA")
print(f"seed={res.telemetry.individual_seed}  MB_L [DA]={da_mb:.4f} uM")
fly.save("individual_101.npz")  # 108 B ind__* metadata restores exact structural wiring on cross-seed load()
```

### Physiological & Endocrine Interventions
Drive innate immunity (`Toll`/`IMD` + `Nemuri` sickness sleep), female post-mating `SP → SPR → SAG → DNp13` switching, and adult `Corpora Allata` `JH` aging/social experience directly through the `FlyNet` SDK:

```python
# 1. Innate immunity & Nemuri sickness sleep ("gram_pos" -> Toll/Dif, "gram_neg" -> IMD/Relish)
fly.immune_challenge(pathogen_load=0.8, kind="gram_pos")

# 2. Adult post-eclosion age & social housing experience -> Juvenile Hormone (JH) & Or47b gain
fly.set_adult_age_days(7.0, social_experience=0.8)

# 3. Seminal Sex Peptide delivery (valid when sex="female" -> post-mating rejection & oviposition)
sp_info = fly.deliver_sex_peptide(dose=1.0)
print(f"SP={sp_info['sex_peptide_level']:.2f}  SAG={sp_info['sag_activity']:.2f}")
```

### Somatotopic Bristles (`bristle_touch`), Leg Campaniform Load Feedback (`enable_cs_feedback`) & Automatic Sucrose Path-Integration Homing (`v1.5.0`)
- **`bristle_touch` (10-site bilateral somatotopic scratching)**: Pass a dict over `eye_head_L/R`, `antenna_L/R`, `notum_L/R`, `wing_margin_L/R`, `abdomen_L/R` (or a `(10,)` float array in `[0, 1]`) directly to `fly.step(bristle_touch=...)` or `SensoryInput(bristle_touch=...)` to evoke fast ipsilateral aimed-leg wipes (`eye/antenna → T1`, `notum → T2`, `wing_margin/abdomen → T3`) with site-specific Corfas–Dudai habituation and heterotypic dishabituation.
- **`enable_cs_feedback` (Campaniform Sensilla ablation toggle)**: Purified leg `TrCS`/`fCS`/`tiCS` stance load reinforcement and unloading-triggered swing transitions are enabled by default (`fly.body_port.enable_cs_feedback = True`) on `mujoco_treadmill`, `mujoco_terrain`, and `vnc_motor`; set `fly.body_port.enable_cs_feedback = False` to run CS-ablation gait controls.
- **Automatic Sucrose Path-Integration Homing**: In `FlyArena3D` (or any closed loop delivering `sugar >= 0.25`), sucrose taste automatically re-zeros the Central Complex `home_vec_xy` integrator and charges `res.telemetry.pi_food_memory`. Once the fly walks off-food past the excursion threshold (`||home_vec_xy|| >= 0.28`), `res.telemetry.pi_homing_active` automatically turns `True` and projects the home vector onto `FC2 → PFL3/PFL2 → LAL010/DNa02/DNa03` to steer the fly back to the food origin:

```python
# Somatotopic single-bristle touch (e.g., left thorax/notum -> ipsilateral T2 aimed wipe)
res = fly.step(bristle_touch={"notum_L": 0.9})

# Optional Campaniform Sensilla (TrCS/fCS/tiCS) load-feedback ablation toggle
if hasattr(fly.body_port, "enable_cs_feedback"):
    fly.body_port.enable_cs_feedback = True  # Set False to ablate stance reinforcement & unloading swing

# Inspect live sucrose path-integration homing telemetry during FlyArena3D foraging
print(f"pi_food_memory={res.telemetry.pi_food_memory:.3f}  homing={res.telemetry.pi_homing_active}")
```

---

## 9. Performance & Debugging Tips

- **Start small, scale up**: Prototype your adapter logic with `preset="lite_6k", body="dn_direct"` (instant startup, fast CPU stepping), then switch to `preset="fast_75k"` or `preset="full_malecns"` and `body="mujoco_treadmill"` on GPU without changing a single line of adapter code.
- **Match `step_ms` to your frame rate**: `step_ms=5` runs at `200 Hz` control cadence (`5 × 1 ms` biological substeps); `step_ms=10` (`100 Hz`) or `step_ms=16` (`~60 Hz`) aligns naturally with standard 60 FPS game loops while maintaining `1 ms` internal spiking accuracy.
- **Monitor neural & physiological health with `res.telemetry`**:
  - `kc_active_fraction` should sit around `0.03–0.15` during active sensory input (sparse coding).
  - `pam_reward_da` and `ppl1_aversive_da` confirm your natural reinforcement signals are actually reaching the Mushroom Body.
  - `orb2_ltm_mean` rising after `fly.rest(...)` confirms long-term memory consolidation took place.
  - `cx_bump_strength`, `cx_heading_rad`, `pi_food_memory`, and `pi_homing_active` confirm the `EPG` heading compass and automatic sucrose-drop `FC2 → PFL2/PFL3` path-integration homing are active.
  - `er5_slow_wave_hz`, `cibarial_pump_hz`, `nemuri_level`, `jh_hormone`, `hsp70_level`, `chill_coma_paralysis`, `female_receptivity_state`, and `oviposition_drive` expose live `v1.5.0` whole-organism states (and `res.motor.body_pose` exposes `cs_tr_strain_6` & `cs_ti_unload_6` on both `MuJoCo` & `VNC` bodies, plus `groom_active_zone`, `groom_bout_mode`, and `bristle_scratch_leg_6` on `MuJoCo` bodies via `MuJoCoFlyBodyPort`).
