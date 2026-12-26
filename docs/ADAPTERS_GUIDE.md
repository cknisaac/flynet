# FlyNet Adapters & Developer Cookbook

`FlyNet` is designed as a **general-purpose living organism**. It does not know what a joystick, a game score, a robot wheel, or a `Gymnasium` observation space is — it only understands **sensory physics** (vision, sound, odor, airflow, touch, temperature, taste/pain) and produces **embodied motor behavior** (walking, turning, jumping, grooming, wing extension, proboscis extension, leg flexion, and descending-neuron activity).

This cookbook shows you how to bridge **any external task, game, simulator, or hardware sensor** into `FlyNet` cleanly.

---

## 1. The Core Mental Model

Think like a neuroethologist designing an arena for a real fruit fly:

1. **Map world state → `SensoryInput`**: Put visual scenes onto the fly's retina (`vision`), directional sounds into its stereo aristae (`audio`), chemical/semantic cues into its 51 olfactory glomeruli (`odor`), and task goals/hazards into natural **`sugar` / `water`** (reward) and **`bitter` / `heat_nociception`** (punishment).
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
| MOX / chemical gas sensors | `odor` (`dict` or `(51,)`) | 51-glomerulus `ORN` → Antennal Lobe → Mushroom Body |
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
    odor_vec = np.zeros(51, dtype=np.float32)
    odor_vec[: min(51, vec.size)] = np.clip(0.5 + 0.5 * np.tanh(vec[:51]), 0.0, 1.0)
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

## 8. Performance & Debugging Tips

- **Start small, scale up**: Prototype your adapter logic with `preset="lite_6k", body="dn_direct"` (instant startup, fast CPU stepping), then switch to `preset="fast_75k"` or `preset="full_malecns"` and `body="mujoco_treadmill"` on GPU without changing a single line of adapter code.
- **Match `step_ms` to your frame rate**: `step_ms=5` runs at `200 Hz` control cadence (`5 × 1 ms` biological substeps); `step_ms=10` (`100 Hz`) or `step_ms=16` (`~60 Hz`) aligns naturally with standard 60 FPS game loops while maintaining `1 ms` internal spiking accuracy.
- **Monitor neural health with `res.telemetry`**:
  - `kc_active_fraction` should sit around `0.03–0.15` during active sensory input (sparse coding).
  - `pam_reward_da` and `ppl1_aversive_da` confirm your natural reinforcement signals are actually reaching the Mushroom Body.
  - `orb2_ltm_mean` rising after `fly.rest(...)` confirms long-term memory consolidation took place.
  - `cx_bump_strength` and `cx_heading_rad` confirm the `EPG` heading compass is tracking visual/wind orientation.
