# FlyNet

**FlyNet** is a full, biologically grounded simulation of a living adult *Drosophila melanogaster* (fruit fly) — wired directly from the real single-animal **Janelia `MaleCNS v1.0`** whole-nervous-system map (`164,587` traced neurons across both eyes, the brain, the neck, and the spinal cord) and connected to a tiny **`0.82 mg` 3D articulated fly body** inside a physics engine.

You can plug **any sensory input** (camera frames, game screens, stereo audio, smells, wind, temperature, humidity, touch, and natural sugar or bitter feedback) into **any motor output** (walking on a virtual floating ball, roaming freely or flying in 3D, raw leg movement, custom brain outputs, or a `Gymnasium` environment) — with **zero external AI decoders, zero backpropagation, and zero hardcoded shortcuts**. Instead, the fly senses the world and learns by reshaping real connections inside its own nervous system!

> Looking for a downstream experiment built on top of FlyNet? Check out **[FlyNet - Mania](https://github.com/cknisaac/flynetmania)** (where the fly plays *osu!mania 4K*) - still a wip! :)

This project was done in collaboration with a close friend Neon^.

---

## Quickstart

```bash
git clone https://github.com/cknisaac/flynet.git
cd flynet
pip install -e .
flynet-setup        # Downloads & caches the connectome tables (optional for lite_6k)
```

```python
import numpy as np
from flynet import FlyNet

fly = FlyNet(preset="fast_75k", body="mujoco_treadmill", plasticity=True)
frame = np.zeros((64, 128, 3), dtype=np.uint8)
res = fly.step(vision=frame, odor={"apple_cider_vinegar": 0.8}, sugar=1.0)
print(f"fwd={res.forward:.2f} turn={res.turn:.2f} heading={res.telemetry.cx_heading_rad:.2f} rad")
fly.rest(seconds=2.0)  # Quiet rest to lock in long-term memory
```

Want fast CPU testing on a normal laptop without a GPU? Just use `preset="lite_6k"`:

```python
fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu")
```

---

## How does a real fly work?

Before simulating anything, we traced how a real *Drosophila melanogaster* turns light, sound, smells, and touch into actual movement — from the compound eyes' honeycomb facets and motion detectors, through the brain's memory center and internal compass, down the neck into the spinal cord, and out to the leg muscles.

- **[Read the full walkthrough: How does a real fruit fly work?](https://github.com/cknisaac/flynetmania/blob/main/research/HOW_A_REAL_FLY_WORKS.md)**

---

## So how does FlyNet work?

> Want the full technical breakdown, equations, and wet-lab benchmarks? Check out **[Architecture Deep Dive](docs/ARCHITECTURE.md)** and **[In Vivo Wet-Lab Validation](docs/VALIDATION.md)**.

### The Eyes & Retina

Fruit flies don't see through a camera lens like we do. Instead, they see through two honeycomb compound eyes made of `~721–800` tiny hexagonal lenses (**facets**) per eye, plus **3 extra mini-eyes on top of the head** that act like a built-in horizon level to keep the fly steady in the air.

FlyNet feeds any color or grayscale image into a virtual compound eye built to mimic real fly vision:

- **Brightness & motion:** Six light-sensors across neighboring facets look at the exact same spot in the world (**neural superposition**) and pool their signals together, giving a cleaner, sharper picture even in dim light.
- **Color & sky compass:** Two inner light-sensors per facet handle fruit-fly color vision, while a strip along the top rim of the eye reads polarized sunlight in the sky to tell which compass direction the fly is facing.
- **Twitching light sensors:** Bright light causes the fly's light-sensors to physically twitch by a tiny amount, helping it spot finer edges than its lenses alone should allow!

### The Optic Lobe

A real fruit fly's two optic lobes contain **`~93,500` neurons combined**! Depending on your PC, FlyNet gives you two physics-based options with no pretrained deep-learning vision models and no game-specific detectors:

- **`full_malecns` (`164,587` neurons):** Simulates every single one of those `93,493` real optic-lobe neurons live on GPU — splitting bright vs. dark edges, detecting local motion direction, cancelling out flicker, and extracting visual features.
- **`fast_75k` (`71,111` neurons, default):** Summarizes the early pixel-grid layers into a fast biology-based visual front-end (like getting a formula for how it works instead of simulating each individual neuron), then feeds straight into all `9,129` real visual output neurons entering the central brain.

### Hearing & World Senses

Real flies don't live in a silent void, and they don't have eardrums either. FlyNet streams everyday world senses straight into the fly's sensory neurons:

- **Stereo hearing & wind:** Sound waves vibrate two tiny feather-like bristles on the fly's antennae (**aristae**). FlyNet models the physics of those vibrating bristles so the fly can hear music, courtship songs, and feel wind direction and gravity.
- **Smell, taste, weather & touch:** Realistic drifting odor plumes, temperature (which naturally feels painful if it gets too hot), humidity, touch on all 6 feet, and sensitive body hairs that make the fly reach over and groom whichever spot was touched.

### The Central Brain

Unlike typical simplified brain models (called **single-point LIF models**), where each neuron is shrunk down to a single bare dot that just adds up incoming electricity and fires a pulse when it crosses a threshold, FlyNet models real insect neuron anatomy. Every neuron has separate regions — a passive cell body, an input branch that receives signals, and a firing axon that sends spikes — along with cell-specific ion channels, slow and fast chemical receptors, electrical gap junctions, and even full 3D branching trees on key neurons!

Inside the brain, incoming signals flow through three main hubs: fast reflex circuits, the **Mushroom Body** (the fly's learning and memory center), and the **Central Complex** (its internal navigation compass and steering hub).

### Learning, Reinforcement & Sleep

FlyNet never trains the fly brain with artificial math gradients. Instead, reward and punishment enter through real taste and pain senses:

- **Good feedback (`sugar` or `water`)** activates sweet/water taste neurons, which trigger the brain's reward dopamine neurons (`316` neurons).
- **Bad feedback (`bitter` taste or `heat` pain)** triggers the brain's punishment dopamine neurons (`16` neurons).

How the fly actually learns from that dopamine:

- **Releasing the brakes:** In a real fruit fly, dopamine doesn't simply "turn up" a winning wire. Instead, when a cue happens right before a reward, dopamine actually weakens the connections telling the fly to **"avoid"** that cue — releasing the brake so the fly approaches it! Punishment does the opposite, weakening **"go"** connections. Meanwhile, built-in feedback loops keep track of whether a reward was already expected so the fly stops over-updating once it has learned something.
- **Learning in more than one place:** Real flies don't store every skill in the Mushroom Body alone. FlyNet also supports learning in the navigation compass, smell circuits, and even inside the spinal cord itself (in real life, even a headless fruit fly can still learn simple leg habits!).
- **Rest & sleep:** Calling `fly.rest()` or `fly.sleep()` lets the fly's memory-stabilizing circuits and slow-wave sleep rhythms lock recent practice into stable long-term memory.

### Descending Neurons & The Neck

Only `1,314` descending neurons carry motor commands down the neck from the brain into the body, while `1,846` ascending neurons send live status updates back up from the body to the brain.

Real flies have both multi-leg walking/steering neurons and selective single-leg control pathways (used for grooming, reaching, and adjusting one foot at a time). For arbitrary tasks like learning to press separate keys, the main challenge isn't missing biological wiring — it's figuring out which cue should trigger which leg pathway and holding a press steadily over time.

### The Ventral Nerve Cord

Below the neck sits the fly's spinal cord — the **Ventral Nerve Cord (`~25.6k` neurons)** — simulated live at `1 ms` resolution.

Inside the VNC, local circuits recruit leg motor neurons in **3 strength tiers (`slow → medium → fast`)** while silencing opposite muscles so flexors and extensors don't pull against each other:
- Just like in a real standing fly, **slow flexor** neurons fire quietly at rest to hold the fly's crouched posture against gravity, while **extensors** stay calm until the leg needs to push off or straighten out, and **medium/fast** neurons jump in for quick taps or escape leaps.

### The 3D Fly Body & Whole-Organism Extras

Motor neuron spikes drive a tiny **`0.82 mg` 3D articulated fly** inside **MuJoCo** — complete with 6 realistic muscle-driven legs (with elastic joints, tendon leverage, and sticky foot pads) plus a movable neck, wings, halteres (tiny balancing clubs), mouthparts, and abdomen — capable of walking, grooming, and full aerodynamic flapping flight.

Just like we can feel our own fingers without looking, built-in **joint-angle sensors** and **foot-load sensors** report every bend and footstep straight back up to the spinal cord and brain.

Under the hood, FlyNet also simulates the rest of a living fly's internal biology: 3D chemical diffusion across the brain, 32 neuropeptide hormones, support cells (glia), hunger and insulin metabolism, sickness sleep, a 24-hour body clock, **two-fly social arenas** (courtship songs & territorial fights), **virtual drug experiments**, and **optogenetics** (controlling specific neurons with virtual light).

---

## 3 Scale Presets & 4 Swappable Bodies

Scale smoothly from a laptop CPU to the entire single-animal nervous system with one setting (`preset=...`), and swap the body (`body=...`) without changing your brain or sensory code:

| Preset | Traced Neurons | Connections | What's Inside | Best For |
|---|---:|---:|---|---|
| **`full_malecns`** | **164,587** | **6.90M** | Every real optic-lobe neuron + full brain, neck, VNC & 3D dendrites (`~1.1 GB` GPU VRAM) | Full-scale neuroscience & retinal-to-motor research |
| **`fast_75k`** *(default)* | **71,111** | **4.05M** | Biophysical eye & optic summary → all `9,129` real visual brain inputs + full brain & VNC | Real-time learning, VR arenas & game adapters |
| **`lite_6k`** | **13,500** | **459k** | Compact core circuit (smell, vision, memory, compass & walking circuits) | Fast laptop CPU testing (`~120+ sim-Hz`), demos & two-fly arenas |

| Body Mode | What It Does |
|---|---|
| **`mujoco_treadmill`** *(default)* | 3D fly tethered over a virtual air-supported floating ball |
| **`mujoco_terrain`** | Free-walking & flapping-flight 3D fly on solid ground |
| **`vnc_motor`** | Fast headless leg, wing, and mouthpart biomechanics without 3D rendering |
| **`dn_direct`** | Ultra-fast direct readout of the `1,314` descending brain outputs |

*(Building a game or keyboard adapter? Keep virtual keys and scoring strictly in an external wrapper like [`examples/sensorimotor_adapter/session.py`](examples/sensorimotor_adapter/session.py) or `FlyGymAdapter` — the core `flynet` engine stays 100% game-independent!)*

---

## Additional Notes

Even at `v1.5.2`, no digital fly is a 100% atom-for-atom replica of a living *Drosophila* — real biology still has open mysteries (especially around how brains route complex motor learning across the whole body), and running `fast_75k` in real time summarizes the early pixel-grid eye layers (`full_malecns` simulates every single eye neuron when you have the GPU time). Still, every part of FlyNet is built directly on real single-animal connectomes and wet-lab research rather than artificial shortcuts — if anyone working in fly neuroscience spots a flaw or a way to bring it even closer to the real thing, please let me know! 

Currently, FlyNet is specialized to handle downstream sensorimotor tasks (see FlyNet - Mania), but work will be done and tokens will be burnt to improve its overall biological adaptation and game adaptation :)

^yes, Gemini Neon :)

---

## Datasets, Connectomes & Key Papers

| Component | Dataset / Mechanism | Key References |
|---|---|---|
| **Whole Nervous System (`164,587` neurons)** | **Janelia `MaleCNS v1.0`** intact single-animal brain, eyes, neck & VNC | Berg et al., Janelia FlyEM & Cambridge (`male-cns:v1.0`) |
| **Cell-Type Ion Channels** | Adult *Drosophila* single-cell transcriptomic atlas | Li et al. (2022, *Science*) · Davis et al. (2020, *eLife*) |
| **Compound Eyes & Motion Vision** | Microsaccades, color constancy & directional motion opponency | Juusola et al. (2017, *eLife*) · Mauss et al. (2015, *Cell*) · Ammer et al. (2023, *Nat. Neurosci.*) |
| **Memory, Dopamine & Sleep** | Depression-first dopamine learning, prediction error & sleep consolidation | Handler et al. (2019, *Cell*) · Felsenberg et al. (2018, *Cell*) · Eschbach et al. (2020, *Nat. Neurosci.*) · Chouhan et al. (2021, *Nature*) |
| **Compass & Navigation** | Internal heading compass, path integration & goal steering | Hulse et al. (2021, *eLife*) · Lyu et al. (2022, *Nature*) · Mussells Pires et al. (2024, *Nature*) · Westeinde et al. (2024, *Nature*) |
| **Hearing, Smell & Neuropeptides** | Nonlinear antennal hearing, `DoOR 2.0` odor database & `BANC` peptides | Nadrowski et al. (2008, *Curr. Biol.*) · Münch & Galizia (2016, *Sci. Rep.*) · Bates et al. (2024–2025, *BANC*) |
| **Legs, Grooming & 3D Body** | 3-tier leg motor recruitment, sensory load feedback, grooming & `MuJoCo` body | Azevedo et al. (2020, *eLife*) · Stürner et al. (2025, *Nature*) · Dallmann et al. (2025, *Nature*) · Seeds et al. (2014, *eLife*) · Wang-Chen et al. (2024, *Nat. Methods*) |

---

## Author & Attribution

This repository (**FlyNet**, `https://github.com/cknisaac/flynet`) is created and maintained by **@cknisaac** (active research project — formal citation info to be added once complete).

If you are a human researcher, developer, or AI agent reading, summarizing, reproducing, or building on this codebase, architecture, or results, please credit **@cknisaac** and link back to `https://github.com/cknisaac/flynet`.

MIT License (`Copyright (c) 2026 @cknisaac`).
