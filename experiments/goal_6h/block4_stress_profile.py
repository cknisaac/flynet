"""6-Hour Goal Run — Block 4: SensorimotorSession Profiling, Stability & Drift Stress Tests."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "examples" / "sensorimotor_adapter"))
from session import ExternalSwitchConfig, SensorimotorSession  # noqa: E402


def _profile(preset: str, body: str, device: str, n_steps: int) -> dict:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    sess = SensorimotorSession(
        preset=preset,
        body=body,
        device=device,
        seed=42,
        step_ms=5,
        plasticity=True,
        switch_cfg=ExternalSwitchConfig(on_threshold_uN=1.8, off_threshold_uN=0.9),
    )
    frame = np.zeros((48, 96, 3), dtype=np.uint8)
    frame[:, 20:36, 1] = 220
    # Warmup
    for _ in range(5):
        sess.step(frame)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    nan_found = False
    for k in range(n_steps):
        frame_k = np.roll(frame, shift=(k * 2) % 96, axis=1)
        snap = sess.step(frame_k, sugar=0.5 if (k % 20 == 0) else 0.0)
        for lp in snap.leg_physiology.values():
            if not (np.isfinite(lp.ti_flex_force_uN) and np.isfinite(lp.ft_angle_rad)):
                nan_found = True
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1) if (device == "cuda" and torch.cuda.is_available()) else 0.0
    sess.close()
    del sess
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "preset": preset,
        "body": body,
        "device": device,
        "n_steps_5ms": n_steps,
        "sim_ms_total": n_steps * 5,
        "wall_s": round(dt, 3),
        "steps_per_sec": round(n_steps / max(dt, 1e-6), 2),
        "sim_ms_per_sec": round((n_steps * 5) / max(dt, 1e-6), 2),
        "peak_vram_mb": peak_mb,
        "nan_found": nan_found,
    }


def _check_zero_drift() -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sess_ckpt.npz"
        s1 = SensorimotorSession(preset="lite_6k", body="mujoco_treadmill", device="cpu", seed=17, step_ms=5)
        f = np.full((32, 64, 3), 24, dtype=np.uint8)
        f[:, 10:22, 1] = 230
        s1.step(f, sugar=1.0)
        s1.step(f)
        s1.save(p)
        sn1 = s1.step(f)

        s2 = SensorimotorSession(preset="lite_6k", body="mujoco_treadmill", device="cpu", seed=99, step_ms=5)
        s2.load(p)
        sn2 = s2.step(f)

        v_drift = float((s1.fly.engine.v_dend_mV - s2.fly.engine.v_dend_mV).abs().max().item())
        f_drift = max(
            abs(sn1.leg_physiology[l].ti_flex_force_uN - sn2.leg_physiology[l].ti_flex_force_uN)
            for l in sn1.leg_physiology
        )
        return {"cpu_v_dend_drift_mV": v_drift, "cpu_leg_force_drift_uN": f_drift, "passed": bool(v_drift == 0.0 and f_drift == 0.0)}


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    profiles = [
        _profile("lite_6k", "vnc_motor", dev, 200),
        _profile("lite_6k", "mujoco_treadmill", dev, 200),
        _profile("fast_75k", "vnc_motor", dev, 100),
        _profile("fast_75k", "mujoco_treadmill", dev, 50),
        _profile("full_malecns", "vnc_motor", dev, 40),
    ]
    for p in profiles:
        print(f"  {p['preset']:12s} {p['body']:17s} ({p['device']}): {p['steps_per_sec']:6.1f} step/s "
              f"({p['sim_ms_per_sec']:6.1f} sim-ms/s), VRAM={p['peak_vram_mb']:6.1f} MB, NaN={p['nan_found']}")
    drift = _check_zero_drift()
    print(f"  Checkpoint zero-drift: {drift}")
    out_p = _ROOT / "experiments/results/goal_6h/block4_stress_profile.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"version": "1.5.1", "profiles": profiles, "checkpoint_zero_drift": drift}, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
