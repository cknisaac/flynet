"""Generic retinal pixel stimuli for Phase 3 (v1.5.1) visual-to-motor validation.

All stimuli are pure `(H, W, 3)` uint8 RGB frames (`H=48, W=96`) spanning the fly's
panoramic compound eye field (left half: left eye, right half: right eye), with zero
direct neural injection or task-specific encoding.
"""
from __future__ import annotations

import math

import numpy as np

DEFAULT_H = 48
DEFAULT_W = 96


def blank_frame(val: int = 16, h: int = DEFAULT_H, w: int = DEFAULT_W) -> np.ndarray:
    return np.full((h, w, 3), int(val), dtype=np.uint8)


def moving_bar(
    t_ms: int,
    *,
    direction: str = "right",
    speed_px_s: float = 120.0,
    bar_w: int = 10,
    fg: tuple[int, int, int] = (235, 235, 235),
    bg: int = 16,
    h: int = DEFAULT_H,
    w: int = DEFAULT_W,
) -> np.ndarray:
    frame = blank_frame(bg, h, w)
    shift = int((t_ms * 1e-3) * speed_px_s)
    if direction == "right":
        x0 = shift % w
        xs = [(x0 + k) % w for k in range(bar_w)]
        frame[:, xs, :] = fg
    elif direction == "left":
        x0 = (w - 1 - (shift % w)) % w
        xs = [(x0 - k) % w for k in range(bar_w)]
        frame[:, xs, :] = fg
    elif direction == "down":
        y0 = shift % h
        ys = [(y0 + k) % h for k in range(max(4, bar_w // 2))]
        frame[ys, :, :] = fg
    elif direction == "up":
        y0 = (h - 1 - (shift % h)) % h
        ys = [(y0 - k) % h for k in range(max(4, bar_w // 2))]
        frame[ys, :, :] = fg
    else:
        raise ValueError(f"Unknown direction: {direction}")
    return frame


def stationary_target(
    side: str = "left",
    *,
    color: tuple[int, int, int] = (240, 240, 240),
    bg: int = 16,
    radius_px: int = 7,
    h: int = DEFAULT_H,
    w: int = DEFAULT_W,
) -> np.ndarray:
    frame = blank_frame(bg, h, w)
    yy, xx = np.ogrid[:h, :w]
    cx = int(w * 0.25) if side == "left" else int(w * 0.75) if side == "right" else int(w * 0.5)
    cy = int(h * 0.5)
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
    frame[mask] = color
    return frame


def looming_disc(
    t_ms: int,
    duration_ms: int = 180,
    *,
    receding: bool = False,
    bg: int = 180,
    fg: int = 10,
    center_x_frac: float = 0.5,
    h: int = DEFAULT_H,
    w: int = DEFAULT_W,
) -> np.ndarray:
    """Dark looming (expanding) or receding (contracting) disc matching classic LC4/LPLC2 assays."""
    frame = blank_frame(bg, h, w)
    u = float(np.clip(t_ms / max(1, duration_ms), 0.0, 1.0))
    if receding:
        u = 1.0 - u
    r = 2.0 + (min(h, w) * 0.44) * (u ** 1.8)
    yy, xx = np.ogrid[:h, :w]
    cx = w * center_x_frac
    cy = h * 0.5
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    frame[mask] = (fg, fg, fg)
    return frame


def drifting_grating(
    t_ms: int,
    *,
    direction: str = "right",
    spatial_period_px: float = 16.0,
    temporal_hz: float = 4.0,
    contrast: float = 0.85,
    mean_lum: float = 128.0,
    h: int = DEFAULT_H,
    w: int = DEFAULT_W,
) -> np.ndarray:
    phase = 2.0 * math.pi * temporal_hz * (t_ms * 1e-3)
    if direction in ("right", "left"):
        sgn = -1.0 if direction == "right" else 1.0
        coords = np.arange(w, dtype=np.float32)[None, :]
        wave = np.sin(2.0 * math.pi * coords / spatial_period_px + sgn * phase)
        lum = np.clip(mean_lum * (1.0 + contrast * wave), 0.0, 255.0).astype(np.uint8)
        lum_2d = np.repeat(lum, h, axis=0)
    elif direction in ("down", "up"):
        sgn = -1.0 if direction == "down" else 1.0
        coords = np.arange(h, dtype=np.float32)[:, None]
        wave = np.sin(2.0 * math.pi * coords / spatial_period_px + sgn * phase)
        lum = np.clip(mean_lum * (1.0 + contrast * wave), 0.0, 255.0).astype(np.uint8)
        lum_2d = np.repeat(lum, w, axis=1)
    else:
        raise ValueError(f"Unknown direction: {direction}")
    return np.stack([lum_2d, lum_2d, lum_2d], axis=-1)


def target_with_distractor(
    t_ms: int,
    *,
    side: str = "left",
    h: int = DEFAULT_H,
    w: int = DEFAULT_W,
) -> np.ndarray:
    bg_g = drifting_grating(t_ms, direction="right", contrast=0.25, mean_lum=64.0, h=h, w=w)
    tgt = stationary_target(side=side, color=(250, 250, 250), bg=0, radius_px=7, h=h, w=w)
    mask = tgt.max(axis=-1) > 0
    bg_g[mask] = tgt[mask]
    return bg_g


def shuffled_frame(frame: np.ndarray, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    flat = frame.reshape(-1, frame.shape[-1]).copy()
    rng.shuffle(flat, axis=0)
    return flat.reshape(frame.shape)
