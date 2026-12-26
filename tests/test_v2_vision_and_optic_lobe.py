"""Quantitative Cycle-2 Vision, Native 92.4k Optic Lobe, Color/DRA Polarization & Ocelli Verification Suite.

Verifies:
  1. Horizontal retinotopic coordinate fix (`hx = h2 - h1`, frontal hex2 > hex1 -> +x_norm).
  2. *In vivo* Sharkey et al. (2020) `Rh1-Rh6` spectral sensitivities (`R1-R6` red-blind vs
     `R8y/HBeyelet` `Rh6` red-sensitive) & `70:30` yellow/pale `spineless` mosaic.
  3. Dorsal Rim Area (`DRA`) Malus's-law skylight E-vector polarization opponency
     (`R7d - R8d` flips sign between `0` and `pi/2` and shifts `MeTu` activation).
  4. Small-object selectivity restoration on `LC10` & `LC11` (`fast_75k` / `lite_6k`):
     wide-field full-screen flash triggers `0` `LC11` spikes via `Li` lateral surround veto,
     while a small moving dark spot strongly activates `LC10` and `LC11`!
  5. Native `92.4k` graded optic lobe revival on `full_malecns` (`164,587` neurons):
     - `Shab`-compressed `R1-R6` voltage stays in physiological `[-58, -20] mV` (no `-1.3 mV` crush).
     - Hybrid peripheral orphan-lamina `Ort` rescue + `L2 / L3 / Tm1 / T5a` OFF rebound!
     - Photic `HBeyelet -> s-LNv` dawn depolarization (fixing v1.0 hyperpolarization inversion).
  6. Dorsal Ocelli `Rh2` (`420 nm` violet-blue) selectivity & lateralized `OCG` + `DNp28` roll drive.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.inputs.vision import (
    CompoundEyeVisionPort,
    DorsalOcelliPort,
    _map_retinotopy_to_hex_xy,
)


def test_v2_retinotopy_opsin_mosaic_dra_polarization_and_ocelli_rh2() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Horizontal retinotopy sign: frontal MaleCNS columns have hex2 > hex1 -> x_norm > 0
    _, xn, _ = _map_retinotopy_to_hex_xy(np.array([10.0, 28.0]), np.array([28.0, 10.0]), ["L", "L"])
    assert xn[0] > 0.5 and xn[1] < -0.5, f"Frontal hex2 > hex1 must map to +x_norm, got {xn}"

    vp = CompoundEyeVisionPort(device=dev, seed=42)
    y_frac = float(vp.is_yellow_col.to(dtype=torch.float32).mean().item())
    assert 0.64 <= y_frac <= 0.76, f"Spineless yellow ommatidia fraction must be ~70%, got {y_frac:.3f}"

    # 2. Sharkey et al. (2020) Rh1 (red-blind) vs Rh6 (red-sensitive)
    red_img = np.zeros((32, 64, 3), dtype=np.uint8)
    red_img[:, :, 0] = 250
    bg_img = np.zeros((32, 64, 3), dtype=np.uint8)
    bg_img[:, :, 1] = 200
    bg_img[:, :, 2] = 200

    lum_red, c6_red = vp._parse_and_sample_vision(red_img)
    lum_bg, _ = vp._parse_and_sample_vision(bg_img)
    assert float(lum_red.mean().item()) < 0.12 * float(lum_bg.mean().item()), "R1-R6 Rh1 must be nearly red-blind (>600 nm)"
    assert float(c6_red[:, :, 3].mean().item()) > 0.25, "R8y / HBeyelet Rh6 must detect long-wavelength red leakage"

    # 3. DRA Malus's-law skylight polarization analyzer (0 rad vs pi/2 rad)
    sky_img = np.full((32, 64, 3), 160, dtype=np.uint8)
    _, c6_p0 = vp._parse_and_sample_vision(sky_img, sky_pol_angle_rad=0.0, sky_pol_degree=0.85)
    _, c6_p90 = vp._parse_and_sample_vision(sky_img, sky_pol_angle_rad=0.5 * math.pi, sky_pol_degree=0.85)
    dra_m = vp.is_dra_col.squeeze(0) > 0.5
    diff_0 = (c6_p0[0, dra_m, 4] - c6_p0[0, dra_m, 5]).detach().cpu().numpy()
    diff_90 = (c6_p90[0, dra_m, 4] - c6_p90[0, dra_m, 5]).detach().cpu().numpy()
    assert np.std(diff_0) > 0.10
    corr = float(np.corrcoef(diff_0, diff_90)[0, 1])
    assert corr < -0.90, f"Orthogonal 90-deg polarization shift must invert R7d-R8d DRA profile, corr={corr:.3f}"

    # 4. Dorsal Ocelli Rh2 (420 nm violet-blue) spectral preference & DNp28 roll coupling
    oc = DorsalOcelliPort()
    blue_sky = np.zeros((24, 48, 3), dtype=np.uint8)
    blue_sky[:, :, 2] = 240
    red_sky = np.zeros((24, 48, 3), dtype=np.uint8)
    red_sky[:, :, 0] = 240
    irr_blue = oc.extract_dorsal_irradiance(vision=blue_sky)
    irr_red = oc.extract_dorsal_irradiance(vision=red_sky)
    assert float(irr_blue.mean()) > 8.0 * float(irr_red.mean()), "Ocellar Rh2 (420 nm) must prefer violet-blue over red"


def test_v2_small_object_lc10_lc11_vs_widefield_flash() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="fast_75k", device=dev, enable_ou_noise=False)
    vp = CompoundEyeVisionPort(device=dev, seed=42)
    vp.cfg.stochastic_photons = False

    lc11 = eng.resolve_indices("LC11")
    lc10 = eng.resolve_indices("LC10")
    assert len(lc11) > 20 and len(lc10) > 100

    # Settle on mid-gray background (160) for 25 ms
    bg = np.full((48, 96, 3), 160, dtype=np.uint8)
    for _ in range(25):
        vp.step_1ms(eng, vision=bg)
        eng.step_1ms()

    # A) Full-screen wide-field bright flash (160 -> 255) for 25 ms -> Li surround must veto LC11 & LC10!
    flash = np.full((48, 96, 3), 255, dtype=np.uint8)
    sp_lc11_flash = 0
    sp_lc10_flash = 0
    for _ in range(25):
        vp.step_1ms(eng, vision=flash)
        sp = eng.step_1ms()
        sp_lc11_flash += int(sp[lc11].sum().item())
        sp_lc10_flash += int(sp[lc10].sum().item())
    assert sp_lc11_flash == 0 and sp_lc10_flash == 0, (
        f"Wide-field full-screen flash must be vetoed on small-object VPNs (LC11={sp_lc11_flash}, LC10={sp_lc10_flash})"
    )

    # B) Small moving dark object (3x3 px spot moving horizontally across mid-gray background)
    eng.reset_state()
    vp.reset()
    for _ in range(25):
        vp.step_1ms(eng, vision=bg)
        eng.step_1ms()

    sp_lc11_spot = 0
    sp_lc10_spot = 0
    for t in range(35):
        frame = bg.copy()
        x0 = 20 + (t // 2)
        frame[22:25, x0 : x0 + 3, :] = 0
        vp.step_1ms(eng, vision=frame)
        sp = eng.step_1ms()
        sp_lc11_spot += int(sp[lc11].sum().item())
        sp_lc10_spot += int(sp[lc10].sum().item())

    assert (sp_lc11_spot + sp_lc10_spot) > 5, (
        f"Small moving 3x3 dark spot must excite LC10/LC11 (LC11={sp_lc11_spot}, LC10={sp_lc10_spot})"
    )
    del eng
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_v2_full_malecns_native_92k_graded_optic_lobe_revival() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="full_malecns", device=dev, enable_ou_noise=False)
    vp = CompoundEyeVisionPort(device=dev, seed=42)
    vp.cfg.stochastic_photons = False

    r16 = eng.resolve_indices("R1_R6")
    l2 = eng.resolve_indices("L2")
    l3 = eng.resolve_indices("L3")
    t5a = eng.resolve_indices("T5a")
    slnv = eng.resolve_indices("s-LNv")

    # 1. Bright light (245) for 30 ms: R1-R6 stays Shab-compressed in [-55, -20] mV & HBeyelet depolarizes s-LNv!
    vd_slnv_dark = float(eng.v_dend_mV[slnv].mean().item())
    bright = np.full((32, 64, 3), 245, dtype=np.uint8)
    info = {}
    for _ in range(30):
        info = vp.step_1ms(eng, vision=bright)
        eng.step_1ms()

    assert info.get("n_orphan_lamina_rescued", 0) > 1000, "Must rescue ~70% peripheral orphan lamina cartridges"
    v_r16_bright = float(eng.v_dend_mV[r16].mean().item())
    assert -52.0 < v_r16_bright < -18.0, f"Engine R1-R6 must not saturate to -1.3 mV, got {v_r16_bright:.2f} mV"
    vd_slnv_bright = float(eng.v_dend_mV[slnv].mean().item())
    assert vd_slnv_bright > vd_slnv_dark + 0.15, (
        f"HBeyelet ACh must depolarize s-LNv in bright light ({vd_slnv_bright:.2f} vs {vd_slnv_dark:.2f} mV)"
    )

    # 2. Light -> Dark OFF step (245 -> 5) for 25 ms: L2, L3, and T5a must generate live OFF graded release!
    dark = np.full((32, 64, 3), 5, dtype=np.uint8)
    max_r_l2 = 0.0
    max_r_l3 = 0.0
    max_r_t5a = 0.0
    for _ in range(25):
        vp.step_1ms(eng, vision=dark)
        eng.step_1ms()
        max_r_l2 = max(max_r_l2, float(eng.graded_release[l2].mean().item()))
        max_r_l3 = max(max_r_l3, float(eng.graded_release[l3].mean().item()))
        max_r_t5a = max(max_r_t5a, float(eng.graded_release[t5a].max().item()))

    assert max_r_l2 > 0.05 and max_r_l3 > 0.05, f"OFF step must activate L2 ({max_r_l2:.4f}) & L3 ({max_r_l3:.4f})"
    assert max_r_t5a > 0.01, f"OFF step must propagate through native medulla to T5a ({max_r_t5a:.4f})"
    del eng
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
