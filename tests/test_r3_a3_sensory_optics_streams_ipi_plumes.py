"""Round-3 Cycle B (Avenue 3) Live-Engine Sensory Verification Suite.

Verifies all 4 R3_A3 sensory upgrades against live `MaleCNSEngine` (`lite_6k` + `B = 8`
`MultiBranchDendriticTree` and `fast_75k`) across `CompoundEyeVisionPort`, `DorsalOcelliPort`,
`HopfStereoAristaPort`, and `WorldAndNaturalRLPort`:

  1. Anatomical corneal PSF (`5.2 deg` eq / `3.9 deg` acute invariant across `(48, 96)` &
     `(128, 256)`), diffeomorphic male dorsal-frontal love spot (`dphi_love <= 3.6 deg < dphi_eq`,
     `0` folded columns, `facet_photon_gain ~ 1.41x`), and authentic Kirschfeld `R1-R6`
     superposition (`~1/sqrt(6)` shot-noise CV reduction without inter-ommatidial cross-blur).
  2. Expanded `MaleCNS` `LC` & `AOTU` (`MeTu1-4 -> TuBu01-10 -> ER*`) & visual calyx
     (`aMe12 / aMe26`) preset retention, live spiking, and conductance selectivity:
     - `LC6` & `LC16` looming >> settled receding
     - `LC15` narrow moving vertical bar >> tiny spot, horizontal bar & wide-field flash
     - `LC18` ultra-small `2x2` moving spot >> wide looming (and sharp size tuning vs `LC11`)
     - `LC12` contrast-polarity-invariant bright & dark moving object
     - `LC10a` live `pC1`-driven arousal gain (leaving `LC10b` & `LC10d` invariant)
     - `MeTu2a/2b` DRA polarization (-> live `TuBu01/06` spikes) vs `MeTu1/3c/4` zero DRA bleed
     - `MeTu3c` (-> `TuBu09/10`) & `aMe12` / `aMe26` UV-green visual calyx opponency
  3. Live `35 ms` courtship song IPI bandpass selectivity through `HopfStereoAristaPort` AND
     native MaleCNS `JO-B -> aPN1 -> aLN(m)/DNg29/AVLP720-722m/vPN1 -> pC1` circuit on both
     `lite_6k` (+ `B = 8` dendrites) and `fast_75k` (`35 ms` >> `15 ms`, `75 ms`, `160 Hz` sine).
  4. Demir (2020) turbulent filamentous odor plumes (config + inline `"plume"` dict),
     `1-3 ms` cross-wind bilateral antennal delay (`±2 ms` at `±0.15 m/s`, bypassed on explicit
     stereo), Stull (2011) psychrometric wet-bulb evaporative cooling (`TRN_VP1m` + `TRN_VP3a`
     excitation & `TRN_VP2` suppression on constant-`T_db` dry gust, plus VPD scaling on `VP4`),
     and exact `0.0`-drift pickle-free `.npz` round-trip on all 4 input ports.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from flynet.core.dendritic_3d_cables import MultiBranchDendriticTree
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.inputs.audition import HopfStereoAristaPort
from flynet.inputs.vision import (
    FLYVIS_UV,
    N_HEX_COLS,
    CompoundEyeVisionPort,
    DorsalOcelliPort,
    VisionConfig,
    _FLYVIS_UV_LOOKUP,
    _HEX_X_EUC,
    _HEX_X_REL,
    _HEX_Y_EUC,
    _HEX_Y_REL,
)
from flynet.inputs.world_and_rl import GLOM_TO_IDX, WorldAndNaturalRLPort, WorldRLConfig


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _measured_1d_fwhm_deg(kernel_t: torch.Tensor, deg_per_px: float) -> float:
    k = kernel_t.detach().cpu().numpy().astype(np.float64).ravel()
    k = k / max(float(k.sum()), 1e-12)
    rad = len(k) // 2
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    sigma_px = math.sqrt(float(np.sum(k * x * x)))
    return 2.35482 * sigma_px * float(deg_per_px)


def _count_folded_hex_triangles(xs: np.ndarray, ys: np.ndarray) -> tuple[int, int]:
    """Count orientation-inverted elementary hex triangles relative to canonical `(x_euc, y_euc)`."""
    folded = 0
    total = 0
    for i, (u, v) in enumerate(FLYVIS_UV):
        for (du1, dv1), (du2, dv2) in (((1, 0), (0, 1)), ((0, 1), (-1, 1))):
            j = _FLYVIS_UV_LOOKUP.get((u + du1, v + dv1))
            k = _FLYVIS_UV_LOOKUP.get((u + du2, v + dv2))
            if j is None or k is None:
                continue
            total += 1
            a_ref = (
                (_HEX_X_EUC[j] - _HEX_X_EUC[i]) * (_HEX_Y_EUC[k] - _HEX_Y_EUC[i])
                - (_HEX_Y_EUC[j] - _HEX_Y_EUC[i]) * (_HEX_X_EUC[k] - _HEX_X_EUC[i])
            )
            a_cur = (
                (float(xs[j]) - float(xs[i])) * (float(ys[k]) - float(ys[i]))
                - (float(ys[j]) - float(ys[i])) * (float(xs[k]) - float(xs[i]))
            )
            if a_ref * a_cur <= 0.0:
                folded += 1
    return folded, total


def _make_pulse_song(
    dur_ms: int,
    ipi_ms: float,
    *,
    carrier_hz: float = 250.0,
    sigma_ms: float = 2.8,
    amp: float = 0.55,
    sr_hz: int = 16000,
) -> np.ndarray:
    n = int(dur_ms * sr_hz // 1000)
    t_ms = np.arange(n, dtype=np.float64) * (1000.0 / float(sr_hz))
    sig = np.zeros(n, dtype=np.float64)
    k = 0
    while True:
        t0 = 20.0 + k * float(ipi_ms)
        if t0 >= dur_ms:
            break
        dt = t_ms - t0
        sig += amp * np.exp(-0.5 * (dt / sigma_ms) ** 2) * np.sin(2.0 * math.pi * carrier_hz * (dt * 1e-3))
        k += 1
    return sig.astype(np.float32)


def _make_sine_song(
    dur_ms: int,
    freq_hz: float = 160.0,
    *,
    amp: float = 0.45,
    sr_hz: int = 16000,
) -> np.ndarray:
    n = int(dur_ms * sr_hz // 1000)
    t_s = np.arange(n, dtype=np.float64) / float(sr_hz)
    return (amp * np.sin(2.0 * math.pi * freq_hz * t_s)).astype(np.float32)


def test_r3_a3_corneal_psf_male_love_spot_and_superposition() -> None:
    """Test 1: Angular-invariant corneal PSF, male love spot geometry, & Kirschfeld R1-R6 superposition."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Exact resolution-invariant corneal PSF FWHM on panoramic_240 (5.2 deg eq, 3.9 deg acute)
    vp = CompoundEyeVisionPort(
        device=dev,
        cfg=VisionConfig(vision_arena="panoramic_240", fov_deg=240.0, enable_male_love_spot=True),
        seed=42,
    )
    hfov_deg, vfov_deg = vp._arena_fov_deg()
    assert hfov_deg == pytest.approx(240.0, abs=1e-3)
    assert vfov_deg == pytest.approx(156.5, abs=1e-3)

    for h, w in ((48, 96), (128, 256)):
        kx_eq, ky_eq, kx_ac, ky_ac = vp._get_psf_kernels(h, w)
        fwhm_x_eq = _measured_1d_fwhm_deg(kx_eq, hfov_deg / float(w))
        fwhm_y_eq = _measured_1d_fwhm_deg(ky_eq, vfov_deg / float(h))
        fwhm_x_ac = _measured_1d_fwhm_deg(kx_ac, hfov_deg / float(w))
        fwhm_y_ac = _measured_1d_fwhm_deg(ky_ac, vfov_deg / float(h))
        assert 4.7 <= fwhm_x_eq <= 5.7, f"Equatorial horizontal PSF at {(h, w)} out of range: {fwhm_x_eq:.2f} deg"
        assert 4.7 <= fwhm_y_eq <= 5.7, f"Equatorial vertical PSF at {(h, w)} out of range: {fwhm_y_eq:.2f} deg"
        assert 3.5 <= fwhm_x_ac <= 4.3, f"Love-spot horizontal PSF at {(h, w)} out of range: {fwhm_x_ac:.2f} deg"
        assert 3.5 <= fwhm_y_ac <= 4.3, f"Love-spot vertical PSF at {(h, w)} out of range: {fwhm_y_ac:.2f} deg"

    # 2. Male dorsal-frontal love spot: compressed spacing <= 3.6 deg, 0 folded columns, ~1.41x facet photon gain
    dp_eq_cfg = float(vp.cfg.delta_phi_deg)
    max_xe = float(np.max(np.abs(_HEX_X_EUC)))
    max_ye = float(np.max(np.abs(_HEX_Y_EUC)))
    x_ang = vp._hex_x_rel_warped * max_xe * dp_eq_cfg
    y_ang = vp._hex_y_rel_warped * max_ye * dp_eq_cfg

    nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
    local_dphi = np.zeros(N_HEX_COLS, dtype=np.float64)
    for i, (u, v) in enumerate(FLYVIS_UV):
        dists = [
            math.hypot(float(x_ang[j] - x_ang[i]), float(y_ang[j] - y_ang[i]))
            for du, dv in nbrs
            if (j := _FLYVIS_UV_LOOKUP.get((u + du, v + dv))) is not None
        ]
        local_dphi[i] = float(np.mean(dists))

    love_mask = (_HEX_X_REL > 0.30) & (_HEX_Y_REL > 0.15)
    eq_mask = (_HEX_X_REL < -0.20) & (np.abs(_HEX_Y_REL) < 0.30)
    dphi_love = float(local_dphi[love_mask].mean())
    dphi_eq = float(local_dphi[eq_mask].mean())
    assert 3.0 <= dphi_love <= 3.6, f"Love-spot spacing must lie in [3.0, 3.6] deg, got {dphi_love:.3f} deg"
    assert 4.4 <= dphi_eq <= 5.0, f"Equatorial spacing must lie in [4.4, 5.0] deg, got {dphi_eq:.3f} deg"
    assert dphi_love < dphi_eq - 0.8

    folded_ang, n_tris = _count_folded_hex_triangles(x_ang, y_ang)
    assert n_tris > 1200 and folded_ang == 0, f"Warped love-spot lattice must have 0 folded triangles, got {folded_ang}"
    # Verify bilateral sampling grids preserve diffeomorphic orientation (Left eye mirrors y_img, Right mirrors both x & y)
    bg_np = vp.base_grid.detach().cpu().numpy()
    folded_l, _ = _count_folded_hex_triangles(bg_np[0, :, 0], -bg_np[0, :, 1])
    folded_r, _ = _count_folded_hex_triangles(-bg_np[1, :, 0], -bg_np[1, :, 1])
    assert folded_l == 0 and folded_r == 0, f"Bilateral sampling grid folded triangles: L={folded_l}, R={folded_r}"

    fpg = vp.facet_photon_gain.detach().cpu().numpy().ravel()
    fdiam = vp.facet_diam_um.detach().cpu().numpy().ravel()
    assert float(fpg.max()) == pytest.approx((19.0 / 16.0) ** 2, abs=0.02)
    assert float(fpg[love_mask].mean()) > 1.25 * float(fpg[eq_mask].mean())
    assert float(fdiam.min()) >= 15.99 and float(fdiam.max()) == pytest.approx(19.0, abs=0.05)

    # 3. Authentic Kirschfeld R1-R6 neural superposition: exact single-column localization + ~1/sqrt(6) shot-noise CV
    c0 = _FLYVIS_UV_LOOKUP[(0, 0)]
    imp_hex = np.zeros((2, N_HEX_COLS), dtype=np.float32)
    imp_hex[:, c0] = 1.0
    vp_sup = CompoundEyeVisionPort(
        device=dev,
        cfg=VisionConfig(enable_superposition=True, enable_microsaccades=False, stochastic_photons=False),
        seed=42,
    )
    vp_nosup = CompoundEyeVisionPort(
        device=dev,
        cfg=VisionConfig(enable_superposition=False, enable_microsaccades=False, stochastic_photons=False),
        seed=42,
    )
    lum_sup, _ = vp_sup._parse_and_sample_vision(imp_hex)
    lum_nosup, _ = vp_nosup._parse_and_sample_vision(imp_hex)
    p_sup = lum_sup[0].mean(dim=-1).detach().cpu().numpy()
    p_nosup = lum_nosup[0].mean(dim=-1).detach().cpu().numpy()
    assert int(np.argmax(p_sup)) == c0 and int(np.argmax(p_nosup)) == c0
    # Neighbor-to-center ratio must match corneal optics without old 0.45x inter-ommatidial cross-blur
    nbr_c0 = [_FLYVIS_UV_LOOKUP[(du, dv)] for du, dv in nbrs]
    ratio_sup = float(p_sup[nbr_c0].mean() / p_sup[c0])
    ratio_nosup = float(p_nosup[nbr_c0].mean() / p_nosup[c0])
    assert abs(ratio_sup - ratio_nosup) < 0.05, (
        f"R1-R6 superposition must not inject inter-ommatidial blur (sup={ratio_sup:.3f} vs nosup={ratio_nosup:.3f})"
    )

    dim_hex = np.full((2, N_HEX_COLS), 0.002, dtype=np.float32)
    vp_st1 = CompoundEyeVisionPort(
        device=dev,
        cfg=VisionConfig(
            enable_superposition=True,
            enable_microsaccades=False,
            enable_male_love_spot=False,
            stochastic_photons=True,
        ),
        seed=123,
    )
    vp_st0 = CompoundEyeVisionPort(
        device=dev,
        cfg=VisionConfig(
            enable_superposition=False,
            enable_microsaccades=False,
            enable_male_love_spot=False,
            stochastic_photons=True,
        ),
        seed=123,
    )
    l1, ch1 = vp_st1._parse_and_sample_vision(dim_hex)
    l0, ch0 = vp_st0._parse_and_sample_vision(dim_hex)
    for _ in range(40):
        vp_st1._step_photoreceptors_1ms(l1, ch1, stochastic=True)
        vp_st0._step_photoreceptors_1ms(l0, ch0, stochastic=True)
    g1 = vp_st1.last_g_trp_r16.detach().cpu().numpy().ravel()
    g0 = vp_st0.last_g_trp_r16.detach().cpu().numpy().ravel()
    cv_sup = float(np.std(g1) / max(float(np.mean(g1)), 1e-9))
    cv_nosup = float(np.std(g0) / max(float(np.mean(g0)), 1e-9))
    assert cv_sup < 0.55 * cv_nosup, (
        f"6-receptor Kirschfeld superposition must reduce shot-noise CV by ~1/sqrt(6) "
        f"(cv_sup={cv_sup:.4f}, cv_nosup={cv_nosup:.4f}, ratio={cv_sup / max(cv_nosup, 1e-9):.3f})"
    )

    # 4. Smoke live step through Cycle A MaleCNSEngine + B=8 MultiBranchDendriticTree
    eng = MaleCNSEngine(preset="lite_6k", device=dev, enable_ou_noise=False, enable_siz_homeostasis=False)
    dend = MultiBranchDendriticTree(eng, dt_ms=1.0, enable_nmda=True)
    assert dend.n_branches == 8
    frame_48 = np.full((48, 96, 3), 140, dtype=np.uint8)
    for _ in range(10):
        vp.step_1ms(eng, vision=frame_48, return_metrics=False)
        eng.step_1ms()
    assert torch.isfinite(eng.v_dend_mV).all() and torch.isfinite(dend.v_branch_mV).all()
    del dend, eng
    _free_cuda()


def test_r3_a3_expanded_lc_aotu_metu_tubu_and_calyx_streams() -> None:
    """Test 2: Expanded MaleCNS LC, AOTU (MeTu1-4 -> TuBu01-10 -> ER*), & calyx live selectivity."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Verify balanced L/R preset retention on BOTH lite_6k AND fast_75k
    required_balanced = (
        "LC6", "LC16", "LC15", "LC18", "LC11", "LC12",
        "LC10a", "LC10b", "LC10c", "LC10d", "LC10e",
        "MeTu1", "MeTu2a", "MeTu2b", "MeTu3a", "MeTu3b", "MeTu3c", "MeTu4",
        "TuBu01", "TuBu02", "TuBu03", "TuBu04", "TuBu05",
        "TuBu06", "TuBu07", "TuBu08", "TuBu09", "TuBu10",
        "ER2", "ER3a", "ER3d", "ER3m", "ER3p", "ER3w", "ER4d", "ER4m", "ER5",
        "aMe12", "aMe26",
    )

    eng_fast = MaleCNSEngine(preset="fast_75k", device=dev, enable_ou_noise=False, enable_siz_homeostasis=False)
    for grp in required_balanced:
        l_i = eng_fast.resolve_indices(grp, side="left")
        r_i = eng_fast.resolve_indices(grp, side="right")
        assert len(l_i) > 0 and len(r_i) > 0, f"fast_75k missing balanced L/R for {grp}: L={len(l_i)}, R={len(r_i)}"

    # Quick live fast_75k verification of LC6/LC16 looming vs receding & LC15 vertical bar
    vp_fast = CompoundEyeVisionPort(device=dev, cfg=VisionConfig(stochastic_photons=False), seed=42)
    bg_fast = np.full((48, 96, 3), 185, dtype=np.uint8)
    f_lc6 = torch.as_tensor(eng_fast.resolve_indices("LC6"), dtype=torch.long, device=dev)
    f_lc16 = torch.as_tensor(eng_fast.resolve_indices("LC16"), dtype=torch.long, device=dev)
    f_lc15 = torch.as_tensor(eng_fast.resolve_indices("LC15"), dtype=torch.long, device=dev)

    def _disk_48(r: int, val: int = 10) -> np.ndarray:
        fr = bg_fast.copy()
        yy, xx = np.ogrid[:48, :96]
        for cx in (26, 70):
            fr[(yy - 24) ** 2 + (xx - cx) ** 2 <= r * r] = val
        return fr

    def _run_fast(frames: list[np.ndarray], settle_fr: np.ndarray, settle_ms: int = 25) -> tuple[torch.Tensor, torch.Tensor]:
        eng_fast.reset_state()
        vp_fast.reset()
        for _ in range(settle_ms):
            vp_fast.step_1ms(eng_fast, vision=settle_fr, return_metrics=False)
            eng_fast.step_1ms()
        ge_acc = torch.zeros(eng_fast.num_neurons, device=dev)
        sp_acc = torch.zeros(eng_fast.num_neurons, device=dev)
        for fr in frames:
            eng_fast._ext_ge.zero_()
            eng_fast._ext_gi.zero_()
            vp_fast.step_1ms(eng_fast, vision=fr, return_metrics=False)
            ge_acc.add_(eng_fast._ext_ge.squeeze(1))
            sp_acc.add_(eng_fast.step_1ms())
        return ge_acc, sp_acc

    ge_fl, sp_fl = _run_fast([_disk_48(2 + t // 2) for t in range(30)], bg_fast)
    ge_fr, _ = _run_fast([_disk_48(16 - t // 2) for t in range(30)], _disk_48(16), settle_ms=30)
    assert float(ge_fl[f_lc6].mean().item()) > 2.5 * float(ge_fr[f_lc6].mean().item())
    assert float(ge_fl[f_lc16].mean().item()) > 2.5 * float(ge_fr[f_lc16].mean().item())
    assert int(sp_fl[f_lc6].sum().item()) > 20

    vbar_48 = []
    for t in range(36):
        fr = bg_fast.copy()
        dx = t // 3
        fr[2:46, 16 + dx : 20 + dx, :] = 10
        fr[2:46, 64 + dx : 68 + dx, :] = 10
        vbar_48.append(fr)
    ge_fvb, sp_fvb = _run_fast(vbar_48, bg_fast)
    assert int(sp_fvb[f_lc15].sum().item()) > 30 and float(ge_fvb[f_lc15].mean().item()) > 5.0

    del vp_fast, eng_fast
    _free_cuda()

    # 2. Full live selectivity battery on lite_6k + B=8 MultiBranchDendriticTree
    eng = MaleCNSEngine(preset="lite_6k", device=dev, enable_ou_noise=False, enable_siz_homeostasis=False)
    dend = MultiBranchDendriticTree(eng, dt_ms=1.0, enable_nmda=True)
    vp = CompoundEyeVisionPort(device=dev, cfg=VisionConfig(stochastic_photons=False), seed=42)

    for grp in required_balanced:
        l_i = eng.resolve_indices(grp, side="left")
        r_i = eng.resolve_indices(grp, side="right")
        assert len(l_i) > 0 and len(r_i) > 0, f"lite_6k missing balanced L/R for {grp}: L={len(l_i)}, R={len(r_i)}"

    pop_names = (
        "LC6", "LC16", "LC15", "LC18", "LC11", "LC12",
        "LC10a", "LC10b", "LC10d", "pC1",
        "MeTu1", "MeTu2a", "MeTu2b", "MeTu3c", "MeTu4",
        "TuBu01", "TuBu06", "TuBu08", "TuBu09", "TuBu10",
        "aMe12", "aMe26",
    )
    idx = {k: torch.as_tensor(eng.resolve_indices(k), dtype=torch.long, device=dev) for k in pop_names}
    bg = np.full((64, 128, 3), 185, dtype=np.uint8)

    def _run_seq(
        frames: list[np.ndarray],
        *,
        settle_frame: np.ndarray | None = None,
        settle_ms: int = 25,
        sky_pol: float | None = None,
        sky_deg: float = 0.0,
        pc1_drive_ns: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eng.reset_state()
        dend.reset_state()
        vp.reset()
        sf = bg if settle_frame is None else settle_frame
        for _ in range(settle_ms):
            if pc1_drive_ns > 0.0:
                eng.add_external_conductance(idx["pC1"], g_exc_nS=pc1_drive_ns)
            vp.step_1ms(eng, vision=sf, sky_pol_angle_rad=sky_pol, sky_pol_degree=sky_deg, return_metrics=False)
            eng.step_1ms()
        ge_tot = torch.zeros(eng.num_neurons, device=dev)
        sp_tot = torch.zeros(eng.num_neurons, device=dev)
        for fr in frames:
            eng._ext_ge.zero_()
            eng._ext_gi.zero_()
            vp.step_1ms(eng, vision=fr, sky_pol_angle_rad=sky_pol, sky_pol_degree=sky_deg, return_metrics=False)
            ge_tot.add_(eng._ext_ge.squeeze(1))
            if pc1_drive_ns > 0.0:
                eng.add_external_conductance(idx["pC1"], g_exc_nS=pc1_drive_ns)
            sp_tot.add_(eng.step_1ms())
        return ge_tot, sp_tot

    def _mean_ge(ge_tot: torch.Tensor, key: str) -> float:
        return float(ge_tot[idx[key]].mean().item())

    def _sum_sp(sp_tot: torch.Tensor, key: str) -> int:
        return int(sp_tot[idx[key]].sum().item())

    def _make_disk_64(r: int, val: int = 10) -> np.ndarray:
        fr = bg.copy()
        yy, xx = np.ogrid[:64, :128]
        for cx in (36, 92):
            fr[(yy - 32) ** 2 + (xx - cx) ** 2 <= r * r] = val
        return fr

    # A) LC6 & LC16: looming >> settled receding
    ge_loom, sp_loom = _run_seq([_make_disk_64(2 + t // 2) for t in range(38)])
    ge_rec, sp_rec = _run_seq([_make_disk_64(20 - t // 2) for t in range(38)], settle_frame=_make_disk_64(20), settle_ms=30)
    assert _mean_ge(ge_loom, "LC6") > 2.5 * _mean_ge(ge_rec, "LC6")
    assert _mean_ge(ge_loom, "LC16") > 2.5 * _mean_ge(ge_rec, "LC16")
    assert _sum_sp(sp_loom, "LC6") >= 25 and _sum_sp(sp_loom, "LC6") > 3 * _sum_sp(sp_rec, "LC6")
    assert _sum_sp(sp_loom, "LC16") >= 3 and _sum_sp(sp_loom, "LC16") > _sum_sp(sp_rec, "LC16")

    # B) LC15 narrow vertical bar >> tiny spot, horizontal bar & wide-field flash; LC18 tiny 2x2 >> wide looming
    vbar_frames, hbar_frames, tiny_frames = [], [], []
    for t in range(42):
        dx = t // 4
        fv = bg.copy()
        fv[6:58, 24 + dx : 28 + dx, :] = 10
        fv[6:58, 80 + dx : 84 + dx, :] = 10
        vbar_frames.append(fv)

        fh = bg.copy()
        yy0 = 24 + dx
        fh[yy0 : yy0 + 4, 14:58, :] = 10
        fh[yy0 : yy0 + 4, 70:114, :] = 10
        hbar_frames.append(fh)

        ft = bg.copy()
        ft[31:33, 28 + dx : 30 + dx, :] = 10
        ft[31:33, 84 + dx : 86 + dx, :] = 10
        tiny_frames.append(ft)

    flash_frames = [np.full((64, 128, 3), 255, dtype=np.uint8) for _ in range(42)]
    ge_vb, sp_vb = _run_seq(vbar_frames)
    ge_hb, sp_hb = _run_seq(hbar_frames)
    ge_tn, sp_tn = _run_seq(tiny_frames)
    ge_fl, sp_fl = _run_seq(flash_frames)

    assert _sum_sp(sp_vb, "LC15") > 25, f"LC15 must spike strongly to narrow vertical bar, got {_sum_sp(sp_vb, 'LC15')}"
    assert _sum_sp(sp_tn, "LC15") == 0 and _sum_sp(sp_hb, "LC15") == 0 and _sum_sp(sp_fl, "LC15") == 0
    assert _mean_ge(ge_vb, "LC15") > 10.0 * max(_mean_ge(ge_tn, "LC15"), 1e-3)
    assert _mean_ge(ge_vb, "LC15") > 10.0 * max(_mean_ge(ge_hb, "LC15"), 1e-3)
    assert _mean_ge(ge_vb, "LC15") > 10.0 * max(_mean_ge(ge_fl, "LC15"), 1e-3)

    ge_lc18_tiny = _mean_ge(ge_tn, "LC18")
    ge_lc18_loom = _mean_ge(ge_loom, "LC18")
    ge_lc11_tiny = _mean_ge(ge_tn, "LC11")
    ge_lc11_loom = _mean_ge(ge_loom, "LC11")
    assert _sum_sp(sp_tn, "LC18") > 20 and _sum_sp(sp_tn, "LC18") > 5 * max(_sum_sp(sp_loom, "LC18"), 1)
    assert ge_lc18_tiny > 1.5 * ge_lc18_loom, f"LC18 must prefer tiny 2x2 spot over looming ({ge_lc18_tiny:.2f} vs {ge_lc18_loom:.2f})"
    assert (ge_lc18_tiny / max(ge_lc18_loom, 1e-3)) > 3.0 * (ge_lc11_tiny / max(ge_lc11_loom, 1e-3))

    # C) LC12 contrast-polarity-invariant bright AND dark moving object
    bg_mid = np.full((64, 128, 3), 80, dtype=np.uint8)
    dark_obj, bright_obj = [], []
    for t in range(40):
        dx = t // 2
        fd, fb = bg_mid.copy(), bg_mid.copy()
        fd[28:36, 26 + dx : 32 + dx, :] = 5
        fd[28:36, 82 + dx : 88 + dx, :] = 5
        fb[28:36, 26 + dx : 32 + dx, :] = 255
        fb[28:36, 82 + dx : 88 + dx, :] = 255
        dark_obj.append(fd)
        bright_obj.append(fb)
    ge_dk, sp_dk = _run_seq(dark_obj, settle_frame=bg_mid)
    ge_br, sp_br = _run_seq(bright_obj, settle_frame=bg_mid)
    assert _sum_sp(sp_dk, "LC12") > 20 and _sum_sp(sp_br, "LC12") >= 5
    assert _mean_ge(ge_dk, "LC12") > 5.0 * max(_mean_ge(ge_fl, "LC12"), 1e-3)
    assert _mean_ge(ge_br, "LC12") > 5.0 * max(_mean_ge(ge_fl, "LC12"), 1e-3)

    # D) LC10a live internal pC1 arousal gain (leaving LC10b & LC10d invariant!)
    ge_base, sp_base = _run_seq(dark_obj, settle_frame=bg_mid, settle_ms=40, pc1_drive_ns=0.0)
    ge_arou, sp_arou = _run_seq(dark_obj, settle_frame=bg_mid, settle_ms=40, pc1_drive_ns=8.0)
    assert _sum_sp(sp_arou, "pC1") > 100
    assert _mean_ge(ge_arou, "LC10a") > 1.35 * _mean_ge(ge_base, "LC10a")
    assert _sum_sp(sp_arou, "LC10a") > _sum_sp(sp_base, "LC10a")
    ratio_10b = _mean_ge(ge_arou, "LC10b") / max(_mean_ge(ge_base, "LC10b"), 1e-6)
    ratio_10d = _mean_ge(ge_arou, "LC10d") / max(_mean_ge(ge_base, "LC10d"), 1e-6)
    assert 0.95 <= ratio_10b <= 1.05, f"LC10b must be pC1-arousal invariant, ratio={ratio_10b:.3f}"
    assert 0.95 <= ratio_10d <= 1.05, f"LC10d must be pC1-arousal invariant, ratio={ratio_10d:.3f}"

    # E) Segregated MeTu1-4 -> TuBu01-10 DRA polarization vs zero-DRA pathways
    sky_u = np.full((32, 64, 4), 0.35, dtype=np.float32)
    ge_p0, sp_p0 = _run_seq([sky_u] * 35, settle_frame=np.zeros_like(sky_u), settle_ms=5, sky_pol=0.0, sky_deg=0.85)
    ge_p90, sp_p90 = _run_seq(
        [sky_u] * 35, settle_frame=np.zeros_like(sky_u), settle_ms=5, sky_pol=0.5 * math.pi, sky_deg=0.85
    )
    d_metu2a = float((ge_p0[idx["MeTu2a"]] - ge_p90[idx["MeTu2a"]]).abs().mean().item())
    d_metu2b = float((ge_p0[idx["MeTu2b"]] - ge_p90[idx["MeTu2b"]]).abs().mean().item())
    d_metu1 = float((ge_p0[idx["MeTu1"]] - ge_p90[idx["MeTu1"]]).abs().mean().item())
    d_metu3c = float((ge_p0[idx["MeTu3c"]] - ge_p90[idx["MeTu3c"]]).abs().mean().item())
    d_metu4 = float((ge_p0[idx["MeTu4"]] - ge_p90[idx["MeTu4"]]).abs().mean().item())
    assert d_metu2a > 25.0 and d_metu2b > 25.0
    assert d_metu1 < 0.05 * d_metu2a and d_metu3c < 0.05 * d_metu2a and d_metu4 < 0.05 * d_metu2a
    assert _sum_sp(sp_p0, "MeTu2a") > 20 and _sum_sp(sp_p0, "MeTu2a") > 3 * max(_sum_sp(sp_p90, "MeTu2a"), 1)
    # Downstream TuBu01 & TuBu06 receive pure synaptic MaleCNS drive from MeTu2a/2b (0 direct ext_ge!)
    assert _mean_ge(ge_p0, "TuBu01") == 0.0 and _mean_ge(ge_p0, "TuBu06") == 0.0
    assert _sum_sp(sp_p0, "TuBu01") >= 5 and _sum_sp(sp_p0, "TuBu01") > _sum_sp(sp_p90, "TuBu01")
    assert _sum_sp(sp_p0, "TuBu06") >= 8 and _sum_sp(sp_p0, "TuBu06") > _sum_sp(sp_p90, "TuBu06")

    # F) UV vs Green chromatic shift on MeTu3c (-> TuBu09) & visual calyx aMe12 (UV) / aMe26 (Green)
    uv_sky = np.zeros((32, 64, 4), dtype=np.float32)
    uv_sky[:, :, 3] = 0.85
    gr_sky = np.zeros((32, 64, 4), dtype=np.float32)
    gr_sky[:, :, 1] = 0.85
    ge_uv, sp_uv = _run_seq([uv_sky] * 40, settle_frame=np.zeros_like(uv_sky), settle_ms=10)
    ge_gr, sp_gr = _run_seq([gr_sky] * 40, settle_frame=np.zeros_like(uv_sky), settle_ms=10)

    assert _mean_ge(ge_uv, "MeTu3c") > 10.0 * max(_mean_ge(ge_gr, "MeTu3c"), 1e-2)
    assert _sum_sp(sp_uv, "MeTu3c") > 40 and _sum_sp(sp_gr, "MeTu3c") == 0
    assert _sum_sp(sp_uv, "TuBu09") > _sum_sp(sp_gr, "TuBu09")

    assert _mean_ge(ge_uv, "aMe12") > 10.0 * max(_mean_ge(ge_gr, "aMe12"), 1e-2)
    assert _mean_ge(ge_gr, "aMe26") > 10.0 * max(_mean_ge(ge_uv, "aMe26"), 1e-2)
    assert _sum_sp(sp_uv, "aMe12") >= 20 and _sum_sp(sp_gr, "aMe12") == 0
    assert _sum_sp(sp_gr, "aMe26") >= 20 and _sum_sp(sp_uv, "aMe26") == 0

    del dend, eng
    _free_cuda()


def test_r3_a3_courtship_song_35ms_ipi_bandpass() -> None:
    """Test 3: Live 35 ms courtship song IPI bandpass through HopfStereoAristaPort & MaleCNS auditory circuit."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    stims = {
        "15ms": _make_pulse_song(500, 15.0),
        "35ms": _make_pulse_song(500, 35.0),
        "75ms": _make_pulse_song(500, 75.0),
        "sine160": _make_sine_song(500, 160.0),
    }

    for preset in ("lite_6k", "fast_75k"):
        eng = MaleCNSEngine(preset=preset, device=dev, enable_ou_noise=False, enable_siz_homeostasis=False)
        dend = MultiBranchDendriticTree(eng, dt_ms=1.0, enable_nmda=True) if preset == "lite_6k" else None
        aud = HopfStereoAristaPort(seed=42)
        aud.cfg.enable_thermal_noise = False
        aud._ensure_engine_bindings(eng)

        # Verify anatomical JO-B sine vs pulse binding on both sides
        assert len(aud._bindings["jo_b_spush_l"]) + len(aud._bindings["jo_b_spull_l"]) >= 10
        assert len(aud._bindings["jo_b_ppush_l"]) + len(aud._bindings["jo_b_ppull_l"]) >= 25
        assert len(aud._bindings["jo_b_spush_r"]) + len(aud._bindings["jo_b_spull_r"]) >= 2
        assert len(aud._bindings["jo_b_ppush_r"]) + len(aud._bindings["jo_b_ppull_r"]) >= 10

        apn1 = torch.as_tensor(
            np.unique(np.concatenate([eng.resolve_indices(q) for q in ("CB1078", "CB1542", "SAD051_a", "SAD051_b", "SAD052", "SAD057")])),
            dtype=torch.long,
            device=dev,
        )
        alnm = torch.as_tensor(
            np.unique(np.concatenate([eng.resolve_indices(q) for q in ("WED187", "WED188", "WED189", "WED190", "WED191")])),
            dtype=torch.long,
            device=dev,
        )
        dng29 = torch.as_tensor(eng.resolve_indices("DNg29"), dtype=torch.long, device=dev)
        aipc = torch.as_tensor(
            np.unique(np.concatenate([eng.resolve_indices(q) for q in ("AVLP720m", "AVLP721m", "AVLP722m")])),
            dtype=torch.long,
            device=dev,
        )
        vpn1 = torch.as_tensor(
            np.unique(np.concatenate([eng.resolve_indices(q) for q in ("AVLP761m", "AVLP762m", "AVLP763m")])),
            dtype=torch.long,
            device=dev,
        )
        pc1 = torch.as_tensor(eng.resolve_indices("pC1"), dtype=torch.long, device=dev)
        assert apn1.numel() >= 36 and alnm.numel() >= 6 and aipc.numel() >= 8 and vpn1.numel() >= 10 and pc1.numel() >= 100

        res: dict[str, dict[str, float]] = {}
        for name, wav in stims.items():
            eng.reset_state()
            if dend is not None:
                dend.reset_state()
            aud.reset()
            ipi_sum = gs_sum = gp_sum = 0.0
            sp_tot = torch.zeros(eng.num_neurons, device=dev)
            gach_tot = torch.zeros(eng.num_neurons, device=dev)
            for ms in range(500):
                inf = aud.step_1ms(eng, audio=wav[ms * 16 : (ms + 1) * 16])
                ipi_sum += 0.5 * (inf["ipi_resonance_lr"][0] + inf["ipi_resonance_lr"][1])
                gs_sum += 0.5 * (inf["g_exc_jo_b_sine_lr_nS"][0] + inf["g_exc_jo_b_sine_lr_nS"][1])
                gp_sum += 0.5 * (inf["g_exc_jo_b_pulse_lr_nS"][0] + inf["g_exc_jo_b_pulse_lr_nS"][1])
                sp_tot.add_(eng.step_1ms())
                gach_tot.add_(eng.g_ach.squeeze(1))
            res[name] = {
                "ipi": ipi_sum,
                "g_sine": gs_sum,
                "g_pulse": gp_sum,
                "sp_apn1": float(sp_tot[apn1].sum().item()),
                "sp_alnm": float(sp_tot[alnm].sum().item()),
                "sp_dng29": float(sp_tot[dng29].sum().item()),
                "gach_aipc": float(gach_tot[aipc].mean().item()),
                "gach_vpn1": float(gach_tot[vpn1].mean().item()),
            }

        # 1. Front-end HopfStereoAristaPort 35 ms IPI bandpass & sine/pulse demixing
        assert res["35ms"]["ipi"] > 3.0 * res["15ms"]["ipi"]
        assert res["35ms"]["ipi"] > 3.0 * res["75ms"]["ipi"]
        assert res["35ms"]["ipi"] > 4.0 * res["sine160"]["ipi"]
        assert res["sine160"]["g_sine"] > 2.5 * res["sine160"]["g_pulse"]
        assert res["35ms"]["g_pulse"] > 3.0 * res["15ms"]["g_pulse"]
        assert res["35ms"]["g_pulse"] > 3.0 * res["75ms"]["g_pulse"]
        assert res["35ms"]["g_pulse"] > 3.0 * res["sine160"]["g_pulse"]

        # 2. Native MaleCNS JO-B -> aPN1 -> downstream central auditory spiking & courtship relay selectivity
        assert res["35ms"]["sp_apn1"] > 100.0, f"{preset} aPN1 starved: {res['35ms']['sp_apn1']}"
        assert res["35ms"]["sp_apn1"] > 2.0 * res["15ms"]["sp_apn1"]
        assert res["35ms"]["sp_apn1"] > 2.0 * res["75ms"]["sp_apn1"]
        assert res["35ms"]["sp_apn1"] > 2.0 * res["sine160"]["sp_apn1"]

        assert res["35ms"]["sp_alnm"] >= 30.0
        assert res["35ms"]["sp_alnm"] > 1.5 * res["15ms"]["sp_alnm"]
        assert res["35ms"]["sp_alnm"] > 1.5 * res["75ms"]["sp_alnm"]
        assert res["35ms"]["sp_alnm"] > 1.5 * res["sine160"]["sp_alnm"]

        assert res["35ms"]["sp_dng29"] >= 10.0
        assert res["35ms"]["sp_dng29"] > 1.5 * res["15ms"]["sp_dng29"]
        assert res["35ms"]["sp_dng29"] > 1.5 * res["75ms"]["sp_dng29"]

        assert res["35ms"]["gach_aipc"] > 1.8 * res["15ms"]["gach_aipc"]
        assert res["35ms"]["gach_aipc"] > 1.8 * res["75ms"]["gach_aipc"]
        assert res["35ms"]["gach_aipc"] > 1.8 * res["sine160"]["gach_aipc"]

        assert res["35ms"]["gach_vpn1"] > 1.5 * res["15ms"]["gach_vpn1"]
        assert res["35ms"]["gach_vpn1"] > 1.5 * res["75ms"]["gach_vpn1"]
        assert res["35ms"]["gach_vpn1"] > 1.5 * res["sine160"]["gach_vpn1"]

        del dend, eng
        _free_cuda()


def test_r3_a3_turbulent_plume_bilateral_delay_wetbulb_and_npz_roundtrip(tmp_path: Path) -> None:
    """Test 4: Demir (2020) plumes, 1-3 ms cross-wind lag, Stull (2011) wet-bulb cooling, & 0.0-drift .npz."""
    # Use CPU lite_6k + B=8 dendrites for fast 10,000 ms turbulent statistics + live thermo/olfactory spiking
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    dend = MultiBranchDendriticTree(eng, dt_ms=1.0, enable_nmda=True)

    # 1. Demir (2020) turbulent filamentous odor plume statistics (10,000 ms)
    wp_plume = WorldAndNaturalRLPort(
        cfg=WorldRLConfig(enable_turbulent_plume=True, plume_intermittency=0.35, ambient_world_noise=False),
        seed=42,
    )
    envs = np.zeros(10_000, dtype=np.float64)
    in_whiff = np.zeros(10_000, dtype=bool)
    for t in range(10_000):
        inf = wp_plume.step_1ms(eng, odor={"ethyl_acetate": 1.0})
        envs[t] = inf["plume_envelope"]
        in_whiff[t] = wp_plume._plume_in_whiff
    assert np.isfinite(envs).all()
    duty = float(in_whiff.mean())
    assert 0.20 <= duty <= 0.55, f"Empirical whiff duty cycle out of [0.20, 0.55]: {duty:.3f}"
    assert float(envs.std()) > 0.8 * float(envs.mean()), "Filament envelope must exhibit heavy-tailed intermittency"
    n_transitions = int(np.sum(np.diff(in_whiff.astype(np.int8)) != 0))
    assert n_transitions >= 20, f"Plume must alternate across many whiffs and blanks, got {n_transitions} transitions"

    # Inline "plume" dict on default WorldRLConfig (enable_turbulent_plume=False) + gradient_lr + live ORN spikes
    wp_inline = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)
    dm1 = GLOM_TO_IDX["DM1"]
    orn_idx = eng.resolve_indices("ORN")
    eng.reset_state()
    dend.reset_state()
    env_in = np.zeros(400, dtype=np.float64)
    g_dm1_l = 0.0
    g_dm1_r = 0.0
    sp_orn = 0
    for t in range(400):
        inf = wp_inline.step_1ms(
            eng, odor={"plume": {"ethyl_acetate": 0.20}, "intermittency": 0.35, "gradient_lr": 0.30}
        )
        env_in[t] = inf["plume_envelope"]
        g_dm1_l += float(wp_inline.last_orn_g_lr[0, dm1])
        g_dm1_r += float(wp_inline.last_orn_g_lr[1, dm1])
        sp_orn += int(eng.step_1ms()[orn_idx].sum().item())
    assert 0.05 < float((env_in > 0.05).mean()) < 0.95 and float(env_in.std()) > 0.1
    assert g_dm1_l > 1.12 * g_dm1_r, f"Positive gradient_lr must drive Left > Right DM1 ({g_dm1_l:.2f} vs {g_dm1_r:.2f})"
    assert sp_orn > 50, f"Inline turbulent plume must drive live ORN spikes, got {sp_orn}"

    # 2. Cross-wind 1-3 ms bilateral inter-antennal delay (±2 ms at ±0.15 m/s) + explicit stereo bypass
    wp_lag = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)
    for wy, expected_delay, expected_lag in ((-0.15, +2.0, +2), (+0.15, -2.0, -2)):
        wp_lag.reset()
        gl = np.zeros(60, dtype=np.float64)
        gr = np.zeros(60, dtype=np.float64)
        d_rep = 0.0
        for t in range(60):
            od = {"DM1": 1.5} if (15 <= t < 25) else None
            inf = wp_lag.step_1ms(eng, odor=od, wind_vec=(0.0, wy, 0.0))
            d_rep = inf["bilateral_odor_delay_ms"]
            gl[t] = wp_lag.last_orn_g_lr[0, dm1]
            gr[t] = wp_lag.last_orn_g_lr[1, dm1]
        assert d_rep == pytest.approx(expected_delay, abs=0.15)
        lags = np.arange(-8, 9)
        corrs = [float(np.corrcoef(gl[8:52], gr[8 + lag : 52 + lag])[0, 1]) for lag in lags]
        best_idx = int(np.argmax(corrs))
        assert int(lags[best_idx]) == expected_lag and corrs[best_idx] > 0.99

    wp_lag.reset()
    inf_stereo = wp_lag.step_1ms(
        eng, odor={"left": {"DM1": 1.5}, "right": {"DM1": 1.5}}, wind_vec=(0.0, -0.15, 0.0)
    )
    assert inf_stereo["bilateral_odor_delay_ms"] == 0.0
    assert wp_lag.last_orn_g_lr[0, dm1] == pytest.approx(wp_lag.last_orn_g_lr[1, dm1], abs=1e-12)

    # 3. Stull (2011) psychrometric wet-bulb evaporative cooling + live TRN_VP1m / VP3a / VP2 spiking
    wp_th = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)
    for rh_val, target_twb in ((0.95, 22.38), (0.55, 17.00), (0.15, 10.00)):
        wp_th.reset()
        inf_s = wp_th.step_1ms(eng, temperature_c=23.0, humidity_rel=rh_val)
        assert inf_s["wet_bulb_temp_c"] == pytest.approx(target_twb, abs=0.10)

    wp_th.reset()
    eng.reset_state()
    dend.reset_state()
    vp1m_i = eng.resolve_indices("TRN_VP1m")
    vp2_i = eng.resolve_indices("TRN_VP2")
    vp3a_i = eng.resolve_indices("TRN_VP3a")
    assert len(vp1m_i) >= 8 and len(vp2_i) >= 5 and len(vp3a_i) >= 4

    base_th = {}
    for _ in range(120):
        base_th = wp_th.step_1ms(eng, temperature_c=23.0, humidity_rel=0.90, wind_vec=(0.0, 0.0, 0.0))
        eng.step_1ms()

    g1m_max = g3a_max = 0.0
    g2_min = 999.0
    sp_1m = sp_3a = sp_2 = 0
    for _ in range(150):
        cur = wp_th.step_1ms(eng, temperature_c=23.0, humidity_rel=0.15, wind_vec=(0.4, 0.0, 0.0))
        sp = eng.step_1ms()
        g1m_max = max(g1m_max, cur["g_vp1m_evap_nS"])
        g3a_max = max(g3a_max, cur["g_vp3_cold_nS"])
        g2_min = min(g2_min, cur["g_vp2_warm_nS"])
        sp_1m += int(sp[vp1m_i].sum().item())
        sp_3a += int(sp[vp3a_i].sum().item())
        sp_2 += int(sp[vp2_i].sum().item())

    assert g1m_max > 3.0 * base_th["g_vp1m_evap_nS"]
    assert g3a_max > 2.5 * base_th["g_vp3_cold_nS"]
    assert g2_min < 0.25 * base_th["g_vp2_warm_nS"]
    assert sp_1m > 50 and sp_3a > 30 and sp_2 < sp_3a, (
        f"Constant-T_db dry gust must excite VP1m ({sp_1m}) & VP3a ({sp_3a}) while suppressing VP2 ({sp_2})"
    )

    # Higher VPD at constant RH=0.40 (30 C vs 16 C) drives HRN_VP4 stronger
    wp_th.reset()
    r_warm = wp_th.step_1ms(eng, temperature_c=30.0, humidity_rel=0.40)
    wp_th.reset()
    r_cool = wp_th.step_1ms(eng, temperature_c=16.0, humidity_rel=0.40)
    assert r_warm["vpd_kPa"] > 2.0 * r_cool["vpd_kPa"]
    assert r_warm["g_vp4_dry_nS"] > 1.35 * r_cool["g_vp4_dry_nS"]

    # 4. Exact 0.0-drift pickle-free .npz round-trip across ALL 4 input ports!
    vp_a = CompoundEyeVisionPort(
        device="cpu", cfg=VisionConfig(stochastic_photons=True, enable_male_love_spot=True), seed=77
    )
    oc_a = DorsalOcelliPort()
    aud_a = HopfStereoAristaPort(seed=77)
    wp_a = WorldAndNaturalRLPort(
        cfg=WorldRLConfig(enable_turbulent_plume=True, ambient_world_noise=True), seed=77
    )
    eng.reset_state()
    dend.reset_state()

    wav_rt = _make_pulse_song(100, 35.0)
    for t in range(40):
        img = np.full((32, 64, 4), 0.25, dtype=np.float32)
        img[10:20, 10 + t // 2 : 16 + t // 2, 3] = 0.85
        vp_a.step_1ms(eng, vision=img, sky_pol_angle_rad=0.35, sky_pol_degree=0.75)
        oc_a.step_1ms(eng, vision=img, body_pose={"head_angles_rad": (0.0, 0.2, 0.15)})
        aud_a.step_1ms(eng, audio=wav_rt[t * 16 : (t + 1) * 16], wind_vec=(0.1, -0.15, 0.0))
        wp_a.step_1ms(
            eng,
            odor={"ethyl_acetate": 1.0},
            temperature_c=23.0 + 0.01 * t,
            humidity_rel=0.80 - 0.01 * t,
            wind_vec=(0.2, -0.15, 0.0),
            sugar=0.5,
        )
        eng.step_1ms()

    # Save all 4 ports to .npz and reload with allow_pickle=False
    paths = {
        "vp": tmp_path / "vision_port.npz",
        "oc": tmp_path / "ocelli_port.npz",
        "aud": tmp_path / "audition_port.npz",
        "wp": tmp_path / "world_port.npz",
    }
    np.savez(paths["vp"], **vp_a.state_dict_numpy())
    np.savez(paths["oc"], **oc_a.state_dict_numpy())
    np.savez(paths["aud"], **aud_a.state_dict_numpy())
    np.savez(paths["wp"], **wp_a.state_dict_numpy())

    vp_b = CompoundEyeVisionPort(
        device="cpu", cfg=VisionConfig(stochastic_photons=True, enable_male_love_spot=True), seed=999
    )
    oc_b = DorsalOcelliPort()
    aud_b = HopfStereoAristaPort(seed=999)
    wp_b = WorldAndNaturalRLPort(
        cfg=WorldRLConfig(enable_turbulent_plume=True, ambient_world_noise=True), seed=999
    )
    with np.load(paths["vp"], allow_pickle=False) as z:
        vp_b.load_state_dict_numpy({k: z[k] for k in z.files})
    with np.load(paths["oc"], allow_pickle=False) as z:
        oc_b.load_state_dict_numpy({k: z[k] for k in z.files})
    with np.load(paths["aud"], allow_pickle=False) as z:
        aud_b.load_state_dict_numpy({k: z[k] for k in z.files})
    with np.load(paths["wp"], allow_pickle=False) as z:
        wp_b.load_state_dict_numpy({k: z[k] for k in z.files})

    # Advance both originals & restored clones on bit-identical engine states for 25 ms -> exact 0.0 drift!
    eng_b = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    dend_b = MultiBranchDendriticTree(eng_b, dt_ms=1.0, enable_nmda=True)
    eng_b.load_state_dict(eng.state_dict())
    dend_b.load_state_dict(dend.state_dict())
    for t in range(40, 65):
        img = np.full((32, 64, 4), 0.30, dtype=np.float32)
        img[12:22, 12 + (t - 40) // 2 : 18 + (t - 40) // 2, 1] = 0.90
        m_vp_a = vp_a.step_1ms(eng, vision=img, sky_pol_angle_rad=0.6, sky_pol_degree=0.75)
        m_vp_b = vp_b.step_1ms(eng_b, vision=img, sky_pol_angle_rad=0.6, sky_pol_degree=0.75)
        m_oc_a = oc_a.step_1ms(eng, vision=img, body_pose={"head_angles_rad": (0.0, -0.1, 0.25)})
        m_oc_b = oc_b.step_1ms(eng_b, vision=img, body_pose={"head_angles_rad": (0.0, -0.1, 0.25)})
        m_aud_a = aud_a.step_1ms(eng, audio=wav_rt[t * 16 : (t + 1) * 16], wind_vec=(0.15, -0.15, 0.0))
        m_aud_b = aud_b.step_1ms(eng_b, audio=wav_rt[t * 16 : (t + 1) * 16], wind_vec=(0.15, -0.15, 0.0))
        m_wp_a = wp_a.step_1ms(
            eng,
            odor={"ethyl_acetate": 1.0},
            temperature_c=23.4,
            humidity_rel=0.35,
            wind_vec=(0.25, -0.15, 0.0),
            sugar=0.4,
        )
        m_wp_b = wp_b.step_1ms(
            eng_b,
            odor={"ethyl_acetate": 1.0},
            temperature_c=23.4,
            humidity_rel=0.35,
            wind_vec=(0.25, -0.15, 0.0),
            sugar=0.4,
        )
        eng.step_1ms()
        eng_b.step_1ms()
        assert m_vp_a["mean_g_exc_nS"] == m_vp_b["mean_g_exc_nS"]
        assert m_vp_a["mean_v_photo_mv"] == m_vp_b["mean_v_photo_mv"]
        assert m_oc_a["mean_g_exc_nS"] == m_oc_b["mean_g_exc_nS"]
        assert m_aud_a["arista_l_nm"] == m_aud_b["arista_l_nm"]
        assert m_aud_a["ipi_resonance_lr"] == m_aud_b["ipi_resonance_lr"]
        assert m_aud_a["g_exc_jo_b_pulse_lr_nS"] == m_aud_b["g_exc_jo_b_pulse_lr_nS"]
        assert m_wp_a["plume_envelope"] == m_wp_b["plume_envelope"]
        assert m_wp_a["orn_g_left_mean_nS"] == m_wp_b["orn_g_left_mean_nS"]
        assert m_wp_a["g_vp1m_evap_nS"] == m_wp_b["g_vp1m_evap_nS"]

    for port_name, pa, pb in (
        ("vision", vp_a, vp_b),
        ("ocelli", oc_a, oc_b),
        ("audition", aud_a, aud_b),
        ("world", wp_a, wp_b),
    ):
        sa, sb = pa.state_dict_numpy(), pb.state_dict_numpy()
        assert set(sa.keys()) == set(sb.keys())
        for k in sa:
            max_diff = float(np.max(np.abs(sa[k].astype(np.float64) - sb[k].astype(np.float64)))) if sa[k].size else 0.0
            assert max_diff == 0.0, f"{port_name} state key {k!r} drifted after .npz round-trip: {max_diff}"

    del dend, dend_b, eng, eng_b
    _free_cuda()
