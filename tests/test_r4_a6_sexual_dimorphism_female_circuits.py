"""Unit and live-circuit tests for sexual dimorphism and female neural circuits.

Covers:
  1. Female optic lobe dimorphism: `FlyNet(preset="lite_6k", sex="female")` disables the male
     dorsal-frontal love spot (`enable_male_love_spot == False`), uses uniform equatorial optics
     (`~4.6 deg`) vs male `~3.2 deg` acute spot, and eliminates `LC10a` male courtship-chase boost.
  2. Inverted `cVA` valence (`Or67d/DA1 -> aSP-g` elevates `female_receptivity_state` without male
     aggression) & `35 ms` pulse song -> `vpoDN` opening (`social_mode == "receptive_vpo"`), off-band
     IPI failure to open VPO, and strict silencing (`0.0`) of male song premotor (`pIP10`,
     `song_pulse_drive`, `song_sine_drive`).
  3. Sex Peptide post-mating switch (`fly.deliver_sex_peptide()`): virgin receptive -> mated rejection
     (`rejection_drive > 0.7`, `vpo_open_drive < 0.1`, `DNp13` firing, `social_mode == "rejection"`).
  4. Oviposition site selection (`oviIN -| oviDN`: virgin `oviposition_drive == 0.0`, mated on soft
     sweet substrate activates `oviposition_drive` & `oviDN` with `eggs_laid >= 1`, aversive bitter
     substrate activates `oviIN` and vetoes oviposition) & female-female aggression (`pC1d/e <-> aIPg`:
     crowding/competition activates persistent `female_aggression_state` & `headbutt_shove_drive`,
     `agg_lunge_drive == 0.0`).
  5. Sex mismatch guard & pickle-free `0.0`-drift `.npz` roundtrip for female `FlyNet`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from flynet import FlyNet
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.inputs.audition import HopfStereoAristaPort
from flynet.inputs.vision import (
    FLYVIS_UV,
    N_HEX_COLS,
    CompoundEyeVisionPort,
    VisionConfig,
    _FLYVIS_UV_LOOKUP,
    _HEX_X_EUC,
    _HEX_X_REL,
    _HEX_Y_EUC,
    _HEX_Y_REL,
)


def _measure_interommatidial_spacing(vp: CompoundEyeVisionPort) -> tuple[float, float]:
    """Return `(dphi_dorsal_frontal_deg, dphi_equatorial_deg)` for a CompoundEyeVisionPort."""
    dp_eq = float(vp.cfg.delta_phi_deg)
    max_xe = float(np.max(np.abs(_HEX_X_EUC)))
    max_ye = float(np.max(np.abs(_HEX_Y_EUC)))
    x_ang = vp._hex_x_rel_warped * max_xe * dp_eq
    y_ang = vp._hex_y_rel_warped * max_ye * dp_eq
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
    return float(local_dphi[love_mask].mean()), float(local_dphi[eq_mask].mean())


def _make_pulse_song(
    dur_ms: int,
    ipi_ms: float,
    *,
    carrier_hz: float = 250.0,
    sigma_ms: float = 2.8,
    amp: float = 1.2,
    sr_hz: int = 16000,
) -> np.ndarray:
    n = int(dur_ms * sr_hz // 1000)
    t_ms = np.arange(n, dtype=np.float64) * (1000.0 / float(sr_hz))
    sig = np.zeros(n, dtype=np.float64)
    k = 0
    while True:
        t0 = 15.0 + k * float(ipi_ms)
        if t0 >= dur_ms:
            break
        dt = t_ms - t0
        sig += amp * np.exp(-0.5 * (dt / sigma_ms) ** 2) * np.sin(2.0 * math.pi * carrier_hz * (dt * 1e-3))
        k += 1
    return sig.astype(np.float32)


@pytest.fixture(scope="module")
def female_fly() -> FlyNet:
    return FlyNet(
        preset="lite_6k",
        sex="female",
        body="dn_direct",
        device="cpu",
        seed=42,
        ou_noise_scale=0.0,
        enable_3d_dendrites=False,
    )


@pytest.fixture(scope="module")
def male_fly() -> FlyNet:
    return FlyNet(
        preset="lite_6k",
        sex="male",
        body="dn_direct",
        device="cpu",
        seed=42,
        ou_noise_scale=0.0,
        enable_3d_dendrites=False,
    )


def _step_social_window(
    fly: FlyNet,
    total_ms: int,
    *,
    live_tail_ms: int = 120,
    sugar: float = 0.0,
    food_hardness: float = 0.20,
    bitter: float = 0.0,
    cva: float = 0.0,
    male_pheromone: float = 0.0,
    female_pheromone: float = 0.0,
    song_ipi_drive: float = 0.0,
    crowding_drive: float = 0.0,
    record_idx: np.ndarray | torch.Tensor | None = None,
) -> tuple[int, float, set[str]]:
    """Advance female/male viscera + peptides over `total_ms` with live full-CNS stepping on the tail."""
    assert fly.viscera is not None and fly.peptides is not None
    n_fast = max(0, int(total_ms) - int(live_tail_ms))
    n_live = int(total_ms) - n_fast
    sub_sweet = float(max(0.0, min(1.0, sugar * max(0.0, 1.0 - food_hardness))))
    sub_avers = float(max(0.0, bitter))
    rec_t = (
        record_idx.to(device=fly.engine.device, dtype=torch.long)
        if isinstance(record_idx, torch.Tensor)
        else (
            torch.as_tensor(record_idx, dtype=torch.long, device=fly.engine.device)
            if record_idx is not None
            else None
        )
    )
    spikes_sum = 0
    max_ovi = 0.0
    modes: set[str] = set()
    for _ in range(n_fast):
        fly.viscera.step_1ms(
            fly.engine,
            sugar_input=sugar,
            bitter_input=bitter,
            food_hardness=food_hardness,
            conspecific_density=(crowding_drive if crowding_drive > 0.0 else None),
            peptides=fly.peptides,
            return_metrics=False,
            sync_interval_ms=25,
        )
        fly.peptides.step_1ms(
            fly.engine,
            male_pheromone=male_pheromone,
            female_pheromone=female_pheromone,
            cva_pheromone=cva,
            mating_drive=fly.viscera.mating_drive,
            mating_refractory=fly.viscera.mating_refractory,
            song_ipi_drive=song_ipi_drive,
            sex_peptide_level=fly.viscera.sex_peptide_level,
            egg_load=fly.viscera.egg_load,
            substrate_soft_sweet=sub_sweet,
            substrate_aversive=sub_avers,
            crowding_drive=crowding_drive,
            ovi_cooldown_ms=fly.viscera.oviposition_refractory_ms,
            viscera=fly.viscera,
            return_metrics=False,
        )
        fly.engine._ext_ge.zero_()
        fly.engine._ext_gi.zero_()
        max_ovi = max(max_ovi, fly.peptides.oviposition_drive)
        modes.add(fly.peptides.social_mode)
    for _ in range(n_live):
        sp = fly._step_core_1ms(
            sugar_input=sugar,
            food_hardness=food_hardness,
            bitter_input=bitter,
            cva_pheromone=cva,
            male_pheromone=male_pheromone,
            female_pheromone=female_pheromone,
            song_ipi_drive=song_ipi_drive,
            crowding_drive=crowding_drive,
        )
        if rec_t is not None and rec_t.numel() > 0:
            spikes_sum += int(sp.index_select(0, rec_t).sum().item())
        max_ovi = max(max_ovi, fly.peptides.oviposition_drive)
        modes.add(fly.peptides.social_mode)
    return spikes_sum, max_ovi, modes


# ---------------------------------------------------------------------------
# 1. Female Optic Lobe Dimorphism & Zero LC10a Courtship-Chase Boost
# ---------------------------------------------------------------------------
def test_female_optic_lobe_dimorphism_and_zero_lc10a_courtship_boost(
    female_fly: FlyNet,
    male_fly: FlyNet,
) -> None:
    assert female_fly.sex == "female"
    assert male_fly.sex == "male"
    assert female_fly.vision_port.cfg.enable_male_love_spot is False
    # v1.5.1: Authentic adult D. melanogaster lacks the Musca/Calliphora dorsal-frontal love spot in BOTH sexes
    assert male_fly.vision_port.cfg.enable_male_love_spot is False

    # Uniform equatorial ~4.6 deg optics in both female and male D. melanogaster
    fem_df, fem_eq = _measure_interommatidial_spacing(female_fly.vision_port)
    male_df, male_eq = _measure_interommatidial_spacing(male_fly.vision_port)
    assert fem_df == pytest.approx(4.6, abs=0.25)
    assert fem_eq == pytest.approx(4.6, abs=0.25)
    assert abs(fem_df - fem_eq) < 0.05
    assert male_df == pytest.approx(4.6, abs=0.25)
    assert male_eq == pytest.approx(4.6, abs=0.25)
    assert float(female_fly.vision_port.love_spot_weight.max().item()) == 0.0
    assert float(female_fly.vision_port.facet_photon_gain.max().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(male_fly.vision_port.facet_photon_gain.max().item()) == pytest.approx(1.0, abs=1e-6)

    # Zero LC10a male courtship-chase boost in female vs strong p1_arousal boost in male
    eng = male_fly.engine
    lc10a_idx = torch.as_tensor(eng.resolve_indices("LC10a"), dtype=torch.long)
    assert lc10a_idx.numel() >= 10

    bg_mid = np.full((64, 128, 3), 80, dtype=np.uint8)
    frames = []
    for t in range(28):
        dx = t // 2
        fr = bg_mid.copy()
        fr[28:36, 26 + dx : 32 + dx, :] = 5
        fr[28:36, 82 + dx : 88 + dx, :] = 5
        frames.append(fr)

    def _lc10a_ge(vp: CompoundEyeVisionPort, p1_arousal: float) -> float:
        orig_st = vp.cfg.stochastic_photons
        orig_ms = vp.cfg.enable_microsaccades
        vp.cfg.stochastic_photons = False
        vp.cfg.enable_microsaccades = False
        try:
            vp.reset()
            eng.reset_state(seed=42)
            for _ in range(25):
                vp.step_1ms(eng, vision=bg_mid, p1_arousal=p1_arousal, return_metrics=False)
            ge_sum = 0.0
            for fr in frames:
                eng._ext_ge.zero_()
                vp.step_1ms(eng, vision=fr, p1_arousal=p1_arousal, return_metrics=False)
                ge_sum += float(eng._ext_ge.squeeze(1).index_select(0, lc10a_idx).mean().item())
            return ge_sum / len(frames)
        finally:
            vp.cfg.stochastic_photons = orig_st
            vp.cfg.enable_microsaccades = orig_ms

    m_quiet = _lc10a_ge(male_fly.vision_port, 0.0)
    m_aroused = _lc10a_ge(male_fly.vision_port, 1.0)
    f_quiet = _lc10a_ge(female_fly.vision_port, 0.0)
    f_aroused = _lc10a_ge(female_fly.vision_port, 1.0)

    assert m_quiet > 0.5 and f_quiet > 0.5
    assert m_aroused > 1.50 * m_quiet, (
        f"Male p1_arousal must strongly boost LC10a chase drive: aroused={m_aroused:.3f} vs quiet={m_quiet:.3f}"
    )
    assert abs(f_aroused - f_quiet) < 1e-6, (
        f"Female LC10a must have zero male courtship-chase boost: aroused={f_aroused:.6f} vs quiet={f_quiet:.6f}"
    )


# ---------------------------------------------------------------------------
# 2. Inverted cVA Valence, 35 ms Pulse Song -> vpoDN Opening & Male Song Silencing
# ---------------------------------------------------------------------------
def test_inverted_cva_valence_35ms_song_vpo_opening_and_pip10_silencing(
    female_fly: FlyNet,
    male_fly: FlyNet,
) -> None:
    assert female_fly.peptides is not None and male_fly.peptides is not None
    pip10_idx = female_fly.engine.resolve_indices("pIP10")
    assert len(pip10_idx) >= 2

    # (a) cVA elevates virgin female receptivity (aSP-g) without triggering male aggression
    female_fly.reset()
    male_fly.reset()
    _step_social_window(female_fly, 500, live_tail_ms=15, cva=1.0)
    _step_social_window(male_fly, 500, live_tail_ms=15, cva=1.0, male_pheromone=0.8)

    assert female_fly.peptides.aSPg_cva_ema > 0.90
    assert female_fly.peptides.female_receptivity_state > 0.15
    assert float(female_fly.peptides.p1_aggression_state.item()) == 0.0
    assert female_fly.peptides.agg_threat_drive == 0.0
    assert female_fly.peptides.agg_lunge_drive == 0.0
    assert float(male_fly.peptides.p1_aggression_state.item()) > 0.05

    # (b) Verify HopfStereoAristaPort 35 ms IPI bandpass selectivity (35 ms >> 15 ms, 75 ms)
    aud = HopfStereoAristaPort(seed=42)
    ipi_means: dict[str, float] = {}
    for label, ipi_ms in (("35ms", 35.0), ("15ms", 15.0), ("75ms", 75.0)):
        aud.reset()
        wav = _make_pulse_song(240, ipi_ms)
        vals = []
        for ms in range(240):
            aud.step_1ms(female_fly.engine, audio=wav[ms * 16 : (ms + 1) * 16])
            if ms >= 80:
                vals.append(float(np.max(aud.last_ipi_gate_lr)))
        ipi_means[label] = float(np.mean(vals))
    assert ipi_means["35ms"] > 10.0 * ipi_means["15ms"]
    assert ipi_means["35ms"] > 10.0 * ipi_means["75ms"]

    # Map Hopf AMMC-B2 IPI resonance into normalized song drive (matching audition ipi_mod scaling)
    drv_35 = min(1.0, 12.0 * ipi_means["35ms"])
    drv_75 = min(1.0, 12.0 * ipi_means["75ms"])
    assert drv_35 > 0.55 and drv_75 < 0.05

    # (c) 35 ms pulse song + cVA opens vpoDN (social_mode == "receptive_vpo"); pIP10 strictly silent
    female_fly.reset()
    pip10_spikes, _, _ = _step_social_window(
        female_fly, 950, live_tail_ms=50, cva=1.0, song_ipi_drive=drv_35, record_idx=pip10_idx
    )

    assert female_fly.peptides.female_receptivity_state > 0.60
    assert female_fly.peptides.vpo_open_drive > 0.55, (
        f"Expected vpo_open_drive > 0.55 under 35 ms song + cVA, got {female_fly.peptides.vpo_open_drive:.3f}"
    )
    assert female_fly.peptides.social_mode == "receptive_vpo"
    assert pip10_spikes == 0, f"Male song premotor pIP10 must stay silent in female mode, got {pip10_spikes} spikes"
    assert female_fly.peptides.song_pulse_drive == 0.0
    assert female_fly.peptides.song_sine_drive == 0.0

    # (d) Off-band IPI (75 ms) + cVA fails to open VPO
    female_fly.reset()
    _step_social_window(female_fly, 950, live_tail_ms=10, cva=1.0, song_ipi_drive=drv_75)
    assert female_fly.peptides.vpo_open_drive < 0.10, (
        f"Off-band IPI must fail to open VPO, got {female_fly.peptides.vpo_open_drive:.3f}"
    )
    assert female_fly.peptides.social_mode != "receptive_vpo"


# ---------------------------------------------------------------------------
# 3. Sex Peptide Post-Mating Switch (Receptive -> Rejection + DNp13 Firing)
# ---------------------------------------------------------------------------
def test_sex_peptide_post_mating_switch_to_rejection_and_dnp13(
    female_fly: FlyNet,
    male_fly: FlyNet,
) -> None:
    assert female_fly.peptides is not None and female_fly.viscera is not None
    with pytest.raises(ValueError, match="female"):
        male_fly.deliver_sex_peptide()

    dnp13_idx = female_fly.engine.resolve_indices("DNp13")
    assert len(dnp13_idx) >= 2

    # Establish virgin receptive_vpo state first
    female_fly.reset()
    _step_social_window(female_fly, 900, live_tail_ms=20, cva=1.0, song_ipi_drive=0.80)
    assert female_fly.peptides.vpo_open_drive > 0.55
    assert female_fly.peptides.social_mode == "receptive_vpo"

    # Deliver Sex Peptide (SP -> SPR -> SAG silencing -> pC2l -> DNp13 rejection)
    sp_info = female_fly.deliver_sex_peptide(dose=1.0)
    assert sp_info["sex_peptide_level"] == pytest.approx(1.0, abs=1e-6)
    assert int(round(sp_info["mating_count"])) == 1

    dnp13_spikes, _, _ = _step_social_window(
        female_fly, 700, live_tail_ms=85, cva=1.0, song_ipi_drive=0.80, record_idx=dnp13_idx
    )

    assert female_fly.viscera.spr_sag_silencing > 0.85
    assert female_fly.viscera.sag_activity < 0.15
    assert female_fly.peptides.rejection_drive > 0.70, (
        f"Expected rejection_drive > 0.70 after Sex Peptide, got {female_fly.peptides.rejection_drive:.3f}"
    )
    assert female_fly.peptides.vpo_open_drive < 0.10, (
        f"Expected vpo_open_drive < 0.10 after Sex Peptide, got {female_fly.peptides.vpo_open_drive:.3f}"
    )
    assert dnp13_spikes >= 5, f"Expected live DNp13 rejection firing, got {dnp13_spikes} spikes"
    assert female_fly.peptides.social_mode == "rejection"


# ---------------------------------------------------------------------------
# 4. Oviposition (oviIN -| oviDN) & Female-Female Aggression (pC1d/e <-> aIPg)
# ---------------------------------------------------------------------------
def test_oviposition_oviin_veto_and_female_female_aggression(
    female_fly: FlyNet,
) -> None:
    assert female_fly.peptides is not None and female_fly.viscera is not None
    ovidn_idx = female_fly.engine.resolve_indices("DNpe034")
    oviin_idx = female_fly.engine.resolve_indices("oviIN")
    aipg_idx = female_fly.peptides._aipg_shared_idx_t
    assert len(ovidn_idx) >= 2 and len(oviin_idx) >= 2 and aipg_idx.numel() >= 2

    # (a) Virgin female on soft sweet substrate: oviposition_drive == 0.0, eggs_laid == 0
    female_fly.reset()
    _step_social_window(female_fly, 300, live_tail_ms=20, sugar=0.95, food_hardness=0.05, bitter=0.0)
    assert female_fly.peptides.oviposition_drive == 0.0
    assert female_fly.viscera.eggs_laid == 0
    assert female_fly.peptides.ovi_in_activity > 0.70

    # (b) Mated female on soft sweet substrate: activates oviposition_drive, oviDN fires, eggs_laid >= 1
    female_fly.deliver_sex_peptide(dose=1.0)
    female_fly.viscera.set_egg_load(0.85)
    # Wait for SP -> SPR -> SAG silencing, then capture live oviDN burst across peak oviposition & egg laying
    _, max_ovi_pre, modes_pre = _step_social_window(
        female_fly, 470, live_tail_ms=0, sugar=0.95, food_hardness=0.05, bitter=0.0
    )
    ovidn_spikes, max_ovi_live, modes_live = _step_social_window(
        female_fly, 175, live_tail_ms=175, sugar=0.95, food_hardness=0.05, bitter=0.0, record_idx=ovidn_idx
    )
    max_ovi_drive = max(max_ovi_pre, max_ovi_live)
    saw_ovi_mode = ("oviposition" in modes_pre) or ("oviposition" in modes_live)

    assert max_ovi_drive >= 0.55, f"Expected mated oviposition_drive >= 0.55, got {max_ovi_drive:.3f}"
    assert saw_ovi_mode
    assert ovidn_spikes >= 5, f"Expected live oviDN (DNpe034) firing, got {ovidn_spikes} spikes"
    assert female_fly.viscera.eggs_laid >= 1, f"Expected eggs_laid >= 1, got {female_fly.viscera.eggs_laid}"

    # (c) Aversive substrate (bitter > 0.35) activates oviIN and vetoes oviposition
    eggs_before_bitter = female_fly.viscera.eggs_laid
    oviin_spikes, _, _ = _step_social_window(
        female_fly, 420, live_tail_ms=65, sugar=0.95, food_hardness=0.05, bitter=0.60, record_idx=oviin_idx
    )
    ovidn_spikes_bitter, _, _ = _step_social_window(
        female_fly, 35, live_tail_ms=35, sugar=0.95, food_hardness=0.05, bitter=0.60, record_idx=ovidn_idx
    )

    assert female_fly.peptides.ovi_in_activity > 0.85, (
        f"Bitter substrate must activate oviIN (>0.85), got {female_fly.peptides.ovi_in_activity:.3f}"
    )
    assert oviin_spikes >= 3, f"Expected live oviIN firing on bitter substrate, got {oviin_spikes} spikes"
    assert female_fly.peptides.oviposition_drive < 0.10, (
        f"oviIN must veto oviposition_drive (<0.10), got {female_fly.peptides.oviposition_drive:.3f}"
    )
    assert ovidn_spikes_bitter == 0
    assert female_fly.viscera.eggs_laid == eggs_before_bitter

    # (d) Crowding / female competition activates persistent female_aggression_state & headbutt_shove_drive
    female_fly.reset()
    female_fly.deliver_sex_peptide(dose=1.0)
    aipg_spikes, _, _ = _step_social_window(
        female_fly, 700, live_tail_ms=70, crowding_drive=1.0, female_pheromone=0.95, record_idx=aipg_idx
    )

    agg_peak = female_fly.peptides.female_aggression_state
    shove_peak = female_fly.peptides.headbutt_shove_drive
    mode_agg = female_fly.peptides.social_mode
    assert agg_peak > 0.45, f"Expected female_aggression_state > 0.45, got {agg_peak:.3f}"
    assert shove_peak > 0.40, f"Expected headbutt_shove_drive > 0.40, got {shove_peak:.3f}"
    assert mode_agg == "female_aggression"
    assert female_fly.peptides.agg_lunge_drive == 0.0
    assert aipg_spikes >= 5

    # Persistence check: remains elevated after 500 ms stimulus withdrawal (tau = 90 s)
    _step_social_window(female_fly, 500, live_tail_ms=10, crowding_drive=0.0, female_pheromone=0.0)
    assert female_fly.peptides.female_aggression_state > 0.40, (
        f"Female aggression state must persist post-stimulus, dropped to {female_fly.peptides.female_aggression_state:.3f}"
    )
    assert female_fly.peptides.agg_lunge_drive == 0.0


# ---------------------------------------------------------------------------
# 5. Sex Mismatch Guard & Pickle-Free 0.0-Drift Female .npz Roundtrip
# ---------------------------------------------------------------------------
def test_female_checkpoint_zero_drift_and_sex_mismatch_guard(
    tmp_path: Path,
    female_fly: FlyNet,
    male_fly: FlyNet,
) -> None:
    kw = dict(
        preset="lite_6k",
        body="dn_direct",
        device="cpu",
        ou_noise_scale=0.0,
        enable_3d_dendrites=False,
    )
    fem_a = female_fly
    fem_a.reset()
    assert fem_a.peptides is not None and fem_a.viscera is not None
    fem_a.deliver_sex_peptide(dose=1.0)
    fem_a.viscera.set_egg_load(0.80)
    for _ in range(27):
        fem_a._step_core_1ms(cva_pheromone=0.9, song_ipi_drive=0.75, crowding_drive=0.4)

    ckpt = tmp_path / "female_flynet_t27.npz"
    fem_a.save(ckpt)
    with np.load(ckpt, allow_pickle=False) as z:
        for key in z.files:
            assert z[key].dtype != object
        assert str(z["meta__sex"][0]) == "female"
        assert "visc_t__female_repro_vec" in z.files
        assert "pep_t__female_state" in z.files

    # Guard: loading a female checkpoint into a male FlyNet MUST raise ValueError
    with pytest.raises(ValueError, match="sex"):
        male_fly.load(ckpt)

    # Exact 0.0-drift reload into a fresh female FlyNet (different seed)
    fem_b = FlyNet(**kw, sex="female", seed=17)
    fem_b.load(ckpt)
    assert fem_b.peptides is not None and fem_b.viscera is not None

    for _ in range(20):
        fem_a._step_core_1ms(cva_pheromone=0.8, song_ipi_drive=0.65, sugar_input=0.5)
        fem_b._step_core_1ms(cva_pheromone=0.8, song_ipi_drive=0.65, sugar_input=0.5)

    assert float((fem_a.engine.v_dend_mV - fem_b.engine.v_dend_mV).abs().max().item()) == 0.0
    assert float((fem_a.engine.last_spikes - fem_b.engine.last_spikes).abs().max().item()) == 0.0
    assert fem_a.viscera.sex_peptide_level == fem_b.viscera.sex_peptide_level
    assert fem_a.viscera.egg_load == fem_b.viscera.egg_load
    assert fem_a.viscera.spr_sag_silencing == fem_b.viscera.spr_sag_silencing
    assert fem_a.peptides.rejection_drive == fem_b.peptides.rejection_drive
    assert fem_a.peptides.vpo_open_drive == fem_b.peptides.vpo_open_drive
    assert fem_a.peptides.female_receptivity_state == fem_b.peptides.female_receptivity_state
    assert fem_a.peptides.oviposition_drive == fem_b.peptides.oviposition_drive
    assert fem_a.peptides.female_aggression_state == fem_b.peptides.female_aggression_state
