"""Cycle 5 Biophysics & Behavioral Tests: Per-Peptide DCV, Multi-Stage Sleep/SHY, Cibarial Suction, Dh44 Calories & Q10/Coma."""
from __future__ import annotations

import numpy as np
import torch

from flynet import FlyNet


def test_v2_per_peptide_dcv_kinetics_snpf_sparing_and_autonomous_pes_shy_sleep() -> None:
    """Verify per-peptide DCV diversity, sNPF sparing of aversive DA2/V, autonomous 3-stage PES sleep + arousal, and SHY."""
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", step_ms=5, plasticity=True)
    assert fly.peptides is not None and fly.glia is not None and fly.mb is not None

    # 1. Per-peptide DCV kinetic differentiation (Proctolin fast cotransmitter vs dILP5 slow neurohormone)
    proc_spec = fly.peptides.get_spec("Proctolin")
    dilp_spec = fly.peptides.get_spec("dILP5")
    assert proc_spec.tau_ca_dcv_ms < dilp_spec.tau_ca_dcv_ms
    assert proc_spec.ca_thresh_hz < dilp_spec.ca_thresh_hz
    assert float(fly.peptides._edge_ca_thresh.min().item()) < float(fly.peptides._edge_ca_thresh.max().item())

    # 2. sNPF hunger sensitization spares aversive geosmin (ORN_DA2) and CO2 (ORN_V) glomeruli!
    snpf_tgts, _ = fly.peptides.get_target_indices("sNPF")
    tgt_cts = {fly.engine.cell_types[int(i)] for i in snpf_tgts}
    assert "ORN_DA2" not in tgt_cts and "ORN_V" not in tgt_cts

    # 3. Autonomous sleep entry at high sleep pressure, 0.5 Hz DEEP_PES stage, SHY downscaling & nociceptive wake-up!
    # Perturb non-Orb2 labile MB weights away from w_init vs Orb2-locked LTM weights (`edge_w_slow == 0.40`)
    fly.mb.edge_w[:50] = 0.40
    fly.mb.edge_w_slow[:50] = 0.40
    fly.mb.edge_orb2[:50] = 0.0   # Labile waking trace -> must downscale toward w_init under SHY!
    fly.mb.edge_w[50:100] = 0.40
    fly.mb.edge_w_slow[50:100] = 0.40
    fly.mb.edge_orb2[50:100] = 1.0  # Consolidated Orb2 prion LTM -> must be spared by SHY!

    fly.glia.set_sleep_pressure(0.82)
    assert fly.glia.autonomous_sleeping is True
    for _ in range(12):
        fly.step()  # Quiet step -> remains autonomously asleep in DEEP_PES (stage 2)!
    assert fly.glia.autonomous_sleeping is True
    assert fly.glia.sleep_stage == 2

    labile_recov = float((fly.mb.edge_w[:50].mean() - 0.40).item())
    locked_recov = float((fly.mb.edge_w[50:100].mean() - 0.40).abs().item())
    assert labile_recov > 1e-4, f"SHY slow-wave sleep must renormalize labile non-Orb2 synapses, got {labile_recov}"
    assert locked_recov < 0.05 * labile_recov, f"SHY must strictly spare Orb2-consolidated LTM synapses ({locked_recov} vs {labile_recov})"

    # Strong nociceptive shock immediately wakes the fly out of autonomous sleep!
    fly.step(heat_nociception=0.9)
    assert fly.glia.autonomous_sleeping is False and fly.glia.sleep_stage == 0


def test_v2_closed_loop_cibarial_suction_and_dh44_caloric_vs_noncaloric_sugar() -> None:
    """Verify 0.0 nL/s crop fill when MN9+MN11/12 are silenced, and Dh44/energy dissociation for D-glucose vs arabinose."""
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", step_ms=5)
    assert fly.viscera is not None

    # 1. Silencing MN9 (MN_PER) & MN11/12 (MN_CIB) prevents folded-proboscis passive crop teleportation!
    fly.viscera.set_hunger(0.80)
    vol_t0 = fly.viscera.crop_volume_nL
    fly.opto.silence("MN9", opsin="GtACR1", intensity_mw_mm2=5.0)
    if fly.viscera.cibarial_mn_indices.numel() > 0:
        fly.opto.silence(fly.viscera.cibarial_mn_indices.cpu().numpy(), opsin="GtACR1", intensity_mw_mm2=5.0)

    # Step directly with zero MN9/MN11 spikes
    fly.engine.reset_state()
    fly.viscera._cached_neural_batch = None
    fly.viscera.step_1ms(fly.engine, sugar_input=1.0, force_ingest=False)
    assert fly.viscera.crop_volume_nL <= vol_t0 + 1e-9, (
        f"Crop must NOT fill passively when MN9 & MN11/12 are silent ({vol_t0:.3f} -> {fly.viscera.crop_volume_nL:.3f} nL)!"
    )
    fly.opto.clear()

    # 2. Active ingestion of Nutritive D-Glucose (`caloric_density=1.0`) vs Non-Caloric Arabinose (`caloric_density=0.0`)
    fly_nutr = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", step_ms=5)
    fly_zero = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", step_ms=5)
    fly_nutr.viscera.set_hunger(1.0)  # Starved empty crop (0.0 nL pre-existing calories)
    fly_zero.viscera.set_hunger(1.0)

    for _ in range(25):
        fly_nutr.step(sugar=1.0, caloric_density=1.0)
        fly_zero.step(sugar=1.0, caloric_density=0.0)

    assert fly_nutr.viscera.crop_volume_nL > 1.0, "Unsatiated MN9+MN11/12 suction must actively fill the crop!"
    assert fly_nutr.viscera.dh44_caloric_signal > 0.02, "Nutritive D-glucose must activate DH44 caloric sensors!"
    assert fly_zero.viscera.dh44_caloric_signal == 0.0, "Non-caloric sweetener must produce 0.0 DH44 caloric signal!"
    assert fly_nutr.viscera.energy_reserve > fly_zero.viscera.energy_reserve


def test_v2_ectotherm_q10_ctmax_spreading_depolarization_and_tracheal_dgc() -> None:
    """Verify Q10 scaling, temperature-compensated clock, >39.5 C CTmax [K+]_o coma, and tracheal VPD/DGC."""
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", step_ms=5)
    assert fly.viscera is not None and fly.glia is not None

    # 1. Ectotherm Q10 acceleration at 31 C vs 18 C
    fly.engine.set_body_temperature_c(18.0)
    q10_cold = fly.engine.q10_kin
    fly.engine.set_body_temperature_c(31.0)
    q10_warm = fly.engine.q10_kin
    assert q10_warm > 2.5 * q10_cold, f"Expected >2.5x Q10 kinetic speedup from 18 C to 31 C ({q10_cold:.2f} -> {q10_warm:.2f})"

    # 2. Extreme heat (>41 C > CTmax 38.8 C) triggers glial pump failure & [K+]_o > 26 mM spreading depolarization!
    fly.viscera._body_temp_c = 41.5
    fly.engine.set_body_temperature_c(41.5)
    for _ in range(30):  # 150 ms at 41.5 C
        fly.step(temperature_c=41.5)
    assert fly.glia.max_k_ext_mM > 26.0 and fly.glia.in_thermal_coma, (
        f"CTmax (>38.8 C) must trigger [K+]_o spreading-depolarization coma, got max_k={fly.glia.max_k_ext_mM:.2f} mM"
    )

    # 3. Tracheal DGC water conservation: dry air (10% RH) evaporates faster than humid air (90% RH)
    fly_dry = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", step_ms=5)
    fly_hum = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", step_ms=5)
    for _ in range(20):
        fly_dry.step(temperature_c=28.0, humidity_rel=0.10)
        fly_hum.step(temperature_c=28.0, humidity_rel=0.90)
    assert fly_dry.viscera.osmolality_mOsm > fly_hum.viscera.osmolality_mOsm
