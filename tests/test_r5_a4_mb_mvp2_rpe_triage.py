"""Wave 5A Avenue 4 Tests: MB MVP2 Conflict Gating, FBN RPE Blocking/Omission & Starvation LTM/ARM Triage.

Covers quantitative *in vivo* benchmark **B24** (`lite_6k`, `cpu`, `seed=42`) plus checkpoint & CUDA safety:
  1. **B24a**: `MBON11` (`MVP2`) hunger/dNPF conflict gating (`PPL101 -| MVP2 -| M4/M6`) & `GtACR1` necessity
     (Perisse *Neuron* 2016; Sayin *Neuron* 2019; Siju *Curr. Biol.* 2020).
  2. **B24b**: Closed-loop `MBON -> FBN (CRE042/LHCENT3) -> DAN` Rescorla-Wagner Kamin blocking (`CS1+CS2+US`)
     (Eschbach *Nat. Neurosci.* 2020; Modi 2020; Bennett *Nat. Commun.* 2021; Springer & Nawrot 2021).
  3. **B24c**: Omitted-reward negative `RPE` (`SMP353/354/CRE027 -> PPL101/102/105` recruitment & `PAM` pause)
     (Felsenberg *Nature* 2017 / *Cell* 2018; Eschbach 2020).
  4. **B24d**: Metabolic starvation `Orb2`/`Radish ARM` triage (`Plaçais & Preat Science 2013`) &
     fed-sleep `KCa'b'-ap` vs starved-awake `dNPF` `KCa'b'-m` consolidation switch (`Chouhan Nature 2021`).
  5. Pickle-free `.npz` `0.0`-drift roundtrip, legacy v1.4 checkpoint compatibility, zero-drift `None`-arg
     invariants, and Win32 CUDA non-JIT safety.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import torch

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import (
    MushroomBody5Zone,
    _fused_mb_5zone_edge_cascade,
)
from flynet.inputs.world_and_rl import WorldAndNaturalRLPort


def _find_pns(eng: MaleCNSEngine, prefixes: tuple[str, ...]) -> torch.Tensor:
    idx = [
        i
        for i, ct in enumerate(eng.cell_types)
        if any(ct.startswith(p) for p in prefixes) and "PN" in ct
    ]
    return torch.tensor(idx, dtype=torch.long, device=eng.device)


def test_b24a_mvp2_hunger_conflict_gating_and_gtacr1_necessity() -> None:
    """B24a: Hunger disinhibits `MBON11 (MVP2)`, suppresses `M4/M6` avoidance, flips conflict `V_net`; `GtACR1` reverts."""
    eng = MaleCNSEngine("lite_6k", device="cpu", seed=42, enable_ou_noise=False)
    mb = MushroomBody5Zone(eng)
    mb.edge_update_interval_ms = 5

    # Verify selective avoidance-only MVP2 mask (spares approach MBON06/14/18/19, targets M4/M6/MBON29/24/30/05)
    mbon_types = [eng.cell_types[int(g)] for g in eng.tables_np["idx_MBON"]]
    tgt_np = mb.mvp2_target_mask.cpu().numpy()
    for mt in ("MBON01", "MBON02", "MBON03", "MBON04", "MBON05", "MBON24", "MBON29", "MBON30"):
        vals = [tgt_np[i] for i, t in enumerate(mbon_types) if t == mt]
        assert vals and all(abs(v - 1.0) < 1e-6 for v in vals), f"{mt} must have mvp2_target_mask==1.0, got {vals}"
    for mt in ("MBON06", "MBON14", "MBON18", "MBON19"):
        vals = [tgt_np[i] for i, t in enumerate(mbon_types) if t == mt]
        assert vals and all(abs(v) < 1e-6 for v in vals), f"Approach {mt} must have mvp2_target_mask==0.0, got {vals}"
    m07_vals = [tgt_np[i] for i, t in enumerate(mbon_types) if t == "MBON07"]
    assert m07_vals and all(abs(v - 0.55) < 1e-6 for v in m07_vals)

    # Zero spontaneous MVP2 firing in silence even when hungry
    eng.reset_state()
    mb.reset_state(reset_weights=True, reset_traces=True)
    for _ in range(150):
        eng.step_1ms()
        mb.step_1ms(eng, hunger_drive=0.85, dnpf_level=0.85)
    assert float(mb.mvp2_rate_lr_hz.mean().item()) < 0.5, "Hungry MVP2 must remain silent in odorless silence"

    # Mild aversive pairing on innate food odor (apple_cider_vinegar) to create approach-avoidance conflict
    pn_acv = _find_pns(eng, ("DM1_", "DM2_", "DM4_", "VA2_", "VM2_", "DP1m_"))
    rng = np.random.default_rng(42)
    acv_kc = mb.kc_global_i[rng.permutation(mb.n_kc)[:85]]
    mbon11_g = mb.mbon11_global_i
    m4m6_loc = torch.tensor(
        [i for i, mt in enumerate(mbon_types) if mt in ("MBON01", "MBON02", "MBON03", "MBON04", "MBON29")],
        dtype=torch.long,
    )
    mbon_app_g = mb.mbon_global_i[mb.mbon_app_loc]
    mbon_avd_g = mb.mbon_global_i[mb.mbon_avd_loc]
    ppl1_g = mb.dan_global_i[mb.dan_ppl1_mask > 0.5]

    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)
    eng.reset_state()
    wp.reset()
    mb.reset_state(reset_weights=True, reset_traces=True)
    for t in range(800):
        wp.step_1ms(eng, odor={"apple_cider_vinegar": 0.9})
        eng.add_external_conductance(pn_acv, g_exc_nS=4.5)
        eng.add_external_conductance(acv_kc, g_exc_nS=0.22)
        if t >= 150:
            eng.add_external_conductance(ppl1_g, g_exc_nS=4.5)
        eng.step_1ms()
        mb.step_1ms(eng)
    conflict_snap = mb.state_dict()

    def _run_conflict(h: float, npf: float, *, block_mvp2: bool = False) -> tuple[float, float, float]:
        eng.reset_state()
        wp.reset()
        mb.load_state_dict(conflict_snap)
        mb.reset_state(reset_weights=False, reset_traces=True)
        for _ in range(150):
            eng.step_1ms()
            mb.step_1ms(eng, hunger_drive=h, dnpf_level=npf)
        r11_l, rm4_l, vn_l = [], [], []
        for t in range(450):
            wp.step_1ms(eng, odor={"apple_cider_vinegar": 0.9})
            eng.add_external_conductance(pn_acv, g_exc_nS=4.5)
            eng.add_external_conductance(acv_kc, g_exc_nS=0.40)
            eng.add_external_conductance(mbon_app_g, g_exc_nS=0.05)
            eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.05)
            if block_mvp2:
                eng.add_external_ohmic_conductance(mbon11_g, g_nS=30.0, e_rev_mV=-65.0, is_cl=True)
            eng.step_1ms()
            mb.step_1ms(eng, hunger_drive=h, dnpf_level=npf)
            if t >= 120:
                r11_l.append(float(mb.mvp2_rate_lr_hz.mean().item()))
                rm4_l.append(float(mb.mbon_rate_hz[m4m6_loc].mean().item()))
                vn_l.append(mb.compute_olfactory_valence(hunger_drive=h)[2])
        return float(np.mean(r11_l)), float(np.mean(rm4_l)), float(np.mean(vn_l))

    r_mvp2_sat, r_m4_sat, v_sat = _run_conflict(0.10, 0.10, block_mvp2=False)
    r_mvp2_hng, r_m4_hng, v_hng = _run_conflict(0.85, 0.85, block_mvp2=False)
    r_mvp2_blk, r_m4_blk, v_blk = _run_conflict(0.85, 0.85, block_mvp2=True)

    assert r_mvp2_hng >= 1.50 * max(r_mvp2_sat, 0.1), (
        f"Hungry MVP2 rate must be >=1.5x sated ({r_mvp2_hng:.2f} vs {r_mvp2_sat:.2f} Hz)"
    )
    assert r_m4_hng <= 0.70 * r_m4_sat, (
        f"Hungry M4/M6 avoidance must drop <=0.70x sated ({r_m4_hng:.2f} vs {r_m4_sat:.2f} Hz)"
    )
    assert v_sat < 0.0 < v_hng and (v_hng - v_sat) >= 0.20, (
        f"Hunger must flip conflicted V_net from <0 to >0 by >=+0.20 ({v_sat:+.3f} -> {v_hng:+.3f})"
    )
    assert r_mvp2_blk < 0.5 and v_blk <= v_hng - 0.15 and r_m4_blk >= 1.25 * max(r_m4_hng, 0.01), (
        f"GtACR1 silencing of MBON11 must restore M4/M6 ({r_m4_hng:.2f}->{r_m4_blk:.2f} Hz) and revert V_net ({v_hng:+.3f}->{v_blk:+.3f})"
    )


def test_b24b_fbn_rescorla_wagner_kamin_blocking() -> None:
    """B24b: Prior `CS1+PAM` prediction recruits adult blocking FBNs (`CRE042/LHCENT3`), attenuating `PAM` DA & `CS2` LTD."""
    eng = MaleCNSEngine("lite_6k", device="cpu", seed=42, enable_ou_noise=False)
    mb = MushroomBody5Zone(eng)
    mb.edge_update_interval_ms = 5

    assert mb.fbn_block_global_i.numel() >= 4, "lite_6k must resolve adult blocking FBNs (CRE042, LHCENT3)"

    rng = np.random.default_rng(42)
    perm = rng.permutation(mb.n_kc)
    cs0_loc = torch.from_numpy(np.sort(perm[0:85])).long()
    cs1_loc = torch.from_numpy(np.sort(perm[85:170])).long()
    cs2_loc = torch.from_numpy(np.sort(perm[170:255])).long()
    cs0 = mb.kc_global_i[cs0_loc]
    cs1 = mb.kc_global_i[cs1_loc]
    cs2 = mb.kc_global_i[cs2_loc]

    is_cs1_e = torch.isin(mb.edge_kc, cs1_loc)
    is_cs2_e = torch.isin(mb.edge_kc, cs2_loc)
    e_z = mb.edge_zone
    z4_mbon = torch.unique(mb.edge_mbon[e_z == 4])
    pam_g = mb.dan_global_i[mb.dan_pam_mask > 0.5]
    mbon_app_g = mb.mbon_global_i[mb.mbon_app_loc]
    mbon_avd_g = mb.mbon_global_i[mb.mbon_avd_loc]

    # Phase 1 (FOC): Pair CS1 + PAM reward (2 x 1.0 s)
    eng.reset_state()
    mb.reset_state(reset_weights=True, reset_traces=True)
    for _tr in range(2):
        for t in range(1000):
            eng.add_external_conductance(cs1, g_exc_nS=0.22)
            if t >= 200:
                eng.add_external_conductance(pam_g, g_exc_nS=2.5)
            eng.step_1ms()
            mb.step_1ms(eng)
    dw_cs1 = float(mb.edge_w[is_cs1_e & (e_z == 4)].mean().item()) - mb.w_init
    assert abs(dw_cs1) >= 0.15, f"FOC CS1 LTD must be >=0.15, got {dw_cs1:+.4f}"
    foc_snap = mb.state_dict()

    # Phase 2A (Blocked clone): Compound CS1 + CS2 + PAM (2 x 1.0 s)
    mb.load_state_dict(foc_snap)
    da_peak_blk = 0.0
    fbn_blk_peak = 0.0
    for _tr in range(2):
        eng.reset_state()
        mb.reset_state(reset_weights=False, reset_traces=True)
        for t in range(1000):
            eng.add_external_conductance(mbon_app_g, g_exc_nS=0.18)
            eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.21)
            eng.add_external_conductance(cs1, g_exc_nS=0.25)
            eng.add_external_conductance(cs2, g_exc_nS=0.18)
            if t >= 200:
                eng.add_external_conductance(pam_g, g_exc_nS=0.50)
            eng.step_1ms()
            mb.step_1ms(eng)
            if t >= 200:
                da_peak_blk = max(da_peak_blk, float(mb.c_da_mbon[z4_mbon].mean().item()))
                fbn_blk_peak = max(fbn_blk_peak, float(mb.fbn_block_rate_hz.item()))
    dw_cs2_blk = float(mb.edge_w[is_cs2_e & (e_z == 4)].mean().item()) - mb.w_init

    # Phase 2B (Control clone): Naive CS0 + CS2 + PAM (identical US, 2 x 1.0 s)
    mb.reset_state(reset_weights=True, reset_traces=True)
    da_peak_ctl = 0.0
    for _tr in range(2):
        eng.reset_state()
        mb.reset_state(reset_weights=False, reset_traces=True)
        for t in range(1000):
            eng.add_external_conductance(mbon_app_g, g_exc_nS=0.18)
            eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.21)
            eng.add_external_conductance(cs0, g_exc_nS=0.25)
            eng.add_external_conductance(cs2, g_exc_nS=0.18)
            if t >= 200:
                eng.add_external_conductance(pam_g, g_exc_nS=0.50)
            eng.step_1ms()
            mb.step_1ms(eng)
            if t >= 200:
                da_peak_ctl = max(da_peak_ctl, float(mb.c_da_mbon[z4_mbon].mean().item()))
    dw_cs2_ctl = float(mb.edge_w[is_cs2_e & (e_z == 4)].mean().item()) - mb.w_init

    ltd_reduction = 1.0 - abs(dw_cs2_blk) / max(abs(dw_cs2_ctl), 1e-6)
    da_ratio = da_peak_blk / max(da_peak_ctl, 1e-6)
    assert fbn_blk_peak >= 10.0, f"Blocking FBNs (CRE042/LHCENT3) must fire during predicted US, got {fbn_blk_peak:.1f} Hz"
    assert ltd_reduction >= 0.40, (
        f"Kamin blocking must reduce CS2 Zone-4 LTD by >=40%, got {100.0 * ltd_reduction:.1f}% "
        f"(dw_blk={dw_cs2_blk:+.4f}, dw_ctl={dw_cs2_ctl:+.4f})"
    )
    assert da_ratio <= 0.65, (
        f"Compound PAM DA peak must drop <=0.65x control, got {da_ratio:.3f}x "
        f"({da_peak_blk:.3f} vs {da_peak_ctl:.3f} uM)"
    )


def test_b24c_omitted_reward_negative_rpe_ppl1_and_pam_pause() -> None:
    """B24c: Unreinforced `CS1` omission recruits `SMP353/354/CRE027 -> PPL101/102/105` & pauses tonic `PAM`."""
    eng = MaleCNSEngine("lite_6k", device="cpu", seed=42, enable_ou_noise=False)
    mb = MushroomBody5Zone(eng)
    mb.edge_update_interval_ms = 5

    # Verify adult omission FBN resolution & PPL102 (gamma2alpha'1) inclusion in dan_ppl1_ext_mask
    assert mb.fbn_omiss_ppl1_global_i.numel() >= 12, "lite_6k must resolve SMP353/SMP354/CRE027 omission FBNs"
    dan_types = [eng.cell_types[int(g)] for g in eng.tables_np["idx_DAN"]]
    ext_np = mb.dan_ppl1_ext_mask.cpu().numpy()
    ppl102_vals = [ext_np[i] for i, dt in enumerate(dan_types) if dt == "PPL102"]
    assert ppl102_vals and all(v > 0.5 for v in ppl102_vals), "PPL102 must be included in dan_ppl1_ext_mask"

    rng = np.random.default_rng(42)
    perm = rng.permutation(mb.n_kc)
    cs0_loc = torch.from_numpy(np.sort(perm[0:85])).long()
    cs1_loc = torch.from_numpy(np.sort(perm[85:170])).long()
    cs0 = mb.kc_global_i[cs0_loc]
    cs1 = mb.kc_global_i[cs1_loc]

    pam_g = mb.dan_global_i[mb.dan_pam_mask > 0.5]
    ppl1_ext_g = mb.dan_global_i[mb.dan_ppl1_ext_mask > 0.5]
    ppl1_mbons = torch.mv(mb.w_dan_mbon, mb.dan_ppl1_ext_mask) > 0.15
    mbon_app_g = mb.mbon_global_i[mb.mbon_app_loc]
    mbon_avd_g = mb.mbon_global_i[mb.mbon_avd_loc]

    # Appetitive FOC (CS1 + PAM, 2 x 1.0 s)
    eng.reset_state()
    mb.reset_state(reset_weights=True, reset_traces=True)
    for _tr in range(2):
        for t in range(1000):
            eng.add_external_conductance(cs1, g_exc_nS=0.22)
            if t >= 200:
                eng.add_external_conductance(pam_g, g_exc_nS=2.5)
            eng.step_1ms()
            mb.step_1ms(eng)
    foc_snap = mb.state_dict()

    def _run_omission_probe(cs_g: torch.Tensor, *, use_foc: bool) -> tuple[float, float, float, float]:
        eng.reset_state()
        if use_foc:
            mb.load_state_dict(foc_snap)
            mb.reset_state(reset_weights=False, reset_traces=True)
        else:
            mb.reset_state(reset_weights=True, reset_traces=True)
        ppl1_sp = 0.0
        pam_sp = 0.0
        da_vals: list[float] = []
        fbn_peak = 0.0
        for t in range(1500):
            eng.add_external_conductance(mbon_app_g, g_exc_nS=0.19)
            eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.22)
            eng.add_external_conductance(pam_g, g_exc_nS=0.055)  # ~8 Hz tonic PAM pacemaker baseline
            eng.add_external_conductance(cs_g, g_exc_nS=0.25)
            sp = eng.step_1ms()
            mb.step_1ms(eng)
            if t >= 250:
                ppl1_sp += float(sp[ppl1_ext_g].mean().item())
                pam_sp += float(sp[pam_g].mean().item())
                da_vals.append(float(mb.c_da_mbon[ppl1_mbons].mean().item()))
                fbn_peak = max(fbn_peak, float(mb.fbn_omiss_rate_hz.item()))
        return ppl1_sp / 1.25, pam_sp / 1.25, float(np.mean(da_vals)), fbn_peak

    r_ppl1_omiss, r_pam_omiss, da_ppl1_omiss, fbn_om_peak = _run_omission_probe(cs1, use_foc=True)
    r_ppl1_naive, r_pam_base, da_ppl1_naive, _ = _run_omission_probe(cs0, use_foc=False)

    assert fbn_om_peak >= 10.0, f"Omission FBNs (SMP353/354/CRE027) must activate, got {fbn_om_peak:.1f} Hz"
    assert r_ppl1_omiss >= 10.0 and r_ppl1_omiss >= 2.0 * max(r_ppl1_naive, 0.1), (
        f"Omitted reward must recruit PPL101/102/105 >=10 Hz and >=2x naive ({r_ppl1_omiss:.2f} vs {r_ppl1_naive:.2f} Hz)"
    )
    assert da_ppl1_omiss >= 0.08 and da_ppl1_naive < 0.03, (
        f"Omission PPL1 DA must be >=0.08 uM vs <0.03 uM naive ({da_ppl1_omiss:.4f} vs {da_ppl1_naive:.4f} uM)"
    )
    assert r_pam_omiss <= 0.85 * r_pam_base, (
        f"Omitted reward must pause tonic PAM <=0.85x baseline ({r_pam_omiss:.2f} vs {r_pam_base:.2f} Hz)"
    )


def test_b24d_starvation_orb2_arm_triage_and_chouhan_sleep_switch() -> None:
    """B24d: Starvation shuts down `MP1` osc & `Orb2` LTM while unmasking `Radish ARM`; Chouhan fed-sleep vs starved `dNPF` switch."""
    eng = MaleCNSEngine("lite_6k", device="cpu", seed=42, enable_ou_noise=False)

    # --- Part (i): Plaçais & Preat (Science 2013) Spaced Aversive Starvation LTM/ARM Triage ---
    def _run_spaced_aversive(e_res: float) -> tuple[float, float, float]:
        mb = MushroomBody5Zone(eng, dt_ms=10.0)
        mb._engine = None
        mb.edge_update_interval_ms = 5
        ltm_edge_mask = mb.edge_is_ltm > 0.5
        trained_kcs = torch.unique(mb.edge_kc[ltm_edge_mask])[:40]
        trained_kc_mask = torch.zeros(mb.n_kc, dtype=torch.bool)
        trained_kc_mask[trained_kcs] = True
        trained_ltm_edges = ltm_edge_mask & trained_kc_mask[mb.edge_kc]

        kc_cs = torch.zeros(mb.n_kc, dtype=torch.float32)
        kc_cs[trained_kcs] = 1.0
        kc_off = torch.zeros(mb.n_kc, dtype=torch.float32)
        dan_us = mb.dan_ppl1_mask.clone()
        dan_off = torch.zeros(mb.n_dan, dtype=torch.float32)
        dpm_rest = torch.tensor([0.35, 0.35], dtype=torch.float32)
        dpm_low = torch.tensor([0.05, 0.05], dtype=torch.float32)

        mp1_post: list[float] = []
        for _ in range(4):
            for s_i in range(200):
                mb.step_1ms(
                    None,
                    kc_spikes=kc_cs if (s_i % 2 == 0) else kc_off,
                    dan_spikes=dan_us if (s_i % 2 == 0) else dan_off,
                    dpm_release=dpm_low,
                    energy_reserve=e_res,
                )
            for _ in range(600):
                mb.step_1ms(
                    None,
                    kc_spikes=kc_off,
                    dan_spikes=dan_off,
                    dpm_release=dpm_rest,
                    energy_reserve=e_res,
                )
                mp1_post.append(float(mb._mp1_osc_gate_t.item()))
        orb2_m = float(mb.edge_orb2[trained_ltm_edges].mean().item())
        arm_m = float(mb.edge_arm[trained_ltm_edges].mean().item())
        mp1_m = float(np.mean(mp1_post[-600:]))
        return orb2_m, arm_m, mp1_m

    orb2_fed, arm_fed, mp1_fed = _run_spaced_aversive(0.70)
    orb2_stv, arm_stv, mp1_stv = _run_spaced_aversive(0.15)

    assert orb2_fed > 0.25, f"Fed spaced training must nucleate bistable Orb2 LTM, got {orb2_fed:.4f}"
    assert orb2_stv < 0.140 and orb2_stv <= 0.30 * orb2_fed, (
        f"Starvation must abolish de novo Orb2 LTM (<0.140 & <=0.30x fed), got {orb2_stv:.4f} vs {orb2_fed:.4f}"
    )
    assert mp1_stv <= 0.20 * mp1_fed, (
        f"Starvation must suppress MP1 oscillations <=0.20x fed, got {mp1_stv:.4f} vs {mp1_fed:.4f}"
    )
    assert arm_stv >= 1.15 * arm_fed, (
        f"Starvation must unmask Radish ARM >=1.15x fed, got {arm_stv:.4f} vs {arm_fed:.4f}"
    )

    # Pre-formed bistable Orb2 LTM must stay locked under starvation (k_orb2_self intact!)
    mb_lock = MushroomBody5Zone(eng, dt_ms=10.0)
    mb_lock._engine = None
    ltm_m = mb_lock.edge_is_ltm > 0.5
    mb_lock.edge_w[ltm_m] = 0.40
    mb_lock.edge_w_slow[ltm_m] = 0.40
    mb_lock.edge_orb2[ltm_m] = 0.86
    kc_z = torch.zeros(mb_lock.n_kc, dtype=torch.float32)
    dan_z = torch.zeros(mb_lock.n_dan, dtype=torch.float32)
    for _ in range(300):
        mb_lock.step_1ms(None, kc_spikes=kc_z, dan_spikes=dan_z, energy_reserve=0.15)
    assert float(mb_lock.edge_orb2[ltm_m].mean().item()) > 0.82, "Pre-formed bistable Orb2 LTM must stay locked during starvation"

    # --- Part (ii): Chouhan et al. (Nature 2021) KCa'b'-ap (Fed+Sleep) vs KCa'b'-m (Starved+Awake dNPF) Switch ---
    mb_ch = MushroomBody5Zone(eng, dt_ms=10.0)
    mb_ch._engine = None
    mb_ch.edge_update_interval_ms = 5
    ap_mask = mb_ch.edge_is_apbp_ap > 0.5
    m_mask = mb_ch.edge_is_apbp_m > 0.5
    assert int(ap_mask.sum().item()) > 1000 and int(m_mask.sum().item()) > 50
    assert int((ap_mask & m_mask).sum().item()) == 0, "KCa'b'-ap and KCa'b'-m edge masks must be strictly disjoint"

    dpm_rest = torch.tensor([0.35, 0.35], dtype=torch.float32)

    def _run_chouhan(e_res: float, npf: float, slp: int, rip: float) -> tuple[float, float]:
        mb_ch.reset_state(reset_weights=True, reset_traces=True)
        mb_ch.edge_w[ap_mask | m_mask] = 0.50
        for _ in range(1500):  # 15 s post-trial consolidation
            mb_ch.step_1ms(
                None,
                kc_spikes=kc_z,
                dan_spikes=dan_z,
                dpm_release=dpm_rest,
                sleep_stage=slp,
                replay_ripple_wave=rip,
                energy_reserve=e_res,
                dnpf_level=npf,
            )
        cons_ap = float(abs(mb_ch.edge_w_slow[ap_mask].mean().item() - mb_ch.w_init))
        cons_m = float(abs(mb_ch.edge_w_slow[m_mask].mean().item() - mb_ch.w_init))
        return cons_ap, cons_m

    cons_fed_slp_ap, _ = _run_chouhan(0.70, 0.10, slp=3, rip=0.5)
    cons_fed_awk_ap, cons_fed_awk_m = _run_chouhan(0.70, 0.10, slp=0, rip=0.0)
    _, cons_stv_awk_m = _run_chouhan(0.15, 0.85, slp=0, rip=0.0)
    _, cons_stv_ko_m = _run_chouhan(0.15, 0.00, slp=0, rip=0.0)

    assert cons_fed_slp_ap >= 2.0 * cons_fed_awk_ap, (
        f"Fed sleep must consolidate KCa'b'-ap >=2.0x fed awake ({cons_fed_slp_ap:.4f} vs {cons_fed_awk_ap:.4f})"
    )
    assert cons_stv_awk_m >= 2.0 * cons_fed_awk_m, (
        f"Starved awake dNPF must bypass sleep via KCa'b'-m >=2.0x fed awake ({cons_stv_awk_m:.4f} vs {cons_fed_awk_m:.4f})"
    )
    assert cons_stv_ko_m <= 0.40 * cons_stv_awk_m, (
        f"dNPF-KO in starved awake flies must abolish KCa'b'-m bypass <=0.40x ({cons_stv_ko_m:.4f} vs {cons_stv_awk_m:.4f})"
    )


def test_r5_a4_checkpoint_zero_drift_legacy_compat_and_win32_cuda_safety(tmp_path: Path) -> None:
    """Verify exact 0.0-drift .npz roundtrip, legacy v1.4 checkpoint load, None-kwarg zero drift & Win32 non-JIT safety."""
    # 1. Win32 CUDA non-JIT safety invariant
    assert not isinstance(_fused_mb_5zone_edge_cascade, torch.jit.ScriptFunction)
    assert inspect.isfunction(_fused_mb_5zone_edge_cascade)

    eng = MaleCNSEngine("lite_6k", device="cpu", seed=17, enable_ou_noise=False)
    mb_a = MushroomBody5Zone(eng)
    mb_b = MushroomBody5Zone(eng)

    # 2. Zero-drift None-kwarg invariant: cg_s[17..19] == 1.0 when optional args are None & atp_ltm_gate==1.0
    kc_z = torch.zeros(mb_a.n_kc, dtype=torch.float32)
    dan_z = torch.zeros(mb_a.n_dan, dtype=torch.float32)
    mb_a.step_1ms(None, kc_spikes=kc_z, dan_spikes=dan_z)
    assert float(mb_a._cg_scalars[17].item()) == 1.0
    assert float(mb_a._cg_scalars[18].item()) == 1.0
    assert float(mb_a._cg_scalars[19].item()) == 1.0

    # 3. Run active non-trivial dynamics populating all 6 new dynamic buffers
    rng = np.random.default_rng(7)
    cs_g = mb_a.kc_global_i[rng.permutation(mb_a.n_kc)[:80]]
    pam_g = mb_a.dan_global_i[mb_a.dan_pam_mask > 0.5]
    mbon_app_g = mb_a.mbon_global_i[mb_a.mbon_app_loc]
    mbon_avd_g = mb_a.mbon_global_i[mb_a.mbon_avd_loc]
    mb_a.edge_w[mb_a.edge_zone == 4] = 0.25
    mb_a._refresh_multipliers_()
    eng.apply_kc_mbon_multipliers(mb_a.mult_buf)
    for t in range(47):  # prime non-multiple step count
        eng.add_external_conductance(mbon_app_g, g_exc_nS=0.20)
        eng.add_external_conductance(mbon_avd_g, g_exc_nS=0.20)
        eng.add_external_conductance(cs_g, g_exc_nS=0.25)
        if t >= 20:
            eng.add_external_conductance(pam_g, g_exc_nS=0.60)
        eng.step_1ms()
        mb_a.step_1ms(eng, hunger_drive=0.75, dnpf_level=0.75, energy_reserve=0.20)

    sd = mb_a.state_dict()
    buf_keys = set(sd["buffers"].keys())
    new_v15_zero = ("v_app_block", "v_avd_block", "pam_nonsoc_fast_hz", "fbn_block_rate_hz", "fbn_omiss_rate_hz")
    new_v15_ones = ("dan_rpe_brake",)
    for k in new_v15_zero + new_v15_ones:
        assert k in buf_keys, f"New dynamic buffer '{k}' must be serialized in state_dict()"
    for static_k in ("edge_is_apbp_ap", "edge_is_apbp_m", "dan_pam_nonsoc_mask", "_mvp2_legacy_mask"):
        assert static_k not in buf_keys, f"Static topology buffer '{static_k}' must NOT leak into state_dict()"

    # 4. Pickle-free .npz roundtrip + exact 0.0 post-load and post-step drift
    ckpt_path = tmp_path / "r5_a4_mb_roundtrip.npz"
    payload = {f"mb_b__{k}": v.numpy() for k, v in sd["buffers"].items()}
    payload["mb_meta"] = np.array([int(sd["frozen"]), int(sd["step_counter"]), int(sd["edge_update_interval_ms"])], dtype=np.int64)
    np.savez(ckpt_path, **payload)

    with np.load(ckpt_path, allow_pickle=False) as loaded:
        mb_loaded = {
            "buffers": {k[len("mb_b__"):]: torch.from_numpy(loaded[k]) for k in loaded.files if k.startswith("mb_b__")},
            "frozen": bool(loaded["mb_meta"][0]),
            "step_counter": int(loaded["mb_meta"][1]),
            "edge_update_interval_ms": int(loaded["mb_meta"][2]),
        }
    mb_b.load_state_dict(mb_loaded)
    for k in MushroomBody5Zone._DYNAMIC_BUFFER_NAMES:
        diff = float((getattr(mb_a, k) - getattr(mb_b, k)).abs().max().item())
        assert diff == 0.0, f"Post-load drift on '{k}': {diff}"

    # Advance both clones identically for 15 more steps (using explicit spikes so engine state is shared identically)
    sp_k = torch.zeros(mb_a.n_kc, dtype=torch.float32)
    sp_k[:50] = 1.0
    sp_d = mb_a.dan_pam_mask.clone()
    for _ in range(15):
        mb_a.step_1ms(None, kc_spikes=sp_k, dan_spikes=sp_d, energy_reserve=0.20, dnpf_level=0.75)
        mb_b.step_1ms(None, kc_spikes=sp_k, dan_spikes=sp_d, energy_reserve=0.20, dnpf_level=0.75)
    for k in MushroomBody5Zone._DYNAMIC_BUFFER_NAMES:
        diff = float((getattr(mb_a, k) - getattr(mb_b, k)).abs().max().item())
        assert diff == 0.0, f"Post-step drift on '{k}': {diff}"

    # 5. Legacy v1.4 checkpoint backward-compatibility (strip all 6 new buffers -> clean defaults!)
    mb_b.v_app_block.fill_(0.99)
    mb_b.dan_rpe_brake.fill_(0.25)
    legacy_v14 = {
        "buffers": {k: v for k, v in sd["buffers"].items() if k not in set(new_v15_zero + new_v15_ones)},
        "frozen": False,
        "step_counter": 47,
    }
    mb_b.load_state_dict(legacy_v14)
    for k in new_v15_zero:
        assert float(getattr(mb_b, k).abs().max().item()) == 0.0, f"Legacy load must zero-init '{k}'"
    assert float((mb_b.dan_rpe_brake - 1.0).abs().max().item()) == 0.0, "Legacy load must ones-init 'dan_rpe_brake'"
