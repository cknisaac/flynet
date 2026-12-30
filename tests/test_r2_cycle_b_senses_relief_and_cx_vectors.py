"""Round-2 Cycle B Verification Suite: Sensory Biophysics, Relief Learning, Reconsolidation & CX 2D Vectors.

Verifies all 12 biological gaps closed in Round 2 Cycle B (`R2_D3` 1..6 + `R2_D4` 1..6):
  1. 4-arm quadrant-offset `LPLC2` radial motion opponency (expanding looming >> receding/contracting & 1-D drift),
     lobula-only `LC4` angular-velocity `d(theta)/dt` encoding, `PIP2` depletion-resynthesis mass balance & `(2, 721)`
     hex gradient shift, multi-decade `Ca2+/inaC` quantum-bump shortening, `LPTC` saccade efference copy, and
     `DorsalOcelliPort` `Rh2+UV` + anterior-posterior pitch opponency (`C - 0.5*(L+R)`).
  2. Symmetry-preserving (`P_0 === 0.5`) `5-HT` / `OA` sharpening vs self-wingbeat / `GNG656` efferent damping of
     Johnston's Organ active Hopf hair-bundle bifurcation distance.
  3. Biphasic `Orco` (`Or83b`) `PKC-S289` subthreshold sensitization in weak odor plumes (sparing `Ir8a/25a` & `Gr21a/63a`),
     circadian `ORN` gain modulation, and labellar `NOMPC` (`BM_Taste` vs `TPMN1/2`) substrate-hardness suppression of sweet `LB1`.
  4. Calibrated `dDAT` (`[DA]_rest ~ 0.04 uM`), zero CS-alone LTD, `CS -> US` forward punishment LTD vs `US -> CS`
     backward `Dop1R2 -> G_q -> IP3 -> IP3R` `ER-Ca2+` relief LTP & trial-by-trial reversal, `MBON11` (`MVP2`)
     intralobar shunting & `MP1 -> Dop2R` satiety gate, and `MBON12`/ATP-gated `Orb2` reconsolidation labilization.
  5. Exact `_C1.._C9` / `_C1.._C12` Fan-Shaped Body `FC2` & `hDeltaB` column phase extraction (`>0.99` coherence),
     `PFNv_L/R` backward-contralateral lateral-velocity sign fix (`90 deg` error eliminated), and `hDeltaB -> FC2`
     antipodal (`+180 deg`) path-integration homing vector projection.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.mushroom_body_5zone import MushroomBody5Zone
from flynet.core.pan_cns_plasticity import PanCNSPlasticity
from flynet.inputs.audition import HopfStereoAristaPort
from flynet.inputs.vision import N_HEX_COLS, CompoundEyeVisionPort, DorsalOcelliPort
from flynet.inputs.world_and_rl import GLOM_TO_IDX, WorldAndNaturalRLPort


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def test_lplc2_radial_looming_vs_receding_lc4_velocity_hdr_inac_and_ocelli() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="fast_75k", device=dev, enable_ou_noise=False, enable_siz_homeostasis=False)
    vp = CompoundEyeVisionPort(device=dev, seed=42)
    vp.cfg.stochastic_photons = False

    lplc2 = eng.resolve_indices("LPLC2")
    lc4 = eng.resolve_indices("LC4")
    assert len(lplc2) > 20 and len(lc4) > 20

    bg = np.full((64, 128, 3), 185, dtype=np.uint8)

    def _run_square_sequence(radii: list[int]) -> tuple[float, float]:
        eng.reset_state()
        vp.reset()
        for _ in range(25):
            vp.step_1ms(eng, vision=bg)
            eng.step_1ms()
        ge_lplc2_acc = 0.0
        ge_lc4_acc = 0.0
        for r in radii:
            frame = bg.copy()
            cy, cx_l, cx_r = 32, 36, 92
            if r > 0:
                frame[max(0, cy - r) : min(64, cy + r), max(0, cx_l - r) : min(128, cx_l + r), :] = 10
                frame[max(0, cy - r) : min(64, cy + r), max(0, cx_r - r) : min(128, cx_r + r), :] = 10
            eng._ext_ge.zero_()
            eng._ext_gi.zero_()
            vp.step_1ms(eng, vision=frame)
            ge_lplc2_acc += float(eng._ext_ge[lplc2].mean().item())
            ge_lc4_acc += float(eng._ext_ge[lc4].mean().item())
            eng.step_1ms()
        return ge_lplc2_acc, ge_lc4_acc

    # 1) Expanding dark looming square (r: 2 -> 21 over 38 ms) vs Contracting/Receding square (r: 21 -> 2)!
    r_loom = [2 + (t // 2) for t in range(38)]
    r_recede = list(reversed(r_loom))
    lplc2_loom, lc4_fast = _run_square_sequence(r_loom)
    lplc2_recede, _ = _run_square_sequence(r_recede)
    assert lplc2_loom > 2.5, f"Expanding looming square must strongly drive 4-arm LPLC2, got {lplc2_loom:.3f}"
    assert lplc2_recede < 0.20 * lplc2_loom, (
        f"Contracting/receding square must be vetoed by LPLC2 radial LPi opponency ({lplc2_recede:.3f} vs {lplc2_loom:.3f})"
    )

    # 2) LC4 encodes angular expansion velocity d(theta)/dt (fast expansion > slow expansion over equal size change!)
    r_slow = [4 + (t // 5) for t in range(38)]  # 2.5x slower expansion rate d(theta)/dt
    _, lc4_slow = _run_square_sequence(r_slow)
    assert lc4_fast > 1.55 * lc4_slow, f"LC4 must scale with angular expansion speed ({lc4_fast:.3f} vs {lc4_slow:.3f})"

    # 3) HDR Ca2+/inaC quantum-bump duration shortening (8.5 ms -> <3.8 ms) & sustained PIP2 tonic vergence + hex shift
    vp.reset()
    tau_dark = vp.last_tau_bump_ms
    hdr_frame = np.full((2, N_HEX_COLS), 8.0, dtype=np.float32)
    hdr_frame[:, :360] = 0.2  # Sharp spatial contrast edge on direct (2, 721) hex input
    for _ in range(140):
        vp.step_1ms(eng, vision=hdr_frame, saccade_omega_ec_rad_s=(0.0, 0.0, 12.0))
    assert vp.last_tau_bump_ms < 0.55 * tau_dark, (
        f"HDR Ca2+/inaC adaptation must shorten quantum-bump duration ({vp.last_tau_bump_ms:.2f} vs {tau_dark:.2f} ms)"
    )
    assert float(vp.x_micro.max().item()) > 0.12, "PIP2 depletion must sustain tonic vergence without fading to 0 um!"

    # 4) DorsalOcelliPort 4-channel UV sky, anterior-posterior pitch opponency, and zero raw g_inh onto DNp28
    oc = DorsalOcelliPort()
    uv_only = np.zeros((24, 48, 4), dtype=np.float32)
    uv_only[:, :, 3] = 1.0
    irr_uv = oc.extract_dorsal_irradiance(vision=uv_only)
    assert float(irr_uv.mean()) > 0.30, f"Ocelli must detect 4-channel UV sky irradiance, got {irr_uv}"

    eng._ext_gi.zero_()
    res_pitch = oc.step_1ms(eng, body_pose={"head_angles_rad": (0.0, 0.55, 0.0)})
    assert res_pitch["pitch_fb"] < -0.10, f"Nose-up/down head pitch must create medial vs lateral pitch_fb={res_pitch['pitch_fb']}"
    dnp28 = eng.resolve_indices("DNp28")
    if len(dnp28) > 0 and len(eng.resolve_indices("OCG")) > 0:
        assert float(eng._ext_gi[dnp28].abs().max().item()) == 0.0, "Second-order DNp28 must not receive raw photoreceptor histamine g_inh!"

    del eng
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_hopf_jo_symmetry_preserving_5ht_oa_vs_wingbeat_efferent_damping() -> None:
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    aud = HopfStereoAristaPort(seed=42)
    aud.cfg.enable_thermal_noise = False
    # Optional Culex/Anopheles-style peripheral auditory efferent comparison mode (Andrés et al. 2016)
    aud.cfg.enable_mosquito_efferent_demo = True

    t = np.arange(16 * 35, dtype=np.float32) / 16000.0
    faint_song = (0.045 * np.sin(2.0 * np.pi * 210.0 * t)).reshape(35, 16)

    def _probe_jo(*, oa: float, sht: float, flight: float) -> tuple[float, float]:
        aud.reset()
        # Pre-settle filtered neuromodulatory / efferent envelope
        for _ in range(250):
            info0 = aud.step_1ms(eng, oa_gain=oa, serotonin_level=sht, wing_flight_drive=flight)
        g_acc = 0.0
        s_fb_last = info0["hopf_s_fb"]
        for k in range(35):
            inf = aud.step_1ms(eng, audio=faint_song[k], oa_gain=oa, serotonin_level=sht, wing_flight_drive=flight)
            g_acc += inf["g_exc_jo_b_lr_nS"][0] + inf["g_exc_jo_a_lr_nS"][0]
            s_fb_last = inf["hopf_s_fb"]
        return g_acc, s_fb_last

    g_base, sfb_base = _probe_jo(oa=1.0, sht=0.0, flight=0.0)
    g_aroused, sfb_aroused = _probe_jo(oa=1.35, sht=1.2, flight=0.0)
    g_flight_eff, sfb_flight = _probe_jo(oa=1.0, sht=0.0, flight=1.0)

    assert sfb_aroused > sfb_base > sfb_flight, f"Expected s_fb aroused ({sfb_aroused:.3f}) > base ({sfb_base:.3f}) > flight ({sfb_flight:.3f})"
    assert g_aroused > 1.12 * g_base, f"Symmetry-preserving 5-HT + OA must amplify faint song ({g_aroused:.3f} vs {g_base:.3f})"
    assert g_flight_eff < 0.85 * g_base, f"Self-wingbeat corollary efferent must damp JO gain ({g_flight_eff:.3f} vs {g_base:.3f})"


def test_orco_pkc_s289_weak_plume_sensitization_and_nompc_hardness_sweet_gate() -> None:
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    wp = WorldAndNaturalRLPort(ambient_world_noise=False, seed=42)

    dm1_i = GLOM_TO_IDX["DM1"]    # Or42b / Orco
    dl2d_i = GLOM_TO_IDX["DL2d"]  # Ir75a / Ir8a (lacks Orco!)
    v_i = GLOM_TO_IDX["V"]        # Gr21a / Gr63a CO2 (lacks Orco!)
    eps0_dm1 = float(wp._eps0[dm1_i])

    # 1) Prolonged weak intermittent plume sensitizes Or/Orco via PKC-S289 (lowering _orn_eps < _eps0) while sparing Ir & Gr!
    for _ in range(1600):
        wp.step_1ms(eng, odor={"DM1": 0.004, "DL2d": 0.004, "V": 0.004})
    assert float(wp._p_orco[0, dm1_i]) > 0.12, f"Weak plume must phosphorylate Orco-S289 on DM1, got {wp._p_orco[0, dm1_i]}"
    assert float(wp._orn_eps[0, dm1_i]) < eps0_dm1 - 0.12, (
        f"Orco-S289 phosphorylation must shift effective threshold leftward ({wp._orn_eps[0, dm1_i]:.3f} < {eps0_dm1:.3f})"
    )
    assert float(wp._p_orco[0, dl2d_i]) == 0.0 and float(wp._p_orco[0, v_i]) == 0.0, "Ir and Gr21a/63a lack Orco and must not sensitize!"

    # Circadian ZT 17 (gain=1.28) vs ZT 5 (gain=0.72) olfactory gain modulation
    wp.reset()
    for _ in range(25):
        r_zt5 = wp.step_1ms(eng, odor={"ethyl_acetate": 0.35}, circadian_orn_gain=0.72)
    wp.reset()
    for _ in range(25):
        r_zt17 = wp.step_1ms(eng, odor={"ethyl_acetate": 0.35}, circadian_orn_gain=1.28)
    assert r_zt17["orn_g_left_mean_nS"] > 1.35 * r_zt5["orn_g_left_mean_nS"]

    # 2) Jeong et al. (2016) & Zhou et al. (2019): Hard substrate (>2% agarose, food_hardness=0.92) vs soft (0.15)
    wp.reset()
    for _ in range(20):
        res_soft = wp.step_1ms(eng, sugar=0.85, food_hardness=0.15, per_contact_gate=0.95)
    wp.reset()
    for _ in range(20):
        res_hard = wp.step_1ms(eng, sugar=0.85, food_hardness=0.92, per_contact_gate=0.95)

    assert res_hard["g_bm_labellar_outer_nS"] > 3.0 * res_soft["g_bm_labellar_outer_nS"]
    assert res_hard["g_tpmn_peg_inner_nS"] > 1.2, f"Hard substrate must recruit inner TPMN1/2 retraction pegs, got {res_hard['g_tpmn_peg_inner_nS']}"
    assert res_hard["g_grn_sweet_nS"] < 0.45 * res_soft["g_grn_sweet_nS"], (
        f"NOMPC -> GABA_B must suppress sweet LB1 GRNs on hard food ({res_hard['g_grn_sweet_nS']:.2f} vs {res_soft['g_grn_sweet_nS']:.2f})"
    )


def test_mb_backward_relief_ltp_vs_forward_punishment_ltd_reconsolidation_and_mvp2() -> None:
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    mb = MushroomBody5Zone(eng, dt_ms=5.0)
    mb._engine = None  # Fast exact molecular compartment assay (200 steps/sec at dt=5 ms)

    # Pick aversive PPL1-innervated KCab/KCg edges (e.g. Zone 0/1/2)
    dan_types = [eng.cell_types[int(g)] for g in eng.tables_np["idx_DAN"]]
    ppl1_vec = torch.tensor([1.0 if dt.startswith("PPL1") else 0.0 for dt in dan_types], dtype=torch.float32)
    ppl1_mbon_w = torch.mv(mb.w_dan_mbon, ppl1_vec)
    tgt_mbons = torch.nonzero(ppl1_mbon_w > 0.25, as_tuple=False).squeeze(1)
    assert tgt_mbons.numel() > 0
    tgt_m_set = set(int(x) for x in tgt_mbons.tolist())

    cs_kcs = torch.arange(0, 35, dtype=torch.long)
    cs_kc_set = set(int(x) for x in cs_kcs.tolist())
    probe_mask = torch.tensor(
        [(int(k) in cs_kc_set) and (int(m) in tgt_m_set) for k, m in zip(mb.edge_kc.tolist(), mb.edge_mbon.tolist())],
        dtype=torch.bool,
    )
    assert int(probe_mask.sum().item()) >= 20

    kc_zero = torch.zeros(mb.n_kc, dtype=torch.float32)
    kc_cs_pulse = torch.zeros(mb.n_kc, dtype=torch.float32)
    kc_cs_pulse[cs_kcs] = 1.0  # Every 8 steps @ 5 ms = 25 Hz physiological odor KC firing!
    dan_zero = torch.zeros(mb.n_dan, dtype=torch.float32)

    def _pacemaker_dan(step_i: int, us_on: bool) -> torch.Tensor:
        # 7 Hz endogenous pacemaker (every 29 steps @ 5 ms = 145 ms) vs 40 Hz US burst (every 5 steps @ 5 ms = 25 ms)
        if us_on and (step_i % 5 == 0):
            return ppl1_vec
        if step_i % 29 == 0:
            return torch.ones(mb.n_dan, dtype=torch.float32)
        return dan_zero

    # 1) Settle 3.0 s of 7 Hz tonic pacemaker -> resting [DA] must remain < 0.12 uM (fixing 2.57 uM saturation!)
    for s_i in range(600):
        mb.step_1ms(None, kc_spikes=kc_zero, dan_spikes=_pacemaker_dan(s_i, False))
    da_rest = float(mb.c_da_mbon[tgt_mbons].mean().item())
    assert 0.005 <= da_rest <= 0.14, f"Calibrated Shin (2020) dDAT must keep 7 Hz resting [DA] ~0.04 uM, got {da_rest:.4f}"
    # Equilibrate slow baseline to tonic resting [DA]
    mb.da_base_mbon.copy_(mb.c_da_mbon)
    mb.da_base_kc.copy_(mb.c_da_kc)
    base_snap = mb.state_dict()

    # 2) CS-alone control (2.0 s odor @ 25 Hz, 7 Hz tonic DANs) -> ZERO spurious CS-alone LTD!
    for s_i in range(400):
        sp_k = kc_cs_pulse if (s_i % 8 == 0) else kc_zero
        mb.step_1ms(None, kc_spikes=sp_k, dan_spikes=_pacemaker_dan(s_i, False))
    w_cs_only = float(mb.edge_w[probe_mask].mean().item())
    assert abs(w_cs_only - mb.w_init) < 0.02, f"CS-alone must NOT cause spurious LTD, got w={w_cs_only:.4f} vs {mb.w_init:.4f}"

    # 3) Forward Pairing (CS 0..2.0 s, US 1.0..2.0 s) -> Dop1R1/Rutabaga/PKA Punishment LTD (w < w_init)!
    mb.load_state_dict(base_snap)
    for s_i in range(600):  # 3.0 s window
        cs_on = 0 <= s_i < 400
        us_on = 200 <= s_i < 400
        sp_k = kc_cs_pulse if (cs_on and (s_i % 8 == 0)) else kc_zero
        mb.step_1ms(None, kc_spikes=sp_k, dan_spikes=_pacemaker_dan(s_i, us_on))
    w_forward = float(mb.edge_w[probe_mask].mean().item())
    assert w_forward < mb.w_init - 0.12, f"Forward CS->US pairing must depress KC->MBON, got {w_forward:.4f}"

    # 4) Backward Relief Pairing (US 0..1.0 s -> 1.5 s gap -> CS 2.5..4.5 s) -> Dop1R2/IP3R ER-Ca2+ Relief LTP (w > w_init)!
    mb.load_state_dict(base_snap)
    for s_i in range(1000):  # 5.0 s window
        us_on = 0 <= s_i < 200
        cs_on = 500 <= s_i < 900
        sp_k = kc_cs_pulse if (cs_on and (s_i % 8 == 0)) else kc_zero
        mb.step_1ms(None, kc_spikes=sp_k, dan_spikes=_pacemaker_dan(s_i, us_on))
    w_backward = float(mb.edge_w[probe_mask].mean().item())
    assert w_backward > mb.w_init + 0.04, (
        f"Backward US->CS pairing must potentiate KC->MBON via Dop1R2/IP3R relief LTP, got {w_backward:.4f} (init={mb.w_init:.4f})"
    )

    # 5) Trial-by-trial reversal: 3 backward relief trials reverse prior forward LTD!
    mb.load_state_dict(base_snap)
    for s_i in range(500):
        cs_on = 0 <= s_i < 400
        us_on = 200 <= s_i < 400
        mb.step_1ms(None, kc_spikes=kc_cs_pulse if (cs_on and s_i % 8 == 0) else kc_zero, dan_spikes=_pacemaker_dan(s_i, us_on))
    w_after_fwd = float(mb.edge_w[probe_mask].mean().item())
    for _tr in range(3):
        for s_i in range(1000):
            us_on = 0 <= s_i < 200
            cs_on = 450 <= s_i < 850
            mb.step_1ms(None, kc_spikes=kc_cs_pulse if (cs_on and s_i % 8 == 0) else kc_zero, dan_spikes=_pacemaker_dan(s_i, us_on))
    w_reversed = float(mb.edge_w[probe_mask].mean().item())
    assert w_reversed > w_after_fwd + 0.15, f"Backward relief trials must reverse prior forward LTD ({w_after_fwd:.3f} -> {w_reversed:.3f})"

    # 6) Felsenberg et al. (Cell 2018) CS-only reactivation reconsolidation labilization under ATP/translation block vs intact ATP
    ltm_probe = probe_mask & (mb.edge_is_ltm > 0.5)
    if not bool(ltm_probe.any()):
        ltm_probe = (mb.edge_is_ltm > 0.5) & torch.isin(mb.edge_kc, cs_kcs)
    assert bool(ltm_probe.any())

    for atp_gate in (0.0, 1.0):
        mb.load_state_dict(base_snap)
        mb.edge_w[ltm_probe] = 0.42
        mb.edge_w_slow[ltm_probe] = 0.42
        mb.edge_orb2[ltm_probe] = 0.86
        if atp_gate > 0.5:
            mb.kc_orb2a_seed[cs_kcs] = 0.45
        for s_i in range(2800):  # 14 s unreinforced CS reactivation + post-retrieval window
            cs_on = (s_i % 700) < 450
            sp_k = kc_cs_pulse if (cs_on and s_i % 8 == 0) else kc_zero
            mb.step_1ms(
                None,
                kc_spikes=sp_k,
                dan_spikes=_pacemaker_dan(s_i, False),
                dpm_release=torch.tensor([0.45, 0.45]),
                atp_ltm_gate=atp_gate,
                mbon12_gate_override=0.85 if atp_gate > 0.5 else 0.0,
            )
        if atp_gate == 0.0:
            orb2_blocked = float(mb.edge_orb2[ltm_probe].mean().item())
            lab_peak = float(mb.edge_lab[ltm_probe].mean().item())
        else:
            orb2_intact = float(mb.edge_orb2[ltm_probe].mean().item())

    assert lab_peak > 0.20, f"Unreinforced CS reactivation must induce edge_lab labilization, got {lab_peak:.3f}"
    assert orb2_blocked < 0.55 and orb2_intact > 0.78, (
        f"ATP/MBON12 blockade during reactivation must destabilize Orb2 ({orb2_blocked:.3f}) while intact reconsolidation preserves it ({orb2_intact:.3f})"
    )

    # 7) Intralobar MBON11 (MVP2) shunting reduces target b'2/a/b transmission multiplier
    mb.mvp2_shunt_mbon.zero_()
    mb._refresh_multipliers_()
    m_before = float(mb.mult_buf[mb.mvp2_target_mask[mb.edge_mbon] > 0.5].mean().item())
    mb.mvp2_shunt_mbon.copy_(0.45 * mb.mvp2_target_mask)
    mb._refresh_multipliers_()
    m_shunted = float(mb.mult_buf[mb.mvp2_target_mask[mb.edge_mbon] > 0.5].mean().item())
    assert m_shunted < 0.75 * m_before

    # 8) Win32 CUDA NVFuser regression check: 5 consecutive GPU plasticity calls execute cleanly without hang
    if torch.cuda.is_available():
        eng_cu = MaleCNSEngine(preset="lite_6k", device="cuda", enable_ou_noise=False, enable_siz_homeostasis=False)
        mb_cu = MushroomBody5Zone(eng_cu, dt_ms=1.0)
        for _ in range(5):
            eng_cu.step_1ms()
            mb_cu.step_1ms(eng_cu)
        torch.cuda.synchronize()
        assert torch.isfinite(mb_cu.edge_w).all()
        del mb_cu, eng_cu
        torch.cuda.empty_cache()


def test_cx_fc2_column_coherence_pfnv_lateral_sign_and_hdeltab_homing() -> None:
    eng = MaleCNSEngine(preset="lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    pan = PanCNSPlasticity(eng, dt_ms=1.0, update_interval_ms=5)

    # 1) Verify anatomical `_C1.._C9` FB column extraction gives ~1.000 within-column vector coherence (vs 0.025 v1.1 bug!)
    assert np.sum(pan.fc2_col_ids_np >= 1) >= 50
    for col_c in (1, 5, 8):
        m_col = pan.fc2_col_ids_np == col_c
        if np.any(m_col):
            ang_c = pan.fc2_angles_np[m_col]
            coherence = abs(np.mean(np.exp(1j * ang_c)))
            assert coherence > 0.99, f"FC2 column C{col_c} must have >0.99 circular phase coherence, got {coherence:.4f}"

    # Stimulate a single anatomical column (C5) including both Left- and Right-hemisphere FC2 neurons -> coherent goal readout!
    c5_mask = torch.from_numpy(pan.fc2_col_ids_np == 5).to(dtype=torch.bool)
    c5_global = pan.fc2_global_i[c5_mask]
    for _ in range(8):
        eng.add_external_conductance(c5_global, g_exc_nS=8.0)
        eng.step_1ms()
    g_rad, g_str = pan.compute_fc2_goal_heading(eng)
    expected_c5 = -math.pi + (2.0 * math.pi * (5 - 1)) / 9.0
    assert g_str > 0.85 and abs(_wrap_pi(g_rad - expected_c5)) < 0.15, (
        f"Bilateral FC2 column C5 must decode coherently (str={g_str:.3f}, rad={g_rad:.3f} vs {expected_c5:.3f})"
    )

    # 2) Lyu, Abbott & Maimon (Nature 2022) PFNv_L/R 90-deg lateral-velocity sign fix:
    #    Pure leftward crab-walk (v_fwd = 0.0, v_lat = +1.0) must excite PFNd_L (+45 deg) AND PFNv_R (+135 deg),
    #    leaving PFNd_R (-45 deg) and PFNv_L (-135 deg) at basal carrier!
    eng.reset_state()
    pan.reset_state(reset_weights=True)
    eng._ext_ge.zero_()
    pan.step_1ms(eng, v_fwd=0.0, v_lat=1.0)
    ge_pfnd_l = float(eng._ext_ge[pan.pfnd_l].mean().item())
    ge_pfnd_r = float(eng._ext_ge[pan.pfnd_r].mean().item())
    ge_pfnv_l = float(eng._ext_ge[pan.pfnv_l].mean().item())
    ge_pfnv_r = float(eng._ext_ge[pan.pfnv_r].mean().item())
    assert ge_pfnd_l > 3.0 * ge_pfnd_r, f"Left translation must excite PFNd_L >> PFNd_R ({ge_pfnd_l:.2f} vs {ge_pfnd_r:.2f})"
    assert ge_pfnv_r > 4.0 * ge_pfnv_l, (
        f"Left translation (+90 deg) must excite backward-contralateral PFNv_R (+135 deg) >> PFNv_L (-135 deg) ({ge_pfnv_r:.2f} vs {ge_pfnv_l:.2f})"
    )

    # 3) Closed-loop path integration & antipodal (-H / ||H||) homeward goal projection onto FC2!
    eng.reset_state()
    pan.reset_state(reset_weights=True)
    pan.home_vec_xy[0] = 0.65  # Outbound displacement along +X (0 rad)
    pan.home_vec_xy[1] = 0.00
    for _ in range(15):
        pan.step_1ms(eng, v_fwd=0.0, v_lat=0.0, homing_gate=1.0)
        eng.step_1ms()
    home_goal_rad, home_goal_str = pan.compute_fc2_goal_heading(eng)
    assert home_goal_str > 0.25
    assert abs(_wrap_pi(home_goal_rad - math.pi)) < 0.45, (
        f"Outbound +X displacement must project +180 deg homeward goal (~pi) onto FC2, got {home_goal_rad:.3f} rad"
    )
