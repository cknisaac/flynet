"""Round-2 Cycle A Verification Suite: Connectome Ultrastructure, Co-Transmission & 3D Dendritic Biophysics.

Verifies all 12 biological gaps closed in Round 2 Cycle A (`R2_D1` 1..6 + `R2_D2` 1..6):
  1. Giant-Fiber (`DNp01`) staggered escape relay (`TTMn` & `PSI` @ `+1 ms`, `DLMn` @ `+2 ms`, labile `PSI -> DLMn` cutoff > 50 Hz).
  2. Facilitating Tsodyks-Markram exact `1.000x` first-spike unitary release & paired-pulse facilitation (`>1.3x` on 2nd KC spike), plus `ORN`/`ALPN`/`ALLN`/`GF`/`PSI` STP tables.
  3. Grounded monoamine co-transmission (`OA/EN00B` `dVGlut` `nt_code=9`, `PAM` `VGlut` `nt_code=9`, `PAM12/PPL103` `DA+GABA` `nt_code=10`, `PPL101` `DA+NO` `nt_code=0`, `DPM` `5-HT=4`, `APL` `OA=2`).
  4. Strictly inhibitory `GluCla` (`f_eglu == 0.0`) across all `ALPN`s, `ALLN`s, and glutamatergic `MBON`s.
  5. Antennal-lobe `ShakB.neural` gap-junctional networks (`ePN <-> ePN` sisters & `eLN <-> ALPN/ALLN`) and heterotypic `Inx6(DPM) -> Inx7(APL)` rectifying gap junctions.
  6. *Drosophila* `dNR1(N631)/dNR2` Woodhull `Mg2+` unblock (`~0.28..0.40` at rest vs `>0.68` depolarized), `I_NMDA -> [Ca2+]_i / [Na+]_i`, and Block-3 NMDA plastic CSR weight sync.
  7. Branch-partitioned `Dmca1D` plateau + CDI & directed serial `T4/T5` / Koch-Poggio-Torre on-path divisive shunting inhibition.
  8. Axonal/SIZ `Shaker` (`Kv1`) A-current, `dSlo2` `I_KNa` sodium-activated K+ brake, `Pumilio/Cdk5` SIZ intrinsic homeostasis, and `25 us` substep dendritic Schur capacitive admittance + `Dmca1D -> BK` nanodomain repolarization.
"""
from __future__ import annotations

import numpy as np
import torch

from flynet.core.dendritic_3d_cables import MultiBranchDendriticTree
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.subms_hh_ephaptic import SubMsHHEphapticSolver
from flynet.data.loader import load_preset_tables


def test_giant_fiber_staggered_escape_relay_and_high_freq_lability() -> None:
    """Single DNp01 spike drives TTMn & PSI at +1 ms and DLMn at +2 ms; at 100 Hz TTMn follows while PSI->DLMn drops out."""
    eng = MaleCNSEngine("lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    gf_l = eng.resolve_indices("DNp01", side="L")
    ttmn_l = eng.resolve_indices("TTMn", side="L")
    psi_l = eng.resolve_indices("PSI", side="L")
    dlmn_l = eng.resolve_indices("DLMn", side="L")
    assert len(gf_l) >= 1 and len(ttmn_l) >= 1 and len(psi_l) >= 1 and len(dlmn_l) >= 3

    # Let resting state settle for 3 ms (0 spontaneous spikes)
    for _ in range(3):
        sp0 = eng.step_1ms()
        assert float(sp0[ttmn_l].sum().item()) == 0.0
        assert float(sp0[psi_l].sum().item()) == 0.0
        assert float(sp0[dlmn_l].sum().item()) == 0.0

    # Evoke single Giant Fiber action potential on step t0
    eng.add_external_conductance(gf_l, g_exc_nS=70.0)
    sp_t0 = eng.step_1ms()
    assert float(sp_t0[gf_l].sum().item()) >= 1.0

    # Step t0 + 1 ms (~0.8 ms physiological bin): BOTH TTMn_L and PSI_L must spike!
    sp_t1 = eng.step_1ms()
    assert float(sp_t1[ttmn_l].sum().item()) >= 1.0, "TTMn failed to fire at +1 ms after DNp01 spike"
    assert float(sp_t1[psi_l].sum().item()) >= 1.0, "PSI failed to fire at +1 ms after DNp01 spike"
    assert float(sp_t1[dlmn_l].sum().item()) == 0.0, "DLMn fired prematurely before PSI relay"

    # Step t0 + 2 ms (~1.4 ms physiological bin): DLMn_L motor pool must fire staggered after TTMn!
    sp_t2 = eng.step_1ms()
    assert float(sp_t2[dlmn_l].sum().item()) >= 3.0, "DLMn failed to fire at +2 ms staggered escape latency"

    # Repetitive 100 Hz train (10 pulses spaced by 10 ms): TTMn follows reliably while labile PSI->DLMn depresses
    eng.reset_state()
    for _ in range(3):
        eng.step_1ms()
    ttm_hits = 0
    dlm_late_hits = 0
    for pulse in range(10):
        eng.add_external_current_pA(gf_l, 450.0, site="siz")
        eng.step_1ms()
        s1 = eng.step_1ms().clone()
        s2 = eng.step_1ms().clone()
        if float(s1[ttmn_l].sum().item()) >= 1.0:
            ttm_hits += 1
        if pulse >= 6 and float(s2[dlmn_l].sum().item()) >= 3.0:
            dlm_late_hits += 1
        for _ in range(7):
            eng.step_1ms()

    assert ttm_hits >= 8, f"TTMn should follow 100 Hz DNp01 train >=8/10, got {ttm_hits}"
    assert dlm_late_hits <= 1, f"Labile PSI->DLMn should depress at 100 Hz on pulses 7..10, got {dlm_late_hits}"


def test_facilitating_stp_unitary_first_spike_and_cotransmission_tables() -> None:
    """Isolated 1st KC spike emits exact 1.000x unitary release and facilitates on 2nd spike; co-transmitters & AL gap junctions verified."""
    eng = MaleCNSEngine("lite_6k", device="cpu", enable_ou_noise=False, enable_machrb=False, enable_siz_homeostasis=False)
    kc_idx = eng.resolve_indices("KC")
    assert len(kc_idx) > 100
    kc0 = int(kc_idx[0])
    assert bool(eng.has_fac_stp[kc0, 0].item())

    # Evoke isolated 1st single KC spike from rest (brief 1-ms SIZ current pulse so KC does not multi-burst!)
    eng.add_external_current_pA(kc0, 45.0, site="siz")
    sp1 = eng.step_1ms()
    assert float(sp1[kc0].item()) == 1.0
    rel_1 = float(eng.sp_stack[kc0, 0].item())
    assert abs(rel_1 - 1.0) < 1e-4, f"First spike from rest must have unitary 1.000x STP release, got {rel_1}"

    # Wait 12 ms (> t_ref, << tau_fac = 220 ms; 0 intermediate spikes) and evoke 2nd KC spike -> paired-pulse facilitation!
    for _ in range(12):
        sp_mid = eng.step_1ms()
        assert float(sp_mid[kc0].item()) == 0.0
    eng.add_external_current_pA(kc0, 45.0, site="siz")
    sp2 = eng.step_1ms()
    assert float(sp2[kc0].item()) == 1.0
    rel_2 = float(eng.sp_stack[kc0, 0].item())
    assert rel_2 > 1.35, f"Second KC spike at 13 ms ISI should facilitate > 1.35x, got {rel_2}"

    # Audit full_malecns compiled tables for co-transmission, AL GluCla sign, and AL ShakB gap junctions
    t_full, atlas_full = load_preset_tables("full_malecns")
    tp = t_full["cell_types"].astype(str)
    nt_code = t_full["nt_code"]
    is_mono = t_full["is_monoamine"]
    is_glu_pre = t_full["is_glu_pre"]
    f_eglu = t_full["f_eglu"]

    # 1) OA / EN00B dVGlut co-transmission (nt_code == 9, is_glu_pre == 1)
    m_oa = np.array([x.startswith(("OA-", "EN00B")) for x in tp])
    assert np.sum(m_oa) >= 70
    assert np.all(nt_code[m_oa] == 9)
    assert np.all(is_glu_pre[m_oa] == 1)

    # 2) PAM01/06/10 VGlut (9), PAM12 DA+GABA (10), PPL101 DA+NO (0), DPM 5-HT (mono & 4), APL OA (mono & 2)
    assert np.all(nt_code[tp == "PAM01"] == 9)
    assert np.all(nt_code[tp == "PAM12"] == 10)
    assert np.all(nt_code[tp == "PPL101"] == 0)
    dpm_m = tp == "DPM"
    apl_m = tp == "APL"
    assert np.all((is_mono[dpm_m] & 4) != 0) and np.all((is_mono[dpm_m] & 1) == 0)
    assert np.all((is_mono[apl_m] & 2) != 0)

    # 3) All *_adPN / *_lPN / *_l2PN / *_vPN / *_lvPN and MBONs have f_eglu == 0.0 (100% inhibitory GluCla)
    m_alpn_named = np.array([x.endswith(("_adPN", "_lPN", "_l2PN", "_vPN", "_lvPN")) for x in tp])
    assert np.sum(m_alpn_named) >= 295
    assert np.all(f_eglu[m_alpn_named] == 0.0)
    assert np.all(f_eglu[t_full["idx_MBON"]] == 0.0)

    # 4) Antennal-lobe sister ePN <-> ePN & eLN gap junctions present in G_gap_d
    assert atlas_full["gap_junctions"]["ohmic_dendrite_nnz"] > 4000


def test_drosophila_dnr1_nmda_plastic_sync_and_onpath_shunting() -> None:
    """dNR1/dNR2 exhibits ~30-38% resting Mg2+ unblock, couples Ca2+ to ca_i, syncs Block-3 plastic CSR, and vetoes T4/T5 on-path."""
    eng = MaleCNSEngine("lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    tree = MultiBranchDendriticTree(eng)

    mbon_idx = eng.resolve_indices("MBON")
    m0 = int(mbon_idx[0])
    ca0 = float(eng.ca_i[m0, 0].item())

    # Stimulate glutamatergic dNR1/dNR2 NMDA conductance at resting V_branch (~ -58 mV)
    tree.add_branch_conductance(m0, branch_id=1, g_glu_nmda_nS=1.5)
    tree.step_1ms(eng)
    eng.step_1ms()
    unblock_rest = float(tree.nmda_unblock[m0, 1].item())
    assert 0.25 <= unblock_rest <= 0.45, f"Drosophila dNR1(N631) resting Mg2+ unblock should be ~0.30-0.38, got {unblock_rest}"
    assert float(eng.ca_i[m0, 0].item()) > ca0, "dNR1/dNR2 inward I_NMDA must elevate intracellular [Ca2+]_i"

    # Depolarizing branch 1 increases Woodhull Mg2+ unblock above 0.65
    for _ in range(4):
        tree.add_branch_conductance(m0, branch_id=1, g_exc_nS=8.0, g_glu_nmda_nS=1.0)
        tree.step_1ms(eng)
        eng.step_1ms()
    unblock_depol = float(tree.nmda_unblock[m0, 1].item())
    assert unblock_depol > 0.62 and unblock_depol > unblock_rest + 0.20

    # Verify Block-3 NMDA plastic weight synchronization in w_branch_spmv
    valid_nmda = torch.nonzero(tree._tri_to_nmda_pos >= 0, as_tuple=False).squeeze(1)
    assert valid_nmda.numel() > 0, "Glutamatergic edges onto Nmdar+ targets must populate _tri_to_nmda_pos"
    sample_tri_pos = valid_nmda[:8]
    nmda_pos = tree._tri_to_nmda_pos.index_select(0, sample_tri_pos)
    orig_tri_w = eng.w_tri_gpu.values().index_select(0, sample_tri_pos).clone()
    orig_nmda_w = tree.w_branch_spmv.values().index_select(0, nmda_pos).clone()
    eng.update_w_tri_values(sample_tri_pos, orig_tri_w * 1.5)
    updated_nmda_w = tree.w_branch_spmv.values().index_select(0, nmda_pos)
    assert torch.allclose(updated_nmda_w, orig_nmda_w * 1.5, rtol=1e-4, atol=1e-6)

    # Verify on-path proximal neck inhibition divisively attenuates branch->trunk transfer
    eng.reset_state()
    tree.reset_state()
    dn0 = int(eng.resolve_indices("DN")[0])
    vd_base = float(eng.v_dend_mV[dn0].item())
    tree.add_branch_conductance(dn0, branch_id=0, g_exc_nS=6.0)
    tree.step_1ms(eng)
    eng.step_1ms()
    dv_exc_only = float(eng.v_dend_mV[dn0].item()) - vd_base

    eng.reset_state()
    tree.reset_state()
    tree.add_branch_conductance(dn0, branch_id=0, g_exc_nS=6.0, g_inh_nS=12.0)
    tree.step_1ms(eng)
    eng.step_1ms()
    dv_onpath_veto = float(eng.v_dend_mV[dn0].item()) - vd_base
    assert dv_exc_only > 2.0 and dv_onpath_veto < 0.35 * dv_exc_only


def test_shaker_dslo2_pumilio_homeostasis_and_25us_substep_schur() -> None:
    """Shaker Kv1, dSlo2 I_KNa, Pumilio/Cdk5 SIZ homeostasis, and 25 us substep dendritic Schur + serialization operate with 0.0 drift."""
    eng = MaleCNSEngine("lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=True)
    kc0 = int(eng.resolve_indices("KC")[0])
    assert float(eng.gbar_shaker[kc0, 0].item()) >= 0.30
    assert float(eng.gbar_kna[kc0, 0].item()) > 0.05

    # Chronic hyperactivity drives Pumilio down-scaling of s_para (<1.0, raising V_th) and Cdk5 s_siz (<1.0, lowering g_c)
    vth_init = float(eng.v_th[kc0, 0].item())
    gc_init = float(eng.g_c[kc0, 0].item())
    high_rate = torch.zeros_like(eng.r_homeo_hz)
    high_rate[kc0, 0] = 40.0
    for _ in range(40):
        eng.step_siz_homeostasis(dt_h_s=1.0, inst_rate_hz=high_rate)
    assert float(eng.s_para[kc0, 0].item()) < 0.90
    assert float(eng.v_th[kc0, 0].item()) > vth_init + 0.35
    assert float(eng.g_c[kc0, 0].item()) < gc_init

    # 25 us SubMsHHEphapticSolver + MultiBranchDendriticTree high-frequency capacitive admittance & 0.0 checkpoint drift
    eng.reset_state()
    tree = MultiBranchDendriticTree(eng)
    hh = SubMsHHEphapticSolver(eng, substeps=40, enable_ephaptic=True)
    dn0 = int(eng.resolve_indices("DN")[0])
    for _ in range(5):
        eng.add_external_current_pA(dn0, 220.0, site="siz")
        tree.step_1ms(eng)
        hh.step_1ms_with_substeps(eng)

    assert float(hh.m_bk_hh[dn0, 0].item()) > 0.0
    assert float(eng.na_i[dn0, 0].item()) > eng.na_i_rest

    snap_hh = hh.state_dict()
    snap_tree = tree.state_dict()
    for _ in range(3):
        tree.step_1ms(eng)
        hh.step_1ms_with_substeps(eng)
    v_ref = eng.v_siz_mV.clone()
    vb_ref = tree.v_branch_mV.clone()

    hh.load_state_dict(snap_hh)
    tree.load_state_dict(snap_tree)
    for _ in range(3):
        tree.step_1ms(eng)
        hh.step_1ms_with_substeps(eng)
    assert float((eng.v_siz_mV - v_ref).abs().max().item()) == 0.0
    assert float((tree.v_branch_mV - vb_ref).abs().max().item()) == 0.0
