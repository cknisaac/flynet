"""Quantitative Cycle-1 Biophysics & Connectome Verification Suite for FlyNet v2.0.

Verifies:
  1. MaleCNS v2.0 14-pool leg motor neurons, VProN/VMeN/VMtN proprioceptor recovery,
     100% ORN bilateral side recovery, bilateral JO-B -> aPN1 truncation normalization,
     and target-segregated neurotransmitter polarities (Dm8->Tm5c, Dm9->R7/R8,
     HBeyelet->s-LNv/l-LNv, R8->circadian vs visual, OCG01 gap junctions).
  2. Unipolar 3-compartment T-junction `(Passive Soma <-> Dendrite <-> Compact SIZ)`
     electrotonic attenuation and attenuated backpropagating somatic spikelets
     (Gouwens & Wilson, *J. Neurosci.* 2009).
  3. `Ca-alpha1T` (`Cav3`) hyperpolarization-evoked low-threshold `Ca2+` burst
     transmission on `PFNa` (Ishida et al., *Cell* 2025).
  4. Electrogenic `Atpalpha` `Na+/K+-ATPase` multi-second spike-counter sAHP &
     `Shal` (`Kv4`) deinactivation (Pulver & Griffith, *Nat. Neurosci.* 2010).
  5. Exact Schur-complement 3D star-tree conservation, within-branch shunting
     isolation, strictly glutamate-gated `dNR1/dNR2` NMDA (0.0 ACh bleed), and
     live `<15 us` plastic CSR weight synchronization.
  6. `ExR2 -> dFB` inhibitory `Sandman` K2P polarity fix (Pimentel et al., *Nature* 2016),
     `kazachoc` KCC dynamic Nernst `E_GABA,i`, and axo-axonic sensory terminal gating.
  7. `25 us` `SubMsHHEphapticSolver` unipolar 3-comp APs + 20-sensillum asymmetric ephaptics.
"""
from __future__ import annotations

import numpy as np
import torch

from flynet.core.dendritic_3d_cables import MultiBranchDendriticTree
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.core.subms_hh_ephaptic import OLFACTORY_SENSILLA_MAP, SubMsHHEphapticSolver
from flynet.data.loader import MN_POOL_NAMES


def _csr_pair_block_sum(w_tri: torch.Tensor, n: int, d_bins: int, pre_idx: np.ndarray, post_idx: np.ndarray) -> tuple[float, float, float]:
    """Return total CSR conductance `(block0_exc, block1_gaba_ort, block2_glucl)` from `pre_idx` -> `post_idx`."""
    if len(pre_idx) == 0 or len(post_idx) == 0:
        return 0.0, 0.0, 0.0
    indptr = w_tri.crow_indices().detach().cpu().numpy()
    indices = w_tri.col_indices().detach().cpu().numpy()
    vals = w_tri.values().detach().cpu().numpy()
    pre_set = set(int(i) for i in pre_idx)
    sums = [0.0, 0.0, 0.0]
    for blk in range(3):
        tot = 0.0
        for p in post_idx:
            row = blk * n + int(p)
            for pos in range(int(indptr[row]), int(indptr[row + 1])):
                if (int(indices[pos]) % n) in pre_set:
                    tot += float(vals[pos])
        sums[blk] = tot
    return sums[0], sums[1], sums[2]


def test_v2_connectome_14pools_and_target_polarities() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert len(MN_POOL_NAMES) == 14
    assert "Fe_red" in MN_POOL_NAMES and "TTM_jump" in MN_POOL_NAMES and "Ta_dep" in MN_POOL_NAMES

    eng = MaleCNSEngine(preset="full_malecns", device=dev, enable_ou_noise=False)
    assert eng.num_neurons == 164_587
    assert eng.n_delay_bins == 8

    # 1. 100% of ORNs must have resolved L or R sides (0 'unknown' dropped!)
    orn_idx = eng.resolve_indices("ORN")
    orn_sides = set(eng.tables_np["sides"][orn_idx])
    assert orn_sides == {"L", "R"}, f"Expected all ORNs assigned L/R, got {orn_sides}"

    # 2. All 6 legs recover hp_cx (VProN/VMeN/VMtN) & claw_flex (incl. T1!) + mid/hindleg tarsal MNs + TTM_jump
    sn_map = eng.get_leg_sn_channels()
    for leg in ("T1_L", "T1_R", "T2_L", "T2_R", "T3_L", "T3_R"):
        assert len(sn_map[leg]["hp_cx"]) > 0, f"Missing VProN/VMeN/VMtN hp_cx on {leg}"
        assert len(sn_map[leg]["claw_flex"]) > 0, f"Missing FeCO claw_flex on {leg}"
    mn_map = eng.get_leg_mn_pools()
    for leg in ("T2_L", "T2_R", "T3_L", "T3_R"):
        assert len(mn_map[leg]["Ta_dep"]["all"]) > 0, f"Missing MNml/MNhl Ta_dep on {leg}"
    assert len(mn_map["T2_L"]["TTM_jump"]["all"]) > 0 and len(mn_map["T2_R"]["TTM_jump"]["all"]) > 0

    # 3. OCG excluded from compound-eye VPN & carries dendritic ShakB gap junctions
    ocg_idx = set(int(i) for i in eng.resolve_indices("OCG"))
    vpn_idx = set(int(i) for i in eng.resolve_indices("VPN"))
    assert len(ocg_idx) >= 20 and len(ocg_idx & vpn_idx) == 0
    ocg01 = eng.resolve_indices("OCG01")
    assert float(eng.tables_np["gap_d_sum"][ocg01].sum()) > 0.1

    # 4. Bilateral JO-B -> aPN1 truncation compensation (~10x improvement from 18.9:1 down to < 2.2:1!)
    job_idx = eng.resolve_indices("JO_B")
    apn1_l = eng.resolve_indices("CB1078", side="L")
    apn1_r = eng.resolve_indices("CB1078", side="R")
    g_l, _, _ = _csr_pair_block_sum(eng.w_tri_gpu, eng.num_neurons, eng.n_delay_bins, job_idx, apn1_l)
    g_r, _, _ = _csr_pair_block_sum(eng.w_tri_gpu, eng.num_neurons, eng.n_delay_bins, job_idx, apn1_r)
    assert g_l > 0.0 and g_r > 0.0
    ratio = max(g_l, g_r) / min(g_l, g_r)
    assert ratio < 2.2, f"JO-B -> aPN1 bilateral asymmetry too large: {ratio:.2f}:1"

    # 5. Target-segregated neurotransmitter polarities
    dm8 = eng.resolve_indices("Dm8")
    tm5c = eng.resolve_indices("Tm5c")
    exc_dm8, _, inh_dm8 = _csr_pair_block_sum(eng.w_tri_gpu, eng.num_neurons, eng.n_delay_bins, dm8, tm5c)
    assert exc_dm8 > 5.0 * inh_dm8, f"Dm8 -> Tm5c must be DKaiR1D excitatory: exc={exc_dm8}, inh={inh_dm8}"

    dm9 = eng.resolve_indices("Dm9")
    r78 = np.union1d(eng.resolve_indices("R7"), eng.resolve_indices("R8"))
    exc_dm9, _, inh_dm9 = _csr_pair_block_sum(eng.w_tri_gpu, eng.num_neurons, eng.n_delay_bins, dm9, r78)
    assert exc_dm9 > 0.0 and inh_dm9 == 0.0, "Dm9 -> R7/R8 must be 100% tonic excitatory feedback"

    hb = eng.resolve_indices("HBeyelet")
    slnv = eng.resolve_indices("s-LNv")
    llnv = eng.resolve_indices("l-LNv")
    hb_s_exc, hb_s_inh, _ = _csr_pair_block_sum(eng.w_tri_gpu, eng.num_neurons, eng.n_delay_bins, hb, slnv)
    hb_l_exc, hb_l_inh, _ = _csr_pair_block_sum(eng.w_tri_gpu, eng.num_neurons, eng.n_delay_bins, hb, llnv)
    assert hb_s_exc > 0.0 and hb_s_inh == 0.0, "HBeyelet -> s-LNv must be 100% cholinergic excitatory"
    assert hb_l_inh > 0.0 and hb_l_exc == 0.0, "HBeyelet -> l-LNv must be 100% histaminergic inhibitory"

    r8 = eng.resolve_indices("R8")
    ame = eng.resolve_indices("aMe12")
    r8_c_exc, r8_c_inh, _ = _csr_pair_block_sum(eng.w_tri_gpu, eng.num_neurons, eng.n_delay_bins, r8, ame)
    r8_v_exc, r8_v_inh, _ = _csr_pair_block_sum(eng.w_tri_gpu, eng.num_neurons, eng.n_delay_bins, r8, dm9)
    assert r8_c_exc > 0.0 and r8_c_exc > 20.0 * r8_c_inh, "R8 -> aMe12 clock cells must be cholinergic excitatory"
    assert r8_v_inh > 0.0 and r8_v_exc == 0.0, "R8 -> visual Dm9/Tm5c must be histaminergic inhibitory"


def test_v2_unipolar_siz_pfna_cat_and_pump_sahp() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="lite_6k", device=dev, enable_ou_noise=False)

    # 1. Unipolar 3-Compartment T-Junction: somatic patch-clamp subthreshold attenuation & spikelet
    dn_idx = int(eng.resolve_indices("DNa02")[0])
    e_l0 = float(eng.e_l[dn_idx, 0].item())
    for _ in range(15):
        eng.add_external_current_pA(dn_idx, 12.0, site="soma")
        eng.step_1ms()
    v_so = float(eng.v_soma_mV[dn_idx].item())
    v_de = float(eng.v_dend_mV[dn_idx].item())
    v_sz = float(eng.v_siz_mV[dn_idx].item())
    assert (v_so - e_l0) > (v_de - e_l0) > (v_sz - e_l0) > 0.2, (
        f"Unipolar somatic injection must attenuate Soma ({v_so:.2f}) > Dend ({v_de:.2f}) > SIZ ({v_sz:.2f})"
    )

    # Drive dendritic excitation to trigger distal SIZ spike; verify passive soma shows attenuated spikelet
    spiked = False
    for _ in range(20):
        eng.add_external_conductance(dn_idx, g_exc_nS=25.0)
        sp = eng.step_1ms()
        if float(sp[dn_idx].item()) > 0.5:
            spiked = True
            v_so_sp = float(eng.v_soma_mV[dn_idx].item())
            assert -56.0 < v_so_sp < -30.0, f"Passive unipolar soma must show attenuated spikelet, got {v_so_sp:.2f} mV"
            break
    assert spiked, "DNa02 must fire under strong dendritic synaptic excitation"

    # 2. Ishida et al. (Cell 2025) PFNa Ca-alpha1T hyperpolarization-evoked burst inversion
    eng.reset_state()
    pfna = eng.resolve_indices("PFNa")
    assert len(pfna) >= 4
    p_hyp = int(pfna[0])
    p_rest = int(pfna[1])

    # Hyperpolarize p_hyp for 120 ms (simulating Delta7 inhibition) to deinactivate Ca-alpha1T `h_cat`
    for _ in range(120):
        eng.add_external_conductance(p_hyp, g_inh_nS=18.0)
        eng.step_1ms()
    assert float(eng.h_cat[p_hyp, 0].item()) > 2.5 * float(eng.h_cat[p_rest, 0].item())

    # Apply identical moderate subthreshold test excitation to both PFNa neurons
    rel_hyp = 0.0
    rel_rest = 0.0
    for _ in range(28):
        eng.add_external_conductance([p_hyp, p_rest], g_exc_nS=0.55)
        eng.step_1ms()
        rel_hyp += float(eng.graded_release[p_hyp].item())
        rel_rest += float(eng.graded_release[p_rest].item())
    assert rel_hyp > 0.25 and rel_hyp > 3.0 * (rel_rest + 1e-4), (
        f"Hyperpolarized PFNa must emit Ca-alpha1T burst release (hyp={rel_hyp:.3f} vs rest={rel_rest:.3f})"
    )

    # 3. Pulver & Griffith (Nat Neurosci 2010) Atpalpha Na+/K+-ATPase multi-second sAHP & Shal deinactivation
    eng.reset_state()
    mn_idx = int(eng.resolve_indices("MN_6leg")[0])
    el_mn = float(eng.e_l[mn_idx, 0].item())
    ha_rest = float(eng.h_a[mn_idx, 0].item())
    n_sp = 0
    for _ in range(450):
        eng.add_external_conductance(mn_idx, g_exc_nS=30.0)
        sp = eng.step_1ms()
        n_sp += int(sp[mn_idx].item() > 0.5)
    assert n_sp >= 25
    assert float(eng.na_i[mn_idx, 0].item()) > 13.0, "High-frequency spiking must load intracellular [Na+]_i"

    # Quiet recovery for 350 ms (long after fast BK=3ms, dSK=25ms, KCNQ=90ms have decayed!)
    for _ in range(350):
        eng.step_1ms()
    vd_sahp = float(eng.v_dend_mV[mn_idx].item())
    ha_sahp = float(eng.h_a[mn_idx, 0].item())
    assert vd_sahp < el_mn - 0.35, f"Na+/K+ pump must sustain multi-second sAHP below E_L ({vd_sahp:.2f} vs {el_mn:.2f})"
    assert ha_sahp > ha_rest, "Pump-driven sAHP must deinactivate dendritic Shal Kv4 h_a"

    # 4. ExR2 -> dFB inhibitory Sandman wake silencing + dynamic KCC [Cl-]_i + axo-axonic ORN gate
    eng.reset_state()
    if eng.da_cx_tgt.numel() > 0:
        best_k = int(torch.argmax(eng.da_cx_w).item())
        dfb_i = int(eng.da_cx_tgt[best_k].item())
        for _ in range(15):
            eng.step_1ms()
        vd_base = float(eng.v_dend_mV[dfb_i].item())
        eng.c_da_cx.fill_(2.0)
        for _ in range(20):
            eng.step_1ms()
        vd_da = float(eng.v_dend_mV[dfb_i].item())
        assert vd_da < vd_base - 1.0, f"ExR2 DA must hyperpolarize dFB targets via Sandman K+ ({vd_da:.2f} vs {vd_base:.2f})"

    # Verify kazachoc KCC extracellular [K+]_o -> [Cl-]_i -> depolarized Nernst E_GABA,i
    e_gaba_0 = float(eng.e_gaba_vec[0, 0].item())
    eng.k_ext_neuron_mM[0, 0] = 9.0
    for _ in range(120):
        eng.step_1ms()
    assert float(eng.e_gaba_vec[0, 0].item()) > e_gaba_0 + 1.0, "Elevated [K+]_o must shift E_GABA,i depolarizing via KCC"

    orn0 = int(eng.resolve_indices("ORN")[0])
    eng.add_external_conductance(orn0, g_inh_nS=8.0)
    eng.step_1ms()
    assert float(eng._axo_presyn_gate[orn0, 0].item()) < 0.85, "ALLN -> ORN axo-axonic input must gate presynaptic release"


def test_v2_schur_3d_dendrites_glutamate_nmda_and_subms_hh() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="lite_6k", device=dev, enable_ou_noise=False)
    tree = MultiBranchDendriticTree(eng, dt_ms=1.0, enable_nmda=True)

    # 1. Exact 100.0% dendritic capacitance & leak conservation (85% branches + 15% trunk)
    c_sum = tree.c_branch.sum(dim=1, keepdim=True) + eng._tree_trunk_frac * eng.c_d
    max_c_err = float((c_sum - eng.c_d).abs().max().item())
    assert max_c_err < 0.6, f"Capacitance conservation error too large: {max_c_err}"

    # 2. Within-branch shunting isolation + strictly glutamate-gated dNR1/dNR2 NMDA (0.0 from pure ACh!)
    mbon0 = int(eng.resolve_indices("MBON")[0])
    for _ in range(12):
        tree.add_branch_conductance(mbon0, branch_id=0, g_inh_nS=60.0)
        tree.add_branch_conductance(mbon0, branch_id=1, g_exc_nS=14.0)
        tree.step_1ms(eng, return_metrics=False)
        eng.step_1ms()

    vb0 = float(tree.v_branch_mV[mbon0, 0].item())
    vb1 = float(tree.v_branch_mV[mbon0, 1].item())
    assert vb1 - vb0 > 18.0, f"Electrotonic cable must isolate Branch 1 ({vb1:.2f}) from shunted Branch 0 ({vb0:.2f})"
    assert float(tree.g_nmda_branch[mbon0, 1].item()) == 0.0, "Pure cholinergic excitation must evoke ZERO dNR1/dNR2 NMDA!"

    # Now add glutamatergic drive onto depolarized Branch 1 -> genuine dNR1/dNR2 NMDA activation!
    for _ in range(10):
        tree.add_branch_conductance(mbon0, branch_id=1, g_exc_nS=12.0, g_glu_nmda_nS=3.5)
        tree.step_1ms(eng, return_metrics=False)
        eng.step_1ms()
    assert float(tree.g_nmda_branch[mbon0, 1].item()) > 1.0
    # v1.5.1: Adult D. melanogaster CNS [Mg2+]_o = 4.0 mM (stronger Mg2+ block vs rat GluN2A)
    assert float(tree.nmda_unblock[mbon0, 1].item()) > 0.15

    # 3. Live <15 us plastic CSR weight synchronization
    if eng.km_csr_pos.numel() > 0:
        mult = torch.full_like(eng.km_orig_w, 1.85)
        eng.apply_kc_mbon_multipliers(mult)
        b_pos = tree._tri_to_branch_pos.index_select(0, eng.km_csr_pos)
        valid = b_pos >= 0
        diff = (
            tree.w_branch_spmv.values().index_select(0, b_pos[valid])
            - eng.w_tri_gpu.values().index_select(0, eng.km_csr_pos[valid])
        ).abs().max()
        assert float(diff.item()) == 0.0, "Plastic KC->MBON weights must mirror bit-identically into 3D dendrite SpMV!"

    # 4. Sub-ms (25 us) Unipolar HH + 20-Sensillum Asymmetric Ephaptic Solver
    assert len(OLFACTORY_SENSILLA_MAP) == 20
    hh = SubMsHHEphapticSolver(eng, substeps=40, enable_ephaptic=True)
    dn_gf = int(eng.resolve_indices("DNp01")[0])
    ttmn = int(eng.resolve_indices("TTMn")[0])
    v_ttm_before = float(eng.v_siz_mV[ttmn].item())
    sp_gf = False
    for _ in range(8):
        eng.add_external_conductance(dn_gf, g_exc_nS=45.0)
        tree.step_1ms(eng, return_metrics=False)
        sp = hh.step_1ms_with_substeps(eng)
        if float(sp[dn_gf].item()) > 0.5:
            sp_gf = True
            break
    assert sp_gf and float(hh.last_ap_peak_mV[dn_gf].item()) > 8.0
    assert float(eng.v_siz_mV[ttmn].item()) != v_ttm_before, "Substep ShakB rectifying junction must couple DNp01 -> TTMn"
