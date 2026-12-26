"""Round-3 Cycle A1 Verification Suite: Connectome Ultrastructure, Polyadic Quantal Release, 5-Kinetics Receptors & ShakB Gap Atlas.

Covers all 5 A1 test groups (`R3_A1.md` Section 5.2) plus A7 direct ohmic optogenetics & virtual pharmacology hooks:
  1. Invariants & `SCHEMA v4` cache validation across `lite_6k`, `fast_75k`, `full_malecns`.
  2. Per-cell / per-NT missing conductance conservation (`kappa_cons_{exc,gaba,glucl}`, `ei_conservation_log_mae < 0.05`).
  3. Deterministic default (`1.0000` 1st KC release), `O(N)` polyadic Binomial release noise (`ORN` vs `KC`, shared-cleft
     correlation `> 0.99`), `O(N)` spontaneous minis (`MBON > 4x KC`, KC unitary mini `0.5..2.5 mV`), and `0.0`-drift
     `state_dict()` round-trip on CPU and CUDA.
  4. Fast vs slow `nAChR` kinetics (`KC` vs `DNp01` charge conservation `< 1%`, `+10 ms` tail `> 2.2x`, ACh `Ca2+` influx),
     decoupled `1.6 ms` `Ort` vs `7.5 ms` `Rdl` on co-innervated `L2` in `full_malecns` (incl. picrotoxin sparing `Ort`),
     and A7 direct ohmic optogenetics (`add_external_ohmic_conductance`) immunity to `mecamylamine`/`picrotoxin`.
  5. Expanded `ShakB` gap-junction atlas (`VS_L` chain, `HSN <-> DCH`, `EPG` ring, `MN_6leg`, `DLMn`, `T4a`) & COO parity.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.data.loader import load_preset_tables


def test_a1_schema_v4_invariants_and_weak_edge_conservation() -> None:
    """Verify SCHEMA v4 cache invariants, weak-edge rescue, Ort companion CSR, and per-NT conductance conservation."""
    t_lite, a_lite = load_preset_tables("lite_6k")
    t_75k, a_75k = load_preset_tables("fast_75k")
    t_full, a_full = load_preset_tables("full_malecns")

    assert len(t_full["body_ids"]) == 164_587
    assert len(t_75k["body_ids"]) == 71_094
    assert len(t_lite["body_ids"]) > 5_000

    for name, t, a in [("lite_6k", t_lite, a_lite), ("fast_75k", t_75k, a_75k), ("full_malecns", t_full, a_full)]:
        assert int(t["schema_version"][0]) == 4, f"{name} must be SCHEMA v4"
        assert int(a["schema_version"]) == 4

    # Ultrastructure polyadic fanout grounded in MaleCNS body-stats (~6.91)
    m_pos = t_full["n_tbars"] > 0
    med_poly = float(np.median(t_full["poly_fanout"][m_pos]))
    assert 6.7 <= med_poly <= 7.1, f"Expected median poly_fanout in [6.7, 7.1], got {med_poly:.4f}"

    # Weak-edge rescue: KC->MBON plastic edges >= 48,000 while keeping total W_tri bounded < 8M nnz
    assert len(t_full["km_csr_pos"]) >= 48_000, f"Expected >=48k KC->MBON edges, got {len(t_full['km_csr_pos'])}"
    assert len(t_full["w_tri_data"]) < 8_000_000, f"Expected w_tri_nnz < 8M, got {len(t_full['w_tri_data'])}"

    # Pure photoreceptor Ort companion CSR: 64,813 on full_malecns, 0 on fast_75k & lite_6k; uniform 7.5 ms tau_gaba_vec
    assert len(t_full["w_ort_data"]) == 64_813
    assert len(t_75k["w_ort_data"]) == 0
    assert len(t_lite["w_ort_data"]) == 0
    assert np.allclose(t_full["tau_gaba_vec"], 7.5, atol=1e-5)

    # Per-cell, per-NT missing conductance conservation multipliers & E/I ratio preservation
    assert float(a_lite["ei_conservation_log_mae"]) < 0.05
    assert float(a_full["ei_conservation_log_mae"]) < 0.05
    for t in (t_lite, t_full):
        for k in ("kappa_cons_exc", "kappa_cons_gaba", "kappa_cons_glucl"):
            v = t[k]
            assert float(v.min()) >= 1.0 - 1e-6 and float(v.max()) <= 2.50 + 1e-6
    asym_frac = float(np.mean(np.abs(t_full["kappa_cons_exc"] - t_full["kappa_cons_gaba"]) > 1e-3))
    assert asym_frac > 0.50, f"Expected asymmetric kappa_cons_exc != kappa_cons_gaba, got frac={asym_frac:.3f}"


def test_a1_quantal_binomial_noise_minis_and_zero_drift_checkpoint() -> None:
    """Verify deterministic default, O(N) polyadic Binomial CV + shared-cleft corr, spontaneous minis, and 0.0-drift checkpoints."""
    # 1. Deterministic default: exact 1.0000 1st KC spike release
    eng_det = MaleCNSEngine(
        "lite_6k",
        device="cpu",
        enable_ou_noise=False,
        enable_machrb=False,
        enable_siz_homeostasis=False,
    )
    assert eng_det.enable_quantal_noise is False
    assert eng_det.enable_spontaneous_minis is False
    kc_idx = eng_det.resolve_indices("KC")
    kc0 = int(kc_idx[0])
    eng_det.add_external_current_pA(kc0, 50.0, site="siz")
    sp1 = eng_det.step_1ms()
    assert float(sp1[kc0].item()) == 1.0
    rel_det = float(eng_det.sp_stack[kc0, 0].item())
    assert abs(rel_det - 1.0) < 1e-4, f"Deterministic 1st KC spike must emit 1.0000, got {rel_det}"

    # 2. O(N) Polyadic Binomial release noise: ORN (high p=0.75) vs KC (low p=0.14) over 400 independent spikes
    eng_q = MaleCNSEngine(
        "lite_6k",
        device="cpu",
        seed=12345,
        enable_ou_noise=False,
        enable_machrb=False,
        enable_siz_homeostasis=False,
        enable_quantal_noise=True,
        enable_spontaneous_minis=False,
        quantal_tbar_mode="whole_axon",
    )
    orn_idx = eng_q.resolve_indices("ORN")
    # Pick representative ORN and KC with median-like T-bar counts and nonzero spiking
    orn_m = eng_q.n_tbars[orn_idx, 0].numpy()
    kc_m = eng_q.n_tbars[kc_idx, 0].numpy()
    orn0 = int(orn_idx[int(np.argsort(np.abs(orn_m - np.median(orn_m)))[0])])
    kc_q = int(kc_idx[int(np.argsort(np.abs(kc_m - np.median(kc_m)))[0])])

    p_orn = float(eng_q.u_stp_0[orn0, 0].item())
    m_orn = float(eng_q.n_tbars[orn0, 0].item())
    p_kc = float(eng_q.u_stp_0[kc_q, 0].item())
    m_kc = float(eng_q.n_tbars[kc_q, 0].item())
    cv_orn_an = math.sqrt((1.0 - p_orn) / max(1e-6, m_orn * p_orn))
    cv_kc_an = math.sqrt((1.0 - p_kc) / max(1e-6, m_kc * p_kc))

    # Find two distinct postsynaptic targets of kc_q in W_tri block 0 for shared-cleft correlation
    n_l = eng_q.num_neurons
    indptr = eng_q.tables_np["w_tri_indptr"]
    indices = eng_q.tables_np["w_tri_indices"]
    targets_kc: list[int] = []
    for row in range(n_l):
        s, e = int(indptr[row]), int(indptr[row + 1])
        if s < e:
            pre_cols = indices[s:e] % n_l
            if kc_q in pre_cols:
                targets_kc.append(row)
                if len(targets_kc) >= 2:
                    break
    assert len(targets_kc) == 2, "Expected at least 2 postsynaptic targets of KC axon for shared-cleft test"
    t1, t2 = targets_kc[0], targets_kc[1]

    n_trials = 400
    rel_orn = np.empty(n_trials, dtype=np.float64)
    rel_kc = np.empty(n_trials, dtype=np.float64)
    g_t1 = np.empty(n_trials, dtype=np.float64)
    g_t2 = np.empty(n_trials, dtype=np.float64)
    for k in range(n_trials):
        rng_state = eng_q.gen.get_state()
        eng_q.reset_state()
        eng_q.gen.set_state(rng_state)
        eng_q.add_external_current_pA(orn0, 95.0, site="siz")
        eng_q.add_external_current_pA(kc_q, 65.0, site="siz")
        sp_k = eng_q.step_1ms()
        assert float(sp_k[orn0].item()) == 1.0 and float(sp_k[kc_q].item()) == 1.0
        rel_orn[k] = float(eng_q.sp_stack[orn0, 0].item())
        rel_kc[k] = float(eng_q.sp_stack[kc_q, 0].item())
        # Direct SpMV readout on sister targets from that single polyadic axon (broadcast across its delay bins)
        val_kc = float(eng_q.sp_stack[kc_q, 0].item())
        eng_q.sp_stack.zero_()
        eng_q.sp_stack[kc_q::n_l, 0] = val_kc
        tri_k = torch.sparse.mm(eng_q.w_tri_gpu, eng_q.sp_stack)
        g_t1[k] = float(tri_k[t1, 0].item())
        g_t2[k] = float(tri_k[t2, 0].item())

    assert abs(float(rel_orn.mean()) - 1.0) < 0.03, f"ORN quantal mean biased: {rel_orn.mean():.4f}"
    assert abs(float(rel_kc.mean()) - 1.0) < 0.03, f"KC quantal mean biased: {rel_kc.mean():.4f}"
    cv_orn_emp = float(rel_orn.std(ddof=1) / rel_orn.mean())
    cv_kc_emp = float(rel_kc.std(ddof=1) / rel_kc.mean())
    assert abs(cv_orn_emp - cv_orn_an) / cv_orn_an <= 0.20, f"ORN CV {cv_orn_emp:.4f} vs analytical {cv_orn_an:.4f}"
    assert abs(cv_kc_emp - cv_kc_an) / cv_kc_an <= 0.20, f"KC CV {cv_kc_emp:.4f} vs analytical {cv_kc_an:.4f}"
    assert cv_kc_emp > 2.5 * cv_orn_emp, f"Expected CV(KC) > 2.5*CV(ORN), got {cv_kc_emp:.4f} vs {cv_orn_emp:.4f}"
    corr_sis = float(np.corrcoef(g_t1, g_t2)[0, 1])
    assert corr_sis > 0.99, f"Shared-cleft sister targets must correlate >0.99, got {corr_sis:.4f}"

    # 3. O(N) Spontaneous minis: MBON rate > 4x KC rate, within ±25% of analytical, KC single mini 0.5..2.5 mV
    eng_m = MaleCNSEngine(
        "lite_6k",
        device="cpu",
        seed=42,
        enable_ou_noise=False,
        enable_machrb=False,
        enable_siz_homeostasis=False,
        enable_quantal_noise=False,
        enable_spontaneous_minis=True,
    )
    # Silence connectome & tonic drive to isolate pure spontaneous miniature events
    eng_m.w_tri_gpu.values().zero_()
    eng_m.g_tonic.zero_()
    eng_m.reset_state()

    mbon_idx = eng_m.resolve_indices("MBON")
    mbon_t = torch.as_tensor(mbon_idx, dtype=torch.long)
    kc_t = torch.as_tensor(kc_idx, dtype=torch.long)
    # Count per-neuron cholinergic mini steps via upward jump in g_ach_fast above pure exponential decay
    q_f = float(eng_m.q_ach_fast)
    prev_gf = eng_m.g_ach_fast.squeeze(1).clone()
    cnt_mbon = torch.zeros(len(mbon_idx), dtype=torch.float32)
    cnt_kc = torch.zeros(len(kc_idx), dtype=torch.float32)
    q_mini_mbon = eng_m.q_mini_ach.squeeze(1)[mbon_t]
    q_mini_kc = eng_m.q_mini_ach.squeeze(1)[kc_t]
    sim_ms = 2000
    for _ in range(sim_ms):
        eng_m.step_1ms()
        cur_gf = eng_m.g_ach_fast.squeeze(1)
        dg = (cur_gf - prev_gf * q_f).clamp_min(0.0)
        cnt_mbon += torch.round(dg[mbon_t] / q_mini_mbon.clamp_min(1e-6))
        cnt_kc += torch.round(dg[kc_t] / q_mini_kc.clamp_min(1e-6))
        prev_gf.copy_(cur_gf)

    emp_rate_mbon = float(cnt_mbon.mean().item()) / (sim_ms / 1000.0)
    emp_rate_kc = float(cnt_kc.mean().item()) / (sim_ms / 1000.0)
    an_rate_mbon = float(eng_m.mini_rate_ach_ms[mbon_t, 0].mean().item()) * 1000.0
    an_rate_kc = float(eng_m.mini_rate_ach_ms[kc_t, 0].mean().item()) * 1000.0
    assert emp_rate_mbon > 4.0 * emp_rate_kc, f"Expected MBON mini rate >4x KC, got {emp_rate_mbon:.2f} vs {emp_rate_kc:.2f}"
    assert abs(emp_rate_mbon - an_rate_mbon) / max(an_rate_mbon, 1e-6) <= 0.25
    assert abs(emp_rate_kc - an_rate_kc) / max(an_rate_kc, 1e-6) <= 0.25

    # Single unitary cholinergic mini on KC -> 0.5 <= dV_peak <= 2.5 mV
    eng_u = MaleCNSEngine("lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    eng_u.w_tri_gpu.values().zero_()
    eng_u.g_tonic.zero_()
    eng_u.reset_state()
    v_base_kc = float(eng_u.v_dend_mV[kc0].item())
    q_unit = float(eng_u.q_mini_ach[kc0, 0].item())
    eng_u.g_ach_fast[kc0, 0] = q_unit
    dv_peak = 0.0
    for _ in range(10):
        eng_u.step_1ms()
        dv_peak = max(dv_peak, float(eng_u.v_dend_mV[kc0].item()) - v_base_kc)
    assert 0.5 <= dv_peak <= 2.5, f"Single KC mini dV_peak={dv_peak:.3f} mV outside [0.5, 2.5] mV"

    # 4. Exact 0.0-drift state_dict()/load_state_dict() under quantal noise + spontaneous minis on CPU & CUDA
    #    (Note: CUDA COO gap-junction index_add_ uses non-deterministic GPU atomicAdd (~1e-5 mV);
    #     verify exact 0.0 drift with full gap junctions on CPU, exact 0.0 drift without gap atomicAdd on CUDA,
    #     and exact 0.0 spike + <1e-4 mV voltage parity with full gap junctions on CUDA.)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        for gj_flag in ([True] if dev == "cpu" else [False, True]):
            e_a = MaleCNSEngine(
                "lite_6k",
                device=dev,
                seed=999,
                enable_ou_noise=False,
                enable_gap_junctions=gj_flag,
                enable_quantal_noise=True,
                enable_spontaneous_minis=True,
            )
            for _ in range(5):
                e_a.step_1ms()
            sd = e_a.state_dict()

            e_b = MaleCNSEngine(
                "lite_6k",
                device=dev,
                seed=1,
                enable_ou_noise=False,
                enable_gap_junctions=gj_flag,
                enable_quantal_noise=True,
                enable_spontaneous_minis=True,
            )
            e_b.load_state_dict(sd)

            for _ in range(8):
                sp_a = e_a.step_1ms()
                sp_b = e_b.step_1ms()
                assert float((sp_a - sp_b).abs().max().item()) == 0.0
            dv_d = float((e_a.v_dend_mV - e_b.v_dend_mV).abs().max().item())
            dv_s = float((e_a.v_siz_mV - e_b.v_siz_mV).abs().max().item())
            if dev == "cpu" or not gj_flag:
                assert dv_d == 0.0 and dv_s == 0.0, f"Expected exact 0.0 drift ({dev}, gj={gj_flag}), got {dv_d}, {dv_s}"
            else:
                assert dv_d < 1e-4 and dv_s < 1e-4, f"CUDA gap-junction ULP drift too large: {dv_d}, {dv_s}"


def test_a1_fast_slow_nachr_decoupled_ort_rdl_and_direct_opto() -> None:
    """Verify fast/slow nAChR kinetics + ACh Ca2+, decoupled Ort/Rdl on L2 + picrotoxin sparing Ort, and ohmic opto immunity."""
    # 1. Fast vs Slow nAChR on KC (f_ach_slow=0.45) vs DNp01 (f_ach_slow=0.12)
    eng = MaleCNSEngine("lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    kc0 = int(eng.resolve_indices("KC")[0])
    gf0 = int(eng.resolve_indices("DNp01")[0])
    assert abs(float(eng.f_ach_slow[kc0, 0].item()) - 0.45) < 0.05
    assert abs(float(eng.f_ach_slow[gf0, 0].item()) - 0.12) < 0.05

    # Inject identical unitary connectome-like cholinergic impulse into fast/slow split on isolated KC & DNp01
    eng.w_tri_gpu.values().zero_()
    eng.gbar_cal.zero_()
    eng.gbar_cat.zero_()
    eng.reset_state()
    ca_rest_kc = float(eng.ca_i[kc0, 0].item())

    dg_imp = 2.0
    eng.g_ach_fast[kc0, 0] = dg_imp * float(eng.f_ach_fast[kc0, 0].item()) * float(eng.gamma_ach_fast)
    eng.g_ach_slow[kc0, 0] = dg_imp * float(eng.f_ach_slow[kc0, 0].item()) * float(eng.gamma_ach_slow)
    eng.g_ach_fast[gf0, 0] = dg_imp * float(eng.f_ach_fast[gf0, 0].item()) * float(eng.gamma_ach_fast)
    eng.g_ach_slow[gf0, 0] = dg_imp * float(eng.f_ach_slow[gf0, 0].item()) * float(eng.gamma_ach_slow)

    g_kc_tr = [float((eng.g_ach_fast[kc0, 0] + eng.g_ach_slow[kc0, 0]).item())]
    g_gf_tr = [float((eng.g_ach_fast[gf0, 0] + eng.g_ach_slow[gf0, 0]).item())]
    ca_kc_max = ca_rest_kc
    for _ in range(60):
        eng.step_1ms()
        g_kc_tr.append(float(eng.g_ach[kc0, 0].item()))
        g_gf_tr.append(float(eng.g_ach[gf0, 0].item()))
        ca_kc_max = max(ca_kc_max, float(eng.ca_i[kc0, 0].item()))

    # Charge conservation against deterministic single-exp tau=2.5 ms (< 1% error)
    q_ref = float(eng.q_ach)
    charge_ref = dg_imp * sum(q_ref**t for t in range(61))
    assert abs(sum(g_kc_tr) - charge_ref) / charge_ref < 0.01
    assert abs(sum(g_gf_tr) - charge_ref) / charge_ref < 0.01

    # Tail ratio at t = +10 ms: KC > 2.2x DNp01
    ratio_kc = g_kc_tr[10] / g_kc_tr[0]
    ratio_gf = g_gf_tr[10] / g_gf_tr[0]
    assert ratio_kc > 2.2 * ratio_gf, f"Expected KC +10ms tail ratio > 2.2x DNp01, got {ratio_kc:.4f} vs {ratio_gf:.4f}"

    # Pure cholinergic input (with zero VGCC and zero NMDA) elevates ca_i on KC
    assert ca_kc_max > ca_rest_kc + 1e-3, f"Expected ACh Ca2+ elevation on KC, got {ca_kc_max:.5f} vs {ca_rest_kc:.5f}"

    # 2. A7 Direct ohmic optogenetics: zero synaptic filter lag & 100% immune to mecamylamine + picrotoxin
    eng_op = MaleCNSEngine("lite_6k", device="cpu", enable_ou_noise=False, enable_siz_homeostasis=False)
    eng_op.w_tri_gpu.values().zero_()
    eng_op.g_tonic.zero_()
    eng_op.reset_state()
    v0_op = float(eng_op.v_dend_mV[kc0].item())
    eng_op.add_external_ohmic_conductance(kc0, g_nS=2.5, e_rev_mV=0.0, is_cl=False)
    eng_op.step_1ms()
    dv_ctrl = float(eng_op.v_dend_mV[kc0].item()) - v0_op
    assert dv_ctrl > 5.0
    assert float(eng_op.g_ach[kc0, 0].item()) == 0.0

    # Full mecamylamine + picrotoxin blockade must leave direct ohmic optogenetics bit-identical!
    eng_op.reset_state()
    eng_op.pharm_nachr_avail = 0.0
    eng_op.pharm_rdl_avail = 0.0
    eng_op._pharm_active = True
    eng_op.add_external_ohmic_conductance(kc0, g_nS=2.5, e_rev_mV=0.0, is_cl=False)
    eng_op.step_1ms()
    dv_pharm = float(eng_op.v_dend_mV[kc0].item()) - v0_op
    assert abs(dv_pharm - dv_ctrl) < 1e-5, f"Ohmic optogenetics leaked into pharm block: {dv_pharm} vs {dv_ctrl}"

    # 3. Decoupled 1.6 ms Ort vs 7.5 ms Rdl on a co-innervated L2 neuron in full_malecns!
    dev_full = "cuda" if torch.cuda.is_available() else "cpu"
    eng_f = MaleCNSEngine("full_malecns", device=dev_full, enable_ou_noise=False, enable_siz_homeostasis=False)
    tp_f = eng_f.tables_np["cell_types"].astype(str)
    n_f = eng_f.num_neurons
    indptr_o = eng_f.tables_np["w_ort_indptr"]
    indices_o = eng_f.tables_np["w_ort_indices"]
    indptr_t = eng_f.tables_np["w_tri_indptr"]
    indices_t = eng_f.tables_np["w_tri_indices"]

    # Locate an L2 neuron receiving BOTH R1-R6 (Ort) and C2/C3 (Rdl)
    l2_target = r16_pre = c23_pre = -1
    r16_bin = c23_bin = 0
    for l2 in np.where(tp_f == "L2")[0][:250]:
        os_, oe_ = int(indptr_o[l2]), int(indptr_o[l2 + 1])
        if oe_ <= os_:
            continue
        o_cols = indices_o[os_:oe_]
        r_hits = [int(c) for c in o_cols if tp_f[int(c) % n_f].startswith(("R1-R6", "R1", "R2", "R3", "R4", "R5", "R6"))]
        if not r_hits:
            continue
        gs_, ge_ = int(indptr_t[n_f + l2]), int(indptr_t[n_f + l2 + 1])
        g_cols = indices_t[gs_:ge_]
        c_hits = [int(c) for c in g_cols if tp_f[int(c) % n_f] in ("C2", "C3")]
        if c_hits:
            l2_target = int(l2)
            r16_pre = r_hits[0] % n_f
            r16_bin = r_hits[0] // n_f
            c23_pre = c_hits[0] % n_f
            c23_bin = c_hits[0] // n_f
            break
    assert l2_target >= 0, "Could not find L2 co-innervated by R1-R6 (Ort) and C2/C3 (Rdl) in full_malecns"

    # Helper: inject isolated single-bin presynaptic impulse into sp_stack (clearing tonic resting conductances)
    def _measure_l2_impulse(pre_idx: int, delay_bin: int, picrotoxin: bool = False) -> tuple[float, float, float]:
        eng_f.reset_state()
        eng_f.g_ort.zero_()
        eng_f.g_gaba.zero_()
        eng_f.g_glucl.zero_()
        eng_f.g_ach_fast.zero_()
        eng_f.g_ach_slow.zero_()
        eng_f.g_ach.zero_()
        eng_f.pharm_rdl_avail = 0.0 if picrotoxin else 1.0
        eng_f._pharm_active = picrotoxin
        eng_f.sp_stack.zero_()
        eng_f.sp_stack[delay_bin * n_f + pre_idx, 0] = 1.0
        eng_f.step_1ms()
        g_ort_0 = float(eng_f.g_ort[l2_target, 0].item())
        g_gaba_0 = float(eng_f.g_gaba[l2_target, 0].item())
        eng_f.sp_stack.zero_()
        eng_f.step_1ms()
        g_ort_1 = float(eng_f.g_ort[l2_target, 0].item())
        g_gaba_1 = float(eng_f.g_gaba[l2_target, 0].item())
        eng_f.pharm_rdl_avail = 1.0
        eng_f._pharm_active = False
        if g_ort_0 > 0.0 and g_ort_1 > 0.0:
            tau_est = -1.0 / math.log(g_ort_1 / g_ort_0)
        elif g_gaba_0 > 0.0 and g_gaba_1 > 0.0:
            tau_est = -1.0 / math.log(g_gaba_1 / g_gaba_0)
        else:
            tau_est = 0.0
        return g_ort_0, g_gaba_0, tau_est

    # (a) R1-R6 histamine pulse -> pure Ort (tau in [1.3, 1.9] ms), zero Rdl cross-talk!
    ort_r, gaba_r, tau_ort = _measure_l2_impulse(r16_pre, r16_bin, picrotoxin=False)
    assert ort_r > 0.0 and gaba_r == 0.0, f"R1-R6->L2 must route purely to Ort: g_ort={ort_r}, g_gaba={gaba_r}"
    assert 1.3 <= tau_ort <= 1.9, f"Expected Ort decay tau in [1.3, 1.9] ms, got {tau_ort:.3f} ms"

    # (b) C2/C3 GABA pulse onto the SAME L2 -> pure Rdl (tau in [6.5, 8.5] ms), zero Ort cross-talk!
    ort_c, gaba_c, tau_rdl = _measure_l2_impulse(c23_pre, c23_bin, picrotoxin=False)
    assert gaba_c > 0.0 and ort_c == 0.0, f"C2/C3->L2 must route purely to Rdl: g_gaba={gaba_c}, g_ort={ort_c}"
    assert 6.5 <= tau_rdl <= 8.5, f"Expected Rdl decay tau in [6.5, 8.5] ms, got {tau_rdl:.3f} ms"

    # (c) Picrotoxin (pharm_rdl_avail = 0.0) blocks C2/C3 Rdl while sparing R1-R6 Ort!
    ort_r_ptx, _, _ = _measure_l2_impulse(r16_pre, r16_bin, picrotoxin=True)
    _, gaba_c_ptx, _ = _measure_l2_impulse(c23_pre, c23_bin, picrotoxin=True)
    assert abs(ort_r_ptx - ort_r) < 1e-5, f"Picrotoxin must spare Ort: {ort_r_ptx} vs {ort_r}"
    assert gaba_c_ptx == 0.0, f"Picrotoxin must block Rdl: got g_gaba={gaba_c_ptx}"


def test_a1_expanded_shakb_gap_junction_atlas() -> None:
    """Verify expanded ShakB gap-junction networks (VS_L chain, HSN<->DCH, EPG, MN_6leg, DLMn, T4a) & COO SpMV parity."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine("full_malecns", device=dev, enable_ou_noise=False, enable_siz_homeostasis=False)
    eng.w_tri_gpu.values().zero_()
    eng.g_tonic.zero_()
    t = eng.tables_np
    gj = eng.atlas["gap_junctions"]

    # 1. Verify COO index_add_ ohmic gap current matches exact CSR SpMV to float32 precision
    v_rand = torch.randn((eng.num_neurons, 1), device=dev, dtype=torch.float32) * 10.0 - 58.0
    i_csr = torch.sparse.mm(eng.gap_d_csr, v_rand)
    i_coo = torch.zeros_like(v_rand)
    i_coo.squeeze(1).index_add_(0, eng._gap_d_row, eng._gap_d_val * v_rand.squeeze(1).index_select(0, eng._gap_d_col))
    assert torch.allclose(i_csr, i_coo, rtol=1e-5, atol=2e-3)

    # Build lightweight undirected dendritic gap adjacency lookup for structural checks
    rows_d = t["gap_d_indptr"]
    cols_d = t["gap_d_indices"]
    vals_d = t["gap_d_data"]
    bids = t["body_ids"]
    bid_to_i = {int(b): i for i, b in enumerate(bids)}

    def _gap_g(u: int, v: int) -> float:
        s, e = int(rows_d[u]), int(rows_d[u + 1])
        m = np.where(cols_d[s:e] == v)[0]
        return float(vals_d[s + int(m[0])]) if len(m) > 0 else 0.0

    # 2. HSN (10181) <-> DCH (10061) ohmic dendritic coupling >= 0.30 nS
    hsn_i = bid_to_i[10181]
    dch_i = bid_to_i[10061]
    g_hsn_dch = _gap_g(hsn_i, dch_i)
    assert g_hsn_dch >= 0.30, f"Expected HSN<->DCH gap conductance >= 0.30 nS, got {g_hsn_dch:.4f} nS"

    # 3. VS_L chain: traverse 3+ consecutive VS_L neighbors starting from body_id 12190 (VS1_L)
    tp = t["cell_types"].astype(str)
    sides = t["sides"].astype(str)
    vs_l_set = {int(i) for i in np.where((tp == "VS") & (sides == "L"))[0]}
    chain = [bid_to_i[12190]]
    visited = {chain[0]}
    while len(chain) < 4:
        cur = chain[-1]
        s, e = int(rows_d[cur]), int(rows_d[cur + 1])
        nbrs = [(int(cols_d[p]), float(vals_d[p])) for p in range(s, e) if int(cols_d[p]) in vs_l_set and int(cols_d[p]) not in visited]
        if not nbrs:
            break
        nbrs.sort(key=lambda x: -x[1])
        chain.append(nbrs[0][0])
        visited.add(nbrs[0][0])
    assert len(chain) >= 3, f"Expected >=3 connected VS_L chain cells from 12190, got {len(chain)}"

    eng.reset_state()
    v0 = eng.v_dend_mV.clone()
    for _ in range(30):
        eng.add_external_current_pA(chain[0], -20.0, site="dend")
        eng.step_1ms()
    dv_0 = float((eng.v_dend_mV[chain[0]] - v0[chain[0]]).item())
    dv_1 = float((eng.v_dend_mV[chain[1]] - v0[chain[1]]).item())
    dv_2 = float((eng.v_dend_mV[chain[2]] - v0[chain[2]]).item())
    cc_1 = dv_1 / dv_0
    cc_2 = dv_2 / dv_0
    assert 0.08 <= cc_1 <= 0.30, f"VS_L nearest-neighbor CC={cc_1:.4f} outside [0.08, 0.30]"
    assert 0.0 < cc_2 < cc_1, f"VS_L CC must decay monotonically with chain distance: {cc_1:.4f} -> {cc_2:.4f}"

    # 4. EPG same-wedge coupling, MN_6leg (>= 1,296), T4a (>= 1,700)
    assert int(gj["cx_ring_pairs"]) >= 64
    assert int(gj["vnc_leg_mn_pairs"]) >= 1296
    assert int(gj["t45_col_pairs"]) >= 1700
    epg_idx = eng.resolve_indices("EPG")
    epg_with_gap = sum(1 for i in epg_idx if int(rows_d[int(i) + 1] - rows_d[int(i)]) > 0)
    assert epg_with_gap >= 32, f"Expected EPG ring gap coupling across wedges, got {epg_with_gap}/{len(epg_idx)}"

    # 5. DLMn weak coupling: 0.015 <= CC <= 0.055 (Hurkey et al. Nature 2023), treatment minus matched control
    dlmn_l = eng.resolve_indices("DLMn", side="L")
    assert len(dlmn_l) >= 2
    d0, d1 = int(dlmn_l[0]), int(dlmn_l[1])
    assert abs(_gap_g(d0, d1) - 0.045) < 0.01, f"Expected DLMn g_gap ~ 0.045 nS, got {_gap_g(d0, d1):.4f} nS"
    eng.reset_state()
    for _ in range(40):
        eng.step_1ms()
    v_ctrl_d0 = float(eng.v_dend_mV[d0].item())
    v_ctrl_d1 = float(eng.v_dend_mV[d1].item())
    eng.reset_state()
    for _ in range(40):
        eng.add_external_current_pA(d0, -30.0, site="dend")
        eng.step_1ms()
    cc_dlm = (float(eng.v_dend_mV[d1].item()) - v_ctrl_d1) / (float(eng.v_dend_mV[d0].item()) - v_ctrl_d0)
    assert 0.015 <= cc_dlm <= 0.055, f"DLMn coupling CC={cc_dlm:.4f} outside [0.015, 0.055]"

    # 6. T4a same-column coupling nonzero and weak (CC < 0.10)
    t4a_idx = np.where(tp == "T4a")[0]
    t4a_u = t4a_v = -1
    for u in t4a_idx[:500]:
        s, e = int(rows_d[int(u)]), int(rows_d[int(u) + 1])
        for p in range(s, e):
            v = int(cols_d[p])
            if tp[v] == "T4a":
                t4a_u, t4a_v = int(u), v
                break
        if t4a_u >= 0:
            break
    assert t4a_u >= 0, "Expected nonzero T4a <-> T4a gap-junction pairs in full_malecns"
    eng.reset_state()
    v0_t4 = eng.v_dend_mV.clone()
    for _ in range(25):
        eng.add_external_current_pA(t4a_u, -20.0, site="dend")
        eng.step_1ms()
    cc_t4a = float((eng.v_dend_mV[t4a_v] - v0_t4[t4a_v]).item()) / float((eng.v_dend_mV[t4a_u] - v0_t4[t4a_u]).item())
    assert 0.0 < cc_t4a < 0.10, f"T4a coupling CC={cc_t4a:.4f} must be in (0, 0.10)"
