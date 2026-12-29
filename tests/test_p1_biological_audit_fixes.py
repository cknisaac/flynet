"""Phase 1 (v1.5.1) software regression guards for targeted biological corrections."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from flynet import FlyNet, list_presets
from flynet.data.loader import CACHE_SCHEMA_VERSION, load_preset_tables
from flynet.inputs.vision import _IS_DRA_COL, VisionConfig
from flynet.outputs.vnc_motor import LEG_MUSCLE_PARAMS, PREMOTOR_IN_NAMES, _partition_vnc_indices_per_leg


def test_p1_schema_v5_and_preset_catalog_sync():
    assert CACHE_SCHEMA_VERSION == 5
    cat = list_presets()
    for preset in ("lite_6k", "fast_75k", "full_malecns"):
        t, a = load_preset_tables(preset)
        assert int(t["schema_version"][0]) == 5
        assert int(t["n_neurons"][0]) == cat[preset]["neurons"]
        assert "soma_neuromere" in t
        assert "g_tonic_ach" in t
        assert float(np.max(t["para_f_nar"])) == 0.0


def test_p1_glutamate_inhibition_default():
    t, _ = load_preset_tables("fast_75k")
    n = int(t["n_neurons"][0])
    indptr, indices, data = t["w_tri_indptr"], t["w_tri_indices"], t["w_tri_data"]
    tp, nt = t["cell_types"], t["nt_code"]
    leg_mn = t["mn_leg_id"] >= 0
    for hl in ("IN08A", "IN14A", "IN16B", "IN21A"):
        pm = (nt == 3) & np.array([str(x).startswith(hl) for x in tp])
        exc_tot = 0.0
        glu_tot = 0.0
        for pi in np.where(leg_mn)[0]:
            s0, e0 = int(indptr[pi]), int(indptr[pi + 1])
            if e0 > s0:
                exc_tot += float(data[s0:e0][pm[indices[s0:e0] % n]].sum())
            s2, e2 = int(indptr[2 * n + pi]), int(indptr[2 * n + pi + 1])
            if e2 > s2:
                glu_tot += float(data[s2:e2][pm[indices[s2:e2] % n]].sum())
        assert exc_tot == 0.0, f"{hl} -> leg MN leaked {exc_tot} into excitatory block 0"
        assert glu_tot > 0.0, f"{hl} -> leg MN missing GluCla block 2 weight"


def test_p1_gap_junctions_no_fabricated_leg_or_cx_and_bilateral_dn():
    t, a = load_preset_tables("fast_75k")
    n = int(t["n_neurons"][0])
    tp, sides, mn_leg = t["cell_types"], t["sides"], t["mn_leg_id"]
    gd_r = np.repeat(np.arange(n, dtype=np.int64), np.diff(t["gap_d_indptr"]))
    gd_c = t["gap_d_indices"].astype(np.int64)
    assert int(np.sum(gd_r == gd_c)) == 0
    assert int(np.sum((mn_leg[gd_r] >= 0) & (mn_leg[gd_c] >= 0))) == 0
    assert int(a["gap_junctions"]["cx_ring_pairs"]) == 0
    is_dn = t["superclasses"] == "descending_neuron"
    dn_m = is_dn[gd_r] & is_dn[gd_c] & (tp[gd_r] == tp[gd_c]) & (tp[gd_r] != "")
    assert int(np.sum(sides[gd_r[dn_m]] == sides[gd_c[dn_m]])) == 0
    assert int(np.sum(sides[gd_r[dn_m]] != sides[gd_c[dn_m]])) > 0


def test_p1_slow_flexor_mla_suppression():
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", seed=11, plasticity=False)
    eng = fly.engine
    t = eng.tables_np
    is_tf = (t["mn_leg_id"] >= 0) & (t["mn_pool_id"] == 2) & (t["cell_types"] == "Ti flexor MN") & (t["mn_tier_id"] == 0)
    is_te = (t["mn_leg_id"] >= 0) & (t["mn_pool_id"] == 3) & (t["mn_tier_id"] == 0)
    is_f = (t["mn_leg_id"] >= 0) & (t["mn_tier_id"] == 2)

    def rate(nachr: float):
        fly.reset(reset_plasticity_weights=False, washout_drugs=True)
        eng.pharm_nachr_avail = nachr
        for _ in range(150):
            eng.step_1ms()
        c = torch.zeros(eng.num_neurons)
        for _ in range(400):
            c += eng.step_1ms().float()
        hz = c.numpy() * 2.5
        return float(hz[is_tf].mean()), float(hz[is_te].mean()), float(hz[is_f].mean())

    tf0, te0, f0 = rate(1.0)
    tf1, te1, f1 = rate(0.0)
    assert tf0 >= 15.0 and tf0 > te0 and f0 == 0.0
    assert tf1 == 0.0 and te1 == 0.0 and f1 == 0.0


def test_p1_mb_15comp_and_no_scripted_bypasses():
    fly = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", seed=5, plasticity=True)
    mb = fly.mb
    assert mb is not None and mb.n_compartments == 15
    assert mb.c_da_kc.shape[1] == 15
    assert float(mb.dan_rpe_brake.min().item()) == 1.0
    assert float(mb.mvp2_shunt_mbon.max().item()) == 0.0

    # Check vision defaults
    vc = VisionConfig()
    assert vc.enable_male_love_spot is False
    assert vc.enable_diagnostic_saccade_ec is False
    assert 30 <= int(_IS_DRA_COL.sum()) <= 45

    # Check neuromere partitioning excludes -1
    from types import SimpleNamespace
    fake_engine = SimpleNamespace(
        tables_np={
            "soma_neuromere": np.array([0, 0, 1, 1, 2, 2, -1], dtype=np.int8),
            "sides": np.array(["L", "R", "L", "R", "L", "R", "L"]),
        }
    )
    parts = _partition_vnc_indices_per_leg(
        fake_engine,
        np.arange(7, dtype=np.int64),
        "IN09A",
    )
    assert [p.tolist() for p in parts] == [[0], [2], [1], [3], [4], [5]]
    assert len(PREMOTOR_IN_NAMES) == 15
    assert float(LEG_MUSCLE_PARAMS["max_torque_uNmm"][0]) > float(LEG_MUSCLE_PARAMS["max_torque_uNmm"][1])
