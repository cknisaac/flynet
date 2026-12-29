"""Phase 4 (v1.5.1) regression tests: Circuit 6 aPKC/FoxP operant motor plasticity,
double dissociation, 0.0 checkpoint drift, and Phase 4 artifacts.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from flynet import FlyNet


def test_p4_circuit6_operant_plasticity_and_zero_drift() -> None:
    """Verify Circuit 6 discovers DN->VNC/MN edges, updates under natural US, respects FoxP KO, and has 0.0 drift."""
    f = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", seed=7, plasticity=True)
    pp = f.pan_plasticity
    assert pp is not None and pp.n_op_edges > 1000 and pp.op_mn_global_i.numel() > 100

    # FoxP knockout blocks operant VNC updates cleanly
    pp.foxp_knockout = True
    for _ in range(15):
        f.step(step_ms=5, odor={"apple_cider_vinegar": 0.9}, sugar=1.0)
    assert float(pp.op_vth_offset.abs().max().item()) == 0.0
    assert float((pp.op_mult - 1.0).abs().max().item()) == 0.0

    # Re-enable FoxP -> natural sugar US drives bounded Circuit 6 plasticity
    pp.foxp_knockout = False
    for _ in range(25):
        f.step(step_ms=5, odor={"apple_cider_vinegar": 0.9}, sugar=1.0)
    assert float(pp.op_vth_offset.abs().max().item()) > 0.0
    assert float(pp.op_vth_offset.abs().max().item()) <= 4.0

    # Exact 0.0 CPU checkpoint drift including Circuit 6 state
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "p4_ckpt.npz"
        f.save(p)
        v_saved = pp.op_vth_offset.detach().clone()
        m_saved = pp.op_mult.detach().clone()
        f.step(step_ms=5, odor={"apple_cider_vinegar": 0.5})
        vd1 = f.engine.v_dend_mV.detach().clone()

        f2 = FlyNet(preset="lite_6k", body="dn_direct", device="cpu", seed=99, plasticity=True)
        f2.load(p)
        assert float((f2.pan_plasticity.op_vth_offset - v_saved).abs().max().item()) == 0.0
        assert float((f2.pan_plasticity.op_mult - m_saved).abs().max().item()) == 0.0
        f2.step(step_ms=5, odor={"apple_cider_vinegar": 0.5})
        assert float((f2.engine.v_dend_mV - vd1).abs().max().item()) == 0.0


def test_p4_learning_validation_artifacts_present() -> None:
    root = Path(__file__).resolve().parent.parent
    p = root / "experiments" / "results" / "phase4_learning" / "learning_validation.json"
    assert p.exists(), "learning_validation.json missing"
    data = json.loads(p.read_text(encoding="utf-8"))
    t1 = data["task1_and_7_controls"]
    assert t1["mb_mean_abs_dw"]["intact"]["mean"] > 0.0
    assert t1["mb_mean_abs_dw"]["plasticity_disabled"]["mean"] == 0.0
    assert t1["double_dissociation"]["foxp_ko_abolishes_op_dvth"] == 0.0
    assert t1["double_dissociation"]["foxp_ko_preserves_mb_dw"] > 0.0
    assert data["tasks2_to_9_and_causality"]["causality_proofs"]["checkpoint_op_vth_max_diff"] == 0.0
