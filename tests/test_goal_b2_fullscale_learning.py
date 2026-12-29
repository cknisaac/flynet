"""Unit tests for Block 2: fast_75k calyx VPN disinhibition & optional Site 3 (LAL/SMP -> DN) plasticity."""
from __future__ import annotations

import numpy as np
import torch

from flynet import FlyNet
from flynet.core.malecns_engine import MaleCNSEngine
from flynet.inputs.vision import CompoundEyeVisionPort


def test_fast_75k_calyx_dark_silence_and_visual_kc_recruitment() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = MaleCNSEngine(preset="fast_75k", device=dev)
    vis = CompoundEyeVisionPort(device=dev)
    idx_ame12 = np.asarray(eng.resolve_indices("aMe12"), dtype=np.int64)
    idx_kcgd = np.asarray(eng.resolve_indices("KCg-d"), dtype=np.int64)
    assert len(idx_ame12) > 0 and len(idx_kcgd) > 0

    # Total darkness -> exact 0.0 Hz across calyx VPN and visual KCs
    dark = np.zeros((48, 96, 3), dtype=np.uint8)
    d_ame, d_kc = 0, 0
    for _ in range(80):
        vis.step_1ms(eng, dark)
        sp = eng.step_1ms().detach().cpu().numpy()
        d_ame += int(sp[idx_ame12].sum())
        d_kc += int(sp[idx_kcgd].sum())
    assert d_ame == 0 and d_kc == 0, f"Dark leak detected: aMe12={d_ame}, KCg-d={d_kc}"

    # Bright stimulus -> organic recruitment strictly via connectome (zero KC bypasses)
    eng.reset_state()
    vis.reset()
    bright = np.full((48, 96, 3), 240, dtype=np.uint8)
    b_ame, b_kc = 0, 0
    for _ in range(100):
        vis.step_1ms(eng, bright)
        sp = eng.step_1ms().detach().cpu().numpy()
        b_ame += int(sp[idx_ame12].sum())
        b_kc += int(sp[idx_kcgd].sum())
    assert b_ame > 0 and b_kc > 0, f"Expected bright calyx/KC recruitment: aMe12={b_ame}, KCg-d={b_kc}"


def test_site3_lal_dn_off_by_default_and_zero_drift() -> None:
    fly = FlyNet(preset="lite_6k", body="vnc_motor", device="cpu", seed=17, step_ms=5, plasticity=True)
    pp = fly.pan_plasticity
    assert pp is not None
    assert pp.enable_lal_dn_plasticity is False
    assert pp.n_lal_edges > 0
    m0 = pp.lal_mult.detach().clone()

    # When disabled (default), lal_mult stays strictly identical to 1.0
    for _ in range(6):
        fly.step(step_ms=5, odor={"apple_cider_vinegar": 0.9}, sugar=1.0)
    assert torch.equal(pp.lal_mult, m0)

    # Legacy checkpoint without lal_* keys loads cleanly with disabled default
    sd = pp.state_dict()
    sd_leg = {k: v for k, v in sd.items() if not k.startswith(("lal_", "meta_lal_"))}
    pp.enable_lal_dn_plasticity = True
    pp.lal_mult.fill_(1.33)
    pp.load_state_dict(sd_leg)
    assert pp.enable_lal_dn_plasticity is False
    assert torch.all(pp.lal_mult == 1.0)

    # Enabled mode updates cleanly and roundtrips with 0.0 drift
    pp.enable_lal_dn_plasticity = True
    sd2 = pp.state_dict()
    pp2 = FlyNet(preset="lite_6k", body="vnc_motor", device="cpu", seed=17, step_ms=5, plasticity=True).pan_plasticity
    pp2.load_state_dict(sd2)
    assert pp2.enable_lal_dn_plasticity is True
    assert float((pp2.lal_mult - pp.lal_mult).abs().max().item()) == 0.0
