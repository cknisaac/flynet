"""Physics-Free Headless VNC Motor Integrator (`HeadlessVNCMotorPort`) for FlyNet v1.0.

Fast `1 ms` Hill-muscle force integrator over all 387 MaleCNS 6-leg motor neurons
(6 legs x 7 pools x 3 Henneman tiers), wing steering/pulse motor pools, proboscis
`MN9`, and Giant-Fiber (`DNp01` / `TTMn`) escape bursts — with ZERO MuJoCo overhead.

Also runs a lightweight closed-loop virtual leg mechanics ODE (damped joint angle +
stance load per leg) to generate authentic 10-channel `NOMPC/Piezo` proprioceptive
conductances fed back into `engine.get_leg_sn_channels()` through a 5 ms ascending
axon FIFO, keeping rhythmic VNC stepping reflexes alive even without 3D contact physics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from flynet.types import MotorOutput

LEG_NAMES_6: tuple[str, ...] = ("T1_L", "T2_L", "T1_R", "T2_R", "T3_L", "T3_R")
MN_POOL_NAMES: tuple[str, ...] = (
    "Tr_dep",
    "Tr_lev",
    "Ti_flex",
    "Ti_ext",
    "Ta_dep",
    "Ta_lev",
    "LTM",
    "ThC_prom",
    "ThC_rem",
    "ThC_add",
    "ThC_rot_ant",
    "ThC_rot_post",
    "Fe_red",
    "TTM_jump",
)
TIER_NAMES: tuple[str, ...] = ("slow", "intermediate", "fast")
SENSORY_CHANNELS_10: tuple[str, ...] = (
    "claw_flex",
    "claw_ext",
    "hook_flex",
    "hook_ext",
    "club",
    "hp_cx",
    "hp_tr",
    "cs_load",
    "tactile_ta",
    "bristle",
)

NMJ_DELAY_MS = 5
ASCENDING_SN_DELAY_MS = 5

# Azevedo et al. (2020) 3-tier glutamatergic NMJ constants (matched to MuJoCoFlyBodyPort)
_TIER_W = np.array([0.055, 0.235, 0.710], dtype=np.float64)
_U0 = np.array([0.16, 0.30, 0.50], dtype=np.float64)
_TAU_FAC_MS = np.array([90.0, 50.0, 18.0], dtype=np.float64)
_TAU_REC_MS = np.array([75.0, 75.0, 35.0], dtype=np.float64)
_FRAC_IIA = np.array([0.85, 0.50, 0.15], dtype=np.float64)
_FRAC_IIB = np.array([0.15, 0.50, 0.85], dtype=np.float64)
_CA_GAIN = np.array([0.3138, 0.280, 0.305], dtype=np.float64)
_TAU_CA_MS = np.array([18.0, 7.5, 5.5], dtype=np.float64)
_K50_CUBED = np.array([0.44, 0.44, 0.41], dtype=np.float64) ** 3
_TAU_RISE_MS = np.array([24.0, 9.0, 4.2], dtype=np.float64)
_TAU_FALL_MS = np.array([32.0, 9.0, 5.5], dtype=np.float64)
_POOL_NEFF = np.array([
    [3.0, 2.0, 1.5],  # 0: Tr_dep
    [4.0, 2.5, 1.5],  # 1: Tr_lev
    [5.0, 3.0, 2.0],  # 2: Ti_flex
    [1.0, 1.0, 1.0],  # 3: Ti_ext
    [4.0, 2.5, 1.5],  # 4: Ta_dep_LTM
    [2.0, 1.5, 1.0],  # 5: Ta_lev
    [3.0, 2.0, 1.5],  # 6: ThC_prom
    [3.0, 2.0, 1.5],  # 7: ThC_rem
    [2.5, 1.5, 1.0],  # 8: ThC_add
    [2.0, 1.5, 1.0],  # 9: ThC_rot_ant
    [2.0, 1.5, 1.0],  # 10: ThC_rot_post
    [2.0, 1.5, 1.0],  # 11: Fe_red
], dtype=np.float64)
_MUSCLE_MAX_FORCE_UN = np.array(
    [365.0, 270.0, 154.0, 138.0, 166.0, 122.0, 145.0, 160.0, 115.0, 85.0, 85.0, 80.0],
    dtype=np.float64,
)

_LEFT_LEGS = np.array([0, 1, 4], dtype=np.int64)   # T1_L, T2_L, T3_L
_RIGHT_LEGS = np.array([2, 3, 5], dtype=np.int64)  # T1_R, T2_R, T3_R


def _as_numpy_1d(arr: Any) -> np.ndarray:
    if arr is None:
        return np.empty(0, dtype=np.float64)
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy().ravel()
    return np.asarray(arr).ravel()


def _resolve_query_indices(
    engine: Any | None,
    query: int | str | Sequence[int | str],
    side: str | None = None,
) -> np.ndarray:
    if engine is None or not hasattr(engine, "resolve_indices"):
        return np.empty(0, dtype=np.int64)
    items = [query] if isinstance(query, (int, np.integer, str)) else list(query)
    parts: list[np.ndarray] = []
    for item in items:
        try:
            res = engine.resolve_indices(item, side=side)
        except TypeError:
            try:
                res = engine.resolve_indices(item)
            except Exception:
                continue
        except Exception:
            continue
        idx = _as_numpy_1d(res).astype(np.int64, copy=False)
        if idx.size > 0:
            parts.append(idx)
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts))


@dataclass
class _CustomChannel:
    name: str
    query: int | str | Sequence[int | str]
    side: str | None
    tau_ms: float
    gain: float
    threshold: float | None
    indices: np.ndarray
    rate_hz: float = 0.0


class HeadlessVNCMotorPort:
    """Fast, physics-free 1 ms Hill-muscle VNC motor output port for FlyNet."""

    def __init__(
        self,
        engine: Any | None = None,
        octopamine: float = 0.35,
        enable_proprioception: bool = True,
        dt_ms: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.octopamine = float(np.clip(octopamine, 0.0, 1.0))
        self.enable_proprioception = bool(enable_proprioception)
        self.dt_ms = float(dt_ms)
        self._seed = int(seed)

        dt = self.dt_ms
        self._stp_fac_dec = np.exp(-dt / _TAU_FAC_MS)
        self._stp_rec_dec = np.exp(-dt / _TAU_REC_MS)
        self._iia_dec = math.exp(-dt / 7.0)
        self._iib_dec = math.exp(-dt / 2.8)
        self._des_dec = math.exp(-dt / 24.0)
        self._ca_dec = np.exp(-dt / _TAU_CA_MS)

        self._engine: Any | None = None
        self._mn_flat_idx = np.empty(0, dtype=np.int64)
        self._mn_flat_dst = np.empty(0, dtype=np.int64)
        self._sn_flat_idx = np.empty(0, dtype=np.int64)
        self._sn_flat_ch = np.empty(0, dtype=np.int64)
        self._sn_has_dups = False
        self._sn_uniq_idx = np.empty(0, dtype=np.int64)
        self._sn_uniq_inv = np.empty(0, dtype=np.int64)
        self._eff_indices: dict[str, np.ndarray] = {}
        self._eff_rates_hz: dict[str, float] = {}
        self._custom_channels: dict[str, _CustomChannel] = {}
        self._ttm_flat_idx = np.empty(0, dtype=np.int64)
        self._ttm_flat_dst = np.empty(0, dtype=np.int64)
        self._oa_eff_idx = np.empty(0, dtype=np.int64)
        self._oa_eff_rate_hz = 0.0
        self._in09_19_idx = np.empty(0, dtype=np.int64)
        self._in09_19_rate_hz = 0.0

        self._mn_buf = np.zeros((6, 12, 3), dtype=np.float64)
        self._ttm_buf = np.zeros(6, dtype=np.float64)
        self._last_output = MotorOutput()

        if engine is not None:
            self.bind_engine(engine)
        self.reset()

    def bind_engine(self, engine: Any) -> None:
        """Bind duck-typed engine for 6-leg MN pools, non-leg effectors, and SN channels."""
        self._engine = engine

        mn_idx_parts: list[np.ndarray] = []
        mn_dst_parts: list[np.ndarray] = []
        ttm_idx_parts: list[np.ndarray] = []
        ttm_dst_parts: list[np.ndarray] = []
        mn_pools = engine.get_leg_mn_pools() if hasattr(engine, "get_leg_mn_pools") else {}
        _pool_to_m = {
            0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4,
            7: 6, 8: 7, 9: 8, 10: 9, 11: 10, 12: 11,
        }
        for leg_i, leg in enumerate(LEG_NAMES_6):
            leg_dict = mn_pools.get(leg, {}) if isinstance(mn_pools, dict) else {}
            for p_i, pool in enumerate(MN_POOL_NAMES):
                pool_dict = leg_dict.get(pool, {}) if isinstance(leg_dict, dict) else {}
                for t_i, tier in enumerate(TIER_NAMES):
                    raw = pool_dict.get(tier, ()) if isinstance(pool_dict, dict) else ()
                    idx = _as_numpy_1d(raw).astype(np.int64, copy=False)
                    if idx.size == 0:
                        continue
                    if p_i == 13:  # TTM_jump
                        ttm_idx_parts.append(idx)
                        ttm_dst_parts.append(np.full(idx.size, leg_i, dtype=np.int64))
                    else:
                        dst_m = _pool_to_m[p_i]
                        mn_idx_parts.append(idx)
                        mn_dst_parts.append(np.full(idx.size, leg_i * 36 + dst_m * 3 + t_i, dtype=np.int64))
        self._mn_flat_idx = np.concatenate(mn_idx_parts) if mn_idx_parts else np.empty(0, dtype=np.int64)
        self._mn_flat_dst = np.concatenate(mn_dst_parts) if mn_dst_parts else np.empty(0, dtype=np.int64)
        self._ttm_flat_idx = np.concatenate(ttm_idx_parts) if ttm_idx_parts else np.empty(0, dtype=np.int64)
        self._ttm_flat_dst = np.concatenate(ttm_dst_parts) if ttm_dst_parts else np.empty(0, dtype=np.int64)
        self._oa_eff_idx = _resolve_query_indices(engine, ("vnc_efferent", "EN00B", "OA-VUM"))
        self._in09_19_idx = _resolve_query_indices(engine, ("IN09A", "IN19A"))

        sn_idx_parts: list[np.ndarray] = []
        sn_ch_parts: list[np.ndarray] = []
        sn_map = engine.get_leg_sn_channels() if hasattr(engine, "get_leg_sn_channels") else {}
        for leg_i, leg in enumerate(LEG_NAMES_6):
            leg_sn = sn_map.get(leg, {}) if isinstance(sn_map, dict) else {}
            for ch_i, ch in enumerate(SENSORY_CHANNELS_10):
                raw = leg_sn.get(ch, ()) if isinstance(leg_sn, dict) else ()
                idx = _as_numpy_1d(raw).astype(np.int64, copy=False)
                if idx.size == 0:
                    continue
                sn_idx_parts.append(idx)
                sn_ch_parts.append(np.full(idx.size, leg_i * 10 + ch_i, dtype=np.int64))
        if sn_idx_parts:
            self._sn_flat_idx = np.concatenate(sn_idx_parts)
            self._sn_flat_ch = np.concatenate(sn_ch_parts)
            uniq, inv = np.unique(self._sn_flat_idx, return_inverse=True)
            self._sn_has_dups = uniq.size != self._sn_flat_idx.size
            self._sn_uniq_idx = uniq
            self._sn_uniq_inv = inv
        else:
            self._sn_flat_idx = np.empty(0, dtype=np.int64)
            self._sn_flat_ch = np.empty(0, dtype=np.int64)
            self._sn_has_dups = False
            self._sn_uniq_idx = np.empty(0, dtype=np.int64)
            self._sn_uniq_inv = np.empty(0, dtype=np.int64)

        def _union(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            if a.size == 0:
                return b
            if b.size == 0:
                return a
            return np.unique(np.concatenate([a, b]))

        self._eff_indices = {
            "escape": _resolve_query_indices(engine, ("DN_escape", "DNp01_GF", "DNp01", "TTMn")),
            "halt": _resolve_query_indices(engine, ("DN_halt", "DNp09")),
            "groom": _resolve_query_indices(engine, ("DN_groom", "aDN1", "aDN2", "DNg11")),
            "backward": _resolve_query_indices(engine, ("DN_backward", "MDN")),
            "steer_L": _union(
                _resolve_query_indices(engine, ("DN_turn_L",)),
                _resolve_query_indices(engine, ("DNa02", "DNa01", "DNg13"), side="L"),
            ),
            "steer_R": _union(
                _resolve_query_indices(engine, ("DN_turn_R",)),
                _resolve_query_indices(engine, ("DNa02", "DNa01", "DNg13"), side="R"),
            ),
            "antigoal": _resolve_query_indices(engine, ("DN_antigoal", "DNa03", "PFL2")),
            "wing_L": _union(
                _resolve_query_indices(engine, ("DN_wing_L",)),
                _resolve_query_indices(engine, ("pIP10", "dPR1", "b1", "b2", "iii1", "i1", "hg1", "hg2", "hg3", "DLMn", "DVMn"), side="L"),
            ),
            "wing_R": _union(
                _resolve_query_indices(engine, ("DN_wing_R",)),
                _resolve_query_indices(engine, ("pIP10", "dPR1", "b1", "b2", "iii1", "i1", "hg1", "hg2", "hg3", "DLMn", "DVMn"), side="R"),
            ),
            "per": _resolve_query_indices(engine, ("MN_PER", "MN9")),
        }
        self._eff_rates_hz = {k: 0.0 for k in self._eff_indices}

        for ch in self._custom_channels.values():
            ch.indices = _resolve_query_indices(engine, ch.query, side=ch.side)

    def register_channel(
        self,
        name: str,
        query: int | str | Sequence[int | str],
        tau_ms: float = 15.0,
        gain: float = 1.0,
        threshold: float | None = None,
        side: str | None = None,
    ) -> np.ndarray:
        """Bind arbitrary neurons/populations to `out.custom_channels[name]`."""
        idx = _resolve_query_indices(self._engine, query, side=side)
        self._custom_channels[name] = _CustomChannel(
            name=name,
            query=query,
            side=side,
            tau_ms=max(0.5, float(tau_ms)),
            gain=float(gain),
            threshold=None if threshold is None else float(threshold),
            indices=idx,
            rate_hz=0.0,
        )
        return idx.copy()

    register_custom_channel = register_channel

    def unregister_channel(self, name: str) -> None:
        self._custom_channels.pop(name, None)

    def list_channels(self) -> list[str]:
        return list(self._custom_channels.keys())

    def reset(self) -> None:
        """Reset Hill muscle ODEs, virtual proprioception, and motor filters."""
        shape = (6, 12, 3)
        self._nmj_delay = np.zeros((NMJ_DELAY_MS, 6, 12, 3), dtype=np.float64)
        self._ttm_delay = np.zeros((2, 6), dtype=np.float64)
        self.stp_u = np.broadcast_to(_U0, shape).copy()
        self.stp_r = np.ones(shape, dtype=np.float64)
        self.g_iia = np.zeros(shape, dtype=np.float64)
        self.g_iib = np.zeros(shape, dtype=np.float64)
        self.des_iia = np.ones(shape, dtype=np.float64)
        self.des_iib = np.ones(shape, dtype=np.float64)
        self.calcium = np.zeros(shape, dtype=np.float64)
        self.activation = np.zeros(shape, dtype=np.float64)
        self.muscle_force_uN = np.zeros((6, 12), dtype=np.float64)
        self._ttm_act = np.zeros(6, dtype=np.float64)
        self.jump_force_uN = np.zeros(6, dtype=np.float64)
        self._oa_eff_rate_hz = 0.0
        self._in09_19_rate_hz = 0.0
        self._active_flex_ec = np.zeros(6, dtype=np.float64)
        self._active_ext_ec = np.zeros(6, dtype=np.float64)

        # Lightweight virtual leg kinematics for closed-loop synthetic proprioception
        self._q_ft = np.zeros(6, dtype=np.float64)      # rad relative to 90 deg neutral
        self._v_ft = np.zeros(6, dtype=np.float64)      # rad/s
        self._q_cxtr = np.zeros(6, dtype=np.float64)    # rad
        self._prev_theta_fti_deg = np.full(6, 90.0, dtype=np.float64)
        self._claw_hyst_deg = np.zeros(6, dtype=np.float64)
        self._virt_load_uN = np.full(6, 1.34, dtype=np.float64)  # 8.04 µN / 6 legs at rest
        self._prev_load_uN = self._virt_load_uN.copy()
        self._dfdt_uN_s = np.zeros(6, dtype=np.float64)
        self.g_mech_6x10 = np.zeros((6, 10), dtype=np.float64)
        self._sn_delay = np.zeros((ASCENDING_SN_DELAY_MS, 6, 10), dtype=np.float64)

        self._contacts = np.ones(6, dtype=bool)
        self._forward_filt = 0.0
        self._turn_filt = 0.0
        self._lateral_filt = 0.0

        for k in self._eff_rates_hz:
            self._eff_rates_hz[k] = 0.0
        for ch in self._custom_channels.values():
            ch.rate_hz = 0.0

        self.t_ms = 0
        self._update_virtual_proprioception()
        self._sn_delay[:] = self.g_mech_6x10[None, :, :]
        self._last_output = self._build_motor_output()

    def _extract_mn_from_spikes(self, spikes_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        buf = self._mn_buf
        ttm = self._ttm_buf
        buf.fill(0.0)
        ttm.fill(0.0)
        n = spikes_1d.size
        if n == 0:
            return buf, ttm
        if self._mn_flat_idx.size > 0:
            idx = self._mn_flat_idx
            dst = self._mn_flat_dst
            if idx.max() >= n:
                mask = idx < n
                idx = idx[mask]
                dst = dst[mask]
            if idx.size > 0:
                buf[:] = np.bincount(dst, weights=spikes_1d[idx], minlength=216).reshape(6, 12, 3)
        if self._ttm_flat_idx.size > 0:
            t_idx = self._ttm_flat_idx
            t_dst = self._ttm_flat_dst
            if t_idx.max() >= n:
                mask = t_idx < n
                t_idx = t_idx[mask]
                t_dst = t_dst[mask]
            if t_idx.size > 0:
                ttm[:] = np.bincount(t_dst, weights=spikes_1d[t_idx], minlength=6)
        return buf, ttm

    def _unpack_explicit_mn(self, mn_spikes: Any) -> tuple[np.ndarray, np.ndarray]:
        buf = self._mn_buf
        ttm = self._ttm_buf
        buf.fill(0.0)
        ttm.fill(0.0)
        if isinstance(mn_spikes, dict):
            src = mn_spikes["pools"] if "pools" in mn_spikes and isinstance(mn_spikes["pools"], dict) else mn_spikes
            mapping = {
                "Tr_dep": 0, "Tr_lev": 1, "Ti_flex": 2, "Ti_ext": 3,
                "Ta_dep": 4, "LTM": 4, "Ta_dep_LTM": 4, "Ta_lev": 5,
                "ThC_prom": 6, "ThC_rem": 7, "ThC_add": 8,
                "ThC_rot_ant": 9, "ThC_rot_post": 10, "Fe_red": 11,
            }
            for k, m_i in mapping.items():
                if k in src and src[k] is not None:
                    arr = np.asarray(src[k], dtype=np.float64)
                    if arr.shape == (6, 3):
                        buf[:, m_i, :] += arr
                    elif arr.shape == (6,):
                        buf[:, m_i, 0] += 0.50 * arr
                        buf[:, m_i, 1] += 0.30 * arr
                        buf[:, m_i, 2] += 0.20 * arr
            if "TTM_jump" in src and src["TTM_jump"] is not None:
                arr_t = np.asarray(src["TTM_jump"], dtype=np.float64)
                ttm[:] = arr_t.sum(axis=1) if arr_t.shape == (6, 3) else arr_t.reshape(6)
            return buf, ttm

        arr = np.asarray(mn_spikes, dtype=np.float64)
        if arr.shape == (6, 14, 3):
            buf[:, 0:4, :] = arr[:, 0:4, :]
            buf[:, 4, :] = arr[:, 4, :] + arr[:, 6, :]
            buf[:, 5, :] = arr[:, 5, :]
            buf[:, 6:12, :] = arr[:, 7:13, :]
            ttm[:] = arr[:, 13, :].sum(axis=1)
        elif arr.shape == (6, 12, 3):
            buf[:] = arr
        elif arr.shape == (6, 7, 3):
            buf[:, 0:4, :] = arr[:, 0:4, :]
            buf[:, 4, :] = arr[:, 4, :] + arr[:, 6, :]
            buf[:, 5, :] = arr[:, 5, :]
        elif arr.shape == (6, 6, 3):
            buf[:, 0:6, :] = arr
        elif arr.shape == (6, 2, 3):
            flx, ext = arr[:, 0, :], arr[:, 1, :]
            buf[:, 0, :] = 0.90 * flx
            buf[:, 1, :] = 0.75 * ext
            buf[:, 2, :] = 1.00 * flx
            buf[:, 3, :] = 1.00 * ext
            buf[:, 4, :] = 0.80 * flx
            buf[:, 5, :] = 0.65 * ext
        else:
            raise ValueError(f"Unsupported mn_spikes shape {arr.shape}")
        return buf, ttm

    def _step_hill_muscles(self, incoming_6x6x3: np.ndarray, oa: float) -> None:
        """Advance vectorized 3-tier STP + GluRIIA/IIB + Hill muscle ODE."""
        dt = self.dt_ms
        self.stp_u = _U0 + (self.stp_u - _U0) * self._stp_fac_dec
        self.stp_r = 1.0 - (1.0 - self.stp_r) * self._stp_rec_dec

        oa_rel = 1.0 + 0.28 * oa
        q_rel = self.stp_u * self.stp_r * incoming_6x6x3 * oa_rel

        has_sp = incoming_6x6x3 > 0.0
        if np.any(has_sp):
            frac = np.minimum(1.0, incoming_6x6x3 / _POOL_NEFF[None, :, :])
            u_next = self.stp_u + _U0 * (1.0 - self.stp_u) * frac
            r_next = np.maximum(0.05, self.stp_r * (1.0 - self.stp_u * frac))
            self.stp_u = np.where(has_sp, u_next, self.stp_u)
            self.stp_r = np.where(has_sp, r_next, self.stp_r)

        self.des_iia = 1.0 - (1.0 - self.des_iia) * self._des_dec
        self.des_iib = 1.0 - (1.0 - self.des_iib) * self._des_dec
        self.g_iia = self.g_iia * self._iia_dec + self.des_iia * q_rel
        self.g_iib = self.g_iib * self._iib_dec + self.des_iib * q_rel
        if np.any(has_sp):
            q_eff = np.minimum(q_rel, 2.5)
            self.des_iia = np.maximum(0.25, self.des_iia * (1.0 - 0.015 * q_eff))
            self.des_iib = np.maximum(0.20, self.des_iib * (1.0 - 0.07 * q_eff))

        g_nmj = _FRAC_IIA * self.g_iia + _FRAC_IIB * self.g_iib
        self.calcium *= self._ca_dec
        self.calcium += (1.0 - self.calcium) * (1.0 - np.exp(-_CA_GAIN * g_nmj))
        ca3 = self.calcium * self.calcium * self.calcium
        a_inf = ca3 / (_K50_CUBED + ca3)

        tau_fall_eff = _TAU_FALL_MS / (1.0 + 0.60 * oa)
        a_rise = 1.0 - np.exp(-dt / _TAU_RISE_MS)
        a_fall = 1.0 - np.exp(-dt / tau_fall_eff)
        alpha = np.where(a_inf > self.activation, a_rise, a_fall)
        self.activation += (a_inf - self.activation) * alpha

        act_w = (self.activation * _TIER_W[None, None, :]).sum(axis=2)
        self.muscle_force_uN[:] = act_w * _MUSCLE_MAX_FORCE_UN[None, :]
        gaba_boost = 1.0 + 0.35 * min(1.0, self._in09_19_rate_hz / 40.0)
        self._active_flex_ec[:] = np.clip(act_w[:, 2] * 1.35 * gaba_boost, 0.0, 1.5)
        self._active_ext_ec[:] = np.clip(act_w[:, 3] * 1.35 * gaba_boost, 0.0, 1.5)

    def _update_virtual_proprioception(self) -> None:
        """Advance lightweight virtual joint mechanics and compute 10-ch SN conductances."""
        dt_s = self.dt_ms * 0.001
        f = self.muscle_force_uN  # (6, 6): Tr_dep, Tr_lev, Ti_flex, Ti_ext, Ta_dep_LTM, Ta_lev

        # Damped virtual FTi & CxTr joint angles driven by antagonist muscle forces
        ft_target = np.clip((f[:, 2] - f[:, 3]) / 120.0, -0.95, 0.95)
        a_q = 1.0 - math.exp(-self.dt_ms / 14.0)
        q_ft_new = self._q_ft + a_q * (ft_target - self._q_ft)
        self._v_ft[:] = (q_ft_new - self._q_ft) / dt_s
        self._q_ft[:] = q_ft_new

        cx_target = np.clip((f[:, 0] - f[:, 1]) / 180.0, -0.75, 0.75)
        self._q_cxtr += a_q * (cx_target - self._q_cxtr)

        # Virtual stance load (µN): resting body weight share (~1.34 µN/leg) + active depression - levation
        raw_load = np.maximum(0.0, 1.34 + 0.35 * f[:, 0] + 0.25 * f[:, 4] - 0.55 * f[:, 1] - 0.30 * f[:, 5])
        inst_dfdt = (raw_load - self._prev_load_uN) / dt_s
        self._prev_load_uN[:] = raw_load
        self._virt_load_uN[:] = raw_load
        a_df = 1.0 - math.exp(-self.dt_ms / 3.0)
        self._dfdt_uN_s += a_df * (inst_dfdt - self._dfdt_uN_s)

        # Hysteretic stance contact state
        for i in range(6):
            if self._contacts[i]:
                if raw_load[i] < 0.35:
                    self._contacts[i] = False
            else:
                if raw_load[i] > 0.75:
                    self._contacts[i] = True

        # 10-channel NOMPC/Piezo receptor conductances (nS) with rate-independent Claw backlash (Mamiya 2018)
        theta_fti_deg = 90.0 - np.degrees(self._q_ft)
        dtheta = theta_fti_deg - self._prev_theta_fti_deg
        self._prev_theta_fti_deg[:] = theta_fti_deg
        self._claw_hyst_deg[:] = np.clip(self._claw_hyst_deg - 1.4 * dtheta, -6.5, 6.5)
        theta_eff = theta_fti_deg - self._claw_hyst_deg

        g = self.g_mech_6x10
        g[:, 0] = 1.48 / (1.0 + np.exp((theta_eff - 76.5) / 14.5))
        g[:, 1] = 1.48 / (1.0 + np.exp((103.5 - theta_eff) / 14.5))
        v_flx = np.maximum(0.0, self._v_ft) ** 1.2
        v_ext = np.maximum(0.0, -self._v_ft) ** 1.2
        # Dallmann et al. (Nature 2025): IN09A/19A selective FeCO Hook reafference cancellation (spares Claw g[:, 0:2]!)
        g[:, 2] = (1.85 * (v_flx / (3.2 ** 1.2 + v_flx))) / (1.0 + 4.5 * np.clip(self._active_flex_ec, 0.0, 1.5))
        g[:, 3] = (1.85 * (v_ext / (3.2 ** 1.2 + v_ext))) / (1.0 + 4.5 * np.clip(self._active_ext_ec, 0.0, 1.5))
        club_in = np.abs(self._v_ft) / 6.0 + np.abs(self._dfdt_uN_s) / 4000.0
        club_p = club_in ** 1.1
        g[:, 4] = 2.20 * (club_p / (0.45 ** 1.1 + club_p))
        cx_deg = np.degrees(self._q_cxtr)
        g[:, 5] = 1.75 / (1.0 + np.exp(-(np.abs(cx_deg) - 22.0) / 4.5))
        # SNpp52 trochanteral hair plate fires on upward swing levation (-cx_deg > 20 deg)
        g[:, 6] = 1.75 / (1.0 + np.exp(-(-cx_deg - 20.0) / 5.0))
        s_cs = np.maximum(0.0, raw_load + 0.012 * self._dfdt_uN_s)
        g[:, 7] = 2.00 * (s_cs / (20.0 + s_cs))
        s_ta = np.abs(self._dfdt_uN_s) / 2500.0 + 0.35 * (raw_load / (8.0 + raw_load))
        g[:, 8] = 1.90 * (s_ta / (0.35 + s_ta))
        s_br = 0.025 + np.abs(self._v_ft) / 15.0 + 0.08 * (raw_load / (20.0 + raw_load))
        g[:, 9] = 1.40 * (s_br / (1.0 + s_br))

    def _inject_delayed_proprioception(self, engine: Any | None) -> None:
        slot = self.t_ms % ASCENDING_SN_DELAY_MS
        delayed_g = self._sn_delay[slot].copy()
        self._sn_delay[slot] = self.g_mech_6x10

        eng = engine if engine is not None else self._engine
        if not self.enable_proprioception or eng is None or not hasattr(eng, "add_external_conductance"):
            return
        if self._sn_flat_idx.size == 0:
            return

        g_vec = delayed_g.ravel()[self._sn_flat_ch].astype(np.float32, copy=False)
        if not self._sn_has_dups:
            eng.add_external_conductance(self._sn_flat_idx, g_exc_nS=g_vec)
        else:
            sum_g = np.zeros(self._sn_uniq_idx.size, dtype=np.float32)
            np.add.at(sum_g, self._sn_uniq_inv, g_vec)
            eng.add_external_conductance(self._sn_uniq_idx, g_exc_nS=sum_g)

    def _update_effectors_and_custom(self, spikes_1d: np.ndarray) -> None:
        alpha_eff = 1.0 - math.exp(-self.dt_ms / 15.0)
        n = spikes_1d.size
        for name, idx in self._eff_indices.items():
            if idx.size == 0 or n == 0:
                self._eff_rates_hz[name] *= (1.0 - alpha_eff)
                continue
            valid = idx[idx < n]
            inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * 1000.0 if valid.size > 0 else 0.0
            self._eff_rates_hz[name] += alpha_eff * (inst_hz - self._eff_rates_hz[name])

        for ch in self._custom_channels.values():
            alpha = 1.0 - math.exp(-self.dt_ms / ch.tau_ms)
            if ch.indices.size == 0 or n == 0:
                ch.rate_hz *= (1.0 - alpha)
            else:
                valid = ch.indices[ch.indices < n]
                inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * 1000.0 if valid.size > 0 else 0.0
                ch.rate_hz += alpha * (inst_hz - ch.rate_hz)

    def _build_motor_output(self) -> MotorOutput:
        f = self.muscle_force_uN
        # Per-leg net downward/stance power-stroke drive normalized to [0, 1]
        leg_power = np.maximum(
            0.0,
            0.45 * f[:, 0] + 0.35 * f[:, 2] + 0.25 * f[:, 4] - 0.35 * f[:, 1] - 0.15 * f[:, 5],
        )
        leg_flex_norm = np.tanh(leg_power / 65.0).astype(np.float32)

        p_left = float(np.mean(leg_power[_LEFT_LEGS]))
        p_right = float(np.mean(leg_power[_RIGHT_LEGS]))

        def _norm_eff(key: str, scale_hz: float = 80.0) -> float:
            r = self._eff_rates_hz.get(key, 0.0)
            return float(np.clip(1.0 - math.exp(-r / scale_hz), 0.0, 1.0)) if r > 0.0 else 0.0

        back_drive = _norm_eff("backward", 60.0)
        halt_drive = _norm_eff("halt", 60.0)
        steer_l = _norm_eff("steer_L", 70.0)
        steer_r = _norm_eff("steer_R", 70.0)
        u_anti = _norm_eff("antigoal", 45.0)

        # ThC_rem (f[:, 7]) vs ThC_prom (f[:, 6]) + dynamic stepping velocity (eliminates static-push stall!)
        thc_net = float(np.mean(f[:, 7] - f[:, 6]))
        thc_walk = math.tanh(thc_net / 35.0)
        step_activity = math.tanh(float(np.mean(np.abs(self._v_ft))) / 1.2)
        fwd_raw = 0.65 * step_activity * math.tanh(0.5 * (p_left + p_right) / 55.0) + 0.55 * thc_walk - 0.65 * back_drive
        fwd_raw *= (1.0 - 0.85 * halt_drive) * (1.0 - 0.62 * u_anti)
        fwd_target = float(np.clip(fwd_raw, -0.8, 1.0))

        # Turn in [-1, +1] (<0 left, >0 right):
        # Left legs pushing harder (p_left > p_right) OR right steering DN (steer_r > steer_l) -> turn > 0 (right)
        leg_asym = math.tanh((p_left - p_right) / 40.0)
        dn_asym = steer_r - steer_l
        raw_asym = 0.70 * leg_asym + 0.55 * dn_asym
        anti_break = (0.48 * u_anti * (1.0 if raw_asym >= 0.0 else -1.0)) if abs(raw_asym) < 0.08 else 0.0
        turn_target = float(np.clip(raw_asym * (1.0 + 1.65 * u_anti) + anti_break, -1.0, 1.0))

        # Lateral strafe in [-1, +1] from middle-leg (T2_L vs T2_R) depression asymmetry
        lat_target = float(np.clip(math.tanh((f[1, 0] - f[3, 0]) / 70.0), -1.0, 1.0))

        a_out = 1.0 - math.exp(-self.dt_ms / 12.0)
        self._forward_filt += a_out * (fwd_target - self._forward_filt)
        self._turn_filt += a_out * (turn_target - self._turn_filt)
        self._lateral_filt += a_out * (lat_target - self._lateral_filt)

        custom_out: dict[str, float] = {}
        for name, ch in self._custom_channels.items():
            val = ch.gain * (ch.rate_hz / 100.0)
            if ch.threshold is not None:
                val = 1.0 if val >= ch.threshold else 0.0
            custom_out[name] = float(val)

        ttm_jump_norm = float(np.clip(self.jump_force_uN.sum() / 480.0, 0.0, 1.0))
        leg_mech_uW = float(np.sum(np.abs(f[:, 2] - f[:, 3]) * np.abs(self._v_ft) * 0.94) * 1e-3)
        leg_metab_uW = leg_mech_uW / 0.12
        return MotorOutput(
            forward=float(self._forward_filt),
            turn=float(self._turn_filt),
            lateral=float(self._lateral_filt),
            escape_jump=max(_norm_eff("escape", 50.0), ttm_jump_norm),
            freeze_halt=halt_drive,
            groom=_norm_eff("groom", 60.0),
            wing_left=_norm_eff("wing_L", 80.0),
            wing_right=_norm_eff("wing_R", 80.0),
            proboscis_extension=_norm_eff("per", 60.0),
            leg_flexion=leg_flex_norm,
            leg_contacts=self._contacts.copy(),
            joint_angles_rad=None,
            body_pose={
                "leg_power_uW": leg_metab_uW,
                "flight_power_uW": 0.0,
                "muscle_power_uW": leg_metab_uW,
            },
            custom_channels=custom_out,
        )

    def step_1ms(
        self,
        spikes: Any | None = None,
        *,
        engine: Any | None = None,
        octopamine: float | None = None,
        mn_spikes: Any | None = None,
        inject_proprioception: bool = True,
    ) -> MotorOutput:
        """Advance headless Hill-muscle VNC integrator and virtual proprioception by 1 ms."""
        oa_base = self.octopamine if octopamine is None else float(np.clip(octopamine, 0.0, 1.0))

        spikes_1d = np.empty(0, dtype=np.float64)
        if mn_spikes is not None:
            counts, ttm_counts = self._unpack_explicit_mn(mn_spikes)
        elif isinstance(spikes, dict) or (
            isinstance(spikes, np.ndarray) and spikes.ndim == 3 and spikes.shape[0] == 6
        ):
            counts, ttm_counts = self._unpack_explicit_mn(spikes)
        else:
            spikes_1d = _as_numpy_1d(spikes).astype(np.float64, copy=False)
            counts, ttm_counts = self._extract_mn_from_spikes(spikes_1d)

        # Peripheral EN00B* (OA-VUM) VNC octopaminergic efferent gain modulation & IN09A/19A premotor rate
        if spikes_1d.size > 0 and self._oa_eff_idx.size > 0:
            valid_oa = self._oa_eff_idx[self._oa_eff_idx < spikes_1d.size]
            oa_hz = (float(np.sum(spikes_1d[valid_oa])) / valid_oa.size) * 1000.0 if valid_oa.size > 0 else 0.0
        else:
            oa_hz = 0.0
        if spikes_1d.size > 0 and self._in09_19_idx.size > 0:
            valid_in = self._in09_19_idx[self._in09_19_idx < spikes_1d.size]
            in_hz = (float(np.sum(spikes_1d[valid_in])) / valid_in.size) * 1000.0 if valid_in.size > 0 else 0.0
        else:
            in_hz = 0.0
        self._in09_19_rate_hz += (1.0 - math.exp(-self.dt_ms / 18.0)) * (in_hz - self._in09_19_rate_hz)
        self._oa_eff_rate_hz += (1.0 - math.exp(-self.dt_ms / 60.0)) * (oa_hz - self._oa_eff_rate_hz)
        oa = float(np.clip(oa_base + (0.55 * (1.0 - math.exp(-self._oa_eff_rate_hz / 25.0)) if octopamine is None else 0.0), 0.0, 1.0))

        slot = self.t_ms % NMJ_DELAY_MS
        incoming = self._nmj_delay[slot].copy()
        self._nmj_delay[slot] = counts

        ttm_slot = self.t_ms % 2
        inc_ttm = self._ttm_delay[ttm_slot].copy()
        self._ttm_delay[ttm_slot] = ttm_counts
        self._ttm_act = np.maximum(self._ttm_act * math.exp(-self.dt_ms / 3.5), np.minimum(1.0, inc_ttm))
        ttm_scale = np.array([40.0, 240.0, 40.0, 240.0, 30.0, 30.0], dtype=np.float64)
        self.jump_force_uN[:] = self._ttm_act * ttm_scale

        self._step_hill_muscles(incoming, oa)
        self.t_ms += 1
        self._update_virtual_proprioception()
        if inject_proprioception:
            self._inject_delayed_proprioception(engine)
        self._update_effectors_and_custom(spikes_1d)
        self._last_output = self._build_motor_output()
        return self._last_output

    def step(
        self,
        spikes: Any | None = None,
        *,
        dt_ms: float = 1.0,
        engine: Any | None = None,
        octopamine: float | None = None,
        mn_spikes: Any | None = None,
        inject_proprioception: bool = True,
    ) -> MotorOutput:
        if isinstance(spikes, np.ndarray) and spikes.ndim == 2:
            out = self._last_output
            for t in range(spikes.shape[0]):
                out = self.step_1ms(
                    spikes[t],
                    engine=engine,
                    octopamine=octopamine,
                    inject_proprioception=inject_proprioception,
                )
            return out
        n_steps = max(1, int(round(dt_ms)))
        out = self._last_output
        for _ in range(n_steps):
            out = self.step_1ms(
                spikes,
                engine=engine,
                octopamine=octopamine,
                mn_spikes=mn_spikes,
                inject_proprioception=inject_proprioception,
            )
        return out

    def read_output(self) -> MotorOutput:
        return self._last_output

    def get_sensory_conductances(self) -> np.ndarray:
        return self.g_mech_6x10.copy()

    def assay_continuum_gait(
        self,
        speed_drive: float,
        duration_ms: int = 320,
    ) -> tuple[float, int]:
        """Simulate Mendes (2013) / DeAngelis (2019) speed-continuum stepping with Cruse Rule 1 coordination.

        Fixes swing duration at `T_swing = 34 ms` while modulating stance duration `T_stance(u) = 34 / (0.14 + 0.92 u)`
        and enforcing Cruse Rule 1 adjacent-ipsilateral & contralateral swing exclusion across
        `("T1_L", "T2_L", "T1_R", "T2_R", "T3_L", "T3_R")`.

        Returns:
            `(mean_stance_duty_factor, adjacent_ipsilateral_simultaneous_swing_count)`
        """
        u = float(np.clip(speed_drive, 0.02, 1.0))
        t_swing = 34.0
        t_stance = t_swing / (0.14 + 0.92 * u)
        t_cyc = t_swing + t_stance
        lag = max(0.0, min(36.0, 0.65 * (t_stance - t_swing)))

        # Leg indices: 0=T1_L, 1=T2_L, 2=T1_R, 3=T2_R, 4=T3_L, 5=T3_R
        # Continuous metachronal-to-tripod phase initialization:
        #   Left posterior-to-anterior: T3_L (0) -> T2_L (lag vs 0.5*T_cyc) -> T1_L (2*lag vs 0)
        tripod_blend = float(np.clip((u - 0.35) / 0.40, 0.0, 1.0))
        wave_off = np.array([2.0 * lag, lag, 0.5 * t_cyc + 2.0 * lag, 0.5 * t_cyc + lag, 0.0, 0.5 * t_cyc]) % t_cyc
        tripod_off = np.array([0.0, 0.5 * t_cyc, 0.5 * t_cyc, 0.0, 0.0, 0.5 * t_cyc])
        init_off = (1.0 - tripod_blend) * wave_off + tripod_blend * tripod_off

        in_swing = np.zeros(6, dtype=bool)
        timer_ms = init_off.copy()

        adj_ipsi: tuple[tuple[int, ...], ...] = (
            (1,),     # 0: T1_L neighbors T2_L
            (0, 4),   # 1: T2_L neighbors T1_L, T3_L
            (3,),     # 2: T1_R neighbors T2_R
            (2, 5),   # 3: T2_R neighbors T1_R, T3_R
            (1,),     # 4: T3_L neighbors T2_L
            (3,),     # 5: T3_R neighbors T2_R
        )
        contra = (2, 3, 0, 1, 5, 4)
        adj_pairs = ((0, 1), (1, 4), (2, 3), (3, 5))
        eval_order = (4, 5, 1, 3, 0, 2)  # Posterior-to-anterior Cruse wave priority

        stance_leg_ms = 0
        adj_clashes = 0
        n_steps = max(1, int(duration_ms))

        for _ in range(n_steps):
            timer_ms -= 1.0
            # 1) Touch down any leg completing its 34 ms swing first
            for leg_i in eval_order:
                if in_swing[leg_i] and timer_ms[leg_i] <= 0.0:
                    in_swing[leg_i] = False
                    timer_ms[leg_i] = t_stance

            # 2) Lift off ready stance legs strictly obeying Cruse Rule 1 & contralateral anti-phase
            for leg_i in eval_order:
                if (not in_swing[leg_i]) and timer_ms[leg_i] <= 0.0:
                    ipsi_busy = any(in_swing[nb] for nb in adj_ipsi[leg_i])
                    contra_busy = in_swing[contra[leg_i]]
                    if not ipsi_busy and not contra_busy:
                        in_swing[leg_i] = True
                        timer_ms[leg_i] = t_swing

            stance_leg_ms += int(np.sum(~in_swing))
            for a_i, b_i in adj_pairs:
                if in_swing[a_i] and in_swing[b_i]:
                    adj_clashes += 1

        duty = float(stance_leg_ms) / float(6 * n_steps)
        return duty, adj_clashes
