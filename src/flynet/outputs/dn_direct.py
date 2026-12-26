"""Direct Descending-Neuron Neural Interface Port (`DirectDNNeuralInterfacePort`).

Low-latency neural decoder reading spikes directly from verified `MaleCNS v1.0`
Descending Neuron (DN) and head-motor ensembles with causal exponential synaptic
filters (`tau = 15 ms` default) -> normalized `MotorOutput`.

Built-in decoded populations:
  - `DN_forward` (+ bilateral forward-walking DNs `DNg97`, `DNg14`, `DNb02`, `BDN2`)
  - `DN_backward` (`MDN`)
  - `DN_turn_L` vs `DN_turn_R` (including `DNa02`, `DNa01`, `DNg13` split by hemisphere)
  - `DN_escape` (`DNp01` Giant Fiber / `TTMn`)
  - `DN_halt` (`DNg60`/`Bluebell`, `GNG458`/`Foxglove`, `DNg93`, `DNp42`)
  - `DN_freeze` (`DNp09` pursuit/freeze, cleanly separated from `DN_halt`)
  - `DN_groom` (`DNg62`/`aDN1`, `DNge078`/`aDN2`, `DNg11`, `DNg12`, `DNp13`, `DNb01`, `DNg27`)
  - `DN_flight` (`DNg02` bilateral wing-stroke flight throttle; Namiki et al. 2022)
  - `DN_wing_L` / `DN_wing_R` (`pIP10`, `dPR1`, `DNg02`)
  - `MN_PER` (`MN9` proboscis extension motor neurons)

Also exposes `register_channel(name, query, tau_ms=15.0, gain=1.0, threshold=None)`
so any user can bind arbitrary neurons or populations to custom game buttons/axes
(`out.custom_channels["fire_button"]`, `out.custom_channels["paddle_up"]`, etc.)
in one line of Python.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from flynet.types import MotorOutput


def _as_numpy_1d(arr: Any) -> np.ndarray:
    if arr is None:
        return np.empty(0, dtype=np.float64)
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy().ravel()
    return np.asarray(arr).ravel()


def _build_readout_tensor(indices: np.ndarray, device: Any | None = None) -> Any | None:
    """Construct optional compact PyTorch index tensor for low-PCIe GPU spike readout."""
    if indices.size == 0:
        return None
    try:
        import torch

        t = torch.as_tensor(indices, dtype=torch.long)
        if device is not None:
            t = t.to(device=device)
        return t
    except Exception:
        return None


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


def _union_indices(*arrays: np.ndarray) -> np.ndarray:
    non_empty = [a for a in arrays if a.size > 0]
    if not non_empty:
        return np.empty(0, dtype=np.int64)
    if len(non_empty) == 1:
        return non_empty[0]
    return np.unique(np.concatenate(non_empty))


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


class DirectDNNeuralInterfacePort:
    """Low-latency direct Descending Neuron -> `MotorOutput` neural interface."""

    def __init__(
        self,
        engine: Any | None = None,
        tau_ms: float = 15.0,
        dt_ms: float = 1.0,
        rate_scale_hz: float = 60.0,
    ) -> None:
        self.tau_ms = max(0.5, float(tau_ms))
        self.dt_ms = float(dt_ms)
        self.rate_scale_hz = max(1.0, float(rate_scale_hz))
        self._alpha_default = 1.0 - math.exp(-self.dt_ms / self.tau_ms)

        self._engine: Any | None = None
        self._dn_indices: dict[str, np.ndarray] = {}
        self._dn_rates_hz: dict[str, float] = {
            k: 0.0
            for k in (
                "DN_forward",
                "DN_backward",
                "DN_turn_L",
                "DN_turn_R",
                "DN_lateral_L",
                "DN_lateral_R",
                "DN_antigoal",
                "DN_escape",
                "DN_halt",
                "DN_freeze",
                "DN_groom",
                "DN_groom_ant",
                "DN_groom_post",
                "DN_flight",
                "DN_wing_L",
                "DN_wing_R",
                "MN_PER",
            )
        }
        self._pose_indices: dict[str, np.ndarray] = {}
        self._pose_rates_hz: dict[str, float] = {
            k: 0.0
            for k in (
                "neck_yaw_L",
                "neck_yaw_R",
                "neck_roll_L",
                "neck_roll_R",
                "neck_pit_up",
                "neck_pit_dn",
                "amn_abd_L",
                "amn_abd_R",
                "amn_add_L",
                "amn_add_R",
            )
        }
        self._head_angles_rad = np.zeros(3, dtype=np.float64)
        self._ant_angles_rad = np.zeros(2, dtype=np.float64)
        self._ant_theta_slow = np.zeros(2, dtype=np.float64)
        self._ant_theta_fast = np.zeros(2, dtype=np.float64)
        self._custom_channels: dict[str, _CustomChannel] = {}
        self._readout_union_idx = np.empty(0, dtype=np.int64)
        self._readout_idx_gpu: Any | None = None
        self._compact_spikes_buf = np.empty(0, dtype=np.float64)
        self.t_ms = 0
        self._last_output = MotorOutput()

        if engine is not None:
            self.bind_engine(engine)
        self.reset()

    def _rebuild_readout_union(self) -> None:
        parts: list[np.ndarray] = [arr for arr in self._dn_indices.values() if arr.size > 0]
        parts.extend(arr for arr in self._pose_indices.values() if arr.size > 0)
        parts.extend(ch.indices for ch in self._custom_channels.values() if ch.indices.size > 0)
        if parts:
            union_idx = np.unique(np.concatenate(parts)).astype(np.int64, copy=False)
            self._readout_union_idx = union_idx
            self._compact_spikes_buf = np.zeros(int(union_idx[-1]) + 1, dtype=np.float64)
        else:
            self._readout_union_idx = np.empty(0, dtype=np.int64)
            self._compact_spikes_buf = np.empty(0, dtype=np.float64)
        dev = getattr(self._engine, "device", None) if self._engine is not None else None
        self._readout_idx_gpu = _build_readout_tensor(self._readout_union_idx, device=dev)

    def _spikes_to_numpy_1d(self, spikes: Any) -> np.ndarray:
        if spikes is None:
            return np.empty(0, dtype=np.float64)
        if hasattr(spikes, "detach"):
            if getattr(spikes, "device", None) is not None and spikes.device.type != "cpu":
                n = int(spikes.numel())
                if n == 0 or self._readout_union_idx.size == 0:
                    return np.empty(0, dtype=np.float64)
                idx_t = self._readout_idx_gpu
                if idx_t is None or idx_t.device != spikes.device:
                    idx_t = _build_readout_tensor(self._readout_union_idx, device=spikes.device)
                    self._readout_idx_gpu = idx_t
                if idx_t is None:
                    return _as_numpy_1d(spikes).astype(np.float64, copy=False)
                valid_u = self._readout_union_idx
                if int(valid_u[-1]) >= n:
                    mask = valid_u < n
                    valid_u = valid_u[mask]
                    if valid_u.size == 0:
                        return np.empty(0, dtype=np.float64)
                    idx_sel = _build_readout_tensor(valid_u, device=spikes.device)
                else:
                    idx_sel = idx_t
                vals = spikes.reshape(-1).index_select(0, idx_sel).detach().cpu().numpy()
                self._compact_spikes_buf[valid_u] = vals
                return self._compact_spikes_buf[: min(n, self._compact_spikes_buf.size)]
            return spikes.detach().numpy().ravel().astype(np.float64, copy=False)
        return np.asarray(spikes, dtype=np.float64).ravel()

    def bind_engine(self, engine: Any) -> None:
        """Bind a duck-typed FlyNet engine and resolve MaleCNS DN ensembles."""
        self._engine = engine

        dnb01_idx = _resolve_query_indices(engine, ("DNb01",))
        dn_fwd_raw = _union_indices(
            _resolve_query_indices(engine, ("DN_forward",)),
            _resolve_query_indices(engine, ("DNg97", "DNg14", "DNb02", "BDN2", "DNg100", "DNb08")),
        )
        # Ensure posterior-grooming DNb01 is never pooled into DN_forward
        dn_fwd = np.setdiff1d(dn_fwd_raw, dnb01_idx, assume_unique=True) if dnb01_idx.size > 0 else dn_fwd_raw
        dn_groom_ant = _resolve_query_indices(engine, ("DNg62", "DNge078", "aDN1", "aDN2", "DNg11", "DNg12"))
        dn_groom_post = _resolve_query_indices(engine, ("DNp13", "DNb01", "DNg27"))
        dn_freeze = _resolve_query_indices(engine, ("DN_freeze", "DNp09"))
        dn_halt_raw = _resolve_query_indices(
            engine,
            ("DN_halt", "DN_Bluebell", "DN_Foxglove", "DNg60", "GNG458", "DNg93", "DNp42"),
        )
        dn_halt = np.setdiff1d(dn_halt_raw, dn_freeze, assume_unique=True) if dn_freeze.size > 0 else dn_halt_raw

        self._dn_indices = {
            "DN_forward": dn_fwd,
            "DN_backward": _resolve_query_indices(engine, ("DN_backward", "MDN")),
            "DN_turn_L": _union_indices(
                _resolve_query_indices(engine, ("DN_turn_L",)),
                _resolve_query_indices(engine, ("DNa02", "DNa01", "DNg13"), side="L"),
            ),
            "DN_turn_R": _union_indices(
                _resolve_query_indices(engine, ("DN_turn_R",)),
                _resolve_query_indices(engine, ("DNa02", "DNa01", "DNg13"), side="R"),
            ),
            "DN_lateral_L": _union_indices(
                _resolve_query_indices(engine, ("DN_lateral_L",)),
                _resolve_query_indices(engine, ("DNg13",), side="L"),
            ),
            "DN_lateral_R": _union_indices(
                _resolve_query_indices(engine, ("DN_lateral_R",)),
                _resolve_query_indices(engine, ("DNg13",), side="R"),
            ),
            "DN_antigoal": _resolve_query_indices(engine, ("DN_antigoal", "DNa03", "PFL2")),
            "DN_escape": _resolve_query_indices(engine, ("DN_escape", "DNp01_GF", "DNp01", "TTMn")),
            "DN_halt": dn_halt,
            "DN_freeze": dn_freeze,
            "DN_groom": _union_indices(
                _resolve_query_indices(engine, ("DN_groom",)),
                dn_groom_ant,
                dn_groom_post,
            ),
            "DN_groom_ant": dn_groom_ant,
            "DN_groom_post": dn_groom_post,
            "DN_flight": _resolve_query_indices(engine, ("DNg02",)),
            "DN_wing_L": _union_indices(
                _resolve_query_indices(engine, ("DN_wing_L",)),
                _resolve_query_indices(engine, ("pIP10", "dPR1", "DNg02"), side="L"),
            ),
            "DN_wing_R": _union_indices(
                _resolve_query_indices(engine, ("DN_wing_R",)),
                _resolve_query_indices(engine, ("pIP10", "dPR1", "DNg02"), side="R"),
            ),
            "MN_PER": _resolve_query_indices(engine, ("MN_PER", "MN9")),
        }
        self._dn_rates_hz = {k: 0.0 for k in self._dn_indices}

        # Optional lightweight 3-axis neck & 13-aMN pose readout hooks
        neck_yaw_ipsi = ("GNG283", "GNG276", "GNG650", "GNG653", "MNnm11", "MNnm14", "FNM2", "MNnm07,MNnm12")
        neck_yaw_contra = ("ADNM1 MN", "ADNM2 MN")
        neck_roll_ipsi = ("CvN6", "CvN7", "MNnm08", "MNnm09", "MNnm10", "MNnm13", "GNG648", "MNnm03")
        neck_roll_contra = ("CvN5", "GNG641")
        ps349 = _resolve_query_indices(engine, ("PS349",))

        def _drop_ps349(arr: np.ndarray) -> np.ndarray:
            return np.setdiff1d(arr, ps349, assume_unique=True) if (ps349.size > 0 and arr.size > 0) else arr

        self._pose_indices = {
            "neck_yaw_L": _union_indices(
                _resolve_query_indices(engine, neck_yaw_ipsi, side="L"),
                _resolve_query_indices(engine, neck_yaw_contra, side="R"),
            ),
            "neck_yaw_R": _union_indices(
                _resolve_query_indices(engine, neck_yaw_ipsi, side="R"),
                _resolve_query_indices(engine, neck_yaw_contra, side="L"),
            ),
            "neck_roll_L": _union_indices(
                _resolve_query_indices(engine, neck_roll_ipsi, side="L"),
                _resolve_query_indices(engine, neck_roll_contra, side="R"),
            ),
            "neck_roll_R": _union_indices(
                _resolve_query_indices(engine, neck_roll_ipsi, side="R"),
                _resolve_query_indices(engine, neck_roll_contra, side="L"),
            ),
            "neck_pit_up": _resolve_query_indices(engine, ("CvN6", "CvN7", "MNnm09", "MNnm10", "ADNM1 MN", "ADNM2 MN")),
            "neck_pit_dn": _resolve_query_indices(engine, ("CvN5", "GNG641", "FNM2", "MNnm08", "MNnm11")),
            "amn_abd_L": _drop_ps349(_resolve_query_indices(engine, ("GNG649", "GNG652", "PS348"), side="L")),
            "amn_abd_R": _drop_ps349(_resolve_query_indices(engine, ("GNG649", "GNG652", "PS348"), side="R")),
            "amn_add_L": _drop_ps349(_resolve_query_indices(engine, ("GNG651", "GNG133", "GNG668"), side="L")),
            "amn_add_R": _drop_ps349(_resolve_query_indices(engine, ("GNG651", "GNG133", "GNG668"), side="R")),
        }
        self._pose_rates_hz = {k: 0.0 for k in self._pose_indices}

        # Re-resolve any previously registered custom channels
        for ch in self._custom_channels.values():
            ch.indices = _resolve_query_indices(engine, ch.query, side=ch.side)
        self._rebuild_readout_union()

    def register_channel(
        self,
        name: str,
        query: int | str | Sequence[int | str],
        tau_ms: float = 15.0,
        gain: float = 1.0,
        threshold: float | None = None,
        side: str | None = None,
    ) -> np.ndarray:
        """Bind arbitrary neurons or DN/MN populations to `out.custom_channels[name]`.

        Args:
            name: Output key inside `MotorOutput.custom_channels`.
            query: Neuron local index / bodyId, `cell_type` / group name, or sequence thereof.
            tau_ms: Causal exponential synaptic filter time constant (ms).
            gain: Linear gain applied to normalized firing rate (`rate_hz / 100.0`).
            threshold: If set, outputs binary `1.0` when `gain * rate_hz / 100.0 >= threshold`
                else `0.0` (ideal for discrete buttons/triggers).
            side: Optional hemisphere filter (`"L"`, `"R"`, or `None`).

        Returns:
            Resolved `int64` local neuron index array.
        """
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
        self._rebuild_readout_union()
        return idx.copy()

    register_custom_channel = register_channel

    def unregister_channel(self, name: str) -> None:
        self._custom_channels.pop(name, None)
        self._rebuild_readout_union()

    def list_channels(self) -> list[str]:
        return list(self._custom_channels.keys())

    def get_dn_rates_hz(self) -> dict[str, float]:
        """Return live exponentially filtered firing rates (Hz) for all DN & custom channels."""
        out = dict(self._dn_rates_hz)
        for name, ch in self._custom_channels.items():
            out[f"custom:{name}"] = float(ch.rate_hz)
        return out

    def reset(self) -> None:
        """Reset all causal exponential synaptic filter states to 0."""
        self.t_ms = 0
        for k in self._dn_rates_hz:
            self._dn_rates_hz[k] = 0.0
        for k in self._pose_rates_hz:
            self._pose_rates_hz[k] = 0.0
        self._head_angles_rad.fill(0.0)
        self._ant_angles_rad.fill(0.0)
        self._ant_theta_slow.fill(0.0)
        self._ant_theta_fast.fill(0.0)
        for ch in self._custom_channels.values():
            ch.rate_hz = 0.0
        self._last_output = MotorOutput()

    def _norm_rate(self, rate_hz: float, scale_hz: float | None = None) -> float:
        if rate_hz <= 0.0:
            return 0.0
        sc = self.rate_scale_hz if scale_hz is None else scale_hz
        return float(np.clip(1.0 - math.exp(-rate_hz / sc), 0.0, 1.0))

    def _build_motor_output(self) -> MotorOutput:
        r = self._dn_rates_hz
        fwd_dn = self._norm_rate(r.get("DN_forward", 0.0))
        back_dn = self._norm_rate(r.get("DN_backward", 0.0))
        turn_l = self._norm_rate(r.get("DN_turn_L", 0.0))
        turn_r = self._norm_rate(r.get("DN_turn_R", 0.0))
        lat_l = self._norm_rate(r.get("DN_lateral_L", 0.0))
        lat_r = self._norm_rate(r.get("DN_lateral_R", 0.0))
        escape = self._norm_rate(r.get("DN_escape", 0.0), scale_hz=45.0)
        halt = self._norm_rate(r.get("DN_halt", 0.0))
        freeze = self._norm_rate(r.get("DN_freeze", 0.0))
        freeze_halt = max(halt, freeze)
        groom = self._norm_rate(r.get("DN_groom", 0.0))
        flight = self._norm_rate(r.get("DN_flight", 0.0))
        wing_l = max(self._norm_rate(r.get("DN_wing_L", 0.0)), flight)
        wing_r = max(self._norm_rate(r.get("DN_wing_R", 0.0)), flight)
        per = self._norm_rate(r.get("MN_PER", 0.0))

        # Symmetric bilateral DNa01/DNa02 co-activation also contributes softly to forward drive
        bilateral_walk = min(turn_l, turn_r) * 0.45
        # Westeinde et al. (Nature 2024): PFL2 -> DNa03 anti-goal slows forward walking & breaks 180-deg dead-zone into a U-turn!
        u_anti = self._norm_rate(r.get("DN_antigoal", 0.0), scale_hz=45.0)
        forward = float(
            np.clip(
                (fwd_dn + bilateral_walk - 0.70 * back_dn) * (1.0 - 0.85 * halt) * (1.0 - 0.62 * u_anti),
                -0.5,
                1.0,
            )
        )
        # Turn in [-1, +1]: <0 left (DN_turn_L), >0 right (DN_turn_R)
        asym = turn_r - turn_l
        anti_break = (0.48 * u_anti * (1.0 if asym >= 0.0 else -1.0)) if abs(asym) < 0.08 else 0.0
        turn = float(np.clip(asym * (1.0 + 1.65 * u_anti) + anti_break, -1.0, 1.0))
        lateral = float(np.clip(lat_r - lat_l, -1.0, 1.0))

        custom_out: dict[str, float] = {}
        for name, ch in self._custom_channels.items():
            val = ch.gain * (ch.rate_hz / 100.0)
            if ch.threshold is not None:
                val = 1.0 if val >= ch.threshold else 0.0
            custom_out[name] = float(val)

        ant_f32 = self._ant_angles_rad.astype(np.float32)
        return MotorOutput(
            forward=forward,
            turn=turn,
            lateral=lateral,
            escape_jump=escape,
            freeze_halt=freeze_halt,
            groom=groom,
            wing_left=wing_l,
            wing_right=wing_r,
            proboscis_extension=per,
            leg_flexion=np.zeros(6, dtype=np.float32),
            leg_contacts=np.zeros(6, dtype=bool),
            joint_angles_rad=None,
            body_pose={
                "halt": float(halt),
                "freeze": float(freeze),
                "head_angles_rad": self._head_angles_rad.astype(np.float32),
                "antennal_angles_rad": ant_f32,
                "antenna_angles_rad": ant_f32.copy(),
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
        inject_proprioception: bool = False,
    ) -> MotorOutput:
        """Filter 1 ms CNS spike vector through causal DN & custom synapses -> `MotorOutput`."""
        del engine, octopamine, mn_spikes, inject_proprioception  # unused in direct DN mode
        spikes_1d = self._spikes_to_numpy_1d(spikes)
        n = spikes_1d.size
        inv_dt_s = 1000.0 / self.dt_ms
        alpha = self._alpha_default

        for name, idx in self._dn_indices.items():
            if idx.size == 0 or n == 0:
                self._dn_rates_hz[name] *= (1.0 - alpha)
            else:
                valid = idx[idx < n]
                inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * inv_dt_s if valid.size > 0 else 0.0
                self._dn_rates_hz[name] += alpha * (inst_hz - self._dn_rates_hz[name])

        for name, idx in self._pose_indices.items():
            if idx.size == 0 or n == 0:
                self._pose_rates_hz[name] *= (1.0 - alpha)
            else:
                valid = idx[idx < n]
                inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * inv_dt_s if valid.size > 0 else 0.0
                self._pose_rates_hz[name] += alpha * (inst_hz - self._pose_rates_hz[name])

        pr = self._pose_rates_hz
        a_nyL, a_nyR = self._norm_rate(pr.get("neck_yaw_L", 0.0), 60.0), self._norm_rate(pr.get("neck_yaw_R", 0.0), 60.0)
        a_nrL, a_nrR = self._norm_rate(pr.get("neck_roll_L", 0.0), 60.0), self._norm_rate(pr.get("neck_roll_R", 0.0), 60.0)
        a_npU, a_npD = self._norm_rate(pr.get("neck_pit_up", 0.0), 60.0), self._norm_rate(pr.get("neck_pit_dn", 0.0), 60.0)
        self._head_angles_rad[0] = math.radians(30.0) * (a_nyL - a_nyR)
        self._head_angles_rad[1] = math.radians(25.0) * (a_npD - a_npU)
        self._head_angles_rad[2] = math.radians(30.0) * (a_nrR - a_nrL)

        a_abd = np.array(
            [self._norm_rate(pr.get("amn_abd_L", 0.0), 45.0), self._norm_rate(pr.get("amn_abd_R", 0.0), 45.0)],
            dtype=np.float64,
        )
        a_add = np.array(
            [self._norm_rate(pr.get("amn_add_L", 0.0), 45.0), self._norm_rate(pr.get("amn_add_R", 0.0), 45.0)],
            dtype=np.float64,
        )
        a_sl = 1.0 - math.exp(-self.dt_ms / 85.0)
        a_fs = 1.0 - math.exp(-self.dt_ms / 12.0)
        self._ant_theta_slow += a_sl * (math.radians(15.0) * a_abd - self._ant_theta_slow)
        self._ant_theta_fast += a_fs * (-math.radians(14.0) * a_add - self._ant_theta_fast)
        self._ant_angles_rad[:] = np.clip(self._ant_theta_slow + self._ant_theta_fast, -math.radians(18.0), math.radians(18.0))

        for ch in self._custom_channels.values():
            a_ch = 1.0 - math.exp(-self.dt_ms / ch.tau_ms)
            if ch.indices.size == 0 or n == 0:
                ch.rate_hz *= (1.0 - a_ch)
            else:
                valid = ch.indices[ch.indices < n]
                inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * inv_dt_s if valid.size > 0 else 0.0
                ch.rate_hz += a_ch * (inst_hz - ch.rate_hz)

        self.t_ms += 1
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
        inject_proprioception: bool = False,
    ) -> MotorOutput:
        if isinstance(spikes, np.ndarray) and spikes.ndim == 2:
            out = self._last_output
            for t in range(spikes.shape[0]):
                out = self.step_1ms(spikes[t])
            return out
        n_steps = max(1, int(round(dt_ms)))
        out = self._last_output
        for _ in range(n_steps):
            out = self.step_1ms(spikes)
        return out

    def read_output(self) -> MotorOutput:
        return self._last_output

    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        """Serialize all stateful DN and custom filter variables into pickle-free NumPy arrays."""
        dn_keys = sorted(self._dn_rates_hz.keys())
        dn_rates = np.array([float(self._dn_rates_hz[k]) for k in dn_keys], dtype=np.float64)
        pose_keys = sorted(self._pose_rates_hz.keys())
        pose_rates = np.array([float(self._pose_rates_hz[k]) for k in pose_keys], dtype=np.float64)
        custom_keys = sorted(self._custom_channels.keys())
        custom_rates = np.array([float(self._custom_channels[k].rate_hz) for k in custom_keys], dtype=np.float64)
        return {
            "kind": np.array("dn_direct"),
            "t_ms": np.array(int(self.t_ms), dtype=np.int64),
            "tau_ms": np.array(float(self.tau_ms), dtype=np.float64),
            "dt_ms": np.array(float(self.dt_ms), dtype=np.float64),
            "rate_scale_hz": np.array(float(self.rate_scale_hz), dtype=np.float64),
            "dn_keys": np.array(dn_keys, dtype="U64"),
            "dn_rates": dn_rates,
            "pose_keys": np.array(pose_keys, dtype="U64"),
            "pose_rates": pose_rates,
            "head_angles_rad": self._head_angles_rad.copy(),
            "ant_angles": np.vstack([self._ant_angles_rad, self._ant_theta_slow, self._ant_theta_fast]).copy(),
            "custom_keys": np.array(custom_keys, dtype="U64"),
            "custom_rates": custom_rates,
        }

    def load_state_dict_numpy(self, d: dict[str, np.ndarray]) -> None:
        """Restore exact pickle-free state saved by `state_dict_numpy()` with zero drift."""
        if not d:
            return
        if "t_ms" in d:
            self.t_ms = int(np.asarray(d["t_ms"]).item())
        if "tau_ms" in d:
            self.tau_ms = max(0.5, float(np.asarray(d["tau_ms"]).item()))
        if "dt_ms" in d:
            self.dt_ms = float(np.asarray(d["dt_ms"]).item())
        if "rate_scale_hz" in d:
            self.rate_scale_hz = max(1.0, float(np.asarray(d["rate_scale_hz"]).item()))
        self._alpha_default = 1.0 - math.exp(-self.dt_ms / self.tau_ms)
        if "dn_keys" in d and "dn_rates" in d:
            for k in self._dn_rates_hz:
                self._dn_rates_hz[k] = 0.0
            keys = [str(k) for k in np.asarray(d["dn_keys"]).ravel()]
            vals = np.asarray(d["dn_rates"], dtype=np.float64).ravel()
            for k, v in zip(keys, vals):
                if k in self._dn_rates_hz:
                    self._dn_rates_hz[k] = float(v)
        if "pose_keys" in d and "pose_rates" in d:
            for k in self._pose_rates_hz:
                self._pose_rates_hz[k] = 0.0
            pkeys = [str(k) for k in np.asarray(d["pose_keys"]).ravel()]
            pvals = np.asarray(d["pose_rates"], dtype=np.float64).ravel()
            for k, v in zip(pkeys, pvals):
                if k in self._pose_rates_hz:
                    self._pose_rates_hz[k] = float(v)
        else:
            for k in self._pose_rates_hz:
                self._pose_rates_hz[k] = 0.0
        if "head_angles_rad" in d:
            self._head_angles_rad[:] = np.asarray(d["head_angles_rad"], dtype=np.float64).ravel()[:3]
        else:
            self._head_angles_rad.fill(0.0)
        if "ant_angles" in d:
            aa = np.asarray(d["ant_angles"], dtype=np.float64)
            if aa.shape == (3, 2):
                self._ant_angles_rad[:] = aa[0]
                self._ant_theta_slow[:] = aa[1]
                self._ant_theta_fast[:] = aa[2]
        else:
            self._ant_angles_rad.fill(0.0)
            self._ant_theta_slow.fill(0.0)
            self._ant_theta_fast.fill(0.0)
        if "custom_keys" in d and "custom_rates" in d:
            ckeys = [str(k) for k in np.asarray(d["custom_keys"]).ravel()]
            cvals = np.asarray(d["custom_rates"], dtype=np.float64).ravel()
            for k, v in zip(ckeys, cvals):
                if k in self._custom_channels:
                    self._custom_channels[k].rate_hz = float(v)
        self._last_output = self._build_motor_output()


# Public alias matching naming across tests/docs
DNDirectBodyPort = DirectDNNeuralInterfacePort
