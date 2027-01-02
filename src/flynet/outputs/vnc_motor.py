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

from flynet.types import LegPhysiology, MotorOutput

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
MUSCLE_NAMES: tuple[str, ...] = (
    "Tr_dep",
    "Tr_lev",
    "Ti_flex",
    "Ti_ext",
    "Ta_dep_LTM",
    "Ta_lev",
    "ThC_prom",
    "ThC_rem",
    "ThC_add",
    "ThC_rot_ant",
    "ThC_rot_post",
    "Fe_red",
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

# ---------------------------------------------------------------------------
# Canonical Shared Adult Male 0.820 mg Leg Biomechanics & Premotor Lists
# (Single source of truth imported by both vnc_motor.py and mujoco_body.py)
# ---------------------------------------------------------------------------

# Azevedo et al. (2020 eLife) 3-tier glutamatergic NMJ constants.
# Note on `ca_gain`: relative slow/intermediate/fast recruitment scaling is calibrated
# to reproduce Azevedo (2020) single-spike fast:slow Ti_flex isometric twitch ratio (~57.9x)
# without distorting resting slow-tier tonic force.
NMJ_PARAMS: dict[str, Any] = {
    "tier_weights": np.array([0.055, 0.235, 0.710], dtype=np.float64),
    "u0": np.array([0.16, 0.30, 0.50], dtype=np.float64),
    "tau_fac_ms": np.array([90.0, 50.0, 18.0], dtype=np.float64),
    "tau_rec_ms": np.array([75.0, 75.0, 35.0], dtype=np.float64),
    "frac_iia": np.array([0.85, 0.50, 0.15], dtype=np.float64),
    "frac_iib": np.array([0.15, 0.50, 0.85], dtype=np.float64),
    "tau_iia_ms": 7.0,
    "tau_iib_ms": 2.8,
    "desens_iia": 0.015,
    "desens_iib": 0.07,
    "tau_des_ms": 24.0,
    # Single-spike fast:slow Ti_flex isometric twitch ratio ~= 57.9x (Azevedo et al. 2020 eLife)
    "ca_gain": np.array([0.3138, 0.280, 0.305], dtype=np.float64),
    "tau_ca_ms": np.array([18.0, 7.5, 5.5], dtype=np.float64),
    "k50": np.array([0.44, 0.44, 0.41], dtype=np.float64),
    "tau_rise_ms": np.array([24.0, 9.0, 4.2], dtype=np.float64),
    "tau_fall_ms": np.array([32.0, 9.0, 5.5], dtype=np.float64),
    "vmax_l0_s": np.array([5.5, 11.0, 21.0], dtype=np.float64),
    "vmax_rad_s": np.array([18.1, 36.3, 69.2], dtype=np.float64),
    "hill_a_f0": 0.25,
    "hill_f_ecc": 1.40,
    "hill_v_ecc50": 0.080,
    "hill_wl": 0.45,
    "hill_curvature": 4.0,
    "tau_se_vel_ms": 2.0,
    "oa_release_gain": 0.28,
    "oa_relax_accel": 0.60,
}

# Ache & Matheson (2013) & Azevedo et al. (2020) physiological passive cuticular joint mechanics
# (ft_k = 4.5 uN*mm/rad -> ~1.5 uN resting slow flexor force produces ~15-20 deg tibia deflection across T1-T3)
PASSIVE_CUTICLE: dict[str, float] = {
    "cxtr_k": 9.0,       # uN*mm/rad
    "cxtr_alpha": 4.5,   # rad^-2 cubic stiffening
    "cxtr_b": 0.14,      # uN*mm*s/rad (overdamped, tau ~ 15.6 ms)
    "ft_k": 4.5,         # uN*mm/rad
    "ft_alpha": 4.5,
    "ft_b": 0.08,        # uN*mm*s/rad (overdamped, tau ~ 17.8 ms)
    "ta_k": 3.0,         # uN*mm/rad
    "ta_alpha": 3.5,
    "ta_b": 0.05,        # uN*mm*s/rad (overdamped, tau ~ 16.7 ms)
    "thc_yaw_k": 10.0,   # uN*mm/rad
    "thc_yaw_b": 0.25,   # uN*mm*s/rad
    "thc_pitch_k": 20.0, # uN*mm/rad
    "thc_pitch_b": 0.35, # uN*mm*s/rad
    "thc_roll_k": 20.0,  # uN*mm/rad
    "thc_roll_b": 0.35,  # uN*mm*s/rad
    "cxtr_roll_k": 18.0, # uN*mm/rad
    "cxtr_roll_b": 0.30, # uN*mm*s/rad
    "kappa_hist": 0.08,
    "tau_hist_ms": 250.0,
}

# Per-leg segment stiffness scaling in LEG_NAMES_6 order (T1_L, T2_L, T1_R, T2_R, T3_L, T3_R)
LEG_STIFFNESS_SCALE = np.array([0.88, 1.00, 0.88, 1.00, 1.16, 1.16], dtype=np.float64)

# Peak tetanic isometric torques (uN*mm) calibrated to adult male D. melanogaster (Azevedo 2020 eLife):
#   - Ti_flex: 29.0 uN*mm at tip lever 0.94 mm -> 30.85 uN (physiological range ~25-35 uN)
#   - Tr_dep (72.0 uN*mm) > Tr_lev (56.0 uN*mm) by +28.6% (stance depressor stronger than swing levator)
#   - Proportional scaling across all 12 muscles balances 0.820 mg (8.04 uN) standing & locomotion.
_MAX_TORQUE_UNMM = np.array(
    [72.0, 56.0, 29.0, 26.0, 15.0, 12.5, 33.0, 37.0, 26.0, 19.0, 19.0, 18.0],
    dtype=np.float64,
)
_TIP_LEVER_MM = np.array(
    [1.15, 1.15, 0.94, 0.94, 0.45, 0.45, 1.15, 1.15, 1.10, 0.85, 0.85, 0.85],
    dtype=np.float64,
)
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
_APODEME_LEVER_MM = np.array(
    [0.048, 0.044, 0.044, 0.040, 0.032, 0.026, 0.045, 0.045, 0.040, 0.030, 0.030, 0.028],
    dtype=np.float64,
)
_MUSCLE_L0_MM = np.array(
    [0.195, 0.175, 0.145, 0.160, 0.115, 0.095, 0.185, 0.185, 0.160, 0.125, 0.125, 0.120],
    dtype=np.float64,
)
_BIART_TI_FLEX_CXTR_MM = 0.010
_BIART_LTM_FTI_MM = 0.018
_FTI_APODEME_R_EDGE = 0.55 + 0.45 * math.cos(1.2)


def fti_apodeme_lever_kinematics(q_ft: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact virtual-work pair `(r_ft_scale, q_ft_eff)` for femur-tibia apodeme lever arm `r_ft(q_ft)`.

    `r_ft_scale(q) = clip(0.55 + 0.45 * cos(clip(q, -1.2, 1.2)), 0.50, 1.00)`
    `q_ft_eff(q)   = integral_0^q r_ft_scale(u) du` so `d(dl_mm)/dq_ft == -r_apo * r_ft_scale(q_ft)`
    identically everywhere, with `q_ft_eff(0) == 0.0` and `r_ft_scale(0) == 1.0`.
    """
    q_arr = np.asarray(q_ft, dtype=np.float64)
    q_cl = np.clip(q_arr, -1.2, 1.2)
    r_ft_scale = np.clip(0.55 + 0.45 * np.cos(q_cl), 0.50, 1.00)
    q_ft_eff = 0.55 * q_cl + 0.45 * np.sin(q_cl) + _FTI_APODEME_R_EDGE * (q_arr - q_cl)
    return r_ft_scale, q_ft_eff
_HILL_VMAX_L0_S = NMJ_PARAMS["vmax_l0_s"].copy()
_HILL_K_AF0 = float(NMJ_PARAMS["hill_a_f0"])
_HILL_F_ECC = float(NMJ_PARAMS["hill_f_ecc"])
_HILL_V_ECC50 = (_HILL_F_ECC - 1.0) / (1.0 + 1.0 / _HILL_K_AF0)
_HILL_WL = float(NMJ_PARAMS["hill_wl"])

LEG_MUSCLE_PARAMS: dict[str, Any] = {
    "muscle_names": MUSCLE_NAMES,
    "max_torque_uNmm": _MAX_TORQUE_UNMM,
    "lever_mm": _TIP_LEVER_MM,
    "max_force_uN": _MAX_TORQUE_UNMM / _TIP_LEVER_MM,
    "apodeme_lever_mm": _APODEME_LEVER_MM,
    "l0_mm": _MUSCLE_L0_MM,
    "biart_ti_flex_cxtr_mm": _BIART_TI_FLEX_CXTR_MM,
    "biart_ltm_fti_mm": _BIART_LTM_FTI_MM,
    "hill_vmax_l0_s": _HILL_VMAX_L0_S,
    "hill_k_af0": _HILL_K_AF0,
    "hill_f_ecc": _HILL_F_ECC,
    "hill_v_ecc50": _HILL_V_ECC50,
    "hill_wl": _HILL_WL,
    "pool_neff": _POOL_NEFF,
    "stiffness_scale": LEG_STIFFNESS_SCALE,
    "passive_cuticle": PASSIVE_CUTICLE,
    "nmj_params": NMJ_PARAMS,
}

_TIER_W = NMJ_PARAMS["tier_weights"]
_U0 = NMJ_PARAMS["u0"]
_TAU_FAC_MS = NMJ_PARAMS["tau_fac_ms"]
_TAU_REC_MS = NMJ_PARAMS["tau_rec_ms"]
_FRAC_IIA = NMJ_PARAMS["frac_iia"]
_FRAC_IIB = NMJ_PARAMS["frac_iib"]
_CA_GAIN = NMJ_PARAMS["ca_gain"]
_TAU_CA_MS = NMJ_PARAMS["tau_ca_ms"]
_K50_CUBED = NMJ_PARAMS["k50"] ** 3
_TAU_RISE_MS = NMJ_PARAMS["tau_rise_ms"]
_TAU_FALL_MS = NMJ_PARAMS["tau_fall_ms"]
_MUSCLE_MAX_FORCE_UN = LEG_MUSCLE_PARAMS["max_force_uN"]

_LEFT_LEGS = np.array([0, 1, 4], dtype=np.int64)   # T1_L, T2_L, T3_L
_RIGHT_LEGS = np.array([2, 3, 5], dtype=np.int64)  # T1_R, T2_R, T3_R
# All 15 core leg premotor hemilineages in MaleCNS VNC
# (Note: IN21A is predominantly glutamatergic inhibitory via GluCla, NOT excitatory.)
PREMOTOR_IN_NAMES: tuple[str, ...] = (
    "IN03A",
    "IN04B",
    "IN06B",
    "IN07B",
    "IN08A",
    "IN09A",
    "IN12B",
    "IN13A",
    "IN13B",
    "IN14A",
    "IN16B",
    "IN19A",
    "IN19B",
    "IN20A.22A",
    "IN21A",
)
# Legacy v1.5 7-hemilineage subset retained for backward-compatible checkpoint loading
PREMOTOR_IN_NAMES_7: tuple[str, ...] = ("IN06B", "IN07B", "IN08A", "IN09A", "IN19A", "IN19B", "IN21A")
_NON_LEG_CS_PREFIXES: tuple[str, ...] = (
    "SApp01", "SApp02", "SApp03", "SApp05", "SApp06", "SApp07", "SApp08", "SApp15",
    "SNpp20", "SNpp24", "SNpp34",
)


def _filter_pure_leg_cs_indices(engine: Any | None, idx: np.ndarray) -> np.ndarray:
    """Exclude wing/neck/haltere SApp & non-leg SNpp20/24/34 types from leg cs_load (ch7)."""
    if engine is None or idx.size == 0:
        return idx
    cell_types = getattr(engine, "cell_types", None)
    if cell_types is None:
        tables = getattr(engine, "tables_np", None)
        if isinstance(tables, dict):
            cell_types = tables.get("cell_types", None)
    if cell_types is None:
        return idx
    n_ct = len(cell_types)
    keep: list[int] = []
    for raw_i in idx:
        ii = int(raw_i)
        if ii < 0 or ii >= n_ct:
            continue
        ct_str = str(cell_types[ii])
        tokens = [tok.strip() for tok in ct_str.split(",") if tok.strip()]
        if any(tok.startswith(pref) for tok in tokens for pref in _NON_LEG_CS_PREFIXES):
            continue
        keep.append(ii)
    return np.asarray(keep, dtype=np.int64) if keep else np.empty(0, dtype=np.int64)


def hill_force_length(l_norm: np.ndarray | float) -> np.ndarray:
    """Active insect sarcomere force-length relation f_L(l / l_0) with f_L(1.0) == 1.0."""
    ln = np.asarray(l_norm, dtype=np.float64)
    return np.maximum(0.05, np.exp(-(((ln - 1.0) / _HILL_WL) ** 2)))


def hill_force_velocity(v_norm: np.ndarray | float) -> np.ndarray:
    """Exact C1-smooth Hill force-velocity curve f_V(v / v_max) (K_Hill = 0.25, f_ecc = 1.40, v_ecc50 = 0.080)."""
    vn = np.asarray(v_norm, dtype=np.float64)
    v_pos = np.maximum(0.0, vn)
    v_neg = np.maximum(0.0, -vn)
    f_conc = np.maximum(0.05, (1.0 - v_pos) / (1.0 + v_pos / _HILL_K_AF0))
    f_ecc = 1.0 + (_HILL_F_ECC - 1.0) * (v_neg / (v_neg + _HILL_V_ECC50))
    return np.where(vn >= 0.0, f_conc, f_ecc)


def hill_passive_pe(l_norm: np.ndarray | float) -> np.ndarray:
    """Passive parallel-elastic sarcomere force f_PE(l / l_0) (strictly 0.0 for l / l_0 <= 1.08)."""
    ln = np.asarray(l_norm, dtype=np.float64)
    return 0.06 * np.expm1(np.minimum(3.0, 5.5 * np.maximum(0.0, ln - 1.08)))


def _as_numpy_1d(arr: Any) -> np.ndarray:
    if arr is None:
        return np.empty(0, dtype=np.float64)
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy().ravel()
    return np.asarray(arr).ravel()


def _build_readout_tensor(indices: np.ndarray, device: Any | None = None) -> Any | None:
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


def _partition_vnc_indices_per_leg(engine: Any, idx_all: np.ndarray, query_name: str) -> list[np.ndarray]:
    """Partition VNC interneuron indices into 6 leg neuromeres (T1_L, T2_L, T1_R, T2_R, T3_L, T3_R).

    Uses authoritative `soma_neuromere` (`0=T1, 1=T2, 2=T3, -1=other/abdominal/brain`) when present
    and explicitly excludes non-thoracic (`-1`, e.g. A1-A8/brain) neurons. Falls back to Z-centroid
    clustering only for legacy v4 caches lacking `soma_neuromere`.
    """
    empty = [np.empty(0, dtype=np.int64) for _ in range(6)]
    if idx_all.size == 0:
        return empty

    tables = getattr(engine, "tables_np", None)
    seg_side_to_leg = {
        (0, "L"): 0,
        (1, "L"): 1,
        (0, "R"): 2,
        (1, "R"): 3,
        (2, "L"): 4,
        (2, "R"): 5,
    }

    soma_nm = getattr(engine, "soma_neuromere", None)
    if soma_nm is None and isinstance(tables, dict) and "soma_neuromere" in tables:
        soma_nm = tables["soma_neuromere"]
    sides = getattr(engine, "sides", None)
    if sides is None and isinstance(tables, dict) and "sides" in tables:
        sides = tables["sides"]

    if soma_nm is not None and sides is not None:
        if hasattr(soma_nm, "detach") and hasattr(soma_nm, "cpu"):
            nm_arr = soma_nm.detach().cpu().numpy().astype(np.int64, copy=False).ravel()
        else:
            nm_arr = np.asarray(soma_nm, dtype=np.int64).ravel()
        pos_um = (
            np.asarray(tables["pos_um"], dtype=np.float64)
            if (isinstance(tables, dict) and "pos_um" in tables)
            else None
        )
        valid_pos = idx_all[idx_all < pos_um.shape[0]] if pos_um is not None else np.empty(0, dtype=np.int64)
        x_mid = float(np.median(pos_um[valid_pos, 0])) if valid_pos.size > 0 else 400.0
        buckets: list[list[int]] = [[] for _ in range(6)]
        n_lim = min(nm_arr.size, len(sides))
        for nid in idx_all:
            ii = int(nid)
            if ii < 0 or ii >= n_lim:
                continue
            seg_i = int(nm_arr[ii])
            if seg_i not in (0, 1, 2):
                # Explicitly exclude abdominal (A1-A8), brain, and unassigned neurons (-1)
                continue
            sd = str(sides[ii]).strip().upper()
            if sd in ("L", "LEFT"):
                buckets[seg_side_to_leg[(seg_i, "L")]].append(ii)
            elif sd in ("R", "RIGHT"):
                buckets[seg_side_to_leg[(seg_i, "R")]].append(ii)
            elif pos_um is not None and ii < pos_um.shape[0]:
                s_est = "L" if pos_um[ii, 0] >= x_mid else "R"
                buckets[seg_side_to_leg[(seg_i, s_est)]].append(ii)
        return [np.unique(np.asarray(b, dtype=np.int64)) if b else np.empty(0, dtype=np.int64) for b in buckets]

    # Legacy v4 cache fallback (lacks soma_neuromere)
    if isinstance(tables, dict) and "pos_um" in tables and "sides" in tables:
        pos_um = np.asarray(tables["pos_um"], dtype=np.float64)
        sides_tbl = tables["sides"]
        z_cent = np.array([540.0, 730.0, 980.0], dtype=np.float64)
        if "mn_leg_id" in tables:
            mn_leg = np.asarray(tables["mn_leg_id"])
            for seg_i, leg_pair in enumerate(((0, 2), (1, 3), (4, 5))):
                m = (mn_leg == leg_pair[0]) | (mn_leg == leg_pair[1])
                if np.any(m):
                    z_cent[seg_i] = float(np.mean(pos_um[m, 2]))
        buckets = [[] for _ in range(6)]
        x_mid = float(np.median(pos_um[idx_all, 0])) if idx_all.size > 0 else 400.0
        for nid in idx_all:
            ii = int(nid)
            if ii >= pos_um.shape[0]:
                continue
            seg_i = int(np.argmin(np.abs(z_cent - pos_um[ii, 2])))
            sd = str(sides_tbl[ii]).strip().upper()
            if sd in ("L", "LEFT"):
                buckets[seg_side_to_leg[(seg_i, "L")]].append(ii)
            elif sd in ("R", "RIGHT"):
                buckets[seg_side_to_leg[(seg_i, "R")]].append(ii)
            else:
                s_est = "L" if pos_um[ii, 0] >= x_mid else "R"
                buckets[seg_side_to_leg[(seg_i, s_est)]].append(ii)
        return [np.unique(np.asarray(b, dtype=np.int64)) if b else np.empty(0, dtype=np.int64) for b in buckets]

    # Fallback for duck-typed mock engines without soma_neuromere or pos_um
    idx_l = _resolve_query_indices(engine, (query_name,), side="L")
    idx_r = _resolve_query_indices(engine, (query_name,), side="R")
    if idx_l.size > 0 or idx_r.size > 0:
        return [idx_l, idx_l, idx_r, idx_r, idx_l, idx_r]
    return [idx_all.copy() for _ in range(6)]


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
        enable_cs_feedback: bool = True,
        dt_ms: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.octopamine = float(np.clip(octopamine, 0.0, 1.0))
        self.enable_proprioception = bool(enable_proprioception)
        self.enable_cs_feedback = bool(enable_cs_feedback)
        self.dt_ms = float(dt_ms)
        self._seed = int(seed)
        self._recompute_dt_decays()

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
        self._in09a_idx_per_leg: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(6)]
        self._in19a_idx_per_leg: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(6)]
        self._feco_hook_idx_per_leg: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(6)]
        self._leg_cs_idx_per_leg: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(6)]
        self._last_gait_assay_metrics: dict[str, Any] = {}
        self._premotor_indices: dict[str, np.ndarray] = {k: np.empty(0, dtype=np.int64) for k in PREMOTOR_IN_NAMES}
        self._premotor_rates_hz: dict[str, float] = {k: 0.0 for k in PREMOTOR_IN_NAMES}
        self._in09a_rate_hz_6 = np.zeros(6, dtype=np.float64)
        self._in19a_rate_hz_6 = np.zeros(6, dtype=np.float64)
        self._readout_union_idx = np.empty(0, dtype=np.int64)
        self._readout_idx_gpu: Any | None = None
        self._compact_spikes_buf = np.empty(0, dtype=np.float64)
        self._oa_vuma1_synced: bool = False
        self.last_engine_oa_vuma1: float = 0.0

        self._mn_buf = np.zeros((6, 12, 3), dtype=np.float64)
        self._ttm_buf = np.zeros(6, dtype=np.float64)
        self.freeze_php: bool = False
        self._sn_g_cpu_t: Any | None = None
        self._sn_g_gpu_t: Any | None = None
        self._last_output = MotorOutput()

        if engine is not None:
            self.bind_engine(engine)
        self.reset()

    def _recompute_dt_decays(self) -> None:
        dt = self.dt_ms
        self._stp_fac_dec = np.exp(-dt / _TAU_FAC_MS)
        self._stp_rec_dec = np.exp(-dt / _TAU_REC_MS)
        self._iia_dec = math.exp(-dt / 7.0)
        self._iib_dec = math.exp(-dt / 2.8)
        self._des_dec = math.exp(-dt / 24.0)
        self._ca_dec = np.exp(-dt / _TAU_CA_MS)

    def _rebuild_readout_union(self) -> None:
        parts: list[np.ndarray] = []
        for arr in (self._mn_flat_idx, self._ttm_flat_idx, self._oa_eff_idx, self._in09_19_idx):
            if arr.size > 0:
                parts.append(arr)
        parts.extend(arr for arr in self._premotor_indices.values() if arr.size > 0)
        parts.extend(arr for arr in self._in09a_idx_per_leg if arr.size > 0)
        parts.extend(arr for arr in self._in19a_idx_per_leg if arr.size > 0)
        parts.extend(arr for arr in self._eff_indices.values() if arr.size > 0)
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

    def _spikes_to_numpy_1d(self, spikes: Any, *, engine: Any | None = None) -> np.ndarray:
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
                oa_t_eng = getattr(engine if engine is not None else self._engine, "c_oa_vuma1", None)
                if oa_t_eng is not None and getattr(oa_t_eng, "device", None) == spikes.device:
                    import torch
                    both = torch.cat(
                        [spikes.reshape(-1).index_select(0, idx_sel), oa_t_eng.reshape(1).to(dtype=spikes.dtype)],
                        dim=0,
                    ).detach().cpu().numpy()
                    vals = both[:-1]
                    self.last_engine_oa_vuma1 = float(both[-1])
                    self._oa_vuma1_synced = True
                else:
                    vals = spikes.reshape(-1).index_select(0, idx_sel).detach().cpu().numpy()
                self._compact_spikes_buf[valid_u] = vals
                return self._compact_spikes_buf[: min(n, self._compact_spikes_buf.size)]
            return spikes.detach().numpy().ravel().astype(np.float64, copy=False)
        return np.asarray(spikes, dtype=np.float64).ravel()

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
        # Segregate IN09A (20.1x Hook-selective 100% GABA canceller) from IN19A (34.8x Claw-selective brake)
        # and bind all 15 core leg VNC premotor hemilineages (PREMOTOR_IN_NAMES).
        # Note: IN21A is predominantly glutamatergic (inhibitory GluCla), NOT excitatory.
        in09a_all = _resolve_query_indices(engine, ("IN09A",))
        in19a_all = _resolve_query_indices(engine, ("IN19A",))
        if in09a_all.size > 0 and in19a_all.size > 0:
            in09a_all = np.setdiff1d(in09a_all, in19a_all, assume_unique=True)
        self._premotor_indices = {
            name: (
                in09a_all
                if name == "IN09A"
                else (in19a_all if name == "IN19A" else _resolve_query_indices(engine, (name,)))
            )
            for name in PREMOTOR_IN_NAMES
        }
        self._premotor_rates_hz = {k: 0.0 for k in PREMOTOR_IN_NAMES}
        self._in09a_idx_per_leg = _partition_vnc_indices_per_leg(engine, in09a_all, "IN09A")
        self._in19a_idx_per_leg = _partition_vnc_indices_per_leg(engine, in19a_all, "IN19A")
        self._in09_19_idx = np.unique(np.concatenate([in09a_all, in19a_all])) if (in09a_all.size + in19a_all.size) > 0 else np.empty(0, dtype=np.int64)

        sn_idx_parts: list[np.ndarray] = []
        sn_ch_parts: list[np.ndarray] = []
        self._feco_hook_idx_per_leg = [np.empty(0, dtype=np.int64) for _ in range(6)]
        self._leg_cs_idx_per_leg = [np.empty(0, dtype=np.int64) for _ in range(6)]
        sn_map = engine.get_leg_sn_channels() if hasattr(engine, "get_leg_sn_channels") else {}
        for leg_i, leg in enumerate(LEG_NAMES_6):
            leg_sn = sn_map.get(leg, {}) if isinstance(sn_map, dict) else {}
            hook_parts: list[np.ndarray] = []
            for ch_i, ch in enumerate(SENSORY_CHANNELS_10):
                raw = leg_sn.get(ch, ()) if isinstance(leg_sn, dict) else ()
                idx = _as_numpy_1d(raw).astype(np.int64, copy=False)
                if ch_i == 7:
                    idx = _filter_pure_leg_cs_indices(engine, idx)
                    self._leg_cs_idx_per_leg[leg_i] = idx
                if idx.size == 0:
                    continue
                sn_idx_parts.append(idx)
                sn_ch_parts.append(np.full(idx.size, leg_i * 10 + ch_i, dtype=np.int64))
                if ch_i in (2, 3):  # hook_flex / hook_ext (strictly sparing Claw ch 0, 1!)
                    hook_parts.append(idx)
            if hook_parts:
                self._feco_hook_idx_per_leg[leg_i] = np.unique(np.concatenate(hook_parts))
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

        groom_post = _resolve_query_indices(engine, ("DNp13", "DNb01", "DNg27"))
        groom_ant_raw = _resolve_query_indices(
            engine,
            (
                "DN_groom", "DNg62", "DNge078", "aDN1", "aDN2", "DNg11",
                "DNg12_a", "DNg12_b", "DNg12_c", "DNg12_d", "DNg12_e", "DNg12_f", "DNg12_g", "DNg12_h",
                "DNg12",
            ),
        )
        groom_ant = (
            np.setdiff1d(groom_ant_raw, groom_post, assume_unique=True)
            if groom_post.size > 0
            else groom_ant_raw
        )
        dnb01_idx = _resolve_query_indices(engine, ("DNb01",))
        fwd_raw = _union(
            _resolve_query_indices(engine, ("DN_forward",)),
            _resolve_query_indices(engine, ("BDN2", "DNg100", "DNb08", "DNg97", "DNg14")),
        )
        fwd_clean = np.setdiff1d(fwd_raw, dnb01_idx, assume_unique=True) if dnb01_idx.size > 0 else fwd_raw
        freeze_idx = _resolve_query_indices(engine, ("DN_freeze", "DNp09"))
        halt_raw = _resolve_query_indices(
            engine,
            ("DN_halt", "DN_Bluebell", "DN_Foxglove", "DNg60", "GNG458", "DNg93", "DNp42"),
        )
        halt_clean = np.setdiff1d(halt_raw, freeze_idx, assume_unique=True) if freeze_idx.size > 0 else halt_raw

        self._eff_indices = {
            "forward_dn": fwd_clean,
            "escape": _resolve_query_indices(engine, ("DN_escape", "DNp01_GF", "DNp01", "TTMn")),
            "halt": halt_clean,
            "freeze": freeze_idx,
            "groom": _union(_resolve_query_indices(engine, ("DN_groom",)), _union(groom_ant, groom_post)),
            "groom_ant": groom_ant,
            "groom_post": groom_post,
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
        self._rebuild_readout_union()
        return idx.copy()

    register_custom_channel = register_channel

    def unregister_channel(self, name: str) -> None:
        self._custom_channels.pop(name, None)
        self._rebuild_readout_union()

    def list_channels(self) -> list[str]:
        return list(self._custom_channels.keys())

    def reset(self, *, reset_plasticity: bool = True) -> None:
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
        self._ti_rate_ema = np.zeros((6, 2, 3), dtype=np.float64)
        self.muscle_force_uN = np.zeros((6, 12), dtype=np.float64)
        self._ttm_act = np.zeros(6, dtype=np.float64)
        self.jump_force_uN = np.zeros(6, dtype=np.float64)
        self._oa_eff_rate_hz = 0.0
        self._in09_19_rate_hz = 0.0
        self._in09a_rate_hz_6 = np.zeros(6, dtype=np.float64)
        self._in19a_rate_hz_6 = np.zeros(6, dtype=np.float64)
        for k in self._premotor_rates_hz:
            self._premotor_rates_hz[k] = 0.0
        self._active_flex_ec = np.zeros(6, dtype=np.float64)
        self._active_ext_ec = np.zeros(6, dtype=np.float64)

        # Lightweight virtual leg kinematics for closed-loop proprioception & Hill f_L*f_V on all 12 leg muscles
        self._q_ft = np.zeros(6, dtype=np.float64)      # rad relative to 90 deg neutral
        self._v_ft = np.zeros(6, dtype=np.float64)      # rad/s
        self._q_cxtr = np.zeros(6, dtype=np.float64)    # rad
        self._v_cxtr = np.zeros(6, dtype=np.float64)    # rad/s
        self._q_ta = np.zeros(6, dtype=np.float64)      # rad
        self._v_ta = np.zeros(6, dtype=np.float64)      # rad/s
        self._q_thc_y = np.zeros(6, dtype=np.float64)   # rad
        self._v_thc_y = np.zeros(6, dtype=np.float64)   # rad/s
        self._q_thc_p = np.zeros(6, dtype=np.float64)   # rad
        self._v_thc_p = np.zeros(6, dtype=np.float64)   # rad/s
        self._q_thc_r = np.zeros(6, dtype=np.float64)   # rad
        self._v_thc_r = np.zeros(6, dtype=np.float64)   # rad/s
        self._q_cxr = np.zeros(6, dtype=np.float64)     # rad
        self._v_cxr = np.zeros(6, dtype=np.float64)     # rad/s
        self._hill_l_norm = np.ones((6, 12), dtype=np.float64)
        self._hill_f_vel = np.ones((6, 12, 3), dtype=np.float64)
        self._prev_theta_fti_deg = np.full(6, 90.0, dtype=np.float64)
        self._claw_hyst_deg = np.zeros(6, dtype=np.float64)
        self._virt_load_uN = np.full(6, 1.34, dtype=np.float64)  # 8.04 µN / 6 legs at rest
        self._prev_load_uN = self._virt_load_uN.copy()
        self._dfdt_uN_s = np.zeros(6, dtype=np.float64)
        self._cs_peak_force_6 = self._virt_load_uN.copy()
        self._cs_max_unload_rate_6 = np.full(6, 15.0, dtype=np.float64)
        self._cs_swing_release_6 = np.zeros(6, dtype=np.float64)
        self._cs_tr_fe_ti_3x6 = np.zeros((3, 6), dtype=np.float64)
        self._cs_strain_dir_vec_6x2 = np.zeros((6, 2), dtype=np.float64)
        self._hair_plate_6x2 = np.zeros((6, 2), dtype=np.float64)
        if reset_plasticity or (not hasattr(self, "php_gain")):
            self.php_gain = np.ones((6, 12), dtype=np.float64)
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

    def compute_hill_scaling(
        self,
        q_ft: np.ndarray | None = None,
        v_ft: np.ndarray | None = None,
        q_cxtr: np.ndarray | None = None,
        v_cxtr: np.ndarray | None = None,
        *,
        q_ta: np.ndarray | None = None,
        v_ta: np.ndarray | None = None,
        q_thc_y: np.ndarray | None = None,
        v_thc_y: np.ndarray | None = None,
        q_thc_p: np.ndarray | None = None,
        v_thc_p: np.ndarray | None = None,
        q_thc_r: np.ndarray | None = None,
        v_thc_r: np.ndarray | None = None,
        q_cxr: np.ndarray | None = None,
        v_cxr: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute per-muscle Hill f_L(l/l0), C1 f_V(v/vmax), and passive f_PE(l/l0) across all 12 leg muscles."""
        qf = self._q_ft if q_ft is None else np.asarray(q_ft, dtype=np.float64).reshape(6)
        vf = self._v_ft if v_ft is None else np.asarray(v_ft, dtype=np.float64).reshape(6)
        qc = self._q_cxtr if q_cxtr is None else np.asarray(q_cxtr, dtype=np.float64).reshape(6)
        vc = self._v_cxtr if v_cxtr is None else np.asarray(v_cxtr, dtype=np.float64).reshape(6)
        qt = self._q_ta if q_ta is None else np.asarray(q_ta, dtype=np.float64).reshape(6)
        vt = self._v_ta if v_ta is None else np.asarray(v_ta, dtype=np.float64).reshape(6)
        qty = self._q_thc_y if q_thc_y is None else np.asarray(q_thc_y, dtype=np.float64).reshape(6)
        vty = self._v_thc_y if v_thc_y is None else np.asarray(v_thc_y, dtype=np.float64).reshape(6)
        qtp = self._q_thc_p if q_thc_p is None else np.asarray(q_thc_p, dtype=np.float64).reshape(6)
        vtp = self._v_thc_p if v_thc_p is None else np.asarray(v_thc_p, dtype=np.float64).reshape(6)
        qtr = self._q_thc_r if q_thc_r is None else np.asarray(q_thc_r, dtype=np.float64).reshape(6)
        vtr = self._v_thc_r if v_thc_r is None else np.asarray(v_thc_r, dtype=np.float64).reshape(6)
        qcr = self._q_cxr if q_cxr is None else np.asarray(q_cxr, dtype=np.float64).reshape(6)
        vcr = self._v_cxr if v_cxr is None else np.asarray(v_cxr, dtype=np.float64).reshape(6)

        r_ft_scale, qf_eff = fti_apodeme_lever_kinematics(qf)
        q_m = np.stack(
            [qc, -qc, qf_eff, -qf_eff, qt, -qt, -qty, qty, qtp, qtr, -qtr, qcr],
            axis=1,
        )
        v_m = np.stack(
            [vc, -vc, vf * r_ft_scale, -vf * r_ft_scale, vt, -vt, -vty, vty, vtp, vtr, -vtr, vcr],
            axis=1,
        )

        dl_mm = -_APODEME_LEVER_MM[None, :] * q_m
        dl_mm[:, 2] -= _BIART_TI_FLEX_CXTR_MM * qc
        dl_mm[:, 4] -= _BIART_LTM_FTI_MM * qf
        l_norm = np.clip(1.0 + dl_mm / _MUSCLE_L0_MM[None, :], 0.45, 1.65)

        v_fib = (_APODEME_LEVER_MM[None, :] * v_m) / _MUSCLE_L0_MM[None, :]
        v_fib[:, 2] += (_BIART_TI_FLEX_CXTR_MM * vc) / _MUSCLE_L0_MM[2]
        v_fib[:, 4] += (_BIART_LTM_FTI_MM * vf) / _MUSCLE_L0_MM[4]
        v_norm = v_fib[:, :, None] / _HILL_VMAX_L0_S[None, None, :]

        f_len = hill_force_length(l_norm)
        f_vel = hill_force_velocity(v_norm)
        f_pe = hill_passive_pe(l_norm)
        self._hill_l_norm[:] = l_norm
        self._hill_f_vel[:] = f_vel
        return f_len, f_vel, f_pe

    def _step_hill_muscles(self, incoming_6x6x3: np.ndarray, oa: float) -> None:
        """Advance vectorized 3-tier STP + GluRIIA/IIB + Hill f_L*f_V muscle ODE."""
        dt = self.dt_ms
        self.stp_u = _U0 + (self.stp_u - _U0) * self._stp_fac_dec
        self.stp_r = 1.0 - (1.0 - self.stp_r) * self._stp_rec_dec

        # Retrograde NMJ Presynaptic Homeostatic Plasticity (PHP; Gbb/BMP slow compensation)
        if not getattr(self, "freeze_php", False):
            _w_iia = _FRAC_IIA / np.maximum(_FRAC_IIA.sum(), 1e-8)
            _iia_mean = (self.des_iia * _w_iia[None, None, :]).sum(axis=2)
            _target_php = np.clip(1.0 + 0.80 * (1.0 - _iia_mean), 0.85, 1.40)
            self.php_gain = np.clip(
                self.php_gain + (1.0 - math.exp(-dt / 60000.0)) * (_target_php - self.php_gain),
                0.85,
                1.40,
            )
        oa_rel = 1.0 + 0.28 * oa
        q_rel = self.stp_u * self.stp_r * incoming_6x6x3 * oa_rel * self.php_gain[:, :, None]
        _ti_inst = (incoming_6x6x3[:, 2:4, :] / np.maximum(_POOL_NEFF[None, 2:4, :], 1.0)) * (1000.0 / dt)
        _a_ti = 1.0 - math.exp(-dt / 20.0)
        self._ti_rate_ema += _a_ti * (_ti_inst - self._ti_rate_ema)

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

        f_len, f_vel, f_pe = self.compute_hill_scaling()
        act_iso = (self.activation * _TIER_W[None, None, :]).sum(axis=2)
        act_w = (self.activation * _TIER_W[None, None, :] * f_len[:, :, None] * f_vel).sum(axis=2) + f_pe
        r_ft_scale = np.clip(0.55 + 0.45 * np.cos(np.clip(self._q_ft, -1.2, 1.2)), 0.50, 1.00)
        self.muscle_force_uN[:] = act_w * _MUSCLE_MAX_FORCE_UN[None, :]
        self.muscle_force_uN[:, 2:4] *= r_ft_scale[:, None]

        # Pure Hill muscle force (no direct Python CS torque/force multipliers;
        # Campaniform Sensilla act strictly as sensory afferent drive on channel 7).
        self._cs_swing_release_6.fill(0.0)
        self._active_flex_ec[:] = np.clip(act_iso[:, 2] * 1.35, 0.0, 1.5)
        self._active_ext_ec[:] = np.clip(act_iso[:, 3] * 1.35, 0.0, 1.5)

    def _update_virtual_proprioception(self) -> None:
        """Advance lightweight virtual joint mechanics and compute 10-ch SN conductances."""
        dt_s = self.dt_ms * 0.001
        f = self.muscle_force_uN  # (6, 12) in calibrated Azevedo (2020) uN

        # Damped virtual leg joint angles across all 12 muscles (scaled to calibrated Azevedo 2020 uN)
        a_q = 1.0 - math.exp(-self.dt_ms / 14.0)
        def _upd_joint(q_arr: np.ndarray, v_arr: np.ndarray, tgt: np.ndarray) -> None:
            q_new = q_arr + a_q * (tgt - q_arr)
            v_arr[:] = (q_new - q_arr) / dt_s
            q_arr[:] = q_new

        # Nonlinear cuticular resilin spring engaging beyond |q_ft| > 0.70 rad
        q_ft_ex = np.maximum(0.0, np.abs(self._q_ft) - 0.70)
        f_resilin_ft = (-12.0 * np.sign(self._q_ft) * (q_ft_ex ** 3)) / max(float(_TIP_LEVER_MM[2]), 1e-6)
        _upd_joint(self._q_ft, self._v_ft, np.clip(((f[:, 2] - f[:, 3]) + f_resilin_ft) / 24.0, -0.95, 0.95))
        _upd_joint(self._q_cxtr, self._v_cxtr, np.clip((f[:, 0] - f[:, 1]) / 36.0, -0.75, 0.75))
        _upd_joint(self._q_ta, self._v_ta, np.clip((f[:, 4] - f[:, 5]) / 26.0, -0.75, 0.75))
        _upd_joint(self._q_thc_y, self._v_thc_y, np.clip((f[:, 7] - f[:, 6]) / 26.0, -0.65, 0.65))
        _upd_joint(self._q_thc_p, self._v_thc_p, np.clip(f[:, 8] / 22.0, -0.55, 0.55))
        _upd_joint(self._q_thc_r, self._v_thc_r, np.clip((f[:, 9] - f[:, 10]) / 20.0, -0.45, 0.45))
        _upd_joint(self._q_cxr, self._v_cxr, np.clip(f[:, 11] / 20.0, -0.45, 0.45))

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
        # Dallmann et al. (Nature 2025): when CNS engine is bound, Hook reafference cancellation moves centrally
        # to IN09A axo-axonic GABA shunting in MaleCNSEngine; unbound mode retains peripheral fallback.
        if self._engine is None:
            g[:, 2] = (1.85 * (v_flx / (3.2 ** 1.2 + v_flx))) / (1.0 + 4.5 * np.clip(self._active_flex_ec, 0.0, 1.5))
            g[:, 3] = (1.85 * (v_ext / (3.2 ** 1.2 + v_ext))) / (1.0 + 4.5 * np.clip(self._active_ext_ec, 0.0, 1.5))
        else:
            g[:, 2] = 1.85 * (v_flx / (3.2 ** 1.2 + v_flx))
            g[:, 3] = 1.85 * (v_ext / (3.2 ** 1.2 + v_ext))
        club_in = np.abs(self._v_ft) / 6.0 + np.abs(self._dfdt_uN_s) / 4000.0
        club_p = club_in ** 1.1
        g[:, 4] = 2.20 * (club_p / (0.45 ** 1.1 + club_p))
        thc_deg = np.degrees(self._q_thc_p) + 0.5 * np.abs(np.degrees(self._q_thc_y))
        cx_deg = np.degrees(self._q_cxtr)
        hp_cx_lim = np.clip((self._q_thc_p - 0.45) / 0.35, 0.0, 1.0)
        hp_tr_lim = np.clip((-self._q_cxtr - 0.55) / 0.35, 0.0, 1.0)
        self._hair_plate_6x2[:, 0] = hp_cx_lim
        self._hair_plate_6x2[:, 1] = hp_tr_lim
        g[:, 5] = np.clip(1.50 / (1.0 + np.exp(-(thc_deg - 22.0) / 4.5)) + 0.25 * hp_cx_lim, 0.0, 1.75)
        # SNpp52 trochanteral hair plate fires on upward swing levation (-cx_deg > 20 deg)
        g[:, 6] = np.clip(1.50 / (1.0 + np.exp(-(-cx_deg - 20.0) / 5.0)) + 0.25 * hp_tr_lim, 0.0, 1.75)
        # Ch 7: 3-segment leg Campaniform Sensilla (TrCS, fCS, tiCS) + unloading-rate transient (K_cs = 2.8 uN)
        self._cs_peak_force_6 = np.maximum(raw_load, self._cs_peak_force_6 * math.exp(-self.dt_ms / 120.0))
        neg_dfdt = np.maximum(0.0, -self._dfdt_uN_s)
        self._cs_max_unload_rate_6 = np.clip(
            np.maximum(neg_dfdt, self._cs_max_unload_rate_6 * math.exp(-self.dt_ms / 250.0)),
            15.0,
            180.0,
        )
        tau_cxtr_pos = np.maximum(0.0, (f[:, 0] - f[:, 1]) * _TIP_LEVER_MM[0])
        tau_ft_abs = np.abs((f[:, 2] - f[:, 3]) * _TIP_LEVER_MM[2])
        s_tr = np.maximum(0.0, raw_load + 0.040 * tau_cxtr_pos + 0.006 * np.maximum(0.0, self._dfdt_uN_s))
        s_fe = np.maximum(0.0, 0.75 * raw_load + 0.050 * tau_ft_abs)
        c_tr = s_tr / (2.8 + s_tr)
        c_fe = s_fe / (3.0 + s_fe)
        sig_ul = 1.0 / (
            1.0
            + np.exp(
                -np.clip(
                    (0.38 * self._cs_peak_force_6 - raw_load) / (0.12 * self._cs_peak_force_6 + 0.15),
                    -20.0,
                    20.0,
                )
            )
        )
        ul_ok = (self._cs_peak_force_6 > 0.35) & (neg_dfdt > 0.25 * self._cs_max_unload_rate_6)
        u_ul = np.where(ul_ok, (neg_dfdt / (25.0 + neg_dfdt)) * sig_ul, 0.0)
        self._cs_tr_fe_ti_3x6[0] = c_tr
        self._cs_tr_fe_ti_3x6[1] = c_fe
        self._cs_tr_fe_ti_3x6[2] = u_ul
        self._cs_strain_dir_vec_6x2[:, 0] = np.tanh((0.5 * raw_load + 0.25 * (f[:, 0] - f[:, 1])) / 5.0)
        self._cs_strain_dir_vec_6x2[:, 1] = np.tanh((tau_ft_abs * np.sign(f[:, 2] - f[:, 3]) + 0.5 * tau_cxtr_pos) / 15.0)
        if self.enable_cs_feedback:
            # Damp rapid unloading burst when releasing back toward rest / during active extension
            # so press release does not trigger a closed-loop stretch/unloading rebound double-tap.
            ext_release = np.clip((f[:, 3] - f[:, 2]) / (np.abs(f[:, 3]) + np.abs(f[:, 2]) + 1.0), 0.0, 1.0)
            load_gate = np.clip(raw_load / np.maximum(0.25 * self._cs_peak_force_6, 1e-6), 0.0, 1.0)
            ul_gain = 0.65 + 0.70 * (1.0 - ext_release) * load_gate
            s_cs_comb = 0.55 * s_tr + 0.30 * s_fe + ul_gain * u_ul
            g[:, 7] = 1.95 * (s_cs_comb / (2.8 + s_cs_comb))
        else:
            g[:, 7] = 0.0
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
            sn_idx_gpu = getattr(self, "_sn_flat_idx_gpu", None)
            eng_dev = getattr(eng, "device", None)
            if eng_dev is not None and eng_dev.type == "cuda":
                import torch
                if sn_idx_gpu is None or sn_idx_gpu.device != eng_dev:
                    sn_idx_gpu = torch.as_tensor(self._sn_flat_idx, dtype=torch.long, device=eng_dev)
                    self._sn_flat_idx_gpu = sn_idx_gpu
                if self._sn_g_cpu_t is None or self._sn_g_cpu_t.numel() != g_vec.size or self._sn_g_gpu_t is None or self._sn_g_gpu_t.device != eng_dev:
                    self._sn_g_cpu_t = torch.zeros(g_vec.size, dtype=torch.float32, pin_memory=True)
                    self._sn_g_gpu_t = torch.zeros(g_vec.size, dtype=torch.float32, device=eng_dev)
                self._sn_g_cpu_t.numpy()[:] = g_vec
                self._sn_g_gpu_t.copy_(self._sn_g_cpu_t, non_blocking=True)
                eng.add_external_conductance(sn_idx_gpu, g_exc_nS=self._sn_g_gpu_t)
            else:
                eng.add_external_conductance(self._sn_flat_idx, g_exc_nS=g_vec)
        else:
            sum_g = np.zeros(self._sn_uniq_idx.size, dtype=np.float32)
            np.add.at(sum_g, self._sn_uniq_inv, g_vec)
            sn_u_gpu = getattr(self, "_sn_uniq_idx_gpu", None)
            eng_dev = getattr(eng, "device", None)
            if eng_dev is not None and eng_dev.type == "cuda":
                import torch
                if sn_u_gpu is None or sn_u_gpu.device != eng_dev:
                    sn_u_gpu = torch.as_tensor(self._sn_uniq_idx, dtype=torch.long, device=eng_dev)
                    self._sn_uniq_idx_gpu = sn_u_gpu
                if self._sn_g_cpu_t is None or self._sn_g_cpu_t.numel() != sum_g.size or self._sn_g_gpu_t is None or self._sn_g_gpu_t.device != eng_dev:
                    self._sn_g_cpu_t = torch.zeros(sum_g.size, dtype=torch.float32, pin_memory=True)
                    self._sn_g_gpu_t = torch.zeros(sum_g.size, dtype=torch.float32, device=eng_dev)
                self._sn_g_cpu_t.numpy()[:] = sum_g
                self._sn_g_gpu_t.copy_(self._sn_g_cpu_t, non_blocking=True)
                eng.add_external_conductance(sn_u_gpu, g_exc_nS=self._sn_g_gpu_t)
            else:
                eng.add_external_conductance(self._sn_uniq_idx, g_exc_nS=sum_g)

    def _update_effectors_and_custom(self, spikes_1d: np.ndarray) -> None:
        alpha_eff = 1.0 - math.exp(-self.dt_ms / 15.0)
        n = spikes_1d.size
        for name, idx in self._eff_indices.items():
            if idx.size == 0 or n == 0:
                self._eff_rates_hz[name] *= (1.0 - alpha_eff)
                continue
            valid = idx[idx < n]
            inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * (1000.0 / self.dt_ms) if valid.size > 0 else 0.0
            self._eff_rates_hz[name] += alpha_eff * (inst_hz - self._eff_rates_hz[name])

        for ch in self._custom_channels.values():
            alpha = 1.0 - math.exp(-self.dt_ms / ch.tau_ms)
            if ch.indices.size == 0 or n == 0:
                ch.rate_hz *= (1.0 - alpha)
            else:
                valid = ch.indices[ch.indices < n]
                inst_hz = (float(np.sum(spikes_1d[valid])) / valid.size) * (1000.0 / self.dt_ms) if valid.size > 0 else 0.0
                ch.rate_hz += alpha * (inst_hz - ch.rate_hz)

    def _build_motor_output(self) -> MotorOutput:
        f = self.muscle_force_uN
        # Per-leg net downward/stance power-stroke drive normalized to [0, 1] (scaled to Azevedo 2020 uN)
        leg_power = np.maximum(
            0.0,
            0.45 * f[:, 0] + 0.35 * f[:, 2] + 0.25 * f[:, 4] - 0.35 * f[:, 1] - 0.15 * f[:, 5],
        )
        leg_flex_norm = np.tanh(leg_power / 13.0).astype(np.float32)

        p_left = float(np.mean(leg_power[_LEFT_LEGS]))
        p_right = float(np.mean(leg_power[_RIGHT_LEGS]))

        def _norm_eff(key: str, scale_hz: float = 80.0) -> float:
            r = self._eff_rates_hz.get(key, 0.0)
            return float(np.clip(1.0 - math.exp(-r / scale_hz), 0.0, 1.0)) if r > 0.0 else 0.0

        back_drive = _norm_eff("backward", 60.0)
        halt_drive = _norm_eff("halt", 60.0)
        freeze_drive = _norm_eff("freeze", 60.0)
        steer_l = _norm_eff("steer_L", 70.0)
        steer_r = _norm_eff("steer_R", 70.0)

        # ThC_rem (f[:, 7]) vs ThC_prom (f[:, 6]) + dynamic stepping velocity (no halt/anti-goal gates)
        thc_net = float(np.mean(f[:, 7] - f[:, 6]))
        thc_walk = math.tanh(thc_net / 7.0)
        step_activity = math.tanh(float(np.mean(np.abs(self._v_ft))) / 1.2)
        fwd_raw = 0.65 * step_activity * math.tanh(0.5 * (p_left + p_right) / 11.0) + 0.55 * thc_walk - 0.65 * back_drive
        fwd_target = float(np.clip(fwd_raw, -0.8, 1.0))

        # Turn in [-1, +1] (<0 left, >0 right): direct muscle & DN asymmetry (no U-turn symmetry breaker)
        leg_asym = math.tanh((p_left - p_right) / 8.0)
        dn_asym = steer_r - steer_l
        turn_target = float(np.clip(0.70 * leg_asym + 0.55 * dn_asym, -1.0, 1.0))

        # Lateral strafe in [-1, +1] from middle-leg (T2_L vs T2_R) depression asymmetry
        lat_target = float(np.clip(math.tanh((f[1, 0] - f[3, 0]) / 14.0), -1.0, 1.0))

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
        leg_mech_uW = float(np.sum(np.abs(f[:, 2] - f[:, 3]) * np.abs(self._v_ft) * _TIP_LEVER_MM[2]) * 1e-3)
        leg_metab_uW = leg_mech_uW / 0.12
        leg_phys: dict[str, LegPhysiology] = {}
        for li, lname in enumerate(LEG_NAMES_6):
            leg_phys[lname] = LegPhysiology(
                leg_name=lname,
                ft_angle_rad=float(self._q_ft[li]),
                ft_vel_rad_s=float(self._v_ft[li]),
                coxa_pitch_rad=float(self._q_thc_p[li]),
                trochanter_angle_rad=float(self._q_cxtr[li]),
                tarsus_angle_rad=float(self._q_ta[li]),
                ti_flex_force_uN=float(f[li, 2]),
                ti_ext_force_uN=float(f[li, 3]),
                net_ft_torque_uNmm=float((f[li, 2] - f[li, 3]) * _TIP_LEVER_MM[2]),
                ti_flex_rate_slow_hz=float(self._ti_rate_ema[li, 0, 0]),
                ti_flex_rate_inter_hz=float(self._ti_rate_ema[li, 0, 1]),
                ti_flex_rate_fast_hz=float(self._ti_rate_ema[li, 0, 2]),
                ti_ext_rate_slow_hz=float(self._ti_rate_ema[li, 1, 0]),
                ti_ext_rate_fast_hz=float(self._ti_rate_ema[li, 1, 2]),
                ground_force_uN=float(leg_power[li]),
                cs_load=float(self.g_mech_6x10[li, 7]),
                feco_flex_activity=float(self.g_mech_6x10[li, 0]),
                muscle_fatigue=float(1.0 - np.mean(self.stp_r[li, 2:4, :])),
            )

        return MotorOutput(
            forward=float(self._forward_filt),
            turn=float(self._turn_filt),
            lateral=float(self._lateral_filt),
            escape_jump=max(_norm_eff("escape", 50.0), ttm_jump_norm),
            freeze_halt=max(halt_drive, freeze_drive),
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
                "groom_ant_rate_hz": float(self._eff_rates_hz.get("groom_ant", 0.0)),
                "groom_post_rate_hz": float(self._eff_rates_hz.get("groom_post", 0.0)),
                "cs_tr_strain_6": self._cs_tr_fe_ti_3x6[0].astype(np.float32),
                "cs_fe_strain_6": self._cs_tr_fe_ti_3x6[1].astype(np.float32),
                "cs_ti_unload_6": self._cs_tr_fe_ti_3x6[2].astype(np.float32),
                "cs_strain_dir_vec_6x2": self._cs_strain_dir_vec_6x2.astype(np.float32),
                "hair_plate_6x2": self._hair_plate_6x2.astype(np.float32),
                "nmj_php_gain_6x12": self.php_gain.astype(np.float32),
                "vnc_premotor_rates_hz": {k: float(self._premotor_rates_hz[k]) for k in PREMOTOR_IN_NAMES},
            },
            custom_channels=custom_out,
            leg_physiology=leg_phys,
        )

    def step_1ms(
        self,
        spikes: Any | None = None,
        *,
        engine: Any | None = None,
        octopamine: float | None = None,
        mn_spikes: Any | None = None,
        inject_proprioception: bool = True,
        build_output: bool = True,
    ) -> MotorOutput:
        """Advance headless Hill-muscle VNC integrator and virtual proprioception by 1 ms."""
        oa_base = self.octopamine if octopamine is None else float(np.clip(octopamine, 0.0, 1.0))

        self._oa_vuma1_synced = False
        spikes_1d = np.empty(0, dtype=np.float64)
        if mn_spikes is not None:
            counts, ttm_counts = self._unpack_explicit_mn(mn_spikes)
        elif isinstance(spikes, dict) or (
            isinstance(spikes, np.ndarray) and spikes.ndim == 3 and spikes.shape[0] == 6
        ):
            counts, ttm_counts = self._unpack_explicit_mn(spikes)
        else:
            spikes_1d = self._spikes_to_numpy_1d(spikes, engine=engine)
            counts, ttm_counts = self._extract_mn_from_spikes(spikes_1d)
        if not self._oa_vuma1_synced:
            oa_t_eng = getattr(engine if engine is not None else self._engine, "c_oa_vuma1", None)
            if oa_t_eng is not None and hasattr(oa_t_eng, "device"):
                self.last_engine_oa_vuma1 = float(oa_t_eng.reshape(-1)[0].item())
            else:
                self.last_engine_oa_vuma1 = 0.0

        # Peripheral EN00B* (OA-VUM) VNC octopaminergic efferent gain modulation & segregated VNC premotor rates
        n_sp = spikes_1d.size
        inv_dt_s = 1000.0 / self.dt_ms
        if n_sp > 0 and self._oa_eff_idx.size > 0:
            valid_oa = self._oa_eff_idx[self._oa_eff_idx < n_sp]
            oa_hz = (float(np.sum(spikes_1d[valid_oa])) / valid_oa.size) * inv_dt_s if valid_oa.size > 0 else 0.0
        else:
            oa_hz = 0.0
        a_in = 1.0 - math.exp(-self.dt_ms / 18.0)
        for name in PREMOTOR_IN_NAMES:
            p_idx = self._premotor_indices[name]
            if n_sp > 0 and p_idx.size > 0:
                valid_p = p_idx[p_idx < n_sp]
                p_hz = (float(np.sum(spikes_1d[valid_p])) / valid_p.size) * inv_dt_s if valid_p.size > 0 else 0.0
            else:
                p_hz = 0.0
            self._premotor_rates_hz[name] += a_in * (p_hz - self._premotor_rates_hz[name])
        for leg_i in range(6):
            idx9 = self._in09a_idx_per_leg[leg_i]
            if n_sp > 0 and idx9.size > 0:
                v9 = idx9[idx9 < n_sp]
                r9 = (float(np.sum(spikes_1d[v9])) / v9.size) * inv_dt_s if v9.size > 0 else 0.0
            else:
                r9 = 0.0
            self._in09a_rate_hz_6[leg_i] += a_in * (r9 - self._in09a_rate_hz_6[leg_i])

            idx19 = self._in19a_idx_per_leg[leg_i]
            if n_sp > 0 and idx19.size > 0:
                v19 = idx19[idx19 < n_sp]
                r19 = (float(np.sum(spikes_1d[v19])) / v19.size) * inv_dt_s if v19.size > 0 else 0.0
            else:
                r19 = 0.0
            self._in19a_rate_hz_6[leg_i] += a_in * (r19 - self._in19a_rate_hz_6[leg_i])

        self._in09_19_rate_hz = float(self._premotor_rates_hz["IN09A"])
        self._oa_eff_rate_hz += (1.0 - math.exp(-self.dt_ms / 60.0)) * (oa_hz - self._oa_eff_rate_hz)
        oa = float(np.clip(oa_base + (0.55 * (1.0 - math.exp(-self._oa_eff_rate_hz / 25.0)) if octopamine is None else 0.0), 0.0, 1.0))

        # No CPU FeCO Hook shunt overwrite: IN09A -> Hook inhibition acts strictly via real EM GABA synapses.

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
        if build_output:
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
        build_output: bool = True,
    ) -> MotorOutput:
        if spikes is not None and getattr(spikes, "ndim", 0) == 2:
            out = self._last_output
            mn_is_2d = mn_spikes is not None and getattr(mn_spikes, "ndim", 0) == 2
            t_last = spikes.shape[0] - 1
            for t in range(spikes.shape[0]):
                mn_t = mn_spikes[t] if mn_is_2d else (mn_spikes if t == 0 else None)
                out = self.step_1ms(
                    spikes[t],
                    engine=engine,
                    octopamine=octopamine,
                    mn_spikes=mn_t,
                    inject_proprioception=inject_proprioception,
                    build_output=(build_output and (t == t_last)),
                )
            return out
        n_steps = max(1, int(round(dt_ms)))
        out = self._last_output
        for t in range(n_steps):
            out = self.step_1ms(
                spikes,
                engine=engine,
                octopamine=octopamine,
                mn_spikes=mn_spikes,
                inject_proprioception=inject_proprioception,
                build_output=(build_output and (t == n_steps - 1)),
            )
        return out

    def read_output(self) -> MotorOutput:
        return self._last_output

    def get_sensory_conductances(self) -> np.ndarray:
        return self.g_mech_6x10.copy()

    @staticmethod
    def _parse_external_load_schedule(
        external_load_uN: np.ndarray | Sequence[float] | float | None,
        n_steps: int,
    ) -> np.ndarray:
        """Expand optional external load (`None`, scalar, `(6,)`, or `(T, 6)`) into `(n_steps, 6)` uN."""
        out = np.zeros((n_steps, 6), dtype=np.float64)
        if external_load_uN is None:
            return out
        arr = np.asarray(external_load_uN, dtype=np.float64)
        if arr.ndim == 0:
            out.fill(max(0.0, float(arr.item())))
        elif arr.ndim == 1:
            n = min(6, arr.size)
            out[:, :n] = np.maximum(0.0, arr[:n])[None, :]
        else:
            t_cp = min(n_steps, arr.shape[0])
            c_cp = min(6, arr.shape[1])
            out[:t_cp, :c_cp] = np.maximum(0.0, arr[:t_cp, :c_cp])
            if t_cp < n_steps and t_cp > 0:
                out[t_cp:, :c_cp] = out[t_cp - 1 : t_cp, :c_cp]
        return out

    def assay_continuum_gait(
        self,
        speed_drive: float,
        duration_ms: int = 320,
        *,
        cs_load_feedback: bool = False,
        external_load_uN: np.ndarray | Sequence[float] | float | None = None,
    ) -> dict[str, Any]:
        """DEPRECATED non-neural kinematic reference (`reference_mode="open_loop_kinematic_reference_only"`).

        Simulates an open-loop Mendes (2013) / DeAngelis (2019) speed-continuum stepping schedule
        with Cruse Rule 1 coordination purely as a kinematic comparison baseline (ZERO spiking neurons).
        Use `assay_neural_continuum_gait()` for DN-driven spiking connectome stepping measurements.

        Returns:
            Dict containing `"reference_mode": "open_loop_kinematic_reference_only"`,
            `"duty_factor"`, `"adj_clashes"`, and optional CS reference diagnostics.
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

        if not cs_load_feedback:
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
            res_ref = {
                "reference_mode": "open_loop_kinematic_reference_only",
                "duty_factor": duty,
                "adj_clashes": int(adj_clashes),
                "cs_load_feedback": False,
                "enable_cs_feedback": bool(self.enable_cs_feedback),
            }
            self._last_gait_assay_metrics = dict(res_ref)
            return res_ref

        # Closed-loop Dallmann (2017) CS load-hold & unloading-triggered stance-to-swing mode
        ext_sched = self._parse_external_load_schedule(external_load_uN, n_steps)
        has_ext_leg = np.any(ext_sched > 1e-6, axis=0)
        f_prev = np.full(6, 1.34, dtype=np.float64) + ext_sched[0]
        f_pk = f_prev.copy()
        dfdt_f = np.zeros(6, dtype=np.float64)
        r_ul = np.full(6, 15.0, dtype=np.float64)
        u_ul_peak = np.zeros(6, dtype=np.float64)
        ul_timer = np.full(6, -1, dtype=np.int64)
        a_df = 1.0 - math.exp(-1.0 / 3.0)

        swing_onsets: list[list[int]] = [[] for _ in range(6)]
        cur_stance_dur = np.zeros(6, dtype=np.float64)
        stance_durs: list[list[float]] = [[] for _ in range(6)]
        loaded_premature_liftoffs = 0

        for step_i in range(n_steps):
            timer_ms -= 1.0
            # 1) Touch down completing swings first
            for leg_i in eval_order:
                if in_swing[leg_i] and timer_ms[leg_i] <= 0.0:
                    in_swing[leg_i] = False
                    timer_ms[leg_i] = t_stance
                    ul_timer[leg_i] = -1
                    cur_stance_dur[leg_i] = 0.0

            # 2) Compute per-leg stance load, peak load, unloading rate & tiCS burst u_ul
            n_st = max(1, int(np.sum(~in_swing)))
            base_share = 8.04 / float(n_st)
            f_now = np.zeros(6, dtype=np.float64)
            u_ul = np.zeros(6, dtype=np.float64)
            for leg_i in range(6):
                if in_swing[leg_i]:
                    f_now[leg_i] = 0.0
                elif has_ext_leg[leg_i]:
                    f_now[leg_i] = 0.35 + float(ext_sched[step_i, leg_i])
                else:
                    q_p = float(np.clip(1.0 - timer_ms[leg_i] / max(1.0, t_stance), 0.0, 1.0))
                    nb_grounded = not any(in_swing[nb] for nb in adj_ipsi[leg_i])
                    if nb_grounded and q_p > 0.72:
                        taper = 1.0 - 0.80 * float(np.clip((q_p - 0.72) / 0.28, 0.0, 1.0))
                    else:
                        taper = 1.0
                    f_now[leg_i] = base_share * taper

                inst_df = (f_now[leg_i] - f_prev[leg_i]) * 1000.0
                f_prev[leg_i] = f_now[leg_i]
                dfdt_f[leg_i] += a_df * (inst_df - dfdt_f[leg_i])
                f_pk[leg_i] = max(f_now[leg_i], f_pk[leg_i] * math.exp(-1.0 / 120.0))
                neg_df = max(0.0, -dfdt_f[leg_i])
                r_ul[leg_i] = max(15.0, neg_df, r_ul[leg_i] * math.exp(-1.0 / 250.0))
                if (not in_swing[leg_i]) and f_pk[leg_i] > 0.35 and neg_df > 0.25 * r_ul[leg_i]:
                    sig_arg = max(-20.0, min(20.0, (0.38 * f_pk[leg_i] - f_now[leg_i]) / (0.12 * f_pk[leg_i] + 0.15)))
                    u_ul[leg_i] = (neg_df / (25.0 + neg_df)) / (1.0 + math.exp(-sig_arg))
                if u_ul[leg_i] > u_ul_peak[leg_i]:
                    u_ul_peak[leg_i] = u_ul[leg_i]

                if not in_swing[leg_i]:
                    if u_ul[leg_i] > 0.30 and ul_timer[leg_i] < 0:
                        ul_timer[leg_i] = 16
                    elif ul_timer[leg_i] > 0:
                        if f_now[leg_i] >= 0.50 * f_pk[leg_i] and f_now[leg_i] > 1.2:
                            ul_timer[leg_i] = -1
                        else:
                            ul_timer[leg_i] -= 1

            # 3) Evaluate stance-to-swing transitions
            for leg_i in eval_order:
                if in_swing[leg_i]:
                    continue
                cur_stance_dur[leg_i] += 1.0
                ipsi_busy = any(in_swing[nb] for nb in adj_ipsi[leg_i])
                contra_busy = bool(in_swing[contra[leg_i]])
                nb_unloading = (
                    self.enable_cs_feedback
                    and ul_timer[leg_i] < 0
                    and (
                        any(ul_timer[nb] >= 0 or (-dfdt_f[nb] > 80.0 and has_ext_leg[nb]) for nb in adj_ipsi[leg_i])
                        or ul_timer[contra[leg_i]] >= 0
                        or (-dfdt_f[contra[leg_i]] > 80.0 and has_ext_leg[contra[leg_i]])
                    )
                )
                if ipsi_busy or contra_busy or nb_unloading:
                    continue

                is_loaded = (f_now[leg_i] >= 0.38 * f_pk[leg_i]) and (f_now[leg_i] > 1.2)
                if self.enable_cs_feedback:
                    # Intact CS: unloading burst triggers swing after ~16 ms tiCS latency; sustained load holds stance!
                    unload_ready = (ul_timer[leg_i] == 0)
                    ul_pending = (ul_timer[leg_i] > 0) or (has_ext_leg[leg_i] and (-dfdt_f[leg_i] > 40.0 or u_ul[leg_i] > 0.20))
                    pep_unloaded = (timer_ms[leg_i] <= 0.0) and (not is_loaded) and (not ul_pending)
                    do_lift = unload_ready or pep_unloaded
                else:
                    # Ablated CS: ignores cuticular load hold and lifts off strictly on phase timer!
                    do_lift = bool(timer_ms[leg_i] <= 0.0)

                if do_lift:
                    if f_now[leg_i] >= 0.50 * f_pk[leg_i] and f_now[leg_i] > 1.5:
                        loaded_premature_liftoffs += 1
                    stance_durs[leg_i].append(float(cur_stance_dur[leg_i]))
                    cur_stance_dur[leg_i] = 0.0
                    in_swing[leg_i] = True
                    timer_ms[leg_i] = t_swing
                    ul_timer[leg_i] = -1
                    swing_onsets[leg_i].append(step_i)

            stance_leg_ms += int(np.sum(~in_swing))
            for a_i, b_i in adj_pairs:
                if in_swing[a_i] and in_swing[b_i]:
                    adj_clashes += 1

        mean_st_dur = np.array(
            [
                float(np.mean(stance_durs[i])) if stance_durs[i] else float(cur_stance_dur[i])
                for i in range(6)
            ],
            dtype=np.float64,
        )
        self._last_gait_assay_metrics = {
            "reference_mode": "open_loop_kinematic_reference_only",
            "swing_onset_ms_per_leg": swing_onsets,
            "loaded_premature_liftoffs": int(loaded_premature_liftoffs),
            "mean_stance_duration_ms": mean_st_dur,
            "cs_ti_unload_peak": u_ul_peak,
            "cs_load_feedback": True,
            "enable_cs_feedback": bool(self.enable_cs_feedback),
        }
        duty = float(stance_leg_ms) / float(6 * n_steps)
        return {
            "reference_mode": "open_loop_kinematic_reference_only",
            "duty_factor": duty,
            "adj_clashes": int(adj_clashes),
            "swing_onset_ms_per_leg": swing_onsets,
            "loaded_premature_liftoffs": int(loaded_premature_liftoffs),
            "mean_stance_duration_ms": mean_st_dur,
            "cs_ti_unload_peak": u_ul_peak,
            "cs_load_feedback": True,
            "enable_cs_feedback": bool(self.enable_cs_feedback),
        }

    def assay_neural_continuum_gait(
        self,
        engine: Any,
        speed_drive: float,
        duration_ms: int = 320,
        *,
        cs_load_feedback: bool = False,
        external_load_uN: np.ndarray | Sequence[float] | float | None = None,
    ) -> dict[str, Any]:
        """Run purely DN-driven closed-loop spiking VNC gait assay (ZERO MN or IN direct injection).

        Drives ONLY descending locomotor command DNs (`DNa01`, `DNa02`, `DNp09`, `BDN2`, `oDN1`)
        plus real ascending `leg_sn` proprioception (respecting `self.enable_cs_feedback`).
        Never injects external conductances onto `Tr_lev`, `Tr_dep`, `IN06B`, `IN07B`, `IN19B`, or
        `IN21A` (note: `IN21A` is predominantly glutamatergic inhibitory via `GluCla`, NOT excitatory).

        Returns honest emergent stepping metrics read strictly from spiking `Tr_lev` vs `Tr_dep` MNs
        with `"emergent_from_dn_only": True`.
        """
        self.bind_engine(engine)
        self.reset()
        u = float(np.clip(speed_drive, 0.05, 1.0))
        n_steps = max(20, int(duration_ms))

        dn_fwd = _resolve_query_indices(engine, ("DNa01", "DNa02", "DNp09", "BDN2", "oDN1"))
        in06b_idx = self._premotor_indices["IN06B"]
        in07b_idx = self._premotor_indices["IN07B"]
        in19b_idx = self._premotor_indices["IN19B"]
        in21a_idx = self._premotor_indices["IN21A"]  # predominantly glutamatergic inhibitory (GluCla)

        mn_pools = engine.get_leg_mn_pools() if hasattr(engine, "get_leg_mn_pools") else {}
        sn_map = engine.get_leg_sn_channels() if hasattr(engine, "get_leg_sn_channels") else {}
        tr_lev_idx: list[np.ndarray] = []
        tr_dep_idx: list[np.ndarray] = []
        cs_load_idx: list[np.ndarray] = []
        for leg_i, leg in enumerate(LEG_NAMES_6):
            ld = mn_pools.get(leg, {}) if isinstance(mn_pools, dict) else {}
            tr_lev_idx.append(_as_numpy_1d(ld.get("Tr_lev", {}).get("all", ())).astype(np.int64, copy=False))
            tr_dep_idx.append(_as_numpy_1d(ld.get("Tr_dep", {}).get("all", ())).astype(np.int64, copy=False))
            sd = sn_map.get(leg, {}) if isinstance(sn_map, dict) else {}
            cs_load_idx.append(
                self._leg_cs_idx_per_leg[leg_i]
                if self._leg_cs_idx_per_leg[leg_i].size > 0
                else _filter_pure_leg_cs_indices(engine, _as_numpy_1d(sd.get("cs_load", ())).astype(np.int64, copy=False))
            )

        adj_pairs = ((0, 1), (1, 4), (2, 3), (3, 5))
        tr_lev_env = np.zeros(6, dtype=np.float64)
        tr_dep_env = np.zeros(6, dtype=np.float64)
        a_mn = 1.0 - math.exp(-1.0 / 6.0)

        ext_sched = (
            self._parse_external_load_schedule(external_load_uN, n_steps)
            if cs_load_feedback
            else np.zeros((n_steps, 6), dtype=np.float64)
        )
        has_ext_sched = bool(cs_load_feedback and external_load_uN is not None and np.any(ext_sched > 1e-6))
        u_ul_peak = np.zeros(6, dtype=np.float64)

        prev_emergent_swing = np.zeros(6, dtype=bool)
        swing_onsets: list[list[int]] = [[] for _ in range(6)]
        cur_stance_dur = np.zeros(6, dtype=np.float64)
        stance_durs: list[list[float]] = [[] for _ in range(6)]
        loaded_premature_liftoffs = 0

        in06b_sp_tot = 0
        in07b_sp_tot = 0
        in19b_sp_tot = 0
        in21a_sp_tot = 0
        tr_lev_sp_tot = 0
        tr_dep_sp_tot = 0
        per_leg_stance_ms = np.zeros(6, dtype=np.int64)
        adj_clashes = 0
        warmup = min(40, n_steps // 4)
        measured_steps = 0

        g_dn_drive = float(5.5 + 14.0 * u)
        for step_i in range(n_steps):
            # 1) Descending locomotor DN drive ONLY (ZERO MN or IN direct conductance injection!)
            if dn_fwd.size > 0:
                engine.add_external_conductance(dn_fwd, g_exc_nS=g_dn_drive)

            # 2) Optional external cuticular load perturbation routed purely to sensory CS afferents
            if has_ext_sched and self.enable_cs_feedback:
                for leg_i in range(6):
                    f_ext = float(ext_sched[step_i, leg_i])
                    if f_ext > 1e-6 and cs_load_idx[leg_i].size > 0:
                        g_cs_ext = float(1.95 * (f_ext / (2.8 + f_ext)))
                        engine.add_external_conductance(cs_load_idx[leg_i], g_exc_nS=g_cs_ext)

            # 3) Real spiking connectome step + closed-loop delayed ascending leg_sn proprioception
            spikes = engine.step_1ms()
            sp_1d = self._spikes_to_numpy_1d(spikes)
            self.step_1ms(spikes, engine=engine, inject_proprioception=True)
            u_ul_peak = np.maximum(u_ul_peak, self._cs_tr_fe_ti_3x6[2])
            n_sp = sp_1d.size

            if n_sp > 0:
                if in06b_idx.size > 0:
                    in06b_sp_tot += int(np.sum(sp_1d[in06b_idx[in06b_idx < n_sp]]))
                if in07b_idx.size > 0:
                    in07b_sp_tot += int(np.sum(sp_1d[in07b_idx[in07b_idx < n_sp]]))
                if in19b_idx.size > 0:
                    in19b_sp_tot += int(np.sum(sp_1d[in19b_idx[in19b_idx < n_sp]]))
                if in21a_idx.size > 0:
                    in21a_sp_tot += int(np.sum(sp_1d[in21a_idx[in21a_idx < n_sp]]))

            # 4) Decode emergent stance/swing strictly from spiking Tr_lev vs Tr_dep MN bursts
            emergent_swing = np.zeros(6, dtype=bool)
            for leg_i in range(6):
                l_idx = tr_lev_idx[leg_i]
                d_idx = tr_dep_idx[leg_i]
                s_lev = float(np.sum(sp_1d[l_idx[l_idx < n_sp]])) if (n_sp > 0 and l_idx.size > 0) else 0.0
                s_dep = float(np.sum(sp_1d[d_idx[d_idx < n_sp]])) if (n_sp > 0 and d_idx.size > 0) else 0.0
                tr_lev_sp_tot += int(s_lev)
                tr_dep_sp_tot += int(s_dep)
                r_lev = s_lev / max(1, l_idx.size)
                r_dep = s_dep / max(1, d_idx.size)
                tr_lev_env[leg_i] += a_mn * (r_lev - tr_lev_env[leg_i])
                tr_dep_env[leg_i] += a_mn * (r_dep - tr_dep_env[leg_i])
                emergent_swing[leg_i] = tr_lev_env[leg_i] > (tr_dep_env[leg_i] + 0.015)

                if emergent_swing[leg_i] and not prev_emergent_swing[leg_i]:
                    swing_onsets[leg_i].append(step_i)
                    if cur_stance_dur[leg_i] > 0.0:
                        stance_durs[leg_i].append(float(cur_stance_dur[leg_i]))
                        cur_stance_dur[leg_i] = 0.0
                    if has_ext_sched and ext_sched[step_i, leg_i] > 1.0:
                        loaded_premature_liftoffs += 1
                elif not emergent_swing[leg_i]:
                    cur_stance_dur[leg_i] += 1.0
            prev_emergent_swing[:] = emergent_swing

            if step_i >= warmup:
                measured_steps += 1
                per_leg_stance_ms += (~emergent_swing).astype(np.int64)
                for a_i, b_i in adj_pairs:
                    if emergent_swing[a_i] and emergent_swing[b_i]:
                        adj_clashes += 1

        denom = max(1, measured_steps)
        per_leg_duty = per_leg_stance_ms.astype(np.float64) / float(denom)
        dur_s = float(n_steps) * 0.001
        mean_st_dur = np.array(
            [
                float(np.mean(stance_durs[i])) if stance_durs[i] else float(cur_stance_dur[i])
                for i in range(6)
            ],
            dtype=np.float64,
        )
        return {
            "emergent_from_dn_only": True,
            "direct_mn_or_in_injection": False,
            "driven_dns": ("DNa01", "DNa02", "DNp09", "BDN2", "oDN1"),
            "driven_dn_count": int(dn_fwd.size),
            "duty_factor": float(np.mean(per_leg_duty)),
            "adj_clashes": int(adj_clashes),
            "per_leg_duty": per_leg_duty,
            "in06b_spikes": int(in06b_sp_tot),
            "in07b_spikes": int(in07b_sp_tot),
            "in19b_spikes": int(in19b_sp_tot),
            "in21a_spikes": int(in21a_sp_tot),
            "in06b_rate_hz": float(in06b_sp_tot) / max(1.0, float(in06b_idx.size) * dur_s),
            "in07b_rate_hz": float(in07b_sp_tot) / max(1.0, float(in07b_idx.size) * dur_s),
            "in19b_rate_hz": float(in19b_sp_tot) / max(1.0, float(in19b_idx.size) * dur_s),
            "in21a_rate_hz": float(in21a_sp_tot) / max(1.0, float(in21a_idx.size) * dur_s),
            "tr_lev_spikes": int(tr_lev_sp_tot),
            "tr_dep_spikes": int(tr_dep_sp_tot),
            "speed_drive": float(u),
            "duration_ms": int(n_steps),
            "swing_onset_ms_per_leg": swing_onsets,
            "loaded_premature_liftoffs": int(loaded_premature_liftoffs),
            "mean_stance_duration_ms": mean_st_dur,
            "cs_ti_unload_peak": u_ul_peak,
            "cs_load_feedback": bool(cs_load_feedback),
            "enable_cs_feedback": bool(self.enable_cs_feedback),
        }

    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        """Serialize all Hill-muscle, FIFO, virtual-kinematics & readout states into pickle-free NumPy arrays."""
        eff_keys = sorted(self._eff_rates_hz.keys())
        eff_rates = np.array([float(self._eff_rates_hz[k]) for k in eff_keys], dtype=np.float64)
        custom_keys = sorted(self._custom_channels.keys())
        custom_rates = np.array([float(self._custom_channels[k].rate_hz) for k in custom_keys], dtype=np.float64)
        premotor_rates = np.array([float(self._premotor_rates_hz[k]) for k in PREMOTOR_IN_NAMES], dtype=np.float64)
        return {
            "kind": np.array("vnc_motor"),
            "t_ms": np.array(int(self.t_ms), dtype=np.int64),
            "octopamine": np.array(float(self.octopamine), dtype=np.float64),
            "enable_proprioception": np.array(int(self.enable_proprioception), dtype=np.int8),
            "dt_ms": np.array(float(self.dt_ms), dtype=np.float64),
            "seed": np.array(int(self._seed), dtype=np.int64),
            "nmj_delay": self._nmj_delay.copy(),
            "ttm_delay": self._ttm_delay.copy(),
            "stp_u": self.stp_u.copy(),
            "stp_r": self.stp_r.copy(),
            "ti_rate_ema": self._ti_rate_ema.copy(),
            "g_iia": self.g_iia.copy(),
            "g_iib": self.g_iib.copy(),
            "des_iia": self.des_iia.copy(),
            "des_iib": self.des_iib.copy(),
            "calcium": self.calcium.copy(),
            "activation": self.activation.copy(),
            "muscle_force_uN": self.muscle_force_uN.copy(),
            "ttm_act": self._ttm_act.copy(),
            "jump_force_uN": self.jump_force_uN.copy(),
            "oa_eff_rate_hz": np.array(float(self._oa_eff_rate_hz), dtype=np.float64),
            "in09_19_rate_hz": np.array(float(self._in09_19_rate_hz), dtype=np.float64),
            "in09a_rate_hz_6": self._in09a_rate_hz_6.copy(),
            "in19a_rate_hz_6": self._in19a_rate_hz_6.copy(),
            "premotor_keys": np.array(PREMOTOR_IN_NAMES, dtype="U16"),
            "premotor_rates_hz": premotor_rates,
            "active_flex_ec": self._active_flex_ec.copy(),
            "active_ext_ec": self._active_ext_ec.copy(),
            "q_ft": self._q_ft.copy(),
            "v_ft": self._v_ft.copy(),
            "q_cxtr": self._q_cxtr.copy(),
            "v_cxtr": self._v_cxtr.copy(),
            "q_extra_leg": np.vstack(
                [
                    self._q_ta, self._v_ta,
                    self._q_thc_y, self._v_thc_y,
                    self._q_thc_p, self._v_thc_p,
                    self._q_thc_r, self._v_thc_r,
                    self._q_cxr, self._v_cxr,
                ]
            ).copy(),
            "hill_l_norm": self._hill_l_norm.copy(),
            "hill_f_vel": self._hill_f_vel.copy(),
            "prev_theta_fti_deg": self._prev_theta_fti_deg.copy(),
            "claw_hyst_deg": self._claw_hyst_deg.copy(),
            "virt_load_uN": self._virt_load_uN.copy(),
            "prev_load_uN": self._prev_load_uN.copy(),
            "dfdt_uN_s": self._dfdt_uN_s.copy(),
            "cs_peak_force_6": self._cs_peak_force_6.copy(),
            "cs_max_unload_rate_6": self._cs_max_unload_rate_6.copy(),
            "cs_swing_release_6": self._cs_swing_release_6.copy(),
            "cs_tr_fe_ti_3x6": self._cs_tr_fe_ti_3x6.copy(),
            "cs_strain_dir_vec_6x2": self._cs_strain_dir_vec_6x2.copy(),
            "hair_plate_6x2": self._hair_plate_6x2.copy(),
            "php_gain": self.php_gain.copy(),
            "cs_feedback_enabled": np.array(int(self.enable_cs_feedback), dtype=np.int8),
            "g_mech_6x10": self.g_mech_6x10.copy(),
            "sn_delay": self._sn_delay.copy(),
            "contacts": self._contacts.astype(np.int8),
            "forward_filt": np.array(float(self._forward_filt), dtype=np.float64),
            "turn_filt": np.array(float(self._turn_filt), dtype=np.float64),
            "lateral_filt": np.array(float(self._lateral_filt), dtype=np.float64),
            "eff_keys": np.array(eff_keys, dtype="U64"),
            "eff_rates": eff_rates,
            "custom_keys": np.array(custom_keys, dtype="U64"),
            "custom_rates": custom_rates,
        }

    def load_state_dict_numpy(self, d: dict[str, np.ndarray]) -> None:
        """Restore exact pickle-free state saved by `state_dict_numpy()` with zero drift."""
        if not d:
            return
        if "t_ms" in d:
            self.t_ms = int(np.asarray(d["t_ms"]).item())
        if "octopamine" in d:
            self.octopamine = float(np.asarray(d["octopamine"]).item())
        if "enable_proprioception" in d:
            self.enable_proprioception = bool(int(np.asarray(d["enable_proprioception"]).item()))
        if "dt_ms" in d:
            new_dt = float(np.asarray(d["dt_ms"]).item())
            if new_dt != self.dt_ms:
                self.dt_ms = new_dt
                self._recompute_dt_decays()
        if "seed" in d:
            self._seed = int(np.asarray(d["seed"]).item())
        for attr, key in (
            ("_nmj_delay", "nmj_delay"),
            ("_ttm_delay", "ttm_delay"),
            ("stp_u", "stp_u"),
            ("stp_r", "stp_r"),
            ("_ti_rate_ema", "ti_rate_ema"),
            ("g_iia", "g_iia"),
            ("g_iib", "g_iib"),
            ("des_iia", "des_iia"),
            ("des_iib", "des_iib"),
            ("calcium", "calcium"),
            ("activation", "activation"),
            ("muscle_force_uN", "muscle_force_uN"),
            ("_ttm_act", "ttm_act"),
            ("jump_force_uN", "jump_force_uN"),
            ("_active_flex_ec", "active_flex_ec"),
            ("_active_ext_ec", "active_ext_ec"),
            ("_q_ft", "q_ft"),
            ("_v_ft", "v_ft"),
            ("_q_cxtr", "q_cxtr"),
            ("_prev_theta_fti_deg", "prev_theta_fti_deg"),
            ("_claw_hyst_deg", "claw_hyst_deg"),
            ("_virt_load_uN", "virt_load_uN"),
            ("_prev_load_uN", "prev_load_uN"),
            ("_dfdt_uN_s", "dfdt_uN_s"),
            ("g_mech_6x10", "g_mech_6x10"),
            ("_sn_delay", "sn_delay"),
        ):
            if key in d:
                getattr(self, attr)[:] = np.asarray(d[key], dtype=np.float64)
        if "contacts" in d:
            self._contacts[:] = np.asarray(d["contacts"]).astype(bool)
        if "v_cxtr" in d:
            self._v_cxtr[:] = np.asarray(d["v_cxtr"], dtype=np.float64)
        else:
            self._v_cxtr.fill(0.0)
        if "q_extra_leg" in d:
            qe = np.asarray(d["q_extra_leg"], dtype=np.float64)
            if qe.shape == (10, 6):
                self._q_ta[:] = qe[0]
                self._v_ta[:] = qe[1]
                self._q_thc_y[:] = qe[2]
                self._v_thc_y[:] = qe[3]
                self._q_thc_p[:] = qe[4]
                self._v_thc_p[:] = qe[5]
                self._q_thc_r[:] = qe[6]
                self._v_thc_r[:] = qe[7]
                self._q_cxr[:] = qe[8]
                self._v_cxr[:] = qe[9]
        else:
            for arr in (
                self._q_ta, self._v_ta,
                self._q_thc_y, self._v_thc_y,
                self._q_thc_p, self._v_thc_p,
                self._q_thc_r, self._v_thc_r,
                self._q_cxr, self._v_cxr,
            ):
                arr.fill(0.0)
        if "hill_l_norm" in d:
            self._hill_l_norm[:] = np.asarray(d["hill_l_norm"], dtype=np.float64)
        else:
            self._hill_l_norm.fill(1.0)
        if "hill_f_vel" in d:
            self._hill_f_vel[:] = np.asarray(d["hill_f_vel"], dtype=np.float64)
        else:
            self._hill_f_vel.fill(1.0)
        if "cs_peak_force_6" in d:
            self._cs_peak_force_6[:] = np.asarray(d["cs_peak_force_6"], dtype=np.float64).reshape(6)
        else:
            self._cs_peak_force_6[:] = self._virt_load_uN
        if "cs_max_unload_rate_6" in d:
            self._cs_max_unload_rate_6[:] = np.asarray(d["cs_max_unload_rate_6"], dtype=np.float64).reshape(6)
        else:
            self._cs_max_unload_rate_6.fill(15.0)
        if "cs_swing_release_6" in d:
            self._cs_swing_release_6[:] = np.asarray(d["cs_swing_release_6"], dtype=np.float64).reshape(6)
        else:
            self._cs_swing_release_6.fill(0.0)
        if "cs_tr_fe_ti_3x6" in d:
            self._cs_tr_fe_ti_3x6[:] = np.asarray(d["cs_tr_fe_ti_3x6"], dtype=np.float64).reshape(3, 6)
        else:
            self._cs_tr_fe_ti_3x6.fill(0.0)
        if "cs_strain_dir_vec_6x2" in d:
            self._cs_strain_dir_vec_6x2[:] = np.asarray(d["cs_strain_dir_vec_6x2"], dtype=np.float64).reshape(6, 2)
        else:
            self._cs_strain_dir_vec_6x2.fill(0.0)
        if "hair_plate_6x2" in d:
            self._hair_plate_6x2[:] = np.asarray(d["hair_plate_6x2"], dtype=np.float64).reshape(6, 2)
        else:
            self._hair_plate_6x2.fill(0.0)
        if "php_gain" in d:
            self.php_gain[:] = np.asarray(d["php_gain"], dtype=np.float64).reshape(6, 12)
        else:
            self.php_gain.fill(1.0)
        if "cs_feedback_enabled" in d:
            self.enable_cs_feedback = bool(int(np.asarray(d["cs_feedback_enabled"]).item()) != 0)
        else:
            self.enable_cs_feedback = True
        if "oa_eff_rate_hz" in d:
            self._oa_eff_rate_hz = float(np.asarray(d["oa_eff_rate_hz"]).item())
        if "in09a_rate_hz_6" in d:
            self._in09a_rate_hz_6[:] = np.asarray(d["in09a_rate_hz_6"], dtype=np.float64).reshape(6)
        else:
            self._in09a_rate_hz_6.fill(0.0)
        if "in19a_rate_hz_6" in d:
            self._in19a_rate_hz_6[:] = np.asarray(d["in19a_rate_hz_6"], dtype=np.float64).reshape(6)
        else:
            self._in19a_rate_hz_6.fill(0.0)
        for k in self._premotor_rates_hz:
            self._premotor_rates_hz[k] = 0.0
        if "premotor_rates_hz" in d:
            pr = np.asarray(d["premotor_rates_hz"], dtype=np.float64).ravel()
            if "premotor_keys" in d:
                pkeys = [str(k) for k in np.asarray(d["premotor_keys"]).ravel()]
                for k, v in zip(pkeys, pr):
                    if k in self._premotor_rates_hz:
                        self._premotor_rates_hz[k] = float(v)
            elif pr.size == len(PREMOTOR_IN_NAMES_7):
                # Legacy v1.5 checkpoint compatibility (7-element order)
                for i, k in enumerate(PREMOTOR_IN_NAMES_7):
                    self._premotor_rates_hz[k] = float(pr[i])
            else:
                for i, k in enumerate(PREMOTOR_IN_NAMES):
                    if i < pr.size:
                        self._premotor_rates_hz[k] = float(pr[i])
        if "in09_19_rate_hz" in d:
            self._in09_19_rate_hz = float(np.asarray(d["in09_19_rate_hz"]).item())
        else:
            self._in09_19_rate_hz = float(self._premotor_rates_hz.get("IN09A", 0.0))
        for k in self._eff_rates_hz:
            self._eff_rates_hz[k] = 0.0
        if "eff_keys" in d and "eff_rates" in d:
            keys = [str(k) for k in np.asarray(d["eff_keys"]).ravel()]
            vals = np.asarray(d["eff_rates"], dtype=np.float64).ravel()
            for k, v in zip(keys, vals):
                if k in self._eff_rates_hz:
                    self._eff_rates_hz[k] = float(v)
        for ch in self._custom_channels.values():
            ch.rate_hz = 0.0
        if "custom_keys" in d and "custom_rates" in d:
            ckeys = [str(k) for k in np.asarray(d["custom_keys"]).ravel()]
            cvals = np.asarray(d["custom_rates"], dtype=np.float64).ravel()
            for k, v in zip(ckeys, cvals):
                if k in self._custom_channels:
                    self._custom_channels[k].rate_hz = float(v)
        # Restore exact output filter states without mutating them via _build_motor_output()
        fwd_s = float(np.asarray(d["forward_filt"]).item()) if "forward_filt" in d else self._forward_filt
        trn_s = float(np.asarray(d["turn_filt"]).item()) if "turn_filt" in d else self._turn_filt
        lat_s = float(np.asarray(d["lateral_filt"]).item()) if "lateral_filt" in d else self._lateral_filt
        self._forward_filt = fwd_s
        self._turn_filt = trn_s
        self._lateral_filt = lat_s
        self._last_output = self._build_motor_output()
        self._forward_filt = fwd_s
        self._turn_filt = trn_s
        self._lateral_filt = lat_s
        self._last_output.forward = fwd_s
        self._last_output.turn = trn_s
        self._last_output.lateral = lat_s
