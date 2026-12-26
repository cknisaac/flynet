"""Biophysical stereo Hopf arista, 3D graviception, closed-loop wind & JO-A..F port for FlyNet (v2.0).

Implements `HopfStereoAristaPort` (v2.0):
  - 3D near-field acoustic dipole particle-velocity projection (`project_point_source_stereo`,
    Göpfert & Robert 2001/2002; Morley et al. 2012/2018) capturing `~18-25 dB` inter-antennal
    velocity contrast and inter-arista propagation delay across the `0.66 mm` baseline.
  - Strictly causal DC-blocker (`15 Hz`) + Stokes viscous boundary-layer filter (`350/1200 Hz`)
    without destructive opposite-phase stereo cross-talk cancellation.
  - Coupled 3-ODE **Nadrowski-Albert-Göpfert (2008) active Hopf hair-bundle oscillator**
    integrated continuously at `32 kHz` (`dt = 31.25 us` RK2), dynamically tuned by ectotherm
    body temperature (`Q10 = 1.95`, Effertz et al. 2011; Ritchie 2001) and octopaminergic /
    efferent active motor gain (Andrés et al. 2016), generating spontaneous `~20-30 nm` thermal
    oscillations in total silence!
  - All **6 Johnston's Organ subgroups (`JO-A`, `JO-B`, `JO-C`, `JO-D`, `JO-E`, `JO-F`)**:
      * `JO-A` & `JO-B`: Half-wave opponent push (`+x`) vs pull (`-x`) phase coding (Nadrowski 2008;
        Kamikouchi 2009) across tonotopic sine-song (`100-180 Hz`) vs pulse-song (`180-500 Hz`) bands.
      * `JO-C` & `JO-E`: **3D `1g` graviception** (encoding head pitch symmetrically & roll
        antisymmetrically across inclined 3D funiculus hinge axes; Kamikouchi et al. *Nature* 2009;
        Yorozu et al. *Nature* 2009) + **closed-loop self-motion relative airflow**
        (`u_rel = R_head^T (w_world - v_head)`, Suver et al. 2019; Fuller et al. 2014), partitioned
        into tonic non-adapting (`JO-CM/EV`) and phasic-adapting (`JO-CA/CL/ED`) subzones with
        purely excitatory cation open-probability modulation (zero artificial Cl- `g_inh`).
      * `JO-D` (`JO-DA/DP`): Combined `100-220 Hz` vibration + posterior static deflection (Matsuo 2014).
      * `JO-F` (`JO-FD1/FD2/FV`, `78` neurons): Antennal contact/dust/large-deflection sensor
        triggering `aBN1/2 -> aDN1/2` antennal grooming (Hampel et al. 2015, 2020).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

# Thermal energy at 298 K (25 C) & speed of sound in air (mm/s)
K_B_T_J: float = 4.11e-21
SPEED_OF_SOUND_MM_S: float = 343_000.0
INTER_ARISTA_HALF_MM: float = 0.33  # 0.66 mm bilateral arista separation (Morley et al. 2012)
INTERNAL_SR_HZ: int = 16000
SAMPLES_PER_MS: int = 16
MECH_SUBSTEPS: int = 2  # 32 kHz (dt = 31.25 us) RK2 mechanical integration


def _quat_to_rotmat(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Convert `(w, x, y, z)` unit quaternion to `3x3` rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    if q.size != 4:
        return np.eye(3, dtype=np.float64)
    nrm = float(np.linalg.norm(q))
    if nrm < 1e-12 or not np.isfinite(nrm):
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / nrm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _euler_ypr_to_rotmat(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Intrinsic Z (yaw) -> Y (pitch) -> X (roll) neck rotation matrix."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def project_point_source_stereo(
    mono_pcm: np.ndarray,
    azimuth_deg: float,
    *,
    distance_mm: float = 4.5,
    elevation_deg: float = 0.0,
    sample_rate_hz: int = INTERNAL_SR_HZ,
) -> np.ndarray:
    """Project a mono acoustic dipole/point source onto bilateral `±45 deg` aristae (Morley 2012).

    Models true 3D near-field acoustic dipole particle velocity (`1/r^3` + `1/(c0*r^2) d/dt` +
    head boundary-layer shadowing across the `0.66 mm` inter-arista baseline), yielding realistic
    `~18-25 dB` inter-antennal velocity contrast during close-range courtship (`2-6 mm`) while
    converging smoothly to far-field directional cosine projection at `distance_mm >= 80 mm`.
    `azimuth_deg > 0` is Left; `azimuth_deg < 0` is Right.
    """
    m = np.asarray(mono_pcm, dtype=np.float64)
    if m.ndim != 1:
        raise ValueError(f"Expected 1D mono_pcm, got shape {m.shape}")
    if m.size == 0:
        return np.zeros((0, 2), dtype=np.float32)

    phi = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    r_src = max(1.0, float(distance_mm))

    # Source position & radially oriented wing-dipole axis in head frame (+X forward, +Y left, +Z up)
    dir_src = np.array(
        [math.cos(el) * math.cos(phi), math.cos(el) * math.sin(phi), math.sin(el)],
        dtype=np.float64,
    )
    pos_src = r_src * dir_src
    p_axis = dir_src  # Singing male wing dipole points toward receiver

    # Left & Right arista centers (0, ±0.33 mm, 0) & outward deflection normals (cos 45, ±sin 45, 0)
    pos_ears = (
        np.array([0.0, +INTER_ARISTA_HALF_MM, 0.0], dtype=np.float64),
        np.array([0.0, -INTER_ARISTA_HALF_MM, 0.0], dtype=np.float64),
    )
    c45 = math.cos(math.radians(45.0))
    e_normals = (
        np.array([c45, +c45, 0.0], dtype=np.float64),
        np.array([c45, -c45, 0.0], dtype=np.float64),
    )

    sr = float(max(1000, int(sample_rate_hz)))
    dt = 1.0 / sr
    dm_dt = np.gradient(m) / dt if m.size >= 2 else np.zeros_like(m)
    t_idx = np.arange(m.size, dtype=np.float64)

    # Reference scale at center r_src so output amplitude remains normalized ~O(|mono_pcm|)
    ref_nf = 2.0 / (r_src ** 3) + (2.0 * math.pi * 180.0) / (SPEED_OF_SOUND_MM_S * (r_src ** 2))
    out = np.empty((m.size, 2), dtype=np.float64)

    for s_i in range(2):
        vec = pos_ears[s_i] - pos_src
        dist_s = max(0.5, float(np.linalg.norm(vec)))
        r_hat = vec / dist_s
        e_n = e_normals[s_i]

        # Sub-sample fractional propagation delay
        delay_samp = (dist_s / SPEED_OF_SOUND_MM_S) * sr
        m_del = np.interp(t_idx - delay_samp, t_idx, m, left=0.0, right=0.0)
        dm_del = np.interp(t_idx - delay_samp, t_idx, dm_dt, left=0.0, right=0.0)

        # 3D dipole spatial tensor: 3 (p . r_hat) r_hat - p
        p_dot_r = float(np.dot(p_axis, r_hat))
        dip_vec = 3.0 * p_dot_r * r_hat - p_axis
        proj_nf = float(np.dot(dip_vec, e_n))
        # Far-field 1/r radiation term
        rad_vec = p_dot_r * r_hat
        proj_ff = float(np.dot(rad_vec, e_n))

        # Head capsule viscous acoustic diffraction / shadowing enhancement for contralateral ear in near-field
        lat_sign = +1.0 if s_i == 0 else -1.0
        contra_exposure = lat_sign * math.sin(phi)  # >0 ipsilateral, <0 contralateral
        nf_weight = 1.0 / (1.0 + (r_src / 8.0) ** 2)
        head_shadow = math.exp(1.15 * nf_weight * contra_exposure)

        u_s = head_shadow * (
            proj_nf * (m_del / (dist_s ** 3) + dm_del / (SPEED_OF_SOUND_MM_S * (dist_s ** 2)))
            + proj_ff * (dm_del / ((SPEED_OF_SOUND_MM_S ** 2) * dist_s))
        )
        ref_tot = ref_nf + (2.0 * math.pi * 180.0) / ((SPEED_OF_SOUND_MM_S ** 2) * r_src)
        out[:, s_i] = u_s / max(ref_tot, 1e-18)

    return out.astype(np.float32)


@dataclass
class AuditionConfig:
    """Biophysical parameters for `HopfStereoAristaPort` (Nadrowski 2008; Kamikouchi 2009; Patella 2018)."""

    sample_rate_hz: int = INTERNAL_SR_HZ
    f_dc_hz: float = 15.0
    f_stokes_z_hz: float = 350.0
    f_stokes_p_hz: float = 1200.0
    stereo_cross_talk: float = 0.08  # Weak viscous coupling; never cancels opposite-phase dipole velocity

    # Active Hopf hair-bundle mechanics (Nadrowski, Albert & Göpfert 2008; Effertz 2011)
    m_kg: float = 1.0e-11
    gamma_ns_m: float = 2.5e-8
    k_sp_n_m: float = 0.70e-4
    n_tr: float = 1600.0
    k_gs_n_m: float = 1.125e-7
    g_slope_target: float = 1.35
    tau_a_ms: float = 1.00
    f_max_ratio: float = 1.00
    s_fb: float = 0.80
    drive_scale_n: float = 3.0e-10
    x_max_m: float = 8.0e-5
    l_eff_m: float = 3.0e-4
    enable_thermal_noise: bool = True
    hopf_q10: float = 1.95
    temp_ref_c: float = 23.0

    # Series NOMPC -> Nan/Iav mechanotransduction onto JO-A, JO-B, JO-D (in nS)
    x_half_a_m: float = 165.0e-9
    sigma_a_m: float = 58.0e-9
    x_half_b_m: float = 160.0e-9
    sigma_b_m: float = 60.0e-9
    k_half_nan: float = 0.28
    omega_ref_rad_s: float = 2.0 * math.pi * 320.0
    g_exc_jo_a_max_ns: float = 10.5
    g_exc_jo_b_max_ns: float = 8.8
    g_exc_jo_d_max_ns: float = 7.5
    g_exc_jo_f_max_ns: float = 9.0

    # 3D Graviception (1g) & Closed-Loop Wind JO-C / JO-E parameters (Kamikouchi 2009; Suver 2019)
    wind_ant_angle_deg: float = 52.0
    funiculus_elev_deg: float = 30.0
    wind_aero_coeff: float = 1.0
    gravity_torque_coeff: float = 0.045  # ~0.44 deflection units per 1g tilt (Kamikouchi 2009)
    wind_tau_mech_ms: float = 15.0
    wind_tau_adapt_ms: float = 1500.0
    wind_d_half: float = 0.22
    jo_ce_tonic_base_ns: float = 0.65    # Spontaneous resting cation conductance (no Cl- g_inh!)
    g_exc_jo_ce_max_ns: float = 8.5
    jo_f_deflection_thresh: float = 0.34


class _SingleHopfAristaState:
    """Persistent continuous-time state for one antennal arista active Hopf oscillator."""

    def __init__(self, cfg: AuditionConfig) -> None:
        self.cfg = cfg
        self.d_gate = math.sqrt(4.0 * K_B_T_J * cfg.g_slope_target / cfg.k_gs_n_m)
        self.z_eff = cfg.k_gs_n_m * self.d_gate
        self.lambda_a = (cfg.tau_a_ms * 1e-3) * cfg.k_gs_n_m
        self.inv_la = 1.0 / self.lambda_a
        self.f_max = cfg.f_max_ratio * self.z_eff
        self.d_e0 = self.z_eff * (0.5 * self.d_gate + (self.f_max / cfg.k_gs_n_m) * (1.0 - 0.5 * cfg.s_fb))
        self.xa0 = -self.d_e0 / max(self.z_eff, 1e-30)
        self.reset()

    def reset(self) -> None:
        self.x = 0.0
        self.v = 0.0
        self.xap = self.xa0
        self.xam = self.xa0

    def step_chunk_1ms(
        self,
        u_air_16: np.ndarray,
        rng: np.random.Generator,
        *,
        q10_scale: float = 1.0,
        motor_gain: float = 1.0,
        stiff_scale: float = 1.0,
        s_fb_eff: float | None = None,
        damping_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate 16 samples at 16 kHz (32 RK2 substeps at 32 kHz); return 4x0.25ms `(x_4, v_4)`."""
        c = self.cfg
        dt = 1.0 / float(INTERNAL_SR_HZ * MECH_SUBSTEPS)
        half_dt = 0.5 * dt
        inv_m = 1.0 / c.m_kg
        inv_kbt = 1.0 / K_B_T_J
        gamma = c.gamma_ns_m * max(0.5, float(damping_scale))
        # Ectotherm temperature + OA/5-HT tune resonant stiffness & active Hopf feedback at exact P0 == 0.5 symmetry!
        k_sp = c.k_sp_n_m * (q10_scale ** 0.65) * max(0.5, float(stiff_scale))
        k_gs = c.k_gs_n_m
        d_gate = self.d_gate
        z_eff = self.z_eff
        inv_la = self.inv_la * q10_scale
        f_max = self.f_max * max(0.35, float(motor_gain))
        s_fb = c.s_fb if s_fb_eff is None else max(0.35, min(0.98, float(s_fb_eff)))
        # Recompute d_e0 dynamically from (f_max, s_fb) so resting open probability stays locked at P_0 === 0.5
        # (P_0*(1-P_0) === 0.25 maximal negative gating-spring stiffness; Nadrowski 2008; Andrés 2016)!
        d_e0 = z_eff * (0.5 * d_gate + (f_max / k_gs) * (1.0 - 0.5 * s_fb))
        half_n_kgs = 0.5 * c.n_tr * k_gs
        inv_xmax = 1.0 / c.x_max_m
        drive_scale = c.drive_scale_n
        sig_th = math.sqrt(2.0 * gamma * K_B_T_J / dt) if c.enable_thermal_noise else 0.0

        noise = rng.standard_normal(len(u_air_16) * MECH_SUBSTEPS) * sig_th if sig_th > 0.0 else None

        x = self.x
        v = self.v
        xap = self.xap
        xam = self.xam

        x_4 = np.empty(4, dtype=np.float64)
        v_4 = np.empty(4, dtype=np.float64)
        q_idx = 0
        n_idx = 0
        exp = math.exp

        for k in range(len(u_air_16)):
            f_air = drive_scale * float(u_air_16[k])
            for _ in range(MECH_SUBSTEPS):
                eta = float(noise[n_idx]) if noise is not None else 0.0
                n_idx += 1

                ap1 = (z_eff * (x - xap) - d_e0) * inv_kbt
                am1 = (z_eff * (-x - xam) - d_e0) * inv_kbt
                pp1 = 0.0 if ap1 < -50.0 else (1.0 if ap1 > 50.0 else 1.0 / (1.0 + exp(-ap1)))
                pm1 = 0.0 if am1 < -50.0 else (1.0 if am1 > 50.0 else 1.0 / (1.0 + exp(-am1)))
                f_gs1 = -half_n_kgs * ((x - xap - d_gate * pp1) + (x + xam + d_gate * pm1))
                dxap1 = (k_gs * (x - xap - d_gate * pp1) - f_max * (1.0 - s_fb * pp1)) * inv_la
                dxam1 = (k_gs * (-x - xam - d_gate * pm1) - f_max * (1.0 - s_fb * pm1)) * inv_la

                xr1 = x * inv_xmax
                f_stop1 = k_sp * x * (0.25 * xr1 * xr1) if abs(xr1) > 0.25 else 0.0
                a1 = (f_air + eta - gamma * v - k_sp * x - f_stop1 + f_gs1) * inv_m

                xm = x + half_dt * v
                vm = v + half_dt * a1
                xapm = xap + half_dt * dxap1
                xamm = xam + half_dt * dxam1

                ap2 = (z_eff * (xm - xapm) - d_e0) * inv_kbt
                am2 = (z_eff * (-xm - xamm) - d_e0) * inv_kbt
                pp2 = 0.0 if ap2 < -50.0 else (1.0 if ap2 > 50.0 else 1.0 / (1.0 + exp(-ap2)))
                pm2 = 0.0 if am2 < -50.0 else (1.0 if am2 > 50.0 else 1.0 / (1.0 + exp(-am2)))
                f_gs2 = -half_n_kgs * ((xm - xapm - d_gate * pp2) + (xm + xamm + d_gate * pm2))
                dxap2 = (k_gs * (xm - xapm - d_gate * pp2) - f_max * (1.0 - s_fb * pp2)) * inv_la
                dxam2 = (k_gs * (-xm - xamm - d_gate * pm2) - f_max * (1.0 - s_fb * pm2)) * inv_la

                xr2 = xm * inv_xmax
                f_stop2 = k_sp * xm * (0.25 * xr2 * xr2) if abs(xr2) > 0.25 else 0.0
                a2 = (f_air + eta - gamma * vm - k_sp * xm - f_stop2 + f_gs2) * inv_m

                x += dt * vm
                v += dt * a2
                xap += dt * dxap2
                xam += dt * dxam2

            if (k + 1) % 4 == 0 and q_idx < 4:
                x_4[q_idx] = x
                v_4[q_idx] = v
                q_idx += 1

        self.x = x
        self.v = v
        self.xap = xap
        self.xam = xam
        return x_4, v_4


class HopfStereoAristaPort:
    """Stereo `±45 deg` active Hopf arista + 3D graviceptive/wind `JO-A..F` sensory port (v2.0)."""

    def __init__(
        self,
        *,
        audio_sample_rate_hz: int = INTERNAL_SR_HZ,
        cfg: AuditionConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg if cfg is not None else AuditionConfig(sample_rate_hz=int(audio_sample_rate_hz))
        self.audio_sample_rate_hz = int(self.cfg.sample_rate_hz)
        self.seed = int(seed)

        fs = float(INTERNAL_SR_HZ)
        dt = 1.0 / fs
        rc_dc = 1.0 / (2.0 * math.pi * max(self.cfg.f_dc_hz, 1.0))
        self._alpha_dc = rc_dc / (rc_dc + dt)
        az = 2.0 * fs / (2.0 * math.pi * max(self.cfg.f_stokes_z_hz, 1.0))
        ap = 2.0 * fs / (2.0 * math.pi * max(self.cfg.f_stokes_p_hz, 1.0))
        inv_d0 = 1.0 / (1.0 + ap)
        self._b0 = (1.0 + az) * inv_d0
        self._b1 = (1.0 - az) * inv_d0
        self._a1 = (1.0 - ap) * inv_d0

        # Precompute 3D inclined funiculus hinge unit normals in head frame (+X fwd, +Y left, +Z up)
        psi = math.radians(self.cfg.wind_ant_angle_deg)
        alp = math.radians(self.cfg.funiculus_elev_deg)
        self._hinge_n_l = np.array(
            [math.cos(psi) * math.cos(alp), +math.sin(psi) * math.cos(alp), math.sin(alp)],
            dtype=np.float64,
        )
        self._hinge_n_r = np.array(
            [math.cos(psi) * math.cos(alp), -math.sin(psi) * math.cos(alp), math.sin(alp)],
            dtype=np.float64,
        )
        # Neutral upright 1g gravity baseline projection onto funiculus hinge
        g0_head = np.array([0.0, 0.0, -9.81], dtype=np.float64)
        self._g0_proj = np.array(
            [float(np.dot(g0_head, self._hinge_n_l)), float(np.dot(g0_head, self._hinge_n_r))],
            dtype=np.float64,
        )

        self._arista_l = _SingleHopfAristaState(self.cfg)
        self._arista_r = _SingleHopfAristaState(self.cfg)

        self._engine_cache_id: int | None = None
        self._bindings: dict[str, np.ndarray] = {}
        self._audio_queue: np.ndarray | None = None
        self._audio_cursor_ms: int = 0
        self._pending_wind: np.ndarray | None = None
        self._pending_gravity: np.ndarray | None = None
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed + 202)
        self._xl_prev = 0.0
        self._xr_prev = 0.0
        self._dcl = 0.0
        self._dcr = 0.0
        self._st_xl_prev = 0.0
        self._st_xr_prev = 0.0
        self._st_yl = 0.0
        self._st_yr = 0.0
        self._arista_l.reset()
        self._arista_r.reset()

        # Tonotopic & half-wave push/pull JO-A / JO-B / JO-D filter states [L, R]
        self._a_fast_lp = np.zeros(2, dtype=np.float64)
        self._a_adapt = np.zeros(2, dtype=np.float64)
        self._b_sine_lp = np.zeros(2, dtype=np.float64)
        self._b_pulse_lp = np.zeros(2, dtype=np.float64)
        self._b_adapt = np.zeros(2, dtype=np.float64)
        self._b_env_push = np.zeros(2, dtype=np.float64)
        self._b_env_pull = np.zeros(2, dtype=np.float64)

        # 3D Graviception & wind funiculus deflection states [L, R]
        self._d_mech = np.zeros(2, dtype=np.float64)
        self._d_adapt = np.zeros(2, dtype=np.float64)
        self._eff_trace = 0.0
        self._audio_queue = None
        self._audio_cursor_ms = 0
        self._pending_wind = None
        self._pending_gravity = None

    def _normalize_and_resample_audio(
        self,
        audio: np.ndarray | None,
        target_ms: int,
        sample_rate_hz: int | None = None,
    ) -> np.ndarray:
        """Convert mono/stereo audio chunk to exact `(target_ms * 16, 2)` float64 at 16 kHz."""
        n_target = max(1, int(target_ms)) * SAMPLES_PER_MS
        if audio is None:
            return np.zeros((n_target, 2), dtype=np.float64)

        arr = np.asarray(audio, dtype=np.float64)
        if arr.size == 0:
            return np.zeros((n_target, 2), dtype=np.float64)
        if arr.ndim == 1:
            stereo = np.stack([arr, arr], axis=1)
        elif arr.ndim == 2 and arr.shape[1] == 2:
            stereo = arr
        elif arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] > 2:
            stereo = arr.T
        elif arr.ndim == 2 and arr.shape[1] == 1:
            stereo = np.repeat(arr, 2, axis=1)
        else:
            raise ValueError(f"Expected mono (K,) or stereo (K, 2) audio, got shape {arr.shape}")

        stereo = np.nan_to_num(stereo, nan=0.0, posinf=1.0, neginf=-1.0)
        n_in = stereo.shape[0]
        if n_in == n_target and (sample_rate_hz is None or int(sample_rate_hz) == INTERNAL_SR_HZ):
            return np.ascontiguousarray(stereo, dtype=np.float64)

        if n_in == 1:
            return np.repeat(stereo, n_target, axis=0)
        x_old = np.linspace(0.0, 1.0, n_in, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_target, endpoint=False)
        out_l = np.interp(x_new, x_old, stereo[:, 0])
        out_r = np.interp(x_new, x_old, stereo[:, 1])
        return np.stack([out_l, out_r], axis=1)

    @staticmethod
    def _parse_wind_3d(wind_vec: Sequence[float] | None) -> np.ndarray | None:
        if wind_vec is None:
            return None
        w = np.asarray(wind_vec, dtype=np.float64).reshape(-1)
        if w.size < 2:
            raise ValueError(f"wind_vec must have 2 or 3 elements (wx, wy[, wz]), got {w.shape}")
        out = np.zeros(3, dtype=np.float64)
        out[: min(3, w.size)] = w[: min(3, w.size)]
        return out

    @staticmethod
    def _parse_gravity_3d(gravity_vec: Sequence[float] | None) -> np.ndarray | None:
        if gravity_vec is None:
            return None
        g = np.asarray(gravity_vec, dtype=np.float64).reshape(-1)
        if g.size != 3:
            raise ValueError(f"gravity_vec must have 3 elements (gx, gy, gz) in m/s^2, got {g.shape}")
        return g.copy()

    def set_step_input(
        self,
        *,
        audio: np.ndarray | None = None,
        wind_vec: Sequence[float] | None = None,
        gravity_vec: Sequence[float] | None = None,
        step_ms: int = 5,
        sample_rate_hz: int | None = None,
    ) -> None:
        """Buffer an outer-step (`step_ms`) audio chunk, 2D/3D wind vector, and optional 3D gravity vector."""
        sr = self.audio_sample_rate_hz if sample_rate_hz is None else int(sample_rate_hz)
        if audio is not None:
            self._audio_queue = self._normalize_and_resample_audio(audio, target_ms=step_ms, sample_rate_hz=sr)
            self._audio_cursor_ms = 0
        else:
            self._audio_queue = None
            self._audio_cursor_ms = 0
        self._pending_wind = self._parse_wind_3d(wind_vec)
        self._pending_gravity = self._parse_gravity_3d(gravity_vec)

    def _ensure_engine_bindings(self, engine: Any) -> None:
        eid = id(engine)
        if self._engine_cache_id == eid:
            return
        self._engine_cache_id = eid

        def _split_lr(query: str) -> tuple[np.ndarray, np.ndarray]:
            l_idx = np.asarray(engine.resolve_indices(query, side="left"), dtype=np.int64)
            r_idx = np.asarray(engine.resolve_indices(query, side="right"), dtype=np.int64)
            if len(l_idx) == 0 and len(r_idx) == 0:
                all_idx = np.asarray(engine.resolve_indices(query), dtype=np.int64)
                mid = len(all_idx) // 2
                l_idx, r_idx = all_idx[:mid], all_idx[mid:]
            return l_idx, r_idx

        def _split_halfwave_tonotopic(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if len(arr) <= 1:
                return arr, arr
            return arr[0::2], arr[1::2]

        jo_a_l, jo_a_r = _split_lr("JO-A")
        jo_b_l, jo_b_r = _split_lr("JO-B")
        jo_c_l, jo_c_r = _split_lr("JO-C")
        jo_d_l, jo_d_r = _split_lr("JO-D")
        jo_e_l, jo_e_r = _split_lr("JO-E")
        jo_f_l, jo_f_r = _split_lr("JO-F")

        if (len(jo_c_l) + len(jo_c_r) + len(jo_e_l) + len(jo_e_r)) == 0:
            ce_l, ce_r = _split_lr("JO-CE")
            jo_c_l, jo_e_l = ce_l[0::2], ce_l[1::2]
            jo_c_r, jo_e_r = ce_r[0::2], ce_r[1::2]

        # Partition JO-B into sine-preferring low-band (`JO-B1/B2`) vs pulse-preferring mid-band (`JO-B3/B4`)
        # and opponent half-wave push (+) vs pull (-) subgroups!
        jo_a_push_l, jo_a_pull_l = _split_halfwave_tonotopic(jo_a_l)
        jo_a_push_r, jo_a_pull_r = _split_halfwave_tonotopic(jo_a_r)

        jo_b_sine_l, jo_b_pulse_l = _split_halfwave_tonotopic(jo_b_l)
        jo_b_sine_r, jo_b_pulse_r = _split_halfwave_tonotopic(jo_b_r)
        jo_b_spush_l, jo_b_spull_l = _split_halfwave_tonotopic(jo_b_sine_l)
        jo_b_spush_r, jo_b_spull_r = _split_halfwave_tonotopic(jo_b_sine_r)
        jo_b_ppush_l, jo_b_ppull_l = _split_halfwave_tonotopic(jo_b_pulse_l)
        jo_b_ppush_r, jo_b_ppull_r = _split_halfwave_tonotopic(jo_b_pulse_r)

        # Partition JO-C & JO-E into purely tonic graviceptive vs phasic-adapting wind subgroups (Patella 2018)
        jo_c_tonic_l, jo_c_adapt_l = _split_halfwave_tonotopic(jo_c_l)
        jo_c_tonic_r, jo_c_adapt_r = _split_halfwave_tonotopic(jo_c_r)
        jo_e_tonic_l, jo_e_adapt_l = _split_halfwave_tonotopic(jo_e_l)
        jo_e_tonic_r, jo_e_adapt_r = _split_halfwave_tonotopic(jo_e_r)

        # JO central efferent feedback neurons (`GNG656` / `cb_efferent`)
        jo_eff = np.asarray(engine.resolve_indices("GNG656"), dtype=np.int64)

        self._bindings = {
            "jo_a_l": jo_a_l, "jo_a_r": jo_a_r,
            "jo_a_push_l": jo_a_push_l, "jo_a_pull_l": jo_a_pull_l,
            "jo_a_push_r": jo_a_push_r, "jo_a_pull_r": jo_a_pull_r,
            "jo_b_l": jo_b_l, "jo_b_r": jo_b_r,
            "jo_b_spush_l": jo_b_spush_l, "jo_b_spull_l": jo_b_spull_l,
            "jo_b_spush_r": jo_b_spush_r, "jo_b_spull_r": jo_b_spull_r,
            "jo_b_ppush_l": jo_b_ppush_l, "jo_b_ppull_l": jo_b_ppull_l,
            "jo_b_ppush_r": jo_b_ppush_r, "jo_b_ppull_r": jo_b_ppull_r,
            "jo_c_tonic_l": jo_c_tonic_l, "jo_c_adapt_l": jo_c_adapt_l,
            "jo_c_tonic_r": jo_c_tonic_r, "jo_c_adapt_r": jo_c_adapt_r,
            "jo_e_tonic_l": jo_e_tonic_l, "jo_e_adapt_l": jo_e_adapt_l,
            "jo_e_tonic_r": jo_e_tonic_r, "jo_e_adapt_r": jo_e_adapt_r,
            "jo_d_l": jo_d_l, "jo_d_r": jo_d_r,
            "jo_f_l": jo_f_l, "jo_f_r": jo_f_r,
            "jo_eff": jo_eff,
        }

    def _stokes_filter_1ms(self, pcm_16_2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Causal DC-blocker + Stokes viscous high-shelf without opposite-phase lateral cancellation."""
        n = len(pcm_16_2)
        u_l = np.empty(n, dtype=np.float64)
        u_r = np.empty(n, dtype=np.float64)
        alpha = self._alpha_dc
        b0, b1, a1 = self._b0, self._b1, self._a1
        xtalk = self.cfg.stereo_cross_talk

        xl_p, xr_p = self._xl_prev, self._xr_prev
        dcl, dcr = self._dcl, self._dcr
        sxl, sxr = self._st_xl_prev, self._st_xr_prev
        syl, syr = self._st_yl, self._st_yr

        for k in range(n):
            xl = float(pcm_16_2[k, 0])
            xr = float(pcm_16_2[k, 1])
            dcl = alpha * (dcl + xl - xl_p)
            dcr = alpha * (dcr + xr - xr_p)
            xl_p, xr_p = xl, xr
            syl = b0 * dcl + b1 * sxl - a1 * syl
            syr = b0 * dcr + b1 * sxr - a1 * syr
            sxl, sxr = dcl, dcr
            # Only in-phase common-mode airflow couples weakly across the head boundary layer
            cm = 0.5 * (syl + syr)
            u_l[k] = (1.0 - xtalk) * syl + xtalk * cm
            u_r[k] = (1.0 - xtalk) * syr + xtalk * cm

        self._xl_prev, self._xr_prev = xl_p, xr_p
        self._dcl, self._dcr = dcl, dcr
        self._st_xl_prev, self._st_xr_prev = sxl, sxr
        self._st_yl, self._st_yr = syl, syr
        return u_l, u_r

    def _nompc_naniav_g(
        self,
        drive: float,
        x_half: float,
        sigma: float,
        g_max: float,
    ) -> float:
        """Series distal NOMPC Boltzmann -> proximal Nan/Iav Hill (n=1.5) mechanotransduction."""
        z0 = -x_half / sigma
        p0 = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z0))))
        z = (drive - x_half) / sigma
        p_nompc = 0.0 if z < -50.0 else (1.0 if z > 50.0 else 1.0 / (1.0 + math.exp(-z)))

        k_pow = self.cfg.k_half_nan * math.sqrt(self.cfg.k_half_nan)
        p0_pow = p0 * math.sqrt(max(p0, 0.0))
        p0_nan = p0_pow / (p0_pow + k_pow) if p0_pow > 0.0 else 0.0
        p_pow = p_nompc * math.sqrt(max(p_nompc, 0.0))
        p_nan = p_pow / (p_pow + k_pow) if p_pow > 0.0 else 0.0
        dp = max(0.0, p_nan - p0_nan)
        return g_max * dp

    def step_1ms(
        self,
        engine: Any,
        *,
        audio: np.ndarray | None = None,
        wind_vec: Sequence[float] | None = None,
        gravity_vec: Sequence[float] | None = None,
        body_pose: Mapping[str, Any] | None = None,
        antennal_contact: Sequence[float] | float | None = None,
        body_temp_c: float | None = None,
        oa_gain: float | None = None,
        serotonin_level: float | None = None,
        wing_flight_drive: float = 0.0,
        sensory_gate: float = 1.0,
        sample_rate_hz: int | None = None,
    ) -> dict[str, Any]:
        """Advance active Hopf aristae, 3D graviception/wind `JO-C/E`, and `JO-A/B/D/F` by `1 ms`."""
        self._ensure_engine_bindings(engine)
        c = self.cfg
        b = self._bindings
        sg = max(0.15, min(1.0, float(sensory_gate)))

        # Ectotherm Q10 + 5-HT / OA / GNG656+flight efferent tuning of Hopf bifurcation distance (Andrés 2016; Su 2018; Loh 2023)
        t_c = float(body_temp_c) if body_temp_c is not None else float(getattr(engine, "body_temp_c", c.temp_ref_c))
        q10_scale = float(c.hopf_q10 ** ((t_c - c.temp_ref_c) / 10.0))
        k_h = 0.35
        if oa_gain is not None:
            m_oa = max(0.0, min(1.5, (float(oa_gain) - 1.0) / 0.35))
        else:
            c_oa = (
                (float(engine.c_oa_vuma1.item()) if hasattr(engine, "c_oa_vuma1") else 0.0)
                + (float(engine.c_oa_optic.item()) if hasattr(engine, "c_oa_optic") else 0.0)
            )
            m_oa = c_oa / (k_h + c_oa) if c_oa > 0.0 else 0.0

        if serotonin_level is not None:
            c_5ht = max(0.0, float(serotonin_level))
        else:
            c_5ht = float(engine.c_5ht_al.item()) if hasattr(engine, "c_5ht_al") else 0.0
        m_5ht = c_5ht / (k_h + c_5ht) if c_5ht > 0.0 else 0.0

        eff_sp = 0.0
        if len(b["jo_eff"]) > 0 and hasattr(engine, "last_spikes"):
            eff_sp = float(engine.last_spikes[b["jo_eff"]].mean().item())
        w_flight = max(0.0, min(1.0, float(wing_flight_drive)))
        if body_pose and "flight_power_uW" in body_pose:
            w_flight = max(w_flight, min(1.0, float(body_pose["flight_power_uW"]) / 15.0))
        eff_tgt = max(0.0, min(1.2, 12.0 * eff_sp + 0.65 * w_flight))
        self._eff_trace += (-math.expm1(-1.0 / 220.0)) * (eff_tgt - self._eff_trace)

        s_fb_eff = max(0.35, min(0.98, c.s_fb * (1.0 + 0.14 * m_oa + 0.22 * m_5ht - 0.56 * self._eff_trace)))
        motor_gain = max(0.55, min(1.45, 1.0 + 0.18 * m_5ht + 0.12 * m_oa - 0.46 * self._eff_trace))
        damping_scale = max(0.75, 1.0 - 0.08 * m_5ht + 0.78 * self._eff_trace)
        # Compensate linearized gating-spring adaptation restoring shift so 5-HT/OA increases active Hopf Q at ~200 Hz without detuning!
        alpha_0 = c.g_slope_target * c.f_max_ratio * c.s_fb - (c.g_slope_target - 1.0)
        alpha_eff = c.g_slope_target * (c.f_max_ratio * motor_gain) * s_fb_eff - (c.g_slope_target - 1.0)
        stiff_scale = max(0.58, min(1.35, 1.0 + 0.03 * m_oa - 0.42 * (alpha_eff - alpha_0)))

        # Select 1 ms audio slice (16 samples at 16 kHz)
        if audio is not None:
            pcm_1ms = self._normalize_and_resample_audio(audio, target_ms=1, sample_rate_hz=sample_rate_hz)
        elif self._audio_queue is not None and (self._audio_cursor_ms + 1) * SAMPLES_PER_MS <= len(self._audio_queue):
            s0 = self._audio_cursor_ms * SAMPLES_PER_MS
            pcm_1ms = self._audio_queue[s0 : s0 + SAMPLES_PER_MS]
            self._audio_cursor_ms += 1
        else:
            pcm_1ms = np.zeros((SAMPLES_PER_MS, 2), dtype=np.float64)

        # 1. Stokes viscous aeroacoustic filter
        u_l, u_r = self._stokes_filter_1ms(pcm_1ms)

        # 2. 3-ODE Nadrowski-Albert-Göpfert active Hopf oscillator (Left & Right aristae)
        x_l_4, v_l_4 = self._arista_l.step_chunk_1ms(
            u_l, self._rng, q10_scale=q10_scale, motor_gain=motor_gain, stiff_scale=stiff_scale, s_fb_eff=s_fb_eff, damping_scale=damping_scale
        )
        x_r_4, v_r_4 = self._arista_r.step_chunk_1ms(
            u_r, self._rng, q10_scale=q10_scale, motor_gain=motor_gain, stiff_scale=stiff_scale, s_fb_eff=s_fb_eff, damping_scale=damping_scale
        )

        # 3. Half-wave opponent push (+) vs pull (-) & tonotopic JO-A / JO-B / JO-D mechanotransduction
        dt_q = 0.25
        q_ad_a = math.exp(-dt_q / 2.8)
        q_sine_b = math.exp(-dt_q / 1.45)   # ~110-180 Hz courtship sine song band
        q_pulse_b = math.exp(-dt_q / 0.65)  # ~180-350 Hz courtship pulse song band
        q_ad_b = math.exp(-dt_q / 22.0)
        q_env_b = math.exp(-dt_q / 10.0)
        inv_w = 1.0 / c.omega_ref_rad_s

        ga_push = np.zeros(2, dtype=np.float64)
        ga_pull = np.zeros(2, dtype=np.float64)
        gb_spush = np.zeros(2, dtype=np.float64)
        gb_spull = np.zeros(2, dtype=np.float64)
        gb_ppush = np.zeros(2, dtype=np.float64)
        gb_ppull = np.zeros(2, dtype=np.float64)
        gd_vib = np.zeros(2, dtype=np.float64)

        x_lr_4 = (x_l_4, x_r_4)
        v_lr_4 = (v_l_4, v_r_4)
        for q in range(4):
            for s_i in range(2):
                xs = float(x_lr_4[s_i][q])
                vs = float(v_lr_4[s_i][q])

                # JO-A: half-wave push (+x) vs pull (-x) high-frequency phase-locked transients
                self._a_adapt[s_i] = q_ad_a * self._a_adapt[s_i] + (1.0 - q_ad_a) * xs
                sig_a = 0.30 * (xs - self._a_adapt[s_i]) + 0.95 * vs * inv_w
                ga_push[s_i] += self._nompc_naniav_g(max(0.0, sig_a), c.x_half_a_m, c.sigma_a_m, c.g_exc_jo_a_max_ns)
                ga_pull[s_i] += self._nompc_naniav_g(max(0.0, -sig_a), c.x_half_a_m, c.sigma_a_m, c.g_exc_jo_a_max_ns)

                # JO-B: tonotopic sine-band (`JO-B1/2`) vs pulse-band (`JO-B3/4`) half-wave push/pull
                self._b_sine_lp[s_i] = q_sine_b * self._b_sine_lp[s_i] + (1.0 - q_sine_b) * xs
                self._b_pulse_lp[s_i] = q_pulse_b * self._b_pulse_lp[s_i] + (1.0 - q_pulse_b) * xs
                self._b_adapt[s_i] = q_ad_b * self._b_adapt[s_i] + (1.0 - q_ad_b) * self._b_sine_lp[s_i]

                sig_sine = self._b_sine_lp[s_i] - 0.65 * self._b_adapt[s_i]
                sig_pulse = (self._b_pulse_lp[s_i] - 0.55 * self._b_sine_lp[s_i]) * 1.35 + 0.35 * vs * inv_w

                self._b_env_push[s_i] = q_env_b * self._b_env_push[s_i] + (1.0 - q_env_b) * max(
                    0.0, sig_sine, self._b_env_push[s_i] * 0.94
                )
                self._b_env_pull[s_i] = q_env_b * self._b_env_pull[s_i] + (1.0 - q_env_b) * max(
                    0.0, -sig_sine, self._b_env_pull[s_i] * 0.94
                )

                gb_spush[s_i] += self._nompc_naniav_g(
                    max(0.0, sig_sine, self._b_env_push[s_i]), c.x_half_b_m, c.sigma_b_m, c.g_exc_jo_b_max_ns
                )
                gb_spull[s_i] += self._nompc_naniav_g(
                    max(0.0, -sig_sine, self._b_env_pull[s_i]), c.x_half_b_m, c.sigma_b_m, c.g_exc_jo_b_max_ns
                )
                gb_ppush[s_i] += self._nompc_naniav_g(
                    max(0.0, sig_pulse), c.x_half_b_m, c.sigma_b_m, c.g_exc_jo_b_max_ns
                )
                gb_ppull[s_i] += self._nompc_naniav_g(
                    max(0.0, -sig_pulse), c.x_half_b_m, c.sigma_b_m, c.g_exc_jo_b_max_ns
                )
                gd_vib[s_i] += self._nompc_naniav_g(
                    abs(sig_sine), c.x_half_b_m, c.sigma_b_m, 0.55 * c.g_exc_jo_d_max_ns
                )

        ga_push *= 0.25
        ga_pull *= 0.25
        gb_spush *= 0.25
        gb_spull *= 0.25
        gb_ppush *= 0.25
        gb_ppull *= 0.25
        gd_vib *= 0.25

        for key_idx, val_g in (
            ("jo_a_push_l", ga_push[0]), ("jo_a_pull_l", ga_pull[0]),
            ("jo_a_push_r", ga_push[1]), ("jo_a_pull_r", ga_pull[1]),
            ("jo_b_spush_l", gb_spush[0]), ("jo_b_spull_l", gb_spull[0]),
            ("jo_b_spush_r", gb_spush[1]), ("jo_b_spull_r", gb_spull[1]),
            ("jo_b_ppush_l", gb_ppush[0]), ("jo_b_ppull_l", gb_ppull[0]),
            ("jo_b_ppush_r", gb_ppush[1]), ("jo_b_ppull_r", gb_ppull[1]),
        ):
            if len(b[key_idx]) > 0 and val_g > 1e-5:
                engine.add_external_conductance(b[key_idx], g_exc_nS=float(val_g * sg))

        # 4. 3D `1g` Graviception + Closed-Loop Self-Motion Wind Deflection onto JO-C/E/D/F
        w_world = self._parse_wind_3d(wind_vec) if wind_vec is not None else (
            self._pending_wind if self._pending_wind is not None else np.zeros(3, dtype=np.float64)
        )
        g_world = self._parse_gravity_3d(gravity_vec) if gravity_vec is not None else (
            self._pending_gravity if self._pending_gravity is not None else np.array([0.0, 0.0, -9.81], dtype=np.float64)
        )

        r_head = np.eye(3, dtype=np.float64)
        v_head_mps = np.zeros(3, dtype=np.float64)
        if body_pose:
            if "thorax_quat" in body_pose:
                r_head = _quat_to_rotmat(body_pose["thorax_quat"])
            elif "quat" in body_pose:
                r_head = _quat_to_rotmat(body_pose["quat"])
            if "head_angles_rad" in body_pose:
                ha = np.asarray(body_pose["head_angles_rad"], dtype=np.float64).reshape(-1)
                if ha.size >= 3:
                    r_head = r_head @ _euler_ypr_to_rotmat(float(ha[0]), float(ha[1]), float(ha[2]))
            if "linvel_mm_s" in body_pose:
                lv = np.asarray(body_pose["linvel_mm_s"], dtype=np.float64).reshape(-1)
                if lv.size >= 3:
                    v_head_mps = 1e-3 * lv[:3]

        # Transform relative airflow & 1g gravity vector into the 3D head coordinate frame
        u_rel_head = r_head.T @ (w_world - v_head_mps)
        g_head = r_head.T @ g_world

        u_proj = np.array(
            [float(np.dot(u_rel_head, self._hinge_n_l)), float(np.dot(u_rel_head, self._hinge_n_r))],
            dtype=np.float64,
        )
        g_proj = np.array(
            [float(np.dot(g_head, self._hinge_n_l)), float(np.dot(g_head, self._hinge_n_r))],
            dtype=np.float64,
        )

        # Signed aerodynamic drag + 3D gravitational tilt torque relative to upright neutral pose
        d_aero = c.wind_aero_coeff * u_proj * (0.65 + 0.35 * np.abs(u_proj))
        d_grav = c.gravity_torque_coeff * (g_proj - self._g0_proj)
        d_raw = d_aero + d_grav

        self._d_mech += (-math.expm1(-1.0 / c.wind_tau_mech_ms)) * (d_raw - self._d_mech)
        self._d_adapt += (-math.expm1(-1.0 / c.wind_tau_adapt_ms)) * (self._d_mech - self._d_adapt)

        d_tonic = self._d_mech
        d_phasic = self._d_mech - 0.80 * self._d_adapt

        # Pure excitatory cation conductance around resting baseline (zero artificial Cl- g_inh!)
        def _ce_g(d_signed: np.ndarray) -> np.ndarray:
            pos = c.g_exc_jo_ce_max_ns * np.tanh(np.maximum(0.0, d_signed) / c.wind_d_half)
            supp = c.jo_ce_tonic_base_ns * np.exp(-np.maximum(0.0, -d_signed) / (0.6 * c.wind_d_half))
            return np.where(d_signed >= 0.0, c.jo_ce_tonic_base_ns + pos, supp)

        ge_e_ton = _ce_g(d_tonic)
        ge_e_adp = _ce_g(d_phasic)
        ge_c_ton = _ce_g(-d_tonic)
        ge_c_adp = _ce_g(-d_phasic)

        for key_idx, val_g in (
            ("jo_e_tonic_l", ge_e_ton[0]), ("jo_e_adapt_l", ge_e_adp[0]),
            ("jo_e_tonic_r", ge_e_ton[1]), ("jo_e_adapt_r", ge_e_adp[1]),
            ("jo_c_tonic_l", ge_c_ton[0]), ("jo_c_adapt_l", ge_c_adp[0]),
            ("jo_c_tonic_r", ge_c_ton[1]), ("jo_c_adapt_r", ge_c_adp[1]),
        ):
            if len(b[key_idx]) > 0 and val_g > 1e-5:
                engine.add_external_conductance(b[key_idx], g_exc_nS=float(val_g * sg))

        # 5. JO-D (vibration + posterior deflection) & JO-F (antennal grooming / dust / large deflection)
        gd_tot = gd_vib + 0.45 * c.g_exc_jo_d_max_ns * np.tanh(np.maximum(0.0, d_tonic) / c.wind_d_half)
        if len(b["jo_d_l"]) > 0 and gd_tot[0] > 1e-5:
            engine.add_external_conductance(b["jo_d_l"], g_exc_nS=float(gd_tot[0]))
        if len(b["jo_d_r"]) > 0 and gd_tot[1] > 1e-5:
            engine.add_external_conductance(b["jo_d_r"], g_exc_nS=float(gd_tot[1]))

        if antennal_contact is not None:
            ac = np.asarray(antennal_contact, dtype=np.float64).reshape(-1)
            ac_lr = np.array([ac[0], ac[0] if ac.size == 1 else ac[1]], dtype=np.float64)
            ac_lr = np.clip(ac_lr, 0.0, 1.0)
        else:
            ac_lr = np.zeros(2, dtype=np.float64)
        over_def = np.maximum(0.0, np.abs(d_tonic) - c.jo_f_deflection_thresh)
        gf_lr = np.clip(c.g_exc_jo_f_max_ns * (ac_lr + np.tanh(over_def / 0.25)), 0.0, c.g_exc_jo_f_max_ns)
        if len(b["jo_f_l"]) > 0 and gf_lr[0] > 1e-5:
            engine.add_external_conductance(b["jo_f_l"], g_exc_nS=float(gf_lr[0]))
        if len(b["jo_f_r"]) > 0 and gf_lr[1] > 1e-5:
            engine.add_external_conductance(b["jo_f_r"], g_exc_nS=float(gf_lr[1]))

        g_jo_a_lr = (0.5 * float(ga_push[0] + ga_pull[0]), 0.5 * float(ga_push[1] + ga_pull[1]))
        g_jo_b_lr = (
            0.25 * float(gb_spush[0] + gb_spull[0] + gb_ppush[0] + gb_ppull[0]),
            0.25 * float(gb_spush[1] + gb_spull[1] + gb_ppush[1] + gb_ppull[1]),
        )
        ge_e_mean = (0.5 * float(ge_e_ton[0] + ge_e_adp[0]), 0.5 * float(ge_e_ton[1] + ge_e_adp[1]))
        ge_c_mean = (0.5 * float(ge_c_ton[0] + ge_c_adp[0]), 0.5 * float(ge_c_ton[1] + ge_c_adp[1]))

        return {
            "arista_l_nm": float(self._arista_l.x * 1e9),
            "arista_r_nm": float(self._arista_r.x * 1e9),
            "g_exc_jo_a_lr_nS": g_jo_a_lr,
            "g_exc_jo_b_lr_nS": g_jo_b_lr,
            "g_exc_jo_b_sine_lr_nS": (0.5 * float(gb_spush[0] + gb_spull[0]), 0.5 * float(gb_spush[1] + gb_spull[1])),
            "g_exc_jo_b_pulse_lr_nS": (0.5 * float(gb_ppush[0] + gb_ppull[0]), 0.5 * float(gb_ppush[1] + gb_ppull[1])),
            "g_exc_jo_e_lr_nS": ge_e_mean,
            "g_exc_jo_c_lr_nS": ge_c_mean,
            "g_exc_jo_d_lr_nS": (float(gd_tot[0]), float(gd_tot[1])),
            "g_exc_jo_f_lr_nS": (float(gf_lr[0]), float(gf_lr[1])),
            "wind_d_eff_lr": (float(d_tonic[0]), float(d_tonic[1])),
            "grav_deflection_lr": (float(d_grav[0]), float(d_grav[1])),
            "hopf_s_fb": float(s_fb_eff),
            "hopf_efferent_trace": float(self._eff_trace),
        }
