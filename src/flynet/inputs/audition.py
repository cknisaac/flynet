"""Biophysical stereo Hopf hair-bundle arista & antennal airflow port for FlyNet.

Implements `HopfStereoAristaPort`:
  - Accepts mono `(K,)` or stereo `(K, 2)` float32 audio chunks at `audio_sample_rate_hz`
    (default `16,000 Hz`, automatically resampled to exact internal `16,000 Hz` sample
    rate for any chunk length / `step_ms`).
  - Converts sound pressure/velocity through a strictly causal DC-blocker (`15 Hz`) and
    Stokes viscous boundary-layer 1-pole high-shelf filter (`f_z = 350 Hz, f_p = 1200 Hz`)
    onto bilateral `±45 deg` left/right antennal aristae (Göpfert & Robert 2001; Morley 2012).
  - Integrates the coupled 3-ODE **Nadrowski-Albert-Göpfert (2008) active Hopf hair-bundle
    oscillator** (`~18 dB` compressive nonlinearity, `~150-250 Hz` courtship pulse tuning
    plus broadband transient onset) continuously at `32 kHz` (`dt = 31.25 us` RK2).
  - Transduces bilateral arista displacement & velocity through series `NOMPC -> Nan/Iav`
    mechanotransduction onto MaleCNS `"JO-A"` (fast phase-locked transient) and `"JO-B"`
    (sustained pulse/sine courtship envelope) cholinergic afferents.
  - Also encodes `wind_vec = (wx, wy)` continuous airflow deflection across the bilateral
    `±55 deg` antennae onto opponent push-pull `"JO-CE"` (`"JO-C"` / `"JO-E"`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

# Thermal energy at 298 K (25 C)
K_B_T_J: float = 4.11e-21
INTERNAL_SR_HZ: int = 16000
SAMPLES_PER_MS: int = 16
MECH_SUBSTEPS: int = 2  # 32 kHz (dt = 31.25 us) RK2 mechanical integration


def project_point_source_stereo(mono_pcm: np.ndarray, azimuth_deg: float) -> np.ndarray:
    """Project a mono acoustic source at `azimuth_deg` onto bilateral `±45 deg` aristae.

    `azimuth_deg = +45 deg` aligns maximally with Left arista; `-45 deg` with Right arista.
    """
    m = np.asarray(mono_pcm, dtype=np.float32)
    if m.ndim != 1:
        raise ValueError(f"Expected 1D mono_pcm, got shape {m.shape}")
    phi = math.radians(float(azimuth_deg))
    g_l = math.cos(phi - math.radians(45.0))
    g_r = math.cos(phi + math.radians(45.0))
    return np.stack([g_l * m, g_r * m], axis=1).astype(np.float32)


@dataclass
class AuditionConfig:
    """Biophysical parameters for `HopfStereoAristaPort` (Nadrowski 2008; Morley 2012)."""

    sample_rate_hz: int = INTERNAL_SR_HZ
    f_dc_hz: float = 15.0
    f_stokes_z_hz: float = 350.0
    f_stokes_p_hz: float = 1200.0
    stereo_cross_talk: float = 0.25

    # Active Hopf hair-bundle mechanics (Nadrowski, Albert & Göpfert 2008)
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

    # Series NOMPC -> Nan/Iav mechanotransduction onto JO-A and JO-B (in nS)
    x_half_a_m: float = 180.0e-9
    sigma_a_m: float = 60.0e-9
    x_half_b_m: float = 175.0e-9
    sigma_b_m: float = 62.0e-9
    k_half_nan: float = 0.28
    omega_ref_rad_s: float = 2.0 * math.pi * 320.0
    g_exc_jo_a_max_ns: float = 10.5
    g_exc_jo_b_max_ns: float = 8.5

    # Wind / airflow push-pull JO-C / JO-E parameters (Suver 2019; Yorozu 2009)
    wind_ant_angle_deg: float = 55.0
    wind_tau_mech_ms: float = 15.0
    wind_tau_adapt_ms: float = 1500.0
    wind_d_half: float = 0.22
    g_exc_jo_ce_max_ns: float = 8.5
    g_inh_jo_ce_max_ns: float = 3.5


class _SingleHopfAristaState:
    """Persistent continuous-time state for one antennal arista Hopf oscillator."""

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
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate 16 samples at 16 kHz (32 RK2 substeps at 32 kHz); return 4x0.25ms `(x_4, v_4)`."""
        c = self.cfg
        dt = 1.0 / float(INTERNAL_SR_HZ * MECH_SUBSTEPS)
        half_dt = 0.5 * dt
        inv_m = 1.0 / c.m_kg
        inv_kbt = 1.0 / K_B_T_J
        gamma = c.gamma_ns_m
        k_sp = c.k_sp_n_m
        k_gs = c.k_gs_n_m
        d_gate = self.d_gate
        z_eff = self.z_eff
        d_e0 = self.d_e0
        inv_la = self.inv_la
        f_max = self.f_max
        s_fb = c.s_fb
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

                # RK2 stage 1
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

                # RK2 stage 2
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
    """Stereo `±45 deg` Stokes + active Hopf arista + `JO-A/B` & wind `JO-CE` input port."""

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

        # Precompute exact Tustin bilinear filter coefficients at internal 16 kHz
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

        self._arista_l = _SingleHopfAristaState(self.cfg)
        self._arista_r = _SingleHopfAristaState(self.cfg)

        self._engine_cache_id: int | None = None
        self._bindings: dict[str, np.ndarray] = {}
        self._audio_queue: np.ndarray | None = None
        self._audio_cursor_ms: int = 0
        self._pending_wind: np.ndarray | None = None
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

        # JO-A & JO-B mechanotransduction filter states [L, R]
        self._a_adapt_l = 0.0
        self._a_adapt_r = 0.0
        self._b_lp_l = 0.0
        self._b_lp_r = 0.0
        self._b_adapt_l = 0.0
        self._b_adapt_r = 0.0
        self._b_env_l = 0.0
        self._b_env_r = 0.0

        # Wind / funiculus push-pull states [L, R]
        self._d_mech = np.zeros(2, dtype=np.float64)
        self._d_adapt = np.zeros(2, dtype=np.float64)
        self._audio_queue = None
        self._audio_cursor_ms = 0
        self._pending_wind = None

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

        # Auto-resample cleanly to exact `n_target` samples for this `target_ms` window
        if n_in == 1:
            return np.repeat(stereo, n_target, axis=0)
        x_old = np.linspace(0.0, 1.0, n_in, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_target, endpoint=False)
        out_l = np.interp(x_new, x_old, stereo[:, 0])
        out_r = np.interp(x_new, x_old, stereo[:, 1])
        return np.stack([out_l, out_r], axis=1)

    def set_step_input(
        self,
        *,
        audio: np.ndarray | None = None,
        wind_vec: Sequence[float] | None = None,
        step_ms: int = 5,
        sample_rate_hz: int | None = None,
    ) -> None:
        """Buffer an outer-step (`step_ms`) audio chunk & wind vector for subsequent `step_1ms` ticks."""
        sr = self.audio_sample_rate_hz if sample_rate_hz is None else int(sample_rate_hz)
        if audio is not None:
            self._audio_queue = self._normalize_and_resample_audio(audio, target_ms=step_ms, sample_rate_hz=sr)
            self._audio_cursor_ms = 0
        else:
            self._audio_queue = None
            self._audio_cursor_ms = 0
        if wind_vec is not None:
            w = np.asarray(wind_vec, dtype=np.float64).reshape(-1)
            if w.size < 2:
                raise ValueError(f"wind_vec must have 2 elements (wx, wy), got {w.shape}")
            self._pending_wind = w[:2].copy()
        else:
            self._pending_wind = None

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

        jo_a_l, jo_a_r = _split_lr("JO-A")
        jo_b_l, jo_b_r = _split_lr("JO-B")
        jo_c_l, jo_c_r = _split_lr("JO-C")
        jo_e_l, jo_e_r = _split_lr("JO-E")

        # Fallback to combined "JO-CE" query if engine exposes JO-CE as a single group
        if (len(jo_c_l) + len(jo_c_r) + len(jo_e_l) + len(jo_e_r)) == 0:
            ce_l, ce_r = _split_lr("JO-CE")
            jo_c_l, jo_e_l = ce_l[0::2], ce_l[1::2]
            jo_c_r, jo_e_r = ce_r[0::2], ce_r[1::2]

        self._bindings = {
            "jo_a_l": jo_a_l, "jo_a_r": jo_a_r,
            "jo_b_l": jo_b_l, "jo_b_r": jo_b_r,
            "jo_c_l": jo_c_l, "jo_c_r": jo_c_r,
            "jo_e_l": jo_e_l, "jo_e_r": jo_e_r,
        }

    def _stokes_filter_1ms(self, pcm_16_2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Causal DC-blocker + Stokes viscous high-shelf + ±45 deg bilateral projection."""
        n = len(pcm_16_2)
        u_l = np.empty(n, dtype=np.float64)
        u_r = np.empty(n, dtype=np.float64)
        alpha = self._alpha_dc
        b0, b1, a1 = self._b0, self._b1, self._a1
        xtalk = self.cfg.stereo_cross_talk
        inv_mix = 1.0 / (1.0 + xtalk)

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
            u_l[k] = (syl + xtalk * syr) * inv_mix
            u_r[k] = (syr + xtalk * syl) * inv_mix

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
        sample_rate_hz: int | None = None,
    ) -> dict[str, Any]:
        """Advance auditory Hopf aristae and airflow `JO-CE` sensors by `1 ms`."""
        self._ensure_engine_bindings(engine)
        c = self.cfg

        # Select 1 ms audio slice (16 samples at 16 kHz)
        if audio is not None:
            pcm_1ms = self._normalize_and_resample_audio(audio, target_ms=1, sample_rate_hz=sample_rate_hz)
        elif self._audio_queue is not None and (self._audio_cursor_ms + 1) * SAMPLES_PER_MS <= len(self._audio_queue):
            s0 = self._audio_cursor_ms * SAMPLES_PER_MS
            pcm_1ms = self._audio_queue[s0 : s0 + SAMPLES_PER_MS]
            self._audio_cursor_ms += 1
        else:
            pcm_1ms = np.zeros((SAMPLES_PER_MS, 2), dtype=np.float64)

        # 1. Stokes viscous aeroacoustic filter + ±45 deg projection
        u_l, u_r = self._stokes_filter_1ms(pcm_1ms)

        # 2. 3-ODE Nadrowski-Albert-Göpfert active Hopf oscillator (Left & Right aristae)
        x_l_4, v_l_4 = self._arista_l.step_chunk_1ms(u_l, self._rng)
        x_r_4, v_r_4 = self._arista_r.step_chunk_1ms(u_r, self._rng)

        # 3. Series NOMPC -> Nan/Iav mechanotransduction (0.25 ms substeps -> 1 ms conductances)
        dt_q = 0.25
        q_ad_a = math.exp(-dt_q / 3.5)
        q_lp_b = math.exp(-dt_q / 1.1)
        q_ad_b = math.exp(-dt_q / 22.0)
        q_env_b = math.exp(-dt_q / 12.0)
        inv_w = 1.0 / c.omega_ref_rad_s

        ga_l_acc = 0.0
        ga_r_acc = 0.0
        gb_l_acc = 0.0
        gb_r_acc = 0.0

        for q in range(4):
            xl, vl = float(x_l_4[q]), float(v_l_4[q])
            xr, vr = float(x_r_4[q]), float(v_r_4[q])

            # JO-A: fast velocity + transient high-pass (push-pull full-wave across +/- orientations)
            self._a_adapt_l = q_ad_a * self._a_adapt_l + (1.0 - q_ad_a) * xl
            self._a_adapt_r = q_ad_a * self._a_adapt_r + (1.0 - q_ad_a) * xr
            xe_al = xl - self._a_adapt_l
            xe_ar = xr - self._a_adapt_r
            dr_al = abs(0.30 * xe_al + 0.95 * vl * inv_w)
            dr_ar = abs(0.30 * xe_ar + 0.95 * vr * inv_w)
            ga_l_acc += self._nompc_naniav_g(dr_al, c.x_half_a_m, c.sigma_a_m, c.g_exc_jo_a_max_ns)
            ga_r_acc += self._nompc_naniav_g(dr_ar, c.x_half_a_m, c.sigma_a_m, c.g_exc_jo_a_max_ns)

            # JO-B: courtship pulse/sine band (100-300 Hz low-pass + partial adaptation + envelope)
            self._b_lp_l = q_lp_b * self._b_lp_l + (1.0 - q_lp_b) * xl
            self._b_lp_r = q_lp_b * self._b_lp_r + (1.0 - q_lp_b) * xr
            self._b_adapt_l = q_ad_b * self._b_adapt_l + (1.0 - q_ad_b) * self._b_lp_l
            self._b_adapt_r = q_ad_b * self._b_adapt_r + (1.0 - q_ad_b) * self._b_lp_r
            dr_bl = abs(self._b_lp_l - 0.68 * self._b_adapt_l)
            dr_br = abs(self._b_lp_r - 0.68 * self._b_adapt_r)
            self._b_env_l = q_env_b * self._b_env_l + (1.0 - q_env_b) * max(dr_bl, self._b_env_l * 0.95)
            self._b_env_r = q_env_b * self._b_env_r + (1.0 - q_env_b) * max(dr_br, self._b_env_r * 0.95)
            gb_l_acc += self._nompc_naniav_g(max(dr_bl, self._b_env_l), c.x_half_b_m, c.sigma_b_m, c.g_exc_jo_b_max_ns)
            gb_r_acc += self._nompc_naniav_g(max(dr_br, self._b_env_r), c.x_half_b_m, c.sigma_b_m, c.g_exc_jo_b_max_ns)

        g_jo_a_l = 0.25 * ga_l_acc
        g_jo_a_r = 0.25 * ga_r_acc
        g_jo_b_l = 0.25 * gb_l_acc
        g_jo_b_r = 0.25 * gb_r_acc

        b = self._bindings
        if len(b["jo_a_l"]) > 0 and g_jo_a_l > 0.0:
            engine.add_external_conductance(b["jo_a_l"], g_exc_nS=g_jo_a_l)
        if len(b["jo_a_r"]) > 0 and g_jo_a_r > 0.0:
            engine.add_external_conductance(b["jo_a_r"], g_exc_nS=g_jo_a_r)
        if len(b["jo_b_l"]) > 0 and g_jo_b_l > 0.0:
            engine.add_external_conductance(b["jo_b_l"], g_exc_nS=g_jo_b_l)
        if len(b["jo_b_r"]) > 0 and g_jo_b_r > 0.0:
            engine.add_external_conductance(b["jo_b_r"], g_exc_nS=g_jo_b_r)

        # 4. Continuous wind_vec=(wx, wy) antennal deflection onto push-pull JO-C / JO-E
        if wind_vec is not None:
            w_arr = np.asarray(wind_vec, dtype=np.float64).reshape(-1)[:2]
        elif self._pending_wind is not None:
            w_arr = self._pending_wind
        else:
            w_arr = np.zeros(2, dtype=np.float64)

        psi = math.radians(c.wind_ant_angle_deg)
        d_raw = np.array([
            w_arr[0] * math.cos(psi) + w_arr[1] * math.sin(psi),
            w_arr[0] * math.cos(psi) - w_arr[1] * math.sin(psi),
        ], dtype=np.float64)
        self._d_mech += (-math.expm1(-1.0 / c.wind_tau_mech_ms)) * (d_raw - self._d_mech)
        self._d_adapt += (-math.expm1(-1.0 / c.wind_tau_adapt_ms)) * (self._d_mech - self._d_adapt)
        d_eff = self._d_mech - 0.35 * self._d_adapt

        # Push-pull: d_eff > 0 (headwind/posterior push) -> excites JO-E, inhibits JO-C
        #            d_eff < 0 (tailwind/anterior pull)  -> excites JO-C, inhibits JO-E
        ge_e = c.g_exc_jo_ce_max_ns * np.tanh(np.maximum(0.0, d_eff) / c.wind_d_half)
        gi_e = c.g_inh_jo_ce_max_ns * np.tanh(np.maximum(0.0, -d_eff) / c.wind_d_half)
        ge_c = c.g_exc_jo_ce_max_ns * np.tanh(np.maximum(0.0, -d_eff) / c.wind_d_half)
        gi_c = c.g_inh_jo_ce_max_ns * np.tanh(np.maximum(0.0, d_eff) / c.wind_d_half)

        if len(b["jo_e_l"]) > 0 and (ge_e[0] > 1e-6 or gi_e[0] > 1e-6):
            engine.add_external_conductance(b["jo_e_l"], g_exc_nS=float(ge_e[0]), g_inh_nS=float(gi_e[0]))
        if len(b["jo_e_r"]) > 0 and (ge_e[1] > 1e-6 or gi_e[1] > 1e-6):
            engine.add_external_conductance(b["jo_e_r"], g_exc_nS=float(ge_e[1]), g_inh_nS=float(gi_e[1]))
        if len(b["jo_c_l"]) > 0 and (ge_c[0] > 1e-6 or gi_c[0] > 1e-6):
            engine.add_external_conductance(b["jo_c_l"], g_exc_nS=float(ge_c[0]), g_inh_nS=float(gi_c[0]))
        if len(b["jo_c_r"]) > 0 and (ge_c[1] > 1e-6 or gi_c[1] > 1e-6):
            engine.add_external_conductance(b["jo_c_r"], g_exc_nS=float(ge_c[1]), g_inh_nS=float(gi_c[1]))

        return {
            "arista_l_nm": float(self._arista_l.x * 1e9),
            "arista_r_nm": float(self._arista_r.x * 1e9),
            "g_exc_jo_a_lr_nS": (g_jo_a_l, g_jo_a_r),
            "g_exc_jo_b_lr_nS": (g_jo_b_l, g_jo_b_r),
            "g_exc_jo_e_lr_nS": (float(ge_e[0]), float(ge_e[1])),
            "g_exc_jo_c_lr_nS": (float(ge_c[0]), float(ge_c[1])),
            "wind_d_eff_lr": (float(d_eff[0]), float(d_eff[1])),
        }
