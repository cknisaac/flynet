"""Sub-Millisecond (25 us) Hodgkin-Huxley & Ephaptic Electric-Field Solver for FlyNet.

Replaces coarse 1.0 ms threshold-and-reset spiking on `MaleCNSEngine` with:
  1. Unconditionally stable Rush-Larsen `Para` (`DmNav`) fast Na+ + `Shab/Shaw`
     delayed-rectifier K+ (`Kv`) action-potential waveform dynamics grounded in
     adult Drosophila electrophysiology (Gunay et al., J Neurosci 2015), integrated
     at configurable `dt_sub = 1.0 / substeps` (default `substeps=40` -> `0.025 ms`
     = `25 us`, supporting `10`, `20`, `40`, etc.) via coupled 2x2 semi-implicit
     backward-Euler `(V_d, V_s)` solves.
     - Measures genuine upward `0.0 mV` action-potential crossings, exact sub-ms
       spike offset `[0, 1.0)` ms at `25 us` precision, AP peak voltage (`> +10 mV`),
       and AP width above `-25 mV` (`~0.35-0.60 ms` isolated, dynamically broadening
       during high-frequency bursts via cumulative `Shab` Kv / `Shal` I_A / `Para`
       inactivation to scale presynaptic Ca2+ release efficacy `ap_ca_factor` in
       `[0.8, 1.45]`).
     - Non-spiking graded neurons (`is_graded_bool`: `R1-R8`, `L1-L5`, `Mi/Tm/T4/T5`,
       `APL`, `DPM`) carry `gbar_na = 0`, `gbar_kv = 0` (`0` Na+ spikes, smooth
       `25 us` passive + graded vesicular release integration).
  2. Strictly `O(N)` biological ephaptic electric-field coupling (zero dense `N x N`
     matrices) across three experimentally established Drosophila extracellular
     micro-compartments:
     - A. Co-housed Olfactory Sensilla (Su, Menuz, Reisert & Carlson, Nature 2012):
          `ab1` (`DM1+VA2+DL1+V`), `ab2` (`DM4+DM5`), `ab3` (`DM2+DL5`),
          `ab4` (`DA2+VA1d`), `ab5` (`VA6+DM3`), `at1/at4` (`DA1+VA1v+DL3`),
          `ac3` (`DL2d+DC3+VL2a`), split Left/Right antenna.
     - B. Optic-Lobe Lamina Cartridges (Weckstrom & Laughlin 2010):
          `R1-R6` + `L1/L2/L3` grouped by `(side, hex1, hex2)` (active on
          `full_malecns` and any preset with optic-lobe cartridges).
     - C. Tightly Fasciculated White-Matter Axon Bundles (Anastassiou et al.,
          Nat Neurosci 2011): Left/Right Mushroom Body peduncle bundles (`KCg`,
          `KCab-p`, `KCab`, `KCapbp`) and Left/Right Cervical Giant-Fiber / fast
          descending neck tracts (`DNp01` + cervical `DN` fascicles).
"""
from __future__ import annotations

import math
from typing import Any, Final

import numpy as np
import torch

from flynet.core.malecns_engine import MaleCNSEngine

# Canonical Drosophila antennal sensillum pairings (Su, Menuz, Reisert & Carlson, Nature 2012)
OLFACTORY_SENSILLA_MAP: Final[dict[str, tuple[str, ...]]] = {
    "ab1": ("DM1", "VA2", "DL1", "V"),
    "ab2": ("DM4", "DM5"),
    "ab3": ("DM2", "DL5"),
    "ab4": ("DA2", "VA1d"),
    "ab5": ("VA6", "DM3"),
    "at1_at4": ("DA1", "VA1v", "DL3"),
    "ac3": ("DL2d", "DC3", "VL2a"),
}

# Ephaptic structure type codes
_STRUCT_SENSILLUM: Final[int] = 0
_STRUCT_LAMINA_CARTRIDGE: Final[int] = 1
_STRUCT_AXON_BUNDLE: Final[int] = 2

# Default biophysical constants for Gunay et al. (2015) adult Drosophila Para/Kv + Ephaptic solver
SUBMS_HH_DEFAULTS: Final[dict[str, float]] = {
    # Reversal potentials (mV)
    "e_na_mv": 55.0,
    "e_k_mv": -80.0,
    # Specific active conductance densities (nS / pF == ms^-1), capacitance-matched across all 24 families
    "rho_na_ns_per_pf": 62.0,
    "rho_kv_ns_per_pf": 44.0,
    # Para (DmNav) activation m^3 kinetics (anchored to V_th = -45 mV via per-neuron shift)
    "na_v_half_m_mv": -29.8,
    "na_k_m_mv": 4.0,
    "na_tau_m_min_ms": 0.035,
    "na_tau_m_span_ms": 0.16,
    "na_tau_m_v_mv": -30.0,
    "na_tau_m_k_mv": 8.0,
    # Para (DmNav) inactivation h kinetics (high availability at rest & slow ramps across all 24 families)
    "na_v_half_h_mv": -39.5,
    "na_k_h_mv": 5.5,
    "na_tau_h_min_ms": 0.22,
    "na_tau_h_span_ms": 2.20,
    "na_tau_h_v_mv": -34.0,
    "na_tau_h_k_mv": 6.0,
    # Shab/Shaw delayed-rectifier Kv activation n^4 kinetics
    "kv_v_half_n_mv": -24.5,
    "kv_k_n_mv": 7.5,
    "kv_tau_n_min_ms": 0.20,
    "kv_tau_n_span_ms": 1.90,
    "kv_tau_n_v_mv": -22.0,
    "kv_tau_n_k_mv": 10.0,
    # Cumulative Shab (Kv2) C-type inactivation h_kv -> burst-dependent AP broadening
    "kv_h_floor": 0.20,
    "kv_v_half_h_mv": -15.0,
    "kv_k_h_mv": 6.5,
    "kv_tau_h_min_ms": 0.45,
    "kv_tau_h_span_ms": 80.0,
    "kv_tau_h_v_mv": -15.0,
    "kv_tau_h_k_mv": 6.0,
    # Action-potential detection & width-to-Ca2+ coupling (Geiger & Jonas 2000)
    "ap_detect_v_mv": 0.0,
    "ap_halfwidth_v_mv": -25.0,
    "ap_hw_ref_ms": 0.48,
    "ap_ca_exp": 1.45,
    "ap_ca_min": 0.80,
    "ap_ca_max": 1.45,
    # Ephaptic compartment resistances (GOhm = mV / pA) and RC time constants (ms)
    "sensillum_r_gohm": 0.22,
    "sensillum_tau_ms": 0.20,
    "sensillum_v_clip_mv": 20.0,
    "lamina_r_gohm": 0.09,
    "lamina_tau_ms": 0.25,
    "lamina_v_clip_mv": 12.0,
    "axon_r_gohm": 0.008,
    "axon_tau_ms": 0.10,
    "axon_v_clip_mv": 2.5,
}


class SubMsHHEphapticSolver:
    """Sub-millisecond (25 us) Hodgkin-Huxley `Para`/`Kv` + `O(N)` Ephaptic Solver.

    Drop-in high-precision stepper wrapping a live `MaleCNSEngine` on CPU or CUDA.
    """

    def __init__(
        self,
        engine: MaleCNSEngine,
        substeps: int = 40,
        enable_ephaptic: bool = True,
        **param_overrides: float,
    ) -> None:
        if int(substeps) < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}")

        self.engine: MaleCNSEngine = engine
        self.num_neurons: int = engine.num_neurons
        self.device: torch.device = engine.device
        self.substeps: int = int(substeps)
        self.dt_sub_ms: float = float(engine.dt_ms) / float(self.substeps)
        self.enable_ephaptic: bool = bool(enable_ephaptic)

        self.params: dict[str, float] = dict(SUBMS_HH_DEFAULTS)
        for k, v in param_overrides.items():
            if k not in self.params:
                raise ValueError(f"Unknown SubMsHHEphapticSolver parameter: {k}")
            self.params[k] = float(v)

        p = self.params
        dev = self.device
        n = self.num_neurons
        dt_sub = self.dt_sub_ms

        # Active reversal potentials & kinetics scalars
        self.e_na: float = float(p["e_na_mv"])
        self.e_k: float = float(p["e_k_mv"])
        self.ap_detect_v_mv: float = float(p["ap_detect_v_mv"])
        self.ap_halfwidth_v_mv: float = float(p["ap_halfwidth_v_mv"])
        self.ap_hw_ref_ms: float = float(p["ap_hw_ref_ms"])
        self.ap_ca_exp: float = float(p["ap_ca_exp"])
        self.ap_ca_min: float = float(p["ap_ca_min"])
        self.ap_ca_max: float = float(p["ap_ca_max"])

        # Per-substep passive capacitance reciprocals & exponential decay factors
        self.c_d: torch.Tensor = (engine.dt_ms / engine.inv_cd).clone()
        self.c_s: torch.Tensor = (engine.dt_ms / engine.inv_cs).clone()
        self.inv_cd_sub: torch.Tensor = engine.inv_cd / float(self.substeps)
        self.inv_cs_sub: torch.Tensor = engine.inv_cs / float(self.substeps)

        self.q_ach_sub: float = math.exp(-dt_sub / float(engine.params["tau_ach_ms"]))
        self.q_gaba_sub: float = math.exp(-dt_sub / float(engine.params["tau_gaba_ms"]))
        self.q_glucl_sub: float = math.exp(-dt_sub / float(engine.params["tau_glucl_ms"]))
        self.q_ma_sub: float = math.exp(-dt_sub / float(engine.params["tau_ma_ms"]))
        self.q_ha_sub: float = math.exp(-dt_sub / float(engine.params["tau_ha_ms"]))
        self.q_bk_sub: float = math.exp(-dt_sub / float(engine.params["tau_bk_ms"]))
        self.q_dsk_sub: float = math.exp(-dt_sub / float(engine.params["tau_dsk_ms"]))
        self.q_kcnq_sub: float = math.exp(-dt_sub / float(engine.params["tau_kcnq_ms"]))

        # Exact geometric-sum scaling so S substeps of `g = q_sub * g + tri_sub`
        # reproduce `q_1ms * g_0 + tri` bit-equivalently at the end of 1.0 ms!
        self._tri_scale_ach: float = (
            1.0 if self.substeps == 1 else (1.0 - self.q_ach_sub) / max(1e-9, 1.0 - engine.q_ach)
        )
        self._tri_scale_gaba: float = (
            1.0 if self.substeps == 1 else (1.0 - self.q_gaba_sub) / max(1e-9, 1.0 - engine.q_gaba)
        )
        self._tri_scale_glucl: float = (
            1.0 if self.substeps == 1 else (1.0 - self.q_glucl_sub) / max(1e-9, 1.0 - engine.q_glucl)
        )

        # Capacitance-matched Para (DmNav) & Shab/Shaw (Kv) maximal conductances (nS)
        # Graded non-spiking neurons (`~is_spiking_bool`) strictly have gbar_na = 0, gbar_kv = 0!
        sp_mask_f = engine.is_spiking_bool.to(dtype=torch.float32)
        self.gbar_na: torch.Tensor = sp_mask_f * (float(p["rho_na_ns_per_pf"]) * self.c_s)
        self.gbar_kv: torch.Tensor = sp_mask_f * (float(p["rho_kv_ns_per_pf"]) * self.c_s)
        # Threshold shift anchoring Para/Kv activation to each family's FlyCellAtlas V_th
        self._v_shift: torch.Tensor = torch.where(
            engine.is_spiking_bool,
            (engine.v_th - (-45.0)).clamp(-8.0, 8.0),
            torch.zeros_like(engine.v_th),
        )

        # Build O(N) biological ephaptic micro-compartments (Structures A, B, C)
        self._build_ephaptic_fascicles(engine)

        # Pre-allocate HH gating, AP telemetry, ephaptic, and scratch buffers
        self._alloc_buffers()
        self.reset_state()

    # -----------------------------------------------------------------------
    # O(N) Anatomical Ephaptic Compartment Construction (Structures A, B, C)
    # -----------------------------------------------------------------------
    def _build_ephaptic_fascicles(self, engine: MaleCNSEngine) -> None:
        n = engine.num_neurons
        t = engine.tables_np
        dev = self.device
        p = self.params

        fasc_id_np = np.full(n, -1, dtype=np.int64)
        fasc_names: list[str] = []
        fasc_struct_type: list[int] = []
        fasc_r_eff: list[float] = []
        fasc_tau_ms: list[float] = []
        fasc_v_clip: list[float] = []
        fasc_sizes: list[int] = []

        sensillum_names: list[str] = []
        axon_bundle_names: list[str] = []
        n_sensillum_neurons = 0
        n_lamina_cartridges = 0
        n_lamina_neurons = 0
        n_axon_neurons = 0

        def _add_fascicle(
            name: str,
            indices: list[int],
            struct_type: int,
            r_eff_gohm: float,
            tau_ms: float,
            v_clip_mv: float,
        ) -> bool:
            # Exclude already-assigned neurons to preserve disjoint O(N) partition
            avail = [i for i in indices if fasc_id_np[i] < 0]
            if len(avail) < 2:
                return False
            fid = len(fasc_names)
            fasc_id_np[avail] = fid
            fasc_names.append(name)
            fasc_struct_type.append(struct_type)
            fasc_r_eff.append(float(r_eff_gohm))
            fasc_tau_ms.append(float(tau_ms))
            fasc_v_clip.append(float(v_clip_mv))
            fasc_sizes.append(len(avail))
            return True

        # --- Structure A: Co-housed Olfactory Sensilla (Su et al., Nature 2012) ---
        gmap = engine.get_orn_glomerulus_map()
        r_sens_base = float(p["sensillum_r_gohm"])
        tau_sens = float(p["sensillum_tau_ms"])
        clip_sens = float(p["sensillum_v_clip_mv"])

        for sens_name, glom_tuple in OLFACTORY_SENSILLA_MAP.items():
            k_classes = len(glom_tuple)
            for side_code in ("L", "R"):
                members: list[int] = []
                for gname in glom_tuple:
                    idx_arr = gmap.get(gname)
                    if idx_arr is None or len(idx_arr) == 0:
                        continue
                    for idx in idx_arr:
                        ii = int(idx)
                        if engine.sides[ii] == side_code:
                            members.append(ii)
                if len(members) >= 2:
                    # Scale-invariant single-sensillum resistance: N_sensilla = len(members) / k_classes
                    r_eff = r_sens_base * (float(k_classes) / float(len(members)))
                    fname = f"sensillum_{sens_name}_{side_code}"
                    if _add_fascicle(fname, members, _STRUCT_SENSILLUM, r_eff, tau_sens, clip_sens):
                        sensillum_names.append(fname)
                        n_sensillum_neurons += fasc_sizes[-1]

        # --- Structure B: Optic-Lobe Lamina Cartridges (Weckstrom & Laughlin 2010) ---
        r_lam_base = float(p["lamina_r_gohm"])
        tau_lam = float(p["lamina_tau_ms"])
        clip_lam = float(p["lamina_v_clip_mv"])

        if "hex1" in t and "hex2" in t:
            hex1 = t["hex1"]
            hex2 = t["hex2"]
            r16_set = set(int(i) for i in t.get("idx_R1_R6", np.zeros(0, dtype=np.int64)))
            cart_groups: dict[tuple[str, int, int], list[int]] = {}
            for i in range(n):
                if fasc_id_np[i] >= 0:
                    continue
                is_r16 = i in r16_set
                is_l123 = (
                    engine.superclasses[i] == "ol_intrinsic"
                    and engine.cell_types[i] in ("L1", "L2", "L3")
                )
                if not (is_r16 or is_l123):
                    continue
                h1 = float(hex1[i])
                h2 = float(hex2[i])
                side_i = engine.sides[i]
                if side_i not in ("L", "R") or not (math.isfinite(h1) and math.isfinite(h2)):
                    continue
                key = (side_i, int(round(h1)), int(round(h2)))
                cart_groups.setdefault(key, []).append(i)

            for (side_code, h1_i, h2_i), members in sorted(cart_groups.items()):
                if len(members) < 2:
                    continue
                # Typical lamina cartridge houses 6 R1-R6 + 3 L1-L3 = ~9 cells
                r_eff = r_lam_base * (9.0 / float(max(2, len(members))))
                fname = f"lamina_{side_code}_{h1_i}_{h2_i}"
                if _add_fascicle(fname, members, _STRUCT_LAMINA_CARTRIDGE, r_eff, tau_lam, clip_lam):
                    n_lamina_cartridges += 1
                    n_lamina_neurons += fasc_sizes[-1]

        # --- Structure C: Tightly Fasciculated White-Matter Axon Bundles (Anastassiou et al. 2011) ---
        r_axon_base = float(p["axon_r_gohm"])
        tau_axon = float(p["axon_tau_ms"])
        clip_axon = float(p["axon_v_clip_mv"])

        # C1. Left/Right Mushroom Body Peduncle Bundles (KCg, KCab-p, KCab, KCapbp)
        kc_idx = t.get("idx_KC", np.zeros(0, dtype=np.int64))
        mb_bundles: dict[tuple[str, str], list[int]] = {}
        for idx in kc_idx:
            i = int(idx)
            side_i = engine.sides[i]
            if side_i not in ("L", "R"):
                continue
            ct = engine.cell_types[i]
            if ct.startswith("KCg"):
                bname = "KCg"
            elif ct.startswith("KCab-p"):
                bname = "KCab-p"
            elif ct.startswith("KCab"):
                bname = "KCab"
            elif ct.startswith(("KCa'b'", "KCapbp", "KCa`b`")):
                bname = "KCapbp"
            else:
                bname = "KC_other"
            mb_bundles.setdefault((bname, side_i), []).append(i)

        for (bname, side_code), members in sorted(mb_bundles.items()):
            if len(members) < 2:
                continue
            r_eff = r_axon_base / float(len(members))
            fname = f"mb_peduncle_{bname}_{side_code}"
            if _add_fascicle(fname, members, _STRUCT_AXON_BUNDLE, r_eff, tau_axon, clip_axon):
                axon_bundle_names.append(fname)
                n_axon_neurons += fasc_sizes[-1]

        # C2. Left/Right Cervical Giant-Fiber & Fast Descending Neck Tracts (Namiki et al. 2018)
        dn_idx = t.get("idx_DN", np.zeros(0, dtype=np.int64))
        dn_esc_set = set(int(i) for i in t.get("idx_DN_escape", np.zeros(0, dtype=np.int64)))
        neck_bundles: dict[tuple[str, str], list[int]] = {}
        for idx in dn_idx:
            i = int(idx)
            side_i = engine.sides[i]
            if side_i not in ("L", "R"):
                continue
            ct = engine.cell_types[i]
            if i in dn_esc_set or ct.startswith("DNp"):
                tract = "cervical_gf_fast"
            elif ct.startswith(("DNa", "DNb", "DNd")):
                tract = "cervical_steering_fast"
            else:
                tract = "cervical_dn_main"
            neck_bundles.setdefault((tract, side_i), []).append(i)

        for (tract, side_code), members in sorted(neck_bundles.items()):
            if len(members) < 2:
                continue
            r_eff = r_axon_base / float(len(members))
            fname = f"neck_{tract}_{side_code}"
            if _add_fascicle(fname, members, _STRUCT_AXON_BUNDLE, r_eff, tau_axon, clip_axon):
                axon_bundle_names.append(fname)
                n_axon_neurons += fasc_sizes[-1]

        self.n_fascicles: int = len(fasc_names)
        self._fascicle_names: tuple[str, ...] = tuple(fasc_names)
        self._fascicle_struct_type_np: np.ndarray = np.array(fasc_struct_type, dtype=np.int64)
        self._fascicle_sizes_np: np.ndarray = np.array(fasc_sizes, dtype=np.int64)
        self._sensillum_names: tuple[str, ...] = tuple(sensillum_names)
        self._axon_bundle_names: tuple[str, ...] = tuple(axon_bundle_names)
        self._n_sensillum_neurons: int = n_sensillum_neurons
        self._n_lamina_cartridges: int = n_lamina_cartridges
        self._n_lamina_neurons: int = n_lamina_neurons
        self._n_axon_neurons: int = n_axon_neurons

        self.fascicle_id: torch.Tensor = torch.from_numpy(fasc_id_np).to(device=dev, dtype=torch.long)

        coupled_idx_np = np.where(fasc_id_np >= 0)[0].astype(np.int64)
        coupled_fid_np = fasc_id_np[coupled_idx_np].astype(np.int64)
        coupled_stype_np = (
            self._fascicle_struct_type_np[coupled_fid_np]
            if len(coupled_idx_np) > 0
            else np.zeros(0, dtype=np.int64)
        )

        self._eph_neuron_idx: torch.Tensor = torch.from_numpy(coupled_idx_np).to(device=dev, dtype=torch.long)
        self._eph_fasc_idx: torch.Tensor = torch.from_numpy(coupled_fid_np).to(device=dev, dtype=torch.long)
        self._eph_is_sens: torch.Tensor = torch.from_numpy(coupled_stype_np == _STRUCT_SENSILLUM).to(device=dev)
        self._eph_is_lam: torch.Tensor = torch.from_numpy(coupled_stype_np == _STRUCT_LAMINA_CARTRIDGE).to(device=dev)
        self._eph_is_dend_cleft: torch.Tensor = self._eph_is_sens | self._eph_is_lam
        self._eph_is_axon: torch.Tensor = torch.from_numpy(coupled_stype_np == _STRUCT_AXON_BUNDLE).to(device=dev)

        if self.n_fascicles > 0:
            self._fasc_r_eff: torch.Tensor = torch.tensor(fasc_r_eff, dtype=torch.float32, device=dev)
            self._fasc_v_clip: torch.Tensor = torch.tensor(fasc_v_clip, dtype=torch.float32, device=dev)
            q_ext_list = [math.exp(-self.dt_sub_ms / max(1e-4, tau)) for tau in fasc_tau_ms]
            self._fasc_q_ext: torch.Tensor = torch.tensor(q_ext_list, dtype=torch.float32, device=dev)
        else:
            self._fasc_r_eff = torch.zeros(0, dtype=torch.float32, device=dev)
            self._fasc_v_clip = torch.zeros(0, dtype=torch.float32, device=dev)
            self._fasc_q_ext = torch.zeros(0, dtype=torch.float32, device=dev)

        # Pre-gather constant conductances on coupled neurons for fast O(M) inner-loop ephaptic step
        if self._eph_neuron_idx.numel() > 0:
            self._eph_g_ld: torch.Tensor = engine.g_ld.squeeze(1).index_select(0, self._eph_neuron_idx)
            self._eph_g_c: torch.Tensor = engine.g_c.squeeze(1).index_select(0, self._eph_neuron_idx)
        else:
            self._eph_g_ld = torch.zeros(0, dtype=torch.float32, device=dev)
            self._eph_g_c = torch.zeros(0, dtype=torch.float32, device=dev)

    # -----------------------------------------------------------------------
    # Dynamic Buffer Allocation & State Reset
    # -----------------------------------------------------------------------
    def _alloc_buffers(self) -> None:
        n = self.num_neurons
        dev = self.device

        # Hodgkin-Huxley Para (DmNav) & Shab/Shaw (Kv) gating variables (N, 1)
        self.m_na = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.h_na = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.n_kv = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.h_kv = torch.ones((n, 1), dtype=torch.float32, device=dev)

        # Persistent cross-millisecond AP waveform tracking state (N, 1)
        self._ap_above_dur_ms = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ap_cur_peak_mV = torch.full((n, 1), -85.0, dtype=torch.float32, device=dev)
        self._ap_triggered = torch.zeros((n, 1), dtype=torch.bool, device=dev)
        self._prev_vs_mV = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        # Public 1D telemetry buffers (backed by (N, 1) columns for zero-copy views)
        self._last_ap_peak_col = torch.full((n, 1), -85.0, dtype=torch.float32, device=dev)
        self._last_ap_halfwidth_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._last_spike_offset_col = torch.full((n, 1), -1.0, dtype=torch.float32, device=dev)
        self._ap_ca_factor_col = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self._v_ext_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self.last_ap_peak_mV: torch.Tensor = self._last_ap_peak_col.squeeze(1)
        self.last_ap_halfwidth_ms: torch.Tensor = self._last_ap_halfwidth_col.squeeze(1)
        self.ap_halfwidth_ms: torch.Tensor = self.last_ap_halfwidth_ms
        self.last_spike_offset_ms: torch.Tensor = self._last_spike_offset_col.squeeze(1)
        self.spike_substep_time_ms: torch.Tensor = self.last_spike_offset_ms
        self.ap_ca_factor: torch.Tensor = self._ap_ca_factor_col.squeeze(1)
        self.v_ext_mV: torch.Tensor = self._v_ext_col.squeeze(1)

        # Ephaptic fascicle potential state (F,) & scratch buffers
        self._v_ext_fasc = torch.zeros(self.n_fascicles, dtype=torch.float32, device=dev)
        self._i_fasc_buf = torch.zeros(self.n_fascicles, dtype=torch.float32, device=dev)
        self._i_eph_d_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._i_eph_s_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        # Per-1ms spike accumulator scratch
        self._sp_1ms_bool = torch.zeros((n, 1), dtype=torch.bool, device=dev)
        self._sp_1ms_f = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_ach_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_gaba_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_glucl_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)

    def _compute_hh_steady_states(
        self, v_eff: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p = self.params
        m_inf = torch.sigmoid((v_eff - float(p["na_v_half_m_mv"])) / float(p["na_k_m_mv"]))
        h_inf = torch.sigmoid(-(v_eff - float(p["na_v_half_h_mv"])) / float(p["na_k_h_mv"]))
        n_inf = torch.sigmoid((v_eff - float(p["kv_v_half_n_mv"])) / float(p["kv_k_n_mv"]))
        h_kv_floor = float(p["kv_h_floor"])
        h_kv_inf = h_kv_floor + (1.0 - h_kv_floor) * torch.sigmoid(
            -(v_eff - float(p["kv_v_half_h_mv"])) / float(p["kv_k_h_mv"])
        )
        return m_inf, h_inf, n_inf, h_kv_inf

    @torch.no_grad()
    def reset_state(self) -> None:
        """Reset all HH gating variables, AP telemetry, and ephaptic potentials to resting equilibrium."""
        v_rest = self.engine._v_s
        v_eff = v_rest - self._v_shift
        m_inf, h_inf, n_inf, h_kv_inf = self._compute_hh_steady_states(v_eff)
        sp_m = self.engine.is_spiking_bool

        self.m_na.copy_(torch.where(sp_m, m_inf, torch.zeros_like(m_inf)))
        self.h_na.copy_(torch.where(sp_m, h_inf, torch.ones_like(h_inf)))
        self.n_kv.copy_(torch.where(sp_m, n_inf, torch.zeros_like(n_inf)))
        self.h_kv.copy_(torch.where(sp_m, h_kv_inf, torch.ones_like(h_kv_inf)))

        self._ap_above_dur_ms.zero_()
        self._ap_cur_peak_mV.copy_(v_rest)
        self._ap_triggered.zero_()
        self._prev_vs_mV.copy_(v_rest)

        self._last_ap_peak_col.copy_(v_rest)
        self._last_ap_halfwidth_col.zero_()
        self._last_spike_offset_col.fill_(-1.0)
        self._ap_ca_factor_col.fill_(1.0)
        self._v_ext_col.zero_()
        self._v_ext_fasc.zero_()
        self._i_fasc_buf.zero_()
        self._i_eph_d_col.zero_()
        self._i_eph_s_col.zero_()
        self._sp_1ms_bool.zero_()
        self._sp_1ms_f.zero_()

    # -----------------------------------------------------------------------
    # Core 1.0 ms Stepper with `substeps` x `25 us` HH & Ephaptic Integration
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def step_1ms_with_substeps(
        self,
        engine: MaleCNSEngine | None = None,
        mb_plasticity: Any = None,
    ) -> torch.Tensor:
        """Advance `MaleCNSEngine` by 1.0 ms using `substeps` HH + ephaptic substeps.

        Returns 1D float32 spike indicator tensor `(num_neurons,)` (`0.0` or `1.0`),
        fully updating `engine.sp_stack`, `engine._last_spikes_col`, `engine.sim_time_ms`,
        and clearing staged external inputs identically to `engine.step_1ms`.
        """
        eng = self.engine if engine is None else engine
        if eng.num_neurons != self.num_neurons:
            raise ValueError(
                f"Engine neuron count mismatch: solver has {self.num_neurons}, engine has {eng.num_neurons}"
            )

        n = eng.num_neurons
        d_bins = eng.n_delay_bins
        p = self.params
        dt_sub = self.dt_sub_ms
        n_sub = self.substeps

        # 1. Single-SpMV 3-NT x D-delay chemical synaptic propagation (spiking + graded)
        tri = torch.sparse.mm(eng.w_tri_gpu, eng.sp_stack)  # (3N, 1)
        self._tri_ach_sub.copy_(tri[:n])
        self._tri_gaba_sub.copy_(tri[n : 2 * n])
        self._tri_glucl_sub.copy_(tri[2 * n :])

        if eng._has_ext_input:
            self._tri_ach_sub.add_(eng._ext_ge)
            self._tri_gaba_sub.add_(eng._ext_gi)

        self._tri_ach_sub.mul_(self._tri_scale_ach)
        self._tri_gaba_sub.mul_(self._tri_scale_gaba)
        self._tri_glucl_sub.mul_(self._tri_scale_glucl)

        # 2. Uniform inhibitable OU miniature synaptic conductance background
        if eng.enable_ou_noise:
            eng._xi_e.normal_(generator=eng.gen)
            eng._xi_i.normal_(generator=eng.gen)
            eng.ge_bg.mul_(eng.q_bg).add_(eng.ou_drift_e).addcmul_(eng.ou_std_e, eng._xi_e).clamp_(min=0.0)
            eng.gi_bg.mul_(eng.q_bg).add_(eng.ou_drift_i).addcmul_(eng.ou_std_i, eng._xi_i).clamp_(min=0.0)

        # 3. Wireless monoaminergic GPCR slow modulation (OA / 5-HT / DA)
        eng._ge_mod.zero_()
        eng._gk_extra.zero_()
        if eng.enable_neuromodulators:
            k_h = float(eng.params["gpcr_k_half"])
            m_oa_v = eng.c_oa_vuma1 / (k_h + eng.c_oa_vuma1)
            m_oa_o = eng.c_oa_optic / (k_h + eng.c_oa_optic)
            m_5ht_al = eng.c_5ht_al / (k_h + eng.c_5ht_al)
            m_5ht_cx = eng.c_5ht_cx / (k_h + eng.c_5ht_cx)
            m_da_cx = eng.c_da_cx / (k_h + eng.c_da_cx)
            m_da_p2 = eng.c_da_ppl2 / (k_h + eng.c_da_ppl2)
            eng.oa_optic_gain.copy_(1.0 + float(eng.params["oa_optic_gain_alpha"]) * m_oa_o)

            if eng.oa_vuma1_tgt.numel() > 0:
                eng._ge_mod.index_add_(0, eng.oa_vuma1_tgt, (0.040 * m_oa_v * eng.oa_vuma1_w).unsqueeze(1))
            if eng.oa_optic_tgt.numel() > 0:
                eng._ge_mod.index_add_(0, eng.oa_optic_tgt, (0.030 * m_oa_o * eng.oa_optic_w).unsqueeze(1))
            if eng.s5ht_al_tgt.numel() > 0:
                eng._ge_mod.index_add_(0, eng.s5ht_al_tgt, (0.025 * m_5ht_al * eng.s5ht_al_w).unsqueeze(1))
            if eng.s5ht_cx_tgt.numel() > 0:
                eng._gk_extra.index_add_(0, eng.s5ht_cx_tgt, (0.030 * m_5ht_cx * eng.s5ht_cx_w).unsqueeze(1))
            if eng.da_cx_tgt.numel() > 0:
                eng._ge_mod.index_add_(0, eng.da_cx_tgt, (0.030 * m_da_cx * eng.da_cx_w).unsqueeze(1))
            if eng.da_ppl2_tgt.numel() > 0:
                eng._ge_mod.index_add_(0, eng.da_ppl2_tgt, (0.020 * m_da_p2 * eng.da_ppl2_w).unsqueeze(1))

        # 4. Whole-MB KC mAChR-B slow GIRK K+ inhibition
        if eng.enable_machrb and eng.n_kc > 0:
            eng._gk_extra.index_add_(0, eng.kc_i, eng.gk_machrb)

        # 5. Pan-CNS Ohmic + Rectifying ShakB/Innexin Electrical Gap-Junction Laplacian
        eng._igap_d.zero_()
        eng._igap_s.zero_()
        eng._ggap_d_tot.zero_()
        eng._ggap_s_tot.zero_()
        if eng.enable_gap_junctions:
            eng._igap_d.copy_(torch.sparse.mm(eng.gap_d_csr, eng._v_d))
            eng._igap_s.copy_(torch.sparse.mm(eng.gap_s_csr, eng._v_s))
            eng._ggap_d_tot.copy_(eng.gap_d_sum_base)
            eng._ggap_s_tot.copy_(eng.gap_s_sum_base)

            if eng.rect_d_u.numel() > 0:
                vd_u = eng.v_dend_mV.index_select(0, eng.rect_d_u)
                vd_v = eng.v_dend_mV.index_select(0, eng.rect_d_v)
                g_r = eng.rect_d_gmin + eng.rect_d_gspan * torch.sigmoid(
                    (vd_u - vd_v - eng.rect_v_half) * eng.rect_inv_k
                )
                eng._igap_d.squeeze(1).index_add_(0, eng.rect_d_v, g_r * vd_u)
                eng._igap_d.squeeze(1).index_add_(0, eng.rect_d_u, g_r * vd_v)
                eng._ggap_d_tot.squeeze(1).index_add_(0, eng.rect_d_v, g_r)
                eng._ggap_d_tot.squeeze(1).index_add_(0, eng.rect_d_u, g_r)

            if eng.rect_s_u.numel() > 0:
                vs_u = eng.v_soma_mV.index_select(0, eng.rect_s_u)
                vs_v = eng.v_soma_mV.index_select(0, eng.rect_s_v)
                g_r = eng.rect_s_gmin + eng.rect_s_gspan * torch.sigmoid(
                    (vs_u - vs_v - eng.rect_v_half) * eng.rect_inv_k
                )
                eng._igap_s.squeeze(1).index_add_(0, eng.rect_s_v, g_r * vs_u)
                eng._igap_s.squeeze(1).index_add_(0, eng.rect_s_u, g_r * vs_v)
                eng._ggap_s_tot.squeeze(1).index_add_(0, eng.rect_s_v, g_r)
                eng._ggap_s_tot.squeeze(1).index_add_(0, eng.rect_s_u, g_r)

        # Pre-compute 1 ms invariant conductance / current terms for the inner substep loop
        ge_base = eng.ge_bg + eng.g_tonic + eng._ge_mod
        g_d_const = eng.g_ld + ge_base + eng.gi_bg + eng._ggap_d_tot + eng.g_c
        i_d_const = eng.g_ld_el + eng.gi_bg * eng.e_gaba + eng._igap_d
        g_s_const = eng.g_ls + eng._ggap_s_tot + eng.g_c
        i_s_const = eng.g_ls_el + eng._igap_s
        if eng._has_ext_input:
            i_d_const = i_d_const + eng._ext_i_d_pA
            i_s_const = i_s_const + eng._ext_i_s_pA

        has_eph = self.enable_ephaptic and self.n_fascicles > 0 and self._eph_neuron_idx.numel() > 0
        if not has_eph:
            self._v_ext_fasc.zero_()
            self._v_ext_col.zero_()
            self._i_eph_d_col.zero_()
            self._i_eph_s_col.zero_()

        # Reset 1 ms spike accumulators (AP halfwidth / ongoing excursion states persist!)
        self._sp_1ms_bool.zero_()
        self._last_spike_offset_col.fill_(-1.0)

        # Unpack HH kinetics constants into locals for tight CPU/CUDA inner loop
        e_na = self.e_na
        e_k = self.e_k
        e_gaba = eng.e_gaba
        e_glucl = eng.e_glucl
        na_vh_m = float(p["na_v_half_m_mv"])
        na_inv_km = 1.0 / float(p["na_k_m_mv"])
        na_tm_min = float(p["na_tau_m_min_ms"])
        na_tm_span = float(p["na_tau_m_span_ms"])
        na_tm_v = float(p["na_tau_m_v_mv"])
        na_tm_inv_k = 1.0 / float(p["na_tau_m_k_mv"])

        na_vh_h = float(p["na_v_half_h_mv"])
        na_inv_kh = 1.0 / float(p["na_k_h_mv"])
        na_th_min = float(p["na_tau_h_min_ms"])
        na_th_span = float(p["na_tau_h_span_ms"])
        na_th_v = float(p["na_tau_h_v_mv"])
        na_th_inv_k = 1.0 / float(p["na_tau_h_k_mv"])

        kv_vh_n = float(p["kv_v_half_n_mv"])
        kv_inv_kn = 1.0 / float(p["kv_k_n_mv"])
        kv_tn_min = float(p["kv_tau_n_min_ms"])
        kv_tn_span = float(p["kv_tau_n_span_ms"])
        kv_tn_v = float(p["kv_tau_n_v_mv"])
        kv_tn_inv_k = 1.0 / float(p["kv_tau_n_k_mv"])

        kv_h_floor = float(p["kv_h_floor"])
        kv_h_span = 1.0 - kv_h_floor
        kv_vh_h = float(p["kv_v_half_h_mv"])
        kv_inv_kh = 1.0 / float(p["kv_k_h_mv"])
        kv_th_min = float(p["kv_tau_h_min_ms"])
        kv_th_span = float(p["kv_tau_h_span_ms"])
        kv_th_v = float(p["kv_tau_h_v_mv"])
        kv_th_inv_k = 1.0 / float(p["kv_tau_h_k_mv"])

        ap_det_v = self.ap_detect_v_mv
        ap_hw_v = self.ap_halfwidth_v_mv
        inv_hw_ref = 1.0 / max(1e-4, self.ap_hw_ref_ms)
        ap_ca_exp = self.ap_ca_exp
        ap_ca_min = self.ap_ca_min
        ap_ca_max = self.ap_ca_max

        sp_bool_mask = eng.is_spiking_bool
        inv_cd_sub = self.inv_cd_sub
        inv_cs_sub = self.inv_cs_sub
        g_c = eng.g_c
        a12 = -inv_cd_sub * g_c
        a21 = -inv_cs_sub * g_c
        a12_a21 = a12 * a21

        # 6. `substeps` x `25 us` Rush-Larsen HH + Ephaptic + 2x2 Backward-Euler Integration
        for k in range(n_sub):
            # 6a. Smooth substep synaptic & AHP conductance decay
            eng.g_ach.mul_(self.q_ach_sub).add_(self._tri_ach_sub)
            eng.g_gaba.mul_(self.q_gaba_sub).add_(self._tri_gaba_sub)
            eng.g_glucl.mul_(self.q_glucl_sub).add_(self._tri_glucl_sub)
            eng.g_bk.mul_(self.q_bk_sub)
            eng.g_dsk.mul_(self.q_dsk_sub)
            eng.g_kcnq.mul_(self.q_kcnq_sub)

            vs = eng._v_s
            vd = eng._v_d
            v_eff = vs - self._v_shift

            # 6b. Unconditionally stable Rush-Larsen gating updates:
            #     Para (DmNav) m_na, h_na; Shab/Shaw Kv n_kv, h_kv; Shal (Kv4) m_a, h_a
            m_inf = torch.sigmoid((v_eff - na_vh_m) * na_inv_km)
            tau_m = na_tm_min + na_tm_span * torch.sigmoid(-(v_eff - na_tm_v) * na_tm_inv_k)
            q_m = torch.exp(-dt_sub / tau_m)
            self.m_na.sub_(m_inf).mul_(q_m).add_(m_inf)

            h_inf = torch.sigmoid(-(v_eff - na_vh_h) * na_inv_kh)
            tau_h = na_th_min + na_th_span * torch.sigmoid(-(v_eff - na_th_v) * na_th_inv_k)
            q_h = torch.exp(-dt_sub / tau_h)
            self.h_na.sub_(h_inf).mul_(q_h).add_(h_inf)

            n_inf = torch.sigmoid((v_eff - kv_vh_n) * kv_inv_kn)
            tau_n = kv_tn_min + kv_tn_span * torch.sigmoid(-(v_eff - kv_tn_v) * kv_tn_inv_k)
            q_n = torch.exp(-dt_sub / tau_n)
            self.n_kv.sub_(n_inf).mul_(q_n).add_(n_inf)

            hkv_inf = kv_h_floor + kv_h_span * torch.sigmoid(-(v_eff - kv_vh_h) * kv_inv_kh)
            tau_hkv = kv_th_min + kv_th_span * torch.sigmoid(-(v_eff - kv_th_v) * kv_th_inv_k)
            q_hkv = torch.exp(-dt_sub / tau_hkv)
            self.h_kv.sub_(hkv_inf).mul_(q_hkv).add_(hkv_inf)

            ma_inf = torch.sigmoid((vs - eng.shal_v_half_m) * eng.shal_inv_k_m)
            ha_inf = torch.sigmoid(-(vs - eng.shal_v_half_h) * eng.shal_inv_k_h)
            eng.m_a.sub_(ma_inf).mul_(self.q_ma_sub).add_(ma_inf)
            eng.h_a.sub_(ha_inf).mul_(self.q_ha_sub).add_(ha_inf)

            # Active conductances (strictly 0 on graded neurons where gbar_na == gbar_kv == 0)
            g_na = self.gbar_na * (self.m_na * self.m_na * self.m_na) * self.h_na
            n2 = self.n_kv * self.n_kv
            g_kv = self.gbar_kv * (n2 * n2) * self.h_kv
            g_a = eng.gbar_a * (eng.m_a * eng.m_a * eng.m_a) * eng.h_a
            gk_other = g_a + eng.g_bk + eng.g_dsk + eng.g_kcnq + eng._gk_extra
            gk_tot = g_kv + gk_other

            # 6c. O(M <= N) Biological Ephaptic Extracellular Field Coupling
            if has_eph:
                e_idx = self._eph_neuron_idx
                vd_m = vd.squeeze(1).index_select(0, e_idx)
                vs_m = vs.squeeze(1).index_select(0, e_idx)
                g_ach_m = eng.g_ach.squeeze(1).index_select(0, e_idx)
                g_gaba_m = eng.g_gaba.squeeze(1).index_select(0, e_idx)
                g_glucl_m = eng.g_glucl.squeeze(1).index_select(0, e_idx)
                g_na_m = g_na.squeeze(1).index_select(0, e_idx)
                g_kv_m = g_kv.squeeze(1).index_select(0, e_idx)

                # Pre-gather external currents on coupled neurons
                if eng._has_ext_input:
                    i_ext_d_m = eng._ext_i_d_pA.squeeze(1).index_select(0, e_idx)
                    i_ext_s_m = eng._ext_i_s_pA.squeeze(1).index_select(0, e_idx)
                else:
                    i_ext_d_m = torch.zeros_like(vd_m)
                    i_ext_s_m = torch.zeros_like(vs_m)

                # Inward positive-charge current drawn from shared extracellular space (pA)
                # Structure A (sensilla, Su et al. 2012): ORN dendrites sit in sensillum lymph
                #   while somata/axons sit in hemolymph ground -> lymph draws dendritic ORCO/receptor
                #   cation current + applied sensory current + proximal Na+ sink (NOT hemolymph Kv!).
                i_sens_in = (
                    g_ach_m * (0.0 - vd_m).clamp_min(0.0)
                    + i_ext_d_m
                    + i_ext_s_m
                    + 0.10 * g_na_m * (e_na - vs_m).clamp_min(0.0)
                    + g_gaba_m * (e_gaba - vd_m)
                    + g_glucl_m * (e_glucl - vd_m)
                )
                # Structure B (lamina cartridges, Weckstrom & Laughlin 2010): photoreceptor & lamina
                #   dendritic inward photocurrent / synaptic current draws down cartridge V_cap.
                i_lam_in = g_ach_m * (-vd_m) + i_ext_d_m + g_gaba_m * (e_gaba - vd_m)
                # Structure C (axon bundles, Anastassiou et al. 2011): axonal transmembrane Na+/Kv
                #   currents generate +/-0.5..2.5 mV interstitial field potentials V_ext.
                i_axon_in = g_na_m * (e_na - vs_m) + g_kv_m * (e_k - vs_m)

                i_in_m = torch.where(
                    self._eph_is_sens,
                    i_sens_in,
                    torch.where(self._eph_is_lam, i_lam_in, i_axon_in),
                )

                self._i_fasc_buf.zero_()
                self._i_fasc_buf.index_add_(0, self._eph_fasc_idx, i_in_m)
                v_ext_tgt = (-self._fasc_r_eff * self._i_fasc_buf).clamp(
                    -self._fasc_v_clip, self._fasc_v_clip
                )
                self._v_ext_fasc.sub_(v_ext_tgt).mul_(self._fasc_q_ext).add_(v_ext_tgt)

                v_ext_m = self._v_ext_fasc.index_select(0, self._eph_fasc_idx)
                self._v_ext_col.squeeze(1).index_copy_(0, e_idx, v_ext_m)

                # Dendritic extracellular clefts (Sensilla & Lamina): +g_dend_mem * V_ext
                #   (negative V_ext hyperpolarizes co-housed neighbors!)
                # Axonal fascicles (MB peduncle & Cervical neck): -g_c * V_ext
                #   (negative V_ext depolarizes transmembrane V_m = V_in - V_ext, phase-locking volleys!)
                g_dend_eph = self._eph_g_ld + g_ach_m + g_gaba_m + g_glucl_m
                i_eph_d_m = torch.where(self._eph_is_dend_cleft, g_dend_eph * v_ext_m, torch.zeros_like(v_ext_m))
                i_eph_s_m = torch.where(self._eph_is_axon, -self._eph_g_c * v_ext_m, torch.zeros_like(v_ext_m))

                self._i_eph_d_col.squeeze(1).index_copy_(0, e_idx, i_eph_d_m)
                self._i_eph_s_col.squeeze(1).index_copy_(0, e_idx, i_eph_s_m)

            # 6d. Exact Coupled 2x2 Semi-Implicit Backward-Euler (V_d, V_s) Solve
            g_d_sum = g_d_const + eng.g_ach + eng.g_gaba + eng.g_glucl
            i_d_rev = i_d_const + eng.g_gaba * e_gaba + eng.g_glucl * e_glucl
            g_s_sum = g_s_const + g_na + gk_tot
            i_s_rev = i_s_const + g_na * e_na + gk_tot * e_k

            if has_eph:
                i_d_rev = i_d_rev + self._i_eph_d_col
                i_s_rev = i_s_rev + self._i_eph_s_col

            a11 = 1.0 + inv_cd_sub * g_d_sum
            a22 = 1.0 + inv_cs_sub * g_s_sum
            rhs_d = vd + inv_cd_sub * i_d_rev
            rhs_s = vs + inv_cs_sub * i_s_rev
            inv_det = 1.0 / (a11 * a22 - a12_a21)

            vd_new = ((a22 * rhs_d - a12 * rhs_s) * inv_det).clamp_(-90.0, 55.0)
            vs_new = ((-a21 * rhs_d + a11 * rhs_s) * inv_det).clamp_(-90.0, 55.0)

            self._prev_vs_mV.copy_(vs)
            eng._v_d.copy_(vd_new)
            eng._v_s.copy_(vs_new)

            # 6e. Genuine Action-Potential Crossing, Exact Substep Timestamp & Half-Width Tracking
            above_hw = sp_bool_mask & (vs_new >= ap_hw_v)
            self._ap_above_dur_ms.copy_(
                torch.where(above_hw, self._ap_above_dur_ms + dt_sub, self._ap_above_dur_ms)
            )
            self._ap_cur_peak_mV.copy_(
                torch.where(above_hw, torch.maximum(self._ap_cur_peak_mV, vs_new), self._ap_cur_peak_mV)
            )

            # Genuine upward crossing above ap_detect_v_mv (0.0 mV) with hysteresis below -25 mV
            # Strictly branchless (zero CPU-GPU sync stalls on CUDA!)
            new_ap = (
                sp_bool_mask
                & (~self._ap_triggered)
                & (self._prev_vs_mV < ap_det_v)
                & (vs_new >= ap_det_v)
            )
            self._ap_triggered.logical_or_(new_ap)
            first_in_ms = new_ap & (~self._sp_1ms_bool)
            t_sub_ms = float(k) * dt_sub
            self._last_spike_offset_col.masked_fill_(first_in_ms, t_sub_ms)
            self._sp_1ms_bool.logical_or_(new_ap)
            new_ap_f = new_ap.to(dtype=torch.float32)
            eng.g_bk.addcmul_(new_ap_f, eng.dg_bk)
            eng.g_dsk.addcmul_(new_ap_f, eng.dg_dsk)
            eng.g_kcnq.addcmul_(new_ap_f, eng.dg_kcnq)

            # Update live peak telemetry as soon as AP crests (even if repolarization spans 1 ms boundary)
            cresting = self._ap_triggered & (vs_new < self._prev_vs_mV)
            self._last_ap_peak_col.copy_(
                torch.where(cresting, self._ap_cur_peak_mV, self._last_ap_peak_col)
            )

            # Finalize AP half-width & presynaptic Ca2+ factor upon repolarizing below -25 mV
            finished_ap = self._ap_triggered & (~above_hw)
            self._last_ap_peak_col.copy_(
                torch.where(finished_ap, self._ap_cur_peak_mV, self._last_ap_peak_col)
            )
            self._last_ap_halfwidth_col.copy_(
                torch.where(finished_ap, self._ap_above_dur_ms, self._last_ap_halfwidth_col)
            )
            ca_new = (self._ap_above_dur_ms * inv_hw_ref).clamp_min(0.1).pow(ap_ca_exp).clamp(
                ap_ca_min, ap_ca_max
            )
            self._ap_ca_factor_col.copy_(torch.where(finished_ap, ca_new, self._ap_ca_factor_col))
            self._ap_triggered.masked_fill_(finished_ap, False)

            # Clear subthreshold excursion accumulators when below -25 mV without triggering an AP
            reset_excursion = (~above_hw) & (~self._ap_triggered)
            self._ap_above_dur_ms.masked_fill_(reset_excursion, 0.0)
            self._ap_cur_peak_mV.copy_(
                torch.where(reset_excursion, vs_new, self._ap_cur_peak_mV)
            )

        # Keep engine.ref cleanly decayed (HH refractoriness is biophysical via h_na + Kv)
        eng.ref.sub_(1.0).clamp_(min=0.0)

        # 7. Publish 1 ms spike vector (strictly 0 on graded neurons)
        sp = self._sp_1ms_bool & sp_bool_mask
        self._sp_1ms_f.copy_(sp.to(dtype=torch.float32))
        eng._last_spikes_col.copy_(self._sp_1ms_f)

        # 8. Presynaptic STP modulated by AP-width Ca2+ factor + Graded Vesicular Release
        if eng.enable_stp:
            eng.x_stp.sub_(1.0).mul_(eng.q_rec_stp).add_(1.0)
            eng.u_stp.sub_(eng.u_stp_0).mul_(eng.q_fac_stp).add_(eng.u_stp_0)
            u_plus = torch.where(
                eng.has_fac_stp,
                eng.u_stp + eng.u_stp_0 * (1.0 - eng.u_stp),
                eng.u_stp_0,
            )
            sp_eff = self._sp_1ms_f * self._ap_ca_factor_col * (u_plus * eng.x_stp * eng.inv_u_stp_0)
            eng.u_stp.copy_(torch.where(sp, u_plus, eng.u_stp))
            eng.x_stp.copy_(torch.where(sp, eng.x_stp * (1.0 - u_plus), eng.x_stp))
        else:
            sp_eff = self._sp_1ms_f * self._ap_ca_factor_col

        r_grade = torch.where(
            eng.is_graded_bool,
            eng.grade_gain
            * (torch.sigmoid((eng._v_d - eng.grade_v_half) * eng.grade_inv_k) - eng.grade_r_rest).clamp_min(0.0),
            torch.zeros_like(eng._v_d),
        )
        eng._graded_release_col.copy_(r_grade)
        a_eff = torch.where(eng.is_graded_bool, r_grade, sp_eff)

        # 9. Shift D-ms contiguous delay stack
        for b in range(d_bins - 1, 0, -1):
            eng.sp_stack[b * n : (b + 1) * n].copy_(eng.sp_stack[(b - 1) * n : b * n])
        eng.sp_stack[:n].copy_(a_eff)

        # 10. Update KC mAChR-B slow GIRK K+ trace
        if eng.enable_machrb and eng.n_kc > 0:
            eng._sp_kc_col.copy_(self._sp_1ms_f.index_select(0, eng.kc_i))
            eng.gk_machrb.mul_(eng.q_machrb).add_(torch.sparse.mm(eng.w_machrb_gpu, eng._sp_kc_col))

        # 11. Update wireless GPCR pools from live spikes
        if eng.enable_neuromodulators:
            sp_1d = eng.last_spikes

            def _upd(c_t: torch.Tensor, q_c: float, src: torch.Tensor) -> None:
                c_t.mul_(q_c)
                if src.numel() > 0:
                    c_t.add_(sp_1d.index_select(0, src).mean(), alpha=0.05)

            _upd(eng.c_oa_vuma1, eng.q_oa_vuma1, eng.oa_vuma1_src)
            _upd(eng.c_oa_optic, eng.q_oa_optic, eng.oa_optic_src)
            _upd(eng.c_5ht_al, eng.q_5ht_al, eng.s5ht_al_src)
            _upd(eng.c_5ht_cx, eng.q_5ht_cx, eng.s5ht_cx_src)
            _upd(eng.c_da_cx, eng.q_da_cx, eng.da_cx_src)
            _upd(eng.c_da_ppl2, eng.q_da_ppl2, eng.da_ppl2_src)

        # 12. Update EPG compass trace & cumulative spike counts
        if eng._epg_idx_t.numel() > 0:
            eng._epg_trace.mul_(eng.q_epg_rate).add_(eng.last_spikes.index_select(0, eng._epg_idx_t))
        eng.sp_cnt.add_(sp.to(dtype=torch.int32))

        # 13. Clear external buffers for next step
        if eng._has_ext_input:
            eng._ext_ge.zero_()
            eng._ext_gi.zero_()
            eng._ext_i_d_pA.zero_()
            eng._ext_i_s_pA.zero_()
            eng._has_ext_input = False

        eng.sim_time_ms += eng.dt_ms

        # 14. Optional live 5-Zone Mushroom Body plasticity update
        if mb_plasticity is not None:
            mb_plasticity.step_1ms(eng)

        return eng.last_spikes

    # -----------------------------------------------------------------------
    # Telemetry & Summary API
    # -----------------------------------------------------------------------
    def fascicle_summary(self) -> dict[str, Any]:
        """Return structured summary of all O(N) biological ephaptic compartments."""
        if self.n_fascicles > 0:
            v_min = float(self._v_ext_fasc.min().item())
            v_max = float(self._v_ext_fasc.max().item())
            v_abs_max = float(self._v_ext_fasc.abs().max().item())
        else:
            v_min = 0.0
            v_max = 0.0
            v_abs_max = 0.0

        return {
            "enabled": bool(self.enable_ephaptic),
            "substeps": int(self.substeps),
            "dt_sub_ms": float(self.dt_sub_ms),
            "total_fascicles": int(self.n_fascicles),
            "total_coupled_neurons": int(self._eph_neuron_idx.numel()),
            "structures": {
                "olfactory_sensilla": {
                    "n_fascicles": len(self._sensillum_names),
                    "n_neurons": int(self._n_sensillum_neurons),
                    "names": list(self._sensillum_names),
                },
                "lamina_cartridges": {
                    "n_fascicles": int(self._n_lamina_cartridges),
                    "n_neurons": int(self._n_lamina_neurons),
                },
                "axon_bundles": {
                    "n_fascicles": len(self._axon_bundle_names),
                    "n_neurons": int(self._n_axon_neurons),
                    "names": list(self._axon_bundle_names),
                },
            },
            "v_ext_min_mV": v_min,
            "v_ext_max_mV": v_max,
            "v_ext_abs_max_mV": v_abs_max,
        }

    # -----------------------------------------------------------------------
    # Zero-Drift Pickle-Free Serialization
    # -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Serialize complete HH gating, AP telemetry, ephaptic, and engine state (0.0 drift)."""
        tensor_keys = (
            "m_na",
            "h_na",
            "n_kv",
            "h_kv",
            "_ap_above_dur_ms",
            "_ap_cur_peak_mV",
            "_ap_triggered",
            "_prev_vs_mV",
            "_last_ap_peak_col",
            "_last_ap_halfwidth_col",
            "_last_spike_offset_col",
            "_ap_ca_factor_col",
            "_v_ext_col",
            "_v_ext_fasc",
        )
        return {
            "num_neurons": int(self.num_neurons),
            "substeps": int(self.substeps),
            "dt_sub_ms": float(self.dt_sub_ms),
            "enable_ephaptic": bool(self.enable_ephaptic),
            "n_fascicles": int(self.n_fascicles),
            "tensors": {k: getattr(self, k).detach().cpu().clone() for k in tensor_keys},
            "engine_state": self.engine.state_dict(),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete HH gating, AP telemetry, ephaptic, and engine state with 0.0 drift."""
        if int(state["num_neurons"]) != self.num_neurons:
            raise ValueError(
                f"State neuron count mismatch: state has {state['num_neurons']}, solver has {self.num_neurons}"
            )
        if int(state["n_fascicles"]) != self.n_fascicles:
            raise ValueError(
                f"State fascicle count mismatch: state has {state['n_fascicles']}, solver has {self.n_fascicles}"
            )
        for k, val in state["tensors"].items():
            getattr(self, k).copy_(val.to(device=self.device))
        self.enable_ephaptic = bool(state["enable_ephaptic"])
        if "engine_state" in state and self.engine is not None:
            self.engine.load_state_dict(state["engine_state"])
