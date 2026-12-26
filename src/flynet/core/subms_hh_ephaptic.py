"""Sub-Millisecond (25 us) Unipolar Hodgkin-Huxley & Ephaptic Electric-Field Solver for FlyNet (v2.0).

Replaces 1.0 ms threshold-and-reset spiking on `MaleCNSEngine` with:
  1. Unconditionally stable Rush-Larsen `Para` (`DmNav`) fast Na+ + `Shab/Shaw`
     delayed-rectifier K+ (`Kv`) action-potential waveform dynamics on the compact
     distal Spike Initiation Zone (`V_siz`, `0.45..3.2 pF`), coupled via exact
     Schur elimination to the primary dendritic trunk (`V_dend`), passive cell body
     (`V_soma` via `g_cbf`), and optional `B = 4` `MultiBranchDendriticTree` at
     `dt_sub = 1.0 / substeps` (default `40` -> `25 us`; Gunay et al. *J. Neurosci.* 2015).
  2. Substep-resolved rectifying `ShakB(N+16)/ShakB(L)` electrical transmission
     (`DNp01 -> TTMn / PSI` evaluated at every `25 us` substep on `V_siz`) plus all
     v2.0 active subthreshold currents (`Shal`, `Shab`, `I_NaP`, `Ca-alpha1T`,
     `Dmca1D`, `DmIh`, `Atpalpha` electrogenic pump sAHP, dynamic `E_Cl`).
  3. Strictly `O(N)` biological ephaptic electric-field coupling across:
     - A. All 20 multi-neuron antennal & maxillary-palp olfactory sensilla
          (`ab1..ab10, at4, ai2, ai3, ac1..ac4, pb1..pb3`; Couto et al. 2005;
          Su et al. *Nature* 2012; Zhang et al. *Nat. Commun.* 2019; Task et al. 2022)
     - B. Optic-lobe lamina cartridges (`R1-R6 + L1/L2/L3`, incl. `GluCla`; Weckstrom & Laughlin 2010)
     - C. Fasciculated white-matter axon bundles (`MB` peduncle & cervical `DN` neck tracts; Anastassiou 2011)
"""
from __future__ import annotations

import math
from typing import Any, Final

import numpy as np
import torch

from flynet.core.malecns_engine import MaleCNSEngine

# Complete biologically grounded Drosophila co-housed olfactory sensilla (Couto et al. 2005; Su et al. 2012; Task et al. 2022)
# Ordered (Large-A dominant -> Small-B..D subordinate) per sensillum; solitary at1 (DA1) & ai1 (VA6l) excluded!
OLFACTORY_SENSILLA_MAP: Final[dict[str, tuple[str, ...]]] = {
    "ab1": ("DM1", "VA2", "V", "DL1"),
    "ab2": ("DM4", "DM5"),
    "ab3": ("DM2", "VM5d"),
    "ab4": ("DL5", "DA2"),
    "ab5": ("VA6", "DM3"),
    "ab6": ("VA5", "DC2"),
    "ab7": ("VM5v", "VC4"),
    "ab8": ("VM2", "VM3"),
    "ab9": ("VA3", "D"),
    "ab10": ("DL4", "DM6"),
    "at4": ("VA1v", "VA1d", "DL3"),
    "ai2": ("DC3", "DA3"),
    "ai3": ("DC1", "DA4m", "DA4l"),
    "ac1": ("VL2p", "VL1", "VM6v"),
    "ac2": ("DP1l", "VL1", "VC5"),
    "ac3": ("DL2d", "DL2v", "VC3"),
    "ac4": ("VL2a", "VL1", "VM4"),
    "pb1": ("VM7d", "VC2"),
    "pb2": ("VC1", "VA7l"),
    "pb3": ("VM7v", "VA4"),
}

_STRUCT_SENSILLUM: Final[int] = 0
_STRUCT_LAMINA_CARTRIDGE: Final[int] = 1
_STRUCT_AXON_BUNDLE: Final[int] = 2

SUBMS_HH_DEFAULTS: Final[dict[str, float]] = {
    "e_na_mv": 55.0,
    "e_k_mv": -80.0,
    "rho_na_ns_per_pf": 62.0,
    "rho_kv_ns_per_pf": 44.0,
    "na_v_half_m_mv": -29.8,
    "na_k_m_mv": 4.0,
    "na_tau_m_min_ms": 0.035,
    "na_tau_m_span_ms": 0.16,
    "na_tau_m_v_mv": -30.0,
    "na_tau_m_k_mv": 8.0,
    "na_v_half_h_mv": -39.5,
    "na_k_h_mv": 5.5,
    "na_tau_h_min_ms": 0.22,
    "na_tau_h_span_ms": 2.20,
    "na_tau_h_v_mv": -34.0,
    "na_tau_h_k_mv": 6.0,
    "kv_v_half_n_mv": -24.5,
    "kv_k_n_mv": 7.5,
    "kv_tau_n_min_ms": 0.20,
    "kv_tau_n_span_ms": 1.90,
    "kv_tau_n_v_mv": -22.0,
    "kv_tau_n_k_mv": 10.0,
    "kv_h_floor": 0.20,
    "kv_v_half_h_mv": -15.0,
    "kv_k_h_mv": 6.5,
    "kv_tau_h_min_ms": 0.45,
    "kv_tau_h_span_ms": 80.0,
    "kv_tau_h_v_mv": -15.0,
    "kv_tau_h_k_mv": 6.0,
    "ap_detect_v_mv": 0.0,
    "ap_halfwidth_v_mv": -25.0,
    "ap_hw_ref_ms": 0.48,
    "ap_ca_exp": 1.45,
    "ap_ca_min": 0.80,
    "ap_ca_max": 1.45,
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
    """Sub-millisecond (25 us) Unipolar 3-Compartment Hodgkin-Huxley `Para`/`Kv` + `O(N)` Ephaptic Solver."""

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
        dt_sub = self.dt_sub_ms

        self.e_na: float = float(p["e_na_mv"])
        self.e_k: float = float(p["e_k_mv"])
        self.ap_detect_v_mv: float = float(p["ap_detect_v_mv"])
        self.ap_halfwidth_v_mv: float = float(p["ap_halfwidth_v_mv"])
        self.ap_hw_ref_ms: float = float(p["ap_hw_ref_ms"])
        self.ap_ca_exp: float = float(p["ap_ca_exp"])
        self.ap_ca_min: float = float(p["ap_ca_min"])
        self.ap_ca_max: float = float(p["ap_ca_max"])

        self.c_d: torch.Tensor = engine.c_d.clone()
        self.c_s: torch.Tensor = engine.c_s.clone()
        self.inv_cd_sub: torch.Tensor = engine.inv_cd / float(self.substeps)
        self.inv_cd_trunk_sub: torch.Tensor = engine.inv_cd_trunk / float(self.substeps)
        self.inv_cs_sub: torch.Tensor = engine.inv_cs / float(self.substeps)
        self.inv_csoma_sub: torch.Tensor = engine.inv_csoma / float(self.substeps)

        self.q_ach_sub: float = math.exp(-dt_sub / float(engine.params["tau_ach_ms"]))
        self.q_gaba_vec_sub: torch.Tensor = torch.exp(-dt_sub / engine.tau_gaba_vec)
        self.q_glucl_sub: float = math.exp(-dt_sub / float(engine.params["tau_glucl_ms"]))
        self.q_ma_sub: float = math.exp(-dt_sub / float(engine.params["tau_ma_ms"]))
        self.q_ha_sub: float = math.exp(-dt_sub / float(engine.params["tau_ha_ms"]))
        self.q_shab_sub: float = math.exp(-dt_sub / float(engine.params["tau_shab_ms"]))
        self.q_nap_sub: float = math.exp(-dt_sub / float(engine.params["tau_nap_ms"]))
        self.q_cat_m_sub: float = math.exp(-dt_sub / float(engine.params["tau_cat_m_ms"]))
        self.q_cat_h_sub: float = math.exp(-dt_sub / float(engine.params["tau_cat_h_ms"]))
        self.q_cal_sub: float = math.exp(-dt_sub / float(engine.params["tau_cal_ms"]))
        self.q_ih_sub: float = math.exp(-dt_sub / float(engine.params["tau_ih_ms"]))
        self.q_bk_sub: float = math.exp(-dt_sub / float(engine.params["tau_bk_ms"]))
        self.q_dsk_sub: float = math.exp(-dt_sub / float(engine.params["tau_dsk_ms"]))
        self.q_kcnq_sub: float = math.exp(-dt_sub / float(engine.params["tau_kcnq_ms"]))
        self.q_shk_m_sub: float = math.exp(-dt_sub / float(engine.params.get("tau_shk_m_ms", 0.45)))
        self.q_shk_h_sub: float = math.exp(-dt_sub / float(engine.params.get("tau_shk_h_ms", 4.5)))
        self.q_cal_ax_sub: float = math.exp(-dt_sub / 0.45)
        self.q_bk_nano_sub: float = math.exp(-dt_sub / 0.26)

        self._tri_scale_ach: float = (
            1.0 if self.substeps == 1 else (1.0 - self.q_ach_sub) / max(1e-9, 1.0 - engine.q_ach)
        )
        self._tri_scale_gaba_vec: torch.Tensor = (
            torch.ones_like(self.q_gaba_vec_sub)
            if self.substeps == 1
            else (1.0 - self.q_gaba_vec_sub) / torch.clamp(1.0 - engine.q_gaba_vec, min=1e-9)
        )
        self._tri_scale_glucl: float = (
            1.0 if self.substeps == 1 else (1.0 - self.q_glucl_sub) / max(1e-9, 1.0 - engine.q_glucl)
        )

        # Capacitance-matched Para (DmNav) & Shab/Shaw (Kv) maximal conductances on compact distal SIZ `c_s`!
        # Ensure SIZ active conductances dominate dendrite->SIZ coupling `g_c` so distal APs crest > +10 mV cleanly.
        sp_mask_f = engine.is_spiking_bool.to(dtype=torch.float32)
        c_siz_eff = torch.maximum(self.c_s, 0.85 * engine._g_c_base)
        self._gbar_na_base: torch.Tensor = sp_mask_f * (float(p["rho_na_ns_per_pf"]) * c_siz_eff)
        self.gbar_na: torch.Tensor = self._gbar_na_base.clone()
        self.gbar_kv: torch.Tensor = sp_mask_f * (float(p["rho_kv_ns_per_pf"]) * c_siz_eff)
        self._v_shift: torch.Tensor = torch.where(
            engine.is_spiking_bool,
            (engine.v_th - (-45.0)).clamp(-8.0, 8.0),
            torch.zeros_like(engine.v_th),
        )

        self._build_ephaptic_fascicles(engine)
        self._alloc_buffers()
        self.reset_state()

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
        # Asymmetric morphometric extracellular current emission weights (Large-A 1.35x vs Small-B..D 0.72x; Zhang 2019)
        eph_emit_w_np = np.ones(n, dtype=np.float32)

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

        # --- Structure A: All 20 Co-housed Olfactory Sensilla with Asymmetric A > B Morphometry (Zhang et al. 2019) ---
        gmap = engine.get_orn_glomerulus_map()
        r_sens_base = float(p["sensillum_r_gohm"])
        tau_sens = float(p["sensillum_tau_ms"])
        clip_sens = float(p["sensillum_v_clip_mv"])

        for sens_name, glom_tuple in OLFACTORY_SENSILLA_MAP.items():
            k_classes = len(glom_tuple)
            for side_code in ("L", "R"):
                members: list[int] = []
                for rank_idx, gname in enumerate(glom_tuple):
                    idx_arr = gmap.get(gname)
                    if idx_arr is None or len(idx_arr) == 0:
                        continue
                    w_morph = 1.38 if rank_idx == 0 else (0.82 if rank_idx == 1 else 0.65)
                    for idx in idx_arr:
                        ii = int(idx)
                        if engine.sides[ii] == side_code and fasc_id_np[ii] < 0:
                            members.append(ii)
                            eph_emit_w_np[ii] = w_morph
                if len(members) >= 2:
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
                r_eff = r_lam_base * (9.0 / float(max(2, len(members))))
                fname = f"lamina_{side_code}_{h1_i}_{h2_i}"
                if _add_fascicle(fname, members, _STRUCT_LAMINA_CARTRIDGE, r_eff, tau_lam, clip_lam):
                    n_lamina_cartridges += 1
                    n_lamina_neurons += fasc_sizes[-1]

        # --- Structure C: Tightly Fasciculated White-Matter Axon Bundles (Anastassiou et al. 2011) ---
        r_axon_base = float(p["axon_r_gohm"])
        tau_axon = float(p["axon_tau_ms"])
        clip_axon = float(p["axon_v_clip_mv"])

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
        self._eph_emit_w: torch.Tensor = torch.from_numpy(eph_emit_w_np[coupled_idx_np]).to(device=dev, dtype=torch.float32)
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

        if self._eph_neuron_idx.numel() > 0:
            self._eph_g_ld: torch.Tensor = engine.g_ld.squeeze(1).index_select(0, self._eph_neuron_idx)
            self._eph_g_c: torch.Tensor = engine.g_c.squeeze(1).index_select(0, self._eph_neuron_idx)
        else:
            self._eph_g_ld = torch.zeros(0, dtype=torch.float32, device=dev)
            self._eph_g_c = torch.zeros(0, dtype=torch.float32, device=dev)

    def _alloc_buffers(self) -> None:
        n = self.num_neurons
        dev = self.device

        self.m_na = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.h_na = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.n_kv = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.h_kv = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self.m_cal_ax = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.m_bk_hh = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self._ap_above_dur_ms = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ap_cur_peak_mV = torch.full((n, 1), -85.0, dtype=torch.float32, device=dev)
        self._ap_triggered = torch.zeros((n, 1), dtype=torch.bool, device=dev)
        self._prev_vs_mV = torch.zeros((n, 1), dtype=torch.float32, device=dev)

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

        self._v_ext_fasc = torch.zeros(self.n_fascicles, dtype=torch.float32, device=dev)
        self._i_fasc_buf = torch.zeros(self.n_fascicles, dtype=torch.float32, device=dev)
        self._i_eph_d_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._i_eph_s_col = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        self._sp_1ms_bool = torch.zeros((n, 1), dtype=torch.bool, device=dev)
        self._sp_1ms_f = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_ach_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_gaba_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._tri_glucl_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._igap_s_rect_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self._ggap_s_rect_sub = torch.zeros((n, 1), dtype=torch.float32, device=dev)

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
        self.m_cal_ax.copy_(torch.where(sp_m, torch.sigmoid((v_rest - (-28.0)) / 5.2), torch.zeros_like(v_rest)))
        self.m_bk_hh.copy_(torch.where(sp_m, torch.sigmoid((v_rest - (-12.0)) / 6.8), torch.zeros_like(v_rest)))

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

    @torch.no_grad()
    def step_1ms_with_substeps(
        self,
        engine: MaleCNSEngine | None = None,
        mb_plasticity: Any = None,
    ) -> torch.Tensor:
        """Advance `MaleCNSEngine` by 1.0 ms using `substeps` unipolar 3-comp HH + ephaptic substeps."""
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
        tree_active = bool(eng._tree_active_this_step and (eng._dendrite_tree is not None))

        # 1. Synaptic propagation (respecting MultiBranchDendriticTree Schur star-tree elimination!)
        if tree_active:
            self._tri_ach_sub.copy_(eng._ext_ge if eng._has_ext_input else torch.zeros_like(eng._ext_ge)).mul_(self._tri_scale_ach)
            self._tri_gaba_sub.copy_(eng._ext_gi if eng._has_ext_input else torch.zeros_like(eng._ext_gi)).mul_(self._tri_scale_gaba_vec)
            self._tri_glucl_sub.zero_()
            tri_ach, tri_gaba, tri_glucl = eng._tree_d_ach, eng._tree_d_gaba, eng._tree_d_glucl
            inv_cd_sub = self.inv_cd_trunk_sub
            g_ld_eff = eng.g_ld_trunk
            g_ld_el_eff = eng.g_ld_el_trunk
        else:
            tri = torch.sparse.mm(eng.w_tri_gpu, eng.sp_stack)
            tri_ach, tri_gaba, tri_glucl = tri[:n], tri[n : 2 * n], tri[2 * n :]
            self._tri_ach_sub.copy_(tri_ach)
            self._tri_gaba_sub.copy_(tri_gaba)
            self._tri_glucl_sub.copy_(tri_glucl)
            if eng._has_ext_input:
                self._tri_ach_sub.add_(eng._ext_ge)
                self._tri_gaba_sub.add_(eng._ext_gi)
            self._tri_ach_sub.mul_(self._tri_scale_ach)
            self._tri_gaba_sub.mul_(self._tri_scale_gaba_vec)
            self._tri_glucl_sub.mul_(self._tri_scale_glucl)
            inv_cd_sub = self.inv_cd_sub
            g_ld_eff = eng.g_ld
            g_ld_el_eff = eng.g_ld_el

        # 2. OU miniature synaptic conductance background
        if eng.enable_ou_noise:
            eng._xi_e.normal_(generator=eng.gen)
            eng._xi_i.normal_(generator=eng.gen)
            eng.ge_bg.mul_(eng.q_bg).add_(eng.ou_drift_e).addcmul_(eng.ou_std_e, eng._xi_e).clamp_(min=0.0)
            eng.gi_bg.mul_(eng.q_bg).add_(eng.ou_drift_i).addcmul_(eng.ou_std_i, eng._xi_i).clamp_(min=0.0)

        # 3-4. Slow metabotropic receptors, signed GPCRs, mAChR-B & axo-axonic bouton gates
        eng._prepare_modulators_and_metabotropic(tri_ach, tri_gaba, tri_glucl)

        # 5. Dynamic Nernst Cl- & K+ reversals + Electrogenic Na+/K+-ATPase pump sAHP + Ectotherm Q10
        q10 = float(getattr(eng, "q10_kin", 1.0))
        e_glucl_i = -eng.nernst_rtf * torch.log(100.0 / torch.clamp(eng.cl_i, 1.5, 45.0))
        e_gaba_i = -eng.nernst_rtf * torch.log(100.0 / torch.clamp(eng.cl_i + 0.95, 2.0, 46.0))
        eng.e_gaba_vec.copy_(e_gaba_i)
        eng.e_glucl_vec.copy_(e_glucl_i)
        k_ext_clamped = torch.clamp(eng.k_ext_neuron_mM, 2.5, 45.0)
        de_k_vec = eng.nernst_rtf * torch.log(k_ext_clamped * (1.0 / 4.5))
        e_k_vec = self.e_k + de_k_vec

        na3 = eng.na_i * eng.na_i * eng.na_i
        i_pump_out = eng.ipump_max * torch.clamp(na3 / (na3 + eng.na_k3) - eng.na_phi_rest, min=0.0)
        ca_ex = torch.clamp(eng.ca_i - eng.ca_i_rest, min=0.0)
        g_dsk_ca = 0.35 * eng.dg_dsk * ((ca_ex * ca_ex) / (0.30 + ca_ex * ca_ex))

        # 6. Ohmic + Dendritic Rectifying Gap Junctions (SIZ rectifying gap junctions run inside 25 us loop!)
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

        ge_base = eng.ge_bg + eng.g_tonic + eng._ge_mod
        g_d_const = g_ld_eff + ge_base + eng.gi_bg + eng._ggap_d_tot + eng.g_c
        i_d_const = g_ld_el_eff + 0.55 * g_ld_eff * de_k_vec + eng.gi_bg * e_gaba_i + eng._igap_d - 0.40 * i_pump_out
        # Synchronize Pumilio -> Para dynamic gbar_na & threshold shift _v_shift from engine
        self.gbar_na.copy_(self._gbar_na_base * eng.s_para)
        self._v_shift.copy_(
            torch.where(eng.is_spiking_bool, (eng.v_th - (-45.0)).clamp(-8.0, 8.0), torch.zeros_like(eng.v_th))
        )

        g_s_const = eng.g_ls + eng._ggap_s_tot + eng.g_c
        i_s_const = eng.g_ls_el + 0.60 * eng.g_ls * de_k_vec + eng._igap_s - 0.60 * i_pump_out
        i_soma_rhs_const = eng.g_lsoma_el
        if eng._has_ext_input:
            i_d_const = i_d_const + eng._ext_i_d_pA
            i_s_const = i_s_const + eng._ext_i_s_pA
            i_soma_rhs_const = i_soma_rhs_const + eng._ext_i_soma_pA

        inv_denom_soma = 1.0 / (1.0 + self.inv_csoma_sub * (eng.g_lsoma + eng.g_cbf))
        beta_soma = (self.inv_csoma_sub * eng.g_cbf) * inv_denom_soma
        g_soma_eff = eng.g_cbf * (1.0 - beta_soma)
        g_d_const = g_d_const + g_soma_eff

        has_eph = self.enable_ephaptic and self.n_fascicles > 0 and self._eph_neuron_idx.numel() > 0
        if not has_eph:
            self._v_ext_fasc.zero_()
            self._v_ext_col.zero_()
            self._i_eph_d_col.zero_()
            self._i_eph_s_col.zero_()

        self._sp_1ms_bool.zero_()
        self._last_spike_offset_col.fill_(-1.0)

        e_na = self.e_na
        e_k = e_k_vec
        dt_sub_kin = dt_sub * q10
        if abs(q10 - 1.0) > 1e-3:
            q_ach_s = self.q_ach_sub ** q10
            q_gaba_s = self.q_gaba_vec_sub.pow(q10)
            q_glucl_s = self.q_glucl_sub ** q10
            q_ma_s = self.q_ma_sub ** q10
            q_ha_s = self.q_ha_sub ** q10
            q_shab_s = self.q_shab_sub ** q10
            q_nap_s = self.q_nap_sub ** q10
            q_cat_m_s = self.q_cat_m_sub ** q10
            q_cat_h_s = self.q_cat_h_sub ** q10
            q_cal_s = self.q_cal_sub ** q10
            q_ih_s = self.q_ih_sub ** q10
            q_bk_s = self.q_bk_sub ** q10
            q_dsk_s = self.q_dsk_sub ** q10
            q_kcnq_s = self.q_kcnq_sub ** q10
            q_shk_m_s = self.q_shk_m_sub ** q10
            q_shk_h_s = self.q_shk_h_sub ** q10
            q_cal_ax_s = self.q_cal_ax_sub ** q10
            q_bk_nano_s = self.q_bk_nano_sub ** q10
        else:
            q_ach_s = self.q_ach_sub
            q_gaba_s = self.q_gaba_vec_sub
            q_glucl_s = self.q_glucl_sub
            q_ma_s = self.q_ma_sub
            q_ha_s = self.q_ha_sub
            q_shab_s = self.q_shab_sub
            q_nap_s = self.q_nap_sub
            q_cat_m_s = self.q_cat_m_sub
            q_cat_h_s = self.q_cat_h_sub
            q_cal_s = self.q_cal_sub
            q_ih_s = self.q_ih_sub
            q_bk_s = self.q_bk_sub
            q_dsk_s = self.q_dsk_sub
            q_kcnq_s = self.q_kcnq_sub
            q_shk_m_s = self.q_shk_m_sub
            q_shk_h_s = self.q_shk_h_sub
            q_cal_ax_s = self.q_cal_ax_sub
            q_bk_nano_s = self.q_bk_nano_sub
        trunk_scale = eng._tree_trunk_frac if tree_active else 1.0
        e_ca = eng.e_ca
        e_h = eng.e_h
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
        inv_cs_sub = self.inv_cs_sub
        g_c = eng.g_c
        a12 = -inv_cd_sub * g_c
        a21 = -inv_cs_sub * g_c
        a12_a21 = a12 * a21
        has_rect_s = eng.enable_gap_junctions and (eng.rect_s_u.numel() > 0)

        br_ach_sum = eng._dendrite_tree.g_ach_branch.sum(dim=1, keepdim=True) if tree_active else None
        br_gaba_sum = eng._dendrite_tree.g_gaba_branch.sum(dim=1, keepdim=True) if tree_active else None
        br_glucl_sum = eng._dendrite_tree.g_glucl_branch.sum(dim=1, keepdim=True) if tree_active else None

        # 7. `substeps` x `25 us` Rush-Larsen HH + Substep Rectifying Gap + Ephaptic + 3-Comp Solve
        for k in range(n_sub):
            if tree_active:
                eng.g_ach_ext.mul_(q_ach_s).add_(self._tri_ach_sub)
                eng.g_gaba_ext.mul_(q_gaba_s).add_(self._tri_gaba_sub)
                g_ach_d = eng.g_ach_ext
                g_gaba_d = eng.g_gaba_ext
                g_glucl_d = self._tri_glucl_sub
                assert br_ach_sum is not None and br_gaba_sum is not None and br_glucl_sum is not None
                eng.g_ach.copy_(br_ach_sum + eng.g_ach_ext)
                eng.g_gaba.copy_(br_gaba_sum + eng.g_gaba_ext)
                eng.g_glucl.copy_(br_glucl_sum)
            else:
                eng.g_ach.mul_(q_ach_s).add_(self._tri_ach_sub)
                eng.g_gaba.mul_(q_gaba_s).add_(self._tri_gaba_sub)
                eng.g_glucl.mul_(q_glucl_s).add_(self._tri_glucl_sub)
                g_ach_d = eng.g_ach
                g_gaba_d = eng.g_gaba
                g_glucl_d = eng.g_glucl

            eng.g_bk.mul_(q_bk_s)
            eng.g_dsk.mul_(q_dsk_s)
            eng.g_kcnq.mul_(q_kcnq_s)

            vs = eng._v_s
            vd = eng._v_d
            v_eff = vs - self._v_shift

            # Substep-resolved SIZ rectifying ShakB gap junctions (DNp01 -> TTMn / PSI!)
            if has_rect_s:
                self._igap_s_rect_sub.zero_()
                self._ggap_s_rect_sub.zero_()
                vs_u = vs.squeeze(1).index_select(0, eng.rect_s_u)
                vs_v = vs.squeeze(1).index_select(0, eng.rect_s_v)
                g_r = eng.rect_s_gmin + eng.rect_s_gspan * torch.sigmoid(
                    (vs_u - vs_v - eng.rect_v_half) * eng.rect_inv_k
                )
                self._igap_s_rect_sub.squeeze(1).index_add_(0, eng.rect_s_v, g_r * vs_u)
                self._igap_s_rect_sub.squeeze(1).index_add_(0, eng.rect_s_u, g_r * vs_v)
                self._ggap_s_rect_sub.squeeze(1).index_add_(0, eng.rect_s_v, g_r)
                self._ggap_s_rect_sub.squeeze(1).index_add_(0, eng.rect_s_u, g_r)

            # Fast SIZ Para (DmNav) & Shab/Shaw Kv Rush-Larsen updates (Q10 temperature-scaled!)
            m_inf = torch.sigmoid((v_eff - na_vh_m) * na_inv_km)
            tau_m = na_tm_min + na_tm_span * torch.sigmoid(-(v_eff - na_tm_v) * na_tm_inv_k)
            self.m_na.sub_(m_inf).mul_(torch.exp(-dt_sub_kin / tau_m)).add_(m_inf)

            h_inf = torch.sigmoid(-(v_eff - na_vh_h) * na_inv_kh)
            tau_h = na_th_min + na_th_span * torch.sigmoid(-(v_eff - na_th_v) * na_th_inv_k)
            self.h_na.sub_(h_inf).mul_(torch.exp(-dt_sub_kin / tau_h)).add_(h_inf)

            n_inf = torch.sigmoid((v_eff - kv_vh_n) * kv_inv_kn)
            tau_n = kv_tn_min + kv_tn_span * torch.sigmoid(-(v_eff - kv_tn_v) * kv_tn_inv_k)
            self.n_kv.sub_(n_inf).mul_(torch.exp(-dt_sub_kin / tau_n)).add_(n_inf)

            hkv_inf = kv_h_floor + kv_h_span * torch.sigmoid(-(v_eff - kv_vh_h) * kv_inv_kh)
            tau_hkv = kv_th_min + kv_th_span * torch.sigmoid(-(v_eff - kv_th_v) * kv_th_inv_k)
            self.h_kv.sub_(hkv_inf).mul_(torch.exp(-dt_sub_kin / tau_hkv)).add_(hkv_inf)

            # Somatodendritic Shal, Shab, Ca-alpha1T, Dmca1D, DmIh & SIZ I_NaP
            ma_inf = torch.sigmoid((vd - eng.shal_v_half_m) * eng.shal_inv_k_m)
            ha_inf = torch.sigmoid(-(vd - eng.shal_v_half_h) * eng.shal_inv_k_h)
            eng.m_a.sub_(ma_inf).mul_(q_ma_s).add_(ma_inf)
            eng.h_a.sub_(ha_inf).mul_(q_ha_s).add_(ha_inf)

            ms_inf = torch.sigmoid((vd - eng.shab_v_half) * eng.shab_inv_k)
            eng.m_shab.sub_(ms_inf).mul_(q_shab_s).add_(ms_inf)

            mn_inf = torch.sigmoid((vs - eng.nap_v_half) * eng.nap_inv_k)
            eng.m_nap.sub_(mn_inf).mul_(q_nap_s).add_(mn_inf)

            mct_inf = torch.sigmoid((vd - eng.cat_v_half_m) * eng.cat_inv_k_m)
            hct_inf = torch.sigmoid(-(vd - eng.cat_v_half_h) * eng.cat_inv_k_h)
            eng.m_cat.sub_(mct_inf).mul_(q_cat_m_s).add_(mct_inf)
            eng.h_cat.sub_(hct_inf).mul_(q_cat_h_s).add_(hct_inf)

            mcl_inf = torch.sigmoid((vd - eng.cal_v_half) * eng.cal_inv_k)
            eng.m_cal.sub_(mcl_inf).mul_(q_cal_s).add_(mcl_inf)

            rh_inf = torch.sigmoid(-(vd - eng.ih_v_half) * eng.ih_inv_k)
            eng.r_ih.sub_(rh_inf).mul_(q_ih_s).add_(rh_inf)

            # Axonal/SIZ Shaker (Kv1) transient A-current + Dmca1D -> Slowpoke (BK) nanodomain fAHP + dSlo2 I_KNa
            mshk_inf = torch.sigmoid((vs - eng.shk_v_half_m) * eng.shk_inv_k_m)
            hshk_inf = eng.shk_h_floor + (1.0 - eng.shk_h_floor) * torch.sigmoid(-(vs - eng.shk_v_half_h) * eng.shk_inv_k_h)
            eng.m_shk.sub_(mshk_inf).mul_(q_shk_m_s).add_(mshk_inf)
            eng.h_shk.sub_(hshk_inf).mul_(q_shk_h_s).add_(hshk_inf)
            g_shaker = eng.gbar_shaker * (eng.m_shk * eng.m_shk * eng.m_shk) * eng.h_shk

            mcal_ax_inf = torch.sigmoid((vs - (-28.0)) * (1.0 / 5.2))
            self.m_cal_ax.sub_(mcal_ax_inf).mul_(q_cal_ax_s).add_(mcal_ax_inf)
            j_ca_ax = (0.25 * eng.gbar_cal) * (self.m_cal_ax * self.m_cal_ax) * torch.clamp(e_ca - vs, min=0.0)
            vh_bk = -12.0 - 24.0 * (j_ca_ax / (j_ca_ax + 3.5))
            mbk_inf = torch.sigmoid((vs - vh_bk) * (1.0 / 6.8))
            self.m_bk_hh.sub_(mbk_inf).mul_(q_bk_nano_s).add_(mbk_inf)
            g_bk_nano = (2.8 * eng.dg_bk) * self.m_bk_hh

            g_nap_cur = eng.gbar_nap * eng.m_nap
            i_nap_sub = g_nap_cur * torch.clamp(e_na - vs, min=0.0)
            na_eff = torch.clamp((eng.na_i - eng.na_i_rest) + eng.kna_nap_micro * i_nap_sub, min=0.0)
            na_eff3 = na_eff * na_eff * na_eff
            g_kna = eng.gbar_kna * (na_eff3 / (eng.kna_k3 + na_eff3))

            g_na = self.gbar_na * (self.m_na * self.m_na * self.m_na) * self.h_na + g_nap_cur
            n2 = self.n_kv * self.n_kv
            g_kv = self.gbar_kv * (n2 * n2) * self.h_kv
            g_a = (trunk_scale * eng.gbar_a) * (eng.m_a * eng.m_a * eng.m_a) * eng.h_a
            g_shab = eng.gbar_shab * (eng.m_shab * eng.m_shab)
            g_cat = eng.gbar_cat * (eng.m_cat * eng.m_cat) * eng.h_cat
            g_cal = (trunk_scale * eng.gbar_cal) * (eng.m_cal * eng.m_cal)
            g_ca_tot = g_cat + g_cal
            g_ih = eng.gbar_ih * eng.r_ih

            gk_d = g_a + g_shab + 0.30 * g_kna + (trunk_scale * eng._gk_dend_mod)
            gk_s = g_kv + g_shaker + g_bk_nano + 0.70 * g_kna + eng.g_bk + eng.g_dsk + g_dsk_ca + eng.g_kcnq + eng._gk_extra

            # O(M <= N) Biological Ephaptic Extracellular Field Coupling
            if has_eph:
                e_idx = self._eph_neuron_idx
                vd_m = vd.squeeze(1).index_select(0, e_idx)
                vs_m = vs.squeeze(1).index_select(0, e_idx)
                g_ach_m = eng.g_ach.squeeze(1).index_select(0, e_idx)
                g_gaba_m = eng.g_gaba.squeeze(1).index_select(0, e_idx)
                g_glucl_m = eng.g_glucl.squeeze(1).index_select(0, e_idx)
                e_gaba_m = e_gaba_i.squeeze(1).index_select(0, e_idx)
                e_glucl_m = e_glucl_i.squeeze(1).index_select(0, e_idx)
                g_na_m = g_na.squeeze(1).index_select(0, e_idx)
                g_kv_m = g_kv.squeeze(1).index_select(0, e_idx)

                if eng._has_ext_input:
                    i_ext_d_m = eng._ext_i_d_pA.squeeze(1).index_select(0, e_idx)
                    i_ext_s_m = eng._ext_i_s_pA.squeeze(1).index_select(0, e_idx)
                else:
                    i_ext_d_m = torch.zeros_like(vd_m)
                    i_ext_s_m = torch.zeros_like(vs_m)

                i_sens_in = self._eph_emit_w * (
                    g_ach_m * (0.0 - vd_m).clamp_min(0.0)
                    + i_ext_d_m
                    + i_ext_s_m
                    + 0.10 * g_na_m * (e_na - vs_m).clamp_min(0.0)
                    + g_gaba_m * (e_gaba_m - vd_m)
                    + g_glucl_m * (e_glucl_m - vd_m)
                )
                # Include GluCla in lamina cartridge extracellular current balance!
                i_lam_in = g_ach_m * (-vd_m) + i_ext_d_m + g_gaba_m * (e_gaba_m - vd_m) + g_glucl_m * (e_glucl_m - vd_m)
                e_k_m = e_k.squeeze(1).index_select(0, e_idx)
                i_axon_in = g_na_m * (e_na - vs_m) + g_kv_m * (e_k_m - vs_m)

                i_in_m = torch.where(
                    self._eph_is_sens,
                    i_sens_in,
                    torch.where(self._eph_is_lam, i_lam_in, i_axon_in),
                )

                self._i_fasc_buf.zero_()
                self._i_fasc_buf.index_add_(0, self._eph_fasc_idx, i_in_m)
                v_ext_tgt = (-self._fasc_r_eff * self._i_fasc_buf).clamp(-self._fasc_v_clip, self._fasc_v_clip)
                self._v_ext_fasc.sub_(v_ext_tgt).mul_(self._fasc_q_ext).add_(v_ext_tgt)

                v_ext_m = self._v_ext_fasc.index_select(0, self._eph_fasc_idx)
                self._v_ext_col.squeeze(1).index_copy_(0, e_idx, v_ext_m)

                g_dend_eph = self._eph_g_ld + g_ach_m + g_gaba_m + g_glucl_m
                i_eph_d_m = torch.where(self._eph_is_dend_cleft, g_dend_eph * v_ext_m, torch.zeros_like(v_ext_m))
                i_eph_s_m = torch.where(self._eph_is_axon, -self._eph_g_c * v_ext_m, torch.zeros_like(v_ext_m))

                self._i_eph_d_col.squeeze(1).index_copy_(0, e_idx, i_eph_d_m)
                self._i_eph_s_col.squeeze(1).index_copy_(0, e_idx, i_eph_s_m)

            # Exact Unipolar 3-Compartment Schur Backward-Euler Solve (Passive Soma + 25us Substep Dendrite Tree + SIZ)
            alpha_soma = (eng._v_soma + self.inv_csoma_sub * i_soma_rhs_const) * inv_denom_soma
            g_d_sum = g_d_const + g_ach_d + g_gaba_d + g_glucl_d + gk_d + g_ca_tot + g_ih
            i_d_rev = (
                i_d_const
                + g_gaba_d * e_gaba_i
                + g_glucl_d * e_glucl_i
                + gk_d * e_k
                + g_ca_tot * e_ca
                + g_ih * e_h
                + eng.g_cbf * alpha_soma
            )
            if tree_active:
                g_tr_sub, i_tr_sub = eng._dendrite_tree.substep_schur_25us(eng, dt_sub, e_gaba_i, e_glucl_i, e_k)
                g_d_sum = g_d_sum + g_tr_sub
                i_d_rev = i_d_rev + i_tr_sub

            g_s_sum = g_s_const + g_na + gk_s
            i_s_rev = i_s_const + g_na * e_na + gk_s * e_k
            if has_rect_s:
                g_s_sum = g_s_sum + self._ggap_s_rect_sub
                i_s_rev = i_s_rev + self._igap_s_rect_sub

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
            vsoma_new = (alpha_soma + beta_soma * vd_new).clamp_(-90.0, 35.0)

            self._prev_vs_mV.copy_(vs)
            eng._v_d.copy_(vd_new)
            eng._v_s.copy_(vs_new)
            eng._v_soma.copy_(vsoma_new)
            if tree_active:
                eng._dendrite_tree.finalize_from_trunk(vd_new)

            # Action-Potential Crossing, Substep Timestamp & Half-Width Tracking
            above_hw = sp_bool_mask & (vs_new >= ap_hw_v)
            self._ap_above_dur_ms.copy_(
                torch.where(above_hw, self._ap_above_dur_ms + dt_sub, self._ap_above_dur_ms)
            )
            self._ap_cur_peak_mV.copy_(
                torch.where(above_hw, torch.maximum(self._ap_cur_peak_mV, vs_new), self._ap_cur_peak_mV)
            )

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
            eng.g_bk.addcmul_(new_ap_f, 0.25 * eng.dg_bk)
            eng.g_dsk.addcmul_(new_ap_f, eng.dg_dsk)
            eng.g_kcnq.addcmul_(new_ap_f, eng.dg_kcnq)

            cresting = self._ap_triggered & (vs_new < self._prev_vs_mV)
            self._last_ap_peak_col.copy_(
                torch.where(cresting, self._ap_cur_peak_mV, self._last_ap_peak_col)
            )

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

            reset_excursion = (~above_hw) & (~self._ap_triggered)
            self._ap_above_dur_ms.masked_fill_(reset_excursion, 0.0)
            self._ap_cur_peak_mV.copy_(
                torch.where(reset_excursion, vs_new, self._ap_cur_peak_mV)
            )

        if tree_active:
            eng._tree_active_this_step = False

        eng.ref.sub_(1.0).clamp_(min=0.0)

        sp = self._sp_1ms_bool & sp_bool_mask
        self._sp_1ms_f.copy_(sp.to(dtype=torch.float32))
        eng._last_spikes_col.copy_(self._sp_1ms_f)

        # Update intracellular [Ca2+]_i, [Na+]_i, [Cl-]_i (coupled to I_NaP & dNR1/dNR2 I_NMDA!)
        i_nmda_eff = eng._tree_i_nmda_pA if tree_active else torch.zeros_like(eng._v_d)
        g_cat_end = eng.gbar_cat * (eng.m_cat * eng.m_cat) * eng.h_cat
        g_cal_end = (trunk_scale * eng.gbar_cal) * (eng.m_cal * eng.m_cal)
        i_ca_pA = (g_cat_end + g_cal_end) * torch.clamp(e_ca - eng._v_d, min=0.0) + eng.nmda_ca_frac * i_nmda_eff
        eng.ca_i.copy_(
            torch.clamp((eng.ca_i - eng.ca_i_rest) * eng.q_ca_i + eng.ca_i_rest + 0.025 * i_ca_pA + 0.35 * self._sp_1ms_f, 0.02, 25.0)
        )
        i_nap_end = (eng.gbar_nap * eng.m_nap) * torch.clamp(e_na - eng._v_s, min=0.0)
        i_cat_na_end = 0.55 * (eng.g_ach * torch.clamp(-eng._v_d, min=0.0) + i_nmda_eff)
        eng.na_i.copy_(
            torch.clamp(
                (eng.na_i - eng.na_i_rest) * eng.q_na_pump
                + eng.na_i_rest
                + eng.na_spike_load * self._sp_1ms_f
                + eng.na_influx_gain * (i_nap_end + i_cat_na_end),
                8.0,
                45.0,
            )
        )
        cl_eq = eng.cl_i_rest * torch.clamp(eng.k_ext_neuron_mM * (1.0 / 4.5), 0.75, 3.20)
        i_cl_in = (eng.g_gaba + eng.gi_bg) * torch.clamp(eng._v_d - e_gaba_i, min=0.0) + eng.g_glucl * torch.clamp(
            eng._v_d - e_glucl_i, min=0.0
        )
        eng.cl_i.copy_(
            torch.clamp((eng.cl_i - cl_eq) * eng.q_kcc + cl_eq + 0.0008 * i_cl_in / torch.clamp(eng.g_ld, min=0.1), 2.5, 32.0)
        )

        # 8. Presynaptic STP + Graded Ribbon RRP + Ca-alpha1T Burst + Axo-Axonic Gate
        r_grade_raw = torch.where(
            eng.is_graded_bool,
            eng.grade_gain
            * (torch.sigmoid((eng._v_d - eng.grade_v_half) * eng.grade_inv_k) - eng.grade_r_rest).clamp_min(0.0),
            torch.zeros_like(eng._v_d),
        )
        if eng.enable_stp:
            eng.x_stp.sub_(1.0).mul_(eng.q_rec_stp).add_(1.0)
            eng.u_stp.sub_(eng.u_stp_0).mul_(eng.q_fac_stp).add_(eng.u_stp_0)
            sp_eff = self._sp_1ms_f * self._ap_ca_factor_col * (eng.u_stp * eng.x_stp * eng.inv_u_stp_0)
            u_plus = torch.where(
                eng.has_fac_stp,
                eng.u_stp + eng.u_stp_0 * (1.0 - eng.u_stp),
                eng.u_stp_0,
            )
            r_grade = r_grade_raw * (0.35 + 0.65 * eng.x_stp)
            x_graded = torch.clamp(eng.x_stp * (1.0 - eng.graded_rrp_beta * r_grade_raw), min=0.25, max=1.0)
            x_post_sp = eng.x_stp * (1.0 - eng.u_stp)
            eng.u_stp.copy_(torch.where(sp, u_plus, eng.u_stp))
            eng.x_stp.copy_(torch.where(sp, x_post_sp, torch.where(eng.is_graded_bool, x_graded, eng.x_stp)))
        else:
            sp_eff = self._sp_1ms_f * self._ap_ca_factor_col
            r_grade = r_grade_raw

        i_cat_pA = g_cat_end * torch.clamp(e_ca - eng._v_d, min=0.0)
        r_cat_burst = eng.cat_rel_gain * torch.clamp((i_cat_pA - 6.0) * 0.035, min=0.0, max=1.5)
        eng._graded_release_col.copy_(r_grade + r_cat_burst)
        a_eff = (sp_eff + r_grade + r_cat_burst) * eng._axo_presyn_gate

        for b in range(d_bins - 1, 0, -1):
            eng.sp_stack[b * n : (b + 1) * n].copy_(eng.sp_stack[(b - 1) * n : b * n])
        eng.sp_stack[:n].copy_(a_eff)

        if eng.enable_machrb and eng.n_kc > 0:
            eng._sp_kc_col.copy_(self._sp_1ms_f.index_select(0, eng.kc_i))
            eng.gk_machrb.mul_(eng.q_machrb).add_(torch.sparse.mm(eng.w_machrb_gpu, eng._sp_kc_col))

        eng._update_wireless_gpcr_pools()

        if eng._epg_idx_t.numel() > 0:
            eng._epg_trace.mul_(eng.q_epg_rate).add_(eng.last_spikes.index_select(0, eng._epg_idx_t))
        eng.sp_cnt.add_(sp.to(dtype=torch.int32))
        if eng.enable_siz_homeostasis:
            eng._homeo_sp_acc.add_(self._sp_1ms_f)
            eng._homeo_step_mod += 1
            if eng._homeo_step_mod >= 50:
                eng._homeo_step_mod = 0
                eng.step_siz_homeostasis(0.050 * eng.dt_ms)

        if eng._has_ext_input:
            eng._ext_ge.zero_()
            eng._ext_gi.zero_()
            eng._ext_i_d_pA.zero_()
            eng._ext_i_s_pA.zero_()
            eng._ext_i_soma_pA.zero_()
            eng._has_ext_input = False
        if eng._has_gk_ext:
            eng._gk_extra_ext.zero_()
            eng._has_gk_ext = False

        eng.sim_time_ms += eng.dt_ms

        if mb_plasticity is not None:
            mb_plasticity.step_1ms(eng)

        return eng.last_spikes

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

    def state_dict(self) -> dict[str, Any]:
        """Serialize complete HH gating, AP telemetry, ephaptic, and engine state (0.0 drift)."""
        tensor_keys = (
            "m_na",
            "h_na",
            "n_kv",
            "h_kv",
            "m_cal_ax",
            "m_bk_hh",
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
