"""Top-level unified FlyNet SDK (`FlyNet` & `list_presets`).

Couples the single-animal intact adult male Drosophila CNS (`Janelia MaleCNS v1.0`)
with multi-modal sensory ports, natural sensory RL (`GRN/Nociceptor -> SEZ -> PAM/PPL1`),
5-zone compartmental Mushroom Body plasticity + `DPM/Orb2` LTM consolidation,
Pan-CNS plasticity (Central Complex `ER->EPG`, Antennal Lobe `LN->PN`, VNC reflex),
16-region Glial `[K+]_o` / `ATP` shuttle & `dFB/R5` `Sandman` homeostatic sleep,
optional `25 µs` `Para` `Na+` Hodgkin-Huxley action-potential waveforms + ephaptic coupling,
virtual optogenetics, and swappable `57-DOF` 3D MuJoCo / VNC / Direct-DN output bodies.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .core import (
    GliaMetabolismSleepEngine,
    MaleCNSEngine,
    MultiBranchDendriticTree,
    MushroomBody5Zone,
    NeuropeptideGPCRMatrix,
    PanCNSPlasticity,
    SubMsHHEphapticSolver,
    VisceraEndocrineCircadianEngine,
)
from .inputs import (
    CompoundEyeVisionPort,
    DorsalOcelliPort,
    HopfStereoAristaPort,
    VirtualOptogeneticsRig,
    WorldAndNaturalRLPort,
)
from .outputs import create_output_port
from .types import (
    BodyMode,
    FlyConfig,
    FlyStepResult,
    MotorOutput,
    NeuralTelemetry,
    PresetName,
    SensoryInput,
    VisionArenaMode,
)

PRESET_CATALOG: dict[str, dict[str, Any]] = {
    "full_malecns": {
        "neurons": 164_587,
        "graded_neurons": 92_399,
        "spiking_neurons": 72_534,
        "synaptic_edges_csr": 6_920_227,
        "optic_lobe": "Native MaleCNS v1.0 4,109 R1-R8 -> 93,493 EM optic-lobe cells (graded + dual LPTC + spiking)",
        "recommended_hardware": "CUDA GPU (>= 4 GB VRAM) or desktop workstation CPU",
    },
    "fast_75k": {
        "neurons": 71_094,
        "graded_neurons": 350,
        "spiking_neurons": 71_090,
        "synaptic_edges_csr": 3_918_650,
        "optic_lobe": "Fast causal 30k-microvillus + color/DRA/Reichardt retina -> 9,129 EM VPNs + full brain & VNC",
        "recommended_hardware": "CUDA GPU or modern multi-core CPU",
    },
    "lite_6k": {
        "neurons": 7_835,
        "graded_neurons": 350,
        "spiking_neurons": 7_831,
        "synaptic_edges_csr": 206_683,
        "optic_lobe": "Fast causal retina -> complete EM MaleCNS subcircuit (VPN + MB/FBN + CX/FC2 + 5-organ GRN + DNs + 14-pool MNs)",
        "recommended_hardware": "Any laptop CPU (~200+ sim-Hz) or GPU",
    },
}


def list_presets() -> dict[str, dict[str, Any]]:
    """Return metadata describing available FlyNet connectome scale presets."""
    return {k: dict(v) for k, v in PRESET_CATALOG.items()}


class FlyNet:
    """Living, plug-and-play whole-organism *Drosophila melanogaster* (`MaleCNS v1.0`)."""

    def __init__(
        self,
        config: FlyConfig | None = None,
        *,
        preset: PresetName | None = None,
        body: BodyMode | None = None,
        device: str | None = None,
        dt_ms: float | None = None,
        step_ms: int | None = None,
        plasticity: bool | None = None,
        vision_arena: VisionArenaMode | None = None,
        fov_deg: float | None = None,
        audio_sample_rate_hz: int | None = None,
        ambient_world_noise: bool | None = None,
        ou_noise_scale: float | None = None,
        enable_gap_junctions: bool | None = None,
        enable_neuromodulators: bool | None = None,
        enable_5zone_mb: bool | None = None,
        enable_pan_cns_plasticity: bool | None = None,
        enable_glia_sleep: bool | None = None,
        enable_3d_dendrites: bool | None = None,
        enable_viscera_endocrine: bool | None = None,
        enable_neuropeptides: bool | None = None,
        enable_subms_hh: bool | None = None,
        hh_substeps: int | None = None,
        enable_ephaptic: bool | None = None,
        seed: int | None = None,
        data_dir: Path | str | None = None,
    ) -> None:
        base = config if config is not None else FlyConfig()
        overrides: dict[str, Any] = {}
        for key, val in (
            ("preset", preset),
            ("body", body),
            ("device", device),
            ("dt_ms", dt_ms),
            ("step_ms", step_ms),
            ("plasticity", plasticity),
            ("vision_arena", vision_arena),
            ("fov_deg", fov_deg),
            ("audio_sample_rate_hz", audio_sample_rate_hz),
            ("ambient_world_noise", ambient_world_noise),
            ("ou_noise_scale", ou_noise_scale),
            ("enable_gap_junctions", enable_gap_junctions),
            ("enable_neuromodulators", enable_neuromodulators),
            ("enable_5zone_mb", enable_5zone_mb),
            ("enable_pan_cns_plasticity", enable_pan_cns_plasticity),
            ("enable_glia_sleep", enable_glia_sleep),
            ("enable_3d_dendrites", enable_3d_dendrites),
            ("enable_viscera_endocrine", enable_viscera_endocrine),
            ("enable_neuropeptides", enable_neuropeptides),
            ("enable_subms_hh", enable_subms_hh),
            ("hh_substeps", hh_substeps),
            ("enable_ephaptic", enable_ephaptic),
            ("seed", seed),
            ("data_dir", data_dir),
        ):
            if val is not None:
                overrides[key] = val
        self.config: FlyConfig = replace(base, **overrides) if overrides else base

        # 1. Core Intact MaleCNS v1.0 Biophysical Engine
        self.engine = MaleCNSEngine(config=self.config)

        # 2. 5-Zone Mushroom Body Plasticity + Pan-CNS (CX/AL/VNC) Plasticity
        self.mb: MushroomBody5Zone | None = (
            MushroomBody5Zone(self.engine, dt_ms=self.config.dt_ms)
            if self.config.enable_5zone_mb
            else None
        )
        self.pan_plasticity: PanCNSPlasticity | None = (
            PanCNSPlasticity(self.engine, dt_ms=self.config.dt_ms)
            if self.config.enable_pan_cns_plasticity
            else None
        )
        self.freeze_plasticity(not self.config.plasticity)

        # 3. 16-Region Glia/[K+]_o/ATP/Sleep + 3D SWC/ROI Multi-Branch Dendrites + Viscera/Circadian + 32 Neuropeptides
        self.glia: GliaMetabolismSleepEngine | None = (
            GliaMetabolismSleepEngine(self.engine, dt_ms=self.config.dt_ms)
            if self.config.enable_glia_sleep
            else None
        )
        self.dendrites: MultiBranchDendriticTree | None = (
            MultiBranchDendriticTree(self.engine, dt_ms=self.config.dt_ms, enable_nmda=True)
            if self.config.enable_3d_dendrites
            else None
        )
        self.viscera: VisceraEndocrineCircadianEngine | None = (
            VisceraEndocrineCircadianEngine(self.engine, dt_ms=self.config.dt_ms)
            if self.config.enable_viscera_endocrine
            else None
        )
        self.peptides: NeuropeptideGPCRMatrix | None = (
            NeuropeptideGPCRMatrix(self.engine, dt_ms=self.config.dt_ms)
            if self.config.enable_neuropeptides
            else None
        )

        # 4. Optional Sub-Millisecond (25 µs) Para Na+ Hodgkin-Huxley & Ephaptic Solver
        self.hh_solver: SubMsHHEphapticSolver | None = (
            SubMsHHEphapticSolver(
                self.engine,
                substeps=self.config.hh_substeps,
                enable_ephaptic=self.config.enable_ephaptic,
            )
            if self.config.enable_subms_hh
            else None
        )

        # 5. Plug-and-Play Multi-Modal Sensory, Natural RL & Virtual Optogenetics Ports
        self.vision_port = CompoundEyeVisionPort(
            vision_arena=self.config.vision_arena,
            fov_deg=self.config.fov_deg,
            device=str(self.engine.device),
            seed=self.config.seed,
        )
        self.ocelli_port = DorsalOcelliPort()
        self.audition_port = HopfStereoAristaPort(
            audio_sample_rate_hz=self.config.audio_sample_rate_hz,
            seed=self.config.seed,
        )
        self.world_port = WorldAndNaturalRLPort(
            ambient_world_noise=self.config.ambient_world_noise,
            seed=self.config.seed,
        )
        self.opto = VirtualOptogeneticsRig()

        # 6. Swappable Output / 57-DOF 3D Embodiment Adapter
        self.body_port = create_output_port(self.config.body, engine=self.engine)
        self._last_v_fwd: float = 0.0
        self._last_v_lat: float = 0.0
        self._last_body_pose: dict[str, Any] = {}

        # Cached population indices for fast telemetry readout
        self._idx_kc = torch.as_tensor(
            self.engine.resolve_indices("KC"), dtype=torch.long, device=self.engine.device
        )
        self._idx_mbon_app = torch.as_tensor(
            self.engine.resolve_indices("MBON_approach"), dtype=torch.long, device=self.engine.device
        )
        self._idx_mbon_avd = torch.as_tensor(
            self.engine.resolve_indices("MBON_avoid"), dtype=torch.long, device=self.engine.device
        )
        self._idx_dpm = self.engine.resolve_indices("DPM")
        self._dn_telemetry_groups: dict[str, torch.Tensor] = {
            name: torch.as_tensor(
                self.engine.resolve_indices(query), dtype=torch.long, device=self.engine.device
            )
            for name, query in (
                ("forward", "DN_forward"),
                ("turn_L", "DN_turn_L"),
                ("turn_R", "DN_turn_R"),
                ("escape", "DN_escape"),
                ("halt", "DN_halt"),
                ("groom", "DN_groom"),
                ("wing_L", "DN_wing_L"),
                ("wing_R", "DN_wing_R"),
            )
        }

    @property
    def preset(self) -> PresetName:
        return self.config.preset

    @property
    def body(self) -> BodyMode:
        return self.config.body

    @property
    def num_neurons(self) -> int:
        return self.engine.num_neurons

    def register_output_channel(
        self,
        name: str,
        query: int | str | Sequence[int | str],
        *,
        tau_ms: float = 15.0,
        gain: float = 1.0,
        threshold: float | None = None,
        side: str | None = None,
    ) -> np.ndarray:
        """Bind any custom neuron / Descending Neuron population to `res.motor.custom_channels[name]`."""
        return self.body_port.register_channel(
            name=name,
            query=query,
            tau_ms=tau_ms,
            gain=gain,
            threshold=threshold,
            side=side,
        )

    def freeze_plasticity(self, frozen: bool = True) -> None:
        """Freeze (`True`) or unfreeze (`False`) all MB & Pan-CNS synaptic plasticity."""
        self.config.plasticity = not bool(frozen)
        if self.mb is not None:
            self.mb.freeze(bool(frozen))
        if self.pan_plasticity is not None:
            self.pan_plasticity.freeze(bool(frozen))

    def _step_core_1ms(
        self,
        *,
        is_sleeping: bool = False,
        arousal_shock: float = 0.0,
        dishabituate_signal: float = 0.0,
        sugar_input: float = 0.0,
        water_input: float = 0.0,
        caloric_density: float | None = None,
        amino_acid_input: float = 0.0,
        salt_mM_input: float = 0.0,
        bitter_input: float = 0.0,
        food_hardness: float = 0.20,
        male_pheromone: float = 0.0,
        female_pheromone: float = 0.0,
        muscle_power_uW: float = 0.0,
        flight_power_uW: float = 0.0,
        leg_power_uW: float = 0.0,
        ambient_temp_c: float = 23.0,
        humidity_rel: float = 0.55,
        light_level: float = 0.5,
        v_fwd: float = 0.0,
        v_lat: float = 0.0,
    ) -> torch.Tensor:
        """Advance 3D Dendrites + Viscera/Circadian + 32 Peptides + Glia/Sleep/SHY + CNS + Plasticity by 1 ms."""
        if self.dendrites is not None:
            self.dendrites.step_1ms(self.engine, return_metrics=False)

        eff_sleeping = bool(
            is_sleeping or (self.glia is not None and self.glia.autonomous_sleeping and arousal_shock < 0.35)
        )
        if self.viscera is not None:
            self.viscera.step_1ms(
                self.engine,
                sugar_input=sugar_input,
                water_input=water_input,
                caloric_density=caloric_density,
                amino_acid_input=amino_acid_input,
                salt_mM_input=salt_mM_input,
                bitter_input=bitter_input,
                food_hardness=food_hardness,
                muscle_power_uW=muscle_power_uW,
                ambient_temp_c=ambient_temp_c,
                humidity_rel=humidity_rel,
                light_level=light_level,
                is_sleeping=eff_sleeping,
                peptides=self.peptides,
                return_metrics=False,
                sync_interval_ms=10,
            )
        if self.peptides is not None:
            m_drv = self.viscera.mating_drive if self.viscera is not None else 0.5
            self.peptides.step_1ms(
                self.engine,
                male_pheromone=male_pheromone,
                female_pheromone=female_pheromone,
                mating_drive=m_drv,
                return_metrics=False,
            )
        if self.glia is not None:
            zt_now = self.viscera.circadian_hour if self.viscera is not None else 2.0
            e_res = self.viscera.energy_reserve if self.viscera is not None else 0.55
            po2_now = self.viscera.tracheal_po2_kPa if self.viscera is not None else 18.0
            vnc_pwr = (0.35 * leg_power_uW, flight_power_uW + 0.35 * leg_power_uW, 0.30 * leg_power_uW)
            self.glia.step_1ms(
                self.engine,
                is_sleeping=is_sleeping,
                arousal_shock=arousal_shock,
                circadian_hour=zt_now,
                energy_reserve=e_res,
                tracheal_po2_kPa=po2_now,
                vnc_muscle_power_uW=vnc_pwr,
                return_metrics=False,
            )
            eff_sleeping = bool(is_sleeping or self.glia.autonomous_sleeping)

        # Stage-3 ACTIVE_REPLAY (Tainton-Heap Curr. Biol. 2021; Dag eLife 2019): 8 Hz ripple reactivation of tagged KCs + DPM!
        slp_stage = self.glia.sleep_stage if self.glia is not None else 0
        ripple_w = self.glia.replay_ripple_wave if self.glia is not None else 0.0
        if slp_stage == 3 and ripple_w > 0.10:
            if self.mb is not None and self.mb.kc_global_i.numel() > 0:
                g_rep_kc = (9.5 * ripple_w) * self.mb.kc_replay_tag
                if float(g_rep_kc.max().item()) > 0.05:
                    self.engine.add_external_conductance(self.mb.kc_global_i, g_exc_nS=g_rep_kc)
            if len(self._idx_dpm) > 0:
                self.engine.add_external_conductance(self._idx_dpm, g_exc_nS=float(3.5 * ripple_w))

        if self.hh_solver is not None:
            spikes = self.hh_solver.step_1ms_with_substeps(self.engine, mb_plasticity=None)
        else:
            spikes = self.engine.step_1ms(mb_plasticity=None)

        if self.mb is not None:
            atp_g = self.glia.atp_ltm_gate if self.glia is not None else 1.0
            zt_mb = self.viscera.circadian_hour if self.viscera is not None else None
            clk_amp = self.viscera.circadian_clock_amplitude if self.viscera is not None else 0.0
            pdf_v = (
                float(self.peptides.r_occ[2].item())
                if self.peptides is not None
                else (self.viscera.pdf_level if self.viscera is not None else 0.60)
            )
            self.mb.step_1ms(
                self.engine,
                atp_ltm_gate=atp_g,
                sleep_stage=slp_stage,
                replay_ripple_wave=ripple_w,
                zt_hour=zt_mb,
                clock_amp=clk_amp,
                pdf_occ=pdf_v,
            )

        if self.pan_plasticity is not None:
            self.pan_plasticity.step_1ms(
                self.engine,
                dishabituate_signal=dishabituate_signal,
                v_fwd=v_fwd,
                v_lat=v_lat,
                return_metrics=False,
            )

        # Synaptic Homeostasis Hypothesis (SHY; Bushey, Tononi & Cirelli Science 2011) slow-wave downscaling!
        if eff_sleeping and self.glia is not None and self.glia.delta_wave_power > 1e-4:
            dt_s_1 = self.config.dt_ms * 1e-3
            dp = self.glia.delta_wave_power
            if self.mb is not None:
                self.mb.apply_shy_sleep_downscaling(dp, dt_s_1)
            if self.pan_plasticity is not None:
                self.pan_plasticity.apply_shy_sleep_downscaling(dp, dt_s_1)
        return spikes

    @torch.no_grad()
    def step(
        self,
        sensory: SensoryInput | None = None,
        *,
        step_ms: int | None = None,
        vision: np.ndarray | None = None,
        ocelli: np.ndarray | Sequence[float] | None = None,
        sky_pol_angle_rad: float | np.ndarray | None = None,
        sky_pol_degree: float | None = None,
        audio: np.ndarray | None = None,
        odor: np.ndarray | Mapping[str, float] | None = None,
        wind_vec: Sequence[float] | None = None,
        gravity_vec: Sequence[float] | None = None,
        temperature_c: float | None = None,
        humidity_rel: float | None = None,
        tactile: np.ndarray | Sequence[float] | None = None,
        sugar: float | None = None,
        water: float | None = None,
        bitter: float | None = None,
        salt_mM: float | None = None,
        amino_acid: float | None = None,
        fatty_acid: float | None = None,
        sour_acid: float | None = None,
        carbonation: float | None = None,
        caloric_density: float | None = None,
        tarsal_taste: np.ndarray | Sequence[float] | None = None,
        female_pheromone_7_11_hd: float | None = None,
        male_pheromone_7_t: float | None = None,
        heat_nociception: float | None = None,
        food_hardness: float | None = None,
        body_dust: np.ndarray | Sequence[float] | float | None = None,
        custom_currents_pA: Mapping[int | str, float] | None = None,
    ) -> FlyStepResult:
        """Advance the whole organism by `step_ms` (`1 ms` biological substeps) and return `FlyStepResult`."""
        s = sensory if sensory is not None else SensoryInput()
        kw_updates: dict[str, Any] = {}
        for k, v in (
            ("vision", vision),
            ("ocelli", ocelli),
            ("sky_pol_angle_rad", sky_pol_angle_rad),
            ("sky_pol_degree", sky_pol_degree),
            ("audio", audio),
            ("odor", odor),
            ("wind_vec", wind_vec),
            ("gravity_vec", gravity_vec),
            ("temperature_c", temperature_c),
            ("humidity_rel", humidity_rel),
            ("tactile", tactile),
            ("sugar", sugar),
            ("water", water),
            ("bitter", bitter),
            ("salt_mM", salt_mM),
            ("amino_acid", amino_acid),
            ("fatty_acid", fatty_acid),
            ("sour_acid", sour_acid),
            ("carbonation", carbonation),
            ("caloric_density", caloric_density),
            ("tarsal_taste", tarsal_taste),
            ("female_pheromone_7_11_hd", female_pheromone_7_11_hd),
            ("male_pheromone_7_t", male_pheromone_7_t),
            ("heat_nociception", heat_nociception),
            ("food_hardness", food_hardness),
            ("body_dust", body_dust),
            ("custom_currents_pA", custom_currents_pA),
        ):
            if v is not None:
                kw_updates[k] = v
        if kw_updates:
            s = replace(s, **kw_updates)

        n_substeps = max(1, int(self.config.step_ms if step_ms is None else step_ms))

        self.audition_port.set_step_input(
            audio=s.audio,
            wind_vec=s.wind_vec,
            gravity_vec=s.gravity_vec,
            step_ms=n_substeps,
            sample_rate_hz=self.config.audio_sample_rate_hz,
        )

        tact_max = float(np.max(np.asarray(s.tactile))) if s.tactile is not None else 0.0
        arousal_shock = float(max(s.heat_nociception, 0.75 * s.bitter, 0.85 * tact_max))
        salience_dishab = float(
            max(s.sugar, s.water, s.bitter, s.amino_acid, s.heat_nociception, 1.0 if s.salt_mM > 200.0 else 0.0)
        )
        total_spikes = 0
        mbon_app_spikes = 0.0
        mbon_avd_spikes = 0.0
        dn_spike_sums: dict[str, float] = {k: 0.0 for k in self._dn_telemetry_groups}
        motor_out: MotorOutput | None = None
        last_pose: dict[str, Any] = dict(self._last_body_pose)
        if s.body_dust is not None and hasattr(self.body_port, "set_body_dust"):
            self.body_port.set_body_dust(s.body_dust)

        for _ in range(n_substeps):
            sens_gate = self.glia.sensory_sleep_gate if self.glia is not None else 1.0
            sac_ec = last_pose.get("saccade_omega_ec_rad_s", None)
            if s.vision is not None or s.sky_pol_degree > 0.0:
                self.vision_port.step_1ms(
                    self.engine,
                    vision=s.vision,
                    sky_pol_angle_rad=s.sky_pol_angle_rad,
                    sky_pol_degree=s.sky_pol_degree,
                    saccade_omega_ec_rad_s=sac_ec,
                    sensory_gate=sens_gate,
                )
            if s.vision is not None or s.ocelli is not None:
                self.ocelli_port.step_1ms(self.engine, ocelli=s.ocelli, vision=s.vision, body_pose=last_pose)

            # Active Hopf aristae + 3D 1g graviception + wind adaptation + 5-HT/OA/flight corollary gating!
            sht_lvl = self.mb.dpm_5ht_level if self.mb is not None else 0.0
            fl_drv = min(1.0, float(last_pose.get("flight_power_uW", 0.0)) / 18.0)
            self.audition_port.step_1ms(
                self.engine,
                body_pose=last_pose,
                serotonin_level=sht_lvl,
                wing_flight_drive=fl_drv,
                sensory_gate=sens_gate,
            )

            eff_sugar = float(s.sugar) * (self.viscera.reward_motivation_gain if self.viscera is not None else 1.0)
            eff_water = float(s.water) * (self.viscera.water_motivation_gain if self.viscera is not None else 1.0)
            prot_h = float(getattr(self.viscera, "protein_hunger", 0.35)) if self.viscera is not None else 0.35
            salt_h = float(getattr(self.viscera, "salt_hunger", 0.35)) if self.viscera is not None else 0.35
            osm_v = float(getattr(self.viscera, "osmolality_mOsm", 310.0)) if self.viscera is not None else 310.0
            swallow_g = float(getattr(self.viscera, "swallowing_gate", 0.0)) if self.viscera is not None else 0.0
            circ_orn = float(getattr(self.viscera, "circadian_orn_gain", 1.0)) if self.viscera is not None else 1.0

            self.world_port.step_1ms(
                self.engine,
                odor=s.odor,
                temperature_c=s.temperature_c,
                humidity_rel=s.humidity_rel,
                tactile=s.tactile,
                sugar=min(1.0, eff_sugar),
                water=min(1.0, eff_water),
                bitter=s.bitter,
                salt_mM=s.salt_mM,
                amino_acid=s.amino_acid,
                fatty_acid=s.fatty_acid,
                sour_acid=s.sour_acid,
                carbonation=s.carbonation,
                tarsal_taste=s.tarsal_taste,
                female_pheromone_7_11_hd=s.female_pheromone_7_11_hd,
                male_pheromone_7_t=s.male_pheromone_7_t,
                heat_nociception=s.heat_nociception,
                food_hardness=s.food_hardness,
                protein_hunger=prot_h,
                salt_hunger=salt_h,
                osmolality_mOsm=osm_v,
                swallowing_gate=swallow_g,
                circadian_orn_gain=circ_orn,
                sensory_gate=sens_gate,
                custom_currents_pA=s.custom_currents_pA,
            )
            self.opto.step_1ms(self.engine)

            light_lvl = float(np.mean(self.ocelli_port.last_lum_lcr)) if s.vision is not None or s.ocelli is not None else 0.35
            spikes = self._step_core_1ms(
                is_sleeping=False,
                arousal_shock=arousal_shock,
                dishabituate_signal=salience_dishab,
                sugar_input=float(s.sugar),
                water_input=float(s.water),
                caloric_density=s.caloric_density,
                amino_acid_input=float(s.amino_acid),
                salt_mM_input=float(s.salt_mM),
                bitter_input=float(s.bitter),
                food_hardness=float(s.food_hardness),
                male_pheromone=float(s.male_pheromone_7_t),
                female_pheromone=float(s.female_pheromone_7_11_hd),
                muscle_power_uW=float(last_pose.get("muscle_power_uW", 0.0)),
                flight_power_uW=float(last_pose.get("flight_power_uW", 0.0)),
                leg_power_uW=float(last_pose.get("leg_power_uW", 0.0)),
                ambient_temp_c=float(s.temperature_c),
                humidity_rel=float(s.humidity_rel),
                light_level=light_lvl,
                v_fwd=self._last_v_fwd,
                v_lat=self._last_v_lat,
            )
            total_spikes += int(spikes.sum().item())

            if self._idx_mbon_app.numel() > 0:
                mbon_app_spikes += float(spikes.index_select(0, self._idx_mbon_app).mean().item())
            if self._idx_mbon_avd.numel() > 0:
                mbon_avd_spikes += float(spikes.index_select(0, self._idx_mbon_avd).mean().item())
            for name, idx_t in self._dn_telemetry_groups.items():
                if idx_t.numel() > 0:
                    dn_spike_sums[name] += float(spikes.index_select(0, idx_t).mean().item())

            oa_val = (
                float(self.engine.c_oa_vuma1.item())
                if hasattr(self.engine, "c_oa_vuma1")
                else 0.0
            )
            motor_out = self.body_port.step_1ms(
                spikes,
                engine=self.engine,
                octopamine=oa_val,
                inject_proprioception=True,
            )
            if motor_out.body_pose:
                last_pose = motor_out.body_pose
                self._last_body_pose = last_pose
            self._last_v_fwd = float(np.clip(motor_out.forward * (0.08 if self.config.body.startswith("mujoco") else 1.0), -1.5, 1.5))
            self._last_v_lat = float(np.clip(motor_out.lateral * (0.08 if self.config.body.startswith("mujoco") else 1.0), -1.5, 1.5))

        assert motor_out is not None
        telemetry = self._build_telemetry(
            n_substeps=n_substeps,
            total_spikes=total_spikes,
            mbon_app_spikes=mbon_app_spikes,
            mbon_avd_spikes=mbon_avd_spikes,
            dn_spike_sums=dn_spike_sums,
        )
        return FlyStepResult(motor=motor_out, telemetry=telemetry)

    @torch.no_grad()
    def rest(
        self,
        seconds: float = 5.0,
        *,
        dpm_consolidation_drive_nS: float = 5.0,
        is_sleeping: bool = False,
    ) -> NeuralTelemetry:
        """Simulate quiet dark rest (or deep `dFB` sleep when `is_sleeping=True`).

        Gated metabolically by `self.glia.atp_ltm_gate` (Plaçais & Preat *Science* 2013) so
        endogenous `DPM (5-HT/amnesiac)` tone locks recent synaptic changes into `Orb2` LTM.
        """
        n_ms = max(1, int(round(float(seconds) * 1000.0 / max(self.config.dt_ms, 1e-6))))
        dev = self.engine.device
        total_spikes_t = torch.zeros((), dtype=torch.float32, device=dev)
        mbon_app_t = torch.zeros((), dtype=torch.float32, device=dev)
        mbon_avd_t = torch.zeros((), dtype=torch.float32, device=dev)
        dn_sums_t: dict[str, torch.Tensor] = {
            k: torch.zeros((), dtype=torch.float32, device=dev) for k in self._dn_telemetry_groups
        }
        atp_gate = self.glia.atp_ltm_gate if self.glia is not None else 1.0

        for step_i in range(n_ms):
            if (step_i > 0) and ((step_i % 50) == 0) and (self.glia is not None):
                atp_gate = self.glia.atp_ltm_gate
            if len(self._idx_dpm) > 0 and dpm_consolidation_drive_nS > 0.0:
                self.engine.add_external_conductance(
                    self._idx_dpm, g_exc_nS=float(dpm_consolidation_drive_nS * atp_gate)
                )
            self.opto.step_1ms(self.engine)
            spikes = self._step_core_1ms(
                is_sleeping=is_sleeping,
                dishabituate_signal=0.0,
                sugar_input=0.0,
                water_input=0.0,
                light_level=0.0,
            )
            total_spikes_t.add_(spikes.sum())

            if self._idx_mbon_app.numel() > 0:
                mbon_app_t.add_(spikes.index_select(0, self._idx_mbon_app).mean())
            if self._idx_mbon_avd.numel() > 0:
                mbon_avd_t.add_(spikes.index_select(0, self._idx_mbon_avd).mean())
            for name, idx_t in self._dn_telemetry_groups.items():
                if idx_t.numel() > 0:
                    dn_sums_t[name].add_(spikes.index_select(0, idx_t).mean())

            self.body_port.step_1ms(spikes, engine=self.engine, inject_proprioception=True)

        total_spikes = int(total_spikes_t.item())
        mbon_app_spikes = float(mbon_app_t.item())
        mbon_avd_spikes = float(mbon_avd_t.item())
        dn_spike_sums = {k: float(v.item()) for k, v in dn_sums_t.items()}

        return self._build_telemetry(
            n_substeps=n_ms,
            total_spikes=total_spikes,
            mbon_app_spikes=mbon_app_spikes,
            mbon_avd_spikes=mbon_avd_spikes,
            dn_spike_sums=dn_spike_sums,
        )

    def sleep(self, seconds: float = 5.0) -> NeuralTelemetry:
        """Enter biological `dFB/R5` sleep: clears `[K+]_o` 2.5x faster, restores `ATP`, decays sleep drive, and consolidates `Orb2` LTM."""
        return self.rest(seconds=seconds, dpm_consolidation_drive_nS=6.0, is_sleeping=True)

    def _build_telemetry(
        self,
        *,
        n_substeps: int,
        total_spikes: int,
        mbon_app_spikes: float,
        mbon_avd_spikes: float,
        dn_spike_sums: Mapping[str, float],
    ) -> NeuralTelemetry:
        window_s = max(1e-6, (n_substeps * self.config.dt_ms) * 1e-3)
        cx_heading, cx_strength = self.engine.compute_cx_compass()
        if self.mb is not None:
            kc_frac = self.mb.kc_active_fraction
            pam_da = self.mb.pam_reward_da
            ppl1_da = self.mb.ppl1_aversive_da
            dpm_5ht = self.mb.dpm_5ht_level
            orb2_mean = self.mb.orb2_ltm_mean
        else:
            kc_frac = (
                float(self.engine.last_spikes.index_select(0, self._idx_kc).mean().item())
                if self._idx_kc.numel() > 0
                else 0.0
            )
            pam_da = 0.0
            ppl1_da = 0.0
            dpm_5ht = 0.0
            orb2_mean = 0.0

        mean_atp = self.glia.mean_atp if self.glia is not None else 1.0
        max_k = self.glia.max_k_ext_mM if self.glia is not None else 4.5
        sp_press = self.glia.sleep_pressure if self.glia is not None else 0.0
        dfb_hz = self.glia.dfb_firing_rate_hz if self.glia is not None else 0.0
        hunger = self.viscera.hunger_drive if self.viscera is not None else 0.45
        zt_h = self.viscera.circadian_hour if self.viscera is not None else 2.0
        hr_hz = self.viscera.heart_rate_hz if self.viscera is not None else 2.5
        b_spread = (
            float((self.dendrites.v_branch_mV.max(dim=1).values - self.dendrites.v_branch_mV.min(dim=1).values).mean().item())
            if self.dendrites is not None
            else 0.0
        )

        return NeuralTelemetry(
            sim_time_ms=float(self.engine.sim_time_ms),
            total_spikes=int(total_spikes),
            kc_active_fraction=float(kc_frac),
            mbon_approach_rate_hz=float(mbon_app_spikes / window_s),
            mbon_avoid_rate_hz=float(mbon_avd_spikes / window_s),
            pam_reward_da=float(pam_da),
            ppl1_aversive_da=float(ppl1_da),
            dpm_5ht_level=float(dpm_5ht),
            orb2_ltm_mean=float(orb2_mean),
            cx_heading_rad=float(cx_heading),
            cx_bump_strength=float(cx_strength),
            mean_atp=float(mean_atp),
            max_k_ext_mM=float(max_k),
            sleep_pressure=float(sp_press),
            dfb_sleep_rate_hz=float(dfb_hz),
            hunger_drive=float(hunger),
            circadian_hour=float(zt_h),
            heart_rate_hz=float(hr_hz),
            branch_voltage_spread_mV=float(b_spread),
            dn_rates_hz={k: float(v / window_s) for k, v in dn_spike_sums.items()},
            recorded_traces=self.opto.get_recorded_traces(clear_buffer=False),
        )

    def reset(self, *, reset_plasticity_weights: bool = True) -> None:
        """Reset neural membrane dynamics, glia/ATP, sensory adaptation states, and 57-DOF body pose."""
        self.engine.reset_state()
        if self.mb is not None:
            self.mb.reset_state(reset_weights=reset_plasticity_weights, reset_traces=True)
        if self.pan_plasticity is not None:
            self.pan_plasticity.reset_state(reset_weights=reset_plasticity_weights)
        if self.glia is not None:
            self.glia.reset_state()
        if self.dendrites is not None:
            self.dendrites.reset_state()
        if self.viscera is not None:
            self.viscera.reset_state()
        if self.peptides is not None:
            self.peptides.reset_state()
        if self.hh_solver is not None:
            self.hh_solver.reset_state()
        self.vision_port.reset()
        self.ocelli_port.reset()
        self.audition_port.reset()
        self.world_port.reset()
        self.opto.clear_traces()
        self.body_port.reset()
        self._last_v_fwd = 0.0
        self._last_v_lat = 0.0
        self._last_body_pose = {}

    def save(self, path: str | Path) -> Path:
        """Save complete CNS, MB, Pan-CNS, Glia/Sleep, and HH state to a pickle-free `.npz` file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        eng_sd = self.engine.state_dict()
        arrays: dict[str, np.ndarray] = {
            "meta_preset": np.array([str(eng_sd["preset"])]),
            "meta_num_neurons": np.array([int(eng_sd["num_neurons"])], dtype=np.int64),
            "meta_sim_time_ms": np.array([float(eng_sd["sim_time_ms"])], dtype=np.float64),
            "meta_body_temp_c": np.array([float(eng_sd.get("body_temp_c", 23.0))], dtype=np.float64),
            "meta_seed": np.array([int(eng_sd["seed"])], dtype=np.int64),
            "eng_rng_state": eng_sd["rng_state"].numpy(),
            "eng_w_tri_km_vals": eng_sd["w_tri_km_vals"].numpy(),
        }
        for k, t_val in eng_sd["tensors"].items():
            arrays[f"eng_t__{k}"] = t_val.numpy()

        if self.mb is not None:
            mb_sd = self.mb.state_dict()
            arrays["mb_frozen"] = np.array([1 if mb_sd["frozen"] else 0], dtype=np.int8)
            arrays["mb_step_counter"] = np.array([int(mb_sd.get("step_counter", 0))], dtype=np.int64)
            for k, t_val in mb_sd["buffers"].items():
                arrays[f"mb_b__{k}"] = t_val.numpy()

        if self.pan_plasticity is not None:
            for k, t_val in self.pan_plasticity.state_dict().items():
                arrays[f"pan_p__{k}"] = t_val.detach().cpu().numpy()

        if self.glia is not None:
            g_sd = self.glia.state_dict()
            arrays["glia_meta__num_neurons"] = np.array([int(g_sd["num_neurons"])], dtype=np.int64)
            arrays["glia_meta__sim_time_ms"] = np.array([float(g_sd["sim_time_ms"])], dtype=np.float64)
            for k, t_val in g_sd.items():
                if isinstance(t_val, torch.Tensor):
                    arrays[f"glia_t__{k}"] = t_val.detach().cpu().numpy()

        if self.dendrites is not None:
            d_sd = self.dendrites.state_dict()
            arrays["dend_meta__num_neurons"] = np.array([int(d_sd["num_neurons"])], dtype=np.int64)
            arrays["dend_meta__n_branches"] = np.array([int(d_sd["n_branches"])], dtype=np.int64)
            arrays["dend_meta__enable_nmda"] = np.array([1 if d_sd["enable_nmda"] else 0], dtype=np.int8)
            arrays["dend_meta__sim_time_ms"] = np.array([float(d_sd["sim_time_ms"])], dtype=np.float64)
            for k, t_val in d_sd.items():
                if isinstance(t_val, torch.Tensor):
                    arrays[f"dend_t__{k}"] = t_val.detach().cpu().numpy()

        if self.viscera is not None:
            v_sd = self.viscera.state_dict()
            arrays["visc_meta__num_neurons"] = np.array([int(v_sd["num_neurons"])], dtype=np.int64)
            arrays["visc_t__state_vec"] = v_sd["state_vec"].detach().cpu().numpy()
            if "cached_neural_batch" in v_sd:
                arrays["visc_t__cached_neural_batch"] = v_sd["cached_neural_batch"].detach().cpu().numpy()

        if self.peptides is not None:
            p_sd = self.peptides.state_dict()
            arrays["pep_meta__num_neurons"] = np.array([int(p_sd["num_neurons"])], dtype=np.int64)
            arrays["pep_meta__num_peptides"] = np.array([int(p_sd["num_peptides"])], dtype=np.int64)
            arrays["pep_meta__dt_ms"] = np.array([float(p_sd["dt_ms"])], dtype=np.float64)
            arrays["pep_meta__update_interval_ms"] = np.array([int(p_sd["update_interval_ms"])], dtype=np.int64)
            arrays["pep_meta__step_counter"] = np.array([int(p_sd["step_counter"])], dtype=np.int64)
            arrays["pep_meta__sim_time_ms"] = np.array([float(p_sd["sim_time_ms"])], dtype=np.float64)
            for k, t_val in p_sd.items():
                if isinstance(t_val, torch.Tensor):
                    arrays[f"pep_t__{k}"] = t_val.detach().cpu().numpy()

        if self.hh_solver is not None:
            hh_sd = self.hh_solver.state_dict()
            arrays["hh_meta__num_neurons"] = np.array([int(hh_sd["num_neurons"])], dtype=np.int64)
            arrays["hh_meta__substeps"] = np.array([int(hh_sd["substeps"])], dtype=np.int64)
            arrays["hh_meta__dt_sub_ms"] = np.array([float(hh_sd["dt_sub_ms"])], dtype=np.float64)
            arrays["hh_meta__enable_ephaptic"] = np.array([1 if hh_sd["enable_ephaptic"] else 0], dtype=np.int8)
            arrays["hh_meta__n_fascicles"] = np.array([int(hh_sd["n_fascicles"])], dtype=np.int64)
            for k, t_val in hh_sd["tensors"].items():
                arrays[f"hh_t__{k}"] = t_val.detach().cpu().numpy()

        with open(target, "wb") as fh:
            np.savez(fh, **arrays)
        return target

    def load(self, path: str | Path) -> None:
        """Restore complete CNS, MB, Pan-CNS, Glia/Sleep, and HH state from `.npz` with `0.0` drift."""
        target = Path(path)
        with np.load(target, allow_pickle=False) as z:
            saved_preset = str(z["meta_preset"][0])
            if saved_preset != self.preset:
                raise ValueError(
                    f"Checkpoint preset {saved_preset!r} does not match active FlyNet preset {self.preset!r}"
                )
            eng_tensors = {
                key[len("eng_t__") :]: torch.from_numpy(z[key])
                for key in z.files
                if key.startswith("eng_t__")
            }
            eng_sd = {
                "preset": saved_preset,
                "num_neurons": int(z["meta_num_neurons"][0]),
                "sim_time_ms": float(z["meta_sim_time_ms"][0]),
                "body_temp_c": float(z["meta_body_temp_c"][0]) if "meta_body_temp_c" in z.files else 23.0,
                "seed": int(z["meta_seed"][0]),
                "rng_state": torch.from_numpy(z["eng_rng_state"]),
                "w_tri_km_vals": torch.from_numpy(z["eng_w_tri_km_vals"]),
                "tensors": eng_tensors,
            }
            self.engine.load_state_dict(eng_sd)

            if self.mb is not None and "mb_frozen" in z.files:
                mb_buffers = {
                    key[len("mb_b__") :]: torch.from_numpy(z[key])
                    for key in z.files
                    if key.startswith("mb_b__")
                }
                frozen = bool(int(z["mb_frozen"][0]) != 0)
                step_cnt = int(z["mb_step_counter"][0]) if "mb_step_counter" in z.files else 0
                self.mb.load_state_dict({"buffers": mb_buffers, "frozen": frozen, "step_counter": step_cnt})
                self.config.plasticity = not frozen

            if self.pan_plasticity is not None:
                pan_sd = {
                    key[len("pan_p__") :]: torch.from_numpy(z[key])
                    for key in z.files
                    if key.startswith("pan_p__")
                }
                if pan_sd:
                    self.pan_plasticity.load_state_dict(pan_sd)

            if self.glia is not None and "glia_meta__num_neurons" in z.files:
                glia_sd: dict[str, Any] = {
                    "num_neurons": int(z["glia_meta__num_neurons"][0]),
                    "sim_time_ms": float(z["glia_meta__sim_time_ms"][0]),
                }
                for key in z.files:
                    if key.startswith("glia_t__"):
                        glia_sd[key[len("glia_t__") :]] = torch.from_numpy(z[key])
                self.glia.load_state_dict(glia_sd)

            if self.dendrites is not None and "dend_meta__num_neurons" in z.files:
                dend_sd: dict[str, Any] = {
                    "num_neurons": int(z["dend_meta__num_neurons"][0]),
                    "n_branches": int(z["dend_meta__n_branches"][0]),
                    "enable_nmda": bool(int(z["dend_meta__enable_nmda"][0]) != 0),
                    "sim_time_ms": float(z["dend_meta__sim_time_ms"][0]),
                }
                for key in z.files:
                    if key.startswith("dend_t__"):
                        dend_sd[key[len("dend_t__") :]] = torch.from_numpy(z[key])
                self.dendrites.load_state_dict(dend_sd)

            if self.viscera is not None and "visc_meta__num_neurons" in z.files:
                visc_sd: dict[str, Any] = {
                    "num_neurons": int(z["visc_meta__num_neurons"][0]),
                    "state_vec": torch.from_numpy(z["visc_t__state_vec"]),
                }
                if "visc_t__cached_neural_batch" in z.files:
                    visc_sd["cached_neural_batch"] = torch.from_numpy(z["visc_t__cached_neural_batch"])
                self.viscera.load_state_dict(visc_sd)

            if self.peptides is not None and "pep_meta__num_neurons" in z.files:
                pep_sd: dict[str, Any] = {
                    "num_neurons": int(z["pep_meta__num_neurons"][0]),
                    "num_peptides": int(z["pep_meta__num_peptides"][0]),
                    "dt_ms": float(z["pep_meta__dt_ms"][0]),
                    "update_interval_ms": int(z["pep_meta__update_interval_ms"][0]),
                    "step_counter": int(z["pep_meta__step_counter"][0]),
                    "sim_time_ms": float(z["pep_meta__sim_time_ms"][0]),
                }
                for key in z.files:
                    if key.startswith("pep_t__"):
                        pep_sd[key[len("pep_t__") :]] = torch.from_numpy(z[key])
                self.peptides.load_state_dict(pep_sd)

            if self.hh_solver is not None and "hh_meta__num_neurons" in z.files:
                hh_tensors = {
                    key[len("hh_t__") :]: torch.from_numpy(z[key])
                    for key in z.files
                    if key.startswith("hh_t__")
                }
                hh_sd = {
                    "num_neurons": int(z["hh_meta__num_neurons"][0]),
                    "substeps": int(z["hh_meta__substeps"][0]),
                    "dt_sub_ms": float(z["hh_meta__dt_sub_ms"][0]),
                    "enable_ephaptic": bool(int(z["hh_meta__enable_ephaptic"][0]) != 0),
                    "n_fascicles": int(z["hh_meta__n_fascicles"][0]),
                    "tensors": hh_tensors,
                }
                self.hh_solver.load_state_dict(hh_sd)
