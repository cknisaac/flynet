"""3D Spatial Neuromodulator Volume Transmission & Ensheathing Glia Micro-Domain Engine.

Implements an explicit, conservative 3D anisotropic reaction-diffusion solver over dual
near-isotropic voxel grids covering the adult *Drosophila melanogaster* Brain and Ventral
Nerve Cord (VNC), coupled directly to the Janelia MaleCNS v1.0 3D anatomy and live
ensheathing glial (`EG`) inter-neuropil diffusion barriers:

  1. **Dual Packed Brain + VNC Voxel Grid (`(V_total, 4)` `float32`)**:
       - Brain (`20 x 12 x 10 = 2,400` voxels, `36.6 x 33.0 x 35.0 um`) over
         `[18..750] x [36..432] x [80..430] um`.
       - VNC (`8 x 8 x 16 = 1,024` voxels, `33.0 x 34.0 x 40.5 um`) over
         `[264..528] x [280..552] x [430..1078] um`.
       - Split strictly at the cervical connective valley (`Z = 430.0 um`), packed into a
         single contiguous `(3424, 4)` `float32` state tensor (`53.5 KB`) for
         `[DA, OA, 5-HT, NO]` with zero flux across the Brain/VNC boundary and exact
         Neumann zero-flux walls along the curved perineurial/subperineurial (`PG/SPG`)
         outer CNS silhouette.

  2. **Live Ensheathing Glia (`EG`) Inter-Neuropil Barriers**:
       - Each tissue voxel inherits its dominant anatomical compartment among the 16
         canonical CNS glial regions (`OL_L`..`VNC_Abd`).
       - Inter-neuropil face permeability is gated live on GPU by `glia.eg_barrier`
         (zero host-device syncs!) with species-specific barrier sensitivities
         (`eta_EG = [0.85, 0.75, 0.80, 0.12]`): monoamines (`DA`, `OA`, `5-HT`) are
         compartmentalized by glial sheaths while lipophilic nitric oxide (`NO`) gas
         permeates across lipid membranes nearly unimpeded.

  3. **Unipolar Arbor-Aware Release Mapping**:
       - Maps each `DA`, `OA`, `5-HT`, and `NO` (verified `dNOS+` MB DANs) source neuron to
         its top-`K` (`1..4`) postsynaptic target-weighted arbor voxels derived directly
         from `engine.tables_np` (`w_tri`, `w_dk`, `w_dm`, and GPCR target tables), with
         8-corner trilinear tissue fallback for zero-out-synapse neurons or arbitrary
         `(x, y, z)` point injections.
       - Activity-gated `NOS` production requires burst firing above `12 Hz` (`n = 2`
         Hill cooperativity; Aso et al. *eLife* 2019).

  4. **Exact Conservative 6-Neighbor Stencil & Positivity-Preserving Michaelis-Menten Split**:
       - Symmetric 6-neighbor flux stencil (`CFL < 0.006 << 0.50` at `dt = 1.0 ms`)
         followed by exact exponential Michaelis-Menten transporter uptake (`dDAT`,
         `dSERT`) and first-order clearance (`OA` `k_bg`, `NO` `t_1/2 = 0.50 s`),
         unconditionally non-negative and mass-conserving to float32 machine epsilon.
       - Supports Stokes-Einstein / `Q10` temperature scaling via `engine.body_temp_c`,
         virtual pharmacology hooks (`3-IY`, `Cd2+`, `dDAT`/`dSERT` blockade, `OA`/`5-HT`
         bath perfusion), and an optional 5-ms-strided 32-neuropeptide 3D field.
       - Uses pure coalesced PyTorch tensor ops + Win32-safe `torch.cuda.CUDAGraph` replay
         with automatic eager fallback (pure eager PyTorch without TorchScript).
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

from flynet.core.glia_metabolism_sleep import (
    CNS_GLIAL_REGIONS,
    NUM_GLIAL_REGIONS,
    REGION_NAME_TO_ID,
    _partition_neurons_to_16_regions,
)
from flynet.core.mushroom_body_5zone import NOS_MODERATE_DANS, NOS_STRONG_DANS
from flynet.core.neuropeptide_matrix import (
    NUM_NEUROPEPTIDES,
    PEPTIDE_CATALOG_32,
    PEPTIDE_NAME_TO_ID,
    PEPTIDE_NAMES_32,
)

if TYPE_CHECKING:
    from flynet.core.glia_metabolism_sleep import GliaMetabolismSleepEngine
    from flynet.core.malecns_engine import MaleCNSEngine
    from flynet.core.neuropeptide_matrix import NeuropeptideGPCRMatrix

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta state.*")

# ---------------------------------------------------------------------------
# Canonical Species Constants
# ---------------------------------------------------------------------------
SPECIES_NAMES: Final[tuple[str, ...]] = ("DA", "OA", "5-HT", "NO")
NUM_SPECIES: Final[int] = len(SPECIES_NAMES)
SPECIES_NAME_TO_ID: Final[dict[str, int]] = {
    "DA": 0,
    "da": 0,
    "dopamine": 0,
    "OA": 1,
    "oa": 1,
    "octopamine": 1,
    "5-HT": 2,
    "5ht": 2,
    "5-ht": 2,
    "serotonin": 2,
    "s5ht": 2,
    "NO": 3,
    "no": 3,
    "nitric_oxide": 3,
}

# VNC T2 fallback centroid for VNC sensory bodies lacking soma coordinates
_VNC_T2_FALLBACK_UM: Final[tuple[float, float, float]] = (400.0, 460.0, 758.0)

# Regional ID sets for transporter expression calibration
_MB_REGION_IDS: Final[frozenset[int]] = frozenset({
    REGION_NAME_TO_ID["MB_L"],
    REGION_NAME_TO_ID["MB_R"],
})
_SERT_CORE_REGION_IDS: Final[frozenset[int]] = frozenset({
    REGION_NAME_TO_ID["AL_L"],
    REGION_NAME_TO_ID["AL_R"],
    REGION_NAME_TO_ID["MB_L"],
    REGION_NAME_TO_ID["MB_R"],
    REGION_NAME_TO_ID["CX"],
})
_VNC_REGION_MIN_ID: Final[int] = REGION_NAME_TO_ID["VNC_T1"]  # 12


def _water_viscosity_mPa_s(temp_c: float) -> float:
    """Empirical Vogel equation for liquid water dynamic viscosity (mPa*s) across 4..45 C."""
    t_k = max(275.0, min(325.0, float(temp_c) + 273.15))
    return 0.02414 * (10.0 ** (247.8 / (t_k - 140.0)))


def _stokes_einstein_d_scale(temp_c: float, temp_ref_c: float) -> float:
    """Stokes-Einstein diffusion scaling `D(T) / D(T_ref) = (T_K / T_ref_K) * (eta_ref / eta)`."""
    t_clamped = max(4.0, min(43.0, float(temp_c)))
    t_ref = max(4.0, min(43.0, float(temp_ref_c)))
    if abs(t_clamped - t_ref) < 1e-6:
        return 1.0
    t_ratio = (t_clamped + 273.15) / (t_ref + 273.15)
    eta_ratio = _water_viscosity_mPa_s(t_ref) / _water_viscosity_mPa_s(t_clamped)
    return float(t_ratio * eta_ratio)


def _resolve_species_id(species: int | str) -> int:
    if isinstance(species, (int, np.integer)):
        sid = int(species)
        if 0 <= sid < NUM_SPECIES:
            return sid
        raise ValueError(f"Species index {sid} out of range [0, {NUM_SPECIES - 1}]")
    key = str(species).strip()
    if key in SPECIES_NAME_TO_ID:
        return SPECIES_NAME_TO_ID[key]
    low = key.lower()
    if low in SPECIES_NAME_TO_ID:
        return SPECIES_NAME_TO_ID[low]
    raise KeyError(f"Unknown neuromodulator species {species!r}; expected one of {SPECIES_NAMES}")


def _resolve_region_id(region: int | str) -> int:
    if isinstance(region, (int, np.integer)):
        rid = int(region)
        if 0 <= rid < NUM_GLIAL_REGIONS:
            return rid
        raise ValueError(f"Region index {rid} out of range [0, {NUM_GLIAL_REGIONS - 1}]")
    key = str(region).strip()
    if key in REGION_NAME_TO_ID:
        return REGION_NAME_TO_ID[key]
    low = key.lower()
    for name, rid in REGION_NAME_TO_ID.items():
        if name.lower() == low:
            return rid
    raise KeyError(f"Unknown CNS glial region {region!r}; expected one of {CNS_GLIAL_REGIONS}")


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------
@dataclass
class SpatialNeuromodConfig:
    """Biophysical and numerical configuration for 3D spatial neuromodulation."""

    dt_ms: float = 1.0

    # Dual Brain + VNC physical grid geometry (MaleCNS v1.0 coordinates in um)
    brain_shape: tuple[int, int, int] = (20, 12, 10)
    vnc_shape: tuple[int, int, int] = (8, 8, 16)
    brain_bounds_min_um: tuple[float, float, float] = (18.0, 36.0, 80.0)
    brain_bounds_max_um: tuple[float, float, float] = (750.0, 432.0, 430.0)
    vnc_bounds_min_um: tuple[float, float, float] = (264.0, 280.0, 430.0)
    vnc_bounds_max_um: tuple[float, float, float] = (528.0, 552.0, 1078.0)
    cervical_split_z_um: float = 430.0

    # Effective tissue diffusion D_eff = D_free / lambda^2 (um^2 / s)
    d_eff_da_um2_s: float = 230.0
    d_eff_oa_um2_s: float = 230.0
    d_eff_5ht_um2_s: float = 225.0
    d_eff_no_um2_s: float = 2200.0
    d_eff_pep_um2_s: float = 40.0

    # Extracellular space volume fractions alpha_s (NO permeates cell membranes -> 1.0)
    ecs_alpha_da: float = 0.20
    ecs_alpha_oa: float = 0.20
    ecs_alpha_5ht: float = 0.20
    ecs_alpha_no: float = 1.00
    ecs_alpha_pep: float = 0.20

    # Regional dDAT (DA) Michaelis-Menten parameters:
    #   - Km = 1.3 uM (adult D. melanogaster intact CNS FSCV; Vickrey & Venton, Anal. Chem. 2011)
    #   - Vmax jointly scaled to preserve Vmax/Km (0.623 / 1.877 / 0.585 s^-1) & reproduce Shin 2020 0.12-0.19 uM/s at 0.2-0.3 uM [DA]
    da_km_uM: float = 1.30
    da_vmax_mb_uM_s: float = 0.81
    da_vmax_brain_uM_s: float = 2.44
    da_vmax_vnc_uM_s: float = 0.76

    # Regional dSERT (5-HT) Michaelis-Menten parameters (Borue 2009; Xiao & Venton 2015)
    s5ht_km_uM: float = 0.35
    s5ht_vmax_core_uM_s: float = 0.45    # AL, MB, CX
    s5ht_vmax_brain_uM_s: float = 0.25   # remaining Brain
    s5ht_vmax_vnc_uM_s: float = 0.17     # VNC

    # First-order background clearance k_bg (s^-1)
    k_bg_da_s: float = 0.08
    k_bg_oa_s: float = 0.025             # tau = 40 s (no dedicated OA transporter)
    k_bg_5ht_s: float = 0.04
    k_bg_no_s: float = 1.3862943611      # ln(2) / 0.50 s (t_1/2 = 0.50 s)

    # Ensheathing glia (EG) inter-neuropil diffusion barrier sensitivities eta_EG
    eta_eg_da: float = 0.85
    eta_eg_oa: float = 0.75
    eta_eg_5ht: float = 0.80
    eta_eg_no: float = 0.12
    eta_eg_pep: float = 0.78
    eg_min_permeability: float = 0.05
    sleep_stage2_eg_scale: float = 0.70
    sleep_clearance_mult: float = 1.50

    # Unipolar arbor release parameters
    arbor_top_k: int = 4
    release_da_uM_per_spike: float = 0.045
    release_oa_uM_per_spike: float = 0.035
    release_5ht_uM_per_spike: float = 0.040
    graded_release_scale: float = 0.25

    # Activity-gated NOS -> NO synthesis (Aso et al. eLife 2019: requires > 12 Hz burst)
    nos_rate_tau_ms: float = 250.0
    nos_thresh_hz: float = 12.0
    nos_k_half_hz: float = 16.0
    nos_release_uM_s: float = 1.60

    # Bath perfusion equilibration time constant (s) when pharm_oa_bath / pharm_5ht_bath > 0
    bath_tau_s: float = 0.020

    # Numerical ceiling & ectotherm temperature reference (matches MaleCNSEngine 23.0 C)
    c_max_uM: float = 10.0
    temp_ref_c: float = 23.0
    q10_uptake: float = 2.2

    # Optional 5-ms-strided 32-neuropeptide 3D volume transmission layer
    enable_spatial_peptides: bool = False
    peptide_update_interval_ms: int = 5
    pep_c_max: float = 5.0

    # Coupling & execution flags
    replace_engine_scalars: bool = False
    use_cuda_graph: bool = True
    gather_all_in_step: bool = False


# ---------------------------------------------------------------------------
# Geometry & Arbor-Mapping Helpers (CPU setup once at __init__)
# ---------------------------------------------------------------------------
def _close_3d_mask_and_regions(
    occ_3d: np.ndarray,
    reg_3d: np.ndarray,
    default_region: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply 1-voxel 6-neighbor closure (`nbr_cnt >= 2`) and inherit neighbor majority region."""
    nx, ny, nz = occ_3d.shape
    padded = np.pad(occ_3d.astype(np.int32), 1, mode="constant", constant_values=0)
    nbr_cnt = (
        padded[:-2, 1:-1, 1:-1]
        + padded[2:, 1:-1, 1:-1]
        + padded[1:-1, :-2, 1:-1]
        + padded[1:-1, 2:, 1:-1]
        + padded[1:-1, 1:-1, :-2]
        + padded[1:-1, 1:-1, 2:]
    )
    closed = occ_3d | (nbr_cnt >= 2)
    reg_out = reg_3d.copy()

    fill_coords = np.argwhere(closed & (~occ_3d))
    offsets = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
    for x, y, z in fill_coords:
        ix, iy, iz = int(x), int(y), int(z)
        nbr_regs: list[int] = []
        for dx, dy, dz in offsets:
            nx_i, ny_i, nz_i = ix + dx, iy + dy, iz + dz
            if 0 <= nx_i < nx and 0 <= ny_i < ny and 0 <= nz_i < nz and occ_3d[nx_i, ny_i, nz_i]:
                nbr_regs.append(int(reg_3d[nx_i, ny_i, nz_i]))
        if nbr_regs:
            vals, cnts = np.unique(np.asarray(nbr_regs, dtype=np.int64), return_counts=True)
            reg_out[ix, iy, iz] = int(vals[int(np.argmax(cnts))])
        else:
            reg_out[ix, iy, iz] = int(default_region)

    reg_out[~closed] = int(default_region)
    return closed, reg_out


def _build_grid_stencil(
    shape: tuple[int, int, int],
    spacing_um: tuple[float, float, float],
    tissue_3d: np.ndarray,
    reg_3d: np.ndarray,
    v_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact symmetric 6-neighbor stencil for one 3D grid (Brain or VNC)."""
    nx, ny, nz = shape
    n_vox = nx * ny * nz
    dx, dy, dz = spacing_um
    inv_h2_axes = (1.0 / (dx * dx), 1.0 / (dx * dx), 1.0 / (dy * dy), 1.0 / (dy * dy), 1.0 / (dz * dz), 1.0 / (dz * dz))
    offsets = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

    def _lin(x: int, y: int, z: int) -> int:
        return v_offset + (x * ny + y) * nz + z

    nbr_idx = np.empty((n_vox, 6), dtype=np.int64)
    nbr_inv_h2 = np.zeros((n_vox, 6), dtype=np.float32)
    nbr_reg = np.empty((n_vox, 6), dtype=np.int64)
    nbr_eg_face = np.zeros((n_vox, 6), dtype=np.float32)

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                loc = (ix * ny + iy) * nz + iz
                v_glob = v_offset + loc
                is_t = bool(tissue_3d[ix, iy, iz])
                r_self = int(reg_3d[ix, iy, iz])
                for d, (ox, oy, oz) in enumerate(offsets):
                    jx, jy, jz = ix + ox, iy + oy, iz + oz
                    if is_t and 0 <= jx < nx and 0 <= jy < ny and 0 <= jz < nz and bool(tissue_3d[jx, jy, jz]):
                        u_glob = _lin(jx, jy, jz)
                        r_nbr = int(reg_3d[jx, jy, jz])
                        nbr_idx[loc, d] = u_glob
                        nbr_inv_h2[loc, d] = float(inv_h2_axes[d])
                        nbr_reg[loc, d] = r_nbr
                        nbr_eg_face[loc, d] = 1.0 if r_self != r_nbr else 0.0
                    else:
                        nbr_idx[loc, d] = v_glob
                        nbr_inv_h2[loc, d] = 0.0
                        nbr_reg[loc, d] = r_self
                        nbr_eg_face[loc, d] = 0.0

    return nbr_idx, nbr_inv_h2, nbr_reg, nbr_eg_face


def _trilinear_grid_weights(
    xyz: np.ndarray,
    bounds_min: np.ndarray,
    spacing: np.ndarray,
    shape: tuple[int, int, int],
    tissue_3d: np.ndarray,
    v_offset: int,
    tissue_coords_um: np.ndarray,
    tissue_lin_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 8-corner trilinear tissue voxel indices and normalized weights (sum == 1.0)."""
    nx, ny, nz = shape
    # Fractional voxel-center coordinate in [0, N-1]
    u = (xyz - bounds_min) / spacing - 0.5
    u0 = np.clip(u[0], 0.0, float(nx - 1))
    u1 = np.clip(u[1], 0.0, float(ny - 1))
    u2 = np.clip(u[2], 0.0, float(nz - 1))

    x0 = min(int(math.floor(u0)), nx - 1)
    y0 = min(int(math.floor(u1)), ny - 1)
    z0 = min(int(math.floor(u2)), nz - 1)
    x1 = min(x0 + 1, nx - 1)
    y1 = min(y0 + 1, ny - 1)
    z1 = min(z0 + 1, nz - 1)

    fx = float(u0 - x0) if x1 != x0 else 0.0
    fy = float(u1 - y0) if y1 != y0 else 0.0
    fz = float(u2 - z0) if z1 != z0 else 0.0

    accum: dict[int, float] = {}
    for ix, wx in ((x0, 1.0 - fx), (x1, fx)):
        if wx <= 0.0:
            continue
        for iy, wy in ((y0, 1.0 - fy), (y1, fy)):
            if wy <= 0.0:
                continue
            wxy = wx * wy
            for iz, wz in ((z0, 1.0 - fz), (z1, fz)):
                w = wxy * wz
                if w <= 0.0:
                    continue
                if bool(tissue_3d[ix, iy, iz]):
                    v_lin = v_offset + (ix * ny + iy) * nz + iz
                    accum[v_lin] = accum.get(v_lin, 0.0) + w

    if accum:
        total_w = sum(accum.values())
        if total_w > 1e-12:
            v_arr = np.fromiter(accum.keys(), dtype=np.int64)
            w_arr = np.fromiter((val / total_w for val in accum.values()), dtype=np.float32)
            return v_arr, w_arr

    # Exterior fallback: snap to nearest occupied tissue voxel on the same grid
    if len(tissue_lin_idx) > 0:
        d2 = np.sum((tissue_coords_um - xyz[None, :]) ** 2, axis=1)
        nearest = int(tissue_lin_idx[int(np.argmin(d2))])
        return np.array([nearest], dtype=np.int64), np.array([1.0], dtype=np.float32)

    # Degenerate empty-grid safeguard
    v_clamped = v_offset + (x0 * ny + y0) * nz + z0
    return np.array([v_clamped], dtype=np.int64), np.array([1.0], dtype=np.float32)


def _build_deterministic_csr(
    dst_slots: list[int],
    src_cols: list[int],
    weights: list[float],
    n_cols: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress `(dst_slot, src_col, weight)` edges into a collision-free deterministic CSR operator.

    Returns `(dst_unique_idx, csr_matrix)` where `csr_matrix` has shape `(n_unique_dst, n_cols)`
    and every row maps to a distinct destination slot in `dst_unique_idx` so GPU writes have
    zero atomic contention and exact `0.0` determinism.
    """
    if not dst_slots or n_cols <= 0:
        empty_idx = torch.zeros(0, dtype=torch.long, device=device)
        empty_csr = torch.sparse_csr_tensor(
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.zeros(0, dtype=torch.int32, device=device),
            torch.zeros(0, dtype=torch.float32, device=device),
            size=(0, max(1, n_cols)),
            device=device,
        )
        return empty_idx, empty_csr

    dst_arr = np.asarray(dst_slots, dtype=np.int64)
    col_arr = np.asarray(src_cols, dtype=np.int64)
    val_arr = np.asarray(weights, dtype=np.float32)

    # Deduplicate (dst_slot, src_col) pairs by summing weights
    dst_unique, row_inv = np.unique(dst_arr, return_inverse=True)
    n_rows = int(len(dst_unique))

    # Combine duplicate (row, col) deterministically
    pair_key = row_inv * np.int64(n_cols) + col_arr
    order = np.argsort(pair_key, kind="mergesort")
    pk_sorted = pair_key[order]
    r_sorted = row_inv[order]
    c_sorted = col_arr[order]
    v_sorted = val_arr[order]

    change = np.empty(len(pk_sorted), dtype=bool)
    change[0] = True
    change[1:] = pk_sorted[1:] != pk_sorted[:-1]
    starts = np.nonzero(change)[0]

    r_u = r_sorted[starts]
    c_u = c_sorted[starts].astype(np.int32, copy=False)
    v_u = np.add.reduceat(v_sorted.astype(np.float64), starts).astype(np.float32)

    row_counts = np.bincount(r_u, minlength=n_rows)
    indptr = np.zeros(n_rows + 1, dtype=np.int32)
    np.cumsum(row_counts, out=indptr[1:])

    dst_unique_t = torch.from_numpy(dst_unique).to(device=device, dtype=torch.long)
    csr_t = torch.sparse_csr_tensor(
        torch.from_numpy(indptr).to(device=device, dtype=torch.int32),
        torch.from_numpy(c_u).to(device=device, dtype=torch.int32),
        torch.from_numpy(v_u).to(device=device, dtype=torch.float32),
        size=(n_rows, n_cols),
        device=device,
    )
    return dst_unique_t, csr_t


# ---------------------------------------------------------------------------
# Main 3D Spatial Neuromodulator Grid Engine
# ---------------------------------------------------------------------------
class SpatialNeuromodulatorGrid:
    """3D Anisotropic Volume-Transmission Grid for `DA`, `OA`, `5-HT`, `NO` (+ optional 32 Peptides).

    Designed for sub-millisecond GPU execution (`< 0.12 ms/step` on RTX 3080 via Win32-safe
    `torch.cuda.CUDAGraph` replay), zero host-device syncs inside `step_1ms`, exact
    float32 mass conservation, and bit-exact `0.0`-drift pickle-free `.npz` checkpointing.
    """

    def __init__(
        self,
        engine: MaleCNSEngine,
        config: SpatialNeuromodConfig | None = None,
        *,
        device: str | torch.device | None = None,
        peptides: NeuropeptideGPCRMatrix | None = None,
    ) -> None:
        self.engine = engine
        self.config = config if config is not None else SpatialNeuromodConfig()
        self.device = torch.device(engine.device if device is None else device)
        self.num_neurons: int = int(engine.num_neurons)
        self.dt_ms: float = float(self.config.dt_ms)
        self.dt_s: float = self.dt_ms * 1e-3

        self.brain_shape: tuple[int, int, int] = tuple(int(x) for x in self.config.brain_shape)
        self.vnc_shape: tuple[int, int, int] = tuple(int(x) for x in self.config.vnc_shape)
        self.n_brain_voxels: int = int(self.brain_shape[0] * self.brain_shape[1] * self.brain_shape[2])
        self.n_vnc_voxels: int = int(self.vnc_shape[0] * self.vnc_shape[1] * self.vnc_shape[2])
        self.n_total_voxels: int = self.n_brain_voxels + self.n_vnc_voxels

        self._brain_min_np = np.asarray(self.config.brain_bounds_min_um, dtype=np.float32)
        self._brain_max_np = np.asarray(self.config.brain_bounds_max_um, dtype=np.float32)
        self._vnc_min_np = np.asarray(self.config.vnc_bounds_min_um, dtype=np.float32)
        self._vnc_max_np = np.asarray(self.config.vnc_bounds_max_um, dtype=np.float32)
        self._brain_spacing_np = (self._brain_max_np - self._brain_min_np) / np.asarray(self.brain_shape, dtype=np.float32)
        self._vnc_spacing_np = (self._vnc_max_np - self._vnc_min_np) / np.asarray(self.vnc_shape, dtype=np.float32)
        self.brain_spacing_um: tuple[float, float, float] = tuple(float(x) for x in self._brain_spacing_np)
        self.vnc_spacing_um: tuple[float, float, float] = tuple(float(x) for x in self._vnc_spacing_np)
        self.brain_voxel_volume_um3: float = float(np.prod(self._brain_spacing_np))
        self.vnc_voxel_volume_um3: float = float(np.prod(self._vnc_spacing_np))

        # 1. Build 3D MaleCNS geometry, tissue mask, 16-region labeling & 6-neighbor stencil
        self._build_geometry_and_stencil()

        # 2. Build unipolar arbor release operators (DA, OA, 5-HT, NO) & target gather indices
        self._build_sources_arbors_and_targets()

        # 3. Allocate contiguous GPU/CPU state & preallocated CUDAGraph workspace buffers
        self._alloc_state_and_workspace()

        # 4. Optional 32-neuropeptide 5-ms-strided 3D layer
        self._pep_bound_matrix: Any = None
        self._pep_has_sources: bool = False
        if self.config.enable_spatial_peptides:
            self._alloc_peptide_layer()
            if peptides is not None:
                self._bind_peptide_sources(peptides)
        else:
            self.c_pep_grid: torch.Tensor | None = None
            self.pep_grid: torch.Tensor | None = None

        self.reset_state()

    # -----------------------------------------------------------------------
    # 1. Geometry, Curved Tissue Mask, 16-Region Labeling & Stencil
    # -----------------------------------------------------------------------
    def _build_geometry_and_stencil(self) -> None:
        eng = self.engine
        t = eng.tables_np
        n = self.num_neurons
        dev = self.device
        z_split = float(self.config.cervical_split_z_um)

        # Partition every neuron into the 16 canonical CNS glial compartments
        reg_np = _partition_neurons_to_16_regions(eng).astype(np.int64, copy=False)
        self.neuron_region_id_np: np.ndarray = reg_np

        # Extract finite 3D coordinates & snap global-median fallback VNC bodies into VNC T2
        raw_pos = np.asarray(t["pos_um"], dtype=np.float32).copy()
        finite_row = np.all(np.isfinite(raw_pos), axis=1)
        if not np.all(finite_row):
            med_fin = np.median(raw_pos[finite_row], axis=0) if np.any(finite_row) else np.array([395.0, 272.0, 264.0], dtype=np.float32)
            raw_pos[~finite_row] = med_fin
        global_med = np.median(raw_pos, axis=0)
        is_global_med = np.all(np.abs(raw_pos - global_med[None, :]) < 0.25, axis=1)
        is_fallback_vnc = (reg_np >= _VNC_REGION_MIN_ID) & is_global_med & (raw_pos[:, 2] < z_split)
        if np.any(is_fallback_vnc):
            raw_pos[is_fallback_vnc] = np.asarray(_VNC_T2_FALLBACK_UM, dtype=np.float32)
        self.neuron_pos_um_np: np.ndarray = raw_pos

        is_vnc = (raw_pos[:, 2] >= z_split) | is_fallback_vnc
        self.neuron_is_vnc_np: np.ndarray = is_vnc
        self.n_fallback_vnc_snapped: int = int(np.sum(is_fallback_vnc))

        # Map neurons to Brain / VNC voxel indices
        b_sh = self.brain_shape
        v_sh = self.vnc_shape
        b_sh_arr = np.asarray(b_sh, dtype=np.float32)
        v_sh_arr = np.asarray(v_sh, dtype=np.float32)

        def _map_ijk(pts: np.ndarray, mn: np.ndarray, mx: np.ndarray, sh: tuple[int, int, int], sh_a: np.ndarray) -> np.ndarray:
            if len(pts) == 0:
                return np.zeros((0, 3), dtype=np.int64)
            scaled = np.floor(((pts - mn) / (mx - mn)) * sh_a).astype(np.int64)
            scaled[:, 0] = np.clip(scaled[:, 0], 0, sh[0] - 1)
            scaled[:, 1] = np.clip(scaled[:, 1], 0, sh[1] - 1)
            scaled[:, 2] = np.clip(scaled[:, 2], 0, sh[2] - 1)
            return scaled

        idx_brain_n = np.nonzero(~is_vnc)[0]
        idx_vnc_n = np.nonzero(is_vnc)[0]
        ijk_b = _map_ijk(raw_pos[idx_brain_n], self._brain_min_np, self._brain_max_np, b_sh, b_sh_arr)
        ijk_v = _map_ijk(raw_pos[idx_vnc_n], self._vnc_min_np, self._vnc_max_np, v_sh, v_sh_arr)

        neuron_vox = np.empty(n, dtype=np.int64)
        if len(idx_brain_n) > 0:
            neuron_vox[idx_brain_n] = (ijk_b[:, 0] * b_sh[1] + ijk_b[:, 1]) * b_sh[2] + ijk_b[:, 2]
        if len(idx_vnc_n) > 0:
            neuron_vox[idx_vnc_n] = self.n_brain_voxels + (ijk_v[:, 0] * v_sh[1] + ijk_v[:, 1]) * v_sh[2] + ijk_v[:, 2]
        self.neuron_voxel_idx_np: np.ndarray = neuron_vox

        # Vectorized dominant 16-region vote per voxel
        votes = np.zeros((self.n_total_voxels, NUM_GLIAL_REGIONS), dtype=np.int32)
        np.add.at(votes, (neuron_vox, reg_np), 1)
        occ_counts = votes.sum(axis=1)
        raw_occ_flat = occ_counts > 0
        raw_reg_flat = np.argmax(votes, axis=1).astype(np.int64)
        raw_reg_flat[~raw_occ_flat] = -1

        occ_b_3d = raw_occ_flat[: self.n_brain_voxels].reshape(b_sh)
        reg_b_3d = raw_reg_flat[: self.n_brain_voxels].reshape(b_sh)
        occ_v_3d = raw_occ_flat[self.n_brain_voxels :].reshape(v_sh)
        reg_v_3d = raw_reg_flat[self.n_brain_voxels :].reshape(v_sh)

        # 1-voxel 6-neighbor morphological closure separately on Brain and VNC
        tissue_b_3d, reg_b_closed = _close_3d_mask_and_regions(
            occ_b_3d, reg_b_3d, REGION_NAME_TO_ID["Protocerebrum"]
        )
        tissue_v_3d, reg_v_closed = _close_3d_mask_and_regions(
            occ_v_3d, reg_v_3d, REGION_NAME_TO_ID["VNC_T2"]
        )

        self._tissue_b_3d: np.ndarray = tissue_b_3d
        self._tissue_v_3d: np.ndarray = tissue_v_3d
        self.tissue_mask_np: np.ndarray = np.concatenate([tissue_b_3d.ravel(), tissue_v_3d.ravel()])
        self.voxel_region_id_np: np.ndarray = np.concatenate([reg_b_closed.ravel(), reg_v_closed.ravel()])

        # Compute exact physical voxel center coordinates (V_total, 3) in um
        bx = self._brain_min_np[0] + (np.arange(b_sh[0], dtype=np.float32) + 0.5) * self._brain_spacing_np[0]
        by = self._brain_min_np[1] + (np.arange(b_sh[1], dtype=np.float32) + 0.5) * self._brain_spacing_np[1]
        bz = self._brain_min_np[2] + (np.arange(b_sh[2], dtype=np.float32) + 0.5) * self._brain_spacing_np[2]
        b_grid_xyz = np.stack(np.meshgrid(bx, by, bz, indexing="ij"), axis=-1).reshape(-1, 3)

        vx = self._vnc_min_np[0] + (np.arange(v_sh[0], dtype=np.float32) + 0.5) * self._vnc_spacing_np[0]
        vy = self._vnc_min_np[1] + (np.arange(v_sh[1], dtype=np.float32) + 0.5) * self._vnc_spacing_np[1]
        vz = self._vnc_min_np[2] + (np.arange(v_sh[2], dtype=np.float32) + 0.5) * self._vnc_spacing_np[2]
        v_grid_xyz = np.stack(np.meshgrid(vx, vy, vz, indexing="ij"), axis=-1).reshape(-1, 3)

        self.voxel_centers_um_np: np.ndarray = np.concatenate([b_grid_xyz, v_grid_xyz], axis=0).astype(np.float32)
        self._brain_tissue_lin = np.nonzero(self.tissue_mask_np[: self.n_brain_voxels])[0].astype(np.int64)
        self._brain_tissue_xyz = self.voxel_centers_um_np[self._brain_tissue_lin]
        self._vnc_tissue_lin = (
            self.n_brain_voxels + np.nonzero(self.tissue_mask_np[self.n_brain_voxels :])[0]
        ).astype(np.int64)
        self._vnc_tissue_xyz = self.voxel_centers_um_np[self._vnc_tissue_lin]

        # Build exact symmetric 6-neighbor stencil separately for Brain & VNC, then pack
        b_idx, b_invh2, b_reg, b_eg = _build_grid_stencil(b_sh, self.brain_spacing_um, tissue_b_3d, reg_b_closed, 0)
        v_idx, v_invh2, v_reg, v_eg = _build_grid_stencil(
            v_sh, self.vnc_spacing_um, tissue_v_3d, reg_v_closed, self.n_brain_voxels
        )

        nbr_idx_np = np.concatenate([b_idx, v_idx], axis=0)          # (V, 6)
        nbr_invh2_np = np.concatenate([b_invh2, v_invh2], axis=0)    # (V, 6)
        nbr_reg_np = np.concatenate([b_reg, v_reg], axis=0)          # (V, 6)
        nbr_eg_np = np.concatenate([b_eg, v_eg], axis=0)             # (V, 6)

        self.num_brain_tissue_voxels: int = int(np.sum(tissue_b_3d))
        self.num_vnc_tissue_voxels: int = int(np.sum(tissue_v_3d))
        self.num_tissue_voxels: int = self.num_brain_tissue_voxels + self.num_vnc_tissue_voxels
        # Undirected interior EG faces (each undirected face counted twice in directed stencil)
        self.num_eg_boundary_faces: int = int(np.sum(nbr_eg_np > 0.5)) // 2

        # Regional transporter V_max (V, 4) in uM/s
        cfg = self.config
        vmax_np = np.zeros((self.n_total_voxels, NUM_SPECIES), dtype=np.float32)
        for v in range(self.n_total_voxels):
            if not self.tissue_mask_np[v]:
                continue
            r = int(self.voxel_region_id_np[v])
            is_v_grid = v >= self.n_brain_voxels
            # DA: dDAT regional profile
            if r in _MB_REGION_IDS:
                vmax_np[v, 0] = float(cfg.da_vmax_mb_uM_s)
            elif is_v_grid:
                vmax_np[v, 0] = float(cfg.da_vmax_vnc_uM_s)
            else:
                vmax_np[v, 0] = float(cfg.da_vmax_brain_uM_s)
            # OA: no dedicated plasma-membrane transporter in Drosophila
            vmax_np[v, 1] = 0.0
            # 5-HT: dSERT regional profile
            if r in _SERT_CORE_REGION_IDS:
                vmax_np[v, 2] = float(cfg.s5ht_vmax_core_uM_s)
            elif is_v_grid:
                vmax_np[v, 2] = float(cfg.s5ht_vmax_vnc_uM_s)
            else:
                vmax_np[v, 2] = float(cfg.s5ht_vmax_brain_uM_s)
            # NO: non-enzymatic clearance handled by k_bg
            vmax_np[v, 3] = 0.0

        # Precompute per-region tissue voxel masks/indices for O(1) GPU regional readouts
        self._region_voxel_indices: list[torch.Tensor] = []
        self.region_voxel_counts: dict[str, int] = {}
        for rid, rname in enumerate(CNS_GLIAL_REGIONS):
            rv = np.nonzero(self.tissue_mask_np & (self.voxel_region_id_np == rid))[0].astype(np.int64)
            # Fallback to neurons' mapped voxels if a small region was absorbed by a larger neighbor's vote
            if len(rv) == 0:
                n_in_r = np.nonzero(reg_np == rid)[0]
                if len(n_in_r) > 0:
                    rv = np.unique(neuron_vox[n_in_r]).astype(np.int64)
            self._region_voxel_indices.append(torch.from_numpy(rv).to(device=dev, dtype=torch.long))
            self.region_voxel_counts[rname] = int(len(rv))

        # Static stencil & geometry buffers on device
        self.tissue_mask = torch.from_numpy(self.tissue_mask_np).to(device=dev)
        self._tissue_mask_f = torch.from_numpy(self.tissue_mask_np.astype(np.float32)).to(device=dev).unsqueeze(1)
        self.voxel_region_id = torch.from_numpy(self.voxel_region_id_np).to(device=dev, dtype=torch.long)
        self.voxel_centers_um = torch.from_numpy(self.voxel_centers_um_np).to(device=dev, dtype=torch.float32)
        self.neuron_voxel_idx = torch.from_numpy(self.neuron_voxel_idx_np).to(device=dev, dtype=torch.long)

        self._nbr_idx_flat = torch.from_numpy(nbr_idx_np.reshape(-1)).to(device=dev, dtype=torch.long)
        self._nbr_inv_h2 = torch.from_numpy(nbr_invh2_np).to(device=dev, dtype=torch.float32).unsqueeze(2)
        self._nbr_reg_flat = torch.from_numpy(nbr_reg_np.reshape(-1)).to(device=dev, dtype=torch.long)
        self._nbr_eg_face_2d = torch.from_numpy(nbr_eg_np).to(device=dev, dtype=torch.float32)
        self._half_eg_face_2d = 0.5 * self._nbr_eg_face_2d

        self._vmax_grid = torch.from_numpy(vmax_np).to(device=dev, dtype=torch.float32)
        self._d_eff_np = np.array(
            [cfg.d_eff_da_um2_s, cfg.d_eff_oa_um2_s, cfg.d_eff_5ht_um2_s, cfg.d_eff_no_um2_s],
            dtype=np.float32,
        )
        self._k_bg_np = np.array(
            [cfg.k_bg_da_s, cfg.k_bg_oa_s, cfg.k_bg_5ht_s, cfg.k_bg_no_s],
            dtype=np.float32,
        )
        self._d_eff_4 = torch.from_numpy(self._d_eff_np.copy()).to(device=dev).unsqueeze(0)
        self._neg_eta_eg_4 = torch.tensor(
            [[[-cfg.eta_eg_da, -cfg.eta_eg_oa, -cfg.eta_eg_5ht, -cfg.eta_eg_no]]],
            dtype=torch.float32,
            device=dev,
        )
        self._km_4 = torch.tensor(
            [[cfg.da_km_uM, 1.0, cfg.s5ht_km_uM, 1.0]],
            dtype=torch.float32,
            device=dev,
        )
        self._k_bg_4 = torch.from_numpy(self._k_bg_np.copy()).to(device=dev).unsqueeze(0)

    # -----------------------------------------------------------------------
    # 2. Unipolar Arbor Release Mapping & Target Gather Indices
    # -----------------------------------------------------------------------
    def _build_sources_arbors_and_targets(self) -> None:
        eng = self.engine
        t = eng.tables_np
        n = self.num_neurons
        dev = self.device
        cfg = self.config
        top_k = max(1, int(cfg.arbor_top_k))
        neuron_vox = self.neuron_voxel_idx_np
        sides = eng.sides

        # Identify neuromodulator source populations directly from MaleCNS tables
        is_mono = t["is_monoamine"] if "is_monoamine" in t else np.zeros(n, dtype=np.uint8)
        da_mask = (is_mono & 1) != 0
        oa_mask = (is_mono & 2) != 0
        s5ht_mask = (is_mono & 4) != 0

        for k in ("idx_DAN", "idx_PAM", "idx_PPL1", "idx_PPL2", "idx_FB_DAN", "da_cx_src", "da_fb_src", "da_ppl2_src"):
            if k in t and len(t[k]) > 0:
                da_mask[t[k].astype(np.int64)] = True
        for k in ("oa_vuma1_src", "oa_optic_src", "idx_EN00B_OA"):
            if k in t and len(t[k]) > 0:
                oa_mask[t[k].astype(np.int64)] = True
        for k in ("s5ht_al_src", "s5ht_cx_src", "idx_DPM"):
            if k in t and len(t[k]) > 0:
                s5ht_mask[t[k].astype(np.int64)] = True

        da_src_np = np.nonzero(da_mask)[0].astype(np.int64)
        oa_src_np = np.nonzero(oa_mask)[0].astype(np.int64)
        s5ht_src_np = np.nonzero(s5ht_mask)[0].astype(np.int64)

        # NOS+ sources: strictly verified adult D. melanogaster dNOS+ MB DAN subsets (Aso et al., eLife 2019).
        # Pan-AL NOS+ LNs are characteristic of honeybee (Apis mellifera) AL and are excluded here for Drosophila.
        cts = eng.cell_types
        reg_np = self.neuron_region_id_np
        nos_strong_list: list[int] = []
        nos_mod_list: list[int] = []
        nos_al_ln_list: list[int] = []
        nos_weights_map: dict[int, float] = {}
        for i, ct in enumerate(cts):
            if ct in NOS_STRONG_DANS:
                nos_strong_list.append(i)
                nos_weights_map[i] = 1.0
            elif ct in NOS_MODERATE_DANS:
                nos_mod_list.append(i)
                nos_weights_map[i] = 0.2

        nos_src_np = np.array(sorted(nos_weights_map.keys()), dtype=np.int64)
        nos_src_gain_np = np.array([nos_weights_map[int(i)] for i in nos_src_np], dtype=np.float32)

        self.source_counts: dict[str, int] = {
            "DA": int(len(da_src_np)),
            "OA": int(len(oa_src_np)),
            "5-HT": int(len(s5ht_src_np)),
            "NO": int(len(nos_src_np)),
            "PAM": int(len(t["idx_PAM"])) if "idx_PAM" in t else 0,
            "PPL1": int(len(t["idx_PPL1"])) if "idx_PPL1" in t else 0,
            "PPL2": int(len(t["idx_PPL2"])) if "idx_PPL2" in t else 0,
            "OA-VUMa1": int(len(t["oa_vuma1_src"])) if "oa_vuma1_src" in t else 0,
            "OA-optic": int(len(t["oa_optic_src"])) if "oa_optic_src" in t else 0,
            "EN00B_OA": int(len(t["idx_EN00B_OA"])) if "idx_EN00B_OA" in t else 0,
            "CSD": int(len(t["s5ht_al_src"])) if "s5ht_al_src" in t else 0,
            "DPM": int(len(t["idx_DPM"])) if "idx_DPM" in t else 0,
            "ExR3": int(len(t["s5ht_cx_src"])) if "s5ht_cx_src" in t else 0,
            "NOS_STRONG_DANS": int(len(nos_strong_list)),
            "NOS_MODERATE_DANS": int(len(nos_mod_list)),
            "NOS_AL_LN": int(len(nos_al_ln_list)),
        }

        all_src_set = set(da_src_np.tolist()) | set(oa_src_np.tolist()) | set(s5ht_src_np.tolist()) | set(nos_src_np.tolist())
        is_any_src = np.zeros(n, dtype=bool)
        if all_src_set:
            is_any_src[np.fromiter(all_src_set, dtype=np.int64)] = True

        # Accumulate postsynaptic target voxel weights per source neuron: src_id -> {vox_id: weight}
        # For non-Neck sources, exclude cross-tagma postsynaptic somata (e.g., DN somata in Brain
        # receiving axo-axonic VNC input, or AN somata in VNC receiving Brain input).
        neck_id = REGION_NAME_TO_ID["Neck"]
        is_vnc_arr = self.neuron_is_vnc_np
        src_arbor_vox: dict[int, dict[int, float]] = {}

        def _add_edges(pre_arr: np.ndarray, post_arr: np.ndarray, w_arr: np.ndarray) -> None:
            if len(pre_arr) == 0:
                return
            same_tagma = (is_vnc_arr[pre_arr] == is_vnc_arr[post_arr]) | (reg_np[pre_arr] == neck_id)
            if not np.all(same_tagma):
                pre_arr = pre_arr[same_tagma]
                post_arr = post_arr[same_tagma]
                w_arr = w_arr[same_tagma]
            if len(pre_arr) == 0:
                return
            post_vox = neuron_vox[post_arr]
            for s_i, v_i, w_i in zip(pre_arr.tolist(), post_vox.tolist(), w_arr.tolist()):
                if w_i <= 0.0:
                    continue
                d = src_arbor_vox.get(s_i)
                if d is None:
                    src_arbor_vox[s_i] = {v_i: float(w_i)}
                else:
                    d[v_i] = d.get(v_i, 0.0) + float(w_i)

        # (a) Fast chemical synapses in `w_tri` (3N x D*N CSR) filtered to neuromodulator sources
        if "w_tri_indptr" in t and "w_tri_indices" in t and "w_tri_data" in t and len(t["w_tri_data"]) > 0:
            indptr = t["w_tri_indptr"]
            cols = t["w_tri_indices"].astype(np.int64, copy=False) % n
            mask_e = is_any_src[cols]
            if np.any(mask_e):
                row_counts = np.diff(indptr)
                rows_full = np.repeat(np.arange(len(row_counts), dtype=np.int64), row_counts)
                pre_e = cols[mask_e]
                post_e = rows_full[mask_e] % n
                val_e = t["w_tri_data"][mask_e].astype(np.float32, copy=False)
                _add_edges(pre_e, post_e, val_e)

        # (b) Direct Mushroom Body DAN -> KC (`w_dk`) & DAN -> MBON (`w_dm`) arbor synapses
        if "idx_DAN" in t and len(t["idx_DAN"]) > 0:
            dan_glob = t["idx_DAN"].astype(np.int64)
            for mat_prefix, post_key in (("w_dk", "idx_KC"), ("w_dm", "idx_MBON")):
                ip_k, idx_k, dat_k = f"{mat_prefix}_indptr", f"{mat_prefix}_indices", f"{mat_prefix}_data"
                if ip_k in t and idx_k in t and dat_k in t and post_key in t and len(t[dat_k]) > 0:
                    post_glob = t[post_key].astype(np.int64)
                    rc = np.diff(t[ip_k])
                    r_loc = np.repeat(np.arange(len(rc), dtype=np.int64), rc)
                    c_loc = t[idx_k].astype(np.int64, copy=False)
                    _add_edges(dan_glob[c_loc], post_glob[r_loc], t[dat_k].astype(np.float32, copy=False))

        # (c) Wireless GPCR pool target tables for volume-only hubs (PPL2, FB_DAN, ExR2, ExR3, OA-VUMa1, OA-optic, CSD)
        gpcr_pools = (
            ("oa_vuma1_src", "oa_vuma1_tgt", "oa_vuma1_w"),
            ("oa_optic_src", "oa_optic_tgt", "oa_optic_w"),
            ("s5ht_al_src", "s5ht_al_tgt", "s5ht_al_w"),
            ("s5ht_cx_src", "s5ht_cx_tgt", "s5ht_cx_w"),
            ("da_cx_src", "da_cx_tgt", "da_cx_w"),
            ("da_fb_src", "da_fb_tgt", "da_fb_w"),
            ("da_ppl2_src", "da_ppl2_tgt", "da_ppl2_w"),
        )
        for src_k, tgt_k, w_k in gpcr_pools:
            if src_k in t and tgt_k in t and w_k in t and len(t[src_k]) > 0 and len(t[tgt_k]) > 0:
                s_arr = t[src_k].astype(np.int64)
                tg_arr = t[tgt_k].astype(np.int64)
                tw_arr = t[w_k].astype(np.float32)
                tg_vox = neuron_vox[tg_arr]
                tg_sides = np.array([sides[int(g)] for g in tg_arr])

                # Pre-aggregate all / L / R target voxel distributions once per pool
                def _agg_vox(mask_side: np.ndarray | None) -> dict[int, float]:
                    vs = tg_vox if mask_side is None else tg_vox[mask_side]
                    ws = tw_arr if mask_side is None else tw_arr[mask_side]
                    out_d: dict[int, float] = {}
                    for vv, ww in zip(vs.tolist(), ws.tolist()):
                        if ww > 0.0:
                            out_d[vv] = out_d.get(vv, 0.0) + float(ww)
                    return out_d

                vox_all = _agg_vox(None)
                vox_l = _agg_vox(tg_sides == "L") or vox_all
                vox_r = _agg_vox(tg_sides == "R") or vox_all

                for s_i in s_arr.tolist():
                    if s_i in src_arbor_vox and len(src_arbor_vox[s_i]) > 0:
                        continue
                    sd = sides[s_i]
                    chosen = vox_l if sd == "L" else (vox_r if sd == "R" else vox_all)
                    if chosen:
                        src_arbor_vox[s_i] = dict(chosen)

        # Convert each source neuron's postsynaptic map to top-K normalized voxels, with trilinear fallback
        def _resolve_source_voxels(s_idx: int) -> tuple[np.ndarray, np.ndarray]:
            d = src_arbor_vox.get(s_idx)
            if d:
                items = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
                v_arr = np.array([kv[0] for kv in items], dtype=np.int64)
                w_arr = np.array([kv[1] for kv in items], dtype=np.float32)
                w_sum = float(w_arr.sum())
                if w_sum > 1e-12:
                    return v_arr, (w_arr / w_sum).astype(np.float32)
            # Trilinear fallback at soma coordinate on the source neuron's grid
            xyz = self.neuron_pos_um_np[s_idx]
            if bool(self.neuron_is_vnc_np[s_idx]):
                return _trilinear_grid_weights(
                    xyz,
                    self._vnc_min_np,
                    self._vnc_spacing_np,
                    self.vnc_shape,
                    self._tissue_v_3d,
                    self.n_brain_voxels,
                    self._vnc_tissue_xyz,
                    self._vnc_tissue_lin,
                )
            return _trilinear_grid_weights(
                xyz,
                self._brain_min_np,
                self._brain_spacing_np,
                self.brain_shape,
                self._tissue_b_3d,
                0,
                self._brain_tissue_xyz,
                self._brain_tissue_lin,
            )

        # Build collision-free deterministic CSR release operator for monoamines [DA=0, OA=1, 5-HT=2]
        mono_col_neuron: list[int] = []
        mono_col_species: list[int] = []
        mono_dst_flat: list[int] = []
        mono_src_col: list[int] = []
        mono_val: list[float] = []

        for sp_id, src_arr in ((0, da_src_np), (1, oa_src_np), (2, s5ht_src_np)):
            for s_i in src_arr.tolist():
                col_id = len(mono_col_neuron)
                mono_col_neuron.append(s_i)
                mono_col_species.append(sp_id)
                v_arr, w_arr = _resolve_source_voxels(s_i)
                for vv, ww in zip(v_arr.tolist(), w_arr.tolist()):
                    mono_dst_flat.append(vv * NUM_SPECIES + sp_id)
                    mono_src_col.append(col_id)
                    mono_val.append(float(ww))

        self._n_mono_cols: int = len(mono_col_neuron)
        self._mono_col_neuron = torch.tensor(mono_col_neuron, dtype=torch.long, device=dev)
        self._mono_col_species = torch.tensor(mono_col_species, dtype=torch.long, device=dev)
        self._mono_dst_flat, self._w_rel_mono_csr = _build_deterministic_csr(
            mono_dst_flat, mono_src_col, mono_val, self._n_mono_cols, dev
        )
        self._has_mono_rel: bool = int(self._mono_dst_flat.numel()) > 0

        # Build collision-free deterministic CSR release operator for NOS+ -> NO [channel 3]
        self._nos_src_idx = torch.from_numpy(nos_src_np).to(device=dev, dtype=torch.long)
        self._nos_src_gain = torch.from_numpy(nos_src_gain_np).to(device=dev, dtype=torch.float32)
        self.num_nos_sources: int = int(len(nos_src_np))

        no_dst_vox: list[int] = []
        no_src_col: list[int] = []
        no_val: list[float] = []
        for loc_i, s_i in enumerate(nos_src_np.tolist()):
            v_arr, w_arr = _resolve_source_voxels(s_i)
            for vv, ww in zip(v_arr.tolist(), w_arr.tolist()):
                no_dst_vox.append(vv)
                no_src_col.append(loc_i)
                no_val.append(float(ww))

        self._no_dst_vox, self._w_rel_no_csr = _build_deterministic_csr(
            no_dst_vox, no_src_col, no_val, self.num_nos_sources, dev
        )
        self._has_no_rel: bool = int(self._no_dst_vox.numel()) > 0

        # Build compact receptor-bearing target neuron set (M_tgt) for fast step-time gather
        tgt_parts: list[np.ndarray] = []
        for k in (
            "oa_vuma1_tgt",
            "oa_optic_tgt",
            "s5ht_al_tgt",
            "s5ht_cx_tgt",
            "da_cx_tgt",
            "da_fb_tgt",
            "da_ppl2_tgt",
            "idx_KC",
            "idx_MBON",
            "idx_DAN",
            "idx_EPG",
        ):
            if k in t and len(t[k]) > 0:
                tgt_parts.append(t[k].astype(np.int64))
        if tgt_parts:
            tgt_unique = np.unique(np.concatenate(tgt_parts))
        else:
            tgt_unique = np.arange(n, dtype=np.int64)
        self.target_neuron_idx_np: np.ndarray = tgt_unique
        self.target_neuron_idx = torch.from_numpy(tgt_unique).to(device=dev, dtype=torch.long)
        self.num_target_neurons: int = int(len(tgt_unique))
        self._target_voxel_idx = torch.from_numpy(neuron_vox[tgt_unique]).to(device=dev, dtype=torch.long)
        self._gather_vox_idx = self.neuron_voxel_idx if cfg.gather_all_in_step else self._target_voxel_idx

        # Regional voxel sets for optional scalar pool replacement (`replace_engine_scalars=True`)
        def _reg_union(names: tuple[str, ...]) -> torch.Tensor:
            parts = [self._region_voxel_indices[REGION_NAME_TO_ID[nm]] for nm in names]
            non_empty = [p for p in parts if p.numel() > 0]
            if not non_empty:
                return torch.zeros(0, dtype=torch.long, device=dev)
            return torch.unique(torch.cat(non_empty, dim=0))

        self._vox_mb_both = _reg_union(("MB_L", "MB_R"))
        self._vox_al_both = _reg_union(("AL_L", "AL_R"))
        self._vox_ol_both = _reg_union(("OL_L", "OL_R"))
        self._vox_cx = _reg_union(("CX",))
        self._vox_vnc_all = _reg_union(("VNC_T1", "VNC_T2", "VNC_T3", "VNC_Abd"))
        self._vox_vuma1 = _reg_union(("AL_L", "AL_R", "MB_L", "MB_R", "SEZ"))

    # -----------------------------------------------------------------------
    # 3. State & Preallocated Workspace Allocation
    # -----------------------------------------------------------------------
    def _alloc_state_and_workspace(self) -> None:
        dev = self.device
        v_tot = self.n_total_voxels
        m_gather = int(self._gather_vox_idx.numel())

        # Primary contiguous (V_total, 4) float32 state [DA, OA, 5-HT, NO] in uM
        self.c_grid = torch.zeros((v_tot, NUM_SPECIES), dtype=torch.float32, device=dev)
        self.conc_grid = self.c_grid
        self.nos_rate_hz = torch.zeros(self.num_nos_sources, dtype=torch.float32, device=dev)
        self.eg_barrier = torch.ones(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)

        # Public pharmacological & bath modulation scalars
        self.ddat_scale: float = 1.0
        self.dsert_scale: float = 1.0
        self.bath_oa_uM: float = 0.0
        self.bath_5ht_uM: float = 0.0
        self.sim_time_ms: float = 0.0
        self.step_counter: int = 0

        # Static per-step H2D packed transfer buffer (28 floats = 112 B, single pinned async copy!)
        # Layout:
        #   0..2 : [da_rel_scale, oa_rel_scale, s5ht_rel_scale]
        #   3    : no_rel_scale
        #   4..7 : d_dt_4 = D_eff * dt_s * d_temp_scale
        #   8..11: neg_vmax_dt_4 = -dt_s * [uptake_da_mult, 0, uptake_5ht_mult, 0]
        #  12..15: neg_kbg_dt_4 = -dt_s * bg_clear_mult * k_bg_4
        #  16..19: bath_4 = [0, bath_oa, bath_5ht, 0]
        #  20    : eg_sleep_scale
        #  21    : q_nos_ema
        #  22    : alpha_nos_ema
        #  23    : bath_k_dt
        #  24    : graded_rel_scale
        # Pageable CPU tensor backed by raw NumPy view: zero PyTorch setitem overhead and
        # guaranteed race-free staging under consecutive non-blocking H2D copies.
        self._step_in_cpu = torch.zeros(28, dtype=torch.float32)
        self._step_in_np: np.ndarray = self._step_in_cpu.numpy()
        self._step_in_gpu = torch.zeros(28, dtype=torch.float32, device=dev)
        self._rel_scale_3 = self._step_in_gpu[0:3]
        self._d_dt_4 = self._step_in_gpu[4:8].view(1, NUM_SPECIES)
        self._neg_vmax_dt_4 = self._step_in_gpu[8:12].view(1, NUM_SPECIES)
        self._neg_kbg_dt_4 = self._step_in_gpu[12:16].view(1, NUM_SPECIES)
        self._bath_4 = self._step_in_gpu[16:20].view(1, NUM_SPECIES)
        self._eg_in_gpu = torch.ones(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)

        # Cached constant scalars & last temperature to eliminate redundant per-step transcendental math
        self._q_nos_const: float = math.exp(-self.dt_ms / max(1.0, float(self.config.nos_rate_tau_ms)))
        self._alpha_nos_const: float = (1.0 - self._q_nos_const) * (1000.0 / max(1e-6, self.dt_ms))
        self._bath_k_dt_const: float = 1.0 - math.exp(-self.dt_s / max(1e-4, float(self.config.bath_tau_s)))
        self._cached_temp_c: float = float(self.config.temp_ref_c)
        self._cached_d_temp_scale: float = 1.0
        self._cached_q10_up: float = 1.0
        self._step_in_np[21] = self._q_nos_const
        self._step_in_np[22] = self._alpha_nos_const
        self._step_in_np[23] = self._bath_k_dt_const
        self._step_in_np[24] = float(self.config.graded_release_scale)

        # Preallocated workspace buffers (zero dynamic allocations inside PDE step / CUDAGraph)
        self._eg_eff_16 = torch.ones(NUM_GLIAL_REGIONS, dtype=torch.float32, device=dev)
        self._eg_self = torch.empty((v_tot, 1), dtype=torch.float32, device=dev)
        self._eg_nbr_flat = torch.empty(v_tot * 6, dtype=torch.float32, device=dev)
        self._eg_nbr_2d = self._eg_nbr_flat.view(v_tot, 6)
        self._eg_face_3d = torch.empty((v_tot, 6, 1), dtype=torch.float32, device=dev)
        self._perm_buf = torch.empty((v_tot, 6, NUM_SPECIES), dtype=torch.float32, device=dev)
        self._c_nbr_flat = torch.empty((v_tot * 6, NUM_SPECIES), dtype=torch.float32, device=dev)
        self._c_nbr_3d = self._c_nbr_flat.view(v_tot, 6, NUM_SPECIES)
        self._flux_buf = torch.empty((v_tot, NUM_SPECIES), dtype=torch.float32, device=dev)
        self._k_eff_buf = torch.empty((v_tot, NUM_SPECIES), dtype=torch.float32, device=dev)

        self._mono_sp_buf = torch.zeros(self._n_mono_cols, dtype=torch.float32, device=dev)
        self._mono_gr_buf = torch.zeros(self._n_mono_cols, dtype=torch.float32, device=dev)
        self._mono_col_buf = torch.zeros((self._n_mono_cols, 1), dtype=torch.float32, device=dev)
        self._nos_sp_buf = torch.zeros(self.num_nos_sources, dtype=torch.float32, device=dev)
        self._nos_hill_col = torch.zeros((self.num_nos_sources, 1), dtype=torch.float32, device=dev)
        self._c_target_buf = torch.zeros((m_gather, NUM_SPECIES), dtype=torch.float32, device=dev)

        # CUDAGraph capture handles (lazy on first CUDA step)
        self._cg: Any = None
        self._cg_eng: Any = None
        self._cg_disabled: bool = (dev.type != "cuda") or (not self.config.use_cuda_graph)

    def _alloc_peptide_layer(self) -> None:
        """Allocate optional 5-ms-strided 32-neuropeptide 3D field (`438 KB` VRAM)."""
        dev = self.device
        v_tot = self.n_total_voxels
        self.c_pep_grid = torch.zeros((v_tot, NUM_NEUROPEPTIDES), dtype=torch.float32, device=dev)
        self.pep_grid = self.c_pep_grid
        self._k_pep_bg_32 = torch.tensor(
            [[1.0 / max(0.1, float(spec.tau_decay_s)) for spec in PEPTIDE_CATALOG_32]],
            dtype=torch.float32,
            device=dev,
        )
        self._pep_nbr_flat = torch.empty((v_tot * 6, NUM_NEUROPEPTIDES), dtype=torch.float32, device=dev)
        self._pep_nbr_3d = self._pep_nbr_flat.view(v_tot, 6, NUM_NEUROPEPTIDES)
        self._pep_flux_buf = torch.empty((v_tot, NUM_NEUROPEPTIDES), dtype=torch.float32, device=dev)
        self._pep_perm_1 = torch.empty((v_tot, 6, 1), dtype=torch.float32, device=dev)

    def _bind_peptide_sources(self, peptides: NeuropeptideGPCRMatrix) -> None:
        """Bind a `NeuropeptideGPCRMatrix`'s 32-peptide DCV sources to deterministic 3D voxel CSR."""
        dev = self.device
        src_u_np = peptides._edge_src_u.detach().cpu().numpy().astype(np.int64)
        src_p_np = peptides._edge_src_p.detach().cpu().numpy().astype(np.int64)
        src_w_np = peptides._edge_src_w.detach().cpu().numpy().astype(np.float32)
        src_unique_np = peptides._src_unique_idx.detach().cpu().numpy().astype(np.int64)
        rel_step_np = peptides._rel_step.detach().cpu().numpy().astype(np.float32)

        # Match release quantum to this grid's peptide update interval even when it differs from `peptides.update_interval_ms`
        cfg_int = max(1, int(self.config.peptide_update_interval_ms))
        pep_int = max(1, int(getattr(peptides, "update_interval_ms", cfg_int)))
        pep_dt_ms = float(getattr(peptides, "dt_ms", self.dt_ms))
        if cfg_int == pep_int and abs(self.dt_ms - pep_dt_ms) < 1e-12:
            interval_scale = 1.0
        else:
            interval_scale = (self.dt_ms * float(cfg_int)) / max(1e-12, pep_dt_ms * float(pep_int))

        n_edges = int(len(src_u_np))
        dst_flat: list[int] = []
        edge_cols: list[int] = []
        edge_vals: list[float] = []
        for e_i in range(n_edges):
            u_loc = int(src_u_np[e_i])
            p_id = int(src_p_np[e_i])
            g_id = int(src_unique_np[u_loc])
            vox_i = int(self.neuron_voxel_idx_np[g_id])
            # Scale slightly so voxel-local concentration reflects spatially concentrated release
            w_eff = float(src_w_np[e_i]) * float(rel_step_np[p_id]) * interval_scale
            if w_eff > 0.0:
                dst_flat.append(vox_i * NUM_NEUROPEPTIDES + p_id)
                edge_cols.append(e_i)
                edge_vals.append(w_eff)

        self._pep_dst_flat, self._w_rel_pep_csr = _build_deterministic_csr(
            dst_flat, edge_cols, edge_vals, max(1, n_edges), dev
        )
        self._pep_bound_matrix = peptides
        self._pep_has_sources = int(self._pep_dst_flat.numel()) > 0

    @torch.no_grad()
    def rebuild_from_engine(
        self,
        engine: MaleCNSEngine | None = None,
        *,
        peptides: NeuropeptideGPCRMatrix | None = None,
    ) -> None:
        """Rebuild arbor release CSR operators from updated `engine.tables_np` and invalidate CUDA Graph."""
        if engine is not None:
            self.engine = engine
        self._build_sources_arbors_and_targets()
        dev = self.device
        if self._mono_sp_buf.numel() != self._n_mono_cols:
            self._mono_sp_buf = torch.zeros(self._n_mono_cols, dtype=torch.float32, device=dev)
            self._mono_gr_buf = torch.zeros(self._n_mono_cols, dtype=torch.float32, device=dev)
            self._mono_col_buf = torch.zeros((self._n_mono_cols, 1), dtype=torch.float32, device=dev)
        if self._nos_sp_buf.numel() != self.num_nos_sources:
            self._nos_sp_buf = torch.zeros(self.num_nos_sources, dtype=torch.float32, device=dev)
            self._nos_hill_col = torch.zeros((self.num_nos_sources, 1), dtype=torch.float32, device=dev)
            self.nos_rate_hz = torch.zeros(self.num_nos_sources, dtype=torch.float32, device=dev)
        m_gather = int(self._gather_vox_idx.numel())
        if self._c_target_buf.shape[0] != m_gather:
            self._c_target_buf = torch.zeros((m_gather, NUM_SPECIES), dtype=torch.float32, device=dev)
        torch.index_select(self.c_grid, 0, self._gather_vox_idx, out=self._c_target_buf)
        if self.c_pep_grid is not None:
            pep_target = peptides if peptides is not None else self._pep_bound_matrix
            if pep_target is not None:
                self._bind_peptide_sources(pep_target)
        # Invalidate captured CUDA Graph because CSR tensor addresses were replaced
        self._cg = None
        self._cg_eng = None

    # -----------------------------------------------------------------------
    # 4. Core Zero-Allocation Coalesced PDE Step & Win32-Safe CUDAGraph
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def _run_pde_step_core(self, eng: MaleCNSEngine) -> None:
        """Branchless coalesced 1 ms release + 3D EG-anisotropic diffusion + MM-uptake + gather."""
        sin = self._step_in_gpu
        no_rel_s = sin[3]
        eg_slp = sin[20]
        q_nos = sin[21]
        alpha_nos = sin[22]
        bath_k_dt = sin[23]
        gr_scale = sin[24]
        c_max = float(self.config.c_max_uM)
        eg_min = float(self.config.eg_min_permeability)
        nos_th = float(self.config.nos_thresh_hz)
        nos_kh2 = float(self.config.nos_k_half_hz) ** 2

        # 1a. Deterministic spike + graded monoamine release into unipolar arbor voxels
        if self._has_mono_rel:
            sp_src = eng.presyn_gated_spikes_1d() if hasattr(eng, "presyn_gated_spikes_1d") else eng.last_spikes
            torch.index_select(sp_src, 0, self._mono_col_neuron, out=self._mono_sp_buf)
            torch.index_select(eng.graded_release, 0, self._mono_col_neuron, out=self._mono_gr_buf)
            self._mono_sp_buf.add_(self._mono_gr_buf * gr_scale)
            self._mono_sp_buf.mul_(self._rel_scale_3.index_select(0, self._mono_col_species))
            self._mono_col_buf.squeeze(1).copy_(self._mono_sp_buf)
            mono_delta = torch.sparse.mm(self._w_rel_mono_csr, self._mono_col_buf).squeeze(1)
            self.c_grid.view(-1).index_add_(0, self._mono_dst_flat, mono_delta)

        # 1b. Activity-gated NOS -> NO synthesis (Aso et al. 2019: > 12 Hz burst cooperativity)
        if self._has_no_rel:
            torch.index_select(eng.last_spikes, 0, self._nos_src_idx, out=self._nos_sp_buf)
            self.nos_rate_hz.mul_(q_nos).add_(self._nos_sp_buf * alpha_nos)
            ex = (self.nos_rate_hz - nos_th).clamp_min_(0.0)
            ex2 = ex * ex
            hill_no = (ex2 / (nos_kh2 + ex2)) * self._nos_src_gain * no_rel_s
            self._nos_hill_col.squeeze(1).copy_(hill_no)
            no_delta = torch.sparse.mm(self._w_rel_no_csr, self._nos_hill_col).squeeze(1)
            self.c_grid[:, 3].index_add_(0, self._no_dst_vox, no_delta)

        # 1c. Exogenous bath perfusion (OA channel 1 / 5-HT channel 2; strictly 0.0 when bath == 0)
        torch.sub(self._bath_4, self.c_grid, out=self._flux_buf)
        self._flux_buf.clamp_min_(0.0).mul_(self._tissue_mask_f).mul_(bath_k_dt)
        self.c_grid.add_(self._flux_buf)

        # 2. Live EG-gated anisotropic face permeability + exact conservative 6-neighbor stencil
        torch.mul(self._eg_in_gpu, eg_slp, out=self._eg_eff_16)
        self._eg_eff_16.clamp_(0.0, 2.0)
        torch.index_select(self._eg_eff_16, 0, self.voxel_region_id, out=self._eg_self.squeeze(1))
        torch.index_select(self._eg_eff_16, 0, self._nbr_reg_flat, out=self._eg_nbr_flat)
        self._eg_nbr_2d.add_(self._eg_self).mul_(self._half_eg_face_2d)
        self._eg_face_3d.squeeze(2).copy_(self._eg_nbr_2d)
        torch.mul(self._eg_face_3d, self._neg_eta_eg_4, out=self._perm_buf)
        self._perm_buf.add_(1.0).clamp_min_(eg_min).mul_(self._nbr_inv_h2)

        torch.index_select(self.c_grid, 0, self._nbr_idx_flat, out=self._c_nbr_flat)
        self._c_nbr_3d.sub_(self.c_grid.unsqueeze(1)).mul_(self._perm_buf)
        torch.sum(self._c_nbr_3d, dim=1, out=self._flux_buf)
        self.c_grid.addcmul_(self._flux_buf, self._d_dt_4).clamp_min_(0.0)

        # 3. Unconditionally positive exponential Michaelis-Menten uptake + first-order clearance
        torch.add(self.c_grid, self._km_4, out=self._k_eff_buf)
        torch.mul(self._vmax_grid, self._neg_vmax_dt_4, out=self._flux_buf)
        self._flux_buf.div_(self._k_eff_buf).add_(self._neg_kbg_dt_4).exp_()
        self.c_grid.mul_(self._flux_buf).mul_(self._tissue_mask_f).clamp_(0.0, c_max)

        # 4. Coalesced receptor-target gather (float4 vector load on (V_total, 4))
        torch.index_select(self.c_grid, 0, self._gather_vox_idx, out=self._c_target_buf)

    def _capture_cuda_graph(self, eng: MaleCNSEngine) -> bool:
        """Capture Win32-safe CUDA Graph on a dedicated warmup stream with exact zero side effects."""
        if self._cg_disabled or self.device.type != "cuda":
            return False
        snap_c = self.c_grid.clone()
        snap_nos = self.nos_rate_hz.clone()
        snap_tgt = self._c_target_buf.clone()
        try:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run_pde_step_core(eng)
            torch.cuda.current_stream(self.device).wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._run_pde_step_core(eng)

            self._cg = graph
            self._cg_eng = eng
            ok = True
        except RuntimeError:
            self._cg_disabled = True
            self._cg = None
            self._cg_eng = None
            ok = False
        finally:
            self.c_grid.copy_(snap_c)
            self.nos_rate_hz.copy_(snap_nos)
            self._c_target_buf.copy_(snap_tgt)
        return ok

    @torch.no_grad()
    def _step_peptides_5ms(
        self,
        peptides: NeuropeptideGPCRMatrix | None,
        d_temp_scale: float,
        bg_clear_mult: float,
    ) -> None:
        """Advance optional 32-neuropeptide 3D volume-transmission field on mod-5 cadence."""
        if self.c_pep_grid is None:
            return
        cfg = self.config
        dt_pep_s = self.dt_s * float(cfg.peptide_update_interval_ms)

        if peptides is not None:
            if self._pep_bound_matrix is not peptides:
                self._bind_peptide_sources(peptides)
            if self._pep_has_sources:
                ca_e = peptides.ca_src_hz.index_select(0, peptides._edge_src_u)
                ex_e = (ca_e - peptides._edge_ca_thresh).clamp_min_(0.0)
                ex2 = ex_e * ex_e
                edge_hill = (ex2 / (peptides._edge_ca_kh2 + ex2)).unsqueeze(1)
                pep_delta = torch.sparse.mm(self._w_rel_pep_csr, edge_hill).squeeze(1)
                self.c_pep_grid.view(-1).index_add_(0, self._pep_dst_flat, pep_delta)

        # Reuse precomputed EG-face average `_eg_face_3d` from the 1 ms PDE step
        eg_min = float(cfg.eg_min_permeability)
        torch.mul(self._eg_face_3d, float(cfg.eta_eg_pep), out=self._pep_perm_1)
        self._pep_perm_1.neg_().add_(1.0).clamp_min_(eg_min).mul_(self._nbr_inv_h2)

        torch.index_select(self.c_pep_grid, 0, self._nbr_idx_flat, out=self._pep_nbr_flat)
        self._pep_nbr_3d.sub_(self.c_pep_grid.unsqueeze(1))
        self._pep_nbr_3d.mul_(self._pep_perm_1)
        torch.sum(self._pep_nbr_3d, dim=1, out=self._pep_flux_buf)
        d_pep_dt = float(cfg.d_eff_pep_um2_s) * d_temp_scale * dt_pep_s
        self.c_pep_grid.add_(self._pep_flux_buf, alpha=d_pep_dt).clamp_min_(0.0)

        # Exponential peptidase clearance
        decay = torch.exp(-(self._k_pep_bg_32 * (dt_pep_s * bg_clear_mult)))
        self.c_pep_grid.mul_(decay).mul_(self._tissue_mask_f).clamp_(0.0, float(cfg.pep_c_max))

    @torch.no_grad()
    def _sync_engine_scalars(self, eng: MaleCNSEngine) -> None:
        """Optional direct regional spatial -> engine scalar pool sync (only when `replace_engine_scalars=True`)."""
        def _reg_mean_t(vox_idx: torch.Tensor, sp: int) -> torch.Tensor:
            if vox_idx.numel() == 0:
                return self.c_grid.new_zeros(1)
            return self.c_grid[:, sp].index_select(0, vox_idx).mean().unsqueeze(0)

        if hasattr(eng, "c_oa_vuma1"):
            eng.c_oa_vuma1.copy_(_reg_mean_t(self._vox_vuma1, 1))
        if hasattr(eng, "c_oa_optic"):
            eng.c_oa_optic.copy_(_reg_mean_t(self._vox_ol_both, 1))
        if hasattr(eng, "c_5ht_al"):
            eng.c_5ht_al.copy_(_reg_mean_t(self._vox_al_both, 2))
        if hasattr(eng, "c_5ht_cx"):
            eng.c_5ht_cx.copy_(_reg_mean_t(self._vox_cx, 2))
        if hasattr(eng, "c_da_cx"):
            eng.c_da_cx.copy_(_reg_mean_t(self._vox_cx, 0))
        if hasattr(eng, "c_da_fb"):
            eng.c_da_fb.copy_(_reg_mean_t(self._vox_cx, 0))
        if hasattr(eng, "c_da_ppl2"):
            eng.c_da_ppl2.copy_(_reg_mean_t(self._vox_mb_both, 0))

    @torch.no_grad()
    def step_1ms(
        self,
        engine: MaleCNSEngine | None = None,
        *,
        glia: GliaMetabolismSleepEngine | None = None,
        peptides: NeuropeptideGPCRMatrix | None = None,
        is_sleeping: bool = False,
        sleep_stage: int | None = None,
        enable_release: bool = True,
        enable_clearance: bool = True,
        return_metrics: bool = False,
    ) -> dict[str, float]:
        """Advance 3D neuromodulator volume transmission and EG-gated diffusion by 1.0 ms.

        Executes with zero host-device scalar synchronizations when `return_metrics=False`.
        """
        eng = self.engine if engine is None else engine
        cfg = self.config
        dt_ms = self.dt_ms
        dt_s = self.dt_s

        # Determine sleep stage without any GPU sync
        if sleep_stage is not None:
            stage = int(sleep_stage)
        elif glia is not None:
            stage = int(getattr(glia, "_last_sleep_stage", 0))
        else:
            stage = 2 if is_sleeping else 0
        eff_sleeping = bool(is_sleeping or (stage > 0))

        # Ectotherm temperature scaling (Stokes-Einstein diffusion + Q10 transporter kinetics)
        temp_c = float(getattr(eng, "body_temp_c", cfg.temp_ref_c))
        if abs(temp_c - self._cached_temp_c) > 1e-6:
            self._cached_temp_c = temp_c
            self._cached_d_temp_scale = _stokes_einstein_d_scale(temp_c, cfg.temp_ref_c)
            self._cached_q10_up = float(cfg.q10_uptake) ** ((temp_c - float(cfg.temp_ref_c)) / 10.0)
        d_temp_scale = self._cached_d_temp_scale
        q10_up = self._cached_q10_up

        # Pharmacology hooks (plain Python floats on MaleCNSEngine -> zero GPU sync)
        da_synth = max(0.0, float(getattr(eng, "pharm_da_synth_scale", 1.0)))
        ca_rel = max(0.0, float(getattr(eng, "pharm_ca_rel_avail", 1.0)))
        bath_oa = max(float(self.bath_oa_uM), max(0.0, float(getattr(eng, "pharm_oa_bath", 0.0))))
        bath_5ht = max(float(self.bath_5ht_uM), max(0.0, float(getattr(eng, "pharm_5ht_bath", 0.0))))

        rel_flag = 1.0 if enable_release else 0.0
        clr_flag = 1.0 if enable_clearance else 0.0
        sleep_clr = float(cfg.sleep_clearance_mult) if eff_sleeping else 1.0
        eg_slp = float(cfg.sleep_stage2_eg_scale) if stage == 2 else 1.0

        dt_d = dt_s * d_temp_scale
        neg_dt_clr = -dt_s * clr_flag * sleep_clr
        up_da = neg_dt_clr * max(0.0, float(self.ddat_scale)) * q10_up
        up_5ht = neg_dt_clr * max(0.0, float(self.dsert_scale)) * q10_up
        d_eff_np = self._d_eff_np
        k_bg_np = self._k_bg_np

        sc = self._step_in_np
        sc[0] = rel_flag * da_synth * ca_rel * float(cfg.release_da_uM_per_spike)
        sc[1] = rel_flag * ca_rel * float(cfg.release_oa_uM_per_spike)
        sc[2] = rel_flag * ca_rel * float(cfg.release_5ht_uM_per_spike)
        sc[3] = rel_flag * ca_rel * float(cfg.nos_release_uM_s) * dt_s
        sc[4] = d_eff_np[0] * dt_d
        sc[5] = d_eff_np[1] * dt_d
        sc[6] = d_eff_np[2] * dt_d
        sc[7] = d_eff_np[3] * dt_d
        sc[8] = up_da
        sc[9] = 0.0
        sc[10] = up_5ht
        sc[11] = 0.0
        sc[12] = k_bg_np[0] * neg_dt_clr
        sc[13] = k_bg_np[1] * neg_dt_clr
        sc[14] = k_bg_np[2] * neg_dt_clr
        sc[15] = k_bg_np[3] * neg_dt_clr
        sc[16] = 0.0
        sc[17] = bath_oa
        sc[18] = bath_5ht
        sc[19] = 0.0
        sc[20] = eg_slp
        self._step_in_gpu.copy_(self._step_in_cpu, non_blocking=True)

        # Live GPU-to-GPU EG barrier read (zero host sync!)
        if glia is not None and hasattr(glia, "eg_barrier"):
            self._eg_in_gpu.copy_(glia.eg_barrier)
        else:
            self._eg_in_gpu.copy_(self.eg_barrier)

        # Execute PDE + gather via Win32-safe CUDAGraph or eager fallback
        use_cg = False
        if (not self._cg_disabled) and self.device.type == "cuda":
            if self._cg is None or self._cg_eng is not eng:
                use_cg = self._capture_cuda_graph(eng)
            else:
                use_cg = True

        if use_cg:
            self._cg.replay()
        else:
            self._run_pde_step_core(eng)

        self.step_counter += 1
        self.sim_time_ms += dt_ms

        # Optional 5-ms-strided 32-neuropeptide 3D field
        if self.c_pep_grid is not None and (self.step_counter % max(1, int(cfg.peptide_update_interval_ms))) == 0:
            self._step_peptides_5ms(peptides, d_temp_scale, clr_flag * sleep_clr)

        if cfg.replace_engine_scalars:
            self._sync_engine_scalars(eng)

        return self.spatial_summary() if return_metrics else {}

    # -----------------------------------------------------------------------
    # 5. Fast Target Sampling, Point Injection, & Regional Readouts
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def reset_state(self) -> None:
        """Reset all 3D concentrations, NOS rate EMAs, scales, and clocks to quiet rest."""
        self.c_grid.zero_()
        self.nos_rate_hz.zero_()
        self._c_target_buf.zero_()
        self.eg_barrier.fill_(1.0)
        self._eg_in_gpu.fill_(1.0)
        if self.c_pep_grid is not None:
            self.c_pep_grid.zero_()
        self.ddat_scale = 1.0
        self.dsert_scale = 1.0
        self.bath_oa_uM = 0.0
        self.bath_5ht_uM = 0.0
        self.sim_time_ms = 0.0
        self.step_counter = 0

    @torch.no_grad()
    def gather_targets(self) -> torch.Tensor:
        """Return precomputed `(M_tgt, 4)` neuromodulator concentrations `[DA, OA, 5-HT, NO]`."""
        return self._c_target_buf

    @torch.no_grad()
    def gather_all_neurons(self) -> torch.Tensor:
        """Gather `(N, 4)` `[DA, OA, 5-HT, NO]` concentrations at every neuron's 3D voxel."""
        if self.config.gather_all_in_step:
            return self._c_target_buf
        return torch.index_select(self.c_grid, 0, self.neuron_voxel_idx)

    def brain_view(self) -> torch.Tensor:
        """Return `(Nx_b, Ny_b, Nz_b, 4)` reshaped view of the Brain concentration grid."""
        return self.c_grid[: self.n_brain_voxels].view(*self.brain_shape, NUM_SPECIES)

    def vnc_view(self) -> torch.Tensor:
        """Return `(Nx_v, Ny_v, Nz_v, 4)` reshaped view of the VNC concentration grid."""
        return self.c_grid[self.n_brain_voxels :].view(*self.vnc_shape, NUM_SPECIES)

    def voxel_index_brain(self, ix: int, iy: int, iz: int) -> int:
        """Convert Brain 3D voxel coordinates `(ix, iy, iz)` to flat packed index `0..V_brain-1`."""
        nx, ny, nz = self.brain_shape
        if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
            raise IndexError(f"Brain voxel {(ix, iy, iz)} outside shape {self.brain_shape}")
        return (int(ix) * ny + int(iy)) * nz + int(iz)

    def voxel_index_vnc(self, ix: int, iy: int, iz: int) -> int:
        """Convert VNC 3D voxel coordinates `(ix, iy, iz)` to flat packed index `V_brain..V_total-1`."""
        nx, ny, nz = self.vnc_shape
        if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
            raise IndexError(f"VNC voxel {(ix, iy, iz)} outside shape {self.vnc_shape}")
        return self.n_brain_voxels + (int(ix) * ny + int(iy)) * nz + int(iz)

    def xyz_to_voxel(self, xyz_um: Sequence[float] | np.ndarray) -> int:
        """Map a physical 3D coordinate `(x, y, z)` in um to its nearest packed voxel index."""
        pt = np.asarray(xyz_um, dtype=np.float32).reshape(3)
        if float(pt[2]) >= float(self.config.cervical_split_z_um):
            sh = self.vnc_shape
            ijk = np.floor((pt - self._vnc_min_np) / self._vnc_spacing_np).astype(np.int64)
            ix = int(np.clip(ijk[0], 0, sh[0] - 1))
            iy = int(np.clip(ijk[1], 0, sh[1] - 1))
            iz = int(np.clip(ijk[2], 0, sh[2] - 1))
            return self.voxel_index_vnc(ix, iy, iz)
        sh = self.brain_shape
        ijk = np.floor((pt - self._brain_min_np) / self._brain_spacing_np).astype(np.int64)
        ix = int(np.clip(ijk[0], 0, sh[0] - 1))
        iy = int(np.clip(ijk[1], 0, sh[1] - 1))
        iz = int(np.clip(ijk[2], 0, sh[2] - 1))
        return self.voxel_index_brain(ix, iy, iz)

    @torch.no_grad()
    def inject_voxel_source(self, voxel_idx: int, species: int | str, amount_uM: float) -> float:
        """Add `amount_uM` directly to a single tissue voxel `voxel_idx` for `species`."""
        sid = _resolve_species_id(species)
        v = int(voxel_idx)
        if not (0 <= v < self.n_total_voxels):
            raise IndexError(f"Voxel index {v} out of range [0, {self.n_total_voxels - 1}]")
        amt = float(amount_uM)
        if amt <= 0.0 or (not bool(self.tissue_mask_np[v])):
            return 0.0
        self.c_grid[v, sid].add_(amt).clamp_(0.0, float(self.config.c_max_uM))
        if self._gather_vox_idx.numel() > 0:
            torch.index_select(self.c_grid, 0, self._gather_vox_idx, out=self._c_target_buf)
        return amt

    @torch.no_grad()
    def inject_point_source_um(
        self,
        xyz_um: Sequence[float] | np.ndarray,
        species: int | str,
        amount: float,
        *,
        trilinear: bool = True,
    ) -> float:
        """Inject a localized neuromodulator bolus at physical `(x, y, z)` um with exact conservation.

        When `trilinear=True` (default), distributes `amount` across the 8 surrounding tissue
        corners of the corresponding Brain (`z < 430 um`) or VNC (`z >= 430 um`) grid with
        weights summing strictly to `1.0` (zero Brain<->VNC cross-leakage).
        """
        sid = _resolve_species_id(species)
        amt = float(amount)
        if amt <= 0.0:
            return 0.0
        pt = np.asarray(xyz_um, dtype=np.float32).reshape(3)
        in_vnc = float(pt[2]) >= float(self.config.cervical_split_z_um)

        if trilinear:
            if in_vnc:
                v_arr, w_arr = _trilinear_grid_weights(
                    pt,
                    self._vnc_min_np,
                    self._vnc_spacing_np,
                    self.vnc_shape,
                    self._tissue_v_3d,
                    self.n_brain_voxels,
                    self._vnc_tissue_xyz,
                    self._vnc_tissue_lin,
                )
            else:
                v_arr, w_arr = _trilinear_grid_weights(
                    pt,
                    self._brain_min_np,
                    self._brain_spacing_np,
                    self.brain_shape,
                    self._tissue_b_3d,
                    0,
                    self._brain_tissue_xyz,
                    self._brain_tissue_lin,
                )
        else:
            v0 = self.xyz_to_voxel(pt)
            if not bool(self.tissue_mask_np[v0]):
                t_xyz = self._vnc_tissue_xyz if in_vnc else self._brain_tissue_xyz
                t_lin = self._vnc_tissue_lin if in_vnc else self._brain_tissue_lin
                if len(t_lin) == 0:
                    return 0.0
                v0 = int(t_lin[int(np.argmin(np.sum((t_xyz - pt[None, :]) ** 2, axis=1)))])
            v_arr = np.array([v0], dtype=np.int64)
            w_arr = np.array([1.0], dtype=np.float32)

        v_t = torch.from_numpy(v_arr).to(device=self.device, dtype=torch.long)
        w_t = torch.from_numpy((w_arr * amt).astype(np.float32)).to(device=self.device, dtype=torch.float32)
        self.c_grid[:, sid].index_add_(0, v_t, w_t)
        self.c_grid[:, sid].clamp_(0.0, float(self.config.c_max_uM))
        if self._gather_vox_idx.numel() > 0:
            torch.index_select(self.c_grid, 0, self._gather_vox_idx, out=self._c_target_buf)
        return float(w_arr.sum() * amt)

    @torch.no_grad()
    def inject_point_source(
        self,
        species: int | str,
        xyz_um: Sequence[float] | np.ndarray,
        amount_uM: float,
        *,
        trilinear: bool = True,
    ) -> float:
        """Convenience alias for `inject_point_source_um(xyz_um, species, amount_uM)`."""
        return self.inject_point_source_um(xyz_um, species, amount_uM, trilinear=trilinear)

    @torch.no_grad()
    def inject_peptide_point_source_um(
        self,
        xyz_um: Sequence[float] | np.ndarray,
        peptide: int | str,
        amount: float,
    ) -> float:
        """Inject a localized bolus into the optional 32-neuropeptide 3D grid."""
        if self.c_pep_grid is None:
            raise RuntimeError("Spatial neuropeptide layer is disabled (enable_spatial_peptides=False)")
        if isinstance(peptide, (int, np.integer)):
            pid = int(peptide)
            if not (0 <= pid < NUM_NEUROPEPTIDES):
                raise ValueError(f"Peptide id {pid} out of range [0, {NUM_NEUROPEPTIDES - 1}]")
        else:
            key = str(peptide).strip()
            if key in PEPTIDE_NAME_TO_ID:
                pid = PEPTIDE_NAME_TO_ID[key]
            else:
                low = key.lower()
                matches = [p_id for nm, p_id in PEPTIDE_NAME_TO_ID.items() if nm.lower() == low]
                if not matches:
                    raise KeyError(f"Unknown neuropeptide {peptide!r}; valid: {PEPTIDE_NAMES_32}")
                pid = matches[0]

        amt = float(amount)
        if amt <= 0.0:
            return 0.0
        pt = np.asarray(xyz_um, dtype=np.float32).reshape(3)
        in_vnc = float(pt[2]) >= float(self.config.cervical_split_z_um)
        if in_vnc:
            v_arr, w_arr = _trilinear_grid_weights(
                pt,
                self._vnc_min_np,
                self._vnc_spacing_np,
                self.vnc_shape,
                self._tissue_v_3d,
                self.n_brain_voxels,
                self._vnc_tissue_xyz,
                self._vnc_tissue_lin,
            )
        else:
            v_arr, w_arr = _trilinear_grid_weights(
                pt,
                self._brain_min_np,
                self._brain_spacing_np,
                self.brain_shape,
                self._tissue_b_3d,
                0,
                self._brain_tissue_xyz,
                self._brain_tissue_lin,
            )
        v_t = torch.from_numpy(v_arr).to(device=self.device, dtype=torch.long)
        w_t = torch.from_numpy((w_arr * amt).astype(np.float32)).to(device=self.device, dtype=torch.float32)
        self.c_pep_grid[:, pid].index_add_(0, v_t, w_t)
        self.c_pep_grid[:, pid].clamp_(0.0, float(self.config.pep_c_max))
        return float(w_arr.sum() * amt)

    @torch.no_grad()
    def sample_at_um(self, xyz_um: Sequence[float] | np.ndarray | torch.Tensor) -> torch.Tensor:
        """Trilinearly interpolate `[DA, OA, 5-HT, NO]` concentrations at `(3,)` or `(K, 3)` um coords."""
        arr = xyz_um.detach().cpu().numpy() if isinstance(xyz_um, torch.Tensor) else np.asarray(xyz_um, dtype=np.float32)
        single = arr.ndim == 1
        pts = arr.reshape(-1, 3).astype(np.float32, copy=False)
        out = torch.zeros((len(pts), NUM_SPECIES), dtype=torch.float32, device=self.device)
        z_split = float(self.config.cervical_split_z_um)
        for i, pt in enumerate(pts):
            if float(pt[2]) >= z_split:
                v_arr, w_arr = _trilinear_grid_weights(
                    pt,
                    self._vnc_min_np,
                    self._vnc_spacing_np,
                    self.vnc_shape,
                    self._tissue_v_3d,
                    self.n_brain_voxels,
                    self._vnc_tissue_xyz,
                    self._vnc_tissue_lin,
                )
            else:
                v_arr, w_arr = _trilinear_grid_weights(
                    pt,
                    self._brain_min_np,
                    self._brain_spacing_np,
                    self.brain_shape,
                    self._tissue_b_3d,
                    0,
                    self._brain_tissue_xyz,
                    self._brain_tissue_lin,
                )
            v_t = torch.from_numpy(v_arr).to(device=self.device, dtype=torch.long)
            w_t = torch.from_numpy(w_arr).to(device=self.device, dtype=torch.float32).unsqueeze(1)
            out[i].copy_((self.c_grid.index_select(0, v_t) * w_t).sum(dim=0))
        return out[0] if single else out

    @torch.no_grad()
    def region_mean_uM(self, region_id: int | str, species: int | str) -> float:
        """Return mean tissue concentration (uM) of `species` across glial compartment `region_id`."""
        rid = _resolve_region_id(region_id)
        sid = _resolve_species_id(species)
        vox = self._region_voxel_indices[rid]
        if vox.numel() == 0:
            return 0.0
        return float(self.c_grid[:, sid].index_select(0, vox).mean().item())

    @torch.no_grad()
    def region_max_uM(self, region_id: int | str, species: int | str) -> float:
        """Return peak tissue concentration (uM) of `species` across glial compartment `region_id`."""
        rid = _resolve_region_id(region_id)
        sid = _resolve_species_id(species)
        vox = self._region_voxel_indices[rid]
        if vox.numel() == 0:
            return 0.0
        return float(self.c_grid[:, sid].index_select(0, vox).max().item())

    @torch.no_grad()
    def cfl_numbers(self, temp_c: float | None = None) -> dict[str, dict[str, float]]:
        """Compute exact 6-neighbor FTCS CFL numbers `dt * D_eff(T) * (dx^-2 + dy^-2 + dz^-2)`."""
        t_c = float(getattr(self.engine, "body_temp_c", self.config.temp_ref_c)) if temp_c is None else float(temp_c)
        d_scale = _stokes_einstein_d_scale(t_c, self.config.temp_ref_c)
        cfg = self.config
        inv_h2_brain = float(sum(1.0 / (h * h) for h in self.brain_spacing_um))
        inv_h2_vnc = float(sum(1.0 / (h * h) for h in self.vnc_spacing_um))
        d_map = {
            "DA": float(cfg.d_eff_da_um2_s) * d_scale,
            "OA": float(cfg.d_eff_oa_um2_s) * d_scale,
            "5-HT": float(cfg.d_eff_5ht_um2_s) * d_scale,
            "NO": float(cfg.d_eff_no_um2_s) * d_scale,
        }
        out = {
            "brain": {k: self.dt_s * d_val * inv_h2_brain for k, d_val in d_map.items()},
            "vnc": {k: self.dt_s * d_val * inv_h2_vnc for k, d_val in d_map.items()},
        }
        if cfg.enable_spatial_peptides:
            dt_p = self.dt_s * float(cfg.peptide_update_interval_ms)
            d_p = float(cfg.d_eff_pep_um2_s) * d_scale
            out["brain"]["peptides_5ms"] = dt_p * d_p * inv_h2_brain
            out["vnc"]["peptides_5ms"] = dt_p * d_p * inv_h2_vnc
        return out

    @torch.no_grad()
    def spatial_summary(self) -> dict[str, float]:
        """Return compact telemetry summary using a single batched GPU->CPU transfer."""
        tissue_c = self.c_grid[self.tissue_mask]
        z0 = self.c_grid.new_zeros(())

        def _rmean(vox: torch.Tensor, sp: int) -> torch.Tensor:
            return self.c_grid[:, sp].index_select(0, vox).mean() if vox.numel() > 0 else z0

        packed = torch.stack([
            tissue_c[:, 0].mean() if tissue_c.numel() > 0 else z0,
            tissue_c[:, 1].mean() if tissue_c.numel() > 0 else z0,
            tissue_c[:, 2].mean() if tissue_c.numel() > 0 else z0,
            tissue_c[:, 3].mean() if tissue_c.numel() > 0 else z0,
            tissue_c[:, 0].max() if tissue_c.numel() > 0 else z0,
            tissue_c[:, 1].max() if tissue_c.numel() > 0 else z0,
            tissue_c[:, 2].max() if tissue_c.numel() > 0 else z0,
            tissue_c[:, 3].max() if tissue_c.numel() > 0 else z0,
            _rmean(self._vox_mb_both, 0),
            _rmean(self._vox_cx, 0),
            _rmean(self._vox_mb_both, 3),
            _rmean(self._vox_vuma1, 1),
            _rmean(self._vox_ol_both, 1),
            _rmean(self._vox_vnc_all, 1),
            _rmean(self._vox_al_both, 2),
            _rmean(self._vox_cx, 2),
        ]).detach().cpu().tolist()

        out: dict[str, float] = {
            "sim_time_ms": float(self.sim_time_ms),
            "step_counter": float(self.step_counter),
            "ddat_scale": float(self.ddat_scale),
            "dsert_scale": float(self.dsert_scale),
            "mean_da_uM": float(packed[0]),
            "mean_oa_uM": float(packed[1]),
            "mean_5ht_uM": float(packed[2]),
            "mean_no_uM": float(packed[3]),
            "max_da_uM": float(packed[4]),
            "max_oa_uM": float(packed[5]),
            "max_5ht_uM": float(packed[6]),
            "max_no_uM": float(packed[7]),
            "spatial_c_da_mb": float(packed[8]),
            "spatial_c_da_cx": float(packed[9]),
            "spatial_c_no_mb": float(packed[10]),
            "spatial_c_oa_vuma1": float(packed[11]),
            "spatial_c_oa_optic": float(packed[12]),
            "spatial_c_oa_vnc": float(packed[13]),
            "spatial_c_5ht_al": float(packed[14]),
            "spatial_c_5ht_cx": float(packed[15]),
        }
        if self.c_pep_grid is not None:
            p_vals = torch.stack([self.c_pep_grid.mean(), self.c_pep_grid.max()]).detach().cpu().tolist()
            out["mean_pep_uM"] = float(p_vals[0])
            out["max_pep_uM"] = float(p_vals[1])
        return out

    # -----------------------------------------------------------------------
    # 6. Pickle-Free Zero-Drift Checkpointing (`state_dict` & `state_dict_numpy`)
    # -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Serialize complete dynamic 3D neuromodulator state (PyTorch dict, `0.0` drift)."""
        sd: dict[str, Any] = {
            "num_neurons": int(self.num_neurons),
            "brain_shape": tuple(self.brain_shape),
            "vnc_shape": tuple(self.vnc_shape),
            "sim_time_ms": float(self.sim_time_ms),
            "step_counter": int(self.step_counter),
            "ddat_scale": float(self.ddat_scale),
            "dsert_scale": float(self.dsert_scale),
            "bath_oa_uM": float(self.bath_oa_uM),
            "bath_5ht_uM": float(self.bath_5ht_uM),
            "c_grid": self.c_grid.detach().cpu().clone(),
            "nos_rate_hz": self.nos_rate_hz.detach().cpu().clone(),
            "eg_barrier": self.eg_barrier.detach().cpu().clone(),
            "scales": torch.tensor(
                [self.ddat_scale, self.dsert_scale, self.bath_oa_uM, self.bath_5ht_uM],
                dtype=torch.float64,
            ),
        }
        if self.c_pep_grid is not None:
            sd["c_pep_grid"] = self.c_pep_grid.detach().cpu().clone()
        return sd

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete dynamic 3D neuromodulator state with exact `0.0` drift.

        Backward-compatible: if `state` is empty or lacks spatial keys, resets cleanly to rest.
        """
        if not state or ("c_grid" not in state and "conc_grid" not in state):
            self.reset_state()
            return

        if "num_neurons" in state and int(state["num_neurons"]) != self.num_neurons:
            raise ValueError(
                f"SpatialNeuromodulatorGrid neuron count mismatch: "
                f"state has {state['num_neurons']}, grid has {self.num_neurons}"
            )
        if "brain_shape" in state and tuple(int(x) for x in state["brain_shape"]) != self.brain_shape:
            raise ValueError(
                f"SpatialNeuromodulatorGrid brain_shape mismatch: "
                f"state has {tuple(state['brain_shape'])}, grid has {self.brain_shape}"
            )
        if "vnc_shape" in state and tuple(int(x) for x in state["vnc_shape"]) != self.vnc_shape:
            raise ValueError(
                f"SpatialNeuromodulatorGrid vnc_shape mismatch: "
                f"state has {tuple(state['vnc_shape'])}, grid has {self.vnc_shape}"
            )

        dev = self.device
        cg_src = state["c_grid"] if "c_grid" in state else state["conc_grid"]
        cg_t = cg_src if isinstance(cg_src, torch.Tensor) else torch.from_numpy(np.asarray(cg_src))
        self.c_grid.copy_(cg_t.to(device=dev, dtype=torch.float32))

        if "nos_rate_hz" in state:
            nr = state["nos_rate_hz"]
            nr_t = nr if isinstance(nr, torch.Tensor) else torch.from_numpy(np.asarray(nr))
            if nr_t.numel() == self.nos_rate_hz.numel():
                self.nos_rate_hz.copy_(nr_t.to(device=dev, dtype=torch.float32))
            else:
                self.nos_rate_hz.zero_()
        else:
            self.nos_rate_hz.zero_()

        if "eg_barrier" in state:
            eg = state["eg_barrier"]
            eg_t = eg if isinstance(eg, torch.Tensor) else torch.from_numpy(np.asarray(eg))
            self.eg_barrier.copy_(eg_t.to(device=dev, dtype=torch.float32))
        else:
            self.eg_barrier.fill_(1.0)

        if "scales" in state:
            sc_v = state["scales"]
            sc_list = sc_v.detach().cpu().tolist() if isinstance(sc_v, torch.Tensor) else list(np.asarray(sc_v).ravel())
            self.ddat_scale = float(sc_list[0]) if len(sc_list) >= 1 else 1.0
            self.dsert_scale = float(sc_list[1]) if len(sc_list) >= 2 else 1.0
            self.bath_oa_uM = float(sc_list[2]) if len(sc_list) >= 3 else 0.0
            self.bath_5ht_uM = float(sc_list[3]) if len(sc_list) >= 4 else 0.0
        else:
            self.ddat_scale = float(state.get("ddat_scale", 1.0))
            self.dsert_scale = float(state.get("dsert_scale", 1.0))
            self.bath_oa_uM = float(state.get("bath_oa_uM", 0.0))
            self.bath_5ht_uM = float(state.get("bath_5ht_uM", 0.0))

        self.sim_time_ms = float(state.get("sim_time_ms", 0.0))
        self.step_counter = int(state.get("step_counter", 0))

        if self.c_pep_grid is not None:
            pep_src = state.get("c_pep_grid", state.get("pep_grid", None))
            if pep_src is not None:
                p_t = pep_src if isinstance(pep_src, torch.Tensor) else torch.from_numpy(np.asarray(pep_src))
                self.c_pep_grid.copy_(p_t.to(device=dev, dtype=torch.float32))
            else:
                self.c_pep_grid.zero_()

        # Refresh cached receptor target gather buffer immediately upon restore
        torch.index_select(self.c_grid, 0, self._gather_vox_idx, out=self._c_target_buf)

    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        """Serialize strictly dynamic state to pickle-free NumPy arrays (`allow_pickle=False`)."""
        arrays: dict[str, np.ndarray] = {
            "num_neurons": np.array([int(self.num_neurons)], dtype=np.int64),
            "brain_shape": np.asarray(self.brain_shape, dtype=np.int64),
            "vnc_shape": np.asarray(self.vnc_shape, dtype=np.int64),
            "sim_time_ms": np.array([float(self.sim_time_ms)], dtype=np.float64),
            "step_counter": np.array([int(self.step_counter)], dtype=np.int64),
            "ddat_scale": np.array([float(self.ddat_scale)], dtype=np.float64),
            "dsert_scale": np.array([float(self.dsert_scale)], dtype=np.float64),
            "scales": np.array(
                [self.ddat_scale, self.dsert_scale, self.bath_oa_uM, self.bath_5ht_uM],
                dtype=np.float64,
            ),
            "conc_grid": self.c_grid.detach().cpu().numpy().copy(),
            "nos_rate_hz": self.nos_rate_hz.detach().cpu().numpy().copy(),
            "eg_barrier": self.eg_barrier.detach().cpu().numpy().copy(),
        }
        if self.c_pep_grid is not None:
            arrays["pep_grid"] = self.c_pep_grid.detach().cpu().numpy().copy()
        return arrays

    @torch.no_grad()
    def load_state_dict_numpy(self, state: dict[str, np.ndarray]) -> None:
        """Restore complete state from pickle-free NumPy dict (`allow_pickle=False`) with `0.0` drift."""
        if not state or ("conc_grid" not in state and "c_grid" not in state):
            self.reset_state()
            return
        parsed: dict[str, Any] = {
            "c_grid": torch.from_numpy(np.asarray(state.get("conc_grid", state.get("c_grid")))),
        }
        if "num_neurons" in state:
            parsed["num_neurons"] = int(np.asarray(state["num_neurons"]).ravel()[0])
        if "brain_shape" in state:
            parsed["brain_shape"] = tuple(int(x) for x in np.asarray(state["brain_shape"]).ravel())
        if "vnc_shape" in state:
            parsed["vnc_shape"] = tuple(int(x) for x in np.asarray(state["vnc_shape"]).ravel())
        if "sim_time_ms" in state:
            parsed["sim_time_ms"] = float(np.asarray(state["sim_time_ms"]).ravel()[0])
        if "step_counter" in state:
            parsed["step_counter"] = int(np.asarray(state["step_counter"]).ravel()[0])
        if "nos_rate_hz" in state:
            parsed["nos_rate_hz"] = torch.from_numpy(np.asarray(state["nos_rate_hz"]))
        if "eg_barrier" in state:
            parsed["eg_barrier"] = torch.from_numpy(np.asarray(state["eg_barrier"]))
        if "scales" in state:
            parsed["scales"] = torch.from_numpy(np.asarray(state["scales"]))
        else:
            if "ddat_scale" in state:
                parsed["ddat_scale"] = float(np.asarray(state["ddat_scale"]).ravel()[0])
            if "dsert_scale" in state:
                parsed["dsert_scale"] = float(np.asarray(state["dsert_scale"]).ravel()[0])
        if "pep_grid" in state:
            parsed["c_pep_grid"] = torch.from_numpy(np.asarray(state["pep_grid"]))
        elif "c_pep_grid" in state:
            parsed["c_pep_grid"] = torch.from_numpy(np.asarray(state["c_pep_grid"]))
        self.load_state_dict(parsed)

    def save_npz(self, path: str | Path, *, compressed: bool = False) -> Path:
        """Save strictly pickle-free `.npz` snapshot of dynamic 3D neuromodulator state."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.state_dict_numpy()
        with open(target, "wb") as fh:
            if compressed:
                np.savez_compressed(fh, **arrays)
            else:
                np.savez(fh, **arrays)
        return target

    @torch.no_grad()
    def load_npz(self, path: str | Path) -> None:
        """Load strictly pickle-free `.npz` snapshot (`allow_pickle=False`)."""
        with np.load(Path(path), allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        self.load_state_dict_numpy(data)


# Public alias for API ergonomics
SpatialNeuromodulatorEngine = SpatialNeuromodulatorGrid

__all__ = [
    "NUM_SPECIES",
    "SPECIES_NAMES",
    "SPECIES_NAME_TO_ID",
    "SpatialNeuromodConfig",
    "SpatialNeuromodulatorEngine",
    "SpatialNeuromodulatorGrid",
]
