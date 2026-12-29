"""Phase 2: Back-trace MaleCNS connectivity from T1_L tibia flexor/extensor MNs -> premotor INs -> DNs.

Computes:
  1. 1-hop direct presynaptic partners onto all 6 legs' `Ti_flex` (S/I/F) and `Ti_ext` (S/F) MNs,
     grouped by hemilineage/cell type and separated by NT sign (exc vs GABA/GluCla inh).
  2. 1-hop direct `DN -> leg MN` and 2-hop signed `DN -> VNC_IN -> leg MN` effective pathways
     using the actual CSR weight matrix (`w_tri`), across all 6 legs (`T1_L..T3_R`).
  3. Per-DN unilateral selectivity index `SI(leg) = |score(leg)| / sum_all_6(|score|)` for both
     flexion and extension, identifying top unilateral `T1_L`, `T1_R`, `T2_L`, `T2_R`, `T3_L`, `T3_R`
     DNs and bilateral homolog pairs.
  4. Saves machine-readable `experiments/results/phase2_motor/connectome_trace.json`.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

from flynet.core.malecns_engine import MaleCNSEngine
from flynet.data.loader import LEG_NAMES_6
from flynet.outputs.vnc_motor import PREMOTOR_IN_NAMES

_TARGET_LINEAGES = (
    "03A", "04B", "20A", "22A", "13A", "13B", "09A", "19A", "08A", "14A", "16B", "21A",
    "01A", "02A", "07B", "10B", "11A", "12A", "17A", "23B",
)


def _extract_signed_csr(eng: MaleCNSEngine) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    """Collapse delay bins into (N, N) CSR matrices: W_exc, W_gaba, W_glucl (pre -> post summed)."""
    t = eng.tables_np
    n = eng.num_neurons
    indptr = np.asarray(t["w_tri_indptr"], dtype=np.int64)
    indices = np.asarray(t["w_tri_indices"], dtype=np.int64)
    data = np.asarray(t["w_tri_data"], dtype=np.float32)

    mats = []
    for blk in range(3):
        r0 = blk * n
        r1 = (blk + 1) * n
        ip = indptr[r0 : r1 + 1]
        p0, p1 = int(ip[0]), int(ip[-1])
        ip_loc = ip - p0
        cols = indices[p0:p1] % n
        vals = data[p0:p1]
        m = sparse.csr_matrix((vals, cols, ip_loc), shape=(n, n), dtype=np.float32)
        m.sum_duplicates()
        mats.append(m)
    return mats[0], mats[1], mats[2]


def _match_lineage(cell_type: str, hemilineage: str = "") -> str:
    s = f"{hemilineage} {cell_type}"
    for lin in _TARGET_LINEAGES:
        if f"IN{lin}" in cell_type or s.startswith(lin) or f" {lin}" in s or f"_{lin}" in s:
            return lin
    return ""


def trace_preset(preset: str = "fast_75k") -> dict:
    eng = MaleCNSEngine(preset=preset, device="cpu")
    n = eng.num_neurons
    t = eng.tables_np
    ct = np.asarray(t["cell_types"]).astype(str)
    sides = np.asarray(t["sides"]).astype(str)
    sc = np.asarray(t["super_class"]).astype(str) if "super_class" in t else np.full(n, "", dtype=str)
    hemi = np.asarray(t["hemilineage"]).astype(str) if "hemilineage" in t else np.full(n, "", dtype=str)
    nt_code = np.asarray(t["nt_code"], dtype=np.int32) if "nt_code" in t else np.zeros(n, dtype=np.int32)

    w_exc, w_gaba, w_glucl = _extract_signed_csr(eng)
    w_inh = w_gaba + w_glucl
    w_signed = (w_exc - w_inh).tocsr()
    w_abs = (w_exc + w_inh).tocsr()

    mn_pools = eng.get_leg_mn_pools()
    dn_idx = np.where(sc == "descending_neuron")[0]
    if dn_idx.size == 0:
        dn_idx = eng.resolve_indices("DN")

    # Build per-leg Ti_flex and Ti_ext MN index arrays and tier breakdowns
    leg_flex_all: dict[str, np.ndarray] = {}
    leg_ext_all: dict[str, np.ndarray] = {}
    mn_summary: dict[str, dict] = {}
    for lname in LEG_NAMES_6:
        p = mn_pools[lname]
        flex_d = p.get("Ti_flex", {})
        ext_d = p.get("Ti_ext", {})
        f_ids = np.concatenate([np.asarray(flex_d.get(k, []), dtype=np.int64) for k in ("slow", "intermediate", "fast")]) if flex_d else np.empty(0, dtype=np.int64)
        e_ids = np.concatenate([np.asarray(ext_d.get(k, []), dtype=np.int64) for k in ("slow", "intermediate", "fast")]) if ext_d else np.empty(0, dtype=np.int64)
        leg_flex_all[lname] = np.unique(f_ids)
        leg_ext_all[lname] = np.unique(e_ids)
        mn_summary[lname] = {
            "Ti_flex": {k: [int(x) for x in flex_d.get(k, [])] for k in ("slow", "intermediate", "fast")},
            "Ti_ext": {k: [int(x) for x in ext_d.get(k, [])] for k in ("slow", "intermediate", "fast")},
            "Ti_flex_types": {k: [str(ct[x]) for x in flex_d.get(k, [])] for k in ("slow", "intermediate", "fast")},
            "Ti_ext_types": {k: [str(ct[x]) for x in ext_d.get(k, [])] for k in ("slow", "intermediate", "fast")},
        }

    # 1. 1-hop premotor partners onto T1_L Ti_flex & Ti_ext
    def _trace_premotor(mn_ids: np.ndarray) -> dict:
        if mn_ids.size == 0:
            return {"by_lineage": {}, "top_types": []}
        exc_v = np.asarray(w_exc[mn_ids].sum(axis=0)).ravel()
        gab_v = np.asarray(w_gaba[mn_ids].sum(axis=0)).ravel()
        glu_v = np.asarray(w_glucl[mn_ids].sum(axis=0)).ravel()
        tot_v = exc_v + gab_v + glu_v
        nz = np.where(tot_v > 0.01)[0]

        by_lin: dict[str, dict] = defaultdict(lambda: {"n_cells": 0, "exc": 0.0, "gaba": 0.0, "glucl": 0.0, "total": 0.0})
        by_type: dict[str, dict] = defaultdict(lambda: {"n_cells": 0, "sides": set(), "exc": 0.0, "gaba": 0.0, "glucl": 0.0, "total": 0.0, "lineage": ""})
        for i in nz:
            lin = _match_lineage(ct[i], hemi[i])
            if lin:
                by_lin[lin]["n_cells"] += 1
                by_lin[lin]["exc"] += float(exc_v[i])
                by_lin[lin]["gaba"] += float(gab_v[i])
                by_lin[lin]["glucl"] += float(glu_v[i])
                by_lin[lin]["total"] += float(tot_v[i])
            tk = str(ct[i])
            d = by_type[tk]
            d["n_cells"] += 1
            d["sides"].add(str(sides[i]))
            d["exc"] += float(exc_v[i])
            d["gaba"] += float(gab_v[i])
            d["glucl"] += float(glu_v[i])
            d["total"] += float(tot_v[i])
            if not d["lineage"] and lin:
                d["lineage"] = lin

        top_types = sorted(
            [
                {
                    "cell_type": k,
                    "lineage": v["lineage"],
                    "n_cells": v["n_cells"],
                    "sides": sorted(v["sides"]),
                    "exc": round(v["exc"], 3),
                    "gaba": round(v["gaba"], 3),
                    "glucl": round(v["glucl"], 3),
                    "total": round(v["total"], 3),
                }
                for k, v in by_type.items()
            ],
            key=lambda x: -x["total"],
        )[:40]
        by_lin_out = {
            k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()}
            for k, v in sorted(by_lin.items(), key=lambda kv: -kv[1]["total"])
        }
        return {"by_lineage": by_lin_out, "top_types": top_types}

    t1l_premotor = {
        "Ti_flex": _trace_premotor(leg_flex_all["T1_L"]),
        "Ti_ext": _trace_premotor(leg_ext_all["T1_L"]),
    }

    # 2. 1-hop direct + 2-hop effective signed DN -> leg MN connectivity across all 6 legs
    # Restrict 2nd-hop intermediates to VNC intrinsic neurons (exclude MN->MN and DN->DN self loops)
    is_vnc_in = np.isin(sc, ["vnc_intrinsic", "ascending_neuron"])
    if not np.any(is_vnc_in):
        is_vnc_in = np.ones(n, dtype=bool)
        is_vnc_in[dn_idx] = False
    w_in_mask = sparse.diags(is_vnc_in.astype(np.float32), format="csr")
    w_in_dn_signed = (w_in_mask @ w_signed[:, dn_idx]).tocsr()  # (N_in, N_dn)
    w_in_dn_abs = (w_in_mask @ w_abs[:, dn_idx]).tocsr()

    # Build (6, N) pooled MN selectors for flex and ext
    flex_rows = np.zeros((6, n), dtype=np.float32)
    ext_rows = np.zeros((6, n), dtype=np.float32)
    for li, lname in enumerate(LEG_NAMES_6):
        if leg_flex_all[lname].size > 0:
            flex_rows[li, leg_flex_all[lname]] = 1.0
        if leg_ext_all[lname].size > 0:
            ext_rows[li, leg_ext_all[lname]] = 1.0

    # 1-hop: (6, N_dn)
    f_1h_s = flex_rows @ w_signed[:, dn_idx].toarray()
    e_1h_s = ext_rows @ w_signed[:, dn_idx].toarray()
    # 2-hop: (6, N) @ (N, N_dn) = (6, N_dn) — use normalized row sum so strong hubs don't drown local paths
    # Compute 2-hop via sparse matmul on the 6 pooled MN vectors
    w_mn_f = sparse.csr_matrix(flex_rows) @ w_signed  # (6, N)
    w_mn_e = sparse.csr_matrix(ext_rows) @ w_signed
    f_2h_s = (w_mn_f @ w_in_dn_signed).toarray()
    e_2h_s = (w_mn_e @ w_in_dn_signed).toarray()

    w_mn_f_abs = sparse.csr_matrix(flex_rows) @ w_abs
    f_2h_abs = (w_mn_f_abs @ w_in_dn_abs).toarray()
    w_mn_e_abs = sparse.csr_matrix(ext_rows) @ w_abs
    e_2h_abs = (w_mn_e_abs @ w_in_dn_abs).toarray()

    # Combined effective drive (1-hop weighted 1.0 + 2-hop scaled by 0.05 to match synaptic attenuation)
    f_eff_s = f_1h_s + 0.05 * f_2h_s
    e_eff_s = e_1h_s + 0.05 * e_2h_s
    f_eff_abs = np.abs(flex_rows @ w_abs[:, dn_idx].toarray()) + 0.05 * f_2h_abs
    e_eff_abs = np.abs(ext_rows @ w_abs[:, dn_idx].toarray()) + 0.05 * e_2h_abs

    # Rank unilateral DNs per leg (both excitatory flexor candidates and inhibitory/extensor candidates)
    unilateral_dns: dict[str, list[dict]] = {}
    for li, lname in enumerate(LEG_NAMES_6):
        cands = []
        tot_f = np.sum(f_eff_abs, axis=0) + 1e-6
        tot_e = np.sum(e_eff_abs, axis=0) + 1e-6
        tot_all = tot_f + tot_e
        for k, nid in enumerate(dn_idx):
            f_leg = float(f_eff_s[li, k])
            e_leg = float(e_eff_s[li, k])
            fa_leg = float(f_eff_abs[li, k])
            ea_leg = float(e_eff_abs[li, k])
            si_f = fa_leg / float(tot_f[k])
            si_all = (fa_leg + ea_leg) / float(tot_all[k])
            if fa_leg + ea_leg < 0.5:
                continue
            if si_all < 0.45:
                continue
            cands.append({
                "idx": int(nid),
                "cell_type": str(ct[nid]),
                "side": str(sides[nid]),
                "nt_code": int(nt_code[nid]),
                "flex_1hop_signed": round(float(f_1h_s[li, k]), 3),
                "ext_1hop_signed": round(float(e_1h_s[li, k]), 3),
                "flex_2hop_signed": round(float(f_2h_s[li, k]), 3),
                "ext_2hop_signed": round(float(e_2h_s[li, k]), 3),
                "flex_eff_signed": round(f_leg, 3),
                "ext_eff_signed": round(e_leg, 3),
                "si_flex": round(si_f, 3),
                "si_all": round(si_all, 3),
                "leg_abs_profile": {LEG_NAMES_6[j]: round(float(f_eff_abs[j, k] + e_eff_abs[j, k]), 3) for j in range(6)},
            })
        # Sort prioritizing strong positive flexor drive * selectivity
        cands.sort(key=lambda d: -(max(0.0, d["flex_eff_signed"]) * (d["si_all"] ** 2) + 0.1 * abs(d["flex_eff_signed"]) * d["si_all"]))
        unilateral_dns[lname] = cands[:25]

    return {
        "preset": preset,
        "num_neurons": int(n),
        "n_dns": int(dn_idx.size),
        "premotor_hemilineages_sdk": list(PREMOTOR_IN_NAMES),
        "mn_pools": mn_summary,
        "t1l_premotor": t1l_premotor,
        "unilateral_leg_dns": unilateral_dns,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="fast_75k", choices=["full_malecns", "fast_75k", "lite_6k"])
    ap.add_argument("--out", default="experiments/results/phase2_motor/connectome_trace.json")
    args = ap.parse_args()

    res = trace_preset(args.preset)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"Wrote {out_p} (preset={args.preset}, N={res['num_neurons']}, n_dns={res['n_dns']})")
    print("\nTop T1_L Ti_flex premotor hemilineages:")
    for lin, stats in list(res["t1l_premotor"]["Ti_flex"]["by_lineage"].items())[:10]:
        print(f"  {lin:4s}: n={stats['n_cells']:3d} exc={stats['exc']:8.2f} gaba={stats['gaba']:8.2f} glucl={stats['glucl']:8.2f}")
    print("\nTop unilateral T1_L flex-selective DNs:")
    for d in res["unilateral_leg_dns"]["T1_L"][:12]:
        print(f"  idx={d['idx']:5d} {d['cell_type']:12s} ({d['side']}, nt={d['nt_code']}) "
              f"1h={d['flex_1hop_signed']:6.2f} 2h={d['flex_2hop_signed']:8.1f} eff={d['flex_eff_signed']:6.2f} SI={d['si_all']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
