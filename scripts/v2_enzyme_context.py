#!/usr/bin/env python3
"""V2 stage 5: enzyme-context features for all 669 S669 mutations (D-207).

Pipeline (pre-registered in DECISIONS.md D-207, 2026-12-12, BEFORE
implementation):

 1. md5-verify the official S669 CSV; load the V1 TM cache for the HARD
    verification rule (same gate as D-205);
 2. for every protein: rebuild the official coordinate system
    (mapping.build_chain_grid), replicate map_mutations, then measure the
    D-207 enzyme-context features on the WT residue (HETATM ligand
    distances/classification + SITE annotations + deferred conservation);
 3. HARD CHECK: recomputed seq_idx must equal the V1 cache for every one
    of the 669 mutations (any mismatch aborts the run);
 4. write results/v2_enzyme_context.csv (LF, D-206b) and
    results/v2_enzyme_context_summary.json.

Scope statement (D-207): contextual descriptors only — NOT activity
prediction; ligand proximity does not imply functional relevance.
Deterministic; no torch; no model inference; no test-set tuning.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thermorank.enzyme_context import (  # noqa: E402
    DEFERRED, EnzymeContext, load_conservation)
from thermorank.structural_analysis import build_chain_grid, map_mutation

S669_CSV = REPO / "data" / "raw" / "s669_clean_dir.csv"
PDB_DIR = REPO / "data" / "structures"
TM_CACHE = REPO / "results" / "tm_predictions.csv"
CONSERVATION_CSV = REPO / "data" / "conservation.csv"
OUT_CSV = REPO / "results" / "v2_enzyme_context.csv"
OUT_JSON = REPO / "results" / "v2_enzyme_context_summary.json"

S669_OFFICIAL_MD5 = "1d2d5070328d5c01074f5c159ab6fab2"

FIELDS = ["protein_id", "mutation", "seq_idx", "map_path", "res_author",
          "d_lig_min_a", "d_lig_nobuf_min_a", "nearest_ligand",
          "nearest_ligand_class", "nearest_ligand_is_cofactor",
          "d_metal_min_a", "nearest_metal", "n_lig_groups_8a",
          "site_records_present", "site_member", "d_site_min_a",
          "conservation", "conservation_source", "status",
          "feature_version"]


def load_mutations() -> list[dict]:
    rows = []
    with open(S669_CSV) as fh:
        for r in csv.DictReader(fh):
            rows.append({"protein_id": r["PDB"].strip(),
                         "mutation": r["MUT"].strip()})
    return rows


def load_cached_seq_idx() -> dict[tuple[str, str], int]:
    out = {}
    with open(TM_CACHE) as fh:
        for r in csv.DictReader(fh):
            out[(r["protein_id"], r["mutation"])] = int(r["seq_idx"])
    return out


def main() -> int:
    import hashlib
    md5 = hashlib.md5(S669_CSV.read_bytes()).hexdigest()
    assert md5 == S669_OFFICIAL_MD5, f"S669 CSV md5 mismatch: {md5}"

    mutations = load_mutations()
    cache = load_cached_seq_idx()
    assert len(mutations) == 669, f"expected 669 mutations, got {len(mutations)}"
    assert all((m["protein_id"], m["mutation"]) in cache for m in mutations)

    conservation, cons_source, cons_rows = load_conservation(CONSERVATION_CSV)

    out_rows: list[dict] = []
    mismatch: list[tuple] = []
    unmapped: list[tuple] = []
    map_paths: Counter = Counter()
    per_protein: dict[str, dict] = {}

    by_protein: dict[str, list[dict]] = {}
    for m in mutations:
        by_protein.setdefault(m["protein_id"], []).append(m)

    for pid in sorted(by_protein):
        pdb_code, chain_id = pid[:4], pid[4]
        pdb_path = PDB_DIR / f"{pdb_code}.pdb"
        grid = build_chain_grid(pdb_path, chain_id)
        ctx = EnzymeContext(pdb_path, chain_id)

        for m in by_protein[pid]:
            wt, mt = m["mutation"][0], m["mutation"][-1]
            pos = m["mutation"][1:-1]
            key = (pid, m["mutation"])

            idx, path = map_mutation(grid, wt, pos, mt)
            if idx is None:
                unmapped.append(key + (path,))
                out_rows.append(_row(pid, m["mutation"], idx, path, None,
                                     ctx, conservation, cons_source))
                continue
            map_paths[path] += 1

            if idx != cache[key]:                       # HARD CHECK
                mismatch.append((pid, m["mutation"], idx, cache[key], path))
                continue

            resolved = grid.resolve(idx)
            if resolved is None:
                unmapped.append(key + (f"gap_at_{idx}",))
                out_rows.append(_row(pid, m["mutation"], idx, path, None,
                                     ctx, conservation, cons_source))
                continue
            author_num, icode, letter = resolved
            residue = ctx.residue_at(author_num, icode)
            if residue is None or letter != wt:
                unmapped.append(key + ("biopython_resolve",))
                out_rows.append(_row(pid, m["mutation"], idx, path, None,
                                     ctx, conservation, cons_source))
                continue

            feats = ctx.measure(residue)
            out_rows.append(_row(
                pid, m["mutation"], idx, path,
                {"res_author": f"{author_num}{icode}", "f": feats,
                 "site_present": ctx.site_entries_present},
                ctx, conservation, cons_source))

        per_protein[pid] = {
            "n_mut": len(by_protein[pid]),
            "site_records_present": ctx.site_entries_present,
            "n_site_entries_unresolved": ctx.n_site_entries_unresolved,
            "n_lig_groups": len(ctx.het.groups),
        }

    if mismatch:
        print("HARD CHECK FAILED — recomputed seq_idx != V1 cache for "
              f"{len(mismatch)} mutations. First 10:")
        for row in mismatch[:10]:
            print("   ", row)
        return 2

    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)

    ok_rows = [r for r in out_rows if r["status"] == "ok"]
    summary = {
        "purpose": "V2 stage 5: D-207 enzyme-context features "
                   "(all 669 S669 mutations)",
        "feature_version": EnzymeContext.feature_version,
        "provenance": {
            "structures": "94 experimental PDBs from files.rcsb.org "
                          "(manifest: data/structures/manifest_md5.txt)",
            "s669_csv_md5": S669_OFFICIAL_MD5,
            "seq_idx_hard_check": "recomputed == results/tm_predictions.csv "
                                  "for all mutations",
        },
        "n_total": len(out_rows),
        "n_ok": len(ok_rows),
        "n_unmapped": len(unmapped),
        "map_path_distribution": dict(map_paths),
        "conservation": {
            "source": cons_source,
            "n_values_available": cons_rows,
            "note": "deferred to the Colab/GPU path (ESM-2 conditional "
                    "entropy per position); no local proxy fabricated",
        },
        "coverage": {
            "proteins_with_ligand": sum(1 for p in per_protein.values()
                                        if p["n_lig_groups"] > 0),
            "proteins_with_site_records": sum(
                1 for p in per_protein.values() if p["site_records_present"]),
            "mutations_site_member": sum(1 for r in ok_rows
                                         if r["site_member"] is True),
            "mutations_with_ligand_distance": sum(
                1 for r in ok_rows
                if not (isinstance(r["d_lig_min_a"], float)
                        and math.isnan(r["d_lig_min_a"]))),
            "mutations_with_metal": sum(
                1 for r in ok_rows
                if not (isinstance(r["d_metal_min_a"], float)
                        and math.isnan(r["d_metal_min_a"]))),
            "site_entries_unresolved_total": sum(
                p["n_site_entries_unresolved"]
                for p in per_protein.values()),
        },
        "feature_distributions": {
            k: _dist([r[k] for r in ok_rows
                      if isinstance(r[k], (int, float))
                      and math.isfinite(float(r[k]))])
            for k in ["d_lig_min_a", "d_lig_nobuf_min_a", "d_metal_min_a",
                      "n_lig_groups_8a", "d_site_min_a"]},
        "nearest_ligand_class_counts": dict(Counter(
            r["nearest_ligand_class"] for r in ok_rows)),
        "nearest_ligand_top": dict(Counter(
            r["nearest_ligand"] for r in ok_rows
            if r["nearest_ligand"]).most_common(15)),
        "limitations": [
            "contextual descriptors only — NOT activity prediction; ligand "
            "proximity does not imply functional relevance (D-207 scope)",
            "ligand presence depends on crystallization conditions; apo "
            "structures yield NaN (recorded, never imputed)",
            "SITE records are depositor annotations: heterogeneous, "
            "sometimes absent; chain-agnostic matching is documented "
            "(homomer-equivalent; hetero-oligomer false matches possible)",
            "distances reach HETATM atoms in ANY chain without biological-"
            "assembly reconstruction (crystallographic neighbours may appear)",
            "buffer/halide groups are removed only from the nobuf distance "
            "variant (dual view, never silently dropped)",
            "conservation deferred to the GPU/Colab path (interface only)",
        ],
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)

    print(f"rows: {len(out_rows)} ok={len(ok_rows)} unmapped={len(unmapped)} "
          f"mismatch={len(mismatch)}")
    print(f"map paths: {dict(map_paths)}")
    print(f"conservation: {cons_source} ({cons_rows} values)")
    print(f"outputs: {OUT_CSV.name}, {OUT_JSON.name}")
    return 0


def _row(pid, mutation, seq_idx, path, extra, ctx, conservation, cons_source):
    """One output row; missing measurements recorded, never patched."""
    nan = float("nan")

    def r6(v):
        if v is None:
            return nan
        if isinstance(v, float) and not math.isfinite(v):
            return nan
        return round(float(v), 6)

    if extra is None:                       # unmapped: record, no measurement
        row = {f: _default(f) for f in FIELDS}
        row.update({"protein_id": pid, "mutation": mutation,
                    "seq_idx": seq_idx if seq_idx is not None else -1,
                    "map_path": path})
        return row

    f = extra["f"]
    cons_key = (pid, seq_idx)
    cons = conservation.get(cons_key, nan)
    return {
        "protein_id": pid, "mutation": mutation,
        "seq_idx": seq_idx, "map_path": path,
        "res_author": extra["res_author"],
        "d_lig_min_a": r6(f.d_lig_min_a),
        "d_lig_nobuf_min_a": r6(f.d_lig_nobuf_min_a),
        "nearest_ligand": f.nearest_ligand,
        "nearest_ligand_class": f.nearest_ligand_class,
        "nearest_ligand_is_cofactor": bool(f.nearest_ligand_is_cofactor),
        "d_metal_min_a": r6(f.d_metal_min_a),
        "nearest_metal": f.nearest_metal,
        "n_lig_groups_8a": f.n_lig_groups_8a,
        "site_records_present": bool(extra["site_present"]),
        "site_member": bool(f.site_member),
        "d_site_min_a": r6(f.d_site_min_a),
        "conservation": r6(cons) if not math.isnan(cons) else nan,
        "conservation_source": cons_source,
        "status": "ok",
        "feature_version": EnzymeContext.feature_version,
    }


def _default(field):
    return {"d_lig_min_a": float("nan"), "d_lig_nobuf_min_a": float("nan"),
            "nearest_ligand": "", "nearest_ligand_class": "none",
            "nearest_ligand_is_cofactor": False,
            "d_metal_min_a": float("nan"), "nearest_metal": "",
            "n_lig_groups_8a": -1, "site_records_present": False,
            "site_member": False, "d_site_min_a": float("nan"),
            "conservation": float("nan"), "conservation_source": "",
            "res_author": "", "status": "unmapped",
            "feature_version": EnzymeContext.feature_version}.get(field, "")


def _dist(values: list) -> dict:
    xs = sorted(float(v) for v in values)
    if not xs:
        return {}
    n = len(xs)

    def q(p):
        return xs[min(n - 1, int(round(p * (n - 1))))]
    return {"min": xs[0], "q25": q(0.25), "median": q(0.5), "q75": q(0.75),
            "max": xs[-1], "mean": sum(xs) / n}


if __name__ == "__main__":
    sys.exit(main())
