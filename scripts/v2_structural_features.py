#!/usr/bin/env python3
"""V2 stage 4: structural features for all 669 S669 mutations (D-205).

Pipeline (pre-registered in DECISIONS.md D-205, 2026-12-11):

 1. load the official S669 CSV (data/raw/s669_clean_dir.csv, md5-verified
    against the official Kuhlman-Lab source) and the V1 prediction cache
    (results/tm_predictions.csv) for the HARD verification rule;
 2. for every protein: rebuild the official alt_parse_PDB coordinate system
    (mapping.build_chain_grid) and replicate V1's map_mutations;
 3. HARD CHECK: recomputed seq_idx must equal the V1 cache value for every
    one of the 669 mutations (any mismatch aborts the run);
 4. resolve each gapped index to the Biopython residue, re-verify the WT
    residue identity, and measure the eight D-205 features on the isolated
    heavy-atom chain;
 5. write results/v2_structural_features.csv + v2_structural_summary.json.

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

from thermorank.structural_analysis import (  # noqa: E402
    FEATURE_VERSION, ChainContext, build_chain_grid, clash_risk,
    hbond_capacity_delta, map_mutation, volume_delta)

S669_CSV = REPO / "data" / "raw" / "s669_clean_dir.csv"
PDB_DIR = REPO / "data" / "structures"
TM_CACHE = REPO / "results" / "tm_predictions.csv"
OUT_CSV = REPO / "results" / "v2_structural_features.csv"
OUT_JSON = REPO / "results" / "v2_structural_summary.json"

S669_OFFICIAL_MD5 = "1d2d5070328d5c01074f5c159ab6fab2"


def load_mutations() -> list[dict]:
    """S669 rows: protein_id (PDB+chain), mutation (A123G), ddG (pos=stab)."""
    rows = []
    with open(S669_CSV) as fh:
        for r in csv.DictReader(fh):
            pid = r["PDB"].strip()
            mut = r["MUT"].strip()
            rows.append({"protein_id": pid, "mutation": mut,
                         "ddg_raw": float(r["DDG"])})
    return rows


def load_cached_seq_idx() -> dict[tuple[str, str], int]:
    """(protein_id, mutation) -> seq_idx from the committed V1 cache."""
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
        ctx = ChainContext(pdb_path, chain_id)

        for m in by_protein[pid]:
            wt, mt = m["mutation"][0], m["mutation"][-1]
            pos = m["mutation"][1:-1]  # raw author-number string
            key = (pid, m["mutation"])

            idx, path = map_mutation(grid, wt, pos, mt)
            if idx is None:
                unmapped.append(key + (path,))
                out_rows.append(_row(pid, m["mutation"], idx, path,
                                     ctx.ss_records_present, None))
                continue
            map_paths[path] += 1

            # HARD CHECK: our replicated mapping must equal the V1 cache
            if idx != cache[key]:
                mismatch.append((pid, m["mutation"], idx, cache[key], path))
                continue

            resolved = grid.resolve(idx)
            if resolved is None:
                unmapped.append(key + (f"gap_at_{idx}",))
                out_rows.append(_row(pid, m["mutation"], idx, path,
                                     ctx.ss_records_present, None))
                continue
            author_num, icode, letter = resolved
            residue = ctx.residue_at(author_num, icode)
            if residue is None or letter != wt:
                unmapped.append(key + ("biopython_resolve",))
                out_rows.append(_row(pid, m["mutation"], idx, path,
                                     ctx.ss_records_present, None))
                continue

            rf = ctx.measure(residue, wt)
            dvol = volume_delta(wt, mt)
            out_rows.append(_row(
                pid, m["mutation"], idx, path, ctx.ss_records_present,
                {**rf.__dict__, "res_author": f"{author_num}{icode}",
                 "dvol": dvol,
                 "clash_risk": clash_risk(rf.rel_sasa, dvol),
                 "hbond_cap_delta": hbond_capacity_delta(wt, mt)}))

        per_protein[pid] = {
            "n_mut": len(by_protein[pid]),
            "n_residues_standard": len(ctx.residues),
            "ss_records_present": ctx.ss_records_present,
            "sasa_ok": ctx.sasa_ok,
        }

    # --- hard-verification gate (D-205.2) -----------------------------------
    if mismatch:
        print("HARD CHECK FAILED — recomputed seq_idx != V1 cache for "
              f"{len(mismatch)} mutations. First 10:")
        for row in mismatch[:10]:
            print("   ", row)
        return 2

    # --- write outputs ------------------------------------------------------
    fields = ["protein_id", "mutation", "seq_idx", "map_path", "res_author",
              "rel_sasa", "abs_sasa", "ss_class", "ss_records_present",
              "n_neighbors_8a", "n_atoms_5a", "dvol", "clash_risk",
              "hbond_wt", "hbond_cap_delta", "n_heavy_atoms", "res_complete",
              "status", "feature_version"]
    with open(OUT_CSV, "w", newline="") as fh:
        # lineterminator="\n" (D-206b): byte-stable LF artifact; the csv
        # module's default dialect emits CRLF, which is fragile in transit
        # and inconsistent with the committed V1 caches (all LF).
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)

    ok_rows = [r for r in out_rows if r["status"] == "ok"]
    summary = {
        "purpose": "V2 stage 4: D-205 structural features (all 669 S669 mutations)",
        "feature_version": FEATURE_VERSION,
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
        "n_sasa_failed_chains": sum(1 for p in per_protein.values()
                                     if not p["sasa_ok"]),
        "n_chains_without_ss_records": sum(1 for p in per_protein.values()
                                           if not p["ss_records_present"]),
        "n_residues_incomplete": sum(1 for r in ok_rows
                                     if not r["res_complete"]),
        "feature_distributions": {
            k: _dist([r[k] for r in ok_rows]) for k in
            ["rel_sasa", "n_neighbors_8a", "n_atoms_5a", "dvol",
             "clash_risk", "hbond_wt", "hbond_cap_delta"]
        },
        "ss_class_counts": dict(Counter(r["ss_class"] for r in ok_rows)),
        "limitations": [
            "SS classes are AUTHOR annotations (HELIX/SHEET records), not DSSP",
            "all features are computed on the ISOLATED target chain: "
            "inter-chain contacts, het ligands and solvent are excluded",
            "clash_risk is a documented heuristic (volume increase x burial); "
            "no side-chain rebuilding was performed",
            "hbond_wt uses a distance-only N/O<=3.5A criterion (permissive "
            "proxy; hydrogens/angles unavailable in most PDB files)",
            "hydrogens stripped; DisorderedAtom representatives used for "
            "alternate locations (documented Biopython behaviour)",
        ],
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)

    print(f"rows: {len(out_rows)} ok={len(ok_rows)} unmapped={len(unmapped)} "
          f"mismatch={len(mismatch)}")
    print(f"map paths: {dict(map_paths)}")
    print(f"outputs: {OUT_CSV.name}, {OUT_JSON.name}")
    return 0


def _row(pid: str, mutation: str, seq_idx, path: str, ss_present: bool,
         feats: dict | None) -> dict:
    """One output row; missing measurements are recorded, never patched.

    Floats are rounded to 6 decimals at OUTPUT time (full precision is
    regenerable from the deterministic script; 6 decimals is far beyond
    measurement precision of these geometric quantities).
    """
    f = feats or {}
    nan = float("nan")
    r6 = lambda v: v if v is None else (nan if isinstance(v, float) and not math.isfinite(v) else round(float(v), 6))  # noqa: E731
    return {
        "protein_id": pid, "mutation": mutation,
        "seq_idx": seq_idx if seq_idx is not None else -1,
        "map_path": path,
        "res_author": f.get("res_author", ""),
        "rel_sasa": r6(f.get("rel_sasa", nan)),
        "abs_sasa": r6(f.get("abs_sasa", nan)),
        "ss_class": f.get("ss_class", ""),
        "ss_records_present": bool(ss_present),
        "n_neighbors_8a": f.get("n_neighbors_8a", -1),
        "n_atoms_5a": f.get("n_atoms_5a", -1),
        "dvol": r6(f.get("dvol", nan)),
        "clash_risk": r6(f.get("clash_risk", nan)),
        "hbond_wt": f.get("hbond_wt", -1),
        "hbond_cap_delta": f.get("hbond_cap_delta", -99),
        "n_heavy_atoms": f.get("n_heavy_atoms", -1),
        "res_complete": bool(f.get("res_complete", False)),
        "status": "ok" if feats else "unmapped",
        "feature_version": FEATURE_VERSION,
    }


def _dist(values: list) -> dict:
    import math
    xs = sorted(v for v in values if v is not None and not
                (isinstance(v, float) and not math.isfinite(v)))
    if not xs:
        return {}
    n = len(xs)

    def q(p):
        return xs[min(n - 1, int(round(p * (n - 1))))]
    return {"min": xs[0], "q25": q(0.25), "median": q(0.5), "q75": q(0.75),
            "max": xs[-1], "mean": sum(xs) / n}


if __name__ == "__main__":
    sys.exit(main())
