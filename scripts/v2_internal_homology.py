#!/usr/bin/env python3
"""V2 stage 2: internal cal<->test homology audit within S669 (D-201/D-202).

Closes V2_AUDIT leakage-register item L3: the V1 random protein-level split
(seed=42, D-017) was never audited for HOMOLOGY between calibration and test
proteins. This script:

 1. downloads the S669 CSV (best-effort, for later stages) and the 94
    experimental PDB structures from RCSB if missing;
 2. extracts target-chain sequences (D-201.1) and writes them to
    results/v2_s669_chain_sequences.fasta (committed artifact);
 3. reconstructs the exact V1 split (protein_level_split seed=42 cal_frac=.30
    on the 88 clean proteins) and verifies it against metrics_primary.json;
 4. runs the all-vs-all Smith-Waterman audit (D-201.2/3) — no prefilter;
 5. reports cal<->test crossings at identity {0.30, 0.40, 0.50, 0.90} x
    coverage 0.80 (primary = 0.30/0.80, D-201.4);
 6. applies the pre-registered D-202 rule: if any homology cluster crosses the
    V1 partition -> build the cluster-aware V2 split; otherwise keep V1's;
 7. writes results/v2_split_audit.json (machine-readable).

Deterministic end-to-end; no model inference, no torch needed.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thermorank.data.records import MutationRecord
from thermorank.data.splits import protein_level_split
from thermorank.data.seq_audit import (MIN_COVERAGE, SECONDARY_IDS, MIN_SEQ_ID,
                                       audit_split_crossings,
                                       build_homology_graph, cluster_aware_split,
                                       connected_components, extract_chain_sequence,
                                       make_aligner)

S669_CSV_URL = ("https://cdn.jsdelivr.net/gh/Kuhlman-Lab/ThermoMPNN@main/"
                "data_all/testing/s669_clean_dir.csv")
PDB_URL = "https://files.rcsb.org/download/{pdb}.pdb"
S669_CSV = REPO / "data" / "raw" / "s669_clean_dir.csv"
PDB_DIR = REPO / "data" / "structures"
TM_CACHE = REPO / "results" / "tm_predictions.csv"
AUDIT_V1 = REPO / "results" / "homology_audit.json"
METRICS = REPO / "results" / "metrics_primary.json"
OUT_JSON = REPO / "results" / "v2_split_audit.json"
OUT_FASTA = REPO / "results" / "v2_s669_chain_sequences.fasta"
UA = {"User-Agent": "ThermoRank/2.0 (research; contact: repo owner)"}


def fetch(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    req = Request(url, headers=UA)
    with urlopen(req, timeout=timeout) as r, open(dest, "wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)


def load_proteins() -> dict[str, list[str]]:
    """protein_id -> [mutation, ...] from the committed TM cache (all 669)."""
    by_pid: dict[str, list[str]] = {}
    for row in csv.DictReader(open(TM_CACHE)):
        by_pid.setdefault(row["protein_id"], []).append(row["mutation"])
    return by_pid


def main() -> int:
    t0 = time.time()
    # ---- 1. data (best-effort CSV for later stages; PDBs required) --------
    try:
        fetch(S669_CSV_URL, S669_CSV)
        print(f"[data] S669 CSV present ({S669_CSV.stat().st_size} bytes)")
    except Exception as exc:  # noqa: BLE001
        print(f"[data] S669 CSV download failed (non-fatal for this audit): {exc}")

    pids = load_proteins()
    codes = sorted({pid[:4] for pid in pids})
    failures = []
    for i, code in enumerate(codes, 1):
        try:
            fetch(PDB_URL.format(pdb=code), PDB_DIR / f"{code}.pdb", timeout=60)
        except Exception as exc:  # noqa: BLE001
            failures.append((code, str(exc)[:80]))
        if i % 20 == 0:
            print(f"[data] structures {i}/{len(codes)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[data] structures ok={len(codes)-len(failures)}/{len(codes)}"
          + (f" FAIL={failures}" if failures else ""))

    # ---- 2. chain sequences ------------------------------------------------
    excluded = set(json.loads(AUDIT_V1.read_text())["excluded_from_primary"])
    seqs, seq_fail = {}, []
    for pid in sorted(pids):
        try:
            seqs[pid] = extract_chain_sequence(PDB_DIR / f"{pid[:4]}.pdb", pid[4])
            if not seqs[pid]:
                raise ValueError("empty target chain")
        except Exception as exc:  # noqa: BLE001
            seq_fail.append({"protein": pid, "error": str(exc)[:120]})
    clean = sorted(set(seqs) - excluded)
    print(f"[seq] extracted {len(seqs)}/{len(pids)} chains; clean proteins: {len(clean)}; "
          f"failures: {len(seq_fail)}")
    if seq_fail:
        for f in seq_fail:
            print(f"      FAIL {f['protein']}: {f['error']}")
    with OUT_FASTA.open("w") as fh:
        for pid in sorted(seqs):
            tag = "excluded" if pid in excluded else "clean"
            fh.write(f">{pid} chain={pid[4]} len={len(seqs[pid])} status={tag}\n")
            s = seqs[pid]
            for i in range(0, len(s), 60):
                fh.write(s[i:i + 60] + "\n")
    print(f"[seq] wrote {OUT_FASTA.name}")

    # ---- 3. reconstruct + verify the V1 split -----------------------------
    records_clean = [MutationRecord(pid, mut)
                     for pid in clean for mut in pids[pid]]
    cal, test = protein_level_split(records_clean, cal_frac=0.30, seed=42)
    cal_ids = sorted({r.protein_id for r in cal})
    test_ids = sorted({r.protein_id for r in test})
    v1 = {"cal_proteins": len(cal_ids), "test_proteins": len(test_ids),
          "cal_mutations": len(cal), "test_mutations": len(test)}
    ref = json.loads(METRICS.read_text())["config"]
    v1_matches = (v1["cal_proteins"] == ref["n_cal_proteins"]
                  and v1["test_proteins"] == ref["n_test_proteins"]
                  and v1["cal_mutations"] == ref["n_cal_mutations"]
                  and v1["test_mutations"] == ref["n_test_mutations"])
    print(f"[v1-split] {v1['cal_proteins']}p/{v1['cal_mutations']}m cal, "
          f"{v1['test_proteins']}p/{v1['test_mutations']}m test | "
          f"matches metrics_primary: {v1_matches}")
    if not v1_matches:
        print("[v1-split] FATAL: reconstruction does not match metrics_primary.json")
        return 1

    # ---- 4. all-vs-all audit ------------------------------------------------
    clean_seqs = {pid: seqs[pid] for pid in clean}
    print(f"[audit] all-vs-all on {len(clean)} proteins "
          f"({len(clean)*(len(clean)-1)//2} pairs)...")
    ta = time.time()
    adjacency, pair_stats, n_pairs = build_homology_graph(clean_seqs, make_aligner())
    print(f"[audit] done in {time.time()-ta:.0f}s | edges(30/80): "
          f"{sum(len(v) for v in adjacency.values())//2} | "
          f"near-miss pairs (id>=0.25, cov>=0.5): {len(pair_stats)}")

    # ---- 5. crossings at all thresholds ------------------------------------
    # higher-threshold tables are subsets of primary edges (same coverage floor)
    pair_index = dict(pair_stats)

    def stats_for(x, y):
        return pair_index.get((x, y)) or pair_index.get((y, x))

    hi_tables = {}
    for thr in SECONDARY_IDS:
        rows = []
        for x in cal_ids:
            for y in test_ids:
                if y in adjacency.get(x, ()):
                    st = stats_for(x, y)
                    if st and st["identity"] >= thr and st["coverage"] >= MIN_COVERAGE:
                        rows.append({"cal": x, "test": y, **{
                            k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in st.items()}})
        hi_tables[f"{thr:.2f}"] = rows
    prim_rows = []
    for x in cal_ids:
        for y in test_ids:
            if y in adjacency.get(x, ()):
                st = stats_for(x, y)
                prim_rows.append({"cal": x, "test": y, **{
                    k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in st.items()}})
    crossings = {"0.30": prim_rows}

    # ---- 6. components + D-202 decision ------------------------------------
    comps = connected_components(clean, adjacency)
    mut_counts = {pid: len(pids[pid]) for pid in clean}
    comp_report = sorted(
        ({"proteins": sorted(c), "n_proteins": len(c),
          "n_mutations": sum(mut_counts[p] for p in c)} for c in comps),
        key=lambda d: (-d["n_proteins"], d["proteins"][0]))
    test_comp = [c for c in comps if c & set(test_ids)]
    print(f"[clusters] {len(comps)} components; largest: "
          f"{comp_report[0]['n_proteins']} proteins; "
          f"components touching test: {len(test_comp)}")
    print(f"[crossings] primary(30/80): {len(crossings['0.30'])} | "
          + " | ".join(f"{k}: {len(v)}" for k, v in hi_tables.items()))

    v2_split = None
    decision = ""
    if not crossings["0.30"]:
        decision = ("V1 split kept unchanged for V2: no homologous pair "
                    "(>=30% id / >=80% cov) crosses cal/test (D-202 rule 2).")
        print("[D-202] " + decision)
    else:
        cal2, test2, info = cluster_aware_split(mut_counts, comps)
        # verify no crossings by construction
        assert not audit_split_crossings(sorted(cal2), sorted(test2), adjacency)
        v2_split = info
        decision = (f"V2 cluster-aware split built (D-202 rule 3): "
                    f"cal {len(info['cal_proteins'])}p/{info['cal_mutations']}m, "
                    f"test {len(info['test_proteins'])}p/{info['test_mutations']}m; "
                    "verified zero cluster crossings by construction.")
        print("[D-202] " + decision)

    # ---- 7. machine-readable report -----------------------------------------
    n_edges = sum(len(v) for v in adjacency.values()) // 2
    report = {
        "purpose": "V2 stage 2: internal cal<->test homology audit within S669 "
                   "(V2_AUDIT leakage register L3; decisions D-201/D-202)",
        "method": {
            "substitution": "Smith-Waterman local, BLOSUM62, gap open -11 / extend -1",
            "library": "Biopython PairwiseAligner (C implementation)",
            "no_prefilter": True,
            "primary_threshold": {"identity": MIN_SEQ_ID, "coverage": MIN_COVERAGE},
            "secondary_reporting_thresholds": list(SECONDARY_IDS),
            "sequence_convention": "observed standard residues of target chain, "
                                   "MSE->M, unmodeled residues absent",
            "deterministic": True,
            "independent_confirmation": "mmseqs2 easy-cluster re-run in the V2 "
                                        "Colab notebook (stage 7)",
        },
        "sequences": {
            "n_proteins_extracted": len(seqs),
            "n_clean": len(clean),
            "n_excluded_in_fasta": len(seqs) - len(clean),
            "extraction_failures": seq_fail,
            "fasta_artifact": "results/v2_s669_chain_sequences.fasta",
            "length_stats": {
                "min": min((len(s) for s in clean_seqs.values()), default=0),
                "max": max((len(s) for s in clean_seqs.values()), default=0),
                "mean": round(sum(len(s) for s in clean_seqs.values())
                              / max(len(clean_seqs), 1), 1),
            },
        },
        "v1_split_reconstruction": {**v1, "matches_metrics_primary": v1_matches,
                                    "cal_ids": cal_ids, "test_ids": test_ids},
        "pairwise": {"n_pairs_computed": n_pairs,
                     "n_edges_primary_threshold": n_edges,
                     "n_near_miss_pairs_id_ge_0.25_cov_ge_0.5": len(pair_stats)},
        "crossings_at_identity_thresholds": {
            "0.30": crossings["0.30"],
            **{k: v for k, v in hi_tables.items()},
        },
        "homology_components_primary_threshold": comp_report,
        "test_internal_components": len(test_comp),
        "v2_split": v2_split,
        "decision": decision,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")  # trailing newline: POSIX text file + matches committed artifact (V1 D-021 SHA discipline)
    print(f"[out] wrote {OUT_JSON} | total {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
