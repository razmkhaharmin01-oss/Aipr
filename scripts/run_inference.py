#!/usr/bin/env python3
"""Stage 3: model inference on all S669 proteins (checkpointed, resumable).

Arms:
  tm  — official ThermoMPNN (deterministic pass + N_MC_DROPOUT MC-dropout
        passes; the std of the MC passes is a PROXY uncertainty, D-005).
        Resume: skips proteins already in results/cache/tm_predictions.csv.
        MC-dropout draws are seeded PER PROTEIN (crc32 of protein id) so the
        exact numbers are reproducible regardless of chunked execution.
  esm — heterogeneous ESM-2 ensemble {8M, 35M, 150M} (WT-marginal LLR,
        D-014/D-015); GPU path: --models esm1v_t33_650M_UR90S_1,...,_5.
        Resume: skips (model, protein) pairs already in results/cache/esm_llr.csv.

Both arms share the official position mapping (author residue number ->
chain sequence index) via the SAME map_mutations() call, so the two caches
join losslessly on (protein_id, mutation).

--max-seconds exits cleanly for chunked execution on small machines.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import os
os.environ.setdefault("TORCH_HOME", str(REPO / "results" / "cache" / "torchhub"))

from thermorank.config import N_MC_DROPOUT, RANDOM_SEED

VENDOR = REPO / "vendor" / "ThermoMPNN"
CKPT = VENDOR / "models" / "thermoMPNN_default.pt"
S669 = REPO / "data" / "raw" / "s669_clean_dir.csv"
PDB_DIR = REPO / "data" / "structures"
CACHE_DIR = REPO / "results" / "cache"
TM_CACHE = CACHE_DIR / "tm_predictions.csv"
TM_FAIL = CACHE_DIR / "tm_failures.json"
ESM_CACHE = CACHE_DIR / "esm_llr.csv"


def load_targets() -> dict[str, list[dict]]:
    """S669 records grouped by 5-char protein id (PDB4 + chain letter)."""
    by_pid: dict[str, list[dict]] = {}
    for row in csv.DictReader(open(S669)):
        pid = row["PDB"].strip().upper()
        mut = row["MUT"].strip().upper()
        by_pid.setdefault(pid, []).append(
            {"pid": pid, "mut": mut, "wt": mut[0], "resn": mut[1:-1], "mt": mut[-1]})
    return by_pid


# --------------------------------------------------------------------- TM
def run_tm(args) -> None:
    import torch

    from thermorank.models.thermompnn import ThermoMPNNPredictor

    torch.set_num_threads(2)
    targets = load_targets()
    TM_CACHE.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if TM_CACHE.exists():
        with TM_CACHE.open() as fh:
            done = {r["protein_id"] for r in csv.DictReader(fh)}
    failures: list[dict] = json.loads(TM_FAIL.read_text()) if TM_FAIL.exists() else []
    failed_ids = {f["protein_id"] for f in failures if f.get("fatal")}
    todo = [(pid, recs) for pid, recs in sorted(targets.items())
            if pid not in done and pid not in failed_ids]
    print(f"[tm] proteins total={len(targets)} cached={len(done)} "
          f"fatal-failures={len(failed_ids)} todo={len(todo)} mc_dropout={args.mc}", flush=True)
    if not todo:
        return

    model = ThermoMPNNPredictor(CKPT, vendor_dir=VENDOR, mc_dropout=args.mc)
    map_stats: Counter = Counter()
    t0, n_done = time.time(), 0
    new_file = not TM_CACHE.exists() or TM_CACHE.stat().st_size == 0
    fh = TM_CACHE.open("a", newline="")
    w = csv.writer(fh)
    if new_file:
        w.writerow(["protein_id", "mutation", "seq_idx", "pred_mean", "pred_std", "n_samples"])
    try:
        for pid, recs in todo:
            if args.max_seconds and time.time() - t0 > args.max_seconds:
                print(f"[tm] time budget reached; stopping cleanly "
                      f"({n_done}/{len(todo)} scored this run)", flush=True)
                break
            # per-protein seeding -> reproducible MC-dropout under chunking
            torch.manual_seed(RANDOM_SEED + zlib.crc32(pid.encode()))
            code, chain = pid[:4], pid[4]
            muts = [(r["wt"], r["resn"], r["mt"]) for r in recs]
            try:
                rows, st = model.predict_protein(PDB_DIR / f"{code}.pdb", chain, muts,
                                                 protein_id=pid)
            except Exception as exc:  # noqa: BLE001
                failures.append({"protein_id": pid, "error": repr(exc)[:300], "fatal": True})
                print(f"[tm] FAIL {pid}: {exc!r}", flush=True)
                continue
            for k, v in st["map_paths"].items():
                map_stats[k] += v
            map_stats["unmapped"] += st["unmapped"]
            for r in rows:
                w.writerow([r["protein_id"], r["mutation"], r["seq_idx"],
                            f"{r['pred_mean']:.6f}", f"{r['pred_std']:.6f}", r["n_samples"]])
            fh.flush()
            n_done += 1
            print(f"[tm] {n_done}/{len(todo)} {pid}: mapped={st['mapped']} "
                  f"unmapped={st['unmapped']} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        fh.close()
        TM_FAIL.write_text(json.dumps(failures, indent=2))
    print(f"[tm] this run: {n_done} proteins | map paths: {dict(map_stats)}", flush=True)


# --------------------------------------------------------------------- ESM
def build_esm_jobs() -> list[dict]:
    """One job per protein: clean sequence + per-mutation clean-seq index.

    Uses the SAME official mapping as the ThermoMPNN arm (map_mutations on
    the vendor alt_parse_PDB output), then converts gapped->clean indices.
    """
    from thermorank.models.thermompnn import map_mutations
    from thermorank.models.vendor import ensure_vendor

    ensure_vendor(VENDOR)
    from protein_mpnn_utils import alt_parse_PDB

    jobs: list[dict] = []
    bad: list[str] = []
    for pid, recs in sorted(load_targets().items()):
        code, chain = pid[:4], pid[4]
        try:
            parsed = alt_parse_PDB(str(PDB_DIR / f"{code}.pdb"), [chain])
            pdb = parsed[0]
            if isinstance(pdb, str) or "seq" not in pdb:
                raise RuntimeError(f"alt_parse_PDB failed for {pid}")
            muts = [(r["wt"], r["resn"], r["mt"]) for r in recs]
            mapped = map_mutations(pdb, muts)
            clean: list[str] = []
            clean_idx_of: list[int | None] = []
            for ch in pdb["seq"]:
                if ch != "-":
                    clean_idx_of.append(len(clean))
                    clean.append(ch)
                else:
                    clean_idx_of.append(None)
            mutations = []
            for r, (gi, _path) in zip(recs, mapped):
                if gi is None:
                    continue
                ci = clean_idx_of[gi]
                assert ci is not None and clean[ci] == r["wt"]
                mutations.append({"mutation": r["mut"], "idx": ci,
                                  "wt": r["wt"], "mt": r["mt"]})
            jobs.append({"protein_id": pid, "seq": "".join(clean),
                         "mutations": mutations})
        except Exception as exc:  # noqa: BLE001
            bad.append(pid)
            print(f"[esm] JOB FAIL {pid}: {exc!r}", flush=True)
    if bad:
        print(f"[esm] {len(bad)} proteins could not be parsed: {bad}", flush=True)
    return jobs


def run_esm(args) -> None:
    import torch

    from thermorank.models.esm_zeroshot import DEFAULT_MODELS, ESMEnsemble

    torch.set_num_threads(2)
    model_names = args.models.split(",") if args.models else list(DEFAULT_MODELS)
    jobs = build_esm_jobs()
    n_mut = sum(len(j["mutations"]) for j in jobs)
    print(f"[esm] jobs: {len(jobs)} proteins / {n_mut} mutations | models: {model_names}",
          flush=True)
    ens = ESMEnsemble(model_names=model_names, cache_path=ESM_CACHE)
    ens.predict(jobs, max_seconds=args.max_seconds, log=print)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["tm", "esm", "all"], default="all")
    p.add_argument("--models", type=str, default="",
                   help="comma-separated ESM model names (default: ESM-2 {8M,35M,150M})")
    p.add_argument("--mc", type=int, default=N_MC_DROPOUT,
                   help="MC-dropout passes for the ThermoMPNN arm (default 20)")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="clean stop after this many seconds (resumable)")
    args = p.parse_args()
    if args.arm in ("tm", "all"):
        run_tm(args)
    if args.arm in ("esm", "all"):
        run_esm(args)
    print("[inference] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
