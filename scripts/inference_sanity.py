#!/usr/bin/env python3
"""Stage 3 output review (Agent.md §3.3: distribution, unit, sign, scale).

Integrity + sign review of the inference caches BEFORE the one-shot
evaluation. NO decision metric (P@K etc.) is computed here and nothing is
tuned on these numbers — the stage-4 evaluation runs exactly once on the
pre-registered configuration.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

from scipy import stats as sps

REPO = Path(__file__).resolve().parents[1]
TM = REPO / "results" / "cache" / "tm_predictions.csv"
ESM = REPO / "results" / "cache" / "esm_llr.csv"
S669 = REPO / "data" / "raw" / "s669_clean_dir.csv"
OUT = REPO / "results" / "inference_report.json"


def _stats(xs):
    return {
        "n": len(xs),
        "mean": round(statistics.mean(xs), 4),
        "median": round(statistics.median(xs), 4),
        "min": round(min(xs), 4),
        "max": round(max(xs), 4),
    }


def main() -> int:
    tm = {(r["protein_id"], r["mutation"]): (float(r["pred_mean"]), float(r["pred_std"]))
          for r in csv.DictReader(open(TM))}
    esm: dict[tuple, dict] = {}
    for r in csv.DictReader(open(ESM)):
        esm.setdefault((r["protein_id"], r["mutation"]), {})[r["model_name"]] = float(r["llr"])
    # truth in the project convention: NEGATIVE = stabilizing (D-012 flip)
    truth = {}
    for r in csv.DictReader(open(S669)):
        truth[(r["PDB"].strip().upper(), r["MUT"].strip().upper())] = -float(r["DDG"])

    keys = sorted(truth)
    integrity = {
        "n_truth": len(keys),
        "n_tm": len(tm),
        "n_esm": len(esm),
        "keys_match": set(keys) == set(tm) and set(keys) == set(esm),
        "esm_models_per_mutation_min": min(len(v) for v in esm.values()) if esm else 0,
        "tm_missing": sorted(k for k in keys if k not in tm)[:5],
        "esm_missing": sorted(k for k in keys if k not in esm)[:5],
    }

    ddg = [truth[k] for k in keys]
    tm_pred = [tm[k][0] for k in keys]
    tm_std = [tm[k][1] for k in keys]
    tm_rho = float(sps.spearmanr(tm_pred, ddg).statistic)

    esm_models = sorted({m for v in esm.values() for m in v})
    esm_review = {}
    for m in esm_models:
        vals = [esm[k][m] for k in keys]
        esm_review[m] = {
            "llr_stats": _stats(vals),
            "spearman_llr_vs_ddg_negstab": round(float(sps.spearmanr(vals, ddg).statistic), 4),
        }

    report = {
        "purpose": "distribution/unit/sign/scale review only (no decision metrics, no tuning)",
        "truth_convention": "ddG flipped per D-012: negative = stabilizing",
        "truth_ddg_stats": _stats(ddg),
        "n_stabilizing_at_-0.5": sum(1 for d in ddg if d <= -0.5),
        "integrity": integrity,
        "thermompnn": {
            "pred_mean_stats": _stats(tm_pred),
            "pred_std_stats (MC-dropout proxy)": _stats(tm_std),
            "n_zero_std": sum(1 for s in tm_std if s == 0.0),
            "spearman_pred_vs_ddg_all669": round(tm_rho, 4),
            "expected": "positive ~0.6-0.7 (ThermoMPNN paper, S669)",
        },
        "esm_ensemble": esm_review,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    ok = (integrity["keys_match"]
          and integrity["esm_models_per_mutation_min"] >= 3
          and tm_rho > 0.4)
    print(json.dumps(report, indent=2)[:2400])
    print("INFERENCE REVIEW:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
