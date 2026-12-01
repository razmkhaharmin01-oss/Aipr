#!/usr/bin/env python3
"""Stage 4-5: the pre-registered ONE-SHOT decision-centric evaluation.

Runs thermorank.analysis.run() exactly once on the test proteins with the
pre-registered configuration (DECISIONS.md D-007/D-013/D-017..D-019).
Outputs: results/metrics_primary.json, results/metrics_table.csv,
results/test_predictions.csv, figures/fig1..fig5 (English labels, D-020).

NOTE (D-009): run this ONCE per dataset state; every re-run must be logged
in reports/PROGRESS.md with its justification.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thermorank import analysis
from thermorank.config import N_BOOTSTRAP, RANDOM_SEED, THETA_STAB_PRIMARY


def main() -> int:
    t0 = time.time()
    res = analysis.run(
        truth_csv=REPO / "data" / "raw" / "s669_clean_dir.csv",
        tm_csv=REPO / "results" / "cache" / "tm_predictions.csv",
        esm_csv=REPO / "results" / "cache" / "esm_llr.csv",
        audit_json=REPO / "results" / "homology_audit.json",
        out_dir=REPO / "results",
        fig_dir=REPO / "figures",
        n_boot=N_BOOTSTRAP,
        seed=RANDOM_SEED,
        theta=THETA_STAB_PRIMARY,
    )
    cfg = res["config"]
    tm, esm = res["tm"]["point"], res["esm"]["point"]
    print("=== ThermoRank one-shot evaluation (test proteins only) ===")
    print(f"cal: {cfg['n_cal_proteins']} proteins / {cfg['n_cal_mutations']} mutations | "
          f"test: {cfg['n_test_proteins']} proteins / {cfg['n_test_mutations']} mutations")
    print(f"prevalence (test, ddG<=-0.5): {tm['prevalence']:.3f} | "
          f"conformal q={res['calibration']['conformal_q']:.3f} "
          f"(alpha={res['calibration']['alpha']}) | "
          f"esm sign factor={res['calibration']['esm_sign_factor']}")
    print(f"{'metric':<16}{'A':>8}{'B':>8}{'C':>8}  (ThermoMPNN arm)")
    for k, label in ((5, "P@5"), (10, "P@10"), (20, "P@20")):
        print(f"{label:<16}{tm[f'P@{k}_A']:>8.2f}{tm[f'P@{k}_B']:>8.2f}"
              f"{tm.get(f'P@{k}_C', float('nan')):>8.2f}")
    print(f"{'AUROC':<16}{tm['auroc']:>8.3f}{'':>8}{'':>8} | "
          f"AUPRC {tm['auprc']:.3f} | Spearman(pooled) {tm['spearman_pooled']:.3f}")
    print(f"C: coverage={tm['C_selective']['coverage']:.3f}, "
          f"selective precision={tm['C_selective']['selective_precision']:.3f}")
    print(f"conformal coverage (target 0.90): {tm['conformal_coverage']:.3f}")
    print(f"ESM arm: P@10_A={esm['P@10_A']:.2f} P@10_B={esm['P@10_B']:.2f} "
          f"(A/B only, D-018)")
    d = res["tm"]["paired_delta"]
    for k, v in d.items():
        if v.get("ci_excludes_zero") is not None:
            print(f"delta {k}: {v['point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] "
                  f"p={v['p_two_sided']:.4f} CI-excludes-0={v['ci_excludes_zero']}")
    print("wilcoxon: " + json.dumps(
        {k: {kk: vv for kk, vv in v.items() if kk in ("p", "p_bh", "mean_diff")}
         for k, v in res["wilcoxon_paired"].items()}))
    print(f"[analysis] done in {time.time() - t0:.0f}s -> results/metrics_primary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
