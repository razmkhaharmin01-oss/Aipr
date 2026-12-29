"""Synthetic end-to-end pipeline test (analysis.run) with PLANTED traps.

World: 36 proteins x 9-13 mutations; ~30% truly stabilizing. The synthetic
ThermoMPNN arm predicts ddG + N(0, sigma) with honest per-item sigma (the
MC-dropout proxy std equals the true error scale), and every protein carries
one TRAP: a destabilizing mutation (ddg=+2.5) predicted as strongly
stabilizing (pred=-3.0) with HIGH uncertainty. Strategy A must pick traps;
B (LCB penalty) must demote them; C (conformal) must abstain on them.
"""
import csv
import json
from pathlib import Path

import numpy as np

from thermorank import analysis

RNG = np.random.default_rng(7)
ESM_MODELS = ["synth_m1", "synth_m2", "synth_m3"]
ESM_GAIN = {"synth_m1": 0.8, "synth_m2": 1.0, "synth_m3": 1.2}


def build_world(tmp: Path):
    rng = np.random.default_rng(7)
    truth_rows, tm_rows, esm_rows = [], [], []
    pids = [f"P{i:03d}A" for i in range(36)]
    trap_keys = set()
    for pid in pids:
        n = int(rng.integers(9, 14))
        muts = []
        for j in range(n):
            if rng.random() < 0.30:
                ddg = float(rng.uniform(-4.0, -1.0))  # stabilizing
            else:
                ddg = float(rng.uniform(-0.4, 3.0))   # destabilizing
            sigma = float(rng.choice([0.2, 0.2, 0.6]))
            muts.append({"mut": f"A{j+1}G", "ddg": ddg, "sigma": sigma, "trap": False})
        # plant one ADVERSARIAL trap per protein: destabilizing truth, extreme
        # stabilizing prediction, and EXTREME honest sigma (stress level) ->
        # A must pick it, B (LCB) must demote it, C (conformal) must abstain.
        muts.append({"mut": "A500W", "ddg": 2.5, "sigma": 20.0, "trap": True,
                     "pred": -4.2})
        for m in muts:
            key = (pid, m["mut"])
            if m.get("trap"):
                pred = m["pred"]
                trap_keys.add(key)
            else:
                pred = m["ddg"] + float(rng.normal(0, m["sigma"]))
            truth_rows.append((pid, m["mut"], -m["ddg"]))  # file: positive = stabilizing
            tm_rows.append((pid, m["mut"], pred, m["sigma"]))
            for name in ESM_MODELS:
                # higher LLR = more stabilizing (aligned with -ddg), noisy
                llr = -m["ddg"] * ESM_GAIN[name] + float(rng.normal(0, 0.8))
                esm_rows.append((name, pid, m["mut"], llr))
    # write inputs in the official formats
    truth_csv = tmp / "s669.csv"
    with truth_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["", "PDB", "MUT", "DDG"])
        for i, (p, m, d) in enumerate(truth_rows):
            w.writerow([i, p, m, d])
    tm_csv = tmp / "tm_predictions.csv"
    with tm_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["protein_id", "mutation", "seq_idx", "pred_mean", "pred_std", "n_samples"])
        for p, m, pred, sd in tm_rows:
            w.writerow([p, m, 0, f"{pred:.6f}", f"{sd:.6f}", 21])
    esm_csv = tmp / "esm_llr.csv"
    with esm_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_name", "protein_id", "mutation", "idx", "llr"])
        for name, p, m, llr in esm_rows:
            w.writerow([name, p, m, 0, f"{llr:.6f}"])
    audit = tmp / "audit.json"
    audit.write_text(json.dumps({
        "excluded_from_primary": ["P000A", "P001A"],  # planted contaminated
    }))
    n_excluded_records = sum(1 for (p, m, d) in truth_rows if p in ("P000A", "P001A"))
    return truth_csv, tm_csv, esm_csv, audit, trap_keys, len(truth_rows), n_excluded_records


def test_synthetic_end_to_end(tmp_path):
    truth_csv, tm_csv, esm_csv, audit, trap_keys, n_total, n_excluded_records = build_world(tmp_path)
    out_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"
    res = analysis.run(truth_csv, tm_csv, esm_csv, audit, out_dir, fig_dir, n_boot=300)

    # 1. all artifacts exist and are non-empty
    for name in ("metrics_primary.json", "metrics_table.csv", "test_predictions.csv"):
        assert (out_dir / name).stat().st_size > 0, name
    for i in range(1, 6):
        f = fig_dir / f"fig{i}_{['ddg_distribution','pred_vs_ddg','precision_at_k','risk_coverage','uncertainty_quality'][i-1]}.png"
        assert f.exists() and f.stat().st_size > 5000, f

    # 2. configuration recorded; split is protein-level
    cfg = res["config"]
    assert cfg["n_cal_proteins"] + cfg["n_test_proteins"] == 34
    # 2b. exact counts: every synthetic mutation survived the join
    assert cfg["n_records_joined"] == n_total
    assert cfg["n_records_joined"] == n_excluded_records + cfg["n_cal_mutations"] + cfg["n_test_mutations"]
    assert cfg["n_records_total"] == n_total

    tm = res["tm"]
    boot = tm["bootstrap_bca"]

    # 3. BCa CI brackets the point estimate for the primary metrics
    for k in ("P@5_A", "P@10_A", "P@10_B", "relP@5%_A", "selP_C"):
        assert k in boot["point"], k
        assert boot["lo"][k] <= boot["point"][k] <= boot["hi"][k], k

    # 4. PLANTED effect: strategy B (uncertainty-aware) beats A at K=10
    assert tm["point"]["P@10_B"] > tm["point"]["P@10_A"]
    delta = tm["paired_delta"]["P@10_B-P@10_A"]
    assert delta["point"] > 0

    # 5. ESM arm present (A/B only, D-018) and aligned with truth
    esm = res["esm"]["point"]
    assert "P@10_C" not in esm and esm["P@10_A"] > esm["prevalence"]

    # 6. conformal calibration: empirical coverage near the 90% target
    assert 0.75 <= tm["point"]["conformal_coverage"] <= 0.98

    # 7. strategy C abstains (claimed fraction < 1) and its claimed set is
    #    at least as precise as A's forced picks
    sel = tm["point"]["C_selective"]
    assert 0.05 <= sel["coverage"] <= 0.98
    if sel["n_selected"] >= 10:
        assert sel["selective_precision"] >= tm["point"]["P@10_A"] - 1e-9

    # 8. traps: conformal claim rate must be LOW (C abstains on planted traps)
    rows = list(csv.DictReader(open(out_dir / "test_predictions.csv")))
    expected_a = sorted(rows, key=lambda r: (float(r["pred_mean"]), r["protein_id"], r["mutation"]))
    expected_rank_a = {(r["protein_id"], r["mutation"]): i for i, r in enumerate(expected_a, 1)}
    for r in rows:
        key = (r["protein_id"], r["mutation"])
        assert int(r["rank_A"]) == expected_rank_a[key]
    traps = [r for r in rows if (r["protein_id"], r["mutation"]) in trap_keys]
    assert traps, "no traps landed in the test split"
    claimed = sum(1 for r in traps if r["claimed_C"] == "True")
    assert claimed / len(traps) <= 0.30, f"{claimed}/{len(traps)} traps claimed by C"
    rank_a = np.mean([int(r["rank_A"]) for r in traps])
    rank_b = np.mean([int(r["rank_B"]) for r in traps])
    assert rank_b > rank_a  # B demotes traps below A's ranking

    # 9. uncertainty tracks error on this world (sigma was planted honestly)
    assert tm["point"]["spearman_u_vs_abs_err"] > 0.3

    # 10. paired Wilcoxon present
    assert set(res["wilcoxon_paired"]) >= {"B_vs_A", "B_vs_A_esm"}
    # 11. sensitivity analyses present
    assert "-0.3" in res["sensitivity_theta"] and "-1.0" in res["sensitivity_theta"]
    assert res["sensitivity_full94"]["n_proteins"] == cfg["n_test_proteins"] + 2
    assert res["sensitivity_full94"]["evaluation_scope"] == "test_plus_excluded_not_full_94"
