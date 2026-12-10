"""Pre-registered decision metrics: hand-computed cases (D-007)."""
import numpy as np

from thermorank.ranking.metrics import (auprc, auroc, benjamini_hochberg,
                                        enrichment_at_k, labels_dict,
                                        per_protein_topk_keys, pool_prevalence,
                                        precision_at_k, recall_at_k,
                                        risk_coverage_curve, selective_summary)


def _items():
    return [
        {"protein_id": "p1", "mutation": "A1G", "ddg": -1.0},
        {"protein_id": "p1", "mutation": "A2G", "ddg": -0.7},
        {"protein_id": "p2", "mutation": "B10A", "ddg": 0.3},
        {"protein_id": "p2", "mutation": "B11A", "ddg": -0.4},
        {"protein_id": "p3", "mutation": "C5D", "ddg": 2.0},
    ]


def test_labels_and_prevalence():
    lab = labels_dict(_items(), -0.5)
    assert lab[("p1", "A1G")] == 1.0 and lab[("p2", "B10A")] == 0.0
    assert pool_prevalence(lab) == 0.4  # 2 of 5 stabilizing at -0.5


def test_precision_at_k_hand_case():
    lab = labels_dict(_items(), -0.5)
    ranked = [("p1", "A1G"), ("p1", "A2G"), ("p2", "B11A"), ("p2", "B10A"), ("p3", "C5D")]
    assert precision_at_k(lab, ranked, 2) == 1.0
    assert precision_at_k(lab, ranked, 4) == 0.5
    assert precision_at_k(lab, ranked, 10) == 0.4  # k capped at n


def test_recall_at_k():
    lab = labels_dict(_items(), -0.5)
    ranked = [("p1", "A1G"), ("p2", "B11A"), ("p1", "A2G")]
    assert recall_at_k(lab, ranked, 1) == 0.5
    assert recall_at_k(lab, ranked, 3) == 1.0


def test_enrichment_at_k():
    lab = labels_dict(_items(), -0.5)
    ranked = [("p1", "A1G"), ("p1", "A2G"), ("p2", "B11A")]
    assert enrichment_at_k(lab, ranked, 2) == 1.0 / 0.4


def test_per_protein_topk_keys_ceil():
    items = [
        {"protein_id": "p1", "mutation": f"A{i}G", "pred_mean": float(i)} for i in range(10)
    ] + [
        {"protein_id": "p2", "mutation": f"B{i}G", "pred_mean": float(i)} for i in range(3)
    ]
    sel = per_protein_topk_keys(items, 0.1)  # ceil(0.1*10)=1, ceil(0.1*3)=1
    assert ("p1", "A0G") in sel and ("p2", "B0G") in sel and len(sel) == 2
    sel = per_protein_topk_keys(items, 0.25)  # ceil(2.5)=3, ceil(0.75)=1
    assert sum(1 for k in sel if k[0] == "p1") == 3


def test_selective_summary():
    lab = labels_dict(_items(), -0.5)
    sel = [("p1", "A1G"), ("p1", "A2G")]
    abst = [("p2", "B10A"), ("p2", "B11A"), ("p3", "C5D")]
    ss = selective_summary(lab, sel, abst)
    assert ss["coverage"] == 0.4 and ss["selective_precision"] == 1.0
    assert ss["n_selected"] == 2 and ss["n_abstained"] == 3


def test_risk_coverage_curve():
    lab = labels_dict(_items(), -0.5)
    ranked = [("p1", "A1G"), ("p1", "A2G"), ("p2", "B11A"), ("p2", "B10A"), ("p3", "C5D")]
    cov, risk = risk_coverage_curve(lab, ranked)
    assert cov[0] == 0.2 and cov[-1] == 1.0
    assert risk[0] == 0.0 and risk[-1] == 1 - 0.4
    assert np.all(np.diff(cov) > 0)


def test_bh_fdr_monotone():
    adj = benjamini_hochberg([0.01, 0.02, 0.5])
    assert adj[0] <= adj[1] <= adj[2]
    assert abs(adj[0] - 0.03) < 1e-12 and abs(adj[1] - 0.03) < 1e-12
    assert adj[2] == 0.5


def test_auroc_auprc_hand_cases():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert abs(auroc([0, 1, 0], [0.2, 0.6, 0.8]) - 0.5) < 1e-12
    assert abs(auprc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) - 1.0) < 1e-12
    assert np.isnan(auroc([1, 1], [0.1, 0.2]))  # no negatives
