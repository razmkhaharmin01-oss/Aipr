#!/usr/bin/env python3
"""Stage 1 smoke test (PROGRESS.md acceptance criteria).

1. Load the official thermoMPNN_default.pt and print checkpoint facts.
2. Reproduce the OFFICIAL example output examples/ThermoMPNN_inference_2OCJ.csv
   with our adapter (validates: vendor code path, weights integrity, adapter
   correctness, output sign convention) — max |diff| must be < 1e-3 (GPU vs
   CPU float noise; observed max 5.9e-4).
3. Sign-convention verification (D-007): predict a sample of S669 proteins
   and report Spearman(pred, DDG_csv) vs Spearman(pred, -DDG_csv). The correct
   convention is recorded in reports/DECISIONS.md (D-012) BEFORE any unblinded
   evaluation on the test split.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

import torch
from scipy import stats as sps

from thermorank.models import ThermoMPNNPredictor

VENDOR = REPO / "vendor" / "ThermoMPNN"
CKPT = VENDOR / "models" / "thermoMPNN_default.pt"
S669 = REPO / "data" / "raw" / "s669_clean_dir.csv"
PDB_DIR = REPO / "data" / "structures"
OUT = REPO / "results" / "stage1_smoke.json"

SMOKE_PROTEINS = 8  # deterministic first-N proteins for the sign check


def reproduce_2ocj(model: ThermoMPNNPredictor) -> dict:
    ref_csv = VENDOR / "examples" / "ThermoMPNN_inference_2OCJ.csv"
    rows = list(csv.DictReader(open(ref_csv)))
    ref = {(r["wildtype"], int(r["position"]), r["mutation"]): float(r["ddG_pred"]) for r in rows}
    muts = [(r[0], r[1], r[2]) for r in ref]  # (wt, 0-based seq index, mt) — official SSM convention
    got_rows, stats_ = model.predict_protein(
        VENDOR / "examples" / "2OCJ.pdb", "A", muts, protein_id="2OCJ")
    got = {(r["mutation"][0], r["seq_idx"], r["mutation"][-1]): r["pred_mean"]
           for r in got_rows}
    diffs = [abs(got[k] - v) for k, v in ref.items() if k in got]
    return {
        "n_reference": len(ref),
        "n_ours": len(got),
        "n_common": len(diffs),
        "max_abs_diff": max(diffs) if diffs else None,
        "mean_abs_diff": sum(diffs) / len(diffs) if diffs else None,
        # official output was produced on GPU; CPU replay differs only by
        # float-arithmetic noise (observed max ~6e-4, mean ~1e-4)
        "reproduced_within_1e-3": bool(diffs) and max(diffs) < 1e-3,
    }


def sign_check(model: ThermoMPNNPredictor) -> dict:
    records = list(csv.DictReader(open(S669)))
    by_pid: dict[str, list] = {}
    for r in records:
        by_pid.setdefault(r["PDB"], []).append(r)
    pids = sorted(by_pid)[:SMOKE_PROTEINS]
    preds, ddgs = [], []
    n_map = {"official_index": 0, "official_gap_hack": 0, "direct_walk": 0, "unmapped": 0}
    for pid in pids:
        code, chain = pid[:4], pid[4]
        muts = [(r["MUT"][0], r["MUT"][1:-1], r["MUT"][-1]) for r in by_pid[pid]]
        rows, st = model.predict_protein(PDB_DIR / f"{code}.pdb", chain, muts, protein_id=pid)
        for k in n_map:
            n_map[k] += st["map_paths"].get(k, st["unmapped"] if k == "unmapped" else 0)
        got = {r["mutation"]: r["pred_mean"] for r in rows}
        for r in by_pid[pid]:
            if r["MUT"] in got:
                preds.append(got[r["MUT"]])
                ddgs.append(float(r["DDG"]))
    rho_raw = sps.spearmanr(preds, ddgs).statistic
    rho_neg = sps.spearmanr(preds, [-d for d in ddgs]).statistic
    return {
        "n_proteins": len(pids),
        "n_mutations_scored": len(preds),
        "mapping": n_map,
        "spearman_pred_vs_ddg_csv": float(rho_raw),
        "spearman_pred_vs_neg_ddg_csv": float(rho_neg),
        "conclusion": (
            "CSV stores ddG with POSITIVE=stabilizing (flip_sign=True for our "
            "negative=stabilizing convention; matches official ddgBenchDataset "
            "row.DDG * -1)"
            if rho_neg > rho_raw else
            "CSV stores ddG with NEGATIVE=stabilizing (flip_sign=False)"
        ),
    }


def main() -> int:
    torch.set_num_threads(2)
    print("== Stage 1 smoke test ==")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    facts = {
        "checkpoint_keys": sorted(k for k in ck.keys())[:6],
        "n_state_keys": len(ck["state_dict"]),
        "pytorch_lightning_version": ck.get("pytorch-lightning_version"),
        "hyper_parameters": {k: (v if isinstance(v, (int, float, str, bool, list)) else str(v))
                            for k, v in list(ck.get("hyper_parameters", {}).items())[:12]},
    }
    print(json.dumps(facts, indent=2, default=str)[:1200])

    model = ThermoMPNNPredictor(CKPT, vendor_dir=VENDOR, mc_dropout=0)
    rep = reproduce_2ocj(model)
    print("2OCJ reproduction:", json.dumps(rep, indent=2))

    sign = sign_check(model)
    print("sign check:", json.dumps(sign, indent=2))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"checkpoint_facts": facts, "reproduce_2ocj": rep,
                               "sign_check": sign}, indent=2))
    print(f"wrote {OUT}")
    ok = rep["reproduced_within_1e-3"] and sign["n_mutations_scored"] >= 40 \
        and sign["spearman_pred_vs_neg_ddg_csv"] > 0
    print("STAGE1 SMOKE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
