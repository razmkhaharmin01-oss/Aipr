"""CSV loaders: sign flip enforcement, dedup, bad-row skipping, schema."""
import logging

import pytest

from thermorank.data.loaders import load_predictions_csv, load_s669, load_truth_csv

HEADER = ",PDB,MUT,DDG\n"  # official s669_clean_dir.csv format


def _write(tmp_path, rows):
    p = tmp_path / "s669.csv"
    p.write_text(HEADER + "".join(rows))
    return p


def test_load_s669_flips_sign(tmp_path):
    # file stores POSITIVE = stabilizing (D-012); loader must flip
    p = _write(tmp_path, ["0,1A0FA,S11A,-1.8\n", "1,1A0FA,A104H,-2.69\n"])
    recs = load_s669(p, flip_sign=True)
    assert len(recs) == 2
    assert recs[0].ddg == 1.8  # flipped: -1.8 -> +1.8 (destabilizing in our convention)
    assert recs[1].ddg == 2.69


def test_load_s669_dedup_and_bad_rows(tmp_path, caplog):
    p = _write(tmp_path, [
        "0,1A0FA,S11A,-1.8\n",
        "1,1A0FA,S11A,-1.8\n",     # duplicate -> skipped
        "2,1A0FA,B11A,-1.0\n",     # invalid residue -> skipped
        "3,1A0FA,notamut,-1.0\n",   # unparsable -> skipped
        "4,1A0FA,S11A,abc\n",      # bad ddg -> skipped
        "5,1A0FA,Ala104His,-2.69\n",  # 3-letter -> converted
    ])
    with caplog.at_level(logging.WARNING):
        recs = load_s669(p, flip_sign=True)
    assert len(recs) == 2
    keys = [r.key for r in recs]
    assert ("1A0FA", "S11A") in keys and ("1A0FA", "A104H") in keys


def test_load_s669_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_s669(tmp_path / "missing.csv")


def test_truth_csv_conflict_detection(tmp_path):
    p = tmp_path / "truth.csv"
    p.write_text("protein_id,mutation,ddg\np,S11A,-1.8\np,S11A,-1.8\n")
    assert load_truth_csv(p, flip_sign=True)[("p", "S11A")] == 1.8
    p.write_text("protein_id,mutation,ddg\np,S11A,-1.8\np,S11A,+1.8\n")
    with pytest.raises(ValueError):
        load_truth_csv(p, flip_sign=True)


def test_predictions_csv_optional_columns(tmp_path):
    p = tmp_path / "pred.csv"
    p.write_text("protein_id,mutation,pred_mean,pred_std,u_dis,esm_score\n"
                 "p,S11A,-1.2,0.3,0.5,1.5\n")
    rows = load_predictions_csv(p)
    assert rows[0]["pred_mean"] == -1.2 and rows[0]["pred_std"] == 0.3
    assert rows[0]["u_dis"] == 0.5 and rows[0]["esm_score"] == 1.5
    p.write_text("protein_id,mutation,pred_mean\np,S11A,-1.2\n")
    rows = load_predictions_csv(p)
    assert rows[0]["pred_std"] == 0.0 and rows[0]["esm_score"] is None
