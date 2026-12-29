import pytest

from thermorank.analysis import build_items
from thermorank.data.records import MutationRecord


def test_build_items_rejects_missing_esm_model():
    records = [
        MutationRecord("p1", "A1G", -1.0),
        MutationRecord("p1", "A2G", 1.0),
    ]
    tm = {r.key: (float(i), 0.1) for i, r in enumerate(records)}
    esm = {
        records[0].key: {"m1": 1.0, "m2": 2.0},
        records[1].key: {"m1": 2.0},
    }
    with pytest.raises(ValueError, match="m2"):
        build_items(records, tm, esm)
