"""Strategy A/B/C behaviour (deterministic ordering, LCB penalty, abstention)."""
from thermorank.ranking.strategies import strategy_a, strategy_b, strategy_c
from thermorank.uq.conformal import split_conformal_quantile


def _items():
    return [
        {"protein_id": "p1", "mutation": "A1G", "pred_mean": -2.0, "u": 0.1},
        {"protein_id": "p1", "mutation": "A2G", "pred_mean": -1.9, "u": 2.0},  # uncertain
        {"protein_id": "p1", "mutation": "A3G", "pred_mean": -1.0, "u": 0.1},
        {"protein_id": "p2", "mutation": "B1G", "pred_mean": 0.5, "u": 0.2},
    ]


def test_strategy_a_sorts_by_pred_asc():
    order = [it["mutation"] for it in strategy_a(_items())]
    assert order == ["A1G", "A2G", "A3G", "B1G"]


def test_strategy_b_lcb_reweights():
    # B ranks by pred + z*u (ascending): A1G: -2.1, A2G: +0.1, A3G: -0.9, B1G: 0.7
    order = [it["mutation"] for it in strategy_b(_items(), z=1.0)]
    assert order == ["A1G", "A3G", "A2G", "B1G"]


def test_strategy_c_abstains_non_guaranteed():
    # q=0.5: bound = pred + 0.5*(1+u); only A1G: -2.0+0.55 < -0.5 passes
    kept, abst = strategy_c(_items(), q=0.5, theta=-0.5)
    kept_keys = [it["mutation"] for it in kept]
    assert kept_keys == ["A1G"]
    assert {it["mutation"] for it in abst} == {"A2G", "A3G", "B1G"}
    assert abst[0]["abstain_reason"]


def test_strategy_b_with_zero_u_equals_a():
    items = [dict(it, u=0.0) for it in _items()]
    a = [i["mutation"] for i in strategy_a(items)]
    b = [i["mutation"] for i in strategy_b(items)]
    assert a == b


def test_deterministic_tie_ordering():
    items = [
        {"protein_id": "p1", "mutation": "A9G", "pred_mean": -1.0, "u": 0.0},
        {"protein_id": "p1", "mutation": "A1G", "pred_mean": -1.0, "u": 0.0},
    ]
    assert [i["mutation"] for i in strategy_a(items)] == ["A1G", "A9G"]


def test_split_conformal_quantile_export():
    # n=3, alpha=0.5 -> k = ceil(4*0.5) = 2 -> 2nd smallest score
    assert split_conformal_quantile([1.0, 2.0, 3.0], alpha=0.5) == 2.0
