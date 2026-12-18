"""Label-free partition streams, source-only deployment and lock selection."""

from fractions import Fraction
import json
import pickle

import numpy as np
import pytest

from test_controller import PLAN, synthetic
import policy13
import search13
import probe13


def take(g, ix):
    return [g[i] for i in ix]


def test_pcg_ties_order_and_inner_seed_streams():
    graphs = [
        dict(id=15 - i, x=np.ones((1, 1)), edge_index=np.empty((2, 0), int)) for i in range(16)
    ]
    h, low, high = search13.holdout(graphs)
    assert h.tolist() == list(range(2, 14))
    assert low.tolist() == [14, 15] and high.tolist() == [0, 1]
    parts = search13.episodes(graphs, 3)
    assert [q.tolist() for a, q in parts] == [
        [0, 4, 7, 8],
        [1, 10, 11, 13],
        [1, 2, 3, 15],
        [5, 10, 11, 12],
        [1, 3, 13, 14],
        [5, 6, 7, 9],
        [1, 3, 5, 15],
        [1, 6, 11, 14],
    ]
    for a, q in parts:
        assert np.all(np.diff(a) > 0)
        np.testing.assert_array_equal(np.sort(np.r_[a, q]), np.arange(16))
    assert [
        search13.seeds(dict(dataset_code=1), 2, 1, e, 3, n)
        for e, n in [(6, False), (6, True), (8, True)]
    ] == [(2967947253, 2023107221), (726383279, 1849417361), (1491769939, 3568832257)]
    with pytest.raises(ValueError):
        search13.holdout(graphs * 2)


def test_grid_identity_and_ties():
    grid = policy13.specs(PLAN, True)
    assert len(grid) == len({tuple(sorted(h.items())) for h in grid.values()}) == 22
    fixed = policy13.specs(PLAN, False)
    assert fixed["Full"] == grid["H09"] and "H09" not in fixed and "Tuned" not in fixed
    assert grid["H08"] == dict(grid["H09"], rank=0)
    accuracy = dict(
        H01=Fraction(70),
        H02=Fraction(6985, 100),
        H09=Fraction(6985, 100),
        H00=Fraction(698499, 10000),
    )
    loss = dict(H01=0.43, H02=0.42, H09=0.42 + 1e-13, H00=0.1)
    assert search13.choose(accuracy, loss)[0] == "H09"
    loss["H09"] += 2e-12
    assert search13.choose(accuracy, loss)[0] == "H02"
    loss["H01"] = 0.42
    assert search13.choose(accuracy, loss)[0] == "H01"


def test_nested_and_validation_label_isolation():
    cfg, gs, _, models = synthetic()
    h, l, r = search13.holdout(gs)
    inner = take(gs, h)
    target = np.arange(len(inner)) % 2
    state = policy13.fit(
        cfg,
        PLAN,
        "U",
        0,
        0,
        inner,
        target,
        dict.fromkeys(range(8), models),
        models,
        nested=True,
        steps=2,
    )
    assert state["ids"] == h.tolist()
    low, high = take(gs, l), take(gs, r)
    minimal = policy13.inference_state(state)
    assert not {"private", "query", "rho_range", "rho"}.intersection(minimal)
    pred = policy13.validate(minimal, models, low, high)
    assert pickle.dumps(pred) == pickle.dumps(policy13.validate(state, models, low, high))
    assert len(pred["scores"]) == len(pred["validation"]) == 2
    for score, probe in zip(pred["scores"], pred["validation"]):
        np.testing.assert_array_equal(score["H09"], probe["Full"])
    with pytest.raises(ValueError):
        policy13.validate(state, models, inner[:2], high)
    pred3 = [dict(pred, seed=i) for i in range(3)]
    frozen = pickle.dumps((state, pred3))
    for y in ([0, 1], [1, 0], [1, 1]):
        lock = search13.select(cfg, PLAN, "U", 0, pred3, y, y, {"teacher": "fixture"})
        assert lock["available"] and len(lock["means"]) == 22
        assert len(lock["metrics"]["H09"]) == 6
        assert (lock["means"]["H09"]["AUC_pct"] is None) == (y == [1, 1])
        json.dumps(lock, allow_nan=False)
        assert pickle.dumps((state, pred3)) == frozen
    with pytest.raises(ValueError):
        search13.select(cfg, PLAN, "U", 1, pred3, [0, 1], [1, 0], {"teacher": "fixture"})
    with pytest.raises(ValueError):
        search13.select(cfg, PLAN, "U", 0, pred3[::-1], [0, 1], [1, 0], {"teacher": "fixture"})
    with pytest.raises(ValueError):
        policy13.fit(cfg, PLAN, "U", 0, 0, inner, np.zeros(len(gs)), {}, models, nested=True)


def test_single_class_and_incomplete_teachers():
    cfg, gs, test, models = synthetic()
    h, l, r = search13.holdout(gs)
    state = policy13.fit(cfg, PLAN, "U", 0, 0, take(gs, h), np.zeros(len(h)), {}, [], nested=True)
    pred = policy13.validate(state, [], take(gs, l), take(gs, r))
    assert not pred["available"] and not pred["scores"]
    lock = search13.select(
        cfg, PLAN, "U", 0, [dict(pred, seed=i) for i in range(3)], [1, 1], [1, 0], {"reason": "H"}
    )
    assert lock["selected"] == "H09" and not lock["available"]
    for y in (np.zeros(16), np.arange(16) % 2):
        with pytest.raises(ValueError):
            policy13.fit(cfg, PLAN, "U", 0, 0, gs, y, {}, models)
    state = policy13.fit(cfg, PLAN, "U", 0, 0, gs[:3], [1, 0, 1], {}, models)
    assert not state["available"]
    out = policy13.blind(state, PLAN, 1, test, models * 9, np.zeros(len(test)), "H08")
    for key in ("Full", "Single", "Matched", "H08", "Tuned"):
        np.testing.assert_array_equal(out["scores"][key], out["scores"]["E4"])


def test_window_shares_production_schedule_and_discards_optimizer_state():
    cfg, gs, _, models = synthetic()
    args = cfg, PLAN, "U", 0, 0, gs, np.arange(16) % 2, dict.fromkeys(range(8), models), models
    run, info = probe13.window(*args)
    assert info["cache_bytes"] > 0 and info["numerics"]["probability_max"] < 1e-4
    ref = run(steps=2)
    assert run(steps=100)["theta"] != ref["theta"]
    assert ref == run(steps=2)
    state = policy13.fit(*args, steps=2)
    assert ref == {k: state["training"]["policies"]["Full"][k] for k in ref}
