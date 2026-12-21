"""Candidate probability, leakage, and conservative decision tests."""

import gzip
import json
import math

import numpy as np
import pytest

from recomb_eval import bp_qprob as q


def row(id_="r"):
    f = dict.fromkeys(q.FIELDS, 1.)
    f.update(u=21, raw_long=3, plain=2.9, robust=2, gain=6, arm_err=.125, disjoint=2)
    opt = dict(side="left", pair=["A", "B"], equivalents=[["A", "B"]],
               single_exact=False, valid=True, unique=True, ranges=[[2, 3], [6, 8]], f=f)
    return dict(id=id_, base="uncertain", path=[], candidate_read_ranges=[],
                action="review_keep", qc_failed=0, options=[opt])


def models():
    result = {}
    for key in q.ENDS:
        names = q.NAMES + (["union_width"] if key == "cover" else [])
        result[key] = dict(features=names, mean=[0.] * len(names), std=[1.] * len(names),
                           coef=[4.] + [0.] * len(names), platt=[1., 1.])
    return result


def dump(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")


def dataset(prefix, *, ids=None, hashes=None, mismatch=False, short=False):
    ids = ids or [prefix.name + str(i) for i in range(4)]
    hashes = hashes or ["hash-" + v for v in ids]
    rows = [row(v) for v in ids]
    truths = [dict(id=v, hash=h, cross=i > 0, path=["A", "B"] if i > 1 else [],
                   cuts=[3] if i == 3 else [5]) for i, (v, h) in enumerate(zip(ids, hashes))]
    if mismatch:
        truths.reverse()
    dump(str(prefix) + ".features.gz", rows)
    dump(str(prefix) + ".truth.gz", truths[:-1] if short else truths)


def test_math():
    x = np.column_stack((np.ones(4), [-2., -1., 1., 2.]))
    y = np.array([0., 0., 1., 1.])
    penalty = np.array([.02, 3.])
    b = q._irls(x, y, penalty, np.zeros(2))
    assert b[1] > 0
    np.testing.assert_allclose(x.T @ (q._sigmoid(x @ b) - y) + penalty*b, 0, atol=1e-7)
    assert q._platt([2, 3], [True, True]) == [0., 1.]
    assert q._platt([-8, -7, 7, 8], [1, 1, 0, 0])[1] == 0.
    assert 0 < q._prob(-10000) < q._prob(10000) < 1


def test_joint_labels_and_width():
    opt = row()["options"][0]
    truth = dict(path=opt["pair"], cross=True, cuts=[5])
    assert q._vector(opt, "cover")[-1] == 5
    assert q._labels(opt, truth) == dict(path=True, cross=True, cover=False)
    assert q._labels(opt, dict(truth, cuts=[6]))["cover"]
    assert not q._labels(opt, dict(truth, cuts=[3, 6]))["cover"]
    assert not any(q._labels(opt, dict(truth, cross=False)).values())
    assert not q._labels(opt, dict(truth, path=["B", "A"], cuts=[6]))["cover"]


def test_calibrated_restore():
    r = row()
    pred = q.predict(r, models())
    assert pred["raw"]["cross"] == pytest.approx(1 / (1 + math.exp(-4)))
    assert pred["prob"]["cross"] == pytest.approx(1 / (1 + math.exp(-5)))
    assert pred["guarded"]["source"] == "uncertain"
    opt = r["options"][0]
    assert pred["final"]["path"] == opt["pair"]
    assert pred["final"]["candidate_read_ranges"] == [{"event": 0, "ranges": opt["ranges"]}]
    opt["ranges"] = []
    pred = q.predict(r, models())
    assert "cover" not in pred["prob"] and "cover" not in pred["raw"]
    assert "cover" not in pred["calibrated_unconstrained"]
    assert pred["final"]["candidate_read_ranges"] == []


@pytest.mark.parametrize("cross,path", [(1., 2.), (5., 1.)])
def test_joint_probability_nesting(cross, path):
    m = models()
    for key, logit in zip(q.ENDS, (cross, path, 6.)):
        m[key]["platt"] = [logit, 0.]
    r = dict(row(), base="cross", path=["A", "B"])
    pred = q.predict(r, m)
    cal = pred["calibrated_unconstrained"]
    assert cal == pytest.approx(dict(zip(q.ENDS, q._sigmoid([cross, path, 6.]))))
    assert pred["raw"] == pytest.approx(dict.fromkeys(q.ENDS, q._sigmoid(4.)))
    lower = min(cal["cross"], cal["path"])
    assert pred["prob"] == {"cross": cal["cross"], "path": lower, "cover": lower}
    assert pred["guarded"]["source"] == "cross"
    assert pred["guarded"]["path"] == []


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
@pytest.mark.parametrize("field", ["coef", "platt"])
def test_nonfinite_logits_rejected(field, value):
    m = models()
    m["path"][field][0] = value
    with pytest.raises(ValueError, match="nonfinite prediction logit"):
        q.predict(row(), m)


@pytest.mark.parametrize("base", ["cross", "uncertain"])
@pytest.mark.parametrize("equivalents", [[], [["B", "A"]]])
def test_missing_fitted_pair_veto(base, equivalents):
    r = dict(row(), base=base)
    if base == "cross":
        r.update(path=["A", "B"], candidate_read_ranges=[{"event": 0, "ranges": [[2, 3]]}])
    r["options"][0]["equivalents"] = equivalents
    pred = q.predict(r, models())
    assert pred["scored"]
    for stage in ("guarded", "final"):
        assert pred[stage]["source"] == "uncertain"
        assert pred[stage]["path"] == pred[stage]["candidate_read_ranges"] == []


@pytest.mark.parametrize("change,restored", [
    ({"ties": 2}, False), ({"eq_cuts": 0}, False), ({"disjoint": 1}, False),
    ({"disjoint": 1, "raw_other": 2}, True), ({"disjoint": 1, "runner": 2}, True),
    ({"raw_other": 0}, False), ({"runner": 0}, False),
])
def test_path_restoration_gates(change, restored):
    r = row()
    opt = r["options"][0]
    opt["f"].update(change)
    result = q.predict(r, models())["final"]
    assert result["source"] == "cross"
    assert result["path"] == (opt["pair"] if restored else [])
    expected_ranges = [{"event": 0, "ranges": opt["ranges"]}] if restored else []
    assert result["candidate_read_ranges"] == expected_ranges


@pytest.mark.parametrize("change,source,path", [
    ({"equivalents": [["A", "B"], ["C", "B"]]}, "cross", []),
    ({"equivalents": [["A", "B"], ["C", "C"]]}, "uncertain", []),
    ({"single_exact": True}, "uncertain", []),
    ({"valid": False}, "uncertain", []),
    ({"unique": False}, "cross", []),
])
def test_equivalence(change, source, path):
    r = row()
    r["options"][0].update(change)
    result = q.predict(r, models())["final"]
    assert (result["source"], result["path"]) == (source, path)


@pytest.mark.parametrize("key,value", [
    ("u", 20), ("u", 49), ("marker_count", 0), ("raw_long", 2), ("plain", 2.89),
    ("robust", 1.99), ("gain", 5.99), ("arm_err", .126),
])
def test_quality_veto(key, value):
    r = row()
    r["options"][0]["f"][key] = value
    pred = q.predict(r, models())
    assert pred["scored"] and pred["final"]["source"] == "uncertain"


@pytest.mark.parametrize("change", [
    {"qc_failed": 1}, {"options": []}, {"options": [{}, {}]}, {"action": "withdraw_cross"},
    {"base": "single"}, {"action": "preserve", "base": "cross"},
])
def test_unassessed(change):
    r = dict(row(), path=["old"], candidate_read_ranges=[{"event": 0, "ranges": [[4, 4]]}])
    r.update(change)
    pred = q.predict(r, {})
    assert not pred["scored"] and pred["candidate"] is None
    assert pred["raw"] == pred["calibrated_unconstrained"] == pred["prob"] == {}
    assert pred["final"] == pred["guarded"] == dict(
        source=r["base"], path=r["path"], candidate_read_ranges=r["candidate_read_ranges"],
        reason="unassessed")


def test_baseline_cross():
    r = dict(row(), base="cross")
    m = models()
    assert q.predict(r, m)["final"]["path"] == []
    r["path"] = ["B", "A"]
    assert q.predict(r, m)["guarded"]["path"] == []
    r["path"] = ["A", "B"]
    assert q.predict(r, m)["final"]["path"] == r["path"]
    m["path"]["platt"] = [0., 0.]
    assert q.predict(r, m)["final"]["source"] == "cross"
    assert q.predict(r, m)["final"]["path"] == []
    m["cross"]["platt"] = [-1., 0.]
    assert q.predict(r, m)["final"]["source"] == "uncertain"


@pytest.mark.parametrize("kwargs,error", [
    ({"ids": ["t0", "c1", "c2", "c3"]}, "overlap"),
    ({"hashes": ["hash-t0", "other1", "other2", "other3"]}, "overlap"),
    ({"ids": ["x", "x", "y", "z"]}, "duplicate"),
    ({"mismatch": True}, "mismatch"), ({"short": True}, "mismatch"),
])
def test_reject_bad_split(tmp_path, kwargs, error):
    train, calib = tmp_path / "t", tmp_path / "c"
    dataset(train)
    dataset(calib, **kwargs)
    with pytest.raises(ValueError, match=error):
        q.fit(train, calib)


def test_cli(tmp_path):
    train, calib = tmp_path / "t", tmp_path / "c"
    dataset(train)
    dataset(calib)
    model, out = tmp_path / "model.json", tmp_path / "pred.gz"
    q.main(["fit", "--train", str(train), "--calib", str(calib), "--out", str(model)])
    args = ["predict", "--features", str(calib) + ".features.gz",
            "--model", str(model), "--out", str(out)]
    q.main(args)
    results = list(q._rows(out))
    assert [v["id"] for v in results] == ["c0", "c1", "c2", "c3"]
    for v in results:
        assert v["scored"] and 0 < v["prob"]["cover"] < v["prob"]["cross"] < 1
    original = out.read_bytes()
    with pytest.raises(FileExistsError):
        q.main(args)
    assert out.read_bytes() == original
