import copy
import gzip
import json

import numpy as np
import pytest

from recomb_eval import bp_qconditional as c


def _opt():
    return dict(pair=["A", "B"], equivalents=[["A", "B"]], valid=True,
                unique=True, single_exact=False, ranges=[[2, 3], [6, 7]],
                f=dict(raw_other=1, runner=2, ties=0, arm_err=.03,
                       specificity=.1, disjoint=1))


def _call():
    opt = _opt()
    final = dict(source="cross", path=list(opt["pair"]), reason="legacy",
                 candidate_read_ranges=[dict(event=0, ranges=opt["ranges"])])
    return dict(id="r", scored=True, candidate=opt, final=final,
                guarded=final, prob=dict(cross=.8, path=.6, cover=.3))


def _append(call):
    groups = [dict(cells=[dict(rate=r), dict(rate=.1)]) for r in (.2, .75)]
    return c._append(call, np.zeros(7), groups)


def test_nesting_and_preservation():
    call = _call()
    original = copy.deepcopy(call)
    result = _append(call)
    assert call == original
    assert {k: result[k] for k in original} == original
    assert result["conditional"] == dict(path_given_cross=.5, cover_given_path=.75)
    assert result["confidence"] == pytest.approx(dict(cross=.8, path=.4, cover=.3))
    assert result["reported"]["status"] == "localized"
    assert result["reported"]["confidence"] == result["confidence"]


@pytest.mark.parametrize("change,status", [
    ("unscored", "unassessed"), ("single_exact", "unresolved"),
    ("same_donor", "unresolved"), ("invalid", "unresolved"),
    ("missing_pair", "unresolved"), ("empty_equivalents", "unresolved"),
    ("absent", "unresolved"), ("legacy_single", "unresolved"),
    ("alternative", "source_only"), ("nonunique", "source_only"),
    ("other_path", "source_only"), ("other_ranges", "path"), ("no_ranges", "path"),
])
def test_terminal_report(change, status):
    call = _call()
    opt = call["candidate"]
    if change == "unscored":
        call.update(scored=False, prob={})
    elif change == "single_exact":
        opt["single_exact"] = True
    elif change == "same_donor":
        opt["equivalents"].append(["C", "C"])
    elif change == "invalid":
        opt["valid"] = False
    elif change == "missing_pair":
        opt["equivalents"] = [["C", "D"]]
    elif change == "empty_equivalents":
        opt["equivalents"] = []
    elif change == "absent":
        call["candidate"] = None
    elif change == "legacy_single":
        call["final"]["source"] = "single"
    elif change == "alternative":
        opt["equivalents"].append(["C", "D"])
    elif change == "nonunique":
        opt["unique"] = False
    elif change == "other_path":
        call["final"]["path"].reverse()
    elif change == "other_ranges":
        call["final"]["candidate_read_ranges"] = []
    else:
        opt["ranges"] = []
        del call["prob"]["cover"]
    result = _append(call)
    report = result["reported"]
    assert report["status"] == status
    assert report["candidate_read_ranges"] == []
    if status in {"unresolved", "unassessed"}:
        assert report["confidence"] == {} and report["path"] == []
        assert report["source"] == ("uncertain" if status == "unresolved" else status)
    elif status == "source_only":
        assert report["confidence"] == {"cross": .8} and report["path"] == []
    else:
        assert report["path"] == opt["pair"] and set(report["confidence"]) == {"cross", "path"}
    if change in {"unscored", "no_ranges"}:
        assert result["conditional"] == {} and result["confidence"] == call["prob"]


@pytest.mark.parametrize("ranges", [
    [[-1, 0]], [[5, 4]], [[2, 4], [4, 6]], [[1.5, 2]], [[1]]])
def test_invalid_ranges(ranges):
    call = _call()
    call["candidate"]["ranges"] = ranges
    with pytest.raises(ValueError):
        _append(call)


def _write(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def test_fit_predict_and_guards(tmp_path, monkeypatch):
    model = tmp_path / "model.json"
    fitted = tmp_path / "conditional.json"
    model.write_bytes(b"{}")
    a, b = (str(tmp_path / k) for k in ("train", "calib"))
    monkeypatch.setattr(c.q, "_option", lambda row: row["opt"])
    monkeypatch.setattr(c.q, "_labels", lambda opt, truth: truth)
    for prefix, ids in ((a, ["1", "2"]), (b, ["3"])):
        _write(prefix + ".features.gz", [dict(id=k, hash=k, opt=_opt()) for k in ids])
        _write(prefix + ".truth.gz", [dict(id=k, cross=True, path=k != "2",
                                            cover=k == "1") for k in ids])
    c.fit(a, b, model, fitted)
    data = json.loads(fitted.read_bytes())
    high = data["groups"][1]
    assert high["cells"][0] == dict(n=2, covered=1, rate=.5)
    assert high["cells"][1] == dict(n=0, covered=0, rate=.5)
    assert data["support"]["train"]["proposed_cross"] == 2
    assert data["support"]["calib"]["correct_path"] == 1

    features, out = tmp_path / "f.gz", tmp_path / "out.gz"
    monkeypatch.setattr(c.q, "predict", lambda row, models: dict(_call(), id=row["id"]))
    _write(features, [dict(id="x"), dict(id="x")])
    with pytest.raises(ValueError, match="duplicate"):
        c.predict(features, model, fitted, out)
    assert not out.exists()
    _write(features, [dict(id="x")])
    c.predict(features, model, fitted, out)
    assert next(iter(c.q._rows(out)))["reported"]["status"] == "localized"
    model.write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="digest"):
        c.predict(features, model, fitted, tmp_path / "other.gz")
    _write(a + ".features.gz", [dict(id="1", hash=" AbC ", opt=_opt()),
                                dict(id="2", hash="2", opt=_opt())])
    _write(b + ".features.gz", [dict(id="3", opt=_opt())])
    truth = dict(id="3", cross=True, path=True, cover=False)
    _write(b + ".truth.gz", [dict(truth, clean_hash="abc")])
    with pytest.raises(ValueError, match="overlap"):
        c.fit(a, b, model, tmp_path / "bad.json")

    for fields in ({}, {"hash": " \t"}, {"hash": 123}):
        _write(b + ".truth.gz", [{**truth, **fields}])
        with pytest.raises(ValueError, match="hash"):
            c.fit(a, b, model, tmp_path / "bad.json")

    _write(b + ".features.gz", [dict(id="3", hash="3", opt=dict(_opt(), ranges=[]))])
    for invalid_cross in (0, 1, "false", None):
        _write(b + ".truth.gz", [dict(truth, cross=invalid_cross)])
        with pytest.raises(ValueError, match=r"truth\.cross must be bool"):
            c.fit(a, b, model, tmp_path / "bad.json")
