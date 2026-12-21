import csv
import json
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from recomb_eval import cohort_report as report


def sample(name="样本一"):
    baseline = dict.fromkeys(report.BASE, 0)
    baseline.update(exact=1, compatible=1, unresolved=2, failed=1)
    after = dict(baseline, **dict.fromkeys(report.FINAL, 0))
    return {
        "name": name, "batch": "批次", "n": 3, "manifest_sha256": "a"*64,
        "panel": ["甲", "乙"], "targets": ["甲", "乙"], "lengths": [10.0]*15,
        "before": baseline.copy(), "intermediate": baseline.copy(), "after": after,
        "composition": {"目标": 1, "来源未决": 2},
        "transitions": [["目标", "目标", 1], ["来源未决", "来源未决", 2]],
        "qc_reasons": {"质量": 1, "未归属": 1}, "classes": {}, "switches": {},
        "lengths_hist": {"140": 3}, "quality": [[140, 20, 3]],
        "designs": {"甲": {"exact": 1, "compatible": 1, "off": 0},
                    "乙": {"exact": 0, "compatible": 0, "off": 0}},
        "edit": {"0": 1}, "normalized": {"0": 1}, "edit_n": 1,
        "positions": [dict(resolved=1, other=0, missing=0, unknown=2, repeat=None) for _ in range(15)],
        "links": [], "losses": {}, "gap_lengths": {}, "gaps": [], "pairs": [], "examples": [],
        "confidence": {}, "confidence_n": 0,
        "junctions": [dict(eligible=1, definite=0, possible=0) for _ in range(14)],
        "kinds": {}, "density": {}, "offsets": {}, "width": {},
        "partial_reads": 0, "partial_intervals": 0,
    }


def test_denominators_and_missing():
    s = sample()
    report.validate(s)
    tables = report.build_tables([s], 2)
    assert ("样本一", "来源未决", 1, 2, 50) in tables["保留读段指标"][1]
    change = tables["阶段变化"][1][0]
    assert change[:5] == ("样本一", "旧版报告", "严格设计匹配", 1, 1)
    assert tables["目标检出"][1][:2] == [("样本一", 1, 2, 1, 50), ("样本一", 2, 2, 0, 0)]
    assert tables["目标均匀性"][1][0][2:] == pytest.approx((1, .5, 9))
    assert report.uniform([0]*10 + [1])[-1] is None
    assert report.uniform([]) == (None, None, None)
    assert report.pct(0, 4) == 0
    assert report.pct(0, 0) is None
    assert ("样本一", 1, "重复位置", None, None) in tables["设计位置"][1]


def test_event_units_confidence_denominators_and_example_numbers():
    samples = [sample("甲"), sample("乙")]
    for s in samples:
        s["after"].update(events=6, located=5)
        s["kinds"] = {"仅接点": 3, "仅片段内部": 1, "两者皆可能": 1, "证据不足": 1}
        s["confidence_n"] = 3
        s["confidence"] = {
            "cross": [1, 1] + [0]*8,
            "path": [1] + [0]*9,
            "cover": [0]*10,
        }
        s["examples"] = [
            {"id": str(i), "category": "示例", "labels": [None]*15, "margins": [None]*15}
            for i in range(2)
        ]
        report.validate(s)
    tables = report.build_tables(samples, 1)
    scores = tables["条件评分"][1]
    assert scores[0][-2:] == (2, 50)
    assert scores[10][-2:] == (1, 100)
    assert scores[20][-2:] == (0, None)
    headers, rows = tables["示例索引"]
    assert headers[1] == "示例序号"
    assert [row[:3] for row in rows[::15]] == [
        ("甲", 1, "0"), ("甲", 2, "1"), ("乙", 1, "0"), ("乙", 2, "1"),
    ]


@pytest.mark.parametrize("key,value", [
    ("positions", []), ("junctions", []), ("manifest_sha256", "z"*64),
    ("targets", ["丙"]), ("n", True), ("transitions", []), ("composition", {}),
    ("confidence", {"cross": [1]*10}), ("partial_reads", 1),
])
def test_invalid_summary(key, value):
    s = sample()
    s[key] = value
    with pytest.raises(ValueError):
        report.validate(s)


def test_cohort_order_identity_and_manifest(tmp_path):
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    def save(path, s):
        path.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    save(paths[0], sample("乙"))
    save(paths[1], sample("甲"))
    samples, hashes = report.load_samples(paths)
    assert [s["name"] for s in samples] == ["乙", "甲"]
    assert len(set(hashes)) == 2
    with pytest.raises(ValueError, match="唯一"):
        report.load_samples(paths[:1]*2)
    save(paths[1], dict(sample("甲"), manifest_sha256="b"*64))
    with pytest.raises(ValueError, match="清单"):
        report.load_samples(paths)


def test_sample_forwarding(monkeypatch):
    seen = []
    fake = SimpleNamespace(main=lambda argv: seen.extend(argv) or 7)
    monkeypatch.setitem(sys.modules, "recomb_eval.report_data", fake)
    assert report.main(["sample", "--help"]) == 7
    assert seen == ["--help"]


def test_safe_offline_html(tmp_path):
    s = sample('<script>alert("x")</script>')
    tables = report.build_tables([s], 1)
    figures = tmp_path / "Figures"
    figures.mkdir()
    (figures / "01.svg").write_bytes(b"<svg/>")
    report.write_html([s], tables, [{"id": "01", "title": "<title>", "caption": "&"}], tmp_path, 1)
    text = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert s["name"] not in text and "&lt;script&gt;" in text
    assert "data:image/svg+xml;base64," in text
    assert "https://" not in text


def test_spreadsheet_export(tmp_path):
    pytest.importorskip("xlsxwriter")
    name = '=HYPERLINK("sample")'
    report.write_tables({"测试": (("样本", "计数", "缺失"), [(name, 4, None)])}, tmp_path)
    path = tmp_path / "Tables" / "测试.csv"
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as f:
        assert list(csv.reader(f))[1] == ["'" + name, "4", "—"]
    with ZipFile(tmp_path / "summary.xlsx") as book:
        xml = book.read("xl/worksheets/sheet1.xml")
        assert b"<f>" not in xml
        assert b"<v>4</v>" in xml
        assert b"autoFilter" in xml and b"frozen" in xml
