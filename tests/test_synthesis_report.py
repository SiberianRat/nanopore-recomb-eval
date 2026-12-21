import csv
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from recomb_eval import synthesis_report as report


def evidence():
    qc = dict(route="standard", reason="", global_poor=False, quality_alert=True,
              strand="-", lo=1, hi=5)
    obs = ("r", 7, qc, 1, "a")
    raw = dict(id="r", length=7, member_ids=["r"], cluster_size=1, is_consensus=False,
               strand="-", core_span=[1, 5], fused_state="N", donors=["a"], events=[],
               truncation_5p=False, truncation_3p=False, deletions=[])
    final = dict(id="r", joint=dict(id="r", source="single", call="ambiguous",
                                    status="ok", selected_point=None, parents=[]))
    return obs, raw, final


def classify(obs, raw, final):
    return report.classify(obs, raw, final, {"a": 4, "b": 4}, {"a"})[1]


def test_exact_full_panel_both_orientations():
    cores = [("a", b"AAGC")]
    assert report.exact_hit(b"TGCTTA", b"TAAGCA", cores) == (1, "a")
    assert report.exact_hit(b"AAAAA", b"TTTTT", [("a", b"AAAA")]) == (2, None)
    assert report.exact_hit(b"AAGC", b"GCTT", cores + [("b", b"GCTT")]) == (2, None)


def test_target_gate_and_length_proxy():
    obs, raw, final = evidence()
    flags = classify(obs, raw, final)
    assert flags["C"] == flags["T"] == flags["eligible"] == 1
    flags = classify((*obs[:3], 1, "b"), raw, final)
    assert flags["off"] == flags["other"] == flags["T"] == 1
    assert flags["C"] == 0
    obs[2]["strand"] = "+"
    assert not classify((*obs[:3], 0, None), raw, final)["T"]


@pytest.mark.parametrize("route,poor", [("excluded", False), ("standard", True), ("excluded", True)])
def test_qc(route, poor):
    obs, raw, final = evidence()
    obs[2].update(route=route, global_poor=poor)
    raw["deletions"] = [{"kind": "intra_deletion"}]
    flags = classify(obs, raw, final)
    assert flags["U"] == flags["failed"] == flags["exact"] == 1
    assert sum(flags[k] for k in ("eligible", "L", "C", "T", "ret_uncertain")) == 0


def test_overlap_and_unresolved_path():
    obs, raw, final = evidence()
    raw.update(fused_state="D", donors=["a", "a", "b"], truncation_5p=True,
               deletions=[{"kind": k} for k in ("recomb_skip", "intra_deletion", "truncation_3p")])
    final["joint"].update(source="cross", call="internal", selected_point=0)
    f = classify(obs, raw, final)
    assert all(f[k] == 1 for k in ("X", "unpaired", "selected", "LX", "L", "END", "anyloss"))
    assert (f["end5"], f["end3"]) == (0, 1)
    assert f["pair"] == f["U"] == f["complex"] == 0
    final["joint"].update(source="uncertain", selected_point=None)
    f = classify(obs, raw, final)
    assert f["L"] == f["LU"] == f["U"] == f["complex"] == 1
    assert not f["X"]
    raw.update(deletions=[], donors=["a"])
    f = classify(obs, raw, final)
    assert f["END"] == f["L"] == 0


def test_projected_lengths_are_audit_only():
    obs, raw, final = evidence()
    raw.update(truncation_5p=3, truncation_3p=2)
    row, flags, _, _ = report.classify(obs, raw, final, {"a": 4}, {"a"})
    audit = dict(zip(report.EXTRA, row))
    assert (audit["truncation_5p"], audit["truncation_3p"]) == (3, 2)
    assert flags["C"] == flags["T"] == 1
    assert flags["end5"] == flags["end3"] == flags["END"] == 0
    raw["deletions"] = [{"kind": "truncation_5p"}]
    flags = classify(obs, raw, final)
    assert flags["end5"] == flags["END"] == 1
    assert flags["C"] == flags["T"] == flags["L"] == 0


def test_background_uses_full_alternate_panel(monkeypatch):
    from recomb_eval import bp_shared_background

    obs, raw, final = evidence()
    design = SimpleNamespace(constructs=[
        SimpleNamespace(construct_id="a", fragments=(b"AA", b"GC")),
        SimpleNamespace(construct_id="b", fragments=(b"CC", b"CC"))])
    alt = {"a": (b"AC", b"GT"), "b": (b"CC", b"CC")}
    monkeypatch.setattr(bp_shared_background, "condition", lambda refs, path: (alt, refs, {}))
    cores = report.background_cores(design, "background")
    monkeypatch.setattr(report, "_cores", [("a", b"AAGC"), ("b", b"CCCC")], raising=False)
    monkeypatch.setattr(report, "_bg_cores", cores, raising=False)
    monkeypatch.setattr(report, "_panel", SimpleNamespace(inspect=lambda _: obs[2].copy()),
                        raising=False)
    read = SimpleNamespace(read_id="r", sequence=b"TACTGTA")
    # Use a non-palindromic alternate core. A palindrome matches both directions.
    alt["a"] = (b"AC", b"TG")
    cores[:] = report.background_cores(design, "background")
    inspected = report.inspect(read)
    flags = classify(inspected, raw, final)
    assert flags["C_bg"] == 1 and flags["C"] == flags["exact"] == 0
    raw["deletions"] = [{"kind": "truncation_3p"}]
    assert classify(inspected, raw, final)["C_bg"] == 0
    raw["deletions"] = []
    cores.append(("b", b"ACTG"))
    assert classify(report.inspect(read), raw, final)["C_bg"] == 0


@pytest.mark.parametrize("name", ["", "  ", " example", "example\nname", "dir/name"])
def test_invalid_name(name):
    with pytest.raises(ValueError, match="sample label"):
        report.validate_name(name)


def test_id_mismatch():
    obs, raw, final = evidence()
    final["joint"]["id"] = "different"
    with pytest.raises(ValueError, match="ID mismatch"):
        classify(obs, raw, final)


@pytest.mark.parametrize("bg,display", [(None, "—"), (0, "0"), (1, "1")])
def test_render_escape_and_partition(tmp_path, bg, display):
    flags = classify(*evidence())
    flags["C_bg"] = bg
    target = "private-design-id"
    sample = dict(schema=report.SCHEMA, counts=flags, designs={target: dict(exact=1, eligible=1,
                  C=1, T=1)}, targets=[target], name="<example>", batch="generic", note="<script>",
                  min_dels=5, trunc=6, manifest_sha256="example")
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(sample), encoding="utf-8")
    out = tmp_path / "rendered"
    report.render(SimpleNamespace(samples=[path], out=out, example="<example>"))
    page = (out / "report.html").read_text(encoding="utf-8")
    assert page.count("<section>") == 6
    assert target not in page
    assert f">{report.portion(bg, 1)}</td>" in page
    assert "&lt;script&gt;" in page and "<script>" not in page
    assert "&lt;example&gt;" in page
    assert (out / "counts.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    with (out / "counts.csv").open(encoding="utf-8-sig", newline="") as handle:
        counts = next(csv.DictReader(handle))
    assert counts["C_bg"] == display
    assert counts["C_bg占全部"] == ("—" if bg is None else report.rate(bg, 1))
    sample["counts"] = Counter(flags)
    sample["counts"]["U"] += 1
    with pytest.raises(ValueError, match="partition"):
        report.validate(sample)


def test_render_shared_notes_and_csv_labels(tmp_path):
    target = "-design"
    note = "\t+共享范围 <范围>"
    names = ["@first", "=second"]
    batches = [" -batch", "ordinary batch"]
    paths = []
    for i, name in enumerate(names):
        flags = classify(*evidence())
        flags["C_bg"] = None
        s = dict(schema=report.SCHEMA, counts=flags, designs={target: dict(exact=1, eligible=1,
                 C=1, T=1)}, targets=[target], name=name, batch=batches[i], note=note,
                 min_dels=5, trunc=6, manifest_sha256="example")
        path = tmp_path / f"sample-{i}.json"
        path.write_text(json.dumps(s), encoding="utf-8")
        paths.append(path)
    out = tmp_path / "report"
    report.render(SimpleNamespace(samples=paths, out=out, example=None))
    page = (out / "report.html").read_text(encoding="utf-8")
    assert page.count("<section>") == 6
    assert page.count("共享范围 &lt;范围&gt;") == 1
    assert "<范围>" not in page
    assert page.count(">[1]</td>") == 2
    assert '<tr class="batch-start">' in page
    assert "2 个样品" in page and "参考面板含 1 个设计" in page
    with (out / "counts.csv").open(encoding="utf-8-sig", newline="") as handle:
        first, second = csv.DictReader(handle)
    assert (first["批次"], first["样本"], first["备注"]) == ("' -batch", "'@first", "'" + note)
    assert (second["批次"], second["样本"]) == ("ordinary batch", "'=second")
    with (out / "designs.csv").open(encoding="utf-8-sig", newline="") as handle:
        first, second = csv.DictReader(handle)
    assert (first["批次"], first["样本"], first["构建体"]) == ("' -batch", "'@first", "'-design")
    assert second["批次"] == "ordinary batch"


def test_takeaways_use_fractions_and_escape_sample_labels():
    samples = []
    for name, total, failed, uncertain, complex_count in [
        ("large", 100, 30, 20, 18), ("<high-U>", 10, 6, 2, 0), ("<multi>", 8, 0, 4, 4),
    ]:
        c = dict.fromkeys(report.METRICS, 0)
        c.update(all=total, failed=failed, eligible=total - failed, ret_uncertain=uncertain,
                 U=failed + uncertain, complex=complex_count, C_bg=None)
        samples.append(dict(name=name, batch="batch", targets=[], designs={}, counts=c,
                            note="", min_dels=5, trunc=6))
    page = report.report(samples, "large")
    assert "&lt;high-U&gt; 的来源未决比例最高（80.00%）" in page
    assert "6 条质控失败，2 条通过质控后" in page
    assert "&lt;multi&gt; 的未决多供体占比最高" in page
    assert "另有 50.00%（4）" in page


def test_abort_cleans_stage(tmp_path):
    with pytest.raises(ValueError):
        with report.new_directory(tmp_path / "sample") as stage:
            (stage / "partial").touch()
            raise ValueError("incomplete streams")
    assert list(tmp_path.iterdir()) == []
