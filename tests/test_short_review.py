import json
import random
from types import SimpleNamespace

import pytest

pytest.importorskip('edlib')
from recomb_eval import bp_short_review as bp


def panel():
    rng = random.Random(907)
    return {d: bytes(rng.choices(b'ACGT', k=360)) for d in 'ABC'}


def call(refs, path, cuts, kinds, gaps, seq, *, stage=3, strand='+', route='standard',
         poor=False, reason='ok', ends=(0, 0), source='uncertain', qc_strand=None):
    events = [dict(kind=k, status='ok', point=p, ranges=[[p - 3, p - 2], [p, p + 1]],
                   left=path[i], right=path[i + 1], native=[p, p + g], gap=g)
              for i, (p, k, g) in enumerate(zip(cuts, kinds, gaps, strict=True))]
    raw = dict(blocks=[dict(donor=d) for d in path], events=events, core_span=[0, len(seq)],
               strand=strand, truncation_5p=ends[0], truncation_3p=ends[1])
    old = dict(source=source, path=[], stage=7, failed=int(route == 'excluded' or poor),
               structure='baseline', L=1, END=0, C=0)
    read = SimpleNamespace(read_id='test', sequence=seq if strand == '+' else bp.revcomp(seq),
                           quality=b'I' * len(seq))
    qc = dict(route=route, global_poor=poor, reason=reason, strand=qc_strand or strand)
    panels = [refs, {d: s[::-1] for d, s in refs.items()}]
    return bp.review(read, raw, old, qc, refs, [(p, bp.seed_index(p)) for p in panels], stage)


@pytest.mark.parametrize('strand', ['+', '-'])
def test_short_skip_disjoint_ranges(strand):
    refs = panel()
    seq = refs['A'][:48] + refs['B'][78:]
    row = call(refs, 'AB', [48], ['skip'], [30], seq, stage=1, strand=strand)
    assert (row['rescue_stage'], row['position'], row['stage']) == (1, 'partial', 7)
    assert row['effective_structure'] == row['structure'] == 'baseline'
    assert row['candidate_read_ranges'] == [dict(event=0, ranges=[[45, 46], [48, 49]])]
    for kwargs in [dict(poor=True), dict(source='single'), dict(qc_strand='-')]:
        row = call(refs, 'AB', [48], ['skip'], [30], seq, **kwargs)
        assert row['rescue_stage'] == 0
    refs['C'] = refs['A']
    assert not call(refs, 'AB', [48], ['skip'], [30], seq)['rescue_stage']


@pytest.mark.parametrize('strand', ['+', '-'])
def test_whole_short_arm_only_for_skip(strand):
    refs = panel()
    # The trimmed arm is [0,64). Its first 32 bases match both donors.
    refs['B'] = refs['A'][:32] + refs['B'][32:]
    prefix = refs['A'][:68]
    seq = prefix + refs['B'][98:]
    args = refs, 'AB', [68], ['skip'], [30]
    row = call(*args, seq, stage=1, strand=strand)
    assert row['rescue_stage'] == 1
    arm = row['review_metrics']['arms'][0]
    assert arm['route'] == 'whole_arm' and arm['half_ed'][0]['B'] == 0
    assert arm['whole_ed']['B'] - arm['whole_ed']['A'] >= 6
    assert not call(*args, seq[:165])['rescue_stage']
    assert not call(refs, 'AB', [68], ['return'], [-30], prefix + refs['B'][38:])['rescue_stage']
    aba = prefix + refs['B'][68:200] + refs['A'][200:]
    assert not call(refs, 'ABA', [68, 200], ['ordered'] * 2, [0, 0], aba)['rescue_stage']
    refs['C'] = refs['A']
    assert not call(*args, seq)['rescue_stage']


def test_aba_requires_both_outer_arms():
    refs = panel()
    prefix = refs['A'][:75] + refs['B'][75:161]
    args = refs, 'ABA', [75, 161], ['ordered'] * 2, [0, 0]
    seq = prefix + refs['A'][161:]
    assert not call(*args, seq, stage=1)['rescue_stage']
    assert call(*args, seq, stage=2)['review_structure'] == 'aba'
    assert not call(*args, prefix + refs['C'][161:])['rescue_stage']


def test_excluded_return():
    refs = panel()
    args = refs, 'AB', [180], ['return'], [-40]
    seq = refs['A'][:180] + refs['B'][140:]
    repeat = dict(route='excluded', reason='repeated_panel_structure', qc_strand='-')
    row = call(*args, seq, **repeat)
    assert row['qc_reinstated'] and (row['failed'], row['C'], row['L'], row['END']) == (1, 0, 1, 0)
    assert (row['effective_failed'], row['effective_structure'], row['structure']) == (
        0, 'return_candidate', 'baseline')
    for kwargs in [dict(stage=2), dict(poor=True), dict(reason='other')]:
        rejected = call(*args, seq, **(repeat | kwargs))
        assert (rejected['rescue_stage'], rejected['effective_failed']) == (0, 1)
    assert not call(*args, seq + seq, **repeat)['rescue_stage']
    assert not call(refs, 'AB', [180], ['skip'], [40], seq, **repeat)['rescue_stage']
    assert not call(refs, 'AB', [180], ['return'], [40], seq)['rescue_stage']


@pytest.mark.parametrize('right', [False, True])
def test_terminal_bracket(right):
    refs = panel()
    seq = refs['A'][:60] + refs['B'][95:]
    if right:
        refs = {d: s[::-1] for d, s in refs.items()}
        seq = seq[::-1]
    ends = (0, 60) if right else (60, 0)
    row = call(refs, 'B', [], [], [], seq, ends=ends, stage=1)
    assert row['path'] == (['B', 'A'] if right else ['A', 'B'])
    cut = len(seq) - 60 if right else 60
    expected = [len(seq) - 60, len(seq) - 59] if right else [59, 60]
    assert row['candidate_read_ranges'] == [dict(event=0, ranges=[expected])]
    lo, hi = expected
    assert lo <= cut <= hi and hi - lo == 1
    first, last = row['review_metrics']['arms']
    assert first['window'][1] <= lo and last['window'][0] >= hi
    assert row['structure'] == 'baseline' and row['effective_structure'] == 'skip_candidate'
    assert row['review_metrics']['candidate_gap'] == 35
    assert not call(refs, 'B', [], [], [], seq, ends=(60, 1))['rescue_stage']
    assert not call(refs, 'B', [], [], [], refs['B'], ends=ends)['rescue_stage']


def test_terminal_shared_seeds():
    refs = panel()
    short, long = refs['A'], refs['B']
    # C shares every short-arm 11mer except the one starting at 24.
    # It also shares the long-donor seeds around the cut.
    refs['C'] = (b'N' * 11).join((short[:34], short[25:60], long[90:220]))
    seq = short[:60] + long[95:]
    row = call(refs, 'B', [], [], [], seq, ends=(60, 0), stage=1)
    assert row['path'] == ['A', 'B']
    assert row['review_metrics']['candidate_gap'] == 35
    refs['C'] += b'N' * 11 + short[24:35]
    assert not call(refs, 'B', [], [], [], seq, ends=(60, 0), stage=1)['rescue_stage']


@pytest.mark.parametrize('kind,sign', [('skip', 1), ('return', -1)])
def test_normalized_gap(kind, sign):
    refs = panel()
    event = dict(kind=kind, left='A', right='B', gap=30 * sign)
    assert bp.native_ok(dict(event, native=[100, 100 + 23 * sign]), refs)
    for native in (None, [100, 100 + 14 * sign], [100, 100 - 23 * sign], [-1, 100]):
        assert not bp.native_ok(dict(event, native=native), refs)


def test_separated_seeds_extend_bracket_in_both_directions():
    seq = b'A' * 100
    long = b'C' * 38 + b'A' * 9 + b'C' * 53
    # Short seeds end at 40. The first long seed starts at 45.
    # Its diagonal maps read 45 to reference 40.
    assert bp.seed_bracket(seq, (0, 100), seq, long, 0, 5, [2, 29], 45) == (40, 52)
    long = b'C' * 33 + b'A' * 14 + b'C' * 53
    assert bp.seed_bracket(seq, (0, 100), seq, long, 0, 5, [2, 29], 45) == (38, 52)
    assert bp.seed_bracket(seq, (0, 100), seq, seq, 0, 5, [2, 29], 45) is None


def test_overlap_needs_two_disjoint_short_seeds_before_long_seed():
    seq = b'A' * 100
    args = seq, (0, 100), seq, seq, 0, 0
    assert bp.seed_bracket(*args, [0, 11], 21) is None
    assert bp.seed_bracket(*args, [0, 11, 12], 22) == (22, 23)


def test_rows_requires_singleton_provenance(monkeypatch):
    read = SimpleNamespace(read_id='r', sequence=b'A', quality=b'I')
    monkeypatch.setattr(bp, 'iter_fastq', lambda _: iter([read]))
    raw = dict(id='r', length=1, cluster_size=1, is_consensus=False, member_ids=['r'])
    previous = [json.dumps(dict(id='r', source='uncertain'))]
    assert len(list(bp.rows(None, [json.dumps(raw)], previous))) == 1
    for changes in (dict(is_consensus=True), dict(member_ids=[]), dict(member_ids=['other'])):
        with pytest.raises(ValueError, match='inconsistent input'):
            list(bp.rows(None, [json.dumps(raw | changes)], previous))
