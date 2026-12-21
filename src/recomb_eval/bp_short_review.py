"""Post-sequencing review of uncertain singleton calls."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import islice
import json
from math import isfinite
from pathlib import Path

import edlib

from . import synthesis_report as sr
from .bp_pipeline_v3 import ADAPTIVE_V05, self_calibrate_profile
from .error_profile import error_profile_sha256
from .io_preprocess import iter_fastq, revcomp
from .params import params_sha256


K = 11
ERROR = tuple(10 ** ((33 - q) / 10) for q in range(256))


def seed_index(refs):
    """Index exact seeds having one location across the entire panel."""
    index = {}
    for name, ref in refs.items():
        for pos in range(len(ref) - K + 1):
            word = ref[pos:pos + K]
            if all(base in b'ACGT' for base in word):
                index[word] = None if word in index else (name, pos)
    return index


def distance(query, ref):
    return edlib.align(query, ref, mode='HW', task='distance')['editDistance']


def window(lo, hi, side):
    size = min(180, hi - lo)
    if side == 'middle':
        lo += (hi - lo - size) // 2
    elif side == 'left':
        lo = hi - size
    return lo, lo + size


def support(seq, qual, refs, path, arms, minimum, check_reverse=False, *, stage1=False):
    evidence = []
    reverse_total = chosen_total = 0
    for i, ((lo, hi), name, limit) in enumerate(zip(arms, path, minimum, strict=True)):
        if hi - lo < limit:
            return None
        allow_whole = (stage1 and len(arms) == 2 and hi - lo <= 105
                       and arms[1 - i][1] - arms[1 - i][0] >= 100)
        side = 'left' if i == 0 else 'right' if i == len(path) - 1 else 'middle'
        lo, hi = window(lo, hi, side)
        mid = (lo + hi) // 2
        opposite = path[1] if i == 0 else path[i - 1]
        scores = []
        errors = []
        for a, b in ((lo, mid), (mid, hi)):
            piece = seq[a:b]
            error = sum(ERROR[q] for q in qual[a:b]) / len(piece)
            if error > .12 or any(base not in b'ACGT' for base in piece):
                return None
            ds = {donor: distance(piece, ref) for donor, ref in refs.items()}
            best = min(ds.values())
            if (best > max(2, .14 * len(piece)) or ds[name] > best + 1
                    or ds[opposite] - ds[name] < (0 if allow_whole else 2)):
                return None
            if check_reverse:
                reverse_piece = revcomp(piece)
                reverse_total += min(distance(reverse_piece, ref) for ref in refs.values())
            scores.append(ds)
            errors.append(error)
        sums = {d: scores[0][d] + scores[1][d] for d in refs}
        margin = min(v for d, v in sums.items() if d != name) - sums[name]
        split = [ds[opposite] - ds[name] for ds in scores]
        arm = dict(donor=name, window=[lo, hi], half_ed=scores,
                   mean_errors=errors, margin=margin)
        if margin < 3 or min(split) < 2 or sum(split) < 8:
            if not allow_whole or sum(split) < 5:
                return None
            piece = seq[lo:hi]
            whole = {d: distance(piece, ref) for d, ref in refs.items()}
            if (whole[name] > max(2, .105 * len(piece))
                    or whole[opposite] - whole[name] < 6
                    or min(v for d, v in whole.items() if d != name) - whole[name] < 3):
                return None
            words = (piece[p:p + K] for p in range(len(piece) - K + 1))
            if not any(w in refs[name] and w not in refs[opposite] for w in words):
                return None
            arm.update(route='whole_arm', whole_ed=whole)
        chosen_total += sums[name]
        evidence.append(arm)
    result = dict(arms=evidence)
    if check_reverse:
        result['reverse_margin'] = reverse_total - chosen_total
        if result['reverse_margin'] < 10:
            return None
    return result


def valid_span(span, length):
    return (isinstance(span, (tuple, list)) and len(span) == 2
            and all(type(x) is int for x in span) and 0 <= span[0] < span[1] <= length)


def event_bounds(event, lo, hi):
    ranges = event.get('ranges')
    point = event.get('point')
    if type(point) is not int or not lo <= point < hi or not ranges:
        return None
    previous = lo - 1
    for pair in ranges:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(type(x) is not int for x in pair)
                or not previous < pair[0] <= pair[1] < hi):
            return None
        previous = pair[1]
    if not any(a <= point <= b for a, b in ranges):
        return None
    return ranges[0][0], previous


def native_ok(event, refs):
    gap = event.get('gap')
    if type(gap) not in (int, float) or not isfinite(gap):
        return False
    direction = 1 if event['kind'] == 'skip' else -1
    if direction * gap < 15:
        return False
    native = event.get('native')
    if not isinstance(native, (list, tuple)) or len(native) != 2:
        return False
    for pos, key in zip(native, ('left', 'right')):
        if type(pos) is not int or not 0 <= pos <= len(refs[event[key]]):
            return False
    return direction * (native[1] - native[0]) >= 15


def raw_candidate(raw, seq, qual, refs, stage, excluded):
    path = [b.get('donor') for b in raw['blocks']]
    events = raw['events']
    kinds = tuple(e.get('kind') for e in events)
    if any(d not in refs for d in path) or len(path) != len(events) + 1:
        return None
    if len(path) == 2 and path[0] != path[1] and kinds == ('skip',):
        step, label = 1, 'skip_candidate'
    elif len(path) == 3 and path[0] == path[2] != path[1] and kinds == ('ordered', 'ordered'):
        step, label = 2, 'aba'
    elif len(path) == 2 and path[0] != path[1] and kinds == ('return',):
        step, label = 3, 'return_candidate'
    else:
        return None
    if step > stage or (excluded and step != 3):
        return None
    lo, hi = raw['core_span']
    start = lo
    arms, ranges = [], []
    for i, event in enumerate(events):
        if (event.get('status') != 'ok' or event.get('left') != path[i]
                or event.get('right') != path[i + 1]):
            return None
        bounds = event_bounds(event, lo, hi)
        if bounds is None or (step != 2 and not native_ok(event, refs)):
            return None
        arms.append((start, bounds[0] - 1))
        start = bounds[1] + 1
        ranges.append(dict(event=i, ranges=event['ranges']))
    arms.append((start, hi))
    if excluded:
        corrected = hi - lo - abs(events[0]['gap'])
        if (len(seq) > 1.9 * max(map(len, refs.values()))
                or not any(abs(corrected - len(refs[d])) <= .12 * len(refs[d]) for d in path)):
            return None
    metrics = support(seq, qual, refs, path, arms, [100 if excluded else 28] * len(path),
                      excluded, stage1=(step == 1))
    if metrics is not None:
        metrics['native_gaps'] = [e.get('gap') for e in events]
        return step, label, path, ranges, metrics
    return None


def seed_bracket(seq, span, short_ref, long_ref, origin, diagonal, short_hits, b):
    """Return inclusive cut coordinates. The bases shared by cuts [x, y] are seq[x:y]."""
    a = short_hits[-1] + K
    if not -10 <= b - a <= 20:
        return None
    left, right = min(a, b), max(a, b)
    lo = max(span[0], origin, diagonal)
    hi = min(span[1], origin + len(short_ref), diagonal + len(long_ref))
    if not lo <= left <= right <= hi:
        return None

    def matches_both(p):
        return (seq[p] in b'ACGT'
                and short_ref[p - origin] == seq[p] == long_ref[p - diagonal])

    if a > b:
        # Two disjoint short-donor seeds must survive removal of the overlap.
        if not any(short_hits[0] + K <= p and p + K <= b for p in short_hits):
            return None
        if not all(matches_both(p) for p in range(b, a)):
            return None
    else:
        while left > lo and matches_both(left - 1):
            left -= 1
            if right - left > 20:
                return None
        while right < hi and matches_both(right):
            right += 1
            if right - left > 20:
                return None
    return left, right


def terminal_candidate(raw, seq, qual, refs, indices):
    ends = (raw.get('truncation_5p'), raw.get('truncation_3p'))
    if (any(type(v) is not int or not 0 <= v <= 150 for v in ends)
            or sum(v > 0 for v in ends) != 1):
        return None
    long = raw['blocks'][0].get('donor')
    if long not in refs:
        return None
    flip = ends[1] > 0
    panel, index = indices[int(flip)]
    lo, hi = raw['core_span']
    n = len(seq)
    if flip:
        seq, qual = seq[::-1], qual[::-1]
        lo, hi = n - hi, n - lo
    # A diagonal maps a panel coordinate to its read coordinate by addition.
    unique_short = defaultdict(list)
    long_hits = defaultdict(list)
    long_ref = panel[long]
    for p in range(lo, min(hi - K + 1, lo + 180)):
        word = seq[p:p + K]
        if any(base not in b'ACGT' for base in word):
            continue
        pos = long_ref.find(word, 0, 370)
        if pos >= 0 and long_ref.find(word, pos + 1) < 0:
            long_hits[p - pos].append(p)
        hit = index.get(word)
        if hit is not None and p + K <= lo + 140:
            donor, native = hit
            if donor != long and native + K <= 125 and abs(p - native - lo) <= 36:
                unique_short[donor, p - native].append(p)
    long_starts = {d: ps[0] for d, ps in long_hits.items() if ps[-1] - ps[0] >= K}
    accepted = None
    for (short, origin), unique in unique_short.items():
        ref = panel[short]
        stop = min(hi, lo + 140, origin + min(125, len(ref)))
        short_hits = []
        for p in range(max(lo, origin), stop - K + 1):
            word = seq[p:p + K]
            if word == ref[p - origin:p - origin + K] and all(base in b'ACGT' for base in word):
                short_hits.append(p)
        # At least one of the two nonoverlapping hits must be panel unique.
        if max(unique[-1] - short_hits[0], short_hits[-1] - unique[0]) < K:
            continue
        for diagonal, first_long in long_starts.items():
            gap = origin - diagonal
            if not 15 <= gap <= 180:
                continue
            bracket = seed_bracket(seq, (lo, hi), panel[short], panel[long],
                                   origin, diagonal, short_hits, first_long)
            if bracket is None:
                continue
            a, b = bracket
            path = [short, long]
            arms = [(max(lo, origin), a - 1), (b + 1, hi)]
            metrics = support(seq, qual, panel, path, arms, [28, 100], stage1=True)
            if metrics is None:
                continue
            if accepted is not None:
                return None
            interval = [a, b]
            if flip:
                path.reverse()
                interval = [n - b, n - a]
                metrics['arms'].reverse()
                for arm in metrics['arms']:
                    x, y = arm['window']
                    arm['window'] = [n - y, n - x]
                    arm['half_ed'].reverse()
                    arm['mean_errors'].reverse()
            metrics.update(candidate_gap=gap, range_origin='seed_bracket')
            accepted = (1, 'skip_candidate', path, [dict(event=0, ranges=[interval])], metrics)
    return accepted


def review(read, raw, prior, qc, refs, indices, stage):
    excluded = qc['route'] == 'excluded'
    poor = qc['global_poor']
    if prior['failed'] != int(excluded or poor):
        raise ValueError(f'baseline QC mismatch for {read.read_id}')
    out = dict(prior, baseline_source=prior['source'], rescue_stage=0,
               effective_failed=int(prior['failed']), effective_structure=prior.get('structure'),
               qc_reason=qc['reason'], qc_reinstated=False, review_reason='baseline_preserved')
    if prior['source'] != 'uncertain':
        return out
    strand = raw.get('strand')
    if poor or (excluded and (qc['reason'] != 'repeated_panel_structure' or stage < 3)):
        out['review_reason'] = 'qc_ineligible'
        return out
    if (strand not in ('+', '-') or not valid_span(raw.get('core_span'), len(read.sequence))
            or (not excluded and strand != qc.get('strand'))):
        out['review_reason'] = 'orientation_or_span'
        return out
    seq, qual = read.sequence, read.quality
    if strand == '-':
        seq, qual = revcomp(seq), qual[::-1]
    if not excluded and raw['events'] == [] and len(raw['blocks']) == 1:
        candidate = terminal_candidate(raw, seq, qual, refs, indices)
    else:
        candidate = raw_candidate(raw, seq, qual, refs, stage, excluded)
    if candidate is None:
        out['review_reason'] = 'no_supported_candidate'
    else:
        step, label, path, ranges, metrics = candidate
        out.update(source='cross', rescue_stage=step, review_structure=label, path=path,
                   review_reason=label, review_metrics=metrics, qc_reinstated=excluded,
                   effective_failed=int(prior['failed'] and not excluded),
                   candidate_read_ranges=ranges, position='partial' if ranges else 'unknown')
        if excluded or not raw['events']:
            out['effective_structure'] = label
    return out


def initialize(manifest, profile, refs, stage):
    global STATE
    sr.setup(manifest, profile, None)
    reverse = {name: ref[::-1] for name, ref in refs.items()}
    STATE = refs, [(panel, seed_index(panel)) for panel in (refs, reverse)], stage


def process(batch):
    return [review(read, raw, prior, sr.inspect(read)[2], *STATE) for read, raw, prior in batch]


def rows(fastq, calls, prior):
    seen = set()
    for read, rline, pline in zip(iter_fastq(fastq), calls, prior, strict=True):
        raw, old = json.loads(rline), json.loads(pline)
        if (raw['id'] != read.read_id or old['id'] != read.read_id or read.read_id in seen
                or raw['length'] != len(read.sequence) or len(read.quality) != len(read.sequence)
                or raw.get('is_consensus') is not False or raw.get('member_ids') != [read.read_id]
                or raw['cluster_size'] != 1 or old['source'] not in ('single', 'cross', 'uncertain')):
            raise ValueError(f'inconsistent input for {read.read_id}')
        seen.add(read.read_id)
        yield read, raw, old


def ordered(pool, stream, workers):
    pending = deque()
    for batch in iter(lambda: list(islice(stream, 32)), []):
        pending.append(pool.submit(process, batch))
        if len(pending) >= 2 * workers:
            yield from pending.popleft().result()
    while pending:
        yield from pending.popleft().result()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('fastq', 'calls', 'prior', 'manifest', 'summary', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--error-profile', type=Path, default=None)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--stage', type=int, choices=(1, 2, 3), default=3)
    a = parser.parse_args(argv)
    if a.workers < 1:
        parser.error('--workers must be positive')
    summary = json.loads(a.summary.read_text(encoding='utf-8'))
    cfg_hash = params_sha256(ADAPTIVE_V05)
    if summary.get('params_sha256') != cfg_hash:
        raise ValueError('parameter hash mismatch')
    if summary.get('clustering', {}).get('enabled') is not False:
        raise ValueError('expected a nonclustered summary (clustering.enabled=false)')
    design = sr.load_design(a.manifest)
    refs = {c.construct_id: c.full_seq for c in design.constructs}
    if a.error_profile is not None:
        from .error_profile import load_error_profile, as_v3

        profile = as_v3(load_error_profile(a.error_profile))
    else:
        profile, _, _ = self_calibrate_profile(iter_fastq(a.fastq), design, ADAPTIVE_V05)
    digest = error_profile_sha256(profile)
    if digest != summary['profile_sha256']:
        raise ValueError('profile hash mismatch')
    counts = dict.fromkeys(('all', 'old_X', 'X', 'old_U', 'U', 'step1', 'step2', 'step3',
                            'old_failed', 'reinstated'), 0)
    qc, reasons = Counter(), Counter()
    with sr.new_directory(a.out) as staging:
        with (gzip.open(a.calls, 'rt', encoding='utf-8') as calls,
              gzip.open(a.prior, 'rt', encoding='utf-8') as prior,
              gzip.open(staging / 'reads.jsonl.gz', 'wt', encoding='utf-8') as output,
              ProcessPoolExecutor(a.workers, initializer=initialize,
                                  initargs=(a.manifest, profile, refs, a.stage)) as pool):
            for row in ordered(pool, rows(a.fastq, calls, prior), a.workers):
                output.write(json.dumps(row, separators=(',', ':')) + '\n')
                counts['all'] += 1
                for prefix, source in (('old_', row['baseline_source']), ('', row['source'])):
                    if source in ('uncertain', 'cross'):
                        counts[prefix + ('U' if source == 'uncertain' else 'X')] += 1
                counts['old_failed'] += row['failed']
                counts['reinstated'] += row['qc_reinstated']
                if row['rescue_stage']:
                    counts[f"step{row['rescue_stage']}"] += 1
                if row['source'] == 'uncertain':
                    qc[row['qc_reason']] += 1
                    reasons[row['review_reason']] += 1
        if counts['all'] != summary['n_reads']:
            raise ValueError('read count mismatch')
        counts.update(profile_sha256=digest, params_sha256=cfg_hash, stage=a.stage, remaining_U_by_qc=qc,
                      remaining_U_by_reason=reasons)
        (staging / 'sample.json').write_text(json.dumps(counts, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
