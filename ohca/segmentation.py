"""BECA-S1 segmentation: raw device exports and annotations -> dataset.h5 (python -m ohca segment).

Exclusions are computed per participant on absolute time across all recording files, repeated exports of
the same data are used once, an occlusion touched by a file edge or a margin is excluded (not truncated),
and exactly 60 s of lead-in is enough.

Rules (config section `segmentation`; times in seconds):

R1  Participants: everyone with a consensus annotation file and device data. No minimum number of
    occlusions.
R2  Occlusion: a consensus-annotated interval [start, end] (Unix time, closed at both ends).
R3  Clock: file-name start times and anchors are local time in `timezone`; sample i of a file is at
    file start + i / fs. All exclusions are computed per participant on absolute time, across files.
R4  Repeated exports: files are taken in start-time order; samples of a later file at times an earlier
    file already covers are dropped. They must equal the earlier samples (else the build stops).
R5  The interval (end, end + post_event_s] after every annotated occlusion is excluded, including
    occlusions that are themselves excluded. Reference point: the annotated end.
R6  An anchor (participant-reported occlusion) with no annotated occlusion within anchor_match_s
    (gap between the intervals) excludes [anchor start - anchor_exclude_s, anchor end + anchor_exclude_s].
R7  Records: contiguous runs of included samples within one file. A run ends at each analysed
    occlusion (the sample after it lies in the R5 margin), so a record starts event-free and ends at an
    occlusion or contains none. Event-free runs of min_record_s or less are dropped.
R8  An occlusion is analysed when (a) it lasts at least min_event_s, (b) all its samples are in one
    file and none lies in an R5/R6 exclusion, and (c) at least min_lead_in_s of contiguous included
    event-free signal lies directly before it in the same file.
R9  Each occlusion that is not analysed is counted under the first reason that applies:
    no signal, shorter than min_event_s, clipped (by an R6 margin, an R5 margin, or a file edge, in
    that order), lead-in shorter than min_lead_in_s. The signal before an excluded occlusion stays in
    as event-free signal; the R5 margin after it applies.

Samples of excluded occlusions are never used.
"""
from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

FS = 32.0
REASONS = ('no_signal', 'short', 'clipped_anchor_margin', 'clipped_occlusion_margin', 'clipped_file_edge', 'lead_in', 'analysed')


@dataclass(frozen=True)
class Spec:
    post_event_s: float = 900.0
    min_event_s: float = 10.0
    min_lead_in_s: float = 60.0
    anchor_match_s: float = 300.0
    anchor_exclude_s: float = 900.0
    min_record_s: float = 60.0


@dataclass
class FileData:
    t0: float              # Unix time of sample 0
    x: np.ndarray          # [n, 7] float32: ppg gain, led power, ambient, ppg, acc x, y, z
    name: str = ''

    @property
    def n(self) -> int:
        return len(self.x)


@dataclass
class Record:
    t0: float
    x: np.ndarray
    ann: np.ndarray        # int8, 1 during the (analysed) occlusion

    @property
    def time(self) -> np.ndarray:
        return self.t0 + np.arange(len(self.x)) / FS


# ---- raw files ------------------------------------------------------------------------------

def _read_table(path: Path, header_rows: int) -> np.ndarray:
    return pd.read_csv(path, sep='\t', header=None, skiprows=header_rows, dtype=np.int64, engine='c').values


def read_ppg(path: Path) -> np.ndarray:
    """Per row (1 s): quality, 4 ADC gains, 4 LED powers (8 samples each), ambient, 32 PPG samples."""
    raw = _read_table(path, 9)
    if raw.size == 0:
        return np.empty((0, 4))
    return np.stack([np.repeat(raw[:, 1:5].ravel(), 8), np.repeat(raw[:, 5:9].ravel(), 8),
                     np.repeat(raw[:, 9], 32), raw[:, 10:].ravel()], axis=-1)


def read_acc(path: Path) -> np.ndarray:
    """Per row (1 s): quality, then 32 interleaved x, y, z samples (counts, 512 per g)."""
    raw = _read_table(path, 11)
    if raw.size == 0:
        return np.empty((0, 3))
    return np.stack([raw[:, 1::3].ravel(), raw[:, 2::3].ravel(), raw[:, 3::3].ravel()], axis=-1)


def file_start(name: str, tz: ZoneInfo) -> float:
    stamp = name.split('_')[2].split('.')[0]
    return datetime.datetime.strptime(stamp, '%Y%m%d-%H%M%S').replace(tzinfo=tz).timestamp()


def read_files(pdl_dir: Path, tz: ZoneInfo) -> List[FileData]:
    files = []
    for ppg_path in sorted(pdl_dir.glob('FT_PPG_*.txt')):
        acc_path = ppg_path.with_name(ppg_path.name.replace('FT_PPG', 'FT_ACC'))
        if not acc_path.exists():
            continue
        ppg, acc = read_ppg(ppg_path), read_acc(acc_path)
        n = min(len(ppg), len(acc))
        if n == 0:
            continue
        files.append(FileData(file_start(ppg_path.name, tz), np.column_stack([ppg[:n], acc[:n]]).astype(np.float32), ppg_path.name))
    return files


# ---- rules ----------------------------------------------------------------------------------

def deduplicate(files: Sequence[FileData]) -> Tuple[List[FileData], float]:
    """R4: every second of signal once. Returns the kept file parts and the dropped hours."""
    files = sorted(files, key=lambda f: f.t0)
    kept: List[FileData] = []
    dropped = 0
    for f in files:
        start = 0
        for k in kept:
            k_end = k.t0 + k.n / FS
            if k.t0 <= f.t0 + start / FS < k_end:
                # f overlaps k from its current start: the overlapping samples must be a copy of k's
                i0 = int(round((f.t0 + start / FS - k.t0) * FS))
                m = min(f.n - start, k.n - i0)
                if not np.array_equal(f.x[start:start + m], k.x[i0:i0 + m]):
                    raise ValueError(f'{f.name}: overlaps an earlier file with different samples')
                start += m
                dropped += m
            elif f.t0 + start / FS < k.t0 < f.t0 + f.n / FS:
                raise ValueError(f'{f.name}: an earlier-starting file begins inside it (unexpected overlap)')
        if start < f.n:
            kept.append(FileData(f.t0 + start / FS, f.x[start:], f.name))
    return kept, dropped / FS / 3600


def _sample_range(t0: float, n: int, s: float, e: float) -> Tuple[int, int]:
    """Sample indices [lo, hi) of a file part whose times lie in the closed interval [s, e]."""
    lo = int(np.clip(np.ceil((s - t0) * FS - 1e-9), 0, n))
    hi = int(np.clip(np.floor((e - t0) * FS + 1e-9) + 1, 0, n))
    return lo, max(hi, lo)


def segment_participant(files: Sequence[FileData], occlusions: Sequence[Tuple[float, float]],
                        anchors: Sequence[Tuple[float, float]], spec: Spec = Spec()) -> Tuple[List[Record], Dict]:
    """Apply R4-R9 to one participant. Returns the records (time order) and the counts."""
    parts, dup_h = deduplicate(files)
    occ = sorted((float(s), float(e)) for s, e in occlusions)
    anc = sorted((float(s), float(e)) for s, e in anchors)

    # R6 windows and R5 margins, on absolute time
    unmatched = []
    for a_s, a_e in anc:
        dist = min((max(0.0, c_s - a_e, a_s - c_e) for c_s, c_e in occ), default=np.inf)
        if dist > spec.anchor_match_s:
            unmatched.append((a_s - spec.anchor_exclude_s, a_e + spec.anchor_exclude_s))
    margins = [(e, e + spec.post_event_s) for _, e in occ]          # open at e, closed at e + post

    # per-part sample masks
    anc_mask, mar_mask, occ_mask = [], [], []
    for p in parts:
        t = p.t0 + np.arange(p.n) / FS
        am = np.zeros(p.n, bool)
        for lo_t, hi_t in unmatched:
            lo, hi = _sample_range(p.t0, p.n, lo_t, hi_t)
            am[lo:hi] = True
        mm = np.zeros(p.n, bool)
        for lo_t, hi_t in margins:
            lo, hi = _sample_range(p.t0, p.n, lo_t, hi_t)
            mm[lo:hi] |= t[lo:hi] > lo_t     # the occlusion's own end sample is not in its margin
        om = np.zeros(p.n, bool)
        for s, e in occ:
            lo, hi = _sample_range(p.t0, p.n, s, e)
            om[lo:hi] = True
        anc_mask.append(am)
        mar_mask.append(mm)
        occ_mask.append(om)

    # R8/R9 per occlusion
    reasons = []
    for s, e in occ:
        where = [(i, *_sample_range(p.t0, p.n, s, e)) for i, p in enumerate(parts)]
        where = [(i, lo, hi) for i, lo, hi in where if hi > lo]
        if not where:
            reasons.append(('no_signal', None))
            continue
        if e - s < spec.min_event_s:
            reasons.append(('short', None))
            continue
        i, lo, hi = where[0]
        p = parts[i]
        if anc_mask[i][lo:hi].any() or any(anc_mask[j][a:b].any() for j, a, b in where[1:]):
            reasons.append(('clipped_anchor_margin', None))
            continue
        if mar_mask[i][lo:hi].any() or any(mar_mask[j][a:b].any() for j, a, b in where[1:]):
            reasons.append(('clipped_occlusion_margin', None))
            continue
        # all samples of [s, e] present in one part
        whole = len(where) == 1 and p.t0 <= s + 1e-9 and e <= p.t0 + (p.n - 1) / FS + 1e-9
        if not whole:
            reasons.append(('clipped_file_edge', None))
            continue
        # lead-in: contiguous included event-free samples directly before lo
        bad = anc_mask[i][:lo] | mar_mask[i][:lo] | occ_mask[i][:lo]
        last_bad = np.flatnonzero(bad)
        lead = (lo - (last_bad[-1] + 1 if len(last_bad) else 0)) / FS
        if lead < spec.min_lead_in_s:
            reasons.append(('lead_in', None))
            continue
        reasons.append(('analysed', (i, lo, hi)))

    # R7 records
    use = [~(anc_mask[i] | mar_mask[i] | occ_mask[i]) for i in range(len(parts))]
    ann = [np.zeros(p.n, np.int8) for p in parts]
    for reason, loc in reasons:
        if reason == 'analysed':
            i, lo, hi = loc
            use[i][lo:hi] = True
            ann[i][lo:hi] = 1
    records, dropped_short_runs = [], 0
    for i, p in enumerate(parts):
        u = use[i].astype(np.int8)
        d = np.diff(np.concatenate([[0], u, [0]]))
        for lo, hi in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            a = ann[i][lo:hi]
            if a.any():
                occ_idx = np.flatnonzero(a)
                if occ_idx[-1] != hi - lo - 1 or occ_idx[0] + len(occ_idx) - 1 != occ_idx[-1]:
                    raise AssertionError('a record does not end with exactly one occlusion')
            elif (hi - lo) / FS <= spec.min_record_s:
                dropped_short_runs += hi - lo
                continue
            records.append(Record(p.t0 + lo / FS, p.x[lo:hi], a.copy()))
    records.sort(key=lambda r: r.t0)

    counts = {r: sum(1 for x, _ in reasons if x == r) for r in REASONS}
    counts.update({
        'occlusions': len(occ), 'anchors': len(anc), 'anchors_unmatched': len(unmatched),
        'records': len(records), 'records_with_occlusion': sum(int(r.ann.any()) for r in records),
        'monitored_h': sum(len(r.x) for r in records) / FS / 3600,
        'signal_h': sum(p.n for p in parts) / FS / 3600,
        'duplicate_h': dup_h,
        'dropped_short_runs_h': dropped_short_runs / FS / 3600,
    })
    return records, counts


# ---- build ----------------------------------------------------------------------------------

def _anchors(raw_dir: Path, tz: ZoneInfo) -> pd.DataFrame:
    a = pd.read_excel(raw_dir / 'Annotations' / 'soft_annotations.xlsx')
    for col in ('start', 'end'):
        a[col] = a[col].dt.tz_localize(tz.key).map(lambda x: x.timestamp())
    return a


def _consensus(raw_dir: Path, pid: str) -> List[Tuple[float, float]]:
    d = json.loads((raw_dir / 'Annotations' / 'annotations' / 'consensus' / f'{pid}.json').read_text())
    return [(x['start'], x['end']) for x in d['annotations']]


def participants(raw_dir: Path) -> List[str]:
    cons = sorted(f.stem for f in (raw_dir / 'Annotations' / 'annotations' / 'consensus').glob('*.json'))
    return [p for p in cons if (raw_dir / 'PDL' / p).is_dir()]


def check_anchor_clock(raw_dir: Path, anchors: pd.DataFrame, pids: Sequence[str], spec: Spec, min_share: float) -> float:
    """Share of consensus occlusions with an anchor within anchor_match_s; anchors on another clock
    would misplace every R6 exclusion."""
    n = hit = 0
    for pid in pids:
        rows = anchors[anchors.participantID == pid]
        a_s, a_e = rows.start.to_numpy(float), rows.end.to_numpy(float)
        for s, e in _consensus(raw_dir, pid):
            n += 1
            hit += bool(len(a_s)) and float(np.maximum(0.0, np.maximum(s - a_e, a_s - e)).min()) <= spec.anchor_match_s
    share = hit / n if n else 1.0
    if share < min_share:
        raise ValueError(f'only {hit}/{n} consensus occlusions have an anchor within {spec.anchor_match_s:g} s')
    return share


def _one(raw_dir: Path, pid: str, anchors: pd.DataFrame, spec: Spec, tz_key: str):
    tz = ZoneInfo(tz_key)
    files = read_files(raw_dir / 'PDL' / pid, tz)
    rows = anchors[anchors.participantID == pid]
    records, counts = segment_participant(files, _consensus(raw_dir, pid), list(zip(rows.start, rows.end)), spec)
    counts['files'] = len(files)
    return pid, records, counts


def build(raw_dir: Path, out_path: Path, counts_path: Path, spec: Spec, tz_key: str, min_anchored: float,
          workers: int = 8, only: Optional[Sequence[str]] = None) -> pd.DataFrame:
    import h5py
    from joblib import Parallel, delayed
    tz = ZoneInfo(tz_key)
    anchors = _anchors(raw_dir, tz)
    pids = participants(raw_dir)
    if only:
        pids = [p for p in pids if p in set(only)]
    share = check_anchor_clock(raw_dir, anchors, pids, spec, min_anchored)
    print(f'{len(pids)} participants; {share:.1%} of consensus occlusions have an anchor within {spec.anchor_match_s:g} s', flush=True)

    tmp = out_path.with_suffix('.h5.tmp')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = Parallel(n_jobs=workers, return_as='generator')(delayed(_one)(raw_dir, pid, anchors, spec, tz_key) for pid in pids)
    rows = _write_h5(tmp, results, len(pids))
    _replace(tmp, out_path)

    per = pd.DataFrame(rows)
    _write_counts(per, counts_path, spec, tz_key, share)
    return per


def _write_h5(path: Path, results, n_total: int) -> List[Dict]:
    """Layout read by data.py: /<participant>/<record:05d>/{X [n,7] float32, ANN [n] int8, time [n] float64}."""
    import h5py
    rows = []
    hf = h5py.File(path, 'w')
    try:
        for pid, records, counts in results:
            for i, r in enumerate(records):
                name = f'{pid}/{i:05d}'
                hf.create_dataset(f'{name}/X', data=r.x.astype(np.float32), compression='lzf')
                hf.create_dataset(f'{name}/ANN', data=r.ann.astype(np.int8), compression='lzf')
                hf.create_dataset(f'{name}/time', data=r.time.astype(np.float64), compression='lzf')
            rows.append({'participant': pid, **counts})
            print(f'  participant {len(rows)}/{n_total} done', flush=True)
    finally:
        hf.close()
    return rows


def _replace(src: Path, dst: Path, attempts: int = 30) -> None:
    """os.replace, retried while another process (e.g. a virus scanner) briefly holds the new file."""
    import time
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(2)


def _write_counts(per: pd.DataFrame, counts_path: Path, spec: Spec, tz_key: str, share: float) -> None:
    """Population counts, aggregate only (no participant-level rows)."""
    total = {c: (float(per[c].sum()) if per[c].dtype.kind == 'f' else int(per[c].sum()))
             for c in per.columns if c != 'participant'}
    a = per['analysed']
    summary = {
        'rules': spec.__dict__, 'timezone': tz_key, 'anchor_clock_share': share,
        'participants': int(len(per)),
        'participants_without_analysed_occlusion': int((a == 0).sum()),
        'analysed_occlusions_per_participant': {'min': int(a.min()), 'median': float(a.median()), 'max': int(a.max())},
        'totals': total,
        'precedence': list(REASONS[:-1]),
    }
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    order = ['participants', 'anchors', 'anchors_unmatched', 'occlusions', *REASONS, 'records', 'records_with_occlusion',
             'signal_h', 'duplicate_h', 'dropped_short_runs_h', 'monitored_h']
    vals = {'participants': len(per), **total}
    pd.DataFrame({'quantity': order, 'value': [vals.get(k) for k in order]}).to_csv(counts_path.with_suffix('.csv'), index=False)
