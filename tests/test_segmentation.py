"""Segmentation rules R4-R9 on synthetic timelines (seconds; 32 Hz)."""
import numpy as np
import pytest

from ohca.segmentation import FS, FileData, Spec, segment_participant

SPEC = Spec()
_rng = np.random.default_rng(0)
_BASE = _rng.normal(size=(int(20000 * FS), 7)).astype(np.float32)   # one shared "true" signal on t = 0..20000 s


def f(t0, dur):
    """A file covering [t0, t0 + dur) cut from the shared signal (so overlaps are exact copies)."""
    i0 = int(round(t0 * FS))
    return FileData(float(t0), _BASE[i0:i0 + int(round(dur * FS))].copy(), f'file{t0}')


def run(files, occ, anc=()):
    return segment_participant(files, occ, anc, SPEC)


def times(records):
    return np.concatenate([r.time for r in records]) if records else np.empty(0)


def test_analysed_record_ends_at_occlusion():
    recs, c = run([f(0, 1000)], [(500, 520)])
    assert c['analysed'] == 1
    with_occ = [r for r in recs if r.ann.any()]
    assert len(with_occ) == 1
    r = with_occ[0]
    assert r.ann[-1] == 1 and r.ann[0] == 0
    assert r.time[-1] == pytest.approx(520.0)
    assert np.sum(r.ann) == int(20 * FS) + 1      # closed interval [500, 520]


def test_margin_crosses_file_boundary():
    recs, c = run([f(0, 1000), f(1100, 2000)], [(500, 520)])
    t = times(recs)
    assert not np.any((t > 520) & (t <= 520 + 900))
    assert np.any(t > 1420)                       # the rest of the second file is used


def test_duplicate_export_used_once():
    recs, c = run([f(0, 1000), f(200, 200), f(800, 700)], [])
    t = times(recs)
    assert len(np.unique(t)) == len(t)
    assert c['duplicate_h'] == pytest.approx((200 + 200) / 3600)
    assert t.max() == pytest.approx(1500 - 1 / FS)


def test_non_identical_overlap_raises():
    bad = f(200, 200)
    bad.x = bad.x + 1
    with pytest.raises(ValueError):
        run([f(0, 1000), bad], [])


def test_unmatched_anchor_window_excluded():
    recs, c = run([f(0, 5000)], [(500, 520)], [(2000, 2030)])
    assert c['anchors_unmatched'] == 1
    t = times(recs)
    assert not np.any((t >= 1100) & (t <= 2930))


def test_matched_anchor_not_excluded():
    recs, c = run([f(0, 5000)], [(500, 520)], [(300, 330)])   # 170 s from the occlusion
    assert c['anchors_unmatched'] == 0


def test_duration_boundary():
    _, c = run([f(0, 1000)], [(500, 510)])
    assert c['analysed'] == 1
    _, c = run([f(0, 1000)], [(500, 509.9)])
    assert c['short'] == 1 and c['analysed'] == 0


def test_lead_in_boundary():
    _, c = run([f(0, 1000)], [(60, 80)])          # exactly 60 s before the occlusion
    assert c['analysed'] == 1
    _, c = run([f(0, 1000)], [(59.9, 80)])
    assert c['lead_in'] == 1


def test_file_edge_clips():
    recs, c = run([f(0, 1000), f(1000, 1000)], [(990, 1010)])
    assert c['clipped_file_edge'] == 1
    t = times(recs)
    assert not np.any((t >= 990) & (t <= 1010 + 900))      # occlusion and its margin unused


def test_short_occlusion_keeps_signal_before_and_margin_after():
    recs, c = run([f(0, 3000)], [(500, 505)])
    assert c['short'] == 1
    t = times(recs)
    assert np.any(t < 500) and not np.any((t >= 500) & (t <= 1405))
    assert all(not r.ann.any() for r in recs)


def test_precedence():
    # short and inside an unmatched-anchor window: counted as short
    _, c = run([f(0, 5000)], [(2000, 2005)], [(2500, 2530)])   # anchor 495 s away -> unmatched, window 1600..3430
    assert c['anchors_unmatched'] == 1 and c['short'] == 1
    # inside the margin of an earlier occlusion: clipped by that margin
    _, c = run([f(0, 5000)], [(500, 520), (800, 820)])
    assert c['analysed'] == 1 and c['clipped_occlusion_margin'] == 1
    # inside an anchor window and a margin: the anchor margin comes first
    _, c = run([f(0, 5000)], [(500, 520), (800, 820)], [(1500, 1510)])   # unmatched (680 s) -> 600..2410
    assert c['clipped_anchor_margin'] == 1


def test_short_event_free_runs_dropped():
    recs, c = run([f(0, 60), f(100, 61)], [])
    assert len(recs) == 1 and len(recs[0].x) == int(61 * FS)
