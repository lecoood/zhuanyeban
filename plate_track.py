"""Independent per-shot calibration. Reads video pixels and the user's edits only."""
from copy import deepcopy

import cv2 as cv
import numpy as np

import project as pj
import tracker


def _quality(frame, q, distance):
    """Favor well exposed, sharp, front-facing panels with all edges in view."""
    h, w = frame.shape[:2]
    edges = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
    parallel = np.min(edges / np.roll(edges, 2))
    area = cv.contourArea(q)
    shape = area / max(1., edges[0::2].mean() * edges[1::2].mean())
    front = min(1., 2 * edges[1::2].mean() / max(1., edges[0::2].mean()))
    margin = np.minimum(q, (w-1, h-1) - q).min()
    visible = np.clip(.7 + margin / (min(h, w) * .13), 0., 1.)
    # Sample only around projected dots, so a busy background cannot win on sharpness.
    H = cv.getPerspectiveTransform(tracker._BOX, q)
    marks = cv.perspectiveTransform(tracker._MARK[None], H)[0]
    r = int(np.clip(np.sqrt(area) * .025, 5, 32))
    edges_at_dot = []
    for x, y in np.rint(marks).astype(int):
        patch = frame[max(y-r,0):y+r+1, max(x-r,0):x+r+1, 1]
        if min(patch.shape) > 2:
            edges_at_dot.append(np.percentile(np.abs(cv.Laplacian(patch, cv.CV_32F)), 92))
    focus = min(1., np.median(edges_at_dot) / 45.) if edges_at_dot else 0.
    scale = min(1., np.sqrt(area / (h*w)) / .47)
    return .16*parallel + .1*shape + .09*front + .12*visible + .18*focus + .2*scale - .15*distance


def _select(read, keys, lo, hi, tick):
    mid = (lo + hi) / 2
    count = hi - lo + 1
    # A hand-placed corner pin is authoritative even on unmarked footage.
    manual = [i for i in keys if lo <= i <= hi and pj.valid(keys[i])]
    for i in sorted(manual, key=lambda k: (abs(k-mid), k)):
        tick(0.)
        quad = np.float32(keys[i])
        if tracker._valid(quad) and tracker._extent(quad, read(i).shape):
            return i, quad
    sample = np.linspace(lo, hi, min(count, 19)).round().astype(int).tolist()
    best, rank = None, -np.inf
    for j, i in enumerate(sample):
        tick((j+1)/(2*len(sample)))
        frame = read(i)
        quad = tracker.detect(frame)
        if quad is None or not pj.valid(quad):
            continue
        quad = np.float32(quad)
        score = _quality(frame, quad, abs(i-mid)/count)
        if score > rank:
            best, rank = (i, quad), score
    if best is None and count > len(sample):
        # A short window of full visibility may lie between the samples.
        sampled = set(sample)
        remaining = (i for i in range(lo, hi + 1) if i not in sampled)
        for j, i in enumerate(remaining):
            tick(.5 + .5*(j+1)/(count-len(sample)))
            frame = read(i)
            quad = tracker.detect(frame)
            if quad is not None and pj.valid(quad):
                score = _quality(frame, np.float32(quad), abs(i-mid)/count)
                if score > rank:
                    best, rank = (i, np.float32(quad)), score
    return best


def _runs(start, end, hidden):
    first = start
    for i in sorted(k for k in hidden if start <= k <= end):
        if first < i:
            yield first, i-1
        first = i+1
    if first <= end:
        yield first, end


def auto(read, d, segments, progress, cancel):
    """Calibrate visible inclusive intervals, preserving existing edits and reliable tracks.

    All writes go to a copy. A skipped segment has no hidden-frame side effects.
    A partly tracked segment retains the tracker's review scores for manual correction.
    """
    def check():
        if cancel():
            raise InterruptedError('已取消五点制版。')

    check()
    result = deepcopy(d)
    plan = list(segments)
    stats = {'done': 0, 'skipped': []}
    hidden = set(d['hidden'])
    total = sum(seg['end']-seg['start']+1 for seg in plan)
    if not plan:
        return result, stats
    offset, previous = 0, -1
    last = -1

    def report(n):
        nonlocal last
        check()
        n = int(n)
        if n > last:
            progress(n, total)
            last = n
        check()

    for number, seg in enumerate(plan, 1):
        start, end = seg['start'], seg['end']
        if not previous < start <= end:
            raise ValueError('请按时间顺序设置不重叠的片段。')
        previous = end
        success = False
        report(offset)
        if not seg.get('hidden', False):
            for lo, hi in _runs(start, end, hidden):
                n = hi-lo+1
                base = offset + lo-start
                def scanning(fraction):
                    report(base + .35*n*fraction)
                def tracking(done, length):
                    report(base + n*(.35 + .65*done/length))
                choice = _select(read, d['keys'], lo, hi, scanning)
                if choice is None:
                    report(base+n)
                    continue
                anchor, quad = choice
                check()
                qs, scores = tracker.track(read, lo, hi, anchor, quad, tracking, cancel)
                check()
                pj.add_track(result, lo, anchor, qs, scores)
                if anchor in d['keys']:
                    result['keys'][anchor] = deepcopy(d['keys'][anchor])
                for i in range(lo, hi+1):
                    old = d['tracks'].get(i)
                    if old and (old[1] >= .55 or old[1] >= result['tracks'][i][1]):
                        result['tracks'][i] = deepcopy(old)
                success = True
                report(base+n)
        if success:
            stats['done'] += 1
        else:
            stats['skipped'].append(seg.get('name') or f'第 {number} 段')
        offset += end-start+1
        report(offset)
    check()
    return result, stats

