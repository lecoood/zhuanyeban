"""Keyframe-guided registration, per-shot stabilization and review ranges."""
from copy import deepcopy

import cv2 as cv
import numpy as np

import project as pj
import tracker
import refine
import production_surface
from anchor_lock import stabilize


def _flow(a, b, q):
    """Transport a planar patch in the original image. Fit 8 corner offsets.

    Partial occlusion can make unconstrained homographies unstable. A robust
    fit regularises corner divergence while allowing coherent translation.
    """
    h, w = a.shape
    x, y, dx, dy = cv.boundingRect(q)
    x0, y0 = max(0, x-5), max(0, y-5)
    roi = np.s_[y0:min(y+dy+5, h), x0:min(x+dx+5, w)]
    if x+dx <= 0 or y+dy <= 0 or x >= w or y >= h:
        return None, 0.
    mask = np.zeros(a[roi].shape, np.uint8)
    cv.fillConvexPoly(mask, np.rint(q-[x0, y0]).astype(np.int32), 255)
    mask = cv.erode(mask, np.ones((7, 7), np.uint8))
    p = cv.goodFeaturesToTrack(a[roi], 350, .003, 6, mask=mask, blockSize=5)
    if p is None or len(p) < 8:
        return None, 0.
    p += np.float32([x0, y0])
    opts = dict(winSize=(25, 25), maxLevel=3,
                criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 25, .025))
    u, fwd, err = cv.calcOpticalFlowPyrLK(a, b, p, None, **opts)
    back, rev, _ = cv.calcOpticalFlowPyrLK(b, a, u, None, **opts)
    good = (fwd * rev > 0) & (np.linalg.norm(back-p, axis=-1) < 1.3) & (err < 28)
    src, target = p[good], u[good]
    if len(src) < max(8, len(p)*.12):
        return None, 0.

    def move(corners):
        return tracker._warp(cv.getPerspectiveTransform(q, np.float32(corners)), src)

    basis = np.eye(8).reshape(-1, 4, 2)*.1
    jac = np.array([(move(q+e)-move(q-e))/.2 for e in basis], float).reshape(8, -1).T
    penalty = .0018*(np.eye(8)-np.kron(np.ones((4, 4))*.25, np.eye(2))) + .00004*np.eye(8)
    delta = (target-src).ravel()
    step = np.zeros(8)
    for sigma in (22, 6, 3, 2, 1.4, 1.3):
        r = np.linalg.norm((delta-jac@step).reshape(-1, 2), axis=1)
        left = jac.T*np.repeat((1+(r/sigma)**2)**(-.84), 2)
        step = np.linalg.solve(left@jac+penalty*len(src), left@delta)
    pred = np.float32(q+step.reshape(4, 2))
    support = src[r < 3.2]
    if len(support) < max(7, len(src)*.35) or not pj.valid(pred) or not tracker._extent(pred, a.shape):
        return None, 0.
    shift, ratio = tracker._travel(q, pred)
    if shift > .36 or ratio > 2.1:
        return None, 0.
    spread = cv.contourArea(cv.convexHull(support)) / cv.contourArea(q)
    quality = min(1., len(support)/32, len(support)/len(p)/.64, spread/.48)
    score = .28 + .7*quality
    if shift > .18 or ratio > 1.5 or spread < .17 or len(support) < 15:
        score = min(score, .46)
    return pred, score


class _Reference:
    """Keep long one-sided sweeps tied to the original printed artwork."""
    grid = np.float32(pj.UNIT*[216, 340] + 12)

    def __init__(self, gray, q):
        self.image = self.normalized(gray, q)
        interior = np.zeros_like(self.image)
        interior[26:-26, 26:-26] = 255
        self.features = cv.goodFeaturesToTrack(self.image, 320, .008, 6, mask=interior)

    def normalized(self, gray, q):
        g = cv.warpPerspective(gray, cv.getPerspectiveTransform(q, self.grid),
                               (240, 364)).astype('f')
        g = cv.GaussianBlur(g, (3, 3), .55)
        mean = cv.GaussianBlur(g, (0, 0), 6)
        std = np.sqrt(np.maximum(0., cv.GaussianBlur(g*g, (0, 0), 6)-mean*mean))
        return np.uint8(np.clip(124+43*(g-mean)/(std+6.), 0, 255))

    def correct(self, gray, q):
        p = self.features
        if p is None or len(p) < 16:
            return q, 0.
        a, b = self.image, self.normalized(gray, q)
        opts = dict(winSize=(21, 21), maxLevel=2,
                    criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 23, .025))
        z, ok, err = cv.calcOpticalFlowPyrLK(a, b, p, None, **opts)
        back, rev, _ = cv.calcOpticalFlowPyrLK(b, a, z, None, **opts)
        take = (ok*rev > 0) & (err < 28) & (np.linalg.norm(p-back, axis=-1) < 1.35)
        src, target = p[take], z[take]
        if len(src) < 16:
            return q, 0.
        matrix, use = cv.findHomography(src, target, cv.RANSAC, 2.2, maxIters=750)
        if matrix is None or use.sum() < 14:
            return q, 0.
        spread = cv.contourArea(cv.convexHull(src[use.ravel() > 0])) / cv.contourArea(self.grid)
        quality = float(min(1., use.sum()/len(p)/.48, use.sum()/70, spread/.46))
        pred = tracker._warp(cv.getPerspectiveTransform(self.grid, q) @ matrix, self.grid)
        # Compare in rectified coordinates so a foreshortened edge cannot
        # move across the plane following a chance cluster of matches.
        if (not pj.valid(pred) or
                np.max(np.abs(tracker._warp(matrix, self.grid)-self.grid)) > 43):
            return q, 0.
        corrected = np.float32(q+np.clip(pred-q, -5, 5)*quality*.55)
        if not pj.valid(corrected):
            return q, 0.
        return corrected, quality


def _sweep(read, first, last, key, tick, check):
    """Walk forward or decode backwards in bounded blocks. Stop at tracking loss."""
    ref = tracker._frame(read, first)
    prev = cv.cvtColor(ref, cv.COLOR_BGR2GRAY)
    order = 1 if last > first else -1
    fetch = read if order == 1 else tracker._reverse_reader(read, last, ref, check)
    q = np.float32(key)
    registration = _Reference(prev, q) if abs(last-first) > 26 else None
    yield first, q, 1.
    for i in range(first+order, last+order, order):
        check()
        cur = cv.cvtColor(tracker._frame(fetch, i, ref.shape), cv.COLOR_BGR2GRAY)
        q, score = _flow(prev, cur, q)
        tick()
        if q is None:
            return
        if registration:
            q, agreement = registration.correct(cur, q)
            if agreement < .33:
                score = min(score, .49)
        yield i, q, score
        prev = cur


def _bridge(read, keys, lo, hi, tick, check):
    """Solve bounded anchor intervals independently. No interpolation over a loss."""
    indices = sorted(keys)
    out = {}
    a, b = indices[0], indices[-1]
    for key, limit in ((a, lo), (b, hi)):
        if key != limit:
            for i, q, score in _sweep(read, key, limit, keys[key], tick, check):
                out[i] = q, score
    for a, b in zip(indices, indices[1:]):
        if b-a == 1:
            continue
        forward = {i: (q, s) for i, q, s in _sweep(read, a, b-1, keys[a], tick, check)}
        backward = {i: (q, s) for i, q, s in _sweep(read, b, a+1, keys[b], tick, check)}
        for i in range(a+1, b):
            if i in forward and i in backward:
                qa, sa = forward[i]
                qb, sb = backward[i]
                t = (i-a)/(b-a)
                q = np.float32(qa*(1-t) + qb*t)
                if not pj.valid(q):
                    continue
                gap = np.max(np.linalg.norm(qa-qb, axis=1))
                span = refine._thickness(q)
                score = (1-t)*sa + t*sb
                if gap > max(7., .075*span):
                    score = min(score, .47)
                if gap > max(38., .55*span):
                    # Two unrelated surfaces or a crossed shot boundary.
                    continue
                out[i] = q, score
            elif i in forward or i in backward:
                q, s = forward.get(i) or backward[i]
                out[i] = q, min(.46, s)
    out.update({i: (np.float32(q), 1.) for i, q in keys.items()})
    return out


def _ranges(d, segments):
    cuts = {i for s in d.get('segments', []) for i in (s['start'], s['end']+1)}
    hidden = set(d['hidden'])
    for seg in segments:
        first, last = seg['start'], seg['end']
        if not 0 <= first <= last:
            raise ValueError('制版区间无效。')
        if seg.get('hidden'):
            continue
        start = first
        for i in sorted(x for x in hidden | cuts if first <= x <= last):
            if start < i:
                yield start, i-1
            start = i + (i in hidden)
        if start <= last:
            yield start, last


def inspect_issues(d, segments=None):
    """Collect consecutive review flags. Frame numbers are zero-based throughout."""
    motion = pj.Motion(d)
    issues = []
    for a, b in _ranges(d, pj.program(d) if segments is None else segments):
        active = None
        for i in range(a, b+1):
            reason = ''
            severity = 0.
            if not motion.visible(i):
                reason, severity = '缺少轨迹', 5.
            else:
                q = motion.q[i]
                span = refine._thickness(q)
                long_side = .5*(np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))
                across = .5*(np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))
                area = cv.contourArea(q)
                compression = long_side**2 / max(1., area)
                shear = 1.-area/max(1., long_side*across)
                if span < 65 or compression > max(2.7, .0165*d['ratio']) or shear > .21:
                    reason, severity = '侧转角度大', 2. + max(shear, compression*.08)
                if motion.s[i] < .55:
                    reason, severity = '跟踪置信度低', 3. + 1.-motion.s[i]
                if a < i < b and all(motion.visible(k) for k in (i-1, i+1)):
                    delta = (motion.q[i-1]+motion.q[i+1])*.5 - q
                    spike = float(np.max(np.linalg.norm(delta, axis=1)))
                    if spike > max(8., .047*span):
                        reason, severity = '轨迹突变', 4. + min(.99, spike/100.)
                if not reason and d.get('layers', {}).get('hold', {}).get(i):
                    reason, severity = '手指遮挡', 1.
                if d.get('use_plate') and d.get('layers', {}).get('print', {}).get(i) == []:
                    reason, severity = '印刷区域不可见', 5.
            if reason:
                if active is None or active['reason'] != reason:
                    active = dict(start=i, end=i, reason=reason, frame=i)
                    issues.append(active)
                    worst = severity
                active['end'] = i
                if severity > worst:
                    worst = severity
                    active['frame'] = i
            else:
                active = None
    for row in issues:
        if row['reason'] == '缺少轨迹':
            row['frame'] = (row['start'] + row['end'])//2
    return issues


def run(read, d, segments, progress, cancel):
    """Update just the specified intervals. Return an independent project and review list."""
    def check():
        if cancel():
            raise InterruptedError('已取消制版。')

    check()
    result = deepcopy(d)
    requested = list(_ranges(d, segments))
    anchors = {i: q for i, q in d['keys'].items() if pj.valid(q)}
    ranges = [(a, b) for a, b in requested if any(a <= i <= b for i in anchors)]
    review = [dict(start=lo, end=hi) for lo, hi in requested]
    total = sum(hi-lo+1 for lo, hi in ranges)
    if not total:
        return result, inspect_issues(result, review)
    actual = [dict(start=lo, end=hi) for lo, hi in ranges]
    done = 0
    last = -1

    def report(n):
        nonlocal last
        check()
        n = int(n)
        if n > last:
            progress(n, 100*total)
            last = n
        check()

    for lo, hi in ranges:
        keys = {i: q for i, q in anchors.items() if lo <= i <= hi}
        count = hi-lo+1
        ticks = 0

        def tick():
            nonlocal ticks
            ticks += 1
            report(58*done + 23*ticks)

        solved = _bridge(read, keys, lo, hi, tick, check)
        if len(solved)>26:
            solved=stabilize(read,solved,keys,
                 lambda n,t:report(58*done+count*(46+12*n/max(1,t))),cancel)
        anchor = min(keys)
        tracks = result['tracks']
        for i in range(lo, hi+1):
            # Do not use a previous export's stale projected alpha for the
            # new optical solve. Manual strokes remain independent.
            for kind in ('print', 'hold'):
                result['layers'].get(kind, {}).pop(i, None)
            if i in solved:
                q, score = solved[i]
                tracks[i] = [np.round(q.astype(float), 5).tolist(), float(score), anchor]
            else:
                tracks.pop(i, None)
        done += count
        report(58*done)
    done = 0
    for lo, hi in ranges:
        result, _ = refine.refine(read, result, lo, hi,
                                   lambda n, _: report(58*total+20*(done+n)), cancel)
        done += hi-lo+1
    result = production_surface.fit(read, result, actual,
                                    lambda n, m: report(total*(78+22*n/max(1, m))), cancel)
    report(100*total)
    return result, inspect_issues(result, review)
