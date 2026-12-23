"""Local registration of the original printed surface between adjacent frames."""
from copy import deepcopy

import cv2 as cv
import numpy as np

import compositor
from project import Motion, UNIT, valid


def _warp(matrix, points):
    return cv.perspectiveTransform(np.float32(points).reshape(1, -1, 2), matrix)[0]


def _rectify(frame, q, state, index, grid, size):
    """Use the same printable region (including all holdouts) as the renderer."""
    region = compositor.region(frame, index, state, q)
    if region is None:
        return None
    roi, mask, x, y = region
    matrix = cv.getPerspectiveTransform(np.float32(q-[x, y]), grid)
    image = cv.warpPerspective(cv.cvtColor(frame[roi], cv.COLOR_BGR2GRAY), matrix, size)
    keep = cv.warpPerspective(mask, matrix, size)
    keep = cv.erode(keep, np.ones((25, 25), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
    return image, cv.inRange(keep, 245, 255)


def _displacement(previous, current, grid, q):
    """Measure only the misregistration remaining after the existing homography."""
    a, ma = previous
    b, mb = current
    keep = cv.min(ma, mb)
    points = cv.goodFeaturesToTrack(a, 480, .006, 5, mask=keep)
    if points is None or len(points) < 24:
        return None
    opts = dict(winSize=(21, 21), maxLevel=2,
                criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 20, .02))
    ahead, ok, error = cv.calcOpticalFlowPyrLK(a, b, points, None, **opts)
    back, reverse, _ = cv.calcOpticalFlowPyrLK(b, a, ahead, None, **opts)
    good = ((ok * reverse > 0) & (error < 24) & (np.linalg.norm(points - back, axis=-1) < 1.25))
    p, f = points[good], ahead[good]
    if len(p) < max(22, len(points) * .23):
        return None
    target = np.rint(f).astype(int)
    x, y = target.T
    inside = (x >= 0) & (x < b.shape[1]) & (y >= 0) & (y < b.shape[0])
    take = np.flatnonzero(inside)
    take = take[mb[y[take], x[take]] > 0]
    p, f = p[take], f[take]
    if len(p) < 22 or cv.contourArea(cv.convexHull(p)) < .10 * a.size:
        return None

    def warp(box, coords=p):
        return _warp(cv.getPerspectiveTransform(grid, np.float32(box)), coords)

    goal = (warp(q, f) - warp(q)).reshape(-1)
    # The fit is in original pixels. Limit perspective changes when, for
    # example, a thumb hides half the available texture.
    basis = np.eye(8).reshape(-1, 4, 2) * .05
    jac = np.array([(warp(q + step) - warp(q - step)) / .1 for step in basis],
                   dtype=float).reshape(8, -1).T
    deviations = np.eye(8) - np.kron(np.ones((4, 4)) / 4, np.eye(2))
    penalty = (.022 * deviations + .0035 * np.eye(8)) * len(p)
    sol = np.zeros(8)
    for _ in range(5):
        err = np.linalg.norm((jac @ sol - goal).reshape(-1, 2), axis=1)
        weights = (1 + (err / 1.15) ** 2) ** -.66
        left = jac.T * np.repeat(weights, 2)
        sol = np.linalg.solve(left @ jac + penalty, left @ goal)
    if not np.isfinite(sol).all() or np.median(err) > 2 or np.max(np.abs(sol)) > 10:
        return None
    return sol.reshape(4, 2)


def _thickness(q):
    sides = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
    return 2 * cv.contourArea(q) / max(sides[0] + sides[2], sides[1] + sides[3])


def _offsets(steps):
    """Remove accumulated optical drift, filtering neither pixels nor subject motion."""
    cumulative = np.cumsum(np.clip(steps, -4., 4.), axis=0)
    matrix = cumulative.reshape(-1, 8)
    trend = cv.GaussianBlur(matrix, (1, 15), sigmaX=0, sigmaY=2.15,
                            borderType=cv.BORDER_REPLICATE)
    return np.clip(.82 * (matrix - trend).reshape(-1, 4, 2), -2.65, 2.65)


def refine(read, d, start, end, progress, cancel):
    """Return an independent project and statistics for an inclusive range.

    Never change a key, a hidden frame, a zero-confidence gap or any score.
    read(i) is an indexed source of BGR frames, as in tracker.track().
    """
    if not 0 <= start <= end:
        raise ValueError('轨迹精修的起止帧无效。')
    if cancel():
        raise InterruptedError('已取消轨迹精修')
    result = deepcopy(d)
    motion = Motion(d)
    cuts = {i for segment in d.get('segments', ())
            for i in (segment['start'], segment['end'] + 1)}
    total = end - start + 1
    stats = dict(frames=total, measured=0, changed=0, max_shift=0.)
    ratio = d['ratio'] / 100.
    dims = np.rint([min(400, 220 * max(1., 1.55 / ratio)),
                    min(400, 220 * max(1., ratio))]).astype(int)
    size = tuple(map(int, dims + 20))
    grid = np.float32(UNIT * dims + 10)
    prev = None
    steps = []

    def finish(last):
        if len(steps) >= 3:
            for j, offset in enumerate(_offsets(steps), last - len(steps) + 1):
                if j in d['keys']:
                    continue
                # Motion already adds interpolated manual offsets. Update
                # only the unkeyed baseline to avoid applying them twice.
                original = np.float64(d['tracks'][j][0])
                corrected = np.round(original + offset, 5)
                shift = float(np.max(np.abs(offset)))
                if shift >= .01 and valid(corrected) and valid(motion.q[j] + offset):
                    result['tracks'][j][0] = corrected.tolist()
                    stats['changed'] += 1
                    stats['max_shift'] = max(stats['max_shift'], shift)
        steps.clear()

    for n, i in enumerate(range(start, end + 1), 1):
        if cancel():
            raise InterruptedError('已取消轨迹精修')
        row = d['tracks'].get(i)
        step = cur = None
        if row and row[1] > 0 and motion.visible(i) and _thickness(motion.q[i]) >= 45:
            q = motion.q[i]
            frame = read(i)
            if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f'第 {i+1} 帧不可用。')
            cur = _rectify(frame, q, d, i, grid, size)
            if prev is not None and cur is not None and i not in cuts and row[2] == d['tracks'][i-1][2]:
                step = _displacement(prev, cur, grid, q)
        if step is None:
            finish(i-1)
            if cur is not None:
                steps.append(np.zeros((4, 2)))
        else:
            steps.append(step)
            stats['measured'] += 1
        prev = cur
        progress(n, total)
    finish(end)
    if cancel():
        raise InterruptedError('已取消轨迹精修')
    return result, stats
