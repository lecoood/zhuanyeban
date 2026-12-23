"""Bake independent, sparse layers in the project's preview-pixel coordinates.

Only the correspondence field (motion) is shared with the renderer. Samples,
marker votes, and foreground support are reset at every shot boundary.
"""
import cv2 as cv
import numpy as np
import matte
from project import Motion, UNIT


def _png(x, y, pixels):
    ok, buf = cv.imencode(".png", pixels, [cv.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise OSError("无法编码图层。")
    return int(x), int(y), buf.tobytes()


def _crop_mask(x, y, mask):
    a, b, w, h = cv.boundingRect(mask)
    if not w or not h:
        return []
    return [_png(x+a, y+b, mask[b:b+h, a:a+w])]


def _plane(image, quad, grid, size):
    return cv.warpPerspective(image, cv.getPerspectiveTransform(quad, grid), size)


def _flat(plane):
    # Exclude the camera island and the curved outer rim.
    h, w = plane.shape[:2]
    samples = plane[int(.36*h):int(.92*h):3, 10:w-10:3].reshape(-1, 3)
    samples = samples[samples.max(1) > 8]
    if len(samples) < 50:
        return False
    base = np.median(samples, axis=0)
    return np.mean(np.max(np.abs(samples-base), axis=1) < 32) >= .76


def _markers(reference, samples):
    """Vote for compact, persistent highlights in rectified coordinates."""
    h, w = reference.shape[:2]
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17))
    votes = np.zeros((h, w), np.uint8)
    for image in samples:
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        bright = cv.morphologyEx(gray, cv.MORPH_TOPHAT, kernel)
        mask = ((bright > 41) & (gray > 85)).astype(np.uint8)
        votes += cv.dilate(mask, np.ones((3, 3), np.uint8))
    stable = (votes >= max(1, int(np.ceil(len(samples)*.39)))).astype(np.uint8)
    dots = []
    for cont in cv.findContours(stable, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        x, y, sw, sh = cv.boundingRect(cont)
        # A fast tilt can stretch every dot in the same direction.
        if (not 3 <= min(sw, sh) <= 14 or max(sw, sh) > 32 or max(sw, sh) > 3.5*min(sw, sh)
                or min(x, y, w-x-sw, h-y-sh) < 3
                or cv.contourArea(cont) < .26*sw*sh):
            continue
        if x < w*.70 and y < h*.32:
            continue
        dots.append((x+(sw-1)*.5, y+(sh-1)*.5, max(1.5, .5*(np.sqrt(sw*sh)-2))))
    # A field full of small highlights is more likely an existing print.
    return dots if len(dots) <= 24 else []


def _patch(frame, center, radius, protected, oblique=False):
    """Find the actual dot again at full resolution before filling its pixels.

    The Gaussian numerator and denominator omit the mark and foreground.
    Thus a nail, camera rim or specular glint does not leak into the fill.
    """
    u, v = center
    margin = max(8, int(np.ceil(3.4*radius)))
    h, w = frame.shape[:2]
    x, y = max(0, round(u)-margin), max(0, round(v)-margin)
    x2, y2 = min(w, round(u)+margin+1), min(h, round(v)+margin+1)
    if min(x2-x, y2-y) < 5:
        return None
    roi = frame[y:y2, x:x2]
    gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
    mid = np.median(gray)
    bright = (gray > max(68., mid+34.)).astype(np.uint8)
    best, best_dist = None, max(2.4, radius*(2.1 if oblique else 1.3))
    for cont in cv.findContours(bright, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        a, b, sw, sh = cv.boundingRect(cont)
        if oblique and (min(a, b, bright.shape[1]-a-sw, bright.shape[0]-b-sh) < 1
                        or sw*sh > 2.1*radius*radius):
            continue
        if max(sw, sh) > 3.5*radius or sw*sh < (.08 if oblique else .28)*radius*radius:
            continue
        dist = np.hypot(x+a+(sw-1)/2-u, y+b+(sh-1)/2-v)
        if dist < best_dist:
            best, best_dist = cont, dist
    if best is None:
        return None
    mask = np.zeros_like(gray)
    cv.drawContours(mask, [best], -1, 255, -1)
    foreground = protected[y:y2, x:x2] > 16
    if np.any(foreground & (mask != 0)):
        return None
    if oblique:
        radius = max(2., radius*.55)
    pad = max(2, int(round(.55*radius)))
    mask = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*pad+1,)*2))
    allowed = (mask == 0) & ~foreground
    if allowed.sum() < 9:
        return None
    base = np.median(roi[allowed], axis=0)
    allowed &= np.max(np.abs(roi-base), axis=2) < 32.
    if allowed.sum() < .14*mask.size:
        return None
    sigma = max(1.5, radius*.72)
    weights = allowed.astype(np.float32)
    support = cv.GaussianBlur(weights, (0, 0), sigma)
    value = cv.GaussianBlur(roi*weights[:, :, None], (0, 0), sigma)
    rgb = value / np.maximum(support[:, :, None], 1.e-6)
    rgb[support < 1.e-5] = base
    alpha = cv.GaussianBlur(mask, (5, 5), .85)
    alpha[foreground] = 0
    a, b, sw, sh = cv.boundingRect(alpha)
    clip = np.s_[b:b+sh, a:a+sw]
    return _png(x+a, y+b, np.dstack((np.uint8(np.clip(rgb[clip]+.5, 0, 255)), alpha[clip])))


def _repair(frame, q, grid, dots, protected):
    result = []
    matrix = cv.getPerspectiveTransform(grid, q)
    for x, y, r in dots:
        p, a, b = cv.perspectiveTransform(
            np.float32([[[x, y], [x+r, y], [x, y+r]]]), matrix)[0]
        rx, ry = np.linalg.norm(a-p), np.linalg.norm(b-p)
        radius = max(rx, ry)
        if not 0.4 < radius < 55:
            continue
        rec = _patch(frame, p, float(max(1.3, radius)), protected, rx < .4*ry)
        if rec:
            result.append(rec)
    return result


def _chroma(image, width, sigma):
    soft = cv.GaussianBlur(image, (width, width), sigma)
    return cv.split(cv.cvtColor(soft, cv.COLOR_BGR2YCrCb).astype(np.int16))


def _moving_hand(plane, reference):
    """Separate skin and its adjoining nail from a stationary printed face."""
    ry, rcr, rcb = reference
    y, cr, cb = _chroma(plane, 5, 1.1)
    delta = cr-rcr+rcb-cb
    roughness = cv.blur(np.abs(y-cv.blur(y, (7, 7))), (9, 9))
    tint = cr+cb
    seeds = ((cr > 146) & (cr < 188) & (cb < 122) & (tint >= 251) & (tint <= 286)
             & (y > 32) & (delta > 18) & (roughness < 12))
    core = cv.blur(seeds.astype(np.uint8)*255, (11, 11)) > 150
    result = np.zeros(y.shape, np.uint8)
    if core.sum() < 120:
        return result
    skin = ((cr >= 140) & (cr < 188) & (cb < 123) & (tint > 245) & (tint <= 286)
            & (y > 37))
    skin &= ((delta > 15) | ((cr > 150) & (cb < 119) & (roughness < 7))
             | ((delta > 0) & (y-ry > 28) & (roughness < 10)))
    # Bright polish has less red than skin. Require nearby skin, and evidence
    # that the original print has either disappeared or become brighter.
    nail = ((cr >= 136) & (cb < 126) & (tint > 248) & (tint <= 277)
            & (y > 138) & (cr < 156))
    nail &= cv.dilate(core.astype(np.uint8), np.ones((59, 59), np.uint8)) != 0
    nail &= ((delta > 3) & (y > 161)) | (y > ry+26) | ((roughness < 9) & (y > 187))
    hand = (skin | nail) & (y > max(24, np.median(y[core])*.55))
    hand = cv.morphologyEx(hand.astype(np.uint8)*255, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    hand = cv.morphologyEx(hand, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15)))
    for cont in cv.findContours(hand, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        a, b, w, h = cv.boundingRect(cont)
        if cv.contourArea(cont) < 200 or min(a, b, hand.shape[0]-b-h, hand.shape[1]-a-w) > 4:
            continue
        part = np.zeros_like(hand)
        cv.drawContours(part, [cont], -1, 255, -1)
        if np.count_nonzero((part > 0) & core) >= 120:
            result = cv.max(result, part)
    return result


def _project_hand(item, before, after, grid):
    frame, raw, q, (h, w) = item
    if not raw.any():
        return []
    if before is not None or after is not None:
        # Keep the measured boundary in this frame. Check only for support in
        # adjacent frames instead of averaging masks across a moving finger.
        adjacent = np.zeros_like(raw)
        for other in (before, after):
            if other is not None:
                adjacent = cv.max(adjacent, other)
        adjacent = cv.dilate(adjacent, np.ones((41, 41), np.uint8))
        selected = np.zeros_like(raw)
        for cont in cv.findContours(raw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            part = np.zeros_like(raw)
            cv.drawContours(part, [cont], -1, 255, -1)
            if cv.countNonZero(part) < .075*cv.countNonZero(raw):
                continue
            if cv.countNonZero(cv.min(adjacent, part)) >= .12*cv.countNonZero(part):
                selected = cv.max(selected, part)
        raw = selected
        if not raw.any():
            return []
    x, y, sw, sh = cv.boundingRect(q)
    right, bottom = min(w, x+sw+2), min(h, y+sh+2)
    x, y = max(0, x-2), max(0, y-2)
    if right <= x or bottom <= y:
        return []
    transform = cv.getPerspectiveTransform(grid, np.float32(q-[x, y]))
    mask = cv.warpPerspective(cv.GaussianBlur(raw, (5, 5), .85),
                              transform, (right-x, bottom-y))
    return _crop_mask(x, y, mask)


def bake(read, d, segments, progress, cancel, *, fingers=True, patches=True):
    """Return {hold: {i: [(x,y,png)]}, patch: {...}}. An empty tile list suppresses
    the renderer's single-frame fallback when no foreground/mark was found.

    Each shot has an inclusive start/end. At most 21 small reference planes
    and three successive detection masks are needed, independent of duration.
    """
    layers = dict(hold={}, patch={})

    def check():
        if cancel():
            raise InterruptedError("已取消图层制作。")

    check()
    if not (fingers or patches):
        return layers
    motion = Motion(d)
    shots = []
    for seg in segments:
        start, end = int(seg["start"]), int(seg["end"])
        if start < 0 or start > end:
            raise ValueError("镜头的起止帧无效。")
        # The editor selection may show just one shot of a longer sequence.
        lo, hi = start, end
        indices = [i for i in range(lo, hi+1) if motion.visible(i)]
        if indices:
            refs = [indices[j] for j in np.linspace(0, len(indices)-1, min(21, len(indices)), dtype=int)]
            shots.append((indices, refs))
    total = sum(len(ids)+len(refs) for ids, refs in shots)
    done = 0
    size = (192, int(np.clip(round(192*d["ratio"]/100), 96, 450)))
    grid = np.float32(UNIT * (np.array(size)-1))

    def get(i):
        check()
        frame = read(i)
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"第 {i+1} 帧无法读取，请检查底片。")
        return frame

    for indices, refs in shots:
        samples = []
        for i in refs:
            samples.append(_plane(get(i), motion.q[i], grid, size))
            done += 1
            progress(done, total)
        check()
        reference = np.median(samples, axis=0).astype(np.uint8)
        blank = _flat(reference)
        dots = _markers(reference, samples) if blank and patches else []
        samples.clear()
        colors = _chroma(reference, 7, 1.6)
        previous = pending = None

        def flush(next_mask):
            if pending is not None:
                records = _project_hand(pending, previous, next_mask, grid)
                if records:
                    layers["hold"][pending[0]] = records

        for i in indices:
            check()
            q = motion.q[i]
            if fingers:
                layers["hold"][i] = []
            if patches:
                layers["patch"][i] = []
            if fingers or dots:
                frame = get(i)
                if blank:
                    protected = matte.holdout(frame, q)
                    if fingers:
                        hold = _crop_mask(0, 0, protected)
                        if hold:
                            layers["hold"][i] = hold
                    if dots:
                        records = _repair(frame, q, grid, dots, protected)
                        if records:
                            layers["patch"][i] = records
                elif fingers:
                    mask = _moving_hand(_plane(frame, q, grid, size), colors)
                    adjacent = pending is not None and pending[0] + 1 == i
                    flush(mask if adjacent else None)
                    previous = pending[1] if adjacent else None
                    pending = (i, mask, q, frame.shape[:2])
            done += 1
            progress(done, total)
        check()
        flush(None)
    check()
    return layers
