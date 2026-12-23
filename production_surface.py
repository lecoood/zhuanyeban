"""Independent print alpha from local rim measurements, motion and foreground.

The input quadrilateral remains the artwork transform. Small residual offsets
are applied only to the coverage stencil and only when the original footage
contains a consistent boundary. No scene-specific control points are needed.
"""
from copy import deepcopy

import cv2 as cv
import numpy as np

import compositor
import layers
from project import Motion, UNIT, valid


def _axes(q):
    side = np.roll(q, -1, axis=0) - q
    return np.stack((-side[:, 1], side[:, 0]), axis=-1) / np.maximum(
        1.e-3, np.linalg.norm(side, axis=1)[:, None])


def _sample(frame, q, samples):
    """Read narrow bands normal to four sides, excluding custom cutouts."""
    n = _axes(q)
    f = np.linspace(.17, .83, 42, dtype=np.float32)
    v = np.roll(UNIT, -1, axis=0) - UNIT
    uv = UNIT[:, None]+f[None, :, None]*v[:, None]
    # Stay on straight outer walls. Do not look for edge detail through the
    # camera, saved insets, rounded corners or arbitrary nonprinting regions.
    x, y = np.rint(uv*256+2).astype(int).transpose(2, 0, 1)
    allowed = samples[y, x]
    a = q[:, None] + f[None, :, None]*(np.roll(q, -1, axis=0)-q)[:, None]

    # Sampling is in real pixels rather than a resized copy of the artwork.
    unit = float(np.clip(np.sqrt(cv.contourArea(q)/135000.), .87, 2.))
    span = np.arange(-24, 25, dtype=np.float32)*unit
    coords = a[:, :, None, :] + n[:, None, None, :]*span[None, None, :, None]
    y0, x0 = frame.shape[:2]
    inside = (np.all((coords[..., 0] > 1) & (coords[..., 0] < x0-2)
                     & (coords[..., 1] > 1) & (coords[..., 1] < y0-2), axis=2) & allowed)
    values = cv.remap(frame, np.float32(coords.reshape(-1, len(span), 2)), None,
                      cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    b, g, r = cv.split(cv.GaussianBlur(values.astype(np.float32), (5, 1), .95))
    saturation = np.maximum(np.abs(r-g), np.abs(b-g))
    level = np.maximum(r, b)
    # An injection-moulded dark rim usually precedes the lighter surface.
    # Penalize response on interior lettering, highlights and skin.
    signal = .35*level+.29*g+.36*saturation
    outward = cv.blur(level, (5, 1))[:, :-6]
    chroma = cv.blur(saturation, (5, 1))[:, :-6]
    # A brown or pale rim can produce similar gradients but the dark moulding
    # rule is unreliable there. Retain the calibrated outline in that case.
    neutral = ((outward < 55) & (chroma < 14))[:, :19].any(1).reshape(4, len(f))
    strength_cap = np.clip((np.mean(neutral & inside)-.31)/.38, 0., 1.)
    dark = 1./(1.+(np.maximum(outward-48., 0)/24.)**2+(np.maximum(chroma-5., 0)/14.)**2)
    grad = .67*(signal[:, 6:]-signal[:, :-6])+.67*(signal[:, 4:-2]-signal[:, 2:-4])
    response = np.clip((grad-3)/25., 0., 2.)*dark
    response = response.reshape(4, len(f), -1)*inside[:, :, None]
    axis = span[3:-3]
    origin = np.exp(-np.square(axis/(unit*20.)))
    # Accumulate straight-line support including a small angular correction.
    offsets = np.zeros((4, 2), np.float32)
    quality = np.zeros(4, np.float32)
    for k, score in enumerate(response):
        if inside[k].sum() < 11:
            continue
        smoothed = cv.GaussianBlur(score, (7, 1), 1.65)
        peak = smoothed.mean(0)*origin
        center = axis[int(peak.argmax())]
        strength = np.clip((peak.max()-.03)/.14, 0., 1.)
        if strength <= 0:
            continue
        # A ridge of mutually compatible edge observations is more reliable
        # than independent best matches, especially when a finger crosses it.
        line = np.array([center, 0.])
        basis = np.column_stack((np.ones_like(f), f-.5))
        for spread in (7., 5., 3.3, 2.6):
            residual = axis[None, :] - (basis@line)[:, None]
            weights = score*np.exp(-np.square(residual/(unit*spread)))
            weights /= np.maximum(1., weights.sum(1)[:, None]/3.)
            lhs = basis.T @ (basis*weights.sum(1)[:, None]) + np.diag([1., .55])
            line += np.linalg.solve(lhs, basis.T @ (weights*residual).sum(1))
        offsets[k] = np.clip([line[0]-.5*line[1], line[0]+.5*line[1]], -20*unit, 20*unit)
        quality[k] = strength*strength_cap
    return offsets, quality, unit


def _adjust(q, offsets):
    # Intersect four independently displaced straight lines. Keep the original
    # quad when two neighbours have nearly converged in a grazing view.
    normals = _axes(q)
    start = q+normals*offsets[:, :1]
    end = np.roll(q, -1, axis=0)+normals*offsets[:, 1:]
    tangent = end-start
    basis = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    rhs = np.sum(start*basis, axis=1)
    try:
        corrected = np.linalg.solve(np.stack((basis, np.roll(basis, 1, axis=0)), axis=1),
                                    np.stack((rhs, np.roll(rhs, 1)), axis=1)[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return q
    if not valid(corrected):
        return q
    scale = cv.contourArea(np.float32(corrected))/cv.contourArea(q)
    if not .80 < scale < 1.21 or np.max(np.abs(corrected-q)) > 28:
        return q
    return np.float32(corrected)


def _smooth(items, j):
    """Filter only the residuals in a short window within one visible run."""
    scale = items[j][2]
    window = items[max(0, j-2):j+3]
    values, confidence, units = map(np.array, zip(*window))
    v = values / units[:, None, None]
    strength = np.exp(-.5*(np.arange(len(window))-min(j, 2))**2)[:, None]
    prior = strength*confidence
    med = np.median(v, axis=0)
    v = med+np.clip(v-med, -3., 3.)
    return scale*np.sum(v*prior[:, :, None], axis=0)/strength.sum()


def _support(shape, holes):
    surface = np.zeros((261, 261), np.uint8)
    cv.fillPoly(surface, [np.int32(np.rint(shape*256+2))], 255)
    support = cv.dilate(surface, np.ones((7, 7), np.uint8))
    for hole in holes:
        cv.fillPoly(support, [np.int32(np.rint(np.float32(hole)*256+2))], 0)
    return support > 0


def _lip(frame, corrected):
    """Locate the two top corners of a raised camera cover when present."""
    grid = np.float32(UNIT*[180., 280.]+[4, 24])
    top = layers._plane(frame, corrected, grid, (188, 48)).astype(np.float32)
    b, g, r = cv.split(top)
    ink = cv.GaussianBlur(np.maximum(b, r)-.65*g, (5, 5), 1.)
    score = (ink[4:]-ink[:-4])*np.exp(-((np.arange(44)[:, None]-22)/13.)**2)
    height = []
    for start, stop in ((5, 11), (177, 183)):
        line = score[:, start:stop].mean(1)
        height.append(float(line.argmax()-22) if line.max() > 3 else 0.)
    return height


def _corners(outline, heights):
    """Adapt arcs of the default rounded rectangle to a concave upper edge."""
    result = outline.copy()
    for left, indices, dy in ((True, slice(0, 17), heights[0]), (False, slice(17, 34), heights[1])):
        p = result[indices]
        depth = np.clip(dy, -9., 6.)/280.
        t = np.linspace(0., 1., len(p), dtype=np.float32)
        if left:
            p[:, 0] = t*p[-1, 0]
            p[:, 1] = depth*(1.-t)**2
        else:
            p[:, 0] = 1.-(1.-t)*(1.-p[0, 0])
            p[:, 1] = depth*t*t
    return result


def _stencil(q, corrected, outline, holes, dims, hold):
    poly = compositor.project(outline, corrected)
    x, y, w, h = cv.boundingRect(poly)
    r, b = min(dims[1], x+w+3), min(dims[0], y+h+3)
    x, y = max(0, x-3), max(0, y-3)
    if x >= r or y >= b:
        return []
    mask = np.zeros((b-y, r-x), np.uint8)

    def draw(p, value):
        rel = np.int32(np.round(np.clip((p-[x, y])*16, -1.e7, 1.e7)))
        cv.fillPoly(mask, [rel], value, cv.LINE_AA, shift=4)

    draw(poly, 255)
    for area in holes:
        draw(compositor.project(area, q), 0)
    for (sy, sx), tile in compositor.decoded(hold):
        l, t = max(x, sx.start), max(y, sy.start)
        a, c = min(r, sx.stop), min(b, sy.stop)
        if l < a and t < c:
            region = mask[t-y:c-y, l-x:a-x]
            block = tile[t-sy.start:c-sy.start, l-sx.start:a-sx.start]
            cv.min(region, cv.bitwise_not(block), region)
    return layers._crop_mask(x, y, mask)


def fit(read, d, segments, progress, cancel):
    """Return an independent editable project with separate print and hand tiles.

    read(i) provides an original BGR preview. Only visible frames in the inclusive
    shot ranges are updated. Brush strokes stay separate for reversible editing.
    """
    def check():
        if cancel():
            raise InterruptedError("已取消印刷面精修。")
    check()
    result = deepcopy(d)
    motion = Motion(d)
    shots = [s for s in segments if not s.get("hidden")]
    ids = [[i for i in range(s['start'], s['end']+1) if motion.visible(i)] for s in shots]
    count = sum(map(len, ids))
    if not count:
        return result
    total = 3*count
    prior = 0

    def layer_progress(n, m):
        nonlocal prior
        step = max(1, n*count//max(m, 1))
        if step > prior:
            progress(step, total)
            prior = step

    baked = layers.bake(read, d, shots, layer_progress, cancel, fingers=True, patches=False)
    result['layers'].setdefault('hold', {}).update(baked['hold'])
    plates = result['layers'].setdefault('print', {})
    outline = np.float32(compositor.shape(d))
    holes = d['holes']
    support = _support(outline, holes)
    adaptive = not (d["outline"] or holes or d["inset"]) and d["radius"] > 0
    done = count
    for indices in ids:
        for part in np.split(np.asarray(indices, int), np.flatnonzero(np.diff(indices) != 1)+1):
            samples, sizes, lips = [], [], []
            for idx in part:
                check()
                i = int(idx)
                frame = read(i)
                samples.append(_sample(frame, motion.q[i], support))
                if adaptive:
                    edges, confidence, _ = samples[-1]
                    candidate = _adjust(motion.q[i], edges*confidence[:, None])
                    lips.append(_lip(frame, candidate) if confidence[0] > .6 else [0., 0.])
                if baked["hold"].get(i):
                    # A saturated red print can darken at a grazing angle and
                    # briefly resemble skin. Suppress only a dark, red-on-red
                    # match with no nail or illuminated skin component.
                    hand = compositor.raster(frame, baked["hold"][i])
                    probe = frame[hand>127]
                    if len(probe) and np.percentile(probe[:, 1], 90) < 85:
                        q = motion.q[i]
                        field = layers._plane(frame, q, UNIT*63, (64, 64))
                        blue, green, red = cv.split(field.astype(np.int16))
                        if np.mean((red-green>42) & (green<80) & (red-blue>35)) > .15:
                            baked["hold"][i] = []
                            result["layers"]["hold"][i] = []
                sizes.append(frame.shape[:2])
                done += 1
                progress(done, total)
            use_lip = (len(lips) >= 3 and np.mean(np.min(lips, axis=1) < -1.5) > .5
                       and np.mean(np.max(lips, axis=1) < 3.) > .68)
            for j, idx in enumerate(part):
                check()
                i = int(idx)
                q = motion.q[i]
                measured = _adjust(q, _smooth(samples, j))
                curve = outline
                if use_lip:
                    curve = _corners(outline, np.median(lips[max(0, j-3):j+4], axis=0))
                plates[i] = _stencil(q, measured, curve, holes, sizes[j], baked['hold'].get(i, []))
                done += 1
                progress(done, total)
    result.update(use_plate=True, protect=True, clean=False)
    check()
    return result
