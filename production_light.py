"""Planar relighting for independent templates.

Each stored grayscale PNG stacks two 32 by 48 scalar fields in panel coordinates.
Only these broad, achromatic terms survive. No image or old logo is copied into the
new print. Frame keys are decimal strings so that a JSON round trip is lossless.
"""
from base64 import b64encode, b64decode
from copy import deepcopy
from functools import lru_cache
import struct
from tempfile import SpooledTemporaryFile

import cv2 as cv
import numpy as np

from project import Motion, UNIT

_W, _H = 32, 48
_WORK = (_W*4, _H*4)
_NBYTES = _WORK[0]*_WORK[1]*2
_GRID = UNIT*np.float32([_W, _H]) - .5
_PNG = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' + struct.pack('>II', _W, 2*_H) + b'\x08\x00'
_MAX_TEXT = 8192
cv.setNumThreads(3)


def _encode(field):
    mul, add = cv.split(field)
    codes = np.vstack(((mul-.45)*320., (add+22.)*2.5))
    pixels = np.clip(np.rint(codes), 0, 255).astype(np.uint8)
    ok, data = cv.imencode('.png', pixels, [cv.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError('无法保存壳面光影。')
    return b64encode(data).decode('ascii')


@lru_cache(maxsize=32)
def _decode(text):
    if not isinstance(text, str) or len(text) > _MAX_TEXT:
        raise ValueError('壳面光影数据格式错误，请重新计算光影。')
    try:
        data = b64decode(text, validate=True)
    except ValueError as exc:
        raise ValueError('壳面光影数据错误，请重新计算光影。') from exc
    if not data.startswith(_PNG):
        raise ValueError('壳面光影尺寸或位深错误，请重新计算光影。')
    codes = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_UNCHANGED)
    if codes is None or codes.shape != (_H*2, _W):
        raise ValueError('无法读取光影图，请重新计算光影。')
    raw = codes.astype('f')
    return cv.merge((raw[:_H]/320. + .45, raw[_H:]*.4 - 22.))


def field_at(d, frame):
    """Frame can also be a half-integer for the optical-flow in-between."""
    if frame is None or not d.get('relight', False):
        return None
    maps = d.get('lightmaps')
    if not maps:
        return None
    i = int(frame)
    left = maps.get(str(i))
    if frame == i:
        return _decode(left) if left else None
    right = maps.get(str(i+1))
    if not (left and right):
        return None
    return cv.addWeighted(_decode(left), 1-(frame-i), _decode(right), frame-i, 0)


def _surface(frame, index, d, q):
    # Reuse the final print mask including holes, plate mattes and user strokes.
    # Local import avoids a compositor/lighting module initialization cycle.
    from compositor import region
    area = region(frame, index, d, q)
    if area is None:
        return None
    roi, mask, x, y = area
    if min(mask.shape) < 6:
        return None
    dst = UNIT*np.float32(_WORK) - .5
    rel = np.float32(q - [x,y])
    trans = cv.getPerspectiveTransform(rel, dst)
    weight = cv.warpPerspective(mask, trans, _WORK)
    # Discard the recess, the bumper and the halo around the hand. Edges are
    # modeled independently at render time in the destination image.
    inner = cv.erode(np.uint8(weight > 216), np.ones((9,9), np.uint8),
                     borderType=cv.BORDER_CONSTANT, borderValue=0)
    if cv.countNonZero(inner) < 125:
        return None
    lum = cv.cvtColor(frame[roi], cv.COLOR_BGR2GRAY)
    # Average several samples per rectified pixel to suppress old halftone aliasing.
    hi = _WORK[0]*2, _WORK[1]*2
    large = cv.warpPerspective(lum, cv.getPerspectiveTransform(rel, UNIT*np.float32(hi)-.5), hi)
    gray = cv.resize(large, _WORK, interpolation=cv.INTER_AREA)
    return np.stack((gray, inner))


def _low(value):
    reduced = cv.resize(value, (_W,_H), interpolation=cv.INTER_AREA)
    # Keep broad variations only. The blur is in panel space independent of
    # preview, full-resolution export or camera magnification.
    return cv.GaussianBlur(reduced, (0,0), 4.45, sigmaY=4.1, borderType=cv.BORDER_REPLICATE)


def _ref(samples):
    stack = np.asarray(samples)
    # Mask invalid pixels in the stack, then take the per-pixel temporal median.
    # An all-invalid part has zero weight, so its numerical placeholder is harmless.
    support = stack[:,1].sum(axis=0, dtype=np.int32)
    values = np.where(stack[:,1], stack[:,0], 255)
    values.sort(axis=0)
    refs = np.take_along_axis(values, (support//2)[None], axis=0)[0]
    return refs.astype('f'), (support >= max(1, len(stack)//5))


def _lighting(ref, now):
    """Affine estimate in luminance space from local contrast and local mean.

    Contrast loss under glare adds neutral reflected light. Low-contrast shells use
    a gain anchored by the panel's own median rather than dividing by noise.
    """
    anchor, reliable = ref
    luminance = now[0].astype('f')
    weight = (now[1]*reliable).astype('f')
    if cv.countNonZero(weight)<96:
        return None
    # Reject isolated residuals (dust, moving fingers, registration errors).
    delta = luminance - anchor
    common = np.median(delta[weight>0])
    resid = np.abs(delta-common)
    weight *= np.clip(1.65 - resid/115., .04, 1.)
    support = _low(weight)
    inv = 1./np.maximum(support, .0001)

    def stats(image):
        mean = _low(image*weight)*inv
        sd = np.sqrt(np.maximum(0., _low((image*image)*weight)*inv - mean*mean))
        return mean, sd

    x, sx = stats(anchor)
    y, sy = stats(luminance)
    good = support > max(.035, float(support.max())*.18)
    if not good.any():
        return None
    # Ratios are unreliable in flat white, black and saturated color fields.
    contrast = np.clip((sy+11.)/(sx+11.), .48, 1.12)
    textured = np.clip((sx-6.)/20.,0.,1.)
    exposure = np.clip((y+55.)/(x+55.), .77, 1.15)
    flat = 1.+.51*(exposure-1.)
    k = textured*contrast + (1.-textured)*flat
    ratio = np.clip(.74*k + .26*np.median(k[good]), .55, 1.09)
    gain = .965*(.69*ratio+.31)
    lift = .69*np.clip(y-x*ratio,-21.,97.)+1.5
    # Protect pale artwork from blowout. Isolated highlights may raise the
    # black point but cannot replace the texture under them.
    gain = np.minimum(gain, (251.-lift)/250.)
    # Shrink unsupported areas toward the global estimate rather than black.
    confidence = np.clip(support/.18,0.,1.)
    def stabilize(field):
        median = np.median(field[good])
        return np.float32(median + (field-median)*confidence)
    return cv.merge((stabilize(gain),stabilize(lift)))


def _smooth(frames, fields, target, check):
    """Small symmetric temporal kernel. Never blend through an unavailable frame."""
    kernel = (.37, .24, .075)
    for j, i in enumerate(frames):
        check()
        if fields[j] is None:
            continue
        mass = kernel[0]
        value = fields[j]*mass
        for direction in (1,-1):
            for n, coeff in enumerate(kernel[1:],1):
                k = j + direction*n
                if not 0<=k<len(fields) or frames[k]!=i+direction*n or fields[k] is None:
                    break
                value += coeff*fields[k]
                mass += coeff
        target[str(i)] = _encode(value/mass)


def bake_light(read,d,segments,progress,cancel):
    """Bake independent segment light fields. The input is never mutated."""
    def check():
        if cancel():
            raise InterruptedError('已取消壳面光影计算。')
    check()
    result = deepcopy(d)
    maps = result.setdefault('lightmaps',{})
    motion = Motion(d)
    plan = [(s['start'],s['end']) for s in segments]
    if any(a<0 or a>b for a,b in plan):
        raise ValueError('光影计算区间错误。')
    total = sum(b-a+1 for a,b in plan)
    done = 0
    for a,b in plan:
        check()
        frames = []
        # Bound RAM during a long take. Each rectified exposure is 48 KiB, and
        # entries are dropped at the end of the current shot, even on cancel.
        with SpooledTemporaryFile(max_size=48*1024*1024) as scratch:
            for i in range(a,b+1):
                check()
                maps.pop(str(i), None)
                if motion.visible(i):
                    surface = _surface(read(i), i, d, motion.q[i])
                    if surface is not None:
                        frames.append(i)
                        scratch.write(memoryview(surface))
                progress(done+int((i-a+1)*.82),total)
            if frames:
                def sample(j):
                    check()
                    scratch.seek(j*_NBYTES)
                    return np.frombuffer(scratch.read(_NBYTES),np.uint8).reshape(2,_WORK[1],_WORK[0])
                ids = np.linspace(0,len(frames)-1,min(21,len(frames))).round().astype(int)
                ref = _ref([sample(j) for j in ids])
                fields = []
                for j in range(len(frames)):
                    fields.append(_lighting(ref,sample(j)))
                    progress(done+int((b-a+1)*(.82+.17*(j+1)/len(frames))),total)
                _smooth(frames,fields,maps,check)
        done += b-a+1
        progress(done,total)
        check()
    if maps:
        result['relight'] = True
    return result


def apply(paint, panel_mask, quad, field):
    """Light the insert only. Shadow lengths scale with projected shell width.

    The panel mask is independent of artwork alpha, so a transparent logo never
    acquires a fake edge shadow around its letters.
    """
    h,w = panel_mask.shape
    rel = np.float32(quad)
    transform = cv.getPerspectiveTransform(_GRID, rel)
    # For large exports the smooth photometric field can be enlarged cheaply.
    # Contact shadows are always evaluated at the requested resolution.
    sh = min(1., 480/max(h,w))
    if sh < 1.:
        tw, th = max(1,round(w*sh)), max(1,round(h*sh))
        small = (rel+.5)*np.float32([tw/w,th/h])-.5
        mapped = cv.warpPerspective(field, cv.getPerspectiveTransform(_GRID,small),
                                    (tw,th), borderMode=cv.BORDER_REPLICATE)
        mapped = cv.resize(mapped,(w,h))
    else:
        mapped = cv.warpPerspective(field,transform,(w,h),borderMode=cv.BORDER_REPLICATE)
    gain,lift = cv.split(mapped)
    del mapped
    side = (np.linalg.norm(rel[3]-rel[0])+np.linalg.norm(rel[2]-rel[1]))*.5
    width = max(1., cv.contourArea(rel)/max(side,1.))
    distance = cv.distanceTransform(np.uint8(panel_mask>115),cv.DIST_L2,3)
    # The broad lip and sharp contact term use different physical scales.
    strength = min(1., width/42.)
    shade = 1. - (.265*strength)*np.exp(distance/(-.010*width)) - (.095*strength)*np.exp(distance/(-.034*width))
    gain *= shade
    lift *= shade
    result = np.empty_like(paint)
    for k in range(3):
        work = cv.multiply(paint[:,:,k],gain,dtype=cv.CV_32F)
        result[:,:,k] = cv.add(work,lift,dtype=cv.CV_8U)
    return result

