"""Offline planar tracking. All coordinates are image pixels in the caller's frame."""
from __future__ import annotations

import cv2
import numpy as np


_BOX = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
# Approximate normalized layout on the printable panel. Used only to identify
# the constellation and offer an initial selection. User clicks take precedence.
_MARK = np.float32([[.908, .037], [.081, .359], [.482, .609], [.859, .950], [.106, .943]])
_HULL = [1, 0, 3, 4]


def _warp(h, points):
    return cv2.perspectiveTransform(np.float32(points).reshape(1, -1, 2), h)[0]


def _area(q):
    return cv2.contourArea(np.float32(q), oriented=True)


def _shape(q):
    return np.linalg.norm(q - np.roll(q, -1, axis=0), axis=-1)


def _valid(q):
    if not np.isfinite(q).all() or not cv2.isContourConvex(np.float32(q)):
        return False
    e = _shape(q)
    return _area(q) > 125 and e.min() > 5 and np.max(e / np.roll(e, 2)) < 2.3


def _candidates(frame, weak=False):
    """Bright compact marks on a much darker red field, with subpixel centroids."""
    u = max(frame.shape[:2]) / 1920
    g = frame[:, :, 1]
    k = max(7, int(round(13*u))*2+1)
    top = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8))
    threshold, contrast = (61,33) if weak else (78,40)
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8((g > threshold) & (top > contrast)))
    pts = []
    plausible = np.flatnonzero((stats[:, 4] >= max(5, 10*u*u)) &
                               (stats[:, 4] < 1000*u*u + 30))
    if len(plausible) > 1200:
        return np.empty((0, 3))
    for i in plausible:
        x, y, w, h, size = [int(v) for v in stats[i]]
        if not (2 <= min(w,h) and max(w,h) <= max(12, 35*u) and size >= .35*w*h):
            continue
        r = max(2, int(.9*max(w,h)))
        crop = frame[max(0,y-r):y+h+r, max(0,x-r):x+w+r].astype(np.int16)
        b, green, red = cv2.split(crop)
        ring = (red-green > 31) & (green < 105) & (red > 58) & (b*2 >= green)
        if ring.mean() < .56:
            continue
        patch = g[y:y+h,x:x+w]
        if np.max(patch) < (81 if weak else 115):
            continue
        # Weight by green contrast against the unprinted surface.
        weights = np.maximum(0., patch.astype('f') - np.median(green[ring]) - 15.)
        m = cv2.moments(weights)
        if m['m00'] <= 0:
            continue
        cx, cy = x + m['m10']/m['m00'], y + m['m01']/m['m00']
        pts.append((cx, cy, size, float(ring.mean())*np.max(patch)))
    pts.sort(key=lambda p:p[3], reverse=True)
    return np.array([p[:3] for p in pts[:14]], float).reshape(-1, 3)


def _constellation(frame):
    result = _recognize(frame, _candidates(frame))
    if result is None:
        # A sharply tilted panel can make the top mark almost disappear.
        # Still require five independent marks and a plausible red interior.
        fallback = _recognize(frame, _candidates(frame, weak=True))
        if fallback is not None and fallback[0] < .022:
            return fallback
    return result


def _recognize(frame, raw):
    if len(raw) < 5:
        return None
    pts = np.float32(raw[:, :2])
    # Try bottom-left, bottom-right, then top-right. The middle and
    # camera-adjacent marks must agree with the same perspective.
    rank = []
    scale = max(frame.shape[:2])
    for e, bl in enumerate(pts):
        for d, br in enumerate(pts):
            w = br-bl
            length = float(np.linalg.norm(w))
            if length < .032*scale or w[0] < .46*length:
                continue
            for a, tr in enumerate(pts):
                h = br-tr
                height = float(np.linalg.norm(h))
                if not (.7*length < height < 7.6*length and h[1] > .4*height):
                    continue
                area = float(w[0]*h[1]-w[1]*h[0])
                if area < max(.006*scale*scale, .37*height*length):
                    continue
                # Coordinates in an affine approximation of this panel.
                basis = np.array([w,h], dtype='f').T
                z = (pts - br) @ np.linalg.inv(basis).T
                mid = np.flatnonzero((abs(z[:,0]+.49) < .26) & (abs(z[:,1]+.37) < .18))
                left = np.flatnonzero((abs(z[:,0]+1.04) < .4) & (abs(z[:,1]+.64) < .23))
                for l in left:
                    for m in mid:
                        ids = [a,l,m,d,e]
                        if len(set(ids)) < 5:
                            continue
                        sizes = raw[ids,2]
                        if sizes.max() > 4.4*sizes.min():
                            continue
                        dots = pts[ids]
                        mat = cv2.getPerspectiveTransform(_MARK[_HULL], dots[_HULL])
                        residual = np.linalg.norm(_warp(mat, _MARK[2:3])[0]-dots[2])
                        if residual > max(3., length*.046):
                            continue
                        mat = cv2.findHomography(_MARK, dots, 0)[0]
                        if mat is None:
                            continue
                        quad = _warp(mat, _BOX)
                        if not _valid(quad):
                            continue
                        if not .00008 < np.median(sizes) / _area(quad) < .0025:
                            continue
                        # Reject chance alignments on skin, nails, glitter, etc.
                        grid = np.stack(np.meshgrid(np.linspace(.11,.89,6),np.linspace(.41,.87,7)),2)
                        sample = np.int32(np.round(_warp(mat, grid)))
                        x,y = sample.T
                        if x.min()<0 or y.min()<0 or x.max()>=frame.shape[1] or y.max()>=frame.shape[0]:
                            continue
                        blue,green,red = frame[y,x].astype(np.int16).T
                        if ((red-green>30)&(green<105)&(blue*2>=green)).mean() < .65:
                            continue
                        # Prefer consistent mark sizes if a nail highlight also
                        # approximates one of the five expected positions.
                        penalty = .03 * max(0., np.std(np.log(sizes)) - .25)
                        rank.append((residual / length + penalty, quad, dots))
    if not rank:
        return None
    rank.sort(key=lambda x:x[0])
    if len(rank)>1 and rank[1][0]-rank[0][0]<.005:
        return None
    return rank[0]


def detect(frame):
    """Return an initial TL,TR,BR,BL selection for a red five-dot panel or None."""
    result = _constellation(frame)
    return result[1].copy() if result is not None else None


def _travel(before, after):
    """Scale-free frame-to-frame jump and fractional area change."""
    a, b = _area(before), _area(after)
    if min(a,b)<=0:
        return np.inf, np.inf
    dist = np.linalg.norm(before-after, axis=1).mean() / np.sqrt((a+b)*.5)
    return dist, max(a/b,b/a)


def _extent(q, shape):
    x,y = q.T
    return x.max()>0 and y.max()>0 and x.min()<shape[1] and y.min()<shape[0]


def _partial(frame, predicted, relative):
    """Low-confidence continuation from a subset of already identified dots.

    Preserve the predicted perspective at points that have left the image.
    Solving an unconstrained homography from a tiny surviving cluster would
    move the hidden corners by hundreds of pixels.
    """
    if not _valid(predicted):
        return None
    expected = _warp(cv2.getPerspectiveTransform(_BOX,predicted),relative)
    candidates = _candidates(frame,weak=True)
    if len(candidates) < 2:
        return None
    area = _area(predicted)
    unit = np.sqrt(area)
    dists = np.linalg.norm(expected[:,None,:]-candidates[None,:,:2],axis=2)
    plausible = (candidates[:,2] > .000085*area) & (candidates[:,2] < .0025*area)
    dists[:,~plausible] = np.inf
    index = np.argmin(dists,axis=1)
    close = np.min(dists,axis=1) < max(5., .068*unit)
    used = index[close]
    clipped = np.any(expected < 0) or np.any(expected >= frame.shape[1::-1])
    if len(used)<(2 if clipped else 3) or len(np.unique(used))!=len(used):
        return None
    source, target = expected[close],candidates[used,:2]
    offset = target-source
    if np.linalg.norm(offset-offset.mean(axis=0),axis=1).max() > unit*.04:
        return None
    # Damped affine correction relative to the extrapolated plane.
    center = source.mean(axis=0)
    x = (source-center)/unit
    coef = np.linalg.solve(x.T @ x + .009*np.eye(2), x.T @ offset)
    return np.float32(predicted + offset.mean(axis=0) + (predicted-center)/unit @ coef)


class _Texture:
    """Re-register to constant reference pixels, never re-sampling last frame's warp."""
    def __init__(self, frame, quad):
        a = _shape(quad)
        aspect = np.clip((a[0]+a[2]) / (a[1]+a[3]), .4, 2.5)
        self.size = tuple(np.int32([min(640,640*aspect),min(640,640/aspect)]).tolist())
        self.grid = np.float32(_BOX * (np.float32(self.size)-1))
        self.ref = self.patch(frame, quad)
        interior = np.zeros_like(self.ref)
        interior[11:-11,11:-11]=255
        features = cv2.goodFeaturesToTrack(self.ref, 450, .008, 7, mask=interior,
                                           blockSize=5, useHarrisDetector=False)
        self.pts = features.reshape(-1,2) if features is not None else np.empty((0,2),'f')

    def patch(self, frame, q):
        matrix = cv2.getPerspectiveTransform(self.grid, np.float32(q))
        image = cv2.warpPerspective(frame, matrix, self.size,
                                    flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def find(self, frame, guess):
        if len(self.pts)<10 or not _valid(guess):
            return None,0.
        target = self.patch(frame, guess)
        params = dict(winSize=(25,25),maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,22,.015))
        ahead, status, error = cv2.calcOpticalFlowPyrLK(self.ref,target,self.pts,None,**params)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(target,self.ref,ahead,None,**params)
        keep = ((status.ravel() > 0) & (reverse.ravel() > 0) & (error.ravel() < 38)
                & (np.linalg.norm(back-self.pts,axis=1) < 1.6))
        a, b = self.pts[keep], ahead[keep]
        if len(a)<8:
            return None,0.
        h, support = cv2.findHomography(a,b,cv2.RANSAC,2.6, maxIters=1200,confidence=.998)
        if h is None:
            return None,0.
        inside = support.ravel()>0
        n = int(inside.sum())
        if n < 8:
            return None,0.
        patch_area = cv2.contourArea(cv2.convexHull(a[inside])) / np.prod(self.size)
        if patch_area < .12:
            return None,0.
        valid_ratio = n / len(self.pts)
        e = float(np.median(np.linalg.norm(_warp(h,a[inside])-b[inside],axis=1)))
        q = _warp(cv2.getPerspectiveTransform(self.grid,np.float32(guess)) @ h, self.grid)
        if not _valid(q):
            return None,0.
        score = min(1.,min(n/26,1.)*.24 + min(patch_area/.52,1.)*.32 +
                    min(valid_ratio/.58,1.)*.28 + max(0,1-e/2.6)*.16)
        if n<13 or patch_area<.25 or valid_ratio<.22 or n/len(a)<.40:
            score=min(score,.49)
        return q,float(score)


def _frame(read,index,shape=None):
    frame=read(index)
    if (not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.ndim!=3 or
            frame.shape[-1]!=3 or (shape is not None and frame.shape!=shape)):
        raise ValueError(f'第 {index+1} 帧不可用或尺寸发生变化')
    return frame


def _reverse_reader(read, start, reference, check):
    """Decode forward in short blocks to avoid one expensive GOP seek per frame."""
    block_size = max(1, min(32, (96 * 1024 * 1024) // reference.nbytes))
    cache = []

    def previous(index):
        if not cache:
            for i in range(max(start,index-block_size+1), index+1):
                check()
                cache.append(_frame(read, i, reference.shape))
        return cache.pop()

    return previous


def track(read, start, end, anchor, quad, progress, cancel):
    """Bidirectional inclusive-frame tracking, returning (N,4,2) and (N,) floats.

    The anchor is exact, not fitted. Lost frames hold the latest acceptable
    polygon with a low score. Abrupt shot changes stop propagation in that
    direction. read(i) must return an uint8 BGR image in the anchor space.
    """
    if not 0<=start<=anchor<=end:
        raise ValueError('标定帧须在跟踪区间内')
    q0=np.asarray(quad,dtype=np.float32)
    if q0.shape!=(4,2) or not _valid(q0):
        raise ValueError('请依次点击左上、右上、右下、左下四个不同的角点')
    def check():
        if cancel():
            raise InterruptedError('已取消跟踪')
    check()
    ref=_frame(read,anchor)
    if not _extent(q0,ref.shape):
        raise ValueError('四角位于画面外')
    total=end-start+1
    boxes=np.repeat(q0[None],total,axis=0)
    scores=np.zeros(total,dtype=np.float32)
    scores[anchor-start]=1.
    done=1
    progress(done,total)
    check()
    if total==1:
        return boxes,scores
    marker=_constellation(ref)
    surface=None
    relative=None
    if marker is not None:
        _,auto,_=marker
        delta,scale=_travel(q0,auto)
        if delta < .21 and scale < 1.85:
            surface=_warp(cv2.getPerspectiveTransform(auto,_BOX),q0)
            relative=_warp(cv2.getPerspectiveTransform(surface,_BOX),_MARK)
    texture=None
    for direction,stop in ((1,end+1),(-1,start-1)):
        fetch = read if direction == 1 else _reverse_reader(read,start,ref,check)
        last=q0.copy()
        velocity=np.zeros_like(q0)
        gap=0
        stopped=False
        for i in range(anchor+direction,stop,direction):
            check()
            score=0.
            next_box=None
            if not stopped:
                frame=_frame(fetch,i,ref.shape)
                if surface is not None:
                    result=_constellation(frame)
                    if result is not None:
                        residual,auto,_=result
                        next_box=_warp(cv2.getPerspectiveTransform(_BOX,auto),surface)
                        score=max(.48,.997-10*residual)
                    elif not gap:
                        next_box=_partial(frame,last+velocity,relative)
                        if next_box is not None:
                            score=.48
                if next_box is None:
                    if texture is None:
                        texture=_Texture(ref,q0)
                    estimate=last+velocity*.65 if gap==0 else last
                    next_box,score=texture.find(frame,estimate)
                    if next_box is None and gap==0 and np.max(np.abs(velocity))>5:
                        next_box,score=texture.find(frame,last)
                    if surface is not None:
                        score=min(score,.51)
                if next_box is not None and _valid(next_box) and _extent(next_box,ref.shape):
                    shift,scale=_travel(last,next_box)
                    if shift>.275+min(.12,gap*.06) or scale>1.80:
                        stopped=True
                        score=0.
                    else:
                        if shift>.21 or scale>1.5 or gap>0:
                            score=min(score,.5)
                        if 0 < gap <= 2 and shift < .4 and scale < 1.7:
                            # Fill very short, bracketed losses only. Scores
                            # remain below the review threshold.
                            for j in range(1,gap+1):
                                t=j/(gap+1)
                                middle=t*last+(1-t)*next_box
                                if _valid(middle):
                                    boxes[i-start-direction*j]=middle
                                    scores[i-start-direction*j]=.38
                        velocity=(next_box-last)/(1+gap)
                        last=next_box.copy()
                        gap=0
                else:
                    gap+=1
                    score=0.
                    if gap>(7 if surface is not None else 4):
                        stopped=True
            boxes[i-start]=last
            scores[i-start]=score
            done+=1
            progress(done,total)
    check()
    return boxes,scores
