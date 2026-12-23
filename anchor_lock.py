"""Bounded, fixed-template drift correction for continuous solved intervals."""
from bisect import bisect_left
from functools import lru_cache

import cv2 as cv
import numpy as np

from project import UNIT, valid

cv.setNumThreads(3)

_DIMS = np.float32((208, 324))
_GRID = UNIT*_DIMS+12
_SIZE = (232, 348)
_OPTS = dict(winSize=(21, 21), maxLevel=2,
             criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 22, .018))


def _surface(frame, q):
    """Separate neutral reflections from the fixed printed structure."""
    patch = cv.warpPerspective(frame, cv.getPerspectiveTransform(q, _GRID), _SIZE)
    lum = cv.transform(patch, np.float32([[.28, .38, .34]])).astype('f')
    a = cv.GaussianBlur(lum, (3, 3), .56)
    m = cv.GaussianBlur(a, (0, 0), 5.25)
    sd = np.sqrt(np.maximum(0., cv.GaussianBlur(a*a, (0, 0), 5.25)-m*m))
    return np.uint8(np.clip(127 + 48*(a-m)/(sd+6.), 0, 255))


def _project(matrix, xy):
    return cv.perspectiveTransform(np.float32(xy)[None], matrix)[0]


def _span(q):
    lengths = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
    return 2*cv.contourArea(q)/max(1., *(lengths[:2]+lengths[2:]))


def _agreement(a, b, H):
    """Check 6x8 cells independently of the feature consensus."""
    warp = cv.warpPerspective(b, H, _SIZE, flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    def cells(image):
        p = image[30:318:2,26:206:2].astype('f')
        patches = p.reshape(8,18,6,15).transpose(0,2,1,3).reshape(48,-1)
        patches -= patches.mean(axis=1,keepdims=True)
        norm = np.linalg.norm(patches,axis=1)
        return patches/np.maximum(norm[:,None],1.), norm
    u, contrast = cells(a)
    v, _ = cells(warp)
    ok = contrast>151
    if ok.sum()<10:
        return 0.
    corr = (u[ok]*v[ok]).sum(axis=1)
    return float(np.mean(np.clip((corr-.14)/.57,0.,1.)))


class _Template:
    def __init__(self, frame, q):
        self.a = _surface(frame,q)
        mask = np.zeros_like(self.a)
        mask[29:-29,25:-25] = 255
        self.p = cv.goodFeaturesToTrack(self.a,400,.004,5,mask=mask,blockSize=5)

    def match(self,b):
        if self.p is None or len(self.p)<18:
            return None
        z, ok, error = cv.calcOpticalFlowPyrLK(self.a,b,self.p,None,**_OPTS)
        rev, back, _ = cv.calcOpticalFlowPyrLK(b,self.a,z,None,**_OPTS)
        keep = ((ok*back>0) & (error<31) & (np.linalg.norm(self.p-rev,axis=-1)<1.3))
        src, target = self.p[keep], z[keep]
        if len(src)<15:
            return None
        H, support = cv.findHomography(src,target,cv.RANSAC,1.95,maxIters=500)
        if H is None:
            return None
        take = support.reshape(-1)>0
        n = int(take.sum())
        spread = cv.contourArea(cv.convexHull(src[take]))/cv.contourArea(_GRID)
        if n<14 or n<.45*len(src) or spread<.2:
            return None
        p, dest = src[take], target[take]
        residual = np.linalg.norm(_project(H,p)-dest,axis=1)
        err = np.median(residual)
        if err>.98:
            return None
        delta = _project(H,_GRID)-_GRID
        if np.abs(delta/_DIMS).max()>.215:
            return None
        corr = _agreement(self.a,b,H)
        if corr<.33:
            return None
        quality = min(1., n/54, spread/.44, n/len(self.p)/.26, corr/.75, .63/max(err,.1))
        return delta,quality,corr


def _filter(displacements, quality, pinned):
    """Smooth only offsets in UV coordinates, never smooth the tracked motion."""
    m = np.asarray(displacements).reshape(-1,8)
    w = np.asarray(quality,dtype=float).copy()
    if not np.any(w>0):
        return m.reshape(-1,4,2)
    # Short measurement gaps inherit an interpolated bias; long unsupported
    # stretches fade back to the original solution. Never cross a gap in solved.
    nz = np.flatnonzero(w>0)
    for a,b in zip(nz,nz[1:]):
        if 1 < b-a <= 7:
            t = np.arange(1,b-a)/(b-a)
            m[a+1:b] = m[a]+t[:,None]*(m[b]-m[a])
            w[a+1:b] = .26*min(w[a],w[b])
    w[pinned] = 18.
    def average(vals,weights):
        def low(x):
            return cv.GaussianBlur(x,(1,11),sigmaX=0,sigmaY=1.58,borderType=cv.BORDER_REPLICATE)
        return low(vals*weights[:,None])/np.maximum(low(weights[:,None]),.23)
    first = average(m,w)
    dev = np.max(np.linalg.norm((m-first).reshape(-1,4,2),axis=2),axis=1)
    robust = w/(1.+(dev/4.)**2)
    robust[pinned] = w[pinned]
    smooth = average(m,robust)
    smooth[pinned] = 0.
    return smooth.reshape(-1,4,2)


def _eligible(q):
    return valid(q) and _span(q)>=42 and cv.contourArea(q)<7.*_span(q)**2


def stabilize(read,solved,anchors,progress,cancel):
    """Correct drift without filling missing, disconnected or edge-on intervals.

    Input and output store original image pixel coordinates in TL, TR, BR, BL order.
    User anchors are hard constraints. No change to the caller's dictionaries.
    """
    def check():
        if cancel():
            raise InterruptedError('已取消锚点校准。')
    check()
    out=dict(solved)
    total=len(solved)
    done=0
    runs=[]
    for i in sorted(solved):
        q,s=solved[i]
        if i in anchors:
            out[i]=(np.float32(anchors[i]).copy(),1.)
        elif s<=0 or not valid(q):
            done+=1
            continue
        if not runs or runs[-1][-1]+1!=i:
            runs.append([])
        runs[-1].append(i)

    @lru_cache(maxsize=4)
    def reference(key):
        check()
        return _Template(read(key),np.float32(anchors[key]))

    for run in runs:
        keys=[i for i in run if i in anchors and _eligible(np.float32(anchors[i]))]
        if not keys:
            done+=len(run)
            progress(done,total)
            check()
            continue
        offsets=np.zeros((len(run),4,2))
        votes=np.zeros(len(run))
        pinned=np.zeros(len(run),bool)
        trusted=np.zeros(len(run),bool)
        confidence=np.zeros(len(run))
        textured=np.zeros(len(run),bool)
        for j,i in enumerate(run):
            check()
            done+=1
            progress(done,total)
            check()
            q,score = out[i]
            q=np.float32(q)
            if i in anchors:
                votes[j]=1.
                pinned[j]=True
                confidence[j]=1.
                continue
            if not _eligible(q):
                continue
            k=bisect_left(keys,i)
            near=keys[max(0,k-1):k+1]
            order=sorted(near,key=lambda a:abs(a-i))
            # Decode the reference before the source. The latter can then be
            # read in a single forward pass using the ordinary video reader.
            templates=[reference(key) for key in order]
            textured[j]=any(t.p is not None and len(t.p)>=45 for t in templates)
            current=_surface(read(i),q)
            hits=[]
            for key,tpl in zip(order,templates):
                hit=tpl.match(current)
                if hit is None:
                    continue
                off,qual,corr=hit
                weight=qual/max(1,abs(key-i))
                hits.append((off,qual,corr,weight))
            if hits:
                blend=sum(a[3] for a in hits)
                offsets[j]=sum(a[0]*a[3] for a in hits)/blend
                votes[j]=max(a[1] for a in hits)
                trusted[j]=any(a[1]>.75 and a[2]>.70 for a in hits)
                confidence[j]=max(a[2] for a in hits)
        correction=_filter(offsets,votes,pinned)
        for j,i in enumerate(run):
            check()
            q,score=out[i]
            if i in anchors:
                continue
            q=np.float32(q)
            if not _eligible(q):
                out[i]=(q,min(score,.46))
                continue
            # Retain uncertain baselines for manual edits. A surface traced
            # across a side-on rotation must match both the key and current
            # texture before it can be treated as trustworthy again.
            neighborhood=confidence[max(0,j-2):j+3]
            if textured[j] and (confidence[j]<.51 or np.median(neighborhood)<.58):
                score=min(score,.48)
                out[i]=(q,score)
            if not votes[j] and not np.any(correction[j]):
                continue
            p=_project(cv.getPerspectiveTransform(_GRID,np.float32(q)),_GRID+correction[j])
            if not valid(p):
                continue
            ratio=cv.contourArea(p)/cv.contourArea(np.float32(q))
            if ratio<.69 or ratio>1.43:
                continue
            # New confidence requires both a distributed image match and
            # corroboration from nearby frames. Interpolation alone is never proof.
            if trusted[j] and trusted[max(0,j-2):j+3].sum()>=3:
                disagreement=np.linalg.norm(offsets[j]-correction[j],axis=1).max()
                if disagreement<3.:
                    score=max(score,.6+.3*votes[j])
            out[i]=(p,float(score))
    if not total or done>sum(map(len,runs)):
        progress(total,total)
    check()
    return out

