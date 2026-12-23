"""Classical mattes for a plain marked case on a diffuse backdrop.

All coordinates are image pixels. All functions are pure, read only the BGR
image and geometric / key inputs, and return arrays at the input resolution.
No per-template samples, weights or imported tracking data are required.
"""
import cv2 as cv
import numpy as np


def _crop(frame, quad):
    q = np.asarray(quad, np.float32).reshape(4, 2)
    if not np.isfinite(q).all() or abs(cv.contourArea(q)) < 16:
        return None
    h, w = frame.shape[:2]
    x, y, sw, sh = cv.boundingRect(q)
    x1, y1 = max(0, x-8), max(0, y-8)
    x2, y2 = min(w, x+sw+8), min(h, y+sh+8)
    if x2 <= x1 or y2 <= y1:
        return None
    s = np.s_[y1:y2, x1:x2]
    q = q - np.array([x1,y1], np.float32)
    inside = np.zeros((y2-y1, x2-x1), np.uint8)
    cv.fillConvexPoly(inside, np.rint(q).astype(np.int32), 255)
    # The middle third of the panel is normally clear of camera and fingers.
    patch = np.zeros_like(inside)
    cv.fillConvexPoly(patch, np.rint(q.mean(0) + .34*(q-q.mean(0))).astype(np.int32), 255)
    samples = frame[s][::5, ::5][patch[::5, ::5] > 0]
    if len(samples) < 10:
        samples = frame[s][::5, ::5][inside[::5, ::5] > 0]
    if len(samples) < 3:
        return None
    scale = max(.15, np.sqrt(abs(cv.contourArea(q))/2.) / 400.)
    return s, inside, np.median(samples, 0), scale


def _finger_mask(roi, inside, base, scale):
    b0,g0,r0 = map(float,base)
    b,g,r = cv.split(cv.GaussianBlur(roi,(3,3),.7))
    gray = cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    if r0 - g0 > 38 and r0 - b0 > 24:
        # Burgundy blanks are normally much less green than skin or nails.
        # Use a ratio as well as a minimum intensity so the criterion stays
        # stable through the lighter parts of a tilt or a passing shadow.
        ratio = float(np.clip(g0 / max(r0,1.) + .145, .44, .64))
        nail = (g.astype('f') > ratio*r) & (r > 90) & (g > 48)
        nail &= (r.astype('i2') > g.astype('i2')+6) | (gray > 151)
    else:
        # A neutral/other solid panel calls for a skin-colour seed. Keep only
        # attached nearby specular nails that differ from the panel.
        y,cr,cb = cv.split(cv.cvtColor(roi,cv.COLOR_BGR2YCrCb))
        skin = (cr>139)&(cb<136)&(r>85)&(cr<196)&(cb>73)
        contrast = cv.absdiff(roi,tuple(map(float,base)))
        dist = cv.max(cv.max(contrast[:,:,0],contrast[:,:,1]),contrast[:,:,2])
        attach = cv.dilate(skin.astype('uint8'),np.ones((17,17),'uint8'))
        nail = (skin | ((gray>155)&(attach>0))) & (dist>27)
    binary = cv.medianBlur(nail.astype(np.uint8)*255, 3)
    binary = cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((3,3), np.uint8))
    binary = cv.bitwise_and(binary,inside)
    edges = cv.subtract(inside,cv.erode(inside,np.ones((9,9),'uint8'),borderValue=0))
    result = np.zeros_like(binary)
    for cont in cv.findContours(binary,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        if cv.contourArea(cont) < max(12,500*scale*scale):
            continue
        xy = cont.reshape(-1,2)
        if edges[xy[:,1],xy[:,0]].any():
            cv.drawContours(result,[cont],0,255,-1)
    return cv.GaussianBlur(result,(5,5),.9)


def holdout(frame, quad):
    """Opacity of the fingers in front of the print, not the printable area."""
    mask = np.zeros(frame.shape[:2], np.uint8)
    bounds = _crop(frame,quad)
    if bounds is not None:
        s, interior, color, scale = bounds
        mask[s] = _finger_mask(frame[s],interior,color,scale)
    return mask


def clean(frame, quad):
    """Remove only small isolated bright tracking dots on the blank surface."""
    result = frame.copy()
    bounds = _crop(frame,quad)
    if bounds is None:
        return result
    s, interior, color, scale = bounds
    roi = frame[s]
    gray = cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    b0,g0,r0 = map(float,color)
    panel = .114*b0+.587*g0+.299*r0
    if panel>208:
        return result
    bright = cv.threshold(gray, min(235,max(104,panel+47)),255,cv.THRESH_BINARY)[1]
    bright = cv.bitwise_and(bright,interior)
    protect = _finger_mask(roi,interior,color,scale)
    mask = np.zeros_like(gray)
    pix = max(2, int(round(4*scale)))
    to_uv = cv.getPerspectiveTransform(
        np.float32(quad).reshape(4,2) - np.float32([s[1].start,s[0].start]),
        np.float32([[0,0],[1,0],[1,1],[0,1]]))
    for cont in cv.findContours(bright,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv.boundingRect(cont)
        if min(w,h) < max(2,3*scale) or max(w,h)>max(8,29*scale):
            continue
        if cv.contourArea(cont) < .25*w*h or max(w,h)>3.8*min(w,h):
            continue
        sx,sy = x+w//2,y+h//2
        u,v = cv.perspectiveTransform(np.float32([[[sx,sy]]]),to_uv)[0,0]
        # Guard the camera area against filling isolated ring reflections.
        if (u < .63 and v < .285) or protect[sy,sx]>10:
            continue
        ring=np.s_[max(0,y-pix):y+h+pix,max(0,x-pix):x+w+pix]
        mean = np.median(roi[ring].reshape(-1,3),0)
        if np.linalg.norm(color-mean)>51:
            continue
        cv.drawContours(mask,[cont],0,255,-1)
    if mask.any():
        dil=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*pix+1,2*pix+1))
        mask=cv.dilate(mask,dil)
        mask[protect>10]=0
        # Fill each isolated mark from the surrounding panel only. A normal
        # unmasked inpaint can pull peach colours in from a nearby finger.
        for contour in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h = cv.boundingRect(contour)
            pad = 2*pix+3
            patch = np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
            pixels = roi[patch].astype(np.float32)
            target = mask[patch] > 0
            source = (~target) & (protect[patch] < 10) & (interior[patch] != 0)
            if source.sum() < 5:
                continue
            local = np.median(pixels[source],axis=0)
            valid = source & (np.max(np.abs(pixels-local),axis=2)<30)
            if valid.sum() < 5:
                continue
            sigma = max(1.5, .28 * max(w,h))
            weights = valid.astype(np.float32)
            norm = cv.GaussianBlur(weights,(0,0),sigma)
            mixed = cv.GaussianBlur(pixels*weights[:,:,None],(0,0),sigma)
            fill = mixed / np.maximum(norm[:,:,None],1e-6)
            dest = result[s][patch]
            dest[target] = np.clip(np.rint(fill[target]),0,255).astype(np.uint8)
    return result


def foreground(frame, key=None, tolerance=40):
    """Return foreground opacity for a fairly uniform green/grey background.

    key is the user's sampled BGR triplet. None automatically samples the
    background along the border. Larger tolerance removes more of the picture.
    """
    h,w = frame.shape[:2]
    tolerance=float(np.clip(tolerance,0,100))
    small=cv.resize(frame,(96,144),interpolation=cv.INTER_AREA)
    rim=np.concatenate([small[:8].reshape(-1,3),small[:, :4].reshape(-1,3),
                        small[:,-4:].reshape(-1,3)],axis=0)
    chroma=cv.cvtColor(rim.reshape(-1,1,3),cv.COLOR_BGR2YCrCb).reshape(-1,3)
    edge_key = np.median(chroma,axis=0)
    if key is None:
        y0,cr0,cb0=edge_key
    else:
        triplet=np.asarray(key).clip(0,255).astype('uint8').reshape(1,1,3)
        sampled = cv.cvtColor(triplet,cv.COLOR_BGR2YCrCb)[0,0].astype('f')
        # A picked key should survive minor colour-temperature changes across
        # shots. Never override a user sample with a different backdrop.
        delta = np.abs(edge_key - sampled)
        if delta[0] < 75 and max(delta[1:]) < 22:
            sampled += min(.5, tolerance / 80.) * (edge_key - sampled)
        y0,cr0,cb0 = sampled
    y,cr,cb=cv.split(cv.cvtColor(cv.GaussianBlur(frame,(3,3),.72),cv.COLOR_BGR2YCrCb))
    dy=cv.absdiff(y,float(y0))
    dc=cv.absdiff(cr,float(cr0))
    db=cv.absdiff(cb,float(cb0))
    # A diffuse screen has considerable brightness variation but little
    # chromatic variation. Bound luma deviation to keep black camera lenses.
    distance=cv.max(dc,cv.convertScaleAbs(db,alpha=.88))
    distance=cv.max(distance,cv.convertScaleAbs(dy,alpha=.16))
    # Exclude genuinely dark material and textured jewellery from a pale key.
    if y0 > 80:
        dark = cv.subtract(float(min(y0*.65,83)),y)
        distance = cv.max(distance, dark)
    texture = cv.absdiff(y,cv.blur(y,(9,9)))
    texture = cv.convertScaleAbs(texture, alpha=.94)
    distance = cv.max(distance,texture)
    threshold=6.+.27*tolerance
    hard=cv.threshold(distance,threshold,255,cv.THRESH_BINARY)[1]
    if min(h,w) >= 128:
        # Exclude the dark one-pixel seam left by some mobile video crops.
        hard[:2] = hard[2]
        hard[-2:] = hard[-3]
        hard[:,:2] = hard[:,2:3]
        hard[:,-2:] = hard[:,-3:-2]
    hard=cv.medianBlur(hard,5)
    hard=cv.morphologyEx(hard,cv.MORPH_CLOSE,np.ones((9,9),'uint8'))
    clean_mask=np.zeros_like(hard)
    contours,tree=cv.findContours(hard,cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
    min_area=max(5,h*w*.00015)
    for idx,cont in enumerate(contours):
        if tree[0,idx,3]<0 and cv.contourArea(cont)>min_area:
            cv.drawContours(clean_mask,[cont],0,255,-1)
    for idx,cont in enumerate(contours):
        if tree[0,idx,3]>=0 and cv.contourArea(cont)>min_area:
            cv.drawContours(clean_mask,[cont],0,0,-1)
            cv.drawContours(clean_mask,[cont],0,255,1)
    # Shift the half-opacity point just inside the subject to limit key spill.
    if min(h,w) > 640:
        inset = cv.erode(clean_mask, cv.getStructuringElement(cv.MORPH_CROSS,(3,3)))
        clean_mask = cv.addWeighted(inset,.72,clean_mask,.28,0)
    return cv.GaussianBlur(clean_mask,(5,5),1.)




