"""Perspective texture lookup and independently adjustable masks."""
from PIL import Image, ImageOps
import cv2 as cv
import numpy as np
from project import UNIT, Motion
import matte
import production_light

cv.setNumThreads(3)
def load(path, size=None):
    with Image.open(path) as source:
        img=ImageOps.exif_transpose(source).convert('RGBA')
        if size:
            img=ImageOps.fit(img,size,Image.Resampling.LANCZOS)
        else:
            img.thumbnail((3840,3840),Image.Resampling.LANCZOS)
        return cv.cvtColor(np.asarray(img),cv.COLOR_RGBA2BGRA)

def rounded(x,y,w,h,rx,ry):
    rx=min(rx,w/2)
    ry=min(ry,h/2)
    if not rx or not ry:
        return UNIT*[w,h]+[x,y]
    coords=[]
    for a,cx,cy in [(-180,x+rx,y+ry),(-90,x+w-rx,y+ry),(0,x+w-rx,y+h-ry),(90,x+rx,y+h-ry)]:
        t=np.radians(np.linspace(a,a+90,17))
        coords.extend(np.stack([cx+rx*np.cos(t),cy+ry*np.sin(t)],1))
    return np.float32(coords)

def shape(d):
    if d['outline']:
        return np.float32(d['outline'])
    inset=d['inset']/100
    r=d['radius']/100
    scale=100/d['ratio']
    return rounded(inset,inset*scale,1-2*inset,1-2*inset*scale,r,r*scale)

def camera():
    # A starting outline for a large camera island in the top left corner.
    return rounded(-.20,-.13,.91,.475,.225,.114).round(6).tolist()

def project(points,q,inverse=False):
    m=cv.getPerspectiveTransform(UNIT,np.float32(q))
    if inverse:m=np.linalg.inv(m)
    return cv.perspectiveTransform(np.float32(points)[None,:,:],m)[0]

def paths(d,q):
    return [] if q is None else [project(p,q) for p in [shape(d),*d['holes']]]

def composite(base,paint,mask):
    y,x=np.nonzero(cv.inRange(mask,1,254))
    if len(y):
        a=mask[y,x,None].astype('f')/255.
        mixed=np.rint(base[y,x]*(1-a)+paint[y,x]*a).astype('uint8')
    cv.copyTo(paint,mask,base)
    if len(y):base[y,x]=mixed
    return base

def mark_strokes(keep,strokes,x,y):
    for op,pts,r in strokes:
        p=np.int32(np.rint(np.asarray(pts)-[x,y]))
        value={'hide':255,'show':0,'erase':127}[op]
        cv.polylines(keep,[p],False,value,2*r)
        for c in [p[0],p[-1]]:
            cv.circle(keep,tuple(c),r,value,-1)

def tiles(d,kind,i):
    return d.get('layers',{}).get(kind,{}).get(i)

def decoded(items):
    for x,y,buf in items:
        tile=cv.imdecode(np.frombuffer(buf,np.uint8),cv.IMREAD_UNCHANGED)
        if tile is None:raise ValueError('PNG 图层解码失败，请检查模板。')
        h,w=tile.shape[:2]
        yield np.s_[y:y+h,x:x+w],tile

def raster(frame,items,rgba=False):
    a=np.zeros((*frame.shape[:2],4) if rgba else frame.shape[:2],np.uint8)
    for roi,chunk in decoded(items):
        if rgba:cv.copyTo(chunk,chunk[:,:,3],a[roi])
        else:cv.max(a[roi],chunk,a[roi])
    return a

def foreground(frame,i,d):
    items=tiles(d,'fg',i) if d.get('use_fg',True) else None
    if items is not None:return raster(frame,items)
    return matte.foreground(frame,d['key'],d['tolerance'])

def repair(frame,i,d,q):
    if not d['clean']:return None
    items=tiles(d,'patch',i)
    if items is not None:return raster(frame,items,True) if items else None
    if q is None:return None
    filled=matte.clean(frame,q)
    alpha=cv.bitwise_not(cv.inRange(cv.absdiff(frame,filled),(0,0,0),(0,0,0)))
    if not cv.countNonZero(alpha):return None
    result=cv.cvtColor(filled,cv.COLOR_BGR2BGRA)
    result[:,:,3]=alpha
    return result

def region(frame,i,d,q):
    h,w=frame.shape[:2]
    baked=tiles(d,'print',i) if d.get('use_plate',True) else None
    if baked is not None:
        surface=raster(frame,baked)
        x0,y0,x1,y1=cv.boundingRect(surface)
        if x1==0:return None
    else:
        polys=paths(d,q)
        x0,y0,x1,y1=cv.boundingRect(np.float32(polys[0]))
    x,y=max(x0-10,0),max(y0-10,0)
    b,r=min(y0+y1+10,h),min(x0+x1+10,w)
    if b<=y or r<=x:return None
    roi=np.s_[y:b,x:r]
    if baked is not None:
        mask=surface[roi].copy()
        if i in d['strokes']:
            brush=np.full_like(mask,127)
            mark_strokes(brush,d['strokes'][i],x,y)
            mask[brush==255]=0
            mask[brush==0]=255
    else:
        mask=np.zeros((b-y,r-x),np.uint8)
        for k,p in enumerate(polys):
            rel=np.int32(np.round(np.clip((p-[x,y])*16,-1e7,1e7)))
            cv.fillPoly(mask,[rel],255 if k==0 else 0,lineType=cv.LINE_AA,shift=4)
        hold=np.zeros_like(mask)
        if d['protect']:
            items=tiles(d,'hold',i)
            hold=(raster(frame,items) if items is not None else matte.holdout(frame,q))[roi].copy()
        if i in d['strokes']:
            strokes=np.full_like(mask,127)
            mark_strokes(strokes,d['strokes'][i],x,y)
            cv.copyTo(strokes,cv.compare(strokes,127,cv.CMP_NE),hold)
        mask=cv.min(mask,cv.bitwise_not(hold))
    feather=d['feather']
    if feather:
        mask=cv.GaussianBlur(mask,(2*feather+1,)*2,feather*.57)
    return roi,mask,x,y

def cropped(art,d):
    # Cropping is calculated in normalized artwork coordinates, without downsampling.
    h,w=art.shape[:2]
    ratio=d['ratio']/100
    cw=min(w,h/ratio)*100/d['zoom']
    ch=cw*ratio
    return np.float32((UNIT-.5)*[cw,ch]+[(w-1)/2-cw*d['dx']/100,(h-1)/2-ch*d['dy']/100])

def light_print(paint,base,alpha):
    """Transfer broad variations only, keeping letters and line art intact."""
    h,w=alpha.shape
    dims=(max(8,round(w/9)),max(8,round(h/9)))
    ink=cv.resize(alpha,dims,interpolation=cv.INTER_AREA).astype('f')/255.
    gray=cv.resize(cv.cvtColor(base,cv.COLOR_BGR2GRAY),dims,interpolation=cv.INTER_AREA).astype('f')
    if np.count_nonzero(ink>.55)<16:return paint
    mean=cv.mean(gray, np.uint8(ink>.55))[0]
    def low(v):
        return cv.GaussianBlur(v,(0,0),max(2,min(dims)*.10))
    delta=low(np.clip(gray-mean,-40,40)*ink)/np.maximum(.03,low(ink))
    edge=cv.distanceTransform(np.uint8(ink>.45),cv.DIST_L2,3)
    factor=1.+np.clip(delta*.004,-.14,.14)-.135*np.exp(-edge/.95)
    factor=cv.resize(factor,(w,h))
    return cv.merge([cv.multiply(c,factor,dtype=cv.CV_8U) for c in cv.split(paint)])

def resized_box(roi,scale):
    sy,sx=roi
    x,y=round(sx.start*scale[0]),round(sy.start*scale[1])
    w,h=round(sx.stop*scale[0])-x,round(sy.stop*scale[1])-y
    return np.s_[y:y+h,x:x+w],x,y,w,h

class Painter:
    def __init__(self,art,bg,size):
        self.art=load(art)
        self.opaque=bool(self.art[:,:,3].min()==255)
        self.size=size
        self.bg_path=bg
        self.bg=None
        # Premultiply once so transparent edges have no black or white fringe.
        rgb=self.art[:,:,:3].copy()
        if not self.opaque:
            rgb=cv.merge([cv.multiply(c,self.art[:,:,3],scale=1./255.) for c in cv.split(rgb)])
            rgb=cv.merge([*cv.split(rgb),self.art[:,:,3]])
        self.levels=[rgb]
        self.print_levels={(0,0):rgb}

    def _print_sample(self,d,q,w,h):
        """Anisotropic mip filtering of the original print, even on a steep tilt.

        The two axes are filtered separately. Crossfading three adjacent mip
        levels prevents a sudden detail change at a resolution boundary.
        """
        corners=cropped(self.art,d)
        k=3 if w*h<400000 else 2 if w*h<1600000 else 1
        lengths=np.linalg.norm(q-np.roll(q,-1,axis=0),axis=1)
        area=cv.contourArea(q)
        spans=2.*area/np.maximum(lengths[:2][::-1]+lengths[2:][::-1],1.)
        footprint=(corners[2]-corners[0])/(k*np.maximum(1.,spans))
        # The final area reduction already covers part of a minified texel.
        # Delay prefiltering slightly at steep inclinations to retain thin lines.
        bias=1.+np.clip((np.max(footprint)-1.1)*.18,0.,.25)
        idx=np.clip(np.log2(np.maximum(1.,footprint/bias)),0.,6.)
        u,v=map(int,idx)
        fx,fy=idx-[u,v]
        levels=[(u,v,1.-max(fx,fy)),(u+(fx>fy),v+(fy>fx),abs(fx-fy)),
                (u+1,v+1,min(fx,fy))]
        dst=np.float32((q+.5)*k-.5)
        src=self.levels[0]
        ih,iw=src.shape[:2]
        result=None
        used=0.
        for x,y,weight in levels:
            if weight<.005:continue
            # Limit the number of cached levels for very large input designs.
            if (x,y) not in self.print_levels:
                if len(self.print_levels)>=10:
                    self.print_levels={(0,0):src}
                size=max(1,iw>>int(x)),max(1,ih>>int(y))
                self.print_levels[x,y]=cv.resize(src,size,interpolation=cv.INTER_AREA)
            art=self.print_levels[x,y]
            edges=np.float32((corners+.5)*[art.shape[1]/iw,art.shape[0]/ih]-.5)
            matrix=cv.getPerspectiveTransform(edges,dst)
            sampled=cv.warpPerspective(art,matrix,(w*k,h*k),
                                        flags=cv.INTER_LINEAR if k>1 else cv.INTER_CUBIC,
                                        borderMode=cv.BORDER_REPLICATE)
            if k>1:sampled=cv.resize(sampled,(w,h),interpolation=cv.INTER_AREA)
            result=(sampled if result is None else
                    cv.addWeighted(result,used/(used+weight),sampled,weight/(used+weight),0))
            used+=weight
        return result

    def sample(self,d,q,w,h):
        corners=cropped(self.art,d)
        height=np.linalg.norm(q[0]-q[3])+np.linalg.norm(q[1]-q[2])
        span=max(1.,2*cv.contourArea(q)/max(height,1.))
        # Oversample small projections and smoothly prefilter the receding axis.
        k=3 if w*h<400000 else 2 if w*h<1600000 else 1
        idx=float(np.clip(np.log2(max(1.,(corners[1,0]-corners[0,0])/(k*span))),0,5))
        lev=int(idx)
        target=np.float32((q+.5)*k-.5)
        def sample_level(j):
            while len(self.levels)<=j:
                a=self.levels[-1]
                self.levels.append(cv.resize(a,(max(1,a.shape[1]//2),a.shape[0]),interpolation=cv.INTER_AREA))
            art=self.levels[j]
            edges=np.float32((corners+.5)*[art.shape[1]/self.art.shape[1],1]-.5)
            matrix=cv.getPerspectiveTransform(edges,target)
            img=cv.warpPerspective(art,matrix,(w*k,h*k),flags=cv.INTER_LINEAR if k>1 else cv.INTER_CUBIC,
                                   borderMode=cv.BORDER_REPLICATE)
            return cv.resize(img,(w,h),interpolation=cv.INTER_AREA) if k>1 else img
        left=sample_level(lev)
        if idx-lev<.005:return left
        return cv.addWeighted(left,1-(idx-lev),sample_level(lev+1),idx-lev,0)

    def render(self,frame,i,d,motion,mode='output',capture=None):
        if mode=='source':return frame
        out=frame.shape[1],frame.shape[0]
        scale=np.float32(out)/self.size
        proxy=frame if out==self.size else cv.resize(frame,self.size,interpolation=cv.INTER_AREA)
        q=motion.q.get(i)
        visible=motion.visible(i)
        dst=frame.copy()
        if mode!='mask':
            if d['clean']:
                items=tiles(d,'patch',i)
                if items is None:
                    p=repair(proxy,i,d,q if visible else None)
                    if p is not None:
                        x,y,w,h=cv.boundingRect(p[:,:,3].copy())
                        patches=[(np.s_[y:y+h,x:x+w],p[y:y+h,x:x+w])]
                    else:patches=[]
                else:patches=decoded(items)
                for box,patch in patches:
                    roi,_,_,w,h=resized_box(box,scale)
                    if min(w,h)<1:continue
                    if patch.shape[:2]!=(h,w):patch=cv.resize(patch,(w,h))
                    composite(dst[roi],patch[:,:,:3].copy(),patch[:,:,3].copy())
            if d['bg_on']:
                if self.bg is None or self.bg.shape[:2]!=out[::-1]:
                    self.bg=load(self.bg_path,out)[:,:,:3].copy()
                alpha=foreground(proxy,i,d)
                if out!=self.size:alpha=cv.resize(alpha,out)
                dst=composite(self.bg.copy(),dst,alpha)
            if mode=='clean':return dst
        if not visible:return dst
        reg=region(proxy,i,d,q)
        if reg is None:return dst
        roi,mask,x,y=reg
        if out!=self.size:
            roi,x,y,w,h=resized_box(roi,scale)
            if min(w,h)<1:return dst
            mask=cv.resize(mask,(w,h),interpolation=cv.INTER_CUBIC)
            q=(q+.5)*scale-.5
        h,w=mask.shape
        if capture is not None:
            capture(np.float32(q),dst,roi,mask)
        if mode=='mask':
            paint=cv.addWeighted(dst[roi],.32,np.full((h,w,3),(172,235,25),np.uint8),.68,0)
        else:
            return self.overlay(dst,d,q,roi,mask,i)
        composite(dst[roi],paint,mask)
        return dst

    def overlay(self,dst,d,q,roi,mask,i=None):
        y,x=roi[0].start,roi[1].start
        h,w=mask.shape
        relative=np.float32(q-[x,y])
        field=production_light.field_at(d,i)
        paint=(self.sample if field is None else self._print_sample)(d,relative,w,h)
        panel=mask
        if not self.opaque:
            a=paint[:,:,3]
            paint=cv.merge([cv.divide(c,a,scale=255) for c in cv.split(paint)[:3]])
            mask=cv.multiply(mask,a,scale=1/255)
        if d.get('relight',False):
            if field is None:
                paint=light_print(paint,dst[roi],mask)
            else:
                paint=production_light.apply(paint,panel,relative,field)
        composite(dst[roi],paint,mask)
        return dst


class Sequence:
    """Interpolate a clean BGRA plate, then sample the original artwork once."""
    def __init__(self,painter,d,motion):
        self.painter,self.d,self.motion=painter,d,motion
        self.previous=self.current=None
        self.slow=[(s['start'],s['end']) for s in d['segments'] if s['double'] and d['interpolation']=='flow']

    def __call__(self,i,frame):
        self.previous,self.current=self.current,None
        def capture(q,dst,roi,mask):
            plate=cv.cvtColor(dst,cv.COLOR_BGR2BGRA)
            plate[:,:,3]=0
            plate[roi][:,:,3]=mask
            self.current=(i,q,plate)
        get=capture if any(a<=i<=b for a,b in self.slow) else None
        return self.painter.render(frame,i,self.d,self.motion,capture=get)

    def between(self,i,left,right,mid,cancel):
        if self.previous is None or self.current is None or self.previous[0]!=i-1:
            return mid(left,right,cancel)
        _,start,a=self.previous
        _,end,b=self.current
        q=(start+end)*.5
        if not cv.isContourConvex(q) or cv.contourArea(q,oriented=True)<25:
            return mid(left,right,cancel)
        plate=mid(a,b,cancel,guides=(left,right))
        alpha=cv.extractChannel(plate,3)
        x,y,w,h=cv.boundingRect(alpha)
        dst=cv.cvtColor(plate,cv.COLOR_BGRA2BGR)
        if not w or not h:return dst
        roi=np.s_[y:y+h,x:x+w]
        return self.painter.overlay(dst,self.d,q,roi,alpha[roi],i-.5)
