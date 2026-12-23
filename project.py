"""The .casepack archive is self-contained. ZIP members never choose extraction paths."""
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
from tempfile import TemporaryDirectory
import os
import json
import sys
import numpy as np
import cv2 as cv
from media_io import Video, _plan
import struct

HOME=Path(sys.executable if getattr(sys,'frozen',False) else __file__).resolve().parent
ASSETS=HOME/'assets'
UNIT=np.float32([[0,0],[1,0],[1,1],[0,1]])
VIDEO=('.mp4','.mov','.mkv','.avi','.m4v','.webm','.mts','.m2ts','.ts')
IMAGE=('.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff')
SUFFIX='.casepack'
VERSION='casepack-2'
LAYER_TYPES=('patch','hold','fg','print')
def extras():
    return dict(segments=[],resolution='source',interpolation='flow',split_shots=False,
                layers={},use_plate=True,use_fg=True,relight=False,lightmaps={},
                pending_keys=[],pending_shape=False)

def program(d):
    return d.get('segments') or [dict(name='1正',start=d['start'],end=d['end'],shot=1,double=False)]

def _validate_png(buf,kind,x,y,bounds):
    if (not isinstance(buf,bytes) or len(buf)<33 or buf[:8]!=b'\x89PNG\r\n\x1a\n'
            or buf[12:16]!=b'IHDR' or buf[24]!=8 or buf[25]!=(6 if kind=='patch' else 0)):
        raise ValueError('模板蒙版格式错误。')
    w,h=struct.unpack('>II',buf[16:24])
    if (type(x)!=int or type(y)!=int or min(x,y)<0 or min(w,h)<1
            or x+w>bounds[0] or y+h>bounds[1]):
        raise ValueError('模板蒙版超出预览画面。')
    return w*h

def fresh(count):
    return dict(start=0,end=count-1,index=0,tracks={},keys={},hidden=[],strokes={},outline=[],holes=[],
                radius=13,inset=0,zoom=100,dx=0,dy=0,protect=False,clean=False,bg_on=False,key=None,tolerance=40,
                ratio=200,feather=1,**extras())

def valid(q):
    a=np.float32(q)
    return bool(a.shape==(4,2) and np.isfinite(a).all() and np.max(abs(a))<50000 and
                cv.isContourConvex(a) and cv.contourArea(a,oriented=True)>48)

def check_points(p,low=3,high=4096,limit=8):
    a=np.asarray(p,dtype=float)
    if (a.ndim!=2 or a.shape[1]!=2 or not low<=len(a)<=high or
            not np.isfinite(a).all() or np.abs(a).max()>limit):
        raise ValueError('模板坐标不正确，请检查轮廓或画笔记录。')

def restore(raw,video):
    d=fresh(video.count)
    if not (set(d)-set(extras())).issubset(raw):
        raise ValueError('模板参数不完整。')
    for k in d:
        if k in raw:d[k]=raw[k]
    def isframe(i):
        return type(i) is int and 0<=i<video.count
    if (not isinstance(d['pending_keys'],list) or not all(isframe(i) for i in d['pending_keys'])
            or type(d['pending_shape']) is not bool):
        raise ValueError('模板待重算区间错误。')
    lm=d['lightmaps']
    if not isinstance(lm,dict) or any(
            not isinstance(k,str) or not k.isascii() or not k.isdecimal() or len(k)>12 or
            not isframe(int(k)) or not isinstance(v,str) or len(v)>8192 for k,v in lm.items()):
        raise ValueError('模板光影帧数据损坏。')
    for k in ('start','end','index'):
        if not isframe(d[k]):
            raise ValueError('模板帧号超出视频长度。')
    if d['end']<d['start']:
        raise ValueError('模板区间无效。')
    for k,lo,hi in [('radius',0,50),('inset',-10,25),('zoom',50,250),('dx',-80,80),('dy',-80,80),
                    ('ratio',50,350),('feather',0,6),('tolerance',0,100)]:
        if type(d[k]) is not int or not lo<=d[k]<=hi:
            raise ValueError('模板数值超出范围。')
    if any(type(d[k]) is not bool for k in ('protect','clean','bg_on','use_plate','use_fg','relight','split_shots')):
        raise ValueError('模板选项有误。')
    if d['resolution'] not in ('source','1080','2160') or d['interpolation'] not in ('flow','blend'):
        raise ValueError('导出规格不正确。')
    if not isinstance(d['segments'],list) or len(d['segments'])>4096:
        raise ValueError('镜头列表不正确。')
    _plan(program(d),video.count)
    for kind,timeline in d['layers'].items():
        if kind not in LAYER_TYPES:raise ValueError('未知图层。')
        for i,tiles in timeline.items():
            if not isframe(i) or len(tiles)>256:raise ValueError('模板图层帧号或切片数量异常。')
            area=sum(_validate_png(buf,kind,x,y,video.size) for x,y,buf in tiles)
            if area>4*video.size[0]*video.size[1]:raise ValueError('模板图层重叠过多。')
    if d['key'] is not None and (len(d['key'])!=3 or any(type(c) is not int or not 0<=c<=255 for c in d['key'])):
        raise ValueError('背景色参数有误。')
    for k in ['tracks','keys','strokes']:
        d[k]={int(i):row for i,row in d[k].items()}
        if not all(isframe(i) for i in d[k]):
            raise ValueError('轨迹或笔触超出视频长度。')
    if not all(isframe(i) for i in d['hidden']):
        raise ValueError('隐藏帧超出视频长度。')
    for q,score,group in d['tracks'].values():
        if not valid(q) or not 0<=score<=1 or not isframe(group):
            raise ValueError('模板轨迹损坏。')
    if any(not valid(q) for q in d['keys'].values()):
        raise ValueError('模板关键帧损坏。')
    if d['outline']:
        check_points(d['outline'])
    for p in d['holes']:
        check_points(p)
    for strokes in d['strokes'].values():
        for op,pts,r in strokes:
            if op not in ('erase','show','hide') or not 1<=r<=200:
                raise ValueError('笔触参数无效。')
            check_points(pts,1,100000,10000)
    return d

class Motion:
    """Keep original estimates, constrain each run with local keyed offsets."""
    def __init__(self,d):
        self.q={}
        self.s={}
        self.hidden=set(d['hidden'])
        tracks=d['tracks']
        keys=d['keys']
        breaks={i for seg in d.get('segments',[]) for i in (seg['start'],seg['end']+1)}
        runs=[]
        for i in sorted(tracks):
            if (not runs or i in breaks or i!=runs[-1][-1]+1 or tracks[i-1][2]!=tracks[i][2]
                or tracks[i][1]==0 or tracks[i-1][1]==0 or i in self.hidden or i-1 in self.hidden):
                runs.append([])
            runs[-1].append(i)
        for run in runs:
            anchors={run[0]:np.zeros((4,2)),run[-1]:np.zeros((4,2))}
            for i in run:
                if i in keys:
                    anchors[i]=np.float64(keys[i])-np.float64(tracks[i][0])
            idx=sorted(anchors)
            j=0
            for i in run:
                while j+1<len(idx) and idx[j+1]<=i:
                    j+=1
                a,b=idx[j],idx[min(j+1,len(idx)-1)]
                t=(i-a)/max(1,b-a)
                q=np.float32(tracks[i][0]+anchors[a]*(1-t)+anchors[b]*t)
                if valid(q):
                    self.q[i]=q
                    self.s[i]=float(tracks[i][1])
                else:
                    self.s[i]=0.
        for i,p in keys.items():
            self.q[i]=np.float32(p)
            self.s[i]=1.
    def visible(self,i):
        return i not in self.hidden and self.s.get(i,0)>0 and i in self.q

def add_track(d,start,anchor,qs,scores):
    if len(qs)!=len(scores) or not start<=anchor<start+len(qs):
        raise ValueError('跟踪结果长度异常。')
    last=np.float32(qs[anchor-start])
    for i,(q,score) in enumerate(zip(qs,scores),start):
        if not valid(q) or not np.isfinite(score):
            q,score=last,0.
        else:
            last=q
        d['tracks'][i]=[np.round(np.asarray(q,dtype=float),5).tolist(),round(float(np.clip(score,0,1)),5),anchor]
    d['keys'][anchor]=d['tracks'][anchor][0]
    # Other hand-placed keys and brush corrections survive a re-track.

def _copy(src,dst,cancel):
    while True:
        if cancel():
            raise InterruptedError()
        data=src.read(1024*1024)
        if not data:break
        dst.write(data)

def pack(path,files,d,cancel=lambda:False,replace=False):
    target=Path(path)
    target.parent.mkdir(exist_ok=True,parents=True)
    if target.suffix.lower()!=SUFFIX:
        raise ValueError('模板扩展名应为 .casepack')
    if target.exists() and not replace:
        raise FileExistsError('模板文件已存在，请换一个名字。')
    if any(Path(f).resolve()==target.resolve() for f in files):
        raise ValueError('模板不能覆盖素材。')
    with TemporaryDirectory(dir=target.parent,prefix='.build-') as folder:
        temp=Path(folder)/'new.zip'
        state=d.copy()
        layers=state.pop('layers',{})
        meta={'version':VERSION,'state':state,'names':[],'tiles':{}}
        with ZipFile(temp,'w',ZIP_STORED,allowZip64=True) as z:
            for ix,f in enumerate(files):
                p=Path(f)
                if p.suffix.lower() not in (VIDEO if ix==0 else IMAGE):
                    raise ValueError('不支持的素材格式 '+p.name)
                meta['names'].append(p.name)
                with p.open('rb') as src, z.open('asset'+str(ix),'w',force_zip64=True) as dst:
                    _copy(src,dst,cancel)
            for kind,timeline in layers.items():
                if kind not in LAYER_TYPES:raise ValueError('未知图层。')
                manifest=meta['tiles'][kind]={}
                for i,tiles in timeline.items():
                    if cancel():raise InterruptedError()
                    manifest[i]=[]
                    for j,(x,y,buf) in enumerate(tiles):
                        _validate_png(buf,kind,int(x),int(y),(1920,1920))
                        manifest[i].append([int(x),int(y)])
                        z.writestr(f'layers/{kind}/{i}/{j}.png',buf)
            z.writestr('template.json',json.dumps(meta,ensure_ascii=False,allow_nan=False))
        if cancel():raise InterruptedError()
        if replace:temp.replace(target)
        else:temp.rename(target)

def unpack(path,folder):
    files=[]
    with ZipFile(path,'r') as z:
        if z.getinfo('template.json').file_size>64*1024**2:
            raise ValueError('模板配置过大。')
        meta=json.loads(z.read('template.json').decode('utf8'))
        if meta['version'] not in ('casepack-1',VERSION) or len(meta['names'])!=3:
            raise ValueError('模板版本不兼容。')
        layers=meta['state']['layers']={}
        total=0
        for kind,timeline in meta.get('tiles',{}).items():
            if kind not in LAYER_TYPES:raise ValueError('未知模板图层。')
            frames=layers[kind]={}
            for label,positions in timeline.items():
                i=int(label)
                if i<0 or len(positions)>256:raise ValueError('模板图层记录不正确。')
                tiles=frames[i]=[]
                for j,(x,y) in enumerate(positions):
                    item=z.getinfo(f'layers/{kind}/{i}/{j}.png')
                    total+=item.file_size
                    if item.compress_type!=ZIP_STORED or item.file_size>12*1024**2 or total>1024**3:
                        raise ValueError('模板图层过大，请将视频分段制版。')
                    tiles.append((x,y,z.read(item)))
        for ix,label in enumerate(meta['names']):
            ext=Path(label).suffix.lower()
            if ext not in (VIDEO if ix==0 else IMAGE):
                raise ValueError('模板素材类型不受支持。')
            item=z.getinfo('asset'+str(ix))
            if item.compress_type!=ZIP_STORED or item.file_size>64*1024**3:
                raise ValueError('该模板不是本机支持的未压缩素材包。')
            sub=Path(folder)/str(ix)
            sub.mkdir()
            name=Path(label).name
            if (name!=label or any(c in name for c in '<>:"/\\|?*') or
                    Path(name).is_reserved() or len(name)>160):
                name='素材'+str(ix)+ext
            dst=sub/name
            with z.open(item,'r') as src,dst.open('xb') as out:
                _copy(src,out,lambda:False)
            files.append(dst)
    return files,meta['state']
