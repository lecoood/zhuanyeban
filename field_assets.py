"""Rebuild the field-test artwork. Run with the Windows project interpreter.
The five-dot swatch is a layout reference, not finished case artwork.
"""
from pathlib import Path
from math import pi, cos, sin
from functools import lru_cache
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tracker

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'assets'
FONT=Path(os.environ.get('WINDIR',r'C:/Windows'))/'Fonts'
W,H=945,1890
MARK=tracker._MARK.copy()
S=3
@lru_cache(64)
def font(name,size):
    return ImageFont.truetype(str(FONT/name),size*S)

class Paper:
    def __init__(self,w,h,bg):
        self.size=w,h
        self.img=Image.new('RGB',(w*S,h*S),bg)
        self.d=ImageDraw.Draw(self.img)
    def finish(self):
        return self.img.resize(self.size,Image.Resampling.LANCZOS)
    def points(self,pts):
        return [(round(x*S),round(y*S)) for x,y in pts]
    def polygon(self,pts,c):
        self.d.polygon(self.points(pts),fill=c)
    def line(self,pts,c,w=1):
        self.d.line(self.points(pts),fill=c,width=round(w*S),joint='curve')
    def rect(self,box,c,r=0):
        self.d.rounded_rectangle(tuple(round(x*S) for x in box),radius=round(r*S),fill=c)
    def circle(self,x,y,r,c,stroke=None,w=1):
        self.d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c,outline=stroke,width=round(S*w))
    def text(self,x,y,string,size,c,name='msyh.ttc',a='lt',spacing=0):
        f=font(name,size)
        if spacing:
            for ch in string:
                self.d.text((round(x*S),round(y*S)),ch,font=f,fill=c,anchor=a)
                x+=f.getlength(ch)/S+spacing
        else:
            self.d.text((round(x*S),round(y*S)),string,font=f,fill=c,anchor=a)
    def star(self,x,y,r,c):
        self.polygon([(x+cos(k*pi/4)*r*(.22 if k%2 else 1),y+sin(k*pi/4)*r*(.22 if k%2 else 1)) for k in range(8)],c)

def marks():
    # 22 px diameter works for 945-wide sources, including the recognition top-hat.
    paper=Paper(W,H,'#92223d')
    for x,y in MARK:
        paper.circle(x*W,y*H,11,'#ffffff')
    sample=paper.finish()
    img=np.asarray(sample)[:,:,::-1].copy()
    for scale in (1.,.65,.35):
        check=cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        quad=tracker.detect(check)
        if quad is None or np.max(abs(quad-tracker._BOX*np.array([W,H])*scale))>2:
            raise ValueError(f'五点模板自动识别失败，尺寸为 {check.shape}。')
    sample.save(OUT/'实拍定位标记.png',dpi=(300,300))

def delicate():
    # An oceanographic poster with intentional 1, 2 and 4 pixel hairlines.
    navy='#0c2951';gold='#e9a03d';blue='#12599c';ink='#0a3059';paper='#faf3df'
    coral='#f24b33';water='#91d0c4';grey='#4d7191'
    a=Paper(W,H,paper)
    t=a.text
    for i in range(15):
        x=644+i*13
        a.line([(x,127),(x,445)],ink,1 if i%5 else 3)
    for j in range(36):
        y=159+j*6.8
        x=736+74*sin(j/35*pi*1.85)
        a.line([(x-60,y),(x+60,y)],coral,4)
    a.star(737,393,36,coral)
    t(737,466,'OCEAN',25,ink,'arialbd.ttf','mt')
    t(737,501,'04 / 12',19,ink,'consola.ttf','mt')
    x0,x1=110,835
    a.line([(x0,631),(x1,631)],ink,3)
    t(111,654,'OCEAN   FIELD   NOTES',22,ink,'arialbd.ttf',spacing=3.2)
    t(834,651,'海洋观察志    04',24,ink,'msyhbd.ttc','rt')
    t(106,722,'TIDAL',143,ink,'arialbd.ttf',spacing=-3)
    t(835,741,'潮 汐',91,ink,'msyhbd.ttc','rt')
    a.line([(x0,863),(x1,863)],ink,2)
    a.line([(x0,872),(x1,872)],ink,1)
    # A sea chart with longitude ticks and a large circular moon.
    x,y,rad=479,1215,273
    moon_y=1142
    a.circle(x,moon_y,171,coral)
    for j in range(7):
        v=1006+j*18
        u=81+j*8
        a.line([(x-u,v),(x+u,v)],'#fc8b50',1.33)
    for j in range(144):
        u=j*pi/72
        v=rad+ (25 if j%12==0 else 16 if j%6==0 else 8)
        px,py=cos(u),sin(u)
        a.line([(x+rad*px,y+rad*py),(x+v*px,y+v*py)],ink,3 if j%12==0 else 1.3)
    a.circle(x,y,rad-5,None,ink,1.7)
    a.line([(x,913),(x,1043)],ink,1.3)
    a.star(x,1013,19,paper)
    for px,py,z in [(639,998,17),(269,1122,27),(158,968,9),(791,1194,12),(694,1066,7),(322,1002,9)]:
        a.star(px,py,z,ink)
    # Coastline is a narrow, strongly contrasted contour field. 
    for j in range(55):
        def wave(u):
            return (1218+j*6.6 + 59*sin((u-337)*.008-j*.018)*cos(j*.038)
                +19*sin(u*.020+j*.08)+6*sin(u*.022+j*.15))
        xx=[i for i in range(110,835,2)]
        path=[(u,wave(u)) for u in xx]
        if j==0:
            a.polygon(path+[(834,1587),(110,1587)],paper)
        c=ink if j<11 else blue if j<31 else water if j<37 else navy
        a.line(path,c,4.33 if 10<=j<=16 or j>44 else 1.66 if j%5 else 2.66)
    # West/east labels and seal
    a.rect((109,1495,836,1640),paper)
    a.line([(x0,1498),(x1,1498)],ink,4)
    t(110,1526,'月引潮生，风过海平。',33,ink,'msyhbd.ttc')
    t(834,1532,'12 H   25 MIN',29,coral,'consolab.ttf','rt')
    t(112,1589,'THE MOON PULLS, THE WATER RISES.',23,ink,'georgiai.ttf')
    for j in range(32):
        u=698+4.3*j
        a.line([(u,1586),(u,1613)],ink,1 if j%3 else 3)
    a.line([(110,1640),(835,1640)],ink,1)
    t(112,1663,'LUNAR CYCLE',21,ink,'consola.ttf',spacing=1.6)
    for j in range(8):
        u=514+j*43
        a.circle(u,1671,11,ink)
        a.circle(u-9+j*2.57,1671,9,paper)
        a.circle(u,1671,11,None,ink,1)
    a.finish().save(OUT/'细字检验.png',dpi=(300,300))

def guide():
    ink='#112c3c'; body='#324e5e'; gray='#59707e';line='#c1d2d5';accent='#007566'
    white='#ffffff'; berry='#92223d';gold='#ffce58'; bg='#f5f6f1'
    a=Paper(1560,1320,bg)
    t=a.text
    t(79,67,'五点拍摄参考',60,ink,'msyhbd.ttc')
    t(81,161,'酒红色空白壳    /    背面朝向相机    /    摄像头在左上方',29,body)
    a.line([(80,231),(1480,231)],ink,3)
    x0,y0=126,329
    w,h=421,842
    a.rect((x0-21,y0-21,x0+w+21,y0+h+21),'#60162b',79)
    a.rect((x0-12,y0-12,x0+w+12,y0+h+12),'#c94d5b',72)
    a.rect((x0,y0,x0+w,y0+h),berry,62)
    a.rect((x0-5,y0-5,x0+224,y0+236),'#71142e',57)
    a.rect((x0+4,y0+4,x0+217,y0+225),'#a22240',49)
    for u,v,r in ((60,62,41),(60,160,41),(157,111,41),(155,40,16),(160,184,18)):
        a.circle(x0+u,y0+v,r+6,'#761934')
        a.circle(x0+u,y0+v,r,'#1c1625')
        a.circle(x0+u,y0+v,r-3,'#101929')
        a.circle(x0+u-r*.28,y0+v-r*.33,r*.21,'#435575')
    off=[(-59,50),(68,2),(71,0),(-34,-56),(22,-64)]
    for j,((u,v),(sx,sy)) in enumerate(zip(MARK,off)):
        x,y=x0+u*w,y0+v*h
        a.circle(x,y,5,white)
        a.circle(x,y,14,None,gold,1.8)
        z=(sx*sx+sy*sy)**.5
        a.line([(x+sx*14/z,y+sy*14/z),(x+sx,y+sy)],gold,1.8)
        a.circle(x+sx,y+sy,19,gold)
        t(x+sx,y+sy-1,str(j+1),24,ink,'arialbd.ttf','mm')
    t(343,1230,'白点为贴点位置，黄圈与数字仅供参考',24,body,'msyh.ttc','mt')
    t(656,284,'01    确定五个点的位置',37,ink,'msyhbd.ttc')
    t(657,354,'以可印刷平面的左上角为原点，向右量宽度，向下量高度。',28,body)
    a.rect((655,421,1478,480),'#dceae6',7)
    cols=[673,772,1034,1263]
    for px,name in zip(cols,('点号','位置','距左边','距上边')):
        t(px,435,name,26,accent,'msyhbd.ttc')
    for j,(u,v) in enumerate(MARK):
        y=502+59*j
        a.line([(655,y+40),(1478,y+40)],line,1)
        t(cols[0],y,str(j+1),26,ink,'arialbd.ttf')
        t(cols[1],y,['右上','摄像头下方','中部偏下','右下','左下'][j],26,ink)
        t(cols[2],y,f'{u*100:.1f}% 宽',26,body)
        t(cols[3],y,f'{v*100:.1f}% 高',26,body)
    t(656,835,'02    按实物尺寸缩放',36,ink,'msyhbd.ttc')
    t(656,907,'《实拍定位标记.png》按 1∶2 排布。对齐实际印刷区域，',28,body)
    t(656,954,'贴五枚哑光白点，直径约为印刷宽度的 2.3%。',28,body)
    t(656,1001,'例如印刷面宽 70 毫米时，白点直径约 1.6 毫米。',28,body)
    t(656,1076,'03    拍摄一段连续镜头',36,ink,'msyhbd.ttc')
    t(656,1145,'先正对镜头，让五点同时清晰可见，再缓慢转动。',28,body)
    t(656,1191,'避免反光、快速摇晃和长时间遮挡。',28,body)
    t(656,1251,'定位图仅供贴点，切勿用作带背景的设计图。',26,accent,'msyhbd.ttc')
    a.finish().save(ROOT/'五点拍摄参考.jpg',quality=97,subsampling=0)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    Image.new('RGB',(W,H),'#4ee2ce').save(OUT/'纯色检验.png',dpi=(300,300))
    marks()
    delicate()
    guide()

