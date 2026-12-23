from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import cv2 as cv
import numpy as np
from media_io import Video
from tracker import _MARK

def font(n,b=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',n)

def text(d,x,y,t,n,b=False,c='#1c3338',align='lt'):
    d.text((x,y),t,font=font(n,b),fill=c,anchor=align)

def guide():
    bg=Image.new('RGB',(1480,1080),'#f5f4ef')
    d=ImageDraw.Draw(bg)
    text(d,58,48,'五点空白壳   /   拍摄定位图',51,True)
    text(d,60,134,'建议使用酒红色哑光空白壳，在可印刷的平面上粘贴五个白色小圆点。',27,c='#466363')
    d.line((60,196,1420,196),fill='#c2cdca',width=2)
    d.rounded_rectangle((77,231,481,1033),84,fill='#641c33')
    d.rounded_rectangle((94,248,464,1016),73,fill='#ae3655')
    x,y,w,h=109,268,340,724
    d.rounded_rectangle((x,y,x+w,y+h),54,fill='#8a243e')
    d.rounded_rectangle((85,252,347,500),63,fill='#b8425e',outline='#641c33',width=5)
    for cx,cy,r in [(157,322,46),(157,429,46),(270,375,46),(260,299,19)]:
        d.ellipse((cx-r,cy-r,cx+r,cy+r),fill='#221c22',outline='#58162a',width=7)
    for ix,(u,v) in enumerate(_MARK):
        px,py=x+w*u,y+h*v
        d.ellipse((px-7,py-7,px+7,py+7),fill='#ffffff')
        d.ellipse((px-16,py-16,px+16,py+16),outline='#ffe692',width=2)
        text(d,px+(30 if u<.5 else -30),py,str(ix+1),21,True,'#fff0b7','mm')
    text(d,580,242,'按印刷区宽、高的百分比定位',35,True)
    text(d,580,309,'从印刷区左上角起量。图中黄圈和编号仅供示意，拍摄时只贴白点。',23,c='#466363')
    for j,t in enumerate(['白点','位置','从左向右','从上向下']):
        text(d,[589,738,1018,1252][j],387,t,24,True,c='#31715f')
    for ix,(u,v) in enumerate(_MARK):
        y0=437+66*ix
        d.line((580,y0,1410,y0),fill='#c2cdca',width=1)
        for j,t in enumerate([f'0{ix+1}',['右上','镜头下方','中部偏下','右下','左下'][ix],f'{100*u:.1f}%',f'{100*v:.1f}%']):
            text(d,[589,738,1018,1252][j],y0+18,t,26)
    d.rounded_rectangle((574,799,1411,1020),24,fill='#e3ebe4')
    text(d,606,826,'拍摄提示',28,True)
    for i,t in enumerate(['白点直径约为印刷区宽度的 3%–4%，避免镜头孔和边框。','选择一帧正面清晰、手指没有挡住白点的画面开始识别。','有清晰旧印花时可以直接手标四角，无需另外粘贴白点。']):
        text(d,606,879+43*i,t,23,c='#315a51')
    bg.save('拍摄定位图.jpg',quality=95,subsampling=0)

def sheet():
    root=Path('交付样片')
    src=next((Path.home()/'Desktop/视频').glob('4191*85a.mp4'))
    bg=Image.new('RGB',(1440,875),'#f6f5f0')
    d=ImageDraw.Draw(bg)
    text(d,33,27,'一次制版，两次换图',38,True)
    text(d,1405,43,'同一段实拍视频    /    第 24 帧    /    局部放大',22,False,'#436462','rt')
    for i,(file,title) in enumerate([(src,'原片'),(root/'01-山海.mp4','山海'),(root/'02-繁花.mp4','繁花')]):
        with Video(file) as v:
            f=Image.fromarray(v.read(24)[:,:,::-1]).crop((90,276,570,1048)).resize((446,717),Image.Resampling.LANCZOS)
        x=33+i*464
        bg.paste(f,(x,94))
        text(d,x,829,title,25,True)
    bg.save(root/'同帧对比.jpg',quality=96,subsampling=0)

if __name__=='__main__':
    guide()
    sheet()
