"""Independent, offline case template editor."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime
import os, sys, traceback, tempfile, time
TEST='--self-test' in sys.argv
if TEST:
    os.environ['QT_QPA_PLATFORM']='offscreen'
    os.environ.setdefault('QT_QPA_FONTDIR',str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'))
import PyQt5
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
plugins=Path(PyQt5.__file__).resolve().parent/'Qt5'/'plugins'
if plugins.is_dir():C.QCoreApplication.setLibraryPaths([str(plugins)])
from PyQt5.QtCore import Qt
from PIL import Image, ImageOps
import numpy as np
import cv2 as cv
import project as pj
from project import HOME, ASSETS, Motion, Video
import compositor as comp
from canvas import Canvas
import media_io, tracker
from shot_dialog import ShotDialog
import ae_export, plate_track, refine

LIB=HOME/'模板库'
OUTPUT=HOME/'导出'
CACHE=HOME/'缓存'
DEMO='实拍印花 · 桌面展示.casepack'
PRO_DEMO='红色天使壳 · 9段6镜头.casepack'
RAW_DEMO='五点实拍 · 从原片制版.casepack'
def example(name):
    default=LIB/name
    return default if default.exists() else HOME/'内置示例'/name
VIDEO='本地视频 ('+' '.join('*'+e for e in pj.VIDEO)+')'
IMAGES='图片 ('+' '.join('*'+e for e in pj.IMAGE)+')'
PACK='手机壳模板 (*.casepack)'
STYLE="""
QWidget { color:#ecf1f3; background:#111519; font:13px "Microsoft YaHei UI"; }
QLabel, QCheckBox, QRadioButton, QTabWidget, QTabBar {background:transparent;}
QWidget#header, QWidget#panel, QWidget#deck {background:#1a2026;}
QWidget#header{border-bottom:1px solid #313940;}
QWidget#deck{border-top:1px solid #313940;}
QWidget#panel{border-radius:9px;border:1px solid #303940;}
QWidget#sub{background:transparent;}
QLabel#brand{font-size:18px;font-weight:bold;color:#f3f7f6;}
QLabel#title{font-size:14px;font-weight:bold;}
QLabel#hint{font-size:12px;color:#a6b4c1;}
QLabel#signal{color:#69e4bf;font-weight:bold;}
QLabel#bar{background:#343b43;min-height:1px;max-height:1px;}
QLabel#num{font-size:12px;color:#55e2b8;font-weight:bold;}
QLabel#time{font:13px "Consolas";color:#b4c6d0;}
QLabel#thumb{background:#0d1115;border-radius:4px;}
QPushButton, QSpinBox, QComboBox {border:1px solid #394550; border-radius:6px;background:#242e37;padding:5px 9px;min-height:18px;}
QSpinBox{padding:4px 4px;background:#12191f;selection-background-color:#236e64;}
QPushButton:hover {border-color:#5b7080;background:#30414a;}
QPushButton:checked, QPushButton#quiet:checked {background:#153f39;color:#68ebc5;border:1px solid #368876;}
QPushButton#action{background:#57dfb9;color:#102922;font-weight:bold;border:1px solid #57dfb9;}
QPushButton#action:hover{background:#93f4ce;}
QPushButton#track{background:#204a42;color:#8bf2d4;border-color:#347666;font-weight:bold;}
QPushButton#track:hover{background:#2a6357;}
QPushButton#quiet{color:#bfccd3;background:transparent;border:1px solid transparent;padding:4px 6px;}
QPushButton#quiet:hover{background:#303b46;}
QPushButton#cancel{background:#4d232e;color:#ffc6cb;}
QPushButton:disabled,QSpinBox:disabled,QCheckBox:disabled,QPushButton#track:disabled,QPushButton#action:disabled {background:#222931;color:#77848f;border-color:#333b43;}
QCheckBox {spacing:7px;min-height:22px;}
QCheckBox::indicator{width:14px;height:14px;border:1px solid #50606e;border-radius:4px;background:#12191e;}
QCheckBox::indicator:checked{background:#58dcb7;border:3px solid #286656;width:10px;height:10px;}
QSlider::groove:horizontal{height:4px;background:#394854;border-radius:2px;}
QSlider::sub-page:horizontal{background:#55cfac;border-radius:2px;}
QSlider::handle:horizontal{width:12px;background:#7aeeca;margin:-4px 0;border-radius:6px;}
QProgressBar {background:#37414a;max-height:6px;border:0;} QProgressBar::chunk{background:#64e6c1;}
QScrollArea{background:transparent;border:0;} QScrollBar:vertical{width:6px;background:transparent;}
QScrollBar::handle:vertical {background:#4a5965;min-height:20px;border-radius:3px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0;}
QToolTip{color:#f7fcff;background:#25333d;border:1px solid #568174;padding:6px;}
"""
def errlog(*info):
    try:
        with (HOME/'运行日志.txt').open('a',encoding='utf8') as f:
            print(datetime.now(),file=f)
            traceback.print_exception(*info,file=f)
    except OSError:pass

def lbl(text='',kind='',wrap=False):
    l=W.QLabel(text);l.setTextFormat(Qt.PlainText);l.setObjectName(kind)
    if wrap:l.setWordWrap(True)
    return l

def btn(title,fn,kind='',tip=''):
    b=W.QPushButton(title);b.setObjectName(kind);b.setCursor(Qt.PointingHandCursor)
    if tip:b.setToolTip(tip)
    if fn:b.clicked.connect(lambda checked=False:fn())
    return b

def check(text,fn):
    c=W.QCheckBox(text);c.clicked.connect(fn);return c

def spin(a,b,fn,w=67):
    c=W.QSpinBox();c.setFixedWidth(w);c.setRange(a,b);c.setKeyboardTracking(False)
    c.setButtonSymbols(W.QAbstractSpinBox.NoButtons);c.setAlignment(Qt.AlignCenter)
    if fn:c.valueChanged.connect(fn)
    return c

def col(obj,margins=(0,0,0,0),spacing=9):
    layout=W.QVBoxLayout(obj);layout.setContentsMargins(*margins);layout.setSpacing(spacing);return layout

def line(parent,*items,spacing=6):
    l=W.QHBoxLayout();l.setSpacing(spacing)
    for x in items:
        if x is None:l.addStretch()
        elif isinstance(x,W.QLayout):l.addLayout(x)
        else:l.addWidget(x)
    parent.addLayout(l)
    return l

def panel(obj,w):
    a=W.QScrollArea();a.setWidgetResizable(True);a.setFixedWidth(w)
    a.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    body=W.QWidget();body.setObjectName('panel');a.setWidget(body)
    obj.addWidget(a)
    return col(body,(13,14,13,14),9)

def heading(l,n,text,*items):
    line(l,lbl(n,'num'),lbl(text,'title'),None,*items)

def cut(l):
    l.addWidget(lbl('','bar'))

def thumb(path,w=44,h=60):
    with Image.open(path) as img:
        im=ImageOps.exif_transpose(img)
        im.thumbnail((w*2,h*2),Image.Resampling.LANCZOS);im=im.convert('RGBA')
        buf=im.tobytes()
        pic=G.QImage(buf,im.width,im.height,4*im.width,G.QImage.Format_RGBA8888)
        return G.QPixmap.fromImage(pic).scaled(w,h,Qt.KeepAspectRatio,Qt.SmoothTransformation)

def setval(obj,v):
    with C.QSignalBlocker(obj):
        if isinstance(obj,W.QAbstractButton):obj.setChecked(bool(v))
        else:obj.setValue(int(v))

def ellipsis(widget,text,count):
    widget.setText(widget.fontMetrics().elidedText(str(text),Qt.ElideMiddle,count))
    widget.setToolTip(str(text))

class Timeline(W.QSlider):
    def __init__(self):
        super().__init__(Qt.Horizontal);self.setFixedHeight(27)
        self.runs=[];self.labels=[];self.extent=(0,0);self.breaks=[]
        self.setCursor(Qt.PointingHandCursor)
    def apply(self,d,m):
        self.extent=(d['start'],d['end'])
        self.runs=[]
        for i in sorted(set(m.s)|m.hidden):
            key='#635f82' if i in m.hidden else '#f3b969' if m.s[i]<.55 else '#398b79'
            if self.runs and self.runs[-1][2]==key and i==self.runs[-1][1]+1:self.runs[-1][1]=i
            else:self.runs.append([i,i,key])
        self.labels=list(d['keys'])
        self.breaks=[s['start'] for s in d['segments']]
        self.update()
    def paintEvent(self,ev):
        p=G.QPainter(self);p.setRenderHint(G.QPainter.Antialiasing)
        w=self.width()-18
        def pos(n):return 9+w*n/max(self.maximum(),1)
        def band(a,b,y,h,c):p.fillRect(C.QRectF(pos(a),y,max(2,pos(b)-pos(a)),h),G.QColor(c))
        band(0,self.maximum(),11,7,'#38424d')
        band(*self.extent,11,7,'#536373')
        for a,b,c in self.runs:band(a,b,11,7,c)
        for i in self.breaks:band(i,i,10,11,'#89c8ff')
        p.setPen(Qt.NoPen)
        for i in self.extent:p.fillRect(C.QRectF(pos(i)-1,7,2,15),G.QColor('#e6f0f1'))
        p.setBrush(G.QColor('#ffda8e'))
        for i in self.labels:p.drawEllipse(C.QPointF(pos(i),5),3.,3.)
        p.setBrush(G.QColor('#66e6c8'));p.setPen(G.QPen(G.QColor('#10251e'),1.3))
        p.drawEllipse(C.QPointF(pos(self.value()),14.5),6.7,6.7)
    def seek(self,event):
        self.setValue(round((event.x()-9)*self.maximum()/max(1,self.width()-18)))
    mousePressEvent=seek
    mouseMoveEvent=seek

class Job(C.QThread):
    progress=C.pyqtSignal(int,int)
    def __init__(self,func):
        super().__init__()
        self.func=func;self.result=None;self.error='';self.stopped=False
    def run(self):
        try:self.result=self.func(self.progress.emit,self.isInterruptionRequested)
        except InterruptedError:self.stopped=True
        except Exception as ex:
            self.error=str(ex) or type(ex).__name__
            errlog(*sys.exc_info())

class Window(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('手机壳模板制作器专业版  ·  批量制版与模板库')
        self.setMinimumSize(970,620)
        r=W.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1400,r.width()-25),min(920,r.height()-60))
        self.video=self.cache=self.job=self.path=self.result=None
        self.d=None;self.history=[];self.dirty=False;self.frame_at=-1
        self.controls={};self.tools={}
        self.files=[None,ASSETS/'山海.png',ASSETS/'窗光.jpg']
        self.timer=C.QTimer(self);self.timer.setSingleShot(True);self.timer.timeout.connect(self.refresh)
        self.play_timer=C.QTimer(self);self.play_timer.timeout.connect(self.advance)
        self.build()
        self.enable()
        self.update_thumbs()
        self.log('导入一段实拍视频，或从左侧加载示例模板。')
    def build(self):
        self.main=W.QWidget();self.setCentralWidget(self.main)
        outer=col(self.main,spacing=0)
        self.screen=W.QWidget()
        outer.addWidget(self.screen,1)
        work=col(self.screen,spacing=0)
        bar=W.QWidget();bar.setObjectName('header')
        work.addWidget(bar)
        icon=lbl();icon.setPixmap(G.QIcon(str(HOME/'模板.ico')).pixmap(32,32))
        self.name=lbl('新建模板','hint')
        self.name.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        self.open_btn=btn('打开模板',self.open_template)
        self.save_btn=btn('保存模板',self.save,'','保存独立模板包，包含源片、图片、跟踪和遮罩设置   Ctrl+S')
        self.export_btn=btn('导出视频',self.export,'action')
        self.export_btn.setMinimumWidth(102)
        self.ae_btn=btn('导出 AE 包',self.export_ae,'','含完整原片、逐帧透视、遮罩和脚本。在 After Effects 内生成工程。')
        self.center_btn=btn('批量制版',self.production,'track','导入普通印花视频，标记主壳并集中复核')
        self.library_btn=btn('模板库',self.library,'track','搜索、预览及批量换图')
        top=line(col(bar,(18,11,18,11)),icon,lbl('手机壳模板制作器','brand'),lbl('专业版','num'),self.name,
                 self.center_btn,self.library_btn,btn('使用说明',self.help,'quiet'),self.open_btn,self.save_btn,self.ae_btn,self.export_btn,spacing=6)
        top.setStretchFactor(self.name,1)
        body=W.QHBoxLayout();body.setContentsMargins(12,12,12,10);body.setSpacing(12);work.addLayout(body,1)
        left=panel(body,253)
        heading(left,'01','视频素材',btn('导入视频',self.open_video,'track'))
        self.source_label=lbl('暂无视频','hint');left.addWidget(self.source_label)
        self.info=lbl('MP4、MOV 等常见格式','hint');left.addWidget(self.info)
        self.demo_btn=btn('实拍示例',self.demo,'quiet','加载无白点实拍换图模板')
        line(left,self.demo_btn,btn('五点示例',lambda:self.open_example(RAW_DEMO),'quiet','从实拍视频独立制版，含 2 个镜头'),
             btn('模板目录',lambda:self.browse(LIB),'quiet'),spacing=1)
        left.addWidget(btn('红色天使壳   ·   9 段 6 镜头',lambda:self.open_example(PRO_DEMO),'track'))
        cut(left)
        heading(left,'02','跟踪区间',btn('整条',self.all_frames,'quiet'))
        self.start=spin(0,0,lambda n:self.change_bound('start',n),75)
        self.end=spin(0,0,lambda n:self.change_bound('end',n),75)
        line(left,lbl('从','hint'),self.start,lbl('至','hint'),self.end,lbl('帧','hint'))
        line(left,btn('设为起点',lambda:self.mark_edge('start')),btn('设为终点',lambda:self.mark_edge('end')))
        self.stamp=lbl('选择同一个连续镜头','hint');left.addWidget(self.stamp)
        self.schedule=btn('镜头编排与导出规格',self.edit_shots,'track','编辑分段、慢动作、分镜文件及原画幅 / 1080 / 4K')
        left.addWidget(self.schedule)
        self.spec=lbl('默认导出选区，保留原尺寸','hint',True);left.addWidget(self.spec)
        cut(left)
        heading(left,'03','图案与背景')
        self.art_name=lbl('','hint');self.bg_name=lbl('','hint')
        self.thumbs=[]
        for ix,(name,file) in enumerate([('更换图案',self.art_name),('选择背景',self.bg_name)],1):
            pic=lbl('','thumb');pic.setFixedSize(57,63);pic.setAlignment(Qt.AlignCenter);self.thumbs.append(pic)
            g=W.QVBoxLayout();g.setSpacing(3);g.addWidget(btn(name,lambda n=ix:self.choose_image(n)));g.addWidget(file)
            line(left,pic,g,spacing=9)
            if ix==1:
                line(left,*[btn(name,lambda a=pic:self.swap(1,ASSETS/(a+'.png')),'quiet') for name,pic in
                     [('山海','山海'),('繁花','繁花'),('纯色','纯色检验'),('细字','细字检验')]],spacing=1)
        self.opt(left,'bg_on','替换纯色背景')
        line(left,self.tool('key','取背景色'),btn('自动取色',lambda:self.option('key',None)))
        self.parameter(left,'tolerance','容差',0,100)
        self.opt(left,'use_fg','使用模板前景蒙版')
        left.addWidget(btn('查看五点拍摄参考',lambda:self.help('五点拍摄参考.jpg'),'quiet'))
        left.addStretch(1)
        center=W.QVBoxLayout();center.setSpacing(7)
        body.addLayout(center,1)
        self.pages=W.QButtonGroup(self);self.views=[]
        for ix,name in enumerate(['原片','去点','遮罩','合成']):
            b=btn(name,self.refresh);b.setCheckable(True);self.pages.addButton(b,ix);self.views.append(b)
        self.views[3].setChecked(True)
        self.guides=check('辅助线',self.guides_changed);self.guides.setChecked(True)
        line(center,*self.views,None,self.guides)
        self.canvas=Canvas()
        self.canvas.open_requested.connect(self.open_video);self.canvas.file_dropped.connect(self.drop)
        self.canvas.quad_changed.connect(self.calibrate);self.canvas.polygon_done.connect(self.polygon)
        self.canvas.stroke_done.connect(self.stroke);self.canvas.picked.connect(self.pick)
        self.canvas.message.connect(self.log)
        center.addWidget(self.canvas,1)
        self.status=lbl('等待导入','signal');self.status.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        self.undo_btn=btn('撤销',self.undo,'quiet','Ctrl+Z')
        bottom=line(center,self.status,self.undo_btn,self.tool('pan','平移'),btn('适合窗口',self.canvas.fit,'quiet'))
        bottom.setStretchFactor(self.status,1)
        right=panel(body,275)
        heading(right,'04','平面跟踪')
        self.auto=btn('识别五点',self.detect,'','适合与示例相似的酒红色底和五个白色标记')
        line(right,self.auto,self.tool('quad','手标四角'))
        self.track_btn=btn('从当前帧双向跟踪',self.track,'track')
        self.track_btn.setMinimumHeight(33)
        right.addWidget(self.track_btn)
        self.multi_btn=btn('分段制版',lambda:self.process('auto'),'','根据镜头编排逐段查找五点或手标四角，再双向跟踪')
        self.refine_btn=btn('轨迹精修',lambda:self.process('refine'),'','按段测量壳面纹理的帧间偏移，修正小幅抖动')
        line(right,self.multi_btn,self.refine_btn)
        self.note=lbl('按左上、右上、右下、左下的顺序点选四角。','hint',True)
        self.note.setMinimumHeight(38);right.addWidget(self.note)
        self.next_bad=btn('下一处待查',self.review)
        self.hide_btn=btn('本帧不贴图',self.hide_frame)
        line(right,self.next_bad,self.hide_btn)
        line(right,self.tool('edit','调整四角'),btn('移除关键帧',self.remove_key))
        cut(right)
        self.tabs=W.QButtonGroup(self);self.stack=W.QStackedWidget();self.stack.setObjectName('sub')
        tabbuttons=[]
        for i,title in enumerate(['轮廓','遮挡','构图','图层']):
            t=btn(title,lambda n=i:self.switch(n));t.setCheckable(True)
            self.tabs.addButton(t,i);tabbuttons.append(t)
        tabbuttons[0].setChecked(True)
        line(right,*tabbuttons)
        def page():
            p=W.QWidget();p.setObjectName('sub');self.stack.addWidget(p)
            return col(p,(0,2,0,0),9)
        l=page()
        line(l,self.tool('outline','描壳面'),self.tool('hole','描开孔'))
        line(l,btn('左上镜头孔',self.preset),btn('清空开孔',lambda:self.option('holes',[])))
        self.outline_info=lbl('','hint');l.addWidget(self.outline_info)
        self.default_shape=btn('恢复圆角轮廓',lambda:self.option('outline',[]),'quiet')
        l.addWidget(self.default_shape)
        self.parameter(l,'radius','圆角',0,50)
        self.parameter(l,'inset','内缩',-10,25)
        self.parameter(l,'feather','羽化',0,6)
        l.addStretch()
        l=page()
        self.opt(l,'protect','自动保护手指（素色壳）')
        self.opt(l,'clean','修补白色定位点')
        cut(l)
        line(l,self.tool('hide','保留原片'),self.tool('show','补回图案'))
        line(l,self.tool('erase','橡皮擦'),btn('清空本帧',self.clear_brush))
        self.radius=spin(1,200,self.canvas.set_radius);self.radius.setValue(18)
        line(l,lbl('画笔半径','hint'),None,self.radius,lbl('px','hint'))
        l.addWidget(lbl('画笔只修改当前帧。检查指甲和壳体交界处，可切到遮罩视图查看。','hint',True))
        self.hide_range_btn=btn('选区不贴图',self.toggle_range,'quiet','适合整段背面完全不可见的镜头。可撤销。')
        l.addWidget(self.hide_range_btn)
        l.addStretch()
        l=page()
        self.parameter(l,'ratio','高宽比 %',50,350)
        self.parameter(l,'zoom','放大 %',50,250)
        self.parameter(l,'dx','左右',-80,80)
        self.parameter(l,'dy','上下',-80,80)
        l.addWidget(btn('重置构图',self.reset_art,'quiet'))
        l.addWidget(lbl('图案等比铺满。高宽比应按实物的印刷区域设置，超出图案时延展边缘。','hint',True));l.addStretch()
        l=page()
        self.opt(l,'use_plate','使用精修印刷蒙版')
        self.opt(l,'relight','保留壳面光影')
        self.layer_info=lbl('尚未生成图层','hint',True);l.addWidget(self.layer_info)
        self.bake_btn=btn('生成手指与去点图层',lambda:self.process('bake'),'track')
        l.addWidget(self.bake_btn)
        l.addWidget(lbl('适合五点素壳。精修印刷蒙版已含开孔与手指。切换到「遮挡」可用画笔逐帧修正。','hint',True))
        l.addStretch()
        right.addWidget(self.stack)
        right.addStretch(1)
        self.batch=btn('批量换图导出',self.batch_export)
        right.addWidget(self.batch)
        deck=W.QWidget();deck.setObjectName('deck');work.addWidget(deck)
        dl=col(deck,(17,4,17,9),3)
        self.timeline=Timeline();self.timeline.setRange(0,0);self.timeline.valueChanged.connect(self.seek);dl.addWidget(self.timeline)
        self.play_btn=btn('播放',self.play,'','空格播放区间，预览速度取决于合成耗时')
        self.frame_num=spin(0,0,self.timeline.setValue,61)
        self.maximum=lbl('/  0','hint');self.clock=lbl('','time')
        self.coverage=lbl('','hint')
        line(dl,btn('上一帧',lambda:self.step(-1)),self.play_btn,btn('下一帧',lambda:self.step(1)),self.frame_num,self.maximum,
             self.clock,None,self.coverage,btn('上个关键帧',lambda:self.next_key(-1),'quiet'),
             btn('下个关键帧',lambda:self.next_key(1),'quiet'),spacing=8)
        self.msg=lbl('','hint');self.msg.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        self.msg.setIndent(12)
        self.cancel=btn('取消任务',self.stop_job,'cancel')
        self.progress=W.QProgressBar();self.progress.setTextVisible(False);self.progress.setFixedWidth(240)
        self.cancel.hide();self.progress.hide()
        actions=line(outer,self.msg,self.progress,self.cancel,btn('查看输出',self.output_folder,'quiet'))
        actions.setStretchFactor(self.msg,1)
        self.tools['edit'].setChecked(True)
        for key,fn in [('Left',lambda:self.step(-1)),('Right',lambda:self.step(1)),('Space',self.play),
                       ('Ctrl+Z',self.undo),('Ctrl+S',self.save),('Ctrl+O',self.open_video)]:
            W.QShortcut(G.QKeySequence(key),self.screen,activated=fn)

    def opt(self,l,key,name):
        c=check(name,lambda v:self.option(key,v));self.controls[key]=c;l.addWidget(c)
    def parameter(self,l,key,name,a,b):
        value=spin(a,b,lambda v:self.option(key,v),48)
        slider=W.QSlider(Qt.Horizontal);slider.setRange(a,b);slider.setTracking(False)
        slider.valueChanged.connect(value.setValue);value.valueChanged.connect(slider.setValue)
        slider.sliderMoved.connect(lambda v:self.log(f'{name}    {v}    松开滑块应用'))
        self.controls[key]=value
        self.controls[key+'_slider']=slider
        line(l,lbl(name,'hint'),slider,value)
    def sync(self):
        for key,obj in self.controls.items():setval(obj,self.d[key.replace('_slider','')])
        layers=self.d['layers']
        self.controls['use_plate'].setEnabled(bool(layers.get('print')))
        self.controls['use_fg'].setEnabled(bool(layers.get('fg')))
        baked=bool(layers.get('print')) and self.d['use_plate']
        self.controls['protect'].setEnabled(not baked)
        self.controls['protect'].setToolTip('精修印刷蒙版已包含手指区域' if baked else '')
        self.layer_info.setText('   '.join(f'{name} {len(layers[k])} 帧' for k,name in
            [('patch','去点'),('hold','手指'),('print','印刷'),('fg','前景')] if layers.get(k)) or '尚未生成图层')
        for field,obj in [('start',self.start),('end',self.end)]:
            with C.QSignalBlocker(obj):obj.setRange(0,self.video.count-1);obj.setValue(self.d[field])
        self.outline_info.setText('已用精修蒙版，修改轮廓可切换' if baked else
            ('自绘壳面' if self.d['outline'] else '默认圆角')+f"   ·   {len(self.d['holes'])} 个开孔")
        self.default_shape.setEnabled(bool(self.d['outline']))
        for key in ['radius','inset','radius_slider','inset_slider']:self.controls[key].setEnabled(not self.d['outline'])
        self.reindex()
    def tool(self,name,title):
        b=btn(title,lambda:self.select(name))
        b.setCheckable(True);self.tools[name]=b;return b
    def switch(self,n):
        self.stack.setCurrentIndex(n);self.select('edit')
    def select(self,name):
        self.pause()
        if not self.video:return
        if name in ('hide','show','erase','hole','outline') and not self.motion.visible(self.i):
            self.log('请先在当前帧完成四角标定或取消隐藏。');name='edit'
        if name in ('quad','outline','hole','key'):
            self.views[0].setChecked(True)
        if name in ('hide','show','erase') and self.pages.checkedId() not in (2,3):
            self.views[2].setChecked(True)
        if name not in ('pan','key','hide','show','erase'):
            self.guides.setChecked(True);self.canvas.set_guides(True)
        self.canvas.set_tool(name)
        for key,b in self.tools.items():b.setChecked(key==name)
        self.refresh()
        self.log({'quad':'依次点左上、右上、右下、左下。右键撤回，Esc 取消。',
                  'edit':'拖动角点调整贴图，滚轮放大。可用左右方向键逐帧检查。',
                  'outline':'沿印刷边界描点，点击首点或双击闭合。轮廓随整个平面移动。',
                  'hole':'沿摄像头、开孔等需要保留的区域描点，双击闭合。',
                  'pan':'按住鼠标拖动，双击还原。','key':'单击原片中要移除的纯色背景，远离人物和商品。'
                 }.get(name,'涂画当前帧即可，Ctrl+Z 撤销。'))
    def guides_changed(self,checked):
        if not checked:self.canvas.set_tool('edit');self.canvas.cancel()
        for key,b in self.tools.items():b.setChecked(key==self.canvas.tool)
        self.canvas.set_guides(checked)
    def log(self,text):
        self.msg.setToolTip(str(text));self.msg.setText(str(text))
    def warn(self,text):
        self.log(str(text))
        if TEST:raise RuntimeError(str(text))
        W.QMessageBox.warning(self,'手机壳模板制作器',str(text))
    def help(self,filename='使用说明.txt'):
        path=HOME/filename
        if not G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(path))):self.warn('请打开 '+str(path))
    def browse(self,folder):
        try:
            folder.mkdir(exist_ok=True,parents=True)
            if not G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(folder))):self.warn('请打开 '+str(folder))
        except OSError as exc:self.warn(exc)
    def output_folder(self):
        self.browse(self.result.parent if self.result else OUTPUT)
    def enable(self):
        has=self.video is not None
        for c in (self.save_btn,self.export_btn,self.timeline,self.frame_num,self.play_btn,self.auto,
                  self.ae_btn,self.schedule,self.bake_btn,self.multi_btn,self.refine_btn,self.hide_range_btn,
                  self.track_btn,self.start,self.end,self.batch,self.hide_btn,self.next_bad,*self.tools.values(),
                  *self.controls.values(),*self.views):
            c.setEnabled(has)
        self.undo_btn.setEnabled(bool(self.history))
        if not has:
            for key,widget in self.controls.items():
                setval(widget,pj.fresh(1)[key.replace('_slider','')])
    def update_thumbs(self):
        for i,l in enumerate([self.art_name,self.bg_name],1):
            self.thumbs[i-1].setPixmap(thumb(self.files[i],54,61))
            ellipsis(l,self.files[i].name,134)
    def touch(self,on=True):
        self.dirty=on
        label=self.path.stem if self.path else '新模板'
        ellipsis(self.name,label+('   ·   未保存' if on else ''),230)
    def leave(self):
        self.pause()
        if not self.dirty or self.video is None:return True
        q=W.QMessageBox(self);q.setWindowTitle('保留修改');q.setText('模板有未保存的修改，需要先保存吗？')
        yes=q.addButton('保存',W.QMessageBox.AcceptRole);no=q.addButton('不保存',W.QMessageBox.DestructiveRole)
        q.addButton('取消',W.QMessageBox.RejectRole);q.exec_()
        return self.save() if q.clickedButton()==yes else q.clickedButton()==no
    def open_video(self):
        self.pause()
        path,_=W.QFileDialog.getOpenFileName(self,'导入实拍视频',str(Path.home()/'Desktop'),VIDEO)
        if path:self.drop(path)
    def production(self):
        if self.job:return
        self.pause()
        from catalog import Catalog
        from batch_view import BatchDialog
        cat=Catalog(HOME)
        lock=C.QLockFile(str(cat.work/'批量制版.lock'))
        lock.setStaleLockTime(0)
        if not lock.tryLock(0):return self.warn('另一个窗口正在使用制版队列，请切回该窗口。')
        go=False
        try:
            resumed=cat.recover()
            modal=BatchDialog(self,cat)
            if resumed:modal.log(f'恢复了 {resumed} 条中断任务，点击「开始批量制版」继续。')
            modal.exec_()
            go=modal.goto_library
            modal.deleteLater()
        finally:lock.unlock()
        if go:self.library()
    def library(self):
        if self.job:return
        self.pause()
        from catalog import Catalog
        from matrix_export import LibraryDialog
        modal=LibraryDialog(self,Catalog(HOME))
        modal.exec_()
        if modal.selected_path:self.drop(modal.selected_path)
        modal.deleteLater()
    def open_template(self):
        self.pause()
        path,_=W.QFileDialog.getOpenFileName(self,'打开手机壳模板',str(LIB),PACK)
        if path:self.drop(path)
    def demo(self):
        self.open_example(DEMO)
    def open_example(self,name):
        path=example(name)
        if not path.is_file():
            return self.warn('此源码仓库不附带原视频生成的示例模板。请打开已有 .casepack，或从普通视频开始制作模板。')
        self.drop(path)
    def release(self):
        if self.video:self.video.close()
        self.video=None
        if self.cache:self.cache.cleanup()
        self.cache=None
    def drop(self,path):
        if self.job:return
        file=Path(path)
        ext=file.suffix.lower()
        if ext in pj.IMAGE:
            self.swap(1,file);return
        if ext not in (*pj.VIDEO,pj.SUFFIX):
            return self.warn('请导入支持的视频或 .casepack 模板。')
        if file.resolve().is_relative_to(CACHE.resolve()):
            return self.warn('请从模板库打开模板，或从缓存目录以外的位置导入视频。')
        if not self.leave():return
        self.timer.stop()
        tmp=None;v=None
        try:
            if ext==pj.SUFFIX:
                tmp=tempfile.TemporaryDirectory(dir=CACHE,prefix='open-')
                files,state=pj.unpack(file,tmp.name)
                v=Video(files[0]);d=pj.restore(state,v)
            else:
                files=[file,ASSETS/'山海.png',ASSETS/'窗光.jpg']
                v=Video(file);d=pj.fresh(v.count)
            p=comp.Painter(files[1],files[2],v.size)
            v.read(d['index'])
        except Exception as exc:
            if v:v.close()
            if tmp:tmp.cleanup()
            errlog(*sys.exc_info());return self.warn('无法载入，请检查视频或模板包。\n'+str(exc))
        self.release()
        self.path=file if ext==pj.SUFFIX else None
        self.d,self.cache,self.files,self.video,self.painter=d,tmp,files,v,p
        self.history.clear();self.frame_at=-1
        self.enable();self.canvas.set_frame(None)
        self.i=d['index']
        for obj in [self.timeline,self.frame_num]:
            with C.QSignalBlocker(obj):obj.setRange(0,v.count-1);obj.setValue(self.i)
        self.maximum.setText(f'/ {v.count-1}')
        ellipsis(self.source_label,files[0].name,210)
        self.info.setText(f'{v.native_size[0]} × {v.native_size[1]}   ·   {v.fps:.2f} fps   ·   {v.count/v.fps:.1f} 秒')
        self.update_thumbs();self.sync();self.touch(False)
        self.tabs.button(0).setChecked(True);self.stack.setCurrentIndex(0)
        self.views[3 if self.path else 0].setChecked(True)
        self.select('edit')
        if self.path:
            self.guides.setChecked(False);self.guides_changed(False)
            self.log('已加载模板。可直接更换图案并导出，无需重新跟踪。')
        else:self.log('先选连续镜头范围，再找一帧壳面清晰的画面，识别五点或手标四角。')
    def save(self):
        if not self.video or self.job:return False
        self.pause()
        title=self.path.stem if self.path else self.files[0].stem[:34]
        name=title+'-'+datetime.now().strftime('%m%d-%H%M%S')+pj.SUFFIX
        path,_=W.QFileDialog.getSaveFileName(self,'保存独立模板',str(LIB/name),PACK)
        if not path:return False
        auto_suffix=not path.lower().endswith(pj.SUFFIX)
        if auto_suffix:path+=pj.SUFFIX
        dest=Path(path)
        try:
            if dest.resolve().is_relative_to(CACHE.resolve()):
                raise ValueError('缓存目录会自动清理，请另选存储位置。')
            if dest.exists() and auto_suffix:
                raise FileExistsError('同名模板已存在，请换一个名称。')
            dialog=W.QProgressDialog('正在打包视频、轨迹和图片…','取消',0,0,self)
            dialog.setWindowModality(Qt.WindowModal);dialog.setMinimumDuration(300)
            dialog.setWindowTitle('保存模板')
            def cancelled():
                W.QApplication.processEvents()
                return dialog.wasCanceled()
            self.d['index']=self.i
            try:pj.pack(dest,self.files,self.d,cancelled,replace=dest.exists() and not auto_suffix)
            finally:dialog.close()
            self.path=dest;self.touch(False)
            self.log('模板已保存到 '+path)
            return True
        except InterruptedError:self.log('已取消保存，原文件保留。')
        except Exception as exc:errlog(*sys.exc_info());self.warn(exc)
        return False
    def choose_image(self,index):
        self.pause()
        path,_=W.QFileDialog.getOpenFileName(self,'选择图案' if index==1 else '选择背景',str(ASSETS),IMAGES)
        if path:self.swap(index,Path(path))
    def swap(self,index,path):
        if not self.video:return self.log('请先导入一段视频或打开模板。')
        if path.resolve().is_relative_to(CACHE.resolve()):
            return self.log('请从缓存目录以外的位置选择图片。')
        self.pause()
        files=self.files.copy();files[index]=Path(path)
        try:
            p=comp.Painter(files[1],files[2],self.video.size)
        except Exception as exc:return self.warn('读取图片失败。\n'+str(exc))
        self.files=files;self.painter=p
        if index==2:self.d['bg_on']=True;setval(self.controls['bg_on'],True)
        self.update_thumbs();self.touch();self.views[3].setChecked(True);self.refresh()
        self.log('已替换 '+path.name+'，原有轨迹和遮罩保持不变。')
    def reindex(self):
        self.motion=Motion(self.d)
        self.timeline.apply(self.d,self.motion)
        a,b=self.d['start'],self.d['end']
        self.stamp.setText(f'选中 {b-a+1} 帧    /    {(b-a+1)/self.video.fps:.2f} 秒')
        segs=pj.program(self.d)
        w,h=media_io.output_size(self.video.native_size,self.d['resolution'])
        length=sum((s['end']-s['start']+1)*(1+int(s['double'])) for s in segs)
        scope=f"{len(segs)} 段 · {segs[-1]['shot']} 镜头" if self.d['segments'] else '跟随选区'
        self.spec.setText(f'{scope}  ·  {length/self.video.fps:.2f} 秒\n{w} × {h}  '+('  + 分镜' if self.d['split_shots'] else ''))
        done=sum(self.motion.visible(i) for i in self.motion.q if a<=i<=b)
        hidden=sum(a<=i<=b for i in self.motion.hidden)
        self.hide_range_btn.setText('恢复选区贴图' if hidden==b-a+1 else '选区不贴图')
        self.missed=b-a+1-done-hidden
        self.bad=sorted(i for i,s in self.motion.s.items() if a<=i<=b and 0<s<.55 and i not in self.motion.hidden)
        self.coverage.setText(f'贴图 {done}    待查 {len(self.bad)+self.missed}    关键帧 {len(self.d["keys"])}')
        self.next_bad.setEnabled(bool(self.bad or self.missed))
        self.undo_btn.setEnabled(bool(self.history))
    def change_bound(self,k,v):
        if self.video is None:return
        a,b=self.d['start'],self.d['end']
        if k=='start':a,b=v,max(v,b)
        else:a,b=min(v,a),v
        self.d.update(start=a,end=b)
        setval(self.start,a);setval(self.end,b);self.pause();self.touch()
        self.reindex();self.refresh()
    def all_frames(self):
        if not self.video:return
        self.change_bound('start',0);self.change_bound('end',self.video.count-1)
    def mark_edge(self,k):
        if self.video:self.change_bound(k,self.i)
    def jump(self,n):
        self.pause();self.timeline.setValue(n)
    def seek(self,n):
        if not self.video:return
        self.i=int(n);setval(self.frame_num,n)
        self.canvas.cancel();self.canvas.quad=None;self.timer.start(0)
    def step(self,k):
        if not self.job and self.video:self.jump(self.i+k)
    def next_key(self,k):
        if not self.video:return
        indices=[i for i in self.d['keys'] if (i-self.i)*k>0]
        if indices:self.jump(min(indices,key=lambda i:abs(i-self.i)))
        else:self.log('这个方向没有其他关键帧。')
    def review(self):
        if not self.video:return
        a,b=self.d['start'],self.d['end']
        for section in (range(max(a,self.i+1),b+1),range(a,min(b,self.i)+1)):
            for i in section:
                if self.motion.s.get(i,0)<.55 and i not in self.motion.hidden:
                    self.jump(i);self.log('此帧跟踪不可靠，请校正四角或重新分段跟踪。');return
    def pause(self):
        self.play_timer.stop();self.play_btn.setText('播放')
    def play(self):
        if self.job or not self.video:return
        if self.play_timer.isActive():return self.pause()
        self.canvas.cancel()
        if not self.d['start']<=self.i<self.d['end']:self.timeline.setValue(self.d['start'])
        self.play_btn.setText('暂停');self.play_timer.start(max(15,round(1000/self.video.fps)))
    def advance(self):
        if self.i>=self.d['end']:self.pause()
        else:self.timeline.setValue(self.i+1)
    def read(self):
        if self.frame_at!=self.i:
            self.raw=self.video.read(self.i);self.frame_at=self.i
        return self.raw
    def refresh(self):
        if not self.video:return
        i=self.i;m=self.motion;d=self.d
        mode=['source','clean','mask','output'][self.pages.checkedId()]
        try:
            f=self.painter.render(self.read(),i,d,m,mode)
            q=m.q.get(i)
            polys=[] if d['use_plate'] and comp.tiles(d,'print',i) is not None else comp.paths(d,q)
            self.canvas.set_frame(f,q,polys)
        except Exception as ex:
            self.pause();errlog(*sys.exc_info());return self.warn(ex)
        s=m.s.get(i,0);has=i in m.q
        self.clock.setText(f'{i/self.video.fps:.2f} s')
        self.track_btn.setEnabled(has and d['start']<=i<=d['end'] and i not in m.hidden)
        st='已隐藏' if i in m.hidden else '未标定' if not has else '关键帧' if i in d['keys'] else '跟踪丢失' if not s else '待复核' if s<.55 else '已跟踪'
        for seg in d['segments']:
            if seg['start']<=i<=seg['end']:
                st=f"镜头 {seg['shot']}  ·  {seg['name']}  ·  "+st
                break
        if not d['start']<=i<=d['end']:st+='  ·  区间外'
        self.status.setText(st)
        self.hide_btn.setText('恢复贴图' if i in m.hidden else '本帧不贴图')
        self.note.setText('选取印刷区的左上、右上、右下、左下四角。' if not has else
                          '跟踪不可靠。请校正本帧四角，或缩短范围重新跟踪。' if s<.55 else
                          '可拖动四角修正。不同镜头请分段跟踪，范围外的轨迹保留。')

    def snapshot(self):
        self.pause()
        self.history.append((self.i,deepcopy(self.d)))
        del self.history[:-24]
    def changed(self):
        self.touch();self.sync();self.refresh()
    def undo(self):
        if not self.history or self.job:return
        self.pause();i,self.d=self.history.pop()
        self.timeline.setValue(i);self.changed();self.log('已撤销上一次设置或轨迹修改。')
    def option(self,k,v):
        if self.video is None:return
        if self.d[k]==v and not (k=='key' and self.d['use_fg']):return
        self.snapshot();self.d[k]=v
        if k in ('radius','inset','outline','holes') and self.d['layers'].get('print'):
            self.d['use_plate']=False
            self.log('已切换为自绘轮廓。可在「图层」恢复精修印刷蒙版。')
        if k in ('key','tolerance') and self.d['layers'].get('fg'):self.d['use_fg']=False
        if k=='bg_on':self.views[3].setChecked(True)
        self.changed()
    def reset_art(self):
        if not self.video:return
        self.snapshot();self.d.update(ratio=200,zoom=100,dx=0,dy=0);self.changed()
    def calibrate(self,q):
        if not self.video:return
        if not pj.valid(q):self.refresh();return self.log('四角过小或顺序不正确，请重新标定。')
        self.snapshot()
        self.d['keys'][self.i]=np.float32(q).tolist()
        self.d['hidden']=[i for i in self.d['hidden'] if i!=self.i]
        self.changed();self.select('edit')
        self.log('已记录四角。确认选区后点击「从当前帧双向跟踪」。')
    def remove_key(self):
        if not self.video:return
        if self.i not in self.d['keys']:return self.log('当前帧没有手动关键帧。')
        self.snapshot();self.d['keys'].pop(self.i);self.changed()
        self.log('已移除该帧的手动标定，保留计算出的跟踪轨迹。')
    def detect(self):
        if not self.video:return
        self.pause()
        q=tracker.detect(self.read())
        if q is None:
            self.select('quad')
            return self.log('未确认五点排列。可换一帧重试，或按左上、右上、右下、左下手标四角。')
        self.snapshot()
        self.d['keys'][self.i]=q.tolist()
        if self.i in self.d['hidden']:self.d['hidden'].remove(self.i)
        if not self.d['holes'] and not self.d['outline']:
            self.d.update(holes=[comp.camera()],radius=19,ratio=200)
        self.d.update(clean=True,protect=True)
        self.views[2].setChecked(True);self.changed();self.select('edit')
        self.log('已建议五点壳的四角和左上开孔。请核对轮廓与镜头孔，再双向跟踪。')
    def preset(self):
        if self.video:
            if not self.motion.visible(self.i):return self.log('先标定四角，再添加镜头孔。')
            hole=comp.camera()
            if hole not in self.d['holes']:self.option('holes',self.d['holes']+[hole])
            self.views[2].setChecked(True);self.select('edit')
    def polygon(self,tool,pts):
        if not self.motion.visible(self.i):return self.log('请先标定此帧四角。')
        p=comp.project(pts,self.motion.q[self.i],True).tolist()
        try:pj.check_points(p)
        except Exception as exc:return self.warn(exc)
        if tool=='outline':self.option('outline',p)
        else:self.option('holes',self.d['holes']+[p])
        self.views[2].setChecked(True);self.select('edit')
        self.log('已应用到模板的所有跟踪段。切到「合成」检查效果。')
    def stroke(self,tool,pts,r):
        if not self.motion.visible(self.i):return self.log('本帧没有可绘制的贴图。')
        self.snapshot();self.d['strokes'].setdefault(self.i,[]).append([tool,np.round(np.float64(pts),2).tolist(),r])
        self.changed()
    def clear_brush(self):
        if self.video and self.i in self.d['strokes']:
            self.snapshot();self.d['strokes'].pop(self.i);self.changed()
    def hide_frame(self):
        if not self.video:return
        self.snapshot()
        hidden=self.d['hidden']
        if self.i in hidden:hidden.remove(self.i)
        else:hidden.append(self.i)
        self.changed()
    def toggle_range(self):
        if not self.video:return
        self.snapshot()
        hidden=set(self.d['hidden']);a,b=self.d['start'],self.d['end']
        if all(i in hidden for i in range(a,b+1)):
            hidden.difference_update(range(a,b+1))
        else:hidden.update(range(a,b+1))
        self.d['hidden']=sorted(hidden)
        self.changed()
        self.log('已更新选区的贴图状态。原轨迹及手工标定均保留，可撤销。')
    def pick(self,x,y):
        f=self.read()
        key=np.median(f[max(y-3,0):y+4,max(x-3,0):x+4].reshape(-1,3),0).astype(int).tolist()
        self.snapshot();self.d.update(key=key,bg_on=True,use_fg=False)
        self.views[3].setChecked(True);self.changed();self.select('edit')
        self.log('已采样背景。调高容差可移除更多相近颜色。')
    def start_job(self,caption,func,done):
        if self.job:return
        self.pause();self.timer.stop()
        self.screen.setEnabled(False)
        self.cancel.setEnabled(True);self.cancel.show();self.progress.show();self.progress.setRange(0,0)
        self.task=caption;self.log(caption+'…');self.done=done
        self.job=Job(func)
        self.job.progress.connect(self.report)
        self.job.finished.connect(self.finish)
        self.job.start()
    def report(self,n,total):
        if not self.job or self.job.isInterruptionRequested():return
        self.progress.setRange(0,total);self.progress.setValue(n)
        self.log(f'{self.task}    {n} / {total}    {n/max(total,1):.0%}')
    def finish(self):
        j,self.job=self.job,None
        self.progress.hide();self.cancel.hide();self.screen.setEnabled(True)
        j.deleteLater()
        if j.stopped:self.log('已取消，保留原有模板和已导出的完整文件。')
        elif j.error:self.warn(j.error)
        else:self.done(j.result)
        self.done=None
    def stop_job(self):
        if self.job:
            self.job.requestInterruption();self.cancel.setEnabled(False);self.log('正在取消…')
    def track(self):
        if not self.video or self.job:return
        a,b=self.d['start'],self.d['end'];i=self.i
        if i not in self.motion.q or not a<=i<=b:return self.log('请在选区内标定四角。')
        for s in self.d['segments']:
            if s['start']<=i<=s['end']:
                a,b=max(a,s['start']),min(b,s['end'])
                break
        else:
            if self.d['segments']:return self.log('当前帧不在镜头编排内，请调整分段。')
        q=self.motion.q[i].copy()
        path=self.files[0]
        def task(progress,cancel):
            with Video(path) as vi:
                return tracker.track(vi.read,a,b,i,q,progress,cancel)
        def done(res):
            self.snapshot()
            pj.add_track(self.d,a,i,*res)
            self.views[3].setChecked(True)
            self.changed();self.select('edit')
            self.log(f'跟踪完成。区间内 {len(self.bad)} 帧待复核，{self.missed} 帧缺少有效轨迹。按「下一处待查」定位。')
        self.start_job('双向跟踪',task,done)
    def edit_shots(self):
        if not self.video or self.job:return
        self.pause()
        dlg=ShotDialog(self,self.d,self.video.count,self.video.fps,self.video.native_size,self.i)
        if dlg.exec_()!=W.QDialog.Accepted:return
        self.snapshot()
        self.d.update(dlg.settings)
        if dlg.jump is not None:
            s=next(seg for seg in pj.program(self.d) if seg['start']==dlg.jump)
            self.d.update(start=s['start'],end=s['end'])
            self.jump(dlg.jump)
        self.changed()
        self.log('导出按镜头编排执行，左侧选区用于跟踪及播放。' if self.d['segments'] else '导出将跟随当前选区。')
    def process(self,kind):
        if not self.video or self.job:return
        d=deepcopy(self.d);segments=pj.program(d)
        path=self.files[0]
        if kind!='auto' and not any(self.motion.visible(i) for i in self.motion.q):
            return self.log('请先手标四角并跟踪，或进行五点分段制版。')
        if kind=='bake' and d['layers'].get('patch') and not TEST:
            if W.QMessageBox.question(self,'重新生成图层','将重新计算编排内的手指与去点图层。原有精修印刷蒙版将被暂时关闭，可在「图层」中恢复。继续吗？',
                W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)!=W.QMessageBox.Yes:return
        def task(progress,cancel):
            with Video(path) as video:
                if kind=='auto':
                    updated,stats=plate_track.auto(video.read,d,segments,progress,cancel)
                    if stats['done'] and not d['keys'] and not d['tracks']:
                        updated.update(protect=True,clean=True)
                        if not d['holes'] and not d['outline']:
                            updated.update(holes=[comp.camera()],radius=19)
                    skipped='、'.join(stats['skipped'])
                    message=f"跟踪了 {stats['done']} 段。"+(('跳过 '+skipped+'，请手标四角或隐藏不可见帧。') if skipped else '')
                    return updated,message
                if kind=='refine':
                    updated=d;total=sum(s['end']-s['start']+1 for s in segments)
                    count=offset=0
                    for s in segments:
                        updated,stats=refine.refine(video.read,updated,s['start'],s['end'],
                            lambda n,_:progress(offset+n,total),cancel)
                        count+=stats['changed'];offset+=stats['frames']
                    message=f'已微调 {count} 帧，手工关键帧保持原位。' if count else '未找到可可靠精修的纹理位移，已保留原轨迹。'
                    return updated,message
                from layers import bake
                data=bake(video.read,d,segments,progress,cancel,fingers=True,patches=True)
                for k in ('patch','hold'):
                    timeline=d['layers'].setdefault(k,{})
                    timeline.update(data[k])
                d.update(protect=True,clean=True,use_plate=False)
                return d,'已生成遮挡与去点图层。用「去点」「遮罩」逐帧检查，画笔修正会优先使用。'
        def done(result):
            state,label=result
            self.snapshot();self.d=state
            self.views[2 if kind!='refine' else 3].setChecked(True)
            self.changed()
            self.log(label+(' 点击「下一处待查」检查缺失或低置信度帧。' if kind=='auto' else ''))
        self.start_job(dict(auto='分段识别与跟踪',refine='精修壳面轨迹',bake='生成独立图层')[kind],task,done)
    def preflight(self):
        if not self.video or self.job:return False
        self.pause()
        m=self.motion
        missing=bad=visible=0
        for s in pj.program(self.d):
            for i in range(s['start'],s['end']+1):
                if i in m.hidden:continue
                if not m.visible(i):missing+=1
                else:
                    visible+=1
                    if m.s[i]<.55:bad+=1
        if not visible and missing:
            self.warn('导出范围内没有已标定的壳面。请先手标四角或识别五点，再进行跟踪。');return False
        if missing or bad:
            return W.QMessageBox.question(self,'检查贴图覆盖',
                f'导出范围中有 {bad} 帧待查，{missing} 帧没有有效轨迹。缺少轨迹的位置会保留原壳面。是否继续导出？',
                W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)==W.QMessageBox.Yes
        return True
    def export_ae(self):
        if not self.preflight():return
        parent=W.QFileDialog.getExistingDirectory(self,'选择存放 AE 交换包的位置（含完整原片）',str(OUTPUT))
        if not parent:return
        dest=Path(parent)/datetime.now().strftime('AE-%Y%m%d-%H%M%S')
        if dest.resolve().is_relative_to(CACHE.resolve()):return self.warn('请选择缓存以外的位置。')
        d=deepcopy(self.d);files=self.files.copy()
        def done(path):
            self.result=path
            self.log('交换包已写入 '+str(path.parent)+'。在 AE 中运行 BuildCase.jsx 生成工程。')
        self.start_job('正在写入 AE 交换包',lambda p,c:ae_export.export_package(dest,files,d,p,c),done)
    def export(self):
        if not self.preflight():return
        dest=OUTPUT/(self.files[1].stem+'-'+datetime.now().strftime('%m%d-%H%M%S')+'.mp4')
        path,_=W.QFileDialog.getSaveFileName(self,'导出镜头编排' if self.d['segments'] else '导出所选区间',str(dest),'MP4 视频 (*.mp4)')
        if path:
            if not path.lower().endswith('.mp4'):path+='.mp4'
            self.queue([(self.files[1],Path(path))])
    def batch_export(self):
        if not self.preflight():return
        pics,_=W.QFileDialog.getOpenFileNames(self,'批量选择手机壳图案',str(ASSETS),IMAGES)
        if not pics:return
        folder=OUTPUT/datetime.now().strftime('批量-%Y%m%d-%H%M%S')
        self.queue([(Path(p),folder/(f'{j:03d}-'+Path(p).stem+'.mp4')) for j,p in enumerate(pics,1)])
    def queue(self,pairs):
        if any(f.exists() for _,f in pairs):
            return self.warn('输出文件已存在。请换一个文件名，原文件不会覆盖。')
        if any(f.resolve().is_relative_to(CACHE.resolve()) for _,f in pairs):
            return self.warn('缓存目录会自动清理，请另选输出位置。')
        d=deepcopy(self.d);size=self.video.size;files=self.files.copy();m=Motion(d)
        segments=pj.program(d)
        def task(progress,cancel):
            for j,(art,target) in enumerate(pairs):
                if cancel():raise InterruptedError()
                painter=comp.Painter(art,files[2],size)
                media_io.export_program(files[0],target,segments,comp.Sequence(painter,d,m),
                    lambda n,total:progress(j*total+n,total*len(pairs)),cancel,
                    resolution=d['resolution'],interpolation=d['interpolation'],
                    shot_dir=target.with_name(target.stem+'-分镜') if d['split_shots'] else None)
            return pairs[-1][1]
        def done(path):
            self.result=path;self.log(f'已通过完整解码校验，生成 {len(pairs)} 条视频。'+str(path.parent))
        self.start_job('正在合成和校验',task,done)
    def closeEvent(self,event):
        if self.job:
            event.ignore();self.log('请先取消任务或等待任务完成。');return
        if not self.leave():event.ignore();return
        self.timer.stop();self.release();event.accept()

def main():
    C.QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    C.QCoreApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    G.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app=W.QApplication(sys.argv)
    app.setStyleSheet(STYLE);app.setWindowIcon(G.QIcon(str(HOME/'模板.ico')))
    translator=C.QTranslator(app)
    if translator.load('qtbase_zh_CN',str(plugins.parent/'translations')):app.installTranslator(translator)
    try:
        for d in (CACHE,LIB,OUTPUT):d.mkdir(exist_ok=True)
        w=Window()
        w.show()
        if TEST:
            w.resize(1320,835);app.processEvents()
            if '--check-batch' in sys.argv:
                from batch_view import BatchDialog
                from matrix_export import LibraryDialog
                from catalog import Catalog
                dest=Path(sys.argv[sys.argv.index('--check-batch')+1])
                dest.mkdir(exist_ok=True,parents=True)
                cat=Catalog(HOME)
                if not example(DEMO).is_file():
                    assert w.grab().save(str(dest/'主界面.png'))
                    queue=BatchDialog(w,cat)
                    queue.resize(1320,840);queue.show();app.processEvents()
                    assert queue.rows.count()==0 and queue.grab().save(str(dest/'批量制版.png'))
                    queue.reject()
                    lib=LibraryDialog(w,cat)
                    lib.resize(1220,810);lib.show();app.processEvents()
                    assert not lib.items and lib.grab().save(str(dest/'模板库.png'))
                    lib.reject();w.close();return 0
                starter=next(LIB.glob('T001 *.casepack'),None)
                if starter is None:
                    assert w.grab().save(str(dest/'主界面.png'))
                    queue=BatchDialog(w,cat)
                    queue.resize(1320,840);queue.show();app.processEvents()
                    assert queue.rows.count()==0 and queue.grab().save(str(dest/'批量制版.png'))
                    queue.reject()
                    lib=LibraryDialog(w,cat)
                    lib.resize(1220,810);lib.show();app.processEvents()
                    assert not lib.items and lib.grab().save(str(dest/'模板库.png'))
                    lib.reject();w.close();return 0
                w.drop(starter)
                assert len(w.d['lightmaps'])>0 and w.video.count==552
                app.processEvents();assert w.grab().save(str(dest/'主界面.png'))
                queue=BatchDialog(w,cat)
                queue.resize(1320,840);queue.show();app.processEvents()
                assert queue.rows.count()>=4
                queue.timeline.setValue(190)
                app.processEvents()
                assert queue.grab().save(str(dest/'批量制版.png'))
                queue.reject()
                lib=LibraryDialog(w,cat)
                lib.resize(1220,810);lib.show()
                while lib.worker:app.processEvents();time.sleep(.02)
                lib.search.setText('T00')
                lib.select_visible()
                lib.set_images([ASSETS/(a+'.png') for a in ['山海','繁花','纯色检验','细字检验']])
                app.processEvents()
                assert len(lib.marked)>=4 and len(lib.images)==4
                assert lib.grab().save(str(dest/'模板库.png'))
                lib.reject();w.close();return 0
            if not example(DEMO).is_file():
                w.close();return 0
            w.demo();app.processEvents()
            if '--screenshot' in sys.argv:
                assert w.grab().save(sys.argv[sys.argv.index('--screenshot')+1])
            assert w.motion.visible(24) and not w.missed
            if '--verify-export' in sys.argv:
                target=Path(sys.argv[sys.argv.index('--verify-export')+1])
                w.queue([(w.files[1],target)])
                while w.job:
                    app.processEvents()
                    time.sleep(.02)
                if w.result!=target or not target.is_file():
                    raise RuntimeError('成片没有写入。')
            w.swap(1,ASSETS/'繁花.png');w.touch(False)
            w.drop(example('白点空壳 · 手指遮挡.casepack'))
            assert w.motion.visible(56) and not w.missed
            w.detect();w.undo()
            w.touch(False);w.drop(example(PRO_DEMO))
            app.processEvents()
            assert len(w.d['segments'])==9 and len(w.d['layers']['print'])==214 and not w.missed
            if '--pro-shot' in sys.argv:
                assert w.grab().save(sys.argv[sys.argv.index('--pro-shot')+1])
            w.touch(False);w.close();return 0
        if len(sys.argv)>1 and Path(sys.argv[1]).is_file():w.drop(sys.argv[1])
        elif '--demo' in sys.argv and (LIB/PRO_DEMO).exists():w.drop(LIB/PRO_DEMO)
    except Exception as exc:
        errlog(*sys.exc_info())
        if TEST:traceback.print_exc()
        else:W.QMessageBox.critical(None,'启动失败',str(exc)+'\n详细信息见程序目录的运行日志。')
        return 1
    return app.exec_()

def hook(*info):
    errlog(*info)
    if TEST:traceback.print_exception(*info)
    elif W.QApplication.instance():W.QMessageBox.warning(None,'操作未完成',str(info[1])+'\n详情见运行日志。')

if __name__=='__main__':
    sys.excepthook=hook
    sys.exit(main())
