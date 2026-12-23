"""File queue, four corner marking, and visual review for ordinary printed cases."""
from pathlib import Path
from copy import deepcopy
from threading import Event
import numpy as np
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from PyQt5.QtCore import Qt
import project as pj
from canvas import Canvas
import compositor as comp
import production_queue as jobs
from studio import line,col,btn,lbl,spin,heading,cut,Timeline,Job,VIDEO,ellipsis,setval

class BatchDialog(W.QDialog):
    modified=C.pyqtSignal()

    def __init__(self,parent,catalog):
        super().__init__(parent)
        self.cat=catalog
        self.setWindowTitle('批量制版  ·  手机壳模板制作器专业版')
        self.setMinimumSize(977,610)
        rect=W.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1350,rect.width()-30),min(872,rect.height()-68))
        self.worker=self.context=self.item=self.video=self.d=None
        self.dirty=self.retrack=False
        self.history=[]
        self.i=0
        self.goto_library=False
        self.wake=Event()
        self.wake.set()
        self.modified.connect(self.update_rows)
        self.timer=C.QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.setStyleSheet("""
          QListWidget {outline:0; background:#12191f;border:1px solid #303d47;border-radius:6px;padding:3px;}
          QListWidget::item {border-radius:5px;padding:7px 4px;color:#c9d4dc;}
          QListWidget::item:hover {background:#24313b;}
          QListWidget::item:selected {background:#1d4944;color:#d6fff3;}
          QComboBox QAbstractItemView {selection-background-color:#205349;}
          QLineEdit {background:#121a21;border:1px solid #34424c;border-radius:5px;padding:5px;}
          QProgressBar {min-height:5px;}
        """)
        self.build()
        self.reload()
        if not self.item:self.log('选择原视频，在清晰帧标出主壳的印刷区四角。可连续标定多条后一起制作。')

    def build(self):
        outer=col(self,(14,12,14,10),10)
        self.main=W.QWidget()
        outer.addWidget(self.main,1)
        top=col(self.main,spacing=10)
        self.summary=lbl('','hint')
        self.start_btn=btn('开始批量制版',self.start_all,'action')
        self.retry=btn('重试失败项',self.retry_all)
        line(top,lbl('批量制版','brand'),self.summary,None,self.retry,self.start_btn,btn('进入模板库',self.library,'track'))
        grid=W.QHBoxLayout()
        grid.setSpacing(10)
        top.addLayout(grid,1)
        def frame(width):
            p=W.QWidget()
            p.setObjectName('panel')
            if width:p.setFixedWidth(width)
            grid.addWidget(p,0 if width else 1)
            return col(p,(12,12,12,12),8)
        left=frame(256)
        heading(left,'01','视频队列')
        line(left,btn('导入文件夹',self.import_dir,'track'),btn('选择视频',self.import_files))
        self.status_filter=W.QComboBox()
        self.status_filter.addItems(['全部状态','待标定','排队中','制作中','待复核','已入库','失败'])
        self.status_filter.currentIndexChanged.connect(lambda:self.reload(self.current_id()))
        left.addWidget(self.status_filter)
        self.rows=W.QListWidget()
        self.rows.setIconSize(C.QSize(37,64))
        self.rows.setTextElideMode(Qt.ElideMiddle)
        self.rows.setSpacing(2)
        self.rows.currentItemChanged.connect(self.switch)
        left.addWidget(self.rows,1)
        self.details=lbl('选择本地 MP4 或 MOV 视频','hint',True)
        self.details.setFixedHeight(43)
        left.addWidget(self.details)

        center=frame(None)
        self.mode=W.QComboBox()
        self.mode.addItems(['原片','合成','遮罩'])
        self.mode.currentIndexChanged.connect(self.render)
        self.art=W.QComboBox()
        self.art.addItems(['山海','纯色检验','细字检验','繁花'])
        self.art.activated.connect(self.change_art)
        self.guides=W.QCheckBox('辅助线')
        self.guides.setChecked(True)
        self.canvas=Canvas()
        self.guides.clicked.connect(self.canvas.set_guides)
        self.guides.clicked.connect(lambda visible:self.canvas.set_tool('edit') if not visible else None)
        line(center,self.mode,self.art,None,self.guides,btn('适合窗口',self.canvas.fit,'quiet'))
        self.canvas.quad_changed.connect(self.calibrate)
        self.canvas.stroke_done.connect(self.stroke)
        self.canvas.polygon_done.connect(self.polygon)
        self.canvas.message.connect(self.log)
        self.canvas.file_dropped.connect(lambda p:self.import_paths([Path(p)]))
        self.canvas.open_requested.connect(self.import_files)
        center.addWidget(self.canvas,1)
        self.info=lbl('','signal')
        self.info.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        center.addWidget(self.info)
        self.timeline=Timeline()
        self.timeline.valueChanged.connect(self.seek)
        center.addWidget(self.timeline)
        self.frame_no=spin(0,0,self.timeline.setValue,58)
        self.time=lbl('','time')
        self.time.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        self.play_btn=btn('播放',self.play)
        ctl=line(center,btn('上一帧',lambda:self.step(-1)),self.play_btn,btn('下一帧',lambda:self.step(1)),
             self.frame_no,self.time,spacing=4)
        ctl.setStretchFactor(self.time,1)
        for code,delta in [('Left',-1),('Right',1)]:
            W.QShortcut(G.QKeySequence(code),self.main,activated=lambda x=delta:self.step(x))
        W.QShortcut(G.QKeySequence('Ctrl+Z'),self.main,activated=self.undo)

        right=W.QScrollArea()
        right.setWidgetResizable(True);right.setFixedWidth(290)
        right.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        box=W.QWidget();box.setObjectName('panel');right.setWidget(box)
        grid.addWidget(right)
        self.edit_area=box
        r=col(box,(12,12,12,12),8)
        heading(r,'02','标定主壳',btn('撤销',self.undo,'quiet'))
        r.addWidget(lbl('只选印刷面。依次点击左上、右上、右下、左下，避开壳框和摄像头。','hint',True))
        line(r,btn('手标四角',lambda:self.tool('quad'),'track'),btn('调整四角',lambda:self.tool('edit')))
        line(r,btn('描壳面',lambda:self.tool('outline')),btn('描开孔',lambda:self.tool('hole')),btn('移除标记',self.remove_key),spacing=4)
        self.queue_btn=btn('保存并排队，标定下一条',self.enqueue,'action')
        r.addWidget(self.queue_btn)
        cut(r)
        self.issues_no=lbl('','hint')
        heading(r,'03','异常复核',self.issues_no)
        self.issues=W.QListWidget();self.issues.setMinimumHeight(83);self.issues.setMaximumHeight(172)
        self.issues.itemClicked.connect(self.review_issue)
        r.addWidget(self.issues,1)
        self.start=spin(0,0,lambda n:self.bound(True,n),59)
        self.end=spin(0,0,lambda n:self.bound(False,n),59)
        line(r,lbl('区间','hint'),self.start,lbl('至','hint'),self.end,None,btn('整条',self.full,'quiet'))
        line(r,btn('设为起点',lambda:self.start.setValue(self.i)),btn('设为终点',lambda:self.end.setValue(self.i)))
        line(r,btn('重算选区',self.recompute,'track'),btn('不可见 / 恢复',self.hide_range))
        line(r,btn('保留手指',lambda:self.tool('hide')),btn('补回图案',lambda:self.tool('show')),btn('橡皮',lambda:self.tool('erase')),spacing=4)
        cut(r)
        heading(r,'04','确认入库')
        self.name=W.QLineEdit()
        self.name.setPlaceholderText('模板名称')
        self.name.setMaxLength(64)
        self.category=W.QComboBox();self.category.setEditable(True)
        self.category.addItems(['手持展示','大角度展示','手部遮挡','商品展示','未分类'])
        r.addWidget(self.name)
        r.addWidget(self.category)
        self.confirm=btn('确认无误，保存到模板库',self.approve,'action')
        r.addWidget(self.confirm)
        self.message=lbl('','hint')
        self.message.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        self.progress=W.QProgressBar();self.progress.setTextVisible(False)
        self.progress.setFixedWidth(174)
        self.pause_btn=btn('暂停',self.pause_job)
        self.stop_btn=btn('停止',self.stop_job,'cancel')
        self.close_btn=btn('返回编辑器',self.reject,'quiet')
        line(outer,self.message,self.progress,self.pause_btn,self.stop_btn,self.close_btn)
        for c in (self.progress,self.pause_btn,self.stop_btn):c.hide()
        for b in self.findChildren(W.QPushButton):b.setAutoDefault(False)

    def current_id(self):
        return self.item['id'] if self.item else None

    def log(self,msg):
        self.message.setText(str(msg));self.message.setToolTip(str(msg))

    def warn(self,msg):
        self.log(str(msg))
        W.QMessageBox.warning(self,'批量制版',str(msg))

    def release(self):
        self.stop()
        if self.context:self.context.__exit__(None,None,None)
        self.context=self.item=self.d=self.video=None
        self.history.clear()
        self.dirty=self.retrack=False

    def filter_items(self):
        rows=self.cat.videos()
        self.summary.setText('共 %d 条    排队 %d    待复核 %d    已入库 %d'%tuple(
            [len(rows)]+[sum(r['status']==s for r in rows) for s in ('排队中','待复核','已入库')]))
        self.start_btn.setEnabled(any(r['status']=='排队中' for r in rows))
        self.retry.setEnabled(any(r['status']=='失败' for r in rows))
        return [r for r in rows if not self.status_filter.currentIndex() or r['status']==self.status_filter.currentText()]

    def update_rows(self):
        selected=self.rows.currentItem()
        ident=selected.data(Qt.UserRole) if selected else None
        with C.QSignalBlocker(self.rows):
            self.rows.clear()
            for row in self.filter_items():
                name=self.rows.fontMetrics().elidedText(row['name'],Qt.ElideMiddle,153)
                t=W.QListWidgetItem(G.QIcon(row['cover']),f"{name}\n{row['status']}  ·  {row['duration']:.1f} 秒")
                t.setData(Qt.UserRole,row['id']);t.setSizeHint(C.QSize(184,76))
                t.setToolTip(row['error'] or row['path'])
                self.rows.addItem(t)
                if row['id']==ident:self.rows.setCurrentItem(t)

    def reload(self,prefer=None):
        if not self.flush():return
        self.release()
        self.update_rows()
        with C.QSignalBlocker(self.rows):
            selected=next((i for i in range(self.rows.count()) if self.rows.item(i).data(Qt.UserRole)==prefer),0)
            self.rows.setCurrentRow(selected)
        self.switch(self.rows.currentItem(),None)

    def switch(self,current,old):
        if self.worker:return
        if not self.flush():
            with C.QSignalBlocker(self.rows):self.rows.setCurrentItem(old)
            return
        self.release()
        self.issues.clear()
        self.canvas.set_frame(None);self.canvas.set_tool('edit')
        self.details.setText('选择本地视频或导入文件夹')
        self.timeline.runs=[];self.timeline.labels=[];self.timeline.extent=(0,0)
        self.info.setText('导入视频后，在这里标记手持主壳。')
        self.time.clear();self.name.clear();self.edit_area.setEnabled(False)
        self.issues_no.clear();self.timeline.setEnabled(False)
        if not current:return
        row=self.cat.video(current.data(Qt.UserRole))
        self.details.setText(f"{row['width']} × {row['height']}   ·   {row['frames']} 帧   ·   {row['fps']:.2f} fps\n累计计算 {row['seconds']:.1f} 秒")
        self.name.setText(row['name'])
        try:
            self.context=jobs.opened(self.cat,row)
            self.files,self.video,self.d=self.context.__enter__()
            self.item=row
            self.retrack=bool(self.d.get('pending_shape') or self.d.get('pending_keys'))
            if row.get('template_id'):
                saved=next((t for t in self.cat.templates() if t['id']==row['template_id']),None)
                if saved:
                    self.category.setCurrentText(saved['category'])
                    self.name.setText(saved['name'])
            self.i=self.d['index']
            self.art.setCurrentIndex(0)
            self.painter=comp.Painter(pj.ASSETS/'山海.png',self.files[2],self.video.size)
            for b in (self.timeline,self.frame_no,self.start,self.end):
                with C.QSignalBlocker(b):b.setRange(0,self.video.count-1)
            setval(self.timeline,self.i)
            self.frame_no.setValue(self.i)
            self.timeline.setEnabled(True)
            self.edit_area.setEnabled(True)
            made=bool(self.d['tracks'])
            with C.QSignalBlocker(self.mode):self.mode.setCurrentIndex(1 if made else 0)
            self.set_guides(not made)
            self.refresh()
            if not made:self.tool('quad')
            if row['error']:self.log('失败 · '+row['error'])
            elif self.retrack and row['status']!='排队中':
                self.log('已保存标定。请确认重算范围包含所有修改，或点「保存并排队」重算整条。')
            elif row['status']=='排队中':self.log('已保留本条标定。点击「开始批量制版」运行所有已排队任务。')
            elif row['status']=='已入库':self.log('已入库。重新标定时将保存新版本，原模板会保留。')
            elif made:self.log('点击右侧异常区间定位，必要时补标后重算选区。确认入库始终保存完整时长。')
            else:self.log('点击左上、右上、右下、左下四个角，完成后点「保存并排队」。')
        except Exception as e:
            self.release();self.log(str(e))
            self.cat.update(row['id'],status='失败',error=str(e))
            self.update_rows()

    def flush(self):
        if not self.dirty or self.d is None:return True
        try:
            self.d['index']=self.i
            status='待标定' if self.retrack or not self.d['tracks'] else '待复核'
            jobs.save_job(self.cat,self.current_id(),self.files,self.d,status,issues=self.problems())
            self.dirty=False
            return True
        except Exception as e:self.warn(e);return False

    def problems(self):
        if not self.d['tracks']:return []
        return jobs.inspect_issues(jobs.whole(self.d,self.video.count))

    def refresh(self):
        self.motion=pj.Motion(self.d)
        self.timeline.apply(self.d,self.motion)
        setval(self.start,self.d['start']);setval(self.end,self.d['end'])
        problems=self.problems()
        self.issues.clear()
        self.issues_no.setText(f'{len(problems)} 处')
        for row in problems:
            span=f"{row['start']}–{row['end']}"
            t=W.QListWidgetItem(f"{span}    {row['reason']}")
            t.setData(Qt.UserRole,row)
            if row['reason']=='缺少轨迹':t.setForeground(G.QColor('#ff987f'))
            self.issues.addItem(t)
        if not problems:
            t=W.QListWidgetItem('请先标定并制作' if not self.d['tracks'] else '未发现异常，请播放核对')
            t.setFlags(Qt.NoItemFlags);self.issues.addItem(t)
        self.confirm.setEnabled(bool(self.d['tracks']) and not self.retrack
                                and (self.item['status']=='待复核' or self.dirty))
        self.confirm.setToolTip('请先重算修改后的标定或轮廓。' if self.retrack else '保存完整时长的模板。')
        self.render()

    def render(self):
        if not self.video:return
        try:
            m=self.motion;i=self.i
            f=self.video.read(i)
            view=['source','output','mask'][self.mode.currentIndex()]
            out=self.painter.render(f,i,self.d,m,view)
            quad=m.q.get(i) if m.visible(i) else None
            self.canvas.set_frame(out,quad,comp.paths(self.d,quad) if quad is not None else [])
            status=('不可见' if i in m.hidden else '关键帧' if i in self.d['keys'] else
                    '待标定' if not m.visible(i) else '待复核' if m.s[i]<.55 else '已跟踪')
            self.info.setText(f"{status}    ·    手标 {len(self.d['keys'])} 帧    ·    不可见 {len(m.hidden)} 帧")
            self.time.setText(f'/ {self.video.count-1}   {i/self.video.fps:.2f} s')
        except Exception as e:
            self.stop();self.log(e)

    def set_guides(self,value):
        self.guides.setChecked(value);self.canvas.set_guides(value)

    def change_art(self):
        if self.video:
            self.painter=comp.Painter(pj.ASSETS/(self.art.currentText()+'.png'),self.files[2],self.video.size)
            self.mode.setCurrentIndex(1);self.set_guides(False);self.render()

    def seek(self,i):
        if self.video:
            self.i=i;setval(self.frame_no,i);self.render()

    def step(self,n):
        self.stop();self.timeline.setValue(self.i+n)

    def play(self):
        if not self.video:return
        if self.timer.isActive():return self.stop()
        if not self.start.value()<=self.i<self.end.value():self.timeline.setValue(self.start.value())
        self.canvas.set_tool('edit');self.set_guides(False)
        self.timer.start(max(10,round(1000/self.video.fps)));self.play_btn.setText('暂停')

    def stop(self):
        self.timer.stop();self.play_btn.setText('播放')

    def advance(self):
        if self.i>=self.end.value():self.stop()
        else:self.timeline.setValue(self.i+1)

    def bound(self,left,i):
        if not self.video:return
        self.stop()
        if left:self.d.update(start=i,end=max(i,self.d['end']))
        else:self.d.update(start=min(i,self.d['start']),end=i)
        setval(self.start,self.d['start']);setval(self.end,self.d['end'])
        self.timeline.apply(self.d,self.motion)

    def full(self):
        self.start.setValue(0);self.end.setValue(self.video.count-1)

    def review_issue(self,t):
        row=t.data(Qt.UserRole)
        if not row:return
        self.stop()
        self.start.setValue(max(0,row['start']-4));self.end.setValue(min(self.video.count-1,row['end']+4))
        self.timeline.setValue(row.get('frame',(row['start']+row['end'])//2))
        self.log('已选中异常区间并各延伸 4 帧。补标后点「重算选区」。不可见范围请手动设定。')

    def tool(self,key):
        if not self.video:return
        self.stop()
        if key not in ('quad','edit') and not self.motion.visible(self.i):
            self.log('请先在这一帧标定四角。');return
        self.canvas.set_tool(key)
        self.set_guides(key not in ('hide','show','erase'))
        if key in ('quad','outline','hole'):self.mode.setCurrentIndex(0)
        if key in ('hide','show','erase'):self.mode.setCurrentIndex(1)
        self.log(dict(quad='依次点印刷区左上、右上、右下、左下四角。',edit='拖动四角修正。滚轮放大，中键平移。',
                      outline='沿壳面描点，双击闭合。重算整条时应用此轮廓。',hole='沿开孔描点，双击闭合。重算整条时保护开孔。').get(key,'在当前帧涂抹，Ctrl+Z 撤销，滚轮放大。'))

    def snapshot(self,track=False):
        self.history.append((deepcopy(self.d),self.i,self.retrack,self.dirty))
        del self.history[:-12]
        self.dirty=True
        self.retrack|=track
        if track and self.i not in self.d['pending_keys']:
            self.d['pending_keys'].append(self.i)

    def undo(self):
        if not self.history:return
        self.stop()
        self.d,self.i,self.retrack,self.dirty=self.history.pop()
        setval(self.timeline,self.i);setval(self.frame_no,self.i);self.refresh()

    def calibrate(self,q):
        if not pj.valid(q):return self.log('请按顺时针标定四个角。')
        self.snapshot(True)
        self.d['keys'][self.i]=np.float32(q).tolist()
        self.d['hidden']=[j for j in self.d['hidden'] if j!=self.i]
        self.canvas.set_tool('edit');self.refresh()
        self.log('已标定。继续补充关键帧，或点「保存并排队」。已有跟踪时可以只重算选区。')

    def remove_key(self):
        if self.i in self.d['keys']:
            self.snapshot(True);self.d['keys'].pop(self.i);self.refresh()

    def polygon(self,key,pts):
        p=comp.project(pts,self.motion.q[self.i],True).tolist()
        pj.check_points(p)
        self.snapshot(True)
        if key=='hole':self.d['holes'].append(p)
        else:self.d['outline']=p
        self.d['use_plate']=False
        self.d['pending_shape']=True
        self.full();self.canvas.set_tool('edit');self.refresh()
        self.log('已更新全片轮廓，重新制版后生效。')

    def stroke(self,key,pts,r):
        if not self.motion.visible(self.i):return
        self.snapshot()
        self.d['strokes'].setdefault(self.i,[]).append([key,np.asarray(pts).tolist(),int(r)])
        self.refresh()

    def hide_range(self):
        a,b=self.d['start'],self.d['end']
        block=set(range(a,b+1))
        prev=set(self.d['hidden'])
        restore=block<=prev
        if not restore and W.QMessageBox.question(self,'壳背完全不可见',
                f'确认第 {a}–{b} 帧都看不到主壳印刷面？这些帧会保留原画面。',W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)!=W.QMessageBox.Yes:return
        self.snapshot()
        self.d['hidden']=sorted(prev-block if restore else prev|block)
        self.refresh();self.cat.review(self.current_id(),'恢复贴图' if restore else '背面不可见',f'{a}–{b}')
        self.log('已更新选区。背面重新出现后请另加关键帧，避免跨越不可见区间跟踪。')

    def enqueue(self):
        if not self.video:return
        self.full()
        if not self.add_job():return
        row=self.current_id()
        others=[v['id'] for v in self.cat.videos() if v['status']=='待标定' and row!=v['id']]
        with C.QSignalBlocker(self.status_filter):self.status_filter.setCurrentIndex(0)
        self.reload(others[0] if others else row)
        self.log('已排队。可继续标定下一条，或点「开始批量制版」。')

    def add_job(self):
        self.stop()
        if self.item['status']=='已入库' and not self.dirty:
            if W.QMessageBox.question(self,'重新计算已入库模板',
                 '当前视频已有精修模板。重新跟踪将生成新草稿，保留原模板。继续吗？',
                 W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)!=W.QMessageBox.Yes:return False
        self.d['index']=self.i
        try:jobs.enqueue(self.cat,self.current_id(),self.files,self.d)
        except Exception as e:self.warn(e);return False
        self.dirty=False
        return True

    def recompute(self):
        if self.add_job():self.process([self.current_id()])

    def approve(self):
        if not self.video:return
        self.stop()
        gaps=jobs.missing(self.d,self.video.count)
        if gaps:
            self.timeline.setValue(gaps[0])
            return self.warn(f'有 {len(gaps)} 帧缺少定位。请补标后重算，只有背面完全不可见时才标记为不可见。')
        if self.retrack:return self.warn('四角或轮廓已经修改，请重算后再确认。')
        if W.QMessageBox.question(self,'全片入库',
                f'已检查 {len(self.problems())} 处提示和 {len(self.d["hidden"])} 个不可见帧，确认保存全部 {self.video.count} 帧？',
                W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)!=W.QMessageBox.Yes:return
        try:
            self.d['index']=self.i
            path=jobs.approve(self.cat,self.current_id(),self.files,self.d,self.name.text(),self.category.currentText())
        except Exception as e:return self.warn(e)
        self.dirty=False
        pending=next((v['id'] for v in self.cat.videos() if v['status']=='待复核'),self.current_id())
        self.reload(pending)
        self.log('已保存独立模板  '+str(path))

    def retry_all(self):
        ids=[]
        for row in self.cat.videos():
            if row['status']=='失败':
                self.cat.update(row['id'],error='',status='排队中' if row['draft'] else '待标定')
                if row['draft']:ids.append(row['id'])
        if ids:self.process(ids)
        else:self.reload()

    def start_all(self):
        if not self.flush():return
        self.process([r['id'] for r in self.cat.videos() if r['status']=='排队中'])

    def process(self,ids):
        if not ids:return self.log('请先保存至少一条标定并排队。')
        self.start_work('批量制版',lambda progress,cancel:jobs.queued(self.cat,ids,progress,cancel,self.modified.emit),ids[0])

    def import_dir(self):
        path=W.QFileDialog.getExistingDirectory(self,'选择视频文件夹',str(Path.home()/'Desktop'))
        if path:self.import_paths([Path(path)])

    def import_files(self):
        paths,_=W.QFileDialog.getOpenFileNames(self,'选择原片',str(Path.home()/'Desktop'),VIDEO)
        if paths:self.import_paths([Path(p) for p in paths])

    def import_paths(self,paths):
        def task(progress,cancel):
            unique=duplicate=0
            bad=[]
            choices=[x for p in paths for x in (sorted(p.iterdir()) if p.is_dir() else [p])
                     if x.is_file() and x.suffix.lower() in pj.VIDEO]
            for i,p in enumerate(choices):
                if cancel():raise InterruptedError()
                try:
                    ident,new=self.cat.add_video(p)
                    if new:unique+=1
                    else:duplicate+=1
                except Exception as e:bad.append(f'{p.name} · {e}')
                progress(i+1,len(choices))
            return f'新增 {unique} 条，重复 {duplicate} 条，失败 {len(bad)} 条。'+'  '.join(bad[:5])
        self.start_work('导入视频',task,None)

    def start_work(self,title,task,prefer):
        if self.worker or not self.flush():return
        self.release()
        self.task=title;self.prefer=prefer
        with C.QSignalBlocker(self.status_filter):self.status_filter.setCurrentIndex(0)
        self.wake.set()
        def work(progress,cancel):
            def poll():
                while not self.wake.wait(.15):
                    if cancel():return True
                return cancel()
            return task(progress,poll)
        self.main.setEnabled(False);self.close_btn.setEnabled(False)
        self.pause_btn.setText('暂停');self.pause_btn.show()
        self.progress.show();self.progress.setRange(0,0)
        self.stop_btn.show();self.stop_btn.setEnabled(True)
        self.worker=Job(work)
        self.worker.progress.connect(self.report)
        self.worker.finished.connect(self.finish)
        self.worker.start()
        self.log(title+'…')

    def report(self,n,t):
        if self.worker and self.wake.is_set() and not self.worker.isInterruptionRequested():
            self.progress.setRange(0,t);self.progress.setValue(n)
            self.log(f'{self.task}    {100*n/max(1,t):.1f}%    已完成项目将自动保留。')

    def finish(self):
        job,self.worker=self.worker,None
        job.deleteLater()
        self.main.setEnabled(True);self.close_btn.setEnabled(True)
        for w in (self.pause_btn,self.progress,self.stop_btn):w.hide()
        self.reload(self.prefer or next((v['id'] for v in self.cat.videos() if v['status']=='待标定'),None))
        if job.error:self.warn(job.error)
        else:self.log('已停止，未完成的条目可重新开始。' if job.stopped else job.result)

    def pause_job(self):
        if self.wake.is_set():
            self.wake.clear();self.pause_btn.setText('继续');self.log('暂停中。继续将从当前进度恢复。')
        else:self.wake.set();self.pause_btn.setText('暂停')

    def stop_job(self):
        if self.worker:
            self.worker.requestInterruption();self.wake.set();self.stop_btn.setEnabled(False)
            self.log('正在停止，保留已完成项目和当前任务的标定。')

    def library(self):
        self.goto_library=True;self.reject()

    def reject(self):
        if self.worker:return self.log('请先停止任务或等待完成。')
        if self.flush():self.release();super().reject()
