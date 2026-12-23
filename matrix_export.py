"""Generate local videos with one template decode per group, no changes to editor state."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import os
from datetime import datetime
import csv
import itertools
import time
from PyQt5 import QtWidgets as W, QtCore as C, QtGui as G
from PyQt5.QtCore import Qt

import compositor as comp
import media_io
import project as pj


def _name(value, length=36):
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', str(value)).strip(" .")[:length]
    text = text.rstrip(" .") or "未命名"
    return "_"+text if Path(text).is_reserved() else text


def _check(cancel):
    if cancel():
        raise InterruptedError("批量导出已停止，已完成的视频保留。")


@contextmanager
def _open_pack(path, cancel):
    _check(cancel)
    cache = pj.HOME / "缓存"
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="matrix-", dir=cache) as temp:
        files, raw = pj.unpack(Path(path), temp)
        _check(cancel)
        with pj.Video(files[0]) as video:
            state = pj.restore(raw, video)
            if state.get('pending_keys') or state.get('pending_shape'):
                raise ValueError('标定有修改，请先重新计算并复核。')
            size, native_size, fps = video.size, video.native_size, video.fps
        motion = pj.Motion(state)
        segments = pj.program(state)
        visible = missing = uncertain = 0
        for seg in segments:
            for index in range(seg["start"], seg["end"]+1):
                if index in motion.hidden:
                    continue
                if not motion.visible(index) or (state['use_plate'] and
                         state['layers'].get('print',{}).get(index)==[]):
                    missing += 1
                else:
                    visible += 1
                    if motion.s[index] < .55:
                        uncertain += 1
        if not visible:
            raise ValueError("编排范围没有可见的已标定壳面，请先在制作器中跟踪四角并保存模板。")
        if missing:
            raise ValueError(f"有 {missing} 帧缺少有效轨迹，请先补齐或标记隐藏帧，再保存模板。")
        _check(cancel)
        yield files, state, motion, segments, size, native_size, fps, uncertain


def _template(item):
    if isinstance(item, dict):
        return item
    path = Path(item)
    return {"path":str(path), "name":path.stem}


def _record(folder, rows):
    tmp = folder/"清单.csv.tmp"
    with tmp.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.writer(stream)
        writer.writerow(["序号","模板","图案","背景","结果","文件","尺寸","帧数","耗时秒","信息"])
        for row in rows:
            data = [row.get(key,"") for key in
                    ("index","template","art","bg","status","output","size","frames","seconds","error")]
            writer.writerow(["'"+v if isinstance(v,str) and v.startswith(("=","@","+","-")) else v
                             for v in data])
    os.replace(tmp, folder/"清单.csv")


def _execute(templates, pairs, folder, progress, cancel, resolution=None, split_shots=False):
    """Run every item independently, preserve all already validated files on cancel."""
    folder = Path(folder)
    if not templates or not pairs:
        raise ValueError("请至少选择一个模板和一张图案。")
    if resolution not in (None, "source", "1080", "2160"):
        raise ValueError("未知输出尺寸。")
    if folder.resolve().is_relative_to((pj.HOME/"缓存").resolve()):
        raise ValueError("请把导出文件保存到软件缓存目录以外。")
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"清单.csv").exists() or (folder/"清单.csv.tmp").exists():
        raise FileExistsError("此目录已有导出记录，请选择新的导出目录。")
    rows = []
    occupied = set()
    for t in templates:
        title = _name(t["name"], 52)
        group = title
        count = 1
        while group.casefold() in occupied:
            count += 1
            group = f"{title}-{count}"
        occupied.add(group.casefold())
        sub = folder / group
        if sub.resolve().parent != folder.resolve():
            raise ValueError("请使用不含重定向的独立输出目录。")
        for art, bg in pairs:
            number = len(rows)+1
            name = f"{number:04d}-{_name(Path(art).stem)}"
            if bg:
                name += "-"+_name(Path(bg).stem,20)
            rows.append(dict(index=number,template=t["name"],art=str(art),bg=str(bg or "沿用模板"),
                             output=str(sub/(name+".mp4")),status="等待"))
    _record(folder, rows)
    total = len(rows)*1000
    progress(0,total)
    for k, t in enumerate(templates):
        offset = k*len(pairs)
        block = rows[offset:offset+len(pairs)]
        try:
            _check(cancel)
            if t.get("status","已入库")!="已入库":
                raise ValueError("模板尚未入库，请先完成标定和复核。")
            if t.get("missing_frames",0):
                raise ValueError("存在缺失轨迹。请先补齐或标记隐藏帧。")
            if "size" in t and "mtime" in t:
                stat=Path(t["path"]).stat()
                if (stat.st_size,stat.st_mtime_ns)!=(t["size"],t["mtime"]):
                    raise ValueError("模板文件已修改，请刷新模板库再导出。")
            with _open_pack(t["path"],cancel) as pack:
                files, state, motion, segments, size, native, fps, uncertain = pack
                if uncertain and not t.get("approved",False):
                    raise ValueError(f"有 {uncertain} 帧待复核，请确认模板后再导出。")
                output_resolution = resolution or state["resolution"]
                width,height=media_io.output_size(native,output_resolution)
                frames=sum((s["end"]-s["start"]+1)*(1+int(s["double"])) for s in segments)
                for row,(art,bg) in zip(block,pairs):
                    _check(cancel)
                    i=row["index"]-1
                    target = Path(row["output"])
                    started=time.monotonic()
                    row.update(size=f"{width}×{height}",frames=frames,status="处理中")
                    try:
                        options=state.copy()
                        if bg:
                            options["bg_on"]=True
                        painter=comp.Painter(Path(art), Path(bg) if bg else files[2],size)
                        sequence=comp.Sequence(painter,options,motion)
                        media_io.export_program(files[0], target, segments, sequence,
                            lambda a,b:progress(i*1000+int(970*a/b),total), cancel,
                            resolution=output_resolution,interpolation=state["interpolation"],
                            shot_dir=target.with_name(target.stem+"-分镜") if (
                                state["split_shots"] if split_shots is None else split_shots) else None)
                        row["status"]="完成"
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        row.update(status="失败",error=str(exc))
                    finally:
                        row["seconds"]=round(time.monotonic()-started,2)
                    _record(folder,rows)
                    progress((i+1)*1000,total)
        except InterruptedError:
            for row in rows:
                if row["status"] in ("处理中","等待"):
                    row["status"]="已取消"
            _record(folder,rows)
            raise
        except Exception as exc:
            for row in block:
                if row["status"] in ("处理中","等待"):
                    row.update(status="失败",error=str(exc))
            _record(folder,rows)
            progress((offset+len(pairs))*1000,total)
    return rows


def run_batch(templates,artworks,backgrounds,out_dir,progress,cancel,resolution=None,split_shots=False):
    pairs=list(itertools.product(artworks,backgrounds or [None]))
    return _execute([_template(t) for t in templates],pairs,Path(out_dir),progress,cancel,resolution,split_shots)


def export_matrix(items, images, folder, progress, cancel):
    """Template × artwork. Keep the saved background, resolution, timing, and shot settings."""
    rows = run_batch(items, images, [], folder, progress, cancel, split_shots=None)
    outputs = [Path(row["output"]) for row in rows if row["status"] == "完成"]
    failures = [f"{row['template']} / {Path(row['art']).name}  {row.get('error','导出失败')}"
                for row in rows if row["status"] != "完成"]
    return outputs, failures


class _Work(C.QThread):
    progress = C.pyqtSignal(int,int)

    def __init__(self, task, parent):
        super().__init__(parent)
        self.task = task
        self.result = self.error = None
        self.cancelled = False

    def run(self):
        try:
            self.result = self.task(self.progress.emit,self.isInterruptionRequested)
        except InterruptedError:
            self.cancelled = True
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class _Player(C.QThread):
    image = C.pyqtSignal(G.QImage, float, float)

    def __init__(self, item, artwork, parent):
        super().__init__(parent)
        self.item, self.art = item, artwork
        self.error = None
        self.paused = False
        self.pending = False

    def run(self):
        try:
            with TemporaryDirectory(prefix="preview-",dir=pj.HOME/"缓存") as tmp:
                files, data = pj.unpack(Path(self.item["path"]),tmp)
                if self.isInterruptionRequested():
                    return
                with pj.Video(files[0]) as video:
                    state=pj.restore(data,video)
                    painter=comp.Painter(self.art or files[1], files[2], video.size)
                    motion=pj.Motion(state)
                    segments=pj.program(state)
                    total=sum((x["end"]-x["start"]+1)*(1+int(x["double"])) for x in segments)
                    width,height=video.size
                    ratio=min(1.,640/height,800/width)
                    size=(max(2,round(width*ratio)),max(2,round(height*ratio)))
                    while not self.isInterruptionRequested():
                        elapsed=0
                        for part in segments:
                            step=2 if part["double"] else 1
                            for frame in range(part["start"],part["end"]+1):
                                while self.paused or self.pending:
                                    if self.isInterruptionRequested():
                                        return
                                    self.msleep(12)
                                if self.isInterruptionRequested():
                                    return
                                before=time.monotonic()
                                bgr=video.read(frame)
                                if size!=video.size:
                                    bgr=pj.cv.resize(bgr,size,interpolation=pj.cv.INTER_AREA)
                                data=painter.render(bgr,frame,state,motion)
                                image=G.QImage(data.data,*size,data.strides[0],G.QImage.Format_BGR888)
                                self.pending=True
                                self.image.emit(image.copy(),elapsed/video.fps,total/video.fps)
                                elapsed+=step
                                while time.monotonic()-before < step/video.fps:
                                    if self.isInterruptionRequested():
                                        return
                                    self.msleep(5)
        except Exception as exc:
            self.error=str(exc) or type(exc).__name__


class _Preview(W.QDialog):
    """Proxy playback for checking composition. Does not create temporary MP4 files."""
    def __init__(self, item, art, parent):
        super().__init__(parent)
        self.setWindowTitle("模板预览 · "+item["name"])
        self.setMinimumSize(440,430)
        screen=W.QApplication.primaryScreen().availableGeometry()
        self.resize(min(830 if item["width"]>item["height"] else 530,screen.width()-36),
                    min(795,screen.height()-68))
        main=W.QVBoxLayout(self)
        main.setContentsMargins(14,14,14,14)
        main.setSpacing(9)
        self.image=_label("正在读取模板，稍候自动播放…")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Ignored)
        self.image.setStyleSheet("background:#0c1115;")
        self.image.setWordWrap(True)
        main.addWidget(self.image,1)
        self.label=_label()
        self.toggle_btn=_button("暂停",self.toggle)
        self.toggle_btn.setEnabled(False)
        _line(main,self.toggle_btn,self.label,None,_button("关闭",self.reject))
        caption="套用 "+art.name if art else "模板自带图案"
        main.addWidget(_label(caption+"   ·   静音循环预览，未合成中间帧。"))
        (pj.HOME/"缓存").mkdir(exist_ok=True)
        self.closing=False
        self.player=_Player(item,art,self)
        self.player.image.connect(self.display)
        self.player.finished.connect(self.finished_playback)
        self.player.start()

    def toggle(self):
        self.player.paused=not self.player.paused
        self.toggle_btn.setText("播放" if self.player.paused else "暂停")

    def display(self,pic,position,duration):
        self.player.pending=False
        if self.closing:
            return
        self.toggle_btn.setEnabled(True)
        self.image.setPixmap(G.QPixmap.fromImage(pic).scaled(self.image.size(),Qt.KeepAspectRatio,
                                                              Qt.SmoothTransformation))
        self.label.setText(f"{position:05.2f}  /  {duration:.2f} 秒")

    def finished_playback(self):
        if self.closing:
            super().reject()
        elif self.player.error:
            self.image.setText("预览失败\n"+self.player.error)
            self.toggle_btn.setEnabled(False)

    def reject(self):
        if self.player.isRunning():
            self.closing=True
            self.player.requestInterruption()
            self.image.setText("正在关闭…")
        else:
            super().reject()

    def closeEvent(self,event):
        if self.player.isRunning():
            event.ignore()
            self.reject()
        else:
            event.accept()


def _button(text, handler, name="",tip=""):
    b=W.QPushButton(text)
    b.setObjectName(name)
    if tip:
        b.setToolTip(tip)
    b.setAutoDefault(False)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(lambda _: handler())
    return b


def _label(text="", name="hint"):
    label=W.QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setObjectName(name)
    return label


def _line(layout, *children):
    row=W.QHBoxLayout()
    row.setSpacing(8)
    for item in children:
        if item is None:
            row.addStretch()
        else:
            row.addWidget(item)
    layout.addLayout(row)
    return row


def _ready(item):
    return (item.get("status")=="已入库" and not item.get("missing_frames")
            and (not item.get("low_frames") or item.get("approved"))
            and item.get("tracked_frames",1)>0)


class LibraryDialog(W.QDialog):
    """Check templates for the batch. The highlighted row alone controls Open."""
    def __init__(self,parent,catalog):
        super().__init__(parent)
        self.catalog=catalog
        self.selected_path=None
        self.worker=None
        self.images=[]
        self.marked=set()
        self.items=[]
        self.visible=[]
        self.last_folder=None
        self.setWindowTitle("模板库与批量出片")
        self.setMinimumSize(850,525)
        size=W.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1130,size.width()-28),min(782,size.height()-75))
        self.setStyleSheet("""
            QLineEdit {background:#11191f;color:#eff5f7;border:1px solid #3b4a55;
              border-radius:5px;padding:6px 9px;selection-background-color:#23564c;}
            QLineEdit:focus {border:1px solid #55d6b1;}
            QComboBox QAbstractItemView {background:#242f37;color:#e8f2f9;selection-background-color:#20554d;}
            QHeaderView::section {background:#252f37;color:#bed0dc;padding:7px;border:0;}
            QTableWidget {background:#141b20;alternate-background-color:#182027;
              border:1px solid #32404b;border-radius:6px;outline:none;}
            QTableWidget::item {border:none;padding:5px;color:#d3e0ea;}
            QTableWidget::item:selected {background:#193e3d;color:#b6f6e6;}
            QTableWidget::indicator {width:14px;height:14px;border:1px solid #778796;
              border-radius:4px;background:#11191e;}
            QTableWidget::indicator:checked {background:#71e7c4;border:3px solid #347a69;width:10px;height:10px;}
            QWidget#box {background:#1c242b;border:1px solid #33404b;border-radius:7px;}
            QLabel#thumb {background:#10161a;border-radius:4px;}
            QListWidget {background:#12191f;border:1px solid #39444e;border-radius:5px;}
            QListWidget::item {padding:5px;border-radius:2px;color:#cedce4;}
            QListWidget::item:selected {background:#245349;color:#dcf8ef;}
        """)
        self._build()
        self.reload()
        self.refresh()

    def _build(self):
        host=W.QVBoxLayout(self)
        host.setContentsMargins(17,15,17,15)
        host.setSpacing(10)
        self.main=W.QWidget()
        host.addWidget(self.main,1)
        layout=W.QVBoxLayout(self.main)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(10)
        self.total=_label()
        _line(layout,_label("模板库","brand"),self.total,None,
              _button("导入模板",self.import_packs),_button("刷新",self.refresh))
        self.search=W.QLineEdit()
        self.search.setPlaceholderText("搜索模板名称、分类或文件名")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter)
        self.category=W.QComboBox()
        self.category.setMinimumWidth(126)
        self.category.setMaximumWidth(240)
        self.category.currentIndexChanged.connect(self.filter)
        self.status=W.QComboBox()
        self.status.addItems(["全部状态","已入库","待复核","未标定"])
        self.status.currentIndexChanged.connect(self.filter)
        self.status.setMinimumWidth(106)
        _line(layout,self.search,self.category,self.status,
              _button("全选可用",self.select_visible),_button("清空勾选",self.clear_marks))
        body=W.QHBoxLayout()
        body.setSpacing(13)
        layout.addLayout(body,1)
        self.table=t=W.QTableWidget(0,6)
        t.setHorizontalHeaderLabels(["选","封面","模板名称","分类","成片","状态"])
        t.setShowGrid(False)
        t.setAlternatingRowColors(True)
        t.setSelectionMode(W.QAbstractItemView.SingleSelection)
        t.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        t.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        t.setIconSize(C.QSize(48,68))
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(81)
        header=t.horizontalHeader()
        header.setHighlightSections(False)
        header.setSectionResizeMode(W.QHeaderView.Fixed)
        header.setSectionResizeMode(2,W.QHeaderView.Stretch)
        for col,width in [(0,39),(1,66),(3,93),(4,90),(5,82)]:
            t.setColumnWidth(col,width)
        t.itemChanged.connect(self.check_item)
        t.currentCellChanged.connect(self.details)
        t.cellDoubleClicked.connect(lambda i,j:self.open_template() if j!=0 else None)
        body.addWidget(t,1)
        side=W.QWidget()
        side.setObjectName("box")
        side.setFixedWidth(254)
        body.addWidget(side)
        settings=W.QVBoxLayout(side)
        settings.setContentsMargins(14,14,14,14)
        settings.setSpacing(9)
        self.open_btn=_button("打开模板",self.open_template,"track")
        self.rename_btn=_button("编辑资料",self.edit_label,"quiet")
        _line(settings,_label("当前模板","title"),None,self.rename_btn)
        self.title=_label("请选择模板","signal")
        self.meta=_label()
        self.meta.setWordWrap(True)
        for key in (self.title,self.meta):
            key.setMaximumWidth(220)
            settings.addWidget(key)
        self.preview_btn=_button("播放预览",self.preview,
                                 tip="自动播放当前模板。选中图案后可预览套图效果。")
        _line(settings,self.preview_btn,self.open_btn)
        self.review_btn=_button("确认已复核，允许批量导出",self.approve_current,"track")
        self.review_btn.hide()
        settings.addWidget(self.review_btn)
        settings.addWidget(_label("","bar"))
        _line(settings,_label("批量换款","title"),None,_button("添加图案",self.add_images))
        self.art_list=W.QListWidget()
        self.art_list.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.art_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.art_list.setIconSize(C.QSize(26,32))
        self.art_list.setMinimumHeight(55)
        settings.addWidget(self.art_list,1)
        self.remove_btn=_button("移除所选",self.remove_images,"quiet")
        self.clear_btn=_button("清空图案",lambda:self.set_images([]),"quiet")
        _line(settings,self.remove_btn,None,self.clear_btn)
        self.art_list.itemSelectionChanged.connect(self.update_total)
        settings.addWidget(_label("每个已勾选模板分别套用所有图案，\n沿用模板背景、分镜和输出尺寸。"))
        self.summary=_label("","signal")
        settings.addWidget(self.summary)
        self.export_btn=_button("开始批量导出",self.export,"action")
        self.export_btn.setMinimumHeight(38)
        settings.addWidget(self.export_btn)
        self.info=_label("勾选左侧模板并添加图案，或双击一个模板进行编辑。")
        self.info.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        self.cancel_btn=_button("停止",self.cancel,"cancel")
        self.cancel_btn.hide()
        self.folder_btn=_button("打开结果",self.browse)
        self.folder_btn.setEnabled(False)
        self.close_btn=_button("关闭",self.reject)
        row=_line(host,self.info,self.cancel_btn,self.folder_btn,self.close_btn)
        row.setStretchFactor(self.info,1)
        self.progress=W.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        host.addWidget(self.progress)

    def log(self, value):
        self.info.setToolTip(value)
        self.info.setText(self.info.fontMetrics().elidedText(value,Qt.ElideRight,max(310,self.info.width()-5)))

    def reload(self):
        self.items=self.catalog.templates()
        self.marked.intersection_update(item["id"] for item in self.items if _ready(item))
        category=self.category.currentData()
        with C.QSignalBlocker(self.category):
            self.category.clear()
            self.category.addItem("全部分类",None)
            for name in sorted({item["category"] for item in self.items}):
                self.category.addItem(name,name)
            self.category.setCurrentIndex(max(0,self.category.findData(category)))
        self.filter()

    def selected_item(self):
        i=self.table.currentRow()
        return self.visible[i] if 0<=i<len(self.visible) else None

    def filter(self,*_):
        old=self.selected_item()
        query=self.search.text().strip().casefold()
        group=self.category.currentData()
        status=self.status.currentText()
        self.visible=[t for t in self.items
                      if (not group or group==t["category"])
                      and (not self.status.currentIndex() or t["status"]==status)
                      and query in " ".join([t["name"],t["category"],Path(t["path"]).name]).casefold()]
        self.total.setText(f"显示 {len(self.visible)} / {len(self.items)} 个模板")
        table=self.table
        selected=0
        with C.QSignalBlocker(table):
            table.setRowCount(0)
            table.setRowCount(len(self.visible))
            for i,t in enumerate(self.visible):
                if old and t["id"]==old["id"]:
                    selected=i
                marked=W.QTableWidgetItem()
                if _ready(t):
                    marked.setFlags(Qt.ItemIsEnabled|Qt.ItemIsSelectable|Qt.ItemIsUserCheckable)
                    marked.setCheckState(Qt.Checked if t["id"] in self.marked else Qt.Unchecked)
                else:
                    marked.setText("—")
                    marked.setTextAlignment(Qt.AlignCenter)
                    marked.setToolTip("请先完成标定和复核，确保每帧均有有效轨迹或已标明隐藏。")
                table.setItem(i,0,marked)
                cover=W.QTableWidgetItem(G.QIcon(str(t["cover"])),"")
                table.setItem(i,1,cover)
                timing=f"{t['output_frames']/t['fps']:.2f} 秒\n{t['output_frames']} 帧"
                for col,content in enumerate([t["name"],t["category"],timing,t["status"]],2):
                    cell=W.QTableWidgetItem(content)
                    cell.setToolTip(t["path"] if col==2 else content)
                    if col!=2:
                        cell.setTextAlignment(Qt.AlignCenter)
                    if col==5:
                        cell.setForeground(G.QColor("#6be6c5" if _ready(t) else "#ffd58a"))
                    table.setItem(i,col,cell)
            if self.visible:
                table.setCurrentCell(selected,2)
        self.details()
        self.update_total()

    def details(self,*_):
        item=self.selected_item()
        self.open_btn.setEnabled(bool(item))
        self.preview_btn.setEnabled(bool(item))
        self.rename_btn.setEnabled(bool(item))
        self.review_btn.setVisible(bool(item and item['status']=='待复核' and
            not item['missing_frames'] and item['tracked_frames']))
        if not item:
            self.title.setText("暂无匹配模板")
            self.meta.setText("试试清除筛选条件或导入模板。")
            return
        self.title.setText(self.title.fontMetrics().elidedText(item["name"],Qt.ElideMiddle,217))
        self.title.setToolTip(str(item["path"]))
        self.meta.setText(f"原片  {item['width']} × {item['height']}    {item['fps']:.2f} fps\n"
                          f"缺少轨迹 {item['missing_frames']} 帧    低置信度 {item['low_frames']} 帧")

    def approve_current(self):
        item=self.selected_item()
        if not item or self.worker or item['missing_frames']:return
        if W.QMessageBox.question(self,'确认已复核',
                f"已检查「{item['name']}」中 {item['low_frames']} 个低置信度帧，确认允许批量导出？",
                W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)!=W.QMessageBox.Yes:return
        def task(progress,cancel):
            path=Path(item['path'])
            stat=path.stat()
            if (stat.st_size,stat.st_mtime_ns)!=(item['size'],item['mtime']):
                raise ValueError('文件已更新，请刷新并重新复核。')
            self.catalog.add_template(path,approved=True)
            return []
        self.run('保存复核记录',task,self.scanned)

    def check_item(self,cell):
        if cell.column()!=0 or not 0<=cell.row()<len(self.visible):
            return
        item=self.visible[cell.row()]
        if _ready(item) and cell.checkState()==Qt.Checked:
            self.marked.add(item["id"])
        else:
            self.marked.discard(item["id"])
        self.update_total()

    def select_visible(self):
        self.marked.update(t["id"] for t in self.visible if _ready(t))
        self.filter()

    def clear_marks(self):
        self.marked.clear()
        self.filter()

    def update_total(self):
        a,b=len(self.marked),len(self.images)
        self.summary.setText(f"{a} 模板 × {b} 图案  =  {a*b} 条")
        self.export_btn.setEnabled(bool(a*b))
        self.remove_btn.setEnabled(bool(self.art_list.selectedItems()))
        self.clear_btn.setEnabled(bool(b))

    def set_images(self,paths):
        self.images=list(dict.fromkeys(map(Path,paths)))
        self.art_list.clear()
        for path in self.images:
            reader=G.QImageReader(str(path))
            reader.setAutoTransform(True)
            reader.setScaledSize(reader.size().scaled(36,52,Qt.KeepAspectRatio))
            icon=G.QIcon(G.QPixmap.fromImage(reader.read()))
            item=W.QListWidgetItem(icon,path.name)
            item.setToolTip(str(path))
            self.art_list.addItem(item)
        self.update_total()

    def add_images(self):
        images,_=W.QFileDialog.getOpenFileNames(self,"选择多张手机壳图案",str(Path.home()/"Desktop"),
                                               "图片 ("+" ".join("*"+ext for ext in pj.IMAGE)+")")
        if images:
            self.set_images(self.images+images)

    def remove_images(self):
        self.set_images([path for i,path in enumerate(self.images) if not self.art_list.item(i).isSelected()])

    def edit_label(self):
        item=self.selected_item()
        if not item or self.worker:
            return
        dlg=W.QDialog(self)
        dlg.setWindowTitle("编辑模板资料")
        dlg.resize(370,165)
        form=W.QFormLayout(dlg)
        name=W.QLineEdit(item["name"])
        category=W.QComboBox()
        category.setEditable(True)
        category.addItems(sorted({t["category"] for t in self.items}))
        category.setCurrentText(item["category"])
        form.addRow("模板名称",name)
        form.addRow("分类",category)
        form.addRow(_label("只修改模板库资料，原文件名和路径保持不变。"))
        buttons=W.QDialogButtonBox()
        buttons.addButton("保存",W.QDialogButtonBox.AcceptRole)
        buttons.addButton("取消",W.QDialogButtonBox.RejectRole)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        if dlg.exec_()==W.QDialog.Accepted:
            try:
                self.catalog.label(item["id"],name.text(),category.currentText())
                self.reload()
                self.log("模板名称和分类已保存。")
            except Exception as exc:
                self.warn(str(exc))

    def open_template(self):
        item=self.selected_item()
        if item and not self.worker:
            path=Path(item["path"])
            if not path.is_file():
                return self.warn("模板已移动，请刷新模板库。")
            self.selected_path=path
            self.accept()

    def preview(self):
        item=self.selected_item()
        if not item or self.worker:
            return
        row=self.art_list.currentRow()
        art=self.images[row] if row>=0 and self.art_list.item(row).isSelected() else None
        try:
            dialog=_Preview(item,art,self)
            dialog.exec_()
            dialog.deleteLater()
        except Exception as exc:
            self.warn(str(exc))

    def refresh(self):
        self.run("正在刷新模板库",lambda p,c:self.catalog.scan(),self.scanned)

    def import_packs(self):
        paths,_=W.QFileDialog.getOpenFileNames(self,"导入模板",str(self.catalog.library),"模板包 (*.casepack)")
        if not paths:
            return
        def task(progress,cancel):
            errors=[]
            for i,path in enumerate(paths,1):
                _check(cancel)
                try:
                    self.catalog.add_template(Path(path))
                except Exception as exc:
                    errors.append(f"{Path(path).name}  {exc}")
                progress(i,len(paths))
            return errors
        self.run("正在读取模板",task,self.scanned)

    def scanned(self, errors):
        self.reload()
        if errors:
            self.warn(f"有 {len(errors)} 个模板无法读取。\n"+"\n".join(errors[:4]))
        else:
            self.log("模板库已更新。勾选可用模板批量出片，或双击模板进行编辑。")

    def export(self):
        items=[t for t in self.items if t["id"] in self.marked and _ready(t)]
        images=self.images.copy()
        if not items or not images or self.worker:
            return
        directory=W.QFileDialog.getExistingDirectory(self,"选择批量导出位置",str(self.catalog.home/"导出"))
        if not directory:
            return
        folder=Path(directory)/datetime.now().strftime("批量换款-%Y%m%d-%H%M%S")
        self.last_folder=folder
        self.run(f"正在导出 {len(items)*len(images)} 条视频",
                 lambda p,c:export_matrix(items,images,folder,p,c),self.exported)

    def exported(self,result):
        outputs,failures=result
        if failures:
            self.warn(f"完成 {len(outputs)} 条，失败 {len(failures)} 条。详见清单.csv。\n"+"\n".join(failures[:4]))
        else:
            self.log(f"已完成 {len(outputs)} 条视频，按模板分别保存至 {self.last_folder}")

    def browse(self):
        if self.last_folder and self.last_folder.is_dir():
            G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(self.last_folder)))

    def warn(self,message):
        self.log(message.splitlines()[0])
        W.QMessageBox.warning(self,"模板库",message)

    def run(self,title,task,done):
        if self.worker:
            return
        self.main.setEnabled(False)
        self.close_btn.setEnabled(False)
        self.cancel_btn.setVisible(done==self.exported or title=="正在读取模板")
        self.cancel_btn.setEnabled(True)
        self.progress.setRange(0,0)
        self.progress.show()
        self.job_title=title
        self.done_handler=done
        self.log(title+"…")
        self.worker=_Work(task,self)
        self.worker.progress.connect(self.show_progress)
        self.worker.finished.connect(self.finish)
        self.worker.start()

    def show_progress(self,n,total):
        if self.worker and not self.worker.isInterruptionRequested():
            self.progress.setRange(0,total)
            self.progress.setValue(n)
            self.log(f"{self.job_title}    {100*n/max(1,total):.1f}%")

    def finish(self):
        worker,self.worker=self.worker,None
        worker.deleteLater()
        self.progress.hide()
        self.cancel_btn.hide()
        self.main.setEnabled(True)
        self.close_btn.setEnabled(True)
        self.folder_btn.setEnabled(bool(self.last_folder and self.last_folder.is_dir()))
        if worker.cancelled:
            self.reload()
            self.log("已停止。已完成的视频和模板均保留。")
        elif worker.error:
            self.warn(worker.error)
        else:
            self.done_handler(worker.result)

    def cancel(self):
        if self.worker:
            self.worker.requestInterruption()
            self.cancel_btn.setEnabled(False)
            self.log("正在停止，请稍候。")

    def reject(self):
        if not self.worker:
            super().reject()

    def closeEvent(self,event):
        if self.worker:
            event.ignore()
            self.log("任务正在进行，请先停止或等待完成。")
        else:
            event.accept()
