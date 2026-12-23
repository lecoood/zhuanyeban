"""Edit a local copy of the inclusive frame/shot plan, with no rendering side effects."""
from copy import deepcopy
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from PyQt5.QtCore import Qt
from media_io import output_size


HIGHLIGHT = "#58deba"
CSS = """
QDialog#shots {background:#151b20;}
QDialog#shots QLabel {background:transparent;}
QLabel#shotsTitle {font-size:17px;font-weight:bold;}
QLabel#shotsHint {color:#b0bfca;font-size:12px;}
QLabel#shotsTotal {font-weight:bold;color:#65e3c0;}
QLabel#shotsError {color:#ffc384;font-size:12px;}
QDialog#shots QHeaderView::section {border:none;color:#a6b6c2;background:#232e37;padding:6px 0;}
QDialog#shots QTableWidget {background:#192127;border:1px solid #33404b;
    alternate-background-color:#1c252d;outline:0;border-radius:5px;}
QDialog#shots QTableWidget::item {border:none;padding:2px;color:#deebf1;}
QDialog#shots QTableWidget::item:selected {background:#1a4541;color:#a0ffe0;}
QDialog#shots QTableWidget QLineEdit {border:1px solid #55dbb5;border-radius:3px;
    background:#132022;color:#eaf5f4;selection-background-color:#20544c;padding:3px;}
QDialog#shots QTableWidget QSpinBox {color:#e9f2fa;background:#121a20;
    border:1px solid #384652;border-radius:4px;padding:2px 3px;margin:4px 5px;min-height:18px;}
QDialog#shots QCheckBox {background:transparent;}
QDialog#shots QComboBox {color:#edf5f6;border:1px solid #3e4c57;background:#222d35;border-radius:5px;
    padding:5px 8px;min-height:19px;}
QDialog#shots QComboBox QAbstractItemView {background:#222d35;color:#e5f1f7;selection-background-color:#23594e;}
QDialog#shots QPushButton {padding:5px 9px;}
QDialog#shots QPushButton#split {background:#183e39;color:#87efce;border:1px solid #366e63;}
QDialog#shots QPushButton#split:disabled {background:#243039;color:#788993;border:1px solid #34424d;}
QDialog#shots QPushButton#action:disabled {background:#27333c;color:#738694;border:1px solid #34414d;}
"""


def _segment(index, start, end, shot=None, double=False):
    return dict(name=f"{index}{'加' if double else '正'}", start=start, end=end,
                shot=index if shot is None else shot, double=double)


def _preset():
    edges = [0, 10, 42, 70, 80, 93, 102, 131, 145, 228]
    shots = [1, 1, 2, 3, 4, 5, 5, 6, 6]
    return [_segment(i, edges[i-1], edges[i]-1, shots[i-1], i in (2, 3, 4, 7, 9))
            for i in range(1, 10)]


def _label(text, name="shotsHint"):
    obj = W.QLabel(text)
    obj.setTextFormat(Qt.PlainText)
    obj.setObjectName(name)
    return obj


def _button(text, slot, kind="", tip=""):
    b = W.QPushButton(text)
    b.setAutoDefault(False)
    b.setCursor(Qt.PointingHandCursor)
    b.setObjectName(kind)
    b.clicked.connect(lambda _: slot())
    if tip:
        b.setToolTip(tip)
    return b


def _row(parent, *items):
    layout = W.QHBoxLayout()
    layout.setSpacing(7)
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(item)
    parent.addLayout(layout)


class Strip(W.QWidget):
    """Scale by source frames so the editor playhead remains on the same frame."""
    clicked = C.pyqtSignal(int)

    def __init__(self, count, current):
        super().__init__()
        self.count, self.current = count, current
        self.segments, self.selected = [], -1
        self.setFixedHeight(37)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("按原视频帧数显示。橙色竖线是当前帧，点击色块选择片段。")

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        unit = (self.width()-8)/self.count
        p.setPen(Qt.NoPen)
        p.setBrush(G.QColor("#26333c"))
        p.drawRoundedRect(C.QRectF(4, 6, self.width()-8, 25), 4, 4)
        for i, seg in enumerate(self.segments):
            w = unit * (seg["end"]-seg["start"]+1)
            if w <= 0:
                continue
            rect = C.QRectF(4.5+unit*seg["start"], 6, max(1., w-1.5), 25)
            selected = i == self.selected
            p.setPen(G.QPen(G.QColor("#a2fae5"), 1.4) if selected else Qt.NoPen)
            p.setBrush(G.QColor("#315779" if seg["double"] else "#1c5d51"))
            p.drawRoundedRect(rect, 3, 3)
            if rect.width() > 15:
                text = p.fontMetrics().elidedText(seg["name"], Qt.ElideRight, int(rect.width()-4))
                p.setPen(G.QColor("#f2fbff"))
                p.drawText(rect, Qt.AlignCenter, text)
        x = 4 + (self.current+.5)*unit
        p.setPen(G.QPen(G.QColor("#ffd38f"), 2))
        p.drawLine(C.QPointF(x, 2), C.QPointF(x, 35))

    def mousePressEvent(self, event):
        frame = int((event.x()-4)*self.count / max(1, self.width()-8))
        for i, s in enumerate(self.segments):
            if s["start"] <= frame <= s["end"]:
                self.clicked.emit(i)
                break


class ShotDialog(W.QDialog):
    """Public result: settings contains only the three plan fields. jump is optional."""
    def __init__(self, parent, d, count, fps, native_size, current):
        super().__init__(parent)
        self.count, self.fps = int(count), float(fps)
        self.current, self.native_size = int(current), tuple(native_size)
        self.jump = self.settings = None
        self._following = not d.get("segments")
        self._selection = (d.get("start", 0), d.get("end", count-1))
        self.setObjectName("shots")
        self.setWindowTitle("片段与镜头")
        self.setStyleSheet(CSS)
        self.setMinimumSize(790, 512)
        size = W.QApplication.primaryScreen().availableGeometry()
        self.resize(min(916, size.width()-18), min(700, size.height()-65))
        self._loading = False
        self._build()
        self._select_data(self.resolution, d.get("resolution", "source"))
        self._select_data(self.interpolation, d.get("interpolation", "flow"))
        self.split_shots.setChecked(bool(d.get("split_shots", False)))
        parts = deepcopy(d.get("segments") or
                         [_segment(1, d.get("start", 0), d.get("end", count-1))])
        self._fill(parts, next((i for i, s in enumerate(parts)
                                if s["start"] <= current <= s["end"]), 0), self._following)

    @staticmethod
    def _select_data(combo, value):
        combo.setCurrentIndex(max(0, combo.findData(value)))

    def _build(self):
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 15)
        layout.setSpacing(8)
        self.preset = _button("九段示例", lambda: self._fill(_preset(), 0), tip="适用于 228 帧底片，九段合并成六个镜头")
        self.preset.setEnabled(self.count == 228)
        if self.count != 228:
            self.preset.setToolTip("九段示例仅用于刚好 228 帧的底片。")
        self.equal_count = W.QSpinBox()
        self.equal_count.setRange(1, min(100, self.count))
        self.equal_count.setValue(min(6, self.count))
        self.equal_count.setFixedWidth(66)
        self.equal_count.setSuffix(" 段")
        self.equal_count.setToolTip("重新均分整条视频，所有片段恢复原速")
        self.follow = _button("跟随选区", self.follow_range, tip="导出范围跟随主界面的起止帧，手动修改分段后改为固定范围。")
        self.follow.setCheckable(True)
        _row(layout, _label("片段与镜头", "shotsTitle"),
             _label(f"   原片 {self.count} 帧  ·  当前第 {self.current} 帧"),
             None, self.follow, self.preset, _button("恢复整段", self.reset), self.equal_count,
             _button("等分", self.divide))
        self.strip = Strip(self.count, self.current)
        self.strip.clicked.connect(self._select)
        layout.addWidget(self.strip)
        self.table = t = W.QTableWidget(0, 7)
        t.setHorizontalHeaderLabels(["序号", "片段名称", "首帧", "尾帧", "镜头编号", "加帧  ×2", "输出时长"])
        t.horizontalHeader().setSectionResizeMode(W.QHeaderView.Fixed)
        t.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.Stretch)
        t.horizontalHeader().setHighlightSections(False)
        t.verticalHeader().setVisible(False)
        t.verticalHeader().setDefaultSectionSize(36)
        t.setAlternatingRowColors(True)
        t.setShowGrid(False)
        t.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        t.setSelectionMode(W.QAbstractItemView.SingleSelection)
        t.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for i, w in [(0, 56), (2, 99), (3, 99), (4, 95), (5, 90), (6, 106)]:
            t.setColumnWidth(i, w)
        t.setEditTriggers(W.QAbstractItemView.DoubleClicked | W.QAbstractItemView.EditKeyPressed)
        t.itemChanged.connect(self._name_changed)
        t.currentCellChanged.connect(self.update_info)
        layout.addWidget(t, 1)
        self.split_button = _button(f"在第 {self.current} 帧拆分", self.split, "split",
                                    "当前帧作为下一段的首帧。新片段沿用原镜头编号。")
        self.merge_button = _button("与下段合并", self.merge,
                                    tip="选中段与下一段必须连续。合并保留选中段的名称、镜头和加帧选项。")
        self.delete_button = _button("删除选段", self.remove)
        self.jump_button = _button("应用并定位首帧", self.apply_jump, tip="回到编辑器，跳到选中片段的第一帧。")
        _row(layout, self.split_button, self.merge_button, self.delete_button, None, self.jump_button)
        layout.addWidget(_label("帧号从 0 开始，包含首尾帧。双击片段名可编辑。相同编号的连续片段合成一个镜头。"))
        layout.addWidget(_label("绿色为原速，蓝色为加帧。开启加帧后，帧率保持不变，所选段时长变为两倍。"))
        self.resolution = W.QComboBox()
        self.resolution.setMinimumWidth(178)
        for text, value in [("跟随原片", "source"), ("1080p", "1080"), ("2160p", "2160")]:
            w, h = output_size(self.native_size, value)
            self.resolution.addItem(f"{text}   {w} × {h}", value)
        self.resolution.currentIndexChanged.connect(self.update_info)
        self.interpolation = W.QComboBox()
        self.interpolation.addItem("光流补帧", "flow")
        self.interpolation.addItem("相邻帧混合", "blend")
        self.interpolation.setMinimumWidth(137)
        self.interpolation.setToolTip("仅作用于开启加帧的片段。快速运动时混合模式可能出现重影。")
        self.split_shots = W.QCheckBox("同时导出分镜")
        self.split_shots.setToolTip("保留完整成片，并为每个镜头单独生成一个视频文件。")
        _row(layout, _label("输出尺寸"), self.resolution, _label("    加帧方式"), self.interpolation,
             None, self.split_shots, _label("   "+f"{self.fps:.3f}".rstrip("0").rstrip(".")+" fps"))
        self.error = _label("", "shotsError")
        self.error.setMinimumHeight(18)
        self.error.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        layout.addWidget(self.error)
        self.summary = _label("", "shotsTotal")
        self.ok = _button("应用设置", self.accept, "action")
        _row(layout, self.summary, None, _button("取消", self.reject), self.ok)

    def _select(self, i):
        self.table.setCurrentCell(i, 1)
        self.table.selectRow(i)

    def _spin(self, row, value, low, high):
        spin = W.QSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        spin.setAlignment(Qt.AlignCenter)
        spin.setKeyboardTracking(False)
        spin.valueChanged.connect(lambda _: self._edit(row))
        return spin

    def _fill(self, segments, selected, following=False):
        self._loading = True
        self._following = following
        self.follow.setChecked(following)
        t = self.table
        t.setRowCount(0)
        t.setRowCount(len(segments))
        for i, s in enumerate(segments):
            for j, val in ((0, f"{i+1:02d}"), (1, s["name"]), (6, "")):
                item = W.QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignCenter)
                if j != 1:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                t.setItem(i, j, item)
            for j, field in ((2, "start"), (3, "end"), (4, "shot")):
                t.setCellWidget(i, j, self._spin(i, s[field], 1 if j == 4 else 0,
                                                len(segments) if j == 4 else self.count-1))
            page = W.QWidget()
            page.setStyleSheet("background:transparent;")
            align = W.QHBoxLayout(page)
            align.setContentsMargins(0,0,0,0)
            check = W.QCheckBox()
            check.setChecked(s["double"])
            check.clicked.connect(lambda _, idx=i: self._edit(idx))
            align.addWidget(check, 0, Qt.AlignCenter)
            t.setCellWidget(i, 5, page)
        self._select(selected)
        self._loading = False
        self.update_info()

    def _name_changed(self, item):
        if item.column() == 1:
            self._edit(item.row())

    def _edit(self, i):
        if not self._loading:
            self._following = False
            self.follow.setChecked(False)
            if self.table.currentRow() != i:
                self._select(i)
            self.update_info()

    def segments(self):
        t = self.table
        return [dict(name=t.item(i,1).text().strip(), start=t.cellWidget(i,2).value(),
                     end=t.cellWidget(i,3).value(), shot=t.cellWidget(i,4).value(),
                     double=t.cellWidget(i,5).findChild(W.QCheckBox).isChecked())
                for i in range(t.rowCount())]

    @staticmethod
    def _compact(items):
        prior, number = None, 0
        for item in items:
            if item["shot"] != prior:
                number += 1
                prior = item["shot"]
            item["shot"] = number

    def reset(self):
        self._fill([_segment(1, 0, self.count-1)], 0)

    def follow_range(self):
        self._fill([_segment(1, *self._selection)], 0, True)

    def divide(self):
        n = self.equal_count.value()
        edges = [i*self.count//n for i in range(n+1)]
        self._fill([_segment(i+1, edges[i], edges[i+1]-1) for i in range(n)], 0)

    def split(self):
        items = self.segments()
        for i, s in enumerate(items):
            if s["start"] < self.current <= s["end"]:
                new = dict(s, name=s["name"][:26]+" · 2", start=self.current)
                s["end"] = self.current-1
                items.insert(i+1, new)
                self._fill(items, i+1)
                break

    def merge(self):
        items = self.segments()
        i = self.table.currentRow()
        if 0 <= i < len(items)-1 and items[i]["end"]+1 == items[i+1]["start"]:
            items[i]["end"] = items.pop(i+1)["end"]
            self._compact(items)
            self._fill(items, i)

    def remove(self):
        items = self.segments()
        i = self.table.currentRow()
        if 0 <= i < len(items) and len(items) > 1:
            items.pop(i)
            self._compact(items)
            self._fill(items, min(i, len(items)-1))

    def _problem(self, items):
        if not items:
            return "请至少保留一个片段。"
        end, shot = -1, 0
        for i, s in enumerate(items, 1):
            if not s["name"] or len(s["name"]) > 32:
                return f"第 {i} 段需要 1 至 32 字的名称。"
            if not 0 <= s["start"] <= s["end"] < self.count:
                return f"第 {i} 段的首帧不能大于尾帧。"
            if s["start"] <= end:
                return f"第 {i} 段与前一段重叠或顺序错误。首帧至少应为 {end+1}。"
            if s["shot"] not in (shot, shot+1):
                return f"第 {i} 段的镜头编号应为 {shot} 或 {shot+1}。" if shot else "首段镜头编号必须是 1。"
            end, shot = s["end"], s["shot"]
        return ""

    def update_info(self, *_args):
        if self._loading:
            return
        items = self.segments()
        i = self.table.currentRow()
        self.strip.segments, self.strip.selected = items, i
        self.strip.update()
        error = self._problem(items)
        self.ok.setEnabled(not error)
        self.jump_button.setEnabled(not error and i >= 0)
        self.merge_button.setEnabled(0 <= i < len(items)-1 and items[i]["end"]+1 == items[i+1]["start"])
        self.delete_button.setEnabled(len(items)>1 and i>=0)
        self.split_button.setEnabled(not error and any(x["start"] < self.current <= x["end"] for x in items))
        counts = [max(0, s["end"]-s["start"]+1) for s in items]
        frames = [n*(2 if s["double"] else 1) for n,s in zip(counts,items)]
        with C.QSignalBlocker(self.table):
            for j, n in enumerate(frames):
                self.table.item(j,6).setText(f"{n/self.fps:.2f} 秒")
        if not error:
            notes = []
            if sum(counts)<self.count:
                notes.append(f"未编入的 {self.count-sum(counts)} 帧将跳过。")
            if max(output_size(self.native_size, self.resolution.currentData())) > max(self.native_size):
                notes.append("所选尺寸大于原片，放大不会增加细节。")
            error = "  ".join(notes)
        self.error.setText(error)
        self.summary.setText(f"{len(items)} 段   ·   {len(set(s['shot'] for s in items))} 个镜头   ·   "
                             f"{sum(frames)} 帧   ·   {sum(frames)/self.fps:.2f} 秒")

    def _apply(self, jump):
        items = self.segments()
        if self._problem(items):
            self.update_info()
            return
        self.settings = dict(segments=[] if self._following else items, resolution=self.resolution.currentData(),
                             interpolation=self.interpolation.currentData(), split_shots=self.split_shots.isChecked())
        self.jump = items[self.table.currentRow()]["start"] if jump else None
        super().accept()

    def apply_jump(self):
        self._apply(True)

    def accept(self):
        self._apply(False)
