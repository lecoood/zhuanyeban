"""Video-coordinate point, mask, and colour tools for the template editor."""
from math import hypot

import numpy as np
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W


Qt, P, Rect = C.Qt, C.QPointF, C.QRectF
ACCENT = "#57dfbe"
WARM = "#ffc475"
BRUSHES = {"hide": "#ff967e", "show": ACCENT, "erase": "#e5ecff"}
TOOLS = {"edit", "quad", "outline", "hole", "key", "pan", *BRUSHES}
ORDER = ["左上", "右上", "右下", "左下"]


def _data(points):
    return np.array(points, dtype=np.float64, copy=True).reshape(-1, 2)


def _turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _valid_quad(q):
    """Coordinates increase down the screen, so clockwise has positive turns."""
    return all(_turn(q[i-2], q[i-1], q[i]) > 1e-6 for i in range(4))


def _polygon_error(points):
    if len(points) < 3:
        return "至少需要三个点，再点击首点闭合。"
    area = 0.
    for i, b in enumerate(points):
        a = points[i-1]
        area += a[0]*b[1] - b[0]*a[1]
        for j in range(i+2, len(points)):
            if i == 0 and j == len(points)-1:
                continue
            c, d = points[j-1], points[j]
            if (max(a[0], b[0]) < min(c[0], d[0]) or max(c[0], d[0]) < min(a[0], b[0])
                    or max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1])):
                continue
            if _turn(a, b, c) * _turn(a, b, d) <= 0 and _turn(c, d, a) * _turn(c, d, b) <= 0:
                return "轮廓线相交，请右键撤回后重新描点。"
    return "轮廓面积太小，请重新描点。" if abs(area) < 1 else ""


class Canvas(W.QWidget):
    """All input/output coordinates are full-resolution source pixel centres."""
    quad_changed = C.pyqtSignal(object)
    polygon_done = C.pyqtSignal(str, object)
    stroke_done = C.pyqtSignal(str, object, int)
    picked = C.pyqtSignal(int, int)
    open_requested = C.pyqtSignal()
    file_dropped = C.pyqtSignal(str)
    message = C.pyqtSignal(str)
    zoom_changed = C.pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)
        self.setMinimumSize(180, 180)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setAccessibleName("模板预览与四角校准")
        self._image = G.QImage()
        self.quad = None
        self.polygons = []
        self.tool = "edit"
        self.guides = True
        self.radius = 20
        self.zoom = 1.
        self._offset = P()
        self._pointer = None
        self._drop = False
        self._space = False
        self._pending = []
        self._clear_drag()
        self._cursor()

    def sizeHint(self):
        return C.QSize(540, 640)

    def set_frame(self, frame, quad=None, polygons=None):
        previous = self._image.size()
        if frame is None:
            self._image = G.QImage()
            self.quad, self.polygons = None, []
        else:
            data = np.ascontiguousarray(frame, dtype=np.uint8)
            if data.ndim != 3 or data.shape[2] != 3 or not data.size:
                raise ValueError("请传入 BGR 三通道图像。")
            h, w = data.shape[:2]
            self._image = G.QImage(data.data, w, h, data.strides[0], G.QImage.Format_BGR888).copy()
            q = _data(quad) if quad is not None else None
            self.quad = q if q is not None and len(q) == 4 and np.isfinite(q).all() else None
            self.polygons = []
            for poly in polygons if polygons is not None else ():
                p = _data(poly) if poly is not None else None
                self.polygons.append(p if p is not None and np.isfinite(p).all() else _data([]))
        self.cancel()
        if previous != self._image.size():
            self.fit()

    def set_tool(self, tool):
        if tool not in TOOLS:
            raise ValueError(f"未知画布工具 {tool}")
        if tool != self.tool:
            self.tool = tool
            self.cancel()

    def set_guides(self, show):
        self.guides = bool(show)
        self._cursor()
        self.update()

    def set_radius(self, radius):
        self.radius = max(1, int(radius))
        self.update()

    def fit(self):
        self.zoom = 1.
        self._offset = P()
        self.zoom_changed.emit(self.zoom)
        self._cursor()
        self.update()

    def _clear_drag(self):
        self._corner = None
        self._trial = None
        self._pan = None
        self._stroke = []
        self._invalid = False

    def cancel(self):
        self._pending.clear()
        self._clear_drag()
        self._cursor()
        self.update()

    def _scale(self):
        return self.zoom * min((self.width()-24)/max(1, self._image.width()),
                               (self.height()-24)/max(1, self._image.height()))

    def _center(self):
        return P(self.width()*.5, self.height()*.5)

    def _rect(self):
        size = C.QSizeF(self._image.size()) * self._scale()
        r = Rect(P(), size)
        r.moveCenter(self._center()+self._offset)
        return r

    def _loc(self, point):
        return self._rect().topLeft() + P(point[0]+.5, point[1]+.5)*self._scale()

    def _pixel(self, pos):
        p = (pos - self._rect().topLeft()) / self._scale()
        return (min(max(p.x()-.5, 0.), self._image.width()-1),
                min(max(p.y()-.5, 0.), self._image.height()-1))

    def _inside(self, pos):
        return pos is not None and not self._image.isNull() and self._rect().contains(pos)

    def _limit_pan(self):
        rect = self._rect()
        # Even a narrow, zoomed portrait can move under the mouse. Leave at
        # least part of the canvas in view so that a drag can be reversed.
        x = max(0., (rect.width()+self.width())*.5 - 54.)
        y = max(0., (rect.height()+self.height())*.5 - 54.)
        self._offset = P(max(-x, min(self._offset.x(), x)), max(-y, min(self._offset.y(), y)))

    def _hit(self, pos):
        if pos is None or not self.guides or self.quad is None or self.tool != "edit":
            return None
        dist = [C.QLineF(pos, self._loc(p)).length() for p in self.quad]
        return int(np.argmin(dist)) if min(dist) <= 13 else None

    def _closing(self, pos):
        if self.tool not in ("outline", "hole") or len(self._pending) < 3:
            return False
        first = self._loc(self._pending[0])
        nearest = min(C.QLineF(first, self._loc(point)).length() for point in self._pending[1:])
        return C.QLineF(pos, first).length() < min(10., max(2., nearest*.48))

    def _cursor(self):
        if self._image.isNull():
            cursor = Qt.PointingHandCursor
        elif self._pan is not None:
            cursor = Qt.ClosedHandCursor
        elif self._space or self.tool == "pan":
            cursor = Qt.OpenHandCursor
        elif self._corner is not None or self._hit(self._pointer) is not None:
            cursor = Qt.SizeAllCursor
        elif self.tool == "edit":
            cursor = Qt.OpenHandCursor if self.zoom > 1 else Qt.ArrowCursor
        elif self.tool in BRUSHES and self._inside(self._pointer):
            cursor = Qt.BlankCursor
        else:
            cursor = Qt.CrossCursor
        if self.cursor().shape() != cursor:
            self.setCursor(cursor)

    def _poly(self, points):
        return G.QPolygonF([self._loc(p) for p in points])

    @staticmethod
    def _line(painter, poly, color, width=1.5, closed=True, dashed=False):
        painter.setBrush(Qt.NoBrush)
        draw = painter.drawPolygon if closed else painter.drawPolyline
        painter.setPen(G.QPen(G.QColor(6, 12, 16, 170), width+2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        draw(poly)
        painter.setPen(G.QPen(G.QColor(color), width, Qt.DashLine if dashed else Qt.SolidLine,
                              Qt.RoundCap, Qt.RoundJoin))
        draw(poly)

    @staticmethod
    def _dot(painter, p, color, radius, hover=False):
        if hover:
            painter.setPen(Qt.NoPen)
            shade = G.QColor(color)
            shade.setAlpha(80)
            painter.setBrush(shade)
            painter.drawEllipse(p, radius+5, radius+5)
        painter.setPen(G.QPen(G.QColor("#0b201d"), 1.6))
        painter.setBrush(G.QColor(color))
        painter.drawEllipse(p, float(radius), float(radius))

    def _empty(self, painter):
        c = self._center()
        painter.setPen(Qt.NoPen)
        painter.setBrush(G.QColor("#20272d"))
        for x in range(8, self.width(), 20):
            for y in range(8, self.height(), 20):
                painter.drawEllipse(P(x, y), .85, .85)
        w = min(self.width()-28, 324)
        h = min(self.height()-24, 194)
        rect = Rect(c.x()-w/2, c.y()-h/2, w, h)
        painter.setBrush(G.QColor("#141d21" if not self._drop else "#15312d"))
        painter.setPen(G.QPen(G.QColor(ACCENT if self._drop else "#3a4c51"), 1, Qt.DashLine))
        painter.drawRoundedRect(rect, 14, 14)
        icon = c - P(0, 31)
        painter.setPen(Qt.NoPen)
        painter.setBrush(G.QColor("#193d36"))
        painter.drawRoundedRect(Rect(icon.x()-24, icon.y()-24, 48, 48), 13, 13)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(G.QPen(G.QColor(ACCENT), 2., Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawLine(icon-P(0, 10), icon+P(0, 4))
        painter.drawPolyline(G.QPolygonF([icon-P(6, 4), icon-P(0, 10), icon+P(6, -4)]))
        painter.drawPolyline(G.QPolygonF([icon+P(-11, 4), icon+P(-11, 10),
                                         icon+P(11, 10), icon+P(11, 4)]))
        font = G.QFont("Microsoft YaHei UI")
        font.setPixelSize(16 if w > 232 else 14)
        font.setWeight(G.QFont.DemiBold)
        painter.setFont(font)
        painter.setPen(G.QColor("#eff5f4"))
        painter.drawText(Rect(rect.left(), c.y()+5, w, 26), Qt.AlignCenter,
                         "松开以导入视频" if self._drop else "点击导入视频")
        font.setPixelSize(12)
        font.setWeight(G.QFont.Normal)
        painter.setFont(font)
        painter.setPen(G.QColor("#a6b7bb"))
        painter.drawText(Rect(rect.left(), c.y()+33, w, 22), Qt.AlignCenter, "也可将视频拖到这里")

    def _draw_brush(self, painter):
        painter.save()
        painter.setClipRect(self._rect())
        radius = self._scale() * (self._stroke_radius if self._stroke else self.radius)
        color = G.QColor(BRUSHES[self.tool])
        if self._stroke:
            overlay = G.QColor(color)
            overlay.setAlpha(125)
            if len(self._stroke) == 1:
                painter.setPen(Qt.NoPen)
                painter.setBrush(overlay)
                painter.drawEllipse(self._loc(self._stroke[0]), radius, radius)
            else:
                painter.setPen(G.QPen(overlay, 2*radius, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                painter.drawPolyline(self._poly(self._stroke))
        if self._inside(self._pointer) and self._pan is None and not self._space:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(G.QPen(G.QColor("#132127"), 3))
            painter.drawEllipse(self._pointer, radius, radius)
            painter.setPen(G.QPen(color, 1.5))
            painter.drawEllipse(self._pointer, radius, radius)
            self._dot(painter, self._pointer, color, 2.2)
        painter.restore()

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.fillRect(self.rect(), G.QColor("#0b0f12"))
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setRenderHint(G.QPainter.SmoothPixmapTransform)
        if self._image.isNull():
            self._empty(p)
            return
        p.drawImage(self._rect(), self._image)
        if self.guides:
            if self.quad is not None:
                q = self._trial if self._trial is not None else self.quad
                color = "#ff847a" if self._invalid else ACCENT
                self._line(p, self._poly(q), color, dashed=self.tool != "edit")
            for i, contour in enumerate(self.polygons):
                if len(contour) > 2:
                    self._line(p, self._poly(contour), "#86c9ff" if i == 0 else WARM)
            if self.quad is not None and self.tool == "edit":
                focus = self._corner if self._corner is not None else self._hit(self._pointer)
                for i, point in enumerate(q):
                    self._dot(p, self._loc(point), "#effefb" if focus == i else color, 5.5, focus == i)
        if self._pending:
            c = {"quad": ACCENT, "outline": "#86c9ff", "hole": WARM}[self.tool]
            poly = self._poly(self._pending)
            if len(poly) > 1:
                self._line(p, poly, c, closed=False)
            snap = False
            if self._inside(self._pointer):
                snap = self._closing(self._pointer)
                to = poly[0] if snap else self._pointer
                self._line(p, G.QPolygonF([poly[-1], to]), c, 1.1, False, True)
                if self.tool == "quad" and len(poly) == 3:
                    self._line(p, G.QPolygonF([to, poly[0]]), c, 1.1, False, True)
            for i, point in enumerate(poly):
                self._dot(p, point, c, 5.5 if i == 0 else 4, i == 0 and snap)
        if self.tool in BRUSHES:
            self._draw_brush(p)
        if self._drop:
            p.setPen(G.QPen(G.QColor(ACCENT), 2., Qt.DashLine))
            p.setBrush(G.QColor(75, 228, 191, 25))
            p.drawRoundedRect(Rect(self.rect()).adjusted(5, 5, -5, -5), 8, 8)

    def _point(self, pos):
        if self._closing(pos):
            self._finish()
            return
        xy = self._pixel(pos)
        if self._pending and hypot(*(np.subtract(xy, self._pending[-1]))) < .25:
            return
        self._pending.append(xy)
        if self.tool == "quad":
            if len(self._pending) == 4:
                new = _data(self._pending)
                if not _valid_quad(new):
                    self._pending.pop()
                    self.message.emit("四角不能交叉，请按左上、右上、右下、左下依次选择。右键可撤回。")
                else:
                    self.quad = new
                    self._pending.clear()
                    self.quad_changed.emit(new.copy())
            else:
                self.message.emit(f"已标 {len(self._pending)} / 4 点，请点击{ORDER[len(self._pending)]}角。")
        elif len(self._pending) <= 3:
            self.message.emit("继续描点，双击或点击首点闭合，右键撤回。")
        self.update()

    def _finish(self):
        if self.tool not in ("outline", "hole"):
            return
        error = _polygon_error(self._pending)
        if error:
            self.message.emit(error)
            return
        points = _data(self._pending)
        self._pending.clear()
        self.polygon_done.emit(self.tool, points)
        self.update()

    def _undo(self):
        if self._stroke or self._corner is not None:
            self._clear_drag()
        elif self._pending:
            self._pending.pop()
            self.message.emit(f"已撤回一点，当前有 {len(self._pending)} 个点。")
        self._cursor()
        self.update()

    def mousePressEvent(self, event):
        self.setFocus(Qt.MouseFocusReason)
        pos = self._pointer = event.localPos()
        if self._image.isNull():
            if event.button() == Qt.LeftButton:
                self.open_requested.emit()
            return
        if event.button() == Qt.RightButton:
            self._undo()
            return
        if self._stroke or self._corner is not None or self._pan is not None:
            return
        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and
                (self.tool == "pan" or self._space or event.modifiers() & Qt.AltModifier)):
            self._pan = (pos-self._offset, event.button())
        elif event.button() == Qt.LeftButton:
            if self.tool == "edit":
                self._corner = self._hit(pos)
                if self._corner is not None:
                    self._trial = self.quad.copy()
                    self._start = pos
                elif self.zoom > 1:
                    self._pan = (pos-self._offset, event.button())
            elif self._inside(pos):
                if self.tool in ("quad", "outline", "hole"):
                    self._point(pos)
                elif self.tool in BRUSHES:
                    self._stroke = [self._pixel(pos)]
                    self._stroke_radius = self.radius
                elif self.tool == "key":
                    x, y = self._pixel(pos)
                    self.picked.emit(int(x+.5), int(y+.5))
        self._cursor()
        self.update()

    def _move(self, pos):
        self._pointer = pos
        if self._pan is not None:
            self._offset = pos - self._pan[0]
            self._limit_pan()
        elif self._corner is not None:
            delta = (pos - self._start)/self._scale()
            self._trial[self._corner] = self.quad[self._corner] + [delta.x(), delta.y()]
            self._invalid = not _valid_quad(self._trial)
        elif self._stroke:
            point = self._pixel(pos)
            if self._stroke[-1] != point:
                self._stroke.append(point)
        self._cursor()
        self.update()

    def mouseMoveEvent(self, event):
        if not self._image.isNull():
            self._move(event.localPos())

    def mouseReleaseEvent(self, event):
        if self._pan is not None and event.button() == self._pan[1]:
            self._move(event.localPos())
            self._pan = None
        elif event.button() == Qt.LeftButton:
            if self._corner is not None:
                self._move(event.localPos())
                pts, invalid = self._trial, self._invalid
                self._clear_drag()
                if invalid:
                    self.message.emit("四角出现交叉或重叠，已恢复。")
                elif not np.array_equal(pts, self.quad):
                    self.quad = pts
                    self.quad_changed.emit(pts.copy())
            elif self._stroke:
                self._move(event.localPos())
                points = _data(self._stroke)
                self._clear_drag()
                self.stroke_done.emit(self.tool, points, self._stroke_radius)
        self._cursor()
        self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() != Qt.LeftButton or self._image.isNull():
            return
        if self.tool in ("outline", "hole") and self._pending:
            # Some event sources omit the second press. Include the last vertex once.
            pos = event.localPos()
            if self._inside(pos) and C.QLineF(pos, self._loc(self._pending[-1])).length() > 2:
                self._point(pos)
            if self._pending:
                self._finish()
        elif self.tool in ("pan", "edit"):
            self._clear_drag()
            self.fit()

    def wheelEvent(self, event):
        if self._image.isNull() or self._corner is not None or self._pan is not None or self._stroke:
            return
        amount = event.angleDelta().y()/120 if event.angleDelta().y() else event.pixelDelta().y()/70
        anchor = self._pointer = event.posF()
        old_zoom = self.zoom
        self.zoom = min(32., max(1., self.zoom * 1.22 ** max(-12., min(12., amount))))
        delta = anchor-self._center()
        self._offset = delta-(delta-self._offset)*(self.zoom/old_zoom) if self.zoom > 1 else P()
        self._limit_pan()
        self.zoom_changed.emit(self.zoom)
        self._cursor()
        self.update()
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.cancel()
        elif event.key() == Qt.Key_Backspace:
            self._undo()
        elif event.key() in (Qt.Key_Enter, Qt.Key_Return) and self._pending:
            self._finish()
        elif event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space = True
            self._cursor()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space = False
            self._cursor()
        else:
            super().keyReleaseEvent(event)

    def leaveEvent(self, event):
        self._pointer = None
        self.update()
        super().leaveEvent(event)

    def focusOutEvent(self, event):
        self._space = False
        self._clear_drag()
        self._cursor()
        self.update()
        super().focusOutEvent(event)

    def resizeEvent(self, event):
        old = event.oldSize()
        if old.isValid() and not self._image.isNull():
            prior = min((old.width()-24)/self._image.width(), (old.height()-24)/self._image.height())
            if prior > 0:
                self._offset *= self._scale() / (prior * self.zoom)
                self._limit_pan()
        super().resizeEvent(event)

    @staticmethod
    def _dropped(mime):
        for url in mime.urls():
            if url.isLocalFile() and C.QFileInfo(url.toLocalFile()).isFile():
                return url.toLocalFile()
        return ""

    def dragEnterEvent(self, event):
        if self._dropped(event.mimeData()):
            self._drop = True
            event.acceptProposedAction()
            self.update()

    def dragLeaveEvent(self, event):
        self._drop = False
        self.update()
        event.accept()

    def dropEvent(self, event):
        self._drop = False
        path = self._dropped(event.mimeData())
        self.update()
        if path:
            event.acceptProposedAction()
            self.file_dropped.emit(path)
