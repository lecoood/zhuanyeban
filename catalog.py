"""Persistent queues and searchable local .casepack metadata.

No SQLite connection or video reader outlives a single call. Decoding and
indexing are deliberately outside write transactions so a Qt reader does not
block behind the worker analysing a large plate.
"""
from contextlib import closing, contextmanager
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import RLock

import cv2 as cv

import compositor
import project as pj


_INIT = RLock()
_MEDIA = """
    id INTEGER PRIMARY KEY, digest TEXT NOT NULL, path TEXT NOT NULL,
    name TEXT NOT NULL, cover TEXT NOT NULL, width INTEGER NOT NULL,
    height INTEGER NOT NULL, frames INTEGER NOT NULL, fps REAL NOT NULL,
    duration REAL NOT NULL, status TEXT NOT NULL,
    size INTEGER NOT NULL, mtime INTEGER NOT NULL
"""
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS templates (
    {_MEDIA},
    path_key TEXT NOT NULL UNIQUE, category TEXT NOT NULL,
    named INTEGER NOT NULL, categorized INTEGER NOT NULL,
    approved INTEGER NOT NULL, present INTEGER NOT NULL,
    output_frames INTEGER NOT NULL, tracked_frames INTEGER NOT NULL,
    missing_frames INTEGER NOT NULL, low_frames INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS template_digest ON templates(digest);
CREATE TABLE IF NOT EXISTS videos (
    {_MEDIA},
    draft TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '',
    issues TEXT NOT NULL DEFAULT '[]', seconds REAL NOT NULL DEFAULT 0,
    template_id INTEGER REFERENCES templates(id), UNIQUE(digest)
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY, video_id INTEGER NOT NULL REFERENCES videos(id),
    action TEXT NOT NULL, note TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now', 'localtime'))
);
"""


def _stamp(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _media(v):
    w, h = v.native_size
    return dict(width=w, height=h, fps=v.fps, frames=v.count, duration=v.count / v.fps)


def _cover(path, image):
    h, w = image.shape[:2]
    scale = min(1., 448 / max(h, w))
    small = cv.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv.INTER_AREA)
    ok, buf = cv.imencode(".jpg", small, [cv.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError("生成缩略图失败。")
    with TemporaryDirectory(dir=path.parent) as td:
        tmp = Path(td) / "thumbnail.jpg"
        tmp.write_bytes(buf.tobytes())
        tmp.replace(path)


def _inspect_template(path, work, cover):
    with TemporaryDirectory(dir=work, prefix="index-") as td:
        files, raw = pj.unpack(path, td)
        with pj.Video(files[0]) as v:
            state = pj.restore(raw, v)
            motion = pj.Motion(state)
            # Count actual delivery frames (possibly repeated in an edit), not
            # unused handles. Keys override failed estimates. Intentionally
            # hidden frames neither need a track nor prove a template is usable.
            missing = low = tracked = output = 0
            best = None
            selected = pj.program(state)
            for segment in selected:
                a, b = segment["start"], segment["end"]
                output += (b - a + 1) * (2 if segment["double"] else 1)
                for i in range(a, b + 1):
                    if i in motion.hidden:
                        continue
                    if not motion.visible(i) or (state['use_plate'] and
                            state['layers'].get('print',{}).get(i)==[]):
                        missing += 1
                        continue
                    tracked += 1
                    low += int(motion.s[i] < .55)
                    if best is None or i == state["index"] or (
                            best != state["index"] and motion.s[i] > motion.s[best]):
                        best = i
            if state.get("pending_keys") or state.get("pending_shape"):
                raise ValueError("此文件仍是待计算草稿，请先在批量制版中完成跟踪。")
            status = "未标定" if not tracked else "待复核" if missing or low else "已入库"
            i = best if best is not None else selected[0]["start"]
            painter = compositor.Painter(files[1], files[2], v.size)
            _cover(cover, painter.render(v.read(i), i, state, motion))
            return dict(_media(v), status=status, output_frames=output, tracked_frames=tracked,
                        missing_frames=missing, low_frames=low)


def _save(cx, table, fields, row_id=None):
    # Table and column names are internal constants or explicitly allowlisted.
    if row_id is not None:
        assignments = ", ".join(f"{key}=?" for key in fields)
        cur = cx.execute(f"UPDATE {table} SET {assignments} WHERE id=?", (*fields.values(), row_id))
        if cur.rowcount != 1:
            raise KeyError(f"记录 {row_id} 不存在。")
        return row_id
    marks = ", ".join("?" for _ in fields)
    return cx.execute(f"INSERT INTO {table} ({', '.join(fields)}) VALUES ({marks})",
                      tuple(fields.values())).lastrowid


def _video(row):
    result = dict(row)
    result["issues"] = json.loads(row["issues"])
    return result


class Catalog:
    def __init__(self, home: Path):
        self.home = Path(home).expanduser().resolve()
        self.library = self.home / "模板库"
        self.work = self.home / "工作库"
        self.covers = self.work / "封面"
        self.db = self.work / "catalog.sqlite3"
        self.library.mkdir(parents=True, exist_ok=True)
        self.covers.mkdir(parents=True, exist_ok=True)
        with _INIT, self._connect() as cx:
            cx.execute("PRAGMA journal_mode=WAL")
            cx.executescript(_SCHEMA)

    @contextmanager
    def _connect(self, write=False):
        with closing(sqlite3.connect(self.db, timeout=30)) as cx, cx:
            cx.row_factory = sqlite3.Row
            cx.execute("PRAGMA foreign_keys=ON")
            if write:
                cx.execute("BEGIN IMMEDIATE")
            yield cx

    def add_video(self, path):
        path = Path(path).expanduser().resolve(strict=True)
        if path.suffix.lower() not in pj.VIDEO:
            raise ValueError("不支持的视频格式 " + path.name)
        size, mtime = _stamp(path)
        digest = _digest(path)
        cover = self.covers / f"v-{digest}.jpg"
        with self._connect() as cx:
            exists = cx.execute("SELECT 1 FROM videos WHERE digest=?", (digest,)).fetchone()
        if not exists or not cover.is_file():
            with pj.Video(path) as v:
                info = _media(v)
                _cover(cover, v.read(min(v.count - 1, round(v.fps * .7))))
        if (size, mtime) != _stamp(path):
            raise ValueError("视频正在写入，完成后再导入。")
        with self._connect(True) as cx:
            row = cx.execute("SELECT * FROM videos WHERE digest=?", (digest,)).fetchone()
            location = dict(path=str(path), size=size, mtime=mtime, cover=str(cover))
            if row:
                old = Path(row["path"])
                if not old.is_file() or _stamp(old) != (row["size"], row["mtime"]):
                    if row["name"] == old.stem:
                        location["name"] = path.stem
                    _save(cx, "videos", location, row["id"])
                return row["id"], False
            # A camera can reuse a filename. Never automatically run an old
            # pending job on different bytes at the same path.
            cx.execute("""UPDATE videos SET status='失败', error='原视频已被替换，请重新导入原文件。'
                          WHERE path=? AND digest<>? AND status='排队中'""", (str(path), digest))
            item = dict(info, **location, digest=digest, name=path.stem, status="待标定")
            return _save(cx, "videos", item), True

    def add_template(self, path, name=None, category=None, approved=False):
        path = Path(path).expanduser().resolve(strict=True)
        if path.suffix.lower() != pj.SUFFIX:
            raise ValueError("请选择 .casepack 模板。")
        key = os.path.normcase(str(path))
        size, mtime = _stamp(path)
        with self._connect() as cx:
            old = cx.execute("SELECT * FROM templates WHERE path_key=?", (key,)).fetchone()
        if (old and old["present"] and (size, mtime) == (old["size"], old["mtime"])
                and Path(old["cover"]).is_file() and old["path"] == str(path)
                and name is None and category is None and not approved):
            return old["id"]
        digest = _digest(path)
        cover = self.covers / f"t-{digest}.jpg"
        info = _inspect_template(path, self.work, cover)
        if (size, mtime) != _stamp(path):
            raise ValueError("模板正在更新，请稍后重试。")
        default_category = "未分类"
        if path.parent != self.library and path.is_relative_to(self.library):
            default_category = path.parent.relative_to(self.library).as_posix()
        with self._connect(True) as cx:
            old = cx.execute("SELECT * FROM templates WHERE path_key=?", (key,)).fetchone()
            if old is None:
                # Keep aliases and approvals across a move. A copy that still
                # exists may intentionally have an independent name/category.
                matches = cx.execute("SELECT * FROM templates WHERE digest=? ORDER BY id", (digest,))
                old = next((r for r in matches if not Path(r["path"]).is_file()), None)
            # Approval resolves uncertain estimates. It cannot invent a
            # missing quad. Batch export also rejects such holes in the track.
            accepted = bool(info["tracked_frames"] and not info["missing_frames"] and
                            (approved or (old and old["digest"] == digest and old["approved"])))
            if accepted:
                info["status"] = "已入库"
            if old:
                if name is None and old["named"]:
                    name = old["name"]
                if category is None and old["categorized"]:
                    category = old["category"]
                if old["path"] != str(path):
                    cx.execute("UPDATE videos SET draft=? WHERE draft=?", (str(path), old["path"]))
            item = dict(info, digest=digest, path=str(path), path_key=key, size=size, mtime=mtime,
                        cover=str(cover), name=(name or "").strip() or path.stem,
                        category=(category or "").strip() or default_category,
                        named=int(bool(name)), categorized=int(bool(category)),
                        approved=int(accepted), present=1)
            return _save(cx, "templates", item, old["id"] if old else None)

    def scan(self):
        """Index changed packs only. Keep unavailable rows for move recovery."""
        errors = []
        try:
            paths = sorted(p for p in self.library.rglob("*") if p.suffix.lower() == pj.SUFFIX)
        except OSError as exc:
            return [str(exc)]
        for path in paths:
            try:
                self.add_template(path)
            except Exception as exc:
                errors.append(f"{path.name} · {exc}")
                with self._connect(True) as cx:
                    cx.execute("UPDATE templates SET present=0 WHERE path_key=?",
                               (os.path.normcase(str(path.resolve())),))
        with self._connect(True) as cx:
            for row in cx.execute("SELECT id,path FROM templates WHERE present=1").fetchall():
                path = Path(row["path"])
                if path.is_relative_to(self.library) and not path.is_file():
                    cx.execute("UPDATE templates SET present=0 WHERE id=?", (row["id"],))
        return errors

    def videos(self):
        with self._connect() as cx:
            return [_video(r) for r in cx.execute("SELECT * FROM videos ORDER BY id")]

    def templates(self):
        with self._connect() as cx:
            return [dict(r) for r in cx.execute("SELECT * FROM templates WHERE present=1 ORDER BY id DESC")]

    def video(self, id):
        with self._connect() as cx:
            row = cx.execute("SELECT * FROM videos WHERE id=?", (id,)).fetchone()
            if row is None:
                raise KeyError(f"视频 {id} 不存在。")
            return _video(row)

    def update(self, id, **fields):
        if not fields:
            return
        if fields.keys() - {"status", "draft", "error", "issues", "seconds", "name", "template_id"}:
            raise ValueError("不支持的视频字段。")
        if "issues" in fields:
            issues = fields["issues"]
            if not isinstance(issues, list) or not all(isinstance(x, dict) for x in issues):
                raise ValueError("问题帧列表格式错误。")
            fields["issues"] = json.dumps(issues, ensure_ascii=False, allow_nan=False)
        if "seconds" in fields:
            seconds = float(fields["seconds"])
            if seconds < 0 or not math.isfinite(seconds):
                raise ValueError("制作时长必须是非负数。")
            fields["seconds"] = seconds
        if "draft" in fields:
            fields["draft"] = str(Path(fields["draft"]).resolve()) if fields["draft"] else ""
        with self._connect(True) as cx:
            _save(cx, "videos", fields, id)

    def label(self, template_id, name, category):
        if not name.strip():
            raise ValueError("请输入模板名称。")
        with self._connect(True) as cx:
            _save(cx, "templates", dict(name=name.strip(), category=category.strip() or "未分类",
                                        named=1, categorized=1), template_id)

    def review(self, id, action, note):
        with self._connect(True) as cx:
            return _save(cx, "reviews", dict(video_id=id, action=action, note=note))

    def reviews(self, id):
        with self._connect() as cx:
            return [dict(r) for r in cx.execute("SELECT * FROM reviews WHERE video_id=? ORDER BY id", (id,))]

    def recover(self):
        with self._connect(True) as cx:
            return cx.execute("UPDATE videos SET status='排队中' WHERE status='制作中'").rowcount
