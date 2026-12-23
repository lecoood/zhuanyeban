"""Build a portable After Effects project kit without starting After Effects.

The JSX imports the full source and mask sequences. Cuts refer to that original
frame clock, so changing a cut later never destroys a frame of tracking data.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

import compositor as comp
import media_io
import project as pj


def _check(cancel):
    if cancel():
        raise InterruptedError("已取消导出 AE 交换包。")


def _copy(source, destination, cancel):
    with source.open("rb") as src, destination.open("xb") as out:
        while True:
            _check(cancel)
            chunk = src.read(1024 ** 2)
            if not chunk:
                break
            out.write(chunk)


def _write_png(path, image):
    ok, encoded = cv.imencode(".png", image, [cv.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise OSError("无法编码图片 " + str(path.name))
    with path.open("xb") as out:
        out.write(encoded)


def _artwork(path, d):
    """Apply the studio's fill, zoom and offset before AE's fixed 1:2 precomp."""
    source = comp.load(path)
    quad = comp.cropped(source, d)
    w, h = 945, 1890
    # AE axes start at the top-left pixel edge. OpenCV axes start at its center.
    # Sample only once when the original is at or below the precomp's resolution.
    k = 2 if np.any(quad[2] - quad[0] > [w + .01, h + .01]) else 1
    rectangle = pj.UNIT * np.float32([k * w, k * h]) - .5
    if k == 1 and source.shape[:2] == (h, w) and np.array_equal(quad, rectangle):
        return source
    transparent = source[:, :, 3].min() < 255
    if transparent:
        b, g, r, a = cv.split(source)
        source = cv.merge([cv.multiply(c, a, scale=1 / 255) for c in (b, g, r)] + [a])
    matrix = cv.getPerspectiveTransform(quad, rectangle)
    image = cv.warpPerspective(source, matrix, (k * w, k * h),
                               flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    if k > 1:
        image = cv.resize(image, (w, h), interpolation=cv.INTER_AREA)
    if transparent:
        b, g, r, a = cv.split(image)
        image = cv.merge([cv.divide(c, a, scale=255.) for c in (b, g, r)] + [a])
    return image


def _sequences(root, video, d, manifest, progress, cancel):
    motion = pj.Motion(d)
    scale = np.array(video.native_size, dtype=float) / video.size
    names = ["surface"]
    if d["bg_on"]:
        names.append("foreground")
    if d["clean"]:
        names.append("repair")
    for name in names:
        (root / name).mkdir()
        manifest["masks"][name] = name + "/000000.png"
    w, h = video.size
    blank_png = None
    for i in range(video.count):
        _check(cancel)
        filename = f"{i:06d}.png"
        frame = video.read(i)
        q = motion.q[i] if motion.visible(i) else None
        native = None if q is None else ((q.astype(float) + .5) * scale).round(5).tolist()
        manifest["quads"].append(native)
        # region includes automatic and hand-painted holdouts. Applying a second
        # occlusion track matte would multiply the falloff along nail edges.
        surface = np.zeros((h, w), dtype=np.uint8)
        if q is not None:
            area = comp.region(frame, i, d, q)
            if area is not None:
                roi, alpha, _, _ = area
                surface[roi] = alpha
        _write_png(root / "surface" / filename, surface)
        if d["bg_on"]:
            _check(cancel)
            _write_png(root / "foreground" / filename, comp.foreground(frame, i, d))
        if d["clean"]:
            _check(cancel)
            patch = comp.repair(frame, i, d, q)
            target = root / "repair" / filename
            if patch is None:
                if blank_png is None:
                    _write_png(target, np.zeros((h, w, 4), dtype=np.uint8))
                    blank_png = target.read_bytes()
                else:
                    target.write_bytes(blank_png)
            else:
                # The automatic fallback can retain a full plate under zero
                # alpha. Discard those invisible pixels before compressing.
                _write_png(target, cv.copyTo(patch, patch[:, :, 3]))
        progress(i + 1, video.count)


def export_package(folder, files, d, progress, cancel):
    """Write a new directory atomically. Return its manifest.json path."""
    _check(cancel)
    dest = Path(folder)
    if dest.exists():
        raise FileExistsError("AE 交换包目录已存在，请另选一个新目录。")
    source, art, bg = map(Path, files)
    bridge = pj.HOME / "ae_bridge"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".ae-") as temp:
        root = Path(temp) / "package"
        root.mkdir()
        with media_io.Video(source) as video:
            width, height = video.native_size
            segments = pj.program(d)
            _, cuts = media_io._plan(segments, video.count)
            if not 1 <= video.fps <= 99 or min(width, height) < 4 or max(width, height) > 30000:
                raise ValueError("AE 要求宽高为 4 至 30000 像素，帧率为 1 至 99 fps。")
            if max(video.count, cuts[-1]) > 10800 * video.fps:
                raise ValueError("AE 交换包要求原片和成片均不超过 3 小时。")
            manifest = dict(name=source.stem, video="source" + source.suffix.lower(),
                            artwork="artwork.png", width=width, height=height,
                            fps=video.fps, quads=[], segments=segments, masks={})
            progress(0, video.count)
            _copy(bridge / "BuildCase.jsx", root / "BuildCase.jsx", cancel)
            _copy(bridge / "AE使用说明.txt", root / "AE使用说明.txt", cancel)
            _copy(source, root / manifest["video"], cancel)
            _write_png(root / manifest["artwork"], _artwork(art, d))
            if d["bg_on"]:
                _check(cancel)
                manifest["background"] = "background.png"
                _write_png(root / manifest["background"], comp.load(bg, video.native_size)[:, :, :3])
            _sequences(root, video, d, manifest, progress, cancel)
        _check(cancel)
        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        _check(cancel)
        if dest.exists():
            raise FileExistsError("AE 交换包目录已存在，请更换名称后重试。")
        root.rename(dest)
    return dest / "manifest.json"
