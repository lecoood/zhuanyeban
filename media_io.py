"""Local BGR frame access and transactional, inclusive-frame MP4 export."""
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
import math
import operator
import os
import re
import subprocess
import sys
import tempfile
import time

import cv2 as cv
import numpy as np


HOME = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _capture(path):
    try:
        cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 3])
    except (cv.error, AttributeError):
        cap = None
    if cap is None or not cap.isOpened():
        cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"无法解码视频《{path.name}》，请检查文件完整性和编码格式。")
    # With FFmpeg this also swaps reported width/height for a 90° display matrix.
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


class Video:
    """Frame numbers are zero based, in display order, after phone rotation."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"找不到视频文件 {self.path}")
        self._cap = _capture(self.path)
        try:
            self.fps = float(self._cap.get(cv.CAP_PROP_FPS))
            if not math.isfinite(self.fps) or self.fps <= 0:
                raise ValueError("无法读取视频帧率，请转为固定帧率 MP4 后重试。")
            n = self._cap.get(cv.CAP_PROP_FRAME_COUNT)
            if not math.isfinite(n) or n < 1 or n >= 2**31:
                n = 0
                while self._cap.grab():
                    n += 1
                self._reopen()
            self.count = int(round(n))
            ok, first = self._cap.read()
            if self.count < 1 or not ok or first is None:
                raise ValueError("视频没有可读取的画面，请检查视频是否完整。")
            h, w = first.shape[:2]
            if min(w, h) < 2:
                raise ValueError("视频宽高必须至少为 2 像素。")
            self.native_size = (w, h)
            scale = min(1.0, 1920 / max(w, h), 1080 / min(w, h))
            self.size = tuple(max(2, round(x * scale / 2) * 2) for x in (w, h))
            self.size = tuple(min(x - x % 2, y) for x, y in zip((w, h), self.size))
            self._next = 1
            self._first = first
        except BaseException:
            self.close()
            raise

    def _fit(self, img):
        if (img.shape[1], img.shape[0]) != self.size:
            return cv.resize(img, self.size, interpolation=cv.INTER_AREA)
        return img

    def _reopen(self):
        self._cap.release()
        self._cap = _capture(self.path)
        self._next = 0

    def read(self, i):
        return self._fit(self.read_native(i))

    def read_native(self, i):
        """Read an original-size, rotation-corrected BGR frame without preview scaling."""
        i = operator.index(i)
        if not 0 <= i < self.count:
            raise IndexError(f"帧号 {i} 超出可读范围 0–{self.count-1}。")
        if self._cap is None:
            raise RuntimeError("视频已经关闭，请重新打开。")
        if i == 0:
            return self._first.copy()
        if i < self._next or i - self._next > 18:
            if self._cap.set(cv.CAP_PROP_POS_FRAMES, i) and round(self._cap.get(cv.CAP_PROP_POS_FRAMES)) == i:
                self._next = i
            else:
                self._reopen()
        while self._next < i:
            if not self._cap.grab():
                raise OSError(f"跳转至第 {i+1} 帧时遇到损坏或缺失画面。")
            self._next += 1
        ok, img = self._cap.read()
        if not ok or img is None:
            raise OSError(f"读取第 {i+1} 帧失败，请检查视频能否完整播放。")
        self._next += 1
        return img

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._first = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _check(cancel):
    if cancel():
        raise InterruptedError("已取消视频导出。")


def _stop(proc):
    if proc.poll() is None:
        proc.kill()
        proc.wait()
    if proc.stdin is not None and not proc.stdin.closed:
        try:
            proc.stdin.close()
        except OSError:
            pass


def _wait(proc, cancel, timeout):
    deadline = time.monotonic() + timeout
    while True:
        _check(cancel)
        if time.monotonic() >= deadline:
            raise TimeoutError("视频处理超时，请检查磁盘空间或尝试分段导出。")
        try:
            return proc.wait(timeout=.15)
        except subprocess.TimeoutExpired:
            pass


def _run(cmd, cancel, timeout):
    _check(cancel)
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=_FLAGS)
        try:
            code = _wait(proc, cancel, timeout)
        finally:
            _stop(proc)
        log.seek(0)
        return code, log.read().decode("utf-8", "replace")


def _encode(command, video, start, end, compose, progress, cancel, output):
    w, h = video.size
    rate = Fraction(video.fps).limit_denominator(100000)
    cmd = command + ["-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                     "-framerate", str(rate), "-i", "pipe:0", "-an", "-c:v", "libx264",
                     "-threads", "6", "-crf", "15", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                     str(output)]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=log, creationflags=_FLAGS)
        try:
            total = end-start+1
            for i in range(start, end+1):
                _check(cancel)
                result = compose(i, video.read(i))
                _check(cancel)
                if not isinstance(result, np.ndarray) or result.shape != (h, w, 3) or result.dtype != np.uint8:
                    raise ValueError(f"第 {i+1} 帧合成异常，须返回 {w}×{h} 的 BGR 8 位图像。")
                proc.stdin.write(memoryview(np.ascontiguousarray(result)))
                progress(i-start+1, total)
            proc.stdin.close()
            if _wait(proc, cancel, 180):
                raise BrokenPipeError()
        except BrokenPipeError as exc:
            log.seek(0)
            detail = log.read().decode("utf8", "replace")[-500:]
            raise RuntimeError("视频编码失败，请检查可用磁盘空间。\n"+detail) from exc
        finally:
            _stop(proc)


def _mux(command, video, start, end, silent, target, cancel):
    # A separate remux avoids re-running expensive compositing if a MOV/AVI
    # audio codec cannot be copied into MP4. Stream copy never cuts AAC packets.
    full = start == 0 and end == video.count-1
    trim = [] if full else ["-ss", f"{start/video.fps:.10f}", "-t", f"{(end-start+1)/video.fps:.10f}"]
    common = command + ["-i", str(silent)] + trim + ["-i", str(video.path), "-map", "0:v:0",
              "-map", "1:a:0?", "-map_metadata", "-1", "-map_chapters", "-1", "-c:v", "copy"]
    plans = [["-c:a", "aac", "-b:a", "192k"]]
    if full:
        plans.insert(0, ["-c:a", "copy"])
    for audio in plans:
        code, log = _run(common + audio + ["-movflags", "+faststart", str(target)], cancel, 600)
        if code == 0:
            return bool(re.search(r"Stream #1:\d+[^\r\n]*?: Audio:", log))
    raise RuntimeError("合并音轨失败，请检查源音频和磁盘空间。\n" + log[-550:])


def _validate(command, target, video, frames, audio, cancel, *, output_size=None):
    if not target.is_file() or target.stat().st_size == 0:
        raise OSError("未生成有效的视频，请检查磁盘空间。")
    with Video(target) as check:
        matching = check.size == video.size if output_size is None else check.native_size == output_size
        if check.count != frames or not matching or abs(check.fps-video.fps) > .001:
            raise RuntimeError("成片的尺寸、帧数或帧率校验失败，未保存有问题的输出。")
    cmd = command + ["-xerror", "-v", "error", "-progress", "pipe:1", "-threads", "3",
                     "-i", str(target), "-map", "0:v:0", "-map", "0:a:0" if audio else "0:a:0?",
                     "-fps_mode", "passthrough", "-f", "null", "-"]
    code, log = _run(cmd, cancel, max(120, frames / video.fps * 3))
    decoded = re.findall(r"(?m)^frame=(\d+)", log)
    if code or not decoded or int(decoded[-1]) != frames:
        raise RuntimeError("成片未通过完整解码或音轨校验，未保存有问题的输出。\n" + log[-450:])


def export(source: Path, target: Path, start: int, end: int, compose, progress, cancel) -> Path:
    """Export [start, end]. Callbacks receive source indices and 1-based progress."""
    _check(cancel)
    source, target = Path(source).resolve(), Path(target).absolute()
    if target.suffix.lower() != ".mp4":
        raise ValueError("请将输出文件保存为 .mp4 格式。")
    if os.path.lexists(target):
        raise FileExistsError(f"文件已存在，请更换文件名，以免覆盖原文件。\n{target}")
    ffmpeg = HOME / "ffmpeg.exe"
    if not ffmpeg.is_file():
        raise FileNotFoundError("软件目录中缺少 ffmpeg.exe，请恢复后重试。")
    command = [str(ffmpeg), "-nostdin", "-hide_banner", "-nostats", "-y"]
    start, end = operator.index(start), operator.index(end)
    try:
        with Video(source) as video:
            if not 0 <= start <= end < video.count:
                raise ValueError(f"导出范围有误，起止帧应在 0–{video.count-1} 之间，结束帧不得早于起始帧。")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".render-", dir=target.parent) as staging:
                silent, output = Path(staging) / "silent.mp4", Path(staging) / "ready.mp4"
                _encode(command, video, start, end, compose, progress, cancel, silent)
                audio = _mux(command, video, start, end, silent, output, cancel)
                _validate(command, output, video, end-start+1, audio, cancel)
                _check(cancel)
                # Atomic no-clobber publication even when two exports finish together.
                try:
                    if os.name == "nt":
                        output.rename(target)
                    else:
                        os.link(output, target)
                except FileExistsError as exc:
                    raise FileExistsError(f"已有同名成片，请换一个导出文件名。\n{target}") from exc
    except PermissionError as exc:
        raise PermissionError("无法写入成片，请关闭占用文件的程序或选择有写入权限的文件夹。") from exc
    except cv.error as exc:
        raise RuntimeError(f"处理视频时解码或图像转换失败。\n{exc}") from exc
    return target


def output_size(native_size, resolution="source"):
    """Return H.264 dimensions in display orientation. Only explicit presets enlarge."""
    w, h = native_size
    if min(w, h) < 2:
        raise ValueError("视频宽高必须至少为 2 像素。")
    if resolution == "source":
        scale = min(1., 3840 / max(w, h), 2160 / min(w, h))
        return tuple(min(x - x % 2, max(2, round(x * scale / 2) * 2)) for x in (w, h))
    if resolution not in ("1080", "2160"):
        raise ValueError("输出规格请选择原片、1080 或 2160。")
    scale = (1920 if resolution == "1080" else 3840) / max(w, h)
    return tuple(max(2, round(x * scale / 2) * 2) for x in (w, h))


def _plan(segments, count):
    """Validate before opening an encoder. Shot boundaries are output frame offsets."""
    pieces, shots, frames = [], [], 0
    for k, segment in enumerate(segments, 1):
        try:
            name, double = segment["name"], segment["double"]
            a, b, sid = (operator.index(segment[key]) for key in ("start", "end", "shot"))
            if (not isinstance(name, str) or not isinstance(double, bool)
                    or any(isinstance(segment[key], bool) for key in ("start", "end", "shot"))):
                raise TypeError
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"第 {k} 段缺少有效的名称、首尾帧、镜头编号或补帧选项。") from exc
        if not 0 <= a <= b < count:
            raise ValueError(f"第 {k} 段超出原片范围，起止帧应在 0–{count-1} 之间。")
        if sid == len(shots)+1:
            shots.append(frames)
        elif sid != len(shots) or not shots:
            raise ValueError("镜头编号须从 1 开始，相邻片段应属于同一镜头或下一个镜头。")
        pieces.append((a, b, double))
        frames += (b-a+1)*(2 if double else 1)
    if not frames:
        raise ValueError("请至少选择一个要导出的片段。")
    return pieces, shots + [frames]


class _Midpoint:
    """Bidirectional DIS motion at proxy scale. Warp the output-sized pixels only once."""

    def __init__(self, size, mode):
        self.w, self.h = size
        scale = min(1., 640 / max(size))
        self.sw, self.sh = (max(2, round(x*scale)) for x in size)
        # DIS needs an actual image pyramid. For tiny inputs only a cross-fade is defined.
        self.flow = None
        if mode == "flow" and min(self.sw, self.sh) >= 32:
            self.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
            self.flow.setUseSpatialPropagation(True)
            self.flow.setVariationalRefinementIterations(3)
            self.grid = np.stack(np.meshgrid(np.arange(self.sw, dtype="f"),
                                            np.arange(self.sh, dtype="f")), axis=-1)
            self.x = np.arange(self.w, dtype="f")[None, :]
            self.y = np.arange(self.h, dtype="f")[:, None]

    def _gray(self, frame):
        proxy = cv.resize(frame, (self.sw, self.sh), interpolation=cv.INTER_AREA)
        return cv.cvtColor(proxy, cv.COLOR_BGR2GRAY)

    @staticmethod
    def _sample(frame, xy):
        return cv.remap(frame, xy, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

    def _inverse(self, flow, back):
        # Find the source pixel that travels to each midpoint. Downweight motion
        # inconsistent with the opposite direction at occlusions.
        offset = -.5 * flow
        for _ in range(2):
            offset = -.5 * self._sample(flow, self.grid + offset)
        error = self._sample(back, self.grid - offset) - 2*offset
        confidence = 1 / (1 + np.sum(error*error, axis=2))
        offset *= np.float32([self.w/self.sw, self.h/self.sh])
        return offset, confidence

    def __call__(self, left, right, cancel, guides=None):
        if self.flow is None:
            return cv.addWeighted(left, .5, right, .5, 0)
        # A projection renderer can guide the optical flow with the printed
        # preview but transport the clean plate and its matte, not the letters.
        a,b = (self._gray(f) for f in ((left,right) if guides is None else guides))
        forward = self.flow.calc(a, b, None)
        _check(cancel)
        backward = self.flow.calc(b, a, None)
        _check(cancel)
        da, ca = self._inverse(forward, backward)
        db, cb = self._inverse(backward, forward)
        weight = (ca+.01)/(ca+cb+.02)
        result = np.empty_like(left)
        # Separate bands keep the two distortion maps small at 4K.
        for top in range(0, self.h, 320):
            _check(cancel)
            rows = slice(top, min(top+320, self.h))
            y = self.y[rows]
            proxy = np.empty((len(y), self.w, 2), dtype="f")
            proxy[:, :, 0] = (self.x+.5)*(self.sw/self.w)-.5
            proxy[:, :, 1] = (y+.5)*(self.sh/self.h)-.5
            def warp(frame, delta):
                mapping = self._sample(delta, proxy)
                mapping[:, :, 0] += self.x
                mapping[:, :, 1] += y
                return self._sample(frame, mapping)
            wl = self._sample(weight, proxy)
            result[rows] = cv.blendLinear(warp(left, da), warp(right, db), wl, 1.-wl)
        return result


def _frames(video, pieces, size, compose, interpolation, cancel):
    w, h = size
    mid = _Midpoint(size, interpolation) if any(seg[2] for seg in pieces) else None
    for start, end, double in pieces:
        prev = None
        for i in range(start, end+1):
            _check(cancel)
            frame = video.read_native(i)
            if (frame.shape[1], frame.shape[0]) != size:
                method = cv.INTER_AREA if frame.shape[1] >= w else cv.INTER_CUBIC
                frame = cv.resize(frame, size, interpolation=method)
            result = compose(i, frame)
            _check(cancel)
            if not isinstance(result, np.ndarray) or result.shape != (h, w, 3) or result.dtype != np.uint8:
                raise ValueError(f"第 {i+1} 帧合成异常，须返回 {w}×{h} 的 BGR 8 位图像。")
            if double and prev is not None:
                if interpolation=='flow' and hasattr(compose,'between'):
                    yield compose.between(i,prev,result,mid,cancel)
                else:
                    yield mid(prev, result, cancel)
            yield result
            if double:
                # Some compositors reuse their result buffer for the next frame.
                prev = result.copy() if i < end else result
        if double:
            yield prev  # exactly 2*n frames, never interpolate across a cut


def _encode_program(command, video, pieces, size, cuts, compose, progress, cancel,
                    interpolation, output, make_shots):
    rate = Fraction(video.fps).limit_denominator(100000)
    cmd = command + ["-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                     f"{size[0]}x{size[1]}", "-framerate", str(rate), "-i", "pipe:0",
                     "-an", "-c:v", "libx264", "-threads", "6", "-preset", "veryfast",
                     "-pix_fmt", "yuv420p", "-crf", "15"]
    if make_shots and len(cuts) > 2:
        # A closed GOP at each shot makes fast, exact cuts possible without re-encoding.
        cmd += ["-bf", "0", "-force_key_frames", "expr:" + "+".join(f"eq(n,{i})" for i in cuts[1:-1])]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd + [str(output)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=log, creationflags=_FLAGS)
        try:
            stream = _frames(video, pieces, size, compose, interpolation, cancel)
            for done, frame in enumerate(stream, 1):
                _check(cancel)
                proc.stdin.write(memoryview(np.ascontiguousarray(frame)))
                progress(done, cuts[-1])
                _check(cancel)
            proc.stdin.close()
            if _wait(proc, cancel, 180):
                raise BrokenPipeError()
        except BrokenPipeError as exc:
            log.seek(0)
            raise RuntimeError("编码失败，请检查磁盘空间。\n" +
                               log.read().decode("utf8", "replace")[-500:]) from exc
        finally:
            _stop(proc)


def _soundtrack(command, video, pieces, silent, target, cancel):
    # Adjacent sections with the same speed can share one tempo pass. This
    # avoids tiny audio discontinuities at cuts and preserves unedited AAC.
    runs = []
    for a, b, double in pieces:
        if runs and runs[-1][1]+1 == a and runs[-1][2] == double:
            runs[-1] = (runs[-1][0], b, double)
        else:
            runs.append((a, b, double))
    if runs == [(0, video.count-1, False)]:
        return _mux(command, video, 0, video.count-1, silent, target, cancel)
    code, info = _run(command + ["-i", str(video.path), "-map", "0:v:0", "-map", "0:a:0?",
                                 "-t", "0", "-c", "copy", "-f", "null", "-"], cancel, 45)
    if code:
        raise RuntimeError("无法读取底片的音轨。\n" + info[-500:])
    if not re.search(r"Stream #0:\d+[^\r\n]*?: Audio:", info):
        silent.rename(target)
        return False
    # Make the time base explicit and trim each run at integer sample offsets,
    # so dozens of short sections can't accumulate A/V drift.
    def samples(i):
        return round(i*48000/video.fps)
    graph = ["[1:a:0]aresample=48000:first_pts=0,apad=whole_len=" +
             str(samples(max(x[1] for x in runs)+1)) +
             f",asplit={len(runs)}" + "".join(f"[s{j}]" for j in range(len(runs)))]
    pos = 0
    for j, (a, b, double) in enumerate(runs):
        n = (b-a+1)*(2 if double else 1)
        length = samples(pos+n)-samples(pos)
        pos += n
        # Give atempo sufficient samples for its last overlap window even when
        # a slowed section contains just one frame. Remove the extension below.
        stretch = "apad=pad_len=8192,atempo=0.5," if double else ""
        graph.append(f"[s{j}]atrim=start_sample={samples(a)}:end_sample={samples(b+1)},"
                     "asetpts=PTS-STARTPTS," + stretch +
                     f"apad=whole_len={length},atrim=end_sample={length},asetpts=N/SR/TB[o{j}]")
    graph.append("".join(f"[o{j}]" for j in range(len(runs))) +
                 f"concat=n={len(runs)}:v=0:a=1[audio]")
    script = silent.parent / "audio.txt"
    script.write_text(";\n".join(graph), encoding="ascii")
    code, log = _run(command + ["-v", "error", "-i", str(silent), "-i", str(video.path),
                     "-filter_complex_script", str(script), "-map", "0:v:0", "-map", "[audio]",
                     "-map_metadata", "-1", "-map_chapters", "-1", "-c:v", "copy",
                     "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(target)],
                     cancel, 600)
    if code:
        raise RuntimeError("拼接片段音频失败，请检查底片与磁盘空间。\n"+log[-500:])
    return True


def _split_shots(command, movie, cuts, folder, video, size, audio, cancel):
    for sid, (first, stop) in enumerate(zip(cuts, cuts[1:]), 1):
        _check(cancel)
        clip = folder / f"镜头{sid}.mp4"
        # The video has a keyframe at 'first'. AAC is re-trimmed at the sample
        # boundary, avoiding stray audio from the preceding shot.
        cmd = command + ["-v", "error", "-ss", f"{first/video.fps:.10f}", "-i", str(movie),
                         "-t", f"{(stop-first)/video.fps:.10f}", "-map", "0:v:0", "-c:v", "copy"]
        if audio:
            # Keep the same stream layout even when a late shot is entirely
            # beyond the end of a shorter soundtrack in the unedited source.
            cmd += ["-map", "0:a:0", "-af", "apad", "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-movflags", "+faststart", str(clip)]
        code, log = _run(cmd, cancel, 600)
        if code:
            raise RuntimeError(f"镜头 {sid} 导出失败。\n"+log[-500:])
        _validate(command, clip, video, stop-first, audio, cancel, output_size=size)


def _publish(source, destination):
    if os.name == "nt":
        source.rename(destination)
    else:
        os.link(source, destination)


def export_program(source, target, segments, compose, progress, cancel, *,
                   resolution="source", interpolation="flow", shot_dir=None) -> Path:
    """Export ordered inclusive source segments, optionally doubling within each.

    compose(i, bgr) is called once per source frame occurrence at output_size.
    progress(done, total) counts encoded output frames, including midpoints.
    """
    _check(cancel)
    if interpolation not in ("flow", "blend"):
        raise ValueError("插帧方式请选择光流或混合。")
    source, target = Path(source).resolve(), Path(target).absolute()
    if target.suffix.lower() != ".mp4":
        raise ValueError("请将输出文件保存为 .mp4 格式。")
    if os.path.lexists(target):
        raise FileExistsError(f"成片已存在，请更换文件名。\n{target}")
    shots = Path(shot_dir).absolute() if shot_dir is not None else None
    if shots is not None:
        if os.path.lexists(shots):
            raise FileExistsError(f"分镜文件夹已存在，请选用新文件夹。\n{shots}")
        if target == shots or target in shots.parents or shots in target.parents:
            raise ValueError("分镜文件夹和成片文件请分别保存。")
    ffmpeg = HOME / "ffmpeg.exe"
    if not ffmpeg.is_file():
        raise FileNotFoundError("软件目录中缺少 ffmpeg.exe，请恢复后重试。")
    command = [str(ffmpeg), "-nostdin", "-hide_banner", "-nostats", "-y"]
    try:
        with Video(source) as video, ExitStack() as staging:
            pieces, cuts = _plan(segments, video.count)
            size = output_size(video.native_size, resolution)
            def workspace(parent):
                parent.mkdir(parents=True, exist_ok=True)
                temp = tempfile.TemporaryDirectory(prefix=".render-", dir=parent)
                return Path(staging.enter_context(temp))
            scratch = workspace(target.parent)
            shot_stage = workspace(shots.parent) if shots else None
            silent, movie = scratch / "video.mp4", scratch / "movie.mp4"
            _encode_program(command, video, pieces, size, cuts, compose, progress, cancel,
                            interpolation, silent, shots is not None)
            audio = _soundtrack(command, video, pieces, silent, movie, cancel)
            _validate(command, movie, video, cuts[-1], audio, cancel, output_size=size)
            if shots:
                _split_shots(command, movie, cuts, shot_stage, video, size, audio, cancel)
            _check(cancel)
            if shots:
                shots.mkdir(exist_ok=False)
            published = []
            try:
                if shots:
                    for clip in shot_stage.iterdir():
                        _check(cancel)
                        _publish(clip, shots / clip.name)
                        published.append(shots / clip.name)
                _check(cancel)
                _publish(movie, target)
            except BaseException:
                if shots:
                    for clip in published:
                        clip.unlink(missing_ok=True)
                    if not any(shots.iterdir()):
                        shots.rmdir()
                raise
    except PermissionError as exc:
        raise PermissionError("无法写入成片，请关闭占用文件的程序或选择有写入权限的文件夹。") from exc
    except cv.error as exc:
        raise RuntimeError(f"图像处理失败，请检查视频格式或切换插帧方式。\n{exc}") from exc
    return target
