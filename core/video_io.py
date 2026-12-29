"""영상 읽기와 구간 준비."""
from __future__ import annotations

import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import av
import numpy as np

_HIDE = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}

# 그래픽 장치로 영상을 푸는 설정. 결과는 프로세서로 푼 것과 같다. 안 되는 PC에서는 부르는 쪽이 빼고 다시 한다
GPU = {"win32": ["-hwaccel", "d3d11va"], "darwin": ["-hwaccel", "videotoolbox"]}.get(sys.platform, [])


class VideoError(Exception):
    """사용자에게 그대로 보여줄 수 있는 쉬운 말의 오류."""


class Stopped(Exception):
    """사용자가 그만두기를 눌렀다."""


@contextmanager
def watch(module, cancelled, every=0.2):
    """module이 Popen으로 켜는 프로그램을 지켜보다가, 그만두기를 누르면 끈다. 다른 일(스레드)이 켠 것은 건드리지 않는다."""
    me, running, over = threading.get_ident(), [], threading.Event()
    with _patching:
        if not isinstance(module.Popen, _Noted):
            module.Popen = _Noted(module.Popen)
        noted = module.Popen
        noted.lists[me] = running

    def look():
        while not over.wait(every):
            if cancelled():
                for p in running:
                    if p.poll() is None:
                        p.kill()

    eye = threading.Thread(target=look, daemon=True)
    eye.start()
    try:
        yield
    finally:
        over.set()
        eye.join()
        noted.lists.pop(me, None)


class _Noted:
    """원래의 Popen에 '누가 무엇을 켰는지' 적는 일만 더한 것"""

    def __init__(self, real):
        self.real, self.lists = real, {}

    def __call__(self, *a, **kw):
        p = self.real(*a, **kw)
        self.lists.get(threading.get_ident(), []).append(p)
        return p

    def __getattr__(self, name):
        return getattr(self.real, name)


_patching = threading.Lock()


class Clip:
    """장면 번호로 화면을 꺼내 본다."""

    def __init__(self, path):
        try:
            self._c = av.open(str(path))
            self._s = self._c.streams.video[0]
        except (av.FFmpegError, IndexError) as exc:
            raise VideoError("영상 파일을 열 수 없어요. 다른 파일로 시도해 주세요.") from exc
        self._s.thread_type = "AUTO"
        self.fps = float(self._s.average_rate or 30)
        ctx = self._s.codec_context
        self.size = (ctx.width, ctx.height)
        self._tb = float(self._s.time_base)
        self._t0 = self._s.start_time or 0
        seconds = float(self._s.duration * self._tb) if self._s.duration else (self._c.duration or 0) / 1e6
        self.count = self._s.frames or max(1, round(seconds * self.fps))
        self._it, self._frame, self._i = None, None, -1

    def _index(self, frame) -> int:
        return round((frame.pts - self._t0) * self._tb * self.fps)

    def frame(self, i: int):
        i = max(0, min(self.count - 1, i))
        if i == self._i and self._frame is not None:
            return self._frame
        if self._it is None or i < self._i or i > self._i + 20:
            self._c.seek(self._t0 + int(i / self.fps / self._tb), stream=self._s, backward=True)
            self._it = self._c.decode(self._s)
        for f in self._it:
            self._frame, self._i = f, self._index(f)
            if self._i >= i:
                return f
        self._it = None  # 영상 끝
        self.count = max(1, self._i + 1)
        return self._frame

    def __iter__(self):
        """처음부터 끝까지 (장면 번호, BGR 화면)"""
        self._c.seek(self._t0, stream=self._s, backward=True)
        for i, f in enumerate(self._c.decode(self._s)):
            yield i, f.to_ndarray(format="bgr24")
        self._it = None

    def close(self):
        self._c.close()


class Ahead:
    """재생하는 동안 다음 장면을 다른 일꾼이 미리 풀고 크기를 맞춰 둔다. 그동안 화면은 다른 것을 그릴 수 있다."""

    def __init__(self, clip: Clip):
        self.clip, self._pool, self._next = clip, ThreadPoolExecutor(1), None

    def want(self, i: int, size: tuple[int, int]):
        self.drain()
        if i < self.clip.count:
            self._next = i, self._pool.submit(self._make, i, size)

    def _make(self, i, size):
        f = self.clip.frame(i)
        return f, sized(f, *size)

    def drain(self):
        """미리 하던 일이 끝나기를 기다린다. 영상은 한 번에 한 곳에서만 읽어야 한다. (장면 번호, (화면, 맞춘 그림))"""
        got, self._next = self._next, None
        if got is None:
            return None, None
        try:
            return got[0], got[1].result()
        except av.FFmpegError:  # 다시 읽을 때 같은 문제가 있으면 그때 알린다
            return None, None

    def frame(self, i: int):
        """(화면, 미리 맞춘 그림 또는 None)"""
        j, ready = self.drain()
        return ready if j == i else (self.clip.frame(i), None)

    def close(self):
        self.drain()
        self._pool.shutdown()


def sized(frame, w: int, h: int):
    """화면 크기로 맞춘 그림(파랑·초록·빨강·빈칸 순서)"""
    return np.ascontiguousarray(frame.reformat(w, h, "bgra").to_ndarray())


def probe_seconds(path) -> float:
    try:
        with av.open(str(path)) as c:
            c.streams.video[0]
            return (c.duration or 0) / 1e6
    except (av.FFmpegError, IndexError) as exc:
        raise VideoError("영상 파일을 열 수 없어요. 다른 파일로 시도해 주세요.") from exc


def cut(src, start: float, end: float, dest: Path, cancelled=lambda: False, few: float = 0) -> Path:
    """고른 구간만 잘라, 앞뒤로 빨리 넘겨볼 수 있는 형식으로 저장한다. few를 주면 소리 없이 1초에 그만큼의 화면만 담는다."""
    import imageio_ffmpeg

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    said = b""
    for read in ([GPU] if GPU and _is_4k(src) else []) + [[]]:
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", *read, "-ss", f"{start:.3f}", "-i", str(src),
               "-t", f"{end - start:.3f}", "-map", "0:v:0", *(["-an"] if few else ["-map", "0:a:0?"]),
               "-vf", (f"fps={few}," if few else "") + "scale=-2:'min(1080,ih)'",
               "-fps_mode", "cfr", *ENCODE, "-c:a", "aac", "-movflags", "+faststart", str(dest)]
        with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, **_HIDE) as p:
            while True:
                try:
                    _, said = p.communicate(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    if cancelled():
                        p.kill()
                        p.communicate()
                        raise Stopped from None
        if p.returncode == 0 and dest.exists():
            return dest
    raise VideoError("영상 구간을 자르지 못했어요.\n(자세한 내용: "
                     + said.decode("utf-8", "replace").strip()[-200:] + ")")


def _is_4k(path) -> bool:
    """프로세서로 풀기에 벅찰 만큼 큰 화면인지"""
    try:
        with av.open(str(path)) as c:
            x = c.streams.video[0].codec_context
            return x.width * x.height > 1920 * 1088
    except (av.FFmpegError, IndexError):
        return False


# -g 15: 0.5초마다 바로 찾아갈 수 있는 지점을 둔다
ENCODE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-g", "15", "-pix_fmt", "yuv420p"]
