"""PC에 있는 큰 영상을 빨리 훑기 위한 저화질 사본 만들기.

장면을 찾는 데는 1초에 2~4장이면 된다. 그래서 모든 화면을 풀지 않는다.
1. 혼자서도 풀 수 있는 화면(열쇠 화면)이 0.5초마다 있으면 그것만 푼다
2. 아니면 그래픽 장치로 모두 풀되 1초에 4장만 꺼내 온다
3. 그래픽 장치를 쓸 수 없으면 프로세서로 한다
어느 방법이든 결과가 모자라면 다음 방법으로 다시 한다.
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import av

from .video_io import _HIDE, GPU, Stopped, VideoError, probe_seconds

GAP = 0.6  # 열쇠 화면 사이가 이보다 넓으면 카메라가 빨리 돌 때 놓친다(초)
_FEW = r"select=isnan(prev_selected_t)+gte(t-prev_selected_t\,0.24)"  # 1초에 4장까지


def key_gap(src, seconds: float) -> float:
    """열쇠 화면 사이의 가장 긴 시간. 영상의 네 곳에서 2초씩만 읽어 본다. 알 수 없으면 아주 큰 값"""
    worst = 0.0
    try:
        with av.open(str(src)) as c:
            s = c.streams.video[0]
            t0, tb = s.start_time or 0, float(s.time_base)
            for part in (0.02, 0.3, 0.6, 0.9):
                c.seek(t0 + int(seconds * part / tb), stream=s, backward=True)
                first = last = None
                for p in c.demux(s):
                    if p.pts is None:
                        continue
                    t = p.pts * tb
                    first = t if first is None else first
                    if p.is_keyframe:
                        if last is not None:
                            worst = max(worst, t - last)
                        last = t
                    if t - first > 2:
                        break
                if last is None or last - first < 0.5:
                    return float("inf")
    except (av.FFmpegError, IndexError):
        return float("inf")
    return worst or float("inf")


def ways(src, seconds: float) -> list[tuple[str, list[str], str]]:
    """빠른 순서로 (이름, 읽을 때의 설정, 화면을 다루는 순서)"""
    with av.open(str(src)) as c:
        x = c.streams.video[0].codec_context
        big, deep = x.width * x.height >= 1920 * 1080, "10" in (x.pix_fmt or "")
    small, out = "scale=-2:360", []
    if key_gap(src, seconds) <= GAP:
        if big and GPU:
            out.append(("열쇠 화면, 그래픽 장치", [*GPU, "-skip_frame", "nokey"], f"{_FEW},{small}"))
        out.append(("열쇠 화면", ["-skip_frame", "nokey"], f"{_FEW},{small}"))
    if big and GPU and "d3d11va" in GPU:  # 고른 화면만 그래픽 장치에서 꺼내 온다. 꺼내는 일이 푸는 일보다 느리다
        out.append(("그래픽 장치", [*GPU, "-hwaccel_output_format", "d3d11"],
                    f"{_FEW},hwdownload,format={'p010le' if deep else 'nv12'},{small}"))
    return [*out, ("모두 풀기", [], f"{_FEW},{small}")]


def skim(src, dest: Path, tell=lambda p: None, cancelled=lambda: False) -> str:
    """저화질 사본을 만든다. 결과: 쓴 방법의 이름"""
    total = probe_seconds(src)
    for name, read, look in ways(src, total):
        if _run(src, dest, read, look, total, tell, cancelled) and _whole(dest, total):
            return name
        logging.warning("저화질 사본: '%s' 방법이 되지 않아 다음 방법으로 함", name)
    raise VideoError("영상 파일을 살펴보지 못했어요. 다른 파일로 시도해 주세요.")


def _run(src, dest, read, look, total, tell, cancelled) -> bool:
    import imageio_ffmpeg

    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-nostats", "-progress", "pipe:1", *read, "-i", str(src),
                          "-map", "0:v:0", "-map", "0:a:0?", "-vf", look, "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast",
                          "-crf", "24", "-g", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "1", str(dest)],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True, **_HIDE)
    try:
        for line in p.stdout:
            if cancelled():
                raise Stopped
            name, _, value = line.strip().partition("=")
            if name == "out_time_us" and value.isdigit():
                tell(min(1.0, int(value) / 1e6 / max(total, 1)))
    finally:
        if p.poll() is None and cancelled():
            p.kill()
        p.wait()
    return p.returncode == 0 and Path(dest).exists()


def _whole(path, total: float) -> bool:
    """사본이 처음부터 끝까지 빈틈없이 이어지는지"""
    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            t = sorted(float(p.pts * s.time_base) for p in c.demux(s) if p.pts is not None)
    except (av.FFmpegError, IndexError):
        return False
    return bool(t) and t[0] < 1.5 and total - t[-1] < 2 and max((b - a for a, b in zip(t, t[1:])), default=0) < 1.2
