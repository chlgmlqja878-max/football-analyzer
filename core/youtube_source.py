"""유튜브 링크에서 사용자가 고른 구간만 가져온다."""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import updater
from .video_io import ENCODE, Stopped, watch

MAX_SECONDS = 180
_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}


class SourceError(Exception):
    """사용자에게 그대로 보여줄 수 있는 쉬운 말의 오류."""


def parse_video_id(link: str) -> str:
    link = link.strip()
    if "://" not in link:
        link = "https://" + link
    url = urlparse(link)
    host = (url.hostname or "").lower()
    parts = [p for p in url.path.split("/") if p]
    vid = ""
    if host == "youtu.be" and parts:
        vid = parts[0]
    elif host in _HOSTS:
        if parts and parts[0] in {"shorts", "live", "embed"} and len(parts) > 1:
            vid = parts[1]
        else:
            vid = parse_qs(url.query).get("v", [""])[0]
    if not _ID.match(vid):
        raise SourceError("유튜브 영상 링크가 아닌 것 같아요. 주소를 다시 확인해 주세요.")
    return vid


def _friendly(exc: Exception) -> SourceError:
    msg = str(exc).lower()
    if "private" in msg:
        return SourceError("비공개 영상이라 가져올 수 없어요. '일부 공개'로 바꾸거나 영상 파일을 열어 주세요.")
    if "sign in" in msg or "age" in msg and "confirm" in msg:
        return SourceError("유튜브가 로그인을 요구해 가져올 수 없어요. 영상 파일을 직접 열어 주세요.")
    if "unavailable" in msg or "removed" in msg:
        return SourceError("삭제되었거나 볼 수 없는 영상이에요.")
    if any(k in msg for k in ("getaddrinfo", "timed out", "connection", "resolve")):
        return SourceError("인터넷 연결을 확인해 주세요.")
    return SourceError("유튜브에서 영상을 가져오지 못했어요. 잠시 뒤 다시 해 보고, 계속 안 되면 첫 화면의 '유튜브 가져오기가 안 되나요?'를 누르거나 영상 파일을 열어 주세요.\n"
                       f"(자세한 내용: {str(exc)[:200]})")


class _Quiet:
    """가져오기 부품이 하는 말을 듣기만 한다. 그만두기를 눌렀으면 다음 말을 할 때 멈춘다."""

    def __init__(self, cancelled):
        self._cancelled = cancelled

    def debug(self, _):
        if self._cancelled():
            raise Stopped

    info = warning = debug

    def error(self, _):
        pass


def _options(cancelled=lambda: False) -> dict:
    import imageio_ffmpeg

    opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "logger": _Quiet(cancelled),
        "socket_timeout": 20,
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
    }
    packed = Path(getattr(sys, "_MEIPASS", ".")) / "bin" / ("deno.exe" if sys.platform == "win32" else "deno")
    deno = packed if packed.exists() else shutil.which("deno")
    if not deno:
        try:
            from deno import find_deno_bin
            deno = find_deno_bin()
        except Exception:
            deno = None
    if deno:
        opts["js_runtimes"] = {"deno": {"path": str(deno)}}
    return opts


def get_info(link: str, cancelled=lambda: False) -> dict:
    yt_dlp = updater.load()
    vid = parse_video_id(link)
    try:
        with yt_dlp.YoutubeDL(_options(cancelled)) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
    except Exception as exc:
        if cancelled():
            raise Stopped from exc
        raise _friendly(exc) from exc
    return {"id": vid, "title": info.get("title"), "duration": info.get("duration"),
            "channel": info.get("channel")}


def patient(seconds=20) -> list[str]:
    """이만큼 소식이 없으면 끊고 이어 받게 하는 ffmpeg 옵션. 없으면 연결이 멈췄을 때 끝없이 기다린다."""
    return ["-rw_timeout", str(int(seconds * 1e6)), "-reconnect", "1", "-reconnect_streamed", "1",
            "-reconnect_on_network_error", "1", "-reconnect_delay_max", "5"]


def fetch_section(link: str, start: float, end: float, dest: Path, *, max_height: int = 1080,
                  on_progress=None, cancelled=lambda: False) -> Path:
    """start~end(초) 구간만 dest(.mp4)로 저장한다. 그만두면 받던 일을 바로 끄고 Stopped를 낸다."""
    import imageio_ffmpeg

    yt_dlp = updater.load()  # 아래 두 줄보다 먼저
    from yt_dlp.downloader import external
    from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor
    from yt_dlp.utils import download_range_func

    # 구간 가져오기는 옵션의 ffmpeg_location을 보지 않아서 따로 알려줘야 한다
    FFmpegPostProcessor._ffmpeg_location.set(imageio_ffmpeg.get_ffmpeg_exe())

    vid = parse_video_id(link)
    if start < 0 or end <= start:
        raise SourceError("끝 시간이 시작 시간보다 뒤여야 해요.")
    if end - start > MAX_SECONDS:
        raise SourceError(f"한 번에 {MAX_SECONDS // 60}분까지만 가져올 수 있어요.")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    opts = _options(cancelled) | {
        "format": (f"bv*[height<={max_height}][vcodec^=avc1]+ba[ext=m4a]/"
                   f"bv*[height<={max_height}]+ba/b[height<={max_height}]"),
        "merge_output_format": "mp4",
        "outtmpl": {"default": str(dest.with_suffix("")).replace("%", "%%") + ".%(ext)s"},
        "download_ranges": download_range_func(None, [(start, end)]),
        "force_keyframes_at_cuts": True,
        "external_downloader_args": {"ffmpeg_i": patient(), "ffmpeg_o": ENCODE},
        "overwrites": True,
    }
    if on_progress:
        opts["progress_hooks"] = [on_progress]
    for again in (True, False):
        try:
            with watch(external, cancelled), yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([f"https://www.youtube.com/watch?v={vid}"])
            break
        except Exception as exc:
            if cancelled():
                raise Stopped from exc
            if not (again and "ffmpeg exited" in str(exc)):  # 받다가 끊긴 때만 주소를 새로 얻어 한 번 더
                raise _friendly(exc) from exc
    if cancelled():
        raise Stopped
    if not dest.exists():
        raise SourceError("영상을 저장하지 못했어요. 다시 시도해 주세요.")
    return dest


def fetch_preview(link: str, dest: Path, *, on_progress=lambda p: None, cancelled=lambda: False) -> Path:
    """장면을 고르려고 영상 전체를 저화질(360p)로 잠깐 받는다. 지우는 일은 부르는 쪽(highlights.Preview)이 맡는다."""
    yt_dlp = updater.load()
    vid = parse_video_id(link)
    dest = Path(dest)

    class Stop(Exception):
        pass

    def hook(d):
        if cancelled():
            raise Stop
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        if total and d.get("status") == "downloading" and (d.get("info_dict") or {}).get("vcodec") != "none":
            on_progress(min(1.0, d.get("downloaded_bytes", 0) / total))

    opts = _options(cancelled) | {
        # 소리와 화면이 한 파일인 형식을 먼저 쓴다(따로 받으면 소리만 거절당하는 때가 있음)
        "format": "b[height<=360][height>=240][ext=mp4][protocol=https]/bv*[height<=360]+ba/b[height<=360]/bv*[height<=360]/w",
        "merge_output_format": "mp4",
        "outtmpl": {"default": str(dest.with_suffix("")).replace("%", "%%") + ".%(ext)s"},
        "overwrites": True,
        "progress_hooks": [hook],
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={vid}"])
    except Exception as exc:
        if cancelled():
            return dest
        raise _friendly(exc) from exc
    if not dest.exists():
        raise SourceError("영상을 살펴보지 못했어요. 다시 시도해 주세요.")
    return dest
