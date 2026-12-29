"""링크나 영상 파일 하나에서 주요 장면을 찾고, 고른 장면을 작전판까지 만든다.

영상 전체는 저화질로 잠깐 받아 살펴본 뒤 지운다. 끝나거나, 그만두거나, 오류가 나도 지운다.
"""
from __future__ import annotations

import logging
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import field as fields
from .analysis import Cancelled, analyse, save_analysis
from .edit import Squad, guess_first_left
from .field import Field, carry, choose_spots, draw_ahead, rough, sample_lines
from . import passes
from .highlights import add_plays, find
from .project import Library, Result, Scene
from .scan import scan
from .skim import skim
from .sound import load_sound
from .teams import feature_to_rgb
from .track import build_tracks
from .video_io import Clip, Stopped, VideoError, cut
from .youtube_source import SourceError, fetch_preview, fetch_section, parse_video_id

LIVE: set[Path] = set()  # 지금 쓰는 임시 폴더


def is_link(source: str) -> bool:
    return "://" in source or source.startswith(("youtu", "www.", "m."))


def field_key(source: str) -> str:
    """같은 영상이면 링크 모양이 달라도 같은 이름"""
    if is_link(source):
        return "yt_" + parse_video_id(source)
    s = Path(source).stat()
    return "file_" + fields.key(f"{Path(source).resolve()}|{s.st_size}|{int(s.st_mtime)}")


class Preview:
    """잠깐 쓰고 지우는 저화질 영상. with 문을 벗어나면 어떤 경우에도 지운다."""

    def __init__(self, root: Path):
        self.folder = Path(root) / uuid.uuid4().hex[:8]
        self.file = self.folder / "all.mp4"

    def __enter__(self):
        self.folder.mkdir(parents=True)
        LIVE.add(self.folder)
        return self

    def __exit__(self, *_):
        LIVE.discard(self.folder)
        remove(self.folder)


def remove(folder: Path) -> bool:
    for wait in (0, 0.2, 0.6, 1.5):  # 방금 닫은 파일은 Windows가 잠깐 붙들고 있을 때가 있다
        time.sleep(wait)
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            return True
    logging.warning("저화질 영상을 아직 지우지 못함. 다음에 켤 때 다시 지움")
    return False


def clean(root: Path) -> None:
    """강제 종료 등으로 남은 저화질 영상을 지운다. 프로그램을 켤 때 부른다."""
    root = Path(root)
    for d in root.iterdir() if root.exists() else ():
        if d.is_dir() and d not in LIVE:
            remove(d)


def _shrink(src, dest: Path, tell, cancelled) -> None:
    """PC에 있는 영상의 저화질 사본을 만든다."""
    began = time.time()
    try:
        way = skim(src, dest, tell, cancelled)
    except Stopped:
        raise Cancelled from None
    logging.info("저화질 사본 %.0f초 (%s)", time.time() - began, way)


def loudness(path, t) -> np.ndarray | None:
    """순간마다 소리가 평소보다 얼마나 큰지(0~1). 소리가 없으면 None"""
    try:
        pcm = load_sound(path, 8000, stereo=False)
    except Exception:
        logging.warning("소리를 읽지 못함", exc_info=True)
        return None
    if pcm is None or len(pcm) < 8000:
        return None
    n = 4000  # 0.5초씩
    x = pcm[:len(pcm) // n * n, 0].astype(np.float32).reshape(-1, n)
    db = 20 * np.log10(np.sqrt((x * x).mean(1)) + 1)
    lo, hi = np.percentile(db, [60, 99.5])
    if hi - lo < 3:  # 내내 비슷한 크기
        return None
    return np.interp(t, (np.arange(len(db)) + 0.5) * n / 8000, np.clip((db - lo) / (hi - lo), 0, 1))


def write_image(path: Path, img, quality=90) -> None:
    ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:  # 한글 폴더에서도 되도록 직접 쓴다
        path.write_bytes(data.tobytes())


def read_image(path: Path):
    try:
        return cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def get_part(source: str, a: float, b: float, dest: Path, cancelled=lambda: False) -> Path:
    try:
        return (fetch_section if is_link(source) else cut)(source, a, b, dest, cancelled=cancelled)
    except Stopped:
        raise Cancelled from None


def put_pics(f: Field, pics: dict) -> None:
    for q in f.folder.glob("pick_*.jpg"):
        q.unlink(missing_ok=True)
    for name, img in pics.items():
        write_image(f.image(name), img, 85)


def search(source: str, title: str, folder: Path, temp: Path, tell=lambda p, text: None, cancelled=lambda: False,
           old: Field | None = None) -> Field:
    """주요 장면을 찾고, 선을 맞출 세 곳까지 준비한다. 결과는 folder에 저장한다(영상은 저장하지 않는다).

    old: 전에 찾아 둔 것. 선을 이미 확인했으면 그 선과 공격 방향은 두고 추천 장면만 새로 고른다.
    """
    done = old is not None and old.ready
    at = 0.1 if is_link(source) else 0.25  # 진행 막대에서 영상을 준비하는 몫

    def tick():
        if cancelled():
            raise Cancelled

    def part(a, b, text):
        return lambda p: tell(a + (b - a) * min(1.0, p), text)

    f = Field(Path(folder), source, title)
    f.folder.mkdir(parents=True, exist_ok=True)
    with Preview(temp) as box:
        if is_link(source):
            fetch_preview(source, box.file, on_progress=part(0, 0.1, "영상을 저화질로 잠깐 받는 중"), cancelled=cancelled)
        else:
            _shrink(source, box.file, part(0, at, "영상을 가볍게 바꾸는 중"), cancelled)
        tick()
        s = scan(box.file, part(at, 0.97 if done else 0.58, "주요 장면을 찾는 중"), cancelled)
        tick()
        f.put_scan(s)
        f.picks = find(s.t, [np.nan if c is None else c.pan for c in s.cams], loudness(box.file, s.t))
        pics = {}  # 다 모은 뒤에 한꺼번에 저장한다. 중간에 그만둬도 예전 목록의 그림이 섞이지 않게
        for n, p in enumerate(f.picks):
            tick()
            for name, t in ((f"pick_{n}_start", p.start + 0.5), (f"pick_{n}", p.peak), (f"pick_{n}_end", p.end - 0.5)):
                img = fields.still(box.file, t)
                if img is not None:
                    pics[name] = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
        if done:
            put_pics(f, pics)
            old.picks, old.title, old.played = f.picks, title or old.title, False
            old.save()
            return old
        found = sample_lines(box.file, s, part(0.58, 0.6, "경기장 선이 잘 보이는 곳을 찾는 중"), cancelled)
        bases = rough(found, part(0.6, 0.8, "경기장 선이 잘 보이는 곳을 찾는 중"), cancelled)
        tick()
        f.spots = choose_spots(box.file, s, bases[0] if bases else None, cancelled=cancelled)
        tick()
        put_pics(f, pics)
    # 여기부터는 저화질 영상이 없다. 세 곳만 선명하게 가져온다
    text = "세 곳의 선을 미리 그리는 중"
    tell(0.82, text)

    def sharp(spot):
        dest = f.folder / f"{spot.place}.tmp.mp4"
        try:
            c = Clip(get_part(source, spot.t, min(spot.t + 1.5, max(f.seconds, spot.t + 0.5)), dest, cancelled))
            img = c.frame(0).to_ndarray(format="bgr24")
            c.close()
        except (SourceError, VideoError):
            logging.warning("선명한 화면을 가져오지 못함: %s", spot.place, exc_info=True)
            return None
        finally:
            dest.unlink(missing_ok=True)
        if img.shape[:2] != fields.SIZE[::-1]:
            img = cv2.resize(img, fields.SIZE, interpolation=cv2.INTER_CUBIC)
        write_image(f.image(spot.place), img, 95)
        return img

    with ThreadPoolExecutor(3) as pool:
        images = dict(zip([q.place for q in f.spots], pool.map(sharp, f.spots)))
    tick()
    f.spots = [q for q in f.spots if images[q.place] is not None]
    draw_ahead(f, images, bases, part(0.86, 1, text), cancelled)
    tick()
    f.save()
    return f


def find_plays(f: Field, temp: Path, seen: dict, tell=lambda p: None, cancelled=lambda: False) -> tuple[list, dict]:
    """패스를 여러 번 이어 간 전개를 찾는다. 결과: (더한 추천 목록, 새 장면의 그림들). f는 바꾸지 않는다.

    저화질에서는 공이 점 하나로 뭉개지므로, 전개일 만한 구간만 선명하게 가져와 AI로 본다. 가져온 영상은 바로 지운다.
    seen: 이미 본 구간. 중간에 그만둬도 다음에 이어서 한다.
    """
    pan = [np.nan if r is None else r[0] for r in f.rel]
    spans = passes.spans(f.t, pan)
    for n, (a, b) in enumerate(spans):
        if (a, b) in seen:
            continue
        part = lambda p: tell((n + p) / len(spans))
        part(0)
        with Preview(temp) as box:
            try:
                if is_link(f.source):
                    fetch_section(f.source, a, b, box.file, cancelled=cancelled)
                else:
                    cut(f.source, a, b, box.file, cancelled, few=passes.HZ)
            except Stopped:
                raise Cancelled from None
            part(0.3)
            looks, pics = passes.watch(box.file, a, lambda t: part(0.3 + 0.7 * t / (b - a)), cancelled)
        if cancelled():
            raise Cancelled
        seen[a, b] = looks, pics
    got = passes.plays([seen[s][0] for s in spans], f.look)
    new = add_plays([p for p in f.picks if p.kind != "play"], got, f.seconds)
    pics = {}
    every = {t: img for _, more in seen.values() for t, img in more.items()}
    for n, p in enumerate(new):
        if p.kind == "play" and every:
            for name, t in ((f"pick_{n}_start", p.start + 0.5), (f"pick_{n}", p.peak), (f"pick_{n}_end", p.end - 0.5)):
                pics[name] = every[min(every, key=lambda x: abs(x - t))]
    return new, pics


def build(f: Field, start: float, end: float, library: Library, tell=lambda p, text: None, cancelled=lambda: False) -> tuple[Scene, bool]:
    """장면 하나를 가져와 작전판까지 만든다. 결과: (장면, 작전판이 만들어졌는지)

    선을 이어 쓸 수 없으면 분석만 해 두고, 사용자가 장면을 열어 직접 선을 맞추게 한다.
    """
    def tick():
        if cancelled():
            raise Cancelled

    folder = library.new_folder()
    try:
        tell(0.02, "선명한 화질로 가져오는 중")
        get_part(f.source, start, end, folder / "clip.mp4", cancelled)
        tick()
        scene = Scene(folder, f.title or "제목 없음", f.source, start, end, f"{datetime.now():%Y-%m-%d %H:%M}",
                      round(f.length, 1), round(f.width, 1), not f.ready)
        motion, people, balls = analyse(scene.clip, lambda p, text: tell(0.1 + 0.6 * p, text), cancelled)
        save_analysis(scene.analysis, motion, people, balls)
        tell(0.72, "경기장 선을 이어 맞추는 중")
        clip = Clip(scene.clip)
        try:
            got = carry(f, clip, start, motion, tick)
            fps = clip.fps
        finally:
            clip.close()
        if got and got.held:
            tell(0.92, "같은 선수를 이어 붙이는 중")
            tracks, found = build_tracks(people, got.cams, f.pitch, fps)
            tick()
            scene.marks = got.marks
            scene.save_result(Result(got.cams, got.doubt, f.pitch, got.error,
                                     Squad(tracks, first_left=guess_first_left(tracks)), [feature_to_rgb(c) for c in found]))
        scene.save()
        return scene, bool(got and got.held)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
