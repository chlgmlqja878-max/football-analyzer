"""영상 한 장면을 끝까지 훑어 선수, 공, 배경 움직임을 모은다."""
from __future__ import annotations

import logging
import queue
import sys
import threading
from pathlib import Path

import numpy as np

from .detect import BALL, PERSON, Detector
from .motion import MotionReader
from .teams import shirt_feature
from .video_io import Clip

DETECT_HZ = 10


class Cancelled(Exception):
    pass


def model_path() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).parents[1]))
    for p in (base / "models",
              Path.home() / "Desktop" / "AI 작업물" / "스킬 및 플러그인" / "축구분석-도구" / "models"):
        # .xml은 용량을 절반으로 줄인 OpenVINO용(윈도우), .onnx는 원본
        for name in ("rfdetr_small.xml", "rfdetr_small.onnx")[sys.platform != "win32":]:
            if (p / name).exists():
                return p / name
    raise FileNotFoundError("선수 찾기 AI 파일이 없어요. 프로그램을 다시 설치해 주세요.")


_ready: tuple[Detector, str] | None = None
_busy = threading.Lock()  # AI는 하나만 올려 두고, 한 번에 한 화면씩만 맡긴다


def make_detector() -> tuple[Detector, str]:
    """이 컴퓨터에서 되는 가장 빠른 방법을 고른다. 한 번 올리면 프로그램이 꺼질 때까지 다시 쓴다."""
    global _ready
    with _busy:
        if _ready is None:
            _ready = _load()
        return _ready


def _load() -> tuple[Detector, str]:
    path = model_path()
    if sys.platform == "win32":
        for engine, how in (("ov-gpu", "내장 그래픽"), ("ov-cpu", "일반 계산")):
            try:
                d = Detector(path, engine, (3, 1), person_thr=0.2)
                d(np.zeros((1080, 1920, 3), np.uint8))  # 실제로 계산이 되는지까지 확인
                return d, how
            except Exception:
                logging.warning("%s 방식으로 AI를 켜지 못함", engine, exc_info=True)
        raise RuntimeError("이 컴퓨터에서 AI를 켜지 못했어요")
    return Detector(path, "ort", (3, 1), person_thr=0.2), "일반 계산"


def analyse(clip_path, on_progress=lambda p, text: None, cancelled=lambda: False) -> tuple[MotionReader, dict, dict]:
    """결과: (배경 움직임, {장면: (상자, 점수, 색)}, {장면: 공 상자와 점수})"""
    clip = Clip(clip_path)
    step = max(1, round(clip.fps / DETECT_HZ))
    motion, people, balls = MotionReader(), {}, {}
    jobs: queue.Queue = queue.Queue(maxsize=6)
    failed: list[BaseException] = []
    stop = threading.Event()

    def detect_loop():
        try:
            det, how = make_detector()
            while (job := jobs.get()) is not None:
                if stop.is_set():
                    continue
                i, frame = job
                with _busy:
                    d = det(frame)
                p, b = d[d[:, 5] == PERSON], d[d[:, 5] == BALL]
                feats = np.array([shirt_feature(frame, x) for x in p], np.float32).reshape(-1, 3)
                people[i] = (p[:, :4].astype(np.float32), p[:, 4].astype(np.float32), feats)
                balls[i] = b[b[:, 4].argsort()[::-1][:1], :5].astype(np.float32)
                on_progress(min(0.99, (i + step) / clip.count), f"선수를 찾는 중 ({how})")
        except BaseException as exc:
            failed.append(exc)
            while jobs.get() is not None:  # 보내는 쪽이 멈추지 않게 비운다
                pass

    worker = threading.Thread(target=detect_loop, daemon=True)
    worker.start()
    on_progress(0.0, "AI를 준비하는 중")
    try:
        for i, frame in clip:
            if cancelled():
                stop.set()
                raise Cancelled
            if failed:
                break
            motion.add(frame)
            if i % step == 0:
                jobs.put((i, frame))
    except BaseException:
        stop.set()
        raise
    finally:
        jobs.put(None)
        while worker.is_alive():
            worker.join(0.2)
            if cancelled():
                stop.set()
        clip.close()
    if failed:
        raise failed[0]
    if cancelled():
        raise Cancelled
    return motion, people, balls


def save_analysis(path: Path, motion: MotionReader, people: dict, balls: dict) -> None:
    ids = sorted(people)
    cat = lambda xs, d: np.concatenate(xs) if xs else np.zeros((0, d), np.float32)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, det_id=np.array(ids, int), det_n=np.array([len(people[i][0]) for i in ids], int),
             det_box=cat([people[i][0] for i in ids], 4), det_score=np.concatenate([people[i][1] for i in ids]),
             det_feat=cat([people[i][2] for i in ids], 3), ball_n=np.array([len(balls[i]) for i in ids], int),
             ball=cat([balls[i] for i in ids], 5), **motion.to_arrays())
    tmp.replace(path)


def load_analysis(path: Path) -> tuple[MotionReader, dict, dict]:
    with np.load(path) as f:
        z = {k: f[k] for k in f.files}
    c = np.cumsum(z["det_n"])[:-1]
    ids = [int(i) for i in z["det_id"]]
    people = dict(zip(ids, zip(np.split(z["det_box"], c), np.split(z["det_score"], c), np.split(z["det_feat"], c))))
    balls = dict(zip(ids, np.split(z["ball"], np.cumsum(z["ball_n"])[:-1])))
    return MotionReader.from_arrays(z), people, balls
