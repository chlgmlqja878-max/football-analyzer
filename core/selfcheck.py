"""완성된 실행기가 제대로 되는지 창 없이 점검한다: 실행기 --check 결과.json 영상파일또는링크

뒤에 --find를 붙이면 주요 장면 찾기부터 작전판까지도 해 본다(몇 분 걸린다).
"""
from __future__ import annotations

import importlib
import json
import tempfile
import time
import traceback
from pathlib import Path


def _save(clip: Path, dest: Path) -> list:
    """소리와 메모가 들어간 영상 저장이 되는지: [너비, 높이, 장면 수, 소리 길이(초)]"""
    import numpy as np

    from ui.compose import Look
    from ui.export import Options, export

    from .edit import Squad
    from .notes import TEXT, Note
    from .pitch import Camera, Pitch
    from .project import Result
    from .sound import Player, load_sound
    from .video_io import Clip

    c = Clip(clip)
    size, n = c.size, c.count
    c.close()
    r = Result([Camera(50, 65, 4, 0, -0.08, 0, 1500, *size)] * n, np.zeros(n), Pitch(), 0.0, Squad([]), [(230, 230, 230), (220, 40, 40)])
    export(clip, dest, r, Look(), [Note(1, TEXT, (50, 40), (50, 40), 10, 60, text="점검")], Options(hold=1.0))
    c = Clip(dest)
    out = [*c.size, c.count]
    c.close()
    sound = load_sound(dest)
    player = Player()
    player.pcm = None if sound is None else sound[:Player.RATE // 5, :1] * 0  # 들리지 않는 소리로 재생 기능만 확인
    player.play(0)
    player.close()
    return [*out, None if sound is None else round(len(sound) / 44100, 2)]


def _find(source: str, tmp: Path) -> dict:
    from . import finder
    from .field import PLACES
    from .project import Library

    began, steps = time.time(), {}
    f = finder.search(source, "점검", tmp / "경기장", tmp / "임시", lambda p, t: steps.setdefault(t, round(time.time() - began, 1)))
    out = {"steps": steps, "search_seconds": round(time.time() - began, 1), "picks": len(f.picks),
           "drawn": {s.place: len(s.marks) for s in f.spots}, "left_over": [str(q) for q in (tmp / "임시").rglob("*")]}
    for s in f.spots:  # 창에서는 사용자가 확인한다
        s.ok = len(s.marks) >= 6
    out["line_error"], f.ready = round(f.solve(), 2), any(s.ok for s in f.spots)
    out["pitch"] = [round(f.length, 1), round(f.width, 1)]
    p = f.picks[0]
    scene, ready = finder.build(f, p.start, min(p.end, p.start + 15), Library(tmp / "장면"))
    r = scene.load_result()
    out |= {"pick": [p.kind, p.start, p.end], "board": ready, "players": len(r.squad.tracks) if r else 0,
            "unsure": round(float((r.doubt > 0.3).mean()), 2) if r else None, "total_seconds": round(time.time() - began, 1)}
    if not ready or out["left_over"] or len(f.spots) < len(PLACES):
        raise RuntimeError(f"주요 장면 점검 실패: {out}")
    return out


def run(report: str, source: str, find=False) -> int:
    from . import analysis
    from . import updater
    from .video_io import Clip, cut
    from .youtube_source import fetch_section

    out, began = {"ok": False}, time.time()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            yt = updater.load()
            out["yt_dlp"] = [updater.bundled(), importlib.import_module("yt_dlp.version").__version__, str(Path(yt.__file__).parent)]
            clip = Path(tmp) / "점검.mp4"
            (fetch_section if "://" in source else cut)(source, 1, 5, clip)
            out["fetch_seconds"] = round(time.time() - began, 1)
            c = Clip(clip)
            out["video"] = [*c.size, c.count]
            c.close()
            motion, people, _ = analysis.analyse(clip)
            out |= {"engine": analysis.make_detector()[1], "frames": len(motion.flows),
                    "people": [len(p[0]) for p in people.values()][:5],
                    "seconds": round(time.time() - began, 1)}
            out["saved"] = _save(clip, Path(tmp) / "저장.mp4")
            if find:
                out["find"] = _find(source, Path(tmp))
            out["ok"] = True
    except Exception:
        out["error"] = traceback.format_exc()
    Path(report).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if out["ok"] else 1
