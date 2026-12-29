from dataclasses import replace

import numpy as np
import pytest

from core.edit import Squad
from core.notes import ARROW, COLORS, TEXT, ZONE, Note, starts
from core.pitch import Pitch
from core.project import Result, Scene
from core.sound import load_sound, with_holds
from core.video_io import Clip, VideoError
from tests.test_program import camera

FPS = 30


def make_video(path, n=60, beep=1.0):
    """1초마다 밝기가 바뀌고, beep초에 소리가 시작되는 영상"""
    import av
    rate = 44100
    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=FPS)
        v.width, v.height, v.pix_fmt = 640, 360, "yuv420p"
        a = c.add_stream("aac", rate=rate, layout="mono")
        for i in range(n):
            c.mux(v.encode(av.VideoFrame.from_ndarray(np.full((360, 640, 3), 40 + i, np.uint8), format="rgb24")))
        c.mux(v.encode())
        t = np.arange(n * rate // FPS)
        wave = (np.sin(t * 2 * np.pi * 600 / rate) * 12000 * (t >= beep * rate)).astype(np.int16)
        f = av.AudioFrame.from_ndarray(wave[None], format="s16", layout="mono")
        f.rate, f.pts = rate, 0
        for g in av.AudioResampler(format="fltp", layout="mono", rate=rate).resample(f):
            c.mux(a.encode(g))
        c.mux(a.encode())
    return path


def loud_from(pcm, rate=44100):
    return np.flatnonzero(np.abs(pcm[:, 0].astype(int)) > 4000)[0] / rate


def result(n=60):
    cam = replace(camera(0), w=640, h=360, f=500)
    return Result([cam] * n, np.zeros(n), Pitch(100, 60), 1.0, Squad([]), [(230, 230, 230), (220, 40, 40)])


def test_note_rules():
    n = Note(1, ARROW, (10, 10), (15, 10), 30, 60)
    assert n.visible(30) and n.visible(60) and not n.visible(29) and not n.visible(61)
    assert n.moved(1, -2).a == (11, 8) and n.moved(1, -2).b == (16, 8)
    assert n.big_enough and not Note(1, ZONE, (10, 10), (15, 10.2), 0, 1).big_enough
    assert Note(1, TEXT, (1, 1), (1, 1), 0, 1).big_enough
    assert starts([n, n, Note(2, TEXT, (1, 1), (1, 1), 5, 9)]) == [5, 30]


def test_notes_round_trip_and_broken_file_is_kept(tmp_path):
    s = Scene(tmp_path, "시험")
    assert s.load_notes() == []
    notes = [Note(1, ARROW, (1.5, 2.0), (3.0, 4.0), 3, 9, COLORS[2]), Note(2, TEXT, (5.0, 5.0), (5.0, 5.0), 0, 5, text="간격 좁히기")]
    s.save_notes(notes)
    assert s.load_notes() == notes
    s.notes_file.write_text("{깨짐", encoding="utf-8")
    assert s.load_notes() == notes and "깨짐" in next(tmp_path.glob("*읽지못함*")).read_text(encoding="utf-8")


def test_silence_goes_where_the_picture_stops():
    pcm = np.arange(1, 1001, dtype=np.int16)[:, None]
    out = with_holds(pcm, 100, [(2.0, 1.0), (5.0, 0.5)], 11.5)[:, 0]
    assert len(out) == 1150 and out[199] == 200 and not out[200:300].any() and out[300] == 201
    assert out[599] == 500 and not out[600:650].any() and out[650] == 501 and out[-1] == 1000
    assert len(with_holds(pcm[:300], 100, [(8.0, 1.0)], 11)) == 1100  # 소리가 영상보다 짧을 때


@pytest.mark.parametrize("layout", ["pip", "side", "video", "board"])
def test_saved_video_stops_and_keeps_sound_in_time(tmp_path, qtbot, layout):
    from ui.compose import Look
    from ui.export import Options, export, plan
    src = make_video(tmp_path / "원본.mp4")
    assert abs(loud_from(load_sound(src)) - 1.0) < 0.05
    notes = [Note(1, ZONE, (40, 30), (60, 45), 15, 40, COLORS[2]), Note(2, TEXT, (50, 35), (50, 35), 15, 40, text="여기 비었어요")]
    dest = export(src, tmp_path / "결과.mp4", result(), Look(), notes, Options(layout, 1.0))
    c = Clip(dest)
    assert c.size == plan(layout, (640, 360))[0] and abs(c.count - 90) <= 1  # 2초 + 멈춤 1초
    if layout == "video":
        g = [c.frame(i).to_ndarray(format="rgb24")[100, 300].mean() for i in (10, 20, 40, 60, 89)]
        assert abs(g[1] - g[2]) < 2 and g[0] < g[1] < g[3] < g[4]  # 15번 장면에서 30장 동안 멈춤
        assert abs(g[4] - 99) < 4
    c.close()
    assert abs(loud_from(load_sound(dest)) - 2.0) < 0.06
    assert sorted(p.name for p in tmp_path.iterdir()) == ["결과.mp4", "원본.mp4"]


def test_cancelled_or_failed_save_leaves_nothing(tmp_path, qtbot):
    from core.analysis import Cancelled
    from ui.compose import Look
    from ui.export import Options, export
    src = make_video(tmp_path / "원본.mp4", 30)
    old = tmp_path / "결과.mp4"
    old.write_bytes(b"before")
    with pytest.raises(Cancelled):
        export(src, old, result(30), Look(), [], Options(), cancelled=lambda: True)
    assert old.read_bytes() == b"before"
    (tmp_path / "파일").write_text("x")
    with pytest.raises((VideoError, OSError)):
        export(src, tmp_path / "파일" / "a.mp4", result(30), Look(), [], Options())
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["결과.mp4", "원본.mp4", "파일"])
