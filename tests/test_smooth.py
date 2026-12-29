"""재생이 고르게 넘어가는지: 박자 맞추기, 미리 풀기, 그려 둔 그림이 새로 그린 것과 같은지"""
import av
import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QPointF, QTimer
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QWidget

from core.pitch import Pitch
from core.video_io import Ahead, Clip, sized
from tests.test_program import camera
from ui.motion import Beat, pace


def play(fps, hz, seconds, late=lambda n: 0.0):
    """hz 모니터에서 fps 영상을 틀었을 때 화면마다 보인 장면 번호"""
    last, out = 0, []
    for n in range(1, int(hz * seconds)):
        last = pace((n / hz + late(n)) * fps, last, fps / hz)
        out.append(last)
    return np.array(out)


def test_same_speed_shows_every_frame_even_when_the_clock_shakes():
    rng = np.random.default_rng(1)
    jitter = rng.uniform(-0.006, 0.006, 5000)
    got = play(59.94, 60, 60, lambda n: jitter[n])
    step = np.diff(got)
    assert set(step) <= {0, 1, 2} and (step != 1).sum() <= 8  # 1분에 몇 번만 시계에 맞춘다
    assert abs(got[-1] - 59.94 * 60) < 3  # 소리와 어긋나지 않는다


@pytest.mark.parametrize("fps, hz", [(30, 60), (29.97, 60), (60, 120), (25, 60), (60, 144), (15, 60)])
def test_slower_video_keeps_time_and_never_goes_back(fps, hz):
    got = play(fps, hz, 20)
    assert (np.diff(got) >= 0).all() and np.diff(got).max() == 1 and abs(got[-1] - fps * 20) < 2


def test_slow_computer_skips_instead_of_falling_behind():
    assert pace(10.2, 5, 1.0) == 10 and pace(7.1, 6, 1.0) == 7 and pace(5.0, 5, 1.0) == 5


def test_beat_follows_the_screen_and_stops(qtbot):
    w = QWidget()
    qtbot.addWidget(w)
    beat, n = Beat(w), []
    beat.timeout.connect(lambda: n.append(1))
    assert not beat.isActive()
    beat.start()
    loop = QEventLoop()
    QTimer.singleShot(500, loop.quit)
    loop.exec()
    assert beat.isActive() and len(n) > 8
    beat.stop()
    seen = len(n)
    qtbot.wait(80)
    assert len(n) == seen and not beat.isActive()


def test_frames_prepared_ahead_are_the_right_ones(tmp_path):
    path = tmp_path / "a.mp4"
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=30)
        st.width, st.height, st.pix_fmt, st.gop_size = 320, 180, "yuv420p", 10
        for k in range(40):
            for q in st.encode(av.VideoFrame.from_ndarray(np.full((180, 320, 3), 6 * k, np.uint8), format="rgb24")):
                c.mux(q)
        for q in st.encode():
            c.mux(q)
    clip, plain = Clip(path), Clip(path)
    ahead, size = Ahead(clip), (320, 180)
    for i in [0, 1, 2, 3, 5, 6, 4, 5, 6, 20, 21]:  # 차례로, 건너뛰어서, 뒤로
        frame, ready = ahead.frame(i)
        want = sized(plain.frame(i), *size)
        assert (sized(frame, *size) == want).all() and (ready is None or (ready == want).all())
        ahead.want(i + 1, size)
    ahead.want(10 ** 6, size)  # 영상 끝 너머
    assert ahead.frame(3)[1] is None
    ahead.close(), clip.close(), plain.close()


def picture(draw, k=1.25):
    im = QImage(200, 100, QImage.Format_RGB32)
    im.setDevicePixelRatio(k)
    im.fill(QColor("#2a6b48"))
    p = QPainter(im)
    p.setRenderHint(QPainter.Antialiasing)
    draw(p)
    p.end()
    return np.frombuffer(im.constBits(), np.uint8).reshape(100, 200, 4)[..., :3].astype(int)


@pytest.mark.parametrize("text, square, board, solid", [("A", False, True, True), ("B2", False, False, False), ("김민수", True, True, True)])
def test_stamped_badge_looks_like_the_drawn_one(qapp, text, square, board, solid):
    from ui.views import draw_badge, stamp_badge
    for x in (70.0, 70.33, 71.9):
        a = picture(lambda p: draw_badge(p, QPointF(x, 40.6), 13.0, QColor("#f03c46"), text, solid, False, square, board))
        b = picture(lambda p: stamp_badge(p, QPointF(x, 40.6), 13.0, QColor("#f03c46"), text, solid, square, board))
        assert np.abs(a - b).mean() < 1.2


def test_board_moves_between_two_frames():
    from dataclasses import replace
    from types import SimpleNamespace

    from core.edit import Squad
    from core.project import Result
    from tests.test_edit import tr
    from ui.compose import Look, compose
    one = tr(1, 0, 60)
    r = Result([camera(0)] * 60, np.zeros(60), Pitch(100, 60), 1.0, Squad([replace(one, xy=one.xy + np.outer(one.frames * 0.1, [1, 0]))]), [(230, 230, 230), (220, 40, 40)])

    def at(i):
        b = SimpleNamespace()
        compose(SimpleNamespace(), b, r, i, Look(), [], 30.0, (1920, 1080))
        return b.players[0][2]
    assert np.allclose(at(10.5), (at(10) + at(11)) / 2) and not np.allclose(at(10), at(11))


def test_empty_pitch_is_redrawn_when_the_colours_or_size_change(qapp):
    from ui import theme
    from ui.export import BoardCanvas
    b = BoardCanvas(300, 200)
    shots = []
    for change in (lambda: None, lambda: None, lambda: setattr(b, "pitch", Pitch(90, 60))):
        change()
        shots.append(picture(b.paint, 0.5))
    assert (shots[0] == shots[1]).all() and (shots[0] != shots[2]).any()


@pytest.mark.parametrize("which", ["VideoView", "BoardView"])
def test_drawings_can_still_be_dragged_while_the_view_repaints(qtbot, which):
    """그리는 동안 잠깐 기억해 두는 값이 끌어 옮기기와 섞이면 안 된다."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QMouseEvent

    from core.notes import ARROW, Note
    from ui import views
    w = getattr(views, which)()
    qtbot.addWidget(w)
    w.resize(800, 500)
    w.pitch, w.cam, w.notes_live = Pitch(100, 60), camera(0), True
    w.image = QImage(800, 450, QImage.Format_RGB32)
    n = Note(1, ARROW, (45.0, 30.0), (55.0, 30.0), 0, 90, "#ffe14d", "")
    w.notes, moved = [(n, False)], []
    w.note_moved.connect(lambda *a: moved.append(a))
    w.show()
    q, _ = w.project([(50.0, 30.0)])
    for kind, dx, held in ((QEvent.MouseButtonPress, 0, Qt.LeftButton), (QEvent.MouseMove, 15, Qt.LeftButton),
                           (QEvent.MouseMove, 40, Qt.LeftButton), (QEvent.MouseButtonRelease, 40, Qt.NoButton)):
        at = QPointF(q[0][0] + dx, q[0][1])
        w.repaint()
        e = QMouseEvent(kind, at, w.mapToGlobal(at), Qt.LeftButton if kind != QEvent.MouseMove else Qt.NoButton, held, Qt.NoModifier)
        {QEvent.MouseButtonPress: w.mousePressEvent, QEvent.MouseMove: w.mouseMoveEvent, QEvent.MouseButtonRelease: w.mouseReleaseEvent}[kind](e)
        w.repaint()
    assert moved and moved[-1][0] == 1 and moved[-1][-1] and abs(moved[-1][1]) > 0.5
