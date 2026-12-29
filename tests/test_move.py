"""발표하며 선수를 다른 자리로 옮기기: 작전판과 영상이 같은 자리를 가리키는지"""
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtWidgets import QApplication

from core.edit import Squad
from core.notes import ARROW, MOVE, Note, follow, from_dict, moves_at
from core.pitch import Pitch
from core.project import Result
from tests.test_edit import tr
from tests.test_program import camera
from ui.compose import Look, compose
from ui.views import BoardView, VideoView

COLORS = [(230, 230, 230), (220, 40, 40)]
FAR, NEAR = (50.0, 12.0), (50.0, 45.0)


def scene():
    at = lambda x, y: lambda f: (x, y)
    return Result([camera(0)] * 50, np.zeros(50), Pitch(100, 60), 1.0,
                  Squad([tr(1, 0, 50, at(46, 30)), tr(2, 0, 50, at(52, 34)), tr(3, 1, 20, at(55, 26), team=1)]), COLORS)


def views(qtbot):
    v, b = VideoView(), BoardView()
    for w, size in ((v, (960, 540)), (b, (900, 600))):
        qtbot.addWidget(w)
        w.resize(*size)
        w.pitch = Pitch(100, 60)
    v.image = QImage(960, 540, QImage.Format_RGB32)
    v.image.fill(0)
    return v, b


def show(v, b, notes, i=10, **look):
    out = compose(v, b, scene(), i, Look(**look), notes, 30.0, (1920, 1080))
    v.grab(), b.grab()
    return out


def drag(w, a, b):
    for kind, q, button, held in ((QMouseEvent.MouseButtonPress, a, Qt.LeftButton, Qt.LeftButton), (QMouseEvent.MouseMove, b, Qt.NoButton, Qt.LeftButton),
                                  (QMouseEvent.MouseButtonRelease, b, Qt.LeftButton, Qt.NoButton)):
        QApplication.sendEvent(w, QMouseEvent(kind, q, w.mapToGlobal(q), button, held, Qt.NoModifier))


def test_same_spot_on_both_and_smaller_when_farther(qtbot):
    v, b = views(qtbot)
    tall = {}
    for to in (FAR, NEAR):
        show(v, b, [Note(1, MOVE, (46, 30), to, 5, 30, who=1)])
        foot, _, tall[to] = v.pins[1]
        assert np.allclose(v.cam.to_pitch([v.to_px(foot)])[0], to, atol=0.05)
        assert np.allclose(next(q[2] for q in b.players if q[0] == 1), to)
        assert len([q for q in b.players if q[0] == 1]) == 1  # 옮긴 자리에만 이름표가 있다
    assert tall[FAR] < tall[NEAR]
    show(v, b, [Note(1, MOVE, (46, 30), FAR, 5, 30, who=1)], i=31)
    assert not v.moved and not b.moved and not v.pins


def test_dragging_on_either_side_tells_the_place_on_the_ground(qtbot):
    v, b = views(qtbot)
    show(v, b, [])
    for w in (v, b):
        got = []
        w.tool = MOVE
        w.carried.connect(lambda *a: got.append(a))
        foot = w.foot_of(1)
        grab = foot - QPointF(0, 12 if w is v else 0)  # 영상에서는 몸을 잡는다
        drag(w, grab, grab + QPointF(-60, 25))
        assert got[-1][0] == 1 and got[-1][3]
        want = v.cam.to_pitch([v.to_px(foot + QPointF(-60, 25))])[0] if w is v else b.to_field(foot + QPointF(-60, 25))
        assert np.allclose(got[-1][1:3], want, atol=1e-6)
        got.clear()
        drag(w, grab, grab)  # 누르기만 하면 옮기지 않는다
        assert not got


def test_measures_use_the_real_place_unless_asked(qtbot):
    v, b = views(qtbot)
    n = [Note(1, MOVE, (46, 30), (20.0, 50.0), 5, 30, who=1)]
    assert np.allclose(show(v, b, n)[0][3].box, show(v, b, [])[0][3].box)
    assert show(v, b, n, manual=True)[0][3].box[0] == 20.0


def test_player_who_left_the_screen_still_shows_where_he_was_put(qtbot):
    v, b = views(qtbot)
    show(v, b, [Note(1, MOVE, (55, 26), FAR, 5, 40, who=3)], i=30)  # 3번은 20번 장면까지만 나온다
    assert not v.moved[3].here and 3 in v.pins and any(q[0] == 3 for q in b.players)
    show(v, b, [Note(1, MOVE, (55, 26), FAR, 5, 40, who=77)])  # 지워진 선수
    assert not v.moved


def test_moves_follow_the_player_through_edits():
    r = scene()
    spot = lambda t, i: None if t.at(i) is None else t.at(i)[0]
    n = Note(1, MOVE, (46.0, 30.0), FAR, 5, 30, who=1)
    arrow = Note(2, ARROW, (1, 1), (5, 5), 0, 9)
    q = r.squad
    new = q.split(1, 3, 30.0)
    assert [m.who for m in follow([n, arrow], spot, q.tracks)] == [new, None]
    q.remove(new)
    assert follow([n, arrow], spot, q.tracks) == [arrow]
    moved = follow([Note(1, MOVE, (50.0, 30.0), FAR, 5, 30, who=2)], spot, q.tracks, same=True)[0]
    assert moved.who == 2 and moved.a == (52.0, 34.0)


def test_latest_move_wins_and_old_files_still_open():
    a, b = (Note(k, MOVE, (1, 1), (k, k), s, 30, who=4) for k, s in ((1, 5), (2, 20)))
    assert moves_at([b, a], 25)[4] is b and moves_at([b, a], 10)[4] is a and not moves_at([a, b], 31)
    old = dict(id=1, kind=ARROW, a=[1, 2], b=[3, 4], start=0, end=9, color="#ffffff", text="")
    assert from_dict(old).who is None


def test_player_is_cut_out_from_what_changed_behind_him():
    import cv2
    from core.cutout import cut_player
    rng = np.random.default_rng(0)
    grass = cv2.GaussianBlur(rng.integers(60, 130, (400, 700, 3)).astype(np.uint8), (0, 0), 3)
    grass[:, :, 1] += 40
    cv2.line(grass, (0, 250), (700, 265), (240, 240, 240), 6)  # 경기장 선이 몸 뒤로 지나간다

    def frame(i):
        img, x = grass.copy(), 350 + (i - 300) * 3
        cv2.rectangle(img, (x - 14, 215), (x + 14, 260), (210, 30, 40), -1)
        cv2.rectangle(img, (x - 12, 260), (x + 12, 300), (20, 20, 30), -1)
        cv2.circle(img, (x, 207), 9, (200, 160, 130), -1)
        return img

    cams = [camera(0)] * 600
    cams = [type(c)(**{**c.__dict__, "w": 700, "h": 400}) for c in cams]
    out = cut_player(frame, cams, 300, 30.0, (350, 300), 102)
    solid = out.pic[..., 3] > 128
    k = out.tall / 102
    at = lambda x, y: solid[round(out.foot[1] + (y - 300) * k), round(out.foot[0] + (x - 350) * k)]
    assert at(350, 240) and at(350, 285) and at(350, 206)
    assert not at(320, 251) and not at(385, 257) and not at(350, 180)  # 잔디와 선은 남지 않는다
    assert cut_player(frame, cams, 300, 30.0, (690, 300), 102) is None  # 화면 끝에 걸린 선수


def test_player_who_was_moved_becomes_see_through_where_he_really_was():
    from types import SimpleNamespace as Bag
    from core.ghost import LEFT, cover, missing, plate
    from core.notes import MOVE, Note
    grass = np.full((400, 700, 3), (60, 120, 50), np.uint8)
    grass[250:256] = 240  # 경기장 선
    cam = type(camera(0))(**{**camera(0).__dict__, "w": 700, "h": 400, "tilt": 0.1})
    foot = lambda i: np.array([350.0 + (i - 100) * 2, 300.0])

    class Someone:
        def __init__(self, id, where):
            self.id, self.where, self.frames = id, where, np.arange(400)

        def at(self, i):
            return cam.to_pitch([self.where(i)])[0], None, 100.0

    def frame(i):
        img = grass.copy()
        for x, y in (foot(i), (460, 290)):
            img[int(y) - 95:int(y), int(x) - 14:int(x) + 14] = (210, 30, 40)
        return Bag(to_ndarray=lambda format: img)

    people = [Someone(1, foot), Someone(2, lambda i: np.array([460.0, 290.0]))]
    clip, r = Bag(count=400, fps=30.0, frame=frame), Bag(cams=[cam] * 400, squad=Bag(tracks=people))
    at = tuple(cam.to_pitch([foot(100)])[0])
    n = Note(1, MOVE, at, (at[0] - 5, at[1]), 100, 190, who=1)
    assert [k for _, k in missing([n], {}, 400, 30.0)] == [0, 1]  # 3초 보이는 동안 배경 두 조각
    p = plate(clip, r, n, 0)
    for i in (100, 130):  # 멈춘 화면과, 재생해서 선수가 움직인 뒤
        pic, x0, y0 = cover(p, cam, foot(i), 100.0, 1.0, [(np.array([460.0, 290.0]), 100.0)])
        img, h, w = frame(i).to_ndarray("rgb24").astype(float), *pic.shape[:2]
        a = pic[..., 3:] / 255
        img[y0:y0 + h, x0:x0 + w] = img[y0:y0 + h, x0:x0 + w] * (1 - a) + pic[..., :3] * a
        x = int(foot(i)[0])
        want = grass[240, x] * (1 - LEFT) + np.array((210, 30, 40)) * LEFT
        assert abs(img[240, x] - want).max() < 6  # 흐릿하게만 남는다
        assert img[253, x].min() > 180  # 몸에 가려졌던 선이 비쳐 보인다
        assert abs(img[240, 460] - (210, 30, 40)).max() < 6  # 옆 선수는 그대로
