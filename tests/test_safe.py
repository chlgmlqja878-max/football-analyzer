"""믿을 수 없는 수치 감추기, 저장 실패 알리기, 망가진 기록 되돌리기, 그만두기"""
import json
import subprocess
import threading
import time

import numpy as np
import pytest

import core.project as project
from core.edit import Squad
from core.metrics import trust
from core.notes import ARROW, Note
from core.pitch import Pitch
from core.project import Library, Result, Scene
from core.video_io import Stopped, cut, watch
from tests.test_edit import tr
from tests.test_program import camera

FPS, N = 30.0, 300
AT = lambda x, y: lambda f: (x, y)


def pans(turn=0.35):
    """가운데를 보다가 5초부터 오른쪽으로 도는 카메라"""
    return [camera(0.0 if i < 150 else min(turn, (i - 150) / 30 * turn)) for i in range(N)]


def test_last_line_is_not_moved_to_the_next_player():
    # 왼쪽 골대를 지키는 팀. 맨 뒤 1번은 카메라가 돌면 화면을 벗어난다
    team = [tr(1, 0, 168, AT(33, 15)), *(tr(k, 0, N, AT(52 + 2 * k, 10 + 4 * k)) for k in range(2, 7))]
    t = trust(team, pans(), Pitch(100, 60), True, FPS)
    assert t.at(0, 60) == (True, True, None)
    assert t.at(0, 270) == (False, True, 1)  # 5명이 보여도 라인은 모른다
    # 1번이 골키퍼면 상관없다
    team[0].keeper = True
    assert t is not None and trust(team, pans(), Pitch(100, 60), True, FPS).at(0, 270)[2] is None


def test_player_seen_elsewhere_is_not_waited_for():
    # 1번이 있던 자리가 다시 비치는데 아무도 없으면 더는 기다리지 않는다
    back = [camera(0.35 if 58 < i < 120 else 0.0) for i in range(N)]
    team = [tr(1, 0, 60, AT(33, 15)), *(tr(k, 0, N, AT(52 + 2 * k, 10 + 4 * k)) for k in range(2, 7))]
    t = trust(team, back, Pitch(100, 60), True, FPS)
    assert t.at(0, 90)[2] == 1 and t.at(0, 240) == (True, True, None)


def test_few_players_are_not_a_team():
    t = trust([tr(k, 0, N, AT(45 + 3 * k, 20)) for k in range(1, 5)], [camera(0)] * N, Pitch(100, 60), True, FPS)
    assert t.at(0, 30)[1] is False and t.at(1, 30) == (False, False, None)


def test_short_flicker_is_removed():
    from core.metrics import _steady
    on = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0], bool)
    assert _steady(on, 3, 2).astype(int).tolist() == [1] * 9 + [0] * 9


def test_board_and_table_leave_out_what_is_not_known(qtbot):
    from ui.compose import Look, compose
    from ui.export import BoardCanvas, VideoCanvas
    from ui.panels import TacticsPanel
    from PySide6.QtGui import QImage, QPainter
    team = [tr(1, 0, 168, AT(33, 15)), *(tr(k, 0, N, AT(52 + 2 * k, 10 + 4 * k)) for k in range(2, 7))]
    r = Result(pans(), np.zeros(N), Pitch(100, 60), 1.0, Squad(team), [(230, 230, 230), (220, 40, 40)])
    v, b, panel = VideoCanvas(640, 360), BoardCanvas(900, 600), TacticsPanel()
    v.size_px, v.pitch, b.pitch = (1920, 1080), r.pitch, r.pitch
    qtbot.addWidget(panel)
    for i, known in ((60, True), (270, False)):
        m = compose(v, b, r, i, Look(hull=False, box=True), [], FPS, (1920, 1080))[0][3]
        assert len(v.overlays) == known  # 영상 위의 라인
        panel.show_team(0, "#ffffff", r.squad.teams[0], 5, 0, 0, m)
        assert ("화면&nbsp;밖" in panel.cells["line", 0].text()) != known and "이상" in panel.cells["width", 0].text()
        assert ("더 뒤에 있다가" in panel.cells["line", 0].toolTip()) != known
        img = QImage(900, 600, QImage.Format_RGB32)
        p = QPainter(img)
        b.paint(p)
        p.end()
    panel.show_team(0, "#ffffff", r.squad.teams[0], 1, 0, 0, None)
    assert "1명만&nbsp;보임" in panel.cells["line", 0].text()


def test_a_hand_placed_defender_gives_the_line_back():
    from types import SimpleNamespace
    from ui.compose import Look, compose
    team = [tr(1, 0, 168, AT(33, 15)), *(tr(k, 0, N, AT(52 + 2 * k, 10 + 4 * k)) for k in range(2, 7))]
    r = Result(pans(), np.zeros(N), Pitch(100, 60), 1.0, Squad(team), [(230, 230, 230), (220, 40, 40)])
    r.squad.place(0, 270, (30.0, 20.0))
    look = lambda on: compose(SimpleNamespace(), SimpleNamespace(), r, 270, Look(manual=on), [], FPS, (1920, 1080))[0][3]
    assert not look(False).line_known
    assert look(True).line_known and look(True).line == 30


# 기록 ---------------------------------------------------------------------
def saved(tmp_path) -> Scene:
    s = Scene(tmp_path, "시험")
    q = Squad([tr(1, 0, 60, name="민수"), tr(2, 0, 60)], edited=True)
    s.save_result(Result([camera(0)] * 60, np.zeros(60), Pitch(100, 60), 1.0, q, [(1, 2, 3), (4, 5, 6)]))
    return s


@pytest.mark.parametrize("broken", ["", "{깨짐", "[]", '{"tracks": [{}]}', "\x00" * 50])
def test_broken_players_come_back_from_the_copy(tmp_path, broken):
    s = saved(tmp_path)
    assert s.load_result().squad.find(1).name == "민수" and not s.trouble
    s.players_file.write_text(broken, encoding="utf-8")
    r = s.load_result()
    assert r.squad.find(1).name == "민수" and "되돌렸어요" in s.trouble
    assert (tmp_path / "players.읽지못함.json").read_text(encoding="utf-8") == broken
    assert s.load_result() and not s.trouble  # 한 번만 알린다


def test_nothing_is_overwritten_when_there_is_no_copy(tmp_path):
    s = saved(tmp_path)
    for f in tmp_path.glob("*.사본.json"):
        f.unlink()
    s.result_file.write_text("깨짐", encoding="utf-8")
    good = s.players_file.read_text(encoding="utf-8")
    assert s.load_result() is None and "다시 만들어" in s.trouble
    saved(tmp_path)  # 작전판을 다시 만들어도 옛 기록은 남는다
    assert (tmp_path / "players.읽지못함.json").read_text(encoding="utf-8") == good
    s.players_file.write_text("또 깨짐", encoding="utf-8")
    s.load_result()
    assert (tmp_path / "players.읽지못함.json").read_text(encoding="utf-8") == good
    assert (tmp_path / "players.읽지못함2.json").exists()


def test_broken_board_keeps_newer_names(tmp_path):
    s = saved(tmp_path)
    q = s.load_result().squad
    q.update(2, name="지훈")
    s.save_players(q)
    s.result_file.write_text("", encoding="utf-8")
    assert s.load_result().squad.find(2).name == "지훈" and "그대로" in s.trouble


def test_locked_file_is_left_alone(tmp_path, monkeypatch):
    s = saved(tmp_path)
    monkeypatch.setattr(project.Path, "read_text", lambda *a, **k: (_ for _ in ()).throw(PermissionError(13, "잠김")))
    with pytest.raises(PermissionError):
        s.load_result()
    assert s.players_file.exists() and not list(tmp_path.glob("*읽지못함*"))


def test_broken_drawings_come_back(tmp_path):
    s = Scene(tmp_path, "시험")
    notes = [Note(1, ARROW, (10.0, 10.0), (20.0, 20.0), 0, 90)]
    s.save_notes(notes)
    assert s.load_notes() == notes and not s.trouble
    s.notes_file.write_text("", encoding="utf-8")
    assert s.load_notes() == notes and "그림" in s.trouble


def test_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    s, tries = saved(tmp_path), []
    old = s.players_file.read_text(encoding="utf-8")
    real = project.Path.replace

    def locked(self, to):
        tries.append(1)
        if len(tries) <= stop:
            raise PermissionError(13, "잠김")
        return real(self, to)

    monkeypatch.setattr(project.Path, "replace", locked)
    stop = 99
    with pytest.raises(PermissionError):
        s.save_players(Squad([tr(5, 0, 30)]))
    assert s.players_file.read_text(encoding="utf-8") == old and not list(tmp_path.glob("*.tmp"))
    tries.clear()
    stop = 2  # 백신이 잠깐 붙잡은 경우
    s.save_players(Squad([tr(5, 0, 30)]))
    assert json.loads(s.players_file.read_text(encoding="utf-8"))["tracks"][0]["id"] == 5


# 그만두기 -------------------------------------------------------------------
def test_stop_ends_only_my_program():
    import sys
    from types import SimpleNamespace
    box, stop, sleep = SimpleNamespace(Popen=subprocess.Popen), threading.Event(), [sys.executable, "-c", "import time; time.sleep(30)"]
    other = []

    def neighbour():
        with watch(box, lambda: False):
            other.append(box.Popen(sleep))
            other[0].wait()

    threading.Thread(target=neighbour, daemon=True).start()
    while not other:
        time.sleep(0.01)
    try:
        threading.Timer(0.5, stop.set).start()
        began = time.time()
        with watch(box, stop.is_set):
            assert box.Popen(sleep).wait() != 0
        assert time.time() - began < 5 and other[0].poll() is None
    finally:
        other[0].kill()


def test_cut_stops_at_once(tmp_path):
    import imageio_ffmpeg
    src = tmp_path / "a.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=40",
                    "-c:v", "libx264", "-preset", "ultrafast", str(src)], check=True)
    began = time.time()
    with pytest.raises(Stopped):
        cut(src, 0, 40, tmp_path / "b.mp4", lambda: time.time() - began > 0.4)
    assert time.time() - began < 3


def test_home_can_be_stopped_and_used_again(tmp_path, qtbot, monkeypatch):
    from ui import home as h
    lib = Library(tmp_path / "장면")
    page = h.Home(lib, tmp_path / "경기장")
    qtbot.addWidget(page)

    def slow(src, a, b, dest, cancelled):
        dest.write_bytes(b"half")
        while not cancelled():
            time.sleep(0.01)
        raise Stopped

    monkeypatch.setattr(h, "probe_seconds", lambda p: 60)
    monkeypatch.setattr(h, "cut", slow)
    page.from_file(tmp_path / "x.mp4")
    assert page.stop_btn.isVisibleTo(page) and not page.go.isEnabled()
    qtbot.waitUntil(lambda: any(lib.root.iterdir()))
    page.stop_btn.click()
    assert page.job is None and page.go.isEnabled() and not page.stop_btn.isVisibleTo(page) and "그만두었어요" in page.note.text()
    qtbot.waitUntil(lambda: not any(lib.root.iterdir()))
    page.from_file(tmp_path / "x.mp4")  # 바로 다시 시작하고, 이번에는 창을 닫는다
    qtbot.waitUntil(lambda: any(lib.root.iterdir()))
    page.stop_all()
    assert not any(lib.root.iterdir()) and all(j.isFinished() for j in page.leaving)


def test_a_locked_scene_does_not_stop_the_list(tmp_path, qtbot, monkeypatch):
    from ui.home import Home
    lib = Library(tmp_path / "장면")
    for name in ("a", "b"):
        d = lib.root / name
        d.mkdir()
        Scene(d, name).save()
        (d / "clip.mp4").write_bytes(b"")
    read = project.Path.read_text

    def locked(self, *a, **k):
        if self.parent.name == "a":
            raise PermissionError(13, "잠김")
        return read(self, *a, **k)

    monkeypatch.setattr(project.Path, "read_text", locked)
    page = Home(lib, tmp_path / "경기장")
    qtbot.addWidget(page)
    assert page.list.count() == 1 and lib.locked == 1 and "1개" in page.note.text()
    monkeypatch.undo()
    assert len(lib.scenes()) == 2 and lib.locked == 0


def test_enter_does_not_delete_a_scene(tmp_path, qtbot):
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from ui.home import Home
    lib = Library(tmp_path / "장면")
    d = lib.root / "a"
    d.mkdir()
    Scene(d, "a").save()
    (d / "clip.mp4").write_bytes(b"")
    page = Home(lib, tmp_path / "경기장")
    qtbot.addWidget(page)
    page.show()
    page.list.setCurrentRow(0)
    asked = []

    def enter():
        box = QApplication.activeModalWidget()
        asked.append(box.defaultButton().text())
        QTest.keyClick(box, Qt.Key_Return)

    QTimer.singleShot(200, enter)
    page.delete_selected()
    assert asked == ["취소"] and d.exists()


def test_same_folder_opens_only_once(tmp_path):
    import os
    from core.single import claim
    for name in ("하나", "둘"):
        (tmp_path / name / "기록").mkdir(parents=True)
    first, _ = claim(tmp_path / "하나")
    assert first is not None and claim(tmp_path / "하나") == (None, os.getpid())
    other, _ = claim(tmp_path / "둘")
    assert other is not None and other.isLocked()  # 저장 폴더가 다르면 따로 켜진다
    first.unlock()
    again, _ = claim(tmp_path / "하나")
    assert again is not None and again.isLocked()
