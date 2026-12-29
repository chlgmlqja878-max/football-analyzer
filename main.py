"""축구 전술 분석기 - 시작 파일"""
from __future__ import annotations

import errno
import logging
import os
import sys
import threading
from pathlib import Path


def data_root(ask) -> Path | None:
    """장면을 저장할 폴더. 쓸 수 없으면 ask(폴더)로 다른 곳을 묻는다. 그만두면 None"""
    from PySide6.QtCore import QStandardPaths

    from core import place
    where = QStandardPaths.writableLocation
    note = Path(where(QStandardPaths.AppConfigLocation)) / "저장폴더.txt"
    testing = bool(os.environ.get("FA_HOME"))
    root = (None if testing else place.recall(note)) or place.default(where(QStandardPaths.DocumentsLocation))
    while not place.usable(root):
        chosen = ask(root)
        if chosen is None:
            return None
        root = chosen if chosen.name == place.NAME else chosen / place.NAME
        if place.usable(root) and not testing:
            place.remember(note, root)
    return root


def main() -> int:
    from PySide6.QtCore import QStandardPaths, Qt, QTimer
    from PySide6.QtGui import QIcon, QKeySequence, QShortcut
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QStackedWidget

    app = QApplication(sys.argv)
    app.setApplicationName("축구 전술 분석기")
    if "--check" in sys.argv:  # 작업 폴더가 바뀌기 전에 파일 위치를 정해 둔다
        report, source = sys.argv[sys.argv.index("--check") + 1:][:2]
        check = str(Path(report).resolve()), source if "://" in source else str(Path(source).resolve())

    def ask_folder(root):
        if "--check" in sys.argv:
            return None
        from ui.common import dress
        dress(app)
        box = QMessageBox(QMessageBox.Warning, "저장할 폴더에 쓸 수 없어요",
                          f"장면을 저장할 폴더를 만들거나 쓸 수 없어요.\n{root}\n\n"
                          "다른 폴더를 고르면 다음부터는 거기에 저장해요. 전에 만든 장면은 원래 폴더에 그대로 있어요.\n"
                          "회사나 학교 컴퓨터라면 관리하는 분에게 물어봐 주세요.")
        pick = box.addButton("다른 폴더 고르기", QMessageBox.AcceptRole)
        box.addButton("프로그램 끝내기", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is not pick:
            return None
        path = QFileDialog.getExistingDirectory(None, "저장할 폴더 고르기", str(Path.home()))
        return Path(path) if path else root  # 고르지 않고 닫으면 다시 묻는다

    home_dir = data_root(ask_folder)
    if home_dir is None:
        return 1
    os.chdir(home_dir / "기록")  # 그래픽 장치가 남기는 임시 기록이 엉뚱한 곳에 생기지 않게
    logging.basicConfig(filename=home_dir / "기록" / "프로그램기록.txt", level=logging.WARNING, encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(message)s")

    cache = Path(QStandardPaths.writableLocation(QStandardPaths.CacheLocation)) / "ai"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("FA_CACHE", str(cache))
    os.environ.setdefault("FA_PARTS", str(home_dir / "부품"))

    if "--check" in sys.argv:
        from core.selfcheck import run
        return run(*check, "--find" in sys.argv)

    from core.single import claim, show_window
    lock, other = claim(home_dir)  # 끝날 때까지 쥐고 있는다. 임시 폴더를 비우기 전에 확인한다
    if lock is None:
        if not show_window(other):
            from ui.common import dress
            dress(app)
            QMessageBox.information(None, "이미 켜져 있어요", "축구 전술 분석기가 이미 켜져 있어요. 작업 표시줄에서 열려 있는 창을 눌러 주세요.\n"
                                    "창이 보이지 않으면 잠시 기다렸다가 다시 켜 주세요.")
        return 0

    from core import finder
    from core.project import Library
    from core.version import DATE, VERSION
    from core.video_io import VideoError
    from ui import theme
    from ui.common import ASSETS, dress, save_trouble
    from ui.home import Home
    from ui.motion import crossfade
    from ui.picks import PicksPage
    from ui.scene import ScenePage

    finder.clean(home_dir / "임시")  # 지난번에 갑자기 꺼져 남은 저화질 영상 지우기

    def crash(kind, value, tb):
        logging.error("처리하지 못한 문제", exc_info=(kind, value, tb))
        while tb and tb.tb_next:
            tb = tb.tb_next
        where = kind, tb and (tb.tb_frame.f_code.co_filename, tb.tb_lineno)
        if where not in told and threading.current_thread() is threading.main_thread():  # 같은 문제는 한 번만 알린다
            told.add(where)
            QTimer.singleShot(0, lambda: tell_crash(value))

    told = set()
    logging.getLogger().setLevel(logging.INFO)
    logging.info("프로그램 시작, 버전 %s (%s)", VERSION, DATE)
    logging.getLogger().setLevel(logging.WARNING)

    def tell_crash(value):
        reason = save_trouble(value) + "\n" if isinstance(value, PermissionError) or getattr(value, "errno", 0) == errno.ENOSPC else ""
        QMessageBox.warning(getattr(app, "win", None), "예상하지 못한 문제가 생겼어요",
                            f"방금 한 일이 저장되지 않았을 수 있어요. {reason}같은 일이 되풀이되면 프로그램을 껐다 켜 주세요.\n\n"
                            f"자세한 기록: {home_dir / '기록' / '프로그램기록.txt'}")

    sys.excepthook = crash
    theme.start(home_dir / "화면모드.txt")
    dress(app)
    app.setWindowIcon(QIcon(str(ASSETS / "icon.png")))

    class Window(QStackedWidget):
        def __init__(self):
            super().__init__()
            self.setObjectName("root")
            self.setWindowTitle("축구 전술 분석기")
            library, fields_root = Library(home_dir / "장면"), home_dir / "경기장"
            self.home, self.page = Home(library, fields_root), ScenePage()
            self.picks = PicksPage(library, fields_root, home_dir / "임시")
            self.came_from = self.home
            for w in (self.home, self.page, self.picks):
                self.addWidget(w)
            self.home.opened.connect(self.open)
            self.home.wanted.connect(self.find)
            self.picks.opened.connect(self.open)
            self.picks.closed.connect(self.go_home)
            self.page.closed.connect(self.go_back)
            self.page.presenting_changed.connect(self.full_screen)
            QShortcut(QKeySequence(" "), self, lambda: self.currentWidget() is self.page and self.page.toggle_play())
            self.currentChanged.connect(lambda _: QTimer.singleShot(0, self._rest))
            avail = self.screen().availableGeometry()
            self.resize(min(1440, avail.width() - 40), min(880, avail.height() - 60))

        def _rest(self):
            """화면을 바꿀 때 첫 단추에 테두리가 생기지 않게 한다. 첫 화면은 바로 링크를 붙여 넣을 수 있게 둔다."""
            page = self.currentWidget()
            (page.link if page is self.home else page).setFocus()

        def turn(self, page):
            if page is not self.currentWidget():
                crossfade(self, lambda: self.setCurrentWidget(page))

        def open(self, scene):
            try:
                self.page.open_scene(scene)
            except VideoError as exc:
                QMessageBox.warning(self, "장면을 열 수 없어요", str(exc))
                return
            except OSError:
                logging.warning("장면을 열지 못함", exc_info=True)
                QMessageBox.warning(self, "장면을 열 수 없어요", "장면 폴더의 파일을 읽지 못했어요. 다른 프로그램이 쓰고 있으면 닫고 다시 열어 주세요.")
                return
            self.came_from = self.currentWidget()
            self.page.back.setText("추천 목록" if self.came_from is self.picks else "처음으로")
            self.turn(self.page)
            if scene.trouble:
                QMessageBox.warning(self, "기록을 확인해 주세요", scene.trouble)

        def find(self, source, title, ask=False):
            """ask: 이미 찾아 둔 목록이 있으면 그것을 열지, 다시 찾을지 묻는다."""
            try:
                fresh = ask and self.picks.known(source) and self.ask_again()
                if fresh is None:
                    return
                self.picks.begin(source, title, fresh)
            except OSError:
                return self.home.say("영상 파일을 찾을 수 없어요. 옮기거나 지웠다면 파일을 다시 골라 주세요.", True)
            self.turn(self.picks)

        def ask_again(self) -> bool | None:
            """True 다시 찾기, False 있던 목록 열기, None 취소"""
            box = QMessageBox(QMessageBox.Question, "전에 찾아 둔 영상이에요",
                              "이 영상에서 추천받은 장면 목록이 있어요.\n"
                              "다시 찾으면 추천 목록을 새로 만들어요. 확인한 선과 공격 방향, 이미 만든 작전판은 그대로예요.", parent=self)
            see = box.addButton("있던 목록 열기", QMessageBox.AcceptRole)
            new = box.addButton("다시 찾기", QMessageBox.ActionRole)
            box.addButton("취소", QMessageBox.RejectRole)
            box.setDefaultButton(see)
            box.exec()
            return {see: False, new: True}.get(box.clickedButton())

        def go_back(self):
            self.turn(self.picks) if self.came_from is self.picks else self.go_home()

        def full_screen(self, on):
            s = self.windowState()
            self.setWindowState(s | Qt.WindowFullScreen if on else s & ~Qt.WindowFullScreen)

        def go_home(self):
            self.home.refresh()
            self.turn(self.home)

        def closeEvent(self, e):
            if not self.home.may_leave() or not self.page.may_leave() or not self.picks.may_leave():
                e.ignore()
                return
            self.hide()
            self.home.stop_all()
            self.page.stop_all(final=True)
            self.picks.stop_all(final=True)
            e.accept()

    win = Window()
    win.show()
    app.win = win
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
