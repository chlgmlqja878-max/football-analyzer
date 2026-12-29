from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import av
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSizePolicy,
                               QVBoxLayout, QWidget)

from core import updater
from core.project import Library, Scene, parse_time, show_time
from core.version import DATE, VERSION
from core.video_io import cut, probe_seconds
from core.youtube_source import MAX_SECONDS, fetch_section, get_info, parse_video_id

from .common import Job, Switch, Text, icon, mode_button, restyle
from .logo import Mark
from .motion import SmoothBar

HELLO = "공격하고 수비한 장면을 10개쯤 골라 드려요.\n20분 영상이면 5분쯤 걸려요."
PIC = QSize(160, 90)


def first_picture(clip: Path) -> QPixmap:
    """영상의 첫 화면을 목록에 넣을 크기로"""
    out = QPixmap(PIC)
    out.fill(QColor("#0a1713"))
    try:
        with av.open(str(clip)) as f:
            img = next(f.decode(video=0)).to_ndarray(format="rgb24")
    except (OSError, StopIteration, av.FFmpegError):
        return out
    h, w = img.shape[:2]
    pic = QPixmap.fromImage(QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy())
    ratio = QGuiApplication.primaryScreen().devicePixelRatio()
    pic = pic.scaled(PIC * ratio, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    pic.setDevicePixelRatio(ratio)
    return pic


class SceneRow(QWidget):
    """저장된 장면 한 줄"""

    def __init__(self, s: Scene, state: str):
        super().__init__()
        self.setAttribute(Qt.WA_TransparentForMouseEvents)  # 누르기는 목록이 받는다
        h = QHBoxLayout(self)
        h.setContentsMargins(10, 10, 18, 10)
        h.setSpacing(16)
        self.pic = QLabel()
        self.pic.setFixedSize(PIC)
        words = QVBoxLayout(spacing=4)
        title = QLabel(s.title)
        title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        words.addStretch()
        words.addWidget(QLabel(f"{show_time(s.start)}부터 {show_time(s.end)}까지", objectName="h3"))  # 같은 영상의 장면끼리 구별되는 것을 먼저
        words.addWidget(title)
        words.addWidget(QLabel(f"{s.created}에 만듦", objectName="small"))
        words.addStretch()
        h.addWidget(self.pic)
        h.addLayout(words, 1)
        if state != "작전판 완성":  # 할 일이 남은 장면만 알려 준다
            h.addWidget(QLabel(state, objectName="warn"))


class ListsDialog(QDialog):
    """전에 찾아 둔 추천 목록을 열거나 지운다."""

    def __init__(self, lists, delete, parent=None):
        super().__init__(parent)
        self.setWindowTitle("지난 추천 목록")
        self.resize(560, 420)
        self.delete, self.chosen = delete, None
        v = QVBoxLayout(self)
        v.setContentsMargins(22, 20, 22, 18)
        v.setSpacing(12)
        self.list = QListWidget(verticalScrollMode=QListWidget.ScrollPerPixel, accessibleName="지난 추천 목록")
        for folder, d in lists:
            row = QWidget()
            row.setAttribute(Qt.WA_TransparentForMouseEvents)
            words = QVBoxLayout(row)
            words.setContentsMargins(14, 10, 14, 10)
            words.setSpacing(4)
            title = QLabel(d["title"], objectName="h3")
            title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            words.addWidget(title)
            words.addWidget(QLabel(f"장면 후보 {d['count']}개, {d['when']:%Y-%m-%d %H:%M}", objectName="small"))
            item = QListWidgetItem()
            item.setData(Qt.UserRole, (folder, d))
            item.setData(Qt.AccessibleTextRole, d["title"])
            item.setSizeHint(row.sizeHint() + QSize(0, 12))
            self.list.addItem(item)
            self.list.setItemWidget(item, row)
        v.addWidget(self.list, 1)
        self.open_btn, self.del_btn, close = QPushButton("열기", objectName="main"), QPushButton("지우기"), QPushButton("닫기")
        h = QHBoxLayout(spacing=8)
        h.addWidget(self.open_btn)
        h.addWidget(self.del_btn)
        h.addStretch()
        h.addWidget(close)
        v.addLayout(h)
        self.open_btn.clicked.connect(self.open)
        self.list.itemDoubleClicked.connect(self.open)
        self.del_btn.clicked.connect(self.drop)
        close.clicked.connect(self.reject)
        self.list.setCurrentRow(0)

    def open(self, *_):
        if self.list.currentItem():
            self.chosen = self.list.currentItem().data(Qt.UserRole)[1]
            self.accept()

    def drop(self):
        item = self.list.currentItem()
        if item:
            folder, d = item.data(Qt.UserRole)
            if self.delete(folder, d["title"], self):
                self.list.takeItem(self.list.row(item))
        for b in (self.open_btn, self.del_btn):
            b.setEnabled(self.list.count() > 0)


class Home(QWidget):
    opened = Signal(object)
    wanted = Signal(str, str, bool)  # 주요 장면을 찾을 (링크나 파일, 제목, 있던 목록이 있으면 물어볼지)

    def __init__(self, library: Library, fields_root: Path):
        super().__init__()
        self.library, self.fields_root, self.job = library, fields_root, None
        self.leaving: list[Job] = []  # 그만두었지만 아직 정리하는 중인 일
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._new_side())
        root.addWidget(self._saved_side(), 1)

        self.go.clicked.connect(self.from_link)
        self.link.returnPressed.connect(self.find_link)
        self.find.clicked.connect(self.find_link)
        self.find_file.clicked.connect(self.pick_whole_file)
        self.file.clicked.connect(self.pick_file)
        self.update_btn.clicked.connect(self.find_update)
        self.stop_btn.clicked.connect(self.stop)
        self.open_btn.clicked.connect(self.open_selected)
        self.list.itemDoubleClicked.connect(self.open_selected)
        self.del_btn.clicked.connect(self.delete_selected)
        self.list.currentItemChanged.connect(self._sync_buttons)
        self.pics: dict[str, QPixmap] = {}
        self.waiting: list = []
        self.pic_timer = QTimer(self, interval=1)
        self.pic_timer.timeout.connect(self._next_pic)
        self.refresh()

    def _new_side(self) -> QWidget:
        """왼쪽: 새 장면 시작하기"""
        side = QWidget(objectName="surface")
        side.setFixedWidth(436)
        v = QVBoxLayout(side)
        v.setContentsMargins(36, 30, 36, 20)
        v.setSpacing(10)
        name = QHBoxLayout(spacing=12)
        name.addWidget(Mark(46))
        name.addWidget(QLabel("축구 전술 분석기", objectName="h1"), 1)
        v.addLayout(name)
        v.addWidget(Text("경기 영상 속 선수들의 움직임을 작전판으로 봐요.", objectName="dim"))
        v.addSpacing(16)
        v.addWidget(QLabel("유튜브 링크", objectName="h3"))
        self.link = QLineEdit(placeholderText="링크를 붙여 넣으세요", minimumHeight=44, accessibleName="유튜브 링크")
        v.addWidget(self.link)
        self.rights = Switch("직접 올렸거나, 올린 사람에게 허락받은 영상이에요.")
        v.addWidget(self.rights)
        self.find = QPushButton("주요 장면 찾기", objectName="main", minimumHeight=48)
        self.find_file = QPushButton(" 내 PC의 영상 파일에서 찾기", icon=icon("file"), minimumHeight=44)
        v.addWidget(self.find)
        v.addWidget(self.find_file)
        self.bar = SmoothBar(visible=False)
        self.bar.setRange(0, 0)
        self.stop_btn = QPushButton("그만두기", visible=False)
        going = QHBoxLayout(spacing=12)
        going.addWidget(self.bar, 1)
        going.addWidget(self.stop_btn)
        v.addLayout(going)
        self.note = Text(HELLO, objectName="dim")
        v.addWidget(self.note)
        v.addSpacing(6)
        v.addWidget(QFrame(objectName="rule"))
        v.addSpacing(6)
        v.addWidget(QLabel("시간을 직접 정하기", objectName="h3"))
        self.start, self.end = QLineEdit("0:00"), QLineEdit("0:30")
        times = QHBoxLayout(spacing=8)
        for name, w in (("시작", self.start), ("끝", self.end)):
            w.setAccessibleName(f"{name} 시간")
            times.addWidget(QLabel(name))
            times.addWidget(w, 1)
        v.addLayout(times)
        row = QHBoxLayout(spacing=8)
        self.go, self.file = QPushButton("링크로 시작"), QPushButton("영상 파일로 시작")
        row.addWidget(self.go, 1)
        row.addWidget(self.file, 1)
        v.addLayout(row)
        v.addWidget(Text(f"분:초로 적어 주세요. 한 번에 {MAX_SECONDS // 60}분까지 돼요.\n10초에서 40초 사이가 가장 보기 좋아요.", objectName="dim"))
        v.addStretch()
        self.update_btn = QPushButton("유튜브 가져오기가 안 되나요?", objectName="text",
                                      toolTip="유튜브가 바뀌어 링크로 가져오기가 안 될 때, 새 부품이 있는지 확인해요.")
        last = QHBoxLayout()
        last.addWidget(self.update_btn)
        last.addStretch()
        last.addWidget(QLabel(f"버전 {VERSION} ({DATE})", objectName="small"))
        v.addLayout(last)
        return side

    def _saved_side(self) -> QWidget:
        """오른쪽: 저장된 장면"""
        side = QWidget()
        v = QVBoxLayout(side)
        v.setContentsMargins(32, 30, 26, 20)
        v.setSpacing(14)
        head = QHBoxLayout(spacing=8)
        head.addWidget(QLabel("저장된 장면", objectName="h2"))
        head.addStretch()
        self.mode_btn = mode_button(QPushButton())
        head.addWidget(self.mode_btn)
        self.lists_btn = QPushButton(" 지난 추천 목록", icon=icon("list"))
        self.lists_btn.clicked.connect(self.show_lists)
        self.del_btn, self.open_btn = QPushButton("삭제"), QPushButton("열기")
        for b in (self.lists_btn, self.del_btn, self.open_btn):
            head.addWidget(b)
        v.addLayout(head)
        self.list = QListWidget(verticalScrollMode=QListWidget.ScrollPerPixel, accessibleName="저장된 장면")
        self.empty = Text("아직 저장된 장면이 없어요.\n왼쪽에 유튜브 링크를 넣고 '주요 장면 찾기'를 눌러 시작해 보세요.",
                          objectName="dim", alignment=Qt.AlignLeft | Qt.AlignTop)
        v.addWidget(self.list, 1)
        v.addWidget(self.empty, 1)
        return side

    def _next_pic(self):
        """장면의 첫 화면을 하나씩 읽어 목록에 넣는다. 한꺼번에 읽으면 창이 늦게 뜬다."""
        if not self.waiting:
            return self.pic_timer.stop()
        scene, label = self.waiting.pop(0)
        key = str(scene.clip)
        if key not in self.pics:
            self.pics[key] = first_picture(scene.clip)
        label.setPixmap(self.pics[key])

    def refresh(self):
        self.waiting = []
        self.list.clear()
        for s in self.library.scenes():
            state = "작전판 완성" if s.result_file.exists() else "선 맞추기 전" if s.analysis.exists() else "분석 전"
            item = QListWidgetItem()
            item.setData(Qt.UserRole, s)
            item.setData(Qt.AccessibleTextRole, f"{s.title} {show_time(s.start)}부터 {show_time(s.end)}까지, {state}")
            row = SceneRow(s, state)
            item.setSizeHint(row.sizeHint() + QSize(0, 8))  # 줄 사이 여백
            self.list.addItem(item)
            self.list.setItemWidget(item, row)
            self.waiting.append((s, row.pic))
        self.list.setVisible(self.list.count() > 0)
        self.empty.setVisible(self.list.count() == 0)
        self.pic_timer.start()
        self.lists_btn.setVisible(bool(self.past_lists()))
        self._sync_buttons()
        if self.library.locked:
            self.say(f"다른 프로그램이 쓰고 있어 읽지 못한 장면이 {self.library.locked}개 있어요. 지워진 것은 아니에요. "
                     "그 프로그램을 닫고 다시 켜면 나와요.", True)

    def past_lists(self) -> list[tuple[Path, dict]]:
        """찾아 둔 추천 목록들 (폴더, 내용), 최근 것부터"""
        out = []
        for q in sorted(self.fields_root.glob("*/field.json"), key=lambda q: -q.stat().st_mtime):
            try:
                d = json.loads(q.read_text(encoding="utf-8"))
                out.append((q.parent, {"title": d["title"] or "제목 없음", "source": d["source"], "count": len(d["picks"]),
                                       "when": datetime.fromtimestamp(q.stat().st_mtime)}))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return out

    def show_lists(self):
        d = ListsDialog(self.past_lists(), self.delete_list, self)
        if d.exec() and d.chosen:
            self.wanted.emit(d.chosen["source"], d.chosen["title"], False)
        self.lists_btn.setVisible(bool(self.past_lists()))

    def delete_list(self, folder: Path, title: str, parent) -> bool:
        box = QMessageBox(QMessageBox.Warning, "추천 목록 지우기",
                          f"'{title}'의 추천 목록을 지울까요?\n이 영상에서 확인한 선과 공격 방향도 함께 지워지고 되돌릴 수 없어요.\n"
                          "이미 만든 작전판과 원래 영상은 그대로예요.", parent=parent)
        yes = box.addButton("지우기", QMessageBox.DestructiveRole)
        box.setDefaultButton(box.addButton("취소", QMessageBox.RejectRole))
        box.exec()
        if box.clickedButton() is not yes or folder.parent != self.fields_root:
            return False
        try:
            shutil.rmtree(folder)
            return True
        except OSError:
            QMessageBox.warning(parent, "지우지 못했어요", "다른 프로그램이 이 폴더를 쓰고 있어요. 닫고 다시 해 주세요.")
            return False

    def _sync_buttons(self, *_):
        on = self.list.currentItem() is not None
        self.open_btn.setEnabled(on)
        self.del_btn.setEnabled(on)

    def say(self, text: str, warn=False):
        self.note.setObjectName("warn" if warn else "dim")
        restyle(self.note)
        self.note.setText(text or HELLO)

    def _times(self) -> tuple[float, float]:
        a, b = parse_time(self.start.text()), parse_time(self.end.text())
        if b <= a:
            raise ValueError("끝 시간이 시작 시간보다 뒤여야 해요.")
        if b - a > MAX_SECONDS:
            raise ValueError(f"한 번에 {MAX_SECONDS // 60}분까지만 분석할 수 있어요.")
        if b - a < 3:
            raise ValueError("3초보다 긴 구간을 골라 주세요.")
        return a, b

    def from_link(self):
        if self.job:
            return
        try:
            a, b = self._times()
            parse_video_id(self.link.text())
        except Exception as exc:
            return self.say(str(exc), True)
        if not self.rights.isChecked():
            return self.say("직접 올렸거나 허락받은 영상인지 확인하고 표시해 주세요.", True)
        link = self.link.text().strip()

        def work(job):
            info = get_info(link, lambda: job.cancelled)
            end = min(b, info["duration"] or b)
            if a >= end - 1:
                raise ValueError(f"이 영상은 {show_time(info['duration'])}까지예요. 시간을 다시 골라 주세요.")
            return self._store(info["title"], link, a, end, lambda dest: fetch_section(link, a, end, dest, cancelled=lambda: job.cancelled))

        self._run(work, "유튜브에서 고른 구간을 가져오는 중이에요. 30초 구간이면 1분 안쪽으로 걸려요.")

    def find_link(self):
        if self.job:
            return
        try:
            parse_video_id(self.link.text())
        except Exception as exc:
            return self.say(str(exc), True)
        if not self.rights.isChecked():
            return self.say("직접 올렸거나 허락받은 영상인지 확인하고 표시해 주세요.", True)
        link = self.link.text().strip()
        link = link if "://" in link else "https://" + link

        def found(info):
            self._busy(False)
            self.say("")
            self.wanted.emit(link, info["title"] or "", True)

        self._run(lambda job: get_info(link, lambda: job.cancelled), "영상을 확인하는 중이에요.", found)

    def pick_whole_file(self):
        path = None if self.job else self.ask_file()
        if path:
            self.wanted.emit(str(path), path.stem, True)

    def ask_file(self) -> Path | None:
        path, _ = QFileDialog.getOpenFileName(self, "영상 파일 고르기", str(Path.home()),
                                              "영상 (*.mp4 *.mov *.mkv *.avi *.m4v *.webm *.mts)")
        return Path(path) if path else None

    def pick_file(self):
        if self.job:
            return
        path = self.ask_file()
        if path:
            self.from_file(path)

    def from_file(self, path: Path):
        try:
            a, b = self._times()
        except ValueError as exc:
            return self.say(str(exc), True)

        def work(job):
            total = probe_seconds(path)
            end = min(b, total or b)
            if a >= end - 1:
                raise ValueError(f"이 영상은 {show_time(total)}까지예요. 시간을 다시 골라 주세요.")
            return self._store(path.stem, str(path), a, end, lambda dest: cut(path, a, end, dest, lambda: job.cancelled))

        self._run(work, "고른 구간을 준비하는 중이에요.")

    def _store(self, title, source, a, b, make) -> Scene:
        folder = self.library.new_folder()
        try:
            make(folder / "clip.mp4")
            scene = Scene(folder, title or "제목 없음", source, a, b, f"{datetime.now():%Y-%m-%d %H:%M}")
            scene.save()
            return scene
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def find_update(self):
        if not self.job:
            self._run(lambda job: updater.check(), "새 버전이 있는지 확인하는 중이에요.", self._found_update)

    def _found_update(self, found):
        self._busy(False)
        if found is None:
            return self.say(f"이미 최신이에요 (버전 {updater.current()}). 그래도 안 되면 영상 파일로 시작해 주세요.")
        self.say("")
        if self.ask_update(found):
            self._run(lambda job: updater.install(found), "새 부품을 받는 중이에요.", self._updated)

    def ask_update(self, found) -> bool:
        box = QMessageBox(QMessageBox.Question, "가져오기 부품 업데이트",
                          f"새 버전 {found['version']}이 있어요 (지금 {updater.current()}).\n"
                          f"공식 저장소(pypi.org)에서 약 {max(1, round(found['size'] / 1e6))}MB를 받을까요?", parent=self)
        yes = box.addButton("받기", QMessageBox.AcceptRole)
        box.addButton("취소", QMessageBox.RejectRole)
        box.exec()
        return box.clickedButton() is yes

    def _updated(self, version):
        self._busy(False)
        self.say(f"버전 {version}을 받았어요. 프로그램을 껐다 켜면 새 버전을 써요.")

    def _run(self, work, text, done=None):
        self._busy(True)
        self.say(text)
        job = self.job = Job(work, self)
        done = done or self._made
        # 그만둔 일의 결과는 무시한다
        job.done.connect(lambda out: self.job is job and done(out))
        job.failed.connect(lambda m: self.job is job and (self._busy(False), self.say(m, True)))
        job.start()

    def stop(self):
        """하던 일을 그만둔다. 뒷정리는 뒤에서 마저 하고, 화면은 바로 쓸 수 있게 한다."""
        job, self.job = self.job, None
        if job:
            job.cancel()
            self.leaving = [j for j in self.leaving if not j.isFinished()] + [job]
            self._busy(False)
            self.say("그만두었어요.")

    def may_leave(self) -> bool:
        if not self.job:
            return True
        box = QMessageBox(QMessageBox.Question, "아직 하는 중", "지금 닫으면 하던 일을 그만두고, 받던 것은 지워요.", parent=self)
        stay = box.addButton("계속하기", QMessageBox.RejectRole)
        go = box.addButton("그만두고 닫기", QMessageBox.DestructiveRole)
        box.setDefaultButton(stay)
        box.exec()
        return box.clickedButton() is go

    def stop_all(self):
        """프로그램을 닫기 전에, 받던 파일까지 지워지도록 기다린다."""
        self.stop()
        for j in self.leaving:
            j.wait()

    def _made(self, scene):
        self._busy(False)
        self.say("")
        self.refresh()
        self.opened.emit(scene)

    def _busy(self, on: bool):
        for w in (self.find, self.find_file, self.lists_btn, self.go, self.file, self.link, self.start, self.end, self.update_btn):
            w.setEnabled(not on)
        self.bar.setVisible(on)
        self.stop_btn.setVisible(on)
        if not on and self.job:
            self.job.wait()
            self.job = None

    def open_selected(self, *_):
        if self.list.currentItem() and not self.job:
            self.opened.emit(self.list.currentItem().data(Qt.UserRole))

    def delete_selected(self):
        s = self.list.currentItem().data(Qt.UserRole)
        box = QMessageBox(QMessageBox.Warning, "장면 삭제",
                          f"'{s.title}' 장면을 지울까요?\n가져온 구간 영상과 분석 결과가 모두 지워지고 되돌릴 수 없어요.\n"
                          "(원래 영상 파일이나 유튜브 영상은 그대로예요.)", parent=self)
        yes = box.addButton("삭제", QMessageBox.DestructiveRole)
        box.setDefaultButton(box.addButton("취소", QMessageBox.RejectRole))  # Enter를 잘못 눌러도 지워지지 않게
        box.exec()
        if box.clickedButton() is yes:
            try:
                self.library.delete(s.folder)
            except OSError:
                self.say("다른 프로그램이 이 장면을 쓰고 있어 지우지 못했어요.", True)
            self.refresh()
