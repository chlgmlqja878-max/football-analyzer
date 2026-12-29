"""주요 장면 추천 화면: 찾는 중 → 선 확인(세 곳) → 공격 방향 → 추천 목록과 차례로 분석"""
from __future__ import annotations

import logging
import time
from copy import deepcopy
from dataclasses import replace

import av
import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QSizePolicy, QStackedWidget, QStyledItemDelegate, QVBoxLayout, QWidget)

from core import field as fields
from core import finder
from core.field import Field
from core.highlights import choose, meaning
from core.pitch import DOUBT_LIMIT, position_doubt, solve_views
from core.project import Library, parse_time, show_time
from core.youtube_source import MAX_SECONDS

from .common import TITLE, Job, Switch, Text, add_point, icon, mode_button, save_trouble, steps
from .motion import Glide, SmoothBar, crossfade
from .panels import Slot
from .theme import C
from .views import BoardView, VideoView

KIND_ICONS = {"attack": "arrow", "defend": "shield", "play": "links", "turn": "swap"}
GROUPS = {"attack": "우리 팀 공격", "defend": "우리 팀 수비", "play": "패스로 풀어 간 전개", "turn": "공격과 수비가 바뀌는 순간"}  # 나눠 볼 때의 차례
NEAR, OKAY = 6.0, 14.0  # 선이 어긋난 정도(픽셀)


def enough(marks) -> bool:
    return len(marks) >= 6 and len({m["on"] for m in marks}) >= 2


class PicksPage(QWidget):
    closed = Signal()
    opened = Signal(object)  # 완성된 장면 열기

    def __init__(self, library: Library, fields_root, temp_root):
        super().__init__()
        self.library, self.root, self.temp = library, fields_root, temp_root
        self.view_note = fields_root.parent / "목록보기.txt"  # 마지막에 고른 보기를 다음에도 쓴다
        self.field: Field | None = None
        self.job: Job | None = None  # 화면이 기다리는 일
        self.leaving: list[Job] = []
        self.hunt: Job | None = None  # 목록을 보는 동안 뒤에서 전개 장면을 찾는 일
        self.hunted: dict = {}  # 전개를 찾느라 이미 본 구간. 분석하느라 멈췄다가 이어서 한다
        self.all_shown = False
        self.at, self.fixing, self.dirty, self.error = 0, False, False, None
        self.touched = False  # 고치기 시작한 뒤 점을 하나라도 바꿨는지
        self.rows: list[Row] = []
        self.heads: list[Head] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 12, 20, 16)
        root.setSpacing(10)
        top = QHBoxLayout()
        self.back, self.title = QPushButton("처음으로", objectName="quiet", icon=icon("back")), QLabel("", objectName="h3")
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        top.addWidget(self.back)
        top.addSpacing(6)
        top.addWidget(self.title, 1)
        self.again, self.side_btn = QPushButton("선 다시 확인"), QPushButton("공격 방향 바꾸기")
        self.mode_btn = mode_button(QPushButton(objectName="quiet"))
        top.addWidget(self.mode_btn)
        top.addWidget(self.again)
        top.addWidget(self.side_btn)
        root.addLayout(top)
        self.pages = QStackedWidget(objectName="tabs")
        root.addWidget(self.pages, 1)
        for page in (self._search_page(), self._lines_page(), self._side_page(), self._list_page()):
            self.pages.addWidget(page)
        self.timer = QTimer(self, interval=200, singleShot=True)
        self.timer.timeout.connect(self._solve_one)
        self.back.clicked.connect(self.leave)
        self.again.clicked.connect(lambda: self.show_lines(0))
        self.side_btn.clicked.connect(self.show_side)

    # 화면 만들기 -----------------------------------------------------------
    def _search_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.addStretch()
        card = QFrame(objectName="card", maximumWidth=760)
        c = QVBoxLayout(card)
        c.setContentsMargins(30, 26, 30, 26)
        c.setSpacing(14)
        c.addWidget(QLabel("주요 장면을 찾고 있어요", objectName="h2"))
        self.step = Text()
        self.bar = SmoothBar()
        self.bar.setRange(0, 1000)
        self.stop_btn = QPushButton("그만두기")
        self.stop_btn.clicked.connect(self.leave)
        c.addWidget(self.step)
        c.addWidget(self.bar)
        c.addWidget(Text("영상 전체를 저화질로 잠깐 살펴보고, 끝나면 바로 지워요. 카메라가 공을 따라 움직인 방향을 보고 장면을 골라요.",
                         objectName="dim"))
        row = QHBoxLayout()
        row.addWidget(self.stop_btn)
        row.addStretch()
        c.addLayout(row)
        h = QHBoxLayout()
        h.addStretch()
        h.addWidget(card, 1)
        h.addStretch()
        v.addLayout(h)
        v.addStretch()
        return page

    def _lines_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        self.video, self.board = VideoView(), BoardView()
        self.video.marking = self.board.marking = self.video.show_lines = True
        self.video.size_px = fields.SIZE
        both = QHBoxLayout(spacing=20)
        both.addWidget(self.video, 1)
        side = QFrame(objectName="card")
        side.setFixedWidth(372)
        both.addWidget(side)
        v.addLayout(both, 1)
        c = QVBoxLayout(side)
        c.setContentsMargins(22, 20, 22, 14)
        c.setSpacing(12)
        self.ask, self.tip, self.fit = Text(objectName="h2"), Text(), Text()
        self.board_slot = Slot(None)
        self.board_slot.hold(self.board, 110 / 72)
        self.yes = QPushButton("맞아요", objectName="main", minimumHeight=48)
        self.fix = QPushButton("고칠게요", minimumHeight=44)
        self.undo, self.clear = QPushButton("마지막 점 지우기"), QPushButton("점 모두 지우기")
        self.skip = QPushButton("선이 안 보여요 (건너뛰기)", objectName="text")
        for w in (self.ask, self.tip, self.board_slot, self.fit, self.yes, self.fix):
            c.addWidget(w)
        row = QHBoxLayout(spacing=8)
        row.addWidget(self.undo, 1)
        row.addWidget(self.clear, 1)
        c.addLayout(row)
        c.addStretch()
        c.addWidget(self.skip, 0, Qt.AlignLeft)
        self.yes.clicked.connect(self.confirm)
        self.fix.clicked.connect(lambda: self.set_fixing(True))
        self.undo.clicked.connect(lambda: self._change(lambda m: m.pop() if m else None))
        self.clear.clicked.connect(lambda: self._change(lambda m: m.clear()))
        self.skip.clicked.connect(self.skip_spot)
        self.board.line_chosen.connect(self.choose_line)
        self.video.marked.connect(self.add_mark)
        self.video.unmarked.connect(self.remove_mark)
        return page

    def _side_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setSpacing(16)
        v.addStretch()
        row = QHBoxLayout(spacing=24)
        self.sides = {}
        for side, name in (("left", "화면 왼쪽 골대로 공격"), ("right", "화면 오른쪽 골대로 공격")):
            box = QVBoxLayout(spacing=8)
            pic = QLabel()
            b = QPushButton(name, minimumHeight=54, minimumWidth=340)
            b.clicked.connect(lambda _=False, s=side: self.choose_side(s))
            box.addWidget(pic)
            box.addWidget(b)
            row.addLayout(box)
            self.sides[side] = (pic, b)
        half = QHBoxLayout(spacing=8)
        self.swapped = Switch("전반과 후반이 함께 있어 중간에 방향이 바뀌어요. 바뀐 시간")
        self.swap_at = QLineEdit(placeholderText="예: 45:00", maximumWidth=110, enabled=False)
        self.swapped.toggled.connect(self.swap_at.setEnabled)
        half.addWidget(self.swapped)
        half.addWidget(self.swap_at)
        half.addStretch()
        self.side_note = Text("영상이 시작할 때를 기준으로 골라 주세요.", objectName="dim")
        inner = QVBoxLayout(spacing=16)
        inner.addWidget(QLabel("우리 팀은 어느 쪽 골대로 공격하나요?", objectName="h2"))
        inner.addWidget(self.side_note)
        inner.addLayout(row)
        inner.addLayout(half)
        across = QHBoxLayout()
        across.addStretch()
        across.addLayout(inner)
        across.addStretch()
        v.addLayout(across)
        v.addStretch()
        return page

    def _list_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        self.head = Text()
        top = QHBoxLayout(spacing=8)
        top.addWidget(self.head, 1)
        self.by_kind, self.by_time = QPushButton("공격과 수비로 나눠 보기", checkable=True), QPushButton("시간 순서로 보기", checkable=True)
        self.views = QButtonGroup(self)
        for b in (self.by_kind, self.by_time):
            self.views.addButton(b)
            top.addWidget(b, 0, Qt.AlignBottom)
        v.addLayout(top)
        self.list = QListWidget(selectionMode=QListWidget.NoSelection, verticalScrollMode=QListWidget.ScrollPerPixel)
        self.list.setItemDelegate(Cards(self.list))
        v.addWidget(self.list, 1)
        self.note, self.hunt_note = Text(), Text(objectName="dim", visible=False)
        v.addWidget(self.hunt_note)
        v.addWidget(self.note)
        row = QHBoxLayout(spacing=8)
        self.go, self.halt = QPushButton("고른 장면 분석하기", objectName="main"), QPushButton("분석 그만두기", visible=False)
        self.more = QPushButton("후보 더 보기")
        row.addWidget(self.go)
        row.addWidget(self.halt)
        row.addStretch()
        row.addWidget(self.more)
        v.addLayout(row)
        self.go.clicked.connect(self.start_builds)
        self.halt.clicked.connect(self.stop_builds)
        self.more.clicked.connect(lambda: self.fill(all_of_them=True))
        try:
            timed = self.view_note.read_text(encoding="utf-8").strip() == "시간"
        except (OSError, UnicodeDecodeError):
            timed = False
        (self.by_time if timed else self.by_kind).setChecked(True)
        self.by_time.toggled.connect(self._change_view)
        return page

    # 시작 -----------------------------------------------------------------
    def begin(self, source: str, title: str, fresh=False):
        """살펴본 적이 있는 영상이면 바로 이어서, 아니면(또는 fresh면) 처음부터 찾는다."""
        folder = self.root / finder.field_key(source)
        old = Field.load(folder)
        self.title.setText(title or "제목 없음")
        if old and not fresh:
            return self.resume(old)
        self._go(0)
        began = time.time()

        def work(job):
            def tell(p, text):
                left = (time.time() - began) * (1 - p) / p if p > 0.12 else 0
                job.progress.emit(p, f"{text}   {int(p * 100)}%" + (f"   {max(1, round(left / 60))}분쯤 남았어요" if left > 45 else ""))

            return finder.search(source, title, folder, self.temp, tell, lambda: job.cancelled, old)

        self.bar.setValue(0)
        self.step.setText("영상을 준비하는 중")
        self._launch(work, self.resume, self._search_failed)

    def known(self, source: str) -> bool:
        """이 영상에서 찾아 둔 추천 목록이 있는지"""
        return Field.load(self.root / finder.field_key(source)) is not None

    def _search_failed(self, m):
        self.step.setText(f"<span style='color:{C.WARN}'>{m}</span>")
        self.stop_btn.setText("처음으로")

    def resume(self, f: Field):
        self.field = f
        self.title.setText(f.title or "제목 없음")
        if f.spots and not f.ready:
            self.show_lines(0)
        elif not f.attack:
            self.show_side()
        else:
            self.show_list()

    def hideEvent(self, e):
        super().hideEvent(e)
        if not e.spontaneous():  # 작전판을 보는 동안에는 재생이 끊기지 않게 쉰다. 창을 작게 내린 것은 상관없다
            self._stop_hunt()

    def showEvent(self, e):
        super().showEvent(e)
        if not e.spontaneous():
            self._start_hunt()

    def _go(self, page):
        if page != 3:  # 선이나 공격 방향을 고치는 동안 목록을 바꾸지 않는다
            self._stop_hunt()
        if page != self.pages.currentIndex():
            crossfade(self.pages, lambda: self.pages.setCurrentIndex(page))
        self.setFocus()
        self.stop_btn.setText("그만두기")
        self.again.setVisible(page == 3 and bool(self.field and self.field.spots))
        self.side_btn.setVisible(page == 3)

    def _launch(self, work, done, failed):
        job = self.job = Job(work, self)
        job.done.connect(lambda out: self.job is job and (self._drop(), done(out)))
        job.failed.connect(lambda m: self.job is job and (self._drop(), failed(m)))
        job.progress.connect(lambda p, t: self.job is job and (self.bar.setValue(int(p * 1000)), self.step.setText(t)))
        job.start()

    def _drop(self):
        self.job.wait()
        self.job = None

    def _cancel(self):
        self.leaving = [j for j in self.leaving if not j.isFinished()]
        if self.job:
            self.job.cancel()
            self.leaving.append(self.job)
            self.job = None

    def _save(self, f: Field):
        """확인한 선과 공격 방향을 기억한다. 저장하지 못해도 지금 하던 일은 이어서 할 수 있다."""
        try:
            f.save()
        except OSError as exc:
            logging.warning("경기장 기억을 저장하지 못함", exc_info=True)
            QMessageBox.warning(self, "저장하지 못했어요", "확인한 선과 공격 방향을 기억해 두지 못했어요. "
                                "지금은 이어서 쓸 수 있지만, 다음에 이 영상을 열면 다시 확인해야 해요.\n" + save_trouble(exc))

    # 세 곳 선 확인 ----------------------------------------------------------
    @property
    def spot(self):
        return self.field.spots[self.at]

    def show_lines(self, at):
        self.at, self.dirty = at, False
        self._go(1)
        s = self.spot
        img = finder.read_image(self.field.image(s.place))
        if img is None:
            return self.skip_spot()
        p = self.field.pitch
        self.board_slot.hold(self.board, (p.length + 6) / (p.width + 6))
        self.video.set_frame(av.VideoFrame.from_ndarray(img, format="bgr24"))
        self.video.line = self.board.line = None
        self.set_fixing(not s.marks)
        self._sync_lines()
        if s.marks and s.cam is None:
            self.timer.start()

    def set_fixing(self, on):
        self.fixing, self.video.checking, self.touched = on, not on, False
        self.board.setVisible(on)
        self.board_slot.setVisible(on)
        self.fix.setVisible(not on)
        self.undo.setVisible(on)
        self.clear.setVisible(on)
        self._sync_lines()

    def choose_line(self, name):
        self.video.line = self.board.line = name
        self._sync_lines()

    def add_mark(self, x, y):
        if not self.fixing:
            return
        if not self.video.line:
            self.fit.setText("먼저 작전판에서 맞출 선을 눌러 주세요.")
            return
        self._change(lambda m: add_point(m, x, y, self.video.line))

    def remove_mark(self, x, y):
        def drop(m):
            far = [np.hypot(q["image"][0] - x, q["image"][1] - y) for q in m]
            if far and min(far) < 40:
                m.pop(int(np.argmin(far)))

        if self.fixing:
            self._change(drop)

    def _change(self, how):
        how(self.spot.marks)
        self.spot.ok, self.dirty, self.touched = False, True, True
        self.timer.start()
        self._sync_lines()

    def _solve_one(self):
        """찍은 점으로 이 화면의 카메라를 구해 선을 다시 그린다."""
        if self.pages.currentIndex() != 1 or not self.field or not self.spot.marks:
            return
        if self.job:
            return self.timer.start()
        s, f, marks = self.spot, self.field, deepcopy(self.spot.marks)
        if not enough(marks):
            s.cam = None
            return self._sync_lines()
        pitch = f.pitch
        others = [q for q in f.spots if q is not s and q.cam is not None and enough(q.marks)]
        cams, views = [q.cam for q in others], [deepcopy(q.marks) for q in others]
        warm = s.cam

        def work(job):
            out = solve_views([marks], pitch, fields.SIZE, start=([warm], pitch)) if warm else None
            if out is None or out[2] > 10:
                out = solve_views([marks], pitch, fields.SIZE)
            if views:  # 카메라 자리와 경기장 크기는 다른 곳과 같아야 한다
                both = solve_views([marks, *views], pitch, fields.SIZE, fit_size=True, start=([out[0][0], *cams], pitch))
                return both[0][0], both[1]
            return out[0][0], pitch

        def done(out):
            if s.marks == marks:
                s.cam, self.dirty = out[0], False
                if views:
                    f.length, f.width = float(out[1].length), float(out[1].width)
            else:
                self.timer.start()
            if self.pages.currentIndex() == 1 and s is self.spot:
                self._sync_lines()

        def failed(_):
            s.cam, self.dirty = None, False
            self._sync_lines("이 점들로는 위치를 계산하지 못했어요. 다른 선도 찍어 주세요.")

        self._launch(work, done, failed)

    def _miss(self, s) -> float:
        """찍은 점과 그려진 선 사이의 거리(픽셀, 가운데값)"""
        return fields.miss(s.cam, self.field.pitch, s.marks) if s.cam and s.marks else 99.0

    def _sync_lines(self, text=""):
        if not self.field or not self.field.spots:
            return
        s, n = self.spot, len(self.field.spots)
        name = fields.PLACES[s.place]
        self.video.marks, self.video.cam, self.video.pitch = s.marks, s.cam, self.field.pitch
        self.board.pitch, self.board.used = self.field.pitch, {m["on"] for m in s.marks}
        self.ask.setText(f"{name} ({self.at + 1}/{n})<br>" + ("선을 직접 맞춰 주세요" if self.fixing else "노란 선이 흰 선과 겹치나요?"))
        line = self.video.line
        if not self.fixing:
            tip = f"<span style='color:{C.DIM}'>겹치면 '맞아요', 어긋나면 '고칠게요'를 눌러 주세요. {'센터서클과 중앙선' if s.place == 'center' else '골대 앞 네모와 골라인'}을 특히 봐 주세요.</span>"
        else:
            tip = steps(line, s.marks, "아래 작전판", "왼쪽 화면")
        self.tip.setText(tip)
        given = self.fixing and not self.touched and bool(s.marks)  # 고치러 막 들어와 아직 아무것도 바꾸지 않았다
        self.yes.setText("이대로 쓸게요" if given else "다 맞췄어요" if self.fixing else "맞아요")
        ok = False
        if not text and enough(s.marks) and (self.dirty or s.cam is None):
            text = "맞춰 보는 중이에요."
        elif not text and enough(s.marks):
            miss = self._miss(s)
            alone = not any(q is not s and q.cam is not None and enough(q.marks) for q in self.field.spots)
            if alone and position_doubt(s.cam, self.field.pitch, s.marks) >= DOUBT_LIMIT:
                text, color = "선이 하나 더 필요해요. 센터서클, 골라인, 네모 선처럼 다른 선도 맞춰 주세요", C.WARN
            elif miss < NEAR:
                text, color, ok = "찍은 점과 선이 잘 맞아요. 다른 선도 흰 선과 겹치는지 봐 주세요", C.GOOD, True
            elif miss < OKAY:
                text, color, ok = "조금 어긋나요. 점 위치를 확인해 주세요", C.WARN, True
            else:
                text, color = "많이 어긋나요. 다른 선을 고르지 않았는지 확인해 주세요", C.BAD
            if not self.fixing:  # 판단은 사용자가 한다. 프로그램이 보기에도 어긋날 때만 알린다
                text = "" if ok and color == C.GOOD else "프로그램이 보기에는 조금 어긋나 있어요. 자세히 봐 주세요" if ok else "선이 어긋나 있어요. '고칠게요'를 눌러 맞춰 주세요"
            text = text and f"<span style='color:{color}'>● {text}</span>"
            if given and color == C.GOOD:  # 틀려서 고치러 들어온 사람에게 잘 맞는다고 하지 않는다
                text = ("작은 점은 프로그램이 짐작해서 찍은 것이에요. 어긋난 선만 다시 찍으면 그 선의 점은 새것으로 바뀌어요."
                        if any(m.get("auto") for m in s.marks) else "작은 점은 전에 찍어 둔 것이에요. 틀린 점은 오른쪽 클릭으로 지우고 다시 찍어 주세요.")
        elif not text:
            left = 6 - len(s.marks)
            text = ("선을 골라 점을 찍어 주세요." if self.dirty else "여기는 자동으로 맞추지 못했어요. 직접 찍어 주세요.") if not s.marks else (
                f"점 {len(s.marks)}개를 찍었어요. " + (f"{left}개 더 찍어 주세요." if left > 0 else "다른 선도 하나 더 골라 찍어 주세요."))
        self.fit.setText(text)
        self.yes.setEnabled(ok)
        self.undo.setEnabled(bool(s.marks))
        self.clear.setEnabled(bool(s.marks))
        self.video.update()
        self.board.update()

    def confirm(self):
        if self.job or not self.yes.isEnabled():
            return
        self.spot.ok = True
        self._next()

    def skip_spot(self):
        self.spot.ok = False
        self._next()

    def _next(self):
        if self.at + 1 < len(self.field.spots):
            return self.show_lines(self.at + 1)
        f = self.field
        if not any(s.ok for s in f.spots):
            f.ready = False
            self._save(f)
            return self._after_lines("선을 맞춘 곳이 없어, 분석한 장면마다 선을 직접 맞춰야 해요.")
        self._cancel()
        self.yes.setEnabled(False)
        self.fit.setText("맞춘 곳을 함께 계산하는 중이에요.")
        copy = replace(f, spots=deepcopy(f.spots))

        def done(_):
            worst = max((s for s in copy.spots if s.ok), key=lambda s: fields.miss(s.cam, copy.pitch, s.marks))
            miss = fields.miss(worst.cam, copy.pitch, worst.marks)
            if miss > OKAY:
                self.show_lines([s.place for s in copy.spots].index(worst.place))
                self.set_fixing(True)
                self._sync_lines(f"<span style='color:{C.BAD}'>● 다른 곳과 서로 맞지 않아요. 선 이름을 잘못 고르지 않았는지 확인해 주세요.</span>")
                return
            self.field = copy
            copy.ready = True
            self._save(copy)
            self._after_lines("" if sum(s.ok for s in copy.spots) == len(fields.PLACES)
                              else "확인하지 않은 쪽 골대 근처는 위치가 덜 정확할 수 있어요.")

        self._launch(lambda job: copy.solve(), done, lambda m: self._sync_lines("함께 계산하지 못했어요. 점을 다시 확인해 주세요."))

    def _after_lines(self, warning):
        self.warning = warning
        self.show_list() if self.field.attack else self.show_side()

    # 공격 방향 -------------------------------------------------------------
    def show_side(self):
        f = self.field
        self._go(2)
        for side, (pic, b) in self.sides.items():
            img = QPixmap(str(f.image(side)))
            if img.isNull():
                p = next((n for n, q in enumerate(f.picks) if q.kind == side), None)
                img = QPixmap() if p is None else QPixmap(str(f.image(f"pick_{p}")))
            pic.setPixmap(QPixmap() if img.isNull() else img.scaled(400, 225, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            now = f.attack == side  # 다시 고르러 왔을 때만 있다. 색이 아니라 글로 알린다
            b.setText(f"화면 {'왼쪽' if side == 'left' else '오른쪽'} 골대로 공격" + (" (지금 고른 방향)" if now else ""))
            b.setIcon(icon("check" if now else "back" if side == "left" else "forward"))
        self.swapped.setChecked(bool(f.switch))
        self.swap_at.setText(show_time(f.switch) if f.switch else "")

    def choose_side(self, side):
        f, at = self.field, 0.0
        if self.swapped.isChecked():
            try:
                at = parse_time(self.swap_at.text())
                if not 0 < at < f.seconds:
                    raise ValueError(f"이 영상은 {show_time(f.seconds)}까지예요. 바뀐 시간을 다시 적어 주세요.")
            except ValueError as exc:
                self.side_note.setText(f"<span style='color:{C.WARN}'>{exc}</span>")
                return
        f.attack, f.switch = side, at
        self._save(f)
        self.show_list()

    # 추천 목록 -------------------------------------------------------------
    warning = ""

    def show_list(self):
        self._go(3)
        self.fill()
        self._start_hunt()

    def _start_hunt(self):
        """패스로 풀어 간 전개를 뒤에서 찾는다. AI를 함께 쓰는 분석이 먼저이고, 분석이 끝나면 이어서 찾는다."""
        f = self.field
        if f is None or f.played or self.hunt or self.job or self.pages.currentIndex() != 3 or not self.isVisible():
            return
        seen = self.hunted.setdefault(str(f.folder), {})

        def done(out):
            f.picks, pics = out
            f.played = True
            self._save(f)
            try:
                for name, img in pics.items():
                    finder.write_image(f.image(name), img, 85)
            except OSError:  # 그림이 없어도 목록은 쓸 수 있다
                logging.warning("전개 장면의 그림을 저장하지 못함", exc_info=True)
            self.hunted.pop(str(f.folder), None)
            self.fill(self.all_shown)
            n = sum(p.kind == "play" for p in f.picks)
            self._say_hunt(f"패스로 풀어 간 장면을 {n}개 찾았어요. 공이 가려지는 때가 많아 패스 수는 어림이에요." if n else
                           "같은 팀이 패스를 여러 번 이어 간 전개 장면은 찾지 못했어요.")

        def failed(m):
            logging.warning("전개 장면을 찾지 못함: %s", m)
            self._say_hunt("전개 장면은 찾지 못했어요. 이 목록을 다시 열면 한 번 더 찾아볼게요.")

        job = self.hunt = Job(lambda job: finder.find_plays(f, self.temp, seen, lambda p: job.progress.emit(p, ""), lambda: job.cancelled), self)
        job.done.connect(lambda out: self.hunt is job and (self._end_hunt(), done(out)))
        job.failed.connect(lambda m: self.hunt is job and (self._end_hunt(), failed(m)))
        job.progress.connect(lambda p, _: self.hunt is job and self._say_hunt(
            f"패스로 풀어 간 전개 장면도 찾고 있어요 {int(p * 100)}%. 기다리지 않고 다른 장면을 골라 분석해도 돼요."))
        job.start()

    def _end_hunt(self):
        self.hunt.wait()
        self.hunt = None

    def _stop_hunt(self):
        if self.hunt:
            self.hunt.cancel()
            self.leaving.append(self.hunt)
            self.hunt = None
        self._say_hunt("")

    def _say_hunt(self, text):
        self.hunt_note.setText(text)
        self.hunt_note.setVisible(bool(text))

    def fill(self, all_of_them=False):
        f, self.all_shown = self.field, all_of_them
        kept = {r.number: r for r in self.rows}
        old = {n: (r.box.isChecked(), r.start.text(), r.end.text(), r.scene, r.state.text()) for n, r in kept.items()}
        # 전개는 다른 장면과 겹쳐도 늘 보여준다. 뒤늦게 더해져도 보던 장면이 밀려나지 않는다
        plays, others = [p for p in f.picks if p.kind == "play"], [p for p in f.picks if p.kind != "play"]
        best, every = choose(others, 10), choose(others, len(others))
        show = (every if all_of_them else best) + plays
        self.list.clear()
        self.rows, self.heads = [], []
        for p in sorted(show, key=lambda q: q.start):
            row = Row(f, f.picks.index(p), p)
            if row.number in old:
                on, a, b, scene, state = old[row.number]
                row.box.setChecked(on)
                row.tint.put(float(on))
                row.start.setText(a)
                row.end.setText(b)
                row.put(state, scene)
            row.box.toggled.connect(self._sync_list)
            row.open.clicked.connect(lambda _=False, r=row: self.opened.emit(r.scene))
            row.item = self._put(row, 12)
            self.rows.append(row)
        for kind in GROUPS:
            n = sum(r.kind == kind for r in self.rows)
            if n:
                head = Head(kind, n)
                head.item = self._put(head, 12)
                head.item.setData(Qt.UserRole, "제목")
                self.heads.append(head)
        self._arrange()
        extra = len(every) - len(best)
        self.more.setVisible(not all_of_them and extra > 0)
        self.more.setText(f"후보 {extra}개 더 보기")
        self._say_head()
        self.say(self.warning, True)
        self._sync_list()

    def _put(self, w, gap=0) -> Place:
        item = Place()
        item.setSizeHint(w.sizeHint() + QSize(0, gap))  # 줄 사이 여백
        self.list.addItem(item)
        self.list.setItemWidget(item, w)
        return item

    def _arrange(self):
        """줄을 새로 만들지 않고 자리만 옮긴다. 그래서 분석하는 도중에도 보기를 바꿀 수 있다."""
        timed, place = self.by_time.isChecked(), list(GROUPS).index
        for r in self.rows:
            r.item.key = (0 if timed else place(r.kind), 1, r.pick.start)
        for h in self.heads:
            h.item.key = (place(h.kind), 0, 0.0)
            h.item.setHidden(timed)
        self.list.sortItems()
        self.rows.sort(key=lambda r: r.item.key)
        for b in (self.by_kind, self.by_time):
            b.setVisible(bool(self.rows))
        for a, b in zip(self.rows, self.rows[1:]):  # Tab 키로도 보이는 차례대로 옮겨 가게
            QWidget.setTabOrder(a.open, b.box)

    def _change_view(self, *_):
        crossfade(self.list, self._arrange)
        self.list.scrollToTop()
        try:
            self.view_note.write_text("시간" if self.by_time.isChecked() else "종류", encoding="utf-8")
        except OSError:  # 기억하지 못해도 보는 데는 문제없다
            logging.warning("목록 보기를 기억하지 못함", exc_info=True)

    def _say_head(self):
        self.head.setText(f"<span style='{TITLE}'>볼 만한 장면 {len(self.rows)}개를 골랐어요</span>"
                          f"<br><span style='color:{C.DIM}'>분석할 장면에 표시해 주세요. 카메라 방향과 공의 움직임으로 고른 추천이라 골이 들어갔는지는 확인하지 못해요.</span>" if self.rows else
                          f"<span style='{TITLE}'>추천할 장면을 찾지 못했어요</span><br><span style='color:{C.DIM}'>편집이 많거나 카메라가 거의 움직이지 않는 영상이면 그럴 수 있어요. "
                          "처음 화면에서 시간을 직접 적어 시작해 주세요.</span>")

    said = "", False

    def retheme(self):
        """화면 모드가 바뀌었을 때, 색이 든 글을 다시 만든다."""
        if not self.field:
            return
        if self.pages.currentIndex() == 1 and not self.job:
            self._sync_lines()
        elif self.pages.currentIndex() == 3:
            self._say_head()
            self.say(*self.said)

    def say(self, text, warn=False):
        self.said = text, warn
        self.note.setText(f"<span style='color:{C.WARN if warn else C.DIM}'>{text}</span>")

    def _sync_list(self, *_):
        n, busy = sum(r.box.isChecked() for r in self.rows), self.job is not None
        self.go.setText(f"고른 장면 {n}개 분석하기" + (f" (약 {max(2, round(n * 2.7))}분)" if n else ""))
        self.go.setEnabled(n > 0 and not busy)
        self.halt.setVisible(busy)
        for w in (self.again, self.side_btn, self.more):
            w.setEnabled(not busy)
        for r in self.rows:
            r.lock(busy)

    def start_builds(self):
        todo = [r for r in self.rows if r.box.isChecked()]
        try:
            for r in todo:
                r.times(self.field.seconds)
        except ValueError as exc:
            return self.say(str(exc), True)
        self._stop_hunt()
        for r in todo:
            r.put("차례를 기다리는 중", r.scene)
        self.say("분석하는 동안 다 된 장면은 바로 열어 볼 수 있어요.")
        self.queue = todo
        self._build_next()

    def _build_next(self):
        if not self.queue:
            self._sync_list()
            self._start_hunt()
            return self.say("고른 장면을 모두 끝냈어요. '열기'를 눌러 확인해 주세요." if any(r.scene for r in self.rows) else self.note.text())
        row = self.queue.pop(0)
        a, b = row.times(self.field.seconds)
        f = self.field

        def tell(p, text):
            row.put(f"{text} {int(p * 100)}%", row.scene)

        def done(out):
            scene, ready = out
            row.box.setChecked(False)
            row.put("작전판 완성" if ready else "선을 직접 맞춰 주세요", scene, "" if ready else "WARN")
            self._build_next()

        def failed(m):
            row.put(m.splitlines()[0], row.scene, "BAD")
            self._build_next()

        job = self.job = Job(lambda job: finder.build(f, a, b, self.library, job.progress.emit, lambda: job.cancelled), self)
        job.done.connect(lambda out: self.job is job and (self._drop(), done(out)))
        job.failed.connect(lambda m: self.job is job and (self._drop(), failed(m)))
        job.progress.connect(lambda p, t: self.job is job and tell(p, t))
        job.start()
        self._sync_list()

    def stop_builds(self):
        self._cancel()
        self.queue = []
        for r in self.rows:
            if r.box.isChecked():
                r.put("", r.scene)
        self.say("분석을 그만두었어요. 이미 끝난 장면은 그대로 있어요.")
        self._sync_list()
        self._start_hunt()

    # 나가기 ---------------------------------------------------------------
    busy = property(lambda s: s.job is not None and s.pages.currentIndex() in (0, 3))

    def may_leave(self) -> bool:
        if not self.busy:
            return True
        box = QMessageBox(QMessageBox.Question, "아직 하는 중",
                          "지금 나가면 찾던 것을 그만둬요." if self.pages.currentIndex() == 0 else
                          "지금 나가면 분석 중인 장면은 만들어지지 않아요.\n이미 끝난 장면은 그대로 있어요.", parent=self)
        stay = box.addButton("계속하기", QMessageBox.RejectRole)
        go = box.addButton("그만두고 나가기", QMessageBox.DestructiveRole)
        box.setDefaultButton(stay)
        box.exec()
        return box.clickedButton() is go

    def leave(self):
        if self.may_leave():
            self.stop_all()
            self.closed.emit()

    def stop_all(self, final=False):
        self.timer.stop()
        self._cancel()
        self._stop_hunt()
        if self.field and self.pages.currentIndex() == 1:
            self._save(self.field)  # 고치던 점을 잃지 않게
        self.field, self.rows, self.heads, self.queue, self.warning = None, [], [], [], ""
        self.list.clear()
        for j in self.leaving if final else ():
            j.wait()


class Place(QListWidgetItem):
    """목록의 한 자리. key 차례로 늘어선다."""
    key = (0, 0, 0.0)

    def __init__(self):
        super().__init__()
        self.setFlags(Qt.ItemIsEnabled)

    def __lt__(self, other):
        return self.key < other.key


class Cards(QStyledItemDelegate):
    """줄마다 카드 바탕을 그리되, 제목 자리에는 그리지 않는다."""

    def paint(self, p, option, index):
        if not index.data(Qt.UserRole):
            super().paint(p, option, index)


class Head(QWidget):
    """나눠 볼 때 종류마다 붙는 제목"""

    def __init__(self, kind: str, n: int):
        super().__init__()
        self.kind = kind
        h = QHBoxLayout(self)
        h.setContentsMargins(4, 12, 14, 4)
        h.setSpacing(8)
        self.mark = QLabel()
        h.addWidget(self.mark)
        h.addWidget(QLabel(GROUPS[kind], objectName="h2"))
        h.addWidget(QLabel(f"{n}개", objectName="dim"), 1)
        self.retheme()

    def retheme(self):
        self.mark.setPixmap(icon(KIND_ICONS[self.kind], size=26).pixmap(26, 26))


class Row(QWidget):
    """추천 목록의 한 줄"""

    def __init__(self, f: Field, number: int, p):
        super().__init__()
        self.number, self.pick, self.scene = number, p, None
        h = QHBoxLayout(self)
        h.setContentsMargins(14, 10, 14, 10)
        h.setSpacing(16)
        self.box = QCheckBox(accessibleName=f"{show_time(p.start)} 장면 고르기")
        self.tint = Glide(self, self.update, 140)
        self.box.toggled.connect(self.tint.to)
        pics = QHBoxLayout(spacing=2)  # 시작, 가운데, 끝 순간. 예전에 찾은 영상에는 가운데만 있다
        for name in (f"pick_{number}_start", f"pick_{number}", f"pick_{number}_end"):
            img = QPixmap(str(f.image(name)))
            if not img.isNull():
                pic, ratio = QLabel(), self.devicePixelRatioF()
                img = img.scaled(QSize(160, 90) * ratio, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                img.setDevicePixelRatio(ratio)
                pic.setPixmap(img)
                pics.addWidget(pic)
        self.kind, text = meaning(p, f.attack or "right", f.switch)
        words = QVBoxLayout(spacing=6)
        words.addStretch()
        name = QHBoxLayout(spacing=8)
        self.mark = QLabel()
        name.addWidget(self.mark)
        name.addWidget(QLabel(text, objectName="h3"), 1)
        words.addLayout(name)
        if p.passes:
            words.addWidget(QLabel(f"패스 {p.passes}번쯤 이어짐", objectName="small"))
        self.start, self.end = QLineEdit(show_time(p.start), maximumWidth=84), QLineEdit(show_time(p.end), maximumWidth=84)
        when = QHBoxLayout(spacing=6)
        self.start.setAccessibleName("시작 시간")
        self.end.setAccessibleName("끝 시간")
        for w in (self.start, QLabel("부터"), self.end, QLabel("까지")):
            when.addWidget(w)
        when.addStretch()
        words.addLayout(when)
        words.addStretch()
        self.state = QLabel("", alignment=Qt.AlignRight | Qt.AlignVCenter, wordWrap=True)
        self.open = QPushButton("열기", visible=False)
        h.addWidget(self.box)
        h.addLayout(pics)
        h.addLayout(words, 2)
        h.addWidget(self.state, 2)
        h.addWidget(self.open)
        self.retheme()

    def paintEvent(self, _):
        k = self.tint.value
        if k > 0:  # 고른 줄은 테두리와 옅은 노란 바탕
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor.fromRgbF(*QColor(C.ACCENT).getRgbF()[:3], k), 2))
            p.setBrush(QColor.fromRgbF(*QColor(C.MARK).getRgbF()[:3], C.TINT * k))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 15, 15)

    def mousePressEvent(self, e):
        if self.box.isEnabled():
            self.box.toggle()

    def put(self, text, scene=None, color=""):
        self.scene, self.color = scene, color
        self.state.setText(text)
        self.retheme()
        self.open.setVisible(scene is not None)

    color = ""  # 상태 글의 색 이름. 비어 있으면 끝났는지에 따라 정한다

    def retheme(self):
        self.mark.setPixmap(icon(KIND_ICONS[self.kind]).pixmap(20, 20))
        self.state.setStyleSheet(f"color: {getattr(C, self.color or ('GOOD' if self.scene else 'DIM'))}")
        self.update()

    def lock(self, on):
        for w in (self.box, self.start, self.end):
            w.setEnabled(not on)

    def times(self, total) -> tuple[float, float]:
        a, b = parse_time(self.start.text()), parse_time(self.end.text())
        b = min(b, total) if total else b
        if b - a < 3:
            raise ValueError(f"{self.start.text()}부터 {self.end.text()}까지: 3초보다 긴 구간으로 적어 주세요.")
        if b - a > MAX_SECONDS:
            raise ValueError(f"{self.start.text()}부터 {self.end.text()}까지: 한 번에 {MAX_SECONDS // 60}분까지만 분석할 수 있어요.")
        return a, b
