from __future__ import annotations

import logging
import re
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QPoint, QStandardPaths, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel,
                               QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSplitter, QStackedWidget,
                               QVBoxLayout, QWidget)

from core.analysis import Cancelled, analyse, load_analysis, save_analysis
from core.cutout import cut_key, cut_note
from core.edit import EditError, Placed, Squad, called, guess_first_left, relocate
from core.finder import field_key
from core.motion import calibrate
from core.field import Field
from core.highlights import attack_at
from core.names import fill, recall, recall_ours, remember, unnamed
from core.ghost import missing, part_at, plate
from core.metrics import last_seen
from core.notes import MOVE, TEXT, Note, SMALLEST, follow, moves_at, next_id, starts
from core.pitch import DOUBT_LIMIT, Pitch, lines_enough, position_doubt, solve_views
from core.project import Result, Scene, show_time
from core.sound import Player
from core.teams import feature_to_rgb
from core.track import MAX_STEP, build_tracks
from core.video_io import Ahead, Clip

from . import theme
from .common import InfoButton, Job, Switch, Text, add_point, icon, mode_button, recolour, save_trouble, steps, tabular
from .compose import Look, compose, player_label
from .export import ExportDialog, export
from .motion import Beat, Glide, SmoothBar, crossfade, fly, pace
from .panels import DrawBar, KeysDialog, OursBar, PlayerPanel, Slot, TacticsPanel, TeamDialog, nav_button
from .theme import C
from .views import BoardView, Timeline, VideoView, team_color

MIN_POINTS = 6


class ScenePage(QWidget):
    closed = Signal()
    presenting_changed = Signal(bool)

    def __init__(self):
        super().__init__(objectName="scene")
        self.setAttribute(Qt.WA_StyledBackground)
        self.scene: Scene | None = None
        self.clip: Clip | None = None
        self.data, self.result = None, None
        self.index, self.selected = 0, None
        self.pending, self.message = None, ""  # 다음에 눌러야 할 것(merge/swap/place), 안내 글
        self.past: list[tuple[Squad, list[Note]]] = []  # 되돌리기용
        self.future: list[tuple[Squad, list[Note]]] = []
        self.notes: list[Note] = []  # 직접 그린 그림. 고칠 때는 목록을 새로 만든다
        self.tool, self.draft, self.chosen_note, self.before_move = None, None, None, None
        self.presenting, self.sound = False, Player()
        self.before_drag = None
        self.preview = {}  # 장면 번호 → (카메라, 오차)
        self.jobs: dict[str, Job] = {}
        self.leaving: list[Job] = []  # 취소했지만 아직 끝나는 중인 일
        self.unsaved: dict = {}  # 저장하지 못한 것 → 다시 저장하는 방법

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.video, self.board, self.timeline = VideoView(), BoardView(), Timeline()
        self.video_first = False  # 사용자가 영상을 크게 보기로 했는지
        body = QHBoxLayout(spacing=0)
        body.addWidget(self._nav())
        self.split = split = QSplitter(Qt.Horizontal, childrenCollapsible=False, handleWidth=1)
        split.addWidget(self._center())
        split.addWidget(self._aside())
        split.setStretchFactor(0, 1)
        split.setSizes([960, 392])
        body.addWidget(split, 1)
        root.addLayout(body, 1)
        self.present_box = QFrame(objectName="foot", visible=False)  # 발표 모드에서 그리기 도구가 놓일 자리
        QHBoxLayout(self.present_box).setContentsMargins(16, 4, 16, 4)
        root.addWidget(self.present_box)
        root.addWidget(self._foot())

        self.timer = Beat(self)
        self.timer.timeout.connect(self._tick)
        self.board_at = None
        self.solve_timer = QTimer(self, interval=250, singleShot=True)
        self.solve_timer.timeout.connect(self._solve_preview)
        self.save_again = QTimer(self, interval=5000)  # 저장하지 못한 것이 있으면 저절로 다시 해 본다
        self.save_again.timeout.connect(self._save_rest)
        self.focus = Glide(self, self._glided)  # 고른 선수나 팀만 또렷해지는 정도
        self.spot = Glide(self, self._glided, 220)  # 고른 선수 둘레가 어두워지는 정도
        self.grow, self.growing = Glide(self, self._glided, 420, 1.0), set()  # 그림이 나타나는 정도
        self.last_faint, self.last_spot = ({}, {}, {}), None

        self.back.clicked.connect(self.close_scene)
        self.mode_mark.clicked.connect(lambda: self.set_mode(True))
        self.swap_btn.clicked.connect(self.swap_views)
        self.team_btn.clicked.connect(self.team_settings)
        self.timeline.moved.connect(lambda i: (self.pause(), self.show_frame(i)))
        self.play_btn.clicked.connect(self.toggle_play)
        self.step_back.clicked.connect(lambda: (self.pause(), self.show_frame(self.index - 3)))
        self.step_on.clicked.connect(lambda: (self.pause(), self.show_frame(self.index + 3)))
        self.speed.currentIndexChanged.connect(self._restart_clock)
        self.sound_box.toggled.connect(self._restart_clock)
        self.lines_box.toggled.connect(lambda _: self.redraw())
        self.tactics.changed.connect(self.redraw)
        self.tactics.name_card.named.connect(self.name_teams)
        self.tactics.keys.clicked.connect(lambda: KeysDialog(self).exec())
        self.board.placed.connect(self.place_at)
        self.board.dragged.connect(self.drag_point)
        e = self.editor
        e.renamed.connect(lambda s: self.edit(lambda q: q.update(self.selected, name=s)))
        e.team_set.connect(lambda t, k: self.edit(lambda q: q.update(self.selected, team=t, keeper=k)))
        e.merge.connect(lambda: self.wait_for("merge"))
        e.swap.connect(lambda: self.wait_for("swap"))
        e.place.connect(self.start_place)
        e.cancel.connect(lambda: self.wait_for(None))
        e.joined.connect(self.partner)
        e.split.connect(self.split_here)
        e.remove.connect(self.remove_selected)
        e.from_here.connect(lambda: self.edit(lambda q: q.update(self.selected, start=self.index)))
        e.until_here.connect(lambda: self.edit(lambda q: q.update(self.selected, end=self.index)))
        for view in (self.video, self.board):
            view.drawing.connect(self.draw)
            view.missed.connect(lambda: self.draw_hint("경기장 안쪽에 그려 주세요."))
            view.note_picked.connect(self.pick_note)
            view.note_moved.connect(self.move_note)
            view.lifted.connect(self.lift)
            view.carried.connect(self.carry)
        d = self.drawer
        d.tool_set.connect(self.set_tool)
        d.color_set.connect(lambda c: self.change_note(color=c))
        d.seconds_set.connect(lambda _: self.change_note(end=self._note_end))
        d.remove.connect(self.remove_note)
        d.rewrite.connect(self.rewrite_note)
        d.undo.connect(self.undo_edit)
        self.prev_note.clicked.connect(lambda: self.go_note(-1))
        self.next_note.clicked.connect(lambda: self.go_note(1))
        self.present_btn.clicked.connect(lambda: self.present(True))
        self.leave_btn.clicked.connect(lambda: self.present(False))
        self.arrange.currentIndexChanged.connect(self._arrange)
        self.save_btn.clicked.connect(self.save_video)
        self.stop_save.clicked.connect(self.cancel_save)
        self.save_now.clicked.connect(self._save_rest)
        for keys, fn in (("Ctrl+Z", self.undo_edit), ("Ctrl+Y", self.redo_edit), ("Escape", self.escape),
                         ("Delete", self.remove_note), ("Backspace", self.remove_note), ("F5", lambda: self.present(not self.presenting)),
                         ("Left", self.step_back.click), ("Right", self.step_on.click)):
            QShortcut(QKeySequence(keys), self, fn, context=Qt.WidgetWithChildrenShortcut)
        self.board.line_chosen.connect(self.choose_line)
        self.video.marked.connect(self.add_mark)
        self.video.unmarked.connect(self.remove_mark)
        self.video.picked.connect(self.pick)
        self.board.picked.connect(self.pick)
        self.retry.clicked.connect(self.start_analysis)

    # 화면 구성 ------------------------------------------------------------
    def _nav(self) -> QWidget:
        """왼쪽 도구 줄"""
        self.top = QWidget(objectName="surface")
        self.top.setFixedWidth(88)
        v = QVBoxLayout(self.top)
        v.setContentsMargins(8, 10, 8, 10)
        v.setSpacing(4)

        def tool(name, text, checkable=False, tip=""):
            b = nav_button(name, text, checkable, tip)
            v.addWidget(b)
            return b

        self.back = tool("back", "처음으로")
        v.addSpacing(6)
        self.tab_tactics = tool("tactic", "전술", True, "팀의 폭, 깊이, 간격, 수비 라인을 봐요.")
        self.tab_edit = tool("player", "선수", True, "등번호와 이름을 적고, 잘못 이어진 선수를 바로잡아요.")
        self.tab_draw = tool("pen", "그리기", True, "화살표, 구역, 메모를 그려요.")
        self.tab_tips = [b.toolTip() for b in (self.tab_tactics, self.tab_edit, self.tab_draw)]
        self.team_btn = tool("team", "팀 설정", tip="우리 팀, 팀 이름, 대형, 지키는 골대를 정해요.")
        self.mode_mark = tool("field", "선 맞추기", True, "영상의 흰 선과 작전판을 맞춰요.")
        v.addStretch()
        self.mode_btn = mode_button(tool("moon", ""))
        self.present_btn = tool("screen", "발표", tip="선수들과 함께 볼 때 쓰는 큰 화면이에요 (F5)")
        self.save_btn = tool("save", "저장", tip="표시와 그림이 들어간 영상 파일을 만들어요.")
        return self.top

    def _center(self) -> QWidget:
        """가운데: 장면 이름, 두 팀, 크게 보는 화면"""
        center = QWidget()
        self.center_box = v = QVBoxLayout(center)
        v.setContentsMargins(20, 12, 20, 10)
        v.setSpacing(8)
        self.head = QWidget()
        h = QHBoxLayout(self.head)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(16)
        self.title, self.when = QLabel("", objectName="h2"), QLabel("", objectName="dim")
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # 제목이 길어도 창이 넓어지지 않게
        self.swap_btn = QPushButton("영상 크게", objectName="quiet", icon=icon("grow"))
        self.tactics, self.editor, self.drawer = TacticsPanel(), PlayerPanel(), DrawBar()
        h.addWidget(self.title, 1)
        h.addWidget(self.when)
        for t in self.tactics.team_text:
            h.addWidget(t)
        h.addWidget(self.swap_btn)
        self.info = InfoButton("작전판 보는 법", self._guide)
        h.addWidget(self.info)
        v.addWidget(self.head)

        self.job_box = QFrame(objectName="card")
        jl = QHBoxLayout(self.job_box)
        jl.setContentsMargins(14, 8, 14, 8)
        jl.setSpacing(12)
        self.job_text = Text()
        self.bar = SmoothBar(minimumWidth=140)
        self.retry = QPushButton("다시 분석", visible=False)
        self.stop_save = QPushButton("저장 그만두기", visible=False)
        jl.addWidget(self.job_text, 3)
        jl.addWidget(self.bar, 2)
        jl.addWidget(self.retry)
        jl.addWidget(self.stop_save)
        v.addWidget(self.job_box)
        self.save_box = QFrame(objectName="card", visible=False)
        sl = QHBoxLayout(self.save_box)
        sl.setContentsMargins(14, 8, 14, 8)
        sl.setSpacing(12)
        self.save_text, self.save_now = Text(objectName="warn"), QPushButton("다시 저장")
        sl.addWidget(self.save_text, 1)
        sl.addWidget(self.save_now)
        v.addWidget(self.save_box)
        self.ours_bar = OursBar()
        self.ours_bar.chosen.connect(self.choose_ours)
        v.addWidget(self.ours_bar)
        self.main_slot = Slot(None)
        v.addWidget(self.main_slot, 1)
        v.addWidget(self.tactics.hint)
        return center

    def _aside(self) -> QWidget:
        """오른쪽: 작게 보는 화면과 도구 패널"""
        self.right = QWidget(objectName="surface")
        v = QVBoxLayout(self.right)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.side_slot = Slot(16 / 9)
        v.addWidget(self.side_slot)
        inside = QWidget(objectName="surface")
        b = QVBoxLayout(inside)
        b.setContentsMargins(24, 16, 20, 12)
        b.addWidget(self._mark_panel())
        b.addWidget(self._view_panel())
        b.addStretch()
        self.scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.NoFrame, minimumWidth=340)
        self.scroll.setWidget(inside)  # 작은 화면에서는 패널만 스크롤된다
        v.addWidget(self.scroll, 1)
        return self.right

    def _foot(self) -> QWidget:
        """아래쪽 재생 막대"""
        self.foot = QWidget(objectName="foot")
        play = QHBoxLayout(self.foot)
        play.setContentsMargins(16, 9, 16, 9)
        play.setSpacing(8)
        white = "FOOT_INK"
        self.step_back = QPushButton(icon=icon("prev", white), toolTip="조금 전 (←)", accessibleName="조금 전")
        self.step_on = QPushButton(icon=icon("next", white), toolTip="조금 뒤 (→)", accessibleName="조금 뒤")
        self.play_btn = QPushButton("재생", objectName="play", icon=icon("play", "PLAY_INK"), toolTip="스페이스바")
        self.play_btn.setFixedSize(112, 48)
        self.clock_text = tabular(QLabel("", objectName="clock", minimumWidth=104))
        self.speed = QComboBox(accessibleName="재생 속도")
        for name, v in (("보통 속도", 1.0), ("절반 속도", 0.5), ("아주 느리게", 0.25)):
            self.speed.addItem(name, v)
        self.sound_box = Switch("소리", checked=True, toolTip="보통 속도로 재생할 때만 소리가 나요.")
        self.lines_box = Switch("경기장 선", toolTip="영상 위에 경기장 선을 겹쳐 봐요.")
        self.prev_note = QPushButton("이전 그림", icon=icon("back", white))
        self.next_note = QPushButton("다음 그림", icon=icon("forward", white))
        self.arrange = QComboBox(visible=False, accessibleName="화면 구성")
        for name, v in (("영상과 작전판", "both"), ("영상만 크게", "video"), ("작전판만 크게", "board")):
            self.arrange.addItem(name, v)
        self.leave_btn = QPushButton("발표 끝내기", visible=False, toolTip="Esc")
        for w in (self.step_back, self.step_on):
            w.setFixedSize(44, 44)
        for w in (self.step_back, self.play_btn, self.step_on, self.clock_text):
            play.addWidget(w)
        play.addWidget(self.timeline, 1)
        for w in (self.prev_note, self.next_note, self.speed, self.sound_box, self.lines_box, self.arrange, self.leave_btn):
            play.addWidget(w)
        return self.foot

    def _mark_panel(self) -> QWidget:
        self.mark_panel = QWidget()
        v = QVBoxLayout(self.mark_panel)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        v.addWidget(QLabel("경기장 선 맞추기", objectName="h2"))
        self.guide, self.fit = Text(), Text()
        v.addWidget(self.guide)
        v.addWidget(self.fit)
        self.make = QPushButton("작전판 만들기", objectName="main", minimumHeight=46)
        v.addWidget(self.make)
        row = QHBoxLayout(spacing=8)
        self.undo = QPushButton("마지막 점 지우기")
        self.clear = QPushButton("이 장면 점 모두 지우기")
        row.addWidget(self.undo)
        row.addWidget(self.clear)
        row.addStretch()
        v.addLayout(row)
        v.addWidget(QFrame(objectName="rule"))
        self.auto = Switch("경기장 크기 자동 추정")
        self.auto.setToolTip("두 장면 이상 맞췄을 때 실제 크기를 짐작해요. 크기를 정확히 알면 끄고 직접 적어 주세요.")
        self.len_box, self.wid_box = QDoubleSpinBox(), QDoubleSpinBox()
        for b, lo, hi in ((self.len_box, 80, 125), (self.wid_box, 45, 90)):
            b.setRange(lo, hi)
            b.setDecimals(1)
            b.setSuffix(" m")
            b.setButtonSymbols(QDoubleSpinBox.NoButtons)
        v.addWidget(self.auto)
        size = QHBoxLayout(spacing=8)
        for name, b in (("길이", self.len_box), ("너비", self.wid_box)):
            b.setAccessibleName(f"경기장 {name}")
            size.addWidget(QLabel(name))
            size.addWidget(b, 1)
        v.addLayout(size)
        self.undo.clicked.connect(self.undo_mark)
        self.clear.clicked.connect(self.clear_marks)
        self.make.clicked.connect(self.start_board)
        self.auto.toggled.connect(self._size_changed)
        self.len_box.valueChanged.connect(self._size_changed)
        self.wid_box.valueChanged.connect(self._size_changed)
        return self.mark_panel

    def _view_panel(self) -> QWidget:
        self.view_panel = QWidget(visible=False)
        v = QVBoxLayout(self.view_panel)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        self.panel_name = QLabel("전술", objectName="h2")
        self.undo_btn = QPushButton("되돌리기", objectName="quiet", icon=icon("undo"), toolTip="방금 고친 것을 취소해요 (Ctrl+Z)")
        self.redo_btn = QPushButton(objectName="quiet", icon=icon("redo"), toolTip="취소한 것을 다시 해요 (Ctrl+Y)", accessibleName="다시 하기")
        row = QHBoxLayout(spacing=2)
        row.addWidget(self.panel_name)
        row.addStretch()
        row.addWidget(self.undo_btn)
        row.addWidget(self.redo_btn)
        v.addLayout(row)
        self.tabs = QStackedWidget(objectName="tabs")
        for w in (self.tactics, self.editor, self.drawer):
            self.tabs.addWidget(w)
        v.addWidget(self.tabs)
        for k, b in enumerate((self.tab_tactics, self.tab_edit, self.tab_draw)):
            b.clicked.connect(lambda _=False, n=k: self.open_tab(n))
        self.undo_btn.clicked.connect(self.undo_edit)
        self.redo_btn.clicked.connect(self.redo_edit)
        return self.view_panel

    def _place(self):
        """작전판과 영상 중 무엇을 가운데에 크게 놓을지 정한다. 선을 맞추거나 발표할 때는 영상이 크다."""
        video_big = self.video.marking or self.presenting or self.video_first
        big, small = (self.video, self.board) if video_big else (self.board, self.video)
        self.board.rulers = self.board.letters = big is self.board or self.presenting
        self.main_slot.hold(big)
        w, h = self.video.size_px
        side = w / h if small is self.video else (self.board.pitch.length + 6) / (self.board.pitch.width + 6)
        self.side_slot.hold(small, None if self.presenting else side)
        self.swap_btn.setVisible(not self.video.marking)
        self.swap_btn.setText("작전판 크게" if self.video_first else "영상 크게")

    def swap_views(self):
        def change():
            self.video_first = not self.video_first
            self._place()
            self.redraw()

        fly(self, change, self._spots, C.BG)  # 칸 나누개(split)에 덮으면 덮개가 칸 하나로 끼어든다

    def _spots(self):
        """영상과 작전판이 지금 놓인 자리와 그림. 작은 것이 큰 것 아래로 지나간다."""
        out = []
        for view in (self.board, self.video):
            at, inner = view.mapTo(self, QPoint(0, 0)), view.area().toAlignedRect() if view is self.video else view.rect()
            out.append((inner.translated(at), view.rect().translated(at), view.grab(inner)))
        return out

    # 장면 열고 닫기 ---------------------------------------------------------
    def open_scene(self, scene: Scene):
        result, notes = scene.load_result(), scene.load_notes()  # 읽지 못하면 지금 화면을 그대로 둔다
        self.scene, self.clip = scene, Clip(scene.clip)
        self.ahead = Ahead(self.clip)
        self.data, self.result = None, result
        self.unsaved.clear()
        self._show_unsaved()
        self.preview, self.selected, self.index, self.warm = {}, None, 0, None
        self.past, self.future, self.before_drag = [], [], None
        self.notes, self.draft, self.chosen_note, self.before_move = notes, None, None, None
        self.video.cuts, self.video.plates, self.cut_memo = {}, {}, {}
        self.cut_soon()
        self._put_tool(None)
        self._launch("sound", lambda job: self.sound.load(scene.clip), self._sound_ready, lambda m: self._sound_ready(None))
        self.sound_box.setEnabled(False)
        self.pending, self.message, self.board.placing = None, "", False
        self.focus.put(0.0)
        self.spot.put(0.0)
        self.grow.put(1.0)
        self.growing, self.last_faint, self.last_spot = set(), ({}, {}, {}), None
        self.tactics.name_card.hide()
        self.ours_bar.hide()
        self.title.setText(scene.title)
        self.board.setFocus()  # 처음부터 단추에 테두리가 생기지 않게
        self.title.setToolTip(scene.title)
        self.when.setText(f"{show_time(scene.start)}부터 {show_time(scene.end)}까지")
        self.video.size_px = self.clip.size
        self.video.line = self.board.line = None
        self.timeline.count, self.timeline.fps = self.clip.count, self.clip.fps
        for box, value in ((self.auto, None), (self.len_box, scene.length), (self.wid_box, scene.width)):
            box.blockSignals(True)
            box.setChecked(scene.auto_size) if value is None else box.setValue(value)
            box.blockSignals(False)
        self._sync_size()
        self.retry.hide()
        self.set_mode(self.result is None)
        if scene.analysis.exists():
            self._launch("load", lambda job: load_analysis(scene.analysis), self._analysed, self._load_failed)
            self._status("저장된 분석을 불러오는 중", None)
        else:
            self.start_analysis()

    def _shaky(self) -> bool:
        """이미 만든 작전판이, 선이 모자란 채로 맞춘 것인지"""
        r = self.result
        if r is None:
            return False
        found = [position_doubt(r.cams[k], r.pitch, v) for k, v in self.scene.marks.items() if self._enough(v) and k < len(r.cams)]
        return bool(found) and min(found) >= DOUBT_LIMIT

    def _load_failed(self, _):
        self.scene.analysis.unlink(missing_ok=True)
        self.start_analysis()

    def _sound_ready(self, pcm):
        self.sound.pcm = pcm
        self.sound_box.setEnabled(pcm is not None)
        self.sound_box.setText("소리" if pcm is not None else "소리 없음")

    def _keep(self, what: str, save):
        """저장한다. 안 되면 화면에 알리고, 될 때까지 다시 해 본다."""
        self.unsaved[what] = save
        self._save_rest()

    def _save_rest(self):
        trouble = None
        for what, save in list(self.unsaved.items()):
            try:
                save()
                del self.unsaved[what]
            except OSError as exc:
                logging.warning("저장하지 못함: %s", what, exc_info=True)
                trouble = exc
        self._show_unsaved(trouble)

    def _show_unsaved(self, trouble=None):
        if self.unsaved:
            self.save_text.setText("방금 바꾼 내용을 저장하지 못했어요. 이대로 닫으면 사라져요.\n" + save_trouble(trouble))
            self.save_again.start()
        else:
            self.save_again.stop()
        self.save_box.setVisible(bool(self.unsaved))

    def _may_drop(self) -> bool:
        """저장하지 못한 것을 두고 나가도 되는지 묻는다."""
        while self.unsaved:
            self._save_rest()
            if not self.unsaved:
                break
            box = QMessageBox(QMessageBox.Warning, "저장하지 못한 내용이 있어요", self.save_text.text(), parent=self)
            again = box.addButton("다시 저장", QMessageBox.AcceptRole)
            drop = box.addButton("저장하지 않고 나가기", QMessageBox.DestructiveRole)
            stay = box.addButton("취소", QMessageBox.RejectRole)
            box.setDefaultButton(again)
            box.setEscapeButton(stay)
            box.exec()
            if box.clickedButton() is drop:
                self.unsaved.clear()
            elif box.clickedButton() is not again:
                return False
        return True

    def may_leave(self) -> bool:
        """저장하지 못한 것이 있거나 영상을 저장하는 중이면 정말 나갈지 묻는다."""
        if self.scene and self.result:
            self.editor.commit()
        if not self._may_drop():
            return False
        if "export" not in self.jobs:
            return True
        box = QMessageBox(QMessageBox.Question, "영상을 저장하는 중", "지금 나가면 저장하던 영상이 만들어지지 않아요.", parent=self)
        stay = box.addButton("계속 저장하기", QMessageBox.RejectRole)
        leave = box.addButton("그만두고 나가기", QMessageBox.DestructiveRole)
        box.setDefaultButton(stay)
        box.exec()
        return box.clickedButton() is leave

    def close_scene(self):
        if not self.may_leave():
            return
        self.present(False)
        self.editor.commit()
        self.stop_all()
        self.closed.emit()

    def stop_all(self, final=False):
        self.pause()
        self.solve_timer.stop()
        self.leaving = [j for j in self.leaving if not j.isFinished()] + list(self.jobs.values())
        for j in self.leaving:
            j.cancel()
        for j in self.leaving:
            j.wait() if final else j.wait(800)
        self.jobs.clear()
        if self.scene and self.result and not self.unsaved:
            self.scene.keep_copies()
        self.unsaved.clear()
        self._show_unsaved()
        self.stop_save.hide()
        self.sound.close()
        if self.clip:
            self.ahead.close()
            self.clip.close()
        self.clip = self.scene = self.data = self.result = None

    def _launch(self, key, fn, done, failed):
        if key in self.jobs:
            return
        job = self.jobs[key] = Job(fn, self)
        # 끝난 일은 먼저 목록에서 빼고, 그 사이 장면을 닫았으면 결과를 무시한다
        job.done.connect(lambda out: self.jobs.get(key) is job and (self.jobs.pop(key), job.wait(), done(out)))
        job.failed.connect(lambda m: self.jobs.get(key) is job and (self.jobs.pop(key), job.wait(), failed(m)))
        job.progress.connect(lambda p, t: self.jobs.get(key) is job and self._status(t, p))
        job.start()

    def _status(self, text, value=0.0):
        self.job_box.setVisible(bool(text))
        self.job_text.setText(text or "")
        self.bar.setVisible(value != -1)
        if value is None:
            self.bar.setRange(0, 0)
        elif value >= 0:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(value * 1000))

    # 분석 -----------------------------------------------------------------
    def start_analysis(self):
        self.retry.hide()
        scene, began, lost = self.scene, time.time(), []

        def work(job):
            def tell(p, text):
                left = ""
                if p > 0.08:
                    s = (time.time() - began) * (1 - p) / p
                    left = f", {max(1, round(s / 60))}분쯤 남았어요" if s > 50 else ", 1분 안에 끝나요"
                job.progress.emit(p, f"{text} {int(p * 100)}%{left}   (기다리는 동안 선을 맞춰 주세요)")

            out = analyse(scene.clip, tell, lambda: job.cancelled)
            try:
                save_analysis(scene.analysis, *out)
            except OSError:  # 분석한 것은 그대로 쓰고, 저장은 화면에서 다시 해 본다
                logging.warning("분석을 저장하지 못함", exc_info=True)
                lost.append(out)
            return out

        def done(out):
            if lost:
                self._keep("analysis", lambda: save_analysis(scene.analysis, *out))
            self._analysed(out)

        def failed(m):
            self._status(m, -1)
            self.retry.show()

        self._launch("analyse", work, done, failed)
        self._status("AI를 준비하는 중", None)

    def _analysed(self, data):
        self.data = data
        self._status("")
        self._sync_marks()

    def start_board(self):
        scene, data = self.scene, self.data
        marks = {k: deepcopy(v) for k, v in scene.marks.items() if self._enough(v)}
        pitch, size, fps = Pitch(scene.length, scene.width), self.clip.size, self.clip.fps
        fit = scene.auto_size
        old = self.result
        known = any(k in marks and v[2] < DOUBT_LIMIT for k, v in self.preview.items())
        keep = False
        if old and old.squad.edited:
            keep = self.ask_keep()
            if keep is None:
                return

        def work(job):
            motion, people, _ = data
            def tick():
                if job.cancelled:
                    raise Cancelled

            if not known and not lines_enough(list(marks.values()), pitch, size):
                raise ValueError("맞춘 선만으로는 위치를 정할 수 없어요. '선 맞추기'에서 센터서클이나 먼 쪽 옆줄, 페널티박스 선을 하나 더 맞춰 주세요.")
            job.progress.emit(None, "작전판을 만드는 중이에요. 1분쯤 걸리고, 다 만들면 전술과 선수 화면이 열려요")
            cams, doubt, pt, err = calibrate(motion, marks, pitch, size, fit, tick=tick)
            tick()
            job.progress.emit(None, "작전판을 만드는 중이에요. 같은 선수를 이어 붙이고 있어요")
            if keep:
                squad, colors = old.squad.copy(), old.colors
                squad.tracks = relocate(squad.tracks, old.cams, cams)
            else:
                tracks, found = build_tracks(people, cams, pt, fps)
                squad, colors = Squad(tracks, first_left=guess_first_left(tracks)), [feature_to_rgb(c) for c in found]
            return Result(cams, np.asarray(doubt), pt, err, squad, colors)

        def done(r):
            self.result, self.selected = r, None
            self.notes = follow(self.notes, self._spot, r.squad.tracks, 2.0, keep)
            self._keep("notes", lambda: scene.save_notes(self.notes))
            self.unsaved.pop("players", None)
            self.video.cuts, self.video.plates = {}, {}  # 카메라를 다시 계산했다
            self.cut_soon()
            self._keep("result", lambda: scene.save_result(self.result))
            self.past, self.future = [], []
            self._status("")
            self.set_mode(False)

        def failed(m):
            self._status("작전판을 만들지 못했어요. " + m, -1)
            self._sync_tabs()
            self._sync_marks()

        self.set_mode(True)  # 만드는 동안 고친 것은 새 작전판에 덮여 사라지므로, 끝날 때까지 선 맞추기 화면에 둔다
        self._launch("board", work, done, failed)
        self._status("작전판을 만드는 중", None)
        self._sync_tabs()
        self._sync_marks()

    def ask_keep(self):
        """고친 내용을 유지할지 묻는다. True 유지, False 새로 찾기, None 취소"""
        box = QMessageBox(QMessageBox.Question, "작전판 다시 만들기",
                          "직접 고친 선수, 이름, 팀이 있어요.\n고친 내용은 그대로 두고 선수 위치만 새로 계산할까요?", parent=self)
        yes = box.addButton("고친 내용 유지", QMessageBox.AcceptRole)
        new = box.addButton("선수를 처음부터 다시 찾기", QMessageBox.DestructiveRole)
        box.addButton("취소", QMessageBox.RejectRole)
        box.setDefaultButton(yes)
        box.exec()
        return {yes: True, new: False}.get(box.clickedButton())

    # 선 맞추기 -------------------------------------------------------------
    @staticmethod
    def _enough(marks) -> bool:
        return len(marks) >= MIN_POINTS and len({m["on"] for m in marks}) >= 2

    def choose_line(self, name):
        self.video.line = self.board.line = name
        self._sync_marks()

    def add_mark(self, x, y):
        if not self.video.line:
            self.fit.setText("먼저 오른쪽 위 작전판에서 맞출 선을 눌러 주세요.")
            return
        add_point(self.scene.marks.setdefault(self.index, []), x, y, self.video.line)
        self._marks_changed()

    def remove_mark(self, x, y):
        marks = self.scene.marks.get(self.index, [])
        near = min(marks, key=lambda m: np.hypot(m["image"][0] - x, m["image"][1] - y), default=None)
        if near and np.hypot(near["image"][0] - x, near["image"][1] - y) < 40:
            marks.remove(near)
            self._marks_changed()

    def undo_mark(self):
        if self.scene.marks.get(self.index):
            self.scene.marks[self.index].pop()
            self._marks_changed()

    def clear_marks(self):
        self.scene.marks.pop(self.index, None)
        self._marks_changed()

    def _marks_changed(self):
        if not self.scene.marks.get(self.index):
            self.scene.marks.pop(self.index, None)
        self.preview.pop(self.index, None)
        self._keep("scene", self.scene.save)
        self._sync_marks()
        self.solve_timer.start()

    def _sync_size(self):
        self.len_box.setEnabled(True)
        self.board.pitch = self.video.pitch = Pitch(self.scene.length, self.scene.width)

    def _size_changed(self, *_):
        s = self.scene
        s.auto_size, s.length, s.width = self.auto.isChecked(), self.len_box.value(), self.wid_box.value()
        self._keep("scene", s.save)
        self._sync_size()
        self.preview.clear()
        self.redraw()
        self.solve_timer.start()

    def _solve_preview(self):
        """이 장면에 찍은 점만으로 바로 맞춰 보고 선을 겹쳐 보여준다."""
        if not self.scene or not self.video.marking:
            return
        i, marks = self.index, deepcopy(self.scene.marks.get(self.index, []))
        if not self._enough(marks) or i in self.preview:
            return
        if "preview" in self.jobs:
            self.solve_timer.start()
            return
        pitch, size = Pitch(self.scene.length, self.scene.width), self.clip.size

        def done(out):
            (cam,), _, err = out
            if self.scene.marks.get(i) == marks:
                self.preview[i] = (cam, err, position_doubt(cam, pitch, marks))
                self.warm = cam if err < 10 else None
            self._sync_marks()
            self.redraw()
            self.solve_timer.start()

        warm = self.warm

        def work(job):
            if warm:  # 직전 결과에서 이어 풀면 빠르다. 잘 안 맞으면 처음부터 다시 푼다
                out = solve_views([marks], pitch, size, start=([warm], pitch))
                if out[2] < 10:
                    return out
            return solve_views([marks], pitch, size)

        self._launch("preview", work, done,
                     lambda m: self.fit.setText("이 점들로는 위치를 계산하지 못했어요. 다른 선도 찍어 주세요."))

    def _sync_marks(self):
        if not self.scene:
            return
        marks = self.scene.marks.get(self.index, [])
        ready = [k for k, v in self.scene.marks.items() if self._enough(v)]
        self.timeline.anchors = sorted(ready) if self.video.marking else []
        self.timeline.update()
        self.board.used = {m["on"] for m in marks}
        name = self.video.line
        if name:
            head = ""
        else:
            head = "선이 잘 보이는 장면에서 멈춘 뒤 시작해 주세요.<br>"
        self.guide.setText(head + steps(name, marks, "위 작전판", "영상"))
        if self.index in self.preview:
            _, err, doubt = self.preview[self.index]
            word, color = (("선이 하나 더 필요해요. 센터서클, 먼 쪽 옆줄, 페널티박스처럼 다른 선도 맞춰 주세요", C.WARN)
                           if err < 14 and doubt >= DOUBT_LIMIT else ("잘 맞아요", C.GOOD) if err < 5 else ("조금 어긋나요. 점 위치를 확인해 주세요", C.WARN) if err < 14
                           else ("많이 어긋나요. 다른 선을 고르지 않았는지 확인해 주세요", C.BAD))
            self.fit.setText(f"<span style='color:{color}'>● {word}</span> <span style='color:{C.DIM}'>(평균 {err:.1f}픽셀 차이)</span>")
        elif marks:
            left = MIN_POINTS - len(marks)
            self.fit.setText("맞춰 보는 중이에요." if self._enough(marks) else
                             f"점 {len(marks)}개를 찍었어요. " + (f"{left}개 더 찍어 주세요." if left > 0 else "다른 선도 하나 더 골라 찍어 주세요."))
        else:
            self.fit.setText(f"맞춘 장면 {len(ready)}개. " + ("카메라가 많이 도는 영상이면 다른 쪽이 보이는 장면도 하나 더 맞춰 주세요."
                                                       if ready else "시간 막대를 움직여 선이 많이 보이는 장면을 찾아보세요."))
        self.undo.setEnabled(bool(marks))
        self.clear.setEnabled(bool(marks))
        busy = "board" in self.jobs
        self._sync_buttons()
        self.make.setEnabled(bool(ready) and self.data is not None and not busy and "export" not in self.jobs)
        self.make.setText("작전판을 만드는 중" if busy else "작전판 만들기" if self.data else "작전판 만들기 (영상 분석이 끝나면 눌러 주세요)")

    # 재생 -----------------------------------------------------------------
    def set_mode(self, marking: bool):
        if not marking and self.result is None:
            marking = True
        self.mode_mark.setChecked(marking)
        self.video.marking = self.board.marking = marking
        self._sync_tabs()
        self.mark_panel.setVisible(marking)
        self.view_panel.setVisible(not marking)
        self.lines_box.setEnabled(not marking)
        for w in (*self.tactics.team_text, self.info):
            w.setVisible(not marking)
        self._show_hint()
        self.timeline.doubt = None if marking else self.result.doubt
        self.timeline.anchors = []  # 선을 맞춘 장면 표시는 맞추기 화면에서만 쓴다
        self._put_tool(None)
        self._sync_buttons()
        if marking:
            self.pause()
            self._sync_size()
            self.ours_bar.hide()
        else:
            self.board.pitch = self.video.pitch = self.result.pitch
            self._recall_names()
            self.sync_teams()
            self._say_hint()
        self._place()
        self.show_frame(self.index)
        if marking:
            self._sync_marks()

    def retheme(self):
        """화면 모드가 바뀌었을 때, 색이 든 글을 다시 만든다."""
        if not self.clip:
            return
        self.editor.player = None  # 재생하는 중에도 선수 글을 새로 쓰게
        if self.result:
            self._say_hint()
        self._sync_marks()
        self.redraw()

    def _say_hint(self):
        """꼭 알아야 할 때만 작전판 아래에 적는다. 보는 법은 i 단추 안에 있다."""
        text = "" if not self._shaky() else (
            f"<b style='color:{C.WARN}'>이 작전판은 선이 모자란 채로 만들어져 위치가 많이 틀릴 수 있어요. "
            "왼쪽 '선 맞추기'에서 센터서클이나 먼 쪽 옆줄 같은 선을 하나 더 맞추고 다시 만들어 주세요.</b>")
        self.tactics.hint.setText(text)
        self._show_hint()

    def _show_hint(self):
        self.tactics.hint.setVisible(bool(self.tactics.hint.text()) and not self.video.marking and not self.presenting)

    def _guide(self):
        out = [("하얀 곳", "카메라에 보인 곳이에요. 회색 바탕은 화면 밖이에요."),
               ("옅은 점", "잠깐 가려진 선수예요."),
               ("회색 점", "심판, 골키퍼, 경기장 밖 사람이라 수치에서 뺐어요. 선수라면 왼쪽 '선수'에서 팀을 골라 주세요."),
               ("A, B", "임시 이름이에요. 왼쪽 '선수'에서 등번호나 이름으로 고쳐요."),
               ("경로", "선수를 누르면 지나온 길이 모두 나와요.")]
        if float((self.result.doubt > 0.3).mean()) > 0.02:
            out.append(("주황색", "시간 막대의 이 구간은 위치가 부정확할 수 있어요. 그 근처에서 선을 한 번 더 맞춰 주세요."))
        if self.scene.auto_size and len([v for v in self.scene.marks.values() if self._enough(v)]) > 1:
            out.append(("경기장", f"추정한 크기는 약 {self.result.pitch.length:.0f}×{self.result.pitch.width:.0f}m예요."))
        return out

    def toggle_play(self):
        self.pause() if self.timer.isActive() else self.play()

    def play(self):
        if self.index >= self.clip.count - 1:
            self.show_frame(0)
        self.set_tool(None)
        self.timer.start()
        self._restart_clock()
        self.play_btn.setText("멈춤")
        self.play_btn.setIcon(icon("pause", "PLAY_INK"))

    def pause(self):
        if self.timer.isActive():
            self.sound.stop()
        self.timer.stop()
        self.play_btn.setText("재생")
        self.play_btn.setIcon(icon("play", "PLAY_INK"))

    def _restart_clock(self, *_):
        if self.timer.isActive():
            if self.sound_box.isChecked() and self.speed.currentData() == 1.0:
                self.sound.play(self.index / self.clip.fps)
            else:
                self.sound.stop()
        self.clock = (time.perf_counter(), self.index)

    def _tick(self):
        t0, i0 = self.clock
        rate = self.clip.fps * self.speed.currentData()
        exact, step = i0 + (time.perf_counter() - t0) * rate, rate / self.timer.rate()
        i = pace(exact, self.index, step)
        # 모니터가 영상보다 빠르면, 작전판의 선수는 영상 두 장 사이도 이어서 움직인다
        at = exact if step < 0.9 and i < self.clip.count - 1 else None
        stop = next((s for s in starts(self.notes) if self.index < s <= i), None)
        if stop is not None and self.drawer.hold.isChecked() and not self.video.marking:
            self.pause()
            self._grow_in(stop)
            self.show_frame(stop)
        elif i >= self.clip.count - 1:
            self.show_frame(self.clip.count - 1)
            self.pause()
        elif i != self.index:
            if stop is not None:
                self._grow_in(stop)
            self.show_frame(i, at)
        elif at is not None and self.result and not self.video.marking:
            v, b = self.video, self.board
            compose(SimpleNamespace(), b, self.result, at, self.look(), [n for n, _ in b.notes], self.clip.fps, self.clip.size, self.chosen_note)
            _, b.faint, b.faint_teams = self.last_faint
            b.update()

    def show_frame(self, i: int, at: float | None = None):
        """at: 작전판에 그릴 시점. 영상 두 장 사이일 수 있다. 없으면 i와 같다."""
        if not self.clip:
            return
        i = max(0, min(self.clip.count - 1, i))
        changed = i != self.index
        self.index = i
        self.video.frame, self.video.ready = self.ahead.frame(i)
        if self.timer.isActive():
            self.ahead.want(i + max(1, round(self.clip.fps * self.speed.currentData() / self.timer.rate())), self.video.fit())
        self.timeline.pos = i
        self.timeline.count = self.clip.count
        self.board_at = at
        fps = self.clip.fps
        self.clock_text.setText(f"{show_time(i / fps)} / {show_time((self.clip.count - 1) / fps)}")
        self.redraw()
        self.board_at = None
        if self.video.marking:
            if changed:
                self._sync_marks()
            self.solve_timer.start()

    # 선수 고치기 -----------------------------------------------------------
    def open_tab(self, k: int):
        if self.video.marking:
            self.set_mode(False)
        self.set_tab(k)

    def _sync_tabs(self):
        for n, b in enumerate((self.tab_tactics, self.tab_edit, self.tab_draw)):
            b.setChecked(not self.video.marking and n == self.tabs.currentIndex())
            b.setEnabled(self.result is not None and "board" not in self.jobs)
            b.setToolTip("작전판을 다 만들면 열려요." if "board" in self.jobs else self.tab_tips[n])
        self.team_btn.setEnabled(self.result is not None and not self.video.marking)

    def set_tab(self, k: int):
        self.editor.commit()
        if k != self.tabs.currentIndex():
            return crossfade(self.scroll.viewport(), lambda: self._set_tab(k), 140)
        self._set_tab(k)

    def _set_tab(self, k: int):
        self.tabs.setCurrentIndex(k)
        self._sync_tabs()
        for n in range(3):  # 보이지 않는 패널의 높이만큼 빈자리가 생기지 않게
            w = self.tabs.widget(n)
            if w:
                w.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred if n == k else QSizePolicy.Ignored)
        self.panel_name.setText(("전술", "선수", "그리기")[k])
        self._put_tool(None)
        self.chosen_note = None
        self.wait_for(None)

    def edit(self, fn) -> bool:
        """fn(선수단)으로 고치고, 되돌릴 수 있게 기억한 뒤 저장한다."""
        q, before = self.result.squad, (self.result.squad.copy(), self.notes)
        try:
            fn(q)
        except EditError as exc:
            self.result.squad = before[0]
            self.message = str(exc)
            self.redraw()
            return False
        self.notes = follow(self.notes, self._spot, q.tracks)
        self._edited(before)
        return True

    def _edited(self, before: tuple[Squad, list[Note]]):
        self.past = [*self.past[-60:], before]
        self.future.clear()
        self.message = ""
        self._after_change()

    def _after_change(self):
        q = self.result.squad
        if self.selected is not None and q.find(self.selected) is None:
            self.selected = None
        self._keep_players()
        self._keep("notes", lambda: self.scene.save_notes(self.notes))
        self.cut_soon()
        self.sync_teams()
        self.redraw()

    def _keep_players(self):
        self._keep("players", lambda: self.scene.save_players(self.result.squad))  # 다시 저장할 때는 그때의 것을

    def undo_edit(self):
        self._step_history(self.past, self.future)

    def redo_edit(self):
        self._step_history(self.future, self.past)

    def _step_history(self, source, other):
        if source and self.result and not self.video.marking:
            other.append((self.result.squad, self.notes))
            self.result.squad, self.notes = source.pop()
            self.pending, self.message = None, ""
            self._after_change()

    def sync_teams(self):
        if self.result and not unnamed(self.result.squad, self.result.colors):
            self.tactics.name_card.hide()  # 팀 설정에서 이름을 정한 경우
        if self.result and self.result.squad.ours is not None:
            self.ours_bar.hide()
        self.tactics.set_teams(self.result.squad)
        self.tactics.manual.setVisible(bool(self.result.squad.placed) or any(n.kind == MOVE for n in self.notes))
        self.editor.set_teams(self.result.squad)

    def wait_for(self, what):
        self.pending, self.message = what, ""
        self.board.placing = what == "place"
        if what:
            self.pause()
        self.redraw()

    def pick(self, who):
        if not self.result:
            return
        self.editor.commit()
        if self.pending == "place":
            return
        if self.pending in ("merge", "swap"):
            if who is not None and who != self.selected:
                self.partner(who)
            return
        placed = isinstance(self.result.squad.find(who), Placed) if who is not None else False
        self.selected = None if who == self.selected and not placed else who
        self.chosen_note = None
        self.message = ""
        self.redraw()

    def partner(self, who):
        me, i, fps, what = self.selected, self.index, self.clip.fps, self.pending
        if self.edit(lambda q: q.merge(me, who, fps) if what == "merge" else q.swap(me, who, i, fps)):
            self.wait_for(None)

    def split_here(self):
        new = []
        if self.edit(lambda q: new.append(q.split(self.selected, self.index, self.clip.fps))):
            self.selected = new[0]
            self.redraw()

    def remove_selected(self):
        who, self.selected = self.selected, None
        self.edit(lambda q: q.remove(who))

    def start_place(self, team):
        self.place_team = team
        self.wait_for("place")

    def place_at(self, x, y):
        new = []
        self.edit(lambda q: new.append(q.place(self.place_team, self.index, (x, y))))
        self.selected = new[0]
        self.wait_for(None)

    def drag_point(self, who, x, y, done):
        """점을 끄는 동안은 화면만 바꾸고, 놓을 때 한 번만 저장한다."""
        if self.before_drag is None:
            if done:
                return  # 움직이지 않고 누르기만 함
            self.before_drag = (self.result.squad.copy(), self.notes)
        self.pause()
        self.result.squad.move(who, self.index, (x, y))
        if done:
            before, self.before_drag = self.before_drag, None
            self._edited(before)
        else:
            self.redraw()

    def team_settings(self):
        self.pause()
        d = TeamDialog(self.result.squad, [team_color(self.result, k).name() for k in (0, 1)], self, self._attack())
        if d.exec():
            self.edit(d.apply)
            self._keep_names()

    # 팀 이름: 영상마다 한 번만 묻고 기억한다 --------------------------------------
    @property
    def _names_at(self):
        try:
            key = field_key(self.scene.source)
        except OSError:  # 원래 영상 파일을 옮기거나 지웠다
            key = self.scene.source
        return self.scene.folder.parent.parent / "팀이름.json", key

    def _recall_names(self):
        q = self.result.squad
        colors = self.result.colors
        if q.ours is None:
            q.set_ours(recall_ours(*self._names_at, colors), self._attack())
            if q.ours is not None:
                self._keep_players()
        self._recall_only_names(q, colors)
        if q.ours is None and not self.presenting:
            self.ours_bar.ask([t.name for t in q.teams], [team_color(self.result, k).name() for k in (0, 1)])

    def _attack(self) -> str:
        """주요 장면을 찾을 때 고른, 이 장면에서 우리 팀이 공격하는 쪽. 모르면 빈 글"""
        file, key = self._names_at
        f = Field.load(file.parent / "경기장" / key)
        return attack_at(f.attack, f.switch, self.scene.start, self.scene.end) if f else ""

    def choose_ours(self, team: int):
        self.edit(lambda q: (q.set_ours(team, self._attack()), setattr(q, "edited", True)))
        self._keep_names()

    def _recall_only_names(self, q, colors):
        if not unnamed(q, colors):
            fill(q, colors)
            return self.tactics.name_card.hide()
        old = recall(*self._names_at, colors)
        fill(q, colors)
        if old:
            for t, name in zip(q.teams, old):
                t.name = name
            fill(q, colors)
            self._keep_players()
            self.sync_teams()
        else:
            self.tactics.name_card.ask([team_color(self.result, k).name() for k in (0, 1)])

    def _keep_names(self, sure=False):
        self._keep("names", lambda: remember(*self._names_at, self.result.squad, self.result.colors, sure))

    def name_teams(self, a, b):
        def put(q):
            q.teams[0].name, q.teams[1].name = a, b
            q.edited = True

        self.edit(put)
        for pick, t in zip(self.ours_bar.picks, self.result.squad.teams):
            pick.setText(t.name)
        self._keep_names(sure=True)

    # 화살표·구역·메모 --------------------------------------------------------
    def _put_tool(self, kind):
        self.tool = self.video.tool = self.board.tool = kind
        self.video.notes_live = self.board.notes_live = self.presenting or self.tab_draw.isChecked()
        self.drawer.set_tool(kind)
        self.draw_hint()

    def set_tool(self, kind):
        if kind == self.tool:
            return
        self._put_tool(kind)
        if kind:
            self.pause()
            self.chosen_note = self.selected = None
        self.redraw()

    def draw_hint(self, text=""):
        self.drawer.hint.setText(text or {
            None: "도구를 고르고 영상이나 작전판에 그려요. 그린 그림은 눌러서 고르고, 끌어서 옮겨요.",
            MOVE: "옮길 선수를 누른 채 원하는 자리까지 끌어 주세요. 영상과 작전판 어느 쪽에서 옮겨도 함께 바뀌어요.",
            TEXT: "글을 넣을 곳을 눌러 주세요."}.get(self.tool, "시작할 곳을 누른 채 끝날 곳까지 끌어 주세요. 다 그렸으면 도구를 한 번 더 눌러 끄세요."))

    def _note_end(self, start: int) -> int:
        last = self.clip.count - 1
        return min(last, start + round(min(self.drawer.seconds.currentData() * self.clip.fps, last)))

    def draw(self, a, b, done):
        note = Note(next_id(self.notes), self.tool, a, b, self.index, self._note_end(self.index), self.drawer.color)
        if note.kind == TEXT:
            self._put_tool(None)
            QTimer.singleShot(0, lambda: self._write(note))
            return
        self.draft = note if note.big_enough and not done else None
        if done and note.big_enough:
            self.set_notes([*self.notes, note])
        else:
            self.redraw()

    def _write(self, note: Note):
        text = self.ask_text("")
        if text and self.scene:
            self.set_notes([*self.notes, replace(note, text=text)])
            self.pick_note(note.id)

    def ask_text(self, old: str) -> str:
        d = QInputDialog(self)
        d.setWindowTitle("메모")
        d.setLabelText("화면에 넣을 글을 적어 주세요.")
        d.setTextValue(old)
        d.setOkButtonText("넣기")
        d.setCancelButtonText("취소")
        d.resize(420, 140)
        return d.textValue().strip()[:80] if d.exec() else ""

    def rewrite_note(self):
        old = next(n for n in self.notes if n.id == self.chosen_note)
        text = self.ask_text(old.text)
        if text:
            self.change_note(text=text)

    def set_notes(self, notes: list[Note]):
        before = (self.result.squad.copy(), self.notes)
        self.notes = notes
        self._edited(before)

    def pick_note(self, who):
        self.pause()
        self.chosen_note, self.selected = who, None
        self.redraw()

    def change_note(self, **changes):
        """고른 그림이 있으면 바꾼다. 값이 함수면 시작 시점을 넣어 계산한다."""
        if self.chosen_note is not None:
            self.set_notes([replace(n, **{k: v(n.start) if callable(v) else v for k, v in changes.items()})
                            if n.id == self.chosen_note else n for n in self.notes])

    def remove_note(self):
        if self.chosen_note is not None:
            self.set_notes([n for n in self.notes if n.id != self.chosen_note])

    def move_note(self, who, dx, dy, done):
        if self.before_move is None:
            if done:
                return  # 누르기만 함
            self.before_move = self.notes
        self.notes = [n.moved(dx, dy) if n.id == who else n for n in self.before_move]
        if done:
            before, self.before_move = self.before_move, None
            self._edited((self.result.squad.copy(), before))
        else:
            self.redraw()

    # 선수 옮기기: 작전판과 영상이 같은 경기장 자리(미터)를 함께 쓴다 -------------------
    def _spot(self, t, i: int):
        """장면 i에 선수 t가 실제로 있던 자리"""
        now = t.at(last_seen(self.result.squad.tracks, i, self.clip.fps))
        return None if now is None else now[0]

    def lift(self, who):
        self.pause()
        old = moves_at(self.notes, self.index).get(who)
        self.chosen_note, self.selected = old.id if old else None, None
        self.redraw()
        t = self.result.squad.find(who)
        if old is None and t is not None and not isinstance(t, Placed) and (at := self._spot(t, self.index)) is not None:
            at = tuple(map(float, at))
            self.cut_soon(Note(0, MOVE, at, at, self.index, self.index, who=who))  # 끄는 동안 미리 오려 둔다

    def cut_soon(self, *extra):
        """옮긴 선수를 영상에서 오린다. 첫 선수는 4초쯤, 같은 순간의 다음 선수는 1초쯤 걸려 뒤에서 하고, 다 되면 화면에 나타난다.

        다 오렸으면 원래 자리를 투명하게 할 배경을 한 조각씩 만든다.
        """
        r, have = self.result, self.video.cuts
        moves = [n for n in [*extra, *self.notes] if n.kind == MOVE]
        todo = [n for n in moves if cut_key(n) not in have]
        if r is None or "cut" in self.jobs:
            return
        if not todo:
            return self._plate_soon(moves)
        memo, path, copy = self.cut_memo, self.scene.clip, replace(r, squad=r.squad.copy())
        now = todo[0].start
        todo.sort(key=lambda n: n.start != now)  # 지금 옮기는 순간의 선수부터

        def work(job):
            clip = Clip(path)
            try:
                return {cut_key(n): cut_note(clip, copy, n, lambda: job.cancelled, memo) for n in todo if not job.cancelled}
            finally:
                clip.close()

        def done(cuts):
            have.update(cuts)
            self.video.update()
            self.cut_soon()

        self._launch("cut", work, done, lambda m: have.update({cut_key(n): None for n in todo}))

    def _plate_soon(self, moves):
        have, path, memo = self.video.plates, self.scene.clip, self.cut_memo
        todo = missing(moves, have, len(self.result.cams), self.clip.fps)
        if not todo:
            return
        at = self.index
        n, k = min(todo, key=lambda x: (not x[0].visible(at), part_at(x[0], at, self.clip.fps) > x[1]))  # 지금 보는 곳부터
        copy = replace(self.result, squad=self.result.squad.copy())

        def work(job):
            clip = Clip(path)
            try:
                return plate(clip, copy, n, k, lambda: job.cancelled, memo)
            finally:
                clip.close()

        def done(got):
            have[(*cut_key(n), k)] = got
            self.video.update()
            self.cut_soon()

        self._launch("cut", work, done, lambda m: done(None))

    def carry(self, who, x, y, done):
        """선수를 끄는 동안은 화면만 바꾸고, 놓을 때 한 번만 저장한다. 제자리 가까이 놓으면 옮긴 것을 없앤다."""
        t = self.result.squad.find(who)
        if t is None or isinstance(t, Placed):
            return self.drag_point(who, x, y, done) if t else None
        if self.before_move is None:
            self.before_move = self.notes
        base, i = self.before_move, self.index
        old, at = moves_at(base, i).get(who), self._spot(t, i)
        if old:
            n = replace(old, b=(x, y))
        elif at is None:
            self.before_move = None
            return
        else:
            later = min((m.start for m in base if m.who == who and m.start > i), default=self.clip.count)
            n = Note(next_id(base), MOVE, tuple(map(float, at)), (x, y), i, min(self._note_end(i), later - 1), self.drawer.color, who=who)
        rest = [m for m in base if m.id != n.id]
        back = done and at is not None and np.hypot(at[0] - x, at[1] - y) < SMALLEST
        self.notes, self.chosen_note = rest if back else [*rest, n], n.id
        if done:
            self.before_move = None
            self._edited((self.result.squad.copy(), base))
        else:
            self.redraw()

    def go_note(self, way: int):
        at = [s for s in starts(self.notes) if (s > self.index if way > 0 else s < self.index)]
        self.pause()
        if at:
            self._grow_in(at[0] if way > 0 else at[-1])
            self.show_frame(at[0] if way > 0 else at[-1])

    def _grow_in(self, start: int):
        """start에 나오는 그림이 뻗어 나가듯 나타나게 한다."""
        self.growing = {n.id for n in self.notes if n.start == start}
        self.grow.put(0.0)
        self.grow.to(1.0)

    def _glided(self):
        self._put_levels()
        self.video.update()
        self.board.update()

    def _put_levels(self):
        v, b = self.video, self.board
        v.focus = b.focus = self.focus.value
        v.spot_level = self.spot.value
        v.grown = b.grown = {k: self.grow.value for k in self.growing} if self.grow.value < 1 else {}

    # 발표 모드 -------------------------------------------------------------
    def present(self, on: bool):
        if on == self.presenting or (on and (self.result is None or self.video.marking)):
            return
        self.editor.commit()
        if on:
            self.wait_for(None)
            self.sizes = self.split.sizes()
        was_drawing = self.tab_draw.isChecked()
        self.presenting = on
        for w in (self.top, self.head, self.scroll, self.lines_box):
            w.setVisible(not on)
        self._show_hint()
        self.ours_bar.hide()
        self.center_box.setContentsMargins(*((16, 16, 8, 16) if on else (20, 12, 20, 10)))
        self.right.layout().setContentsMargins(*((8, 16, 16, 16) if on else (0, 0, 0, 0)))
        theme.stage(on)
        recolour()
        self._place()
        for w in (self.present_box, self.arrange, self.leave_btn):
            w.setVisible(on)
        if on:
            self.drawer.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)  # 다른 탭을 볼 때 접어 둔 높이를 되돌린다
            self.present_box.layout().addWidget(self.drawer)
        else:
            self.tabs.addWidget(self.drawer)
            self.set_tab(2 if was_drawing else self.tabs.currentIndex())
        self.drawer.set_presenting(on)
        self.board.setFocus()
        if on:  # 끝낼 때는 탭이 알아서 보이고 숨긴다. 여기서 켜면 다른 탭 위에 겹친다
            self.drawer.show()
        self._put_tool(None)
        self._arrange()
        self.presenting_changed.emit(on)
        self.redraw()

    def _arrange(self, *_):
        what = self.arrange.currentData() if self.presenting else "both"
        self.main_slot.parentWidget().setVisible(what != "board")
        self.right.setVisible(what != "video")
        if not self.presenting:
            self.split.setSizes(self.sizes)
        elif what == "both":
            w = self.width()
            self.split.setSizes([round(w * 0.5), round(w * 0.5)])

    def resizeEvent(self, _):
        if self.presenting and self.arrange.currentData() == "both":
            QTimer.singleShot(0, self._arrange)

    def escape(self):
        if self.tool:
            self.set_tool(None)
        elif self.presenting:
            self.present(False)
        else:
            self.wait_for(None)

    # 영상으로 저장 ----------------------------------------------------------
    def _sync_buttons(self):
        ready = self.result is not None and not self.video.marking
        self.present_btn.setEnabled(ready)
        self.save_btn.setEnabled(ready and "export" not in self.jobs and "board" not in self.jobs)

    def ask_save(self):
        """화면 구성과 저장할 곳을 묻는다. 취소하면 None"""
        d = ExportDialog(len(self.notes), self.sound.pcm is not None, self)
        if not d.exec():
            return None
        folder = Path(QStandardPaths.writableLocation(QStandardPaths.MoviesLocation) or Path.home())
        name = re.sub(r'[\\/:*?"<>|\s]+', " ", self.scene.title).strip(" .")[:50] or "장면"
        path, _ = QFileDialog.getSaveFileName(self, "저장할 곳", str(folder / f"{name} 전술분석.mp4"), "영상 파일 (*.mp4)")
        if not path:
            return None
        return Path(path if path.lower().endswith(".mp4") else path + ".mp4"), d.options()

    def save_video(self):
        self.pause()
        self.editor.commit()
        chosen = self.ask_save()
        if not chosen:
            return
        dest, opt = chosen
        r = replace(self.result, squad=self.result.squad.copy())
        source, look, notes = self.scene.clip, self.look(), list(self.notes)
        began = time.time()

        def work(job):
            def tell(p):
                left = (time.time() - began) * (1 - p) / p
                job.progress.emit(p, f"영상을 저장하는 중 {int(p * 100)}%, "
                                  + (f"{round(left / 60)}분쯤 남았어요" if left > 50 else "1분 안에 끝나요"))
            return export(source, dest, r, look, notes, opt, tell, lambda: job.cancelled)

        def over(text):
            self.stop_save.hide()
            self._status(text, -1)
            self._sync_marks()

        self._launch("export", work, lambda out: (over(""), self.saved(out)), over)
        self._status("영상을 저장하는 중", None)
        self.stop_save.show()
        self._sync_marks()

    def cancel_save(self):
        job = self.jobs.pop("export", None)
        if job:
            job.cancel()
            self.leaving.append(job)
        self.stop_save.hide()
        self._status("")
        self._sync_marks()

    def saved(self, path: Path):
        box = QMessageBox(QMessageBox.Information, "저장했어요", f"{path.name}\n({path.stat().st_size / 1e6:.0f}MB)", parent=self)
        see = box.addButton("영상 보기", QMessageBox.AcceptRole)
        folder = box.addButton("폴더 열기", QMessageBox.ActionRole)
        box.addButton("닫기", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() in (see, folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path if box.clickedButton() is see else path.parent)))

    # 그리기 ---------------------------------------------------------------
    def redraw(self):
        if not self.clip:
            return
        v, b, i = self.video, self.board, self.index
        self.timeline.spans, self.timeline.keys, self.timeline.notes = [], [], []
        if v.marking:
            v.marks = self.scene.marks.get(i, [])
            v.cam = self.preview[i][0] if i in self.preview else None
            v.show_lines, v.notes, b.notes = True, [], []
        else:
            self._draw_result(self.result, i)
        v.set_frame(v.frame)
        b.update()
        self.timeline.update()

    def look(self) -> Look:
        t = self.tactics
        return Look(t.trail.currentData(), t.hull.isChecked(), t.box.isChecked(), t.line.isChecked(), t.space.isChecked(),
                    t.manual.isChecked(), t.who.currentData(), self.lines_box.isChecked(), self.selected, t.ink.currentData(),
                    # 번호를 고치거나 그림을 그릴 때는 다른 선수도 보여야 한다
                    self.presenting or self.tabs.currentWidget() is t)

    def _draw_result(self, r: Result, i: int):
        q, line, last = r.squad, self.timeline, self.clip.count - 1
        note = next((n for n in self.notes if n.id == self.chosen_note and n.visible(i)), None)
        if note is None:
            self.chosen_note = None
        shown = [*self.notes, *([self.draft] if self.draft else [])]
        teams = compose(self.video, self.board, r, i, self.look(), shown, self.clip.fps, self.clip.size, self.chosen_note)
        if self.board_at is not None:
            compose(SimpleNamespace(), self.board, r, self.board_at, self.look(), shown, self.clip.fps, self.clip.size, self.chosen_note)
        v, b = self.video, self.board
        on = bool(v.faint or b.faint)
        if on:
            self.last_faint = v.faint, b.faint, b.faint_teams
        v.faint, b.faint, b.faint_teams = self.last_faint  # 풀릴 때도 부드럽게 돌아오도록 앞의 것을 쥐고 있는다
        self.spot.to(float(v.spot is not None))
        self.last_spot = v.spot = v.spot or self.last_spot
        self.focus.to(float(on))
        self._put_levels()
        name_of = lambda who: called(q.find(who))
        for k, (seen, hidden, placed, m) in enumerate(teams if not self.presenting else ()):  # 발표 중에는 표가 보이지 않는다
            self.tactics.show_team(k, team_color(r, k).name(), q.teams[k], seen, hidden, placed, m, name_of)
        line.notes = [(n.color, n.start, min(n.end, last)) for n in self.notes]
        self.drawer.show_note(note, self.clip.fps, last)
        for w in (self.prev_note, self.next_note):
            w.setVisible(bool(self.notes))
        t = q.find(self.selected) if self.selected is not None else None
        if isinstance(t, Placed):
            line.spans = [(team_color(r, t.team), t.start, last if t.end is None else t.end)]
            line.keys = sorted(t.keys)
        elif t is not None:
            cuts = np.flatnonzero(np.diff(t.frames) > MAX_STEP) + 1
            line.spans = [(team_color(r, t.team), int(f[0]), int(f[-1])) for f in np.split(t.frames, cuts)]
        p = q.find(self.selected) if self.selected is not None else None
        choices = []
        if self.pending == "merge":
            for who, dt, far in q.suggest(self.selected, self.clip.fps):
                when = "바로 이어서" if abs(dt) < 0.3 else f"{abs(dt):.0f}초 {'뒤' if dt > 0 else '앞'}"
                choices.append((who, f"{called(q.find(who))} ({when}, {far:.0f}m 옆)"))
        if not self.timer.isActive() or self.editor.player is not p:
            self.editor.show_player(p, self.pending, choices, self.message, *(("", None, "") if p is None else (called(p), team_color(r, p.team), player_label(p))))
        self.undo_btn.setEnabled(bool(self.past))
        self.redo_btn.setEnabled(bool(self.future))

