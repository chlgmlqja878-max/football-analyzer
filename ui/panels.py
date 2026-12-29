"""작전판 아래의 패널: 전술 보기, 선수 고치기, 그리기."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QBoxLayout, QComboBox, QDialog, QDialogButtonBox, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QToolButton, QVBoxLayout, QWidget)

from core.notes import ARROW, COLORS, MOVE, PASS, TEXT, ZONE
from core.edit import Placed, Squad
from core.metrics import FEW
from core.names import by_color

from .common import InfoButton, Switch, Text, icon, mode_button, tabular
from .theme import C
from .views import contrast, lifted, text_on


def _row(*widgets, stretch=True) -> QHBoxLayout:
    h = QHBoxLayout(spacing=8)
    for w in widgets:
        h.addWidget(w)
    if stretch:
        h.addStretch()
    return h


def nav_button(name, text, checkable=False, tip="", width=72, height=58) -> QToolButton:
    """위에 아이콘, 아래에 글이 있는 도구 버튼"""
    b = QToolButton(objectName="nav", text=text, checkable=checkable, toolTip=tip, icon=icon(name, on="MARK_INK"),
                    toolButtonStyle=Qt.ToolButtonTextUnderIcon)
    b.setIconSize(QSize(22, 22))
    b.setFixedSize(width, height)
    return b


class Slot(QWidget):
    """화면 하나가 들어가는 자리. ratio(너비÷높이)가 있으면 높이를 너비에 맞춘다."""

    def __init__(self, ratio):
        super().__init__()
        self.ratio, self.view = ratio, None
        self.resize(340, 200)  # 창이 뜨기 전의 임시 크기. 크면 창 전체의 최소 높이가 커진다
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)

    def hold(self, view, ratio=None):
        self.ratio, self.view = ratio, view
        if view.parentWidget() is not self:
            self.layout().addWidget(view)
            view.show()
        self._fit()

    def _fit(self):
        if self.ratio:
            self.setFixedHeight(max(120, round(self.width() / self.ratio)))
        else:
            self.setMinimumHeight(200)
            self.setMaximumHeight(16777215)

    def resizeEvent(self, _):
        if self.ratio:  # 크기를 정하는 도중에 높이를 바꾸면 안쪽 화면이 옛 크기로 남는다
            QTimer.singleShot(0, self._fit)


class NameCard(QFrame):
    """처음 만든 작전판에서 두 팀의 이름을 한 번 묻는다. 수치와 표시 고르기를 밀어내지 않게 패널 아래쪽에 둔다."""
    named = Signal(str, str)

    def __init__(self):
        super().__init__(visible=False)
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(8)
        g.addWidget(QFrame(objectName="rule"), 0, 0, 1, 2)
        g.addWidget(QLabel("두 팀의 이름을 적어 주세요", objectName="h3"), 1, 0, 1, 2)
        self.dots, self.names = [QLabel(), QLabel()], [QLineEdit(maxLength=16) for _ in (0, 1)]
        for k, n in enumerate(self.names):
            n.returnPressed.connect(self.send)
            g.addWidget(self.dots[k], k + 2, 0)
            g.addWidget(n, k + 2, 1)
        g.addWidget(Text("같은 영상의 다른 장면에도 이어 써요.", objectName="small"), 4, 0, 1, 2)
        ok, later = QPushButton("이름 넣기"), QPushButton("나중에", objectName="quiet")
        ok.clicked.connect(self.send)
        later.clicked.connect(self.hide)
        row = _row(ok, later)
        g.addLayout(row, 5, 0, 1, 2)
        g.setColumnStretch(1, 1)

    def retheme(self):
        for d, c in zip(self.dots, self.colors):
            d.setText(dot(c))

    colors = ()

    def ask(self, colors):
        self.colors = colors
        self.auto = by_color([QColor(c).getRgb()[:3] for c in colors])
        for d, n, c, name in zip(self.dots, self.names, colors, self.auto):
            d.setText(dot(c))
            n.clear()
            n.setPlaceholderText(name)
            n.setAccessibleName(f"{name}의 이름")
        self.show()

    def send(self):
        a, b = (n.text().strip() for n in self.names)
        if a or b:
            self.named.emit(a or self.auto[0], b or self.auto[1])
            self.hide()


class OursBar(QFrame):
    """추천 목록의 '우리 팀 공격'과 작전판의 '빨간 팀'을 잇는다. 영상마다 한 번만 묻고, 누르면 사라진다."""
    chosen = Signal(int)

    def __init__(self):
        super().__init__(objectName="card", visible=False)
        h = QHBoxLayout(self)
        h.setContentsMargins(16, 8, 10, 8)
        h.setSpacing(8)
        h.addWidget(QLabel("우리 팀은 어느 팀인가요?", objectName="h3"))
        self.picks = [QPushButton(), QPushButton()]
        for k, b in enumerate(self.picks):
            b.clicked.connect(lambda _=False, n=k: self.chosen.emit(n))
            h.addWidget(b)
        h.addStretch()
        later = QPushButton("나중에", objectName="quiet", toolTip="왼쪽 '팀 설정'에서 언제든 고를 수 있어요.")
        later.clicked.connect(self.hide)
        h.addWidget(later)

    def ask(self, names, colors):
        for b, name, c in zip(self.picks, names, colors):
            pic = QPixmap(32, 32)
            pic.fill(Qt.transparent)
            p = QPainter(pic)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor(C.EDGE), 2))
            p.setBrush(QColor(c))
            p.drawEllipse(4, 4, 24, 24)
            p.end()
            b.setIcon(QIcon(pic))
            b.setText(name)
        self.show()


class TacticsPanel(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        self.name_card = NameCard()
        self.team_text = [QLabel("", textFormat=Qt.RichText) for _ in (0, 1)]  # 장면 이름 옆에 놓인다
        table = QGridLayout()
        table.setHorizontalSpacing(12)
        table.setVerticalSpacing(4)
        self.names = [QLabel("", textFormat=Qt.RichText, alignment=Qt.AlignRight | Qt.AlignVCenter) for _ in (0, 1)]
        self.cells, self.tips = {}, []
        self.info = InfoButton("숫자 읽는 법", lambda: [
            ("", "거리는 추정값이고, 화면에 보이는 선수만 재요."),
            ("이상", "안 보이는 선수가 있어 실제로는 더 넓을 수 있어요."),
            ("쯤", "안 보이는 선수가 있어 실제로는 더 좁거나 넓을 수 있어요."),
            ("화면 밖", "맨 뒤 선수가 안 보일 수 있어 재지 않았어요.")])
        table.addWidget(self.info, 0, 0, Qt.AlignLeft)
        for k in (0, 1):
            table.addWidget(self.names[k], 0, k + 1)
        for n, (key, name, tip) in enumerate((("width", "폭", "경기장 너비 쪽으로 퍼진 거리"), ("depth", "깊이", "골대 방향으로 퍼진 거리"),
                                              ("spacing", "선수 간격", "보이는 가까운 동료까지 평균"),
                                              ("line", "수비 라인", "골라인에서 맨 뒤 선수까지"))):
            self.tips.append((QLabel(textFormat=Qt.RichText), name, tip))
            table.addWidget(self.tips[-1][0], n + 1, 0)
            table.setRowMinimumHeight(n + 1, 42)  # 숫자가 글로 바뀌어도 표가 움직이지 않게
            for k in (0, 1):
                self.cells[key, k] = tabular(QLabel("", objectName="num", alignment=Qt.AlignRight | Qt.AlignVCenter))
                table.addWidget(self.cells[key, k], n + 1, k + 1)
        for c in (1, 2):
            table.setColumnStretch(c, 1)
        v.addLayout(table)
        v.addWidget(QFrame(objectName="rule"))
        v.addWidget(QLabel("작전판에 표시할 것", objectName="h3"))
        self.hull, self.box = Switch("팀 모양"), Switch("폭과 깊이", checked=True)
        self.line, self.space = Switch("수비 라인"), Switch("선수 간격")
        self.hull.setToolTip("바깥쪽 선수들을 이어 팀이 차지한 공간을 보여줘요.")
        self.box.setToolTip("작전판 가장자리에 자처럼 거리를 적어요.")
        self.line.setToolTip("자기 골대에 가장 가까운 선수의 위치예요. 맨 뒤 선수가 화면 밖일 수 있으면 그리지 않아요.\n골키퍼는 선수 고치기에서 골키퍼로 바꿔야 계산에서 빠져요.")
        self.space.setToolTip("가장 가까운 동료까지의 거리예요.")
        self.hull.setChecked(True)
        self.line.setChecked(True)
        show = QGridLayout()
        show.setVerticalSpacing(0)
        for n, b in enumerate((self.hull, self.box, self.line, self.space)):
            show.addWidget(b, n // 2, n % 2)
        v.addLayout(show)
        self.who = QComboBox(accessibleName="보여줄 팀")
        self.trail = QComboBox(accessibleName="지나온 길")
        for name, s in (("경로 3초", 3.0), ("경로 6초", 6.0), ("경로 전체", 1e9), ("경로 숨기기", 0.0)):
            self.trail.addItem(name, s)
        pick = QHBoxLayout(spacing=8)
        pick.addWidget(self.who, 1)
        pick.addWidget(self.trail, 1)
        v.addLayout(pick)
        self.ink = QComboBox(accessibleName="영상 위 선의 진하기", toolTip="영상 위에 겹치는 팀 모양, 라인, 경로의 진하기예요. 저장하는 영상에도 똑같이 들어가요.")
        for name, k in (("연하게", 1.0), ("진하게", 1.8), ("끄기", 0.0)):
            self.ink.addItem(name, k)
        row = QHBoxLayout(spacing=8)
        row.addWidget(QLabel("영상 위 선"), 1)
        row.addWidget(self.ink, 1)
        v.addLayout(row)
        self.manual = Switch("놓은 점과 옮긴 자리도 계산에 넣기")
        v.addWidget(self.manual)
        v.addWidget(self.name_card)
        self.keys = QPushButton("단축키 보기", objectName="text")
        v.addWidget(self.keys, 0, Qt.AlignLeft)
        self.hint = Text(objectName="dim")  # 큰 화면 아래에 놓인다
        self.retheme()
        v.addStretch()
        for b in (self.hull, self.box, self.line, self.space, self.manual):
            b.toggled.connect(lambda _: self.changed.emit())
        for c in (self.who, self.trail, self.ink):
            c.currentIndexChanged.connect(lambda _: self.changed.emit())

    def retheme(self):
        for label, name, tip in self.tips:
            label.setText(f"{name}<br>{_small(tip)}")

    def set_teams(self, squad: Squad):
        self.manual.setVisible(bool(squad.placed))
        now = max(0, self.who.currentIndex())
        self.who.blockSignals(True)
        self.who.clear()
        self.who.addItem("두 팀 모두", (0, 1))
        for k in (0, 1):
            self.who.addItem(f"{squad.teams[k].name}만", (k,))
        self.who.setCurrentIndex(now)
        self.who.blockSignals(False)

    def show_team(self, k, color, team, seen, hidden, placed, shape, name_of=str):
        extra = [x for x in (f"가려진 {hidden}명 포함" if hidden else "", f"놓은 점 {placed}개 포함" if placed else "") if x]
        text = f"{dot(color)} <b>{_safe(team.name)}</b>{_safe(team.about)} &nbsp;보이는 {seen + hidden}명"
        if placed:
            text = text.replace(f"보이는 {seen + hidden}명", f"{seen + hidden + placed}명")
        if extra:
            text += f" <span style='color:{C.DIM}'>({', '.join(extra)})</span>"
        self.team_text[k].setText(text)
        self.names[k].setText(f"{dot(color)} <b>{_safe(team.name)}</b>")
        for key in ("width", "depth", "spacing", "line"):
            cell, why = self.cells[key, k], ""
            if shape is None:
                n = seen + hidden
                text, why = _small(f"{n}명만 보임" if n else "안 보임"), "두 명 이상 보여야 잴 수 있어요."
            elif key == "line" and not shape.line_known:
                text, why = _small("화면 밖"), "맨 뒤 선수가 화면 밖에 있을 수 있어 재지 않았어요."
                if shape.missing is not None:
                    why = f"{name_of(shape.missing)}: 더 뒤에 있다가 화면을 벗어났어요. 그래서 재지 않았어요.\n골키퍼라면 왼쪽 '선수'에서 골키퍼로 바꿔 주세요."
            elif key != "line" and not shape.enough:
                text, why = _small(f"{shape.n}명만 보임"), f"골키퍼를 뺀 선수가 {FEW}명보다 적게 보여 팀의 수치로 재지 않았어요."
            else:
                text = f"{getattr(shape, key):.0f}m" + _small("" if key == "line" else shape.about if key == "spacing" else shape.more)
            cell.setText(text)
            cell.setToolTip(why)


def _small(text: str) -> str:
    return f"<span style='font-family:Pretendard JP; font-size:13px; font-weight:400; color:{C.DIM}'>{text.replace(' ', '&nbsp;')}</span>" if text else ""


def dot(color: str) -> str:
    """팀 색 동그라미. 흰 바탕의 밝은 색은 빈 동그라미로, 어두운 바탕의 짙은 색은 조금 밝혀 보이게 한다."""
    if C.dark:
        return f"<span style='color:{lifted(color, 2.2).name()}'>●</span>"
    return f"<span style='color:{C.INK}'>○</span>" if contrast(color, C.PANEL) < 1.7 else f"<span style='color:{color}'>●</span>"


def _safe(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;")


class StoryButton(QPushButton):
    """할 일 아래에, 언제 쓰는지를 작게 적은 줄 단추"""

    def __init__(self, text, when, picture):
        super().__init__(text, objectName="row", icon=picture, accessibleDescription=when)
        self.when = QLabel(when, self, objectName="small", wordWrap=True)
        self.when.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.tall = 0  # 설명 글의 높이

    def resizeEvent(self, e):
        super().resizeEvent(e)
        w = self.width() - 30
        tall = self.when.heightForWidth(w)
        self.when.setGeometry(26, self.height() - tall - 11, w, tall)
        if tall != self.tall:  # 설명이 두 줄이 되면 그만큼 높아진다
            self.tall = tall
            self.setStyleSheet(f"QPushButton {{ padding-bottom: {tall + 13}px; }}")


class PlayerPanel(QWidget):
    renamed = Signal(str)
    team_set = Signal(int, bool)
    merge = Signal()
    swap = Signal()
    split = Signal()
    remove = Signal()
    joined = Signal(int)
    place = Signal(int)
    from_here = Signal()
    until_here = Signal()
    cancel = Signal()

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(14)
        self.badge = QLabel("", alignment=Qt.AlignCenter)
        self.badge.setFixedHeight(44)
        self.head = Text(minimumHeight=44)
        who = QHBoxLayout(spacing=12)
        who.addWidget(self.badge, 0, Qt.AlignTop)
        who.addWidget(self.head, 1)
        v.addLayout(who)
        self.name = QLineEdit(placeholderText="예: 15, 김민수", maxLength=12)
        self.name.setAccessibleName("이름이나 등번호")
        self.team = QComboBox(accessibleName="팀")
        self.who_row = QWidget()
        r = QGridLayout()
        r.setContentsMargins(0, 0, 0, 0)
        r.setVerticalSpacing(5)
        for c, (text, w) in enumerate((("이름이나 등번호", self.name), ("팀", self.team))):
            r.addWidget(QLabel(text, objectName="h3"), 0, c)
            r.addWidget(w, 1, c)
            r.setColumnStretch(c, 1)
        self.who_row.setLayout(r)
        v.addWidget(self.who_row)

        def button(text, signal, when, name):
            b = StoryButton(text, when, icon(name))
            b.clicked.connect(lambda: signal.emit())
            return b

        self.b_merge = button("같은 선수와 합치기", self.merge, "한 선수인데 앞뒤로 이름표가 다를 때", "merge")
        self.b_swap = button("다른 선수와 맞바꾸기", self.swap, "두 선수가 스친 뒤 이름표가 서로 바뀌었을 때, 바뀐 장면에서", "swap")
        self.b_split = button("여기서부터 다른 선수로 나누기", self.split, "이름표가 도중에 다른 선수로 바뀔 때, 바뀐 장면에서", "split")
        self.b_from = button("여기부터 보이기", self.from_here, "지금 장면 앞에서는 이 점을 숨겨요", "from")
        self.b_until = button("여기까지만 보이기", self.until_here, "지금 장면 뒤에서는 이 점을 숨겨요", "until")
        self.b_remove = button("작전판에서 지우기", self.remove, "선수가 아닌 것을 잘못 찾았을 때", "trash")
        self.actions = QWidget()
        r = QVBoxLayout(spacing=0)
        r.setContentsMargins(0, 0, 0, 0)
        self.ask = QLabel("선수가 잘못 이어졌나요?", objectName="h3", minimumHeight=30)
        for w in (self.ask, self.b_merge, self.b_swap, self.b_split, self.b_from, self.b_until, self.b_remove):
            r.addWidget(w)
        self.actions.setLayout(r)
        v.addWidget(self.actions)

        self.choices = QWidget()
        self.choice_row = QVBoxLayout(self.choices, spacing=8)
        self.choice_row.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.choices)

        self.b_place = QPushButton("화면 밖 선수 놓기", icon=icon("place"))
        self.b_place.setToolTip("카메라에 안 잡힌 선수를 작전판에 직접 놓아요. 네모로 표시돼요.")
        self.place_team = QComboBox()
        self.place_row = QWidget()
        r = _row(self.b_place, self.place_team)
        r.setContentsMargins(0, 0, 0, 0)
        self.place_row.setLayout(r)
        v.addWidget(self.place_row)
        v.addStretch()

        self.name.editingFinished.connect(self.commit)
        self.name.returnPressed.connect(self.name.clearFocus)
        self.team.activated.connect(lambda _: self.team_set.emit(*self.team.currentData()))
        self.b_place.clicked.connect(lambda: self.place.emit(self.place_team.currentData()))
        self.player = None
        self.show_player(None, None, [], "", "")  # 안 쓰는 줄을 숨겨 창이 커지지 않게 한다

    def commit(self):
        """입력 중이던 이름을 저장한다."""
        if self.player is not None and self.name.text().strip() != self.player.name:
            self.renamed.emit(self.name.text().strip())

    def set_teams(self, squad: Squad):
        self.team.clear()
        self.place_team.clear()
        for k in (0, 1):
            self.team.addItem(squad.teams[k].name, (k, False))
            self.place_team.addItem(squad.teams[k].name, k)
        for k in (0, 1):
            self.team.addItem(f"{squad.teams[k].name} 골키퍼", (k, True))
        self.team.addItem("심판이나 그 밖의 사람", (2, False))

    def show_player(self, p, pending, choices, message, label, color=None, short=""):
        """p: 고른 선수, pending: 다음에 눌러야 할 것, choices: 합칠 후보 [(번호, 글)], label: 부르는 말, short: 점 안의 글"""
        same = p is not None and self.player is not None and p.id == self.player.id
        self.player = p
        placed = isinstance(p, Placed)
        self.who_row.setVisible(p is not None and not pending)
        self.actions.setVisible(p is not None and not pending)
        self.place_row.setVisible(p is None and not pending)
        self.ask.setText("이 점을 언제 보일까요?" if placed else "선수가 잘못 이어졌나요?")
        self.badge.setVisible(p is not None and color is not None)
        if color is not None:
            on = text_on(color).name()
            self.badge.setText(short if len(short) < 5 else short[:4])
            self.badge.setMinimumWidth(44)
            self.badge.setStyleSheet(f"background:{color.name()}; color:{on}; border:2px solid {C.INK}; border-radius:{6 if placed else 22}px;"
                                     " font-size:16px; font-weight:600; padding:0 7px;")
        for b in (self.b_merge, self.b_swap, self.b_split):
            b.setVisible(not placed)
        for b in (self.b_from, self.b_until):
            b.setVisible(placed)
        if p is not None:
            if not (same and self.name.hasFocus()):  # 적는 중에는 건드리지 않는다
                self.name.setText(p.name)
            self.team.setCurrentIndex(4 if p.team == 2 else p.team + 2 * p.keeper)  # set_teams에서 넣은 순서
        while self.choice_row.count():
            w = self.choice_row.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        if pending:
            for who, text in choices:
                b = QPushButton(text)
                b.clicked.connect(lambda _=False, w=who: self.joined.emit(w))
                self.choice_row.addWidget(b)
            stop = QPushButton("그만두기")
            stop.clicked.connect(lambda: self.cancel.emit())
            self.choice_row.addWidget(stop)
        self.choices.setVisible(bool(pending))
        me = f"<b>{_safe(label)}</b>"
        dim = f"<br><span style='color:{C.DIM}'>"
        if pending == "merge":
            text = f"{me}와(과) 같은 선수를 눌러 주세요.{dim}시간 막대를 움직여 찾아도 되고, 아래 추천을 눌러도 돼요.</span>"
        elif pending == "swap":
            text = f"지금 장면부터 {me}와(과) 맞바꿀 선수를 눌러 주세요.{dim}두 선수가 겹친 바로 뒤 장면에서 하면 좋아요.</span>"
        elif pending == "place":
            text = f"<b>작전판에서 선수가 있을 자리를 눌러 주세요.</b>{dim}회색 부분이 카메라에 안 보이는 곳이에요.</span>"
        elif placed:
            text = f"직접 놓은 점 {me}{dim}끌어서 옮길 수 있어요. 다른 시점으로 가서 또 옮기면 그 사이를 곧게 움직여요.</span>"
        elif p is not None:
            text = f"<span style='font-size:17px'>{me}</span>{dim}" + (
                "" if p.name or p.keeper else "프로그램이 붙인 임시 이름이에요. ") + "시간 막대 아래 색 띠가 이 선수가 나오는 구간이에요.</span>"
        else:
            text = f"<b>고칠 선수를 영상이나 작전판에서 눌러 주세요.</b>{dim}등번호와 이름을 적고, 팀을 고칠 수 있어요.</span>"
        if message:
            text = f"<span style='color:{C.WARN}'>{_safe(message)}</span>"
        self.head.setText(text)


class DrawBar(QWidget):
    """선수 옮기기와 화살표·구역·메모 도구. 발표 모드에서는 아래쪽 막대로 옮겨 쓴다."""
    tool_set = Signal(object)
    color_set = Signal(str)
    seconds_set = Signal(float)
    remove = Signal()
    rewrite = Signal()
    undo = Signal()

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(14)
        self.tools = {}
        for kind, text, tip in ((MOVE, "옮기기", "선수를 누른 채 원하는 자리로 끌어 주세요. 영상과 작전판 어느 쪽에서 옮겨도 함께 바뀌어요."),
                                (ARROW, "화살표", "선수가 움직일 방향. 시작할 곳에서 끝날 곳까지 끌어 주세요."),
                                (PASS, "패스", "공이 가는 길(끊어진 화살표). 시작할 곳에서 끝날 곳까지 끌어 주세요."),
                                (ZONE, "구역", "비어 있는 공간 등을 둥글게 칠해요. 한쪽 끝에서 다른 쪽 끝까지 끌어 주세요."),
                                (TEXT, "메모", "글을 넣을 곳을 눌러 주세요.")):
            b = self.tools[kind] = nav_button(kind, text, True, tip, 60)
            b.clicked.connect(lambda on, k=kind: self.tool_set.emit(k if on else None))
        self.colors = {}
        for c, name in zip(COLORS, ("노랑", "하양", "빨강", "하늘")):
            b = self.colors[c] = QPushButton(checkable=True, toolTip=name, accessibleName=f"그림 색 {name}")
            b.setFixedSize(34, 34)
            b.clicked.connect(lambda _=False, k=c: (self.set_color(k), self.color_set.emit(k)))
        self.seconds = QComboBox(toolTip="그림을 보여줄 시간", accessibleName="그림을 보여줄 시간")
        for s in (1.0, 3.0, 5.0, 10.0):
            self.seconds.addItem(f"{s:.0f}초 보이기", s)
        self.seconds.addItem("끝까지 보이기", 1e9)
        self.seconds.setCurrentIndex(1)
        self.seconds.activated.connect(lambda _: self.seconds_set.emit(self.seconds.currentData()))
        self.b_text = QPushButton("글 고치기", visible=False)
        self.b_remove = QPushButton("그림 지우기", toolTip="고른 그림을 지워요 (Delete)")
        self.b_undo = QPushButton("되돌리기", visible=False)
        self.b_text.clicked.connect(lambda: self.rewrite.emit())
        self.b_remove.clicked.connect(lambda: self.remove.emit())
        self.b_undo.clicked.connect(lambda: self.undo.emit())
        self.hold = Switch("그림이 나오면 멈추기", checked=True, toolTip="재생하다가 그림이 나오는 순간 자동으로 멈춰요.")
        self.rows = QBoxLayout(QBoxLayout.TopToBottom, spacing=12)
        self.rows.addLayout(_row(*self.tools.values()))
        self.rows.addLayout(_row(*self.colors.values(), self.seconds))
        self.rows.addWidget(self.hold)
        self.rows.addLayout(_row(self.b_text, self.b_remove, self.b_undo))
        v.addLayout(self.rows)
        self.hint = Text(objectName="dim")
        v.addWidget(self.hint)
        v.addStretch()
        self.set_color(COLORS[0])
        self.retheme()

    def retheme(self):
        for c, b in self.colors.items():
            b.setStyleSheet(f"QPushButton {{ background: {c}; border-radius: 17px; padding: 0; border: 1px solid {C.EDGE}; }}"
                            f"QPushButton:checked {{ border: 4px solid {C.INK}; }}")

    def set_presenting(self, on: bool):
        self.rows.setDirection(QBoxLayout.LeftToRight if on else QBoxLayout.TopToBottom)
        self.hint.setVisible(not on)
        for kind, b in self.tools.items():
            b.setFixedSize(*((72, 54) if on else (60, 58)))  # 오른쪽 칸에도 다섯 개가 한 줄에 들어가게
            b.setIcon(icon(kind, "FOOT_INK" if on else "INK", on="MARK_INK"))
        self.b_undo.setVisible(on)  # 편집 화면에는 되돌리기가 따로 있다

    @property
    def color(self) -> str:
        return next(c for c, b in self.colors.items() if b.isChecked())

    def set_color(self, color: str):
        for c, b in self.colors.items():
            b.setChecked(c == color)

    def set_tool(self, kind):
        for k, b in self.tools.items():
            b.setChecked(k == kind)

    def show_note(self, note, fps: float, last: int):
        """고른 그림에 맞춰 버튼을 바꾼다. note가 None이면 고른 것이 없음"""
        self.b_remove.setEnabled(note is not None)
        self.b_remove.setText("제자리로" if note is not None and note.kind == MOVE else "그림 지우기")
        self.b_text.setVisible(note is not None and note.kind == TEXT)
        if note is not None:
            self.set_color(note.color)
            s = 1e9 if note.end >= last else (note.end - note.start) / fps
            near = min(range(self.seconds.count()), key=lambda k: abs(min(self.seconds.itemData(k), 1e8) - min(s, 1e8)))
            self.seconds.setCurrentIndex(near)


class TeamDialog(QDialog):
    def __init__(self, squad: Squad, colors, parent=None, attack=""):
        """attack: 이 장면에서 우리 팀이 공격하는 쪽(left/right). 모르면 빈 글"""
        super().__init__(parent)
        self.auto = by_color([QColor(c).getRgb()[:3] for c in colors])
        self.setWindowTitle("팀 설정")
        g = QGridLayout(self)
        g.setContentsMargins(22, 20, 22, 18)
        g.setVerticalSpacing(12)
        g.addWidget(QLabel("팀 이름"), 0, 1)
        g.addWidget(QLabel("대형 (직접 적기)"), 0, 2)
        self.names, self.forms = [], []
        for k, t in enumerate(squad.teams):
            g.addWidget(QLabel(dot(colors[k])), k + 1, 0)
            n, f = QLineEdit(t.name, maxLength=16), QLineEdit(t.formation, placeholderText="예: 4-4-2", maxLength=12)
            self.names.append(n)
            self.forms.append(f)
            g.addWidget(n, k + 1, 1)
            g.addWidget(f, k + 1, 2)
        self.ours, self.side, self.attack = QComboBox(accessibleName="우리 팀"), QComboBox(accessibleName="지키는 골대"), attack
        self._fill(-1 if squad.ours is None else squad.ours, squad.first_left)
        for n in self.names:
            n.textChanged.connect(lambda _: self._fill(self.ours.currentData(), self.side.currentData()))
        self.ours.activated.connect(lambda _: self._ours_changed())
        g.addWidget(QLabel("우리 팀"), 3, 1)
        g.addWidget(self.ours, 3, 2)
        g.addWidget(QLabel("지키는 골대"), 4, 1)
        g.addWidget(self.side, 4, 2)
        note = Text("지키는 골대는 두 팀의 위치나, 추천 목록에서 고른 공격 방향으로 정한 값이에요. 수비 라인 계산에 쓰이니 틀리면 바꿔 주세요.", objectName="dim")
        g.addWidget(note, 5, 1, 1, 2)
        ok = QDialogButtonBox()
        ok.addButton("저장", QDialogButtonBox.AcceptRole).setObjectName("main")
        ok.addButton("취소", QDialogButtonBox.RejectRole)
        ok.accepted.connect(self.accept)
        ok.rejected.connect(self.reject)
        g.addWidget(ok, 6, 1, 1, 2)

    def _ours_changed(self):
        team = self.ours.currentData()
        if team >= 0 and self.attack:
            self._fill(team, (self.attack == "right") == (team == 0))

    def _fill(self, ours, first_left):
        a, b = (n.text().strip() or d for n, d in zip(self.names, self.auto))
        self.ours.clear()
        for name, k in (("정하지 않음", -1), (a, 0), (b, 1)):
            self.ours.addItem(name, k)
        self.ours.setCurrentIndex(ours + 1)
        self.side.clear()
        self.side.addItem(f"왼쪽 {a} / 오른쪽 {b}", True)
        self.side.addItem(f"왼쪽 {b} / 오른쪽 {a}", False)
        self.side.setCurrentIndex(0 if first_left else 1)

    def apply(self, squad: Squad):
        for t, n, f, d in zip(squad.teams, self.names, self.forms, self.auto):
            t.name, t.formation = n.text().strip() or d, f.text().strip()
        squad.set_ours(self.ours.currentData() if self.ours.currentData() >= 0 else None)
        squad.first_left = self.side.currentData()
        squad.edited = True


KEYS = (("스페이스바", "재생하고 멈추기"), ("← →", "조금 전, 조금 뒤로"), ("Ctrl + Z", "되돌리기"), ("Ctrl + Y", "다시 하기"),
        ("Delete", "고른 그림 지우기"), ("F5", "발표 시작하고 끝내기"), ("Esc", "그리던 도구 끄기, 발표 끝내기"))


class KeysDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("단축키")
        g = QGridLayout(self)
        g.setContentsMargins(24, 20, 32, 24)
        g.setHorizontalSpacing(28)
        g.setVerticalSpacing(12)
        for n, (key, what) in enumerate(KEYS):
            g.addWidget(QLabel(key, objectName="h3"), n, 0)
            g.addWidget(QLabel(what), n, 1)
