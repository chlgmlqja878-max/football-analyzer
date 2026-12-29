"""영상 화면, 작전판, 시간 막대."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF, QRadialGradient, QRegion
from PySide6.QtWidgets import QToolTip, QWidget

from core.ghost import cover
from core.pitch import Camera, Pitch
from core.video_io import sized

from .common import LINE_DONE, LINE_NAMES, LINE_NOW, TITLE_FONTS
from .draw import ON_LIGHT, NoteLayer, NoteMouse
from .motion import Glide
from .theme import C

LENS, ZOOM = 110, 3.0
PICKED = "#ffd62e"  # 고른 선수. 두 모드에서 같다. 하얀 작전판에서는 짙은 테를 함께 둘러 보이게 한다
INK = "#13212b"  # 작전판은 어느 모드에서나 하얀 종이라, 그 위의 글자와 선은 늘 짙다
SMALL = 300  # 영상이 이보다 낮으면 번호가 서로 가려서 고른 선수만 번호를 붙인다


def team_color(result, team: int) -> QColor:
    return QColor(*result.colors[team]) if team < 2 else QColor("#8d99a5")


def text_on(c: QColor) -> QColor:
    return QColor(INK) if _light(c) > 0.28 else QColor("white")


def _light(c: QColor) -> float:
    """눈에 보이는 밝기(0~1)"""
    return _light_of(c.rgb())


@lru_cache(4096)
def _light_of(rgb: int) -> float:
    a = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in ((rgb >> s & 255) / 255 for s in (16, 8, 0))]
    return 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]


def contrast(a, b) -> float:
    """두 색의 밝기 대비(1~21)"""
    lo, hi = sorted((_light(QColor(a)), _light(QColor(b))))
    return (hi + 0.05) / (lo + 0.05)


def ink(color: QColor) -> QColor:
    """밝은 작전판에 선과 글자로 쓸 색. 흰 옷이나 노란 옷도 읽히게 짙게 바꾼다."""
    if color.hslSaturationF() < 0.2 or color.lightnessF() > 0.93:
        return QColor(INK) if color.lightnessF() > 0.6 or color.lightnessF() < 0.25 else QColor("#5a6a75")
    c = QColor(color)
    while contrast("#e6ecee", c) < 4.6:
        h, sat, light, _ = c.getHslF()
        c = QColor.fromHslF(max(0.0, h), sat, light * 0.94)
    return c


def lifted(color, need=5.0) -> QColor:
    """어두운 바탕에 선과 글자로 쓸 색. 짙은 옷은 읽히게 밝힌다."""
    c = QColor(color)
    while contrast(c, "#183229") < need:
        c = QColor(*(round(v + (255 - v) * 0.08 + 1) for v in c.getRgb()[:3]))
    return c


def team_inks(colors) -> list[QColor]:
    """두 팀의 작전판 선 색. 흰 옷과 검은 옷처럼 둘 다 짙어지면 하나를 청회색으로 나눈다."""
    a, b = (ink(QColor(c)) for c in colors)
    if sum(abs(x - y) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3])) < 90:
        light = 0 if QColor(colors[0]).lightnessF() > QColor(colors[1]).lightnessF() else 1
        a, b = (QColor("#4f6b7e"), b) if light == 0 else (a, QColor("#4f6b7e"))
    return [a, b]


def stamp_badge(p: QPainter, c: QPointF, r: float, color: QColor, text: str, solid=True, square=False, board=False):
    """draw_badge와 같은 그림을, 한 번 그려 둔 것으로 빨리 붙인다. 천천히 움직여도 뚝뚝 끊기지 않게 4분의 1점 단위로 나눠 둔다."""
    t, f = p.deviceTransform(), p.font()
    k, x, y = t.m11(), c.x() * t.m11() + t.dx(), c.y() * t.m22() + t.dy()
    x4, y4 = int(np.floor(x * 4 + 0.5)), int(np.floor(y * 4 + 0.5))
    pic, half = _stamp(tuple(f.families()), round(r, 2), color.rgb(), text, solid, square, board, k, x4 % 4, y4 % 4)
    smooth = p.testRenderHint(QPainter.SmoothPixmapTransform)
    p.setRenderHint(QPainter.SmoothPixmapTransform, False)
    p.drawImage(QPointF((x4 // 4 - half - t.dx()) / k, (y4 // 4 - half - t.dy()) / k), pic)
    p.setRenderHint(QPainter.SmoothPixmapTransform, smooth)


@lru_cache(2048)
def _stamp(families, r, rgb, text, solid, square, board, k, x4, y4):
    f = QFont()
    f.setFamilies(list(families))
    f.setPixelSize(max(8, int(r * 1.15)))
    f.setBold(True)
    half = int(np.ceil((max(r, QFontMetricsF(f).horizontalAdvance(text) / 2 + r * 0.45) + 3) * k)) + 1
    pic = QImage(2 * half + 1, 2 * half + 1, QImage.Format_ARGB32_Premultiplied)
    pic.setDevicePixelRatio(k)
    pic.fill(Qt.transparent)
    q = QPainter(pic)
    q.setRenderHint(QPainter.Antialiasing)
    q.setFont(f)
    draw_badge(q, QPointF((half + x4 / 4) / k, (half + y4 / 4) / k), r, QColor(rgb), text, solid, False, square, board)
    q.end()
    return pic, half


def draw_badge(p: QPainter, c: QPointF, r: float, color: QColor, text: str, solid=True, chosen=False, square=False, board=False):
    """번호는 동그라미, 긴 이름은 알약 모양, 직접 놓은 점은 네모. board는 밝은 작전판 위라는 뜻"""
    edge = QColor(INK) if board else QColor("white") if square else QColor(0, 0, 0, 200)
    glow = chosen and board  # 고른 선수: 노란 테 바깥에 짙은 테
    p.setPen(QPen(QColor(PICKED) if chosen else edge if solid else ink(color) if board else color,
                  (3.4 if board else 3) if chosen else 1.6, Qt.DashLine if square and not chosen else Qt.SolidLine))
    fill = QColor(color)
    fill.setAlpha(255 if solid else 70)
    p.setBrush(fill)
    size = max(8, int(r * 1.15))
    f = p.font()
    if f.pixelSize() != size or not f.bold():
        f.setPixelSize(size)
        f.setBold(True)
        p.setFont(f)
    w = max(r, p.fontMetrics().horizontalAdvance(text) / 2 + r * 0.45) if len(text) > 2 else r
    k = r * 0.25 if square else r
    box, pen = QRectF(c.x() - w, c.y() - r, 2 * w, 2 * r), p.pen()
    if glow:
        p.setPen(QPen(QColor(INK), 6))
        p.drawRoundedRect(box, k, k)
        p.setPen(pen)
    p.drawRoundedRect(box, k, k)
    p.setPen(text_on(color) if solid else QColor(INK) if board else QColor("white"))
    p.drawText(QRectF(c.x() - w - r, c.y() - r, 2 * w + 2 * r, 2 * r), Qt.AlignCenter, text)


def spread(at, size, hold=(), share=1.0, rise=False) -> np.ndarray:
    """겹친 이름표를 서로 밀어 떨어뜨린다. at: 가운데 점들, size: (너비, 높이)의 절반, hold: 움직이지 않을 것들의 순서.

    조금씩 밀기 때문에 재생할 때도 튀지 않는다. share가 1보다 작으면 그만큼은 겹치게 두고, rise면 아래로는 밀지 않는다.
    """
    base = np.asarray(at, float).reshape(-1, 2)
    q, half, n = base.copy(), np.asarray(size, float).reshape(-1, 2), len(base)
    if n < 2:
        return q
    room, still = (half[:, None] + half[None]) * share, np.zeros(n, bool)
    still[list(hold)] = True
    part = np.where(still[None], 1.0, 0.5) * ~still[:, None]  # 옆 것이 움직이지 않으면 내가 다 비킨다
    order = np.sign(np.arange(n)[:, None] - np.arange(n)[None]).astype(float)
    for _ in range(24):
        d = (q[:, None] - q[None]) / room
        d[..., 0] += 1e-3 * order  # 똑같은 자리에 있어도 갈라지게
        far = np.hypot(d[..., 0], d[..., 1])
        np.fill_diagonal(far, 1.0)
        if far.min() > 0.99:
            break
        push = np.clip(1 - far, 0, None) * part
        q += ((push / far)[..., None] * d * room).sum(1)
        if rise:
            q[:, 1] = np.minimum(q[:, 1], base[:, 1])
    return q


def badge_half(p: QPainter, text: str, r: float) -> tuple[float, float]:
    """이름표 너비와 높이의 절반"""
    if len(text) < 3:
        return r + 1, r + 1
    f = QFont(p.font())
    f.setPixelSize(max(8, int(r * 1.15)))
    f.setBold(True)
    return max(r, QFontMetricsF(f).horizontalAdvance(text) / 2 + r * 0.45) + 1, r + 1


def dense(pts: np.ndarray, n=24) -> np.ndarray:
    """곧은 선을 잘게 나눈다(화면 밖으로 나간 부분만 빠지도록)."""
    t = np.linspace(0, 1, n)[:, None]
    return np.vstack([a * (1 - t) + b * t for a, b in zip(pts, pts[1:])]) if len(pts) > 1 else pts


def pitch_shapes(pitch: Pitch) -> dict[str, np.ndarray]:
    """선 이름 → 경기장 위의 점들"""
    out = {}
    for name, (x1, y1, x2, y2) in pitch.lines().items():
        t = np.linspace(0, 1, 60)[:, None]
        out[name] = np.array([x1, y1]) * (1 - t) + np.array([x2, y2]) * t
    for name, (cx, cy, r) in pitch.circles().items():
        a = np.linspace(0, 2 * np.pi, 145)
        if name != "center_circle":
            half = np.arccos(5.5 / r)
            a = np.linspace(-half, half, 40) + (np.pi if name == "right_arc" else 0)
        out[name] = np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])
    return out


# 영상 위 표시의 진하기(0~1). 선수 움직임이 먼저 보여야 해서 반투명하게 그린다
LINE_ALPHA, DASH_ALPHA, TRAIL_ALPHA, RING_ALPHA = 0.42, 0.58, 0.5, 0.6
SHADE = 0.42  # 선수 한 명을 고르면 둘레를 이만큼 어둡게 한다


def _faded(color, alpha: float) -> QColor:
    c = QColor(color)
    c.setAlphaF(min(1.0, alpha))
    return c


@lru_cache(512)
def _oval(w: int, h: int) -> QRegion:
    return QRegion(0, 0, w, h, QRegion.Ellipse)


class VideoPaint(NoteLayer):
    """영상 위에 표시를 그리는 부분. 창과 영상 파일 저장이 함께 쓴다."""

    def _state(self):
        self.frame, self.image, self.size_px = None, None, (1920, 1080)
        self._fixed = None  # 한 번 그리는 동안에는 영상 자리를 다시 셈하지 않는다
        self.ready = None  # 미리 크기를 맞춰 둔 그림
        self.full = None  # 돋보기용 원본 크기 화면
        self.marking, self.line = False, None
        self.marks: list[dict] = []
        self.checking = False  # 미리 그린 선이 맞는지 보기만 할 때: 선은 한 색으로, 찍은 점은 숨긴다
        self.cam: Camera | None = None
        self.pitch = Pitch()
        self.show_lines, self.show_names = False, True
        self.players: list = []  # (번호, 색, 발 위치, 화면 키, 보임, 선택됨, 표시할 글, 직접 놓음)
        self.trails: list = []  # (색, 경기장 점들, 선택됨)
        self.overlays: list = []  # (색, 경기장 점들, 점선인지, 선수를 고르면 숨길지)
        self.ink = 1.0  # 선 진하기 배율. 0이면 선을 그리지 않는다
        self.faint, self.focus = {}, 0.0  # 흐리게 할 번호 → 남길 진하기, 흐려진 정도(0~1)
        self.spot, self.spot_level = None, 0.0  # 고른 선수의 (발 위치, 키), 둘레가 어두워진 정도(0~1)
        self.moved: dict = {}  # 옮겨 놓은 선수: 번호 → compose.Moved
        self.cuts: dict = {}  # 오린 선수: Moved.key → cutout.Cutout. 없으면 바닥 표시와 이름표만 보인다
        self.plates: dict = {}  # 원래 자리를 덮을 빈 배경: (*Moved.key, 번호) → ghost.Plate
        self.pins: dict = {}  # 번호 → 옮긴 자리에 그린 (발밑, 이름표, 키)
        self.cursor = None

    @property
    def margin_color(self) -> str:
        """영상 둘레 빈 곳"""
        return "#0b0e11"

    def note_scale(self) -> float:
        return max(1.0, self.area().height() / 540)

    def project(self, pts):
        """경기장 점들 → (화면 점들, 화면 근처에 있는지)"""
        q = self.cam.to_image(pts) if self.cam else np.full((len(pts), 2), np.nan)
        w, h = self.size_px
        ok = np.isfinite(q).all(1) & (np.abs(q[:, 0] - w / 2) < 3 * w) & (np.abs(q[:, 1] - h / 2) < 3 * h)
        r = self.area()
        q = np.where(ok[:, None], q, 0.0)
        return q * [r.width() / w, r.height() / h] + [r.x(), r.y()], ok

    @staticmethod
    def _qimage(a: np.ndarray) -> QImage:
        a = np.ascontiguousarray(a)
        return QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format_RGB888).copy()

    def area(self) -> QRectF:
        if self._fixed is not None:
            return self._fixed
        w, h = self.size_px
        s = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s)

    def to_widget(self, p) -> QPointF:
        r = self.area()
        return QPointF(r.x() + p[0] * r.width() / self.size_px[0], r.y() + p[1] * r.height() / self.size_px[1])

    def to_px(self, q: QPointF):
        r = self.area()
        return (q.x() - r.x()) * self.size_px[0] / r.width(), (q.y() - r.y()) * self.size_px[1] / r.height()

    def _polyline(self, p: QPainter, pts: np.ndarray, pen: QPen):
        """경기장 위 점들을 화면에 이어 그린다. 화면 밖으로 멀리 나간 부분은 건너뛴다."""
        q, ok = self.project(pts)
        if not ok.all():
            q, ok = self.project(dense(pts))
        p.setPen(pen)
        if ok.all():
            return p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in q.tolist()]))
        path, down = QPainterPath(), False
        for pt, good in zip(q.tolist(), ok.tolist()):
            if good:
                path.lineTo(*pt) if down else path.moveTo(*pt)
            down = good
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

    def _behind_players(self, area: QRectF) -> QRegion:
        """선수 몸 자리를 뺀 범위. 선이 선수 뒤로 지나가는 것처럼 보이게 한다."""
        free, s = QRegion(area.toAlignedRect()), area.height() / self.size_px[1]
        for _, _, foot, h, _, _, _, manual in self.players:
            if not manual:
                c, t = self.to_widget(foot), h * s
                box = QRectF(c.x() - t * 0.24, c.y() - t * 1.05, t * 0.48, t * 1.1).toAlignedRect()
                free -= _oval(box.width(), box.height()).translated(box.x(), box.y())
        return free

    def _shade(self, p: QPainter, area: QRectF):
        """고른 선수 둘레만 밝게 남기고 나머지를 조금 어둡게 한다."""
        (foot, tall), s = self.spot, area.height() / self.size_px[1]
        c, r = self.to_widget((foot[0], foot[1] - tall * 0.5)), max(tall * s * 1.5, area.height() * 0.13)
        g = QRadialGradient(c, r)
        for at, k in ((0.55, 0.0), (0.78, 0.55), (1.0, 1.0)):
            g.setColorAt(at, QColor.fromRgbF(0.02, 0.05, 0.07, SHADE * self.spot_level * k))
        p.fillRect(area, g)

    def paint(self, p: QPainter):
        self._fixed = None
        self._fixed = self.area()
        try:
            self._paint(p)
        finally:
            self._fixed = None

    def _paint(self, p: QPainter):
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        whole, area = QRectF(0, 0, self.width(), self.height()), self.area()
        if self.image is None:
            return p.fillRect(whole, QColor(self.margin_color))
        for side in ((0, 0, whole.width(), area.y() + 2), (0, area.bottom() - 2, whole.width(), whole.bottom() - area.bottom() + 2),
                     (0, 0, area.x() + 2, whole.height()), (area.right() - 2, 0, whole.right() - area.right() + 2, whole.height())):
            p.fillRect(QRectF(*side), QColor(self.margin_color))  # 영상에 덮일 곳은 칠하지 않는다
        k = p.deviceTransform().m11()
        if max(abs(area.width() * k - self.image.width()), abs(area.height() * k - self.image.height())) < 1.5:
            # 이미 화면 크기에 맞춘 그림이라 다시 늘이거나 줄이지 않고 그대로 붙인다(훨씬 빠르고 또렷하다)
            p.setRenderHint(QPainter.SmoothPixmapTransform, False)
            self.image.setDevicePixelRatio(k)
            p.drawImage(QPointF(round(area.x() * k) / k, round(area.y() * k) / k), self.image)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
        else:
            p.drawImage(area, self.image)
        p.setClipRect(area)
        if self.moved and self.cam and not self.marking:
            self._see_through(p, area)
        if self.spot and self.spot_level > 0 and not self.marking:
            self._shade(p, area)
        if self.cam and self.show_lines:
            for name, pts in pitch_shapes(self.pitch).items():
                self._polyline(p, pts, self._line_pen(name))
        if self.cam and not self.marking:
            k, small = self.note_scale(), area.height() < SMALL
            p.setClipRegion(self._behind_players(area))
            for color, pts, dashed, hide in self.overlays if self.ink else ():
                if hide and self.focus >= 1:
                    continue
                self._polyline(p, pts, QPen(_faded(color, (DASH_ALPHA if dashed else LINE_ALPHA) * self.ink * (1 - self.focus * hide)), (1.2 if small else 2.0) * k, Qt.DashLine if dashed else Qt.SolidLine))
            for color, pts, chosen in self.trails if self.ink else ():
                self._polyline(p, pts, QPen(_faded(color, TRAIL_ALPHA * self.ink), (1.6 if small else 3.0) * k, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setClipRect(area)
            tags = []
            for who, color, foot, h, seen, chosen, label, square in self.players:
                keep = 1 - self.focus * (1 - self.faint.get(who, 1.0))
                if who in self.moved:  # 실제로 있던 자리는 점선 고리로만 남긴다
                    keep, seen, chosen = keep * 0.8, False, False
                if keep < 0.02:
                    continue
                p.setOpacity(keep)
                c = self.to_widget(foot)
                r = max(7.0 * k, h * area.height() / self.size_px[1] * 0.2)
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(PICKED) if chosen else _faded(color, RING_ALPHA * max(1.0, self.ink)), (3 if chosen else 1.4 if small else 2.2) * k,
                              Qt.SolidLine if seen else Qt.DotLine))
                p.drawEllipse(c, r * 1.5, r * 0.55)
                if self.show_names and (chosen or not small) and who not in self.moved:
                    top = self.to_widget((foot[0], foot[1] - h * 1.08))
                    tags.append((keep, QPointF(top.x(), top.y() - 8 * k), color, label, seen, chosen, square))
            self._paint_moved(p, area, k, tags)
            moved = spread([(t[1].x(), t[1].y()) for t in tags], [badge_half(p, t[3], 9 * k) for t in tags], rise=True)
            for (keep, c, color, *_), at in zip(tags, moved):  # 비켜난 이름표는 가는 선으로 머리와 잇는다
                if np.hypot(at[0] - c.x(), at[1] - c.y()) > 6 * k:
                    p.setOpacity(keep)
                    p.setPen(QPen(_faded(color, 0.8), 1.4 * k))
                    p.drawLine(QPointF(*at), c + QPointF(0, 8 * k))
            for (keep, _, color, label, seen, chosen, square), at in sorted(zip(tags, moved), key=lambda t: t[0][5]):
                p.setOpacity(keep)
                if chosen:
                    draw_badge(p, QPointF(*at), 9 * k, color, label, seen, chosen, square)
                else:
                    stamp_badge(p, QPointF(*at), 9 * k, color, label, seen, square)
            p.setOpacity(1)
            self.paint_notes(p)
        if self.marking:
            for m in () if self.checking else self.marks:
                c = self.to_widget(m["image"])
                if m["on"] != self.line:  # 십자는 지금 고른 선에만. 나머지는 작은 점
                    p.setPen(QPen(QColor(0, 0, 0, 150), 1))
                    p.setBrush(QColor(LINE_DONE))
                    p.drawEllipse(c, 2.6, 2.6)
                    continue
                p.setPen(QPen(QColor("black"), 3.5))
                p.drawLine(c + QPointF(-7, 0), c + QPointF(7, 0)); p.drawLine(c + QPointF(0, -7), c + QPointF(0, 7))
                p.setPen(QPen(QColor(LINE_NOW), 1.8))
                p.drawLine(c + QPointF(-7, 0), c + QPointF(7, 0)); p.drawLine(c + QPointF(0, -7), c + QPointF(0, 7))
            if self.cursor and self.line and area.contains(self.cursor):
                self._lens(p, area)

    def _see_through(self, p: QPainter, area: QRectF):
        """옮긴 선수의 원래 모습을 투명하게. 화면의 점에 딱 맞춰 붙여야 흐려지지 않는다."""
        k = p.deviceTransform().m11()
        s, bodies = area.height() * k / self.size_px[1], {who: (foot, h) for who, _, foot, h, _, _, _, manual in self.players if not manual}
        for who, m in self.moved.items():
            plate = self.plates.get((*m.key, m.part))
            if plate is None or not m.here or who not in bodies:
                continue
            foot, tall = bodies[who]
            near = [(f, h) for w, (f, h) in bodies.items() if w != who and w not in self.moved and abs(f[0] - foot[0]) < tall + h]
            got = cover(plate, self.cam, foot, tall, s, near)
            if got is None:
                continue
            pic, x, y = got
            img = QImage(pic.data, pic.shape[1], pic.shape[0], 4 * pic.shape[1], QImage.Format_RGBA8888)
            img.setDevicePixelRatio(k)
            p.setOpacity(self.grown.get(m.note, 1.0))
            p.drawImage(QPointF((round(area.x() * k) + x) / k, (round(area.y() * k) + y) / k), img)
        p.setOpacity(1)

    def _paint_moved(self, p: QPainter, area: QRectF, k: float, tags: list):
        """옮겨 놓은 선수: 옮긴 자리에 바닥 표시와 오린 선수, 이름표를 그린다. 멀리 옮기면 그만큼 작아진다."""
        self.pins = {}
        for who, m in self.moved.items():
            keep = 1 - self.focus * (1 - self.faint.get(who, 1.0))
            g = self.grown.get(m.note, 1.0)
            xy = m.at(g)
            (a, c), ok = self.project([m.a, xy])
            if keep < 0.02 or not ok[1]:
                continue
            tall = min(max(m.size_at / max(self.cam.depth(xy), 1.0) * area.height() / self.size_px[1], 14 * k), area.height() * 0.5)
            c, r = QPointF(*c), max(7.0 * k, tall * 0.2)
            top = QPointF(c.x(), c.y() - tall * 1.08 - 8 * k)
            p.setOpacity(keep)
            p.setBrush(Qt.NoBrush)
            if m.here and ok[0]:
                for color, w in (("#000000", 4.4), (m.line, 2.4)):
                    p.setPen(QPen(_faded(color, 0.45 if w > 4 else 0.95), w * k, Qt.DotLine if w < 4 else Qt.SolidLine, Qt.RoundCap))
                    p.drawLine(QPointF(*a), c)
            cut = self.cuts.get(m.key)
            if cut is None:
                p.setPen(QPen(_faded("#ffffff", 0.75), 1.6 * k))
                p.drawLine(c, top)
            p.setBrush(_faded(m.color, 0.72))
            p.setPen(QPen(QColor(PICKED if m.chosen else "#ffffff"), (3 if m.chosen else 2) * k))
            p.drawEllipse(c, r * 1.5, r * 0.55)
            if cut is not None:
                s, (h, w) = tall / cut.tall, cut.pic.shape[:2]
                if cut.drawn is None:
                    cut.drawn = QImage(cut.pic.data, w, h, 4 * w, QImage.Format_RGBA8888).convertToFormat(QImage.Format_ARGB32_Premultiplied)
                p.setOpacity(keep * 0.92)
                p.drawImage(QRectF(c.x() - cut.foot[0] * s, c.y() - cut.foot[1] * s, w * s, h * s), cut.drawn)
                p.setOpacity(keep)
            self.pins[who] = c, top, tall
            tags.append((keep, top, m.color, m.label, True, m.chosen, False))

    def _line_pen(self, name: str) -> QPen:
        if not self.marking:
            return QPen(_faded("#ffe14d", 0.47), 1.6)
        if self.checking or name == self.line:
            return QPen(_faded(LINE_NOW, 0.9), 2.0)
        used = any(m["on"] == name for m in self.marks)
        return QPen(_faded(LINE_DONE if used else "#ffffff", 0.75 if used else 0.35), 1.5)

    def _lens(self, p: QPainter, area: QRectF):
        if self.full is None:
            self.full = self._qimage(self.frame.to_ndarray(format="rgb24"))
        x, y = self.to_px(self.cursor)
        half = LENS / ZOOM
        cx = self.cursor.x() + (LENS + 25) * (1 if self.cursor.x() + 2 * LENS + 40 < area.right() else -1)
        cy = min(max(self.cursor.y() - LENS - 15, area.top() + LENS + 4), area.bottom() - LENS - 4)
        box = QRectF(cx - LENS, cy - LENS, 2 * LENS, 2 * LENS)
        path = QPainterPath()
        path.addEllipse(box)
        p.save()
        p.setClipPath(path)
        p.fillRect(box, QColor("black"))
        p.drawImage(box, self.full, QRectF(x - half, y - half, 2 * half, 2 * half))
        p.setPen(QPen(QColor(LINE_NOW), 1.4))
        p.drawLine(QPointF(cx - LENS, cy), QPointF(cx - 6, cy)); p.drawLine(QPointF(cx + 6, cy), QPointF(cx + LENS, cy))
        p.drawLine(QPointF(cx, cy - LENS), QPointF(cx, cy - 6)); p.drawLine(QPointF(cx, cy + 6), QPointF(cx, cy + LENS))
        p.restore()
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("white"), 2))
        p.drawEllipse(box)


class VideoView(VideoPaint, NoteMouse, QWidget):
    marked = Signal(float, float)
    unmarked = Signal(float, float)
    picked = Signal(object)
    drawing = Signal(object, object, bool)  # 시작점, 끝점, 끝났는지
    missed = Signal()  # 경기장이 아닌 곳에 그리려 함
    note_picked = Signal(int)
    note_moved = Signal(int, float, float, bool)
    lifted = Signal(int)  # 옮기려고 잡은 선수
    carried = Signal(int, float, float, bool)  # 옮기는 선수, 경기장 위치, 놓았는지

    def __init__(self):
        QWidget.__init__(self)
        self.setAttribute(Qt.WA_OpaquePaintEvent)  # 빈틈없이 칠하므로 뒤의 창은 다시 그리지 않아도 된다
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self._state()
        self._mouse_state()

    @property
    def margin_color(self) -> str:
        return C.BG

    def paintEvent(self, _):
        self.paint(QPainter(self))

    def set_frame(self, frame):
        self.frame, self.full = frame, None
        self._render()

    def fit(self) -> tuple[int, int]:
        """지금 창에서 영상이 차지하는 점의 수(짝수가 훨씬 빠르다)"""
        r, k = self.area(), self.devicePixelRatioF()
        w, h = (max(16, round(x * k / 2) * 2) for x in (r.width(), r.height()))
        return (w, h) if w <= self.size_px[0] else self.size_px

    def _render(self):
        if self.frame is not None:
            w, h = self.fit()
            ready, self.ready = self.ready, None
            if ready is None or ready.shape[:2] != (h, w):
                ready = sized(self.frame, w, h)
            self._pixels = ready  # 화면이 쓰는 형식 그대로. image가 이 메모리를 빌려 쓴다
            self.image = QImage(self._pixels.data, w, h, 4 * w, QImage.Format_RGB32)
        self.update()

    def resizeEvent(self, _):
        self._render()

    def mousePressEvent(self, e):
        self.setFocus()
        if not self.area().contains(e.position()) or (not self.marking and self.note_press(e)):
            return
        x, y = self.to_px(e.position())
        if self.marking:
            (self.unmarked if e.button() == Qt.RightButton else self.marked).emit(x, y)
        else:
            who = self.player_at(e.position())
            if who is None and self.notes_live and self._grab(self.note_at(e.position(), inside=True), e.position()):
                return
            self.picked.emit(who)

    def player_at(self, q: QPointF):
        """누른 곳의 선수. 옮겨 놓은 표시가 먼저다."""
        best, who = 1.0, None
        for pid, (c, top, tall) in self.pins.items():
            wide = max(tall * .3, 14.0)
            d = max(abs(q.x() - c.x()) / wide, abs(q.y() - (c.y() + top.y()) / 2) / ((c.y() - top.y()) / 2 + 14))
            if pid in self.moved and d < best:
                best, who = d, pid
        if who is not None:
            return who
        x, y = self.to_px(q)
        for pid, _, foot, h, *_ in self.players:
            d = max(abs(foot[0] - x) / (h * .35), abs(foot[1] - h / 2 - y) / (h * .65))
            if d < best and pid not in self.moved:
                best, who = d, pid
        return who

    def foot_of(self, who: int) -> QPointF:
        """그 선수의 발밑(화면 위치)"""
        return self.pins[who][0] if who in self.moved else self.to_widget(next(q[2] for q in self.players if q[0] == who))

    def ground_at(self, q: QPointF):
        """발을 화면의 q에 놓으면 경기장 어디인지. 영상과 경기장을 벗어나지 않게 붙든다."""
        r = self.area()
        q = QPointF(min(max(q.x(), r.left() + 4), r.right() - 4), min(max(q.y(), r.top() + 4), r.bottom() - 4))
        x, y = self.cam.to_pitch([self.to_px(q)])[0] if self.cam else (np.nan, np.nan)
        if not np.isfinite([x, y]).all():
            return None
        return float(min(max(x, -2.0), self.pitch.length + 2)), float(min(max(y, -2.0), self.pitch.width + 2))

    def field_at(self, q: QPointF):
        """누른 곳의 경기장 위치. 하늘이나 경기장에서 먼 곳이면 None"""
        if not self.cam or not self.area().contains(q):
            return None
        x, y = self.cam.to_pitch([self.to_px(q)])[0]
        ok = np.isfinite([x, y]).all() and -8 < x < self.pitch.length + 8 and -8 < y < self.pitch.width + 8
        return (float(x), float(y)) if ok else None

    def mouseReleaseEvent(self, e):
        if not self.marking:
            self.note_release(e)

    def mouseMoveEvent(self, e):
        self.cursor = e.position()
        if self.marking:
            self.setCursor(Qt.CrossCursor if self.line else Qt.ArrowCursor)
            self.update()
        elif not self.note_move(e):
            self.setCursor(self.pointer(e.position()))

    def leaveEvent(self, _):
        self.cursor = None
        self.update()


class BoardPaint(NoteLayer):
    """작전판을 그리는 부분. 창과 영상 파일 저장이 함께 쓴다."""
    light_notes = True  # 밝은 판이라 흰색 그림은 짙게 그린다
    theme = C  # 판 둘레의 색. 영상으로 저장할 때는 시작할 때의 색으로 고정한다

    def _state(self):
        self.pitch = Pitch()
        self.marking, self.line, self.hover = False, None, None
        self.used: set[str] = set()
        self.players: list = []  # (번호, 색, 경기장 위치, 보임, 선택됨, 표시할 글, 직접 놓음)
        self.shapes: list = []  # (팀, 색, 이름, 위치들, Shape)
        self.inks: dict = {}  # 팀 색 → 판 위의 선 색
        self.show_hull = self.show_box = self.show_line = self.show_space = False
        self.placing, self.drag = False, None
        self.rulers = True  # 가장자리에 자처럼 거리를 적을지
        self.letters = True  # 점 안에 이름을 적을지. 구석에 작게 둔 판이면 끄고 점만 그린다
        self.put: dict = {}  # 번호 → 이름표를 그린 자리. 겹치면 옆으로 조금 비켜나 있다
        self.trails: list = []
        self.moved: dict = {}  # 옮겨 놓은 선수: 번호 → compose.Moved
        self.view_area = None  # 카메라에 보이는 범위
        self._fixed = None  # 한 번 그리는 동안에는 자리를 다시 셈하지 않는다
        self._sheets: dict = {}  # 미리 그려 둔 빈 경기장
        self.faint, self.faint_teams, self.focus = {}, {}, 0.0  # 흐리게 할 번호와 팀 → 남길 진하기, 흐려진 정도(0~1)

    def _ruled(self) -> float:
        """자를 그릴 때의 글자 배율. 0이면 자를 그리지 않는다."""
        if self.marking or not self.rulers or self.width() < 420:
            return 0.0
        return min(1.9, max(0.8, min(self.width() / 940, self.height() / 600)))

    def _scale(self):
        if self._fixed is not None:
            return self._fixed
        m, k = 3.0, self._ruled()
        left, top, right, bottom = (92 * k, 58 * k, 4, 56 * k) if k else (0, 0, 0, 0)
        w, h = self.width() - left - right, self.height() - top - bottom
        s = min(w / (self.pitch.length + 2 * m), h / (self.pitch.width + 2 * m))
        return s, left + (w - self.pitch.length * s) / 2, top + (h - self.pitch.width * s) / 2

    def pt(self, xy) -> QPointF:
        s, ox, oy = self._scale()
        return QPointF(ox + xy[0] * s, oy + xy[1] * s)

    def note_scale(self) -> float:
        return max(0.8, self._scale()[0] / 7.5)

    def project(self, pts):
        s, ox, oy = self._scale()
        return np.asarray(pts) * s + [ox, oy], np.ones(len(pts), bool)

    def to_field(self, q: QPointF) -> tuple[float, float]:
        s, ox, oy = self._scale()
        x, y = (q.x() - ox) / s, (q.y() - oy) / s
        return min(max(x, -2.0), self.pitch.length + 2), min(max(y, -2.0), self.pitch.width + 2)

    def _poly(self, pts) -> QPolygonF:
        s, ox, oy = self._scale()
        return QPolygonF([QPointF(ox + x * s, oy + y * s) for x, y in np.asarray(pts, float).tolist()])

    def _nearest_line(self, pos: QPointF):
        best, name = 12.0, None
        for n, pts in pitch_shapes(self.pitch).items():
            a = np.array([[q.x(), q.y()] for q in map(self.pt, pts)])
            d, e = a[1:] - a[:-1], np.array([pos.x(), pos.y()]) - a[:-1]
            t = np.clip((d * e).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
            m = np.linalg.norm(e - d * t[:, None], axis=1).min()
            if m < best:
                best, name = m, n
        return name

    def _ink(self, color: QColor) -> QColor:
        return self.inks.get(color.name()) or ink(color)

    def paint(self, p: QPainter):
        self._fixed = None
        self._fixed = self._scale()
        try:
            self._paint(p)
        finally:
            self._fixed = None

    def _paint(self, p: QPainter):
        p.setRenderHint(QPainter.Antialiasing)
        s, ox, oy = self._scale()
        L, W = self.pitch.length, self.pitch.width
        ground = QRectF(ox - 3 * s, oy - 3 * s, (L + 6) * s, (W + 6) * s)
        if self.marking:
            p.fillRect(QRectF(0, 0, self.width(), self.height()), QColor(self.theme.BG))
            self._paint_marking(p, ground)
            return
        dark = self.view_area is not None
        self._sheet(p, ground, *((self.theme.UNSEEN, self.theme.UNSEEN_LINE) if dark else ("#ffffff", "#2c7a59")))
        if dark:  # 카메라가 비춘 곳만 하얗게
            lit = QPainterPath()
            lit.addPolygon(self._poly(self.view_area))
            p.save()
            p.setClipRect(ground, Qt.IntersectClip)
            p.setClipPath(lit, Qt.IntersectClip)
            self._sheet(p, ground, "#ffffff", "#2c7a59")
            p.restore()
        full = p.opacity()
        for shape in self.shapes:
            p.setOpacity(full * (1 - self.focus * (1 - self.faint_teams.get(shape[0], 1.0))))
            self._draw_shape(p, *shape)
        p.setOpacity(full)
        paths: dict = {}  # 같은 색은 한 번에 그린다
        for color, pts, chosen in self.trails:
            paths.setdefault((color.rgb(), chosen), (color, QPainterPath()))[1].addPolygon(self._poly(pts))
        p.setBrush(Qt.NoBrush)
        for (_, chosen), (color, path) in paths.items():
            c = QColor(self._ink(color))
            c.setAlpha(255 if chosen else 130)
            p.setPen(QPen(c, 3.6 if chosen else 2.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path)
        r = min(26.0, max(8.0, (1.8 if self.rulers else 2.05) * s)) if self.letters else max(5.0, 1.45 * s)
        at = {who: m.at(self.grown.get(m.note, 1.0)) for who, m in self.moved.items()}
        spots = [self.pt(at.get(q[0], q[2])) for q in self.players]
        self._paint_moved(p, at, full)
        if self.letters:  # 직접 놓은 점은 끌어 옮기는 중일 수 있어 그 자리에 둔다
            near = spread([(c.x(), c.y()) for c in spots], [badge_half(p, q[5], r) for q in self.players],
                          [n for n, q in enumerate(self.players) if q[6] or q[0] in at], 0.86)
            self.put = {q[0]: QPointF(*a) for q, a in zip(self.players, near)}
            for q, c in zip(self.players, spots):  # 비켜난 이름표 밑에는 진짜 자리를 작은 점으로 남긴다
                a = self.put[q[0]]
                if np.hypot(a.x() - c.x(), a.y() - c.y()) > 1:
                    p.setOpacity(full * (1 - self.focus * (1 - self.faint.get(q[0], 1.0))))
                    p.setPen(QPen(QColor(INK), 1.4))
                    p.drawLine(a, c)
                    p.setBrush(self._ink(q[1]))
                    p.drawEllipse(c, 2.6, 2.6)
        for who, color, xy, seen, chosen, label, square in sorted(self.players, key=lambda q: (q[4], self.faint.get(q[0], 1.0))):
            keep = 1 - self.focus * (1 - self.faint.get(who, 1.0))
            c = self.put[who] if self.letters else self.pt(at.get(who, xy))
            if not self.letters:  # 작은 판에서는 글자가 서로 겹친다. 고른 선수만 조금 크게 적는다
                p.setOpacity(full * keep)
                draw_badge(p, c, max(r * 1.5, 9.0) if chosen else r, color, label if chosen else "", seen, chosen, square, board=True)
                continue
            if keep < 1 and seen:  # 뒤의 선이 비쳐 번호를 가리지 않게 흰 바탕을 깐다
                p.setOpacity(full * min(1.0, (1 - keep) * 4))
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("white"))
                p.drawEllipse(c, r, r)
            p.setOpacity(full * keep)
            if chosen and not square:  # 고른 선수는 한 겹 떨어진 노란 고리
                p.setBrush(Qt.NoBrush)
                wide = QFont(p.font())
                wide.setPixelSize(max(8, int(r * 1.15)))
                wide.setBold(True)
                p.setFont(wide)
                w = max(r, p.fontMetrics().horizontalAdvance(label) / 2 + r * 0.45) if len(label) > 2 else r
                for pen in (QPen(QColor(INK), 6.4), QPen(QColor(PICKED), 3.6)):
                    p.setPen(pen)
                    p.drawRoundedRect(QRectF(c.x() - w - 4.5, c.y() - r - 4.5, 2 * w + 9, 2 * r + 9), r + 4.5, r + 4.5)
            if chosen and square:
                draw_badge(p, c, r, color, label, seen, True, True, board=True)
            else:
                stamp_badge(p, c, r, color, label, seen, square, board=True)
        p.setOpacity(full)
        if self.show_space:  # 숫자는 선수 점에 가리지 않게 맨 위에
            dots = list(self.put.values())
            for team, color, _, pts, m in self.shapes if self._roomy() else ():
                if self.focus > 0.5 and team in self.faint_teams:
                    continue
                for i, j, d in m.pairs:
                    self._tag(p, self._free(self.pt(pts[i]), self.pt(pts[j]), dots, r + 9), f"{d:.0f}m", self._ink(color), 11)
        self.paint_notes(p)

    def _paint_moved(self, p: QPainter, at: dict, full: float):
        """옮겨 놓은 선수가 실제로 있던 자리(빈 점선 동그라미)와 거기서 이어지는 점선"""
        k = self.note_scale()
        for who, m in self.moved.items():
            if not m.here:
                continue
            a, c, tone = self.pt(m.a), self.pt(at[who]), self._ink(m.color)
            p.setOpacity(full * (1 - self.focus * (1 - self.faint.get(who, 1.0))))
            p.setBrush(QColor(255, 255, 255, 150))
            p.setPen(QPen(tone, 1.8 * k, Qt.DotLine))
            p.drawEllipse(a, 8 * k, 8 * k)
            p.setPen(QPen(QColor(ON_LIGHT.get(m.line, m.line)), 2.6 * k, Qt.DotLine, Qt.RoundCap))
            p.drawLine(a, c)
        p.setOpacity(full)

    def _sheet(self, p: QPainter, ground: QRectF, paper: str, line: str):
        """빈 경기장 한 장. 재생하는 동안 바뀌지 않으므로 크기나 색이 달라질 때만 새로 그려 두고 붙여 쓴다."""
        k = p.deviceTransform().m11()
        key = (self.width(), self.height(), k, self._scale(), self.pitch.length, self.pitch.width, self.theme.BG, paper, line)
        sheet = self._sheets.get((paper, line))
        if sheet is None or sheet[0] != key:
            im = QImage(int(np.ceil(self.width() * k)), int(np.ceil(self.height() * k)), QImage.Format_RGB32)
            im.setDevicePixelRatio(k)
            im.fill(QColor(self.theme.BG))
            q = QPainter(im)
            q.setRenderHint(QPainter.Antialiasing)
            q.fillRect(ground, QColor(paper))
            self._lines(q, QColor(line))
            q.end()
            sheet = self._sheets[paper, line] = key, im
        p.drawImage(QPointF(0, 0), sheet[1])

    def _lines(self, p: QPainter, color: QColor):
        """경기장 선, 점, 골대"""
        L, W = self.pitch.length, self.pitch.width
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(color, 1.7))
        for pts in pitch_shapes(self.pitch).values():
            p.drawPolyline(self._poly(pts))
        for x, d in ((0, -2), (L, 2)):
            p.drawPolyline(self._poly([(x, W / 2 - 3.66), (x + d, W / 2 - 3.66), (x + d, W / 2 + 3.66), (x, W / 2 + 3.66)]))
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        for x in (11, L / 2, L - 11):
            p.drawEllipse(self.pt((x, W / 2)), 2.2, 2.2)
        p.setBrush(Qt.NoBrush)

    def _paint_marking(self, p: QPainter, ground: QRectF):
        """선 고르기: 영상 위의 선과 같은 색이 보이도록 짙은 판에 그린다."""
        p.fillRect(ground, QColor("#0d1b16" if self.theme.dark else "#1d2022"))
        p.setBrush(Qt.NoBrush)
        for name, pts in pitch_shapes(self.pitch).items():
            on = name in self.used or name == self.line
            p.setPen(QPen(QColor(LINE_NOW if name == self.line else "#ffffff" if name == self.hover else LINE_DONE if on else "#8fa0ab"),
                          5 if name == self.line else 4 if name == self.hover else 3 if on else 1.8))
            p.drawPolyline(self._poly(pts))
        p.setPen(QColor("white"))
        p.drawText(QRectF(ground.x(), ground.bottom() - 26 - 3 * self._scale()[0], ground.width(), 24), Qt.AlignCenter, "▼ 카메라가 있는 쪽")

    def _roomy(self) -> bool:
        """판 안에 글자를 적어도 될 만큼 넓은지. 좁으면 숫자는 옆 표나 영상 아래 표에서 본다."""
        return self.letters and self.width() >= 420

    @staticmethod
    def _free(a: QPointF, b: QPointF, dots, room: float) -> QPointF:
        """두 선수 사이에서 다른 선수의 번호를 가리지 않는 글자 자리"""
        mid, d = (a + b) / 2, b - a
        n = max(1.0, float(np.hypot(d.x(), d.y())))
        side = QPointF(-d.y() / n, d.x() / n)
        best, far = mid, -1.0
        for k in (0, 0.6, -0.6, 1.1, -1.1, 1.5, -1.5):
            q = mid + side * (k * room)
            near = min((float(np.hypot(q.x() - c.x(), q.y() - c.y())) for c in dots), default=room)
            if near >= room:
                return q
            if near > far:
                best, far = q, near
        return best

    def _tag(self, p: QPainter, c: QPointF, text: str, color: QColor, size=12):
        size = round(size * max(1.0, self._scale()[0] / 9))
        f = QFont(p.font())
        f.setPixelSize(size)
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        w, h = p.fontMetrics().horizontalAdvance(text) + 8, size + 6
        box = QRectF(c.x() - w / 2, c.y() - h / 2, w, h)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 235))
        p.drawRoundedRect(box, 4, 4)
        p.setPen(color)
        p.drawText(box, Qt.AlignCenter, text)

    def _ruler(self, p: QPainter, a: float, b: float, at: float, text: str, color: QColor, k: float, upright=False):
        """가장자리의 자 하나. a~b는 재는 구간(화면 위치), at은 자가 놓일 줄. 글이 안 들어가면 자 옆에 적는다."""
        p.save()
        f = QFont(p.font())
        f.setFamilies(TITLE_FONTS)
        f.setPixelSize(round(15 * k))
        f.setWeight(QFont.Bold)
        p.setFont(f)
        m = p.fontMetrics()
        words = text.split(" ")  # 세로 자에서는 한 줄에 한 낱말씩
        row = m.height() * 0.86
        size = len(words) * row if upright else m.horizontalAdvance(text)
        wide = max(map(m.horizontalAdvance, words)) + 4 if upright else size
        inside = b - a > size + 30 * k
        mid, gap = (a + b) / 2, size / 2 + 7 * k
        put = (lambda t, u: QPointF(at + u, t)) if upright else (lambda t, u: QPointF(t, at + u))
        p.setPen(QPen(color, 1.8 * k))
        for t in (a, b):
            p.drawLine(put(t, -5 * k), put(t, 5 * k))
        for t, u in (((a, mid - gap), (mid + gap, b)) if inside else ((a, b),)):
            p.drawLine(put(t, 0), put(u, 0))
        if not inside:
            end = self.height() if upright else self.width()
            mid = b + gap + 3 * k if b + 2 * gap < end - 4 else a - gap - 3 * k
        if upright:
            box = QRectF(at - wide / 2, mid - size / 2, wide, row)
            for n, word in enumerate(words):
                p.drawText(box.translated(0, n * row), Qt.AlignCenter, word)
        else:
            p.drawText(QRectF(mid - size / 2 - 2, at - m.height() / 2, size + 4, m.height()), Qt.AlignCenter, text)
        p.restore()

    def _draw_shape(self, p: QPainter, team: int, color: QColor, name: str, pts, m):
        """팀 모양, 폭·깊이, 수비 라인, 선수 간격. 거리는 판 가장자리의 자에, 판이 작으면 판 안에 적는다."""
        x1, y1, x2, y2 = m.box
        k, dark = self._ruled(), self._ink(color)
        edge = lifted(color) if self.theme.dark else dark  # 판 둘레에 적는 글자색
        s, ox, oy = self._scale()
        L, W = self.pitch.length, self.pitch.width
        if self.show_hull and len(m.hull) > 2:
            fill = QColor(dark)
            fill.setAlpha(26)
            p.setPen(QPen(dark, 1.8))
            p.setBrush(fill)
            p.drawPolygon(self._poly(m.hull))
        p.setBrush(Qt.NoBrush)
        if self.show_space:
            p.setPen(QPen(dark, 1.6))
            for i, j, _ in m.pairs:
                p.drawLine(self.pt(pts[i]), self.pt(pts[j]))
        if not m.enough:
            pass  # 몇 명만 보일 때의 폭과 깊이는 팀의 것이 아니다
        elif self.show_box and k:
            self._ruler(p, ox + x1 * s, ox + x2 * s, oy - 3 * s - (44 - 27 * team) * k, f"깊이 {m.depth:.0f}m{m.more}", edge, k)
            self._ruler(p, oy + y1 * s, oy + y2 * s, ox - 3 * s - (68 - 44 * team) * k, f"폭 {m.width:.0f}m{m.more}", edge, k, True)
        elif self.show_box and self.rulers:
            y, x = (y1 - 2.2, x1 - 2.2) if team == 0 else (y2 + 2.2, x2 + 2.2)
            p.setPen(QPen(dark, 2))
            for a, b, t in (((x1, y), (x2, y), (0, .8)), ((x, y1), (x, y2), (.8, 0))):
                p.drawLine(self.pt(a), self.pt(b))
                for q in (a, b):
                    p.drawLine(self.pt((q[0] - t[0], q[1] - t[1])), self.pt((q[0] + t[0], q[1] + t[1])))
            if self._roomy():
                self._tag(p, self.pt(((x1 + x2) / 2, y)), f"깊이 {m.depth:.0f}m{m.more}", dark)
                self._tag(p, self.pt((x, (y1 + y2) / 2)), f"폭 {m.width:.0f}m{m.more}", dark)
        goal = 0.0 if abs(m.line - m.line_x) < abs(m.line - (L - m.line_x)) else L
        if self.show_line and not m.line_known:
            if k:  # 자를 그리는 대신 자기 골대 쪽에 까닭을 적는다
                f = QFont(p.font())
                f.setPixelSize(round(13 * k))
                f.setWeight(QFont.Medium)
                p.setFont(f)
                p.setPen(edge)
                p.drawText(QRectF(ox, oy + (W + 3) * s + (3 + 26 * team) * k, L * s, 24 * k),
                           Qt.AlignVCenter | (Qt.AlignRight if goal else Qt.AlignLeft), f"{name} 맨 뒤 선수는 화면 밖일 수 있음")
        elif self.show_line:
            p.setPen(QPen(dark, 2.2, Qt.DashLine))
            p.drawLine(self.pt((m.line_x, 0)), self.pt((m.line_x, W)))
            text = f"{name} 수비 라인 {m.line:.0f}m"
            if k:  # 자기 골라인부터 맨 뒤 선수까지
                a, b = sorted((ox + goal * s, ox + m.line_x * s))
                self._ruler(p, a, b, oy + (W + 3) * s + (15 + 26 * team) * k, text, edge, k)
            elif self.rulers and self._roomy():
                y = -1.2 if team == 0 else W + 1.2
                self._tag(p, self.pt((min(max(m.line_x, 12), L - 12), y)), text, dark)


class BoardView(BoardPaint, NoteMouse, QWidget):
    line_chosen = Signal(str)
    picked = Signal(object)
    placed = Signal(float, float)
    dragged = Signal(int, float, float, bool)  # 번호, 위치, 끝났는지
    drawing = Signal(object, object, bool)
    missed = Signal()
    note_picked = Signal(int)
    note_moved = Signal(int, float, float, bool)
    lifted = Signal(int)
    carried = Signal(int, float, float, bool)

    def __init__(self):
        QWidget.__init__(self)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setMouseTracking(True)
        self._state()
        self._mouse_state()

    def paintEvent(self, _):
        self.paint(QPainter(self))

    def mouseMoveEvent(self, e):
        if self.marking:
            self.hover = self._nearest_line(e.position())
            self.setCursor(Qt.PointingHandCursor if self.hover else Qt.ArrowCursor)
            if self.hover:
                QToolTip.showText(e.globalPosition().toPoint(), LINE_NAMES[self.hover], self)
            self.update()
        elif self.drag is not None and e.buttons() & Qt.LeftButton:
            self.dragged.emit(self.drag, *self.to_field(e.position()), False)
        elif not self.note_move(e):
            self.setCursor(Qt.CrossCursor if self.placing else self.pointer(e.position()))

    def mouseReleaseEvent(self, e):
        if self.drag is not None:
            who, self.drag = self.drag, None
            self.dragged.emit(who, *self.to_field(e.position()), True)
        elif not self.marking:
            self.note_release(e)

    def field_at(self, q: QPointF):
        return self.to_field(q)

    ground_at = field_at

    def player_at(self, q: QPointF):
        best, who = 18.0, None
        for pid, _, xy, *_ in self.players:
            v = (self.put.get(pid) if self.letters and pid in self.put else self.pt(xy)) - q
            d = float(np.hypot(v.x(), v.y()))
            if d < best:
                best, who = d, pid
        return who

    def foot_of(self, who: int) -> QPointF:
        return self.pt(next(q[2] for q in self.players if q[0] == who))

    def leaveEvent(self, _):
        self.hover = None
        self.setCursor(Qt.ArrowCursor)
        self.update()

    def mousePressEvent(self, e):
        if self.marking:
            n = self._nearest_line(e.position())
            if n:
                self.line_chosen.emit(n)
            return
        if self.placing:
            self.placed.emit(*self.to_field(e.position()))
            return
        if self.note_press(e):
            return
        who = self.player_at(e.position())
        square = any(q[0] == who and q[6] for q in self.players)
        if who is None and self.notes_live and self._grab(self.note_at(e.position(), inside=True), e.position()):
            return
        self.picked.emit(who)
        self.drag = who if square else None


class Timeline(QWidget):
    moved = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(48)
        self.setCursor(Qt.PointingHandCursor)
        self.count, self.fps, self.pos = 1, 30.0, 0
        self.anchors: list[int] = []
        self.doubt = None
        self.spans: list = []  # 고른 선수가 나오는 구간 (색, 시작, 끝)
        self.keys: list[int] = []  # 직접 놓은 점을 옮긴 시점
        self.notes: list = []  # 그림이 보이는 구간 (색, 시작, 끝)
        self.near = Glide(self, self.update, 140)  # 마우스를 올리면 손잡이가 커진다

    def _x(self, i):
        return 10 + (self.width() - 20) * i / max(1, self.count - 1)

    def _go(self, e):
        t = (e.position().x() - 10) / max(1, self.width() - 20)
        self.moved.emit(int(round(min(1, max(0, t)) * (self.count - 1))))

    mousePressEvent = _go

    def enterEvent(self, _):
        self.near.to(1)

    def leaveEvent(self, _):
        self.near.to(0)

    def mouseMoveEvent(self, e):
        if e.buttons():
            self._go(e)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        y = 22

        def fill(color):  # 막대 바탕과 비슷한 색은 가는 테를 둘러 보이게 한다
            p.setBrush(QColor(color))
            p.setPen(QPen(QColor(C.FOOT_INK), 1) if contrast(color, C.FOOT) < 1.7 else Qt.NoPen)

        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C.TRACK))
        p.drawRoundedRect(QRectF(10, y - 3, self.width() - 20, 6), 3, 3)
        p.setBrush(QColor(C.TRACK_ON))
        p.drawRoundedRect(QRectF(10, y - 3, self._x(self.pos) - 10, 6), 3, 3)
        if self.doubt is not None:
            p.setBrush(QColor("#ffb454" if C.dark else "#d97a00"))
            bad = np.flatnonzero(np.diff(np.concatenate([[0], (self.doubt > 0.3).astype(int), [0]])))
            for a, b in zip(bad[::2], bad[1::2]):
                p.drawRect(QRectF(self._x(a), y + 5, max(2, self._x(b) - self._x(a)), 3))
        for color, a, b in self.spans:
            fill(color)
            p.drawRoundedRect(QRectF(self._x(a), y + 12, max(3, self._x(b) - self._x(a)), 6), 3, 3)
        fill("#ffe14d")
        for k in self.keys:
            p.drawEllipse(QPointF(self._x(k), y + 15), 5, 5)
        fill("#ffd166")
        for a in self.anchors:
            x = self._x(a)
            p.drawPolygon(QPolygonF([QPointF(x - 6, 3), QPointF(x + 6, 3), QPointF(x, 13)]))
        for color, a, b in self.notes:  # 그림: 나타나는 시점은 점, 보이는 동안은 가는 줄
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color if C.dark else ON_LIGHT.get(color, color)))
            p.drawRect(QRectF(self._x(a), 7, max(2, self._x(b) - self._x(a)), 2))
            p.drawEllipse(QPointF(self._x(a), 8), 5, 5)
        p.setPen(QPen(QColor(C.FOOT if C.dark else "white"), 3))
        p.setBrush(QColor(C.TRACK_ON))
        r = 8 + 2 * self.near.value
        p.drawEllipse(QPointF(self._x(self.pos), y), r, r)
