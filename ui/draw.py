"""화살표·구역·메모 그리기와, 마우스로 그리고 옮기는 공통 동작(영상과 작전판이 함께 쓴다)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF

from core.notes import ARROW, MOVE, PASS, TEXT, ZONE, Note


def field_points(n: Note) -> np.ndarray:
    """그림을 이루는 경기장 위의 점들"""
    a, b = np.array(n.a), np.array(n.b)
    if n.kind == TEXT:
        return a[None]
    if n.kind == ZONE:
        t = np.linspace(0, 2 * np.pi, 73)
        return (a + b) / 2 + np.column_stack([np.cos(t), np.sin(t)]) * abs(b - a) / 2
    t = np.linspace(0, 1, 40)[:, None]
    return a * (1 - t) + b * t


def _path(q: np.ndarray, ok: np.ndarray) -> QPainterPath:
    path, down = QPainterPath(), False
    for p, good in zip(q, ok):
        if good:
            path.lineTo(*p) if down else path.moveTo(*p)
        down = good
    return path


def _text_box(p: QPainter, text: str, c, k: float) -> QRectF:
    f = QFont(p.font())
    f.setPixelSize(round(16 * k))
    f.setBold(True)
    p.setFont(f)
    r = p.fontMetrics().boundingRect(0, 0, round(240 * k), 9999, _WRAP, text)
    w, h = r.width() + 18 * k, r.height() + 10 * k
    return QRectF(c[0] - w / 2, c[1] - h / 2, w, h)


_WRAP = Qt.AlignCenter | Qt.TextWordWrap | Qt.TextWrapAnywhere


# 밝은 작전판에서는 같은 색을 짙게 바꿔 그린다 (노랑, 하양, 빨강, 하늘)
ON_LIGHT = {"#ffe14d": "#c98a00", "#ffffff": "#13212b", "#ff5c5c": "#d62b37", "#4cc9f0": "#0b7fae"}


def draw_note(p: QPainter, n: Note, q: np.ndarray, ok: np.ndarray, k: float, chosen=False, light=False):
    """q: field_points를 화면으로 옮긴 점들, ok: 그릴 수 있는 점인지, k: 굵기 배율"""
    if not ok.any():
        return
    color, dark = (QColor(ON_LIGHT.get(n.color, n.color)), QColor(255, 255, 255, 220)) if light else (QColor(n.color), QColor(0, 0, 0, 150))
    p.setBrush(Qt.NoBrush)
    if n.kind == TEXT:
        box = _text_box(p, n.text, q[0], k)
        p.setPen(QPen(color, (3.5 if chosen else 2) * k))
        p.setBrush(QColor(255, 255, 255, 240) if light else QColor(12, 18, 24, 225))
        p.drawRoundedRect(box, 7 * k, 7 * k)
        p.setPen(QColor("#13212b" if light else "white"))
        p.drawText(box, _WRAP, n.text)
        return
    if n.kind == ZONE:
        path = _path(q, ok)
        if ok.all():
            fill = QColor(color)
            fill.setAlpha(50 if light else 70)
            p.fillPath(path, fill)
        p.setPen(QPen(dark, 5 * k))
        p.drawPath(path)
        p.setPen(QPen(color, (4 if chosen else 2.6) * k))
        p.drawPath(path)
        return
    w, head = 4.5 * k, None
    if ok[-1]:  # 화살촉: 화면에서 보이는 방향대로
        back = [i for i in range(len(q) - 1) if ok[i:].all() and np.hypot(*(q[-1] - q[i])) >= 15 * k]
        i = back[-1] if back else int(np.flatnonzero(ok)[0])
        d = q[-1] - q[i]
        size = np.hypot(*d)
        if size > 1:
            u = d / size
            side, base = np.array([-u[1], u[0]]) * 8.5 * k, q[-1] - u * 17 * k
            head = QPolygonF([QPointF(*q[-1]), QPointF(*(base + side)), QPointF(*(base - side))])
            keep = np.array([(q[-1] - x) @ u > 13 * k for x in q])
            ok = ok & keep
    path = _path(q, ok)
    for c, extra in ((dark, 3 * k), (color, 1.6 * k if chosen else 0)):
        pen = QPen(c, w + extra, Qt.SolidLine, Qt.FlatCap if n.kind == PASS else Qt.RoundCap, Qt.RoundJoin)
        if n.kind == PASS:
            pen.setDashPattern([a * w / (w + extra) for a in (2.6, 1.7)])
        p.setPen(pen)
        p.drawPath(path)
        if head:
            p.setPen(QPen(c, extra, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin) if extra else Qt.NoPen)
            p.setBrush(c)
            p.drawPolygon(head)
            p.setBrush(Qt.NoBrush)


def note_distance(n: Note, q: np.ndarray, ok: np.ndarray, k: float, pos: QPointF, painter_font: QFont) -> float:
    """누른 곳에서 그림까지의 거리(픽셀). 메모 상자 안이면 0"""
    if not ok.any():
        return np.inf
    at = np.array([pos.x(), pos.y()])
    if n.kind == TEXT:
        from PySide6.QtGui import QImage
        img = QImage(1, 1, QImage.Format_RGB32)
        p = QPainter(img)
        p.setFont(painter_font)
        box = _text_box(p, n.text, q[0], k)
        p.end()
        return 0.0 if box.contains(pos) else np.inf
    a, b = q[:-1], q[1:]
    use = ok[:-1] & ok[1:]
    if not use.any():
        return np.inf
    a, b = a[use], b[use]
    d = b - a
    t = np.clip(((at - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    return float(np.hypot(*(a + d * t[:, None] - at).T).min())


class NoteLayer:
    """화면에 그림을 보여주는 부분. project(점들)→(화면 점들, 그릴 수 있는지), note_scale()이 필요하다."""
    light_notes = False

    def _note_state(self):
        self.notes: list = []  # (그림, 선택됨)
        self.grown: dict = {}  # 나타나는 중인 그림의 번호 → 0~1

    def paint_notes(self, p: QPainter):
        for kind_text in (False, True):  # 메모는 늘 맨 위에
            for n, chosen in self.notes:
                if n.kind != MOVE and (n.kind == TEXT) == kind_text:  # 옮긴 선수는 선수들과 함께 그린다
                    g = self.grown.get(n.id, 1.0)
                    if g < 0.03:
                        continue
                    was = p.opacity()
                    if g < 1 and n.kind in (ARROW, PASS):  # 화살표는 시작한 곳에서 뻗어 나간다
                        n = replace(n, b=tuple(a + (b - a) * g for a, b in zip(n.a, n.b)))
                    elif g < 1:
                        p.setOpacity(was * g)
                    draw_note(p, n, *self.project(field_points(n)), self.note_scale(), chosen, self.light_notes)
                    p.setOpacity(was)


class NoteMouse(NoteLayer):
    """그림을 새로 그리거나(도구를 고른 때) 이미 있는 그림을 눌러 옮긴다. 신호는 화면 쪽 클래스가 갖고 있다."""

    def _mouse_state(self):
        self._note_state()
        self.tool = None  # 고른 도구
        self.notes_live = False  # 그림을 누를 수 있는 상태인지
        self._from, self._held = None, None
        self._carry = None  # 옮기는 중인 선수: [번호, 누른 곳에서 발까지, 누른 곳, 마지막 자리]

    def note_at(self, pos: QPointF, inside=False):
        best, who = 11.0, None
        for n, _ in self.notes:
            if n.kind == MOVE:
                continue
            q, ok = self.project(field_points(n))
            d = note_distance(n, q, ok, self.note_scale(), pos, self.font())
            if inside and n.kind == ZONE and ok.all() and QPolygonF([QPointF(*x) for x in q]).containsPoint(pos, Qt.OddEvenFill):
                d = 0.0
            if d < best or (d == best and d == 0):
                best, who = d, n.id
        return who

    def note_press(self, e) -> bool:
        """그림과 관련된 누르기였으면 True"""
        pos = e.position()
        if self.tool == MOVE:
            self._lift(self.player_at(pos), pos)
            return True
        if self.tool:
            self._from = self.field_at(pos)
            if self._from is None:
                self.missed.emit()
            else:
                self.drawing.emit(self._from, self._from, self.tool == TEXT)
                if self.tool is None or self.tool == TEXT:
                    self._from = None
            return True
        if not self.notes_live:
            return False
        who = self.player_at(pos)  # 이미 옮긴 선수는 도구를 켜지 않아도 다시 끌 수 있다
        return self._lift(who if who in self.moved else None, pos) or self._grab(self.note_at(pos), pos)

    def _lift(self, who, pos) -> bool:
        if who is None:
            return False
        self._carry = [who, pos - self.foot_of(who), pos, None]  # 몸이나 이름표를 잡아도 발밑이 따라오게
        self.setCursor(Qt.ClosedHandCursor)
        self.lifted.emit(who)
        return True

    def pointer(self, pos):
        """도구에 맞는 마우스 모양"""
        if self.tool == MOVE or (not self.tool and self.notes_live and self.moved):
            who = self.player_at(pos)
            if who is not None and (self.tool or who in self.moved):
                return Qt.OpenHandCursor
            return Qt.ArrowCursor
        return Qt.CrossCursor if self.tool else Qt.ArrowCursor

    def _grab(self, who, pos) -> bool:
        if who is None:
            return False
        self.note_picked.emit(who)
        at = self.field_at(pos)
        self._held = (who, at, pos) if at else None
        return True

    def note_move(self, e) -> bool:
        if not e.buttons() & Qt.LeftButton:
            return False
        if self._carry:
            who, off, pos, last = self._carry
            if last or (e.position() - pos).manhattanLength() > 3:
                at = self.ground_at(e.position() - off)
                if at:
                    self._carry[3] = at
                    self.carried.emit(who, *at, False)
            return True
        at = self.field_at(e.position())
        if self._from:
            if at:
                self.drawing.emit(self._from, at, False)
            return True
        if self._held:
            who, a, pos = self._held
            if at and (e.position() - pos).manhattanLength() > 3:
                self.note_moved.emit(who, at[0] - a[0], at[1] - a[1], False)
            return True
        return False

    def note_release(self, e) -> bool:
        if self._carry:
            (who, _, _, last), self._carry = self._carry, None
            if last:
                self.carried.emit(who, *last, True)
            self.setCursor(self.pointer(e.position()))
            return True
        at = self.field_at(e.position())
        if self._from:
            a, self._from = self._from, None
            self.drawing.emit(a, at, True) if at else self.drawing.emit(a, a, True)
            return True
        if self._held:
            (who, a, _), self._held = self._held, None
            self.note_moved.emit(who, *((at[0] - a[0], at[1] - a[1]) if at else (0.0, 0.0)), True)
            return True
        return False
