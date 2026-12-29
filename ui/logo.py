"""로고. 손잡이에서 시작한 선 하나가 공을 감싸 돌며 돋보기가 된다(축구 + 분석)."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .theme import C

INK = "#13212b"


def draw_mark(p: QPainter, at: QRectF, color=INK, weight=66):
    """at(정사각형) 안에 그린다. 모든 치수는 1000칸 기준"""
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    p.translate(at.topLeft())
    p.scale(at.width() / 1000, at.height() / 1000)
    c, r = QPointF(425, 425), 340
    spot = lambda far, deg: QPointF(c.x() + far * math.cos(math.radians(deg)), c.y() - far * math.sin(math.radians(deg)))
    line = QPainterPath(QPointF(925, 925))
    line.lineTo(spot(r, -45))
    line.arcTo(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), -45, 318)
    p.setPen(QPen(QColor(color), weight, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    p.drawPath(line)
    p.setPen(QPen(QColor(color), 28, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(QColor(color))
    p.drawPolygon(QPolygonF([spot(130, 90 + 72 * k) for k in range(5)]))
    p.restore()


class Mark(QWidget):
    """화면에 놓는 로고"""

    def __init__(self, size=52):
        super().__init__()
        self.setFixedSize(size, size)

    def paintEvent(self, _):
        draw_mark(QPainter(self), QRectF(self.rect()), C.ACCENT)
