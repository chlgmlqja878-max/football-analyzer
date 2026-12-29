"""실행기 아이콘과 체크 표시를 그린다. (다시 만들 때만 실행)"""
import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen

sys.path.insert(0, str(Path(__file__).parents[1]))
from ui.logo import draw_mark

app = QGuiApplication(sys.argv)
here = Path(__file__).parent


def canvas(n):
    im = QImage(n, n, QImage.Format_ARGB32)
    im.fill(Qt.transparent)
    p = QPainter(im)
    p.setRenderHint(QPainter.Antialiasing)
    return im, p


def tile(n, pad=0.2, corner=0.2):
    """흰 바탕 위의 로고. 작은 크기에서도 선이 뭉개지지 않게 크기마다 새로 그린다."""
    im, p = canvas(n)
    edge = n * 0.03
    p.setPen(QPen(QColor("#c3ced4"), max(1.0, n * 0.012)))
    p.setBrush(QColor("white"))
    p.drawRoundedRect(QRectF(edge, edge, n - 2 * edge, n - 2 * edge), n * corner, n * corner)
    draw_mark(p, QRectF(n * pad, n * pad, n * (1 - 2 * pad), n * (1 - 2 * pad)), weight=96 if n <= 24 else 80 if n <= 48 else 66)
    p.end()
    return im


tile(1024).save(str(here / "icon.png"))
sizes = (16, 20, 24, 32, 40, 48, 64, 128, 256)
shots = []
for n in sizes:
    b = QBuffer()
    b.open(QIODevice.WriteOnly)
    tile(n, 0.12 if n <= 24 else 0.16 if n <= 48 else 0.2).save(b, "PNG")
    shots.append(bytes(b.data()))
head, at = struct.pack("<HHH", 0, 1, len(sizes)), 6 + 16 * len(sizes)
for n, d in zip(sizes, shots):
    head += struct.pack("<BBBBHHII", n % 256, n % 256, 0, 0, 1, 32, len(d), at)
    at += len(d)
(here / "icon.ico").write_bytes(head + b"".join(shots))

for name, n, width, color, pts in (("check_dark", 18, 2.6, "#10231d", ((4, 9.5), (8, 13.5), (14.5, 5))),
                                   ("check_mark", 18, 2.6, "#ffe23d", ((4, 9.5), (8, 13.5), (14.5, 5))),
                                   ("down", 12, 1.8, "#13212b", ((2, 4), (6, 8.5), (10, 4))),
                                   ("down_light", 12, 1.8, "#f3f1e4", ((2, 4), (6, 8.5), (10, 4)))):
    for k, tail in ((1, ""), (2, "@2x")):  # 화면 배율이 큰 PC에서는 @2x를 쓴다
        im, p = canvas(n * k)
        p.scale(k, k)
        p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline([QPointF(*q) for q in pts])
        p.end()
        im.save(str(here / f"{name}{tail}.png"))
