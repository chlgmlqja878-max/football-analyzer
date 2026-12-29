"""영상 위 표시가 선수를 가리지 않는지"""
import numpy as np
from PySide6.QtGui import QColor, QImage, QPainter

from core.pitch import Camera
from ui.views import VideoPaint


class Paint(VideoPaint):
    def __init__(self):
        self._state()
        self.notes = []

    def width(self):
        return 1920

    def height(self):
        return 1080


def draw(players, overlays):
    v = Paint()
    v.size_px, v.cam, v.show_names = (1920, 1080), Camera(50, 65, 4, 0, -0.08, 0, 1500, 1920, 1080), False
    v.image = QImage(1920, 1080, QImage.Format_RGB888)
    v.image.fill(QColor("black"))
    v.players, v.overlays = players, overlays
    out = QImage(1920, 1080, QImage.Format_RGB888)
    p = QPainter(out)
    v.paint(p)
    p.end()
    a = np.frombuffer(out.constBits(), np.uint8).reshape(1080, out.bytesPerLine())[:, :5760].reshape(1080, 1920, 3).copy()
    return v, a


def test_video_lines_are_see_through_and_pass_behind_players():
    line = np.array([[x, 40.0] for x in np.linspace(40, 60, 24)])
    white = QColor("white")
    v, a = draw([], [(white, line, False, False)])
    x, y = np.rint(v.cam.to_image([[50, 40.0]])[0]).astype(int)
    band = a[y - 6:y + 7]
    assert 60 < band[:, x].max() < 160  # 보이지만 영상이 비친다
    # 선 앞에 선 선수의 몸 자리에는 선이 없고, 옆에는 그대로 있다
    foot = np.array([x, y + 60.0])
    _, b = draw([(1, white, foot, 150.0, True, False, "1", False)], [(white, line, False, False)])
    assert b[y - 6:y + 7, x].max() == 0
    assert b[y - 6:y + 7, x + 120].max() == band[:, x + 120].max() > 60
