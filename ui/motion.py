"""화면의 움직임. 짧게(0.3초 안쪽), 빠르게 시작해 부드럽게 멈춘다.

무엇이 어디로 바뀌었는지 알려 줄 때만 쓴다. 재생의 박자(Beat, pace)도 여기서 맞춘다.
윈도우에서 애니메이션을 꺼 둔 사람에게는 바로 바뀐 화면을 보여준다.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from functools import lru_cache

from PySide6.QtCore import QCoreApplication, QEasingCurve, QEvent, QObject, QPointF, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QProgressBar, QWidget

EASE = QEasingCurve(QEasingCurve.BezierSpline)
EASE.addCubicBezierSegment(QPointF(0.23, 1), QPointF(0.32, 1), QPointF(1, 1))


@lru_cache(1)
def allowed() -> bool:
    """윈도우 설정의 '애니메이션 표시'가 켜져 있는지"""
    if sys.platform != "win32":
        return True
    import ctypes
    on = ctypes.c_int(1)
    ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)
    return bool(on.value)


class Beat(QObject):
    """모니터가 화면을 새로 그릴 때마다 timeout을 보낸다(60Hz면 초당 60번, 120Hz면 120번).

    보통 시계로 재면 화면이 바뀌는 순간과 어긋나 같은 장면이 두 번 나오거나 건너뛰어 끊겨 보인다.
    Mac은 뒤에서 기다리는 일을 0.1초씩 묶어 늦추므로(초당 12번만 나옴) Qt의 정밀 시계를 쓴다.
    """
    timeout = Signal()
    KIND = QEvent.Type(QEvent.registerEventType())

    def __init__(self, parent):
        super().__init__(parent)
        self._run, self._sent, self._clock = None, False, None
        if sys.platform != "win32":
            self._clock = QTimer(self)
            self._clock.setTimerType(Qt.PreciseTimer)
            self._clock.timeout.connect(self._post)
        QCoreApplication.instance().aboutToQuit.connect(self.stop)

    def isActive(self) -> bool:
        return self._run is not None

    def start(self):
        if self._run is None:
            self._run, self._sent = threading.Event(), False
            if self._clock:
                self._clock.start(round(1000 / self.rate()))
                return
            threading.Thread(target=self._watch, args=(self._run, 1 / self.rate()), daemon=True).start()

    def stop(self):
        if self._run is not None:
            self._run.set()
            self._run = None
            if self._clock:
                self._clock.stop()

    def rate(self) -> float:
        screen = self.parent().screen() if self.parent() else None
        return min(240.0, max(30.0, screen.refreshRate() if screen else 60.0))

    def _watch(self, over, gap):
        wait = _screen_wait()
        while not over.is_set():
            t = time.perf_counter()
            if not wait() or time.perf_counter() - t < gap / 20:  # 화면에 맞출 수 없는 PC에서는 시계로
                over.wait(gap)
            if over.is_set():
                return
            try:
                self._post()
            except RuntimeError:  # 창이 이미 닫힘
                return

    def _post(self):
        if not self._sent:  # 앞의 것을 아직 못 그렸으면 쌓지 않는다
            self._sent = True  # 그리기(LowEventPriority)보다 앞서지 않게 해서, 느린 PC에서도 그릴 틈을 준다
            QCoreApplication.postEvent(self, QEvent(self.KIND), Qt.LowEventPriority.value)

    def event(self, e):
        if e.type() != self.KIND:
            return super().event(e)
        self._sent = False
        if self._run is not None:
            self.timeout.emit()
        return True


def _screen_wait():
    """다음 화면이 그려질 때까지 기다리는 함수. 기다리지 못했으면 False를 준다."""
    if sys.platform == "win32":
        import ctypes
        try:
            flush = ctypes.windll.dwmapi.DwmFlush
            return lambda: flush() == 0
        except (OSError, AttributeError) as exc:
            logging.info("화면 박자를 읽지 못함: %s", exc)
    return lambda: False


def pace(exact: float, last: int, step: float) -> int:
    """보여줄 장면 번호. exact: 시계로 셈한 자리, step: 화면이 한 번 바뀔 때 넘어가는 장면 수.

    영상과 모니터의 빠르기가 거의 같으면(59.94와 60) 꼭 한 장씩 넘기고, 한 장쯤 어긋났을 때만 시계에 맞춘다.
    """
    n = round(step)
    if n >= 1 and abs(step - n) < 0.02 * n and abs(exact - last - n) < 0.9:
        return last + n
    return max(last, int(exact))


def ease(x: float) -> float:
    return EASE.valueForProgress(min(1.0, max(0.0, x)))


def _run(anim: QVariantAnimation, start, end):
    """값을 갈아 끼우는 동안에는 알리지 않는다(Qt가 옛 시간으로 계산한 엉뚱한 값을 한 번 보낸다)."""
    anim.stop()
    anim.blockSignals(True)
    anim.setStartValue(start)
    anim.setEndValue(end)
    anim.setCurrentTime(0)
    anim.blockSignals(False)
    anim.start()


class Glide(QObject):
    """0~1 사이를 부드럽게 오가는 값. 움직이는 도중에 방향을 바꿔도 그 자리에서 이어진다."""

    def __init__(self, parent, change, ms=180, value=0.0):
        super().__init__(parent)
        self.value = self.goal = value
        self.change = change
        self.anim = QVariantAnimation(self, duration=ms, easingCurve=EASE)
        self.anim.valueChanged.connect(self._step)

    def _step(self, v):
        self.value = float(v)
        self.change()

    def to(self, goal: float):
        if goal == self.goal:
            return
        self.goal = goal
        if not allowed():
            self.anim.stop()
            return self._step(goal)
        _run(self.anim, float(self.value), float(goal))

    def put(self, value: float):
        """움직임 없이 바로 바꾼다."""
        self.anim.stop()
        self.value = self.goal = value


class _Veil(QWidget):
    """잠깐 위에 덮이는 그림. 누르기는 아래 화면이 그대로 받는다."""

    def __init__(self, host: QWidget, ms: int):
        super().__init__(host)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setGeometry(host.rect())
        old = getattr(host, "_veil", None)
        if old is not None:
            old.stop()
        host._veil = self
        self.go = Glide(self, self._step, ms)

    def _step(self):
        self.stop() if self.go.value >= 1 else self.update()

    def stop(self):
        host = self.parentWidget()
        if host is not None and getattr(host, "_veil", None) is self:
            host._veil = None
            self.go.anim.stop()
            self.hide()
            self.deleteLater()


class _Fade(_Veil):
    def __init__(self, host, ms):
        self.pic = host.grab()
        super().__init__(host, ms)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setOpacity(1 - self.go.value)
        p.drawPixmap(0, 0, self.pic)


def crossfade(host: QWidget, change, ms=170):
    """change()로 바뀐 화면이 앞 화면 위로 스며들듯 나타난다."""
    if not (allowed() and host.isVisible()):
        return change()
    veil = _Fade(host, ms)
    veil.show()
    try:
        return change()
    finally:
        veil.raise_()
        veil.go.to(1.0)


class _Flight(_Veil):
    """화면 조각들이 옛 자리에서 새 자리로 커지거나 작아지며 옮겨 간다."""

    def __init__(self, host, ms, where, ground):
        self.where, self.ground = where, ground
        self.whole, self.before, self.after = host.grab(), where(), None
        super().__init__(host, ms)

    def begin(self):
        if self.go.goal or not self.isVisible():
            return
        self.after = self.where()
        self.go.to(1.0)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        if self.after is None:
            return p.drawPixmap(0, 0, self.whole)
        t = self.go.value
        for _, spot, _ in self.after:
            p.fillRect(spot, QColor(self.ground))
        for (a, _, old), (b, _, new) in zip(self.before, self.after):
            at = QRectF(*(x + (y - x) * t for x, y in zip(a.getRect(), b.getRect())))
            p.setOpacity(1)
            p.drawPixmap(at, old, QRectF(old.rect()))
            p.setOpacity(t)
            p.drawPixmap(at, new, QRectF(new.rect()))


def fly(host: QWidget, change, where, ground: str, ms=260):
    """where() → [(그림 자리, 칸 전체 자리, 그림)]. change() 앞뒤의 자리를 이어 움직인다."""
    if not (allowed() and host.isVisible()):
        return change()
    veil = _Flight(host, ms, where, ground)
    veil.show()
    change()
    veil.raise_()
    # 새 자리의 크기는 화면이 한 번 정리된 뒤에 정해진다
    QTimer.singleShot(0, veil, lambda: QTimer.singleShot(0, veil, lambda: QTimer.singleShot(0, veil, veil.begin)))


class SmoothBar(QProgressBar):
    """뚝뚝 끊기지 않고 이어서 차오르는 진행 막대"""

    def __init__(self, **kw):
        super().__init__(textVisible=False, **kw)
        self.anim = QVariantAnimation(self, duration=450, easingCurve=EASE)
        self.anim.valueChanged.connect(lambda v: super(SmoothBar, self).setValue(int(v)))

    def setValue(self, value: int):
        self.anim.stop()
        if value <= self.value() or not self.isVisible() or not allowed() or self.maximum() == 0:
            return super().setValue(value)
        _run(self.anim, self.value(), value)
