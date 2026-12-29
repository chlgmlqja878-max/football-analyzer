"""분석 표시와 그림이 들어간 MP4 저장."""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QGridLayout, QLabel)

from core.analysis import Cancelled
from core.cutout import cut_key, cut_note
from core.ghost import missing, plate
from core.metrics import FEW
from core.notes import MOVE, starts
from core.pitch import Pitch
from core.project import Result
from core.sound import load_sound, with_holds, write_wav
from core.video_io import _HIDE, Clip, VideoError

from .common import FONTS, Switch
from .motion import ease
from .compose import Look, compose
from .theme import C
from .views import BoardPaint, VideoPaint, contrast, team_color

PIP, SIDE, VIDEO, BOARD = "pip", "side", "video", "board"
LAYOUTS = (("영상 크게, 작전판은 구석에 작게", PIP), ("영상과 작전판 나란히", SIDE), ("영상만", VIDEO), ("작전판만", BOARD))


class _Canvas:
    """창 없이 그릴 때의 크기"""

    def __init__(self, w: int, h: int):
        self._w, self._h = w, h
        self._note_state()
        self._state()

    def width(self):
        return self._w

    def height(self):
        return self._h


class VideoCanvas(_Canvas, VideoPaint):
    pass


class BoardCanvas(_Canvas, BoardPaint):
    pass


@dataclass
class Options:
    layout: str = PIP
    hold: float = 3.0  # 그림이 나타나는 순간 멈추는 시간(초)
    sound: bool = True


def plan(layout: str, size, pitch=Pitch()) -> tuple[tuple[int, int], tuple | None, tuple | None]:
    """전체 크기와 영상·작전판 자리 (x, y, 너비, 높이). 모두 짝수"""
    even = lambda x: int(round(x / 2)) * 2
    ratio = size[0] / size[1]
    if layout == SIDE:
        h = 720
        vw = even(h * ratio)
        look = (pitch.length + 6) / (pitch.width + 6)
        bw = even(min(768, 560 * look))
        bh = even(bw / look)
        # 작전판은 옆 칸의 가운데에, 그 아래에 팀 표(124)를 둔다
        return (vw + 800, h), (0, 0, vw, h), (vw + even((800 - bw) / 2), even((h - bh - 124) / 2), bw, bh)
    W, H = even(1080 * ratio), 1080
    if layout == BOARD:
        return (1620, 1216), None, (0, 0, 1620, 1080)  # 아래는 팀 표 자리. 겹치면 작전판 아래의 글을 가린다
    if layout == VIDEO:
        return (W, H), (0, 0, W, H), None
    bw = even(W * 0.3)
    bh = even(bw * (pitch.width + 6) / (pitch.length + 6))
    # 카메라가 옆줄 가까이 낮게 있어 아래쪽은 대개 빈 잔디다. 위쪽에 두면 먼 쪽 선수를 가린다
    return (W, H), (0, 0, W, H), (W - bw - 16, H - bh - 14, bw, bh)


class Painter:
    """장면 번호를 주면 완성된 그림 한 장을 만든다."""

    def __init__(self, clip: Clip, r: Result, look: Look, notes, layout: str, cancelled=lambda: False):
        self.clip, self.r, self.look, self.notes = clip, r, look, notes
        self.size, self.v_at, self.b_at = plan(layout, clip.size, r.pitch)
        # 보이지 않는 쪽도 계산에는 필요해서 작게 만들어 둔다
        self.v = VideoCanvas(*(self.v_at or (0, 0, 64, 36))[2:])
        self.b = BoardCanvas(*(self.b_at or (0, 0, 64, 44))[2:])
        if self.v_at:
            memo, moves = {}, [n for n in notes if n.kind == MOVE]
            self.v.cuts = {cut_key(n): cut_note(clip, r, n, cancelled, memo) for n in moves if not cancelled()}
            for n, k in missing(moves, {}, len(r.cams), clip.fps):
                self.v.plates[(*cut_key(n), k)] = plate(clip, r, n, k, cancelled, memo)
        self.v.size_px, self.v.pitch, self.b.pitch = clip.size, r.pitch, r.pitch
        self.b.theme = C.theme  # 저장하는 동안 화면 모드를 바꿔도 영상의 색은 그대로
        self.b.rulers = layout == BOARD  # 자는 큰 판에만. 작은 판의 거리는 표에 크게 적는다
        self.b.letters = layout != PIP
        self.layout = layout
        self.grow = max(1, round(0.4 * clip.fps))  # 그림이 나타나는 데 걸리는 장 수
        self.last_spot = None

    def growing(self, i: int, held=0, hold=0) -> dict:
        """i번째 장에서 held장째 멈춰 있을 때, 아직 나타나는 중인 그림들. hold는 그림마다 멈추는 장 수"""
        ages = {n.id: held if n.start == i else i - n.start + hold for n in self.notes if n.visible(i)}
        return {who: ease((a + 1) / self.grow) for who, a in ages.items() if a + 1 < self.grow}

    def image(self, i: int, grown: dict | None = None) -> QImage:
        """grown이 None이면 앞뒤 장과 상관없이 다 나타난 모습으로 그린다."""
        self.teams = compose(self.v, self.b, self.r, i, self.look, self.notes, self.clip.fps, self.clip.size)
        self.v.focus = self.b.focus = 1.0 if self.v.faint or self.b.faint else 0.0
        self._follow_spot(jump=grown is None)
        self.v.grown = self.b.grown = grown or {}
        img = QImage(*self.size, QImage.Format_RGB32)
        img.fill(QColor(self.b.theme.BG))
        p = QPainter(img)
        f = QFont()
        f.setFamilies(FONTS)
        p.setFont(f)
        for canvas, at in ((self.v, self.v_at), (self.b, self.b_at)):
            if at is None:
                continue
            if canvas is self.v:
                a = canvas.area()
                frame = self.clip.frame(i).reformat(round(a.width()) // 2 * 2, round(a.height()) // 2 * 2, "rgb24")
                canvas.image = canvas._qimage(frame.to_ndarray())
            p.save()
            p.translate(at[0], at[1])
            p.setClipRect(QRectF(0, 0, at[2], at[3]))
            if canvas is self.b and self.layout == PIP:
                p.setOpacity(0.94)
            canvas.paint(p)
            p.restore()
        self._caption(p)
        p.end()
        return img

    def _follow_spot(self, jump: bool):
        """고른 선수가 잠깐 안 보여도 어두움이 깜빡이지 않게, 몇 장에 걸쳐 밝아지고 어두워진다."""
        v = self.v
        want = float(v.spot is not None)
        self.last_spot = v.spot = v.spot or self.last_spot
        v.spot_level = want if jump else v.spot_level + max(-0.1, min(0.1, want - v.spot_level))

    def _caption(self, p: QPainter):
        """팀마다 색, 이름, 수치 한 줄씩과 안내 한 줄. 영상의 왼쪽 아래에, 나란히 보기에서는 작전판 바로 아래에 크게 적는다."""
        beside = self.layout == SIDE
        tone = self.b.theme
        fg, dim, back = (tone.INK, tone.DIM, tone.BG) if beside else ("#ffffff", "#aeb8c1", "#0c1218")
        f = QFont(p.font())
        f.setPixelSize(24 if beside else round(self.size[1] * 0.021))
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        m = p.fontMetrics()
        small = QFont(f)
        small.setPixelSize(round(f.pixelSize() * (0.75 if beside else 0.86)))
        small.setWeight(QFont.Normal)
        wide = m.horizontalAdvance
        rows, few = [], False
        for k, t in enumerate(self.r.squad.teams):
            if k in self.look.who:
                shape = self.teams[k][3]
                few |= shape is None or not shape.enough
                rows.append((team_color(self.r, k), t.name + t.about, self._numbers(shape)))
        note = ("보이는 선수(작전판의 하얀 곳) 기준" if self.b_at else "화면에 보이는 선수 기준") + ", 거리는 추정값"
        more = f". {FEW}명보다 적으면 재지 않음"
        room = QFontMetricsF(small).horizontalAdvance(note + more)
        note += more if few and any(self._shown()[:2]) else ""
        h, dot, gap = m.height() * 1.3, m.height() * 0.62, m.height() * 0.9
        cols = [max(wide(s) for s in both) for both in (("폭 못 잼", "폭 88m 이상"), ("깊이 못 잼", "깊이 88m 이상"), ("수비 라인 화면 밖", "수비 라인 88m"))]
        cols = [c for c, on in zip(cols, self._shown()) if on]  # 숫자가 바뀌어도 칸 너비는 그대로
        limit = self.b_at[2] if beside else self.size[0] * 0.67 - 28  # 구석의 작은 작전판과 겹치지 않게
        first = min(max(wide(name) for _, name, _ in rows), limit - dot - 12 - sum(gap + c for c in cols))
        w = max(dot + 8 + first + sum(gap + c for c in cols), room if any(self._shown()[:2]) else QFontMetricsF(small).horizontalAdvance(note)) + 28
        tall = h * (len(rows) + 0.95) + 12
        if beside:
            x, y = float(self.b_at[0]), self.b_at[1] + self.b_at[3] + 10.0
        else:
            x, y = 16.0, self.size[1] - tall - 14
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(12, 18, 24, 200))
            p.drawRoundedRect(QRectF(x, y, w, tall), 7, 7)
            x, y = x + 14, y + 5
        for color, name, numbers in rows:
            # 바탕과 비슷한 색의 점은 테를 둘러 보이게 한다(어두운 바탕의 검은 옷, 밝은 바탕의 흰 옷)
            p.setPen(QPen(QColor(fg), 2) if contrast(color, back) < 2 else Qt.NoPen)
            p.setBrush(color)
            p.drawEllipse(QRectF(x + 1, y + (h - dot) / 2, dot, dot))
            p.setPen(QColor(fg))
            at = x + dot + 10
            p.drawText(QRectF(at, y, first + 4, h), Qt.AlignVCenter | Qt.AlignLeft, m.elidedText(name, Qt.ElideRight, int(first) + 4))
            at += first + gap
            for text, c in zip(numbers, cols):
                p.drawText(QRectF(at, y, c + 4, h), Qt.AlignVCenter | Qt.AlignLeft, text)
                at += c + gap
            y += h
        p.setFont(small)
        p.setPen(QColor(dim))
        p.drawText(QRectF(x, y, w, h * 0.95), Qt.AlignVCenter | Qt.AlignLeft, note)

    def _shown(self) -> tuple[bool, bool, bool]:
        """표에 적을 수치(폭, 깊이, 수비 라인). 자가 있는 큰 작전판이 함께 나오면 거기서 읽으면 된다."""
        off = self.b_at is not None and self.b.rulers
        return self.look.box and not off, self.look.box and not off, self.look.line and not off

    def _numbers(self, m) -> list[str]:
        few = m is None or not m.enough
        texts = ("폭 못 잼" if few else f"폭 {m.width:.0f}m{m.more}", "깊이 못 잼" if few else f"깊이 {m.depth:.0f}m{m.more}",
                 "수비 라인 화면 밖" if m is None or not m.line_known else f"수비 라인 {m.line:.0f}m")
        return [t for t, on in zip(texts, self._shown()) if on]


def export(source: Path, dest: Path, r: Result, look: Look, notes, opt: Options, tell=lambda p: None,
           cancelled=lambda: False) -> Path:
    """영상 파일을 만든다. 다 끝난 뒤에만 dest에 나타난다."""
    import imageio_ffmpeg

    dest = Path(dest)
    tmp = dest.with_name(f".{dest.stem}.만드는중.mp4")
    clip = Clip(source)
    proc = None
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        art = Painter(clip, r, look, notes, opt.layout, cancelled)
        fps, n = clip.fps, min(clip.count, len(r.cams))
        extra = round(opt.hold * fps)
        stops = {s for s in starts(notes) if s < n} if extra else set()
        total = (n + extra * len(stops)) / fps
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, open(Path(d) / "err.txt", "w+b") as err:
            pcm = load_sound(source) if opt.sound else None
            audio = []
            if pcm is not None:
                write_wav(Path(d) / "s.wav", with_holds(pcm, 44100, [(s / fps, extra / fps) for s in stops], total), 44100)
                audio = ["-i", str(Path(d) / "s.wav")]
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
                   "-s", "{}x{}".format(*art.size), "-r", f"{fps:.6f}", "-i", "-", *audio,
                   "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-colorspace", "bt709",
                   "-color_primaries", "bt709", "-color_trc", "bt709",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                   *(["-c:a", "aac", "-b:a", "160k"] if audio else []), "-movflags", "+faststart", str(tmp)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err, **_HIDE)
            try:
                for i in range(n):
                    if cancelled():
                        raise Cancelled
                    grown = None
                    for held in range(1 + (extra if i in stops else 0)):
                        now = art.growing(i, held, extra)
                        if now != grown:
                            img = art.image(i, now)  # data가 가리키는 동안 지워지지 않게 이름을 붙여 둔다
                            data, grown = img.constBits(), now
                        proc.stdin.write(data)
                    tell((i + 1) / n)
                proc.stdin.close()
                broken = False
            except OSError:  # 저장이 중간에 끊김. 이유는 아래에서 읽는다
                broken = True
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.wait() or broken:
                err.seek(0)
                raise VideoError("영상 파일을 만들지 못했어요. 저장할 곳의 남은 공간을 확인해 주세요.\n(자세한 내용: "
                                 + err.read().decode("utf-8", "replace").strip()[-200:] + ")")
        try:
            tmp.replace(dest)
        except OSError as exc:
            raise VideoError("같은 이름의 파일이 열려 있어 저장하지 못했어요. 그 파일을 닫거나 다른 이름으로 저장해 주세요.") from exc
        return dest
    except PermissionError as exc:
        raise VideoError("이 폴더에는 저장할 수 없어요. 다른 폴더를 골라 주세요.") from exc
    finally:
        if proc and proc.poll() is None:
            proc.kill()
            proc.wait()
        clip.close()
        tmp.unlink(missing_ok=True)


class ExportDialog(QDialog):
    def __init__(self, note_count: int, has_sound: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("영상으로 저장")
        g = QGridLayout(self)
        g.setContentsMargins(22, 20, 22, 18)
        g.setVerticalSpacing(12)
        self.layout_box, self.hold = QComboBox(), QComboBox()
        for name, v in LAYOUTS:
            self.layout_box.addItem(name, v)
        for name, v in (("멈추지 않기", 0.0), ("2초 멈추기", 2.0), ("3초 멈추기", 3.0), ("5초 멈추기", 5.0)):
            self.hold.addItem(name, v)
        self.hold.setCurrentIndex(2)
        self.hold.setEnabled(note_count > 0)
        self.sound = Switch("영상 소리 넣기", checked=has_sound, enabled=has_sound)
        g.addWidget(QLabel("화면 구성"), 0, 0)
        g.addWidget(self.layout_box, 0, 1)
        g.addWidget(QLabel("그림이 나올 때"), 1, 0)
        g.addWidget(self.hold, 1, 1)
        g.addWidget(self.sound, 2, 1)
        g.addWidget(QLabel("지금 켜 둔 표시(팀 모양, 수비 라인, 경로 등)와 직접 그린 그림이 그대로 들어가요."
                           + ("" if note_count else "\n아직 그린 그림이 없어요."), objectName="dim", wordWrap=True), 3, 0, 1, 2)
        box = QDialogButtonBox()
        box.addButton("저장할 곳 고르기", QDialogButtonBox.AcceptRole).setObjectName("main")
        box.addButton("취소", QDialogButtonBox.RejectRole)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        g.addWidget(box, 4, 0, 1, 2)

    def options(self) -> Options:
        return Options(self.layout_box.currentData(), self.hold.currentData() if self.hold.isEnabled() else 0.0,
                       self.sound.isChecked())
