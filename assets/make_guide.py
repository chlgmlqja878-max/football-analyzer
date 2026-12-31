"""동료에게 함께 보낼 그림 설명서와 Mac용 아이콘 만들기. 내용을 바꿨을 때만 다시 실행한다."""
import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QMarginsF, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPageSize, QPainter, QPdfWriter, QPen, QPolygonF

HERE = Path(__file__).parent
INK, DIM, GREEN = QColor("#1b2127"), QColor("#5b6670"), QColor("#2a9d5b")


class Page:
    """밀리미터로 그리는 A4 한 장"""

    def __init__(self, p: QPainter):
        self.p = p

    def text(self, x, y, w, s, size=3.9, bold=False, color=INK, align=Qt.AlignLeft, h=200):
        f = QFont("Malgun Gothic")
        f.setPixelSize(100)
        f.setBold(bold)
        p, k = self.p, size / 100
        p.save()
        p.translate(x, y)
        p.scale(k, k)
        p.setFont(f)
        p.setPen(color)
        r = p.boundingRect(QRectF(0, 0, w / k, h / k), align | Qt.TextWordWrap, s)
        p.drawText(QRectF(0, 0, w / k, h / k), align | Qt.TextWordWrap, s)
        p.restore()
        return y + r.height() * k

    def box(self, x, y, w, h, fill, line=None, r=1.5, width=0.3):
        self.p.setPen(QPen(QColor(line), width) if line else Qt.NoPen)
        self.p.setBrush(QColor(fill) if fill else Qt.NoBrush)
        self.p.drawRoundedRect(QRectF(x, y, w, h), r, r)

    def button(self, x, y, w, s, fill="#e4e7ea", color="#1b2127", h=6.5, here=False):
        self.box(x, y, w, h, fill, r=1)
        self.text(x, y, w, s, 3, color=QColor(color), align=Qt.AlignCenter, h=h)
        if here:  # 여기를 누르세요
            self.box(x - 1.2, y - 1.2, w + 2.4, h + 2.4, None, "#e5383b", 1.8, 0.8)
            self.pointer(x + w - 2, y + h - 1)

    def pointer(self, x, y):
        self.p.setPen(QPen(QColor("white"), 0.3))
        self.p.setBrush(QColor("#111"))
        self.p.drawPolygon(QPolygonF([QPointF(x + a, y + b) for a, b in
                                      ((0, 0), (0, 5.4), (1.3, 4.3), (2.2, 6.2), (3.1, 5.8), (2.2, 3.9), (3.9, 3.8))]))

    def icon(self, x, y, s):
        self.p.drawImage(QRectF(x, y, s, s), QImage(str(HERE / "icon.png")))

    def folder(self, x, y, s, name="", w=26):
        self.box(x, y, s * .45, s * .3, "#e0a93b", r=.6)
        self.box(x, y + s * .12, s, s * .66, "#f4c65a", r=.8)
        self.text(x + s / 2 - w / 2, y + s * .85, w, name, 2.7, align=Qt.AlignHCenter)

    def step(self, y, n, title, body, draw):
        self.box(18, y, 8, 8, GREEN, r=4)
        self.text(18, y, 8, str(n), 4.6, True, QColor("white"), Qt.AlignCenter, 8)
        end = self.text(30, y + .6, 70, title, 4.6, True)
        self.text(30, end + 1.5, 68, body, 3.7, color=DIM)
        self.box(106, y - 2, 86, 48, "#f3f5f6", "#d5dade")
        draw(106, y - 2)

    def head(self, title, sub):
        self.icon(18, 14, 13)
        self.text(35, 14, 150, title, 7, True)
        self.text(35, 23, 155, sub, 3.7, color=DIM)

    def note(self, y, title, lines):
        h = 11 + 11.2 * len(lines)
        self.box(18, y, 174, h, "#fff7e6", "#f0c36d")
        self.text(23, y + 3, 160, title, 4.2, True)
        for i, s in enumerate(lines):
            self.text(23, y + 10 + 11.2 * i, 164, "· " + s, 3.6)


def windows(g: Page):
    g.head("처음 켜는 방법 (Windows)", "그림은 이해를 돕기 위한 것으로, 실제 화면과 조금 다를 수 있어요.")

    def a(x, y):
        g.folder(x + 9, y + 11, 16, "축구전술분석기\n_Windows.zip", 32)
        g.text(x + 13, y + 16, 8, "ZIP", 3, True)
        g.box(x + 38, y + 7, 42, 33, "white", "#c8ced3")
        for i, s in enumerate(("열기", "압축 풀기...", "복사", "삭제")):
            if i == 1:
                g.box(x + 39, y + 9 + i * 7.5, 40, 7, "#dcefe3", "#e5383b", 1, .7)
            g.text(x + 42, y + 10 + i * 7.5, 34, s, 3.3, i == 1)
        g.pointer(x + 68, y + 21)

    def b(x, y):
        g.box(x + 6, y + 6, 74, 36, "white", "#c8ced3")
        g.text(x + 9, y + 7.5, 60, "축구 전술 분석기 폴더", 2.8, color=DIM)
        g.folder(x + 16, y + 17, 14, "_internal")
        g.icon(x + 49, y + 15, 14)
        g.text(x + 40, y + 30, 32, "축구 전술 분석기", 2.9, True, align=Qt.AlignHCenter)
        g.box(x + 41, y + 13.5, 30, 22, None, "#e5383b", 1.5, .8)
        g.pointer(x + 61, y + 26)

    def blue(x, y, more):
        g.box(x + 8, y + 4, 70, 40, "#0f5fa8")
        white = QColor("white")
        g.text(x + 12, y + 7, 60, "Windows의 PC 보호", 4.2, color=white)
        if not more:
            g.text(x + 12, y + 15, 62, "인식할 수 없는 앱의 시작을 차단했습니다.", 2.7, color=white)
            g.text(x + 12, y + 21.5, 22, "추가 정보", 3, True, white)
            g.box(x + 10.5, y + 20.5, 17, 6, None, "#ffd166", 1, .8)
            g.pointer(x + 25, y + 25)
            g.button(x + 53, y + 35, 21, "실행 안 함", "#d7e3ee")
        else:
            g.text(x + 12, y + 15, 62, "앱: 축구 전술 분석기.exe\n게시자: 알 수 없는 게시자", 2.8, color=white)
            g.button(x + 30, y + 34, 18, "실행", "#d7e3ee", here=True)
            g.button(x + 53, y + 34, 21, "실행 안 함", "#d7e3ee")

    g.step(40, 1, "압축을 풀어요", "받은 zip 파일을 오른쪽 클릭하고 '압축 풀기'를 눌러요.\n압축을 풀지 않고 안에서 바로 켜면 제대로 되지 않아요.", a)
    g.step(92, 2, "아이콘을 더블클릭해요", "'축구 전술 분석기' 폴더 안의 돋보기 그림 아이콘이에요.\n'_internal' 폴더는 프로그램에 필요하니 지우거나 옮기지 마세요.", b)
    g.step(144, 3, "파란 창이 나오면 '추가 정보'", "인터넷에서 많이 쓰이지 않는 프로그램이면 나오는 안내예요. 먼저 이 파일을 보낸 사람이 내가 아는 사람이 맞는지 확인하고 '추가 정보'를 눌러요.",
           lambda x, y: blue(x, y, False))
    g.step(196, 4, "'실행'을 눌러요", "첫 화면이 나오면 끝이에요. 다음부터는 이 창이 나오지 않아요.\n처음 켤 때는 조금 오래 걸릴 수 있어요.",
           lambda x, y: blue(x, y, True))
    g.note(248, "이럴 때는", [
        "그래도 막히거나 백신이 경고하면, 보안 기능을 끄지 말고 보낸 사람에게 알려 주세요.",
        "바탕화면에 두고 쓰려면: 아이콘을 오른쪽 클릭 → 보내기 → 바탕 화면에 바로 가기 만들기"])


def mac(g: Page):
    g.head("처음 켜는 방법 (Mac 시험판)", "macOS 15 이상에서 켤 수 있어요. 그림은 실제 화면과 조금 다를 수 있어요.")

    def a(x, y):
        g.icon(x + 14, y + 13, 16)
        g.text(x + 6, y + 31, 32, "축구 전술 분석기", 2.9, True, align=Qt.AlignHCenter)
        g.p.setPen(QPen(QColor("#e5383b"), 1))
        g.p.drawLine(QPointF(x + 37, y + 21), QPointF(x + 50, y + 21))
        g.p.setBrush(QColor("#e5383b"))
        g.p.drawPolygon(QPolygonF([QPointF(x + 54, y + 21), QPointF(x + 49, y + 18.5), QPointF(x + 49, y + 23.5)]))
        g.folder(x + 57, y + 13, 18, "응용 프로그램")

    def b(x, y):
        g.box(x + 20, y + 3, 46, 42, "white", "#c8ced3", 3)
        g.text(x + 23, y + 7, 40, "'축구 전술 분석기'을(를)\n열지 않음", 3.1, True, align=Qt.AlignHCenter)
        g.text(x + 24, y + 17, 38, "Apple은 이 앱에 악성 코드가 없음을 확인할 수 없습니다.", 2.4, color=DIM, align=Qt.AlignHCenter)
        g.button(x + 24, y + 27, 38, "완료", "#2f7cf6", "white", here=True)
        g.button(x + 24, y + 36.5, 38, "휴지통으로 이동", h=6)

    def c(x, y):
        g.box(x + 4, y + 4, 78, 40, "white", "#c8ced3")
        g.text(x + 8, y + 7, 60, "개인정보 보호 및 보안", 3.4, True)
        g.text(x + 8, y + 16, 60, "보안", 3, True)
        g.box(x + 8, y + 21, 70, 19, "#f3f5f6", "#d5dade")
        g.text(x + 11, y + 23, 38, "'축구 전술 분석기'이(가) Mac을 보호하기 위해 차단되었습니다.", 2.6)
        g.button(x + 51, y + 27, 23, "그래도 열기", here=True)

    def d(x, y):
        g.box(x + 20, y + 5, 46, 38, "white", "#c8ced3", 3)
        g.text(x + 23, y + 9, 40, "'축구 전술 분석기'을(를)\n열겠습니까?", 3.1, True, align=Qt.AlignHCenter)
        g.button(x + 24, y + 22, 38, "그래도 열기", here=True)
        g.button(x + 24, y + 32, 38, "완료", h=6)

    g.step(40, 1, "응용 프로그램 폴더로 옮겨요", "받은 zip 파일을 더블클릭하면 앱이 나와요. 그 앱을 '응용 프로그램' 폴더로 끌어 놓아요.", a)
    g.step(92, 2, "더블클릭하고 '완료'", "처음에는 열 수 없다는 안내가 나와요. 먼저 이 파일을 보낸 사람이 내가 아는 사람이 맞는지 확인하고 '완료'를 눌러요.\n'휴지통으로 이동'은 누르지 마세요.", b)
    g.step(144, 3, "설정에서 '그래도 열기'", "시스템 설정 → 개인정보 보호 및 보안을 열고, 아래로 내려 '보안'에 있는 '그래도 열기'를 눌러요.", c)
    g.step(196, 4, "한 번 더 확인해요", "'그래도 열기'(또는 '열기')를 누르고 Mac 암호를 넣어요. 다음부터는 더블클릭만 하면 돼요.", d)
    g.note(248, "이럴 때는", [
        "M1 이후 Mac에서 'Rosetta를 설치하겠습니까?'라고 물으면 '설치'를 눌러요. Apple이 만든 도구로, 한 번만 하면 돼요.",
        "시험판이라 안 되는 것이 있을 수 있어요. 어느 단계에서 어떤 안내가 나왔는지 사진으로 알려 주세요.",
        "계속 막히면 보안 기능을 끄지 말고 보낸 사람에게 알려 주세요."])


def use(g: Page):
    g.head("처음 써 보기", "경기 영상의 짧은 장면을 넣으면 선수들의 움직임을 작전판으로 보여 주는 프로그램이에요.")
    y = 42
    for n, (t, s) in enumerate((
            ("주요 장면 찾기", "유튜브 링크를 붙여 넣고 허락 확인 스위치를 켠 뒤 '주요 장면 찾기'를 눌러요. 내 컴퓨터의 영상 파일도 돼요. 20분 영상이면 5분쯤 걸려요."),
            ("세 곳의 선 확인하기", "왼쪽 골대, 가운데, 오른쪽 골대에 미리 그려진 노란 선이 흰 선과 잘 겹치면 '맞아요', 어긋나면 '고칠게요'를 눌러요. 영상마다 한 번만 하면 돼요."),
            ("장면 골라 분석하기", "우리 팀이 공격하는 쪽을 고르면 공격·수비·전개·전환 장면을 추천해요. 볼 장면을 고르고 '고른 장면 분석하기'를 누르면 작전판까지 만들어져요."),
            ("고치기", "작전판 위에서 우리 팀이 어느 색인지 골라요. A, B 같은 글자는 임시 이름이라 '선수'에서 등번호, 이름, 팀, 골키퍼를 고쳐요. '팀 설정'에서 지키는 골대도 확인해요."),
            ("설명하고 저장하기", "'그리기'로 화살표와 메모를 넣거나 선수를 옮겨 보고, '발표'로 함께 보거나 '저장'으로 영상 파일을 만들어요.")), 1):
        g.box(18, y, 8, 8, GREEN, r=4)
        g.text(18, y, 8, str(n), 4.6, True, QColor("white"), Qt.AlignCenter, 8)
        e = g.text(30, y + .6, 160, t, 4.8, True)
        y = g.text(30, e + 1.2, 160, s, 4, color=DIM) + 8
    y += 2
    g.box(18, y, 174, 78, "#f3f5f6", "#d5dade")
    g.text(24, y + 5, 160, "꼭 알아 두세요", 4.6, True)
    yy = y + 14
    for s in ("직접 올렸거나, 올린 사람에게 허락받은 영상만 써 주세요.",
              "화면에 보이는 선수만 나오고, 거리는 추정값이에요. 카메라에서 먼 선수일수록 오차가 커요.",
              "영상은 밖으로 보내지 않아요. 문서 폴더의 '축구전술분석기'에 저장되고, 프로그램에서 장면을 삭제하면 함께 지워져요.",
              "링크로 가져오기가 안 되면 첫 화면의 '유튜브 가져오기가 안 되나요?'를 눌러 보세요. 영상 파일로 시작해도 돼요.",
              "프로그램을 지우려면 프로그램과 '문서' 폴더의 '축구전술분석기'를 함께 지우면 돼요."):
        yy = g.text(24, yy, 162, "· " + s, 3.9) + 2.6


def pdf(path: Path, title: str, pages):
    w = QPdfWriter(str(path))
    w.setPageSize(QPageSize(QPageSize.A4))
    w.setPageMargins(QMarginsF(0, 0, 0, 0))
    w.setResolution(300)
    w.setTitle(title)
    p = QPainter(w)
    for i, draw in enumerate(pages):
        if i:
            w.newPage()
        p.save()
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        p.scale(300 / 25.4, 300 / 25.4)
        draw(Page(p))
        p.restore()
    p.end()


def preview(path: Path, draw):
    img = QImage(1050, 1485, QImage.Format_RGB32)
    img.fill(QColor("white"))
    p = QPainter(img)
    p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
    p.scale(5, 5)
    draw(Page(p))
    p.end()
    img.save(str(path))


def icns(path: Path):
    src, parts = QImage(str(HERE / "icon.png")), b""
    for kind, n in ((b"ic11", 32), (b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024)):
        b = QBuffer()
        b.open(QBuffer.WriteOnly)
        src.scaled(n, n, Qt.KeepAspectRatio, Qt.SmoothTransformation).save(b, "PNG")
        data = bytes(b.data())
        parts += kind + struct.pack(">I", len(data) + 8) + data
    path.write_bytes(b"icns" + struct.pack(">I", len(parts) + 8) + parts)


if __name__ == "__main__":
    app = QGuiApplication(sys.argv)
    pdf(HERE / "guide_windows.pdf", "축구 전술 분석기 - 처음 켜는 방법 (Windows)", (windows, use))
    pdf(HERE / "guide_mac.pdf", "축구 전술 분석기 - 처음 켜는 방법 (Mac)", (mac, use))
    icns(HERE / "icon.icns")
    if len(sys.argv) > 1:
        for name, d in (("windows", windows), ("mac", mac), ("use", use)):
            preview(Path(sys.argv[1]) / f"guide_{name}.png", d)
