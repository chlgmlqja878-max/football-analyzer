"""큰 영상 빨리 훑기: 방법 고르기, 안 되면 다음 방법, 시간이 어긋나지 않는지, 그만두기"""
import subprocess

import av
import imageio_ffmpeg
import numpy as np
import pytest

from core import skim as sk
from core import video_io
from core.scan import frames
from core.video_io import Clip, Stopped, VideoError, cut

FPS, SECONDS = 30, 8


def make(path, gop, sound=True):
    """시간이 갈수록 밝아지는 영상. 밝기로 몇 초 화면인지 알 수 있다."""
    raw = b"".join(np.full((180, 320), 20 + 200 * i // (FPS * SECONDS), np.uint8).tobytes() for i in range(FPS * SECONDS))
    extra = ["-f", "lavfi", "-i", f"sine=440:duration={SECONDS}", "-c:a", "aac"] if sound else []
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "320x180", "-r", str(FPS),
                    "-i", "-", *extra, "-c:v", "libx264", "-g", str(gop), "-sc_threshold", "0", "-pix_fmt", "yuv420p", str(path)],
                   input=raw, check=True)
    return path


def seen(path):
    return [(t, (f.to_ndarray(format="gray").mean() - 20) / 200 * SECONDS) for t, f in frames(path, 30)]


@pytest.mark.parametrize("gop,first", [(15, "열쇠 화면"), (150, "모두 풀기"), (1, "열쇠 화면")])
def test_few_pictures_are_read_at_the_right_times(tmp_path, gop, first):
    src, told = make(tmp_path / "한글 이름.mp4", gop), []
    assert sk.skim(src, tmp_path / "작은.mp4", told.append) == first
    got = seen(tmp_path / "작은.mp4")
    assert 2 * SECONDS - 1 <= len(got) <= 4 * SECONDS + 2  # 1초에 2~4장
    assert max(abs(t - real) for t, real in got) < 0.12
    assert told and told == sorted(told)
    with av.open(str(tmp_path / "작은.mp4")) as c:
        assert c.streams.video[0].codec_context.height == 360 and len(c.streams.audio) == 1


def test_silent_video_works(tmp_path):
    sk.skim(make(tmp_path / "a.mp4", 15, sound=False), tmp_path / "b.mp4")
    assert len(seen(tmp_path / "b.mp4")) >= 15


def test_next_way_is_used_when_the_graphics_unit_fails(tmp_path, monkeypatch):
    src = make(tmp_path / "a.mp4", 150)
    good = sk.ways(src, SECONDS)[-1]
    few = ("빈틈 있음", ["-skip_frame", "nokey"], good[2])  # 5초에 한 장뿐이라 쓸 수 없다
    monkeypatch.setattr(sk, "ways", lambda *a: [("없는 장치", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"], "hwdownload"), few, good])
    assert sk.skim(src, tmp_path / "b.mp4") == "모두 풀기"
    assert len(seen(tmp_path / "b.mp4")) > 20


def test_big_videos_try_the_graphics_unit_first(tmp_path, monkeypatch):
    class Big:
        width, height, pix_fmt = 3840, 2160, "yuv420p10le"
    class Box:
        streams = type("S", (), {"video": [type("V", (), {"codec_context": Big})]})
        __enter__ = lambda self: self
        __exit__ = lambda self, *a: None
    monkeypatch.setattr(sk.av, "open", lambda *a: Box())
    monkeypatch.setattr(sk, "GPU", ["-hwaccel", "d3d11va"])
    monkeypatch.setattr(sk, "key_gap", lambda *a: 0.5)
    assert [w[0] for w in sk.ways("x", 100)] == ["열쇠 화면, 그래픽 장치", "열쇠 화면", "그래픽 장치", "모두 풀기"]
    monkeypatch.setattr(sk, "key_gap", lambda *a: 2.0)
    assert [w[0] for w in sk.ways("x", 100)] == ["그래픽 장치", "모두 풀기"] and "p010le" in sk.ways("x", 100)[0][2]
    monkeypatch.setattr(sk, "GPU", [])
    assert [w[0] for w in sk.ways("x", 100)] == ["모두 풀기"]


def test_stopping_and_broken_files(tmp_path):
    with pytest.raises(Stopped):
        sk.skim(make(tmp_path / "a.mp4", 150), tmp_path / "b.mp4", cancelled=lambda: True)
    (tmp_path / "망가짐.mp4").write_bytes(b"x" * 5000)
    with pytest.raises(VideoError):
        sk.skim(tmp_path / "망가짐.mp4", tmp_path / "c.mp4")


def test_cut_falls_back_when_the_graphics_unit_fails(tmp_path, monkeypatch):
    src = make(tmp_path / "a.mp4", 30)
    monkeypatch.setattr(video_io, "_is_4k", lambda p: True)
    monkeypatch.setattr(video_io, "GPU", ["-hwaccel", "없는장치"])
    c = Clip(cut(src, 2, 5, tmp_path / "b.mp4"))
    assert abs(c.count - 90) <= 1
    c.close()
