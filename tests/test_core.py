import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from core.detect import nms
from core.pitch import Camera, Pitch, follow, lines_enough, solve_views
from core.video_io import Clip
from core.youtube_source import SourceError, fetch_section, parse_video_id, patient

PITCH = Pitch(100, 60)
CAM = Camera(48, 70, 3, 0.1, 0.06, 0.0, 3000)


def test_image_and_pitch_round_trip():
    pts = np.array([[50, 30], [45, 50], [60, 10]], float)
    assert np.allclose(CAM.to_pitch(CAM.to_image(pts)), pts, atol=1e-6)


def test_above_horizon_is_not_on_pitch():
    assert np.isnan(CAM.to_pitch([[960, 5]])).all()


def test_camera_recovered_from_marked_lines():
    marks = []
    for name, pts in {"near_touch": [(46, 60), (50, 60), (54, 60)], "halfway": [(50, 60), (50, 45), (50, 5)],
                      "center_circle": [(50 + 9.15 * np.cos(a), 30 + 9.15 * np.sin(a)) for a in np.linspace(0, 6, 9)]}.items():
        marks += [{"image": tuple(p), "on": name} for p in CAM.to_image(pts)]
    (cam,), _, err = solve_views([marks], PITCH)
    assert err < 1
    players = np.array([[48, 20], [55, 40]], float)
    assert np.abs(cam.to_pitch(CAM.to_image(players)) - players).max() < 1


def test_two_lines_are_not_enough():
    """옆줄과 하프라인만으로는 점이 딱 맞아도 위치가 하나로 정해지지 않는다."""
    put = lambda name, pts: [{"image": tuple(p), "on": name} for p in CAM.to_image(pts)]
    two = put("near_touch", [(46, 60), (50, 60), (54, 60)]) + put("halfway", [(50, 60), (50, 45), (50, 30)])
    circle = put("center_circle", [(50 + 9.15 * np.cos(a), 30 + 9.15 * np.sin(a)) for a in np.linspace(0, 6, 9)])
    assert not lines_enough([two], PITCH)
    assert lines_enough([two + circle], PITCH)


def test_follow_recovers_pan_and_zoom():
    moved = Camera(48, 70, 3, 0.15, 0.05, 0.0, 3300)
    world = np.random.default_rng(0).uniform([44, 5], [54, 55], (60, 2))
    cam, err = follow(CAM, CAM.to_image(world), moved.to_image(world))
    assert err < 0.1 and abs(cam.pan - 0.15) < 1e-4 and abs(cam.f - 3300) < 2


def test_nms_removes_duplicates():
    boxes = np.array([[0, 0, 10, 20], [1, 0, 11, 20], [50, 0, 60, 20]], float)
    assert sorted(nms(boxes, np.array([.9, .8, .7]), 0.5)) == [0, 2]


@pytest.mark.parametrize("link", ["https://youtu.be/abcDEF123_-?si=abc", "youtube.com/watch?v=abcDEF123_-&t=3",
                                  "https://www.youtube.com/live/abcDEF123_-"])
def test_links(link):
    assert parse_video_id(link) == "abcDEF123_-"


@pytest.mark.parametrize("link", ["", "https://example.com/watch?v=abcDEF123_-", "https://youtu.be/짧음"])
def test_bad_links(link):
    with pytest.raises(SourceError):
        parse_video_id(link)


def test_section_limits(tmp_path):
    for s, e in ((10, 5), (0, 600)):
        with pytest.raises(SourceError):
            fetch_section("https://youtu.be/abcDEF123_-", s, e, tmp_path / "a.mp4")


def test_stalled_download_picks_up_again(tmp_path):
    """절반을 보내고 말이 없어지는 서버에서도 끝까지 받는다."""
    import http.server
    import subprocess
    import threading
    import time

    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    src = tmp_path / "a.ts"
    subprocess.run([exe, "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x360:r=30:d=6", "-pix_fmt", "yuv420p", str(src)], check=True)
    data, asked, over = src.read_bytes(), [], threading.Event()

    class Lazy(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            a = int((self.headers.get("Range") or "bytes=0-").split("=")[1].split("-")[0])
            asked.append(a)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{len(data) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(data) - a))
            self.end_headers()
            try:
                if len(asked) == 1:
                    self.wfile.write(data[a:len(data) // 2])
                    self.wfile.flush()
                    over.wait(20)
                    self.close_connection = True
                else:
                    self.wfile.write(data[a:])
            except OSError:
                pass

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Lazy)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        began, out = time.time(), tmp_path / "b.mp4"
        subprocess.run([exe, "-v", "error", *patient(1), "-i", f"http://127.0.0.1:{server.server_port}/a.ts", str(out)], timeout=18, check=True)
        assert time.time() - began < 15 and len(asked) >= 2
    finally:
        over.set()
        server.shutdown()
    c = Clip(out)
    assert abs(c.count - 180) <= 1
    c.close()
