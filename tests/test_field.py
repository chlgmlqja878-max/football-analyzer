"""답을 아는 가짜 경기장 그림으로 선 붙이기와 이어 쓰기를 확인한다."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from core.field import Field, Spot, miss
from core.pitch import Camera, Pitch
from core.snap import snap

PITCH = Pitch(102.0, 62.0)
SEAT = dict(x=50.0, y=73.0, z=3.5)


def cam(pan, f=1700.0, tilt=0.11, size=(1920, 1080)):
    return Camera(**SEAT, pan=pan, tilt=tilt, roll=0.01, f=f, w=size[0], h=size[1])


def draw(c: Camera) -> np.ndarray:
    img = np.zeros((c.h, c.w, 3), np.uint8)
    img[:] = (60, 130, 70)
    img = np.clip(img + np.random.default_rng(0).normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    strips = []
    for x1, y1, x2, y2 in PITCH.lines().values():
        t = np.linspace(0, 1, 400)[:, None]
        strips.append((np.array([x1, y1]) + t * np.array([x2 - x1, y2 - y1]), np.array([y1 - y2, x2 - x1]) / np.hypot(x2 - x1, y2 - y1)))
    cx, cy, r = PITCH.circles()["center_circle"]
    a = np.linspace(0, 2 * np.pi, 400)[:, None]
    strips.append((np.hstack([cx + r * np.cos(a), cy + r * np.sin(a)]), np.hstack([np.cos(a), np.sin(a)])))
    for p, n in strips:
        q1, q2 = c.to_image(p - 0.06 * n), c.to_image(p + 0.06 * n)
        ok = np.isfinite(q1).all(1) & np.isfinite(q2).all(1) & (np.abs(q1) < 1e4).all(1) & (np.abs(q2) < 1e4).all(1)
        for i in np.where(ok[1:] & ok[:-1])[0]:
            cv2.fillConvexPoly(img, np.int32(np.array([q1[i], q1[i + 1], q2[i + 1], q2[i]]) * 16), (235, 240, 235), cv2.LINE_AA, 4)
    return img


def away(a: Camera, b: Camera, spots) -> float:
    """두 카메라가 같은 화면 점을 경기장 어디로 보는지의 차이(m)"""
    return float(np.linalg.norm(a.to_pitch(spots) - b.to_pitch(spots), axis=1).max())


@pytest.mark.parametrize("pan", [-0.75, 0.0, 0.7])
def test_snap_finds_the_lines(pan):
    true = cam(pan)
    got = snap(draw(true), replace(true, pan=pan + 0.008, tilt=true.tilt - 0.004, f=true.f * 1.03), PITCH)
    assert got and got.share > 0.5
    assert away(got.cam, true, [[400, 700], [960, 600], [1500, 700]]) < 0.5
    assert miss(got.cam, PITCH, got.marks) < 4


def test_snap_gives_up_without_lines():
    grass = np.full((1080, 1920, 3), (60, 130, 70), np.uint8)
    assert snap(grass, cam(0.0), PITCH) is None


def _field(tmp_path, drift=0.0):
    """훑은 방향은 경기장 방향에서 일정하게 돌아가 있고, 옆으로 갈수록 drift만큼 확대가 밀린다."""
    t = np.arange(0, 60, 1 / 3)
    pans = np.linspace(-0.8, 0.8, len(t))
    f = Field(tmp_path / "f", "x", size=(640, 360), seconds=60.0, length=PITCH.length, width=PITCH.width)
    f.t = t.tolist()
    f.rel = [[p + 0.3, 0.11, 0.01, 1700 / 3 * (1 + drift * p)] for p in pans]
    for place, k in (("left", 5), ("center", len(t) // 2), ("right", len(t) - 6)):
        f.spots.append(Spot(place, float(t[k]), [], cam(float(pans[k])), True))
    return f, t, pans


@pytest.mark.parametrize("drift", [0.0, 0.1])
def test_carry_direction_between_spots(tmp_path, drift):
    f, t, pans = _field(tmp_path, drift)
    for k in (20, 60, 120, 160):
        assert away(f.camera(float(t[k])), cam(float(pans[k])), [[960, 700]]) < (0.3 if drift == 0 else 1.0)


def test_unconfirmed_spots_are_not_used(tmp_path):
    f, *_ = _field(tmp_path)
    for s in f.spots:
        s.ok = False
    assert f.camera(10.0) is None


def test_unknown_moment_has_no_camera(tmp_path):
    f, *_ = _field(tmp_path)
    f.rel[60:75] = [None] * 15  # 20초부터 5초 동안 어디를 보는지 모름
    assert f.camera(22.5) is None and f.camera(10.0) is not None


def test_save_and_load(tmp_path):
    f, *_ = _field(tmp_path)
    f.attack, f.ready = "left", True
    f.save()
    g = Field.load(f.folder)
    assert g.attack == "left" and g.ready and g.spots[2].cam == f.spots[2].cam and g.size == (640, 360)
    (f.folder / "field.json").write_text("{", encoding="utf-8")
    assert Field.load(f.folder) is None
