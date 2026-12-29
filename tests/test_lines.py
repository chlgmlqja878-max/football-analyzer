"""높은 곳에서 찍어 가까운 옆줄이 잘 안 보이는 영상에서도 선을 미리 그리는지, 답을 아는 가짜 경기장으로 확인한다."""
from dataclasses import replace

import numpy as np
import pytest

from core import field as fd, lines
from core.field import Field, Spot
from core.pitch import Camera, Pitch

from . import test_field as fake

PITCH = Pitch(106.0, 69.0)
SEAT = dict(x=61.0, y=75.0, z=7.0)  # 옆줄 뒤 6m, 높이 7m
SMALL = (640, 360)


def cam(pan, size=SMALL):
    return Camera(**SEAT, pan=pan, tilt=0.16, roll=0.005, f=0.8 * size[0], w=size[0], h=size[1])


@pytest.fixture(scope="module")
def found():
    keep, fake.PITCH = fake.PITCH, PITCH
    try:
        # 훑은 방향은 첫 화면 기준이라 실제 경기장 방향과 일정하게 다르다
        yield [(replace(cam(p), pan=p + 0.3), *lines.find_lines(fake.draw(cam(p)))) for p in np.linspace(-0.95, 0.8, 14)]
    finally:
        fake.PITCH = keep


@pytest.fixture(scope="module")
def best(found):
    """가까운 옆줄로 짐작하는 방법을 끄고, 나란히 가로지르는 선만으로 짐작하게 한다"""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(lines, "_guesses", lambda *_: [])
        yield fd.rough(found)


def test_parallel_lines_give_the_answer(best):
    assert best
    # 저화질로는 너비를 가리기 어렵다. 가운데에서 잰 카메라 자리와 길이가 맞아야 한다
    assert min(lines.apart(C, W, L, (61.0, 75.0, 7.0), 69.0, 106.0) for _, C, W, L, _ in best) < 6


def test_lines_are_drawn_ahead_on_all_three_places(best, tmp_path):
    keep, fake.PITCH = fake.PITCH, PITCH
    try:
        pans = {"left": -0.85, "center": -0.15, "right": 0.75}
        true = {k: cam(p, fd.SIZE) for k, p in pans.items()}
        images = {k: fake.draw(c) for k, c in true.items()}
    finally:
        fake.PITCH = keep
    f = Field(tmp_path, "x", spots=[Spot(k, float(i)) for i, k in enumerate(pans)])
    f.look = lambda t: replace(cam(list(pans.values())[int(t)]), pan=list(pans.values())[int(t)] + 0.3)
    fd.draw_ahead(f, images, best)
    assert abs(f.length - 106) < 1 and abs(f.width - 69) < 1
    for s in f.spots:
        assert s.cam is not None, s.place
        assert fake.away(s.cam, true[s.place], [[500, 700], [960, 650], [1500, 700]]) < 0.7, s.place
