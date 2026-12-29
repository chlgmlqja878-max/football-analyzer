import numpy as np
import pytest

from core.pitch import Camera, Pitch
from core.edit import EditError, Squad, relocate
from core.metrics import measure
from core.project import Library, Result, Scene, parse_time, show_time
from core.teams import OTHER, feature_to_rgb, split_teams
from core.track import Track, BODY, assign, build_tracks
from core.video_io import Clip, VideoError, cut

FPS = 30.0
WHITE, RED, BLUE = [0, 0.05, 0.1], [0.8, 0.1, -0.1], [-0.1, 1.0, 0.0]


def camera(pan):
    return Camera(50, 65, 4, pan, -0.08, 0, 1500, 1920, 1080)


def box(cam, xy):
    foot = cam.to_image([xy])[0]
    depth = (np.array([*xy, 0]) - [cam.x, cam.y, cam.z]) @ cam.rotation()[2]
    h = BODY * cam.f / depth
    return [foot[0] - h * .2, foot[1] - h, foot[0] + h * .2, foot[1]]


def scene(paths, hide=lambda k, i: False, n=300, seed=1):
    """카메라가 천천히 도는 동안 정해진 길로 걷는 사람들"""
    rng = np.random.default_rng(seed)
    cams = [camera(-0.1 + 0.2 * i / n) for i in range(n)]
    dets = {}
    for i in range(0, n, 3):
        b, f = [], []
        for k, (path, color) in enumerate(paths):
            if not hide(k, i):
                b.append(np.array(box(cams[i], path(i / FPS))) + rng.normal(0, 1.0, 4))
                f.append(np.array(color) + rng.normal(0, 0.04, 3))
        dets[i] = (np.array(b).reshape(-1, 4), np.full(len(b), 0.9), np.array(f).reshape(-1, 3))
    return dets, cams


def test_assign_finds_best_total():
    cost = np.array([[1.0, 2.0, 9.0], [1.2, 5.0, 9.0]])
    assert sorted(assign(cost, 8)) == [(0, 1), (1, 0)]
    assert sorted(assign(cost.T, 8)) == [(0, 1), (1, 0)]
    assert assign(np.array([[9.0]]), 2) == []


def test_crossing_players_keep_their_numbers():
    a, b = (lambda t: (45 + t, 35)), (lambda t: (55 - t, 33))
    dets, cams = scene([(a, WHITE), (b, RED)])
    tracks, _ = build_tracks(dets, cams, Pitch(), FPS)
    assert len(tracks) == 2 and {t.team for t in tracks} == {0, 1}
    for t in tracks:
        path = min((a, b), key=lambda p: np.hypot(*(t.xy[0] - p(t.frames[0] / FPS))))
        err = [np.hypot(*(xy - path(f / FPS))) for f, xy in zip(t.frames, t.xy)]
        assert np.mean(err) < 0.4 and max(err) < 1.5


def test_short_loss_is_joined_and_marked():
    a, b = (lambda t: (45 + t, 35)), (lambda t: (55, 25 + t / 2))
    dets, cams = scene([(a, WHITE), (b, RED)], hide=lambda k, i: k == 0 and 120 <= i < 180)
    tracks, _ = build_tracks(dets, cams, Pitch(), FPS)
    assert len(tracks) == 2
    t = next(t for t in tracks if not t.seen.all())
    assert not t.at(150)[1] and t.at(60)[1] and t.at(297)[1]
    assert t.at(10_000) is None


def test_people_outside_pitch_are_ignored():
    dets, cams = scene([((lambda t: (50, 30)), WHITE), ((lambda t: (50, -9)), RED)])
    assert len(build_tracks(dets, cams, Pitch(), FPS)[0]) == 1
    assert build_tracks({0: (np.zeros((0, 4)), np.zeros(0), np.zeros((0, 3)))}, cams, Pitch(), FPS)[0] == []


def test_teams_leave_referee_out():
    f = np.array([WHITE] * 5 + [RED] * 4 + [BLUE] + [[np.nan] * 3], float)
    f[:10] += np.random.default_rng(0).normal(0, 0.05, (10, 3))
    team, _ = split_teams(f, np.ones(11))
    assert list(team) == [1] * 5 + [0] * 4 + [OTHER, OTHER]


def test_same_shirt_under_bright_light():
    f = np.array([WHITE] * 5 + [[0.55, 0.08, -0.25]] * 6 + [[1.1, 0.15, -0.2], BLUE], float)
    team, _ = split_teams(f, np.ones(13))
    assert team[11] == team[5] != team[0] and team[12] == OTHER


def test_times():
    assert parse_time("2:05") == 125 and parse_time("1:00:10") == 3610 and parse_time(" 7 ") == 7
    assert show_time(125) == "2:05" and show_time(3610) == "1:00:10"
    for bad in ("", "a", "1:2:3:4", "-5"):
        with pytest.raises(ValueError):
            parse_time(bad)


def test_scene_round_trip_and_delete(tmp_path):
    lib = Library(tmp_path / "장면")
    d = lib.new_folder()
    (d / "clip.mp4").write_bytes(b"x")
    s = Scene(d, "시험", marks={30: [{"image": [1.0, 2.0], "on": "halfway"}], 40: []})
    s.save()
    dets, cams = scene([((lambda t: (50, 30)), WHITE)], n=60)
    tracks, _ = build_tracks(dets, cams, Pitch(), FPS)
    s.save_result(Result(cams, np.zeros(60), Pitch(100, 58), 1.5, Squad(tracks), [(1, 2, 3), (4, 5, 6)]))
    [back] = lib.scenes()
    r = back.load_result()
    assert back.marks == {30: [{"image": [1.0, 2.0], "on": "halfway"}]}
    assert r.pitch == Pitch(100, 58) and r.cams[7] == cams[7]
    assert np.allclose(r.squad.tracks[0].xy, tracks[0].xy, atol=0.01)
    with pytest.raises(ValueError):
        lib.delete(tmp_path)
    lib.delete(d)
    assert lib.scenes() == [] and not d.exists()


def test_cut_and_seek(tmp_path):
    import av
    src = tmp_path / "원본 영상.mp4"
    with av.open(str(src), "w") as c:
        st = c.add_stream("libx264", rate=30)
        st.width, st.height, st.pix_fmt = 320, 180, "yuv420p"
        for i in range(120):
            for pk in st.encode(av.VideoFrame.from_ndarray(np.full((180, 320, 3), 20 + i, np.uint8), format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)
    clip = Clip(cut(src, 1, 3, tmp_path / "구간.mp4"))
    assert clip.size == (320, 180) and clip.count == 60
    for i in (50, 3, 27, 59, 0):  # 앞뒤로 건너뛰어도 맞는 장면이 나온다
        assert abs(clip.frame(i).to_ndarray(format="rgb24").mean() - (50 + i)) < 2.5
    clip.close()
    (tmp_path / "글.mp4").write_text("영상 아님")
    with pytest.raises(VideoError):
        Clip(tmp_path / "글.mp4")


def test_black_shirts_next_to_sky_blue_ones():
    """낮 경기의 검은 옷은 살짝 파랗게 찍힌다. 실제 경기(하늘색과 검은색)에서 잰 값으로 확인한다."""
    dark = [[-.48, .48, -.23], [-.43, .52, -.32], [-.49, .34, -.13], [-.46, .21, -.06], [-.48, .2, -.05], [-.65, .46, -.06],
            [-.51, .32, .05], [-.48, .22, .05], [-.39, .27, .06]]
    sky = [[-.52, .1, .23], [-.52, .16, .23], [-.43, .1, .24], [-.5, .07, .24], [-.5, .16, .24], [-.53, .16, .22], [-.71, .25, .19], [-.4, .13, .2]]
    keeper = [[.53, .01, .17]]
    team, colors = split_teams(np.array(dark + sky + keeper, np.float32), np.ones(18))
    assert set(team[:9]) == {1} and set(team[9:17]) == {0} and team[17] == OTHER
    a, b = (feature_to_rgb(c) for c in colors)
    assert max(b) < 60 and a[2] > 200  # 검은 팀은 검게, 하늘색 팀은 파랗게 보인다
