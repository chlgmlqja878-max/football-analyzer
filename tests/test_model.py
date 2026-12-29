"""Windows와 Mac에서 AI가 같은 답을 내는지. 기준값은 Windows(ONNX Runtime)에서 잰 것."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

REF = Path(__file__).with_name("model_reference.json")


def picture():
    """잔디 위에 사람 모양 셋. 실제 경기 화면은 저장소에 올리지 않으려고 그림을 쓴다."""
    img = np.full((720, 1280, 3), (60, 120, 60), np.uint8)
    for x, y, k, c in ((300, 300, 1.0, (40, 40, 200)), (640, 340, 1.4, (230, 230, 230)), (980, 280, .8, (40, 40, 200))):
        q = lambda a, b: (int(x + a * k), int(y + b * k))
        cv2.circle(img, q(0, -52), int(11 * k), (150, 180, 220), -1)
        cv2.rectangle(img, q(-17, -40), q(17, 12), c, -1)
        for s in (-1, 1):
            cv2.line(img, q(s * 17, -34), q(s * 30, 4), (150, 180, 220), int(8 * k))
            cv2.line(img, q(s * 8, 12), q(s * 13, 72), (30, 30, 30), int(11 * k))
    return img


def answers():
    from core.analysis import model_path
    from core.detect import Detector
    path = model_path().with_suffix(".onnx")
    if not path.exists():
        pytest.skip("원본 AI 파일이 없음")
    boxes, person, _ = Detector(path, "ort")._infer(picture())
    top = person.argsort()[::-1][:3]
    top = top[boxes[top, 0].argsort()]
    return {"score": person[top].round(4).tolist(), "box": boxes[top].round(1).tolist()}


def test_same_answer_on_every_computer():
    try:
        now = answers()
    except FileNotFoundError:
        pytest.skip("AI 파일이 없음")
    ref = json.loads(REF.read_text(encoding="utf-8"))
    assert np.allclose(now["score"], ref["score"], atol=0.02) and np.allclose(now["box"], ref["box"], atol=2)
