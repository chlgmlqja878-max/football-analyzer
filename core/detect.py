"""영상 한 장에서 사람과 공을 찾는다. (YOLOX / RF-DETR, ONNX 형식)"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

PERSON, BALL = 0, 1


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros(0, int)
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) < thr]
    return np.array(keep, int)


def _fragments(d: np.ndarray, halved: np.ndarray) -> np.ndarray:
    """화면을 나눈 경계에서 잘린 반쪽 상자가, 온전한 상자 안에 거의 들어 있으면 True."""
    bad = np.zeros(len(d), bool)
    for i, b in enumerate(d):
        if not len(halved) or np.abs(halved - b[:4]).max(1).min() > 0.5:
            continue
        w = np.clip(np.minimum(b[2], d[:, 2]) - np.maximum(b[0], d[:, 0]), 0, None)
        h = np.clip(np.minimum(b[3], d[:, 3]) - np.maximum(b[1], d[:, 1]), 0, None)
        area = (b[2] - b[0]) * (b[3] - b[1])
        bigger = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]) > area
        bad[i] = (bigger & (w * h > 0.75 * area)).any()
    return bad


class _Runner:
    """같은 ONNX 파일을 ONNX Runtime(윈도우·맥) 또는 OpenVINO(인텔)로 실행한다."""

    def __init__(self, path: Path, engine: str, shape: tuple | None = None):
        self.engine = engine
        if engine == "ort":
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.name = self.sess.get_inputs()[0].name
            self.out_names = [o.name for o in self.sess.get_outputs()]
        else:
            sys.modules.setdefault("openvino_telemetry", None)  # 사용 통계를 밖으로 보내는 부품은 쓰지 않는다
            import openvino as ov
            core = ov.Core()
            if os.environ.get("FA_CACHE"):  # 두 번째 실행부터 AI 준비가 빨라진다
                core.set_property({"CACHE_DIR": os.environ["FA_CACHE"]})
            model = core.read_model(str(path))
            if shape:
                model.reshape(list(shape))
            self.out_names = [o.get_any_name() for o in model.outputs]
            device = "GPU" if engine == "ov-gpu" else "CPU"
            self.sess = core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})

    def __call__(self, x: np.ndarray) -> dict:
        if self.engine == "ort":
            outs = self.sess.run(None, {self.name: x})
        else:
            res = self.sess(x)
            outs = [res[i] for i in range(len(self.out_names))]
        return dict(zip(self.out_names, outs))


class Detector:
    """tiles=(가로, 세로): 멀리 있는 작은 선수를 위해 화면을 나눠서 크게 본다."""

    def __init__(self, model: Path, engine: str = "ort", tiles: tuple[int, int] = (2, 1),
                 overlap: float = 0.12, person_thr: float = 0.35, ball_thr: float = 0.3):
        self.kind = "yolox" if "yolox" in Path(model).name else "rfdetr"
        self.size = 640 if self.kind == "yolox" else 512
        self.tiles, self.overlap = tiles, overlap
        self.person_thr, self.ball_thr = person_thr, ball_thr
        self.run = _Runner(Path(model), engine, (1, 3, self.size, self.size))
        if self.kind == "yolox":
            grids, strides = [], []
            for s in (8, 16, 32):
                n = self.size // s
                gy, gx = np.mgrid[:n, :n]
                grids.append(np.stack([gx, gy], -1).reshape(-1, 2))
                strides.append(np.full((n * n, 1), s))
            self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

    def _windows(self, w: int, h: int, tiles):
        nx, ny = tiles
        tw = w / (nx - (nx - 1) * self.overlap)
        th = h / (ny - (ny - 1) * self.overlap)
        for j in range(ny):
            for i in range(nx):
                x, y = int(i * tw * (1 - self.overlap)), int(j * th * (1 - self.overlap))
                yield x, y, min(w, int(x + tw + 1)), min(h, int(y + th + 1))

    def _infer(self, img: np.ndarray):
        h, w = img.shape[:2]
        n = self.size
        if self.kind == "yolox":  # BGR, 0~255, 비율 유지
            r = min(n / h, n / w)
            canvas = np.full((n, n, 3), 114, np.uint8)
            small = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA if r < 1 else 1)
            canvas[:small.shape[0], :small.shape[1]] = small
            out = next(iter(self.run(canvas.transpose(2, 0, 1)[None].astype(np.float32)).values()))[0]
            xy = (out[:, :2] + self.grid) * self.stride
            wh = np.exp(out[:, 2:4]) * self.stride
            boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1) / r
            person, ball = out[:, 4] * out[:, 5], out[:, 4] * out[:, 5 + 32]
        else:  # RGB, 정규화, 정사각형으로 맞춤
            rgb = cv2.cvtColor(cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            x = (rgb.astype(np.float32) / 255 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
            out = self.run(x.transpose(2, 0, 1)[None].astype(np.float32))
            arrs = [a[0] for a in out.values()]
            box = next(a for a in arrs if a.shape[-1] == 4)
            logit = next(a for a in arrs if a.shape[-1] != 4)
            prob = 1 / (1 + np.exp(-logit))
            person, ball = prob[:, 1], prob[:, 37]  # COCO 원래 번호
            c, s = box[:, :2], box[:, 2:]
            boxes = np.concatenate([c - s / 2, c + s / 2], 1) * (w, h, w, h)
        return boxes, person, ball

    def __call__(self, frame: np.ndarray, tiles=None, ball_thr=None) -> np.ndarray:
        """[x1, y1, x2, y2, 점수, 종류] 배열을 돌려준다. tiles와 ball_thr를 주면 이번 화면에만 쓴다."""
        H, W = frame.shape[:2]
        found, edges = [], []
        for x0, y0, x1, y1 in self._windows(W, H, tiles or self.tiles):
            boxes, person, ball = self._infer(frame[y0:y1, x0:x1])
            for cls, score, thr in ((PERSON, person, self.person_thr), (BALL, ball, ball_thr or self.ball_thr)):
                m = score > thr
                b = boxes[m] + (x0, y0, x0, y0)
                # 나눈 경계에서 잘린 사람은 점수를 낮춰 옆 조각의 온전한 상자가 이기게 한다
                cut = ((x0 > 0) & (b[:, 0] < x0 + 3)) | ((x1 < W) & (b[:, 2] > x1 - 3))
                s = score[m] * np.where(cut, 0.5, 1.0)
                edges.append(b[cut])
                found.append(np.column_stack([b, s, np.full(len(b), cls)]))
        det = np.concatenate(found) if found else np.zeros((0, 6))
        det[:, [0, 2]] = det[:, [0, 2]].clip(0, W)
        det[:, [1, 3]] = det[:, [1, 3]].clip(0, H)
        halved = np.concatenate(edges) if edges else np.zeros((0, 4))
        out = []
        for cls in (PERSON, BALL):
            d = det[det[:, 5] == cls]
            d = d[nms(d[:, :4], d[:, 4], 0.55)]
            out.append(d[~_fragments(d, halved)] if cls == PERSON else d)
        return np.concatenate(out)
