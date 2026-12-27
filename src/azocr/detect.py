"""Text line detection (PP-OCR DB detector, ONNX) and page orientation."""

import cv2
import numpy as np
from PIL import Image

REPO = "PaddlePaddle/PP-OCRv6_medium_det_onnx"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_quad(rgb: np.ndarray, quad: np.ndarray) -> Image.Image:
    """Deskewed crop of a quad ordered TL, TR, BR, BL."""
    w = max(1, round(float(np.linalg.norm(quad[1] - quad[0]))))
    h = max(1, round(float(np.linalg.norm(quad[3] - quad[0]))))
    target = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
    return Image.fromarray(cv2.warpPerspective(rgb, m, (w, h), borderMode=cv2.BORDER_REPLICATE))


def order_quad(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def merge_lines(quads: list[np.ndarray]) -> list[np.ndarray]:
    """Join fragments that sit on one written line, following its local slope."""
    quads = sorted(quads, key=lambda q: q[:, 0].min())
    lines: list[list[np.ndarray]] = []
    for q in quads:
        h = np.linalg.norm(q[3] - q[0])
        left = (q[0] + q[3]) / 2
        best, best_dy = None, None
        for line in lines:
            p = line[-1]
            ph = np.linalg.norm(p[3] - p[0])
            start, end = (p[0] + p[3]) / 2, (p[1] + p[2]) / 2
            gap = left[0] - end[0]
            slope = (end[1] - start[1]) / max(end[0] - start[0], 1)
            dy = abs(left[1] - (end[1] + slope * gap))
            close = -0.7 * h < gap < 2.0 * max(h, ph)
            if close and dy < 0.4 * min(h, ph) and 0.5 < h / ph < 2:
                if best_dy is None or dy < best_dy:
                    best, best_dy = line, dy
        if best is None:
            lines.append([q])
        else:
            best.append(q)
    merged = [
        g[0] if len(g) == 1 else order_quad(cv2.boxPoints(cv2.minAreaRect(np.concatenate(g))))
        for g in lines
    ]
    return sorted(merged, key=lambda q: (q[:, 1].mean(), q[:, 0].min()))


class LineDetector:
    def __init__(self, threads: int = 8, side: int = 1600):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.side = side
        self.session = ort.InferenceSession(
            hf_hub_download(REPO, "inference.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    def fragments(self, rgb: np.ndarray, side: int | None = None) -> list[np.ndarray]:
        h, w = rgb.shape[:2]
        scale = (side or self.side) / max(h, w)
        nh, nw = (max(32, round(v * scale / 32) * 32) for v in (h, w))
        x = cv2.resize(rgb, (nw, nh))[:, :, ::-1].astype(np.float32) / 255
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        prob = self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0, 0]
        contours, _ = cv2.findContours(
            (prob > 0.2).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        quads = []
        for c in contours:
            center, (rw, rh), angle = cv2.minAreaRect(c)
            if min(rw, rh) < 4:
                continue
            mask = np.zeros(prob.shape, np.uint8)
            cv2.drawContours(mask, [c], -1, 1, -1)
            x0, y0, bw, bh = cv2.boundingRect(c)
            roi = np.s_[y0 : y0 + bh, x0 : x0 + bw]
            if cv2.mean(prob[roi], mask[roi])[0] < 0.45:
                continue
            grow = 1.4 * rw * rh / (2 * (rw + rh)) * 2  # DB unclip, ratio 1.4
            pts = cv2.boxPoints((center, (rw + grow, rh + grow), angle))
            quads.append(order_quad(pts / [nw / w, nh / h]).astype(np.float32))
        return quads

    def lines(self, rgb: np.ndarray) -> list[np.ndarray]:
        h, w = rgb.shape[:2]
        merged = merge_lines(self.fragments(rgb))
        return [np.clip(q, 0, [w - 1, h - 1]) for q in merged]


def orientation(rgb: np.ndarray, detector: LineDetector, recognizer) -> tuple[int, float]:
    """Counter-clockwise rotation (0/90/180/270) that makes the page upright, and its margin.

    The margin is the recognizer's mean confidence lead over the runner-up.
    """
    scores = {}
    for turn in (0, 90, 180, 270):
        page = np.rot90(rgb, turn // 90).copy()
        # Detecting once per axis is enough: a half turn only flips the crops.
        if turn < 180:
            quads = detector.fragments(page, side=960)
            wide = [q for q in quads if np.ptp(q[:, 0]) > 2.5 * np.ptp(q[:, 1])]
            wide.sort(key=lambda q: -np.ptp(q[:, 0]))
            crops = [crop_quad(page, q) for q in wide[:12]]
            for flip in (0, 180):
                conf = [recognizer.confidence(c.rotate(flip)) * c.width for c in crops]
                width = sum(c.width for c in crops)
                # Weight by coverage so a few stray boxes on the wrong axis cannot win.
                scores[turn + flip] = (sum(conf) / width if width else 0.0, width)
    top = max(w for _, w in scores.values()) or 1
    ranked = sorted(((c * (w / top) ** 0.5, t) for t, (c, w) in scores.items()), reverse=True)
    return ranked[0][1], ranked[0][0] - ranked[1][0]
