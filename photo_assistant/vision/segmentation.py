"""Single-person foreground confidence from the OpenCV Zoo PPHumanSeg model."""

import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
from photo_assistant.paths import PROJECT_ROOT


MODEL_NAME = "human_segmentation_pphumanseg_2023mar.onnx"
MODEL_PATH = PROJECT_ROOT / "models" / MODEL_NAME
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/4.10.0/"
    f"models/human_segmentation_pphumanseg/{MODEL_NAME}"
)
MODEL_SHA256 = "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24"
MODEL_BYTES = 6_163_938


def person_matte(frame: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """Fit the coarse prediction to this exposure's edges and make the subject opaque."""
    left, top, w, h = cv2.boundingRect((confidence > .02).astype(np.uint8))
    if w == 0:
        return np.zeros_like(confidence)
    height, width = confidence.shape
    padding = max(4, round(max(height, width) / 96))
    roi = np.s_[max(0, top - padding):min(height, top + h + padding),
                max(0, left - padding):min(width, left + w + padding)]
    confidence_roi = confidence[roi]
    height, width = confidence_roi.shape
    # Fit the local foreground/background contrast on a small grid, then evaluate
    # it on the camera pixels. The network itself resolves only 192 samples across.
    ratio = min(1., 384 / max(height, width))
    grid = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    gray = cv2.cvtColor(frame[roi], cv2.COLOR_BGR2GRAY)
    guide = cv2.resize(gray, grid, interpolation=cv2.INTER_AREA).astype(np.float32)
    prior = cv2.resize(confidence_roi, grid, interpolation=cv2.INTER_AREA)
    radius = max(2, round(max(grid) / 92))
    window = (2 * radius + 1,) * 2
    mean_g = cv2.blur(guide, window)
    mean_p = cv2.blur(prior, window)
    var_g = cv2.blur(guide * guide, window) - mean_g * mean_g
    cov = cv2.blur(guide * prior, window) - mean_g * mean_p
    slope = cov / (np.maximum(var_g, 0) + 25.)
    bias = mean_p - slope * mean_g
    slope = cv2.resize(cv2.blur(slope, window), (width, height))
    bias = cv2.resize(cv2.blur(bias, window), (width, height))
    # Limit the correction to uncertain pixels. Texture on shoes and patterned
    # sleeves does not justify cutting holes inside an already confident region.
    score = .70 * (gray * slope + bias) + .30 * confidence_roi
    matte = np.zeros_like(confidence)
    matte[roi] = cv2.medianBlur((score >= .46).astype(np.uint8), 3)
    return matte


def install_model() -> Path:
    """Install the official, pinned weights, leaving an existing file intact on failure."""
    if MODEL_PATH.is_file() and hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == MODEL_SHA256:
        return MODEL_PATH
    with urlopen(MODEL_URL, timeout=60) as response:
        weights = response.read(MODEL_BYTES + 1)
    if len(weights) != MODEL_BYTES or hashlib.sha256(weights).hexdigest() != MODEL_SHA256:
        raise ValueError("下载的人物分割模型校验失败，请重试。")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=MODEL_PATH.parent, delete=False) as output:
        pending = Path(output.name)
    try:
        pending.write_bytes(weights)
        return pending.replace(MODEL_PATH)
    finally:
        pending.unlink(missing_ok=True)


class PersonSegmenter:
    """Use one instance from one inference thread. Input frames are uint8 BGR."""

    def __init__(self, *, fixed_camera=False) -> None:
        self.fixed_camera = fixed_camera
        self.reset_tracking()
        try:
            weights = MODEL_PATH.read_bytes()
            if hashlib.sha256(weights).hexdigest() != MODEL_SHA256:
                raise ValueError("模型校验失败")
            self._net = cv2.dnn.readNetFromONNX(np.frombuffer(weights, dtype=np.uint8))
        except (OSError, ValueError, cv2.error) as exc:
            raise RuntimeError("无法加载人物遮挡模型。请在项目目录运行 python -m photo_assistant.vision.segmentation 后重启。") from exc

    def reset_tracking(self) -> None:
        self._crop = None
        self._scans_since_full = 0

    def segment(self, frame: np.ndarray) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("人物分割器已关闭")
        if self.fixed_camera:
            sample = cv2.resize(frame, (96, 64), interpolation=cv2.INTER_AREA)
            if self._crop is not None and self._scans_since_full < 12:
                region, shape, previous, outside = self._crop
                delta = cv2.absdiff(sample, previous).max(axis=2)
                if shape == frame.shape[:2] and np.count_nonzero((delta > 14) & outside) < 4:
                    # Only the crop is reused. Hands and clothes get a fresh
                    # prediction from this exposure, including on shutter frames.
                    result = np.zeros(shape, np.float32)
                    result[region] = self._predict(frame[region])
                    self._scans_since_full += 1
                    return result
            self.reset_tracking()
        coarse = self._predict(frame)
        h, w = coarse.shape
        x, y, width, height = cv2.boundingRect((coarse >= .45).astype(np.uint8))
        # A full-body subject can occupy only twenty network pixels across in a
        # wide shot. Re-read that area at the model's native resolution so legs,
        # hair and openings between the arms can be distinguished.
        if width > .5 * w or height < .14 * h:
            return coarse
        pad = max(8, round(.11 * height))
        region = np.s_[max(0, y - pad):min(h, y + height + pad),
                       max(0, x - pad):min(w, x + width + pad)]
        detailed = self._predict(frame[region])
        if np.any(detailed):
            coarse[region] = .85 * detailed + .15 * coarse[region]
            if self.fixed_camera:
                rows, cols = region
                outside = np.ones(sample.shape[:2], bool)
                outside[round(rows.start * 64 / h):round(rows.stop * 64 / h),
                        round(cols.start * 96 / w):round(cols.stop * 96 / w)] = False
                self._crop = region, (h, w), sample, outside
        return coarse

    def _predict(self, frame: np.ndarray) -> np.ndarray:
        # OpenCV Zoo's model expects RGB channels normalized to [-1, 1].
        blob = cv2.dnn.blobFromImage(
            frame, 1.0 / 127.5, (192, 192), (127.5, 127.5, 127.5), swapRB=True
        )
        self._net.setInput(blob)
        person_probability = self._net.forward()[0, 1]
        # An empty, low-texture view can produce scattered midrange scores.
        if person_probability.max() < 0.8:
            return np.zeros(frame.shape[:2], dtype=np.float32)
        # Keep the soft transition at the silhouette, with opaque interiors.
        confidence = np.clip((person_probability - 0.2) / 0.6, 0.0, 1.0)
        return cv2.resize(confidence, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)

    def close(self) -> None:
        self._net = None


if __name__ == "__main__":
    try:
        print(f"人物遮挡模型已就绪：{install_model()}")
    except (OSError, ValueError) as error:
        raise SystemExit(f"无法安装人物遮挡模型：{error}") from error
