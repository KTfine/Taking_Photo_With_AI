"""Open-vocabulary static occluders and same-exposure relative inverse depth."""

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from photo_assistant.paths import PROJECT_ROOT


_MODEL_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True)
class _Model:
    name: str
    size: int
    sha256: str
    urls: tuple[str, ...]

    def read(self) -> bytes:
        path = _MODEL_DIR / self.name
        if path.stat().st_size != self.size:
            raise ValueError(f"{self.name} 文件大小不符")
        weights = path.read_bytes()
        if hashlib.sha256(weights).hexdigest() != self.sha256:
            raise ValueError(f"{self.name} SHA-256 校验失败")
        return weights


_MIDAS = _Model(
    "midas-small-256.onnx", 66_764_249,
    "2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58",
    ("https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx",),
)
_SAM_ROOT = "https://huggingface.co/cstr/sam2.1-hiera-tiny-ONNX/resolve/main"
SAM_ENCODER = _Model(
    "sam2.1-tiny-encoder.onnx", 109_473_919,
    "4fda6e68561e27808cedffa8689749a622bba5f11ba66f4ca4e3a8a9f6360db5", (f"{_SAM_ROOT}/encoder.onnx",),
)
SAM_DECODER = _Model(
    "sam2.1-tiny-decoder.onnx", 20_655_795,
    "0ae944e08e55814c19afa4d143ef07b1a3dbad2decd77c15ec3ab220b9f57247", (f"{_SAM_ROOT}/decoder.onnx",),
)

def install_models() -> None:
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for model in (_MIDAS, SAM_ENCODER, SAM_DECODER):
        try:
            model.read()
            continue
        except (OSError, ValueError):
            pass
        for url in model.urls:
            try:
                with urlopen(url, timeout=30) as response:
                    data = response.read(model.size + 1)
                if len(data) != model.size or hashlib.sha256(data).hexdigest() != model.sha256:
                    raise ValueError(f"{model.name} 下载内容校验失败")
            except (OSError, ValueError) as exc:
                if url == model.urls[-1]:
                    raise RuntimeError(f"无法下载 {model.name}：{exc}") from exc
                continue
            with tempfile.NamedTemporaryFile(dir=_MODEL_DIR, delete=False) as output:
                pending = Path(output.name)
            try:
                pending.write_bytes(data)
                pending.replace(_MODEL_DIR / model.name)
            finally:
                pending.unlink(missing_ok=True)
            break


@dataclass(frozen=True)
class SceneObject:
    label: str
    confidence: float
    mask: np.ndarray


class SceneObjectEstimator:
    def __init__(self, *, fixed_camera=False, api_key=None):
        from .scene_grounding import GroundedObjects
        self.grounding = GroundedObjects(api_key, fixed_camera)
        try:
            self._depth = cv2.dnn.readNetFromONNX(np.frombuffer(_MIDAS.read(), dtype=np.uint8))
        except (OSError, ValueError, cv2.error) as exc:
            raise RuntimeError("无法加载场景深度模型，请运行 python -m photo_assistant.vision.scene_objects。") from exc

    @property
    def person_boxes(self):
        return self.grounding.person_boxes

    def refresh_ready(self, reference):
        return self.grounding.poll(reference)

    def reset(self):
        self.grounding.reset()

    def close(self):
        self.grounding.close()

    def infer(self, frame: np.ndarray) -> tuple[tuple[SceneObject, ...], np.ndarray]:
        # The published v2.1 ONNX embeds channel normalization. It expects RGB in [0, 1].
        small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_CUBIC)
        self._depth.setInput(cv2.dnn.blobFromImage(small, 1 / 255.0, swapRB=True))
        depth = self._depth.forward()[0]
        low, high = np.percentile(depth, (2, 98))
        if np.isfinite([low, high]).all() and high > low:
            normalized = np.clip((depth - np.float32(low)) / np.float32(high - low), 0.0, 1.0)
            depth = cv2.resize(normalized, (frame.shape[1], frame.shape[0]))
        else:
            depth = np.zeros(frame.shape[:2], dtype=np.float32)
        return self.grounding.objects_for(frame), depth


if __name__ == "__main__":
    try:
        install_models()
        print(f"场景分割与相对深度模型已就绪：{_MODEL_DIR}")
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
