"""DeepSeek grounds a reference photo; SAM 2.1 Tiny decodes its static objects on CPU."""
import asyncio
from concurrent.futures import Future, InvalidStateError
import json
import logging
from queue import SimpleQueue
import re
import threading
import time
from dataclasses import replace

import cv2
import numpy as np

from photo_assistant.api.client import DeepSeekClient, Image
from .scene_objects import SAM_DECODER, SAM_ENCODER, SceneObject


WHOLE_SYSTEM = (
    "Locate up to six prominent physical objects in the photo that could occlude a virtual "
    "companion. Include prominent people. Ignore ground, walls, sky, shadows and tiny accessories. "
    "For each object give a concise English label, a tight bounding box of the entire visible "
    "instance [left,top,right,bottom], and 2 to 4 positive click points [x,y]. The box should "
    "span its full silhouette, including portions visible on either side of an occluder. "
    "Spread clicks across distinct visible solid parts (upper/lower, left/right, different "
    "surfaces). Keep clicks well inside the named material, off holes, shadows, other objects "
    "and gray privacy patches. Do not include objects whose material you cannot point to. "
    "Every coordinate is an integer 0..1000 normalized to the whole photo; x rightward, y downward. "
    "Only return a JSON array of objects with label, box and points."
)


def parse_points(reply, whole=False):
    data = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", reply))
    if not isinstance(data, list) or len(data) > 6:
        raise ValueError("Expected up to six objects")
    for point in data:
        if not isinstance(point["label"], str) or not point["label"].strip():
            raise ValueError("Missing label")
        if whole:
            b, pts = point["box"], point["points"]
            if isinstance(pts, list) and 4 <= len(pts) <= 8 and len(pts) % 2 == 0 and all(type(n) is int for n in pts):
                pts = point["points"] = [pts[i:i+2] for i in range(0, len(pts), 2)]
            if len(b) != 4 or not (b[0] < b[2] and b[1] < b[3]) or not 2 <= len(pts) <= 4:
                raise ValueError("Malformed whole-object prompt")
            if any(len(pair) != 2 for pair in pts):
                raise ValueError("Expected x,y pairs")
            coords = [*b, *(coord for pair in pts for coord in pair)]
        else:
            coords = [point["x"], point["y"]]
        if any(type(coord) is not int or not 0 <= coord <= 1000 for coord in coords):
            raise ValueError("Point outside the normalized image")
    return data


def is_person_label(label):
    # The object name comes before spatial qualifiers such as "rock behind a person".
    name = re.split(r"\b(?:behind|beside|near|next to|with|wearing|in|on|holding|by)\b",
                    label.casefold(), maxsplit=1)[0]
    return bool(re.search(r"\b(?:persons?|people|humans?|m[ae]n|wom[ae]n|boys?|girls?|child(?:ren)?|"
                          r"adults?|pedestrians?|bystanders?|students?|photographers?)\b", name))


def _scene_label(label):
    """Preserve the furniture vocabulary consumed by seat placement and depth ordering."""
    name = label.lower().strip()
    for word, canonical in (("table", "dining table"), ("desk", "dining table"), ("sofa", "couch"),
                            ("couch", "couch"), ("chair", "chair"), ("bench", "bench"), ("bed", "bed")):
        if name == word or name.endswith(" " + word):
            return canonical
    return name


def _fill_rock_pinholes(mask):
    # Dark inclusions and plaques on a solid rock can otherwise reveal the sprite through its surface.
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    tile = mask[y:y+h, x:x+w]
    if not tile.size:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~tile).astype(np.uint8), connectivity=8)
    fill = stats[:, cv2.CC_STAT_AREA] <= .012 * tile.sum()
    fill[0] = False
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        fill[edge] = False
    tile |= fill[labels]


class SamTiny:
    def __init__(self):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.encoder, self.decoder = (
            ort.InferenceSession(model.read(), opts, providers=["CPUExecutionProvider"])
            for model in (SAM_ENCODER, SAM_DECODER)
        )

    def segment(self, frame, points, output_size):
        h, w = frame.shape[:2]
        points = [p for p in points if not is_person_label(p["label"])]
        if not points:
            return ()
        rgb = cv2.cvtColor(cv2.resize(frame, (1024, 1024)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        rgb -= np.float32([.485, .456, .406])
        rgb /= np.float32([.229, .224, .225])
        features = self.encoder.run(None, {"image": rgb.transpose(2, 0, 1)[None].copy()})
        inputs = {node.name: value for node, value in zip(self.encoder.get_outputs(), features)}
        objects = []
        for p in points:
            box, clicks = p["box"], p["points"]
            xy = [[round(x * (w - 1) / 1000), round(y * (h - 1) / 1000)]
                  for x, y in [box[:2], box[2:], *clicks]]
            coords = np.float32([xy]) * np.float32([1024/w, 1024/h])
            pad = (coords[0, 1] - coords[0, 0]) * .10
            coords[0, 0] = np.maximum(0, coords[0, 0] - pad)
            coords[0, 1] = np.minimum(1023, coords[0, 1] + pad)
            logits, iou = self.decoder.run(["mask_logits", "iou"], {
                **inputs, "point_coords": coords, "point_labels": np.int64([[2, 3] + [1] * len(clicks)])})
            index = int(iou[0].argmax())
            mask = cv2.resize(logits[0, index], output_size) > 0
            if re.search(r"\b(?:rocks?|stones?|boulders?)\b", p["label"], re.IGNORECASE):
                _fill_rock_pinholes(mask)
            if mask.any():
                objects.append(SceneObject(_scene_label(p["label"]), float(iou[0, index]), mask.astype(np.float32)))
        return tuple(objects)


class GroundingWorker:
    """One cancellable network request and one local model owner, away from the person worker."""
    def __init__(self, api_key):
        self.api_key = api_key
        self.sam = None
        self.jobs = SimpleQueue()
        self.thread = threading.Thread(target=self._serve, name="static-scene-grounding", daemon=True)
        self.thread.start()

    def _serve(self):
        with asyncio.Runner() as runner:
            loop = runner.get_loop()
            while (job := self.jobs.get()) is not None:
                frame, result = job
                if result.cancelled():
                    continue
                task = loop.create_task(self._analyze(frame))
                def cancel(done, task=task):
                    if done.cancelled():
                        loop.call_soon_threadsafe(task.cancel)
                result.add_done_callback(cancel)
                try:
                    value = loop.run_until_complete(task)
                except asyncio.CancelledError:
                    continue
                except Exception as exc:
                    try:
                        result.set_exception(exc)
                    except InvalidStateError:
                        pass  # Mode changed while the request was finishing.
                else:
                    try:
                        result.set_result(value)
                    except InvalidStateError:
                        pass

    def submit(self, frame):
        result = Future()
        self.jobs.put((frame, result))
        return result

    async def _analyze(self, frame):
        h, w = frame.shape[:2]
        ratio = min(1., 960 / max(w, h))
        image = cv2.resize(frame, (max(1, round(ratio*w)), max(1, round(ratio*h))),
                           interpolation=cv2.INTER_AREA) if ratio < 1 else frame
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("无法编码场景图像")
        messages = [{"role": "system", "content": WHOLE_SYSTEM}, {"role": "user", "content": [
            Image(jpeg.tobytes()).block(), {"type": "text", "text": "Locate the main objects in this photograph."}]}]
        async with DeepSeekClient(self.api_key, timeout=90, max_tokens=6144) as client:
            reply = await client.complete(messages)
        points = parse_points(reply.text, whole=True)
        # Human boxes can corroborate PPHumanSeg on THIS exposure; never decode a person with SAM.
        boxes = tuple(tuple(round(v * k / 1000) for v, k in zip(p["box"], (w, h, w, h)))
                      for p in points if is_person_label(p["label"]))
        if all(is_person_label(p["label"]) for p in points):
            return (), boxes
        if self.sam is None:
            self.sam = SamTiny()
        return self.sam.segment(image, points, (w, h)), boxes

    def close(self):
        self.jobs.put(None)
        self.thread.join(timeout=.25)


def _tracking_image(frame):
    h, w = frame.shape[:2]
    scale = min(1, 384 / max(h, w))
    return cv2.cvtColor(cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))),
                                   interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def _align(reference, current, size):
    """Estimate handheld camera motion; reject cuts, weak matches and excessive parallax."""
    if np.array_equal(reference, current):
        return np.eye(2, 3)
    corners = cv2.goodFeaturesToTrack(reference, 180, .025, 6)
    if corners is None or len(corners) < 12:
        return None
    found, status, error = cv2.calcOpticalFlowPyrLK(reference, current, corners, None)
    valid = status.ravel().astype(bool) & (error.ravel() < 15)
    if np.count_nonzero(valid) < 12:
        return None
    src, dst = corners[valid, 0], found[valid, 0]
    transform, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=1.7)
    if transform is None or inliers.mean() < .65:
        return None
    good = src[inliers.ravel() != 0]
    h, w = reference.shape
    if np.ptp(good[:, 0]) < .40*w or np.ptp(good[:, 1]) < .35*h:
        return None
    if not .8 <= np.linalg.norm(transform[0, :2]) <= 1.25 or np.any(abs(transform[:, 2]) > (.22*w, .22*h)):
        return None
    scale = np.diag([size[0]/w, size[1]/h, 1.])
    return (scale @ np.vstack((transform, [0, 0, 1])) @ np.linalg.inv(scale))[:2]


class GroundedObjects:
    """Poll on the vision thread; publish results only against their reference frame."""
    def __init__(self, api_key, fixed_camera):
        self.api_key, self.fixed_camera = api_key, fixed_camera
        self.worker = None
        self.pending = None
        self.reset()

    def reset(self):
        if self.pending is not None:
            self.pending.cancel()
        self.pending = self.reference = self.objects = self.tracking_image = None
        self.person_boxes = ()
        self.retry_at = 0.

    def close(self):
        self.reset()
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def _start(self, frame):
        self.reset()
        if self.worker is None:
            self.worker = GroundingWorker(self.api_key)
        self.reference = frame.copy() if frame.flags.writeable else frame
        if not self.fixed_camera:
            self.tracking_image = _tracking_image(frame)
        self.pending = self.worker.submit(self.reference)

    def poll(self, frame):
        if self.pending is not None and self.pending.done():
            job, self.pending = self.pending, None
            try:
                self.objects, self.person_boxes = job.result()
                return True
            except Exception as exc:
                logging.getLogger(__name__).warning("静物识别暂不可用，人物分割继续：%s", exc)
                self.retry_at = time.monotonic() + 30
        if self.reference is not None and self.objects is None and self.pending is None:
            if time.monotonic() >= self.retry_at:
                self._start(frame)
        return False

    def objects_for(self, frame):
        if self.reference is None or self.reference.shape != frame.shape:
            self._start(frame)
        self.poll(frame)
        if self.objects is None:
            return ()
        if self.fixed_camera or self.reference is frame:
            return self.objects
        h, w = frame.shape[:2]
        transform = _align(self.tracking_image, _tracking_image(frame), (w, h))
        if transform is None:
            self._start(frame)
            return ()
        warped = []
        for obj in self.objects:
            mask = cv2.warpAffine(obj.mask, transform, (w, h), flags=cv2.INTER_NEAREST)
            if mask.any():
                warped.append(replace(obj, mask=mask))
        return tuple(warped)


