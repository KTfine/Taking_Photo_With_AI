"""Resolve foreground masks above the avatar in a fixed camera layer order."""

from collections.abc import Mapping
from typing import Protocol

import numpy as np

from .obstacles import panel_mask
from .scene import SceneAnalysis


class LiveMaskSource(Protocol):
    def set_enabled(self, enabled: bool) -> None: ...
    def latest(self) -> tuple[np.ndarray, np.ndarray | SceneAnalysis] | None: ...
    def mask_for_capture(self, frame: np.ndarray) -> np.ndarray | SceneAnalysis: ...


class SceneLayers:
    """Back-to-front scene layers, with fixed masks and one optional live source."""

    def __init__(self, layers: Mapping[str, np.ndarray | LiveMaskSource], *, infer_obstacle: bool = False):
        # Explicit scene masks take precedence over camera-inferred panels.
        self._infer_obstacle = infer_obstacle and not any(name != "person" for name in layers)
        self.names = (("obstacle",) if self._infer_obstacle else ()) + tuple(layers)
        self._person_index = self.names.index("person") if "person" in self.names else None
        self._static: list[tuple[int, np.ndarray]] = []
        self.live: LiveMaskSource | None = None
        self._live_index = -1
        for index, (name, source) in enumerate(layers.items(), start=int(self._infer_obstacle)):
            if isinstance(source, np.ndarray):
                mask = np.array(source, dtype=np.float32, copy=True)
                if mask.ndim != 2 or not mask.size or not np.all((mask >= 0) & (mask <= 1)):
                    raise ValueError(f"invalid foreground mask for scene layer {name!r}")
                mask.setflags(write=False)
                self._static.append((index, mask))
            else:
                if self.live is not None:
                    raise ValueError("only one live mask source is supported")
                self.live = source
                self._live_index = index

    def foreground(
        self, frame: np.ndarray, avatar_index: int, *, capture: bool
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None, np.ndarray | None]:
        """Return a matched frame, occluders, and a person mask for ground calibration."""
        frame, masks, person, scene = self.resolve(frame, avatar_index, capture=capture)
        if scene is not None and masks is not None and avatar_index == 0:
            masks = (*masks, *(obj.mask for obj in scene.objects))
        return frame, masks, person

    def support_view(self, frame, x=None, y=None):
        """Choose a matched exposure for a one-shot support search without waiting for inference."""
        try:
            matched, _, person, scene = self.resolve(frame, 0, capture=False)
        except RuntimeError:
            return frame, None, None
        if matched.shape[:2] != frame.shape[:2]:
            return frame, None, None
        if scene is not None and scene.fixed_camera:
            # A pillar hidden by the user now may be clear in the original room
            # exposure. Conversely, the user may have moved away since calibration.
            calibration = scene.calibration
            h, w = frame.shape[:2]
            cols = slice(None) if x is None else slice(max(0, int((x - .10) * w)), min(w, int((x + .10) * w) + 1))
            rows = slice(None) if y is None else slice(max(0, int((y - .14) * h)), min(h, int((y + .14) * h) + 1))
            region = np.s_[rows, cols]
            if calibration.person[region].mean() <= scene.foreground_person[region].mean():
                return calibration.frame, calibration.background, calibration.person
        return matched, scene, person

    def resolve(self, frame: np.ndarray, avatar_index: int, *, capture: bool, seat=None):
        """Return base masks and optional scene inference from the same camera frame."""
        scene = None
        masks = [mask for index, mask in self._static if index >= avatar_index]
        person = next((mask for index, mask in self._static if index == self._person_index), None)
        occludes = self._live_index >= avatar_index
        if self.live is not None and (occludes or self._live_index == self._person_index):
            # An optional sizing reference may still be warming up in front-layer shots.
            try:
                pair = (frame, self.live.mask_for_capture(frame)) if capture else self.live.latest()
            except RuntimeError:
                if occludes:
                    raise
                pair = None
            if pair is None:
                if occludes:
                    return frame, None, None, None
            else:
                frame, live_mask = pair
                if isinstance(live_mask, SceneAnalysis):
                    scene = live_mask
                    live_mask = scene.person
                if occludes:
                    masks.append(live_mask)
                if self._live_index == self._person_index:
                    person = live_mask
        if (person is not None and person.shape != frame.shape[:2]) or any(
            mask.shape != frame.shape[:2] for mask in masks
        ):
            raise RuntimeError("场景遮罩与相机画面尺寸不一致，请重新设置场景图层。")
        # A SceneAnalysis owns the camera's obstacle layer, including an empty result.
        # The panel helper is only for callers supplying a bare person mask.
        if self._infer_obstacle and avatar_index == 0 and scene is None:
            obstacle = panel_mask(frame, person)
            if obstacle is not None:
                masks.append(obstacle)
        return frame, tuple(masks), person, scene
