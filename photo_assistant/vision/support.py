"""Place a wall-bracing sprite from the floor or a legacy palm target."""
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..avatar.pose import AvatarPose
from .contact import contact_offset, place_contact, reference_placement
from .framing import Placement
from .ground import projected_height


@dataclass(frozen=True)
class WallBrace:
    placement: Placement
    pose: AvatarPose
    contact_xy: tuple[float, float]
    detected: bool = False
    floor_target: tuple[float, float] | None = None


@dataclass(frozen=True)
class _Upright:
    slope: float
    intercept: float
    top: float
    bottom: float
    side: str
    has_base: bool

    def x_at(self, y):
        return float(np.clip(self.intercept + self.slope * y, 0, 1))


def _color_spread(samples):
    center = np.median(samples, axis=0)
    return np.median(np.linalg.norm(samples - center, axis=1))


def _base_contrast(lab, col, row, gap):
    above = lab[max(0, row - 2 * gap):row, col]
    below = lab[row + gap:row + 3 * gap, col]
    if not above.size or not below.size:
        return 0.
    return np.linalg.norm(np.median(above, axis=0) - np.median(below, axis=0))


def _pillar_edge(frame, scene, person, x_hint, y_hint, side, *, current_x):
    """Rank nearby vertical contours by span, proximity and evidence of a solid side."""
    h, w = frame.shape[:2]
    if min(h, w) < 24:
        return None
    shrink = min(1., 640 / max(h, w))
    w, h = max(1, round(w * shrink)), max(1, round(h * shrink))
    lab = cv2.cvtColor(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
    lines = cv2.createLineSegmentDetector().detect(lab[:, :, 0])[0]
    segments = list(lines[:, 0]) if lines is not None else []
    # Silhouettes can supply a low-contrast edge even for a misclassified pillar.
    cover = np.zeros((h, w), np.uint8)
    if scene is not None:
        for obj in scene.objects:
            mask = cv2.resize(obj.mask, (w, h)) >= .5
            cover[mask] = 1
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.boundingRect(contour)[3] < .15 * h:
                    continue
                poly = cv2.approxPolyDP(contour, max(1.5, .006 * h), True)[:, 0]
                segments.extend(np.column_stack((poly, np.roll(poly, -1, axis=0))))
    if not segments:
        return None
    x1, y1, x2, y2 = np.asarray(segments, float).T
    dx, dy = x2 - x1, y2 - y1
    upright = (abs(dy) >= max(6, .07 * h)) & (abs(dx) <= .23 * abs(dy))
    slopes = np.divide(dx, dy, out=np.zeros_like(dx), where=upright)[upright]
    intercepts = x1[upright] - slopes * y1[upright]
    tops = np.minimum(y1, y2)[upright]
    bottoms = np.maximum(y1, y2)[upright]
    row_hint = np.clip(y_hint, 0, 1) * (h - 1)
    cols = intercepts + slopes * row_hint
    depth = cv2.resize(scene.inverse_depth, (w, h)) if scene is not None else None
    human = cv2.resize(person, (w, h)) >= .5 if person is not None else np.zeros_like(cover, bool)
    offsets = np.maximum(2, np.rint(w * np.array([.008, .018, .035])).astype(int))
    best = None
    best_score = -np.inf
    for i in np.flatnonzero(abs(cols / w - x_hint) <= .18):
        # Join interrupted stretches of the same physical edge (seams, occlusion).
        aligned = (abs(cols - cols[i]) <= max(2, .008 * w)) & (abs(slopes - slopes[i]) <= .075)
        lo, hi = tops[i], bottoms[i]
        for _ in range(3):
            joined = aligned & (tops <= hi + .12 * h) & (bottoms >= lo - .12 * h)
            lo, hi = tops[joined].min(), bottoms[joined].max()
        span = (hi - lo) / h
        y_gap = max(lo - row_hint, row_hint - hi, 0) / h
        if span < .19 or y_gap > .17:
            continue
        rows = np.linspace(lo, hi, 25).astype(int).clip(0, h - 1)
        center = np.rint(intercepts[i] + slopes[i] * rows).astype(int)[:, None]
        left = (center - offsets).clip(0, w - 1)
        right = (center + offsets).clip(0, w - 1)
        ys = rows[:, None]
        clear = ~(human[ys, left] | human[ys, right])
        if np.mean(clear) < .3:
            continue
        mask_step = np.mean(cover[ys, right][clear].astype(float) - cover[ys, left][clear])
        depth_step = 0.
        if depth is not None:
            delta = (depth[ys, right] - depth[ys, left])[clear]
            finite = delta[np.isfinite(delta)]
            if finite.size:
                depth_step = float(np.median(finite))
        lcolor, rcolor = lab[ys, left][clear].astype(float), lab[ys, right][clear].astype(float)
        contrast = np.median(np.linalg.norm(rcolor - lcolor, axis=1))
        # The broad face of a pillar usually varies less than its surroundings.
        solid = (1.4 * mask_step + np.clip(depth_step * 6, -1, 1)
                 + np.clip((_color_spread(lcolor) - _color_spread(rcolor)) / 45, -.5, .5))
        base_row = int(np.clip(hi, 0, h - 1))
        base_x = intercepts[i] + slopes[i] * hi
        base_cols = np.rint([base_x - offsets[0], base_x + offsets[0]]).astype(int).clip(0, w - 1)
        gap = max(2, round(.018 * h))
        base_changes = [_base_contrast(lab, col, base_row, gap) for col in base_cols]
        solid += np.clip((base_changes[1] - base_changes[0]) / 45, -.6, .6)
        if side is not None:
            preferred = side
        elif abs(solid) >= .15:
            preferred = "right" if solid > 0 else "left"
        else:
            preferred = "right" if cols[i] / w >= current_x else "left"
        sign = 1 if preferred == "right" else -1
        face_evidence = sign * solid
        # A crease halfway across a solid face has little evidence of free space.
        score = (span + .38 * min(1., contrast / 45) + .7 * face_evidence
                 - 4.5 * abs(cols[i] / w - x_hint) - 3 * y_gap)
        if score <= max(best_score, .12) or face_evidence < -.4:
            continue
        face_index = int(sign > 0)
        has_base = (.48 < hi / h < .97 and not human[base_row, base_cols[face_index]]
                    and base_changes[face_index] > 10)
        best_score = score
        best = _Upright(slopes[i] * h / w, intercepts[i] / w, lo / h, hi / h, preferred, bool(has_base))
    return best


def place_brace(shape, entries, current=None, *, floor_target=None, target_x=None, target_y=None, side=None, rotation=0.0,
                reference=None, horizon=.4, frame=None, scene=None, person=None):
    """The side names the support's screen direction relative to the avatar."""
    current = reference_placement(current)
    choices = [(pose, contact_offset(entry, entry.wall_contact_px, rotation))
               for pose, entry in entries if entry.wall_contact_px is not None]
    if not choices:
        raise ValueError("当前立绘库没有带手掌接触点的扶墙立绘")
    edge = None
    if floor_target is None and target_x is not None and frame is not None:
        y_hint = current.y + choices[0][1][1] * current.standing_height_ratio if target_y is None else target_y
        if len(choices) == 1:
            side = "left" if choices[0][1][0] < 0 else "right"
        edge = _pillar_edge(frame, scene, person, target_x, y_hint, side, current_x=current.x)
        if edge is not None:
            side = edge.side
    if side is None and target_x is not None:
        side = "left" if target_x < current.x else "right"
    pose, offset = choices[0]
    for candidate, vector in choices:
        if (side == "left" and vector[0] < 0) or (side == "right" and vector[0] > 0):
            pose, offset = candidate, vector
            break
    else:
        if floor_target is not None and side is not None:
            raise ValueError("当前立绘库没有朝所选墙面方向伸手的立绘")
    if floor_target is not None:
        wall_x, foot_y = floor_target
        ref = reference if reference is not None else current
        size = projected_height(ref.y, ref.standing_height_ratio, foot_y, horizon) * current.scale / ref.scale
        # The hand is vertically above wall_x. Its calibrated lateral reach sets
        # the shoe position in the room at the depth selected by the model.
        foot_x = wall_x - offset[0] * size * shape[0] / shape[1]
        placement = replace(current, x=foot_x, y=foot_y, standing_height_ratio=size,
                            source="扶墙站位", occlusion_y=None)
        return WallBrace(placement, pose, (wall_x, foot_y + offset[1] * size), floor_target=floor_target)
    if edge is not None:
        ref = reference_placement(reference)
        if edge.has_base and offset[1] < 0:
            size = projected_height(ref.y, ref.standing_height_ratio, edge.bottom, horizon) * current.scale / ref.scale
            if target_y is not None:
                size = float(np.clip((edge.bottom - target_y) / -offset[1], .80 * size, 1.20 * size))
            y = edge.bottom + offset[1] * size
            if edge.top <= y <= edge.bottom:
                x = edge.x_at(y)
                foot_x = x - offset[0] * size * shape[0] / shape[1]
                fixed = replace(current, x=foot_x, y=edge.bottom, standing_height_ratio=size, source="扶墙站位")
                return WallBrace(fixed, pose, (x, y), True)
        target_y = float(np.clip(y_hint, edge.top, edge.bottom))
        target_x = edge.x_at(target_y)
    placement, contact = place_contact(shape, current, offset, target_x, target_y,
                                       "扶墙站位", reference=reference, horizon=horizon)
    return WallBrace(placement, pose, contact, edge is not None)
