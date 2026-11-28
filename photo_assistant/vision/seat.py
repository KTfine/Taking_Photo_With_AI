"""Place a seated sprite at the model's chosen point and composite its occluders."""
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .contact import contact_offset, place_contact, reference_placement
from .framing import Placement
from .ground import projected_height


_SEAT_LABELS = {"dining table", "bench", "chair", "couch", "bed"}


def _furniture_at(scene, point, distance):
    """Choose the intended instance, allowing an imprecise click just outside its mask."""
    x, y = point
    choices = []
    for obj in scene.objects if scene is not None else ():
        if obj.label not in _SEAT_LABELS:
            continue
        binary = (obj.mask >= .5).astype(np.uint8)
        h, w = binary.shape
        left, top, width, height = cv2.boundingRect(binary)
        if width < max(5, .035 * w) or height < 3:
            continue
        dx = max(0, left / w - x, x - (left + width) / w)
        dy = max(0, top / h - y, y - (top + height) / h)
        if distance is None and (dx > .055 or dy > .09):
            continue
        if distance is None:
            rank = dx + dy + .12 * abs((left + .5 * width) / w - x)
        else:
            rank = (top + height) / h * (1 if distance == "far" else -1)
        choices.append((rank, obj, binary, (left, top, width, height)))
    return min(choices, key=lambda item: item[0])[1:] if choices else None


def _mask_rim(furniture, x):
    """Find the edge of a broad seat that ends above its narrow supports."""
    obj, mask, (left, top, width, height) = furniture
    h, w = mask.shape
    col = round(np.clip(x * w, left + .12 * width, left + .88 * width))
    roi = mask[top:top + height, left:left + width]
    broad = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((1, max(3, round(.19 * width))), np.uint8))
    half = max(1, round(.035 * width))
    strip = broad[:, max(0, col - left - half):min(width, col - left + half + 1)]
    rows = np.flatnonzero(strip.mean(axis=1) >= .55)
    if not len(rows):
        return None
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    runs = [run for run in runs if len(run) >= max(2, .035 * height)]
    if not runs:
        return None
    rim = (min(runs, key=lambda run: abs(run[-1] / height - .55)) if obj.label == "chair" else runs[-1])[-1]
    # A solid front continues below its top. Its mask bottom is the floor;
    # use the visible seam between top and front for that case.
    if rim > height * .86 and height > .18 * width:
        return None
    return col / w, (top + rim) / h


def _seat_edge(frame, scene, point, distance, pointed, person=None):
    """Rank local seat rims by support, contrast, depth shape and the model's aim."""
    x, y = point
    furniture = _furniture_at(scene, point, distance)
    bounds = None
    if furniture is not None:
        obj, mask, (left, top, width, height) = furniture
        mh, mw = mask.shape
        bounds = (left / mw, top / mh, (left + width) / mw, (top + height) / mh)
        if not pointed:
            x, y = (left + .5 * width) / mw, (top + .52 * height) / mh
        for aim_x in (x, x - .16 * width / mw, x + .16 * width / mw):
            rim = _mask_rim(furniture, aim_x)
            if rim is not None and scene.foreground_person[_pixel((mh, mw), rim)] < .5:
                return rim

    # Work at a bounded resolution once per command. A local straight segment
    # survives perspective and does not require all four corners to be visible.
    scale = min(1., 600 / max(frame.shape[:2]))
    w, h = max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale))
    if min(h, w) < 24:
        return None
    small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), .8)
    # At a coarser scale the short strokes on a textured or chipped rim merge.
    detector = cv2.createLineSegmentDetector()
    segments = [lines[:, 0] for image in (gray, cv2.GaussianBlur(gray, (0, 0), max(1.5, w / 200.)))
                if (lines := detector.detect(image)[0]) is not None]
    if not segments:
        return None
    lines = np.concatenate(segments)
    lines = np.where((lines[:, 0] <= lines[:, 2])[:, None], lines, lines[:, [2, 3, 0, 1]])
    x0, y0, x1, y1 = lines.T
    span = x1 - x0
    lines = lines[(span >= .045 * w) & (np.abs(y1 - y0) <= .65 * span)]
    starts, tops, ends, bottoms = lines.T
    slopes = (bottoms - tops) / (ends - starts)
    depth = None
    if scene is not None:
        person = scene.foreground_person
        depth = cv2.resize(scene.inverse_depth, (w, h), interpolation=cv2.INTER_AREA)
    if person is not None:
        person = cv2.resize(person, (w, h), interpolation=cv2.INTER_NEAREST)
    best, best_score = None, 0.
    for x0, y0, x1, y1 in lines:
        span = x1 - x0
        slope = (y1 - y0) / span
        col = np.clip(x * w, x0 + 2, x1 - 2)
        row = y0 + slope * (col - x0)
        ex, ey = float(col / w), float(row / h)
        if not .12 < ey < .94 or (pointed and (abs(ex - x) > .12 or abs(ey - y) > .20)):
            continue
        if bounds is not None:
            left, top, right, bottom = bounds
            if not (left <= ex <= right and top + .08 * (bottom - top) <= ey <= bottom - .06 * (bottom - top)):
                continue
        xs = np.rint(np.linspace(max(x0, col - .09 * w), min(x1, col + .09 * w), 17)).astype(int).clip(0, w - 1)
        ys = np.rint(y0 + slope * (xs - x0)).astype(int)
        gap = max(2, round(.014 * h))
        far = max(gap + 1, round(.055 * h))
        clear = (ys >= far) & (ys < h - far)
        if person is not None:
            clear &= person[ys.clip(0, h - 1), xs] < .5
            if person[round(row), round(col)] >= .5:
                continue
        if clear.sum() < 6:
            continue
        xs, ys = xs[clear], ys[clear]
        contrast = np.median(gray[ys - gap, xs].astype(float) - gray[ys + gap, xs])
        if abs(contrast) < 5:
            continue
        # A top plane recedes above the lip; the upright front immediately
        # below it stays at similar depth. The floor at the base does the opposite.
        bend = raised = 0.
        if depth is not None:
            above = depth[ys - gap, xs] - depth[ys - far, xs]
            below = depth[ys + far, xs] - depth[ys + gap, xs]
            bend = float(np.clip(np.nan_to_num(np.median(above - below)) / .065, -1., 1.))
            if scene.ground is not None:
                elevation = np.median(depth[ys + gap, xs]) - scene.ground.depth_at(ex, ey)
                raised = float(np.clip(np.nan_to_num(elevation) / .16, 0., 1.))
        if bounds is None and bend < .18 and raised < .18:
            # Without usable depth, require another edge outlining a top or
            # front face. A single painted stripe should not move the character.
            spacing = abs(tops + slopes * (col - starts) - row)
            paired = ((starts <= col + .015 * w) & (ends >= col - .015 * w)
                      & (abs(slopes - slope) < .32) & (spacing > .04 * h) & (spacing < .34 * h))
            if not paired.any():
                continue
        strength = min(abs(contrast) / 55, 1.)
        score = (.46 * strength + .25 * min(span / (.23 * w), 1.) + .46 * bend + .17 * raised
                 + .14 * np.clip(contrast / 35., -1., 1.) - 1.7 * abs(ey - y) - 2.7 * abs(ex - x))
        if not pointed and distance in ("near", "far"):
            score += (.24 if distance == "near" else -.24) * (ey - .5)
        if bounds is None and score < .49:
            continue
        if score > best_score:
            best_score, best = score, (ex, ey)
    return best


def _seat_floor(frame, scene, point, host, detected):
    """Project the supporting surface's disparity onto the floor at the same depth."""
    if scene is None or scene.ground is None:
        return None
    x, y = point
    h, w = scene.person.shape
    row, col = _pixel((h, w), point)
    half = max(2, round(.025 * w))
    # Sample just inside the lip. Under a thin tabletop the background is visible.
    band = max(3, round(.016 * h))
    patch = np.s_[max(0, row - band):row + 1, max(0, col - half):min(w, col + half + 1)]
    values = scene.inverse_depth[patch]
    valid = np.isfinite(values) & (scene.foreground_person[patch] < .5)
    grounded = None
    if host is not None:
        valid &= host.mask[patch] >= .5
        grounded = next(front for obj, front in zip(scene.objects, scene.furniture_fronts) if obj is host)
    elif not detected:
        return None
    intercept = scene.ground.depth_at(x, 0)
    slope = scene.ground.depth_at(x, 1) - intercept
    if valid.sum() < 3 or slope <= .05:
        return grounded
    floor_y = float((np.median(values[valid]) - intercept) / slope)
    if not y < floor_y < min(1.55, y + .65):
        return grounded
    if host is not None:
        # A visible front foot is a more precise floor anchor when local depth
        # agrees. On a long receding rim a distant contact has its own depth.
        return grounded if grounded is not None and abs(grounded - floor_y) <= .10 else floor_y
    spread = max(2, round(.070 * h))
    gap = max(1, round(.005 * h))
    predicted = round(floor_y * h)
    rows = np.arange(max(row + 3 * gap, predicted - spread), min(h - gap, predicted + spread))
    if not len(rows):
        return floor_y
    # Perspective and monocular depth are approximate. Compare thin bands
    # on either side of a horizontal base, allowing textured or broken edges.
    cols = np.linspace(max(0, col - half), min(w - 1, col + half), 15).astype(int)
    upper = frame[(rows - gap)[:, None], cols].astype(np.int16)
    lower = frame[(rows + gap)[:, None], cols].astype(np.int16)
    contrast = np.median(np.max(abs(lower - upper), axis=2), axis=1)
    quality = np.minimum(contrast / 34., 1.) - .24 * abs(rows - predicted) / spread
    best = int(np.argmax(quality))
    return float(rows[best] / h) if quality[best] >= .50 else floor_y


def _pixel(shape, point):
    h, w = shape
    x, y = point
    if 0 <= x <= 1 and 0 <= y <= 1:
        return min(h - 1, round(y * h)), min(w - 1, round(x * w))
    return None


@dataclass(frozen=True)
class TableSeat:
    placement: Placement
    support_xy: tuple[float, float]
    floor_xy: tuple[float, float]
    detected: bool = False

    @property
    def ground_y(self):
        return self.floor_xy[1]

    def host_at(self, scene):
        """Identify the supporting instance at the contact point."""
        if scene.fixed_camera:
            scene = scene.calibration.background
        pixel = _pixel(scene.person.shape, self.support_xy)
        if pixel is None:
            return None
        row, col = pixel
        # At a silhouette boundary the nearest pixel center can lie just outside
        # the support. Prefer a direct hit over neighbouring mask pixels.
        region = np.s_[max(0, row - 1):row + 2, max(0, col - 1):col + 2]
        return max((obj for obj in scene.objects if np.any(obj.mask[region] >= .5)),
                   key=lambda obj: (obj.mask[row, col], obj.confidence), default=None)

    def _support_depth(self, scene, host=None):
        pixel = _pixel(scene.person.shape, self.support_xy)
        if pixel is not None:
            row, col = pixel
            region = np.s_[max(0, row - 2):row + 3, max(0, col - 2):col + 3]
            depth = scene.inverse_depth[region]
            valid = np.isfinite(depth) & (scene.foreground_person[region] < .5)
            if host is not None:
                valid &= host.mask[region] >= .5
            if valid.any():
                return float(np.median(depth[valid]))
        if scene.ground is not None:
            return scene.ground.depth_at(self.support_xy[0], self.ground_y)
        return None

    def foreground(self, scene):
        """Expose the supporting instance while preserving nearer people and objects."""
        host = self.host_at(scene)
        cover = np.zeros_like(scene.person)
        for obj in scene.objects:
            if obj is not host:
                np.maximum(cover, obj.mask, out=cover)
        depth = self._support_depth(scene, host)
        if depth is None:
            return cover, scene.foreground_person
        closer = np.clip((scene.inverse_depth - depth - .012) / .02 + .5, 0, 1)
        return cover * closer, scene.people_at_depth(depth)

    def occluding_panel(self, panel, scene):
        """Expose hanging legs on the support face, preserving nearer panel pixels."""
        pixel = _pixel(panel.shape, self.support_xy)
        if pixel is None:
            return panel
        row, col = pixel
        if not panel[row:row + 3, max(0, col - 1):col + 2].any():
            return panel
        depth = self._support_depth(scene.calibration.background if scene.fixed_camera else scene)
        if depth is None:
            return panel
        height, width = panel.shape
        half_width = round(.5 * self.placement.standing_height_ratio * height)
        region = np.s_[row:min(height, max(row + 1, round(self.ground_y * height) + 1)),
                       max(0, col - half_width):min(width, col + half_width + 1)]
        visible = panel.copy()
        visible[region] *= scene.inverse_depth[region] > depth + .045
        return visible


def place_seat(shape, entry, current=None, *, target_x=None, target_y=None, rotation=0.0,
               reference=None, horizon=.4, frame=None, scene=None, distance=None, person=None):
    """Align the hip to a nearby seat rim, falling back to the requested point."""
    if entry.seat_contact_px is None:
        raise ValueError("当前立绘没有坐姿支撑点")
    offset = contact_offset(entry, entry.seat_contact_px, rotation)
    current = reference_placement(current)
    rim = None
    if frame is not None:
        pointed = target_x is not None and target_y is not None
        aim = (target_x if target_x is not None else current.x,
               target_y if target_y is not None else .65)
        rim = _seat_edge(frame, scene, aim, None if pointed else (distance or "near"), pointed, person)
        if rim is not None:
            if pointed and abs(rim[0] - target_x) * shape[1] < 2 and abs(rim[1] - target_y) * shape[0] < 2:
                rim = target_x, target_y
            target_x, target_y = rim
    placement, support = place_contact(shape, current, offset, target_x, target_y,
                                       "边缘坐姿", reference=reference, horizon=horizon)
    # On standing up, the shoes reach the ground a little below the dangling pose.
    floor = support[0], placement.y + .08 * placement.standing_height_ratio
    seat = TableSeat(placement, support, floor, detected=rim is not None)
    if frame is None or scene is None or scene.ground is None or _pixel(shape, support) is None:
        return seat
    host = seat.host_at(scene)
    if host is not None and host.label not in _SEAT_LABELS:
        host = None
    floor_y = _seat_floor(frame, scene, support, host, seat.detected)
    if floor_y is None:
        return seat
    baseline = reference if reference is not None else current
    size = projected_height(baseline.y, baseline.standing_height_ratio, floor_y, horizon)
    size *= current.scale / baseline.scale
    placement = replace(placement, x=support[0] - offset[0] * size * shape[0] / shape[1],
                        y=support[1] - offset[1] * size, standing_height_ratio=size)
    return replace(seat, placement=placement, floor_xy=(support[0], floor_y))
