"""Camera-space geometry shared by the preview, encoder and shutter."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Placement:
    x: float
    y: float
    scale: float
    # Projected upright height / frame height. Each PNG has its own pixel calibration.
    standing_height_ratio: float
    framing: str = ""
    source: str = ""
    # A foreground tabletop can hide the person's feet entirely. Its head-side
    # edge gives a reliable behind-table depth even when the drawn shoes are lower.
    occlusion_y: float | None = None

    def already_beside(self, other, entry, face, width, height):
        """Allow ordinary sway before spending a follow request on a teleport."""
        ratio = self.standing_height_ratio / other.standing_height_ratio
        if not 0.80 <= ratio <= 1.25:
            return False
        dx, dy = (self.x - other.x) * width, (self.y - other.y) * height
        head = face.width if face else max(1, other.standing_height_ratio * height * 0.15)
        if other.framing == "全身":
            return abs(dx) <= 0.9 * head and abs(dy) <= 0.45 * head
        if entry.face_box_px:
            # Portrait feet can lie far below the frame. Compare the visible faces.
            left, top, right, bottom = entry.face_box_px
            dz = (self.standing_height_ratio - other.standing_height_ratio) * height / entry.standing_height_px
            dx += ((left + right) / 2 - entry.anchor_px[0]) * dz
            dy += ((top + bottom) / 2 - entry.anchor_px[1]) * dz
        return abs(dx) <= 0.75 * head and abs(dy) <= 0.65 * head
