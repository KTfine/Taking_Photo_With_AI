"""Project a sprite's calibrated contact pixel onto a point in the camera view."""
from dataclasses import replace
from math import cos, radians, sin

from .framing import Placement
from .ground import camera_reference, projected_height


def reference_placement(current):
    if current is not None:
        return current
    x, y, size = camera_reference()
    return Placement(x, y, 1., size)


def contact_offset(entry, contact_px, rotation):
    """Vector from shoes to contact, in units of the sprite's standing height."""
    dx = (contact_px[0] - entry.anchor_px[0]) / entry.standing_height_px
    dy = (contact_px[1] - entry.anchor_px[1]) / entry.standing_height_px
    angle = radians(rotation)
    return cos(angle) * dx - sin(angle) * dy, sin(angle) * dx + cos(angle) * dy


def place_contact(shape, current, offset, target_x, target_y, source, *, reference, horizon):
    height, width = shape
    dx, dy = offset
    dx *= height / width
    size = current.standing_height_ratio
    if target_y is None:
        foot_y = current.y
        target_y = foot_y + dy * size
    else:
        # Measure every requested point against the same calibrated sprite, so
        # returning to a contact also returns to its original apparent height.
        reference = reference_placement(reference)
        reference_size = reference.standing_height_ratio
        estimated_foot_y = target_y - dy * reference_size
        size = projected_height(reference.y, reference_size, estimated_foot_y, horizon)
        size *= current.scale / reference.scale
        foot_y = target_y - dy * size
    if target_x is None:
        foot_x = current.x
        target_x = foot_x + dx * size
    else:
        foot_x = target_x - dx * size
    placement = replace(current, x=foot_x, y=foot_y, standing_height_ratio=size, source=source)
    return placement, (target_x, target_y)
