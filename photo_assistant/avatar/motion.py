"""Screen-space travel between two projected avatar placements."""

from dataclasses import dataclass
from math import hypot, isfinite, sqrt


@dataclass(frozen=True)
class HopTuning:
    """Travel units are frame heights. Time is in seconds."""

    speed: float = 1.65          # maximum frame heights per second
    acceleration: float = 8.0   # frame heights per second squared at takeoff
    deceleration: float = 9.0   # frame heights per second squared on approach
    max_lift_ratio: float = 0.022  # vertical lift as a fraction of the frame height
    min_travel: float = 0.012   # snap smaller position AND size changes to their target

    def __post_init__(self):
        for value in (self.speed, self.acceleration, self.deceleration):
            if not isfinite(value) or value <= 0:
                raise ValueError("speed, acceleration and deceleration must be finite and positive")
        for value in (self.max_lift_ratio, self.min_travel):
            if not isfinite(value) or value < 0:
                raise ValueError("max_lift_ratio and min_travel must be finite and nonnegative")


DEFAULT_HOP_TUNING = HopTuning()


@dataclass(frozen=True)
class HopSample:
    x: float
    y: float              # foot position on the ground, used for depth and occlusion
    height_ratio: float   # projected standing height divided by frame height
    lift: float           # subtract from y only for drawing
    progress: float
    finished: bool


@dataclass(frozen=True)
class HopMotion:
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    start_height_ratio: float
    end_height_ratio: float
    started_at: float
    duration: float
    direction: int
    _accel_time: float
    _decel_time: float
    _peak_lift: float

    @classmethod
    def between(cls, start_xy, end_xy, start_height_ratio, end_height_ratio, *,
                aspect, started_at, tuning=DEFAULT_HOP_TUNING):
        """Plan once. x/y use frame width/height respectively; aspect is width/height."""
        dx = end_xy[0] - start_xy[0]
        ground_distance = hypot(dx * aspect, end_xy[1] - start_xy[1])
        distance = max(ground_distance, abs(end_height_ratio - start_height_ratio))
        accel_time = decel_time = duration = 0.0
        if distance > tuning.min_travel:
            # Short moves reach their braking point before reaching cruising speed.
            ramp_factor = 1 / tuning.acceleration + 1 / tuning.deceleration
            peak_speed = min(tuning.speed, sqrt(2 * distance / ramp_factor))
            accel_time = peak_speed / tuning.acceleration
            decel_time = peak_speed / tuning.deceleration
            duration = distance / peak_speed + (accel_time + decel_time) / 2
        direction = (dx > 0) - (dx < 0) if ground_distance > tuning.min_travel else 0
        # Small figures and short strides need proportionally less clearance.
        peak_lift = min(tuning.max_lift_ratio, 0.045 * min(start_height_ratio, end_height_ratio),
                        0.12 * ground_distance) if direction else 0.0
        return cls(start_xy, end_xy, start_height_ratio, end_height_ratio, started_at,
                   duration, direction, accel_time, decel_time, peak_lift)

    def sample(self, now: float) -> HopSample:
        if now >= self.started_at + self.duration or self.duration == 0:
            return HopSample(*self.end_xy, self.end_height_ratio, 0.0, 1.0, True)
        elapsed = max(0.0, now - self.started_at)
        remaining = self.duration - elapsed
        # The area under the trapezoidal speed curve must equal one full move.
        peak_rate = 1 / (self.duration - (self._accel_time + self._decel_time) / 2)
        if elapsed < self._accel_time:
            progress = 0.5 * peak_rate * elapsed ** 2 / self._accel_time
        elif remaining < self._decel_time:
            progress = 1 - 0.5 * peak_rate * remaining ** 2 / self._decel_time
        else:
            progress = peak_rate * (elapsed - self._accel_time / 2)
        t = elapsed / self.duration
        lift = self._peak_lift * 4 * t * (1 - t)
        x = self.start_xy[0] + (self.end_xy[0] - self.start_xy[0]) * progress
        y = self.start_xy[1] + (self.end_xy[1] - self.start_xy[1]) * progress
        height = self.start_height_ratio + (self.end_height_ratio - self.start_height_ratio) * progress
        return HopSample(x, y, height, lift, progress, False)
