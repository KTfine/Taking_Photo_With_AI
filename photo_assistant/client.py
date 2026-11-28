"""Interactive photo assistant using camera frames and the DeepSeek API."""

import argparse
import asyncio
import getpass
import codecs
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import threading
import time
import traceback
import warnings

import numpy as np

from .api import session as direct_api
from .api.client import configured_api_key, read_project_settings
from .avatar.controller import AvatarController, AvatarState
from .avatar.frames import AvatarFrames, apply_teleport_effect
from .avatar.motion import DEFAULT_HOP_TUNING, HopMotion, HopTuning
from .avatar.pose import AvatarPose, WHITE_DRAGON_CATALOG
from .console import TerminalOutput
from .paths import PROJECT_ROOT
from .prompt_settings import add_prompt_options, load_prompt_options
from .prompts import (
    CO_PHOTO_COMMAND_PROMPT, CO_PHOTO_OBSERVATION_PROMPT, FIXED_CAMERA_CONTEXT,
    GUIDANCE_OBSERVATION_PROMPT, LIVE_ENTRY_CONTEXT,
    MOVING_CAMERA_CONTEXT, PHOTO_GUIDANCE_PROMPT, character_name_for,
)
from .protocol import Command, StreamingCommandParser
from .speech_output import SpeechOutput
from .voice_input import recognize_microphone
from .vision.beside import side_placement, standing_entry
from .vision.camera import open_camera
from .vision.framing import Placement
from .vision.ground import camera_reference, projected_height
from .vision.head import measure_face
from .vision.layers import LiveMaskSource, SceneLayers
from .vision.occlusion import PersonOcclusion
from .vision.peek import peek_placement, shoulder_furniture_cover
from .vision.perspective import (
    PORTRAIT_CHEEK_RATIO, PORTRAIT_FACE_DROP, PersonSilhouettes, matched_standing_height_px,
    person_reference, standing_height_px,
)
from .vision.scene import SceneSegmenter
from .vision.seat import place_seat
from .vision.support import WallBrace, place_brace


MODES = ("guidance", "co-photo")
DEFAULT_CAMERA_DEVICE = 701
OBSERVATION_INTERVAL_SECONDS = 3.0


class RealtimeServiceError(RuntimeError):
    pass


class FrontendEventLogger:
    """Thread-safe JSONL log for protocol, parser, control, and failure events."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()

    def record(self, event: str, **fields) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **fields,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self._file.write(line + "\n")

    def record_exception(self, event: str, exc: BaseException) -> None:
        self.record(
            event,
            error_type=type(exc).__name__,
            error=str(exc),
            traceback="".join(traceback.format_exception(exc)),
        )

    def close(self) -> None:
        with self._lock:
            self._file.close()


class ConsoleTextInput:
    """One nonblocking input source and pending queue for all model sessions.

    The sender acknowledges a line only after the session accepts it. Mode
    changes therefore cannot discard a line waiting to be sent. No blocking
    input()/executor thread is created for each reconnect.
    """

    def __init__(self, stream=None, *, terminal: TerminalOutput | None = None) -> None:
        self.stream = sys.stdin if stream is None else stream
        self.terminal = terminal if terminal is not None else TerminalOutput()
        self.pending: deque[str] = deque()
        self.voice_active = False
        self.voice_changed_at = float("-inf")
        self.eof = False
        self.interrupted = False
        self._line = ""
        self._posix_editor = False
        self._escape_prefix = ""
        self._high_surrogate = ""
        encoding = getattr(self.stream, "encoding", None) or "utf-8"
        self._decoder = codecs.getincrementaldecoder(encoding)(errors="replace")

    def put(self, text: str) -> None:
        if text.strip():
            self.pending.append(text.strip())

    def peek(self) -> str | None:
        return self.pending[0] if self.pending else None

    def acknowledge(self, text: str) -> None:
        if self.pending and self.pending[0] == text:
            self.pending.popleft()

    async def run_microphone(
        self, stop_event: threading.Event, *, api_key: str, device: str | int | None = None,
        speaking: threading.Event | None = None,
    ) -> None:
        def on_text(text: str) -> None:
            text = text.strip()
            if text and not stop_event.is_set():
                self.put(text)
                self.terminal.line(f"[mic] {text}")

        def on_activity(active: bool) -> None:
            self.voice_active = active
            self.voice_changed_at = time.monotonic()

        def on_status(message: str) -> None:
            self.terminal.line(f"[mic] {message}")

        try:
            await recognize_microphone(stop_event, on_text, on_status, api_key=api_key, device=device, speaking=speaking, on_activity=on_activity)
        except Exception as exc:
            on_status(f"麦克风识别中断，可继续打字。{exc}")

    def _accept_text(self, text: str, *, final: bool = False) -> None:
        self._line += text
        while "\n" in self._line:
            line, self._line = self._line.split("\n", 1)
            self.put(line)
        if final:
            self.put(self._line)
            self._line = ""
            self.eof = True

    def _read_available(self) -> bytes | None:
        """None means no data yet; b'' means EOF, including a closed pipe."""
        descriptor = self.stream.fileno()
        if os.name == "nt":
            import ctypes
            import msvcrt
            from ctypes import wintypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(descriptor))
            if kernel.GetFileType(handle) == 3:  # FILE_TYPE_PIPE
                available = wintypes.DWORD()
                if not kernel.PeekNamedPipe(handle, None, 0, None,
                                            ctypes.byref(available), None):
                    error = ctypes.get_last_error()
                    if error in (109, 232):  # broken / disconnected pipe
                        return b""
                    raise OSError(error, "Cannot read console input pipe")
                if not available.value:
                    return None
                return os.read(descriptor, min(available.value, 4096))
        else:
            import select

            if not select.select([descriptor], [], [], 0)[0]:
                return None
        return os.read(descriptor, 4096)

    def _edit_key(self, char: str) -> None:
        if char == "\x03":
            self._line = ""
            self.interrupted = True
            return
        if char in ("\x04", "\x1a") and not self._line:
            self.eof = True
        elif char in ("\r", "\n") or (char == "\x04" and self._posix_editor):
            submitted = self._line
            self._line = ""
            self.put(submitted)
            self.terminal.finish_draft(submitted)
        elif char in ("\b", "\x7f") and self._line:
            self._line = self._line[:-1]
            self.terminal.update_draft(self._line)
        elif char >= " " and char != "\x7f":
            self._line += char
            self.terminal.update_draft(self._line)

    def _edit_posix_text(self, text: str) -> None:
        for char in text:
            if char == "\x1b":
                self._escape_prefix = char
            elif self._escape_prefix == "\x1b":
                self._escape_prefix = char if char in "[O" else ""
            elif self._escape_prefix:
                if "@" <= char <= "~":
                    self._escape_prefix = ""
            elif char == "\x15" and self._line:  # Ctrl+U clears the current draft
                self._line = ""
                self.terminal.update_draft("")
            else:
                self._edit_key(char)
            if self.eof or self.interrupted:
                break

    def poll(self) -> None:
        if self.eof or self.interrupted:
            return
        if os.name == "nt" and self.stream.isatty():
            import msvcrt

            while msvcrt.kbhit():
                char = msvcrt.getwch()
                if char in ("\x00", "\xe0"):
                    msvcrt.getwch()  # consume the second half of an arrow/function key
                elif "\ud800" <= char <= "\udbff":
                    self._high_surrogate = char
                else:
                    if "\udc00" <= char <= "\udfff":
                        pair = (self._high_surrogate + char).encode("utf-16-le", "surrogatepass")
                        char = pair.decode("utf-16-le", "replace")
                    self._high_surrogate = ""
                    self._edit_key(char)
                if self.eof or self.interrupted:
                    break
            return
        chunk = self._read_available()
        if chunk is not None:
            text = self._decoder.decode(chunk, final=not chunk)
            # IDE terminals and pseudo consoles can deliver ETX as data, without
            # sending SIGINT to the process. Discard the interrupted draft.
            if "\x03" in text:
                self._edit_key("\x03")
                return
            if self._posix_editor:
                self._edit_posix_text(text)
                if not chunk:
                    self._edit_key("\n")
                    self.eof = True
            else:
                self._accept_text(text, final=not chunk)

    async def run(self, stop_event: threading.Event) -> None:
        original_tty = None
        try:
            if os.name == "posix" and self.stream.isatty() and sys.stdout.isatty():
                import termios
                import tty

                descriptor = self.stream.fileno()
                original_tty = termios.tcgetattr(descriptor)
                tty.setcbreak(descriptor, termios.TCSANOW)
                self._posix_editor = True
            while not stop_event.is_set() and not self.eof:
                try:
                    self.poll()
                except (OSError, ValueError) as exc:
                    self.terminal.line(f"[input] console input unavailable: {exc}", file=sys.stderr)
                    self.eof = True
                if self.interrupted:
                    stop_event.set()
                    break
                await asyncio.sleep(0.05)
        finally:
            if original_tty is not None:
                termios.tcsetattr(descriptor, termios.TCSANOW, original_tty)
                self._posix_editor = False
            self.terminal.finish_draft()
        if self.eof and not stop_event.is_set():
            self.terminal.line("[input] EOF; camera monitoring continues")


class SpeechQueue:
    """Split streamed speech into clauses and expose the player's pending queue."""

    _pause = re.compile(r'[。！？!?\n]+[”’」』]*|\.(?=\s)')

    def __init__(self, output: SpeechOutput | None = None) -> None:
        self.output = output
        self._unfinished = ""

    def pending_count(self) -> int:
        return self.output.pending_count() if self.output is not None else 0

    def read_aloud(self, text: str | None = "", final: bool = False) -> None:
        if self.output is None:
            return
        if text is None:
            self._unfinished = ""
            return
        self._unfinished += text
        start = 0
        for boundary in self._pause.finditer(self._unfinished):
            clause = self._unfinished[start:boundary.end()].strip()
            if any(char.isalnum() for char in clause):
                self.output.say(clause)
            start = boundary.end()
        self._unfinished = self._unfinished[start:]
        if final:
            if any(char.isalnum() for char in self._unfinished):
                self.output.say(self._unfinished.strip())
            self._unfinished = ""


class ModeSelection:
    """Requested and confirmed prompt mode, independent of frontend actions."""

    def __init__(self, mode: str = "guidance") -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        self._mode = mode
        self._revision = 0
        self._loaded_mode: str | None = None
        self._lock = threading.Lock()

    @property
    def mode(self) -> str:
        return self.snapshot()[0]

    def snapshot(self) -> tuple[str, int]:
        with self._lock:
            return self._mode, self._revision

    @property
    def co_photo_active(self) -> bool | None:
        """None until the first local session is ready; ON/OFF records its prompt."""
        with self._lock:
            return None if self._loaded_mode is None else self._loaded_mode == "co-photo"

    def mark_loaded(self, mode: str, revision: int) -> bool:
        with self._lock:
            if (mode, revision) != (self._mode, self._revision):
                return False
            self._loaded_mode = mode
            return True

    def select(self, mode: str) -> bool:
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        with self._lock:
            if mode == self._mode:
                return False
            self._mode = mode
            self._revision += 1
            return True


def alpha_composite_at(
    canvas: np.ndarray, avatar: np.ndarray, left: int, top: int,
    *foreground_masks: np.ndarray,
) -> bool:
    """Composite the avatar and report whether any of it survives clipping and occlusion."""
    import cv2

    if canvas.ndim != 3 or canvas.shape[2] != 3:
        raise ValueError("canvas must be a BGR image")
    if avatar.ndim != 3 or avatar.shape[2] != 4:
        raise ValueError("avatar must be a BGRA image")

    canvas_h, canvas_w = canvas.shape[:2]
    avatar_h, avatar_w = avatar.shape[:2]
    dst_left = max(0, left)
    dst_top = max(0, top)
    dst_right = min(canvas_w, left + avatar_w)
    dst_bottom = min(canvas_h, top + avatar_h)
    if dst_left >= dst_right or dst_top >= dst_bottom:
        return False

    src_left = dst_left - left
    src_top = dst_top - top
    src_right = src_left + (dst_right - dst_left)
    src_bottom = src_top + (dst_bottom - dst_top)
    source = avatar[src_top:src_bottom, src_left:src_right]
    foreground = cv2.cvtColor(source, cv2.COLOR_BGRA2BGR)
    alpha = source[:, :, 3].astype(np.float32) / 255.0
    blended_alpha = _blend_sprite(canvas, foreground, alpha, dst_left, dst_top, foreground_masks)
    return bool(np.any(blended_alpha >= 1 / 255))


def _blend_sprite(canvas, foreground, alpha, left, top, foreground_masks) -> np.ndarray:
    """Blend a clipped projection with the current exposure's foreground masks."""
    import cv2

    height, width = alpha.shape
    rows, cols = slice(top, top + height), slice(left, left + width)
    if foreground_masks:
        regions = (mask[rows, cols] for mask in foreground_masks)
        covered = next(regions)
        for region in regions:
            covered = np.maximum(covered, region)
        # Depth-derived masks can contain float64 samples. OpenCV's blend weights must be float32.
        alpha = alpha * np.subtract(1.0, covered, dtype=np.float32)
    destination = canvas[rows, cols]
    cv2.blendLinear(destination, foreground, 1.0 - alpha, alpha, dst=destination)
    return alpha


class CameraSource:
    """Continuously retain only the newest non-stale webcam frame."""

    def __init__(
        self,
        device_index: int,
        stop_event: threading.Event,
        *,
        device_name: str | None = None,
        max_frame_age: float = 2.5,
        person_occlusion: PersonOcclusion | None = None,
    ) -> None:
        self.device_index = device_index
        self.device_name = device_name
        self.display_label = ""
        self.stop_event = stop_event
        self.max_frame_age = max_frame_age
        self.person_occlusion = person_occlusion
        self._thread = None
        self._ready = threading.Event()
        self._closing = threading.Event()
        self._startup_error: Exception | None = None
        self._frame: np.ndarray | None = None
        self._frame_time = float("-inf")
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._closing.is_set() or self.stop_event.is_set():
                return
            if self._thread is None:
                self._thread = threading.Thread(target=self._capture_loop, name="camera-capture", daemon=True)
                self._thread.start()
        # close() wakes the caller even if the driver is still opening the device.
        while not self._ready.wait(0.1):
            if self.stop_event.is_set():
                return
        if self._startup_error is not None:
            raise self._startup_error

    def _capture_loop(self) -> None:
        capture = None
        try:
            try:
                capture, frame, self.display_label = open_camera(self.device_index, self.device_name)
                if self._closing.is_set() or self.stop_event.is_set():
                    return
                self._publish_frame(frame)
            except Exception as exc:
                self._startup_error = exc
                return
            finally:
                self._ready.set()
            while not self.stop_event.is_set() and not self._closing.is_set():
                ok, frame = capture.read()
                if self._closing.is_set() or self.stop_event.is_set():
                    break
                if ok and frame is not None:
                    self._publish_frame(frame)
                else:
                    self._closing.wait(0.05)
        finally:
            # Keep the backend on one thread: DirectShow/MSMF may block or
            # crash if another thread releases the handle during a read.
            if capture is not None:
                capture.release()

    def _publish_frame(self, frame: np.ndarray) -> None:
        # Readers share a stable snapshot even if the camera reuses its buffer.
        snapshot = frame.copy()
        snapshot.setflags(write=False)
        with self._lock:
            if self.person_occlusion is not None:
                self.person_occlusion.submit(snapshot)
            self._frame = snapshot
            self._frame_time = time.monotonic()

    def latest_frame(self) -> np.ndarray | None:
        """Return the newest read-only camera snapshot while it is fresh."""
        with self._lock:
            if (
                self._frame is None
                or time.monotonic() - self._frame_time > self.max_frame_age
            ):
                return None
            return self._frame

    def close(self) -> None:
        self._closing.set()
        self._ready.set()
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout=0.5)


@dataclass
class PhotoCapture:
    camera: CameraSource | None
    directory: Path
    character_canvas: "CanvasSource | None" = None

    def save(self) -> Path:
        """Save the camera and any visible character at the instant of capture."""
        frame = self.camera.latest_frame() if self.camera is not None else None
        if frame is None or not frame.size:
            raise RuntimeError("当前没有可用的摄像头画面")

        import cv2

        try:
            if self.character_canvas is not None:
                frame = self.character_canvas.render_capture_frame(frame)
            ok, png = cv2.imencode(".png", frame)
        except cv2.error as exc:
            raise RuntimeError("照片渲染或 PNG 编码失败") from exc
        if not ok:
            raise RuntimeError("摄像头画面 PNG 编码失败")

        self.directory.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now().strftime("photo-%Y%m%d-%H%M%S-%f-")
        output = tempfile.NamedTemporaryFile(
            dir=self.directory, prefix=prefix, suffix=".tmp", delete=False,
        )
        pending = Path(output.name)
        try:
            with output:
                output.write(png)
            return pending.replace(pending.with_suffix(".png"))
        finally:
            pending.unlink(missing_ok=True)


@dataclass(frozen=True)
class _ProjectedSprite:
    source: np.ndarray
    geometry: tuple
    left: int
    top: int
    color: np.ndarray
    alpha: np.ndarray


@dataclass(frozen=True)
class _DisplayedPlacement:
    placement: Placement
    pose: AvatarPose
    ground_xy: tuple[float, float]  # Standing point beside the support when seated.
    lift: float = 0.0


@dataclass
class _Travel:
    origin: _DisplayedPlacement
    started_at: float
    scene_pose: bool
    path: HopMotion | None = None

    def sample(self, destination, ground_xy, aspect, timestamp, tuning):
        # Ordinary teleports acquire their projected destination height from the camera.
        if self.path is None:
            start = self.origin.placement
            height = start.standing_height_ratio
            if self.scene_pose:
                dx = (self.origin.ground_xy[0] - ground_xy[0]) * aspect
                dy = self.origin.ground_xy[1] - ground_xy[1]
                if math.hypot(dx, dy) <= tuning.min_travel:
                    # Already at the support. A different PNG anchor or apparent
                    # height alone should not make the standing pose slide first.
                    height = destination.standing_height_ratio
            self.path = HopMotion.between(
                self.origin.ground_xy, ground_xy, height, destination.standing_height_ratio,
                aspect=aspect, started_at=self.started_at, tuning=tuning,
            )
        return self.path.sample(timestamp)

    def in_flight(self, destination, motion):
        origin = self.origin
        p = motion.progress
        placement = replace(destination, x=motion.x, y=motion.y, standing_height_ratio=motion.height_ratio,
                            scale=origin.placement.scale + (destination.scale - origin.placement.scale) * p,
                            source="移动中")
        return _DisplayedPlacement(placement, origin.pose, (motion.x, motion.y),
                                   motion.lift + origin.lift * (1 - p))


class CanvasSource:
    """Compose the selected character sprite with the camera view."""

    WINDOW_TITLE = "Photo assistant - press Q to stop"

    def __init__(
        self,
        sprite_catalog: Path,
        width: int,
        height: int,
        jpeg_quality: int,
        stop_event: threading.Event,
        *,
        preview: bool,
        person_occlusion: PersonOcclusion | None = None,
        scene_layers: dict[str, np.ndarray | LiveMaskSource] | None = None,
        infer_obstacle: bool = False,
        project_scene: bool = False,
        hop_tuning: HopTuning = DEFAULT_HOP_TUNING,
    ) -> None:
        self.sprite_catalog = Path(sprite_catalog)
        self.avatar_frames: AvatarFrames | None = None
        self.width = width
        self.height = height
        self.jpeg_quality = jpeg_quality
        self.stop_event = stop_event
        self.preview = preview
        self.hop_tuning = hop_tuning
        if person_occlusion is not None:
            if scene_layers is not None:
                raise ValueError("supply person_occlusion or an ordered scene_layers mapping")
            scene_layers = {"person": person_occlusion}
        self.scene_layers = SceneLayers(scene_layers or {}, infer_obstacle=infer_obstacle)
        self.controller: AvatarController | None = None
        self._thread = None
        self.error: Exception | None = None
        self._preview_camera: CameraSource | None = None
        self._show_character = True
        self._placement_lock = threading.Lock()
        self._projected_sprite: _ProjectedSprite | None = None
        self._displayed: _DisplayedPlacement | None = None
        self._travel: _Travel | None = None
        self._entrance_pending = False
        self._shoulder_cover = None
        self._entry_move: Command | None = None
        self._entry_move_lock = threading.RLock()
        self._fixed: Placement | None = None
        self._seat = None
        self._brace: WallBrace | None = None
        self._projection_anchor: Placement | None = None
        self._body_horizon: float | None = None
        self._project_scene = project_scene
        self._manual_layer = False
        self._revision = 0
        # A newer input or view supersedes an in-flight placement request.
        self._input_revision = 0

    @property
    def entrance_pending(self) -> bool:
        with self._placement_lock:
            return self._entrance_pending

    def entrance_state(self, camera: CameraSource | None) -> AvatarState:
        catalog = self.avatar_frames.catalog
        pose = catalog.standing_pose if camera is not None else catalog.entry_pose
        return AvatarState(0.5, 0.95, 1.0, 0.0, pose=pose)

    def _controller_for(self, state: AvatarState, *, follow_ground: bool = True,
                        arrival_at: float | None = None) -> AvatarController:
        return AvatarController(state, scene_layer_count=len(self.scene_layers.names),
                                pose_catalog=self.avatar_frames.catalog, follow_person_ground=follow_ground,
                                arrival_at=arrival_at)

    def configure_view(self, camera: CameraSource | None, *, show_character: bool,
                       entrance: AvatarState | None = None) -> None:
        """Begin the confirmed session's entrance before making its character visible."""
        if entrance is not None:
            self.avatar_frames.frame(entrance.pose)
        with self._entry_move_lock, self._placement_lock:
            self._revision += 1
            self._input_revision += 1
            self._preview_camera = camera
            self._show_character = show_character
            if entrance is not None or not show_character:
                self._displayed = self._travel = None
                self._entry_move = None
                self._shoulder_cover = None
            if entrance is not None:
                self._seat = None
                self._brace = None
                self._projection_anchor = self._body_horizon = None
                self._manual_layer = False
                self._fixed = None
                self._entrance_pending = camera is not None and "person" in self.scene_layers.names
                self.controller = self._controller_for(
                    entrance, arrival_at=None if self._entrance_pending else time.monotonic()
                )
            elif not show_character:
                self._seat = None
                self._brace = None
                self._projection_anchor = self._body_horizon = None
                self._manual_layer = False
                self._entrance_pending = False
                self._fixed = None
        if self.scene_layers.live is not None:
            self.scene_layers.live.set_enabled(camera is not None and show_character)

    def render_preview_frame(self) -> np.ndarray:
        camera = self._preview_camera
        frame = camera.latest_frame() if camera is not None else None
        return self.render_frame(camera_frame=frame, include_character=self._show_character, presenting=True)

    def render_capture_frame(self, frame: np.ndarray) -> np.ndarray:
        return self.render_frame(camera_frame=frame, capture=True)

    def start(self) -> None:
        self.avatar_frames = AvatarFrames(self.sprite_catalog)
        initial = AvatarState(0.5, 0.95, 1.0, 0.0, pose=self.avatar_frames.catalog.default_pose)
        self.avatar_frames.frame(initial.pose)
        self.controller = self._controller_for(initial)
        if self.preview:
            self._thread = threading.Thread(target=self._preview_loop, name="canvas-preview", daemon=True)
            self._thread.start()

    def _apply_pose_variant(self, command: Command, pose: AvatarPose) -> AvatarState | None:
        """Keep the placement for a facial variant or a hand gesture on the same seat."""
        with self._placement_lock:
            if not self._show_character or self.controller is None:
                return None
            state = self.controller.state_at()
            hand = pose.hand if self._seat is not None else state.pose.hand
            if pose == state.pose or replace(state.pose, face=pose.face, hand=hand) != pose:
                return None
            catalog = self.avatar_frames.catalog
            target = catalog.entry(pose)
            if self._seat is not None or self._brace is not None:
                current = catalog.entry(state.pose)
                contact = "seat_contact_px" if self._seat is not None else "wall_contact_px"
                if (current.anchor_px != target.anchor_px or current.standing_height_px != target.standing_height_px
                        or getattr(current, contact) != getattr(target, contact)):
                    return None
            state = self.controller.apply_command(command)
            if self._brace is not None:
                self._brace = replace(self._brace, pose=pose)
            self._revision += 1
            self._input_revision += 1
            return state

    def _move_to_placement(self, x: float, y: float, scale: float) -> AvatarState:
        """Commit a projected shoe anchor, which can be offscreen for a close-up pose."""
        now = time.monotonic()
        self.controller.update_side_placement(x, y, scale, arrival_at=now)
        self._start_preview_hop(now, scene_pose=True)
        return self.controller.state_at(now)

    def _start_preview_hop(self, now: float, *, scene_pose: bool) -> None:
        self._travel = _Travel(self._displayed, now, scene_pose) if self._displayed is not None else None

    def apply_command(self, command: Command) -> AvatarState | None:
        if self.controller is None:
            raise RuntimeError("canvas has not been started")
        if ((self._entrance_pending or self._entry_move is not None)
                and command.kind in ("teleport", "sit", "brace", "follow", "peek")):
            with self._entry_move_lock:
                with self._placement_lock:
                    camera, controller = self._preview_camera, self.controller
                    self._entry_move = None  # A newer destination supersedes a queued one.
                    seed = self._entrance_pending
                if seed:
                    # Seed the hop with the ordinary calibrated entry placement.
                    frame = camera.latest_frame() if camera is not None else None
                    if frame is not None:
                        self.compose_view(camera_frame=frame)
                    with self._placement_lock:
                        if controller is not self.controller or not self._show_character:
                            return None
                        if self._entrance_pending:
                            self._entry_move = command
                            return controller.state_at()
                return self._apply_command(command, capture_person=not seed)
        return self._apply_command(command)

    def _apply_command(self, command: Command, *, capture_person=True) -> AvatarState | None:
        if command.kind in ("peek", "sit", "brace"):
            return self._scene_pose_once(command, capture_person=capture_person)
        if command.kind == "stand":
            command = Command("tachie", vars(self.avatar_frames.catalog.standing_pose))
        if command.kind == "follow":
            if command.params:
                raise ValueError("跟到身边使用无参数的 <follow>")
            return self._follow_once(capture_person=capture_person)
        if command.kind == "tachie":
            # Decode before committing the switch, so a damaged PNG cannot replace a working pose.
            try:
                pose = AvatarPose.from_tags(command.params)
                self.avatar_frames.frame(pose)
            except OSError as exc:
                raise ValueError(f"无法读取立绘：{exc}") from exc
            with self._placement_lock:
                if self._entrance_pending:
                    # Preserve an explicit pose selected before the first person measurement.
                    self._input_revision += 1
                    self._revision += 1
                    return self.controller.apply_command(command)
            variant = self._apply_pose_variant(command, pose)
            if variant is not None:
                return variant
            if (self._show_character and (self._project_scene or self._brace is not None)
                    and self.avatar_frames.catalog.entry(pose).wall_contact_px is not None):
                target = {}
                with self._placement_lock:
                    if self._brace is not None:
                        if self._brace.pose == pose:
                            return self.controller.state_at()
                        if self._brace.floor_target is not None:
                            wall_x, foot_y = self._brace.floor_target
                            # A pose tag can follow brace in the same model reply.
                            # Keep the avatar on the floor side of the selected wall.
                            entry = self.avatar_frames.catalog.entry(pose)
                            reaches_left = entry.wall_contact_px[0] < entry.anchor_px[0]
                            if reaches_left != (wall_x < self._brace.placement.x):
                                return self.controller.state_at()
                            target = {"wall_x": wall_x, "foot_y": foot_y}
                        else:
                            x, y = self._brace.contact_xy
                            target = {"x": x, "y": y}
                return self._scene_pose_once(Command("brace", target), requested_pose=pose)
            if (pose.legs == "坐着" and self._show_character and (self._project_scene or self._seat is not None)
                    and getattr(self.avatar_frames.catalog.entry(pose), "seat_contact_px", None) is not None):
                # A seated artwork change should target the same supporting edge.
                target = {}
                with self._placement_lock:
                    state = self.controller.state_at()
                    if self._seat is not None:
                        if state.pose == pose:
                            return state
                        x, y = self._seat.support_xy
                        target = {"x": x, "y": y}
                return self._scene_pose_once(Command("sit", target), requested_pose=pose)
        with self._placement_lock:
            now = time.monotonic()
            target = self.controller.apply_command(command, now=now)
            if target is None:
                return None
            self._revision += 1
            self._input_revision += 1
            if command.kind == "layer":
                self._manual_layer = True
            if self._brace is not None and (command.kind in ("tachie", "teleport")
                                            or (command.kind == "rotate" and command.params["value"] != 0)):
                self._brace = None
                if command.kind != "tachie":
                    standing = self.avatar_frames.catalog.standing_pose
                    target = self.controller.apply_command(Command("tachie", vars(standing)))
                if self._fixed is not None:
                    self._fixed = replace(self._fixed, source="指定构图")
            if command.kind == "tachie" and self._seat is not None and target.pose.legs != "坐着":
                x, y = self._seat.floor_xy
                self._fixed = self._seat = None
                target = self._move_to_placement(x, y, target.scale)
            if command.kind == "teleport":
                self._start_preview_hop(now, scene_pose=False)
                if self._seat is not None:
                    self._seat = None
                    standing = self.avatar_frames.catalog.standing_pose
                    target = self.controller.apply_command(Command("tachie", vars(standing)))
                if self._manual_layer and self._project_scene and not self._entrance_pending:
                    self._manual_layer = False
                    target = self.controller.apply_command(Command("layer", {"index": 0}))
                self._entrance_pending = False
                self._fixed = None
            return target

    def _scene_pose_once(self, command, requested_pose=None, *, capture_person=True):
        """Commit the artwork and its destination together before starting the preview hop."""
        with self._placement_lock:
            camera = self._preview_camera
            if not self._show_character:
                return None
            self._input_revision += 1
            request = self._input_revision
            state = self.controller.state_at()
            anchor = self._projection_anchor or self._fixed
            current = self._fixed
            existing_contact = self._seat if command.kind == "sit" else self._brace
            current_peek = (self._fixed if self._fixed and self._fixed.source == "肩后探身"
                            and not self._manual_layer and self._seat is None and state.rotation == 0 else None)
            horizon = self._body_horizon
        frame = camera.latest_frame() if camera is not None else None
        shape = frame.shape[:2] if frame is not None else (self.height, self.width)
        catalog = self.avatar_frames.catalog
        seat = None
        brace = None
        support_frame = scene = person = None
        if command.kind in ("sit", "brace"):
            # Seats and legacy palm hints search the image. Wall/floor placement
            # and an unpositioned brace pose use the calibrated sprite directly.
            search_support = command.kind == "sit" or "x" in command.params
            if search_support and frame is not None and (requested_pose is None or existing_contact is None):
                support_frame, scene, person = self.scene_layers.support_view(
                    frame, command.params.get("x"), command.params.get("y"))
            horizon = .4 if horizon is None else horizon
            if anchor is None:
                anchor = Placement(state.x, state.y, state.scale, .72 * state.scale)
            if current is None:
                ratio = projected_height(anchor.y, anchor.standing_height_ratio, state.y, horizon)
                current = Placement(state.x, state.y, state.scale, ratio * state.scale / anchor.scale)
        if command.kind == "sit":
            pose = requested_pose or next((p for p, e in catalog.entries.items() if e.seat_contact_px), None)
            if pose is None:
                raise ValueError("当前立绘库没有带支撑点的坐姿")
            self.avatar_frames.frame(pose)
            seat = place_seat(shape, catalog.entry(pose), current, reference=anchor, horizon=horizon,
                              target_x=command.params.get("x"), target_y=command.params.get("y"),
                              frame=support_frame, scene=scene, person=person, distance=command.params.get("distance"))
            fixed = seat.placement
        elif command.kind == "brace":
            entries = ((p, e) for p, e in catalog.entries.items()
                       if e.wall_contact_px is not None and (requested_pose is None or p == requested_pose))
            floor_target = ((command.params["wall_x"], command.params["foot_y"])
                            if "wall_x" in command.params else None)
            brace = place_brace(shape, entries, current, reference=anchor, horizon=horizon, floor_target=floor_target,
                                target_x=command.params.get("x"),
                                target_y=command.params.get("y"), side=command.params.get("side"),
                                frame=support_frame, scene=scene, person=person)
            fixed, pose = brace.placement, brace.pose
            self.avatar_frames.frame(pose)
        else:
            if frame is None:
                return None
            frame, masks, person, scene = self.scene_layers.resolve(frame, 0, capture=capture_person)
            if masks is None:
                return None
            pose = state.pose if state.pose.torso == "半身歪斜向右" and state.pose.legs == "站着" else catalog.entry_pose
            if horizon is None:
                horizon = scene.ground.horizon_y if scene is not None and scene.ground is not None else .4
            fixed = peek_placement(frame, person, masks, scene, self.avatar_frames.frame(pose), catalog.entry(pose),
                                   anchor, horizon, current_peek if pose == state.pose else None)
            if fixed is None:
                return None
        with self._placement_lock:
            if request != self._input_revision:
                return None
            if fixed is current_peek:
                return self.controller.state_at()
            self._revision += 1
            self._fixed, self._seat = fixed, seat
            self._brace = brace
            self._entrance_pending = False
            self._manual_layer = False
            if anchor is not None and self._projection_anchor is None:
                self._projection_anchor = anchor
            self.controller.apply_command(Command("layer", {"index": 0}))
            self.controller.apply_command(Command("rotate", {"mode": "to", "value": 0., "ms": 0}))
            self.controller.apply_command(Command("tachie", vars(pose)))
            return self._move_to_placement(fixed.x, fixed.y, fixed.scale)

    def render_frame(
        self, now: float | None = None, *, camera_frame: np.ndarray | None = None,
        include_character: bool = True, capture: bool = False, presenting: bool = False,
    ) -> np.ndarray:
        frame, _ = self._compose_frame(now, camera_frame=camera_frame, include_character=include_character,
                                       capture=capture, presenting=presenting)
        return frame

    @staticmethod
    def _framing(reference):
        if reference is None:
            return ""
        if not reference.estimated:
            return "全身"
        visible = (1 - reference.foot_y + reference.height) / reference.height
        return "头肩近景" if visible < 0.46 else "下半身出框"

    @staticmethod
    def _standing_height(entry, face, reference, height, y):
        cheeks = entry.face_box_px
        matched = (matched_standing_height_px(face.width, cheeks[2] - cheeks[0], entry.standing_height_px)
                   if face is not None and cheeks is not None else None)
        return standing_height_px(reference, height, y, fallback_height=height * .72, matched_height_px=matched)

    def _beside(self, frame, masks, person, state, *, scene=None):
        height, width = frame.shape[:2]
        silhouettes = PersonSilhouettes.from_mask(person)
        face = measure_face(frame, person, silhouettes=silhouettes)
        reference = person_reference(person, face.center_x / width if face else state.x,
                                     face.center_y / height if face else state.y, silhouettes=silhouettes)
        catalog = self.avatar_frames.catalog
        framing = self._framing(reference)
        pose = catalog.standing_pose
        entry = catalog.entry(pose)
        if reference is None and face is None:
            return None
        opening = side_placement(person, self.avatar_frames.frame(pose), entry.anchor_px, entry.standing_height_px,
                                 foreground_masks=masks, face_box_px=entry.face_box_px, head=face,
                                 preferred_x=state.x, subject_reference=reference,
                                 scene=scene, silhouettes=silhouettes)
        if opening is not None:
            x, y, scale = opening.x, opening.y, opening.scale
            if face is None or entry.face_box_px is None:
                reference = person_reference(person, x, y, silhouettes=silhouettes)
                framing = self._framing(reference)
            size = scale * self._standing_height(entry, face, reference, height, y)
        elif framing != "全身" and face is not None and entry.face_box_px:
            # A front layer or upright pose may offer no occluded flank. Put its
            # face beside the subject while preserving the selected layer and pose.
            left, top, right, bottom = entry.face_box_px
            size = matched_standing_height_px(face.width, right - left, entry.standing_height_px,
                                              cheek_ratio=PORTRAIT_CHEEK_RATIO)
            zoom = size / entry.standing_height_px
            sx = face.center_x
            offset = face.width * 1.25
            choices = [v for v in (sx - offset, sx + offset) if .5 * face.width <= v <= width - .5 * face.width]
            if not choices:
                return None
            target_x = min(choices, key=lambda v: abs(v - width * state.x))
            x = (target_x - ((left + right) / 2 - entry.anchor_px[0]) * zoom) / width
            y = (face.center_y + PORTRAIT_FACE_DROP * face.width
                 - ((top + bottom) / 2 - entry.anchor_px[1]) * zoom) / height
            if not (-2 <= x <= 3 and -2 <= y <= 3):
                return None
            scale = size / self._standing_height(entry, face, reference, height, y)
        else:
            return None
        return Placement(x, y, scale, size / height, framing, "按指令跟随"), pose, face

    def _follow_once(self, *, capture_person=True):
        """Sample the current scene once. A missing subject leaves no pending request."""
        with self._placement_lock:
            camera = self._preview_camera
            state = self.controller.state_at()
            slot = 0 if self._project_scene else state.layer_index
            if camera is None or not self._show_character:
                return None
            self._input_revision += 1
            request = self._input_revision
            leaving_pose = self._seat is not None or self._brace is not None or (
                self._fixed is not None and self._fixed.source == "肩后探身")
        frame = camera.latest_frame()
        if frame is None:
            return None
        frame, masks, person, scene = self.scene_layers.resolve(frame, slot, capture=capture_person)
        if masks is None or person is None:
            return None
        if scene is not None and slot == 0:
            masks = (*masks, *(obj.mask for obj in scene.objects))
        height, width = frame.shape[:2]
        # Reuse this exposure if a preview pose changes during inference.
        while True:
            solved = self._beside(frame, masks, person, state, scene=scene)
            with self._placement_lock:
                if request != self._input_revision:
                    return None
                current = self.controller.state_at()
                if (current.x, current.y, current.pose) != (state.x, state.y, state.pose):
                    state = current
                    continue
                if solved is None:
                    return None
                placement, pose, face = solved
                entry = self.avatar_frames.catalog.entry(pose)
                fixed = self._fixed
                if (not leaving_pose and fixed is not None and state.pose == pose
                        and fixed.already_beside(placement, entry, face, width, height)):
                    if self._project_scene and self._manual_layer:
                        self._manual_layer = False
                        self._revision += 1
                        return self.controller.apply_command(Command("layer", {"index": 0}))
                    return current
                self._revision += 1
                self._entrance_pending = False
                self._seat = None
                self._brace = None
                self._fixed = placement
                self._projection_anchor = placement
                if scene is not None and scene.ground is not None:
                    self._body_horizon = scene.ground.horizon_y
                if self._project_scene:
                    self._manual_layer = False
                    self.controller.apply_command(Command("layer", {"index": 0}))
                if pose != state.pose:
                    self.controller.apply_command(Command("tachie", vars(pose)))
                return self._move_to_placement(placement.x, placement.y, placement.scale)

    def _compose_frame(self, now=None, **options) -> tuple[np.ndarray, dict | None]:
        image, placement, raw = self.compose_view(now, **options)
        return (image.copy() if image is raw else image), placement

    def compose_view(
        self, now: float | None = None, *, camera_frame: np.ndarray | None = None,
        include_character: bool = True, capture: bool = False, presenting: bool = False,
    ) -> tuple[np.ndarray, dict | None, np.ndarray | None]:
        """Return the view, its placement, and the matching camera exposure before compositing."""
        if camera_frame is None:
            canvas = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
        if not include_character:
            return (canvas if camera_frame is None else camera_frame), None, camera_frame
        if self.controller is None or self.avatar_frames is None:
            raise RuntimeError("canvas has not been started")
        if self._entry_move is not None and not self._entrance_pending:
            # The first measurable frame displayed the entrance. On the next
            # frame take the retained instruction from that same hop origin.
            with self._entry_move_lock:
                with self._placement_lock:
                    queued = self._entry_move
                    self._entry_move = None
                if queued is not None:
                    try:
                        self._apply_command(queued, capture_person=False)
                    except (OSError, ValueError, RuntimeError) as exc:
                        warnings.warn(f"入场后未能执行 {queued.kind}：{exc}", RuntimeWarning)
        # Preserve the shutter's original pose and layer while segmentation runs.
        with self._placement_lock:
            entering = self._entrance_pending
            timestamp = time.monotonic() if now is None else now
            controller, fixed = self.controller, self._fixed
            revision = self._revision
            anchor, manual_layer = self._projection_anchor, self._manual_layer
            seat = self._seat
            brace = self._brace
            body_horizon = self._body_horizon
            composing = self._preview_camera is not None and self._show_character
            state, follow_ground, arrival = controller.render_state(timestamp)
            travel = self._travel
            motion = None
            if travel is not None and fixed is not None:
                h, w = camera_frame.shape[:2] if camera_frame is not None else (self.height, self.width)
                ground_xy = seat.floor_xy if seat is not None else (fixed.x, fixed.y)
                motion = travel.sample(fixed, ground_xy, w / h, timestamp, self.hop_tuning)
            approaching = motion is not None and not motion.finished
            seat_for_masks = None if manual_layer or (presenting and approaching) else seat
        masks, person = (), None
        scene = None
        background = None
        entry_solution = None
        pending_view = {"entry_pending": True, "pose_settled": False} if entering else None
        if camera_frame is not None:
            latest_frame = camera_frame
            camera_frame, masks, person, scene = self.scene_layers.resolve(
                camera_frame, 0 if entering else state.layer_index, capture=capture, seat=seat_for_masks)
            if presenting and latest_frame.shape != camera_frame.shape:
                return latest_frame.copy(), None, latest_frame
            # A hand can move across the sprite between exposures, even with a stationary camera.
            # Use the live preview directly only if there is no foreground mask to align.
            background = latest_frame if presenting and not masks else camera_frame
            canvas = background.copy()
            if masks is None:
                return canvas, pending_view, background
            if entering and person is not None:
                entry = self.avatar_frames.catalog.entry(state.pose)
                entry_solution = standing_entry(
                    camera_frame, person, masks, scene, self.avatar_frames.frame(state.pose),
                    entry)
        elif composing:
            return canvas, pending_view, None
        height, width = canvas.shape[:2]
        catalog = self.avatar_frames.catalog
        with self._placement_lock:
            current = revision == self._revision and controller is self.controller
            if entering:
                if not current:
                    return canvas, pending_view, background
                if self._entrance_pending:
                    if entry_solution is None:
                        return canvas, pending_view, background
                    self._entrance_pending = False
                    self._fixed = self._projection_anchor = entry_solution
                    controller.update_side_placement(entry_solution.x, entry_solution.y, entry_solution.scale,
                                                     arrival_at=time.monotonic() if now is None else timestamp)
                state, follow_ground, arrival = controller.render_state(timestamp)
                state = replace(state, layer_index=0)
                manual_layer = False
            if current:
                fixed = self._fixed
            if scene is not None and body_horizon is None:
                body_horizon = scene.ground.horizon_y if scene.ground is not None else .4
                if current:
                    self._body_horizon = body_horizon
                    self._project_scene = True
            if fixed is None:
                entry = catalog.entry(state.pose)
                silhouettes = PersonSilhouettes.from_mask(person)
                face = measure_face(camera_frame, person, silhouettes=silhouettes)
                reference = person_reference(person, state.x, state.y, silhouettes=silhouettes)
                y = reference.foot_y if follow_ground and reference else state.y
                # A portrait may provide a reliable body size from the face but
                # no visible feet. Project that measurement from a stable point.
                face_reference = (composing and not follow_ground and face is not None and entry.face_box_px
                                  and (reference is None or reference.estimated))
                if scene is not None or anchor is not None or face_reference:
                    if anchor is None:
                        ax, ay, ah = camera_reference()
                        if reference is not None:
                            ay = reference.foot_y
                        if reference is not None or face_reference:
                            if face is not None:
                                ax = face.center_x / width
                            ah = self._standing_height(entry, face, reference, height, ay) / height
                        anchor = Placement(ax, ay, 1.0, ah)
                        if current and composing:
                            self._projection_anchor = anchor
                    horizon = body_horizon if body_horizon is not None else 0.4
                    size = (height * projected_height(anchor.y, anchor.standing_height_ratio, y, horizon)
                            * state.scale / anchor.scale)
                else:
                    size = self._standing_height(entry, face, reference, height, y) * state.scale
                framing = self._framing(reference)
                fixed = Placement(state.x, y, state.scale, size / height,
                                  framing, "指定构图" if framing or scene is not None else "")
                if current and composing:
                    self._fixed = fixed
                    controller.update_side_placement(fixed.x, fixed.y, fixed.scale)
                elif follow_ground and reference is not None:
                    controller.observe_ground(y, time.monotonic())
            ground_xy = seat.floor_xy if seat is not None else (fixed.x, fixed.y)
            if travel is not None and motion is None:
                motion = travel.sample(fixed, ground_xy, width / height, timestamp, self.hop_tuning)
            moving = motion is not None and not motion.finished
            displayed = (travel.in_flight(fixed, motion) if moving
                         else _DisplayedPlacement(fixed, state.pose, ground_xy))
            if current and (presenting or not self.preview or self._displayed is None):
                self._displayed = displayed
        # Photo and model requests continue to use the clear committed destination.
        # Only the preview uses the traveling artwork and intermediate occluders.
        preview_motion = presenting and moving
        if preview_motion:
            fixed = displayed.placement
            seat = brace = None
        direction = travel.path.direction if preview_motion else 0
        artwork_pose = displayed.pose if preview_motion else state.pose
        hop = self.avatar_frames.hop_frame("right" if direction > 0 else "left") if direction else None
        if hop is None:
            if preview_motion and travel.path.start_xy != travel.path.end_xy:
                previous = catalog.entry(artwork_pose)
                if previous.seat_contact_px is not None or previous.wall_contact_px is not None:
                    artwork_pose = catalog.standing_pose
            entry, artwork = catalog.entry(artwork_pose), self.avatar_frames.frame(artwork_pose)
        else:
            entry, artwork = hop
        size = fixed.standing_height_ratio * height
        if scene is not None and seat is not None and state.layer_index == 0 and not manual_layer:
            furniture, foreground_person = scene.projected_foreground(fixed.x, fixed.y, seat=seat)
            masks = (*(mask for mask in masks if mask is not person), furniture, foreground_person)
        elif scene is not None:
            person_cover = scene.foreground_person
            if state.layer_index == 0:
                cover = scene.object_cover
                if not manual_layer:
                    depth_order_person = preview_motion or brace is not None or fixed.source == "指定构图"
                    cover, person_cover = scene.projected_foreground(
                        fixed.x, fixed.y if fixed.occlusion_y is None or preview_motion else fixed.occlusion_y,
                        depth_order_person=depth_order_person)
                if scene.objects:
                    masks = (*masks, cover)
                    if fixed.occlusion_y is not None and not preview_motion:
                        room = scene.calibration.background if scene.fixed_camera else scene
                        cached = self._shoulder_cover
                        if cached is None or cached[0] is not room or cached[1] != fixed:
                            room_frame = scene.calibration.frame if scene.fixed_camera else camera_frame
                            cached = room, fixed, shoulder_furniture_cover(room_frame, room, fixed.x, fixed.occlusion_y)
                            self._shoulder_cover = cached
                        if cached[2] is not None:
                            masks = (*masks, cached[2])
            masks = tuple(person_cover if mask is person else mask for mask in masks)
        draw_y = fixed.y - displayed.lift if preview_motion else fixed.y
        self._draw_sprite(canvas, artwork, entry.anchor_px, fixed.x, draw_y,
                          size / entry.standing_height_px, state.rotation, masks,
                          arrival=arrival if presenting and travel is None else 1.0)
        placement = {"x": fixed.x, "y": fixed.y, "scale": fixed.scale}
        if seat is not None:
            placement["seat_contact_xy"] = seat.support_xy
            host = seat.host_at(scene) if scene is not None else None
            if host is not None:
                placement["seat_host"] = host.label
        if brace is not None:
            placement["wall_contact_xy"] = brace.contact_xy
        if scene is not None:
            placement.update(scene_objects=scene.descriptions, standing_height_ratio=round(fixed.standing_height_ratio, 4))
        if fixed.source:
            placement["placement_source"] = fixed.source
        if fixed.framing:
            placement["person_framing"] = fixed.framing
        if composing:
            with self._placement_lock:
                settled = (revision == self._revision and controller is self.controller
                           and (not moving if travel is not None else arrival >= 1)
                           and controller.rotation_at_target(state.rotation))
            current_art = artwork_pose.command() if hop is None else ("向右小跳" if direction > 0 else "向左小跳")
            placement.update(current_tachie=current_art, pose_settled=settled,
                             rotation=state.rotation, layer_index=state.layer_index)
        return canvas, placement, background

    def _draw_sprite(self, canvas, source, anchor, x, y, scale, rotation, masks, *, arrival=1.0) -> None:
        """Map the sprite's ground point to the camera and warp only its visible area."""
        import cv2

        height, width = canvas.shape[:2]
        foot_x, foot_y = round(x * width), round(y * height)
        geometry = (width, height, foot_x, foot_y, scale, rotation, anchor)
        cached = self._projected_sprite
        if arrival >= 1.0 and cached is not None and cached.source is source and cached.geometry == geometry:
            _blend_sprite(canvas, cached.color, cached.alpha, cached.left, cached.top, masks)
            return
        sprite_h, sprite_w = source.shape[:2]
        ax, ay = anchor
        matrix = cv2.getRotationMatrix2D((ax, ay), -rotation, scale)
        matrix[:, 2] += (foot_x - ax, foot_y - ay)
        corners = np.array([(0, 0), (sprite_w, 0), (0, sprite_h), (sprite_w, sprite_h)])
        projected = corners @ matrix[:, :2].T + matrix[:, 2]
        left = max(0, math.floor(projected[:, 0].min()))
        right = min(width, math.ceil(projected[:, 0].max()))
        top = max(0, math.floor(projected[:, 1].min()))
        bottom = min(height, math.ceil(projected[:, 1].max()))
        if right <= left or bottom <= top:
            return
        matrix[:, 2] -= (left, top)
        sprite = cv2.warpAffine(source, matrix, (right - left, bottom - top))
        if arrival < 1.0:
            sprite = apply_teleport_effect(sprite, arrival)
        color = cv2.cvtColor(sprite, cv2.COLOR_BGRA2BGR)
        alpha = sprite[:, :, 3].astype(np.float32) / 255.0
        # Each reader keeps its own reference even if another view replaces the cache.
        if arrival >= 1.0:
            self._projected_sprite = _ProjectedSprite(source, geometry, left, top, color, alpha)
        _blend_sprite(canvas, color, alpha, left, top, masks)

    def latest_jpeg(
        self, camera_frame: np.ndarray | None = None, *, include_character: bool = True
    ) -> bytes:
        jpeg, _ = self.jpeg_with_placement(camera_frame, include_character=include_character)
        return jpeg

    def jpeg_with_placement(
        self, camera_frame: np.ndarray | None = None, *, include_character: bool = True,
    ) -> tuple[bytes, dict | None]:
        frame, placement = self.frame_with_placement(camera_frame, include_character=include_character)
        return self.encode_jpeg(frame), placement

    def frame_with_placement(
        self, camera_frame: np.ndarray | None = None, *, include_character: bool = True,
    ) -> tuple[np.ndarray, dict | None]:
        """Return the model image and matching placement. Treat the image as read-only."""
        image, placement, _ = self.compose_view(camera_frame=camera_frame, include_character=include_character)
        return image, placement

    def encode_jpeg(self, frame: np.ndarray) -> bytes:
        import cv2

        ok, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        )
        if not ok:
            raise RuntimeError("failed to JPEG-encode canvas")
        return encoded.tobytes()

    def _preview_loop(self) -> None:
        import cv2

        try:
            while not self.stop_event.is_set():
                cv2.imshow(self.WINDOW_TITLE, self.render_preview_frame())
                if cv2.waitKey(16) & 0xFF in (3, ord("q"), ord("Q")):
                    self.stop_event.set()
                    break
        except Exception as exc:
            self.error = exc
            self.stop_event.set()
        finally:
            cv2.destroyAllWindows()

    def close(self) -> None:
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                # A native display or render call still owns these resources.
                return
            self._thread = None
        if self.avatar_frames is not None:
            self.avatar_frames.close()
            self.avatar_frames = None
        self._projected_sprite = None


def decode_output_event(event: dict) -> tuple[str, object]:
    """Convert an API session event into the client-facing streaming value."""
    event_type = event.get("type")
    if event_type == "error":
        error = event.get("error") or {}
        code = error.get("code", "unknown_error")
        message = error.get("message", "no message")
        raise RealtimeServiceError(f"{code}: {message}")
    if event_type == "session.closed":
        return "closed", event.get("reason", "unknown")
    if event_type == "response.done":
        return "done", event.get("text", "")
    if event_type == "response.interrupted":
        return "interrupted", event.get("reason", "new_input")
    if event_type != "response.output.delta":
        return "other", event
    kind = event.get("kind")
    if kind == "text":
        return "text", event.get("text", "")
    return "other", event


async def send_realtime_inputs(
    session, canvas: CanvasSource, camera: CameraSource | None, stop_event: threading.Event,
    *, event_log: FrontendEventLogger | None = None, include_character: bool = True,
    text_input: ConsoleTextInput | None = None, report_placement: bool = False,
    terminal: TerminalOutput | None = None,
    observation_interval: float | None = None,
) -> None:
    """Give user input priority and send the current camera view on each idle observation tick."""
    if terminal is None:
        terminal = TerminalOutput()
    entry_status = None
    started_at = time.monotonic()
    entry_hint_after = started_at + 3
    next_observation_at = started_at + observation_interval if observation_interval is not None else None
    pending_frame: tuple[np.ndarray, dict | None] | None = None
    while not stop_event.is_set():
        frame = camera.latest_frame() if camera is not None else None
        text = text_input.peek() if text_input is not None else None
        image = placement = None
        if frame is not None or (camera is None and text is not None):
            image, placement, _ = canvas.compose_view(camera_frame=frame, include_character=include_character)
        if report_placement and camera is not None:
            if placement is not None and not placement.get("entry_pending"):
                status, message = "tracking", None
                entry_hint_after = time.monotonic() + 3
            elif frame is None:
                status, message = "waiting_for_camera", "正在等待摄像头画面。"
            else:
                status, message = "waiting_for_placement", "正在根据真人位置确定角色大小和入场位置。"
            if status != entry_status and (message is None or time.monotonic() >= entry_hint_after):
                if message:
                    terminal.line(f"[合照] {message}")
                if event_log is not None:
                    event_log.record("canvas.entry", status=status, placement=placement)
                entry_status = status
            if frame is None:
                placement = {"camera_frame_available": False}
        if image is not None:
            pending_frame = image, placement
        elif placement is not None and placement.get("camera_frame_available") is False:
            pending_frame = None

        jpeg = None
        if text is not None and pending_frame is not None:
            image, placement = pending_frame
            jpeg = canvas.encode_jpeg(image)
            pending_frame = None  # The session now caches the encoded image for this turn.
        if report_placement and placement is not None:
            session.submit_frame(jpeg, text, placement=placement)
        else:
            session.submit_frame(jpeg, text)
        if text is not None:
            text_input.acknowledge(text)
        if observation_interval is not None:
            now = time.monotonic()
            if text_input is not None:
                next_observation_at = max(next_observation_at, text_input.voice_changed_at + observation_interval)
            voice_active = text_input is not None and text_input.voice_active
            if text is not None or voice_active or now >= next_observation_at:
                # Skip missed or busy ticks. A user submission starts a new interval.
                next_observation_at = now + observation_interval
                if text is None and not voice_active and frame is not None and image is not None and session.can_observe:
                    observation_jpeg = canvas.encode_jpeg(image)
                    submitted = session.submit_observation(observation_jpeg, placement=placement)
                    if submitted and event_log is not None:
                        event_log.record("api.observation", jpeg_bytes=len(observation_jpeg), character_placement=placement)
        if event_log is not None:
            frame_info = {"character_placement": placement} if report_placement else {}
            event_log.record("api.input", jpeg_bytes=len(jpeg) if jpeg else 0, text=text, **frame_info)
        delay = 1.0
        if next_observation_at is not None:
            delay = min(delay, max(0.0, next_observation_at - time.monotonic()))
        await asyncio.sleep(delay)


def dispatch_model_commands(
    commands: list[Command],
    canvas: CanvasSource,
    speech_queue: SpeechQueue,
    event_log: FrontendEventLogger | None = None,
    *,
    verbose: bool = False,
    mode_selection: ModeSelection | None = None,
    photo_capture: PhotoCapture | None = None,
    terminal: TerminalOutput | None = None,
    speech_already_streamed: bool = False,
    response_id: str | None = None,
    turn_source: str | None = None,
) -> None:
    """Execute each complete model command in stream order."""
    standalone = terminal is None
    if standalone:
        terminal = TerminalOutput()

    def record(event, **fields):
        if event_log is not None:
            if turn_source == "observation":
                fields.update(response_id=response_id, turn_source=turn_source)
            event_log.record(event, **fields)

    for command in commands:
        if command.kind == "speak":
            if turn_source == "observation":
                record("command.skipped", kind="speak", reason="silent_observation")
                continue
            text = str(command.params["text"])
            terminal.speech(text)
            if not speech_already_streamed:
                speech_queue.read_aloud(text, final=True)
            record("speak", text=text)
            continue
        if command.kind == "blank":
            if verbose:
                terminal.line("[blank]")
        elif command.kind == "mode":
            if mode_selection is not None:
                changed = mode_selection.select(str(command.params["mode"]))
                record("session.mode_requested", mode=mode_selection.mode,
                       changed=changed, co_photo_active=mode_selection.co_photo_active)
        elif command.kind == "capture":
            try:
                if photo_capture is None:
                    raise RuntimeError("当前没有可用的摄像头画面")
                path = photo_capture.save()
            except (OSError, RuntimeError) as exc:
                terminal.line(f"[photo] 拍照失败：{exc}")
                record("command.skipped", command=asdict(command), error=str(exc))
            else:
                terminal.line(f"[photo] {path}")
                record("photo.saved", path=str(path))
        elif command.kind == "photo":
            # Old recordings remain parseable; mode tags now select prompts.
            record("command.skipped", command=asdict(command), reason="legacy_photo_entry_use_mode_tag")
        else:
            try:
                target = canvas.apply_command(command)
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                record("command.skipped", command=asdict(command), error=str(exc))
                continue
            if target is not None:
                terminal.line(f"[canvas] {command.kind} {json.dumps(command.params, ensure_ascii=False)}")
                if event_log is not None:
                    record("command.applied", command=asdict(command), target=asdict(target))
            elif command.kind in {"follow", "peek"}:
                terminal.line("[合照] 当前画面未找到符合要求的位置。")
                record("command.skipped", command=asdict(command), reason="no_scene_placement")
            elif command.kind in {"sit", "brace", "tachie"}:
                record("command.skipped", command=asdict(command), reason="action_inactive_or_superseded")

    if standalone:
        terminal.end_speech()


async def receive_realtime_outputs(
    session,
    stop_event: threading.Event,
    canvas: CanvasSource,
    speech_queue: SpeechQueue,
    *,
    verbose: bool,
    event_log: FrontendEventLogger | None = None,
    mode_selection: ModeSelection | None = None,
    photo_capture: PhotoCapture | None = None,
    terminal: TerminalOutput | None = None,
) -> tuple[str, list[Command]] | None:
    """Consume the turn, returning any actions that need a newly selected view."""
    if terminal is None:
        terminal = TerminalOutput()
    dialogue_parser = StreamingCommandParser(
        allow_plain_speech=True,
        on_speech_delta=speech_queue.read_aloud if speech_queue.output is not None else None,
    )
    # Observation deltas have no speech callback, including incomplete tags
    # that could otherwise reach the synthesizer before command dispatch.
    observation_parser = StreamingCommandParser()
    parser = dialogue_parser
    active_response_id = None
    active_source = None
    # The direct session drops superseded events. Also reject replays from other event sources.
    retired_responses = deque(maxlen=64)
    wait_for_turn_end = mode_selection is not None and getattr(session, "emits_response_done", False)
    requested_mode = None
    after_switch: list[Command] = []

    while not stop_event.is_set():
        event = await session.recv()
        if event_log is not None:
            event_log.record("api.receive", message=event)
        response_id = event.get("response_id")
        source = event.get("turn_source")
        if source is None:
            source = active_source if active_source is not None and response_id in (None, active_response_id) else "user"
        if response_id is not None and response_id in retired_responses:
            if event_log is not None:
                event_log.record("parser.stale_output_ignored", response_id=response_id, kind=event.get("type"))
            continue
        failed_observation = event.get("type") == "error" and source == "observation"
        if event.get("type") == "response.interrupted" or failed_observation:
            interrupted_id = response_id or active_response_id
            if interrupted_id is not None:
                retired_responses.append(interrupted_id)
            if interrupted_id == active_response_id:
                speech_queue.read_aloud(None)
                parser.flush()
                active_response_id = None
                active_source = None
                requested_mode = None
                after_switch.clear()
                terminal.end_speech()
            if event_log is not None:
                event_log.record("observation.failed" if failed_observation else "parser.interrupted",
                                 response_id=interrupted_id, turn_source=source)
            continue

        kind, value = decode_output_event(event)
        if kind == "text":
            if active_source is None or response_id != active_response_id:
                if active_source == "user" and source == "observation":
                    if response_id is not None:
                        retired_responses.append(response_id)
                    if event_log is not None:
                        event_log.record("parser.stale_output_ignored", response_id=response_id, kind=kind,
                                         turn_source=source)
                    continue
                if active_response_id is not None:
                    retired_responses.append(active_response_id)
                terminal.end_speech()
                speech_queue.read_aloud(None)
                parser.flush()
                active_response_id = response_id
                active_source = source
                parser = observation_parser if source == "observation" else dialogue_parser
                requested_mode = None
                after_switch.clear()
            previous_plain_count = parser.plain_speech_count
            commands = parser.feed(response_id, str(value))
            if event_log is not None:
                if parser.plain_speech_count != previous_plain_count:
                    event_log.record("parser.plain_text_adapted", response_id=response_id, turn_source=active_source,
                                     command_count=parser.plain_speech_count - previous_plain_count)
                for command in commands:
                    event_log.record("parser.command", command=asdict(command),
                                     response_id=response_id, turn_source=active_source)
            immediate = []
            for command in commands:
                if wait_for_turn_end and command.kind == "mode":
                    previous = requested_mode or mode_selection.mode
                    requested_mode = command.params["mode"]
                    if event_log is not None:
                        event_log.record("session.mode_requested", mode=requested_mode,
                                         changed=previous != requested_mode,
                                         response_id=response_id, turn_source=active_source,
                                         co_photo_active=mode_selection.co_photo_active)
                elif (requested_mode is not None and (after_switch or requested_mode != mode_selection.mode)
                      and command.kind not in {"speak", "blank"}):
                    # Capture and character actions need the destination view.
                    after_switch.append(command)
                else:
                    immediate.append(command)
            if immediate:
                dispatch_model_commands(
                    immediate, canvas, speech_queue, event_log, verbose=verbose, mode_selection=mode_selection,
                    photo_capture=photo_capture, terminal=terminal,
                    speech_already_streamed=True, response_id=response_id, turn_source=active_source)
        elif kind == "done":
            if response_id is not None and response_id != active_response_id:
                continue
            parser.flush(response_id)
            terminal.end_speech()
            if active_response_id is not None:
                retired_responses.append(active_response_id)
            active_response_id = None
            active_source = None
            if requested_mode is not None:
                if mode_selection.select(requested_mode):
                    return requested_mode, after_switch
                # Multiple tags can resolve back to the already loaded mode.
                dispatch_model_commands(after_switch, canvas, speech_queue, event_log,
                                        verbose=verbose, photo_capture=photo_capture, terminal=terminal,
                                        speech_already_streamed=True, response_id=response_id, turn_source=source)
                requested_mode = None
                after_switch.clear()
        elif kind == "closed":
            speech_queue.read_aloud(None)
            parser.flush()
            terminal.line(f"[session] closed: {value}")
            stop_event.set()
            return

        if verbose and event.get("metadata"):
            terminal.line(f"[api] {json.dumps(event['metadata'], ensure_ascii=False)}", file=sys.stderr)


def build_control_prompt(
    canvas: CanvasSource, args: argparse.Namespace, *, mode: str | None = None,
    entrance: AvatarState | None = None, scene_context: str | None = None, observation: bool = False,
) -> str:
    if canvas.controller is None or canvas.avatar_frames is None:
        raise RuntimeError("canvas has not been started")
    mode = "guidance" if mode is None else mode
    templates = ({"guidance": GUIDANCE_OBSERVATION_PROMPT, "co-photo": CO_PHOTO_OBSERVATION_PROMPT}
                 if observation else {"guidance": PHOTO_GUIDANCE_PROMPT, "co-photo": CO_PHOTO_COMMAND_PROMPT})
    template = templates[mode]
    input_context = "当前没有摄像头输入。" if args.no_camera else "画面来自真人摄像头。"
    common = dict(
        vars(args.prompt_settings),
        character_name=args.character_name,
        character_persona=args.character_persona,
        recent_context="",
        extra_instructions=f"用户通过文字输入与你交流。{input_context}",
    )
    if mode == "guidance":
        return template.format(**common)

    if args.no_camera:
        entry_context = "无相机时显示起始立绘。"
    else:
        if scene_context is None:
            scene_context = MOVING_CAMERA_CONTEXT if args.moving_camera else FIXED_CAMERA_CONTEXT
        entry_context = f"{LIVE_ENTRY_CONTEXT}\n{scene_context}"
    state = entrance if entrance is not None else canvas.controller.render_state()[0]
    initial_state = asdict(state)
    if entrance is not None and not args.no_camera and "person" in canvas.scene_layers.names:
        # Camera entry is registered to the first available human silhouette.
        initial_state = {"entry_pending": True, "pose": asdict(state.pose), "layer_index": state.layer_index}
    catalog = canvas.avatar_frames.catalog
    return template.format(
        **common,
        pose_catalog=catalog.describe(),
        tachie_fields=state.pose.command_fields(),
        entry_context=entry_context,
        current_character_state=json.dumps(
            {**initial_state, "scene_layers": canvas.scene_layers.names},
            ensure_ascii=False,
        ),
    )


async def wait_for_mode_change(selection, revision, stop_event) -> bool:
    while not stop_event.is_set():
        if selection.snapshot()[1] != revision:
            return True
        await asyncio.sleep(0.05)
    return False


async def run_realtime_sessions(
    api_key, canvas, camera,
    speech_queue, stop_event, args, *, event_log=None, mode_selection=None, text_input=None,
) -> None:
    """Reload task prompts from model mode tags; mode never gates actions."""
    selection = mode_selection if mode_selection is not None else ModeSelection()
    terminal = text_input.terminal if text_input is not None else TerminalOutput()
    queued_for_view = None
    handoff_messages = ()
    while not stop_event.is_set():
        mode, revision = selection.snapshot()
        include_character = bool(args.prompt) or mode == "co-photo"
        entrance = canvas.entrance_state(camera) if mode == "co-photo" and not args.prompt else None
        system_prompt = args.prompt or build_control_prompt(canvas, args, mode=mode, entrance=entrance)
        observation_prompt = (build_control_prompt(canvas, args, mode=mode, entrance=entrance, observation=True)
                              if camera is not None and not args.prompt else None)
        session = await direct_api.open_session(
            system_prompt, api_key=api_key, handoff_messages=handoff_messages,
            observation_prompt=observation_prompt,
            speech_queue_size=None if args.prompt else speech_queue.pending_count,
        )
        tasks = []
        switched = False
        try:
            if stop_event.is_set():
                return
            if not args.prompt and not selection.mark_loaded(mode, revision):
                # A newer request superseded the prompt during initialization.
                switched = True
                continue
            canvas.configure_view(camera, show_character=include_character, entrance=entrance)
            photo_capture = PhotoCapture(camera, PROJECT_ROOT / "photos",
                                        character_canvas=canvas if include_character else None)
            terminal.line(f"[session] created: {session.session_id}")
            if args.prompt:
                terminal.line("[mode] custom prompt; automatic mode switching disabled")
            else:
                terminal.line(f"[mode] loaded: {'ON' if selection.co_photo_active else 'OFF'} ({mode})")
            if event_log is not None:
                event_log.record("session.mode_ready", mode="custom" if args.prompt else mode, revision=revision,
                                 co_photo_active=selection.co_photo_active,
                                 include_character=include_character,
                                 custom_prompt=bool(args.prompt), session_id=session.session_id,
                                 system_prompt=system_prompt, observation_prompt=observation_prompt)
            if queued_for_view is not None:
                target_mode, commands = queued_for_view
                if mode == target_mode:
                    dispatch_model_commands(commands, canvas, speech_queue, event_log,
                                            verbose=args.verbose, photo_capture=photo_capture, terminal=terminal,
                                            speech_already_streamed=True)
                queued_for_view = None
            sender = asyncio.create_task(send_realtime_inputs(
                session, canvas, camera, stop_event, event_log=event_log,
                include_character=include_character,
                text_input=text_input, report_placement=mode == "co-photo" and not args.prompt,
                terminal=terminal,
                observation_interval=OBSERVATION_INTERVAL_SECONDS if camera is not None and not args.prompt else None,
            ), name="realtime-sender")
            receiver = asyncio.create_task(receive_realtime_outputs(
                session, stop_event, canvas, speech_queue, verbose=args.verbose,
                event_log=event_log, mode_selection=None if args.prompt else selection,
                photo_capture=photo_capture, terminal=terminal,
            ), name="realtime-receiver")
            tasks.extend([sender, receiver])
            switch = asyncio.create_task(wait_for_mode_change(selection, revision, stop_event))
            tasks.append(switch)
            done, _pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if receiver in done:
                queued_for_view = receiver.result()
            switched = not stop_event.is_set() and (
                queued_for_view is not None or (switch in done and switch.result())
            )
            if switched and hasattr(session, "handoff_messages"):
                handoff_messages = session.handoff_messages()
        finally:
            # The camera and console stay open across sessions.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            terminal.end_speech()
            speech_queue.read_aloud(None)
            await session.close()
        if not switched:
            return
        if event_log is not None:
            event_log.record("session.prompt_refresh", mode=selection.mode)
        terminal.line("[session] switching prompt")


def prompt_hidden_key(prompt: str) -> str:
    if sys.stdin.isatty():
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                return getpass.getpass(prompt).strip()
            except (EOFError, getpass.GetPassWarning):
                pass
    return ""


def read_api_key() -> str:
    key = configured_api_key() or prompt_hidden_key("DeepSeek API Key (hidden): ")
    if not key:
        raise RuntimeError("请在 settings.json 中填写 api_key，设置 DEEPSEEK_API_KEY，或在终端提示时输入密钥。")
    return key


def _read_voice_key(settings: dict, field: str, label: str) -> str:
    key = settings.get(field, "")
    if not isinstance(key, str):
        raise ValueError(f"settings.json 中的 {field} 必须是字符串。")
    return (key.strip() or os.environ.get(field.upper(), "").strip()
            or prompt_hidden_key(f"{label} API Key（隐藏输入，直接回车跳过）："))


def read_assemblyai_api_key(settings: dict) -> str:
    return _read_voice_key(settings, "assemblyai_api_key", "AssemblyAI")


def read_volcengine_tts_api_key(settings: dict) -> str:
    return _read_voice_key(settings, "volcengine_tts_api_key", "火山引擎豆包语音")


async def run_probe(
    args: argparse.Namespace, event_log: FrontendEventLogger | None = None, *,
    stop_event: threading.Event | None = None,
) -> bool:
    api_key = read_api_key()
    settings = read_project_settings()
    microphone = args.microphone if args.microphone is not None else settings.get("microphone", True)
    if not isinstance(microphone, bool):
        raise ValueError("settings.json 中的 microphone 必须为 true 或 false。")
    tts = args.tts if args.tts is not None else settings.get("tts", True)
    if not isinstance(tts, bool):
        raise ValueError("settings.json 中的 tts 必须为 true 或 false。")
    assembly_key = read_assemblyai_api_key(settings) if microphone else ""
    tts_key = read_volcengine_tts_api_key(settings) if tts else ""
    mic_device = args.microphone_device if args.microphone_device is not None else settings.get("microphone_device")
    if mic_device is not None and (isinstance(mic_device, bool) or not isinstance(mic_device, (str, int))):
        raise ValueError("settings.json 中的 microphone_device 需要填写输入设备编号或名称。")
    if isinstance(mic_device, str):
        mic_device = mic_device.strip() or None
        if mic_device and mic_device.isdecimal():
            mic_device = int(mic_device)
    if stop_event is None:
        stop_event = threading.Event()
    occlusion = None if args.no_camera else PersonOcclusion(
        lambda: SceneSegmenter(fixed_camera=not args.moving_camera, api_key=api_key), stop_event=stop_event)
    canvas = CanvasSource(
        args.sprite_catalog,
        args.canvas_width,
        args.canvas_height,
        args.jpeg_quality,
        stop_event,
        preview=not args.no_preview,
        scene_layers={"person": occlusion} if occlusion is not None else {},
        infer_obstacle=occlusion is not None,
        project_scene=occlusion is not None,
    )
    camera = None
    if not args.no_camera:
        name = None
        if sys.platform == "win32" and args.camera_device is None:
            name = settings.get("camera_name", "")
            if not isinstance(name, str):
                raise ValueError("settings.json 中的 camera_name 必须是摄像头名称字符串。")
            name = name.strip() or None
        index = DEFAULT_CAMERA_DEVICE if args.camera_device is None else args.camera_device
        camera = CameraSource(index, stop_event, device_name=name, person_occlusion=occlusion)
    canvas.configure_view(camera, show_character=False)
    text_input = ConsoleTextInput()
    loop = asyncio.get_running_loop()

    def tts_status(message: str) -> None:
        loop.call_soon_threadsafe(text_input.terminal.line, f"[tts] {message}")

    speech_output = SpeechOutput(on_status=tts_status, api_key=tts_key) if tts_key else None
    speech_queue = SpeechQueue(speech_output)
    input_tasks = []
    devices = ExitStack()
    if speech_output is not None:
        devices.callback(speech_output.close)
    devices.callback(canvas.close)
    if camera is not None:
        devices.callback(camera.close)
    if occlusion is not None:
        devices.callback(occlusion.close)
    try:
        input_tasks.append(asyncio.create_task(text_input.run(stop_event)))
        if speech_output is not None:
            speech_output.start()
        elif tts:
            text_input.terminal.line("[tts] 缺少火山引擎 API Key，本次仅显示字幕。请在 settings.json 填写 volcengine_tts_api_key。")
        if camera is not None:
            await asyncio.to_thread(camera.start)
            if stop_event.is_set():
                return text_input.interrupted
        canvas.start()
        if event_log is not None:
            event_log.record(
                "client.start", url=direct_api.ENDPOINT, backend="api",
                sprite_catalog=str(args.sprite_catalog),
                initial_state=asdict(canvas.controller.state_at()), canvas_width=args.canvas_width,
                canvas_height=args.canvas_height, camera_enabled=camera is not None,
                camera_device=camera.device_index if camera and not camera.device_name else None,
                camera_description=camera.display_label if camera else None,
                fixed_camera=not args.moving_camera if camera is not None else None,
            )

        print(f"[api] {direct_api.ENDPOINT}", flush=True)
        print(f"[camera] {camera.display_label if camera else 'disabled'}", flush=True)
        print("[controls] press Q in the preview or Ctrl+C to stop", flush=True)
        print("[input] type a goal, correction, or mode request and press Enter", flush=True)
        if microphone and assembly_key:
            speaking = speech_output.speaking if speech_output is not None else None
            input_tasks.append(asyncio.create_task(text_input.run_microphone(
                stop_event, api_key=assembly_key, device=mic_device, speaking=speaking,
            )))
        elif microphone:
            text_input.terminal.line("[mic] 缺少 AssemblyAI Key，听写已关闭。重启时输入密钥，或设置 ASSEMBLYAI_API_KEY。")
        else:
            text_input.terminal.line("[mic] 麦克风已关闭。")
        await run_realtime_sessions(
            api_key, canvas, camera, speech_queue, stop_event, args,
            event_log=event_log, text_input=text_input,
        )
    finally:
        stop_event.set()
        for task in input_tasks:
            task.cancel()
        # Release frame waiters and devices even if another close raises or a
        # microphone provider takes time to acknowledge the cancellation.
        try:
            devices.close()
        finally:
            await asyncio.gather(*input_tasks, return_exceptions=True)
        if canvas.error is not None:
            raise canvas.error
    return text_input.interrupted


async def _run_cli_probe(args, event_log, stop: threading.Event) -> bool:
    previous = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or not callable(previous):
        return await run_probe(args, event_log, stop_event=stop)

    def interrupt(signum, frame):
        # A synchronous shutter can be waiting for inference. Wake it before
        # asyncio.Runner cancels the main task at the next event-loop turn.
        if not stop.is_set():
            stop.set()
        previous(signum, frame)

    signal.signal(signal.SIGINT, interrupt)
    try:
        return await run_probe(args, event_log, stop_event=stop)
    finally:
        signal.signal(signal.SIGINT, previous)


def parse_args(argv=None, *, default_catalog: Path = WHITE_DRAGON_CATALOG) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive photo guidance using text, camera frames and the DeepSeek API."
    )
    parser.add_argument("--backend", choices=("api",), default="api", help=argparse.SUPPRESS)
    parser.add_argument("--sprite-catalog", type=Path, default=default_catalog,
                        help="JSON catalog of tagged PNG character sprites (default: %(default)s)")
    parser.add_argument("--canvas-width", type=int, default=1280)
    parser.add_argument("--canvas-height", type=int, default=720)
    parser.add_argument(
        "--jpeg-quality", type=int, default=80, help="JPEG quality from 1 to 100"
    )
    parser.add_argument(
        "--prompt", help="override the generated streaming-command system prompt"
    )
    add_prompt_options(parser)
    parser.add_argument(
        "--camera-device", type=int,
        default=os.environ.get("HUM_CAMERA_DEVICE") or None,
        help="OpenCV camera index; overrides camera_name in settings.json (also via HUM_CAMERA_DEVICE)",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="send a blank frame in guidance, or the character canvas in co-photo/custom",
    )
    parser.add_argument("--no-preview", action="store_true", help="hide canvas preview")
    parser.add_argument("--moving-camera", action="store_true",
                        help="update furniture and depth continuously for a handheld or moving camera")
    parser.add_argument(
        "--tts", action=argparse.BooleanOptionalAction, default=None,
        help="speak Chinese and English with Volcengine Doubao TTS 2.0, Vivi 2.0 voice (default: on)",
    )
    parser.add_argument(
        "--microphone", action=argparse.BooleanOptionalAction, default=None,
        help="use AssemblyAI streaming microphone recognition alongside typed input (default: on)",
    )
    parser.add_argument("--microphone-device", metavar="ID_OR_NAME",
                        help="sounddevice input device index or name (default: system input device)")
    parser.add_argument("--verbose", action="store_true", help="print API response metadata and blank commands")
    parser.add_argument(
        "--log-file",
        type=Path,
        help="JSONL log path (default: experiments/runtime/logs/client/frontend-<timestamp>.jsonl)",
    )
    args = parser.parse_args(argv)
    if not args.prompt:
        load_prompt_options(parser, args)
        if not args.character_name:
            args.character_name = character_name_for(args.sprite_catalog, args.prompt_settings.character_name)
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    if args.canvas_width <= 0 or args.canvas_height <= 0:
        parser.error("canvas dimensions must be positive")
    return args


def main(argv=None, *, stop_event: threading.Event | None = None) -> int:
    args = parse_args(argv)
    log_path = args.log_file or PROJECT_ROOT / "experiments/runtime/logs/client" / (
        f"frontend-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.jsonl"
    )
    event_log = FrontendEventLogger(log_path)
    print(f"[log] {log_path.resolve()}", flush=True)
    try:
        try:
            stop = stop_event if stop_event is not None else threading.Event()
            interrupted = asyncio.run(_run_cli_probe(args, event_log, stop))
        except KeyboardInterrupt:
            interrupted = True
        if interrupted:
            print("\n[client] interrupted", flush=True)
            event_log.record("client.interrupted")
            return 130
    except Exception as exc:
        print(f"\n[client] error: {exc}", file=sys.stderr, flush=True)
        event_log.record_exception("client.error", exc)
        return 1
    finally:
        event_log.close()
    return 0


def run_cli() -> None:
    stop = threading.Event()

    def finish_if_stuck():
        # Some native audio drivers block even in their interpreter-exit hook,
        # after main() has closed the session and its log. Limit this fallback
        # to the standalone process, allowing normal cleanup to run first.
        stop.wait()
        time.sleep(8)
        os._exit(130)

    threading.Thread(target=finish_if_stuck, name="client-exit-deadline", daemon=True).start()
    raise SystemExit(main(stop_event=stop))


if __name__ == "__main__":
    run_cli()
