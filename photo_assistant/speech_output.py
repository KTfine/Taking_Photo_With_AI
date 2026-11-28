"""Stream Doubao TTS 2.0 audio and play clauses in submission order."""

import asyncio
import base64
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
import json
import queue
import threading
import uuid

import httpx


_TTS_URL = "https://openspeech.bytedance.com/api/v3/tts/unidirectional/sse"
_SPEAKER = "zh_female_vv_uranus_bigtts"
_SAMPLE_RATE = 24000


class _ServiceError(Exception):
    """Contains only the numeric error code, safe for terminal output."""

    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


async def _volcengine_audio(client: httpx.AsyncClient, text: str, api_key: str):
    headers = {
        "X-Api-Key": api_key,
        "X-Api-Resource-Id": "seed-tts-2.0",
        "X-Api-Request-Id": str(uuid.uuid4()),
        "Accept": "text/event-stream",
    }
    payload = {
        "user": {"uid": "photo-assistant"},
        "req_params": {
            "text": text,
            "speaker": _SPEAKER,
            "audio_params": {"format": "pcm", "sample_rate": _SAMPLE_RATE,
                             "speech_rate": 35, "loudness_rate": 0},
            "additions": json.dumps({"post_process": {"pitch": 2}}),
        },
    }
    async with client.stream("POST", _TTS_URL, json=payload, headers=headers) as response:
        response.raise_for_status()
        tail = b""
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:])
            code = event["code"]
            if code == 20000000:
                if tail:
                    raise ValueError("Incomplete 16-bit PCM sample")
                return
            if code != 0:
                if not isinstance(code, int):
                    raise ValueError("Invalid speech service status code")
                raise _ServiceError(code)
            if not event.get("data"):
                continue  # Sentence metadata does not contain audio.
            data = tail + base64.b64decode(event["data"], validate=True)
            end = len(data) - len(data) % 2
            if end:
                yield data[:end]
            tail = data[end:]
        raise EOFError("Speech stream ended before the completion event")


class SpeechOutput:
    """Fetch the next clause while the preceding clause plays on the speaker."""

    def __init__(self, on_status: Callable[[str], None], *, api_key: str):
        self.speaking = threading.Event()
        self._on_status = on_status
        self._api_key = api_key
        self._closed = threading.Event()
        self._pending: deque[str] = deque()
        self._condition = threading.Condition()
        # Index of the next clause to synthesize. Playback alone advances the head.
        self._next_to_synthesize = 0
        self._thread: threading.Thread | None = None
        self._active: tuple[asyncio.AbstractEventLoop, asyncio.Task] | None = None
        self._stream_lock = threading.Lock()
        self._stream = None

    def start(self) -> None:
        if self._thread is None and not self._closed.is_set():
            self._thread = threading.Thread(target=self._run, name="speech-output", daemon=True)
            self._thread.start()

    def say(self, text: str) -> None:
        if any(char.isalnum() for char in text):
            with self._condition:
                if not self._closed.is_set():
                    self._pending.append(text.strip())
                    self._condition.notify()

    def pending_count(self) -> int:
        with self._condition:
            return len(self._pending)

    def _next_clause(self) -> str | None:
        with self._condition:
            self._condition.wait_for(lambda: self._closed.is_set() or self._next_to_synthesize < len(self._pending))
            if self._closed.is_set():
                return None
            text = self._pending[self._next_to_synthesize]
            self._next_to_synthesize += 1
            return text

    def _finish_clause(self) -> None:
        with self._condition:
            if not self._closed.is_set():
                self._pending.popleft()
                self._next_to_synthesize -= 1

    def _discard_pending(self) -> None:
        with self._condition:
            self._closed.set()
            self._pending.clear()
            self._next_to_synthesize = 0
            self._condition.notify_all()

    def close(self) -> None:
        self._discard_pending()
        self.speaking.clear()
        active = self._active
        if active is not None:
            loop, task = active
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass  # The worker finished between reading _active and cancelling.
        if self._thread is not None:
            self._thread.join(timeout=0.5)

    def _run(self) -> None:
        try:
            asyncio.run(self._process())
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed.is_set():
                self._on_status(f"语音播报不可用，回复会继续显示在终端。{exc}")
        finally:
            self._active = None
            self.speaking.clear()
            self._discard_pending()

    async def _process(self) -> None:
        import sounddevice

        self._active = asyncio.get_running_loop(), asyncio.current_task()
        if self._closed.is_set():
            return
        self._on_status("已配置火山引擎 Doubao-TTS 2.0 · Vivi 2.0，将在首次朗读时连接。")
        # Buffer up to two seconds so network synthesis can lead the speaker.
        ready = queue.Queue(maxsize=40)
        room = asyncio.Event()
        loop = asyncio.get_running_loop()
        stopped = threading.Event()

        async def enqueue(packet):
            while True:
                room.clear()
                try:
                    ready.put_nowait(packet)
                    return
                except queue.Full:
                    await room.wait()

        # Keep PortAudio calls on an owned daemon. A wedged driver must not
        # become a default-executor job joined by Python at interpreter exit.
        playback = threading.Thread(target=self._play_ready, name="speaker-playback", daemon=True,
                                    args=(ready, sounddevice, stopped, lambda: loop.call_soon_threadsafe(room.set)))
        playback.start()
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(25.0, connect=6.0)) as client:
                while not self._closed.is_set():
                    text = await asyncio.to_thread(self._next_clause)
                    if text is None or self._closed.is_set():
                        break
                    try:
                        async for samples in _volcengine_audio(client, text, self._api_key):
                            block_bytes = (_SAMPLE_RATE // 20) * 2
                            for start in range(0, len(samples), block_bytes):
                                await enqueue(samples[start:start + block_bytes])
                    except Exception as exc:
                        # Avoid exposing service URLs, headers or the original reply.
                        if self._closed.is_set():
                            return
                        reason = type(exc).__name__
                        if isinstance(exc, httpx.HTTPStatusError):
                            reason = f"HTTP {exc.response.status_code}"
                        elif isinstance(exc, _ServiceError):
                            if exc.code == 45000030:
                                self._on_status(
                                    "当前 Key 未获豆包语音合成模型 2.0 授权（45000030），本次已暂停朗读。"
                                    "请在豆包语音控制台切换到该 Key 所属项目，在「开通管理」确认模型已开通后重启助手。"
                                )
                                return
                            reason = f"服务错误码 {exc}"
                        self._on_status(f"这段语音合成失败（Vivi 2.0，{reason}），已跳过。")
                    # Even a partly synthesized clause finishes behind its last PCM packet.
                    await enqueue(None)
        finally:
            stopped.set()
            try:
                ready.put_nowait(None)  # wake an idle speaker
            except queue.Full:
                pass
            if self._stream is not None:
                threading.Thread(target=self._abort_playback, name="speaker-abort", daemon=True).start()
            playback.join(timeout=.25)

    def _abort_playback(self) -> None:
        with self._stream_lock:
            if self._stream is not None:
                stream, self._stream = self._stream, None
                try:
                    stream.abort()
                except Exception:
                    pass  # The output device may already have disconnected.

    def _play_ready(self, ready, device, stopped, signal_room) -> None:
        # Synchronize abort with releasing the handle, but never hold the lock
        # during a write or drain: abort needs to interrupt those calls.
        def release_stream():
            with self._stream_lock:
                self._stream = None

        with ExitStack() as opened:
            stream = None
            discard_clause = False
            while not stopped.is_set():
                try:
                    pcm = ready.get(timeout=None if stream is None else .2)
                except queue.Empty:
                    opened.close()
                    stream = None
                    continue
                if stopped.is_set():
                    break
                signal_room()
                try:
                    if pcm is None:
                        # PortAudio stop() waits for buffered samples to reach the speaker.
                        if stream is not None and stream.active:
                            stream.stop()
                        self._finish_clause()
                        discard_clause = False
                        continue
                    if discard_clause:
                        continue
                    if stream is None:
                        opened.callback(self.speaking.clear)
                        stream = opened.enter_context(
                            device.RawOutputStream(samplerate=_SAMPLE_RATE, channels=1, dtype="int16"))
                        opened.callback(release_stream)
                        with self._stream_lock:
                            self._stream = stream
                    elif not stream.active:
                        stream.start()
                    if stopped.is_set():
                        break
                    self.speaking.set()
                    stream.write(pcm)
                except Exception as exc:
                    if not stopped.is_set():
                        self._on_status(f"扬声器播放失败。{exc}")
                    opened.close()
                    stream = None
                    self.speaking.clear()
                    discard_clause = pcm is not None
                    if not discard_clause:
                        self._finish_clause()
            self._abort_playback()
