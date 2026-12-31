"""Voice rooms (WS /room): one owner-controlled text-to-speech producer, many listeners, humans talking to each other.

The service relays audio over WebSockets; there is no WebRTC. p2 authenticates browsers, rejects view-only guests and
sets the identity headers below on the upgrade (it must strip any a browser sends). The Bearer token proves that the
headers come from p2.

  X-Room              "p2-" + [A-Za-z0-9_-]{3,160}: p2 derives it from session and conversation (p2-<session>-<conversation>)
  X-Participant-Id    [A-Za-z0-9_-]{1,64}; several connections may share one (owner tabs)
  X-Participant-Name  display name, percent-encoded UTF-8, at most 64 characters
  X-Participant-Role  owner | guest

Client -> service
  binary  16 kHz mono PCM16LE microphone audio (AEC-cleaned by the browser), even length, at most 16000 bytes
          (larger: error invalid_frame; over 64 KB, or text over 8 KB: error / close 1009). Faster than real time plus
          a 2 s burst: frames dropped (error mic_rate), and after 10 s of excess the socket closes (1008). The
          connection becomes a publisher: its own VAD + Parakeet state, and its audio is relayed to everyone else.
  text    {"type": "reset"}                                  reset this connection's VAD
          {"type": "vad", "silence"}                         pause that ends an utterance for this connection,
                                                             0.3-2.0 s, from its next utterance on; reply
                                                             {"type": "vad", "silence"} (also ?silence= on connect)
          {"type": "config", "engine"?, "voice"?, "speed"?, "language"?}
                                                             owner: room TTS settings (rules as POST /speak);
                                                             omitted engine and voice keep the room's; omitted
                                                             language keeps the room's if the engine has it
          {"type": "speak", "id", "text"}                    owner: queue an utterance; id [A-Za-z0-9_-]{1,64} is
                                                             stable, repeats (pending, playing or among the room's
                                                             last 256) are ignored
          {"type": "cancel", "id"?}                          owner: cancel one utterance, or all

Service -> client, text
  {"type": "welcome", "room", "you": member + {"connectionId"}, "members": [member], "tts": {"engine", "voice", "speed", "language"},
   "current": {"id", "engine", "voice", "language", "sampleRate"} | null, "micSampleRate": 16000, "limits": {...}}
      member = {"id", "name", "role", "connections"}
  {"type": "member_joined" | "member_updated" | "member_left", "member": member}
                                                                   per participant id; updated: its tab count changed
  {"type": "config", "engine", "voice", "speed", "language"}       room TTS settings changed
  {"type": "speak_ack", "id", "duplicate"}                         to the sender of speak
  {"type": "tts_start", "id", "engine", "voice", "language", "sampleRate"}
                                                                   to everyone, followed by kind-1 chunks
  {"type": "tts_done", "id", "cancelled"} | {"type": "tts_error", "id", "code": "synthesis_failed", "message"}
  {"type": "talking", "participant", "on"}                         a publisher's VAD started/stopped hearing speech
  {"type": "speech_start"} {"type": "speech_end"} {"type": "final", "text", "ms"}
                                                                   only to the publishing connection (as /listen)
  {"type": "interim", "text", "ms"}                                only to the publishing connection, while its
                                                                   utterance is in progress: the text of its audio
                                                                   so far, every VOICE_INTERIM_MS (400; 0: none) over
                                                                   its first VOICE_INTERIM_MAX_S (6) seconds, only
                                                                   when not empty, never after the utterance's final.
                                                                   Lets a client tell real words from noise early.
  {"type": "error", "code", "message", "id"?}                      code: invalid_json, invalid_message, forbidden,
                                                                   invalid_id, invalid_text, invalid_config,
                                                                   too_many_pending, invalid_frame,
                                                                   too_many_publishers, mic_rate,
                                                                   transcription_failed

Service -> client, binary: kind u8, n u8, id (n ASCII bytes), one zero pad byte if 2 + n is odd, PCM16LE mono.
  The PCM offset 2 + n + ((2 + n) & 1) is even, so `new Int16Array(buffer, offset)` works directly.
  kind 1: agent speech; id = utterance id; sample rate from tts_start.
  kind 2: human microphone; id = participant id; 16000 Hz. Never sent to connections of the same participant.
  Streams are not mixed: clients play each id on its own schedule and mix locally.

Text to speech is synthesized once per room and fanned out; utterances run one at a time in order. Late joiners get
the current utterance's metadata and its remaining chunks. Nothing is recorded or replayed. A room disappears with
its last connection.

Backpressure: every connection has its own outgoing queue and sender, so a slow listener never stalls the room.
Queued human audio is capped (oldest dropped first); agent speech and events are never dropped, but a connection whose
backlog exceeds a byte limit, or whose socket accepts nothing for SEND_TIMEOUT seconds, is closed (1013).
"""

import asyncio
import itertools
import json
import os
import re
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from urllib.parse import unquote

import numpy as np
from aiohttp import WSCloseCode, WSMsgType, web

ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ROOM_PATTERN = re.compile(r"^p2-[A-Za-z0-9_-]{3,160}$")
MIC_RATE = 16000
KIND_TTS = 1
KIND_HUMAN = 2


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


@dataclass
class Limits:
    max_rooms: int = env_int("VOICE_ROOM_MAX_ROOMS", 32)
    max_connections_per_room: int = env_int("VOICE_ROOM_MAX_CONNECTIONS", 16)
    max_connections: int = env_int("VOICE_ROOM_MAX_TOTAL_CONNECTIONS", 128)
    max_publishers_per_room: int = env_int("VOICE_ROOM_MAX_PUBLISHERS", 8)
    max_pending_utterances: int = env_int("VOICE_ROOM_MAX_PENDING", 32)
    max_mic_frame_bytes: int = 16000
    max_text_frame_bytes: int = 8192
    max_text_chars: int = 2000
    mic_burst_s: float = 2.0
    mic_excess_close_s: float = 10.0
    human_queue_s: float = float(os.environ.get("VOICE_ROOM_HUMAN_QUEUE_S", "1.0"))
    max_backlog_bytes: int = env_int("VOICE_ROOM_MAX_BACKLOG_BYTES", 4 << 20)
    send_timeout_s: float = float(os.environ.get("VOICE_ROOM_SEND_TIMEOUT_S", "10"))
    recent_ids: int = 256
    interim_interval_s: float = float(os.environ.get("VOICE_INTERIM_MS", "400")) / 1000
    interim_max_s: float = float(os.environ.get("VOICE_INTERIM_MAX_S", "6"))

    def public(self) -> dict:
        return {
            "maxConnectionsPerRoom": self.max_connections_per_room,
            "maxPublishersPerRoom": self.max_publishers_per_room,
            "maxPendingUtterances": self.max_pending_utterances,
            "maxMicFrameBytes": self.max_mic_frame_bytes,
            "maxTextChars": self.max_text_chars,
        }


def http_error(status: int, code: str, message: str) -> web.Response:
    return web.json_response({"code": code, "message": message}, status=status)


def frame(kind: int, ident: str, pcm: bytes) -> bytes:
    raw = ident.encode()
    head = bytes([kind, len(raw)]) + raw
    if len(head) % 2:
        head += b"\0"
    return head + pcm


class Connection:
    def __init__(self, hub: "Hub", room: "Room", socket: web.WebSocketResponse, pid: str, name: str, role: str):
        self.hub, self.room, self.socket = hub, room, socket
        self.id, self.name, self.role = pid, name, role
        self.transport = None
        self.connection_id = f"c{next(hub.counter)}"
        self.main: deque[tuple[int, str | bytes]] = deque()  # events and agent speech, never dropped
        self.human: deque[tuple[int, bytes]] = deque()  # relayed microphone audio, oldest dropped first
        self.seq = 0
        self.backlog = 0
        self.human_bytes = 0
        self.dropped_human = 0
        self.wake = asyncio.Event()
        self.closed = False
        self.closing: asyncio.Future | None = None
        self.segmenter = None
        self.last_audio = 0.0
        self.watcher: asyncio.Future | None = None
        self.silence: float | None = None  # end-of-speech pause for this connection's VAD; None: service default
        self.decoding: asyncio.Future | None = None
        self.interim_busy = False  # one interim decode at a time per connection
        self.interim_at = 0  # the utterance's sample count at the last interim
        self.talking = False
        self.bucket = hub.limits.mic_burst_s
        self.bucket_time = time.monotonic()
        self.excess = 0.0
        self.rate_notice = 0.0

    def member(self) -> dict:
        return self.room.member(self.id)

    def send_json(self, message: dict) -> None:
        self.push(json.dumps(message))

    def error(self, code: str, message: str, ident: object = None) -> None:
        body = {"type": "error", "code": code, "message": message}
        if isinstance(ident, str):
            body["id"] = ident
        self.send_json(body)

    def push(self, item: str | bytes) -> None:
        if self.closed:
            return
        self.seq += 1
        self.main.append((self.seq, item))
        self.backlog += len(item)
        self.check_backlog()
        self.wake.set()

    def push_human(self, data: bytes) -> None:
        if self.closed:
            return
        self.seq += 1
        self.human.append((self.seq, data))
        self.human_bytes += len(data)
        cap = int(self.hub.limits.human_queue_s * MIC_RATE * 2)
        while self.human_bytes > cap and len(self.human) > 1:
            _, old = self.human.popleft()
            self.human_bytes -= len(old)
            self.dropped_human += 1
        self.wake.set()

    def check_backlog(self) -> None:
        if self.backlog > self.hub.limits.max_backlog_bytes:
            self.close(WSCloseCode.TRY_AGAIN_LATER, "too slow")

    def close(self, code: int, reason: str) -> None:
        if self.closed:
            return
        print(f"room {self.room.id}: closing {self.id}/{self.connection_id} ({code} {reason}), "
              f"backlog {self.backlog} bytes", flush=True)
        self.closed = True
        self.wake.set()
        self.closing = asyncio.ensure_future(self.shut(code, reason))

    async def shut(self, code: int, reason: str) -> None:
        # A stalled peer blocks even the close frame: give it 2 s, then drop the TCP connection.
        try:
            await asyncio.wait_for(self.socket.close(code=code, message=reason.encode()), 2)
        except BaseException:  # timeout, connection errors, or aiohttp cancelling the close
            if self.transport is not None:
                self.transport.abort()

    async def sender(self) -> None:
        timeout = self.hub.limits.send_timeout_s
        try:
            while not self.closed:
                await self.wake.wait()
                self.wake.clear()
                while not self.closed and (self.main or self.human):
                    if self.human and (not self.main or self.human[0][0] < self.main[0][0]):
                        _, item = self.human.popleft()
                        self.human_bytes -= len(item)
                    else:
                        _, item = self.main.popleft()
                        self.backlog -= len(item)
                    if isinstance(item, str):
                        await asyncio.wait_for(self.socket.send_str(item), timeout)
                    else:
                        await asyncio.wait_for(self.socket.send_bytes(item), timeout)
        except asyncio.TimeoutError:
            self.close(WSCloseCode.TRY_AGAIN_LATER, "too slow")
        except (ConnectionError, RuntimeError):
            self.closed = True

    def allow_mic(self, seconds: float) -> bool:
        """Token bucket: real time plus a burst. Returns False (and counts the excess) for frames over the rate."""
        limits = self.hub.limits
        now = time.monotonic()
        self.bucket = min(limits.mic_burst_s, self.bucket + now - self.bucket_time)
        self.bucket_time = now
        if self.bucket >= seconds:
            self.bucket -= seconds
            return True
        self.excess += seconds
        if now - self.rate_notice > 1:
            self.rate_notice = now
            self.error("mic_rate", "microphone audio faster than real time; frames dropped")
        if self.excess > limits.mic_excess_close_s:
            self.close(WSCloseCode.POLICY_VIOLATION, "microphone audio faster than real time")
        return False


@dataclass
class Utterance:
    id: str
    text: str
    engine: object
    voice: str
    speed: float | None
    language: str
    stop: threading.Event = field(default_factory=threading.Event)


class Room:
    def __init__(self, hub: "Hub", room_id: str):
        self.hub, self.id = hub, room_id
        self.connections: list[Connection] = []
        engine, voice = hub.resolve(None, None)
        self.engine, self.voice, self.speed, self.language = engine, voice, None, engine.default_language
        self.pending: deque[Utterance] = deque()
        self.current: Utterance | None = None
        self.current_rate = 0
        self.recent: OrderedDict[str, None] = OrderedDict()
        self.wake = asyncio.Event()
        self.worker = asyncio.ensure_future(self.run())

    def member(self, pid: str) -> dict:
        same = [c for c in self.connections if c.id == pid]
        first = same[0] if same else None
        return {"id": pid, "name": first.name if first else pid, "role": first.role if first else "guest",
                "connections": len(same)}

    def members(self) -> list[dict]:
        return [self.member(pid) for pid in dict.fromkeys(c.id for c in self.connections)]

    def settings(self) -> dict:
        return {"engine": self.engine.id, "voice": f"{self.engine.id}-{self.voice}", "speed": self.speed,
                "language": self.language}

    def broadcast(self, message: dict, skip: Connection | None = None) -> None:
        text = json.dumps(message)
        for connection in self.connections:
            if connection is not skip:
                connection.push(text)

    def publishers(self) -> int:
        return sum(1 for c in self.connections if c.segmenter is not None)

    def configure(self, body: dict) -> dict:
        if body.get("engine") is None and body.get("voice") is None:
            engine, voice = self.engine, self.voice  # e.g. only speed or language changes
        else:
            engine, voice = self.hub.resolve(body.get("engine"), body.get("voice"))
        speed = body.get("speed", self.speed)
        if speed is not None:
            speed = float(speed)
            if not 0.5 <= speed <= 2.0:
                raise ValueError("invalid speed")
        if body.get("language") is not None:
            language = self.hub.resolve_language(engine, body["language"])
        else:  # keep the room's language where the engine has it (older clients send no language)
            language = self.language if self.language in engine.languages else engine.default_language
        self.engine, self.voice, self.speed, self.language = engine, voice, speed, language
        return {"type": "config", **self.settings()}

    def speak(self, utterance_id: str, text: str) -> bool:
        """Queues an utterance; False if the id was seen before."""
        if utterance_id in self.recent:
            return False
        if len(self.pending) >= self.hub.limits.max_pending_utterances:
            raise OverflowError("too many pending utterances")
        self.recent[utterance_id] = None
        while len(self.recent) > self.hub.limits.recent_ids:
            self.recent.popitem(last=False)
        self.pending.append(Utterance(utterance_id, text, self.engine, self.voice, self.speed, self.language))
        self.wake.set()
        return True

    def cancel(self, utterance_id: str | None) -> None:
        for utterance in list(self.pending):
            if utterance_id is None or utterance.id == utterance_id:
                self.pending.remove(utterance)
                self.broadcast({"type": "tts_done", "id": utterance.id, "cancelled": True})
        if self.current and (utterance_id is None or self.current.id == utterance_id):
            self.current.stop.set()

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.pending:
                utterance = self.current = self.pending.popleft()
                engine = utterance.engine
                self.current_rate = engine.sample_rate
                self.broadcast({"type": "tts_start", "id": utterance.id, "engine": engine.id,
                                "voice": f"{engine.id}-{utterance.voice}", "language": utterance.language,
                                "sampleRate": engine.sample_rate})
                chunks: asyncio.Queue = asyncio.Queue()
                done = object()

                def produce(utterance: Utterance = utterance) -> None:
                    try:
                        for chunk in utterance.engine.stream(utterance.text, utterance.voice, utterance.speed,
                                                             utterance.stop, utterance.language):
                            loop.call_soon_threadsafe(chunks.put_nowait, chunk)
                    except Exception as error:
                        loop.call_soon_threadsafe(chunks.put_nowait, error)
                    loop.call_soon_threadsafe(chunks.put_nowait, done)

                loop.run_in_executor(self.hub.tts_pool, produce)
                failure = None
                try:
                    while (item := await chunks.get()) is not done:
                        if isinstance(item, Exception):
                            failure = str(item) or type(item).__name__
                        elif not utterance.stop.is_set():
                            data = frame(KIND_TTS, utterance.id, self.hub.pcm16(item))
                            for connection in self.connections:
                                connection.push(data)
                finally:
                    self.current = None
                if failure is not None:
                    self.broadcast({"type": "tts_error", "id": utterance.id, "code": "synthesis_failed", "message": failure})
                else:
                    self.broadcast({"type": "tts_done", "id": utterance.id, "cancelled": utterance.stop.is_set()})

    def close(self) -> None:
        self.cancel(None)
        self.worker.cancel()


class Hub:
    def __init__(self, *, resolve, pcm16, tts_pool, stt_pool, transcribe, make_segmenter, parse_silence,
                 resolve_language, limits: Limits | None = None, interim_pool=None):
        self.resolve, self.pcm16, self.resolve_language = resolve, pcm16, resolve_language
        self.tts_pool, self.stt_pool, self.transcribe = tts_pool, stt_pool, transcribe
        # Interims decode in a pool of their own, so a final never waits behind one.
        self.interim_pool = interim_pool or stt_pool
        self.make_segmenter, self.parse_silence = make_segmenter, parse_silence
        self.limits = limits or Limits()
        self.rooms: dict[str, Room] = {}
        self.counter = itertools.count(1)

    def connection_count(self) -> int:
        return sum(len(room.connections) for room in self.rooms.values())

    async def handle(self, request: web.Request) -> web.StreamResponse:
        headers = request.headers
        room_id = headers.get("X-Room", "")
        pid = headers.get("X-Participant-Id", "")
        role = headers.get("X-Participant-Role", "")
        name = unquote(headers.get("X-Participant-Name", "")).strip()[:64] or pid
        if not ROOM_PATTERN.match(room_id) or not ID_PATTERN.match(pid) or role not in ("owner", "guest"):
            return http_error(400, "invalid_identity", "missing or invalid X-Room / X-Participant-* headers")
        silence = None
        if "silence" in request.query:
            try:
                silence = self.parse_silence(request.query["silence"])
            except ValueError as error:
                return http_error(400, "invalid_config", str(error))
        room = self.rooms.get(room_id)
        limits = self.limits
        if room is None and len(self.rooms) >= limits.max_rooms:
            return http_error(503, "too_many_rooms", "too many rooms")
        if self.connection_count() >= limits.max_connections or (
            room and len(room.connections) >= limits.max_connections_per_room
        ):
            return http_error(503, "room_full", "room or service full")

        # Larger than the frame limits so oversized frames get an error; above 64 KB aiohttp closes with 1009.
        # timeout: how long a close waits for the peer's close frame (a stalled peer never sends one).
        socket = web.WebSocketResponse(heartbeat=20, max_msg_size=65536, timeout=2)
        await socket.prepare(request)
        if room is None:
            room = self.rooms[room_id] = Room(self, room_id)
        connection = Connection(self, room, socket, pid, name, role)
        connection.transport = request.transport
        connection.silence = silence
        first_of_participant = not any(c.id == pid for c in room.connections)
        room.connections.append(connection)
        sender = asyncio.ensure_future(connection.sender())
        current = room.current
        connection.send_json({
            "type": "welcome", "room": room_id, "you": {**room.member(pid), "connectionId": connection.connection_id}, "members": room.members(),
            "tts": room.settings(),
            "current": {"id": current.id, "engine": current.engine.id, "voice": f"{current.engine.id}-{current.voice}",
                        "language": current.language, "sampleRate": room.current_rate} if current else None,
            "micSampleRate": MIC_RATE, "limits": limits.public(),
        })
        room.broadcast({"type": "member_joined" if first_of_participant else "member_updated",
                        "member": room.member(pid)}, skip=connection)
        try:
            async for message in socket:
                if connection.closed:
                    break
                if message.type == WSMsgType.BINARY:
                    self.on_audio(connection, message.data)
                elif message.type == WSMsgType.TEXT:
                    self.on_text(connection, message.data)
                else:
                    break
        finally:
            if connection.closing is not None:
                await asyncio.wait([connection.closing])  # keeps 1008/1013 instead of aiohttp's default; never raises
            connection.closed = True
            connection.wake.set()
            sender.cancel()
            if connection.watcher is not None:
                connection.watcher.cancel()
            room.connections.remove(connection)
            if connection.talking:
                room.broadcast({"type": "talking", "participant": pid, "on": False})
            if room.connections:
                gone = not any(c.id == pid for c in room.connections)
                room.broadcast({"type": "member_left" if gone else "member_updated", "member": room.member(pid)})
            else:
                room.close()
                del self.rooms[room_id]
        return socket

    def on_text(self, connection: Connection, data: str) -> None:
        room = connection.room
        if len(data) > self.limits.max_text_frame_bytes:
            return connection.error("invalid_message", "message too large")
        try:
            body = json.loads(data)
            kind = body.get("type")
        except (ValueError, AttributeError):
            return connection.error("invalid_json", "invalid JSON")
        if kind == "reset":
            if connection.segmenter is not None:
                speaking = connection.segmenter.speaking
                connection.segmenter.reset()
                if speaking:
                    self.on_speech(connection, "speech_end", None)
            return
        if kind == "vad":
            try:
                connection.silence = self.parse_silence(body.get("silence"))
            except ValueError as error:
                return connection.error("invalid_config", str(error))
            if connection.segmenter is not None:
                connection.segmenter.set_silence(connection.silence)
            return connection.send_json({"type": "vad", "silence": connection.silence})
        if kind not in ("config", "speak", "cancel"):
            return connection.error("invalid_message", "unknown message type")
        if connection.role != "owner":
            return connection.error("forbidden", f"{kind} is for the owner", body.get("id"))
        if kind == "config":
            try:
                room.broadcast(room.configure(body))
            except Exception as error:  # BadRequest from resolve, ValueError
                connection.error("invalid_config", str(error) or "invalid config")
        elif kind == "cancel":
            target = body.get("id")
            room.cancel(str(target) if target is not None else None)
        else:
            utterance_id, text = body.get("id"), body.get("text")
            if not isinstance(utterance_id, str) or not ID_PATTERN.match(utterance_id):
                return connection.error("invalid_id", "id must match [A-Za-z0-9_-]{1,64}")
            if not isinstance(text, str) or not text.strip() or len(text) > self.limits.max_text_chars:
                return connection.error("invalid_text", f"text: 1-{self.limits.max_text_chars} characters",
                                        utterance_id)
            try:
                fresh = room.speak(utterance_id, text.strip())
            except OverflowError as error:
                return connection.error("too_many_pending", str(error), utterance_id)
            connection.send_json({"type": "speak_ack", "id": utterance_id, "duplicate": not fresh})

    def on_audio(self, connection: Connection, data: bytes) -> None:
        room = connection.room
        if len(data) % 2 or len(data) > self.limits.max_mic_frame_bytes:
            return connection.error("invalid_frame", "microphone frames: even length, at most "
                                                     f"{self.limits.max_mic_frame_bytes} bytes")
        if connection.segmenter is None:
            if room.publishers() >= self.limits.max_publishers_per_room:
                return connection.error("too_many_publishers", "too many microphones in this room")
            connection.segmenter = self.make_segmenter(connection.silence)
            connection.watcher = asyncio.ensure_future(self.watch(connection))
        if not connection.allow_mic(len(data) / 2 / MIC_RATE):
            return
        connection.last_audio = time.monotonic()
        relayed = frame(KIND_HUMAN, connection.id, data)
        for other in room.connections:
            if other.id != connection.id:
                other.push_human(relayed)
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        for event, utterance in connection.segmenter.accept(samples):
            self.on_speech(connection, event, utterance)
        self.maybe_interim(connection)

    def maybe_interim(self, connection: Connection) -> None:
        """Decodes the utterance in progress so far, when an interim is due (see the docstring)."""
        segmenter, limits = connection.segmenter, self.limits
        if limits.interim_interval_s <= 0 or not segmenter.speaking or connection.interim_busy:
            return
        heard = segmenter.since_start
        interval = int(limits.interim_interval_s * MIC_RATE)
        if heard < interval or heard > limits.interim_max_s * MIC_RATE or heard - connection.interim_at < interval:
            return
        audio = segmenter.partial()
        if audio is None:
            return
        connection.interim_at = heard
        connection.interim_busy = True
        asyncio.ensure_future(self.decode_interim(connection, audio, segmenter.utterances))

    async def decode_interim(self, connection: Connection, samples: np.ndarray, utterance: int) -> None:
        started = time.monotonic()
        try:
            text = await asyncio.get_running_loop().run_in_executor(self.interim_pool, self.transcribe, samples)
        except Exception as error:
            print(f"room {getattr(connection.room, 'id', '?')}: {connection.id}/{connection.connection_id} interim stt failed: {error}",
                  flush=True)
            return
        finally:
            connection.interim_busy = False
        segmenter = connection.segmenter
        # Only while the same utterance is still in progress: never after its final.
        if segmenter is not None and text and segmenter.speaking and segmenter.utterances == utterance:
            connection.send_json({"type": "interim", "text": text, "ms": round((time.monotonic() - started) * 1000)})

    async def watch(self, connection: Connection) -> None:
        """Ends an utterance whose audio stopped arriving (see Segmenter.flush)."""
        while not connection.closed:
            await asyncio.sleep(0.2)
            idle = time.monotonic() - connection.last_audio
            if connection.segmenter.stalled(idle):
                print(f"room {connection.room.id}: {connection.id}/{connection.connection_id} audio stalled "
                      f"{idle:.1f} s mid-utterance; ending it", flush=True)
                for event, utterance in connection.segmenter.flush():
                    self.on_speech(connection, event, utterance)

    def on_speech(self, connection: Connection, event: str, utterance: np.ndarray | None) -> None:
        connection.send_json({"type": event})
        talking = event == "speech_start"
        if talking:
            connection.interim_at = 0
        if talking != connection.talking:
            connection.talking = talking
            connection.room.broadcast({"type": "talking", "participant": connection.id, "on": talking})
        if event == "speech_end":
            connection.decoding = asyncio.ensure_future(self.decode(connection, utterance, connection.decoding))

    async def decode(self, connection: Connection, samples: np.ndarray | None, previous: asyncio.Future | None) -> None:
        started = time.monotonic()
        text = ""
        failed = False
        if samples is not None:
            try:
                text = await asyncio.get_running_loop().run_in_executor(self.stt_pool, self.transcribe, samples)
            except Exception as error:
                failed = True
                print(f"room {getattr(connection.room, 'id', '?')}: {connection.id}/{connection.connection_id} stt failed: {error}",
                      flush=True)
        if previous is not None:
            try:
                await previous
            except Exception:
                pass
        if connection.closed:
            return
        if failed:
            connection.error("transcription_failed", "transcription failed")
        ms = round((time.monotonic() - started) * 1000) if samples is not None else 0
        connection.send_json({"type": "final", "text": text, "ms": ms})
