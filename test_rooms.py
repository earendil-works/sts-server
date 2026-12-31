"""Unit tests for rooms.py STT decode error recovery and reset turn closing."""

import asyncio
import concurrent.futures
import json
import sys
import threading
import types
import unittest

if "numpy" not in sys.modules:
    numpy_stub = types.ModuleType("numpy")
    numpy_stub.ndarray = list
    sys.modules["numpy"] = numpy_stub

if "aiohttp" not in sys.modules:
    aiohttp_stub = types.ModuleType("aiohttp")

    class WSCloseCode:
        TRY_AGAIN_LATER = 1013
        POLICY_VIOLATION = 1008
        MESSAGE_TOO_BIG = 1009

    class WSMsgType:
        BINARY = 1
        TEXT = 2

    aiohttp_stub.WSCloseCode = WSCloseCode
    aiohttp_stub.WSMsgType = WSMsgType
    aiohttp_stub.web = types.SimpleNamespace(Request=object, WebSocketResponse=object)
    sys.modules["aiohttp"] = aiohttp_stub

from rooms import Connection, Hub, Limits, Room


class DummyEngine:
    id = "dummy"
    default_language = "en"
    languages = ("en",)


class DummySegmenter:
    def __init__(self, speaking: bool = False, utterances: int = 1) -> None:
        self.speaking = speaking
        self.utterances = utterances

    def reset(self) -> None:
        self.speaking = False


def make_hub_room_conn(transcribe):
    tts_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    stt_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    interim_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    hub = Hub(
        resolve=lambda engine, voice: (DummyEngine(), "v1"),
        pcm16=lambda audio: b"",
        tts_pool=tts_pool,
        stt_pool=stt_pool,
        interim_pool=interim_pool,
        transcribe=transcribe,
        make_segmenter=lambda silence: DummySegmenter(),
        parse_silence=lambda v: 0.8,
        resolve_language=lambda engine, lang: lang or "en",
        limits=Limits(),
    )
    room = Room(hub, "p2-test-room")
    conn = Connection(hub, room, None, "p1", "Test", "owner")
    room.connections.append(conn)
    return hub, room, conn, (tts_pool, stt_pool, interim_pool)


def sent_messages(conn: Connection) -> list[dict]:
    return [json.loads(item) for _, item in conn.main if isinstance(item, str)]


class RoomSttRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_stt_decode_does_not_break_subsequent_turns(self) -> None:
        calls = 0

        def flaky_transcribe(samples):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient stt crash")
            return "second turn works"

        hub, room, conn, pools = make_hub_room_conn(flaky_transcribe)
        try:
            hub.on_speech(conn, "speech_start", None)
            hub.on_speech(conn, "speech_end", [0.1, 0.2])
            first_task = conn.decoding
            assert first_task is not None

            hub.on_speech(conn, "speech_start", None)
            hub.on_speech(conn, "speech_end", [0.3, 0.4])
            second_task = conn.decoding
            assert second_task is not None

            await asyncio.gather(first_task, second_task)

            msgs = sent_messages(conn)
            errors = [m for m in msgs if m.get("type") == "error"]
            finals = [m for m in msgs if m.get("type") == "final"]
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0]["code"], "transcription_failed")
            self.assertEqual([f["text"] for f in finals], ["", "second turn works"])
        finally:
            room.close()
            for pool in pools:
                pool.shutdown(wait=True)

    async def test_reset_during_speech_emits_ordered_empty_final(self) -> None:
        release_first = threading.Event()

        def blocking_transcribe(samples):
            release_first.wait(timeout=2.0)
            return "first turn"

        hub, room, conn, pools = make_hub_room_conn(blocking_transcribe)
        try:
            conn.segmenter = DummySegmenter(speaking=True, utterances=2)
            hub.on_speech(conn, "speech_start", None)
            hub.on_speech(conn, "speech_end", [0.1, 0.2])
            first_task = conn.decoding
            assert first_task is not None

            conn.segmenter.speaking = True
            hub.on_speech(conn, "speech_start", None)
            hub.on_text(conn, json.dumps({"type": "reset"}))
            reset_task = conn.decoding
            assert reset_task is not None
            self.assertFalse(conn.segmenter.speaking)

            await asyncio.sleep(0.02)
            self.assertFalse(reset_task.done())
            release_first.set()
            await asyncio.gather(first_task, reset_task)

            finals = [m for m in sent_messages(conn) if m.get("type") == "final"]
            self.assertEqual([f["text"] for f in finals], ["first turn", ""])
            self.assertEqual(finals[1]["ms"], 0)
        finally:
            release_first.set()
            room.close()
            for pool in pools:
                pool.shutdown(wait=True)

    async def test_failed_interim_decode_resets_busy_without_raising(self) -> None:
        def broken_transcribe(samples):
            raise RuntimeError("interim boom")

        hub, room, conn, pools = make_hub_room_conn(broken_transcribe)
        try:
            conn.segmenter = DummySegmenter(speaking=True, utterances=1)
            conn.interim_busy = True
            await hub.decode_interim(conn, [0.1], 1)
            self.assertFalse(conn.interim_busy)
            self.assertEqual(sent_messages(conn), [])
        finally:
            room.close()
            for pool in pools:
                pool.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
