"""p2 speech service: speech to text (Silero VAD + Parakeet TDT 0.6B v3) and text to speech (Supertonic 3), on CPU.

GET  /health             -> {"ok": true}
GET  /voices             -> {"voices": [...], "default": "F1"}
POST /speak              {"text", "voice"?, "speed"?} -> audio/wav (16-bit mono)
WS   /listen             binary frames: 16 kHz mono PCM16LE microphone audio; text frames: {"type": "reset"}
                         replies: {"type": "ready"}, {"type": "speech_start"}, {"type": "speech_end"},
                         {"type": "final", "text", "ms"}

Every request needs `Authorization: Bearer $VOICE_TOKEN`. p2's voice plugin is the only client: browsers reach this
service through p2, which signs them in.
"""

import asyncio
import hmac
import io
import json
import os
import time
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import sherpa_onnx
from aiohttp import WSMsgType, web

from supertonic_helper import load_text_to_speech, load_voice_style

MODELS = os.environ.get("VOICE_MODELS", "/models")
TOKEN = os.environ["VOICE_TOKEN"]
SAMPLE_RATE = 16000
VAD_WINDOW = 512
MAX_TEXT = 2000
TTS_STEPS = int(os.environ.get("VOICE_TTS_STEPS", "5"))
DEFAULT_VOICE = os.environ.get("VOICE_DEFAULT", "F1")

parakeet = f"{MODELS}/parakeet"
recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=f"{parakeet}/encoder.int8.onnx",
    decoder=f"{parakeet}/decoder.int8.onnx",
    joiner=f"{parakeet}/joiner.int8.onnx",
    tokens=f"{parakeet}/tokens.txt",
    num_threads=4,
    model_type="nemo_transducer",
)
tts = load_text_to_speech(f"{MODELS}/supertonic3/onnx")
styles = {
    name[: -len(".json")]: load_voice_style([f"{MODELS}/supertonic3/voice_styles/{name}"])
    for name in sorted(os.listdir(f"{MODELS}/supertonic3/voice_styles"))
    if name.endswith(".json")
}
# Decoding and synthesis block: they run here, off the event loop. Two workers: one utterance can be decoded while a
# sentence is synthesized.
pool = ThreadPoolExecutor(max_workers=2)


def vad_config() -> sherpa_onnx.VadModelConfig:
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = f"{MODELS}/silero_vad.onnx"
    config.silero_vad.threshold = float(os.environ.get("VOICE_VAD_THRESHOLD", "0.5"))
    config.silero_vad.min_silence_duration = float(os.environ.get("VOICE_VAD_SILENCE", "0.6"))
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = 30
    config.silero_vad.window_size = VAD_WINDOW
    config.sample_rate = SAMPLE_RATE
    config.num_threads = 1
    return config


def authorized(request: web.Request) -> bool:
    header = request.headers.get("Authorization", "")
    return hmac.compare_digest(header.encode(), f"Bearer {TOKEN}".encode())


def transcribe(samples: np.ndarray) -> str:
    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, samples)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()


def synthesize(text: str, voice: str, speed: float) -> bytes:
    wav, duration = tts(text, "en", styles[voice], TTS_STEPS, speed)
    audio = wav[0, : int(tts.sample_rate * duration[0].item())]
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(tts.sample_rate)
        file.writeframes(pcm)
    return out.getvalue()


@web.middleware
async def auth(request: web.Request, handler):
    if request.path != "/health" and not authorized(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    return await handler(request)


async def health(_request: web.Request) -> web.Response:
    return web.json_response({"ok": True})


async def voices(_request: web.Request) -> web.Response:
    return web.json_response({"voices": list(styles), "default": DEFAULT_VOICE})


async def speak(request: web.Request) -> web.Response:
    try:
        body = await request.json()
        text = str(body["text"]).strip()
        voice = str(body.get("voice") or DEFAULT_VOICE)
        speed = float(body.get("speed") or 1.05)
    except (ValueError, KeyError, TypeError):
        return web.json_response({"error": "expected {text, voice?, speed?}"}, status=400)
    if not text or len(text) > MAX_TEXT or voice not in styles or not 0.5 <= speed <= 2.0:
        return web.json_response({"error": "invalid text, voice or speed"}, status=400)
    started = time.monotonic()
    audio = await asyncio.get_running_loop().run_in_executor(pool, synthesize, text, voice, speed)
    return web.Response(
        body=audio,
        content_type="audio/wav",
        headers={"X-Synthesis-Ms": str(round((time.monotonic() - started) * 1000))},
    )


async def listen(request: web.Request) -> web.WebSocketResponse:
    socket = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
    await socket.prepare(request)
    vad = sherpa_onnx.VoiceActivityDetector(vad_config(), buffer_size_in_seconds=60)
    pending = np.zeros(0, dtype=np.float32)
    speaking = False
    loop = asyncio.get_running_loop()
    # Finals go out in utterance order even when a later one decodes faster.
    decoding: asyncio.Future | None = None

    async def decode(samples: np.ndarray, previous: asyncio.Future | None) -> None:
        started = time.monotonic()
        text = await loop.run_in_executor(pool, transcribe, samples)
        if previous is not None:
            await previous
        if not socket.closed:
            ms = round((time.monotonic() - started) * 1000)
            await socket.send_json({"type": "final", "text": text, "ms": ms})

    await socket.send_json({"type": "ready", "sampleRate": SAMPLE_RATE})
    async for message in socket:
        if message.type == WSMsgType.TEXT:
            if json.loads(message.data).get("type") == "reset":
                vad.reset()
                pending = np.zeros(0, dtype=np.float32)
                if speaking:
                    speaking = False
                    await socket.send_json({"type": "speech_end"})
            continue
        if message.type != WSMsgType.BINARY:
            break
        samples = np.frombuffer(message.data, dtype="<i2").astype(np.float32) / 32768.0
        pending = np.concatenate([pending, samples])
        while len(pending) >= VAD_WINDOW:
            vad.accept_waveform(pending[:VAD_WINDOW])
            pending = pending[VAD_WINDOW:]
            if vad.is_speech_detected() and not speaking:
                speaking = True
                await socket.send_json({"type": "speech_start"})
            while not vad.empty():
                segment = np.array(vad.front.samples, dtype=np.float32)
                vad.pop()
                speaking = False
                await socket.send_json({"type": "speech_end"})
                decoding = asyncio.ensure_future(decode(segment, decoding))
    return socket


app = web.Application(middlewares=[auth], client_max_size=64 * 1024)
app.add_routes(
    [
        web.get("/health", health),
        web.get("/voices", voices),
        web.post("/speak", speak),
        web.get("/listen", listen),
    ]
)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
