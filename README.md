# sts-server

Speech service for p2's and Pi Roam's voice mode. It runs on
CPU only: speech to text with Silero VAD and Parakeet TDT 0.6B v3, and text to speech with selectable engines that
stream audio while they generate. One Python process (aiohttp), one Docker image, models baked in at build time.

| Engine | Id | Voices | Streams | First audio (i9-13900) | Real-time factor |
|---|---|---|---|---|---|
| Supertonic 3 (default) | `supertonic` | F1-F5, M1-M5; 31 languages | one chunk per sentence | ~220 ms | 0.11 |
| Kyutai Pocket TTS | `pocket` | 21 English voices | ~80 ms chunks | ~50-80 ms | 0.17 |
| Kokoro 82M v1.0 | `kokoro` | 12 US/UK voices | one chunk per sentence | ~160-250 ms | 0.15 |

Rejected after benchmarks on the same CPU: NeuTTS Air (real-time factor 0.9-1.2, 1.5-3 s to the first chunk) and
Qwen3-TTS 0.6B through qwen3-tts.cpp (slower than real time on CPU).

## API

Every request needs `Authorization: Bearer $VOICE_TOKEN` (on WebSocket upgrades too), except `GET /health`.
`server.py`'s docstring is the authoritative specification.

- `GET /health` -> `{"ok": true}`
- `GET /voices` -> `{"engines": [{"id", "name", "streaming", "sampleRate", "voices": [{"id", "name"}],
  "languages": [{"id", "name"}], "defaultLanguage"}], "default": {"engine", "voice", "language"}}`. Languages are
  ISO 639-1 codes with their own names (`{"id": "de", "name": "Deutsch"}`): Supertonic has 31 (English first), Pocket
  TTS and Kokoro only `en`; every engine's `defaultLanguage` is `en`. Voice ids are `<engine>-<voice>` (`supertonic-F1`, `pocket-alba`,
  `kokoro-af_heart`) and match `[A-Za-z0-9_-]{1,32}`; each engine lists its default voice first.
- `POST /speak` `{"text", "engine"?, "voice"?, "speed"?, "language"?}` -> `audio/wav` (16-bit mono, the engine's sample rate) of
  the whole text. `voice` is a voice id; `engine`, if also given, must match it. `speed` 0.5-2.0 (Pocket ignores it). `language` must be one of the engine's
  (default: its `defaultLanguage`); an unknown one is a 400.
- `WS /speak/stream`, the primary speech interface:
  - client: `{"type": "speak", "id", "text", "engine"?, "voice"?, "speed"?, "language"?}`, `{"type": "cancel", "id"?}` (no id:
    everything). `id` is `[A-Za-z0-9_-]{1,64}`, unique among the client's pending requests.
  - server: `{"type": "ready"}`; per request `{"type": "start", "id", "engine", "voice", "language", "sampleRate"}`, binary
    audio chunks, then `{"type": "done", "id", "cancelled", "firstChunkMs", "ms", "audioMs"}`, or
    `{"type": "error", "id"?, "error"}` instead of done.
  - binary chunk: 1 byte n (id length), n bytes id (ASCII), 16-bit little-endian mono PCM at the request's
    `sampleRate`. The PCM may start at an odd offset; copy it before viewing it as `Int16Array`.
  - Requests run in order, one at a time per socket, as fast as the engine generates. A cancelled request gets
    `done` with `cancelled: true` and no further chunks.
- `WS /listen[?silence=<s>]`: binary frames of 16 kHz mono PCM16LE microphone audio; text frames
  `{"type": "reset"}` and `{"type": "vad", "silence": <s>}`; replies `{"type": "ready", "sampleRate", "silence"}`,
  `{"type": "speech_start"}`, `{"type": "speech_end"}`, `{"type": "final", "text", "ms"}`. Utterances keep 750 ms of
  audio before the detected speech start. If a client stops sending in the middle of an utterance (a gated or muted
  microphone), the utterance ends anyway once no audio has arrived for the pause plus 0.3 s; otherwise it would end
  only when audio flows again, merged with what comes next. Same on `/room`.
- End-of-speech pause, per connection on `/listen` and `/room`: `{"type": "vad", "silence": <seconds>}` (0.3-2.0)
  sets how long a pause ends an utterance, from the connection's next utterance on (an utterance in progress keeps
  the old value). Reply `{"type": "vad", "silence"}`; out of range or not a number:
  `{"type": "error", "code": "invalid_config", "message"}`. `?silence=<seconds>` sets it at connect (invalid: HTTP 400
  `{"code": "invalid_config", "message"}`). Default: `VOICE_VAD_SILENCE` (0.8).

- `WS /room`: voice rooms, see below.

## Trust

Only p2 holds `VOICE_TOKEN`; browsers never talk to this service directly. Every request must carry the Bearer token,
and on `/room` the identity headers (`X-Room`, `X-Participant-Id`, `X-Participant-Name`, `X-Participant-Role`) are
trusted only because of it: p2 strips any such headers a browser sends and sets them after authenticating the user.
Anyone holding the token can claim any identity, so it must never reach a browser.

## Voice rooms (`WS /room`)

One owner-controlled speech producer, many listeners, and people talking to each other, relayed over WebSockets
(no WebRTC, nothing recorded). `rooms.py`'s docstring is the full specification.

- Identity from p2 on the upgrade: `X-Room: p2-<session>-<conversation>` (`^p2-[A-Za-z0-9_-]{3,160}$`),
  `X-Participant-Id` (`[A-Za-z0-9_-]{1,64}`, shared by an owner's tabs), `X-Participant-Name` (percent-encoded),
  `X-Participant-Role: owner|guest`. p2 rejects view-only guests before connecting. Any participant may create a room
  (with the service's default voice); a room disappears with its last connection.
- Owner only: `{"type": "config", engine?, voice?, speed?, language?}` (omitted engine and voice keep the room's;
  an omitted language keeps the room's if the engine has it, else the engine's default; `config`, `welcome.tts`,
  `welcome.current` and `tts_start` carry `language`), `{"type": "speak", id, text}` (stable utterance id;
  repeats from other tabs or retries are acknowledged as duplicates and not spoken again), `{"type": "cancel", id?}`.
- Agent speech is synthesized once and sent to every connection (`tts_start`, binary chunks, `tts_done`). Late joiners
  get the current utterance in `welcome` and its remaining chunks.
- Microphones: clients send 16 kHz PCM16 frames as on `/listen`. Each publishing connection has its own VAD and
  Parakeet; `speech_start`/`speech_end`/`final` go only to it (p2 posts finals as attributed chat messages), and
  everyone gets `talking` events. While an utterance is in progress the speaker also gets
  `{"type": "interim", "text", "ms"}`: its audio so far decoded every `VOICE_INTERIM_MS` (400; 0 turns it off) over its
  first `VOICE_INTERIM_MAX_S` (6) seconds, one decode at a time in a thread of its own, only when not empty and never
  after the final. p2 uses it to stop the agent as soon as real words are heard, not on noise. The audio is relayed to all other participants, never back to the speaker's tabs.
- Binary frames from the service: `kind u8, n u8, id, [pad to even], PCM16LE`; kind 1 = agent speech (id = utterance
  id, rate from `tts_start`), kind 2 = human (id = participant id, 16 kHz). Streams are not mixed: clients play each id
  on its own schedule.
- Errors: `{"type": "error", "code", "message", "id"?}`; rejected upgrades return HTTP 400/503 `{"code", "message"}`.
- Limits: 32 rooms, 16 connections per room, 128 in total, 8 microphones per room, 32 pending utterances, mic frames up
  to 16000 bytes at real time plus a 2 s burst (excess dropped, 10 s excess closes with 1008). Each connection has its
  own outgoing queue: relayed human audio beyond 1 s is dropped oldest first; agent speech and events are never
  dropped, but a backlog over 4 MB or a send stalled for 10 s closes the connection (1013, or a TCP reset if even the
  close frame cannot be sent).

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `VOICE_TOKEN` | required | Bearer token |
| `VOICE_ENGINES` | `supertonic,pocket,kokoro` | engines to load |
| `VOICE_DEFAULT_ENGINE`, `VOICE_DEFAULT` | `supertonic`, its default voice | service default (voice as a bare name) |
| `VOICE_TTS_THREADS` | `8` | ONNX Runtime threads per Supertonic/Kokoro session (no spin-waiting) |
| `VOICE_POCKET_THREADS` | `2` | PyTorch threads for Pocket TTS |
| `VOICE_TTS_STEPS` | `5` | Supertonic denoising steps |
| `VOICE_VAD_THRESHOLD` | `0.5` | Silero speech threshold |
| `VOICE_VAD_SILENCE` | `0.8` | seconds of silence that end an utterance (clients may override: `vad` message) |
| `VOICE_VAD_PREROLL_MS` | `750` | audio kept before the detected speech start |
| `VOICE_VAD_MIN_SPEECH` | `0.15` | seconds of speech before Silero reports it (shorter: shorter words count) |
| `VOICE_ROOM_MAX_ROOMS`, `VOICE_ROOM_MAX_CONNECTIONS`, `VOICE_ROOM_MAX_TOTAL_CONNECTIONS`, `VOICE_ROOM_MAX_PUBLISHERS`, `VOICE_ROOM_MAX_PENDING` | 32, 16, 128, 8, 32 | room limits |
| `VOICE_ROOM_HUMAN_QUEUE_S`, `VOICE_ROOM_MAX_BACKLOG_BYTES`, `VOICE_ROOM_SEND_TIMEOUT_S` | 1.0, 4194304, 10 | per-connection backpressure |
| `PORT` | `8000` | listen port |

## Build, test, deploy

```sh
docker build -t sts-server .
docker run --rm sts-server python test_segmenter.py   # VAD pre-roll test
docker run --rm -e VOICE_TOKEN=... -p 127.0.0.1:8011:8000 sts-server
```

The image is about 3.8 GB (PyTorch CPU for Pocket TTS, models included) and needs no network at runtime.

To run it for good, keep the token in an `.env` file (never committed) and start it with Docker Compose behind an https
reverse proxy (Caddy, nginx, Traefik):

```sh
echo "VOICE_TOKEN=$(openssl rand -hex 32)" > .env
cat > docker-compose.yml <<'YAML'
services:
  speech:
    image: sts-server
    restart: unless-stopped
    env_file: .env
    ports:
      - "127.0.0.1:8000:8000"
YAML
docker compose up -d
curl -s http://127.0.0.1:8000/health   # {"ok": true}
```

Then route your domain to it (Caddy: `voice.example.com { reverse_proxy 127.0.0.1:8000 }`). Browsers never reach the
service directly: the voice mode's server (p2, or Pi Roam's voice plugin) holds the token and proxies it for its signed-in
people.

## Model and code licenses

This repository's code is MIT licensed (`LICENSE`), but for `supertonic_helper.py`, vendored under its own MIT
license. Models are downloaded during the image build and are not part of this repository.

- Supertonic 3 (Supertone): model under OpenRAIL; `supertonic_helper.py` is vendored from
  [supertone-inc/supertonic](https://github.com/supertone-inc/supertonic) (MIT).
- Pocket TTS (Kyutai), `kyutai/pocket-tts-without-voice-cloning`: CC BY 4.0; package `pocket-tts` (MIT). Voice
  prompts come from [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices) with per-dataset licenses (VCTK and
  voice-zero CC BY 4.0, voice donations CC0, Expresso and EARS voices such as `cosette` and `jean` CC BY-NC 4.0).
- Kokoro 82M v1.0 (hexgrad): Apache 2.0; ONNX export and `kokoro-onnx` by thewh1teagle (MIT).
- Parakeet TDT 0.6B v3 (NVIDIA), int8 export by sherpa-onnx: CC BY 4.0.
- Silero VAD: MIT. sherpa-onnx: Apache 2.0.
