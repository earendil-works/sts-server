# AGENTS.md

- This is p2's speech service: `server.py` (HTTP/WebSocket API, auth), `rooms.py` (voice rooms), `engines.py` (TTS engines),
  `segmenter.py` (VAD with pre-roll), `supertonic_helper.py` (vendored, keep close to upstream).
- `server.py`'s docstring is the API specification; update it and README.md together with any API change.
- Never commit tokens, `.env` files, models or generated audio. Models are fetched in the Dockerfile.
- CPU only. Measure first-chunk latency and real-time factor before adding an engine; only real time or better.
- Engines must not burn idle CPU: cap thread pools, disable ONNX Runtime spin-waiting.
- Test: `docker build -t sts-server . && docker run --rm sts-server python test_segmenter.py`, plus a client test
  against a side container for API changes. Heavy work (image builds, tests) runs on a build machine, not on a phone.
- The live service at https://voice.mariozechner.at is switched only when the owner asks.
