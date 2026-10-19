"""Deterministic tests for segmenter.py. Run in the image: docker run --rm sts-server python test_segmenter.py

Pre-roll test:
Builds 16 kHz audio: 1.5 s of silence, a quiet word (-30 dB, too quiet to trigger Silero), a 150 ms pause, a
normal sentence, 2 s of silence (Supertonic 3 voice F1, fixed seed). Without pre-roll Parakeet misses the first word;
with 750 ms the utterance reaches back past its onset, is a contiguous slice of the input (no duplicated samples),
and Parakeet hears the first word.

Stall test: a short word after which the client stops sending ends alone through flush(), not merged with the next.

End-of-speech pause test: three sentences separated by 1.0 s pauses. The default 0.8 s splits at every pause, 1.5 s
keeps one utterance, and set_silence(1.5) during the first sentence applies from the next utterance on.
"""

import os
import sys

import numpy as np

os.environ.setdefault("VOICE_ENGINES", "supertonic")
os.environ.setdefault("VOICE_TOKEN", "test")
import sherpa_onnx  # noqa: E402

from engines import Supertonic  # noqa: E402
from segmenter import Segmenter  # noqa: E402

SR = 16000
MODELS = os.environ.get("VOICE_MODELS", "/models")


def config() -> sherpa_onnx.VadModelConfig:
    c = sherpa_onnx.VadModelConfig()
    c.silero_vad.model = f"{MODELS}/silero_vad.onnx"
    c.silero_vad.threshold = 0.5
    c.silero_vad.min_silence_duration = 0.8
    c.silero_vad.min_speech_duration = 0.15
    c.silero_vad.max_speech_duration = 30
    c.silero_vad.window_size = 512
    c.sample_rate = SR
    c.num_threads = 1
    return c


def resample(audio: np.ndarray, rate: int) -> np.ndarray:
    positions = np.arange(int(len(audio) * SR / rate)) * rate / SR
    return np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)


def trim(audio: np.ndarray) -> np.ndarray:
    loud = np.flatnonzero(np.abs(audio) > 0.01)
    return audio[loud[0] : loud[-1] + 1]


def run(audio: np.ndarray, preroll_ms: float, silence: float | None = None,
        change: tuple[int, float] | None = None) -> list[np.ndarray]:
    segmenter = Segmenter(config(), preroll_ms)
    if silence is not None:
        segmenter.set_silence(silence)
    utterances = []
    for offset in range(0, len(audio), 1600):  # 100 ms frames, like the browser
        if change and offset == change[0]:
            assert segmenter.speaking, "the change should arrive mid-utterance"
            segmenter.set_silence(change[1])
        utterances += [u for event, u in segmenter.accept(audio[offset : offset + 1600]) if u is not None]
    return utterances


def locate(audio: np.ndarray, u: np.ndarray) -> int:
    """Start of u in audio; u must be a contiguous slice (no duplicated or missing samples)."""
    head = u[:1024]
    candidates = np.flatnonzero(np.abs(audio[: len(audio) - len(u) + 1] - head[0]) < 1e-7)
    for start in candidates:
        if np.array_equal(audio[start : start + len(u)], u):
            return int(start)
    raise AssertionError("utterance is not a contiguous slice of the input")


def pause_test(tts: Supertonic) -> None:
    rng = np.random.default_rng(2)
    say = lambda text: trim(resample(tts.sentence(text, "F1", 1.05, "en"), tts.sample_rate))
    a, b, c = say("Open the settings page."), say("Then pick a voice."), say("Save it when you are done.")
    pause = np.zeros(SR)  # 1.0 s
    audio = np.concatenate([np.zeros(SR), a, pause, b, pause, c, np.zeros(2 * SR)]).astype(np.float32)
    audio += rng.normal(0, 0.0005, len(audio)).astype(np.float32)
    starts = [SR, SR + len(a) + SR, SR + len(a) + SR + len(b) + SR]
    for silence, expected in ((None, 3), (0.8, 3), (1.5, 1)):
        utterances = run(audio, 750, silence)
        positions = [locate(audio, u) for u in utterances]
        print(f"silence {silence or 'default'}: {len(utterances)} utterances at "
              f"{[round(p / SR, 2) for p in positions]} s")
        assert len(utterances) == expected, f"silence {silence}: {len(utterances)} utterances, expected {expected}"
    mid_a = (SR + len(a) // 2) // 1600 * 1600
    utterances = run(audio, 750, None, (mid_a, 1.5))
    positions = [locate(audio, u) for u in utterances]
    print(f"set_silence(1.5) mid-sentence: {len(utterances)} utterances at {[round(p / SR, 2) for p in positions]} s")
    assert len(utterances) == 2, f"{len(utterances)} utterances, expected [a] [b + c]"
    first, second = positions
    assert first <= starts[0] < first + len(utterances[0]) < starts[1], "first utterance should be sentence a"
    assert second <= starts[1] and second + len(utterances[1]) > starts[2] + len(c) // 2, "b and c should be one"
    for bad in (0.2, 2.5, float("nan")):
        try:
            Segmenter(config(), 750).set_silence(bad)
            raise AssertionError(f"accepted silence {bad}")
        except ValueError:
            pass
    print("pause ok")


def stall_test(tts: Supertonic) -> None:
    """A short word, then the client stops sending: flush() ends it alone; the next word is its own utterance."""
    rng = np.random.default_rng(4)
    okay = trim(resample(tts.sentence("Okay.", "M1", 1.05, "en"), tts.sample_rate))
    later = trim(resample(tts.sentence("Deploy it.", "M1", 1.05, "en"), tts.sample_rate))
    first = (np.concatenate([np.zeros(SR // 2), okay]) + rng.normal(0, 0.0005, SR // 2 + len(okay))).astype(np.float32)
    segmenter = Segmenter(config(), 750)
    utterances = [u for e, u in segmenter.accept(first) if u is not None]
    assert segmenter.speaking and not utterances, "the word should be in progress when audio stops"
    assert not segmenter.stalled(0.5) and segmenter.stalled(1.2), "stalled after the 0.8 s pause plus margin"
    utterances = [u for e, u in segmenter.flush() if u is not None]
    assert len(utterances) == 1 and not segmenter.speaking, "flush should end the utterance"
    rest = np.concatenate([later, np.zeros(2 * SR)]).astype(np.float32)
    second = [u for e, u in segmenter.accept(rest) if u is not None]
    assert len(second) == 1, f"{len(second)} utterances after the stall"
    from server import transcribe  # noqa: E402

    heard = [transcribe(u) for u in utterances + second]
    print(f"stall: flushed {heard[0]!r} alone, then {heard[1]!r}")
    assert heard[0].lower().startswith("okay") and "deploy" not in heard[0].lower(), heard
    print("stall ok")


def main() -> int:
    np.random.seed(7)
    tts = Supertonic()
    word = trim(resample(tts.sentence("Okay.", "F1", 1.05, "en"), tts.sample_rate)) * 0.03  # about -30 dB
    rest = trim(resample(tts.sentence("Deploy the voice service to slayer now.", "F1", 1.05, "en"), tts.sample_rate))
    rng = np.random.default_rng(1)
    parts = [np.zeros(int(1.5 * SR)), word, np.zeros(int(0.15 * SR)), rest, np.zeros(2 * SR)]
    audio = np.concatenate(parts).astype(np.float32)
    audio += rng.normal(0, 0.0005, len(audio)).astype(np.float32)  # faint noise floor
    onset = int(1.5 * SR)

    from server import transcribe  # noqa: E402  (loads Parakeet)

    results = {}
    for preroll in (0, 750):
        utterances = run(audio, preroll)
        assert len(utterances) == 1, f"preroll {preroll}: {len(utterances)} utterances"
        u = utterances[0]
        # Locate the utterance in the input to get its start; it must be a contiguous slice (no duplicates).
        start = int(np.argmin([np.abs(audio[s : s + 4000] - u[:4000]).sum() for s in range(0, onset + SR)]))
        assert np.allclose(audio[start : start + len(u)], u, atol=1e-6), f"preroll {preroll}: not contiguous"
        text = transcribe(u)
        results[preroll] = (start, len(u), text)
        print(f"preroll {preroll:4d} ms: begins {(onset - start) * 1000 / SR:+5.0f} ms before the quiet word (negative: after its onset), "
              f"{len(u) / SR:.2f} s, heard: {text!r}")
    start0, _, text0 = results[0]
    assert not text0.lower().startswith("okay"), "test audio too loud: sherpa alone kept the first word"
    start750, _, text750 = results[750]
    assert start750 <= onset, "pre-roll did not reach the first word"
    assert start0 - start750 > 0, "pre-roll added nothing"
    assert text750.lower().startswith("okay"), f"first word missing: {text750!r}"
    print("pre-roll ok")
    pause_test(tts)
    stall_test(tts)
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
