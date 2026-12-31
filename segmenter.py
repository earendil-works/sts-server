"""Speech segmentation for /listen: Silero VAD (sherpa-onnx) plus a pre-roll, so quiet first words survive.

sherpa-onnx starts a segment 2 VAD windows + min_speech_duration before the window in which it detects speech
(1024 + 4000 samples = 314 ms at the defaults), and drops older audio. A first word that is too quiet or short to
trigger detection is lost. The segmenter keeps a rolling copy of recent audio and, when speech is detected, extends
the segment so it starts `preroll_ms` before the detection point. Audio sherpa already kept is not duplicated, and
the pre-roll never reaches back into the previous utterance.

If the client stops sending in the middle of an utterance, the server calls flush() after the pause plus a margin
(stalled()), so the utterance still ends on time instead of merging with the next one.

While an utterance is in progress, partial() returns its audio so far (from the same point the pre-roll would
start it), so the room can decode interim text before the utterance ends.

The end-of-speech pause (min_silence_duration) can change per connection with set_silence(). sherpa's detector
cannot be reconfigured, so the segmenter builds a new one at the next point outside an utterance; sample indices stay
continuous through an offset.
"""

import numpy as np
import sherpa_onnx

WINDOW = 512
MIN_SILENCE_S = 0.3
MAX_SILENCE_S = 2.0
STALL_MARGIN_S = 0.3
LOOKBACK = 2 * WINDOW + 2400  # sherpa's own look-back at detection (2 windows + min_speech_duration), for partial()
MAX_PARTIAL_S = 10  # cap buffered partial() audio well above interim_max_s (6 s) so long monologues stay bounded


class Segmenter:
    def __init__(self, config: sherpa_onnx.VadModelConfig, preroll_ms: float):
        self.config = config
        self.sample_rate = config.sample_rate
        self.preroll = int(self.sample_rate * max(0.0, preroll_ms) / 1000)
        self.vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)
        self.keep = self.preroll + self.sample_rate  # rolling history length; must cover sherpa's own look-back
        self.max_partial_samples = MAX_PARTIAL_S * self.sample_rate
        self.next_silence: float | None = None  # pending set_silence(), survives reset()
        self.utterances = 0  # utterances started so far (never reset): tells a stale interim from a current one
        self.reset()

    @property
    def silence(self) -> float:
        return self.config.silero_vad.min_silence_duration

    def set_silence(self, seconds: float) -> None:
        """Pause that ends an utterance, 0.3-2.0 s. Applies from the next utterance on."""
        if not MIN_SILENCE_S <= seconds <= MAX_SILENCE_S:
            raise ValueError(f"silence must be {MIN_SILENCE_S}-{MAX_SILENCE_S} s")
        self.next_silence = seconds

    def apply_silence(self) -> None:
        self.config.silero_vad.min_silence_duration = self.next_silence
        self.next_silence = None
        self.vad = sherpa_onnx.VoiceActivityDetector(self.config, buffer_size_in_seconds=60)
        self.base = self.fed  # the new detector counts from 0

    def reset(self) -> None:
        self.vad.reset()
        self.base = 0  # absolute index of the detector's sample 0
        self.pending = np.zeros(0, dtype=np.float32)
        self._hist_buf = np.zeros(self.keep, dtype=np.float32)
        self._hist_pos = 0  # next write index in circular _hist_buf
        self._hist_len = 0  # valid sample count in _hist_buf (<= self.keep)
        self.history_start = 0  # absolute index of the oldest sample in _hist_buf
        self.fed = 0  # samples given to the VAD since the last reset (absolute index)
        self.speaking = False
        self.snapshot: tuple[int, int, np.ndarray] | None = None  # (detection index, start index, audio)
        self.previous_end = 0
        self.current: list[np.ndarray] | None = None  # the utterance in progress so far, for partial()
        self._current_len = 0
        self.since_start = 0  # samples fed since speech was detected

    def _push_history(self, window: np.ndarray) -> None:
        n = len(window)
        if n == 0 or self.keep == 0:
            return
        if n >= self.keep:
            self._hist_buf[:] = window[-self.keep :]
            self._hist_pos = 0
            self._hist_len = self.keep
            self.history_start = self.fed - self.keep
            return
        end = self._hist_pos + n
        if end <= self.keep:
            self._hist_buf[self._hist_pos : end] = window
        else:
            first = self.keep - self._hist_pos
            self._hist_buf[self._hist_pos :] = window[:first]
            self._hist_buf[: n - first] = window[first:]
        self._hist_pos = end % self.keep
        if self._hist_len + n > self.keep:
            self.history_start += (self._hist_len + n) - self.keep
            self._hist_len = self.keep
        else:
            self._hist_len += n

    def _history_copy(self) -> np.ndarray:
        if self._hist_len == 0:
            return np.zeros(0, dtype=np.float32)
        if self._hist_len < self.keep:
            return self._hist_buf[: self._hist_len].copy()
        if self._hist_pos == 0:
            return self._hist_buf.copy()
        out = np.empty(self.keep, dtype=np.float32)
        tail = self.keep - self._hist_pos
        out[:tail] = self._hist_buf[self._hist_pos :]
        out[tail:] = self._hist_buf[: self._hist_pos]
        return out

    def partial(self) -> np.ndarray | None:
        """The audio of the utterance in progress so far; None outside an utterance."""
        return np.concatenate(self.current) if self.current else None

    def stalled(self, idle_s: float) -> bool:
        """Mid-utterance and no audio for longer than the end-of-speech pause (plus a margin)."""
        return self.speaking and idle_s > self.silence + STALL_MARGIN_S

    def flush(self) -> list[tuple[str, np.ndarray | None]]:
        """Ends the current utterance as if silence had arrived. For clients that stop sending mid-utterance (a
        gated or muted microphone): without it the utterance would only end, merged with whatever comes next,
        once audio flows again."""
        events: list[tuple[str, np.ndarray | None]] = []
        step = np.zeros(self.sample_rate // 10, dtype=np.float32)
        # Silero's speech probability decays over a few windows, then the pause must pass: at most pause + 1 s.
        for _ in range(int((self.silence + 1.0) * 10)):
            events += self.accept(step)
            if not self.speaking:
                break
        return events

    def accept(self, samples: np.ndarray) -> list[tuple[str, np.ndarray | None]]:
        """Feeds 16 kHz float32 audio. Returns events: ("speech_start", None) and ("speech_end", utterance)."""
        events: list[tuple[str, np.ndarray | None]] = []
        incoming = samples.astype(np.float32, copy=False)
        if len(incoming) == 0:
            return events
        buf = incoming if len(self.pending) == 0 else np.concatenate([self.pending, incoming])
        offset = 0
        total = len(buf)
        while total - offset >= WINDOW:
            window = buf[offset : offset + WINDOW]
            offset += WINDOW
            if self.next_silence is not None and not self.speaking:
                self.apply_silence()
            self.vad.accept_waveform(window)
            self.fed += WINDOW
            self._push_history(window)
            if self.speaking and self.current is not None:
                if self._current_len < self.max_partial_samples:
                    self.current.append(window.copy())
                    self._current_len += WINDOW
                self.since_start += WINDOW
            if self.vad.is_speech_detected() and not self.speaking:
                self.speaking = True
                self.utterances += 1
                hist = self._history_copy()
                self.snapshot = (self.fed, self.history_start, hist)
                begin = max(self.fed - self.preroll - LOOKBACK, self.history_start, self.previous_end)
                head = hist[begin - self.history_start :].copy()
                self.current = [head]
                self._current_len = len(head)
                self.since_start = 0
                events.append(("speech_start", None))
            while not self.vad.empty():
                segment = self.vad.front
                start = self.base + segment.start
                audio = np.array(segment.samples, dtype=np.float32)
                self.vad.pop()
                self.speaking = False
                self.current = None
                self._current_len = 0
                events.append(("speech_end", self.extend(start, audio)))
                self.previous_end = start + len(audio)
        self.pending = buf[offset:].copy() if offset < total else np.zeros(0, dtype=np.float32)
        return events

    def extend(self, start: int, audio: np.ndarray) -> np.ndarray:
        snapshot, self.snapshot = self.snapshot, None
        if snapshot is None or self.preroll == 0:
            return audio
        detected, snap_start, snap = snapshot
        if not snap_start <= start <= snap_start + len(snap):
            return audio  # a continuation after sherpa split a long utterance
        begin = max(detected - self.preroll, snap_start, self.previous_end)
        if begin >= start:
            return audio
        return np.concatenate([snap[begin - snap_start : start - snap_start], audio])
