"""
Audio playback: Karplus-Strong string synthesis, metronome, and tab player.
"""

import threading
import numpy as np

try:
    import sounddevice as sd
    HAS_SD = True
except ImportError:
    HAS_SD = False

SAMPLE_RATE = 44100

# Per-instrument string character
# decay: sustain length, brightness: high-freq content, body_gain: resonance
STRING_PROFILES = {
    "guitar":  {"decay": 0.996, "brightness": 0.42, "body_hz": 110, "body_gain": 0.05},
    "ukulele": {"decay": 0.992, "brightness": 0.50, "body_hz": 260, "body_gain": 0.04},
}


def _require_sd():
    if not HAS_SD:
        raise ImportError(
            "sounddevice is required for audio playback.\n"
            "Install it with:  pip install sounddevice"
        )


def midi_to_freq(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12.0)


def karplus_strong(freq: float, duration: float, decay: float = 0.996,
                   brightness: float = 0.5, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a plucked string via Karplus-Strong (sample-accurate loop)."""
    n = int(sr * duration)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    period = max(int(round(sr / freq)), 2)

    # Seed with band-limited noise: white noise smoothed once to kill harsh top end
    noise = np.random.uniform(-0.5, 0.5, period)
    noise -= np.mean(noise)  # remove DC offset
    # Simple 2-tap low-pass on initial excitation
    smoothed = np.empty_like(noise)
    smoothed[0] = 0.5 * (noise[0] + noise[-1])
    smoothed[1:] = 0.5 * (noise[1:] + noise[:-1])
    # Blend raw and smoothed by brightness (1.0 = all raw = bright)
    buf = brightness * noise + (1.0 - brightness) * smoothed

    # Build output sample-by-sample using ring buffer (correct wrapping)
    output = np.empty(n, dtype=np.float64)
    output[:period] = buf

    for i in range(period, n):
        # Standard KS: average adjacent samples in the delay line
        j = i - period
        output[i] = decay * 0.5 * (output[j] + output[j + 1])

    # Pluck envelope: fast attack, natural decay from the algorithm,
    # plus a gentle fade-out at the end to prevent a click when the note stops
    fade_in = min(int(0.002 * sr), n)
    fade_out = min(int(0.03 * sr), n)
    output[:fade_in] *= np.linspace(0, 1, fade_in)
    output[-fade_out:] *= np.linspace(1, 0, fade_out)

    return output.astype(np.float32)


def synthesize_note(midi: int, duration: float, instrument: str = "guitar",
                    sr: int = SAMPLE_RATE) -> np.ndarray:
    """Render a single plucked-string note with body resonance."""
    freq = midi_to_freq(midi)
    prof = STRING_PROFILES.get(instrument, STRING_PROFILES["guitar"])

    tone = karplus_strong(freq, duration, decay=prof["decay"],
                          brightness=prof["brightness"], sr=sr)

    # Subtle body resonance (low sine thump on attack)
    if prof["body_gain"] > 0 and len(tone) > 0:
        t = np.arange(len(tone), dtype=np.float64) / sr
        body = prof["body_gain"] * np.sin(2 * np.pi * prof["body_hz"] * t)
        body *= np.exp(-t * 12)  # very fast decay — just the attack thump
        tone = tone + body.astype(np.float32)

    return tone


def render_tab_audio(notes, positions, instrument_obj, tempo: float,
                     instrument_name: str = "guitar",
                     sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Render a full tab to an audio buffer.

    notes:      list of Note (with .start, .end, .midi)
    positions:  list of Position|None (parallel to notes)
    instrument_obj: Instrument dataclass (for open_midi to compute actual pitch)
    tempo:      BPM
    instrument_name: 'guitar' or 'ukulele' (selects tone profile)
    """
    if not notes:
        return np.zeros(int(sr * 0.5), dtype=np.float32)

    # Compute total duration
    last_end = max(n.end for n in notes)
    total_samples = int((last_end + 1.5) * sr)  # 1.5s tail for final note decay
    mix = np.zeros(total_samples, dtype=np.float64)

    for note, pos in zip(notes, positions):
        if pos is None:
            continue
        dur = max(note.end - note.start, 0.15)
        dur = min(dur, 3.0)
        # Add a short tail so the note rings out past its end time
        render_dur = min(dur + 0.3, 3.0)
        tone = synthesize_note(note.midi, render_dur, instrument_name, sr)
        start_sample = int(note.start * sr)
        end_sample = start_sample + len(tone)
        if end_sample > total_samples:
            tone = tone[:total_samples - start_sample]
            end_sample = total_samples
        if start_sample < total_samples:
            mix[start_sample:end_sample] += tone

    # Soft-clip instead of hard normalize: preserves dynamics, prevents distortion
    # tanh compression keeps everything in [-1, 1] without harsh clipping
    peak = np.max(np.abs(mix))
    if peak > 0:
        # Scale so typical peaks sit around 0.7, then tanh compresses any spikes
        mix = mix / max(peak, 1.0) * 1.2
        mix = np.tanh(mix) * 0.8

    return mix.astype(np.float32)


# ── Metronome ────────────────────────────────────────────────────────────────

def _make_click(freq: float = 1000, duration: float = 0.04,
                sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(sr * duration), dtype=np.float32) / sr
    click = 0.7 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 100)
    return click


_CLICK_HI = _make_click(1200, 0.04)  # downbeat
_CLICK_LO = _make_click(800, 0.03)   # other beats


class Metronome:
    """Streaming metronome using sounddevice callback."""

    def __init__(self):
        self._stream = None
        self._lock = threading.Lock()
        self._tempo = 120.0
        self._running = False
        self._phase = 0          # sample counter
        self._beat = 0           # current beat in measure

    @property
    def running(self) -> bool:
        return self._running

    def start(self, tempo: float, beats_per_measure: int = 4):
        _require_sd()
        with self._lock:
            self.stop()
            self._tempo = max(tempo, 20)
            self._beats_per_measure = beats_per_measure
            self._samples_per_beat = int(SAMPLE_RATE * 60.0 / self._tempo)
            self._phase = 0
            self._beat = 0
            self._running = True

            self._stream = sd.OutputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                blocksize=1024, callback=self._callback,
            )
            self._stream.start()

    def stop(self):
        with self._lock:
            self._running = False
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
                self._stream = None

    def set_tempo(self, tempo: float):
        self._tempo = max(tempo, 20)
        self._samples_per_beat = int(SAMPLE_RATE * 60.0 / self._tempo)

    def _callback(self, outdata, frames, time_info, status):
        buf = np.zeros(frames, dtype=np.float32)

        for i in range(frames):
            if self._phase == 0:
                click = _CLICK_HI if self._beat == 0 else _CLICK_LO
                self._click_buf = click.copy()
                self._click_pos = 0

            if hasattr(self, '_click_buf') and self._click_pos < len(self._click_buf):
                buf[i] = self._click_buf[self._click_pos]
                self._click_pos += 1

            self._phase += 1
            if self._phase >= self._samples_per_beat:
                self._phase = 0
                self._beat = (self._beat + 1) % self._beats_per_measure

        outdata[:, 0] = buf


# ── Simple play/stop ─────────────────────────────────────────────────────────

_current_stream = None
_stream_lock = threading.Lock()
_playback_pos = 0       # current sample offset, updated by callback
_playback_sr = SAMPLE_RATE


def playback_time() -> float:
    """Return current playback position in seconds, or -1 if not playing."""
    with _stream_lock:
        if _current_stream is None:
            return -1.0
        return _playback_pos / _playback_sr


def play_audio(audio: np.ndarray, sr: int = SAMPLE_RATE, on_done=None):
    """Play an audio buffer. Stops any previously playing audio."""
    _require_sd()
    stop_audio()

    global _current_stream, _playback_pos, _playback_sr
    _playback_pos = 0
    _playback_sr = sr

    def callback(outdata, frames, time_info, status):
        global _playback_pos
        end = _playback_pos + frames
        if end <= len(audio):
            outdata[:, 0] = audio[_playback_pos:end]
        else:
            remaining = len(audio) - _playback_pos
            if remaining > 0:
                outdata[:remaining, 0] = audio[_playback_pos:]
            outdata[remaining:, 0] = 0
            raise sd.CallbackStop
        _playback_pos = end

    def finished_callback():
        global _current_stream
        with _stream_lock:
            _current_stream = None
        if on_done:
            on_done()

    with _stream_lock:
        _current_stream = sd.OutputStream(
            samplerate=sr, channels=1, dtype="float32",
            blocksize=2048, callback=callback,
            finished_callback=finished_callback,
        )
        _current_stream.start()


def stop_audio():
    """Stop any currently playing audio."""
    global _current_stream, _playback_pos
    with _stream_lock:
        if _current_stream is not None:
            try:
                _current_stream.stop()
                _current_stream.close()
            except Exception:
                pass
            _current_stream = None
        _playback_pos = 0


def is_playing() -> bool:
    with _stream_lock:
        return _current_stream is not None
