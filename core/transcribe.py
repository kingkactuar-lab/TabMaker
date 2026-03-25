"""
Audio transcription: audio file -> list of Note events.

Default engine: librosa.pyin()
  - Probabilistic YIN algorithm for monophonic pitch detection
  - No TensorFlow dependency, works on Python 3.14+
  - Best for clean melody lines (especially after Demucs separation)

Optional engine: basic-pitch (Spotify)
  - Polyphonic neural transcription
  - Requires Python <=3.12 and TensorFlow
  - Use --engine basic-pitch to enable
"""

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import librosa


@dataclass
class Note:
    start: float    # onset time in seconds
    end: float      # offset time in seconds
    midi: int       # MIDI pitch (60 = middle C)
    velocity: int   # loudness 0-127


def transcribe_pyin(
    audio_path: str,
    sr: int = 22050,
    hop_length: int = 512,
    min_note_s: float = 0.08,
    pitch_tolerance: float = 0.8,
    fmin: float = None,
    fmax: float = None,
    start: float = 0.0,
    end: float = None,
) -> List[Note]:
    """
    Transcribe a monophonic melody using probabilistic YIN (pyin).

    Improvements over naive frame-grouping:
    - Median filter smooths pitch jitter before note segmentation
      (prevents one held note from fragmenting into many micro-notes)
    - pitch_tolerance: semitone change required to start a new note
      (0.8 = ignore sub-semitone drift within a sustained note)
    - Note pitch is the median of all frames in the note, not just the first
    """
    from scipy.ndimage import median_filter

    y, sr = librosa.load(audio_path, sr=sr, mono=True, offset=start,
                         duration=None if end is None else end - start)

    if fmin is None:
        fmin = float(librosa.note_to_hz("C2"))
    if fmax is None:
        fmax = float(librosa.note_to_hz("C7"))

    f0, voiced_flag, _ = librosa.pyin(
        y, sr=sr, fmin=fmin, fmax=fmax, hop_length=hop_length,
    )

    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    # Convert to MIDI, NaN where unvoiced
    midi_frames = np.full(len(f0), np.nan)
    valid = voiced_flag & ~np.isnan(f0) & (f0 > 0)
    midi_frames[valid] = librosa.hz_to_midi(f0[valid])

    # Median-smooth the MIDI values to kill frame-to-frame jitter
    # (~5 frames at 512/22050 ≈ 116ms window)
    smoothed = np.copy(midi_frames)
    smoothed[~valid] = 0.0
    smoothed = median_filter(smoothed, size=5).astype(float)
    smoothed[~valid] = np.nan

    # Group smoothed frames into note events
    notes: List[Note] = []
    in_note = False
    note_start = 0.0
    note_frames: List[float] = []

    for t, m in zip(times, smoothed):
        if not np.isnan(m):
            if not in_note:
                in_note = True
                note_start = float(t)
                note_frames = [m]
            elif abs(m - float(np.median(note_frames))) > pitch_tolerance:
                # Significant pitch change — commit current note, start new one
                duration = float(t) - note_start
                if duration >= min_note_s:
                    notes.append(Note(
                        start=note_start, end=float(t),
                        midi=int(round(float(np.median(note_frames)))),
                        velocity=80,
                    ))
                note_start = float(t)
                note_frames = [m]
            else:
                note_frames.append(m)
        else:
            if in_note:
                duration = float(t) - note_start
                if duration >= min_note_s:
                    notes.append(Note(
                        start=note_start, end=float(t),
                        midi=int(round(float(np.median(note_frames)))),
                        velocity=80,
                    ))
                in_note = False
                note_frames = []

    # Close any open note at end of file
    if in_note and note_frames and len(times) > 0:
        end_t = float(times[-1])
        if end_t - note_start >= min_note_s:
            notes.append(Note(
                start=note_start, end=end_t,
                midi=int(round(float(np.median(note_frames)))),
                velocity=80,
            ))

    return notes


def transcribe_piano(
    audio_path: str,
    start: float = 0.0,
    end: float = None,
    midi_out: str = None,
    verbose: bool = False,
) -> List[Note]:
    """
    Transcribe piano audio using piano_transcription_inference (PyTorch).
    Trained on the MAESTRO dataset — purpose-built for piano recordings.
    Downloads ~100MB model weights to cache on first run.

    midi_out: if provided, saves the MIDI file to this path so you can listen to it.
    """
    try:
        from piano_transcription_inference import PianoTranscription, sample_rate as PTI_SR
    except ImportError:
        raise ImportError(
            "piano_transcription_inference not installed.\n"
            "Run: pip install piano_transcription_inference\n"
            "     pip install torch --index-url https://download.pytorch.org/whl/cpu"
        )

    duration = None if end is None else end - start
    y, _ = librosa.load(audio_path, sr=PTI_SR, mono=True, offset=start, duration=duration)

    if verbose:
        print("  Loading piano transcription model (downloads ~100MB on first run)...")

    transcriptor = PianoTranscription(device="cpu")

    # Use caller-specified path or a temp file
    if midi_out:
        os.makedirs(os.path.dirname(os.path.abspath(midi_out)), exist_ok=True)
        result = transcriptor.transcribe(y, midi_out)
        if verbose:
            print(f"  MIDI saved to: {midi_out}")
    else:
        import tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".mid", delete=False)
        tmp.close()
        try:
            result = transcriptor.transcribe(y, tmp.name)
        finally:
            os.unlink(tmp.name)

    notes = []
    for event in result.get("est_note_events", []):
        notes.append(Note(
            start=float(event["onset_time"]),
            end=float(event["offset_time"]),
            midi=int(event["midi_note"]),
            velocity=int(event["velocity"]),
        ))

    notes.sort(key=lambda n: n.start)
    return notes


def transcribe_midi(midi_path: str) -> List[Note]:
    """
    Read notes directly from a MIDI file.
    Handles tempo changes, multi-track files, and note_on velocity=0 as note_off.
    """
    import mido

    mid = mido.MidiFile(midi_path)
    notes = []

    for track in mid.tracks:
        abs_time_s = 0.0
        tempo = 500000  # default: 120 BPM
        active: dict = {}  # midi_note -> (start_time, velocity)

        for msg in track:
            delta_s = mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
            abs_time_s += delta_s

            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                active[msg.note] = (abs_time_s, msg.velocity)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in active:
                    start, vel = active.pop(msg.note)
                    notes.append(Note(start=start, end=abs_time_s, midi=msg.note, velocity=vel))

    notes.sort(key=lambda n: n.start)
    return notes


def midi_tempo(midi_path: str) -> float:
    """Extract tempo in BPM from a MIDI file. Returns 120.0 if not found."""
    import mido
    mid = mido.MidiFile(midi_path)
    for track in mid.tracks:
        for msg in track:
            if msg.type == "set_tempo":
                return 60_000_000 / msg.tempo
    return 120.0


def transcribe_basic_pitch(
    audio_path: str,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_ms: float = 58.0,
) -> List[Note]:
    """
    Polyphonic transcription using Spotify's Basic Pitch.
    Requires Python <=3.12 and: pip install basic-pitch
    """
    try:
        from basic_pitch.inference import predict
    except ImportError:
        raise ImportError(
            "basic-pitch not installed (or Python version incompatible).\n"
            "Run: pip install basic-pitch\n"
            "Note: requires Python <=3.12 due to TensorFlow dependency."
        )

    _, midi_data, _ = predict(
        audio_path,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length=min_note_ms,
    )

    notes = []
    for instrument in midi_data.instruments:
        for n in instrument.notes:
            notes.append(Note(
                start=float(n.start),
                end=float(n.end),
                midi=int(n.pitch),
                velocity=int(n.velocity),
            ))

    notes.sort(key=lambda n: n.start)
    return notes


def transcribe(
    audio_path: str,
    engine: str = "pyin",
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_ms: float = 58.0,
    start: float = 0.0,
    end: float = None,
    midi_out: str = None,
    verbose: bool = False,
) -> List[Note]:
    """Transcribe audio to notes. engine: 'pyin', 'piano', 'gemini', or 'basic-pitch'."""
    if engine == "basic-pitch":
        return transcribe_basic_pitch(audio_path, onset_threshold, frame_threshold, min_note_ms)
    if engine == "gemini":
        from .gemini import transcribe_audio
        return transcribe_audio(audio_path, start=start, end=end, verbose=verbose)
    if engine == "piano":
        return transcribe_piano(audio_path, start=start, end=end, midi_out=midi_out, verbose=verbose)
    return transcribe_pyin(audio_path, min_note_s=min_note_ms / 1000.0, start=start, end=end)


def extract_two_voices(
    notes: List[Note],
    min_midi: int = 0,
    continuity_weight: float = 0.5,
    resolution_s: float = 0.025,
    min_duration_s: float = 0.04,
) -> tuple:
    """
    Extract melody and harmony as two independent note streams.

    Uses the same active-set time-stepping as filter_melody, but runs two
    parallel trackers:
      - melody: highest-scoring active note (treble voice)
      - harmony: second-scoring active note (bass/inner voice)

    Returns (melody_notes, harmony_notes) as two List[Note].
    The caller assigns melody to treble strings and harmony to bass strings.
    """
    if not notes:
        return [], []

    notes = sorted(notes, key=lambda n: n.start)
    max_time = max(n.end for n in notes)
    steps = int(max_time / resolution_s) + 2

    prev_mel: Optional[int] = None
    prev_har: Optional[int] = None

    mel_note = mel_start = None
    har_note = har_start = None
    mel_out: List[Note] = []
    har_out: List[Note] = []

    def _score(n: Note, prev: Optional[int], active: list) -> float:
        if len(active) == 1:
            return float(n.midi)
        max_m = max(x.midi for x in active)
        min_m = min(x.midi for x in active)
        rng = max(max_m - min_m, 1)
        pitch_rank = (n.midi - min_m) / rng
        if prev is not None:
            continuity_rank = max(0.0, 1.0 - abs(n.midi - prev) / 24.0)
        else:
            continuity_rank = pitch_rank
        return (1.0 - continuity_weight) * pitch_rank + continuity_weight * continuity_rank

    def _close(seg_note, seg_start, t, out):
        if seg_note is not None and t - seg_start >= min_duration_s:
            out.append(Note(start=seg_start, end=t,
                            midi=seg_note.midi, velocity=seg_note.velocity))

    for s in range(steps):
        t = s * resolution_s
        active = [n for n in notes if n.start <= t < n.end and n.midi >= min_midi]

        if not active:
            _close(mel_note, mel_start, t, mel_out)
            _close(har_note, har_start, t, har_out)
            mel_note = mel_start = har_note = har_start = None
            continue

        best_mel = max(active, key=lambda n: _score(n, prev_mel, active))
        remaining = [n for n in active if n is not best_mel]
        best_har = max(remaining, key=lambda n: _score(n, prev_har, remaining)) if remaining else None

        # Update melody segment
        if mel_note is None:
            mel_note, mel_start = best_mel, t
        elif best_mel.midi != mel_note.midi or best_mel is not mel_note:
            _close(mel_note, mel_start, t, mel_out)
            mel_note, mel_start = best_mel, t

        # Update harmony segment
        if best_har is not None:
            if har_note is None:
                har_note, har_start = best_har, t
            elif best_har.midi != har_note.midi or best_har is not har_note:
                _close(har_note, har_start, t, har_out)
                har_note, har_start = best_har, t
        else:
            _close(har_note, har_start, t, har_out)
            har_note = har_start = None

        prev_mel = best_mel.midi
        if best_har:
            prev_har = best_har.midi

    _close(mel_note, mel_start, max_time, mel_out)
    _close(har_note, har_start, max_time, har_out)

    return mel_out, har_out


def filter_outliers(notes: List[Note], window: int = 7, max_deviation: int = 14) -> List[Note]:
    """
    Remove notes that are melodically discontinuous with their neighbors.

    For each note, looks at the surrounding `window` notes and computes their
    median pitch. If this note deviates more than `max_deviation` semitones
    from that median, it's treated as a leaked chord/bass/inner-voice note
    and dropped.

    window=7, max_deviation=14: permissive enough to allow octave jumps
    (12 semitones) and even octave+2nd (14) which are common in melodies.
    Only truly wild jumps (>14 semitones from local context) get removed.
    """
    if len(notes) <= window:
        return notes

    pitches = [n.midi for n in notes]
    half = window // 2
    result = []

    for i, note in enumerate(notes):
        lo = max(0, i - half)
        hi = min(len(notes), i + half + 1)
        neighbors = pitches[lo:i] + pitches[i + 1:hi]
        if not neighbors:
            result.append(note)
            continue
        median = sorted(neighbors)[len(neighbors) // 2]
        if abs(note.midi - median) <= max_deviation:
            result.append(note)

    return result


def filter_melody(
    notes: List[Note],
    voices: int = 1,
    window_ms: float = 50.0,
    min_duration_s: float = 0.04,
    continuity_weight: float = 0.55,
    resolution_s: float = 0.015,
    min_midi: int = 0,
) -> List[Note]:
    """
    Active-set skyline melody extraction.

    Steps through time at `resolution_s` intervals and maintains the full
    set of notes currently playing. At each step, scores active notes by:
      - pitch_rank: higher pitch = more likely melody (Skyline heuristic)
      - continuity_rank: prefer notes close to the previous melody pitch
        (prevents jumping to brief high chord tones during sustained melody)
      continuity_weight blends the two: 0.0 = pure skyline, 1.0 = pure continuity.

    Why time-stepping beats start-time-grouping:
      Sustained melody notes stay in the active set across their full duration,
      so a bass note that starts mid-phrase cannot steal the melody slot from
      a held high note that is already in progress.

    min_midi: exclude notes below this pitch from melody *when higher notes
      exist*. If ALL active notes are below min_midi, the highest is still
      kept — this prevents silent gaps in sections where the melody dips low.
    """
    if not notes:
        return []

    # Sort by start, compute time range
    notes = sorted(notes, key=lambda n: n.start)
    max_time = max(n.end for n in notes)

    # Event-driven stepping: visit every note onset AND regular grid points.
    # This ensures short notes aren't skipped by the fixed resolution grid.
    onsets = set(n.start for n in notes)
    grid_times = set(s * resolution_s for s in range(int(max_time / resolution_s) + 2))
    all_times = sorted(onsets | grid_times)

    prev_midi: Optional[int] = None
    seg_start: Optional[float] = None
    seg_note: Optional[Note] = None
    out: List[Note] = []

    for t in all_times:
        all_active = [n for n in notes if n.start <= t < n.end]
        if not all_active:
            if seg_note is not None:
                dur = t - seg_start
                if dur >= min_duration_s:
                    out.append(Note(start=seg_start, end=t,
                                   midi=seg_note.midi, velocity=seg_note.velocity))
                seg_note = None
                seg_start = None
            continue

        # Prefer notes in instrument range, but fall back to all active notes
        # if everything is below min_midi (prevents silent gaps)
        in_range = [n for n in all_active if n.midi >= min_midi]
        active = in_range if in_range else all_active

        max_m = max(n.midi for n in active)
        min_m = min(n.midi for n in active)
        rng = max(max_m - min_m, 1)

        best = max(active, key=lambda n: (
            (1.0 - continuity_weight) * (n.midi - min_m) / rng
            + continuity_weight * (
                max(0.0, 1.0 - abs(n.midi - prev_midi) / 24.0)
                if prev_midi is not None
                else (n.midi - min_m) / rng
            )
        ))

        if seg_note is None:
            seg_note = best
            seg_start = t
        elif best.midi != seg_note.midi or best is not seg_note:
            # New segment when: pitch changes OR a different Note object at
            # the same pitch becomes best (= a re-articulation / repeated note)
            dur = t - seg_start
            if dur >= min_duration_s:
                out.append(Note(start=seg_start, end=t,
                               midi=seg_note.midi, velocity=seg_note.velocity))
            seg_note = best
            seg_start = t

        prev_midi = best.midi

    # Close final segment
    if seg_note is not None:
        dur = max_time - seg_start
        if dur >= min_duration_s:
            out.append(Note(start=seg_start, end=max_time,
                           midi=seg_note.midi, velocity=seg_note.velocity))

    return out
