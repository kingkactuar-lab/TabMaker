"""
Main pipeline: source -> (separate) -> audio -> notes -> (filter) -> fingering -> tab -> (Gemini)
"""

import os
import tempfile
from dataclasses import dataclass
from typing import List, Optional

from .fretboard import Instrument, INSTRUMENTS, Position, midi_range
from .audio import load_audio, download_youtube, get_tempo
from .transcribe import transcribe, transcribe_midi, midi_tempo, filter_melody, filter_outliers, extract_two_voices, Note
from .optimizer import viterbi_optimize
from .renderer import render_ascii_tab


@dataclass
class TabResult:
    tab: str
    notes: List[Note]
    positions: List[Optional[Position]]
    tempo: float
    instrument: Instrument
    difficulty: str
    source: str
    skipped_notes: int
    diagnostics: Optional[str] = None
    gemini_analysis: Optional[str] = None
    gemini_simplified: Optional[str] = None
    gemini_capo: Optional[str] = None


def _best_octave(midi: int, min_midi: int, max_midi: int, target_center: int) -> Optional[int]:
    """
    Among all valid octave transpositions of `midi`, pick the one whose
    pitch is closest to `target_center`. This keeps the melody in the most
    ergonomic register on the instrument rather than blindly shifting to
    the first in-range octave.
    """
    # Bring into range first
    while midi < min_midi:
        midi += 12
    while midi > max_midi:
        midi -= 12
    if not (min_midi <= midi <= max_midi):
        return None

    # Collect all valid octave variants
    candidates = []
    test = midi
    while test >= min_midi:
        candidates.append(test)
        test -= 12
    test = midi + 12
    while test <= max_midi:
        candidates.append(test)
        test += 12

    return min(candidates, key=lambda c: abs(c - target_center))


def run_pipeline(
    source: str,
    instrument_name: str = "guitar",
    difficulty: str = "intermediate",
    engine: str = "pyin",
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    melody_only: bool = True,
    separate: bool = False,
    separation_stem: str = "other",
    start: float = 0.0,
    end: float = None,
    midi_out: str = None,
    gemini_analyze: bool = False,
    gemini_simplify: bool = False,
    gemini_capo: bool = False,
    verbose: bool = False,
) -> TabResult:
    """
    Full pipeline from audio source to ASCII tab with optional enhancements.

    source          : local file path or YouTube URL
    instrument_name : 'guitar' or 'ukulele'
    difficulty      : 'beginner', 'intermediate', 'advanced'
    melody_only     : filter polyphonic detection to dominant melody line
    separate        : run Demucs source separation before transcribing
    separation_stem : which Demucs stem to keep ('other', 'vocals', 'bass')
    gemini_analyze  : get a Gemini coaching report on the tab
    gemini_simplify : ask Gemini to rewrite hard sections for the difficulty level
    gemini_capo     : ask Gemini if a capo would help
    verbose         : print progress
    """

    def log(msg: str):
        if verbose:
            print(msg)

    instrument = INSTRUMENTS.get(instrument_name)
    if not instrument:
        raise ValueError(
            f"Unknown instrument '{instrument_name}'. "
            f"Choose from: {list(INSTRUMENTS.keys())}"
        )

    # --- Step 1: Resolve audio ---
    is_url = source.startswith("http") or "youtube.com" in source or "youtu.be" in source

    # --- Step 1: Resolve source ---
    # If source is a .mid file, skip audio download and transcription entirely
    if source.lower().endswith(".mid") and os.path.exists(source):
        log(f"Reading MIDI directly: {source}")
        notes = transcribe_midi(source)
        tempo = midi_tempo(source)
        raw_count = len(notes)
        log(f"  Tempo: {tempo:.1f} BPM  |  Notes: {raw_count}")
        diag_lines = [f"Raw MIDI notes: {raw_count}"]

        min_midi, max_midi = midi_range(instrument)
        diag_lines.append(f"Instrument range: MIDI {min_midi}–{max_midi}")

        # How many raw notes are in range vs out of range?
        in_range = sum(1 for n in notes if min_midi <= n.midi <= max_midi)
        below = sum(1 for n in notes if n.midi < min_midi)
        above = sum(1 for n in notes if n.midi > max_midi)
        diag_lines.append(f"In range: {in_range}, below: {below}, above: {above}")

        # Advanced fingerstyle: two independent voices
        if difficulty == "advanced":
            log("Extracting two-voice fingerstyle arrangement...")
            mel_notes, har_notes = extract_two_voices(notes, min_midi=min_midi)
            log(f"  Melody: {len(mel_notes)} notes  |  Harmony: {len(har_notes)} notes")
            diag_lines.append(f"Two-voice: melody={len(mel_notes)}, harmony={len(har_notes)}")

            n_strings = len(instrument.string_names)
            treble = set(range(1, n_strings // 2 + 1))
            bass   = set(range(n_strings // 2 + 1, n_strings + 1))

            treble_midis = [instrument.open_midi[s - 1] for s in treble]
            bass_midis   = [instrument.open_midi[s - 1] for s in bass]
            mel_center = max(treble_midis)
            har_center = min(bass_midis) + instrument.max_frets // 2

            def adjust_voice(voice_notes, center):
                out, skipped = [], 0
                for n in voice_notes:
                    m = _best_octave(n.midi, min_midi, max_midi, center)
                    if m is None:
                        skipped += 1
                    else:
                        out.append(Note(start=n.start, end=n.end, midi=m, velocity=n.velocity))
                return out, skipped

            mel_adj, mel_skip = adjust_voice(mel_notes, mel_center)
            har_adj, har_skip = adjust_voice(har_notes, har_center)
            log(f"  After octave placement: mel={len(mel_adj)}, har={len(har_adj)} ({mel_skip+har_skip} skipped)")
            diag_lines.append(f"After octave: mel={len(mel_adj)}, har={len(har_adj)}, skipped={mel_skip+har_skip}")

            mel_pos = viterbi_optimize([n.midi for n in mel_adj], instrument, difficulty, allowed_strings=treble)
            har_pos = viterbi_optimize([n.midi for n in har_adj], instrument, difficulty, allowed_strings=bass)

            combined = sorted(
                zip(mel_adj + har_adj, mel_pos + har_pos),
                key=lambda x: x[0].start,
            )
            all_notes = [x[0] for x in combined]
            all_pos   = [x[1] for x in combined]
            playable = sum(1 for p in all_pos if p is not None)
            log(f"  Assigned {playable}/{len(all_notes)} positions")
            diag_lines.append(f"Playable: {playable}/{len(all_notes)}")

            tab = render_ascii_tab(all_notes, all_pos, instrument, tempo=tempo)
            return TabResult(
                tab=tab, notes=all_notes, positions=all_pos, tempo=tempo,
                instrument=instrument, difficulty=difficulty, source=source,
                skipped_notes=mel_skip + har_skip,
                diagnostics="\n".join(diag_lines),
            )

        # Beginner / Intermediate: single-voice melody tab
        if melody_only:
            notes = filter_melody(notes, min_midi=min_midi)
            after_melody = len(notes)
            before_outlier = len(notes)
            notes = filter_outliers(notes)
            log(f"  After melody filter: {len(notes)} notes ({before_outlier - len(notes)} outliers removed)")
            diag_lines.append(f"After melody filter: {after_melody} (from {raw_count})")
            diag_lines.append(f"After outlier filter: {len(notes)} ({before_outlier - len(notes)} removed)")

        if difficulty == "beginner":
            eighth_s = 60.0 / tempo / 2.0
            before = len(notes)
            notes = [n for n in notes if (n.end - n.start) >= eighth_s]
            log(f"  Beginner thinning: {len(notes)} notes kept ({before - len(notes)} short notes dropped)")
            diag_lines.append(f"Beginner thinning: {len(notes)} kept ({before - len(notes)} short dropped)")

        register_targets = {"guitar": 65, "ukulele": 69}
        target_center = register_targets.get(instrument_name, (min_midi + max_midi) // 2)
        adjusted_notes: List[Note] = []
        skipped = 0
        for note in notes:
            new_midi = _best_octave(note.midi, min_midi, max_midi, target_center)
            if new_midi is None:
                skipped += 1
                continue
            adjusted_notes.append(Note(start=note.start, end=note.end, midi=new_midi, velocity=note.velocity))
        log(f"  After octave placement: {len(adjusted_notes)} notes ({skipped} skipped)")
        diag_lines.append(f"After octave placement: {len(adjusted_notes)} ({skipped} skipped)")

        midi_sequence = [n.midi for n in adjusted_notes]
        positions = viterbi_optimize(midi_sequence, instrument, difficulty)
        playable = sum(1 for p in positions if p is not None)
        log(f"  Assigned {playable}/{len(adjusted_notes)} positions")
        diag_lines.append(f"Playable: {playable}/{len(adjusted_notes)}")

        tab = render_ascii_tab(adjusted_notes, positions, instrument, tempo=tempo)
        return TabResult(
            tab=tab, notes=adjusted_notes, positions=positions, tempo=tempo,
            instrument=instrument, difficulty=difficulty, source=source,
            skipped_notes=skipped,
            diagnostics="\n".join(diag_lines),
        )

    tmp_wav = None  # track temp files for cleanup
    if is_url:
        log("Downloading audio from YouTube...")
        tmpdir = tempfile.mkdtemp(prefix="tabmaker_yt_")
        audio_path = download_youtube(source, tmpdir)
        tmp_wav = audio_path
        log(f"  Downloaded: {os.path.basename(audio_path)}")
    else:
        audio_path = source
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # --- Step 2: Optional source separation ---
    if separate:
        log(f"Running Demucs source separation (stem: {separation_stem})...")
        from .separator import separate_stem
        audio_path = separate_stem(audio_path, stem=separation_stem, verbose=verbose)

    # --- Step 3: Tempo detection ---
    log("Analyzing tempo...")
    y, sr = load_audio(audio_path, start=start, end=end)
    tempo = get_tempo(y, sr)
    log(f"  Tempo: {tempo:.1f} BPM")

    # --- Step 4: Transcribe ---
    log(f"Transcribing with {engine}..." + (f" [{start}s–{end}s]" if start or end else ""))
    notes = transcribe(
        audio_path,
        engine=engine,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        start=start,
        end=end,
        midi_out=midi_out,
        verbose=verbose,
    )

    # Clean up downloaded wav — no longer needed
    if tmp_wav and os.path.exists(tmp_wav):
        os.unlink(tmp_wav)
        try:
            os.rmdir(os.path.dirname(tmp_wav))
        except OSError:
            pass
    log(f"  Detected {len(notes)} raw notes")

    # --- Step 5: Filter / arrange voices ---
    min_midi, max_midi = midi_range(instrument)

    if difficulty == "advanced":
        log("Extracting two-voice fingerstyle arrangement...")
        mel_notes, har_notes = extract_two_voices(notes, min_midi=min_midi)
        log(f"  Melody: {len(mel_notes)} notes  |  Harmony: {len(har_notes)} notes")

        n_strings = len(instrument.string_names)
        treble = set(range(1, n_strings // 2 + 1))
        bass   = set(range(n_strings // 2 + 1, n_strings + 1))
        treble_midis = [instrument.open_midi[s - 1] for s in treble]
        bass_midis   = [instrument.open_midi[s - 1] for s in bass]
        mel_center = max(treble_midis)
        har_center = min(bass_midis) + instrument.max_frets // 2

        def _adj(voice_notes, center):
            out, skip = [], 0
            for n in voice_notes:
                m = _best_octave(n.midi, min_midi, max_midi, center)
                if m is None:
                    skip += 1
                else:
                    out.append(Note(start=n.start, end=n.end, midi=m, velocity=n.velocity))
            return out, skip

        mel_adj, mel_skip = _adj(mel_notes, mel_center)
        har_adj, har_skip = _adj(har_notes, har_center)
        log(f"  After octave placement: mel={len(mel_adj)}, har={len(har_adj)} ({mel_skip+har_skip} skipped)")

        mel_pos = viterbi_optimize([n.midi for n in mel_adj], instrument, difficulty, allowed_strings=treble)
        har_pos = viterbi_optimize([n.midi for n in har_adj], instrument, difficulty, allowed_strings=bass)

        combined = sorted(zip(mel_adj + har_adj, mel_pos + har_pos), key=lambda x: x[0].start)
        adjusted_notes = [x[0] for x in combined]
        positions      = [x[1] for x in combined]
        skipped = mel_skip + har_skip

    else:
        if melody_only:
            notes = filter_melody(notes, min_midi=min_midi)
            before = len(notes)
            notes = filter_outliers(notes)
            log(f"  After melody filter: {len(notes)} notes ({before - len(notes)} outliers removed)")

        if difficulty == "beginner":
            eighth_s = 60.0 / tempo / 2.0
            before = len(notes)
            notes = [n for n in notes if (n.end - n.start) >= eighth_s]
            log(f"  Beginner thinning: {len(notes)} notes kept ({before - len(notes)} short notes dropped)")

        register_targets = {"guitar": 65, "ukulele": 69}
        target_center = register_targets.get(instrument_name, (min_midi + max_midi) // 2)
        adjusted_notes: List[Note] = []
        skipped = 0
        for note in notes:
            new_midi = _best_octave(note.midi, min_midi, max_midi, target_center)
            if new_midi is None:
                skipped += 1
                continue
            adjusted_notes.append(Note(start=note.start, end=note.end, midi=new_midi, velocity=note.velocity))

    log(f"  After octave placement: {len(adjusted_notes)} notes ({skipped} skipped)")

    # --- Step 6: Ergonomic fingering (beginner/intermediate only — advanced done above) ---
    if difficulty != "advanced":
        log(f"Optimizing fingering ({instrument_name}, {difficulty})...")
        midi_sequence = [n.midi for n in adjusted_notes]
        positions = viterbi_optimize(midi_sequence, instrument, difficulty)

    playable = sum(1 for p in positions if p is not None)
    log(f"  Assigned {playable}/{len(adjusted_notes)} positions")

    # --- Step 7: Render tab ---
    tab = render_ascii_tab(adjusted_notes, positions, instrument, tempo=tempo)

    # --- Step 9: Optional Gemini enhancements ---
    gemini_analysis = None
    gemini_simplified = None
    gemini_capo_suggestion = None

    if gemini_analyze or gemini_simplify or gemini_capo:
        from .gemini import analyze_tab, simplify_tab, suggest_capo

        if gemini_analyze:
            log("Requesting Gemini difficulty analysis...")
            gemini_analysis = analyze_tab(
                tab=tab,
                instrument=instrument_name,
                difficulty=difficulty,
                tempo=tempo,
                note_count=len(adjusted_notes),
            )

        if gemini_simplify and difficulty != "advanced":
            log("Requesting Gemini simplification...")
            target = "beginner" if difficulty == "intermediate" else "beginner"
            gemini_simplified = simplify_tab(
                tab=tab,
                instrument=instrument_name,
                current_difficulty=difficulty,
                target_difficulty=target,
                tempo=tempo,
            )

        if gemini_capo:
            log("Asking Gemini about capo placement...")
            gemini_capo_suggestion = suggest_capo(
                tab=tab,
                instrument=instrument_name,
                tempo=tempo,
            )

    return TabResult(
        tab=tab,
        notes=adjusted_notes,
        positions=positions,
        tempo=tempo,
        instrument=instrument,
        difficulty=difficulty,
        source=source,
        skipped_notes=skipped,
        gemini_analysis=gemini_analysis,
        gemini_simplified=gemini_simplified,
        gemini_capo=gemini_capo_suggestion,
    )
