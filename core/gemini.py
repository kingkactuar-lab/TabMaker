"""
Gemini integration for TabMaker.

1. transcribe_audio() — use Gemini's audio understanding to detect notes
2. analyze_tab()      — coaching report on difficulty
3. simplify_tab()     — rewrite hard sections for easier play
4. suggest_capo()     — capo placement recommendation

Uses Gemini 2.0 Flash (fast, free-tier generous).
"""

import os
import re
import time
import tempfile
from typing import Optional, List
from dotenv import load_dotenv

load_dotenv()


def _get_client():
    try:
        import google.generativeai as genai
    except ImportError:
        raise ImportError(
            "google-generativeai not installed. Run: pip install google-generativeai"
        )

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not set. Add it to your .env file."
        )

    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.0-flash")


def transcribe_audio(
    audio_path: str,
    start: float = 0.0,
    end: float = None,
    verbose: bool = False,
):
    """
    Use Gemini's audio understanding to transcribe a melody note by note.

    Trims the audio to [start, end], uploads to Gemini Files API,
    asks for a structured note list, parses it into Note objects.
    Returns List[Note] using the same dataclass as the rest of the pipeline.
    """
    import numpy as np
    import soundfile as sf
    import librosa
    import google.generativeai as genai
    from .transcribe import Note

    # --- Trim and save to temp wav ---
    if verbose:
        print("  Loading audio for Gemini upload...")
    duration = None if end is None else end - start
    y, sr = librosa.load(audio_path, sr=22050, mono=True, offset=start, duration=duration)

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, y, sr)
    tmp_path = tmp.name
    tmp.close()

    try:
        # --- Upload to Gemini Files API ---
        if verbose:
            print("  Uploading to Gemini...")
        audio_file = genai.upload_file(tmp_path, mime_type="audio/wav")

        # Wait for processing
        while audio_file.state.name == "PROCESSING":
            time.sleep(1)
            audio_file = genai.get_file(audio_file.name)

        if audio_file.state.name == "FAILED":
            raise RuntimeError("Gemini file processing failed.")

        # --- Transcribe ---
        if verbose:
            print("  Asking Gemini to transcribe notes...")

        prompt = """Listen to this piano recording and transcribe the melody note by note.

Output ONLY a plain list of notes, one per line, in this exact format:
<start_seconds> <note_name> <duration_seconds>

Example:
0.00 C4 0.50
0.50 E4 0.25
0.75 G4 0.50
1.25 C5 1.00

Rules:
- Scientific pitch notation only: C4, D#4, Eb4, Bb3, F#5, etc.
- Start time: decimal seconds from the beginning of the audio
- Duration: decimal seconds
- Transcribe the main melody line only (highest voice)
- Be as precise as possible with timing
- Output nothing else — no headers, no explanations, no markdown, no numbering"""

        model = _get_client()
        response = model.generate_content([prompt, audio_file])

        # --- Cleanup remote file ---
        try:
            genai.delete_file(audio_file.name)
        except Exception:
            pass

        # --- Parse response ---
        notes = _parse_note_list(response.text)
        if verbose:
            print(f"  Gemini returned {len(notes)} notes")
        return notes

    finally:
        os.unlink(tmp_path)


def _parse_note_list(text: str):
    """
    Parse Gemini's note list response into Note objects.
    Handles minor formatting variations in the output.
    """
    import librosa
    from .transcribe import Note

    notes = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue

        # Match: float  note_name  float
        m = re.match(
            r"(\d+\.?\d*)\s+([A-Ga-g][#b]?\d)\s+(\d+\.?\d*)",
            line
        )
        if not m:
            # Try without duration
            m2 = re.match(r"(\d+\.?\d*)\s+([A-Ga-g][#b]?\d)", line)
            if m2:
                start_s, note_name = float(m2.group(1)), m2.group(2)
                duration = 0.25  # default quarter second
            else:
                continue
        else:
            start_s = float(m.group(1))
            note_name = m.group(2)
            duration = float(m.group(3))

        try:
            # Normalize: Gemini sometimes uses lowercase
            note_name = note_name[0].upper() + note_name[1:]
            midi = int(librosa.note_to_midi(note_name))
            notes.append(Note(
                start=start_s,
                end=start_s + duration,
                midi=midi,
                velocity=80,
            ))
        except Exception:
            continue  # skip unparseable lines

    notes.sort(key=lambda n: n.start)
    return notes


def analyze_tab(
    tab: str,
    instrument: str,
    difficulty: str,
    tempo: float,
    note_count: int,
) -> str:
    """
    Ask Gemini to analyze the generated tab for playability at the target difficulty.
    Returns a plain-text coaching report.
    """
    model = _get_client()

    prompt = f"""You are an expert {instrument} teacher analyzing a transcribed melody tab.

Instrument: {instrument}
Player level: {difficulty}
Tempo: {tempo:.0f} BPM
Total notes: {note_count}

Here is the generated tab (ASCII format, 2 chars per 16th note, '|' = bar line):

{tab}

Please provide a short coaching report covering:
1. Overall difficulty assessment for a {difficulty} player
2. The 2-3 hardest spots (quote the specific bars) and why they're hard
3. Practical tips for those spots (fingering suggestions, practice strategy)
4. One sentence on whether the tempo is realistic for this level

Keep it concise and actionable. No fluff.
"""

    response = model.generate_content(prompt)
    return response.text


def simplify_tab(
    tab: str,
    instrument: str,
    current_difficulty: str,
    target_difficulty: str,
    tempo: float,
) -> str:
    """
    Ask Gemini to rewrite a tab to make it easier while preserving the melody.
    Returns a new tab string (or the original with annotations if rewriting isn't needed).
    """
    model = _get_client()

    prompt = f"""You are an expert {instrument} arranger simplifying a melody tab.

Instrument: {instrument}
Current difficulty: {current_difficulty}
Target difficulty: {target_difficulty}
Tempo: {tempo:.0f} BPM

Original tab (ASCII format — string names on left, fret numbers, '--' = rest, '|' = bar line):

{tab}

Task: Rewrite this tab so a {target_difficulty} player can play it.

Rules:
- Keep the same ASCII tab format exactly
- Preserve the melody — same rhythm, same pitch contour
- Prefer open strings (fret 0) wherever musically valid
- For {instrument} beginners: stay in frets 0-4, avoid jumps larger than 4 frets
- If a note genuinely cannot be simplified, keep it as-is
- Do NOT add chord symbols, lyrics, or any text outside the tab lines
- Output ONLY the simplified tab, nothing else

"""

    response = model.generate_content(prompt)
    return response.text.strip()


def suggest_capo(
    tab: str,
    instrument: str,
    tempo: float,
) -> str:
    """
    Ask Gemini whether placing a capo would make the tab significantly easier,
    and if so, at which fret and what the new tab would look like.
    """
    model = _get_client()

    prompt = f"""You are an expert {instrument} arranger.

Instrument: {instrument}
Tempo: {tempo:.0f} BPM

Tab:
{tab}

Analyze whether placing a capo on a specific fret (1–5) would make this tab
meaningfully easier to play by bringing more notes into open position (frets 0–4).

If yes: state the capo fret and rewrite the tab with adjusted fret numbers.
If no: just say "No capo needed — the tab is already in a comfortable position."

Output format:
CAPO: [fret number or "none"]
[rewritten tab if capo is recommended, otherwise omit]
"""

    response = model.generate_content(prompt)
    return response.text.strip()
