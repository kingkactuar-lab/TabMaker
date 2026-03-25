"""
Chord detection and voicing database.

Used in advanced difficulty mode to convert a polyphonic MIDI into
a chord-based tab rather than a single-note melody tab.

Pipeline:
  MIDI notes → segment into time slices → detect chord per slice
             → deduplicate progression → pick best voicings (Viterbi)
             → render chord tab
"""

from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
import numpy as np


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Chord type → set of semitone intervals from root
CHORD_TEMPLATES: Dict[str, set] = {
    "":     {0, 4, 7},           # major
    "m":    {0, 3, 7},           # minor
    "7":    {0, 4, 7, 10},       # dominant 7
    "maj7": {0, 4, 7, 11},       # major 7
    "m7":   {0, 3, 7, 10},       # minor 7
    "dim":  {0, 3, 6},           # diminished
    "sus2": {0, 2, 7},           # suspended 2
    "sus4": {0, 5, 7},           # suspended 4
    "6":    {0, 4, 7, 9},        # major 6
    "m6":   {0, 3, 7, 9},        # minor 6
}

@dataclass
class ChordEvent:
    time: float        # onset in seconds
    name: str          # e.g. "Am", "G7", "Cmaj7"
    voicing: tuple     # fret per string (str1, str2, ...) — matches instrument string order


# ── Voicing databases ───────────────────────────────────────────────────────
# Ukulele: string order A, E, C, G  (our instrument model: string 1–4)
# Frets listed as (A, E, C, G). -1 = muted/skip (not used on uke).

UKULELE_VOICINGS: Dict[str, List[tuple]] = {
    "C":    [(3, 0, 0, 0)],
    "Cm":   [(3, 3, 3, 0)],
    "C7":   [(1, 0, 0, 0)],
    "Cmaj7":[(2, 0, 0, 0)],
    "Cm7":  [(3, 3, 3, 3)],
    "D":    [(0, 2, 2, 2)],
    "Dm":   [(0, 1, 2, 2)],
    "D7":   [(3, 2, 2, 2)],
    "Dm7":  [(3, 1, 2, 2)],
    "E":    [(2, 4, 4, 4)],
    "Em":   [(2, 3, 4, 0)],
    "E7":   [(2, 0, 2, 1)],
    "Em7":  [(2, 0, 2, 0)],
    "F":    [(0, 1, 0, 2)],
    "Fm":   [(3, 1, 0, 1)],
    "F7":   [(3, 1, 3, 2)],
    "G":    [(2, 3, 2, 0)],
    "Gm":   [(1, 3, 2, 0)],
    "G7":   [(2, 1, 2, 0)],
    "Gmaj7":[(2, 2, 2, 0)],
    "A":    [(0, 0, 1, 2)],
    "Am":   [(0, 0, 0, 2)],
    "A7":   [(0, 0, 1, 0)],
    "Am7":  [(0, 0, 0, 0)],
    "Bb":   [(1, 1, 2, 3)],
    "Bbm":  [(1, 1, 1, 3)],
    "Bb7":  [(1, 1, 2, 1)],
    "B":    [(2, 2, 4, 4)],
    "Bm":   [(2, 2, 2, 4)],
    "B7":   [(2, 2, 3, 2)],
}

# Guitar: string order e, B, G, D, A, E  (our instrument model: string 1–6)
# -1 = muted string (not played).

GUITAR_VOICINGS: Dict[str, List[tuple]] = {
    "E":    [(0, 0, 1, 2, 2, 0)],
    "Em":   [(0, 0, 0, 2, 2, 0)],
    "E7":   [(0, 3, 1, 2, 2, 0)],
    "Em7":  [(0, 3, 0, 2, 2, 0)],
    "A":    [(0, 2, 2, 2, 0, -1)],
    "Am":   [(0, 1, 2, 2, 0, -1)],
    "A7":   [(0, 2, 0, 2, 0, -1)],
    "Am7":  [(0, 1, 0, 2, 0, -1)],
    "D":    [(2, 3, 2, 0, -1, -1)],
    "Dm":   [(1, 3, 2, 0, -1, -1)],
    "D7":   [(2, 1, 2, 0, -1, -1)],
    "Dm7":  [(1, 1, 2, 0, -1, -1)],
    "G":    [(3, 0, 0, 0, 2, 3)],
    "Gm":   [(3, 3, 3, 5, 5, 3)],
    "G7":   [(1, 0, 0, 0, 2, 3)],
    "C":    [(0, 1, 0, 2, 3, -1)],
    "Cm":   [(3, 4, 5, 5, 3, -1)],
    "C7":   [(0, 1, 3, 2, 3, -1)],
    "F":    [(1, 1, 2, 3, 3, 1)],
    "Fm":   [(1, 1, 1, 3, 3, 1)],
    "F7":   [(1, 1, 2, 1, 3, 1)],
    "B7":   [(2, 0, 2, 1, 2, -1)],
    "Bm":   [(2, 3, 4, 4, 2, -1)],
}

VOICING_DB: Dict[str, Dict[str, List[tuple]]] = {
    "ukulele": UKULELE_VOICINGS,
    "guitar":  GUITAR_VOICINGS,
}


# ── Chord detection ──────────────────────────────────────────────────────────

def detect_chord(midi_notes: List[int]) -> Tuple[Optional[str], Optional[str]]:
    """
    Given a list of MIDI notes, return (root_name, chord_type).
    Returns (None, None) if no confident match found.
    """
    if len(midi_notes) < 2:
        return None, None

    pitch_classes = set(n % 12 for n in midi_notes)

    best_score = 0.0
    best_root = 0
    best_type = ""

    for root in range(12):
        for chord_type, intervals in CHORD_TEMPLATES.items():
            chord_pcs = {(root + i) % 12 for i in intervals}
            matches = len(pitch_classes & chord_pcs)
            extras = len(pitch_classes - chord_pcs)
            score = matches - extras * 0.4
            if score > best_score:
                best_score = score
                best_root = root
                best_type = chord_type

    if best_score < 1.5:
        return None, None

    return NOTE_NAMES[best_root], best_type


# ── Chord segmentation ───────────────────────────────────────────────────────

def extract_chord_progression(
    notes,
    tempo: float,
    beat_subdivision: int = 2,
    min_chord_duration: float = 0.25,
) -> List[dict]:
    """
    Slice the MIDI timeline into beat-grid slices, detect the chord at each slice,
    and return a deduplicated list of chord changes.

    beat_subdivision: slices per beat (2 = every half beat)
    min_chord_duration: merge chords shorter than this into neighbours
    """
    if not notes:
        return []

    beats_per_second = tempo / 60.0
    slice_s = 1.0 / (beats_per_second * beat_subdivision)
    max_time = max(n.end for n in notes)
    n_slices = int(max_time / slice_s) + 2

    progression = []
    last_name = None

    for i in range(n_slices):
        t = i * slice_s
        active = [n.midi for n in notes if n.start <= t < n.end]
        if not active:
            continue

        root, ctype = detect_chord(active)
        if root is None:
            continue

        name = f"{root}{ctype}"
        if name != last_name:
            progression.append({"time": t, "name": name, "midi_notes": active})
            last_name = name

    # Merge very short chords into their successor
    merged = []
    for i, chord in enumerate(progression):
        if i < len(progression) - 1:
            duration = progression[i + 1]["time"] - chord["time"]
            if duration < min_chord_duration and merged:
                continue  # skip this blip, previous chord stays
        merged.append(chord)

    return merged


# ── Voicing optimization ─────────────────────────────────────────────────────

def _voicing_cost(voicing: tuple) -> float:
    """Inherent difficulty of a chord voicing — penalise high frets and barres."""
    active = [f for f in voicing if f >= 0]
    if not active:
        return 0.0
    cost = max(active) * 0.3
    if len(set(active)) == 1 and max(active) > 0:  # full barre
        cost += 2.0
    return cost


def _transition_cost(v1: tuple, v2: tuple) -> float:
    """Finger movement cost between two voicings."""
    pairs = [(f1, f2) for f1, f2 in zip(v1, v2) if f1 >= 0 and f2 >= 0]
    return sum(abs(f1 - f2) for f1, f2 in pairs)


def optimise_voicings(
    progression: List[dict],
    instrument_name: str,
) -> List[ChordEvent]:
    """
    For each chord in the progression, pick the voicing that minimises
    total finger movement across the whole sequence (Viterbi).
    """
    db = VOICING_DB.get(instrument_name, {})
    INF = float("inf")

    # Build candidate voicings per chord (fall back to nearest key if missing)
    candidates = []
    for chord in progression:
        name = chord["name"]
        voicings = db.get(name)
        if not voicings:
            # Try enharmonic or just use a generic placeholder
            voicings = [(0,) * (4 if instrument_name == "ukulele" else 6)]
        candidates.append((chord["time"], name, voicings))

    if not candidates:
        return []

    n = len(candidates)

    # dp[j] = min cost to reach chord i at voicing j
    dp = [_voicing_cost(v) for v in candidates[0][2]]
    bp = [list(range(len(candidates[0][2])))]

    for i in range(1, n):
        curr_voicings = candidates[i][2]
        prev_voicings = candidates[i - 1][2]
        new_dp, new_bp = [], []

        for j, cv in enumerate(curr_voicings):
            e = _voicing_cost(cv)
            best_cost, best_k = INF, 0
            for k, pv in enumerate(prev_voicings):
                c = dp[k] + _transition_cost(pv, cv) + e
                if c < best_cost:
                    best_cost, best_k = c, k
            new_dp.append(best_cost)
            new_bp.append(best_k)

        dp = new_dp
        bp.append(new_bp)

    # Backtrack
    seq = [0] * n
    seq[n - 1] = int(np.argmin(dp))
    for i in range(n - 2, -1, -1):
        seq[i] = bp[i + 1][seq[i + 1]]

    return [
        ChordEvent(
            time=candidates[i][0],
            name=candidates[i][1],
            voicing=candidates[i][2][seq[i]],
        )
        for i in range(n)
    ]
