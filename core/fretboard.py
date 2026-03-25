from dataclasses import dataclass
from typing import List, Dict, Tuple


@dataclass(frozen=True)
class Position:
    string: int  # 1-indexed, 1 = highest-pitched string
    fret: int    # 0 = open string


@dataclass
class Instrument:
    name: str
    string_names: List[str]  # high to low, e.g. ['e','B','G','D','A','E']
    open_midi: List[int]     # open string MIDI note, same order as string_names
    max_frets: int


# Standard tuning: strings high to low
GUITAR = Instrument(
    name="guitar",
    string_names=["e", "B", "G", "D", "A", "E"],
    open_midi=[64, 59, 55, 50, 45, 40],  # E4 B3 G3 D3 A2 E2
    max_frets=22,
)

# Standard tuning: reentrant G (G4 is higher than C4 and E4)
UKULELE = Instrument(
    name="ukulele",
    string_names=["A", "E", "C", "G"],
    open_midi=[69, 64, 60, 67],  # A4 E4 C4 G4
    max_frets=15,
)

# Low-G tuning: G dropped an octave (G3 instead of G4)
UKULELE_LOW_G = Instrument(
    name="ukulele",
    string_names=["A", "E", "C", "G"],
    open_midi=[69, 64, 60, 55],  # A4 E4 C4 G3
    max_frets=15,
)

INSTRUMENTS: Dict[str, Instrument] = {
    "guitar": GUITAR,
    "ukulele": UKULELE,
    "ukulele_low_g": UKULELE_LOW_G,
}


def get_positions(instrument: Instrument, midi_note: int) -> List[Position]:
    """Return all valid (string, fret) positions for a given MIDI note."""
    positions = []
    for string_idx, open_midi in enumerate(instrument.open_midi):
        fret = midi_note - open_midi
        if 0 <= fret <= instrument.max_frets:
            positions.append(Position(string=string_idx + 1, fret=fret))
    return positions


def midi_range(instrument: Instrument) -> Tuple[int, int]:
    """Return (min_midi, max_midi) playable on the instrument."""
    min_midi = min(instrument.open_midi)
    max_midi = max(instrument.open_midi) + instrument.max_frets
    return min_midi, max_midi
