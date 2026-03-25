"""
Chord tab renderer.

Outputs a tab where each column is a chord, with the chord name above
and fret numbers per string below — like a standard chord chart.

Example (ukulele):

  C           Am          F           G7
  A |--3---------0---------0---------2--|
  E |--0---------0---------1---------1--|
  C |--0---------0---------0---------2--|
  G |--0---------2---------2---------0--|
     0.0s        2.0s       4.0s       6.0s
"""

from typing import List
from .chords import ChordEvent
from .fretboard import Instrument


def render_chord_tab(
    chords: List[ChordEvent],
    instrument: Instrument,
    col_width: int = 12,
) -> str:
    if not chords:
        return "(no chords detected)"

    n_strings = len(instrument.string_names)
    max_name_len = max(len(name) for name in instrument.string_names)

    # Build columns: one per chord event
    name_row = ""
    string_rows = ["" for _ in range(n_strings)]
    time_row = ""

    for chord in chords:
        # Chord name header
        name_row += chord.name.ljust(col_width)
        time_row += f"{chord.time:.1f}s".ljust(col_width)

        # Fret numbers per string
        for s in range(n_strings):
            fret = chord.voicing[s] if s < len(chord.voicing) else 0
            if fret < 0:
                cell = "x"
            else:
                cell = str(fret)
            # Pad with dashes to column width
            string_rows[s] += (cell + "-" * (col_width - len(cell) - 1) + "-")

    # Wrap into lines of ~4 chords
    chords_per_line = 4
    total = len(chords)
    sections = []

    for start in range(0, total, chords_per_line):
        end = min(start + chords_per_line, total)
        width = col_width * (end - start)

        lines = []
        lines.append("  " + " " * (max_name_len + 3) + name_row[start * col_width: end * col_width])
        for s, name in enumerate(instrument.string_names):
            label = name.rjust(max_name_len)
            lines.append(f"  {label} |" + string_rows[s][start * col_width: end * col_width] + "|")
        lines.append("  " + " " * (max_name_len + 3) + time_row[start * col_width: end * col_width])

        sections.append("\n".join(lines))

    return "\n\n".join(sections)
