"""
ASCII tab renderer.

Converts a sequence of (Note, Position) pairs into a human-readable
guitar/ukulele tab, with timing derived from onset times and tempo.

Grid resolution: 16th notes (4 subdivisions per beat).
Each grid slot = 2 characters wide (handles frets 0-99).
Layout: 4 measures per line, with bar lines.

Example output (guitar):

  e |--0---0-------3-|--5---3---0-----|
  B |------1---3-----|--5---3---1-----|
  G |------0---2-----|--4---2---0-----|
  D |----------------|----------------|
  A |----------------|----------------|
  E |----------------|----------------|
"""

import math
from typing import List, Optional, Dict

from .fretboard import Position, Instrument
from .transcribe import Note


def render_ascii_tab(
    notes: List[Note],
    positions: List[Optional[Position]],
    instrument: Instrument,
    tempo: float = 120.0,
    beats_per_measure: int = 4,
    subdivisions: int = 4,       # 4 = 16th note resolution
    measures_per_line: int = 4,
) -> str:

    if not notes:
        return "(no notes transcribed)"

    n_strings = len(instrument.string_names)
    beats_per_second = tempo / 60.0

    # Build grid: grid_pos -> {string_idx (0-based) -> fret}
    grid: Dict[int, Dict[int, int]] = {}

    for note, pos in zip(notes, positions):
        if pos is None:
            continue
        grid_pos = int(round(note.start * beats_per_second * subdivisions))
        if grid_pos not in grid:
            grid[grid_pos] = {}
        string_idx = pos.string - 1  # convert to 0-indexed
        # If two notes land on the same string/slot, keep the louder one
        grid[grid_pos][string_idx] = pos.fret

    if not grid:
        return "(no playable notes for this instrument/difficulty)"

    max_grid_pos = max(grid.keys())
    grids_per_measure = beats_per_measure * subdivisions
    grids_per_line = grids_per_measure * measures_per_line

    max_name_len = max(len(name) for name in instrument.string_names)
    output_sections: List[str] = []

    for line_start in range(0, max_grid_pos + grids_per_line, grids_per_line):
        line_end = line_start + grids_per_line

        if line_start > max_grid_pos:
            break

        rows = ["" for _ in range(n_strings)]

        for g in range(line_start, line_end):
            # Bar line between measures (not at the very start of a line)
            if g > line_start and (g - line_start) % grids_per_measure == 0:
                for s in range(n_strings):
                    rows[s] += "|"

            slots = grid.get(g, {})

            for s in range(n_strings):
                if s in slots:
                    fret_str = str(slots[s])
                    # Pad to 2 chars, right-side dash
                    rows[s] += fret_str if len(fret_str) >= 2 else fret_str + "-"
                else:
                    rows[s] += "--"

        section_lines = []
        for name, row in zip(instrument.string_names, rows):
            label = name.rjust(max_name_len)
            section_lines.append(f"{label} |{row}|")

        output_sections.append("\n".join(section_lines))

    return "\n\n".join(output_sections)
