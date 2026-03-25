"""
Ergonomic fingering optimizer using the Viterbi algorithm.

Given a sequence of MIDI notes, finds the optimal (string, fret) assignment
for each note that minimizes total physical effort — minimizing hand position
jumps, large fret stretches, and unnecessary string crossings.

The cost model has two components:
  emission_cost  — how hard is this position on its own
  transition_cost — how hard is it to move from the previous position to this one

Viterbi finds the globally optimal path in O(n * k^2) time where n = number
of notes and k = max candidate positions per note (typically 2–6).
"""

from typing import List, Optional
import numpy as np

from .fretboard import Position, Instrument, get_positions

HAND_SPAN = 4           # comfortable fret spread before penalty kicks in
OPEN_POSITION_LIMIT = 4  # beginner stays in frets 0-4


def emission_cost(pos: Position, difficulty: str) -> float:
    """Inherent cost of a fret position regardless of what came before."""
    cost = pos.fret * 0.05  # higher frets are marginally harder

    if pos.fret == 0:
        cost -= 0.3  # open strings are free and easy

    if difficulty == "beginner":
        if pos.fret > OPEN_POSITION_LIMIT:
            cost += (pos.fret - OPEN_POSITION_LIMIT) * 6.0
    elif difficulty == "intermediate":
        if pos.fret > 9:
            cost += (pos.fret - 9) * 1.5
    # advanced: no extra penalties

    return cost


def transition_cost(p1: Position, p2: Position, difficulty: str) -> float:
    """Cost of moving the fretting hand from position p1 to position p2."""
    fret_dist = abs(p1.fret - p2.fret)
    string_dist = abs(p1.string - p2.string)

    cost = fret_dist * 1.5 + string_dist * 0.4

    # Large position shifts require the whole hand to travel — expensive
    if fret_dist > HAND_SPAN:
        cost += (fret_dist - HAND_SPAN) * 3.5

    # Moving to/from an open string is easy (hand doesn't need to reposition much)
    if p1.fret == 0 or p2.fret == 0:
        cost *= 0.6

    return max(0.0, cost)


def viterbi_optimize(
    note_midis: List[int],
    instrument: Instrument,
    difficulty: str = "intermediate",
    allowed_strings: Optional[set] = None,
) -> List[Optional[Position]]:
    """
    Find the ergonomically optimal fingering for a MIDI note sequence.

    allowed_strings: if provided, only positions on these string numbers are
      considered (1-indexed). Used for fingerstyle voice separation — melody
      is constrained to treble strings, harmony to bass strings.

    Returns one Position per note, or None if the note cannot be placed.
    """
    # Build candidate positions per note, tracking original indices
    candidates: List[List[Position]] = []
    valid_indices: List[int] = []

    for i, midi in enumerate(note_midis):
        positions = get_positions(instrument, midi)
        if allowed_strings:
            positions = [p for p in positions if p.string in allowed_strings]
        if positions:
            candidates.append(positions)
            valid_indices.append(i)

    if not candidates:
        return [None] * len(note_midis)

    n = len(candidates)
    INF = float("inf")

    # --- Forward pass ---
    dp = [emission_cost(p, difficulty) for p in candidates[0]]
    backtrack = [[j for j in range(len(candidates[0]))]]  # self-pointers for t=0

    for i in range(1, n):
        curr = candidates[i]
        prev = candidates[i - 1]
        new_dp: List[float] = []
        new_bp: List[int] = []

        for j, curr_pos in enumerate(curr):
            e = emission_cost(curr_pos, difficulty)
            best_cost = INF
            best_k = 0
            for k, prev_pos in enumerate(prev):
                c = dp[k] + transition_cost(prev_pos, curr_pos, difficulty) + e
                if c < best_cost:
                    best_cost = c
                    best_k = k
            new_dp.append(best_cost)
            new_bp.append(best_k)

        dp = new_dp
        backtrack.append(new_bp)

    # --- Backtrack ---
    seq: List[int] = [0] * n
    seq[n - 1] = int(np.argmin(dp))
    for i in range(n - 2, -1, -1):
        seq[i] = backtrack[i + 1][seq[i + 1]]

    optimal = [candidates[i][seq[i]] for i in range(n)]

    # Map back to original note list (None for unplayable notes)
    result: List[Optional[Position]] = [None] * len(note_midis)
    for i, orig_idx in enumerate(valid_indices):
        result[orig_idx] = optimal[i]

    return result
