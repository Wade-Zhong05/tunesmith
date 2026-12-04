"""Soft penalties for excessive exact melodic phrase repetition.

Contexts contain completed notes and onset gaps, rather than REMI syntax tokens.
Two occurrences remain unpenalized. Matching 4/8-note contexts and consecutive
2-16-note cycles receive soft continuation penalties. This is a decoding heuristic,
not a measure of musical quality.

AI attribution: OpenAI Codex, 2026-12-04, following the author's listening feedback.
See ATTRIBUTION.md.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict


class MelodyRepetitionPenalty:
    def __init__(self, strength: float, lengths: tuple[int, ...] = (4, 8), max_copies: int = 2):
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("repetition penalty must be finite and nonnegative")
        if not lengths or any(n < 2 for n in lengths) or max_copies < 1:
            raise ValueError("phrase lengths must be at least two and max_copies must be positive")
        self.strength = float(strength)
        self.lengths = tuple(sorted(set(lengths)))
        self.max_copies = max_copies
        self.notes: list[tuple[int, int, int]] = []  # onset, pitch token, duration token
        self.continuations: dict[tuple, Counter] = defaultdict(Counter)

    @staticmethod
    def _context(notes: list[tuple[int, int, int]], next_onset: int) -> tuple:
        """Ignore absolute start time and velocity, but retain pitch, duration and rhythm."""
        return tuple((pitch, duration, (notes[i+1][0] if i+1 < len(notes) else next_onset) - onset)
                     for i, (onset, pitch, duration) in enumerate(notes))

    def add_note(self, onset: int, pitch: int, duration: int) -> None:
        for length in self.lengths:
            if len(self.notes) >= length - 1:
                context = self._context(self.notes[-(length-1):], onset)
                self.continuations[context][pitch] += 1
        self.notes.append((onset, pitch, duration))

    def penalties(self, next_onset: int) -> dict[int, float]:
        penalties: dict[int, float] = {}
        for length in self.lengths:
            if len(self.notes) < length - 1:
                continue
            context = self._context(self.notes[-(length-1):], next_onset)
            for pitch, count in self.continuations.get(context, {}).items():
                if count >= self.max_copies:
                    penalty = self.strength * min(3, count - self.max_copies + 1)
                    penalties[pitch] = max(penalties.get(pitch, 0.0), penalty)
        # Catch short ostinatos before another whole copy starts, rather than
        # waiting for a longer n-gram to finish. Gaps include the next onset, so
        # changed rhythm can still be a variation instead of an exact cycle.
        history = self._context(self.notes, next_onset)
        for period in range(2, min(16, len(history) // 2) + 1):
            block = history[-period:]
            copies = 1
            while ((copies + 1) * period <= len(history)
                   and history[-(copies+1)*period:-copies*period] == block):
                copies += 1
            if copies >= self.max_copies:
                pitch = block[0][0]
                penalty = self.strength * min(4, copies - self.max_copies + 1)
                penalties[pitch] = max(penalties.get(pitch, 0.0), penalty)
        return penalties
