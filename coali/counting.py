"""Per-track state switching and example difficulty coefficients."""
from collections import Counter
from dataclasses import dataclass

ACTIONS = ("cross_jump", "jumping_jack", "alternating_feet_jump", "side_step",
           "feet_together_jump", "feet_together_side_jump", "hook_step_jump", "lunge_jump")
DIFFICULTY = dict(zip(ACTIONS, (2.5, 1.3, 1.5, 1.8, 1.0, 1.2, 2.0, 3.0)))
LONG = {"feet_together_jump", "alternating_feet_jump", "hook_step_jump"}


@dataclass
class Segment:
    action: str
    start: int
    last: int
    candidate: str = ""
    streak: int = 0


class CounterByTrack:
    def __init__(self):
        self.tracks = {}
        self.counts = Counter()
        self.events = []

    def _close(self, tid, state, stop):
        if stop - state.start >= (20 if state.action in LONG else 10):
            self.counts[state.action] += 1
            self.events.append(dict(track=tid, action=state.action, start=state.start, stop=stop))

    def observe(self, frame, tid, cid):
        label = ACTIONS[cid]
        if tid not in self.tracks:
            self.tracks[tid] = Segment(label, frame, frame)
            return
        state = self.tracks[tid]
        if frame <= state.last:
            raise ValueError("Expected increasing frame indices for each track")
        if frame != state.last + 1:
            state.streak = 0
        state.last = frame
        if label == state.action:
            state.streak = 0
            return
        state.streak = state.streak + 1 if label == state.candidate else 1
        state.candidate = label
        if state.streak == 5:
            start = frame - 4
            self._close(tid, state, start)
            self.tracks[tid] = Segment(label, start, frame)

    def finish(self):
        for tid, state in self.tracks.items():
            self._close(tid, state, state.last + 1)
        self.tracks.clear()


def score(counts, quality, penalty):
    if not 0 <= quality <= 1 or not 0 <= penalty < float("inf"):
        raise ValueError("Quality must be within [0,1] and penalty nonnegative")
    base = sum(counts.get(key, 0) * value for key, value in DIFFICULTY.items())
    return base, max(0, base * quality - penalty)
