"""Write per-track action segments and aggregate counts as JSON."""
import argparse
import json
from pathlib import Path

from coali.counting import ACTIONS, CounterByTrack, score
from coali.video import frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--tracker", choices=["botsort", "bytetrack"], default="botsort")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--device", default="cpu")
    p.add_argument("--quality", type=float)
    p.add_argument("--penalty", type=float, default=0.0)
    p.add_argument("--output", type=Path, default=Path("runs/counts.json"))
    a = p.parse_args()
    if not 0 <= a.conf <= 1 or (a.penalty and a.quality is None):
        p.error("Use a confidence in [0,1] and specify --quality when scoring")
    counter = CounterByTrack()
    count = sum(1 for _ in frames(a.weights, a.video, counter, a.tracker, a.device, a.conf))
    data = dict(frames=count, tracker=a.tracker, confidence=a.conf,
                counts={k: counter.counts[k] for k in ACTIONS},
                segments=sorted(counter.events, key=lambda e: e["start"]))
    if a.quality is not None:
        base, total = score(counter.counts, a.quality, a.penalty)
        data.update(quality=a.quality, penalty=a.penalty, base=base, total=total)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print(data["counts"], a.output)


if __name__ == "__main__":
    main()
