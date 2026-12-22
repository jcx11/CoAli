"""Evaluate a trained checkpoint on a named partition."""
import argparse
from pathlib import Path

from coali.model import load_pose
from coali.counting import ACTIONS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    model = load_pose(args.weights)
    if tuple(model.names.values()) != ACTIONS:
        p.error("Unexpected checkpoint label order")
    import yaml
    names = yaml.safe_load(args.data.read_text(encoding="utf-8"))["names"]
    if tuple(names.values() if isinstance(names, dict) else names) != ACTIONS:
        p.error("Check the dataset class order")
    result = model.val(data=str(args.data.resolve()), split=args.split, imgsz=args.imgsz,
                       device=args.device, batch=args.batch, workers=0, conf=0.001,
                       iou=0.7, half=False, rect=True, project=str(Path("runs").resolve()),
                       name="eval_" + args.split, plots=True)
    for metric, value in result.results_dict.items():
        if metric.startswith("metrics/"):
            print(f"{metric} = {value:.6f}")


if __name__ == "__main__":
    main()
