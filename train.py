"""Single-device training and comparison runs for the eight-action task."""
import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.pose.train import PoseTrainer

from coali.model import CoAliPose
from coali.counting import ACTIONS

BACKBONES = {"E": "yolov8s", "F": "yolo11n", "G": "yolo11s"}


class Experiment(PoseTrainer):
    group = "D"

    def get_model(self, cfg=None, weights=None, verbose=True):
        if tuple(self.data["names"].values()) != ACTIONS or self.data["kpt_shape"] != [17, 3]:
            raise ValueError("Check class order and kpt_shape against configs/data.example.yaml")
        if self.group in BACKBONES:
            return super().get_model(cfg, weights, verbose)
        return CoAliPose(self.group, weights, verbose)

    def validate(self):
        metrics = self.validator(self)
        metrics.pop("fitness", None)
        fit = float(metrics["metrics/mAP50-95(B)"])
        if self.best_fitness is None or fit > self.best_fitness:
            self.best_fitness = fit
        return metrics, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--group", choices=list("ABCDEFG"), default="D")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", action="store_true", help="Cache training images in RAM")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if "," in args.device:
        parser.error("Use one GPU or cpu per process")
    stem = BACKBONES.get(args.group, "yolov8n")
    weights = args.weights_dir / (stem + "-pose.pt")
    if not weights.is_file() or not args.data.is_file():
        parser.error(f"Expected {weights} and {args.data}")
    Experiment.group = args.group
    model = YOLO(str(weights.resolve()))
    model.train(
        trainer=Experiment, data=str(args.data.resolve()), epochs=args.epochs,
        batch=args.batch, imgsz=args.imgsz, workers=args.workers, device=args.device,
        optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
        seed=args.seed, deterministic=True, patience=0, fliplr=0, flipud=0,
        cache="ram" if args.cache else False, amp=args.device != "cpu",
        project=str(args.project.resolve()), name=args.group, exist_ok=False,
        save=True, plots=True,
    )
    print("Selected checkpoint:", model.trainer.best)


if __name__ == "__main__":
    main()
