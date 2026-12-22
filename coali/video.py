"""Shared inference loop for the command line and Tk interface."""
from pathlib import Path

import cv2

from .counting import ACTIONS
from .model import load_pose


def frames(weights, source, counter, tracker="botsort", device="cpu", conf=0.5):
    if tracker not in ("botsort", "bytetrack"):
        raise ValueError("Unknown tracker")
    if not Path(source).is_file():
        raise FileNotFoundError(source)
    model = load_pose(weights)
    if tuple(model.names[i] for i in range(len(model.names))) != ACTIONS:
        raise ValueError("Check action IDs against configs/data.example.yaml")
    cap = cv2.VideoCapture(str(source))
    n = 0
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            result = model.track(frame, tracker=tracker + ".yaml", persist=True,
                                 conf=conf, device=device, imgsz=640, verbose=False,
                                 project=str(Path("runs").resolve()), name="track",
                                 exist_ok=True, save=False)[0]
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                for tid, cid in zip(boxes.id.int().tolist(), boxes.cls.int().tolist()):
                    counter.observe(n, tid, cid)
            n += 1
            yield result
        if not n:
            raise ValueError("No readable video frames")
    finally:
        cap.release()
        counter.finish()
