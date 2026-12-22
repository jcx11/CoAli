"""YOLOv8n-pose with optional residual CA and WIoU v1.

Adapted from Ultralytics' PoseModel and BboxLoss (AGPL-3.0).
"""
import sys
from pathlib import Path
from types import ModuleType

import torch
import yaml
from ultralytics import YOLO
from ultralytics.nn.tasks import PoseModel
from ultralytics.utils.loss import BboxLoss, bbox2dist, bbox_iou

from . import attention

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "coali.yaml"


def wiou_v1(pred, target, eps=1e-7):
    """Per-box loss for matched xyxy boxes. Detach only the enclosing diagonal."""
    iou = bbox_iou(pred, target, xywh=False, eps=eps)
    span = torch.maximum(pred[..., 2:], target[..., 2:]) - torch.minimum(
        pred[..., :2], target[..., :2]
    )
    delta = (pred[..., :2] + pred[..., 2:] - target[..., :2] - target[..., 2:]) / 2
    distance = delta.square().sum(-1, keepdim=True)
    diagonal = span.square().sum(-1, keepdim=True).detach()
    return (1 - iou) * torch.exp(distance / (diagonal + 2 * eps))


class WiseBoxLoss(BboxLoss):
    """Keep distribution focal loss and the foreground weighting unchanged."""

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        loss = wiou_v1(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        box = (loss * weight).sum() / target_scores_sum
        dfl = pred_dist.new_zeros(())
        if self.dfl_loss:
            bins = self.dfl_loss.reg_max
            ltrb = bbox2dist(anchor_points, target_bboxes, bins - 1)
            errors = self.dfl_loss(pred_dist[fg_mask].view(-1, bins), ltrb[fg_mask])
            dfl = (errors * weight).sum() / target_scores_sum
        return box, dfl


def remap(source):
    """Restore the original head indices while constructing the stock backbone."""
    if isinstance(source, list):
        return [remap(i) for i in source]
    return source - 1 if source >= 10 else source


class CoAliPose(PoseModel):
    def __init__(self, group="D", weights=None, verbose=False):
        if group not in ("A", "B", "C", "D"):
            raise ValueError("Choose group A, B, C or D")
        graph = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        if graph["backbone"][-1] != [-1, 1, "CA", []]:
            raise ValueError("Expected CA immediately after SPPF")
        base = dict(graph, backbone=graph["backbone"][:-1],
                    head=[[remap(f), *rest] for f, *rest in graph["head"]])
        super().__init__(base, ch=3, nc=8, verbose=verbose)
        self.group = group
        # Transfer matching head tensors before inserting the extra layer.
        if weights is not None:
            if len(weights.model) != 23 or weights.model[-1].kpt_shape[0] != 17:
                raise ValueError("Initialize from stock yolov8n-pose.pt")
            self.load(weights, verbose=verbose)
        if group in ("B", "D"):
            ca = attention.CA(self.model[9].cv2.conv.out_channels, alpha=0.5)
            ca.type = "CA"
            ca.np = sum(p.numel() for p in ca.parameters())
            self.model.insert(10, ca)
            sources = set()
            for i, (layer, spec) in enumerate(zip(self.model, graph["backbone"] + graph["head"])):
                layer.i, layer.f = i, spec[0]
                for f in layer.f if isinstance(layer.f, list) else [layer.f]:
                    if f != -1:
                        sources.add(f)
            self.save = sorted(sources)
            self.yaml = graph

    def init_criterion(self):
        criterion = super().init_criterion()
        if self.group in ("C", "D"):
            criterion.bbox_loss = WiseBoxLoss(self.model[-1].reg_max).to(criterion.device)
        return criterion


def load_pose(path):
    """Load a trusted local checkpoint, including the original CA module path."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    package = "ultralytics.nn.Attmodules"
    sys.modules.setdefault(package, ModuleType(package))
    sys.modules.setdefault(package + ".CA", attention)
    model = YOLO(str(path), task="pose")
    if model.task != "pose" or len(model.names) != 8:
        raise ValueError("Use a trained eight-class pose checkpoint")
    return model
