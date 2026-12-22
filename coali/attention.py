import torch
import torch.nn as nn


class CA(nn.Module):
    """Residual coordinate attention shared by training and inference."""

    def __init__(self, channels: int, reduction: int = 32, alpha: float = 0.5):
        super().__init__()
        assert channels > 0
        self.alpha = alpha
        mip = max(8, channels // reduction)

        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0, bias=False)
        # CA is inserted after construction, so apply YOLO's BN defaults explicitly.
        self.bn1 = nn.BatchNorm2d(mip, eps=0.001, momentum=0.03)
        self.act = nn.Hardswish(inplace=True)
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        x_h = x.mean(dim=3, keepdim=True)          # (B, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True)          # (B, C, 1, W)

        x_w_t = x_w.permute(0, 1, 3, 2)            # (B, C, W, 1)
        y = torch.cat([x_h, x_w_t], dim=2)         # (B, C, H+W, 1)

        y = self.act(self.bn1(self.conv1(y)))      # (B, mip, H+W, 1)

        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)              # (B, mip, 1, W)

        a_h = self.sigmoid(self.conv_h(y_h))   # (B, C, H, 1) — stored for analysis
        a_w = self.sigmoid(self.conv_w(y_w))   # (B, C, 1, W) — stored for analysis

        self.a_h = a_h.detach()
        self.a_w = a_w.detach()

        attended = x * a_h * a_w
        out = x + self.alpha * (attended - x)

        return out
