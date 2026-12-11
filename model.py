"""Tiny CNN + attention pooling: log-mel of the last 1 s -> "has the speaker finished?" (~93k parameters)."""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2 (halves frequency and time)."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(c_out)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(torch.relu(self.bn(self.conv(x))))


class TurnDetector(nn.Module):
    def __init__(self, n_mels=64):
        super().__init__()
        # Per-band mean/std of the training data, saved inside the model
        self.register_buffer("mean", torch.zeros(n_mels))
        self.register_buffer("std", torch.ones(n_mels))
        self.blocks = nn.Sequential(ConvBlock(1, 32), ConvBlock(32, 64), ConvBlock(64, 128))
        self.score = nn.Linear(128, 1)   # how important is each time step?
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(128, 1)     # final yes/no score (logit)

    def forward(self, x, return_attention=False):
        """x: (batch, 64 mels, 98 frames for 1 s) log-mel -> logit (batch,)."""
        x = (x - self.mean[:, None]) / self.std[:, None]
        h = self.blocks(x.unsqueeze(1))                  # (B, 128, 8 freq, 12 time)
        h = h.mean(dim=2).transpose(1, 2)                # average over frequency -> (B, 12, 128)
        w = torch.softmax(self.score(h).squeeze(-1), dim=1)   # attention weights over time, sum to 1
        pooled = (w.unsqueeze(-1) * h).sum(dim=1)       # weighted average -> (B, 128)
        logit = self.out(self.drop(pooled)).squeeze(-1)
        if return_attention:
            return logit, w
        return logit
