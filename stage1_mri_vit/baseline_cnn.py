"""Baseline 3D CNN — the 'old model' for Phase 16 comparison.

Same input/output contract as the ViT so the comparison is fair:
forward(x) -> logits, encode(x) -> embedding.
"""

from __future__ import annotations

import torch.nn as nn


class BaselineCNN3D(nn.Module):
    def __init__(self, in_ch=1, base=32, num_classes=3, embed_out=256):
        super().__init__()
        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv3d(c_in, c_out, 3, padding=1), nn.BatchNorm3d(c_out), nn.ReLU(),
                nn.Conv3d(c_out, c_out, 3, padding=1), nn.BatchNorm3d(c_out), nn.ReLU(),
                nn.MaxPool3d(2))
        self.features = nn.Sequential(block(in_ch, base), block(base, base * 2),
                                      block(base * 2, base * 4),
                                      nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.embed_head = nn.Sequential(nn.Linear(base * 4, embed_out), nn.ReLU(),
                                        nn.Dropout(0.3))
        self.classifier = nn.Linear(embed_out, num_classes)

    def encode(self, x):
        return self.embed_head(self.features(x))

    def forward(self, x):
        return self.classifier(self.encode(x))
