"""Inference-only implementation of the original two-IF hybrid student.

Adapted from the user's VIT-teacher-SNN-3.ipynb deployment implementation.
No teacher, training adapter, pretrained download, or persistent membrane state.
"""

import torch
from torch import nn
from torchvision.models import resnet18

from visual_asset_intelligence.models.hybrid_student.config import (
    ATTRIBUTE_SCALES,
    StudentConfig,
)


def two_if_head(current1, fc2, time_steps: int):
    """Simulate both IF layers exactly as in the trained SNN forward path."""
    v1 = torch.full_like(current1, 0.5)
    v2 = current1.new_full((len(current1), fc2.out_features), 0.5)
    sum2 = torch.zeros_like(v2)
    current1 = current1.clamp(0, 1)
    for _ in range(time_steps):
        v1 = v1 + current1
        sp1 = (v1 - 1 >= 0).to(v1.dtype)
        v1 = v1 - sp1
        v2 = v2 + fc2(sp1)
        sp2 = (v2 - 1 >= 0).to(v2.dtype)
        v2 = v2 - sp2
        sum2 = sum2 + sp2
    return sum2 / float(time_steps)


class HybridStudent(nn.Module):
    """ResNet-18 visual encoder and scene-conditioned two-IF head."""

    def __init__(self, config: StudentConfig = StudentConfig()):
        super().__init__()
        self.config = config
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.encoder.avgpool = nn.AdaptiveAvgPool2d((2, 2))
        self.visual_dim = 512 * 4
        self.scene = nn.Embedding(config.num_scenes, 32)
        self.norm = nn.LayerNorm(self.visual_dim + 32)
        self.fc1 = nn.Linear(self.visual_dim + 32, 512)
        self.fc2 = nn.Linear(512, 256)
        self.readout = nn.Linear(256, 12)
        self.dropout = nn.Dropout(0.1)
        self.register_buffer(
            "is01",
            torch.tensor(
                [ATTRIBUTE_SCALES[name] == "0-1" for name in config.attributes],
                dtype=torch.bool,
            ),
        )
        self.register_buffer("score_mu", torch.tensor(0.0))
        self.register_buffer("score_sd", torch.tensor(1.0))

    def decode(self, h):
        raw = self.readout(h)
        score = self.score_mu + self.score_sd * raw[:, :1]
        attrs = torch.where(self.is01[None, :], raw[:, 1:].sigmoid(), raw[:, 1:].tanh())
        return torch.cat([score, attrs], 1)

    def forward(self, x, scenes):
        z = self.encoder(x)
        current1 = self.fc1(
            self.dropout(self.norm(torch.cat([z, self.scene(scenes)], 1)))
        )
        h2 = two_if_head(current1, self.fc2, self.config.time_steps)
        return self.decode(h2)
