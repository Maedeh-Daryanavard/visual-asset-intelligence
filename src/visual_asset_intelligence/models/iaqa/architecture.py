"""Scene-aware aesthetic model extracted from research code."""

from typing import List, Optional

import timm
import torch
from torch import nn

from visual_asset_intelligence.models.iaqa.config import Config


class MultiColumnAestheticNet(nn.Module):
    def __init__(self, cfg: Config, block_indices: Optional[List[int]] = None):
        super().__init__()
        self.cfg = cfg

        # Backbone
        try:
            self.backbone = timm.create_model(
                cfg.backbone_name,
                pretrained=cfg.pretrained,
                num_classes=0,
                img_size=cfg.img_size,
            )
        except TypeError:
            self.backbone = timm.create_model(
                cfg.backbone_name, pretrained=cfg.pretrained, num_classes=0
            )

        if not hasattr(self.backbone, "blocks"):
            raise TypeError(
                f"{cfg.backbone_name!r} has no .blocks; choose a ViT variant."
            )

        if cfg.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

        total_blocks = len(self.backbone.blocks)
        if block_indices is None:
            block_indices = [2, max(0, total_blocks // 2), total_blocks - 1]
        self.block_indices = [i if i >= 0 else total_blocks + i for i in block_indices]

        self.embed_dim = getattr(self.backbone, "num_features", None) or getattr(
            self.backbone, "embed_dim"
        )
        self._pooled = []
        self._hooks = []

        # Hook to collect [mean_tokens | CLS] per tapped block
        def make_hook():
            def hook(_m, _in, out):
                if out.dim() == 3:
                    has_cls = getattr(self.backbone, "cls_token", None) is not None
                    if has_cls:
                        cls = out[:, :1, :].squeeze(1)
                        tokens = out[:, 1:, :]
                        meanp = tokens.mean(dim=1)
                        v = torch.cat([meanp, cls], dim=1)  # (B, 2C)
                    else:
                        v = out.mean(dim=1)
                else:
                    v = out.mean(dim=(2, 3))
                self._pooled.append(v)

            return hook

        for i, blk in enumerate(self.backbone.blocks):
            if i in self.block_indices:
                self._hooks.append(blk.register_forward_hook(make_hook()))

        # Scene embedding
        scene_extra = 0
        if cfg.use_scene_cond:
            self.scene_embed = nn.Embedding(cfg.num_scenes, cfg.scene_embed_dim)
            scene_extra = cfg.scene_embed_dim
        else:
            self.scene_embed = None

        per_block_dim = self.embed_dim * 2  # mean + CLS
        concat_dim = per_block_dim * len(self.block_indices) + scene_extra
        hid = max(256, concat_dim // 2)
        self.drop = nn.Dropout(cfg.dropout)

        # ===== Column A: Scene-aware MoE (generic + s3 + s9) =====
        def mlp_A(out_dim):
            return nn.Sequential(
                nn.LayerNorm(concat_dim),
                nn.Linear(concat_dim, hid),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(hid, out_dim),
            )

        self.A_score_g = mlp_A(1)
        self.A_score_3 = mlp_A(1)
        self.A_score_9 = mlp_A(1)
        self.A_attr_g = mlp_A(len(cfg.attr_cols))
        self.A_attr_3 = mlp_A(len(cfg.attr_cols))
        self.A_attr_9 = mlp_A(len(cfg.attr_cols))

        # deterministic A gate (no dropout)
        gate_in_A = scene_extra if cfg.use_scene_cond else concat_dim
        self.A_gate = nn.Sequential(
            nn.Linear(gate_in_A, 64),
            nn.SiLU(),
            nn.Linear(64, 3),  # [generic, s3, s9]
        )

        # ===== Column B: All-scenes head (plain) =====
        def mlp_B(out_dim):
            return nn.Sequential(
                nn.LayerNorm(concat_dim),
                nn.Linear(concat_dim, hid),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(hid, out_dim),
            )

        self.B_score = mlp_B(1)
        self.B_attr = mlp_B(len(cfg.attr_cols))

        # ===== Fusion gate (mix Column A and B), deterministic =====
        gate_in_F = scene_extra if cfg.use_scene_cond else concat_dim
        self.F_gate = nn.Sequential(
            nn.Linear(gate_in_F, 64),
            nn.SiLU(),
            nn.Linear(64, 2),  # [wA, wB]
        )
        # learnable global fusion bias
        self.fusion_bias = nn.Parameter(torch.zeros(2))

        # Attr per-dim activation masks
        mask_01 = [1 if cfg.attribute_scales[a] == "0-1" else 0 for a in cfg.attr_cols]
        mask_11 = [1 if cfg.attribute_scales[a] == "-1-1" else 0 for a in cfg.attr_cols]
        self.register_buffer("mask_01", torch.tensor(mask_01, dtype=torch.bool))
        self.register_buffer("mask_11", torch.tensor(mask_11, dtype=torch.bool))

        # store shapes for heads
        self.concat_dim = concat_dim

    def _gather(self, x: torch.Tensor) -> torch.Tensor:
        self._pooled.clear()
        _ = self.backbone.forward_features(x)
        return torch.cat(self._pooled, dim=1)

    def _apply_attr_activation(self, raw: torch.Tensor) -> torch.Tensor:
        out = raw.clone()
        if self.mask_01.any():
            out[:, self.mask_01] = torch.sigmoid(out[:, self.mask_01])
        if self.mask_11.any():
            out[:, self.mask_11] = torch.tanh(out[:, self.mask_11])
        return out

    def forward(self, x: torch.Tensor, scenes: torch.Tensor):
        h = self._gather(x)
        if self.scene_embed is not None:
            s = self.scene_embed(scenes)
            gateA_in = s
            gateF_in = s
            h = torch.cat([h, s], dim=1)
        else:
            gateA_in = h
            gateF_in = h

        h = self.drop(h)

        # Column A (MoE)
        sg, s3, s9 = self.A_score_g(h), self.A_score_3(h), self.A_score_9(h)
        ag, a3, a9 = self.A_attr_g(h), self.A_attr_3(h), self.A_attr_9(h)
        wA = torch.softmax(self.A_gate(gateA_in), dim=1)  # (B,3)

        # Optional hard routing: zero s3/s9 for other scenes
        if self.cfg.hard_route_39:
            not_39 = ~((scenes == 3) | (scenes == 9))
            wA = wA.clone()
            wA[not_39, 1] = 0.0
            wA[not_39, 2] = 0.0
            wA = wA / (wA.sum(dim=1, keepdim=True) + 1e-8)

        wg, w3, w9 = wA[:, 0:1], wA[:, 1:2], wA[:, 2:3]
        A_score_raw = wg * sg + w3 * s3 + w9 * s9
        A_attr_raw = wg * ag + w3 * a3 + w9 * a9

        # Score outputs: optional sigmoid
        if self.cfg.score_without_sigmoid:
            A_score = A_score_raw.squeeze(1)  # raw
        else:
            A_score = torch.sigmoid(A_score_raw.squeeze(1))
        A_attr = self._apply_attr_activation(A_attr_raw)

        # Column B (plain)
        if self.cfg.score_without_sigmoid:
            B_score = self.B_score(h).squeeze(1)
        else:
            B_score = torch.sigmoid(self.B_score(h).squeeze(1))
        B_attr = self._apply_attr_activation(self.B_attr(h))

        # Fusion (with optional scene prior)
        f_logits = self.F_gate(gateF_in) + self.fusion_bias
        if self.cfg.fusion_scene_bias:
            bias_A = torch.where(
                (scenes == 3) | (scenes == 9),
                torch.tensor(0.5, device=x.device),
                torch.tensor(-0.5, device=x.device),
            )
            bias_B = -bias_A
            f_logits = f_logits + torch.stack([bias_A, bias_B], dim=1)
        wF = torch.softmax(f_logits, dim=1)  # (B,2): [wA, wB]
        wA_f, wB_f = wF[:, 0:1], wF[:, 1:2]

        fused_score = (wA_f.squeeze(1) * A_score) + (wB_f.squeeze(1) * B_score)
        fused_attr = (wA_f * A_attr) + (wB_f * B_attr)

        aux = {"wA": wA, "wF": wF}
        return fused_score, fused_attr, A_score, A_attr, B_score, B_attr, aux
