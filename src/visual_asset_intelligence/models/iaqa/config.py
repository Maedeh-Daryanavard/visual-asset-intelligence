"""Configuration for the pretrained IAQA model."""

from dataclasses import dataclass
from typing import Any


@dataclass
class Config:
    """Inference configuration reconstructed from a checkpoint."""

    backbone_name: str
    img_size: int
    num_scenes: int
    use_scene_cond: bool
    scene_embed_dim: int
    attr_cols: tuple[str, ...]
    attribute_scales: dict[str, str]
    attribute_target: str
    score_scale: str
    dropout: float
    hard_route_39: bool
    fusion_scene_bias: bool
    score_without_sigmoid: bool
    use_tta: int

    pretrained: bool = False
    freeze_backbone: bool = True

    @classmethod
    def from_checkpoint(
        cls,
        cfg: dict[str, Any],
    ) -> "Config":
        """Load the original architecture configuration."""

        config = cls(
            backbone_name=cfg["backbone_name"],
            img_size=int(cfg["img_size"]),
            num_scenes=int(cfg["num_scenes"]),
            use_scene_cond=cfg["use_scene_cond"],
            scene_embed_dim=int(cfg["scene_embed_dim"]),
            attr_cols=tuple(cfg["attr_cols"]),
            attribute_scales=dict(cfg["attribute_scales"]),
            attribute_target=cfg["attribute_target"],
            score_scale=cfg["score_scale"],
            dropout=float(cfg["dropout"]),
            hard_route_39=cfg["hard_route_39"],
            fusion_scene_bias=cfg["fusion_scene_bias"],
            score_without_sigmoid=cfg["score_without_sigmoid"],
            use_tta=int(cfg["use_tta"]),
        )

        if len(config.attr_cols) != 11:
            raise ValueError("Expected 11 aesthetic attributes.")

        if config.num_scenes != 10:
            raise ValueError("Expected 10 scene categories.")

        if config.use_tta not in (0, 1, 2):
            raise ValueError("Unsupported TTA configuration.")

        if config.attribute_target != "native":
            raise ValueError("Expected native attribute ranges.")

        return config
