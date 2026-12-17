"""Early-fusion baseline (I9) and unimodal variants (I10).

The chosen inputs are concatenated on the channel axis and fed to one UNet
with an ImageNet-pretrained ResNet-34 encoder, as in BRIGHT's UNet baseline.
``inputs=["sar", "footprint"]`` gives the SAR-only model, and
``inputs=["optical", "footprint"]`` the optical-only one.
"""
from __future__ import annotations

import torch
import torch.nn as nn

CHANNELS = {"optical": 3, "sar": 1, "footprint": 1}


def assemble_input(batch: dict, inputs: list[str]) -> torch.Tensor:
    return torch.cat([batch[k] for k in inputs], dim=1)


class EarlyFusionUNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        inputs: list[str] = ("optical", "sar", "footprint"),
        encoder: str = "resnet34",
        encoder_weights: str | None = "imagenet",
    ) -> None:
        super().__init__()
        import segmentation_models_pytorch as smp

        self.inputs = list(inputs)
        unknown = set(self.inputs) - set(CHANNELS)
        if unknown:
            raise ValueError(f"unknown inputs {unknown}")
        in_ch = sum(CHANNELS[k] for k in self.inputs)
        self.net = smp.Unet(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=in_ch,
            classes=num_classes,
        )

    def forward(self, batch: dict) -> torch.Tensor:
        return self.net(assemble_input(batch, self.inputs))
