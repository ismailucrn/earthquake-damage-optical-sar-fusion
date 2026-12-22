"""Two-branch UNet: one encoder per modality, shared decoder.

By default both encoders are ResNet-34. ``sar_encoder`` gives the SAR branch its own architecture
(e.g. EfficientNet-B2); its features are then mapped to the optical channel widths with a 1×1
convolution + BatchNorm per scale before fusion, so the gate and the decoder are unchanged.

At every encoder scale the features are fused as
    F = w_opt * F_opt + w_sar * F_sar
``fusion="fixed"`` uses w = (0.5, 0.5) (the ungated ablation);
``fusion="gate"`` predicts (w_opt, w_sar) per sample with ReliabilityGate.
The footprint channel is given to both encoders. ``sar_features=True`` replaces the single SAR channel of the
SAR branch by SAR-specific channels (log amplitude, Lee-filtered amplitude, local coefficient of variation,
ratio-of-averages edges; see sar_features.py); the optical branch keeps RGB with ImageNet statistics.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..corruptions import SarScale
from .gate import ReliabilityGate
from .sar_features import CHANNELS as SAR_CHANNELS, SarFeatures


def _decode(net, features):
    try:
        return net.decoder(features)
    except TypeError:  # older segmentation_models_pytorch
        return net.decoder(*features)


class TwoBranchUNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        fusion: str = "gate",
        encoder: str = "resnet34",
        encoder_weights: str | None = "imagenet",
        use_footprint: bool = True,
        gate_hidden: int = 64,
        gate_use_features: bool = True,
        sar_stats: dict | None = None,
        sar_encoder: str | None = None,
        sar_encoder_weights: str | None = "same",
        sar_features: bool = False,
        sar_window: int = 7,
        cross_modal_dim: int = 0,
        cross_modal_scale: int = 4,
    ) -> None:
        super().__init__()
        import segmentation_models_pytorch as smp

        if fusion not in ("fixed", "gate"):
            raise ValueError(f"fusion must be 'fixed' or 'gate', got {fusion!r}")
        self.fusion = fusion
        self.use_footprint = use_footprint
        fp = 1 if use_footprint else 0
        self.opt_net = smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights,
                                in_channels=3 + fp, classes=num_classes)
        sar_name = sar_encoder or encoder
        sar_w = encoder_weights if sar_encoder_weights == "same" else sar_encoder_weights
        self.scale = SarScale.from_stats(sar_stats or {"mean": 0.0, "std": 1.0, "log": False})
        self.sar_features = SarFeatures(self.scale, sar_window) if sar_features else None
        n_sar = len(SAR_CHANNELS) if sar_features else 1
        sar_unet = smp.Unet(encoder_name=sar_name, encoder_weights=sar_w, in_channels=n_sar + fp, classes=num_classes)
        self.sar_encoder = sar_unet.encoder  # decoder/head of the SAR UNet are discarded
        c_opt, c_sar = self.opt_net.encoder.out_channels, self.sar_encoder.out_channels
        if len(c_opt) != len(c_sar):
            raise ValueError(f"encoders {encoder} and {sar_name} have different depths")
        # per-scale 1x1 projections (identity where widths already match); scale 0 is the raw input, not fused
        self.sar_proj = nn.ModuleList(
            nn.Identity() if a == b else nn.Sequential(nn.Conv2d(b, a, 1, bias=False), nn.BatchNorm2d(a))
            for a, b in zip(c_opt[1:], c_sar[1:]))
        self.gate = (ReliabilityGate(feat_dim=self.opt_net.encoder.out_channels[-1], hidden=gate_hidden,
                                     use_features=gate_use_features) if fusion == "gate" else None)
        # common embeddings for the cross-modal alignment loss (training only; not used for prediction)
        self.cross_modal_scale = cross_modal_scale
        if cross_modal_dim > 0:
            c = c_opt[cross_modal_scale]
            head = lambda: nn.Sequential(nn.Conv2d(c, c, 1), nn.ReLU(inplace=True), nn.Conv2d(c, cross_modal_dim, 1))
            self.xm_opt, self.xm_sar = head(), head()
        else:
            self.xm_opt = self.xm_sar = None
        self.cross_modal_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        self.last_weights: torch.Tensor | None = None
        self.weights_for_loss: torch.Tensor | None = None  # same, with grad (gate supervision)

    def _inputs(self, batch):
        sar = batch["sar"] if self.sar_features is None else self.sar_features(batch["sar"])
        if self.use_footprint:
            return (torch.cat([batch["optical"], batch["footprint"]], 1),
                    torch.cat([sar, batch["footprint"]], 1))
        return batch["optical"], sar

    def forward(self, batch: dict) -> torch.Tensor:
        x_opt, x_sar = self._inputs(batch)
        f_opt = self.opt_net.encoder(x_opt)
        f_sar = self.sar_encoder(x_sar)
        f_sar = [f_sar[0]] + [proj(f) for proj, f in zip(self.sar_proj, f_sar[1:])]
        if self.xm_opt is not None:
            k = self.cross_modal_scale
            self.cross_modal_pair = (self.xm_opt(f_opt[k]), self.xm_sar(f_sar[k]))
        b = x_opt.shape[0]
        if self.gate is None:
            w = torch.full((b, 2), 0.5, device=x_opt.device, dtype=f_opt[-1].dtype)
        else:
            w = self.gate(batch, f_opt[-1], f_sar[-1], self.scale)
        self.last_weights = w.detach()
        self.weights_for_loss = w if self.gate is not None else None
        wo, ws = w[:, 0].view(b, 1, 1, 1), w[:, 1].view(b, 1, 1, 1)
        fused = [f_opt[0]] + [wo * a + ws * s for a, s in zip(f_opt[1:], f_sar[1:])]
        return self.opt_net.segmentation_head(_decode(self.opt_net, fused))
