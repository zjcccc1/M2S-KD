from __future__ import absolute_import, division, print_function

import math

import torch
from torch import nn
from torch.nn import functional as F


BN_MOMENTUM = 0.1
DEFAULT_EVENT_WEIGHT_FLOOR = 0.10


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=1,
                 groups=1, activate=True):
        layers = [
            nn.Conv2d(
                in_channels, out_channels, kernel_size,
                padding=kernel_size // 2, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM),
        ]
        if activate:
            layers.append(nn.ReLU(inplace=True))
        super(ConvNormAct, self).__init__(*layers)


class ContextGate(nn.Module):
    def __init__(self, channels):
        super(ContextGate, self).__init__()
        hidden = max(16, channels // 4)
        self.mask = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        self.transform = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.LayerNorm([hidden, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.transform[-1].weight)
        nn.init.zeros_(self.transform[-1].bias)

    def forward(self, feature):
        batch, channels, height, width = feature.shape
        values = feature.reshape(batch, channels, height * width)
        weights = self.mask(feature).reshape(batch, 1, height * width)
        weights = F.softmax(weights, dim=-1).transpose(1, 2)
        context = torch.bmm(values, weights).reshape(
            batch, channels, 1, 1)
        return 2.0 * torch.sigmoid(self.transform(context)) - 1.0


class BidirectionalFeatureEnhancement(nn.Module):
    def __init__(self, channels, bottleneck):
        super(BidirectionalFeatureEnhancement, self).__init__()
        self.rgb_projection = ConvNormAct(channels, bottleneck)
        self.event_projection = ConvNormAct(channels, bottleneck)
        self.rgb_gate = ContextGate(bottleneck)
        self.event_gate = ContextGate(bottleneck)
        self.mix = ConvNormAct(bottleneck * 4, bottleneck)
        self.spatial_refine = ConvNormAct(
            bottleneck, bottleneck, kernel_size=3, groups=bottleneck)
        self.output = ConvNormAct(bottleneck, channels, activate=False)

    def forward(self, rgb, event):
        rgb_low = self.rgb_projection(rgb)
        event_low = self.event_projection(event)
        rgb_refined = rgb_low * (1.0 + self.event_gate(event_low))
        event_refined = event_low * (1.0 + self.rgb_gate(rgb_low))
        stacked = torch.stack((rgb_refined, event_refined), dim=1)
        fused = torch.cat((
            rgb_refined,
            event_refined,
            stacked.max(dim=1)[0],
            stacked.mean(dim=1),
        ), dim=1)
        fused = self.spatial_refine(self.mix(fused))
        return self.output(fused), rgb_low, event_low


def adaptive_instance_normalization(content, style, eps=1e-5):
    content_mean = content.mean(dim=(2, 3), keepdim=True)
    style_mean = style.mean(dim=(2, 3), keepdim=True)
    content_var = content.var(
        dim=(2, 3), keepdim=True, unbiased=False)
    style_var = style.var(dim=(2, 3), keepdim=True, unbiased=False)
    normalized = (content - content_mean) / torch.sqrt(content_var + eps)
    return normalized * torch.sqrt(style_var + eps) + style_mean


class DeepFeatureCalibration(nn.Module):
    def __init__(self, bottleneck, out_channels, pool_size, heads=4):
        super(DeepFeatureCalibration, self).__init__()
        if bottleneck % heads != 0:
            raise ValueError("DFC bottleneck must be divisible by heads.")
        self.pool_size = pool_size
        self.heads = heads
        self.head_channels = bottleneck // heads
        self.scale = self.head_channels ** -0.5
        self.rgb_q = nn.Conv2d(bottleneck, bottleneck, 1, bias=False)
        self.rgb_k = nn.Conv2d(bottleneck, bottleneck, 1, bias=False)
        self.rgb_v = nn.Conv2d(bottleneck, bottleneck, 1, bias=False)
        self.event_q = nn.Conv2d(bottleneck, bottleneck, 1, bias=False)
        self.event_k = nn.Conv2d(bottleneck, bottleneck, 1, bias=False)
        self.event_v = nn.Conv2d(bottleneck, bottleneck, 1, bias=False)
        self.merge = ConvNormAct(bottleneck * 2, bottleneck)
        self.output = ConvNormAct(bottleneck, out_channels, activate=False)

    def _tokens(self, tensor):
        batch, _, height, width = tensor.shape
        tensor = tensor.reshape(
            batch, self.heads, self.head_channels, height * width)
        return tensor.transpose(2, 3)

    def _feature_map(self, tokens):
        batch = tokens.shape[0]
        return tokens.transpose(2, 3).reshape(
            batch, self.heads * self.head_channels,
            self.pool_size, self.pool_size)

    def _cross_attention(self, query, key, value):
        attention = torch.matmul(
            query, key.transpose(-1, -2)) * self.scale
        return torch.matmul(F.softmax(attention, dim=-1), value)

    def forward(self, rgb, event):
        output_size = rgb.shape[-2:]
        rgb = F.adaptive_avg_pool2d(rgb, self.pool_size)
        event = F.adaptive_avg_pool2d(event, self.pool_size)
        rgb_from_event = self._cross_attention(
            self._tokens(self.rgb_q(rgb)),
            self._tokens(self.event_k(event)),
            self._tokens(self.event_v(event)),
        )
        event_from_rgb = self._cross_attention(
            self._tokens(self.event_q(event)),
            self._tokens(self.rgb_k(rgb)),
            self._tokens(self.rgb_v(rgb)),
        )
        rgb_from_event = self._feature_map(rgb_from_event)
        event_from_rgb = self._feature_map(event_from_rgb)
        rgb_aligned = adaptive_instance_normalization(rgb, rgb_from_event)
        event_aligned = adaptive_instance_normalization(event, event_from_rgb)
        fused = self.output(self.merge(
            torch.cat((rgb_aligned, event_aligned), dim=1)))
        return F.interpolate(
            fused, size=output_size, mode="bilinear",
            align_corners=False)


class DynamicAlpha(nn.Module):
    def __init__(self, bottleneck, initial_alpha=0.1):
        super(DynamicAlpha, self).__init__()
        hidden = max(16, bottleneck // 4)
        initial_logit = math.log(initial_alpha / (1.0 - initial_alpha))
        self.predictor = nn.Sequential(
            nn.Linear(bottleneck * 3, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.constant_(self.predictor[-1].bias, initial_logit)

    def forward(self, rgb, event):
        rgb = F.adaptive_avg_pool2d(rgb, 1).flatten(1)
        event = F.adaptive_avg_pool2d(event, 1).flatten(1)
        statistics = torch.cat(
            (rgb, event, torch.abs(rgb - event)), dim=1)
        return torch.sigmoid(
            self.predictor(statistics)).reshape(-1, 1, 1, 1)


class HierarchicalFusion(nn.Module):
    """Hierarchical RGB–Event fusion with BFE and DFC."""

    def __init__(self, rgb_channels, event_channels, bottleneck,
                 pool_size=None, initial_alpha=0.1,
                 initial_event_weight=0.5, initial_bfe_scale=0.1,
                 fusion_mode="full",
                 event_weight_floor=DEFAULT_EVENT_WEIGHT_FLOOR):
        super(HierarchicalFusion, self).__init__()
        if fusion_mode not in (
                "full", "bfe_only", "dfc_only", "no_base",
                "base_only"):
            raise ValueError("Unsupported fusion mode: {}".format(
                fusion_mode))
        if not 0.0 < initial_event_weight < 1.0:
            raise ValueError("Initial Event weight must be between 0 and 1.")
        if not 0.0 <= event_weight_floor < 1.0:
            raise ValueError("Event weight floor must be in [0, 1).")
        self.fusion_mode = fusion_mode
        self.event_weight_floor = event_weight_floor
        self.event_alignment = (
            nn.Identity()
            if event_channels == rgb_channels
            else ConvNormAct(event_channels, rgb_channels)
        )
        event_logit = math.log(
            initial_event_weight / (1.0 - initial_event_weight))
        self.event_scale_logit = nn.Parameter(torch.tensor([event_logit]))
        self.bfe_scale = None
        self.bfe = None
        self.rgb_projection = None
        self.event_projection = None
        if fusion_mode in ("full", "bfe_only", "no_base"):
            self.bfe_scale = nn.Parameter(torch.tensor(initial_bfe_scale))
            self.bfe = BidirectionalFeatureEnhancement(rgb_channels, bottleneck)
        elif fusion_mode == "dfc_only" and pool_size is not None:
            self.rgb_projection = ConvNormAct(rgb_channels, bottleneck)
            self.event_projection = ConvNormAct(rgb_channels, bottleneck)
        self.dfc = None
        self.alpha = None
        if (pool_size is not None
                and fusion_mode in ("full", "dfc_only", "no_base")):
            self.dfc = DeepFeatureCalibration(
                bottleneck, rgb_channels, pool_size=pool_size)
            self.alpha = DynamicAlpha(
                bottleneck, initial_alpha=initial_alpha)
        self.activation = nn.ReLU(inplace=False)

    def forward(self, rgb, event):
        event = self.event_alignment(event)
        output = None
        if self.fusion_mode != "no_base":
            event_weight = torch.sigmoid(self.event_scale_logit)
            if self.event_weight_floor > 0.0:
                event_weight = event_weight.clamp_min(self.event_weight_floor)
            output = rgb + event_weight * event
        rgb_low = None
        event_low = None
        if self.bfe is not None:
            bfe, rgb_low, event_low = self.bfe(rgb, event)
            bfe = self.bfe_scale * bfe
            output = bfe if output is None else output + bfe
        elif self.dfc is not None:
            rgb_low = self.rgb_projection(rgb)
            event_low = self.event_projection(event)
        if self.dfc is not None:
            output = output + self.alpha(
                rgb_low, event_low) * self.dfc(rgb_low, event_low)
        return self.activation(output)


# Apply DFC to the last three fusion levels.
STAGE_SPECS = (
    (64, 64, 32, None),
    (256, 64, 64, None),
    (512, 128, 128, None),
    (1024, 256, 256, 8),
    (2048, 512, 256, 9),
    (64, 64, 32, 8),
)


def build_fusions(initial_event_weight=0.5, initial_bfe_scale=0.1,
                  initial_alpha=0.1, fusion_mode="full",
                  dfc_all_stages=False,
                  event_weight_floor=DEFAULT_EVENT_WEIGHT_FLOOR):
    return nn.ModuleList([
        HierarchicalFusion(
            rgb, event, bottleneck,
            8 if dfc_all_stages and pool_size is None else pool_size,
            initial_alpha=initial_alpha,
            initial_event_weight=initial_event_weight,
            initial_bfe_scale=initial_bfe_scale,
            fusion_mode=fusion_mode,
            event_weight_floor=event_weight_floor)
        for rgb, event, bottleneck, pool_size in STAGE_SPECS
    ])
