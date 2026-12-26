from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from .adapter import EVA02Backbone


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, groups: int = 1):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TokenProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SharedHierarchicalDecoder(nn.Module):
    def __init__(self, in_dim: int, num_stages: int, dim: int = 192):
        super().__init__()
        from .relations import DirectionalDecoder
        self.dtd = DirectionalDecoder(dim)
        self.num_stages = num_stages
        self.stage_projectors = nn.ModuleList([TokenProjector(in_dim, dim) for _ in range(num_stages)])

        # 每个阶段一个可学习缩放系数，让网络自己决定四阶段贡献强弱
        self.stage_scales = nn.Parameter(torch.ones(num_stages, dtype=torch.float32))

        # 直接拼接四阶段同尺度特征后做卷积混合
        self.merge = nn.Sequential(
            ConvBNAct(dim * num_stages, dim, kernel_size=1),
            ConvBNAct(dim, dim, kernel_size=3),
            ConvBNAct(dim, dim, kernel_size=3),
            nn.Conv2d(dim, 1, kernel_size=1),
        )

    @staticmethod
    def _tokens_to_map(x: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
        return x.transpose(1, 2).reshape(x.size(0), x.size(2), hp, wp).contiguous()

    def forward(self, stage_tokens: List[torch.Tensor], hp: int, wp: int, out_size) -> torch.Tensor:
        projected = [proj(tokens) for proj, tokens in zip(self.stage_projectors, stage_tokens)]

        stage_maps = []
        for stage_idx, tokens in enumerate(projected):
            feat_map = self._tokens_to_map(tokens, hp, wp)
            feat_map = feat_map * self.stage_scales[stage_idx]
            stage_maps.append(feat_map)

        fused_map = torch.cat(stage_maps, dim=1)
        h = self.merge[:-1](fused_map)
        logits = self.merge[-1](h)
        coarse = F.interpolate(logits, size=out_size, mode='bilinear', align_corners=False)
        return self.dtd(h, coarse)


class SaliencyModel(nn.Module):
    def __init__(self, model_type=config.MODEL_TYPE):
        super().__init__()
        self.tune_mode = config.TUNE_MODE
        self.backbone = EVA02Backbone(model_type=model_type, tune_mode=self.tune_mode)
        self.decoder = SharedHierarchicalDecoder(
            in_dim=self.backbone.embed_dim,
            num_stages=len(self.backbone.stage_end_indices),
            dim=config.DECODER_DIM,
        )
        self._set_trainable_parameters()

    def _set_trainable_parameters(self):
        for p in self.parameters():
            p.requires_grad = False

        for p in self.decoder.parameters():
            p.requires_grad = True

        if self.tune_mode == 'freeze':
            return
        if self.tune_mode == 'adapter':
            if self.backbone.block_adapters is None:
                raise RuntimeError('Adapter mode requires serial adapters inside EVA02 blocks.')
            for p in self.backbone.block_adapters.parameters():
                p.requires_grad = True
            self.backbone.block_adapter_scales.requires_grad = True
            return
        if self.tune_mode == 'lora':
            for name, p in self.backbone.named_parameters():
                if 'lora_A' in name or 'lora_B' in name:
                    p.requires_grad = True
            return
        if self.tune_mode == 'full':
            for p in self.backbone.parameters():
                p.requires_grad = True
            return
        raise ValueError(f'Unsupported TUNE_MODE: {self.tune_mode}')

    def forward(self, x, return_aux=False):
        height, width = x.shape[2:]
        stages, relations, hp, wp = self.backbone(x)
        z, edges = self.decoder(stages, hp, wp, (14 * hp, 14 * wp))
        z = z[..., :height, :width]
        return (z, relations, edges) if return_aux else z
