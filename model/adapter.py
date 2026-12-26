import math
import os
from typing import List

from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F

import config

try:
    import timm
except ImportError as e:
    timm = None
    _TIMM_IMPORT_ERROR = e
else:
    _TIMM_IMPORT_ERROR = None


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_value: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim, dtype=torch.float32) * init_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class CamouflageRelationAdapter(nn.Module):
    """Stage-shared S3A with symmetric four-neighbour relation messages."""
    def __init__(
        self,
        dim: int,
        bottleneck_ratio: int = 32,
        dw_kernel: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()

        hidden_dim = max(dim // bottleneck_ratio, config.ADAPTER_MIN_DIM)

        # Keep argument for compatibility; intentionally unused.
        self.dw_kernel = dw_kernel

        # A single pre-norm is enough and keeps the module clean.
        self.norm = nn.LayerNorm(dim)

        # Shared bottleneck projection for both spatial tokens and CLS token.
        # This preserves the "stage-shared / shared latent space" flavor.
        self.down = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(hidden_dim, dim, bias=False)

        # Lightweight CLS-conditioned affine modulator:
        # cls_h -> [gamma, beta] in bottleneck space
        self.cls_modulator = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2, bias=True),
        )

        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # A small fixed modulation range helps stable fine-tuning.
        # Kept internal to avoid introducing new external config dependency.
        self.mod_scale = 0.1

        self._init_weights(hidden_dim)
        from .relations import Relations
        self.cra = Relations(hidden_dim)

    def _init_weights(self, hidden_dim: int) -> None:
        # Bottleneck projections
        nn.init.trunc_normal_(self.down.weight, std=0.02)

        # Important:
        # keep adapter output small at the beginning so the whole module
        # starts close to identity mapping after the final residual add.
        nn.init.trunc_normal_(self.up.weight, std=config.ADAPTER_WEIGHT_STD)

        # CLS modulator initialization
        first_linear = self.cls_modulator[1]
        last_linear = self.cls_modulator[3]

        if isinstance(first_linear, nn.Linear):
            nn.init.trunc_normal_(first_linear.weight, std=0.02)

        if isinstance(last_linear, nn.Linear):
            # Make initial gamma=0, beta=0 so modulation starts neutral.
            nn.init.constant_(last_linear.weight, 0.0)
            nn.init.constant_(last_linear.bias, 0.0)

    def forward(
        self,
        x: torch.Tensor,
        num_prefix_tokens: int,
        block_scale: torch.Tensor, grid,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, N, D]
            num_prefix_tokens: number of prefix tokens (usually includes CLS)
            block_scale: scalar-like tensor provided by the caller

        Returns:
            Tensor of shape [B, N, D]
        """
        if num_prefix_tokens <= 0:
            raise ValueError("num_prefix_tokens must be >= 1 because CLS token is required.")

        # Split prefix and spatial tokens
        prefix = x[:, :num_prefix_tokens, :]      # [B, P, D]
        spatial = x[:, num_prefix_tokens:, :]     # [B, Ns, D]

        # If there are no spatial tokens, return input directly.
        if spatial.numel() == 0:
            return x, None

        # Current block-wise CLS token
        cls_token = prefix[:, :1, :]              # [B, 1, D]

        # Project to bottleneck space
        # Shared down projection keeps the implementation compact and aligned.
        spatial_h = self.down(self.norm(spatial))   # [B, Ns, H]
        cls_h = self.down(self.norm(cls_token))     # [B, 1, H]

        # CLS-conditioned affine modulation parameters
        mod_params = self.cls_modulator(cls_h)      # [B, 1, 2H]
        gamma, beta = mod_params.chunk(2, dim=-1)   # each: [B, 1, H]

        # Bound modulation magnitude for stability.
        # This helps prevent early-stage over-perturbation.
        gamma = torch.tanh(gamma) * self.mod_scale
        beta = torch.tanh(beta) * self.mod_scale

        # Apply affine modulation in bottleneck space
        z = spatial_h * (1.0 + gamma) + beta
        z, rel = self.cra(z, grid)
        z = self.act(z)
        z = self.drop(z)

        # Project back to model dimension
        spatial_delta = self.up(z) * block_scale.view(1, 1, 1)

        # The only residual in the whole adapter:
        # preserve original spatial tokens and avoid negative transfer.
        spatial_out = spatial + spatial_delta

        # Concatenate unchanged prefix back
        return torch.cat([prefix, spatial_out], dim=1), rel


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank if rank > 0 else 1.0
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.dropout(x) @ self.lora_A.t()
        lora_out = lora_out @ self.lora_B.t()
        return base_out + lora_out * self.scaling


class EVA02Backbone(nn.Module):
    def __init__(self, model_type: str = 'large', tune_mode: str = 'adapter'):
        super().__init__()
        if timm is None:
            raise ImportError('timm is required to build EVA02Backbone.') from _TIMM_IMPORT_ERROR

        if model_type == 'small':
            model_name = 'eva02_small_patch14_336.mim_in22k_ft_in22k_in1k'
            embed_dim = 384
            depth = 12
        elif model_type == 'base':
            model_name = 'eva02_base_patch14_448.mim_in22k_ft_in22k_in1k'
            embed_dim = 768
            depth = 12
        elif model_type == 'large':
            model_name = 'eva02_large_patch14_448.mim_m38m_ft_in22k_in1k'
            embed_dim = 1024
            depth = 24
        else:
            raise ValueError(f'Unsupported model type: {model_type}')

        self.tune_mode = tune_mode
        self.backbone = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=0,
            dynamic_img_size=True,
            drop_path_rate=config.DROP_PATH_RATE,
        )

        self.embed_dim = embed_dim
        self.depth = depth
        self.patch_size = 14
        self.num_prefix_tokens = getattr(self.backbone, 'num_prefix_tokens', 1)
        self.stage_end_indices = self._build_stage_end_indices(depth, config.NUM_BACKBONE_STAGES)
        self.block_to_stage = self._build_block_to_stage(depth, self.stage_end_indices)

        if self.tune_mode == 'adapter':
            self.block_adapters = nn.ModuleList([
                CamouflageRelationAdapter(
                    dim=embed_dim,
                    bottleneck_ratio=config.ADAPTER_BOTTLENECK,
                    dw_kernel=config.ADAPTER_DW_KERNEL,
                    dropout=config.ADAPTER_DROPOUT,
                )
                for _ in range(config.NUM_BACKBONE_STAGES)
            ])
            self.block_adapter_scales = nn.Parameter(torch.ones(depth, dtype=torch.float32) * config.ADAPTER_BLOCK_SCALE_INIT)
        else:
            self.block_adapters = None
            self.block_adapter_scales = None

        if self.tune_mode == 'lora':
            self._inject_lora_modules()

        self.load_report = self._load_pretrained_weights()

    @staticmethod
    def _build_stage_end_indices(depth: int, num_stages: int) -> List[int]:
        stage_boundaries = []
        for i in range(1, num_stages + 1):
            idx = math.ceil(depth * i / num_stages) - 1
            idx = min(max(idx, 0), depth - 1)
            if len(stage_boundaries) == 0 or idx > stage_boundaries[-1]:
                stage_boundaries.append(idx)
        while len(stage_boundaries) < num_stages:
            stage_boundaries.append(depth - 1)
        return stage_boundaries[:num_stages]

    @staticmethod
    def _build_block_to_stage(depth: int, stage_end_indices: List[int]) -> List[int]:
        mapping = []
        stage_id = 0
        for block_idx in range(depth):
            while stage_id < len(stage_end_indices) - 1 and block_idx > stage_end_indices[stage_id]:
                stage_id += 1
            mapping.append(stage_id)
        return mapping

    def _load_pretrained_weights(self):
        report = {'loaded': False, 'path': config.local_eva02_weight_path, 'missing': [], 'unexpected': []}
        if not os.path.exists(config.local_eva02_weight_path):
            raise FileNotFoundError(config.local_eva02_weight_path)

        if config.local_eva02_weight_path.endswith('.safetensors'):
            state_dict = load_file(config.local_eva02_weight_path, device='cpu')
        else:
            state_dict = torch.load(config.local_eva02_weight_path, map_location='cpu', weights_only=True)
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        if 'model' in state_dict and isinstance(state_dict['model'], dict):
            state_dict = state_dict['model']

        cleaned = {}
        lora_layers = {name for name, module in self.backbone.named_modules() if isinstance(module, LoRALinear)}
        for k, v in state_dict.items():
            key = k.removeprefix('module.')
            if key.startswith('head.'):
                continue
            layer, _, parameter = key.rpartition('.')
            if layer in lora_layers:
                key = f'{layer}.base.{parameter}'
            cleaned[key] = v

        msg = self.backbone.load_state_dict(cleaned, strict=False)
        report['missing'] = list(msg.missing_keys)
        report['unexpected'] = list(msg.unexpected_keys)
        missing_backbone = [key for key in msg.missing_keys if '.lora_' not in key]
        if missing_backbone or msg.unexpected_keys:
            raise ValueError(f'EVA02 checkpoint mismatch: missing={missing_backbone}, unexpected={msg.unexpected_keys}')
        report['loaded'] = True

        if config.REPORT_PRETRAIN_LOADING:
            print('[EVA02] Pretrained loading report')
            print(f'  path             : {config.local_eva02_weight_path}')
            print(f'  missing keys     : {len(report["missing"])}')
            print(f'  unexpected keys  : {len(report["unexpected"])}')
        return report

    def _inject_lora_modules(self):
        replaced = []
        for module_name, module in self.backbone.named_modules():
            if module.__class__.__name__.lower().find('attention') < 0 and module.__class__.__name__.lower().find('attn') < 0:
                continue
            if hasattr(module, 'qkv') and isinstance(module.qkv, nn.Linear) and 'qkv' in config.LORA_TARGETS:
                module.qkv = LoRALinear(module.qkv, rank=config.LORA_RANK, alpha=config.LORA_ALPHA, dropout=config.LORA_DROPOUT)
                replaced.append(f'{module_name}.qkv')
            if hasattr(module, 'proj') and isinstance(module.proj, nn.Linear) and 'proj' in config.LORA_TARGETS:
                module.proj = LoRALinear(module.proj, rank=config.LORA_RANK, alpha=config.LORA_ALPHA, dropout=config.LORA_DROPOUT)
                replaced.append(f'{module_name}.proj')
        print(f'[LoRA] injected into {len(replaced)} linear layers.')

    def forward(self, x: torch.Tensor):
        _, _, oh, ow = x.shape
        pad_h = (self.patch_size - oh % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - ow % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        hp = x.shape[2] // self.patch_size
        wp = x.shape[3] // self.patch_size

        x = self.backbone.patch_embed(x)
        pos_out = self.backbone._pos_embed(x)
        x, rope = pos_out if isinstance(pos_out, tuple) else (pos_out, None)
        x = self.backbone.norm_pre(x)

        stage_spatial_features: List[torch.Tensor] = []
        relations = []
        for block_idx, block in enumerate(self.backbone.blocks):
            x = block(x, rope=rope) if rope is not None else block(x)
            if self.block_adapters is not None:
                stage_id = self.block_to_stage[block_idx]
                x, rel = self.block_adapters[stage_id](x, self.num_prefix_tokens, self.block_adapter_scales[block_idx], (hp, wp))
            spatial_feature = x[:, self.num_prefix_tokens:, :]
            if block_idx in self.stage_end_indices:
                relations.append(rel)
                stage_spatial_features.append(spatial_feature)

        x = self.backbone.norm(x)
        final_prefix = x[:, :self.num_prefix_tokens, :]
        final_spatial = x[:, self.num_prefix_tokens:, :]
        final_cls = final_prefix[:, :1, :]

        if len(stage_spatial_features) == 0:
            stage_spatial_features = [final_spatial]
        else:
            stage_spatial_features[-1] = final_spatial

        return stage_spatial_features, relations, hp, wp
