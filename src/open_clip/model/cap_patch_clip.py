""" ClipCap

我们这里参考 ClipCap 的实现
"""
from transformers import GPT2Tokenizer, GPT2LMHeadModel, AdamW, get_linear_schedule_with_warmup
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .modified_resnet import ModifiedResNet
from .timm_model import TimmModel
from .transformer import LayerNormFp32, LayerNorm, QuickGELU, Attention,\
    TextTransformer, text_global_pool,\
    VisionTransformer, PatchViT
from .utils import to_2tuple
from .model import CLIPVisionCfg, CLIPTextCfg, _build_text_tower, get_input_dtype

import copy
import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
from functools import partial


def _build_vision_tower(
        embed_dim: int,
        vision_cfg: CLIPVisionCfg,
        quick_gelu: bool = False,
        cast_dtype: Optional[torch.dtype] = None
):
    if isinstance(vision_cfg, dict):
        vision_cfg = CLIPVisionCfg(**vision_cfg)

    # OpenAI models are pretrained w/ QuickGELU but native nn.GELU is both faster and more
    # memory efficient in recent PyTorch releases (>= 1.10).
    # NOTE: timm models always use native GELU regardless of quick_gelu flag.
    act_layer = QuickGELU if quick_gelu else nn.GELU

    if vision_cfg.timm_model_name:
        visual = TimmModel(
            vision_cfg.timm_model_name,
            pretrained=vision_cfg.timm_model_pretrained,
            pool=vision_cfg.timm_pool,
            proj=vision_cfg.timm_proj,
            proj_bias=vision_cfg.timm_proj_bias,
            drop=vision_cfg.timm_drop,
            drop_path=vision_cfg.timm_drop_path,
            patch_drop=vision_cfg.patch_dropout if vision_cfg.patch_dropout > 0 else None,
            embed_dim=embed_dim,
            image_size=vision_cfg.image_size,
        )
    elif isinstance(vision_cfg.layers, (tuple, list)):
        vision_heads = vision_cfg.width * 32 // vision_cfg.head_width
        visual = ModifiedResNet(
            layers=vision_cfg.layers,
            output_dim=embed_dim,
            heads=vision_heads,
            image_size=vision_cfg.image_size,
            width=vision_cfg.width,
        )
    else:
        vision_heads = vision_cfg.width // vision_cfg.head_width
        norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm
        if vision_cfg.norm_kwargs:
            norm_layer = partial(norm_layer, **vision_cfg.norm_kwargs)
        if vision_cfg.act_kwargs is not None:
            act_layer = partial(act_layer, **vision_cfg.act_kwargs)

        visual = PatchViT(
            image_size=vision_cfg.image_size,
            patch_size=vision_cfg.patch_size,
            width=vision_cfg.width,
            layers=vision_cfg.layers,
            heads=vision_heads,
            mlp_ratio=vision_cfg.mlp_ratio,
            ls_init_value=vision_cfg.ls_init_value,
            patch_dropout=vision_cfg.patch_dropout,
            attentional_pool=vision_cfg.attentional_pool,
            attn_pooler_queries=vision_cfg.attn_pooler_queries,
            attn_pooler_heads=vision_cfg.attn_pooler_heads,
            pos_embed_type=vision_cfg.pos_embed_type,
            no_ln_pre=vision_cfg.no_ln_pre,
            final_ln_after_pool=vision_cfg.final_ln_after_pool,
            pool_type=vision_cfg.pool_type,
            output_tokens=vision_cfg.output_tokens,
            output_dim=embed_dim,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )

    return visual


class MLP(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def __init__(self, sizes: Tuple[int, ...], bias=True, act=nn.Tanh):
        super(MLP, self).__init__()
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1], bias=bias))
            if i < len(sizes) - 2:
                layers.append(act())
        self.model = nn.Sequential(*layers)


class CapPatchCLIP(nn.Module):
    output_dict: torch.jit.Final[bool]

    def __init__(
            self,
            embed_dim: int,
            vision_cfg: CLIPVisionCfg,
            text_cfg: CLIPTextCfg,
            cap_patch_cfg,
            args,
            quick_gelu: bool = False,
            init_logit_scale: float = np.log(1 / 0.07),
            init_logit_bias: Optional[float] = None,
            cast_dtype: Optional[torch.dtype] = None,
            output_dict: bool = False,
    ):
        super().__init__()
        self.output_dict = output_dict

        self.visual = _build_vision_tower(embed_dim, vision_cfg, quick_gelu, cast_dtype)
        self.cap_patch_cfg = cap_patch_cfg
        self.clip_project = MLP((
            vision_cfg['width'], text_cfg['width'] // 2, text_cfg['tokenizer_kwargs']['proj_dim']
        ))
        self.gpt = GPT2LMHeadModel.from_pretrained('gpt2')

        text = _build_text_tower(embed_dim, text_cfg, quick_gelu, cast_dtype)
        self.transformer = text.transformer
        self.context_length = text.context_length
        self.vocab_size = text.vocab_size
        self.token_embedding = text.token_embedding
        self.positional_embedding = text.positional_embedding
        self.ln_final = text.ln_final
        self.text_projection = text.text_projection
        self.text_pool_type = text.pool_type
        self.register_buffer('attn_mask', text.attn_mask, persistent=False)

        self.logit_scale = nn.Parameter(torch.ones([]) * init_logit_scale)
        if init_logit_bias is not None:
            self.logit_bias = nn.Parameter(torch.ones([]) * init_logit_bias)
        else:
            self.logit_bias = None

        self.device = torch.device(args.device)
        self.input_dtype = get_input_dtype(args.precision)


    def lock_image_tower(self, unlocked_groups=0, freeze_bn_stats=False):
        # lock image tower as per LiT - https://arxiv.org/abs/2111.07991
        self.visual.lock(unlocked_groups=unlocked_groups, freeze_bn_stats=freeze_bn_stats)

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.visual.set_grad_checkpointing(enable)
        self.transformer.grad_checkpointing = enable

    def encode_image(self, image, patch = None, normalize: bool = False):
        features = self.visual(image, patch)
        pooled, tokens = features
        if normalize:
            pooled = F.normalize(pooled, dim=-1)
        return pooled, tokens


    def encode_text(self, text, normalize: bool = False):
        cast_dtype = self.transformer.get_cast_dtype()

        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.to(cast_dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x, attn_mask=self.attn_mask)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)  # [batch_size, n_ctx, transformer.width]
        x, _ = text_global_pool(x, text, self.text_pool_type)
        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                x = self.text_projection(x)
            else:
                x = x @ self.text_projection

        return F.normalize(x, dim=-1) if normalize else x

    def get_logits(self, image, text):
        raise RuntimeError('stop here')
        image_features = self.encode_image(image, normalize=True)
        text_features = self.encode_text(text, normalize=True)
        image_logits = self.logit_scale.exp() * image_features @ text_features.T
        if self.logit_bias is not None:
            image_logits += self.logit_bias
        text_logits = image_logits.T
        return image_logits, text_logits


    def get_img_prefix(self, batch):
        image, text_ids, text_mask, patch = batch['image'], batch['text'], batch['text_mask'], batch['patch']
        image = image.to(device=self.device, dtype=self.input_dtype, non_blocking=True)
        pooled_image_feature, image_tokens = self.encode_image(image, patch, normalize=True) if image is not None else None
        prefix_token = self.clip_project(image_tokens)
        return prefix_token


    def forward(self, batch):
        image, text_ids, text_mask, patch = batch['image'], batch['text'], batch['text_mask'], batch['patch']
        image = image.to(device=self.device, dtype=self.input_dtype, non_blocking=True)
        pooled_image_feature, image_tokens = self.encode_image(image, patch, normalize=True) if image is not None else None
        # raise RuntimeError( image_tokens.shape, self.clip_project )
        prefix_token = self.clip_project(image_tokens)

        text_ids = text_ids.to(device=self.device, non_blocking=True)
        text_tokens = self.gpt.transformer.wte(text_ids)
        input_embed = torch.cat([prefix_token, text_tokens], dim=1)
        bs, prefix_len, c = image_tokens.shape
        # raise RuntimeError( torch.ones(bs, prefix_len).shape, text_mask.shape )
        mask = torch.cat([torch.ones(bs, prefix_len), text_mask], dim=1).to(self.device)
        # raise RuntimeError( mask[:2] )
        out = self.gpt(inputs_embeds=input_embed, attention_mask=mask)
        logits = out['logits']
        # past_key_values = out['past_key_values']
        # pkv0, pkv1 = past_key_values[:2]
        # kt0, kt1 = [type(k) for k in pkv0], [type(k) for k in pkv1]
        # raise RuntimeError( logits.shape, kt0, kt1 )
        
        prefix_length = self.cap_patch_cfg['grid_num']
        logits = logits[:, prefix_length - 1: -1]
        labels = text_ids
        # raise RuntimeError( logits.shape, labels.shape )
        # loss.backward()

        if self.output_dict:
            out_dict = {
                "logits": logits,
                "labels": labels,
            }
            return out_dict

        return logits,
