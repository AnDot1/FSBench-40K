"""HPRM-Former for image-level smoke classification under foggy conditions."""

import copy
import math
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# Use the native PyTorch fallbacks when timm is unavailable.
try:
    from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
except ImportError:
    IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


try:
    from timm.layers import DropPath, trunc_normal_
except ImportError:
    try:
        from timm.models.layers import DropPath, trunc_normal_
    except ImportError:
        def drop_path(x, drop_prob: float = 0.0, training: bool = False):
            if drop_prob == 0.0 or not training:
                return x

            keep_prob = 1.0 - drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)

            random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
            random_tensor.floor_()

            return x.div(keep_prob) * random_tensor


        class DropPath(nn.Module):
            def __init__(self, drop_prob: float = 0.0):
                super().__init__()
                self.drop_prob = drop_prob

            def forward(self, x):
                return drop_path(x, self.drop_prob, self.training)


        def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
            return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)


try:
    from timm.models import register_model
except ImportError:
    try:
        from timm.models.registry import register_model
    except ImportError:
        def register_model(function):
            return function


# MetaFFN expansion ratios in block order within each stage (Table B1).
EXPANSION_RATIOS = {
    "0": [4, 4, 4, 4],
    "1": [4, 4, 4, 4],
    "2": [4, 4, 4, 3, 3, 3, 3, 3, 3, 4, 4, 4],
    "3": [4, 4, 3, 3, 3, 3, 4, 4],
}


# Backbone layers
class ConvBNAct(nn.Sequential):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int = 1,
            stride: int = 1,
            padding: int = 0,
            dilation: int = 1,
            groups: int = 1,
            act_layer=nn.GELU,
            use_act: bool = True
    ):
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False
            ),
            nn.BatchNorm2d(out_channels)
        ]

        if use_act:
            layers.append(act_layer())

        super().__init__(*layers)


class LayerScale2d(nn.Module):
    def __init__(self, dim: int, init_value: float = 1e-5):
        super().__init__()

        self.gamma = nn.Parameter(init_value * torch.ones(dim, 1, 1))

    def forward(self, x):
        return self.gamma * x


def stem(in_channels: int, out_channels: int, act_layer=nn.GELU):
    """Downsample RGB inputs by a factor of four using two stride-two convolutions."""
    return nn.Sequential(
        ConvBNAct(
            in_channels,
            out_channels // 2,
            kernel_size=3,
            stride=2,
            padding=1,
            act_layer=act_layer
        ),
        ConvBNAct(
            out_channels // 2,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            act_layer=act_layer
        )
    )


class MetaFFN(nn.Module):
    def __init__(
            self,
            in_features: int,
            hidden_features: int = None,
            out_features: int = None,
            act_layer=nn.GELU,
            drop: float = 0.0,
            mid_conv: bool = True
    ):
        super().__init__()

        hidden_features = hidden_features or in_features
        out_features = out_features or in_features

        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=1, bias=False)
        self.norm1 = nn.BatchNorm2d(hidden_features)
        self.act = act_layer()

        self.mid_conv = mid_conv

        if mid_conv:
            self.mid = nn.Conv2d(
                hidden_features,
                hidden_features,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=hidden_features,
                bias=False
            )
            self.mid_norm = nn.BatchNorm2d(hidden_features)

        self.fc2 = nn.Conv2d(hidden_features, out_features, kernel_size=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.act(x)

        if self.mid_conv:
            x = self.mid(x)
            x = self.mid_norm(x)
            x = self.act(x)

        x = self.drop(x)

        x = self.fc2(x)
        x = self.norm2(x)
        x = self.drop(x)

        return x


class DownsampleEmbedding(nn.Module):
    """Combine a depthwise convolution branch and a strided pointwise shortcut."""
    def __init__(self, in_dim: int, out_dim: int, act_layer=nn.GELU):
        super().__init__()

        self.main = nn.Sequential(
            ConvBNAct(
                in_dim,
                in_dim,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=in_dim,
                act_layer=act_layer
            ),
            ConvBNAct(
                in_dim,
                out_dim,
                kernel_size=1,
                act_layer=act_layer,
                use_act=False
            )
        )

        self.skip = ConvBNAct(in_dim, out_dim, kernel_size=1, stride=2, act_layer=act_layer, use_act=False)

        self.act = act_layer()

    def forward(self, x):
        return self.act(self.main(x) + self.skip(x))


# Region Heterogeneity-Aware Scale Routing (RHASR)
class ScaleBranch(nn.Module):
    def __init__(self, dim: int, kernel_size: int, dilation: int = 1, act_layer=nn.GELU):
        super().__init__()

        padding = dilation * (kernel_size - 1) // 2

        self.branch = nn.Sequential(
            ConvBNAct(
                dim,
                dim,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                groups=dim,
                act_layer=act_layer
            ),
            ConvBNAct(
                dim,
                dim,
                kernel_size=1,
                act_layer=act_layer,
                use_act=False
            )
        )

    def forward(self, x):
        return self.branch(x)


class RegionHeterogeneityAwareScaleRouting(nn.Module):
    """Mix three receptive fields at each location. The router uses the input,
    its absolute deviation from the local mean, the pooled residual magnitude,
    and an image-level scale prior.
    """
    def __init__(self, dim: int, reduction: int = 4, act_layer=nn.GELU, layer_scale_init_value: float = 1e-3):
        super().__init__()

        hidden_dim = max(dim // reduction, 8)
        self.num_branches = 3

        self.branches = nn.ModuleList([
            ScaleBranch(
                dim,
                kernel_size=3,
                dilation=1,
                act_layer=act_layer
            ),
            ScaleBranch(
                dim,
                kernel_size=5,
                dilation=1,
                act_layer=act_layer
            ),
            ScaleBranch(
                dim,
                kernel_size=3,
                dilation=3,
                act_layer=act_layer
            )
        ])

        self.spatial_router = nn.Sequential(
            ConvBNAct(
                dim * 3,
                hidden_dim,
                kernel_size=1,
                act_layer=act_layer
            ),
            nn.Conv2d(
                hidden_dim,
                self.num_branches,
                kernel_size=1,
                bias=True
            )
        )

        self.global_router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                dim,
                hidden_dim,
                kernel_size=1
            ),
            act_layer(),
            nn.Conv2d(
                hidden_dim,
                self.num_branches,
                kernel_size=1
            )
        )

        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                dim * 2,
                hidden_dim,
                kernel_size=1
            ),
            act_layer(),
            nn.Conv2d(
                hidden_dim,
                dim,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

        self.out_proj = ConvBNAct(dim, dim, kernel_size=1, act_layer=act_layer, use_act=False)

        self.layer_scale = LayerScale2d(dim, layer_scale_init_value)

    def forward(self, x):
        local_mean = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

        # Center each location against its own 3 x 3 neighborhood mean.
        local_deviation = torch.abs(x - local_mean)

        # Pool the squared residuals before taking their square root.
        local_variance = F.avg_pool2d((x - local_mean).pow(2), kernel_size=3, stride=1, padding=1)

        local_std = torch.sqrt(local_variance + 1e-6)

        routing_descriptor = torch.cat([x, local_deviation, local_std], dim=1)

        route_logits = self.spatial_router(routing_descriptor)

        # Add the image-level prior to the three branch logits at every location.
        route_logits = (route_logits + self.global_router(x))

        route_weights = route_logits.softmax(dim=1)

        branch_outputs = [branch(x) for branch in self.branches]

        # Branch weights vary by location and are shared across channels.
        fused = torch.zeros_like(branch_outputs[0])

        for index, branch_output in enumerate(branch_outputs):
            weight = route_weights[:, index:index + 1, :, :]

            fused = fused + branch_output * weight

        # The channel gate is shared across spatial locations.
        channel_weight = self.channel_gate(torch.cat([x, fused], dim=1))

        fused = fused * channel_weight
        fused = self.out_proj(fused)

        output = x + self.layer_scale(fused)

        return output


class RHASRBlock(nn.Module):
    def __init__(
            self,
            dim: int,
            meta_ffn_ratio: float = 4.0,
            drop: float = 0.0,
            drop_path: float = 0.0,
            act_layer=nn.GELU,
            layer_scale_init_value: float = 1e-5
    ):
        super().__init__()

        self.router = (RegionHeterogeneityAwareScaleRouting(dim=dim, act_layer=act_layer, layer_scale_init_value=1e-3))

        self.meta_ffn = MetaFFN(
            in_features=dim,
            hidden_features=int(dim * meta_ffn_ratio),
            act_layer=act_layer,
            drop=drop,
            mid_conv=True
        )

        self.meta_ffn_scale = LayerScale2d(dim, layer_scale_init_value)

        self.drop_path = (DropPath(drop_path) if drop_path > 0 else nn.Identity())

    def forward(self, x):
        x = self.router(x)

        x = x + self.drop_path(self.meta_ffn_scale(self.meta_ffn(x)))

        return x


# Ambiguity-Calibrated Prototype Routing Mixer (ACPRM)
class AmbiguityCalibratedPrototypeRoutingMixer(nn.Module):
    """Build prototypes from the current image and retrieve context for each token.
    Retrieval entropy and maximum probability condition the gate between
    local features and retrieved prototype features.
    """
    def __init__(self, dim: int, num_routes: int = 8, local_kernel: int = 3, act_layer=nn.GELU):
        super().__init__()

        if num_routes < 2:
            raise ValueError("num_routes must be at least 2.")

        self.num_routes = num_routes

        self.query_proj = ConvBNAct(dim, dim, kernel_size=1, act_layer=act_layer, use_act=False)

        self.value_proj = ConvBNAct(dim, dim, kernel_size=1, act_layer=act_layer, use_act=False)

        # Seeds are shared across images. The prototypes are rebuilt for each image.
        self.route_seeds = nn.Parameter(torch.empty(num_routes, dim))
        trunc_normal_(self.route_seeds, std=0.02)

        # Assignment and retrieval share one positive temperature per mixer.
        self.log_routing_scale = nn.Parameter(torch.tensor(0.0))

        local_padding = local_kernel // 2

        self.local_mixer = nn.Sequential(
            ConvBNAct(
                dim,
                dim,
                kernel_size=local_kernel,
                padding=local_padding,
                groups=dim,
                act_layer=act_layer
            ),
            ConvBNAct(
                dim,
                dim,
                kernel_size=1,
                act_layer=act_layer,
                use_act=False
            )
        )

        gate_hidden = max(dim // 4, 16)

        self.fusion_gate = nn.Sequential(
            ConvBNAct(
                dim * 2 + 2,
                gate_hidden,
                kernel_size=1,
                act_layer=act_layer
            ),
            nn.Conv2d(
                gate_hidden,
                dim,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

        self.out_proj = ConvBNAct(dim, dim, kernel_size=1, act_layer=act_layer, use_act=False)

    def forward(self, x):
        batch_size, channels, height, width = x.shape

        # Flatten the spatial dimensions to N tokens, keeping channels last.
        query = self.query_proj(x)
        query = query.flatten(2)
        query = query.transpose(1, 2)

        value = self.value_proj(x)
        value = value.flatten(2)
        value = value.transpose(1, 2)

        query_norm = F.normalize(query, dim=-1)

        seed_norm = F.normalize(self.route_seeds, dim=-1)

        routing_scale = (F.softplus(self.log_routing_scale) + 1e-4)

        # Each token distributes its assignment mass over the K seeds.
        assignment_logits = torch.einsum("bnc,kc->bnk", query_norm, seed_norm)

        assignment_logits = (assignment_logits / routing_scale)

        assignment = assignment_logits.softmax(dim=-1)

        # Normalize the weighted sum of values by each prototype's assignment mass.
        route_mass = assignment.sum(dim=1).unsqueeze(-1)

        route_mass = route_mass.clamp_min(1e-6)

        prototypes = torch.einsum("bnk,bnc->bkc", assignment, value)

        prototypes = (prototypes / route_mass)

        # Use the unnormalized seed as an additive anchor.
        prototypes = (prototypes + self.route_seeds.unsqueeze(0))

        # Normalize prototypes for scoring and retain their original values for retrieval.
        prototype_norm = F.normalize(prototypes, dim=-1)

        retrieval_logits = torch.einsum("bnc,bkc->bnk", query_norm, prototype_norm)

        retrieval_logits = (retrieval_logits / routing_scale)

        retrieval = retrieval_logits.softmax(dim=-1)

        routed_tokens = torch.einsum("bnk,bkc->bnc", retrieval, prototypes)

        routed_map = routed_tokens.transpose(1, 2).reshape(batch_size, channels, height, width)

        # Use the floored probabilities in both factors of the entropy sum.
        retrieval_safe = retrieval.clamp_min(1e-8)

        ambiguity_score = -(retrieval_safe * retrieval_safe.log()).sum(dim=-1)

        ambiguity_score = (ambiguity_score / math.log(self.num_routes))

        ambiguity_map = ambiguity_score.reshape(batch_size, 1, height, width)

        # Compute confidence from the original retrieval probabilities.
        confidence = retrieval.max(dim=-1).values

        confidence_map = confidence.reshape(batch_size, 1, height, width)

        local_map = self.local_mixer(x)

        # G weights the retrieved prototype features R, and 1 - G weights local features L.
        gate_input = torch.cat([local_map, routed_map, ambiguity_map, confidence_map], dim=1)

        routed_weight = self.fusion_gate(gate_input)

        output = (routed_map * routed_weight + local_map * (1.0 - routed_weight))

        output = self.out_proj(output)

        return output


class PrototypeRoutingBlock(nn.Module):
    def __init__(
            self,
            dim: int,
            meta_ffn_ratio: float = 4.0,
            num_routes: int = 8,
            drop: float = 0.0,
            drop_path: float = 0.0,
            act_layer=nn.GELU,
            layer_scale_init_value: float = 1e-5
    ):
        super().__init__()

        self.token_mixer = (
            AmbiguityCalibratedPrototypeRoutingMixer(
                dim=dim,
                num_routes=num_routes,
                act_layer=act_layer
            )
        )

        self.meta_ffn = MetaFFN(
            in_features=dim,
            hidden_features=int(dim * meta_ffn_ratio),
            act_layer=act_layer,
            drop=drop,
            mid_conv=True
        )

        self.scale1 = LayerScale2d(dim, layer_scale_init_value)

        self.scale2 = LayerScale2d(dim, layer_scale_init_value)

        self.drop_path = (DropPath(drop_path) if drop_path > 0 else nn.Identity())

    def forward(self, x):
        x = x + self.drop_path(self.scale1(self.token_mixer(x)))

        x = x + self.drop_path(self.scale2(self.meta_ffn(x)))

        return x


class LocalMixBlock(nn.Module):
    """Mix local features in backbone blocks that do not use prototype routing."""
    def __init__(
            self,
            dim: int,
            meta_ffn_ratio: float = 4.0,
            drop: float = 0.0,
            drop_path: float = 0.0,
            act_layer=nn.GELU,
            layer_scale_init_value: float = 1e-5
    ):
        super().__init__()

        self.local_mixer = nn.Sequential(
            ConvBNAct(
                dim,
                dim,
                kernel_size=3,
                padding=1,
                groups=dim,
                act_layer=act_layer
            ),
            ConvBNAct(
                dim,
                dim,
                kernel_size=1,
                act_layer=act_layer,
                use_act=False
            )
        )

        self.meta_ffn = MetaFFN(
            in_features=dim,
            hidden_features=int(dim * meta_ffn_ratio),
            act_layer=act_layer,
            drop=drop,
            mid_conv=True
        )

        self.scale1 = LayerScale2d(dim, layer_scale_init_value)

        self.scale2 = LayerScale2d(dim, layer_scale_init_value)

        self.drop_path = (DropPath(drop_path) if drop_path > 0 else nn.Identity())

    def forward(self, x):
        x = x + self.drop_path(self.scale1(self.local_mixer(x)))

        x = x + self.drop_path(self.scale2(self.meta_ffn(x)))

        return x


# Consensus-Disagreement Memory Fusion (CDMF)
class ConsensusDisagreementMemoryFusion(nn.Module):
    """Fuse the four stages of the current image. Per-stage deviations are
    measured from the initial consensus. The refined consensus queries a
    compact memory built from the aligned and pooled stage features.
    """
    def __init__(
            self,
            embed_dims: Sequence[int],
            out_dim: int,
            target_size: int = 7,
            memory_size: int = 4,
            num_heads: int = 4,
            act_layer=nn.GELU
    ):
        super().__init__()

        self.num_stages = len(embed_dims)
        self.memory_size = memory_size

        fusion_dim = max(out_dim // 2, 32)

        if fusion_dim % num_heads != 0:
            raise ValueError("fusion_dim must be divisible by num_heads.")

        self.num_heads = num_heads
        self.head_dim = fusion_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Pool each stage before projecting to the common channel width.
        self.align_layers = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(target_size),
                ConvBNAct(
                    dim,
                    fusion_dim,
                    kernel_size=1,
                    act_layer=act_layer
                )
            )
            for dim in embed_dims
        ])

        # Each stage has its own embedding, shared across spatial positions.
        self.stage_embeddings = nn.Parameter(torch.zeros(self.num_stages, fusion_dim, 1, 1))

        trunc_normal_(self.stage_embeddings, std=0.02)

        # Separate stage scorers provide the initial consensus weights.
        self.initial_scorers = nn.ModuleList([nn.Conv2d(fusion_dim, 1, kernel_size=1) for _ in embed_dims])

        # The second scorer also sees the initial consensus and the absolute deviation.
        self.refined_scorers = nn.ModuleList([
            nn.Sequential(
                ConvBNAct(
                    fusion_dim * 3,
                    max(fusion_dim // 2, 16),
                    kernel_size=1,
                    act_layer=act_layer
                ),
                nn.Conv2d(
                    max(fusion_dim // 2, 16),
                    1,
                    kernel_size=1
                )
            )
            for _ in embed_dims
        ])

        # Project spatial queries in 2D and pooled memory tokens in 1D.
        self.query_proj = nn.Conv2d(fusion_dim, fusion_dim, kernel_size=1, bias=False)

        self.key_proj = nn.Conv1d(fusion_dim, fusion_dim, kernel_size=1, bias=False)

        self.value_proj = nn.Conv1d(fusion_dim, fusion_dim, kernel_size=1, bias=False)

        self.memory_out = ConvBNAct(fusion_dim, fusion_dim, kernel_size=1, act_layer=act_layer, use_act=False)

        # Project the concatenated consensus, disagreement and retrieved memory.
        self.fusion_proj = nn.Sequential(
            ConvBNAct(
                fusion_dim * 3,
                out_dim,
                kernel_size=1,
                act_layer=act_layer
            ),
            ConvBNAct(
                out_dim,
                out_dim,
                kernel_size=3,
                padding=1,
                groups=out_dim,
                act_layer=act_layer
            ),
            ConvBNAct(
                out_dim,
                out_dim,
                kernel_size=1,
                act_layer=act_layer,
                use_act=False
            )
        )

        # Project the aligned final stage to the fusion output width.
        self.last_stage_proj = ConvBNAct(fusion_dim, out_dim, kernel_size=1, act_layer=act_layer, use_act=False)

        self.output_gate = nn.Sequential(nn.Conv2d(out_dim * 2, out_dim, kernel_size=1), nn.Sigmoid())

    def _build_memory(self, features: List[torch.Tensor]):
        memory_tokens = []

        for feature in features:
            pooled = F.adaptive_avg_pool2d(feature, output_size=self.memory_size)

            pooled = pooled.flatten(2)
            memory_tokens.append(pooled)

        # Concatenation along the token axis gives (batch, channels, memory tokens).
        return torch.cat(memory_tokens, dim=2)

    def forward(self, features: List[torch.Tensor]):
        if len(features) != self.num_stages:
            raise ValueError(f"Expected {self.num_stages} stages, " f"got {len(features)}.")

        # Add the stage embedding after alignment.
        aligned = []

        for index, (feature, align) in enumerate(zip(features, self.align_layers)):
            aligned_feature = align(feature)

            aligned_feature = (aligned_feature + self.stage_embeddings[index].unsqueeze(0))

            aligned.append(aligned_feature)

        # Normalize scores across stages at each spatial position.
        initial_logits = torch.cat([scorer(feature) for scorer, feature in zip(self.initial_scorers, aligned)], dim=1)

        initial_weights = initial_logits.softmax(dim=1)

        consensus = torch.zeros_like(aligned[0])

        for index, feature in enumerate(aligned):
            weight = initial_weights[:, index:index + 1, :, :]

            consensus = (consensus + feature * weight)

        # Keep deviations relative to the initial consensus for both rounds.
        disagreements = [torch.abs(feature - consensus) for feature in aligned]

        # Refined stage weights apply to both consensus and disagreement.
        refined_logits = []

        for feature, disagreement, scorer in zip(aligned, disagreements, self.refined_scorers):
            scorer_input = torch.cat([feature, consensus, disagreement], dim=1)

            refined_logits.append(scorer(scorer_input))

        refined_weights = torch.cat(refined_logits, dim=1).softmax(dim=1)

        refined_consensus = torch.zeros_like(aligned[0])

        disagreement_summary = torch.zeros_like(aligned[0])

        for index, (feature, disagreement) in enumerate(zip(aligned, disagreements)):
            weight = refined_weights[:, index:index + 1, :, :]

            refined_consensus = (refined_consensus + feature * weight)

            disagreement_summary = (disagreement_summary + disagreement * weight)

        # Build memory from the aligned features of the current image.
        memory = self._build_memory(aligned)

        batch_size, channels, height, width = (refined_consensus.shape)

        num_queries = height * width
        num_memory_tokens = memory.shape[-1]

        # The refined consensus supplies one query per spatial location.
        query = self.query_proj(refined_consensus)
        query = query.flatten(2)

        query = query.reshape(batch_size, self.num_heads, self.head_dim, num_queries)

        query = query.permute(0, 1, 3, 2)

        # Keys and values share the same pooled memory.
        key = self.key_proj(memory)

        key = key.reshape(batch_size, self.num_heads, self.head_dim, num_memory_tokens)

        value = self.value_proj(memory)

        value = value.reshape(batch_size, self.num_heads, self.head_dim, num_memory_tokens)

        value = value.permute(0, 1, 3, 2)

        attention = (query @ key) * self.scale

        attention = attention.softmax(dim=-1)

        memory_feature = (attention @ value)

        memory_feature = memory_feature.permute(0, 1, 3, 2).reshape(batch_size, channels, height, width)

        memory_feature = self.memory_out(memory_feature)

        # Concatenate the three paths along the channel axis.
        fused = self.fusion_proj(torch.cat([refined_consensus, disagreement_summary, memory_feature], dim=1))

        # The output gate weights the fused path against the final-stage shortcut.
        last_stage = self.last_stage_proj(aligned[-1])

        output_weight = self.output_gate(torch.cat([fused, last_stage], dim=1))

        output = (fused * output_weight + last_stage * (1.0 - output_weight))

        return output


# Backbone stage construction
def build_stage(
        dim: int,
        stage_index: int,
        num_blocks: int,
        expansion_ratios,
        total_blocks: int,
        blocks_before: int,
        drop_rate: float,
        drop_path_rate: float,
        prototype_blocks: int,
        num_routes: int,
        act_layer,
        layer_scale_init_value: float
):
    blocks = []

    for block_index in range(num_blocks):
        global_block_index = (blocks_before + block_index)

        if total_blocks <= 1:
            current_drop_path = 0.0
        else:
            current_drop_path = (drop_path_rate * global_block_index / (total_blocks - 1))

        meta_ffn_ratio = expansion_ratios[str(stage_index)][block_index]

        # Reserve the last prototype_blocks positions of stages 3 and 4 for ACPRM.
        use_prototype_routing = (stage_index >= 2 and block_index >= num_blocks - prototype_blocks)

        if use_prototype_routing:
            block = PrototypeRoutingBlock(
                dim=dim,
                meta_ffn_ratio=meta_ffn_ratio,
                num_routes=num_routes,
                drop=drop_rate,
                drop_path=current_drop_path,
                act_layer=act_layer,
                layer_scale_init_value=(
                    layer_scale_init_value
                )
            )
        else:
            block = LocalMixBlock(
                dim=dim,
                meta_ffn_ratio=meta_ffn_ratio,
                drop=drop_rate,
                drop_path=current_drop_path,
                act_layer=act_layer,
                layer_scale_init_value=(
                    layer_scale_init_value
                )
            )

        blocks.append(block)

    return nn.Sequential(*blocks)


# HPRM-Former backbone and classifier
class SmokeDetector(nn.Module):
    def __init__(
            self,
            layers: Sequence[int],
            embed_dims: Sequence[int],
            num_classes: int = 4,
            drop_rate: float = 0.0,
            drop_path_rate: float = 0.0,
            layer_scale_init_value: float = 1e-5,
            prototype_blocks: int = 2,
            num_routes: int = 8,
            distillation: bool = False,
            act_layer=nn.GELU,
            init_cfg=None,
            pretrained=None,
            expansion_ratios=EXPANSION_RATIOS,
            **kwargs
    ):
        super().__init__()

        if len(layers) != len(embed_dims):
            raise ValueError("layers and embed_dims must have equal length.")

        if len(layers) != 4:
            raise ValueError("This implementation expects four stages.")

        self.num_classes = num_classes
        self.embed_dims = list(embed_dims)
        self.distillation = distillation
        self.init_cfg = copy.deepcopy(init_cfg)

        self.patch_embed = stem(3, embed_dims[0], act_layer=act_layer)

        # Apply RHASR to the stem output before stage 1.
        self.region_router = RHASRBlock(
            dim=embed_dims[0],
            meta_ffn_ratio=4.0,
            drop=drop_rate,
            drop_path=0.0,
            act_layer=act_layer,
            layer_scale_init_value=(
                layer_scale_init_value
            )
        )

        total_blocks = sum(layers)

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        blocks_before = 0

        for stage_index, (num_blocks, dim) in enumerate(zip(layers, embed_dims)):
            stage = build_stage(
                dim=dim,
                stage_index=stage_index,
                num_blocks=num_blocks,
                expansion_ratios=expansion_ratios,
                total_blocks=total_blocks,
                blocks_before=blocks_before,
                drop_rate=drop_rate,
                drop_path_rate=drop_path_rate,
                prototype_blocks=prototype_blocks,
                num_routes=num_routes,
                act_layer=act_layer,
                layer_scale_init_value=(
                    layer_scale_init_value
                )
            )

            self.stages.append(stage)
            blocks_before += num_blocks

            if stage_index < len(embed_dims) - 1:
                self.downsamples.append(
                    DownsampleEmbedding(
                        embed_dims[stage_index],
                        embed_dims[stage_index + 1],
                        act_layer=act_layer
                    )
                )

        self.stage_norms = nn.ModuleList([nn.BatchNorm2d(dim) for dim in embed_dims])

        # CDMF pools each stage to 7 x 7 and builds its memory on a 4 x 4 grid per stage.
        self.hierarchical_fusion = (
            ConsensusDisagreementMemoryFusion(
                embed_dims=embed_dims,
                out_dim=embed_dims[-1],
                target_size=7,
                memory_size=4,
                num_heads=4,
                act_layer=act_layer
            )
        )

        # Use the final stage width for both normalization and classification.
        self.final_norm = nn.BatchNorm2d(embed_dims[-1])

        self.head = (nn.Linear(embed_dims[-1], num_classes) if num_classes > 0 else nn.Identity())

        if self.distillation:
            self.dist_head = (nn.Linear(embed_dims[-1], num_classes) if num_classes > 0 else nn.Identity())

        self.apply(self._init_weights)

        if (self.init_cfg is not None or pretrained):
            self.init_weights(pretrained)

    def _init_weights(self, module):
        if isinstance(module, nn.Conv2d):
            trunc_normal_(module.weight, std=0.02)

            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

        elif isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)

            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

        elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            if module.weight is not None:
                nn.init.constant_(module.weight, 1.0)

            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def init_weights(self, pretrained=None):
        """Compatibility hook. The caller can load a state dictionary after construction."""
        return None

    def forward_features(self, x):
        x = self.patch_embed(x)

        x = self.region_router(x)

        stage_features = []

        # Send normalized features to CDMF and use the unnormalized features for downsampling.
        for stage_index, stage in enumerate(self.stages):
            x = stage(x)

            normalized_feature = (self.stage_norms[stage_index](x))

            stage_features.append(normalized_feature)

            if stage_index < len(self.downsamples):
                x = self.downsamples[stage_index](x)

        x = self.hierarchical_fusion(stage_features)

        x = self.final_norm(x)

        return x

    def forward_head(self, x):
        pooled = x.flatten(2).mean(dim=-1)

        if self.distillation:
            outputs = (self.head(pooled), self.dist_head(pooled))

            if not self.training:
                outputs = (outputs[0] + outputs[1]) / 2.0

            return outputs

        return self.head(pooled)

    def forward(self, x):
        x = self.forward_features(x)
        x = self.forward_head(x)

        return x


# Model configuration
def _cfg(url="", **kwargs):
    return {
        "url": url,
        "num_classes": 4,
        "input_size": (3, 224, 224),
        "pool_size": None,
        "crop_pct": 0.9,
        "interpolation": "bicubic",
        "mean": IMAGENET_DEFAULT_MEAN,
        "std": IMAGENET_DEFAULT_STD,
        "classifier": "head",
        **kwargs
    }


def _create_HPRMformer(**kwargs):
    num_classes = kwargs.pop("num_classes", 4)

    model = SmokeDetector(
        layers=[4, 4, 12, 8],
        embed_dims=[32, 48, 120, 224],
        num_classes=num_classes,

        # The last two blocks in each of stages 3 and 4 use ACPRM.
        prototype_blocks=2,

        # Each mixer builds eight prototypes per input image.
        num_routes=8,

        drop_path_rate=0.0,
        distillation=False,
        expansion_ratios=EXPANSION_RATIOS,
        **kwargs
    )

    model.default_cfg = _cfg(num_classes=num_classes)

    return model


@register_model
def HPRMformer(pretrained=False, **kwargs):
    """Construct HPRM-Former with the architecture used in the paper."""
    return _create_HPRMformer(pretrained=pretrained, **kwargs)
