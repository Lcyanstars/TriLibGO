from __future__ import annotations

from dataclasses import dataclass
import inspect
from math import cos, pi, sin, sqrt

import torch
from torch import nn
import torch.nn.functional as F

from .config import ModelConfig, input_planes_for_history
from .topology import BoardTopology

@dataclass(frozen=True)
class ModelOutputs:
    policy_logits: torch.Tensor
    value: torch.Tensor
    ownership: torch.Tensor
    score: torch.Tensor
    liberty_logits: torch.Tensor | None = None
    value_logit: torch.Tensor | None = None

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        if self.liberty_logits is None:
            return self.policy_logits, self.value, self.ownership, self.score
        return self.policy_logits, self.value, self.ownership, self.score, self.liberty_logits


ModelForwardOutputs = ModelOutputs


def as_model_outputs(outputs: object) -> ModelOutputs:
    if isinstance(outputs, ModelOutputs):
        return outputs
    if isinstance(outputs, (tuple, list)) and len(outputs) >= 4:
        return ModelOutputs(
            policy_logits=outputs[0],
            value=outputs[1],
            ownership=outputs[2],
            score=outputs[3],
            liberty_logits=outputs[4] if len(outputs) > 4 else None,
        )
    raise TypeError("model must return ModelOutputs or a legacy output tuple with at least 4 tensors")


def evaluate_model(
    model: nn.Module,
    planes: torch.Tensor,
    global_features: torch.Tensor | None = None,
) -> ModelOutputs:
    global_features_call = _global_features_call(model) if global_features is not None else None
    if global_features_call == "keyword":
        return as_model_outputs(model(planes, global_features=global_features))
    if global_features_call == "positional":
        return as_model_outputs(model(planes, global_features))
    return as_model_outputs(model(planes))


def _global_features_call(model: nn.Module) -> str | None:
    try:
        signature = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return "positional"
    parameters = list(signature.parameters.values())
    if any(parameter.kind == inspect.Parameter.VAR_POSITIONAL for parameter in parameters):
        return "positional"
    global_features_parameter = signature.parameters.get("global_features")
    if global_features_parameter is not None:
        if global_features_parameter.kind == inspect.Parameter.KEYWORD_ONLY:
            return "keyword"
        return "positional"
    positional_parameters = [
        parameter
        for parameter in parameters
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional_parameters) >= 2:
        return "positional"
    return None


def _norm_groups(channels: int, max_groups: int = 8) -> int:
    groups = min(max_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return groups


def _make_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(_norm_groups(channels), channels)


def build_spatial_layout(side_length: int) -> tuple[int, int, torch.Tensor, torch.Tensor]:
    topology = BoardTopology(side_length)
    min_x = min(position.x for position in topology.positions)
    min_y = min(position.y for position in topology.positions)
    vertex_coords = [
        (
            round((position.y - min_y) / 0.5),
            round((position.x - min_x) / (sqrt(3.0) / 2.0)),
        )
        for position in topology.positions
    ]
    height = max(row for row, _ in vertex_coords) + 1
    width = max(col for _, col in vertex_coords) + 1
    mask = torch.zeros(height, width, dtype=torch.float32)
    vertex_to_flat = []
    for row, col in vertex_coords:
        vertex_to_flat.append(row * width + col)
        mask[row, col] = 1.0
    return height, width, torch.tensor(vertex_to_flat, dtype=torch.long), mask


class ConvResidualBlock2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv_1 = nn.Conv2d(channels, channels, kernel_size=(5, 3), padding=(2, 1), bias=False)
        self.norm_1 = _make_norm(channels)
        self.conv_2 = nn.Conv2d(channels, channels, kernel_size=(5, 3), padding=(2, 1), bias=False)
        self.norm_2 = _make_norm(channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv_1(x)
        y = self.norm_1(y)
        y = self.activation(y)
        y = self.conv_2(y)
        y = self.norm_2(y)
        return self.activation(x + y)


class GlobalContextBlock2d(nn.Module):
    def __init__(self, channels: int, global_feature_count: int) -> None:
        super().__init__()
        context_width = 2 * channels + global_feature_count
        self.mlp = nn.Sequential(
            nn.Linear(context_width, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, 2 * channels),
        )

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
        global_features: torch.Tensor,
    ) -> torch.Tensor:
        masked = features * valid_mask
        denom = valid_mask.sum(dim=(2, 3)).clamp(min=1.0).to(dtype=features.dtype)
        mean_context = masked.sum(dim=(2, 3)) / denom
        max_context = masked.masked_fill(valid_mask == 0.0, -1e9).amax(dim=(2, 3))
        context = torch.cat([mean_context, max_context, global_features.to(dtype=features.dtype, device=features.device)], dim=-1)
        gamma, beta = self.mlp(context).chunk(2, dim=-1)
        gamma = torch.tanh(gamma).view(features.shape[0], -1, 1, 1)
        beta = beta.view(features.shape[0], -1, 1, 1)
        return (features * (1.0 + gamma) + beta) * valid_mask


class GlobalPoolResidualBlock2d(nn.Module):
    def __init__(self, channels: int, global_feature_count: int) -> None:
        super().__init__()
        self.local = ConvResidualBlock2d(channels)
        self.context = GlobalContextBlock2d(channels, global_feature_count)

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
        global_features: torch.Tensor,
    ) -> torch.Tensor:
        features = self.local(features) * valid_mask
        return self.context(features, valid_mask, global_features)


class PolicyValueNet(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.board_side = cfg.board_side
        self.vertex_count = cfg.action_size - 1
        self.spatial_height, self.spatial_width, spatial_index, valid_mask = build_spatial_layout(cfg.board_side)
        self.register_buffer("spatial_index", spatial_index)
        self.register_buffer("valid_mask", valid_mask.view(1, 1, self.spatial_height, self.spatial_width))

        input_planes = input_planes_for_history(cfg.input_history)
        self.global_feature_count = int(getattr(cfg, "global_feature_count", 8))
        self.stem = nn.Sequential(
            nn.Conv2d(input_planes, cfg.channels, kernel_size=(5, 3), padding=(2, 1), bias=False),
            _make_norm(cfg.channels),
            nn.ReLU(inplace=True),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(self.global_feature_count, cfg.channels),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.channels, cfg.channels),
        )
        self.blocks = nn.ModuleList([ConvResidualBlock2d(cfg.channels) for _ in range(cfg.residual_blocks)])

        self.policy_board_head = nn.Sequential(
            nn.Conv2d(cfg.channels, cfg.policy_head_channels, kernel_size=1, bias=False),
            _make_norm(cfg.policy_head_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg.policy_head_channels, 1, kernel_size=1),
        )
        self.policy_pass_head = nn.Sequential(
            nn.Linear(cfg.channels, cfg.policy_head_channels),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.policy_head_channels, 1),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(cfg.channels, cfg.value_head_channels, kernel_size=1, bias=False),
            _make_norm(cfg.value_head_channels),
            nn.ReLU(inplace=True),
        )
        self.value_mlp = nn.Sequential(
            nn.Linear(cfg.value_head_channels, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Tanh(),
        )
        self.ownership_head = nn.Sequential(
            nn.Conv2d(cfg.channels, cfg.ownership_head_channels, kernel_size=1, bias=False),
            _make_norm(cfg.ownership_head_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg.ownership_head_channels, 1, kernel_size=1),
            nn.Tanh(),
        )
        self.score_head = nn.Sequential(
            nn.Conv2d(cfg.channels, cfg.score_head_channels, kernel_size=1, bias=False),
            _make_norm(cfg.score_head_channels),
            nn.ReLU(inplace=True),
        )
        self.score_mlp = nn.Sequential(
            nn.Linear(cfg.score_head_channels, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )
        self.liberty_head = nn.Sequential(
            nn.Conv2d(cfg.channels, cfg.liberty_head_channels, kernel_size=1, bias=False),
            _make_norm(cfg.liberty_head_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg.liberty_head_channels, 7, kernel_size=1),
        )

    def _to_spatial(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, vertices = x.shape
        flat = x.new_zeros((batch, channels, self.spatial_height * self.spatial_width))
        index = self.spatial_index.view(1, 1, -1).expand(batch, channels, -1)
        flat = flat.scatter(2, index, x)
        return flat.view(batch, channels, self.spatial_height, self.spatial_width)

    def _from_spatial(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.view(x.shape[0], x.shape[1], -1)
        return flat.index_select(2, self.spatial_index)

    def _masked_mean(self, x: torch.Tensor) -> torch.Tensor:
        masked = x * self.valid_mask
        summed = masked.sum(dim=(2, 3))
        denom = self.valid_mask.sum(dim=(2, 3)).clamp(min=1.0).to(dtype=x.dtype)
        return summed / denom

    def _apply_backbone(self, x: torch.Tensor, global_features: torch.Tensor | None = None) -> torch.Tensor:
        features = self.stem(self._to_spatial(x)) * self.valid_mask
        if global_features is None:
            global_features = x.new_zeros((x.shape[0], self.global_feature_count))
        global_embedding = self.global_encoder(global_features.to(dtype=x.dtype, device=x.device))
        features = (features + global_embedding.view(x.shape[0], -1, 1, 1)) * self.valid_mask
        for block in self.blocks:
            features = block(features) * self.valid_mask
        return features

    def forward(self, x: torch.Tensor, global_features: torch.Tensor | None = None) -> ModelOutputs:
        features = self._apply_backbone(x, global_features)

        policy_board = self.policy_board_head(features) * self.valid_mask
        policy_logits = self._from_spatial(policy_board).squeeze(1)
        pass_logits = self.policy_pass_head(self._masked_mean(features))
        policy_logits = torch.cat([policy_logits, pass_logits], dim=-1)

        value_features = self.value_head(features) * self.valid_mask
        values = self.value_mlp(self._masked_mean(value_features)).squeeze(-1)

        ownership_map = self.ownership_head(features) * self.valid_mask
        ownership = self._from_spatial(ownership_map).squeeze(1)

        score_features = self.score_head(features) * self.valid_mask
        score = self.score_mlp(self._masked_mean(score_features)).squeeze(-1)
        liberty_logits = self._from_spatial(self.liberty_head(features) * self.valid_mask)
        return ModelOutputs(
            policy_logits=policy_logits,
            value=values,
            ownership=ownership,
            score=score,
            liberty_logits=liberty_logits,
        )


class GlobalPoolPolicyValueNet(PolicyValueNet):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.blocks = nn.ModuleList(
            [GlobalPoolResidualBlock2d(cfg.channels, self.global_feature_count) for _ in range(cfg.residual_blocks)]
        )

    def _apply_backbone(self, x: torch.Tensor, global_features: torch.Tensor | None = None) -> torch.Tensor:
        features = self.stem(self._to_spatial(x)) * self.valid_mask
        if global_features is None:
            global_features = x.new_zeros((x.shape[0], self.global_feature_count))
        global_features = global_features.to(dtype=x.dtype, device=x.device)
        global_embedding = self.global_encoder(global_features)
        features = (features + global_embedding.view(x.shape[0], -1, 1, 1)) * self.valid_mask
        for block in self.blocks:
            features = block(features, self.valid_mask, global_features)
        return features


class HoneycombBlock(nn.Module):
    """Share weights across both vertex orientations and all edge directions."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.update = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        local = self.norm(x)
        neighbors = adjacency @ local
        context = local.mean(dim=1, keepdim=True).expand_as(local)
        return x + self.update(torch.cat((local, neighbors, context), dim=-1))


class VertexNet(nn.Module):
    """Shared vertex heads for the graph and attention backbones."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.board_side = cfg.board_side
        self.global_feature_count = cfg.global_feature_count
        self.vertex_count = BoardTopology(cfg.board_side).vertex_count

    def _init_heads(self, width, liberty_planes):
        self.policy = nn.Linear(width, 1)
        self.ownership = nn.Linear(width, 1)
        self.liberties = None if liberty_planes else nn.Linear(width, 7)
        self.pooled = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))

    def policy_value(self, x: torch.Tensor, global_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference head for tree search. Skip spatial training targets."""
        dtype = self.stem.weight.dtype
        features = self._encode(x.to(dtype), global_features.to(dtype))
        passed, value, _ = self.pooled(features.mean(dim=1)).unbind(dim=-1)
        return torch.cat((self.policy(features).squeeze(-1), passed[:, None]), dim=1), value.tanh()

    def forward(self, x: torch.Tensor, global_features: torch.Tensor | None = None) -> ModelOutputs:
        features = self._encode(x, global_features)
        passed, value, score = self.pooled(features.mean(dim=1)).unbind(dim=-1)
        return ModelOutputs(
            policy_logits=torch.cat((self.policy(features).squeeze(-1), passed[:, None]), dim=1),
            value=value.tanh(), value_logit=value,
            ownership=self.ownership(features).squeeze(-1).tanh(),
            score=score,
            liberty_logits=None if self.liberties is None else self.liberties(features).transpose(1, 2),
        )


class HoneycombNet(VertexNet):
    architecture = "honeycomb"

    def __init__(self, cfg: ModelConfig, *, liberty_planes: bool = False) -> None:
        super().__init__(cfg)
        topology = BoardTopology(cfg.board_side)
        adjacency = torch.zeros(self.vertex_count, self.vertex_count)
        for vertex, neighbors in enumerate(topology.adjacency):
            adjacency[vertex, neighbors] = 1
        self.register_buffer("adjacency", adjacency)
        width = cfg.channels
        extra = 6 if liberty_planes else 0
        self.stem = nn.Linear(input_planes_for_history(cfg.input_history) + extra, width)
        self.global_encoder = nn.Linear(self.global_feature_count, width, bias=False)
        self.blocks = nn.ModuleList(HoneycombBlock(width) for _ in range(cfg.residual_blocks))
        self.norm = nn.LayerNorm(width)
        self._init_heads(width, liberty_planes)

    def _encode(self, x: torch.Tensor, global_features: torch.Tensor | None) -> torch.Tensor:
        features = self.stem(x.transpose(1, 2))
        if global_features is not None:
            features = features + self.global_encoder(global_features).unsqueeze(1)
        for block in self.blocks:
            features = block(features, self.adjacency)
        return self.norm(features)


class RotaryTransformerLayer(nn.Module):
    """Pre-norm attention with a learned 2D wave vector for each rotary pair."""

    def __init__(self, width: int):
        super().__init__()
        self.heads = width // 32
        self.attn_norm = nn.RMSNorm(width, eps=1e-5)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.frequency = nn.Parameter(torch.randn(2, self.heads * 16) * 0.5)
        self.projection = nn.Linear(width, width, bias=False)
        self.ffn_norm = nn.RMSNorm(width, eps=1e-5)
        hidden = 64 * round((8 * width / 3) / 64)
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    fusion = "off"

    def forward(self, x, xy):
        batch, n, width = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(batch, n, 3, self.heads, 32)
        if self.fusion != "off":
            from . import tensor_fusion
            if self.training or torch.is_grad_enabled():
                raise RuntimeError("Fused Transformer is for inference only")
        q, k, v = qkv.unbind(2)
        if self.fusion in ("rope", "combined", "all"):
            q, k = tensor_fusion.rotate(qkv, self.rope_cos, self.rope_sin)
        else:
            phase = (xy @ self.frequency).view(1, n, self.heads, 16)
            c, s = phase.cos(), phase.sin()

            def rotate(t):
                a, b = t.chunk(2, dim=-1)
                return torch.cat((a * c - b * s, b * c + a * s), dim=-1).transpose(1, 2)

            q, k = rotate(q), rotate(k)

        ctx = F.scaled_dot_product_attention(q, k, v.transpose(1, 2))
        update = self.projection(ctx.transpose(1, 2).reshape(batch, n, width))
        if self.fusion == "all":
            x, normalized = tensor_fusion.add_norm(x, update, self.ffn_norm)
        else:
            x = x + update
            normalized = self.ffn_norm(x)
        gu = self.gate_up(normalized)
        if self.fusion in ("gate", "combined", "all"):
            hidden = tensor_fusion.gate(gu)
        else:
            gate, up = gu.chunk(2, dim=-1)
            hidden = F.silu(gate) * up
        return x + self.down(hidden)


class TransformerBottleneck(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        inner = width // 2
        self.compress = nn.Sequential(nn.RMSNorm(width, eps=1e-5), nn.Linear(width, inner, bias=False))
        self.layers = nn.ModuleList(RotaryTransformerLayer(inner) for _ in range(2))
        self.expand = nn.Sequential(nn.RMSNorm(inner, eps=1e-5), nn.Linear(inner, width, bias=False))

    def forward(self, x, xy):
        y = self.compress(x)
        for layer in self.layers:
            y = layer(y, xy)
        return x + self.expand(y)


def honeycomb_geometry(board: BoardTopology):
    """Gather the center and three edge axes, padding missing neighbors with N."""
    n = board.vertex_count
    slots = torch.full((n, 4), n, dtype=torch.long)
    for i, p in enumerate(board.positions):
        slots[i, 0] = i
        for j in board.adjacency[i]:
            q = board.positions[j]
            dx, dy = q.x - p.x, q.y - p.y
            axis = 1 if abs(dx) < 0.5 else (2 if dx * dy > 0 else 3)
            slots[i, axis] = j
    xy = torch.tensor([(p.x, p.y) for p in board.positions], dtype=torch.float32)
    # Each permutation is an output-to-input mapping. The pass index stays fixed.
    lookup = {(round(p.x, 5), round(p.y, 5)): i for i, p in enumerate(board.positions)}
    permutations = []
    for reflection in (1, -1):
        for turn in range(6):
            c, s = cos(turn * pi / 3), sin(turn * pi / 3)
            permutations.append([
                lookup[round(c * p.x - s * p.y, 5), round(reflection * (s * p.x + c * p.y), 5)]
                for p in board.positions
            ] + [n])
    return xy, slots.flatten(), torch.tensor(permutations)


class HoneycombTransformer(VertexNet):
    architecture = "transformer"

    def __init__(self, cfg: ModelConfig, *, liberty_planes: bool = False):
        super().__init__(cfg)
        width = cfg.channels
        if width < 64 or width % 64:
            raise ValueError("Transformer channels must be a positive multiple of 64")
        xy, slots, symmetries = honeycomb_geometry(BoardTopology(cfg.board_side))
        self.register_buffer("xy", xy, persistent=False)
        self.register_buffer("slots", slots, persistent=False)
        self.register_buffer("symmetries", symmetries, persistent=False)
        inputs = input_planes_for_history(cfg.input_history) + (6 if liberty_planes else 0)
        self.stem = nn.Linear(4 * inputs, width)
        self.global_encoder = nn.Linear(self.global_feature_count, width, bias=False)
        self.blocks = nn.ModuleList(TransformerBottleneck(width) for _ in range(cfg.residual_blocks))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self._init_heads(width, liberty_planes)
        # Three incident edge slots. An absent neighbor is distinct from an
        # empty illegal point, whose input planes may also be all zero.
        missing = slots.view(-1, 4)[:, 1:] == self.vertex_count
        self.register_buffer("missing_neighbors", missing.float(), persistent=False)
        if cfg.boundary_features:
            self.boundary_embedding = nn.Parameter(torch.zeros(3, width))
        else:
            self.register_parameter("boundary_embedding", None)

    def _encode(self, x, global_features):
        sites = F.pad(x, (0, 1)).transpose(1, 2).index_select(1, self.slots)
        return self._encode_sites(sites, global_features, self.xy, self.missing_neighbors)

    def _encode_sites(self, sites, global_features, xy, missing):
        features = self.stem(sites.reshape(len(sites), len(xy), -1))
        if self.boundary_embedding is not None:
            features = features + (missing @ self.boundary_embedding).unsqueeze(0)
        if global_features is not None:
            features = features + self.global_encoder(global_features).unsqueeze(1)
        for block in self.blocks:
            features = block(features, xy)
        return self.norm(features)


PolicyModel = PolicyValueNet | VertexNet


def build_model(cfg: ModelConfig, *, liberty_planes: bool = False) -> PolicyModel:
    architecture = str(getattr(cfg, "architecture", "conv2d_resnet")).strip().lower()
    if architecture == "honeycomb":
        return HoneycombNet(cfg, liberty_planes=liberty_planes)
    if architecture == "transformer":
        return HoneycombTransformer(cfg, liberty_planes=liberty_planes)
    if architecture == "conv2d_resnet":
        return PolicyValueNet(cfg)
    if architecture == "global_pool_resnet":
        return GlobalPoolPolicyValueNet(cfg)
    raise ValueError(f"unsupported model architecture: {cfg.architecture}")
