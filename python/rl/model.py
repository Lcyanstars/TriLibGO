from __future__ import annotations

from dataclasses import dataclass
import inspect
from math import sqrt

import torch
from torch import nn

from .config import ModelConfig, input_planes_for_history
from .topology import BoardTopology

@dataclass(frozen=True)
class ModelOutputs:
    policy_logits: torch.Tensor
    value: torch.Tensor
    ownership: torch.Tensor
    score: torch.Tensor
    liberty_logits: torch.Tensor | None = None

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


class HoneycombNet(nn.Module):
    """Graph policy-value network with the same input and export contract as the CNN."""

    def __init__(self, cfg: ModelConfig, *, liberty_planes: bool = False) -> None:
        super().__init__()
        self.board_side = cfg.board_side
        self.global_feature_count = cfg.global_feature_count
        topology = BoardTopology(cfg.board_side)
        self.vertex_count = topology.vertex_count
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
        self.policy = nn.Linear(width, 1)
        self.ownership = nn.Linear(width, 1)
        self.liberties = None if liberty_planes else nn.Linear(width, 7)
        self.pooled = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))

    def _encode(self, x: torch.Tensor, global_features: torch.Tensor | None) -> torch.Tensor:
        features = self.stem(x.transpose(1, 2))
        if global_features is not None:
            features = features + self.global_encoder(global_features).unsqueeze(1)
        for block in self.blocks:
            features = block(features, self.adjacency)
        return self.norm(features)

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
            value=value.tanh(),
            ownership=self.ownership(features).squeeze(-1).tanh(),
            score=score,
            liberty_logits=None if self.liberties is None else self.liberties(features).transpose(1, 2),
        )


PolicyModel = PolicyValueNet | HoneycombNet


def build_model(cfg: ModelConfig) -> PolicyModel:
    architecture = str(getattr(cfg, "architecture", "conv2d_resnet")).strip().lower()
    if architecture == "honeycomb":
        return HoneycombNet(cfg)
    if architecture == "conv2d_resnet":
        return PolicyValueNet(cfg)
    if architecture == "global_pool_resnet":
        return GlobalPoolPolicyValueNet(cfg)
    raise ValueError(f"unsupported model architecture: {cfg.architecture}")
