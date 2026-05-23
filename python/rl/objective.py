from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .model import as_model_outputs
from .selfplay import TrainingSample


@dataclass
class TrainingBatchTensors:
    states: torch.Tensor
    global_features: torch.Tensor
    policy_targets: torch.Tensor
    liberty_targets: torch.Tensor
    eye_fill_bad_masks: torch.Tensor
    value_targets: torch.Tensor
    ownership_targets: torch.Tensor
    score_targets: torch.Tensor
    sample_weights: torch.Tensor
    policy_weights: torch.Tensor
    terminal_weights: torch.Tensor
    batch_weight_sum: float

    @property
    def sample_count(self) -> int:
        return int(self.states.shape[0])

    @property
    def policy_weight_sum(self) -> torch.Tensor:
        return torch.clamp(self.policy_weights.sum(), min=1e-6)

    @property
    def terminal_weight_sum(self) -> torch.Tensor:
        return torch.clamp(self.terminal_weights.sum(), min=1e-6)


@dataclass
class TrainingObjectiveResult:
    total_loss: torch.Tensor
    metrics: dict[str, float]


def empty_training_metrics() -> dict[str, float]:
    return {
        "policy_loss": 0.0,
        "policy_entropy": 0.0,
        "entropy_bonus": 0.0,
        "eye_fill_loss": 0.0,
        "eye_fill_bad_prob": 0.0,
        "value_loss": 0.0,
        "ownership_loss": 0.0,
        "score_loss": 0.0,
        "liberty_loss": 0.0,
        "total_loss": 0.0,
        "effective_batch_size": 0.0,
        "avg_batch_weight": 0.0,
        "grad_norm": 0.0,
        "clipped_grad_norm": 0.0,
    }


def _sample_vector_or_zeros(sample: TrainingSample, field: str, size: int, dtype: np.dtype) -> np.ndarray:
    value = getattr(sample, field, None)
    if value is None or getattr(value, "shape", (0,))[0] != size:
        return np.zeros(size, dtype=dtype)
    return np.asarray(value, dtype=dtype)


def make_training_batch_tensors(
    batch: list[TrainingSample],
    model: torch.nn.Module,
    device: torch.device,
) -> TrainingBatchTensors:
    states = torch.tensor(np.stack([sample.state_planes for sample in batch]), dtype=torch.float32, device=device)
    policy_targets = torch.tensor(np.stack([sample.policy_target for sample in batch]), dtype=torch.float32, device=device)
    action_size = int(policy_targets.shape[-1])
    vertex_count = action_size - 1
    global_feature_count = int(getattr(model, "global_feature_count", 8))

    global_features = torch.tensor(
        np.stack(
            [
                _sample_vector_or_zeros(sample, "global_features", global_feature_count, np.float32)
                for sample in batch
            ]
        ),
        dtype=torch.float32,
        device=device,
    )
    liberty_targets = torch.tensor(
        np.stack(
            [
                _sample_vector_or_zeros(sample, "liberty_target", vertex_count, np.int64)
                for sample in batch
            ]
        ),
        dtype=torch.long,
        device=device,
    )
    eye_fill_bad_masks = torch.tensor(
        np.stack(
            [
                _sample_vector_or_zeros(sample, "eye_fill_bad_action_mask", action_size, np.float32)
                for sample in batch
            ]
        ),
        dtype=torch.float32,
        device=device,
    )
    value_targets = torch.tensor([sample.value_target for sample in batch], dtype=torch.float32, device=device)
    ownership_targets = torch.tensor(np.stack([sample.ownership_target for sample in batch]), dtype=torch.float32, device=device)
    score_targets = torch.tensor([sample.score_target for sample in batch], dtype=torch.float32, device=device)
    sample_weights = torch.tensor([sample.sample_weight for sample in batch], dtype=torch.float32, device=device)
    policy_weights = torch.tensor(
        [getattr(sample, "policy_weight", sample.sample_weight) for sample in batch],
        dtype=torch.float32,
        device=device,
    )
    terminal_weights = torch.tensor(
        [getattr(sample, "terminal_weight", sample.sample_weight) for sample in batch],
        dtype=torch.float32,
        device=device,
    )
    return TrainingBatchTensors(
        states=states,
        global_features=global_features,
        policy_targets=policy_targets,
        liberty_targets=liberty_targets,
        eye_fill_bad_masks=eye_fill_bad_masks,
        value_targets=value_targets,
        ownership_targets=ownership_targets,
        score_targets=score_targets,
        sample_weights=sample_weights,
        policy_weights=policy_weights,
        terminal_weights=terminal_weights,
        batch_weight_sum=float(sample_weights.sum().item()),
    )


def compute_training_objective(
    model: torch.nn.Module,
    batch: list[TrainingSample],
    cfg: object,
    device: torch.device,
) -> TrainingObjectiveResult:
    tensors = make_training_batch_tensors(batch, model, device)
    try:
        outputs = model(tensors.states, tensors.global_features)
    except TypeError:
        outputs = model(tensors.states)

    model_outputs = as_model_outputs(outputs)
    policy_logits = model_outputs.policy_logits
    values = model_outputs.value
    ownership = model_outputs.ownership
    score = model_outputs.score
    liberty_logits = model_outputs.liberty_logits

    log_probs = F.log_softmax(policy_logits, dim=-1)
    probs = log_probs.exp()
    policy_loss = ((-(tensors.policy_targets * log_probs).sum(dim=-1)) * tensors.policy_weights).sum() / tensors.policy_weight_sum

    entropy_mask = tensors.policy_targets > 0.0
    has_entropy_actions = entropy_mask.any(dim=-1, keepdim=True)
    entropy_mask = torch.where(has_entropy_actions, entropy_mask, torch.ones_like(entropy_mask))
    masked_logits = policy_logits.masked_fill(~entropy_mask, -1e9)
    masked_log_probs = F.log_softmax(masked_logits, dim=-1)
    masked_probs = masked_log_probs.exp() * entropy_mask
    policy_entropy = ((-(masked_probs * masked_log_probs).sum(dim=-1)) * tensors.policy_weights).sum() / tensors.policy_weight_sum
    entropy_bonus = max(0.0, float(getattr(cfg.training, "policy_entropy_weight", 0.0))) * policy_entropy

    eye_fill_bad_prob_per_sample = torch.clamp((probs * tensors.eye_fill_bad_masks).sum(dim=-1), min=0.0, max=1.0 - 1e-6)
    eye_fill_loss = ((-torch.log1p(-eye_fill_bad_prob_per_sample)) * tensors.policy_weights).sum() / tensors.policy_weight_sum
    eye_fill_loss_weight = max(0.0, float(getattr(cfg.training, "eye_fill_loss_weight", 0.0)))

    value_loss = (F.mse_loss(values, tensors.value_targets, reduction="none") * tensors.terminal_weights).sum() / tensors.terminal_weight_sum
    ownership_loss = (
        F.mse_loss(ownership, tensors.ownership_targets, reduction="none").mean(dim=-1) * tensors.terminal_weights
    ).sum() / tensors.terminal_weight_sum

    score_loss_scale = max(float(getattr(cfg.training, "score_loss_scale", 1.0)), 1e-6)
    normalized_score = score / score_loss_scale
    normalized_score_targets = tensors.score_targets / score_loss_scale
    score_loss = (
        F.smooth_l1_loss(normalized_score, normalized_score_targets, reduction="none") * tensors.terminal_weights
    ).sum() / tensors.terminal_weight_sum

    if liberty_logits is not None:
        liberty_loss_per_vertex = F.cross_entropy(liberty_logits, tensors.liberty_targets, reduction="none")
        liberty_loss = (liberty_loss_per_vertex.mean(dim=-1) * tensors.sample_weights).sum() / torch.clamp(
            tensors.sample_weights.sum(),
            min=1e-6,
        )
    else:
        liberty_loss = torch.zeros((), dtype=torch.float32, device=device)

    total_loss = (
        cfg.training.policy_loss_weight * policy_loss
        + cfg.training.value_loss_weight * value_loss
        + cfg.training.ownership_loss_weight * ownership_loss
        + cfg.training.score_loss_weight * score_loss
        + eye_fill_loss_weight * eye_fill_loss
        + max(0.0, float(getattr(cfg.training, "liberty_loss_weight", 0.0))) * liberty_loss
        - entropy_bonus
    )

    return TrainingObjectiveResult(
        total_loss=total_loss,
        metrics={
            "policy_loss": float(policy_loss.item()),
            "policy_entropy": float(policy_entropy.item()),
            "entropy_bonus": float(entropy_bonus.item()),
            "eye_fill_loss": float(eye_fill_loss.item()),
            "eye_fill_bad_prob": float(eye_fill_bad_prob_per_sample.mean().item()),
            "value_loss": float(value_loss.item()),
            "ownership_loss": float(ownership_loss.item()),
            "score_loss": float(score_loss.item()),
            "liberty_loss": float(liberty_loss.item()),
            "total_loss": float(total_loss.item()),
            "effective_batch_size": tensors.batch_weight_sum,
            "avg_batch_weight": tensors.batch_weight_sum / max(tensors.sample_count, 1),
        },
    )
