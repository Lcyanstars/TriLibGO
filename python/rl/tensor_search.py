"""Device-resident sequential halving with a small PUCT tree per candidate."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .tensor_game import Features, TensorGame


class Decision(NamedTuple):
    action: Tensor
    target: Tensor
    next_state: Tensor
    log_prior: Tensor | None = None


def completed_advantage(logp, estimate, values, visits):
    """Complete missing Qs and scale once per root, including eliminated moves."""
    visited = visits > 0
    weight = logp.exp() * visited
    mean = (weight * values).sum(1) / weight.sum(1).clamp_min(1e-20)
    count = visits.sum(1)
    mixed = (estimate + count * mean) / (count + 1)
    advantage = (values - mixed[:, None]).masked_fill(~visited, 0.)
    # A floor avoids magnifying tiny value differences on an untrained net.
    spread = (advantage.amax(1) - advantage.amin(1)).clamp_min(1.)
    scale = (50 + visits.amax(1)) * 0.1 / spread
    return advantage * scale[:, None]


class TensorSearch:
    """Eight root candidates and 8+4+2+2 simulations at the default budget.

    Every live branch gets one sequential leaf per sweep. Only the fixed
    sweep/depth loops run in Python. No variable-length per-position lists.
    """

    def __init__(self, game: TensorGame, model: nn.Module, simulations: int = 16,
                 q_scale: float = 3.0, c_puct: float = 1.5, backend: str = "torch",
                 rescale_q: bool = False, root_candidates: int = 8):
        if simulations < 16 or simulations % 16:
            raise ValueError("simulations must be a positive multiple of 16")
        # Each pair is (surviving roots, additional visits per root).
        # Preserve the original 8-way allocation and give 16-way stages equal budgets.
        if root_candidates == 8:
            unit = simulations // 16
            self.stages = ((8, unit), (4, unit), (2, 2 * unit))
        elif root_candidates == 16 and simulations % 64 == 0:
            self.stages = tuple((width, simulations // (4 * width)) for width in (16, 8, 4, 2))
        else:
            raise ValueError("Use 8 roots, or 16 roots with a multiple of 64 simulations")
        self.root_candidates = root_candidates
        if backend not in ("reference", "torch", "triton"):
            raise ValueError(f"Unknown search backend: {backend}")
        self.cpu_shortcuts = backend == "torch" and game.device.type == "cpu"
        self.kernels = None
        if backend == "triton":
            if game.device.type != "cuda":
                raise ValueError("Triton search requires CUDA")
            from . import tensor_kernels
            self.kernels = tensor_kernels
            # Missing neighbors are self loops, a no-op for bitwise union.
            self.score_adj = torch.where(game.edge, game.adj, game.vertices[:, None]).int().contiguous()
        self.game = game
        self.model = model
        self.inference = getattr(model, "policy_value", None) if backend != "reference" else None
        self.q_scale = q_scale
        self.c_puct = c_puct
        self.rescale_q = rescale_q

    def masked_policy_value(self, f: Features) -> tuple[Tensor, Tensor]:
        """Shared inference and legal mask for raw play and tree search."""
        if self.inference is None:
            out = self.model(f.planes, f.globals)
            logits, value = out.policy_logits, out.value
        else:
            logits, value = self.inference(f.planes, f.globals)
        # Keep masking, probabilities and tree statistics in FP32.
        return logits.float().masked_fill(~f.legal, -1e9), value.float()

    def _prior(self, f: Features) -> tuple[Tensor, Tensor]:
        logits, value = self.masked_policy_value(f)
        return logits.log_softmax(-1), value

    def evaluate(self, state: Tensor, reuse=None, parent=None, chosen=None) -> tuple[Tensor, Tensor, Tensor]:
        f = self.game.features(state)
        if reuse is None:
            prior, value = self._prior(f)
        else:
            prior, value = reuse.leaf(state, f, parent, chosen)
        terminal = state[:, -3] >= 2
        if self.kernels is not None:
            scores = self.kernels.terminal_scores(state, self.score_adj)
        elif self.cpu_shortcuts:
            if not terminal.any():
                return prior.exp(), value, f.liberties
            scores = torch.zeros_like(value)
            scores[terminal] = self.game.ownership(state[terminal]).sum(-1)
        else:
            scores = self.game.ownership(state).sum(-1)
        outcome = (scores - self.game.device_komi).sign()
        value = torch.where(terminal, outcome * state[:, -4], value)
        return prior.exp(), value, f.liberties

    def _select(self, row, slot, links, probs, visits, totals):
        if self.kernels is not None:
            return self.kernels.select_leaf(links, probs, visits, totals, self.c_puct)
        parent = torch.zeros_like(row)
        chosen = torch.zeros_like(row)
        moving = torch.ones_like(row, dtype=torch.bool)
        for _depth in range(slot):
            child = links[row, parent]
            count = visits.gather(1, child) * (child != 0)
            q = -totals.gather(1, child) / count.clamp_min(1) * (child != 0)
            p = probs[row, parent]
            scale = self.c_puct * visits[row, parent].sqrt()
            score = q + scale[:, None] * p / (1 + count)
            choice = score.masked_fill(p == 0, -1e9).argmax(1)
            chosen = torch.where(moving, choice, chosen)
            nxt = child[row, choice]
            moving = moving & (nxt != 0)
            if self.cpu_shortcuts and not moving.any():
                break
            parent = torch.where(moving, nxt, parent)
        return parent, chosen

    @torch.no_grad()
    def decide(self, state: Tensor, noise: Tensor, *, reuse=None) -> Decision:
        game = self.game
        f = game.features(state)
        logp, estimate = self._prior(f) if reuse is None else reuse.root(state, f)
        ranking = logp + noise
        batch, actions = logp.shape
        device = state.device
        roots = self.root_candidates
        candidates = ranking.topk(roots, dim=1).indices
        valid = f.legal.gather(1, candidates)
        # Late boards can have fewer legal actions than candidates. Pad and ignore
        # invalid branches, never simulate a placement on an occupied point.
        safe = torch.where(valid, candidates, candidates[:, :1])
        first = game.step(state.repeat_interleave(roots, 0), safe.flatten(),
                          f.liberties.repeat_interleave(roots, 0))
        prior, value, liberties = self.evaluate(first, reuse, chosen=safe.flatten())
        slots = sum(count for _, count in self.stages)
        size = batch * roots
        states = first.new_zeros(size, slots, first.shape[-1])
        libs = first.new_zeros(size, slots, game.n)
        probs = prior.new_zeros(size, slots, actions)
        links = first.new_zeros(size, slots, actions)
        visits = prior.new_zeros(size, slots)
        totals = torch.zeros_like(visits)
        ancestry = prior.new_zeros(size, slots, slots)
        states[:, 0], libs[:, 0], probs[:, 0] = first, liberties, prior
        visits[:, 0].fill_(1)
        totals[:, 0].copy_(value)
        ancestry[:, 0, 0].fill_(1)
        all_q, all_visits = torch.zeros_like(logp), torch.zeros_like(logp)
        slot = 1
        for stage, (width, visits_per_root) in enumerate(self.stages):
            sweeps = visits_per_root - int(stage == 0)
            row = torch.arange(batch * width, device=device)
            for _ in range(sweeps):
                # Select a leaf in each tree, using child values from the
                # opposite perspective. Slot zero doubles as the null link.
                parent, chosen = self._select(row, slot, links, probs, visits, totals)
                leaf = game.step(states[row, parent], chosen, libs[row, parent])
                prior, value, liberties = self.evaluate(leaf, reuse, parent, chosen)
                states[:, slot], libs[:, slot], probs[:, slot] = leaf, liberties, prior
                # Avoid a host scalar tensor in index_put_ during CUDA capture.
                links[row, parent, chosen] = torch.full_like(parent, slot)
                # Stepping a finished row is a no-op and does not swap color.
                direction = (states[row, parent, -3] >= 2).float().mul_(2).sub_(1)
                path = ancestry[row, parent] * direction[:, None]
                path[:, slot].fill_(1)
                ancestry[:, slot] = path
                visits += path.abs()
                totals += value[:, None] * path
                slot += 1
            # Retain estimates for discarded actions in the training target.
            valid = f.legal.gather(1, candidates)
            branch_q = (-totals[:, 0] / visits[:, 0]).view(batch, width)
            all_q.scatter_(1, candidates, branch_q)
            all_visits.scatter_(1, candidates, visits[:, 0].view(batch, width) * valid)
            if self.rescale_q:
                improvement = completed_advantage(logp, estimate, all_q, all_visits)
                rank = (ranking + improvement).gather(1, candidates)
            else:
                rank = ranking.gather(1, candidates) + self.q_scale * branch_q
            winners = rank.topk(width // 2, dim=1).indices
            candidates = candidates.gather(1, winners)
            if reuse is not None:
                reuse.advance(winners, states, links)
            if width > 2:
                keep = (winners + torch.arange(batch, device=device)[:, None] * width).flatten()
                states, libs, probs, links, visits, totals, ancestry = (
                    t.index_select(0, keep) for t in (states, libs, probs, links, visits, totals, ancestry)
                )
        if not self.rescale_q:
            weight = logp.exp() * (all_visits > 0)
            q_mean = (weight * all_q).sum(1) / weight.sum(1).clamp_min(1e-20)
            count = all_visits.sum(1)
            mixed = (estimate + count * q_mean) / (count + 1)
            q = torch.where(all_visits > 0, all_q, mixed[:, None])
            improvement = self.q_scale * q
        target = (logp + improvement).softmax(1) * f.legal
        action = candidates[:, 0].masked_fill(state[:, -3] >= 2, game.n)
        return Decision(action, target, game.step(state, action, f.liberties), logp)
