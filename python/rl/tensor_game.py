"""Batched honeycomb rules. No CPU queries or per-game control flow in the hot path."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from .topology import BoardTopology


class Features(NamedTuple):
    planes: Tensor
    globals: Tensor
    legal: Tensor
    classes: Tensor
    liberties: Tensor


class TensorGame:
    """State [B, 2*N+4] holds signed chain IDs, previous colors, player,
    consecutive passes, turn and last action. Black is +1, pass is N.
    A chain's ID is one plus the index of one of its stones.
    """

    def __init__(self, side: int, device: torch.device, komi: float = 2.5, opening: int = 8,
                 *, liberty_planes: bool = False):
        if side < 2:
            raise ValueError("Expected side >= 2")
        topology = BoardTopology(side)
        self.n = topology.vertex_count
        self.device = device
        self.komi = komi
        # CUDA graphs capture this address. Update the scalar in place between rounds.
        self.device_komi = torch.tensor(komi, dtype=torch.float32, device=device)
        self.opening = opening
        self.liberty_planes = liberty_planes
        self.vertices = torch.arange(self.n, device=device)
        adj = torch.tensor([ns + [-1] * (3 - len(ns)) for ns in topology.adjacency], device=device)
        self.edge = adj >= 0
        self.adj = adj.clamp_min(0)
        self.classes = torch.arange(1, 7, device=device)

    def set_komi(self, komi: float):
        self.komi = komi
        self.device_komi.fill_(komi)

    def new(self, batch: int) -> Tensor:
        state = torch.zeros(batch, 2 * self.n + 4, dtype=torch.long, device=self.device)
        state[:, -4] = 1
        state[:, -1] = self.n
        return state

    def _liberties(self, board: Tensor, points: Tensor | None = None) -> Tensor:
        # Each empty point contributes once per distinct adjacent chain.
        ids = board.abs()
        a, b, c = (ids[:, self.adj] * self.edge).unbind(-1)
        adjacent = torch.stack((a, b * (b != a), c * (c != a) * (c != b)), -1)
        adjacent = adjacent * ((board == 0) if points is None else points).unsqueeze(-1)
        counts = board.new_zeros(board.shape[0], self.n + 1)
        counts.scatter_add_(1, adjacent.flatten(1), torch.ones_like(adjacent.flatten(1)))
        return counts.gather(1, ids) * (ids != 0)

    def features(self, state: Tensor, komi: Tensor | None = None) -> Features:
        board = state[:, :self.n]
        prev = state[:, self.n:2*self.n]
        turn, passes, ply, last = state[:, -4:].split(1, 1)
        relative = board * turn
        libs = self._liberties(board)
        near = relative[:, self.adj]
        near_libs = libs[:, self.adj]
        safe = (near == 0) | ((near > 0) & (near_libs > 1)) | ((near < 0) & (near_libs == 1))
        # A simple ko reversal must restore a single captured stone, removing
        # the previous singleton whose sole liberty is that point.
        removed = (board == 0) & (prev == turn)
        last_ids = (last + 1) * -turn
        singleton = ((board == last_ids).sum(1, keepdim=True) == 1) & (last < self.n)
        ko = removed & (removed.sum(1, keepdim=True) == 1) & singleton
        ko = ko & ((near == -(last + 1).unsqueeze(-1)) & (near_libs == 1) & self.edge).any(-1)
        placements = (board == 0) & (safe & self.edge).any(-1) & ~ko
        legal = torch.cat((placements, ply >= self.opening), 1) & (passes < 2)
        classes = libs.clamp_max(3) + 3 * (relative < 0).long()
        reps = (board.abs() == self.vertices + 1)
        counts = ((classes * reps).unsqueeze(-1) == self.classes).sum(1).float() / self.n
        extras = torch.cat(((turn > 0).float(), passes.float() / 2), 1)
        planes = torch.stack((relative > 0, relative < 0, legal[:, :-1],
                              self.vertices == last, prev == turn, prev == -turn), 1)
        if self.liberty_planes:
            planes = torch.cat((planes, classes[:, None, :] == self.classes[:, None]), dim=1)
            compensation = self.device_komi if komi is None else komi
            extras = torch.cat((extras, -turn * compensation / 12.), 1)
        return Features(planes.float(), torch.cat((counts, extras), 1), legal, classes, libs)

    def step(self, state: Tensor, action: Tensor, liberties: Tensor) -> Tensor:
        """Apply legal actions simultaneously. Finished rows remain unchanged."""
        board = state[:, :self.n]
        turn, passes, ply, _ = state[:, -4:].split(1, 1)
        index = action.clamp_max(self.n - 1)
        passing = action[:, None] == self.n
        neighbors = self.adj[index]
        ids = board.gather(1, neighbors)
        valid = self.edge[index] & ~passing
        take = valid & (ids * turn < 0) & (liberties.gather(1, neighbors) == 1)
        join = valid & (ids * turn > 0)
        matches = board.unsqueeze(-1) == ids[:, None, :]
        captured = (matches & take[:, None, :]).any(-1)
        merged = (matches & join[:, None, :]).any(-1) | (self.vertices == action[:, None])
        updated = torch.where(merged, turn * (action[:, None] + 1), board * ~captured)
        new_state = torch.cat((updated, board.sign(), -turn, (passes + 1) * passing,
                               ply + 1, action[:, None]), 1)
        return torch.where(passes >= 2, state, new_state)

    def captures(self, state: Tensor, liberties: Tensor) -> Tensor:
        """Number of opponent stones taken per placement, before legality masking."""
        ids = state[:, :self.n]
        near = ids[:, self.adj] * self.edge
        killed = (near * state[:, -4, None, None] < 0) & (liberties[:, self.adj] == 1)
        sizes = ids.new_zeros(len(state), self.n + 1)
        sizes.scatter_add_(1, ids.abs(), (ids != 0).long())
        a, b, c = near.abs().unbind(-1)
        adj = torch.stack((a, b * (a != b), c * (c != a) * (c != b)), -1)
        return (sizes.gather(1, adj.flatten(1)).reshape(adj.shape) * killed).sum(-1)

    def ownership(self, state: Tensor) -> Tensor:
        """Flood both colors through empty vertices. Mixed regions cancel."""
        color = state[:, :self.n].sign().to(torch.int32)
        reach = color.masked_fill(color < 0, 2)
        # A winding empty corridor can be longer than the board diameter.
        for _ in range(self.n - 1):
            a, b, c = (reach[:, self.adj] * self.edge).unbind(-1)
            reach = torch.where(color == 0, reach | a | b | c, reach)
        return (reach == 1).float() - (reach == 2).float()

    def certified(self, state: Tensor) -> Tensor:
        """Enough secure points for a strict win even if every other point is lost."""
        safe = self.secure_points(state)
        return ((safe == 1).sum(1) * 2 > self.n + self.komi) | (
            (safe == -1).sum(1) * 2 > self.n - self.komi)

    def secure_points(self, state: Tensor) -> Tensor:
        """Signed stones and adjacent single-point eyes safe under repeated passes.
        Prune chains without two eyes to a fixed point. Used once per batch at the cap.
        """
        board = state[:, :self.n]
        keep = board != 0
        for _ in range(self.n + 1):
            live = board * keep
            adjacent = live[:, self.adj]
            black = ((adjacent > 0) | ~self.edge).all(-1)
            white = ((adjacent < 0) | ~self.edge).all(-1)
            eyes = (black.long() - white.long()) * (board == 0)
            keep = keep & (self._liberties(live, eyes != 0) >= 2)
        return live.sign() + eyes
