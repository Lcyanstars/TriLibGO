from __future__ import annotations

from dataclasses import dataclass, replace
import random
from typing import Callable

import torch

from .config import ExperimentConfig
from .game import GameState, Move
from .game_lifecycle import finalize_game, new_game_from_config
from .mcts import MCTS
from .model import PolicyModel


@dataclass
class EvaluationSummary:
    wins: int
    losses: int
    draws: int

    @property
    def win_rate(self) -> float:
        total = self.wins + self.losses + self.draws
        return self.wins / total if total else 0.0


def opening_position(cfg: ExperimentConfig, seed: int) -> GameState:
    rng = random.Random(seed)
    state = new_game_from_config(cfg)
    for _ in range(cfg.evaluation.opening_moves):
        placements = [m for m in state.legal_moves() if m.kind == "place"]
        if not placements:
            break
        state.apply_move(rng.choice(placements))
    return state


def play_match(
    black_model: PolicyModel,
    white_model: PolicyModel,
    cfg: ExperimentConfig,
    simulations_override: int | None = None,
    opening_seed: int = 0,
) -> float:
    simulations = simulations_override if simulations_override is not None else cfg.evaluation.simulations
    if simulations is None or simulations <= 0:
        simulations = cfg.mcts.simulations
    eval_mcts = replace(cfg.mcts, simulations=simulations)
    black_search = MCTS(
        black_model,
        eval_mcts,
        next(black_model.parameters()).device,
        input_history=cfg.model.input_history,
        root_noise_enabled=False,
        exploration_scale=1.0,
    )
    white_search = MCTS(
        white_model,
        eval_mcts,
        next(white_model.parameters()).device,
        input_history=cfg.model.input_history,
        root_noise_enabled=False,
        exploration_scale=1.0,
    )
    state = opening_position(cfg, opening_seed)
    for _ in range(len(state.move_history), cfg.selfplay.max_moves):
        if state.finished:
            break
        search = black_search if state.to_play == 1 else white_search
        search_result = search.run(state)
        action = search_result.best_action()
        move = Move.pass_turn() if action == state.topology.vertex_count else Move.place(action)
        state.apply_move(move)
    return finalize_game(state, cfg).result.value


def evaluate_candidate(
    candidate: PolicyModel,
    incumbent: PolicyModel,
    cfg: ExperimentConfig,
    games_override: int | None = None,
    simulations_override: int | None = None,
    candidate_starts_black: bool = True,
    progress_callback: Callable[[int, int], None] | None = None,
    opening_seed: int | None = None,
) -> EvaluationSummary:
    wins = losses = draws = 0
    total_games = games_override if games_override is not None else cfg.evaluation.games
    for game_index in range(total_games):
        candidate_is_black = candidate_starts_black if game_index % 2 == 0 else not candidate_starts_black
        seed = (cfg.seed if opening_seed is None else opening_seed) + game_index // 2
        if candidate_is_black:
            result = play_match(candidate, incumbent, cfg, simulations_override, seed)
        else:
            result = -play_match(incumbent, candidate, cfg, simulations_override, seed)

        if result > 0:
            wins += 1
        elif result < 0:
            losses += 1
        else:
            draws += 1
        if progress_callback is not None:
            progress_callback(game_index + 1, total_games)
    return EvaluationSummary(wins=wins, losses=losses, draws=draws)
