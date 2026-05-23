from __future__ import annotations

from dataclasses import dataclass

from .config import ExperimentConfig
from .game import GameConfig, GameState, Score, Stone


@dataclass
class FinalizedGame:
    result: Score
    end_reason: str
    board_before_cleanup: list[Stone]
    cleaned_dead_vertices: list[int]


def game_config_from_experiment(cfg: ExperimentConfig, komi: float | None = None) -> GameConfig:
    return GameConfig(
        side_length=cfg.model.board_side,
        komi=float(cfg.rules.komi if komi is None else komi),
        allow_suicide=cfg.rules.allow_suicide,
        opening_no_pass_moves=cfg.rules.opening_no_pass_moves,
        cleanup_dead_stones=cfg.rules.cleanup_dead_stones,
        cleanup_dead_stones_mode=cfg.rules.cleanup_dead_stones_mode,
        cleanup_candidate_max_liberties=cfg.rules.cleanup_candidate_max_liberties,
        cleanup_local_search_depth=cfg.rules.cleanup_local_search_depth,
        cleanup_local_search_nodes=cfg.rules.cleanup_local_search_nodes,
        cleanup_preserve_seki=cfg.rules.cleanup_preserve_seki,
        cleanup_mark_unresolved=cfg.rules.cleanup_mark_unresolved,
    )


def new_game_from_config(cfg: ExperimentConfig, komi: float | None = None) -> GameState:
    return GameState(game_config_from_experiment(cfg, komi=komi))


def final_end_reason(state: GameState, max_moves: int) -> str:
    if len(state.move_history) >= max_moves and not state.finished:
        return "max_moves"
    return state.end_reason or "score"


def finalize_game(state: GameState, cfg: ExperimentConfig) -> FinalizedGame:
    end_reason = final_end_reason(state, cfg.selfplay.max_moves)
    board_before_cleanup = state.board.copy()
    result = state.finalize_score(end_reason)
    if state.terminal_board_before_cleanup:
        board_before_cleanup = state.terminal_board_before_cleanup.copy()
    cleaned_dead_vertices = [
        index
        for index, (before, after) in enumerate(zip(board_before_cleanup, state.board))
        if before != Stone.EMPTY and after == Stone.EMPTY
    ]
    return FinalizedGame(
        result=result,
        end_reason=state.end_reason or end_reason,
        board_before_cleanup=board_before_cleanup,
        cleaned_dead_vertices=cleaned_dead_vertices,
    )
