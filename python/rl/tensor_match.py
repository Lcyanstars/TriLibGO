"""Paired, equal-budget checkpoint evaluation for tensor self-play."""

from collections import Counter

import torch


@torch.no_grad()
def audit_match(game, actions):
    """Report repetitions separately, without changing scoring or counting them as wins."""
    state = game.new(len(actions))
    history = []
    for move in actions.to(game.device).T:
        history.append(state[:, :game.n].sign().to(torch.int8))
        state = game.step(state, move, game.features(state).liberties)
    colors = torch.stack(history, 1).cpu().numpy()
    lengths = state[:, -2].tolist()
    repeated = []
    for i, length in enumerate(lengths):
        counts = Counter((t % 2, colors[i, t].tobytes()) for t in range(length))
        repeated.append(max(counts.values()) >= 3)
    unresolved = ((state[:, -3] < 2) & ~game.certified(state)).tolist()
    early = int(((state[:, -2] <= 12) & (state[:, -3] >= 2)).sum())
    return dict(mean_plies=sum(lengths) / len(lengths), ended_by_12=early,
                threefold_games=sum(repeated), threefold_unresolved=sum(a and b for a, b in zip(repeated, unresolved)))


def color_results(margin, known):
    """Black perspective. Rates include known draws, never unresolved caps."""
    margin, known = margin.cpu(), known.cpu()
    black = int(((margin > 0) & known).sum())
    white = int(((margin < 0) & known).sum())
    count = int(known.sum())
    return dict(games=len(known), known=count, unresolved=len(known)-count,
                black_wins=black, white_wins=white, draws=count-black-white,
                black_win_rate=black/count if count else None,
                white_win_rate=white/count if count else None)


def by_seat(margin, known, player):
    """Candidate perspective, split by the color the candidate played."""
    result = {}
    for name, color in (("as_black", 1), ("as_white", -1)):
        mask = player == color
        stats = color_results(margin[mask], known[mask])
        result[name] = dict(games=stats["games"], wins=stats["black_wins"], losses=stats["white_wins"],
                            draws=stats["draws"], unresolved=stats["unresolved"], win_rate=stats["black_win_rate"])
    return result


def match_summary(margin, known, seed):
    """Score the candidate from its own perspective. Resample whole opening pairs."""
    margin = margin.cpu()
    known = known.cpu()
    wins = known & (margin > 0)
    draws = known & (margin == 0)
    losses = known & (margin < 0)
    # Unknown outcomes receive zero credit in the lower estimate. They are
    # reported separately and are never labeled as losses during learning.
    scores = wins.float() + 0.5 * draws.float()
    pairs = scores.view(-1, 2).mean(1)
    rng = torch.Generator().manual_seed(seed)
    samples = torch.randint(len(pairs), (4096, len(pairs)), generator=rng)
    lower = float(pairs[samples].mean(1).quantile(.05))
    return dict(games=len(scores), openings=len(pairs), wins=int(wins.sum()), draws=int(draws.sum()),
                losses=int(losses.sum()), unresolved=int((~known).sum()),
                black_wins=int(wins[::2].sum()), white_wins=int(wins[1::2].sum()),
                score_floor=float(scores.mean()), paired_lower_95=lower,
                passed=len(pairs) >= 64 and lower > .5)


def seat_action(engine, decide, state, features, zeros, seat, use_search):
    """Only evaluate this model's side of each opening pair, with a static half batch."""
    if use_search:
        return decide(state[seat::2], zeros).action
    subset = type(features)(*(field[seat::2] for field in features))
    return engine.masked_policy_value(subset)[0].argmax(1)


@torch.no_grad()
def checkpoint_match(candidate, anchor, decide, anchor_decide, batch, horizon, use_search, seed=73019):
    """Each consecutive pair replays the same opening with the models swapped."""
    if batch % 2 or horizon <= 4:
        raise ValueError("Paired matches require even batches and at least five plies")
    game = candidate.game
    rng = torch.Generator(device=game.device).manual_seed(seed)
    player = 1 - 2 * (torch.arange(batch, device=game.device) % 2)
    state = game.new(batch)
    zeros = torch.zeros(batch // 2, game.n + 1, device=game.device)
    record = []
    for t in range(horizon):
        f = game.features(state)
        if t < 4:
            noise = torch.rand(batch // 2, game.n + 1, device=game.device, generator=rng)
            action = noise.repeat_interleave(2, 0).masked_fill(~f.legal, -1).argmax(1)
        else:
            # Live positions alternate on every ply, including passes. Finished
            # positions are inert. Copy graph outputs before the next replay.
            seat = t % 2
            action = state.new_empty(batch)
            action[seat::2] = seat_action(candidate, decide, state, f, zeros, seat, use_search)
            action[1 - seat::2] = seat_action(anchor, anchor_decide, state, f, zeros, 1 - seat, use_search)
        record.append(action)
        state = game.step(state, action, f.liberties)
    known = (state[:, -3] >= 2) | game.certified(state)
    margin = (game.ownership(state).sum(1) - game.komi) * player
    summary = match_summary(margin, known, seed)
    summary.update(by_seat(margin, known, player), komi=game.komi,
                   colors=color_results(margin * player, known),
                   search=use_search, seed=seed, double_pass=int((state[:, -3] >= 2).sum()),
                   inference_dtype=str(next(candidate.model.parameters()).dtype).removeprefix("torch."))
    return summary, torch.stack(record, 1).cpu()
