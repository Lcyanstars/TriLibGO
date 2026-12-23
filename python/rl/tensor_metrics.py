"""Round-level diagnostics for the tensor learner. No per-move device synchronization."""

from collections import Counter
from statistics import median

import torch


class LearnerStats:
    """Accumulate detached sums on the learner's device until the round ends."""

    def __init__(self):
        self.batches = []
        self.norms = []

    @torch.no_grad()
    def record(self, policy, pi, known, value, terminal, ownership, score, score_error, value_loss=None):
        entropy = -(pi * pi.clamp_min(1e-20).log()).sum()
        self.batches.append(torch.stack((
            policy.sum(), entropy, known.sum(), (known * value).sum(),
            terminal.sum(), (terminal * ownership).sum(), (terminal * score).sum(),
            (terminal * score_error.abs()).sum(), (known * (value if value_loss is None else value_loss)).sum(),
        )))

    def summary(self, samples):
        ce, entropy, known, squared, ended, owner, score, error, objective = torch.stack(self.batches).sum(0).tolist()
        norms = torch.stack(self.norms)
        mean, peak, clipped = torch.stack((norms.mean(), norms.max(), (norms > 1.).float().mean())).tolist()
        return dict(samples=samples, known_samples=int(known), terminal_samples=int(ended),
                    policy_ce=ce / samples, target_entropy=entropy / samples,
                    value_loss=objective / known if known else None,
                    policy_kl=(ce - entropy) / samples, value_mse=squared / known if known else None,
                    ownership_mse=owner / ended if ended else None,
                    score_loss=score / ended if ended else None, score_mae=error / ended if ended else None,
                    grad_norm_mean=mean, grad_norm_max=peak, grad_clip_fraction=clipped)


@torch.no_grad()
def fresh_predictions(search, chunk):
    """Use the generating network before learning, with no noise or augmentation.

    Each game supplies one observation per phase. Short games can reuse a position
    across phases. Training masks exclude uniform openings and finished rows.
    """
    first = chunk.trainable.long().argmax(0)
    last = first + chunk.trainable.long().sum(0) - 1
    rows = torch.arange(len(first), device=first.device)
    known = chunk.terminal | chunk.certified
    margin = chunk.ownership.sum(1) - chunk.komi
    result = {}
    for phase, t in (("first", first), ("middle", (first + last) // 2), ("last", last)):
        state = chunk.state[t, rows]
        pi = chunk.target[t, rows]
        logits, value = search.masked_policy_value(search.game.features(state, chunk.komi))
        logp = logits.log_softmax(1)
        outcome = margin.sign() * state[:, -4]
        decisive = known & (outcome != 0)
        valid = chunk.trainable[t, rows]
        labeled = known & valid
        decisive = decisive & valid
        kl = (pi * (pi.clamp_min(1e-20).log() - logp)).sum(1)
        metrics = torch.stack((
            valid.sum(), (kl * valid).sum(), ((logp.argmax(1) == pi.argmax(1)) & valid).sum(),
            (logp.exp().amax(1) * valid).sum(), labeled.sum(),
            ((value - outcome).square() * labeled).sum(), decisive.sum(),
            ((value.sign() == outcome) & decisive).sum(), (value.abs() * valid).sum(),
            ((value * outcome < -.9) & decisive).sum(),
        )).tolist()
        n, divergence, agree, confidence, labels, mse, wins, correct, magnitude, confident_errors = metrics
        result[phase] = dict(samples=int(n), known=int(labels), decisive=int(wins),
                             policy_kl=divergence / n if n else None,
                             top1_agreement=agree / n if n else None,
                             prior_top1_probability=confidence / n if n else None,
                             mean_abs_value=magnitude / n if n else None,
                             value_mse=mse / labels if labels else None,
                             value_accuracy=correct / wins if wins else None, confident_errors=int(confident_errors))
    return result


@torch.no_grad()
def game_summary(chunk, groups):
    """Exact board colors plus side to move, ignoring chain IDs, ko and padding."""
    n = chunk.target.size(-1) - 1
    lengths = (chunk.state[:, :, -3] < 2).sum(0).tolist()
    actions = chunk.actions.T.tolist()
    colors = chunk.state[:, :, :n].sign().to(torch.int8).transpose(0, 1).contiguous().cpu().numpy()
    turns = chunk.state[:, :, -4].T.tolist()
    ended = chunk.terminal.tolist()
    unresolved = (~(chunk.terminal | chunk.certified)).tolist()
    margins = (chunk.ownership.sum(1) - chunk.komi).tolist()
    repeats, passes = [], []
    for i, length in enumerate(lengths):
        occurrences = Counter((turns[i][t], colors[i, t].tobytes()) for t in range(length))
        repeats.append(max(occurrences.values(), default=0) >= 3)
        passes.append(actions[i][:length].count(n))

    def summarize(rows):
        games = len(lengths[rows])
        plies = lengths[rows]
        prefixes = Counter(tuple(line[:8]) for line, size in zip(actions[rows], plies) if size >= 8)
        first = Counter(line[0] for line in actions[rows])
        scores = [score for score, ok in zip(margins[rows], ended[rows]) if ok]
        return dict(games=games, mean_plies=sum(plies) / games, median_plies=median(plies),
                    p90_plies=sorted(plies)[(9 * games - 1) // 10], passes=sum(passes[rows]),
                    pass_fraction=sum(passes[rows]) / sum(plies),
                    first_move_count=len(first), top_first_move_fraction=max(first.values()) / games,
                    eight_ply_games=sum(prefixes.values()), unique_eight_ply=len(prefixes),
                    top_eight_ply_games=max(prefixes.values(), default=0),
                    threefold_games=sum(repeats[rows]),
                    threefold_unresolved=sum(a and b for a, b in zip(repeats[rows], unresolved[rows])),
                    double_pass=len(scores),
                    mean_black_margin=sum(scores) / len(scores) if scores else None,
                    mean_abs_margin=sum(map(abs, scores)) / len(scores) if scores else None)

    return {name: summarize(rows) for name, rows in {"all": slice(None), **groups}.items() if lengths[rows]}
