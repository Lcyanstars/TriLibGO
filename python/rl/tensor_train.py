"""Single-device graph-network self-play, batched tree search and learning."""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import time
from typing import NamedTuple

import torch
from torch import Tensor
import torch.nn.functional as F

from .config import ModelConfig, action_size_for_side
from .model import build_model
from .tensor_game import TensorGame
from .tensor_search import TensorSearch


class Chunk(NamedTuple):
    state: Tensor
    target: Tensor
    ownership: Tensor
    terminal: Tensor
    certified: Tensor
    actions: Tensor


def decision_fn(search, batch, capture):
    """Replay one static search graph with current weights and fresh noise."""
    if not capture:
        return search.decide
    env = search.game
    print("graph_stage=warmup", flush=True)
    state = env.new(batch)
    noise = torch.zeros(batch, env.n + 1, device=env.device)
    side = torch.cuda.Stream(device=env.device)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            search.decide(state, noise)
    torch.cuda.current_stream().wait_stream(side)
    sync(env.device)
    print("graph_stage=capture", flush=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        result = search.decide(state, noise)
    print("graph_stage=first_replay", flush=True)
    graph.replay()
    sync(env.device)
    print("graph_stage=ready", flush=True)

    def replay(x, gumbel):
        state.copy_(x)
        noise.copy_(gumbel)
        graph.replay()
        # The caller copies outputs before replaying again.
        return result

    return replay


@torch.no_grad()
def collect(game, decide, batch, horizon):
    state = game.new(batch)
    states = state.new_empty((horizon, *state.shape))
    targets = torch.empty(horizon, batch, game.n + 1, device=state.device)
    actions = state.new_empty(horizon, batch)
    for t in range(horizon):
        states[t].copy_(state)
        noise = -torch.empty_like(targets[t]).exponential_().log()
        d = decide(state, noise)
        actions[t].copy_(d.action)
        targets[t].copy_(d.target)
        state = d.next_state
    own = game.ownership(state)
    secure = game.secure_points(state)
    certified = ((secure == 1).sum(1) * 2 > game.n + game.komi) | (
        (secure == -1).sum(1) * 2 > game.n - game.komi)
    return Chunk(states, targets, own, state[:, -3] >= 2, certified, actions)


def loss(model, game, chunk, indices):
    s = chunk.state.flatten(0, 1)[indices]
    rows = indices % chunk.state.size(1)
    f = game.features(s)
    output = model(f.planes, f.globals)
    logits = output.policy_logits.masked_fill(~f.legal, -1e9)
    pi = chunk.target.flatten(0, 1)[indices]
    policy = -(pi * F.log_softmax(logits, dim=1)).sum(1)
    terminal = chunk.terminal[rows].float()
    known = (chunk.terminal[rows] | chunk.certified[rows]).float()
    owner = chunk.ownership[rows]
    margin = (owner.sum(1) - game.komi) * s[:, -4]
    value = (output.value - margin.sign()).square()
    ownership = (output.ownership - owner * s[:, -4, None]).square().mean(1)
    score = F.smooth_l1_loss(output.score / 12, margin / 12, reduction="none")
    liberty = F.cross_entropy(output.liberty_logits, f.classes, reduction="none").mean(1)
    # Divide by the full batch. A batch with few reliable results should
    # contribute less terminal supervision, not amplify the surviving labels.
    return (policy + known * value + terminal * (0.5 * ownership + 0.25 * score) + 0.3 * liberty).mean()


def learn(game, model, optimizer, replay, steps, batch_size):
    # Uniform over chunks, then uniform over actual moves in that chunk.
    samples = []
    for i, chunk in enumerate(reversed(replay)):
        count = len(range(i, steps, len(replay)))
        if count:
            weights = (chunk.state[:, :, -3] < 2).flatten().float()
            indices = torch.multinomial(weights, count * batch_size, replacement=True)
            samples.append((chunk, indices.view(count, batch_size)))
    losses = []
    for step in range(steps):
        chunk, ids = samples[step % len(samples)]
        objective = loss(model, game, chunk, ids[step // len(samples)])
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        losses.append(objective.detach())
    return torch.stack(losses).mean()


@torch.no_grad()
def arena(engine, decide, batch, horizon, search):
    """Identical four-ply openings for each color and opponent within a quartet."""
    game = engine.game
    dtype = str(next(engine.model.parameters()).dtype).removeprefix("torch.")
    if batch % 4:
        raise ValueError("Use a multiple of four games for paired evaluation")
    rng = torch.Generator(device=game.device).manual_seed(90001)
    group = torch.arange(batch, device=game.device)
    player = 1 - 2 * (group % 2)
    greedy = (group % 4) >= 2
    state = game.new(batch)
    zeros = torch.zeros(batch, game.n + 1, device=game.device)
    for t in range(horizon):
        f = game.features(state)
        random = torch.rand(batch // 4, game.n + 1, device=game.device, generator=rng).repeat_interleave(4, 0)
        if t < 4:
            action = random.masked_fill(~f.legal, -1).argmax(1)
        else:
            random[:, :-1] += game.captures(state, f.liberties) * greedy[:, None]
            opponent = random.masked_fill(~f.legal, -1).argmax(1)
            if search:
                predicted = decide(state, zeros).action
            else:
                logits, _ = engine.masked_policy_value(f)
                predicted = logits.argmax(1)
            action = torch.where(state[:, -4] == player, predicted, opponent)
        state = game.step(state, action, f.liberties)
    margin = (game.ownership(state).sum(1) - game.komi) * player
    finished = state[:, -3] >= 2
    safe = game.secure_points(state)
    known = finished | ((safe == 1).sum(1)*2 > game.n + game.komi) | (
        (safe == -1).sum(1)*2 > game.n - game.komi)
    return [dict(opponent=name, search=search, inference_dtype=dtype,
                 games=batch//2, board_wins=int(((margin > 0) & mask).sum()),
                 decisive_wins=int(((margin > 0) & known & mask).sum()),
                 unresolved=int((~known & mask).sum()), double_pass=int((finished & mask).sum()))
            for name, mask in (("random", ~greedy), ("greedy", greedy))]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def live_positions(history):
    """Sample playable states from a time-major trajectory, ignoring post-pass padding."""
    length = (history[:, :, -3] < 2).sum(0)
    rows = torch.arange(history.size(1), device=history.device)
    return {"opening": history[(length - 1).clamp_max(6), rows],
            "middle": history[length // 2, rows],
            "last": history[length - 1, rows]}


@torch.no_grad()
def verify_decisions(reference, decide, state, noise, half):
    game = reference.game
    expected = reference.decide(state, noise)
    actual = decide(state, noise)
    features = game.features(state)
    active = state[:, -3] < 2
    if not torch.isfinite(actual.target).all() or not features.legal[active, actual.action[active]].all():
        raise RuntimeError("Invalid policy or action during search validation")
    torch.testing.assert_close(actual.target.sum(1), active.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual.next_state, game.step(state, actual.action, features.liberties))
    if not half:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    tv = (actual.target - expected.target).abs().sum(1)[active] / 2
    if not tv.numel():
        return dict(active=0, terminal=len(state), different=0, action_agreement=None,
                    mean_policy_tv=None, p95_policy_tv=None, max_policy_tv=None)
    return dict(active=int(active.sum()), terminal=int((~active).sum()),
                different=int((actual.action[active] != expected.action[active]).sum()),
                action_agreement=float((actual.action[active] == expected.action[active]).float().mean()),
                mean_policy_tv=float(tv.mean()), p95_policy_tv=float(tv.quantile(.95)),
                max_policy_tv=float(tv.max()))


@torch.no_grad()
def verify_search(search, model, decide, batch, simulations, half):
    """Check the actual replay against eager FP32 on live, passing and finished rows."""
    game = search.game
    reference = TensorSearch(game, model, simulations, backend="reference")
    rng = torch.Generator(device=game.device).manual_seed(1907)
    group = torch.arange(batch, device=game.device) % 4
    state = game.new(batch)
    for t in range(min(32, game.n // 2)):
        f = game.features(state)
        scores = torch.rand(batch, game.n + 1, device=game.device, generator=rng)
        scores[:, -1].fill_(-1)
        action = scores.masked_fill(~f.legal, -2).argmax(1)
        if t >= game.opening:
            passing = (group == 0) | ((group == 1) & (t == min(32, game.n // 2) - 1))
            action = action.masked_fill(passing, game.n)
        state = game.step(state, action, f.liberties)
    if search.kernels is not None:
        actual = search.kernels.terminal_scores(state, search.score_adj)
        torch.testing.assert_close(actual, game.ownership(state).sum(1) * (state[:, -3] >= 2))
    noise = -torch.empty(batch, game.n + 1, device=game.device).exponential_(generator=rng).log()
    return verify_decisions(reference, decide, state, noise, half)


def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime or pass --device cpu")
    if min(args.games, args.steps, args.batch_size, args.window, args.iterations) < 1:
        raise ValueError("Training counts must be positive")
    torch.manual_seed(args.seed)
    game = TensorGame(args.side, device, args.komi)
    horizon = args.horizon or 2 * game.n
    if horizon < 2:
        raise ValueError("Expected at least two plies")
    cfg = ModelConfig(architecture="honeycomb", board_side=args.side, channels=64, residual_blocks=4,
                      action_size=action_size_for_side(args.side))
    model = build_model(cfg).to(device).eval()
    optimizer = None if args.throughput else torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    if args.fp16_search is None:
        args.fp16_search = device.type == "cuda" and args.search_backend != "reference"
    if args.fp16_search and args.search_backend == "reference":
        raise ValueError("The reference backend is the FP32 control")
    inference = deepcopy(model).half().requires_grad_(False) if args.fp16_search else model
    search = TensorSearch(game, inference, args.simulations, backend=args.search_backend)
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "settings.json").open("x", encoding="utf-8") as file:
        json.dump(vars(args), file, default=str, indent=2)
    replay = deque(maxlen=args.window)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        budget = free + torch.cuda.memory_reserved(device)
        print(f"gpu={torch.cuda.get_device_name(device)} torch={torch.__version__} "
              f"cuda={torch.version.cuda} free_mib={free/2**20:.0f}", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    decide = decision_fn(search, args.games, device.type == "cuda" and not args.eager)
    sync(device)
    print(f"device={device} games={args.games} vertices={game.n} setup={time.perf_counter()-start:.2f}s", flush=True)
    if args.verify_search:
        verification = verify_search(search, model, decide, args.games, args.simulations, args.fp16_search)
        print(f"validation={verification}", flush=True)
        (directory / "validation.json").write_text(json.dumps(verification), encoding="utf-8")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
    for iteration in range(1, args.iterations + 1):
        model.eval()
        start = time.perf_counter()
        chunk = collect(game, decide, args.games, horizon)
        sync(device)
        seconds = time.perf_counter() - start
        train_seconds, objective = 0., None
        if optimizer is not None:
            replay.append(chunk)
            model.train()
            start = time.perf_counter()
            loss_value = learn(game, model, optimizer, replay, args.steps, args.batch_size)
            if args.fp16_search:
                # Update in place: CUDA graph replays reference the same weight addresses.
                inference.load_state_dict(model.state_dict())
            sync(device)
            train_seconds = time.perf_counter() - start
            objective = float(loss_value)
        moves = int((chunk.state[:, :, -3] < 2).sum())
        metrics = dict(iteration=iteration, moves=moves, positions_per_second=moves/seconds,
                       selfplay_seconds=seconds, training_seconds=train_seconds, loss=objective,
                       scheduled_positions_per_second=horizon*args.games/seconds,
                       active_fraction=moves/(horizon*args.games),
                       double_pass=int(chunk.terminal.sum()),
                       certified_caps=int((~chunk.terminal & chunk.certified).sum()),
                       unresolved_caps=int((~chunk.terminal & ~chunk.certified).sum()),
                       peak_allocated_mb=0)
        if device.type == "cuda":
            # Size a full replay window plus the incoming chunk, even in a short probe.
            chunk_bytes = sum(t.numel() * t.element_size() for t in chunk)
            full_window = chunk_bytes * (args.window + 1) * (2 * game.n) / horizon
            metrics.update(peak_allocated_mb=torch.cuda.max_memory_allocated(device)/2**20,
                           peak_reserved_mb=torch.cuda.max_memory_reserved(device)/2**20,
                           budget_mb=budget/2**20, total_mb=total/2**20,
                           full_window_mb=full_window/2**20)
        print(json.dumps(metrics), flush=True)
        with (directory / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")
        if not args.throughput:
            torch.save(chunk.actions.T.cpu(), directory / f"actions_{iteration}.pt")
            if iteration == args.iterations or iteration % 5 == 0:
                torch.save(model.state_dict(), directory / f"model_{iteration}.pt")
    if args.throughput and args.verify_search:
        reference = TensorSearch(game, model, args.simulations, backend="reference")
        phases = {}
        for phase, state in live_positions(chunk.state).items():
            noise = torch.empty(args.games, game.n + 1, device=device)
            phases[phase] = {
                "selfplay": verify_decisions(reference, decide, state, -noise.exponential_().log(), args.fp16_search),
                "evaluation": verify_decisions(reference, decide, state, noise.zero_(), args.fp16_search),
            }
        verification["phases"] = phases
        (directory / "validation.json").write_text(json.dumps(verification), encoding="utf-8")
    if args.evaluate:
        model.eval()
        results = []
        for search_enabled in (False, True):
            results.extend(arena(search, decide, args.games, horizon, search_enabled))
        print(json.dumps(results), flush=True)
        (directory / "arena.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--side", type=int, default=3)
    parser.add_argument("--komi", type=float, default=2.5)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--simulations", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluate", action="store_true", help="Paired raw and search games after training")
    parser.add_argument("--eager", action="store_true", help="Skip CUDA graph capture.")
    parser.add_argument("--search-backend", choices=("reference", "torch", "triton"), default="torch")
    parser.add_argument("--fp16-search", action=argparse.BooleanOptionalAction,
                        help="FP16 self-play and evaluation, default on CUDA except the FP32 reference.")
    parser.add_argument("--verify-search", action="store_true", help="Compare with eager FP32 before timing.")
    parser.add_argument("--throughput", action="store_true", help="Freeze weights and time only self-play.")
    return parser.parse_args()


if __name__ == "__main__":
    run(arguments())
