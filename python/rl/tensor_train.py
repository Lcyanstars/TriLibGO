"""Single-device graph-network self-play, batched tree search and learning."""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
from io import BytesIO
import json
import math
from pathlib import Path
import time
from typing import NamedTuple
from zipfile import ZipFile

import torch
from torch import Tensor
import torch.nn.functional as F

from .config import ModelConfig, action_size_for_side
from .model import build_model
from .tensor_game import TensorGame
from .tensor_match import audit_match, by_seat, checkpoint_match, color_results, seat_action
from .tensor_reuse import InferenceBatches, ReuseSearch
from .tensor_search import TensorSearch
from .tensor_metrics import LearnerStats, fresh_predictions, game_summary


class Chunk(NamedTuple):
    state: Tensor
    target: Tensor
    ownership: Tensor
    terminal: Tensor
    certified: Tensor
    actions: Tensor
    komi: Tensor
    trainable: Tensor
    weights: Tensor | None = None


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


class OpeningPlan(NamedTuple):
    random_fraction: float = 0.5
    random_plies: int = 2
    explore_plies: int = 4


def opening_plan(iteration, curriculum_rounds):
    """Absolute round numbers keep the opening mix stable across restarts."""
    if not curriculum_rounds:
        return OpeningPlan()
    if 3 * iteration <= curriculum_rounds:
        return OpeningPlan(0.5, 4, 8)
    if 3 * iteration <= 2 * curriculum_rounds:
        return OpeningPlan(0.25, 2, 6)
    return OpeningPlan(0.125, 2, 4)


def opening_groups(batch, mixed, plan=OpeningPlan()):
    """Contiguous rows keep graph replay and archived game order stable."""
    if not mixed:
        return {"normal": slice(0, batch)}
    if batch % 4:
        raise ValueError("Mixed openings require a multiple of four games")
    random_start = batch - max(1, int(batch * plan.random_fraction))
    explore_start = random_start - batch // 4
    return {"normal": slice(0, explore_start), "explore": slice(explore_start, random_start),
            "random": slice(random_start, batch)}


@torch.no_grad()
def collect(game, decide, batch, horizon, mixed_openings=False, plan=OpeningPlan(), surprise_fraction=0.):
    groups = opening_groups(batch, mixed_openings, plan)
    state = game.new(batch)
    states = state.new_empty((horizon, *state.shape))
    targets = torch.empty(horizon, batch, game.n + 1, device=state.device)
    actions = state.new_empty(horizon, batch)
    surprise = targets.new_empty(horizon, batch) if surprise_fraction else None
    for t in range(horizon):
        states[t].copy_(state)
        noise = -torch.empty_like(targets[t]).exponential_().log()
        if mixed_openings and t < plan.explore_plies:
            noise[groups["explore"]].mul_(2)
        d = decide(state, noise)
        actions[t].copy_(d.action)
        targets[t].copy_(d.target)
        if surprise is not None:
            surprise[t] = (d.target * (d.target.clamp_min(1e-20).log() - d.log_prior)).sum(1)
        state = d.next_state
        if mixed_openings and t < plan.random_plies:
            # The graph always runs a full batch. Its output buffers are reused,
            # so advance forced rows from the saved pre-move positions.
            rows = groups["random"]
            before = states[t, rows]
            f = game.features(before)
            # The argmax of iid Gumbels over legal placements is uniform.
            forced = noise[rows, :-1].masked_fill(~f.legal[:, :-1], -torch.inf).argmax(1)
            actions[t, rows].copy_(forced)
            targets[t, rows].zero_()
            state = torch.cat((state[:rows.start], game.step(before, forced, f.liberties)))
    own = game.ownership(state)
    trainable = states[:, :, -3] < 2
    if mixed_openings:
        trainable[:plan.random_plies, groups["random"]] = False
    return Chunk(states, targets, own, state[:, -3] >= 2, game.certified(state), actions,
                 game.device_komi.clone(), trainable,
                 replay_weights(surprise, trainable, surprise_fraction) if surprise is not None else None)


def transform_samples(f, pi, owner, permutation):
    """Transform encoded planes and spatial labels together. The last action is pass."""
    points = permutation[:, :-1]
    planes = f.planes.gather(2, points[:, None].expand_as(f.planes))
    f = f._replace(planes=planes, legal=f.legal.gather(1, permutation),
                   classes=f.classes.gather(1, points), liberties=f.liberties.gather(1, points))
    return f, pi.gather(1, permutation), owner.gather(1, points)


def loss(model, game, chunk, indices, stats=None, value_objective="mse"):
    s = chunk.state.flatten(0, 1)[indices]
    rows = indices % chunk.state.size(1)
    f = game.features(s, chunk.komi)
    pi = chunk.target.flatten(0, 1)[indices]
    owner = chunk.ownership[rows]
    if model.training and hasattr(model, "symmetries"):
        choice = torch.randint(len(model.symmetries), (len(s),), device=s.device)
        f, pi, owner = transform_samples(f, pi, owner, model.symmetries[choice])
    output = model(f.planes, f.globals)
    logits = output.policy_logits.masked_fill(~f.legal, -1e9)
    policy = -(pi * F.log_softmax(logits, dim=1)).sum(1)
    terminal = chunk.terminal[rows].float()
    known = (chunk.terminal[rows] | chunk.certified[rows]).float()
    margin = (owner.sum(1) - chunk.komi) * s[:, -4]
    value = (output.value - margin.sign()).square()
    value_loss = value
    if value_objective == "bce":
        value_loss = F.binary_cross_entropy_with_logits(2 * output.value_logit, (margin.sign() + 1) / 2,
                                                         reduction="none")
    ownership = (output.ownership - owner * s[:, -4, None]).square().mean(1)
    score = F.smooth_l1_loss(output.score / 12, margin / 12, reduction="none")
    liberty = 0. if output.liberty_logits is None else F.cross_entropy(
        output.liberty_logits, f.classes, reduction="none").mean(1)
    if stats is not None:
        stats.record(policy, pi, known, value, terminal, ownership, score, output.score.detach() - margin, value_loss)
    # Divide by the full batch. A batch with few reliable results should
    # contribute less terminal supervision, not amplify the surviving labels.
    return (policy + known * value_loss + terminal * (0.5 * ownership + 0.25 * score) + 0.3 * liberty).mean()


def replay_steps(steps, rounds, window):
    """Keep updates per available chunk roughly constant, including after a restart."""
    return max(1, round(steps * rounds / window))


def learn(game, model, optimizer, replay, steps, batch_size, stats=None, value_objective="mse"):
    # Exclude forced openings from all heads, including value and ownership.
    samples = []
    for i, chunk in enumerate(reversed(replay)):
        count = len(range(i, steps, len(replay)))
        if count:
            weights = chunk.trainable.flatten().float() if chunk.weights is None else chunk.weights.flatten()
            indices = torch.multinomial(weights, count * batch_size, replacement=True)
            samples.append((chunk, indices.view(count, batch_size)))
    losses = []
    for step in range(steps):
        chunk, ids = samples[step % len(samples)]
        objective = loss(model, game, chunk, ids[step // len(samples)], stats, value_objective)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if stats is not None:
            stats.norms.append(norm.detach())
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
    zeros = torch.zeros(batch // 2, game.n + 1, device=game.device)
    for t in range(horizon):
        f = game.features(state)
        random = torch.rand(batch // 4, game.n + 1, device=game.device, generator=rng).repeat_interleave(4, 0)
        if t < 4:
            action = random.masked_fill(~f.legal, -1).argmax(1)
        else:
            random[:, :-1] += game.captures(state, f.liberties) * greedy[:, None]
            action = random.masked_fill(~f.legal, -1).argmax(1)
            action[t % 2::2] = seat_action(engine, decide, state, f, zeros, t % 2, search)
        state = game.step(state, action, f.liberties)
    margin = (game.ownership(state).sum(1) - game.komi) * player
    finished = state[:, -3] >= 2
    known = finished | game.certified(state)
    return [dict(opponent=name, search=search, inference_dtype=dtype, komi=game.komi,
                 **by_seat(margin[mask], known[mask], player[mask]),
                 colors=color_results((margin * player)[mask], known[mask]),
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
    reference = TensorSearch(game, model, simulations, backend="reference", rescale_q=search.rescale_q,
                             root_candidates=search.root_candidates)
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


def adjust_komi(komi, records, vertices):
    """Only change komi on a clear imbalance in a sufficiently resolved window."""
    count = sum(r["known"] for r in records)
    if count < max(128, sum(r["games"] for r in records) / 2):
        return komi
    black_score = sum(r["black_wins"] + .5 * r["draws"] for r in records) / count
    step = 1 if black_score > .55 else -1 if black_score < .45 else 0
    return komi + step if abs(komi + step) < vertices else komi


def stable_komi(komi, record, vertices, history=None):
    """Consume one normal-opening round. Keep only evidence at the current komi."""
    history = history or {}
    if history.get("komi") != komi:
        history = {}
    window = history.get("pending", []) + [record]
    previous = history.get("previous", 0)
    reverse = history.get("last_step", 0)
    state = dict(komi=komi, pending=window, previous=previous, last_step=reverse)
    if len(window) < 10:
        return komi, state
    count = sum(r["known"] for r in window)
    enough = count >= max(256, .8 * sum(r["games"] for r in window))
    rate = sum(r["black_wins"] + .5 * r["draws"] for r in window) / max(count, 1)
    direction = (1 if rate > .55 else -1 if rate < .45 else 0) if enough else 0
    threshold = .10 if direction and direction == -reverse else .075
    # Compare on the original scale to avoid rounding surprises at the boundary.
    clear = rate > .5 + threshold or rate < .5 - threshold
    step = direction if clear or previous == direction else 0
    if abs(komi + step) >= vertices:
        step = 0
    return komi + step, dict(komi=komi + step, pending=[], previous=0 if step else direction,
                             last_step=step, reviewed=dict(known=count, black_rate=rate if count else None,
                                                          sufficient=enough, threshold=threshold, step=step))


def replay_weights(surprise, valid, fraction):
    """Preserve each game's mass and limit final weights to 4x uniform."""
    mask = valid.float()
    count = mask.sum(0)
    raw = surprise.clamp_min(0.).masked_fill(~valid, 0.)
    capped = raw.minimum(4 * raw.sum(0) / count.clamp_min(1))
    total = capped.sum(0)
    scaled = capped * (count / total.clamp_min(1e-6))
    weights = mask.lerp(torch.where(total > 1e-6, scaled, mask), fraction)
    # Normalizing sparse KL can undo the raw cap. Distribute excess within
    # each game in proportion to the space left below the final cap.
    bounded = weights.clamp_max(4.)
    excess = (weights - bounded).sum(0)
    room = 4 * mask - bounded
    return bounded + room * (excess / room.sum(0).clamp_min(1))


def baseline_lr(iteration, iterations, peak=6e-4):
    warmup = min(5, max(1, iterations // 10))
    if iteration <= warmup:
        return peak * iteration / warmup
    progress = (iteration - warmup) / (iterations - warmup)
    return 6e-5 + (peak - 6e-5) * .5 * (1 + math.cos(math.pi * progress))


def load_baseline(archive, model, optimizer):
    """Start a new replay window from the last completed round of a baseline ZIP."""
    with ZipFile(archive) as z:
        settings = json.loads(z.read("settings.json"))
        last = json.loads(z.read("metrics.jsonl").splitlines()[-1])
        iteration = last["iteration"]
        if not settings.get("baseline") or iteration != settings["iterations"] or iteration < 1:
            raise ValueError("Expected a completed tensor baseline")
        if settings.get("model", {}).get("architecture", "honeycomb") != model.architecture:
            raise ValueError("Checkpoint architecture does not match the network")
        if (settings["side"] != model.board_side or settings["blocks"] != len(model.blocks)
                or settings.get("model", {}).get("channels", model.stem.out_features) != model.stem.out_features):
            raise ValueError("Checkpoint side, width or block count does not match the network")
        weights = torch.load(BytesIO(z.read(f"model_{iteration}.pt")), map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        name = f"optimizer_{iteration}.pt"
        restored = optimizer is not None and name in z.namelist()
        if restored:
            optimizer.load_state_dict(torch.load(BytesIO(z.read(name)), map_location="cpu", weights_only=True))
        return iteration, float(last["next_komi"]), restored


@torch.no_grad()
def opening_probe(game, model):
    """Compare the same random eight-ply positions at a fixed komi across rounds."""
    rng = torch.Generator(device=game.device).manual_seed(514)
    state = game.new(256)
    komi = torch.tensor(5.5, device=game.device)
    for t in range(8):
        f = game.features(state, komi)
        if t == 0:
            _, empty = model.policy_value(f.planes[:1], f.globals[:1])
        move = torch.rand(f.legal.shape, device=game.device, generator=rng).masked_fill(~f.legal, -1).argmax(1)
        state = game.step(state, move, f.liberties)
    f = game.features(state, komi)
    logits, value = model.policy_value(f.planes, f.globals)
    pi = logits.float().masked_fill(~f.legal, -torch.inf).softmax(1)
    return dict(komi=5.5, games=len(state), empty_value=float(empty[0]),
                mean_value=float(value.mean()), top1_pass=int((pi.argmax(1) == game.n).sum()),
                mean_pass_probability=float(pi[:, -1].mean()))


def transfer_settings(args):
    """Read architecture before constructing either the learner or the inference copy."""
    if args.distill_from and args.continue_from:
        raise ValueError("Choose either student initialization or baseline continuation")
    if not (args.distill_from or args.continue_from):
        return False, None
    with ZipFile(args.distill_from or args.continue_from) as z:
        settings = json.loads(z.read("settings.json"))
        boundary = settings.get("model", {}).get("boundary_features", False)
        if args.continue_from:
            return boundary, settings.get("distillation")
        if not (args.baseline and args.side == 5 and args.architecture == "transformer"
                and settings.get("liberty_planes") and settings.get("teacher_round")
                and settings["model"]["board_side"] == 5 and "student.pt" in z.namelist()):
            raise ValueError("Expected a side-five Transformer student ZIP and --baseline --side 5")
        best = json.loads(z.read("best.json"))
        return boundary, dict(teacher_round=settings["teacher_round"], epoch=best["epoch"],
                              policy_kl=best["policy_kl"], top1_agreement=best["top1_agreement"])


def initialize_student(path, cfg, model):
    with ZipFile(path) as z:
        saved = ModelConfig(**json.loads(z.read("settings.json"))["model"])
        if saved != cfg:
            raise ValueError("Student configuration must match the requested side-five model")
        model.load_state_dict(torch.load(BytesIO(z.read("student.pt")), map_location="cpu", weights_only=True))


def save_progress(path, directory, model, optimizer, metrics):
    """Publish a compact, completed prefix without serializing the GPU replay pool."""
    iteration = metrics["iteration"]
    settings = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    settings["iterations"] = iteration
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        with ZipFile(path) as existing:
            saved = json.loads(existing.read("settings.json"))["iterations"]
        if saved >= iteration:
            raise ValueError(f"Refusing to replace R{saved} with R{iteration} at {path}")
    temp = path.with_suffix(".tmp")
    with ZipFile(temp, "w") as archive:
        archive.writestr("settings.json", json.dumps(settings))
        archive.write(directory / "metrics.jsonl", "metrics.jsonl")
        match_round = settings.get("match_round")
        if match_round and match_round < iteration:
            archive.write(directory / f"model_{match_round}.pt", f"model_{match_round}.pt")
        for key, obj in (("model", model), ("optimizer", optimizer)):
            buffer = BytesIO()
            torch.save(obj.state_dict(), buffer)
            archive.writestr(f"{key}_{iteration}.pt", buffer.getvalue())
    temp.replace(path)


def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime or pass --device cpu")
    if args.evaluate_only:
        if not (args.baseline and args.continue_from and args.match_round and args.evaluate):
            raise ValueError("--evaluate-only requires --baseline, --continue-from and --match-round")
        args.iterations = 0
    if min(args.games, args.steps, args.batch_size, args.window) < 1 or (
            not args.evaluate_only and args.iterations < 1):
        raise ValueError("Training counts must be positive")
    if args.checkpoint and (not args.baseline or args.throughput):
        raise ValueError("Rolling checkpoints require baseline training")
    if args.reuse != "off" and args.search_backend == "reference":
        raise ValueError("--reuse requires the torch or triton search backend")
    if min(args.channels, args.blocks) < 1 or args.curriculum_rounds < 0:
        raise ValueError("Invalid model size or curriculum length")
    torch.manual_seed(args.seed)
    game = TensorGame(args.side, device, args.komi, liberty_planes=args.baseline)
    horizon = args.horizon or 2 * game.n
    if horizon < 2:
        raise ValueError("Expected at least two plies")
    if args.baseline and ((args.iterations < 2 and not args.continue_from)
                          or args.games % 4 or horizon <= 4 or args.throughput):
        raise ValueError("Baseline requires training, >=2 rounds, games divisible by four and >=5 plies")
    if not args.baseline and (args.auto_komi or args.continue_from or args.mixed_openings):
        raise ValueError("Auto komi, continuation and mixed openings require --baseline")
    if not 0 <= args.surprise_fraction <= 1 or (args.value_objective == "bce" and
            (not args.baseline or args.architecture != "transformer")):
        raise ValueError("BCE requires a Transformer baseline and surprise fraction must be in [0,1]")
    boundary, distillation = transfer_settings(args)
    if args.control_r20 and not distillation:
        raise ValueError("--control-r20 requires a distilled student run")
    cfg = ModelConfig(architecture=args.architecture, board_side=args.side, channels=args.channels,
                      boundary_features=boundary,
                      residual_blocks=args.blocks,
                      global_feature_count=9 if args.baseline else 8,
                      action_size=action_size_for_side(args.side))
    model = build_model(cfg, liberty_planes=args.baseline).to(device).eval()
    if args.distill_from:
        initialize_student(args.distill_from, cfg, model)
        print(f"student={distillation} vertices={game.n} boundary_features={boundary} komi={game.komi}", flush=True)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"architecture={args.architecture} parameters={parameters:,}", flush=True)
    optimizer = None
    if not (args.throughput or args.evaluate_only):
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    offset, restored = 0, False
    if args.continue_from:
        offset, komi, restored = load_baseline(args.continue_from, model, optimizer)
        if args.evaluate_only:
            # The controller may have changed next_komi immediately after the last games.
            with ZipFile(args.continue_from) as archive:
                saved_metrics = archive.read("metrics.jsonl")
                komi = json.loads(saved_metrics.splitlines()[-1])["komi"]
        game.set_komi(komi)
        if args.curriculum_rounds:
            torch.manual_seed(args.seed + offset)
        print(f"start_round={offset} komi={komi} optimizer_restored={restored} replay_size=0", flush=True)
    end_round = offset + args.iterations
    start_komi = game.komi
    peak_lr = 1.5e-4 if distillation or (offset and not args.curriculum_rounds) else 6e-4
    groups = opening_groups(args.games, args.mixed_openings, opening_plan(offset + 1, args.curriculum_rounds))
    if args.fp16_search is None:
        args.fp16_search = device.type == "cuda" and args.search_backend != "reference"
    if args.fp16_search and args.search_backend == "reference":
        raise ValueError("The reference backend is the FP32 control")
    inference = deepcopy(model).half().requires_grad_(False) if args.fp16_search else model
    if args.fusion != "off":
        if device.type != "cuda" or not args.fp16_search or args.architecture != "transformer":
            raise ValueError("--fusion requires a CUDA FP16 Transformer")
        from .tensor_fusion import configure
        configure(inference, args.fusion)
    search = TensorSearch(game, inference, args.simulations, backend=args.search_backend, rescale_q=args.baseline,
                          root_candidates=args.root_candidates)
    anchor_round = offset or min(120 if args.curriculum_rounds else 10, max(1, args.iterations // 2))
    if args.distill_from:
        anchor_round = 0
    if args.match_round is not None:
        if args.match_from or not args.baseline or not 0 < args.match_round < end_round:
            raise ValueError("Specify a positive --match-round before the end without --match-from")
        anchor_round = args.match_round
        if anchor_round < offset:
            with ZipFile(args.continue_from) as archive:
                anchor_bytes = archive.read(f"model_{anchor_round}.pt")
    # A restart may advance the learner without changing the intended benchmark.
    if args.match_from:
        if not offset or not args.baseline or not args.evaluate:
            raise ValueError("--match-from requires continuation with baseline evaluation")
        with ZipFile(args.match_from) as archive:
            reference = json.loads(archive.read("settings.json"))
            anchor_round = reference["iterations"]
            if not 0 < anchor_round < offset or ModelConfig(**reference["model"]) != cfg:
                raise ValueError("Expected an earlier matching model for evaluation")
            anchor_bytes = archive.read(f"model_{anchor_round}.pt")
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "settings.json").open("x", encoding="utf-8") as file:
        json.dump(dict(vars(args), model=vars(cfg), liberty_planes=game.liberty_planes,
                       distillation=distillation, metrics_version=2, torch_version=torch.__version__, cuda_version=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                       parameters=parameters, symmetry_count=len(model.symmetries) if hasattr(model, "symmetries") else 1,
                       opening_games={k: s.stop - s.start for k, s in groups.items()},
                       iterations=end_round, start_round=offset, komi=start_komi,
                       optimizer_restored=restored, peak_lr=peak_lr if args.baseline else None,
                       anchor_round=anchor_round if args.baseline else None), file, default=str, indent=2)
    if offset or args.distill_from:
        torch.save(model.state_dict(), directory / f"model_{offset}.pt")
    if args.match_from or (args.match_round and anchor_round < offset):
        (directory / f"model_{anchor_round}.pt").write_bytes(anchor_bytes)
    if args.evaluate_only:
        (directory / "metrics.jsonl").write_bytes(saved_metrics)
        print(f"Evaluating R{end_round} vs R{anchor_round} at komi {game.komi}", flush=True)
        evaluate_checkpoint(args, search, directory, horizon, end_round, anchor_round, boundary, distillation)
        return
    replay = deque(maxlen=args.window)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        budget = free + torch.cuda.memory_reserved(device)
        print(f"gpu={torch.cuda.get_device_name(device)} torch={torch.__version__} "
              f"cuda={torch.version.cuda} free_mib={free/2**20:.0f}", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    capture = device.type == "cuda" and not args.eager
    if args.reuse == "off":
        decide = decision_fn(search, args.games, capture)
    else:
        # Compaction changes the inference batch size, so only capture the network.
        decide = ReuseSearch(search, args.reuse, InferenceBatches(search, capture=capture))
        print(f"fusion={args.fusion} reuse={args.reuse} capture_buckets={capture}", flush=True)
        decide.batches.warmup(search, args.games)
        print(f"inference_buckets={sorted(decide.batches.graphs)}", flush=True)
    sync(device)
    print(f"device={device} games={args.games} vertices={game.n} setup={time.perf_counter()-start:.2f}s", flush=True)
    if args.verify_search:
        verification = verify_search(search, model, decide, args.games, args.simulations, args.fp16_search)
        print(f"validation={verification}", flush=True)
        (directory / "validation.json").write_text(json.dumps(verification), encoding="utf-8")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
    if distillation:
        initial = opening_probe(game, model)
        print(f"opening_before={initial}", flush=True)
        (directory / "opening_before.json").write_text(json.dumps(initial), encoding="utf-8")
    komi_window = []
    komi_history = None
    if args.stable_komi and args.continue_from:
        with ZipFile(args.continue_from) as archive:
            komi_history = json.loads(archive.read("metrics.jsonl").splitlines()[-1]).get("komi_history")
    for step in range(1, args.iterations + 1):
        iteration = offset + step
        model.eval()
        if args.reuse != "off":
            # Discard validation/previous rollout predictions, retain in-place graph buffers.
            decide.reset()
        if device.type == "cuda" and args.baseline:
            torch.cuda.reset_peak_memory_stats(device)
        round_start = start = time.perf_counter()
        plan = opening_plan(iteration, args.curriculum_rounds)
        groups = opening_groups(args.games, args.mixed_openings, plan)
        chunk = collect(game, decide, args.games, horizon, args.mixed_openings, plan, args.surprise_fraction)
        sync(device)
        seconds = time.perf_counter() - start
        if args.baseline:
            if device.type == "cuda":
                search_peak = torch.cuda.max_memory_allocated(device) / 2**20
                reserved = torch.cuda.max_memory_reserved(device) / 2**20
                torch.cuda.reset_peak_memory_stats(device)
            fresh = fresh_predictions(search, chunk)
            sync(device)
            if device.type == "cuda":
                diagnostics_peak = torch.cuda.max_memory_allocated(device) / 2**20
                reserved = max(reserved, torch.cuda.max_memory_reserved(device) / 2**20)
                torch.cuda.reset_peak_memory_stats(device)
        train_seconds, objective = 0., None
        if optimizer is not None:
            replay.append(chunk)
            model.train()
            if args.baseline:
                if args.curriculum_rounds:
                    lr = baseline_lr(min(iteration, args.curriculum_rounds), args.curriculum_rounds, peak_lr)
                else:
                    lr = baseline_lr(step, args.iterations, peak_lr)
                optimizer.param_groups[0]["lr"] = lr
            start = time.perf_counter()
            stats = LearnerStats() if args.baseline else None
            updates = replay_steps(args.steps, len(replay), args.window) if args.replay_warmup else args.steps
            loss_value = learn(game, model, optimizer, replay, updates, args.batch_size, stats, args.value_objective)
            if args.fp16_search:
                # Update in place: CUDA graph replays reference the same weight addresses.
                inference.load_state_dict(model.state_dict())
            sync(device)
            train_seconds = time.perf_counter() - start
            objective = float(loss_value)
        if args.baseline and device.type == "cuda":
            update_peak = torch.cuda.max_memory_allocated(device) / 2**20
        moves = int((chunk.state[:, :, -3] < 2).sum())
        margin = chunk.ownership.sum(1) - chunk.komi
        known = chunk.terminal | chunk.certified
        colors = color_results(margin, known)
        opening_colors = {"normal": colors}
        if args.mixed_openings:
            opening_colors = {k: color_results(margin[s], known[s]) for k, s in groups.items()}
        next_komi = game.komi
        if args.auto_komi and iteration > 10 and args.stable_komi:
            next_komi, komi_history = stable_komi(game.komi, opening_colors["normal"], game.n, komi_history)
        elif args.auto_komi and iteration > 10:
            komi_window.append(opening_colors["normal"])
            # Small batches can need more than five rounds for 128 normal games.
            enough = not args.curriculum_rounds or sum(row["games"] for row in komi_window) >= 128
            if len(komi_window) >= 5 and enough and (iteration < end_round or args.curriculum_rounds):
                next_komi = adjust_komi(game.komi, komi_window, game.n)
                komi_window.clear()
        if objective is not None and not math.isfinite(objective):
            raise FloatingPointError(f"Nonfinite loss in round {iteration}")
        metrics = dict(iteration=iteration, moves=moves, positions_per_second=moves/seconds,
                       komi=game.komi, next_komi=next_komi, colors=colors,
                       selfplay_seconds=seconds, training_seconds=train_seconds, loss=objective,
                       scheduled_positions_per_second=horizon*args.games/seconds,
                       active_fraction=moves/(horizon*args.games),
                       double_pass=int(chunk.terminal.sum()),
                       certified_caps=int((~chunk.terminal & chunk.certified).sum()),
                       unresolved_caps=int((~chunk.terminal & ~chunk.certified).sum()),
                       peak_allocated_mb=0)
        if args.stable_komi:
            metrics["komi_history"] = komi_history
        if distillation:
            model.eval()
            metrics["opening_after"] = opening_probe(game, model)
        if args.reuse != "off":
            counts = decide.counts()
            scheduled = counts["scheduled"]
            metrics["reuse"] = dict(counts, hit_fraction=counts["hits"] / scheduled,
                                    terminal_fraction=counts["terminal"] / scheduled,
                                    padding_fraction=counts["padding"] / scheduled,
                                    saved_fraction=1 - counts["executed"] / scheduled)
        if args.baseline:
            training_moves = int(chunk.trainable.sum())
            available = chunk.trainable & known
            entropy = -(chunk.target * chunk.target.clamp_min(1e-20).log()).sum()
            learning = stats.summary(updates * args.batch_size)
            if not math.isfinite(learning["grad_norm_max"]):
                raise FloatingPointError(f"Nonfinite gradient norm in round {iteration}")
            metrics["loss_minus_entropy"] = objective - learning["target_entropy"]
            if chunk.weights is not None:
                progress = chunk.trainable.cumsum(0) / chunk.trainable.sum(0).clamp_min(1)
                mid = (progress > 1/3) & (progress <= 2/3)
                metrics["middle_sampling_fraction"] = float((chunk.weights * mid).sum()) / training_moves
                metrics["sampling_weight_max"] = float(chunk.weights.max())
                metrics["sampling_ess"] = float(chunk.weights.sum().square() / chunk.weights.square().sum())
            metrics.update(lr=optimizer.param_groups[0]["lr"], training_moves=training_moves,
                           policy_kl=learning["policy_kl"], value_mse=learning["value_mse"],
                           learner=learning, fresh=fresh, games_summary=game_summary(chunk, groups),
                           replay_rounds=len(replay), update_steps=updates, forced_moves=moves - training_moves,
                           training_samples_per_second=learning["samples"] / train_seconds,
                           opening_games={k: s.stop - s.start for k, s in groups.items()},
                           random_plies=plan.random_plies if args.mixed_openings else 0,
                           explore_plies=plan.explore_plies if args.mixed_openings else 0,
                           opening_colors=opening_colors, value_coverage=float(available.sum()) / training_moves,
                           target_entropy=float(entropy) / training_moves)
        if device.type == "cuda":
            # Size a full replay window plus the incoming chunk, even in a short probe.
            chunk_bytes = sum(t.numel() * t.element_size() for t in chunk if t is not None)
            full_window = chunk_bytes * (args.window + 1) * (2 * game.n) / horizon
            metrics.update(peak_allocated_mb=torch.cuda.max_memory_allocated(device)/2**20,
                           peak_reserved_mb=torch.cuda.max_memory_reserved(device)/2**20,
                           budget_mb=budget/2**20, total_mb=total/2**20,
                           full_window_mb=full_window/2**20)
            if args.baseline:
                metrics.update(search_peak_mb=search_peak, update_peak_mb=update_peak,
                               peak_allocated_mb=max(search_peak, diagnostics_peak, metrics["peak_allocated_mb"]),
                               peak_reserved_mb=max(reserved, metrics["peak_reserved_mb"]))
        if args.baseline:
            metrics["round_seconds"] = time.perf_counter() - round_start
            metrics["overhead_seconds"] = metrics["round_seconds"] - seconds - train_seconds
        print(json.dumps(metrics), flush=True)
        with (directory / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")
        if next_komi != game.komi:
            game.set_komi(next_komi)
        if not args.throughput:
            torch.save(chunk.actions.T.cpu(), directory / f"actions_{iteration}.pt")
            if iteration == end_round or iteration % 5 == 0 or (args.baseline and iteration == anchor_round):
                torch.save(model.state_dict(), directory / f"model_{iteration}.pt")
        if args.checkpoint and (iteration % 10 == 0 or iteration == end_round):
            save_progress(args.checkpoint, directory, model, optimizer, metrics)
    if args.baseline:
        torch.save(optimizer.state_dict(), directory / f"optimizer_{end_round}.pt")
    if args.throughput and args.verify_search:
        reference = TensorSearch(game, model, args.simulations, backend="reference", rescale_q=search.rescale_q,
                                 root_candidates=search.root_candidates)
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
        replay.clear()
        if args.curriculum_rounds:
            game.set_komi(metrics["komi"])
        elif not offset:
            game.set_komi(start_komi)
        model.eval()
        del decide  # Release the full training graph before capturing evaluation graphs.
        evaluate_checkpoint(args, search, directory, horizon, end_round, anchor_round, boundary, distillation)


def evaluate_checkpoint(args, search, directory, horizon, end_round, anchor_round, boundary, distillation):
    """Run the same arena and paired matches after training or from an intact checkpoint."""
    game, inference = search.game, search.model
    device = game.device
    decide = decision_fn(search, args.games // 2, device.type == "cuda" and not args.eager)
    results = []
    for search_enabled in (False, True):
        results.extend(arena(search, decide, args.games, horizon, search_enabled))
    print(json.dumps(results), flush=True)
    (directory / "arena.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.baseline:
        opponent = deepcopy(inference).eval()
        anchor = TensorSearch(game, opponent, args.simulations, backend=args.search_backend, rescale_q=True,
                              root_candidates=args.root_candidates)
        # Reuse the opponent graph and refresh weights (including RoPE buffers) in place.
        anchor_decide = decision_fn(anchor, args.games // 2, device.type == "cuda" and not args.eager)
        opponents = [("", anchor_round, directory / f"model_{anchor_round}.pt")]
        if args.control_r20:
            opponents.append(("_cold", 20, args.control_r20))
            if args.distill_from:
                opponents.append(("_initial_cold", 20, args.control_r20))
        for suffix, opponent_round, path in opponents:
            candidate_round = end_round
            if suffix == "_initial_cold":
                # Last match only. Learner and optimizer have already been saved.
                candidate_round = 0
                inference.load_state_dict(torch.load(directory / "model_0.pt", map_location="cpu",
                                                     weights_only=True))
            weights = torch.load(path, map_location="cpu", weights_only=True)
            if suffix and boundary and "boundary_embedding" not in weights:
                # The original R20 had no explicit boundary input.
                weights["boundary_embedding"] = torch.zeros_like(opponent.boundary_embedding)
            opponent.load_state_dict(weights)
            matches = {}
            for label in ("raw", "search"):
                report, actions = checkpoint_match(search, anchor, decide, anchor_decide, args.games,
                                                   horizon, label == "search", seed=args.match_seed)
                if distillation:
                    report.update(audit_match(game, actions),
                                  opponent="cold_r20" if suffix else (
                                      "fixed_anchor" if args.match_from or args.match_round else "segment_start"))
                report.update(anchor_round=opponent_round, candidate_round=candidate_round,
                              simulations=args.simulations if label == "search" else 0)
                matches[label] = report
                torch.save(actions, directory / f"match{suffix}_{label}.pt")
                print(f"{label} vs round {opponent_round}{suffix}: {report}", flush=True)
            (directory / f"matches{suffix}.json").write_text(json.dumps(matches, indent=2), encoding="utf-8")


def side5_steps(games, batch_size):
    """Keep sampled positions per game stable when comparing learner batches."""
    return max(1, round(games * 150 / 108 * 256 / batch_size))


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--baseline", action="store_true", help="Train and evaluate the tensor self-play baseline.")
    parser.add_argument("--architecture", choices=("honeycomb", "transformer"),
                        help="Side-5 baseline defaults to Transformer, other modes to the original GNN.")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--root-candidates", type=int, choices=(8, 16), default=8)
    parser.add_argument("--curriculum-rounds", type=int, default=0,
                        help="Absolute length of the three-stage opening and learning rate schedule")
    parser.add_argument("--checkpoint", type=Path, help="Refresh a resumable ZIP every 10 rounds")
    parser.add_argument("--distill-from", type=Path, help="Start side-five round 1 from a student result ZIP")
    parser.add_argument("--match-from", type=Path, help="Keep an earlier baseline ZIP as opponent after a restart")
    parser.add_argument("--match-round", type=int, help="Retain an in-run opponent across rolling checkpoints")
    parser.add_argument("--match-seed", type=int, default=73019, help="Paired opening seed, independent of self-play")
    parser.add_argument("--control-r20", type=Path, help="Additional equal-budget comparison with cold-start R20 weights")
    parser.add_argument("--continue-from", type=Path,
                        help="Load a baseline ZIP and its komi. --iterations specifies additional rounds.")
    parser.add_argument("--side", type=int, default=3)
    parser.add_argument("--komi", type=float, default=2.5)
    parser.add_argument("--value-objective", choices=("bce", "mse"), default="mse")
    parser.add_argument("--surprise-fraction", type=float, default=0.)
    parser.add_argument("--stable-komi", action="store_true", help="Use slow history-aware auto komi")
    parser.add_argument("--auto-komi", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--mixed-openings", action=argparse.BooleanOptionalAction, default=False,
                        help="Mix normal, double-noise and uniform openings")
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--simulations", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--replay-warmup", action="store_true",
                        help="Scale --steps by the fraction of the replay window filled, including on resume")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluate-only", action="store_true", help="Replay evaluation without training or saving progress")
    parser.add_argument("--evaluate", action="store_true", help="Paired raw and search games after training")
    parser.add_argument("--eager", action="store_true", help="Skip CUDA graph capture.")
    parser.add_argument("--fusion", choices=("off", "rope", "gate", "combined", "all"), default="off",
                        help="Experimental FP16 Transformer inference kernels. all adds residual RMSNorm.")
    parser.add_argument("--search-backend", choices=("reference", "torch", "triton"), default="torch")
    parser.add_argument("--reuse", choices=("off", "split", "cache", "compact", "both"), default="off",
                        help="Self-play only. Cache predictions, compact terminal rows, or do both.")
    parser.add_argument("--fp16-search", action=argparse.BooleanOptionalAction,
                        help="FP16 self-play and evaluation, default on CUDA except the FP32 reference.")
    parser.add_argument("--verify-search", action="store_true", help="Compare with eager FP32 before timing.")
    parser.add_argument("--throughput", action="store_true", help="Freeze weights and time only self-play.")
    options = parser.parse_known_args(argv)[0]
    if options.baseline:
        parser.set_defaults(blocks=6, simulations=64, iterations=120, window=16, evaluate=True,
                            auto_komi=True, mixed_openings=True)
        if options.side == 5:
            parser.set_defaults(channels=96, blocks=10, simulations=128, root_candidates=16,
                                iterations=360, curriculum_rounds=360, games=128, komi=5.5)
            preset = parser.parse_known_args(argv)[0]
            if preset.batch_size > 0:
                parser.set_defaults(steps=side5_steps(preset.games, preset.batch_size))
    architecture = options.architecture or ("transformer" if options.baseline and options.side == 5 else "honeycomb")
    parser.set_defaults(architecture=architecture)
    if architecture == "transformer":
        parser.set_defaults(channels=384, blocks=5)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(arguments())
