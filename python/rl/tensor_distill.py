"""Distill R240 on the central induced subgraph of a side-five Transformer."""

import argparse
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
import time
from typing import NamedTuple
from zipfile import ZipFile

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .model import HoneycombTransformer, build_model, honeycomb_geometry
from .tensor_game import TensorGame
from .tensor_match import checkpoint_match
from .tensor_search import TensorSearch
from .tensor_train import decision_fn, sync
from .topology import BoardTopology


class MaskedStudent(HoneycombTransformer):
    """Side-five weights, side-three game interface. Compact before attention and pooling."""

    def __init__(self, cfg):
        super().__init__(cfg, liberty_planes=True)
        xy, slots, permutations = honeycomb_geometry(BoardTopology(3))
        ids = torch.cdist(xy.double(), self.xy.double()).argmin(1)
        torch.testing.assert_close(self.xy[ids], xy, atol=1e-6, rtol=0)
        # Map the small board into the large grid. Missing and masked neighbors
        # both read the same zero sentinel. Keep the native small action order.
        lookup = torch.full((self.vertex_count + 1,), len(ids), dtype=torch.long)
        lookup[ids] = torch.arange(len(ids))
        grid_slots = self.slots.view(-1, 4)[ids].flatten()
        if cfg.board_side != 5 or not torch.equal(lookup[grid_slots], slots):
            raise ValueError("Expected the exact side-three induced subgraph")
        self.register_buffer("active_ids", ids, persistent=False)
        self.register_buffer("active_slots", grid_slots, persistent=False)
        missing = lookup[grid_slots].view(-1, 4)[:, 1:] == len(ids)
        self.register_buffer("active_missing", missing.float(), persistent=False)
        self.register_buffer("active_symmetries", permutations, persistent=False)

    def _encode(self, x, global_features):
        grid = x.new_zeros(len(x), self.vertex_count + 1, x.size(1))
        grid.index_copy_(1, self.active_ids, x.transpose(1, 2))
        sites = grid.index_select(1, self.active_slots)
        xy = self.xy.index_select(0, self.active_ids)
        return self._encode_sites(sites, global_features, xy, self.active_missing)


class Examples(NamedTuple):
    planes: torch.Tensor
    globals: torch.Tensor
    legal: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    ownership: torch.Tensor

    def sample(self, ids, symmetries=None):
        x, g, legal, pi, v, own = (t.index_select(0, ids) for t in self)
        if symmetries is not None:
            # The teacher is equivariant under all twelve graph symmetries.
            perm = symmetries[torch.randint(len(symmetries), (len(ids),), device=ids.device)]
            points = perm[:, :-1]
            x = x.gather(2, points[:, None].expand_as(x))
            legal, pi = legal.gather(1, perm), pi.gather(1, perm)
            own = own.gather(1, points)
        return Examples(x.float(), g, legal, pi, v, own)


def load_tensor(z, name):
    return torch.load(BytesIO(z.read(name)), map_location="cpu", weights_only=True)


@torch.no_grad()
def make_examples(game, teacher, actions, komi, count):
    """Replay complete games, sample live pre-move states and label each once."""
    actions = actions.to(game.device)
    komi = komi.to(game.device)
    state = game.new(len(actions))
    history = state.new_empty(actions.size(1), *state.shape)
    invalid = torch.zeros((), dtype=torch.bool, device=game.device)
    for t, move in enumerate(actions.T):
        history[t].copy_(state)
        f = game.features(state)
        invalid |= ((state[:, -3] < 2) & ~f.legal.gather(1, move[:, None]).flatten()).any()
        state = game.step(state, move, f.liberties)
    if invalid:
        raise ValueError("Illegal action in teacher archive")
    live = (history[:, :, -3] < 2).flatten().nonzero().flatten()
    if not 0 < count <= len(live):
        raise ValueError(f"Requested {count} samples from {len(live)} live positions")
    chosen = live[torch.randperm(len(live), device=game.device)[:count]]
    parts = []
    for ids in chosen.split(4096):
        s = history.flatten(0, 1).index_select(0, ids)
        f = game.features(s, komi[ids % len(actions), None])
        out = teacher(f.planes, f.globals)
        pi = out.policy_logits.masked_fill(~f.legal, -torch.inf).softmax(1)
        parts.append(Examples(f.planes.bool(), f.globals, f.legal, pi, out.value, out.ownership))
    return Examples(*(torch.cat(t) for t in zip(*parts)))


def data(z, rows, game, teacher, count):
    moves = [load_tensor(z, f"actions_{r['iteration']}.pt") for r in rows]
    komi = [torch.full((len(a),), float(r["komi"])) for a, r in zip(moves, rows)]
    return make_examples(game, teacher, torch.cat(moves), torch.cat(komi), count)


def errors(out, batch):
    logp = out.policy_logits.float().masked_fill(~batch.legal, -1e9).log_softmax(1)
    kl = F.kl_div(logp, batch.policy, reduction="none").sum(1)
    value = (out.value.float() - batch.value).square()
    owner = (out.ownership.float() - batch.ownership).square().mean(1)
    return kl, value, owner, logp


@torch.no_grad()
def validate(student, dataset, batch_size):
    student.eval()
    rows = []
    for ids in torch.arange(len(dataset.value), device=dataset.value.device).split(batch_size):
        b = dataset.sample(ids)
        out = student(b.planes, b.globals)
        kl, v, own, logp = errors(out, b)
        picks = logp.argmax(1)
        # Pass first becomes legal at ply 9. Report the rate on sparse boards.
        early = b.legal[:, -1] & (b.planes[:, :2].sum((1, 2)) <= 12)
        rows.append(torch.stack((kl, v, own, picks == b.policy.argmax(1), early,
                                 early & (picks == 54), early & (b.policy.argmax(1) == 54)), 1))
    totals = torch.cat(rows)
    if not torch.isfinite(totals).all():
        raise FloatingPointError("Nonfinite validation metrics")
    kl, v, own, agreement, early, sp, tp = totals.mean(0).tolist()
    return dict(policy_kl=kl, value_mse=v, ownership_mse=own, top1_agreement=agreement,
                early_count=round(early * len(totals)), early_pass_student=sp / early if early else None,
                early_pass_teacher=tp / early if early else None, objective=kl + .5 * (v + own))


def train_epoch(student, examples, optimizer, batch_size, epoch, epochs, peak_lr):
    student.train()
    steps = math.ceil(len(examples.value) / batch_size)
    ids = torch.randperm(len(examples.value), device=examples.value.device)
    losses = []
    start = time.perf_counter()
    for i, indices in enumerate(ids.split(batch_size)):
        step = epoch * steps + i + 1
        fraction = step / (steps * epochs)
        lr = peak_lr * min(1., step / min(100, steps)) * (.55 + .45 * math.cos(math.pi * fraction))
        optimizer.param_groups[0]["lr"] = lr
        batch = examples.sample(indices, student.active_symmetries)
        kl, v, own, _ = errors(student(batch.planes, batch.globals), batch)
        loss = (kl + .5 * (v + own)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        optimizer.step()
        losses.append(loss.detach())
        if (i + 1) % 512 == 0:
            sync(batch.planes.device)
            elapsed = time.perf_counter() - start
            eta = elapsed * (steps * epochs - step) / (i + 1) / 60
            print(f"第 {epoch+1}/{epochs} 遍  {i+1}/{steps} 步  剩余更新约 {eta:.1f} 分钟", flush=True)
    return float(torch.stack(losses).mean())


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


@torch.no_grad()
def evaluate(game, student, teacher, games, sims, output, horizon=108):
    cuda = game.device.type == "cuda"
    engines = []
    for net in (student, teacher):
        net.eval()
        if cuda:
            net.half()
        engines.append(TensorSearch(game, net, sims, rescale_q=True, root_candidates=8,
                                    backend="triton" if cuda else "torch"))
    matches = {}
    for search in (False, True):
        label = "search" if search else "raw"
        start = time.perf_counter()
        decisions = [decision_fn(e, games // 2, cuda and search) for e in engines]
        report, actions = checkpoint_match(*engines, *decisions, games, horizon, search)
        report.update(audit_match(game, actions), simulations=sims if search else 0,
                      seconds=time.perf_counter() - start)
        torch.save(actions, output / f"match_{label}.pt")
        matches[label] = report
        save_json(output / "matches.json", matches)
        print(f"{label}  学生对 R240  胜 {report['wins']}  负 {report['losses']}  和 {report['draws']}  "
              f"未定 {report['unresolved']}  三次重复 {report['threefold_games']}  "
              f"12 手内结束 {report['ended_by_12']}  用时 {report['seconds']:.1f}s", flush=True)


def save_json(path, values):
    path.write_text(json.dumps(values, allow_nan=False, indent=2), encoding="utf8")


def run(args):
    if min(args.samples, args.validation, args.batch_size, args.epochs, args.games, args.lr) <= 0 or args.games % 2:
        raise ValueError("Expected positive parameters and an even number of games")
    if args.simulations < 16 or args.simulations % 16:
        raise ValueError("Search budget must be a positive multiple of 16")
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    gpu = torch.cuda.get_device_name(device) if cuda else None
    if cuda and not any(name in gpu for name in ("A100", "H100")):
        raise RuntimeError(f"Only A100/H100 enabled for this experiment, got {gpu}")
    torch.manual_seed(args.seed)
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise ValueError("Use a fresh output directory")
    start = time.perf_counter()
    cfg = ModelConfig(architecture="transformer", board_side=5, channels=256, residual_blocks=3,
                      global_feature_count=9, action_size=151, boundary_features=args.boundary_features)
    student = MaskedStudent(cfg).to(device)
    with ZipFile(args.archive) as z:
        info = json.loads(z.read("settings.json"))
        if (info["side"] != 3 or info["iterations"] != 240 or not info["liberty_planes"]
                or info["model"]["architecture"] != "honeycomb"):
            raise ValueError("Expected the R240 side-three honeycomb baseline")
        teacher = build_model(ModelConfig(**info["model"]), liberty_planes=True)
        teacher.load_state_dict(load_tensor(z, "model_240.pt"))
        teacher.to(device).eval().requires_grad_(False)
        meta = {r["iteration"]: r for r in map(json.loads, z.read("metrics.jsonl").splitlines())}
        train_rounds = list(range(121, 237))
        valid_rounds = list(range(237, 241))
        game = TensorGame(3, device, float(meta[240]["next_komi"]), liberty_planes=True)
        settings = dict(vars(args), archive=args.archive.name, output=output.name, model=vars(cfg),
                        liberty_planes=True, teacher=info["model"], teacher_round=240,
                        train_rounds=train_rounds, validation_rounds=valid_rounds, komi=game.komi,
                        gpu=gpu, torch_version=torch.__version__, cuda_version=torch.version.cuda,
                        update_steps=math.ceil(args.samples / args.batch_size) * args.epochs)
        save_json(output / "settings.json", settings)
        print(f"{gpu or 'CPU'}  边长 3 教师 → 边长 5 学生  有效点 54/150  显式边界 {args.boundary_features}  贴目 {game.komi}  "
              f"训练 {args.samples:,}  验证 {args.validation:,}  更新 {settings['update_steps']:,} 步", flush=True)
        train = data(z, [meta[r] for r in train_rounds], game, teacher, args.samples)
        valid = data(z, [meta[r] for r in valid_rounds], game, teacher, args.validation)
    sync(device)
    prep = time.perf_counter() - start
    print(f"棋谱回放与教师标注 {prep:.1f}s", flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    best, selected = math.inf, None
    for epoch in range(args.epochs + 1):
        begin = time.perf_counter()
        loss = None
        if epoch:
            loss = train_epoch(student, train, opt, args.batch_size, epoch - 1, args.epochs, args.lr)
            if not math.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
        elapsed = time.perf_counter() - begin
        metrics = validate(student, valid, args.batch_size)
        metrics.update(epoch=epoch, train_loss=loss, training_seconds=elapsed,
                       samples_per_second=args.samples / elapsed if epoch else None,
                       validation_seconds=time.perf_counter() - begin - elapsed)
        if cuda:
            metrics.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
        if epoch and metrics["objective"] < best:
            best, selected = metrics["objective"], epoch
            torch.save(student.state_dict(), output / "student.pt")
            save_json(output / "best.json", metrics)
        with (output / "metrics.jsonl").open("a", encoding="utf8") as log:
            print(json.dumps(metrics, allow_nan=False), file=log)
        print(f"第 {epoch}/{args.epochs} 遍  验证 KL {metrics['policy_kl']:.4f}  "
              f"首选一致 {metrics['top1_agreement']:.1%}  价值 MSE {metrics['value_mse']:.4f}  "
              f"归属 MSE {metrics['ownership_mse']:.4f}", flush=True)
        if epoch:
            print(f"更新 {elapsed:.1f}s  {metrics['samples_per_second']:,.0f} 样本/秒  "
                  f"剩余更新约 {elapsed*(args.epochs-epoch):.0f}s（不含评测）", flush=True)
        if selected is not None and epoch - selected >= 2:
            print("连续两遍验证损失未改善，使用最优权重评测。", flush=True)
            break
    del opt, train, valid
    weights = torch.load(output / "student.pt", map_location="cpu", weights_only=True)
    student.load_state_dict(weights)
    # Strict loading into the ordinary, unmasked network is the transfer contract.
    full = build_model(cfg, liberty_planes=True).eval()
    full.load_state_dict(weights)
    g5 = TensorGame(5, torch.device("cpu"), 5.5, liberty_planes=True)
    f5 = g5.features(g5.new(1))
    with torch.no_grad():
        logits, value = full.policy_value(f5.planes, f5.globals)
    if logits.shape != (1, 151) or not (torch.isfinite(logits).all() and torch.isfinite(value).all()):
        raise RuntimeError("Invalid side-five checkpoint")
    print(f"第 {selected} 遍验证损失最低，已验证边长 5 权重加载。开始边长 3 换色评测。", flush=True)
    evaluate(game, student, teacher, args.games, args.simulations, output)
    seconds = time.perf_counter() - start
    save_json(output / "timing.json", dict(preparation_seconds=prep, total_seconds=seconds,
                                          completed_epochs=epoch, best_epoch=selected))
    print(f"总用时 {seconds/60:.2f} 分钟", flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=240)
    parser.add_argument("--samples", type=int, default=2097152)
    parser.add_argument("--validation", type=int, default=65536)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--boundary-features", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(arguments())
