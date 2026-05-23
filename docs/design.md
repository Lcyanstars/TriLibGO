# Design Notes

## Why AlphaZero-lite on CPU

TriLibGo's RL pipeline targets CPU-only training, such as a laptop i5-12500H.
This constrains every design choice:

- **Model size**: channels <= 128, residual blocks <= 12. GPU-scale
  architectures with 256+ channels and 20+ blocks are out of scope for now.
- **MCTS simulations**: self-play at roughly 64-96 sims/move, evaluation at
  roughly 24-48 sims/move. This is too small for strong play, but enough to
  produce a training signal.
- **Board size**: `board_side=4` with 96 vertices is the primary target.
  `board_side=3` with 54 vertices is used for faster iteration.

The AlphaZero-lite approach, policy-value net + PUCT MCTS + self-play, was
chosen over MuZero or offline RL because it is the simplest architecture that
still produces a self-improving loop. The goal is research infrastructure first,
strong play later.

## Training Attempts

The numbered `stageN` names in configs, scripts, and artifact paths are historic
filenames. Conceptually, they are training attempts: the first, second, third,
and later tries at finding a stable RL recipe. They are not planned phases of a
mature curriculum.

| Attempt | Backbone | Key Change | Status |
| --- | --- | --- | --- |
| 1 | Conv1d over vertex index | Baseline: small MCTS, basic policy/value heads | Did not converge well |
| 2 | Graph residual | Multi-head policy/value/ownership/score/liberty, curriculum, komi auto-adjust | Improved but pass and life-death still broken |
| 3 | Graph residual, same as Attempt 2 | Training strategy overhaul: metric-driven curriculum stop, endgame confidence weighting | Marginal improvement |
| 4 | Conv2d residual | 2D convolution backbone, fixed terminal supervision weights, simpler value bonus | Current mainline |
| 5 | Conv2d, same as Attempt 4 | `board_side=3` experiments | Failed to show clear tactical behavior |
| 6 | Global-pool Conv2d residual | KataGo-lite global context, clean `board_side=3` baseline, no capture reward or capture curriculum | Planned |

Training attempts do not reuse checkpoints or replay buffers from previous
attempts. The project is still searching for a working recipe, so each attempt is
a clean restart to avoid carrying failed-model behavior or stale sample targets
into the next run.

See `docs/training-attempt-6-plan.md` for the current attempt 6 planning notes.

## Model Architecture Evolution

### Attempts 1-3: Graph Residual Network

The hex board is not a regular grid, so the natural representation is a graph
where vertices are nodes and adjacency edges come from board topology. Each graph
residual block does neighbor aggregation plus residual update:

```text
x' = ReLU(BN(W * x + x @ adjacency))
```

This preserves topology but has downsides:

- Message-passing depth is needed to propagate information across the board.
- Graph convolution is harder to optimize than 2D convolution.

### Attempts 4-5: 2D Conv Residual Network

The insight: side-4 boards can be reshaped to a 2D layout despite the hexagonal
topology. This allows standard Conv2d + residual blocks:

- Backbone: Conv2d + 6 residual 2D blocks, channels=96
- Normalization: GroupNorm instead of BatchNorm, so small-batch training and
  MCTS evaluation do not depend on unstable batch running statistics
- Policy head: 1x1 conv to board logits + independent global pass logit
- Value head: 1x1 conv to global average pool to MLP to tanh
- Ownership head: per-point Conv2d
- Score head: 1x1 conv to global average pool to MLP

The trade-off: this loses exact topology information but gains parameter
efficiency and better generalization across board positions.

### Attempt 6: Global-Pool Conv2d Residual Network

Attempt 6 keeps the Conv2d residual backbone, but adds global context inside the
residual stack. This is the project's KataGo-lite direction: local convolution
handles nearby shape and liberties, while global pooling gives each block a
cheap summary of the whole position.

The implementation is selected with:

```json
"model": {
  "architecture": "global_pool_resnet"
}
```

`python/rl/model.py` now supports two model architectures:

- `conv2d_resnet`: the previous GroupNorm Conv2d residual baseline.
- `global_pool_resnet`: the attempt 6 model. Each residual block applies the
  same local Conv2d residual update, then computes masked global mean and max
  feature summaries, concatenates them with the existing 8 whole-position
  features, and uses a small MLP to produce channel-wise scale and bias.

The global features are not a capture reward. They are rule-state inputs:

- current-player 1-liberty, 2-liberty, and 3+-liberty group counts;
- opponent 1-liberty, 2-liberty, and 3+-liberty group counts;
- side to play;
- consecutive pass count.

The liberty auxiliary head is also retained, but with a lighter default weight
for attempt 6. Its job is to teach the backbone to recognise liberties and
atari-like structure. It should support policy/value learning rather than
dominate the objective.

Pure Transformer and graph-network replacements are intentionally deferred.
Transformer-style attention may help later for long-distance structure, and
graph networks preserve exact topology, but attempt 6 first tests the simpler
and CPU-friendly path: Conv2d locality plus cheap global position context.

## Known Failure Modes

The root cause of many early training failures was the Flatten -> Linear
policy/value head used in Attempts 1-3. After the graph backbone learns spatial
patterns, such as "one liberty = danger", flattening destroys the spatial layout,
so the same life-death pattern at different board positions must be learned
independently. The ownership head, which keeps per-vertex processing, did not
suffer from this in the same way.

Other issues:

1. **Tanh value clipping + curriculum bonus**: gradients vanish when targets
   saturate at +/-1.
2. **Terminal weight down-scaling** on `max_moves` games: bad play creates less
   supervision, which can feed back into worse play.
3. **No entropy regularization** in early attempts: policy can collapse to
   deterministic moves, oscillating between extremes such as all-pass vs.
   all-capture.
4. **Simple dead-stone cleanup** such as one-liberty-means-dead is inaccurate in
   capturing races, producing noisy ownership/score targets.
5. **Graph normalization** used asymmetric degree normalization
   `1/(deg(v)+1)` instead of a symmetric form such as
   `1/sqrt(deg(v)*deg(u))`.

## Training Pipeline

```text
Game lifecycle
    -> Self-play with multi-process MCTS
    -> Replay buffer, ring buffer and sample-weighted
    -> Training objective, policy loss + value/ownership/score/liberty aux losses
    -> SGD update
    -> Periodic evaluation, promotion gate vs. incumbent best
    -> Checkpoint + ONNX export
```

Key mechanisms:

- **Game lifecycle**: `python/rl/game_lifecycle.py` owns the conversion from
  experiment rules to `GameState`, and owns finalising games after double-pass
  or max-move endings. Self-play and evaluation use the same interface, which
  gives future rule-based position evaluation a single place to connect.
- **Training objective**: batch tensor conversion, model output unpacking, and
  weighted loss computation live in `python/rl/objective.py`. The training loop
  samples replay data and applies the optimizer step without owning target
  schema details.
- **Model outputs**: Python callers use named `ModelOutputs` fields
  (`policy_logits`, `value`, `ownership`, `score`, `liberty_logits`) instead of
  relying on tuple order. `evaluate_model()` is the shared Python inference
  path for training, MCTS, and analysis; it passes global features when the
  model accepts them and still supports small legacy tuple-returning test
  models. ONNX export keeps the ordered tensor outputs expected by the C++
  analysis path.
- **Curriculum learning**: early iterations get capture bonuses and response
  weighting to bootstrap tactical understanding. Stops when metrics such as
  capture rate and eye-fill rate meet thresholds.
- **Endgame confidence weighting**: noisy terminal labels, such as max-move
  games, high dead-stone count, or extreme score margins, get reduced weight for
  value/ownership/score heads while policy weight stays full.
- **Auto komi adjustment**: if first-player win rate drifts outside the target
  range, komi is nudged to restore balance.

## Pass Handling

Pass is the hardest behavior problem. The approach evolved across training
attempts:

1. **Attempt 1**: no pass restriction, so models learn to pass immediately.
2. **Attempt 2**: `opening_no_pass_moves=12` plus `pass_prior_scale=0.15`;
   better, but still passes too early in midgame.
3. **Attempt 3+**: opening pass ban, soft pass prior penalty, and consecutive
   pass guard that only blocks reply-pass when the model is clearly behind. No
   hard midgame pass prohibition; the goal is to let the model learn when to
   pass rather than coding it by hand.

The current sweet spot: `pass_prior_scale` around 0.15-0.25 gives enough
suppression to prevent pathological passing without making pass a rare event.
