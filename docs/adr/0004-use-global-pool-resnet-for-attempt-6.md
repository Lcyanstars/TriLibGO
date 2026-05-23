# Use global-pool ResNet for training attempt 6

Training attempt 6 uses `model.architecture="global_pool_resnet"` for the clean
`board_side=3` baseline.

The model remains a Conv2d residual policy-value network, but each residual
block also receives whole-position context. After the local Conv2d update, the
block computes masked global mean and max summaries, concatenates them with the
8 rule-state global features, and uses a small MLP to produce channel-wise scale
and bias.

This keeps the model CPU-friendly and ONNX-friendly while giving the network a
direct path for global position judgment. It follows the KataGo-style lesson
that Go-like self-play benefits from global context, ownership, score, and
liberty supervision without turning the training target into a capture reward.

The 8 global liberty features and the per-point liberty auxiliary head are
retained. They describe the current position and teach liberty recognition; they
are not capture reward, capture curriculum, or a capture-specific success
criterion. Attempt 6 lowers `liberty_loss_weight` to `0.05` so this signal helps
the backbone without dominating policy/value learning.

Pure Transformer and graph-network replacements are deferred until this cleaner
baseline has been tested. They may be useful later, but they add more moving
parts than needed for the first post-attempt-5 recovery experiment.
