# Use batch-independent normalization in the RL model

Training attempt 6 focuses on the clean AlphaZero-style model baseline, so the Conv2d policy-value network uses GroupNorm rather than BatchNorm. Self-play search and CPU training often evaluate very small batches, and BatchNorm running statistics can drift away from those inference conditions; the cost is that checkpoints from the BatchNorm model should be treated as incompatible with this model implementation.
