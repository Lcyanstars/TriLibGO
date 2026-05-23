# Keep the model input contract split between board features and global features

TriLibGo's policy-value model receives board-shaped features separately from whole-position features. We keep this split because some signals describe the whole position rather than a value at each vertex, and broadcasting them onto every vertex makes the training data harder to reason about. The cost is that training, export, and app analysis must all preserve the same two-input contract; checkpoints from a different input contract should be treated as incompatible.
