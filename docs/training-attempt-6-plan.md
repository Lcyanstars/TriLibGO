# Training Attempt 6 Plan

Training attempt 6 focuses on a cleaner baseline rather than adding capture reward, capture-specific loss, or the previous capture curriculum. The main goal is to replace the current model baseline, start from a fresh model and fresh replay data, then judge whether observable play improves on the small board.

## Goals

- Build a new clean model baseline for `board_side=3`.
- Train from scratch without reusing checkpoints or replay from earlier attempts.
- Keep the learning objective close to AlphaZero-style self-play: policy target from search visits, value target from final result, plus existing broad auxiliary targets when useful.
- Evaluate success primarily through observable play in replay: non-random moves, visible capture intent, sensible pass timing, and improving position judgment.
- Treat loss curves as supporting evidence, not the success criterion.

## Non-goals

- Do not add capture reward for this attempt.
- Do not add capture/being-captured auxiliary losses.
- Do not revive the previous capture curriculum as part of the baseline.
- Do not start with MuZero-style learned dynamics.
- Do not make rule-based position evaluation a required dependency for the first model training run.

## Model Direction

The first model change is to make the Conv2d policy-value network more stable for CPU self-play and small inference batches. The current baseline has already moved from BatchNorm to GroupNorm, which makes MCTS evaluation less dependent on unstable batch running statistics.

Next model work should stay focused on the core policy-value network:

- Keep the split input contract: board-shaped features plus whole-position features.
- Keep policy, value, ownership, score, and liberty outputs unless a later experiment shows a clear reason to simplify.
- Prefer small, stable architecture changes over adding new prediction tasks.
- Treat checkpoints from the BatchNorm model as incompatible with the new model.
- Keep `board_side=3` as the first proving ground before returning to larger boards.

## Training Flow

1. Create a fresh training attempt 6 config and artifact directory.
2. Disable capture curriculum.
3. Use the new GroupNorm model implementation.
4. Start with conservative CPU settings so training can complete enough iterations to inspect replay behavior.
5. Save replays and reports for human review.
6. Compare against attempt 5 by observable play first, then by supporting metrics such as policy entropy, pass timing, game length, first-player win rate, and score prediction error.

## Rule-Based Position Evaluation Idea

Early Go programs used many hand-written expert rules. The useful framing for TriLibGo is that both machine learning and hard-coded systems combine search with a value function. The value function is position evaluation: a judgment of who is ahead before the game has fully ended.

For TriLibGo, a rule-based position evaluator should be planned as a separate line of work:

- Use graph algorithms over chains, liberties, empty regions, borders, and reachability.
- Estimate territory and dead stones without requiring every vertex to be filled.
- Keep time complexity low enough to run during evaluation or search experiments.
- Produce explainable position estimates that can be inspected when neural value looks wrong.

Potential uses:

- **Evaluation baseline**: compare the neural model and MCTS against a deterministic rule-based evaluator.
- **Distillation warm start**: generate position-evaluation labels from the rule-based evaluator and use them to initialise value, ownership, or score prediction before self-play.
- **Endgame scoring improvement**: replace the current rough terminal handling with a position evaluator that can score after passes without requiring the board to be filled.

Risks:

- If the rule-based evaluator is wrong, distillation can teach the model wrong position judgment.
- If it is used directly as the training objective, the learned model may imitate the evaluator instead of discovering stronger play.
- If it is too slow, it will reduce self-play throughput and hide whether the model baseline itself is improving.

## Suggested Sequence

1. Run attempt 6A with only the new clean model baseline.
2. Review replay behavior and reports.
3. Design the rule-based position evaluator as a separate component with tests on fixed positions.
4. Use the rule-based evaluator first as an evaluation baseline.
5. Only after it is trustworthy, consider distillation warm start for a later attempt.
6. If the evaluator improves endgame scoring reliability, integrate it into terminal scoring separately from model training.

## Success Signals

- Replays show purposeful tactical behavior on `board_side=3`.
- The model avoids purely random-looking placement after enough iterations.
- Pass behavior happens late enough to look plausible.
- Score and ownership estimates become less erratic.
- The new model baseline is easier to reason about than attempt 5 because no capture reward, capture curriculum, or capture-specific loss is mixed into the result.
