"""Decompose the side-five tensor baseline loss from a training ZIP or metrics.jsonl."""

import argparse
import csv
import json
import math
from pathlib import Path
from zipfile import ZipFile


def decompose(row):
    """Recreate tensor_train.loss on the actual replay samples, with its original masks."""
    stats = row["learner"]
    count = stats["samples"]
    known = stats["known_samples"] / count
    ended = stats["terminal_samples"] / count
    entropy = stats["target_entropy"]
    kl = stats["policy_ce"] - entropy
    value = known * stats.get("value_loss", stats["value_mse"]) if known else 0.
    ownership = .5 * ended * stats["ownership_mse"] if ended else 0.
    score = .25 * ended * stats["score_loss"] if ended else 0.
    residual = kl + value + ownership + score
    if not math.isclose(row["loss"], entropy + residual, abs_tol=1e-5, rel_tol=1e-5):
        raise ValueError(f"Unexpected objective at round {row['iteration']}, check masks and loss weights")
    return dict(iteration=row["iteration"], komi=row["komi"], loss=row["loss"],
                target_entropy=entropy, policy_kl=kl, weighted_value=value,
                weighted_ownership=ownership, weighted_score=score, loss_minus_entropy=residual,
                known_fraction=known, double_pass_fraction=ended, grad_norm_mean=stats["grad_norm_mean"],
                grad_norm_max=stats["grad_norm_max"], grad_clip_fraction=stats["grad_clip_fraction"])


def read_rows(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            raw = z.read("metrics.jsonl")
    else:
        raw = path.read_bytes()
    return [decompose(json.loads(line)) for line in raw.splitlines() if line.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = read_rows(args.source)
    if not rows:
        parser.error("No completed training rounds")
    print("Round    Loss  Entropy     KL   Value   Owner   Score   Loss-H  Grad norm")
    for r in rows:
        print(f"{r['iteration']:5d}  {r['loss']:6.3f}  {r['target_entropy']:7.3f}  {r['policy_kl']:5.3f}"
              f"  {r['weighted_value']:6.3f}  {r['weighted_ownership']:6.3f}  {r['weighted_score']:6.3f}"
              f"  {r['loss_minus_entropy']:7.3f}  {r['grad_norm_mean']:9.3f}")
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("w", newline="", encoding="utf8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
