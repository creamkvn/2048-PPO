import argparse
import csv
from math import comb
from pathlib import Path

import numpy as np

# Load game data from a directory.
def load_games(directory):
    with (Path(directory) / "games.csv").open(newline="", encoding="utf-8") as file:
        rows = {int(row["seed"]): row for row in csv.DictReader(file)}
    seeds = sorted(rows)
    return (seeds, np.array([int(rows[seed]["score"]) for seed in seeds]),
            np.array([int(rows[seed]["max_tile"]) for seed in seeds]))

# Compares the result of two agents using Fisher's exact test.(a,n) from agent 1, (b, m) from agent 2
def fisher_p(a, b, n, m):
    total, denominator = a + b, comb(n + m, a + b)

    def probability(i):
        return comb(n, i) * comb(m, total - i) / denominator

    observed = probability(a)
    return min(1.0, sum(probability(i) for i in range(max(0, total - m), min(n, total) + 1)
                        if probability(i) <= observed * (1 + 1e-9)))

# Compares the result of two agents using a permutation test.
def permutation_p(x, y, rng, rounds=20_000):
    pool, observed = np.concatenate([x, y]), abs(x.mean() - y.mean())
    extreme = 0
    for _ in range(rounds):
        shuffled = rng.permutation(pool)
        extreme += abs(shuffled[:len(x)].mean() - shuffled[len(x):].mean()) >= observed
    return (extreme + 1) / (rounds + 1)  # Never exactly zero for a finite sample.

# Computes a bootstrap confidence interval for the difference of means between two samples.
def bootstrap_interval(x, y, rng, rounds=20_000):
    differences = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(rounds)]
    return np.percentile(differences, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", type=Path, help="Evaluation directory of the agent being tested")
    parser.add_argument("others", type=Path, nargs="+", help="Evaluation directories to compare with")
    parser.add_argument("--tile", type=int, default=2048)
    args = parser.parse_args()
    seeds, scores, tiles = load_games(args.agent)
    wins = int((tiles >= args.tile).sum())
    print(f"{args.agent.name}: mean {scores.mean():.0f}, reached {args.tile} in {wins}/{len(seeds)}")
    
    # Loops though other agents and compares the scores
    for other in args.others:
        other_seeds, other_scores, other_tiles = load_games(other)
        if other_seeds != seeds:
            parser.error(f"{other} does not use the same game seeds")
        rng = np.random.default_rng(0)
        low, high = bootstrap_interval(scores, other_scores, rng)
        other_wins = int((other_tiles >= args.tile).sum())
        print(f"vs {other.name}: mean {other_scores.mean():.0f}, difference {scores.mean() - other_scores.mean():+.0f} "
              f"(95% CI {low:+.0f} to {high:+.0f}), score p={permutation_p(scores, other_scores, rng):.4f}; "
              f"reached {args.tile} {other_wins}/{len(seeds)}, rate p={fisher_p(wins, other_wins, len(seeds), len(seeds)):.4f}")


if __name__ == "__main__":
    main()
