import argparse
import csv
from scipy import stats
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
    return float(stats.fisher_exact([[a, n - a], [b, m - b]]).pvalue)

# Compares the result of two agents using a permutation test.
def permutation_p(x, y, rng, rounds=20_000):
    result = stats.permutation_test((x, y), lambda a, b, axis: np.mean(a - b, axis=axis),
                                    permutation_type="samples", vectorized=True,
                                    n_resamples=rounds, batch=256, rng=rng)
    return float(result.pvalue)

# Formats a p-value for display.
def format_p(p):
    return "p<0.0001" if p < 0.0001 else f"p={p:.4f}"

# Computes a bootstrap confidence interval for the difference of means between two samples.
def bootstrap_interval(x, y, rng, rounds=20_000):
    result = stats.bootstrap((x, y), lambda a, b, axis: np.mean(a - b, axis=axis),
                             paired=True, vectorized=True, method="percentile",
                             n_resamples=rounds, batch=256, rng=rng)
    return np.array([result.confidence_interval.low, result.confidence_interval.high])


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
              f"(95% CI {low:+.0f} to {high:+.0f}), score {format_p(permutation_p(scores, other_scores, rng))}; "
              f"reached {args.tile} {other_wins}/{len(seeds)}, rate {format_p(fisher_p(wins, other_wins, len(seeds), len(seeds)))}")


if __name__ == "__main__":
    main()
