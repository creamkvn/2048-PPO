"""Plot saved learning curves and per-game evaluation results."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Plots the learning curves of multiple runs, grouped by configuration.
def plot_learning(runs, output):
    groups = {}
    
    # Group the runs by their configuration.
    for run in runs:
        config = json.loads((run / "config.json").read_text())
        label = (f"{config['reward_mode']} / {'mask' if config['mask_actions'] else 'penalty'}"
                 f" / entropy={config['entropy_coefficient']:g}")
        metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        series = {row["steps"]: row["validation"]["mean_score"] for row in metrics if "validation" in row}
        if series:
            groups.setdefault(label, []).append(series)
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Plot the mean and standard deviation of the validation scores for each group.
    for label, series in groups.items():
        steps = sorted(set.intersection(*(set(item) for item in series)))
        if not steps:
            continue
        
        # Array that hold all the scores and use that to caculat ehte mean and standard deviation
        scores = np.array([[item[step] for step in steps] for item in series])
        mean, std = scores.mean(0), scores.std(0)
        ax.plot(steps, mean, marker="o", label=f"{label} (n={len(series)})")
        
        # Fill the area between mean - std and mean + std to show the standard deviation.
        if len(series) > 1:
            ax.fill_between(steps, mean - std, mean + std, alpha=0.2)
    ax.set(xlabel="Environment interactions", ylabel="Mean validation score", title="Learning curves (bands: seed standard deviation)")
    if groups:
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "learning.png", dpi=160)
    plt.close(fig)

# Plots the evaluation results of multiple agents, including score distributions and maximum tile frequencies.
def plot_evaluations(paths, output):
    rows = {}
    
    # Load the game data from each evaluation directory.
    for path in paths:
        
        # Load the game data from the "games.csv" file in the evaluation directory.
        with (path / "games.csv").open(newline="", encoding="utf-8") as file:
            rows[path.name] = list(csv.DictReader(file))
            
    # Error handling
    if not rows:
        return
    
    names = list(rows)
    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(names)), 5))
    axes[0].boxplot([[int(row["score"]) for row in rows[name]] for name in names], tick_labels=names, showfliers=False)
    axes[0].set(ylabel="Game score", title="Score distributions")
    tiles = sorted({int(row["max_tile"]) for games in rows.values() for row in games})
    bottom = np.zeros(len(names))
    
    # Plot the maximum tile frequencies for each agent as stacked bars.
    for tile in tiles:
        rates = np.array([np.mean([int(row["max_tile"]) == tile for row in rows[name]]) for name in names])
        axes[1].bar(names, rates, bottom=bottom, label=str(tile))
        bottom += rates
    axes[1].set(ylabel="Fraction of games", title="Maximum tile frequencies")
    axes[1].legend(title="Tile", fontsize="small")
    
    # Rotate the x-axis labels for better readability.
    for ax in axes:
        ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(output / "evaluation.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, default=[])
    parser.add_argument("--evaluations", nargs="+", type=Path, default=[])
    parser.add_argument("--study", type=Path, help="Find all runs and test results in a study directory")
    parser.add_argument("--output", type=Path, default=Path("plots"))
    args = parser.parse_args()
    if args.study:
        args.runs.extend(sorted(path.parent for path in args.study.glob("*/metrics.jsonl")))
        args.evaluations.extend(sorted(path.parent for path in args.study.glob("test/*/games.csv")))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.runs:
        plot_learning(args.runs, args.output)
    plot_evaluations(args.evaluations, args.output)


if __name__ == "__main__":
    main()
