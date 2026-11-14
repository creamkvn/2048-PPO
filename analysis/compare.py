import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# Selects the best checkpoint
def selected_update(metrics, selection):
    validations = [row for row in metrics if "validation" in row]
    if selection == "score":
        return max(validations, key=lambda row: row["validation"]["mean_score"])
    return max(validations, key=lambda row: (row["validation"]["reach_rates"]["2048"],
                                            row["validation"]["mean_score"]))

# Compare completed runs
def comparison(runs, baselines):
    rows = []

    # Iterate through all runs and collect their metrics
    for path in sorted(runs.glob("*/config.json")):
        run = path.parent
        config = json.loads(path.read_text())
        metrics_path = run / "metrics.jsonl"

        if not metrics_path.exists():
            continue
        metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()]
        if not metrics or metrics[-1]["steps"] != config["total_steps"]:
            continue

        # Collect both checkpoint selection methods
        for selection in ("score", "reach_2048"):
            chosen = selected_update(metrics, selection)
            summary = chosen["validation"]
            rows.append({
                "condition": run.name.rsplit("_seed", 1)[0], "training_seed": config["seed"],
                "selection": selection, "training_steps": config["total_steps"],
                "checkpoint_steps": chosen["steps"], "games": summary["games"],
                "mean_score": summary["mean_score"], "median_score": summary["median_score"],
                "reach_512": summary["reach_rates"]["512"], "reach_1024": summary["reach_rates"]["1024"],
                "reach_2048": summary["reach_rates"]["2048"],
                "checkpoint": str(run / ("best_score.pt" if selection == "score" else "best_2048.pt")),
                "games_csv": str(run / f"validation_{chosen['steps']}" / "games.csv"),
            })

    # Collect the saved baseline results
    for name in ("random", "greedy", "heuristic", "pilot"):
        path = baselines / name / "summary.json"
        if path.exists():
            summary = json.loads(path.read_text())
            rows.append({
                "condition": name, "training_seed": 0 if name == "pilot" else None,
                "selection": "reference", "training_steps": 262144 if name == "pilot" else 0,
                "checkpoint_steps": None, "games": summary["games"],
                "mean_score": summary["mean_score"], "median_score": summary["median_score"],
                "reach_512": summary["reach_rates"]["512"], "reach_1024": summary["reach_rates"]["1024"],
                "reach_2048": summary["reach_rates"]["2048"],
                "checkpoint": "runs/pilot/best.pt" if name == "pilot" else None,
                "games_csv": str(path.parent / "games.csv"),
            })
    return rows


# Groups the runs and calculates the mean results
def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["condition"], row["selection"])].append(row)
    result = []
    for (condition, selection), group in groups.items():
        scores = [row["mean_score"] for row in group]
        result.append({
            "condition": condition, "selection": selection, "runs": len(group),
            "mean_score": float(np.mean(scores)),
            "std_of_run_means": float(np.std(scores, ddof=1)) if len(group) > 1 else None,
            "reach_512": float(np.mean([row["reach_512"] for row in group])),
            "reach_1024": float(np.mean([row["reach_1024"] for row in group])),
            "reach_2048": float(np.mean([row["reach_2048"] for row in group])),
        })
    return result


# Checks that every comparison uses the same game seeds
def check_game_seeds(rows):
    expected = None

    # Read and compare the seed list for each result
    for row in rows:
        with Path(row["games_csv"]).open(newline="", encoding="utf-8") as file:
            seeds = [int(game["seed"]) for game in csv.DictReader(file)]
        if len(seeds) != row["games"] or len(seeds) != len(set(seeds)):
            raise ValueError(f"Invalid game seed list: {row['games_csv']}")
        if expected is not None and seeds != expected:
            raise ValueError("All comparisons must use the same game seeds in the same order")
        expected = seeds


# Runs the comparison from the command line
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/improvement"))
    parser.add_argument("--baselines", type=Path, default=Path("results/improvement"))
    parser.add_argument("--output", type=Path, default=Path("results/improvement"))
    args = parser.parse_args()
    rows = comparison(args.runs, args.baselines)

    # Stop when no saved results were found
    if not rows:
        parser.error("No completed runs or baseline results found")
    check_game_seeds(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"split": "validation", "note": "Checkpoints were selected on these same games; these are not held-out test estimates.",
               "groups": aggregate(rows), "runs": rows}
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for group in summary["groups"]:
        print(f"{group['condition']:12} {group['selection']:10} n={group['runs']} "
              f"score={group['mean_score']:.1f} 512={group['reach_512']:.1%} "
              f"1024={group['reach_1024']:.1%} 2048={group['reach_2048']:.1%}")

if __name__ == "__main__":
    main()
