import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# Selects the best validation update 
def selected_update(metrics, selection):
    validations = [row for row in metrics if "validation" in row]
    if selection == "score":
        return max(validations, key=lambda row: row["validation"]["mean_score"])
    return max(validations, key=lambda row: (row["validation"]["reach_rates"]["2048"],
                                            row["validation"]["mean_score"]))

# Compares multiples runs and return stats for each run
def comparison(runs, baselines):
    rows = []
    
    # Loop through each run and collect the statistics for each run
    for path in sorted(runs.glob("*/config.json")):
        run = path.parent
        config = json.loads(path.read_text())
        metrics_path = run / "metrics.jsonl"
        
        # Error handling
        if not metrics_path.exists():
            continue
        metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()]
        if not metrics or metrics[-1]["steps"] < config["total_steps"]:
            continue
        
        # Loop though each selection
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
                "checkpoint": str(run / ("best_score.zip" if selection == "score" else "best_2048.zip")),
                "games_csv": str(run / f"validation_{chosen['steps']}" / "games.csv"),
            })
            
    # Collect statistics for each baseline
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
                "checkpoint": "runs/pilot/best.zip" if name == "pilot" else None,
                "games_csv": str(path.parent / "games.csv"),
            })
    return rows

# aggregate results
def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["condition"], row["selection"])].append(row)
    result = []
    
    # Loop through each group and get mean and SD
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

# Check the game seed for the run
def check_game_seeds(rows):
    expected = None
    
    # Loop through each row 
    for row in rows:
        
        # Read CSV and check seeds
        with Path(row["games_csv"]).open(newline="", encoding="utf-8") as file:
            seeds = [int(game["seed"]) for game in csv.DictReader(file)]
        if len(seeds) != row["games"] or len(seeds) != len(set(seeds)):
            raise ValueError(f"Invalid game seed list: {row['games_csv']}")
        if expected is not None and seeds != expected:
            raise ValueError("All comparisons must use the same game seeds in the same order")
        expected = seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/improvement"))
    parser.add_argument("--baselines", type=Path, default=Path("results/improvement"))
    parser.add_argument("--output", type=Path, default=Path("results/improvement"))
    args = parser.parse_args()
    rows = comparison(args.runs, args.baselines)
    
    # Error Handling
    if not rows:
        parser.error("No runs or baseline found")
    check_game_seeds(rows)
    
    # Plan: retain each seed separately before averaging so variance stays visible.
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
