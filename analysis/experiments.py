import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from evaluate import evaluate, load_model, save_results
from train import Config, train

# runs the traing and return the best validation score for each training seed
def run_condition(config, name, output, seeds):
    scores = []
    
    # Loop through each training seed, and get the score of the best run
    for seed in seeds["training"]:
        run = output / f"{name}_seed{seed}"
        current = replace(config, seed=seed)
        latest = run / "latest.zip"
        train(current, run, seeds["validation"], latest if latest.exists() else None)
        checkpoint = load_model(run / "best.zip")[1]
        scores.append(checkpoint["best_validation"])
    return float(np.mean(scores))

# Tests the study by evaluating the trained models on the held-out test set.
def test_study(output, seeds, device):
    selection = json.loads((output / "selection.json").read_text())
    config = Config(**json.loads((output / "study_config.json").read_text()))
    evaluation_dir = output / "test"
    if evaluation_dir.exists():
        raise ValueError("Held-out results already exist. Keep them frozen; use validation for further tuning.")
    # Plan: verify every run is finished before looking at any test outcomes.
    names = ["score", "log", "shaped", f"{selection['reward']}_penalty"]
    checkpoints = []
    
    # Loop through the names
    for name in names:
        for seed in seeds["training"]:
            run = output / f"{name}_seed{seed}"
            latest = load_model(run / "latest.zip")[1]
            if latest["steps"] < config.total_steps:
                raise ValueError(f"Incomplete run: {run}")
            checkpoints.append((name, seed, run / "best.zip"))
    summary = {}
    
    # Search through 3 different test runs
    for baseline in ("random", "greedy", "heuristic"):
        rows = evaluate(seeds["test"], baseline=baseline)
        summary[baseline] = save_results(rows, evaluation_dir / baseline, {"baseline": baseline, "split": "test"})
    groups = {}
    
    # Loop through the checkpoints and evaluate the models on the test set
    for name, seed, path in checkpoints:
        model, checkpoint = load_model(path, device)
        training = checkpoint["config"]
        rows = evaluate(seeds["test"], model=model, mask_actions=training["mask_actions"],
                        invalid_penalty=training["invalid_penalty"], max_invalid_streak=training["max_invalid_streak"])
        label = f"{name}_seed{seed}"
        summary[label] = save_results(rows, evaluation_dir / label,
                                      {"checkpoint": str(path), "split": "test", "mask_actions": training["mask_actions"]})
        groups.setdefault(name, []).append(summary[label]["mean_score"])
    summary["across_training_seeds"] = {
        name: {"mean_score": float(np.mean(scores)), "std_of_run_means": float(np.std(scores, ddof=1)), "run_means": scores}
        for name, scores in groups.items()
    }
    (evaluation_dir / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["across_training_seeds"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("rewards", "penalty", "test"))
    parser.add_argument("--config", type=Path, default=Path("configs/improved/ppo.json"))
    parser.add_argument("--seeds", type=Path, default=Path("configs/seeds.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/study"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    seeds = json.loads(args.seeds.read_text())
    
    # Checks data
    if len(seeds["training"]) < 3 or len(set(seeds["training"])) != len(seeds["training"]):
        parser.error("Use at least three distinct training seeds")
    if any(set(seeds[a]) & set(seeds[b]) for a, b in (("training", "validation"), ("training", "test"), ("validation", "test"))):
        parser.error("Training, validation, and test seeds must be disjoint")
        
    args.output.mkdir(parents=True, exist_ok=True)
    saved_seeds = args.output / "seeds.json"
    if saved_seeds.exists() and json.loads(saved_seeds.read_text()) != seeds:
        parser.error("Use the same seed lists for every stage")
    saved_seeds.write_text(json.dumps(seeds, indent=2), encoding="utf-8")
    if args.stage == "test":
        test_study(args.output, seeds, args.device)
        return
    config_path = args.output / "study_config.json"
    
    # Checks that the study configuration is consistent with previous runs
    if args.stage == "rewards":
        config = replace(Config(**json.loads(args.config.read_text())), device=args.device, mask_actions=True)
        if config_path.exists() and json.loads(config_path.read_text()) != asdict(config):
            parser.error("Study configuration changed; use a new output directory")
        config_path.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
        scores = {mode: run_condition(replace(config, reward_mode=mode), mode, args.output, seeds)
                  for mode in ("score", "log", "shaped")}
        selection = {"reward": max(scores, key=scores.get), "mean_validation_scores": scores,
                     "criterion": "Mean best-checkpoint validation score across training seeds"}
        (args.output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        print(json.dumps(selection, indent=2))
    else:
        selection = json.loads((args.output / "selection.json").read_text())
        config = Config(**json.loads(config_path.read_text()))
        mode = selection["reward"]
        run_condition(replace(config, reward_mode=mode, mask_actions=False), f"{mode}_penalty", args.output, seeds)


if __name__ == "__main__":
    main()
