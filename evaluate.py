import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agents.baselines import select_action
from agents.critic_search import CriticSearch
from agents.environment import Game2048, one_hot
from agents.model import select_model_action
from sb3_contrib import MaskablePPO
from agents.search import DEFAULT_DEPTH


def load_model(path, device="cpu"):
    model = MaskablePPO.load(path, device=device)
    model.policy.set_training_mode(False)
    config = model.project_config
    checkpoint = {"config": config, "steps": model.num_timesteps,
                  "best_validation": getattr(model, "best_validation", None),
                  "reward_normalizer": {"variance": getattr(model, "reward_variance", 1.0)}}
    return model, checkpoint


@torch.no_grad()
def evaluate(seeds, baseline=None, model=None, mask_actions=True, invalid_penalty=1.0, max_invalid_streak=10,
             search_depth=DEFAULT_DEPTH, critic_search=None):
    """Play one game per seed. ``critic_search`` (a CriticSearch) replaces ``model`` when given."""
    if [baseline, model, critic_search].count(None) != 2:
        raise ValueError("Choose exactly one baseline, model or critic search")
    if critic_search is not None:
        model = critic_search.model
    rows = []
    device = model.policy.device if model is not None else "cpu"
    for seed in seeds:
        seed = int(seed)
        env = Game2048(seed=seed, invalid_move="error" if mask_actions else "penalty",
                       invalid_penalty=invalid_penalty, max_invalid_streak=max_invalid_streak)
        board, info = env.reset()
        rng = np.random.default_rng(seed)
        elapsed = 0.0
        invalid = 0
        while True:
            if model is not None and device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            if baseline is not None:
                action = select_action(baseline, board, info["legal_mask"], rng, search_depth)
            elif critic_search is not None:
                action = critic_search.select_action(board)
            else:
                action = select_model_action(model, board, info["legal_mask"] if mask_actions else None)
            elapsed += perf_counter() - start
            board, _, terminated, truncated, info = env.step(action)
            invalid += int(not info["valid"])
            if terminated or truncated:
                length = int(info["final_length"])
                rows.append({"seed": seed, "score": int(info["final_score"]),
                             "max_tile": int(info["final_max_tile"]), "length": length,
                             "won": bool(info["final_won"]), "truncated": truncated,
                             "invalid_actions": invalid, "inference_seconds": elapsed,
                             "seconds_per_move": elapsed / length})
                break
    if not rows:
        raise ValueError("Evaluation needs at least one seed")
    return rows


def summarize(rows):
    scores = np.array([row["score"] for row in rows], dtype=float)
    tiles = np.array([row["max_tile"] for row in rows])
    std = float(scores.std(ddof=1)) if len(scores) > 1 else None
    margin = 1.96 * std / np.sqrt(len(scores)) if std is not None else None
    moves = sum(row["length"] for row in rows)
    return {
        "games": len(rows), "mean_score": float(scores.mean()), "median_score": float(np.median(scores)),
        "score_std": std,
        "score_ci95_normal": [float(scores.mean() - margin), float(scores.mean() + margin)] if margin is not None else None,
        "mean_length": float(np.mean([row["length"] for row in rows])),
        "max_tile_counts": dict(sorted(Counter(str(row["max_tile"]) for row in rows).items(), key=lambda item: int(item[0]))),
        "reach_rates": {str(tile): float((tiles >= tile).mean()) for tile in (512, 1024, 2048, 4096, 8192, 16384, 32768)},
        "seconds_per_move": sum(row["inference_seconds"] for row in rows) / moves,
        "invalid_action_rate": sum(row["invalid_actions"] for row in rows) / moves,
        "truncated_rate": float(np.mean([row["truncated"] for row in rows])),
    }


def save_results(rows, output, metadata=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "games.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "evaluation.json").write_text(json.dumps({"seeds": [row["seed"] for row in rows], **(metadata or {})}, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--baseline", choices=("random", "greedy", "heuristic", "search"))
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--search-depth", type=int, default=DEFAULT_DEPTH, help="Moves the search baseline looks ahead")
    parser.add_argument("--critic-depth", type=int, help="With --checkpoint: search this many moves ahead, scoring positions with the critic")
    parser.add_argument("--seeds", type=Path, default=Path("configs/seeds.json"))
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--games", type=int, help="Use a prefix of the saved seed list")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--legal-only", action="store_true", help="Also mask a penalty-trained policy; label this separate comparison")
    args = parser.parse_args()
    if args.search_depth < 1:
        parser.error("--search-depth must be at least 1")
    if args.critic_depth is not None and (args.checkpoint is None or args.critic_depth < 1):
        parser.error("--critic-depth needs --checkpoint and must be at least 1")
    torch.set_num_threads(1)
    seeds = json.loads(args.seeds.read_text())[args.split]
    if args.games is not None:
        if not 1 <= args.games <= len(seeds):
            parser.error("--games must fit within the saved seed list")
        seeds = seeds[:args.games]
    model, checkpoint = load_model(args.checkpoint, args.device) if args.checkpoint else (None, None)
    config = checkpoint["config"] if checkpoint else {}
    mask = args.legal_only or config.get("mask_actions", True)
    searcher = CriticSearch.from_checkpoint(model, checkpoint, args.critic_depth) if args.critic_depth else None
    if searcher is not None:
        model = None  # The search only ever picks legal moves.
    rows = evaluate(seeds, args.baseline, model, mask, config.get("invalid_penalty", 1.0), config.get("max_invalid_streak", 10),
                    args.search_depth, searcher)
    summary = save_results(rows, args.output, {"baseline": args.baseline, "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                                             "split": args.split, "mask_actions": mask,
                                             "search_depth": args.search_depth if args.baseline == "search" else None,
                                             "critic_depth": args.critic_depth})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
