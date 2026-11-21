import argparse
from pathlib import Path

import torch

from agents.baselines import select_action
from agents.search import DEFAULT_DEPTH
from evaluate import load_model
from replay_ui import ReplayUI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runs = Path(__file__).resolve().parent / "runs"
    default_checkpoint = runs / "best.zip"
    if not default_checkpoint.is_file():
        default_checkpoint = runs / "improved/ppo_seed0/best.zip"
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--speed", type=int, choices=ReplayUI.SPEEDS, default=1)
    parser.add_argument("--no-animations", action="store_true")
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--legal-only", action="store_true", help="Mask a penalty-trained model too")
    parser.add_argument("--search", action="store_true", help="Watch the expectimax search agent instead of a model")
    parser.add_argument("--search-depth", type=int, default=DEFAULT_DEPTH, help="Moves the search looks ahead")
    args = parser.parse_args()
    if args.search_depth < 1:
        parser.error("--search-depth must be at least 1")
    if not args.search and not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}. Train a model first or pass --checkpoint PATH.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    torch.set_num_threads(1)
    display = {"seed": args.seed, "speed": args.speed, "animations": not args.no_animations, "paused": args.paused}
    if args.search:
        def policy(board, legal_mask, rng):
            return select_action("search", board, legal_mask, rng, args.search_depth)

        ReplayUI(None, {}, f"Expectimax search, depth {args.search_depth}", policy=policy, **display).run()
        return
    model, checkpoint = load_model(args.checkpoint, args.device)
    config = dict(checkpoint["config"])
    if args.legal_only:
        config["mask_actions"] = True
    viewer = ReplayUI(model, config, f"{args.checkpoint.parent.name}/{args.checkpoint.name}", **display)
    viewer.run()


if __name__ == "__main__":
    main()
