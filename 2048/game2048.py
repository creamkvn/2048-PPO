import argparse

import numpy as np

from board import legal_moves, move_boards, slide_row_left
from constants import ACTION_NAMES, DOWN, LEFT, RIGHT, UP
from game import Game2048
from observations import one_hot, random_legal_actions, render_text, tile_values
from vector_env import Vec2048


def run_headless(num_envs=1, steps=1000, seed=None):
    """Run random legal moves to check the training environment."""
    env = Vec2048(num_envs=num_envs, seed=seed)
    _, info = env.reset()
    rng = np.random.default_rng(seed)
    completed = 0
    for _ in range(steps):
        actions = random_legal_actions(info["legal_mask"], rng)
        _, _, terminated, truncated, info = env.step(actions)
        completed += int((terminated | truncated).sum())
    print(f"Ran {steps} steps across {num_envs} games; {completed} episodes completed.")


def main():
    parser = argparse.ArgumentParser(description="2048: human play or headless simulation.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ui", action="store_true", help="open the game window")
    mode.add_argument("--no-ui", action="store_true", help="run without a window")
    parser.add_argument("--num-envs", type=int, default=1, help="parallel headless games")
    parser.add_argument("--steps", type=int, default=1000, help="headless steps per game")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1:
        parser.error("--num-envs and --steps must be positive")

    use_ui = args.ui
    if not args.ui and not args.no_ui:
        while True:
            try:
                choice = input("Choose mode: [1] UI (human play) [2] No UI (headless): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nUse --ui or --no-ui to choose a mode directly.")
                return
            if choice in ("1", "ui", "2", "no ui", "no-ui"):
                use_ui = choice in ("1", "ui")
                break
            print("Enter 1 or 2.")

    if use_ui:
        from ui import GameUI

        GameUI(seed=args.seed).run()
    else:
        run_headless(args.num_envs, args.steps, args.seed)


if __name__ == "__main__":
    main()
