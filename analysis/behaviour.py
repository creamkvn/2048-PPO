import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agents.baselines import select_action
from agents.environment import Game2048, one_hot
from agents.search import DEFAULT_DEPTH
from evaluate import load_model


# agent or baseline plays a set of games and returns statistics about the play
@torch.no_grad()
def play(seeds, model=None, baseline=None, search_depth=DEFAULT_DEPTH):
    actions, corner, large, same_corner, entropies, finals, first_win = np.zeros(4), 0, 0, [], [], {}, []
    
    # Goes through every seed
    for seed in seeds:
        env = Game2048(seed=seed)
        board, info = env.reset()
        rng = np.random.default_rng(seed)
        corner_counts, moves, won_at = np.zeros(4), 0, None
        
        # Plays the game until it is done
        while True:
            if model is not None:
                policy = model.policy.get_distribution(torch.as_tensor(one_hot(board)[None], device=model.device),
                                                      action_masks=info["legal_mask"][None])
                action = int(policy.distribution.logits.argmax(1))
                if moves % 10 == 0:
                    entropies.append(float(policy.entropy()))
            else:
                action = select_action(baseline, board, info["legal_mask"], rng, search_depth)
            actions[action] += 1
            largest = board.max()
            
            # Check corner when largest tile > 128
            if largest >= 7:  
                corners = np.array([board[0, 0], board[0, 3], board[3, 0], board[3, 3]]) == largest
                large += 1
                corner += int(corners.any())
                corner_counts += corners
            board, _, done, _, info = env.step(action)
            moves += 1
            
            # Check win
            if won_at is None and board.max() >= 11:
                won_at = moves
                
            # Leave loop after done
            if done:
                break
            
        # Update statistics after each game
        if corner_counts.sum():
            same_corner.append(corner_counts.max() / corner_counts.sum())
        if won_at:
            first_win.append(won_at)
        finals[seed] = (np.where(board > 0, 1 << board.astype(int), 0), env.score, moves)
    return {"actions": actions / actions.sum(), "corner": corner / max(large, 1),
            "same_corner": float(np.mean(same_corner)) if same_corner else None,
            "entropy": float(np.mean(entropies)) if entropies else None,
            "median_moves_to_2048": float(np.median(first_win)) if first_win else None,
            "mean_moves": float(np.mean([final[2] for final in finals.values()])), "finals": finals}


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--baseline", choices=("random", "greedy", "heuristic", "search"))
    parser.add_argument("--search-depth", type=int, default=DEFAULT_DEPTH)
    parser.add_argument("--games", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    
    # Load seeds and check that the number of games requested is valid
    seeds = json.loads(Path("configs/seeds.json").read_text())["validation"]
    
    # Check that the number of games requested is valid
    if not 1 <= args.games <= len(seeds):
        parser.error("--games must fit within the validation seed list")
    model = load_model(args.checkpoint)[0] if args.checkpoint else None
    result = play(seeds[:args.games], model, args.baseline, args.search_depth)
    print("left/right/up/down", result["actions"].round(3).tolist())
    
    # Print the statistics of the games played
    for key in ("corner", "same_corner", "entropy", "median_moves_to_2048", "mean_moves"):
        print(key, None if result[key] is None else round(result[key], 3))
    ranked = sorted(result["finals"], key=lambda seed: result["finals"][seed][1])
    
    # Print the best and worst games played
    for label, seed in (("worst", ranked[0]), ("best", ranked[-1])):
        board, score, moves = result["finals"][seed]
        print(f"{label}: seed {seed}, score {score}, moves {moves}\n{board}")


if __name__ == "__main__":
    main()
