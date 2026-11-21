import numpy as np

from .environment import move_boards
from .search import DEFAULT_DEPTH, action_values


# score a board using empty space, tile order, and corner placement
def heuristic(board, score):

    # count empty tiles, monotonicity, smoothness, and corner placement
    board = board.astype(float)

    empty = np.count_nonzero(board == 0)
    horizontal = np.diff(board, axis=1)
    vertical = np.diff(board, axis=0)

    # prefer rows and columns that increase or decrease in one direction
    # > by summing the increases and decreases in each row & column and taking the min of the two
    # this is zero for a perfectly monotonic row
    monotonicity = 0.0

    for differences, axis in ((horizontal, 1), (vertical, 0)):
        increases = np.maximum(differences, 0).sum(axis=axis)
        decreases = np.maximum(-differences, 0).sum(axis=axis)
        monotonicity += np.minimum(increases, decreases).sum()

    # tiles that are nearby should be similar so they are easier to merge later
    smoothness = 0.0

    for first, second in ((board[:, :-1], board[:, 1:]), (board[:-1], board[1:])):

        occupied = (first > 0) & (second > 0)

        smoothness += np.abs(first - second)[occupied].sum()

    corner = board.max() if board[np.ix_([0, 3], [0, 3])].max() == board.max() else 0

    return np.log2(1 + score) + 3 * empty - monotonicity - 0.1 * smoothness + 2 * corner


# choose a legal move using the baseline
# > random: choose a random legal move
# > greedy: choose the move that earns the most points right now
# > heuristic: choose the move that maximizes the heuristic score of the resulting board
# > search: choose the move with the best expectimax value (see search.py)
def select_action(name, board, legal_mask, rng, search_depth=DEFAULT_DEPTH):

    legal = np.flatnonzero(legal_mask)

    if name == "random":
        return int(rng.choice(legal))
    
    if name == "search":
        values = action_values(board, search_depth)[legal]
        return int(rng.choice(legal[values == values.max()]))
    
    if name not in ("greedy", "heuristic"):
        raise ValueError(f"Unknown baseline: {name}")

    # compute the value of each legal action using the baseline

    values = []

    for action in legal:

        moved, score, _ = move_boards(board[None], action)

        if name == "greedy":
            values.append(float(score[0]))

        else:
            values.append(heuristic(moved[0], score[0]))

    values = np.asarray(values)
    return int(rng.choice(legal[values == values.max()]))
