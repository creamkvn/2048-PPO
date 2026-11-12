import numpy as np

from .environment import move_boards
from .search import DEFAULT_DEPTH, action_values


# score a board using empty space, tile order, and corner placement
def heuristic(board, score):

    board = board.astype(float)

    # count empty tiles and compare neighboring tile exponents
    empty = np.count_nonzero(board == 0)
    horizontal = np.diff(board, axis=1)
    vertical = np.diff(board, axis=0)

    # prefer rows and columns that increase or decrease in one direction
    # > take the smaller total change in each direction
    monotonicity = sum(
        np.minimum(np.maximum(diff, 0).sum(axis=axis),
                   np.maximum(-diff, 0).sum(axis=axis)).sum()
        for diff, axis in ((horizontal, 1), (vertical, 0))
        )

    # nearby occupied tiles should be similar so they are easier to merge later
    smoothness = sum(
        np.abs(a - b)[(a > 0) & (b > 0)].sum()
        for a, b in ((board[:, :-1], board[:, 1:]), (board[:-1], board[1:]))
        )

    # give a bonus when the largest tile is in a corner
    corner = board.max() if board[np.ix_([0, 3], [0, 3])].max() == board.max() else 0

    return np.log2(1 + score) + 3 * empty - monotonicity - 0.1 * smoothness + 2 * corner


# choose a legal move using the baseline
# > random: choose a random legal move
# > greedy: choose the move that earns the most points right now
# > heuristic: choose the move with the best resulting board score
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
        values.append(float(score[0]) if name == "greedy" else heuristic(moved[0], score[0]))

    values = np.asarray(values)

    return int(rng.choice(legal[values == values.max()]))
