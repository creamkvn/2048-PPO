import numpy as np

from .environment import move_boards

LEFT, RIGHT, UP, DOWN = range(4)
DEFAULT_DEPTH = 3
FOUR_PROBABILITY = 0.1

# store each board as one number so repeated boards are easy to find
# each cell uses four bits, starting with the top-left cell
_U = np.uint64
_SHIFTS = np.arange(0, 64, 4, dtype=_U)
_ROW_SHIFTS = np.arange(0, 64, 16, dtype=_U)


# store one board as a single 64-bit number
def pack(board):

    cells = np.asarray(board).reshape(-1).astype(_U)

    return np.bitwise_or.reduce(cells << _SHIFTS)


# turn packed boards back into their tile exponents
def unpack(states):
    return ((states[:, None] >> _SHIFTS) & _U(0xF)).astype(np.uint8)


# swap rows and columns without unpacking the boards
def transpose(x):

    # swap rows and columns directly in the packed board to keep search fast
    a = (x & _U(0xF0F00F0FF0F00F0F)) | ((x & _U(0x0000F0F00000F0F0)) << _U(12)) \
        | ((x & _U(0x0F0F00000F0F0000)) >> _U(12))

    return (a & _U(0xFF00FF0000FF00FF)) | ((a & _U(0x00FF00FF00000000)) >> _U(24)) \
        | ((a & _U(0x00000000FF00FF00)) << _U(24))


# precompute row moves and scores so search can reuse them
def _build_tables():

    rows = np.arange(1 << 16)
    cells = (rows[:, None] >> np.arange(0, 16, 4)) & 0xF
    weights = 1 << np.arange(0, 16, 4)

    # the game's own move function fills the tables, so the rules always match
    boards = cells.reshape(-1, 4, 4).astype(np.int8)
    left, right = ((move_boards(boards, action)[0].reshape(-1, 4) @ weights).astype(_U)
                   for action in (LEFT, RIGHT))

    tiles = np.where(cells > 0, 2.0 ** cells, 0.0)

    # building a tile 2^k by merging 2s earns (k - 1) * 2^k points
    score = np.where(cells > 0, (cells - 1) * tiles, 0.0).sum(1)

    low, high = cells[:, :-1], cells[:, 1:]
    both = (low > 0) & (high > 0)
    equal = np.where(both & (low == high), tiles[:, :-1], 0.0).sum(1)
    double = np.where(both & (np.abs(low - high) == 1),
                      np.minimum(tiles[:, :-1], tiles[:, 1:]) / 2, 0.0).sum(1)

    return left, right, score, equal + double


_LEFT, _RIGHT, _SCORE, _ADJACENT = _build_tables()


# read the four packed rows from each board
def _rows(states):
    return ((states[:, None] >> _ROW_SHIFTS) & _U(0xFFFF)).astype(np.intp)


# find the board after each of the four moves
def _moves(states):

    # return (4, N) packed boards after each action, before the tile spawn
    rows, columns = _rows(states), _rows(transpose(states))

    # combine moved rows back into packed boards
    def slide(table, lines):
        return np.bitwise_or.reduce(table[lines] << _ROW_SHIFTS, axis=1)

    return np.stack([slide(_LEFT, rows), slide(_RIGHT, rows),
                     transpose(slide(_LEFT, columns)), transpose(slide(_RIGHT, columns))])


# rate boards using tile order, empty space, and nearby tiles
def board_value(states):

    # score boards: points, adjacent tiles, empty cells, and top-left ordering
    rows, columns = _rows(states), _rows(transpose(states))
    cells = unpack(states)

    value = _SCORE[rows].sum(1) + _ADJACENT[rows].sum(1) + _ADJACENT[columns].sum(1)
    value *= 1 + 0.05 * (cells == 0).sum(1)

    ranked = np.sort(cells, axis=1)
    first = cells[:, 0] == ranked[:, -1]
    second = first & (cells[:, 1] == ranked[:, -2])
    third = second & (cells[:, 2] == ranked[:, -3])

    value *= np.where((cells[:, :4] == ranked[:, -1:]).any(1), 1.5, 1.0)
    value *= np.where(first, 3.0, 1.0)
    value *= np.where(second, 1.2, 1.0)
    value *= np.where(third, 1.2, 1.0)

    return value


# score legal moves by looking ahead to the requested depth
def _action_values(states, depth):

    # return (4, N) expected values, with -inf for moves that change nothing
    after = _moves(states)
    legal = after != states
    values = np.full(after.shape, -np.inf)

    if legal.any():

        # different moves can reach the same board, score that board only once
        unique, inverse = np.unique(after[legal], return_inverse=True)
        result = board_value(unique) if depth == 1 else _spawn_values(unique, depth - 1)
        values[legal] = result[inverse]

    return values


# average future values over possible tile spawns
def _spawn_values(after, depth):

    # average over every tile that could spawn on each board
    index, cell = np.nonzero(unpack(after) == 0)
    twos = after[index] | (_U(1) << _SHIFTS[cell])
    fours = after[index] | (_U(2) << _SHIFTS[cell])
    unique, inverse = np.unique(np.concatenate([twos, fours]), return_inverse=True)

    best = _action_values(unique, depth).max(axis=0)
    best = np.where(np.isfinite(best), best, 0.0)  # no legal move: the game is lost
    best = best[inverse]

    expected = (1 - FOUR_PROBABILITY) * best[:len(index)] + FOUR_PROBABILITY * best[len(index):]

    # a 2 appears 90% of the time, a 4 the rest, each empty cell is equally likely
    return np.bincount(index, expected, len(after)) / np.bincount(index, minlength=len(after))


# return the lookahead value of each move on one board 
# (Expectimax search)
def action_values(board, depth=DEFAULT_DEPTH):

    # expected value of each action after looking depth moves ahead
    # > depth 0 would never reach the end of the search
    if depth < 1:
        raise ValueError("depth must be at least 1")

    return _action_values(np.array([pack(board)]), depth)[:, 0]
