import numpy as np

from constants import MAX_EXPONENT


def one_hot(boards):
    """Encode boards as network input."""
    boards = np.asarray(boards)
    channels = np.arange(MAX_EXPONENT + 1, dtype=boards.dtype).reshape(-1, 1, 1)
    if boards.ndim == 2:
        return (boards[None] == channels).astype(np.float32)
    return (boards[:, None] == channels).astype(np.float32)


def tile_values(boards):
    """Convert exponents to the numbers shown on the tiles (0 for empty)."""
    boards = np.asarray(boards).astype(np.int64)
    return np.where(boards > 0, 1 << boards, 0)


def render_text(board):
    """Return a board as a printable string."""
    lines = []
    for row in tile_values(board):
        lines.append(" ".join(f"{v:>5}" if v else "    ." for v in row))
    return "\n".join(lines)


def random_legal_actions(legal_mask, rng):
    """Pick one legal action uniformly at random for each row of the mask."""
    keys = rng.random(legal_mask.shape)
    keys[~legal_mask] = -1.0
    return keys.argmax(axis=1)
