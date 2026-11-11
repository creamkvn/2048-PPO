import numpy as np

from constants import DOWN, LEFT, MAX_EXPONENT, NUM_ACTIONS, RIGHT, SIZE, UP

_ROW_WEIGHTS = np.array([1, 16, 256, 4096], dtype=np.int32)


def slide_row_left(row):
    """Slide one row (list of 4 exponents) to the left."""
    tiles = [int(t) for t in row if t != 0]   # int() so NumPy int8 can't overflow
    result, score, log_reward = [], 0, 0
    i = 0
    while i < len(tiles):
        can_merge = (
            i + 1 < len(tiles)
            and tiles[i] == tiles[i + 1]
            and tiles[i] < MAX_EXPONENT
        )
        if can_merge:
            merged = tiles[i] + 1
            result.append(merged)
            score += 1 << merged
            log_reward += merged
            i += 2
        else:
            result.append(tiles[i])
            i += 1
    result += [0] * (SIZE - len(result))
    return result, score, log_reward


def _build_row_tables():
    count = 16 ** SIZE
    rows = np.zeros((count, SIZE), dtype=np.int8)
    scores = np.zeros(count, dtype=np.int64)
    log_rewards = np.zeros(count, dtype=np.int64)
    for index in range(count):
        row = [(index >> (4 * i)) & 0xF for i in range(SIZE)]
        rows[index], scores[index], log_rewards[index] = slide_row_left(row)
    return rows, scores, log_rewards


_ROW_TABLE, _SCORE_TABLE, _LOG_TABLE = _build_row_tables()


def _slide_left(boards):
    """Slide a batch of boards (N, 4, 4) left. Returns boards, score, log."""
    index = boards.astype(np.int32) @ _ROW_WEIGHTS            # (N, 4)
    return _ROW_TABLE[index], _SCORE_TABLE[index].sum(1), _LOG_TABLE[index].sum(1)


def move_boards(boards, action):
    """Apply one action to every board in a batch, without spawning a tile."""
    if action == LEFT:
        return _slide_left(boards)
    if action == RIGHT:
        new, score, log = _slide_left(boards[:, :, ::-1])
        return new[:, :, ::-1], score, log
    if action == UP:
        new, score, log = _slide_left(boards.transpose(0, 2, 1))
        return new.transpose(0, 2, 1), score, log
    if action == DOWN:
        new, score, log = _slide_left(boards.transpose(0, 2, 1)[:, :, ::-1])
        return new[:, :, ::-1].transpose(0, 2, 1), score, log
    raise ValueError(f"unknown action {action!r}")


def legal_moves(boards):
    """Boolean array (N, 4): True where the action would change the board."""
    boards = np.asarray(boards, dtype=np.int8).reshape(-1, SIZE, SIZE)
    mask = np.zeros((len(boards), NUM_ACTIONS), dtype=bool)
    for action in range(NUM_ACTIONS):
        new, _, _ = move_boards(boards, action)
        mask[:, action] = (new != boards).any(axis=(1, 2))
    return mask
