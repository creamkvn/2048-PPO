from __future__ import annotations

import numpy as np

# Actions ---------------------------------------------------------------------
LEFT, RIGHT, UP, DOWN = 0, 1, 2, 3
ACTION_NAMES = ("left", "right", "up", "down")
NUM_ACTIONS = 4

# Game constants --------------------------------------------------------------
SIZE = 4
MAX_EXPONENT = 15          # largest tile the tables can hold: 2**15 = 32768
WIN_EXPONENT = 11          # 2**11 = 2048
FOUR_TILE_PROBABILITY = 0.1

REWARD_MODES = ("score", "log", "shaped")
INVALID_MOVE_MODES = ("error", "penalty")


# -----------------------------------------------------------------------------
# Row lookup tables
# -----------------------------------------------------------------------------
# A row of four exponents (each 0-15) is packed into one integer in
# [0, 16**4). For every possible row we precompute the result of sliding it
# left, so a move at run time is a table lookup instead of a Python loop.

_ROW_WEIGHTS = np.array([1, 16, 256, 4096], dtype=np.int32)


def slide_row_left(row):
    """Slide one row (list of 4 exponents) to the left.

    Returns ``(new_row, score, log_reward)`` where ``score`` is the sum of the
    values of the tiles created by merging (the normal 2048 score) and
    ``log_reward`` is the sum of their exponents (log2 of each merged tile).
    Each tile can take part in at most one merge per move.
    """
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
    """Apply one action to every board in a batch, without spawning a tile.

    ``boards`` has shape (N, 4, 4). Returns ``(new_boards, score, log_reward)``.
    The other three directions are done by flipping/transposing the board so
    that the move becomes a left slide, then undoing the flip.
    """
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


# -----------------------------------------------------------------------------
# Observation helpers
# -----------------------------------------------------------------------------
def one_hot(boards):
    """Encode boards as network input.

    (4, 4) -> (16, 4, 4) and (N, 4, 4) -> (N, 16, 4, 4), dtype float32.
    Channel k is 1 where the cell holds exponent k (channel 0 = empty cells).
    """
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


# -----------------------------------------------------------------------------
# Vectorized environment
# -----------------------------------------------------------------------------
class Vec2048:
    """N independent games of 2048 stepped together.

    Parameters
    ----------
    num_envs : int
        Number of games run in parallel.
    reward_mode : {"score", "log", "shaped"}
        "score"  - points gained this move (sum of merged tile values).
        "log"    - sum of log2 of each merged tile; keeps large merges from
                   dominating.
        "shaped" - "log" plus potential-based shaping on the number of empty
                   cells: ``gamma * phi(s') - phi(s)`` with
                   ``phi(s) = shaping_weight * empty_cells(s)`` and
                   ``phi(terminal) = 0``.
    invalid_move : {"error", "penalty"}
        What happens when an action does not change the board.
        "error"   - raise ValueError. Use this with action masking, where an
                    invalid action means a bug in the agent.
        "penalty" - board stays the same, no tile spawns, and the reward is
                    ``-invalid_penalty``.
    invalid_penalty : float
        Size of the penalty in "penalty" mode.
    max_invalid_streak : int
        In "penalty" mode, an episode is truncated after this many invalid
        moves in a row, so an untrained agent cannot get stuck forever.
    loss_penalty : float
        Subtracted from the reward on the move that ends the game.
    shaping_weight, gamma : float
        Used by the "shaped" reward. ``gamma`` should match PPO's discount.
    auto_reset : bool
        If True, a finished game is replaced by a new one inside ``step`` and
        the returned observation is the new game's first board.
    seed : int or None
        Seed for tile spawns. The same seed and actions give the same games.
    """

    def __init__(
        self,
        num_envs=1,
        reward_mode="score",
        invalid_move="error",
        invalid_penalty=1.0,
        max_invalid_streak=10,
        loss_penalty=0.0,
        shaping_weight=0.1,
        gamma=0.99,
        auto_reset=True,
        seed=None,
    ):
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        if invalid_move not in INVALID_MOVE_MODES:
            raise ValueError(f"invalid_move must be one of {INVALID_MOVE_MODES}")

        self.num_envs = int(num_envs)
        self.reward_mode = reward_mode
        self.invalid_move = invalid_move
        self.invalid_penalty = float(invalid_penalty)
        self.max_invalid_streak = int(max_invalid_streak)
        self.loss_penalty = float(loss_penalty)
        self.shaping_weight = float(shaping_weight)
        self.gamma = float(gamma)
        self.auto_reset = bool(auto_reset)

        n = self.num_envs
        self.rng = np.random.default_rng(seed)
        self.boards = np.zeros((n, SIZE, SIZE), dtype=np.int8)
        self.scores = np.zeros(n, dtype=np.int64)
        self.lengths = np.zeros(n, dtype=np.int64)
        self.invalid_streak = np.zeros(n, dtype=np.int64)
        self.finished = np.ones(n, dtype=bool)      # True until reset() is called
        self._env_index = np.arange(n)

        # Cached result of all four moves on the current boards. It gives the
        # legal-move mask for free and lets step() reuse the chosen move.
        self._next = np.zeros((NUM_ACTIONS, n, SIZE, SIZE), dtype=np.int8)
        self._next_score = np.zeros((NUM_ACTIONS, n), dtype=np.int64)
        self._next_log = np.zeros((NUM_ACTIONS, n), dtype=np.int64)
        self._changed = np.zeros((NUM_ACTIONS, n), dtype=bool)

    # -- public API -----------------------------------------------------------
    def reset(self, seed=None):
        """Start every game again. Returns ``(observation, info)``."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_envs(self._env_index)
        return self.boards.copy(), {"legal_mask": self.legal_mask()}

    def step(self, actions):
        """Play one move in every game.

        ``actions`` is an int array of shape (num_envs,) with values 0-3.

        Returns ``(observation, reward, terminated, truncated, info)``:

        * observation - (N, 4, 4) int8 exponents (after auto-reset, if any)
        * reward      - (N,) float32
        * terminated  - (N,) bool, the game was lost on this move
        * truncated   - (N,) bool, cut off by ``max_invalid_streak``
        * info        - dict of arrays:
            "legal_mask"     (N, 4) legal actions for the returned observation
            "valid"          (N,)   whether the chosen action changed the board
            "score_gain"     (N,)   game points earned by this move
            "final_score", "final_max_tile", "final_length", "final_won"
                             (N,)   episode results, meaningful only where
                                    terminated or truncated is True
        """
        actions = np.asarray(actions, dtype=np.int64).reshape(self.num_envs)
        if actions.min() < 0 or actions.max() >= NUM_ACTIONS:
            raise ValueError("actions must be integers in [0, 3]")
        if self.finished.any():
            raise RuntimeError("step() called on a finished game; call reset()")

        env = self._env_index
        valid = self._changed[actions, env]
        if self.invalid_move == "error" and not valid.all():
            bad = int(np.flatnonzero(~valid)[0])
            raise ValueError(
                f"invalid action {ACTION_NAMES[actions[bad]]!r} in env {bad}; "
                "mask actions with info['legal_mask'] or use invalid_move='penalty'"
            )

        score_gain = np.where(valid, self._next_score[actions, env], 0)
        log_gain = np.where(valid, self._next_log[actions, env], 0)
        empty_before = (self.boards == 0).sum(axis=(1, 2))

        # Apply the move, then spawn a tile in every game that actually moved.
        self.boards[valid] = self._next[actions, env][valid]
        self._spawn(np.flatnonzero(valid))
        self.scores += score_gain
        self.lengths += 1
        self.invalid_streak = np.where(valid, 0, self.invalid_streak + 1)
        self._refresh_cache(env)

        terminated = ~self._changed.any(axis=0)
        truncated = np.zeros(self.num_envs, dtype=bool)
        if self.invalid_move == "penalty":
            truncated = ~terminated & (self.invalid_streak >= self.max_invalid_streak)
        done = terminated | truncated

        reward = self._reward(valid, score_gain, log_gain, empty_before, terminated)

        max_exponent = self.boards.max(axis=(1, 2)).astype(np.int64)
        info = {
            "valid": valid,
            "score_gain": score_gain,
            "final_score": np.where(done, self.scores, 0),
            "final_max_tile": np.where(done, 1 << max_exponent, 0),
            "final_length": np.where(done, self.lengths, 0),
            "final_won": done & (max_exponent >= WIN_EXPONENT),
        }

        self.finished = done.copy()
        if self.auto_reset and done.any():
            self._reset_envs(np.flatnonzero(done))

        info["legal_mask"] = self.legal_mask()
        return self.boards.copy(), reward, terminated, truncated, info

    def legal_mask(self):
        """Boolean array (N, 4): which actions change each current board."""
        return self._changed.T.copy()

    def max_tiles(self):
        """Largest tile value currently on each board."""
        return 1 << self.boards.max(axis=(1, 2)).astype(np.int64)

    def set_boards(self, boards):
        """Overwrite the boards (exponents). Meant for tests and debugging."""
        boards = np.asarray(boards, dtype=np.int8).reshape(self.num_envs, SIZE, SIZE)
        self.boards[:] = boards
        self.finished[:] = False
        self.invalid_streak[:] = 0
        self._refresh_cache(self._env_index)

    # -- internals ------------------------------------------------------------
    def _reward(self, valid, score_gain, log_gain, empty_before, terminated):
        if self.reward_mode == "score":
            reward = score_gain.astype(np.float32)
        else:
            reward = log_gain.astype(np.float32)
            if self.reward_mode == "shaped":
                empty_after = (self.boards == 0).sum(axis=(1, 2))
                phi_before = self.shaping_weight * empty_before
                phi_after = self.shaping_weight * empty_after * ~terminated
                reward = reward + (self.gamma * phi_after - phi_before).astype(np.float32)
        reward = np.where(valid, reward, -self.invalid_penalty)
        reward = reward - self.loss_penalty * terminated
        return reward.astype(np.float32)

    def _spawn(self, envs):
        """Add one random tile (2 w.p. 0.9, 4 w.p. 0.1) to each listed game."""
        if len(envs) == 0:
            return
        flat = self.boards.reshape(self.num_envs, SIZE * SIZE)   # view, not copy
        # Give every cell a random key, rule out occupied cells, take the max:
        # this picks one empty cell uniformly at random per game.
        keys = self.rng.random((len(envs), SIZE * SIZE))
        keys[flat[envs] != 0] = -1.0
        cells = keys.argmax(axis=1)
        is_four = self.rng.random(len(envs)) < FOUR_TILE_PROBABILITY
        flat[envs, cells] = np.where(is_four, 2, 1)

    def _reset_envs(self, envs):
        self.boards[envs] = 0
        self.scores[envs] = 0
        self.lengths[envs] = 0
        self.invalid_streak[envs] = 0
        self.finished[envs] = False
        self._spawn(envs)        # a new game starts with two tiles
        self._spawn(envs)
        self._refresh_cache(envs)

    def _refresh_cache(self, envs):
        boards = self.boards[envs]
        for action in range(NUM_ACTIONS):
            new, score, log = move_boards(boards, action)
            self._next[action, envs] = new
            self._next_score[action, envs] = score
            self._next_log[action, envs] = log
            self._changed[action, envs] = (new != boards).any(axis=(1, 2))


# -----------------------------------------------------------------------------
# Single-game environment
# -----------------------------------------------------------------------------
class Game2048:
    """One game of 2048 with a Gymnasium-style interface.

    Takes the same keyword arguments as ``Vec2048`` (reward_mode, invalid_move,
    ...). The game does not restart by itself: call ``reset`` after it ends.

        env = Game2048(reward_mode="log")
        board, info = env.reset(seed=123)
        done = False
        while not done:
            action = choose(board, info["legal_mask"])
            board, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
    """

    def __init__(self, **kwargs):
        kwargs["num_envs"] = 1
        kwargs["auto_reset"] = False
        self._vec = Vec2048(**kwargs)

    def reset(self, seed=None):
        boards, info = self._vec.reset(seed=seed)
        return boards[0], {"legal_mask": info["legal_mask"][0]}

    def step(self, action):
        boards, reward, terminated, truncated, info = self._vec.step([action])
        info = {key: value[0] for key, value in info.items()}
        info["score"] = self.score
        info["max_tile"] = self.max_tile
        return boards[0], float(reward[0]), bool(terminated[0]), bool(truncated[0]), info

    def set_board(self, board):
        """Overwrite the board (exponents). Meant for tests and debugging."""
        self._vec.set_boards(np.asarray(board)[None])

    def legal_mask(self):
        return self._vec.legal_mask()[0]

    def render(self):
        return render_text(self.board)

    @property
    def board(self):
        return self._vec.boards[0].copy()

    @property
    def score(self):
        return int(self._vec.scores[0])

    @property
    def max_tile(self):
        return int(self._vec.max_tiles()[0])

    @property
    def won(self):
        return self.max_tile >= 1 << WIN_EXPONENT


# -----------------------------------------------------------------------------
# Demo: random legal play and a speed check
# -----------------------------------------------------------------------------
def random_legal_actions(legal_mask, rng):
    """Pick one legal action uniformly at random for each row of the mask."""
    keys = rng.random(legal_mask.shape)
    keys[~legal_mask] = -1.0
    return keys.argmax(axis=1)


if __name__ == "__main__":
    import time

    game = Game2048()
    board, info = game.reset(seed=0)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        action = random_legal_actions(info["legal_mask"][None], rng)[0]
        board, _, terminated, truncated, info = game.step(action)
        done = terminated or truncated
    print("One random game:")
    print(game.render())
    print(f"score {game.score}, max tile {game.max_tile}\n")

    for num_envs in (1, 16, 256):
        env = Vec2048(num_envs=num_envs, seed=0)
        _, info = env.reset()
        steps = 2000
        start = time.perf_counter()
        for _ in range(steps):
            _, _, _, _, info = env.step(random_legal_actions(info["legal_mask"], rng))
        rate = steps * num_envs / (time.perf_counter() - start)
        print(f"{num_envs:>4} parallel games: {rate:>10,.0f} moves per second")
