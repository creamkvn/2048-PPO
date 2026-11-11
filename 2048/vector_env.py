import numpy as np

from board import move_boards
from constants import (
    ACTION_NAMES, FOUR_TILE_PROBABILITY, INVALID_MOVE_MODES, NUM_ACTIONS,
    REWARD_MODES, SIZE, WIN_EXPONENT,
)


class Vec2048:
    """N independent games of 2048 stepped together."""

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
        if self.num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.reward_mode = reward_mode
        self.invalid_move = invalid_move
        self.invalid_penalty = float(invalid_penalty)
        self.max_invalid_streak = int(max_invalid_streak)
        if self.max_invalid_streak < 1:
            raise ValueError("max_invalid_streak must be positive")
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

        self._next = np.zeros((NUM_ACTIONS, n, SIZE, SIZE), dtype=np.int8)
        self._next_score = np.zeros((NUM_ACTIONS, n), dtype=np.int64)
        self._next_log = np.zeros((NUM_ACTIONS, n), dtype=np.int64)
        self._changed = np.zeros((NUM_ACTIONS, n), dtype=bool)

    def reset(self, seed=None):
        """Start every game again. Returns ``(observation, info)``."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_envs(self._env_index)
        return self.boards.copy(), {"legal_mask": self.legal_mask()}

    def step(self, actions):
        """Play one move in every game."""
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

        reward = self._reward(valid, score_gain, log_gain, empty_before, terminated, done)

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
        if done.any():
            info["final_observation"] = self.boards.copy()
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

    def _reward(self, valid, score_gain, log_gain, empty_before, terminated, done):
        if self.reward_mode == "score":
            reward = score_gain.astype(np.float32)
        else:
            reward = log_gain.astype(np.float32)
        reward = np.where(valid, reward, -self.invalid_penalty)
        if self.reward_mode == "shaped":
            empty_after = (self.boards == 0).sum(axis=(1, 2))
            phi_before = self.shaping_weight * empty_before
            phi_after = self.shaping_weight * empty_after * ~done
            reward = reward + (self.gamma * phi_after - phi_before).astype(np.float32)
        reward = reward - self.loss_penalty * terminated
        return reward.astype(np.float32)

    def _spawn(self, envs):
        """Add one random tile (2 w.p. 0.9, 4 w.p. 0.1) to each listed game."""
        if len(envs) == 0:
            return
        flat = self.boards.reshape(self.num_envs, SIZE * SIZE)   # view, not copy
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
