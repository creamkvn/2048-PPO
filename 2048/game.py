import numpy as np

from constants import WIN_EXPONENT
from observations import render_text
from vector_env import Vec2048


class Game2048:
    """One game of 2048 with a Gymnasium-style interface."""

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
