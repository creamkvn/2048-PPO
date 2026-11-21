import numpy as np
import torch

from .environment import move_boards, one_hot
from .search import FOUR_PROBABILITY, LEFT, RIGHT, _SHIFTS, _U, _moves, _rows, pack, transpose, unpack

# the default depth of the search is 1,
# thus it will look one move ahead
# and then evaluate the resulting board using the trained critic
DEFAULT_CRITIC_DEPTH = 1


# precompute the reward earned by each possible row move
def _gain_tables():

    # points ("score") and summed merged exponents ("log") won by sliding each row
    rows = np.arange(1 << 16)
    cells = ((rows[:, None] >> np.arange(0, 16, 4)) & 0xF).astype(np.int8)[:, None, :]
    tables = {}

    for mode, column in (("score", 1), ("log", 2)):

        # the game's own move function fills the tables, so rewards always match training
        tables[mode] = tuple(move_boards(cells, action)[column].astype(float) for action in (LEFT, RIGHT))

    return tables


# precompute the reward earned by each possible row move
_GAINS = _gain_tables()


# this class is for searching for the best move using the trained critic to evaluate the resulting boards
# > this is the search extension from our proposal (shallow expectimax + the PPO critic)
# > it looks depth moves ahead, averages over every tile that could spawn,
# and asks the PPO critic how good each position at the end of the search is,
# instead of using a hand-written rule (that's what search.py does)
# > a move's value is the same thing the critic was trained to predict:
# Q(s, a) = E[r + gamma * V(s')], and V(s') = 0 once the game is over
# > rewards use the model's reward mode and are divided by the same scale used in training,
# so the rewards and the critic's values are in the same units
class CriticSearch:

    # set up search using the model's reward scale and discount
    # the critic scores 16384 boards at a time so a deep search doesn't run out of memory
    def __init__(self, model, config, reward_normalizer=None, depth=DEFAULT_CRITIC_DEPTH, batch_size=16384):

        # basic validation of the inputs
        if depth < 1:
            raise ValueError("depth must be at least 1")

        # store the model, search depth, and batch size for later use
        self.model, self.depth, self.batch_size = model, depth, batch_size

        self.device = model.device
        self.gamma = float(config["gamma"])
        mode = config["reward_mode"]
        self.left_gain, self.right_gain = _GAINS["score" if mode == "score" else "log"]
        self.shaping = float(config["shaping_weight"]) if mode == "shaped" else 0.0
        self.loss_penalty = float(config.get("loss_penalty", 0.0))
        self.scale = (1.0 / np.sqrt(reward_normalizer["variance"] + 1e-8)
                      if config.get("normalize_rewards") else 1.0)

    # load the search settings saved with a trained model
    @classmethod
    def from_checkpoint(cls, model, checkpoint, depth=DEFAULT_CRITIC_DEPTH):
        return cls(model, checkpoint["config"], checkpoint.get("reward_normalizer"), depth)

    # return the expected val of each move on this board
    def action_values(self, board):

        # pack the board into a single integer and call the search function
        # -inf for illegal moves, otherwise the expected value of the move
        return self._action_values(np.array([pack(board)]), self.depth)[:, 0]

    # choose the move with the hihgest search value
    def select_action(self, board):
        return int(np.argmax(self.action_values(board)))

    # ask the trained critic to score boards in manageable batches
    @torch.no_grad()
    def critic(self, states):

        boards = unpack(states).reshape(-1, 4, 4)

        # ask the network about a batch at a time so search fits in memory
        values = []

        for start in range(0, len(boards), self.batch_size):
            inputs = one_hot(boards[start:start + self.batch_size])
            batch_values = self.model.policy.predict_values(torch.as_tensor(inputs, device=self.device)).flatten()
            values.append(batch_values)

        return torch.cat(values).double().cpu().numpy()

    # combine each move's reward with its expected future value
    def _action_values(self, states, depth):

        # return (4, N) values of r + gamma * V after each action

        after = _moves(states)
        legal = after != states
        values = np.full(after.shape, -np.inf)

        if legal.any():

            rows, columns = _rows(states), _rows(transpose(states))

            # compute the immediate reward for each legal move, including the shaping term
            # > the immediate reward is the sum of the
            # gains from the move minus the shaping term for empty cells

            gains = np.stack([self.left_gain[rows].sum(1), self.right_gain[rows].sum(1),
                              self.left_gain[columns].sum(1), self.right_gain[columns].sum(1)])
            
            empty = (unpack(states) == 0).sum(1)

            # shaped rewards subtract the empty-cell potential of the position moved from
            immediate = (gains - self.shaping * empty) * self.scale

            unique, inverse = np.unique(after[legal], return_inverse=True)

            values[legal] = immediate[legal] + self._spawn_values(unique, depth - 1)[inverse]

        return values

    # average over every possible new tile and empty cell
    def _spawn_values(self, after, depth):

        # average over every tile that could spawn on each board
        # > the expected value of a move is the sum of the values of all possible resulting boards,
        # weighted by the probability of each new tile appearing

        index, cell = np.nonzero(unpack(after) == 0)
        twos = after[index] | (_U(1) << _SHIFTS[cell])
        fours = after[index] | (_U(2) << _SHIFTS[cell])
        unique, inverse = np.unique(np.concatenate([twos, fours]), return_inverse=True)
        future = self._future(unique, depth)[inverse]
        expected = (1 - FOUR_PROBABILITY) * future[:len(index)] + FOUR_PROBABILITY * future[len(index):]

        return np.bincount(index, expected, len(after)) / np.bincount(index, minlength=len(after))

    # use the critic at the search limit, or keep looking ahead
    # (this is for the part of a move's value that is decided once the new tile has appeared)
    def _future(self, states, depth):

        # the part of a move's value decided once the new tile has appeared
        if depth == 0:

            # invoke the critic to score each board but only for boards that aren't finished
            finished = ~(_moves(states) != states).any(0)
            best = np.zeros(len(states))

            if (~finished).any(): best[~finished] = self.critic(states[~finished])

        # else keep looking ahead, recursively calling _action_values to get the best value of each board
        else:
            best = self._action_values(states, depth).max(0)
            finished = ~np.isfinite(best)

        # discount the future value (plus the empty-cell bonus for shaped rewards),
        # finished games get the loss penalty instead
        # (the averaging over new tiles happens back in _spawn_values)
        empty = (unpack(states) == 0).sum(1)
        live = self.gamma * (self.shaping * empty * self.scale + best)

        return np.where(finished, -self.loss_penalty * self.scale, live)
