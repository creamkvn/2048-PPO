import sys
from pathlib import Path

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

# expose the game modules from the numeric 2048 folder
GAME_DIR = Path(__file__).resolve().parents[1] / "2048"
if str(GAME_DIR) not in sys.path:
    sys.path.insert(0, str(GAME_DIR))

# import the game parts directly; we do not need the launcher here
# since we are not running the game as a standalone program
from board import move_boards  # noqa: E402
from game import Game2048  # noqa: E402
from observations import one_hot  # noqa: E402
from vector_env import Vec2048  # noqa: E402


# wrapper for the library's vectorized environment interface
# > Stable-Baselines3 trains on a VecEnv, which is many games stepped together
# > VecEnv has 8 required methods: reset, step_async, step_wait, get_attr,
# set_attr, env_method, env_is_wrapped, and close
# > if any of them is missing, the library can't create the environment,
# so some of them are kept even when we don't need them to do anything (idk why its just like that)
# > action_masks isn't required by VecEnv, MaskablePPO looks for it to find the legal moves
class TrainingEnv(VecEnv):
    
    # connect our batch of games to the library environment interface
    def __init__(self, config):
        self.game = Vec2048(
            config.num_envs, 
            reward_mode=config.reward_mode,
            invalid_move="error" if config.mask_actions else "penalty",
            invalid_penalty=config.invalid_penalty, 
            max_invalid_streak=config.max_invalid_streak,
            shaping_weight=config.shaping_weight, 
            gamma=config.gamma, seed=config.seed
            )
        
        self.render_mode = None

        # the library expects a gymnasium-style observation space and action space
        super().__init__(config.num_envs, spaces.Box(0, 1, (16, 4, 4), np.float32), spaces.Discrete(4))

    # start fresh games and return their encoded boards
    # (required by VecEnv: the library calls this once before training starts)
    def reset(self):

        boards, _ = self.game.reset(seed=self._seeds[0])

        self._reset_seeds()

        return one_hot(boards)

    # store the actions until the library asks for the next step
    # (required by VecEnv: a step is split in two, step_async sends the actions
    # and step_wait gets the results, our games are fast so we just store them here)
    def step_async(self, actions):
        self.actions = actions

    # play the stored actions and include results for games that ended
    # (required by VecEnv: returns boards, rewards, dones, and one info dict per game)
    # > our games restart on their own, so the board we return is already the new game,
    # the VecEnv format puts the last board of the finished game in "terminal_observation"
    # (MaskablePPO only reads it for time limits, which we don't have)
    def step_wait(self):

        boards, rewards, terminated, truncated, result = self.game.step(self.actions)
        done = terminated | truncated
        infos = []

        # for each game, return whether it ended and the final score if it did
        for i in range(self.num_envs):

            info = {"valid": bool(result["valid"][i])}

            if done[i]:

                info.update({key: result[key][i].item() for key in
                             ("final_score", "final_max_tile", "final_length", "final_won")})
                info["terminal_observation"] = one_hot(result["final_observation"][i])
                # repeated invalid moves end a game; they are not a time limit
                info["TimeLimit.truncated"] = False
                info["invalid_streak_end"] = bool(truncated[i])

            infos.append(info)
        return one_hot(boards), rewards, done, infos

    # expose an environment setting through the library interface
    # (required by VecEnv: returns one value per game, MaskablePPO uses it
    # to check that action_masks exists)
    def get_attr(self, name, indices=None):
        value = getattr(self, name) if hasattr(self, name) else getattr(self.game, name)
        return [value for _ in self._get_indices(indices)]

    # reject changes that should be made before training starts
    # (required by VecEnv, but training never calls it, all settings come from the config)
    def set_attr(self, name, value, indices=None):
        raise NotImplementedError("Configure the games before training")

    # return legal-move masks for the requested games
    # (required by VecEnv: the library calls a method on each game through this,
    # the only one it asks for is env_method("action_masks"), once per step)
    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name != "action_masks":
            raise AttributeError(method_name)
        masks = self.game.legal_mask()
        return [masks[i] for i in self._get_indices(indices)]

    # return the legal moves for every game
    # (not required by VecEnv, MaskablePPO only checks that this exists before using masks)
    def action_masks(self):
        return self.game.legal_mask()

    # tell the library these individual games have no wrappers
    # this is used to check for a Monitor wrapper (by VecMonitor and evaluate_policy), which we don't use
    # (required by VecEnv, so it stays even though the answer is always False)
    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    # finish without cleanup; these games hold no external resources
    # train.py calls this when training ends, but we don't need to do anything
    # (required by VecEnv, so it stays as an empty method)
    def close(self):
        pass
