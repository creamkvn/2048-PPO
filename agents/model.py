from dataclasses import asdict
import numpy as np
from torch import nn
from sb3_contrib import MaskablePPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .environment import one_hot


# this class turns a board into features for the actor and critic
# > it is a small board encoder that the library's actor and critic share
# > the library's default image CNN is too large for a 4x4 board
class BoardFeatures(BaseFeaturesExtractor):

    # build a small CNN that turns the board into features
    def __init__(self, observation_space, channels=64, hidden_size=256):

        super().__init__(observation_space, hidden_size)

        # the default image CNN is too large for a 4x4 board
        # > two 3x3 convolutions, then one fully connected layer
        self.features = nn.Sequential(
            nn.Conv2d(16, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(channels * 16, hidden_size), nn.ReLU(),
            )

    # encode a batch of boards for the actor and critic
    def forward(self, observations):
        return self.features(observations)


# create library PPO with our network and training settings
def build_model(config, env):

    # the actor and critic share the board features, so net_arch is empty
    policy_kwargs = {
        "features_extractor_class": BoardFeatures,
        "features_extractor_kwargs": {"channels": config.channels, "hidden_size": config.hidden_size},
        "net_arch": [],
        "normalize_images": False,
        }

    # > the library gives the learning rate function the fraction of training left (1 -> 0),
    # so the learning rate goes down to 0 by the end
    # > vf_coef is halved because the library's value loss doesn't have the 1/2
    # that our config's value_coefficient was set for
    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=lambda progress: config.learning_rate * progress,
        n_steps=config.rollout_steps,
        batch_size=config.minibatch_size,
        n_epochs=config.epochs,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_epsilon,
        ent_coef=config.entropy_coefficient,
        vf_coef=config.value_coefficient / 2,
        max_grad_norm=config.max_grad_norm,
        target_kl=config.target_kl,
        seed=config.seed,
        device=config.device,
        policy_kwargs=policy_kwargs,
        )

    # save our own settings with the model so they can be read back later
    model.project_config = asdict(config)

    return model


# pick the model's most likely move, using a mask when supplied
def select_model_action(model, board, legal_mask=None):

    action, _ = model.predict(one_hot(board), deterministic=True, action_masks=legal_mask)

    return int(np.asarray(action).item())
