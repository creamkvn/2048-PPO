import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


# turn a board into shared features for the actor and critic
# > the actor scores the four moves, and the critic estimates the board value
class ActorCritic(nn.Module):

    # build the board encoder and separate policy and value heads
    def __init__(self, channels=64, hidden_size=256):

        super().__init__()

        # two 3x3 convolutions, then one fully connected layer
        self.features = nn.Sequential(
            nn.Conv2d(16, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(channels * 16, hidden_size), nn.ReLU(),
            )

        # both heads read the same board features
        self.actor = nn.Linear(hidden_size, 4)
        self.critic = nn.Linear(hidden_size, 1)

        # initialize the shared layers before setting the heads to their own scales
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(layer.weight, np.sqrt(2))
                nn.init.zeros_(layer.bias)

        # keep the initial action logits small so the policy starts close to uniform
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.orthogonal_(self.critic.weight, 1.0)

    # encode a batch of boards and return action logits and board values
    def forward(self, observations):

        features = self.features(observations)

        return self.actor(features), self.critic(features).squeeze(-1)

    # build the action distribution, using a legal move mask when supplied
    def policy(self, observations, legal_mask=None):

        logits, values = self(observations)

        # give illegal moves negligible probability
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask, torch.finfo(logits.dtype).min)

        return Categorical(logits=logits), values
