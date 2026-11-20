import numpy as np
import torch

from .environment import one_hot


# work backwards through the rollout to estimate advantages and returns
def compute_gae(rewards, values, dones, next_value, gamma, gae_lambda):

    advantages = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)

    # stop the advantage calculation at either kind of episode boundary
    # > the environment has already reset, so its new board belongs to another game
    for t in reversed(range(len(rewards))):
        continuation = (~dones[t]).float()
        delta = rewards[t] + gamma * next_value * continuation - values[t]
        last = delta + gamma * gae_lambda * continuation * last
        advantages[t] = last
        next_value = values[t]

    return advantages, advantages + values


# scale rewards using the running standard deviation of discounted returns
# > divide without shifting so positive and negative rewards keep their signs
# > this keeps large returns from making the critic dominate the shared layers
class RewardNormalizer:

    # start the running statistics and one discounted return per game
    def __init__(self, num_envs, gamma):

        self.gamma = gamma
        self.returns = np.zeros(num_envs)
        self.count, self.mean, self.variance = 1e-4, 0.0, 1.0

    # update the return statistics and scale the current rewards
    def __call__(self, rewards, dones):

        self.returns = self.returns * self.gamma + rewards
        mean, variance, size = self.returns.mean(), self.returns.var(), len(self.returns)

        # combine this batch with the previous mean and variance
        delta, total = mean - self.mean, self.count + size
        self.variance = float((self.variance * self.count + variance * size
                               + delta ** 2 * self.count * size / total) / total)
        self.mean = float(self.mean + delta * size / total)
        self.count = total

        # clear discounted returns for games that just ended
        self.returns[dones] = 0.0

        return (rewards / np.sqrt(self.variance + 1e-8)).astype(np.float32)

    # save the running statistics with the checkpoint
    def state_dict(self):

        return {"returns": self.returns.copy(), "count": self.count,
                "mean": self.mean, "variance": self.variance}

    # restore the statistics so resumed training uses the same reward scale
    def load_state_dict(self, state):

        self.returns = state["returns"].copy()
        self.count, self.mean, self.variance = state["count"], state["mean"], state["variance"]


# collect board transitions and keep track of finished games
class Collector:

    # keep the current boards and episode returns between rollouts
    def __init__(self, env, device, normalizer=None):

        self.env = env
        self.normalizer = normalizer
        self.device = device
        self.boards, self.info = env.reset()
        self.episode_returns = np.zeros(env.num_envs)

    # sample moves from the policy and save the data needed for PPO
    @torch.no_grad()
    def collect(self, model, steps, config):

        fields = {key: [] for key in ("observations", "masks", "actions", "log_probs", "values", "rewards", "dones")}
        episodes = []
        invalid_count = 0

        # collect one transition per game at each step
        for _ in range(steps):
            observations = torch.as_tensor(one_hot(self.boards), device=self.device)
            masks = torch.as_tensor(self.info["legal_mask"], device=self.device)
            policy, values = model.policy(observations, masks if config.mask_actions else None)
            actions = policy.sample()
            boards, reward, terminated, truncated, info = self.env.step(actions.cpu().numpy())
            done = terminated | truncated
            self.episode_returns += reward  # logged returns stay in raw reward units
            if self.normalizer is not None:
                reward = self.normalizer(reward, done)
            invalid_count += int((~info["valid"]).sum())

            # record finished games before clearing their episode returns
            for i in np.flatnonzero(done):
                episodes.append({
                    "return": float(self.episode_returns[i]),
                    "score": int(info["final_score"][i]),
                    "max_tile": int(info["final_max_tile"][i]),
                    "length": int(info["final_length"][i]),
                    "won": bool(info["final_won"][i]),
                    "truncated": bool(truncated[i]),
                    })
            self.episode_returns[done] = 0

            # save the old policy probabilities and values alongside each transition
            data = (observations, masks, actions, policy.log_prob(actions), values,
                    torch.as_tensor(reward, device=self.device), torch.as_tensor(done, device=self.device))
            for key, value in zip(fields, data):
                fields[key].append(value)
            self.boards, self.info = boards, info

        # stack time steps and bootstrap from the last board of each ongoing game
        batch = {key: torch.stack(value) for key, value in fields.items()}
        _, next_value = model(torch.as_tensor(one_hot(self.boards), device=self.device))
        batch["advantages"], batch["returns"] = compute_gae(
            batch["rewards"], batch["values"], batch["dones"], next_value, config.gamma, config.gae_lambda,
            )

        # flatten time and game dimensions into one batch for the update
        return {key: value.flatten(0, 1) for key, value in batch.items()}, episodes, invalid_count


# reuse the rollout for clipped PPO updates to the actor and critic
def update(model, optimizer, batch, config):

    advantages = batch["advantages"]

    # standardize the advantages so their scale does not dominate the policy update
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    count = len(advantages)
    totals = []
    stop = False

    # reuse the rollout masks so the old and new policies allow the same moves
    # > stop early if the policy moves too far from the one that collected this batch
    for _ in range(config.epochs):
        order = torch.randperm(count, device=advantages.device)
        for indices in order.split(config.minibatch_size):
            masks = batch["masks"][indices] if config.mask_actions else None
            policy, values = model.policy(batch["observations"][indices], masks)

            # compare the new action probability with the one saved during collection
            log_ratio = policy.log_prob(batch["actions"][indices]) - batch["log_probs"][indices]
            ratio = log_ratio.exp()
            approx_kl = ((ratio - 1) - log_ratio).mean()

            # stop reusing the batch once the approximate KL exceeds the target margin
            if totals and config.target_kl and approx_kl.item() > 1.5 * config.target_kl:
                stop = True
                break

            # clip the policy objective to limit the incentive for large probability changes
            advantage = advantages[indices]
            policy_loss = -torch.minimum(ratio * advantage,
                                        ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon) * advantage).mean()

            # fit the critic to the estimated returns and reward policy entropy
            value_loss = 0.5 * (values - batch["returns"][indices]).square().mean()
            entropy = policy.entropy().mean()
            loss = policy_loss + config.value_coefficient * value_loss - config.entropy_coefficient * entropy
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite PPO loss")

            # backpropagate the combined loss and clip large gradients
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            totals.append([policy_loss.item(), value_loss.item(), entropy.item(), approx_kl.item(),
                           ((ratio - 1).abs() > config.clip_epsilon).float().mean().item(), float(grad_norm)])
        if stop:
            break

    # average the update metrics and measure how well the critic explains returns
    keys = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm")
    metrics = dict(zip(keys, np.mean(totals, axis=0).tolist()))
    variance = batch["returns"].var(unbiased=False)
    metrics["explained_variance"] = float(1 - (batch["returns"] - batch["values"]).var(unbiased=False) / variance) if variance > 1e-8 else None
    metrics["kl_early_stop"] = stop

    return metrics
