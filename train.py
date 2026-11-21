import argparse
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import stable_baselines3
import sb3_contrib
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from agents.environment import TrainingEnv
from agents.model import build_model
from evaluate import evaluate, load_model, save_results

@dataclass
class Config:
    seed: int = 0
    total_steps: int = 5_000_000
    num_envs: int = 64
    rollout_steps: int = 256
    reward_mode: str = "log"
    mask_actions: bool = True
    invalid_penalty: float = 1.0
    max_invalid_streak: int = 10
    shaping_weight: float = 0.1
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 0.0003
    clip_epsilon: float = 0.2
    epochs: int = 4
    minibatch_size: int = 512
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.02
    channels: int = 64
    hidden_size: int = 256
    validation_every: int = 500_000
    checkpoint_every: int = 500_000
    validation_games: int = 100
    threads: int = 1
    device: str = "cpu"
    evaluation_device: str | None = None
    selection_metric: str = "score"
    normalize_rewards: bool = False
    final_entropy_coefficient: float | None = None

    def validate(self):
        if self.selection_metric not in ("score", "reach_2048"):
            raise ValueError("selection_metric must be score or reach_2048")
        for name in ("total_steps", "num_envs", "rollout_steps", "epochs", "minibatch_size", "channels",
                     "hidden_size", "validation_every", "checkpoint_every", "validation_games", "threads", "max_invalid_streak"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.total_steps % self.num_envs:
            raise ValueError("total_steps must be divisible by num_envs for an exact interaction budget")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must lie in [0, 1]")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0 or not 0 < self.clip_epsilon < 1:
            raise ValueError("Invalid optimizer settings")


class RunCallback(BaseCallback):
    def __init__(self, config, output, seeds):
        super().__init__()
        self.config, self.output, self.seeds = config, Path(output), seeds
        self.started = perf_counter()
        self.last_validation = self.last_checkpoint = 0

    def _on_step(self):
        return True

    def save(self, name):
        normalizer = self.model.get_vec_normalize_env()
        self.model.reward_variance = float(normalizer.ret_rms.var) if normalizer else 1.0
        self.model.save(self.output / name)
        if normalizer:
            normalizer.save(self.output / f"{name}_normalize.pkl")

    def _on_rollout_start(self):
        # Validate after an update, not halfway through collecting its games.
        self.record()
        if self.config.final_entropy_coefficient is not None:
            progress = min(self.model.num_timesteps / self.config.total_steps, 1.0)
            self.model.ent_coef = ((1 - progress) * self.config.entropy_coefficient
                                  + progress * self.config.final_entropy_coefficient)

    def _on_training_end(self):
        self.record(final=True)

    def record(self, final=False):
        steps = self.model.num_timesteps
        if steps == 0:
            return
        config = self.config
        metrics = {"steps": steps, "elapsed_seconds": perf_counter() - self.started}
        metrics.update({key.replace("train/", ""): float(value)
                        for key, value in self.model.logger.name_to_value.items()
                        if key.startswith("train/") and np.isscalar(value)})
        validate = final or steps - self.last_validation >= config.validation_every
        if validate:
            device = self.model.policy.device
            self.model.policy.to(config.evaluation_device or device)
            try:
                rows = evaluate(self.seeds, model=self.model, mask_actions=config.mask_actions,
                                invalid_penalty=config.invalid_penalty, max_invalid_streak=config.max_invalid_streak)
            finally:
                self.model.policy.to(device)
            summary = save_results(rows, self.output / f"validation_{steps}", {"split": "validation"})
            metrics["validation"] = summary
            goal = (summary["reach_rates"]["2048"], summary["mean_score"])
            score_improved = summary["mean_score"] > self.model.best_score
            goal_improved = goal > tuple(self.model.best_goal)
            self.model.best_score = max(self.model.best_score, summary["mean_score"])
            self.model.best_goal = max(tuple(self.model.best_goal), goal)
            self.model.best_validation = self.model.best_score if config.selection_metric == "score" else self.model.best_goal[1]
            if score_improved:
                self.save("best_score")
            if goal_improved:
                self.save("best_2048")
            if (score_improved if config.selection_metric == "score" else goal_improved):
                self.save("best")
            self.last_validation = steps
            print(f"steps={steps} score={summary['mean_score']:.1f} 2048={goal[0]:.1%}", flush=True)
        with (self.output / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics, allow_nan=False) + "\n")
        self.save("latest")
        if final or steps - self.last_checkpoint >= config.checkpoint_every:
            self.save(f"step_{steps}")
            self.last_checkpoint = steps


def train(config, output, validation_seeds, resume=None):
    config.validate()
    if len(validation_seeds) < config.validation_games or config.seed in validation_seeds:
        raise ValueError("Use enough validation seeds, separate from the training seed")
    validation_seeds = validation_seeds[:config.validation_games]
    output = Path(output)
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError(f"Run directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config.threads)
    env = TrainingEnv(config)
    if resume:
        model, saved = load_model(resume, config.device)
        if saved["config"] != asdict(config):
            raise ValueError("Resume requires the saved configuration")
        if model.validation_seeds != validation_seeds:
            raise ValueError("Resume requires the saved validation seeds")
        if Path(resume).resolve().parent != output.resolve():
            raise ValueError("Resume in the same run directory")
        if config.normalize_rewards:
            env = VecNormalize.load(Path(resume).with_name(Path(resume).stem + "_normalize.pkl"), env)
        model.set_env(env)
    else:
        if config.normalize_rewards:
            # The library keeps reward scaling statistics; board inputs stay unchanged.
            env = VecNormalize(env, norm_obs=False, gamma=config.gamma, clip_reward=np.inf)
        model = build_model(config, env)
        model.validation_seeds = validation_seeds
        model.best_score = model.best_validation = -float("inf")
        model.best_goal = (-1.0, -float("inf"))
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2))
    (output / "validation_seeds.json").write_text(json.dumps(validation_seeds))
    versions = {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
                "stable_baselines3": stable_baselines3.__version__, "sb3_contrib": sb3_contrib.__version__}
    (output / "versions.json").write_text(json.dumps(versions, indent=2))
    remaining = config.total_steps - model.num_timesteps
    if remaining > 0:
        model.learn(remaining, callback=RunCallback(config, output, validation_seeds),
                    reset_num_timesteps=not bool(resume), use_masking=config.mask_actions)
    env.close()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/improved/ppo.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=Path("configs/seeds.json"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    data = load_model(args.resume)[1]["config"] if args.resume else json.loads(args.config.read_text())
    for key, value in (("seed", args.seed), ("total_steps", args.steps), ("device", args.device)):
        if value is not None:
            data[key] = value
    seeds = json.loads(args.seeds.read_text())
    if set(seeds["validation"]) & set(seeds["test"]) or data.get("seed", 0) in seeds["test"]:
        parser.error("Training, validation, and test seeds must be separate")
    train(Config(**data), args.output, seeds["validation"], args.resume)


if __name__ == "__main__":
    main()
