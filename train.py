import argparse
import json
import platform
import random
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agents.environment import Vec2048
from agents.model import ActorCritic
from agents.ppo import Collector, RewardNormalizer, update
from evaluate import evaluate, save_results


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


def seed_everything(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_checkpoint(path, model, optimizer, collector, config, steps, updates, best, elapsed,
                    validation_seeds=None, best_goal=None, best_score=None):
    env = collector.env
    state = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": asdict(config),
        "steps": steps, "updates": updates, "best_validation": best, "elapsed_seconds": elapsed,
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "env_rng": env.rng.bit_generator.state,
        "environment": {key: getattr(env, key).copy() for key in ("boards", "scores", "lengths", "invalid_streak", "finished")},
        "episode_returns": collector.episode_returns.copy(),
        "reward_normalizer": collector.normalizer.state_dict() if collector.normalizer is not None else None,
        "validation_seeds": validation_seeds,
        "best_goal": best_goal,
        "best_score": best_score,
    }
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def restore(checkpoint, model, optimizer, collector):
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    env = collector.env
    for key, value in checkpoint["environment"].items():
        getattr(env, key)[:] = value
    env.rng.bit_generator.state = checkpoint["env_rng"]
    env._refresh_cache(env._env_index)
    collector.boards = env.boards.copy()
    collector.info = {"legal_mask": env.legal_mask()}
    collector.episode_returns[:] = checkpoint["episode_returns"]
    if collector.normalizer is not None:
        collector.normalizer.load_state_dict(checkpoint["reward_normalizer"])
    random.setstate(checkpoint["python_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    torch.set_rng_state(checkpoint["torch_rng"].cpu())
    if checkpoint["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])


def train(config, output, validation_seeds, resume=None):
    config.validate()
    if len(validation_seeds) < config.validation_games:
        raise ValueError("Not enough saved validation seeds")
    validation_seeds = validation_seeds[:config.validation_games]
    if config.seed in validation_seeds:
        raise ValueError("Training and validation seeds must be separate")
    output = Path(output)
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError(f"Run directory is not empty: {output}; use --resume or a new output")
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed, config.threads)
    model = ActorCritic(config.channels, config.hidden_size).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)
    env = Vec2048(config.num_envs, seed=config.seed, reward_mode=config.reward_mode,
                  invalid_move="error" if config.mask_actions else "penalty",
                  invalid_penalty=config.invalid_penalty, max_invalid_streak=config.max_invalid_streak,
                  shaping_weight=config.shaping_weight, gamma=config.gamma)
    normalizer = RewardNormalizer(config.num_envs, config.gamma) if config.normalize_rewards else None
    collector = Collector(env, config.device, normalizer)
    steps = updates = 0
    best = -float("inf")
    best_score = -float("inf")
    best_goal = (-1.0, -float("inf"))
    prior_elapsed = 0.0
    if resume:
        if Path(resume).resolve().parent != output.resolve():
            raise ValueError("Resume in the original run directory to preserve its best checkpoint and logs")
        checkpoint = torch.load(resume, map_location=config.device, weights_only=False)
        if asdict(Config(**checkpoint["config"])) != asdict(config):
            raise ValueError("Resume requires the original configuration and interaction budget")
        if checkpoint.get("validation_seeds") is not None and checkpoint["validation_seeds"] != validation_seeds:
            raise ValueError("Resume requires the original validation seeds")
        metrics_path = output / "metrics.jsonl"
        if metrics_path.exists():
            logged_steps = [json.loads(line)["steps"] for line in metrics_path.read_text().splitlines()]
            if logged_steps and max(logged_steps) > checkpoint["steps"]:
                raise ValueError("Run logs are ahead of this checkpoint; resume from latest.pt")
        restore(checkpoint, model, optimizer, collector)
        steps, updates, best = checkpoint["steps"], checkpoint["updates"], checkpoint["best_validation"]
        best_score = checkpoint.get("best_score")
        best_score = best if best_score is None else best_score
        saved_goal = checkpoint.get("best_goal")
        if saved_goal is not None:
            best_goal = tuple(saved_goal)
        prior_elapsed = checkpoint["elapsed_seconds"]
        saved_seeds = output / "validation_seeds.json"
        if saved_seeds.exists() and json.loads(saved_seeds.read_text()) != validation_seeds:
            raise ValueError("Resume requires the original validation seeds")
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    (output / "validation_seeds.json").write_text(json.dumps(validation_seeds), encoding="utf-8")
    versions = {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
                "device": config.device, "cuda": torch.version.cuda, "platform": platform.platform()}
    (output / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    start = perf_counter()
    next_validation = (steps // config.validation_every + 1) * config.validation_every
    next_checkpoint = (steps // config.checkpoint_every + 1) * config.checkpoint_every

    def checkpoint_at(name):
        save_checkpoint(output / name, model, optimizer, collector, config, steps, updates, best,
                        prior_elapsed + perf_counter() - start, validation_seeds, best_goal, best_score)

    # Plan:
    # Collect and update on training games, then validate on separate seeds.
    # Keep both score and 2048 winners, using score to break equal win rates.
    while steps < config.total_steps:
        learning_rate = config.learning_rate * (1 - steps / config.total_steps)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        rollout_steps = min(config.rollout_steps, (config.total_steps - steps) // config.num_envs)
        batch, episodes, invalid = collector.collect(model, rollout_steps, config)
        metrics = update(model, optimizer, batch, config)
        steps += rollout_steps * config.num_envs
        updates += 1
        metrics.update({"steps": steps, "update": updates, "learning_rate": learning_rate,
                        "episodes": len(episodes), "invalid_action_rate": invalid / (rollout_steps * config.num_envs)})
        for key in ("return", "score", "length", "won", "truncated"):
            metrics[f"mean_{key}"] = float(np.mean([episode[key] for episode in episodes])) if episodes else None
        metrics["max_tile_counts"] = {str(tile): sum(episode["max_tile"] == tile for episode in episodes)
                                       for tile in sorted({episode["max_tile"] for episode in episodes})}
        if steps >= next_validation or steps == config.total_steps:
            model.eval()
            evaluation_model = model
            if config.evaluation_device and torch.device(config.evaluation_device) != next(model.parameters()).device:
                evaluation_model = deepcopy(model).to(config.evaluation_device)
            rows = evaluate(validation_seeds, model=evaluation_model, mask_actions=config.mask_actions,
                            invalid_penalty=config.invalid_penalty, max_invalid_streak=config.max_invalid_streak)
            summary = save_results(rows, output / f"validation_{steps}",
                                   {"split": "validation", "mask_actions": config.mask_actions,
                                    "device": str(next(evaluation_model.parameters()).device)})
            metrics["validation"] = summary
            goal = (summary["reach_rates"]["2048"], summary["mean_score"])
            improved_score = summary["mean_score"] > best_score
            improved_goal = goal > best_goal
            best_score = max(best_score, summary["mean_score"])
            best_goal = max(best_goal, goal)
            best = best_score if config.selection_metric == "score" else best_goal[1]
            if improved_score:
                checkpoint_at("best_score.pt")
            if improved_goal:
                checkpoint_at("best_2048.pt")
            improved_selection = improved_score if config.selection_metric == "score" else improved_goal
            if improved_selection:
                checkpoint_at("best.pt")
            del evaluation_model
            model.train()
            next_validation = (steps // config.validation_every + 1) * config.validation_every
        metrics["elapsed_seconds"] = prior_elapsed + perf_counter() - start
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics, allow_nan=False) + "\n")
        checkpoint_at("latest.pt")
        if steps >= next_checkpoint or steps == config.total_steps:
            checkpoint_at(f"step_{steps}.pt")
            next_checkpoint = (steps // config.checkpoint_every + 1) * config.checkpoint_every
        if updates == 1 or updates % 10 == 0 or "validation" in metrics:
            print(f"steps={steps} score={metrics['mean_score']} entropy={metrics['entropy']:.3f} best_validation={best:.1f} best_2048={max(0, best_goal[0]):.1%}", flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/log.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=Path("configs/seeds.json"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    data = torch.load(args.resume, map_location="cpu", weights_only=False)["config"] if args.resume else json.loads(args.config.read_text())
    for key, value in (("seed", args.seed), ("total_steps", args.steps), ("device", args.device)):
        if value is not None:
            data[key] = value
    seeds = json.loads(args.seeds.read_text())
    if set(seeds["validation"]) & set(seeds["test"]):
        parser.error("Validation and test seed lists overlap")
    if data.get("seed", 0) in seeds["test"]:
        parser.error("Training seed overlaps held-out test seeds")
    train(Config(**data), args.output, seeds["validation"], args.resume)


if __name__ == "__main__":
    main()
