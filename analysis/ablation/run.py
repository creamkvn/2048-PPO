"""Run a saved ablation setting with the library trainer."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from train import Config, train

# Runs through the 50 M batches
LARGE_BATCH = {"total_steps": 50_000_000, "num_envs": 2048, "rollout_steps": 64, "minibatch_size": 8192}
NORMALIZED = {**LARGE_BATCH, "normalize_rewards": True}
LONG_HORIZON = {**NORMALIZED, "gamma": 0.997}
PRESETS = {
    "A_origcfg_norm": {"normalize_rewards": True},
    "B_bigenv": LARGE_BATCH,
    "C_bigenv_norm": NORMALIZED,
    "D_norm_g997": LONG_HORIZON,
    "E_wide": {**LONG_HORIZON, "channels": 128, "hidden_size": 512},
    "F_entdecay": LONG_HORIZON,
    "G_g999": {**NORMALIZED, "gamma": 0.999},
    "H_score": {**LONG_HORIZON, "reward_mode": "score"},
}
FINAL_ENTROPY = {"F_entdecay": 0.0005}

# Run the ablation setting with the library trainer
def run(name, output, **changes):
    base = Config(**json.loads(Path("configs/improvement/log.json").read_text()))
    config = replace(base, **{**PRESETS[name], **changes})
    if name in FINAL_ENTROPY:
        config = replace(config, final_entropy_coefficient=FINAL_ENTROPY[name])
    seeds = json.loads(Path("configs/seeds.json").read_text())["validation"]
    return train(config, Path(output) / name, seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=PRESETS)
    parser.add_argument("--output", type=Path, default=Path("runs/ablation"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.name, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
