# Learning to play 2048 with PPO

We trained an agent to play 2048 using Proximal Policy Optimization (PPO). We tested three ways to reward moves, compared blocking invalid moves with penalizing them, and tried using search to look ahead. You can play the game yourself, watch our trained agent, or run the experiments below.

## Where to find the code

| Folder or file | What it does |
| --- | --- |
| `2048/` | Game rules in `board.py`, one game in `game.py`, parallel games in `vector_env.py`, and the play and replay windows. |
| `agents/` | The PPO network in `model.py`, its game interface in `environment.py`, the baseline agents, expectimax and critic-guided search. |
| `configs/` | Training settings and the seed lists used for comparisons. |
| `train.py`, `evaluate.py`, `replay.py` | Train an agent, measure its performance, or watch it play. |
| `analysis/` | Run experiments, compare agents, plot results and inspect how agents play. |
| `evidence/` | Saved settings and results from the completed study. |
| `tests/` | Checks for the game rules, training, replay, search and analysis. |
| `requirements.txt` | Python packages needed to run the project. |


## Setup

Open PowerShell in the project folder (the one containing `replay.py`). Use Python 3.14 with Tkinter.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The commands below call Python from the virtual environment directly. Each command creates the output folders it needs.

## Play 2048

### Play with the keyboard

```powershell
.\.venv\Scripts\python.exe 2048/game2048.py --ui
```

Use the arrow keys or WASD to move. Press R to start a new game.

## Watch an agent play

### Trained PPO agent

We included a saved model (a checkpoint) from training seed 0 with shaped reward. This command opens the replay on CPU. The agent chooses each move using its trained policy.

```powershell
.\.venv\Scripts\python.exe replay.py --checkpoint runs/study/shaped_seed0/best.zip
```

Optional replay flags: `--seed 10000 --paused` starts a specific game paused; `--speed 10 --no-animations` speeds up playback.

### Expectimax search agent

This agent uses the game rules to look three moves ahead. You can run it without a checkpoint.

```powershell
.\.venv\Scripts\python.exe replay.py --search --search-depth 3
```

In either replay, press **Space** to pause or resume, **N** to advance one move, and **R** to restart with the same seed. You can also change the speed and animations in the window.

## Train an agent

Choose a new output folder for each fresh run. The examples use CPU. If your PyTorch installation supports CUDA, replace `--device cpu` with `--device cuda`. PPO learns by playing games; expectimax is used separately during evaluation.

### Check that training works (a quick smoke test)


```powershell
.\.venv\Scripts\python.exe train.py --config configs/improved/smoke.json --seed 0 --device cpu --output runs/training_check
```

### Train with the starting settings

This runs MaskablePPO with a smaller network, log rewards and a budget of five million steps. Reward normalization is off.

```powershell
.\.venv\Scripts\python.exe train.py --config configs/log.json --seed 0 --device cpu --output runs/retrain/base_seed0
```

### Train with the included model's settings

This uses the larger network, shaped reward, reward normalization and a budget of 50,069,504 steps. A full run takes much longer on CPU. Fresh training can produce different weights and scores.

```powershell
.\.venv\Scripts\python.exe train.py --config evidence/runs/study/shaped_seed0/config.json --seed 0 --device cpu --output runs/retrain/shaped_seed0
```

### Resume a training run

```powershell
.\.venv\Scripts\python.exe train.py --resume runs/retrain/shaped_seed0/latest.zip --output runs/retrain/shaped_seed0
```

Resume in the same output folder. The trainer uses the saved settings, device, seeds and remaining budget. For runs that normalize rewards, keep `latest.zip` beside its matching `latest_normalize.pkl`.

### Compare rewards and invalid moves

Run these two commands in order. Use the same output folder, settings and seed lists for both.

```powershell
.\.venv\Scripts\python.exe -m analysis.experiments rewards --device cpu --output runs/study_new
.\.venv\Scripts\python.exe -m analysis.experiments penalty --device cpu --output runs/study_new
```

- The first command trains masked agents with score, log and shaped rewards, then selects a reward using validation scores. The second uses that reward with an invalid-move penalty. With three training seeds per setup, this gives 12 full training runs. The held-out test comes later.

- Each run saves its settings (`config.json`), package versions (`versions.json`), training log (`metrics.jsonl`), validation results and checkpoints. Use `best.zip` for the model selected on validation and `latest.zip` to resume training.

## Evaluation and analysis

The examples below use validation games. Evaluation saves one CSV row per game, a JSON summary and a record of the evaluation settings.

### Evaluate the included PPO agent

```powershell
.\.venv\Scripts\python.exe evaluate.py --checkpoint runs/study/shaped_seed0/best.zip --split validation --games 100 --device cpu --output results/validation/ppo_policy
```

### Evaluate the reference agents

This runs random, greedy, heuristic and expectimax agents on the same 100 validation seeds. Expectimax looks three moves ahead.

```powershell
foreach ($agent in "random", "greedy", "heuristic", "search") {
    .\.venv\Scripts\python.exe evaluate.py --baseline $agent --search-depth 3 --split validation --games 100 --output "results/validation/$agent"
}
```

### Evaluate search with the trained critic

This uses the trained critic to score boards two moves ahead. Looking ahead can take longer than choosing a move directly, especially on CPU.

```powershell
.\.venv\Scripts\python.exe evaluate.py --checkpoint runs/study/shaped_seed0/best.zip --critic-depth 2 --split validation --games 100 --device cpu --output results/validation/critic_d2
```

### Plot the validation results

After evaluating the agents above, plot their results together.

```powershell
.\.venv\Scripts\python.exe -m analysis.plots --evaluations results/validation/ppo_policy results/validation/critic_d2 results/validation/random results/validation/greedy results/validation/heuristic results/validation/search --output plots/validation
```

### Summarize a training study

After training the reward and penalty agents and evaluating the baselines, run the comparison and plot the results.

```powershell
.\.venv\Scripts\python.exe -m analysis.compare --runs runs/study_new --baselines results/validation --output results/study_new
.\.venv\Scripts\python.exe -m analysis.plots --study runs/study_new --output plots/study_new
```

Use the complete training logs and validation CSVs from your runs. The archives in `evidence/` contain summaries and selected files.

### Run the final test

Finish both training stages and choose the checkpoints before opening the held-out test set.

```powershell
.\.venv\Scripts\python.exe -m analysis.experiments test --device cpu --seeds runs/study_new/seeds.json --output runs/study_new
```

The test checks that all 12 runs finished. It evaluates their selected checkpoints and the random, greedy and heuristic agents on the saved test seeds. It writes each agent's results and a summary at `runs/study_new/test/comparison.json`. This step needs all 12 trained models.

The command stops if the study already has a `test` folder. Keep the final results and use validation games for further tuning.

### Compare two evaluated runs

For example, compare the included model playing directly with the same model using critic-guided search.

```powershell
.\.venv\Scripts\python.exe -m analysis.significance results/validation/critic_d2 results/validation/ppo_policy
```

Both folders must use the same game seeds. This comparison tells you how those two agents did across games. To compare training setups, use the mean and sample standard deviation across training seeds.

### Read the saved final results

Open [the saved final-study summary](evidence/runs/study/test/comparison.json) to see the held-out results without rerunning evaluation.

The repository includes a trained checkpoint, saved settings and result summaries. Some training logs, checkpoints and per-game test CSVs are available only after running the study yourself.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Append `--help` to any command to see its available options.

## Note

This repo is a cleaned up version of an old repo. For details see images in: evidence/old
