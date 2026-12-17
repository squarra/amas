# Adversarial Multi-Agent Systems

Pursuit-evasion on a 14×14 grid: pursuers try to tag evaders (capture = Manhattan distance ≤ 1).

## Setup

```bash
uv sync
```

## Strategies

| Role    | Name     | Description                                        |
| ------- | -------- | -------------------------------------------------- |
| evader  | `random` | random legal move                                  |
| evader  | `greedy` | maximizes distance around walls to nearest pursuer |
| evader  | `genetic`| genetic algorithm evolves a 5-move escape plan     |
| evader  | `dqn`    | Deep Q-Network, needs `dqn_evader.pt` (see below)  |
| pursuer | `random` | random legal move                                  |
| pursuer | `greedy` | minimizes distance around walls to nearest evader  |
| pursuer | `genetic`| genetic algorithm evolves a 5-move chase plan      |
| pursuer | `dqn`    | Deep Q-Network, needs `dqn_pursuer.pt` (see below) |

## Run

```bash
uv run tag                         # watch greedy vs greedy
uv run tag -p genetic -e greedy    # pick strategies
uv run tag -p dqn -n 200           # headless: capture rate + mean steps over 200 episodes
```

```bash
uv run tag-leaderboard -n 100
uv run tag-plot                    # figures from the last leaderboard run, into plots/
```

The leaderboard ranks pursuers by mean capture rate (±95% CI per cell, mean steps in brackets)
and shows each strategy's worst-case (maximin) score. It takes the same options as `tag` below.
It writes `results.md` and `results.csv` (one row per episode, with its wall-clock seconds).
`--grid FILE` plays on another 14×14 map (`grid_rooms.txt`, `grid_pillars.txt`). `tag-plot` reads the CSV and draws
a capture-rate heatmap and survival curves (share of evaders still free after each step).

Options: `-ne/-np` number of evaders/pursuers, `-r` view radius (default: full map),
`-s` seed, `-f` fps, `-m` max steps. Esc quits.

## Training

```bash
uv run tag-train --role evader     # DQN evader vs greedy pursuers
uv run tag-train                   # DQN pursuer vs greedy evader, 2000 episodes
uv run tag-train -e neuro          # DQN pursuer vs the GA-MLP evader
uv run tag-train-ga                # GA-MLP pursuer (MLP evolved by mutation) vs greedy evader
uv run tag-train-ga --role evader -p dqn
uv run tag-train-ga --mixed --handcrafted
```

`--mixed` rotates through every opponent (all strategies, plus DQN and the saved GA-MLP if present).
`--handcrafted` feeds the MLP 13 features (walls around it, offsets to the 2 nearest opponents
and the nearest teammate) instead of the whole grid, which keeps it under 1000 weights.
Saved `ga_pursuer.pt` / `ga_evader.pt` join the leaderboard as `ga-mlp`.

Weights are not in git. Download `dqn_pursuer.pt` from "universe link" into the repo root.
A model runs with any radius (`-r`), not only the one it was trained with.

Training uses 2 pursuers by default, same as play and leaderboard.
