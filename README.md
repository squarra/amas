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
| evader  | `greedy` | maximizes distance to nearest visible pursuer      |
| evader  | `genetic`| genetic algorithm evolves a 5-move escape plan     |
| evader  | `dqn`    | Deep Q-Network, needs `dqn_evader.pt` (see below)  |
| pursuer | `random` | random legal move                                  |
| pursuer | `greedy` | minimizes distance to nearest visible evader       |
| pursuer | `astar`  | A* to the nearest visible evader                   |
| pursuer | `genetic`| genetic algorithm evolves a 5-move chase plan      |
| pursuer | `dqn`    | Deep Q-Network, needs `dqn_pursuer.pt` (see below) |

## Run

```bash
uv run tag                         # watch greedy vs greedy
uv run tag -p astar -e greedy      # pick strategies
uv run tag -p dqn -n 200           # headless: capture rate + mean steps over 200 episodes
```

```bash
uv run tag-leaderboard -n 100
uv run tag-plot                    # figures from the last leaderboard run, into plots/
```

The leaderboard ranks pursuers by mean capture rate (±95% CI per cell, mean steps in brackets)
and shows each strategy's worst-case (maximin) score. It takes the same options as `tag` below.
It writes `results.md` and `results.csv` (one row per episode). `tag-plot` reads the CSV and draws
a capture-rate heatmap and survival curves (share of evaders still free after each step).

Options: `-ne/-np` number of evaders/pursuers, `-r` view radius (default: full map),
`-s` seed, `-f` fps, `-m` max steps. Esc quits.

## Training

```bash
uv run tag-train --role evader     # DQN evader vs greedy pursuers
uv run tag-train                   # DQN pursuer vs greedy evader, 2000 episodes
```

Weights are not in git. Download `dqn_pursuer.pt` from "universe link" into the repo root.
A model runs with any radius (`-r`), not only the one it was trained with.

Training uses 2 pursuers by default, same as play and leaderboard.
