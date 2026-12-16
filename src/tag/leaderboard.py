import argparse
import csv
from pathlib import Path

import numpy as np

from tag.arena import EVADER, MAP, PURSUER, Arena
from tag.dqn import DQNAgent, usable
from tag.episode import evaluate
from tag.mlp_ga import GA_EVADER_PATH, GA_PATH, GAAgent
from tag.mlp_ga import usable as ga_usable
from tag.strategies import EVADER_STRATEGIES, PURSUER_STRATEGIES


def ci95(p: float, n: int) -> float:
    return 1.96 * np.sqrt(p * (1 - p) / n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross table: every pursuer vs every evader on the same seeds")
    parser.add_argument("-ne", "--evaders", type=int, default=1)
    parser.add_argument("-np", "--pursuers", type=int, default=2)
    parser.add_argument("-s", "--seed", type=int, default=0)
    parser.add_argument("-r", "--radius", type=int)
    parser.add_argument("-m", "--max-steps", type=int, default=200)
    parser.add_argument("-n", "--episodes", type=int, default=100)
    parser.add_argument("--grid", type=Path, help="14x14 map file (# = wall, . = free), default: the built-in map")
    args = parser.parse_args()
    grid = args.grid.read_text() if args.grid else MAP
    if Arena(grid=grid).walls.shape != Arena().walls.shape:  # the learned agents are sized to the built-in map
        parser.error("--grid must be the same size as the built-in map")

    pursuers, evaders = dict(PURSUER_STRATEGIES), dict(EVADER_STRATEGIES)
    # learned weights only work with the role and observation layout they were trained with; skip instead of crashing mid-run
    if usable(PURSUER):
        pursuers["dqn"] = DQNAgent(PURSUER)
    if usable(EVADER):
        evaders["dqn"] = DQNAgent(EVADER)
    if ga_usable(GA_PATH):
        pursuers["ga-mlp"] = GAAgent(GA_PATH)
    if ga_usable(GA_EVADER_PATH):
        evaders["ga-mlp"] = GAAgent(GA_EVADER_PATH)

    # same seed range for every cell (common random numbers), so cells are directly comparable
    rates = np.zeros((len(pursuers), len(evaders)))
    steps = rates.copy()
    episodes = [("pursuer", "evader", "seed", "caught", "steps", "seconds")]
    for i, (p_name, pursuer) in enumerate(pursuers.items()):
        for j, (e_name, evader) in enumerate(evaders.items()):
            strategies = {PURSUER: pursuer, EVADER: evader}
            caught, n_steps, seconds = evaluate(strategies, args.episodes, args.evaders, args.pursuers, args.seed, args.max_steps, args.radius, grid)
            rates[i, j], steps[i, j] = caught.mean(), n_steps.mean()
            episodes += [(p_name, e_name, args.seed + k, int(c), int(s), f"{t:.4f}") for k, (c, s, t) in enumerate(zip(caught, n_steps, seconds))]

    p_names, e_names = list(pursuers), list(evaders)
    out = [
        (
            f"Capture rate ±95% CI (mean steps). {args.pursuers} pursuers vs {args.evaders} evaders, {args.episodes} episodes, "
            f"seeds {args.seed}–{args.seed + args.episodes - 1}, radius {args.radius or 'full'}, max steps {args.max_steps}, map {args.grid or 'built-in'}\n"
        ),
        "| pursuer \\ evader | " + " | ".join(e_names) + " | mean | worst |",
        "|---" * (len(e_names) + 3) + "|",
    ]
    # rank pursuers by mean capture rate; "worst" = maximin security level
    for i in np.argsort(-rates.mean(axis=1)):
        cells = [f"{rates[i, j]:.0%}±{ci95(rates[i, j], args.episodes):.0%} ({steps[i, j]:.0f})" for j in range(len(e_names))]
        out.append(f"| {p_names[i]} | " + " | ".join(cells) + f" | {rates[i].mean():.0%} | {rates[i].min():.0%} |")

    escape = 1 - rates
    out.append("\n| evader | mean escape | worst escape |\n|---|---|---|")
    for j in np.argsort(-escape.mean(axis=0)):
        out.append(f"| {e_names[j]} | {escape[:, j].mean():.0%} | {escape[:, j].min():.0%} |")

    text = "\n".join(out)
    print(text)
    Path("results.md").write_text(text + "\n")
    with open("results.csv", "w", newline="") as f:  # one row per episode, for tag-plot
        csv.writer(f).writerows(episodes)
