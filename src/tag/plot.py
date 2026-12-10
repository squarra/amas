import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    """Draw figures from the per-episode results.csv that tag-leaderboard writes."""
    caught, steps = defaultdict(list), defaultdict(list)
    with open("results.csv") as f:
        for row in csv.DictReader(f):
            key = row["pursuer"], row["evader"]
            caught[key].append(row["caught"] == "1")
            steps[key].append(int(row["steps"]))
    pursuers = list(dict.fromkeys(p for p, _ in caught))
    evaders = list(dict.fromkeys(e for _, e in caught))
    Path("plots").mkdir(exist_ok=True)

    rates = np.array([[np.mean(caught[p, e]) for e in evaders] for p in pursuers])
    fig, ax = plt.subplots()
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(rates.shape):
        ax.text(j, i, f"{rates[i, j]:.0%}", ha="center", va="center", color="white" if rates[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(evaders)), evaders)
    ax.set_yticks(range(len(pursuers)), pursuers)
    ax.set_xlabel("evader")
    ax.set_ylabel("pursuer")
    ax.set_title("Capture rate")
    fig.savefig("plots/capture_rate.pdf", bbox_inches="tight")

    # Survival curve: share of episodes in which the evader is still free after t steps.
    t = np.arange(max(max(s) for s in steps.values()) + 1)
    fig, axes = plt.subplots(1, len(pursuers), sharey=True, figsize=(3 * len(pursuers), 3), squeeze=False)
    for ax, p in zip(axes[0], pursuers):
        for e in evaders:
            c, s = np.array(caught[p, e]), np.array(steps[p, e])
            ax.step(t, (~c[:, None] | (s[:, None] > t)).mean(axis=0), where="post", label=e)
        ax.set_title(f"pursuer: {p}")
        ax.set_xlabel("step")
    axes[0, 0].set_ylabel("evaders still free")
    axes[0, 0].legend(title="evader")
    fig.savefig("plots/survival.pdf", bbox_inches="tight")
