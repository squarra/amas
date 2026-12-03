import argparse
from pathlib import Path

import numpy as np

from tag.arena import EVADER, MOVES, PURSUER, Arena
from tag.episode import run_episode
from tag.strategies import EVADER_STRATEGIES, PURSUER_STRATEGIES, legal_actions, nearest_distance

N_HIDDEN, N_OUT = 16, len(MOVES)
POPULATION, ELITE, SIGMA, EPISODES = 30, 6, 0.1, 10  # EPISODES = fitness evaluations per individual


def n_params(n_in: int) -> int:
    return n_in * N_HIDDEN + N_HIDDEN + N_HIDDEN * N_OUT + N_OUT


def act(theta: np.ndarray, obs: np.ndarray, rng: np.random.Generator) -> int:
    x = obs.ravel()
    w1, b1, w2, b2 = np.split(theta, np.cumsum([x.size * N_HIDDEN, N_HIDDEN, N_HIDDEN * N_OUT]))
    out = w2.reshape(N_OUT, N_HIDDEN) @ np.tanh(w1.reshape(N_HIDDEN, x.size) @ x + b1) + b2
    out[~np.isin(np.arange(N_OUT), legal_actions(obs))] = -np.inf  # never pick an illegal move
    # sample instead of argmax: a deterministic memoryless policy loops forever when no opponent is in view
    p = np.exp(out - out.max())
    return int(rng.choice(N_OUT, p=p / p.sum()))


class NeuroStrategy:
    def __init__(self, path: str):
        self.path = Path(path)
        self.theta = None

    def __call__(self, obs: np.ndarray, rng: np.random.Generator) -> int:
        if self.theta is None:
            if not self.path.exists():
                raise SystemExit(f"{self.path} not found, train first with tag-neuro")
            self.theta = np.load(self.path)
            if len(self.theta) != n_params(obs.size):
                raise SystemExit(f"{self.path} was trained with a different radius, run with the same radius")
        return act(self.theta, obs, rng)


def fitness(theta: np.ndarray, role: int, opponents: list, seed: int, args) -> float:
    total = 0
    for s in range(seed, seed + EPISODES):
        # opponent chosen by seed, so every individual in a generation faces the same matchups
        strategies = {role: lambda obs, rng: act(theta, obs, rng), 1 - role: opponents[s % len(opponents)]}
        arena = Arena(args.evaders, args.pursuers, s)
        total += run_episode(arena, strategies, args.max_steps, args.radius)
        total += min(nearest_distance(e, arena.pursuers) for e in arena.evaders)
    return total / EPISODES if role == EVADER else -total / EPISODES


def train(role: int, opponents: list, generations: int, args) -> np.ndarray:
    rng = np.random.default_rng(args.seed)
    size = n_params(Arena(args.evaders, args.pursuers, args.seed).observe(0, args.radius).size)
    pop = rng.normal(0, 0.1, (POPULATION, size))
    for gen in range(generations):
        seed = 10_000 + gen * EPISODES  # fresh seeds every generation, same seeds for every individual
        scores = [fitness(theta, role, opponents, seed, args) for theta in pop]
        order = np.argsort(scores)[::-1]
        parents = pop[order[:ELITE]]
        print(f"gen {gen + 1}/{generations}: best {scores[order[0]]:.1f}, mean {np.mean(scores):.1f}")
        children = parents[rng.integers(ELITE, size=POPULATION - ELITE)] + SIGMA * rng.standard_normal((POPULATION - ELITE, size))
        pop = np.vstack([parents, children])  # elites survive unchanged
    return pop[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evolve MLP weights with a genetic algorithm")
    parser.add_argument("role", choices=["pursuer", "evader"])
    parser.add_argument("-g", "--generations", type=int, default=30)
    parser.add_argument("-ne", "--evaders", type=int, default=1)
    parser.add_argument("-np", "--pursuers", type=int, default=3)
    parser.add_argument("-r", "--radius", type=int)
    parser.add_argument("-m", "--max-steps", type=int, default=200)
    parser.add_argument("-s", "--seed", type=int, default=0)
    args = parser.parse_args()

    role = PURSUER if args.role == "pursuer" else EVADER
    pool = EVADER_STRATEGIES if role == PURSUER else PURSUER_STRATEGIES
    theta = train(role, [s for name, s in pool.items() if name != "random"], args.generations, args)
    np.save(f"neuro_{args.role}.npy", theta)
    print(f"saved neuro_{args.role}.npy")
