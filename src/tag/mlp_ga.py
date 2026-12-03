"""Neuroevolution: a genetic algorithm that evolves the weights of an MLP.

Same steps as `genetic()` in strategies.py, but:
- chromosome = all MLP weights (instead of 5 moves)
- fitness    = play full games with that MLP (instead of simulating 5 moves)
- the GA runs once during training; in the game the best MLP just picks one move per step
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from tag.arena import EVADER, MOVES, OPPONENTS, Arena
from tag.strategies import EVADER_STRATEGIES, legal_actions, random_strategy

GA_PATH = "ga_pursuer.pt"


class MLP(nn.Module):
    """Multi-Layer Perceptron: flatten the 3 x size x size grid, then fully connected layers -> one score per move."""

    def __init__(self, size: int, hidden: tuple[int, ...] = (32,)):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        in_features = 3 * size * size  # walls, teammates, opponents
        for h in hidden:
            layers += [nn.Linear(in_features, h), nn.ReLU()]
            in_features = h
        layers.append(nn.Linear(in_features, len(MOVES)))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.float())


def legal_mask(obs: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(MOVES), dtype=bool)
    mask[legal_actions(obs)] = True
    return mask


def choose_move(net: MLP, obs: np.ndarray, rng: np.random.Generator) -> int:
    """obs -> MLP -> 5 scores -> best legal move."""
    if not obs[OPPONENTS].any():
        return random_strategy(obs, rng)  # no evader in view: explore randomly, like greedy and astar do
    with torch.no_grad():
        scores = net(torch.from_numpy(obs[None]))[0]
    scores[~torch.from_numpy(legal_mask(obs))] = float("-inf")  # never walk into a wall
    return int(scores.argmax())


def play(net: MLP, evader_strategy, seed: int, n_pursuers: int, max_steps: int, radius: int) -> float:
    """One full game. All pursuers use the same MLP. Returns the score of this game."""
    arena = Arena(1, n_pursuers, seed)
    steps = 0
    total_distance = 0
    while not arena.caught() and steps < max_steps:
        actions = []
        for i, role in enumerate(arena.roles):
            obs = arena.observe(i, radius)
            if role == EVADER:
                actions.append(evader_strategy(obs, arena.rng))
            else:
                actions.append(choose_move(net, obs, arena.rng))  # MLP decides ONE move for this step
        arena.step(actions)
        steps += 1
        total_distance += min(np.abs(p - arena.evaders[0]).sum() for p in arena.pursuers)

    if arena.caught():
        return 100 + (max_steps - steps)  # caught: 100 points + bonus for being fast
    # not caught: the closer the pursuers stayed to the evader during the game, the better
    return -total_distance / steps


def train(
    evader_strategy,
    p_size: int = 30,  # size of population (how many MLPs)
    generations: int = 40,  # how many generations will be created
    games: int = 8,  # how many games each MLP plays to get its fitness
    mutation: float = 0.05,  # probability that one weight is mutated
    sigma: float = 0.1,  # how big a mutation is (size of the random noise)
    elites: int = 2,  # best MLPs copied unchanged into the next generation
    hidden: tuple[int, ...] = (32,),
    n_pursuers: int = 3,
    max_steps: int = 100,
    radius: int = 3,
    seed: int = 0,
) -> MLP:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    size = 2 * radius + 1
    net = MLP(size, hidden)  # one MLP "body"; we swap different weights (chromosomes) into it
    c_length = len(parameters_to_vector(net.parameters()))  # length of chromosome = number of weights
    print(f"chromosome length (number of weights): {c_length}")

    # 1: Generating random population: p_size MLPs, each a vector of c_length random weights
    population = [parameters_to_vector(MLP(size, hidden).parameters()).detach() for _ in range(p_size)]

    # 2: Fitness of one chromosome = put its weights in the MLP and let it play `games` full games
    def fitness(chromosome: torch.Tensor, gen: int) -> float:
        vector_to_parameters(chromosome, net.parameters())
        # every MLP of the same generation plays the SAME maps (fair), maps change every generation
        return float(np.mean([play(net, evader_strategy, seed + gen * games + g, n_pursuers, max_steps, radius) for g in range(games)]))

    def select_parent(scores, population):
        candidates = rng.choice(p_size, size=3, replace=False)
        winner = max(candidates, key=lambda candidate_index: scores[candidate_index])
        return population[winner]

    for generation in range(generations):
        # PART 1: every MLP plays its games (no GA here)
        scores = [fitness(chromosome, generation) for chromosome in population]

        # PART 2: GA (only after ALL MLPs have played)
        new_population = []

        # Keep the best MLPs (elitism)
        order = np.argsort(scores)[::-1]
        for index in order[:elites]:
            new_population.append(population[index].clone())

        # Create the remaining children
        while len(new_population) < p_size:
            parent1 = select_parent(scores, population)  # from the OLD population
            parent2 = select_parent(scores, population)

            # crossover: first part of weights from parent1, rest from parent2
            point = int(rng.integers(1, c_length))
            child = torch.cat((parent1[:point], parent2[point:]))

            # mutation: add small random noise to some weights (instead of a random new move)
            mask = torch.from_numpy(rng.random(c_length) < mutation)
            noise = torch.from_numpy(rng.normal(0, sigma, c_length)).float()
            child = child + mask * noise

            new_population.append(child)

        print(f"generation {generation + 1}/{generations}, best {max(scores):.1f}, average {np.mean(scores):.1f}")
        population = new_population  # the filled box becomes the new shelf

    # The best chromosome of the last population becomes the final MLP.
    # Fitness of one generation is noisy (only a few maps), so test every candidate on more games.
    final_scores = [np.mean([fitness(chromosome, generations + k) for k in range(4)]) for chromosome in population]
    vector_to_parameters(population[int(np.argmax(final_scores))], net.parameters())
    return net


class GAPursuer:
    """Strategy used in the game: load the evolved MLP once, then one forward pass per step."""

    def __init__(self, path: str = GA_PATH):
        self.path = Path(path)
        self.net = None

    def __call__(self, obs: np.ndarray, rng: np.random.Generator) -> int:
        if self.net is None:
            if not self.path.exists():
                raise SystemExit(f"{self.path} not found, train first with tag-train-ga")
            checkpoint = torch.load(self.path)
            if obs.shape[1] != 2 * checkpoint["radius"] + 1:
                raise SystemExit(f"{self.path} was trained with radius {checkpoint['radius']}, run with -r {checkpoint['radius']}")
            self.net = MLP(obs.shape[1], tuple(checkpoint["hidden"]))
            self.net.load_state_dict(checkpoint["state_dict"])
            self.net.eval()
        return choose_move(self.net, obs, rng)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--evader", choices=EVADER_STRATEGIES, default="greedy")
    parser.add_argument("-g", "--generations", type=int, default=40)
    parser.add_argument("-ps", "--population", type=int, default=30)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("-np", "--pursuers", type=int, default=3)
    parser.add_argument("-m", "--max-steps", type=int, default=100)
    parser.add_argument("-r", "--radius", type=int, default=3)
    parser.add_argument("--hidden", type=int, nargs="+", default=[32])
    parser.add_argument("-o", "--out", default=GA_PATH)
    args = parser.parse_args()

    net = train(
        EVADER_STRATEGIES[args.evader],
        p_size=args.population,
        generations=args.generations,
        games=args.games,
        hidden=tuple(args.hidden),
        n_pursuers=args.pursuers,
        max_steps=args.max_steps,
        radius=args.radius,
    )
    torch.save({"state_dict": net.state_dict(), "radius": args.radius, "hidden": args.hidden}, args.out)
    print(f"saved {args.out}")



