import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from tag.arena import EVADER, MOVES, OPPONENTS, PURSUER, SELF, TEAM, VISITED, WALLS, Arena, is_free
from tag.strategies import EVADER_STRATEGIES, PURSUER_STRATEGIES, legal_actions, random_strategy

GA_PATH = "ga_pursuer.pt"
GA_EVADER_PATH = "ga_evader.pt"

OPP_FEATURES = 7  # per opponent: dr, dc, visible, seen_by_me, nearest teammate -> opponent (dr, dc), free exits / 4


class MLP(nn.Module):
    def __init__(self, n_input: int, hidden: tuple[int, ...] = (32,)):
        super().__init__()
        layers: list[nn.Module] = []
        in_features = n_input
        for h in hidden:
            layers += [nn.Linear(in_features, h), nn.ReLU()]
            in_features = h
        layers.append(nn.Linear(in_features, len(MOVES)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


def team_sizes(learner, n_pursuers: int, n_evaders: int = 1) -> tuple[int, int]:
    """How many teammates (without me) and how many opponents an agent of this role has."""
    if learner == PURSUER:
        return n_pursuers - 1, n_evaders
    return n_evaders - 1, n_pursuers


def feature_size(n_mates: int, n_opps: int) -> int:
    # own position (2) + teammates (2 each) + opponents (7 each) + 4 directions x (free, visited)
    return 2 + 2 * n_mates + OPP_FEATURES * n_opps + 8


def reduced_input(obs: np.ndarray, n_mates: int, n_opps: int, radius: int | None) -> np.ndarray:
    """Turns the whole-map observation (observe) into a short, fixed-size vector for the MLP."""
    h, w = obs.shape[1:]
    scale = np.array([h - 1, w - 1])
    me = np.argwhere(obs[SELF])[0]
    feats = [me / scale]

    # teammates, nearest first, relative to me
    mates_distance = np.argwhere(obs[TEAM] & ~obs[SELF])
    mates_distance = mates_distance[np.abs(mates_distance - me).sum(1).argsort()]
    for i in range(n_mates):
        feats.append((mates_distance[i] - me) / scale if i < len(mates_distance) else np.zeros(2))

    # opponents, nearest first. They are visible if they are within radius of me OR of a teammate (shared vision).
    blocked = obs[WALLS] | obs[TEAM] | obs[OPPONENTS]
    opponent_distance = np.argwhere(obs[OPPONENTS])
    opponent_distance = opponent_distance[np.abs(opponent_distance - me).sum(1).argsort()]
    for i in range(n_opps):
        if i >= len(opponent_distance):
            feats.append(np.zeros(OPP_FEATURES))  # nobody in my team sees this opponent
            continue
        opp = opponent_distance[i]
        rel = opp - me
        seen_by_me = radius is None or np.abs(rel).max() <= radius  # 0 = only a teammate sees it
        if len(mates_distance):
            near = mates_distance[np.abs(mates_distance - opp).sum(1).argmin()]  # teammate closest to the opponent
            mate_to_opp = (opp - near) / scale
        else:
            mate_to_opp = np.zeros(2)
        exits = sum(is_free(blocked, *(opp + move)) for move in MOVES[1:])  # 0 = completely surrounded
        feats.append(np.concatenate([rel / scale, [1.0, float(seen_by_me)], mate_to_opp, [exits / 4]]))

    # up, down, left, right: can I go there? has my team been there?
    for move in MOVES[1:]:
        rr, cc = me + move
        inside = 0 <= rr < h and 0 <= cc < w
        feats.append([float(inside and not obs[WALLS, rr, cc]), float(inside and obs[VISITED, rr, cc])])

    return np.concatenate([np.ravel(f) for f in feats]).astype(np.float32)


def choose_move(net: MLP, obs: np.ndarray, rng: np.random.Generator, n_mates: int, n_opps: int, radius: int | None) -> int:
    """No opponent seen by me or a teammate: random legal move (existing mechanism).
    Otherwise the MLP gets the compact features and the legal move with the highest of its 5 scores is played."""
    if not obs[OPPONENTS].any():
        return random_strategy(obs, rng)
    with torch.no_grad():
        scores = net(torch.from_numpy(reduced_input(obs, n_mates, n_opps, radius))[None])[0]
        mask = torch.ones(len(MOVES), dtype=torch.bool)
        mask[legal_actions(obs)] = False
        scores[mask] = float("-inf")
    return int(scores.argmax())


def escape_routes(arena: Arena) -> int:
    """Free neighbour cells of the evader (no wall, no agent): 4 = open field, 0 = surrounded."""
    evader = arena.evaders[0]
    occupied = arena.walls.copy()
    occupied[tuple(arena.positions.T)] = True
    return sum(is_free(occupied, *(evader + move)) for move in MOVES[1:])


def play(
    net: MLP,
    learner,
    opponent_strategy,
    seed: int,
    n_pursuers: int,
    max_steps: int,
    radius: int,
    n_mates: int,
    n_opps: int,
    encircle: float,
) -> float:

    arena = Arena(1, n_pursuers, seed)
    steps = 0
    total_distance = 0
    total_blocked = 0.0
    while not arena.caught() and steps < max_steps:
        actions = []
        for i, role in enumerate(arena.roles):
            if role == learner:
                actions.append(choose_move(net, arena.observe(i, radius), arena.rng, n_mates, n_opps, radius))
            else:
                actions.append(opponent_strategy(arena.observe(i, radius), arena.rng))
        arena.step(actions)
        steps += 1
        total_distance += min(np.abs(p - arena.evaders[0]).sum() for p in arena.pursuers)
        total_blocked += 1 - escape_routes(arena) / 4

    if learner == EVADER:
        if arena.caught():
            return steps  # pakda gaya: jitni der bacha, utna achha (0 ... max_steps)
        return max_steps + total_distance / steps  # bach gaya: hamesha pakray jaane se behtar, aur jitna door raha utna achha

    if arena.caught():
        score = 100 + (max_steps - steps)
    else:
        score = -total_distance / steps
    # encircling reward: the fewer free exits the evader had on average, the better
    return score + encircle * total_blocked / steps


def train(
    learner,
    opponent_strategy,
    evader_strategy,
    p_size: int = 50,  # population
    generations: int = 1000,  # no of generations
    games: int = 10,  # rounds of game
    mutation: float = 0.05,  # mutation %
    sigma: float = 0.1,  # noise factor
    elites: int = 2,  # copy of best MLP
    hidden: tuple[int, ...] = (32,),
    n_pursuers: int = 3,
    max_steps: int = 200,
    radius: int = 3,
    encircle: float = 5.0,  # weight of the encircling reward (pursuer only)
    seed: int = 0,
) -> MLP:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_mates, n_opps = team_sizes(learner, n_pursuers)
    n_inputs = feature_size(n_mates, n_opps)
    net = MLP(n_inputs, hidden)  # one MLP "body"; we swap different weights (chromosomes) into it
    c_length = len(parameters_to_vector(net.parameters()))  # length of chromosome = number of weights
    print(f"training {'evader' if learner == EVADER else 'pursuer'},inputs: {n_inputs}, chromosome length (number of weights): {c_length}")

    # 1: Generating random population: p_size MLPs, each a vector of c_length random weights
    population = [parameters_to_vector(MLP(n_inputs, hidden).parameters()).detach() for _ in range(p_size)]

    # 2: Fitness of one chromosome = put its weights in the MLP and let it play `games` full games
    def fitness(chromosome: torch.Tensor, gen: int) -> float:
        vector_to_parameters(chromosome, net.parameters())
        # every MLP of the same generation plays the SAME maps (fair), maps change every generation
        return float(
            np.mean(
                [
                    play(net, learner, opponent_strategy, seed + gen * games + g, n_pursuers, max_steps, radius, n_mates, n_opps, encircle)
                    for g in range(games)
                ]
            )
        )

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


class GAAgent:
    """Strategy used in the game: load the evolved MLP once, then one forward pass per step."""

    def __init__(self, path: str = GA_PATH):
        self.path = Path(path)
        self.net = None

    def __call__(self, obs: np.ndarray, rng: np.random.Generator) -> int:
        if self.net is None:
            if not self.path.exists():
                raise SystemExit(f"{self.path} not found, train first with tag-train-ga")
            checkpoint = torch.load(self.path)
            if "n_inputs" not in checkpoint:
                raise SystemExit(f"{self.path} was trained with the old grid input, train again with tag-train-ga")
            self.n_mates, self.n_opps, self.radius = checkpoint["n_mates"], checkpoint["n_opps"], checkpoint["radius"]
            self.net = MLP(checkpoint["n_inputs"], tuple(checkpoint["hidden"]))
            self.net.load_state_dict(checkpoint["state_dict"])
            self.net.eval()
        return choose_move(self.net, obs, rng, self.n_mates, self.n_opps, self.radius)


GAPursuer = GAAgent


def make_opponent(role, name: str):
    """Opponent ka naam -> strategy. "neuro" = pehle se trained GA-MLP us role ke liye."""
    if name == "neuro":
        return GAAgent(GA_EVADER_PATH if role == EVADER else GA_PATH)
    strategies = EVADER_STRATEGIES if role == EVADER else PURSUER_STRATEGIES
    if name not in strategies:
        raise SystemExit(f"unknown strategy {name!r}, choose from {[*strategies, 'dqn', 'neuro']}")
    return strategies[name]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["pursuer", "evader"], default="pursuer", help="which role is trained")
    parser.add_argument("-e", "--evader", default="greedy", help="evader strategy when pursuer is under training")
    parser.add_argument("-p", "--pursuer", default="greedy", help="pursuers strategy when evader is under training")

    parser.add_argument("-g", "--generations", type=int, default=200)
    parser.add_argument("-ps", "--population", type=int, default=50)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("-np", "--pursuers", type=int, default=3)
    parser.add_argument("-m", "--max-steps", type=int, default=200)
    parser.add_argument("-r", "--radius", type=int, default=3)
    parser.add_argument("--hidden", type=int, nargs="+", default=[32])
    parser.add_argument("--encircle", type=float, default=5.0, help="weight of the encircling reward (pursuer only)")
    parser.add_argument("-o", "--out", default=None, help="default: ga_pursuer.pt ya ga_evader.pt")
    args = parser.parse_args()

    if args.role == "evader":
        learner, opponent = EVADER, make_opponent(PURSUER, args.pursuer)
        out = args.out or GA_EVADER_PATH
    else:
        learner, opponent = PURSUER, make_opponent(EVADER, args.evader)
        out = args.out or GA_PATH

    net = train(
        learner,
        opponent,
        EVADER_STRATEGIES[args.evader],
        p_size=args.population,
        generations=args.generations,
        games=args.games,
        hidden=tuple(args.hidden),
        n_pursuers=args.pursuers,
        max_steps=args.max_steps,
        radius=args.radius,
        encircle=args.encircle,
    )
    n_mates, n_opps = team_sizes(learner, args.pursuers)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "radius": args.radius,
            "hidden": args.hidden,
            "role": args.role,
            "n_mates": n_mates,
            "n_opps": n_opps,
            "n_inputs": feature_size(n_mates, n_opps),
        },
        out,
    )
    print(f"saved {out}")
