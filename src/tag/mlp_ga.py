import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from tag.arena import EVADER, LAST_SEEN, MOVED_TEAM, MOVES, OPPONENTS, PREV_SELF, PREV_TEAM, PURSUER, SELF, TEAM, WALLS, Arena, is_free
from tag.dqn import DQNAgent
from tag.dqn import usable as dqn_usable
from tag.episode import play_round
from tag.strategies import EVADER_STRATEGIES, PURSUER_STRATEGIES, legal_actions, random_strategy

GA_PATH = "ga_pursuer.pt"
GA_EVADER_PATH = "ga_evader.pt"


class MLP(nn.Module):
    def __init__(self, size: int, hidden: tuple[int, ...] = (8, 8), handcrafted: bool = False, features: int = 0):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        self.handcrafted = handcrafted
        self.memory = handcrafted and features != OLD_HANDCRAFTED  # older checkpoints use the 13 features without memory
        in_features = (HANDCRAFTED if self.memory else OLD_HANDCRAFTED) if handcrafted else size * size
        for h in hidden:
            layers += [nn.Linear(in_features, h), nn.ReLU()]
            in_features = h
        layers.append(nn.Linear(in_features, len(MOVES)))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.float())


def reduced_input(obs: np.ndarray) -> np.ndarray:
    grid = np.zeros(obs.shape[1:], dtype=np.float32)
    grid[obs[WALLS] > 0] = -1.0
    grid[(obs[TEAM] > 0) & (obs[SELF] == 0)] = -0.5
    grid[obs[SELF] > 0] = 0.5
    grid[obs[OPPONENTS] > 0] = 1.0
    return grid


HANDCRAFTED = 20  # number of handcrafted features
OLD_HANDCRAFTED = 13  # before the memory channels


def old_handcrafted_input(obs: np.ndarray) -> np.ndarray:
    """13 features: walls next to self, then offsets to the 2 nearest opponents and the nearest teammate."""
    pos = np.argwhere(obs[SELF])[0]
    scale = max(obs.shape[1:]) - 1
    features = [float(not is_free(obs[WALLS], *(pos + move))) for move in MOVES[1:]]
    for cells, count in ((obs[OPPONENTS] > 0, 2), ((obs[TEAM] > 0) & (obs[SELF] == 0), 1)):
        offsets = sorted(np.argwhere(cells) - pos, key=lambda d: np.abs(d).sum())[:count]
        for dr, dc in offsets:
            features += [1.0, dr / scale, dc / scale]
        features += [0.0, 0.0, 0.0] * (count - len(offsets))  # slot empty: agent not there or not seen
    return np.asarray(features, dtype=np.float32)


def handcrafted_input(obs: np.ndarray) -> np.ndarray:
    """20 features:
    4  wall next to me? (up, down, left, right)
    2  my previous cell - my cell (point 6)
    8  2 nearest opponents: visible?, dr, dc, age. dr, dc point to where it is, or where my team last saw it;
       age 0 = seen now ... 1 = never seen or forgotten (point 7)
    6  nearest teammate: present?, dr, dc, its previous cell (dr, dc, point 6), moved already this turn? (point 5)"""
    pos = np.argwhere(obs[SELF])[0]
    scale = max(obs.shape[1:]) - 1
    features = [float(not is_free(obs[WALLS], *(pos + move))) for move in MOVES[1:]]
    features += list(np.argwhere(obs[PREV_SELF])[0] - pos)

    seen = obs[LAST_SEEN]
    opponents = sorted(np.argwhere(seen > 0), key=lambda cell: np.abs(cell - pos).sum())[:2]
    for cell in opponents:
        dr, dc = cell - pos
        features += [float(obs[OPPONENTS, *cell] > 0), dr / scale, dc / scale, 1.0 - float(seen[*cell])]
    features += [0.0, 0.0, 0.0, 1.0] * (2 - len(opponents))  # slot empty: never seen or forgotten

    mates = sorted(np.argwhere((obs[TEAM] > 0) & (obs[SELF] == 0)), key=lambda cell: np.abs(cell - pos).sum())
    if mates:
        mate = mates[0]
        before = [cell for cell in np.argwhere(obs[PREV_TEAM]) if np.abs(cell - mate).sum() <= 1]  # agents move one cell
        before = before[0] if before else mate
        features += [1.0, *((mate - pos) / scale), *((before - pos) / scale), float(obs[MOVED_TEAM, *mate] > 0)]
    else:
        features += [0.0] * 6  # evader: no teammate
    return np.asarray(features, dtype=np.float32)


def legal_mask(obs: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(MOVES), dtype=bool)
    mask[legal_actions(obs)] = True
    return mask


def choose_move(net: MLP, obs: np.ndarray, rng: np.random.Generator) -> int:
    """obs will be given to MLP and 5 scores are returned for each move. evader or pursure will choose move with highest value."""
    if not (obs[LAST_SEEN] if net.memory else obs[OPPONENTS]).any():
        return random_strategy(obs, rng)
    features = handcrafted_input if net.memory else old_handcrafted_input if net.handcrafted else reduced_input
    with torch.no_grad():
        scores = net(torch.from_numpy(features(obs)[None]))[0]
    scores[~torch.from_numpy(legal_mask(obs))] = float("-inf")
    return int(scores.argmax())


def play(net: MLP, learner, opponent_strategy, seed: int, n_pursuers: int, max_steps: int, radius: int) -> float:

    arena = Arena(1, n_pursuers, seed)
    strategies = {learner: lambda obs, rng: choose_move(net, obs, rng), 1 - learner: opponent_strategy}
    steps = 0
    total_distance = 0
    while not arena.caught() and steps < max_steps:
        play_round(arena, strategies, radius)
        steps += 1
        total_distance += min(np.abs(p - arena.evaders[0]).sum() for p in arena.pursuers)

    if learner == EVADER:
        if arena.caught():
            return steps
        return max_steps + total_distance / steps

    if arena.caught():
        return 100 + (max_steps - steps)

    return -total_distance / steps


def train(
    learner,
    opponent_strategy,
    p_size: int = 50,  # population
    generations: int = 1000,  # no of generations
    games: int = 10,  # rounds of game
    mutation: float = 0.05,  # mutation %
    sigma: float = 0.1,  # noise factor
    elites: int = 2,  # copy of best MLP
    hidden: tuple[int, ...] = (8, 8),
    n_pursuers: int = 2,
    max_steps: int = 200,
    radius: int = 3,
    seed: int = 0,
    mixed: bool = False,  # rotate through every opponent instead of only opponent_strategy
    handcrafted: bool = False,
) -> MLP:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    size = Arena().observe(0).shape[1]
    net = MLP(size, hidden, handcrafted)  # one MLP "body"; we swap different weights (chromosomes) into it
    c_length = len(parameters_to_vector(net.parameters()))  # length of chromosome = number of weights
    print(f"training {'evader' if learner == EVADER else 'pursuer'}, chromosome length (number of weights): {c_length}")

    # 1: Generating random population: p_size MLPs, each a vector of c_length random weights
    population = [parameters_to_vector(MLP(size, hidden, handcrafted).parameters()).detach() for _ in range(p_size)]

    pool = [opponent_strategy]
    if mixed:
        opponent = 1 - learner
        pool = list((EVADER_STRATEGIES if opponent == EVADER else PURSUER_STRATEGIES).values())
        if dqn_usable(opponent):
            pool.append(DQNAgent(opponent))
        ga_path = GA_EVADER_PATH if opponent == EVADER else GA_PATH
        if usable(ga_path):
            pool.append(GAAgent(ga_path))

    # 2: Fitness of one chromosome = put its weights in the MLP and let it play `games` full games
    def fitness(chromosome: torch.Tensor, gen: int) -> float:
        vector_to_parameters(chromosome, net.parameters())
        # every MLP of the same generation plays the SAME maps (fair), maps change every generation
        first = gen * games  # game k plays map seed + k against pool opponent k
        return float(np.mean([play(net, learner, pool[k % len(pool)], seed + k, n_pursuers, max_steps, radius) for k in range(first, first + games)]))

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
            # mutation-only evolution: copy one parent from the OLD population, no crossover
            child = select_parent(scores, population).clone()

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


def saved_mlp(checkpoint: dict, size: int) -> MLP:
    features = checkpoint["state_dict"]["net.1.weight"].shape[1]  # net.0 is Flatten
    return MLP(size, tuple(checkpoint["hidden"]), checkpoint.get("handcrafted", False), features)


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
            self.net = saved_mlp(checkpoint, obs.shape[1])
            try:
                self.net.load_state_dict(checkpoint["state_dict"])
            except RuntimeError:
                raise SystemExit(f"{self.path} was trained with other input features, train again with tag-train-ga")
            self.net.eval()
        return choose_move(self.net, obs, rng)


def usable(path: str) -> bool:
    """Weights load only for the observation layout they were trained with."""
    if not Path(path).exists():
        return False
    checkpoint = torch.load(path)
    try:
        saved_mlp(checkpoint, Arena().observe(0).shape[1]).load_state_dict(checkpoint["state_dict"])
    except RuntimeError:
        return False
    return True


GAPursuer = GAAgent


def make_opponent(role, name: str):

    if name == "dqn":
        return DQNAgent(role)
    if name == "neuro":
        return GAAgent(GA_EVADER_PATH if role == EVADER else GA_PATH)
    strategies = EVADER_STRATEGIES if role == EVADER else PURSUER_STRATEGIES
    if name not in strategies:
        raise SystemExit(f"unknown strategy {name!r}, choose from {[*strategies, 'dqn', 'neuro']}")
    return strategies[name]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["pursuer", "evader"], default="pursuer", help="kis ka MLP train karna hai")
    parser.add_argument("-e", "--evader", default="greedy", help="evaders strategy when pursuer is under training ('dqn', 'neuro')")
    parser.add_argument("-p", "--pursuer", default="greedy", help="pursuers strategy when evader is under training ('dqn', 'neuro')")

    parser.add_argument("-g", "--generations", type=int, default=100)
    parser.add_argument("-ps", "--population", type=int, default=50)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("-np", "--pursuers", type=int, default=2)
    parser.add_argument("-m", "--max-steps", type=int, default=100)
    parser.add_argument("-r", "--radius", type=int, default=3)
    parser.add_argument("--hidden", type=int, nargs="+", default=[8, 8])
    parser.add_argument("-o", "--out", default=None, help="default: ga_pursuer.pt ya ga_evader.pt")
    parser.add_argument("--mixed", action="store_true", help="train against every opponent in turn (strategies, DQN, saved GA-MLP)")
    parser.add_argument("--handcrafted", action="store_true", help=f"{HANDCRAFTED} hand-picked features instead of the whole grid")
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
        p_size=args.population,
        generations=args.generations,
        games=args.games,
        hidden=tuple(args.hidden),
        n_pursuers=args.pursuers,
        max_steps=args.max_steps,
        radius=args.radius,
        mixed=args.mixed,
        handcrafted=args.handcrafted,
    )
    checkpoint = {"state_dict": net.state_dict(), "radius": args.radius, "hidden": args.hidden, "role": args.role, "handcrafted": args.handcrafted}
    torch.save(checkpoint, out)
    print(f"saved {out}")
