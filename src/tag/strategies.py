from collections import deque
from collections.abc import Callable
from functools import cache

import numpy as np

from tag.arena import MOVES, OPPONENTS, SELF, STAY, TEAM, WALLS, is_free

type Strategy = Callable[[np.ndarray, np.random.Generator], int]


def own_cell(obs: np.ndarray) -> np.ndarray:
    return np.argwhere(obs[SELF])[0]


def legal_actions(obs: np.ndarray) -> list[int]:
    return [a for a, move in enumerate(MOVES) if is_free(obs[WALLS], *(own_cell(obs) + move))]


# def distance_map(obs: np.ndarray) -> np.ndarray:
#     """manhatten distance"""
#     rows, cols = np.indices(obs[WALLS].shape)
#     opponents = np.argwhere(obs[OPPONENTS])
#     return (np.abs(rows - opponents[:, 0, None, None]) + np.abs(cols - opponents[:, 1, None, None])).min(axis=0)


def distance_map(obs: np.ndarray) -> np.ndarray:
    """shortest path, taking walls into account"""
    walls, opponents = obs[WALLS], np.argwhere(obs[OPPONENTS])
    dist = np.full(walls.shape, walls.size)  # unreachable cells: farther than any path
    dist[*opponents.T] = 0
    queue = deque(map(tuple, opponents))
    while queue:
        cell = queue.popleft()
        for move in MOVES[1:]:
            neighbour = tuple(cell + move)
            if is_free(walls, *neighbour) and dist[neighbour] > dist[cell] + 1:
                dist[neighbour] = dist[cell] + 1
                queue.append(neighbour)
    return dist


def random_strategy(obs: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(legal_actions(obs)))


def greedy(obs: np.ndarray, rng: np.random.Generator, sign: int) -> int:
    distance = distance_map(obs)
    actions = legal_actions(obs)
    scores = [sign * distance[*(own_cell(obs) + MOVES[a])] for a in actions]
    best = [a for a, s in zip(actions, scores) if s == max(scores)]
    return int(rng.choice(best))


def greedy_pursuer(obs: np.ndarray, rng: np.random.Generator) -> int:
    return greedy(obs, rng, -1)


def greedy_evader(obs: np.ndarray, rng: np.random.Generator) -> int:
    return greedy(obs, rng, 1)


def genetic(obs: np.ndarray, rng: np.random.Generator, sign: int) -> int:
    if not obs[OPPONENTS].any():
        return random_strategy(obs, rng)
    distance = distance_map(obs)
    p_size, generations, length, mutation = 15, 10, 5, 0.1

    def fitness(plan: np.ndarray) -> int:
        position, score = own_cell(obs), 0
        for action in plan:
            if is_free(obs[WALLS], *(position + MOVES[action])):
                position = position + MOVES[action]
            score += sign * distance[*position]  # evaders (+1) maximise distance, pursuers (-1) minimise it
        return score

    def tournament(scores: list[int]) -> np.ndarray:
        return population[max(rng.choice(p_size, size=3, replace=False), key=lambda i: scores[i])]

    population = rng.integers(0, len(MOVES), size=(p_size, length))
    for _ in range(generations):
        scores = [fitness(plan) for plan in population]
        children = [population[int(np.argmax(scores))]]  # elitism: keep the best plan
        while len(children) < p_size:
            point = rng.integers(1, length)  # one-point crossover
            child = np.concatenate((tournament(scores)[:point], tournament(scores)[point:]))
            mutate = rng.random(length) < mutation
            child[mutate] = rng.integers(0, len(MOVES), size=mutate.sum())
            children.append(child)
        population = np.array(children)
    return int(population[int(np.argmax([fitness(plan) for plan in population]))][0])


def genetic_evader(obs: np.ndarray, rng: np.random.Generator) -> int:
    return genetic(obs, rng, 1)


def genetic_pursuer(obs: np.ndarray, rng: np.random.Generator) -> int:
    return genetic(obs, rng, -1)


def minimax(obs: np.ndarray, rng: np.random.Generator, sign: int, depth: int = 1) -> int:
    opponents = np.argwhere(obs[OPPONENTS])
    if len(opponents) == 0:
        return random_strategy(obs, rng)
    walls = obs[WALLS] | (obs[TEAM] & ~obs[SELF])  # teammates stay put, so they block like walls

    def actions(cells: np.ndarray, i: int) -> list[int]:
        return [
            a
            for a, move in enumerate(MOVES)
            if a == STAY or (is_free(walls, *(cells[i] + move)) and not (cells == cells[i] + move).all(axis=1).any())
        ]

    def after(cells: np.ndarray, i: int, action: int) -> np.ndarray:
        cells = cells.copy()
        cells[i] += MOVES[action]
        return cells

    @cache
    def distances_to(cell: tuple) -> np.ndarray:
        """distance_map as if the only opponent stood on cell; cached because the search revisits cells."""
        view = obs.copy()
        view[OPPONENTS] = False
        view[OPPONENTS, *cell] = True
        return distance_map(view)

    def search(cells: np.ndarray, i: int, depth: int, alpha: float, beta: float) -> float:
        """Value for me (cells[0]) when agent i moves next; I maximize, opponents minimize."""
        distance = min(distances_to(tuple(cell))[*cells[0]] for cell in cells[1:])
        if distance <= 1:
            return -sign * (1000 + depth)
        if depth == 0:
            return sign * distance
        following = (i + 1) % len(cells)
        for a in actions(cells, i):
            value = search(after(cells, i, a), following, depth - (following == 0), alpha, beta)
            if i == 0:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                break
        return alpha if i == 0 else beta

    cells = np.vstack([own_cell(obs), opponents])
    best, alpha = STAY, -np.inf
    for a in rng.permutation(actions(cells, 0)):  # shuffled so ties are broken randomly
        value = search(after(cells, 0, a), 1, depth, alpha, np.inf)
        if value > alpha:
            best, alpha = int(a), value
    return best


def minimax_evader(obs: np.ndarray, rng: np.random.Generator) -> int:
    return minimax(obs, rng, 1)


def minimax_pursuer(obs: np.ndarray, rng: np.random.Generator) -> int:
    return minimax(obs, rng, -1)


EVADER_STRATEGIES: dict[str, Strategy] = {"random": random_strategy, "greedy": greedy_evader, "genetic": genetic_evader, "minimax": minimax_evader}
PURSUER_STRATEGIES: dict[str, Strategy] = {
    "random": random_strategy,
    "greedy": greedy_pursuer,
    "genetic": genetic_pursuer,
    "minimax": minimax_pursuer,
}
