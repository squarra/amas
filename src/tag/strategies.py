from collections import deque
from collections.abc import Callable

import numpy as np

from tag.arena import MOVES, OPPONENTS, SELF, WALLS, is_free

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


EVADER_STRATEGIES: dict[str, Strategy] = {"random": random_strategy, "greedy": greedy_evader, "genetic": genetic_evader}
PURSUER_STRATEGIES: dict[str, Strategy] = {"random": random_strategy, "greedy": greedy_pursuer, "genetic": genetic_pursuer}
