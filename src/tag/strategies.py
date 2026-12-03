import heapq
from collections.abc import Callable

import numpy as np

from tag.arena import MOVES, OPPONENTS, STAY, WALLS, is_free

type Strategy = Callable[[np.ndarray, np.random.Generator], int]


def center(obs: np.ndarray) -> np.ndarray:
    return np.full(2, obs.shape[1] // 2)


def legal_actions(obs: np.ndarray) -> list[int]:
    return [a for a, move in enumerate(MOVES) if is_free(obs[WALLS], *(center(obs) + move))]


def nearest_distance(cell: np.ndarray, others: np.ndarray) -> int:
    return int(np.abs(others - cell).sum(axis=1).min())


def random_strategy(obs: np.ndarray, rng: np.random.Generator) -> int:
    """Choose one legal action at random, including staying in place."""
    return int(rng.choice(legal_actions(obs)))


def greedy(obs: np.ndarray, rng: np.random.Generator, sign: int) -> int:
    opponents = np.argwhere(obs[OPPONENTS])
    if len(opponents) == 0:
        return random_strategy(obs, rng)
    actions = legal_actions(obs)
    scores = [sign * nearest_distance(center(obs) + MOVES[a], opponents) for a in actions]
    best = [a for a, s in zip(actions, scores) if s == max(scores)]
    return int(rng.choice(best))


def greedy_pursuer(obs: np.ndarray, rng: np.random.Generator) -> int:
    return greedy(obs, rng, -1)


def greedy_evader(obs: np.ndarray, rng: np.random.Generator) -> int:
    return greedy(obs, rng, 1)


def astar_pursuer(obs: np.ndarray, rng: np.random.Generator) -> int:
    """Find a shortest route within the view to a cell next to a visible evader and return its first action."""
    evaders = np.argwhere(obs[OPPONENTS])
    if len(evaders) == 0:
        return random_strategy(obs, rng)
    start = tuple(center(obs))

    def heuristic(cell):
        # Capture happens at distance <= 1, so stop one cell before the evader.
        return max(0, nearest_distance(np.array(cell), evaders) - 1)

    # Entries contain: estimated total cost, travelled cost, cell, first action.
    frontier = [(heuristic(start), 0, start, STAY)]
    costs = {start: 0}
    closest = (heuristic(start), STAY)
    while frontier:
        _, cost, cell, first_action = heapq.heappop(frontier)
        if cost != costs[cell]:
            continue
        if heuristic(cell) == 0:
            return first_action
        closest = min(closest, (heuristic(cell), first_action))
        for action, move in enumerate(MOVES):
            if action == STAY:
                continue
            next_cell = (cell[0] + move[0], cell[1] + move[1])
            if not is_free(obs[WALLS], *next_cell):
                continue
            new_cost = cost + 1
            if new_cost < costs.get(next_cell, float("inf")):
                costs[next_cell] = new_cost
                first = action if cell == start else first_action
                priority = new_cost + heuristic(next_cell)
                heapq.heappush(frontier, (priority, new_cost, next_cell, first))
    return closest[1]  # No route within the view: head for the reachable cell closest to an evader.


def genetic(obs: np.ndarray, rng: np.random.Generator, sign: int) -> int:
    opponents = np.argwhere(obs[OPPONENTS])
    if len(opponents) == 0:
        return random_strategy(obs, rng)
    p_size, generations, length, mutation = 15, 10, 5, 0.1

    def fitness(plan: np.ndarray) -> int:
        position, score = center(obs), 0
        for action in plan:
            if is_free(obs[WALLS], *(position + MOVES[action])):
                position = position + MOVES[action]
            score += sign * nearest_distance(position, opponents)  # evaders (+1) maximise distance, pursuers (-1) minimise it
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
PURSUER_STRATEGIES: dict[str, Strategy] = {"random": random_strategy, "greedy": greedy_pursuer, "astar": astar_pursuer, "genetic": genetic_pursuer}
