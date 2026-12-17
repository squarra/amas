from collections import deque
from collections.abc import Callable

import numpy as np

from tag.arena import LAST_SEEN, MOVED_TEAM, MOVES, OPPONENTS, PREV_SELF, SELF, WALLS, is_free

type Strategy = Callable[[np.ndarray, np.random.Generator], int]


def own_cell(obs: np.ndarray) -> np.ndarray:
    return np.argwhere(obs[SELF])[0]


def legal_actions(obs: np.ndarray) -> list[int]:
    return [a for a, move in enumerate(MOVES) if is_free(obs[WALLS], *(own_cell(obs) + move))]


def targets(obs: np.ndarray) -> np.ndarray:
    """Opponents to chase or flee (point 7): the visible ones, otherwise where my team last saw them (LAST_SEEN).
    A remembered cell next to me is stale (the opponent would be visible there), so it is dropped."""
    visible = np.argwhere(obs[OPPONENTS])
    if len(visible):
        return visible
    remembered = np.argwhere(obs[LAST_SEEN] > 0)
    return remembered[np.abs(remembered - own_cell(obs)).sum(axis=1) > 1]


def break_ties(obs: np.ndarray, actions: list[int]) -> list[int]:
    """Among equally good actions:
    1. do not step straight back to where I came from (point 6: PREV_SELF), so the agent does not walk back and forth,
    2. keep away from teammates that already moved this turn (point 5: MOVED_TEAM), so they spread out and come from different sides."""
    me = own_cell(obs)
    forward = [a for a in actions if not (MOVES[a].any() and obs[PREV_SELF, *(me + MOVES[a])])]
    actions = forward or actions
    moved = np.argwhere(obs[MOVED_TEAM])
    if len(moved) and len(actions) > 1:
        spread = [np.abs(moved - (me + MOVES[a])).sum(axis=1).min() for a in actions]
        actions = [a for a, d in zip(actions, spread) if d == max(spread)]
    return actions


# def distance_map(obs: np.ndarray) -> np.ndarray:
#     """manhatten distance"""
#     rows, cols = np.indices(obs[WALLS].shape)
#     opponents = np.argwhere(obs[OPPONENTS])
#     return (np.abs(rows - opponents[:, 0, None, None]) + np.abs(cols - opponents[:, 1, None, None])).min(axis=0)


def distance_map(obs: np.ndarray) -> np.ndarray:
    """shortest path to the nearest visible or remembered opponent, taking walls into account"""
    walls, opponents = obs[WALLS], targets(obs)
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
    return int(rng.choice(break_ties(obs, best)))


def greedy_pursuer(obs: np.ndarray, rng: np.random.Generator) -> int:
    return greedy(obs, rng, -1)


def greedy_evader(obs: np.ndarray, rng: np.random.Generator) -> int:
    return greedy(obs, rng, 1)


def genetic(obs: np.ndarray, rng: np.random.Generator, sign: int) -> int:
    if not len(targets(obs)):  # nobody visible or remembered
        return int(rng.choice(break_ties(obs, legal_actions(obs))))
    distance = distance_map(obs)
    p_size, generations, length, mutation = 15, 10, 5, 0.1

    me, moved = own_cell(obs), np.argwhere(obs[MOVED_TEAM])

    def fitness(plan: np.ndarray) -> float:
        position, score = me, 0.0
        for action in plan:
            if is_free(obs[WALLS], *(position + MOVES[action])):
                position = position + MOVES[action]
            score += sign * distance[*position]  # evaders (+1) maximise distance, pursuers (-1) minimise it
        first = me + MOVES[plan[0]]
        if MOVES[plan[0]].any() and is_free(obs[WALLS], *first):
            score -= obs[PREV_SELF, *first]  # point 6: going straight back costs 1
            if len(moved):
                score -= 0.5 * (np.abs(moved - first).sum(axis=1).min() <= 1)  # point 5: crowding a teammate that just moved
        return score

    def tournament(scores: list[float]) -> np.ndarray:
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
