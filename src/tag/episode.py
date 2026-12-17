from time import perf_counter

import numpy as np

from tag.arena import EVADER, MAP, PURSUER, Arena


def play_turn(arena: Arena, team: int, strategy, radius: int | None = None) -> None:
    for i in np.flatnonzero(arena.roles == team):
        arena.step(i, strategy(arena.observe(i, radius), arena.rng))


def play_round(arena: Arena, strategies: dict, radius: int | None = None) -> None:
    for team in (EVADER, PURSUER):
        if not arena.caught():
            play_turn(arena, team, strategies[team], radius)


def run_episode(arena: Arena, strategies: dict, max_steps: int, radius: int | None = None) -> int:
    steps = 0
    while not arena.caught() and steps < max_steps:
        play_round(arena, strategies, radius)
        steps += 1
    return steps


def evaluate(
    strategies: dict,
    episodes: int,
    n_evaders: int,
    n_pursuers: int,
    seed: int,
    max_steps: int,
    radius: int | None = None,
    grid: str = MAP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Play one episode per seed; return whether each was a capture, how many steps it took and its wall-clock seconds."""
    caught, steps, seconds = [], [], []
    for s in range(seed, seed + episodes):
        arena = Arena(n_evaders, n_pursuers, s, grid)
        start = perf_counter()
        steps.append(run_episode(arena, strategies, max_steps, radius))
        seconds.append(perf_counter() - start)
        caught.append(arena.caught())
    return np.array(caught), np.array(steps), np.array(seconds)
