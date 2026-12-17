import numpy as np

EVADER, PURSUER = 0, 1
WALLS, SELF, TEAM, OPPONENTS, VISITED = range(5)
STAY, UP, DOWN, LEFT, RIGHT = range(5)
MOVES = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])

MAP = """
..............
..............
..........#...
..####....#...
..........#...
..........#...
..#...........
..#....#......
..#....#......
.......#......
.......#.###..
.....##.......
..............
..............
"""


def is_free(walls: np.ndarray, r: int, c: int) -> bool:
    h, w = walls.shape
    return 0 <= r < h and 0 <= c < w and not walls[r, c]


class Arena:
    def __init__(self, n_evaders: int = 1, n_pursuers: int = 2, seed: int | None = None, grid: str = MAP):
        self.walls = np.array([[c == "#" for c in row] for row in grid.split()])
        self.roles = np.array([EVADER] * n_evaders + [PURSUER] * n_pursuers)
        self.n_agents = len(self.roles)
        self.rng = np.random.default_rng(seed)

        free = np.argwhere(~self.walls)
        while True:
            self.positions = free[self.rng.choice(len(free), size=self.n_agents, replace=False)]
            if not self.caught():
                break

        self.visits = np.zeros((2, *self.walls.shape), dtype=int)
        np.add.at(self.visits, (self.roles, *self.positions.T), 1)

    @property
    def evaders(self) -> np.ndarray:
        return self.positions[self.roles == EVADER]

    @property
    def pursuers(self) -> np.ndarray:
        return self.positions[self.roles == PURSUER]

    def observe(self, agent: int, radius: int | None = None) -> np.ndarray:
        role = self.roles[agent]
        team = self.positions[self.roles == role]
        opponents = self.positions[self.roles != role]
        if radius is not None:  # keep opponents within radius (Chebyshev) of any team member
            opponents = opponents[np.abs(opponents[:, None] - team).max(axis=2).min(axis=1) <= radius]
        obs = np.zeros((5, *self.walls.shape), dtype=bool)
        obs[WALLS] = self.walls
        obs[SELF, *self.positions[agent]] = True
        obs[TEAM, *team.T] = True
        obs[OPPONENTS, *opponents.T] = True
        obs[VISITED] = self.visits[role] > 0
        return obs

    def caught(self) -> bool:
        return any(np.abs(e - p).sum() <= 1 for e in self.evaders for p in self.pursuers)

    def step(self, agent: int, action: int) -> None:
        target = self.positions[agent] + MOVES[action]
        if is_free(self.walls, *target) and not (self.positions == target).all(axis=1).any():
            self.positions[agent] = target
        self.visits[self.roles[agent], *self.positions[agent]] += 1
