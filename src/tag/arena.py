import numpy as np

EVADER, PURSUER = 0, 1
# observation channels, all of them the whole map
WALLS, SELF, TEAM, OPPONENTS, VISITED, PREV_SELF, PREV_TEAM, MOVED_TEAM, LAST_SEEN = range(9)
STAY, UP, DOWN, LEFT, RIGHT = range(5)
MOVES = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])
SEEN_MEMORY = 30  # LAST_SEEN: 1 if recently saw the opponent otherwise its value reduced to 0 over the time pass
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

        # managing last moves of evaders and pursuers
        self.t = 0
        self.turn = -1
        self.prev_positions = self.positions.copy()  # copy last moves of agents
        self.moved = np.zeros(self.n_agents, dtype=bool)
        self.seen_pos = np.zeros((2, self.n_agents, 2), dtype=int)
        self.seen_t = np.full((2, self.n_agents), -1)

    @property
    def evaders(self) -> np.ndarray:
        return self.positions[self.roles == EVADER]

    @property
    def pursuers(self) -> np.ndarray:
        return self.positions[self.roles == PURSUER]

    def observe(self, agent: int, radius: int | None = None) -> np.ndarray:
        role = self.roles[agent]
        mates = np.flatnonzero(self.roles == role)
        opps = np.flatnonzero(self.roles != role)
        team = self.positions[mates]
        visible = opps
        if radius is not None:  # keep opponents within radius of any team member
            visible = opps[np.abs(self.positions[opps][:, None] - team).max(axis=2).min(axis=1) <= radius]
        self.seen_pos[role, visible] = self.positions[visible]
        self.seen_t[role, visible] = self.t

        obs = np.zeros((9, *self.walls.shape), dtype=np.float32)
        obs[WALLS] = self.walls
        obs[SELF, *self.positions[agent]] = 1
        obs[TEAM, *team.T] = 1
        obs[OPPONENTS, *self.positions[visible].T] = 1
        obs[VISITED] = self.visits[role] > 0

        others = mates[mates != agent]
        obs[PREV_SELF, *self.prev_positions[agent]] = 1
        obs[PREV_TEAM, *self.prev_positions[others].T] = 1
        if self.turn == role:
            obs[MOVED_TEAM, *self.positions[others[self.moved[others]]].T] = 1

        for j in opps:
            if self.seen_t[role, j] >= 0:
                fresh = 1 - (self.t - self.seen_t[role, j]) / SEEN_MEMORY
                r, c = self.seen_pos[role, j]
                obs[LAST_SEEN, r, c] = max(obs[LAST_SEEN, r, c], fresh)  # stays 0 once forgotten
        return obs

    def caught(self) -> bool:
        return any(np.abs(e - p).sum() <= 1 for e in self.evaders for p in self.pursuers)

    def step(self, agent: int, action: int) -> None:
        role = self.roles[agent]
        if role != self.turn:  # a new team turn starts
            self.turn = role
            self.moved[:] = False
            self.t += role == EVADER
        self.prev_positions[agent] = self.positions[agent]
        self.moved[agent] = True
        target = self.positions[agent] + MOVES[action]
        if is_free(self.walls, *target) and not (self.positions == target).all(axis=1).any():
            self.positions[agent] = target
        self.visits[self.roles[agent], *self.positions[agent]] += 1
