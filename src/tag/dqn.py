import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tag.arena import EVADER, MOVES, PURSUER, VISITED, Arena
from tag.episode import play_round
from tag.strategies import EVADER_STRATEGIES, PURSUER_STRATEGIES, legal_actions

REWARD_WEIGHTS = {
    PURSUER: {"capture": 10.0, "step": -1.0, "novelty": 0.0},
    EVADER: {"capture": -10.0, "step": 1.0, "novelty": 0.0},
}
ROLES = {"pursuer": PURSUER, "evader": EVADER}
ROLE_NAMES = {role: name for name, role in ROLES.items()}
DQN_PATHS = {PURSUER: "dqn_pursuer.pt", EVADER: "dqn_evader.pt"}


def downsample(n: int) -> int:
    return (n - 1) // 2 + 1


class QNetwork(nn.Module):
    def __init__(self, channels: int | None = None):
        super().__init__()
        all_channels, size, _ = Arena().observe(0).shape
        self.channels = channels or all_channels  # older checkpoints were trained on the first channels only
        out = downsample(downsample(size))
        self.net = nn.Sequential(
            nn.Conv2d(self.channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * out * out, 128),
            nn.ReLU(),
            nn.Linear(128, len(MOVES)),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.float())


def legal_mask(obs: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(MOVES), dtype=bool)
    mask[legal_actions(obs)] = True
    return mask


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple[int, ...]):
        self.capacity = capacity
        self.index = 0
        self.size = 0
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.float16)  # float: LAST_SEEN fades from 1 to 0
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float16)
        self.dones = np.zeros(capacity, dtype=bool)
        self.next_legal = np.zeros((capacity, len(MOVES)), dtype=bool)

    def __len__(self) -> int:
        return self.size

    def add(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool, next_legal: np.ndarray) -> None:
        i = self.index
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = done
        self.next_legal[i] = next_legal
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(self.size, size=batch_size)
        arrays = (self.obs, self.actions, self.rewards, self.next_obs, self.dones, self.next_legal)
        return tuple(torch.from_numpy(a[idx]) for a in arrays)


def masked_q(net: QNetwork, obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return net(obs).masked_fill(~legal, float("-inf"))


def saved_net(checkpoint: dict) -> QNetwork:
    channels = checkpoint["state_dict"]["net.0.weight"].shape[1]
    if channels <= VISITED:  # layouts before VISITED had other channels at these indices
        raise RuntimeError(f"{channels} channels")
    net = QNetwork(channels)
    net.load_state_dict(checkpoint["state_dict"])
    return net


def usable(role: int) -> bool:
    path = Path(DQN_PATHS[role])
    if not path.exists():
        return False
    checkpoint = torch.load(path)
    if checkpoint.get("role", "pursuer") != ROLE_NAMES[role]:
        return False
    try:
        saved_net(checkpoint)
    except RuntimeError:
        return False
    return True


def check_checkpoint(path: str, role: int) -> None:
    name = ROLE_NAMES[role]
    if not Path(path).exists():
        raise SystemExit(f"{path} not found")
    checkpoint = torch.load(path)
    if checkpoint.get("role", "pursuer") != name:
        raise SystemExit(f"{path} was trained for the {checkpoint.get('role', 'pursuer')} role, not {name}")
    try:
        saved_net(checkpoint)
    except RuntimeError:
        raise SystemExit(f"{path} was trained with an older observation layout, retrain with tag-train")


class DQNAgent:
    def __init__(self, role: int = PURSUER, path: str | None = None):
        self.role = role
        self.path = Path(path or DQN_PATHS[role])
        self.net = None

    def __call__(self, obs: np.ndarray, rng: np.random.Generator) -> int:
        if self.net is None:
            name = ROLE_NAMES[self.role]
            if not self.path.exists():
                raise SystemExit(f"{self.path} not found, train first with tag-train --role {name}")
            checkpoint = torch.load(self.path)
            if checkpoint.get("role", "pursuer") != name:
                raise SystemExit(f"{self.path} was trained for the {checkpoint.get('role', 'pursuer')} role, not {name}")
            try:
                self.net = saved_net(checkpoint)
            except RuntimeError:
                raise SystemExit(f"{self.path} was trained with an older observation layout, retrain with tag-train")
            self.net.eval()
        with torch.no_grad():
            q = masked_q(self.net, torch.from_numpy(obs[None, : self.net.channels]), torch.from_numpy(legal_mask(obs)[None]))
        return int(q.argmax())


def reward(captured: bool, novelty: float, weights: dict[str, float]) -> float:
    components = {"capture": float(captured), "step": 1.0, "novelty": novelty}
    return sum(weights[name] * value for name, value in components.items())


def update(net: QNetwork, target: QNetwork, optimizer: torch.optim.Optimizer, batch: tuple[torch.Tensor, ...], gamma: float) -> float:
    obs, actions, rewards, next_obs, dones, next_legal = batch
    predicted = net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q = masked_q(target, next_obs, next_legal).max(1).values
        targets = rewards + gamma * next_q * (1 - dones.float())
    loss = nn.functional.smooth_l1_loss(predicted, targets)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    optimizer.step()
    return loss.item()


def train(
    episodes: int,
    opponents: dict,
    role: int = PURSUER,
    opponent_weights: dict[str, float] | None = None,
    n_pursuers: int = 2,
    max_steps: int = 200,
    radius: int | None = None,
    novelty: float = 0.0,
    lr: float = 1e-3,
    gamma: float = 0.95,
    batch_size: int = 64,
    buffer_size: int = 20_000,
    warmup: int = 1_000,
    train_every: int = 4,
    target_sync: int = 250,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    seed: int = 10_000,
    init_state: dict | None = None,
) -> QNetwork:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = QNetwork()
    if init_state is not None:
        net.load_state_dict(init_state)
    target = QNetwork()
    target.load_state_dict(net.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    buffer = ReplayBuffer(buffer_size, Arena().observe(0).shape)
    weights = {**REWARD_WEIGHTS[role], "novelty": novelty}
    names = list(opponents)
    probs = None if opponent_weights is None else np.array([opponent_weights[n] for n in names]) / sum(opponent_weights[n] for n in names)
    captures, lengths, faced, losses, updates, total_steps = [], [], [], [], 0, 0

    def agent(obs: np.ndarray, _) -> int:
        if rng.random() < eps:
            action = int(rng.choice(legal_actions(obs)))
        else:
            with torch.no_grad():
                action = int(masked_q(net, torch.from_numpy(obs[None]), torch.from_numpy(legal_mask(obs)[None])).argmax())
        turns.append((obs, action))
        return action

    for episode in range(episodes):
        eps = max(eps_end, eps_start * (1 - episode / (0.6 * episodes)))
        name = names[rng.choice(len(names), p=probs)] if len(names) > 1 else names[0]
        arena = Arena(1, n_pursuers, seed + episode)
        learners = np.flatnonzero(arena.roles == role)

        steps = 0
        while not arena.caught() and steps < max_steps:
            turns, before = [], arena.positions.copy()
            play_round(arena, {role: agent, 1 - role: opponents[name]}, radius)
            steps += 1
            total_steps += 1
            captured = arena.caught()
            for i, (obs, action) in zip(learners, turns):
                cell = tuple(arena.positions[i])
                moved = cell != tuple(before[i])
                r = reward(captured, 1 / np.sqrt(arena.visits[role][cell]) if moved else 0.0, weights)
                next_obs = arena.observe(i, radius)
                buffer.add(obs, action, r, next_obs, captured, legal_mask(next_obs))

            if len(buffer) >= warmup and total_steps % train_every == 0:
                losses.append(update(net, target, optimizer, buffer.sample(batch_size, rng), gamma))
                updates += 1
                if updates % target_sync == 0:
                    target.load_state_dict(net.state_dict())

        captures.append(arena.caught())
        lengths.append(steps)
        faced.append(name)
        if (episode + 1) % max(1, episodes // 10) == 0:
            chunk = max(1, episodes // 10)
            loss = np.mean(losses[-1000:]) if losses else float("nan")
            line = (
                f"episode {episode + 1}/{episodes}, eps {eps:.2f}, capture rate {np.mean(captures[-chunk:]):.0%}, "
                f"mean steps {np.mean(lengths[-chunk:]):.1f}, loss {loss:.3f}"
            )
            if len(names) > 1:
                recent = list(zip(faced[-chunk:], captures[-chunk:]))
                per = [f"{n} {np.mean([c for f, c in recent if f == n]):.0%}" for n in names if any(f == n for f, _ in recent)]
                line += " | " + ", ".join(per)
            print(line)

    return net


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--episodes", type=int, default=2_000)
    parser.add_argument("--role", choices=ROLES, default="pursuer")
    parser.add_argument("-e", "--evader", nargs="+", choices=[*EVADER_STRATEGIES, "neuro"])
    parser.add_argument("-p", "--pursuer", nargs="+", choices=[*PURSUER_STRATEGIES, "neuro"])
    parser.add_argument("--vs", nargs="+", default=[])
    parser.add_argument("-s", "--seed", type=int, default=10_000)
    parser.add_argument("-np", "--pursuers", type=int, default=2)
    parser.add_argument("-m", "--max-steps", type=int, default=200)
    parser.add_argument("-r", "--radius", type=int)
    parser.add_argument("-o", "--out")
    parser.add_argument("-b", "--novelty", type=float, default=0.0)
    args = parser.parse_args()

    role = ROLES[args.role]
    if role == PURSUER and args.pursuer:
        parser.error("-p picks the opponent when training evaders, use -e with --role pursuer")
    if role == EVADER and args.evader:
        parser.error("-e picks the opponent when training pursuers, use -p with --role evader")
    if role == EVADER and args.novelty:
        parser.error("the novelty bonus is only meant for pursuers")
    from tag.mlp_ga import make_opponent  # here, not at the top: mlp_ga imports dqn

    chosen = args.pursuer if role == EVADER else args.evader
    opponents = {name: make_opponent(1 - role, name) for name in chosen or ([] if args.vs else ["greedy"])}
    for path in args.vs:
        check_checkpoint(path, 1 - role)
        opponents[Path(path).stem] = DQNAgent(1 - role, path)
    out = Path(args.out or DQN_PATHS[role])

    net = train(
        args.episodes,
        opponents,
        role=role,
        n_pursuers=args.pursuers,
        max_steps=args.max_steps,
        radius=args.radius,
        novelty=args.novelty,
        seed=args.seed,
    )
    checkpoint = {
        "state_dict": net.state_dict(),
        "role": args.role,
        "radius": args.radius,
        "novelty": args.novelty,
        "opponents": list(opponents),
        "episodes": args.episodes,
        "seed": args.seed,
        "n_pursuers": args.pursuers,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out)
    print(f"saved {out}")
