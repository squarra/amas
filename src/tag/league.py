import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from tag.arena import EVADER, PURSUER
from tag.dqn import ROLE_NAMES, DQNAgent, train
from tag.episode import evaluate
from tag.strategies import EVADER_STRATEGIES, PURSUER_STRATEGIES

VALIDATION_SEED = 1_000
FIELDS = ["generation", "role", "checkpoint", "opponent", "capture_rate", "mean_steps", "accepted", "train_seconds", "eval_seconds"]


class League:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.players = {PURSUER: dict(PURSUER_STRATEGIES), EVADER: dict(EVADER_STRATEGIES)}
        self.pools = {role: list(players) for role, players in self.players.items()}
        self.best = {PURSUER: None, EVADER: None}
        self.champion = {PURSUER: "random", EVADER: "random"}
        self.payoff = {}

    def match(self, pursuer: str, evader: str) -> tuple[float, float]:
        if (pursuer, evader) not in self.payoff:
            a = self.args
            strategies = {PURSUER: self.players[PURSUER][pursuer], EVADER: self.players[EVADER][evader]}
            caught, steps, _ = evaluate(strategies, a.validation, 1, a.pursuers, VALIDATION_SEED, a.max_steps, a.radius)
            self.payoff[pursuer, evader] = (float(caught.mean()), float(steps.mean()))
        return self.payoff[pursuer, evader]

    def result(self, role: int, name: str, opponent: str) -> tuple[float, float]:
        rate, steps = self.match(name, opponent) if role == PURSUER else self.match(opponent, name)
        return (rate, -steps) if role == PURSUER else (1 - rate, steps)

    def score(self, role: int, name: str) -> tuple[float, float]:
        results = [self.result(role, name, opponent) for opponent in self.pools[1 - role]]
        return float(np.mean([r[0] for r in results])), float(np.mean([r[1] for r in results]))

    def generation(self, gen: int, role: int, order: int, writer, log) -> None:
        a = self.args
        parent = self.best[role]
        opponents = {name: self.players[1 - role][name] for name in self.pools[1 - role]}
        weights = None if parent is None else {name: 1 - self.result(role, parent, name)[0] + 0.15 for name in opponents}
        seed = 10_000 + (2 * (gen - 1) + order) * max(a.episodes, 10_000)
        warm = parent is not None

        start = time.time()
        net = train(
            a.episodes,
            opponents,
            role=role,
            opponent_weights=weights,
            n_pursuers=a.pursuers,
            max_steps=a.max_steps,
            radius=a.radius,
            novelty=a.novelty if role == PURSUER else 0.0,
            lr=5e-4 if warm else 1e-3,
            warmup=3_000 if warm else 1_000,
            eps_start=0.3 if warm else 1.0,
            seed=seed,
            init_state=torch.load(self.path(role, parent))["state_dict"] if warm else None,
        )
        train_seconds = time.time() - start

        name = f"{ROLE_NAMES[role]}_gen{gen}"
        checkpoint = {
            "state_dict": net.state_dict(),
            "role": ROLE_NAMES[role],
            "radius": a.radius,
            "novelty": a.novelty if role == PURSUER else 0.0,
            "opponents": list(opponents),
            "episodes": a.episodes,
            "seed": seed,
            "n_pursuers": a.pursuers,
            "generation": gen,
            "parent": parent,
        }
        torch.save(checkpoint, self.path(role, name))
        self.players[role][name] = DQNAgent(role, str(self.path(role, name)))

        start = time.time()
        score = self.score(role, name)
        rival = self.champion[role]
        rival_score = self.score(role, rival)
        eval_seconds = time.time() - start
        accepted = score > rival_score if rival == "random" else score >= rival_score
        if accepted:
            self.pools[role].append(name)
            self.champion[role] = name
        if not warm or score >= self.score(role, parent):
            self.best[role] = name

        for opponent in self.pools[1 - role]:
            rate, steps = self.match(name, opponent) if role == PURSUER else self.match(opponent, name)
            writer.writerow([gen, ROLE_NAMES[role], name, opponent, rate, steps, accepted, round(train_seconds), round(eval_seconds)])
        log.flush()
        verdict = "joins the pool" if accepted else "not added"
        print(f"gen {gen} {ROLE_NAMES[role]}: win rate {score[0]:.0%} vs {rival} {rival_score[0]:.0%} on the current pool, {verdict}")

    def path(self, role: int, name: str) -> Path:
        return Path(self.args.out) / f"{name}.pt"

    def run(self) -> None:
        out = Path(self.args.out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "league.csv", "w", newline="") as log:
            writer = csv.writer(log)
            writer.writerow(FIELDS)
            for gen in range(1, self.args.generations + 1):
                for order, role in enumerate((PURSUER, EVADER)):
                    self.generation(gen, role, order, writer, log)
        print(f"pools: pursuers {self.pools[PURSUER]}, evaders {self.pools[EVADER]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--generations", type=int, default=4)
    parser.add_argument("-n", "--episodes", type=int, default=1_000)
    parser.add_argument("-v", "--validation", type=int, default=50)
    parser.add_argument("-np", "--pursuers", type=int, default=2)
    parser.add_argument("-m", "--max-steps", type=int, default=200)
    parser.add_argument("-r", "--radius", type=int)
    parser.add_argument("-b", "--novelty", type=float, default=0.0)
    parser.add_argument("-o", "--out", default="checkpoints")
    League(parser.parse_args()).run()
