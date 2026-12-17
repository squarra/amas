import argparse

import pygame

from tag.arena import EVADER, PURSUER, Arena
from tag.dqn import DQNAgent
from tag.episode import evaluate, play_turn
from tag.mlp_ga import GA_PATH, GAPursuer
from tag.render import CELL, draw
from tag.strategies import EVADER_STRATEGIES, PURSUER_STRATEGIES


def main() -> None:
    evader_strategies = {**EVADER_STRATEGIES, "dqn": DQNAgent(EVADER)}
    pursuer_strategies = {**PURSUER_STRATEGIES, "dqn": DQNAgent(PURSUER), "neuro": GAPursuer(GA_PATH)}
    parser = argparse.ArgumentParser()
    parser.add_argument("-ne", "--evaders", type=int, default=1)
    parser.add_argument("-np", "--pursuers", type=int, default=2)
    parser.add_argument("-e", "--evader", choices=evader_strategies, default="greedy")
    parser.add_argument("-p", "--pursuer", choices=pursuer_strategies, default="greedy")
    parser.add_argument("-s", "--seed", type=int, default=0)
    parser.add_argument("-f", "--fps", type=int, default=8)
    parser.add_argument("-r", "--radius", type=int)
    parser.add_argument("-m", "--max-steps", type=int, default=200)
    parser.add_argument("-n", "--episodes", type=int)
    args = parser.parse_args()

    strategies = {EVADER: evader_strategies[args.evader], PURSUER: pursuer_strategies[args.pursuer]}
    if args.episodes:
        caught, steps, _ = evaluate(strategies, args.episodes, args.evaders, args.pursuers, args.seed, args.max_steps, args.radius)
        print(f"capture rate {caught.mean():.0%}, mean steps {steps.mean():.1f}")
        return

    arena = Arena(args.evaders, args.pursuers, args.seed)

    pygame.init()
    h, w = arena.walls.shape
    screen = pygame.display.set_mode((w * CELL, h * CELL))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)

    steps, team = 0, EVADER
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False

        if not arena.caught() and steps < args.max_steps:
            play_turn(arena, team, strategies[team], args.radius)  # one team per frame, so the turns are visible
            steps += team == PURSUER
            team = 1 - team

        draw(screen, arena, args.radius)
        screen.blit(font.render(f"{args.evader} vs {args.pursuer}", True, "black", "white"), (4, 4))
        pygame.display.flip()
        clock.tick(args.fps)

    pygame.quit()
