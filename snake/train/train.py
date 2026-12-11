"""Snake, DQN. 17 inputs, 256 ReLU, 3 actions."""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import brain
from dqn import DQN
from env import REWARD, Snake
from nets import from_flat, mlp, to_flat

SIZES, LAYOUT = (17, 256, 3), (True, False)


def evaluate(agent, games, seed):
    scores = []
    for i in range(games):
        game = Snake(random.Random(seed + i))
        while not game.over:
            game.step(agent.act(game.state()))
        scores.append(game.score)
    return float(np.mean(scores)), max(scores)


def train(agent, games):
    best, weights, steps = 0, None, 0
    game, played = Snake(), 0
    state = game.state()
    while played < games:
        eps = max(0.002, 0.4 * (1 - played / 80))
        action = random.randrange(3) if random.random() < eps else agent.act(state)
        result = game.step(action)
        state2 = game.state()
        agent.memory.push(state, action, REWARD[result], None if result == "die" else state2)
        state = state2
        if agent.memory.len >= 500:
            steps += 1
            if steps % 2 == 0:
                agent.train(64)
        if game.over:
            game = Snake()
            state = game.state()
            played += 1
            if played % 50 == 0:
                mean, top = evaluate(agent, 30, 1000)
                print(f"game {played}  mean {mean:.1f}  max {top}", flush=True)
                if mean > best:
                    best, weights = mean, to_flat(agent.net, LAYOUT)
    if weights is not None:
        from_flat(agent.net, weights, LAYOUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=1500)
    p.add_argument("--eval", metavar="BRAIN_JS", help="only evaluate saved weights")
    p.add_argument("--out", metavar="BRAIN_JS", help="write the trained weights")
    args = p.parse_args()
    torch.set_num_threads(1)

    net = mlp(SIZES, gains=(1, 1))
    agent = DQN(net, SIZES[0], memory=50_000, gamma=0.9, lr=1e-3, clip=5)
    if args.eval:
        from_flat(net, brain.load(args.eval), LAYOUT)
    else:
        train(agent, args.games)
    mean, top = evaluate(agent, 200, 50_000)
    print(f"200 unseen games: mean {mean:.1f}, max {top}")
    if args.out:
        brain.save(args.out, "PRETRAINED", to_flat(net, LAYOUT))


if __name__ == "__main__":
    main()
