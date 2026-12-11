"""Self-driving car, double DQN. 11 inputs, 2x64 ReLU, 9 actions."""
import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import brain
from dqn import DQN
from env import Drive
from nets import from_flat, mlp, to_flat

SIZES, LAYOUT = (11, 64, 64, 9), (True, True, False)


def evaluate(agent, trips):
    results = []
    for _ in range(trips):
        car = Drive()
        while not car.over:
            car.step(agent.act(car.state()))
        results.append(car.result)
    return results.count("arrived") / trips, results.count("crash") / trips


def train(agent, steps):
    car, state = Drive(), None
    best, weights = 0, None
    for n in range(1, steps + 1):
        if state is None:
            state = car.state()
        if random.random() < max(0.05, 1 - (n - 1) / 15_000):
            # throttle half of the time, so early exploration covers ground
            pedal = 0 if random.random() < 0.5 else random.choice((1, 2))
            action = random.randrange(3) * 3 + pedal
        else:
            action = agent.act(state)
        reward = car.step(action)
        state2 = car.state()
        done = car.result in ("crash", "arrived")
        agent.memory.push(state, action, reward, None if done else state2)
        state = state2
        if n % 4 == 0 and agent.memory.len > 500:
            agent.opt.param_groups[0]["lr"] = max(1e-4, 1e-3 * 0.5 ** (n / 150_000))
            agent.train(32)
        if car.over:
            car, state = Drive(), None
        if n % 30_000 == 0:
            arrived, crashed = evaluate(agent, 150)
            print(f"step {n}  arrived {arrived:.0%}  crashed {crashed:.0%}", flush=True)
            if arrived > best:
                best, weights = arrived, to_flat(agent.net, LAYOUT)
            if arrived >= 0.99:
                break
    if weights is not None:
        from_flat(agent.net, weights, LAYOUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=900_000)
    p.add_argument("--eval", metavar="BRAIN_JS", help="only evaluate saved weights")
    p.add_argument("--out", metavar="BRAIN_JS", help="write the trained weights")
    args = p.parse_args()
    torch.set_num_threads(1)

    net = mlp(SIZES, gains=(3**0.5, 3**0.5, 3**0.5 / 2))
    agent = DQN(net, SIZES[0], memory=40_000, gamma=0.95, lr=1e-3, clip=2, double=True)
    if args.eval:
        from_flat(net, brain.load(args.eval), LAYOUT)
    else:
        train(agent, args.steps)
    arrived, crashed = evaluate(agent, 500)
    print(f"500 trips: arrived {arrived:.1%}, crashed {crashed:.1%}")
    if args.out:
        brain.save(args.out, "PRETRAINED", to_flat(net, LAYOUT))


if __name__ == "__main__":
    main()
