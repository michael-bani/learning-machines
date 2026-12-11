"""Moon landing, PPO. 8 inputs, 2x64 tanh, 6 actions."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import brain
from env import Lander
from nets import from_flat, to_flat
from ppo import PPO

ROLLOUT = 2048
LAYOUT = (False, False, False)


def evaluate(agent, flights):
    landed = 0
    for _ in range(flights):
        ship = Lander()
        while not ship.over:
            ship.step(agent.best(ship.state()))
        landed += ship.result == "landed"
    return landed / flights


def train(agent, steps):
    ship = Lander()
    best, weights = -1, None
    for it in range(1, steps // ROLLOUT + 1):
        rollout = [[] for _ in range(7)]
        for _ in range(ROLLOUT):
            state = ship.state()
            action, log_prob, value = agent.sample(state)
            reward = ship.step(action)
            terminal = ship.result in ("crash", "landed")
            next_value = 0.0 if terminal else agent.value(ship.state())
            row = (state, action, log_prob, value, reward, next_value, ship.over)
            for column, item in zip(rollout, row):
                column.append(item)
            if ship.over:
                ship = Lander()
        agent.update(*rollout)
        if it % 25 == 0:
            rate = evaluate(agent, 200)
            print(f"step {it * ROLLOUT}  landed {rate:.0%}", flush=True)
            if rate > best:
                best, weights = rate, to_flat(agent.actor, LAYOUT)
    if weights is not None:
        from_flat(agent.actor, weights, LAYOUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1_500_000)
    p.add_argument("--eval", metavar="BRAIN_JS", help="only evaluate saved weights")
    p.add_argument("--out", metavar="BRAIN_JS", help="write the trained actor")
    args = p.parse_args()
    torch.set_num_threads(1)

    agent = PPO(n_inputs=8, n_actions=6)
    if args.eval:
        from_flat(agent.actor, brain.load(args.eval), LAYOUT)
    else:
        train(agent, args.steps)
    print(f"1000 flights: landed {evaluate(agent, 1000):.1%}")
    if args.out:
        brain.save(args.out, "PRETRAINED", to_flat(agent.actor, LAYOUT))


if __name__ == "__main__":
    main()
