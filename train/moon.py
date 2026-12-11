"""Moon landing, PPO. 8 inputs, 2x64 tanh, 6 actions."""
import argparse
import math
import random

import numpy as np
import torch

import brain
from nets import from_flat, to_flat
from ppo import PPO

W, GROUND, PAD, SKIP = 480, 540, 44, 4
REWARD = {"land": 10, "crash": -6, "approach": 1, "engine": -0.004}
ROLLOUT = 2048
LAYOUT = (False, False, False)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class Lander:
    def __init__(self):
        self.pad = 60 + random.random() * 360
        if random.random() < 0.45:  # take-off from the ground
            self.x, self.y = 30 + random.random() * 420, GROUND
            self.vx = self.vy = self.a = 0.0
            self.ground = True
        else:
            self.x, self.y = 40 + random.random() * 400, 60 + random.random() * 200
            self.vx, self.vy = (random.random() - 0.5) * 2, random.random() * 0.8
            self.a = (random.random() - 0.5) * 0.5
            self.ground = False
        self.t, self.over, self.result, self.thrust = 0, False, "", False
        self.phi = self.potential()

    def potential(self):
        dx, dy = (self.x - self.pad) / 100, (GROUND - self.y) / 100
        hover = clamp(abs(dx) - 0.3, 0, 1.5)  # stay high while far from the pad
        speed = math.hypot(self.vx, self.vy)
        return -(abs(dx) * 1.6 + abs(dy - hover) + speed * 0.5 + abs(self.a))

    def state(self):
        dx = self.x - self.pad
        return np.array(
            [dx / 240, clamp(dx / 50, -1, 1), (GROUND - self.y) / 300, self.vx / 2,
             self.vy / 2, self.a, self.ground, clamp(self.vx, -1, 1)],
            np.float32,
        )

    def frame(self, k):
        # 0 idle, 1 engine, 2 left, 3 right, 4 engine+left, 5 engine+right
        self.thrust = k == 1 or k >= 4
        turn = -1 if k in (2, 4) else 1 if k in (3, 5) else 0
        if self.ground:
            if not self.thrust:
                return
            self.ground = False
        self.a = clamp(self.a + turn * 0.035, -1.2, 1.2)
        if self.thrust:
            self.vx += math.sin(self.a) * 0.07
            self.vy -= math.cos(self.a) * 0.07
        self.vy += 0.03
        self.x += self.vx
        self.y += self.vy
        if self.x < 8 or self.x > W - 8 or self.y < -40:
            self.over, self.result = True, "crash"
        elif self.y >= GROUND:
            self.y = GROUND
            if not (self.vy < 1.3 and abs(self.vx) < 0.8 and abs(self.a) < 0.3):
                self.over, self.result = True, "crash"
                return
            self.ground = True
            self.vx = self.vy = self.a = 0.0
            if abs(self.x - self.pad) < PAD - 6:
                self.over, self.result = True, "landed"

    def step(self, action):
        for _ in range(SKIP):
            self.frame(action)
            if self.over:
                break
        self.t += 1
        phi = self.potential()
        reward = (phi - self.phi) * REWARD["approach"]
        self.phi = phi
        if self.result == "landed":
            reward += REWARD["land"]
        elif self.result == "crash":
            reward += REWARD["crash"]
        else:
            reward += -0.02 + (REWARD["engine"] if self.thrust else 0)
            if self.t > 350:
                self.over, self.result = True, "lost"
        return reward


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
