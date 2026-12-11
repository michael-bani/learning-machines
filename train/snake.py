"""Snake, DQN. 17 inputs, 256 ReLU, 3 actions."""
import argparse
import random

import numpy as np
import torch

import brain
from dqn import DQN
from nets import from_flat, mlp, to_flat

N = 16
DX, DY = (0, 1, 0, -1), (-1, 0, 1, 0)
TURN = (0, 1, 3)  # straight, right, left
REWARD = {"eat": 10, "die": -10, "stall": -10, "move": 0}
SIZES, LAYOUT = (17, 256, 3), (True, False)


class Snake:
    def __init__(self, rng=random):
        self.rng = rng
        self.body = [(8, 8), (7, 8), (6, 8)]
        self.dir, self.score, self.idle, self.over = 1, 0, 0, False
        self.place()

    def hit(self, x, y, ignore_tail=False):
        if not (0 <= x < N and 0 <= y < N):
            return True
        return (x, y) in (self.body[:-1] if ignore_tail else self.body)

    def place(self):
        if len(self.body) >= N * N:
            self.over = True
            return
        while True:
            self.food = (self.rng.randrange(N), self.rng.randrange(N))
            if not self.hit(*self.food):
                return

    def ray(self, k):
        x, y = self.body[0]
        n = 0
        while True:
            x, y = x + DX[k], y + DY[k]
            if self.hit(x, y, True):
                return n / (N - 1)
            n += 1

    def room(self, k):
        """Share of the free board reachable after moving in direction k."""
        seen = set(self.body[:-1])
        x, y = self.body[0]
        stack, n = [(x + DX[k], y + DY[k])], 0
        while stack:
            x, y = stack.pop()
            if 0 <= x < N and 0 <= y < N and (x, y) not in seen:
                seen.add((x, y))
                n += 1
                stack += [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return n / max(1, N * N - len(self.body) + 1)

    def state(self):
        (x, y), d, (fx, fy) = self.body[0], self.dir, self.food
        ks = [(d + t) % 4 for t in TURN]
        return np.array(
            [self.hit(x + DX[k], y + DY[k], True) for k in ks]
            + [d == i for i in range(4)]
            + [fy < y, fy > y, fx < x, fx > x]
            + [self.ray(k) for k in ks]
            + [self.room(k) for k in ks],
            np.float32,
        )

    def step(self, action):
        self.dir = (self.dir + TURN[action]) % 4
        x, y = self.body[0]
        head = (x + DX[self.dir], y + DY[self.dir])
        eat = head == self.food
        if self.hit(*head, not eat):
            self.over = True
            return "die"
        self.body.insert(0, head)
        if eat:
            self.score, self.idle = self.score + 1, 0
            self.place()
            return "eat"
        self.body.pop()
        self.idle += 1
        if self.idle > N * N * 2:
            self.over = True
            return "stall"
        return "move"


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
