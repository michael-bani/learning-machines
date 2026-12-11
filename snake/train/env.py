"""Snake rules, network inputs and rewards. Same as main.js."""
import random

import numpy as np

N = 16
DX, DY = (0, 1, 0, -1), (-1, 0, 1, 0)
TURN = (0, 1, 3)  # straight, right, left
REWARD = {"eat": 10, "die": -10, "stall": -10, "move": 0}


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
