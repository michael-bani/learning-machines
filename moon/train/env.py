"""Lander physics, network inputs and rewards. Same as main.js."""
import math
import random

import numpy as np

W, GROUND, PAD, SKIP = 480, 540, 44, 4
REWARD = {"land": 10, "crash": -6, "approach": 1, "engine": -0.004}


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
