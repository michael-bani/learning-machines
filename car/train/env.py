"""Map, route guide, car physics and rewards. Same as main.js."""
import heapq
import math
import random

import numpy as np

W, H, HALF, CELL = 480, 600, 22, 8
GW, GH = W // CELL, H // CELL
RAYS = (-1.5, -0.6, 0, 0.6, 1.5)
REWARD = {"arrive": 10, "crash": -10, "progress": 1, "step": -0.05}

STREETS = [
    [(40, 40), (440, 40), (440, 560), (40, 560), (40, 40)],
    [(40, 180), (200, 180), (250, 150), (440, 150)],
    [(40, 330), (160, 330)],
    [(160, 180), (160, 460), (40, 460)],
    [(160, 330), (250, 300), (330, 330), (440, 330)],
    [(300, 40), (300, 150)],
    [(250, 300), (250, 440), (160, 460)],
    [(250, 440), (360, 440), (360, 560)],
    [(330, 330), (360, 440)],
    [(100, 40), (100, 110)],
    [(250, 500), (250, 560)],
]
ROUNDABOUT = (250, 300, 44)


def road_map():
    """Distance to the kerb for every pixel, 0 off the road."""
    y, x = np.mgrid[0:H, 0:W].astype(float)
    room = np.zeros((H, W))
    for street in STREETS:
        for (ax, ay), (bx, by) in zip(street, street[1:]):
            dx, dy = bx - ax, by - ay
            t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
            room = np.maximum(room, HALF - np.hypot(x - ax - t * dx, y - ay - t * dy))
    cx, cy, radius = ROUNDABOUT
    r = np.hypot(x - cx, y - cy)
    room = np.maximum(room, HALF - np.abs(r - radius))
    room[r < 18] = 0
    return np.ceil(np.maximum(room, 0)).astype(np.uint8)


ROOM = road_map().tobytes()


def clear(x, y):
    return ROOM[int(y) * W + int(x)] if 0 <= x < W and 0 <= y < H else 0


def centre(cell):
    return cell % GW * CELL + 4, cell // GW * CELL + 4


CELLS = [i for i in range(GW * GH) if clear(*centre(i)) >= 9]
OPEN = set(CELLS)
NEIGHBOURS = [
    [
        y * GW + x
        for y in range(max(0, c // GW - 1), min(GH, c // GW + 2))
        for x in range(max(0, c % GW - 1), min(GW, c % GW + 2))
        if y * GW + x != c
    ]
    for c in range(GW * GH)
]


def route(goal):
    """Dijkstra distance from every road cell to the goal."""
    dist = [1e9] * (GW * GH)
    dist[goal] = 0
    heap = [(0, goal)]
    while heap:
        d, c = heapq.heappop(heap)
        if d > dist[c]:
            continue
        for n in NEIGHBOURS[c]:
            if n not in OPEN:
                continue
            length = CELL * (1.414214 if (n % GW != c % GW and n // GW != c // GW) else 1)
            nd = d + length * (1.6 if clear(*centre(n)) < 15 else 1)  # keep to the middle
            if nd < dist[n]:
                dist[n] = nd
                heapq.heappush(heap, (nd, n))
    return dist


def cell_at(x, y):
    c = int(y) // CELL * GW + int(x) // CELL
    if c in OPEN:
        return c
    return min(CELLS, key=lambda i: (centre(i)[0] - x) ** 2 + (centre(i)[1] - y) ** 2)


class Drive:
    def __init__(self):
        self.x, self.y = centre(random.choice(CELLS))
        self.v, self.t, self.over, self.result = 1.0, 0, False, ""
        goal = random.choice(CELLS)
        self.gx, self.gy = centre(goal)
        self.dist = route(goal)
        self.d = self.dist[cell_at(self.x, self.y)]
        px, py = self.ahead(4)
        self.a = math.atan2(py - self.y, px - self.x) + random.random() * 2 - 1

    def ahead(self, steps):
        """Point on the route a few cells further on."""
        c = cell_at(self.x, self.y)
        point = (self.gx, self.gy)
        for _ in range(steps):
            best = min(NEIGHBOURS[c], key=self.dist.__getitem__)
            if self.dist[best] >= self.dist[c]:
                break
            c, point = best, centre(best)
        return point

    def ray(self, offset):
        dx, dy = math.cos(self.a + offset) * 3, math.sin(self.a + offset) * 3
        x, y, n = self.x, self.y, 0
        while n < 40:
            x, y = x + dx, y + dy
            if not clear(x, y):
                break
            n += 1
        return n / 40

    def state(self):
        s = [self.ray(o) for o in RAYS]
        s.append(self.v / 4)
        for steps in (4, 11):
            px, py = self.ahead(steps)
            bearing = math.atan2(py - self.y, px - self.x) - self.a
            s += [math.sin(bearing), math.cos(bearing)]
        s.append(min(1, self.d / 200))
        return np.array(s, np.float32)

    def step(self, action):
        steer, pedal = action // 3 - 1, action % 3
        self.v = max(0.8, min(4, self.v + (0.15, 0, -0.35)[pedal]))
        self.a += steer * min(0.14, 0.3 / self.v)
        self.x += math.cos(self.a) * self.v
        self.y += math.sin(self.a) * self.v
        self.t += 1
        if not clear(self.x, self.y):
            self.over, self.result = True, "crash"
            return REWARD["crash"]
        if math.hypot(self.x - self.gx, self.y - self.gy) < 18:
            self.over, self.result = True, "arrived"
            return REWARD["arrive"]
        d = self.dist[cell_at(self.x, self.y)]
        reward = (self.d - d) / 8 * REWARD["progress"] + REWARD["step"]
        if clear(self.x, self.y) < 8:
            reward -= 0.3
        self.d = d
        if self.t > 900:
            self.over, self.result = True, "lost"
        return reward
