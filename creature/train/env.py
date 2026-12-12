"""Body growth and physics of the creature. Same as sim.js."""
import math

import numpy as np
from numba import njit

CELL, RADIUS, STEPS, SUB, MAX_NODES = 22, 7, 1200, 2, 18
PART_COST = 1  # fitness lost for every body part, so that bigger has to pay off
CONTACT_COST = 25  # fitness lost per body part touching the ground, on average over the run
JUMP_BONUS = 3  # fitness for every pixel a part is lifted off the ground near a pit
DT = 1 / 60 / SUB
# x, width, height, strength (0 = cannot be broken); a negative height is a pit
COURSE = np.array([[260, 22, 16, 0], [520, 40, 30, 0], [620, 70, -60, 0], [800, 18, 90, 250],
                   [1080, 40, 46, 0], [1190, 110, -60, 0], [1360, 18, 120, 800]], np.float64)
# the pits start narrow and widen, stage by stage, as creatures learn to cross them
PIT_SCALE = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
LAST_STAGE = len(PIT_SCALE) - 1


def course_at(stage):
    course = COURSE.copy()
    course[course[:, 2] < 0, 1] *= PIT_SCALE[stage]
    return course


def stage_goal(stage):
    """Distance that shows the first pit has been crossed with room to spare."""
    return COURSE[2, 0] + COURSE[2, 1] * PIT_SCALE[stage] + 30


NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))

# places of a triangular grid where a part may grow: q, r, x, y
SPOTS = [(q, r, q + r / 2, r * 0.866)
         for q in range(-3, 4) for r in range(-3, 4) if abs(-q - r) <= 3]
SPOTS.sort(key=lambda s: ((abs(s[0]) + abs(s[1]) + abs(s[0] + s[1])) / 2, s[3], s[2]))


def grow(body_net, max_nodes=MAX_NODES):
    """Ask the body network about every place and every link."""
    def ask(x, y):
        return body_net.activate((x / 3, abs(x) / 3, y / 3, math.hypot(x, y) / 3), 3)

    nodes, at = [(0, 0, 0.0, 0.0)], {(0, 0): 0}
    for q, r, x, y in SPOTS:
        if (q, r) == (0, 0) or len(nodes) >= max_nodes:
            continue
        if not any((q + a, r + b) in at for a, b in NEIGHBOURS) or ask(x, y)[0] <= 0:
            continue
        at[q, r] = len(nodes)
        nodes.append((q, r, x, y))

    links = []  # a, b, muscle, phase, brace
    for i, (q, r, x, y) in enumerate(nodes):
        for a, b in NEIGHBOURS:
            j = at.get((q + a, r + b))
            if j is None or j <= i:
                continue
            _, muscle, phase = ask((x + nodes[j][2]) / 2, (y + nodes[j][3]) / 2)
            links.append((i, j, muscle > 0, phase * math.pi, False))

    # weak braces between second neighbours keep thin limbs from folding
    near = [set() for _ in nodes]
    for a, b, *_ in links:
        near[a].add(b)
        near[b].add(a)
    links += [(i, j, False, 0.0, True)
              for i in range(len(nodes)) for j in range(i + 1, len(nodes))
              if j not in near[i] and any(j in near[k] for k in near[i])]
    return nodes, links


def compile_net(net, n_inputs):
    """Muscle network as arrays: for every node in order, its incoming connections."""
    index = {i: i for i in range(n_inputs + 1)}
    for node in net.order:
        index[node] = len(index)
    start, source, weight = [0], [], []
    for node in net.order:
        for c in net.conns:
            if c[3] and c[1] == node:
                source.append(index[c[0]])
                weight.append(c[2])
        start.append(len(source))
    return (np.array(start), np.array(source, np.int64), np.array(weight, np.float64),
            index[n_inputs + 1])


@njit
def activate(values, n_inputs, start, source, weight):
    for k in range(len(start) - 1):
        z = 0.0
        for i in range(start[k], start[k + 1]):
            z += values[source[i]] * weight[i]
        values[n_inputs + 1 + k] = math.tanh(z)


@njit
def simulate(course, pos, grid, ends, muscle, brace, phase, rest, start, source, weight, output):
    """Run one creature along the course and return its fitness."""
    n = len(pos)
    vel = np.zeros((n, 2))
    touch = np.zeros(n)
    pull, want = np.zeros(len(ends)), np.zeros(len(ends))
    strength = course[:, 3].copy()
    values = np.zeros(9 + len(start) - 1)
    first = pos[:, 0].mean()
    best, damage, mark, lift, contact = first, 0.0, 0.0, 0.0, 0.0

    for t in range(STEPS):
        if t % 4 == 0:
            middle = pos[:, 0].mean()
            ahead = -1
            for o in range(len(course)):
                broken = course[o, 3] > 0 and strength[o] <= 0
                if course[o, 0] + course[o, 1] > middle and not broken:
                    ahead = o
                    break
            for k in range(len(ends)):
                if not muscle[k]:
                    continue
                a, b = ends[k, 0], ends[k, 1]
                clock = t / 60 * math.pi * 3 + phase[k]
                values[0] = (grid[a, 0] + grid[b, 0]) / 2
                values[1] = (grid[a, 1] + grid[b, 1]) / 2
                values[2] = math.sin(clock)
                values[3] = math.cos(clock)
                values[4] = 1.0 if touch[a] or touch[b] else 0.0
                values[5] = min(1.0, (pos[a, 1] + pos[b, 1]) / 200)
                values[6] = min(2.0, (course[ahead, 0] - middle) / 100) if ahead >= 0 else 2.0
                values[7] = course[ahead, 2] / 60 if ahead >= 0 else 0.0
                values[8] = 1.0
                activate(values, 8, start, source, weight)
                want[k] = values[output]

        # muscles cannot jump to a new length at once
        for k in range(len(ends)):
            if muscle[k]:
                pull[k] += max(-0.12, min(0.12, want[k] - pull[k]))

        for _ in range(SUB):
            for k in range(len(ends)):
                a, b = ends[k, 0], ends[k, 1]
                dx, dy = pos[b, 0] - pos[a, 0], pos[b, 1] - pos[a, 1]
                d = math.hypot(dx, dy)
                if d == 0:
                    d = 1.0
                ux, uy = dx / d, dy / d
                length = rest[k] * (1 + 0.4 * pull[k])
                stiffness, friction = (60, 2) if brace[k] else (900, 14)
                closing = (vel[b, 0] - vel[a, 0]) * ux + (vel[b, 1] - vel[a, 1]) * uy
                f = (stiffness * (d - length) + friction * closing) * DT
                vel[a, 0] += f * ux
                vel[a, 1] += f * uy
                vel[b, 0] -= f * ux
                vel[b, 1] -= f * uy
            for i in range(n):
                vel[i, 1] -= 700 * DT
                vel[i, 0] *= 0.9995
                vel[i, 1] *= 0.9995
                v = math.hypot(vel[i, 0], vel[i, 1])
                if v > 600:
                    vel[i, 0] *= 600 / v
                    vel[i, 1] *= 600 / v
                pos[i, 0] += vel[i, 0] * DT
                pos[i, 1] += vel[i, 1] * DT
                touch[i] = 0
                over_pit = False
                for o in range(len(course)):
                    if course[o, 2] < 0 and course[o, 0] < pos[i, 0] < course[o, 0] + course[o, 1]:
                        over_pit = True
                if pos[i, 1] < RADIUS and not over_pit:
                    pos[i, 1] = RADIUS
                    touch[i] = 1
                    if vel[i, 1] < 0:
                        vel[i, 1] = 0
                    vel[i, 0] *= 0.8
                for o in range(len(course)):
                    hard = course[o, 3]
                    if course[o, 2] < 0 or (hard > 0 and strength[o] <= 0):
                        continue
                    left, right = course[o, 0] - RADIUS, course[o, 0] + course[o, 1] + RADIUS
                    top = course[o, 2] + RADIUS
                    if pos[i, 0] <= left or pos[i, 0] >= right or pos[i, 1] >= top:
                        continue
                    # push out by the shortest way: left, right or up
                    to_left, to_right = pos[i, 0] - left, right - pos[i, 0]
                    up = top - pos[i, 1]
                    if up < to_left and up < to_right:
                        pos[i, 1] = top
                        touch[i] = 1
                        if vel[i, 1] < 0:
                            vel[i, 1] = 0
                        vel[i, 0] *= 0.9
                    else:
                        side = -1 if to_left < to_right else 1
                        pos[i, 0] = left if side < 0 else right
                        hit = -vel[i, 0] * side
                        if hard > 0 and hit > 35:
                            dealt = min(strength[o], hit - 35)
                            strength[o] -= dealt
                            damage += dealt / hard
                        if hit > 0:
                            vel[i, 0] = -vel[i, 0] * 0.3
        contact += touch.sum()
        best = max(best, pos[:, 0].mean())
        # near a pit, reward every pixel the lowest part rises above the ground
        for o in range(len(course)):
            if course[o, 2] < 0 and course[o, 0] - 80 < pos[:, 0].mean() < course[o, 0] + course[o, 1]:
                lift = max(lift, min(40.0, pos[:, 1].min() - RADIUS))
        # fell into a pit
        if pos[:, 1].mean() < 0:
            break
        # stop creatures that are no longer getting anywhere
        if t % 360 == 359:
            now = best + damage * 100
            if now - mark < 8:
                break
            mark = now
    reach = max(0.0, best - first)
    return reach + damage * 120 + JUMP_BONUS * lift - n * PART_COST - CONTACT_COST * contact / (t + 1), reach


def fitness(body_net, muscle_net, max_nodes=MAX_NODES, stage=LAST_STAGE):
    nodes, links = grow(body_net, max_nodes)
    if len(nodes) == 1:
        return 0.0, 0.0
    low = min(y * CELL for *_, y in nodes)
    pos = np.array([[x * CELL, y * CELL - low + RADIUS] for *_, x, y in nodes])
    grid = np.array([[x / 3, y / 3] for *_, x, y in nodes])
    ends = np.array([[a, b] for a, b, *_ in links])
    rest = np.array([math.hypot(*(pos[a] - pos[b])) for a, b, *_ in links])
    return simulate(course_at(stage), pos, grid, ends,
                    np.array([link[2] for link in links]), np.array([link[4] for link in links]),
                    np.array([link[3] for link in links]), rest, *compile_net(muscle_net, 8))
