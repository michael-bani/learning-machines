"""2048, n-tuple network trained with TD(0) on afterstates and TC learning rates."""
import argparse
import time

import numpy as np
from numba import njit

import brain

TUPLES = np.array([
    [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5], [1, 2, 5, 6],
    [5, 6, 9, 10], [0, 1, 2, 4], [0, 1, 5, 6], [0, 1, 2, 5],
])


def symmetries():
    """Every tuple on the 8 rotations and reflections of the board."""
    out = np.zeros((len(TUPLES), 8, 4), np.int64)
    for t, cells in enumerate(TUPLES):
        for s in range(8):
            for k, p in enumerate(cells):
                r, c = divmod(int(p), 4)
                if s & 4:
                    c = 3 - c
                for _ in range(s & 3):
                    r, c = c, 3 - r
                out[t, s, k] = r * 4 + c
    return out


SYM = symmetries()
N_FEATURES = len(TUPLES) * 8
N_WEIGHTS = len(TUPLES) << 16

# cell order of each line for the moves up, right, down, left
LINES = np.array([
    [[k * 4 + i if d == 0 else i * 4 + 3 - k if d == 1 else
      (3 - k) * 4 + i if d == 2 else i * 4 + k for k in range(4)] for i in range(4)]
    for d in range(4)
])


@njit
def move(board, d, out):
    """Slide the board into out. Returns the points, or -1 if nothing moved."""
    out[:] = 0
    points, changed = 0, False
    for i in range(4):
        line = LINES[d, i]
        n, last = 0, 0
        for p in line:
            v = board[p]
            if v == 0:
                continue
            if v == last and v < 15:
                out[line[n - 1]] += 1
                points += 1 << (v + 1)
                last = 0
            else:
                out[line[n]] = v
                last = v
                n += 1
        for p in line:
            changed |= out[p] != board[p]
    return points if changed else -1


@njit
def features(board, f):
    n = 0
    for t in range(SYM.shape[0]):
        for s in range(8):
            c = SYM[t, s]
            index = board[c[0]] | board[c[1]] << 4 | board[c[2]] << 8 | board[c[3]] << 12
            f[n] = (t << 16) + index
            n += 1


@njit
def value(w, board, f):
    features(board, f)
    v = 0.0
    for i in f:
        v += w[i]
    return v


@njit
def learn(w, e, a, board, error, f):
    # TC: each weight slows down when its errors stop agreeing in sign
    features(board, f)
    for i in f:
        rate = abs(e[i]) / a[i] if a[i] > 0 else 1.0
        w[i] += rate * error / N_FEATURES
        e[i] += error
        a[i] += abs(error)


@njit
def spawn(board):
    empty = np.flatnonzero(board == 0)
    if len(empty):
        board[empty[np.random.randint(len(empty))]] = 1 if np.random.random() < 0.9 else 2


@njit
def play(w, e, a, training):
    """One game. Returns the score and the largest exponent on the board."""
    f = np.zeros(N_FEATURES, np.int64)
    board, previous = np.zeros(16, np.int64), np.zeros(16, np.int64)
    after, tried = np.zeros(16, np.int64), np.zeros(16, np.int64)
    spawn(board)
    spawn(board)
    score, have_previous = 0, False
    while True:
        best, reward = -np.inf, -1
        for d in range(4):
            points = move(board, d, tried)
            if points >= 0:
                v = points + value(w, tried, f)
                if v > best:
                    best, reward = v, points
                    after[:] = tried
        if reward < 0:
            if training and have_previous:
                learn(w, e, a, previous, -value(w, previous, f), f)
            return score, board.max()
        if training and have_previous:
            error = reward + value(w, after, f) - value(w, previous, f)
            learn(w, e, a, previous, error, f)
        previous[:] = after
        have_previous = True
        score += reward
        board[:] = after
        spawn(board)


def run(w, e, a, games, training):
    scores, tiles = np.zeros(games), np.zeros(games, int)
    for i in range(games):
        scores[i], tiles[i] = play(w, e, a, training)
    rate = {t: np.mean(tiles >= t) for t in (10, 11)}
    return f"mean score {scores.mean():.0f}  1024: {rate[10]:.1%}  2048: {rate[11]:.1%}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=160_000)
    p.add_argument("--eval", metavar="BRAIN_JS", help="only evaluate saved weights")
    p.add_argument("--out", metavar="BRAIN_JS", help="write the trained weights")
    args = p.parse_args()

    w = np.zeros(N_WEIGHTS, np.float32)
    e, a = np.zeros_like(w), np.zeros_like(w)
    if args.eval:
        w[:] = brain.load(args.eval, np.int16)
    else:
        start, block = time.time(), 10_000
        for done in range(0, args.games, block):
            n = min(block, args.games - done)
            report = run(w, e, a, n, True)
            print(f"games {done + n}  {report}  {time.time() - start:.0f}s", flush=True)
    print("1000 games, no learning:", run(w, e, a, 1000, False))
    if args.out:
        q, scale = brain.quantize(w)
        brain.save(args.out, "BRAIN", q, scale)


if __name__ == "__main__":
    main()
