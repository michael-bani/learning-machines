"""Four in a row, n-tuple network trained by self-play with TC learning rates."""
import argparse
import time

import numpy as np
from numba import njit

import brain

# cell = column * 6 + row, row 0 at the bottom
# cell values: 0 empty, 1 empty and playable, 2 first player, 3 second player
DIRECTIONS = np.array([[1, 0], [0, 1], [1, 1], [1, -1]])
ORDER = np.array([3, 2, 4, 1, 5, 0, 6])


def tuples():
    """All lines of four, plus every 2x3 and 3x2 block."""
    out = []
    for dx, dy in DIRECTIONS.tolist():
        for c in range(7):
            for r in range(6):
                if 0 <= c + 3 * dx < 7 and 0 <= r + 3 * dy < 6:
                    out.append([(c + i * dx) * 6 + r + i * dy for i in range(4)])
    for c in range(5):  # 3 wide, 2 high
        for r in range(5):
            out.append([(c + x) * 6 + r + y for y in range(2) for x in range(3)])
    for c in range(6):  # 2 wide, 3 high
        for r in range(4):
            out.append([(c + x) * 6 + r + y for x in range(2) for y in range(3)])
    return out


def tables():
    """Cells, length and weight offset of every tuple, read normally and mirrored."""
    cells, length, offset, size = [], [], [], 0
    for t in tuples():
        for view in (t, [(6 - p // 6) * 6 + p % 6 for p in t]):
            cells.append(view + [0] * (6 - len(t)))
            length.append(len(t))
            offset.append(size)
        size += 4 ** len(t)
    return np.array(cells), np.array(length), np.array(offset), size


CELLS, LENGTH, OFFSET, N_WEIGHTS = tables()


@njit
def new_game():
    board, height = np.zeros(42, np.int64), np.zeros(7, np.int64)
    board[::6] = 1
    return board, height


@njit
def drop(board, height, c, n):
    board[c * 6 + height[c]] = 2 + (n & 1)
    height[c] += 1
    if height[c] < 6:
        board[c * 6 + height[c]] = 1


@njit
def undo(board, height, c):
    if height[c] < 6:
        board[c * 6 + height[c]] = 0
    height[c] -= 1
    board[c * 6 + height[c]] = 1


@njit
def won(board, height, c):
    r = height[c] - 1
    piece = board[c * 6 + r]
    for d in range(4):
        dx, dy = DIRECTIONS[d, 0], DIRECTIONS[d, 1]
        count = 1
        for s in (-1, 1):
            x, y = c + s * dx, r + s * dy
            while 0 <= x < 7 and 0 <= y < 6 and board[x * 6 + y] == piece:
                count += 1
                x, y = x + s * dx, y + s * dy
        if count >= 4:
            return True
    return False


@njit
def winning_move(board, height, n):
    for c in range(7):
        if height[c] < 6:
            drop(board, height, c, n)
            win = won(board, height, c)
            undo(board, height, c)
            if win:
                return c
    return -1


@njit
def features(board, f):
    for i in range(len(LENGTH)):
        index = 0
        for k in range(LENGTH[i]):
            index |= board[CELLS[i, k]] << (2 * k)
        f[i] = OFFSET[i] + index


@njit
def value(w, board, f):
    """From the first player's side, in -1..1."""
    features(board, f)
    v = 0.0
    for i in f:
        v += w[i]
    return np.tanh(v)


@njit
def learn(w, e, a, board, target, f):
    y = value(w, board, f)
    delta = (target - y) * (1 - y * y)
    for i in f:
        rate = abs(e[i]) / a[i] if a[i] > 0 else 1.0
        w[i] += rate * delta / len(f)
        e[i] += delta
        a[i] += abs(delta)


@njit
def greedy(w, board, height, n, f):
    """Win, else block, else the best valued move."""
    for player in (n, n + 1):
        c = winning_move(board, height, player)
        if c >= 0:
            return c
    sign = -1 if n & 1 else 1
    best, choice = -np.inf, -1
    for c in range(7):
        if height[c] < 6:
            drop(board, height, c, n)
            v = 0.0 if n == 41 else sign * value(w, board, f)
            undo(board, height, c)
            v += np.random.random() * 1e-4
            if v > best:
                best, choice = v, c
    return choice


@njit
def random_move(height):
    free = np.flatnonzero(height < 6)
    return free[np.random.randint(len(free))]


@njit
def self_play(w, e, a):
    f = np.zeros(len(LENGTH), np.int64)
    board, height = new_game()
    history = np.zeros((42, 42), np.int64)
    n, result = 0, 0.0
    while n < 42:
        if np.random.random() < 0.1 and winning_move(board, height, n) < 0:
            c = random_move(height)
        else:
            c = greedy(w, board, height, n, f)
        drop(board, height, c, n)
        history[n] = board
        n += 1
        if won(board, height, c):
            result = 1.0 if n & 1 else -1.0
            break
    # backwards from the result, mixed with the next estimate
    target = result
    for i in range(n - 2, -1, -1):
        target = 0.7 * target + 0.3 * value(w, history[i + 1], f)
        learn(w, e, a, history[i], target, f)


@njit
def negamax(w, board, height, n, depth, alpha, beta, use_net, f):
    if winning_move(board, height, n) >= 0:
        return 10.0 + depth
    if n == 42:
        return 0.0
    if depth == 0:
        if use_net:
            return (-1.0 if n & 1 else 1.0) * value(w, board, f)
        return np.random.random() * 1e-3
    best = -1e9
    for c in ORDER:
        if height[c] >= 6:
            continue
        drop(board, height, c, n)
        v = 0.0
        if n < 41:
            v = -negamax(w, board, height, n + 1, depth - 1, -beta, -alpha, use_net, f)
        undo(board, height, c)
        best = max(best, v)
        alpha = max(alpha, v)
        if alpha >= beta:
            break
    return best


@njit
def search(w, board, height, n, depth, use_net, f):
    c = winning_move(board, height, n)
    if c >= 0:
        return c
    best, choice = -1e9, -1
    for c in range(7):
        if height[c] < 6:
            drop(board, height, c, n)
            v = 0.0
            if n < 41:
                v = -negamax(w, board, height, n + 1, depth - 1, -1e9, 1e9, use_net, f)
            undo(board, height, c)
            v += np.random.random() * 1e-6
            if v > best:
                best, choice = v, c
    return choice


@njit
def match(w, depth, opponent_depth, games):
    """Network against a plain look-ahead player, from random two-move openings."""
    f = np.zeros(len(LENGTH), np.int64)
    wins = draws = 0
    for game in range(games):
        board, height = new_game()
        for n in range(2):
            drop(board, height, random_move(height), n)
        n, side = 2, game & 1
        while True:
            mine = (n & 1) == side
            c = search(w, board, height, n, depth if mine else opponent_depth, mine, f)
            drop(board, height, c, n)
            n += 1
            if won(board, height, c):
                wins += mine
                break
            if n == 42:
                draws += 1
                break
    return wins, draws


def report(w, tests):
    for depth, opponent, games in tests:
        wins, draws = match(w, depth, opponent, games)
        print(f"  depth {depth} vs plain depth {opponent}: "
              f"{wins} won, {draws} drawn, {games - wins - draws} lost", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=3_500_000)
    p.add_argument("--eval", metavar="BRAIN_JS", help="only evaluate saved weights")
    p.add_argument("--out", metavar="BRAIN_JS", help="write the trained weights")
    args = p.parse_args()

    w = np.zeros(N_WEIGHTS, np.float32)
    e, a = np.zeros_like(w), np.zeros_like(w)
    if args.eval:
        w[:] = brain.load(args.eval, np.int16)
    else:
        start, played, checkpoint = time.time(), 0, 50_000
        while played < args.games:
            for _ in range(min(checkpoint, args.games) - played):
                self_play(w, e, a)
            played, checkpoint = min(checkpoint, args.games), checkpoint * 2
            print(f"games {played}  {time.time() - start:.0f}s", flush=True)
            report(w, ((1, 4, 100),))
    report(w, ((1, 2, 500), (5, 6, 100), (7, 8, 60)))
    if args.out:
        q, scale = brain.quantize(w)
        brain.save(args.out, "BRAIN", q, scale)


if __name__ == "__main__":
    main()
