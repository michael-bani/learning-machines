"""2048 rules."""
import numpy as np
from numba import njit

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
def spawn(board):
    empty = np.flatnonzero(board == 0)
    if len(empty):
        board[empty[np.random.randint(len(empty))]] = 1 if np.random.random() < 0.9 else 2
