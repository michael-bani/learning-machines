"""Four in a row rules.

cell = column * 6 + row, row 0 at the bottom
0 empty, 1 empty and playable, 2 first player, 3 second player
"""
import numpy as np
from numba import njit

DIRECTIONS = np.array([[1, 0], [0, 1], [1, 1], [1, -1]])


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
def random_move(height):
    free = np.flatnonzero(height < 6)
    return free[np.random.randint(len(free))]
