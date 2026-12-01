import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# 0 = empty, 1 = wall, 2 = hazard, 3 = goal
GRID = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 2, 0, 1, 0],
    [0, 0, 0, 0, 2, 0, 1, 0],
    [0, 2, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 1, 1, 2, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 2, 0, 1, 0, 2, 0],
    [0, 0, 0, 0, 0, 0, 0, 3]
]
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
GOAL = (7, 7)
TRAIN_STARTS = [(0, 0), (0, 7), (5, 0), (7, 3)]
HELD_OUT_STARTS = [(2, 3), (3, 6), (5, 5), (7, 0)]
MAX_STEPS = 100
COLORS = ListedColormap(['white', 'gray', 'red', 'green', 'blue'])


def move(state, action):
    row, col = state
    dr, dc = ACTIONS[action]
    r, c = row + dr, col + dc
    if 0 <= r < 8 and 0 <= c < 8 and GRID[r][c] != 1:
        return r, c
    return state


def step(state, action, slip, penalty, rng):
    u = rng.random()
    if u < slip / 2:
        action = (action - 1) % 4
    elif u < slip:
        action = (action + 1) % 4
    state = move(state, action)
    cell = GRID[state[0]][state[1]]
    reward = 1 if cell == 3 else -1 if cell == 2 else penalty
    return state, reward, cell in (2, 3), action


if __name__ == '__main__':
    board = [row.copy() for row in GRID]
    board[0][0] = 4
    plt.imshow(board, cmap=COLORS, vmin=0, vmax=4)
    plt.show()
