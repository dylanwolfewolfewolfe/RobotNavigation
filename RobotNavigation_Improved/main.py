import csv
import json
import random
from pathlib import Path
from environment import GRID, GOAL, TRAIN_STARTS, HELD_OUT_STARTS, MAX_STEPS, move, step

SEEDS = range(20, 25)
ALPHA = .05
GAMMA = .9
EPSILON_END = .15
BUDGET = 50000
EPISODES = 200
PENALTIES = {'sparse': 0, 'shaped': -0.01}
METHODS = ['random', 'planner', 'sparse', 'shaped']
OUTPUT = Path(__file__).parent / 'results'


def distances_to_goal():
    distances = {GOAL: 0}
    queue = [GOAL]
    for state in queue:
        for action in range(4):
            nxt = move(state, action)
            if GRID[nxt[0]][nxt[1]] == 0 and nxt not in distances:
                distances[nxt] = distances[state] + 1
                queue.append(nxt)
    return distances


DISTANCES = distances_to_goal()


def choose(method, state, q, epsilon, rng):
    if method == 'random' or (epsilon > 0 and rng.random() < epsilon):
        return rng.randrange(4)
    if method == 'planner':
        return rng.choice([a for a in range(4) if DISTANCES.get(move(state, a), float('inf')) < DISTANCES[state]])
    values = q[state[0]][state[1]]
    return rng.choice([a for a in range(4) if values[a] == max(values)])


def update(q, state, action, reward, nxt, terminal):
    row, col = state
    old = q[row][col][action]
    future = 0 if terminal else max(q[nxt[0]][nxt[1]])
    q[row][col][action] = old + ALPHA * (reward + GAMMA * future - old)


def outcome(state, terminal, steps):
    if terminal:
        return 'success' if state == GOAL else 'hazard'
    return 'timeout' if steps == MAX_STEPS else 'budget_cutoff'


def train(method, seed):
    q = [[[0.0]*4 for _ in range(8)] for _ in range(8)]
    actions, starts, slips = [random.Random(seed + i) for i in (100, 200, 300)]
    total, episode, logs = 0, 0, []
    while total < BUDGET:
        state = starts.choice(TRAIN_STARTS)
        episode += 1
        for n in range(1, MAX_STEPS + 1):
            epsilon = max(EPSILON_END, 1 - (1 - EPSILON_END) * total / BUDGET)
            action = choose(method, state, q, epsilon, actions)
            nxt, reward, terminal, _ = step(state, action, .1, PENALTIES[method], slips)
            update(q, state, action, reward, nxt, terminal)
            state, total = nxt, total + 1
            if terminal or n == MAX_STEPS or total == BUDGET:
                logs.append(dict(method=method, seed=seed, episode=episode, training_steps=total,
                                 episode_steps=n, epsilon=epsilon, outcome=outcome(state, terminal, n)))
                break
    return q, logs


def evaluate(method, seed, slip, q, start_cells=None):
    if start_cells is None:
        start_cells = TRAIN_STARTS + HELD_OUT_STARTS
    starts = start_cells * (EPISODES // len(start_cells))
    random.Random(seed + 400).shuffle(starts)
    rows = []
    for i, start in enumerate(starts):
        actions = random.Random(seed * 100000 + i + 500)
        slips = random.Random(seed * 100000 + i + 10000)
        state, path, requested, actual = start, [start], [], []
        for n in range(1, MAX_STEPS + 1):
            action = choose(method, state, q, 0, actions)
            state, _, terminal, direction = step(state, action, slip, PENALTIES.get(method, 0), slips)
            path.append(state)
            requested.append(action)
            actual.append(direction)
            if terminal:
                break
        rows.append(dict(method=method, seed=seed, slip=slip, episode=i+1, start_row=start[0], start_col=start[1],
                         start_type='held_out' if start in HELD_OUT_STARTS else 'training', outcome=outcome(state, terminal, n),
                         steps=n, shortest_steps=DISTANCES[start], slips=sum(a != b for a,b in zip(requested, actual)),
                         blocked=sum(a == b for a,b in zip(path, path[1:])), path=json.dumps(path),
                         requested=json.dumps(requested), actual=json.dumps(actual)))
    return rows


def write_csv(name, rows):
    with (OUTPUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(exist_ok=True)
    tables, training, testing = {}, [], []
    for seed in SEEDS:
        for method in PENALTIES:
            q, logs = train(method, seed)
            tables[f'{method}_{seed}'] = q
            training.extend(logs)
        for method in METHODS:
            for slip in (0.0, .2):
                testing.extend(evaluate(method, seed, slip, tables.get(f'{method}_{seed}')))
        print('Finished seed', seed)
    write_csv('training.csv', training)
    write_csv('evaluation.csv', testing)
    (OUTPUT/'q_tables.json').write_text(json.dumps(tables))
    (OUTPUT/'config.json').write_text(json.dumps(dict(seeds=list(SEEDS), training_steps=BUDGET, evaluation_episodes=EPISODES,
        training_slip=.1, evaluation_slips=[0,.2], alpha=ALPHA, gamma=GAMMA, epsilon=f'linear 1.0 to {EPSILON_END}',
        training_starts=TRAIN_STARTS, held_out_starts=HELD_OUT_STARTS, penalties=PENALTIES, max_episode_steps=MAX_STEPS), indent=2))
    from plots import make_results
    make_results(OUTPUT)


if __name__ == '__main__':
    main()
