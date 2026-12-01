import random
from environment import GRID, GOAL, MAX_STEPS, TRAIN_STARTS, HELD_OUT_STARTS, move, step
from main import DISTANCES, choose, update, outcome

rng = random.Random(123)
assert move((0, 0), 0) == (0, 0)
assert move((1, 0), 1) == (1, 0)
assert move((0, 0), 1) == (0, 1)
for penalty in (0, -.01):
    assert step((7, 6), 1, 0, penalty, rng)[:3] == (GOAL, 1, True)
    assert step((1, 3), 1, 0, penalty, rng)[:3] == ((1, 4), -1, True)
    assert step((0, 0), 0, 0, penalty, rng)[:3] == ((0, 0), penalty, False)
assert outcome((0, 0), False, MAX_STEPS) == 'timeout'
assert outcome(GOAL, True, MAX_STEPS) == 'success'
assert outcome((0, 0), False, 99) == 'budget_cutoff'
counts = [0]*4
for _ in range(10000):
    counts[step((0, 0), 0, .1, 0, rng)[3]] += 1
assert counts[2] == 0
assert all(abs(counts[a]/10000 - p) < .015 for a,p in [(0,.9),(1,.05),(3,.05)])
for start in TRAIN_STARTS + HELD_OUT_STARTS:
    state = start
    for _ in range(DISTANCES[start]):
        state = move(state, choose('planner', state, None, 0, rng))
    assert state == GOAL
q = [[[0.0]*4 for _ in range(8)] for _ in range(8)]
q[0][0][1], q[0][1][2] = .4, .6
update(q, (0,0), 1, -.01, (0,1), False)
assert abs(q[0][0][1] - .4065) < 1e-9
update(q, (0,0), 1, 1, (0,1), True)
assert abs(q[0][0][1] - .436175) < 1e-9
print('All environment and Q-learning tests passed.')
