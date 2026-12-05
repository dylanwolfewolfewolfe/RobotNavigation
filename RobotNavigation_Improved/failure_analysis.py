import csv
import json
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).parent / "results"

with (RESULTS / "evaluation.csv").open() as f:
    data = list(csv.DictReader(f))

with (RESULTS / "q_tables.json").open() as f:
    tables = json.load(f)

directions = ["Up", "Right", "Down", "Left"]

rows = []

for r in data:
    if (
        r["method"] == "shaped"
        and int(r["seed"]) == 22
        and float(r["slip"]) == 0
        and r["outcome"] == "timeout"
    ):
        rows.append(r)

print("Seed 22 - Shaped Policy")
print("Deterministic movement")
print("Total timeouts:", len(rows))

starts = Counter(
    (r["start_row"], r["start_col"])
    for r in rows
)

print("\nTimeouts by starting position:")

for start, count in sorted(starts.items()):
    print(start, count)

print("\nRepresentative failure trajectories:")

seen = set()

for r in rows:
    start = (r["start_row"], r["start_col"])

    if start in seen:
        continue

    seen.add(start)

    path = [tuple(p) for p in json.loads(r["path"])]

    visited = Counter(path)

    state, visits = visited.most_common(1)[0]

    q_values = tables["shaped_22"][state[0]][state[1]]

    best_actions = [
        directions[i]
        for i, value in enumerate(q_values)
        if value == max(q_values)
    ]

    print("\nStarting position:", start)
    print("Episode:", r["episode"])
    print("Most visited cell:", state)
    print("Number of visits:", visits)
    print("Unique cells visited:", len(visited))
    print("Blocked moves:", r["blocked"])
    print("Q-values:", q_values)
    print("Preferred actions:", best_actions)
    print("First 15 positions:", path[:15])