import csv
import json
import matplotlib.pyplot as plt
from environment import GRID, COLORS
from main import OUTPUT

# Change these values to replay a different saved episode.
method, seed, slip, episode = 'shaped', 20, 0.0, 3
with (OUTPUT/'evaluation.csv').open() as f:
    row = next(r for r in csv.DictReader(f) if r['method']==method and int(r['seed'])==seed and float(r['slip'])==slip and int(r['episode'])==episode)
path = json.loads(row['path'])
plt.ion()
for i, (r, c) in enumerate(path):
    plt.clf()
    plt.imshow(GRID, cmap=COLORS, vmin=0, vmax=4)
    plt.plot([p[1] for p in path[:i+1]], [p[0] for p in path[:i+1]], 'b-')
    plt.plot(c, r, 'bo')
    plt.title(f'{method}: step {i} - ' + (row['outcome'] if i==len(path)-1 else 'moving'))
    plt.pause(.15)
plt.ioff()
plt.show()
