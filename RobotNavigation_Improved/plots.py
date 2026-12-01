import csv, json
from pathlib import Path
from itertools import product
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from environment import GRID
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
def make_results(output):
    config = json.loads((output/'config.json').read_text())
    seeds, budget = config['seeds'], config['training_steps']
    training, test = read(output/'training.csv'), read(output/'evaluation.csv')
    methods = ['random', 'planner', 'sparse', 'shaped']
    per_seed, summary = [], []
    for method, slip, group in product(methods, [0., .2], ['all', 'training', 'held_out']):
        runs = []
        for seed in seeds:
            rows = [r for r in test if r['method']==method and float(r['slip'])==slip and int(r['seed'])==seed and (group=='all' or r['start_type']==group)]
            n = len(rows)
            s, h, t = [sum(r['outcome']==o for r in rows) for o in ['success', 'hazard', 'timeout']]
            steps = [int(r['steps']) for r in rows if r['outcome']=='success']
            runs.append(dict(n=n, successes=s, hazards=h, timeouts=t, success_pct=100*s/n, hazard_pct=100*h/n, timeout_pct=100*t/n, successful_mean_steps=np.mean(steps) if steps else None))
            per_seed.append(dict(method=method, slip=slip, start_group=group, seed=seed, **runs[-1]))
        row = dict(method=method, slip=slip, start_group=group)
        row.update({key:sum(r[key] for r in runs) for key in ['n', 'successes', 'hazards', 'timeouts']})
        for key in ['success_pct', 'hazard_pct', 'timeout_pct', 'successful_mean_steps']:
            values = [r[key] for r in runs if r[key] is not None]
            row[key+'_mean'] = np.mean(values) if values else None
            row[key+'_sd'] = np.std(values, ddof=1) if len(values)>1 else None
        row['seeds_with_success'] = sum(r['successes']>0 for r in runs)
        summary.append(row)
    write(output/'per_seed.csv', per_seed); write(output/'summary.csv', summary)

    for method in ['sparse', 'shaped']:
        x, y, sd = [], [], []
        for end in np.linspace(budget/10, budget, 10):
            rates = []
            for seed in seeds:
                rows = [r for r in training if r['method']==method and int(r['seed'])==seed and end-budget/10<int(r['training_steps'])<=end and r['outcome']!='budget_cutoff']
                if rows:
                    rates.append(100*sum(r['outcome']=='success' for r in rows)/len(rows))
            if rates:
                x.append(end); y.append(np.mean(rates)); sd.append(np.std(rates, ddof=1) if len(rates)>1 else 0)
        plt.errorbar(x, y, yerr=sd, label=method)
    plt.xlabel('Training steps'); plt.ylabel('Success rate (%)'); plt.title('Mean and standard deviation'); plt.legend()
    plt.savefig(output/'learning_curves.png'); plt.close()

    colors = ListedColormap(['white', 'gray', 'red', 'green'])
    tables = json.loads((output/'q_tables.json').read_text())
    fig, axes = plt.subplots(2, len(seeds), figsize=(13, 6))
    for ax, (method, seed) in zip(axes.flat, product(['sparse', 'shaped'], seeds)):
        ax.imshow(GRID, cmap=colors, vmin=0, vmax=3); ax.set_title(f'{method} {seed}')
        q = np.array(tables[f'{method}_{seed}'])
        for r, c in np.argwhere(np.array(GRID)==0):
            ax.text(c, r, ''.join('↑→↓←'[a] for a in np.flatnonzero(q[r,c]==max(q[r,c]))), ha='center', va='center', fontsize=7)
    fig.tight_layout(); plt.savefig(output/'policy_maps.png'); plt.close()

    examples = [next((r for r in test if r['method']==m and float(r['slip'])==.2 and r['outcome']==o), None) for m,o in product(methods, ['hazard', 'timeout'])]
    examples = [r for r in examples if r is not None]
    examples += [r for r in test if r['outcome']=='success' and int(r['steps'])>int(r['shortest_steps'])][:max(0,6-len(examples))]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    notes = []
    for ax, r in zip(axes.flat, examples[:6]):
        path = np.array(json.loads(r['path']))
        ax.imshow(GRID, cmap=colors, vmin=0, vmax=3); ax.plot(path[:,1], path[:,0], '-o', markersize=2)
        ax.plot(*path[0][::-1], 's'); ax.plot(*path[-1][::-1], 'x')
        ax.set_title(f"{r['method']} {r['outcome']}, {r['steps']} steps\nSeed {r['seed']}, episode {r['episode']}, slip {r['slip']}")
        reason = f"{r['outcome']} at {path[-1].tolist()}; {r['slips']} slips, {r['blocked']} blocked moves, {len(path)-len(set(map(tuple,path)))} repeated positions."
        if r['outcome']=='hazard': reason += ' Final move slipped.' if json.loads(r['actual'])[-1]!=json.loads(r['requested'])[-1] else ' Final move matched request.'
        if r['outcome']=='success': reason += f" {int(r['steps'])-int(r['shortest_steps'])} extra steps."
        notes.append(dict(case=len(notes)+1, **{k:r[k] for k in ['method','seed','slip','episode','outcome','steps']}, analysis=reason, path=r['path']))
    plt.tight_layout(); plt.savefig(output/'trajectories.png'); plt.close()
    if notes: write(output/'trajectory_analysis.csv', notes)

if __name__ == '__main__':
    make_results(Path(__file__).parent/'results')
