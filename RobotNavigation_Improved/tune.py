import itertools, csv
import main as m

# Separate development starts and seeds; never score candidates on final runs.
settings = [(.2,.99,.05),(.1,.95,.1),(.1,.9,.1),(.05,.95,.15),(.05,.9,.15),(.1,.8,.15),(.05,.85,.2),(.2,.9,.15)]
starts = [(0,3),(3,0),(5,3),(7,5)]

def tune():
    m.EPISODES = 80
    rows = []
    for alpha, gamma, eps in settings:
        m.ALPHA, m.GAMMA, m.EPSILON_END = alpha, gamma, eps
        row = dict(alpha=alpha, gamma=gamma, epsilon_end=eps)
        scores = []
        for method in m.PENALTIES:
            results = {0: [], .2: []}
            for seed in [10,11,12]:
                q, _ = m.train(method, seed)
                for slip in results:
                    results[slip].extend(m.evaluate(method, seed, slip, q, starts))
            for slip, trials in results.items():
                for outcome in ['success','hazard','timeout']:
                    rate = sum(r['outcome']==outcome for r in trials)/len(trials)
                    row[f'{method}_{slip}_{outcome}'] = rate
                    if outcome == 'success': scores.append(rate)
        row['mean_success'] = sum(scores)/len(scores)
        rows.append(row)
        print(alpha, gamma, eps, round(row['mean_success'], 3), flush=True)
    m.OUTPUT.mkdir(exist_ok=True)
    m.write_csv('development.csv', rows)

if __name__ == '__main__':
    tune()
