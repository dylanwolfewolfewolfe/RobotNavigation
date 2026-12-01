# Project 5B — Robot Navigation by Trial and Error

## Run in VS Code (Windows)

1. Extract the ZIP to a normal folder and open in your IDE or VsCode (Make sure it can run python)
2. Open Terminal > New Terminal. Use the powershell terminal to run commands
3. Install the dependencies and run:

```text
python -m pip install -r requirements.txt
python -m unittest -v
python main.py
```

## Files

- `environment.py`: 8 x 8 grid, movement, stochastic slip, rewards, reset, and 100-step episode limit.
- `agents.py`: Q-table, epsilon-greedy action selection, Q-learning update, and BFS shortest path controller.
- `main.py`: training and testing; stores seeds, settings, trajectories, and trained Q-tables.
- `plots.py`: reads saved CSV and JSON data to regenerate all plots and summaries.
- `demo.py`: animated playback of recorded evaluation trajectories.
- `test_environment.py`: six correctness tests; `test_log.txt` records the actual test run.
- `results/`: raw training and evaluation logs, five-seed summaries, saved Q-tables, seven plots, and six trajectory analyses.

#run demo.py in order to see playback
#method, seed, slip, episode = 'shaped', 0, .2, 1 (change these values in demo.py to see different playback)