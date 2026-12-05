# Project 5B: Robot Navigation by Trial and Error

## Run in VS Code (PowerShell)
Open this folder in VS Code and run:

```
py -3.15 -m pip install -r requirements.txt
py -3.15 test_environment.py
py -3.15 main.py
```

If the packages are unavailable for your Python 3.15 installation, use a stable Python version such as 3.12 and replace `-3.15` in the commands with `-3.12`. Use regular Windows Python, not MSYS2's Python. The pinned dependency versions are those used to generate the results.

- `environment.py`: map, movement and reward functions. Run directly to view the map.
- `main.py`: BFS, Q-learning, training and evaluation. Run to regenerate the original experimental results.
- `plots.py`: run directly to regenerate the three PNGs and summaries without retraining.
- `demo.py`: run to replay a saved evaluation episode. Defaults to a successful shaped Q-learning episode from (0,0) to the goal in 14 steps, with deterministic movement (seed 20, episode 3). Change method, seed, slip and episode to replay other runs. The displayed example is selected for illustration, not an estimate of overall performance.
- `test_environment.py`: basic assertions checking movement, rewards, time-limit handling, slip, reachability, and Q-learning calculations.
- `performance_analysis.py`: additional performance analysis by starting position and training seed, safety comparisons, and path efficiency calculations.
- `failure_analysis.py`: investigates deterministic policy failures using recorded trajectories and learned Q-values.

## Experiment
Question: does a step penalty change navigation efficiency and safety?
The map is fixed, with 8 x 8 cells, walls, hazards and a goal. Actions are up, right, down and left. During training, movement is 90% intended and 5% in each perpendicular direction. Walls and boundaries block movement. Goal (+1) and hazard (-1) terminate the episode. Other steps give 0 (sparse) or -0.01 (shaped). The episode limit is 100 steps.

Both designs train for 50,000 steps with each of five seeds (500,000 total). Learning rate is 0.05, discount is 0.90, and epsilon decreases linearly from 1 towards 0.15. These are shared settings for both reward designs, chosen using the separate development experiment below. Final seeds are 20–24. The final partial episode is labeled budget_cutoff and excluded from the learning curves. Four training starts and four held-out starts are listed in environment.py. Held-out means not used as an episode starting location during training, not necessarily unvisited during training.

Four methods (random, map-aware BFS planner, sparse Q-learning and shaped Q-learning) are evaluated at 0% and 20% slip, with 200 episodes per condition per seed (8,000 total). Each start appears 25 times per condition per seed. Start schedules and movement random streams are paired across conditions. Q-tables are frozen during evaluation and epsilon is zero, with random tie-breaking. The random baseline still selects random actions. The planner uses map knowledge to choose the shortest safe intended action from each observed cell, but slipping can still cause hazard entry.

## Q-learning
Q(s,a) = Q(s,a) + alpha * (reward + gamma * max Q(next_state) - Q(s,a))

Example: 0.4 + 0.05 * (-0.01 + 0.90 * 0.6 - 0.4) = 0.4065.
A goal or hazard removes the future value term. The 100-step timeout is a truncation, not a genuine terminal state, so training still bootstraps from the next state at that step.

## Results
The results folder contains the raw training and evaluation CSV files, per-seed and aggregate summaries, configuration, Q-tables, three required figures, and six trajectory analyses. The learning curve shows training success with exploration active; error bars are sample standard deviations across seeds. Successful-step means exclude failed episodes and seeds with no successes. Summary tables report all, training and held-out starts separately. Blank efficiency statistics indicate insufficient successful data.

The deterministic planner succeeds in every episode, but can slip into hazards at 20% slip. In the updated final evaluation, sparse Q-learning succeeds in 77.5% of deterministic episodes and 71.7% of slippery episodes; shaped Q-learning succeeds in 80.0% and 77.0%, respectively. Shaped timeout rates are 20.0% and 0.3%; sparse timeout rates are 22.5% and 7.7%. At 20% slip the shaped policy enters hazards in 22.7% of episodes versus 20.6% for sparse. Shaping is therefore not unambiguously safer. The revised policies still sometimes get stuck and results apply only to this map.

## Expanded Safety and Performance Analysis
Contributor: Abdulai Kamara

Additional analysis was conducted on the existing 4,000 sparse and shaped Q-learning evaluation episodes to investigate starting-position dependence, training-seed variability, path efficiency, and policy failures. The original environment, learning algorithm, training parameters, and evaluation data were not modified.

Run the following commands to reproduce the additional analysis using the saved results:

```
py performance_analysis.py
py failure_analysis.py
```

To save the failure investigation output:

```
py failure_analysis.py > results/failure_analysis_log.txt
```

The additional analysis generates the following files in the results folder:

- `per_start_analysis.csv`: success, hazard, timeout, and efficiency metrics for each starting position.
- `seed_analysis.csv`: performance metrics for each training seed.
- `efficiency_analysis.csv`: aggregate safety and path efficiency comparisons.
- `start_success_0.png` and `start_success_20.png`: success rates by starting position.
- `seed_success_0.png` and `seed_success_20.png`: success rates by training seed.
- `safety_comparison_0.png` and `safety_comparison_20.png`: comparison of success, hazard, and timeout rates.
- `failure_analysis_log.txt`: representative failure trajectories, repeated positions, blocked moves, and learned Q-values.

### Starting-position and seed analysis
Under deterministic movement, reward shaping increased success at starting position (0,0) from 20% to 80%, but reduced success at three other starting positions from 100% to 80%. Each starting position was evaluated in 125 episodes per reward design and slip condition.

The deterministic success rate varied more across seeds for shaped Q-learning, with a sample standard deviation of 31.37 percentage points compared with 13.69 for sparse Q-learning. Reward shaping therefore did not consistently improve performance across all starting positions and training seeds.

### Safety and path efficiency
Extra steps are defined as the actual number of steps taken minus the shortest safe path length from the starting position. This metric accounts for differences in starting distance. Mean extra steps and mean successful steps are calculated by pooling successful episodes rather than averaging individual seed means.

| Metric (20% slip) | Sparse | Shaped |
| --- | --- | --- |
| Episodes | 1,000 | 1,000 |
| Successes | 717 | 770 |
| Hazard failures | 206 | 227 |
| Timeouts | 77 | 3 |
| Success rate | 71.7% | 77.0% |
| Hazard rate | 20.6% | 22.7% |
| Timeout rate | 7.7% | 0.3% |
| Mean successful steps | 12.36 | 12.21 |
| Mean extra steps | 5.58 | 5.07 |

Under 20% slip, reward shaping reduced mean extra steps by approximately 9.1% and reduced timeouts by 7.4 percentage points, but increased hazard failures by 2.1 percentage points. Efficiency improved modestly among successful episodes, but safety did not improve uniformly. Extra steps may result from slipping as well as inefficient action selection.

### Failure analysis
The shaped policy trained with seed 22 achieved only 25% success under deterministic movement, with 150 of 200 episodes ending in timeouts. Investigation of representative trajectories from six affected starting positions identified two failure mechanisms:

- Boundary trapping: at cell (7,5), the highest learned Q-value corresponds to moving down (0.6473), but the grid boundary prevents movement. The robot repeatedly selects the blocked action until reaching the episode limit.
- Repetitive movement: from starting position (2,3), the robot alternates between cells (2,3) and (2,2) without progressing toward the goal.

Under 20% slip, the same trained policy achieved 77% success, 23% hazard failures, and no timeouts. Stochastic movement may help the robot escape repetitive states, although successful stochastic escape trajectories were not individually verified.

These findings are descriptive and limited to the tested map and five training seeds. No policies were retrained or tuned using the additional analysis.

## Development tuning
The earlier version used alpha 0.2, gamma 0.99 and final epsilon 0.05, and its observed timeouts motivated a revision. This is a follow-up experiment, not a claim that the original test was untouched. Eight candidate settings were compared using development training seeds 10–12, the same 50,000-step training budget, and 80 evaluation episodes per reward design, slip condition and seed, starting from (0,3), (3,0), (5,3), and (7,5). These are different from final evaluation starting cells. The selection criterion was mean success across both rewards and both slip conditions; the original settings scored 26.0% and the chosen settings scored about 78.0%. The settings were frozen before the fresh five-seed final evaluation. All candidates use the same training starts, map and rewards. Run `py -3.15 tune.py` to regenerate `results/development.csv`. Its rates are fractions between 0 and 1. The earlier and revised final results use different seeds, so comparisons across versions are descriptive, not paired. No final results were used to select among the new candidates.

## References
- Course project handbook, Project 5B and shared experimental standards.
- Farama Foundation, Gymnasium, Frozen Lake: https://gymnasium.farama.org/environments/toy_text/frozen_lake/
- Farama Foundation, Gymnasium, Handling Time Limits: https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/
- Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., 2018, chapter 6: http://incompleteideas.net/book/the-book-2nd.html

AI assistance: ChatGPT generated and simplified code, tests, documentation and plots and ran the experiments. For the expanded safety and performance analysis, ChatGPT assisted Abdulai Kamara with analysis planning, Python code generation, interpretation, and documentation. Abdulai executed the scripts locally, checked the results against the original experimental summaries, investigated representative policy failures, and incorporated the additional findings into the presentation. Disclose this assistance and document actual team member contributions. The final report, presentation and individual reflections are separate deliverables.
