# Experimental summary (auto-generated from results/*.csv)

Environment: canonical 6x6 Gridworld, max_steps=60, gamma=0.99, rewards={'goal_reward': 10.0, 'collectible_reward': 2.0, 'step_reward': -0.1, 'collision_reward': -0.5}.
Training seeds: [42, 43, 44, 45, 46]. Held-out evaluation seeds: 10000..10099 (greedy policies).

| Algorithm | Runs | Reward | Success | Length | Collectibles | Collisions | Train time (s) | Episodes to 90% success |
|---|---|---|---|---|---|---|---|---|
| value_iteration | 1 | 11.00 ± 0.00 | 1.00 ± 0.00 | 12.0 ± 0.0 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.005 ± 0.000 | n/a |
| q_learning | 5 | 11.00 ± 0.00 | 1.00 ± 0.00 | 12.0 ± 0.0 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.637 ± 0.009 | 267 ± 22 |
| reinforce | 5 | 9.48 ± 0.85 | 1.00 ± 0.00 | 10.4 ± 0.9 | 0.20 ± 0.45 | 0.00 ± 0.00 | 33.017 ± 7.078 | 218 ± 25 |

Value Iteration converged in 19 iterations (final Bellman residual 0.000e+00).

Notes:
- ± is the sample std across independent training seeds. Value Iteration is deterministic (single run, std = 0).
- The Gridworld is deterministic, so repeated evaluation episodes of a deterministic policy are identical; they are NOT independent samples. Variability is reported across training seeds only.
- Training time for Value Iteration is the median of repeated runs; for RL it is wall-clock per seed.
