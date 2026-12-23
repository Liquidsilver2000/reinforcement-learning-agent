# Methodology

## Scope

This project is a CPU-only educational simulation of tabular Q-learning in a fictional 8×8 grid. It is not a robotics controller, a safety assessment, or evidence of deployment performance. All layouts and outcomes are generated locally; there are no real people, customers, employers, or external measurements.

## Environment

- **States:** 64 row/column cells, indexed as `row × 8 + column`.
- **Actions:** up, right, down, left.
- **Start and goal:** `(7, 0)` and `(0, 7)` respectively.
- **Walls:** ten cells that block entry. A blocked move leaves the agent in place but consumes a step and ordinarily incurs the step penalty.
- **Hazards:** six cells that terminate the episode with reward −8.
- **Ordinary movement:** reward −0.04.
- **Goal:** terminal reward +10.
- **Timeout:** an unfinished episode ends at step 100 with reward −1.
- **Terminal precedence:** goal and hazard checks occur before the timeout check, so reaching either terminal cell on step 100 receives that cell's terminal reward.

A terminal reward replaces the ordinary step penalty rather than being added to it. Boundary clipping and wall blocking can produce a self-transition.

`data.generate_data.generate_grid(seed)` uses a local NumPy generator to select walls and hazards. Row 7 and column 7 remain available for a safe route. `goal_reachable()` independently verifies reachability with breadth-first search through cells that are neither walls nor hazards.

## Movement uncertainty

For intended action `a`, movement uses `a` with probability `1 − slip`. With probability `slip`, it uses one of the two perpendicular actions, each with equal conditional probability. It never selects the reverse action through the slip mechanism. Walls and boundaries are handled after the applied action is chosen.

The app permits slip values from 0% to 50% in 5-point increments. The guided comparison always includes 0% and 20% slip. A custom value adds another scenario without replacing those references.

## Tabular Q-learning

The Q-table has shape 64×4 and starts at zero. Each training episode uses an epsilon-greedy policy. Initial exploration is configurable from 0.05 to 1.00 in the app and decays linearly toward 0.02:

```text
epsilon(episode) = max(0.02, epsilon_start × (1 − episode / episodes)
                       + 0.02 × episode / episodes)
```

The update uses learning rate α = 0.15 and discount γ = 0.95:

```text
target = reward                         if done
target = reward + γ × max_a Q(s', a)    otherwise
Q(s, a) ← Q(s, a) + α × (target − Q(s, a))
```

There is exactly zero bootstrap contribution after goal, hazard, or timeout termination. Evaluation and replay call no Q-update function.

The app exposes 500, 1,000, 2,000, 4,000, and 8,000 training episodes. The underlying function also supports up to 10,000. Every episode is capped at 100 transitions.

## Seed protocol

For training episode `n`, the local generator is initialized with `training_seed + n`. The default training seed is 42. This controls exploration and movement slip during training.

Evaluation episode `n` uses `evaluation_seed + n`, with base seed 2026 and `n = 0, …, 99`. Thus each policy is evaluated over seeds 2026–2125, disjoint from the default training range. Q-learning and random evaluation initialize their simulations with the same seed for each episode number.

Identical initialization does not imply identical random draws after that point: the random policy consumes random numbers to choose actions, while the frozen greedy policy does not. Slip draws therefore need not align between policies. The protocol provides reproducible paired episode indices, not identical paths or a variance-reduction claim.

## Baseline and metrics

The baseline samples all four actions uniformly at every step. It has no training phase. The learned policy is the greedy action from the frozen Q-table, with NumPy's first-action tie breaking.

For each set of exactly 100 evaluation episodes, the project reports:

- success rate: fraction ending at the goal;
- mean and median undiscounted return;
- mean steps across all episodes;
- mean steps among successful episodes;
- timeout rate;
- hazard rate.

Mean steps must not be interpreted alone. A random episode that reaches a hazard quickly has fewer steps than a successful route but is still a failure.

## Measured default results

Defaults: grid/training seed 42, 2,000 training episodes, initial ε 0.60, α 0.15, γ 0.95, and evaluation seeds 2026–2125.

| Slip | Policy | Success | Mean return | Mean steps | Timeout | Hazard |
|---:|---|---:|---:|---:|---:|---:|
| 0% | Q-learning greedy | 100% | 9.4800 | 14.00 | 0% | 0% |
| 0% | Random | 0% | −8.1828 | 5.57 | 0% | 100% |
| 20% | Q-learning greedy | 86% | 6.2336 | 32.16 | 0% | 14% |
| 20% | Random | 0% | −8.2100 | 6.25 | 0% | 100% |

With deterministic movement and a frozen greedy policy, every evaluation episode repeats the same 14-step route. The 100 seeds still identify the episodes, but they cannot change a deterministic trajectory. At 20% slip, the default learned policy has 86 successful episodes and 14 hazard terminations.

The random baseline's zero successes are a property of this layout and its nearby terminal hazards, not a universal estimate of random-policy performance. No result was replaced to make the comparison look more favorable.

## Replay and exports

Replay reconstructs one evaluation episode from its seed and frozen policy. Frames contain step, state, applied action, reward, cumulative return, and outcome. There are at most 101 frames including the start frame. The app starts paused and provides play, pause, step, back, scrub, and reset controls. Play advances by at most one frame per rerun and stops at the terminal frame.

CSV exports contain the current scenario's filtered evaluation rows. JSON exports include the fixed grid, experiment settings, evaluation seed range, selected replay, metrics, and reproducibility rules. Empty CSV results retain the full header.

## Limitations

1. One 8×8 grid is too small to support broad generalization claims.
2. The guaranteed safe route and reward magnitudes strongly shape learning.
3. Exactly 100 episodes summarize this simulation; they do not guarantee performance or provide a universal confidence bound.
4. The random baseline is intentionally simple and performs poorly near this layout's hazards.
5. Training curves include exploration and are not unbiased test scores.
6. Timing, safety, robotics, customer, revenue, and deployment claims are out of scope.
7. No Q-table generalization to unseen maps, function approximation, or continuous control is implemented.
