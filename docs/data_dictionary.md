# Data dictionary

All records are fictional simulation data generated locally. The project reads no external dataset and writes no required runtime data file.

## `GridSpec`

| Field | Type | Meaning |
|---|---|---|
| `size` | integer | Grid width and height; fixed at 8. |
| `start` | `(row, column)` | Initial agent coordinate; default `(7, 0)`. |
| `goal` | `(row, column)` | Terminal goal coordinate; default `(0, 7)`. |
| `walls` | tuple of coordinates | Ten blocked cells. |
| `hazards` | tuple of coordinates | Six terminal hazard cells. |
| `step_penalty` | float | Ordinary movement reward; −0.04. |
| `hazard_penalty` | float | Terminal hazard reward; −8.0. |
| `goal_reward` | float | Terminal goal reward; +10.0. |
| `timeout_penalty` | float | Reward for an unfinished episode at step 100; −1.0. |
| `max_steps` | integer | Maximum transitions per episode; fixed at 100. |

Coordinates are zero-based. Wall and hazard sets are disjoint, and neither may contain start or goal.

## Cell records — `cell_frame()`

| Column | Type | Meaning |
|---|---|---|
| `row` | integer | Zero-based row, 0–7. |
| `column` | integer | Zero-based column, 0–7. |
| `state_index` | integer | `row × 8 + column`, from 0 to 63. |
| `kind` | string | `open`, `wall`, `hazard`, `start`, or `goal`. |
| `step_reward` | float | Reward associated with entering that kind of cell; ordinary cells show the step penalty. |

The default grid contains 46 open cells, ten walls, six hazards, one start, and one goal.

## Q-table

A NumPy float array with shape `(64, 4)`. Rows follow `state_index`; columns follow this action order:

| Column | Action | Row/column delta |
|---:|---|---|
| 0 | up | `(−1, 0)` |
| 1 | right | `(0, +1)` |
| 2 | down | `(+1, 0)` |
| 3 | left | `(0, −1)` |

Values are learned action-value estimates. They are not probabilities and need not sum to one.

## Training history — `TrainingResult.history`

One row per training episode.

| Column | Type | Meaning |
|---|---|---|
| `episode` | integer | Zero-based training episode. |
| `epsilon` | float | Exploration probability at episode start. |
| `return` | float | Sum of undiscounted rewards in the episode. |
| `steps` | integer | Transitions before termination, 1–100. |
| `success` | Boolean | Whether the final outcome is `goal`. |
| `outcome` | string | `goal`, `hazard`, or `timeout`. |

Derived notebook/app columns:

| Column | Meaning |
|---|---|
| `rolling_return` | Mean return over the trailing 50 episodes, with shorter windows at the start. |
| `rolling_success` | Mean success over the trailing 50 episodes, with shorter windows at the start. |

Training rows include exploratory actions and must not be presented as frozen-policy test results.

## Evaluation results

One row per policy per evaluation episode. Each policy has exactly 100 rows in a scenario.

| Column | Type | Meaning |
|---|---|---|
| `episode` | integer | Zero-based evaluation episode, 0–99. |
| `evaluation_seed` | integer | Per-episode seed, `2026 + episode` by default. |
| `return` | float | Sum of undiscounted evaluation rewards. |
| `success` | Boolean | Whether the episode ends at the goal. |
| `steps` | integer | Terminal transition number, 1–100. |
| `outcome` | string | `goal`, `hazard`, or `timeout`. |
| `policy` | string | `greedy` or `random`; added when scenarios are combined for display/export. |
| `slip` | float | Movement-slip probability for the scenario. |

The learned and random evaluation tables share identical `episode` and `evaluation_seed` sequences.

## Replay frames

A list of dictionaries with one start frame and at most 100 transition frames.

| Field | Type | Meaning |
|---|---|---|
| `step` | integer | 0 for the initial state; otherwise the transition number. |
| `state` | `(row, column)` | Agent coordinate after that step. |
| `action` | string | Applied action name; blank in the start frame. |
| `reward` | float | Reward received on the transition; 0 in the start frame. |
| `return` | float | Cumulative undiscounted reward through that frame. |
| `outcome` | string | `start`, `moving`, `goal`, `hazard`, or `timeout`. |

`action` is the action actually applied after slip, not necessarily the intended policy action.

## CSV export

File name: `reinforcement_learning_evaluation.csv`.

Columns, in order:

```text
episode,evaluation_seed,policy,slip,return,success,steps,outcome
```

The default filter exports 100 Q-learning rows. `All episodes` exports 200 rows for the current slip scenario. Other filters select random rows, successes, failures, timeouts, or hazards. An empty selection retains the header.

## JSON export

File name: `reinforcement_learning_settings.json`.

| Field | Meaning |
|---|---|
| `project` | Project title. |
| `data_kind` | Fictional-data declaration. |
| `settings` | Active grid/training/evaluation settings, selected replay, filters, metrics, and full grid specification. |
| `seed_policy` | Separate training/evaluation seeds and paired per-episode evaluation seeds. |
| `environment` | Action, obstacle, reward, and step-limit summary. |
| `learning` | Tabular epsilon-greedy Q-learning and terminal-update rule. |
| `evaluation` | Frozen greedy policy versus random baseline over 100 episodes. |
| `animation` | Bounded, paused-by-default replay controls. |
| `claims` | Explicit educational-simulation limitations. |

Within `settings.grid`, coordinate tuples become two-item JSON arrays. Metrics under `q_learning_metrics` and `random_metrics` describe only the active slip scenario.
