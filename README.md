# Reinforcement Learning Agent

A standalone Streamlit project for Sital Nayee’s **Constellations of Intelligence** portfolio. It teaches actual tabular Q-learning in a fictional stochastic 8×8 grid, compares a frozen greedy policy with a random baseline, and replays seeded episodes with bounded animation controls.

No sibling portfolio project, shared package, original website, external key, runtime network resource, personal path, employer information, or real customer data is required.

## What is included

- Five populated workflow views: **Inputs, Preparation, Analysis, Evaluation, Compare**.
- An 8×8 grid with a reachable goal, ten walls, six terminal hazards, a step penalty, and a 100-step limit.
- A real 64×4 Q-table trained with epsilon-greedy tabular Q-learning.
- Separate training and evaluation seed ranges.
- Exactly 100 frozen-policy evaluation episodes for Q-learning and 100 for the random baseline.
- Identical per-episode evaluation seeds for both policies.
- Deterministic movement versus 20% slip, with support for additional bounded slip settings.
- Policy arrows, learning curves, return/success/steps metrics, outcome charts, and table alternatives.
- Paused-by-default replay with play, pause, step, back, keyboard-accessible scrub, and reset.
- Fixed grid until explicit regeneration, deterministic reset, cached scenario training, coordinated selections, and CSV/JSON exports.
- An accessible native case-study dialog and responsive deep-navy/cyan interface.

## Measured default result

Defaults: seed 42, 2,000 training episodes, initial ε 0.60, learning rate 0.15, discount 0.95, and evaluation seeds 2026–2125.

| Slip | Policy | Success | Mean return | Mean steps | Hazard |
|---:|---|---:|---:|---:|---:|
| 0% | Q-learning greedy | 100% | 9.4800 | 14.00 | 0% |
| 0% | Random | 0% | −8.1828 | 5.57 | 100% |
| 20% | Q-learning greedy | 86% | 6.2336 | 32.16 | 14% |
| 20% | Random | 0% | −8.2100 | 6.25 | 100% |

The deterministic greedy policy repeats the same 14-step route in all 100 episodes. At 20% slip, it reaches the goal in 86 episodes and terminates in hazards in 14. The random baseline’s short episodes are early failures, not efficient navigation.

These are fixed fictional-simulation measurements, not generalized performance, safety, customer, deployment, or business-impact claims.

## Windows launch

Open **Command Prompt**, extract the ZIP, and run:

```bat
cd reinforcement-learning-agent
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

For PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

## Linux launch

```bash
cd reinforcement-learning-agent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Target: **Python 3.11, Windows and Linux, CPU only**. The project was installed and tested in a fresh isolated Python 3.11 environment.

## Guided use

1. **Inputs:** read current frozen-policy metrics, inspect policy arrows, and see training progress.
2. **Preparation:** verify grid shape, reachability, rewards, seed separation, cell records, and Q-table values.
3. **Analysis:** select evaluation episode 0–99 and a policy. Replay its evaluation seed with the animation controls. Play stops at the terminal frame.
4. **Evaluation:** inspect learning, five-episode mean evaluation returns, and goal/hazard/timeout counts. Read mean steps together with outcomes.
5. **Compare:** contrast 0% and 20% slip, restore the one-click default, filter current results, and download CSV/JSON.

The sidebar’s **Regenerate grid and retrain** button is the only control that applies a new grid seed. Training episodes, exploration, and slip retrain on the current fixed grid. **One-click default scenario** restores the guided comparison; **Reset everything** also returns to Inputs.

## Project structure

```text
reinforcement-learning-agent/
├── app.py
├── .streamlit/
│   └── config.toml
├── data/
│   ├── __init__.py
│   └── generate_data.py
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── evaluation.py
│   ├── workflow.py
│   └── visualization.py
├── notebooks/
│   └── exploratory_analysis.ipynb
├── tests/
│   ├── conftest.py
│   ├── test_app.py
│   ├── test_data_preprocessing.py
│   ├── test_evaluation_workflow.py
│   ├── test_model.py
│   └── test_visualization.py
├── assets/
│   └── screenshots/
│       ├── dashboard.png
│       ├── experiment.png
│       └── mobile.png
├── docs/
│   ├── methodology.md
│   └── data_dictionary.md
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

## Validation

Run from the project root:

```bash
python -m pip check
python -m pytest -q
python -m ruff check .
```

Verified result:

- **98 tests passed**.
- Ruff passed.
- `pip check` reported no broken requirements.
- The 20-cell notebook, including 12 code cells, executed successfully from both the project root and `notebooks/`.
- Streamlit launched successfully with no server exceptions.
- Real Chromium checks found no console errors, failed requests, or external runtime requests.
- Desktop/mobile layouts were checked at 375, 390, 768, 1024, and 1440 pixels with no horizontal overflow.
- Case-study Escape dismissal and explicit close worked.
- Play, pause, resume, terminal stop, back, step, reset, and keyboard scrubbing worked.
- Mobile replay controls and sidebar open/close worked.
- Real CSV and JSON downloads were validated: the all-episodes CSV contained 200 rows, split into 100 greedy and 100 random rows with identical evaluation-seed sequences.
- Explicit grid regeneration and deterministic reset were exercised in the browser.

## Screenshots

- `assets/screenshots/dashboard.png` — populated Inputs dashboard.
- `assets/screenshots/experiment.png` — Evaluation metrics and learning/evaluation charts.
- `assets/screenshots/mobile.png` — responsive mobile dashboard.

## Documentation

- [Methodology](docs/methodology.md): transition rules, Q-learning update, seed protocol, metrics, and measured results.
- [Data dictionary](docs/data_dictionary.md): grid, Q-table, training, evaluation, replay, CSV, and JSON schemas.
- [Exploratory analysis](notebooks/exploratory_analysis.ipynb): executable end-to-end experiment.

## Limitations

This is one small tabular environment with a guaranteed safe route. Reward design strongly affects learning. Training curves include exploration and are not unbiased test scores. Exactly 100 evaluation episodes summarize only the selected simulation. The random baseline is simple and especially vulnerable to nearby hazards. The project does not implement function approximation, continuous control, robotics, safety certification, deployment, or generalization to unseen maps.
