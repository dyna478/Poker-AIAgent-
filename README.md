## Poker AI MCCFR Project

This repository contains a poker AI agent built around:

- **Hand and card utilities** (deck, ranks, suits, basic preflop bucketing)
- **Potential‑aware feature calculator** for postflop situations
- **State abstraction** using K‑Means clustering over feature vectors
- **Optimized MCCFR trainer** for learning strategies in a toy 2‑player game

The code was originally developed in a Jupyter notebook and has been organized
into a Python package for easier use and sharing on GitHub.

### Project Structure

- `poker_ai/cards.py` – Card model, deck utilities, and basic preflop bucketing helpers.
- `poker_ai/features.py` – `PotentialAwareCalculator` computing equity and board features.
- `poker_ai/abstraction.py` – `FixedAbstractionManager` that clusters postflop states into buckets.
- `poker_ai/mccfr.py` – `GameState`, `Action`, and `OptimizedMCCFRTrainer` implementing MCCFR.
- `train_cfr.py` – Example script to train the MCCFR agent and save a learned policy.
- `requirements.txt` – Python dependencies.

### Installation

```bash
pip install -r requirements.txt
```

### Training the Agent

Run the training script from the project root:

```bash
python train_cfr.py
```

This will:

- Train postflop abstraction models with `FixedAbstractionManager`
- Run the optimized MCCFR trainer for a modest number of iterations
- Save the learned policy to `optimized_cfr_policy.pkl`

You can then import the package and build additional tooling or evaluation
around the `OptimizedMCCFRTrainer` and `FixedAbstractionManager` classes.


