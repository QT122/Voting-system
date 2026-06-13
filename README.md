# Competition Voting System

A dynamic weight voting system for talent competitions. Balances **fan votes** and **judge scores** with a time-varying weight that transitions from **excitement** (early season — fans have more power) to **fairness** (late season — judges have more power).

## Overview

In competitions like *Dancing With The Stars*, the outcome depends on both judge scores and fan votes. The balance between them is crucial: too much fan power early can keep weak performers, while too little makes the show predictable. This system designs an optimal dynamic weight schedule.

### How It Works

```
omega_scheduled(t) = w_exciting × (1 - sigmoid(α × (t - t₀)))
penalty(t)         = γ × sigmoid(k × (special_ratio - 0.1))
omega(t)           = max(0, omega_scheduled(t) - penalty(t))
```

- **ω(t)**: fan vote weight for week t (judge weight = 1 - ω(t))
- **t₀**: transition week (default 5 — "fairness" ramps up around week 6)
- **w_exciting**: maximum fan weight during early season
- **α**: controls how fast the weight transitions
- **γ, k**: penalty for weeks with high fan/judge disagreement
- **special_ratio**: fraction of safe contestants with very different fan vs judge rankings

### Metrics

| Metric | Meaning |
|--------|---------|
| **Fairness** | Late-season consistency with judge evaluation |
| **Excitement** | Early-season diversity (fan favorites survive) |
| **Rationality** | Weights decrease monotonically and approach zero |

The optimization minimizes: `Loss = 1 - (λ₁·Fairness + λ₂·Rationality)`

## Installation

```bash
git clone <repo-url>
cd competition-voting-system
pip install -r requirements.txt
```

## Usage

### Command Line

```bash
# Basic usage
python main.py --data path/to/competition_data.csv

# Custom parameters
python main.py --data data.csv --t0 6 --epsilon 4 --iterations 200

# Headless (no plots displayed)
python main.py --data data.csv --output ./results --no-show
```

### Python API

```python
from voting_system import (
    load_competition_data,
    estimate_fan_votes,
    DynamicWeightSystem,
    optimize_weights,
)
from voting_system.weights import find_w_exciting, run_all_seasons
from voting_system.visualize import plot_weight_evolution

# Load data
long_df = load_competition_data("data.csv")

# Estimate fan votes
vote_df = estimate_fan_votes(long_df, noise_corr=0.5, seed=42)

# Find optimal exciting weight
w_exciting, weights, counts = find_w_exciting(vote_df, epsilon=3)

# Create and optimize the weight system
system = DynamicWeightSystem(w_exciting=w_exciting, t0=5, epsilon=3)
history = optimize_weights(system, vote_df, n_iter=100)

# Simulate and visualize
records = run_all_seasons(system, vote_df)
plot_weight_evolution(records, system)
```

### Data Format

The input CSV must contain these columns:
- `season` — season number
- `celebrity_name` — contestant name
- `placement` — final placement
- `results` — e.g., "Eliminated Week 3", "Winner"
- `week{N}_judge{M}_score` — judge scores (e.g., `week1_judge1_score`, `week1_judge2_score`)

## Project Structure

```
├── main.py                    # CLI entry point
├── voting_system/
│   ├── __init__.py           # Package exports
│   ├── data.py               # Data loading & preprocessing
│   ├── estimation.py         # Fan vote estimation (LP & MC)
│   ├── weights.py            # DynamicWeightSystem class
│   ├── optimize.py           # Gradient descent optimization
│   └── visualize.py          # Plotting & figures
├── requirements.txt
└── README.md
```

## Output

Running the system produces three figures in the output directory:

1. **weight_evolution.png** — ω(t) across all seasons
2. **loss_curve.png** — optimization convergence
3. **analysis_panel.png** — comprehensive summary with 3D weight distribution, metrics, and parameters

## License

MIT
