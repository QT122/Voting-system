"""Competition Voting System — Main Entry Point.

Dynamic weight voting system for talent competitions (e.g., DWTS).
Balances fan votes and judge scores with a time-varying weight.

Usage:
    python main.py --data path/to/competition_data.csv
    python main.py --data data.csv --output ./results --no-show
"""

import argparse
import sys
from pathlib import Path

from voting_system import (
    load_competition_data,
    estimate_fan_votes,
    DynamicWeightSystem,
    optimize_weights,
    plot_all,
    plot_weight_evolution,
    plot_loss_curve,
)
from voting_system.weights import find_w_exciting, run_all_seasons


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Competition Voting System — Dynamic Weight Optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py --data competition_data.csv
    python main.py --data data.csv --t0 6 --epsilon 4 --iterations 200
    python main.py --data data.csv --output ./results --no-show
        """,
    )
    parser.add_argument(
        "--data", "-d", required=True, type=str,
        help="Path to competition CSV data file.",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="./output",
        help="Output directory for figures and results (default: ./output).",
    )
    parser.add_argument(
        "--t0", type=int, default=5,
        help="Transition week from excitement to fairness (default: 5).",
    )
    parser.add_argument(
        "--epsilon", type=int, default=3,
        help="Rank difference threshold for special stars (default: 3).",
    )
    parser.add_argument(
        "--iterations", type=int, default=100,
        help="Number of gradient descent iterations (default: 100).",
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.05,
        help="Initial learning rate (default: 0.05).",
    )
    parser.add_argument(
        "--noise-corr", type=float, default=0.5,
        help="Fan-vote/judge-score correlation for estimation (default: 0.5).",
    )
    parser.add_argument(
        "--lambda1", type=float, default=1.0,
        help="Weight for fairness in objective (default: 1.0).",
    )
    parser.add_argument(
        "--lambda2", type=float, default=0.3,
        help="Weight for rationality in objective (default: 0.3).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Do not display plots (useful for headless/CI).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Validate inputs
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: data file not found: {data_path}")
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    show = not args.no_show

    # Header
    print("=" * 60)
    print("Competition Voting System")
    print("Dynamic Weight Optimization")
    print("=" * 60)
    print(f"  Data:     {data_path}")
    print(f"  Output:   {output_dir}")
    print(f"  t0:       {args.t0}")
    print(f"  epsilon:  {args.epsilon}")
    print(f"  Iters:    {args.iterations}")
    print(f"  Seed:     {args.seed}")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1/5] Loading competition data...")
    long_df = load_competition_data(str(data_path))
    print(f"  Records: {len(long_df)}")
    print(f"  Seasons: {long_df['season'].nunique()}")
    print(f"  Weeks:   {long_df['week'].max()}")

    # Step 2: Estimate fan votes
    print("\n[2/5] Estimating fan votes...")
    vote_df = estimate_fan_votes(long_df, noise_corr=args.noise_corr, seed=args.seed)
    print(f"  Vote estimates: {len(vote_df)}")

    # Step 3: Find w_exciting
    print(f"\n[3/5] Finding optimal exciting weight (eps={args.epsilon})...")
    w_exciting, weights, counts = find_w_exciting(
        vote_df, epsilon=args.epsilon,
    )
    print(f"  w_exciting = {w_exciting:.4f}")
    print(f"  w_fair     = 0.0000")
    print(f"  Max special stars at exciting: {counts.max()}")

    # Step 4: Optimize dynamic weight parameters
    print(f"\n[4/5] Optimizing dynamic weight parameters...")
    system = DynamicWeightSystem(
        w_exciting=w_exciting,
        t0=args.t0,
        epsilon=args.epsilon,
    )
    history = optimize_weights(
        system, vote_df,
        n_iter=args.iterations,
        lr=args.learning_rate,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        verbose=True,
    )

    # Step 5: Run simulation and visualize
    print("\n[5/5] Running full simulation and generating figures...")
    records = run_all_seasons(system, vote_df)

    plot_weight_evolution(records, system, output_dir=str(output_dir), show=show)
    plot_loss_curve(history, output_dir=str(output_dir), show=show)
    plot_all(vote_df, system, records, history, w_exciting, weights, counts,
             output_dir=str(output_dir), show=show)

    # Summary
    final = history[-1]
    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"  w_exciting    = {w_exciting:.4f}")
    print(f"  t0 (fixed)    = {system.t0}")
    print(f"  epsilon       = {int(system.epsilon)}")
    print(f"  alpha         = {final['alpha']:.4f}")
    print(f"  gamma         = {final['gamma']:.4f}")
    print(f"  k             = {final['k']:.4f}")
    print(f"  Fairness:       {final['fairness']:.4f}")
    print(f"  Rationality:    {final['rationality']:.4f}")
    print(f"  Score:          {final['score']:.4f}")
    print(f"  Early special:  {int(final['early_special'])}")
    print(f"  Late special:   {int(final['late_special'])}")
    print(f"\n  Weight formula:")
    print(f"    omega_sched(t) = {w_exciting:.2f} * (1 - sigmoid({final['alpha']:.2f} * (t - {system.t0})))")
    print(f"    penalty(t)    = {final['gamma']:.2f} * sigmoid({final['k']:.2f} * (ratio - 0.1))")
    print(f"    omega(t)      = max(0, omega_sched(t) - penalty(t))")
    print(f"\n  Figures saved to: {output_dir.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
