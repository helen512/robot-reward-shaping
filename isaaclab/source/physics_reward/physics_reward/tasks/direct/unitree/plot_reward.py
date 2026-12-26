"""Plot training reward vs timesteps from RSL-RL TensorBoard logs.

By default reads from ``logs/rsl_rl/unitree_b2_rough`` (the experiment name set in
``agents/rsl_rl_ppo_cfg.py``). Pass ``--log_dir`` to point elsewhere, and one or
more ``--runs`` to plot specific run subdirectories (otherwise all runs are
plotted).
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing import event_accumulator

DEFAULT_LOG_DIR = "logs/rsl_rl/unitree_b2_rough"
REWARD_TAG = "Train/mean_reward"


def find_event_file(run_dir):
    matches = glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))
    return matches[0] if matches else None


def get_scalar(file_path, tag):
    ea = event_accumulator.EventAccumulator(file_path)
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return np.array([]), np.array([])
    events = ea.Scalars(tag)
    steps = np.array([e.step for e in events])
    vals = np.array([e.value for e in events])
    return steps, vals


def discover_runs(log_dir):
    if not os.path.isdir(log_dir):
        return []
    return sorted(
        d for d in os.listdir(log_dir) if os.path.isdir(os.path.join(log_dir, d))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log_dir", type=str, default=DEFAULT_LOG_DIR,
                        help="Root experiment log directory.")
    parser.add_argument("--runs", type=str, nargs="*", default=None,
                        help="Run subdirectory names to plot. Default: all runs.")
    parser.add_argument("--tag", type=str, default=REWARD_TAG,
                        help="TensorBoard scalar tag to plot.")
    parser.add_argument("--output", type=str, default="unitree_reward_vs_timesteps.png",
                        help="Output figure path.")
    parser.add_argument("--smooth", type=int, default=1,
                        help="Window size for moving-average smoothing (1 = none).")
    parser.add_argument("--aggregate", action="store_true",
                        help="Plot mean ± std across runs instead of per-run curves.")
    args = parser.parse_args()

    runs = args.runs if args.runs else discover_runs(args.log_dir)
    if not runs:
        raise SystemExit(f"No runs found under {args.log_dir!r}")

    fig, ax = plt.subplots(figsize=(10, 6))
    series = []
    for run in runs:
        run_dir = os.path.join(args.log_dir, run)
        ev = find_event_file(run_dir)
        if ev is None:
            print(f"  WARNING: no event file in {run_dir}, skipping.")
            continue
        steps, vals = get_scalar(ev, args.tag)
        if len(steps) == 0:
            print(f"  WARNING: tag {args.tag!r} not in {run_dir}, skipping.")
            continue
        if args.smooth > 1:
            kernel = np.ones(args.smooth) / args.smooth
            vals = np.convolve(vals, kernel, mode="valid")
            steps = steps[args.smooth - 1:]
        series.append((run, steps, vals))

    if not series:
        raise SystemExit("No data to plot.")

    if args.aggregate and len(series) > 1:
        common = series[0][1]
        for _, s, _ in series[1:]:
            common = np.intersect1d(common, s)
        matrix = np.stack([
            v[np.isin(s, common)] for _, s, v in series
        ])
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        ax.plot(common, mean, label=f"mean across {len(series)} runs")
        ax.fill_between(common, mean - std, mean + std, alpha=0.25)
    else:
        for run, steps, vals in series:
            ax.plot(steps, vals, label=run, linewidth=1.2)

    ax.set_title(f"{args.tag} vs Timesteps")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel(args.tag)
    ax.grid(True)
    ax.legend(fontsize=8, loc="best")
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
