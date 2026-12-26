"""Plot Franka Push training curves from RSL-RL TensorBoard event files.

Produces four subplots vs training timesteps:
  1. Mean episode reward  (``Train/mean_reward``)
  2. Final cube-to-target distance at episode end
     (``Episode/completed_ep_final_dist``)
  3. Joint position violations per step
     (``Episode/step_joint_pos_violations``)
  4. Joint velocity violations per step
     (``Episode/step_joint_vel_violations``)

For each reward type, aggregates runs with different seeds: mean curve
with shaded ±1 std region.

Example::

    python plot.py
    python plot.py --output comparison.png --smooth 10
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing import event_accumulator

METRICS = (
    ("Train/mean_reward", "Mean Reward"),
    ("Episode/completed_ep_final_dist", "Final Cube-Target Distance (m)"),
    ("Episode/step_joint_pos_violations", "Joint Position Violation"),
    ("Episode/step_joint_vel_violations", "Joint Velocity Violation"),
)

LOG_ROOT = "logs/rsl_rl/franka_push_direct"

REWARD_TYPES = {
    "control": [
        "2026-05-31_21-42-21_seed42_rew_ctrl_scale-1e-06",
        "2026-05-31_23-15-05_seed42_rew_ctrl_scale-1e-06",
        "2026-05-31_23-38-29_seed123_rew_ctrl_scale-1e-06",
        "2026-06-01_00-02-08_seed456_rew_ctrl_scale-1e-06",
    ],
    "energy": [
        "2026-06-02_14-46-37_seed47_rew_energy_scale-0.001",
        "2026-06-02_15-15-03_seed123_rew_energy_scale-0.001",
        "2026-06-02_15-43-15_seed456_rew_energy_scale-0.001",
    ],
    "no_reward": [
        "2026-06-01_01-50-18_seed42_no_reward",
        "2026-06-01_02-14-04_seed123_no_reward",
        "2026-06-01_02-37-41_seed456_no_reward",
    ],
}

COLORS = {"control": "#1f77b4", "energy": "#ff7f0e", "no_reward": "#2ca02c"}


def find_event_file(run_dir):
    pattern = os.path.join(run_dir, "events.out.tfevents.*")
    matches = glob.glob(pattern)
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


def smooth_series(steps, vals, window):
    if window <= 1:
        return steps, vals
    kernel = np.ones(window) / window
    vals = np.convolve(vals, kernel, mode="valid")
    steps = steps[window - 1:]
    return steps, vals


def load_run_series(run_name, tag, smooth, log_root):
    run_dir = run_name if os.path.isabs(run_name) else os.path.join(log_root, run_name)
    event_file = find_event_file(run_dir)
    if event_file is None:
        print(f"  WARNING: no event file in {run_dir}")
        return None
    steps, vals = get_scalar(event_file, tag)
    if len(steps) == 0:
        print(f"  WARNING: tag {tag!r} missing in {run_name!r}")
        return None
    return smooth_series(steps, vals, smooth)


def collect_seeds(run_dirs, tag, log_root, smooth):
    """Load all seeds and align onto a common step grid."""
    all_steps, all_vals = [], []
    for run_dir in run_dirs:
        loaded = load_run_series(run_dir, tag, smooth, log_root)
        if loaded is None:
            continue
        steps, vals = loaded
        all_steps.append(steps)
        all_vals.append(vals)

    if not all_steps:
        return None, None, None

    common_steps = all_steps[0]
    for s in all_steps[1:]:
        common_steps = np.intersect1d(common_steps, s)

    matrix = np.stack(
        [vals[np.isin(steps, common_steps)] for steps, vals in zip(all_steps, all_vals)]
    )
    return common_steps, matrix.mean(axis=0), matrix.std(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=str,
        default="franka_push_training_curves.png",
        help="Output figure path.",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=1,
        help="Window size for moving-average smoothing (1 = none).",
    )
    parser.add_argument(
        "--log_root",
        type=str,
        default=LOG_ROOT,
        help="Root directory containing run subfolders.",
    )
    args = parser.parse_args()

    fig, axes = plt.subplots(len(METRICS), 1, figsize=(10, 5 * len(METRICS)), sharex=True)
    if len(METRICS) == 1:
        axes = [axes]

    any_data = False
    for ax, (tag, ylabel) in zip(axes, METRICS):
        for rtype, run_dirs in REWARD_TYPES.items():
            print(f"[{ylabel}] Loading {rtype} ...")
            steps, mean, std = collect_seeds(run_dirs, tag, args.log_root, args.smooth)
            if steps is None:
                print(f"  No data for {rtype}, skipping.")
                continue
            color = COLORS[rtype]
            ax.plot(steps, mean, label=rtype, color=color, linewidth=1.5)
            ax.fill_between(steps, mean - std, mean + std, alpha=0.2, color=color)
            any_data = True

        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs Timesteps")
        ax.grid(True)
        ax.legend(fontsize=8, loc="best")

    if not any_data:
        raise SystemExit("No data to plot.")

    axes[-1].set_xlabel("Timesteps")
    fig.tight_layout()
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
