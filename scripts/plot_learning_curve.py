"""Create static, reusable learning-curve and evaluation plots from saved runs.

Examples:
  python scripts/plot_learning_curve.py --run-root runs/exp-003-learning-curve --output runs/exp-003-learning-curve/figures
  python scripts/plot_learning_curve.py --run-root runs/exp-005-long-horizon --output runs/exp-005-long-horizon/figures --compare-root runs/exp-003-learning-curve

This analysis-only script reads rollout summaries, SB3 CSV logs, evaluation JSON,
and JSONL traces. It is never imported by the training pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {7: "#1f77b4", 8: "#ff7f0e", 9: "#2ca02c", 10: "#d62728", 11: "#9467bd"}
CHANNELS = ((0, "Body-X force", "Normalized body-X action"),
            (1, "Body-Z force", "Normalized body-Z action"),
            (2, "Pitch moment", "Normalized pitch-moment action"))
MILESTONES = (10_000, 100_000, 300_000, 1_000_000)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def seed_dirs(root: Path) -> list[tuple[int, Path]]:
    found = []
    for path in root.glob("seed-*"):
        try:
            seed = int(path.name.split("-")[1])
        except (IndexError, ValueError):
            continue
        if (path / "rollout_summaries.jsonl").is_file():
            found.append((seed, path))
    return sorted(found)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def summaries(run_path: Path) -> list[dict[str, Any]]:
    return read_jsonl(run_path / "rollout_summaries.jsonl")


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_training(root: Path, out: Path) -> None:
    runs = seed_dirs(root)
    if not runs:
        raise FileNotFoundError(f"No seed training summaries under {root}")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for seed, run in runs:
        records = summaries(run)
        x, y = [], []
        for r in records:
            vals = r["episode_returns"]
            if vals:
                x.append(r["global_timestep"])
                y.append(float(np.mean(vals)))
        ax.plot(x, y, lw=1.2, alpha=.85, color=COLORS.get(seed), label=f"seed {seed}")
    ax.set(title="Training episode return by rollout", xlabel="Environment steps (rollout boundary)", ylabel="Mean completed-episode return in rollout")
    ax.legend(ncol=3)
    ax.grid(alpha=.25)
    save(fig, out / "training_reward_vs_timesteps.png")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for seed, run in runs:
        records = summaries(run)
        x = [r["global_timestep"] for r in records if r["episode_lengths"]]
        y = [float(np.mean(r["episode_lengths"])) for r in records if r["episode_lengths"]]
        ax.plot(x, y, lw=1.2, alpha=.85, color=COLORS.get(seed), label=f"seed {seed}")
    ax.set(title="Training episode length by rollout", xlabel="Environment steps (rollout boundary)", ylabel="Mean completed-episode length in rollout (steps)")
    ax.legend(ncol=3)
    ax.grid(alpha=.25)
    save(fig, out / "episode_length_vs_timesteps.png")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for seed, run in runs:
        records = summaries(run)
        ax.plot([r["global_timestep"] for r in records], [np.mean(r["policy_std_by_channel"]) for r in records], color=COLORS.get(seed), label=f"seed {seed}")
    ax.set(title="Mean PPO policy standard deviation", xlabel="Environment steps", ylabel="Mean standard deviation across action channels")
    ax.legend(ncol=3)
    ax.grid(alpha=.25)
    save(fig, out / "policy_std_vs_timesteps.png")

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for channel, title, ylabel in CHANNELS:
        ax = axes[channel]
        for seed, run in runs:
            records = summaries(run)
            ax.plot([r["global_timestep"] for r in records], [r["policy_mean_by_channel"][channel] for r in records], color=COLORS.get(seed), label=f"seed {seed}")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(alpha=.25)
    axes[-1].set_xlabel("Environment steps")
    axes[0].legend(ncol=5)
    fig.suptitle("PPO policy means by action channel")
    save(fig, out / "policy_mean_by_channel_vs_timesteps.png")

    categories = ("success", "unstable_touchdown", "out_of_bounds", "time_limit")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, cat in zip(axes.flat, categories, strict=True):
        for seed, run in runs:
            records = summaries(run)
            total = 0
            values = []
            for r in records:
                total += int(r["terminal_categories"].get(cat, 0))
                values.append(total)
            ax.plot([r["global_timestep"] for r in records], values, lw=1.2, alpha=.85, color=COLORS.get(seed), label=f"seed {seed}")
        ax.set_title(cat.replace("_", " ").title())
        ax.grid(alpha=.25)
    for ax in axes[-1, :]: ax.set_xlabel("Environment steps")
    for ax in axes[:, 0]: ax.set_ylabel("Completed episodes (cumulative)")
    axes[0, 0].legend(ncol=5, fontsize=8)
    fig.suptitle("Cumulative training terminal outcomes by category")
    save(fig, out / "training_terminal_outcomes_vs_timesteps.png")

    run7 = next((p for s, p in runs if s == 7), None)
    if run7:
        recs = [r for r in summaries(run7) if 60_000 <= r["global_timestep"] <= 140_000]
        success_boundaries = [
            r["global_timestep"] for r in recs
            if r["terminal_categories"].get("success", 0)
        ]
        fig, ax1 = plt.subplots(figsize=(10, 5.5))
        xs = [r["global_timestep"] for r in recs]
        successes = np.cumsum([r["terminal_categories"].get("success", 0) for r in recs])
        ax1.step(xs, successes, where="post", color="#2ca02c", lw=2, label="Cumulative successful training episodes")
        ax1.set_ylabel("Successful training episodes (cumulative)", color="#2ca02c")
        ax2 = ax1.twinx()
        ax2.plot(xs, [np.mean(r["policy_std_by_channel"]) for r in recs], color="#1f77b4", label="Mean policy standard deviation")
        ax2.set_ylabel("Mean policy standard deviation", color="#1f77b4")
        for i, boundary in enumerate(success_boundaries):
            ax1.axvline(boundary, color="#d62728", linestyle="--", alpha=.65, label="Success-containing rollout boundary" if i == 0 else None)
        ax1.set(title="Seed 7: training successes and exploration (60k–140k)", xlabel="Environment steps; vertical lines mark rollout boundaries containing successes")
        h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)
        ax1.grid(alpha=.2)
        save(fig, out / "seed7_successes_vs_policy_std.png")


def eval_dir(run: Path, requested: int) -> Path:
    return run / "evaluations" / f"requested_{requested:09d}"


def evaluation_summary(run: Path, requested: int) -> dict[str, Any]:
    payload = read_json(eval_dir(run, requested) / "evaluation.json")
    return payload.get("summary", payload)


def plot_eval_outcomes(runs: list[tuple[int, Path]], out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
    categories = ("success", "unstable_touchdown", "out_of_bounds", "time_limit")
    colors = ("#2ca02c", "#ff7f0e", "#d62728", "#7f7f7f")
    for ax, requested in zip(axes, MILESTONES, strict=True):
        bottom = np.zeros(len(runs))
        for cat, color in zip(categories, colors, strict=True):
            values = [evaluation_summary(run, requested)["terminal_category_counts"].get(cat, 0) for _, run in runs]
            ax.bar([str(seed) for seed, _ in runs], values, bottom=bottom, label=cat, color=color)
            bottom += values
        ax.set(title=f"{requested:,} requested steps", xlabel="Training seed")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Evaluation episodes (of 10)")
    axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.suptitle("Deterministic evaluation outcome at each checkpoint")
    save(fig, out / "evaluation_outcomes_by_checkpoint.png")


def final_traces(run: Path) -> list[dict[str, Any]]:
    return read_jsonl(eval_dir(run, 1_000_000) / "episode_traces.jsonl")


def plot_final_trajectories(runs: list[tuple[int, Path]], out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for seed, run in runs:
        for trace in final_traces(run):
            samples = trace["samples"]
            t = [s["time_s"] for s in samples]
            axes[0].plot(t, [s["z_m"] for s in samples], color=COLORS.get(seed), alpha=.2, lw=.7)
            axes[1].plot(t, [s["vz_mps"] for s in samples], color=COLORS.get(seed), alpha=.2, lw=.7)
    for seed in COLORS:
        axes[0].plot([], [], color=COLORS[seed], label=f"seed {seed}")
    axes[0].set(title="Final checkpoint evaluation trajectories (all ten fixed seeds)", ylabel="Altitude z (m)")
    axes[1].set(xlabel="Episode time (s)", ylabel="Vertical velocity vz (m/s)")
    axes[0].legend(ncol=5)
    for ax in axes: ax.grid(alpha=.25)
    save(fig, out / "final_altitude_vertical_velocity.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for seed, run in runs:
        for trace in final_traces(run):
            samples = trace["samples"]
            t = [s["time_s"] for s in samples]
            axes[0].plot(t, [s["theta_rad"] for s in samples], color=COLORS.get(seed), alpha=.2, lw=.7)
            axes[1].plot(t, [s["omega_radps"] for s in samples], color=COLORS.get(seed), alpha=.2, lw=.7)
    for seed in COLORS:
        axes[0].plot([], [], color=COLORS[seed], label=f"seed {seed}")
    axes[0].set(title="Final checkpoint attitude trajectories (all ten fixed seeds)", ylabel="Pitch theta (rad)")
    axes[1].set(xlabel="Episode time (s)", ylabel="Angular velocity omega (rad/s)")
    axes[0].legend(ncol=5)
    for ax in axes: ax.grid(alpha=.25)
    save(fig, out / "final_pitch_angular_velocity.png")

    # Display a representative fixed evaluation seed (1000), retaining the actual trace.
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    run = runs[0][1]
    trace = next(item for item in final_traces(run) if item["seed"] == 1000)
    diagnostics = read_jsonl(eval_dir(run, 1_000_000) / "step_diagnostics.jsonl")
    samples = [item for item in diagnostics if item["episode_seed"] == 1000]
    actions = np.asarray([item["action_applied"] for item in samples])
    steps = np.arange(1, len(actions) + 1) * .02
    for channel, title, ylabel in CHANNELS:
        axes[channel].plot(steps, actions[:, channel], lw=1, color=COLORS[7])
        axes[channel].set_ylabel(ylabel)
        axes[channel].set_title(title, loc="left", fontsize=10)
        axes[channel].grid(alpha=.25)
    axes[-1].set_xlabel("Episode time (s)")
    fig.suptitle(f"Applied normalized actions, seed 7 checkpoint / evaluation seed 1000 ({trace['terminal_reason']})")
    save(fig, out / "final_applied_actions_seed1000.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    for seed, run in runs:
        for trace in final_traces(run):
            samples = trace["samples"]
            ax.plot([s["x_m"] for s in samples], [s["z_m"] for s in samples], color=COLORS.get(seed), alpha=.3, lw=.8)
    for seed in COLORS:
        ax.plot([], [], color=COLORS[seed], label=f"seed {seed}")
    ax.axhline(0, color="black", lw=.8)
    ax.set(title="Horizontal position versus altitude (final checkpoint evaluations)", xlabel="Horizontal position x (m)", ylabel="Altitude z (m)")
    ax.legend(ncol=5); ax.grid(alpha=.25)
    save(fig, out / "final_horizontal_position_vs_altitude.png")


def comparison_plots(current: list[tuple[int, Path]], baseline_root: Path, out: Path) -> None:
    baseline = seed_dirs(baseline_root)
    other = {seed: path for seed, path in baseline}
    matched = [(seed, path, other[seed]) for seed, path in current if seed in other]
    if not matched:
        raise FileNotFoundError(f"No matching seeds under comparison root {baseline_root}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for seed, gamma_run, base_run in matched:
        for run, label, style in ((base_run, "gamma=.99", "--"), (gamma_run, "gamma=.999", "-")):
            records = summaries(run)
            axes[0].plot([r["global_timestep"] for r in records], [np.mean(r["policy_std_by_channel"]) for r in records], linestyle=style, alpha=.7, color=COLORS[seed], label=f"seed {seed} {label}")
            axes[1].plot([r["global_timestep"] for r in records], [r["policy_mean_by_channel"][1] for r in records], linestyle=style, alpha=.7, color=COLORS[seed], label=f"seed {seed} {label}")
    axes[0].set(title="Policy standard deviation", xlabel="Training steps", ylabel="Mean channel std")
    axes[1].set(title="Body-Z policy mean", xlabel="Training steps", ylabel="Normalized policy mean")
    for ax in axes: ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.25)
    fig.suptitle("Matched-seed training comparison: gamma=.99 vs .999")
    save(fig, out / "comparison_policy_std_and_body_z_mean.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for seed, gamma_run, base_run in matched:
        for run, label, marker, offset in ((base_run, ".99", "o", -.08), (gamma_run, ".999", "s", .08)):
            means, sat, success, duration = [], [], [], []
            for requested in MILESTONES:
                summary = evaluation_summary(run, requested)
                means.append(summary["success_count"])
                sat.append(np.mean(summary.get("action_saturation", {}).get("applied_at_bound_rate_by_channel", [0,0,0])))
                success.append(summary["success_count"])
                duration.append(summary["mean_episode_steps"])
            x = np.arange(len(MILESTONES)) + offset
            axes[0].plot(x, success, marker=marker, color=COLORS[seed], linestyle="-" if label == ".999" else "--", alpha=.8, label=f"seed {seed} gamma={label}")
            axes[1].plot(x, duration, marker=marker, color=COLORS[seed], linestyle="-" if label == ".999" else "--", alpha=.8, label=f"seed {seed} gamma={label}")
    for ax in axes:
        ax.set_xticks(range(4), ["10k", "100k", "300k", "1M"])
        ax.grid(alpha=.25)
    axes[0].set(title="Deterministic landing successes", xlabel="Checkpoint request", ylabel="Successes (of 10)")
    axes[1].set(title="Evaluation episode duration", xlabel="Checkpoint request", ylabel="Mean steps (of 500 max)")
    axes[0].legend(fontsize=7, ncol=2); axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle("Matched-seed evaluation comparison")
    save(fig, out / "comparison_success_and_episode_duration.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharex=True)
    for seed, gamma_run, base_run in matched:
        for run, label, style in ((base_run, "gamma=.99", "--"), (gamma_run, "gamma=.999", "-")):
            rates = [evaluation_summary(run, requested).get("action_saturation", {}).get("applied_at_bound_rate_by_channel", [0, 0, 0]) for requested in MILESTONES]
            for channel, title, ylabel in CHANNELS:
                axes[channel].plot(range(4), [r[channel] for r in rates], marker="o", linestyle=style, color=COLORS[seed], alpha=.65, label=f"seed {seed} {label}")
    for channel, title, ylabel in CHANNELS:
        axes[channel].set(title=title, ylabel="Evaluation steps at action bound (fraction)", xticks=range(4), xticklabels=["10k", "100k", "300k", "1M"])
        axes[channel].grid(alpha=.25)
    axes[-1].legend(fontsize=6, ncol=2, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("Matched-seed applied-action saturation by checkpoint")
    save(fig, out / "comparison_applied_action_saturation.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for seed, gamma_run, base_run in matched:
        for run, label, style in ((base_run, "gamma=.99", "--"), (gamma_run, "gamma=.999", "-")):
            for tr in final_traces(run):
                if tr["seed"] != 1000: continue
                ss = tr["samples"]
                t = [s["time_s"] for s in ss]
                axes[0].plot(t, [s["z_m"] for s in ss], linestyle=style, color=COLORS[seed], alpha=.8, label=f"training seed {seed} {label}")
                axes[1].plot(t, [s["vz_mps"] for s in ss], linestyle=style, color=COLORS[seed], alpha=.8)
    axes[0].set(title="Matched evaluation seed 1000: final checkpoint", ylabel="Altitude z (m)")
    axes[1].set(xlabel="Episode time (s)", ylabel="Vertical velocity vz (m/s)")
    axes[0].legend(fontsize=7, ncol=2); axes[0].grid(alpha=.25); axes[1].grid(alpha=.25)
    fig.suptitle("Gamma comparison of altitude and vertical velocity")
    save(fig, out / "comparison_seed1000_altitude_vertical_velocity.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for seed, gamma_run, base_run in matched:
        for run, label, style in ((base_run, "gamma=.99", "--"), (gamma_run, "gamma=.999", "-")):
            for tr in final_traces(run):
                if tr["seed"] != 1000: continue
                ss = tr["samples"]
                t = [s["time_s"] for s in ss]
                axes[0].plot(t, [s["theta_rad"] for s in ss], linestyle=style, color=COLORS[seed], alpha=.8, label=f"training seed {seed} {label}")
                axes[1].plot(t, [s["omega_radps"] for s in ss], linestyle=style, color=COLORS[seed], alpha=.8)
    axes[0].set(title="Matched evaluation seed 1000: final checkpoint attitude", ylabel="Pitch theta (rad)")
    axes[1].set(xlabel="Episode time (s)", ylabel="Angular velocity omega (rad/s)")
    axes[0].legend(fontsize=7, ncol=2); axes[0].grid(alpha=.25); axes[1].grid(alpha=.25)
    fig.suptitle("Gamma comparison of pitch and angular velocity")
    save(fig, out / "comparison_seed1000_pitch_angular_velocity.png")

    fig, ax = plt.subplots(figsize=(9, 6))
    for seed, gamma_run, base_run in matched:
        for run, label, style in ((base_run, "gamma=.99", "--"), (gamma_run, "gamma=.999", "-")):
            for tr in final_traces(run):
                if tr["seed"] != 1000: continue
                ss = tr["samples"]
                ax.plot([s["x_m"] for s in ss], [s["z_m"] for s in ss], linestyle=style, color=COLORS[seed], alpha=.8, label=f"training seed {seed} {label}")
    ax.axhline(0, color="black", lw=.8)
    ax.set(title="Matched evaluation seed 1000: final checkpoint path", xlabel="Horizontal position x (m)", ylabel="Altitude z (m)")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.25)
    save(fig, out / "comparison_seed1000_horizontal_vs_altitude.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-root", type=Path)
    parser.add_argument("--docs-output", type=Path, help="Optional directory to receive copies of generated PNG files")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = seed_dirs(args.run_root)
    if not runs:
        raise SystemExit(f"No experiment seed folders found in {args.run_root}")
    plot_training(args.run_root, args.output)
    plot_eval_outcomes(runs, args.output)
    plot_final_trajectories(runs, args.output)
    if args.compare_root:
        comparison_plots(runs, args.compare_root, args.output)
    if args.docs_output:
        args.docs_output.mkdir(parents=True, exist_ok=True)
        for png in args.output.glob("*.png"):
            shutil.copy2(png, args.docs_output / png.name)
    print(f"Wrote {len(list(args.output.glob('*.png')))} PNG plots to {args.output}")


if __name__ == "__main__":
    main()
