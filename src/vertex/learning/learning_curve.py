"""Run and evaluate the EXP-003 long-training learning-curve study.

This module adds read-only rollout summaries and post-update checkpoints to the
existing PPO configuration. It remains a headless educational simulation.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from vertex.environment import LandingEnv, LandingEnvConfig
from vertex.learning.evaluate import evaluate_checkpoint
from vertex.learning.train import TrainingConfig, _package_version, _source_state

REQUESTED_MILESTONES = (10_000, 100_000, 300_000, 1_000_000)
EVALUATION_SEEDS = tuple(range(1000, 1010))


def nearest_rollout_boundaries(targets: tuple[int, ...], rollout_steps: int) -> dict[int, int]:
    """Map requested steps to nearest boundaries; final midpoint rounds upward."""
    result: dict[int, int] = {}
    for index, target in enumerate(targets):
        lower = target // rollout_steps * rollout_steps
        upper = lower if lower == target else lower + rollout_steps
        if lower == upper:
            boundary = lower
        elif lower == target:
            boundary = lower
        elif upper - target < target - lower:
            boundary = upper
        elif upper - target > target - lower:
            boundary = lower
        else:
            boundary = upper if index == len(targets) - 1 else lower
        result[target] = boundary
    return result


class RolloutSummaryCallback(BaseCallback):
    """Aggregate collector values without modifying actions or rollout data."""

    def __init__(self) -> None:
        super().__init__(verbose=0)
        self.reset_rollout()

    def reset_rollout(self) -> None:
        self.steps = 0
        self.raw_clipped = np.zeros(3, dtype=np.int64)
        self.applied_saturated = np.zeros(3, dtype=np.int64)
        self.episode_returns: list[float] = []
        self.episode_lengths: list[int] = []
        self.terminal_categories: Counter[str] = Counter()

    def _on_step(self) -> bool:
        local = self.locals
        sampled = np.asarray(local["actions"])
        applied = np.asarray(local["clipped_actions"])
        low = np.asarray(self.training_env.action_space.low)
        high = np.asarray(self.training_env.action_space.high)
        self.raw_clipped += np.logical_or(sampled < low, sampled > high).sum(axis=0)
        self.applied_saturated += np.logical_or(applied <= low, applied >= high).sum(axis=0)
        self.steps += sampled.shape[0]
        for done, info in zip(local["dones"], local["infos"], strict=True):
            if done:
                episode = info.get("episode", {})
                if "r" in episode:
                    self.episode_returns.append(float(episode["r"]))
                    self.episode_lengths.append(int(episode["l"]))
                self.terminal_categories[str(info.get("terminal_reason", "unknown"))] += 1
        return True


class LearningCurvePPO(PPO):
    """PPO that writes summary/checkpoint artifacts after its normal update."""

    def __init__(self, *args: Any, run_path: Path, targets: dict[int, int], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.run_path = run_path
        self.targets = targets
        self.rollout_callback: RolloutSummaryCallback | None = None
        self._summary_stream: Any = None

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params() + [
            "run_path", "targets", "rollout_callback", "_summary_stream"
        ]

    def train(self) -> None:
        # Collector has finished; evaluate the old rollout policy on the exact
        # collected observations. get_distribution is deterministic and draws
        # no samples. The extra read-only pass cannot change the rollout/RNG.
        callback = self.rollout_callback
        if callback is None:
            raise RuntimeError("rollout summary callback is not attached")
        obs = self.rollout_buffer.observations.reshape((-1, *self.observation_space.shape))
        obs_tensor, _ = self.policy.obs_to_tensor(obs)
        with torch.no_grad():
            distribution = self.policy.get_distribution(obs_tensor).distribution
            means = distribution.mean.detach().cpu().numpy()
            stds = distribution.stddev.detach().cpu().numpy()
        mean_by_channel = means.mean(axis=0)
        std_by_channel = stds.mean(axis=0)

        super().train()
        metrics = {
            key: float(value)
            for key, value in self.logger.name_to_value.items()
            if key.startswith("train/") and isinstance(value, (int, float, np.number))
        }
        step = int(self.num_timesteps)
        record = {
            "schema_version": 1,
            "global_timestep": step,
            "rollout_index": step // self.n_steps,
            "rollout_environment_steps": callback.steps,
            "policy_mean_by_channel": mean_by_channel.tolist(),
            "policy_std_by_channel": std_by_channel.tolist(),
            "sampled_action_clipped_count_by_channel": callback.raw_clipped.tolist(),
            "sampled_action_clipped_rate_by_channel": (callback.raw_clipped / max(callback.steps, 1)).tolist(),
            "applied_action_saturated_count_by_channel": callback.applied_saturated.tolist(),
            "applied_action_saturated_rate_by_channel": (callback.applied_saturated / max(callback.steps, 1)).tolist(),
            "episodes_completed": len(callback.episode_returns),
            "episode_returns": callback.episode_returns,
            "episode_lengths": callback.episode_lengths,
            "terminal_categories": dict(callback.terminal_categories),
            "training_metrics": metrics,
        }
        if self._summary_stream is None:
            raise RuntimeError("rollout summary stream is not open")
        self._summary_stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._summary_stream.flush()

        for requested, boundary in self.targets.items():
            if step == boundary:
                path = self.run_path / "checkpoints" / f"step_{step:09d}.zip"
                self.save(str(path.with_suffix("")))
        callback.reset_rollout()


def run_seed(
    seed: int,
    output_dir: str | Path,
    requested_steps: int = 1_000_000,
    gamma: float = 0.99,
    experiment: str = "EXP-003",
) -> dict[str, Any]:
    """Train one independent baseline PPO run, optionally varying gamma only."""
    if seed not in (7, 8, 9, 10, 11):
        raise ValueError("EXP-003 seeds must be one of 7, 8, 9, 10, or 11")
    if requested_steps != 1_000_000:
        raise ValueError("requested training duration is fixed at 1,000,000 steps")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be between 0 and 1 inclusive")
    run_path = Path(output_dir)
    if run_path.exists():
        raise FileExistsError(f"Run directory already exists; preserving existing data: {run_path}")
    run_path.mkdir(parents=True)
    (run_path / "logs").mkdir()
    (run_path / "checkpoints").mkdir()
    (run_path / "evaluations").mkdir()

    training = TrainingConfig(total_timesteps=requested_steps, seed=seed, gamma=gamma)
    environment = LandingEnvConfig()
    boundaries = nearest_rollout_boundaries(REQUESTED_MILESTONES, training.n_steps)
    summary_callback = RolloutSummaryCallback()
    env = LandingEnv(environment)
    model = LearningCurvePPO(
        "MlpPolicy", env, run_path=run_path, targets=boundaries,
        seed=training.seed, device="cpu", n_steps=training.n_steps,
        batch_size=training.batch_size, n_epochs=training.n_epochs,
        gamma=training.gamma, policy_kwargs={"net_arch": list(training.hidden_layers)},
        verbose=0,
    )
    model.rollout_callback = summary_callback
    model.set_logger(configure(str(run_path / "logs"), ["csv"]))
    model._summary_stream = (run_path / "rollout_summaries.jsonl").open("w", encoding="utf-8")
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    try:
        model.learn(total_timesteps=requested_steps, progress_bar=False, callback=summary_callback)
        elapsed = time.perf_counter() - started
        actual_steps = int(model.num_timesteps)
        final_path = run_path / "checkpoints" / f"step_{actual_steps:09d}.zip"
        model.save(str(final_path.with_suffix("")))
    finally:
        model._summary_stream.close()
        env.close()

    metadata = {
        "experiment": experiment,
        "run_started_utc": started_utc,
        "seed": seed,
        "algorithm": "PPO",
        "device": "cpu",
        "python": platform.python_version(),
        "packages": {name: _package_version(name) for name in ("stable-baselines3", "torch", "gymnasium", "numpy")},
        "training_config": {
            **asdict(training),
            "hidden_layers": list(training.hidden_layers),
            "learning_rate": 0.0003, "gae_lambda": 0.95, "ent_coef": 0.0,
            "vf_coef": 0.5, "clip_range": 0.2,
        },
        "environment_config": asdict(environment),
        "requested_timesteps": requested_steps,
        "actual_timesteps": actual_steps,
        "rollout_steps": training.n_steps,
        "milestone_boundaries": {str(key): value for key, value in boundaries.items()},
        "elapsed_seconds": elapsed,
        "steps_per_second": actual_steps / elapsed,
        "rollout_summaries": "rollout_summaries.jsonl",
        "training_log": "logs/progress.csv",
        "final_checkpoint": str(final_path.relative_to(run_path)),
        "source_state": _source_state(),
        "interpretation": "Simplified educational simulation; no physical controller validation.",
    }
    (run_path / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    evaluation_results = []
    for requested, boundary in boundaries.items():
        checkpoint = run_path / "checkpoints" / f"step_{boundary:09d}.zip"
        evaluation_dir = run_path / "evaluations" / f"requested_{requested:09d}"
        result = evaluate_checkpoint(checkpoint, evaluation_dir, seeds=EVALUATION_SEEDS, diagnostics=True)
        diagnostic_path = evaluation_dir / "step_diagnostics.jsonl"
        clipped = np.zeros(3, dtype=np.int64)
        applied_sat = np.zeros(3, dtype=np.int64)
        count = 0
        with diagnostic_path.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                raw = np.asarray(item["raw_deterministic_policy_action"])
                applied = np.asarray(item["action_applied"])
                clipped += (np.abs(raw) > 1.0).astype(np.int64)
                applied_sat += (np.abs(applied) >= 1.0).astype(np.int64)
                count += 1
        result["action_saturation"] = {
            "steps": count,
            "deterministic_raw_out_of_bounds_rate_by_channel": (clipped / max(count, 1)).tolist(),
            "applied_at_bound_rate_by_channel": (applied_sat / max(count, 1)).tolist(),
        }
        (evaluation_dir / "evaluation.json").write_text(
            json.dumps({"summary": result, "episodes": json.loads((evaluation_dir / "evaluation.json").read_text(encoding="utf-8"))["episodes"]}, indent=2) + "\n",
            encoding="utf-8",
        )
        evaluation_results.append({"requested_steps": requested, "actual_steps": boundary, "evaluation_dir": str(evaluation_dir.relative_to(run_path))})
    metadata["evaluations"] = evaluation_results
    (run_path / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(7, 8, 9, 10, 11))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--experiment", default="EXP-003")
    args = parser.parse_args()
    metadata = run_seed(args.seed, args.output_dir, gamma=args.gamma, experiment=args.experiment)
    print(
        f"{args.experiment} seed {args.seed}: gamma={args.gamma}, "
        f"{metadata['actual_timesteps']} steps in {metadata['elapsed_seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
