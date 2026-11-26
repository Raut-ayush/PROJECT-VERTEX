# Experiment graphical analysis workflow

Static plots are generated after training from saved experiment artifacts. The training path does not import Matplotlib or start a viewer.

Matplotlib is optional; install the visualization extra once if needed:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[visualization]"
```

## Generate plots

```powershell
.\.venv\Scripts\python.exe scripts/plot_learning_curve.py --run-root runs/exp-003-learning-curve --output runs/exp-003-learning-curve/figures --docs-output docs/experiments/figures/EXP003
.\.venv\Scripts\python.exe scripts/plot_learning_curve.py --run-root runs/exp-005-long-horizon --output runs/exp-005-long-horizon/figures --compare-root runs/exp-003-learning-curve --docs-output docs/experiments/figures/EXP005
```

The script reads the rollout summary JSONL, SB3 progress CSV, checkpoint evaluation JSON, episode traces, and per-step evaluation diagnostics. It generates learning curves, terminal outcomes, fixed-seed evaluation categories, final state trajectories, applied actions, and horizontal position versus altitude. With `--compare-root`, it adds matched-seed gamma comparisons.

The script uses Matplotlib's noninteractive `Agg` backend, writes PNG files only, and is not part of training or evaluation. For another experiment with the same artifact layout, pass its run root and a new output directory. It expects seed folders named `seed-7` through `seed-11` and standard requested-checkpoint evaluation folders.

Saved episode traces remain compatible with the existing optional playback viewer; static plotting and viewer playback are separate from training.
