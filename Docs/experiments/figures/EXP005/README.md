# EXP-005 static plots

These 17 PNG plots use the saved EXP-005 rollout summaries, evaluation reports, traces, and diagnostics. They include the standard experiment plots and matched-seed comparisons against EXP-003.

Regenerate them with:

```powershell
.\.venv\Scripts\python.exe scripts/plot_learning_curve.py --run-root runs/exp-005-long-horizon --output runs/exp-005-long-horizon/figures --compare-root runs/exp-003-learning-curve --docs-output Docs/experiments/figures/EXP005
```

No plots are produced during training.
