# EXP-005 — Long-Horizon Discount Training

**Status:** Complete  
**Simulation scope:** Simplified educational 2D planar landing environment only. No physical controllability, safety, or flight-readiness claim follows from this experiment.

## 1. Hypothesis

EXP-003 policies often converged to time-limit hover, and EXP-004 found that the tested reference landing’s discounted-return margin over hover was small at gamma=.99. EXP-005 tests whether increasing only gamma to .999 improves learning of delayed descent and landing.

## 2. Pre-registered decision rule

These criteria were recorded before EXP-005 training starts and will not be changed after results are observed.

### Evidence supporting the gamma hypothesis

Treat gamma=.999 as supported if **at least 3 of 5 training seeds** each achieve at least one successful deterministic landing across evaluation seeds 1000–1009 **and each training run records at least 50 successful training episodes**. Also examine whether behavior begins transitioning from hover into controlled descent.

### Evidence weakening the hypothesis

Treat the hypothesis as unsupported if evaluations remain dominated by time-limit hovering, deterministic landing success remains absent in most seeds, and exploration collapses without the policy learning descent.

### Inconclusive

Classify results as inconclusive when these criteria are only partly met or improvements are inconsistent across seeds.

## 3. Configuration and exact parameter difference

Five independent CPU, headless PPO runs used training seeds 7, 8, 9, 10, and 11. Each requested 1,000,000 steps and saved the nearest complete-rollout checkpoints to 10,000, 100,000, 300,000, and 1,000,000: actual boundaries were 9,984, 99,968, 300,032, and 1,000,064. Each checkpoint was evaluated deterministically on seeds 1000–1009.

| Parameter | EXP-003 baseline | EXP-005 |
|---|---:|---:|
| PPO gamma | 0.99 | **0.999** |
| Training seeds | 7–11 | 7–11 |
| Requested steps per run | 1,000,000 | 1,000,000 |
| Network | [64, 64] | [64, 64] |
| Rollout / batch / epochs | 128 / 64 / 5 | 128 / 64 / 5 |
| Learning rate | 0.0003 | 0.0003 |
| GAE lambda | 0.95 | 0.95 |
| Entropy / value coefficient | 0 / 0.5 | 0 / 0.5 |
| Clip range | 0.2 | 0.2 |
| Environment, physics, reward, observations, actions | Original | Original |
| Device / rendering | CPU / headless | CPU / headless |

The sole PPO configuration change was gamma. Existing checkpoints and run artifacts remain preserved. Each run has an independent output directory under `runs/exp-005-long-horizon/`. The consolidated configuration is saved in `runs/exp-005-long-horizon/experiment_config.json`; each seed folder also contains `run_metadata.json`.

## 4. Graphical analysis workflow

The reusable analysis-only script is `scripts/plot_learning_curve.py`. It reads saved rollout summaries, SB3 training logs, evaluation reports, episode traces, and evaluation diagnostics. EXP-003 plots are saved under `runs/exp-003-learning-curve/figures/` and copied to `Docs/experiments/figures/EXP003/`.

EXP-005 plots are saved under `runs/exp-005-long-horizon/figures/` and `Docs/experiments/figures/EXP005/`, including matched-seed comparisons against EXP-003. Static plotting uses Matplotlib’s `Agg` backend after runs finish; no visualization is added to the training loop. Reproduce the graphs with:

```powershell
.\.venv\Scripts\python.exe scripts/plot_learning_curve.py --run-root runs/exp-003-learning-curve --output runs/exp-003-learning-curve/figures --docs-output Docs/experiments/figures/EXP003
.\.venv\Scripts\python.exe scripts/plot_learning_curve.py --run-root runs/exp-005-long-horizon --output runs/exp-005-long-horizon/figures --compare-root runs/exp-003-learning-curve --docs-output Docs/experiments/figures/EXP005
```

The workflow is documented in `Docs/experiments/GRAPHICAL_ANALYSIS_WORKFLOW.md`. Evaluation traces remain independently replayable with the optional viewer.

## 5. Results

### Training time and completed-episode outcomes

All runs collected 1,000,064 steps (5,000,320 combined) on CPU. Recorded training time totaled 4,683.7 seconds (78.1 minutes; mean 936.8 seconds/run), excluding checkpoint evaluation. No GPU or rendering was used.

Recorded software was CPython 3.12.3, Stable-Baselines3 2.9.2, PyTorch 2.15.0+cpu, Gymnasium 1.4.0, and NumPy 2.5.4. Per-run metadata records source revision `05e589cad2877011b929c0ede28ec4bd17573bde` and the dirty-working-tree flag.

| Seed | Training seconds | Completed episodes | Success | Unstable touchdown | Out of bounds | Time limit | Mean completed-episode return | Mean episode length (steps) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 929.5 | 17,038 | 0 | 15,693 | 1,003 | 342 | -10.991 | 58.7 |
| 8 | 913.1 | 3,440 | 0 | 1,225 | 506 | 1,709 | -7.605 | 290.6 |
| 9 | 991.0 | 4,737 | 0 | 767 | 2,470 | 1,500 | -9.105 | 211.1 |
| 10 | 1,012.4 | 8,663 | 0 | 5,834 | 1,902 | 927 | -10.510 | 115.4 |
| 11 | 837.7 | 4,090 | 0 | 1,288 | 1,173 | 1,629 | -8.193 | 244.4 |
| **Total / weighted mean** | **4,683.7** | **37,968** | **0** | **24,807** | **7,054** | **6,107** | **-10.037** | **131.7** |

Training did not record a successful landing in any seed. Training episodes were dominated by unstable touchdown or out-of-bounds events for seeds 7, 9, and 10; seeds 8 and 11 recorded more time-limit episodes but still no successes.

### Deterministic evaluation outcomes

Counts aggregate 50 evaluation episodes (five models × ten fixed seeds) at each checkpoint. `TL` is time-limit truncation.

| Checkpoint actual steps | Success | Unstable touchdown | Out of bounds | Time limit | Mean duration (steps) | Mean return |
|---:|---:|---:|---:|---:|---:|---:|
| 9,984 | 0 | 0 | 50 | 0 | 63.3 | -12.50 |
| 99,968 | 0 | 10 | 30 | 10 | 166.6 | -10.84 |
| 300,032 | 0 | 10 | 0 | 40 | 409.7 | -5.26 |
| 1,000,064 | 0 | 10 | 0 | 40 | 407.6 | -4.26 |

EXP-003 comparison at the same checkpoints was: 9,984 steps: 50/50 out of bounds; each later checkpoint: 50/50 time limit, 0 touchdowns. Gamma=.999 did not improve deterministic landing success at any milestone. It changed the intermediate failure mix: three models had out-of-bounds evaluations and one had unstable touchdowns at 99,968; one model had unstable touchdowns at 300,032; seed 7 ended with ten unstable touchdowns at the final checkpoint.

### Final model behavior and action distributions

| Training seed | Final evaluation outcomes (10 episodes) | Mean terminal z (m) | Mean terminal vz (m/s) | Mean terminal pitch (rad) | Mean terminal omega (rad/s) | Final body-Z policy mean | Mean final policy std across channels |
|---:|---|---:|---:|---:|---:|---:|---:|
| 7 | 10 unstable touchdowns | -0.214 | -23.669 | 0.633 | 1.536 | -3.350 | 0.320 |
| 8 | 10 time limits | 3.448 | -0.010 | 0.050 | 0.015 | 0.470 | 0.187 |
| 9 | 10 time limits | 10.748 | 0.151 | 0.000 | -0.001 | 0.498 | 0.124 |
| 10 | 10 time limits | 8.379 | 0.011 | 0.016 | -0.009 | 0.481 | 0.164 |
| 11 | 10 time limits | 8.906 | 0.079 | 0.034 | 0.010 | 0.494 | 0.081 |

Seeds 8, 10, and 11 learned near-upright, near-zero-vertical-speed behavior but held at different altitudes; seed 8 settled around 3.45 m, seed 10 around 8.38 m, and seed 11 around 8.91 m. Seed 9 instead drifted upward to about 10.75 m with a small positive vertical speed. Seed 7 developed a high-variance, strongly saturated action policy and hit the ground at roughly -23.7 m/s vertical speed with significant angular rate. No model showed a controlled descent ending in a successful touchdown.

Across seeds 8–11, final body-Z policy means remained near the EXP-003 hover level (roughly 0.47–0.50). Seed 7 diverged sharply: its final raw policy means were about -3.35 body-Z and +6.28 moment, and its deterministic evaluation saturated the body-Z and moment channels for essentially all steps. The other four seeds had low deterministic action-bound saturation, mostly below 0.5% per channel. Mean policy standard deviation across channels fell from initial values near 1 to 0.081–0.320. This is a substantial reduction in exploration, but it did not produce descent in the four hovering policies.

EXP-003’s final mean policy standard deviations by channel were approximately `[0.033, 0.066, 0.108]` with body-Z means near `[0.480, 0.492]` for four hovering seeds (the five seed means range 0.480–0.505). EXP-005 retained more variance on average, but was less consistent: one seed became unstable and the other four still hovered. The body-Z action remained close to the hover command for those four, rather than transitioning into a landing descent.

Final checkpoint PPO metrics varied by seed. Explained variance was 0.997, 1.000, 0.996, 0.993, and 0.182; approximate KL 0.0189, 0.0417, 0.0153, 0.0075, and 0.0105; PPO `train/clip_fraction` 0.181, 0.302, 0.289, 0.214, and 0.183; and learned `train/std` 0.320, 0.187, 0.124, 0.164, and 0.081. These optimization statistics do not establish landing skill.

### Decision-rule assessment

**Classification: hypothesis unsupported under the pre-registered weakening rule.** The support rule was not met: no seed produced a successful deterministic evaluation landing, and no run recorded even one successful training episode, far below 50 per run. At the final checkpoint 40/50 episodes timed out in hover and 10/50 ended in unstable touchdown; deterministic success was absent in all five seeds. Exploration standard deviation dropped substantially from its initial value without controlled descent in the four hovering policies. Thus gamma=.999 did not show an improvement over gamma=.99 for the intended landing behavior. It changed some failure dynamics but did not change the outcome into a landing.

## 6. Plots and offline playback

The requested static plots are in `Docs/experiments/figures/EXP003/` and `Docs/experiments/figures/EXP005/`; corresponding run-local copies are under each experiment’s `figures/` directory. The reusable plotting script generated 11 EXP-003 plots and 17 EXP-005/comparison plots.

Selected figures:

- [EXP-003 training reward](figures/EXP003/training_reward_vs_timesteps.png)
- [EXP-003 seed 7 successes and policy standard deviation](figures/EXP003/seed7_successes_vs_policy_std.png)
- [EXP-005 evaluation outcomes](figures/EXP005/evaluation_outcomes_by_checkpoint.png)
- [Matched gamma comparison: policy standard deviation and body-Z mean](figures/EXP005/comparison_policy_std_and_body_z_mean.png)
- [Matched evaluation seed 1000: altitude and vertical velocity](figures/EXP005/comparison_seed1000_altitude_vertical_velocity.png)
- [Matched evaluation seed 1000: horizontal position versus altitude](figures/EXP005/comparison_seed1000_horizontal_vs_altitude.png)

The saved JSONL traces can be replayed independently. Examples for evaluation seed 1000:

```powershell
# Gamma=.999 representative hover (seed 8; 500-step time-limit episode)
.\.venv\Scripts\python.exe -m vertex.visualization.viewer runs/exp-005-long-horizon/seed-8/evaluations/requested_001000000/episode_traces.jsonl --seed 1000

# Gamma=.999 failed unstable-touchdown episode (seed 7)
.\.venv\Scripts\python.exe -m vertex.visualization.viewer runs/exp-005-long-horizon/seed-7/evaluations/requested_001000000/episode_traces.jsonl --seed 1000
```

No successful EXP-005 landing trace exists to replay. Playback is optional and uses saved evaluation traces only; no rendering ran during training.

The viewer successfully loaded both sample traces and saved static previews under `runs/exp-005-long-horizon/playback-previews/`. Interactive playback uses the same commands without `--save-image`.

## 7. Reproduction commands

The five runs were launched sequentially with:

```powershell
$runRoot = 'runs/exp-005-long-horizon'
foreach ($seed in 7,8,9,10,11) {
  .\.venv\Scripts\python.exe -m vertex.learning.learning_curve --seed $seed --gamma 0.999 --experiment EXP-005 --output-dir "$runRoot/seed-$seed"
}
```

## 8. Engineering conclusion and next action

Changing only gamma to .999 did **not** make PPO learn to descend, stabilize through touchdown, or land. Four models ended in a hovering or slowly drifting state; one model became unstable and impacted at very high speed. The more noticeable change was a different mix of intermediate outcomes and more persistent action variance in several seeds, not successful landing behavior. Mean evaluation return was worse than EXP-003 at the final checkpoint (-4.26 versus about -2.71), largely because seed 7’s unstable impacts reduced return.

This result weakens the hypothesis that gamma=.99 alone prevented delayed landing behavior. It does not prove discounting is irrelevant: the tested seeds and finite training budget are limited, and EXP-004 identified a separate finite-horizon truncation/bootstrap mismatch. The next engineering step should be analysis of how that known timeout semantic affects finite-horizon targets before planning any further training. Do not start EXP-006 automatically.

## 9. Limitations

- Five training seeds and ten deterministic evaluation seeds do not cover the full initialization or policy distributions.
- Deterministic evaluation does not measure stochastic deployment behavior.
- The source revision and dirty-working-tree state are preserved in each run’s metadata; reproducibility should use the saved run artifacts and configuration rather than assuming a clean source checkout.
- The original baseline checkpoint and progress CSV hashes still match the values recorded in EXP-003 (`6675eee26c6d64b05512a47a4874e32f1ab9f531d725f784c3af770c05e2725a` and `ddf9adcd957e9a5d19fa76868bc699c1064d03490f704042c068ba14da0514da`).
- The reference-return projection motivated this isolated test but is not proof of what PPO should learn; critic, GAE, and timeout bootstrapping remain part of the objective.
- The EXP-003 and EXP-005 results are from a simplified educational simulator. A successful simulated touchdown would still not establish physical controllability or safety.

## 6. Interpretation boundary

The experiment tests gamma under this specific simulator, reward, initialization distribution, PPO setup, and seed set. It cannot establish physical vehicle controllability or validate a rocket flight controller.
