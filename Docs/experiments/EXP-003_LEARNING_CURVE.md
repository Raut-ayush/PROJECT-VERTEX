# EXP-003: PPO learning curve under extended training

**Date:** 2026-11-08  
**Status:** Complete  
**Run root:** `runs/exp-003-learning-curve/`  
**Scope:** Simplified, headless educational simulation. This result does not establish physical controllability, safety, or flight readiness.

## 1. Objective and conclusion

This experiment asked whether the original PPO setup learns successful landings given substantially more training. Five independent runs (seeds 7–11) each requested 1,000,000 environment steps. Checkpoints were evaluated deterministically on seeds 1000–1009.

**Result:** none of the 200 checkpoint evaluations landed successfully. At 9,984 steps, all 50 episodes across the five runs failed out of bounds. By 99,968 steps, all 50 episodes timed out; the same was true at 300,032 and 1,000,064 steps. By the final checkpoint, the policy had largely converged to an almost deterministic body-Z action near 0.49, which applies about 9.8 N in this mathematical model and approximately balances its configured 9.81 N weight. It holds altitude near 8.9 m until the 500-step time limit rather than descending to the landing surface.

Longer training therefore changed the failure mode and developed state-dependent actions, but did not produce the intended landing behavior under this configuration. This is evidence against “it only needs more training” for the tested seeds and one-million-step budget. It does not prove that the task is infeasible or that all PPO runs would behave the same way.

## 2. Configuration and instrumentation

All runs used the unchanged baseline: PPO; gamma 0.99; network `[64, 64]`; 128 rollout steps; batch size 64; 5 epochs; learning rate 0.0003; GAE lambda 0.95; entropy coefficient 0; value coefficient 0.5; clip range 0.2; CPU; original environment, reward, observation, action mapping and physics. Seeds were 7, 8, 9, 10, and 11. Evaluation used the same ten fixed seeds (1000–1009) at each milestone.

Training commands used the project's virtual environment and the new per-seed runner:

```powershell
.\.venv\Scripts\python.exe -m vertex.learning.learning_curve --seed 7 --output-dir runs/exp-003-learning-curve/seed-7
.\.venv\Scripts\python.exe -m vertex.learning.learning_curve --seed 8 --output-dir runs/exp-003-learning-curve/seed-8
.\.venv\Scripts\python.exe -m vertex.learning.learning_curve --seed 9 --output-dir runs/exp-003-learning-curve/seed-9
.\.venv\Scripts\python.exe -m vertex.learning.learning_curve --seed 10 --output-dir runs/exp-003-learning-curve/seed-10
.\.venv\Scripts\python.exe -m vertex.learning.learning_curve --seed 11 --output-dir runs/exp-003-learning-curve/seed-11
```

The original baseline comparison was generated with:

```powershell
.\.venv\Scripts\python.exe -m vertex.learning.evaluate --checkpoint runs/my-training-run/ppo_vertex.zip --output-dir runs/exp-003-learning-curve/baseline-comparison --diagnostics
```

The nearest 128-step boundaries were 9,984, 99,968, 300,032, and 1,000,064. The final request was exactly midway between two boundaries, so it was rounded upward to ensure at least one million collected steps. Checkpoints were saved after each normal PPO update. The output directories are `runs/exp-003-learning-curve/seed-7/` through `seed-11/`; each contains configuration/version metadata, CSV training log, compact rollout JSONL, four checkpoints, and four evaluation directories.

For each rollout, instrumentation aggregates sampled preclip actions, actions passed to the environment, policy mean and standard deviation over the collected observations, completed episode returns/lengths and terminal categories. It also records the PPO training metrics. It does not write per-step training JSONL. Evaluation diagnostics are per-step and are limited to the 200 short fixed-seed evaluation episodes across the four checkpoints per run.

The installed SB3 2.9.2 collector was inspected. The summary callback reads actions and applied actions from collector locals after `env.step()` and does not replace them. Policy means/stds are obtained by a deterministic `get_distribution()` pass over the completed rollout observations; it samples no actions. Checkpoint saving occurs after the usual `PPO.train()` update. A parity test compared plain PPO and instrumented PPO: all 128 sampled and applied actions matched exactly, and final policy parameters matched exactly. This is direct evidence that this instrumentation path preserved the tested RNG/action sequence and update. The test does not constitute a bitwise comparison of every internal runtime value during all five long runs.

## 3. Training duration and compute

| Seed | Collected steps | Training seconds | Throughput (steps/s) | Rollout summaries |
|---:|---:|---:|---:|---:|
| 7 | 1,000,064 | 724.2 | 1,381 | 7,813 |
| 8 | 1,000,064 | 735.4 | 1,360 | 7,813 |
| 9 | 1,000,064 | 794.5 | 1,259 | 7,813 |
| 10 | 1,000,064 | 806.8 | 1,240 | 7,813 |
| 11 | 1,000,064 | 794.0 | 1,259 | 7,813 |
| **Total** | **5,000,320** | **3,854.9 (64.2 min)** | **1,297 mean** | **39,065** |

Training ran headlessly on CPU. Wall time above is the sum of training durations recorded in run metadata; it excludes the subsequent evaluation time. No GPU was used. Each run has its own four milestone checkpoints. The original baseline is separately evaluated in `runs/exp-003-learning-curve/baseline-comparison/` and was not modified.

## 4. Evaluation learning curve

Each cell below gives counts in the ten episodes for that training seed. `OOB` means out-of-bounds and `TL` means time-limit truncation. No unstable touchdown occurred.

| Requested steps (actual checkpoint) | Seed 7 | Seed 8 | Seed 9 | Seed 10 | Seed 11 | Aggregate success |
|---|---:|---:|---:|---:|---:|---:|
| 10,000 (9,984) | OOB 10 | OOB 10 | OOB 10 | OOB 10 | OOB 10 | 0/50 |
| 100,000 (99,968) | TL 10 | TL 10 | TL 10 | TL 10 | TL 10 | 0/50 |
| 300,000 (300,032) | TL 10 | TL 10 | TL 10 | TL 10 | TL 10 | 0/50 |
| 1,000,000 (1,000,064) | TL 10 | TL 10 | TL 10 | TL 10 | TL 10 | 0/50 |

| Requested steps | OOB | Unstable touchdown | Time limit | Mean duration (steps) | Mean return |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 50/50 | 0/50 | 0/50 | 72.3 | -12.219 |
| 100,000 | 0/50 | 0/50 | 50/50 | 500.0 | -2.917 |
| 300,000 | 0/50 | 0/50 | 50/50 | 500.0 | -2.692 |
| 1,000,000 | 0/50 | 0/50 | 50/50 | 500.0 | -2.709 |

The return improved substantially from the early out-of-bounds failures, but remained negative and did not indicate touchdown. At the final checkpoint, mean terminal state over all 50 evaluation episodes was `z=8.879 m`, `vz=-0.076 m/s`, `pitch=-0.013 rad`, and `omega=-0.0048 rad/s`. The vehicle was nearly stationary and upright at high altitude when the episode limit expired. At 300,032 steps, the corresponding mean was `z=8.941 m`, `vz=-0.0006 m/s`, `pitch=-0.022 rad`.

For reference, a fresh deterministic evaluation of the original 10,112-step baseline in the same output root yielded 0/10 successes and 10/10 out-of-bounds failures, mean duration 72.3 steps and mean return -12.219. The original checkpoint and baseline CSV hashes remained `6675eee26c6d64b05512a47a4874e32f1ab9f531d725f784c3af770c05e2725a` and `ddf9adcd957e9a5d19fa76868bc699c1064d03490f704042c068ba14da0514da` respectively, matching the recorded EXP-002 hashes.

## 5. Action distribution and PPO learning metrics

Action channel order is `(body-X force, body-Z force, pitch moment)`, normalized to `[-1,1]`. These are abstract simulator inputs. The following are averages across the five seed runs at the rollout nearest each checkpoint. Sample clipping is the fraction of sampled scalar actions outside the Box bounds before clipping. Applied saturation is the fraction delivered exactly at a bound; it is reported separately from PPO's `train/clip_fraction`.

| Checkpoint | Mean policy μ by channel | Mean policy σ by channel | Sample clipping by channel | Applied saturation by channel | PPO `clip_fraction` |
|---:|---|---|---|---|---:|
| 9,984 | [-0.211, 0.902, 0.081] | [0.992, 0.988, 1.025] | [35.62%, 47.50%, 35.78%] | same | 0.002 |
| 99,968 | [0.016, 0.685, -0.029] | [0.736, 0.785, 0.902] | [35.31%, 39.22%, 30.31%] | same | 0.053 |
| 300,032 | [0.008, 0.562, -0.008] | [0.223, 0.366, 0.522] | [0.16%, 19.22%, 18.75%] | same | 0.206 |
| 1,000,064 | [0.007, 0.491, 0.001] | [0.034, 0.067, 0.109] | [0%, 0%, 0%] | 0% for all channels | 0.242 |

By the 100,000-step checkpoint, sampled-policy standard deviation had fallen from about 1.0 and body-Z mean remained strongly positive. At later checkpoints, action variability and bound clipping declined sharply; mean body-Z action converged near 0.491. Multiplying by the simulator's 20 N action scale gives 9.82 N, close to the educational model's `mass × gravity = 9.81 N`. This alignment and the high-altitude, near-zero-velocity terminal states support the measured hover interpretation.

At the final PPO update, per-seed explained variance was 0.370, 0.998, 0.994, 0.873, and 0.716 for seeds 7–11. Approximate KL was 0.0103, 0.0436, 0.0285, 0.0066, and 0.0175; PPO clip fraction was 0.181, 0.409, 0.223, 0.203, and 0.195. Final learned `train/std` ranged from 0.062 to 0.081. These are optimization/value-fit diagnostics, not measures of landing success. The high explained variance for some seeds does not mean the policy learned the desired terminal behavior.

The evaluation action-bound saturation rates show the behavior transition clearly. Mean deterministic applied-at-bound rates across the five runs were `[0.08%, 62.96%, 13.62%]` at 9,984 steps; `[14.08%, 0.40%, 0.08%]` at 99,968; `[0.04%, 0.21%, 0.21%]` at 300,032; and `[0.01%, 0.11%, 0.15%]` at 1,000,064. Deterministic evaluation saturation is a separate measure from stochastic training-time sampled clipping.

## 6. Controlled policy probes

`runs/exp-003-learning-curve/policy_state_probes.json` records deterministic bounded actions for 273 checkpoint/state pairs: the original baseline and every checkpoint, queried on the same base state and one-variable changes in altitude, vertical speed, horizontal position and speed, pitch, and angular velocity. These are valid educational simulator states, not new training data. The probes are input-output observations and do not prove closed-loop stability or causation in trajectories.

Across the five seeds, the mean change in bounded action when moving from the negative to positive value of each state variable was:

| State variable change | At 9,984 steps: Δ(body-X, body-Z, moment) | At 1,000,064 steps: Δ(body-X, body-Z, moment) |
|---|---|---|
| Altitude 8 m → 10 m | [-0.007, -0.001, +0.007] | [-0.022, -0.045, -0.074] |
| Vertical speed -0.5 → +0.5 m/s | [-0.009, -0.009, +0.012] | [-0.061, -1.421, +0.009] |
| Horizontal position -1 m → +1 m | [-0.012, -0.001, -0.016] | [-0.092, +0.011, -0.020] |
| Horizontal speed -0.5 → +0.5 m/s | [-0.031, +0.001, -0.026] | [-1.734, +0.350, +0.338] |
| Pitch -0.1 → +0.1 rad | [+0.018, -0.009, -0.004] | [-0.111, -0.046, -1.728] |
| Angular rate -0.05 → +0.05 rad/s | [+0.004, -0.001, +0.001] | [-0.109, +0.009, -1.581] |

This demonstrates that the final policy's output depends on its state inputs, especially vertical/horizontal speed, pitch, and angular rate. Pitch and angular-rate probes change moment strongly, and upward velocity changes body-Z action downward on average. However, large probe changes can also include action saturation and cross-channel coupling. They do not show that the responses are consistently helpful across the reachable state space. Most importantly, the evaluated policy still holds altitude and times out instead of beginning a successful descent.

## 7. Confirmed findings and interpretation

- All five seeds completed 1,000,064 steps; all 20 checkpoint evaluations completed on all ten fixed seeds.
- Success count was zero at every checkpoint. There were no unstable touchdowns. The failure category transitioned from universal early out-of-bounds to universal time limit by 99,968 steps.
- The policy moved from a noisy, saturated upward-force policy toward a low-variance hover policy. Training-time action saturation became almost absent by one million steps.
- Fixed-state probes show state-dependent action responses at the final checkpoint, but this learned behavior did not result in descent or touchdown in evaluation.
- The original checkpoint and baseline progress log were not overwritten. Their hashes match the previously recorded hashes.
- This experiment tests the specified five training seeds and fixed evaluation states only. It does not establish universal PPO learnability or simulator validity.

## 8. Recommended next experiment

Do not increase training duration again without an explicit hypothesis. The most directly supported next investigation is a **reward/termination ranking test focused on hover versus a successful landing at the full 500-step episode horizon**, using the actual reward implementation and paired initial states. The existing reward gives a positive terminal bonus for success, but these results show the optimizer can find a stable time-limit hover across five seeds. Quantifying the per-step shaping, discounting, and truncation bootstrapping along those two trajectories would test whether the learned hover is locally attractive under the training objective. This should be an analysis-only test first; do not change the reward or start another PPO run automatically.

## 9. Limitations

- Five training seeds and ten fixed evaluation seeds do not cover every initialization or policy outcome.
- Each model was evaluated deterministically; stochastic evaluation behavior can differ.
- Policy probes test a small set of valid states and do not establish robust closed-loop stabilization.
- The rollout mean/std calculation adds one deterministic forward pass over 128 stored observations per PPO update. It consumes no random samples, but the experiment did not include an uninstrumented one-million-step control run, so the instrumentation's long-run runtime overhead is not quantified.
- PPO's explained variance, KL, clip fraction, episode return, and action saturation answer different questions; none alone establishes task success.
- `time_limit` is a Gymnasium truncation, not a successful or failed touchdown. Its evaluation return contains only the actual per-step shaping accrued before truncation.
- The simulation omits physical effects and is not a validated flight model or controller.
