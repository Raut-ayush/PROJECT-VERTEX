# EXP-004 — Objective and Critic Audit

**Date:** 2026-11-08  
**Scope:** Read-only analysis of EXP-003 training summaries and final checkpoints. No training, simulator, reward, observation, action, or checkpoint changes were made.

## 1. Executive summary

EXP-003 recorded **11,318 completed training episodes** across five million-step runs. Only **5** were successful landings (0.044%); all five occurred in seed 7. The other 11,313 episodes ended in unstable touchdown (765), out of bounds (978), or time-limit truncation/hover (9,570). Training therefore supplied very few successful examples to learn from.

The five final critics do **not** consistently value hover above a successful descent state: four assign greater value to a near-touchdown reference-controller state than to a matched hover state; seed 7 assigns much less. Across the five, the mean difference is small (-0.018 value units against descent). However, these are off-policy probes, not measured returns, and critic estimates vary substantially by seed. The critics assign nonzero negative value at the encoded zero-time observation, consistent with the timeout-bootstrap behavior below.

The environment has a finite 500-step horizon, exposes remaining time, and returns that horizon as `truncated=True`. Installed SB3 treats a truncation as a time limit and bootstraps from the terminal observation. That produces a target inconsistent with a finite-horizon task, where value after the last step should be zero. Measured terminal critic values are around -0.5, so SB3 adds about -0.5 to the last reward. This semantic mismatch is confirmed; whether it materially causes hover convergence is not established.

Correct finite-horizon calculations show that, from the same upright state, a successful reference landing narrowly beats a 500-step hover at gamma=.99 (+0.131 discounted-return margin), while the gap is much larger at gamma=.999 (+7.190). A gamma=.999 multi-seed experiment is justified as a targeted test of discount horizon, but it should be interpreted alongside the known truncation bootstrap mismatch. No experiment was started.

## 2. Training terminal event counts

Counts below come only from each EXP-003 **training rollout summary JSONL**, not milestone evaluation results. A “time limit” event is a completed episode returned as a Gymnasium truncation.

| Training seed | Episodes | Success | Unstable touchdown | Out of bounds | Time limit |
|---:|---:|---:|---:|---:|---:|
| 7 | 2,302 | 5 | 262 | 170 | 1,865 |
| 8 | 2,193 | 0 | 103 | 147 | 1,943 |
| 9 | 2,342 | 0 | 190 | 252 | 1,900 |
| 10 | 2,287 | 0 | 124 | 241 | 1,922 |
| 11 | 2,194 | 0 | 86 | 168 | 1,940 |
| **Total** | **11,318** | **5** | **765** | **978** | **9,570** |

The five successes were reported in seed 7 rollouts ending at global steps 71,296; 103,808; 105,856; 131,968; and 132,480. Rollout summaries have 128-step resolution, so they do not identify the exact step inside each rollout. The summaries show no successful episodes in seeds 8–11. At the first requested checkpoint (nearest full rollout: 9,984 steps), none of the five runs had recorded a success.

## 3. Critic values and comparisons

All values below are scalar critic predictions from the preserved final checkpoints at 1,000,064 steps. They are **not** measured trajectory returns. Each model was evaluated on the same normalized observations. The hover state is upright and motionless at z=8.9 m; only observation index 7 (remaining-time fraction) changes. The descent states come from the existing full-state simulation-only reference controller, not from an EXP-003 PPO trajectory.

### Same hover state at different remaining times

| Remaining-time fraction | Seed 7 | Seed 8 | Seed 9 | Seed 10 | Seed 11 | Mean |
|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | -0.564 | -0.550 | -0.590 | -0.533 | -0.550 | -0.558 |
| 0.75 | -0.567 | -0.530 | -0.576 | -0.522 | -0.548 | -0.548 |
| 0.50 | -0.570 | -0.512 | -0.559 | -0.509 | -0.544 | -0.539 |
| 0.10 | -0.578 | -0.484 | -0.536 | -0.491 | -0.533 | -0.524 |
| 0.00 | -0.580 | -0.475 | -0.534 | -0.488 | -0.528 | -0.521 |
| 0.142 (landing path match) | -0.576 | -0.491 | -0.540 | -0.495 | -0.535 | -0.527 |

The value shifts only modestly with remaining time and remains nonzero at fraction 0. A correct finite-horizon value at the already-ended terminal state would be zero. This is consistent with the critic having learned the continuing-timeout target used in training, rather than a true finite-horizon terminal value.

### Values along the reference landing trajectory

| Reference state | Seed 7 | Seed 8 | Seed 9 | Seed 10 | Seed 11 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Before step 1: z=9.00 m, vz=0 | -0.564 | -0.552 | -0.591 | -0.534 | -0.551 | -0.558 |
| Before step 101: z=6.71 m, vz=-1.47 m/s | -0.573 | -0.501 | -0.580 | -0.512 | -0.544 | -0.542 |
| Before step 201: z=3.72 m, vz=-1.50 m/s | -0.604 | -0.428 | -0.564 | -0.486 | -0.524 | -0.521 |
| Before step 301: z=1.01 m, vz=-0.91 m/s | -0.772 | -0.324 | -0.532 | -0.445 | -0.485 | -0.512 |
| Before step 401: z=0.103 m, vz=-0.188 m/s | -1.159 | -0.215 | -0.458 | -0.379 | -0.437 | -0.529 |
| Before step 430: z≈0.009 m, approaching touchdown | -1.308 | -0.184 | -0.442 | -0.364 | -0.424 | -0.545 |
| After successful touchdown, terminal observation | -1.314 | -0.183 | -0.442 | -0.363 | -0.423 | -0.545 |

At the matched remaining-time fraction .142, the near-touchdown state has lower value than hover for seed 7 (-0.732 difference), but higher value for seeds 8–11 (+0.307, +0.098, +0.131, +0.111). The five-model mean favors hover by just 0.018. Thus the critic evidence does not support a consistent “hover is valued over landing” explanation. It does show substantial seed-to-seed disagreement on states the PPO policies generally did not visit.

For the 50 actual evaluation time-limit terminal observations per checkpoint, predicted value means and ranges were:

| Checkpoint seed | Mean | Min | Max |
|---:|---:|---:|---:|
| 7 | -0.578 | -0.594 | -0.570 |
| 8 | -0.477 | -0.512 | -0.438 |
| 9 | -0.539 | -0.563 | -0.504 |
| 10 | -0.490 | -0.515 | -0.461 |
| 11 | -0.529 | -0.539 | -0.516 |

The reference controller’s actual discounted return-to-go before its final successful step was about +10.000 at gamma=.99. The critics’ values at that offline state average -0.545. This is not a direct contradiction: a value function predicts return under its learned policy, while the reference-controller trajectory uses a different policy and is out of distribution. It is evidence of weak critic generalization to successful descent states, not proof that those states have negative return under the reference controller.

## 4. SB3 truncation behavior

The installed versions are **Stable-Baselines3 2.9.2** and **Gymnasium 1.4.0**. Source was inspected in the installed environment:

1. `DummyVecEnv.step_wait` combines `terminated or truncated` into `done`, stores `TimeLimit.truncated = truncated and not terminated`, and saves the final observation as `terminal_observation` before automatically resetting the environment.
2. `OnPolicyAlgorithm.collect_rollouts` checks the time-limit metadata. For a truncated episode, it evaluates the critic on `terminal_observation` and adds `gamma * V(terminal_observation)` to the final transition reward.
3. `RolloutBuffer.compute_returns_and_advantage` computes GAE and masks continuation at `done`; the trace does not flow from the ended episode into the auto-reset episode. The timeout value is already included as a one-step bootstrap on the last reward.

Relevant installed source locations are `stable_baselines3/common/vec_env/dummy_vec_env.py` (`step_wait`, around line 56), `stable_baselines3/common/on_policy_algorithm.py` (`collect_rollouts`, around line 162), and `stable_baselines3/common/buffers.py` (`RolloutBuffer.compute_returns_and_advantage`, around line 403). The environment’s own horizon check is in `src/vertex/environment/landing_env.py` in `LandingEnv.step`.

Here, reaching 500 steps is part of the task definition: observation index 7 is remaining-time fraction and is zero at the final observation. The episode then ends. For this finite-horizon task, the continuation value after the horizon should be zero. Returning this as `truncated=True` instead invokes SB3’s continuing-task timeout bootstrap, using the critic’s nonzero estimate at remaining-time zero. The resulting bootstrapped target includes roughly -0.47 to -0.57 from the critic (multiplied by gamma), instead of zero.

This mismatch is confirmed from source and observed critic outputs. Its effect on policy learning is not isolated by this audit. Since the added value is negative, it makes the timeout transition’s target more negative; it does not directly explain why hovering is preferred. The interaction with the reward, GAE, and learned policy remains a hypothesis.

## 5. Remaining-time observation implications

The remaining-time input gives the policy and critic enough information in principle to represent a finite-horizon objective. It also means values should depend on time remaining. In the probes, the critic values changed by only about 0.04–0.09 from remaining fraction 1.0 to 0.0, and did not reach zero at the horizon. This may reflect limited training coverage, approximation error, and the timeout bootstrap target. It should not be interpreted as evidence that the policy ignores time: this probe evaluated the critic, not the policy action mapping.

Because the environment returns the last observation before reset, SB3 does receive the zero-time terminal observation for bootstrapping. The issue is the meaning assigned to that observation by truncation semantics, not a missing observation.

## 6. Corrected reward projections

The calculations use the actual environment reward implementation, the existing successful reference-controller episode starting from z=9 m at rest, and a scripted upright hover at the same initial state for 500 steps. Hover action is fixed normalized body-Z force `m*g/20 = 0.4905`, with zero lateral force and moment. Reference landing succeeds in 430 steps. These are mathematical-simulation comparisons, not flight-performance claims.

### Finite-horizon episode returns

| Behavior | Duration / ending | Raw undiscounted return (gamma=1 finite episode) | Discounted return gamma=.99 | Discounted return gamma=.999 |
|---|---|---:|---:|---:|
| Reference landing | 430 steps, success (`terminated`) | +8.7533 | -0.3159 | +5.4183 |
| Constant hover | 500 steps, time limit (`truncated`) | -2.2500 | -0.4470 | -1.7713 |
| **Landing minus hover** | different finite durations | **+11.0033** | **+0.1312** | **+7.1896** |

At gamma=.99 the successful landing has a positive but narrow discounted advantage over hover. Gamma=.99 discounts the terminal success bonus at step 430 by `.99^429 ≈ 0.0133`; at gamma=.999 it is weighted by `.999^429 ≈ 0.651`. This explains why the discount horizon is a plausible factor, but the finite-return comparison alone cannot show what PPO will learn.

### Discounted trajectory returns and critic-bootstrap estimates

The successful reference episode’s actual gamma=.99 return-to-go is approximately -0.316 at its start, rises during descent, and is +10.000 immediately before the final success transition. These are returns under the scripted reference actions, not critic estimates. Hover’s gamma=.99 return over its full 500-step episode is -0.447.

For a time-limit transition, SB3 uses `last_reward + gamma * V(terminal_observation)`. With final-checkpoint time-limit values in the table above and gamma=.99, the bootstrap term itself is approximately -0.47 to -0.57. It is an estimated continuation term used by PPO, not a measured reward or finite-horizon return. The mathematically correct continuation after a true finite horizon would be zero.

### Infinite-horizon projection (illustrative only)

At exactly upright, level hover from z=9 m, the per-step shaping reward is constant at -0.0045 under the current reward. If one artificially extends that same hover forever, the formal infinite sum is `r/(1-gamma)`: -0.45 at gamma=.99 and -4.50 at gamma=.999. At gamma=1.0, the infinite sum diverges to negative infinity; `r/(1-gamma)` is undefined and cannot be used. These infinite-horizon values are not the environment’s actual task returns, which end after 500 steps. A successful landing ends its episode, so it has no infinite hover continuation in this finite-horizon task.

The gamma=1 finite episode return (+8.7533 for landing, -2.2500 for hover) must not be conflated with an infinite-horizon gamma=1 sum. This corrects the prior external projection’s gamma=1 inconsistency.

## 7. Evidence and hypotheses

### Confirmed

- Training logs contain 5 successful landings among 11,318 completed episodes; all five are from seed 7. The other four runs have none.
- Most episodes are time-limit truncations (9,570), consistent with hover becoming a common training outcome.
- The actual reward implementation gives the tested reference landing a greater finite-episode return than the tested hover at gamma=.99, but by only +0.131 discounted-return units. The gap is +7.190 at gamma=.999.
- SB3 bootstraps truncations from the terminal observation; this environment marks its intrinsic finite horizon as truncated and supplies a zero-remaining-time observation. The critic estimate there is nonzero and negative.
- Final critics disagree on the relative values of near-touchdown descent and hover; four of five favor descent slightly or materially, one favors hover strongly.

### Not established

- The sparse successful training experience plausibly limits learning, but the logs do not prove it is the sole cause.
- Gamma=.99’s delayed success credit plausibly weakens the landing signal relative to long hover episodes; EXP-003 did not isolate gamma.
- Timeout bootstrapping is a finite-horizon target mismatch, but this audit does not show it causes hover convergence. Its negative contribution may make timeouts look worse, not better.
- Critic values on a reference-controller path do not measure the return of following that path and are likely out of distribution for the trained policies.
- High explained variance, where reported, would not establish correct value calibration on rare successful-descent states.

## 8. Recommended next experiment

A controlled **gamma=.999 multi-seed experiment is justified**, because the same finite reference landing beats hover by only +0.131 at gamma=.99 but by +7.190 at gamma=.999, and EXP-003 produced only five training successes across five million-step runs. This would test whether longer credit assignment changes training-time touchdown frequency and policy descent behavior. It would not establish that gamma is the only cause or that the task is physically controllable.

Keep all other settings and seeds matched to the gamma=.99 runs, preserve prior artifacts, and predefine comparisons: training touchdown counts and time-to-first success, fixed-seed deterministic success rate, first descent transition, hover/time-limit frequency, and terminal critic/bootstrap values. Explicitly retain the known time-limit bootstrap mismatch in the interpretation. This report does not implement or launch that experiment.

## 9. Limitations and artifacts

- Critic probes are predictions at selected observations from final checkpoints, not a calibrated value study or policy rollout. The reference trajectory is generated by a full-state simulation-only controller.
- Training event totals have rollout-summary resolution; individual terminal steps within a rollout are not present.
- Return comparisons cover one reference landing and one exact upright hover state; they do not enumerate all initial states or stochastic policy trajectories.
- Source inspection applies to the installed SB3 2.9.2 / Gymnasium 1.4.0 environment.
- The full machine-readable probe and event data are preserved in [`exp-004-critic-and-events.json`](../../runs/exp-003-learning-curve/exp-004-critic-and-events.json). Source run summaries and checkpoints remain under `runs/exp-003-learning-curve/`.
- PROJECT VERTEX remains a simplified educational research simulation. Neither successful simulated touchdowns nor this analysis establish physical controllability, safety, or flight readiness.
