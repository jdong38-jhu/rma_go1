# Go1 locomotion evaluation

We evaluated trained Go1 locomotion policies in MuJoCo Playground at a target forward speed of 1 m/s. Each rollout lasted up to 10 seconds. The benchmark comprises 27 in-distribution settings, four out-of-distribution (OOD) settings and four abrupt changes applied at 5 seconds. Each policy ran 32 trials per setting with evaluation seed 0.

## Baselines and diagnostic controls

Mean episode return, averaged over scenarios within each group and across five training seeds. Higher is better.

| Method | In distribution | OOD | Abrupt change |
|---|---:|---:|---:|
| PPO | 13.921 | 9.307 | 14.081 |
| Oracle (true encoded parameters) | 13.221 | 9.193 | 13.405 |
| RMA (history-based estimate) | 13.281 | 8.978 | 13.327 |
| Fixed reference latent | 13.027 | 8.561 | 12.872 |
| Oracle gate (true prediction error) | 13.282 | 8.946 | 13.369 |

RMA had higher mean return than the same base actor with a fixed latent in all 35 scenarios after averaging over seeds and trials. PPO had the highest mean return in each scenario group. Using true latent error to control the gate produced small differences from RMA, with all three exploratory paired 95% intervals for return spanning zero.

The [baseline tables](baselines/) include fall rate, tracking error, recovery, individual seed results and paired differences. Intervals for method differences use the five training-seed pairs. The two oracle methods use simulator information in distinct ways. The Oracle actor receives the true encoded latent. The Oracle gate uses the prediction error to weight the estimated latent against the fixed reference.

## Uncertainty gating on base policy seed 1

Five adaptation networks shared one frozen actor and used training seeds 23011–23015. Each trained for 1,000 iterations with 256 environments. Both evaluation variants used these same five networks. The gate used the norm of their coordinate-wise sample standard deviations. Validation selected beta 1.0 and EMA new-observation weight 0.5. The fixed reference was the per-base encoder mean over a uniform grid in the training parameter range.

| Scenario group | Return, gate off | Return, gate on | Falls, off → on | Trials per variant |
|---|---:|---:|---:|---:|
| In distribution | 13.760 | 13.763 | 0 → 0 | 864 |
| OOD | 9.620 | 9.439 | 32 → 34 | 128 |
| Abrupt change | 13.940 | 13.877 | 0 → 1 | 128 |

![Paired return differences and within-scenario disagreement–error correlations](figures/ensemble-gating.png)

Left: paired mean return difference (gate on minus off) and 95% percentile intervals from 3,000 bootstrap draws of matched trials within each fixed scenario. These intervals describe this single base policy. Right: each dot shows a within-scenario Spearman correlation between disagreement and true latent error on ungated trajectories. Diamonds mark group medians. The OOD median was −0.019. Overall, gating did not consistently improve control.

The [ensemble tables](ensemble/) give per-scenario metrics, correlations and paired intervals. Each evaluation settings file records the scenarios, validation grid and selected parameters for the corresponding gate experiment. Return includes the falling step. Recovery requires a full second at or above 80% of the mean forward speed during the last second before the change. Recovery time is conditional on success.

## Code and checkpoint provenance

The benchmark builds on [evaluation code at 92b2767](https://github.com/jdong38-jhu/rma_go1/tree/92b2767f26b12c7513da90c6992063d9f37ad21d) and uses the [RMA checkpoints at 435911b](https://github.com/jdong38-jhu/rma_go1/tree/435911b4f059bbf98d2222cf9327622b02670d28/checkpoints/rma). The two settings files retain checkpoint identifiers and hashes where available.
