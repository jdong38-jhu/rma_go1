# Evaluation and research extension code

These are the evaluation and reporting sources used in the December 2026 experiments, extracted from the original run bundles. The checkpoint input and report paths have been adapted for direct repository use. The evaluation algorithms and training settings are preserved.

| Source | Experiment |
|---|---|
| step19/evaluate.py | PPO, RMA and privileged-latent Oracle, including recovery metrics |
| step21/evaluate.py | Fixed reference latent control |
| step22/evaluate.py | Oracle gate with true latent prediction error |
| train_ensemble.py | Train five independent adaptation predictors for the same frozen actor |
| step24/evaluate.py | Ensemble mean versus uncertainty-gated mean, and prediction-error diagnostics |
| step19, step21 and step22 report.py | Aggregate results and compute paired training-seed intervals |

## Environment and data

Use the project's Python environment from the repository root. Evaluators were based on main commit 92b2767. The RMA checkpoints were obtained from [435911b](https://github.com/jdong38-jhu/rma_go1/tree/435911b4f059bbf98d2222cf9327622b02670d28/checkpoints/rma). Put the original checkpoint folders in these locations:

- checkpoints/rma/seed-1 through seed-5, each containing stage1/ and stage2/ (including stage2/base/).
- runs/*ppo-s1-gated through runs/*ppo-s5-gated, each with model_1999.pt and run_config.json.
- For step24, use Go1_ensemble_seed1.zip from the completed training run. Exact trained ensemble checkpoints are needed to reproduce the reported single-base-policy results.

The checkpoints and raw trajectory logs are stored separately from this source directory. Request the original run archives from the evaluation author if needed.

## Run the evaluations

From the repository root, after activating the project virtual environment:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python reports/go1-evaluation/code/step19/evaluate.py --out results/step19
python reports/go1-evaluation/code/step21/evaluate.py --out results/step21
python reports/go1-evaluation/code/step22/evaluate.py --out results/step22
```

Each command writes a unique extended_* output directory with summary and episode CSVs, traces and a configuration manifest. The default settings match the experiment: 32 trials, 35 settings, 10 seconds, 1 m/s, evaluation seed 0, with changes at 5 seconds.

## Train or evaluate the ensemble

Use existing trained ensemble weights if available. To train the five members from the same original seed-1 base checkpoint, run:

```bash
python reports/go1-evaluation/code/train_ensemble.py
```

This uses CUDA, 256 parallel environments, 1,000 iterations, 20 steps per iteration, minibatch size 256 and training seeds 23011 through 23015. Completed members are skipped on restart. The output archive is results/step23_seed1_n256/Go1_ensemble_seed1.zip.

Evaluate the five-member ensemble with both gate settings:

```bash
repo="$PWD"
mkdir -p results/step24_work
python -m zipfile -e results/step23_seed1_n256/Go1_ensemble_seed1.zip results/step24_work
cd results/step24_work
python "$repo/reports/go1-evaluation/code/step24/evaluate.py" --out .
cd "$repo"
```

The evaluator selects the best nonzero gate on six separate validation scenarios with four trials each and validation seed 2201. It retains the best candidate including gate-off in the manifest. Both test policies use the same five predictor checkpoints. Simulator truth is logged for diagnostics, while the gate is computed from ensemble disagreement. This is a single frozen base policy experiment.

## Generate tables from existing results

For the step19 report, pass the path of the completed extended_* directory to step19/report.py. To generate the step21 report, copy the step19 summary.csv and episodes.csv into the step21 output directory as baseline_summary.csv and baseline_episodes.csv. Pass that directory to step21/report.py.

For the step22 report, concatenate the step19 and step21 summary tables, keeping one header, into baseline_summary.csv in the step22 output directory. Similarly concatenate their episode tables into baseline_episodes.csv. Pass the step22 output directory to step22/report.py. Alternatively, the original step21 and step22 result archives already contain the baseline tables. Keep the raw traces in each original output directory. The report scripts write aggregate CSVs and comparison.png alongside input data.

See the parent report for the final results, definitions and limitations.

## Final statistical analysis

`step20/analyze.py` is the original baseline trace-verification and plotting script. Copy it into a writable analysis directory and run it with the path to Go1_comparison.zip. It writes outputs beside the script. The analysis scripts require pandas in addition to the simulation environment.

`analyze_ensemble.py` reproduces the final single-base-policy bootstrap and correlation analysis from the original Step 24 result archive. It accepts the archive path and an output directory. Example:

```bash
python reports/go1-evaluation/code/analyze_ensemble.py /path/to/Go1_step24_results.zip results/final_analysis
```

This analysis resamples paired trials within each fixed scenario (3,000 draws, seed 25). It produces a return-difference table, scenario-level Spearman correlations and the final figure, with no additional simulation.
