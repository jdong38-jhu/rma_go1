"""Reproduce the final gate comparison and uncertainty diagnostics from saved traces."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
with ZipFile(args.archive) as archive:
    episodes = pd.read_csv(archive.open("episodes.csv"))
    manifest = json.loads(archive.read("manifest.json"))
    diagnostics = []
    for run in manifest["runs"]:
        records = episodes[episodes.method == run["method"]].sort_values("column")
        with np.load(io.BytesIO(archive.read(run["trace"]))) as trace:
            np.testing.assert_allclose(np.nansum(trace["reward"], axis=0, dtype=float),
                                       records.episode_return, atol=1e-6)
            np.testing.assert_array_equal(~trace["alive"][-1], records.fell)
            for scenario, sub in records.groupby("scenario"):
                columns = sub.column.to_numpy()
                valid = trace["valid"][:, columns]
                spread = trace["disagreement"][:, columns][valid]
                error = trace["latent_error"][:, columns][valid]
                diagnostics.append({
                    "method": run["method"], "group": sub.group.iloc[0],
                    "scenario": scenario, "rho": spearmanr(spread, error).statistic,
                    "mean_gate": trace["gate"][:, columns][valid].mean(),
                })

diagnostics = pd.DataFrame(diagnostics)
diagnostics.to_csv(args.out / "uncertainty_by_scenario.csv", index=False)
off, on = "ensemble_mean", "uncertainty_gate"
paired = episodes.pivot(index=["group", "scenario", "trial"],
                        columns="method", values="episode_return")
assert paired.shape == (1120, 2) and not paired.isna().any().any()
rng = np.random.default_rng(25)
groups = ["in_dist", "ood", "change"]
results = []
for group in groups:
    values = paired.loc[group]
    diff = (values[on] - values[off]).unstack().to_numpy()
    indices = rng.integers(32, size=(3000, len(diff), 32))
    bootstrap = np.take_along_axis(diff[None, :, :], indices, axis=2).mean((1, 2))
    lo, hi = np.quantile(bootstrap, [.025, .975])
    sub = episodes[episodes.group == group]
    results.append(dict(group=group, mean_off=values[off].mean(), mean_on=values[on].mean(),
                        delta=diff.mean(), lo=lo, hi=hi,
                        falls_off=sub[sub.method == off].fell.sum(),
                        falls_on=sub[sub.method == on].fell.sum(), n=len(values)))
results = pd.DataFrame(results)
results.to_csv(args.out / "gate_comparison.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained")
colors = ["#007C74", "#AB5127", "#466FA2"]
names = ["In distribution", "Out of distribution", "Abrupt changes"]
for i, row in results.iterrows():
    axes[0].errorbar(row.delta, 2-i,
                     xerr=[[row.delta-row.lo], [row.hi-row.delta]],
                     fmt="o", color=colors[i], capsize=4)
    axes[0].text(row.delta, 2-i+.20, f"{row.delta:+.3f}", ha="center",
                 color=colors[i], fontweight="bold")
    rho = diagnostics[(diagnostics.method == off) & (diagnostics.group == row.group)].rho.to_numpy()
    axes[1].scatter(rho, 2-i+np.linspace(-.14,.14,len(rho)), s=24, color=colors[i], alpha=.68)
    axes[1].scatter(np.median(rho), 2-i, marker="D", s=66, edgecolor="white", color="#172D41")
for ax in axes:
    ax.axvline(0, ls="--", color="#888", lw=1)
    ax.set_ylim(-.5, 2.6)
    ax.set_yticks([2, 1, 0], names)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_title("Effect of enabling the gate", loc="left", fontweight="bold")
axes[0].set_xlabel("Mean paired return difference (gate on − off)")
axes[1].set_title("Does disagreement track latent error?", loc="left", fontweight="bold")
axes[1].set_xlabel("Within-scenario Spearman correlation, gate off")
fig.suptitle("Go1 uncertainty gating  |  One base policy, five predictors", fontsize=17, fontweight="bold")
fig.savefig(args.out / "Go1_final_figure.png", dpi=220)
