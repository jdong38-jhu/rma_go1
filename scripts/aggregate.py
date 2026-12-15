"""Aggregate evaluate.py CSVs over seeds: mean and 95% confidence interval.

For every (method, seed) the scenario metrics are first averaged within each
scenario group (or kept per scenario with --by scenario); the per-seed values
are then summarised across seeds as mean ± t_{0.975, n-1} * sd / sqrt(n).

  uv run python scripts/aggregate.py --csv "runs/**/eval_test_*.csv"
  uv run python scripts/aggregate.py --csv "a.csv,b.csv" --by scenario --out results/test.md

If a (method, seed) was evaluated more than once, only its newest CSV is used.
"""

import csv
import glob
import math
import os
import warnings

from absl import app, flags
import numpy as np
from scipy import stats

_CSV = flags.DEFINE_string("csv", None, "Comma-separated files or glob patterns.", required=True)
_BY = flags.DEFINE_enum("by", "group", ["group", "scenario"], "Aggregation level.")
_SPLIT = flags.DEFINE_string("split", "test", "Only rows from this split ('' = all).")
_OUT = flags.DEFINE_string("out", None, "Write the markdown table here (+ .csv next to it).")

METRICS = ["fall_rate", "vx_err", "vx_err_post", "recovery_s", "recovered_frac", "return"]
LABELS = {
    "ppo": "PPO",
    "rma_stage1": "Oracle (true z)",
    "rma": "RMA",
    "oracle": "Oracle (direct e_t)",
}
ORDER = ["PPO", "RMA", "Oracle (true z)", "Oracle (direct e_t)"]
GROUP_ORDER = ["in_dist", "ood", "change", "push"]


def _read_rows():
  files = []
  for pattern in [p.strip() for p in _CSV.value.split(",") if p.strip()]:
    files += sorted(glob.glob(pattern, recursive=True)) or [pattern]
  # One result per (method, seed, split, vx_cmd): keep the newest file.
  # File names end in a timestamp, so they sort chronologically.
  newest = {}
  ident = lambda r: (r["method"], r["seed"], r.get("split", "test"), r.get("vx_cmd", ""))
  for path in sorted(set(files)):
    with open(path, newline="", encoding="utf-8") as f:
      rows = list(csv.DictReader(f))
    for key in dict.fromkeys(ident(r) for r in rows):
      if key not in newest or os.path.basename(path) >= os.path.basename(newest[key][0]):
        newest[key] = (path, [x for x in rows if ident(x) == key])
  out = []
  for _, rows in newest.values():
    out += rows
  if _SPLIT.value:
    out = [r for r in out if r.get("split", "test") == _SPLIT.value]
  return out, len(set(files))


def _num(x):
  try:
    return float(x)
  except (TypeError, ValueError):
    return float("nan")


def _ci(values):
  v = np.array([x for x in values if math.isfinite(x)])
  if len(v) == 0:
    return float("nan"), float("nan"), 0
  if len(v) == 1:
    return float(v[0]), float("nan"), 1
  half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
  return float(v.mean()), float(half), len(v)


def main(argv):
  del argv
  warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean of empty
  rows, n_files = _read_rows()
  if not rows:
    raise SystemExit("No rows found.")
  for r in rows:
    r["label"] = LABELS.get(r["method"], r["method"])
  vx_cmds = sorted({r.get("vx_cmd", "") for r in rows})
  key_col = "group" if _BY.value == "group" else "scenario"

  # per (label, seed, key) -> mean over scenarios in that key
  per_seed = {}
  for r in rows:
    k = (r["label"], r["seed"], r[key_col])
    per_seed.setdefault(k, []).append(r)
  seed_means = {
      k: {m: np.nanmean([_num(x[m]) for x in v]) for m in METRICS}
      for k, v in per_seed.items()
  }

  labels = sorted({k[0] for k in seed_means}, key=lambda s: (ORDER.index(s) if s in ORDER else 99, s))
  keys = list(dict.fromkeys(r[key_col] for r in rows))
  if _BY.value == "group":
    keys = sorted(keys, key=lambda g: GROUP_ORDER.index(g) if g in GROUP_ORDER else 99)

  table, md = [], []
  md.append(f"Split: {_SPLIT.value or 'all'} | vx_cmd: {', '.join(vx_cmds)} | "
            f"files: {n_files} | values: mean ± 95% CI over seeds (n)\n")
  for key in keys:
    md.append(f"\n### {key}\n")
    md.append("| method | n | " + " | ".join(METRICS) + " |")
    md.append("|---|---|" + "---|" * len(METRICS))
    for label in labels:
      seeds = [k for k in seed_means if k[0] == label and k[2] == key]
      if not seeds:
        continue
      cells, rec = [], {"key": key, "method": label}
      n_max = 0
      for m in METRICS:
        mean, half, n = _ci([seed_means[k][m] for k in seeds])
        n_max = max(n_max, n)
        rec[m], rec[m + "_ci95"] = mean, half
        digits = 2 if m in ("fall_rate", "recovered_frac", "recovery_s") else (1 if m == "return" else 3)
        cells.append("–" if not math.isfinite(mean) else
                     f"{mean:.{digits}f}" + ("" if not math.isfinite(half) else f" ± {half:.{digits}f}"))
      rec["n_seeds"] = n_max
      table.append(rec)
      md.append(f"| {label} | {n_max} | " + " | ".join(cells) + " |")
  text = "\n".join(md)
  print(text)

  if _OUT.value:
    os.makedirs(os.path.dirname(os.path.abspath(_OUT.value)), exist_ok=True)
    with open(_OUT.value, "w", encoding="utf-8") as f:
      f.write(text + "\n")
    csv_path = os.path.splitext(_OUT.value)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
      w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
      w.writeheader()
      w.writerows(table)
    print(f"\nSaved {_OUT.value} and {csv_path}")


if __name__ == "__main__":
  app.run(main)
