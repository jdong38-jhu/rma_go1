"""Batch evaluation of trained policies on fixed e_t scenarios.

Every scenario is run with --num_envs parallel envs in one batched rollout
(10 s, fixed forward command, no re-sampling, no curriculum). Metrics:
  fall_rate   fraction of envs that fell before the end
  vx_err      mean |vx - vx_cmd| [m/s] over alive steps in the window
  vx_mean     mean forward velocity [m/s] in the window
For scenarios with an abrupt change at --change_at seconds, the window is
split into pre (2 s .. change) and post (change .. change+2 s); otherwise the
window is 2 s .. end.

  uv run python scripts/evaluate.py --runs runs/<ppo_run>,runs/<oracle_run>
Results are printed and saved to <first run>/eval_<timestamp>.csv
"""

import csv
import datetime
import glob
import json
import os
import re
import warnings

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from absl import app, flags  # pylint: disable=g-import-not-at-top
import jax
import jax.numpy as jp
from mujoco_playground._src import wrapper_torch
import numpy as np
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
import torch

from rma_go1.config import ppo_config
from rma_go1.envs import Go1RMA, default_config
from rma_go1.wrapper import RSLRLWrapper

_RUNS = flags.DEFINE_string("runs", None, "Comma-separated run dirs.", required=True)
_NUM_ENVS = flags.DEFINE_integer("num_envs", 128, "Envs per scenario.")
_SECONDS = flags.DEFINE_float("seconds", 10.0, "Rollout length [s].")
_CHANGE_AT = flags.DEFINE_float("change_at", 5.0, "Time of abrupt changes [s].")
_VX = flags.DEFINE_float("vx", 1.0, "Forward velocity command [m/s].")
_SEED = flags.DEFINE_integer("seed", 0, "Evaluation seed.")

NOMINAL = (0.6, 0.0, 1.0)

# name, group, params before change, params after change (None = no change).
SCENARIOS = []
for f in (0.3, 0.6, 1.0):
  for m in (0.0, 2.5, 4.5):
    for s in (0.75, 0.9, 1.05):
      SCENARIOS.append((f"id_f{f}_m{m}_s{s}", "in_dist", (f, m, s), None))
SCENARIOS += [
    ("ood_friction_0.15", "ood", (0.15, 0.0, 1.0), None),
    ("ood_payload_6.5", "ood", (0.6, 6.5, 1.0), None),
    ("ood_strength_0.6", "ood", (0.6, 0.0, 0.6), None),
    ("ood_all", "ood", (0.15, 6.0, 0.65), None),
    ("chg_friction_drop", "change", (0.8, 0.0, 1.0), (0.25, 0.0, 1.0)),
    ("chg_payload_add", "change", (0.8, 0.0, 1.0), (0.8, 4.5, 1.0)),
    ("chg_motor_weak", "change", (0.8, 0.0, 1.0), (0.8, 0.0, 0.7)),
    ("chg_all_hard", "change", (0.8, 0.0, 1.0), (0.25, 4.5, 0.7)),
]


def _latest_ckpt(run_dir):
  files = glob.glob(os.path.join(run_dir, "model_*.pt"))
  return max(files, key=lambda f: int(re.findall(r"model_(\d+)\.pt", f)[0]))


def _load_policy(run_dir, env, device, device_rank):
  with open(os.path.join(run_dir, "run_config.json"), encoding="utf-8") as f:
    run_cfg = json.load(f)
  train_cfg = ppo_config()
  train_cfg.update(run_cfg["train_config"])
  dummy = RSLRLWrapper(env, 1, 0, 1000, 1, device_rank=device_rank)
  runner = OnPolicyRunner(dummy, train_cfg.to_dict(), log_dir=None, device=device)
  ckpt = _latest_ckpt(run_dir)
  runner.load(ckpt)
  return runner.get_inference_policy(device=device), run_cfg, ckpt


def _rollout(env, policy, params_a, params_b, has_change, seed):
  """Batched rollout; returns per-step vx, cmd, alive arrays [T, N]."""
  n = params_a.shape[0]
  reset = jax.jit(jax.vmap(env.reset))
  step = jax.jit(jax.vmap(env.step))
  set_params = jax.jit(jax.vmap(env.set_env_params))
  set_cmd = jax.jit(jax.vmap(env.set_command))

  state = reset(jax.random.split(jax.random.PRNGKey(seed), n))
  state = set_params(state, params_a)
  state = set_cmd(state, jp.tile(jp.array([_VX.value, 0.0, 0.0]), (n, 1)))

  n_steps = int(_SECONDS.value / env.dt)
  change_step = int(_CHANGE_AT.value / env.dt)
  params_after = jp.where(has_change[:, None], params_b, params_a)
  alive = np.ones(n, dtype=bool)
  vx, alive_hist = [], []
  for t in range(n_steps):
    if t == change_step:
      state = set_params(state, params_after)
    obs = TensorDict(
        {k: wrapper_torch._jax_to_torch(v) for k, v in state.obs.items()},  # pylint: disable=protected-access
        batch_size=[n],
    )
    with torch.no_grad():
      action = torch.clip(policy(obs), -1.0, 1.0)
    state = step(state, wrapper_torch._torch_to_jax(action))  # pylint: disable=protected-access
    alive &= ~np.array(state.done, dtype=bool)
    vx.append(np.array(state.info["base_linvel"][:, 0]))
    alive_hist.append(alive.copy())
  return np.array(vx), np.array(alive_hist), change_step


def _window_stats(vx, alive, lo, hi):
  v, a = vx[lo:hi], alive[lo:hi]
  if a.sum() == 0:
    return float("nan"), float("nan")
  return float(np.abs(v[a] - _VX.value).mean()), float(v[a].mean())


def main(argv):
  del argv
  warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean of all-fallen
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  device_rank = 0 if device.startswith("cuda") else None

  cfg = default_config()
  cfg.dyn_config.resample_prob = 0.0
  cfg.dyn_config.resample_on_fall = False
  cfg.dyn_config.curriculum = False

  k = _NUM_ENVS.value
  params_a = jp.array(np.repeat([s[2] for s in SCENARIOS], k, axis=0), dtype=jp.float32)
  params_b = jp.array(
      np.repeat([s[3] if s[3] else s[2] for s in SCENARIOS], k, axis=0),
      dtype=jp.float32,
  )
  has_change = jp.array(np.repeat([s[3] is not None for s in SCENARIOS], k))

  rows = []
  for run_dir in [r.strip() for r in _RUNS.value.split(",") if r.strip()]:
    run_dir = os.path.abspath(run_dir)
    with open(os.path.join(run_dir, "run_config.json"), encoding="utf-8") as f:
      overrides = dict(json.load(f).get("env_overrides") or {})
    overrides.update({
        "dyn_config.resample_prob": 0.0,
        "dyn_config.resample_on_fall": False,
        "dyn_config.curriculum": False,
    })
    env = Go1RMA(config=cfg, config_overrides=overrides)
    policy, run_cfg, ckpt = _load_policy(run_dir, env, device, device_rank)
    print(f"\n== {os.path.basename(run_dir)} ({run_cfg['method']}), {os.path.basename(ckpt)}")
    vx, alive, change_step = _rollout(env, policy, params_a, params_b, has_change, _SEED.value)
    t2 = int(2.0 / env.dt)
    for i, (name, group, pa, pb) in enumerate(SCENARIOS):
      sl = slice(i * k, (i + 1) * k)
      v, a = vx[:, sl], alive[:, sl]
      row = {
          "run": os.path.basename(run_dir), "method": run_cfg["method"],
          "seed": run_cfg["seed"], "scenario": name, "group": group,
          "params": "/".join(map(str, pa)), "params_after": "/".join(map(str, pb)) if pb else "",
          "fall_rate": float(1.0 - a[-1].mean()),
      }
      if pb is None:
        row["vx_err"], row["vx_mean"] = _window_stats(v, a, t2, len(v))
        row["vx_err_post"] = float("nan")
      else:
        row["vx_err"], row["vx_mean"] = _window_stats(v, a, t2, change_step)
        row["vx_err_post"], _ = _window_stats(v, a, change_step, change_step + t2)
      rows.append(row)

  # Summary table: one column per run.
  runs = list(dict.fromkeys(r["run"] for r in rows))
  methods = {r["run"]: r["method"] for r in rows}
  print("\n" + " " * 26 + "".join(f"{methods[r]:>24s}" for r in runs))
  print(f"{'scenario':26s}" + "".join(f"{'fall  vx_err  post':>24s}" for _ in runs))
  for name, *_ in SCENARIOS:
    line = f"{name:26s}"
    for r in runs:
      x = next(row for row in rows if row["run"] == r and row["scenario"] == name)
      line += f"{x['fall_rate']:>8.2f}{x['vx_err']:>8.3f}{x['vx_err_post']:>8.3f}"
    print(line)
  for group in ("in_dist", "ood", "change"):
    line = f"{'MEAN ' + group:26s}"
    for r in runs:
      g = [x for x in rows if x["run"] == r and x["group"] == group]
      post = np.nanmean([x["vx_err_post"] for x in g]) if group == "change" else float("nan")
      line += (f"{np.mean([x['fall_rate'] for x in g]):>8.2f}"
               f"{np.nanmean([x['vx_err'] for x in g]):>8.3f}{post:>8.3f}")
    print(line)

  stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
  out = os.path.join(os.path.abspath(_RUNS.value.split(",")[0].strip()), f"eval_{stamp}.csv")
  with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
  print(f"\nSaved {out}")


if __name__ == "__main__":
  app.run(main)
