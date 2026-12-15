"""Batch evaluation of trained policies on fixed e_t scenarios.

Every scenario is run with --num_envs parallel envs in one batched rollout
(10 s, fixed forward command --vx, no re-sampling, no curriculum).
Scenario groups: in_dist, ood (outside the training range), change (abrupt
e_t change at --change_at s) and push (lateral push on the trunk at
--change_at s, for --push_duration s; pushes are test-time disturbances and
are never part of e_t). --split val selects a separate validation set
(different parameter values) for tuning thresholds such as the uncertainty
gate; report results on --split test.

Metrics per scenario:
  fall_rate       fraction of envs that fell before the end
  vx_err          mean |vx - vx_cmd| [m/s] over alive steps, 2 s .. event
                  (2 s .. end if there is no event)
  vx_mean         mean forward velocity [m/s] in the same window
  vx_err_post     mean |vx - vx_cmd| in event .. event + 2 s
  recovery_s      mean time [s] until vx stays >= 80% of its pre-event mean
                  (2 s .. event) for 1 s, over envs that recovered
  recovered_frac  fraction of envs that recovered (fallen envs did not)
  return          mean undiscounted, unclipped return over the rollout

  uv run python scripts/evaluate.py --runs runs/<ppo_run>,runs/<rma_run>/base,runs/<rma_run>
Results are printed and saved to <first run>/eval_<split>_<timestamp>.csv
"""

import csv
import datetime
import json
import os
from pathlib import Path
import warnings

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from absl import app, flags  # pylint: disable=g-import-not-at-top
import jax
import jax.numpy as jp
from mujoco_playground._src import wrapper_torch
import numpy as np
from tensordict import TensorDict
import torch

from rma_go1.inference import load_policy
from rma_go1.envs import Go1RMA, default_config

_SCENARIO = flags.DEFINE_string("scenario", None, "Run only the named scenario (default: all).")
_SPLIT = flags.DEFINE_enum("split", "test", ["test", "val"], "Scenario set.")
_RUNS = flags.DEFINE_string("runs", None, "Comma-separated run dirs.", required=True)
_NUM_ENVS = flags.DEFINE_integer("num_envs", 128, "Envs per scenario.")
_SECONDS = flags.DEFINE_float("seconds", 10.0, "Rollout length [s].")
_CHANGE_AT = flags.DEFINE_float("change_at", 5.0, "Time of abrupt changes / pushes [s].")
_PUSH_DURATION = flags.DEFINE_float("push_duration", 0.2, "Push duration [s].")
# 1.0 m/s: inside the training command range (|vx| <= 1.5). At the 1.5 m/s
# edge some RMA Stage 1 seeds (3, 5) do not reach the commanded speed.
_VX = flags.DEFINE_float("vx", 1.0, "Forward velocity command [m/s].")
_SEED = flags.DEFINE_integer("seed", 0, "Evaluation seed.")

NOMINAL = (0.6, 0.0, 1.0)
EASY = (0.8, 0.0, 1.0)
HARD = (0.3, 4.5, 0.75)

# (name, group, params before event, params after change or None,
#  lateral push force [N] or None). Params = (friction, payload kg, strength).
TEST_SCENARIOS = []
for f in (0.3, 0.6, 1.0):
  for m in (0.0, 2.5, 4.5):
    for s in (0.75, 0.9, 1.05):
      TEST_SCENARIOS.append((f"id_f{f}_m{m}_s{s}", "in_dist", (f, m, s), None, None))
TEST_SCENARIOS += [
    ("ood_friction_0.15", "ood", (0.15, 0.0, 1.0), None, None),
    ("ood_payload_6.5", "ood", (0.6, 6.5, 1.0), None, None),
    ("ood_strength_0.6", "ood", (0.6, 0.0, 0.6), None, None),
    ("ood_all", "ood", (0.15, 6.0, 0.65), None, None),
    ("chg_friction_drop", "change", EASY, (0.25, 0.0, 1.0), None),
    ("chg_payload_add", "change", EASY, (0.8, 4.5, 1.0), None),
    ("chg_motor_weak", "change", EASY, (0.8, 0.0, 0.7), None),
    ("chg_all_hard", "change", EASY, (0.25, 4.5, 0.7), None),
    # 0.2 s lateral pushes. Calibrated at 1.0 m/s on RMA seeds 1 and 3:
    # 125 N -> 0% / 81% falls, 150 N -> 75% / 100%, >= 175 N -> all fall.
    ("push_100N", "push", EASY, None, 100.0),
    ("push_125N", "push", EASY, None, 125.0),
    ("push_150N", "push", EASY, None, 150.0),
    ("push_125N_hard", "push", HARD, None, 125.0),
]

# Validation set: values that do not appear in the test set.
VAL_SCENARIOS = []
for f in (0.45, 0.8):
  for m in (1.25, 3.5):
    for s in (0.8, 1.0):
      VAL_SCENARIOS.append((f"val_f{f}_m{m}_s{s}", "in_dist", (f, m, s), None, None))
VAL_SCENARIOS += [
    ("val_ood_friction_0.2", "ood", (0.2, 0.0, 1.0), None, None),
    ("val_ood_payload_5.75", "ood", (0.6, 5.75, 1.0), None, None),
    ("val_ood_strength_0.65", "ood", (0.6, 0.0, 0.65), None, None),
    ("val_chg_friction_drop", "change", (1.0, 0.0, 1.0), (0.3, 0.0, 1.0), None),
    ("val_chg_mixed", "change", (1.0, 1.0, 1.05), (0.35, 4.0, 0.75), None),
    ("val_push_110N", "push", (1.0, 1.0, 1.0), None, 110.0),
    ("val_push_140N", "push", (1.0, 1.0, 1.0), None, 140.0),
]

TORSO_BODY_ID = 1


def _rollout(env, policy, params_a, params_b, has_change, push_force, seed):
  """Batched rollout; returns per-step vx, return and alive arrays [T, N]."""
  n = params_a.shape[0]
  reset = jax.jit(jax.vmap(env.reset))
  step = jax.jit(jax.vmap(env.step))
  set_params = jax.jit(jax.vmap(env.set_env_params))
  set_cmd = jax.jit(jax.vmap(env.set_command))

  @jax.jit
  @jax.vmap
  def set_push(state, force):
    # Lateral (body y-axis, projected on the ground plane) force on the trunk.
    lateral = state.data.xmat[TORSO_BODY_ID][:, 1].at[2].set(0.0)
    lateral = lateral / (jp.linalg.norm(lateral) + 1e-6)
    xfrc = jp.zeros_like(state.data.xfrc_applied)
    xfrc = xfrc.at[TORSO_BODY_ID, :3].set(force * lateral)
    return state.replace(data=state.data.replace(xfrc_applied=xfrc))

  state = reset(jax.random.split(jax.random.PRNGKey(seed), n))
  state = set_params(state, params_a)
  state = set_cmd(state, jp.tile(jp.array([_VX.value, 0.0, 0.0]), (n, 1)))

  n_steps = int(_SECONDS.value / env.dt)
  change_step = int(_CHANGE_AT.value / env.dt)
  push_end = change_step + max(1, int(round(_PUSH_DURATION.value / env.dt)))
  params_after = jp.where(has_change[:, None], params_b, params_a)
  alive = np.ones(n, dtype=bool)
  vx, rew, alive_hist = [], [], []
  for t in range(n_steps):
    if t == change_step:
      state = set_params(state, params_after)
      state = set_push(state, push_force)
    elif t == push_end:
      state = set_push(state, jp.zeros_like(push_force))
    obs = TensorDict(
        {k: wrapper_torch._jax_to_torch(v) for k, v in state.obs.items()},  # pylint: disable=protected-access
        batch_size=[n],
    )
    with torch.no_grad():
      action = torch.clip(policy(obs), -1.0, 1.0)
    state = step(state, wrapper_torch._torch_to_jax(action))  # pylint: disable=protected-access
    if hasattr(policy, "reset"):
      policy.reset(wrapper_torch._jax_to_torch(state.done).bool())
    alive_before = alive.copy()
    alive &= ~np.array(state.done, dtype=bool)
    vx.append(np.array(state.info["base_linvel"][:, 0]))
    rew.append(np.array(state.info["reward_unclipped"]) * alive_before)
    alive_hist.append(alive.copy())
  return np.array(vx), np.array(rew), np.array(alive_hist), change_step


def _recovery(vx, alive, event, dt, frac=0.8, hold_s=1.0):
  """Per-env recovery time [s] after `event`; nan if not recovered."""
  t2 = int(2.0 / dt)
  hold = int(round(hold_s / dt))
  pre = vx[t2:event].mean(axis=0)
  ok = vx >= frac * pre[None, :]
  out = np.full(vx.shape[1], np.nan)
  for j in range(vx.shape[1]):
    if not alive[-1, j]:
      continue
    for t in range(event, vx.shape[0] - hold + 1):
      if ok[t:t + hold, j].all():
        out[j] = (t - event) * dt
        break
  return out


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

  pool = TEST_SCENARIOS if _SPLIT.value == "test" else VAL_SCENARIOS
  scenarios = [s for s in pool if _SCENARIO.value in (None, s[0])]
  if not scenarios:
    raise ValueError(f"Unknown scenario: {_SCENARIO.value}")
  k = _NUM_ENVS.value
  params_a = jp.array(np.repeat([s[2] for s in scenarios], k, axis=0), dtype=jp.float32)
  params_b = jp.array(
      np.repeat([s[3] if s[3] else s[2] for s in scenarios], k, axis=0),
      dtype=jp.float32,
  )
  has_change = jp.array(np.repeat([s[3] is not None for s in scenarios], k))
  push_force = jp.array(np.repeat([s[4] or 0.0 for s in scenarios], k), dtype=jp.float32)

  rows = []
  for run_dir in [r.strip() for r in _RUNS.value.split(",") if r.strip()]:
    run_dir = os.path.abspath(run_dir)
    with open(os.path.join(run_dir, "run_config.json"), encoding="utf-8") as f:
      saved = json.load(f)
    cfg = default_config()
    cfg.update(saved.get("env_config", {}))
    overrides = dict(saved.get("env_overrides") or {})
    overrides.update({
        "dyn_config.resample_prob": 0.0,
        "dyn_config.resample_on_fall": False,
        "dyn_config.curriculum": False,
    })
    env = Go1RMA(config=cfg, config_overrides=overrides)
    policy, run_cfg, ckpt = load_policy(run_dir, env, device, device_rank)
    path = Path(run_dir)
    # Last path components keep labels unique for nested layouts such as
    # checkpoints/rma/seed-1/stage2/base.
    run_label = "/".join(path.parts[-3:] if path.name == "base" else path.parts[-2:])
    print(f"\n== {run_label} ({run_cfg['method']}), {os.path.basename(ckpt)}")
    vx, rew, alive, change_step = _rollout(
        env, policy, params_a, params_b, has_change, push_force, _SEED.value)
    t2 = int(2.0 / env.dt)
    for i, (name, group, pa, pb, push) in enumerate(scenarios):
      sl = slice(i * k, (i + 1) * k)
      v, a = vx[:, sl], alive[:, sl]
      event = pb is not None or push is not None
      row = {
          "run": run_label, "method": run_cfg["method"],
          "seed": run_cfg["seed"], "split": _SPLIT.value, "vx_cmd": _VX.value,
          "scenario": name, "group": group,
          "params": "/".join(map(str, pa)),
          "params_after": "/".join(map(str, pb)) if pb else "",
          "push_N": push or 0.0,
          "fall_rate": float(1.0 - a[-1].mean()),
      }
      if not event:
        row["vx_err"], row["vx_mean"] = _window_stats(v, a, t2, len(v))
        row["vx_err_post"] = row["recovery_s"] = row["recovered_frac"] = float("nan")
      else:
        row["vx_err"], row["vx_mean"] = _window_stats(v, a, t2, change_step)
        row["vx_err_post"], _ = _window_stats(v, a, change_step, change_step + t2)
        rec = _recovery(v, a, change_step, env.dt)
        row["recovered_frac"] = float(np.isfinite(rec).mean())
        row["recovery_s"] = float(np.nanmean(rec)) if np.isfinite(rec).any() else float("nan")
      row["return"] = float(rew[:, sl].sum(axis=0).mean())
      rows.append(row)

  # Summary table: one column block per run.
  runs = list(dict.fromkeys(r["run"] for r in rows))
  methods = {r["run"]: r["method"] for r in rows}
  hdr = "fall  vx_err   post    rec"
  print("\n" + " " * 26 + "".join(f"{methods[r]:>31s}" for r in runs))
  print(f"{'scenario':26s}" + "".join(f"{hdr:>31s}" for _ in runs))
  fmt = lambda x: (f"{x['fall_rate']:>7.2f}{x['vx_err']:>8.3f}"
                   f"{x['vx_err_post']:>8.3f}{x['recovery_s']:>8.2f}")
  for name, *_ in scenarios:
    line = f"{name:26s}"
    for r in runs:
      line += fmt(next(row for row in rows if row["run"] == r and row["scenario"] == name))
    print(line)
  for group in dict.fromkeys(s[1] for s in scenarios):
    line = f"{'MEAN ' + group:26s}"
    for r in runs:
      g = [x for x in rows if x["run"] == r and x["group"] == group]
      line += fmt({key: np.nanmean([x[key] for x in g])
                   for key in ("fall_rate", "vx_err", "vx_err_post", "recovery_s")})
    print(line)

  stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
  out = os.path.join(os.path.abspath(_RUNS.value.split(",")[0].strip()), f"eval_{_SPLIT.value}_{stamp}.csv")
  with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
  print(f"\nSaved {out}")


if __name__ == "__main__":
  app.run(main)
