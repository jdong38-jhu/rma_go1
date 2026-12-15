import csv
import functools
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

from rma_go1.adaptation import HistoryBuffer, load_adaptation_policy

class Gate:
  def __init__(self, model, ref, beta, alpha, repeats=1):
    self.members,self.ref,self.beta,self.alpha,self.repeats=model,ref,beta,alpha,repeats
    self.hist=self.prev=None
    self.logs=[]
  @torch.no_grad()
  def __call__(self, obs):
    x=obs['state']
    if self.hist is None:
      self.hist=HistoryBuffer(len(x), self.members[0].config, device=x.device, dtype=x.dtype)
    actor=self.members[0].base_policy
    history = self.hist.snapshot()
    predictions = torch.stack([member.predictor(history) for member in self.members])
    pred = predictions.mean(dim=0)
    disagreement = predictions.std(dim=0, unbiased=True).norm(dim=1)
    err=torch.linalg.vector_norm(pred-actor.encode_params(obs['env_params']),dim=1)
    raw=torch.exp(-self.beta*disagreement)
    g=raw if self.prev is None else torch.where(self.done,raw,self.alpha*raw+(1-self.alpha)*self.prev)
    self.prev=g
    self.logs.append(torch.stack([g,err,disagreement],dim=1))
    z=g[:,None]*pred+(1-g[:,None])*self.ref
    a=actor.action_from_latent(x,z).clamp(-1,1)
    self.hist.append(x,a)
    return a
  def reset(self,dones):
    self.hist.reset(dones)
    self.done=dones.clone()

# Validation is disjoint from test scenarios and uses a separate random seed.
VSTART=(.85,1.,.98)
VAL=[((.4,1.,.8),None),((.95,3.,1.),None),((.18,1.,.95),None),
     ((.7,5.5,.85),None),(VSTART,(.32,1.,.98)),(VSTART,(.32,4.,.76))]
GRID=[(0.,1.),(.1,.1),(.1,.5),(1.,.1),(1.,.5)]
def choose(env, model, z0):
  n=4*len(VAL)
  a=jp.array(np.tile(np.repeat([x for x,y in VAL],4,axis=0),(len(GRID),1)),dtype=jp.float32)
  b=jp.array(np.tile(np.repeat([y or x for x,y in VAL],4,axis=0),(len(GRID),1)),dtype=jp.float32)
  c=jp.any(a!=b,axis=1)
  beta,alpha=torch.tensor(GRID,device=z0.device).repeat_interleave(n,dim=0).T
  gate=Gate(model,z0,beta,alpha,len(GRID))
  _,alive,r,_=_rollout(env,gate,a,b,c,2201)
  mask=np.vstack([np.ones_like(alive[:1]),alive[:-1]])
  scores=np.where(mask,r,0.).sum(0,dtype=float).reshape(len(GRID),n).mean(1)
  if not np.isfinite(scores).all():raise ValueError("Validation failed")
  # Always test a nonzero diagnostic gate. Record beta=0 as a separate control.
  best=1+int(np.argmax(scores[1:]))
  print('Validation returns',scores,'Chosen nonzero (beta, EMA new weight)',GRID[best],flush=True)
  return GRID[best],scores.tolist()


import hashlib
from rma_go1.envs import Go1RMA, default_config

_SCENARIO = flags.DEFINE_string("scenario", None, "Run only the named scenario (default: all).")
_NUM_ENVS = flags.DEFINE_integer("num_envs", 32, "Envs per scenario.")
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


@functools.lru_cache(maxsize=1)
def compiled(env):
  reset = jax.jit(jax.vmap(env.reset))
  step = jax.jit(jax.vmap(env.step))
  set_params = jax.jit(jax.vmap(env.set_env_params))
  set_cmd = jax.jit(jax.vmap(env.set_command))

  return reset, step, set_params, set_cmd

def _rollout(env, policy, params_a, params_b, has_change, seed):
  """Batched rollout; returns per-step vx, cmd, alive arrays [T, N]."""
  n = params_a.shape[0]
  reset, step, set_params, set_cmd = compiled(env)
  keys = jax.random.split(jax.random.PRNGKey(seed), n//policy.repeats)
  state = reset(jp.tile(keys,(policy.repeats,1)))
  state = set_params(state, params_a)
  state = set_cmd(state, jp.tile(jp.array([_VX.value, 0.0, 0.0]), (n, 1)))

  n_steps = int(_SECONDS.value / env.dt)
  change_step = int(_CHANGE_AT.value / env.dt)
  params_after = jp.where(has_change[:, None], params_b, params_a)
  alive = np.ones(n, dtype=bool)
  vx, alive_hist, rewards = [], [], []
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
    if hasattr(policy, "reset"):
      policy.reset(wrapper_torch._jax_to_torch(state.done).bool())
    alive &= ~np.array(state.done, dtype=bool)
    vx.append(np.array(state.info["base_linvel"][:, 0]))
    rewards.append(np.array(state.reward))
    alive_hist.append(alive.copy())
  return np.array(vx), np.array(alive_hist), np.array(rewards), change_step


def _window_stats(vx, alive, lo, hi):
  v, a = vx[lo:hi], alive[lo:hi]
  if a.sum() == 0:
    return float("nan"), float("nan")
  return float(np.abs(v[a] - _VX.value).mean()), float(v[a].mean())



_OUT = flags.DEFINE_string("out", "results", "Parent directory for unique result folders.")
_FRAC = flags.DEFINE_float("fraction", .8, "Recovery threshold relative to baseline.")
_GAMMA = flags.DEFINE_float("gamma", .97, "Common discount factor for all models.")


def episode_stats(v, alive, reward, change, dt, gamma, fraction):
  """alive goes false on the falling step. Include its reward, exclude its speed."""
  n = int(alive.sum())
  fell = n < len(alive)
  length = n + int(fell)
  r = np.asarray(reward[:length], dtype=float)
  if not (np.isfinite(r).all() and np.isfinite(v[:n]).all()):
    raise ValueError("Non-finite data before episode end")
  nan = float("nan")
  result = dict(steps=length, fell=int(fell), episode_return=r.sum(),
                discounted_return=r @ (gamma ** np.arange(length)),
                baseline_vx=nan, threshold=nan, recovered=nan, recovery_s=nan,
                status="static")
  if change is None:
    return result
  hold = int(round(1.0 / dt))
  if n < change:
    return dict(result, status="fell_before_change")
  baseline = float(np.mean(v[change-hold:change], dtype=float))
  result.update(baseline_vx=baseline, threshold=fraction*baseline)
  if baseline <= 0:
    return dict(result, status="nonpositive_baseline")
  streak = 0
  for offset, speed in enumerate(v[change:n]):
    streak = streak + 1 if speed >= result["threshold"] else 0
    if streak == hold:
      # Timestamp at start of the qualifying interval, not confirmation 1 s later.
      return dict(result, recovered=1, recovery_s=(offset+1-hold)*dt, status="recovered")
  return dict(result, recovered=0, status="fell_without_recovery" if fell else "timeout")


def write_csv(path, records):
  with path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)


def main(argv):
  del argv
  warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean of all-fallen
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  device_rank = 0 if device.startswith("cuda") else None

  scenarios = [s for s in SCENARIOS if _SCENARIO.value in (None, s[0])]
  if not scenarios:
    raise ValueError(f"Unknown scenario: {_SCENARIO.value}")
  k = _NUM_ENVS.value
  params_a = jp.array(np.repeat([s[2] for s in scenarios], k, axis=0), dtype=jp.float32)
  params_b = jp.array(
      np.repeat([s[3] if s[3] else s[2] for s in scenarios], k, axis=0),
      dtype=jp.float32,
  )
  has_change = jp.array(np.repeat([s[3] is not None for s in scenarios], k))

  if k < 1 or not (0 < _FRAC.value <= 1 and 0 <= _GAMMA.value <= 1 and _VX.value > 0):
    raise ValueError("Need positive env count and forward command, fraction in (0,1], gamma in [0,1].")
  out = Path(_OUT.value) / datetime.datetime.now().strftime("extended_%Y%m%d_%H%M%S_%f")
  out.mkdir(parents=True)
  print("Output:", out.resolve(), flush=True)
  rows, episodes = [], []
  manifest = dict(num_envs=k, eval_seed=_SEED.value, command_vx=_VX.value,
                  seconds=_SECONDS.value, change_at=_CHANGE_AT.value, fraction=_FRAC.value,
                  baseline_s=1, hold_s=1, gamma=_GAMMA.value, device=device,
                  scenarios=scenarios, runs=[])
  
  paths = [Path(f"member_{i}") for i in range(1,6)]
  configs = [json.loads((path/"run_config.json").read_text()) for path in paths]
  saved = configs[0]
  assert len({c["base_sha256"] for c in configs}) == 1
  assert {c["seed"] for c in configs} == set(range(23011,23016))
  assert all(c["base_run_config"]["seed"] == 1 for c in configs)
  cfg = default_config()
  cfg.update(saved["env_config"])
  overrides = dict(saved.get("env_overrides") or {})
  overrides.update({"dyn_config.resample_prob":0., "dyn_config.resample_on_fall":False,
                    "dyn_config.curriculum":False})
  env = Go1RMA(config=cfg, config_overrides=overrides)
  members = [load_adaptation_policy(path, device=device) for path in paths]
  actor = members[0].base_policy
  grid = (torch.arange(32, device=device, dtype=torch.float32)+.5)/16-1
  with torch.no_grad():
    z0 = actor.encode_params(torch.cartesian_prod(grid,grid,grid)).double().mean(0).float()
  (chosen_beta,chosen_alpha),scores = choose(env,members,z0)
  manifest.update(validation=VAL,validation_seed=2201,grid=GRID,validation_trials=4,
                  best_including_off=GRID[int(np.argmax(scores))],
                  members=[{"seed":c["seed"],"sha256":hashlib.sha256(Path(m.checkpoint_path).read_bytes()).hexdigest()}
                           for c,m in zip(configs,members)])
  for method,beta,alpha in [("ensemble_mean",0.,1.),("uncertainty_gate",chosen_beta,chosen_alpha)]:
    run_cfg = {"method":method,"seed":1}
    run_label = f"seed-1/{method}"
    ckpt = "5 frozen predictors"
    policy = Gate(members,z0,beta,alpha)
    print(f"\n== {run_label} ({run_cfg['method']}), {os.path.basename(ckpt)}")
    if _SECONDS.value <= 2 or (any(s[3] for s in scenarios) and
        not 2 < _CHANGE_AT.value <= _SECONDS.value-2):
      raise ValueError("Allow 2 s warmup, a pre-change window and at least 2 s after change.")
    vx, alive, rewards, change_step = _rollout(env, policy, params_a, params_b, has_change, _SEED.value)
    trace = f"traces_{len(manifest['runs'])+1:02d}.npz"
    manifest["runs"].append(dict(run=run_label, z0=z0.tolist(), beta=beta, ema_new_weight=alpha, validation_returns=scores, base_sha256=saved["base_sha256"], method=run_cfg["method"],
        seed=run_cfg["seed"], train_git=saved.get("git"), dt=float(env.dt), trace=trace))
    # Shape [time, scenario * num_envs + trial]. Mask all samples after first fall.
    valid = np.vstack([np.ones_like(alive[:1]), alive[:-1]])
    log=torch.stack(policy.logs).cpu().numpy()
    if not np.isfinite(log[valid]).all():raise ValueError("Bad gate values")
    np.savez_compressed(out/trace, gate=np.where(valid,log[:,:,0],np.nan), disagreement=np.where(valid,log[:,:,2],np.nan), latent_error=np.where(valid,log[:,:,1],np.nan), vx=np.where(alive,vx,np.nan),
        reward=np.where(valid,rewards,np.nan), alive=alive, valid=valid,
        dt=env.dt, change_step=change_step, scenario=np.repeat([s[0] for s in scenarios],k))
    from scipy.stats import spearmanr
    diagnostics = []
    for i, scenario in enumerate(scenarios):
      part = slice(i*k,(i+1)*k)
      observations = log[:,part,:][valid[:,part]]
      gates, errors, spread = observations.T
      rho = spearmanr(errors,spread).statistic if np.ptp(spread)>0 and np.ptp(errors)>0 else float("nan")
      diagnostics.append(dict(scenario=scenario[0],mean_gate=float(gates.mean()),
                              mean_error=float(errors.mean()),mean_disagreement=float(spread.mean()),
                              spearman_error_disagreement=float(rho)))
    write_csv(out/f"{method}_diagnostics.csv",diagnostics)
    t2 = int(2.0 / env.dt)
    for i, (name, group, pa, pb) in enumerate(scenarios):
      sl = slice(i * k, (i + 1) * k)
      v, a = vx[:, sl], alive[:, sl]
      row = {
          "run": run_label, "method": run_cfg["method"],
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
      batch = []
      for j in range(k):
        stats = episode_stats(v[:,j], a[:,j], rewards[:,sl.start+j],
                              change_step if pb else None, env.dt, _GAMMA.value, _FRAC.value)
        episodes.append(dict(run=run_label, method=row["method"], seed=row["seed"],
            eval_seed=_SEED.value, scenario=name, group=group, trial=j,
            trace=trace, column=sl.start+j, **stats))
        batch.append(stats)
      eligible = [e for e in batch if np.isfinite(e["recovered"])]
      times = [e["recovery_s"] for e in eligible if e["recovered"] == 1]
      row.update(eval_seed=_SEED.value, num_envs=k,
          mean_return=np.mean([e["episode_return"] for e in batch]),
          mean_discounted_return=np.mean([e["discounted_return"] for e in batch]),
          eligible=len(eligible), recovered=len(times),
          recovery_rate=len(times)/len(eligible) if eligible else np.nan,
          mean_recovery_s=np.mean(times) if times else np.nan)
      rows.append(row)
      print(f"{name:24} fall={row['fall_rate']:.3f} return={row['mean_return']:.3f} "
            f"discounted={row['mean_discounted_return']:.3f}", end="")
      if pb:
        print(f" recovered={len(times)}/{len(eligible)} mean_recovery_s={row['mean_recovery_s']:.3f}", end="")
      print()
    write_csv(out/"summary.csv", rows)
    write_csv(out/"episodes.csv", episodes)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
  print("Saved", out.resolve(), "scenarios x runs:", len(rows), "episodes:", len(episodes))


if __name__ == "__main__":
  app.run(main)

