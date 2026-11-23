"""Roll out a trained policy on Go1RMA: print tracking metrics, save a video.

Examples:
  # Latest checkpoint, random e_t (re-sampled as in training), command vx=1 m/s
  uv run python scripts/play.py --run runs/<run_name>

  # Fixed e_t, then an abrupt friction drop at t=5 s
  uv run python scripts/play.py --run runs/<run_name> \
      --params 0.8,0,1.0 --params2 0.2,0,1.0 --change_at 5
"""

import glob
import json
import os
import re

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MUJOCO_GL", "egl")

from absl import app, flags  # pylint: disable=g-import-not-at-top
import jax
import jax.numpy as jp
import mediapy as media
import mujoco
from mujoco_playground._src import wrapper_torch
import numpy as np
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
import torch

from rma_go1.config import ppo_config
from rma_go1.envs import PARAM_NAMES, Go1RMA, default_config
from rma_go1.wrapper import RSLRLWrapper

_RUN = flags.DEFINE_string("run", None, "Run directory (runs/<run_name>).", required=True)
_CKPT = flags.DEFINE_integer("checkpoint", -1, "Iteration to load; -1 = latest.")
_PARAMS = flags.DEFINE_string("params", None, "Fixed e_t 'friction,payload,strength'.")
_PARAMS2 = flags.DEFINE_string("params2", None, "e_t after --change_at seconds.")
_CHANGE_AT = flags.DEFINE_float("change_at", 5.0, "Time [s] of the e_t change.")
_COMMAND = flags.DEFINE_string("command", "1.0,0,0", "Fixed command 'vx,vy,wz'.")
_SECONDS = flags.DEFINE_float("seconds", 10.0, "Rollout length [s].")
_SEED = flags.DEFINE_integer("seed", 0, "Rollout seed.")
_CAMERA = flags.DEFINE_string("camera", "track", "track | side | back | top")
_VIDEO = flags.DEFINE_boolean("video", True, "Render and save a video.")


def _parse(s):
  return None if s is None else jp.array([float(x) for x in s.split(",")])


def _latest_ckpt(run_dir: str, it: int) -> str:
  if it >= 0:
    return os.path.join(run_dir, f"model_{it}.pt")
  files = glob.glob(os.path.join(run_dir, "model_*.pt"))
  if not files:
    raise FileNotFoundError(f"No model_*.pt in {run_dir}")
  return max(files, key=lambda f: int(re.findall(r"model_(\d+)\.pt", f)[0]))


def main(argv):
  del argv
  run_dir = os.path.abspath(_RUN.value)
  with open(os.path.join(run_dir, "run_config.json"), encoding="utf-8") as f:
    run_cfg = json.load(f)
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  device_rank = 0 if device.startswith("cuda") else None

  # Environment for evaluation.
  cfg = default_config()
  params, params2 = _parse(_PARAMS.value), _parse(_PARAMS2.value)
  if params is not None:
    cfg.dyn_config.resample_prob = 0.0
    cfg.dyn_config.resample_on_fall = False
  overrides = dict(run_cfg.get("env_overrides") or {})
  overrides["dyn_config.curriculum_steps"] = 0  # always evaluate on full range
  env = Go1RMA(config=cfg, config_overrides=overrides)

  # Rebuild the policy through the runner (1 dummy env) and load weights.
  train_cfg = ppo_config()
  train_cfg.update(run_cfg["train_config"])
  dummy = RSLRLWrapper(env, 1, 0, cfg.episode_length, 1, device_rank=device_rank)
  runner = OnPolicyRunner(dummy, train_cfg.to_dict(), log_dir=None, device=device)
  ckpt = _latest_ckpt(run_dir, _CKPT.value)
  runner.load(ckpt)
  policy = runner.get_inference_policy(device=device)
  print(f"Loaded {ckpt} (method={run_cfg['method']})")

  reset, step = jax.jit(env.reset), jax.jit(env.step)
  state = reset(jax.random.PRNGKey(_SEED.value))
  if params is not None:
    state = env.set_env_params(state, params)
  command = _parse(_COMMAND.value)
  state = env.set_command(state, command)

  def to_td(obs):
    return TensorDict(
        {k: wrapper_torch._jax_to_torch(v[None]) for k, v in obs.items()},  # pylint: disable=protected-access
        batch_size=[1],
    )

  n_steps = int(_SECONDS.value / env.dt)
  change_step = int(_CHANGE_AT.value / env.dt)
  traj, vel, cmd, prm = [state], [], [], []
  fell = False
  for t in range(n_steps):
    if params2 is not None and t == change_step:
      state = env.set_env_params(state, params2)
    with torch.no_grad():
      action = torch.clip(policy(to_td(state.obs)), -1.0, 1.0)
    state = step(state, wrapper_torch._torch_to_jax(action[0]))  # pylint: disable=protected-access
    traj.append(state)
    vel.append(np.array(state.info["base_linvel"]))
    cmd.append(np.array(state.info["command"]))
    prm.append(np.array(state.info["env_params_raw"]))
    if state.done:
      fell = True
      break

  vel, cmd, prm = np.array(vel), np.array(cmd), np.array(prm)
  err = np.abs(vel[:, 0] - cmd[:, 0])
  print(f"steps={len(vel)}  fell={fell}")
  print(f"command vx={cmd[0, 0]:.2f}  mean vx={vel[:, 0].mean():.3f}  "
        f"mean |vx - cmd|={err.mean():.3f}  mean |vy|={np.abs(vel[:, 1]).mean():.3f}")
  for i, name in enumerate(PARAM_NAMES):
    print(f"  {name}: start={prm[0, i]:.3f} end={prm[-1, i]:.3f}")

  if _VIDEO.value:
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True
    render_every = 2
    frames = env.render(traj[::render_every], camera=_CAMERA.value,
                        height=480, width=640, scene_option=opt)
    tag = os.path.basename(ckpt).replace(".pt", "")
    out = os.path.join(run_dir, f"rollout_{tag}_seed{_SEED.value}.mp4")
    media.write_video(out, frames, fps=1.0 / env.dt / render_every)
    print(f"Video: {out}")


if __name__ == "__main__":
  app.run(main)
