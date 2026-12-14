"""Train PPO baseline, direct-parameter oracle, or RMA Stage 1 on Go1RMA with RSL-RL.

Examples:
  uv run python scripts/train.py --method ppo --seed 1
  uv run python scripts/train.py --method oracle --seed 1 --num_envs 4096 --max_iterations 2500
"""

import datetime
import json
import os
import subprocess

# Must be set before JAX initialises: JAX and PyTorch share one GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# Same XLA flag as playground's train_rsl_rl.py.
os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "") + " --xla_gpu_triton_gemm_any=True"
)

from absl import app, flags  # pylint: disable=g-import-not-at-top
from rsl_rl.runners import OnPolicyRunner
import torch

from rma_go1.config import OBS_GROUPS, ppo_config, rma_stage1_config
from rma_go1.envs import Go1RMA, default_config, nuisance_randomize
from rma_go1.wrapper import RSLRLWrapper

_METHOD = flags.DEFINE_enum("method", "ppo", list(OBS_GROUPS), "ppo | oracle | rma_stage1")
_SEED = flags.DEFINE_integer("seed", 1, "Random seed.")
_NUM_ENVS = flags.DEFINE_integer("num_envs", 8192, "Parallel environments.")
_MAX_ITERS = flags.DEFINE_integer("max_iterations", None, "Override PPO iterations.")
_MINIBATCHES = flags.DEFINE_integer("num_mini_batches", None, "Override PPO minibatches.")
_STEPS = flags.DEFINE_integer("num_steps_per_env", None, "Override rollout steps per environment.")
_SUFFIX = flags.DEFINE_string("suffix", None, "Extra tag for the run name.")
_LOGDIR = flags.DEFINE_string("logdir", "runs", "Root directory for runs.")
_NO_NUISANCE = flags.DEFINE_boolean(
    "no_nuisance_dr", False, "Disable the small unobserved randomisation."
)
_ENV_OVERRIDES = flags.DEFINE_string(
    "env_overrides",
    None,
    'JSON dict of env config overrides, e.g. \'{"dyn_config.resample_prob": 0.0}\'.',
)


def _git_hash() -> str:
  try:
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
    ).decode().strip()
  except Exception:  # pylint: disable=broad-except
    return "unknown"


def main(argv):
  del argv
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  device_rank = 0 if device.startswith("cuda") else None

  env_cfg = default_config()
  overrides = json.loads(_ENV_OVERRIDES.value) if _ENV_OVERRIDES.value else None
  env = Go1RMA(config=env_cfg, config_overrides=overrides)

  torch.manual_seed(_SEED.value)
  if _METHOD.value == "rma_stage1":
    from rma_go1.rma_policy import register_rma_policy
    register_rma_policy()
    train_cfg = rma_stage1_config()
  else:
    train_cfg = ppo_config()
  train_cfg.seed = _SEED.value
  train_cfg.obs_groups = OBS_GROUPS[_METHOD.value]
  if _MAX_ITERS.value is not None:
    train_cfg.max_iterations = _MAX_ITERS.value

  if _MINIBATCHES.value is not None:
    train_cfg.algorithm.num_mini_batches = _MINIBATCHES.value
  if _STEPS.value is not None:
    train_cfg.num_steps_per_env = _STEPS.value
  if min(_NUM_ENVS.value, train_cfg.max_iterations, train_cfg.num_steps_per_env,
         train_cfg.algorithm.num_mini_batches) < 1:
    raise ValueError("Environment, iteration, rollout, and minibatch counts must be positive")
  if _NUM_ENVS.value * train_cfg.num_steps_per_env % train_cfg.algorithm.num_mini_batches:
    raise ValueError("num_envs * num_steps_per_env must be divisible by num_mini_batches")

  stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
  run_name = f"{stamp}-{_METHOD.value}-s{_SEED.value}"
  if _SUFFIX.value:
    run_name += f"-{_SUFFIX.value}"
  train_cfg.run_name = run_name
  logdir = os.path.abspath(os.path.join(_LOGDIR.value, run_name))
  os.makedirs(logdir, exist_ok=True)
  print(f"Run: {run_name}\nLogdir: {logdir}\nDevice: {device}")

  with open(os.path.join(logdir, "run_config.json"), "w", encoding="utf-8") as f:
    json.dump(
        {
            "method": _METHOD.value,
            "seed": _SEED.value,
            "num_envs": _NUM_ENVS.value,
            "nuisance_dr": not _NO_NUISANCE.value,
            "env_overrides": overrides,
            "git": _git_hash(),
            "env_config": env._config.to_dict(),  # pylint: disable=protected-access
            "train_config": train_cfg.to_dict(),
        },
        f,
        indent=2,
    )

  vec_env = RSLRLWrapper(
      env,
      _NUM_ENVS.value,
      _SEED.value,
      env_cfg.episode_length,
      1,
      randomization_fn=None if _NO_NUISANCE.value else nuisance_randomize,
      device_rank=device_rank,
  )
  runner = OnPolicyRunner(vec_env, train_cfg.to_dict(), logdir, device=device)
  runner.learn(
      num_learning_iterations=train_cfg.max_iterations,
      init_at_random_ep_len=False,
  )
  print(f"Done training. Checkpoints in {logdir}")


if __name__ == "__main__":
  app.run(main)
