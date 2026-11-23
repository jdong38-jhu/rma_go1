"""Sanity checks for Go1RMA (feasibility check (b)).

Verifies that e_t is exposed as an observation, can change within an episode,
and actually changes the physics. Runs on CPU or GPU in a few minutes:
  uv run python scripts/check_env.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # pylint: disable=g-import-not-at-top
import jax.numpy as jp
import numpy as np

from rma_go1.envs import Go1RMA, default_config

ZERO_ACTION = jp.zeros(12)


def make_env(resample_prob=0.0):
  cfg = default_config()
  cfg.dyn_config.resample_prob = resample_prob
  cfg.dyn_config.resample_on_fall = False
  cfg.dyn_config.curriculum_steps = 0
  cfg.noise_config.level = 0.0
  env = Go1RMA(config=cfg)
  return env, jax.jit(env.reset), jax.jit(env.step)


def check_obs_and_resampling():
  env, reset, step = make_env(resample_prob=0.004)
  s = reset(jax.random.PRNGKey(0))
  print("[obs] shapes:", {k: v.shape for k, v in s.obs.items()})
  print("[obs] e_t raw:", np.round(np.array(s.info["env_params_raw"]), 3),
        "normalised:", np.round(np.array(s.obs["env_params"]), 3))

  # Batched: count re-samples over 1000 steps in 64 envs (expect ~4 per env).
  keys = jax.random.split(jax.random.PRNGKey(1), 64)
  vreset, vstep = jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step))
  s = vreset(keys)
  prev = s.info["env_params_raw"]
  changes = np.zeros(64)
  for _ in range(1000):
    s = vstep(s, jp.zeros((64, 12)))
    cur = s.info["env_params_raw"]
    changes += np.array(jp.any(cur != prev, axis=-1))
    prev = cur
  print(f"[resample] mean changes per env in 1000 steps: {changes.mean():.2f}"
        " (expected 4.0 for p=0.004)")


def check_physics():
  env, reset, step = make_env()

  def stand(params, n=100):
    s = env.set_env_params(reset(jax.random.PRNGKey(0)), jp.array(params))
    h, tau = [], []
    for _ in range(n):
      s = step(s, ZERO_ACTION)
      h.append(float(s.data.qpos[2]))
      tau.append(float(jp.abs(s.data.actuator_force).mean()))
    return np.mean(h[-20:]), np.mean(tau[-20:])

  print("[friction] value used in active foot contacts:")
  for mu in [0.1, 0.6, 1.25]:
    s = env.set_env_params(reset(jax.random.PRNGKey(0)), jp.array([mu, 0.0, 1.0]))
    s = step(s, ZERO_ACTION)
    c = s.data._impl.contact  # pylint: disable=protected-access
    active = np.array(c.dist) < 0.01
    print(f"   set {mu:4.2f} -> contact friction "
          f"{np.unique(np.round(np.array(c.friction)[active, 0], 3))}")

  print("[payload] standing height / mean |torque| (zero action):")
  for m in [0.0, 2.5, 5.0]:
    h, t = stand([0.6, m, 1.0])
    print(f"   {m:3.1f} kg: height {h:.3f} m, |tau| {t:.2f} Nm")

  print("[motor strength] standing height (payload 2.5 kg, zero action):")
  for st in [0.5, 0.7, 0.9, 1.1]:
    h, _ = stand([0.6, 2.5, st])
    print(f"   {st:3.1f}: height {h:.3f} m")


if __name__ == "__main__":
  print("JAX devices:", jax.devices())
  check_obs_and_resampling()
  check_physics()
