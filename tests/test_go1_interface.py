"""Real MJX boundary checks; run with python -m unittest discover -s tests."""
import os
import unittest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import numpy as np
import torch

from rma_go1.envs import Go1RMA, default_config
from rma_go1.wrapper import RSLRLWrapper


class TestGo1Interface(unittest.TestCase):
  def test_next_step_labels_on_timeout_and_fixed_command(self):
    cfg = default_config()
    cfg.dyn_config.curriculum = False
    cfg.dyn_config.resample_prob = 1.0
    env = Go1RMA(config=cfg)
    np.testing.assert_allclose(env.param_low, [0.25, 0., 0.7])
    np.testing.assert_allclose(env.param_high, [1.25, 5., 1.1])
    self.assertEqual(round(0.5 / env.dt), 25)
    on_gpu = torch.cuda.is_available() and jax.default_backend() == "gpu"
    wrapped = RSLRLWrapper(env, 2, 1, 1, 1, device_rank=0 if on_gpu else None, log_metrics=False)
    first = wrapped.get_observations()
    self.assertEqual(tuple(first["state"].shape), (2, 45))
    self.assertEqual(tuple(first["privileged_state"].shape), (2, 120))
    self.assertEqual(tuple(first["env_params"].shape), (2, 3))
    actions = torch.zeros(2, 12, device=first["state"].device)
    obs, reward, done, info = wrapped.step(actions)
    self.assertTrue(done.bool().all())
    self.assertTrue(info["time_outs"].bool().all())
    self.assertTrue(torch.isfinite(reward).all())
    expected = env.normalize_params(wrapped.env_state.info["env_params_raw"])
    np.testing.assert_allclose(obs["env_params"].cpu().numpy(), expected, atol=1e-6)
    self.assertFalse(torch.allclose(obs["env_params"], first["env_params"]))
    command = jp.array([0.7, 0.0, 0.1])
    changed = env.set_command(wrapped.env_state, command)
    for field in (changed.obs["state"][:, -3:], changed.obs["privileged_state"][:, 42:45]):
      np.testing.assert_allclose(field, jp.broadcast_to(command, (2, 3)))
