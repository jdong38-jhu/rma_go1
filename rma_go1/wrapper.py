"""RSL-RL wrapper that forwards *every* observation group of the env.

playground's RSLRLBraxWrapper only passes obs["state"] and
obs["privileged_state"] to RSL-RL, so obs["env_params"] would be dropped.
"""

import jax
from mujoco_playground._src import wrapper_torch
from tensordict import TensorDict
import torch


class RSLRLWrapper(wrapper_torch.RSLRLBraxWrapper):
  """Same as RSLRLBraxWrapper, but keeps all keys of the obs dict."""

  def __init__(self, env, *args, log_metrics=True, **kwargs):
    super().__init__(env, *args, **kwargs)
    self.log_metrics = log_metrics
    # Playground's auto-reset restores the first observation but preserves
    # info, including the raw dynamics used by the NEXT physics step. Keep the
    # encoder/critic label aligned even on the first step of a new episode.
    def step_with_current_params(state, action):
      state = self.env.step(state, action)
      params = env.normalize_params(state.info["env_params_raw"])
      return state.replace(obs={**state.obs, "env_params": params})

    self.step_fn = jax.jit(step_with_current_params)
    if not hasattr(self, "device"):  # parent only sets it on GPU
      self.device = "cpu"

  def _to_tensordict(self, obs_jax) -> TensorDict:
    obs = {k: wrapper_torch._jax_to_torch(v) for k, v in obs_jax.items()}  # pylint: disable=protected-access
    return TensorDict(obs, batch_size=[self.num_envs])

  def step(self, action):
    action = torch.clip(action, -1.0, 1.0)
    self.env_state = self.step_fn(
        self.env_state, wrapper_torch._torch_to_jax(action)  # pylint: disable=protected-access
    )
    obs = self._to_tensordict(self.env_state.obs)
    reward = wrapper_torch._jax_to_torch(self.env_state.reward)  # pylint: disable=protected-access
    done = wrapper_torch._jax_to_torch(self.env_state.done)  # pylint: disable=protected-access
    truncation = wrapper_torch._jax_to_torch(self.env_state.info["truncation"])  # pylint: disable=protected-access
    log = {
        k: wrapper_torch._jax_to_torch(v).float().mean().item()  # pylint: disable=protected-access
        for k, v in self.env_state.metrics.items()
    } if self.log_metrics else {}
    info = {
        "time_outs": truncation,
        "observations": {"critic": obs["privileged_state"]},
        "log": log,
    }
    return obs, reward, done, info

  def reset(self):
    self.env_state = self.reset_fn(self.key_reset)
    return self._to_tensordict(self.env_state.obs)

  def get_observations(self):
    if self.env_state is None:
      return self.reset()
    return self._to_tensordict(self.env_state.obs)
