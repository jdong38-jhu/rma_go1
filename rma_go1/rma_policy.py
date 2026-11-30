"""Privileged RMA actor for the team's native RSL-RL 3.1.3 PPO runner.

The environment already maps the three dynamics values using fixed training
ranges. Only the proprioceptive state receives actor running normalization.
The encoder runs again inside PPO minibatches, preserving its policy gradient.
"""

from __future__ import annotations

import copy
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import re

import torch
from rsl_rl.modules import ActorCritic
from rsl_rl.networks import MLP
from tensordict import TensorDict


class RMAActorCritic(ActorCritic):
  """Joint privileged encoder and base policy, with the native PPO critic.

  ``env_params`` is already normalized by Go1RMA.normalize_params. The encoder
  consumes it directly. The value network retains the baseline's privileged
  observation groups and normalization. Actions use the baseline convention;
  the wrapper clips them to [-1, 1] before applying standing-pose offsets.
  """

  def __init__(
      self,
      obs: TensorDict,
      obs_groups: dict[str, list[str]],
      num_actions: int,
      *,
      latent_dim: int = 8,
      encoder_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
      actor_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
      activation: str = "elu",
      state_dependent_std: bool = False,
      **kwargs,
  ):
    if state_dependent_std:
      raise ValueError("RMA Stage 1 uses the baseline's state-independent action noise.")
    if type(latent_dim) is not int or latent_dim < 1:
      raise ValueError("latent_dim must be a positive integer")
    if obs_groups["policy"] != ["state", "env_params"]:
      raise ValueError("RMA policy observations must be ['state', 'env_params']")
    if obs["state"].ndim != 2 or obs["env_params"].ndim != 2 or obs["env_params"].shape[-1] != 3:
      raise ValueError("Expected batched state and 3 normalized environment parameters")
    # Native initialization gives the actor a state-only running normalizer.
    # Keeping this module name also preserves native checkpoint conventions.
    initialization_groups = copy.deepcopy(obs_groups)
    initialization_groups["policy"] = ["state"]
    super().__init__(
        obs, initialization_groups, num_actions,
        actor_hidden_dims=actor_hidden_dims, activation=activation,
        state_dependent_std=False, **kwargs,
    )
    self.obs_groups = copy.deepcopy(obs_groups)
    self.state_dim = obs["state"].shape[-1]
    self.privileged_dim = obs["env_params"].shape[-1]
    self.action_dim = num_actions
    self.latent_dim = latent_dim
    self.encoder = MLP(self.privileged_dim, latent_dim, encoder_hidden_dims, activation)
    self.actor = MLP(self.state_dim + latent_dim, num_actions, actor_hidden_dims, activation)

  def get_actor_obs(self, obs: TensorDict) -> torch.Tensor:
    """The native normalization update must see state only, never e or z."""
    return obs["state"]

  def encode_params(self, env_params: torch.Tensor) -> torch.Tensor:
    """Encode the environment's already normalized [N, 3] parameter vector."""
    if env_params.ndim != 2 or env_params.shape[-1] != self.privileged_dim:
      raise ValueError(f"env_params must have shape [N, {self.privileged_dim}]")
    return self.encoder(env_params)

  def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
    """Apply Stage 1 state statistics; updates occur only via PPO collection."""
    if state.ndim != 2 or state.shape[-1] != self.state_dim:
      raise ValueError(f"state must have shape [N, {self.state_dim}]")
    return self.actor_obs_normalizer(state)

  def _actor_features(self, state: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    if latent.shape != (state.shape[0], self.latent_dim):
      raise ValueError(f"latent must have shape [N, {self.latent_dim}]")
    return torch.cat((self.normalize_state(state), latent), dim=-1)

  def action_from_latent(self, state: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    """Action mean from raw state and a supplied latent; no privileged input."""
    return self.actor(self._actor_features(state, latent))

  def act(self, obs: TensorDict, **kwargs) -> torch.Tensor:
    features = self._actor_features(obs["state"], self.encode_params(obs["env_params"]))
    self._update_distribution(features)
    return self.distribution.sample()

  def act_inference(self, obs: TensorDict) -> torch.Tensor:
    """Oracle inference using this base policy's true encoded parameters."""
    return self.action_from_latent(obs["state"], self.encode_params(obs["env_params"]))


def register_rma_policy() -> None:
  """Register the custom class in the native 3.1.3 runner's class namespace."""
  if version("rsl-rl-lib") != "3.1.3":
    raise RuntimeError("This integration requires the repository's rsl-rl-lib==3.1.3 lock.")
  runner_module = importlib.import_module("rsl_rl.runners.on_policy_runner")
  runner_module.RMAActorCritic = RMAActorCritic


def load_stage1_policy(
    run_dir: str | Path,
    checkpoint: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[RMAActorCritic, dict, str]:
  """Load a frozen native Stage 1 checkpoint without constructing a simulator.

  Both the actor state statistics and value-network statistics are restored.
  The returned actor supplies the same base policy for oracle and adaptation.
  ``checkpoint`` can be absolute or a filename relative to ``run_dir``.
  """
  register_rma_policy()
  run_dir = Path(run_dir).resolve()
  with (run_dir / "run_config.json").open(encoding="utf-8") as stream:
    run_config = json.load(stream)
  if run_config.get("method") != "rma_stage1":
    raise ValueError("Expected an rma_stage1 run with a jointly trained latent encoder.")
  if checkpoint is None:
    candidates = [p for p in run_dir.glob("model_*.pt") if re.fullmatch(r"model_\d+\.pt", p.name)]
    if not candidates:
      raise FileNotFoundError(f"No model_<iteration>.pt checkpoint found in {run_dir}")
    checkpoint = max(candidates, key=lambda p: int(p.stem.split("_")[-1]))
  else:
    checkpoint = Path(checkpoint)
    if not checkpoint.is_absolute():
      checkpoint = run_dir / checkpoint
  checkpoint = checkpoint.resolve()
  saved = torch.load(checkpoint, map_location=device, weights_only=True)
  weights = saved["model_state_dict"]
  config = copy.deepcopy(run_config["train_config"])
  policy_config = config["policy"]
  if policy_config.pop("class_name") != "RMAActorCritic":
    raise ValueError("Stage 1 run_config must specify RMAActorCritic")
  for name in ("actor_obs_normalization", "critic_obs_normalization"):
    policy_config.setdefault(name, bool(config.get("empirical_normalization", False)))
  latent_dim = policy_config.get("latent_dim", 8)
  state_dim = weights["actor.0.weight"].shape[1] - latent_dim
  parameter_dim = weights["encoder.0.weight"].shape[1]
  critic_input_dim = weights["critic.0.weight"].shape[1]
  output_key = max(
      (key for key in weights if re.fullmatch(r"actor\.\d+\.weight", key)),
      key=lambda key: int(key.split(".")[1]),
  )
  action_dim = weights[output_key].shape[0]
  sample = TensorDict({
      "state": torch.zeros(1, state_dim, device=device),
      "privileged_state": torch.zeros(1, critic_input_dim - parameter_dim, device=device),
      "env_params": torch.zeros(1, parameter_dim, device=device),
  }, batch_size=[1], device=device)
  policy = RMAActorCritic(sample, config["obs_groups"], action_dim, **policy_config).to(device)
  policy.load_state_dict(weights, strict=True)
  policy.eval().requires_grad_(False)
  return policy, run_config, str(checkpoint)
