"""Stage 2 RMA for the pinned Go1/RSL-RL stack.

History always contains RAW 45-D ``state`` observations paired with the CLIPPED
12-D policy commands actually submitted to physics, in [-1, 1]. The same
convention is used for training and inference. The frozen Stage 1 actor applies
its own learned observation normalization; the adaptation history is not fed
through that normalizer. Privileged ``env_params`` supply regression labels
only and never enter the predictor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AdaptationConfig:
  control_dt: float
  state_dim: int = 45
  action_dim: int = 12
  latent_dim: int = 8
  history_seconds: float = 0.5
  channels: int = 32

  def __post_init__(self):
    for name in ("state_dim", "action_dim", "latent_dim", "channels"):
      value = getattr(self, name)
      if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    for name in ("control_dt", "history_seconds"):
      value = getattr(self, name)
      if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    steps = self.history_seconds / self.control_dt
    if round(steps) < 1 or not math.isclose(steps, round(steps), abs_tol=1e-6):
      raise ValueError("history_seconds must be an integer multiple of control_dt")

  @property
  def history_steps(self) -> int:
    return round(self.history_seconds / self.control_dt)


class AdaptationNetwork(nn.Module):
  """Temporal predictor supporting the real Go1 25-step (0.5 s) window."""

  def __init__(self, config: AdaptationConfig):
    super().__init__()
    self.config = config
    c = config.channels
    self.embedding = nn.Sequential(
        nn.Linear(config.state_dim + config.action_dim, c), nn.ELU(),
        nn.Linear(c, c), nn.ELU(),
    )
    self.temporal = nn.Sequential(
        nn.Conv1d(c, c, 5, stride=2, padding=2), nn.ELU(),
        nn.Conv1d(c, c, 5, padding=2), nn.ELU(),
        nn.Conv1d(c, c, 3, padding=1), nn.ELU(),
    )
    self.output = nn.Linear(c * ((config.history_steps + 1) // 2), config.latent_dim)

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    expected = (self.config.history_steps, self.config.state_dim + self.config.action_dim)
    if history.ndim != 3 or tuple(history.shape[1:]) != expected:
      raise ValueError(f"history must have shape [N, {expected[0]}, {expected[1]}]")
    features = self.embedding(history).transpose(1, 2)
    return self.output(self.temporal(features).flatten(1))


class HistoryBuffer:
  """Chronological history; snapshots are independent of subsequent appends."""

  def __init__(self, num_envs: int, config: AdaptationConfig, *, device, dtype):
    self.config = config
    self.values = torch.zeros(
        num_envs, config.history_steps, config.state_dim + config.action_dim,
        device=device, dtype=dtype,
    )

  def snapshot(self):
    return self.values.detach().clone()

  @torch.no_grad()
  def append(self, state, clipped_actions):
    n = self.values.shape[0]
    if state.shape != (n, self.config.state_dim):
      raise ValueError("state shape does not match history")
    if clipped_actions.shape != (n, self.config.action_dim):
      raise ValueError("action shape does not match history")
    # Only one history window is retained, independent of rollout length.
    if self.config.history_steps > 1:
      self.values[:, :-1].copy_(self.values[:, 1:].clone())
    self.values[:, -1].copy_(torch.cat((state, clipped_actions), -1))

  @torch.no_grad()
  def reset(self, dones=None):
    if dones is None:
      self.values.zero_()
      return
    if dones.shape != (self.values.shape[0],):
      raise ValueError("dones must have shape [num_envs]")
    # Playground exposes float 0/1 done values, unlike generic boolean vec envs.
    mask = dones.to(device=self.values.device) != 0
    self.values.masked_fill_(mask[:, None, None], 0)


class AdaptationPolicy:
  """Stateful inference policy; call reset(dones) AFTER every environment step.

  The first call starts with zero history. Call reset() when beginning a new
  evaluation scenario. Each act appends (o_t, clipped a_t); inference at t uses
  only completed pairs through t-1. No privileged observation key is accessed.
  """

  def __init__(self, base_policy, predictor: AdaptationNetwork, *, validate=False):
    self.base_policy = base_policy
    self.predictor = predictor
    self.config = predictor.config
    self.validate = validate
    dims = (base_policy.state_dim, base_policy.action_dim, base_policy.latent_dim)
    if dims != (self.config.state_dim, self.config.action_dim, self.config.latent_dim):
      raise ValueError("Stage 1 and adaptation dimensions do not match")
    self.base_policy.eval().requires_grad_(False)
    self.predictor.eval()
    first = next(base_policy.parameters())
    self.device, self.dtype = first.device, first.dtype
    self.predictor.to(device=self.device, dtype=self.dtype)
    self.history = None
    self.last_latent = None

  def _check_finite(self, name, tensor):
    if self.validate and not torch.isfinite(tensor).all():
      raise ValueError(f"{name} contains nonfinite values")

  @torch.no_grad()
  def act_with_history(self, observations):
    state = observations["state"]
    if state.ndim != 2 or state.shape[1] != self.config.state_dim:
      raise ValueError("state must have shape [N, state_dim]")
    state = state.to(device=self.device, dtype=self.dtype)
    self._check_finite("state", state)
    if self.history is None:
      self.history = HistoryBuffer(state.shape[0], self.config, device=self.device, dtype=self.dtype)
    elif state.shape[0] != self.history.values.shape[0]:
      raise ValueError("environment batch size changed; construct a new inference policy")
    history = self.history.snapshot()
    self.predictor.eval()
    self.base_policy.eval()
    latent = self.predictor(history)
    if latent.shape != (state.shape[0], self.config.latent_dim):
      raise ValueError("predictor returned the wrong latent shape")
    self._check_finite("predicted latent", latent)
    # Stage 1's native normalizer is frozen and applied inside this method.
    actions = self.base_policy.action_from_latent(state, latent).clamp(-1.0, 1.0)
    if actions.shape != (state.shape[0], self.config.action_dim):
      raise ValueError("base actor returned the wrong action shape")
    self._check_finite("actions", actions)
    self.history.append(state, actions)
    self.last_latent = latent
    return actions, history, latent

  def __call__(self, observations):
    return self.act_with_history(observations)[0]

  def reset(self, dones=None):
    if dones is not None and self.validate:
      if not torch.logical_or(dones == 0, dones == 1).all():
        raise ValueError("done masks must contain only 0/1 or boolean values")
    if self.history is not None:
      self.history.reset(dones)


class StreamingStage2Trainer:
  """Fresh on-policy regression without [steps, N, H, 57] rollout allocation.

  One step's detached histories/targets are used for supervised minibatches,
  then discarded. The NEXT physics step uses the updated predictor. At 8192
  envs, 25 history steps and float32, one history tensor is about 45 MiB rather
  than retaining roughly 0.9 GiB for 20 expanded rollout steps. Tensor checks
  that require GPU synchronization are opt-in via validate=True.
  """

  def __init__(
      self, policy: AdaptationPolicy, env, *, learning_rate=5e-4,
      minibatch_size=1024, epochs=1, max_grad_norm=1.0,
  ):
    for name, value in (("minibatch_size", minibatch_size), ("epochs", epochs)):
      if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
      raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
      raise ValueError("max_grad_norm must be finite and positive")
    self.policy, self.env = policy, env
    self.minibatch_size, self.epochs = minibatch_size, epochs
    self.max_grad_norm = max_grad_norm
    self.optimizer = torch.optim.Adam(policy.predictor.parameters(), lr=learning_rate)
    self.observations = env.get_observations()
    self.total_steps = 0

  def train_iteration(self, num_steps=20):
    if type(num_steps) is not int or num_steps < 1:
      raise ValueError("num_steps must be a positive integer")
    device = self.policy.device
    totals = torch.zeros(4, device=device)
    sample_count, update_samples = 0, 0
    for _ in range(num_steps):
      actions, history, predicted = self.policy.act_with_history(self.observations)
      n = actions.shape[0]
      params = self.observations["env_params"].to(device=device, dtype=self.policy.dtype)
      if params.shape != (n, self.policy.base_policy.privileged_dim):
        raise ValueError("env_params must have shape [N, privileged_dim]")
      with torch.no_grad():
        self.policy._check_finite("env_params", params)
        target = self.policy.base_policy.encode_params(params).detach()
        if target.shape != predicted.shape:
          raise ValueError("encoder and predictor latent shapes do not match")
        self.policy._check_finite("encoder target", target)
      next_obs, rewards, dones, _ = self.env.step(actions.clone())
      if rewards.shape != (n,) or dones.shape != (n,):
        raise ValueError("environment rewards and dones must have shape [N]")
      self.policy._check_finite("rewards", rewards)
      self.policy.reset(dones)
      self.observations = next_obs
      totals[1] += rewards.to(device=device).sum().detach()
      totals[2] += (dones.to(device=device) != 0).sum()
      totals[3] += (predicted - target).square().mean() * n
      sample_count += n
      self.policy.predictor.train()
      for _ in range(self.epochs):
        order = torch.randperm(n, device=device)
        for indices in order.split(self.minibatch_size):
          estimate = self.policy.predictor(history[indices])
          loss = F.mse_loss(estimate, target[indices])
          self.optimizer.zero_grad(set_to_none=True)
          loss.backward()
          nn.utils.clip_grad_norm_(self.policy.predictor.parameters(), self.max_grad_norm)
          self.optimizer.step()
          totals[0] += loss.detach() * indices.numel()
          update_samples += indices.numel()
      self.total_steps += n
    # One device-to-host transfer per iteration, not per metric/minibatch/step.
    values = totals.detach().cpu().tolist()
    if not all(math.isfinite(x) for x in values):
      raise RuntimeError("nonfinite Stage 2 loss/reward; retry with --validate_tensors")
    return {
        "loss": values[0] / update_samples,
        "mean_reward": values[1] / sample_count,
        "done_count": int(values[2]),
        "on_policy_latent_mse": values[3] / sample_count,
        "samples": sample_count,
        "total_steps": self.total_steps,
    }


def checkpoint_sha256(path):
  digest = hashlib.sha256()
  with open(path, "rb") as handle:
    for block in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def save_adaptation_checkpoint(path, policy, *, base_checkpoint, iteration, optimizer=None):
  """Save predictor plus exact portable Stage 1 identity; base lives in run/base."""
  path, base_checkpoint = Path(path), Path(base_checkpoint)
  relative_base = base_checkpoint.resolve().relative_to(path.parent.resolve())
  payload = {
      "format_version": 1,
      "adaptation_config": asdict(policy.config),
      "adaptation_state_dict": policy.predictor.state_dict(),
      "base_checkpoint": relative_base.as_posix(),
      "base_sha256": checkpoint_sha256(base_checkpoint),
      "action_convention": "raw_state+clipped_actions[-1,1]",
      "iteration": iteration,
  }
  if optimizer is not None:
    payload["optimizer_state_dict"] = optimizer.state_dict()
  temp = path.with_suffix(path.suffix + ".tmp")
  torch.save(payload, temp)
  temp.replace(path)


def resolve_adaptation_checkpoint(run_dir, checkpoint=None):
  run_dir = Path(run_dir)
  if checkpoint is None or str(checkpoint) in ("-1", "latest"):
    candidates = list(run_dir.glob("adaptation_*.pt"))
    if not candidates:
      raise FileNotFoundError(f"No adaptation_*.pt in {run_dir}")
    return max(candidates, key=lambda p: int(p.stem.rsplit("_", 1)[1]))
  checkpoint = str(checkpoint)
  path = Path(checkpoint)
  if checkpoint.isdigit():
    path = Path(f"adaptation_{checkpoint}.pt")
  return path if path.is_absolute() else run_dir / path


def load_adaptation_policy(run_dir, checkpoint=None, device="cpu", *, validate=False):
  """Load a portable Stage 2 run without constructing a runner or simulator.

  Returns a callable AdaptationPolicy with reset(dones), predictor, config,
  base_policy, and last_latent attributes. A fresh instance starts empty.
  """
  from rma_go1.rma_policy import load_stage1_policy

  run_dir = Path(run_dir).resolve()
  path = resolve_adaptation_checkpoint(run_dir, checkpoint)
  payload = torch.load(path, map_location=device, weights_only=True)
  if payload.get("format_version") != 1:
    raise ValueError("unsupported adaptation checkpoint format")
  if payload.get("action_convention") != "raw_state+clipped_actions[-1,1]":
    raise ValueError("adaptation checkpoint uses an incompatible action convention")
  base_path = (run_dir / payload["base_checkpoint"]).resolve()
  if not base_path.is_relative_to(run_dir):
    raise ValueError("bundled base checkpoint must be inside the adaptation run")
  if checkpoint_sha256(base_path) != payload["base_sha256"]:
    raise ValueError("Stage 1 checkpoint identity does not match the adaptation checkpoint")
  base, _, _ = load_stage1_policy(base_path.parent, checkpoint=str(base_path), device=device)
  config = AdaptationConfig(**payload["adaptation_config"])
  predictor = AdaptationNetwork(config).to(device)
  predictor.load_state_dict(payload["adaptation_state_dict"])
  policy = AdaptationPolicy(base, predictor, validate=validate)
  policy.checkpoint_path = str(path)
  policy.base_checkpoint_path = str(base_path)
  return policy
