"""Stage 2 data-flow tests; fake physics never substitutes for training Go1."""

from dataclasses import replace
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from rma_go1.adaptation import (
    AdaptationConfig, AdaptationNetwork, AdaptationPolicy,
    StreamingStage2Trainer, load_adaptation_policy, save_adaptation_checkpoint,
)


class TinyBase(nn.Module):
  state_dim, action_dim, latent_dim, privileged_dim = 45, 12, 2, 3

  def __init__(self):
    super().__init__()
    self.encoder = nn.Linear(3, 2, bias=False)
    self.actor_obs_normalizer = nn.BatchNorm1d(45, affine=False)
    self.actor = nn.Linear(47, 12, bias=False)
    self.normalized_inputs = []
    with torch.no_grad():
      self.encoder.weight.copy_(torch.tensor([[1., 0., 0.], [0., 1., 0.]]))
      self.actor.weight.zero_()
      self.actor.weight[:, 45] = 2.
      self.actor_obs_normalizer.running_mean.fill_(10.)
      self.actor_obs_normalizer.running_var.fill_(4.)

  def encode_params(self, params):
    return self.encoder(params)

  def action_from_latent(self, raw_state, latent):
    state = self.actor_obs_normalizer(raw_state)
    self.normalized_inputs.append(state.detach().clone())
    return self.actor(torch.cat((state, latent), -1))


class ConstantPredictor(nn.Module):
  def __init__(self, config, value=0.25):
    super().__init__()
    self.config = config
    self.value = nn.Parameter(torch.full((config.latent_dim,), value))
    self.seen = []

  def forward(self, history):
    self.seen.append(history.detach().clone())
    return self.value.expand(history.shape[0], -1)


class RecordingEnv:
  def __init__(self):
    self.state = torch.zeros(2, 45)
    self.state[:, 0] = torch.tensor([1., 2.])
    self.params = torch.zeros(2, 3)
    self.steps, self.actions = 0, []

  def get_observations(self):
    return {"state": self.state, "env_params": self.params}

  def step(self, actions):
    assert actions.shape == (2, 12)
    assert torch.all((actions >= -1) & (actions <= 1))
    self.actions.append(actions.detach().clone())
    self.steps += 1
    self.state.add_(1)
    dones = torch.tensor([float(self.steps == 1), 0.])
    if dones[0]:
      self.state[0] = 20.
    return self.get_observations(), torch.ones(2), dones, {}


def config():
  return AdaptationConfig(control_dt=0.02, latent_dim=2, channels=4)


class AdaptationTests(unittest.TestCase):

  def test_exact_go1_history_window_and_shape(self):
    cfg = config()
    self.assertEqual(cfg.history_steps, 25)
    network = AdaptationNetwork(cfg)
    self.assertEqual(network(torch.zeros(2, 25, 57)).shape, (2, 2))
    with self.assertRaisesRegex(ValueError, "integer multiple"):
      replace(cfg, control_dt=0.03)
    with self.assertRaisesRegex(ValueError, "history must have shape"):
      network(torch.zeros(2, 50, 57))

  def test_clipped_action_raw_history_chronology_and_per_environment_reset(self):
    base = TinyBase()
    policy = AdaptationPolicy(base, ConstantPredictor(config(), value=3.))
    env = RecordingEnv()
    observations = env.get_observations()
    actions, history0, _ = policy.act_with_history(observations)
    torch.testing.assert_close(actions, torch.ones(2, 12))
    self.assertEqual(torch.count_nonzero(history0), 0)
    observations, _, dones, _ = env.step(actions)
    policy.reset(dones)  # Native float 0/1 masks are supported.
    _, history1, _ = policy.act_with_history(observations)
    self.assertEqual(torch.count_nonzero(history1[0]), 0)
    torch.testing.assert_close(history1[1, -1, :45], torch.tensor([2.] + [0.] * 44))
    torch.testing.assert_close(history1[1, -1, 45:], torch.ones(12))
    # The teacher normalizes state while the predictor sees the raw state.
    torch.testing.assert_close(base.normalized_inputs[0][1, 0], torch.tensor(-4.), atol=1e-4, rtol=0)
    policy.reset()
    _, reset_history, _ = policy.act_with_history(observations)
    self.assertEqual(torch.count_nonzero(reset_history), 0)

  def test_streaming_training_freezes_teacher_and_uses_current_predictions(self):
    base = TinyBase()
    before = {name: value.detach().clone() for name, value in base.state_dict().items()}
    predictor = ConstantPredictor(config())
    policy = AdaptationPolicy(base, predictor)
    env = RecordingEnv()
    trainer = StreamingStage2Trainer(policy, env, learning_rate=0.1, minibatch_size=1)
    metrics = trainer.train_iteration(2)
    self.assertEqual(metrics["samples"], 4)
    self.assertEqual(metrics["done_count"], 1)
    self.assertEqual(metrics["mean_reward"], 1.)
    # Action t+1 uses the predictor updated on step t's fresh histories.
    torch.testing.assert_close(env.actions[0], torch.full((2, 12), 0.5))
    self.assertFalse(torch.equal(env.actions[0], env.actions[1]))
    self.assertIsNotNone(predictor.value.grad)
    for name, value in base.state_dict().items():
      torch.testing.assert_close(value, before[name])
    self.assertTrue(all(not p.requires_grad and p.grad is None for p in base.parameters()))
    self.assertEqual(predictor.seen[0].shape, (2, 25, 57))
    self.assertFalse(predictor.seen[0].requires_grad)

  def test_debug_validation_rejects_nonbinary_done_and_nonfinite_state(self):
    policy = AdaptationPolicy(TinyBase(), ConstantPredictor(config()), validate=True)
    state = torch.zeros(2, 45)
    policy({"state": state})  # Inference deliberately needs no privileged key.
    with self.assertRaisesRegex(ValueError, "only 0/1"):
      policy.reset(torch.tensor([2., 0.]))
    state[0, 0] = float("nan")
    with self.assertRaisesRegex(ValueError, "nonfinite"):
      policy({"state": state})

  def test_checkpoint_is_portable_and_verifies_exact_base_identity(self):
    with tempfile.TemporaryDirectory() as temp_dir:
      run_dir = Path(temp_dir).resolve() / "portable_run"
      base_dir = run_dir / "base"
      base_dir.mkdir(parents=True)
      base_checkpoint = base_dir / "model_10.pt"
      base_checkpoint.write_bytes(b"exact frozen teacher bytes")
      (base_dir / "run_config.json").write_text("{}", encoding="utf-8")
      policy = AdaptationPolicy(TinyBase(), AdaptationNetwork(config()))
      calls = []

      def load_base(run_dir, checkpoint=None, device="cpu"):
        calls.append((run_dir, checkpoint))
        return TinyBase().to(device), {}, str(checkpoint)

      fake_module = SimpleNamespace(load_stage1_policy=load_base)
      # Replace only this module entry. Restoring the entire sys.modules dict
      # would unload lazily imported torch operators and break later tests.
      previous_module = sys.modules.get("rma_go1.rma_policy")
      sys.modules["rma_go1.rma_policy"] = fake_module
      try:
        save_adaptation_checkpoint(run_dir / "adaptation_1.pt", policy, base_checkpoint=base_checkpoint, iteration=1)
        loaded = load_adaptation_policy(run_dir)
        state = {"state": torch.zeros(2, 45)}
        torch.testing.assert_close(loaded(state), policy(state))
        self.assertEqual(calls[0][0], base_dir.resolve())
        self.assertEqual(calls[0][1], str(base_checkpoint.resolve()))
        payload = torch.load(run_dir / "adaptation_1.pt", weights_only=True)
        self.assertEqual(payload["base_checkpoint"], "base/model_10.pt")
        base_checkpoint.write_bytes(b"different teacher")
        with self.assertRaisesRegex(ValueError, "identity does not match"):
          load_adaptation_policy(run_dir)
      finally:
        if previous_module is None:
          sys.modules.pop("rma_go1.rma_policy", None)
        else:
          sys.modules["rma_go1.rma_policy"] = previous_module

  def test_dimension_mismatch_rejected_before_rollout(self):
    wrong = ConstantPredictor(replace(config(), state_dim=48))
    with self.assertRaisesRegex(ValueError, "dimensions do not match"):
      AdaptationPolicy(TinyBase(), wrong)


if __name__ == "__main__":
  unittest.main()
