"""Small CPU checks of the native RSL PPO integration, without robot physics."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from rma_go1.config import OBS_GROUPS, ppo_config, rma_stage1_config
from rma_go1.rma_policy import RMAActorCritic, load_stage1_policy, register_rma_policy


def sample_observations(num_envs=4):
  return TensorDict({
      "state": torch.randn(num_envs, 45),
      "privileged_state": torch.randn(num_envs, 120),
      "env_params": torch.rand(num_envs, 3) * 2 - 1,
  }, batch_size=[num_envs])


class TensorEnvironment:
  num_envs = 4
  num_actions = 12
  device = "cpu"

  def get_observations(self):
    return sample_observations(self.num_envs)


def tiny_config():
  cfg = rma_stage1_config().to_dict()
  cfg["policy"].update(actor_hidden_dims=[16], critic_hidden_dims=[16], encoder_hidden_dims=[16])
  cfg["num_steps_per_env"] = 4
  cfg["algorithm"].update(num_mini_batches=2, num_learning_epochs=2)
  return cfg


class RMAPolicyTests(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(9)
    register_rma_policy()

  def test_config_preserves_baseline_hyperparameters(self):
    baseline = ppo_config().to_dict()
    stage1 = rma_stage1_config().to_dict()
    self.assertEqual(stage1["algorithm"], baseline["algorithm"])
    for name in ("num_steps_per_env", "max_iterations", "empirical_normalization"):
      self.assertEqual(stage1[name], baseline[name])
    self.assertEqual(baseline["policy"]["class_name"], "ActorCritic")
    self.assertEqual(OBS_GROUPS["ppo"]["policy"], ["state"])

  def test_encoder_receives_fixed_normalized_parameters_unchanged(self):
    cfg = tiny_config()
    runner = OnPolicyRunner(TensorEnvironment(), cfg, device="cpu")
    policy = runner.alg.policy
    self.assertIsInstance(policy, RMAActorCritic)
    obs = sample_observations()
    obs["state"] = obs["state"] * 5 + 10
    policy.update_normalization(obs)
    self.assertEqual(policy.actor_obs_normalizer._mean.shape, (1, 45))
    self.assertEqual(policy.critic_obs_normalizer._mean.shape, (1, 123))
    seen = []
    hook = policy.encoder.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    policy.act(obs)
    hook.remove()
    torch.testing.assert_close(seen[0], obs["env_params"])
    manual = policy.actor(torch.cat((policy.actor_obs_normalizer(obs["state"]),
                                     policy.encoder(obs["env_params"])), dim=-1))
    torch.testing.assert_close(policy.act_inference(obs), manual)
    torch.testing.assert_close(policy.action_from_latent(obs["state"], policy.encode_params(obs["env_params"])), manual)

  def test_real_ppo_updates_encoder_and_policy_then_loads_exact_oracle(self):
    cfg = tiny_config()
    original_cfg = copy.deepcopy(cfg)
    runner = OnPolicyRunner(TensorEnvironment(), cfg, device="cpu")
    policy = runner.alg.policy
    before_encoder = [p.detach().clone() for p in policy.encoder.parameters()]
    before_actor = [p.detach().clone() for p in policy.actor.parameters()]
    obs = sample_observations()
    with torch.inference_mode():
      for _ in range(4):
        actions = runner.alg.act(obs)
        rewards = -((actions[:, :3] - obs["env_params"]) ** 2).sum(-1)
        obs = sample_observations()
        runner.alg.process_env_step(obs, rewards, torch.zeros(4, dtype=torch.bool), {})
      runner.alg.compute_returns(obs)
    stored = runner.alg.storage.observations
    self.assertEqual(set(stored.keys()), {"state", "env_params", "privileged_state"})
    losses = runner.alg.update()
    self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in losses.values()))
    self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before_encoder, policy.encoder.parameters())))
    self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before_actor, policy.actor.parameters())))
    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.encoder.parameters()))
    policy.eval()
    with torch.no_grad():
      expected = policy.act_inference(obs)
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder)
      (path / "run_config.json").write_text(json.dumps({"method": "rma_stage1", "train_config": original_cfg}))
      runner.logger_type = "tensorboard"
      runner.save(str(path / "model_0.pt"))
      frozen, run_config, checkpoint = load_stage1_policy(path)
      self.assertEqual(run_config["method"], "rma_stage1")
      self.assertTrue(checkpoint.endswith("model_0.pt"))
      self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
      self.assertFalse(frozen.training)
      torch.testing.assert_close(frozen.act_inference(obs), expected)
      old_mean = frozen.actor_obs_normalizer._mean.clone()
      frozen.update_normalization(sample_observations())
      torch.testing.assert_close(frozen.actor_obs_normalizer._mean, old_mean)
      # Different policy input conditions alter the latent, not state statistics.
      obs_zero = obs.clone()
      obs_zero["env_params"] = torch.zeros_like(obs_zero["env_params"])
      self.assertFalse(torch.allclose(frozen.act_inference(obs_zero), expected))


if __name__ == "__main__":
  unittest.main()
