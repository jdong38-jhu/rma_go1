"""PPO (RSL-RL 3.1.3) configuration and observation groups."""

from ml_collections import config_dict

# Which observation groups each network sees. Keys of the env obs dict:
#   state (45)            proprioceptive o_t
#   privileged_state (120) noiseless state, contacts, torques, ... (critic only)
#   env_params (3)        normalised e_t = (friction, payload, motor_strength)
OBS_GROUPS = {
    # Baseline: domain-randomised PPO, policy does not see e_t.
    "ppo": {"policy": ["state"], "critic": ["privileged_state", "env_params"]},
    "rma_stage1": {
        "policy": ["state", "env_params"],
        "critic": ["privileged_state", "env_params"],
    },
    # Direct-parameter comparison: policy sees true e_t without an encoder.
    "oracle": {
        "policy": ["state", "env_params"],
        "critic": ["privileged_state", "env_params"],
    },
}


def ppo_config() -> config_dict.ConfigDict:
  """PPO hyper-parameters aligned with the Brax PPO config that trains Go1.

  Stock RSL-RL settings (gamma=0.99, 4 mini-batches, 5 epochs, 24 steps/env)
  converge to a standing-still policy on Go1JoystickFlatTerrain; these values
  (verified on 2026-11-21, ~205M steps) learn to walk.
  """
  return config_dict.create(
      seed=1,
      runner_class_name="OnPolicyRunner",
      policy=config_dict.create(
          class_name="ActorCritic",
          init_noise_std=1.0,
          actor_hidden_dims=[512, 256, 128],
          critic_hidden_dims=[512, 256, 128],
          activation="elu",
      ),
      algorithm=config_dict.create(
          class_name="PPO",
          value_loss_coef=1.0,
          use_clipped_value_loss=True,
          clip_param=0.2,
          entropy_coef=0.001,
          num_learning_epochs=4,
          num_mini_batches=32,
          learning_rate=3.0e-4,
          schedule="fixed",
          gamma=0.97,
          lam=0.95,
          desired_kl=0.01,
          max_grad_norm=1.0,
      ),
      num_steps_per_env=20,
      max_iterations=1250,  # 1250 * 20 * 8192 envs ~= 205M steps
      empirical_normalization=True,
      save_interval=50,
      experiment_name="rma_go1",
      run_name="",
      obs_groups=OBS_GROUPS["ppo"],
  )


def rma_stage1_config() -> config_dict.ConfigDict:
  """Use the baseline PPO budget/settings with a jointly trained RMA encoder."""
  cfg = ppo_config()
  cfg.obs_groups = OBS_GROUPS["rma_stage1"]
  cfg.policy.class_name = "RMAActorCritic"
  cfg.policy.latent_dim = 8
  cfg.policy.encoder_hidden_dims = [256, 128]
  return cfg
