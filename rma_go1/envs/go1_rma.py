"""Go1 velocity-tracking environment with privileged dynamics parameters e_t.

Built on mujoco_playground's Go1 Joystick task (playground==0.2.0, rss2025/).

Changes w.r.t. the stock Joystick environment
---------------------------------------------
1. Policy observation `state` is 45-dim: the noisy base linear velocity (3) is
   removed, matching the proprioceptive o_t in the proposal / RMA.
2. Privileged parameters e_t = (friction, payload, motor_strength):
     friction        floor sliding friction coefficient (floor geom has
                     priority=1, so this value is used for every foot contact)
     payload         extra mass [kg] added to the trunk
     motor_strength  scale on Kp and on the actuator torque limits
   Raw values live in state.info["env_params_raw"]; the observation
   obs["env_params"] is normalised with the *fixed training range* to [-1, 1]
   (out-of-range values fall outside [-1, 1]).
3. e_t can change within an episode: after every physics step, with
   probability `dyn_config.resample_prob` the whole vector is re-sampled
   (also on a fall). The new values are used from the next physics step on,
   and obs["env_params"] at time t always shows the values that the next
   action will experience.
4. The un-clipped reward is logged (metrics/info "reward_unclipped"); the
   training reward is still clipped at 0 exactly as in the stock task.
5. Eval helpers: `set_env_params`, `set_command`; info["base_linvel"] holds
   the true base linear velocity in the body frame.

Requires impl="jax" (per-step model edits via tree_replace).
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import joystick

PARAM_NAMES = ("friction", "payload", "motor_strength")
NUM_PARAMS = len(PARAM_NAMES)
STATE_DIM = 45  # stock 48 minus noisy linvel (3)


def default_config() -> config_dict.ConfigDict:
  cfg = joystick.default_config()
  cfg.impl = "jax"
  # Keep the noisy base linear velocity in the policy obs (48-dim state).
  # Off by default to match the proposal's o_t; used for ablations.
  cfg.include_base_linvel = False
  cfg.dyn_config = config_dict.create(
      # Training ranges. Also define the [-1, 1] normalisation of e_t.
      friction_range=[0.25, 1.25],
      payload_range=[0.0, 5.0],  # kg
      motor_strength_range=[0.7, 1.1],
      # Per-step probability of re-sampling the whole e_t vector
      # (0.004 at 50 Hz -> on average every 5 s, as in RMA).
      resample_prob=0.004,
      resample_on_fall=True,
      # Performance-gated curriculum (per environment). The sampling range is
      # the full training range shrunk towards the nominal values (friction
      # 0.6, payload 0, strength 1.0) by a level in [0, 1]. Each env tracks an
      # EMA (time constant ~5 s) of its velocity-tracking reward (in [0, 1];
      # standing still gives ~0.32, walking ~0.9). The level rises while the
      # EMA > curriculum_up and falls while it < curriculum_down; going from
      # 0 to 1 takes curriculum_ramp_steps env steps of good tracking
      # (20 steps per PPO iteration -> 8000 = 400 iterations).
      # curriculum=False: full range from the start (use for evaluation).
      curriculum=True,
      curriculum_ramp_steps=8000,
      curriculum_up=0.75,
      curriculum_down=0.5,
      curriculum_ema_steps=250,
  )
  return cfg


class Go1RMA(joystick.Joystick):
  """Go1 joystick task with privileged, time-varying dynamics e_t."""

  def __init__(
      self,
      task: str = "flat_terrain",
      config: Optional[config_dict.ConfigDict] = None,
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    if config is None:
      config = default_config()
    # registry.load() normally triggers this download; we construct the env
    # directly, so make sure the Go1 meshes from MuJoCo Menagerie exist.
    mjx_env.ensure_menagerie_exists()
    super().__init__(task=task, config=config, config_overrides=config_overrides)
    if self._config.impl != "jax":
      raise ValueError(
          "Go1RMA edits the model every step and requires impl='jax', got"
          f" {self._config.impl!r}."
      )

    d = self._config.dyn_config
    self._param_low = jp.array(
        [d.friction_range[0], d.payload_range[0], d.motor_strength_range[0]]
    )
    self._param_high = jp.array(
        [d.friction_range[1], d.payload_range[1], d.motor_strength_range[1]]
    )
    self._nominal_params = jp.array(
        [float(self._mj_model.geom_friction[self._floor_geom_id, 0]), 0.0, 1.0]
    )

  # ---------------------------------------------------------------------------
  # e_t utilities
  # ---------------------------------------------------------------------------

  @property
  def param_low(self) -> jax.Array:
    return self._param_low

  @property
  def param_high(self) -> jax.Array:
    return self._param_high

  def _update_curriculum(self, info: dict[str, Any], tracking: jax.Array):
    """Updates the per-env tracking EMA and curriculum level in place."""
    d = self._config.dyn_config
    if not d.curriculum:
      return
    # Only judge steps with a real walking command: with |v_cmd| ~ 0, standing
    # still tracks perfectly and would raise the level spuriously.
    moving = jp.linalg.norm(info["command"][:2]) > 0.3
    ema = info["track_ema"] + moving * (tracking - info["track_ema"]) / d.curriculum_ema_steps
    rate = moving / d.curriculum_ramp_steps
    delta = rate * (ema > d.curriculum_up) - rate * (ema < d.curriculum_down)
    info["track_ema"] = ema
    info["curriculum_level"] = jp.clip(info["curriculum_level"] + delta, 0.0, 1.0)

  def sample_params(self, rng: jax.Array, level: jax.Array = 1.0) -> jax.Array:
    """Samples e_t from the training range shrunk towards nominal by `level`."""
    low = self._nominal_params + level * (self._param_low - self._nominal_params)
    high = self._nominal_params + level * (self._param_high - self._nominal_params)
    return jax.random.uniform(rng, (NUM_PARAMS,), minval=low, maxval=high)

  def normalize_params(self, params_raw: jax.Array) -> jax.Array:
    """Fixed affine map of the training range onto [-1, 1]."""
    return (
        2.0 * (params_raw - self._param_low) / (self._param_high - self._param_low)
        - 1.0
    )

  def apply_params(self, model: mjx.Model, params_raw: jax.Array) -> mjx.Model:
    """Returns `model` with friction / payload / motor strength applied.

    `model` is the (possibly nuisance-randomised) base model; the edit is
    never stored, so it does not accumulate across steps.
    """
    friction, payload, strength = params_raw[0], params_raw[1], params_raw[2]
    geom_friction = model.geom_friction.at[self._floor_geom_id, 0].set(friction)
    body_mass = model.body_mass.at[self._torso_body_id].add(payload)
    # Position actuator: force = gain*ctrl + bias1*qpos (+ bias2*qvel = 0 here).
    # Scaling gain, bias1 and the force limits scales the produced torque.
    gainprm = model.actuator_gainprm.at[:, 0].multiply(strength)
    biasprm = model.actuator_biasprm.at[:, 1].multiply(strength)
    forcerange = model.actuator_forcerange * strength
    return model.tree_replace({
        "geom_friction": geom_friction,
        "body_mass": body_mass,
        "actuator_gainprm": gainprm,
        "actuator_biasprm": biasprm,
        "actuator_forcerange": forcerange,
    })

  # ---------------------------------------------------------------------------
  # Eval helpers (use with dyn_config.resample_prob = 0)
  # ---------------------------------------------------------------------------

  def set_env_params(
      self, state: mjx_env.State, params_raw: jax.Array
  ) -> mjx_env.State:
    """Overrides e_t (raw units) from the next step on; updates obs too."""
    params_raw = jp.asarray(params_raw, dtype=jp.float32)
    info = dict(state.info)
    info["env_params_raw"] = jp.broadcast_to(
        params_raw, state.info["env_params_raw"].shape
    )
    obs = dict(state.obs)
    obs["env_params"] = self.normalize_params(info["env_params_raw"])
    return state.replace(info=info, obs=obs)  # pyrefly: ignore[missing-attribute]

  def set_command(self, state: mjx_env.State, command: jax.Array) -> mjx_env.State:
    """Fixes the velocity command (vx, vy, wz); disables re-sampling."""
    command = jp.asarray(command, dtype=jp.float32)
    info = dict(state.info)
    info["command"] = jp.broadcast_to(command, state.info["command"].shape)
    info["steps_until_next_cmd"] = jp.full_like(
        state.info["steps_until_next_cmd"], jp.iinfo(jp.int32).max // 2
    )
    # The current policy takes its first evaluation action before env.step().
    # Update the observed command too, preserving the existing sensor noise.
    obs = dict(state.obs)
    obs["state"] = obs["state"].at[..., -3:].set(info["command"])
    width = obs["state"].shape[-1]
    obs["privileged_state"] = obs["privileged_state"].at[..., width-3:width].set(info["command"])
    return state.replace(info=info, obs=obs)  # pyrefly: ignore[missing-attribute]

  # ---------------------------------------------------------------------------
  # MjxEnv API
  # ---------------------------------------------------------------------------

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, param_key = jax.random.split(rng)
    state = super().reset(rng)
    # info persists across auto-resets (playground only resets data/obs),
    # so the curriculum state lives for the whole training run.
    curriculum = self._config.dyn_config.curriculum
    state.info["curriculum_level"] = jp.zeros(()) if curriculum else jp.ones(())
    state.info["track_ema"] = jp.zeros(())
    state.info["env_params_raw"] = self.sample_params(
        param_key, state.info["curriculum_level"]
    )
    state.info["base_linvel"] = self.get_local_linvel(state.data)
    state.info["reward_unclipped"] = jp.zeros(())
    state.metrics["reward_unclipped"] = jp.zeros(())
    for i, name in enumerate(PARAM_NAMES):
      state.metrics[f"env_params/{name}"] = state.info["env_params_raw"][i]
    state.metrics["env_params/curriculum_level"] = state.info["curriculum_level"]
    state.metrics["env_params/track_ema"] = state.info["track_ema"]
    obs = self._get_obs(state.data, state.info)
    return state.replace(obs=obs)  # pyrefly: ignore[missing-attribute]

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    # Same as joystick.Joystick.step, except for the lines marked [RMA].
    if self._config.pert_config.enable:
      state = self._maybe_apply_perturbation(state)

    model = self.apply_params(self.mjx_model, state.info["env_params_raw"])  # [RMA]
    motor_targets = self._default_pose + action * self._config.action_scale
    data = mjx_env.step(model, state.data, motor_targets, self.n_substeps)  # [RMA]

    contact = jp.array([
        data.sensordata[self._mj_model.sensor_adr[sensorid]] > 0
        for sensorid in self._feet_floor_found_sensor
    ])
    contact_filt = contact | state.info["last_contact"]
    first_contact = (state.info["feet_air_time"] > 0.0) * contact_filt
    state.info["feet_air_time"] += self.dt
    p_f = data.site_xpos[self._feet_site_id]
    p_fz = p_f[..., -1]
    state.info["swing_peak"] = jp.maximum(state.info["swing_peak"], p_fz)

    done = self._get_termination(data)

    # [RMA] Possibly re-sample e_t; takes effect from the next physics step.
    d = self._config.dyn_config
    level = state.info["curriculum_level"]
    state.info["rng"], resample_key, param_key = jax.random.split(
        state.info["rng"], 3
    )
    resample = jax.random.uniform(resample_key) < d.resample_prob
    if d.resample_on_fall:
      resample = resample | done
    state.info["env_params_raw"] = jp.where(
        resample,
        self.sample_params(param_key, level),
        state.info["env_params_raw"],
    )

    obs = self._get_obs(data, state.info)

    rewards = self._get_reward(
        data, action, state.info, state.metrics, done, first_contact, contact
    )
    self._update_curriculum(state.info, rewards["tracking_lin_vel"])  # [RMA]
    rewards = {
        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()
    }
    reward_unclipped = sum(rewards.values()) * self.dt  # [RMA]
    reward = jp.clip(reward_unclipped, 0.0, 10000.0)

    state.info["last_last_act"] = state.info["last_act"]
    state.info["last_act"] = action
    state.info["steps_until_next_cmd"] -= 1
    state.info["rng"], key1, key2 = jax.random.split(state.info["rng"], 3)
    state.info["command"] = jp.where(
        state.info["steps_until_next_cmd"] <= 0,
        self.sample_command(key1, state.info["command"]),
        state.info["command"],
    )
    state.info["steps_until_next_cmd"] = jp.where(
        done | (state.info["steps_until_next_cmd"] <= 0),
        jp.round(jax.random.exponential(key2) * 5.0 / self.dt).astype(jp.int32),
        state.info["steps_until_next_cmd"],
    )
    state.info["feet_air_time"] *= ~contact
    state.info["last_contact"] = contact
    state.info["swing_peak"] *= ~contact
    state.info["base_linvel"] = self.get_local_linvel(data)  # [RMA]
    state.info["reward_unclipped"] = reward_unclipped  # [RMA]
    for k, v in rewards.items():
      state.metrics[f"reward/{k}"] = v
    state.metrics["swing_peak"] = jp.mean(state.info["swing_peak"])
    state.metrics["reward_unclipped"] = reward_unclipped  # [RMA]
    for i, name in enumerate(PARAM_NAMES):  # [RMA]
      state.metrics[f"env_params/{name}"] = state.info["env_params_raw"][i]
    state.metrics["env_params/curriculum_level"] = state.info["curriculum_level"]  # [RMA]
    state.metrics["env_params/track_ema"] = state.info["track_ema"]  # [RMA]

    done = done.astype(reward.dtype)
    state = state.replace(  # pyrefly: ignore[missing-attribute]
        data=data, obs=obs, reward=reward, done=done
    )
    return state

  def _get_obs(
      self, data: mjx.Data, info: dict[str, Any]
  ) -> Dict[str, jax.Array]:
    stock = super()._get_obs(data, info)
    # stock["state"] = [noisy_linvel(3), gyro(3), gravity(3), q(12), qd(12),
    #                   last_act(12), command(3)] -> drop the first 3 entries.
    if self._config.include_base_linvel:
      state = stock["state"]
    else:
      state = stock["state"][3:]
    privileged_state = jp.concatenate([state, stock["privileged_state"][48:]])
    params_raw = info.get("env_params_raw", self._nominal_params)
    return {
        "state": state,
        "privileged_state": privileged_state,
        "env_params": self.normalize_params(params_raw),
    }
