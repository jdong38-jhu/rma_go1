"""Nuisance domain randomization for Go1RMA.

Adapted from mujoco_playground/_src/locomotion/go1/randomize.py (Apache 2.0).

These are small, *unobserved* perturbations that are sampled once per parallel
environment and kept fixed during training. They are NOT part of e_t.

Compared with the stock Go1 randomizer, two terms are removed because they
overlap with the privileged parameters e_t that Go1RMA controls explicitly:
  * floor friction U(0.4, 1.0)      -> replaced by e_t[0] (friction)
  * torso added mass U(-1, 1) kg    -> replaced by e_t[1] (payload)
"""

import jax
from mujoco import mjx

TORSO_BODY_ID = 1


def nuisance_randomize(model: mjx.Model, rng: jax.Array):
  """Returns a batched model and its in_axes, as expected by Brax wrappers."""

  @jax.vmap
  def rand_dynamics(rng):
    # Joint static friction: *U(0.9, 1.1).
    rng, key = jax.random.split(rng)
    frictionloss = model.dof_frictionloss[6:] * jax.random.uniform(
        key, shape=(12,), minval=0.9, maxval=1.1
    )
    dof_frictionloss = model.dof_frictionloss.at[6:].set(frictionloss)

    # Armature: *U(1.0, 1.05).
    rng, key = jax.random.split(rng)
    armature = model.dof_armature[6:] * jax.random.uniform(
        key, shape=(12,), minval=1.0, maxval=1.05
    )
    dof_armature = model.dof_armature.at[6:].set(armature)

    # Torso center-of-mass jitter: +U(-0.05, 0.05) m.
    rng, key = jax.random.split(rng)
    dpos = jax.random.uniform(key, (3,), minval=-0.05, maxval=0.05)
    body_ipos = model.body_ipos.at[TORSO_BODY_ID].set(
        model.body_ipos[TORSO_BODY_ID] + dpos
    )

    # All link masses: *U(0.9, 1.1).
    rng, key = jax.random.split(rng)
    dmass = jax.random.uniform(
        key, shape=(model.nbody,), minval=0.9, maxval=1.1
    )
    body_mass = model.body_mass * dmass

    # Default joint pose jitter: +U(-0.05, 0.05) rad.
    rng, key = jax.random.split(rng)
    qpos0 = model.qpos0.at[7:].add(
        jax.random.uniform(key, shape=(12,), minval=-0.05, maxval=0.05)
    )

    return body_ipos, body_mass, qpos0, dof_frictionloss, dof_armature

  body_ipos, body_mass, qpos0, dof_frictionloss, dof_armature = rand_dynamics(
      rng
  )

  in_axes = jax.tree_util.tree_map(lambda x: None, model)
  in_axes = in_axes.tree_replace({
      "body_ipos": 0,
      "body_mass": 0,
      "qpos0": 0,
      "dof_frictionloss": 0,
      "dof_armature": 0,
  })
  model = model.tree_replace({
      "body_ipos": body_ipos,
      "body_mass": body_mass,
      "qpos0": qpos0,
      "dof_frictionloss": dof_frictionloss,
      "dof_armature": dof_armature,
  })
  return model, in_axes
