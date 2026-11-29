# rma_go1 — Uncertainty-aware RMA on Go1

RL course final project. Simulation: MuJoCo Playground (JAX/MJX, `rss2025/`
version). RL: RSL-RL 3.1.3 (PyTorch).

## Setup

Linux + NVIDIA GPU (tested: RTX 5070 Ti Laptop, driver 595, 2026-11-21).

```bash
conda deactivate                       # avoid conda's LD_LIBRARY_PATH
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is missing
git clone <this repo> rma_go1 && cd rma_go1
uv --no-config sync --extra cuda
uv --no-config run python -c "import jax; print(jax.devices())"   # -> CudaDevice
sudo apt install -y ffmpeg             # needed to write mp4 videos
```

The first run of any script downloads MuJoCo Menagerie (~2 min).

## Usage

```bash
# Feasibility check (b): e_t is observable, changes within an episode,
# and changes the physics.
uv --no-config run python scripts/check_env.py

# Train (≈205M steps, ≈18 min on the laptop GPU). Runs go to runs/<name>/.
uv --no-config run python scripts/train.py --method ppo    --seed 1
uv --no-config run python scripts/train.py --method oracle --seed 1
#   out of GPU memory -> --num_envs 4096 --max_iterations 2500

# Quantitative comparison on fixed scenarios (27 in-distribution e_t, 4 OOD,
# 4 abrupt changes; fall rate and |vx - cmd|). CSV saved in the first run dir.
uv --no-config run python scripts/evaluate.py --runs runs/<ppo_run>,runs/<oracle_run>

# TensorBoard
uv --no-config run tensorboard --logdir runs

# Roll out + metrics + video (runs/<name>/rollout_*.mp4)
uv --no-config run python scripts/play.py --run runs/<name>
uv --no-config run python scripts/play.py --run runs/<name> \
    --params 0.8,0,1.0 --params2 0.2,0,1.0 --change_at 5   # abrupt friction drop
```

## Environment interface (`rma_go1/envs/go1_rma.py`)

Observation dict:

| key | dim | content | used by |
|---|---|---|---|
| `state` | 45 | o_t: gyro 3, gravity 3, joint pos 12, joint vel 12, last action 12, command 3 (noisy; **no base linear velocity**) | policy |
| `privileged_state` | 120 | `state` + noiseless gyro/accel/gravity/linvel/angvel, joints, torques, contacts, foot vel, air time, push force | critic |
| `env_params` | 3 | normalised e_t | critic; oracle policy; RMA encoder |

e_t = (friction, payload, motor_strength):

| param | meaning | MJX implementation | train range |
|---|---|---|---|
| friction | floor sliding friction (floor geom has `priority=1`, so it is the contact value) | `geom_friction[floor, 0]` | U(0.25, 1.25) |
| payload | extra trunk mass [kg] | `body_mass[trunk] += m` | U(0, 5) |
| motor_strength | scale on produced torque | `actuator_gainprm[:,0]`, `actuator_biasprm[:,1]`, `actuator_forcerange` × s | U(0.7, 1.1) |

* Normalisation is a **fixed** affine map of the training range to [-1, 1];
  out-of-range values map outside [-1, 1].
* Raw values: `state.info["env_params_raw"]`.
* Within-episode change: after each physics step e_t is re-sampled with
  probability `dyn_config.resample_prob` (default 0.004 ≈ every 5 s) and on a
  fall. obs["env_params"] at time t equals the values the next action will see.
* Curriculum (training only, per environment, performance-gated): e_t is
  sampled from the full range shrunk towards nominal (0.6, 0 kg, 1.0) by a
  level in [0, 1]. The level rises while the env's velocity-tracking EMA is
  > 0.75 and falls while it is < 0.5 (0 -> 1 in 400 iterations of good
  tracking). Without it PPO converges to standing still; a fixed time-based
  schedule widened the range before the gait emerged (~iteration 300) and
  also failed. Logged as `env_params/curriculum_level` and `env_params/track_ema`.
  `play.py` always evaluates on the full range.
* Eval helpers: `env.set_env_params(state, raw)`, `env.set_command(state, cmd)`
  (set `dyn_config.resample_prob = 0` for fixed scenarios).
* Logged for evaluation: `info["base_linvel"]` (body frame), `info["command"]`,
  `info["reward_unclipped"]`. The training reward is clipped at 0 like the
  stock task, so a standing-still policy still gets a decent return —
  **evaluate with velocity tracking error, not return.**
* Small unobserved randomisation (link masses ×U(0.9,1.1), joint friction,
  armature, CoM ±5 cm, default pose ±0.05 rad) is applied per env
  (`rma_go1/envs/randomize.py`); disable with `--no_nuisance_dr`.
* Requires `impl="jax"` (per-step model edits).

## PPO config (`rma_go1/config.py`)

8192 envs, 20 steps/env, γ=0.97, λ=0.95, 4 epochs × 32 mini-batches,
lr 3e-4 (fixed), entropy 0.001, 1250 iterations. The stock RSL-RL settings
(γ=0.99, 5×4 updates, 24 steps) converge to standing still on this task.

Observation groups: `ppo` policy = `state`; `oracle` policy = `state + env_params`;
critic = `privileged_state + env_params` for both.

## Pinned versions (why)

* playground `rss2025/` @ `0ce4c2b` — Playground ≥1.0 (main) dropped Go1.
* brax @ `c860529` (GitHub) — PyPI 0.14.2 calls `jax.device_put_replicated`, removed in JAX ≥ 0.10.
* rsl-rl-lib 3.1.3 — ≥3.2 requires `env.cfg`; ≥4.0 changed the config format.
* MuJoCo Menagerie is downloaded by playground at commit `1b86ece5`.

## Layout

```
rma_go1/envs/go1_rma.py    Go1RMA environment (e_t, obs, resampling, eval helpers)
rma_go1/envs/randomize.py  small unobserved domain randomisation
rma_go1/config.py          PPO config + observation groups per method
rma_go1/wrapper.py         RSL-RL wrapper that forwards all obs groups
scripts/train.py           training
scripts/play.py            rollout, metrics, video
scripts/check_env.py       environment sanity checks
scripts/evaluate.py        batch evaluation on fixed / OOD / abrupt-change scenarios
```
