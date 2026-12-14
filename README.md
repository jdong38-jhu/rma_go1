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

## Kailai's two-stage RMA training

### Trained checkpoints for seeds 1–5

[Download or browse the five paired runs](checkpoints/rma/). Each seed has
2,000 Stage 1 PPO updates and 1,000 Stage 2 adaptation updates. The Stage 1
file is named `model_1999.pt` because indexing starts at zero. Stage 2 saves
`adaptation_1000.pt` and a matching copy of the Stage 1 policy in `base/`.
Keep the entire Stage 2 directory together when moving a model.

| Seed | Privileged policy | RMA policy |
|---|---|---|
| 1 | [Stage 1](checkpoints/rma/seed-1/stage1/) | [Stage 2](checkpoints/rma/seed-1/stage2/) |
| 2 | [Stage 1](checkpoints/rma/seed-2/stage1/) | [Stage 2](checkpoints/rma/seed-2/stage2/) |
| 3 | [Stage 1](checkpoints/rma/seed-3/stage1/) | [Stage 2](checkpoints/rma/seed-3/stage2/) |
| 4 | [Stage 1](checkpoints/rma/seed-4/stage1/) | [Stage 2](checkpoints/rma/seed-4/stage2/) |
| 5 | [Stage 1](checkpoints/rma/seed-5/stage1/) | [Stage 2](checkpoints/rma/seed-5/stage2/) |

Seed 1 resumed after 1,250 updates with a simulator reset and completed
750 more updates on an H100. Seeds 2–5 ran continuously on T4 GPUs.
These are independent single-predictor policies. The five-seed comparison
against PPO is still pending.

To compare both stages across all seeds, run this from the repository root
after environment setup. The CSV includes the training seed and method.

```bash
RUNS=$(printf '%s,' checkpoints/rma/seed-[1-5]/stage[12])
.venv/bin/python scripts/evaluate.py --runs "${RUNS%,}"
```

To verify the ten final weights, run
`(cd checkpoints/rma && shasum -a 256 -c SHA256SUMS)`.

### Training and evaluation

Use the same locked environment as the baseline. On Linux/NVIDIA run
`uv --no-config sync --locked --extra cuda`. For a CPU integration check on
macOS/arm64 use `uv --no-config sync --locked`. After sync, the commands below
use the project interpreter directly so the selected extras stay installed.

**1. Train the privileged base policy.** Use the same environment, curriculum,
PPO settings and training budget as the team's baseline:

```bash
SEED=1
.venv/bin/python scripts/train.py --method rma_stage1 --seed "$SEED" --num_envs 8192 --max_iterations 2000
```

The encoder maps the **three already normalized** dynamics values to an
8-dimensional latent. The actor takes the 45-D state (with Stage 1 running
normalization) and this latent, then emits 12 joint commands. The critic uses
the team's 120-D privileged state plus the three parameters. PPO updates both
the encoder and actor. The environment supplies the training ranges
`[0.25, 1.25]` for friction, `[0, 5]` kg for added trunk mass and `[0.7, 1.1]`
for motor strength. The wrapper refreshes the parameter label after auto-reset
from the values applied by the next physics step.

**2. Train the adaptation network.** Set the run directory below to the Stage 1
run printed by the training script. Check walking and velocity tracking before
using it for a main experiment.

```bash
STAGE1='runs/REPLACE_WITH_STAGE1_RUN'
.venv/bin/python scripts/train_adaptation.py --base_run "$STAGE1" --seed "$SEED" --num_envs 8192 --max_iterations 1000
```

At each control step the predictor estimates the latent from the **preceding
25 pairs** of robot observations and actions (0.5 s at 50 Hz). Actions in the
history are clipped to the same [-1, 1] commands applied by the simulator.
The frozen actor uses the predicted latent to choose its next action. Only the
predictor learns from the squared error against the frozen encoder's latent.
History resets per robot at episode boundaries. Stage 2 defaults to sampling
the full training range with the Stage 1 nuisance randomization setting. It
saves a copy of the exact teacher checkpoint and its configuration under
`base/` alongside `adaptation_<iteration>.pt`.

**3. Compare the same walking policy with true and predicted latents.** Use
the teacher bundled in this specific Stage 2 run as the true-latent oracle.
The teammate's original `--method oracle` is a separate comparison that feeds
the three parameters directly into a separately trained actor.

```bash
ADAPTED='checkpoints/rma/seed-1/stage2'
.venv/bin/python scripts/evaluate.py --runs "$ADAPTED/base,$ADAPTED"
.venv/bin/python scripts/play.py --run "$ADAPTED" --params 0.8,0,1.0 \
    --params2 0.25,4.5,0.7 --change_at 5
```

For a quick comparison use `--scenario chg_payload_add --num_envs 2` on
`evaluate.py`. A short integration test can start with `--num_envs 2
--num_steps_per_env 4 --num_mini_batches 1 --max_iterations 1` on Stage 1
and `--num_envs 2 --steps_per_iteration 4 --minibatch_size 2 --max_iterations
1` on Stage 2. Train and evaluate the full policies before drawing conclusions
about falls, tracking, or recovery. Run the code and real simulator interface
tests with `.venv/bin/python -m unittest discover -s tests`.

For ensemble experiments, reuse the same Stage 1 checkpoint across predictors.
The Stage 2 loader checks its SHA-256 and exposes the trained predictor and
base actor. This branch implements the single-predictor RMA comparison.
