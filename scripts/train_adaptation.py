"""Train RMA adaptation on fresh Go1 rollouts with a frozen Stage 1 policy.

Example:
  uv run python scripts/train_adaptation.py --base_run runs/<rma_stage1_run>

Small real-environment smoke test:
  uv run python scripts/train_adaptation.py --base_run runs/<rma_stage1_run> \
      --num_envs 2 --max_iterations 1 --steps_per_iteration 1 --minibatch_size 2

This trains adaptation, not the walking policy. The output bundles an exact
copy of the Stage 1 checkpoint/config so evaluation remains portable.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import time

# JAX and PyTorch share the GPU. Set before either simulator backend imports.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_triton_gemm_any=True"


def parse_args(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--base_run", required=True, help="Completed rma_stage1 run directory.")
  parser.add_argument("--checkpoint", default=None, help="Stage 1 iteration or checkpoint path; latest by default.")
  parser.add_argument("--num_envs", type=int, default=8192)
  parser.add_argument("--max_iterations", type=int, default=1000)
  parser.add_argument("--steps_per_iteration", type=int, default=20)
  parser.add_argument("--minibatch_size", type=int, default=1024)
  parser.add_argument("--epochs", type=int, default=1)
  parser.add_argument("--learning_rate", type=float, default=5e-4)
  parser.add_argument("--channels", type=int, default=32)
  parser.add_argument("--seed", type=int, default=1)
  parser.add_argument("--device", default=None, help="Defaults to cuda:0 when available, otherwise cpu.")
  parser.add_argument("--logdir", default="runs")
  parser.add_argument("--suffix", default=None)
  parser.add_argument("--save_interval", type=int, default=50)
  parser.add_argument("--log_interval", type=int, default=10)
  parser.add_argument("--no_nuisance_dr", action="store_true")
  parser.add_argument("--env_overrides", default=None, help="JSON environment overrides applied after the base config.")
  parser.add_argument("--validate_tensors", action="store_true", help="Extra finite/binary checks; synchronizes GPU.")
  args = parser.parse_args(argv)
  for name in ("num_envs", "max_iterations", "steps_per_iteration", "minibatch_size", "epochs", "channels", "save_interval", "log_interval"):
    if getattr(args, name) < 1:
      parser.error(f"--{name} must be positive")
  return args


def main(argv=None):
  args = parse_args(argv)
  import torch

  from rma_go1.adaptation import (
      AdaptationConfig, AdaptationNetwork, AdaptationPolicy,
      StreamingStage2Trainer, checkpoint_sha256, save_adaptation_checkpoint,
  )
  from rma_go1.envs import Go1RMA, default_config, nuisance_randomize
  from rma_go1.rma_policy import load_stage1_policy
  from rma_go1.wrapper import RSLRLWrapper

  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  device_rank = torch.device(device).index or 0 if device.startswith("cuda") else None
  torch.manual_seed(args.seed)
  checkpoint = args.checkpoint
  if checkpoint is not None:
    if checkpoint in ("-1", "latest"):
      checkpoint = None
    elif checkpoint.isdigit():
      checkpoint = f"model_{checkpoint}.pt"
  base, base_run_cfg, base_checkpoint = load_stage1_policy(
      args.base_run, checkpoint=checkpoint, device=device,
  )
  if (base.state_dim, base.action_dim) != (45, 12):
    raise ValueError("This project uses 45-D proprioception and 12 joint commands; retrain Stage 1 with that interface")

  cfg = default_config()
  cfg.update(base_run_cfg["env_config"])
  # Train the predictor across the full training ranges once the teacher is
  # fixed. The teacher checkpoint and its learned normalizer remain unchanged.
  overrides = {"dyn_config.curriculum": False}
  if args.env_overrides:
    overrides.update(json.loads(args.env_overrides))
  env = Go1RMA(config=cfg, config_overrides=overrides)
  config = AdaptationConfig(
      control_dt=float(env.dt), state_dim=base.state_dim,
      action_dim=base.action_dim, latent_dim=base.latent_dim, channels=args.channels,
  )
  nuisance_dr = bool(base_run_cfg.get("nuisance_dr", True)) and not args.no_nuisance_dr
  vec_env = RSLRLWrapper(
      env, args.num_envs, args.seed, env._config.episode_length, 1,
      randomization_fn=nuisance_randomize if nuisance_dr else None,
      device_rank=device_rank, log_metrics=False,
  )
  predictor = AdaptationNetwork(config).to(device)
  policy = AdaptationPolicy(base, predictor, validate=args.validate_tensors)
  trainer = StreamingStage2Trainer(
      policy, vec_env, learning_rate=args.learning_rate,
      minibatch_size=args.minibatch_size, epochs=args.epochs,
  )

  stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
  run_name = f"{stamp}-rma-s{args.seed}"
  if args.suffix:
    run_name += f"-{args.suffix}"
  run_dir = Path(args.logdir).resolve() / run_name
  base_dir = run_dir / "base"
  base_dir.mkdir(parents=True, exist_ok=False)
  bundled_base = base_dir / Path(base_checkpoint).name
  shutil.copy2(base_checkpoint, bundled_base)
  with open(base_dir / "run_config.json", "w", encoding="utf-8") as handle:
    json.dump(base_run_cfg, handle, indent=2)
  run_cfg = {
      "method": "rma", "stage": 2, "seed": args.seed, "num_envs": args.num_envs,
      "nuisance_dr": nuisance_dr,
      "env_config": env._config.to_dict(), "env_overrides": overrides,
      "train_config": base_run_cfg["train_config"],
      "base_run": "base", "base_checkpoint": f"base/{bundled_base.name}",
      "base_sha256": checkpoint_sha256(bundled_base),
      "base_run_config": base_run_cfg,
      "adaptation_config": {
          "control_dt": config.control_dt, "history_seconds": config.history_seconds,
          "history_steps": config.history_steps, "state_dim": config.state_dim,
          "action_dim": config.action_dim, "latent_dim": config.latent_dim,
          "channels": config.channels,
      },
      "adaptation_training": vars(args),
      "action_convention": "raw_state+clipped_actions[-1,1]",
  }
  with open(run_dir / "run_config.json", "w", encoding="utf-8") as handle:
    json.dump(run_cfg, handle, indent=2)
  print(f"Run: {run_dir}\nFrozen base: {base_checkpoint}\nDevice: {device}")
  print(f"History: {config.history_steps} x {config.state_dim + config.action_dim} ({config.history_seconds:g}s at dt={config.control_dt:g})")
  started = time.monotonic()
  with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as handle:
    for iteration in range(1, args.max_iterations + 1):
      metrics = trainer.train_iteration(args.steps_per_iteration)
      metrics.update(iteration=iteration, elapsed_seconds=time.monotonic() - started)
      handle.write(json.dumps(metrics) + "\n")
      handle.flush()
      if iteration == 1 or iteration % args.log_interval == 0 or iteration == args.max_iterations:
        print(json.dumps(metrics), flush=True)
      if iteration % args.save_interval == 0 or iteration == args.max_iterations:
        save_adaptation_checkpoint(
            run_dir / f"adaptation_{iteration}.pt", policy,
            base_checkpoint=bundled_base, iteration=iteration, optimizer=trainer.optimizer,
        )
  print(f"Done. Portable Stage 2 run: {run_dir}")


if __name__ == "__main__":
  main()
