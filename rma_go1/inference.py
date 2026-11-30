"""Load the appropriate policy for play and scenario evaluation."""

import json
from pathlib import Path
import re


def select_checkpoint(run_dir, prefix, iteration=-1):
  run_dir = Path(run_dir)
  if iteration >= 0:
    path = run_dir / f"{prefix}_{iteration}.pt"
    if not path.is_file():
      raise FileNotFoundError(path)
    return path
  pattern = re.compile(rf"{re.escape(prefix)}_(\d+)\.pt")
  files = [(int(m[1]), p) for p in run_dir.glob(f"{prefix}_*.pt")
           if (m := pattern.fullmatch(p.name))]
  if not files:
    raise FileNotFoundError(f"No {prefix}_<iteration>.pt checkpoint in {run_dir}")
  return max(files)[1]


def load_policy(run_dir, env, device, device_rank, iteration=-1):
  run_dir = Path(run_dir).resolve()
  config = json.loads((run_dir / "run_config.json").read_text())
  method = config["method"]
  checkpoint = select_checkpoint(run_dir, "adaptation" if method == "rma" else "model", iteration)
  if method == "rma_stage1":
    from rma_go1.rma_policy import load_stage1_policy
    actor, _, _ = load_stage1_policy(run_dir, checkpoint=checkpoint, device=device)
    policy = actor.act_inference
  elif method == "rma":
    from rma_go1.adaptation import load_adaptation_policy
    policy = load_adaptation_policy(run_dir, checkpoint=checkpoint, device=device)
  elif method in ("ppo", "oracle"):
    from rsl_rl.runners import OnPolicyRunner
    from rma_go1.wrapper import RSLRLWrapper
    dummy = RSLRLWrapper(env, 1, 0, env._config.episode_length, 1, device_rank=device_rank)
    runner = OnPolicyRunner(dummy, config["train_config"], log_dir=None, device=device)
    runner.load(str(checkpoint), load_optimizer=False, map_location=device)
    policy = runner.get_inference_policy(device=device)
  else:
    raise ValueError(f"Unrecognized method {method!r} in {run_dir}")
  return policy, config, str(checkpoint)
