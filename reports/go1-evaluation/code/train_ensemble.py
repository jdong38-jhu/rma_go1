"""Train a five-member adaptation ensemble for the frozen seed-1 Go1 policy."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import zipfile

root = Path.cwd()
trainer = root / "scripts/train_adaptation.py"
if not trainer.is_file():
    sys.exit("Run from ~/rma_go1 inside Ubuntu.")
out = root / "results/step23_seed1_n256"
base = root / "checkpoints/rma/seed-1/stage2/base"
if not base.is_dir():
    sys.exit("Place the original seed-1 Stage 2 bundled base in " + str(base))
config = {"base_sha256": "44f203506e621b0d863e65543fa94821be8d66fbebf22fa0101e8a4ebbc3923e"}
if hashlib.sha256((base / "model_1999.pt").read_bytes()).hexdigest() != config["base_sha256"]:
    sys.exit("Seed-1 base checksum mismatch.")
out.mkdir(parents=True, exist_ok=True)

env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
members = []
for seed in range(23011, 23016):
    folder = out / f"member_{seed}"
    completed = sorted(folder.glob("*/adaptation_1000.pt"))
    if not completed:
        print(f"Training member {seed-23010}/5 with seed {seed}", flush=True)
        subprocess.run([sys.executable, "-u", str(trainer), "--base_run", str(base),
                        "--seed", str(seed), "--num_envs", "256", "--max_iterations", "1000",
                        "--steps_per_iteration", "20", "--minibatch_size", "256",
                        "--logdir", str(folder), "--device", "cuda:0"], check=True, env=env)
        completed = sorted(folder.glob("*/adaptation_1000.pt"))
    ckpt, = completed
    cfg = json.loads((ckpt.parent / "run_config.json").read_text())
    assert cfg["seed"] == seed and cfg["base_sha256"] == config["base_sha256"]
    members.append(ckpt)

dest = out / "Go1_ensemble_seed1.zip"
part = dest.with_suffix(".partial")
with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
    for i, ckpt in enumerate(members, 1):
        for name in ["adaptation_1000.pt", "base/model_1999.pt", "base/run_config.json",
                     "run_config.json", "metrics.jsonl"]:
            z.write(ckpt.parent / name, f"member_{i}/{name}")
part.replace(dest)
print("Saved", dest, flush=True)
