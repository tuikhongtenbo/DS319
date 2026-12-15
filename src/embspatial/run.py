"""Sequential runner: fail fast, log each phase, resume, then build the report."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .prepare import prepare, read_jsonl, write_json
from .report import report
from .metrics import score_sft_prediction


def run(smoke=False):
    repo = Path(__file__).resolve().parents[2]
    os.chdir(repo)
    root = repo / "outputs" / ("embspatial_smoke" if smoke else "embspatial")
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"Another experiment runner is already using {root}") from None
    write_json(root / "runner.json", {"pid": os.getpid(), "python": sys.executable, "smoke": smoke})
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="4", CONDA_DEFAULT_ENV="spatial", NCCL_P2P_DISABLE="1")
    if Path(sys.executable).resolve() != Path("/home/is/mh-lam/miniconda3/envs/spatial/bin/python").resolve():
        raise RuntimeError("Run this experiment with conda env spatial")
    if not (repo / "data/embspatial/manifest.json").exists():
        prepare()
    with (root / "environment.freeze.txt").open("w") as stream:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
    sources = [repo / "main.py", repo / "src/configs/config.py",
               *sorted((repo / "src/embspatial").glob("*.py")),
               *sorted((repo / "src/configs").glob("embspatial_*.yaml"))]
    write_json(root / "source_manifest.json", {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "sha256": {str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}})
    train_rows = read_jsonl(repo / "data/embspatial/train.jsonl")
    audit_correct = sum(score_sft_prediction(row, row["answer"])[0] for row in train_rows)
    if audit_correct != len(train_rows):
        raise ValueError("The dev scorer rejects some correct SFT train answers")
    write_json(root / "scoring_policy.json", {
        "dev_metric": "sft_qa_accuracy_v1", "audit_source": "SFT train only",
        "gold_answers_accepted": audit_correct, "audit_samples": len(train_rows),
        "change_from_initial_plan": "Depth SFT answers are object names; use unique object QA matching for close/far and relation extraction for other groups",
        "benchmark_metrics": "Macro P/R over A/B/C/D; F1 harmonic macro P/R; MCQ accuracy grouped by question relation"})
    steps = []
    for model in ("blip", "llava"):
        config = f"src/configs/embspatial_{model}.yaml"
        for setting in ("zero_shot", "train", "finetuned"):
            out = root / f"{model}_{'finetuned' if setting == 'train' else setting}"
            out.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-m", "src.embspatial.experiment", "--config", config,
                       "--mode", "train" if setting == "train" else "infer", "--out_results", str(out)]
            if setting in ("train", "finetuned"):
                command += ["--out_checkpoint", str(root / f"{model}_finetuned")]
            if setting == "train":
                command += ["--resume"]
                if model == "llava":
                    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                               "--nproc_per_node=2", *command[1:]]
            if smoke:
                command += ["--smoke"]
            steps.append((f"{model}_{setting}", command, out))
    order = {name: index for index, name in enumerate(("blip_zero_shot", "llava_zero_shot",
             "blip_train", "blip_finetuned", "llava_train", "llava_finetuned"))}
    steps.sort(key=lambda step: order[step[0]])
    for name, command, out in steps:
        external = json.loads((root / "external_jobs.json").read_text()) if (root / "external_jobs.json").exists() else {}
        if name in external:
            job = external[name]
            write_json(root / "status.json", {"phase": name, "status": "running",
                       "external_pid": job["pid"], "parallel_jobs": external})
            print(f"Waiting for externally managed {name}: PID {job['pid']}", flush=True)
            while Path(f"/proc/{job['pid']}").exists():
                time.sleep(10)
            state = json.loads((out / "training_state.json").read_text())
            if not state.get("complete"):
                raise RuntimeError(f"External {name} stopped before training completed")
            continue
        if name == "llava_finetuned" and external.get("llava_train"):
            command[command.index("--config") + 1] = "src/configs/embspatial_llava_gpu1.yaml"
        env["CUDA_VISIBLE_DEVICES"] = "0,1" if name == "llava_train" else "1" if name.startswith("llava_") else "0"
        write_json(root / "status.json", {"phase": name, "status": "running", "command": command,
                                          "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print(name, " ".join(command), flush=True)
        with (out / f"{name}.log").open("a", encoding="utf-8") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            write_json(root / "status.json", {"phase": name, "status": "failed", "exit_code": result.returncode})
            raise RuntimeError(f"{name} failed; see {out / (name + '.log')}")
    report(root, smoke)
    write_json(root / "status.json", {"status": "complete", "smoke": smoke})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.smoke)
