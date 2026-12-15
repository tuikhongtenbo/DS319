"""Validate single-GPU LLaVA, then train without interrupting BLIP."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .prepare import write_json


def run():
    repo = Path(__file__).resolve().parents[2]
    os.chdir(repo)
    root = repo / 'outputs/embspatial'
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='1', CONDA_DEFAULT_ENV='spatial',
               HF_HOME=str(repo.parent / 'hf_cache'), OMP_NUM_THREADS='4',
               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    config = 'src/configs/embspatial_llava_gpu1.yaml'
    for smoke in (True, False):
        out = repo / ('outputs/embspatial_gpu1_smoke' if smoke else 'outputs/embspatial/llava_finetuned')
        out.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', '-m', 'src.embspatial.experiment', '--config', config,
                   '--mode', 'train', '--out_results', str(out), '--out_checkpoint', str(out), '--resume']
        if smoke:
            command += ['--smoke', '--smoke-stop-after', '1']
        write_json(root / 'llava_gpu1_status.json', {'phase': 'smoke' if smoke else 'train',
                   'status': 'running', 'gpu': 1, 'effective_batch': 16, 'command': command})
        with (out / ('smoke.log' if smoke else 'llava_train.log')).open('a') as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            write_json(root / 'llava_gpu1_status.json', {'status': 'failed', 'exit_code': result.returncode,
                       'phase': 'smoke' if smoke else 'train', 'log': str(out)})
            raise SystemExit(result.returncode)
    write_json(root / 'llava_gpu1_status.json', {'status': 'training_complete', 'gpu': 1})


if __name__ == '__main__':
    run()
