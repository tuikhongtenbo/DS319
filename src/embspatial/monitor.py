"""Read-only tmux dashboard; never launches or interrupts experiments."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from .metrics import calculate_metrics

ROOT = Path(__file__).resolve().parents[2] / 'outputs/embspatial'
NAMES = ('blip_zero_shot', 'llava_zero_shot', 'blip_finetuned', 'llava_finetuned')


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def rows(path):
    result = []
    try:
        with path.open() as stream:
            for line in stream:
                try:
                    result.append(json.loads(line))
                except ValueError:
                    pass  # Writer may be in the middle of its final line.
    except OSError:
        pass
    return result


def render(mode):
    status = read(ROOT / 'status.json', {})
    phase = status.get('phase', '')
    print(f'EmbSpatial | {mode.upper()} | refreshed {time.strftime("%H:%M:%S")} (host time)')
    if mode == 'overview':
        pid = read(ROOT / 'runner.json', {}).get('pid')
        alive = pid and Path(f'/proc/{pid}').exists()
        print(f'Runner PID={pid} alive={bool(alive)} | {phase}: {status.get("status")}')
        print('Detached session, no terminal; tmux is monitoring only. Env: spatial')
        parallel = read(ROOT / 'llava_gpu1_status.json')
        if parallel:
            print('LLaVA GPU1:', parallel.get('phase'), parallel.get('status'), '| micro=1 accum=16 effective=16')
        print('Data: train=22944 dev=2533 Bench=3640; seed=42; image-group split')
        print('Model    LR      epochs eff.batch micro/GPU accum GPUs LoRA patience')
        print('BLIP     6e-7    30     16        8         2     1    --   10')
        print('LLaVA    2e-4    30     16        1         ' + ('16    1' if parallel else '8     2') + '    128  10')
        print('BLIP: full tune, AdamW, ExponentialLR gamma=.9')
        print('LLaVA: BF16, ' + ('single GPU AdamW' if parallel else 'ZeRO-2') + ', LoRA alpha256/dropout.05, cosine/warmup.02')
        print('Decode: greedy, 1 beam, max_new_tokens=20; same prompt before/after')
        for name in NAMES:
            directory = ROOT / name
            predictions = rows(directory / 'predictions.jsonl')
            print(f'{name:20s}: {len(predictions):4d}/3640 Bench')
            state = read(directory / 'training_state.json', {})
            progress = read(directory / 'progress.json', {})
            if state or progress:
                print('  train:', json.dumps(progress, ensure_ascii=False))
                print(f'  completed epochs={state.get("completed_epochs", 0)} best={state.get("best_epoch")} '
                      f'dev_acc={state.get("best_dev_accuracy")} bad_epochs={state.get("bad_epochs", 0)}/10')
        print('Detach: Ctrl-b d | attach: tmux attach -t embspatial')
    elif mode == 'metrics':
        print('All scores in %. PARTIAL = only generated subset, not final Bench result.')
        print(f'{"Experiment":20s} {"N":>5s} {"F1":>7s} {"P":>7s} {"R":>7s} {"Acc":>7s} {"Horiz":>7s} {"Depth":>7s} {"Vert":>7s}')
        for name in NAMES:
            directory = ROOT / name
            records = rows(directory / 'predictions.jsonl')
            metrics = read(directory / 'metrics.json')
            final = metrics is not None and len(records) == 3640
            metrics = metrics if final else calculate_metrics(records) if records else None
            if not metrics:
                print(f'{name:20s} WAITING')
                continue
            values = [metrics.get(key) for key in ('F1', 'P', 'R', 'Acc', 'Acc_horizon', 'Acc_depth', 'Acc_vertical')]
            print(f'{name:20s} {len(records):5d} ' + ' '.join(f'{v*100:7.3f}' if v is not None else '     NA' for v in values))
            print(f'  {"FINAL" if final else "PARTIAL"}; invalid={metrics["n_invalid"]}/{len(records)}; group N={metrics["group_support"]}')
        print('P/R: macro A-D; F1: harmonic mean(P,R). Invalid answers count as wrong.')
        print('Dev selection: object names for close/far; relations for other axes.')
    elif mode == 'logs':
        directory = phase.replace('_train', '_finetuned')
        path = ROOT / directory / f'{phase}.log'
        print(f'Live phase log: {path}')
        try:
            with path.open('rb') as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - 20000))
                lines = stream.read().decode(errors='replace').replace('\r', '\n').splitlines()
            print('\n'.join(lines[-20:]))
        except OSError as error:
            print(error)
    else:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        print(result.stdout or result.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('overview', 'metrics', 'logs', 'gpu'))
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    while True:
        if not args.once:
            print('\033[2J\033[H', end='')
        try:
            render(args.mode)
        except Exception as error:
            print(f'Refresh error: {error}')
        if args.once:
            break
        time.sleep(10)
