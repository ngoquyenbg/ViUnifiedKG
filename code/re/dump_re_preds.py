#!/usr/bin/env python3
"""Rerun the test set from the checkpoints of RE training runs and write per-pair predictions
(<tag>_test_preds.jsonl). The command is taken from the field 'cmd' of <tag>_results.json.

  python dump_re_preds.py <tag> [<tag> ...]
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

RE = Path(f'{PROJECT_ROOT}/experiments/n2c2/re')
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
CK = RE / 'checkpoints_vi'
ENV = {**os.environ, 'PYTHONHASHSEED': '0', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}


def free():
    o = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True).stdout
    return {int(a): int(b) for a, b in (l.split(',') for l in o.strip().splitlines())}


for tag in sys.argv[1:]:
    out = CK / f'{tag}_test_preds.jsonl'
    if out.exists():
        print(f'{tag}: already present {out.name}, skipped', flush=True)
        continue
    a = shlex.split(json.loads((CK / f'{tag}_results.json').read_text())['cmd'])
    while True:
        fm = free()
        g = max(fm, key=fm.get)
        if fm[g] >= 9000:
            break
        time.sleep(120)
    a[a.index('--gpu') + 1] = str(g)
    a[a.index('--tag') + 1] = f'{tag}_evalonly'
    a += ['--eval_only', str(CK / f'{tag}_best.pt'), '--dump_preds', str(out)]
    t = time.time()
    with open(RE / 'logs_vi' / f'{tag}_evalonly.stdout', 'w') as fo:
        rc = subprocess.run(a, cwd=CODE_DIR, env=ENV, stdout=fo, stderr=subprocess.STDOUT).returncode
    res = json.loads((CK / f'{tag}_results.json').read_text())['test_f1']
    tail = [l for l in open(RE / 'logs_vi' / f'{tag}_evalonly.stdout', encoding='utf-8', errors='ignore') if 'eval_only' in l]
    print(f'{time.strftime('%H:%M')} {tag}: exit code {rc}, {time.time() - t:.0f}s | original F1 {res:.4f} | {(tail[-1].strip() if tail else '(no eval_only line)')}', flush=True)
