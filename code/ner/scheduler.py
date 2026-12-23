#!/usr/bin/env python3
"""Scheduler for NER training runs from a plan (JSON file, each element has tag, ds, seed, args).

A single process stores the state of each job in a state file, so a restart runs only the missing jobs. It picks
the GPU with the most free memory and writes the results to RESULTS.tsv.

  python scheduler.py --plan plan.json --state state.json
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
PYTHON_BIN = os.environ.get('PYTHON', 'python')
import argparse
import json
import os
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path

PY = f'{PYTHON_BIN}'
HERE = Path(PROJECT_ROOT, 'experiments/transition_ner')
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS = HERE / 'RESULTS.tsv'
HDR = ('thoi_diem\tdataset\tcau_hinh\tseed\tP\tR\tF1\tdelta_vs_A0\tghi_chu\n')


def log(m):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True)
    with open(f'{PROJECT_ROOT}/outputs/scheduler.log', 'a') as f:
        f.write(line + '\n')


def gpu_free():
    o = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free',
                        '--format=csv,noheader,nounits'],
                       capture_output=True, text=True).stdout
    return {int(a): int(b) for a, b in (l.split(', ') for l in o.strip().splitlines())}


def pick_gpu(need_mb):
    free = gpu_free()
    ok = [(mb, g) for g, mb in free.items() if mb >= need_mb]
    return max(ok)[1] if ok else None


class Adopted:

    def __init__(self, pid):
        self.pid = pid
        self.returncode = 0

    def poll(self):
        return None if Path(f'/proc/{self.pid}').exists() else 0


def pid_of(tag):
    cands = []
    for p in Path('/proc').glob('[0-9]*'):
        try:
            c = (p / 'cmdline').read_bytes().split(b'\0')
            if b'train_span.py' not in b' '.join(c) or tag.encode() not in c:
                continue
            st = (p / 'stat').read_text()
            sid = int(st[st.rindex(')') + 2:].split()[3])
        except (OSError, ValueError, IndexError):
            continue
        pid = int(p.name)
        cands.append((sid == pid, pid))
    if not cands:
        return None
    leader = [pid for is_leader, pid in cands if is_leader]
    return leader[0] if leader else min(pid for _, pid in cands)


def result_of(tag):
    p = Path(f'{PROJECT_ROOT}/outputs/abl_{tag}.log')
    if not p.exists():
        return None
    for line in p.read_text(errors='ignore').splitlines():
        if 'Test  P=' in line:
            import re
            m = re.search(r'P=([\d.]+)\s+R=([\d.]+)\s+F1=([\d.]+)', line)
            if m:
                return tuple(float(x) for x in m.groups())
    return None


def failed(tag):
    p = Path(f'{PROJECT_ROOT}/outputs/abl_{tag}.log')
    if not p.exists():
        return None
    t = p.read_text(errors='ignore')
    if 'CUDA out of memory' in t:
        return 'OOM'
    if 'Traceback' in t:
        return 'exception'
    return None


def append_result(job, res, note=''):
    if not RESULTS.exists():
        RESULTS.write_text(HDR, encoding='utf-8')
    pre = job['tag'].split('_', 1)[0]
    a0 = result_of(f"{pre}_{job['ds']}_A0_s{job['seed']}")
    d = ''
    if res and a0 and job['cfg'] != 'A0':
        d = f'{res[2]-a0[2]:+.4f}'
    row = [f'{datetime.now():%m-%d %H:%M:%S}', job['ds'],
           f"{pre}:{job['cfg']}", str(job['seed'])]
    row += [f'{x:.4f}' for x in res] if res else ['', '', '']
    row += [d, note]
    with open(RESULTS, 'a', encoding='utf-8') as f:
        f.write('\t'.join(row) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--state', default='sched_state.json')
    ap.add_argument('--max-parallel', type=int, default=4)
    ap.add_argument('--need-mb', type=int, default=10000)
    ap.add_argument('--keep-ckpt', action='store_true',
                    help='keep the .pt file after a job finishes (deleted by default, the results are in RESULTS.tsv)')
    ap.add_argument('--max-oom-retry', type=int, default=3,
                    help='number of times a job is requeued after running out of GPU memory')
    ap.add_argument('--settle', type=int, default=45,
                    help='seconds to wait after starting a job before considering the next one')
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    state_p = Path(args.state)
    state = json.loads(state_p.read_text()) if state_p.exists() else {}

    def save():
        state_p.write_text(json.dumps(state, indent=1, ensure_ascii=False))

    running = {}
    retry = {}

    for j in plan:
        t = j['tag']
        if result_of(t):
            state[t] = 'done'
        elif state.get(t) == 'running':
            pid = pid_of(t)
            if pid:
                running[t] = Adopted(pid)
                log(f'ADOPTED {t} (pid {pid})')
            else:
                state[t] = 'pending'
    save()

    pending = [j for j in plan
               if state.get(j['tag']) != 'done' and j['tag'] not in running]
    log(f'{len(plan)} job, {len(pending)} to run, at most {args.max_parallel} song song')

    while pending or running:
        for t, p in list(running.items()):
            if p.poll() is None:
                continue
            res = result_of(t)
            j = next(x for x in plan if x['tag'] == t)
            if res:
                state[t] = 'done'
                append_result(j, res)
                log(f'XONG {t}: P={res[0]:.4f} R={res[1]:.4f} F1={res[2]:.4f}')
                if not args.keep_ckpt:
                    for ck in (HERE / 'checkpoints_span').glob(f'*_{t}_best.pt'):
                        ck.unlink(missing_ok=True)
            else:
                err = failed(t) or (
                    'cancelled (SIGTERM)' if p.returncode == -15
                    else f'rc={p.returncode}')
                if err == 'OOM' and retry.get(t, 0) < args.max_oom_retry:
                    retry[t] = retry.get(t, 0) + 1
                    state[t] = 'pending'
                    pending.append(j)
                    log(f'OOM {t} -> requeued (attempt {retry[t]}/{args.max_oom_retry})')
                else:
                    state[t] = 'failed'
                    append_result(j, None, f'ERROR: {err}')
                    log(f'ERROR {t}: {err}')
            del running[t]
            save()

        while pending and len(running) < args.max_parallel:
            g = pick_gpu(args.need_mb)
            if g is None:
                break
            j = pending.pop(0)
            extra = shlex.split(j['args'])
            base = [] if '--o_weight' in extra else ['--o_weight', '0.4']
            if '--batch' not in extra:
                base += ['--batch', '32']
            cmd = ([PY, os.path.join(CODE_DIR, 'train_span.py'), '--no_umls'] + base +
                   ['--seed', str(j['seed']), '--tag', j['tag'],
                    '--gpu', str(g)] + extra)
            fh = open(f"{PROJECT_ROOT}/outputs/abl_{j['tag']}.log", 'w')
            p = subprocess.Popen(cmd, cwd=CODE_DIR, stdout=fh, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            running[j['tag']] = p
            state[j['tag']] = 'running'
            save()
            log(f'LAUNCH {j['tag']} -> gpu{g} ({gpu_free()[g]} MB free)')
            time.sleep(args.settle)
        time.sleep(20)

    log('=== NO JOBS LEFT ===')


if __name__ == '__main__':
    main()
