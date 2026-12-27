#!/usr/bin/env python3
"""Run joint_ner_re.py for several KG arms x seeds of one schema, in parallel when GPU memory allows. A failed run
is retried once. Checkpoints are deleted after predictions have been written.

Arms: nokg | kg (both channels) | kgemb (identity channel only) | kgfam (relational channel only) |
idflag, idsemtype, idrandnode, idtext, idcomplex (identity channel only, node vector replaced by a variant from
kg_embedding/build_joint_identity_npz.py).

  python run_joint_arms.py --schema ddi --prefix ddi --arms nokg,kg,kgemb,kgfam --seeds 42,7,123 --gpus 0
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
PYTHON_BIN = os.environ.get('PYTHON', 'python')
import argparse, os, shutil, subprocess, time
from pathlib import Path
H = Path(PROJECT_ROOT, 'experiments/n2c2/joint')
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PY = f'{PYTHON_BIN}'
KG_MAIN = f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG'
KG_MAIN_EMB = KG_MAIN + '/emb_uofam/combo_rgcn2_d256+complex_d512_s42.npz'
ARMS = {'nokg': [], 'kg': ['--kg', '--kg_snap', KG_MAIN, '--kg_emb', KG_MAIN_EMB],
        'kgemb': ['--kg', '--kg_snap', KG_MAIN, '--kg_emb', KG_MAIN_EMB, '--kg_parts', 'emb'],
        'kgfam': ['--kg', '--kg_snap', KG_MAIN, '--kg_emb', KG_MAIN_EMB, '--kg_parts', 'fam']}
# Identity channel variants (identity channel only, node vector replaced), built by
# kg_embedding/build_joint_identity_npz.py
IDAB = KG_MAIN + '/emb_joint_identity_ablation'
for _v in ('flag', 'semtype', 'randnode', 'text', 'complex'):
    ARMS[f'id{_v}'] = ['--kg', '--kg_snap', KG_MAIN, '--kg_emb', f'{IDAB}/{_v}.npz', '--kg_parts', 'emb']
env = {**os.environ, 'PYTHONHASHSEED': '0', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schema', required=True); ap.add_argument('--prefix', required=True)
    ap.add_argument('--arms', required=True); ap.add_argument('--seeds', default='42')
    ap.add_argument('--gpus', default='0,1', help='GPUs to use, for example 0,1')
    ap.add_argument('--min_disk', type=float, default=50, help='minimum free disk space (GB) to start a run')
    ap.add_argument('--min_free', type=int, default=12000, help='minimum free GPU memory (MiB) to start a run')
    a = ap.parse_args()
    ps = []
    for seed in a.seeds.split(','):
        for arm in a.arms.split(','):
            tag = f'{a.prefix}_{arm}_s{seed}'
            if (H / 'runs' / f'{tag}_results.json').exists():
                print('already done', tag, flush=True); continue
            while True:
                o = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True).stdout
                fm = {int(x): int(y) for x, y in (l.split(',') for l in o.strip().splitlines())}
                fm = {k: v for k, v in fm.items() if str(k) in a.gpus.split(',')}; g = max(fm, key=fm.get)
                disk = shutil.disk_usage('/').free / 2 ** 30
                if fm[g] > a.min_free and disk > a.min_disk: break
                time.sleep(120)
            cmd = [PY, 'joint_ner_re.py', '--schema', a.schema, '--seed', seed, '--gpu', str(g), '--tag', tag] + ARMS[arm]
            with open(H / 'runs' / 'commands.txt', 'a') as c:
                c.write(time.strftime('%F %T') + ' PYTHONHASHSEED=0 ' + ' '.join(cmd) + '\n')
            ps.append((tag, subprocess.Popen(cmd, cwd=CODE_DIR, env=env, stdout=open(H / 'runs' / f'{tag}.log', 'w'),
                                             stderr=subprocess.STDOUT)))
            print(time.strftime('%T'), 'LAUNCH', tag, 'gpu', g, f'disk {disk:.0f}G', flush=True); time.sleep(150)
    for tag, p in ps:
        p.wait()
        ck = H / 'runs' / f'{tag}_best.pt'
        if p.returncode != 0:
            print(time.strftime('%T'), 'ERROR', tag, 'rc', p.returncode, '-> rerun', flush=True)
            if ck.exists(): ck.unlink()
            (H / 'runs' / f'{tag}.log').rename(H / 'runs' / f'{tag}_fail1.log')
            o = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True).stdout
            fm = {int(x): int(y) for x, y in (l.split(',') for l in o.strip().splitlines()) if x.strip() in a.gpus.split(',')}
            g = max(fm, key=fm.get)
            cmd = [c for c in p.args]; cmd[cmd.index('--gpu') + 1] = str(g)
            p = subprocess.run(cmd, cwd=CODE_DIR, env=env, stdout=open(H / 'runs' / f'{tag}.log', 'w'), stderr=subprocess.STDOUT)
        if (H / 'runs' / f'{tag}_test_preds.jsonl').exists() and ck.exists(): ck.unlink()
        print(time.strftime('%T'), 'XONG' if p.returncode == 0 else 'ERROR_TWICE', tag, 'rc', p.returncode, flush=True)


if __name__ == '__main__':
    main()
