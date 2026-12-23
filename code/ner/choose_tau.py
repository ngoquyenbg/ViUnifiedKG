"""Soft-matching threshold selection, step 2. On the training and development sets only, selects the threshold
tau that maximises the mean over datasets of the Youden index J = TPR - FPR for keeping a soft match, with words inside
gold entities as the positive class. Writes outputs/soft_threshold/choose_tau.json.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import numpy as np

D = f'{PROJECT_ROOT}/outputs/soft_threshold'
M = np.load(f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG/emb_uofam/rgcn2_d256_s42.npz')['matrix']
DS = ('vimedner_corrected', 'vimq', 'envimedner')
TAUS = np.round(np.arange(0.50, 0.951, 0.05), 2)
Z = {d: np.load(f'{D}/soft_{d}.npz', allow_pickle=True) for d in DS}


res = {'taus': TAUS.tolist(), 'per_ds': {}}
for d in DS:
    z = Z[d]; r = {}
    for part, splits in (('traindev', ('train', 'dev')), ('test', ('test',))):
        ent = np.concatenate([z[f'{s}_inent'] for s in splits])
        sn = np.concatenate([z[f'new_{s}_score'] for s in splits]); so = np.concatenate([z[f'old_{s}_score'] for s in splits])
        rn = np.concatenate([z[f'new_{s}_row'] for s in splits]); ro = np.concatenate([z[f'old_{s}_row'] for s in splits])
        samevec = np.all(M[rn] == M[ro], axis=1)
        rows = []
        for t in [None] + TAUS.tolist():
            kn = np.ones_like(ent) if t is None else sn >= t
            ko = np.ones_like(ent) if t is None else so >= t
            diff = (kn != ko) | (kn & ko & ~samevec)
            rows.append({'tau': t, 'n': int(len(ent)),
                         'TPR': round(100 * kn[ent].mean(), 1), 'FPR': round(100 * kn[~ent].mean(), 1),
                         'J': round(100 * (kn[ent].mean() - kn[~ent].mean()), 1),
                         'kept_pct': round(100 * kn.mean(), 1), 'unstable_pct': round(100 * diff.mean(), 1)})
        r[part] = rows
        r[part + '_score_pct'] = {'in_ent': np.percentile(sn[ent], [10, 25, 50, 75, 90]).round(3).tolist(),
                                  'out_ent': np.percentile(sn[~ent], [10, 25, 50, 75, 90]).round(3).tolist()}
    res['per_ds'][d] = r
meanJ = [np.mean([res['per_ds'][d]['traindev'][i + 1]['J'] for d in DS]) for i in range(len(TAUS))]
res['meanJ_traindev'] = dict(zip(map(str, TAUS.tolist()), np.round(meanJ, 2).tolist()))
res['tau_star'] = float(TAUS[int(np.argmax(meanJ))])
json.dump(res, open(f'{D}/choose_tau.json', 'w'), ensure_ascii=False, indent=1)
print('tau* =', res['tau_star'], ' meanJ:', res['meanJ_traindev'])
for d in DS:
    print(f'\n== {d}  score percentiles (train+dev) inside entities {res['per_ds'][d]['traindev_score_pct']['in_ent']}  outside {res['per_ds'][d]['traindev_score_pct']['out_ent']}')
    for part in ('traindev', 'test'):
        for row in res['per_ds'][d][part]:
            if row['tau'] in (None, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, res['tau_star']):
                print(part, row)
