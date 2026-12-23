"""Shared configuration. Paths of the NER datasets, label set of each dataset and default hyperparameters."""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
from pathlib import Path

ROOT     = Path(PROJECT_ROOT, 'experiments/transition_ner')
V3_ROOT  = Path(f'{PROJECT_ROOT}/experiments')

DATASETS = {
    'vimedner': {
        'train': V3_ROOT / 'vimedner/train_fixed_verified_wseg.jsonl',
        'dev':   V3_ROOT / 'vimedner/dev_fixed_verified_wseg.jsonl',
        'test':  V3_ROOT / 'vimedner/test_fixed_verified_wseg.jsonl',
    },
    'vimedner_corrected': {
        'train': V3_ROOT / 'vimedner/vimedner_corrected/train_fixed_verified_wseg.jsonl',
        'dev':   V3_ROOT / 'vimedner/vimedner_corrected/dev_fixed_verified_wseg.jsonl',
        'test':  V3_ROOT / 'vimedner/vimedner_corrected/test_fixed_verified_wseg.jsonl',
    },
    'vimq': {
        'train': V3_ROOT / 'vimq/train_fixed_verified_wseg.jsonl',
        'dev':   V3_ROOT / 'vimq/dev_fixed_verified_wseg.jsonl',
        'test':  V3_ROOT / 'vimq/test_fixed_verified_wseg.jsonl',
    },
    'vietmedner': {
        'train': V3_ROOT / 'VietMedNer/train_fixed_verified_wseg.jsonl',
        'dev':   V3_ROOT / 'VietMedNer/dev_fixed_verified_wseg.jsonl',
        'test':  V3_ROOT / 'VietMedNer/test_fixed_verified_wseg.jsonl',
    },
    'n2c2': {
        'train': V3_ROOT / 'n2c2/n2c2_2010_train_vi_fixed_wseg_split.jsonl',
        'dev':   V3_ROOT / 'n2c2/n2c2_2010_dev_vi_fixed_wseg.jsonl',
        'test':  V3_ROOT / 'n2c2/n2c2_2010_test_vi_fixed_wseg.jsonl',
    },
    'n2c2_vi': {
        'train': V3_ROOT / 'n2c2/n2c2_2010_train_vi_fixed_nogloss_wseg_split.jsonl',
        'dev':   V3_ROOT / 'n2c2/n2c2_2010_dev_vi_fixed_nogloss_wseg.jsonl',
        'test':  V3_ROOT / 'n2c2/n2c2_2010_test_vi_fixed_nogloss_wseg.jsonl',
    },
    'n2c2_vi_p20': {
        'train': V3_ROOT / 'n2c2/n2c2_2010_train_vi_fixed_nogloss_wseg_split_p20.jsonl',
        'dev':   V3_ROOT / 'n2c2/n2c2_2010_dev_vi_fixed_nogloss_wseg.jsonl',
        'test':  V3_ROOT / 'n2c2/n2c2_2010_test_vi_fixed_nogloss_wseg.jsonl',
    },
    }

N2C2_TRAIN  = V3_ROOT / 'n2c2/n2c2_2010_train_vi_abbrev.jsonl'
N2C2_TEST   = V3_ROOT / 'n2c2/n2c2_2010_test_vi_abbrev.jsonl'
VI_SYNONYM    = V3_ROOT / 'vi_synonym.jsonl'
CUI2VEC_PATH  = V3_ROOT / 'cui2vec_pretrained.csv'
POS_CACHE     = V3_ROOT / 'pos_cache.jsonl'

POS_TAGS  = ['X', 'N', 'Np', 'Nc', 'Nu', 'Ny', 'Nb', 'Ni', 'V', 'Vb', 'A',
             'P', 'L', 'M', 'R', 'E', 'C', 'Cc', 'I', 'T', 'Y', 'Z', 'CH']
POS2IDX   = {t: i for i, t in enumerate(POS_TAGS)}
NUM_POS   = len(POS_TAGS)

CKPT_DIR    = ROOT / 'checkpoints'
LOG_DIR     = ROOT / 'logs'

BERT_MODEL  = 'vinai/phobert-base'

DATASET_LABELS = {
    'vimq':       ['SYMPTOM_AND_DISEASE', 'MEDICAL_PROCEDURE', 'DRUG'],
    'vimedner':   ['DISEASE', 'SYMPTOM', 'TREATMENT', 'CAUSE', 'DIAGNOSTIC'],
    'vimedner_corrected': ['DISEASE', 'SYMPTOM', 'TREATMENT', 'CAUSE', 'DIAGNOSTIC'],
    'vietmedner': ['DISEASESYMTOM', 'DRUGCHEMICAL', 'TREATMENT', 'DIAGNOSTICS',
                   'PREVENTIVEMED', 'SURGERY', 'MEDDEVICETECHNIQUE',
                   'ORGAN', 'UNITCALIBRATOR', 'DATETIME', 'OCCUPATION', 'AGE',
                   'PERSONALCARE', 'LOCATION', 'FOODDRINK', 'GENDER',
                   'ORGANIZATION', 'TRANSPORTATION'],
    'n2c2':       ['Problem', 'Treatment', 'Test'],
    'n2c2_vi':    ['Problem', 'Treatment', 'Test'],
    'n2c2_vi_p20': ['Problem', 'Treatment', 'Test'],
}

AUX_LABEL_MAP = {
    'vimq': {
        'vimedner': {
            'DISEASE':    'SYMPTOM_AND_DISEASE',
            'SYMPTOM':    'SYMPTOM_AND_DISEASE',
            'CAUSE':      'SYMPTOM_AND_DISEASE',
            'TREATMENT':  'MEDICAL_PROCEDURE',
            'DIAGNOSTIC': None,
        },
        'vietmedner': {
            'DISEASESYMTOM': 'SYMPTOM_AND_DISEASE',
            'DRUGCHEMICAL':  'DRUG',
            'TREATMENT':     'MEDICAL_PROCEDURE',
            'PREVENTIVEMED': 'MEDICAL_PROCEDURE',
            'SURGERY':       'MEDICAL_PROCEDURE',
            'DIAGNOSTICS':        None,
            'MEDDEVICETECHNIQUE': None,
        },
    },
    'vimedner': {
        'vimq': {
            'SYMPTOM_AND_DISEASE': 'DISEASE',
            'DRUG':                'TREATMENT',
            'MEDICAL_PROCEDURE':   'TREATMENT',
        },
        'vietmedner': {
            'DISEASESYMTOM':      'DISEASE',
            'DRUGCHEMICAL':       'TREATMENT',
            'TREATMENT':          'TREATMENT',
            'PREVENTIVEMED':      'TREATMENT',
            'SURGERY':            'TREATMENT',
            'DIAGNOSTICS':        'DIAGNOSTIC',
            'MEDDEVICETECHNIQUE': 'DIAGNOSTIC',
        },
    },
    'vietmedner': {
        'vimq': {
            'SYMPTOM_AND_DISEASE': 'DISEASESYMTOM',
            'DRUG':                'DRUGCHEMICAL',
            'MEDICAL_PROCEDURE':   'TREATMENT',
        },
        'vimedner': {
            'DISEASE':    'DISEASESYMTOM',
            'SYMPTOM':    'DISEASESYMTOM',
            'CAUSE':      'DISEASESYMTOM',
            'TREATMENT':  'TREATMENT',
            'DIAGNOSTIC': 'DIAGNOSTICS',
        },
    },
    'n2c2': {
        'wiki_distant': {
            'Problem':   'Problem',
            'Treatment': 'Treatment',
            'Test':      'Test',
        },
    },
}

LABEL_MAP = {
    'DISEASE':            'Problem',
    'SYMPTOM':            'Problem',
    'SYMPTOM_AND_DISEASE':'Problem',
    'DISEASESYMTOM':      'Problem',
    'Problem':            'Problem',
    'CAUSE':              'Problem',
    'TREATMENT':          'Treatment',
    'MEDICAL_PROCEDURE':  'Treatment',
    'DRUG':               'Treatment',
    'DRUGCHEMICAL':       'Treatment',
    'Treatment':          'Treatment',
    'SURGERY':            'Treatment',
    'PREVENTIVEMED':      'Treatment',
    'PERSONALCARE':       'Treatment',
    'DIAGNOSTIC':         'Test',
    'DIAGNOSTICS':        'Test',
    'Test':               'Test',
    'MEDDEVICETECHNIQUE': 'Test',
    'UNITCALIBRATOR':     'Test',
    'ORGAN':              None,
    'GENDER':             None,
    'AGE':                None,
    'OCCUPATION':         None,
    'DATETIME':           None,
    'LOCATION':           None,
    'ORGANIZATION':       None,
    'TRANSPORTATION':     None,
    'FOODDRINK':          None,
}

ENTITY_TYPES = ['Problem', 'Treatment', 'Test']

BIO_LABELS  = ['O'] + [f'B-{t}' for t in ENTITY_TYPES] + [f'I-{t}' for t in ENTITY_TYPES]
BIO2IDX     = {l: i for i, l in enumerate(BIO_LABELS)}
IDX2BIO     = {i: l for l, i in BIO2IDX.items()}

TRANS_LABELS = ['OUT', 'SH'] + [f'RE-{t}' for t in ENTITY_TYPES] + [f'EMIT-{t}' for t in ENTITY_TYPES]
TRANS2IDX    = {l: i for i, l in enumerate(TRANS_LABELS)}
IDX2TRANS    = {i: l for l, i in TRANS2IDX.items()}

BOUNDARY_LABELS    = ['OUT', 'SH', 'RE', 'EMIT']
BOUND2IDX          = {l: i for i, l in enumerate(BOUNDARY_LABELS)}
IDX2BOUND          = {i: l for l, i in BOUND2IDX.items()}
NUM_BOUNDARY       = len(BOUNDARY_LABELS)

SPAN_TYPES         = ['Problem', 'Treatment', 'Test']
STYPE2IDX          = {t: i for i, t in enumerate(SPAN_TYPES)}
IDX2STYPE          = {i: t for t, i in STYPE2IDX.items()}
NUM_SPAN_TYPES     = len(SPAN_TYPES)

MAX_SPANS_PER_SENT = 32
SPAN_TYPE_LOSS_W   = 0.5

NUM_OPS         = 4
ETYPE2IDX       = {t: i + 1 for i, t in enumerate(ENTITY_TYPES)}
NUM_ETYPE_SLOTS = len(ENTITY_TYPES) + 1

TRANS_OP_IDX    = []
TRANS_ETYPE_IDX = []
for _lbl in TRANS_LABELS:
    if _lbl == 'OUT':
        TRANS_OP_IDX.append(0); TRANS_ETYPE_IDX.append(0)
    elif _lbl == 'SH':
        TRANS_OP_IDX.append(1); TRANS_ETYPE_IDX.append(0)
    elif _lbl.startswith('RE-'):
        TRANS_OP_IDX.append(2)
        TRANS_ETYPE_IDX.append(ETYPE2IDX.get(_lbl[3:], 0))
    else:
        TRANS_OP_IDX.append(3)
        TRANS_ETYPE_IDX.append(ETYPE2IDX.get(_lbl[5:], 0))

TRANS_EMB_DIM = 32

UMLS_SEM_TYPES = [
    'Disease or Syndrome', 'Sign or Symptom', 'Pharmacologic Substance',
    'Therapeutic or Preventive Procedure', 'Diagnostic Procedure',
    'Body Part, Organ, or Organ Component', 'Anatomical Structure',
    'Clinical Drug', 'Medical Device', 'Laboratory Procedure',
    'Organism', 'Finding', 'Injury or Poisoning', 'Other',
]
SEMTYPE2IDX   = {s: i for i, s in enumerate(UMLS_SEM_TYPES)}
NUM_SEM_TYPES = len(UMLS_SEM_TYPES)

MAX_SEQ_LEN  = 256
BATCH_SIZE   = 32
EPOCHS       = 30
PATIENCE     = 5
LR_BERT      = 2e-5
LR_HEAD      = 1e-3
WEIGHT_DECAY = 1e-4
TRANS_LOSS_W = 0.3
UMLS_EMB_DIM     = 32
CUI_EMB_DIM      = 64
CUI2VEC_DIM      = 500
VI_SIM_THRESHOLD = 0.95
MAX_WORDS    = 128
SEED         = 42
GPU_ID       = 0



DATASETS['envimedner'] = {sp: f'{PROJECT_ROOT}/experiments/En-ViMedNER/{sp}_wseg.jsonl' for sp in ('train', 'dev', 'test')}
DATASET_LABELS['envimedner'] = ['T005', 'T007', 'T017', 'T022', 'T031', 'T033', 'T037', 'T038', 'T058', 'T062', 'T074', 'T082', 'T091', 'T092', 'T097', 'T098', 'T103', 'T168', 'T170', 'T201', 'T204']


