"""Quality control, second step (verification of the second candidate pool, links whose English name shares at least one word with the UMLS name). Same task and
prompt as step08_verify_links.py, batches of 60.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step08_verify_links as base

base.IN_PATH = Path(PROJECT_ROOT, 'UnifiedKG/build') / 'dedup' / 'link_verify_batches_overlap.jsonl'
base.OUT_PATH = Path(PROJECT_ROOT, 'UnifiedKG/build') / 'dedup' / 'link_verify_results_overlap.jsonl'
base.PROMPT_SIZE = 60

if __name__ == '__main__':
    base.main()
