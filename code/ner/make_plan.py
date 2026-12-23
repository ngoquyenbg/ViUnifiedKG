#!/usr/bin/env python3
"""Create the plan file for scheduler.py from configs/paper_plan.template.json by replacing {PROJECT_ROOT} with the
value of the PROJECT_ROOT environment variable.

  PROJECT_ROOT=/path/to/root python make_plan.py > plan.json
"""
import json
import os
import sys
from pathlib import Path

root = os.environ.get('PROJECT_ROOT')
if not root:
    sys.exit('The environment variable PROJECT_ROOT must be set')
tpl = Path(__file__).resolve().parent / 'configs' / 'paper_plan.template.json'
plan = [{**x, 'args': x['args'].replace('{PROJECT_ROOT}', root)} for x in json.load(open(tpl, encoding='utf-8'))]
json.dump(plan, sys.stdout, ensure_ascii=False, indent=1)
