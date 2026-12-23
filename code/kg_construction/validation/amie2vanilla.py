"""Convert AMIE 3 rule output into the CSV rule format read by VANILLA.

  python amie2vanilla.py <amie_rules.txt> <rules.csv>
"""
import csv, sys
rows = []
for l in open(sys.argv[1]):
    if '=>' not in l: continue
    p = l.rstrip('\n').split('\t')
    body, head = [x.strip() for x in p[0].split('=>')]
    rows.append([body, head] + p[1:8])
with open(sys.argv[2], 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['Body', 'Head', 'Head Coverage', 'Std_Confidence', 'PCA_Confidence', 'Positive Examples', 'Body size', 'PCA Body size', 'Functional_variable'])
    w.writerows(rows)
print(len(rows), 'rules')
