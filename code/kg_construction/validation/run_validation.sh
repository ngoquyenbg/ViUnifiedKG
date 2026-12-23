#!/bin/bash
# Quality assessment with VANILLA: SHACL validation of the graph, AMIE 3 rule mining, rule-based prediction and
# validation of the graph extended with the predicted edges.
# Requires PROJECT_ROOT, VANILLA_DIR (a clone of the VANILLA repository, with its Python environment as $PYV) and
# AMIE_JAR (amie3.5.1.jar). Usage: bash run_validation.sh <graph dir> <work dir>
set -e
cd "$(dirname "$0")"
SN=$1; W=$2; PYV=${PYV:-python}
mkdir -p $W/shapes $W/enriched_shapes
cp shapes/UnifiedKG.ttl $W/shapes/; cp shapes/UnifiedKG.ttl $W/enriched_shapes/
python export_nt.py $W $SN
python ref_check.py $SN $W/ref.json
(cd $W && $PYV $OLDPWD/run_travshacl.py subset.nt shapes original > travshacl.log 2>&1)
grep -v '22-rdf-syntax-ns#type' $W/full.nt | sed -E 's#<http://unifiedkg.org/([^>]*)> <http://unifiedkg.org/([^>]*)> <http://unifiedkg.org/([^>]*)> \.#\1\t\2\t\3#' > $W/amie_in.tsv
(cd $W && java -Xmx40g -jar $AMIE_JAR -mins 100 -minhc 0.01 -minpca 0.1 -maxad 3 -nc 8 amie_in.tsv > amie_rules.txt 2> amie_err.log)
python amie2vanilla.py $W/amie_rules.txt $W/rules.csv
$PYV vanilla_driver.py $W/rules.csv $W/full.nt $W/subset.nt $W/enriched_shapes enriched 0.75 > $W/vanilla_driver.log 2>&1
