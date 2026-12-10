#!/bin/zsh
cd "codes"
export TABPFN_NO_BROWSER=1
P=../.venv_ml/bin/python
L=../results/30_revision_unified
A=../results/35_revision_analysis
$P 30_revision_unified.py --prior-source L2_adjusted --no-tabpfn --jobs 8 >> $L/run_L2_adjusted.out 2>&1; echo "run L2 exit $?"
$P 30_revision_unified.py --prior-source L3_blinded --no-tabpfn --jobs 8 >> $L/run_L3_blinded.out 2>&1; echo "run L3 exit $?"
for s in L1_corrected L2_adjusted L3_blinded; do
  $P 35_revision_analysis.py --source $s --arm enriched --jobs 8 > $A/run_${s}_enriched.out 2>&1; echo "analysis $s exit $?"
done
echo "CHAIN DONE $(date)"
