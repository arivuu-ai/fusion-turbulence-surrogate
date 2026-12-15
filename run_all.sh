#!/usr/bin/env bash
# Train every variant sequentially (one GPU job at a time); skips runs that already have metrics.
cd "$(dirname "$0")" && export OMP_NUM_THREADS=4
for s in ood id; do for v in "full:" "unconstrained:--no-sym --head scalar" "nosym:--no-sym"; do
  n=${s}_${v%%:*}
  [ -f runs/$n/metrics.json ] && continue
  nvidia-smi >/dev/null 2>&1 || { echo "GPU unavailable before $n" >> runs/run_all.status; exit 1; }
  python3 train.py --split $s ${v#*:} --name $n > runs/$n.log 2>&1
  echo "$n exit $? $(date +%T)" >> runs/run_all.status
done; done
echo ALLDONE >> runs/run_all.status
