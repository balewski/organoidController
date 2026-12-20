#!/bin/bash
# Node-hours charged by the allocations listed in <results>/slurm/ledger.txt.
# A GPU node has 4 GPUs, a CPU node 256 logical cores.  A job in a shared QOS is
# charged its fraction of a node; a job in any other QOS is charged whole nodes.
#   budget_v5.sh <results>
set -euo pipefail
results=$(realpath "$1")
ids=$(awk '{print $1}' "$results/slurm/ledger.txt" | sort -u | paste -sd,)
sacct -j "$ids" -X -n -P --format=jobid,jobname,alloctres,elapsedraw,state,qos,nnodes | awk -F'|' '
{ n=split($3,a,","); g=0; c=0
  for(i=1;i<=n;i++){ if(a[i]~/^gres\/gpu=/){split(a[i],b,"=");g=b[2]} if(a[i]~/^cpu=/){split(a[i],b,"=");c=b[2]} }
  if($6 ~ /shared/) frac=(g>0)?g/4:c/256; else frac=$7
  nh=frac*$4/3600; tot+=nh
  printf "%s %-22s %-24s gpu=%s cpu=%-3s %6ds %-10s %.4f node-h\n",$1,$2,$6,g,c,$4,$5,nh }
END { printf "TOTAL %.4f node-hours\n",tot }'
