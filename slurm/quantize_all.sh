#!/bin/bash
#SBATCH --job-name=q8_unet
#SBATCH --time=01:00:00
# partitions: adjust to your cluster
#SBATCH --partition=batch-milan,batch-csl
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --array=0-5
#SBATCH --output=logs/q8_%a.out
# CPU INT8.  tasks 0-4: quantize + evaluate the 3 members of each blur range, then profile operators;
# task 5: per-layer sensitivity scan (blur 00_01, member 0).   usage: sbatch slurm/quantize_all.sh
cd "$SLURM_SUBMIT_DIR"                                    # submit from the repository root
[ -f slurm/local_env.sh ] && source slurm/local_env.sh
type stemq_setup_cpu &>/dev/null && stemq_setup_cpu
PY=${STEMQ_PY_CPU:-python}
B=(00_01 01_02 02_03 03_04 04_05)
if [ "$SLURM_ARRAY_TASK_ID" -lt 5 ]; then
  $PY -u scripts/quantize_blur.py --blur ${B[$SLURM_ARRAY_TASK_ID]} --threads 16
  $PY -u scripts/profile_ops.py --blur ${B[$SLURM_ARRAY_TASK_ID]} --threads 16
else
  $PY -u scripts/sensitivity.py --blur 00_01 --member 0 --threads 16
fi
