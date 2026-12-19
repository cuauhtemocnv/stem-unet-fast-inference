# Copy to slurm/local_env.sh (git-ignored) and adapt to your cluster. Sourced by the slurm/*.sh job scripts.
export STEMQ_DATA=/path/to/datasets            # combined_masks_<blur>_diskR1_cal.h5
export STEMQ_CKPT=/path/to/checkpoints         # training checkpoints (member_0k.pt)
export STEMQ_PY_CPU=python                     # env with requirements.txt
export STEMQ_PY_GPU=python                     # env with requirements.txt + requirements-gpu.txt
stemq_setup_cpu() { :; }                       # e.g. module load ...; conda activate ...
stemq_setup_gpu() { :; }                       # e.g. module load cuda/12.x
stemq_setup_profiler() { :; }                  # make nsys/ncu available (recent enough for your GPU driver)
export NCU_REPORT_PY=/path/to/nsight-compute/extras/python   # for scripts/profile_report.py (ncu_report module)
