#!/bin/bash
#SBATCH --job-name=prof_gpu
#SBATCH --time=01:00:00
# partitions: adjust to your cluster (H100 to match the benchmark numbers)
#SBATCH --partition=gpu-h100-80g
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/prof_gpu_%j.out
# GPU profiling: (1) TensorRT inspector + per-layer times + CUDA Graphs + torch.profiler,
# (2) Nsight Systems timeline, (3) Nsight Compute per-kernel hardware counters.  usage: sbatch slurm/profile_gpu.sh
cd "$SLURM_SUBMIT_DIR"                                    # submit from the repository root
[ -f slurm/local_env.sh ] && source slurm/local_env.sh
type stemq_setup_gpu &>/dev/null && stemq_setup_gpu
PY=${STEMQ_PY_GPU:-python}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export LD_LIBRARY_PATH=$($PY -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), \"lib\"))"):$LD_LIBRARY_PATH
OUT=logs/prof; mkdir -p $OUT; J=${SLURM_JOB_ID:-local}
echo "== 1. full"; $PY -u scripts/profile_gpu.py --mode full
type stemq_setup_profiler &>/dev/null && stemq_setup_profiler       # newer Nsight tools
echo "== 2. nsys"; nsys --version
nsys profile -t cuda,nvtx -o $OUT/nsys_$J --export=sqlite --force-overwrite=true \
     $PY -u scripts/profile_gpu.py --mode trace --iters 20 || echo "nsys failed"
echo "== 3. ncu"; ncu --version
ncu --nvtx $(for b in pytorch_fp32 trt_fp16 trt_int8; do for n in 1 32; do printf -- '--nvtx-include %s_b%s/ ' $b $n; done; done) \
    --section SpeedOfLight --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum \
    --export $OUT/ncu_$J --force-overwrite \
    $PY -u scripts/profile_gpu.py --mode trace --iters 1 --backends pytorch_fp32,trt_fp16,trt_int8 || echo "ncu failed"
echo "== 4. report"; $PY scripts/profile_report.py
ls -la $OUT
