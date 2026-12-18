#!/bin/bash
#SBATCH --job-name=trt_int8
#SBATCH --time=01:00:00
# partitions: adjust to your cluster
#SBATCH --partition=gpu-a100-80g,gpu-h100-80g
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/trt_int8_%j.out
# ModelOpt INT8 PTQ -> Q/DQ ONNX -> TensorRT INT8 engines; accuracy on held-out windows; benchmark
cd "$SLURM_SUBMIT_DIR"                                    # submit from the repository root
[ -f slurm/local_env.sh ] && source slurm/local_env.sh
type stemq_setup_gpu &>/dev/null && stemq_setup_gpu
PY=${STEMQ_PY_GPU:-python}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# cuDNN 9 for ONNX Runtime's CUDA provider comes from the torch wheel
export LD_LIBRARY_PATH=$($PY -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), \"lib\"))"):$LD_LIBRARY_PATH
$PY -u scripts/trt_int8_modelopt.py "$@"
