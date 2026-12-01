#!/bin/bash
#SBATCH --job-name=wave3d-512
#SBATCH --partition=short-96core
#SBATCH --nodes=6
#SBATCH --ntasks=512
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=logs/wave3d-512-%j.out

cd "${SLURM_SUBMIT_DIR:?}"

module purge
module load slurm
module load anaconda/3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate wave3d

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SCRIPT=src/wave3d.py
OUT=data/results_512.csv
rm -f "$OUT"

mpirun -np 512 python "$SCRIPT" --px 32 --py 16 --pz 1 --trials 5 --csv "$OUT"
mpirun -np 512 python "$SCRIPT" --px 8  --py 8  --pz 8 --trials 5 --csv "$OUT"