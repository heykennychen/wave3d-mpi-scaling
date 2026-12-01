#!/bin/bash
#SBATCH --job-name=wave3d-1node
#SBATCH --partition=short-96core
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=logs/wave3d-1node-%j.out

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
OUT=data/results_1node.csv
rm -f "$OUT"

# Task (2): Dirichlet p = 1, 8, 64
mpirun -np 1  python "$SCRIPT" --px 1  --py 1 --pz 1 --trials 5 --csv "$OUT"
mpirun -np 8  python "$SCRIPT" --px 8  --py 1 --pz 1 --trials 5 --csv "$OUT"
mpirun -np 8  python "$SCRIPT" --px 4  --py 2 --pz 1 --trials 5 --csv "$OUT"
mpirun -np 8  python "$SCRIPT" --px 2  --py 2 --pz 2 --trials 5 --csv "$OUT"
mpirun -np 64 python "$SCRIPT" --px 64 --py 1 --pz 1 --trials 5 --csv "$OUT"
mpirun -np 64 python "$SCRIPT" --px 8  --py 8 --pz 1 --trials 5 --csv "$OUT"
mpirun -np 64 python "$SCRIPT" --px 4  --py 4 --pz 4 --trials 5 --csv "$OUT"

# Task (4): Periodic p = 64
mpirun -np 64 python "$SCRIPT" --px 64 --py 1 --pz 1 --periodic --trials 5 --csv "$OUT"
mpirun -np 64 python "$SCRIPT" --px 8  --py 8 --pz 1 --periodic --trials 5 --csv "$OUT"
mpirun -np 64 python "$SCRIPT" --px 4  --py 4 --pz 4 --periodic --trials 5 --csv "$OUT"