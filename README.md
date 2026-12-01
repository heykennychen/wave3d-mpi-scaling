# 3D Wave Equation: MPI Strong Scaling

Slab, pencil, and cube domain decompositions of a 3D wave equation solver, written with `mpi4py`, NumPy, and Numba, and benchmarked on SeaWulf (AMD EPYC 7643 "Milan", 96-core nodes).

## Problem

Solves `u_tt = u_xx + u_yy + u_zz` on the unit cube with a second-order leapfrog scheme.

- Grid: 128³, `h = 1/127`, `dt = h/2`
- Final time: t = 4 (one half step plus 1015 full steps)
- Initial condition: `sin(πx) sin(πy) sin(πz)`, zero initial velocity
- Boundaries: Dirichlet (default) or periodic (`--periodic`)

## Layout

| Path | Contents |
| --- | --- |
| `src/wave3d.py` | MPI solver |
| `src/serial_solver.py` | Standalone serial reference solver |
| `slurm/` | Job scripts: p = 1, 8, 64 on one node; p = 512 on six nodes |
| `data/` | Benchmark results (CSV) |
| `analysis/` | Notebook that builds the tables and figures |
| `figures/` | Generated plots |
| `logs/` | Slurm job output (not tracked) |

## Setup

```bash
conda env create -f environment.yml
conda activate wave3d
```

## Run

Run all commands from the repository root.

```bash
mpirun -np 8 python src/wave3d.py --px 4 --py 2 --pz 1 --trials 5
python src/serial_solver.py
```

`px * py * pz` must equal the number of MPI ranks, and each should divide 128. `--csv PATH` appends a result row to `PATH`.

On SeaWulf:

```bash
module load slurm
sbatch slurm/wave3d_1node.slurm
sbatch slurm/wave3d_512.slurm
```

The job scripts overwrite the matching CSV in `data/`.

## Analysis

```bash
jupyter lab analysis/problem_5_1_analysis_new.ipynb
```

The notebook reads `../data/` and writes to `../figures/`.

## Results

Dirichlet boundaries, median of 5 trials. Speedup is relative to the p = 1 run (6.245 s).

| p | Slabs | Pencils | Cubes |
| ---: | ---: | ---: | ---: |
| 8 | 1.008 s (6.2×) | 0.940 s (6.6×) | 1.003 s (6.2×) |
| 64 | 0.431 s (14.5×) | 0.239 s (26.2×) | 0.281 s (22.2×) |
| 512 | n/a | 0.080 s (77.9×) | 0.170 s (36.7×) |

Slabs cannot use more than 128 ranks on a 128³ grid.

![Strong scaling speedup](figures/fig1_speedup.png)

### Key Findings
- **Verification:** All Dirichlet runs match the serial max error (`3.103e-5`) to 13 significant digits; periodic runs at `p = 64` agree on the same `L2` norm (`490.10`).
- **Why pencils win:** At `p = 64`, pencils edge out cubes on computation (`0.181 s` vs. `0.200 s`); at `p = 512` across 6 nodes, cubes' 6 messages/rank, non-contiguous face packing, and `reorder=False` x-neighbor stride (64 vs. 16) outweigh their 2× smaller halo volume (`t_comm` `0.160 s` vs. `0.062 s`).
- **Cache effect:** From `p = 64` to `512`, cubes' compute time drops `10.7×` vs. `4.6×` for pencils, consistent with cubes' 5 active stencil planes (`~13 KiB`) fitting inside the 32 KiB L1D cache while pencils' (`~51 KiB`) spill to L2.
