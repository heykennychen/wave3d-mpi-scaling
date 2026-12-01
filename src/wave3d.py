from mpi4py import MPI
import numpy as np
from numba import jit
import argparse, csv, os

parser = argparse.ArgumentParser()
parser.add_argument("--px", type=int, default=1)
parser.add_argument("--py", type=int, default=1)
parser.add_argument("--pz", type=int, default=1)
parser.add_argument("--periodic", action="store_true")
parser.add_argument("--trials", type=int, default=5)
parser.add_argument("--csv", type=str, default="")
args = parser.parse_args()

px, py, pz, periodic = args.px, args.py, args.pz, args.periodic
assert px * py * pz == MPI.COMM_WORLD.Get_size(), "px*py*pz must match MPI size"

N = 128
h = 1/127
lam2  = 0.25
n_steps = 1015


cart = MPI.COMM_WORLD.Create_cart(dims=(px, py, pz), periods=(periodic, periodic, periodic), reorder=False)
rank = cart.Get_rank()
(rx,ry,rz) = cart.Get_coords(rank)
(xm, xp), (ym, yp), (zm, zp) = cart.Shift(0,1), cart.Shift(1,1), cart.Shift(2,1)

nbrs = (xm, xp, ym, yp, zm, zp)
def axis_bounds(r, p_dim, n_local, periodic):
    start = 1 + int(not periodic and r == 0)
    end = n_local + 1 - int(not periodic and r == p_dim - 1)
    return start, end

nx, ny, nz = N // px, N // py, N // pz
i0, j0, k0 = rx * nx, ry * ny, rz * nz

i_start, i_end = axis_bounds(rx, px, nx, periodic)
j_start, j_end = axis_bounds(ry, py, ny, periodic)
k_start, k_end = axis_bounds(rz, pz, nz, periodic)

bounds = (i_start, i_end, j_start, j_end, k_start, k_end)
u_old = np.zeros((nx + 2, ny + 2, nz + 2))
u = np.zeros((nx + 2, ny + 2, nz + 2))
u_new = np.zeros((nx + 2, ny + 2, nz + 2))

s = np.sin(np.pi * np.arange(N) * h)
s[0] = 0.0
s[-1] = 0.0  
sx = s[i0 : i0 + nx]
sy = s[j0 : j0 + ny]
sz = s[k0 : k0 + nz]
#u^0 now has all the initial conditions for x,y, and z
u_old[1:-1, 1:-1, 1:-1] = sx[:, None, None] * sy[None, :, None] * sz[None, None, :]


@jit
def half_step(u_old, u, lam2, bounds):
    i_start, i_end, j_start, j_end, k_start, k_end = bounds
    for i in range(i_start, i_end):
        for j in range(j_start, j_end):
            for k in range(k_start, k_end):
                u[i, j, k] = u_old[i, j, k] + 0.5 * lam2 * (u_old[i+1, j, k] + u_old[i-1, j, k] + u_old[i, j+1, k] + u_old[i, j-1, k] + u_old[i, j, k+1] + u_old[i, j, k-1] - 6 * u_old[i, j, k])


bufs = {'ys_m': np.zeros((nx, nz)), 'ys_p': np.zeros((nx, nz)), 'yr_m': np.zeros((nx, nz)), 'yr_p': np.zeros((nx, nz)), 
        'zs_m': np.zeros((nx, ny)), 'zs_p': np.zeros((nx, ny)),'zr_m': np.zeros((nx, ny)),'zr_p': np.zeros((nx, ny))}
def exchange_ghost(u, cart, xm, xp, ym, yp, zm, zp):
    reqs = []
    #If the neighbor you receive stuff from is also yourself (periodic = true / wrap around)
    if xm == rank:
        u[0, 1:-1, 1:-1] = u[-2, 1:-1, 1:-1]
        u[-1, 1:-1, 1:-1] = u[1, 1:-1, 1:-1]
    else:
        reqs.append(cart.Irecv(u[-1:, :, :], source=xp, tag=0))
        reqs.append(cart.Isend(u[1, :, :], dest=xm, tag=0))
        reqs.append(cart.Irecv(u[0, :, :], source=xm, tag=1))
        reqs.append(cart.Isend(u[-2, :, :], dest=xp, tag=1))

    if ym == rank:
        u[1:-1, 0, 1:-1] = u[1:-1, -2, 1:-1]
        u[1:-1, -1, 1:-1] = u[1:-1, 1, 1:-1]
    else:
        if ym != MPI.PROC_NULL:
            bufs["ys_m"][:, :] = u[1:-1, 1, 1:-1]
            reqs.append(cart.Irecv(bufs["yr_m"], source=ym, tag=3))
            reqs.append(cart.Isend(bufs["ys_m"], dest=ym, tag=2))
        if yp != MPI.PROC_NULL:
            bufs["ys_p"][:, :] = u[1:-1, -2, 1:-1]
            reqs.append(cart.Irecv(bufs["yr_p"], source=yp, tag=2))
            reqs.append(cart.Isend(bufs["ys_p"], dest=yp, tag=3))


    if zm == rank:
        u[1:-1, 1:-1, 0] = u[1:-1, 1:-1, -2]
        u[1:-1, 1:-1, -1] = u[1:-1, 1:-1, 1]
    else:
        if zm != MPI.PROC_NULL:
            bufs["zs_m"][:, :] = u[1:-1, 1:-1, 1]
            reqs.append(cart.Irecv(bufs["zr_m"], source=zm, tag=5))
            reqs.append(cart.Isend(bufs["zs_m"], dest=zm, tag=4))
        if zp != MPI.PROC_NULL:
            bufs["zs_p"][:, :] = u[1:-1, 1:-1, -2]
            reqs.append(cart.Irecv(bufs["zr_p"], source=zp, tag=4))
            reqs.append(cart.Isend(bufs["zs_p"], dest=zp, tag=5))

    #add that ym != rank as well since if period=true and ym = rank then this replacement happens when it shouldn't
    MPI.Request.Waitall(reqs)
    if ym != MPI.PROC_NULL and ym != rank:
        u[1:-1, 0, 1:-1] = bufs["yr_m"]
    if yp != MPI.PROC_NULL and yp != rank:
        u[1:-1, -1, 1:-1] = bufs["yr_p"]
    if zm != MPI.PROC_NULL and zm != rank:
        u[1:-1, 1:-1, 0] = bufs["zr_m"]
    if zp != MPI.PROC_NULL and zp != rank:
        u[1:-1, 1:-1, -1] = bufs["zr_p"]

@jit
def update_nb(u_old, u, u_new, lam2, bounds):
    i_start, i_end, j_start, j_end, k_start, k_end = bounds
    for i in range(i_start, i_end):
        for j in range(j_start, j_end):
            for k in range(k_start, k_end):
                u_new[i, j, k] = (
                    2.0 * u[i, j, k]
                    - u_old[i, j, k]
                    + lam2 * (
                        u[i+1, j, k] + u[i-1, j, k]
                        + u[i, j+1, k] + u[i, j-1, k]
                        + u[i, j, k+1] + u[i, j, k-1]
                        - 6.0 * u[i, j, k]
                    )
                )


def solver(u_old, u, u_new, lam2, n_steps, cart, nbrs, bounds):
    xm, xp, ym, yp, zm, zp = nbrs
    t_comp = t_comm = 0.0

    cart.Barrier()
    t_start = t0 = MPI.Wtime()

    exchange_ghost(u_old, cart, xm, xp, ym, yp, zm, zp)
    t1 = MPI.Wtime(); t_comm += t1 - t0
    half_step(u_old, u, lam2, bounds)
    t0 = MPI.Wtime(); t_comp += t0 - t1

    for _ in range(n_steps):
        exchange_ghost(u, cart, xm, xp, ym, yp, zm, zp)
        t1 = MPI.Wtime(); t_comm += t1 - t0
        update_nb(u_old, u, u_new, lam2, bounds)
        t0 = MPI.Wtime(); t_comp += t0 - t1
        u_old, u, u_new = u, u_new, u_old

    return u, t0 - t_start, t_comp, t_comm





#compile the numba programs
_d0 = np.zeros((4, 4, 4), dtype=np.float64)
_d1 = np.zeros((4, 4, 4), dtype=np.float64)
_d2 = np.zeros((4, 4, 4), dtype=np.float64)
half_step(_d0, _d1, lam2, (1, 3, 1, 3, 1, 3))
update_nb(_d0, _d1, _d2, lam2, (1, 3, 1, 3, 1, 3))

#repeat for multile trials 
u0_local = sx[:, None, None] * sy[None, :, None] * sz[None, None, :]
totals, comps, comms = [], [], []
for _ in range(args.trials):
    u_old.fill(0.0); u.fill(0.0); u_new.fill(0.0)
    u_old[1:-1, 1:-1, 1:-1] = u0_local

    u_final, t_tot, t_comp, t_comm = solver(u_old, u, u_new, lam2, n_steps, cart, nbrs, bounds)

    g_tot  = cart.reduce(t_tot,  op=MPI.MAX, root=0)
    g_comp = cart.reduce(t_comp, op=MPI.MAX, root=0)
    g_comm = cart.reduce(t_comm, op=MPI.MAX, root=0)
    if rank == 0:
        totals.append(g_tot); comps.append(g_comp); comms.append(g_comm)

#checking periodic = true and periodic = false cases
if not periodic:
    u_exact = np.cos(np.pi * np.sqrt(3.0) * 4.0) * u0_local
    local_val = np.max(np.abs(u_final[1:-1, 1:-1, 1:-1] - u_exact))
    metric = cart.reduce(local_val, op=MPI.MAX, root=0)
else:
    local_sq = np.sum(u_final[1:-1, 1:-1, 1:-1] ** 2)
    global_sq = cart.reduce(local_sq, op=MPI.SUM, root=0)
    metric = float(np.sqrt(global_sq)) if rank == 0 else None

if rank == 0:
    med_tot  = float(np.median(totals))
    med_comp = float(np.median(comps))
    med_comm = float(np.median(comms))
    bc = "periodic" if periodic else "dirichlet"
    label = "norm" if periodic else "err"
    print(f"p={px*py*pz:3d} {px}x{py}x{pz:<2d} {bc:9s} | tot={med_tot:.4f}s comp={med_comp:.4f}s comm={med_comm:.4f}s | {label}={metric:.6e}")

    if args.csv:
        write_header = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["p", "px", "py", "pz", "bc", "trials", "t_total", "t_comp", "t_comm", "err_or_norm"])
            w.writerow([px*py*pz, px, py, pz, bc, args.trials, f"{med_tot:.6f}", f"{med_comp:.6f}", f"{med_comm:.6f}", f"{metric:.12e}"])

