import numpy as np
from numba import njit
import time 

N = 128
h = 1/127
lam2  = 0.25
n_steps = 1015


u_old = np.zeros((N,N,N))
u = np.zeros((N,N,N))
u_new = np.zeros((N,N,N))

s = np.sin(np.pi * np.arange(N) * h)
s[0] = 0.0
s[-1] = 0.0  

#u^0 now has all the initial conditions for x,y, and z
u_old[:, :, :] = s[:, None, None] * s[None, :, None] * s[None, None, :]



u[1:-1, 1:-1, 1:-1] = (
    u_old[1:-1, 1:-1, 1:-1]
    + 0.125 * (
        u_old[2:,   1:-1, 1:-1] + u_old[:-2,  1:-1, 1:-1]
        + u_old[1:-1, 2:,   1:-1] + u_old[1:-1, :-2,  1:-1]
        + u_old[1:-1, 1:-1, 2:  ] + u_old[1:-1, 1:-1, :-2 ]
        - 6.0 * u_old[1:-1, 1:-1, 1:-1]
    )
)

#which version is actually faster
def update(u_old, u, u_new, lam2):
    u_new[1:-1, 1:-1, 1:-1] = (
        2.0 * u[1:-1, 1:-1, 1:-1]
        - u_old[1:-1, 1:-1, 1:-1]
        + lam2 * (
            u[2:,   1:-1, 1:-1] + u[:-2,  1:-1, 1:-1]
            + u[1:-1, 2:,   1:-1] + u[1:-1, :-2,  1:-1]
            + u[1:-1, 1:-1, 2:  ] + u[1:-1, 1:-1, :-2 ]
            - 6.0 * u[1:-1, 1:-1, 1:-1]
        )
    )
    return u_new


@njit
def update_nb(u_old, u, u_new, lam2):
    for i in range(1, N-1):
        for j in range(1, N-1):
            for k in range(1, N-1):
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

#turns out the numba one is faster which you can check by replacing the functions in this solver
@njit
def solver(u_old, u, u_new, lam2, n_steps):
    for _ in range(n_steps):
        update_nb(u_old, u, u_new, lam2)
        u_old, u, u_new = u, u_new, u_old
    return u




t1 = time.time()
u_final = solver(u_old, u, u_new, lam2, n_steps)
t2 = time.time()
print(t2-t1)
u_exact = np.cos(np.pi * np.sqrt(3.0) * 4.0) * (
    s[:, None, None] * s[None, :, None] * s[None, None, :]
)

print(np.max(np.abs(u_final - u_exact)))
print(np.shape(u_exact))