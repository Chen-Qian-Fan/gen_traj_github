#!/usr/bin/env python3
"""
foil_aero_forces.py

Compute lift (L) and drag (D) for foil simulation according to formulas (1)–(4):

  L = ½ · C_L′ · ρ · V² · S
  D = ½ · C_D′ · ρ · V² · S

where
  C_L′ = a_L · C_L(α)
  C_D′ = a_D · C_D(α)

and C_L(α), C_D(α) are looked up (and interpolated) from one of two tables.

Default parameters:
  ρ = 1.205 kg/m³
  a_L = a_D = 1.0 (ignition‐phase correction factors)
"""

import numpy as np
import matplotlib.pyplot as plt

# === coefficient tables (angles in radians) ===
ALPHA_TABLES = [
    np.deg2rad(np.array([0, 10, 20, 30, 40, 45, 50, 60, 70, 80, 90])),
    np.deg2rad(np.array([0, 10, 20, 30, 40, 45, 50, 60, 70, 80, 90]))
]

CL_TABLES = [
    np.array([ 0.0,  0.4,  0.8, 1.0, 1.0, 0.9, 0.9, 0.7, 0.5, 0.3, 0.0]),
    np.array([ 0.0,  0.3,  0.4, 0.3, 0.0, -0.2, -0.3, -0.15, 0.0, 0.1, 0.0])
]

CD_TABLES = [
    np.array([ 0.0,  0.0,  0.3, 0.6, 0.8, 0.9, 1.0, 1.3, 1.5, 1.7, 1.9]),
    np.array([ 0.0,  0.0, 0.15,0.16, 0.0, -0.2,-0.4,-0.3, 0.03,0.6, 1.0])
]

def choose_tables(count):
    """
    Randomly assign one of the two coefficient tables to each foil.

    Parameters
    ----------
    count : int
        Number of foils.

    Returns
    -------
    table_idx : ndarray of shape (count,)
        Each entry is 0 or 1, indicating which table to use per foil.
    """
    return np.random.randint(0, 2, size=count)

def compute_coefficients(alpha, table_idx, a_L=1.0, a_D=1.0):
    """
    Interpolate C_L(α) and C_D(α) from the assigned tables and apply corrections.
    """
    # 支持单片(alpha 1D)和批量(alpha 2D)两种输入
    alpha = np.atleast_2d(alpha.astype(float))  # ← 新增

    table_idx = np.array(table_idx, dtype=int)
    count, nt = alpha.shape

    CLp = np.zeros_like(alpha)
    CDp = np.zeros_like(alpha)

    for i in range(count):
        ang_tab = ALPHA_TABLES[table_idx[i]]
        cl_tab  = CL_TABLES[table_idx[i]]
        cd_tab  = CD_TABLES[table_idx[i]]

        cl_interp = np.interp(alpha[i], ang_tab, cl_tab)
        cd_interp = np.interp(alpha[i], ang_tab, cd_tab)

        CLp[i] = a_L * cl_interp
        CDp[i] = a_D * cd_interp

    return CLp, CDp


def compute_lift_drag(V, alpha, S, table_idx,
                      a_L=1.0, a_D=1.0, rho=1.205):
    """
    Compute lift and drag forces for each foil at each time.
    """
    # 支持单片(V, alpha 一维)和批量(V, alpha 二维)输入
    V     = np.atleast_2d(np.array(V, dtype=float))      # ← 新增
    alpha = np.atleast_2d(np.array(alpha, dtype=float))  # ← 新增

    table_idx = np.array(table_idx, dtype=int)

    # now V.shape == alpha.shape == (count, nt)
    CLp, CDp = compute_coefficients(alpha, table_idx, a_L, a_D)

    factor = 0.5 * rho * S * V**2
    L = CLp * factor
    D = CDp * factor

    return L, D

# Example usage with visualization
if __name__ == "__main__":
    count, nt = 5, 100
    t = np.linspace(0, 0.5, nt)

    # dummy alpha and V arrays
    alpha = np.tile(np.linspace(0, np.pi/2, nt), (count, 1))
    V     = np.tile(np.linspace(25, 35, nt), (count, 1))

    # choose tables for each foil
    idx = choose_tables(count)

    # compute lift & drag
    L, D = compute_lift_drag(V, alpha, S=0.02, table_idx=idx)

    # plot Lift
    plt.figure()
    for i in range(count):
        plt.plot(t, L[i], label=f'Foil {i+1}')
    plt.xlabel('Time [s]')
    plt.ylabel('Lift L [N]')
    plt.title('Lift vs Time for Each Foil')
    plt.legend(loc='best', fontsize='small')
    plt.grid(True)

    # plot Drag
    plt.figure()
    for i in range(count):
        plt.plot(t, D[i], label=f'Foil {i+1}')
    plt.xlabel('Time [s]')
    plt.ylabel('Drag D [N]')
    plt.title('Drag vs Time for Each Foil')
    plt.legend(loc='best', fontsize='small')
    plt.grid(True)

    plt.show()
