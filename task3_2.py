"""
Nonlinear DP: Numerical Solution of a Convex Problem
Minimize total processing cost over N=3 stages starting from X=6 TB.

Stage cost:  stage_cost(Y, X) = Y^2 + 2*(X-Y)^2
Transition:  X_next = 0.7*Y + 0.3*(X-Y)   (resource after processing)

Bellman equations:
  F1(X) = min_{0<=Y<=X} [ Y^2 + 2*(X-Y)^2 ]
  Fk(X) = min_{0<=Y<=X} [ Y^2 + 2*(X-Y)^2 + F_{k-1}(0.7Y + 0.3*(X-Y)) ]

Libraries:
  - numpy                      : grid generation and table storage
  - scipy.interpolate.interp1d : linear interpolation of F_{k-1} at off-grid points
  - pandas                     : table output
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy.interpolate import interp1d
import pandas as pd

# Problem parameters
N = 3       # number of stages
X_init = 6       # initial data volume, TB
h = 1       # grid step
alpha = 0.7     # fraction of Y retained
beta = 0.3     # fraction of (X-Y) retained → transition coeff on Y: 0.4

# State grid: X in {0, 1, 2, ..., X_init}
X_grid = np.arange(0, X_init + h, h, dtype=float)   # [0,1,2,3,4,5,6]


def stage_cost(Y: float, X: float) -> float:
    """Immediate cost at one stage: high-performance (Y) + standard (X-Y)."""
    return Y**2 + 2.0 * (X - Y)**2


def next_state(Y: float, X: float) -> float:
    """Resource volume carried to the next stage after processing."""
    return alpha * Y + beta * (X - Y)   # = 0.4*Y + 0.3*X


def run():
    print("Нелинейное ДП: численное решение выпуклой задачи")
    print(f"\nN={N} этапа,  X0={X_init} ТБ,  шаг сетки h={h}")
    print("Стоимость этапа: f(Y,X) = Y^2 + 2*(X-Y)^2")
    print("Переход:         X_след = 0.7Y + 0.3(X-Y)")

    # DP tables: F[k] and Y_opt[k], indexed by position in X_grid
    F = np.full((N + 1, len(X_grid)), np.inf)
    Y_opt = np.zeros((N + 1, len(X_grid)))
    F[0, :] = 0.0    # boundary: no stages left → zero cost

    # ------------------------------------------------------------------
    # Forward fill: k = 1..N
    # For each stage k, scan all X in the grid.
    # For F_{k-1} at off-grid points use linear interpolation.
    # ------------------------------------------------------------------
    for k in range(1, N + 1):
        # Build interpolator for the previous stage values
        F_prev_interp = interp1d(
            X_grid, F[k - 1],
            kind="linear",
            fill_value="extrapolate"  # handles near-boundary points
        )

        for xi, X in enumerate(X_grid):
            best_cost = np.inf
            best_Y = 0.0
            # Search Y on the same grid within [0, X]
            for Y in np.arange(0.0, X + h, h):
                xn = next_state(Y, X)
                cost = stage_cost(Y, X) + float(F_prev_interp(xn))
                if cost < best_cost:
                    best_cost = cost
                    best_Y = Y

            F[k, xi] = best_cost
            Y_opt[k, xi] = best_Y

    # Print DP tables Fk(X) and Yk(X)
    print("\nТаблицы ДП: Fk(X) и Yk*(X)")
    for k in range(1, N + 1):
        df = pd.DataFrame({
            "X": X_grid,
            f"F{k}(X)": np.round(F[k], 4),
            f"Y{k}*(X)": Y_opt[k],
        })
        print(f"\nЭтап k = {k}:")
        print(df.to_string(index=False))

    # Backward pass: recover optimal trajectory from X = X_init
    print(f"\nОбратный ход: оптимальная траектория для X0 = {X_init}")
    X_cur = float(X_init)
    total = 0.0
    traj = []

    for k in range(N, 0, -1):
        # Find optimal Y for current X (may be off-grid → interpolate Y_opt)
        Y_interp_fn = interp1d(X_grid, Y_opt[k], kind="linear",
                               fill_value="extrapolate")
        Y_cur  = float(Y_interp_fn(X_cur))
        Y_cur  = max(0.0, min(Y_cur, X_cur))   # clamp to [0, X]

        cost   = stage_cost(Y_cur, X_cur)
        X_next = next_state(Y_cur, X_cur)
        total += cost
        traj.append({
            "Этап": N - k + 1,
            "X":      round(X_cur,  4),
            "Y*":     round(Y_cur,  4),
            "X-Y":    round(X_cur - Y_cur, 4),
            "X_след": round(X_next, 4),
            "Затраты": round(cost,  4),
        })
        X_cur = X_next

    df_traj = pd.DataFrame(traj)
    print(df_traj.to_string(index=False))
    print(f"\nМинимальные суммарные затраты: {total:.4f}")
    print(f"(Значение ДП: F{N}({X_init}) = {F[N, -1]:.4f})")

    # Convexity justification (second derivative of stage cost)
    print("\nПроверка выпуклости")
    print("Стоимость этапа f(Y,X) = Y^2 + 2*(X-Y)^2")
    print("d^2f/dY^2 = 2 + 4 = 6 > 0  =>  f строго выпукла по Y.")
    print("Сумма выпуклых функций выпукла => Fk(X) выпукла для всех k.")


if __name__ == "__main__":
    run()
