"""
Resource Distribution: DP on a Discrete Grid
Maximise total income from investing Z=12 units over N=3 periods.

Each period: invest Y in sphere A (income g(Y)), rest X-Y in sphere B (income h(X-Y)).
New resource for the next period: X_new = alpha*Y + beta*(X-Y)

Income functions:
  g(Y)    = 3*Y + 0.25*Y^2
  h(X-Y)  = 4*(X-Y) + 0.2*(X-Y)^2

Parameters: Z=12, N=3, alpha=0.55, beta=0.45
State grid: X in {0, 3, 6, 9, 12},  control step DY=1

Bellman equations:
  F1(X) = max_{0<=Y<=X} [ g(Y) + h(X-Y) ]
  Fk(X) = max_{0<=Y<=X} [ g(Y) + h(X-Y) + F_{k-1}(alpha*Y + beta*(X-Y)) ]

Libraries:
  - numpy              : state/control grid, DP tables (np.array, np.interp)
  - pandas             : structured table output
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

# parameters
Z = 12     # initial resource
N = 3      # number of periods
alpha = 0.55   # return coefficient for sphere A investment
beta = 0.45   # return coefficient for sphere B investment
DY = 1      # step for control variable Y search

# State grid (X values tracked in the DP table)
X_grid = np.array([0, 3, 6, 9, 12], dtype=float)

# Income functions
def g(Y):
    """Income from investing Y in sphere A (high-performance cluster)."""
    return 3.0 * Y + 0.25 * Y**2

def h(XY):
    """Income from investing X-Y in sphere B (standard servers)."""
    return 4.0 * XY + 0.2 * XY**2

def transition(Y: float, X: float) -> float:
    """Next-period resource after investments."""
    return alpha * Y + beta * (X - Y)   # = 0.1*Y + 0.45*X


def optimise_stage(X: float, F_prev_vals: np.ndarray) -> tuple:
    """
    For a given state X and previous-stage values on X_grid,
    find Y* in {0, 1, ..., floor(X)} that maximises total income.
    Uses np.interp for off-grid evaluation of F_{k-1}.
    """
    best_val = -np.inf
    best_Y = 0.0
    for Y in np.arange(0.0, X + DY, DY):
        XY = X - Y
        Xnext = transition(Y, X)
        # Linear interpolation of F_{k-1} at next state (may be off-grid)
        F_prev_at_next = float(np.interp(Xnext, X_grid, F_prev_vals))
        total = g(Y) + h(XY) + F_prev_at_next
        if total > best_val:
            best_val = total
            best_Y = Y
    return best_val, best_Y


def run():
    print("Задача распределения ресурсов: ДП на дискретной сетке")
    print(f"\nZ={Z},  N={N},  alpha={alpha},  beta={beta},  ΔY={DY}")
    print(f"Сетка состояний: {X_grid.tolist()}")
    print("g(Y)   = 3Y + 0.25Y^2")
    print("h(X-Y) = 4(X-Y) + 0.2(X-Y)^2")
    print("X_нов  = 0.55Y + 0.45(X-Y)")

    # DP tables:
    #   F_table[k, xi]  — optimal N-k remaining periods income at X_grid[xi]
    #   Y_table[k, xi]  — optimal Y for that state
    # k=0: boundary (no periods left, income = 0)
    # k=1..N: filled forward
    nX = len(X_grid)
    F_table = np.zeros((N + 1, nX))   # F_table[0] = 0 everywhere
    Y_table = np.zeros((N + 1, nX))

    for k in range(1, N + 1):
        for xi, X in enumerate(X_grid):
            F_table[k, xi], Y_table[k, xi] = optimise_stage(X, F_table[k - 1])

    # Print tables Fk(X) and Yk*(X)
    for k in range(1, N + 1):
        df = pd.DataFrame({
            "X":        X_grid,
            f"F{k}(X)": np.round(F_table[k], 3),
            f"Y{k}*(X)": Y_table[k],
            "X-Y":      X_grid - Y_table[k],
        })
        print(f"\nЭтап k = {k}")
        print(df.to_string(index=False))

    # Backward pass: recover optimal trajectory from Z = 12
    print(f"\nОбратный ход: оптимальная траектория для Z = {Z}")
    X_cur = float(Z)
    traj  = []
    total = 0.0

    for k in range(N, 0, -1):
        # Evaluate optimal Y at current X (interpolate if off-grid)
        Y_cur = float(np.interp(X_cur, X_grid, Y_table[k]))
        Y_cur = max(0.0, min(round(Y_cur), X_cur))  # snap to integer, clamp
        XY = X_cur - Y_cur
        inc = g(Y_cur) + h(XY)
        total += inc
        X_next = transition(Y_cur, X_cur)
        traj.append({
            "Период":  N - k + 1,
            "X":       round(X_cur,  3),
            "Y* (A)":  Y_cur,
            "X-Y (B)": round(XY,     3),
            "g(Y)":    round(g(Y_cur), 3),
            "h(X-Y)":  round(h(XY),   3),
            "Доход":   round(inc,     3),
            "X_след":  round(X_next,  3),
        })
        X_cur = X_next

    df_traj = pd.DataFrame(traj)
    print(df_traj.to_string(index=False))
    print(f"\nОптимальный суммарный доход за {N} периода: {round(total, 3)}")
    print(f"(Значение ДП: F{N}({Z}) = {round(F_table[N, -1], 3)})")

    # Trade-off note
    print("\nАнализ компромисса")
    print(f"ΔY = {DY}: поиск Y по целым значениям.")
    print("Уменьшение ΔY повышает точность, но увеличивает сложность O(X/ΔY) на узел.")
    print("Сфера A (g) имеет квадратичный рост — выгодна при больших Y.")
    print("Сфера B (h) тоже квадратична — оптимальное разбиение балансирует предельные доходы.")


if __name__ == "__main__":
    run()
