"""
Linear Programming: Software Budget Allocation Optimization
Maximize ROI F = 14x1 + 9x2 + 12x3 + 11x4 + 15x5 + 10x6

Libraries:
  - scipy.optimize.linprog : LP solver (minimization; negate objective for max)
  - numpy                  : array/matrix operations
  - pandas                 : structured output of results
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy.optimize import linprog
import pandas as pd

# Variables: x1=core, x2=API, x3=auth, x4=analytics, x5=UI, x6=monitoring

# coefficients
c = np.array([14, 9, 12, 11, 15, 10], dtype=float)
var_names = ["x1 (core)", "x2 (API)", "x3 (auth)", "x4 (anlyt)", "x5 (UI)", "x6 (mon)"]

# Inequality constraints (A_ub @ x <= b_ub)
# Rows: dev-budget | man-hours | server-cap | x2+x3<=13 | -(x1+x2+x3)<=-11 | -(x4+x5+x6)<=-8
A_ub = np.array([
    [ 3,  4,  2,  2,  2,  6],   # development budget <= 190
    [ 2,  3,  1,  4,  1,  5],   # man-hours         <= 135
    [15, 20, 10, 25,  8, 30],   # server capacity   <= 700
    [ 0,  1,  1,  0,  0,  0],   # x2+x3            <= 13
    [-1, -1, -1,  0,  0,  0],   # x1+x2+x3         >= 11 (negated)
    [ 0,  0,  0, -1, -1, -1],   # x4+x5+x6         >= 8  (negated)
], dtype=float)

b_ub = np.array([190, 135, 700, 13, -11, -8], dtype=float)

# Constraint labels for output
constraint_names = [
    "Dev budget   <= 190",
    "Man-hours    <= 135",
    "Server cap   <= 700",
    "x2+x3        <= 13",
    "x1+x2+x3     >= 11",
    "x4+x5+x6     >= 8 ",
]

# All variables non-negative
bounds = [(0, None)] * 6


def solve_lp(b_rhs=None):
    """Solve LP with given RHS vector (default = original b_ub)."""
    rhs = b_ub.copy() if b_rhs is None else b_rhs
    result = linprog(-c, A_ub=A_ub, b_ub=rhs, bounds=bounds, method="highs")
    return result


def run():
    print("Линейное программирование: распределение бюджета на разработку ПО")

    # 1. Standard form of the primal problem
    print("\n1. Прямая задача (стандартная форма)")
    print("Максимизировать: F = 14x1 + 9x2 + 12x3 + 11x4 + 15x5 + 10x6")
    print("При ограничениях:")
    print("   3x1 + 4x2 + 2x3 + 2x4 + 2x5 + 6x6  <= 190  (бюджет разработки)")
    print("   2x1 + 3x2 +  x3 + 4x4 +  x5 + 5x6  <= 135  (человеко-часы)")
    print("  15x1 +20x2 +10x3 +25x4 + 8x5 +30x6  <= 700  (серверные мощности)")
    print("         x2  + x3                       <= 13   (лимит интеграций)")
    print("   x1  + x2  + x3                       >= 11   (мин. объём ядра)")
    print("                   x4  + x5  + x6       >= 8    (баланс сервисов)")
    print("   xj >= 0,  j = 1..6")

    # 2. Solve primal; extract shadow prices (dual variables)
    print("\n2. Оптимальное решение")
    res = solve_lp()

    if res.status != 0:
        print(f"Решатель завершился с ошибкой: {res.message}")
        return

    x_opt = res.x
    F_opt = -res.fun   # negate back to maximization value

    df_sol = pd.DataFrame({
        "Переменная": var_names,
        "Оптим. значение": np.round(x_opt, 3)
    })
    print(df_sol.to_string(index=False))
    print(f"\nОптимальный ROI: F* = {F_opt:.3f} млн руб.")

    # Shadow prices: marginals of the minimization problem are d(-F)/d(b_i)
    # For the maximization interpretation: shadow_price = -marginal
    shadow = -np.array(res.ineqlin.marginals)   # rate of F increase per unit RHS

    print("\nДвойственные переменные (теневые цены)")
    df_dual = pd.DataFrame({
        "Ограничение": constraint_names,
        "Правая часть": b_ub,
        "Теневая цена": np.round(shadow, 4),
        "Активно": np.abs(A_ub @ x_opt - b_ub) < 1e-6
    })
    print(df_dual.to_string(index=False))
    print("\nИнтерпретация: теневая цена — прирост F при ослаблении ограничения")
    print("на 1 единицу (положительная => ресурс дефицитен).")

    # 3. Sensitivity analysis: +10% on each resource RHS
    print("\n3. Анализ чувствительности: увеличение каждого ресурса на 10%")
    rows = []
    for i, name in enumerate(constraint_names):
        b_new = b_ub.copy()
        b_new[i] *= 1.10          # increase this constraint's RHS by 10%
        res_new = solve_lp(b_new)
        if res_new.status == 0:
            F_new = -res_new.fun
            delta = F_new - F_opt
            rows.append({
                "Ограничение": name.strip(),
                "Стар. пр. часть": b_ub[i],
                "Новая (+10%)": round(b_new[i], 1),
                "Новый F*": round(F_new, 3),
                "ΔF": round(delta, 3),
            })
    df_sens = pd.DataFrame(rows)
    print(df_sens.to_string(index=False))
    print("\nОграничения с ΔF > 0 сдерживают рост — туда стоит инвестировать в первую очередь.")


if __name__ == "__main__":
    run()
