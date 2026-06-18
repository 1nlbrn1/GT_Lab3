"""
Equipment Replacement: Microservice Rotation Policy
Find the replacement policy maximising total profit over N=4 seasons.
Context: migrating a monolith — each microservice version decays over time.

Revenue function:  R(t) = 35 - 3.5*t   (profit at age t, mln rub.)
Migration cost:    C(t) = 5  + 2.5*t   (cost to replace at age t)
Horizon:           N = 4 seasons,  T_max = 5 (max allowed age)
Initial age:       t0 = 0

Bellman equations:
  F1(t) = max{ R(t),             R(0) - C(t) }
  Fk(t) = max{ R(t)+F_{k-1}(t+1),  R(0)-C(t)+F_{k-1}(1) }
         keep ↑                  replace ↑  (new machine: next age = 1)

Libraries:
  - numpy  : DP table initialisation (np.full, np.argmax)
  - pandas : policy and value table output
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

# parameters
N = 4     # number of seasons (decision periods)
T_max = 5     # maximum allowed age; F beyond this is 0
t0 = 0     # initial age of current microservice

def R(t: int) -> float:
    """Revenue (profit) from a microservice of age t."""
    return 35.0 - 3.5 * t

def C(t: int) -> float:
    """Cost of replacing a microservice of age t."""
    return 5.0 + 2.5 * t


def run():
    print("Задача замены оборудования: политика ротации микросервисов")
    print(f"\nR(t) = 35 - 3.5t,  C(t) = 5 + 2.5t")
    print(f"N = {N} сезона,  T_max = {T_max},  t0 = {t0}")

    # DP tables:
    #   F_table[k][t] = optimal profit over k remaining periods at age t
    #   policy[k][t]  = 0 (keep) or 1 (replace)
    # States: t = 0 .. T_max; F for t > T_max is treated as 0.
    ages = list(range(T_max + 1))   # [0, 1, 2, 3, 4, 5]

    # Initialise with -inf so out-of-range states are never chosen
    F_table = np.full((N + 1, T_max + 2), 0.0)   # extra column for t = T_max+1

    policy  = {}   # policy[(k, t)] = 0 or 1

    # Base case k = 1 (last season)
    for t in ages:
        keep = R(t)
        replace = R(0) - C(t)
        if keep >= replace:
            F_table[1, t] = keep
            policy[(1, t)] = 0
        else:
            F_table[1, t] = replace
            policy[(1, t)] = 1

    # Recursive case k = 2..N
    for k in range(2, N + 1):
        for t in ages:
            # Option 1: keep — profit R(t) + future value at age t+1
            # If t+1 > T_max: machine is at its life-end, future value = 0
            future_keep = F_table[k - 1, t + 1] if t + 1 <= T_max else 0.0
            val_keep    = R(t) + future_keep

            # Option 2: replace — pay C(t), earn R(0), future at age 1
            val_replace = R(0) - C(t) + F_table[k - 1, 1]

            if val_keep >= val_replace:
                F_table[k, t] = val_keep
                policy[(k, t)] = 0
            else:
                F_table[k, t] = val_replace
                policy[(k, t)] = 1

    # Print DP value tables Fk(t)
    print("\nТаблицы значений ДП: Fk(t)")
    rows = {}
    for t in ages:
        rows[t] = {f"F{k}(t)" : round(F_table[k, t], 2) for k in range(1, N + 1)}
    df_f = pd.DataFrame(rows).T
    df_f.index.name = "возраст t"
    print(df_f)

    # Print policy tables
    print("\nТаблицы политик: 0=держать, 1=заменить")
    rows_p = {}
    for t in ages:
        rows_p[t] = {f"k={k}": policy[(k, t)] for k in range(1, N + 1)}
    df_p = pd.DataFrame(rows_p).T
    df_p.index.name = "возраст t"
    print(df_p)

    # Backward pass: recover optimal trajectory from t0
    print(f"\nОбратный ход: оптимальная политика от t0 = {t0}")
    t_cur = t0
    total_profit = 0.0
    traj = []

    for remaining in range(N, 0, -1):
        act = policy[(remaining, t_cur)]
        profit_now = R(0) - C(t_cur) if act == 1 else R(t_cur)
        total_profit += profit_now
        traj.append({
            "Сезон":       N - remaining + 1,
            "Возраст t":   t_cur,
            "Решение":     "ЗАМЕНИТЬ" if act == 1 else "ДЕРЖАТЬ",
            "Прибыль":     round(profit_now, 2),
            "Накопл. приб.": round(total_profit, 2),
        })
        # State transition
        t_cur = 1 if act == 1 else t_cur + 1

    df_traj = pd.DataFrame(traj)
    print(df_traj.to_string(index=False))
    print(f"\nМаксимальная суммарная прибыль за {N} сезона: "
          f"{round(F_table[N, t0], 2)} млн руб.")
    print(f"Проверка накопленной прибыли:                 "
          f"{round(total_profit, 2)} млн руб.")

    # Strategy comment
    print("\nИнтерпретация стратегии")
    print("Замена оправдана, когда затраты на миграцию перекрываются выигрышем")
    print("от свежего (возраст=0) сервиса на оставшихся сезонах.")
    print("Удержание выгодно, пока деградация дохода текущего сервиса приемлема.")


if __name__ == "__main__":
    run()
