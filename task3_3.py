"""
Johnson's Algorithm: CI/CD Pipeline Scheduling
Minimize machine B idle time for N=7 build modules.
Context: compile/link on machine A, then test/deploy on machine B.

Stage A (compile+link):  A = [6, 2, 5, 9, 3, 7, 4]  minutes
Stage B (test+deploy):   B = [5, 7, 2, 1, 6, 3, 8]  minutes

Libraries:
  - collections.deque : efficient double-ended queue for sequence building
  - numpy/pandas      : tabular output and cumulative sum analysis
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

from collections import deque
import numpy as np
import pandas as pd

# Problem data (0-indexed modules)
A = [6, 2, 5, 9, 3, 7, 4]   # Stage A processing times (minutes)
B = [5, 7, 2, 1, 6, 3, 8]   # Stage B processing times (minutes)
N = len(A)


def johnson_sequence(A: list, B: list) -> list:
    """
    Johnson's algorithm for 2-machine flow-shop scheduling.
    Split jobs into two groups:
      Group 1: min(Ai, Bi) == Ai  → sort ascending by Ai, schedule first
      Group 2: min(Ai, Bi) == Bi  → sort descending by Bi, schedule last
    """
    group1 = deque()   # jobs scheduled at the front
    group2 = deque()   # jobs scheduled at the back

    # Sort indices by min(Ai, Bi) to place in correct group
    indices = sorted(range(len(A)), key=lambda i: min(A[i], B[i]))

    for i in indices:
        if A[i] <= B[i]:
            group1.append(i)    # small A: push to front
        else:
            group2.appendleft(i)  # small B: push to back (reverse order)

    return list(group1) + list(group2)


def simulate(A: list, B: list, order: list) -> dict:
    """
    Simulate two-machine scheduling for a given job order.
    Returns idle time of machine B and total makespan.
    """
    time_A = 0   # when machine A completes last job
    time_B = 0   # when machine B is free
    idle_B = 0
    finish_A = []
    start_B = []
    finish_B = []

    for i in order:
        time_A += A[i]
        s_B = max(time_A, time_B)   # B waits for A AND for its own completion
        idle_B += s_B - time_B
        time_B = s_B + B[i]
        finish_A.append(time_A)
        start_B.append(s_B)
        finish_B.append(time_B)

    return {
        "idle_B":   idle_B,
        "makespan": time_B,
        "finish_A": finish_A,
        "start_B":  start_B,
        "finish_B": finish_B,
    }


def print_schedule(order: list, sim: dict, label: str):
    """Print a Gantt-style schedule table."""
    print(f"\n{label} (порядок: {[i+1 for i in order]})")
    df = pd.DataFrame({
        "Модуль":    [i + 1 for i in order],
        "A[i]":      [A[i] for i in order],
        "B[i]":      [B[i] for i in order],
        "Конец A":   sim["finish_A"],
        "Начало B":  sim["start_B"],
        "Конец B":   sim["finish_B"],
    })
    print(df.to_string(index=False))
    print(f"  Простой машины B : {sim['idle_B']} мин")
    print(f"  Makespan (общий) : {sim['makespan']} мин")


def run():
    print("Задача Джонсона: оптимизация CI/CD пайплайна сборки ПО")
    print(f"\nN = {N} модулей")
    header = pd.DataFrame({"Модуль": range(1, N+1), "A (мин)": A, "B (мин)": B})
    print(header.to_string(index=False))

    # 1. Johnson's optimal sequence
    opt_order = johnson_sequence(A, B)
    print("\n1. Алгоритм Джонсона")
    print("Группа 1 (min=A, ставим вперёд): "
          f"{[i+1 for i in opt_order if A[i] <= B[i]]}")
    print("Группа 2 (min=B, ставим назад):  "
          f"{[i+1 for i in opt_order if A[i] > B[i]]}")
    print(f"Оптимальная последовательность: {[i+1 for i in opt_order]}")

    # 2. Simulate baseline (original 1..N) and optimal order
    base_order = list(range(N))
    sim_base = simulate(A, B, base_order)
    sim_opt  = simulate(A, B, opt_order)

    print_schedule(base_order, sim_base, "Исходный порядок (1→7)")
    print_schedule(opt_order,  sim_opt,  "Оптимальный порядок (Джонсон)")

    # 3. Idle time comparison and effectiveness
    print("\n3. Эффективность оптимизации")
    I_base = sim_base["idle_B"]
    I_opt = sim_opt["idle_B"]
    if I_base > 0:
        eff = (I_base - I_opt) / I_base * 100
        print(f"Простой машины B (исходный порядок) : {I_base} мин")
        print(f"Простой машины B (оптимальный)      : {I_opt} мин")
        print(f"Сокращение                           : {I_base - I_opt} мин  ({eff:.1f}%)")
    else:
        print("Простой машины B уже равен 0 — улучшение невозможно.")

    # 4. Applicability for L > 2 stages and heuristics
    print("\n4. Применимость алгоритма для L > 2 стадий")
    print("Точный алгоритм Джонсона применим только для L = 2 машин.")
    print("При L > 2 используются эвристики:")
    print("  а) Эвристика CDS (Кэмпбелл-Дадек-Смит): применяет алгоритм Джонсона")
    print("     к L-1 вспомогательным задачам с 2 машинами, выбирается лучший план.")
    print("  б) Эвристика NEH: сортировка по убыванию суммарного времени,")
    print("     затем жадная вставка каждой задачи в позицию с минимальным makespan.")
    print("Обе эвристики полиномиальны, но не гарантируют оптимума при L > 2.")


if __name__ == "__main__":
    run()
