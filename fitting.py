"""Подбор 24+24 параметров: генетический поиск и уточнение МНК."""

import numpy as np
from scipy.optimize import least_squares

import data
from genetic import genetic_search
from model import parameters, solve
from objective import GROUPS, normalization_scale, residual

ALL_STAGES = np.arange(len(data.NAMES))
FULL = np.ones(len(data.T_C), dtype=bool)
RATE_WIDTH = np.log(10.0)
ENERGY_WIDTH = 15.0
ENERGY_PENALTY_WIDTH = 8.0
REGULARIZATION = 0.003
SEEDS = (42, 43)
GENERATIONS = 10
POPULATION = 8
LOCAL_LIMIT = 30


def predict(energy, ln_a, mask):
    """Решаем прямую задачу в экспериментальные моменты времени."""
    return np.array([solve(t, energy, ln_a, data.EX_T) for t in data.T_C[mask]])


def fit_model(train):
    """Подбираем параметры только по температурам, включённым в train."""
    scale = normalization_scale(train)

    def evaluate(changes, rates, energies):
        energy, ln_a = parameters(changes, rates, energies)
        return residual(predict(energy, ln_a, train), train, scale)

    rates = ALL_STAGES
    energies = ALL_STAGES
    print("Направления поправок ln k(330 °C):", ", ".join(data.NAMES[i] for i in rates))
    print("Подбираемые E:", ", ".join(data.NAMES[i] for i in energies))

    lower = np.r_[np.full(len(rates), -RATE_WIDTH),
                  np.maximum(-ENERGY_WIDTH, -data.E[energies])]
    upper = np.r_[np.full(len(rates), RATE_WIDTH), np.full(len(energies), ENERGY_WIDTH)]
    penalty_scale = np.r_[np.full(len(rates), RATE_WIDTH),
                          np.full(len(energies), ENERGY_PENALTY_WIDTH)]
    residual_count = int(train.sum()) * len(data.EX_T) * len(GROUPS)

    def penalized(changes):
        try:
            errors = evaluate(changes, rates, energies).ravel()
            if not np.all(np.isfinite(errors)):
                raise FloatingPointError
        except (RuntimeError, ValueError, FloatingPointError):
            errors = np.full(residual_count, 1e3)

        # Регуляризация: умеренный штраф за поправки.
        penalty = np.sqrt(residual_count * REGULARIZATION / len(changes)) * changes / penalty_scale
        return np.r_[errors, penalty]

    def loss(changes):
        return float(np.sum(penalized(changes) ** 2) / residual_count)

    starts = []
    for seed in SEEDS:
        candidate = genetic_search(loss, lower, upper, GENERATIONS, POPULATION, seed)
        starts.append((loss(candidate), candidate))

    ga_loss, ga = min(starts, key=lambda item: item[0])
    local = least_squares(penalized, ga, bounds=(lower, upper), max_nfev=LOCAL_LIMIT)
    best = local.x if loss(local.x) <= ga_loss else ga
    final_loss = loss(best)
    print(f"Функция со штрафом: {ga_loss:.7g} -> {final_loss:.7g}; статус МНК {local.status}")
    return parameters(best, rates, energies), rates, energies, (ga_loss, final_loss, local.status)
