"""Отбор 10+5 чувствительных параметров, генетический поиск и уточнение МНК."""

import numpy as np
from scipy.optimize import least_squares

import data
from genetic import genetic_search
from model import parameters, solve
from objective import GROUPS, residual, sensitivity

ALL_STAGES = np.arange(len(data.NAMES))
NO_ENERGIES = np.array([], dtype=int)
FULL = np.ones(len(data.T_C), dtype=bool)
RATE_WIDTH = np.log(10.0)
ENERGY_WIDTH = 8.0
REGULARIZATION = 0.003
SEEDS = (42, 43)
GENERATIONS = 10
POPULATION = 8
LOCAL_LIMIT = 25


def predict(energy, ln_a, mask):
    """Решаем прямую задачу в экспериментальные моменты времени."""
    return np.array([solve(t, energy, ln_a, data.EX_T) for t in data.T_C[mask]])


def energy_selection(rates, count, rate_jacobian, evaluate):
    """Отбираем направления E, дающие независимое изменение невязок."""
    basis, _ = np.linalg.qr(rate_jacobian[:, rates], mode="reduced")
    directions = []
    step = np.zeros(len(rates) + 1)
    step[-1] = 0.015

    for stage in rates:
        energy = np.array([stage])
        direction = ((evaluate(step, rates, energy) - evaluate(-step, rates, energy))
                     / (2 * step[-1])).ravel()
        directions.append(direction - basis @ (basis.T @ direction))

    work = np.column_stack(directions)
    selected = []
    for _ in range(count):
        norms = np.linalg.norm(work, axis=0)
        norms[selected] = -1
        i = int(np.argmax(norms))
        if norms[i] < 1e-8:
            raise RuntimeError("Недостаточно независимых направлений чувствительности E.")
        selected.append(i)
        q = work[:, i] / norms[i]
        work -= np.outer(q, q @ work)

    return rates[selected]


def select_stages(evaluate):
    """Отбираем 10 направлений ln k и сразу 5 независимых энергий из них."""
    rates, _, matrix = sensitivity(lambda x: evaluate(x, ALL_STAGES, NO_ENERGIES), 10)
    if len(rates) != 10:
        raise RuntimeError("Недостаточно независимых направлений чувствительности.")
    energies = energy_selection(rates, 5, matrix, evaluate)
    return rates, energies


def fit_model(train):
    """Подбираем параметры только по температурам, включённым в train."""
    def evaluate(changes, rates, energies):
        energy, ln_a = parameters(changes, rates, energies)
        return residual(predict(energy, ln_a, train), train)

    rates, energies = select_stages(evaluate)
    print("Направления поправок ln k(330 °C):", ", ".join(data.NAMES[i] for i in rates))
    print("Подбираемые E:", ", ".join(data.NAMES[i] for i in energies))

    lower = np.r_[np.full(len(rates), -RATE_WIDTH),
                  np.maximum(-ENERGY_WIDTH, -data.E[energies])]
    upper = np.r_[np.full(len(rates), RATE_WIDTH), np.full(len(energies), ENERGY_WIDTH)]
    residual_count = int(train.sum()) * len(data.EX_T) * len(GROUPS)

    def penalized(changes):
        try:
            errors = evaluate(changes, rates, energies).ravel()
            if not np.all(np.isfinite(errors)):
                raise FloatingPointError
        except (RuntimeError, ValueError, FloatingPointError):
            errors = np.full(residual_count, 1e3)

        # Регуляризация первоначальной версии: умеренный штраф за поправки.
        penalty = np.sqrt(residual_count * REGULARIZATION / len(changes)) * changes / upper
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
