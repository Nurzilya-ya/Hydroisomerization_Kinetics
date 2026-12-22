"""Вещественный генетический алгоритм для подбора кинетических параметров."""

import numpy as np


def genetic_search(objective, lower, upper, generations, size, seed):
    rng = np.random.default_rng(seed)
    population = rng.uniform(lower, upper, (size, len(lower)))
    population[0] = 0.0  # Нулевые поправки означают параметры статьи.
    scores = np.array([objective(candidate) for candidate in population])

    def select():
        # Турнирный отбор: из трёх случайных особей выбираем лучшую.
        entrants = rng.integers(size, size=3)
        return population[entrants[np.argmin(scores[entrants])]]

    for generation in range(1, generations + 1):
        elite = np.argmin(scores)
        children = [population[elite].copy()]

        for _ in range(size - 1):
            first, second = select(), select()
            weight = rng.random(len(lower))
            child = weight * first + (1 - weight) * second

            # Каждый параметр мутирует с вероятностью 20%.
            mutate = rng.random(len(lower)) < 0.2
            child += mutate * rng.normal(size=len(lower)) * (upper - lower) * 0.12
            children.append(np.clip(child, lower, upper))

        population = np.array(children)
        scores = np.array([scores[elite], *(objective(c) for c in children[1:])])
        print(f"Поколение {generation}: F = {scores.min():.7g}", flush=True)

    return population[np.argmin(scores)]
