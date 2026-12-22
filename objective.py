"""Прежняя целевая функция и анализ чувствительности кинетических параметров."""
import numpy as np

import data

GROUPS = ("n-C16", "total iso-C16", "H2", "gas", "liquid", "mono contrast")


def residual(prediction, mask):
    """Пять ошибок концентраций и дополнительная ошибка состава изомеров."""
    total = prediction[..., 1] + prediction[..., 2]
    measured = data.EX[mask]
    groups = np.stack((prediction[..., 0], total, prediction[..., 3],
                       prediction[..., 4], prediction[..., 5]), axis=-1)
    direct = (groups - measured) / np.maximum(measured, 0.003)
    contrast = prediction[..., 1] - total * data.D_PCT[mask] / 100
    composition = contrast / np.maximum(measured[..., 1], 0.003)
    return np.concatenate((direct, composition[..., None]), axis=-1)


def sensitivity(evaluate, count):
    """Центральные разности и последовательный отбор независимых направлений."""
    parameter_count = len(data.NAMES)
    step = 0.003
    columns = []
    for index in range(parameter_count):
        change = np.zeros(parameter_count)
        change[index] = step
        columns.append(((evaluate(change) - evaluate(-change)) / (2 * step)).ravel())
    matrix = np.column_stack(columns)
    work = matrix.copy()
    selected, pivots = [], []
    for _ in range(count):
        norms = np.linalg.norm(work, axis=0)
        norms[selected] = -1
        index = int(np.argmax(norms))
        if norms[index] < 1e-8:
            break
        direction = work[:, index] / norms[index]
        work -= np.outer(direction, direction @ work)
        selected.append(index)
        pivots.append(norms[index])
    return np.array(selected, dtype=int), pivots, matrix
