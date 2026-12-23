"""Ошибки шести концентраций с нормировкой по максимуму и двойным весом изомеров."""
import numpy as np

import data

GROUPS = ("n-C16", "mono iso-C16", "multi iso-C16", "H2", "gas", "liquid")
WEIGHTS = np.array([1., 2., 2., 1., 1., 1.])


def normalization_scale(mask):
    """Максимальные концентрации каждого вещества по указанным температурам."""
    return np.maximum(np.max(data.EXP6[mask], axis=(0, 1)), 0.003)


def residual(prediction, mask, scale):
    """Нормированные невязки; sqrt(2) удваивает квадрат ошибки изомеров."""
    return (prediction - data.EXP6[mask]) / scale * np.sqrt(WEIGHTS)
