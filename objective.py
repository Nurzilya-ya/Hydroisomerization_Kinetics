"""Целевая функция кинетической модели."""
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
