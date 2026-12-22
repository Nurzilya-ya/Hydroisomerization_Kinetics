"""Прямая задача: 15 уравнений кинетической модели и жёсткий решатель BDF."""
import numpy as np
from scipy.integrate import solve_ivp

import data

T_REF = 603.15


def solve(temp_c, energy, ln_a, times, *, method="BDF"):
    kelvin = temp_c + 273.15
    k = dict(zip(data.NAMES, np.exp(ln_a - energy / (data.R * kelvin))))

    def kinetics(t, y):
        y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15 = y
        w1 = k['1'] * y1 - k['-1'] * y7 * y4
        w2 = k['2'] * y7 - k['-2'] * y8
        w3 = k['3'] * y8 - k['-3'] * y9
        w4 = k['4'] * y8 - k['-4'] * y10
        w5 = k['5'] * y9 - k['-5'] * y10
        w6 = k['6'] * y8
        w7 = k['7'] * y9
        w8 = k['8'] * y10
        w9 = k['9'] * y9 - k['-9'] * y13
        w10 = k['10'] * y10 - k['-10'] * y14
        w11 = k['11'] * y12
        w12 = k['12'] * y11 * y4
        w13 = k['13'] * y13 * y4 - k['-13'] * y2
        w14 = k['14'] * y14 * y4 - k['-14'] * y3
        w15 = k['15'] * y15 * y4

        dy1 = -w1
        dy2 = w13
        dy3 = w14
        dy4 = w1 - w12 - w13 - w14 - w15
        dy5 = w12
        dy6 = w15
        dy7 = w1 - w2
        dy8 = w2 - w3 - w4 - w6
        dy9 = w3 - w5 - w7 - w9
        dy10 = w4 + w5 - w8 - w10
        dy11 = w6 + w7 + w8 - w12
        dy12 = w6 + w7 + w8 - w11
        dy13 = w9 - w13
        dy14 = w10 - w14
        dy15 = w11 - w15
        return [dy1, dy2, dy3, dy4, dy5, dy6, dy7, dy8, dy9, dy10,
                dy11, dy12, dy13, dy14, dy15]

    solution = solve_ivp(kinetics, (0, float(times[-1])), data.Y0, t_eval=times,
                         method=method, rtol=1e-6, atol=1e-10)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[:6].T


def parameters(changes, rate_indices, energy_indices):
    """Преобразуем поправки к ln k при 330 °C и E (ккал/моль) в A и E."""
    energy = data.E.copy()
    ln_a = data.LN_A.copy()
    ln_a[rate_indices] += changes[:len(rate_indices)]
    shifts = changes[len(rate_indices):]
    energy[energy_indices] += shifts
    ln_a[energy_indices] += shifts / (data.R * T_REF)
    return energy, ln_a


