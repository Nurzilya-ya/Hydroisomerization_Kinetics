"""Графики прямой задачи и решения обратной задачи."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import data

LABELS = ("н-C₁₆", "Моноизомеры", "Мультиизомеры", "H₂", "Газ", "Жидкость")


def plot_comparison(index, times, article, fitted, *, validation=False):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    panels = ((0, 1, 2), (3,), (4, 5))
    titles = ("Углеводороды C₁₆", "Водород", "Продукты крекинга")
    observed = data.EXP6[index]

    for axis, columns, title in zip(axes, panels, titles):
        for color, column in zip(("tab:blue", "tab:orange", "tab:green"), columns):
            axis.plot(times, article[:, column], color=color, linestyle="--", alpha=.65)
            width = 3.8 if column == 4 else 1.4 if column == 5 else 2.
            axis.plot(times, fitted[:, column], color=color, linewidth=width, label=LABELS[column])
            axis.scatter(data.EX_T, observed[:, column], color=color,
                         marker="D" if column in (1, 2) else "o",
                         edgecolors="#222222", linewidths=.45, zorder=3)
        axis.set(title=title, xlabel="Время контакта, мин", ylabel="Мольная доля")
        axis.grid(alpha=.22)
        axis.legend(fontsize=9)

    # Рис. 4б статьи: шкала концентрации водорода от 0,5 до 1,0.
    axes[1].set_yticks(np.linspace(.5, 1., 6))
    axes[1].set_ylim(.5, 1.)
    axes[1].ticklabel_format(useOffset=False, axis="y")
    handles = [
        Line2D([], [], color="black", linestyle="--", label="Параметры статьи"),
        Line2D([], [], color="black", label="Подбор 24+24 (вес 2)"),
        Line2D([], [], color="black", marker="o", linestyle="", label="Измерения"),
        Line2D([], [], color="black", marker="D", linestyle="", label="Доли из табл. 2 × сумма"),
    ]
    axes[1].legend(handles=handles, loc="lower left", fontsize=9)
    headline = f"{data.T_C[index]} °C"
    if validation:
        headline += " — исключённая температура"
    fig.suptitle(headline, fontsize=15)
    return fig
