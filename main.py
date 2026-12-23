"""Модель 24+24 с нормировкой по максимуму и двойным весом изомеров."""

import argparse
import matplotlib
import numpy as np

import data
from fitting import FULL, fit_model
from model import solve
from reporting import (LABEL, REFERENCE, FULL_RESULTS, load_reference, save_reference, metric_rows,
                       print_summary, fit_tables, error_tables, save_report)


def run(refit=True, show=True):
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotting import plot_comparison

    if refit:
        print("Подбираем все 24 поправки ln k и 24 энергии с параметров статьи.")
        fitted = fit_model(FULL)
        save_reference(REFERENCE / "final", fitted)
        source = "Новый расчёт: генетический алгоритм и уточнение МНК для всех 24 направлений с границами E ±15."
    else:
        print("Используем сохранённый набор параметров 24+24.")
        fitted = load_reference(REFERENCE / "final")
        source = "Повторное построение по сохранённому набору 24+24."

    folder = FULL_RESULTS
    graph_folder = folder / "Графики"
    graph_folder.mkdir(parents=True, exist_ok=True)
    params, rates, energies, meta = fitted
    rows = metric_rows("article", (data.E, data.LN_A), FULL)
    rows += metric_rows(LABEL, params, FULL)
    print_summary(rows)

    times = np.linspace(0, 60, 201)
    graph_names = []
    for i, temperature in enumerate(data.T_C):
        figure = plot_comparison(i, times, solve(temperature, data.E, data.LN_A, times),
                                 solve(temperature, *params, times))
        name = f"{temperature}C.png"
        figure.savefig(graph_folder / name, dpi=150)
        graph_names.append(name)
        if not show:
            plt.close(figure)

    text = (source + " Подбор по всем четырём температурам. Функция ошибки: "
            "шесть отдельных концентраций, нормировка по максимуму и вес 2 для обоих изомеров; MSE в таблицах без штрафа. "
            "E выражена в ккал/моль. В графиках водород показан от 0,5 до 1,0, как в статье.")
    save_report(folder, "Подбор 24+24 (вес изомеров 2) — основной расчёт", text,
                error_tables(rows) + fit_tables(params, rates, energies, meta), graph_names)
    print(f"Обновлены графики и таблицы: {folder}")
    print(f"Общий отчёт: {folder / 'Отчет.html'}")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--saved", action="store_true", help="Быстро построить по сохранённому набору")
    mode.add_argument("--fit", action="store_true", help="Выполнить новый подбор (по умолчанию)")
    parser.add_argument("--no-show", action="store_true", help="Сохранить графики без открытия окон")
    args = parser.parse_args()
    run(refit=not args.saved, show=not args.no_show)
