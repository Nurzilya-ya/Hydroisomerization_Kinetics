"""Проверка 24+24 с двойным весом изомеров на исключённых температурах."""

import argparse
import matplotlib
import numpy as np

import data
from fitting import fit_model
from model import solve
from reporting import (LABEL, REFERENCE, VALIDATION_RESULTS, load_reference, save_reference, metric_rows,
                       print_summary, fit_tables, error_tables, save_report)


def run(temperatures, refit=True, show=False):
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotting import plot_comparison

    output = VALIDATION_RESULTS
    times = np.linspace(0, 60, 201)
    rows = []
    links = []
    for temperature in temperatures:
        train = data.T_C != temperature
        test = ~train
        folder = output / f"{temperature}C"
        graph_folder = folder / "Графики"
        graph_folder.mkdir(parents=True, exist_ok=True)
        print(f"\nОбучающие температуры: {data.T_C[train]}; проверочная: {temperature}")
        if refit:
            fitted = fit_model(train)
            save_reference(REFERENCE / "validation" / str(temperature), fitted)
            source = "Новый независимый подбор."
        else:
            fitted = load_reference(REFERENCE / "validation" / str(temperature))
            source = "Сохранённый независимый подбор."

        params, rates, energies, meta = fitted
        test_rows = metric_rows("article", (data.E, data.LN_A), test)
        test_rows += metric_rows(LABEL, params, test)
        rows.extend(test_rows)

        index = int(np.flatnonzero(test)[0])
        figure = plot_comparison(index, times, solve(temperature, data.E, data.LN_A, times),
                                 solve(temperature, *params, times), validation=True)
        name = f"Исключена_{temperature}C.png"
        figure.savefig(graph_folder / name, dpi=150)
        if not show:
            plt.close(figure)

        text = (f"{source} Обучающие температуры: {', '.join(map(str, data.T_C[train]))} °C. "
                f"Ошибка рассчитывается отдельно при {temperature} °C. При подборе "
                "используются только обучающие температуры, в том числе для вычисления максимумов. "
                "При оценке MSE используются общие максимумы по четырём температурам.")
        save_report(folder, f"Проверка: исключена температура {temperature} °C",
                    text, error_tables(test_rows) + fit_tables(params, rates, energies, meta), [name])
        links.append((f"Отчёт при исключении {temperature} °C", f"{temperature}C/Отчет.html"))

    source = "Новые независимые подборы." if refit else "Ранее сохранённые независимые подборы."
    text = (source + " В каждой проверке параметры определяются по трём температурам, "
            "а ошибки оцениваются по четвёртой. Максимумы для подбора определяются по обучающим данным; "
            "в отчёте MSE вычисляется по единой шкале максимумов всех температур. Вес изомеров равен 2.")
    save_report(output, "Проверка на исключённых температурах", text, error_tables(rows), links=links)
    print_summary(rows)
    print(f"Обновлены проверочные графики, таблицы и отчёт: {output}")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--saved", action="store_true", help="Использовать сохранённые независимые подборы")
    mode.add_argument("--fit", action="store_true", help="Повторить независимый подбор (по умолчанию)")
    parser.add_argument("--exclude", type=int, choices=data.T_C.tolist(), help="Проверить только одну температуру")
    parser.add_argument("--show", action="store_true", help="Открыть проверочные графики")
    args = parser.parse_args()
    temperatures = [args.exclude] if args.exclude is not None else data.T_C.tolist()
    run(temperatures, refit=not args.saved, show=args.show)
