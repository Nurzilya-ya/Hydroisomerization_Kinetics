"""Загрузка параметров, расчёт ошибок и формирование понятных отчётов."""

import csv
from datetime import datetime
from html import escape
from pathlib import Path

import numpy as np

import data
from fitting import FULL, predict
from objective import normalization_scale, residual

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
RESULTS = ROOT / "results"
FULL_RESULTS = RESULTS / "Основной_расчет"
VALIDATION_RESULTS = RESULTS / "Проверка_температур"
LABEL = "24A_24E_peak2"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_reference(folder):
    rows = [r for r in read_rows(folder / "parameters.csv") if r["model"] == LABEL]
    if [r["stage"] for r in rows] != data.NAMES:
        raise ValueError("Неверный порядок стадий в сохранённом наборе.")
    params = tuple(np.array([float(r[column]) for r in rows]) for column in ("E_kcal_mol", "ln_A"))
    row, = read_rows(folder / "stages.csv")
    rates = np.array([data.NAMES.index(n) for n in row["rate_stages"].split(",")])
    energies = np.array([data.NAMES.index(n) for n in row["energy_stages"].split(",")])
    meta = (float(row["ga_penalized_mse"]), float(row["final_penalized_mse"]),
            int(row["least_squares_status"]))
    return params, rates, energies, meta


def save_reference(folder, fitted):
    """Сохраняем параметры и диагностику завершённого подбора для --saved."""
    params, rates, energies, meta = fitted
    energy, ln_a = params
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "parameters.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "stage", "E_kcal_mol", "ln_A", "A"])
        for name, e, log_a in zip(data.NAMES, energy, ln_a):
            writer.writerow([LABEL, name, e, log_a, np.exp(log_a)])
    with (folder / "stages.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "rate_stages", "energy_stages", "ga_penalized_mse",
                         "final_penalized_mse", "least_squares_status"])
        writer.writerow([LABEL, ",".join(data.NAMES[i] for i in rates),
                         ",".join(data.NAMES[i] for i in energies), *meta])


def fmt(value):
    """Русская десятичная запятая для удобного открытия в Excel."""
    if isinstance(value, (float, np.floating)):
        return format(float(value), ".10g").replace(".", ",")
    return str(value)


def write_table(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(header)
        writer.writerows([fmt(value) for value in row] for row in rows)


def metric_rows(label, params, mask):
    values = predict(*params, mask)
    points = data.EX[mask]
    groups = values[..., [0, 1, 3, 4, 5]].copy()
    groups[..., 1] += values[..., 2]
    # Для сравнимых ошибок после подбора используем общую шкалу всех температур.
    errors = residual(values, mask, normalization_scale(FULL))
    result = []
    for i, t in enumerate(data.T_C[mask]):
        components = np.mean(errors[i] ** 2, axis=0)
        mono_rmse, multi_rmse = np.sqrt(np.mean(
            (values[i, :, 1:3] - data.EXP_SPLIT[mask][i]) ** 2, axis=0))
        raw_rmse = np.sqrt(np.mean((groups[i] - points[i]) ** 2, axis=0))
        result.append([label, int(t), np.mean(components), mono_rmse, multi_rmse,
                       *components, *raw_rmse])
    return result


def summary_rows(rows):
    summary = []
    for t in sorted({row[1] for row in rows}):
        article, = [row[2] for row in rows if row[0] == "article" and row[1] == t]
        fitted, = [row[2] for row in rows if row[0] == LABEL and row[1] == t]
        summary.append([t, article, fitted, 100 * (article - fitted) / article])
    article = np.mean([row[1] for row in summary])
    fitted = np.mean([row[2] for row in summary])
    summary.append(["Средняя", article, fitted, 100 * (article - fitted) / article])
    return summary


ERROR_HEADER = ["Температура, °C", "MSE статьи", "MSE модели 24+24 (вес 2)", "Уменьшение ошибки, %"]


def error_tables(rows):
    detailed = []
    for row in rows:
        label, t, mse, mono_rmse, multi_rmse, *other = row
        raw = other[6:]
        detailed.append(["Статья" if label == "article" else "24+24 (вес 2)", t, mse,
                         raw[0], mono_rmse, multi_rmse, raw[1], raw[2], raw[3], raw[4]])
    return [
        ("Ошибки_по_температурам", "Общие ошибки MSE (нормировка по максимуму, вес изомеров 2)", ERROR_HEADER, summary_rows(rows)),
        ("Ошибки_по_веществам", "RMSE отдельных концентраций",
         ["Модель", "Температура, °C", "MSE", "н-C16", "Моноизомеры", "Мультиизомеры",
          "Сумма изомеров", "Водород", "Газ", "Жидкость"], detailed),
    ]


def fit_tables(params, rates, energies, meta):
    energy, ln_a = params
    comparison = []
    for i, name in enumerate(data.NAMES):
        comparison.append([name, data.E[i], energy[i], energy[i] - data.E[i],
                           data.LN_A[i], ln_a[i], ln_a[i] - data.LN_A[i],
                           np.exp(data.LN_A[i]), np.exp(ln_a[i])])
    selected = [[data.NAMES[i], "Прямая" if not data.NAMES[i].startswith("-") else "Обратная",
                 "Да" if i in rates else "Нет", "Да" if i in energies else "Нет"]
                for i in range(len(data.NAMES))]

    kelvin = data.T_C[:, None] + 273.15
    k_article = np.exp(data.LN_A - data.E / (data.R * kelvin))
    k_fitted = np.exp(ln_a - energy / (data.R * kelvin))
    constants = [[stage, *k_article[:, i], *k_fitted[:, i],
                  "Да" if np.all(np.diff(k_fitted[:, i]) > 0) else "Нет"]
                 for i, stage in enumerate(data.NAMES)]

    return [
        ("Выбранные_стадии", "Параметры, участвующие в подборе",
         ["Стадия", "Направление", "Подбирается ln k", "Подбирается E"], selected),
        ("Сравнение_A_и_E", "Параметры статьи и подобранной модели",
         ["Стадия", "E статьи", "E модели", "Изменение E", "ln A статьи", "ln A модели",
          "Изменение ln A", "A статьи", "A модели"], comparison),
        ("Константы_скоростей", "Константы скоростей k(T)",
         ["Стадия", *(f"Статья {t} °C" for t in data.T_C),
          *(f"Модель {t} °C" for t in data.T_C), "k возрастает"], constants),
        ("Параметры_подбора", "Диагностика оптимизации",
         ["Показатель", "Значение"],
         [["Целевая функция со штрафом после ГА", meta[0]],
          ["Целевая функция со штрафом после МНК", meta[1]],
          ["Статус МНК", meta[2]]]),
    ]


def html_table(header, rows):
    column_headers = "".join(f"<th>{escape(str(x))}</th>" for x in header)
    body = "".join("<tr>" + "".join(f"<td>{escape(fmt(x))}</td>" for x in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{column_headers}</tr></thead><tbody>{body}</tbody></table>"


def save_report(folder, title, explanation, tables, graph_names=(), links=()):
    """Сохраняем CSV для Excel и один общий читаемый HTML-отчёт."""
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for name, heading, header, rows in tables:
        write_table(folder / "Таблицы" / f"{name}.csv", header, rows)
        parts.append(f"<section><h2>{escape(heading)}</h2>{html_table(header, rows)}</section>")
    graphs = "".join(f'<li><a href="Графики/{escape(name)}">{escape(name)}</a></li>' for name in graph_names)
    other_links = "".join(f'<li><a href="{escape(path)}">{escape(label)}</a></li>' for label, path in links)
    joined = "\n".join(parts)
    html = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>{escape(title)}</title>
<style>
body{{font:16px system-ui,sans-serif;line-height:1.55;color:#16202c;background:#f4f7fa;margin:0}}
main{{max-width:1300px;margin:auto;padding:28px}}
h1{{margin:0 0 10px;font-size:30px}} h2{{margin:0 0 14px;font-size:22px}}
p{{margin:8px 0 14px}} section{{background:white;padding:20px;margin:18px 0;border-radius:10px;overflow:auto}}
table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{padding:9px 10px;border-bottom:1px solid #dce4eb;text-align:right;white-space:nowrap}}
th{{background:#edf2f6;color:#24364b;font-weight:650}} td:first-child,th:first-child{{text-align:left}}
tbody tr:nth-child(even){{background:#f8fafc}} a{{color:#1459a4}}
.meta{{color:#526477;font-size:14px}}
</style></head><body><main>
<h1>{escape(title)}</h1><p class="meta">Обновлено {datetime.now():%d.%m.%Y %H:%M:%S}</p>
<p>{escape(explanation)}</p>
{joined}
<section><h2>Графики и другие отчёты</h2><ul>{graphs}{other_links}</ul></section>
<p class="meta">CSV-файлы в папке «Таблицы» имеют русские заголовки, разделитель «;» и десятичную запятую.</p>
</main></body></html>"""
    (folder / "Отчет.html").write_text(html, encoding="utf-8")


def print_summary(rows):
    print("\nТемпература, °C | MSE статьи | MSE модели 24+24 (вес 2)")
    for t, article, fitted, _ in summary_rows(rows):
        print(f"{str(t):>13} | {article:10.6f} | {fitted:14.6f}")
