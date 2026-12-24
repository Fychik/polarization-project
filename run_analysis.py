"""Запускает воспроизводимый расчёт, строит графики и формирует сводку для отчёта."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
# Результаты должны строиться и на компьютерах без оконного интерфейса Python.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib.pyplot as plt

from create_sources import main as create_sources
from physics import analyzer, apply_perturbation, crosstalk_rotation, encode, quality, recognized

ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"
SEED = 1
TRIALS = 20
THRESHOLDS = {"corr": 0.9, "psnr": 25.0}
LEVELS = {
    "amplitude": np.linspace(0, 0.60, 31),
    "phase": np.linspace(0, math.pi, 33),
    "crosstalk": np.linspace(0, 0.60, 31),
    "rotation": np.linspace(0, 0.60, 31),
}
LABELS = {
    "amplitude": "Амплитудный шум σA",
    "phase": "Фазовый шум σφ, рад",
    "crosstalk": "Симметричное смешение ε",
    "rotation": "Угол поворота α, рад",
}
CHANNELS = {"i1": "Канал 1 (0°)", "i2": "Канал 2 (90°)", "i45": "Кадр 45°"}
METRICS = ("mse", "psnr", "corr")
EXPERIMENTS = (
    ("amplitude", "amplitude", 0.0),
    ("phase", "phase", 0.0),
    ("phase_pi2", "phase", math.pi / 2),
    ("crosstalk", "crosstalk", 0.0),
    ("rotation", "rotation", 0.0),
)


def load_images() -> tuple[np.ndarray, np.ndarray]:
    paths = [ASSETS / "image_1_symbol.png", ASSETS / "image_2_landscape.png"]
    if not all(path.exists() for path in paths):
        create_sources(overwrite=False)
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("L"), dtype=float) / 255.0)
    return images[0], images[1]


def perturb(kind, ex, ey, level, rng):
    if kind == "rotation":
        return crosstalk_rotation(ex, ey, level)
    return apply_perturbation(ex, ey, kind, level, rng)


def scan(kind: str, i1: np.ndarray, i2: np.ndarray, phi0: float = 0.0):
    ex, ey = encode(i1, i2, phi0)
    readings = [("i1", 0, i1, 1.0), ("i2", 90, i2, 1.0)]
    if kind == "phase":
        readings.append(("i45", 45, analyzer(ex, ey, 45), 2.0))
    count = TRIALS if kind in ("amplitude", "phase") else 1
    rows, trial_rows = [], []
    # Одинаковое зерно для обеих начальных фаз: сравниваем те же реализации.
    rng = np.random.default_rng(SEED)
    for level in LEVELS[kind]:
        metadata = {"level": float(level), "phi0_rad": phi0}
        trials = []
        for index in range(count):
            px, py = perturb(kind, ex, ey, float(level), rng)
            trial = {}
            for channel, angle, reference, peak in readings:
                metrics = quality(reference, analyzer(px, py, angle), peak=peak)
                trial.update({f"{channel}_{name}": value for name, value in metrics.items()})
            for name in METRICS:
                trial[f"mean_{name}"] = (trial[f"i1_{name}"] + trial[f"i2_{name}"]) / 2
            trials.append(trial)
            trial_rows.append({**metadata, "trial": index + 1, **trial})

        row = {**metadata, "n_trials": count}
        for key in trials[0]:
            values = np.array([trial[key] for trial in trials])
            row[key] = float(np.mean(values))
            if count > 1:
                if np.all(np.isposinf(values)):
                    deviation = 0.0  # Все реализации дают идеальный PSNR.
                else:
                    deviation = float(np.std(values, ddof=1)) if np.all(np.isfinite(values)) else math.nan
                row[f"{key}_std"] = deviation

        for channel, *_ in readings:
            metrics = {name: row[f"{channel}_{name}"] for name in METRICS}
            row[f"{channel}_recognized"] = recognized(
                metrics, corr_threshold=THRESHOLDS["corr"], psnr_threshold=THRESHOLDS["psnr"],
            )
        row["recognized"] = row["i1_recognized"] and row["i2_recognized"]
        rows.append(row)
    return rows, trial_rows


def limit(rows, criterion="recognized") -> tuple[float | None, float | None]:
    """Последняя успешная и первая неуспешная точка при росте уровня."""
    previous = None
    for row in rows:
        if not row[criterion]:
            return previous, row["level"]
        previous = row["level"]
    return previous, None


def save_csv(filename: str, rows: list[dict[str, float]]) -> None:
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiment_label(kind: str, phi0: float) -> str:
    if kind == "phase":
        phase = "0" if phi0 == 0 else "π/2"
        return f"{LABELS[kind]} (φ₀ = {phase})"
    return LABELS[kind]


def plot_metrics(name: str, kind: str, phi0: float, rows: list[dict[str, float]]) -> None:
    levels = [r["level"] for r in rows]
    groups = [("i1", "i2", "mean")]
    if kind == "phase":
        groups.append(("i45",))
    fig, axes = plt.subplots(len(groups), 3, squeeze=False, figsize=(13, 3.7 * len(groups)),
                             layout="constrained")
    metric_labels = {"mse": "MSE", "psnr": "PSNR, дБ (∞ → 100)", "corr": "Корреляция ρ"}
    for group, panels in zip(groups, axes):
        for metric, ax in zip(METRICS, panels):
            for channel in group:
                key = f"{channel}_{metric}"
                raw = np.array([row[key] for row in rows])
                values = np.where(np.isposinf(raw), 100.0, raw) if metric == "psnr" else raw
                label = CHANNELS.get(channel, "Среднее каналов")
                # Пунктиром показываем среднее, чтобы совпадающие кривые были различимы.
                style = {"i1": "-", "i2": ":", "mean": "--", "i45": "-"}[channel]
                line, = ax.plot(levels, values, linestyle=style, label=label)
                if channel != "mean" and f"{key}_std" in rows[0]:
                    std = np.array([row[f"{key}_std"] for row in rows])
                    ax.fill_between(levels, values - std, values + std,
                                    where=np.isfinite(raw) & np.isfinite(std),
                                    color=line.get_color(), alpha=0.15)
            if metric in THRESHOLDS:
                ax.axhline(THRESHOLDS[metric], color="crimson", linestyle="--", label="Порог")
            ax.set(ylabel=metric_labels[metric], xlabel=LABELS[kind])
            ax.legend(fontsize=8)
    fig.suptitle(experiment_label(kind, phi0))
    fig.savefig(RESULTS / f"quality_{name}.png", dpi=180)
    plt.close(fig)


def save_examples(name: str, kind: str, phi0: float, i1: np.ndarray, i2: np.ndarray) -> None:
    ex, ey = encode(i1, i2, phi0)
    values = [LEVELS[kind][1], LEVELS[kind][len(LEVELS[kind]) // 2], LEVELS[kind][-1]]
    angles = (0, 90, 45) if kind == "phase" else (0, 90)
    fig, axes = plt.subplots(len(angles), 4, figsize=(10, 2.8 * len(angles)), layout="constrained")
    fields = [(ex, ey)] + [
        perturb(kind, ex, ey, float(level), np.random.default_rng(SEED + column))
        for column, level in enumerate(values)
    ]
    for column, ((px, py), label) in enumerate(zip(fields, ["эталон"] + [f"{v:.2f}" for v in values])):
        for row, angle in enumerate(angles):
            axes[row, column].imshow(analyzer(px, py, angle), cmap="gray", vmin=0,
                                     vmax=2 if angle == 45 else 1, interpolation="nearest")
            axes[row, column].set_title(f"{angle}°: {label}")
            axes[row, column].axis("off")
    fig.suptitle(experiment_label(kind, phi0) + "\nШкала изображения: 0–1 для каналов, 0–2 для 45°")
    fig.savefig(RESULTS / f"examples_{name}.png", dpi=180)
    plt.close(fig)


def write_summary(all_rows) -> None:
    lines = [
        "# Результаты численного эксперимента",
        "",
        f"Зерно генератора: `{SEED}`. На каждом уровне случайного шума — {TRIALS} реализаций, "
        "для детерминированных моделей — один расчёт.",
        "",
        "Критерий применяется отдельно к средним `ρ ≥ 0.9` и `PSNR ≥ 25 дБ` каждого канала. "
        "Для общего успеха должны пройти оба канала; кадр 45° оценивается отдельно.",
        "",
        "В ячейках: последняя успешная / первая неуспешная точка сетки при росте уровня.",
        "",
        "| Возмущение | Канал 1 (0°) | Канал 2 (90°) | Оба канала | Кадр 45° |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, kind, phi0 in EXPERIMENTS:
        rows = all_rows[name]
        cells = []
        for criterion in ("i1_recognized", "i2_recognized", "recognized", "i45_recognized"):
            if criterion not in rows[0]:
                cells.append("—")
                continue
            passed, failed = limit(rows, criterion)
            passed_text = "—" if passed is None else f"{passed:.3f}"
            cells.append(f"{passed_text} / " + ("не достигнута" if failed is None else f"{failed:.3f}"))
        lines.append(f"| {experiment_label(kind, phi0)} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Интенсивности в метриках не обрезаются. Опорная интенсивность PSNR: 1 для каналов, 2 для кадра 45°.",
        "",
        "`metrics_*.csv` — средние и выборочные стандартные отклонения (`*_std`, ddof=1); "
        "`trials_*.csv` — метрики каждой реализации. `mean_*` — среднее двух каналов внутри реализации. "
        "Если PSNR бесконечен во всех реализациях, его разброс записан как 0; "
        "если есть и конечные, и бесконечные значения, разброс не определён (`nan`). "
        "Полосы на графиках показывают ± одно стандартное отклонение.",
    ]
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    i1, i2 = load_images()
    all_rows = {}
    for name, kind, phi0 in EXPERIMENTS:
        rows, trials = scan(kind, i1, i2, phi0)
        all_rows[name] = rows
        save_csv(f"metrics_{name}.csv", rows)
        save_csv(f"trials_{name}.csv", trials)
        plot_metrics(name, kind, phi0, rows)
        save_examples(name, kind, phi0, i1, i2)
    write_summary(all_rows)
    print(f"Готово. Результаты: {RESULTS}")


if __name__ == "__main__":
    main()
