"""Интерактивная демонстрация проекта: streamlit run app.py."""

import csv
import math
from pathlib import Path

import numpy as np
import streamlit as st
from matplotlib import colormaps
from matplotlib.colors import to_hex
from PIL import Image

from create_sources import main as create_sources
from physics import analyzer, apply_perturbation, crosstalk_rotation, encode, quality

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"
PERTURBATIONS = {
    "none": ("Без возмущения", "", 0.0, "Идеальное поле: компоненты не меняются."),
    "amplitude": (
        "Амплитудный шум", "σA — стандартное отклонение (безразм.)", 0.60,
        "Независимые множители 1 + ξ меняют амплитуды двух компонент. "
        "σA — стандартное отклонение относительной добавки ξ.",
    ),
    "phase": (
        "Фазовый шум", "σφ — стандартное отклонение, рад", math.pi,
        "Независимые случайные фазы меняют интерференцию, сохраняя интенсивности "
        "каналов при 0° и 90°. σφ — стандартное отклонение фазы одной компоненты.",
    ),
    "crosstalk": (
        "Симметричное смешение", "ε — коэффициент смешения (безразм.)", 0.60,
        "В каждый канал добавляется доля ε поля другого канала. "
        "Суммарная интенсивность в общем случае меняется.",
    ),
    "rotation": (
        "Поворот поляризации", "α — угол поворота, рад", 0.60,
        "Вектор поля поворачивается на угол α. Перекрёстные члены имеют разные "
        "знаки, а суммарная интенсивность сохраняется.",
    ),
}

EXPERIMENTS = {
    "amplitude": "Амплитудный шум",
    "phase": "Фазовый шум, φ₀ = 0",
    "phase_pi2": "Фазовый шум, φ₀ = π/2",
    "crosstalk": "Симметричное смешение",
    "rotation": "Поворот поляризации",
}
SCENARIOS = {
    "Идеальное восстановление": ("none", 0.0, 0, 0.0),
    "Амплитудный шум": ("amplitude", 0.15, 45, 0.0),
    "Фазовый шум при 45°": ("phase", math.pi / 4, 45, math.pi / 2),
    "Симметричное смешение": ("crosstalk", 0.20, 45, 0.0),
    "Поворот поляризации": ("rotation", 0.25, 45, 0.0),
}
DEFAULTS = {"theta": 45, "phi0": 0.0, "kind": "none", "seed": 1}
ERROR_CMAP = colormaps["inferno"]
IMAGE_WIDTH = 128


def select_angle(angle: int) -> None:
    st.session_state.theta = angle


def apply_scenario() -> None:
    kind, level, theta, phi0 = SCENARIOS[st.session_state.scenario]
    st.session_state.update(kind=kind, theta=theta, phi0=phi0, seed=DEFAULTS["seed"])
    if kind != "none":
        st.session_state[f"level_{kind}"] = level


def reset_parameters() -> None:
    st.session_state.update(DEFAULTS)
    st.session_state.scenario = next(iter(SCENARIOS))
    for kind in PERTURBATIONS:
        if kind != "none":
            st.session_state[f"level_{kind}"] = 0.0


def read_image(uploaded, fallback: Path) -> np.ndarray:
    with Image.open(uploaded if uploaded is not None else fallback) as image:
        return np.asarray(image.convert("L").resize((128, 128)), dtype=float) / 255.0


def show_frame(column, intensity: np.ndarray, title: str, scale_max: float, *, error=False) -> None:
    # Ограничиваем только отображаемую копию, сохраняя общую шкалу сравнения.
    scaled = np.clip(intensity / scale_max, 0, 1)
    if error:
        pixels = ERROR_CMAP(scaled, bytes=True)[..., :3]
    else:
        pixels = np.rint(255 * scaled).astype(np.uint8)
    above_scale = np.count_nonzero(intensity > scale_max + 1e-12)
    saturation = f"{above_scale / intensity.size:.2%} ({above_scale} пикс.)" if above_scale else "нет"
    column.image(Image.fromarray(pixels), width=IMAGE_WIDTH)
    column.caption(f"**{title}**  \nВыше шкалы: {saturation}")


def show_error_scale() -> None:
    colors = ", ".join(to_hex(ERROR_CMAP(value)) for value in np.linspace(0, 1, 17))
    ticks = "".join(f"<span>{label}</span>" for label in ("0", "0,25", "0,50", "0,75", "1"))
    st.markdown(
        f'<div class="error-scale" role="img" aria-label="Шкала абсолютной ошибки от 0 до 1">'
        f'<div class="error-gradient" style="background:linear-gradient(90deg, {colors})"></div>'
        f'<div class="error-ticks">{ticks}</div></div>',
        unsafe_allow_html=True,
    )


def show_metrics(metrics: dict[str, float]) -> None:
    psnr, corr = metrics["psnr"], metrics["corr"]
    psnr_value = "∞" if psnr == math.inf else f"{psnr:.2f} дБ"
    psnr_status = f":green[✓ {psnr_value}]" if psnr >= 25 else f":red[✕ {psnr_value}]"
    if math.isnan(corr):
        corr_status = ":gray[— не определена]"
    elif corr >= 0.9:
        corr_status = f":green[✓ {corr:.4f}]"
    else:
        corr_status = f":red[✕ {corr:.4f}]"
    st.markdown(f"**MSE** {metrics['mse']:.3g} · **PSNR** {psnr_status} · **ρ** {corr_status}")


def show_demo(i1, i2, phi0, theta, kind, level, seed) -> None:
    ex, ey = encode(i1, i2, phi0)
    if kind == "none":
        ex_used, ey_used = ex, ey
    elif kind == "rotation":
        ex_used, ey_used = crosstalk_rotation(ex, ey, level)
    else:
        ex_used, ey_used = apply_perturbation(ex, ey, kind, level, np.random.default_rng(seed))

    st.markdown(f"#### Кадр анализатора · θ = {theta}°")
    ideal, measured, settings = st.columns([1, 1, 2], gap="small")
    show_frame(ideal, analyzer(ex, ey, theta), "Идеальный", 2)
    show_frame(measured, analyzer(ex_used, ey_used, theta), "После возмущения", 2)
    settings.markdown(f"**{PERTURBATIONS[kind][0]}** · φ₀ = {phi0:.3f} рад")
    settings.caption("Общая шкала кадров [0, 2]. Значения выше шкалы показаны белым.")

    st.markdown("#### Восстановление каналов")
    st.caption("Шкала яркости и ошибки [0, 1]. Критерии: PSNR ≥ 25 дБ и ρ ≥ 0,9. Метрики — без обрезания.")
    channel_panels = st.columns(2, gap="medium")
    for panel, (channel, reference, angle) in zip(channel_panels, ((1, i1, 0), (2, i2, 90))):
        with panel.container(border=True):
            st.markdown(f"**Канал {channel} · {angle}°**")
            restored = analyzer(ex_used, ey_used, angle)
            source, recovered, difference = st.columns(3, gap="small")
            show_frame(source, reference, "Исходное", 1)
            show_frame(recovered, restored, "Восстановлено", 1)
            show_frame(difference, np.abs(restored - reference), "Ошибка |ΔI|", 1, error=True)
            show_metrics(quality(reference, restored))
    st.caption("Абсолютная ошибка |ΔI| · общая шкала обеих карт")
    show_error_scale()


def show_experiment() -> None:
    summary = RESULTS / "summary.md"
    if summary.is_file():
        with st.expander("Сводка и пороги устойчивости"):
            st.markdown(summary.read_text(encoding="utf-8"))
    experiment = st.selectbox("Готовый эксперимент", list(EXPERIMENTS), format_func=EXPERIMENTS.get)
    graph = RESULTS / f"quality_{experiment}.png"
    table = RESULTS / f"metrics_{experiment}.csv"
    if not graph.is_file() or not table.is_file():
        st.info("Готовые график и таблица не найдены. Для их построения запустите `python run_analysis.py`.")
        return

    st.image(str(graph), use_container_width=True)
    st.subheader("Таблица метрик")
    st.caption("σ — выборочное стандартное отклонение по реализациям.")
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            row[key] = (value == "True") if key.endswith("recognized") else float(value)
    column_labels = {"level": "Уровень", "phi0_rad": "φ₀, рад", "n_trials": "Реализаций",
                     "recognized": "Оба канала прошли"}
    for channel, label in (("i1", "Канал 1"), ("i2", "Канал 2"),
                           ("i45", "Кадр 45°"), ("mean", "Среднее")):
        for metric, symbol in (("mse", "MSE"), ("psnr", "PSNR, дБ"), ("corr", "ρ")):
            column_labels[f"{channel}_{metric}"] = f"{label} · {symbol}"
            column_labels[f"{channel}_{metric}_std"] = f"{label} · σ ({symbol})"
        column_labels[f"{channel}_recognized"] = f"{label} · критерии выполнены"
    st.dataframe(rows, column_config=column_labels, hide_index=True, use_container_width=True)
    trials = RESULTS / f"trials_{experiment}.csv"
    st.download_button("Скачать таблицу метрик (CSV)", table.read_bytes(), table.name, "text/csv")
    if trials.is_file():
        st.download_button("Скачать метрики реализаций (CSV)", trials.read_bytes(), trials.name, "text/csv")
    examples = RESULTS / f"examples_{experiment}.png"
    if examples.is_file():
        with st.expander("Примеры кадров"):
            st.image(str(examples), use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="Поляризационное кодирование", layout="wide")
    st.markdown(
        """<style>
        [data-testid="stMainBlockContainer"] {padding: 3rem clamp(1.25rem, 3vw, 2.5rem) 1.5rem;}
        [data-testid="stVerticalBlock"] {gap: .55rem;}
        [data-testid="stHeading"] h1 {font-size: clamp(1.7rem, 3vw, 2.35rem);}
        [data-testid="stMainBlockContainer"] h4 {padding: .3rem 0 .2rem;}
        .error-scale {max-width: 13rem;}
        .error-gradient {height: .55rem; border: 1px solid #53627a; border-radius: .2rem;}
        .error-ticks {display: flex; justify-content: space-between; font-size: .75rem;}
        </style>""",
        unsafe_allow_html=True,
    )
    st.title("Поляризационное кодирование")
    st.caption("Авторы: Бильков Алексей, Суворов Сергей, Крылов Тимофей")
    fallback_1 = ASSETS / "image_1_symbol.png"
    fallback_2 = ASSETS / "image_2_landscape.png"

    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)

    with st.sidebar:
        st.markdown("#### Параметры демонстрации")
        st.selectbox("Готовый сценарий", list(SCENARIOS), key="scenario")
        apply_button, reset_button = st.columns(2, gap="small")
        apply_button.button("Применить", on_click=apply_scenario, type="primary")
        reset_button.button("Сбросить", on_click=reset_parameters,
                            help="Возвращает параметры по умолчанию, сохраняя загруженные изображения.")
        phi0 = st.slider("Начальная разность фаз φ₀, рад", 0.0, math.tau,
                         step=math.tau / 720, format="%.4f", key="phi0")
        theta = st.slider("Угол анализатора θ, °", 0, 180, key="theta")
        kind = st.selectbox("Возмущение", list(PERTURBATIONS),
                            format_func=lambda option: PERTURBATIONS[option][0], key="kind")
        _, level_label, max_level, explanation = PERTURBATIONS[kind]
        st.caption(explanation)
        level = 0.0
        if kind != "none":
            level_step = math.pi / 360 if kind == "phase" else 0.005
            level = st.slider(level_label, 0.0, max_level, step=level_step,
                              format="%.4f", key=f"level_{kind}")
        seed = int(st.number_input("Зерно генератора", min_value=0,
                                   max_value=2**32 - 1, step=1, key="seed",
                                   disabled=kind not in ("amplitude", "phase"),
                                   help="Одинаковое зерно задаёт ту же реализацию случайного шума."))
        with st.expander("Загрузить изображения"):
            file_1 = st.file_uploader("Первое изображение", type=["png", "jpg", "jpeg"], key="one")
            file_2 = st.file_uploader("Второе изображение", type=["png", "jpg", "jpeg"], key="two")

    demo, experiment = st.tabs(["Демонстрация", "Численный эксперимент"])
    with demo:
        quick_angles = (0, 45, 90, 135)
        label, *buttons, _ = st.columns([1.45, 1, 1, 1, 1, 2.5], gap="small")
        label.markdown("**Угол θ**")
        for angle, column in zip(quick_angles, buttons):
            column.button(f"{angle}°", on_click=select_angle, args=(angle,),
                          type="primary" if theta == angle else "secondary")
        try:
            if ((file_1 is None and not fallback_1.is_file())
                    or (file_2 is None and not fallback_2.is_file())):
                create_sources(overwrite=False)
            i1 = read_image(file_1, fallback_1)
            i2 = read_image(file_2, fallback_2)
        except (OSError, ValueError):
            st.error("Не удалось прочитать изображение. Проверьте файл или выберите другой.")
        else:
            show_demo(i1, i2, phi0, theta, kind, level, seed)
    with experiment:
        show_experiment()


if __name__ == "__main__":
    main()
