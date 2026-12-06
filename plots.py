import os
from pathlib import Path
from tempfile import gettempdir

import numpy as np

BLUE, ORANGE, INK = "#126477", "#a64d2f", "#303b46"
COLORS = (BLUE, "#318365", ORANGE, "#6a5692")
EXAMPLE_CELL = "B0018"


def create_figures(data, labels, out):
    cache = Path(gettempdir()) / "soh-course-mpl"
    os.environ.setdefault("MPLCONFIGDIR", str(cache))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 190,
    })

    def save(fig, name):
        fig.savefig(
            out / f"{name}.png", bbox_inches="tight", facecolor="white"
        )
        plt.close(fig)

    folds = data["folds"]
    fold = folds[EXAMPLE_CELL]
    for key, selected, title, xlabel in (
        ("anfis", "best_iteration", "ANFIS", "Итерация L-BFGS-B"),
        ("mlp", "best_epoch", "MLP", "Эпоха"),
    ):
        fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
        steps, train, val = np.asarray(fold[key])[:, :3].T
        ax.plot(steps, train, color=BLUE, label="Обучение")
        ax.plot(steps, val, color=ORANGE, label="Валидация")
        ax.axvline(
            fold[selected], color=INK, linestyle=":", label="Выбранная точка"
        )
        ax.set(title=title, xlabel=xlabel, ylabel="MAE, п. п.")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        save(fig, f"learning_{key}")

    grid = np.linspace(-4, 4, 200)
    features = (
        ("voltage", "Наклон напряжения"),
        ("temperature", "Наклон температуры"),
    )
    for index, (feature, label) in enumerate(features):
        fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
        for phase, linestyle in (("initial", "--"), ("learned", "-")):
            centers, log_widths = np.asarray(fold[phase]).reshape(2, 2, 2)
            for term, (name, color) in enumerate(zip(
                ("Низкий", "Высокий"), (BLUE, ORANGE)
            )):
                distance = (
                    (grid - centers[term, index])
                    / np.exp(log_widths[term, index])
                )
                when = "до" if phase == "initial" else "после"
                ax.plot(
                    grid, np.exp(-0.5 * distance ** 2), linestyle,
                    color=color, label=f"{name}, {when}",
                )
        ax.set(
            title=label, xlabel="Стандартизованный наклон",
            ylabel="Степень принадлежности", xlim=(-4, 4), ylim=(0, 1.05),
        )
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        save(fig, f"membership_{feature}")

    scores = [
        values for fold_data in folds.values()
        for values in (fold_data["truth"], *fold_data["pred"].values())
    ]
    limits = min(map(min, scores)) - 2, max(map(max, scores)) + 2
    for model, label in labels.items():
        fig, ax = plt.subplots(figsize=(5.2, 4.5), layout="constrained")
        ax.plot(limits, limits, "--", color="#777777", linewidth=1)
        for (cell, fold_data), color in zip(folds.items(), COLORS):
            ax.scatter(
                fold_data["truth"], fold_data["pred"][model], s=10,
                color=color, alpha=0.65, linewidths=0, label=cell,
            )
        ax.set(
            title=label, xlim=limits, ylim=limits, aspect="equal",
            xlabel="Эталонный SOH, %", ylabel="Прогноз SOH, %",
        )
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
        save(fig, f"test_predictions_{model.lower()}")

    variants = fold["example"]["variants"]
    original = np.asarray(variants[0]["points"])
    gapped = np.asarray(next(
        variant["points"] for variant in variants if variant["kind"] == "block"
    ))
    fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
    ax.plot(
        original[:, 0], original[:, 1], color="#87939a", label="Все замеры"
    )
    ax.scatter(
        gapped[:, 0], gapped[:, 1], s=11, color=BLUE, label="После удаления"
    )
    ax.set(xlabel="Время от начала окна, с", ylabel="Напряжение, В")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    save(fig, "gap_example")
