import os
from pathlib import Path
from tempfile import gettempdir

import numpy as np

BLUE, ORANGE, INK = "#126477", "#a64d2f", "#303b46"


def create_figures(data, out):
    cache_dir = Path(gettempdir()) / "soh-course-mpl"
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    fold = data["folds"]["B0018"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 210,
        }
    )

    def save(fig, name):
        fig.savefig(
            out / f"{name}.png", bbox_inches="tight", facecolor="white"
        )
        plt.close(fig)

    def grid(ax):
        ax.grid(axis="y", alpha=0.22)

    for label, key, title in (
        ("Итерация L-BFGS-B", "anfis", "ANFIS"),
        ("Эпоха", "mlp", "MLP"),
    ):
        fig, ax = plt.subplots(figsize=(7.25, 2.6), layout="constrained")
        history = np.array(fold[key])
        steps, train_mae, val_mae = history[:, :3].T
        ax.plot(steps, train_mae, color=BLUE, label="Обучение")
        ax.plot(steps, val_mae, color=ORANGE, label="Валидация")
        if key == "mlp":
            ax.axvline(
                fold["best_epoch"],
                color=INK,
                linestyle=":",
                label="Выбранные веса",
            )
        ax.set(title=title, xlabel=label, ylabel="MAE, п. п.")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.legend(frameon=False, fontsize=8)
        grid(ax)
        save(fig, f"learning_{key}")

    variants = fold["examples"][0]["variants"]
    original = np.array(variants[0]["points"])
    gapped = np.array(variants[2]["points"])
    fig, ax = plt.subplots(figsize=(7.25, 2.6), layout="constrained")
    ax.plot(
        original[:, 0], original[:, 1],
        color="#87939a", label="Исходная запись"
    )
    ax.scatter(
        gapped[:, 0], gapped[:, 1], s=9,
        color=BLUE, label="Оставшиеся точки"
    )
    ax.set(xlabel="Время от начала окна, с", ylabel="Напряжение, В")
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:.2f}".replace(".", ","))
    )
    ax.legend(frameon=False, fontsize=8)
    grid(ax)
    save(fig, "gap_example")
