"""Два рисунки у PNG (400 dpi) та SVG. Запуск окремо: python figures.py"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter
import numpy as np

INK, TEAL, RUST = "#172E43", "#006C67", "#AE451C"
LIGHT, GRID = "#F1F5F8", "#CCD5DE"


def save(fig, out, stem):
    fig.savefig(out / (stem + ".png"), dpi=400, facecolor="white")
    fig.savefig(out / (stem + ".svg"), metadata={"Date": None}, facecolor="white")
    plt.close(fig)


def circuit(out):
    # Назви етапів описують обидві біологічні платформи.
    fig = plt.figure(figsize=(8.50, 1.95))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 8.50), ylim=(0, 1.95))
    ax.axis("off")

    def arrow(a, b, color=INK):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                    shrinkA=0, shrinkB=0, lw=1.25, color=color))

    centers = [0.95, 3.15, 5.35, 7.55]
    labels = [("Кодування", "Вхідний сигнал"),
              ("Резервуар", "Культура / органоїд"),
              ("Реєстрація", "Вектор ознак"),
              ("Декодер", "Прогноз / клас")]
    for i, (center, (head, detail)) in enumerate(zip(centers, labels)):
        face = ["#F4F6F8", "#E6F3F0", "#F4F6F8", "#E6F3F0"][i]
        edge = [INK, TEAL, INK, TEAL][i]
        ax.add_patch(FancyBboxPatch((center - .90, .82), 1.80, .88,
                                    boxstyle="round,pad=0.01,rounding_size=0.1",
                                    edgecolor=edge, facecolor=face, lw=1.15))
        ax.text(center, 1.43, head, ha="center", va="center", fontsize=11.5,
                color=edge, weight="bold")
        ax.text(center, 1.10, detail, ha="center", va="center", fontsize=9.55)
        if i:
            arrow((centers[i-1] + .93, 1.26), (center - .93, 1.26))
    ax.text(.05, .33, "Під час навчання", fontsize=10.5, color=TEAL,
            weight="bold", va="center")
    ax.text(1.73, .33, "за ознаками й цільовими значеннями добирають ваги декодера",
            va="center", fontsize=10.0)
    ax.plot([6.61, 7.56], [.33, .33], color=TEAL, lw=1.2)
    arrow((7.56, .33), (7.56, .78), TEAL)
    save(fig, out, "fig1_reservoir")


def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def forecast(out):
    pred = [row for row in records(out / "predictions.csv")
            if row["seed"] == "0" and row["noise_pct"] == "0"][:30]
    summary = records(out / "summary.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.5, 3.29),
                                 gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(left=.076, right=.981, bottom=.207, top=.743, wspace=.29)
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(axis="y", lw=.65, color=GRID)
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color("#7A8C9A")
        a.tick_params(labelsize=9.5, length=3, color="#7A8C9A")
        a.yaxis.set_major_formatter(FuncFormatter(
            lambda y, _: f"{y:.1f}".replace(".", ",").replace("-", "−") if y else "0"))
    t = np.arange(1, len(pred)+1)
    ax.set_title("а   Однокроковий прогноз", loc="left", pad=34, fontsize=11.6, weight="bold")
    ax.plot(t, [float(row["target"]) for row in pred], color=INK, lw=1.4, label="Фактичне значення")
    ax.plot(t, [float(row["esn"]) for row in pred], color=RUST, linestyle="None",
            marker="o", ms=4.5, mfc="white", mew=1.15, label="ESN")
    ax.set(xticks=[1, 5, 10, 15, 20, 25, 30], xlim=(0.4, 30.6), ylim=(-1.5, 1.5),
           yticks=[-1, -.5, 0, .5, 1], ylabel=r"$x_{t+1}$", xlabel="Номер тестового прикладу")
    bx.set_title("б   Чутливість до шуму", loc="left", pad=34, fontsize=11.6, weight="bold")
    for model, color, marker, style, name in [
            ("esn", TEAL, "o", "-", "ESN"), ("static", RUST, "s", "--", "Без рекуренції")]:
        rows = [row for row in summary if row["model"] == model]
        levels = [int(row["noise_pct"]) for row in rows]
        y = [float(row["rmse_mean"]) for row in rows]
        sd = [float(row["rmse_sd"]) for row in rows]
        bx.errorbar(levels, y, yerr=sd, color=color, linestyle=style, marker=marker,
                    ms=4, lw=1.35, capsize=2.2, elinewidth=.85, label=name)
    bx.set(xticks=[0, 5, 10, 15, 20], ylim=(0, .42), xlim=(-.9, 20.9),
           yticks=[0, .1, .2, .3, .4], ylabel="RMSE", xlabel=r"Рівень шуму, % від $\sigma_{\mathrm{train}}$")
    for a in (ax, bx):
        a.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.03),
                 fontsize=9.6, borderaxespad=0, handletextpad=.45, columnspacing=1.15,
                 handlelength=1.6)
        a.xaxis.labelpad = 6
    save(fig, out, "fig2_prediction")


def draw(out):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "svg.hashsalt": "henon-2026",
                         "svg.fonttype": "path"}):
        circuit(out)
        forecast(out)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent / "results")
