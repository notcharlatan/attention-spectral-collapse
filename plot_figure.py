# -*- coding: utf-8 -*-
"""Draw Figure 1 from the CSV files produced by simulate.py."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.5,
    "axes.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIGS = os.path.join(HERE, "figures")
FLOOR = 1e-8

STYLE = {
    "pure":     dict(color="#1f3b73", ls="-",  marker="o", ms=2.6, label="无残差"),
    "residual": dict(color="#b5442e", ls="--", marker="s", ms=2.4, label="含残差"),
}


def load_metrics():
    path = os.path.join(DATA, "collapse_metrics.csv")
    out = {}
    with open(path, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            name, layer, er, hf, ent = line.strip().split(",")
            out.setdefault(name, []).append(
                (int(layer), float(er), float(hf), float(ent)))
    return {k: np.array(v) for k, v in out.items()}


def load_spectra():
    path = os.path.join(DATA, "spectra.csv")
    out = {}
    with open(path, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            layer, k, p = line.strip().split(",")
            out.setdefault(int(layer), []).append((int(k), float(p)))
    return {k: np.array(v) for k, v in sorted(out.items())}


def panel_label(ax, text):
    ax.text(-0.18, 1.06, text, transform=ax.transAxes, fontsize=8,
            fontfamily="DejaVu Sans", fontweight="bold",
            va="bottom", ha="left")


def dec_fmt(v, _):
    if v >= 1:
        return "1"
    exp = int(np.round(np.log10(v)))
    return r"$10^{%d}$" % exp


def main():
    os.makedirs(FIGS, exist_ok=True)
    m = load_metrics()

    fig, axes = plt.subplots(1, 3, figsize=(6.15, 2.15),
                             gridspec_kw={"width_ratios": [1, 1, 1.15]})

    for ax, idx, ylab, tag in (
            (axes[0], 1, "相对有效秩", "(a)"),
            (axes[1], 2, "相对高频能量", "(b)")):
        for name in ("pure", "residual"):
            d = m[name]
            ax.plot(d[:, 0], np.maximum(d[:, idx], FLOOR), **STYLE[name])
        ax.set_yscale("log")
        ax.set_ylim(FLOOR * 0.6, 1.6)
        ax.set_xlim(-0.5, 24.5)
        ax.set_xlabel("层数")
        ax.set_ylabel(ylab)
        ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
        ax.yaxis.set_major_formatter(FuncFormatter(dec_fmt))
        panel_label(ax, tag)

    axes[0].legend(loc="lower left", fontsize=7, handlelength=1.8,
                   borderaxespad=0.2)

    ax = axes[2]
    spec = load_spectra()
    colors = {0: "#1f3b73", 8: "#3f7d5a", 16: "#b5442e", 24: "#7a4b8f"}
    for layer in (0, 8, 16, 24):
        d = spec[layer]
        x = d[:, 0] / (d[-1, 0])
        cum = np.cumsum(d[:, 1])
        cum = cum / cum[-1]
        ax.plot(x, cum, color=colors[layer], lw=1.0, label="第 %d 层" % layer)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("归一化频率")
    ax.set_ylabel("累计能量比例")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="lower right", fontsize=6.4, handlelength=1.6,
              borderaxespad=0.3)
    panel_label(ax, "(c)")

    fig.tight_layout(pad=0.3, w_pad=0.9)
    out = os.path.join(FIGS, "fig1_attention_collapse.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.replace(".pdf", ".png"), dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)


if __name__ == "__main__":
    main()
