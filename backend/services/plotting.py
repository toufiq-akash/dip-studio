"""Matplotlib chart helpers. Charts are returned as PNG data URIs (no files on disk)."""
import base64
import io

import matplotlib
matplotlib.use("Agg")                       # no GUI window on a server
import matplotlib.pyplot as plt             # noqa: E402
import numpy as np                          # noqa: E402

ACCENT = "#4f46e5"
INK = "#1e293b"


def _to_uri(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def histogram_chart(gray: np.ndarray, title="Histogram", vline=None, color=ACCENT) -> str:
    """256-bin histogram of an 8-bit grayscale image."""
    hist = np.bincount(gray.ravel(), minlength=256)
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.bar(np.arange(256), hist, width=1.0, color=color)
    if vline is not None:
        ax.axvline(vline, color="#dc2626", linestyle="--", linewidth=1.5, label=f"T = {vline:g}")
        ax.legend(frameon=False)
    ax.set_xlim(-1, 256)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Pixel count")
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _to_uri(fig)


def rgb_histogram_chart(rgb: np.ndarray, title="RGB histograms") -> str:
    fig, ax = plt.subplots(figsize=(6, 2.8))
    for i, (name, c) in enumerate((("R", "#dc2626"), ("G", "#16a34a"), ("B", "#2563eb"))):
        h = np.bincount(rgb[:, :, i].ravel(), minlength=256)
        ax.plot(np.arange(256), h, color=c, linewidth=1.2, label=name)
    ax.set_xlim(0, 255)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Pixel count")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _to_uri(fig)


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def histogram_compare(before: np.ndarray, after: np.ndarray, title="Histogram", labels=("Before", "After")) -> str:
    """Two 8-bit gray histograms side by side (original vs processed)."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=False)
    for ax, g, lab, c in zip(axes, (before, after), labels, (ACCENT, "#16a34a")):
        h = np.bincount(np.asarray(g, dtype=np.uint8).ravel(), minlength=256)
        ax.bar(np.arange(256), h, width=1.0, color=c)
        ax.set_xlim(-1, 256)
        _style(ax, f"{lab}", "Intensity", "Pixel count")
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return _to_uri(fig)


def line_chart(series: dict, title="", xlabel="", ylabel="", figsize=(6, 3), ylim=None, xs=None, marker=None) -> str:
    """series = {label: y-values}; optional shared xs."""
    fig, ax = plt.subplots(figsize=figsize)
    palette = [ACCENT, "#dc2626", "#16a34a", "#d97706", "#0891b2", "#9333ea"]
    for i, (lab, ys) in enumerate(series.items()):
        x = xs if xs is not None else np.arange(len(ys))
        ax.plot(x, ys, label=lab, color=palette[i % len(palette)], linewidth=1.6, marker=marker)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8)
    if ylim:
        ax.set_ylim(*ylim)
    _style(ax, title, xlabel, ylabel)
    return _to_uri(fig)


def bar_chart(labels, values, title="", xlabel="", ylabel="", line=None, figsize=(6, 3)) -> str:
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(range(len(values)), values, color=ACCENT)
    if line is not None:
        ax2 = ax.twinx()
        ax2.plot(range(len(line)), line, color="#dc2626", marker="o", markersize=3, linewidth=1.4)
        ax2.set_ylim(0, 1.02)
        ax2.set_ylabel("cumulative", color="#dc2626")
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, fontsize=7)
    _style(ax, title, xlabel, ylabel)
    return _to_uri(fig)


def stem_chart(values_by_label: dict, title="", xlabel="", ylabel="", figsize=(6, 2.6)) -> str:
    fig, axes = plt.subplots(1, len(values_by_label), figsize=(figsize[0], figsize[1]), squeeze=False)
    for ax, (lab, v) in zip(axes[0], values_by_label.items()):
        ax.stem(np.arange(len(v)), v, linefmt=ACCENT, markerfmt="o", basefmt="gray")
        _style(ax, lab, xlabel, ylabel)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return _to_uri(fig)


def points_on_image(rgb: np.ndarray, points: list, title="") -> str:
    """Overlay (x, y, label, color) markers on an image using matplotlib."""
    fig, ax = plt.subplots(figsize=(5, 5 * rgb.shape[0] / max(1, rgb.shape[1]) if rgb.shape[1] else 5))
    ax.imshow(rgb, cmap="gray" if rgb.ndim == 2 else None, vmin=0, vmax=255)
    for x, y, lab, c in points:
        ax.plot([x], [y], "o", color=c, markersize=7)
        ax.annotate(lab, (x, y), color=c, fontsize=9, xytext=(4, -4), textcoords="offset points")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    return _to_uri(fig)


def fig_to_uri(fig) -> str:
    """Public alias used by algorithm modules that draw their own matplotlib figures."""
    return _to_uri(fig)
