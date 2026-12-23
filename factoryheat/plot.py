import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation

BG = "#0d1120"


def _style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors="#9aa3bd")
    for s in ax.spines.values():
        s.set_visible(False)


def monthly_frames(dates, kelvin, ok, water, site):
    """Median excess heat over the last 120 days, one frame a month."""
    d = pd.DatetimeIndex(dates)
    excess = np.full(kelvin.shape, np.nan, np.float32)
    for i in range(len(d)):
        around = ok[i] & ~site & ~water[i] & np.isfinite(kelvin[i])
        if around.sum() >= 200:
            excess[i] = np.where(ok[i], kelvin[i] - np.median(kelvin[i][around]), np.nan)
    for m in pd.date_range(d[0] + pd.DateOffset(months=3), d[-1], freq="ME"):
        use = excess[(d <= m) & (d > m - pd.Timedelta(days=120))]
        if len(use):
            with np.errstate(all="ignore"):
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    yield m, np.nanmedian(use, axis=0)


def heat_gif(title, dates, kelvin, ok, water, site, bbox, path):
    frames = list(monthly_frames(dates, kelvin, ok, water, site))
    vmax = np.nanquantile(np.array([f[site] for _, f in frames]), 0.99)
    west, south, east, north = bbox
    fig, ax = plt.subplots(figsize=(8, 5.9), facecolor=BG)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.05)
    _style(ax)
    ax.set_xticks([])
    ax.set_yticks([])
    im = ax.imshow(frames[0][1], cmap="inferno", vmin=0, vmax=vmax, interpolation="bilinear",
                   extent=[west, east, south, north], aspect=1 / np.cos(np.radians((south + north) / 2)))
    ax.contour(np.linspace(west, east, site.shape[1]), np.linspace(north, south, site.shape[0]), site, [0.5],
               colors="white", linewidths=0.8, alpha=0.6)
    head = fig.text(0.02, 0.935, "", color="white", fontsize=17, weight="bold")
    fig.text(0.02, 0.885, f"{title}: heat above surroundings", color="#9aa3bd", fontsize=10)
    bar = fig.add_axes([0.02, 0.022, 0.96, 0.008])
    bar.set(xlim=(0, 1), xticks=[], yticks=[], facecolor="#2a3048")
    fill = bar.barh(0, 0, height=2, color="#ff9f1c")[0]

    def draw(k):
        im.set_data(frames[k][1])
        head.set_text(f"{frames[k][0]:%b %Y}")
        fill.set_width((k + 1) / len(frames))

    FuncAnimation(fig, draw, frames=len(frames)).save(path, writer="pillow", fps=8, dpi=75)
    plt.close(fig)


def index_chart(title, heat, path, table=None):
    n = 2 if table is not None else 1
    fig, axes = plt.subplots(n, 1, figsize=(10, 3.4 * n), facecolor=BG, squeeze=False)
    ax = axes[0, 0]
    _style(ax)
    ax.scatter(heat.index, heat, s=7, color="#ff9f1c", alpha=0.45, label="one clear scene")
    ax.plot(heat.rolling("180D").median(), color="white", lw=1.8, label="180-day median")
    ax.set_title(f"{title}: heat above surroundings (kelvin)", color="white", loc="left")
    ax.legend(frameon=False, labelcolor="white", ncols=2)
    if table is not None:
        ax = axes[1, 0]
        _style(ax)
        ax.plot(table.y * 100, color="white", lw=2, marker="o", ms=4, label="actual revenue growth")
        ax.plot(table.forecast * 100, color="#ff9f1c", lw=2, marker="o", ms=4, label="forecast from heat")
        ax.plot(table.baseline * 100, color="#6c7696", lw=1.4, ls="--", label="past average")
        ax.set_title("Year-on-year revenue growth by quarter (%)", color="white", loc="left")
        ax.legend(frameon=False, labelcolor="white", ncols=3)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=BG)
    plt.close(fig)
