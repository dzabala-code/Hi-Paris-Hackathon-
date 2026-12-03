"""Figures shown at the top of the README (written to docs/).

    python final/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import ROOT, TEST, FULL_TEST, A, V, Pipeline  # noqa: E402
from lexicon_method import rules  # noqa: E402

DOCS = ROOT / "docs"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#c9c9c9"
BLUE, ORANGE, AQUA, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
PARLIAMENTS = {"assemblee": ("Assemblée nationale", BLUE), "senat": ("Sénat", ORANGE),
               "uk_commons": ("UK Commons", AQUA), "us_congress": ("US Congress", YELLOW)}

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})


def bar_panels(panels, subtitle, path, xmax=0.75):
    """Horizontal bars, one panel per dimension; the last bar of each panel is ours (blue)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6))
    for ax, (title, rows) in zip(axes, panels):
        names, values = zip(*rows)
        colors = [MUTED] * (len(rows) - 1) + [BLUE]
        ax.barh(names, values, color=colors, height=0.55)
        for i, v in enumerate(values):
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=11,
                    fontweight="bold" if i == len(values) - 1 else "normal")
        ax.set_xlim(0, xmax)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=INK)
        ax.xaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
    fig.suptitle(subtitle, x=0.01, ha="left", color=INK2, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)


def leaderboard():
    bar_panels([("Valence", [("organisers' NRC median", 0.32), ("ridge method", 0.45), ("lexicon method", 0.58)]),
                ("Arousal", [("organisers' NRC median", 0.09), ("lexicon method", 0.41), ("ridge method", 0.66)])],
               "Leaderboard score (Lin's CCC). Blue = what we submit.", DOCS / "leaderboard.png")


def agreement():
    """Spearman with the 360 annotated speeches (numbers from final/evaluate.py)."""
    bar_panels([("Valence", [("organisers' NRC mean", 0.28), ("lexicon method", 0.55)]),
                ("Arousal", [("organisers' NRC mean", 0.10), ("ridge method", 0.31), ("lexicon method", 0.62)])],
               "Agreement with 360 speeches annotated blind by an LLM (Spearman). Blue = best.", DOCS / "agreement.png")


def pick(S, col, k, largest):
    d = S[S["text"].str.len().between(30, 85)].drop_duplicates("text")
    rows = []
    for lang in (["assemblee", "senat"], ["uk_commons", "us_congress"]):
        part = d[d["source"].isin(lang)]
        rows.append(part.nlargest(k, col) if largest else part.nsmallest(k, col))
    return pd.concat(rows).sort_values(col, ascending=not largest)


def examples(S):
    """Real speeches from the test set with their scores."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.2))
    for ax, col, title, center, (lo_c, hi_c), (lo_n, hi_n) in [
            (axes[0], V, "Valence", 0.5, (RED, BLUE), ("negative", "positive")),
            (axes[1], A, "Arousal", 0.51, (BLUE, ORANGE), ("calm", "aroused"))]:
        rows = pd.concat([pick(S, col, 2, largest=False), pick(S, col, 2, largest=True)])
        rows = rows.sort_values(col)
        y = np.arange(len(rows))
        dev = rows[col].to_numpy() - center
        ax.barh(y, dev, left=center, color=np.where(dev < 0, lo_c, hi_c), height=0.6)
        ax.axvline(center, color=INK2, lw=1)
        ax.set_yticks(y, [f"[{PARLIAMENTS[s][0]}]  {t}" for s, t in zip(rows["source"], rows["text"])])
        ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=INK)
        for yi, v in zip(y, rows[col]):
            # positive: after the bar end; negative: just right of the centre line, away from the text
            ax.text((v if v >= center else center) + 0.012, yi, f"{v:.2f}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 1)
        ax.xaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{title}  ←  {lo_n}  |  {hi_n}  →", loc="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(DOCS / "examples.png", dpi=170)


def arousal_by_parliament(S):
    """Arousal by parliament: smoothed distribution (the demo notebook shows the raw histograms)."""
    from scipy.stats import gaussian_kde
    fig, ax = plt.subplots(figsize=(10, 3.2))
    grid = np.linspace(0.3, 0.85, 400)
    for source, (name, color) in PARLIAMENTS.items():
        values = S.loc[S["source"] == source, A]
        density = gaussian_kde(values, bw_method=0.15)(grid)
        ax.plot(grid, density, color=color, lw=2, label=name)
    ax.set_title("Arousal by parliament", loc="left", fontsize=12, fontweight="bold")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("predicted arousal")
    ax.annotate("UK and US: calm, few \"!\"", xy=(0.505, 14), xytext=(0.56, 15),
                color=INK2, fontsize=9, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.annotate("French debates: a long tail of\nexclamations and interruptions", xy=(0.66, 1.2), xytext=(0.69, 5),
                color=INK2, fontsize=9, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    fig.tight_layout()
    fig.savefig(DOCS / "arousal_by_parliament.png", dpi=170)


def main():
    DOCS.mkdir(exist_ok=True)
    pipe = Pipeline()
    df = pd.read_csv(TEST, usecols=pipe.columns(), dtype={"id": str}, skiprows=(lambda i: i > 0 and i % 25) if TEST == FULL_TEST else None)
    S = pipe.scores(df)
    # for display: drop "Mr. BYRD." headers and stage directions
    S["text"] = [" ".join(rules.STAGE.sub(" ", rules.SPEAKER_HEADER.sub("", t) if s == "us_congress" else t).split())
                 for t, s in zip(df["clean_text"].fillna("").astype(str), df["source"])]
    leaderboard()
    agreement()
    examples(S)
    arousal_by_parliament(S)
    print(f"Written {', '.join(p.name for p in sorted(DOCS.glob('*.png')))} in {DOCS}")


if __name__ == "__main__":
    main()
