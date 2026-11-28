import os
import shutil
import subprocess
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Global IEEE-friendly matplotlib styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.7,
    "text.color": "#1E293B",
    "axes.labelcolor": "#1E293B",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

TEAL = "#0F766E"
TEAL_LIGHT = "#CCFBF1"
PURPLE = "#6D28D9"
AMBER = "#D97706"
GOLD = "#EAB308"
BRICK = "#C2410C"
SLATE_DARK = "#1E293B"
SLATE = "#475569"
SLATE_BLUE = "#5B84B1"
SLATE_LIGHT = "#94A3B8"
GRID = "#E2E8F0"


def build_fig1_from_svg():
    src_svg = (OUT_DIR / "system-overview.svg").read_text()
    # 1) Add breathing room between stacked document icon and "Teacher solutions"
    src_svg = src_svg.replace('id="teacher-document-icon" transform="translate(-4,0)"',
                              'id="teacher-document-icon" transform="translate(-10,0)"')
    src_svg = src_svg.replace('<text x="522" y="69"', '<text x="521" y="69"')
    # 2) Slightly soften circle numbers (17.5 -> 16) to harmonize with Figs 2-4
    src_svg = src_svg.replace('font-size="17.5"', 'font-size="16"')
    src_svg = src_svg.replace('y="89"', 'y="88.5"')
    src_svg = src_svg.replace('y="143"', 'y="142.5"')

    tmp_svg = OUT_DIR / "_tmp_fig1.svg"
    tmp_html = OUT_DIR / "_tmp_fig1.html"
    out_pdf = OUT_DIR / "system-overview.pdf"
    tmp_svg.write_text(src_svg)

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: 180mm 27.5mm; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: 180mm; height: 27.5mm; overflow: hidden; background: #ffffff; }}
  img {{ display: block; width: 180mm; height: 26.8mm; }}
</style>
</head>
<body><img src="{tmp_svg.as_uri()}"></body>
</html>"""
    tmp_html.write_text(html)

    chrome = os.environ.get("CHROME_BIN") or shutil.which("chromium") or shutil.which("google-chrome")
    if not chrome:
        raise SystemExit("Set CHROME_BIN to a Chromium executable to rebuild Figure 1.")
    subprocess.run([
        chrome, "--headless", "--disable-gpu", "--no-sandbox",
        f"--print-to-pdf={out_pdf}", "--no-pdf-header-footer",
        tmp_html.as_uri()
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp_svg.unlink(missing_ok=True)
    tmp_html.unlink(missing_ok=True)
    print("Generated:", out_pdf)


def build_fig2():
    # Two-column figure: 7.16 in wide x 2.05 in tall
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 2.05),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.46}
    )

    # Left: SVAMP 1,000 Pareto scatter
    points = [
        ("Initial ($B$)",          115.0, 91.5, SLATE_DARK,  "o", 38),
        ("Self-review ($C$)",      237.1, 90.3, SLATE_BLUE,  "o", 38),
        ("Gated review",           303.4, 93.6, GOLD,        "o", 38),
        ("Low-budget review",      219.9, 93.8, AMBER,       "o", 38),
        ("Adaptive 5-vote",        358.2, 94.6, TEAL,        "o", 52),
        ("Fixed 5-vote",           628.2, 94.5, SLATE_LIGHT, "s", 38),
    ]
    # Pareto frontier
    pareto_x = [115.0, 219.9, 358.2]
    pareto_y = [91.5, 93.8, 94.6]
    ax1.plot(pareto_x, pareto_y, linestyle="--", linewidth=0.9, color=SLATE, zorder=1, label="Pareto frontier")

    for label, x, y, c, m, s in points:
        weight = "bold" if "Adaptive" in label else "normal"
        ax1.scatter(x, y, color=c, marker=m, s=s, zorder=3, edgecolors="white", linewidths=0.5)

    ax1.set_xlim(70, 675)
    ax1.set_ylim(89.7, 95.3)
    ax1.set_xlabel("Mean output tokens per item")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(True, linestyle=":", color=GRID, linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Compact legend placed cleanly between panels
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE_DARK, markersize=5.5, label="Initial ($B$)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE_BLUE, markersize=5.5, label="Self-review ($C$)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=GOLD, markersize=5.5, label="Gated review"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=AMBER, markersize=5.5, label="Low-budget"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, markersize=6.2, label="Adaptive 5-vote"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=SLATE_LIGHT, markersize=5.0, label="Fixed 5-vote"),
        plt.Line2D([0], [0], linestyle="--", color=SLATE, linewidth=0.9, label="Pareto frontier"),
    ]
    ax1.legend(handles=handles, loc="center right", bbox_to_anchor=(0.99, 0.35), ncol=2,
               frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=6.2,
               borderpad=0.35, labelspacing=0.25, handletextpad=0.3, columnspacing=0.6)

    # Right: Warm RTX 4090 elapsed time
    # Use custom y positions to group 2 runs of 96 vs 8 blocks of 12
    y_pos = np.array([4.3, 3.3, 2.3, 1.0, 0.0])
    labels = [
        "Gated review",
        "Adaptive 5-vote",
        "Low-budget review",
        "Fixed 5-vote",
        "Early-stop 5-vote",
    ]
    vals = [15.91, 21.70, 40.68, 31.97, 58.86]
    colors = [GOLD, TEAL, AMBER, SLATE_LIGHT, "#F1F5F9"]
    edges = ["#B45309", TEAL, "#9A3412", SLATE, SLATE]
    hatches = [None, None, "///", None, None]

    for yp, v, c, e, h in zip(y_pos, vals, colors, edges, hatches):
        bar = ax2.barh(yp, v, height=0.58, color=c, edgecolor=e, linewidth=0.8, zorder=3)
        if h:
            bar[0].set_hatch(h)
        # Value label right next to bar end!
        ax2.text(v + 1.2, yp, f"{v:.2f} s", va="center", ha="left", fontsize=7.3,
                 fontweight="bold" if v in (21.70, 40.68, 58.86) else "normal", color=SLATE_DARK)

    # Group headers
    ax2.text(-1.5, 4.95, "2 runs of 96 (mean)", fontsize=7.3, fontweight="bold", color=SLATE_DARK, ha="right", va="center")
    ax2.text(-1.5, 1.65, "8 blocks of 12 (sum)", fontsize=7.3, fontweight="bold", color=SLATE_DARK, ha="right", va="center")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.set_xlim(0, 70)
    ax2.set_ylim(-0.6, 5.25)
    ax2.set_xticks([0, 20, 40, 60])
    ax2.set_xlabel("Elapsed time (s)")
    ax2.grid(True, axis="x", linestyle=":", color=GRID, linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(OUT_DIR / "accuracy-and-inference-cost.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Generated:", OUT_DIR / "accuracy-and-inference-cost.pdf")


def build_fig3():
    # Two-column figure: 7.16 in wide x 2.25 in tall
    # Panel 1: GSM8K (384) Accuracy dot plot
    # Panel 2: SVAMP (1,000) Accuracy dot plot
    # Panel 3: 480-Cohort GSM8K (1,536 Cap) Failure & Outcome Breakdown (stacked bars)
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.16, 2.25),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.25], "wspace": 0.25}
    )

    methods = [
        "Raw Qwen",
        "Multi-answer teacher",
        "Qwen self-distilled",
        "Official solutions",
        "Astra short (480)",
        "Astra detailed (480)",
        "DeepSeek final (480)",
    ]
    gsm_acc = [94.0, 96.4, 95.3, 79.4, 76.3, 62.5, 93.0]
    sv_acc  = [91.5, 94.6, 92.1, 80.6, 77.1, 72.2, 92.3]
    y = np.arange(len(methods))[::-1]  # top to bottom

    dot_colors = [SLATE_DARK, SLATE_DARK, SLATE_BLUE, SLATE_LIGHT, AMBER, BRICK, TEAL]

    for ax, accs, raw_ref, title in [
        (ax1, gsm_acc, 94.0, "GSM8K Held-Out (384)"),
        (ax2, sv_acc,  91.5, "SVAMP Hist. (1,000)"),
    ]:
        # Alternating light row shading
        for idx, yi in enumerate(y):
            if idx % 2 == 1:
                ax.axhspan(yi - 0.45, yi + 0.45, color="#F8FAFC", zorder=0)
        ax.axvline(raw_ref, linestyle="--", linewidth=0.9, color=SLATE_LIGHT, zorder=1)
        for yi, a, c in zip(y, accs, dot_colors):
            sz = 46 if c in (BRICK, TEAL) else 34
            ax.scatter(a, yi, color=c, s=sz, zorder=3)
            # Label to the right unless near 100
            if a >= 93.5:
                ax.text(a - 2.2, yi, f"{a:.1f}", va="center", ha="right", fontsize=6.9,
                        color=c if c in (BRICK, TEAL) else SLATE_DARK,
                        fontweight="bold" if c in (BRICK, TEAL) else "normal")
            else:
                ax.text(a + 2.0, yi, f"{a:.1f}", va="center", ha="left", fontsize=6.9,
                        color=c if c in (BRICK, TEAL) else SLATE_DARK,
                        fontweight="bold" if c in (BRICK, TEAL) else "normal")
        ax.set_xlim(55, 102)
        ax.set_ylim(-0.6, 6.6)
        ax.set_xticks([60, 80, 100])
        ax.set_xlabel("Accuracy (%)")
        ax.set_title(title, fontweight="bold", pad=6)
        ax.grid(True, axis="x", linestyle=":", color=GRID, linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

    ax1.set_yticks(y)
    ax1.set_yticklabels(methods)
    for tick, c in zip(ax1.get_yticklabels(), dot_colors):
        if c in (BRICK, TEAL):
            tick.set_color(c)
            tick.set_fontweight("bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([])

    # Panel 3: Outcome breakdown on 480 cohort (GSM8K 384, 1,536 cap)
    # Row positions aligned with bottom 3 rows of ax1/ax2 (y = 2, 1, 0)
    cohort_y = np.array([2, 1, 0])
    correct_pct = np.array([293/384, 240/384, 357/384]) * 100
    wrong_term_pct = np.array([91/384, 43/384, 27/384]) * 100
    trunc_rep_pct = np.array([0.0, 95/384, 0.0]) * 100
    trunc_norep_pct = np.array([0.0, 6/384, 0.0]) * 100

    # Light background for upper non-480 rows to keep visual alignment
    ax3.text(50, 5.95, "480-Cohort GSM8K Outcomes\n(1,536-token output cap)", ha="center", va="center",
             fontsize=7.3, fontweight="bold", color=SLATE_DARK)

    ax3.barh(cohort_y, correct_pct, height=0.52, color=TEAL, label="Correct")
    ax3.barh(cohort_y, wrong_term_pct, left=correct_pct, height=0.52, color="#CBD5E1", label="Wrong (terminated)")
    ax3.barh([1], [95/384*100], left=[(240+43)/384*100], height=0.52,
             color=BRICK, hatch="///", edgecolor="#7C2D12", linewidth=0.5, label="Trunc. w/ repeat (95/384)")
    ax3.barh([1], [6/384*100], left=[(240+43+95)/384*100], height=0.52,
             color=AMBER, label="Trunc. no repeat (6/384)")

    # Direct count annotations inside bars
    for yi, c_cnt, w_cnt, r_cnt in zip(cohort_y, [293, 240, 357], [91, 43, 27], [0, 95, 0]):
        ax3.text(c_cnt/384*50, yi, f"{c_cnt}", va="center", ha="center", fontsize=7.0, color="white", fontweight="bold")
        if r_cnt > 0:
            left_r = (c_cnt + w_cnt)/384*100
            ax3.text(left_r + (r_cnt/384*50), yi, f"{r_cnt}", va="center", ha="center", fontsize=7.0, color="white", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.1", facecolor=BRICK, edgecolor="none", alpha=0.85))

    ax3.set_xlim(0, 100)
    ax3.set_ylim(-0.6, 6.6)
    ax3.set_xticks([0, 50, 100])
    ax3.set_xlabel("Share of 384 items (%)")
    ax3.set_yticks([])
    ax3.set_title("Failure Breakdown (480)", fontweight="bold", pad=6)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_visible(False)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 0.80), ncol=1, frameon=True,
               facecolor="#FFFFFF", edgecolor=GRID, fontsize=6.6, borderpad=0.35, labelspacing=0.25)

    fig.savefig(OUT_DIR / "distillation-comparison.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Generated:", OUT_DIR / "distillation-comparison.pdf")


def build_fig4():
    # Clean single-column figure: 3.50 in wide x 2.35 in tall (252pt)
    fig, axes = plt.subplots(
        2, 2, figsize=(3.50, 2.40), sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.28, "wspace": 0.14}
    )

    x = [0, 1]
    data = {
        (0, 0): ("GSM8K · 375 items", [351/384*100, 353/384*100], [356/384*100, 366/384*100], [351, 353], [356, 366]),
        (0, 1): ("GSM8K · 467 items", [359/384*100, 359/384*100], [354/384*100, 363/384*100], [359, 359], [354, 363]),
        (1, 0): ("SVAMP · 375 items", [924/1000*100, 924/1000*100], [910/1000*100, 922/1000*100], [924, 924], [910, 922]),
        (1, 1): ("SVAMP · 467 items", [925/1000*100, 925/1000*100], [898/1000*100, 911/1000*100], [925, 925], [898, 911]),
    }

    for (r, c), (title, y_fin, y_rea, cnt_fin, cnt_rea) in data.items():
        ax = axes[r, c]
        ax.plot(x, y_fin, color=TEAL, linestyle="-", marker="o", markersize=4.5, linewidth=1.3, label="Final only")
        ax.plot(x, y_rea, color=AMBER, linestyle="-", marker="s", markersize=4.2, linewidth=1.3, label="Reasoning + final")

        # Direct integer labels above/below points
        for xi, yf, yr, cf, cr in zip(x, y_fin, y_rea, cnt_fin, cnt_rea):
            if yf >= yr:
                ax.text(xi, yf + 0.45, f"{cf}", ha="center", va="bottom", fontsize=6.6, color=TEAL, fontweight="bold")
                ax.text(xi, yr - 0.55, f"{cr}", ha="center", va="top", fontsize=6.6, color=AMBER, fontweight="bold")
            else:
                ax.text(xi, yf - 0.55, f"{cf}", ha="center", va="top", fontsize=6.6, color=TEAL, fontweight="bold")
                ax.text(xi, yr + 0.45, f"{cr}", ha="center", va="bottom", fontsize=6.6, color=AMBER, fontweight="bold")

        ax.set_title(title, fontsize=7.6, fontweight="bold", pad=4)
        ax.set_xlim(-0.28, 1.28)
        ax.set_ylim(88.6, 97.0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["512", "1,536"])
        ax.set_yticks([90, 92, 94, 96])
        ax.grid(True, linestyle=":", color=GRID, linewidth=0.65)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_xlabel("Output budget")
    axes[1, 1].set_xlabel("Output budget")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.80)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=2,
               frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=7.2, borderpad=0.35)

    fig.savefig(OUT_DIR / "r1-budget-ablation.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Generated:", OUT_DIR / "r1-budget-ablation.pdf")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Render the paper figures from the published plot specification.")
    parser.add_argument("--overview", action="store_true", help="also re-export the Figure 1 SVG with Chromium")
    if parser.parse_args().overview:
        build_fig1_from_svg()
    build_fig2()
    build_fig3()
    build_fig4()
