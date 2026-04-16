"""
hl_theme.py
Hargreaves Lansdown brand colours and matplotlib theme for MMM visualisations.
"""
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# Brand palette
HL_NAVY   = "#003057"
HL_TEAL   = "#00B8A9"
HL_TEAL_D = "#008F83"
HL_DARK   = "#1A2B4A"
HL_MID    = "#5A6E82"
HL_LIGHT  = "#F4F7FB"
HL_SLATE  = "#AABBD0"
HL_WHITE  = "#FFFFFF"
HL_BORDER = "#D0DDE8"

CHANNEL_COLOURS = {
    "paid_search":  HL_TEAL,
    "paid_social":  "#2980B9",
    "display":      "#8E44AD",
    "email_crm":    "#27AE60",
    "tv_brand":     HL_NAVY,
    "affiliates":   "#E67E22",
}

CHANNEL_LABELS = {
    "paid_search":  "Paid Search",
    "paid_social":  "Paid Social",
    "display":      "Display",
    "email_crm":    "Email / CRM",
    "tv_brand":     "TV / Brand",
    "affiliates":   "Affiliates",
}

HL_CMAP = LinearSegmentedColormap.from_list(
    "hl_teal", [HL_LIGHT, HL_TEAL, HL_NAVY], N=256
)


def apply_hl_theme():
    mpl.rcParams.update({
        "figure.facecolor":   HL_WHITE,
        "figure.edgecolor":   HL_WHITE,
        "figure.dpi":         150,
        "savefig.dpi":        300,
        "savefig.bbox":       "tight",
        "savefig.facecolor":  HL_WHITE,
        "axes.facecolor":     HL_WHITE,
        "axes.edgecolor":     HL_BORDER,
        "axes.labelcolor":    HL_DARK,
        "axes.titlecolor":    HL_NAVY,
        "axes.titlesize":     13,
        "axes.titleweight":   "bold",
        "axes.labelsize":     11,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.grid":          True,
        "axes.prop_cycle":    mpl.cycler(color=list(CHANNEL_COLOURS.values())),
        "grid.color":         HL_BORDER,
        "grid.linewidth":     0.6,
        "grid.alpha":         0.7,
        "xtick.color":        HL_MID,
        "ytick.color":        HL_MID,
        "xtick.labelsize":    9,
        "ytick.labelsize":    9,
        "legend.frameon":     True,
        "legend.framealpha":  0.95,
        "legend.edgecolor":   HL_BORDER,
        "legend.fontsize":    9,
        "lines.linewidth":    2.0,
        "font.family":        "sans-serif",
        "font.sans-serif":    ["Arial", "DejaVu Sans"],
        "text.color":         HL_DARK,
    })


def hl_fig(nrows=1, ncols=1, figsize=None, title=None):
    apply_hl_theme()
    if figsize is None:
        figsize = (10, 4 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    fig.patch.set_facecolor(HL_WHITE)
    if title:
        fig.suptitle(title, fontsize=15, fontweight="bold",
                     color=HL_NAVY, y=1.02)
    return fig, axes


def add_hl_footer(fig, text="Hargreaves Lansdown | Marketing Mix Model POC | Synthetic Data"):
    fig.text(0.99, -0.01, text, ha="right", va="bottom",
             fontsize=7, color=HL_SLATE, style="italic",
             transform=fig.transFigure)


def style_axis(ax, xlabel=None, ylabel=None, title=None):
    if title:
        ax.set_title(title, color=HL_NAVY, fontweight="bold", fontsize=12, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=HL_MID, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=HL_MID, fontsize=10)
    ax.tick_params(colors=HL_MID)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(HL_BORDER)
    ax.spines["bottom"].set_color(HL_BORDER)
    return ax
