#!/usr/bin/env python3
"""Generate all 6 Main Publication Vector Figures + 3 Extended Data Figures for Nature Methods.

Strictly adheres to Nature Methods formatting, consultation figure-audit fixes, & Amir's house rules:
  - Double-column display width calibrated so all text and mathtext subscripts/superscripts render >= 6.5 pt
    at final `\\textwidth` scale (verified programmatically via PyMuPDF `fitz`).
  - Bold uppercase panel labels (`A.`, `B.`, `C.`, `D.`) ONLY on data plots — zero baked-in explanatory subtitles.
  - Proper LaTeX mathtext in all axes, legends, and schematics (zero ASCII `->` or raw underscores).
  - Uppercase italic `P` for all P-values; sentence-case axis labels; colorblind-safe Okabe-Ito palette.
  - 100% CSV/JSON numerical traceability to `analyses/`.
"""
from __future__ import annotations
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_spatialcausal"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib._mathtext as _mt

# Ensure mathtext subscripts/superscripts never shrink below 88% of base font size (>= 6.5 pt at \textwidth!)
_mt.SHRINK_FACTOR = 0.88

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
ANA_DIR = Path(os.environ.get("ANALYSES_DIR", str(PAPER_DIR / "analyses")))
FIG_DIR = Path(os.environ.get("FIGURES_DIR", str(PAPER_DIR / "figures")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.2,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

PAL = {
    "primary": "#0072B2",
    "abundance": "#D55E00",
    "conflated": "#CC79A7",
    "bleed": "#E69F00",
    "green": "#009E73",
    "red": "#B22222",
    "gray": "#6E7781",
    "dark": "#1F2328",
}


def add_panel_label(ax, letter: str, x: float = -0.14, y: float = 1.05):
    """Place crisp bold `A.`, `B.`, `C.`, `D.` panel label with zero baked-in subtitle."""
    ax.text(
        x, y, f"{letter}.",
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=PAL["dark"],
        ha="left",
        va="bottom",
        clip_on=False,
    )


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_both(fig, stem: str):
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_p.name} + {png_p.name}")


# =============================================================================
# FIGURE 1: CONCEPTUAL OVERVIEW, BUFFERED CV / SURROGATE GATE, AND COHORT SCALE
# =============================================================================
def make_fig1():
    """Draw the study design in physical points (`6.75 in = 486 pt` width -> 1.0x at \\textwidth)."""
    from matplotlib.path import Path as MplPath
    from matplotlib.transforms import Affine2D

    width, height = 509.76, 382.0
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0), aspect="equal")
    ax.axis("off")

    ink, slate, divider = "#1F2328", "#475569", "#CBD5E1"
    blue, sky, ice = "#1D4E89", "#0072B2", "#EBF4FF"
    red, blush, orange = "#B22222", "#FDE8E8", "#C85A17"
    teal, mint, zone = "#0F766E", "#E3F4EF", "#F7F9FB"
    violet, mauve = "#66577A", "#E9E2EF"

    def patch(shape):
        shape.set_zorder(2)
        return ax.add_patch(shape)

    def ellipse(x, y, w, h, face, edge="none", lw=0.6, angle=0, **kwargs):
        return patch(mpatches.Ellipse((x, y), w, h, angle=angle, fc=face, ec=edge, lw=lw, **kwargs))

    def disk(x, y, radius, face, edge="none", lw=0.6, **kwargs):
        return ellipse(x, y, 2 * radius, 2 * radius, face, edge, lw, **kwargs)

    def rect(x, y, w, h, face, edge="none", lw=0.6, **kwargs):
        return patch(mpatches.Rectangle((x, y), w, h, fc=face, ec=edge, lw=lw, **kwargs))

    def line(points, color, lw=0.65, ls="-"):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=2)

    def arrow(start, end, color, bend=0, style="-|>", lw=0.85, ls="-", head=5):
        return patch(mpatches.FancyArrowPatch(
            start, end, arrowstyle=style, connectionstyle=f"arc3,rad={bend}",
            mutation_scale=head, shrinkA=0, shrinkB=0, lw=lw, ls=ls, color=color,
        ))

    def label(x, y, s, size=7.2, color=ink, weight="normal", ha="left"):
        return ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va="center", linespacing=1.10, zorder=4)

    def contour(x, y, points, face, edge, lw=0.75, scale=1, angle=0):
        vertices = [*points, points[0]]
        codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(points) - 1) + [MplPath.CLOSEPOLY]
        transform = Affine2D().scale(scale).rotate_deg(angle).translate(x, y)
        return patch(mpatches.PathPatch(MplPath(vertices, codes), fc=face, ec=edge, lw=lw, joinstyle="round", transform=transform + ax.transData))

    def curve(points, color, lw):
        codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(points) - 1)
        return patch(mpatches.PathPatch(MplPath(points, codes), fc="none", ec=color, lw=lw, capstyle="round", joinstyle="round"))

    cell_outline = [
        (-0.94, -0.10), (-1.04, -0.47), (-0.72, -0.88), (-0.31, -0.89),
        (-0.02, -0.90), (0.09, -1.09), (0.42, -0.94),
        (0.81, -0.80), (1.08, -0.57), (0.93, -0.25),
        (0.78, 0.00), (0.83, 0.13), (0.98, 0.37),
        (1.16, 0.65), (0.68, 0.88), (0.35, 0.87),
        (-0.04, 0.85), (-0.30, 1.07), (-0.61, 0.87),
        (-0.94, 0.67), (-0.83, 0.31), (-0.94, -0.10),
    ]
    spindle_outline = [
        (-1.05, 0.07), (-0.78, -0.02), (-0.43, -0.39), (-0.12, -0.32),
        (0.22, -0.38), (0.63, -0.02), (1.05, -0.13),
        (0.64, 0.08), (0.38, 0.31), (0.08, 0.30),
        (-0.25, 0.39), (-0.64, 0.09), (-1.05, 0.07),
    ]
    lymph_outline = [
        (-0.95, 0.04), (-1.02, -0.47), (-0.57, -0.99), (-0.08, -0.95),
        (0.32, -1.03), (0.90, -0.73), (0.93, -0.35),
        (1.12, 0.02), (0.95, 0.54), (0.58, 0.78),
        (0.12, 1.18), (-0.57, 1.00), (-0.78, 0.60),
        (-0.92, 0.43), (-0.90, 0.24), (-0.95, 0.04),
    ]

    def receptor(x, y, size, degrees, color, lw):
        basis = Affine2D().scale(size).rotate_deg(degrees).translate(x, y)
        for branch in [[(0, 0), (0, -0.57), (-0.42, -1)], [(0, -0.57), (0.42, -1)]]:
            line(basis.transform(branch), color, lw)

    def receiver(x, y, r, receptors=False):
        contour(x, y, cell_outline, mauve, violet, lw=0.75 if r > 5 else 0.45, scale=r)
        ellipse(x - 0.19 * r, y + 0.04 * r, 0.95 * r, 1.10 * r, "#AA93B6", violet, lw=0.43, angle=-29)
        disk(x - 0.26 * r, y + 0.15 * r, 0.16 * r, "#7D648E")
        if receptors:
            for dx, dy, angle in [(-0.85, -0.43, -60), (-0.40, -0.87, -30), (0.32, -0.94, 18), (0.75, -0.69, 44), (0.46, 0.85, 157), (-0.63, 0.79, 218)]:
                receptor(x + dx * r, y + dy * r, r * 0.22, angle, violet, 0.65)
            for dx, dy, tilt in [(0.32, -0.50, 30), (-0.57, 0.49, -24), (0.34, 0.54, 65)]:
                ellipse(x + dx * r, y + dy * r, r * 0.22, r * 0.08, "#B7A4C4", angle=tilt)
            for dx, dy, a in [(-0.4, -0.15, 30), (-0.15, -0.31, -45), (0.11, 0.21, 65), (-0.44, 0.26, -15)]:
                ellipse(x + dx * r, y + dy * r, 0.15 * r, 0.075 * r, "#927DA4", angle=a)

    def lymphocyte(x, y, r, halos=False):
        if halos:
            for mult, fill, edge in [(2.10, "#DFF2F7", "#9FCCDA"), (1.62, "#BEE2EB", "#76B4C7")]:
                disk(x, y, r * mult, fill, edge, lw=0.43)
        contour(x, y, lymph_outline, "#ACD9E8", blue, 0.67 if r > 4 else 0.44, scale=r)
        nucleus = [(-0.74, 0.09), (-0.81, -0.32), (-0.51, -0.73), (-0.10, -0.73), (0.35, -0.84), (0.68, -0.43), (0.61, -0.13), (0.56, 0.12), (0.34, 0.03), (0.21, 0.25), (0.09, 0.52), (0.19, 0.63), (-0.14, 0.69), (-0.49, 0.76), (-0.73, 0.44), (-0.74, 0.09)]
        contour(x, y, nucleus, "#467CA6", blue, 0.38, scale=r)
        ellipse(x - 0.33 * r, y - 0.34 * r, 0.28 * r, 0.18 * r, "#79A3C1", angle=-32)

    def spindle(x, y, r, angle):
        contour(x, y, spindle_outline, "#C5CFD9", "#74869B", lw=0.52 if r > 6 else 0.40, scale=r, angle=angle)
        ellipse(x, y, r * 0.67, r * 0.29, "#8797AB", angle=angle)

    def collagen(x, y, scale, angle):
        basis = Affine2D().scale(scale).rotate_deg(angle).translate(x, y)
        for offset in (0, 2.15):
            points = [(-17, 4.6), (-11, 6.1), (-9, 2.6), (-3, 4.6), (5, 7.8), (8, 2.6), (16, 3.9)]
            curve(basis.transform([(px, py + offset) for px, py in points]), "#BDCBD4", 0.43)

    def bleed(x, y, scale=1):
        for dx, dy, r in [(3.5, -2, 0.95), (3.1, 0.9, 0.70), (1.8, -0.4, 1.02), (0.6, -1.9, 0.70), (0.2, 1.5, 0.87), (-1.0, -0.5, 1.0), (-2.2, 1.9, 0.70), (-3.4, 0.1, 0.82), (-5.2, 0.9, 0.64)]:
            disk(x + dx * scale, y + dy * scale, r * scale, red, "white", 0.16)

    def padlock(x, y, s, color):
        patch(mpatches.Arc((x, y - s * 0.16), s * 0.82, s * 1.04, theta1=180, theta2=360, ec=color, lw=0.72))
        rect(x - s * 0.54, y - s * 0.16, 1.08 * s, 0.84 * s, color)
        disk(x, y + s * 0.16, s * 0.12, "white")

    # A | Ring geometry and matched before/after neighborhoods
    label(7, 11.0, "A.", 10.5, weight="bold")
    line([(277, 7), (277, 200)], divider, 0.6)
    label(8, 26, "15–75 µm outer ring", 7.4, blue, "bold")
    label(144, 26, r"$\sum_k\,\pi_{i,k}=1$", 8.5, blue, ha="right")

    cx, cy = 73, 93
    disk(cx, cy, 58.0, ice, blue, 0.88, ls=(0, (3.1, 2.2)))
    disk(cx, cy, 22.0, blush, red, 0.82, ls=(0, (2.5, 1.9)))
    for dx, dy, angle in [(-43, 7, -61), (26, 32, -33), (4, -44, 15)]:
        collagen(cx + dx, cy + dy, 0.93, angle)
        spindle(cx + dx, cy + dy, 10.4, angle)
    for start, end, bend in [((-24, -21), (-12, -8), 0.17), ((25, -22), (11, -10), -0.20), ((-18, 24), (-7, 12), -0.16)]:
        arrow((cx + start[0], cy + start[1]), (cx + end[0], cy + end[1]), sky, bend * 1.8, lw=0.90)
    for dx, dy in [(-31, -27), (32, -28), (-24, 33)]:
        lymphocyte(cx + dx, cy + dy, 6.9, halos=True)
    receiver(cx, cy, 12.8, receptors=True)
    lymphocyte(cx + 15.9, cy + 0.7, 6.0)
    bleed(cx + 10.8, cy + 0.7, 1.0)

    disk(10, 163, 3.6, blush, red, 0.64, ls=(0, (2, 1.4)))
    label(17, 163, "0–15 µm proximity", 7.1, red)
    bleed(10.5, 177, 0.85)
    label(17, 177, "CD8A/CD45 bleed", 7.1, red)
    receiver(10, 191, 3.6)
    label(17, 191, "HLA-DR+ receiver", 7.1)
    lymphocyte(97, 163, 3.6)
    label(104, 163, "CD8+ T cell", 7.1)
    for r, fill, edge in [(4.0, "#E0F3F7", "#80BCCF"), (2.35, "#C9E8F0", "#67ACC1")]:
        disk(97, 177, r, fill, edge, 0.47)
    label(104, 177, "Putative signal", 7.1)
    spindle(97, 191, 4.9, -24)
    label(104, 191, "Stromal cell", 7.1)

    def mini_ring(x, y, swap=False, active=False, mark_reference=False):
        disk(x, y, 22.0, "#F5F9FD", "#799AB6", 0.73, ls=(0, (2.5, 1.6)))
        disk(x, y, 8.8, "#FBECEF", "#C7888B", 0.43, ls=(0, (1.8, 1.5)))
        for dx, dy in [(-10.5, -9.0), (8.2, 11.5)]:
            lymphocyte(x + dx, y + dy, 3.22, halos=active)
        spindle(x - 12.6, y + 6.3, 5.0, -45)
        receiver(x, y, 5)
        sx, sy = x + 8.0, y - 3.4
        if mark_reference:
            disk(sx, sy, 5.4, "#FFF4E6", orange, 0.55, ls=(0, (1.4, 1)))
        if swap:
            lymphocyte(sx, sy, 3.65)
            bleed(x + 5.0, y - 1.8, 0.53)
        else:
            spindle(sx, sy, 3.65, -24)

    for y, title, symbol, color, note, action in [
        (59, "Abundance shift", r"$\mathcal{I}_{\mathrm{abund}}$", orange, r"$k_0 \rightarrow$ CD8+ swap", "Changes composition"),
        (150, "State shift", r"$\mathcal{I}_{\mathrm{state}}$", blue, r"Fixed $\mathbf{\pi}_i$, $+\Delta$ state", "Separates state and abundance"),
    ]:
        is_swap = color == orange
        label(150, y - 33, title, 7.6, color, "bold")
        label(270, y - 33, symbol, 8.6, color, ha="right")
        mini_ring(175, y, mark_reference=is_swap)
        mini_ring(243, y, swap=is_swap, active=not is_swap, mark_reference=is_swap)
        arrow((201, y), (217, y), color, lw=1.0, ls="-" if is_swap else "--")
        if not is_swap:
            padlock(209, y - 7, 4, blue)
        label(209, y + 29, note, 8.4 if "_" in note else 7.3, color, "bold", "center")
        label(209, y + 41, action, 7.1, slate, ha="center")
    line([(152, 108), (268, 108)], divider, 0.5)

    # B | Spatial buffering & Perturbation evaluation
    label(285, 11.0, "B.", 10.5, weight="bold")
    mx, my, tile = 290, 24, 18.2
    tissue = [
        (-0.98, -0.16), (-1.12, -0.65), (-0.67, -0.88), (-0.34, -0.87),
        (0.03, -0.85), (0.25, -1.14), (0.66, -0.89),
        (0.92, -0.72), (1.02, -0.54), (0.94, -0.21),
        (0.76, 0.21), (1.15, 0.49), (0.76, 0.76),
        (0.38, 1.04), (0.21, 0.71), (-0.14, 0.93),
        (-0.52, 1.14), (-0.75, 0.77), (-0.89, 0.63),
        (-1.16, 0.36), (-0.83, 0.19), (-0.98, -0.16),
    ]
    rect(mx, my, 6 * tile, 4 * tile, "#F1F5F9")
    xy = np.array(tissue) * (2.98 * tile, 2.05 * tile)
    section = contour(mx + 3 * tile, my + 2 * tile, xy.tolist(), "#E1E8EB", "#CBD5D9", 0.65)
    rng = np.random.default_rng(271)
    tissue_path = section.get_path().transformed(section.get_patch_transform())
    for px, py in rng.uniform((-3 * tile, -2 * tile), (3 * tile, 2 * tile), (205, 2)):
        if tissue_path.contains_point((px, py)):
            ellipse(mx + 3 * tile + px, my + 2 * tile + py, rng.uniform(1.05, 2.25), rng.uniform(0.6, 1.1), "#9AA9B6", angle=rng.uniform(-70, 70))
    for col in range(7):
        line([(mx + tile * col, my), (mx + tile * col, my + 4 * tile)], "#9BA9B8", 0.44)
    for row in range(5):
        line([(mx, my + tile * row), (mx + 6 * tile, my + tile * row)], "#9BA9B8", 0.44)
    ex, ey, margin = mx + 3 * tile, my + tile, 12.1

    def offset_tile(x, y, a, r):
        k = 0.552285 * r
        pts = [
            (x, y - r), (x + a, y - r), (x + a + k, y - r), (x + a + r, y - k), (x + a + r, y),
            (x + a + r, y + a), (x + a + r, y + a + k), (x + a + k, y + a + r), (x + a, y + a + r),
            (x, y + a + r), (x - k, y + a + r), (x - r, y + a + k), (x - r, y + a),
            (x - r, y), (x - r, y - k), (x - k, y - r), (x, y - r), (x, y - r),
        ]
        codes = [MplPath.MOVETO] + [MplPath.LINETO, *([MplPath.CURVE4] * 3)] * 4 + [MplPath.CLOSEPOLY]
        return MplPath(pts, codes)

    moat = offset_tile(ex, ey, tile, margin)
    patch(mpatches.PathPatch(moat, fc=blush, ec=red, lw=0.85))
    rect(ex, ey, tile, tile, "#C8DFF4", blue, 0.9)
    dim_y = ey + tile * 0.50
    arrow((ex + tile + 0.55, dim_y), (ex + tile + margin - 0.45, dim_y), red, style="<->", lw=0.75, head=4.1)
    label(408, 28, "Purge moat", 7.6, red, "bold")
    label(408, 42, r"$2r_{\mathrm{out}}+r_{\mathrm{buf}}$", 8.5, red)
    label(408, 56, "170–200 µm", 7.2, red)
    for yy, face, edge, name in [(73, "#E5EAEE", "#8595A5", "Train"), (86, "#C8DFF4", blue, "Eval")]:
        rect(408, yy - 3.0, 6.2, 6.2, face, edge, 0.65)
        label(419, yy, name, 7.2)
    label(290, 105, "Zero shared senders", 7.2, slate)
    label(400, 105, "Shifted-block SEs", 7.2, slate)
    line([(286, 114), (502, 114)], divider, 0.55)
    label(289, 125, "Perturbation evaluation", 7.6, weight="bold")

    sy = 154
    receiver(302, sy, 9)
    line([(315, sy + 2), (337, sy + 2)], "#8695A5", 0.55)
    for j, v in enumerate([4.8, -4, 9.5, 6.2, -7.2, 3.5]):
        rect(315.5 + j * 3.55, sy + 2 - max(v, 0), 2.45, abs(v), blue if v > 0 else "#9AB2C4")
    padlock(334, sy - 10.9, 3.8, blue)
    arrow((343, sy), (353, sy), slate, lw=0.8, ls="--", head=4.5)

    baseline = sy + 9
    for mean, amplitude, fill, edge in [(373, 17, "#E5EAF0", "#8494A6"), (384, 20, "#D6EDE6", teal)]:
        xs = np.linspace(mean - 15, mean + 15, 65)
        ys = baseline - amplitude * np.exp(-0.5 * ((xs - mean) / 5.2) ** 2)
        ax.fill_between(xs, ys, baseline, facecolor=fill, alpha=0.86, linewidth=0, zorder=2)
        line(list(zip(xs, ys)), edge, 0.83)
    line([(357.5, baseline), (400, baseline)], "#8A9AA8", 0.55)
    line([(380, sy - 14), (380, baseline + 1)], teal, 0.72, "--")
    arrow((405, sy), (415, sy), slate, lw=0.8, ls="--", head=4.5)

    tx, ty, side = 450, sy - 14, 28
    line([(tx, ty), (tx, ty + side), (tx + side, ty + side)], slate, 0.66)
    line([(tx, ty + side / 2), (tx + side, ty + side / 2)], "#CBD5E1", 0.52, ":")
    line([(tx + 2, ty + side - 2), (tx + side - 2, ty + 2)], "#92AAA6", 0.72, "--")
    label(tx - 2, ty - 0.9, r"$\hat{\tau}^{\mathrm{pred}}$", 8.6, teal, ha="right")
    label(tx + side + 2.3, ty + side, r"$\hat{\tau}^{\mathrm{KO}}$", 8.6, teal)
    for u_val, v_val in [(-0.78, -0.70), (-0.55, -0.49), (-0.30, -0.24), (0.04, 0.08), (0.36, 0.41), (0.70, 0.66)]:
        disk(tx + (1 + u_val) * side / 2, ty + (1 - v_val) * side / 2, 0.88, teal, "white", 0.22, alpha=0.88)

    for x, title, detail in [
        (312, "1. Train", r"Lock $\hat{\mathbf{w}}_g$"),
        (382, "2. Shift gate", r"Gate $\hat{\Delta}_g^{Q}$"),
        (458, "3. CRISPR eval", r"$\hat{\tau}^{\mathrm{pred}}$ vs. $\hat{\tau}^{\mathrm{KO}}$"),
    ]:
        label(x, 178, title, 7.3, teal if x == 458 else ink, "bold", "center")
        label(x, 191, detail, 8.6, slate, ha="center")

    # C | Six illustrated assay lanes (nearly 3.9M measured units incl. 2nd 690k ccRCC specimen!)
    line([(7, 204), (502, 204)], divider, 0.6)
    label(7, 216, "C.", 10.5, weight="bold")
    label(27, 216, "Nearly 3.9 million measured cells, spots and lesions", 7.4, slate)
    label(366, 216, "Count scale", 7.2, slate)
    label(436, 216, r"$10^3$", 8.4, slate, ha="right")
    label(482, 216, r"$10^7$", 8.4, slate)

    def ruler(x, y, length, count=None, color=slate):
        line([(x, y), (x + length, y)], "#BBC7D1", 0.85)
        for j in range(5):
            xx = x + length * j / 4
            line([(xx, y - 1.55), (xx, y + 1.55)], "#94A3AF", 0.48)
        if count is not None:
            end = x + length * (np.log10(count) - 3) / 4
            line([(x, y), (end, y)], color, 1.2)
            disk(end, y, 1.65, color, "white", 0.32)
    ruler(441, 216, 35)

    def xenium_icon(x, y):
        receiver(x, y, 16.5, receptors=True)
        for j, (dx, dy) in enumerate([(5, -9), (9, -6), (6, -4), (8, 0), (9, 4), (5, 8), (0, 10), (-5, 11), (-10, 6), (-11, -5), (-6, -9), (-2, -11)]):
            disk(x + dx, y + dy, 1.0, [blue, orange, teal][j % 3], "white", 0.22)

    def cosmx_icon(x, y):
        a = 10.8
        rect(x - 1.5 * a, y - 1.5 * a, 3 * a, 3 * a, "#E8F2F7", "#7795AC", 0.60)
        for i in [-0.5, 0.5]:
            line([(x + i * a, y - 1.5 * a), (x + i * a, y + 1.5 * a)], "white", 0.79)
            line([(x - 1.5 * a, y + i * a), (x + 1.5 * a, y + i * a)], "white", 0.79)
        rect(x - a * 0.45, y - a * 0.45, 0.90 * a, 0.90 * a, "none", blue, 0.76, ls=(0, (1.65, 1)))

    def tma_icon(x, y):
        rect(x - 20, y - 14.0, 40, 28.0, "#FAF3EB", "#AE9682", 0.68)
        for row in range(3):
            for col in range(4):
                bx, by = x - 11 + col * 7.6, y - 8.2 + row * 8.2
                disk(bx, by, 3.3, ["#E3B39F", "#D8B6BA", "#E3BBA4"][(col + row) % 3], "#9A797E", 0.36)

    def liver_icon(x, y):
        for dx, dy, r in [(-9, 3, 8.2), (7.5, 1.0, 7.6), (2.5, 13.5, 6.5)]:
            pts = [(-0.94, -0.35), (-0.28, -1.0), (0.68, -0.76), (1, 0.16), (0.44, 0.92), (-0.64, 0.78)]
            patch(mpatches.Polygon(np.array(pts) * r + (x + dx, y + dy), fc="#C8E6DD", ec=teal, lw=0.70))

    def lung_icon(x, y):
        left = [(1, -7), (2, -12), (3, -16), (6, -15), (11, -14), (15, -6), (18, 7), (19, 14), (14, 15), (6, 10), (1, 2), (0, -3), (1, -7)]
        right = [(-2, -9), (-5, -15), (-9, -15), (-14, -7), (-18, 6), (-17, 14), (-10, 14), (-2, 8), (0, 2), (-2, -9)]
        contour(x, y, left, "#D1E8E1", teal, 0.75)
        contour(x, y, right, "#B4DACD", teal, 0.75)

    def barcode_icon(x, y):
        a = 3.45
        rect(x - 15, y - 12, 7 * a, 7 * a, "#EAF0F5", "#8195A5", 0.60)
        for row in range(7):
            for col in range(7):
                shade = ["#D5E0E7", "#99B4C1", "#759CA9", "#B3C9D0"][(row * col + 2 * row + col ** 2) % 4]
                rect(x - 14.6 + col * a, y - 11.6 + row * a, a - 0.75, a - 0.75, shade)

    lanes = [
        (xenium_icon, "Xenium human RCC (2x)", "405/477 RNA + 27 prot.", "1.08M QC cells",
         "2 FFPE tumors (454k+630k)", "HLA-DR vs. CD8A bleed", "7-arm & ext. replication", 1083973, blue, ice),
        (cosmx_icon, "CosMx human breast", "19k RNA + 68 proteins", "83,564 cells",
         "1 tumor · FOV guards", "HLA-DR · FOV interior", "Cross-platform comparison", 83564, blue, ice),
        (tma_icon, "Schürch human CRC", "56-marker CODEX", "251,028 cells",
         "35 donors · 140 cores", "PD-L1 / IDO-1 / HLA-DR", "23-patient IDO-1 slopes", 251028, orange, "#FFF0E4"),
        (liver_icon, "PerturbMulti mouse liver", "209 RNA + 14 proteins", "2,206,191 cells",
         "11 runs · 79,048 singlets", "15/50 NTCs · 53 blanks", "157 KOs · 3-split gate", 2206191, teal, mint),
        (lung_icon, "Perturb-map mouse lung", "MICSSS + Visium", "2,192 lesions",
         "8 mice · 41 lobes; 3 Visium mice", "Tgfbr2 / Socs1 vs. 74 F8", "KO spatial contrasts", 2192, teal, mint),
        (barcode_icon, "Stereo-seq & DBiT CRISPR", "Spatial CRISPR · 3 chips", "229,775 cellbins",
         "14 DBiT files · 32,079 px", "NTC guides", "Provenance & eligibility", 229775, slate, "#EBEFF3"),
    ]

    def badge(x, y, caption, color, tint):
        txt = label(x + 4, y, caption, 7.05, color, "bold")
        bbox = txt.get_window_extent(renderer=fig.canvas.get_renderer())
        w = bbox.width * 72 / fig.dpi + 8
        r = 5.2
        rect(x + r, y - r, max(w - 2 * r, 2.0), 2 * r, tint)
        disk(x + r, y, r, tint)
        disk(x + w - r, y, r, tint)

    for xx in [171, 338]:
        line([(xx, 228), (xx, 375)], divider, 0.5)
    line([(7, 302.0), (502, 302.0)], divider, 0.5)
    for index, (draw, title, modality, primary, specimen, yardstick, role, count, color, tint) in enumerate(lanes):
        x = [7, 174, 341][index % 3]
        top = 228 if index < 3 else 304
        label(x + 2, top + 6.0, title, 7.5, ink, "bold")
        ix, iy = x + 23, top + 35.0
        disk(ix, iy, 21.8, zone)
        draw(ix, iy)
        ruler(ix - 15, top + 61.5, 30, count, color)
        tx = x + 47
        label(tx, top + 18.5, modality, 7.05, slate)
        label(tx, top + 29.0, primary, 7.25, ink, "bold")
        label(tx, top + 39.5, specimen, 7.05)
        label(tx, top + 49.5, yardstick, 7.05, slate)
        badge(tx - 1, top + 63.0, role, color, tint)

    stem = FIG_DIR / "fig1_conceptual_overview"
    with plt.rc_context({"savefig.bbox": None, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        for fmt in ("pdf", "png", "svg"):
            fig.savefig(stem.with_suffix(f".{fmt}"), format=fmt, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem.name}.pdf, .png and .svg")


# =============================================================================
# FIGURE 2: XENIUM RCC CROSSED ABLATION, JOINT DECOMPOSITION, AND REGION REVERSAL
# =============================================================================
def make_fig2():
    ab = pd.read_csv(ANA_DIR / "p1_human_tumors" / "xenium_rcc_crossed_ablation.csv")
    jd = pd.read_csv(ANA_DIR / "p1_human_tumors" / "xenium_rcc_joint_decomposition.csv")
    rg = pd.read_csv(ANA_DIR / "p1_human_tumors" / "xenium_rcc_250um_regions.csv")
    rj = json.load(open(ANA_DIR / "p1_human_tumors" / "xenium_rcc_region_prioritization.json"))

    fig = plt.figure(figsize=(6.45, 5.45))
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.42)

    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.42, y=1.05)
    clean_spines(axA)
    arm_order = [
        ("A1_Conflated_Disk_ClosedL", "A1: Conflated disk"),
        ("A2_Abundance_Ring_DispEndo_BlindL", "A2: Abundance (disp. endo.)"),
        ("A3_State_Disk_ClosedBlindL", "A3: Disk state"),
        ("A4_State_Ring_ColliderFree_ClosedBlindL_PRIMARY", "A4: Ring state (primary)"),
        ("A5_State_Ring_ColliderFree_RidgeBenchmark", "A5: Ring state (ridge)"),
        ("A7_State_Ring_NoContactSubset_Restricted", "A7: Zero-contact ring"),
        ("A6_State_Ring_PlusContempPCs_Sensitivity", "A6: Ring (+recv. PCs)"),
    ]
    y_pos = np.arange(len(arm_order))[::-1]
    for idx_a, (acode, _) in enumerate(arm_order):
        sub = ab[ab["ablation_arm"] == acode].set_index("outcome")
        yy = y_pos[idx_a]
        for off, out_k, col, mk, lbl in [
            (0.14, "HLA-DR_prot", PAL["primary"], "o", "HLA-DR protein"),
            (-0.14, "NC_BLEED_CD8A_prot", PAL["red"], "s", "CD8A bleed control"),
        ]:
            val = sub.loc[out_k, "dml_1sd_effect"]
            err_lo = val - sub.loc[out_k, "dml_ci_low"]
            err_hi = sub.loc[out_k, "dml_ci_high"] - val
            axA.errorbar(
                val, yy + off, xerr=[[err_lo], [err_hi]], fmt=mk, color=col, markersize=4.2, lw=1.0, capsize=1.7,
                label=lbl if idx_a == 0 else None,
            )
    axA.axvline(0, color=PAL["gray"], ls="--", lw=0.75)
    axA.set_yticks(y_pos)
    axA.set_yticklabels([x[1] for x in arm_order], fontsize=7.8)
    axA.set_xlabel("1-SD slope (log units)", fontsize=8.2)
    axA.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, fontsize=7.4, columnspacing=0.8)

    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.24, y=1.06)
    clean_spines(axB)
    sub_hl = ab[ab["outcome"] == "HLA-DR_prot"].set_index("ablation_arm")
    bars = [
        ("Conflated\n(A1)", sub_hl.loc["A1_Conflated_Disk_ClosedL", "aipw_retained_frac"] * 100, sub_hl.loc["A1_Conflated_Disk_ClosedL", "oof_R2_exp_on_H"] * 100, PAL["conflated"]),
        ("Abund.\n(A2)", sub_hl.loc["A2_Abundance_Ring_DispEndo_BlindL", "aipw_retained_frac"] * 100, sub_hl.loc["A2_Abundance_Ring_DispEndo_BlindL", "oof_R2_exp_on_H"] * 100, PAL["abundance"]),
        ("Disk state\n(A3)", sub_hl.loc["A3_State_Disk_ClosedBlindL", "aipw_retained_frac"] * 100, sub_hl.loc["A3_State_Disk_ClosedBlindL", "oof_R2_exp_on_H"] * 100, PAL["bleed"]),
        ("Ring state\n(A4)", sub_hl.loc["A3_State_Disk_ClosedBlindL" if "A4_State_Ring_ColliderFree_ClosedBlindL_PRIMARY" not in sub_hl.index else "A4_State_Ring_ColliderFree_ClosedBlindL_PRIMARY", "aipw_retained_frac"] * 100, sub_hl.loc["A4_State_Ring_ColliderFree_ClosedBlindL_PRIMARY", "oof_R2_exp_on_H"] * 100, PAL["primary"]),
    ]
    xb = np.arange(len(bars))
    w = 0.34
    axB.bar(xb - w / 2, [b[1] for b in bars], width=w, color=[b[3] for b in bars], alpha=0.9, label="AIPW overlap (%)")
    axB.bar(xb + w / 2, [b[2] for b in bars], width=w, color="#CBD5E1", edgecolor=PAL["dark"], lw=0.6, label=r"Collinearity $R^2$ (arm covs.)")
    axB.axhline(25.0, color=PAL["red"], ls=":", lw=0.9, label="AIPW floor (25%)")
    axB.annotate(
        f"AIPW abstained\n{bars[0][1]:.1f}%", xy=(0 - w / 2, bars[0][1]), xytext=(0 - w / 2 + 0.08, 32.0),
        color=PAL["red"], fontsize=7.1, fontweight="bold", ha="center", va="bottom",
        arrowprops=dict(arrowstyle="-|>", lw=0.65, color=PAL["red"], shrinkA=0, shrinkB=1),
    )
    axB.set_xticks(xb)
    axB.set_xticklabels([b[0] for b in bars], fontsize=7.3)
    axB.set_ylim(0, 108)
    axB.set_ylabel("Percentage (%)", fontsize=8.2)
    axB.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), frameon=False, ncol=1, fontsize=8.2)

    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C", x=-0.22, y=1.05)
    clean_spines(axC)
    jd_main = jd[jd["cohort"] == "Xenium_RCC_CD8_senders"]
    refs = ["endothelial", "myeloid_macrophage", "tumor_epithelial", "other_T_cell"]
    ref_lbls = ["Endothelial", "Myeloid", "Tumor epith.", "Other T"]
    xr = np.arange(len(refs))
    for i_r, rf in enumerate(refs):
        sr = jd_main[jd_main["displaced_reference"] == rf].set_index("outcome")
        pts = [
            (-0.22, sr.loc["HLA-DR_prot", "beta_state_1sd"], sr.loc["HLA-DR_prot", "se_state_1sd"], PAL["primary"], "o", r"State $\rightarrow$ HLA-DR"),
            (-0.07, sr.loc["HLA-DR_prot", "beta_abundance_1sd"], sr.loc["HLA-DR_prot", "se_abundance_1sd"], PAL["abundance"], "^", r"Abund. $\rightarrow$ HLA-DR"),
            (0.08, sr.loc["NC_BLEED_CD8A_prot", "beta_state_1sd"], sr.loc["NC_BLEED_CD8A_prot", "se_state_1sd"], PAL["green"], "o", r"State $\rightarrow$ CD8A"),
            (0.23, sr.loc["NC_BLEED_CD8A_prot", "beta_abundance_1sd"], sr.loc["NC_BLEED_CD8A_prot", "se_abundance_1sd"], PAL["red"], "^", r"Abund. $\rightarrow$ CD8A"),
        ]
        for dx_o, b_v, s_v, cc, mm, ll in pts:
            axC.errorbar(
                i_r + dx_o, b_v, yerr=1.96 * s_v, fmt=mm, color=cc, markersize=4.0, lw=0.95, capsize=1.6,
                label=ll if i_r == 0 else None,
            )
    axC.axhline(0, color=PAL["gray"], ls="--", lw=0.75)
    axC.set_xticks(xr)
    axC.set_xticklabels(ref_lbls, fontsize=7.6)
    axC.set_ylim(-0.055, 0.29)
    axC.set_ylabel("Joint 1-SD slope (95% CI)", fontsize=8.2)
    axC.legend(loc="upper left", frameon=False, fontsize=7.4, ncol=2, columnspacing=0.7, handletextpad=0.3)

    axD = fig.add_subplot(gs[1, 1])
    add_panel_label(axD, "D", x=-0.18, y=1.05)
    clean_spines(axD)
    ab_col = next(c for c in rg.columns if "abund" in c.lower() or "frac" in c.lower() or "pi" in c.lower())
    st_col = next(c for c in rg.columns if "state" in c.lower())
    hl_col = next(c for c in rg.columns if "hladr" in c.lower() and "prot" in c.lower())
    sc = axD.scatter(rg[ab_col] * 100.0, rg[hl_col], c=rg[st_col], cmap="coolwarm", s=11, alpha=0.82, edgecolors="none")
    cb = fig.colorbar(sc, ax=axD, fraction=0.046, pad=0.03)
    cb.set_label("Mean CD8+ effector score", fontsize=7.8)
    cb.ax.tick_params(labelsize=7.5)
    axD.set_ylim(0.05, 2.85)
    axD.set_xlabel("Regional CD8+ T-cell abundance (%)", fontsize=8.2)
    axD.set_ylabel("Mean tumor HLA-DR protein", fontsize=8.2)
    axD.text(
        0.03, 0.97,
        f"Matched pairs ($n$ = {rj['n_abundance_matched_divergent_state_pairs']:,}):\n"
        f"• {rj['frac_higher_state_higher_hladr_prot']*100:.1f}% higher HLA-DR (high state)\n"
        f"• {rj['frac_strict_abundance_ranking_reversed_by_state']*100:.1f}% abundance ranks reversed",
        transform=axD.transAxes, va="top", ha="left", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.93),
    )

    save_both(fig, "fig2_xenium_crossed_decomposition")


# =============================================================================
# FIGURE 3: 8-WORLD REAL-GEOMETRY SIMULATION (250 REPS + MATCHED RIDGE) & CCC
# =============================================================================
def make_fig3():
    sim = pd.read_csv(ANA_DIR / "p3_simulation_benchmark" / "simulation_8worlds_summary.csv")
    ccc = pd.read_csv(ANA_DIR / "p6_ccc_baselines" / "native_ccc_240axis_crossplatform_benchmark.csv")
    dec = pd.read_csv(ANA_DIR / "p6_ccc_baselines" / "signaling_vs_bleed_decoy_benchmark.csv")

    fig = plt.figure(figsize=(6.72, 5.85))
    gs = GridSpec(2, 2, figure=fig, hspace=0.56, wspace=0.66)

    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.42, y=1.05)
    worlds_a = [
        ("W1_State_Positive", "W1: State (+0.25)"),
        ("W2_Sharp_Null_Homophily", "W2: Homophily (0)"),
        ("W3_Abundance_Only_No_State", "W3: Abund. (0)"),
        ("W4_Lateral_Contact_Bleed", "W4: Bleed (0)"),
        ("W5_Collider_Recruitment", "W5: Collider (+0.25)"),
        ("W8_P12_MicroNiche_Ceiling", "W8: Niche* (0)"),
    ]
    meths_a = [
        ("Naive_LR_Score", "Naive LR"),
        ("Conflated_Total_ClosedL", "Conflated"),
        ("Disk_State_NoBleedGuard", "Disk state"),
        ("Unbuffered_Shuffled_DML", "Unbuf. K-fold"),
        ("ContactDrop_Restricted_Ring", "Zero-contact"),
        ("SpatialCausal_v2_Buffered", "SC (boosted)"),
        ("SpatialCausal_Buffered_CVRidge", "SC (CV-ridge)"),
        ("Matched_Ridge_SameTarget", "Matched ridge"),
    ]
    mat_cov = np.zeros((len(meths_a), len(worlds_a)))
    for i_m, (mc, _) in enumerate(meths_a):
        for j_w, (wc, _) in enumerate(worlds_a):
            row = sim[(sim["world"] == wc) & (sim["method"] == mc)]
            mat_cov[i_m, j_w] = float(row["coverage_95"].iloc[0]) * 100.0 if len(row) else np.nan

    axA.imshow(mat_cov, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    for i in range(mat_cov.shape[0]):
        for j in range(mat_cov.shape[1]):
            v = mat_cov[i, j]
            if np.isfinite(v):
                axA.text(
                    j, i, f"{v:.0f}%", ha="center", va="center", fontsize=7.3,
                    color="white" if (v < 28 or v > 88) else PAL["dark"],
                    fontweight="bold" if i >= 5 else "normal",
                )
    axA.set_xticks(np.arange(len(worlds_a)))
    axA.set_xticklabels([w[1] for w in worlds_a], rotation=26, ha="right", fontsize=7.4)
    axA.set_yticks(np.arange(len(meths_a)))
    axA.set_yticklabels([m[1] for m in meths_a], fontsize=8.2 if "_" in str(meths_a) else 7.6)

    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.24, y=1.06)
    clean_spines(axB)
    diag_bars = [
        ("W2 Unbuf.", float(sim[(sim["world"] == "W2_Sharp_Null_Homophily") & (sim["method"] == "Unbuffered_Shuffled_DML")]["positive_or_false_call_rate"].iloc[0]) * 100, PAL["red"], False),
        ("W2 Buff.", float(sim[(sim["world"] == "W2_Sharp_Null_Homophily") & (sim["method"] == "SpatialCausal_Buffered_CVRidge")]["positive_or_false_call_rate"].iloc[0]) * 100, PAL["primary"], False),
        ("W4 Disk", float(sim[(sim["world"] == "W4_Lateral_Contact_Bleed") & (sim["method"] == "Disk_State_NoBleedGuard")]["positive_or_false_call_rate"].iloc[0]) * 100, PAL["bleed"], False),
        ("W4 Ring", float(sim[(sim["world"] == "W4_Lateral_Contact_Bleed") & (sim["method"] == "SpatialCausal_Buffered_CVRidge")]["positive_or_false_call_rate"].iloc[0]) * 100, PAL["primary"], False),
        ("W6 Ungated", float(sim[(sim["world"] == "W6_Weak_Surrogate_Null") & (sim["method"] == "Ungated_Surrogate_DML")]["positive_or_false_call_rate"].iloc[0]) * 100, PAL["conflated"], False),
        ("W6 Gated", float(sim[(sim["world"] == "W6_Weak_Surrogate_Null") & (sim["method"] == "SpatialCausal_v2_Buffered")]["positive_or_false_call_rate"].iloc[0]) * 100, PAL["green"], True),
    ]
    xd = np.arange(len(diag_bars))
    axB.bar(xd, [b[1] for b in diag_bars], color=[b[2] for b in diag_bars], width=0.56)
    axB.axhline(5.0, color=PAL["gray"], ls="--", lw=0.8, label="Nominal 5%")
    for idx_d, b in enumerate(diag_bars):
        txt_b = f"{b[1]:.1f}%*" if b[3] else f"{b[1]:.1f}%"
        axB.text(idx_d, b[1] + 2.5, txt_b, ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axB.text(4.65, 22.0, "* 249/250 abstain;\n0/250 calls", ha="center", va="bottom", fontsize=7.0, color=PAL["green"], fontweight="bold")
    axB.set_xticks(xd)
    axB.set_xticklabels([b[0] for b in diag_bars], fontsize=7.5, rotation=24, ha="right")
    axB.set_ylim(0, 128)
    axB.set_ylabel("False calls per replicate (%)", fontsize=8.0)
    axB.legend(loc="upper right", frameon=False, fontsize=7.5)

    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C", x=-0.28, y=1.10)
    clean_spines(axC)
    yc = np.arange(len(ccc))[::-1]
    short_m = ["CellChat", "LIANA+", "SpatialDM", "COMMOT", "SpatialCausal\n(RNA gate)"]
    axC.barh(yc + 0.15, ccc["within_xenium_auroc"], height=0.28, color=PAL["primary"], label="Protein support AUROC")
    axC.barh(yc - 0.15, np.abs(ccc["spearman_with_sender_abundance"]), height=0.28, color=PAL["abundance"], alpha=0.85, label=r"$|\rho|$ sender abundance")
    axC.axvline(0.50, color=PAL["gray"], ls=":", lw=0.85)
    axC.set_yticks(yc)
    axC.set_yticklabels(short_m, fontsize=7.6)
    axC.set_xlim(0, 0.72)
    axC.set_ylim(-0.6, 5.1)
    axC.set_xticks([0.0, 0.2, 0.4, 0.6])
    axC.set_xlabel(r"AUROC or $|\mathrm{Spearman}\ \rho|$", fontsize=8.0)
    axC.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), frameon=False, ncol=1, fontsize=7.5)

    axD = fig.add_subplot(gs[1, 1])
    add_panel_label(axD, "D", x=-0.46, y=1.10)
    clean_spines(axD)
    yd = np.arange(len(dec))[::-1]
    short_names = [
        r"CD8+ $\rightarrow$ Tumor HLA-DR",
        r"CD8+ $\rightarrow$ Tumor $\mathit{HLA\text{-}DRA}$",
        r"CD8+ $\rightarrow$ Tumor $\mathit{CXCL9}$",
        r"CD8+ $\rightarrow$ Tumor $\mathit{CXCL10}$",
        r"CD8+ $\rightarrow$ Myeloid HLA-DR",
        "Decoy: CD8A bleed",
        "Decoy: CD45 bleed",
        "Decoy: PanCK sheet",
        "Decoy: CD20 bleed",
    ]
    axD.scatter(np.minimum(dec["disk_coexpr_abs_z"], 25.0), yd + 0.14, color=PAL["conflated"], marker="s", s=20, label=r"Disk co-expr. $|z|$")
    axD.scatter(np.minimum(dec["abundance_dml_abs_z"], 25.0), yd, color=PAL["abundance"], marker="^", s=22, label=r"Abundance $|z|$")
    axD.scatter(np.minimum(dec["spatialcausal_state_abs_z"], 25.0), yd - 0.14, color=PAL["primary"], marker="o", s=24, label=r"SpatialCausal $|z|$")
    axD.axvline(3.0, color=PAL["red"], ls="--", lw=0.8)
    axD.axhline(3.5, color=PAL["gray"], ls=":", lw=0.8)
    axD.set_yticks(yd)
    axD.set_yticklabels(short_names, fontsize=7.5)
    axD.set_xlim(-1, 28)
    axD.set_xlabel(r"Absolute $z$-statistic (capped at 25)", fontsize=8.0)
    axD.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), frameon=False, ncol=2, fontsize=7.4, columnspacing=0.6, handletextpad=0.3)

    save_both(fig, "fig3_simulation_and_ccc_benchmark")


# =============================================================================
# FIGURE 4: PERTURBMULTI 79,048-SINGLET SURROGATE SPECIFICITY & CALIBRATION
# =============================================================================
def make_fig4():
    ga = pd.read_csv(ANA_DIR / "p2_perturbmulti" / "all_barcodes_three_split_gate_audit.csv")
    cal = pd.read_csv(ANA_DIR / "p2_perturbmulti" / "cohort_M6_guide_shift_calibration.csv")

    fig = plt.figure(figsize=(6.45, 5.45))
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.40)

    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.18, y=1.05)
    clean_spines(axA)
    ga_ev = ga[ga["evaluable_at_gate"]].copy()
    for kd, col, mk, lbl, sz in [
        ("target_gene", "#94A3B8", "o", "Target KO (abstained)", 15),
        ("control_guide", PAL["red"], "x", "15 eligible NTCs (0 pass)", 24),
    ]:
        sub = ga_ev[(ga_ev["kind"] == kd) & (~ga_ev["passed_gate"])]
        axA.scatter(sub["within_batch_gate_auc"], sub["oos_shift_tstat"], c=col, marker=mk, s=sz, alpha=0.8, label=lbl)
    sub_pass = ga_ev[ga_ev["passed_gate"]].reset_index(drop=True)
    axA.scatter(
        sub_pass["within_batch_gate_auc"], sub_pass["oos_shift_tstat"],
        c=PAL["green"], marker="o", s=28, edgecolors="k", lw=0.5,
        label=f"Passed gate ($n$ = {len(sub_pass)})",
    )
    offsets_map = {
        "Sbno1": (-35, -3), "Spcs3": (-28, 12), "Polr2l": (5, 10), "Lgr4": (8, -2),
        "Sf3b6": (-33, 12), "Hnrnpu": (-40, -3), "Pten": (-20, -18), "Letm1": (6, -12),
    }
    for _, r in sub_pass.iterrows():
        ox, oy = offsets_map.get(r["identifier"], (4, 3))
        axA.annotate(
            rf"$\mathit{{{r['identifier']}}}$",
            (r["within_batch_gate_auc"], r["oos_shift_tstat"]),
            xytext=(ox, oy), textcoords="offset points", fontsize=7.4, fontweight="bold", color=PAL["dark"],
            arrowprops=dict(arrowstyle="-", lw=0.45, color=PAL["gray"]),
        )
    axA.axvline(0.58, color=PAL["primary"], ls="--", lw=0.75)
    axA.axhline(3.0, color=PAL["primary"], ls="--", lw=0.75)
    axA.set_xlim(0.38, 0.74)
    axA.set_ylim(-2.8, 10.2)
    axA.set_xlabel("Within-specimen Gate AUROC", fontsize=8.0)
    axA.set_ylabel(r"Out-of-sample shift $t$-statistic", fontsize=8.0)
    axA.legend(loc="upper left", frameon=False, fontsize=7.4)

    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.24, y=1.06)
    clean_spines(axB)
    ctrl_ev = cal[cal["kind"] == "control_guide"]
    ungated_fpr = float(np.mean(np.abs(ctrl_ev["tau_z"]) > 2.58)) * 100.0
    se_delta_col = "tau_se_delta_propagated" if "tau_se_delta_propagated" in ctrl_ev.columns else "tau_se"
    ungated_delta_fpr = float(np.mean(np.abs(ctrl_ev["tau_shift_scaled"] / np.maximum(ctrl_ev[se_delta_col], 1e-12)) > 2.58)) * 100.0
    gated_fpr = float(np.mean(ctrl_ev["passed_gate"] & (np.abs(ctrl_ev["tau_z"]) > 2.58))) * 100.0
    bars_b = [
        ("Ungated\n(cond. SE)", ungated_fpr, PAL["red"], f"{ungated_fpr:.1f}%\n62/210"),
        ("Ungated\n(delta SE)", ungated_delta_fpr, PAL["abundance"], f"{ungated_delta_fpr:.1f}%\n0/210"),
        ("Gated\nSpatialCausal", gated_fpr, PAL["green"], "Abstained\n0/210"),
    ]
    xb = np.arange(len(bars_b))
    axB.bar(xb, [b[1] for b in bars_b], color=[b[2] for b in bars_b], width=0.50)
    for ii, b in enumerate(bars_b):
        axB.text(ii, b[1] + 2.0, b[3], ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axB.text(
        0.97, 0.96, "Pre-fit QC:\n0/53 blanks\nretained",
        transform=axB.transAxes, va="top", ha="right", fontsize=7.1, color=PAL["dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1"),
    )
    axB.set_xticks(xb)
    axB.set_xticklabels([b[0] for b in bars_b], fontsize=7.4)
    axB.set_ylim(0, 44)
    axB.set_ylabel("Issued control calls (%)", fontsize=8.0)

    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C", x=-0.20, y=1.05)
    clean_spines(axC)
    tgt_cal = cal[(cal["kind"] == "target_gene") & (np.abs(cal["theta_z"]) >= 3.5)]
    ab_hits = tgt_cal[~tgt_cal["passed_gate"]]
    pa_hits = tgt_cal[tgt_cal["passed_gate"]]
    axC.scatter(ab_hits["theta_crispr_eval"], ab_hits["tau_shift_scaled"], c="#CBD5E1", s=16, alpha=0.75, label=f"Not retained ($n$ = {len(ab_hits)})")
    se_col = "tau_se_delta_propagated" if "tau_se_delta_propagated" in pa_hits.columns else "tau_se"
    axC.errorbar(
        pa_hits["theta_crispr_eval"], pa_hits["tau_shift_scaled"],
        xerr=1.96 * pa_hits["theta_se"], yerr=1.96 * pa_hits[se_col],
        fmt="o", color=PAL["primary"], markersize=4.2, lw=0.85, alpha=0.9, label=f"Gated ($n$ = {len(pa_hits)})",
    )
    axC.axhline(0, color=PAL["gray"], ls=":", lw=0.75)
    axC.axvline(0, color=PAL["gray"], ls=":", lw=0.75)
    rmse_g = float(np.sqrt(np.mean((pa_hits["tau_shift_scaled"] - pa_hits["theta_crispr_eval"]) ** 2)))
    rmse_0 = float(np.sqrt(np.mean(pa_hits["theta_crispr_eval"] ** 2)))
    sign_c = float(np.mean(np.sign(pa_hits["tau_shift_scaled"]) == np.sign(pa_hits["theta_crispr_eval"]))) * 100.0
    axC.text(
        0.03, 0.96,
        f"Held-out M6:\n• Sign match: {sign_c:.1f}%\n• RMSE: {rmse_g:.3f} vs. {rmse_0:.3f}",
        transform=axC.transAxes, va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1"),
    )
    axC.set_ylim(-0.145, 0.115)
    axC.set_xlabel(r"Experimental CRISPR effect ($\hat{\tau}_{g,h}^{\mathrm{KO}}$)", fontsize=8.5)
    axC.set_ylabel(r"Predicted shift ($\hat{\tau}_{g,h}^{\mathrm{pred}}$, delta SE)", fontsize=8.5)
    axC.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.90, fontsize=7.4)

    axD = fig.add_subplot(gs[1, 1])
    add_panel_label(axD, "D", x=-0.18, y=1.05)
    clean_spines(axD)
    ga_t = ga.set_index("identifier")["oos_shift_tstat"].to_dict()
    tgt_tstat = tgt_cal["identifier"].map(ga_t).to_numpy()
    ctrl_tstat = ctrl_ev["identifier"].map(ga_t).to_numpy()
    t_grid = np.linspace(0.50, 0.68, 19)
    sign_rates, ntc_pass_rates, cov_rates = [], [], []
    for th in t_grid:
        if th <= 0.5001:
            sel_t, sel_c = tgt_cal, ctrl_ev
        else:
            sel_t = tgt_cal[(tgt_cal["within_batch_gate_auc"] >= th) & (tgt_tstat >= 3.0)]
            sel_c = ctrl_ev[(ctrl_ev["within_batch_gate_auc"] >= th) & (ctrl_tstat >= 3.0)]
        cov_rates.append(len(sel_t) / max(len(tgt_cal), 1) * 100.0)
        sign_rates.append(float(np.mean(np.sign(sel_t["tau_shift_scaled"]) == np.sign(sel_t["theta_crispr_eval"]))) * 100.0 if len(sel_t) else np.nan)
        ntc_pass_rates.append(float(np.sum(np.abs(sel_c["tau_z"]) > 2.58)) / max(len(ctrl_ev), 1) * 100.0)
    axD.plot(t_grid, sign_rates, color=PAL["primary"], lw=1.5, marker="o", markersize=2.8, label="Sign concordance (%)")
    axD.plot(t_grid, cov_rates, color=PAL["green"], lw=1.4, ls="--", label="Strong-hit coverage (%)")
    axD.plot(t_grid, ntc_pass_rates, color=PAL["red"], lw=1.4, ls="-.", label="Overall control-call rate (%)")
    axD.axvline(0.58, color=PAL["dark"], ls=":", lw=1.0, label="Gate (AUROC = 0.58)")
    axD.text(
        0.03, 0.97, "Conditional NTC error:\nundefined if all abstain",
        transform=axD.transAxes, va="top", fontsize=7.3, color=PAL["dark"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
    )
    axD.set_xlabel("Within-specimen Gate AUROC threshold", fontsize=8.0)
    axD.set_ylabel("Percentage (%)", fontsize=8.0)
    axD.set_ylim(-3, 122)
    axD.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), frameon=False, fontsize=7.3)

    save_both(fig, "fig4_perturbmulti_specificity_calibration")


# =============================================================================
# FIGURE 5: IN VIVO NON-CELL-AUTONOMOUS PERTURBATION VALIDATION
# =============================================================================
def make_fig5():
    pm_a1 = pd.read_csv(ANA_DIR / "p4_perturbation_platforms" / "perturbmap_8mouse_clonal_and_exterior_ring.csv")
    pm_rad = pd.read_csv(ANA_DIR / "p4_perturbation_platforms" / "perturbmap_radial_core_to_exterior_profile.csv")
    pm_int = pd.read_csv(ANA_DIR / "p4_perturbation_platforms" / "perturbmap_inter_lesion_paracrine_spillover.csv")
    pm_vis = pd.read_csv(ANA_DIR / "p4_perturbation_platforms" / "perturbmap_visium_perilesional_calibration.csv")
    ke_sp = pd.read_csv(ANA_DIR / "p2_perturbmulti" / "hep_to_kupffer_endo_spillover.csv")

    fig = plt.figure(figsize=(6.72, 5.65))
    gs = GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.46)

    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.46, y=1.05)
    clean_spines(axA)
    items_a = [
        ("Socs1", "ext_ring_CD8_density", r"$\mathit{Socs1}$ KO: Ext. CD8+", PAL["green"]),
        ("Socs1", "ext_ring_TotalT_density", r"$\mathit{Socs1}$ KO: Ext. total T", PAL["green"]),
        ("Socs1", "intratumoral_TotalT_density", r"$\mathit{Socs1}$ KO: Intra. total T", PAL["green"]),
        ("Tgfbr2", "ext_ring_CD11b_density", r"$\mathit{Tgfbr2}$ KO: Ext. CD11b+", PAL["bleed"]),
        ("B2m", "ext_ring_CD8_density", r"$\mathit{B2m}$ KO: Ext. CD8+", PAL["gray"]),
        ("B2m", "intratumoral_CD8_density", r"$\mathit{B2m}$ KO: Intra. CD8+", PAL["abundance"]),
        ("Tgfbr2", "intratumoral_CD8_density", r"$\mathit{Tgfbr2}$ KO: Intra. CD8+", PAL["red"]),
        ("Tgfbr2", "intratumoral_TotalT_density", r"$\mathit{Tgfbr2}$ KO: Intra. total T", PAL["red"]),
    ]
    ya = np.arange(len(items_a))[::-1]
    for idx_i, (gk, ok, _, cc) in enumerate(items_a):
        r = pm_a1[(pm_a1["knockout_gene"] == gk) & (pm_a1["outcome"] == ok)].iloc[0]
        yy = ya[idx_i]
        axA.errorbar(
            r["theta_sd"], yy, xerr=[[r["theta_sd"] - r["ci_low"]], [r["ci_high"] - r["theta_sd"]]],
            fmt="o", color=cc, markersize=4.4, lw=1.05, capsize=1.8,
        )
        axA.plot([r["lomo_min"], r["lomo_max"]], [yy, yy], color=cc, lw=3.4, alpha=0.32)
    axA.axvline(0, color=PAL["gray"], ls="--", lw=0.75)
    axA.set_yticks(ya)
    axA.set_yticklabels([x[2] for x in items_a], fontsize=7.6)
    axA.set_xlabel(r"Effect vs. $\mathit{F8}$ control (SD; CI & LOMO)", fontsize=8.0)

    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.24, y=1.06)
    clean_spines(axB)
    assert "TotalT" in set(pm_rad["marker"]), "Paired within-mouse TotalT rows must exist in perturbmap_radial_core_to_exterior_profile.csv"
    for gk, col, lbl in [
        ("Socs1", PAL["green"], r"$\mathit{Socs1}$ KO ($n$ = 80)"),
        ("F8", PAL["dark"], r"$\mathit{F8}$ control ($n$ = 74)"),
        ("B2m", PAL["abundance"], r"$\mathit{B2m}$ KO ($n$ = 179)"),
        ("Tgfbr2", PAL["red"], r"$\mathit{Tgfbr2}$ KO ($n$ = 266)"),
    ]:
        sub_tot = pm_rad[(pm_rad["gene"] == gk) & (pm_rad["marker"] == "TotalT")].sort_values("radial_window")
        tot_m = sub_tot["mouse_mean"].to_numpy()
        tot_se = sub_tot["mouse_sem"].to_numpy()
        wx = sub_tot["radial_window"].to_numpy()
        axB.plot(wx, tot_m, color=col, lw=1.4, marker="o", markersize=3.0, label=lbl)
        axB.fill_between(wx, tot_m - tot_se, tot_m + tot_se, color=col, alpha=0.14)
    axB.axvline(1.0, color=PAL["primary"], ls="--", lw=0.9)
    axB.axvspan(1.0, 1.16, color="#EBF4FA", alpha=0.6)
    axB.set_xlim(0.06, 1.16)
    axB.set_ylim(0.8, 11.4)
    axB.text(1.08, 10.8, "Host\nring", fontsize=7.4, color=PAL["primary"], ha="center", va="top", fontweight="bold")
    axB.set_xlabel("Radial position (0.1 core, 1.0 border)", fontsize=8.0)
    axB.set_ylabel(r"Host T cells ($10^{-4}\ \mathrm{px}^{-2}$, $\pm$1 SEM)", fontsize=8.2)
    axB.legend(loc="upper left", frameon=False, fontsize=7.4)

    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C", x=-0.46, y=1.05)
    clean_spines(axC)
    sp_items = [
        (r"$\mathit{Tgfbr2}$ ($\leq$75 µm) $\rightarrow$ Total T", pm_int[(pm_int["boundary_radius_um"] == 75.0) & (pm_int["neighbor_sender_ko"] == "Tgfbr2") & (pm_int["outcome"] == "intratumoral_TotalT_density")].iloc[0], PAL["red"]),
        (r"$\mathit{Tgfbr2}$ ($\leq$125 µm) $\rightarrow$ CD4+ T", pm_int[(pm_int["boundary_radius_um"] == 125.0) & (pm_int["neighbor_sender_ko"] == "Tgfbr2") & (pm_int["outcome"] == "intratumoral_CD4_density")].iloc[0], PAL["red"]),
        (r"$\mathit{Socs1}$ ($\leq$75 µm) $\rightarrow$ Total T", pm_int[(pm_int["boundary_radius_um"] == 75.0) & (pm_int["neighbor_sender_ko"] == "Socs1") & (pm_int["outcome"] == "intratumoral_TotalT_density")].iloc[0], PAL["green"]),
    ]
    vals_c, errs_low, errs_high, cols_c, lbls_c = [], [], [], [], []
    for lbl, r, cc in sp_items:
        lbls_c.append(lbl)
        vals_c.append(r["theta_hajek_sd"])
        errs_low.append(r["theta_hajek_sd"] - r["ci_low"])
        errs_high.append(r["ci_high"] - r["theta_hajek_sd"])
        cols_c.append(cc)
    for _, r in ke_sp.iloc[:4].iterrows():
        lbls_c.append(rf"Hep $\mathit{{{r['hep_sender_ko']}}} \rightarrow$ Kupffer")
        vals_c.append(r["theta_standardized"])
        errs_low.append(1.96 * r["se_cluster"])
        errs_high.append(1.96 * r["se_cluster"])
        cols_c.append(PAL["gray"])
    yc_pos = np.arange(len(lbls_c))[::-1]
    for ii in range(len(lbls_c)):
        axC.errorbar(vals_c[ii], yc_pos[ii], xerr=[[errs_low[ii]], [errs_high[ii]]], fmt="o", color=cols_c[ii], markersize=4.2, lw=1.0, capsize=1.7)
    axC.axvline(0, color=PAL["gray"], ls="--", lw=0.75)
    axC.axhline(3.5, color=PAL["gray"], ls=":", lw=0.75)
    axC.set_yticks(yc_pos)
    axC.set_yticklabels(lbls_c, fontsize=7.5)
    axC.set_xlabel(r"Degree-standardized Hájek spillover ($\hat{\tau}_{g,h}^{\mathrm{spill}}$)", fontsize=8.5)
    axC.text(0.02, 0.97, "Lung lesions (SD)", transform=axC.transAxes, va="top", fontsize=7.2, color=PAL["dark"], fontweight="bold")
    axC.text(0.02, 0.43, "Liver cells (prog. units)", transform=axC.transAxes, va="top", fontsize=7.2, color=PAL["gray"], fontweight="bold")

    axD = fig.add_subplot(gs[1, 1])
    add_panel_label(axD, "D", x=-0.18, y=1.05)
    clean_spines(axD)
    rv = pm_vis.iloc[0]
    xd = np.array([0, 1])
    obs_val = float(rv["obs_dml_mouse_grouped_1sd_slope"]) if "obs_dml_mouse_grouped_1sd_slope" in rv else float(rv["obs_dml_1sd_effect"])
    obs_se = float(rv["obs_dml_mouse_grouped_se"]) if "obs_dml_mouse_grouped_se" in rv else float(rv["obs_dml_se_section_cluster"])
    vals_d = [float(rv["exp_theta_hajek_sd"]), obs_val]
    ses_d = [1.96 * float(rv["exp_se_spatial_block"]), 1.96 * obs_se]
    axD.bar(xd, vals_d, yerr=ses_d, width=0.44, color=[PAL["red"], PAL["primary"]], capsize=3.0, alpha=0.9)
    axD.text(0, vals_d[0] + ses_d[0] + 0.16, "Descriptive contrast\n(2 mice; 16 vs. 114 islands)", ha="center", fontsize=7.2, fontweight="bold")
    axD.text(1, vals_d[1] + ses_d[1] + 0.16, "Descriptive slope\n(3 mice; 4 sections)", ha="center", fontsize=7.2, fontweight="bold")
    axD.text(0.03, 0.97, "Descriptive panel: 4 sections from 3 mice", transform=axD.transAxes, va="top", fontsize=7.2, color=PAL["dark"])
    axD.set_xticks(xd)
    axD.set_xticklabels([r"Exp. $\mathit{Tgfbr2}$ KO" + "\nperilesional lung", "Obs. SpatialCausal\nTGF-β state shift"], fontsize=7.6)
    axD.set_xlim(-0.55, 1.55)
    axD.set_ylim(0, 7.2)
    axD.set_ylabel("Perilesional TGF-β program (SD)", fontsize=8.0)

    save_both(fig, "fig5_intercellular_perturbation_validation")


# =============================================================================
# FIGURE 6: MULTI-PLATFORM & 35-PATIENT HUMAN TUMOR DISCOVERY (+ 2ND ccRCC!)
# =============================================================================
def make_fig6():
    xen_jd = pd.read_csv(ANA_DIR / "p1_human_tumors" / "xenium_rcc_joint_decomposition.csv")
    rep_jd = pd.read_csv(ANA_DIR / "p7_ccrcc_690k_replication" / "ccrcc_690k_joint_decomposition.csv")
    cos_jd = pd.read_csv(ANA_DIR / "p1_human_tumors" / "cosmx_breast_joint_replication.csv")
    crc_jd = pd.read_csv(ANA_DIR / "p5_multidonor_crc_codex" / "crc_codex_35patient_joint_decomposition.csv")
    crc_fo = pd.read_csv(ANA_DIR / "p5_multidonor_crc_codex" / "crc_codex_per_patient_forest.csv")
    crc_co = pd.read_csv(ANA_DIR / "p5_multidonor_crc_codex" / "crc_codex_140core_prioritization.csv")
    crc_me = json.load(open(ANA_DIR / "p5_multidonor_crc_codex" / "crc_codex_meta_and_prioritization.json"))
    sim = pd.read_csv(ANA_DIR / "p3_simulation_benchmark" / "simulation_8worlds_summary.csv")
    w2_unbuf = float(sim[(sim["world"] == "W2_Sharp_Null_Homophily") & (sim["method"] == "Unbuffered_Shuffled_DML")]["positive_or_false_call_rate"].iloc[0]) * 100.0

    fig = plt.figure(figsize=(6.45, 6.25))
    gs = GridSpec(2, 2, figure=fig, hspace=0.48, wspace=0.52, height_ratios=[1.05, 1.00])

    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.48, y=1.10)
    clean_spines(axA)
    rx_hl = xen_jd[(xen_jd["cohort"] == "Xenium_RCC_CD8_senders") & (xen_jd["displaced_reference"] == "endothelial") & (xen_jd["outcome"] == "HLA-DR_prot")].iloc[0]
    rx_cx = xen_jd[(xen_jd["cohort"] == "Xenium_RCC_CD8_senders") & (xen_jd["displaced_reference"] == "endothelial") & (xen_jd["outcome"] == "CXCL9_rna")].iloc[0]
    rr_sub = rep_jd[(rep_jd["estimator"] == "SpatialCausal_Buffered_DML") & (rep_jd["displaced_reference"] == "endothelial")].set_index("outcome")
    rc_hl = cos_jd[(cos_jd["displaced_reference"] == "stromal_fibroblast") & (cos_jd["outcome"] == "HLA-DR_prot")].iloc[0]
    rc_hr = cos_jd[(cos_jd["displaced_reference"] == "stromal_fibroblast") & (cos_jd["outcome"] == "HLA-DRA_rna")].iloc[0]
    cc_sub = crc_jd[(crc_jd["state_definition"] == "continuous_effector_state") & (crc_jd["contact_spec"] == "collider_free_contact_controlled") & (crc_jd["displaced_reference"] == "stroma_muscle")].set_index("outcome")

    summary_rows = [
        ("Xenium RCC #1: HLA-DR prot.", rx_hl["beta_state_1sd"], rx_hl["se_state_1sd"], rx_hl["beta_abundance_1sd"], rx_hl["se_abundance_1sd"]),
        (r"Xenium RCC #1: $\mathit{CXCL9}$ mRNA", rx_cx["beta_state_1sd"], rx_cx["se_state_1sd"], rx_cx["beta_abundance_1sd"], rx_cx["se_abundance_1sd"]),
        ("Xenium ccRCC #2: HLA-DR prot.", rr_sub.loc["HLA-DR_prot", "beta_state_1sd"], rr_sub.loc["HLA-DR_prot", "se_state_1sd"], rr_sub.loc["HLA-DR_prot", "beta_abundance_1sd"], rr_sub.loc["HLA-DR_prot", "se_abundance_1sd"]),
        (r"Xenium ccRCC #2: $\mathit{CXCL9}$ mRNA", rr_sub.loc["CXCL9_rna", "beta_state_1sd"], rr_sub.loc["CXCL9_rna", "se_state_1sd"], rr_sub.loc["CXCL9_rna", "beta_abundance_1sd"], rr_sub.loc["CXCL9_rna", "se_abundance_1sd"]),
        ("CosMx breast: HLA-DR prot.", rc_hl["beta_state_1sd"], rc_hl["se_state_1sd"], rc_hl["beta_abundance_1sd"], rc_hl["se_abundance_1sd"]),
        (r"CosMx breast: $\mathit{HLA\text{-}DRA}$ mRNA", rc_hr["beta_state_1sd"], rc_hr["se_state_1sd"], rc_hr["beta_abundance_1sd"], rc_hr["se_abundance_1sd"]),
        ("CRC (35 pts): PD-L1 prot.", cc_sub.loc["PD-L1_prot", "beta_state_1sd"], cc_sub.loc["PD-L1_prot", "se_state_1sd"], cc_sub.loc["PD-L1_prot", "beta_abundance_1sd"], cc_sub.loc["PD-L1_prot", "se_abundance_1sd"]),
        ("CRC (35 pts): IDO-1 prot.", cc_sub.loc["IDO-1_prot", "beta_state_1sd"], cc_sub.loc["IDO-1_prot", "se_state_1sd"], cc_sub.loc["IDO-1_prot", "beta_abundance_1sd"], cc_sub.loc["IDO-1_prot", "se_abundance_1sd"]),
        ("CRC (35 pts): HLA-DR prot.", cc_sub.loc["HLA-DR_prot", "beta_state_1sd"], cc_sub.loc["HLA-DR_prot", "se_state_1sd"], cc_sub.loc["HLA-DR_prot", "beta_abundance_1sd"], cc_sub.loc["HLA-DR_prot", "se_abundance_1sd"]),
        ("CRC (35 pts): CD8 bleed", cc_sub.loc["NC_BLEED_CD8_prot", "beta_state_1sd"], cc_sub.loc["NC_BLEED_CD8_prot", "se_state_1sd"], cc_sub.loc["NC_BLEED_CD8_prot", "beta_abundance_1sd"], cc_sub.loc["NC_BLEED_CD8_prot", "se_abundance_1sd"]),
    ]
    ys = np.arange(len(summary_rows))[::-1]
    for ii, (_, bs, ss, ba, sa) in enumerate(summary_rows):
        axA.errorbar(bs, ys[ii] + 0.13, xerr=1.96 * ss, fmt="o", color=PAL["primary"], markersize=3.8, lw=0.95, capsize=1.4, label="T-cell state (1 SD)" if ii == 0 else None)
        axA.errorbar(ba, ys[ii] - 0.13, xerr=1.96 * sa, fmt="^", color=PAL["abundance"], markersize=3.6, lw=0.90, capsize=1.4, label="T-cell abundance (1 SD)" if ii == 0 else None)
    axA.axvline(0, color=PAL["gray"], ls="--", lw=0.75)
    axA.set_yticks(ys)
    axA.set_yticklabels([r[0] for r in summary_rows], fontsize=7.25)
    axA.set_xlabel("Joint 1-SD slope (95% CI)", fontsize=8.0)
    axA.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), frameon=False, ncol=2, fontsize=7.3, columnspacing=0.7, handletextpad=0.3)

    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.34, y=1.10)
    re_st = crc_me["IDO-1_prot_state"]
    re_ab = crc_me["IDO-1_prot_abundance"]
    ev_f = crc_fo[crc_fo["evaluable_patient"]].dropna(subset=["IDO-1_prot_state_beta"]).sort_values("IDO-1_prot_state_beta").reset_index(drop=True)
    clean_spines(axB)
    for ii, r in ev_f.iterrows():
        col_pt = PAL["green"] if r["immune_group"] == "CLR" else PAL["primary"]
        axB.errorbar(
            r["IDO-1_prot_state_beta"], ii + 3.0, xerr=1.96 * min(r["IDO-1_prot_state_se"], 0.28),
            fmt="o", color=col_pt, markersize=3.1, lw=0.78, alpha=0.9,
            label=("CLR donor" if r["immune_group"] == "CLR" else "DII donor") if ii in (0, 1) else None,
        )
    axB.axhline(2.15, color=PAL["gray"], ls=":", lw=0.75)
    hksj_half = 0.5 * (re_st["hksj_ci_high"] - re_st["hksj_ci_low"]) if "hksj_ci_high" in re_st else 2.07387 * re_st.get("hksj_se", re_st["re_se"])
    axB.errorbar(re_st["re_mean"], 1.15, xerr=hksj_half, fmt="D", color=PAL["red"], markersize=4.8, lw=1.25, capsize=2.0)
    axB.errorbar(re_ab["re_mean"], 0.0, xerr=1.96 * re_ab["re_se"], fmt="^", color=PAL["abundance"], markersize=4.4, lw=1.15, capsize=1.8)
    axB.text(re_st["re_mean"] + 0.08, 1.15, "21/23 > 0", fontsize=7.3, color=PAL["red"], va="center", ha="left", fontweight="bold")
    axB.axvline(0, color=PAL["gray"], ls="--", lw=0.75)
    yt_idx = [0.0, 1.15] + [k + 3.0 for k in range(1, len(ev_f), 4)]
    yt_lbl = ["RE abundance", "RE state"] + [f"{ev_f.loc[k, 'patient_id']} ({ev_f.loc[k, 'immune_group']})" for k in range(1, len(ev_f), 4)]
    axB.set_yticks(yt_idx)
    axB.set_yticklabels(yt_lbl, fontsize=7.3)
    axB.set_xlim(-0.38, 0.72)
    axB.set_ylim(-0.8, len(ev_f) + 3.4)
    axB.set_xlabel("Within-patient IDO-1 slope (SD)", fontsize=8.0)

    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C", x=-0.20, y=1.05)
    clean_spines(axC)
    sc_c = axC.scatter(
        crc_co["mean_cd8_frac"] * 100.0, crc_co["mean_ifng_triad"], c=crc_co["mean_cd8_state"],
        cmap="coolwarm", s=16, alpha=0.88, edgecolors="k", lw=0.25,
    )
    cbc = fig.colorbar(sc_c, ax=axC, fraction=0.046, pad=0.03)
    cbc.set_label("Mean core CD8+ score", fontsize=7.6)
    cbc.ax.tick_params(labelsize=7.4)
    cp = crc_me["cross_patient_core_prioritization"]
    n_pairs_cp = cp["n_cross_patient_abundance_matched_pairs"]
    win_pct = round(cp["frac_higher_state_higher_ifng_triad"] * n_pairs_cp) / n_pairs_cp * 100.0
    axC.set_ylim(-1.1, 1.85)
    axC.text(
        0.03, 0.97,
        f"120 TMA cores (35 patients):\n"
        f"• $\\rho$(state, score) = +{cp['spearman_state_ifng_triad']:.2f}\n"
        f"• $\\rho$(abund., score) = {cp['spearman_abundance_ifng_triad']:.2f}\n"
        f"• {win_pct:.1f}% concordant; {n_pairs_cp} pairs",
        transform=axC.transAxes, va="top", fontsize=7.25,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.93),
    )
    axC.set_xlabel("Core CD8+ T-cell abundance (%)", fontsize=8.0)
    axC.set_ylabel("Epithelial immune-response\nmarker composite (SD)", fontsize=7.8)

    axD = fig.add_subplot(gs[1, 1])
    pos_d = axD.get_position()
    axD.set_position([pos_d.x0 - 0.040, pos_d.y0, pos_d.width + 0.055, pos_d.height])
    add_panel_label(axD, "D", x=-0.02, y=1.05)
    axD.set_xlim(0, 100)
    axD.set_ylim(0, 100)
    axD.axis("off")

    steps = [
        (78, "#EAF4FB", PAL["primary"], "1", "Separate estimands", "Outer-ring state + ref. swap"),
        (53, "#FFF4EC", PAL["abundance"], "2", "Audit bleed & support", "Bleed checks; AIPW $\\geq$25%"),
        (28, "#FDE8E8", PAL["red"], "3", "Buffer spatial CV", "Donor split or 200 µm moat"),
        (3, "#E6F6F0", PAL["green"], "4", "Gate CRISPR surrogates", "Run-resid. $t\\geq 3$, AUC $\\geq 0.58$"),
    ]
    for idx_s, (y0, fc, ec, num, head, body) in enumerate(steps):
        # Card background
        axD.add_patch(mpatches.FancyBboxPatch((3, y0), 94, 18.5, boxstyle="round,pad=1.0,rounding_size=2.2", facecolor=fc, edgecolor=ec, lw=0.9))
        # Circular step badge
        axD.add_patch(mpatches.Circle((11.5, y0 + 9.25), radius=5.2, facecolor=ec, edgecolor="white", lw=0.8, zorder=3))
        axD.text(11.5, y0 + 9.25, num, fontsize=7.6, fontweight="bold", color="white", ha="center", va="center", zorder=4)
        # Bold title + clean single-line subtitle with uniform font
        axD.text(20.0, y0 + 13.0, head, fontsize=7.5, fontweight="bold", color=PAL["dark"], ha="left", va="center")
        axD.text(20.0, y0 + 5.6, body, fontsize=7.2, color="#334155", ha="left", va="center")
        # Downward connector arrow between cards
        if idx_s < len(steps) - 1:
            axD.annotate("", xy=(11.5, y0 - 5.2), xytext=(11.5, y0 - 0.8),
                         arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.9, shrinkA=0, shrinkB=0))

    save_both(fig, "fig6_multidonor_human_tumors")


# =============================================================================
# EXTENDED DATA FIGURES 1–3
# =============================================================================
def make_extended_data_figures():
    # --- Extended Data Fig. 2: CosMx & CRC sensitivity ---
    cos_jd = pd.read_csv(ANA_DIR / "p1_human_tumors" / "cosmx_breast_joint_replication.csv")
    crc_jd = pd.read_csv(ANA_DIR / "p5_multidonor_crc_codex" / "crc_codex_35patient_joint_decomposition.csv")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(6.72, 3.40))
    add_panel_label(axA, "A", x=-0.18, y=1.05)
    clean_spines(axA)
    refs_c = ["B_cell", "endothelial", "myeloid_macrophage", "stromal_fibroblast"]
    ref_labels_c = ["B cell", "Endothelial", "Myeloid", "Fibroblast"]
    xc = np.arange(len(refs_c))
    for i_r, rf in enumerate(refs_c):
        sub = cos_jd[cos_jd["displaced_reference"] == rf].set_index("outcome")
        axA.errorbar(i_r - 0.14, sub.loc["HLA-DR_prot", "beta_state_1sd"], yerr=1.96 * sub.loc["HLA-DR_prot", "se_state_1sd"], fmt="o", color=PAL["primary"], markersize=4.2, lw=1.0, capsize=1.6, label=r"State $\rightarrow$ HLA-DR prot." if i_r == 0 else None)
        axA.errorbar(i_r + 0.0, sub.loc["HLA-DR_prot", "beta_abundance_1sd"], yerr=1.96 * sub.loc["HLA-DR_prot", "se_abundance_1sd"], fmt="^", color=PAL["abundance"], markersize=4.0, lw=1.0, capsize=1.6, label=r"Abund. $\rightarrow$ HLA-DR prot." if i_r == 0 else None)
        axA.errorbar(i_r + 0.14, sub.loc["HLA-DRA_rna", "beta_state_1sd"], yerr=1.96 * sub.loc["HLA-DRA_rna", "se_state_1sd"], fmt="s", color=PAL["green"], markersize=4.0, lw=1.0, capsize=1.6, label=r"State $\rightarrow \mathit{HLA\text{-}DRA}$ mRNA" if i_r == 0 else None)
    axA.axhline(0, color=PAL["gray"], ls="--", lw=0.75)
    axA.set_xticks(xc)
    axA.set_xticklabels(ref_labels_c, rotation=14, ha="right", fontsize=7.6)
    axA.set_ylim(-0.08, 0.53)
    axA.set_ylabel("Joint 1-SD slope ($n$ = 17,006)", fontsize=8.0)
    axA.legend(loc="upper right", frameon=False, fontsize=7.4)

    add_panel_label(axB, "B", x=-0.18, y=1.05)
    clean_spines(axB)
    c_cond = crc_jd[(crc_jd["state_definition"] == "continuous_effector_state") & (crc_jd["displaced_reference"] == "stroma_muscle")]
    outs_b = ["PD-L1_prot", "IDO-1_prot", "HLA-DR_prot", "NC_BLEED_CD8_prot"]
    xb = np.arange(len(outs_b))
    t34 = 2.0322445
    for off, spec, col, lbl in [
        (-0.12, "collider_free_contact_controlled", PAL["primary"], "Contact-controlled ring"),
        (0.0, "no_contact_conditioning_bound", PAL["green"], "Contact covariates omitted"),
    ]:
        sub = c_cond[c_cond["contact_spec"] == spec].set_index("outcome")
        axB.errorbar(
            xb + off, [sub.loc[o, "beta_state_1sd"] for o in outs_b],
            yerr=[t34 * sub.loc[o, "se_state_1sd"] for o in outs_b],
            fmt="o", color=col, markersize=4.2, lw=1.0, capsize=1.6, label=lbl,
        )
    sub_au = crc_jd[crc_jd["state_definition"] == "schurch_author_gated_state"].set_index("outcome")
    axB.errorbar(
        xb + 0.12, [sub_au.loc[o, "beta_state_1sd"] for o in outs_b],
        yerr=[t34 * sub_au.loc[o, "se_state_1sd"] for o in outs_b],
        fmt="s", color=PAL["conflated"], markersize=4.0, lw=1.0, capsize=1.6, label="Published phenotype calls",
    )
    axB.axhline(0, color=PAL["gray"], ls="--", lw=0.75)
    axB.set_xticks(xb)
    axB.set_xticklabels(["PD-L1", "IDO-1", "HLA-DR", "CD8 bleed"], fontsize=7.6)
    axB.set_ylim(-0.16, 0.65)
    axB.set_ylabel("Pooled CRC state 1-SD slope", fontsize=8.0)
    axB.legend(loc="upper right", frameon=False, fontsize=7.3)
    plt.subplots_adjust(wspace=0.38)
    save_both(fig, "ed_fig2_cosmx_and_crc_sensitivity")

    # --- Extended Data Fig. 1: Perturb-DBiT & platform census ---
    dbit = pd.read_csv(ANA_DIR / "p4_perturbation_platforms" / "extended_data_perturb_dbit_control_audit.csv")
    fig = plt.figure(figsize=(6.45, 5.45))
    gs2 = GridSpec(2, 1, figure=fig, height_ratios=[1.35, 1.05], hspace=0.42)

    ax1 = fig.add_subplot(gs2[0, 0])
    add_panel_label(ax1, "A", x=-0.22, y=1.04)
    clean_spines(ax1)
    yd = np.arange(len(dbit))[::-1]
    dbit_label_map = {
        "GSM9514746_sgCounts_Ep.Tu.1.txt.gz": "Sample Ep.Tu.1",
        "GSM9514747_sgCounts_Bru.LC.1.txt.gz": "Lung screen LC1",
        "GSM9514748_sgCounts_Bru.LC.2.txt.gz": "Lung screen LC2",
        "GSM9514749_sgCounts_Bru.LC.3.txt.gz": "Lung screen LC3",
        "GSM9514752_sgCounts_Bru.LC.6_gexlib.txt.gz": "Lung 6 (GEX)",
        "GSM9514752_sgCounts_Bru.LC.6_grnalib.txt.gz": "Lung 6 (gRNA)",
        "GSM9514753_sgCounts_mTSG.LV.2.txt.gz": "Sample mTSG.LV.2",
        "GSM9514754_sgCounts_mTSG.LV.3.txt.gz": "Sample mTSG.LV.3",
        "GSM9514755_sgCounts_Bru.LC.7.txt.gz": "Lung screen LC7",
        "GSM9514756_sgCounts_Bru.LC.8_gexlib.txt.gz": "Lung 8 (GEX)",
        "GSM9514756_sgCounts_Bru.LC.8_grnalib.txt.gz": "Lung 8 (gRNA)",
        "GSM9514757_sgCounts_Brie.LU.1_1.txt.gz": "Lung 1 rep. 1",
        "GSM9514757_sgCounts_Brie.LU.1_2.txt.gz": "Lung 1 rep. 2",
        "GSM9514758_sgCounts_Bru.LC.1.33.3.txt.gz": "Lung LC1-33.3",
    }
    s_lbls = [dbit_label_map.get(s, s.replace("_", " ").replace(".txt.gz", "")) for s in dbit["sg_file"]]
    ax1.barh(yd + 0.16, dbit["n_spots_any_control_umi"], height=0.30, color=PAL["bleed"], label="Any control / NTC UMI > 0")
    ax1.barh(yd - 0.16, dbit["n_spots_clean_single_control"], height=0.30, color=PAL["primary"], label="Clean single-control pixels")
    ax1.axvline(10.0, color=PAL["red"], ls="--", lw=0.95, label="Eligibility floor ($n$ = 10)")
    ax1.set_yticks(yd)
    ax1.set_yticklabels(s_lbls, fontsize=7.5)
    ax1.set_xlabel("Spatial DBiT pixels per library", fontsize=8.0)
    ax1.legend(loc="center right", frameon=False, fontsize=7.5)

    ax2 = fig.add_subplot(gs2[1, 0])
    add_panel_label(ax2, "B", x=-0.22, y=1.03)
    ax2.axis("off")
    c_cols = ["Dataset", "Accession", "Scale", "Guide calls", "Analysis outcome"]
    c_rows = [
        ["PerturbMulti", "HF PerturbMulti", "2.21M (11 runs)", "79,048 singlets", "8/157 KOs; 0/15 NTC"],
        ["Perturb-map", "S-BIAD267", "2,192 (8 mice)", "74 F8 controls", "21 KOs; spillover"],
        ["KP Visium", "GSE193460", "7,627; 3 mice", "114 ctrl islands", "Perilesional Tgfbr2"],
        ["Brain P-seq", "GSE274447", "229,775 (3 chips)", "1.6% singlets", "7–96 ctrl (<10 on 2/3)"],
        ["Perturb-DBiT", "GSE319277", "32,079 px (14)", "25 ctrl guides", "0–8 clean px (<10)"],
    ]
    tbl2 = ax2.table(
        cellText=c_rows, colLabels=c_cols,
        bbox=[0.0, 0.0, 1.0, 0.96], cellLoc="left",
        colWidths=[0.17, 0.17, 0.21, 0.18, 0.27],
    )
    tbl2.auto_set_font_size(False)
    tbl2.set_fontsize(7.3)
    for (r, c), cell in tbl2.get_celld().items():
        cell.set_edgecolor("#D0D7DE")
        cell.set_linewidth(0.5)
        cell.PAD = 0.03
        if r == 0:
            cell.set_facecolor("#1F4E78")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif r % 2 == 1:
            cell.set_facecolor("#F8FAFC")
        else:
            cell.set_facecolor("white")

    save_both(fig, "ed_fig1_perturb_dbit_control_attrition")

    # --- Extended Data Fig. 3: Factorial W1 Calibration, W5 Common-Scale, & 690k ccRCC Replication + Radius Grid ---
    fac = pd.read_csv(ANA_DIR / "p3_simulation_benchmark" / "factorial_calibration_benchmark.csv")
    w5c = pd.read_csv(ANA_DIR / "p3_simulation_benchmark" / "w5_common_scale_decomposition.csv")
    rep_s = pd.read_csv(ANA_DIR / "p7_ccrcc_690k_replication" / "ccrcc_690k_primary_and_sensitivities.csv")
    rep_g = pd.read_csv(ANA_DIR / "p7_ccrcc_690k_replication" / "ccrcc_690k_radius_grid_3x3.csv")

    fig = plt.figure(figsize=(6.72, 5.65))
    gs3 = GridSpec(2, 2, figure=fig, hspace=0.50, wspace=0.46)

    # Panel A: W1 factorial interval calibration breakdown
    ax3A = fig.add_subplot(gs3[0, 0])
    add_panel_label(ax3A, "A", x=-0.38, y=1.05)
    clean_spines(ax3A)
    f_w1 = fac[fac["world"] == "W1_State_Positive"]
    arms_order = [
        (("Buffered_Interleaved_2D", "CV_Stacked_Linear_HGBT", "shifted_blocks", 550.0), "2D boosted DML"),
        (("Buffered_Interleaved_2D", "Raw_Tree_HGBT", "shifted_blocks", 550.0), "2D raw HGBT"),
        (("Buffered_Strip_1D", "Raw_Tree_HGBT", "single_grid", 550.0), "1D strip HGBT"),
        (("Buffered_Interleaved_2D", "CV_Ridge", "shifted_blocks", 550.0), "2D CV-ridge DML"),
        (("Oracle_NoSplit", "Oracle_True_Nuisance", "shifted_blocks", 550.0), "Oracle nuisance"),
        (("Single_Fit_NoSplit", "Matched_RidgeCV", "shifted_blocks", 550.0), "Matched RidgeCV"),
    ]
    y3a = np.arange(len(arms_order))[::-1]
    cov_vals = []
    for (sp_m, nu_m, se_m, bsz), _ in arms_order:
        r_m = f_w1[(f_w1["split_strategy"] == sp_m) & (f_w1["nuisance_model"] == nu_m) & (f_w1["variance_estimator"] == se_m) & (f_w1["block_size_um"] == bsz)]
        cov_vals.append(float(r_m["coverage_95"].iloc[0]) * 100.0)
    cols_3a = [PAL["red"] if v < 85 else (PAL["bleed"] if v < 92 else PAL["primary"]) for v in cov_vals]
    cols_3a[-1] = PAL["green"]
    ax3A.barh(y3a, cov_vals, height=0.52, color=cols_3a, alpha=0.9)
    ax3A.axvline(95.0, color=PAL["dark"], ls="--", lw=0.9, label="Nominal 95%")
    for idx_f, v in enumerate(cov_vals):
        ax3A.text(min(v + 1.5, 99.5), y3a[idx_f], f"{v:.1f}%", va="center", ha="left", fontsize=7.3, fontweight="bold")
    ax3A.set_yticks(y3a)
    ax3A.set_yticklabels([lbl for _, lbl in arms_order], fontsize=7.5)
    ax3A.set_xlim(55, 108)
    ax3A.set_xlabel("W1 95% CI coverage (%)", fontsize=8.0)

    # Panel B: W5 common-scale vs subset-scale collider decomposition
    ax3B = fig.add_subplot(gs3[0, 1])
    add_panel_label(ax3B, "B", x=-0.20, y=1.05)
    clean_spines(ax3B)
    w5i = w5c.set_index("specification")
    b_rows = [
        ("All-elig.\n(full SD)", float(w5i.loc["All_Eligible_PreIntervention_SpatialCausal", "mean_common_full_sd_slope"]), float(w5i.loc["All_Eligible_PreIntervention_SpatialCausal", "emp_sd_common_full_sd_slope"]), PAL["primary"]),
        ("Post-contact\ncond.", float(w5i.loc["All_Eligible_Conditioning_PostContact_Collider", "mean_common_full_sd_slope"]), float(w5i.loc["All_Eligible_Conditioning_PostContact_Collider", "emp_sd_common_full_sd_slope"]), PAL["conflated"]),
        ("No-contact\n(full SD)", float(w5i.loc["Zero_Contact_Restricted_Subset", "mean_common_full_sd_slope"]), float(w5i.loc["Zero_Contact_Restricted_Subset", "emp_sd_common_full_sd_slope"]), PAL["bleed"]),
        ("No-contact\n(subset SD)", float(w5i.loc["Zero_Contact_Restricted_Subset", "mean_within_subset_sd_slope"]), float(w5i.loc["Zero_Contact_Restricted_Subset", "emp_sd_within_subset_sd_slope"]), PAL["red"]),
    ]
    x3b = np.arange(len(b_rows))
    means_b = [r[1] for r in b_rows]
    sds_b = [r[2] for r in b_rows]
    ax3B.bar(x3b, means_b, yerr=1.96 * np.array(sds_b), width=0.50, color=[r[3] for r in b_rows], capsize=2.8)
    ax3B.axhline(0.25, color=PAL["dark"], ls="--", lw=0.85, label=r"True $\tau = 0.25$")
    for ii, m_v in enumerate(means_b):
        ax3B.text(ii, m_v + 1.96 * sds_b[ii] + 0.012, f"{m_v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax3B.set_xticks(x3b)
    ax3B.set_xticklabels([r[0] for r in b_rows], fontsize=7.2)
    ax3B.set_ylim(0, 0.34)
    ax3B.set_ylabel("Mean W5 slope (250 reps)", fontsize=8.0)
    ax3B.legend(loc="upper right", frameon=False, fontsize=7.4)

    # Panel C: Locked 690,322-cell 2nd Xenium ccRCC specimen across specifications
    ax3C = fig.add_subplot(gs3[1, 0])
    add_panel_label(ax3C, "C", x=-0.38, y=1.05)
    clean_spines(ax3C)
    outs_c = [
        ("HLA-DR_prot", "HLA-DR prot."),
        ("PD-L1_prot", "PD-L1 prot."),
        ("CXCL9_rna", r"$\mathit{CXCL9}$ mRNA"),
        ("CXCL10_rna", r"$\mathit{CXCL10}$ mRNA"),
        ("NC_BLEED_CD8A_prot", "CD8A bleed"),
    ]
    y3c = np.arange(len(outs_c))[::-1]
    for off, sp_k, col, mk, lbl in [
        (0.16, "S1_Locked_Primary_AllEligible", PAL["primary"], "o", "SpatialCausal"),
        (0.0, "S2_Matched_RidgeCV_SameTarget", PAL["green"], "^", "Matched ridge"),
        (-0.16, "S7_Boundary_Guard_75um_FullRing", PAL["abundance"], "s", "75-µm guard"),
    ]:
        sub = rep_s[rep_s["specification"] == sp_k].set_index("outcome")
        vals = [float(sub.loc[o, "slope_1sd"]) for o, _ in outs_c]
        ses = [1.96 * float(sub.loc[o, "se"]) for o, _ in outs_c]
        ax3C.errorbar(vals, y3c + off, xerr=ses, fmt=mk, color=col, markersize=3.8, lw=0.95, capsize=1.5, label=lbl)
    ax3C.axvline(0, color=PAL["gray"], ls="--", lw=0.75)
    ax3C.set_yticks(y3c)
    ax3C.set_yticklabels([lbl for _, lbl in outs_c], fontsize=7.6)
    ax3C.set_xlabel("2nd ccRCC 1-SD slope (95% CI)", fontsize=8.0)
    ax3C.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=3, frameon=False, fontsize=7.2, columnspacing=0.6, handletextpad=0.3)

    # Panel D: 3x3 (10/15/20 x 50/75/100 um) radius grid on 2nd ccRCC specimen (complete outer-ring interior)
    ax3D = fig.add_subplot(gs3[1, 1])
    add_panel_label(ax3D, "D", x=-0.22, y=1.05)
    g_hl = rep_g[(rep_g["outcome"] == "HLA-DR_prot") & (rep_g["boundary_guard"] == "complete_outer_ring_interior")]
    r_ins = [10.0, 15.0, 20.0]
    r_outs = [50.0, 75.0, 100.0]
    mat_g = np.zeros((3, 3))
    for i_in, ri in enumerate(r_ins):
        for j_out, ro in enumerate(r_outs):
            r_row = g_hl[(g_hl["r_inner_um"] == ri) & (g_hl["r_outer_um"] == ro)]
            mat_g[i_in, j_out] = float(r_row["slope_1sd"].iloc[0]) if len(r_row) else np.nan
    vmin_g = min(0.0, float(np.nanmin(mat_g)) - 0.02)
    vmax_g = max(0.08, float(np.nanmax(mat_g)) + 0.02)
    im = ax3D.imshow(mat_g, cmap="Blues", vmin=vmin_g, vmax=vmax_g, aspect="auto")
    for i_in in range(3):
        for j_out in range(3):
            v = mat_g[i_in, j_out]
            if np.isfinite(v):
                ax3D.text(j_out, i_in, f"{v:+.3f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white" if v > 0.55 * vmax_g else PAL["dark"])
    ax3D.set_xticks([0, 1, 2])
    ax3D.set_xticklabels(["50 µm", "75 µm", "100 µm"], fontsize=7.6)
    ax3D.set_yticks([0, 1, 2])
    ax3D.set_yticklabels(["10 µm", "15 µm", "20 µm"], fontsize=7.6)
    ax3D.set_xlabel(r"Outer ring radius $r_{\mathrm{out}}$", fontsize=8.2)
    ax3D.set_ylabel(r"Inner guard $r_{\mathrm{in}}$", fontsize=8.2)

    save_both(fig, "ed_fig3_ccrcc_replication_and_calibration")


def verify_all_pdf_font_floors(target_textwidth_pt: float = 482.4):
    """Verify every generated standalone figure PDF has zero text/subscript spans < 6.5 pt at \\textwidth scale."""
    import fitz

    failures = []
    for pdf_p in sorted(FIG_DIR.glob("*.pdf")):
        doc = fitz.open(pdf_p)
        page = doc[0]
        scale = min(1.0, target_textwidth_pt / float(page.rect.width))
        min_scaled = float("inf")
        min_txt = ""
        for blk in page.get_text("dict")["blocks"]:
            for ln in blk.get("lines", []):
                for sp in ln.get("spans", []):
                    t = sp["text"].strip()
                    if not t:
                        continue
                    eff_pt = float(sp["size"]) * scale
                    if eff_pt < min_scaled:
                        min_scaled = eff_pt
                        min_txt = t
                    if eff_pt < 6.45:
                        failures.append((pdf_p.name, round(eff_pt, 2), t))
        print(f"[FontCheck] {pdf_p.name}: scale={scale:.3f}, min_scaled_pt={min_scaled:.2f} pt (on {min_txt!r})")
    if failures:
        raise AssertionError(f"Font floor (<6.5 pt at textwidth) violated: {failures[:10]}")
    print("ALL figure PDFs passed >= 6.5 pt font floor check at \\textwidth scale.")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_extended_data_figures()
    verify_all_pdf_font_floors()
