"""Architecture diagrams for the B.Tech report (MVT and MoPE-Net).

Paper-style block diagrams: a main data-flow panel (a) with short labels,
and zoomed panels (dashed guide lines) for the inner blocks.
Writes assets/arch_mvt.{pdf,png} and arch_mope.{pdf,png}.
Run:  python scripts/make_architecture_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "assets"

# Colour roles (fill, edge), in the spirit of common ML architecture figures.
YELLOW = ("#fff2b3", "#b8952a")   # input data / tokens
PINK = ("#f9dde6", "#b86d88")     # projection, pooling, aggregation
GREY = ("#dedede", "#7a7a7a")     # encoder block
GREEN = ("#dcebc8", "#6f9446")    # normalisation / recurrent cells
BLUE = ("#d6ebf7", "#4f8db5")     # attention, MLP, linear layers
PURPLE = ("#e6defa", "#7d68b3")   # heads / output layers inside zooms
ORANGE = ("#fcd8b0", "#c97a2c")   # fusion / decision
RED = ("#f6c9c4", "#b8483c")      # loss / output score
PANEL = {"grey": "#f0f0f0", "blue": "#e8f4fb", "green": "#eef6e6", "orange": "#fdf0e2",
         "pink": "#fcf0f4"}
FS = 7.2


def setup(width_in, height_in, xmax, ymax):
    fig, ax = plt.subplots(figsize=(width_in, height_in))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def box(ax, cx, cy, w, h, text, colors, fs=FS, stack=0, bold=False, z=3, rad=0.8):
    """Rounded box centred at (cx, cy); `stack` draws offset copies behind (heads)."""
    fill, edge = colors
    for k in range(stack, 0, -1):
        ax.add_patch(FancyBboxPatch((cx - w / 2 + 0.9 * k, cy - h / 2 + 0.9 * k), w, h,
                                    boxstyle=f"round,pad=0,rounding_size={rad}",
                                    fc=fill, ec=edge, lw=0.7, zorder=z - 0.1 * k))
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle=f"round,pad=0,rounding_size={rad}",
                                fc=fill, ec=edge, lw=0.8, zorder=z))
    if text:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=z + 1,
                fontweight="bold" if bold else "normal", linespacing=1.15)
    return (cx, cy, w, h)


def panel(ax, x0, y0, x1, y1, color, label=None, label_y=None):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=2",
                                fc=color, ec="#555555", lw=0.8, zorder=1))
    if label:
        ax.text((x0 + x1) / 2, label_y if label_y is not None else y0 - 3.2, label,
                ha="center", va="top", fontsize=FS + 0.5)


def arrow(ax, x1, y1, x2, y2, lw=0.9, z=2, head=True, color="#222222", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=z,
                arrowprops=dict(arrowstyle="-|>" if head else "-", lw=lw, color=color,
                                shrinkA=0, shrinkB=0, mutation_scale=7, linestyle=ls))


def line(ax, xs, ys, lw=0.9, z=2, color="#222222", ls="-"):
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, ls=ls, solid_capstyle="butt")


def poly_arrow(ax, pts, lw=0.9, z=2):
    """Polyline whose last segment has an arrow head."""
    xs, ys = zip(*pts)
    line(ax, xs[:-1], ys[:-1], lw=lw, z=z)
    arrow(ax, xs[-2], ys[-2], xs[-1], ys[-1], lw=lw, z=z)


def plus(ax, cx, cy, r=1.6, sym="+"):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec="#222222", lw=0.8, zorder=4))
    ax.text(cx, cy - 0.1, sym, ha="center", va="center", fontsize=FS + 1, zorder=5)


def zoom(ax, src, dst):
    """Dashed guide lines from a source box (cx,cy,w,h) to a panel rectangle (x0,y0,x1,y1)."""
    cx, cy, w, h = src
    x0, y0, x1, y1 = dst
    if x0 >= cx + w / 2:  # panel to the right
        line(ax, [cx + w / 2, x0], [cy + h / 2, y1], lw=0.6, ls=(0, (3, 2)), color="#666666", z=1.5)
        line(ax, [cx + w / 2, x0], [cy - h / 2, y0], lw=0.6, ls=(0, (3, 2)), color="#666666", z=1.5)
    else:  # panel below
        line(ax, [cx - w / 2, x0], [cy - h / 2, y1], lw=0.6, ls=(0, (3, 2)), color="#666666", z=1.5)
        line(ax, [cx + w / 2, x1], [cy - h / 2, y1], lw=0.6, ls=(0, (3, 2)), color="#666666", z=1.5)


def tag(ax, src, label):
    """Small panel reference in the top-right corner of a box."""
    cx, cy, w, h = src
    ax.text(cx + w / 2 - 0.6, cy + h / 2 - 0.5, label, fontsize=FS - 1.6, ha="right", va="top",
            color="#555555", zorder=6)


def tokens(ax, cx, cy, n, colors, w=3.0, h=4.2, gap=1.4, dots_at=None):
    total = n * w + (n - 1) * gap
    xs = [cx - total / 2 + w / 2 + i * (w + gap) for i in range(n)]
    for i, x in enumerate(xs):
        if dots_at is not None and i == dots_at:
            ax.text(x, cy, r"$\cdots$", ha="center", va="center", fontsize=FS)
            continue
        box(ax, x, cy, w, h, "", colors, rad=0.6)
    return xs


def trajectory_icon(ax, cx, cy, w, h):
    t = np.linspace(0, 1, 60)
    x = cx - w / 2 + w * t
    y = cy + h * 0.32 * np.sin(5.5 * t) * (1 - 0.5 * t) + h * 0.1 * np.sin(17 * t)
    ax.add_patch(Rectangle((cx - w / 2 - 1, cy - h / 2), w + 2, h, fc="white", ec="#888888", lw=0.6, zorder=2))
    ax.plot(x, y, color="#2a78d6", lw=1.0, zorder=3)
    ax.plot(x[::6], y[::6], "o", ms=1.6, color="#eb6834", zorder=3)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ---------------------------------------------------------------- MVT
def fig_mvt():
    fig, ax = setup(8.0, 5.6, 160, 112)

    # (a) main data flow --------------------------------------------------
    xr, xe, xm = 15, 45, 30
    ax.text(xm, 109, "Input window (128 events)", ha="center", va="center", fontsize=FS)
    trajectory_icon(ax, xm, 101, 22, 8)
    poly_arrow(ax, [(xm, 96.5), (xm, 94), (xr, 94), (xr, 90.5)])
    poly_arrow(ax, [(xm, 94), (xe, 94), (xe, 90.5)])
    ax.text(xr - 1.0, 92.0, "raw (7)", ha="right", va="center", fontsize=FS - 0.8, color="#444444",
            transform=ax.transData)
    ax.text(xe + 0.8, 92.0, "engineered (12)", ha="left", va="center", fontsize=FS - 0.8, color="#444444")
    for x in (xr, xe):
        tok = tokens(ax, x, 87, 6, YELLOW, dots_at=4)
        box(ax, x, 79, 26, 5, "Linear + Time2Vec", PINK)
        for t in tok:
            if t != tok[4]:
                arrow(ax, t, 84.8, t, 81.6, lw=0.6)
        enc = box(ax, x, 66, 26, 9, "Transformer\nEncoder", GREY)
        ax.text(x + 13.8, 70, r"$\times 2$", fontsize=FS, ha="left", va="center")
        for t in tok:
            if t != tok[4]:
                arrow(ax, t, 76.4, t, 70.6, lw=0.6)
        pool = box(ax, x, 53.5, 26, 5, "Pooling", PINK)
        for t in tok:
            if t != tok[4]:
                arrow(ax, t, 61.4, t, 56.1, lw=0.6)
        if x == xe:
            enc_e, pool_e = enc, pool
    fuse = box(ax, xm, 41, 30, 5.5, "Gated Fusion", ORANGE)
    arrow(ax, xr, 51, xr, 43.8)
    arrow(ax, xe, 51, xe, 43.8)
    ax.text(xr - 1, 47.5, r"$h_r$", fontsize=FS, ha="right", va="center")
    ax.text(xe + 1, 47.5, r"$h_e$", fontsize=FS, ha="left", va="center")
    box(ax, 55.5, 31, 11, 5.5, "Aux +\ntask", YELLOW, fs=FS - 0.6)
    emb = box(ax, xm, 31, 22, 5.5, "Embedding", BLUE)
    arrow(ax, xm, 38.2, xm, 33.8)
    arrow(ax, 50, 31, 41.1, 31)
    box(ax, 17, 20, 20, 5.5, "Classifier", ORANGE)
    box(ax, 43, 20, 20, 5.5, "SupCon loss", RED)
    poly_arrow(ax, [(xm - 4, 28.2), (17, 24.5), (17, 22.8)])
    poly_arrow(ax, [(xm + 4, 28.2), (43, 24.5), (43, 22.8)])
    arrow(ax, 17, 17.2, 17, 12.5)
    ax.text(17, 10.5, r"$p(\mathrm{bot})$", ha="center", va="center", fontsize=FS + 0.5)
    ax.text(31, 3, "(a)", ha="center", va="center", fontsize=FS + 0.5)

    # (b) Transformer encoder block --------------------------------------
    bx0, bx1, by0, by1 = 72, 100, 46, 109
    panel(ax, bx0, by0, bx1, by1, PANEL["grey"])
    bc = (bx0 + bx1) / 2
    arrow(ax, bc, by0 - 0.0, bc, 50.5)
    ln1 = box(ax, bc, 53.5, 20, 5, "Layer Norm", GREEN)
    mha = box(ax, bc, 64.5, 20, 8, "Multi-Head\nAttention", BLUE, stack=3)
    ax.text(bc - 10.6, 64.5, r"$h{=}4$", fontsize=FS - 0.8, ha="right", va="center", color="#333333")
    plus(ax, bc, 74)
    ln2 = box(ax, bc, 81, 20, 5, "Layer Norm", GREEN)
    mlp = box(ax, bc, 91, 20, 6, "MLP", BLUE)
    plus(ax, bc, 100)
    arrow(ax, bc, 56, bc, 60.5)
    arrow(ax, bc, 68.5 + 0.0, bc, 72.4)
    arrow(ax, bc, 75.6, bc, 78.5)
    arrow(ax, bc, 83.5, bc, 88)
    arrow(ax, bc, 94, bc, 98.4)
    arrow(ax, bc, 101.6, bc, 112)
    # residual connections
    poly_arrow(ax, [(bc, 49), (bx1 - 3, 49), (bx1 - 3, 74), (bc + 1.6, 74)])
    poly_arrow(ax, [(bc, 76.5), (bx1 - 3, 76.5), (bx1 - 3, 100), (bc + 1.6, 100)])
    ax.text(bx1 - 1.5, by1 - 2.5, r"$\times 2$", fontsize=FS, ha="right", va="top")
    ax.text(bc, 39, "(b)", ha="center", va="center", fontsize=FS + 0.5)
    zoom(ax, enc_e, (bx0, by0, bx1, by1))

    # (c) multi-head self-attention --------------------------------------
    cx0, cx1, cy0, cy1 = 106, 158, 46, 109
    panel(ax, cx0, cy0, cx1, cy1, PANEL["green"])
    qx = [116, 132, 148]
    for x, lab in zip(qx, ("Q", "K", "V")):
        box(ax, x, 57, 11, 5, "Linear", PINK, stack=3)
        arrow(ax, x, 47.0, x, 54.5)
        ax.text(x, 44.2, lab, ha="center", va="center", fontsize=FS)
        arrow(ax, x, 59.5, x, 68.4 if x != 132 else 68.4)
    att = box(ax, 132, 72, 42, 6.5, "Scaled Dot-Product Attention", PURPLE, stack=3)
    box(ax, 132, 85, 22, 5, "Concatenate", BLUE)
    box(ax, 132, 96.5, 14, 5, "Linear", PINK)
    for x in (126, 132, 138):
        arrow(ax, x, 75.3, x, 82.5)
    arrow(ax, 132, 87.5, 132, 94)
    arrow(ax, 132, 99, 132, 106)
    ax.text(cx0 + 2, cy1 - 7.5, r"$\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$",
            fontsize=FS, ha="left", va="center", color="#333333")
    ax.text(cx1 - 2, cy1 - 2.5, r"4 heads, $d_k{=}16$", fontsize=FS - 0.6, ha="right", va="top",
            color="#333333")
    ax.text((cx0 + cx1) / 2, 39, "(c)", ha="center", va="center", fontsize=FS + 0.5)
    zoom(ax, mha, (cx0, cy0, cx1, cy1))

    # (d) pooling ------------------------------------------------------------
    dx0, dx1, dy0, dy1 = 72, 158, 6, 35
    panel(ax, dx0, dy0, dx1, dy1, PANEL["orange"])
    box(ax, 80, 21, 8, 4.4, "[CLS]", PINK, fs=FS - 0.6)
    tk = tokens(ax, 99, 21, 6, BLUE, w=3.0, h=4.4, dots_at=4)
    ax.text(99, 27.2, r"encoded events $h_1 \ldots h_n$", fontsize=FS - 0.6, ha="center", va="center")
    box(ax, 80, 12, 9, 4.4, "CLS", PURPLE, fs=FS - 0.6)
    box(ax, 93, 12, 10, 4.4, "Mean", PURPLE, fs=FS - 0.6)
    box(ax, 107, 12, 14, 4.4, "Attention\npool", PURPLE, fs=FS - 0.9)
    arrow(ax, 80, 18.8, 80, 14.2)
    line(ax, [tk[0], tk[-1]], [17.6, 17.6], lw=0.8)
    for t in tk:
        if t != tk[4]:
            line(ax, [t, t], [18.8, 17.6], lw=0.8)
    arrow(ax, 93, 17.6, 93, 14.2)
    arrow(ax, 107, 17.6, 107, 14.2)
    box(ax, 126, 12, 14, 4.4, "Concat", BLUE, fs=FS - 0.6)
    box(ax, 145, 12, 18, 4.4, "Linear + GELU", PINK, fs=FS - 0.6)
    line(ax, [80, 80, 119], [9.8, 8.2, 8.2], lw=0.8)
    line(ax, [93, 93], [9.8, 8.2], lw=0.8)
    line(ax, [107, 107], [9.8, 8.2], lw=0.8)
    arrow(ax, 119, 8.2, 119, 9.8, lw=0.8)
    arrow(ax, 133, 12, 136, 12)
    arrow(ax, 154, 12, 157.5, 12)
    ax.text(dx1 - 1.5, dy1 - 2, r"$\alpha_i = \mathrm{softmax}(w^\top \tanh W h_i)$",
            fontsize=FS - 0.8, ha="right", va="top", color="#333333")
    ax.text((dx0 + dx1) / 2, 2.2, "(d)", ha="center", va="center", fontsize=FS + 0.5)
    zoom(ax, pool_e, (dx0, dy0, dx1, dy1))
    save(fig, "arch_mvt")


# ---------------------------------------------------------------- MoPE-Net
def fig_mope():
    fig, ax = setup(8.0, 5.6, 160, 112)

    # (a) main data flow --------------------------------------------------
    ax.text(32, 109, r"Event features $f_1 \ldots f_t$ (9 each) + task", ha="center", va="center",
            fontsize=FS)
    tk = tokens(ax, 32, 102, 7, YELLOW, w=3.4, h=4.6, gap=1.6, dots_at=5)
    # GRU unrolled
    gx = [6, 15, 24, 33]
    for i, x in enumerate(gx):
        box(ax, x, 89, 7, 6, "GRU", GREEN, fs=FS - 0.6)
        if i < 3:
            arrow(ax, x + 3.5, 89, gx[i + 1] - 3.5, 89, lw=0.7)
    ax.text(19.5, 82.5, r"Motor prior (2 layers), $h_t$", fontsize=FS - 0.6, ha="center", va="center")
    for x, t in zip(gx, tk[:4]):
        arrow(ax, t, 99.7, x, 92.1, lw=0.6)
    mdn = box(ax, 19.5, 73, 27, 6, "Mixture Density Head", BLUE)
    arrow(ax, 33, 85.9, 33 - 3, 76.1, lw=0.8)
    typ = box(ax, 19.5, 60, 27, 6, r"Typicality $z_t$", ORANGE)
    arrow(ax, 19.5, 70, 19.5, 63.1)
    conv = box(ax, 50, 73, 20, 9, "Dilated\nCausal Conv", GREY)
    poly_arrow(ax, [(tk[-1], 99.7), (50, 90), (50, 77.6)])
    poly_arrow(ax, [(33, 60), (50, 60), (50, 68.4)])
    ax.text(41.5, 61.5, r"$z_t, |z_t|$", fontsize=FS - 0.8, ha="center", va="bottom")
    fus = box(ax, 32, 45, 46, 6, "Fusion", PINK)
    arrow(ax, 19.5, 57, 19.5, 48.1)
    arrow(ax, 50, 68.4, 50, 68.4)
    poly_arrow(ax, [(59.9, 73), (62, 73), (62, 45), (55.1, 45)])
    ax.text(62.8, 58, r"$c_t$", fontsize=FS - 0.6, ha="left", va="center")
    poly_arrow(ax, [(2.5, 89), (1.5, 89), (1.5, 45), (8.9, 45)])
    ax.text(0.8, 66, r"$h_t$", fontsize=FS - 0.6, ha="right", va="center")
    acc = box(ax, 32, 32, 34, 6, "Evidence Accumulator", BLUE)
    arrow(ax, 32, 42, 32, 35.1)
    arrow(ax, 32, 29, 32, 21.5)
    box(ax, 32, 18, 20, 6, r"$p_t(\mathrm{bot})$", RED)
    ax.text(32, 10.5, "a score after every event", fontsize=FS - 0.8, ha="center", va="center",
            color="#444444")
    ax.text(32, 3, "(a)", ha="center", va="center", fontsize=FS + 0.5)

    # (b) dilated causal convolutions -----------------------------------
    bx0, bx1, by0, by1 = 72, 158, 62, 109
    panel(ax, bx0, by0, bx1, by1, PANEL["grey"])
    n = 32
    xs = np.linspace(78, 145, n)
    rows = [68, 76, 84, 92, 100]
    dil = [1, 2, 4, 8]
    for r, y in enumerate(rows):
        for x in xs:
            ax.add_patch(Circle((x, y), 0.55, fc="#bdbdbd" if r < 4 else "#bdbdbd", ec="none", zorder=3))
    # receptive field of the last output
    active = {4: {n - 1}}
    for layer in range(4, 0, -1):
        d = dil[layer - 1]
        nxt = set()
        for i in active[layer]:
            for k in (0, 1, 2):
                j = i - k * d
                if j >= 0:
                    nxt.add(j)
                    line(ax, [xs[i], xs[j]], [rows[layer], rows[layer - 1]], lw=0.6, color="#4f8db5", z=2.5)
        active[layer - 1] = nxt
    for layer, idx in active.items():
        for i in idx:
            col = "#c97a2c" if layer == 4 else ("#f2d27a" if layer == 0 else "#4f8db5")
            ax.add_patch(Circle((xs[i], rows[layer]), 0.85, fc=col, ec="none", zorder=4))
    for layer, y in enumerate(rows):
        lab = "input" if layer == 0 else f"$d={dil[layer - 1]}$"
        ax.text(147.5, y, lab, fontsize=FS - 0.8, ha="left", va="center")
    ax.text(78, 105.5, "4 depthwise layers, kernel 3: output sees the last 31 events",
            fontsize=FS - 0.6, ha="left", va="center")
    ax.annotate("", xy=(xs[-1], 64.5), xytext=(xs[n - 31], 64.5),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color="#444444"))
    ax.text((bx0 + bx1) / 2, 57, "(b)", ha="center", va="center", fontsize=FS + 0.5)
    zoom(ax, conv, (bx0, by0, bx1, by1))
    tag(ax, conv, "(b)")

    # (c) typicality score ------------------------------------------------
    cx0, cx1, cy0, cy1 = 72, 112, 8, 50
    panel(ax, cx0, cy0, cx1, cy1, PANEL["orange"])
    box(ax, 81, 44, 13, 4.4, r"$\mathrm{NLL}_t$", PURPLE, fs=FS - 0.4)
    box(ax, 101, 44, 13, 4.4, r"$H_{t-1}$", PURPLE, fs=FS - 0.4)
    plus(ax, 91, 36, sym="−")
    poly_arrow(ax, [(81, 41.8), (81, 36), (89.4, 36)])
    poly_arrow(ax, [(101, 41.8), (101, 36), (92.6, 36)])
    box(ax, 91, 27, 24, 5, r"standardise ($\mu_h, \sigma_h$)", BLUE, fs=FS - 0.8)
    box(ax, 91, 18.5, 24, 5, r"clip to $[-10, 10]$", BLUE, fs=FS - 0.8)
    arrow(ax, 91, 34.4, 91, 29.5)
    arrow(ax, 91, 24.5, 91, 21)
    arrow(ax, 91, 16, 91, 12)
    ax.text(91, 10.2, r"$z_t,\ |z_t|$ and rolling statistics", fontsize=FS - 0.8, ha="center", va="center")
    ax.text((cx0 + cx1) / 2, 3, "(c)", ha="center", va="center", fontsize=FS + 0.5)
    tag(ax, typ, "(c)")

    # (d) leaky evidence accumulator ------------------------------------
    dx0, dx1, dy0, dy1 = 117, 158, 8, 50
    panel(ax, dx0, dy0, dx1, dy1, PANEL["blue"])
    box(ax, 129, 43.5, 13, 4.4, r"$\Delta_t$", PURPLE, fs=FS - 0.2)
    box(ax, 147, 43.5, 13, 4.4, r"$\alpha_t$", PURPLE, fs=FS - 0.2)
    plus(ax, 138, 35, sym=r"$\times$")
    poly_arrow(ax, [(129, 41.3), (129, 35), (136.4, 35)])
    poly_arrow(ax, [(147, 41.3), (147, 35), (139.6, 35)])
    plus(ax, 138, 25)
    arrow(ax, 138, 33.4, 138, 26.6)
    box(ax, 138, 15.5, 11, 4.4, r"$E_t$", BLUE, fs=FS - 0.2)
    arrow(ax, 138, 23.4, 138, 17.7)
    # recurrence: E_t -> delay -> x rho_t -> +
    poly_arrow(ax, [(132.5, 15.5), (124, 15.5), (124, 19.5)])
    box(ax, 124, 22, 8, 4.4, r"$\rho_t$", PURPLE, fs=FS - 0.2)
    poly_arrow(ax, [(124, 24.2), (124, 25), (136.4, 25)])
    ax.text(121.5, 17.8, r"$E_{t-1}$", fontsize=FS - 0.9, ha="right", va="center")
    arrow(ax, 143.5, 15.5, 152, 15.5)
    ax.text(153, 15.5, r"$p_t$", fontsize=FS, ha="left", va="center")
    ax.text((dx0 + dx1) / 2, 3, "(d)", ha="center", va="center", fontsize=FS + 0.5)
    tag(ax, acc, "(d)")
    save(fig, "arch_mope")


if __name__ == "__main__":
    fig_mvt()
    fig_mope()
