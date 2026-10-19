"""Pareto charts for the GB10 sweep: eval score against latency, capacity or memory.

Usage::

    python -m sweep.charts --results results --top-k 15 [--chart latency|capacity|memory|ornith|all]
                           [--out charts] [--latency-target 30] [--sampling greedy|card|any]

Writes ``<out>/<chart>_top<k>.png`` (``--out`` defaults to ``charts/`` beside the
results directory). Each chart draws the top k configurations by Pareto layer on its
own two axes (ties inside a layer go to the higher eval score); layers are computed by
``sweep.frontier`` over every configuration, so k only limits what is drawn.

* latency / capacity / memory: every configuration.
* ornith: every Ornith-9B configuration (core grid, push checkpoints, serving options),
  layered among themselves on the latency axes, with the Swift-27B's own latency
  frontier drawn as a reference line.

Encoding: colour = model; filled = NVFP4, hollow = bf16; circle = no training,
square = QLoRA, diamond = push checkpoint; an outer dashed ring = serving option.
Every marker is labelled with its config id (bold = Pareto layer 1). The deployed
configuration gets a black ring.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator, PercentFormatter  # noqa: E402

from sweep import frontier as fx  # noqa: E402

# Palette: validated categorical slots 1-3 (fixed order), text inks, surfaces.
MODEL_COLORS = {"ornith9b": "#2a78d6", "swift27b": "#eb6834", "q36a3b": "#1baf7a"}
OTHER_COLOR = "#8a8a85"
MODEL_NAMES = {"ornith9b": "Swift-1.5-Ornith-9B", "swift27b": "Swift-1.5-Qwen3.8-27B",
               "q36a3b": "Qwen3.6-35B-A3B (reference)"}
INK = "#1f1f1d"
INK_2 = "#55554f"
INK_3 = "#8a8a85"
GRID = "#e7e7e3"
SPINE = "#b9b9b3"
SURFACE = "#ffffff"
FRONTIER_INK = "#2b2b28"

DPI = 200
FIGSIZE = (12.5, 7.8)
AX_RECT = (0.065, 0.125, 0.665, 0.755)  # left, bottom, width, height (figure fraction)
MARKER_S = 95.0  # points^2
LABEL_FS = 6.6


@dataclass(frozen=True)
class ChartSpec:
    name: str
    frontier: str
    title: str
    question: str
    xscale: str  # log | symlog2 | linear
    only_model: str | None = None
    reference_model: str | None = None


CHARTS: dict[str, ChartSpec] = {
    "latency": ChartSpec("latency", "latency",
                         "Latency frontier: eval score vs. p90 time to the full answer",
                         "Which configuration is most accurate for its speed?", "log"),
    "capacity": ChartSpec("capacity", "capacity",
                          "Capacity frontier: eval score vs. max students",
                          "What measured passing load does each configuration serve?", "symlog2"),
    "memory": ChartSpec("memory", "memory",
                        "Memory frontier: eval score vs. serving memory",
                        "Which ones fit beside another model on one node?", "linear"),
    "ornith": ChartSpec("ornith", "latency",
                        "Ornith-9B: eval score vs. p90 time to the full answer",
                        "How close do the push options bring the 9B to the 27B?", "log",
                        only_model="ornith9b", reference_model="swift27b"),
}
X_LABELS = {
    "latency": "p90 time to the full answer at 8 students (s, log scale)   ← better",
    "capacity": "Max students under the latency target (log scale)   better →",
    "memory": "Serving memory (GiB)   ← better",
}


# --------------------------------------------------------------------------- styling

def _darker(color: str, amount: float = 0.28) -> tuple[float, float, float]:
    r, g, b = to_rgb(color)
    return (r * (1 - amount), g * (1 - amount), b * (1 - amount))


def marker_for(row: dict) -> str:
    train = row.get("train")
    if train == "qlora":
        return "s"
    if train in fx.PUSH_TRAINS:
        return "D"
    return "o"


def marker_size(marker: str) -> float:
    return {"o": MARKER_S, "s": MARKER_S * 0.8, "D": MARKER_S * 0.62}[marker]


def style_for(row: dict) -> dict:
    color = MODEL_COLORS.get(row.get("model"), OTHER_COLOR)
    filled = row.get("fmt") == "nvfp4"
    marker = marker_for(row)
    return dict(marker=marker, s=marker_size(marker),
                facecolors=color if filled else SURFACE,
                edgecolors=SURFACE if filled else color,
                linewidths=0.9 if filled else 1.7,
                color=color, option=bool(row.get("option")))


# --------------------------------------------------------------------------- geometry

def _x_limits(xs: Sequence[float], scale: str) -> tuple[float, float]:
    lo, hi = min(xs), max(xs)
    if scale == "log":
        lo, hi = max(lo, 1e-3), max(hi, 1e-3)
        span = math.log10(hi / lo) if hi > lo else 0.3
        pad = max(0.08 * span, 0.06)
        return lo / 10 ** (pad * 1.6), hi * 10 ** (pad * 1.1)
    if scale == "symlog2":
        top = max(hi, 1)
        return -0.45, top * 1.45
    span = hi - lo if hi > lo else max(1.0, abs(hi) * 0.2)
    return lo - 0.10 * span, hi + 0.08 * span


def _nice_log_ticks(lo: float, hi: float) -> list[float]:
    ticks = []
    for e in range(math.floor(math.log10(max(lo, 1e-3))) - 1, math.ceil(math.log10(hi)) + 1):
        for m in (1, 2, 3, 5):
            t = m * 10 ** e
            if lo <= t <= hi:
                ticks.append(t)
    return ticks


def _configure_x(ax, scale: str, lo: float, hi: float) -> None:
    ax.set_xlim(lo, hi)
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    if scale == "log":
        ax.set_xscale("log")
        ticks = _nice_log_ticks(lo, hi)
        if len(ticks) > 9:
            ticks = [t for t in ticks if str(t).lstrip("0.")[:1] in ("1", "3")]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(fmt)
    elif scale == "symlog2":
        ax.set_xscale("symlog", base=2, linthresh=1, linscale=0.6)
        ticks = [0] + [2 ** e for e in range(0, 12) if 2 ** e <= hi]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(fmt)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
        ax.xaxis.set_major_formatter(fmt)


def staircase(points: Sequence[tuple[float, float]], higher_x_better: bool) -> list[tuple[float, float]]:
    """Monotone Pareto staircase through ``points`` (x, score), best x first.

    Points below the running best score (frontier members kept by a tie band) are
    skipped by the line; they stay on the frontier and keep their bold label.
    """
    pts = sorted(points, key=lambda p: (-p[0] if higher_x_better else p[0], -p[1]))
    env: list[tuple[float, float]] = []
    for x, y in pts:
        if not env or y > env[-1][1]:
            env.append((x, y))
    path: list[tuple[float, float]] = []
    for idx, (x, y) in enumerate(env):
        if idx:
            path.append((x, env[idx - 1][1]))
        path.append((x, y))
    return path


# --------------------------------------------------------------------------- labels

def _overlap(a: tuple, b: tuple) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def _box_dist(box: tuple, x: float, y: float) -> float:
    dx = max(box[0] - x, 0.0, x - box[2])
    dy = max(box[1] - y, 0.0, y - box[3])
    return math.hypot(dx, dy)


def _outside(box: tuple, frame: tuple) -> float:
    inner = _overlap(box, frame)
    return (box[2] - box[0]) * (box[3] - box[1]) - inner


def place_labels(points_px: Sequence[tuple[float, float]], sizes_px: Sequence[tuple[float, float]],
                 order: Sequence[int], radii_px: Sequence[float], frame: tuple,
                 obstacles: Sequence[tuple] = (), segments: Sequence[tuple] = ()) -> list[tuple[float, float, float]]:
    """Greedy label placement around each point, highest priority first.

    Tries positions on rings of growing distance in 12 directions around each marker
    (``radii_px``: the marker's own radius, including any option or deployed ring) and
    keeps the cheapest: overlap with labels already placed, other markers, fixed
    obstacles and the frontier lines, area outside the plot, then distance and a
    preference for labels level with their marker. The first ring with a clean spot
    wins. Returns (center_x, center_y, distance_pt) per label.
    """
    angles = [0, 180, 35, -35, 145, -145, 90, -90, 60, -60, 120, -120]
    rings = [2.0, 7.0, 15.0, 26.0, 40.0, 58.0, 80.0, 105.0, 135.0]
    scale = DPI / 72.0
    markers = [(x - r, y - r, x + r, y + r) for (x, y), r in zip(points_px, radii_px)]
    placed: list[tuple] = []
    leaders: list[tuple[float, float]] = []  # sample points along leader lines already drawn
    result: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * len(points_px)
    for i in order:
        px, py = points_px[i]
        w, h = sizes_px[i]
        best = None
        for r_pt in rings:
            r = radii_px[i] + r_pt * scale
            for a in angles:
                c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
                cx = px + r * c + (w / 2) * (np.sign(c) if abs(c) > 0.2 else 0)
                cy = py + r * s + (h / 2) * (np.sign(s) if abs(s) > 0.2 else 0)
                box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                on_label = sum(_overlap(box, b) for b in placed)
                clash = (40 * on_label
                         + 25 * sum(_overlap(box, m) for j, m in enumerate(markers) if j != i)
                         + 25 * sum(_overlap(box, o) for o in obstacles)
                         + 8 * sum(_overlap(box, sg) for sg in segments)
                         + 60 * _outside(box, frame)
                         + 0.3 * w * h * sum(box[0] <= qx <= box[2] and box[1] <= qy <= box[3]
                                             for qx, qy in leaders))
                if r_pt <= 3:  # no leader line: the label must sit nearer its own marker
                    own = _box_dist(box, px, py)
                    if any(_box_dist(box, qx, qy) < own + 0.5 * radii_px[j]
                           for j, (qx, qy) in enumerate(points_px) if j != i):
                        clash += 0.5 * w * h
                if r_pt > 3:  # leader line: keep it off other markers and labels
                    hits = 0
                    for t in np.linspace(0.15, 0.85, 8):
                        qx, qy = px + (cx - px) * t, py + (cy - py) * t
                        hits += sum(b[0] <= qx <= b[2] and b[1] <= qy <= b[3]
                                    for j, b in enumerate(markers + placed) if j != i)
                    clash += hits * 0.5 * w * h
                base = (r_pt * scale) * h * 1.5 + (0.0 if a in (0, 180) else 0.6 * h * h)
                cost = (on_label > 0, clash + base)  # text on text loses to any clean spot
                if best is None or cost < best[0]:
                    best = (cost, clash, cx, cy, r_pt)
            if best[1] == 0:
                break
        _, _, cx, cy, r_pt = best
        placed.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        if r_pt > 3:
            leaders += [(px + (cx - px) * t, py + (cy - py) * t) for t in np.linspace(0.1, 0.9, 12)]
        result[i] = (cx, cy, r_pt)
    return result


def dodge(points_px: Sequence[tuple[float, float]], min_sep_px: float) -> list[tuple[float, float]]:
    """Spread markers that would sit on top of each other side by side (display px)."""
    out = [tuple(p) for p in points_px]
    groups: list[list[int]] = []
    for i, (x, y) in enumerate(points_px):
        for g in groups:
            gx, gy = points_px[g[0]]
            if abs(x - gx) < min_sep_px * 0.6 and abs(y - gy) < min_sep_px * 0.6:
                g.append(i)
                break
        else:
            groups.append([i])
    for g in groups:
        if len(g) < 2:
            continue
        cx = float(np.mean([points_px[i][0] for i in g]))
        for k, i in enumerate(sorted(g, key=lambda i: points_px[i][0])):
            out[i] = (cx + (k - (len(g) - 1) / 2) * min_sep_px, points_px[i][1])
    return out


# --------------------------------------------------------------------------- drawing

def _chart_members(an: fx.Analysis, spec: ChartSpec) -> list[int]:
    if spec.only_model:
        return [i for i, r in enumerate(an.rows) if r["model"] == spec.only_model]
    return list(range(len(an.rows)))


def top_k(an: fx.Analysis, spec: ChartSpec, k: int) -> tuple[list[int], dict[int, int]]:
    """Indices drawn on the chart (ranked) and the layers they were ranked by."""
    fr = fx.FRONTIERS[spec.frontier]
    layers = an.layers(spec.frontier, _chart_members(an, spec))
    sign = -1 if fr.higher_is_better else 1

    def key(i: int):
        r = an.rows[i]
        return (layers[i], -r["eval_score"], sign * r[fr.column], r["config_id"])

    ranked = sorted(layers, key=key)
    return ranked[:k], layers


def render(an: fx.Analysis, chart: str, k: int, out_dir: Path, *, sampling: str = "greedy") -> Path:
    spec = CHARTS[chart]
    fr = fx.FRONTIERS[spec.frontier]
    shown, layers = top_k(an, spec, k)
    rows = an.rows
    n_members = len(layers)

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor=SURFACE)
    ax = fig.add_axes(AX_RECT, facecolor=SURFACE)
    fig.text(AX_RECT[0], 0.962, spec.title, fontsize=13, fontweight="bold", color=INK,
             ha="left", va="center")
    n_q = sorted({r["n_questions"] for i, r in enumerate(rows) if i in layers and r["n_questions"]})
    nq_txt = f"{n_q[0]}" if len(n_q) == 1 else (f"{n_q[0]}–{n_q[-1]}" if n_q else "?")
    band = {"latency": "p90 within 5%", "memory": "memory within 5%",
            "capacity": "max students within 10%"}[spec.frontier]
    universe = "Ornith-9B configurations" if spec.only_model else "configurations"
    protocol = {"greedy": "temperature 0", "card": "model-card sampling; seeds averaged per question",
                "any": "recorded sampling"}[sampling]
    fig.text(AX_RECT[0], 0.925,
             f"{spec.question}  Top {len(shown)} of {n_members} {universe} by Pareto layer; "
             f"the frontier is computed over all {n_members}.",
             fontsize=9.2, color=INK_2, ha="left", va="center")
    fig.text(AX_RECT[0], 0.014,
             f"Eval set: {nq_txt} questions, {protocol}, 8 concurrent students.  Dominated = another "
             f"config beats it outside the tie band on one axis and ties or beats it on the other.\n"
             f"Ties: score difference inside its 95% paired-bootstrap interval; {band}.  "
             f"Layer 1 is the frontier; layer n is the frontier once layers 1..n-1 are removed.",
             fontsize=7.2, color=INK_3, ha="left", va="bottom", linespacing=1.5)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, width=0.6)
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(X_LABELS[spec.frontier], fontsize=9, color=INK_2, labelpad=6)
    ax.set_ylabel("Eval score   ↑ better", fontsize=9, color=INK_2, labelpad=6)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))

    if not shown:
        ax.text(0.5, 0.5, f"No configurations with both an eval score and {fr.column} yet.",
                transform=ax.transAxes, ha="center", va="center", color=INK_2, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        return _save(fig, out_dir, chart, k)

    xcol = fr.column
    pts = {i: (float(rows[i][xcol]), float(rows[i]["eval_score"])) for i in layers}
    front = [pts[i] for i in layers if layers[i] == 1]
    ref_path: list[tuple[float, float]] = []
    ref_pts: list[tuple[float, float]] = []
    if spec.reference_model:
        ref_members = [i for i, r in enumerate(rows) if r["model"] == spec.reference_model]
        ref_layers = an.layers(spec.frontier, ref_members)
        ref_pts = [(float(rows[i][xcol]), float(rows[i]["eval_score"]))
                   for i, l in ref_layers.items() if l == 1]
        ref_path = staircase(ref_pts, fr.higher_is_better)

    xs = [pts[i][0] for i in shown] + [p[0] for p in front] + [p[0] for p in ref_pts]
    ys = [pts[i][1] for i in shown] + [p[1] for p in front] + [p[1] for p in ref_pts]
    target = an.latency_target_s if spec.frontier == "latency" else None
    if target is not None:
        xs.append(target)
    x_lo, x_hi = _x_limits(xs, spec.xscale)
    _configure_x(ax, spec.xscale, x_lo, x_hi)
    y_lo, y_hi = min(ys), max(ys)
    y_pad = max(0.035, 0.08 * (y_hi - y_lo))
    ax.set_ylim(max(-0.02, y_lo - y_pad), min(1.04, y_hi + y_pad * 1.3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))

    # Frontier staircase (extends to the plot edge past its most accurate point).
    edge = x_lo if fr.higher_is_better else x_hi
    path = staircase(front, fr.higher_is_better)
    if path:
        path = path + [(edge, path[-1][1])]
        ax.plot(*zip(*path), color=FRONTIER_INK, lw=1.3, zorder=2, solid_capstyle="round",
                alpha=0.85)
    rp: list[tuple[float, float]] = []
    if ref_path:
        rp = ref_path + [(edge, ref_path[-1][1])]
        rc = MODEL_COLORS.get(spec.reference_model, OTHER_COLOR)
        ax.plot(*zip(*rp), color=rc, lw=1.4, ls=(0, (5, 3)), zorder=1.8, alpha=0.9)
        ax.scatter(*zip(*ref_pts), s=16, color=rc, zorder=1.9, linewidths=0)
    has_target = target is not None and x_lo < target < x_hi
    if has_target:
        ax.axvline(target, color=INK_3, lw=0.9, ls=(0, (1.5, 2.5)), zorder=1.5)
        ax.text(target, 1.0, f" target {target:g} s", transform=ax.get_xaxis_transform(),
                color=INK_2, fontsize=7.2, ha="left", va="top")

    # Markers: identical points are spread side by side so none hides another.
    to_px = ax.transData.transform
    from_px = ax.transData.inverted().transform
    diam_px = math.sqrt(MARKER_S) * DPI / 72
    pts_px = dodge([tuple(to_px(pts[i])) for i in shown], diam_px * 1.05)
    draw = {i: tuple(from_px(pts_px[j])) for j, i in enumerate(shown)}
    radii_pt = []
    for i in shown:
        st = style_for(rows[i])
        x, y = draw[i]
        r_pt = math.sqrt(st["s"]) / 2
        ax.scatter([x], [y], s=st["s"], marker=st["marker"], facecolors=st["facecolors"],
                   edgecolors=st["edgecolors"], linewidths=st["linewidths"], zorder=4)
        if st["option"]:
            ax.scatter([x], [y], s=st["s"] * 2.6, marker=st["marker"], facecolors="none",
                       edgecolors=_darker(st["color"], 0.1), linewidths=1.0,
                       linestyles=(0, (2.2, 1.6)), zorder=3.9)
            r_pt = math.sqrt(st["s"] * 2.6) / 2 * (1.25 if st["marker"] == "D" else 1.0)
        if i == an.deployed:
            ax.scatter([x], [y], s=MARKER_S * 4.6, marker="o", facecolors="none", edgecolors=INK,
                       linewidths=1.3, zorder=3.8)
            r_pt = max(r_pt, math.sqrt(MARKER_S * 4.6) / 2)
        radii_pt.append(r_pt + 0.8)

    # Labels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    sizes, texts = [], []
    pad = 2.0 * DPI / 72
    for i in shown:
        bold = layers[i] == 1
        label = rows[i]["config_id"] + ("  (deployed)" if i == an.deployed else "")
        t = ax.text(0, 0, label, fontsize=LABEL_FS, fontweight="bold" if bold else "normal")
        bb = t.get_window_extent(renderer)
        t.remove()
        sizes.append((bb.width + 2 * pad, bb.height + pad))
        texts.append((label, bold))
    frame = tuple(ax.get_window_extent(renderer).extents)
    order = sorted(range(len(shown)), key=lambda j: (layers[shown[j]], -pts[shown[j]][1]))
    segs = []  # frontier and reference lines as thin obstacles
    for line in (path, rp):
        lpx = [to_px(q) for q in line]
        for (x0, y0), (x1, y1) in zip(lpx, lpx[1:]):
            segs.append((min(x0, x1) - 2, min(y0, y1) - 2, max(x0, x1) + 2, max(y0, y1) + 2))
    fixed = ()
    if has_target:
        tx = to_px((target, 1))[0]
        fixed = ((tx, frame[3] - 14 * DPI / 72, tx + 60 * DPI / 72, frame[3]),)
    inv = DPI / 72.0
    placed = place_labels(pts_px, sizes, order, [r * inv for r in radii_pt], frame, fixed, segs)
    for j, i in enumerate(shown):
        cx, cy, dist_pt = placed[j]
        px, py = pts_px[j]
        label, bold = texts[j]
        arrow = None
        if dist_pt > 3:
            arrow = dict(arrowstyle="-", color=INK_3, lw=0.6, shrinkA=0, shrinkB=radii_pt[j])
        ax.annotate(label, xy=draw[i], xytext=((cx - px) / inv, (cy - py) / inv),
                    textcoords="offset points", ha="center", va="center", fontsize=LABEL_FS,
                    fontweight="bold" if bold else "normal", color=INK if bold else INK_2,
                    zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none", alpha=0.85),
                    arrowprops=arrow, annotation_clip=False)

    _legend(fig, ax, an, spec, [rows[i] for i in shown], bool(ref_path), has_target,
            an.deployed is not None and an.deployed in shown)
    return _save(fig, out_dir, chart, k)


def _legend(fig, ax, an, spec, shown_rows, has_ref, has_target, has_deployed) -> None:
    def header(text):
        return Line2D([], [], ls="none", label=text)

    grey = "#6f6f6a"
    handles = [header("Model")]
    models = [m for m in MODEL_COLORS if any(r["model"] == m for r in shown_rows)]
    models += sorted({r["model"] for r in shown_rows if r["model"] not in MODEL_COLORS and r["model"]})
    for m in models:
        handles.append(Line2D([], [], ls="none", marker="o", ms=7.5,
                              mfc=MODEL_COLORS.get(m, OTHER_COLOR), mec=SURFACE,
                              label=MODEL_NAMES.get(m, m)))
    handles += [header("Weights"),
                Line2D([], [], ls="none", marker="o", ms=7.5, mfc=grey, mec=SURFACE, label="NVFP4 (filled)"),
                Line2D([], [], ls="none", marker="o", ms=7, mfc=SURFACE, mec=grey, mew=1.6,
                       label="bf16 (hollow)"),
                header("Training"),
                Line2D([], [], ls="none", marker="o", ms=7, mfc=SURFACE, mec=grey, mew=1.4, label="None"),
                Line2D([], [], ls="none", marker="s", ms=6.3, mfc=SURFACE, mec=grey, mew=1.4, label="QLoRA"),
                Line2D([], [], ls="none", marker="D", ms=5.6, mfc=SURFACE, mec=grey, mew=1.4,
                       label="Push checkpoint"),
                header("Serving option"),
                ax.scatter([], [], s=MARKER_S * 2.2, marker="o", facecolors="none", edgecolors=grey,
                           linewidths=1.0, linestyles=(0, (2.2, 1.6)),
                           label="Dashed ring: tools, cap8k, bo3"),
                header("Lines")]
    handles.append(Line2D([], [], color=FRONTIER_INK, lw=1.3, label="Pareto frontier (bold labels)"))
    if has_ref:
        handles.append(Line2D([], [], color=MODEL_COLORS.get(spec.reference_model, OTHER_COLOR),
                              lw=1.4, ls=(0, (5, 3)), marker="o", ms=3,
                              label="Swift-27B latency frontier"))
    if has_target:
        handles.append(Line2D([], [], color=INK_3, lw=0.9, ls=(0, (1.5, 2.5)),
                              label=f"p90 latency target ({an.latency_target_s:g} s)"))
    if has_deployed:
        handles.append(Line2D([], [], ls="none", marker="o", ms=13, mfc="none", mec=INK, mew=1.3,
                              label="Deployed configuration"))
    leg = fig.legend(handles=handles, loc="upper left",
                     bbox_to_anchor=(AX_RECT[0] + AX_RECT[2] + 0.02, AX_RECT[1] + AX_RECT[3]),
                     frameon=False, fontsize=8, handlelength=2.2, handletextpad=0.7,
                     labelspacing=0.55, borderaxespad=0.0)
    for text, h in zip(leg.get_texts(), handles):
        if isinstance(h, Line2D) and h.get_marker() in (None, "None", "none", "") \
                and h.get_linestyle() in ("None", "none", "") :
            text.set_fontweight("bold")
            text.set_color(INK)
            text.set_position((-36, 0))
        else:
            text.set_color(INK_2)


def _save(fig, out_dir: Path, chart: str, k: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{chart}_top{k}.png"
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Draw the sweep's Pareto charts.")
    ap.add_argument("--results", default="results", help="results directory (default: results)")
    ap.add_argument("--top-k", type=int, default=15, help="configurations drawn per chart")
    ap.add_argument("--chart", default="all", choices=[*CHARTS, "all"])
    ap.add_argument("--out", default=None, help="output directory (default: <results>/../charts)")
    ap.add_argument("--latency-target", type=float, default=fx.DEFAULT_LATENCY_TARGET_S)
    ap.add_argument("--sampling", choices=("greedy", "card", "any"), default="greedy",
                    help="which eval runs to use (default greedy = the temperature-0 grid)")
    args = ap.parse_args(argv)
    results = Path(args.results)
    out_dir = Path(args.out) if args.out else results.resolve().parent / "charts"
    an = fx.analyse(results, args.latency_target, sampling=args.sampling)
    for chart in (CHARTS if args.chart == "all" else [args.chart]):
        print(render(an, chart, args.top_k, out_dir, sampling=args.sampling))
    return 0


if __name__ == "__main__":
    sys.exit(main())
