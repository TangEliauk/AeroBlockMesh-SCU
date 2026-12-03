"""Shared gray-blue style for geometric experiment figures."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1]
WORKSPACE = EXPERIMENT.parents[1]
INK = "#20374A"
BOUNDARY = "#3D5A6E"
ORTHOGONAL = "#536978"
OBLIQUE = "#1D5E8D"
PALE = "#EAF1F6"
TRANSLUCENT = "#F4F7FA"
DPI = 300


def figure_style(font_path=None):
    if font_path:
        font_manager.fontManager.addfont(font_path)
        family = font_manager.FontProperties(fname=font_path).get_name()
    else:
        installed = {font.name for font in font_manager.fontManager.ttflist}
        candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei")
        family = next((name for name in candidates if name in installed), None)
        if family is None:
            raise RuntimeError("Supply a Chinese TrueType font with --font-path.")
    return matplotlib.rc_context({
        "font.family": family,
        "font.size": 11,
        "text.color": INK,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "hatch.linewidth": 0.65,
    })


def draw_polygon(ax, vertices, color=PALE, edge=BOUNDARY, width=1.05, **kwargs):
    ax.add_patch(Polygon(vertices, closed=True, facecolor=color, edgecolor=edge,
                         linewidth=width, **kwargs))


def set_geometry_view(ax, coordinates, padding=0.07):
    points = np.asarray(coordinates)
    low, high = points.min(axis=0), points.max(axis=0)
    # Square data limits keep the same scale across the panels of one case.
    center = (low + high) / 2
    half_width = max(high - low) * (0.5 + padding)
    ax.set(xlim=(center[0] - half_width, center[0] + half_width),
           ylim=(center[1] - half_width, center[1] + half_width), aspect="equal")
    ax.set_axis_off()


def update_manifest(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_record(path):
    path = path.resolve()
    return {
        "path": (path.relative_to(WORKSPACE).as_posix() if path.is_relative_to(WORKSPACE)
                 else path.as_posix()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def export(fig, output_dir, name):
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"{name}.{extension}", dpi=DPI)
    plt.close(fig)
