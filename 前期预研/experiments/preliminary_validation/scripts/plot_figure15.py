"""Plot an actual initial state from the constrained-triangulation environment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from geometry_figure_style import (
    BOUNDARY, EXPERIMENT, INK, OBLIQUE, ORTHOGONAL, PALE, WORKSPACE, draw_polygon,
    export, figure_style, set_geometry_view, source_record, update_manifest,
)
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from shapely.geometry import Polygon


FILENAME = "图15_典型几何构型及其图结构表征"
NODE_STYLES = (
    ("模型顶点", "s", OBLIQUE, 30),
    ("边界剖分点", "o", ORTHOGONAL, 22),
    ("内部剖分点", "^", INK, 27),
)


def record_state(dataset, implementation, shape_id=None):
    sys.path.insert(0, str(implementation))
    from environment import BlockDecompositionEnv
    from geometry import cut_polygon

    shapes = json.loads(dataset.read_text(encoding="utf-8-sig"))
    if shape_id:
        shape = next(row for row in shapes if row["id"] == shape_id)
    else:
        shape = min((row for row in shapes if row["rotation_degrees"] == 45 and row["reflex_count"]),
                    key=lambda row: (row["vertex_count"], row["id"]))
    env = BlockDecompositionEnv()
    state = env.reset(Polygon(shape["coordinates"]))
    if state is None:
        raise ValueError("The example geometry must require a cut.")
    vertices = state["tri_vertices"]
    graph = state["graph"]
    corners = state["model_vertices"]
    incoming = corners - np.roll(corners, 1, axis=0)
    outgoing = np.roll(corners, -1, axis=0) - corners
    signed_turn = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    reflex = np.flatnonzero(signed_turn < 0)
    corner_idx = int(reflex[0]) if len(reflex) else 0
    index = int(graph["model_vertex_indices"][corner_idx])
    return dict(
        dataset=source_record(dataset),
        implementation={name: source_record(implementation / name)
                        for name in ("environment.py", "geometry.py")},
        selection=("指定构型号" if shape_id else "最少顶点的 45° 斜置凹多边形，同数按构型号排序"),
        shape=shape, model_vertices=corners.tolist(), tri_vertices=vertices.tolist(),
        triangles=state["tri_triangles"].tolist(), edge_index=graph["edge_index"].tolist(),
        node_features=graph["node_features"].tolist(), observations=graph["observations"].tolist(),
        is_boundary=graph["is_boundary"].tolist(), is_model_vertex=graph["is_model_vertex"].tolist(),
        model_vertex_indices=graph["model_vertex_indices"].tolist(), highlighted_vertex=index,
        candidate_angles=[dict(angle=angle, action_index=action,
                               yielded_parts=len(cut_polygon(state["shape"], vertices[index], angle)))
                          for action, angle in enumerate(env.action_angles)],
    )


def plot(record, output_dir, font_path):
    with figure_style(font_path):
        fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.3))
        fig.subplots_adjust(left=0.031, right=0.969, bottom=0.265, top=0.84, wspace=0.17)
        corners = np.asarray(record["model_vertices"])
        vertices = np.asarray(record["tri_vertices"])
        nodes = np.asarray(record["is_model_vertex"])
        boundary = np.asarray(record["is_boundary"])
        edges = np.asarray(record["edge_index"]).T
        edges = edges[edges[:, 0] < edges[:, 1]]
        for ax, title in zip(axes, ("(a) 原始几何", "(b) 约束三角剖分",
                                    "(c) 图节点与边", "(d) 候选切分方向"), strict=True):
            draw_polygon(ax, corners)
            set_geometry_view(ax, corners, padding=0.15)
            ax.set_title(title, fontsize=12, pad=9)
        axes[0].scatter(*corners.T, marker="s", s=15, color=BOUNDARY, linewidths=0, zorder=4)
        for xys, label in (((0.19, 0.11), "x"), ((0.08, 0.22), "y")):
            axes[0].annotate("", xys, (0.08, 0.11), xycoords="axes fraction",
                             arrowprops={"arrowstyle": "->", "color": ORTHOGONAL, "lw": 0.8})
            axes[0].text(*xys, label, transform=axes[0].transAxes, va="bottom", fontsize=9)
        axes[1].triplot(*vertices.T, record["triangles"], color=ORTHOGONAL, linewidth=0.77)
        axes[2].add_collection(LineCollection(vertices[edges], colors=ORTHOGONAL, linewidths=0.73))
        legend = []
        for mask, (label, marker, color, size) in zip((nodes, boundary & ~nodes, ~boundary), NODE_STYLES, strict=True):
            axes[2].scatter(*vertices[mask].T, color=color, marker=marker, s=size, zorder=4,
                            edgecolors="white", linewidths=0.65)
            legend.append(Line2D([], [], marker=marker, color=color, ls="none", label=label, markersize=5))
        vertex = vertices[record["highlighted_vertex"]]
        extent = max(np.ptp(corners, axis=0))
        actual_angles = []
        for candidate in record["candidate_angles"]:
            angle = candidate["angle"]
            oblique = angle in (45, 135)
            direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
            line = vertex + np.outer((-2 * extent, 2 * extent), direction)
            axes[3].plot(*line.T, color=OBLIQUE if oblique else ORTHOGONAL,
                         ls=(0, (3, 2)) if oblique else "-", linewidth=1.15, alpha=0.88)
            if candidate["yielded_parts"] > 1:
                actual_angles.append(angle)
        axes[3].scatter(*vertex, marker="s", s=45, color=OBLIQUE, edgecolors="white", linewidths=0.8, zorder=4)
        legend.extend([
            Line2D([], [], color=ORTHOGONAL, label="0° / 90°", linewidth=1.25),
            Line2D([], [], color=OBLIQUE, ls=(0, (3, 2)), label="45° / 135°", linewidth=1.25),
        ])
        shape = record["shape"]
        counts = (f"{shape['id']} · {shape['rotation_degrees']}°斜置",
                  f"{len(record['triangles'])} 个三角形",
                  f"{len(vertices)} 个节点 · {len(edges)} 条邻接边",
                  "所示顶点可分割方向\n" + (" / ".join(f"{angle:g}°" for angle in sorted(actual_angles)) or "无"))
        for ax, label in zip(axes, counts, strict=True):
            ax.text(0.5, -0.07, label, transform=ax.transAxes, ha="center", va="top", fontsize=10)
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.028),
                   ncol=5, frameon=False, fontsize=10)
        export(fig, output_dir, FILENAME)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--implementation", type=Path, default=WORKSPACE / "DiPrete2023_Oblique/src")
    parser.add_argument("--shape-id")
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT / "figures")
    parser.add_argument("--data-output", type=Path, default=EXPERIMENT / "results/figure15_state.json")
    parser.add_argument("--font-path", type=Path)
    args = parser.parse_args()
    record = record_state(args.dataset, args.implementation, args.shape_id)
    plot(record, args.output_dir, args.font_path)
    update_manifest(args.data_output, record)


if __name__ == "__main__":
    main()
