"""Perform a manual cut at an arbitrary finite angle and export its geometry."""
from __future__ import annotations

import argparse
from pathlib import Path
import math

import numpy as np
from shapely.geometry import Polygon

from evaluate import audit_partition, block_geometry
from geometry import cut_polygon, is_quadrilateral, normalize_cut_angle, normalize_polygon
from protocol import ROOT, read_json, write_json


def example():
    """Rotated L where a diagonal splits it into two quads in one step."""
    corners = np.array([(0, 0), (4, 0), (4, 2), (1, 2), (1, 4), (0, 4)])
    diagonal = 0.75 * (corners @ np.array(((1, 1), (-1, 1)))) + [3, 0]
    return normalize_polygon(Polygon(diagonal)), tuple(diagonal[3].tolist())


def plot_cut(path, polygon, vertex, angle, parts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Patch

    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.4), layout="constrained")
    minx, miny, maxx, maxy = polygon.bounds
    padding = max(maxx - minx, maxy - miny) * 0.13
    for ax, title in zip(axes, ("Input polygon", f"Cut at {angle:g}°", "Result"), strict=True):
        ax.set(title=title, aspect="equal", xlim=(minx - padding, maxx + padding),
               ylim=(miny - padding, maxy + padding))
        ax.set_axis_off()
    for ax in axes[:2]:
        ax.add_patch(Patch(polygon.exterior.coords, facecolor="#DBE8EF", edgecolor="#395871", lw=1.5))
    angle_rad = math.radians(angle)
    direction = np.array((math.cos(angle_rad), math.sin(angle_rad)))
    x, y = (np.array(vertex) + np.outer([-2, 2], direction) * max(maxx - minx, maxy - miny)).T
    axes[1].plot(x, y, "--", color="#B84F13", lw=1.5)
    axes[1].scatter(*vertex, color="#B84F13", s=30, zorder=3)
    colors = ("#C2D4E2", "#D2E2D8", "#E2DDD5", "#C6D9D8")
    for index, part in enumerate(parts):
        axes[2].add_patch(Patch(part.exterior.coords, facecolor=colors[index % len(colors)],
                                edgecolor="#395871", lw=1.5))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=320)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON ring or an object with a coordinates ring")
    parser.add_argument("--vertex", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--angle", type=float, default=45.0, help="Degrees counterclockwise from the X axis")
    parser.add_argument("--output", type=Path, default=ROOT / "results/oblique_demo.json")
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.input is not None:
        if args.vertex is None:
            parser.error("--input requires --vertex X Y")
        payload = read_json(args.input)
        shape = normalize_polygon(Polygon(payload["coordinates"] if isinstance(payload, dict) else payload))
        vertex = args.vertex
    else:
        shape, demo_vertex = example()
        vertex = args.vertex or demo_vertex
    angle = normalize_cut_angle(args.angle)
    parts = cut_polygon(shape, vertex, angle)
    error, overlap, valid = audit_partition(shape, parts, 1e-8)
    if not valid:
        raise RuntimeError("Cut does not conserve polygon coverage")
    output = dict(coordinates=list(shape.exterior.coords[:-1]), vertex=vertex, angle_degrees=angle,
                  cut_applied=len(parts) > 1, area_conservation_error=error, overlap_area_ratio=overlap,
                  parts=[block_geometry(part, "quadrilateral" if is_quadrilateral(part) else "polygon")
                         for part in parts])
    write_json(args.output, output)
    if args.plot is not None:
        plot_cut(args.plot, shape, vertex, angle, parts)
    print(f"{angle:g} degrees | {len(parts)} part(s) | coverage error {error:.3g} | overlap {overlap:.3g}")


if __name__ == "__main__":
    main()
