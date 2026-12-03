"""Plot fixed-budget, no-fallback Baseline and Ours traces on the same held-out polygons."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

from geometry_figure_style import (
    BOUNDARY, EXPERIMENT, INK, OBLIQUE, ORTHOGONAL, PALE, TRANSLUCENT, WORKSPACE,
    draw_polygon, export, figure_style, set_geometry_view, source_record, update_manifest,
)
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


FILENAME = "图17_典型几何构型自主斜切与分块效果对比"
ARMS = {"Baseline": (0, 90), "Ours": (0, 90, 45, 135)}
SEEDS = (42, 123, 2026)
LEVELS = {"simple": "简单", "medium": "中等", "complex": "复杂"}
REASONS = {"completed": "完整分块", "failed": "存在失败块", "max_steps_reached": "达到步数上限"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rollouts(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["shape_id"]: row for row in csv.DictReader(stream)}


def initial_cases(shapes):
    base = [row for row in shapes if row["rotation_degrees"] == 0]
    simple = min((row for row in base if row["complexity"] == "simple"),
                 key=lambda row: (row["vertex_count"], row["id"]))
    rotated = next(row for row in shapes if row["family_id"] == simple["family_id"] and row["rotation_degrees"] == 45)
    medium = min((row for row in base if row["complexity"] == "medium"),
                 key=lambda row: (-row["reflex_count"], row["id"]))
    complex_shape = min((row for row in base if row["complexity"] == "complex"),
                        key=lambda row: (-row["reflex_count"], row["id"]))
    return list(zip((simple, rotated, medium, complex_shape),
                    ("基础直边几何", "同族 45°斜置几何", "中等凹多边形", "复杂多边形"), strict=True))


@lru_cache(maxsize=12)
def shard(root, arm, seed, dataset_sha256, episode):
    directory = root / arm / f"seed_{seed}"
    provenance_file = directory / "provenance.json"
    provenance = read_json(provenance_file)
    if (provenance["arm"] != arm or provenance["seed"] != seed
            or provenance["checkpoint_episode"] != episode
            or tuple(provenance["action_angles"]) != ARMS[arm]
            or provenance["manual_rule_fallback"] is not False
            or provenance["holdout_sha256"] != dataset_sha256):
        raise ValueError(f"Unexpected comparison provenance: {provenance_file}")
    return directory, read_rollouts(directory / "rollouts.csv"), source_record(provenance_file)


def checked_pair(root, seed, shape, dataset_sha256, episode):
    result = {}
    for arm, angles in ARMS.items():
        directory, rollouts, provenance = shard(root, arm, seed, dataset_sha256, episode)
        path = directory / "history" / f"{shape['id']}.json"
        entry = read_json(path)
        metrics = entry["metrics"]
        if (entry["shape"] != shape or metrics["arm"] != arm or metrics["random_seed"] != seed
                or metrics["method"] != "SAC" or metrics["fallback_count"] != 0
                or int(rollouts[shape["id"]]["success"]) != metrics["success"]
                or len(entry["events"]) != metrics["total_steps"]
                or any(event["fallback"] or event["executed_angle_degrees"] not in angles
                       for event in entry["events"])):
            raise ValueError(f"Unexpected paired trace metadata: {path}")
        result[arm] = dict(entry, source=source_record(path), provenance=provenance)
    return result


def pick_cases(shapes, root, primary_seed, dataset_sha256, episode):
    selections = [(primary_seed, shape, label) for shape, label in initial_cases(shapes)]
    datasets = {shape["id"]: shape for shape in shapes}

    def metrics_for(arm, seed):
        return shard(root, arm, seed, dataset_sha256, episode)[1]

    def has_oblique(row):
        return int(row["valid_policy_diagonal_events"]) > 0

    ours = [metrics_for("Ours", seed)[shape["id"]] for seed, shape, _ in selections]
    outcomes = {int(metrics_for(arm, seed)[shape["id"]]["success"])
                for seed, shape, _ in selections for arm in ARMS}
    missing_outcomes = {0, 1} - outcomes
    needs_diagonal = not any(map(has_oblique, ours))
    existing = {(seed, shape["id"]) for seed, shape, _ in selections}
    ordered_seeds = (primary_seed, *(seed for seed in SEEDS if seed != primary_seed))
    for seed in ordered_seeds:
        if not missing_outcomes and not needs_diagonal:
            break
        try:
            seed_rows = {arm: metrics_for(arm, seed) for arm in ARMS}
        except FileNotFoundError:
            continue
        for shape_id in sorted(datasets):
            if (seed, shape_id) in existing:
                continue
            observed = {int(rollouts[shape_id]["success"]) for rollouts in seed_rows.values()}
            diagonal = has_oblique(seed_rows["Ours"][shape_id])
            covers = missing_outcomes & observed
            reasons = []
            if covers:
                reasons.extend("成功" if status else "失败" for status in sorted(covers))
                missing_outcomes -= covers
            if needs_diagonal and diagonal:
                reasons.append("有效斜切")
                needs_diagonal = False
            if reasons:
                selections.append((seed, datasets[shape_id], "补充案例 · " + " / ".join(reasons)))
            if not missing_outcomes and not needs_diagonal:
                break
    return selections, sorted(missing_outcomes), needs_diagonal


def ring(points):
    points = tuple(map(tuple, points))
    start = min(range(len(points)), key=points.__getitem__)
    ordered = points[start:] + points[:start]
    return min(ordered, ordered[:1] + ordered[:0:-1])


def cut_segments(event):
    """Identify shared child edges along the recorded action line."""
    if event["executed_invalid"]:
        return []
    # Exact integer angle vectors preserve the dyadic geometry and avoid
    # angle-dependent sin/cos rounding at vertices lying on the cut line.
    vectors = {0: (1, 0), 45: (1, 1), 90: (0, 1), 135: (-1, 1)}
    direction = np.array(vectors[event["executed_angle_degrees"]], dtype=float)
    normal = direction @ np.array([[0, 1], [-1, 0]])
    origin = np.asarray(event["executed_vertex"])
    tolerance = 1e-9 * max(np.ptp(event["active_coordinates"], axis=0).max(), 1)
    squared_length = direction @ direction
    intervals = []
    for part in event["new_parts"]:
        points = np.asarray(part["coordinates"]) - origin
        on_line = np.abs(points @ normal) <= tolerance
        offsets = points @ direction / squared_length
        pairs = zip(offsets, np.roll(offsets, -1), on_line & np.roll(on_line, -1), strict=True)
        intervals.append([sorted((a, b)) for a, b, on_segment in pairs if on_segment])
    crossings = []
    for a, b in combinations(intervals, 2):
        for first in a:
            for second in b:
                lo, hi = max(first[0], second[0]), min(first[1], second[1])
                if hi - lo > tolerance:
                    crossings.append((lo, hi))
    merged = []
    for lo, hi in sorted(crossings):
        if merged and lo <= merged[-1][1] + tolerance:
            merged[-1][1] = max(hi, merged[-1][1])
        else:
            merged.append([lo, hi])
    if not merged:
        raise ValueError(f"Recorded effective cut has no common child edge at step {event['step']}.")
    return [(origin + np.outer(interval, direction)).tolist() for interval in merged]


def replay(entry):
    original = entry["shape"]["coordinates"]
    active = {ring(original): {"coordinates": original}}
    cuts = []
    valid = [event for event in entry["events"] if not event["executed_invalid"]]
    key = next((event for event in valid if event["executed_angle_degrees"] in (45, 135)), None)
    if key is None and valid:
        key = valid[0]
    evolution = {"blocks": list(active.values()), "step": None, "visible_cuts": []}
    for event in valid:
        parent = event["active_coordinates"]
        del active[ring(parent)]
        for part in event["new_parts"]:
            active[ring(part["coordinates"])] = part
        cut = {"step": event["step"], "angle": event["executed_angle_degrees"],
               "segments": cut_segments(event)}
        cuts.append(cut)
        if event is key:
            evolution = {"blocks": list(active.values()), "step": cut["step"], "angle": cut["angle"],
                         "visible_cuts": cuts.copy(), "parent": parent, "new_parts": event["new_parts"],
                         "vertex": event["executed_vertex"]}
    block_counts = Counter(block["status"] for block in entry["final_blocks"])
    metrics = entry["metrics"]
    if (set(active) != {ring(block["coordinates"]) for block in entry["final_blocks"]}
            or len(cuts) != metrics["valid_cuts"]
            or block_counts["quadrilateral"] != metrics["number_of_quadrilateral_blocks"]):
        raise ValueError(f"Trace replay differs from final output: {entry['source']['path']}")
    return cuts, evolution


def draw_trace(ax, cuts, *, emphasize_last=False):
    for oblique in (False, True):
        selected = [segment for cut in cuts for segment in cut["segments"]
                    if (cut["angle"] in (45, 135)) == oblique]
        if selected:
            ax.add_collection(LineCollection(selected, colors=OBLIQUE if oblique else ORTHOGONAL,
                                             linewidths=0.85, linestyles=(0, (2.8, 1.65)) if oblique else "-",
                                             zorder=3))
    if emphasize_last and cuts:
        last = cuts[-1]
        oblique = last["angle"] in (45, 135)
        ax.add_collection(LineCollection(last["segments"], colors=OBLIQUE if oblique else ORTHOGONAL,
                                         linewidths=1.6, linestyles=(0, (2.8, 1.65)) if oblique else "-",
                                         zorder=5))


def result_caption(metrics):
    status = REASONS.get(metrics["termination_reason"], metrics["termination_reason"])
    count = f"{metrics['number_of_quadrilateral_blocks']}/{metrics['number_of_blocks']} 个四边形"
    if metrics["success"]:
        return f"成功 · {count}\n{metrics['total_steps']} 步"
    if not metrics["partition_valid"]:
        status = "几何校验未通过"
    return f"失败 · {count}\n{status}"


def draw_result(ax, coords, result):
    for block in result["final_blocks"]:
        quad = block["status"] == "quadrilateral"
        draw_polygon(ax, block["coordinates"], color=PALE if quad else TRANSLUCENT,
                     edge="none" if quad else "#8A9AA6", width=0, hatch=None if quad else "///")
    draw_trace(ax, result["cuts"])
    draw_polygon(ax, coords, color="none", width=1.07, zorder=4)
    return result_caption(result["metrics"])


def draw_evolution(ax, coords, evolution):
    draw_polygon(ax, coords, color=TRANSLUCENT)
    if evolution["step"] is None:
        return "没有有效切分"
    for child in evolution["new_parts"]:
        draw_polygon(ax, child["coordinates"], color=PALE, edge="none", width=0)
    draw_trace(ax, evolution["visible_cuts"], emphasize_last=True)
    draw_polygon(ax, evolution["parent"], color="none", edge=ORTHOGONAL, width=0.85, linestyle=":", zorder=4)
    ax.scatter(*evolution["vertex"], color=OBLIQUE, marker="s", s=18,
               edgecolors="white", linewidths=0.6, zorder=6)
    return f"第 {evolution['step']} 步 · {evolution['angle']:g}°\n该步产生 {len(evolution['new_parts'])} 个子块"


def plot(rows, output_dir, font_path, episode):
    with figure_style(font_path):
        nrows = len(rows)
        height = nrows * 2.0 + 1.08
        fig, axes = plt.subplots(nrows, 4, figsize=(9.6, height), squeeze=False)
        fig.subplots_adjust(left=0.035, right=0.965, bottom=1.21 / height,
                            top=1 - 0.75 / height, wspace=0.16, hspace=0.50)
        for ax, title in zip(axes[0], ("原始几何", "Baseline 分块", "Ours 分块", "Ours 关键步骤"), strict=True):
            ax.set_title(title, fontsize=13, pad=10)
        for row, case in zip(axes, rows, strict=True):
            coords = case["shape"]["coordinates"]
            for ax in row:
                set_geometry_view(ax, coords)
            draw_polygon(row[0], coords)
            shape = case["shape"]
            shape_description = f"{case['label']}\n{shape['id']} · 种子 {case['seed']}"
            captions = [shape_description]
            for ax, arm in zip(row[1:3], ARMS, strict=True):
                captions.append(draw_result(ax, coords, case[arm]))
            captions.append(draw_evolution(row[3], coords, case["Ours"]["evolution"]))
            for ax, label in zip(row, captions, strict=True):
                ax.text(0.5, -0.018, label, transform=ax.transAxes, ha="center", va="top", fontsize=10)
        legend = [Patch(facecolor=PALE, edgecolor=BOUNDARY, label="四边形"),
                  Patch(facecolor=TRANSLUCENT, edgecolor="#8A9AA6", hatch="///", label="非四边形"),
                  Line2D([], [], color=ORTHOGONAL, lw=1.1, label="横纵切分"),
                  Line2D([], [], color=OBLIQUE, ls=(0, (2.8, 1.65)), lw=1.2, label="斜向切分"),
                  Line2D([], [], color=OBLIQUE, marker="s", lw=0, markersize=4.5, label="切分顶点")]
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.43 / height),
                   ncol=5, frameon=False, fontsize=10)
        fig.text(0.5, 0.22 / height, f"第 {episode:,} 轮检查点 · 独立测试集 · 关闭人工规则回退",
                 ha="center", va="center", fontsize=9, color=INK)
        export(fig, output_dir, FILENAME)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=WORKSPACE / "DiPrete2023_Oblique/datasets/holdout/shapes.json")
    parser.add_argument("--results", type=Path, default=EXPERIMENT / "results/heldout")
    parser.add_argument("--episode", type=int, default=2000)
    parser.add_argument("--seed", choices=SEEDS, type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT / "figures")
    parser.add_argument("--data-output", type=Path, default=EXPERIMENT / "results/figure17_cases.json")
    parser.add_argument("--font-path", type=Path)
    args = parser.parse_args()
    shapes = read_json(args.dataset)
    dataset = source_record(args.dataset)
    cases, missing_outcomes, no_diagonal = pick_cases(shapes, args.results, args.seed, dataset["sha256"], args.episode)
    selected = []
    for seed, shape, label in cases:
        pair = checked_pair(args.results, seed, shape, dataset["sha256"], args.episode)
        for entry in pair.values():
            entry["cuts"], entry["evolution"] = replay(entry)
            del entry["shape"], entry["events"]
        selected.append(dict(shape=shape, seed=seed, label=label, **pair))
    plot(selected, args.output_dir, args.font_path, args.episode)
    update_manifest(args.data_output, dict(
        dataset=dataset, checkpoint_episode=args.episode, fallback=False, primary_seed=args.seed,
        selection=("先按几何选取四例：最少顶点的简单基础构型、对应斜置构型、"
                   "分别具有最多凹角的中等及复杂基础构型。同数按构型号排序。"
                   "如四例尚未涵盖成功、失败或 Ours 有效斜切，从主种子及其余种子按构型号补齐。"),
        evolution_selection="优先首个有效斜切，其次首个有效横纵切分，绘制该步切分后状态。",
        remaining_missing_outcomes=missing_outcomes, no_effective_oblique_example=no_diagonal,
        cases=selected,
    ))


if __name__ == "__main__":
    main()
