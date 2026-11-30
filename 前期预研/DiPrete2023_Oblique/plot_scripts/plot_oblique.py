"""Render the formal oblique-cut figures and complete paired-case atlases."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import batched
from math import cos, radians, sin
from pathlib import Path
from statistics import mean, stdev
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon as PatchPolygon
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from compare import FINAL_RESULTS, METHODS, RESULTS, ROOT, SLUGS, diagonal, read_csv, read_json, read_shapes, sha256, write_json
from report import chinese_font
from environment import geometry_state
from protocol import polygon_of

APP = ROOT / "figures/application"
SUP = ROOT / "figures/supplementary"
TRAINING = ROOT / "results/training_metrics.csv"
LABELS = dict(zip(METHODS, ("纯 SAC", "SAC + 规则回退"), strict=True))
LEVELS = {"simple": "简单", "medium": "中等", "complex": "复杂"}
BLUE, INK, MUTED, ORANGE, RULE_LINE = "#3C607C", "#243948", "#728697", "#C65318", "#75568A"
BLOCKS = ("#C5D7E3", "#D4E4DF", "#D3DDE9", "#E4DFD7", "#BACFD3", "#DCE5ED", "#E5E4D9")
DPI = 320
ATLAS = {
    "typical": (FINAL_RESULTS / "typical", "typical", "F08_典型几何", "典型构型 · 第 2,000 轮"),
    "final-holdout": (FINAL_RESULTS, "holdout", "F09a_新测试集_第2000轮", "新测试集 · 第 2,000 轮"),
    "best-holdout": (RESULTS, "holdout", "F09b_新测试集_验证最佳", "新测试集 · 验证最佳"),
    "best-original": (RESULTS, "test", "F09c_原测试集_验证最佳", "原测试集 · 验证最佳"),
}


def configure_style():
    font = chinese_font()
    plt.rcParams.update({"font.family": font, "font.size": 9.5, "axes.unicode_minus": False,
                         "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
                         "axes.edgecolor": "#9BAFBD", "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white",
                         "pdf.fonttype": 42, "svg.fonttype": "path", "hatch.linewidth": 0.7})
    return font


def export(fig, stem, formats=("png", "svg", "pdf")):
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=DPI)
    plt.close(fig)


def bounds(shapes):
    coordinates = np.concatenate([np.asarray(shape["coordinates"]) for shape in shapes])
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    padding = 0.07 * max(high - low)
    return (low[0] - padding, high[0] + padding), (low[1] - padding, high[1] + padding)


def geometry_axes(ax, limits, show_coordinates=False):
    ax.set(xlim=limits[0], ylim=limits[1], aspect="equal")
    if show_coordinates:
        ax.locator_params(nbins=4)
        ax.tick_params(length=2, labelsize=7)
    else:
        ax.set_axis_off()


def patch(ax, points, color="#E4EDF2", edge=BLUE, linewidth=0.85, hatch=None):
    ax.add_patch(PatchPolygon(points, closed=True, facecolor=color, edgecolor=edge,
                              linewidth=linewidth, hatch=hatch))


def draw_blocks(ax, blocks):
    for index, block in enumerate(blocks):
        color, edge, hatch = {
            "failed": ("#F4DEDA", "#9C3D35", "///"),
            "remaining": ("#EFEAE0", "#7D6236", "xx"),
        }.get(block.get("status"), (BLOCKS[index % len(BLOCKS)], BLUE, None))
        patch(ax, block["coordinates"], color, edge, hatch=hatch)


def state_legend(fig, *, actions=False):
    items = [Patch(facecolor=BLOCKS[0], edgecolor=BLUE, label="已得到的四边形"),
             Patch(facecolor="#F4DEDA", edgecolor="#9C3D35", hatch="///", label="失败块"),
             Patch(facecolor="#EFEAE0", edgecolor="#7D6236", hatch="xx", label="剩余块")]
    if actions:
        items[0].set_label("分块")
        items += [Line2D([], [], color=ORANGE, ls="--", marker="o", label="策略动作"),
                  Line2D([], [], color=RULE_LINE, ls="-.", marker="D", label="规则替换")]
    fig.legend(handles=items, loc="outside lower center", ncol=len(items), frameon=False, fontsize=8)


def caption(ax, text, *, color=INK):
    ax.text(0.5, -0.02, text, transform=ax.transAxes, ha="center", va="top", color=color, fontsize=8)


def result_caption(metrics):
    count = f"{metrics['number_of_quadrilateral_blocks']}/{metrics['number_of_blocks']} 四边形"
    if metrics["success"]:
        return f"{count} · 成功"
    return f"{count} · {metrics['number_of_failed_blocks']} 失败 / {metrics['number_of_remaining_blocks']} 剩余"


@lru_cache(maxsize=48)
def history(root, split, seed, slug, shape_id):
    path = root / "history" / split / f"seed_{seed}" / slug / f"{shape_id}.json"
    entry = read_json(path)
    metrics = entry["metrics"]
    if entry["shape"]["id"] != shape_id or metrics["random_seed"] != int(seed):
        raise ValueError(f"Trace metadata differs from its path: {path}")
    return entry


def f01(shapes):
    subset = [next(shape for shape in shapes if shape["rotation_degrees"] == 45 and shape["complexity"] == level)
              for level in LEVELS]
    fig, axes = plt.subplots(3, 3, figsize=(8.3, 8.6), layout="constrained")
    limits = bounds(subset)
    for row, shape in zip(axes, subset, strict=True):
        state = geometry_state(polygon_of(shape), None)
        vertices, graph = state["tri_vertices"], state["graph"]
        for ax in row:
            geometry_axes(ax, limits, True)
            patch(ax, shape["coordinates"])
        row[0].set_ylabel(f"{LEVELS[shape['complexity']]} · {shape['id']}\n{shape['reflex_count']} 个凹角")
        row[1].triplot(vertices[:, 0], vertices[:, 1], state["tri_triangles"], color=MUTED, linewidth=0.62)
        edges = graph["edge_index"].T
        edges = edges[edges[:, 0] < edges[:, 1]]
        row[2].add_collection(LineCollection(vertices[edges], colors="#A6B8C3", linewidths=0.65))
        for mask, marker, color, size in (
                (graph["is_model_vertex"], "s", BLUE, 17),
                (graph["is_boundary"] & ~graph["is_model_vertex"], "o", "#829AA9", 12),
                (~graph["is_boundary"], "^", INK, 20)):
            row[2].scatter(*vertices[mask].T, c=color, marker=marker, s=size,
                           zorder=4, linewidths=0.45, edgecolors="white")
    for ax, title in zip(axes[0], ("45° 斜置构型", "约束三角剖分", "图节点与边"), strict=True):
        ax.set_title(title)
    legend = [Line2D([], [], marker=marker, linestyle="none", color=color, label=label)
              for marker, color, label in (("s", BLUE, "模型顶点"), ("o", "#829AA9", "边界剖分点"),
                                            ("^", INK, "内部剖分点"))]
    fig.legend(handles=legend, loc="outside lower center", ncol=3, frameon=False)
    export(fig, APP / "F01_斜置几何与图表征")
    return [row["id"] for row in subset]


def example_cases(cases, pairs):
    pure = [row for row in cases if row["method"] == METHODS[0] and row["success"] == "1"
            and int(row["valid_policy_diagonal_events"]) > 0]
    examples = []
    for level in ("simple", "medium"):
        options = [row for row in pure if row["complexity"] == level]
        choice = min(options, key=lambda row: (row["rotation_degrees"] != "45", int(row["random_seed"]), row["shape_id"]))
        examples.append((choice["random_seed"], choice["shape_id"], SLUGS[0]))
    rescued = next(row for row in pairs if row["success_delta"] == "1" and
                   int(row["fallback_valid_rule_diagonal_events"]) > 0)
    examples.append((rescued["random_seed"], rescued["shape_id"], SLUGS[1]))
    return examples


def state_before_after(entry, selected):
    def ring(points):
        return tuple(map(tuple, points))

    original = entry["shape"]["coordinates"]
    active = {ring(original): {"coordinates": original}}
    before = after = None
    for event in entry["events"]:
        if event is selected:
            before = list(active.values())
        if event["new_parts"]:
            active.pop(ring(event["active_coordinates"]))
            active.update((ring(part["coordinates"]), part) for part in event["new_parts"])
        if event is selected:
            after = list(active.values())
    if set(active) != {ring(block["coordinates"]) for block in entry["final_blocks"]}:
        raise ValueError("The selected trace does not replay to its recorded final partition")
    return before, after


def action(ax, event, limits):
    fallback = event["fallback"]
    color = RULE_LINE if fallback else ORANGE
    vertex = np.array(event["executed_vertex"])
    degrees = event["executed_angle_degrees"]
    angle = radians(degrees)
    direction = np.array([cos(angle), sin(angle)])
    length = max(high - low for low, high in limits) * 2
    line = vertex + np.outer((-length, length), direction)
    patch(ax, event["active_coordinates"], "none", edge=INK, linewidth=1.3)
    ax.plot(*line.T, ls="-." if fallback else "--", color=color, linewidth=1.2)
    ax.scatter(*vertex, color=color, marker="D" if fallback else "o", s=27,
               zorder=5, edgecolor="white", linewidth=0.55)
    caption(ax, f"第 {event['step']} 步 · {degrees:g}° · {'规则替换' if fallback else '策略提议'}", color=color)


def f02(examples):
    records = [history(FINAL_RESULTS, "holdout", seed, slug, shape_id) for seed, shape_id, slug in examples]
    limits = bounds([entry["shape"] for entry in records])
    fig, axes = plt.subplots(3, 4, figsize=(10.8, 8.2), layout="constrained")
    for row, entry, (seed, shape_id, slug) in zip(axes, records, examples, strict=True):
        event = next(event for event in entry["events"]
                     if diagonal(event["executed_angle_degrees"]) and not event["executed_invalid"]
                     and event["fallback"] == (slug == SLUGS[1]))
        before, after = state_before_after(entry, event)
        for ax in row:
            geometry_axes(ax, limits)
        patch(row[0], entry["shape"]["coordinates"])
        caption(row[0], f"{LEVELS[entry['shape']['complexity']]} · {shape_id} · 种子 {seed}")
        draw_blocks(row[1], before)
        action(row[1], event, limits)
        draw_blocks(row[2], after)
        caption(row[2], f"该刀产生 {len(event['new_parts'])} 个子块")
        draw_blocks(row[3], entry["final_blocks"])
        caption(row[3], result_caption(entry["metrics"]))
    for ax, title in zip(axes[0], ("初始构型", "斜切前与切割线", "斜切后", "最终分块"), strict=True):
        ax.set_title(title)
    fig.suptitle("第 2,000 轮 · 新测试集实际斜切过程", fontsize=13)
    state_legend(fig, actions=True)
    export(fig, APP / "F02_斜切过程与最终分块")


def labeled_axes(ax, title, ylabel, *, percent=False):
    ax.set(title=title, ylabel=ylabel)
    ax.grid(axis="y", color="#DDE6EB", linewidth=0.6)
    ax.set_axisbelow(True)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def training_series(rows, field, window):
    groups = defaultdict(dict)
    for row in rows:
        if row[field] != "":
            groups[int(row["random_seed"])][int(row["episode"])] = float(row[field])
    common = sorted(set.intersection(*(set(values) for values in groups.values())))
    matrix = np.asarray([[group[episode] for episode in common] for group in groups.values()])
    if window > 1:
        if any(b - a != 1 for a, b in zip(common, common[1:])):
            raise ValueError("Rolling window requires consecutive observed episodes")
        matrix = np.lib.stride_tricks.sliding_window_view(matrix, window, axis=1).mean(axis=2)
        common = common[window - 1:]
    return common, matrix


def training_line(ax, rows, field, window, *, raw=False):
    if raw:
        x, y = training_series(rows, field, 1)
        ax.plot(x, y.mean(axis=0), color="#C0CDD7", linewidth=0.55, label="单轮种子均值")
    x, matrix = training_series(rows, field, window)
    center, sd = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
    ax.fill_between(x, center - sd, center + sd, color="#D6E1E9", linewidth=0)
    ax.plot(x, center, color=BLUE, linewidth=1.35, marker="o" if window == 1 else None,
            markersize=2.3, label=f"{window} 轮移动平均" if window > 1 else None)
    ax.set_xlabel("训练轮次")


def f03(training, summary):
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.0), layout="constrained")
    fields = [
        ("(a) 训练回报", "单轮累积奖励", "train_reward", 100),
        ("(b) 验证回报", "单构型累积奖励均值", "validation_reward", 1),
        ("(c) 验证四边形占比", "四边形占比", "validation_quad_ratio", 1),
    ]
    for ax, (title, ylabel, field, window) in zip(axes.flat, fields):
        labeled_axes(ax, title, ylabel, percent=field.endswith("ratio"))
        training_line(ax, training, field, window, raw=field == "train_reward")
        if field.endswith("ratio"):
            ax.set_ylim(min(0, ax.get_ylim()[0]), max(1.0, ax.get_ylim()[1]))
    axes[0, 0].legend(loc="lower right", frameon=False, fontsize=8)
    ax = axes[1, 1]
    labeled_axes(ax, "(d) 新测试集 · 第 2,000 轮", "运行占比", percent=True)
    x = np.arange(2)
    for metric, label, offset, color, hatch in (
            ("success_rate", "完全分块", -0.17, BLUE, None),
            ("valid_diagonal_rate", "至少一次有效斜切", 0.17, "#ABC4D6", "//")):
        groups = [[float(row[metric]) for row in summary if row["method"] == method and
                   row["random_seed"] != "all" and row["rotation_degrees"] == "all"] for method in METHODS]
        ax.bar(x + offset, [mean(group) for group in groups], yerr=[stdev(group) for group in groups],
               capsize=3, width=0.28, label=label, color=color, edgecolor=BLUE, hatch=hatch, linewidth=0.65)
    ax.set_xticks(x, list(LABELS.values()))
    ax.set_ylim(0, max(ax.get_ylim()[1], 1.04))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8)
    fig.suptitle("三种子均值 ± 样本标准差 · 训练 2,000 轮 · 每种子测试 60 个构型", fontsize=12)
    export(fig, APP / "F03_训练与斜切性能")


def paired_grid(entries, title):
    fig, axes = plt.subplots(len(entries), 3, figsize=(9.0, 2.32 * len(entries) + 0.65),
                             layout="constrained", squeeze=False)
    for row, pair in zip(axes, entries, strict=True):
        shape = pair[0]["shape"]
        limits = bounds([shape])
        for ax in row:
            geometry_axes(ax, limits)
        patch(row[0], shape["coordinates"])
        name = shape["name"] or LEVELS[shape["complexity"]]
        caption(row[0], f"{name} · {shape['id']} · {shape['rotation_degrees']}°")
        for ax, entry in zip(row[1:], pair, strict=True):
            draw_blocks(ax, entry["final_blocks"])
            caption(ax, result_caption(entry["metrics"]))
    for ax, heading in zip(axes[0], ("初始构型", *LABELS.values()), strict=True):
        ax.set_title(heading)
    fig.suptitle(title, fontsize=12)
    state_legend(fig)
    return fig


def f04(examples):
    entries = [[history(FINAL_RESULTS, "holdout", seed, slug, shape_id) for slug in SLUGS]
               for seed, shape_id, _ in examples]
    title = "不同难度的配对分块 · 种子 " + " / ".join(str(seed) for seed, _, _ in examples)
    export(paired_grid(entries, title), SUP / "F04_不同难度分块对比")


def boxes(ax, groups, title, ylabel, *, percent=False):
    artists = ax.boxplot(groups, patch_artist=True, tick_labels=list(LABELS.values()),
                         medianprops={"color": INK, "linewidth": 1.5},
                         flierprops={"marker": ".", "markersize": 2.5, "markeredgecolor": MUTED})
    for box, color in zip(artists["boxes"], ("#6F95AF", "#ADC9DB"), strict=True):
        box.set_facecolor(color)
        box.set_edgecolor(INK)
    labeled_axes(ax, title, ylabel, percent=percent)


def f05_f06(cases):
    grouped = [[row for row in cases if row["method"] == method] for method in METHODS]
    ratios = [[block["aspect_ratio"] for row in group
               for block in history(FINAL_RESULTS, "holdout", row["random_seed"], slug, row["shape_id"])["final_blocks"]]
              for group, slug in zip(grouped, SLUGS, strict=True)]
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    boxes(ax, ratios, "最终几何块的轴对齐包围盒宽高比", "宽高比（对数刻度）")
    ax.set_yscale("log")
    ax.set_xticklabels([f"{label}\n{len(values):,} 块" for label, values in zip(LABELS.values(), ratios, strict=True)])
    fig.suptitle("新测试集 · 第 2,000 轮")
    export(fig, SUP / "F05_几何块宽高比分布")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), layout="constrained")
    boxes(axes[0], [[int(row["total_steps"]) for row in group] for group in grouped], "(a) 分块步数", "决策步数")
    boxes(axes[1], [[float(row["invalid_action_rate"]) for row in group] for group in grouped],
          "(b) 原始切割提议无效率", "无效提议率", percent=True)
    axes[1].set_ylim(-0.03, 1.03)
    fig.suptitle("新测试集 · 第 2,000 轮 · 每种方法 180 次运行")
    export(fig, SUP / "F06_步数与无效提议率")


def f07(training):
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 6.0), layout="constrained")
    for ax, field, label in zip(axes.flat, ("actor_loss", "critic1_loss", "critic2_loss", "value_loss"),
                                ("Actor", "Critic 1", "Critic 2", "Value Network"), strict=True):
        training_line(ax, training, field, 100)
        labeled_axes(ax, label, "损失")
    fig.suptitle("网络损失 · 100 轮移动平均 · 三种子均值 ± 样本标准差", fontsize=12)
    export(fig, SUP / "F07_训练损失")


def panels(font):
    cases = read_csv(FINAL_RESULTS / "case_metrics.csv")
    summary = read_csv(FINAL_RESULTS / "summary.csv")
    pairs = read_csv(FINAL_RESULTS / "paired_metrics.csv")
    training = read_csv(TRAINING)
    examples = example_cases(cases, pairs)
    graph_ids = f01(read_shapes("holdout"))
    f02(examples)
    f03(training, summary)
    f04(examples)
    f05_f06(cases)
    f07(training)
    sources = (TRAINING, FINAL_RESULTS / "case_metrics.csv", FINAL_RESULTS / "summary.csv",
               FINAL_RESULTS / "paired_metrics.csv", FINAL_RESULTS / "provenance.json")
    write_json(ROOT / "figures/panels_manifest.json",
               dict(font=font, png_dpi=DPI, graph_cases=graph_ids,
                    trace_examples=[dict(seed=seed, shape_id=shape, policy=slug) for seed, shape, slug in examples],
                    training_window=100, source_sha256={path.relative_to(ROOT).as_posix(): sha256(path) for path in sources}))


def atlas(part):
    data, split, stem, label = ATLAS[part]
    provenance = read_json(data / "provenance.json")
    shapes = sorted(read_shapes(split), key=lambda row: (row["family_id"], row["rotation_degrees"]))
    page_files = []
    with PdfPages(SUP / f"{stem}.pdf") as pdf:
        for seed, reference in provenance["checkpoints"].items():
            for page, chunk in enumerate(batched(shapes, 4), 1):
                entries = [[history(data, split, seed, slug, shape["id"]) for slug in SLUGS] for shape in chunk]
                title = f"{label} · 种子 {seed} · 轮次 {reference['selected_episode']:,} · 第 {page} 页"
                fig = paired_grid(entries, title)
                pdf.savefig(fig)
                filename = f"seed_{seed}_p{page:02d}"
                export(fig, SUP / stem / filename, formats=("png", "svg"))
                page_files.append(dict(seed=seed, page=page, filename=filename, ids=[row["id"] for row in chunk]))
        if pdf.get_pagecount() != len(page_files):
            raise ValueError(f"Atlas page count mismatch for {part}")
    write_json(SUP / stem / "manifest.json", dict(source=split, figure=stem, pages=page_files,
                                                 provenance_sha256=sha256(data / "provenance.json")))
    print(f"{stem}: {len(page_files)} pages", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "panels", *ATLAS), default="all")
    args = parser.parse_args()
    font = configure_style()
    APP.mkdir(parents=True, exist_ok=True)
    SUP.mkdir(parents=True, exist_ok=True)
    if args.part in ("panels", "all"):
        panels(font)
    if args.part in ATLAS:
        atlas(args.part)
    if args.part == "all":
        for part in ATLAS:
            atlas(part)


if __name__ == "__main__":
    main()
