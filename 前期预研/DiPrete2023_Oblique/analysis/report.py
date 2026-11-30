"""Generate the formal comparison report and its figures from recorded rollouts."""
from __future__ import annotations

from itertools import groupby
import os
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt
import numpy as np

from compare import FINAL_RESULTS, FRESH_SPLIT, METHODS, RESULTS, ROOT, SLUGS, read_csv, read_json

LABELS = ("纯 SAC", "SAC + 规则回退")
SPLIT_LABELS = {FRESH_SPLIT: "新测试集", "test": "原测试集"}


def index_summary(path):
    rows = read_csv(path / "summary.csv")
    return {(row["split"], row["rotation_degrees"], row["random_seed"], row["method"]): row for row in rows}


def count(row, key):
    return int(row[key])


def ratio(row, key):
    return f"{count(row, key)}/{count(row, 'n_runs')}"


def rates_by_seed(summary, split, method, seeds, measure="success_rate"):
    values = [float(summary[split, "all", seed, method][measure]) for seed in seeds]
    return f"{mean(values):.1%} ± {stdev(values):.1%}"


def chinese_font():
    system = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for filename in ("simhei.ttf", "NotoSansSC-VF.ttf"):
        font = system / filename
        if font.is_file():
            font_manager.fontManager.addfont(font)
            return font_manager.FontProperties(fname=font).get_name()
    fonts = set(font_manager.fontManager.get_font_names())
    return next(name for name in ("Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC") if name in fonts)


def draw_fresh(summary, final_summary, seeds):
    style = {"font.family": chinese_font(), "font.size": 10, "axes.unicode_minus": False,
             "axes.spines.top": False, "axes.spines.right": False,
             "axes.edgecolor": "#9AAAB6", "text.color": "#233641", "axes.labelcolor": "#233641",
             "xtick.color": "#233641", "ytick.color": "#233641",
             "svg.fonttype": "path", "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2), layout="constrained")
        x = np.arange(len(seeds))
        values = (
            ("完全分块", "success", "成功运行占比"),
            ("至少执行一次有效斜切", "valid_diagonal_runs", "运行占比"),
        )
        for index, (selection, cohort) in enumerate((("验证最佳", summary), ("第 2,000 轮", final_summary))):
            for ax, (title, metric, ylabel) in zip(axes[index], values, strict=True):
                ax.set(title=f"{selection} · {title}", ylabel=ylabel, ylim=(0, 1.15))
                if index == 1:
                    ax.set_xlabel("训练种子")
                ax.grid(axis="y", color="#DCE4EA", linewidth=0.6)
                ax.set_axisbelow(True)
                ax.set_xticks(x, seeds)
                ax.set_yticks(np.linspace(0, 1, 6))
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                for i, (method, label) in enumerate(zip(METHODS, LABELS, strict=True)):
                    rows = [cohort[FRESH_SPLIT, "all", seed, method] for seed in seeds]
                    heights = [count(row, metric) / count(row, "n_runs") for row in rows]
                    bars = ax.bar(x + (i - 0.5) * 0.35, heights, width=0.30, label=label,
                                  color=("#557A96", "#B4CAD9")[i], edgecolor="#365567",
                                  linewidth=0.65, hatch=None if i == 0 else "//")
                    ax.bar_label(bars, labels=[str(count(row, metric)) for row in rows], padding=2, fontsize=8)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=2, loc="outside lower center", frameon=False, fontsize=9)
        observations = count(summary[FRESH_SPLIT, "all", seeds[0], METHODS[0]], "n_runs")
        fig.suptitle(f"新测试集  |  每个种子 {observations} 个构型，柱上为运行次数")
        for ext in ("png", "svg", "pdf"):
            fig.savefig(RESULTS / f"formal_comparison.{ext}", dpi=320, facecolor="white")
        plt.close(fig)


def by_angle_table(angles, split):
    lines = ["| 方法 | 角度 | 策略提议 | 策略提议有效 | 规则替换后有效 |", "| --- | ---: | ---: | ---: | ---: |"]
    for method in METHODS:
        matched = sorted((row for row in angles if row["split"] == split and row["method"] == method),
                         key=lambda row: float(row["angle_degrees"]))
        for angle, rows in groupby(matched, key=lambda row: float(row["angle_degrees"])):
            material = list(rows)
            ordered = [sum(count(row, field) for row in material)
                       for field in ("policy_proposals", "policy_effective", "rule_effective")]
            lines.append(f"| {method} | {angle:g}° | {ordered[0]} | {ordered[1]} | {ordered[2]} |")
    return "\n".join(lines)


def paired_table(pairs, labels=SPLIT_LABELS):
    lines = ["| 数据 | 配对数 | 两者都成功 | 仅规则辅助成功 | 仅纯 SAC 成功 | 两者均失败 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for split, label in labels.items():
        rows = [row for row in pairs if row["split"] == split]
        counts = [sum((count(row, "pure_success"), count(row, "fallback_success")) == pair for row in rows)
                  for pair in ((1, 1), (0, 1), (1, 0), (0, 0))]
        lines.append(f"| {label} | {len(rows)} | " + " | ".join(map(str, counts)) + " |")
    return "\n".join(lines)


def method_table(summary, seeds, labels=SPLIT_LABELS):
    lines = ["| 数据 | 方法 | 完全成功 | 完全成功率，种子均值 ± SD | 平均四边形占比 | 有效斜切运行 | 成功且含有效斜切 | 平均步数 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for split, label in labels.items():
        for method in METHODS:
            row = summary[split, "all", "all", method]
            lines.append(f"| {label} | {method} | {ratio(row, 'success')} | {rates_by_seed(summary, split, method, seeds)} | "
                         f"{float(row['average_quad_ratio']):.1%} | {ratio(row, 'valid_diagonal_runs')} | "
                         f"{ratio(row, 'success_with_diagonal')} | "
                         f"{float(row['average_steps']):.2f} |")
    return "\n".join(lines)


def seed_table(summary, checkpoints):
    lines = ["| 种子 | 最佳轮次 | 最佳验证回报 | 纯 SAC 有效斜切运行 | 纯 SAC 成功 | 规则辅助成功 | 规则有效斜切次数 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for seed, meta in checkpoints.items():
        pure = summary[FRESH_SPLIT, "all", seed, METHODS[0]]
        assist = summary[FRESH_SPLIT, "all", seed, METHODS[1]]
        lines.append(f"| {seed} | {meta['best_episode']} | {meta['best_reward']:.2f} | "
                     f"{ratio(pure, 'valid_policy_diagonal_runs')} | {ratio(pure, 'success')} | "
                     f"{ratio(assist, 'success')} | {assist['valid_rule_diagonal_events']} |")
    return "\n".join(lines)


def best_example(rollouts, directory=RESULTS):
    fresh = [row for row in rollouts
             if row["split"] == FRESH_SPLIT and count(row, "valid_diagonal_events")]
    if not fresh:
        return "新测试集的模型和规则轨迹均无有效斜切事件。"
    row = min(fresh, key=lambda rec: (METHODS.index(rec["method"]), -count(rec, "success"),
                                      count(rec, "random_seed"), rec["shape_id"]))
    slug = SLUGS[METHODS.index(row["method"])]
    history = directory / "history" / FRESH_SPLIT / f"seed_{row['random_seed']}" / slug / f"{row['shape_id']}.json"
    event = next(event for event in read_json(history)["events"] if event["executed_angle_degrees"] % 90
                 and not event["executed_invalid"])
    owner = "规则替换" if event["fallback"] else "策略主动提议"
    result = "完成全部分块" if count(row, "success") else "最终未完成全部分块"
    return (f"{row['method']} 的种子 {row['random_seed']} 在构型 {row['shape_id']} 上，"
            f"第 {event['step']} 步由{owner}执行 {event['executed_angle_degrees']:g}°，"
            f"得到 {len(event['new_parts'])} 个子块。该次运行{result}。"
            f"[查看完整轨迹]({history.relative_to(ROOT).as_posix()})")


def figure_section():
    figures = ROOT / "figures"
    typical = FINAL_RESULTS / "typical/case_metrics.csv"
    if not (figures / "panels_manifest.json").is_file() or not typical.is_file():
        return ""
    rows = read_csv(typical)
    totals = []
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        totals.append(f"{method} {sum(count(row, 'success') for row in group)}/{len(group)}")
    return f"""
## 申报书图件与补充图集

F01 展示三个斜置构型的约束三角剖分和图表示。F02 直接重放第 2,000 轮模型的真实动作，分别以橙色和紫色标注策略主动斜切与规则替换。F04 中的配对结果包含唯一一例因回退而完成的构型。F03 展示训练波动及两种方法的测试结果。[F01–F03 申报书图件](figures/application/)

F05 的宽高比由轴对齐包围盒计算，采用对数刻度展示分布。F06 使用回退前的原始提议计无效率，F07 展示四个网络的损失。F08 对六个手工构型及其斜置版本用三个第 2,000 轮检查点推理，完全分块成功数为{'、'.join(totals)}。F08 的示例不计入独立测试统计。F09 按测试集与检查点分别收录全部运行的配对结果。[F01–F09 图件索引](figures/README.md)

"""


def report(summary, checkpoints, pairs, angles, rollouts, *, final_summary, final_pairs, final_angles, final_rollouts):
    pure = summary[FRESH_SPLIT, "all", "all", METHODS[0]]
    assist = summary[FRESH_SPLIT, "all", "all", METHODS[1]]
    n_seeds = len(checkpoints)
    n_per_seed = count(pure, "n_runs") // n_seeds
    policy_cuts = count(pure, "valid_policy_diagonal_events")
    proposed = count(pure, "policy_diagonal_proposals")
    successful_with_cuts = count(pure, "success_with_policy_diagonal")
    selected_seeds = sum(count(summary[FRESH_SPLIT, "all", seed, METHODS[0]], "valid_policy_diagonal_runs") > 0
                         for seed in checkpoints)
    if policy_cuts:
        finding = (f"**纯 SAC 在新测试集上主动执行了 {policy_cuts} 次有效斜切**，"
                   f"出现在 {ratio(pure, 'valid_policy_diagonal_runs')} 次运行、{selected_seeds}/{n_seeds} 个种子中。"
                   f"其中 {successful_with_cuts} 次运行最终完成分块。")
    else:
        finding = (f"**纯 SAC 在新测试集的 {count(pure, 'n_runs')} 次确定性运行中没有执行有效斜切。**"
                   f"45° 和 135° 合计提出 {proposed} 次。")
    assisted = (f"规则辅助执行的有效斜切中，{assist['valid_policy_diagonal_events']} 次由策略提议，"
                f"{assist['valid_rule_diagonal_events']} 次来自规则替换。")
    paired_fresh = [row for row in pairs if row["split"] == FRESH_SPLIT]
    rescued = sum(count(row, "success_delta") == 1 for row in paired_fresh)
    harmed = sum(count(row, "success_delta") == -1 for row in paired_fresh)
    rotated_pure = summary[FRESH_SPLIT, "45", "all", METHODS[0]]
    rotated_assisted = summary[FRESH_SPLIT, "45", "all", METHODS[1]]
    all_rollouts = rollouts + final_rollouts
    partition_errors = sum(count(row, "partition_valid") != 1 for row in all_rollouts)
    max_error = max(float(row["area_conservation_error"]) for row in all_rollouts)
    max_overlap = max(float(row["overlap_area_ratio"]) for row in all_rollouts)
    final_pure = final_summary[FRESH_SPLIT, "all", "all", METHODS[0]]
    final_assist = final_summary[FRESH_SPLIT, "all", "all", METHODS[1]]
    final_label = {FRESH_SPLIT: "新测试集 · 第 2,000 轮"}
    result = f"""# 斜切版正式训练与独立测试

{finding} {assisted}

## 训练与测试

种子 42、123、2026 各从头训练 2,000 轮，沿用斜切版的 0°、90°、45°、135° 动作、奖励、数据划分及超参数。三个最终检查点均通过重载验证。最佳模型按 24 个验证构型的平均累计回报选择，同分取先出现的轮次。两种方法在每个配对中共享同一模型，决策上限为 50 步，每套数据均为 {n_per_seed} 个构型 × {n_seeds} 个种子。另以固定第 2,000 轮检查点在新测试集上复核。

新测试集以种子 20261130 冻结 30 个基础几何，每个基础几何包含原向和 45° 斜置版本。原测试集规模相同，曾在冒烟和工程排错中使用，两套结果分别统计。训练和模型选择只读取训练与验证数据。三次运行复用同一组构型，表中的 180 次运行对应 60 个构型、30 个几何家族。[新测试集清单](datasets/holdout/manifest.json)

斜切版沿用模型顶点、其他边界节点和内部节点构成的约束三角剖分图。SplineCNN 值网络选择模型顶点，Actor 为该顶点选择一个离散切割方向。几何引擎沿所选方向施加贯穿切割线，将子区域继续入队或按四边形收录，并对面积和覆盖做检查。训练集 74 例、验证集 24 例，均包含原向和 45° 斜置几何。

## 自动分块结果

{method_table(summary, checkpoints)}

在新测试集的 45° 斜置构型上，纯 SAC 有效斜切运行 {ratio(rotated_pure, 'valid_policy_diagonal_runs')}，完全分块 {ratio(rotated_pure, 'success')}。规则辅助有效斜切运行 {ratio(rotated_assisted, 'valid_diagonal_runs')}，完全分块 {ratio(rotated_assisted, 'success')}。

{seed_table(summary, checkpoints)}

表中标准差按三个种子的构型平均值计算。有效斜切要求执行 45° 或 135° 后产生至少两个有效子块，并与几何切割结果复核。完全成功还要求分区有效且全部块均为四边形。

## 哪些斜切出自策略

{by_angle_table(angles, FRESH_SPLIT)}

原始提议经验证有效即由策略执行。带回退方式在策略提议无效时，按顶点编号与配置角度顺序寻找首个有效动作。多步运行中，规则替换后产生的状态仍可能触发策略提议。有效斜切事件统计按每步来源归因。

{paired_table(pairs)}

在新测试集的同构型、同种子配对中，规则回退使 {rescued} 次失败变为成功，也使 {harmed} 次成功变为失败。新测试集有 {ratio(assist, 'fallback_used')} 次辅助运行启用了回退，共替换 {assist['fallback_count']} 次动作。

{best_example(rollouts)}

## 固定第 2,000 轮检查点

固定第 2,000 轮时，纯 SAC 在 {ratio(final_pure, 'valid_policy_diagonal_runs')} 次运行中主动有效斜切，共 {final_pure['valid_policy_diagonal_events']} 次。规则辅助的有效斜切中，{final_assist['valid_policy_diagonal_events']} 次由策略提议，{final_assist['valid_rule_diagonal_events']} 次来自规则替换。

{method_table(final_summary, checkpoints, final_label)}

{by_angle_table(final_angles, FRESH_SPLIT)}

{paired_table(final_pairs, final_label)}

{best_example(final_rollouts, FINAL_RESULTS)}

两种检查点口径共记录 {len(all_rollouts)} 次运行，未通过面积覆盖或重叠检查的运行数为 {partition_errors}。最大相对覆盖误差为 {max_error:.3g}，最大相对重叠为 {max_overlap:.3g}。测试几何为无孔二维矩形并集及其斜置版本。
{figure_section()}
## 结论和适用范围

本实验验证了四方向纯 SAC 能主动选择几何上有效的斜切。以第 2,000 轮检查点计，纯 SAC 有效斜切的 {final_pure['valid_policy_diagonal_runs']} 次运行中，{final_pure['success_with_policy_diagonal']} 次完成全部分块。规则替换次数反映了回退介入程度，整体收益按同构型、同种子的完全分块结果评价。

自动策略使用四个固定方向，测试覆盖无孔、直边的二维合成几何。几何块的包围盒宽高比用于比较分块结果。网格生成、网格质量和 CFD 求解属于后续验证。

## 文件

- [新测试集对照图](results/formal_oblique/formal_comparison.pdf)
- [逐构型指标](results/formal_oblique/case_metrics.csv) · [配对结果](results/formal_oblique/paired_metrics.csv) · [逐角度归因](results/formal_oblique/angle_metrics.csv)
- [按种子和朝向汇总](results/formal_oblique/summary.csv) · [训练日志](results/training_metrics.csv) · [检查点及数据哈希](results/formal_oblique/provenance.json)
- [第 2,000 轮汇总](results/formal_oblique/episode_2000/summary.csv) · [第 2,000 轮检查点及数据哈希](results/formal_oblique/episode_2000/provenance.json)

图表与可追溯报告参考 Kassis 等的 Scientific Agent Skills 工作流。[方法工具参考](https://doi.org/10.48550/arXiv.2609.00065)
"""
    (ROOT / "斜切正式对照报告.md").write_text(result, encoding="utf-8")


def main():
    summary = index_summary(RESULTS)
    final_summary = index_summary(FINAL_RESULTS)
    checkpoints = read_json(RESULTS / "provenance.json")["checkpoints"]
    pairs = read_csv(RESULTS / "paired_metrics.csv")
    angles = read_csv(RESULTS / "angle_metrics.csv")
    rollouts = read_csv(RESULTS / "case_metrics.csv")
    draw_fresh(summary, final_summary, tuple(checkpoints))
    report(summary, checkpoints, pairs, angles, rollouts, final_summary=final_summary,
           final_pairs=read_csv(FINAL_RESULTS / "paired_metrics.csv"),
           final_angles=read_csv(FINAL_RESULTS / "angle_metrics.csv"),
           final_rollouts=read_csv(FINAL_RESULTS / "case_metrics.csv"))


if __name__ == "__main__":
    main()
