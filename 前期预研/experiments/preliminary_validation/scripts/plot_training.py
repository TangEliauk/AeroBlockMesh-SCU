"""Generate Figure 16 and its underlying cross-seed training summaries."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt


EXPERIMENT = Path(__file__).resolve().parents[1]
HISTORICAL = EXPERIMENT.parents[1] / "DiPrete2023_Oblique"
SEEDS = (42, 123, 2026)
ARMS = {"Baseline": ("#566472", "--", "s"), "Ours": ("#1c5277", "-", "o")}
METRICS = (
    ("train_reward", "训练集累计奖励", "单轮累计奖励"),
    ("validation_reward", "验证集累计奖励", "平均累计奖励"),
    ("validation_quad_ratio", "验证集四边形子块占比", "四边形子块占比 / %"),
    ("validation_success_rate", "验证集完整四边形分块成功率", "完整分块成功率 / %"),
)


def read_logs(allow_in_progress):
    sources, histories = [], {}
    for arm in ARMS:
        for seed in SEEDS:
            run = Path(f"seed_{seed}") / "training.csv"
            path = HISTORICAL / "logs" / run if arm == "Ours" else EXPERIMENT / "logs" / arm / run
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if not rows or any(int(row["episode"]) != episode or int(row["random_seed"]) != seed
                               for episode, row in enumerate(rows, 1)):
                raise ValueError(f"Invalid seed or nonconsecutive training rows: {path}")
            if len(rows) > 2000 or (len(rows) != 2000 and not allow_in_progress):
                raise ValueError(f"Expected 2,000 training rows: {path}")
            expected = [1, *range(50, len(rows) + 1, 50)]
            for metric, _, _ in METRICS[1:]:
                observed = [int(row["episode"]) for row in rows if row[metric]]
                if observed != expected:
                    raise ValueError(f"Unexpected validation schedule for {metric}: {path}")
            histories[arm, seed] = rows
            sources.append(dict(arm=arm, seed=seed, episodes=len(rows),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                path=path.relative_to(EXPERIMENT.parents[1]).as_posix()))
    return histories, sources


def displayed_points(rows, metric):
    if metric == "train_reward":
        return {end: mean(float(row[metric]) for row in rows[end - 50:end])
                for end in range(50, len(rows) + 1, 50)}
    return {int(row["episode"]): float(row[metric]) for row in rows if row[metric]}


def aggregate(histories):
    summaries = []
    for arm in ARMS:
        for metric, _, _ in METRICS:
            runs = [displayed_points(histories[arm, seed], metric) for seed in SEEDS]
            for episode in sorted(set.intersection(*(set(run) for run in runs))):
                values = [run[episode] for run in runs]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError(f"Nonfinite values for {arm} {metric} at {episode}")
                summaries.append(dict(arm=arm, metric=metric, episode=episode,
                                      mean=mean(values), sample_sd=stdev(values),
                                      **{f"seed_{seed}": value for seed, value in zip(SEEDS, values)}))
    return summaries


def draw(summaries, stem, partial):
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in fonts), None)
    if font is None:
        raise RuntimeError("Install a Simplified Chinese font for Figure 16.")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "svg.fonttype": "path",
                         "axes.labelcolor": "#344454", "text.color": "#26394a",
                         "xtick.color": "#435464", "ytick.color": "#435464"})
    fig, axes = plt.subplots(2, 2, figsize=(10.1, 6.8), facecolor="white")
    fig.subplots_adjust(left=.105, right=.975, top=.832, bottom=.145, wspace=.32, hspace=.47)
    fig.suptitle("多方向自动分块模型的训练与验证", fontsize=16, y=.977)
    legend = {}
    for panel, (ax, (metric, title, ylabel)) in enumerate(zip(axes.flat, METRICS)):
        as_percent = metric.endswith("ratio") or metric.endswith("rate")
        bounds = []
        for arm, (color, style, marker) in ARMS.items():
            rows = [row for row in summaries if row["arm"] == arm and row["metric"] == metric]
            if not rows:
                continue
            scale = 100 if as_percent else 1
            x = [row["episode"] for row in rows]
            y = [row["mean"] * scale for row in rows]
            sd = [row["sample_sd"] * scale for row in rows]
            lower = [value - deviation for value, deviation in zip(y, sd)]
            upper = [value + deviation for value, deviation in zip(y, sd)]
            bounds.extend(lower + upper)
            ax.fill_between(x, lower, upper, color=color, alpha=.15, linewidth=0)
            line, = ax.plot(x, y, color=color, linestyle=style, linewidth=1.75, marker=marker,
                            markersize=3, markevery=5, label=arm)
            legend.setdefault(arm, line)
        if as_percent:
            ax.set_ylim(min([0] + bounds) - 2, max([100] + bounds) + 2)
            ax.set_yticks(range(0, 101, 25))
        ax.set_title(f"({chr(97 + panel)})  {title}", loc="left", fontsize=11.3, pad=9)
        ax.set(xlabel="训练轮次", ylabel=ylabel, xlim=(0, 2030), xticks=[0, 500, 1000, 1500, 2000])
        ax.tick_params(length=3, color="#8796a3", labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4eb", linewidth=.65)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#aab7c1")
    fig.legend(legend.values(), legend.keys(), loc="upper center", bbox_to_anchor=(.5, .923),
               ncol=2, frameon=False, fontsize=10)
    note = "实线与虚线表示两组均值，阴影为 3 个种子的 ±1 个样本标准差。"
    detail = "训练回报按不重叠的 50 轮分箱，横坐标为窗口末轮。验证按实际记录绘制，每次 24 例。"
    if partial:
        note = "进行中预览。各曲线仅显示同组 3 个种子均已有记录的轮次。"
    fig.text(.5, .057, note, ha="center", fontsize=9)
    fig.text(.5, .030, detail, ha="center", fontsize=8.5)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-in-progress", action="store_true")
    args = parser.parse_args()
    histories, sources = read_logs(args.allow_in_progress)
    summaries = aggregate(histories)
    partial = any(row["episodes"] != 2000 for row in sources)
    suffix = "_进行中" if partial else ""
    results = EXPERIMENT / "results"
    figures = EXPERIMENT / "figures"
    for directory in (results, figures):
        directory.mkdir(parents=True, exist_ok=True)
    with (results / f"training_curves{suffix}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    manifest = dict(sources=sources, seed_sample_sd=True, train_window_episodes=50, partial=partial,
                    validation_cases=24, matplotlib=matplotlib.__version__, export_png_dpi=300)
    (results / f"training_figure_provenance{suffix}.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    draw(summaries, figures / f"图16_多方向自动分块训练与验证{suffix}", partial)


if __name__ == "__main__":
    main()
