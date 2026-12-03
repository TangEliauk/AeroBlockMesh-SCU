"""Create the held-out comparison tables and paired differences from completed rollout shards."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

EXPERIMENT = Path(__file__).resolve().parents[1]
WORKSPACE = EXPERIMENT.parents[1]
RESULTS = EXPERIMENT / "results" / "heldout"
TABLES = EXPERIMENT / "tables"
ARMS = ("Baseline", "Ours")
METRICS = {
    "success": "完整四边形分块成功率",
    "quad_ratio": "平均四边形子块占比",
    "total_reward": "平均累计奖励",
    "total_steps": "平均分块步数",
    "coverage_pass": "区域覆盖有效率",
    "overlap_pass": "无重叠通过率",
}
COUNT_METRICS = {"success", "coverage_pass", "overlap_pass"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_table(path, title, notes, headers, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", "", *notes, "", "| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_results(config, allow_incomplete):
    training = config["training"]
    groups, provenance, missing = {}, {}, []
    for arm in ARMS:
        for seed in training["seeds"]:
            directory = RESULTS / arm / f"seed_{seed}"
            path = directory / "provenance.json"
            if not path.is_file():
                missing.append(f"{arm}/{seed}")
                continue
            record = read_json(path)
            settings = read_json(EXPERIMENT / "configs" / f"{arm}.json")["training"]
            expected = dict(arm=arm, seed=seed, checkpoint_episode=training["formal_episodes"], records=60,
                            manual_rule_fallback=False, action_angles=settings["action_angles"],
                            relative_geometry_tolerance=config["evaluation"]["relative_geometry_tolerance"],
                            max_steps=training["max_steps"], max_consecutive_failures=training["max_consecutive_failures"])
            if any(record[key] != value for key, value in expected.items()):
                raise ValueError(f"Invalid evaluation provenance at {path}")
            holdout_path = WORKSPACE / record["holdout"]
            if hashlib.sha256(holdout_path.read_bytes()).hexdigest() != record["holdout_sha256"]:
                raise ValueError(f"Holdout data no longer matches {path}")
            identities = {(row["id"], row["family_id"], str(row["rotation_degrees"])) for row in read_json(holdout_path)}
            rows = read_csv(directory / "rollouts.csv")
            actual = {(row["shape_id"], row["family_id"], row["rotation_degrees"]) for row in rows}
            if len(identities) != 60 or len(rows) != 60 or actual != identities:
                raise ValueError(f"Missing, duplicate or unexpected run at {path}")
            for row in rows:
                if (row["arm"] != arm or int(row["random_seed"]) != seed or row["method"] != "SAC"
                        or int(row["fallback_count"]) != 0 or int(row["valid_rule_diagonal_events"]) != 0):
                    raise ValueError(f"Incorrect arm, seed, or fallback setting at {path}")
            groups[(arm, seed)] = rows
            provenance[(arm, seed)] = record
    if missing and not allow_incomplete:
        raise FileNotFoundError(f"Missing completed evaluation shards: {', '.join(missing)}")
    if not groups:
        raise ValueError("At least one completed shard is required")
    for key in ("holdout_sha256", "train_sha256", "validation_sha256", "device", "library_versions", "training_source_sha256"):
        value = next(iter(provenance.values()))[key]
        if any(record[key] != value for record in provenance.values()):
            raise ValueError(f"Completed shards differ on required common provenance field {key}")
    return groups, provenance, missing


def subgroups(groups, arm, seeds, angle=None):
    return [
        [row for row in groups[(arm, seed)] if angle is None or int(row["rotation_degrees"]) == angle]
        for seed in seeds
    ]


def metric_value(group, field):
    return mean(float(row[field]) for row in group)


def display(field, groups):
    if not groups:
        return "待完成"
    per_seed = [metric_value(group, field) for group in groups]
    average = mean(per_seed)
    spread = stdev(per_seed) if len(per_seed) > 1 else None
    if field in COUNT_METRICS or field == "quad_ratio":
        value = f"{average:.1%}"
        if spread is not None:
            value += f" ± {spread * 100:.1f} 个百分点"
    else:
        value = f"{average:.2f}" if spread is None else f"{average:.2f} ± {spread:.2f}"
    if field in COUNT_METRICS:
        count = sum(int(row[field]) for group in groups for row in group)
        value += f"（{count}/{sum(map(len, groups))}）"
    return value


def update_summary(rows, arm, seeds, current, rotation):
    if not current:
        return
    for field in (*METRICS, "valid_policy_diagonal_events", "valid_policy_diagonal_runs"):
        values = [metric_value(group, field) for group in current]
        rows.append(dict(arm=arm, rotation_degrees=rotation, metric=field, seed_count=len(seeds),
                         rollout_count=sum(map(len, current)), mean=mean(values),
                         seed_sd=stdev(values) if len(values) > 1 else None,
                         total=sum(float(row[field]) for group in current for row in group),
                         per_seed=" ".join(f"{seed}={value:.12g}" for seed, value in zip(seeds, values, strict=True))))


def paired_differences(groups, seeds):
    rows = []
    labels = {(0, 0): "both_failed", (0, 1): "ours_only", (1, 0): "baseline_only", (1, 1): "both_succeeded"}
    for seed in seeds:
        baseline = {row["shape_id"]: row for row in groups[("Baseline", seed)]}
        for ours in groups[("Ours", seed)]:
            base = baseline[ours["shape_id"]]
            outcome = (int(base["success"]), int(ours["success"]))
            differences = {f"delta_{field}": float(ours[field]) - float(base[field]) for field in METRICS}
            rows.append(dict(random_seed=seed, shape_id=ours["shape_id"], family_id=ours["family_id"],
                             rotation_degrees=ours["rotation_degrees"], complexity=ours["complexity"],
                             baseline_success=outcome[0], ours_success=outcome[1], outcome=labels[outcome], **differences))
    return rows


def summarize_pairs(pairs):
    summary = []
    for angle in ("all", "0", "45"):
        selected = [row for row in pairs if angle == "all" or row["rotation_degrees"] == angle]
        counts = Counter(row["outcome"] for row in selected)
        deltas = {f"mean_delta_{field}": metric_value(selected, f"delta_{field}") for field in METRICS}
        summary.append(dict(rotation_degrees=angle, n_pairs=len(selected), both_succeeded=counts["both_succeeded"],
                            ours_only=counts["ours_only"], baseline_only=counts["baseline_only"],
                            both_failed=counts["both_failed"], **deltas))
    return summary


def orientation_comparison(groups, matched):
    """Compare diagonal-minus-base changes on each matched seed and family."""
    rows = []
    for seed in matched:
        baseline = {(r["family_id"], r["rotation_degrees"]): r for r in groups[("Baseline", seed)]}
        ours = {(r["family_id"], r["rotation_degrees"]): r for r in groups[("Ours", seed)]}
        for family, angle in baseline:
            if angle != "0":
                continue
            arm_deltas = {}
            for arm, records in (("baseline", baseline), ("ours", ours)):
                arm_deltas[arm] = {key: float(records[(family, "45")][key]) - float(records[(family, "0")][key])
                                   for key in METRICS}
            arm_fields = {f"{arm}_delta_{key}": value for arm, deltas in arm_deltas.items() for key, value in deltas.items()}
            differentials = {f"differential_{key}": arm_deltas["ours"][key] - arm_deltas["baseline"][key] for key in METRICS}
            rows.append(dict(random_seed=seed, family_id=family, **arm_fields, **differentials))
    return rows


def write_outputs(config, groups, provenance, missing):
    training = config["training"]
    seeds = training["seeds"]
    matched = [seed for seed in seeds if all((arm, seed) in groups for arm in ARMS)]
    record = next(iter(provenance.values()))
    note = f"评估使用固定第 {training['formal_episodes']:,} 轮检查点，人工规则回退关闭，几何审计相对容差 {record['relative_geometry_tolerance']:.0e}。"
    note += f"评估数据含 30 个几何家族、60 个构型，推理设备为 {record['device']}。"
    sample = f"配对种子 {'、'.join(map(str, matched))}，每组 {60 * len(matched)} 次运行。" if matched else "配对种子待完成。"
    if missing:
        sample += f"尚缺 {'、'.join(missing)} 的完整评估。"
    audit = ("以单次运行计算各指标，四边形子块占比为四边形块数除以最终保留块数。步数包含无效切分尝试。"
             "覆盖以原域和块并集的对称差相对面积评估，无重叠以块面积之和与块并集面积差评估。"
             "完整成功须通过几何审计，且所有最终块均为四边形。跨种子离散程度采用各种子均值的样本标准差。")

    totals = {arm: subgroups(groups, arm, matched) for arm in ARMS}
    write_table(TABLES / "表A_总体性能对比.md", "表 A 自动分块模型总体性能对比", [note, sample, audit],
                ["指标", "Baseline（0°、90°）", "Ours（0°、45°、90°、135°）"],
                [[label, *(display(field, totals[arm]) for arm in ARMS)] for field, label in METRICS.items()])

    subgroup_rows = []
    summary = []
    for arm in ARMS:
        update_summary(summary, arm, matched, totals[arm], "all")
    for angle in (0, 45):
        for arm in ARMS:
            current = subgroups(groups, arm, matched, angle)
            flattened = [row for group in current for row in group]
            counts = "待完成"
            if flattened:
                events = sum(int(row["valid_policy_diagonal_events"]) for row in flattened)
                runs = sum(int(row["valid_policy_diagonal_runs"]) for row in flattened)
                counts = f"{events} 次，{runs}/{len(flattened)}（{runs / len(flattened):.1%}）"
            subgroup_rows.append([angle, arm, *(display(field, current) for field in METRICS), counts])
            update_summary(summary, arm, matched, current, angle)
    rotation_note = "两个方向各 30 个构型，按几何家族对应。斜置配对采用 45° 旋转及约 1.061 的等比缩放。"
    write_table(TABLES / "表B_跨构型泛化对比.md", "表 B 不同几何构型下的泛化性能对比",
                [note, sample, rotation_note, audit], ["旋转角（°）", "模型", *METRICS.values(), "策略有效斜切与运行占比"],
                subgroup_rows)

    details = []
    ours_seeds = [seed for seed in seeds if ("Ours", seed) in groups]
    partitions = [(seed, subgroups(groups, "Ours", [seed])) for seed in ours_seeds]
    if ours_seeds:
        partitions.append(("合计", subgroups(groups, "Ours", ours_seeds)))
    for label, current in partitions:
        flattened = [row for group in current for row in group]
        diagonal_events = sum(int(row["valid_policy_diagonal_events"]) for row in flattened)
        diagonal_runs = sum(int(row["valid_policy_diagonal_runs"]) for row in flattened)
        details.append([label, training["formal_episodes"] * len(current), 60, len(flattened), diagonal_events,
                        f"{diagonal_runs}/{len(flattened)}（{diagonal_runs/len(flattened):.1%}）",
                        *(display(field, current) for field in METRICS)])
    cut_note = ("有效斜切为 SAC 策略选择 45° 或 135° 且切出至少两个子块，事件由父区域和动作重新执行复核。"
                "运行占比以至少一次有效斜切的运行数除以全部运行数。检查点和数据哈希见 `results/heldout/provenance.json`。")
    write_table(TABLES / "表C_多方向模型详细结果.md", "表 C 多方向自动分块模型详细实验结果", [note, audit, cut_note],
                ["种子", "训练轮次", "构型数", "运行数", "有效斜切次数", "含有效斜切的运行", *METRICS.values()], details)

    all_rows = [row for group in groups.values() for row in group]
    write_csv(RESULTS / "case_metrics.csv", all_rows)
    failures = Counter((row["arm"], row["random_seed"], row["rotation_degrees"], row["termination_reason"]) for row in all_rows)
    write_csv(RESULTS / "termination_counts.csv", [dict(arm=arm, seed=seed, rotation_degrees=angle, termination_reason=reason, count=n)
                                                   for (arm, seed, angle, reason), n in sorted(failures.items())])
    if summary:
        pairs = paired_differences(groups, matched)
        write_csv(RESULTS / "matched_summary.csv", summary)
        write_csv(RESULTS / "paired_cases.csv", pairs)
        write_csv(RESULTS / "paired_summary.csv", summarize_pairs(pairs))
        write_csv(RESULTS / "orientation_paired_differences.csv", orientation_comparison(groups, matched))
    output = dict(holdout=record["holdout"], holdout_sha256=record["holdout_sha256"], matched_seeds=matched,
                  missing=missing, evaluated_runs=len(all_rows), arms={arm: {str(seed): provenance[(arm, seed)]
                  for seed in seeds if (arm, seed) in groups} for arm in ARMS})
    (RESULTS / "provenance.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Consolidated {len(all_rows)} runs from {len(groups)} completed shards; paired seeds: {matched}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true", help="Label missing arms/seeds explicitly")
    args = parser.parse_args()
    config = read_json(EXPERIMENT / "configs" / "Ours.json")
    groups, provenance, missing = load_results(config, args.allow_incomplete)
    write_outputs(config, groups, provenance, missing)


if __name__ == "__main__":
    main()
