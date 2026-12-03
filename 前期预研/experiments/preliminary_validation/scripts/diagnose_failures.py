"""Re-audit actual fixed-checkpoint failure traces and enumerate candidate cuts."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
from pathlib import Path
from statistics import mean
import sys

from shapely.errors import GEOSException
from shapely.geometry import Polygon


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geometry import cut_polygon, get_model_vertices, is_quadrilateral


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def as_ring(vertices):
    return tuple(tuple(point) for point in vertices)


@lru_cache(maxsize=16384)
def available_cuts(vertices, angles):
    polygon = Polygon(vertices)
    effective = immediate_quadrilateral = 0
    rejected = Counter()
    for vertex in get_model_vertices(polygon):
        for angle in angles:
            try:
                parts = cut_polygon(polygon, vertex, angle)
            except (ValueError, RuntimeError, GEOSException) as error:
                rejected[type(error).__name__] += 1
                continue
            if len(parts) > 1:
                effective += 1
                immediate_quadrilateral += any(is_quadrilateral(part) for part in parts)
    return effective, immediate_quadrilateral, rejected


def diagnostic_row(history, angles, wider_angles, max_steps):
    metrics = history["metrics"]
    shape = history["shape"]
    original_area = Polygon(shape["coordinates"]).area
    statuses = Counter()
    observed_areas = []
    rejects = Counter()
    counts = Counter()
    for block in history["final_blocks"]:
        if block["status"] == "quadrilateral":
            continue
        if block["status"] not in ("remaining", "failed"):
            raise ValueError(f"Unexpected final block status for {shape['id']}: {block['status']}")
        vertices = as_ring(block["coordinates"])
        statuses[block["status"]] += 1
        observed_areas.append(Polygon(vertices).area / original_area)
        effective, makes_quad, rejected = available_cuts(vertices, angles)
        rejects.update(rejected)
        counts["unfinished_with_valid_candidate"] += effective > 0
        counts["unfinished_with_immediate_quad_candidate"] += makes_quad > 0
        counts["unfinished_with_cut_exception"] += bool(rejected)
        if not effective and angles != wider_angles:
            counts["unfinished_gaining_candidate_with_wider_angles"] += available_cuts(vertices, wider_angles)[0] > 0
    require_conditions = (
        statuses["remaining"] == metrics["number_of_remaining_blocks"],
        statuses["failed"] == metrics["number_of_failed_blocks"],
        len(history["events"]) == metrics["total_steps"],
        not metrics["fallback_count"],
        metrics["termination_reason"] != "max_steps_reached" or metrics["total_steps"] == max_steps,
        bool(sum(statuses.values())) or not metrics["partition_valid"],
    )
    if not all(require_conditions):
        raise ValueError(f"Trace inconsistent with failure metrics for {shape['id']}, {metrics['random_seed']}")
    for event in history["events"]:
        if event["executed_invalid"]:
            effective, _, rejected = available_cuts(as_ring(event["active_coordinates"]), angles)
            counts["invalid_steps"] += 1
            counts["invalid_steps_with_valid_alternative"] += effective > 0
            counts["invalid_steps_with_cut_exception"] += bool(rejected)
            rejects.update(rejected)
        else:
            counts["valid_steps"] += 1
            counts["valid_steps_emitting_no_quad"] += all(part["status"] != "quadrilateral" for part in event["new_parts"])
    if counts["invalid_steps"] != metrics["invalid_actions"] or counts["valid_steps"] != metrics["valid_cuts"]:
        raise ValueError(f"Trace action tally mismatch for {shape['id']}, {metrics['random_seed']}")
    return dict(
        arm=metrics["arm"], seed=metrics["random_seed"], shape_id=shape["id"],
        family_id=shape["family_id"], rotation_degrees=shape["rotation_degrees"], complexity=shape["complexity"],
        termination_reason=metrics["termination_reason"], total_steps=metrics["total_steps"],
        total_reward=metrics["total_reward"], quad_ratio=metrics["quad_ratio"], partition_valid=metrics["partition_valid"],
        remaining_blocks=statuses["remaining"], failed_blocks=statuses["failed"],
        unfinished_blocks=sum(statuses.values()), min_unfinished_area_fraction=min(observed_areas, default=None),
        unfinished_with_valid_candidate=counts["unfinished_with_valid_candidate"],
        unfinished_with_immediate_quad_candidate=counts["unfinished_with_immediate_quad_candidate"],
        unfinished_with_cut_exception=counts["unfinished_with_cut_exception"],
        unfinished_gaining_candidate_with_wider_angles=counts["unfinished_gaining_candidate_with_wider_angles"],
        invalid_steps=counts["invalid_steps"],
        invalid_steps_with_valid_alternative=counts["invalid_steps_with_valid_alternative"],
        invalid_steps_with_cut_exception=counts["invalid_steps_with_cut_exception"],
        valid_steps=counts["valid_steps"], valid_steps_emitting_no_quad=counts["valid_steps_emitting_no_quad"],
        candidate_exception_evaluations=sum(rejects.values()),
    )


def summarize(failures, all_runs):
    counts = ("unfinished_blocks", "unfinished_with_valid_candidate", "unfinished_with_immediate_quad_candidate",
              "unfinished_with_cut_exception", "unfinished_gaining_candidate_with_wider_angles", "invalid_steps",
              "invalid_steps_with_valid_alternative", "invalid_steps_with_cut_exception", "valid_steps",
              "valid_steps_emitting_no_quad", "candidate_exception_evaluations")
    successful_rewards = [row["total_reward"] for row in all_runs if row["success"]]
    return dict(
        all_runs=len(all_runs), failures=len(failures),
        failure_termination_reasons=dict(Counter(row["termination_reason"] for row in failures)),
        failure_runs_with_invalid_steps=sum(row["invalid_steps"] > 0 for row in failures),
        failure_runs_with_no_valid_cut=sum(row["valid_steps"] == 0 for row in failures),
        failure_runs_with_no_valid_unfinished_candidate=sum(
            row["unfinished_with_valid_candidate"] == 0 for row in failures if row["unfinished_blocks"]),
        failure_runs_with_invalid_partition=sum(not row["partition_valid"] for row in failures),
        count_diagnostics={name: sum(row[name] for row in failures) for name in counts},
        mean_reward_among_successful=mean(successful_rewards) if successful_rewards else None,
        mean_reward_among_failures=mean(row["total_reward"] for row in failures) if failures else None,
        minimum_unfinished_area_fraction=min((row["min_unfinished_area_fraction"] for row in failures
                                              if row["min_unfinished_area_fraction"] is not None), default=None),
    )


def diagnose_arm(heldout, arm, wider_angles):
    config = read_json(ROOT / "configs" / f"{arm}.json")["training"]
    angles = tuple(config["action_angles"])
    failures = []
    all_runs = []
    checkpoint_digests = {}
    for seed in config["seeds"]:
        path = heldout / arm / f"seed_{seed}"
        provenance = read_json(path / "provenance.json")
        traces = sorted((path / "history").glob("*.json"))
        if (len(traces) != 60 or len(traces) != provenance["records"] or provenance["seed"] != seed
                or tuple(provenance["action_angles"]) != angles or provenance["manual_rule_fallback"]
                or provenance["checkpoint_episode"] != config["formal_episodes"]):
            raise ValueError(f"Incomplete or incompatible held-out records for {arm}, seed {seed}")
        checkpoint_digests[str(seed)] = provenance["checkpoint_sha256"]
        for trace_path in traces:
            history = read_json(trace_path)
            metrics = history["metrics"]
            if (metrics["arm"], metrics["random_seed"], metrics["shape_id"]) != (arm, seed, trace_path.stem):
                raise ValueError(f"Unexpected trace identity at {trace_path}")
            metrics["rotation_degrees"] = history["shape"]["rotation_degrees"]
            all_runs.append(metrics)
            if not metrics["success"]:
                failures.append(diagnostic_row(history, angles, wider_angles, config["max_steps"]))
    report = dict(arm=arm, angles=angles, checkpoint_episode=config["formal_episodes"],
                  checkpoint_sha256=checkpoint_digests, manual_rule_fallback=False,
                  max_steps=config["max_steps"], overall=summarize(failures, all_runs), by_rotation={})
    for angle in (0, 45):
        report["by_rotation"][str(angle)] = summarize([r for r in failures if r["rotation_degrees"] == angle],
                                                       [r for r in all_runs if r["rotation_degrees"] == angle])
    return failures, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=("Baseline", "Ours"), default=("Baseline", "Ours"))
    parser.add_argument("--heldout", type=Path, default=ROOT / "results/heldout")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/failure_diagnostics")
    args = parser.parse_args()
    wider_angles = tuple(read_json(ROOT / "configs/Ours.json")["training"]["action_angles"])
    reports = {arm: diagnose_arm(args.heldout, arm, wider_angles) for arm in args.arms}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for arm, (failures, report) in reports.items():
        (args.output_dir / f"{arm}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                     encoding="utf-8")
        if failures:
            with (args.output_dir / f"{arm}.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(failures[0]))
                writer.writeheader()
                writer.writerows(failures)
        print(f"{arm}: {report['overall']['failures']}/{report['overall']['all_runs']} held-out failures audited")


if __name__ == "__main__":
    main()
