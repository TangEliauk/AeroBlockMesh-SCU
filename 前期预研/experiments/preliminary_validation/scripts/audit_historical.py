"""Recompute the historical evidence and independently audit geometry splits."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from math import fsum, hypot
from pathlib import Path
from statistics import mean, stdev

from shapely.geometry import Polygon
from shapely.ops import unary_union


SPLITS = ("train", "validation", "test", "typical", "holdout")
SEEDS = (42, 123, 2026)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_ring(points, scale_invariant):
    """Canonicalize a straight-sided ring using all of its edge-aligned frames."""
    edges = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:] + points[:1])]
    scale = sum(hypot(*edge) for edge in edges) if scale_invariant else 1.0
    candidates = []
    for dx, dy in edges:
        divisor = hypot(dx, dy) * scale
        for reflection in (1, -1):
            projected = [((x * dx + y * dy) / divisor, reflection * (y * dx - x * dy) / divisor)
                         for x, y in points]
            min_x = min(x for x, _ in projected)
            min_y = min(y for _, y in projected)
            ordered = tuple((round(x - min_x, 8), round(y - min_y, 8)) for x, y in projected)
            for ring in (ordered, tuple(reversed(ordered))):
                start = ring.index(min(ring))
                candidates.append(ring[start:] + ring[:start])
    return min(candidates)


def audit_splits(source, records):
    files = {split: sha256(source / "datasets" / split / "shapes.json") for split in SPLITS}
    original = {split: files[split] for split in SPLITS[:-1]}
    manifest = read_json(source / "datasets/manifest.json")
    holdout = read_json(source / "datasets/holdout/manifest.json")
    require(manifest["hashes"] == original == holdout["existing_split_sha256"], "Original split hash mismatch")
    require(holdout["shape_sha256"] == files["holdout"], "Holdout hash mismatch")
    require(holdout["protocol_sha256"] == sha256(source / "configs/experiment.json"), "Configuration hash mismatch")
    report = {}
    keys = {mode: {} for mode in ("rigid", "similarity")}
    for split, rows in records.items():
        families = defaultdict(dict)
        for row in rows:
            rotations = families[row["family_id"]]
            rotation = row["rotation_degrees"]
            require(row["split"] == split and rotation not in rotations, f"Invalid membership in {split}")
            rotations[rotation] = row
        require(len({r["id"] for r in rows}) == len(rows), f"Repeated id in {split}")
        require(all(set(family) == {0, 45} for family in families.values()), f"Unpaired family in {split}")
        for family, pair in families.items():
            direct = [(0.75 * (x - y), 0.75 * (x + y)) for x, y in pair[0]["coordinates"]]
            min_x = min(x for x, _ in direct)
            min_y = min(y for _, y in direct)
            expected = {(x - min_x, y - min_y) for x, y in direct}
            require(expected == {tuple(p) for p in pair[45]["coordinates"]}, f"Incorrect companion in {family}")
        for mode in keys:
            signature_map = defaultdict(set)
            for row in rows:
                signature_map[canonical_ring(row["coordinates"], mode == "similarity")].add(row["family_id"])
            require(all(len(family_ids) == 1 for family_ids in signature_map.values()), f"Repeated family in {split}")
            keys[mode][split] = signature_map
        report[split] = {
            "sha256": files[split],
            "shapes": len(rows),
            "families": len(families),
            "rotations": dict(Counter(row["rotation_degrees"] for row in rows)),
            "difficulty_per_orientation": dict(Counter(pair[0]["complexity"] for pair in families.values())),
            "unique_rigid_rings": len(keys["rigid"][split]),
            "unique_similarity_rings": len(keys["similarity"][split]),
        }
        require(len(keys["similarity"][split]) == len(families), f"Similar companion mismatch in {split}")
    cross_split = {}
    for mode, signature_maps in keys.items():
        cross_split[mode] = {}
        for a, b in combinations(SPLITS, 2):
            matches = signature_maps[a].keys() & signature_maps[b].keys()
            cross_split[mode][f"{a}/{b}"] = len(matches)
    require(not any(any(overlaps.values()) for overlaps in cross_split.values()), "Cross-split geometry matches found")
    return {"splits": report, "shared_rings": cross_split, "holdout_generation_seed": holdout["seed"],
            "companion_uniform_scale": 0.75 * 2**0.5, "rounding_decimals": 8}


def audit_training(source, records):
    source_hashes = {path.name: sha256(path) for path in sorted((source / "src").glob("*.py"))}
    for field in ("train", "validation"):
        require(records[field] and all(r["split"] == field for r in records[field]), f"Missing {field}")
    expected_validation = {1, *range(50, 2001, 50)}
    report = {}
    for seed in SEEDS:
        folder = source / "logs" / f"seed_{seed}"
        config = read_json(folder / "run_config.json")
        log = read_csv(folder / "training.csv")
        validators = {int(row["episode"]): row for row in log if row["validation_reward"]}
        require(config["seed"] == seed and config["source_sha256"] == source_hashes, f"Source hash mismatch, seed {seed}")
        require(config["config_sha256"] == sha256(source / "configs/experiment.json"), f"Config hash mismatch, seed {seed}")
        require([int(row["episode"]) for row in log] == list(range(1, 2001)), f"Incomplete training log, seed {seed}")
        require({int(row["random_seed"]) for row in log} == {seed}, f"Incorrect training seed {seed}")
        require({row["shape_id"] for row in log} == {row["id"] for row in records["train"]}, f"Unexpected training data, seed {seed}")
        require(set(validators) == expected_validation, f"Incomplete validation log, seed {seed}")
        require(config["train_sha256"] == sha256(source / "datasets/train/shapes.json"), f"Train hash mismatch, seed {seed}")
        require(config["validation_sha256"] == sha256(source / "datasets/validation/shapes.json"), f"Validation hash mismatch, seed {seed}")
        for episode, summary in validators.items():
            validation = read_csv(folder / "validation" / f"episode_{episode:04d}.csv")
            require(len(validation) == len(records["validation"]) and
                    {row["shape_id"] for row in validation} == {row["id"] for row in records["validation"]},
                    f"Unexpected validation data, seed {seed}, episode {episode}")
            for detail_key, summary_key in (("total_reward", "validation_reward"), ("quad_ratio", "validation_quad_ratio"),
                                            ("success", "validation_success_rate")):
                require(abs(mean(float(row[detail_key]) for row in validation) - float(summary[summary_key])) < 1e-10,
                        f"Validation aggregate mismatch, seed {seed}, episode {episode}, {summary_key}")
        reload = read_json(folder / "checkpoint_load_episode_2000.json")
        require(reload["episode"] == 2000 and reload["matches_validation"], f"Final reload verification absent, seed {seed}")
        for name in ("validation_reward", "validation_quad_ratio", "validation_success_rate"):
            require(reload[name] == float(validators[2000][name]), f"Reload metric mismatch, seed {seed}, {name}")
        best = max(validators, key=lambda item: (float(validators[item]["validation_reward"]), -item))
        report[str(seed)] = {
            "training_episodes": len(log), "validation_check_rounds": len(validators),
            "validation_shapes_per_round": len(records["validation"]), "best_validation_episode": best,
            "best_validation_reward": float(validators[best]["validation_reward"]),
            "final_reload": reload, "python": config["python"], "gpu": config["gpu"],
            "library_versions": config["library_versions"], "training_log_sha256": sha256(folder / "training.csv"),
            "run_config_sha256": sha256(folder / "run_config.json"),
        }
    return {"seeds": report, "seed_count": len(report),
            "total_episodes": sum(item["training_episodes"] for item in report.values()),
            "source_sha256": source_hashes}


def verify_rollouts(source, directory, records, training, fixed, tolerance):
    provenance = read_json(directory / "provenance.json")
    splits = ("holdout",) if fixed else ("holdout", "test")
    for seed in SEEDS:
        row = provenance["checkpoints"][str(seed)]
        expected_episode = 2000 if fixed else training["seeds"][str(seed)]["best_validation_episode"]
        require(row["selected_episode"] == expected_episode and row["fixed_final_episode"] == fixed,
                f"Wrong evaluation checkpoint, seed {seed}")
        require(row["config_sha256"] == sha256(source / "configs/experiment.json"), f"Eval config mismatch, seed {seed}")
        require(row["checkpoint_sha256"] == sha256(source / row["checkpoint"].replace("\\", "/")),
                f"Weight hash mismatch, seed {seed}")
        require(row["test_sha256"] == {split: sha256(source / "datasets" / split / "shapes.json") for split in splits},
                f"Eval split hash mismatch, seed {seed}")
    for split, expected_hash in provenance["training_data"].items():
        require(sha256(source / "datasets" / split / "shapes.json") == expected_hash, f"Evaluation hash mismatch for {split}")
    groups = defaultdict(list)
    shape_rows = {(split, item["id"]): item for split in splits for item in records[split]}
    combinations_expected = {(split, item["id"], seed, method) for split in splits for item in records[split]
                             for seed in SEEDS for method in ("SAC", "SAC + Fallback")}
    data = read_csv(directory / "case_metrics.csv")
    require(len(data) == len(combinations_expected) == provenance["records"], f"Unexpected run count in {directory}")
    for row in data:
        split, shape_id, seed, method = row["split"], row["shape_id"], int(row["random_seed"]), row["method"]
        combinations_expected.remove((split, shape_id, seed, method))
        mode = "sac" if method == "SAC" else "sac_fallback"
        history = read_json(directory / "history" / split / f"seed_{seed}" / mode / f"{shape_id}.json")
        metrics = history["metrics"]
        require((history["shape"]["id"], metrics["random_seed"], metrics["method"]) == (shape_id, seed, method),
                f"Unexpected history identity in {directory}, {shape_id}, {seed}, {method}")
        require(history["shape"] == shape_rows[split, shape_id], f"Historical input coordinates changed for {shape_id}")
        original = Polygon(history["shape"]["coordinates"])
        blocks = [Polygon(block["coordinates"]) for block in history["final_blocks"]]
        combined = unary_union(blocks)
        coverage = original.symmetric_difference(combined).area / original.area
        overlap = max(0, fsum(block.area for block in blocks) - combined.area) / original.area
        partition_valid = bool(blocks) and all(block.is_valid and block.area > 0 for block in blocks)
        partition_valid = partition_valid and coverage <= tolerance and overlap <= tolerance
        require(abs(coverage - metrics["area_conservation_error"]) <= 1e-12 and
                abs(overlap - metrics["overlap_area_ratio"]) <= 1e-12 and
                partition_valid == bool(metrics["partition_valid"]), f"Geometric audit mismatch for {shape_id}")
        for key in ("success", "total_steps", "fallback_count", "quad_ratio", "total_reward", "partition_valid",
                    "area_conservation_error", "overlap_area_ratio"):
            require(float(row[key]) == metrics[key], f"History/CSV mismatch {key}, {shape_id}, {seed}, {method}")
        diag = Counter()
        for event in history["events"]:
            if event["executed_angle_degrees"] in (45, 135) and not event["executed_invalid"]:
                require(len(event["new_parts"]) >= 2, "Effective diagonal without at least two child polygons")
                diag[(event["fallback"], int(event["executed_angle_degrees"]))] += 1
        for origin, fallback in (("policy", False), ("rule", True)):
            events = sum(diag[fallback, angle] for angle in (45, 135))
            require(events == int(row[f"valid_{origin}_diagonal_events"]), f"Historical diagonal mismatch for {shape_id}")
            require(bool(events) == bool(int(row[f"valid_{origin}_diagonal_runs"])), f"Historical diagonal-run mismatch for {shape_id}")
        require(sum(diag.values()) == int(row["valid_diagonal_events"]), "Total effective diagonal count mismatch")
        require(bool(diag) == bool(int(row["valid_diagonal_runs"])), "Total effective diagonal-run count mismatch")
        require(method != "SAC" or not int(row["fallback_count"]), "Pure SAC contains rule fallback")
        groups[(split, method)].append((row, diag))
    require(not combinations_expected, f"Missing expected run identities in {directory}")
    report = []
    for (split, method), group in sorted(groups.items()):
        rows = [row for row, _ in group]
        total = len(group)
        count = sum(int(row["success"]) for row in rows)
        seed_success = {seed: mean(int(row["success"]) for row in rows if int(row["random_seed"]) == seed) for seed in SEEDS}
        report.append(dict(split=split, method=method, distinct_shapes=len(records[split]), runs=total,
                           success_count=count, success_rate=count / total, seed_success_sample_sd=stdev(seed_success.values()),
                           seed_success_rates=seed_success,
                           quad_ratio=mean(float(r["quad_ratio"]) for r in rows),
                           mean_reward=mean(float(r["total_reward"]) for r in rows),
                           mean_steps=mean(int(r["total_steps"]) for r in rows),
                           valid_diagonal_runs=sum(int(r["valid_diagonal_runs"]) for r in rows),
                           valid_policy_diagonal_runs=sum(int(r["valid_policy_diagonal_runs"]) for r in rows),
                           valid_policy_diagonal_events=sum(int(r["valid_policy_diagonal_events"]) for r in rows),
                           valid_policy_diagonals_by_angle={a: sum(diag[False, a] for _, diag in group) for a in (45, 135)},
                           valid_rule_diagonals_by_angle={a: sum(diag[True, a] for _, diag in group) for a in (45, 135)},
                           area_passes=sum(float(r["area_conservation_error"]) <= tolerance for r in rows),
                           nonoverlap_passes=sum(float(r["overlap_area_ratio"]) <= tolerance for r in rows),
                           partition_passes=sum(int(r["partition_valid"]) for r in rows),
                           max_coverage_error=max(float(r["area_conservation_error"]) for r in rows),
                           max_overlap=max(float(r["overlap_area_ratio"]) for r in rows),
                           termination_counts=dict(Counter(r["termination_reason"] for r in rows))))
    return dict(records=report, case_metrics_sha256=sha256(directory / "case_metrics.csv"),
                provenance_sha256=sha256(directory / "provenance.json"), checkpoints=provenance["checkpoints"])


def main():
    target = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=target.parents[1] / "DiPrete2023_Oblique")
    parser.add_argument("--output", type=Path, default=target / "results/historical_audit.json")
    args = parser.parse_args()
    source = args.source.resolve()
    shapes = {split: read_json(source / "datasets" / split / "shapes.json") for split in SPLITS}
    dataset_report = audit_splits(source, shapes)
    training = audit_training(source, shapes)
    directory = source / "results/formal_oblique"
    tolerance = read_json(source / "configs/experiment.json")["evaluation"]["relative_geometry_tolerance"]
    best = verify_rollouts(source, directory, shapes, training, False, tolerance)
    fixed = verify_rollouts(source, directory / "episode_2000", shapes, training, True, tolerance)
    groups = best["records"] + fixed["records"]
    totals = {name: sum(g[name] for g in groups) for name in ("runs", "area_passes", "nonoverlap_passes", "partition_passes")}
    report = dict(data=dataset_report, training=training, validation_best=best, fixed_episode_2000=fixed,
                  logged_partition_audit=totals, relative_geometry_tolerance=tolerance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
