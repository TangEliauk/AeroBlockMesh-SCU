"""Freeze distinct geometry families for the formal oblique-cut comparison."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_generator import combine_rectangles, generate_random_rectangles
from protocol import (CONFIG_PATH, ROOT, SPLITS, geometry_record, read_json, read_shapes, sha256,
                      shape_path, with_diagonal_variants, write_json)

SEED = 20261130
FRESH_SPLIT = "holdout"


def verified_original_hashes():
    original = read_json(ROOT / "datasets/manifest.json")["hashes"]
    actual = {split: sha256(shape_path(split)) for split in SPLITS}
    if actual != original:
        raise ValueError("Existing dataset files no longer match their manifest")
    return actual


def verify_holdout():
    original_hashes = verified_original_hashes()
    manifest = read_json(shape_path(FRESH_SPLIT).with_name("manifest.json"))
    if (manifest["existing_split_sha256"] != original_hashes
            or manifest["protocol_sha256"] != sha256(CONFIG_PATH)
            or manifest["shape_sha256"] != sha256(shape_path(FRESH_SPLIT))):
        raise ValueError("Holdout files no longer match the frozen protocol")
    previous = {row["geometry_signature"] for split in SPLITS for row in read_shapes(split)}
    rows = read_shapes(FRESH_SPLIT)
    unique = {row["geometry_signature"] for row in rows}
    if len(unique) != len(rows) or previous & unique:
        raise ValueError("The fresh holdout reuses existing geometry")
    rows_by_family = Counter((row["family_id"], row["rotation_degrees"]) for row in rows)
    if rows_by_family != Counter({(family, rotation): 1 for family, _ in rows_by_family for rotation in (0, 45)}):
        raise ValueError("Each holdout family must have both rotations exactly once")
    return manifest


def freeze():
    previous_hashes = verified_original_hashes()
    destination = shape_path(FRESH_SPLIT)
    path = destination.with_name("manifest.json")
    if destination.exists() or path.exists():
        print(verify_holdout(), flush=True)
        return
    dataset = read_json(CONFIG_PATH)["dataset"]
    bounds = dataset["reflex_bounds"]
    quota = {level: dataset["test_count_per_complexity"] for level in bounds}
    used = {row["geometry_signature"] for split in SPLITS for row in read_shapes(split)}
    rng = random.Random(SEED)
    counts = Counter()
    rejections = Counter()
    families = []
    for attempt in range(1, dataset["maximum_attempts_per_split"] + 1):
        rects = generate_random_rectangles(rng.randint(3, 10), dataset["grid_size"], rng=rng)
        polygon = combine_rectangles(rects)
        if polygon.geom_type == "MultiPolygon":
            polygon = max(polygon.geoms, key=lambda part: part.area)
        try:
            row = geometry_record(polygon, FRESH_SPLIT, len(families) + 1, SEED, bounds)
        except ValueError:
            rejections["invalid"] += 1
            continue
        level = row["complexity"]
        if level not in quota or counts[level] == quota[level]:
            rejections["outside_or_quota"] += 1
            continue
        duplicate_check = with_diagonal_variants([row], bounds)
        signatures = {part["geometry_signature"] for part in duplicate_check}
        if len(signatures) != 2 or used & signatures:
            rejections["duplicate"] += 1
            continue
        counts[level] += 1
        families.append(row)
        used.update(signatures)
        if dict(counts) == quota:
            break
    if dict(counts) != quota:
        raise RuntimeError(f"Holdout quota not met: {dict(counts)} in {attempt} attempts")
    shapes = with_diagonal_variants(families, bounds)
    write_json(destination, shapes)
    write_json(path, dict(seed=SEED, source_family_counts=counts, rotations_degrees=[0, 45], attempts=attempt,
                          rejections=rejections, shape_sha256=sha256(destination),
                          protocol_sha256=sha256(CONFIG_PATH), existing_split_sha256=previous_hashes))
    print(verify_holdout(), flush=True)


if __name__ == "__main__":
    freeze()
