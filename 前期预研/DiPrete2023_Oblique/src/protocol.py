"""Frozen geometry data and experiment configuration shared by the runners."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import numpy as np
from shapely.geometry import Polygon

from data_generator import combine_rectangles, generate_random_rectangles, generate_simple_shapes
from geometry import normalize_polygon

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/experiment.json"
SPLITS = ("train", "validation", "test", "typical")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shape_path(split):
    return ROOT / "datasets" / split / "shapes.json"


def read_shapes(split):
    return read_json(shape_path(split))


def signature(corners):
    points = np.asarray(corners)
    variants = []
    for axes in (points, points[:, ::-1]):
        for signs in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            moved = axes * signs
            moved -= moved.min(axis=0)
            walk = [tuple(point) for point in moved.tolist()]
            first = walk.index(min(walk))
            ring = walk[first:] + walk[:first]
            variants.append(min(tuple(ring), tuple(ring[:1] + ring[:0:-1])))
    return hashlib.sha256(json.dumps(min(variants)).encode("utf-8")).hexdigest()


def geometry_record(shape, split, index, seed, bounds, name=None):
    shape = normalize_polygon(shape)
    coords = list(shape.exterior.coords[:-1])
    xy = np.asarray(coords)
    deltas = np.roll(xy, -1, axis=0) - xy
    previous = np.roll(deltas, 1, axis=0)
    cross = previous[:, 0] * deltas[:, 1] - previous[:, 1] * deltas[:, 0]
    reflex = int(np.count_nonzero(cross < 0))
    complexity = next((level for level, (lo, hi) in bounds.items() if lo <= reflex <= hi), "outside")
    return dict(id=f"{split}-{index:02d}", split=split, name=name, seed=seed,
                complexity=complexity, vertex_count=len(coords), reflex_count=reflex,
                area=shape.area, perimeter=shape.length, coordinates=coords, geometry_signature=signature(coords))


def with_diagonal_variants(shapes, bounds):
    """Add a 45-degree version to each split without splitting geometry families."""
    variants = []
    for row in shapes:
        row["family_id"] = row["id"]
        row["rotation_degrees"] = 0
        points = np.asarray(row["coordinates"])
        # The factor 3/4 keeps integer inputs on a dyadic lattice so that
        # neighboring diagonals and edge midpoints stay exactly collinear.
        diagonal = (points @ np.array(((1, 1), (-1, 1)))) * 0.75
        diagonal -= diagonal.min(axis=0)
        name = f"{row['name']}（斜置）" if row["name"] else None
        variant = geometry_record(Polygon(diagonal), row["split"], len(shapes) + len(variants) + 1,
                                  row["seed"], bounds, name)
        variant.update(family_id=row["id"], rotation_degrees=45)
        variants.append(variant)
    return shapes + variants


def build_datasets():
    config = read_json(CONFIG_PATH)["dataset"]
    used = {}
    outputs = {}
    statistics = {}
    difficulties = config["reflex_bounds"]
    for split in SPLITS[:3]:
        goal = (dict.fromkeys(difficulties, config["test_count_per_complexity"])
                if split == "test" else {"all": config[f"{split}_count"]})
        seed = config[f"{split}_seed"]
        rng = random.Random(seed)
        count = dict.fromkeys(goal, 0)
        rejected = dict(invalid=0, outside=0, duplicate=0, quota_filled=0)
        shapes = []
        for attempt in range(1, config["maximum_attempts_per_split"] + 1):
            n_rectangles = rng.randint(2 if split == "train" else 3, 10)
            polygon = combine_rectangles(generate_random_rectangles(n_rectangles, config["grid_size"], rng=rng))
            if polygon.geom_type == "MultiPolygon":
                polygon = max(polygon.geoms, key=lambda part: part.area)
            try:
                row = geometry_record(polygon, split, len(shapes) + 1, seed, difficulties)
            except ValueError:
                rejected["invalid"] += 1
                continue
            key = row["complexity"] if split == "test" else "all"
            if row["complexity"] == "outside":
                rejected["outside"] += 1
            elif row["geometry_signature"] in used:
                rejected["duplicate"] += 1
            elif count[key] >= goal[key]:
                rejected["quota_filled"] += 1
            else:
                used[row["geometry_signature"]] = row["id"]
                count[key] += 1
                shapes.append(row)
            if count == goal:
                break
        outputs[split] = shapes
        statistics[split] = dict(seed=seed, goal=goal, actual=count, attempts=attempt, rejected=rejected)
    names = ("L形", "T形", "U形", "十字形", "阶梯形", "Z形")
    typical = []
    for index, (name, polygon) in enumerate(zip(names, generate_simple_shapes(), strict=True), 1):
        row = geometry_record(polygon, "typical", index, None, difficulties, name)
        row["matches_random_split"] = used.get(row["geometry_signature"])
        typical.append(row)
    outputs["typical"] = typical
    outputs = {split: with_diagonal_variants(rows, difficulties) for split, rows in outputs.items()}
    for split, rows in outputs.items():
        write_json(shape_path(split), rows)
    manifest = dict(complexity=difficulties, signature="source families deduplicated under translation/quarter turns/reflection",
                    diagonal_transform="0.75 * (x-y, x+y), translated to the first quadrant",
                    final_counts={split: len(rows) for split, rows in outputs.items()},
                    statistics=statistics, hashes={split: sha256(shape_path(split)) for split in SPLITS},
                    split_members={split: [row["id"] for row in rows] for split, rows in outputs.items()})
    write_json(ROOT / "datasets/manifest.json", manifest)
    print(json.dumps(statistics, ensure_ascii=False), flush=True)
    if any(stat["actual"] != stat["goal"] for stat in statistics.values()):
        raise RuntimeError("Dataset quotas not met. Inspect datasets/manifest.json for counts and rejection reasons.")


def polygon_of(row):
    return Polygon(row["coordinates"])


if __name__ == "__main__":
    build_datasets()
