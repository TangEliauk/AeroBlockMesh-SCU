"""Replay a fixed trained policy on each member of a paired geometry holdout."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from importlib.metadata import version
from pathlib import Path
import platform
import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
WORKSPACE = EXPERIMENT.parents[1]
SOURCE = WORKSPACE / "DiPrete2023_Oblique"
sys.path.insert(0, str(SOURCE / "src"))
sys.path.insert(0, str(SOURCE / "analysis"))

import torch
from compare import summarize_trace, verify_training
from evaluate import audit_partition, run_shape, write_csv
from freeze_holdout import verify_holdout
from geometry import normalize_cut_angles
from protocol import CONFIG_PATH, polygon_of, read_json, sha256, shape_path, write_json
from sac_agent import SACAgent
from train import seed_runtime

ARMS = {"Baseline": [0, 90], "Ours": [0, 90, 45, 135]}
HOLDOUT = SOURCE / "datasets" / "holdout" / "shapes.json"


def source_path(path):
    try:
        return path.relative_to(WORKSPACE).as_posix()
    except ValueError:
        return str(path)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_holdout():
    verify_holdout()
    shapes = read_json(HOLDOUT)
    counts = Counter((row["family_id"], row["rotation_degrees"]) for row in shapes)
    families = {row["family_id"] for row in shapes}
    expected = {(family, angle): 1 for family in families for angle in (0, 45)}
    if len(families) != 30 or counts != expected or len({row["id"] for row in shapes}) != 60:
        raise ValueError("Expected 60 unique held-out configurations across 30 complete pairs")
    return shapes


def checkpoint_for(arm, seed, config, episode):
    if arm == "Ours":
        log_dir = SOURCE / "logs" / f"seed_{seed}"
        best, _ = verify_training(seed, config)
        checkpoint = best.with_name(f"episode_{episode:04d}.pt")
    else:
        log_dir = EXPERIMENT / "logs" / arm / f"seed_{seed}"
        checkpoint = EXPERIMENT / "checkpoints" / arm / f"seed_{seed}" / f"episode_{episode:04d}.pt"
        reload_check = read_json(log_dir / f"checkpoint_load_episode_{episode}.json")
        if reload_check["episode"] != episode or not reload_check["matches_validation"]:
            raise ValueError(f"Final checkpoint failed reload verification for {arm} seed {seed}")

    provenance = read_json(log_dir / "run_config.json")
    measured = read_csv(log_dir / "training.csv")
    if int(measured[-1]["episode"]) != episode:
        raise ValueError(f"Training has not reached the fixed {episode}-episode budget for {arm} seed {seed}")
    historical = read_csv(SOURCE / "logs" / f"seed_{seed}" / "training.csv")
    if [(row["episode"], row["shape_id"]) for row in measured] != [
        (row["episode"], row["shape_id"]) for row in historical
    ]:
        raise ValueError(f"Training geometry sampling order changed for {arm} seed {seed}")

    for split in ("train", "validation"):
        if provenance[f"{split}_sha256"] != sha256(shape_path(split)):
            raise ValueError(f"Training source split changed for {arm} seed {seed}: {split}")
    settings = dict(config["training"], action_angles=ARMS[arm])
    if provenance["seed"] != seed or provenance["settings"] != settings:
        raise ValueError(f"Unexpected matched training settings for {arm} seed {seed}")
    arm_config = EXPERIMENT / "configs" / f"{arm}.json"
    if provenance["config_sha256"] != sha256(arm_config):
        raise ValueError(f"Current config differs from the training config for {arm} seed {seed}")
    for name, digest in provenance["source_sha256"].items():
        if sha256(SOURCE / "src" / name) != digest:
            raise ValueError(f"Training core source changed for {arm} seed {seed}: {name}")
    return checkpoint, log_dir / "training.csv", provenance


def verify_loaded(agent, provenance, arm, seed, angles, episode):
    expected = {key: provenance[key] for key in ("seed", "config_sha256", "train_sha256", "validation_sha256")}
    expected["episode"] = episode
    if any(agent.metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Checkpoint provenance differs from training record for {arm} seed {seed}")
    optimizer = dict(provenance["optimizer_config"])
    optimizer["action_angles"] = normalize_cut_angles(optimizer["action_angles"])
    if agent.config["action_angles"] != angles or agent.config != optimizer:
        raise ValueError(f"Unexpected policy specification for {arm} seed {seed}")


def evaluate(arm, seed, device):
    original = read_json(CONFIG_PATH)
    episode = original["training"]["formal_episodes"]
    if seed not in original["training"]["seeds"]:
        raise ValueError(f"Unregistered training seed {seed}")
    checkpoint, training_log, training_provenance = checkpoint_for(arm, seed, original, episode)
    config = dict(original, training=dict(original["training"], action_angles=ARMS[arm]))
    angles = normalize_cut_angles(ARMS[arm])
    tolerance = config["evaluation"]["relative_geometry_tolerance"]
    shapes = read_holdout()
    seed_runtime(seed, 1)
    agent = SACAgent.from_checkpoint(checkpoint, device=device).eval()
    verify_loaded(agent, training_provenance, arm, seed, angles, episode)

    destination = EXPERIMENT / "results" / "heldout" / arm / f"seed_{seed}"
    provenance_path = destination / "provenance.json"
    if provenance_path.exists():
        raise FileExistsError(f"Completed evaluation already exists: {provenance_path}")
    rows = []
    angle_rows = []
    for shape in shapes:
        _, history = run_shape(shape, "SAC", seed, config, agent=agent, record=True)
        trace_metrics, by_angle = summarize_trace("holdout", history, angles)
        final_parts = [polygon_of(block) for block in history["final_blocks"]]
        area_error, overlap, valid = audit_partition(polygon_of(shape), final_parts, tolerance)
        if valid != bool(trace_metrics["partition_valid"]) or trace_metrics["fallback_count"]:
            raise ValueError(f"Geometry audit or fallback inconsistency for {arm} {seed} {shape['id']}")

        coverage_pass = bool(final_parts) and all(part.is_valid and part.area > 0 for part in final_parts)
        coverage_pass = coverage_pass and area_error <= tolerance
        trace_metrics.update(
            arm=arm,
            coverage_pass=int(coverage_pass),
            overlap_pass=int(overlap <= tolerance),
            valid_cuts=sum(not event["executed_invalid"] for event in history["events"]),
        )
        history["metrics"] = trace_metrics
        rows.append(trace_metrics)
        angle_rows.extend(dict(arm=arm, **row) for row in by_angle)
        write_json(destination / "history" / f"{shape['id']}.json", history)

    write_csv(destination / "rollouts.csv", rows)
    if angle_rows:
        write_csv(destination / "angles.csv", angle_rows)
    write_json(provenance_path, dict(
        arm=arm,
        seed=seed,
        checkpoint_episode=episode,
        checkpoint=source_path(checkpoint),
        checkpoint_sha256=sha256(checkpoint),
        training_log=source_path(training_log),
        training_log_sha256=sha256(training_log),
        training_config_sha256=training_provenance["config_sha256"],
        training_source_sha256=training_provenance["source_sha256"],
        train_sha256=training_provenance["train_sha256"],
        validation_sha256=training_provenance["validation_sha256"],
        holdout=source_path(HOLDOUT),
        holdout_sha256=sha256(HOLDOUT),
        action_angles=angles,
        manual_rule_fallback=False,
        relative_geometry_tolerance=tolerance,
        max_steps=config["training"]["max_steps"],
        max_consecutive_failures=config["training"]["max_consecutive_failures"],
        device=device,
        python=platform.python_version(),
        cuda_device=torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else None,
        library_versions={name: version(name) for name in (
            "torch", "torch-geometric", "torch-spline-conv", "numpy", "shapely", "triangle"
        )},
        records=len(rows),
    ))
    print(f"{arm} seed {seed} | episode {episode} | {len(rows)} complete held-out rollouts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluate(args.arm, args.seed, args.device)


if __name__ == "__main__":
    main()
