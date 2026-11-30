"""Evaluate the same validation-selected checkpoints with and without fallback."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from math import isclose
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import run_shape, write_csv
from geometry import cut_polygon, normalize_cut_angles
from protocol import CONFIG_PATH, ROOT, polygon_of, read_json, read_shapes, sha256, shape_path, write_json
from sac_agent import SACAgent
from train import seed_runtime

from freeze_holdout import FRESH_SPLIT, verified_original_hashes, verify_holdout

RESULTS = ROOT / "results/formal_oblique"
FINAL_RESULTS = RESULTS / "episode_2000"
SPLITS = (FRESH_SPLIT, "test")
METHODS = ("SAC", "SAC + Fallback")
SLUGS = ("sac", "sac_fallback")
CASE_COUNTS = ("success", "valid_diagonal_events", "valid_policy_diagonal_events", "valid_rule_diagonal_events",
               "policy_diagonal_proposals", "valid_policy_diagonal_runs", "valid_rule_diagonal_runs",
               "valid_diagonal_runs", "success_with_diagonal", "success_with_policy_diagonal",
               "fallback_used", "fallback_count")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_training(seed, config):
    settings = config["training"]
    log_dir = ROOT / "logs" / f"seed_{seed}"
    files = ROOT / "checkpoints" / f"seed_{seed}"
    expected = settings["formal_episodes"]
    checked = read_json(log_dir / f"checkpoint_load_episode_{expected}.json")
    run = read_json(log_dir / "run_config.json")
    logs = read_csv(log_dir / "training.csv")
    if not checked["matches_validation"] or checked["episode"] != expected:
        raise ValueError(f"Final {seed=} checkpoint failed reload verification")
    if run["seed"] != seed or run["settings"] != settings or run["config_sha256"] != sha256(CONFIG_PATH):
        raise ValueError(f"Different formal training configuration for {seed=}")
    for split in ("train", "validation"):
        if run[f"{split}_sha256"] != sha256(shape_path(split)):
            raise ValueError(f"Formal run {seed=} used different {split} shapes")
    for filename, digest in run["source_sha256"].items():
        if sha256(ROOT / "src" / filename) != digest:
            raise ValueError(f"Training source differs for {seed=}: {filename}")
    if [int(row["episode"]) for row in logs] != list(range(1, expected + 1)):
        raise ValueError(f"Expected exactly {expected} consecutive episodes for {seed=}")
    validation = [row for row in logs if row["validation_reward"]]
    if [int(row["episode"]) for row in validation] != [1, *range(settings["eval_interval"], expected + 1,
                                                               settings["eval_interval"])]:
        raise ValueError(f"Incomplete validation log for {seed=}")
    best = max(validation, key=lambda row: float(row["validation_reward"]))
    for episode in range(settings["checkpoint_interval"], expected + 1, settings["checkpoint_interval"]):
        if not (files / f"episode_{episode:04d}.pt").is_file():
            raise FileNotFoundError(f"Missing interval checkpoint for seed {seed} at episode {episode}")
    if not (files / "final_model.pt").is_file():
        raise FileNotFoundError(f"Missing final checkpoint for seed {seed}")
    return (files / "best_model.pt",
            dict(episodes=expected, best_episode=int(best["episode"]), best_reward=float(best["validation_reward"]),
                 best_validation_success=float(best["validation_success_rate"]),
                 final_validation_success=checked["validation_success_rate"],
                 elapsed_seconds=float(logs[-1]["elapsed_time_seconds"])))


def diagonal(angle):
    return not isclose(angle % 90.0, 0.0, abs_tol=1e-10)


def summarize_trace(split, history, angles):
    row = history["shape"]
    metrics = history["metrics"]
    events = history["events"]
    counts = Counter()
    by_angle = defaultdict(Counter)
    for step, event in enumerate(events, 1):
        proposed_angle, executed_angle = (event[f"{kind}_angle_degrees"] for kind in ("proposed", "executed"))
        if (event["step"] != step or angles[event["proposed_direction"]] != proposed_angle
                or angles[event["executed_direction"]] != executed_angle):
            raise ValueError(f"Broken action encoding for {row['id']=}, {step=}")
        fallback = event["fallback"]
        if fallback:
            if metrics["method"] != METHODS[1] or not event["original_invalid"] or event["executed_invalid"]:
                raise ValueError(f"Invalid fallback for {row['id']=}, {step=}")
        elif (event["proposed_vertex"] != event["executed_vertex"] or proposed_angle != executed_angle
              or event["original_invalid"] != event["executed_invalid"]):
            raise ValueError(f"Unreported fallback for {row['id']=}, {step=}")
        counts["fallback_count"] += fallback
        if diagonal(proposed_angle):
            counts["policy_diagonal_proposals"] += 1
            by_angle[proposed_angle]["policy_proposals"] += 1
        if diagonal(executed_angle) and not event["executed_invalid"]:
            active = polygon_of({"coordinates": event["active_coordinates"]})
            parts = cut_polygon(active, event["executed_vertex"], executed_angle)
            if len(parts) <= 1 or len(parts) != len(event["new_parts"]):
                raise ValueError(f"History reports an unverified diagonal for {row['id']=}, {step=}")
            source = "rule" if fallback else "policy"
            counts[f"valid_{source}_diagonal_events"] += 1
            by_angle[executed_angle][f"{source}_effective"] += 1
    if len(events) != metrics["total_steps"] or counts["fallback_count"] != metrics["fallback_count"]:
        raise ValueError(f"History totals differ for {row['id']=}")
    policy_diagonal = counts["valid_policy_diagonal_events"]
    rule_diagonal = counts["valid_rule_diagonal_events"]
    has_diagonal = bool(policy_diagonal or rule_diagonal)
    result = dict(split=split, family_id=row["family_id"], rotation_degrees=row["rotation_degrees"], **metrics,
                  valid_diagonal_events=policy_diagonal + rule_diagonal,
                  valid_policy_diagonal_events=policy_diagonal, valid_rule_diagonal_events=rule_diagonal,
                  policy_diagonal_proposals=counts["policy_diagonal_proposals"],
                  valid_policy_diagonal_runs=int(bool(policy_diagonal)),
                  valid_rule_diagonal_runs=int(bool(rule_diagonal)), valid_diagonal_runs=int(has_diagonal),
                  success_with_diagonal=int(metrics["success"] and has_diagonal),
                  success_with_policy_diagonal=int(metrics["success"] and bool(policy_diagonal)),
                  fallback_used=int(bool(counts["fallback_count"])))
    angle_rows = [dict(split=split, random_seed=metrics["random_seed"], shape_id=row["id"],
                       rotation_degrees=row["rotation_degrees"], method=metrics["method"], angle_degrees=angle,
                       policy_proposals=by_angle[angle]["policy_proposals"],
                       policy_effective=by_angle[angle]["policy_effective"],
                       rule_effective=by_angle[angle]["rule_effective"])
                  for angle in angles if diagonal(angle)]
    return result, angle_rows


def compare_pair(shape, split, seed, histories, measurements):
    pure, assisted = histories
    steps_until_fallback = next((i for i, event in enumerate(assisted["events"]) if event["fallback"]), None)
    if steps_until_fallback is None:
        if pure["events"] != assisted["events"]:
            raise ValueError(f"Deterministic traces diverged without fallback for seed {seed}, {shape['id']}")
    else:
        i = steps_until_fallback
        keys = ("active_coordinates", "proposed_vertex", "proposed_direction", "original_invalid")
        if (pure["events"][:i] != assisted["events"][:i] or i >= len(pure["events"])
                or any(pure["events"][i][key] != assisted["events"][i][key] for key in keys)):
            raise ValueError(f"Paired traces diverged before first replacement for seed {seed}, {shape['id']}")
    a, b = measurements
    return dict(split=split, shape_id=shape["id"], family_id=shape["family_id"],
                rotation_degrees=shape["rotation_degrees"], complexity=shape["complexity"], random_seed=seed,
                pure_success=a["success"], fallback_success=b["success"],
                success_delta=b["success"] - a["success"],
                pure_quad_ratio=a["quad_ratio"], fallback_quad_ratio=b["quad_ratio"],
                pure_valid_diagonal_events=a["valid_policy_diagonal_events"],
                fallback_valid_policy_diagonal_events=b["valid_policy_diagonal_events"],
                fallback_valid_rule_diagonal_events=b["valid_rule_diagonal_events"],
                first_fallback_step=steps_until_fallback + 1 if steps_until_fallback is not None else None)


def evaluation_scope(final):
    return (FINAL_RESULTS, (FRESH_SPLIT,)) if final else (RESULTS, SPLITS)


def evaluate_seed(seed, device, *, final=False):
    config = read_json(CONFIG_PATH)
    verify_holdout()
    checkpoint, training = verify_training(seed, config)
    destination, splits = evaluation_scope(final)
    selected_episode = training["episodes"] if final else training["best_episode"]
    if final:
        checkpoint = checkpoint.with_name(f"episode_{selected_episode:04d}.pt")
    seed_runtime(seed, 1)
    agent = SACAgent.from_checkpoint(checkpoint, device=device).eval()
    angles = normalize_cut_angles(config["training"]["action_angles"])
    if (agent.metadata["episode"] != selected_episode or agent.metadata["config_sha256"] != sha256(CONFIG_PATH)
            or agent.config["action_angles"] != angles or agent.metadata["seed"] != seed):
        raise ValueError(f"Checkpoint mismatches the selected episode or action configuration for {seed=}")
    output = destination / "shards" / f"seed_{seed}"
    rollouts, pairs, angle_rows = [], [], []
    for split in splits:
        shapes = read_shapes(split)
        for shape in shapes:
            pair_rows, histories = [], []
            for method, slug in zip(METHODS, SLUGS, strict=True):
                _, history = run_shape(shape, method, seed, config, agent=agent, record=True)
                measured, tally = summarize_trace(split, history, angles)
                write_json(destination / "history" / split / f"seed_{seed}" / slug / f"{shape['id']}.json", history)
                rollouts.append(measured)
                angle_rows.extend(tally)
                pair_rows.append(measured)
                histories.append(history)
            pairs.append(compare_pair(shape, split, seed, histories, pair_rows))
        print(f"seed {seed} | episode {selected_episode} | {split}: {len(shapes)} paired cases", flush=True)
    write_csv(output / "rollouts.csv", rollouts)
    write_csv(output / "paired.csv", pairs)
    write_csv(output / "angles.csv", angle_rows)
    write_json(output / "provenance.json",
               dict(seed=seed, device=device, action_angles=angles, config_sha256=sha256(CONFIG_PATH),
                    test_sha256={split: sha256(shape_path(split)) for split in splits},
                    checkpoint_sha256=sha256(checkpoint), checkpoint=str(checkpoint.relative_to(ROOT)),
                    selected_episode=selected_episode, fixed_final_episode=final, **training))


def grouped_summary(rollouts):
    groups = defaultdict(list)
    for row in rollouts:
        for rotation in ("all", row["rotation_degrees"]):
            for seed in ("all", row["random_seed"]):
                groups[(row["split"], rotation, seed, row["method"])].append(row)
    comparison = []
    for (split, rotation, seed, method), rows in groups.items():
        total = {key: sum(int(row[key]) for row in rows) for key in CASE_COUNTS}
        comparison.append(dict(split=split, rotation_degrees=rotation, random_seed=seed, method=method,
                               n_runs=len(rows), **total, success_rate=total["success"] / len(rows),
                               valid_diagonal_rate=total["valid_diagonal_runs"] / len(rows),
                               average_quad_ratio=mean(float(row["quad_ratio"]) for row in rows),
                               average_steps=mean(int(row["total_steps"]) for row in rows),
                               partition_valid=sum(int(row["partition_valid"]) for row in rows)))
    return comparison


def consolidate(*, final=False):
    config = read_json(CONFIG_PATH)
    verify_holdout()
    original = verified_original_hashes()
    destination, splits = evaluation_scope(final)
    rollouts, pairs, angles, checkpoints = [], [], [], {}
    for seed in config["training"]["seeds"]:
        path = destination / "shards" / f"seed_{seed}"
        provenance = read_json(path / "provenance.json")
        checkpoint, training = verify_training(seed, config)
        if final:
            checkpoint = checkpoint.with_name(f"episode_{training['episodes']:04d}.pt")
        if (provenance["checkpoint_sha256"] != sha256(checkpoint)
                or provenance["config_sha256"] != sha256(CONFIG_PATH)
                or provenance["fixed_final_episode"] != final
                or provenance["test_sha256"] != {split: sha256(shape_path(split)) for split in splits}):
            raise ValueError(f"Completed inference data does not match sources for {seed=}")
        checkpoints[str(seed)] = provenance
        actual = read_csv(path / "rollouts.csv")
        matched = {(split, shape["id"], method) for split in splits for shape in read_shapes(split) for method in METHODS}
        if len(actual) != len(matched) or {(row["split"], row["shape_id"], row["method"]) for row in actual} != matched:
            raise ValueError(f"Missing or duplicate evaluation records for {seed=}")
        rollouts.extend(actual)
        pairs.extend(read_csv(path / "paired.csv"))
        angles.extend(read_csv(path / "angles.csv"))
    write_csv(destination / "case_metrics.csv", rollouts)
    write_csv(destination / "paired_metrics.csv", pairs)
    write_csv(destination / "angle_metrics.csv", angles)
    write_csv(destination / "summary.csv", grouped_summary(rollouts))
    write_json(destination / "provenance.json", dict(training_data=original, checkpoints=checkpoints,
                                                   records=len(rollouts), paired_records=len(pairs)))
    print(f"{len(rollouts)} rollouts, {len(pairs)} paired cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--consolidate", action="store_true")
    parser.add_argument("--final-episode", action="store_true", help="Pair the fixed final checkpoints on the fresh holdout")
    args = parser.parse_args()
    seeds = read_json(CONFIG_PATH)["training"]["seeds"]
    if args.consolidate:
        consolidate(final=args.final_episode)
    elif args.seed is not None:
        if args.seed not in seeds:
            parser.error("Select a configured training seed")
        evaluate_seed(args.seed, args.device, final=args.final_episode)
    else:
        for seed in seeds:
            evaluate_seed(seed, args.device, final=args.final_episode)


if __name__ == "__main__":
    main()
