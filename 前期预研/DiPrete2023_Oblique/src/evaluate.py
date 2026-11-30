"""Evaluate four policies with the same environment and geometric audit."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import math
import random
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch
from shapely.ops import unary_union

from environment import BlockDecompositionEnv
from geometry import compute_aspect_ratio, cut_polygon, is_quadrilateral
from protocol import CONFIG_PATH, ROOT, polygon_of, read_json, read_shapes, sha256, write_json
from sac_agent import SACAgent

METHODS = ("Random", "Rule-based", "SAC", "SAC + Fallback")
SUMMARY_METRICS = ("quad_ratio", "success", "invalid_action_rate", "total_steps", "average_aspect_ratio")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No data for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def policy_proposal(agent, state, deterministic=True):
    graph = state["graph"]
    vertex = agent.select_vertex(graph["node_features"], graph["edge_index"], graph["node_positions"],
                                 graph["is_model_vertex"], deterministic)
    return vertex, agent.select_action(graph["observations"][vertex], deterministic)


def candidates(state, action_angles):
    return [(int(vertex), direction)
            for vertex in np.flatnonzero(state["graph"]["is_model_vertex"])
            for direction in range(len(action_angles))]


def valid_cut(state, proposal, action_angles):
    vertex, direction = proposal
    return len(cut_polygon(state["shape"], state["tri_vertices"][vertex], action_angles[direction])) > 1


def first_valid(state, choices, action_angles):
    return next((choice for choice in choices if valid_cut(state, choice, action_angles)), None)


def audit_partition(original, parts, relative_tolerance):
    combined = unary_union(parts)
    error = float(original.symmetric_difference(combined).area / original.area)
    overlap = max(0.0, math.fsum(block.area for block in parts) - combined.area) / original.area
    valid = bool(parts) and all(block.is_valid and block.area > 0 for block in parts)
    return error, overlap, valid and error <= relative_tolerance and overlap <= relative_tolerance


def block_geometry(block, status):
    return dict(status=status, coordinates=list(block.exterior.coords[:-1]),
                aspect_ratio=compute_aspect_ratio(block), area=block.area)


def run_shape(row, method, seed, config, agent=None, record=False):
    p = config["training"]
    env = BlockDecompositionEnv(p["max_steps"], p["max_consecutive_failures"], action_angles=p["action_angles"])
    angles = env.action_angles
    if method in ("SAC", "SAC + Fallback") and agent.config["action_angles"] != angles:
        raise ValueError("Checkpoint and evaluation must use the same ordered cut angles")
    shape = polygon_of(row)
    evaluation_seed = int.from_bytes(hashlib.sha256(f"{seed}:{row['id']}".encode()).digest()[:8], "big")
    rng = random.Random(evaluation_seed)
    start = perf_counter()
    state = env.reset(shape)
    invalid = fallbacks = 0
    events = []
    while state is not None:
        options = candidates(state, angles)
        if method == "Random":
            proposed = rng.choice(options)
        elif method == "Rule-based":
            proposed = first_valid(state, options, angles) or options[0]
        else:
            proposed = policy_proposal(agent, state)
        proposal_invalid = not valid_cut(state, proposed, angles)
        invalid += proposal_invalid
        replacement = first_valid(state, options, angles) if method == "SAC + Fallback" and proposal_invalid else None
        fallbacks += replacement is not None
        executed = replacement or proposed
        before = state
        state, reward, done, info = env.step(*executed)
        if record:
            actual = env.episode_history[-1]
            events.append(dict(step=env.step_count,
                               active_coordinates=list(before["shape"].exterior.coords[:-1]),
                               proposed_vertex=before["tri_vertices"][proposed[0]].tolist(),
                               proposed_direction=proposed[1], proposed_angle_degrees=angles[proposed[1]],
                               original_invalid=proposal_invalid,
                               executed_vertex=info["vertex_pos"], executed_direction=executed[1],
                               executed_angle_degrees=info["angle_degrees"],
                               executed_invalid=info["invalid_cut"], fallback=replacement is not None,
                               reward=reward, result=info["result"],
                               new_parts=[block_geometry(part, "quadrilateral" if is_quadrilateral(part) else "intermediate")
                                          for part in actual["parts"]] if not actual["invalid_cut"] else []))
    elapsed = perf_counter() - start
    base = env.compute_episode_metrics()
    parts = env.get_decomposition_result()
    error, overlap, partition_valid = audit_partition(shape, parts, config["evaluation"]["relative_geometry_tolerance"])
    ratios = [compute_aspect_ratio(part) for part in parts]
    steps = base["steps"]
    row_metrics = dict(shape_id=row["id"], complexity=row["complexity"], method=method, random_seed=seed,
                       total_reward=base["total_reward"], number_of_blocks=len(parts),
                       number_of_quadrilateral_blocks=base["n_quads"], number_of_failed_blocks=base["n_failed"],
                       number_of_remaining_blocks=base["n_remaining"], quad_ratio=base["quad_ratio"],
                       success=int(base["success"] and partition_valid and base["n_quads"] == len(parts)),
                       total_steps=steps, invalid_actions=invalid, invalid_action_rate=invalid / steps if steps else 0.0,
                       fallback_count=fallbacks, average_aspect_ratio=mean(ratios), maximum_aspect_ratio=max(ratios),
                       area_conservation_error=error, overlap_area_ratio=overlap, partition_valid=int(partition_valid),
                       inference_time_seconds=elapsed, termination_reason=base["termination_reason"],
                       executed_invalid_actions=env.invalid_cuts)
    history = None
    if record:
        pending = ([env.current_shape] if env.current_shape is not None else []) + env.shape_queue
        blocks = ([block_geometry(part, "quadrilateral") for part in env.quadrilaterals]
                  + [block_geometry(part, "remaining") for part in pending]
                  + [block_geometry(part, "failed") for part in env.failed_shapes])
        history = dict(shape=row, metrics=row_metrics, events=events, final_blocks=blocks)
    return row_metrics, history


def summarize(rows):
    result = []
    for method in METHODS:
        per_seed = defaultdict(list)
        for row in rows:
            if row["method"] == method:
                per_seed[row["random_seed"]].append(row)
        for metric in SUMMARY_METRICS:
            seed_values = [mean(row[metric] for row in group) for group in per_seed.values()]
            result.append(dict(method=method, metric=metric, mean=mean(seed_values),
                               std=stdev(seed_values) if len(seed_values) > 1 else None,
                               n_seeds=len(per_seed), n_shapes=len(per_seed[next(iter(per_seed))]),
                               n_rollouts=sum(map(len, per_seed.values())),
                               per_seed_values=";".join(f"{seed}:{value:.10g}" for seed, value in zip(per_seed, seed_values))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke-seed", type=int, help="Evaluate a smoke checkpoint separately from formal results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = read_json(CONFIG_PATH)
    results = ROOT / "results"
    if args.smoke_seed is not None:
        if args.smoke_seed not in config["training"]["seeds"]:
            parser.error("Unknown smoke seed")
        results /= f"smoke_seed_{args.smoke_seed}"
    provenance = {}
    agents = {}
    seeds = config["training"]["seeds"] if args.smoke_seed is None else [args.smoke_seed]
    phase = "formal" if args.smoke_seed is None else "smoke"
    for seed in seeds:
        group = f"seed_{seed}" if phase == "formal" else f"smoke_seed_{seed}"
        checkpoint = ROOT / "checkpoints" / group / "best_model.pt"
        final = checkpoint.with_name("final_model.pt")
        final_metadata = SACAgent._read_checkpoint(final, map_location="cpu")[0]["metadata"]
        if final_metadata["episode"] < config["training"][f"{phase}_episodes"]:
            raise ValueError(f"{phase} training is incomplete for seed {seed}")
        agent = SACAgent.from_checkpoint(checkpoint, device=args.device).eval()
        if agent.metadata["validation_sha256"] != sha256(ROOT / "datasets/validation/shapes.json"):
            raise ValueError(f"Checkpoint validation split mismatch for seed {seed}")
        agents[seed] = agent
        provenance[str(seed)] = dict(best_episode=agent.metadata["episode"], final_episode=final_metadata["episode"],
                                     best_checkpoint=str(checkpoint.relative_to(ROOT)), sha256=sha256(checkpoint))
    outputs = {}
    for split in ("test", "typical"):
        history = results / "decomposition_history" / split
        rows = []
        for seed, agent in agents.items():
            for method in METHODS:
                slug = method.lower().replace(" + ", "_").replace("-", "_")
                for shape in read_shapes(split):
                    row, record = run_shape(shape, method, seed, config, agent, record=True)
                    rows.append(row)
                    write_json(history / f"seed_{seed}" / slug / f"{shape['id']}.json", record)
        outputs[split] = rows
        filename = "evaluation_metrics.csv" if split == "test" else "typical_metrics.csv"
        write_csv(results / filename, rows)
        print(f"{split}: {len(rows)} measured rollouts", flush=True)
    write_csv(results / "comparison_summary.csv", summarize(outputs["test"]))
    write_json(results / "evaluation_provenance.json",
               dict(device=args.device, phase=phase, action_angles=config["training"]["action_angles"],
                    checkpoints=provenance, protocol_sha256=sha256(CONFIG_PATH),
                    test_sha256=sha256(ROOT / "datasets/test/shapes.json"),
                    typical_sha256=sha256(ROOT / "datasets/typical/shapes.json")))


if __name__ == "__main__":
    main()
