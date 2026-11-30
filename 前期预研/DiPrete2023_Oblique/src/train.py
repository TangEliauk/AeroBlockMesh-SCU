"""Train a seed on fixed geometry, with validation-only checkpoint selection."""
from __future__ import annotations

import argparse
import csv
import math
import os
import platform
import random
from importlib.metadata import version
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from environment import BlockDecompositionEnv
from evaluate import audit_partition, policy_proposal, run_shape, write_csv
from protocol import CONFIG_PATH, ROOT, polygon_of, read_json, read_shapes, sha256, shape_path, write_json
from sac_agent import SACAgent

FIELDS = ("episode", "random_seed", "shape_id", "train_reward", "train_quad_ratio", "episode_steps",
          "invalid_actions", "actor_loss", "critic1_loss", "critic2_loss", "value_loss", "optimizer_updates",
          "elapsed_time_seconds", "episode_time_seconds",
          "validation_reward", "validation_quad_ratio", "validation_success_rate")
LOSSES = ("actor_loss", "critic1_loss", "critic2_loss", "value_loss")


def seed_runtime(seed, threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def train_episode(agent, row, settings):
    started = perf_counter()
    env = BlockDecompositionEnv(settings["max_steps"], settings["max_consecutive_failures"],
                                action_angles=settings["action_angles"])
    state = env.reset(polygon_of(row))
    agent.train()
    while state is not None:
        vertex, direction = policy_proposal(agent, state, deterministic=False)
        following, reward, _, info = env.step(vertex, direction)
        next_state = env.get_bootstrap_state() if info["truncated"] else following
        agent.store_transition(
            dict(graph=state["graph"], vertex_idx=vertex, observation=state["graph"]["observations"][vertex]),
            direction, reward, dict(graph=next_state["graph"]) if next_state is not None else None,
            info["terminated"])
        state = following
    updates = [agent.update() for _ in range(settings["updates_per_episode"])]
    updates = [result for result in updates if result["updated"]]
    metrics = env.compute_episode_metrics()
    result = dict(train_reward=metrics["total_reward"], train_quad_ratio=metrics["quad_ratio"],
                  episode_steps=metrics["steps"], invalid_actions=metrics["invalid_cuts"],
                  optimizer_updates=len(updates), episode_time_seconds=perf_counter() - started)
    for key in LOSSES:
        value = mean(update[key] for update in updates) if updates else None
        if value is not None and not math.isfinite(value):
            raise FloatingPointError(f"{key} is nonfinite")
        result[key] = value
    return result


def validate(agent, rows, seed, config):
    agent.eval()
    measured = [run_shape(row, "SAC", seed, config, agent)[0] for row in rows]
    return dict(validation_reward=mean(row["total_reward"] for row in measured),
                validation_quad_ratio=mean(row["quad_ratio"] for row in measured),
                validation_success_rate=mean(row["success"] for row in measured)), measured


def train_seed(seed, device, config, target, threads, group, resume=False):
    settings = config["training"]
    train_rows, validation_rows = read_shapes("train"), read_shapes("validation")
    hashes = {f"{split}_sha256": sha256(shape_path(split)) for split in ("train", "validation")}
    manifest = read_json(ROOT / "datasets/manifest.json")
    if any(hashes[f"{split}_sha256"] != manifest["hashes"][split] for split in ("train", "validation")):
        raise ValueError("Training/validation data differs from the frozen manifest")
    provenance = dict(seed=seed, device=device, config_sha256=sha256(CONFIG_PATH), **hashes)
    seed_runtime(seed, threads)
    sampler = random.Random(seed)
    agent_args = ("obs_dim", "action_angles", "lr_actor", "lr_critic", "lr_value", "gamma", "tau",
                  "alpha", "replay_buffer_size", "batch_size", "actor_output_activation")
    checkpoint_dir = ROOT / "checkpoints" / group
    log_dir = ROOT / "logs" / group
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "training.csv"
    last_model = checkpoint_dir / "final_model.pt"
    first_episode, prior_time, best_reward = 1, 0.0, -float("inf")
    if resume:
        agent = SACAgent.from_checkpoint(last_model, device=device, restore_rng=True)
        meta = agent.metadata
        if any(meta.get(key) != expected for key, expected in provenance.items()):
            raise ValueError("Resume configuration, device, or data changed")
        with log_path.open(encoding="utf-8", newline="") as stream:
            log_rows = list(csv.DictReader(stream))
        if len(log_rows) != meta["episode"] or int(log_rows[-1]["episode"]) != meta["episode"]:
            raise ValueError("Training CSV does not end at the resume checkpoint")
        first_episode = meta["episode"] + 1
        prior_time = meta["elapsed_time_seconds"]
        best_reward = meta["best_validation_reward"]
        sampler.setstate(meta["sampler_state"])
    else:
        if log_path.exists() or last_model.exists():
            raise FileExistsError(f"Run exists already: {group}")
        agent = SACAgent(seed=seed, device=device, **{name: settings[name] for name in agent_args})
    write_json(log_dir / ("run_config.json" if not resume else f"resume_to_{target}.json"),
               dict(**provenance, phase=group, target_episodes=target, start_episode=first_episode, threads=threads,
                    optimizer_config=agent.config, settings=settings, python=platform.python_version(),
                    gpu=torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else None,
                    library_versions={name: version(name) for name in
                                      ("torch", "torch-geometric", "torch-spline-conv", "numpy", "shapely", "triangle", "matplotlib")},
                    source_sha256={path.name: sha256(path) for path in sorted((ROOT / "src").glob("*.py"))}))
    started = perf_counter()
    with log_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        if not resume:
            writer.writeheader()
        for episode in range(first_episode, target + 1):
            shape = sampler.choice(train_rows)
            row = dict(episode=episode, random_seed=seed, shape_id=shape["id"],
                       **train_episode(agent, shape, settings))
            improved = False
            if episode == 1 or episode % settings["eval_interval"] == 0:
                metrics, detail = validate(agent, validation_rows, seed, config)
                row.update(metrics)
                write_csv(log_dir / "validation" / f"episode_{episode:04d}.csv", detail)
                improved = row["validation_reward"] > best_reward
                if improved:
                    best_reward = row["validation_reward"]
            row["elapsed_time_seconds"] = prior_time + perf_counter() - started
            metadata = dict(**provenance, episode=episode, sampler_state=sampler.getstate(),
                            elapsed_time_seconds=row["elapsed_time_seconds"], best_validation_reward=best_reward)
            if improved:
                agent.save(checkpoint_dir / "best_model.pt", metadata, include_replay=False)
            if episode % settings["checkpoint_interval"] == 0:
                agent.save(checkpoint_dir / f"episode_{episode:04d}.pt", metadata, include_replay=False)
            if episode == target:
                agent.save(last_model, metadata, include_replay=True)
            writer.writerow(row)
            stream.flush()
            if episode <= 2 or episode % 25 == 0 or episode == target:
                print(f"{group} | episode {episode}/{target} | train reward {row['train_reward']:.2f} | "
                      f"validation reward {row.get('validation_reward', '-')} | elapsed {row['elapsed_time_seconds']:.1f}s",
                      flush=True)
    restored = SACAgent.from_checkpoint(last_model, device=device).eval()
    previous = agent.eval()
    before, _ = validate(previous, validation_rows, seed, config)
    after, _ = validate(restored, validation_rows, seed, config)
    if restored.metadata["episode"] != target or before != after or restored.update_steps != agent.update_steps:
        raise AssertionError("Final checkpoint reload does not reproduce validation")
    write_json(log_dir / f"checkpoint_load_episode_{target}.json",
               dict(episode=target, update_steps=restored.update_steps, restored_replay_size=len(restored.replay_buffer),
                    matches_validation=True, **after))


def consolidate():
    rows = []
    for seed in read_json(CONFIG_PATH)["training"]["seeds"]:
        path = ROOT / "logs" / f"seed_{seed}" / "training.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows.extend(csv.DictReader(stream))
    write_csv(ROOT / "results/training_metrics.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "formal", "extension", "consolidate"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.phase == "consolidate":
        consolidate()
        return
    config = read_json(CONFIG_PATH)
    seeds = config["training"]["seeds"]
    if args.seed is not None and args.seed not in seeds:
        parser.error("Use a configured experimental seed.")
    for seed in ([args.seed] if args.seed is not None else seeds):
        group = f"smoke_seed_{seed}" if args.phase == "smoke" else f"seed_{seed}"
        train_seed(seed, args.device, config, config["training"][f"{args.phase}_episodes"], args.threads, group,
                   resume=args.phase == "extension")


if __name__ == "__main__":
    main()
