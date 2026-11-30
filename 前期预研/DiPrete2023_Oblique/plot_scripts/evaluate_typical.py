"""Evaluate the six hand-built geometry families for the F08 atlas."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from compare import (CONFIG_PATH, FINAL_RESULTS, METHODS, ROOT, SLUGS, SACAgent, read_json, read_shapes,
                     run_shape, seed_runtime, sha256, shape_path, summarize_trace, compare_pair, write_csv, write_json)


def main():
    config = read_json(CONFIG_PATH)
    manifest = read_json(FINAL_RESULTS / "provenance.json")
    output = FINAL_RESULTS / "typical"
    shapes = sorted(read_shapes("typical"), key=lambda row: (row["family_id"], row["rotation_degrees"]))
    if manifest["training_data"]["typical"] != sha256(shape_path("typical")):
        raise ValueError("Typical geometry differs from the recorded dataset")
    rows = []
    for seed, reference in manifest["checkpoints"].items():
        checkpoint = ROOT / reference["checkpoint"]
        if reference["selected_episode"] != 2000 or sha256(checkpoint) != reference["checkpoint_sha256"]:
            raise ValueError(f"Unexpected F08 checkpoint for seed {seed}")
        seed_runtime(int(seed), 1)
        agent = SACAgent.from_checkpoint(checkpoint, device=reference["device"]).eval()
        angles = agent.config["action_angles"]
        for shape in shapes:
            histories = []
            measured = []
            for method, slug in zip(METHODS, SLUGS, strict=True):
                metrics, record = run_shape(shape, method, int(seed), config, agent=agent, record=True)
                if not metrics["partition_valid"]:
                    raise ValueError(f"Invalid typical-case partition for {seed}, {shape['id']}, {method}")
                row, _ = summarize_trace("typical", record, angles)
                histories.append(record)
                measured.append(row)
                write_json(output / "history/typical" / f"seed_{seed}" / slug / f"{shape['id']}.json", record)
                rows.append(row)
            compare_pair(shape, "typical", int(seed), histories, measured)
        print(f"typical seed {seed}: {len(shapes)} paired cases", flush=True)
    write_csv(output / "case_metrics.csv", rows)
    write_json(output / "provenance.json",
               dict(checkpoints=manifest["checkpoints"], config_sha256=sha256(CONFIG_PATH),
                    typical_sha256=sha256(shape_path("typical")), records=len(rows)))


if __name__ == "__main__":
    main()
