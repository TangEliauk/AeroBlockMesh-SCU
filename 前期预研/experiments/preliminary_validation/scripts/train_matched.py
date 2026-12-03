"""Train a matched arm using the frozen four-direction experiment source."""

import argparse
from pathlib import Path
import shutil
import sys


EXPERIMENT = Path(__file__).resolve().parents[1]
SOURCE = EXPERIMENT.parents[1] / "DiPrete2023_Oblique"
ARMS = {"Baseline": [0, 90], "Ours": [0, 90, 45, 135]}


def copy_exact(source, destination):
    if destination.exists():
        if destination.read_bytes() != source.read_bytes():
            raise ValueError(f"Existing snapshot differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def prepare():
    for source in sorted((SOURCE / "src").glob("*.py")):
        copy_exact(source, EXPERIMENT / "src" / source.name)
    for relative in ("src/requirements.lock.txt", "datasets/manifest.json",
                     "datasets/train/shapes.json", "datasets/validation/shapes.json"):
        copy_exact(SOURCE / relative, EXPERIMENT / relative)
    sys.path.insert(0, str(EXPERIMENT / "src"))
    from protocol import read_json, write_json

    original = read_json(SOURCE / "configs/experiment.json")
    for arm, angles in ARMS.items():
        config_path = EXPERIMENT / "configs" / f"{arm}.json"
        config = dict(original, training=dict(original["training"], action_angles=angles))
        if config_path.exists():
            if read_json(config_path) != config:
                raise ValueError(f"Existing configuration differs: {config_path}")
        elif arm == "Ours":
            copy_exact(SOURCE / "configs/experiment.json", config_path)
        else:
            write_json(config_path, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    if args.arm is None or args.seed is None:
        parser.error("Provide --arm and --seed after preparing the source snapshot.")

    sys.path.insert(0, str(EXPERIMENT / "src"))
    import train

    train.CONFIG_PATH = EXPERIMENT / "configs" / f"{args.arm}.json"
    config = train.read_json(train.CONFIG_PATH)
    settings = config["training"]
    if args.seed not in settings["seeds"] or args.threads < 1:
        parser.error("Use a configured seed and a positive thread count.")
    if settings["action_angles"] != ARMS[args.arm]:
        raise ValueError("The action list must match the requested arm.")
    train.train_seed(args.seed, args.device, config, settings["formal_episodes"],
                     args.threads, f"{args.arm}/seed_{args.seed}")


if __name__ == "__main__":
    main()
