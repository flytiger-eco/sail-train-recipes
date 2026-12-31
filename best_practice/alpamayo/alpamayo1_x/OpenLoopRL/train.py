"""Generate a run-local Cosmos-RL configuration from NVIDIA's single-node example."""
import argparse
import os
from pathlib import Path
import subprocess

import toml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "model", "pai", "run"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--judge", type=Path, help="Enable joint reasoning and motion reward")
    parser.add_argument("--r1", action="store_true", help="Use Alpamayo 1 camera and frame formatting")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.source.resolve()
    recipe = root / "recipes/alpamayo1_x_rl"
    run = args.run.resolve()
    suffix = "_with_reasoning" if args.judge else ""
    cfg = toml.load(str(recipe / f"toml/alpamayo_rvla_rl_local_test{suffix}.toml"))
    index = "clip_index_reasoning_mini.parquet" if args.judge else "clip_index_mini.parquet"
    for path in (args.model / "config.json", args.model / "tokenizer.json",
                 args.model / "generation_config.json",
                 args.pai / index, args.pai / "features.csv"):
        if not path.is_file():
            parser.error(f"Missing {path}")
    if args.judge:
        if not (args.judge / "config.json").is_file():
            parser.error("Missing local reasoning grader")
        cfg["custom"]["alpamayo"]["reasoning_grading_model_path"] = str(args.judge.resolve())
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("epochs must be positive")
        cfg["train"]["epoch"] = args.epochs
    cfg["train"]["output_dir"] = str(run / "outputs")
    cfg["policy"]["model_name_or_path"] = str(args.model.resolve())
    cfg["logging"]["logger"] = ["console"]
    entry = "reasoning_entry" if args.judge else "entry"
    script = recipe / f"models/reasoning_vla/alpamayo_cosmos_rl_post_training_{entry}.py"
    if not script.is_file():
        parser.error(f"Missing entry point {script}")
    run.mkdir(parents=True, exist_ok=False)
    if args.r1:
        # Both upstream entry points hard-code the 1.5 Hydra data config.
        original = script.read_text()
        marker = 'hydra_config_name="alpamayo1_5_rvla_rl_pai"'
        if original.count(marker) != 1:
            parser.error("Check the pinned release and R1 Hydra configuration")
        script = run / script.name
        script.write_text(original.replace(marker, 'hydra_config_name="alpamayo1_rvla_rl_pai"'))
    config = run / "train.toml"
    config.write_text(toml.dumps(cfg))
    env = dict(os.environ, ALPAMAYO_WORKSPACE=str(root), ALPAMAYO_MODEL_DIR=str(args.model.resolve()),
               ALPAMAYO_PAI_LOCAL_DIR=str(args.pai.resolve()), ALPAMAYO_LOG_DIR=str(run / "logs"))
    if args.judge:
        env["ALPAMAYO_PAI_REASONING_LOCAL_DIR"] = str(args.pai.resolve())
    cmd = ["cosmos-rl", "--config", str(config), "--policy", "1", "--rollout", "1",
           "--log-dir", env["ALPAMAYO_LOG_DIR"], str(script)]
    print("Config written to", config, flush=True)
    if not args.prepare_only:
        subprocess.run(cmd, cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
