"""Reproduce a fixed SuperMimic training or paired replay inside a prepared runtime."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIPS = {
    "seen": {
        "stand": "eb284975e69a2d56febf78bee874002c259c9dee950c2edc99e74f7d6beb1e6e",
        "walk": "26a318348ae105dffa328e1bc39d384bb818ed208b88c336c5332e377d9a0d4b",
        "turn": "0754c63e2bc6da540884e5b28ed337836a6d57fc0af311a9b4f0a607c3b58a36",
        "jump": "42bfbb3e6a867cb5c0446f5d3d4633d32e59cf347a5c03ca77b82284a6ea6888",
    },
    "held": {
        "walk": "5f128c49134e73bb2c7b88c442d31c4ffb3267e3bf4625003f826aefc59e0ea8",
        "turn": "8058a6d3788513f6215a8c9ac1bd23a88a9cc9db707c36c2cb2c80549c482be6",
        "jump": "34754905fbd7f797e11c1073bcbd3f5ef8affc8850f0ec33f32ef4b872601942",
    },
}


def digest(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty input {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weights(folder):
    return {f: digest(folder / f) for f in ("actor.pt", "critic.pt", "world_model.pt")}


def launch(out, name, script, args, compile_train=False):
    env = dict(
        os.environ,
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        WANDB_MODE="offline",
        TORCHDYNAMO_DISABLE="1",
    )
    if compile_train:
        env.update(
            TORCHDYNAMO_DISABLE="0",
            TORCHINDUCTOR_CACHE_DIR=str(out / "inductor"),
            TORCHINDUCTOR_COMPILE_THREADS="2",
        )
    work = out / ("work-" + name)
    work.mkdir()
    log = out / (name + ".log")
    with log.open("xb") as stream:
        start = time.monotonic()
        rc = subprocess.run(
            [sys.executable, "-B", "-u", HERE / script, *args],
            check=False,
            cwd=work,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        ).returncode
        seconds = time.monotonic() - start
    if rc:
        raise RuntimeError(f"Exit status {rc}, see {log}")
    return seconds


def matched_inputs(out, split):
    """Bind each replay pair to the same pre-action tensors."""
    runs = []
    for tag in ("candidate", "baseline"):
        lines = (out / f"{split}-{tag}.log").read_text().splitlines()
        records = [json.loads(line[9:]) for line in lines if line.startswith("COMPLETE ")]
        if [r["seed"] for r in records] != [42, 1337, 2026]:
            raise ValueError(f"Missing or reordered replay seeds for {tag}")
        for record in records:
            if "history" not in record["policy_inputs"] or not any(
                key.startswith("goal_") for key in record["policy_inputs"]
            ):
                raise ValueError(f"Missing policy inputs for {tag}")
        runs.append([{k: r[k] for k in ("initial", "context", "policy_inputs")} for r in records])
    if runs[0] != runs[1]:
        raise ValueError("Paired initial states, simulator context or policy inputs differ")
    return sorted(runs[0][0]["policy_inputs"])


def paired_counts(out, split):
    """Count first-episode changes without treating automatic resets as new trials."""
    import numpy as np

    totals = dict(starts=0, changed_outcomes=0, changed_stop_steps=0, changed_active_xyz_frames=0)
    for seed in (42, 1337, 2026):
        pair = []
        for tag in ("candidate", "baseline"):
            with np.load(out / f"{split}-{tag}-{seed}.npz", allow_pickle=False) as data:
                ok, steps, xyz = (data[k] for k in ("success", "steps", "position"))
            if ok.shape != (64,) or ok.dtype.kind != "b" or steps.shape != (64,) or steps.dtype.kind not in "iu":
                raise ValueError("Expected one completion flag and one stop step per start")
            if xyz.ndim != 4 or xyz.shape[1:] != (64, 2, 3) or not 1 <= len(xyz) <= 498:
                raise ValueError("Expected XYZ traces of the reference and robot anchors")
            if (steps < 1).any() or (steps > len(xyz)).any() or (steps[ok] != 498).any():
                raise ValueError("Inconsistent stop steps")
            if not np.isfinite(xyz[np.arange(len(xyz))[:, None] < steps]).all():
                raise ValueError("Nonfinite anchor positions during an episode")
            pair.append((ok, steps, xyz))
        (a, sa, xa), (b, sb, xb) = pair
        length = min(len(xa), len(xb))
        active = np.arange(length)[:, None] < np.minimum(sa, sb)
        totals["starts"] += len(a)
        totals["changed_outcomes"] += int((a != b).sum())
        totals["changed_stop_steps"] += int((sa != sb).sum())
        totals["changed_active_xyz_frames"] += int((xa[:length][active] != xb[:length][active]).any(axis=(1, 2)).sum())
    return totals


def run(args):
    split = getattr(args, "split", "seen")
    clip = args.clip.resolve()
    if args.motion not in CLIPS[split]:
        raise ValueError("Standing has no held-out clip in this protocol")
    sha = digest(clip)
    if sha != CLIPS[split][args.motion]:
        raise ValueError(f"Clip SHA256 mismatch for {args.motion} ({split})")
    result = {"motion": args.motion, "split": split, "clip_sha256": sha}
    if args.command == "check":
        return result
    if args.command == "record":
        folders = {"candidate": args.candidate.resolve(), "baseline": args.baseline.resolve()}
        result.update(play=args.play, weights={tag: weights(folder) for tag, folder in folders.items()})
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.command == "train":
        train_args = [
            "SuperMimic-GenCoord-G1",
            "--motion-file",
            clip,
            "--num-envs",
            "4096",
            "--env.seed",
            str(args.seed),
            "--runner.max-iterations",
            "1501",
            "--runner.save-interval",
            "1500",
            "--runner.run_name",
            "review_" + args.motion,
        ]
        elapsed = launch(out, "train", "direct_policy.py", train_args, args.compile)
        actors = list((out / "work-train").rglob("actor.pt"))
        if len(actors) != 1:
            raise ValueError(f"Expected exactly one saved actor, found {len(actors)}")
        folder = actors[0].parent
        result.update(
            seed=args.seed,
            compile=args.compile,
            process_seconds=elapsed,
            weights=weights(folder),
            folder=str(folder.relative_to(out)),
        )
    else:
        for tag, folder in folders.items():
            name = f"{split}-{tag}"
            launch(out, name, "record.py", [clip, folder, out / name, "play" if args.play else "train"])
        result["matched_policy_inputs"] = matched_inputs(out, split)
        result["paired_counts"] = paired_counts(out, split)
    (out / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "train", "record"):
        sub = commands.add_parser(name)
        sub.add_argument("--motion", choices=CLIPS["seen"], required=True)
        sub.add_argument("--clip", type=Path, required=True)
        if name != "train":
            sub.add_argument("--split", choices=CLIPS, default="seen")
        if name != "check":
            sub.add_argument("--out", type=Path, required=True, help="New directory")
        if name == "record":
            sub.add_argument("--candidate", type=Path, required=True)
            sub.add_argument("--baseline", type=Path, required=True)
            sub.add_argument("--play", action="store_true", help="Use play resets for both policies")
        if name == "train":
            sub.add_argument("--seed", type=int, default=42, help="Training seed only")
            sub.add_argument("--compile", action="store_true", help="Allow Torch compilation during training")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
