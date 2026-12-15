"""Generate Qwen3.5-VL mock conversations with mixed Dynamic CP rounds on CPU."""

import argparse
import base64
import csv
import io
import json
import random
from collections import Counter
from pathlib import Path


# Counts per step: CP4-sized samples, CP2-sized samples, full 32K samples, rounds.
# These describe the original six-step benchmark. Core computes all placements.
PROFILES = {
    (4, 8): [(3, 1, 1, 4), (5, 1, 2, 5), (1, 1, 1, 4), (7, 1, 4, 6), (3, 1, 2, 5), (5, 1, 3, 6)],
    (4, 16): [(6, 2, 3, 5), (9, 4, 5, 6), (7, 1, 3, 5), (10, 3, 6, 6), (5, 3, 3, 4), (11, 1, 6, 6)],
    (2, 8): [(0, k, 0, r) for k, r in [(2, 4), (5, 5), (1, 4), (7, 6), (3, 5), (6, 6)]],
    (2, 16): [(0, k, 0, r) for k, r in [(6, 5), (11, 6), (7, 5), (14, 6), (5, 4), (9, 6)]],
}
COLORS = {"red": (200, 40, 38), "blue": (25, 65, 190), "green": (40, 150, 72), "yellow": (230, 190, 35)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-size", choices=["2b", "4b", "9b", "27b", "35b_a3b"], required=True)
    p.add_argument("--processor", help="Override the Hugging Face processor ID or local directory")
    p.add_argument("--output-dir", type=Path, required=True, help="New or empty directory")
    p.add_argument("--dp", type=int, required=True, help="Data parallel size with base CP=1")
    p.add_argument("--seq-length", type=int, default=32768)
    p.add_argument("--max-seqlen-per-rank", type=int, default=8192)
    p.add_argument("--mbs", type=int, default=12)
    p.add_argument("--ga", type=int, default=2)
    p.add_argument("--train-iters", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args(argv)
    budget = args.max_seqlen_per_rank
    if budget < 1024 or budget % 128:
        p.error("use a per-rank budget of at least 1024 tokens and a multiple of 128")
    if args.seq_length not in (2 * budget, 4 * budget):
        p.error("--seq-length must be 2 or 4 times --max-seqlen-per-rank")
    max_cp = args.seq_length // budget
    if args.dp < 2 * max_cp or args.dp % max_cp:
        p.error(f"mixed rounds need --dp divisible by {max_cp} and at least {2 * max_cp}")
    if min(args.train_iters, args.mbs, args.ga) < 1:
        p.error("--mbs, --ga and --train-iters must be positive")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        p.error("refusing to overwrite data, use a new or empty --output-dir")
    return args


def schedule(lengths, dp, budget):
    from megatron.core.datasets.data_schedule_utils import next_dynamic_cp_group_packing_aware

    # The single sampler distributes strided slices. Gather them in DP rank order.
    pending = [(i, lengths[i]) for rank in range(dp) for i in range(rank, len(lengths), dp)]
    plan = []
    while pending:
        _, rest, _, packs = next_dynamic_cp_group_packing_aware(pending, dp, budget)
        if len(rest) >= len(pending):
            raise RuntimeError("Dynamic CP did not schedule any samples")
        # Ranks sharing a nonempty list of sample indices belong to the same CP group.
        plan.append([packs.count(pack) if pack else 0 for pack in packs])
        pending = rest
    return plan


def candidate(rng, lengths, dp, gbs, max_cp, profile):
    if profile:
        n4, n2, full, rounds = profile
        ids = [0] * full + [1] * (n4 - full) + [rng.choice((2, 3, 4)) for _ in range(n2)]
        # Estimate how many 4096-token rows to mix with the short rows (mean 560).
        target = rounds * dp * 8192
        room = target - sum(lengths[i] for i in ids) - dp * 1300
        count = round((room - 560 * (gbs - len(ids))) / (4096 - 560)) + rng.randint(-3, 2)
        ids += [5] * max(dp, count)
    else:
        # Vary how many full rounds precede a mix of long, medium and short rows.
        groups = dp // max_cp
        prefix = groups * rng.randint(0, min(3, (gbs - dp) // groups))
        longest, shorter = (0, 1) if max_cp == 4 else (4, 3)
        count = rng.randint(1, groups - 1)
        ids = [longest] + [shorter] * (prefix + count - 1)
        if max_cp == 4:
            ids += [4] * rng.randint(1, (dp - count * max_cp - 1) // 2)
        ids += [5] * rng.randint(0, (gbs - len(ids)) // 2)
    ids += rng.choices(range(6, 96), k=gbs - len(ids))
    rng.shuffle(ids)
    raw = [lengths[i] for i in ids]
    if profile and not target - dp * 2700 < sum(raw) < target - dp * 300:
        return None
    return ids, raw


def make_plan(args):
    budget = args.max_seqlen_per_rank
    max_cp = args.seq_length // budget
    required = {1, 2, 4} if max_cp == 4 else {1, 2}
    lengths = [4 * budget, 3 * budget, 3 * budget // 2, 3 * budget // 2, 2 * budget, budget // 2]
    lengths += [(320, 384, 640, 896)[i % 4] for i in range(6, 96)]
    rng = random.Random(args.seed)
    reference = budget == 8192 and args.mbs * args.ga == 24 and args.dp in (8, 16)

    def generate(dp, steps):
        profiles = PROFILES[max_cp, dp] if reference else []
        rows = []
        for step in range(steps):
            profile = profiles[step] if step < len(profiles) else None
            for _ in range(1500 if profile else 100):
                batch = candidate(rng, lengths, dp, dp * args.mbs * args.ga, max_cp, profile)
                if batch is None:
                    continue
                ids, raw = batch
                plan = schedule(raw, dp, budget)
                mixed = [i for i, sizes in enumerate(plan, 1) if set(sizes) == required]
                if not mixed or any(set(sizes) - required for sizes in plan):
                    continue
                if profile and (len(plan) != profile[-1] or any(x["plan"] == plan for x in rows)):
                    continue
                if rows and rows[-1]["plan"] == plan:
                    continue
                rows.append(
                    dict(step=step + 1, ids=ids, plan=plan, mixed=mixed, tokens=sum(raw), hist=dict(Counter(raw)))
                )
                break
            else:
                raise ValueError(f"No mixed schedule at DP{dp}, step {step + 1}. Try a larger batch or another seed.")
        return rows

    # The reference run drew all six DP8 batches before the DP16 batches from one RNG.
    if reference and args.dp == 16:
        generate(8, 6)
    return generate(args.dp, args.train_iters), lengths


def make_images():
    from PIL import Image, ImageDraw

    images = {}
    for name, color in COLORS.items():
        image = Image.new("RGB", (112, 112), (240, 240, 240))
        ImageDraw.Draw(image).rectangle((16, 16, 95, 95), fill=color)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        images[name] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return images


def make_sample(index, target, images, prepare):
    color = list(images)[index % 4]
    repeats = target - 80
    for _ in range(6):
        text = f"Record {index}. Read the following notes." + " note" * repeats
        text += " What color is the square in the image?"
        question = [{"type": "image", "image": images[color]}, {"type": "text", "text": text}]
        answer = [{"type": "text", "text": f"The square in the center of the image is {color}."}]
        row = {
            "id": f"mock-{index:03d}",
            "conversation": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ],
        }
        sample = prepare(row)
        if sample.sequence_length == target:
            labels = int(sample.tensors["loss_mask"].sum())
            if labels < 1 or "pixel_values" not in sample.tensors:
                raise ValueError(f"Prototype {index} has no supervision or image")
            return row, labels
        repeats += target - sample.sequence_length
        if repeats < 0:
            break
    raise ValueError(f"Cannot calibrate prototype {index} to {target} tokens with this processor")


def main(argv=None):
    args = parse_args(argv)
    import torch
    from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig, load_direct_hf_sft_processor
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
    from megatron.bridge.models.qwen_vl.data.collate_fn import QwenVLGlobalPackingAdapter

    torch.set_num_threads(1)
    plan, lengths = make_plan(args)
    out = args.output_dir
    processor_id = args.processor or "Qwen/Qwen3.5-" + args.model_size.upper().replace("_", "-")
    config = DirectHFSFTDatasetConfig(
        source=HFDatasetSourceConfig(
            path_or_dataset="json",
            split="train",
            schema_adapter=None,
            load_kwargs={"data_files": str(out / "train.jsonl")},
        ),
        seq_length=args.seq_length,
        hf_processor_path=processor_id,
    )
    processor = load_direct_hf_sft_processor(config, None)
    adapter = QwenVLGlobalPackingAdapter()
    images = make_images()
    used = sorted({i for step in plan for i in step["ids"]})

    def prepare(row):
        return adapter.prepare(row, processor)

    samples = {i: make_sample(i, lengths[i], images, prepare) for i in used}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.jsonl").open("x") as f:
        for step in plan:
            for j, i in enumerate(step["ids"]):
                row = dict(samples[i][0], id=f"mixed-dp{args.dp}-{step['step']}-{j:04d}")
                f.write(json.dumps(row) + "\n")
            print(f"Step {step['step']}: {step['tokens']} tokens, mixed rounds {step['mixed']}")
    with (out / "lengths.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prototype", "tokens", "supervised"])
        writer.writerows((i, lengths[i], samples[i][1]) for i in used)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Wrote {sum(len(step['ids']) for step in plan)} conversations to {out}")


if __name__ == "__main__":
    main()
