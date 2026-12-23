"""Generate Qwen3.5-VL mock conversations with mixed Dynamic CP rounds on CPU."""

import argparse
import base64
import csv
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path


# Eight shipment tables per length. A match every 3-5 rows varies answer length.
BUCKETS = (512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 20480, 24576, 28672, 32768)
CP2_BUCKETS = (9, 10, 11, 12)
MATCH_STRIDES = (3, 4, 5, 4, 3, 5, 4, 3)
VARIANTS = len(MATCH_STRIDES)
# Samples requiring the largest CP group per 192 examples in each step.
LONG_COUNTS = {2: (19, 25, 21, 29, 23, 27), 4: (19, 23, 17, 25, 21, 23)}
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
    p.add_argument("--seed", type=int, default=20261223)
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


def candidate(rng, dp, gbs, max_cp, step):
    """Vary the long tail while leaving room for smaller groups in a mixed round."""
    # Reference batches use an odd number of long samples on DP8. DP16 varies
    # this count by one group. Core still decides whether a candidate fits.
    target = LONG_COUNTS[max_cp][step % len(LONG_COUNTS[max_cp])]
    count = max(1, round(target * gbs / 192))
    # A custom batch may round to a whole number of CP4-only rounds,
    # leaving no long sample for a mixed round.
    if max_cp == 4:
        if dp == 16:
            count = max(1, count + rng.choice((-1, 1)))
        if count % (dp // 4) == 0:
            count -= 1
        n2 = rng.choice((1, 2, 3)) if dp == 16 else 1
        buckets = [16] + rng.choices([13, 14, 15, 16], weights=[1, 3, 3, 3], k=count - 1)
        buckets += [rng.choice(CP2_BUCKETS)] + rng.choices(CP2_BUCKETS, k=n2 - 1)
    else:
        if dp == 16:
            count = max(1, count + 2 * rng.randint(-1, 1))
        buckets = [12] + rng.choices(CP2_BUCKETS, k=count - 1)
    buckets += rng.choices(range(9), weights=[11, 13, 17, 13, 13, 10, 8, 4, 2], k=gbs - len(buckets))
    ids = [bucket * VARIANTS + rng.randrange(VARIANTS) for bucket in buckets]
    rng.shuffle(ids)
    return ids


def make_plan(args):
    budget = args.max_seqlen_per_rank
    max_cp = args.seq_length // budget
    required = {1, 2, 4} if max_cp == 4 else {1, 2}
    # Scale the reference buckets for custom budgets. Even the shortest
    # conversation must fit the image, two turns and a small shipment table.
    lengths = [max(512, length * budget // 8192) for length in BUCKETS for _ in range(VARIANTS)]
    rng = random.Random(args.seed + args.dp + args.seq_length // 1024)
    rows = []
    gbs = args.dp * args.mbs * args.ga
    for step in range(args.train_iters):
        for _ in range(400):
            ids = candidate(rng, args.dp, gbs, max_cp, step)
            raw = [lengths[i] for i in ids]
            plan = schedule(raw, args.dp, budget)
            mixed = [i for i, sizes in enumerate(plan, 1) if set(sizes) == required]
            if not mixed or any(set(sizes) - required for sizes in plan):
                continue
            if any(row["plan"] == plan for row in rows[-len(LONG_COUNTS[max_cp]):]):
                continue
            rows.append(
                dict(step=step + 1, ids=ids, plan=plan, mixed=mixed, tokens=sum(raw), hist=dict(Counter(raw)))
            )
            break
        else:
            raise ValueError(f"No mixed schedule at DP{args.dp}, step {step + 1}. Try a larger batch or another seed.")
    return rows, lengths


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


def shipment_conversation(index, image, color, shipments, digits):
    """Filter the table by the image key and optionally answer a follow-up."""
    matched = [(j, site, units) for j, site, key, units in shipments if key == color]
    query = (
        "Use the square in the image as the color key. Extract every matching shipment in order. "
        "Return the shipment ID, destination and units as a table.\nID | Site | Color | Units\n"
        + "\n".join(f"{j} | {site} | {key} | {units}" for j, site, key, units in shipments)
    )
    if digits:
        query += "\nAudit reference: " + "".join(str((index + t) % 10) for t in range(digits))
    answer = f"The key is {color}.\nID | Site | Units\n" + "\n".join(
        f"{j} | {site} | {units}" for j, site, units in matched
    )

    def message(role, text, picture=None):
        content = [{"type": "image", "image": picture}] if picture else []
        content.append({"type": "text", "text": text})
        return {"role": role, "content": content}

    turns = [message("user", query, image), message("assistant", answer)]
    if index % 3 != 1:
        total = sum(units for _, _, units in matched)
        turns.append(message("user", "How many shipments matched and what was their total volume?"))
        turns.append(message("assistant", f"{len(matched)} shipments matched, totaling {total} units."))
    return {"id": f"item-{index}", "conversation": turns}


def make_sample(index, target, images, prepare, seed):
    rng = random.Random(seed + index)
    color = list(images)[index % len(images)]
    others = [key for key in images if key != color]
    sites = ("Boston", "Denver", "Austin", "London", "Seattle", "Dublin")
    stride = MATCH_STRIDES[index % VARIANTS]
    shipments = []
    for j in range(target // 9):
        key = color if j % stride == index % stride else rng.choice(others)
        shipments.append((j + 1, rng.choice(sites), key, rng.randrange(10, 99)))

    def build(count, digits):
        row = shipment_conversation(index, images[color], color, shipments[:count], digits)
        return row, prepare(row)

    # First adjust the number of complete table rows (about 17 tokens per
    # shipment). Then close the small remaining gap with the audit ID.
    count = max(7, (target - 154) // 17)
    for _ in range(14):
        _, sample = build(count, 0)
        gap = target - sample.sequence_length
        if 7 <= gap <= 58:
            break
        delta = (gap - 25) // 17
        count += max(1, delta) if gap > 58 else min(-1, delta)
        if not 1 <= count <= len(shipments):
            raise ValueError(f"Cannot fit the shipment table into {target} tokens for prototype {index}")
    digits = max(1, gap - 4)
    for _ in range(5):
        row, sample = build(count, digits)
        if sample.sequence_length == target:
            labels = int(sample.tensors["loss_mask"].sum())
            if not 0 < labels < target or "pixel_values" not in sample.tensors:
                raise ValueError(f"Invalid supervision or missing image for prototype {index}")
            return row, labels
        digits += target - sample.sequence_length
        if digits < 1:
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

    samples = {i: make_sample(i, lengths[i], images, prepare, args.seed) for i in used}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.jsonl").open("x") as f:
        for step in plan:
            step["labels"] = sum(samples[i][1] for i in step["ids"])
            for j, i in enumerate(step["ids"]):
                row = dict(samples[i][0], id=f"sft-{args.dp}-{step['step']}-{j:04d}")
                f.write(json.dumps(row) + "\n")
            print(f"Step {step['step']}: {step['tokens']} tokens, mixed rounds {step['mixed']}")
    with (out / "lengths.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prototype", "tokens", "supervised"])
        writer.writerows((i, lengths[i], samples[i][1]) for i in used)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    with (out / "train.jsonl").open("rb") as f:
        (out / "sha256").write_text(hashlib.file_digest(f, "sha256").hexdigest())
    ratio = sum(step["labels"] for step in plan) / sum(step["tokens"] for step in plan)
    print(f"Supervised token fraction: {ratio:.2%}")
    print(f"Wrote {sum(len(step['ids']) for step in plan)} conversations to {out}")


if __name__ == "__main__":
    main()
