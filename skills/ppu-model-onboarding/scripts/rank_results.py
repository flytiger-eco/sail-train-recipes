"""One private record per global rank. Read the set only after the launcher exits."""

import json
import os
from pathlib import Path

from compare_config import compare, read_config
from training_checks import observed_path


PEER_FIELDS = ("attempt", "revision", "updates", "skipped", "finite")
GLOBAL_FIELDS = ("config", "shape", "strict_load", "logging_ok", "parameters_updated",
                 "parity", "framework_calls", "worker_exits")


def write_rank_result(directory, result, *, rank, world_size):
    """Use a fresh directory per attempt. Rank zero supplies the reduced summary."""
    if type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size:
        raise ValueError("expected a global rank in the worker group")
    if not isinstance(result, dict) or "rank" in result or "world_size" in result:
        raise ValueError("pass rank and world_size separately")
    data = json.dumps(dict(result, rank=rank, world_size=world_size), allow_nan=False)
    folder = Path(directory)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_mode & 0o077 or folder.stat().st_uid != os.geteuid():
        raise ValueError("choose a private rank directory you own (mode 0700)")
    path = folder / f"rank-{rank}.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(data + "\n")
    return path


def collect_ranks(folder, attempt, workers, framework=None):
    """Reject mixed identities and keep all discrepancies within a complete set."""
    paths = list(folder.glob("rank-*.json"))
    if len(paths) != workers:
        raise ValueError(f"expected {workers} rank records, found {len(paths)}")
    rows, gaps = [], []
    for rank in range(workers):
        path = folder / f"rank-{rank}.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing regular result for rank {rank}")
        record = read_config(path)
        expected = dict(rank=rank, world_size=workers, attempt=attempt["id"], revision=attempt["revision"])
        for key, value in expected.items():
            if type(record.get(key)) is not type(value) or record[key] != value:
                raise ValueError(f"rank {rank} has a different {key}")
        # Keep missing fields distinct from zero or false. Never copy paths,
        # free-form logs or worker-specific environment details to the table.
        row = {"rank": rank, "missing_required_fields": [key for key in PEER_FIELDS if key not in record]}
        for key in ("updates", "skipped", "finite", "strict_load", "parameters_updated", "logging_ok"):
            if key in record:
                row[key] = record[key] if type(record[key]) in (int, bool) else None
        if framework in ("swift", "megatron") and "framework_calls" in record:
            row["native_step_observed"] = observed_path(framework, record["framework_calls"])
        rows.append(row)
        if rank == 0:
            gaps.extend(f"rank 0 is missing {key}" for key in row["missing_required_fields"])
            summary = record
            continue
        # Optional global fields must agree too. Do not let a copied summary
        # with a failed peer check disappear behind rank zero's success.
        keys = set(PEER_FIELDS) | set(GLOBAL_FIELDS).intersection(record)
        for key in sorted(keys):
            if key not in record:
                gaps.append(f"rank {rank} is missing {key}")
            elif key == "finite" and summary.get(key) is False and record[key] is True:
                # A global failure is consistent with an unaffected peer.
                continue
            elif key not in summary or any(compare(summary[key], record[key], [])):
                gaps.append(f"rank {rank} disagrees with the summary on {key}")
    return summary, rows, gaps
