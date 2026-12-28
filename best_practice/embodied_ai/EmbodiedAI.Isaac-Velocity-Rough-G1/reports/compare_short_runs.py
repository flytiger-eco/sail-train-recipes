"""Compare fresh single-card G1 runs with the archived baseline timing window."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean

WINDOW = slice(3, 15)
STEPS = 4096 * 24
ARCHIVE = Path(__file__).with_name("EmbodiedAI.Isaac-Velocity-Rough-G1.training-results.json.gz")


def throughput(collect, learn):
    if len(collect) != 12 or len(learn) != 12 or not all(
        math.isfinite(t) and t > 0 for t in collect + learn
    ):
        raise ValueError("Expected twelve positive timing pairs")
    return STEPS / (mean(collect) + mean(learn))


def read_run(folder, compact, sparse=False, mesh=False):
    report = json.loads((folder / "result.json").read_text())
    child = report["child"]
    if not report["training_pass"] or child["checkpoint_iteration"] != 15:
        raise ValueError(f"Unverified run in {folder}")
    fields = ("world_count", "num_steps_per_env", "seed", "start_iteration", "completed_updates")
    if [child[k] for k in fields] != [4096, 24, 42, 0, 16]:
        raise ValueError(f"Expected a fresh 16-update run with seed 42 in {folder}")
    if child.get("mesh_query", False) != mesh:
        raise ValueError(f"Unexpected mesh scheduling in {folder}")
    if mesh and child.get("mesh_schedule") != dict(tile_size=32, tile_blocks=4096, contact_block=128):
        raise ValueError(f"Unexpected mesh launch dimensions in {folder}")
    if child.get("sparse_inertia", False) != sparse:
        raise ValueError(f"Unexpected inertia factorization in {folder}")
    if sparse:
        layout = child["inertia_layout"]
        if layout["dofs"] != 43 or layout["dense_entries"] != 0 or layout["levels"] < 1:
            raise ValueError("Expected the G1 sparse LDL layout")
    if compact:
        usage = child["buffer_usage"]
        if (usage["substeps"] != 16 * 24 * 8 or usage["overflow_flags"]
                or usage["max_rows"] >= usage["row_capacity"]
                or usage["max_contacts"] >= usage["contact_capacity"]):
            raise ValueError("Invalid compact buffer measurements")
    rows = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
    if [r["iteration"] for r in rows] != list(range(16)):
        raise ValueError("Missing or unordered training updates")
    cfg = json.loads((folder / "environment.json").read_text())
    solver = cfg["sim"]["physics"]["solver_cfg"]
    sizes = solver.pop("njmax"), solver.pop("nconmax")
    if sizes != ((300, 32) if compact else (1000, 300)):
        raise ValueError(f"Unexpected solver capacities in {folder}")
    agent = json.loads((folder / "agent.json").read_text())
    runtime = child["runtime"]
    versions = tuple(runtime[k] for k in ("device", "isaaclab_commit", "torch", "warp"))
    versions += tuple(child[k] for k in ("newton", "mujoco_warp", "rsl_rl"))
    rate = throughput([r["collection_s"] for r in rows[WINDOW]], [r["learning_s"] for r in rows[WINDOW]])
    return rate, (cfg, agent, versions)


def historical_rate():
    with gzip.open(ARCHIVE, "rt", encoding="utf-8") as stream:
        data = json.load(stream)["cross_card"]
    if data["num_envs"] != 4096 or data["updates"] != 300:
        raise ValueError("Unexpected archive")
    run, = [r for r in data["runs"]["baseline"] if r["seed"] == 42 and not r["rerun"]]
    series = run["series"]
    return throughput(series["Perf/collection_time"][WINDOW], series["Perf/learning_time"][WINDOW])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standard", type=Path)
    parser.add_argument("compact", type=Path)
    parser.add_argument("--sparse", type=Path, help="Optional compact run with sparse inertia enabled")
    parser.add_argument("--mesh", type=Path, help="Optional compact run with sparse inertia and mesh scheduling")
    args = parser.parse_args()
    standard, config = read_run(args.standard, False)
    compact, candidate = read_run(args.compact, True)
    if candidate != config:
        parser.error("Match the environment, agent, and runtime versions for both runs")
    baseline = historical_rate()
    result = dict(standard_steps_s=standard, compact_steps_s=compact,
                  archived_baseline_steps_s=baseline, speedup=compact / standard,
                  standard_over_baseline=standard / baseline, compact_over_baseline=compact / baseline)
    if args.sparse:
        sparse, candidate = read_run(args.sparse, True, sparse=True)
        if candidate != config:
            parser.error("Use matching configurations for the sparse run")
        result.update(sparse_steps_s=sparse, sparse_over_standard=sparse / standard,
                      sparse_over_compact=sparse / compact, sparse_over_baseline=sparse / baseline)
    if args.mesh:
        mesh, candidate = read_run(args.mesh, True, sparse=True, mesh=True)
        if candidate != config:
            parser.error("Use matching configurations for the mesh run")
        result.update(mesh_steps_s=mesh, mesh_over_standard=mesh / standard, mesh_over_baseline=mesh / baseline)
        if args.sparse:
            result["mesh_over_sparse"] = mesh / sparse
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
