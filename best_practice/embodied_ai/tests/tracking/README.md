# F · Paired motion tracking

Compare the first episode of each policy from the same start. Completion can coexist with large world-space tracking error when termination checks only height and orientation. Inspect the anchor error as well as the number of completed motions.

Python 3.10+ and NumPy are sufficient for scoring. The local tests use synthetic traces and do not start a simulator.

```bash
suite=best_practice/embodied_ai/tests/tracking
python3 -B -m unittest discover -s "$suite" -p 'test_*.py'
python3 -B "$suite/score_replay.py" "$TRACE_DIR" --split seen > seen.json
python3 -B "$suite/score_replay.py" "$TRACE_DIR" --split held > held.json
```

Run `held` only for a separate held-out clip. Do not mix clips, evaluator versions or reset modes in one directory. Use `--candidate TAG` for another policy filename tag. Default settings match the common SuperMimic evaluator with `--seeds 42 1337 2026 --starts 64 --horizon 498 --dt 0.02`. Specify all four when the protocol differs. Use a trusted directory containing complete recordings.

## Recording contract

For each split and policy tag (`baseline` or `candidate`), provide one log and one NPZ per seed. For example, use `seen-baseline.log` and `seen-baseline-42.npz`. The log contains a single `STRICT_RELOAD_OK` line after a strict checkpoint reload and one `COMPLETE ` line followed by a JSON object per seed in the requested order. Unrelated lines are ignored.

| Log field | Meaning |
| --- | --- |
| `seed`, `dt` | Seed and control step in seconds |
| `initial` | Lowercase SHA-256 of the contiguous full-state tensor before the first action |
| `context` | Dictionary with the same kind of digest for each of `foot_friction`, `base_com`, `encoder_bias` and `actor_obs` |
| `step`, `success` | List of first-episode lengths and total completions |

Hash the raw bytes in the same dtype, shape and start order. Use a common evaluator with fixed physics settings, reference clip, starting phase, termination rules and sample timing. Verify those settings, checkpoint provenance and clean process exit separately. Matching hashes cover only the logged fields.

| NPZ field | Shape | Meaning |
| --- | --- | --- |
| `errors` | (T, N, 3) | Nonnegative floating-point errors before each action. In order, mean body distance to the aligned reference in meters, joint-vector L2 error in radians, 3D world-anchor distance in meters |
| `steps` | (N,) | Integer first-episode action counts, from 1 through T |
| `success` | (N,) | Boolean motion completion flags. A success must have T actions. A failure at T is valid |
| `position` (optional) | (K, N, 2, 3) | Reference and actual world anchors in meters for each recorded frame. K must cover every active sample and cannot exceed T |

T is the horizon and N the number of starts per seed. After each start terminates, pad all three error columns with NaN. Never append data from a reset to the same episode.

## Reading the result

- `own_window` averages each start over its own active steps and then weights starts equally. `common_window` uses only the first minimum of the two lengths for each pair and again weights starts equally. This prevents either the long surviving tail or repeated resets from dominating paired error. Read the completion counts alongside these censored means.
- `last_anchor_mean_m`, `last_anchor_p95_m` and `last_active` describe the starts still active at the last pre-action sample, at time (T−1) × dt. Earlier failures are excluded. With no active starts, both distances are null. A large value on a stationary target indicates a tracking discrepancy and does not identify its cause.
- Specify `--max-last-anchor-m` only with a preselected application limit. It checks the candidate mean over surviving starts and fails if none remain. No default quality threshold is imposed. It cannot guarantee any minimum completion rate.
- A mismatch in the initial state or context suppresses paired scores and lists affected fields by seed. If logs are unavailable, explicitly request `--descriptive-only` for separate per-policy diagnostics. That mode skips all log checks and returns `matched` as null. It cannot verify paired starts.

Exit 0 means the requested checks passed. Exit 1 indicates unequal inputs or a failed explicit anchor limit. Exit 2 indicates missing or malformed data. Neither a successful check nor a small score difference proves generalization to another motion.
