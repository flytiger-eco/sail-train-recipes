# WBC motion coverage and run evidence

Run in this directory with Python 3.10 or newer. The checker uses the standard library and reads an existing instrumented GEAR-SONIC run directory. No motion files, weights, simulator or training are needed. This is a separate check from the recipe setup and asset validation.

```bash
python3 -B -m unittest discover -s . -p 'test_*.py'
python3 -B check_wbc.py "$RUN_DIR" --expected-updates 20
```

For a run intended to sample every paired motion, add `--require-all-paired`. This is deliberately stricter than the default summary. A short continuation run can pass the evidence checks with low coverage. The JSON result reports both the percentage of the full robot index and whether the distinct training IDs cover the declared count of paired motions. Missing files, failed checks and unmet requested coverage give a nonzero exit.

## Input contract

Use a complete bundle from one run. The ordinary training log alone lacks the motion records. Keep the raw logs private. The synthetic fixture in [test_wbc_evidence.py](test_wbc_evidence.py) shows the minimal layout.

| File | Fields and checks |
| --- | --- |
| `audit.json` | Task, robot index size, paired and unpaired counts, per-load totals, episode draw totals, update range, weight-change summaries, sampler dimensions, restoration flag, shutdown status and Kit error count |
| `loads.jsonl` | Each batch has zero-based integer `ids` in the robot index and `unmatched` equal to zero |
| `draws.jsonl` | Arrays of motion IDs with one JSON string `"train_start"` separating initialization from training |
| `updates.csv` | Consecutive update numbers and finite rate, duration, reward, entropy, episode length, body and anchor errors |
| `compare.json` | Initial and final update numbers, evidence of policy and value matrix changes and sampler array dimensions |
| `training-end.json` and `rc` | Matching final step, explicit normal shutdown marker and process return code zero |

A load only makes a clip available. Episode starts count training draws after the marker, including repetitions. Coverage deduplicates those draws and requires each ID in the union of logged loads. The logs do not prove that each batch was active at the exact time of a draw or that a sampled clip was completed.

A changed sampler layout precludes claiming restored sampling state. A fresh sampler and Kit error counts remain visible in the summary. Review them separately before accepting the runtime. This check trusts the declared index, pairing and model comparison evidence. It cannot validate the assets, reload the checkpoint, prove convergence or establish cross-device accuracy.
