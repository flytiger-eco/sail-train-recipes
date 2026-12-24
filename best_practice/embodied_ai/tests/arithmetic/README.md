# Binary32 inverse square root

A positive scalar can give two different answers even with correctly rounded operations.

- **Direct** rounds the exact value of `1 / sqrt(s)` once to binary32.
- **Staged** rounds `sqrt(s)` to binary32 and then rounds the reciprocal of that rounded value.

For `s = 7`, the result words are `3ec1848f` and `3ec18490`, respectively. Both refer to the same input bits. The correct expectation depends on the operation contract.

## Run

Python 3.10+ is sufficient. From the repository root, run the CPU tests and then score existing device recordings.

```bash
suite=best_practice/embodied_ai/tests/arithmetic
python3 -B -m unittest discover -s "$suite" -p 'test_*.py'
python3 -B "$suite/check_rsqrt.py" cases.csv observed.csv > report.json
python3 -B "$suite/check_rsqrt.py" cases.csv precise.csv --require-expression staged
```

Use the second recording command only when the build promises separate correctly rounded operations. Select `direct` for a correctly rounded single inverse square root. The `either` option accepts either formula for each row. It does not enforce one consistent implementation across all rows.

## Probe format

Use two CSV files with unique, nonempty, matching IDs in the same order. Supply binary32 words as eight hexadecimal digits without a prefix, preserving the bits from the probe. The following two files form a minimal worked example.

`cases.csv`

```csv
id,s
0,40e00000
1,3f800000
```

`observed.csv`

```csv
id,expr,root_rn,split_rn
0,3ec1848f,402953fd,3ec18490
1,3f800000,3f800000,3f800000
```

The existing SDK scalar probe CSVs use these fields. Other columns are ignored. Use the same input file for every build and preserve compiler settings and device metadata separately.

| Column | Meaning |
| --- | --- |
| `s` | Positive normal binary32 scalar. Read it independently of any vector sum |
| `expr` | Result of the compiled scalar expression under investigation |
| `root_rn` | Optional control for explicit round-to-nearest-even square root |
| `split_rn` | Optional control for explicit round-to-nearest-even reciprocal of the stored, rounded root |

The reference uses exact rational arithmetic, integer square root and integer comparisons to the rounding midpoint. It rounds midpoint ties to the even significand. Separate tests decode adjacent binary32 words and certify the exact rational midpoint intervals for each result across all normal exponent fields.

## Interpreting results

The expression classes are `both`, `direct_only`, `staged_only` and `neither`. Explicit controls are enforced whenever their columns are present. Without `--require-expression`, expression classes are descriptive. With no controls and no expression requirement, a zero exit only confirms readable, aligned data. Exit 1 indicates a failed numerical requirement. Exit 2 indicates malformed or unsupported data.

This checker covers positive normal inputs and outputs. It excludes zeros, subnormals, negative values, infinity, NaNs, vector sum evaluation and compiler instruction selection. Approximate arithmetic may match neither formula. These counts cannot identify a faulty instruction or establish simulation accuracy. The module does not run device kernels.
