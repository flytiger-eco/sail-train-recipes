# Contributing

Thanks for your interest in contributing to the SAIL training recipes.

## Reporting Issues

- For a bug report, include the model/recipe path, target hardware (e.g. M890), image tag, and the full error message or training log.
- For a new recipe request, describe the model, the workload, and the hardware you want it tuned for.

## Local Setup

Start in the case directory linked from the [model guides](docs/README.md).

1. Follow the case README to pull the image or build it with the case directory as the Docker build context.
2. Launch the container with the model repository and datasets mounted, following the run commands in the case README.
3. Run the tuning script and collect logs from `${OUTPUT_DIR}/${tag}/`.

## Submitting Pull Requests

1. Open an issue first and describe the change. **Every PR must be linked to an issue**; this repository enforces a PR-issue-link check.
2. Create a feature branch from `master` and keep the change scoped to one topic.
3. Put benchmarks in `benchmark/<framework>/<model>/` and training examples in `best_practice/<task>/<case>/`. Keep `README.md`, `Dockerfile`, `patches/` and launchers together. For RL, include the framework in the case name when multiple implementations exist and use `run.sh` as the entry point.
4. Update the case's `README.md` and the model index in `docs/<model>/README.md` with usage details and performance numbers (hardware, image tag, workload shape, throughput). If you add a new model, link it from `docs/README.md` and the table in the root `README.md`.
5. Use concise commit messages with a conventional prefix (`feat:`, `fix:`, `docs:`, `chore:`).
6. Open the PR with a short description of the change, the target hardware, and the performance impact.

## Recipe CI and image delivery

Use the case directory relative to the repository root as the case ID in the
PR template and manual builds. For example, `benchmark/mcore/qwen3.5` and
`best_practice/sft/qwen3.5` are separate cases with different Dockerfiles.
Use the full path without a trailing slash. Each case is its own build context.

### Before opening a PR

Run the affected workloads on your hardware. Copy the validation block in the
[PR template](.github/PULL_REQUEST_TEMPLATE.md) once per affected case. Include
the tested source revision, hardware and card count, image, reproduction command,
and observed results such as steps, loss or throughput. Update the record after
relevant changes. Link to public results instead of uploading raw training logs.

`Recipe CI` checks for these records on changes to case code, data files and
image inputs. Editing the PR description reruns the checks. Pure documentation
edits outside image inputs need no record. Reviewers verify that the evidence
matches the change. The automatic check only verifies the fields are present.
The Copilot review job runs separately. Repository administrators can require
`Recipe CI` in branch rules alongside the organization's existing checks.

Run these checks from the repository root with Python 3.12, Ruby 3 and Bash.
They need no accelerator, registry login or Docker daemon.

```bash
python3 -m unittest discover -s tests -v
ruby tools/ci/recipes.rb all
```

The tests cover links, syntax, patches, workflow wiring and supported launcher
previews. The optional Qwen3.5 cluster workflow remains manual. No PR or image
build starts a training job.

### Build a candidate

In Actions, choose **Build recipe images** and run the workflow from `master`.
Enter a case ID and a reviewed branch in this repository or a full commit SHA
reachable from one. Only request builds of trusted code. To override declared
Docker arguments, supply a JSON object of strings such as
`{"PYPI_INDEX_URL":"https://mirrors.aliyun.com/pypi/simple/"}`.
Leave the [package mirror arguments](README.md#choose-package-mirrors)
unset in `build.yaml` so automatic builds use the Dockerfile defaults.
Never put secrets in these arguments.

By default the image stays on the ephemeral runner. Enable **push** to publish
a candidate for testing. An optional tag suffix replaces the run ID. Candidates
use `<prefix>-candidate-<12-char-sha>-<suffix>` and a separate cache from releases.
Disable **cache** for a clean build. The job summary records the source revision,
Dockerfile, tags, digest and publication status.

### Automatic builds

On a push to `master`, the workflow selects changed Dockerfiles, Docker ignore
files, patches, build settings and local COPY/ADD inputs. A script mounted at
runtime can change without rebuilding its image. A deleted case is skipped.
One failed build does not cancel other cases.

New cases default to the case ID with slashes replaced by hyphens.
Existing cases keep their tag prefixes, including `qwen35` for MCore
and `qwen3.5-sft_bridge` for Bridge SFT. Release builds push
commit and UTC timestamp tags to `ghcr.io/<owner>/<repository>`. After a
successful build, the workflow checks for newer changes to that image before
updating `<prefix>` and `<prefix>-latest`. Use the digest for reproducible pulls.
A published image confirms the build only. Check the PR for hardware results.

Most cases need only a Dockerfile. An optional `build.yaml` next to it can set
a unique tag prefix, non-secret Docker ARG values or extra repository-relative
paths that should trigger a rebuild. This example assumes a Dockerfile that
declares `BASE_IMAGE`.

```yaml
name: example-training
build_args:
  BASE_IMAGE: "registry.example.org/framework:v1"
watch:
  - shared/base
```

Use `watch` for indirect inputs such as build-time bind mounts. Watched paths
do not extend the Docker build context. See the [FastWAM settings](best_practice/embodied/fastwam/build.yaml)
for a case with a required base image. Configure `BASE_REGISTRY_USERNAME` and
`BASE_REGISTRY_PASSWORD` in repository secrets for private base images and
allow the workflow to write the GHCR package.

## Code Style

- Keep tuning scripts self-contained; expose knobs through environment variables with safe defaults, and avoid hard-coded machine-specific paths.
- Do not commit large binaries, datasets, checkpoints, logs, or credentials (`.gitignore` covers the common cases).
- Shell scripts should pass `bash -n`; Python scripts should run under the image's Python without extra dependencies.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](./LICENSE). Individual scripts copied from upstream projects keep their original licenses.
