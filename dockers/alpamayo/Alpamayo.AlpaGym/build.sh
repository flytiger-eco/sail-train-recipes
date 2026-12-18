#!/usr/bin/env bash
# Stream only the recipe files. Assets and training outputs never enter the build context.
set -euo pipefail
cd "$(dirname "$0")/../../.."
target=${1:-runtime}
case "$target" in
  training|recipe|m890_grpc|runtime) ;;
  *) echo "Usage: $0 [training|recipe|m890_grpc|runtime]" >&2; exit 2 ;;
esac
helper=dockers/alpamayo/Alpamayo.AlpaGym
recipe=best_practice/alpamayo/alpamayo1.5/Alpamayo.AlpaGym
dockerfile=dockers/Dockerfile.AlpamayoAlpaGym
base=${BASE_IMAGE:-$(sed -n 's/^ARG BASE_IMAGE=//p' "$dockerfile")}
image=${IMAGE:-alpamayo-alpagym:m890}
if [[ "$target" != runtime ]]; then image=${IMAGE:-alpamayo-alpagym:$target}; fi
args=(--network host --target "$target" --build-arg "BASE_IMAGE=$base" -t "$image" -f "$dockerfile")
COPYFILE_DISABLE=1 tar --exclude=__pycache__ --exclude='*.pyc' -czf - \
  "$dockerfile" "$helper"/*.py "$helper"/*.json \
  dockers/patches/alpagym-*.patch dockers/requirements/alpamayo/*.txt \
  dockers/requirements/alpamayo/Alpamayo.AlpaGym.nurec.json \
  "$recipe"/*.py "$recipe/assets.json" "$recipe/runtime" | DOCKER_BUILDKIT=1 docker build "${args[@]}" -
