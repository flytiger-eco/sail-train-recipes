#!/usr/bin/env bash
# Container-side fresh dependency build and runtime assembly.
set -euo pipefail
: "${ROOT:?Set a new mounted workspace ROOT}"
: "${ACCEPT_ISAAC_EULA:?Read the Isaac Sim/Kit terms and explicitly set yes}"
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python3 -B "$HERE/drivers/setup_runtime.py"
