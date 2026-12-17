#!/usr/bin/env bash
# Host-side verified single-card continuation; no default host card.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DRIVERS="$HERE/../../../dockers/embodied_ai/EmbodiedAI.GEAR-SONIC-NVlabs"
exec python3 -B "$DRIVERS/launch_train.py"
