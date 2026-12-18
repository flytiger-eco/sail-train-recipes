#!/usr/bin/env bash
# Compatibility alias for the named host training entry.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$HERE/train_EmbodiedAI.GEAR-SONIC-NVlabs.sh"
