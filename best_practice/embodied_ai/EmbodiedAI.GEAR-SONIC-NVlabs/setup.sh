#!/usr/bin/env bash
# Compatibility alias for the named container setup entry.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$HERE/setup_EmbodiedAI.GEAR-SONIC-NVlabs.sh"
