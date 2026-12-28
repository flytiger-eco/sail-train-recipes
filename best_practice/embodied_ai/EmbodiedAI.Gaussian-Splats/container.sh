#!/usr/bin/env bash
set -euo pipefail
case "$1" in
    build) exec bash /recipe/quality/build.sh ;;
    quality)
        export LD_LIBRARY_PATH="/gl:${LD_LIBRARY_PATH:-}"
        "$b/blender" -b -t 12 --factory-startup --python-exit-code 1 \
            -P /recipe/quality/hybrid.py -- CUDA bridge "$SAMPLES" "$SCENE"
        export PYTHONPATH=/deps
        exec /venv/bin/python -u /recipe/quality/primary_ordered.py "$SCENE"
        ;;
    performance)
        export PYTHONPATH=/deps
        exec /venv/bin/python -u /recipe/renderer/shadow.py
        ;;
    check)
        export PYTHONPATH=/deps:/recipe/renderer:/recipe/quality
        exec /venv/bin/python /recipe/preflight.py
        ;;
    *) exit 2 ;;
esac
