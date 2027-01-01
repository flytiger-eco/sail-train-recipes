"""Check the installed Transformers registry without constructing a model."""

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import sys


def candidates(config, registry):
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type.strip():
        raise ValueError("expected a model_type in the local config")
    architectures = config.get("architectures") or []
    if not isinstance(architectures, list) or not all(isinstance(a, str) for a in architectures):
        raise ValueError("expected a list of architecture names")
    found = set()
    tables = 0
    for name, mapping in registry.items():
        if not (name.startswith("MODEL_") and name.endswith("_MAPPING_NAMES")
                and isinstance(mapping, Mapping)):
            continue
        tables += 1
        names = mapping.get(model_type, ())
        if isinstance(names, str):
            names = [names]
        if isinstance(names, (list, tuple)):
            found.update(value for value in names if isinstance(value, str))
    if not tables:
        raise ValueError("registry format unknown, inspect the pinned provider manually")
    return dict(scope="registry_only", model_type=model_type,
                matching_architectures=sorted(found.intersection(architectures)),
                other_candidates=sorted(found.difference(architectures)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="local snapshot directory or config.json")
    args = parser.parse_args()
    try:
        path = args.snapshot
        if path.is_dir():
            path = path / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("expected a JSON object")
        import transformers
        from transformers.models.auto import modeling_auto

        report = candidates(config, vars(modeling_auto))
        report["transformers"] = transformers.__version__
    except (ImportError, OSError, ValueError, RuntimeError, AttributeError) as error:
        print(f"Provider lookup unavailable: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report))
    return 0 if report["matching_architectures"] or report["other_candidates"] else 1


if __name__ == "__main__":
    sys.exit(main())
