"""Inspect the installed ms-swift training path without constructing a model."""

import argparse
from collections.abc import Mapping
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys

from find_transformers_provider import candidates


def symbol(obj):
    if callable(obj):
        return f"{obj.__module__}.{obj.__qualname__}"
    return None


def registrations(registry, architectures, model_id, check_version):
    """Keep all plausible registrations. Never silently choose the first match."""
    if not isinstance(registry, Mapping) or not registry:
        raise ValueError("no Swift registry, inspect the pinned release")
    matches = []
    for key, meta in registry.items():
        common = sorted(set(architectures).intersection(meta.architectures or ()))
        groups = [group for group in meta.model_groups if model_id and any(
            model_id in (model.hf_model_id, model.ms_model_id) for model in group.models)]
        if not common and not groups:
            continue
        for group in groups or [None]:
            requirements = getattr(group, "requires", None)
            if requirements is None:
                requirements = meta.requires
            missing = []
            for requirement in requirements or ():
                try:
                    check_version(requirement)
                except ImportError:
                    missing.append(requirement)
            matches.append(dict(model_type=key, architectures=common, exact_id=group is not None,
                                loader=symbol(meta.loader), template=getattr(group, "template", None)
                                or meta.template, unmet_requirements=missing))
    return matches


def inspect_runtime(config, model_id, reference):
    import swift
    import transformers
    from transformers.models.auto import modeling_auto
    from transformers.utils.versions import require_version

    try:
        registry = importlib.import_module("swift.model")
    except ModuleNotFoundError as exc:
        if exc.name != "swift.model":
            raise
        registry = importlib.import_module("swift.llm")

    hf = candidates(config, vars(modeling_auto))
    architectures = config.get("architectures") or []
    rows = registrations(registry.MODEL_MAPPING, architectures, model_id, require_version)
    trainer = getattr(swift, "Seq2SeqTrainer", None)
    report = dict(scope="imports_and_registry_only", swift=swift.__version__,
                  transformers=transformers.__version__, registry=registry.__name__,
                  trainer=symbol(trainer), registrations=rows, provider=hf)
    exact = [row for row in rows if row["exact_id"]]
    choices = exact or rows
    ready = (len(choices) == 1 and bool(choices[0]["loader"]) and
             not choices[0]["unmet_requirements"] and
             (not architectures or bool(choices[0]["architectures"])))
    if reference is not None:
        # Only resolve a class found independently in the installed library's
        # built-in tables. Never import a module specified by the checkpoint.
        names = hf["matching_architectures"]
        if len(names) != 1:
            raise ValueError("source comparison needs one matching built-in architecture")
        cls = getattr(transformers, names[0])
        source = inspect.getsourcefile(cls)
        if not source:
            raise ValueError("built-in architecture has no inspectable Python source")
        actual = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        expected = hashlib.sha256(reference.read_bytes()).hexdigest()
        report["source"] = dict(symbol=symbol(cls), loaded_sha256=actual,
                                reference_sha256=expected, matches=actual == expected)
        ready = ready and actual == expected
    return report, ready


def main(output):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("snapshot", type=Path, help="local directory or config.json")
    parser.add_argument("--model-id", help="exact public ID for group-specific requirements")
    parser.add_argument("--reference", type=Path, help="expected Transformers modeling file")
    parser.add_argument("--require-import", action="append", default=[], metavar="MODULE",
                        help="also import this trusted worker dependency, repeat as needed")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", MODELSCOPE_OFFLINE="1")
    try:
        path = args.snapshot
        if path.is_dir():
            path /= "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("expected a configuration object")
        report, ready = inspect_runtime(config, args.model_id, args.reference)
        for name in dict.fromkeys(args.require_import):
            if not all(part.isidentifier() for part in name.split(".")):
                raise ValueError("expected a dotted Python module name")
            importlib.import_module(name)
            report.setdefault("extra_imports", []).append(name)
        print(json.dumps(report, sort_keys=True), file=output)
        return 0 if ready else 1
    except (ImportError, OSError, AttributeError, TypeError, RuntimeError, ValueError) as error:
        print(f"Swift inspection failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    # Keep stdout parseable even when framework initialization logs to fd 1.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as output:
        os.dup2(2, 1)
        sys.exit(main(output))
