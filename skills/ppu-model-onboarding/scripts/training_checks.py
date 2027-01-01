"""Helpers for instrumenting training and parity runs, without framework imports."""

import ast
from contextlib import ExitStack, contextmanager
import hashlib
import inspect
from pathlib import Path
import sys
import textwrap


def sample_indices(numel, count):
    """Use integer arithmetic so the last index cannot round up to numel."""
    if type(numel) is not int or numel <= 0 or type(count) is not int or count <= 0:
        raise ValueError("need a nonempty tensor and a positive sample count")
    count = min(numel, count)
    if count == 1:
        return [0]
    return [i * (numel - 1) // (count - 1) for i in range(count)]


def source_sha256(symbol):
    """Fingerprint the file defining an imported reference class or function."""
    source = inspect.getsourcefile(symbol)
    if not source:
        raise ValueError("reference has no inspectable Python source")
    return hashlib.sha256(Path(source).read_bytes()).hexdigest()


def check_child_reads(parent, name, replacement):
    """Flag direct self.child.attr reads before swapping a submodule."""
    if not isinstance(name, str) or not name.isidentifier() or name not in dir(parent):
        raise ValueError("expected an existing direct child name")
    source = textwrap.dedent(inspect.getsource(type(parent).forward))
    reads = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Attribute) or not isinstance(node.ctx, ast.Load):
            continue
        child = node.value
        if (isinstance(child, ast.Attribute) and child.attr == name
                and isinstance(child.value, ast.Name) and child.value.id == "self"):
            reads.add(node.attr)
    missing = sorted(reads.difference(dir(replacement)))
    if missing:
        raise ValueError(f"parent reads attributes missing from {name}: {missing}")
    return sorted(reads)


def embedding_probe_rows(row_ids, start, stop, count):
    """Choose touched rows and one untouched control, local to [start, stop)."""
    if (any(type(x) is not int for x in (start, stop, count))
            or not 0 <= start <= stop or count <= 0):
        raise ValueError("expected nonnegative shard bounds and a positive sample count")
    active = set()
    for row in row_ids:
        if type(row) is not int or row < 0:
            raise ValueError("expected nonnegative global row IDs")
        if start <= row < stop:
            active.add(row - start)
    ordered = sorted(active)
    indices = sample_indices(len(ordered), count) if ordered else []
    control = next((i for i in range(stop - start) if i not in active), None)
    return [ordered[i] for i in indices], control


@contextmanager
def distributed_preflight(device):
    """Have all ranks reject a failed local check before any enters model code."""
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        raise RuntimeError("initialize the process group before distributed_preflight")
    world = dist.get_world_size()
    status = torch.tensor([world], dtype=torch.int32, device=device)
    error = None
    try:
        yield
    except (Exception, SystemExit) as exc:
        error = exc
        status.fill_(dist.get_rank())
    dist.all_reduce(status, op=dist.ReduceOp.MIN)
    failed = status.item()
    if failed != world:
        raise RuntimeError(f"preflight failed on rank {failed}, inspect local exceptions") from error


def direct_parameter_keys(root, prefix=""):
    """Resolve direct parameter names for an FSDP init callback before wrapping."""
    if not isinstance(prefix, str) or (prefix and not all(prefix.split("."))):
        raise ValueError("expected a module path without empty components")
    owners = {}
    seen = {}
    for path, module in root.named_modules(remove_duplicate=False):
        base = ".".join(part for part in (prefix, path) if part)
        keys = {}
        for name, param in module.named_parameters(recurse=False, remove_duplicate=False):
            full = f"{base}.{name}" if base else name
            if id(param) in seen:
                raise ValueError(f"shared parameter {seen[id(param)]} and {full}, map aliases explicitly")
            seen[id(param)] = full
            keys[name] = full
        owners[id(module)] = (module, keys)

    def resolve(module):
        if id(module) not in owners:
            raise ValueError("module outside the original unwrapped tree")
        _, keys = owners[id(module)]
        current = dict(module.named_parameters(recurse=False, remove_duplicate=False))
        if current.keys() != keys.keys():
            raise ValueError("direct parameter names changed after indexing")
        return [(full, name, current[name]) for name, full in keys.items()]

    return resolve


def check_mask_shape(scores, mask):
    """Require a mask to broadcast into the scores without growing the result."""
    scores, mask = tuple(scores), tuple(mask)
    if (any(type(d) is not int or d < 0 for d in scores + mask)
            or len(mask) > len(scores)
            or any(m != 1 and m != s for s, m in zip(reversed(scores), reversed(mask)))):
        raise ValueError(f"mask {mask} cannot broadcast into scores {scores}")


def check_routes(topk_ids, expert, tokens, slots):
    """Compare one expert's pre-capacity dispatch with a small CPU routing table."""
    if (type(expert) is not int or expert < 0 or not topk_ids or not topk_ids[0]
            or any(len(row) != len(topk_ids[0]) for row in topk_ids)
            or any(type(e) is not int or e < 0 for row in topk_ids for e in row)):
        raise ValueError("expected a nonnegative expert ID and rectangular [tokens, top_k] IDs")
    expected = [(i, j) for i, row in enumerate(topk_ids) for j, value in enumerate(row)
                if value == expert]
    if (len(tokens) != len(slots) or any(type(v) is not int for v in (*tokens, *slots))
            or sorted(zip(tokens, slots)) != expected):
        raise ValueError("routing mismatch, check token and slot axes, offsets and duplicates")


def core_component(module, function):
    """Recognize a custom MCore decoder by its layer and update calls together."""
    if module.startswith(("megatron.core.tensor_parallel.", "megatron.core.transformer.")) and function == "forward":
        return "layer"
    if module.startswith("megatron.core.distributed.") and function == "finalize_model_grads":
        return "gradients"
    if module.startswith("megatron.core.optimizer.") and function == "step":
        return "optimizer"


def training_call(framework, symbol):
    """Look for a model, schedule or trainer on the requested execution path."""
    if not isinstance(symbol, str):
        return False
    module, _, function = symbol.rpartition(".")
    if framework == "megatron":
        return ((module.startswith("megatron.training.") and function == "train_step")
                or (module.startswith("megatron.core.pipeline_parallel.")
                    and function.startswith("forward_backward_"))
                or (module.startswith("megatron.core.models.") and function == "forward")
                or bool(core_component(module, function)))
    if framework == "swift":
        return (module.startswith(("swift.trainers.", "swift.llm.train.", "swift.pipelines.train.",
                                   "swift.megatron.trainers."))
                and function in ("training_step", "train_step"))
    return False


def observed_path(framework, calls):
    if not isinstance(calls, list):
        return False
    components = set()
    for symbol in calls:
        if not training_call(framework, symbol):
            continue
        module, _, function = symbol.rpartition(".")
        component = core_component(module, function)
        if not component:
            return True
        components.add(component)
    return components == {"layer", "gradients", "optimizer"}


@contextmanager
def observe_step(framework):
    """Collect symbols in the current thread for one diagnostic iteration."""
    if framework not in ("megatron", "swift"):
        raise ValueError("expected megatron or swift")
    if sys.getprofile() is not None:
        raise RuntimeError("another profiler is active, use its recorded calls instead")
    calls = []

    def observe(frame, event, arg):
        if event == "call":
            symbol = f"{frame.f_globals.get('__name__', '')}.{frame.f_code.co_name}"
            # Some Swift trainers inherit the entire step from Transformers.
            # Attribute it to the receiver only when its MRO proves that path.
            if framework == "swift" and symbol == "transformers.trainer.training_step":
                for cls in type(frame.f_locals.get("self")).__mro__:
                    if cls.__module__.startswith("swift.trainers."):
                        symbol = f"{cls.__module__}.{cls.__qualname__}.training_step"
                        break
            if training_call(framework, symbol) and symbol not in calls:
                calls.append(symbol)

    try:
        sys.setprofile(observe)
        yield calls
    finally:
        sys.setprofile(None)


@contextmanager
def observe_swift_step(trainer):
    """Trace the first complete step of an initialized Transformers-based Swift trainer."""
    from transformers import TrainerCallback

    calls = []
    with ExitStack() as trace:
        class FirstStep(TrainerCallback):
            current = None
            complete = False

            def on_step_begin(self, args, state, control, **kwargs):
                if self.current is None:
                    self.current = trace.enter_context(observe_step("swift"))

            def on_step_end(self, args, state, control, **kwargs):
                if self.current is not None and not self.complete:
                    trace.close()
                    self.complete = True
                    calls.extend(self.current)
                    if not observed_path("swift", calls):
                        control.should_training_stop = True
                return control

        callback = FirstStep()
        trainer.add_callback(callback)
        try:
            yield calls
        finally:
            trainer.remove_callback(callback)
    if not observed_path("swift", calls):
        raise RuntimeError("no complete Swift trainer step observed, inspect the first step and callbacks")
