"""Helpers for instrumenting training and parity runs, without framework imports."""

from contextlib import contextmanager
import sys


def sample_indices(numel, count):
    """Use integer arithmetic so the last index cannot round up to numel."""
    if type(numel) is not int or numel <= 0 or type(count) is not int or count <= 0:
        raise ValueError("need a nonempty tensor and a positive sample count")
    count = min(numel, count)
    if count == 1:
        return [0]
    return [i * (numel - 1) // (count - 1) for i in range(count)]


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
                and function in ("train", "training_step", "train_step", "compute_loss", "run"))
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
            if training_call(framework, symbol) and symbol not in calls:
                calls.append(symbol)

    try:
        sys.setprofile(observe)
        yield calls
    finally:
        sys.setprofile(None)
