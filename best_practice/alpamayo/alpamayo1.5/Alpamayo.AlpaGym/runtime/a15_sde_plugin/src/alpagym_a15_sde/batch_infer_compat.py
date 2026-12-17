"""Allow a bounded wait for sibling rollouts in the inference worker."""
from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_TIMING = os.environ.get("A15_LIFECYCLE_TIMING") == "1"


@dataclass(frozen=True, slots=True)
class _Req:
    ident: int
    model_input: object
    result: object
    enqueued: float = 0.0


def install_batch_wait() -> bool:
    """Patch ``InferenceEngine.infer``/``run_loop`` when ALPAGYM_INFER_BATCH_WAIT_S > 0."""
    raw = os.environ.get("ALPAGYM_INFER_BATCH_WAIT_S", "")
    wait_s = float(raw) if raw else 0.0
    if wait_s <= 0.0:
        return False
    dead_s = float(os.environ.get("ALPAGYM_INFER_BATCH_DEAD_S", "10"))
    from alpagym_runtime.inference import inference_engine as IE

    if getattr(IE.InferenceEngine.run_loop, "_a15_batch_wait", False):
        return True  # already patched (idempotent across hooks)

    def infer(self, model_input):
        """Enqueue one ModelInput tagged with the requester thread; return its future."""
        from concurrent.futures import Future

        future = Future()
        request = _Req(
            ident=threading.get_ident(),
            model_input=model_input,
            result=future,
            enqueued=time.monotonic() if _TIMING else 0.0,
        )
        self._queue.put(request)
        return future

    def run_loop(self) -> None:
        """Drain the queue and dispatch batches until shutdown drains it."""
        live: dict[int, float] = {}           # requester thread -> last enqueue (monotonic)
        last_resolved: dict[int, float] = {}
        sizes: Counter[int] = Counter()
        n_batches = 0
        while True:
            # --- Phase 1: collect a batch (block for the first, then WAIT for other live requesters) ---
            first = self._queue.get()
            if isinstance(first, IE._Shutdown):
                return
            batch: list[_Req] = [first]
            saw_shutdown = False
            t_first = time.monotonic()
            live[first.ident] = t_first
            deadline = t_first + wait_s
            while len(batch) < self._max_batch_size:
                now = time.monotonic()
                seen = {r.ident for r in batch}
                pending_live = [t for i, t in live.items() if i not in seen and now - t < dead_s]
                remaining = deadline - now
                if not pending_live or remaining <= 0.0:
                    break
                try:
                    item = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if isinstance(item, IE._Shutdown):
                    saw_shutdown = True
                    break
                live[item.ident] = time.monotonic()
                batch.append(item)
            sizes[len(batch)] += 1
            n_batches += 1
            ready = time.monotonic() if _TIMING else 0.0
            if _TIMING:
                queue_waits = [ready - req.enqueued for req in batch]
                observation_gaps = [
                    req.enqueued - last_resolved[req.ident]
                    for req in batch if req.ident in last_resolved
                ]
            if n_batches % 50 == 0:
                waited = time.monotonic() - t_first
                for ident in [i for i, t in live.items() if t_first - t > 10 * dead_s]:
                    live.pop(ident, None)  # threads of finished sessions; idents may be reused
                logger.info("[A15SDE][batch-wait] batches=%d sizes=%s live=%d last_wait=%.3fs",
                            n_batches, dict(sorted(sizes.items())), len(live), waited)

            # --- Phase 2: dispatch through the model (verbatim from the official loop) ---
            try:
                stack_start = time.monotonic() if _TIMING else 0.0
                model_inputs = [req.model_input for req in batch]
                batched_model_input = IE.BatchedModelInput.stack(model_inputs)
                stack_done = time.monotonic() if _TIMING else 0.0
                with IE.timed_scope(
                    "rollout/inference_forward", category="compute_gpu_wall", gpu_snapshot=True
                ):
                    batched_model_output: IE.BatchedModelOutput = (
                        self._inference_model.sample_trajectories_from_data(
                            batched_model_input,
                            self._sampling_config,
                            return_trace_for_rl=self._return_trace_for_rl,
                        )
                    )
                model_done = time.monotonic() if _TIMING else 0.0
                model_outputs = batched_model_output.unbind()
                if len(model_outputs) != len(model_inputs):
                    raise ValueError(
                        f"InferenceEngine: {len(model_outputs)} ModelOutput(s) returned for "
                        f"{len(model_inputs)} ModelInput(s)"
                    )
            except BaseException:
                logger.exception("InferenceEngine forward pass failed; killing process")
                from alpagym_runtime.perf.instrument.store import try_get_perf_store

                store = try_get_perf_store()
                if store is not None:
                    try:
                        store.write_atomic()
                    except Exception:
                        logger.exception("InferenceEngine failed to flush perf artifact")
                sys.stderr.flush()
                os._exit(1)

            # --- Phase 3: resolve futures and honour shutdown ---
            unbind_done = time.monotonic() if _TIMING else 0.0
            for req, model_output in zip(batch, model_outputs, strict=True):
                req.result.set_result(model_output)
            if _TIMING:
                done = time.monotonic()
                for req in batch:
                    last_resolved[req.ident] = done
                logger.info(
                    "[A15ROLL][engine] B=%d collect=%.6fs queue_wait_mean=%.6fs "
                    "observation_gap_mean=%.6fs stack=%.6fs model=%.6fs unbind=%.6fs "
                    "resolve=%.6fs total=%.6fs",
                    len(batch),
                    ready - t_first,
                    sum(queue_waits) / len(queue_waits),
                    (sum(observation_gaps) / len(observation_gaps)
                     if observation_gaps else float("nan")),
                    stack_done - stack_start,
                    model_done - stack_done,
                    unbind_done - model_done,
                    done - unbind_done,
                    done - t_first,
                )
            if saw_shutdown:
                return

    run_loop._a15_batch_wait = True  # type: ignore[attr-defined]
    IE.InferenceEngine.run_loop = run_loop
    IE.InferenceEngine.infer = infer
    logger.info(
        "[A15SDE][batch-wait] InferenceEngine.infer/run_loop patched: wait up to %.3fs per batch "
        "for max_batch_size rows or until no other live requester (dead after %.1fs).",
        wait_s, dead_s,
    )
    return True
