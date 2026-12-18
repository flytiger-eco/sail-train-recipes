"""Decode the PNG frames returned by NuRec before constructing the policy input."""
from __future__ import annotations

import logging

import torch
import torchvision.io
import torchvision.transforms.functional as tvf

logger = logging.getLogger(__name__)

_INSTALLED = False


def _decode_to_chw_uint8(
    image_bytes: bytes,
    frame_size: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Drop-in replacement for ObservationBuffers._decode_to_chw_uint8.

    Same signature/return contract as the official JPEG-only staticmethod, but
    also accepts PNG (the format the shared NuRec renderer emits here).
    """
    buf = torch.frombuffer(bytearray(image_bytes), dtype=torch.uint8)
    if image_bytes[:3] == b"\xff\xd8\xff":
        # Official JPEG hot path (nvJPEG on CUDA / libjpeg on CPU).
        frame = torchvision.io.decode_jpeg(
            buf, mode=torchvision.io.ImageReadMode.RGB, device=device
        )
    else:
        # PNG (lossless). decode_png is CPU-only in torchvision 0.25.0.
        frame = torchvision.io.decode_png(
            buf, mode=torchvision.io.ImageReadMode.RGB
        ).to(device)
    target_h, target_w = frame_size
    return tvf.resize(frame, [target_h, target_w], antialias=True)


def install_png_decode_compat() -> bool:
    """Idempotently patch ObservationBuffers to decode PNG as well as JPEG.

    Returns True on first install, False if already installed. Safe to call from
    every PolicyBundle hook / worker process; the class-level staticmethod is
    resolved at call time, so instances built before the patch also use it.
    """
    global _INSTALLED
    if _INSTALLED:
        return False
    from alpagym_runtime.policies.alpamayo.buffers import ObservationBuffers

    ObservationBuffers._decode_to_chw_uint8 = staticmethod(_decode_to_chw_uint8)
    _INSTALLED = True
    logger.info(
        "[A15SDE][png-compat] ObservationBuffers._decode_to_chw_uint8 patched "
        "to accept PNG (shared NuRec renderer nvJPEG encoder unavailable); "
        "official JPEG path retained via magic-byte sniff."
    )
    return True


# ---------------------------------------------------------------------------
# cosmos_rl version-gap patch (t4d-5, disaggregated + transport=nccl).
# alpagym's nccl_cleanup_hooks.wrap_rollout_buffer_clear expects the newer
# cosmos_rl PolicyStatusManager._publish_payload_transport_cleanup (the
# PayloadTransportRegistry discard protocol); this checkout's cosmos_rl
# predates it, so the Controller crashes during setup under nccl transport.
# A no-op stand-in only loses end-of-run sender-buffer hygiene -- the
# alpagym NcclSender already has its own manifest-to-request timeout plus
# discard-marker GC, so nothing blocks or leaks during the run.
def _publish_payload_transport_cleanup_noop(
    self, rollouts, filtered_rollouts=None
):
    """No-op stand-in for the absent PayloadTransportRegistry cleanup publish."""
    return None


def _install_policy_status_cleanup_patch() -> None:
    try:
        from cosmos_rl.dispatcher.status import PolicyStatusManager

        if not hasattr(PolicyStatusManager, "_publish_payload_transport_cleanup"):
            PolicyStatusManager._publish_payload_transport_cleanup = (
                _publish_payload_transport_cleanup_noop
            )
            logger.info(
                "[A15SDE][cosmos-gap] PolicyStatusManager._publish_payload_transport_cleanup"
                " provided as no-op (this cosmos_rl predates PayloadTransportRegistry)."
            )
    except Exception as error:  # pragma: no cover - defensive
        logger.warning(
            "[A15SDE][cosmos-gap] cleanup patch failed to install: %s", error
        )


_install_policy_status_cleanup_patch()


# ---------------------------------------------------------------------------
# cosmos_rl version-gap module (t4d-5, disaggregated + transport=nccl).
# alpagym's transport/nccl imports four pure-Python naming helpers from
# cosmos_rl.utils.payload_transport.nccl (NCCL_COMPLETION_PREFIX,
# build_cleanup_channel, build_nccl_prefix, build_rollout_prefix); this
# checkout's cosmos_rl predates the payload_transport package entirely, so
# policy/rollout replicas crash at entrypoint build_data_packer with
# ModuleNotFoundError. The helpers only need to be self-consistent within
# alpagym: the Controller side never publishes cleanup in this rev (see the
# no-op patch above), so the channel names are never cross-checked against a
# cosmos counterpart. Injected via sys.modules so no git checkout is touched.
def _install_payload_transport_compat_module() -> None:
    import sys
    import types

    root_name = "cosmos_rl.utils.payload_transport"
    if root_name in sys.modules:
        return  # a real (newer) cosmos_rl provides it; do not shadow

    def build_nccl_prefix(experiment_name: str, job_id: str) -> str:
        """Store-key prefix scoping one experiment + job (mirrors alpagym's)."""
        return f"cosmos:{experiment_name}:{job_id}"

    def build_rollout_prefix(prefix: str, rollout_idx: int) -> str:
        """Per-rollout-replica subprefix under ``prefix`` (mirrors alpagym's)."""
        return f"{prefix}:rollout_comm:{rollout_idx}"

    def build_cleanup_channel(prefix: str) -> str:
        """Redis channel name for controller->rollout discard cleanup."""
        return f"{prefix}:cleanup"

    root = types.ModuleType(root_name)
    root.__path__ = []
    nccl = types.ModuleType(root_name + ".nccl")
    nccl.NCCL_COMPLETION_PREFIX = "nccl:"
    nccl.build_nccl_prefix = build_nccl_prefix
    nccl.build_rollout_prefix = build_rollout_prefix
    nccl.build_cleanup_channel = build_cleanup_channel
    sys.modules[root_name] = root
    sys.modules[root_name + ".nccl"] = nccl
    logger.info(
        "[A15SDE][cosmos-gap] cosmos_rl.utils.payload_transport.nccl provided as a"
        " compat module (NCCL_COMPLETION_PREFIX + channel builders; this cosmos_rl"
        " predates PayloadTransportRegistry)."
    )


_install_payload_transport_compat_module()
