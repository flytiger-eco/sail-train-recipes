"""Transparent gRPC service-name bridge for the NuRec sensorsim renderer.

AlpaSim 0.134.0 talks to the renderer via proto package
    nre.grpc.protos.sensorsim.SensorsimService
while our NuRec 26.10.0 serve registers
    nurec.grpc.protos.sensorsim.SensorsimService

Method names and message field numbers on the render path (get_version,
get_available_scenes, render_rgb -> RGBRenderRequest/RGBRenderReturn) are
wire-compatible (NuRec is a strict superset), so a raw-byte passthrough proxy
that only rewrites the service-name prefix bridges the two.

This file is our own tooling; it does NOT modify any read-only NuRec/AlpaSim
source. It runs a plain sync gRPC server on LISTEN_PORT and forwards to
BACKEND (the real NuRec serve).
"""

import logging
import sys
import time
from concurrent import futures

import grpc

LISTEN_HOST = "127.0.0.1"
LISTEN_PORT = 18081
BACKEND = "127.0.0.1:18080"

CLIENT_PREFIX = "/nre.grpc.protos."
BACKEND_PREFIX = "/nurec.grpc.protos."

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s:\t%(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("sensorsim-bridge")

_backend_channel = grpc.insecure_channel(BACKEND)


class _BridgeHandler(grpc.GenericRpcHandler):
    """Route any unary-unary method of the client service to the backend."""

    def service_name(self):
        # Match the AlpaSim-facing service so grpc dispatches its methods here.
        return "nre.grpc.protos.sensorsim.SensorsimService"

    def service(self, handler_call_details):
        method = handler_call_details.method  # e.g. /nre.grpc.protos.sensorsim.SensorsimService/render_rgb
        if not method.startswith(CLIENT_PREFIX):
            return None
        backend_method = BACKEND_PREFIX + method[len(CLIENT_PREFIX):]

        def behavior(request_bytes, context):
            t0 = time.monotonic()
            short = method.rsplit("/", 1)[-1]
            try:
                multi = _backend_channel.unary_unary(
                    backend_method,
                    request_serializer=None,
                    response_deserializer=None,
                )
                remaining = context.time_remaining()
                timeout = remaining if remaining and remaining > 0 else None
                # Forward the scene-registration headers so the backend's
                # on-demand interceptor (x-nre-scene-url / x-nre-scene-id) can
                # register local multi-scene usdz artifacts; everything else is
                # dropped as before (hop-by-hop / telemetry stays local).
                fwd_meta = tuple(
                    (k, v)
                    for k, v in context.invocation_metadata()
                    if k.lower().startswith("x-nre-")
                )
                resp = multi(request_bytes, timeout=timeout, metadata=fwd_meta)
                log.info(
                    "proxied %-22s -> %d bytes (%.3fs)",
                    short, len(resp or b""), time.monotonic() - t0,
                )
                return resp
            except grpc.RpcError as e:
                log.error("backend %s failed: %s %s", short, e.code(), e.details())
                context.set_code(e.code())
                context.set_details(e.details() or "")
                return b""

        return grpc.unary_unary_rpc_method_handler(
            behavior, request_deserializer=None, response_serializer=None
        )


def serve():
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=8),
        handlers=(_BridgeHandler(),),
    )
    addr = f"{LISTEN_HOST}:{LISTEN_PORT}"
    server.add_insecure_port(addr)
    server.start()
    log.info("sensorsim bridge listening on %s -> backend %s", addr, BACKEND)
    log.info("rewrite %s*  =>  %s*", CLIENT_PREFIX, BACKEND_PREFIX)
    sys.stdout.flush()
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == "__main__":
    serve()
