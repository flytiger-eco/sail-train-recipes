"""One local NuRec gRPC frame, with no external services or training."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import time

import grpc
from grpc_health.v1 import health_pb2, health_pb2_grpc
import numpy as np
from PIL import Image

from nurec.grpc.pose import grpc_pose_to_torch_se3, se3_to_grpc_pose
from nurec.grpc.protos import common_pb2 as common
from nurec.grpc.protos import sensorsim_pb2 as sim
from nurec.grpc.protos.sensorsim_pb2_grpc import SensorsimServiceStub


def render(channel, scene, out, replay=None):
    client = SensorsimServiceStub(channel)
    empty = common.Empty()
    version = client.get_version(empty, timeout=10)
    ids = sorted(client.get_available_scenes(empty, timeout=10).scene_ids)
    print("NuRec", version.version_id, "scenes", ids, flush=True)
    if 'pai_'+scene in ids:
        scene = 'pai_'+scene
    if scene not in ids:
        raise ValueError(f"Scene not advertised: {scene}")
    cameras = client.get_available_cameras(sim.AvailableCamerasRequest(scene_id=scene), timeout=180)
    camera = min(cameras.available_cameras, key=lambda c: ('front' not in c.logical_id.lower(), c.logical_id))
    tracks = client.get_available_trajectories(sim.AvailableTrajectoriesRequest(scene_id=scene), timeout=120)
    poses = tracks.available_trajectories[0].trajectory.poses
    sample = poses[len(poses)//2]
    world = grpc_pose_to_torch_se3(sample.pose) @ grpc_pose_to_torch_se3(camera.rig_to_camera)
    sensor = se3_to_grpc_pose(world.cpu().numpy())
    request = sim.CameraRenderRequest(scene_id=scene, resolution_h=320, resolution_w=1,
        camera_intrinsics=camera.intrinsics, frame_start_us=sample.timestamp_us,
        frame_end_us=sample.timestamp_us+1, sensor_pose=sim.PosePair(start_pose=sensor, end_pose=sensor),
        image_format=sim.PNG, image_quality=95)
    if replay:
        packet = replay.read_bytes()
        original = sim.CameraRenderRequest.FromString(packet)
        # Permit pose rounding differences only. Keep all other request settings identical.
        request.sensor_pose.CopyFrom(original.sensor_pose)
        if request.SerializeToString(deterministic=True) != packet:
            raise ValueError('Replay differs in fields other than camera pose')
    print("Rendering", camera.logical_id, sample.timestamp_us, flush=True)
    result = client.render_camera(request, timeout=300).camera_render_outputs[0]
    img = Image.open(BytesIO(result.image_bytes))
    rgb = np.asarray(img.convert("RGB"))
    if img.format != 'PNG' or img.size != (result.image_width, result.image_height) or rgb.std() == 0:
        raise ValueError("Invalid frame")
    packet = request.SerializeToString(deterministic=True)
    report = dict(scene_id=scene, camera=camera.logical_id, timestamp_us=sample.timestamp_us,
                  shape=rgb.shape, request_sha256=hashlib.sha256(packet).hexdigest(),
                  rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), mean=float(rgb.mean()))
    out.mkdir()
    (out/'frame.png').write_bytes(result.image_bytes)
    (out/'request.pb').write_bytes(packet)
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('artifact', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--request', type=Path, help='Replay reference request with identical scene and camera settings')
    args = p.parse_args()
    path = args.artifact.resolve(strict=True)
    if path.suffix != '.usdz' or not path.is_file() or args.out.exists():
        p.error('Need a USDZ file and a new output directory')
    command = [sys.executable, '-B', '-c', 'from nurec.grpc.serve import serve_grpc; serve_grpc()',
               '--host', '127.0.0.1', '--port', '18080', '--renderer', 'gsplat', '--enable-editing-actors', '--artifact-glob', str(path)]
    process = subprocess.Popen(command)
    try:
        import socket
        ready_by = time.monotonic()+120
        while True:
            if process.poll() is not None:
                raise RuntimeError(f'Server exited with {process.returncode}')
            try:
                with socket.create_connection(('127.0.0.1', 18080), timeout=1):
                    break
            except OSError:
                if time.monotonic() > ready_by:
                    raise TimeoutError('NuRec server did not bind')
                time.sleep(.5)
        with grpc.insecure_channel('127.0.0.1:18080', options=[('grpc.enable_http_proxy', 0)]) as channel:
            health = health_pb2_grpc.HealthStub(channel)
            deadline = time.monotonic()+120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'Server exited with {process.returncode}')
                try:
                    reply = health.Check(health_pb2.HealthCheckRequest(), timeout=2, wait_for_ready=True)
                    if reply.status == health_pb2.HealthCheckResponse.SERVING:
                        render(channel, path.stem, args.out, args.request)
                        return
                except grpc.RpcError as e:
                    if e.code() not in (grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.UNAVAILABLE):
                        raise
                time.sleep(.5)
            raise TimeoutError('NuRec gRPC did not become ready')
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == '__main__':
    main()
