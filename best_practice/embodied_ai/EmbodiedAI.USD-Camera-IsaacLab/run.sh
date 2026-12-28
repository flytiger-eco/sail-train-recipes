#!/usr/bin/env bash
# Run one capture in an isolated container and export the checked data.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${GPU:?Choose an allocated physical device index}"
: "${IMAGE:?Set IMAGE to the prepared PhysX camera image}"
: "${PHYSX_STAGE:?Set PHYSX_STAGE to the prepared Docker volume name}"
[[ ${OMNI_KIT_ACCEPT_EULA:-} == yes ]] || { echo "Kit license acceptance required" >&2; exit 1; }
seed=${SCENE_SEED:-42}
[[ $GPU =~ ^[0-9]+$ && $seed =~ ^[0-9]{1,10}$ && $PHYSX_STAGE =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] ||
    { echo 'Invalid physical device, seed or volume name' >&2; exit 2; }
(( 10#$seed <= 4294967295 )) || { echo 'Scene seed exceeds uint32' >&2; exit 2; }

assets=${USD_ASSETS:-"$PWD/assets"}
ground="$assets/Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1"
[[ "$assets" == /* && -s "$ground/default_ground_plane.usda" &&
   -s "$ground/Materials/Textures/default_ground_plane_albedo.png" &&
   -s "$ground/Materials/Textures/default_ground_plane_roughness.png" ]] ||
    { echo 'Prepare the ground assets with bash assets.sh or set USD_ASSETS' >&2; exit 1; }
docker volume inspect "$PHYSX_STAGE" >/dev/null
image_id=$(docker image inspect --format '{{.Id}}' "$IMAGE")
uuid=$(bash device.sh 128)

out=$(mktemp -d "${OUTPUT_ROOT:-$PWD}/camera.XXXXXXXX")
printf 'Device %s, seed %s, output %s\n' "$GPU" "$seed" "$out"
printf '%s\n' "$image_id" > "$out/image.id"
container=$(docker create --pull never --network none --shm-size 4g --ulimit core=0 \
    --device /dev/alixpu --device /dev/alixpu_ctl --device "/dev/alixpu_ppu$GPU" \
    -v "$PHYSX_STAGE:/stage:ro" -v /stage/build/runs \
    -v "$assets:/data/assets:ro" -v "$PWD/physx:/camera:ro" \
    -e OMNI_KIT_ACCEPT_EULA -e SCENE_SEED="$seed" -e UUID="$uuid" \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
    -w /stage --entrypoint bash "$image_id" /camera/entrypoint.sh)
trap 'docker rm -fv "$container" >/dev/null' EXIT
docker start -a "$container" 2>&1 | tee "$out/run.log"
[[ $(docker wait "$container") == 0 ]]
for file in child.json geometry.json poses.npy reset.npy timings.json {f5,f20,f50,f100}.npz {info5,info20,info50,info100}.json; do
    docker cp "$container:/tmp/capture/$file" "$out/$file"
done
(cd "$out" && sha256sum *.json *.npz *.npy image.id > SHA256SUMS)
echo "Capture complete in $out"
