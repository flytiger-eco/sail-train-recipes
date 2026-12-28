#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
folder=Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1
mkdir -p "assets/$folder/Materials/Textures"
for asset in default_ground_plane.usda Materials/Textures/default_ground_plane_{albedo,roughness}.png; do
  file="assets/$folder/$asset"
  if [[ ! -s "$file" ]]; then
    curl -fsSL --retry 2 --max-time 90 "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/$folder/$asset" -o "$file.tmp"
    mv "$file.tmp" "$file"
  fi
done
