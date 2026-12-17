#!/usr/bin/env bash
# Cache only the Isaac Sim 4.5 Grid asset required by this plane configuration.
set -euo pipefail
root=${1:?Supply a new or previously verified local asset root}
[[ "$root" = /* && "$root" != *[[:space:]]* ]] || exit 2
grid=Isaac/Environments/Grid
base=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5
mkdir -p "$root/$grid/Materials/Textures"
cd "$root/$grid"
tmp=
trap 'if [[ -n "$tmp" ]]; then rm -f -- "$tmp"; fi' EXIT
while read -r sha path; do
    if [[ ! -e "$path" ]]; then
        tmp=$(mktemp .ground.XXXXXXXX)
        curl -fsSL --max-time 180 --retry 2 "$base/$grid/$path" -o "$tmp"
        printf '%s  %s\n' "$sha" "$tmp" | sha256sum -c -
        ln "$tmp" "$path"
        rm -f -- "$tmp"
        tmp=
    fi
    printf '%s  %s\n' "$sha" "$path" | sha256sum -c -
done <<'HASHES'
394fa87bda9096bc80090e0a67bff8f5c283ff270332f6037391a5d64204fc60  default_environment.usd
deab39088eaf39ed7be951966c5e6bd5e58b90ab64743b0cdc8e5579fd5a99d9  Materials/Textures/WireframeBlur_basecolor.png
44fc0e82007bb0bd94631cd7ec45986a71ed74b9413899fbffac13efe151be4b  Materials/Textures/WireframeBlur_blue.png
940b96ee8c8e53bd1acbc770d4ca0ac98bed9c96439ab386d1b27dbc9790cc4e  Materials/Textures/Wireframe_blue.png
HASHES
