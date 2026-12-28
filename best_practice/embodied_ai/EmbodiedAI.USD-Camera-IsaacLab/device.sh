#!/usr/bin/env bash
# Only return the UUID of the explicitly requested, idle device.
set -euo pipefail
: "${GPU:?Choose an allocated physical device index}"
[[ "$GPU" =~ ^(0|[1-9][0-9]*)$ && "$1" =~ ^[0-9]+$ ]] || exit 2
pids=$(ppu-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)
[[ -z $pids ]] || { echo "Device $GPU has active processes" >&2; exit 75; }
ppu-smi --query-ppu=index,memory.used,utilization.ppu --format=csv,noheader,nounits |
    awk -F, -v g="$GPU" -v limit="$1" '
        NF != 3 || $1 !~ /^[[:space:]]*[0-9]+[[:space:]]*$/ {bad=1; next}
        $1+0 == g {
            seen++
            for (i=2; i<=3; i++)
                if ($i !~ /^[[:space:]]*[0-9]+[[:space:]]*$/) bad=1
            if ($2+0 > limit || $3+0 != 0) bad=1
        }
        END {exit (bad || seen != 1)}
    ' || { echo "Cannot confirm device $GPU is idle" >&2; exit 75; }
uuid=$(ppu-smi -i "$GPU" --query-ppu=uuid --format=csv,noheader)
[[ "$uuid" =~ ^(P|G)PU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] ||
    { echo 'Expected one device UUID' >&2; exit 1; }
printf '%s\n' "$uuid"
