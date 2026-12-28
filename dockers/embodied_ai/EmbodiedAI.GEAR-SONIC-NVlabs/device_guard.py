#!/usr/bin/env python3
"""Require an explicitly selected idle PPU and an exact UUID correspondence."""
import argparse
import csv
import io
import math
import re
import subprocess


def check(index, expected_uuid=None, smi='ppu-smi'):
    if not re.fullmatch(r'0|[1-9][0-9]*', str(index)):
        raise RuntimeError('An explicit non-negative card index is required')
    def query(*args):
        return subprocess.check_output([smi, '-i', str(index), *args], text=True, timeout=20).strip()
    text = query('--query-ppu=index,uuid,memory.used,utilization.ppu', '--format=csv,noheader,nounits')
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) != 1 or len(rows[0]) != 4:
        raise RuntimeError('Unknown PPU query response; refusing to proceed')
    actual, uuid, memory, util = [s.strip() for s in rows[0]]
    if actual != str(index) or not re.fullmatch(r'(?:GPU|PPU)-[0-9a-fA-F-]+', uuid):
        raise RuntimeError('Card identity is unavailable or inconsistent')
    if expected_uuid is not None and uuid != expected_uuid:
        raise RuntimeError('Host/container PPU UUID mismatch')
    try:
        memory_value, util_value = float(memory), float(util)
        idle = (math.isfinite(memory_value) and math.isfinite(util_value)
                and 0 <= memory_value < 100 and util_value == 0)
    except ValueError as e:
        raise RuntimeError('Unknown memory/utilization; refusing to proceed') from e
    apps = query('--query-compute-apps=pid', '--format=csv,noheader,nounits')
    if not idle or apps:
        raise RuntimeError('Selected PPU is busy; no workloads will be preempted')
    return uuid


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', required=True)
    parser.add_argument('--expected-uuid')
    args = parser.parse_args()
    print(check(args.index, args.expected_uuid))
