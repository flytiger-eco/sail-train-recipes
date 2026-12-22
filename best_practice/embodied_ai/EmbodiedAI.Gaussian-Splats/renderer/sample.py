"""Frame-indexed sampling for the measured RTPT configuration only."""

import sys


def inverse(index, base):
    result = 0.0
    scale = 1.0
    while index:
        index, digit = divmod(index, base)
        scale /= base
        result += digit * scale
    return result


def offset(frame):
    if frame < 1:
        raise ValueError("Frame must be positive")
    i = 1 + (frame + 2) % 8
    return inverse(i, 2) - 0.5, inverse(i, 3) - 0.5


if __name__ == "__main__":
    print(*offset(int(sys.argv[1])))
