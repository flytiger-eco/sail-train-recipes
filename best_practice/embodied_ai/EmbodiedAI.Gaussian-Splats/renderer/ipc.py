"""Split rows across workers, measure full-frame time and compare eight sampling phases."""

import socket, os, time, tempfile, json
from pathlib import Path
import numpy as np


def buffers(root, n, h, w, mode):
    return [
        np.memmap(root / key, mode=mode, dtype=d, shape=shape)
        for key, d, shape in [
            ("rgb", "u1", (h, w, 3)),
            ("z", "f4", (h, w)),
            ("xyz", "f4", (h, w, 3)),
            ("alpha", "f4", (h, w)),
            ("risk", "?", (h, w)),
            ("stats", "f8", (n, 15)),
        ]
    ]


def worker(rank, n, h, w, directory=Path("/ipc")):
    a = buffers(directory, n, h, w, "r+")
    with socket.socket(socket.AF_UNIX) as c:
        c.settimeout(600)
        c.connect(str(directory / "sock"))
        c.sendall(bytes([rank]))
        while True:
            token = c.recv(1)
            if not token:
                break
            yield token[0], a[:-1], a[-1][rank]
            c.sendall(token)


def bench(n, batch, tmp, frames, cards, run):
    path = batch / f"n{n}"
    path.mkdir()
    root = tmp / f"n{n}"
    root.mkdir()
    a = buffers(root, n, 512, 768, "w+")
    with socket.socket(socket.AF_UNIX) as s:
        s.bind(str(root / "sock"))
        s.listen(n)
        s.settimeout(2)
        jobs = []
        clients = []
        limit = time.monotonic() + 600
        try:
            for rank, gpu in enumerate(cards[:n]):
                jobs.append(run("performance", path, gpu, rank, n, root))
            while len(clients) < n:
                if time.monotonic() > limit or any(j.poll() is not None for j in jobs):
                    raise RuntimeError(path)
                try:
                    c, _ = s.accept()
                except socket.timeout:
                    continue
                c.settimeout(600)
                if len(c.recv(1)) != 1:
                    raise RuntimeError("Missing worker rank")
                clients.append(c)

            def step(k):
                token = bytes([k])
                t = time.perf_counter()
                for c in clients:
                    c.sendall(token)
                for c in clients:
                    if c.recv(1) != token:
                        raise RuntimeError("worker failed")
                return (time.perf_counter() - t) * 1000

            modes = list(map(int, os.environ.get("MODES", "0,1,3,5,6").split(",")))
            for mode in modes:
                for k in range(3):
                    step(mode * 16 + k)
            times = {m: [] for m in modes}
            stats = {m: [] for m in modes}
            for i in range(frames):
                for mode in modes if i % 2 == 0 else modes[::-1]:
                    times[mode].append(step(mode * 16 + i % 8 + 1))
                    stats[mode].append(a[-1].copy().tolist())
            for mode in modes:
                print(
                    n,
                    mode,
                    "mean/p95",
                    np.mean(times[mode]),
                    np.percentile(times[mode], 95),
                    flush=True,
                )
                (path / f"times{mode}.json").write_text(
                    json.dumps(dict(ms=times[mode], stats=stats[mode]))
                )
            for mode in modes:
                results = []
                for i in range(1, 9):
                    step(mode * 16 + i)
                    if i == 1:
                        np.savez(
                            path / f"frame{mode}.npz",
                            **dict(zip(["rgb", "z", "xyz", "alpha", "risk"], a[:-1])),
                        )
                    file = tmp / f"ref{i}.npz"
                    if n == 1 and mode == 0:
                        np.savez(file, *a[:-1])
                    else:
                        with np.load(file) as data:
                            diff = []
                            for x, k in zip(a[:-1], data.files):
                                y = data[k]
                                changed = (x != y) & ~(np.isnan(x) & np.isnan(y))
                                diff.append(
                                    [
                                        int(changed.sum()),
                                        float(np.nanmax(abs(x.astype(float) - y))),
                                        int((np.isfinite(x) != np.isfinite(y)).sum()),
                                    ]
                                )
                            results.append(diff)
                if results:
                    print(n, mode, "max differences", np.max(results, axis=0).tolist(), flush=True)
                    (path / f"check{mode}.json").write_text(json.dumps(results))
        finally:
            for c in clients:
                c.close()
            for job in jobs:
                job.wait(timeout=600)
        if any(j.returncode for j in jobs):
            raise RuntimeError(f"Worker failed, inspect {path}")


def benchmark(cards, batch, run, idle_cards):
    modes = [int(m) for m in os.environ.get("MODES", "0,3").split(",")]
    if modes[0] != 0 or len(set(modes)) != len(modes) or not set(modes) <= set(range(7)):
        raise ValueError("MODES must start with 0 and use distinct integers in 0 through 6")
    frames = int(os.getenv("FRAMES", "16"))
    if frames <= 0:
        raise ValueError("FRAMES must be positive")
    os.environ.update(MODES=",".join(map(str, modes)), FRAMES=str(frames))
    with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
        for n in sorted({1, len(cards)}):
            idle_cards(",".join(map(str, cards[:n])))
            (batch / f"devices{n}.json").write_text(json.dumps(cards[:n]))
            bench(n, batch, Path(d), frames, cards, run)
            time.sleep(1)
