"""Check device availability and track child PIDs by their creation time."""
import csv
import io
import json
import subprocess


WORK_GPUS = frozenset({0, 1, 3, 4, 5, 6})
RESERVED_GPUS = frozenset({2, 7})


def query(*args):
    return subprocess.check_output(args, text=True, timeout=30)


def gpu_state():
    def rows(*args):
        return [{k.strip(): v.strip() for k, v in row.items()}
                for row in csv.DictReader(io.StringIO(query(*args)))]
    gpus = rows('nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,nounits')
    apps = rows('nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv,nounits')
    return gpus, apps


def classify(gpus, apps, owned):
    ids = {row['uuid']: int(row['index']) for row in gpus}
    errors = []
    for app in apps:
        pid = int(app['pid'])
        gpu = ids[app['gpu_uuid']]
        if gpu in RESERVED_GPUS and pid in owned:
            errors.append(f'This run used reserved GPU {gpu}: pid={pid}')
        elif gpu in WORK_GPUS and pid not in owned:
            errors.append(f'External job occupies GPU {gpu}: pid={pid}')
    return errors


def idle_errors(gpus, apps):
    """Require idle work GPUs 0,1,3,4,5,6; external jobs on reserved GPUs 2/7 are allowed."""
    if (sorted(int(row['index']) for row in gpus) != list(range(8))
            or len({row['uuid'] for row in gpus}) != 8):
        raise RuntimeError('All 8 GPUs must be enumerable and distinct')
    return classify(gpus, apps, {}) + [f'GPU {row["index"]} memory is not idle: {row["memory.used"]} MiB'
        for row in gpus if int(row['index']) in WORK_GPUS and float(row['memory.used']) > 1200]


def require_idle():
    errors = idle_errors(*gpu_state())
    if errors:
        raise RuntimeError(errors)


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def discover(root, known):
    import psutil
    p = root / 'owned_processes.json'
    if p.exists():
        registered = json.loads(p.read_text())['pids']
        for pid, created in registered.items():
            try:
                proc = psutil.Process(int(pid))
                if proc.create_time() == created:
                    known[proc.pid] = created
                    for child in proc.children(recursive=True):
                        known[child.pid] = child.create_time()
            except psutil.NoSuchProcess:
                # Retain registered, recently exited run PIDs to classify delayed GPU-driver snapshots.
                known.setdefault(int(pid), created)
    return {pid: created for pid, created in known.items() if matches(pid, created)}


def matches(pid, created):
    import psutil
    try:
        p = psutil.Process(pid)
        return p.create_time() == created and p.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def gpu_owners(known):
    """GPU snapshots may lag process exit; validate live PID creation times to reject reuse."""
    import psutil
    owners = {}
    for pid, created in known.items():
        try:
            if psutil.Process(pid).create_time() == created:
                owners[pid] = created
        except psutil.NoSuchProcess:
            owners[pid] = created
    return owners
