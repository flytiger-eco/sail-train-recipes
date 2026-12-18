#!/usr/bin/env python3
"""Download isolated Ubuntu host libraries; extract without installing, running maintainer scripts, or changing system libraries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


PACKAGES = ("libgl1", "libglx0", "libglvnd0", "libxt6t64", "libice6", "libsm6")
LIBRARIES = ("libGL.so.1", "libGLX.so.0", "libGLdispatch.so.0", "libXt.so.6", "libICE.so.6", "libSM.so.6")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Dependency artifacts must stay within this probe workspace")
    out.mkdir(parents=True, exist_ok=False)
    for directory in ("lists/partial", "cache/archives/partial", "log", "empty", "debs", "root", "tmp"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    status_before = Path("/var/lib/dpkg/status").read_bytes()
    os_release = Path("/etc/os-release").read_text()
    if 'VERSION_CODENAME=noble' not in os_release:
        raise RuntimeError("This script supports only the verified Ubuntu noble container")
    (out / "os-release.txt").write_text(os_release)
    # The a0006 run observed stalled connections to archive.ubuntu.com / security.ubuntu.com.
    # Use the matching Aliyun mirror; record deb SHA256 values in the manifest for verification.
    (out / "sources.list").write_text(
        "deb [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://mirrors.aliyun.com/ubuntu noble main\n"
        "deb [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://mirrors.aliyun.com/ubuntu noble-updates main\n"
        "deb [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://mirrors.aliyun.com/ubuntu noble-security main\n"
    )
    # Read APT_CONFIG before default configuration to isolate image-provided cleanup hooks.
    config = out / "apt.conf"
    config.write_text(
        f'Dir::Etc::parts "{out}/empty";\n'
        'Dir::Etc::main "/dev/null";\n'
        f'Dir::Etc::sourcelist "{out}/sources.list";\n'
        f'Dir::Etc::sourceparts "{out}/empty";\n'
        f'Dir::State::lists "{out}/lists";\n'
        'Dir::State::status "/var/lib/dpkg/status";\n'
        f'Dir::Cache "{out}/cache";\n'
        f'Dir::Log "{out}/log";\n'
        'APT::Sandbox::User "root";\n'
        'Acquire::Languages "none";\n'
        'Acquire::Retries "1";\n'
        'Acquire::https::Timeout "30";\n'
        'APT::Update::Error-Mode "any";\n'
    )
    env = dict(os.environ, APT_CONFIG=str(config), TMPDIR=str(out / "tmp"), LC_ALL="C")
    commands = []

    def run(command, name, timeout=240):
        commands.append(command)
        result = subprocess.run(command, cwd=out / "debs", env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        (out / name).write_text(result.stdout)
        print(f"{name}: rc={result.returncode}", flush=True)
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect the log: {result.stdout[-3000:]}")
        return result.stdout

    report = {"packages_requested": PACKAGES, "commands": commands, "strict_pass": False,
              "scope": "Host distribution libraries for Kit/USD dynamic loading; no Mesa/NVIDIA/PPU driver installation or GL context creation"}
    try:
        run(["apt-get", "update"], "apt-update.log")
        run(["apt-cache", "show", *PACKAGES], "package-metadata.txt")
        run(["apt-get", "--print-uris", "download", *PACKAGES], "package-uris.txt")
        run(["apt-get", "download", *PACKAGES], "apt-download.log")
        packages = []
        for deb in sorted((out / "debs").glob("*.deb")):
            metadata = run(["dpkg-deb", "-f", str(deb), "Package", "Version", "Architecture"], deb.name + ".metadata")
            run(["dpkg-deb", "-x", str(deb), str(out / "root")], deb.name + ".extract.log")
            packages.append({"file": deb.name, "metadata": metadata,
                             "sha256": hashlib.sha256(deb.read_bytes()).hexdigest()})
        if len(packages) != len(PACKAGES):
            raise RuntimeError("Downloaded package count does not match the expected count")
        libdir = out / "root/usr/lib/x86_64-linux-gnu"
        check_env = dict(env, LD_LIBRARY_PATH=os.pathsep.join(filter(None, (
            str(libdir), env.get("LD_LIBRARY_PATH", "")))))
        check_code = "import ctypes; " + "; ".join(f"ctypes.CDLL({name!r})" for name in LIBRARIES)
        check = subprocess.run([sys.executable, "-c", check_code], env=check_env,
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        (out / "dlopen.log").write_text(check.stdout)
        report.update(packages=packages, library_dir=str(libdir), dlopen_returncode=check.returncode,
                      library_sha256={name: hashlib.sha256((libdir / name).read_bytes()).hexdigest()
                                      for name in LIBRARIES})
        if check.returncode:
            raise RuntimeError(f"Isolated shared-library loading failed: {check.stdout}")
        report["strict_pass"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        report["dpkg_status_unchanged"] = Path("/var/lib/dpkg/status").read_bytes() == status_before
        report["strict_pass"] = report["strict_pass"] and report["dpkg_status_unchanged"]
        (out / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["strict_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
